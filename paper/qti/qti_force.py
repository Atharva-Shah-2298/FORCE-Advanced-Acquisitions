"""FORCE on tensor-valued (LTE + PTE) in-vivo data with exact QTI labels.

Reuses the FORCE engine unchanged (``FORCEModel.generate`` for the library,
``FORCEModel`` index / penalty / softmax for matching). Two additions:

1. A b-tensor kernel (S = sum_c f_c exp(-B:D_c), exact for Gaussian
   compartments) injected into the FORCE generator, as in
   ``btensor_encoding/btens_force.py``.
2. "Oracle" moment columns appended to the generation protocol. For those
   columns the kernel returns the fraction-weighted first and second moments
   of the compartment diffusion tensors instead of a signal. The generator
   combines kernel outputs linearly (fiber fractions, intra/extra fractions,
   WM fraction, S0 = 100), so each simulation carries its exact diffusion-tensor-
   distribution (DTD) moments <D> and <D (x) D>. With a b-value of 1e6 on these
   columns the isotropic GM/CSF balls (exp(-b d)) vanish; one extra probe
   column (b = 1000, kernel output 0) recovers the GM ball diffusivity. This
   gives every simulation exact QTI-definition labels (uFA, C_MD, MK, ...), which
   the stock FORCE ``ufa_wm``/``ufa_voxel`` labels are not.
"""

import os
import contextlib

import nibabel as nib
import numpy as np

from dipy.core.gradients import gradient_table
from dipy.data import get_fnames
from dipy.io.gradients import read_bvals_bvecs
from dipy.reconst.qti import QtiFit

OUT = ""  # PUT PATH HERE: the same folder as ROOT in qs.py
B_ORACLE = 1.0e6  # kills exp(-b d) balls on moment columns
B_PROBE = 1000.0  # GM-ball probe column
N_M1, N_M2 = 6, 21
M1_SCALE, M2_SCALE = 1.0e3, 1.0e6  # mm^2/s -> um^2/ms in stored columns

BROAD = {
    "wm_d_par_range": (1.0e-3, 3.0e-3),
    "wm_d_perp_range": (0.1e-3, 2.0e-3),
    "gm_d_iso_range": (0.3e-3, 1.5e-3),
    "csf_d": 3.0e-3,
}


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def load_lte_pte(drop_b0p=True):
    """Kerkela 2021 LTE/PTE brain (DIPY ``qte_lte_pte``) with explicit btens.

    The PTE-block b0 (volume 61) is inconsistent with the PTE DWIs: it is
    16-21 % darker than the LTE b0 in tissue, whereas the LTE and PTE DWIs
    agree on a common S0 to within ~3 % (second-order powder analysis), and it
    falls below S1000^2/S2000 -- a lower bound on S0 for any Gaussian mixture --
    in 53 % of WM voxels of its own block (LTE b0: 0.7 %). Free water does not
    discriminate the two b0s (both ~3.0 um^2/ms on a b0-neutral bright mask).
    It is dropped by default (121 volumes).
    """
    fdata, fbval, fbvec, fmask = get_fnames(name="qte_lte_pte")
    img = nib.load(fdata)
    data = np.asarray(img.dataobj, dtype=np.float32)
    mask = nib.load(fmask).get_fdata() > 0
    bvals, bvecs = read_bvals_bvecs(fbval, fbvec)
    shape = np.array(["LTE"] * 61 + ["PTE"] * 61)
    gtab_str = gradient_table(bvals, bvecs=bvecs, btens=shape)
    block = np.where(bvals < 50, np.where(shape == "LTE", "b0L", "b0P"),
                     np.char.lower(shape))
    keep = block != "b0P" if drop_b0p else np.ones(len(bvals), bool)
    btens = np.asarray(gtab_str.btens, dtype=np.float64)[keep]
    gtab = gradient_table(bvals[keep], bvecs=gtab_str.bvecs[keep], btens=btens,
                          b0_threshold=50)
    return np.ascontiguousarray(data[..., keep]), mask, img.affine, gtab, block[keep]


# --------------------------------------------------------------------------
# oracle-augmented b-tensor kernel
# --------------------------------------------------------------------------
def _voigt6(D):
    """(N,3,3) -> (N,6) Voigt (dipy order: xx yy zz sqrt2 yz sqrt2 xz sqrt2 xy)."""
    s2 = np.sqrt(2.0)
    return np.stack([D[:, 0, 0], D[:, 1, 1], D[:, 2, 2], s2 * D[:, 1, 2],
                     s2 * D[:, 0, 2], s2 * D[:, 0, 1]], axis=-1)


_IU = None


def _sym21(M):
    """(...,6,6) symmetric -> (...,21) matching dipy from_6x6_to_21x1."""
    global _IU
    if _IU is None:
        # derive dipy's ordering/scaling numerically once
        from dipy.reconst.qti import from_6x6_to_21x1
        basis = []
        for i in range(6):
            for j in range(i, 6):
                E = np.zeros((6, 6))
                E[i, j] = E[j, i] = 1.0
                basis.append(from_6x6_to_21x1(E)[:, 0])
        basis = np.array(basis)  # (21 entries (i<=j), 21 voigt)
        _IU = (np.triu_indices(6), basis)
    (iu, ju), basis = _IU
    # E_ij contributes M_ij once for i==j, and represents both (i,j),(j,i) else
    vals = M[..., iu, ju]
    return vals @ basis


def oracle_gtab(gtab):
    """Real protocol + 27 moment columns + 1 GM probe column (generation only)."""
    n_or = N_M1 + N_M2 + 1
    bvals = np.concatenate([gtab.bvals, np.full(N_M1 + N_M2, B_ORACLE), [B_PROBE]])
    z = np.tile([[0.0, 0.0, 1.0]], (n_or, 1))
    bvecs = np.concatenate([gtab.bvecs, z])
    return gradient_table(bvals, bvecs=bvecs, b0_threshold=50)


def make_oracle_kernel(btens_real, extra_axial=None):
    """extra_axial=(lo, hi): per call to the extra-axonal zeppelin (the only
    kernel calls with non-zero radial eigenvalues), its axial diffusivity is
    scaled by u ~ U(lo, hi), so D_e,par != D_a (standard-model literature:
    D_e,par < D_a). Floored at the radial value. Signals and oracle moments are
    computed from the same modified tensors, so labels stay exact."""
    B = np.ascontiguousarray(btens_real, dtype=np.float64)
    n_real = B.shape[0]
    n_tot = n_real + N_M1 + N_M2 + 1

    def kernel(mevals, evecs, fractions, bvals, bvecs):
        assert len(bvals) == n_tot, "kernel/protocol column mismatch"
        mev = np.array(mevals, dtype=np.float64)
        if extra_axial is not None and np.all(mev[:, 1] > 0):
            u = np.random.uniform(*extra_axial)
            mev[:, 0] = np.maximum(mev[:, 0] * u, mev[:, 1])
        evc = np.asarray(evecs, dtype=np.float64)
        w = np.asarray(fractions, dtype=np.float64) / 100.0
        D = np.einsum("cij,cj,ckj->cik", evc, mev, evc)
        out = np.empty(n_tot)
        out[:n_real] = np.exp(-np.einsum("mij,cij->mc", B, D, optimize=True)) @ w
        d6 = _voigt6(D) * M1_SCALE
        out[n_real:n_real + N_M1] = w @ d6
        m2 = np.einsum("c,ci,cj->ij", w, d6, d6)
        out[n_real + N_M1:n_real + N_M1 + N_M2] = _sym21(m2) * (M2_SCALE / M1_SCALE**2)
        out[-1] = 0.0
        return out

    return kernel


@contextlib.contextmanager
def patched_kernel(btens_real, extra_axial=None):
    import dipy.sims._multi_tensor_omp as mto

    orig = mto.multi_tensor
    mto.multi_tensor = make_oracle_kernel(btens_real, extra_axial)
    try:
        yield
    finally:
        mto.multi_tensor = orig


def _fibonacci_dirs(n):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    phi = np.pi * (1 + 5**0.5) * i
    r = np.sqrt(1 - z**2)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)


def apply_gm_neurites(sims, btens_real, csf_d, rng, fn_range=(0.1, 0.6),
                      da_range=(1.5e-3, 3.0e-3), n_dirs=500):
    """Replace the stock isotropic GM ball by GM tissue = isotropically oriented
    neurites (sticks, fraction f_n ~ U(fn_range), axial Da ~ U(da_range)) +
    extracellular ball at the generator-drawn GM diffusivity d.

    Exact substitution on stock-generator output: the combined signal is
    linear in the GM signal, the ball part f_gm * 100 * exp(-b d) is known
    (d from the probe column), and the ball contributes nothing to the oracle
    columns (b = 1e6). The new GM moments are written into the oracle columns
    and the probe is cleared; use simulation_moments(..., gm_in_oracle=True).
    Adds per-simulation labels gm_fn, gm_da, gm_d_ec. Modifies sims in place."""
    B = np.ascontiguousarray(btens_real, dtype=np.float64)
    n_real = B.shape[0]
    b = np.trace(B, axis1=1, axis2=2)
    u = _fibonacci_dirs(n_dirs)
    nBn = np.einsum("di,mij,dj->md", u, B, u)  # (n_real, n_dirs)
    V = _voigt6(np.einsum("di,dj->dij", u, u))  # (n_dirs, 6) of n n^T
    v1 = V.mean(0)
    v2 = _sym21((V[:, :, None] * V[:, None, :]).mean(0)[None])[0]
    e6 = np.array([1, 1, 1, 0, 0, 0], dtype=np.float64)
    e21 = _sym21(np.outer(e6, e6)[None])[0]

    _, _, d = simulation_moments(sims, n_real, csf_d=csf_d)
    gm = sims["gm_fraction"].astype(np.float64)
    n = len(gm)
    fn = rng.uniform(*fn_range, n)
    da = rng.uniform(*da_range, n)
    sig = sims["signals"].astype(np.float64)
    s_stick = np.empty((n, n_real))
    for s in range(0, n, 20000):  # powder-averaged stick, one Da per simulation
        s_stick[s:s + 20000] = np.exp(-da[s:s + 20000, None, None] * nBn[None]).mean(2)
    ball = np.exp(-d[:, None] * b[None])
    sig[:, :n_real] += 100.0 * gm[:, None] * fn[:, None] * (s_stick - ball)
    m1 = (fn * da)[:, None] * v1 + ((1 - fn) * d)[:, None] * e6
    m2 = (fn * da**2)[:, None] * v2 + ((1 - fn) * d**2)[:, None] * e21
    sig[:, n_real:n_real + N_M1] += 100.0 * gm[:, None] * m1 * M1_SCALE
    sig[:, n_real + N_M1:n_real + N_M1 + N_M2] += 100.0 * gm[:, None] * m2 * M2_SCALE
    sig[:, -1] = 0.0
    sims["signals"] = sig.astype(sims["signals"].dtype)
    sims["gm_fn"], sims["gm_da"], sims["gm_d_ec"] = (x.astype(np.float32) for x in (fn, da, d))
    return sims


def simulation_moments(sims, n_real, csf_d=3.0e-3, gm_in_oracle=False):
    """Exact per-simulation DTD moments from oracle columns + stored fractions.

    Returns D6 (N,6) and M2 (N,21) in mm^2/s units, raw (non-central) moments.
    gm_in_oracle: GM moments are already in the oracle columns (GM neurite
    model); otherwise the GM ball diffusivity is recovered from the probe.
    """
    sig = sims["signals"].astype(np.float64)
    gm = sims["gm_fraction"].astype(np.float64)
    csf = sims["csf_fraction"].astype(np.float64)
    m1 = sig[:, n_real:n_real + N_M1] / 100.0 / M1_SCALE  # = sum_t f_t <d6>_t
    m2 = sig[:, n_real + N_M1:n_real + N_M1 + N_M2] / 100.0 / M2_SCALE
    e6 = np.array([1, 1, 1, 0, 0, 0], dtype=np.float64)
    e21 = _sym21(np.outer(e6, e6)[None])[0]
    if gm_in_oracle:
        d_gm = np.full(len(sig), np.nan)
        gm_m1 = gm_m2 = 0.0
    else:
        probe = sig[:, -1] / 100.0 - csf * np.exp(-B_PROBE * csf_d)
        with np.errstate(divide="ignore", invalid="ignore"):
            d_gm = -np.log(np.clip(probe / gm, 1e-12, 1.0)) / B_PROBE
        d_gm = np.where(gm > 1e-6, d_gm, 0.0)
        gm_m1, gm_m2 = gm * d_gm, gm * d_gm**2
    D6 = m1 + (gm_m1 + csf * csf_d)[:, None] * e6
    M2 = m2 + (gm_m2 + csf * csf_d**2)[:, None] * e21
    return D6, M2, d_gm


def outer21(D6):
    return _sym21(np.einsum("ni,nj->nij", D6, D6))


def qti_metrics_from_moments(D6, M2):
    """QTI metrics (dipy QtiFit definitions) from first/second raw moments."""
    C21 = M2 - outer21(D6)
    params = np.concatenate([np.zeros((len(D6), 1)), D6, C21], axis=1)
    return qti_metrics(params)


METRICS = ("md", "fa", "ufa", "c_md", "c_mu", "c_c", "k_bulk", "k_shear", "mk")


def qti_metrics(params):
    f = QtiFit(params)
    with np.errstate(all="ignore"):
        return {k: np.asarray(getattr(f, k), dtype=np.float64) for k in METRICS}


# --------------------------------------------------------------------------
# matching (FORCE engine: cosine top-k, num_fibers penalty, softmax posterior)
# --------------------------------------------------------------------------
class Matcher:
    """Stock FORCE matching; ``backend='torch'`` runs the identical
    inner-product top-k on GPU (validated against the stock SignalIndex)."""

    def __init__(self, lib_signals, num_fibers, penalty=1e-5, backend="torch"):
        self.lib = np.ascontiguousarray(lib_signals, dtype=np.float32)
        self.pen = (penalty * np.asarray(num_fibers)).astype(np.float32)
        self.backend = backend
        n = np.linalg.norm(self.lib, axis=1, keepdims=True)
        n[n == 0] = 1.0
        self.lib_norm = np.ascontiguousarray(self.lib / n)
        if backend == "torch":
            import torch

            self.torch = torch
            self.dev = torch.device("cuda")
            self.Lt = torch.from_numpy(self.lib_norm).to(self.dev)
        else:
            from dipy.reconst.force import create_signal_index

            self.index = create_signal_index(self.lib_norm)

    def search(self, Y, k=50, batch=None):
        if batch is None:  # keep the (batch, n_lib) similarity block ~8 GB
            batch = max(128, int(2e9 / len(self.lib_norm)))
        Y = np.ascontiguousarray(Y, dtype=np.float32)
        n = np.linalg.norm(Y, axis=1, keepdims=True)
        n[n == 0] = 1.0
        Q = Y / n
        if self.backend != "torch":
            D, I = self.index.search(Q, k)
            return D - self.pen[I], I
        t = self.torch
        Ds, Is = [], []
        for s in range(0, len(Q), batch):
            q = t.from_numpy(Q[s:s + batch]).to(self.dev)
            d, i = t.topk(q @ self.Lt.T, k, dim=1)
            Ds.append(d.cpu().numpy())
            Is.append(i.cpu().numpy())
        D, I = np.concatenate(Ds), np.concatenate(Is).astype(np.int64)
        return D - self.pen[I], I


def softmax_weights(S, beta):
    x = beta * (S - S.max(axis=1, keepdims=True))
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def rician_mean(S, sigma):
    """E|S + n| for complex Gaussian noise of per-channel sd sigma (Rice)."""
    from scipy.special import i0e, i1e

    S = np.asarray(S, dtype=np.float64)
    sg = np.broadcast_to(np.asarray(sigma, dtype=np.float64), S.shape[:1])[:, None]
    t = S**2 / (4 * sg**2)
    out = sg * np.sqrt(np.pi / 2) * ((1 + 2 * t) * i0e(t) + 2 * t * i1e(t))
    return np.where(t > 1e4, np.sqrt(S**2 + sg**2), out)  # asymptote, avoids overflow


def _nnls_one(At, y, sigma_v, n_iter):
    from scipy.optimize import nnls

    target = y
    for _ in range(1 if sigma_v is None else n_iter):
        w = nnls(At, target, maxiter=5000)[0]
        if sigma_v is not None:
            s = At @ w
            target = y - (rician_mean(s[None], sigma_v)[0] - s)
    return w


def _nnls_chunk(A, Y, sigma, n_iter, n_bag, seed):
    """NNLS per voxel; with sigma, the forward model is the Rician mean of the
    mixture signal (fixed-point: refit to data minus the current floor bias).
    n_bag > 1: bootstrap-aggregated NNLS (Breiman 1996) -- refit on n_bag
    resamples of the measurements and average the weights. The average is
    itself one non-negative mixture, so its moments stay consistent with its
    prediction, while the instability of single NNLS solutions averages out."""
    rng = np.random.default_rng(seed)
    out = np.zeros(A.shape[:2])
    m = A.shape[2]
    for v in range(len(Y)):
        At = A[v].T.astype(np.float64)
        y = Y[v].astype(np.float64)
        sv = None if sigma is None else sigma[v:v + 1]
        if n_bag <= 1:
            out[v] = _nnls_one(At, y, sv, n_iter)
            continue
        for _ in range(n_bag):
            idx = rng.integers(0, m, m)
            out[v] += _nnls_one(At[idx], y[idx], sv, n_iter)
        out[v] /= n_bag
    return out


def nnls_weights(Y, lib, I, sigma=None, n_iter=4, n_jobs=24, chunk=2000, n_bag=1):
    """Non-negative mixture of the k matched simulations that best explains each
    voxel (signal-domain least squares, free S0). A non-negative mixture of
    Gaussian-compartment simulations is itself a valid DTD, so its QTI moments are
    the same mixture of the simulation moments."""
    from joblib import Parallel, delayed

    jobs = (delayed(_nnls_chunk)(lib[I[s:s + chunk]], Y[s:s + chunk],
                                 None if sigma is None else sigma[s:s + chunk], n_iter,
                                 n_bag, s)
            for s in range(0, len(Y), chunk))
    return np.concatenate(Parallel(n_jobs=n_jobs)(jobs))


def cfg_name(c):
    return (f"FORCE-{c['mode']} {c['lib']} k={c['k']}"
            + (f" beta={c['beta']:g}" if c["mode"] in ("softmax", "regadj") else "")
            + (f" r={c.get('r', 12)} lam={c.get('lam', 1e-3):g}" if c["mode"] == "regadj" else "")
            + (f" bag={c.get('bag', 1)}" if c.get("bag", 1) > 1 else "")
            + (" +rician" if c.get("rician") else "")
            + (f" [{c['labels']} labels]" if c.get("labels", "true") != "true" else ""))


def fit_kwargs(c, sigma):
    """ForceQTI.fit keyword arguments for a config dict."""
    return dict(k=c["k"], beta=c.get("beta", 0.0), mode=c["mode"], r=c.get("r", 12),
                lam=c.get("lam", 1e-3), n_bag=c.get("bag", 1),
                sigma=sigma if c.get("rician") else None)


def apparent_labels(name):
    """QTI-apparent labels of a library: DIPY QTI (WLS) fitted to each simulation's
    noise-free signal on the measured protocol, i.e. what QTI would report for
    that simulated tissue. Cached in libs/<name>_apparent.npz (sidecar; the
    library file itself is never modified)."""
    import os

    from dipy.reconst.qti import QtiModel

    path = f"{OUT}/libs/{name}_apparent.npz"
    if not os.path.exists(path):
        _, _, _, gtab, _ = load_lte_pte()
        sig = np.load(f"{OUT}/libs/{name}_train.npz")["signals"].astype(np.float64)
        model = QtiModel(gtab, fit_method="WLS")
        parts = [qti_metrics(model.fit(sig[s:s + 50000]).params)
                 for s in range(0, len(sig), 50000)]
        np.savez(path, **{f"q_{k}": np.concatenate([p[k] for p in parts]).astype(np.float32)
                          for k in METRICS})
    return dict(np.load(path))


def load_lib(name, labels="true"):
    """'default'/'broad' -> <name>_train.npz; '+'-joined names are concatenated
    (e.g. 'default+broad': both priors in one 1M-simulation library); 'name~N' keeps
    the first N simulations (simulations are i.i.d., so this sets mixing proportions).
    labels='apparent' swaps the exact q_* labels for QTI-apparent ones;
    labels='both' keeps the exact labels and adds the apparent ones as qa_*
    (estimated as extra maps 'app_<metric>')."""
    parts = []
    for n in name.split("+"):
        n, _, cap = n.partition("~")
        p = dict(np.load(f"{OUT}/libs/{n}_train.npz"))
        if labels == "apparent":
            p.update(apparent_labels(n))
        elif labels == "both":
            p.update({"qa_" + k[2:]: v for k, v in apparent_labels(n).items()})
        if cap:
            p = {k: v[:int(cap)] for k, v in p.items()}
        parts.append(p)
    if len(parts) == 1:
        return parts[0]
    keys = set.intersection(*(set(p) for p in parts))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k in keys}


UNC_K, UNC_BETA = 50, 2000.0  # stock FORCE posterior (dipy FORCEModel defaults)


def simulation_labels(lib, eps=0.05):
    """Per-simulation FORCE labels besides the QTI metrics.

    always: defined for every simulation (stock FORCE labels; tissue fractions, NDI,
        ODI, stock uFA, fibre count; plus total neurite density WM+GM when the
        library has GM neurites).
    cond: compartment-conditional, NaN where the compartment is (almost)
        absent: ICVF and fibre ODI within WM (inverting the generator's mixing
        nd = f_wm * icvf, odi = f_wm * odi_fiber + (1 - f_wm)), and GM neurite
        fraction / axial diffusivity / extracellular diffusivity within GM."""
    f = lambda k: np.asarray(lib[k], dtype=np.float64)
    wm, gm = f("wm_fraction"), f("gm_fraction")
    always = {k: f(k) for k in ("wm_fraction", "gm_fraction", "csf_fraction", "nd",
                                "dispersion", "ufa_wm", "ufa_voxel", "num_fibers")}
    has_wm, has_gm = wm > eps, gm > eps
    with np.errstate(divide="ignore", invalid="ignore"):
        cond = {"icvf": np.where(has_wm, f("nd") / wm, np.nan),
                "odi_fiber": np.where(has_wm, (f("dispersion") - (1 - wm)) / wm, np.nan)}
    if "gm_fn" in lib:
        always["ndi_total"] = f("nd") + gm * f("gm_fn")
        cond.update({"gm_fn": np.where(has_gm, f("gm_fn"), np.nan),
                     "gm_da": np.where(has_gm, f("gm_da") * 1e3, np.nan),
                     "gm_d_ec": np.where(has_gm, f("gm_d_ec") * 1e3, np.nan)})
    return always, cond


FRACTIONS = ("wm_fraction", "gm_fraction", "csf_fraction")


def renorm_fractions(maps):
    """Tissue fractions are regression-adjusted and clipped independently;
    rescale them to sum to 1 (in place)."""
    if all(k in maps for k in FRACTIONS):
        s = np.maximum(sum(np.maximum(maps[k], 0) for k in FRACTIONS), 1e-12)
        for k in FRACTIONS:
            maps[k] = np.maximum(maps[k], 0) / s
    return maps


class ForceQTI:
    """FORCE matching on a column subset of the protocol, returning QTI maps
    and full-protocol signal predictions.

    mode='softmax': stock FORCE posterior (softmax(beta * cosine) over the k
        matched simulations); maps = posterior mean of the exact simulation QTI labels.
    mode='mixture': non-negative mixture of the k matched simulations fitted to the
        voxel signal (optionally bootstrap-aggregated, n_bag); maps = QTI
        metrics of the mixture DTD (moments mix linearly), so every map is a
        physically realisable tissue that reproduces the predicted signal.
    mode='mixture_avg': same NNLS weights, maps = weighted mean of simulation labels.
    mode='regadj': softmax posterior + local-linear regression adjustment
        (ABC regression adjustment, Beaumont 2002): labels and signals of the
        k simulations are regressed (weighted ridge) on their signal offset from the
        voxel in a global r-dim PCA basis of the library; the intercept is the
        estimate at the voxel's exact signal. Removes library-discreteness bias
        without fitting noise; metrics are clipped to the neighbours' range.
    """

    def _pca(self, r):
        if getattr(self, "_U", None) is None or self._U.shape[1] < r:
            rng = np.random.default_rng(0)
            n = len(self.matcher.lib_norm)
            sub = self.matcher.lib_norm[rng.choice(n, min(n, 100000),
                                                   replace=False)].astype(np.float64)
            sub -= sub.mean(0)
            self._U = np.linalg.svd(sub, full_matrices=False)[2][:max(r, 32)].T
        return self._U[:, :r]

    def __init__(self, lib, cols, backend="torch"):
        self.lib = lib
        self.cols = np.asarray(cols, dtype=bool)
        self.sig = np.ascontiguousarray(lib["signals"], dtype=np.float32)
        self.matcher = Matcher(self.sig[:, self.cols], lib["num_fibers"], backend=backend)
        self.q = {k: np.asarray(lib[f"q_{k}"], dtype=np.float64) for k in METRICS}
        always, self.cond = simulation_labels(lib)
        self.q.update(always)
        self.q.update({f"app_{k}": np.asarray(lib[f"qa_{k}"], dtype=np.float64)
                       for k in METRICS if f"qa_{k}" in lib})
        self.adj = list(self.q)  # regression-adjusted labels (defined for every simulation)
        self.prior_range = {k: float(np.nanmax(v) - np.nanmin(v))
                            for k, v in {**self.q, **self.cond}.items()}

    def search(self, Y, k):
        return self.matcher.search(np.asarray(Y, dtype=np.float32)[:, self.cols], k)

    def fit(self, Y, k=50, beta=2000.0, mode="softmax", SI=None, sigma=None, chunk=None,
            r=12, lam=1e-3, n_bag=1, uncertainty=()):
        """SI: optional precomputed (scores, indices) with >= k columns, sorted
        by descending score (top-k of a larger search == search with k).
        sigma: noise sd (scalar or per voxel, data units); if given, the
        forward model includes the Rician noise floor.
        r, lam: PCA dimension and relative ridge of mode='regadj'.
        n_bag: bootstrap resamples for the mixture weights (1 = plain NNLS).
        uncertainty: labels for which to return stock-FORCE posterior
        uncertainty (weighted IQR / prior range) and ambiguity (FWHM / prior
        range) as maps 'uncertainty_<label>', 'ambiguity_<label>'. These use
        the stock posterior (softmax beta=2000 over the top 50 matches), not
        the near-flat regression kernel, as in the stock FORCE engine."""
        if chunk is None:  # bound the gathered (chunk, k, n_cols) neighbour block
            chunk = max(2000, int(4e8 / (k * self.sig.shape[1])))
        if sigma is not None:
            sigma = np.broadcast_to(np.asarray(sigma, dtype=np.float64), (len(Y),))
        parts = []
        for s in range(0, len(Y), chunk):
            si = None if SI is None else (SI[0][s:s + chunk], SI[1][s:s + chunk])
            sg = None if sigma is None else sigma[s:s + chunk]
            parts.append(self._fit(Y[s:s + chunk], k, beta, mode, si, sg, r, lam, n_bag,
                                   uncertainty))
        maps = {m: np.concatenate([p[0][m] for p in parts]) for m in parts[0][0]}
        return (maps, *(np.concatenate([p[i] for p in parts]) for i in (1, 2, 3)))

    def _scaled(self, P, Yc):
        pc = P[:, self.cols]
        scale = np.sum(pc * Yc, 1) / np.maximum(np.sum(pc * pc, 1), 1e-12)
        return P * scale[:, None]

    def _fit(self, Y, k, beta, mode, SI, sigma, r, lam, n_bag, uncertainty):
        Yc = np.asarray(Y, dtype=np.float32)[:, self.cols]
        S, I = self.matcher.search(Yc, k) if SI is None else (SI[0][:, :k], SI[1][:, :k])
        if mode in ("softmax", "regadj"):
            W = softmax_weights(S.astype(np.float64), beta)
            if mode == "softmax":
                maps = {m: np.sum(W * self.q[m][I], axis=1) for m in self.adj}
                pred = self._scaled(np.einsum("vk,vkc->vc", W, self.sig[I]), Yc)
            else:
                maps, pred = self._regadj(Yc, W, I, r, lam)
        elif mode in ("mixture", "mixture_avg"):
            w = nnls_weights(Yc, self.sig[:, self.cols], I, sigma=sigma, n_bag=n_bag)
            tot = w.sum(1)
            bad = tot <= 0
            if bad.any():  # degenerate NNLS: fall back to the scaled best match
                for v in np.where(bad)[0]:
                    a = self.sig[I[v, np.argmax(S[v])], self.cols]
                    w[v, np.argmax(S[v])] = max(float(a @ Yc[v]) / float(a @ a), 1e-12)
                tot = w.sum(1)
            pred = np.einsum("vk,vkc->vc", w, self.sig[I])
            W = w / tot[:, None]
            maps = {m: np.sum(W * self.q[m][I], axis=1) for m in self.adj}
            if mode == "mixture":  # QTI metrics of the same mixture that predicts the signal
                D6 = np.einsum("vk,vkc->vc", W, self.lib["D6"][I])
                M2 = np.einsum("vk,vkc->vc", W, self.lib["M2"][I])
                maps.update(qti_metrics_from_moments(D6, M2))
        else:
            raise ValueError(mode)
        if sigma is not None:
            pred = rician_mean(pred, sigma)
        # compartment-conditional labels: posterior mean over simulations that have the
        # compartment (e.g. ICVF only over simulations with WM)
        for m, v in self.cond.items():
            val = v[I]
            ok = np.isfinite(val)
            wk = W * ok
            maps[m] = np.sum(wk * np.nan_to_num(val), 1) / np.maximum(wk.sum(1), 1e-12)
            maps[m][wk.sum(1) < 1e-6] = np.nan
        if uncertainty:
            from dipy.reconst.force import compute_microstructure_uncertainty_ambiguity

            Iu = I[:, :UNC_K]
            Wu = softmax_weights(S[:, :UNC_K].astype(np.float64), UNC_BETA)
            for m in uncertainty:
                val = {**self.q, **self.cond}[m][Iu]
                ok = np.isfinite(val)
                wk = Wu * ok
                wk = wk / np.maximum(wk.sum(1, keepdims=True), 1e-12)
                vals = np.where(ok, val, np.nanmedian(val)).astype(np.float32)
                u, a = compute_microstructure_uncertainty_ambiguity(
                    vals, wk.astype(np.float32), self.prior_range[m])
                maps[f"uncertainty_{m}"], maps[f"ambiguity_{m}"] = u, a
        maps["n_eff"] = 1.0 / np.sum(W**2, axis=1)
        return maps, pred, W, I

    def _regadj(self, Yc, W, I, r, lam):
        U = self._pca(r)
        Xn = self.matcher.lib_norm[I].astype(np.float64)  # (v,k,c) unit-norm simulations
        yn = Yc / np.maximum(np.linalg.norm(Yc, axis=1, keepdims=True), 1e-12)
        Z = np.einsum("vkc,cr->vkr", Xn - yn[:, None, :], U)
        X = np.concatenate([np.ones(Z.shape[:2] + (1,)), Z], axis=2)  # (v,k,r+1)
        XW = X * W[:, :, None]
        A = np.einsum("vki,vkj->vij", XW, X)
        # floor: with posterior mass on simulations with no spread in the PCA subspace
        # the slope-block trace is 0; any reg > 0 keeps A positive definite
        reg = np.maximum(lam * np.trace(A[:, 1:, 1:], axis1=1, axis2=2) / r, 1e-10)
        A[:, 1:, 1:] += reg[:, None, None] * np.eye(r)[None]
        # responses: metrics + full-protocol signals normalised like the matcher
        nrm = np.linalg.norm(self.sig[I][:, :, self.cols], axis=2, keepdims=True)
        sig_n = self.sig[I] / np.maximum(nrm, 1e-12)
        Rm = np.stack([self.q[m][I] for m in self.adj], axis=2)
        Rsp = np.concatenate([Rm, sig_n], axis=2)
        B = np.linalg.solve(A, np.einsum("vki,vkl->vil", XW, Rsp))
        alpha = B[:, 0, :]
        lo, hi = Rm.min(axis=1), Rm.max(axis=1)
        est = np.clip(alpha[:, :len(self.adj)], lo, hi)
        maps = {m: est[:, j] for j, m in enumerate(self.adj)}
        renorm_fractions(maps)
        pred = self._scaled(alpha[:, len(self.adj):], Yc)
        return maps, pred
