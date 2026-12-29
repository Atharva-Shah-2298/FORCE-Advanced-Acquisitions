"""Generate a FORCE library on the measured 121-column LTE/PTE protocol.

Stock ``FORCEModel.generate`` (DIPY generator) with the b-tensor kernel
injected (S = sum_c f_c exp(-B:D_c), exact for Gaussian compartments) plus the
oracle moment columns of qti_force.py that give every simulation exact
diffusion-tensor-distribution (DTD) moments -> exact QTI labels. Only the
simulation side changes between models; matching is never touched.

Model components (all optional, see MODELS):
  diff      WM/GM diffusivity priors passed to the generator
  rotate    per-simulation uniformly random rotation of the whole fibre
            configuration (applied in the kernel), i.e. continuous fibre
            orientations instead of the 362 sphere vertices of the stock
            generator. Crossing angles are preserved (one rotation per simulation).
  csf_d     per-simulation free-water diffusivity ~ U(lo, hi) (exact substitution
            of the generator's fixed-3.0 ball, which is linear in the signal)
  gm        GM as tissue: isotropically oriented neurites (sticks, fraction
            f_n, axial Da) + extracellular ball at the generator-drawn GM
            diffusivity (exact substitution; closed-form powder stick)
  tissue    Dirichlet prior on (WM, GM, CSF) fractions; fibers: prior on the
            fibre count -- both imposed by importance resampling a larger
            stock-prior pool (the generator draws Dirichlet(2,1,1) and
            P(1,2,3 fibres) = (0.1, 0.2, 0.7)).
  remix     new (WM, GM, CSF) fractions drawn from Dirichlet(remix) and the
            simulation re-composed exactly: the generator's signal is linear in the
            three pools, GM/CSF pools are balls with known diffusivity (GM from
            the probe column), so the WM pool is recovered as
            (S - f_gm S_gm - f_csf S_csf) / f_wm (pool simulations with f_wm > 0.15)
            and re-mixed; labels follow the generator's mixing rules. Unlike
            importance resampling this reaches the near-pure-tissue corners
            that Dirichlet(2,1,1) almost never draws.

Usage: gen_lib.py MODEL N_SIMULATIONS SEED NCPU   ->  libs/<MODEL>_<N>_s<SEED>.npz
"""

import os
import contextlib
import json
import sys
import time

import numpy as np
from scipy.special import dawsn, erf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qs  # noqa: E402
import qti_force as qf  # noqa: E402

DEFAULT = {"wm_d_par_range": (2.0e-3, 3.0e-3), "wm_d_perp_range": (0.3e-3, 1.5e-3),
           "gm_d_iso_range": (0.7e-3, 1.2e-3), "csf_d": 3.0e-3}
# broadened in-vivo ranges: WM axial 1.5-3.0, extra-axonal radial 0.2-1.5,
# GM/extracellular ball 0.4-2.0 (interstitial fast pool), um^2/ms
WIDE = {"wm_d_par_range": (1.5e-3, 3.0e-3), "wm_d_perp_range": (0.2e-3, 1.5e-3),
        "gm_d_iso_range": (0.4e-3, 2.0e-3), "csf_d": 3.0e-3}
GM = {"fn": (0.05, 0.6), "da": (1.2e-3, 3.0e-3)}
OLD_FIB = np.array([0.1, 0.2, 0.7])  # stock generator priors
OLD_TIS = np.array([2.0, 1.0, 1.0])
# sparse tissue-fraction prior: Dirichlet(0.6, 0.5, 0.3) puts ~12 % of simulations
# at f_wm > 0.9 (stock Dirichlet(2,1,1): 2.8 %) and covers all simplex edges
MIX = (0.6, 0.5, 0.3)

MODELS = {
    # stock DIPY priors (the "old stock" library of qti_lte_pte, 'default')
    "default": dict(diff=DEFAULT),
    "rot": dict(diff=DEFAULT, rotate=True),
    "rot_fib": dict(diff=DEFAULT, rotate=True, fibers=(0.5, 0.3, 0.2)),
    "rot_fib_tis": dict(diff=DEFAULT, rotate=True, fibers=(0.5, 0.3, 0.2),
                        tissue=(1.5, 1.0, 0.5)),
    "rot_csf": dict(diff=DEFAULT, rotate=True, csf_d=(2.6e-3, 5.0e-3)),
    "rot_gm": dict(diff=DEFAULT, rotate=True, gm=GM),
    "rot_wide": dict(diff=WIDE, rotate=True),
    "full": dict(diff=WIDE, rotate=True, csf_d=(2.6e-3, 5.0e-3), gm=GM,
                 fibers=(0.5, 0.3, 0.2)),
    "full_tis": dict(diff=WIDE, rotate=True, csf_d=(2.6e-3, 5.0e-3), gm=GM,
                     fibers=(0.5, 0.3, 0.2), tissue=(1.5, 1.0, 0.5)),
    "rot_mix": dict(diff=DEFAULT, rotate=True, remix=MIX),
    "rot_wide_mix": dict(diff=WIDE, rotate=True, remix=MIX),
    "full_mix": dict(diff=WIDE, rotate=True, csf_d=(2.6e-3, 5.0e-3), gm=GM,
                     fibers=(0.5, 0.3, 0.2), remix=MIX),
    "wide_mix_csf": dict(diff=WIDE, rotate=True, csf_d=(2.6e-3, 5.0e-3), remix=MIX),
    "wide_mix_csf_fib": dict(diff=WIDE, rotate=True, csf_d=(2.6e-3, 5.0e-3), remix=MIX,
                             fibers=(0.5, 0.3, 0.2)),
    # gen_tissue / gen_fibers: priors drawn directly in the (re-implemented)
    # mixing step instead of remix / importance resampling
    "v2": dict(diff=WIDE, rotate=True, csf_d=(2.6e-3, 5.0e-3), gen_tissue=MIX,
               gen_fibers=(0.6, 0.3, 0.1)),
    "v2_f3": dict(diff=WIDE, rotate=True, csf_d=(2.6e-3, 5.0e-3), gen_tissue=MIX,
                  gen_fibers=(0.4, 0.4, 0.2)),
    # NEW STOCK (selected on TUNE voxels): = wide_mix_csf with the tissue prior
    # drawn directly (same distribution as remix); stock fibre-count prior
    "v3": dict(diff=WIDE, rotate=True, csf_d=(2.6e-3, 5.0e-3), gen_tissue=MIX),
}

# ---------------------------------------------------------------------------
# per-simulation rotation: the stock worker calls create_mixed_signal once per simulation
# (resolved from the module at call time); the wrapper draws one rotation per
# simulation from an independent generator seeded by a hash of the worker's seeded
# global RNG state (reproducible, and it does not consume the generator's
# stream, so the simulations are otherwise identical to the stock ones).
# ---------------------------------------------------------------------------
_ROT = [None]


def _state_rng():
    _, keys, pos, _, _ = np.random.get_state()
    return np.random.default_rng(keys.tolist() + [int(pos)])


def _random_rotation(rng=None):
    rng = np.random.default_rng() if rng is None else rng
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
                     [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)],
                     [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d]])


def make_mixed(fc, tissue_alpha, fiber_p, rotate):
    """Python re-implementation of dipy.sims._force_core.create_mixed_signal
    (installed dipy 1.13.0.dev0+git20261105.631bda8) with the two hard-coded
    priors exposed: tissue
    fractions ~ Dirichlet(tissue_alpha) (stock (2, 1, 1)) and fibre count
    ~ fiber_p (stock (0.1, 0.2, 0.7)). Same RNG call order, so the stock
    priors reproduce the compiled function exactly (gate G7). The WM/GM/CSF
    pool generators are the compiled stock ones."""

    def mixed(target_sphere, evecs, bingham_sf, odi_list, bvals, bvecs, multi_tensor_func,
              wm_threshold, tortuosity, two_fiber_min_angle=30.0, three_fiber_min_angle=60.0):
        _ROT[0] = _random_rotation(_state_rng()) if rotate else None
        n_dirs = target_sphere.shape[0]
        fractions = np.random.dirichlet(tissue_alpha).astype(np.float64)
        wm_fraction, gm_fraction, csf_fraction = (float(x) for x in fractions)
        num_fiber = int(np.random.choice([1, 2, 3], p=fiber_p))
        wm = fc.create_wm_signal(num_fiber, target_sphere, evecs, bingham_sf, odi_list, bvals,
                                 bvecs, multi_tensor_func, tortuosity, two_fiber_min_angle,
                                 three_fiber_min_angle)
        gm = fc.create_gm_signal(bvals, target_sphere)
        csf = fc.create_csf_signal(bvals, target_sphere)
        wm_label, wm_num_fib, wm_disp, wm_nd, wm_odf = wm[1], wm[2], wm[3], wm[5], wm[6]
        wm_d_par, wm_d_perp, fracs, f_ins = wm[7], wm[8], wm[9], wm[10]
        odi = wm_fraction * float(wm_disp) + gm_fraction * float(gm[3]) + csf_fraction * 1.0
        nd = wm_fraction * float(wm_nd) + gm_fraction * float(gm[5])
        combined = wm_fraction * wm[0] + gm_fraction * gm[0] + csf_fraction * csf[0]
        if wm_fraction > wm_threshold:
            combined_odf = 50.0 * wm_fraction * wm_odf
        else:
            wm_label = np.zeros(n_dirs, dtype=np.uint8)
            combined_odf = np.zeros(n_dirs, dtype=np.float16)
        ufa_wm = 0.0
        for k in range(wm_num_fib):  # fa_stick_zeppelin
            e = 1.0 - float(f_ins[k])
            num = float(wm_d_par) - e * float(wm_d_perp)
            den = (float(wm_d_par) ** 2 + 2.0 * e * e * float(wm_d_perp) ** 2) ** 0.5
            ufa_wm += num / den * float(fracs[k])
        frac_arr = np.zeros(3, dtype=np.float32)
        f_ins_arr = np.zeros(3, dtype=np.float32)
        for k in range(min(3, len(fracs))):
            frac_arr[k] = float(fracs[k])
        for k in range(min(3, len(f_ins))):
            f_ins_arr[k] = float(f_ins[k])
        return (combined, wm_label, wm_num_fib, odi, wm_fraction, gm_fraction, csf_fraction, nd,
                combined_odf.astype(np.float16), float(ufa_wm), float(ufa_wm * wm_fraction),
                frac_arr, float(wm_disp), float(wm_d_par), float(wm_d_perp), float(gm[7]),
                float(csf[7]), f_ins_arr)

    return mixed


@contextlib.contextmanager
def patched(btens_real, rotate, tissue_alpha=OLD_TIS, fiber_p=OLD_FIB):
    import dipy.sims._force_core as fc
    import dipy.sims._multi_tensor_omp as mto

    base = qf.make_oracle_kernel(btens_real)

    def kernel(mevals, evecs, fractions, bvals, bvecs):
        if _ROT[0] is not None:
            evecs = np.einsum("ij,njk->nik", _ROT[0], np.asarray(evecs, np.float64))
        return base(mevals, evecs, fractions, bvals, bvecs)

    orig_k, orig_c = mto.multi_tensor, fc.create_mixed_signal
    mixed = make_mixed(fc, np.asarray(tissue_alpha, np.float64), np.asarray(fiber_p, np.float64),
                       rotate)
    mto.multi_tensor, fc.create_mixed_signal = kernel, mixed
    try:
        yield
    finally:
        mto.multi_tensor, fc.create_mixed_signal = orig_k, orig_c
        _ROT[0] = None


# ---------------------------------------------------------------------------
# exact post-generation substitutions (signals are linear in each pool)
# ---------------------------------------------------------------------------
def b_shape(btens):
    """b = tr(B) and b_delta for axisymmetric b-tensors."""
    lam = np.linalg.eigvalsh(btens)
    b = lam.sum(1)
    bd = np.zeros(len(b))
    nz = b > 1e-6
    l1, l2, l3 = lam[:, 0], lam[:, 1], lam[:, 2]
    prolate = np.abs(l1 - l2) <= np.abs(l2 - l3)  # distinct eigenvalue is l3
    bd = np.where(prolate, (l3 - (l1 + l2) / 2), (l1 - (l2 + l3) / 2))
    bd = np.where(nz, bd / np.where(nz, b, 1), 0.0)
    assert np.all(np.minimum(np.abs(l1 - l2), np.abs(l2 - l3))[nz] < 1e-6 * b[nz] + 1e-9), \
        "non-axisymmetric b-tensor"
    return b, bd


def powder_stick(da, b, bd):
    """Orientation average of exp(-Da n'Bn) (stick, axisymmetric B), (N, M)."""
    x = da[:, None] * b[None]
    c = x * bd[None]
    pre = np.exp(-x * (1 - bd[None]) / 3)
    out = np.ones_like(x)
    pos, neg = c > 1e-10, c < -1e-10
    sp = np.sqrt(np.where(pos, c, 1.0))
    sn = np.sqrt(np.where(neg, -c, 1.0))
    out = np.where(pos, np.sqrt(np.pi) / 2 * erf(sp) / sp, out)
    out = np.where(neg, dawsn(sn) * np.exp(-c) / sn, out)
    return pre * out


def substitute_csf(sims, n_real, b_real, rng, lo, hi, d_gen):
    """Replace the generator's free-water ball (diffusivity d_gen) by one with
    a per-simulation diffusivity ~ U(lo, hi) on the real and probe columns."""
    csf = sims["csf_fraction"].astype(np.float64)
    d = rng.uniform(lo, hi, len(csf))
    bb = np.concatenate([b_real, [qf.B_PROBE]])
    cols = np.r_[np.arange(n_real), sims["signals"].shape[1] - 1]
    delta = 100.0 * csf[:, None] * (np.exp(-d[:, None] * bb[None]) - np.exp(-d_gen * bb[None]))
    sig = sims["signals"].astype(np.float64)
    sig[:, cols] += delta
    sims["signals"] = sig.astype(np.float32)
    sims["csf_d"] = d.astype(np.float32)
    return d


def substitute_gm(sims, btens_real, csf_d, rng, fn_range, da_range):
    """qf.apply_gm_neurites with the closed-form powder stick."""
    n_real = btens_real.shape[0]
    b, bd = b_shape(btens_real)
    u = qf._fibonacci_dirs(4000)
    V = qf._voigt6(np.einsum("di,dj->dij", u, u))
    v1 = V.mean(0)
    v2 = qf._sym21((V[:, :, None] * V[:, None, :]).mean(0)[None])[0]
    e6 = np.array([1, 1, 1, 0, 0, 0], dtype=np.float64)
    e21 = qf._sym21(np.outer(e6, e6)[None])[0]
    _, _, d = qf.simulation_moments(sims, n_real, csf_d=csf_d)
    gm = sims["gm_fraction"].astype(np.float64)
    n = len(gm)
    fn = rng.uniform(*fn_range, n)
    da = rng.uniform(*da_range, n)
    sig = sims["signals"].astype(np.float64)
    for s in range(0, n, 50000):
        sl = slice(s, s + 50000)
        stick = powder_stick(da[sl], b, bd)
        ball = np.exp(-d[sl, None] * b[None])
        sig[sl, :n_real] += 100.0 * (gm[sl] * fn[sl])[:, None] * (stick - ball)
    m1 = (fn * da)[:, None] * v1 + ((1 - fn) * d)[:, None] * e6
    m2 = (fn * da**2)[:, None] * v2 + ((1 - fn) * d**2)[:, None] * e21
    sig[:, n_real:n_real + qf.N_M1] += 100.0 * gm[:, None] * m1 * qf.M1_SCALE
    sig[:, n_real + qf.N_M1:n_real + qf.N_M1 + qf.N_M2] += 100.0 * gm[:, None] * m2 * qf.M2_SCALE
    sig[:, -1] = 0.0
    sims["signals"] = sig.astype(np.float32)
    sims["gm_fn"], sims["gm_da"], sims["gm_d_ec"] = (x.astype(np.float32) for x in (fn, da, d))


def remix_tissue(sims, n_real, b_real, rng, alpha, d_csf_gen, gm_range, f_new=None):
    """Exact re-composition of each simulation with new tissue fractions. Where the
    generator's GM fraction is < 0.01 its ball diffusivity is not resolvable
    from the probe column and is redrawn from the GM prior."""
    sig = sims["signals"].astype(np.float64)
    wm = sims["wm_fraction"].astype(np.float64)
    gm = sims["gm_fraction"].astype(np.float64)
    csf = sims["csf_fraction"].astype(np.float64)
    _, _, d_gm_old = qf.simulation_moments(sims, n_real, csf_d=d_csf_gen)
    d_gm = np.where(gm < 0.01, rng.uniform(*gm_range, len(gm)), d_gm_old)
    n = len(wm)
    if f_new is None:
        f_new = rng.dirichlet(alpha, n)
    w2, g2, c2 = f_new[:, 0], f_new[:, 1], f_new[:, 2]
    s_gm = 100.0 * np.exp(-d_gm[:, None] * b_real[None])
    s_csf = 100.0 * np.exp(-d_csf_gen * b_real)[None]
    s_gm_old = 100.0 * np.exp(-d_gm_old[:, None] * b_real[None])
    wm_real = (sig[:, :n_real] - gm[:, None] * s_gm_old - csf[:, None] * s_csf) / wm[:, None]
    wm_or = sig[:, n_real:-1] / wm[:, None]  # oracle moment columns: WM only
    sig[:, :n_real] = w2[:, None] * wm_real + g2[:, None] * s_gm + c2[:, None] * s_csf
    sig[:, n_real:-1] = w2[:, None] * wm_or
    sig[:, -1] = 100.0 * (g2 * np.exp(-qf.B_PROBE * d_gm) + c2 * np.exp(-qf.B_PROBE * d_csf_gen))
    icvf = sims["nd"] / wm
    wm_disp = (sims["dispersion"] - (1 - wm)) / wm
    sims["signals"] = sig.astype(np.float32)
    sims["nd"] = (w2 * icvf).astype(np.float32)
    sims["dispersion"] = (w2 * wm_disp + (1 - w2)).astype(np.float32)
    if "ufa_wm" in sims:
        sims["ufa_voxel"] = (w2 * sims["ufa_wm"]).astype(np.float32)
    for k, v in (("wm_fraction", w2), ("gm_fraction", g2), ("csf_fraction", c2)):
        sims[k] = v.astype(np.float32)


def resample_weights(sims, fibers, tissue):
    lw = np.zeros(len(sims["num_fibers"]))
    if fibers is not None:
        nf = sims["num_fibers"].astype(int)
        lw += np.log(np.asarray(fibers)[nf - 1] / OLD_FIB[nf - 1])
    if tissue is not None:
        f = np.clip(np.stack([sims[k] for k in ("wm_fraction", "gm_fraction",
                                                "csf_fraction")], 1).astype(np.float64), 1e-6, 1)
        lw += (np.log(f) * (np.asarray(tissue) - OLD_TIS)).sum(1)
    w = np.exp(lw - lw.max())
    return np.minimum(w, np.quantile(w, 0.999))


def generate(model, n, seed, ncpu):
    from dipy.reconst.force import FORCEModel

    cfg = MODELS[model]
    resamp = cfg.get("fibers") is not None or cfg.get("tissue") is not None
    n_pool = 3 * n if resamp else n
    if cfg.get("remix") is not None:
        n_pool = int(n_pool * 1.1)  # ~6 % of Dirichlet(2,1,1) draws have f_wm <= 0.15
    g = qs.gtab()
    timing = {}
    t0 = time.time()
    with patched(qs.BTENS, cfg.get("rotate", False), cfg.get("gen_tissue", OLD_TIS),
                 cfg.get("gen_fibers", OLD_FIB)):
        m = FORCEModel(qf.oracle_gtab(g))
        m.generate(num_simulations=n_pool, num_cpus=ncpu, seed=seed, use_cache=False,
                   compute_dti=False, diffusivity_config=dict(cfg["diff"]), verbose=False)
    sims = m.simulations
    timing["generator_s"] = time.time() - t0
    t1 = time.time()
    rng = np.random.default_rng(seed + 101)
    sims = {k: v for k, v in sims.items() if hasattr(v, "__len__") and len(v) == n_pool}
    if cfg.get("remix") is not None:
        ok = np.where(sims["wm_fraction"] > 0.15)[0]
        sims = {k: v[ok] for k, v in sims.items()}
    n_have = len(sims["signals"])
    if resamp:
        w = resample_weights(sims, cfg.get("fibers"), cfg.get("tissue"))
        keep = np.sort(rng.choice(n_have, n, replace=False, p=w / w.sum()))
    else:
        keep = np.arange(min(n, n_have))
    sims = {k: v[keep] for k, v in sims.items()}
    b_real, _ = b_shape(qs.BTENS)
    if cfg.get("remix") is not None:
        remix_tissue(sims, qs.N_COL, b_real, rng, cfg["remix"], cfg["diff"]["csf_d"],
                     cfg["diff"]["gm_d_iso_range"])
    csf_d = cfg["diff"]["csf_d"]
    if cfg.get("csf_d"):
        csf_d = substitute_csf(sims, qs.N_COL, b_real, rng, *cfg["csf_d"], csf_d)
    if cfg.get("gm"):
        substitute_gm(sims, qs.BTENS, csf_d, rng, cfg["gm"]["fn"], cfg["gm"]["da"])
    D6, M2, _ = qf.simulation_moments(sims, qs.N_COL, csf_d=csf_d, gm_in_oracle=bool(cfg.get("gm")))
    met = qf.qti_metrics_from_moments(D6, M2)
    # simulations with (numerically) no WM have an isotropic mean tensor: FA is 0/0
    met["fa"] = np.where(np.isfinite(met["fa"]), met["fa"], 0.0)
    out = {k: sims[k] for k in qs.STOCK + ("labels", "fraction_array", "ufa_wm")}
    for k in ("csf_d", "gm_fn", "gm_da", "gm_d_ec"):
        if k in sims:
            out[k] = sims[k]
    out["signals"] = np.ascontiguousarray(sims["signals"][:, :qs.N_COL], dtype=np.float32)
    out["D6"], out["M2"] = D6.astype(np.float32), M2.astype(np.float32)
    out.update({f"q_{k}": v.astype(np.float32) for k, v in met.items()})
    timing["post_s"] = time.time() - t1
    timing["total_s"] = time.time() - t0
    return out, timing, n_pool


if __name__ == "__main__":
    model, n, seed, ncpu = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    out, timing, n_pool = generate(model, n, seed, ncpu)
    name = f"{model}_{n // 1000}k_s{seed}"
    np.savez(f"{qs.ROOT}/libs/{name}.npz", **out)
    rec = {"lib": name, "model": model, "n": n, "n_pool": n_pool, "seed": seed, "cores": ncpu,
           **timing, "config": {k: (v if not isinstance(v, dict) else
                                    {kk: list(vv) if isinstance(vv, tuple) else vv
                                     for kk, vv in v.items()})
                                for k, v in MODELS[model].items()}}
    with open(f"{qs.ROOT}/results/gen_timings.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    q = {k: out[f"q_{k}"] for k in ("ufa", "md", "c_md")}
    print(f"{name}: {n} simulations (pool {n_pool}) in {timing['total_s']:.0f}s on {ncpu} cores; "
          f"uFA median {np.nanmedian(q['ufa']):.3f}, MD median {np.nanmedian(q['md']):.2e}, "
          f"C_MD median {np.nanmedian(q['c_md']):.3f}; nonfinite labels "
          f"{int(sum((~np.isfinite(out[f'q_{k}'])).sum() for k in qf.METRICS))}", flush=True)
