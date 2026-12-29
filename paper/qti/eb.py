"""Empirical-Bayes FORCE library (v4).

The prior over the generator family's continuous parameters is learned from
the TUNE split only (odd axial slices; TEST = even slices is never touched):

  fit  multistart NLLS of the forward model (fwd.py; three Watson-dispersed
       stick+zeppelin fibres + GM ball + free-water ball, the stock generator
       family with continuous parameters) on a random subset of TUNE voxels,
       all 121 volumes  -> results/eb_params_<tag>.npz
  lib  simulations = fitted TUNE parameter vectors resampled with a Gaussian kernel
       (KDE jitter: fibre axes rotated by N(0, 6 deg), log-diffusivities and
       log-kappa +-N(0, 0.08 / 0.3), logit fractions +-N(0, 0.3)), simulated
       with the same forward model; exact DTD-moment QTI labels from the
       same compartments, stock FORCE labels (fractions, NDI, ODI, fibre
       count) -> libs/<name>.npz in the gen_lib.py format.

Usage: eb.py fit TAG OPTS_JSON N_VOX NCPU [EXCLUDE_SLICES]
       eb.py lib TAG N_SIMULATIONS SEED NCPU NAME [BW]   (BW scales all KDE jitter sds)
       eb.py concat NAME LIB[~N][@csf] ...         (union library; @csf keeps only
                                                    free-water-dominant simulations, f_csf > 0.5)
"""

import os
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decomp as dc  # noqa: E402
import fwd  # noqa: E402
import qs  # noqa: E402
import qti_force as qf  # noqa: E402

ALL = np.ones(qs.N_COL, bool)
OPTS = None
NAMES = None


def _fit_one(args):
    y, e1, e2, seed = args
    rng = np.random.default_rng(seed)
    lo, hi = fwd.bounds(NAMES)
    best = None
    for x0 in dc.inits(NAMES, y, e1, e2, rng)[:2]:
        x0 = np.clip(x0, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
        r = least_squares(lambda p: fwd.predict(p, NAMES) - y, x0, bounds=(lo, hi),
                          x_scale="jac", max_nfev=60)
        if best is None or r.cost < best.cost:
            best = r
    return best.x, float(np.sqrt(2 * best.cost / len(y)))


def fit(tag, opts, n_vox, ncpu, exclude=()):
    """exclude: odd slices left out of the seed pool (the iteration slice 33,
    so prior selection on slice 33 is not evaluated on its own seeds)."""
    global OPTS, NAMES
    OPTS, NAMES = opts, fwd.layout(**opts)
    rng = np.random.default_rng(11)
    tune = np.where((qs.Z % 2 == 1) & ~np.isin(qs.Z, exclude))[0]
    sel = np.sort(rng.choice(tune, n_vox, replace=False))
    V = qs.VOX[sel].astype(np.float64)
    from dipy.reconst.dti import TensorModel

    lte = (qs.BLOCK == "lte") | (qs.BVALS < 50)
    ev = TensorModel(qs.gtab(lte)).fit(V[:, lte]).evecs
    t0 = time.time()
    with Pool(ncpu) as pool:
        R = pool.map(_fit_one, [(V[i], ev[i][:, 0], ev[i][:, 1], i) for i in range(len(V))],
                     chunksize=4)
    P = np.array([r[0] for r in R])
    rm = np.array([r[1] for r in R]) / qs.S0[sel]
    np.savez(f"{qs.ROOT}/results/eb_params_{tag}.npz", params=P, names=np.array(NAMES), sel=sel,
             rmse=rm, opts=json.dumps(opts), exclude=np.array(exclude), seconds=time.time() - t0,
             cores=ncpu)
    print(f"fit {tag}: {len(sel)} TUNE voxels in {time.time() - t0:.0f}s on {ncpu} cores; "
          f"median fit RMSE {np.median(rm) * 100:.3f} % S0", flush=True)


# ---------------------------------------------------------------------------
def _rot_small(v, rng, sd):
    ax = np.cross(v, rng.normal(size=3))
    ax /= np.linalg.norm(ax)
    a = rng.normal() * sd
    return v * np.cos(a) + np.cross(ax, v) * np.sin(a) + ax * np.dot(ax, v) * (1 - np.cos(a))


def jitter(p, names, rng, bw=1.0):
    d = dict(zip(names, p))
    out = dict(d)
    logit = lambda x: np.log(np.clip(x, 1e-4, 1 - 1e-4) / (1 - np.clip(x, 1e-4, 1 - 1e-4)))  # noqa: E731
    expit = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
    for n in names:
        b = fwd._base(n)
        if b in ("f_wm", "g_share", "f_in", "w1", "w2"):
            out[n] = expit(logit(d[n]) + 0.3 * bw * rng.normal())
        elif b in ("d_gm", "d_csf", "Da", "De_par", "De_perp", "Da_perp"):
            out[n] = d[n] * np.exp(0.08 * bw * rng.normal())
        elif b == "logk":
            out[n] = d[n] + 0.3 * bw * rng.normal()
        elif b in ("s_pte", "b_pte"):
            out[n] = d[n] * np.exp(0.01 * bw * rng.normal())
    i = 0
    while f"th{i}" in d:
        v = _rot_small(fwd.sph(d[f"th{i}"], d[f"ph{i}"]), rng, np.radians(6) * bw)
        out[f"th{i}"], out[f"ph{i}"] = np.arccos(np.clip(v[2], -1, 1)), np.arctan2(v[1], v[0])
        i += 1
    lo, hi = fwd.bounds(names)
    return np.clip(np.array([out[n] for n in names]), lo, hi)


def simulation(p, names):
    """signal (S0 = 1), exact DTD moments (D6, M2 in mm^2/s units), stock labels."""
    d = dict(zip(names, p))
    d["logS0"] = 0.0
    sig = fwd.predict(np.array([d[n] for n in names]), names)
    nfib = sum(1 for n in names if n.startswith("f_in"))
    w = {1: lambda: [1.0], 2: lambda: [d["w1"], 1 - d["w1"]],
         3: lambda: [d["w1"], (1 - d["w1"]) * d["w2"], (1 - d["w1"]) * (1 - d["w2"])]}[nfib]()
    fwm = d["f_wm"]
    fgm, fcsf = (1 - fwm) * d["g_share"], (1 - fwm) * (1 - d["g_share"])
    e6 = np.array([1, 1, 1, 0, 0, 0], dtype=np.float64)
    tens, wts = [], []
    odi = nd = 0.0
    for i in range(nfib):
        n = fwd.watson_dirs(fwd.sph(d[f"th{i}"], d[f"ph{i}"]), np.exp(d[f"logk{i}"]))
        nn = qf._voigt6(np.einsum("ki,kj->kij", n, n))
        da = d.get(f"Da{i}", d.get("Da"))
        dpp = d.get(f"De_perp{i}", d.get("De_perp"))
        dep = d.get(f"De_par{i}", d.get("De_par", da))
        dap = d.get("Da_perp", 0.0)
        fi = d[f"f_in{i}"]
        for lpar, lperp, f in ((da, dap, fi), (dep, dpp, 1 - fi)):
            tens.append(lperp * e6[None] + (lpar - lperp) * nn)
            wts.append(np.full(len(n), fwm * w[i] * f / len(n)))
        odi += w[i] * 2 / np.pi * np.arctan(1 / np.exp(d[f"logk{i}"]))
        nd += w[i] * fi
    for dd, f in ((d["d_gm"], fgm), (d["d_csf"], fcsf)):
        tens.append(dd * e6[None])
        wts.append(np.array([f]))
    T, W = np.concatenate(tens), np.concatenate(wts)
    D6 = W @ T
    M2 = qf._sym21(np.einsum("k,ki,kj->ij", W, T, T)[None])[0]
    nf = int(sum(1 for x in w if x > 0.1))
    stock = {"wm_fraction": fwm, "gm_fraction": fgm, "csf_fraction": fcsf, "nd": fwm * nd,
             "dispersion": fwm * odi + (1 - fwm), "num_fibers": max(nf, 1),
             "ufa_wm": 0.0, "csf_d": d["d_csf"]}
    return sig, D6, M2, stock, np.array((w + [0, 0, 0])[:3])


def _lib_chunk(args):
    P, names, seed, n, bw = args
    rng = np.random.default_rng(seed)
    out = {"signals": [], "D6": [], "M2": [], "fraction_array": []}
    st = {}
    for _ in range(n):
        p = jitter(P[rng.integers(len(P))], names, rng, bw)
        s, D6, M2, stock, fr = simulation(p, names)
        out["signals"].append(s)
        out["D6"].append(D6)
        out["M2"].append(M2)
        out["fraction_array"].append(fr)
        for k, v in stock.items():
            st.setdefault(k, []).append(v)
    out = {k: np.array(v) for k, v in out.items()}
    out.update({k: np.array(v) for k, v in st.items()})
    return out


def concat(name, parts):
    Ls = []
    for p in parts:
        p, _, filt = p.partition("@")
        lname, _, cap = p.partition("~")
        L = qs.load_lib(lname, int(cap) if cap else None)
        if filt == "csf":
            keep = L["csf_fraction"] > 0.5
            L = {k: v[keep] for k, v in L.items()}
        Ls.append(L)
    keys = set.intersection(*(set(L) for L in Ls))
    out = {}
    for k in keys:
        arrs = [L[k] for L in Ls]
        if k == "labels":
            arrs = [a[:, :1] * 0 for a in arrs]
        out[k] = np.concatenate(arrs)
    # interleave so that any first-N subset keeps the mixing proportions
    perm = np.random.default_rng(0).permutation(len(out["signals"]))
    np.savez(f"{qs.ROOT}/libs/{name}.npz", **{k: v[perm] for k, v in out.items()})
    print(f"concat {name}: {len(perm)} simulations from {parts}", flush=True)


def lib(tag, n_simulations, seed, ncpu, name, bw=1.0):
    E = np.load(f"{qs.ROOT}/results/eb_params_{tag}.npz")
    P, names = E["params"], [str(x) for x in E["names"]]
    t0 = time.time()
    nchunk = ncpu * 20
    sizes = [n_simulations // nchunk + (1 if i < n_simulations % nchunk else 0) for i in range(nchunk)]
    with Pool(ncpu) as pool:
        parts = pool.map(_lib_chunk, [(P, names, seed * 100000 + i, s, bw)
                                      for i, s in enumerate(sizes)])
    L = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    t_sim = time.time() - t0
    met = qf.qti_metrics_from_moments(L["D6"], L["M2"])
    met["fa"] = np.where(np.isfinite(met["fa"]), met["fa"], 0.0)
    out = {"signals": (100.0 * L["signals"]).astype(np.float32),
           "D6": L["D6"].astype(np.float32), "M2": L["M2"].astype(np.float32),
           "fraction_array": L["fraction_array"].astype(np.float32),
           "labels": np.zeros((n_simulations, 1), np.uint8)}
    for k in ("wm_fraction", "gm_fraction", "csf_fraction", "nd", "dispersion", "num_fibers",
              "ufa_wm", "csf_d"):
        out[k] = L[k].astype(np.float32)
    out.update({f"q_{k}": v.astype(np.float32) for k, v in met.items()})
    np.savez(f"{qs.ROOT}/libs/{name}.npz", **out)
    rec = {"lib": name, "model": f"empirical-Bayes ({tag})", "n": n_simulations, "n_pool": n_simulations,
           "seed": seed, "cores": ncpu, "generator_s": t_sim, "post_s": time.time() - t0 - t_sim,
           "total_s": time.time() - t0, "config": {"eb_tag": tag, "seeds": int(len(P)), "bw": bw}}
    with open(f"{qs.ROOT}/results/gen_timings.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(f"lib {name}: {n_simulations} simulations from {len(P)} TUNE seeds in {time.time() - t0:.0f}s; "
          f"uFA median {np.nanmedian(met['ufa']):.3f}, nonfinite "
          f"{int(sum((~np.isfinite(v)).sum() for v in met.values()))}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit(sys.argv[2], json.loads(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]),
            tuple(int(z) for z in sys.argv[6].split(",")) if len(sys.argv) > 6 else ())
    elif sys.argv[1] == "concat":
        concat(sys.argv[2], sys.argv[3:])
    else:
        lib(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6],
            float(sys.argv[7]) if len(sys.argv) > 7 else 1.0)
