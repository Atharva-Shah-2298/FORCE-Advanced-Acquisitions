"""In-silico accuracy vs exact ground truth on the measured 121-volume protocol.

Test sets (20k voxels each, exact QTI truth from DTD moments):
  old-prior  simulations from the stock-prior generator (model 'default', seed 2)
  new-prior  simulations from the new-prior generator (seed 2; library uses seed 1)
  ood        independent numpy generator of qti_lte_pte/eval_sim.py (Watson-
             dispersed stick+zeppelin, GM neurites + restricted-like slow
             soma ball D 0.1-0.4 + extracellular, free water 2.8-3.1) --
             outside both libraries; copied truth file sim_ood_truth.npz
Rician noise at SNR(b0) inf / 80 (this dataset) / 50 / 20.
Methods: FORCE stock matching (k=50, beta=2000) with the old and new
libraries; DIPY QTI WLS (all voxels) and SDPdc = QTI+ (3000-voxel subset).
Metrics per parameter: MAE, RMSE, bias, Spearman rho, implausible fraction.

Usage: sim.py OLD_LIB NEW_LIB NEW_MODEL NCPU
  NEW_MODEL: a gen_lib.py model name, or lib:<name> = held-out simulations of the
  new prior from a separately seeded library file (empirical-Bayes v4)
"""

import os
import json
import sys
import time

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_lib as gl  # noqa: E402
import qs  # noqa: E402
import qti_force as qf  # noqa: E402

N_TEST = 20000
SNRS = (None, 80, 50, 20)


def add_noise(E, snr, rng):
    if snr is None:
        return E.copy()
    s = 1.0 / snr
    return np.sqrt((E + s * rng.normal(size=E.shape)) ** 2 + (s * rng.normal(size=E.shape)) ** 2)


def score(est, truth, idx=None):
    out = {}
    for k in qs.REPORT:
        t = truth[k] if idx is None else truth[k][idx]
        e = np.asarray(est[k], dtype=np.float64)
        bad = ~np.isfinite(e)
        e = np.where(bad, np.nanmedian(e), e)
        err = e - t
        out[k] = {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err**2))),
                  "bias": float(np.mean(err)), "rho": float(spearmanr(e, t)[0]),
                  "nonfinite": float(bad.mean())}
        if f"unc_{k}" in est:
            out[k]["unc_median"] = float(np.median(est[f"unc_{k}"]))
    u, c = np.asarray(est["ufa"]), np.asarray(est["c_md"])
    out["implausible"] = float(np.mean(~np.isfinite(u) | (u > 1) | (u < 0) | ~np.isfinite(c)
                                       | (c < 0)))
    return out


def _fit(m, v):
    return m.fit(v).params


if __name__ == "__main__":
    old_lib, new_lib, new_model, ncpu = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    from dipy.reconst.qti import QtiModel

    rng = np.random.default_rng(42)
    sets = {}
    for tag, model in (("old-prior", "default"), ("new-prior", new_model)):
        if model.startswith("lib:"):
            T = qs.load_lib(model[4:], N_TEST)
        else:
            T, _, _ = gl.generate(model, N_TEST, 2, ncpu)
        sets[tag] = (T["signals"].astype(np.float64) / 100.0,
                     {k: T[f"q_{k}"].astype(np.float64) for k in qf.METRICS})
    O = np.load(f"{qs.ROOT}/orig/sim_ood_truth.npz")
    sets["ood"] = (O["sig"].astype(np.float64), {k: O[k].astype(np.float64) for k in qf.METRICS})
    ests = {"FORCE-old": qs.Force(qs.load_lib(old_lib), np.ones(qs.N_COL, bool)),
            "FORCE-new": qs.Force(qs.load_lib(new_lib), np.ones(qs.N_COL, bool))}
    G = qs.gtab()
    sub = rng.choice(N_TEST, 3000, replace=False)
    results, timing = {}, {}
    for sname, (E, truth) in sets.items():
        for snr in SNRS:
            Y = add_noise(E, snr, rng)
            key = f"{sname}|snr{'inf' if snr is None else snr}"
            results[key] = {}
            t0 = time.time()
            p = QtiModel(G, fit_method="WLS").fit(Y).params
            timing.setdefault("QTI-WLS", []).append(time.time() - t0)
            results[key]["QTI-WLS"] = score(qf.qti_metrics(p), truth)
            t0 = time.time()
            m = QtiModel(G, fit_method="SDPdc", cvxpy_solver="CLARABEL")
            ch = np.array_split(sub, ncpu * 8)
            ps = np.concatenate(Parallel(n_jobs=ncpu)(delayed(_fit)(m, Y[c]) for c in ch))
            timing.setdefault("QTI+ (SDPdc) 3k", []).append(time.time() - t0)
            results[key]["QTI+ (SDPdc, 3k)"] = score(qf.qti_metrics(ps), truth, sub)
            for name, est in ests.items():
                t0 = time.time()
                r = est.fit(Y)
                timing.setdefault(name, []).append(time.time() - t0)
                results[key][name] = score(r, truth)
            print(f"{key}: " + " | ".join(
                f"{mn}: uFA {r['ufa']['mae']:.3f}/{r['ufa']['rho']:.2f} CMD {r['c_md']['mae']:.3f}"
                f"/{r['c_md']['rho']:.2f} MD {r['md']['mae'] * 1e3:.3f}/{r['md']['rho']:.2f} "
                f"Cc {r['c_c']['mae']:.3f}"
                for mn, r in results[key].items()), flush=True)
    results["_timing_s_mean_per_20k"] = {k: float(np.mean(v)) for k, v in timing.items()}
    results["_cores"] = ncpu
    json.dump(results, open(f"{qs.ROOT}/results/sim_results.json", "w"), indent=1)
    print("ALL DONE", flush=True)
