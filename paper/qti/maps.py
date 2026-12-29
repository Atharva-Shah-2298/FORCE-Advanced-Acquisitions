"""Whole-brain maps (235,990 mask voxels), comparator agreement, bounds and
held-out-encoding prediction.

FORCE (stock matching, k=50, beta=2000) with each library:
  full      b0 + 60 LTE + 60 PTE (121 vol) -> maps, uncertainty, entropy
  lte_only  b0 + 60 LTE (61 vol)           -> predicts the never-seen PTE
                                              volumes (held-out encoding)
QTI: DIPY WLS refitted here (timed); QTI+ (SDPdc) maps from qti_lte_pte
prep_qti.py (orig/qti_maps.npz; 392 s on 24 cores, grg1) unless --sdp.

Usage: maps.py NCPU OLD_LIB NEW_LIB [--sdp]
"""

import os
import json
import sys
import time

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qs  # noqa: E402
import qti_force as qf  # noqa: E402

Z_SLICE = 33
V = qs.VOX.astype(np.float64)
B0 = qs.BVALS < 50
LTE_ONLY = B0 | (qs.BLOCK == "lte")
SHELL = {(g, b): (qs.BLOCK == g) & (np.abs(qs.BVALS - b) < 50) for g in ("lte", "pte")
         for b in (1000, 2000)}


def _fit(m, v):
    return m.fit(v).params


def spear(a, b, m):
    ok = m & np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[ok], b[ok])[0])


if __name__ == "__main__":
    ncpu, old, new = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    from dipy.reconst.qti import QtiModel

    timing, metrics, vec = {}, {}, {}
    # ---- QTI ------------------------------------------------------------
    t0 = time.time()
    p = QtiModel(qs.gtab(), fit_method="WLS").fit(V).params
    timing["qti_wls_fit"] = {"seconds": time.time() - t0, "cores": ncpu, "gpu": False,
                             "voxels": len(V)}
    qti = {"QTI-WLS": qf.qti_metrics(p)}
    if "--sdp" in sys.argv:
        t0 = time.time()
        m = QtiModel(qs.gtab(), fit_method="SDPdc", cvxpy_solver="CLARABEL")
        ch = np.array_split(np.arange(len(V)), ncpu * 32)
        ps = np.concatenate(Parallel(n_jobs=ncpu)(delayed(_fit)(m, V[c]) for c in ch))
        timing["qti_sdpdc_fit"] = {"seconds": time.time() - t0, "cores": ncpu, "gpu": False,
                                   "voxels": len(V)}
        qti["QTI+"] = qf.qti_metrics(ps)
    else:
        Q = np.load(f"{qs.ROOT}/orig/qti_maps.npz")
        qti["QTI+"] = {k: Q[f"sdp_{k}"].astype(np.float64) for k in qf.METRICS}
        timing["qti_sdpdc_fit"] = {"seconds": 392.0, "cores": 24, "gpu": False,
                                   "voxels": len(V), "source": "grg1 qti_lte_pte/prep_qti.log"}
    for q, M in qti.items():
        u, c = M["ufa"], M["c_md"]
        metrics[f"{q}|nonphysical_frac"] = float(np.mean(~np.isfinite(u) | (u > 1) | (u < 0)
                                                         | ~np.isfinite(c) | (c < 0)))
        metrics[f"{q}|at_bound_frac"] = float(np.mean((u >= 0.999) | (np.abs(c) <= 1e-4)))
        for k in qs.REPORT:
            vec[f"{q}__{k}"] = M[k]
    # ---- FORCE ----------------------------------------------------------
    for tag, name in (("old", old), ("new", new)):
        L = qs.load_lib(name)
        rng_lab = {k: (float(np.nanmin(L[f"q_{k}"])), float(np.nanmax(L[f"q_{k}"])))
                   for k in qs.REPORT}
        t0 = time.time()
        est = qs.Force(L, np.ones(qs.N_COL, bool))
        t_idx = time.time() - t0
        t0 = time.time()
        r = est.fit(V)
        timing[f"force_{tag}_match_full"] = {"seconds": time.time() - t0, "index_s": t_idx,
                                             "cores": ncpu, "gpu": False, "voxels": len(V),
                                             "simulations": len(L["signals"]), "volumes": qs.N_COL}
        for k in list(qs.REPORT) + ["wm_fraction", "gm_fraction", "csf_fraction", "entropy"] + \
                [f"unc_{k}" for k in qs.REPORT if f"unc_{k}" in r] + ["unc_csf_fraction"]:
            vec[f"force_{tag}__{k}"] = r[k]
        s0 = qs.S0
        vec[f"force_{tag}__rmse_fit"] = np.sqrt(np.mean((r["pred"] - V) ** 2, 1)) / s0
        for k in qs.REPORT:
            lo, hi = rng_lab[k]
            span = hi - lo
            metrics[f"force_{tag}|{k}|at_library_bound_frac"] = float(np.mean(
                (r[k] <= lo + 1e-3 * span) | (r[k] >= hi - 1e-3 * span)))
        metrics[f"force_{tag}|nonphysical_frac"] = float(np.mean((r["ufa"] > 1) | (r["ufa"] < 0)
                                                                 | (r["c_md"] < 0)))
        # held-out encoding: LTE-only fit predicts PTE
        est = qs.Force(L, LTE_ONLY)
        t0 = time.time()
        rl = est.fit(V)
        timing[f"force_{tag}_match_lte_only"] = {"seconds": time.time() - t0, "cores": ncpu,
                                                 "gpu": False, "voxels": len(V)}
        pte = qs.BLOCK == "pte"
        e_all = np.sqrt(np.mean((rl["pred"][:, pte] - V[:, pte]) ** 2, 1)) / s0
        for t in ("WM", "GM", "all"):
            m = qs.TISSUE[t]
            metrics[f"force_{tag}|heldout_enc_LTE->PTE|rmse_pct_S0|{t}"] = float(
                np.median(e_all[m]) * 100)
            for b in (1000, 2000):
                meas = V[:, SHELL["pte", b]].mean(1) / s0
                pr = rl["pred"][:, SHELL["pte", b]].mean(1) / s0
                base = V[:, SHELL["lte", b]].mean(1) / s0
                metrics[f"force_{tag}|heldout_enc_LTE->PTE{b}|powder_abs_err_pct|{t}"] = float(
                    np.median(np.abs(pr - meas)[m]) * 100)
                metrics[f"shape_blind|heldout_enc_LTE->PTE{b}|powder_abs_err_pct|{t}"] = float(
                    np.median(np.abs(base - meas)[m]) * 100)
        del est, L
        for q in qti:
            for k in qs.REPORT:
                for t in ("WM", "GM", "all"):
                    metrics[f"rho_force_{tag}_vs_{q}|{k}|{t}"] = spear(
                        r[k], qti[q][k], qs.TISSUE[t])
        print(f"{tag}: " + " ".join(f"{k} rho(QTI+) {metrics[f'rho_force_{tag}_vs_QTI+|{k}|all']:.3f}"
                                    for k in qs.REPORT), flush=True)
        print(f"{tag}: timing {timing[f'force_{tag}_match_full']}", flush=True)
    for k in qs.REPORT:
        for t in ("WM", "GM", "all"):
            metrics[f"rho_QTI-WLS_vs_QTI+|{k}|{t}"] = spear(qti["QTI-WLS"][k], qti["QTI+"][k],
                                                             qs.TISSUE[t])
    np.savez(f"{qs.ROOT}/results/maps_vectors.npz",
             **{k: np.asarray(v, np.float32) for k, v in vec.items()})
    # slice
    sl = {}
    zsel = qs.Z == Z_SLICE
    shape = qs.MASK.shape[:2]
    xy = np.nonzero(qs.MASK)
    for k, v in vec.items():
        img = np.full(shape, np.nan, np.float32)
        img[xy[0][zsel], xy[1][zsel]] = np.asarray(v)[zsel]
        sl[k] = img
    for t in ("wm", "gm", "csf"):
        img = np.zeros(shape, np.float32)
        img[xy[0][zsel], xy[1][zsel]] = qs.TISSUE[t.upper()][zsel]
        sl[t] = img
    sl["mask"] = qs.MASK[:, :, Z_SLICE].astype(np.float32)
    np.savez(f"{qs.ROOT}/results/maps_slice.npz", **sl)
    json.dump({"metrics": metrics, "timing": timing}, open(f"{qs.ROOT}/results/maps.json", "w"),
              indent=1)
    print("ALL DONE", flush=True)
