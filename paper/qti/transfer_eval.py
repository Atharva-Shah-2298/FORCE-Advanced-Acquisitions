"""Cross-subject transfer on one axial slice of subject 2 (DIB2019; run with
QS_ROOT=.../qti_stock/transfer). Stock matching (k=50, beta=2000).

Per method (FORCE libraries; QTI-WLS; QTI+ = SDPdc):
  heldout   5-fold held-out LTE/PTE directions (b0 + STE always fitted),
            RMSE % S0 per tissue
  ste       fit b0 + LTE + PTE, predict all 200 never-seen STE volumes
  lte2pte   fit b0 + LTE, predict all PTE volumes (FORCE only; QTI is not
            identifiable from LTE alone) + shape-blind baseline (LTE powder
            mean of the same shell)
  rho       Spearman vs QTI+ (all 377 volumes) with QTI-apparent simulation labels
Usage: transfer_eval.py Z NCPU LIB [LIB ...]
"""

import os
import json
import sys
import time

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import apparent as ap  # noqa: E402
import qs  # noqa: E402
import qti_force as qf  # noqa: E402

z, ncpu = int(sys.argv[1]), int(sys.argv[2])
libs = sys.argv[3:]
sel = np.where(qs.Z == z)[0]
V = qs.VOX[sel].astype(np.float64)
s0 = qs.S0[sel]
TIS = {t: qs.TISSUE[t][sel] for t in ("WM", "GM", "CSF", "all")}
B0 = qs.BVALS < 50
LTE, PTE, STE = (qs.BLOCK == g for g in ("lte", "pte", "ste"))
Q = np.load(f"{qs.ROOT}/orig/qti_maps.npz")
SDP = {k: Q[f"sdp_{k}"][sel] for k in qs.REPORT}


def med(e):
    return {t: float(np.median(e[m]) * 100) for t, m in TIS.items()}


def rmse(pred, cols):
    return np.sqrt(np.mean((pred[:, cols] - V[:, cols]) ** 2, 1)) / s0


def _fit(m, v):
    return m.fit(v).params


def qti_pred(cols, method):
    from dipy.reconst.qti import QtiFit, QtiModel

    m = QtiModel(qs.gtab(cols), fit_method=method, cvxpy_solver="CLARABEL")
    if method == "SDPdc":
        ch = np.array_split(np.arange(len(V)), ncpu * 8)
        p = np.concatenate(Parallel(n_jobs=ncpu)(delayed(_fit)(m, V[c][:, cols]) for c in ch))
    else:
        p = m.fit(V[:, cols]).params
    return np.nan_to_num(QtiFit(p).predict(qs.gtab()), nan=0.0, posinf=0.0)


out, tim = {}, {}
for name, meth in (("QTI-WLS", "WLS"), ("QTI+ (SDPdc)", "SDPdc")):
    t0 = time.time()
    err = np.mean([rmse(qti_pred(qs.FOLD != f, meth), qs.FOLD == f) for f in range(qs.N_FOLDS)], 0)
    ste = rmse(qti_pred(~STE, meth), STE)
    tim[name] = {"seconds": time.time() - t0, "cores": ncpu if meth == "SDPdc" else 1,
                 "voxels": len(sel), "fits": qs.N_FOLDS + 1}
    out[name] = {"heldout": med(err), "ste": med(ste)}
    print(name, out[name], flush=True)
lte_fit = B0 | LTE
base = np.zeros(len(V))
for b in np.unique(np.round(qs.BVALS[PTE], -2)):
    sh = np.abs(qs.BVALS - b) < 50
    base += ((V[:, PTE & sh].mean(1) - V[:, LTE & sh].mean(1)) / s0) ** 2 * (PTE & sh).sum()
out["shape-blind baseline"] = {"lte2pte": med(np.sqrt(base / PTE.sum()))}
for name in libs:
    L = qs.load_lib(name)
    t0 = time.time()
    err = []
    for f in range(qs.N_FOLDS):
        r = qs.Force(L, qs.FOLD != f).fit(V)
        err.append(rmse(r["pred"], qs.FOLD == f))
    t_cv = time.time() - t0
    ste = rmse(qs.Force(L, ~STE).fit(V)["pred"], STE)
    l2p = rmse(qs.Force(L, lte_fit).fit(V)["pred"], PTE)
    A, bad = ap.apparent(name, L)
    for k in qf.METRICS:
        L[f"q_{k}"] = A[k]
    t1 = time.time()
    f_all = qs.Force(L, np.ones(qs.N_COL, bool)).fit(V)
    tim[name] = {"cv_seconds_5_folds": t_cv, "full_fit_seconds": time.time() - t1, "cores": ncpu,
                 "voxels": len(sel), "simulations": len(L["signals"])}
    rho = {}
    for k in qs.REPORT:
        for t, m in TIS.items():
            ok = m & np.isfinite(SDP[k])
            rho[f"{k}|{t}"] = float(spearmanr(f_all[k][ok], SDP[k][ok])[0])
    out[name] = {"heldout": med(np.mean(err, 0)), "ste": med(ste), "lte2pte": med(l2p),
                 "rho_vs_qtiplus_apparent": rho,
                 "median_apparent": {f"{k}|{t}": float(np.median(f_all[k][m]))
                                     for k in qs.REPORT for t, m in TIS.items()},
                 "median_qtiplus": {f"{k}|{t}": float(np.nanmedian(SDP[k][m]))
                                    for k in qs.REPORT for t, m in TIS.items()},
                 "apparent_label_nonfinite_frac": bad}
    print(name, {k: v for k, v in out[name].items() if k in ("heldout", "ste", "lte2pte")},
          {k: round(v, 3) for k, v in rho.items() if k.endswith("|all")}, flush=True)
    del L
json.dump({"slice": z, "voxels": {t: int(m.sum()) for t, m in TIS.items()},
           "noise_sigma_pct": {t: float(np.median(qs.SIGMA / s0[m]) * 100) for t, m in TIS.items()},
           "results": out, "timing": tim},
          open(f"{qs.ROOT}/results/transfer_eval_z{z}.json", "w"), indent=1)
print("ALL DONE", flush=True)
