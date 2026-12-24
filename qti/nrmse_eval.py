"""Normalized RMSE for the b-tensor experiments (Extended Data Fig. 1b-d).

NRMSE per voxel = ||pred - meas|| / ||meas|| over the predicted volumes,
pooled over the 5 held-out folds (each held-out volume counts once); the
same definition as the 7T signal-fit panel. Medians per tissue.

Modes (QS_ROOT selects the subject, as in qs.py):
  s1   subject 1 TEST voxels (even slices): held-out directions for QTI-WLS,
       QTI+ (SDPdc) and FORCE libraries; LTE-only fit -> PTE for FORCE libraries
       (NRMSE over PTE volumes, powder-average relative error per PTE shell,
       shape-blind baseline = LTE powder mean of the same shell)
  s2   subject 2 slice Z (QS_ROOT=.../transfer): held-out directions only

Usage: nrmse_eval.py s1 NCPU LIB [LIB ...]
       nrmse_eval.py s2:Z NCPU LIB [LIB ...]
"""

import os
import json
import sys
import time

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qs  # noqa: E402

mode, ncpu, libs = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
if mode == "s1":
    sel = np.where(qs.Z % 2 == 0)[0]
else:
    sel = np.where(qs.Z == int(mode.split(":")[1]))[0]
V = qs.VOX[sel].astype(np.float64)
TIS = {t: qs.TISSUE[t][sel] for t in ("WM", "GM", "CSF", "all")}
B0 = qs.BVALS < 50
LTE, PTE = qs.BLOCK == "lte", qs.BLOCK == "pte"


def med(x):
    return {t: float(np.median(x[m]) * 100) for t, m in TIS.items()}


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


def cv_nrmse(predict):
    sse = np.zeros(len(V))
    ssm = np.zeros(len(V))
    for f in range(qs.N_FOLDS):
        te = qs.FOLD == f
        pred = predict(qs.FOLD != f)
        sse += np.sum((pred[:, te] - V[:, te]) ** 2, 1)
        ssm += np.sum(V[:, te] ** 2, 1)
    return np.sqrt(sse / ssm)


out, tim = {}, {}
for name, meth in (("QTI-WLS", "WLS"), ("QTI+ (SDPdc)", "SDPdc")):
    t0 = time.time()
    out[name] = {"heldout_nrmse_pct": med(cv_nrmse(lambda c, m=meth: qti_pred(c, m)))}
    tim[name] = time.time() - t0
    print(name, out[name], f"{tim[name]:.0f}s", flush=True)

if mode == "s1":
    # shape-blind baseline: LTE powder mean of the same shell predicts the PTE powder mean
    base = {}
    for b in (1000, 2000):
        sh = np.abs(qs.BVALS - b) < 50
        meas = V[:, PTE & sh].mean(1)
        base[b] = np.abs(V[:, LTE & sh].mean(1) - meas) / meas
    out["shape-blind baseline"] = {f"lte2pte_powder_relerr_pct_b{b}": med(e) for b, e in base.items()}

for name in libs:
    L = qs.load_lib(name)
    t0 = time.time()
    out[name] = {"heldout_nrmse_pct": med(cv_nrmse(lambda c: qs.Force(L, c).fit(V)["pred"]))}
    if mode == "s1":
        pred = qs.Force(L, B0 | LTE).fit(V)["pred"]
        e = np.sqrt(np.sum((pred[:, PTE] - V[:, PTE]) ** 2, 1) / np.sum(V[:, PTE] ** 2, 1))
        out[name]["lte2pte_nrmse_pct"] = med(e)
        for b in (1000, 2000):
            sh = PTE & (np.abs(qs.BVALS - b) < 50)
            meas = V[:, sh].mean(1)
            out[name][f"lte2pte_powder_relerr_pct_b{b}"] = med(np.abs(pred[:, sh].mean(1) - meas) / meas)
    tim[name] = time.time() - t0
    print(name, out[name], f"{tim[name]:.0f}s", flush=True)
    del L

json.dump({"mode": mode, "voxels": {t: int(m.sum()) for t, m in TIS.items()},
           "definition": "per-voxel ||pred-meas||/||meas|| over predicted volumes, pooled over folds; "
                         "tissue medians x100",
           "results": out, "seconds": tim},
          open(f"{qs.ROOT}/results/nrmse_{mode.replace(':', '_z')}.json", "w"), indent=1)
print("ALL DONE", flush=True)
