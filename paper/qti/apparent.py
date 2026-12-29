"""QTI-apparent labels: the same libraries, the same stock matching, but each
simulation labelled with what DIPY QTI (WLS) reports for its noise-free signal on
this protocol (instead of the exact DTD moments). Exact labels include
cumulants that b <= 2000 cannot see (free-water variance), so exact C_MD / MK
/ FA sit at different levels than QTI; apparent labels are the
level-comparable choice for map agreement. Only the label column changes.

Outputs results/apparent.json (Spearman vs QTI+/WLS, tissue medians,
split-half CCC) and results/apparent_vectors.npz / apparent_slice.npz.

Usage: apparent.py OLD_LIB NEW_LIB
"""

import json
import os
import sys
import time

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qs  # noqa: E402
import qti_force as qf  # noqa: E402
import split as sp  # noqa: E402


def apparent(name, L):
    from dipy.reconst.qti import QtiModel

    path = f"{qs.ROOT}/libs/{name}_apparent.npz"
    if not os.path.exists(path):
        m = QtiModel(qs.gtab(), fit_method="WLS")
        sig = L["signals"]
        parts = [qf.qti_metrics(m.fit(sig[s:s + 100000].astype(np.float64)).params)
                 for s in range(0, len(sig), 100000)]
        np.savez(path, **{k: np.concatenate([p[k] for p in parts]).astype(np.float32)
                          for k in qf.METRICS})
    A = dict(np.load(path))
    bad = {k: float(np.mean(~np.isfinite(v))) for k, v in A.items()}
    # QTI-WLS on a noise-free simulation can be non-physical (negative variances ->
    # non-finite uFA, |C_c| >> 1 when the b=2000 signal is ~0). Such simulations get
    # their exact label where QTI fails, and the QTI+ physical range otherwise
    # (uFA, FA, C_c in [0, 1]; C_MD, C_mu >= 0).
    n = len(L["signals"])  # a library subset uses the first n cached labels
    for k, v in A.items():
        v = v[:n]
        v = np.where(np.isfinite(v), v, L[f"q_{k}"])
        if k in ("ufa", "fa", "c_c"):
            v = np.clip(v, 0.0, 1.0)
        elif k in ("c_md", "c_mu"):
            v = np.maximum(v, 0.0)
        A[k] = v.astype(np.float32)
    return A, bad


if __name__ == "__main__":
    old, new = sys.argv[1], sys.argv[2]
    V = qs.VOX.astype(np.float64)
    Q = np.load(f"{qs.ROOT}/orig/qti_maps.npz")
    W = np.load(f"{qs.ROOT}/results/maps_vectors.npz")
    qti = {"QTI+": {k: Q[f"sdp_{k}"] for k in qs.REPORT}, "QTI-WLS": {k: W[f"QTI-WLS__{k}"]
                                                                      for k in qs.REPORT}}
    out, vec, timing = {}, {}, {}
    for tag, name in (("old", old), ("new", new)):
        L = qs.load_lib(name)
        t0 = time.time()
        A, bad = apparent(name, L)
        timing[f"apparent_labels_{tag}_s"] = time.time() - t0
        out[f"{tag}|apparent_label_nonfinite_frac"] = bad
        for k in qf.METRICS:
            L[f"q_{k}"] = A[k]
        r = qs.Force(L, np.ones(qs.N_COL, bool)).fit(V)
        for k in qs.REPORT:
            vec[f"force_{tag}_app__{k}"] = r[k]
            for t in ("WM", "GM", "CSF", "all"):
                m = qs.TISSUE[t]
                for qn, qm in qti.items():
                    ok = m & np.isfinite(qm[k])
                    out[f"rho_force_{tag}_app_vs_{qn}|{k}|{t}"] = float(spearmanr(r[k][ok],
                                                                                  qm[k][ok])[0])
                out[f"median|force_{tag}_app|{k}|{t}"] = float(np.median(r[k][m]))
                out[f"median|QTI+|{k}|{t}"] = float(np.nanmedian(qti["QTI+"][k][m]))
        halves = [qs.Force(L, qs.HALVES[h]).fit(sp.V) for h in (0, 1)]
        for k in qs.REPORT:
            for t, m in sp.TIS.items():
                out[f"splithalf_ccc|force_{tag}_app|{k}|{t}"] = sp.ccc(halves[0][k][m],
                                                                       halves[1][k][m])
        print(tag, {k: round(out[f"rho_force_{tag}_app_vs_QTI+|{k}|all"], 3) for k in qs.REPORT},
              flush=True)
        del L
    np.savez(f"{qs.ROOT}/results/apparent_vectors.npz",
             **{k: np.asarray(v, np.float32) for k, v in vec.items()})
    zsel = qs.Z == 33
    xy = np.nonzero(qs.MASK)
    sl = {}
    for k, v in vec.items():
        img = np.full(qs.MASK.shape[:2], np.nan, np.float32)
        img[xy[0][zsel], xy[1][zsel]] = np.asarray(v)[zsel]
        sl[k] = img
    np.savez(f"{qs.ROOT}/results/apparent_slice.npz", **sl)
    json.dump({"metrics": out, "timing": timing}, open(f"{qs.ROOT}/results/apparent.json", "w"),
              indent=1)
    print("ALL DONE", flush=True)
