"""Split-half repeatability (TEST voxels = even axial slices), same halves as
qti_lte_pte/eval_split.py: alternating directions inside each LTE/PTE x
b-shell group (15 each) + the b0 -> two disjoint 61-volume scans. Each method
is fitted to each half; agreement = Lin's CCC per tissue (plus median |diff|
and wCV). QTI-WLS recomputed here; QTI+ (SDPdc) optional (--sdp, slow).

Usage: split.py TAG NCPU LIB [LIB ...] [--sdp]
"""

import os
import json
import sys
import time

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qs  # noqa: E402
import qti_force as qf  # noqa: E402

SEL = qs.Z % 2 == 0
V = qs.VOX[SEL].astype(np.float64)
TIS = {"WM": qs.TISSUE["WM"][SEL], "GM": qs.TISSUE["GM"][SEL], "all": np.ones(len(V), bool)}


def ccc(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    return float(2 * np.cov(a, b)[0, 1] / (a.var() + b.var() + (a.mean() - b.mean()) ** 2))


def _fit(m, v):
    return m.fit(v).params


def qti_maps(cols, method, ncpu):
    from dipy.reconst.qti import QtiModel

    m = QtiModel(qs.gtab(cols), fit_method=method, cvxpy_solver="CLARABEL")
    if method == "SDPdc":
        ch = np.array_split(np.arange(len(V)), ncpu * 16)
        p = np.concatenate(Parallel(n_jobs=ncpu)(delayed(_fit)(m, V[c][:, cols]) for c in ch))
    else:
        p = m.fit(V[:, cols]).params
    return qf.qti_metrics(p)


if __name__ == "__main__":
    tag, ncpu = sys.argv[1], int(sys.argv[2])
    libs = [a for a in sys.argv[3:] if not a.startswith("--")]
    maps, timing = {}, {}
    for meth in (("WLS", "SDPdc") if "--sdp" in sys.argv else ("WLS",)):
        t0 = time.time()
        maps[f"QTI-{meth}"] = [qti_maps(qs.HALVES[h], meth, ncpu) for h in (0, 1)]
        timing[f"QTI-{meth}"] = time.time() - t0
        print(f"QTI-{meth} halves {timing[f'QTI-{meth}']:.0f}s", flush=True)
    for name in libs:
        L = qs.load_lib(name)
        maps[name] = []
        t0 = time.time()
        for h in (0, 1):
            maps[name].append(qs.Force(L, qs.HALVES[h]).fit(V))
        timing[name] = time.time() - t0
        print(f"{name} halves {timing[name]:.0f}s", flush=True)
        del L
    res = {"_timing_s_both_halves": timing, "_voxels": int(len(V)), "_cores": ncpu}
    for name, (A, B) in maps.items():
        res[name] = {}
        for k in qs.REPORT:
            res[name][k] = {}
            for t, m in TIS.items():
                a, b = np.asarray(A[k])[m], np.asarray(B[k])[m]
                ok = np.isfinite(a) & np.isfinite(b)
                d = a[ok] - b[ok]
                res[name][k][t] = {"ccc": ccc(a, b), "mad": float(np.median(np.abs(d))),
                                   "wcv": float(np.sqrt(np.mean(d**2) / 2)
                                                / abs(np.mean((a[ok] + b[ok]) / 2)))}
        print(name + ": " + "  ".join(f"{k} WM {res[name][k]['WM']['ccc']:.3f} "
                                      f"GM {res[name][k]['GM']['ccc']:.3f}" for k in qs.REPORT),
              flush=True)
    json.dump(res, open(f"{qs.ROOT}/results/split_{tag}.json", "w"), indent=1)
    print("ALL DONE", flush=True)
