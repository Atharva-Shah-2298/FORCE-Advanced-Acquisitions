"""Held-out-volume 5-fold CV on the real LTE/PTE data (same folds, voxels and
error definition as qti_lte_pte/eval_cv.py): each fold holds out 6 of 30
directions in each LTE/PTE x b1000/b2000 group (24 volumes); each method is
fitted to the other 97 and predicts the held-out 24. Error = RMS(pred - meas)
/ S0 per voxel, averaged over folds; medians per tissue.

TUNE = 20k random voxels on odd axial slices (used to choose the simulation
prior); TEST = all voxels on even slices (reported).

Usage: cv.py tune|test TAG LIB[~N] [LIB ...] [--qti]
"""

import os
import json
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qs  # noqa: E402


def select(stage):
    if stage.startswith("z"):  # one axial slice: z33 = TUNE slice, z34 = TEST slice
        return np.where(qs.Z == int(stage[1:]))[0]
    sel = np.where(qs.Z % 2 == (1 if stage == "tune" else 0))[0]
    if stage == "tune":
        sel = np.sort(np.random.default_rng(0).choice(sel, 20000, replace=False))
    return sel


def force_cv(L, V):
    err = np.zeros((len(V), qs.N_FOLDS))
    t = 0.0
    for f in range(qs.N_FOLDS):
        tr, te = qs.FOLD != f, qs.FOLD == f
        est = qs.Force(L, tr)
        t0 = time.time()
        r = est.fit(V)
        t += time.time() - t0
        err[:, f] = np.sqrt(np.mean((r["pred"][:, te] - V[:, te]) ** 2, 1))
    return err.mean(1), t


def qti_cv(V, method="WLS"):
    from dipy.reconst.qti import QtiFit, QtiModel

    err = np.zeros((len(V), qs.N_FOLDS))
    gfull = qs.gtab()
    for f in range(qs.N_FOLDS):
        tr, te = qs.FOLD != f, qs.FOLD == f
        p = QtiModel(qs.gtab(tr), fit_method=method).fit(V[:, tr]).params
        pred = np.nan_to_num(QtiFit(p).predict(gfull), nan=0.0, posinf=0.0)
        err[:, f] = np.sqrt(np.mean((pred[:, te] - V[:, te]) ** 2, 1))
    return err.mean(1)


def summarize(e, sel):
    return {t: float(np.median(e[m[sel]])) for t, m in qs.TISSUE.items()}


if __name__ == "__main__":
    stage, tag = sys.argv[1], sys.argv[2]
    libs = [a for a in sys.argv[3:] if not a.startswith("--")]
    sel = select(stage)
    V = qs.VOX[sel].astype(np.float64)
    s0 = qs.S0[sel]
    print(f"[{stage}/{tag}] {len(sel)} voxels; noise sigma/S0 median "
          f"{np.median(qs.SIGMA / s0):.4f}", flush=True)
    res, errs = {}, {}
    if "--qti" in sys.argv:
        e = qti_cv(V) / s0
        res["QTI-WLS"], errs["QTI-WLS"] = summarize(e, sel), e
        print("  QTI-WLS  " + " ".join(f"{k}={v * 100:.3f}" for k, v in res["QTI-WLS"].items()),
              flush=True)
    for name in libs:
        lname, _, cap = name.partition("~")
        L = qs.load_lib(lname, int(cap) if cap else None)
        e, t = force_cv(L, V)
        e = e / s0
        res[name] = summarize(e, sel)
        res[name]["fit_s_per_fold"] = t / qs.N_FOLDS
        errs[name] = e
        print(f"  {name:28s} " + " ".join(f"{k}={v * 100:.3f}" for k, v in res[name].items()
                                          if k != "fit_s_per_fold")
              + f"  ({t / qs.N_FOLDS:.0f}s/fold, {len(L['signals'])} simulations)", flush=True)
        del L
    json.dump(res, open(f"{qs.ROOT}/results/cv_{stage}_{tag}.json", "w"), indent=1)
    np.savez(f"{qs.ROOT}/results/cv_{stage}_{tag}_errors.npz", sel=sel, **errs)
    print("ALL DONE", flush=True)
