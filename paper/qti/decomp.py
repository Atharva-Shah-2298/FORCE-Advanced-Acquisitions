"""Decomposition of the held-out-direction error (fold 0 of the CV: 24 held-out
volumes) on a random subset of TEST voxels (even slices):

 a) model floor: per-voxel multistart NLLS of the generator's continuous
    parameters (fwd.py, two Watson-dispersed fibres) on the 97 fit volumes,
    then prediction of the held-out 24. Variants: F0 generator family
    (De_par = Da); +s_pte (free PTE/LTE signal scale); SM (free De_par);
    SM + s_pte.
 b) library density: for each FORCE library, the stock posterior, the top-1
    simulation (best cosine on the fit volumes) and the ORACLE simulation (best scaled
    fit to all 121 volumes, i.e. the best this library could ever predict).
 c) reference: QTI-WLS on the same fit/held-out split.

Usage: decomp.py NCPU N_WM N_GM N_CSF LIB [LIB ...]
"""

import os
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fwd  # noqa: E402
import qs  # noqa: E402

TR, TE = qs.FOLD != 0, qs.FOLD == 0
DIAG_SLICE = 34
_SP = dict(sm=True, spte=True)
VARIANTS = {"F0": {}, "F0+s_pte": dict(spte=True), "SM": dict(sm=True), "SM+s_pte": _SP,
            "SM+s_pte+b_pte": dict(_SP, bpte=True), "SM+s_pte+bd_pte": dict(_SP, dpte=True),
            "SM+s_pte+Da_perp": dict(_SP, daperp=True), "SM+s_pte+perfibre": dict(_SP, perfib=True),
            "SM+s_pte+3fib": dict(_SP, nfib=3), "F0+3fib": dict(nfib=3),
            "SM+all": dict(_SP, bpte=True, daperp=True, perfib=True)}
if len(sys.argv) > 1 and sys.argv[1].startswith("--variants="):
    VARIANTS = {k: VARIANTS[k] for k in sys.argv.pop(1).split("=", 1)[1].split(",")}


def th_ph(v):
    v = v / np.linalg.norm(v)
    return np.arccos(np.clip(v[2], -1, 1)), np.arctan2(v[1], v[0])


def inits(names, y, e1, e2, rng):
    s0 = np.log(max(y[0], 1e-3))  # column 0 is the b0
    out = []
    for fwm, k0, k1, w1, da, csf, second in ((0.8, 10, 3, 0.8, 2.2e-3, 3e-3, e2),
                                             (0.5, 2, 2, 0.6, 1.8e-3, 3e-3, e2),
                                             (0.8, 20, 5, 0.6, 2.4e-3, 3e-3, None),
                                             (0.2, 3, 3, 0.7, 2.0e-3, 3.5e-3, e2)):
        sec = second if second is not None else rng.normal(size=3)
        d = {"logS0": s0, "f_wm": fwm, "g_share": 0.5, "d_gm": 0.9e-3, "d_csf": csf, "Da": da,
             "De_perp": 0.6e-3, "De_par": 1.8e-3, "s_pte": 1.0, "b_pte": 1.0, "bd_pte": -0.5,
             "Da_perp": 0.05e-3, "w1": w1, "w2": 0.6}
        for i, (v, k, fin) in enumerate(((e1, k0, 0.6), (sec, k1, 0.5),
                                         (np.cross(e1, e2), 3, 0.5))):
            d[f"th{i}"], d[f"ph{i}"] = th_ph(v)
            d[f"logk{i}"], d[f"f_in{i}"] = np.log(k), fin
            d[f"Da{i}"], d[f"De_par{i}"], d[f"De_perp{i}"] = da, 1.8e-3, 0.6e-3
        out.append(np.array([d[n] for n in names]))
    return out


def fit_voxel(args):
    y, e1, e2, seed = args
    rng = np.random.default_rng(seed)
    res = {}
    ytr = y[TR]
    for vname, opts in VARIANTS.items():
        names = fwd.layout(**opts)
        lo, hi = fwd.bounds(names)
        best = None
        for x0 in inits(names, y, e1, e2, rng):
            x0 = np.clip(x0, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
            r = least_squares(lambda p: fwd.predict(p, names)[TR] - ytr, x0, bounds=(lo, hi),
                              x_scale="jac", max_nfev=80)
            if best is None or r.cost < best.cost:
                best = r
        pred = fwd.predict(best.x, names)
        res[vname] = (float(np.sqrt(np.mean((pred[TE] - y[TE]) ** 2))),
                      float(np.sqrt(np.mean((pred[TR] - y[TR]) ** 2))),
                      dict(zip(names, map(float, best.x))))
    return res


def main():
    ncpu, nwm, ngm, ncsf = (int(a) for a in sys.argv[1:5])
    libs = sys.argv[5:]
    rng = np.random.default_rng(0)
    test = qs.Z == DIAG_SLICE  # one representative mid-axial even (TEST) slice
    sel = np.concatenate([rng.choice(np.where(test & qs.TISSUE[t])[0], n, replace=False)
                          for t, n in (("WM", nwm), ("GM", ngm), ("CSF", ncsf))])
    tis = np.repeat(["WM", "GM", "CSF"], [nwm, ngm, ncsf])
    V = qs.VOX[sel].astype(np.float64)
    s0 = qs.S0[sel]
    out = {"voxels": sel.tolist(), "tissue": tis.tolist(), "err": {}, "fit_err": {}}

    def rec(name, pred, fit_rmse=None):
        out["err"][name] = (np.sqrt(np.mean((pred[:, TE] - V[:, TE]) ** 2, 1)) / s0).tolist()
        out["fit_err"][name] = (np.sqrt(np.mean((pred[:, TR] - V[:, TR]) ** 2, 1)) / s0).tolist()

    from dipy.reconst.dti import TensorModel
    from dipy.reconst.qti import QtiFit, QtiModel

    p = QtiModel(qs.gtab(TR), fit_method="WLS").fit(V[:, TR]).params
    pq = np.nan_to_num(QtiFit(p).predict(qs.gtab()))
    rec("QTI-WLS", pq)
    # Rician floor: how far E|S + n| is from S for the QTI-predicted signals
    import qti_force as qf

    rb = qf.rician_mean(np.maximum(pq, 0), qs.SIGMA) - np.maximum(pq, 0)
    out["rician_bias_rms_pct"] = {t: float(np.median(np.sqrt(np.mean(rb[tis == t] ** 2, 1))
                                                     / s0[tis == t]) * 100)
                                  for t in ("WM", "GM", "CSF")}
    lte = TR & ((qs.BLOCK == "lte") | (qs.BVALS < 50))
    tf = TensorModel(qs.gtab(lte)).fit(V[:, lte])
    ev = tf.evecs
    from dipy.reconst.force import create_signal_index

    for name in libs:
        lname, _, cap = name.partition("~")
        L = qs.load_lib(lname, int(cap) if cap else None)
        t0 = time.time()
        r = qs.Force(L, TR).fit(V)
        rec(f"{name}|posterior", r["pred"])
        sig = L["signals"].astype(np.float32)
        nrm = np.linalg.norm(sig[:, TR], axis=1, keepdims=True)
        idx = create_signal_index(np.ascontiguousarray(sig[:, TR] / nrm))
        q = V[:, TR] / np.linalg.norm(V[:, TR], axis=1, keepdims=True)
        _, I1 = idx.search(np.ascontiguousarray(q, dtype=np.float32), k=1)
        A = sig[I1[:, 0]].astype(np.float64)
        sc = np.sum(A[:, TR] * V[:, TR], 1) / np.sum(A[:, TR] ** 2, 1)
        rec(f"{name}|top1", A * sc[:, None])
        nrm_all = np.linalg.norm(sig, axis=1, keepdims=True)
        idx2 = create_signal_index(np.ascontiguousarray(sig / nrm_all))
        qa = V / np.linalg.norm(V, axis=1, keepdims=True)
        _, I2 = idx2.search(np.ascontiguousarray(qa, dtype=np.float32), k=1)
        A = sig[I2[:, 0]].astype(np.float64)
        sc = np.sum(A * V, 1) / np.sum(A**2, 1)  # oracle scale uses all volumes
        rec(f"{name}|oracle_simulation", A * sc[:, None])
        print(name, f"{time.time() - t0:.0f}s", flush=True)
        del L, idx, idx2, sig
    t0 = time.time()
    with Pool(ncpu) as pool:
        fits = pool.map(fit_voxel, [(V[i], ev[i][:, 0], ev[i][:, 1], i) for i in range(len(V))],
                        chunksize=2)
    out["nlls_seconds"] = time.time() - t0
    out["nlls_params"] = {}
    for vname in VARIANTS:
        out["err"][f"NLLS {vname}"] = [float(f[vname][0] / s) for f, s in zip(fits, s0)]
        out["fit_err"][f"NLLS {vname}"] = [float(f[vname][1] / s) for f, s in zip(fits, s0)]
        out["nlls_params"][vname] = [f[vname][2] for f in fits]
    summ = {}
    for m in out["err"]:
        e = np.array(out["err"][m])
        fe = np.array(out["fit_err"][m])
        summ[m] = {t: {"heldout_pct": float(np.median(e[tis == t]) * 100),
                       "fit_pct": float(np.median(fe[tis == t]) * 100)} for t in ("WM", "GM", "CSF")}
        print(f"{m:40s} " + " ".join(f"{t} {summ[m][t]['heldout_pct']:.3f} (fit "
                                     f"{summ[m][t]['fit_pct']:.3f})" for t in ("WM", "GM", "CSF")),
              flush=True)
    out["summary"] = summ
    out["noise_sigma_pct"] = {t: float(np.median(qs.SIGMA / s0[tis == t]) * 100)
                              for t in ("WM", "GM", "CSF")}
    json.dump(out, open(f"{qs.ROOT}/results/decomp.json", "w"))
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
