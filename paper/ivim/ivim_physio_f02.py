#!/usr/bin/env python3
"""FORCE IVIM library on physiological ranges: f 0-0.2 (IvimModelVP limit), D* 5e-3-0.1, D 1e-4-3e-3 mm^2/s, 500,000 simulations.

The D and D* ranges (not f) contain every published healthy-brain mean tabulated by Chabert et al. 2020 (f 1.6-24.7 %,
D* 6.2-85.7e-3, D 0.61-1.20e-3 mm^2/s); D extends to free water (3e-3) for CSF.
Same data, noise draws (seed 42), DIPY fits and timing span as ivim_dipy_cpu12.py; only the library changes.

Usage: PYTHONPATH=scripts python scripts/ivim_physio.py
"""
import json
import os
import platform
import sys
import time

import ivim_dipy_cpu12 as R
import numpy as np

RT, N = R.RT, 12
OUT, OLD = RT / "results/ivim_physio_f02", RT / "results/ivim_dipy_cpu12"
sys.path.insert(0, str(RT / "ivim12"))
os.environ["PYTHONPATH"] = os.pathsep.join([str(RT / "ivim12"), os.environ.get("PYTHONPATH", "")])
BOX = dict(R.LIBS["physio"], f_bounds=(0.0, 0.2))
COLS = ((1, "f"), (2, "Dstar"), (3, "D"))


def main():
    import dipy
    import nibabel as nib
    from dipy.core.gradients import gradient_table
    from dipy.data import get_fnames
    from dipy.io.gradients import read_bvals_bvecs
    from force_ivim import generate_ivim_library
    from scipy.stats import spearmanr

    OUT.mkdir(parents=True, exist_ok=True)
    fraw, fbval, fbvec = get_fnames("ivim")
    bvals, bvecs = read_bvals_bvecs(fbval, fbvec)
    gtab = gradient_table(bvals, bvecs=bvecs, b0_threshold=0)
    T = {"meta": {"host": platform.node(), "cores": N, "dipy": dipy.__version__,
                  "load_at_start": os.getloadavg(), "start": time.strftime("%Y-%m-%d %H:%M:%S")}}
    t = time.perf_counter()
    lib = generate_ivim_library(bvals, 500_000, **BOX)
    T["library"] = {"physio": {"s": time.perf_counter() - t, "simulations": len(lib["signals"]), **BOX}}
    print("lib", T["library"], flush=True)

    old = np.load(OLD / "sim.npz")
    truth = old["truth"]
    sim = {k: old[k] for k in old.files if k == "truth" or k.endswith(("|vp", "|trr"))}
    rng = np.random.default_rng(42)
    n = len(truth)
    assert np.array_equal(rng.uniform(0.02, 0.2, n), truth[:, 1])
    rng.uniform(size=2 * n)  # D* and D draws, so that the noise stream matches the stored fits
    b = bvals.astype(float)[None]
    S0, f, ds, d = (truth[:, i:i + 1] for i in range(4))
    clean = S0 * (f * np.exp(-b * ds) + (1 - f) * np.exp(-b * d))
    T["sim"] = {}
    for snr in (10, 20, 50):
        g1, g2 = rng.standard_normal(clean.shape), rng.standard_normal(clean.shape)
        noisy = np.sqrt((clean + S0 / snr * g1) ** 2 + (S0 / snr * g2) ** 2)
        sim[f"{snr}|force_physio"], _ = R.force_fit(gtab, lib, noisy, N)
        prev = old[f"{snr}|force_physio"]  # 1M-simulation library, same box and noise
        print("vs 1M simulations, median |diff|", snr,
              np.median(np.abs(sim[f"{snr}|force_physio"][:, 1:] - prev[:, 1:]), 0), flush=True)
        for k in ("vp", "trr", "force_physio"):
            e = sim[f"{snr}|{k}"]
            T["sim"][f"{snr}|{k}"] = r = {
                "f_rmse": float(np.sqrt(np.nanmean((e[:, 1] - f[:, 0]) ** 2))),
                "f_mae": float(np.nanmean(np.abs(e[:, 1] - f[:, 0]))),
                "Dstar_medrel": float(np.nanmedian(np.abs(e[:, 2] / ds[:, 0] - 1))),
                "D_rmse": float(np.sqrt(np.nanmean((e[:, 3] - d[:, 0]) ** 2)))}
            print("sim", snr, k, {m: round(v, 5) for m, v in r.items()}, flush=True)
    np.savez(OUT / "sim.npz", **sim)

    mask = np.asarray(nib.load(RT / "ivim12/mindgrab_brainmask.nii.gz").dataobj) > 0
    sig = np.asarray(nib.load(fraw).dataobj, np.float32)[mask].astype(float)
    bf = np.load(OLD / "brain_fits.npz")
    ins = bf["in_slice"]
    runs = []
    for _ in range(3):
        p, s = R.force_fit(gtab, lib, sig, N)
        runs.append(s)
        print("brain run", round(s, 1), flush=True)
    B = T["brain"] = {"voxels": len(sig), "force_physio_runs_s": runs, "force_physio_s": float(np.median(runs))}
    x = p[ins]
    lo, hi = BOX["f_bounds"]
    B["slice_f_at_limit"] = {str(m): float(np.mean((x[:, 1] <= lo + m) | (x[:, 1] >= hi - m)))
                             for m in (0.001, 0.0015, 0.01)}
    for scope, sel in (("brain", slice(None)), ("slice", ins)):
        for r in ("VP", "TRR"):
            B[f"rho_{scope}_{r.lower()}"] = {q: float(spearmanr(bf[f"DIPY-{r}"][sel, i], p[sel, i],
                                                               nan_policy="omit")[0]) for i, q in COLS}
    B["slice_percentiles_5_25_50_75_95"] = {q: np.percentile(x[:, i], [5, 25, 50, 75, 95]).tolist() for i, q in COLS}
    print("brain", json.dumps(B, indent=1), flush=True)
    s33 = np.load(OLD / "slice33.npz")
    np.savez(OUT / "slice33.npz", mask=s33["mask"], slice=s33["slice"],
             **{f"fit|{k}": s33[f"fit|{k}"] for k in ("DIPY-VP", "DIPY-TRR")}, **{"fit|FORCE-physio": x})
    T["meta"]["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (OUT / "timings.json").write_text(json.dumps(T, indent=1))
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
