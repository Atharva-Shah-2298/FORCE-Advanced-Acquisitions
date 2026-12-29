#!/usr/bin/env python3
"""IVIM with DIPY's shipped fitters as the reference (no in-house VarPro).

IvimModelVP and IvimModelTRR run with default arguments. Same rule as the other rows of Fig. 2a:
BLAS/OMP at one thread, parallelism from N worker processes for every method.

sim    n = 3,000 voxels per SNR (10, 20, 50; Rician), truth inside IvimModelVP's final bounds:
       f ~ U(0.02, 0.2), D* ~ logU(5e-3, 0.1), D ~ U(3e-4, 2.5e-3) mm^2/s
brain  every voxel of the MindGrab brain mask; slice 33 is cut from the same fits
FORCE  three 1M-simulation libraries, all reported:
       wide     the library already used in the paper (f 0-1, D* 3e-3-0.5, D 1e-4-3e-2)
       matched  the paper's prior rule applied to IvimModelVP: its f bound (0-0.2), D* and D as wide
       physio   the library behind the earlier simulation (f 0-0.3, D* 5e-3-0.1, D 1e-4-3e-3)

Usage: ivim_dipy_cpu12.py --cores 12 --out results/ivim_dipy_cpu12 [--smoke]
"""
import argparse
import json
import multiprocessing as mp
import os
import platform
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np  # noqa: E402

RT = Path("")  # PUT PATH HERE: folder with ivim12/mindgrab_brainmask.nii.gz (brain mask); results are written here
SLICE = 33
WIDE = dict(f_bounds=(0.0, 1.0), x_bounds=((3e-3, 0.5), (1e-4, 3e-2)))
LIBS = {"wide": WIDE, "matched": dict(WIDE, f_bounds=(0.0, 0.2)),
        "physio": dict(f_bounds=(0.0, 0.3), x_bounds=((5e-3, 0.1), (1e-4, 3e-3)))}


def dipy_chunk(job):
    from dipy.core.gradients import gradient_table
    from dipy.reconst.ivim import IvimModelTRR, IvimModelVP

    warnings.filterwarnings("ignore")
    kind, bvals, bvecs, sig, seed = job
    np.random.seed(seed)  # IvimModelVP's differential evolution draws from the global state
    model = {"vp": IvimModelVP, "trr": IvimModelTRR}[kind](
        gradient_table(bvals, bvecs=bvecs, b0_threshold=0))
    out, failed = np.full((len(sig), 4), np.nan), 0
    for i, s in enumerate(sig):
        try:
            out[i] = model.fit(s).model_params
        except Exception:  # counted and reported; the voxel stays NaN
            failed += 1
    return out, failed


def dipy_fit(kind, bvals, bvecs, sig, n):
    chunks = np.array_split(sig, max(n, len(sig) // 500))
    t = time.perf_counter()
    with ProcessPoolExecutor(n, mp_context=mp.get_context("spawn")) as ex:  # fork breaks after ray.init
        parts = list(ex.map(dipy_chunk, [(kind, bvals, bvecs, c, 1000 + i) for i, c in enumerate(chunks)]))
    dt = time.perf_counter() - t
    return np.concatenate([p[0] for p in parts]), sum(p[1] for p in parts), dt


def force_fit(gtab, lib, sig, n):
    """Index build + ray start-up + fit + maps, the span timed for every FORCE row."""
    import ray

    from force_ivim import IvimFORCEModel

    t = time.perf_counter()
    model = IvimFORCEModel(gtab, simulations=lib, use_posterior=True)
    if hasattr(model, "_ensure_index"):
        model._ensure_index()
    ray.init(num_cpus=n, include_dashboard=False, logging_level="ERROR", _temp_dir=str(RT / "rt"),
             runtime_env={"env_vars": {"PYTHONPATH": os.environ["PYTHONPATH"], "OPENBLAS_NUM_THREADS": "1",
                                       "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}})
    fit = model.fit(sig.astype(np.float32), engine="ray", n_jobs=n, vox_per_chunk=5000, inflight_cap=2 * n)
    p = np.stack([np.asarray(getattr(fit, k), float) for k in ("perfusion_fraction", "D_star", "D")], 1)
    dt = time.perf_counter() - t
    ray.shutdown()
    return np.column_stack([np.full(len(p), np.nan), p]), dt  # [S0 (unused), f, D*, D]


def main():
    import sys

    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", type=int, default=12)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(RT / "ivim12"))
    os.environ["PYTHONPATH"] = os.pathsep.join([str(RT / "ivim12"), os.environ.get("PYTHONPATH", "")])

    import dipy
    import nibabel as nib
    from dipy.core.gradients import gradient_table
    from dipy.data import get_fnames
    from dipy.io.gradients import read_bvals_bvecs
    from scipy.stats import spearmanr

    from force_ivim import generate_ivim_library

    fraw, fbval, fbvec = get_fnames("ivim")
    bvals, bvecs = read_bvals_bvecs(fbval, fbvec)
    gtab = gradient_table(bvals, bvecs=bvecs, b0_threshold=0)
    T = {"meta": {"host": platform.node(), "cores": a.cores, "dipy": dipy.__version__,
                  "rule": "BLAS/OMP threads = 1; N worker processes for every method",
                  "start": time.strftime("%Y-%m-%d %H:%M:%S"), "load_at_start": os.getloadavg()}}

    def save():
        (a.out / "timings.json").write_text(json.dumps(T, indent=1))

    n_simulations = 20_000 if a.smoke else 1_000_000
    libs, T["library"] = {}, {}
    for k, box in LIBS.items():
        t = time.perf_counter()
        libs[k] = generate_ivim_library(bvals, n_simulations, **box)
        T["library"][k] = {"s": time.perf_counter() - t, "simulations": int(len(libs[k]["signals"])), **box}

    # ------------------------------------------------------------------ simulation
    rng = np.random.default_rng(42)
    n = 60 if a.smoke else 3000
    truth = np.column_stack([np.full(n, 1e4), rng.uniform(0.02, 0.2, n),
                             np.exp(rng.uniform(np.log(5e-3), np.log(0.1), n)),
                             rng.uniform(3e-4, 2.5e-3, n)])
    b = bvals.astype(float)[None]
    S0, f, ds, d = (truth[:, i:i + 1] for i in range(4))
    clean = S0 * (f * np.exp(-b * ds) + (1 - f) * np.exp(-b * d))
    sim = {"truth": truth}
    T["sim"] = {"n": n}
    for snr in (10, 20, 50):
        g1, g2 = rng.standard_normal(clean.shape), rng.standard_normal(clean.shape)
        noisy = np.sqrt((clean + S0 / snr * g1) ** 2 + (S0 / snr * g2) ** 2)
        for kind in ("vp", "trr"):
            sim[f"{snr}|{kind}"], bad, _ = dipy_fit(kind, bvals, bvecs, noisy, a.cores)
            T["sim"][f"{snr}|{kind}|failed"] = bad
        for k, lib in libs.items():
            sim[f"{snr}|force_{k}"], _ = force_fit(gtab, lib, noisy, a.cores)
        for k in ("vp", "trr", *(f"force_{x}" for x in libs)):
            e = sim[f"{snr}|{k}"]
            T["sim"][f"{snr}|{k}"] = r = {
                "f_rmse": float(np.sqrt(np.nanmean((e[:, 1] - f[:, 0]) ** 2))),
                "f_mae": float(np.nanmean(np.abs(e[:, 1] - f[:, 0]))),
                "Dstar_medrel": float(np.nanmedian(np.abs(e[:, 2] / ds[:, 0] - 1))),
                "D_rmse": float(np.sqrt(np.nanmean((e[:, 3] - d[:, 0]) ** 2)))}
            print("sim", snr, k, {m: round(v, 5) for m, v in r.items()}, flush=True)
    np.savez(a.out / "sim.npz", **sim)
    save()

    # ----------------------------------------------------------------- whole brain
    mask = np.asarray(nib.load(RT / "ivim12" / "mindgrab_brainmask.nii.gz").dataobj) > 0
    sig = np.asarray(nib.load(fraw).dataobj, np.float32)[mask].astype(float)
    in_slice = np.nonzero(mask)[2] == SLICE
    if a.smoke:
        keep = np.flatnonzero(in_slice)[::40]
        sig, in_slice = sig[keep], in_slice[keep]
    B = T["brain"] = {"voxels": len(sig), "slice_voxels": int(in_slice.sum())}
    fits = {}
    for k, lib in libs.items():
        fits[f"FORCE-{k}"], B[f"force_{k}_s"] = force_fit(gtab, lib, sig, a.cores)
        print("brain FORCE", k, round(B[f"force_{k}_s"], 1), flush=True)
    save()
    for kind, name in (("vp", "DIPY-VP"), ("trr", "DIPY-TRR")):
        fits[name], B[f"{kind}_failed"], B[f"{kind}_s"] = dipy_fit(kind, bvals, bvecs, sig, a.cores)
        print("brain", name, round(B[f"{kind}_s"], 1), "failed", B[f"{kind}_failed"], flush=True)
        for scope, sel in (("brain", slice(None)), ("slice", in_slice)):
            for k in libs:
                B[f"rho_{scope}_{kind}_{k}"] = r = {
                    p: float(spearmanr(fits[name][sel, i], fits[f"FORCE-{k}"][sel, i], nan_policy="omit")[0])
                    for i, p in ((1, "f"), (2, "Dstar"), (3, "D"))}
                print("  rho", scope, k, {p: round(v, 3) for p, v in r.items()}, flush=True)
        np.savez(a.out / "brain_fits.npz", in_slice=in_slice, **{k: v.astype(np.float32) for k, v in fits.items()})
        save()
    np.savez(a.out / "slice33.npz", mask=mask[:, :, SLICE], slice=SLICE,
             **{f"fit|{k}": v[in_slice] for k, v in fits.items()})
    T["meta"]["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save()
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
