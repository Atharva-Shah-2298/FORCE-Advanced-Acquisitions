#!/usr/bin/env python3
"""Extended Data Fig. 7c wall time on the Fig. 2b footing: 7T whole brain (1,331,636 MindGrab
voxels, 55 volumes), every method on grg1 with BLAS/OMP at one thread and N worker processes.

DTI  : TensorModel WLS fit + FA, MD, RD; voxel chunks over N joblib workers
DKI  : DiffusionKurtosisModel WLS fit + FA, MD, RD, MK, AK, RK, KFA (DIPY defaults); same chunking
CSD  : auto_response_ssst (b = 0 + 2,000, FA > 0.7, roi_radii 10) + CSD sh_order_max 8,
       fit(engine='ray', n_jobs=N)
FORCE: 500k library with tensor + kurtosis labels (num_cpus=N; shell tolerance 100 as m2_force.py)
       + index build + ray.init(N) + fit(engine='ray', n_jobs=N, posterior ODF on) + maps
Usage: ed7_cpu12.py DWI BVAL BVEC MASK --cores 12 --out results/ed7_cpu12/timings.json
"""
import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

ap = argparse.ArgumentParser()
ap.add_argument("dwi")
ap.add_argument("bval")
ap.add_argument("bvec")
ap.add_argument("mask")
ap.add_argument("--cores", type=int, default=12)
ap.add_argument("--chunk", type=int, default=5000)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--smoke", action="store_true", help="20,000 voxels and 20k atoms, wiring check only")
args = ap.parse_args()
N = args.cores

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

import dipy  # noqa: E402
from dipy.core.gradients import gradient_table  # noqa: E402
from dipy.io.gradients import read_bvals_bvecs  # noqa: E402
import dipy.sims.force as force_sims  # noqa: E402

_shells = force_sims.smallest_shell_bval
force_sims.smallest_shell_bval = lambda bvals, **kw: _shells(bvals, **{"shell_tolerance": 100, **kw})

args.out.parent.mkdir(parents=True, exist_ok=True)
T = {"meta": {"host": platform.node(), "cores": N, "dipy": dipy.__version__,
              "cpu_model": subprocess.run("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2",
                                          shell=True, capture_output=True, text=True).stdout.strip(),
              "rule": "BLAS/OMP threads = 1; parallelism from N worker processes for every method",
              "start": time.strftime("%Y-%m-%d %H:%M:%S"), "load_at_start": os.getloadavg()}}


def save():
    args.out.write_text(json.dumps(T, indent=1))


data = np.asarray(nib.load(args.dwi).dataobj, dtype=np.float32)
mask = np.asarray(nib.load(args.mask).dataobj) > 0
bvals, bvecs = read_bvals_bvecs(args.bval, args.bvec)
gtab = gradient_table(bvals, bvecs=bvecs, b0_threshold=50)
X = np.ascontiguousarray(data[mask])
if args.smoke:
    X = X[::len(X) // 20000][:20000]
T["meta"]["voxels"], T["meta"]["volumes"] = int(len(X)), int(len(bvals))
print("voxels", len(X), flush=True)


def _tensor_chunk(b, v, x, kind):
    from dipy.core.gradients import gradient_table
    import dipy.reconst.dki as dki
    import dipy.reconst.dti as dti

    g = gradient_table(b, bvecs=v, b0_threshold=50)
    if kind == "dti":
        f = dti.TensorModel(g, fit_method="WLS").fit(x)
        return [f.fa, f.md, f.rd]
    f = dki.DiffusionKurtosisModel(g, fit_method="WLS").fit(x)
    return [f.fa, f.md, f.rd, f.mk(), f.ak(), f.rk(), f.kfa]


for kind in ("dti", "dki"):
    t = time.perf_counter()
    parts = Parallel(n_jobs=N)(delayed(_tensor_chunk)(bvals, bvecs, X[c], kind)
                               for c in np.array_split(np.arange(len(X)), N * 8))
    T[f"{kind}_wls_maps_s"] = time.perf_counter() - t
    print(kind, round(T[f"{kind}_wls_maps_s"], 1), flush=True)
    save()
del parts


def ray_init():
    import ray

    ray.init(num_cpus=N, include_dashboard=False, logging_level="ERROR",
             _temp_dir=os.path.expandvars("$FORCE_AA_WORK/ray"),
             runtime_env={"env_vars": {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                                       "MKL_NUM_THREADS": "1"}})


# ---- CSD (response + fit); data as a 4D block restricted to the mask so auto_response sees the
# same central cube as the original run
import ray  # noqa: E402
from dipy.reconst.csdeconv import ConstrainedSphericalDeconvModel, auto_response_ssst  # noqa: E402

sel = (bvals < 50) | (np.abs(bvals - 2000) < 100)
g2 = gradient_table(bvals[sel], bvecs=bvecs[sel], b0_threshold=50)
ray_init()
t = time.perf_counter()
resp, ratio = auto_response_ssst(g2, data[..., sel], roi_radii=10, fa_thr=0.7)
T["csd_response_s"] = time.perf_counter() - t
csd = ConstrainedSphericalDeconvModel(g2, resp, sh_order_max=8)
t = time.perf_counter()
cf = csd.fit(np.ascontiguousarray(X[:, sel], dtype=np.float64), engine="ray", n_jobs=N,
             vox_per_chunk=args.chunk, inflight_cap=2 * N)
_ = np.asarray(cf.shm_coeff)
T["csd_fit_s"] = time.perf_counter() - t
T["csd_s"] = T["csd_response_s"] + T["csd_fit_s"]
ray.shutdown()
print("csd", round(T["csd_s"], 1), flush=True)
save()
del data

# ---- FORCE
from dipy.reconst.force import FORCEModel  # noqa: E402

model = FORCEModel(gtab, n_neighbors=50, use_posterior=True, posterior_beta=2000.0,
                   compute_odf=True)
t = time.perf_counter()
model.generate(num_simulations=20_000 if args.smoke else 500_000, num_cpus=N, compute_dki=True,
               use_cache=False)
T["force_library_s"] = time.perf_counter() - t
print("force library", round(T["force_library_s"], 1), flush=True)
save()
MAPS = ("fa", "md", "rd", "mk", "ak", "rk", "kfa", "wm_fraction", "gm_fraction", "csf_fraction",
        "nd", "dispersion", "ufa_voxel", "num_fibers", "uncertainty", "ambiguity")
t0 = time.perf_counter()
model = FORCEModel(gtab, simulations=model.simulations, n_neighbors=50, use_posterior=True,
                   posterior_beta=2000.0, compute_odf=True)  # normalise library + build index
t_idx = time.perf_counter() - t0
t1 = time.perf_counter()
ray_init()
t_init = time.perf_counter() - t1
t2 = time.perf_counter()
fit = model.fit(X, engine="ray", n_jobs=N, vox_per_chunk=args.chunk, inflight_cap=2 * N)
t_fit = time.perf_counter() - t2
t3 = time.perf_counter()
maps = {k: np.asarray(getattr(fit, k), np.float32) for k in MAPS}
t_gather = time.perf_counter() - t3
ray.shutdown()
T["force_fit"] = {"index_build_s": t_idx, "ray_init_s": t_init, "fit_s": t_fit,
                  "gather_maps_s": t_gather, "total_s": t_idx + t_init + t_fit + t_gather}
T["force_s"] = T["force_library_s"] + T["force_fit"]["total_s"]
T["force_fa_median"] = float(np.nanmedian(maps["fa"]))
print("force fit", round(T["force_fit"]["total_s"], 1), flush=True)
T["meta"]["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
save()
print("ALL DONE", flush=True)
