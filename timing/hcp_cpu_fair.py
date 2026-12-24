#!/usr/bin/env python3
"""HCP 165840 whole brain, MSMT-CSD on the same CPU and core count as FORCE.

FORCE is timed with the existing Fig. 2b harness on the same machine and environment:
    force_pr_runtime.py --rep 1 --cpus 12 --variants cpu --out-root results/hcp_cpu_fair
(library with DTI+DKI labels, Ray matching with vox_per_chunk 5,000, all 17 maps).
This script times MSMT-CSD (response + fit) on the same brain mask with the same Ray
engine, worker count and chunk size. No GPU.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--cores", type=int, default=12)
ap.add_argument("--atoms", type=int, default=500000)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--data", type=Path, default=Path(os.path.expandvars("$FORCE_AA_WORK/runtime/hcp100206_raw")))
ap.add_argument("--chunk", type=int, default=5000)
args = ap.parse_args()

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"  # parallelism comes from the n_jobs workers only, identical for both methods

import numpy as np  # noqa: E402
import nibabel as nib  # noqa: E402
import dipy  # noqa: E402
from dipy.core.gradients import gradient_table, unique_bvals_tolerance  # noqa: E402
from dipy.io.gradients import read_bvals_bvecs  # noqa: E402


def sh(c):
    return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()


T = {"meta": {"host": platform.node(), "cpu": sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2").strip(),
              "cores": args.cores, "atoms": args.atoms, "dipy": dipy.__version__,
              "dipy_file": str(Path(dipy.__file__).resolve()),
              "start": time.strftime("%Y-%m-%d %H:%M:%S"),
              "load_at_start": os.getloadavg()},
     "msmt": {}}


def save():
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(T, indent=1))


t0 = time.perf_counter()
bvals, bvecs = read_bvals_bvecs(str(args.data / "bvals"), str(args.data / "bvecs"))
gtab = gradient_table(bvals, bvecs=bvecs)
mask = np.asarray(nib.load(args.data / "nodif_brain_mask.nii.gz").dataobj) > 0
data = np.asarray(nib.load(args.data / "dwi.nii.gz").dataobj, dtype=np.float32)
T["meta"]["io_read_s"] = time.perf_counter() - t0
T["meta"]["mask_voxels"] = int(mask.sum())
T["meta"]["shells"] = [float(b) for b in unique_bvals_tolerance(bvals)]
print("read", T["meta"]["io_read_s"], "s;", T["meta"]["mask_voxels"], "voxels", flush=True)
save()

if True:
    from dipy.reconst.mcsd import (MultiShellDeconvModel, auto_response_msmt,
                                   multi_shell_fiber_response)
    t = time.perf_counter()
    r_wm, r_gm, r_csf = auto_response_msmt(gtab, data, roi_radii=10)
    ubv = unique_bvals_tolerance(bvals)
    resp = multi_shell_fiber_response(sh_order_max=8, bvals=ubv, wm_rf=r_wm, gm_rf=r_gm, csf_rf=r_csf)
    T["msmt"]["response_s"] = time.perf_counter() - t
    model = MultiShellDeconvModel(gtab, resp)
    t = time.perf_counter()
    fit = model.fit(data, mask=mask, engine="ray", n_jobs=args.cores, vox_per_chunk=args.chunk,
                    inflight_cap=2 * args.cores)
    _ = fit.shm_coeff
    T["msmt"]["fit_s"] = time.perf_counter() - t
    T["msmt"]["total_s"] = T["msmt"]["response_s"] + T["msmt"]["fit_s"]
    print("MSMT fit", T["msmt"]["fit_s"], flush=True)
    save()

T["meta"]["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
save()
