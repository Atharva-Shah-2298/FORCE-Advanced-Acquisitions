#!/usr/bin/env python3
"""Extended Data Fig. 7: MSMT-CSD on the 7T whole brain (1,331,636 MindGrab voxels, 55 volumes), grg1.

Same settings as the HCP comparison (hcp_cpu_fair.py): auto_response_msmt (roi_radii 10), SH order 8,
MultiShellDeconvModel.fit(engine='ray', n_jobs=N, vox_per_chunk 5000, inflight_cap 2N), BLAS/OMP 1 thread.
The scanner stores per-volume b-values (950-1,050 and 1,950-2,050); they are grouped to 0, 1,000 and 2,000,
because MSMT-CSD needs one response per shell and tissue. msmt_s = response + fit + gathering coefficients.
Also saves (not timed) the glyph-window fODF coefficients of ED Fig. 7b and the signal-fit NRMSE on the
z = 45-60 slab, defined as in m6_signal_fit.py.
Usage: ed7_msmt_cpu12.py DWI BVAL BVEC MASK --out DIR [--cores 12] [--smoke]
"""
import argparse, json, os, platform, subprocess, time
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
ap = argparse.ArgumentParser()
for a in ("dwi", "bval", "bvec", "mask"):
    ap.add_argument(a)
ap.add_argument("--cores", type=int, default=12)
ap.add_argument("--chunk", type=int, default=5000)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
N = args.cores

import nibabel as nib
import numpy as np
import ray
import dipy
from dipy.core.gradients import gradient_table, unique_bvals_tolerance
from dipy.data import get_sphere
from dipy.io.gradients import read_bvals_bvecs
from dipy.reconst.mcsd import MultiShellDeconvModel, auto_response_msmt, multi_shell_fiber_response
from dipy.reconst.shm import sh_to_sf

args.out.mkdir(parents=True, exist_ok=True)
data = np.asarray(nib.load(args.dwi).dataobj, dtype=np.float32)
mask = np.asarray(nib.load(args.mask).dataobj) > 0
raw, bvecs = read_bvals_bvecs(args.bval, args.bvec)
bvals = np.where(raw < 50, 0.0, np.round(raw / 1000) * 1000)
assert set(bvals) == {0.0, 1000.0, 2000.0} and np.abs(raw - bvals).max() <= 60, (raw, bvals)
gtab = gradient_table(bvals, bvecs=bvecs, b0_threshold=50)
ijk = np.stack(np.nonzero(mask), 1)
win = (ijk[:, 1] == 108) & (ijk[:, 0] >= 136) & (ijk[:, 0] < 152) & (ijk[:, 2] >= 64) & (ijk[:, 2] < 80)
slab = (ijk[:, 2] >= 45) & (ijk[:, 2] < 61)
if args.smoke:
    keep = win.copy()
    keep[np.flatnonzero(slab)[::400]] = True
    ijk, win, slab = ijk[keep], win[keep], slab[keep]
X = np.ascontiguousarray(data[tuple(ijk.T)], dtype=np.float64)
T = {"meta": {"host": platform.node(), "cores": N, "dipy": dipy.__version__, "voxels": len(X), "volumes": len(bvals),
              "cpu_model": subprocess.run("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2", shell=True,
                                          capture_output=True, text=True).stdout.strip(),
              "rule": "BLAS/OMP threads = 1; N Ray workers", "shell_counts": {str(int(b)): int((bvals == b).sum()) for b in (0, 1000, 2000)},
              "start": time.strftime("%F %T"), "load_at_start": os.getloadavg()}}
save = lambda: (args.out / "timings.json").write_text(json.dumps(T, indent=1))
print("voxels", len(X), T["meta"]["shell_counts"], flush=True)

t = time.perf_counter()
r_wm, r_gm, r_csf = auto_response_msmt(gtab, data, roi_radii=10)
ubv = unique_bvals_tolerance(bvals)
resp = multi_shell_fiber_response(sh_order_max=8, bvals=ubv, wm_rf=r_wm, gm_rf=r_gm, csf_rf=r_csf)
model = MultiShellDeconvModel(gtab, resp)
T["response_s"] = time.perf_counter() - t
T["response"] = {k: np.asarray(v).tolist() for k, v in (("wm", r_wm), ("gm", r_gm), ("csf", r_csf))}
print("response", round(T["response_s"], 1), json.dumps(T["response"]), flush=True)
save()
t = time.perf_counter()
ray.init(num_cpus=N, include_dashboard=False, logging_level="ERROR", _temp_dir=os.path.expandvars("$FORCE_AA_WORK/ray"),
         runtime_env={"env_vars": {k: "1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}})
T["ray_init_s"] = time.perf_counter() - t
t = time.perf_counter()
fit = model.fit(X, engine="ray", n_jobs=N, vox_per_chunk=args.chunk, inflight_cap=2 * N)
sh = np.asarray(fit.shm_coeff)
T["fit_s"] = time.perf_counter() - t
ray.shutdown()
T["msmt_s"] = T["response_s"] + T["ray_init_s"] + T["fit_s"]
T["meta"]["end"] = time.strftime("%F %T")
print("fit", round(T["fit_s"], 1), "total", round(T["msmt_s"], 1), "sh", sh.shape, flush=True)
save()

allc = np.asarray(fit.all_shm_coeff)
np.save(args.out / "all_shm_coeff.npy", allc.astype(np.float32))
bad = ~np.isfinite(allc).all(1) | ~(np.abs(allc).sum(1) > 0)
T["failed_voxels"] = int(bad.sum())
# glyph window
w = np.zeros((16, 16, sh.shape[1]), np.float32)
w[ijk[win, 0] - 136, ijk[win, 2] - 64] = sh[win]
np.savez_compressed(args.out / "window_sh8.npz", sh=w)
# SH convention: compare DIPY's own odf() with sh_to_sf under each setting
sph = get_sphere(name="repulsion724")
k = np.flatnonzero(win)[:20]
ref = np.array([np.asarray(model.fit(X[i]).odf(sph)) for i in k])
T["sh_convention_max_rel_diff"] = {f"legacy={l}": float(np.abs(sh_to_sf(sh[k], sph, sh_order_max=8, basis_type="descoteaux07", legacy=l) - ref).max() / np.abs(ref).max()) for l in (True, False)}
# slab NRMSE: predicted signal / mean b0 vs measured, diffusion-weighted volumes
S = X[slab]; dw = bvals > 0
S0 = S[:, ~dw].mean(1, keepdims=True); S0[S0 <= 0] = 1
P = allc[slab] @ np.asarray(model._X).T
one = np.asarray(model.fit(S[0]).predict(gtab)).ravel()
T["predict_check_rel_diff"] = float(np.abs(one - P[0]).max() / np.abs(P[0]).max())
r = ((S - P) / S0)[:, dw]
n = np.linalg.norm(r, axis=1) / np.linalg.norm((S / S0)[:, dw], axis=1)
n = n[np.isfinite(n)]
T["nrmse"] = {"voxels": int(len(n)), "nrmse_median": float(np.median(n)), "nrmse_p90": float(np.percentile(n, 90))}
save()
print({k: T[k] for k in ("failed_voxels", "sh_convention_max_rel_diff", "predict_check_rel_diff", "nrmse")}, flush=True)
print("ALL DONE", flush=True)
