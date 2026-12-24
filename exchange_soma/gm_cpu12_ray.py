"""Grey-matter FORCE wall time on the Fig. 2a footing: whole MindGrab brain, grg1, BLAS/OMP = 1,
FORCE matching on N Ray workers (DIPY engine="ray", vox_per_chunk 5000, inflight_cap 2N).

Same libraries, priors and noise handling as fullslice.py, on the whole brain instead of one slice:
  ds008771: floor-free libraries, nexi / smex / sandix
  cdmd    : fixed-sigma Rician-mean libraries in 32 log sigma bins, sandic
Input: graymatter_swissknife powder average over data/<ds>/mindgrab_brainmask.nii.gz (not timed).
FORCE fit time = library normalisation + index build + ray.init + fit + gather posterior maps and IQR.
For sandic the per-bin Rician-mean re-simulation is reported as lib_floor_s (library side), as before.
usage: gm_cpu12_ray.py --cores 12 --out ../results/gm_cpu12/timings.json
"""
import argparse, json, os, platform, subprocess, sys, time
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
ap = argparse.ArgumentParser()
ap.add_argument("--cores", type=int, default=12)
ap.add_argument("--chunk", type=int, default=5000)
ap.add_argument("--out", required=True)
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
N = args.cores
import numpy as np
import ray
import dipy
from dipy.reconst.force import FORCEModel
import common as C
from graymatter_swissknife.powderaverage.powderaverage import powder_average, normalize_sigma, save_data_as_npz

T = {"meta": {"host": platform.node(), "cores": N, "dipy": dipy.__version__,
              "cpu_model": subprocess.run("grep -m1 \"model name\" /proc/cpuinfo | cut -d: -f2", shell=True,
                                          capture_output=True, text=True).stdout.strip(),
              "rule": "BLAS/OMP threads = 1; FORCE on N Ray workers", "start": time.strftime("%F %T"),
              "load_at_start": os.getloadavg()}}
os.makedirs(os.path.dirname(args.out), exist_ok=True)
save = lambda: open(args.out, "w").write(json.dumps(T, indent=1))


def ray_init():
    ray.init(num_cpus=N, include_dashboard=False, logging_level="ERROR",
             _temp_dir=os.path.expandvars("$FORCE_AA_WORK/ray"),
             runtime_env={"env_vars": {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}})


def keys(model):
    return C.PARAMS[model] + (["log10tex"] if "tex" in C.PARAMS[model] else []) + C.DERIVED.get(model, []) + ["sigma"]


def make_model(sims):
    from dipy.core.gradients import gradient_table
    nf = sims["signals"].shape[1] - 1
    gt = gradient_table(np.r_[0, 1000.0 * np.arange(1, nf + 1)],
                        bvecs=np.r_[[[0, 0, 0]], np.tile([[1.0, 0, 0]], (nf, 1))], b0_threshold=10)
    return FORCEModel(gt, simulations=sims, n_neighbors=50, use_posterior=True, posterior_beta=2000.0)


def fit_gather(fm, Y, model):
    t = time.perf_counter()
    fit = fm.fit(np.ascontiguousarray(C.vec(Y), np.float32), engine="ray", n_jobs=N, vox_per_chunk=args.chunk,
                 inflight_cap=2 * N)
    t_fit = time.perf_counter() - t
    t = time.perf_counter()
    out = {}
    for k in keys(model):
        sl = C.SLOT[k]
        out[k] = np.asarray(getattr(fit, sl), np.float32)
        out[k + "_iqr"] = np.asarray(getattr(fit, "uncertainty_" + sl), np.float32) * fm._prior_ranges[sl]
    return out, t_fit, time.perf_counter() - t


def powder(dataset):
    D = f"{C.WS}/data/{dataset}"
    if dataset == "ds008771":
        pre = f"{D}/sub-03_ses-01_"
        dwi, noise, bv, dl = pre + "desc-preproc_dwi.nii.gz", pre + "desc-noisemap_dwi.nii.gz", f"{D}/bvals_ms.txt", f"{D}/delta.txt"
    else:
        dwi, noise, bv, dl = f"{D}/d19_dwi.nii.gz", f"{D}/noisemap.nii.gz", f"{D}/d19_bvals_ms.txt", f"{D}/d19_delta.txt"
    out = f"{D}/pa_wholebrain_mindgrab"
    os.makedirs(out, exist_ok=True)
    pa, b, d, um = powder_average(dwi, bv, dl, f"{D}/mindgrab_brainmask.nii.gz", out)
    ns = normalize_sigma(dwi, noise, bv, out)
    z = np.load(save_data_as_npz(pa, b, d, um, out, normalized_sigma_filename=ns))
    P = C.PROTO[dataset]
    assert np.allclose(z["b"], P["b"]) and np.allclose(z["delta"], P["delta"])
    Y, s = z["signal"].astype(np.float32), z["sigma"].astype(np.float32)
    return (Y[:20000], s[:20000]) if args.smoke else (Y, s)


# ---- ds008771: nexi, smex, sandix
Y, _ = powder("ds008771")
print("ds008771 voxels", len(Y), flush=True)
for model in ("nexi", "smex", "sandix"):
    Ylib, Xlib, siglib = C.load_library(model, floor=False)
    sims = C.dipy_simulations(model, Ylib, Xlib, siglib)
    t = time.perf_counter(); fm = make_model(sims); t_idx = time.perf_counter() - t
    t = time.perf_counter(); ray_init(); t_init = time.perf_counter() - t
    out, t_fit, t_gather = fit_gather(fm, Y, model)
    ray.shutdown()
    T[f"{model}_ds008771"] = {"voxels": len(Y), "index_build_s": t_idx, "ray_init_s": t_init, "fit_s": t_fit,
                              "gather_maps_s": t_gather, "total_s": t_idx + t_init + t_fit + t_gather,
                              "tex_median": float(np.nanmedian(out["tex"])) if "tex" in out else None}
    print(model, {k: round(v, 2) for k, v in T[f"{model}_ds008771"].items() if isinstance(v, float)}, flush=True)
    save()

# ---- cdmd: sandic, 32 sigma bins (force_fixed_sigma.fit_bins with Ray)
Y, sv = powder("cdmd")
sv = sv.astype(float)
lo, hi = np.nanpercentile(sv, [0.5, 99.5])
edges = np.geomspace(lo, hi, 33)
edges[0], edges[-1] = np.nanmin(sv) * 0.999, np.nanmax(sv) * 1.001
centers = np.sqrt(edges[:-1] * edges[1:])
idx = np.clip(np.searchsorted(edges, sv) - 1, 0, len(centers) - 1)
idx[~np.isfinite(sv)] = -1
L = np.load(f"{C.WS}/libs/sandic_lib.npz")
S, X = L["clean"], L["X"]
t = time.perf_counter(); ray_init(); t_init = time.perf_counter() - t
t_lib = t_idx = t_fit = t_gather = 0.0
nfit = 0
for j, c in enumerate(centers):
    sel = np.flatnonzero(idx == j)
    if not len(sel):
        continue
    t = time.perf_counter()
    sims = C.dipy_simulations("sandic", C.vec(C.rice_mean(S, c)), X, np.full(len(X), c))
    t_lib += time.perf_counter() - t
    t = time.perf_counter(); fm = make_model(sims); t_idx += time.perf_counter() - t
    _, tf, tg = fit_gather(fm, Y[sel], "sandic")
    t_fit += tf; t_gather += tg; nfit += len(sel)
ray.shutdown()
T["sandic_cdmd"] = {"voxels": len(Y), "voxels_fitted": nfit, "n_sigma_nan_unfitted": int((idx < 0).sum()),
                    "lib_floor_s": t_lib, "index_build_s": t_idx, "ray_init_s": t_init, "fit_s": t_fit,
                    "gather_maps_s": t_gather, "total_s": t_idx + t_init + t_fit + t_gather}
print("sandic", {k: round(v, 2) for k, v in T["sandic_cdmd"].items() if isinstance(v, float)}, flush=True)
T["meta"]["end"] = time.strftime("%F %T")
save()
print("ALL DONE", flush=True)
