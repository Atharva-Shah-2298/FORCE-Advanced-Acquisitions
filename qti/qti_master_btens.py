#!/usr/bin/env python3
"""QTI on DIPY master with the b-tensor Chebyshev fiber table (branch force-btensor-table):
500,000-atom library, QTI-apparent labels, stock matching (k = 50, beta = 2,000), whole brain.

Same footing as qti_ivim_cpu12.py (grg1, BLAS at one thread, N worker processes):
  library: FORCEModel.generate(num_simulations=500k, num_cpus=N) on the measured LTE/PTE b-tensors
           + QTI-apparent labels (DIPY QtiModel WLS on every atom, chunks over N joblib workers)
  fit    : index build + ray.init(N) + FORCEModel.fit(engine='ray', n_jobs=N) + maps
Two diffusivity priors, both public generate() arguments: DIPY defaults and the broadened in vivo
ranges of the QTI tuning (gen_lib.WIDE). Agreement: Spearman rho against QTI+ (SDPdc) over all
235,990 brain voxels for the six reported QTI maps.
Usage: qti_master_btens.py --cores 12 --out results/qti_master_btens/timings.json
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

ap = argparse.ArgumentParser()
ap.add_argument("--cores", type=int, default=12)
ap.add_argument("--atoms", type=int, default=500_000)
ap.add_argument("--chunk", type=int, default=5000)
ap.add_argument("--priors", default="default,wide")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--save-maps", type=Path, default=None, help="npz with the FORCE maps per prior")
args = ap.parse_args()
N = args.cores
QTI_CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, QTI_CODE)
os.environ["PYTHONPATH"] = os.pathsep.join([QTI_CODE, os.environ.get("PYTHONPATH", "")])

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import dipy  # noqa: E402
from dipy.reconst.force import FORCEModel  # noqa: E402

import qs  # noqa: E402
import qti_force as qf  # noqa: E402

PRIORS = {"default": None,
          "wide": {"wm_d_par_range": (1.5e-3, 3.0e-3), "wm_d_perp_range": (0.2e-3, 1.5e-3),
                   "gm_d_iso_range": (0.4e-3, 2.0e-3), "csf_d": 3.0e-3}}
V = qs.VOX.astype(np.float32)
QP = np.load(f"{qs.ROOT}/orig/qti_maps.npz")
T = {"meta": {"host": platform.node(), "cores": N, "dipy": dipy.__version__, "atoms": args.atoms,
              "voxels": int(len(V)), "volumes": int(qs.N_COL),
              "rule": "BLAS/OMP threads = 1; parallelism from N worker processes",
              "start": time.strftime("%Y-%m-%d %H:%M:%S"), "load_at_start": os.getloadavg()}}
args.out.parent.mkdir(parents=True, exist_ok=True)
save = lambda: args.out.write_text(json.dumps(T, indent=1))  # noqa: E731


def rho(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[ok], b[ok])[0])


def _labels(bv, bvec, bt, sig):
    from dipy.core.gradients import gradient_table
    from dipy.reconst.qti import QtiModel

    import qti_force as qf

    g = gradient_table(bv, bvecs=bvec, btens=bt, b0_threshold=50)
    return qf.qti_metrics(QtiModel(g, fit_method="WLS").fit(np.asarray(sig, np.float64)).params)


maps_out = {}
for prior in args.priors.split(","):
    R = T[prior] = {"diffusivity_config": PRIORS[prior] or "DIPY default"}
    t = time.perf_counter()
    gen = FORCEModel(qs.gtab())
    gen.generate(num_simulations=args.atoms, num_cpus=N, seed=1, compute_dti=False,
                 use_cache=False, diffusivity_config=PRIORS[prior])
    R["library_generation_s"] = time.perf_counter() - t
    L = {k: np.asarray(v) for k, v in gen.simulations.items()
         if hasattr(v, "__len__") and len(v) == args.atoms}
    del gen
    print(f"{prior}: generation {R['library_generation_s']:.1f} s; keys {sorted(L)}", flush=True)
    t = time.perf_counter()
    parts = Parallel(n_jobs=N)(delayed(_labels)(qs.BVALS, qs.BVECS, qs.BTENS, L["signals"][c])
                               for c in np.array_split(np.arange(args.atoms), N * 16))
    R["library_labels_s"] = time.perf_counter() - t
    R["library_s"] = R["library_generation_s"] + R["library_labels_s"]
    for k in parts[0]:
        v = np.concatenate([p[k] for p in parts])
        L[f"q_{k}"] = np.where(np.isfinite(v), v, 0.0).astype(np.float32)
    print(f"{prior}: labels {R['library_labels_s']:.1f} s", flush=True)
    save()

    import ray

    t0 = time.perf_counter()
    model = FORCEModel(qs.gtab(), simulations=qs.dipy_sims(L, np.ones(qs.N_COL, bool)),
                       n_neighbors=50, use_posterior=True, posterior_beta=2000.0)
    t_idx = time.perf_counter() - t0
    del L
    t1 = time.perf_counter()
    ray.init(num_cpus=N, include_dashboard=False, logging_level="ERROR",
             _temp_dir=os.path.expandvars("$FORCE_AA_WORK/ray"),
             runtime_env={"env_vars": {"PYTHONPATH": os.environ["PYTHONPATH"],
                                       "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                                       "MKL_NUM_THREADS": "1"}})
    t_init = time.perf_counter() - t1
    t2 = time.perf_counter()
    fit = model.fit(V, engine="ray", n_jobs=N, vox_per_chunk=args.chunk, inflight_cap=2 * N)
    t_fit = time.perf_counter() - t2
    t3 = time.perf_counter()
    M = {k: np.asarray(getattr(fit, qs.SLOT[k]), np.float64) for k in qs.REPORT}
    t_gather = time.perf_counter() - t3
    ray.shutdown()
    R["force_fit"] = {"index_build_s": t_idx, "ray_init_s": t_init, "fit_s": t_fit,
                      "gather_maps_s": t_gather, "total_s": t_idx + t_init + t_fit + t_gather}
    R["rho_vs_QTI+"] = {k: rho(M[k], QP[f"sdp_{k}"]) for k in qs.REPORT}
    R["rho_vs_QTI+_WM"] = {k: rho(M[k][qs.TISSUE["WM"]], QP[f"sdp_{k}"][qs.TISSUE["WM"]])
                           for k in qs.REPORT}
    print(f"{prior}: fit {R['force_fit']['total_s']:.1f} s; rho {R['rho_vs_QTI+']}", flush=True)
    maps_out.update({f"{prior}__{k}": v.astype(np.float32) for k, v in M.items()})
    save()
    del model, fit

if args.save_maps:
    np.savez(args.save_maps, **maps_out)
T["meta"]["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
save()
print("ALL DONE", flush=True)
