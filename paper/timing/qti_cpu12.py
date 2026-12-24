#!/usr/bin/env python3
"""Whole-brain wall time of the QTI reference fits of Fig. 2a on the HCP-row footing.

Same host (grg1), same DIPY build (env-prune-combined) and the same rule as
hcp_cpu_fair.py / force_pr_runtime.py: BLAS/OMP fixed at one thread, all
parallelism from N worker processes (default 12) for every method.

QTI (Kerkela LTE/PTE, 235,990 mask voxels, 121 volumes):
  QTI-WLS   DIPY QtiModel(WLS), voxel chunks over N joblib workers
  QTI+      DIPY QtiModel(SDPdc, CLARABEL), voxel chunks over N joblib workers
  FORCE     library: v3 2M-atom generator (FORCEModel.generate, num_cpus=N) + QTI-apparent
            labels (QtiModel WLS on every atom, chunks over N joblib workers);
            fit: index build + ray.init(N) + FORCEModel.fit(engine='ray', n_jobs=N) + maps

Usage: qti_cpu12.py --cores 12 --out results/qti_cpu12/timings.json
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"  # parallelism comes from the worker processes only

ap = argparse.ArgumentParser()
ap.add_argument("--cores", type=int, default=12)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--chunk", type=int, default=5000, help="Ray vox_per_chunk (as the HCP row)")
ap.add_argument("--only", default="qti")
ap.add_argument("--smoke", action="store_true", help="2,000 voxels and 20k atoms, wiring check only")
ap.add_argument("--dipy-gen", type=Path, default=Path(os.path.expandvars("$FORCE_AA_WORK/runtime/dipy113_pkg")),
                help="DIPY build with the per-atom multi_tensor kernel the v3 generator patches")
args = ap.parse_args()
N = args.cores
QTI_CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'], 'qti')
sys.path.insert(0, QTI_CODE)
os.environ["PYTHONPATH"] = os.pathsep.join([QTI_CODE, os.environ.get("PYTHONPATH", "")])

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import dipy  # noqa: E402


def sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, shell=True).stdout.strip()


args.out.parent.mkdir(parents=True, exist_ok=True)
T = {"meta": {"host": platform.node(), "cores": N,
              "cpu_model": sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2").strip(),
              "dipy": dipy.__version__, "dipy_file": dipy.__file__, "numpy": np.__version__,
              "rule": "BLAS/OMP threads = 1; parallelism from N worker processes for every method",
              "ray_vox_per_chunk": args.chunk, "ray_inflight_cap": 2 * N,
              "start": time.strftime("%Y-%m-%d %H:%M:%S"),
              "load_at_start": os.getloadavg()},
     "qti": {}, "ivim": {}}


def save():
    args.out.write_text(json.dumps(T, indent=1))


def rho(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[ok], b[ok])[0])


def ray_fit(model, data, names):
    """Index build + ray.init + fit + maps: the span timed as match_cpu_total in the HCP row."""
    import ray

    t0 = time.perf_counter()
    model._ensure_index() if hasattr(model, "_ensure_index") else None
    t_idx = time.perf_counter() - t0
    t1 = time.perf_counter()
    ray.init(num_cpus=N, include_dashboard=False, logging_level="ERROR",
             _temp_dir=os.path.expandvars("$FORCE_AA_WORK/ray"),
             runtime_env={"env_vars": {"PYTHONPATH": os.environ["PYTHONPATH"],
                                       "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                                       "MKL_NUM_THREADS": "1"}})
    t_init = time.perf_counter() - t1
    t2 = time.perf_counter()
    fit = model.fit(data, engine="ray", n_jobs=N, vox_per_chunk=args.chunk, inflight_cap=2 * N)
    t_fit = time.perf_counter() - t2
    t3 = time.perf_counter()
    maps = {n: np.asarray(getattr(fit, n), dtype=np.float64) for n in names}
    t_gather = time.perf_counter() - t3
    ray.shutdown()
    return maps, {"index_build_s": t_idx, "ray_init_s": t_init, "fit_s": t_fit,
                  "gather_maps_s": t_gather, "total_s": t_idx + t_init + t_fit + t_gather}


# ===================================================================== QTI
def _qti_chunk(bvals, bvecs, btens, sig, method):
    import warnings

    warnings.filterwarnings("ignore")
    from dipy.core.gradients import gradient_table
    from dipy.reconst.qti import QtiModel

    import qti_force as qf

    g = gradient_table(bvals, bvecs=bvecs, btens=btens, b0_threshold=50)
    kw = {"cvxpy_solver": "CLARABEL"} if method == "SDPdc" else {}
    p = QtiModel(g, fit_method=method, **kw).fit(np.asarray(sig, np.float64)).params
    return qf.qti_metrics(p)


def qti_par(bv, bvec, bt, sig, method, n_chunks):
    parts = Parallel(n_jobs=N)(delayed(_qti_chunk)(bv, bvec, bt, sig[c], method)
                               for c in np.array_split(np.arange(len(sig)), n_chunks))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


if "qti" in args.only:
    import qs  # noqa: E402  (loads the 235,990-voxel Kerkela workspace)
    import qti_force as qf  # noqa: E402
    from dipy.reconst.force import FORCEModel  # noqa: E402

    V = qs.VOX.astype(np.float64)[:2000] if args.smoke else qs.VOX.astype(np.float64)
    bv, bvec, bt = qs.BVALS, qs.BVECS, qs.BTENS
    Q = T["qti"]
    Q["voxels"], Q["volumes"] = int(len(V)), int(qs.N_COL)

    t = time.perf_counter()
    wls = qti_par(bv, bvec, bt, V, "WLS", N * 8)
    Q["wls_s"] = time.perf_counter() - t
    print(f"QTI-WLS {Q['wls_s']:.1f} s", flush=True); save()

    t = time.perf_counter()
    sdp = qti_par(bv, bvec, bt, V, "SDPdc", N * 32)
    Q["sdpdc_s"] = time.perf_counter() - t
    Q["rho_wls_vs_sdpdc_ufa"] = rho(wls["ufa"], sdp["ufa"])
    print(f"QTI+ {Q['sdpdc_s']:.1f} s", flush=True); save()

    # The v3 b-tensor generator patches the per-atom multi_tensor kernel of the DIPY build that
    # made the paper's library (1.13.0.dev0+git20261105.631bda8); DIPY master replaced that kernel
    # with fibre tables, so generation runs on that build in a subprocess (same host, N processes).
    n_atoms = 20_000 if args.smoke else 2_000_000
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(args.dipy_gen), QTI_CODE]))
    t = time.perf_counter()
    subprocess.run([sys.executable, f"{QTI_CODE}/gen_lib.py", "v3", str(n_atoms), "1", str(N)],
                   env=env, check=True)
    Q["library_generation_wall_s"] = time.perf_counter() - t
    rec = json.loads(Path(f"{qs.ROOT}/results/gen_timings.jsonl").read_text().splitlines()[-1])
    assert rec["n"] == n_atoms and rec["cores"] == N
    Q["library_generation_s"] = rec["total_s"]
    Q["library_generation_detail"] = {k: rec[k] for k in ("generator_s", "post_s", "total_s")}
    Q["library_generation_dipy"] = "1.13.0.dev0+git20261105.631bda8"
    L = dict(np.load(f"{qs.ROOT}/libs/{rec['lib']}.npz"))
    Q["atoms"] = int(len(L["signals"]))
    print(f"FORCE library generation {Q['library_generation_s']:.1f} s", flush=True); save()

    t = time.perf_counter()
    app = qti_par(bv, bvec, bt, L["signals"], "WLS", N * 16)
    Q["library_labels_s"] = time.perf_counter() - t
    Q["library_s"] = Q["library_generation_s"] + Q["library_labels_s"]
    for k, v in app.items():
        L[f"q_{k}"] = np.where(np.isfinite(v), v, 0.0).astype(np.float32)
    print(f"FORCE apparent labels {Q['library_labels_s']:.1f} s", flush=True); save()

    t0 = time.perf_counter()
    model = FORCEModel(qs.gtab(), simulations=qs.dipy_sims(L, np.ones(qs.N_COL, bool)),
                       n_neighbors=50, use_posterior=True, posterior_beta=2000.0)
    t_ctor = time.perf_counter() - t0
    del L
    maps, tf = ray_fit(model, V.astype(np.float32), [qs.SLOT[k] for k in ("ufa", "md", "fa")])
    tf["index_build_s"] += t_ctor
    tf["total_s"] += t_ctor
    Q["force_fit"] = tf
    Q["rho_force_vs_sdpdc"] = {k: rho(maps[qs.SLOT[k]], sdp[k]) for k in ("ufa", "md", "fa")}
    print(f"FORCE fit {tf['total_s']:.1f} s; rho vs QTI+ {Q['rho_force_vs_sdpdc']}", flush=True)
    save()
    del model, maps, sdp, wls

T["meta"]["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
save()
print("ALL DONE", flush=True)
