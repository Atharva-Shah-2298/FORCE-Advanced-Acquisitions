#!/usr/bin/env python3
"""One timed repetition of the Fig. D26 FORCE pipeline on HCP 165840, DIPY PR #4362 head.

Components (as in the original figure): Generation, DTI+DKI (library labels),
Matching, I/O. Matching variants:
  cpu : FORCEModel.fit(engine='ray', n_jobs=24)            (DIPY-supported Ray engine)
  gpu : exact FAISS GpuIndexFlatIP, k=50                    (original hcp_uncertainty.py:615-651)
  acc : FAISS GpuIndexIVFFlat nlist=1000 nprobe=20, k=50    (original Dbrain.py:580-600)
GPU/ACC reuse DIPY's own post-search arithmetic (penalty, uncertainty/ambiguity,
argmax, library look-up) so that every variant writes the same 17 maps.
"""
import argparse
import gc
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ap = argparse.ArgumentParser()
ap.add_argument('--rep', type=int, required=True)
ap.add_argument('--out-root', type=Path, default=HERE.parent / 'results' / 'pr_runs')
ap.add_argument('--atoms', type=int, default=500000)
ap.add_argument('--voxels', type=int, default=None, help='debug: limit fitted voxels')
ap.add_argument('--cpus', type=int, default=24)
ap.add_argument('--variants', default='cpu,gpu,acc')
ap.add_argument('--batch', type=int, default=1000, help='generation batch size')
ap.add_argument('--match-chunk', type=int, default=5000, help='Ray vox_per_chunk')
ap.add_argument('--gpu-chunk', type=int, default=10000)
ap.add_argument('--table-threads', type=int, default=8)
ap.add_argument('--label-threads', type=int, default=int(os.environ.get('OPENBLAS_NUM_THREADS', '1')))
ap.add_argument('--cleaned-dwi', action='store_true',
                help='supplementary timing: also write the 4D predicted signal (cleaned DWI)')
ap.add_argument('--keep-library', action='store_true')
ap.add_argument('--worktree', default=os.path.expandvars("$FORCE_AA_WORK/runtime/dipy-pr"), help='source worktree recorded in timings.json')
ap.add_argument('--max-load', type=float, default=3.0)
args = ap.parse_args()

import numpy as np  # noqa: E402
import nibabel as nib  # noqa: E402
import tqdm  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

import dipy  # noqa: E402
from dipy.core.gradients import gradient_table  # noqa: E402
from dipy.io.gradients import read_bvals_bvecs  # noqa: E402
import dipy.sims.force as sims_force  # noqa: E402
from dipy.sims.force import load_force_simulations, save_force_simulations  # noqa: E402
from dipy.reconst.force import FORCEModel, compute_uncertainty_ambiguity  # noqa: E402
from rt_common import Recorder, gpu_snapshot, read_loadavg  # noqa: E402

DATA = Path(os.environ.get('FORCE_HCP_DIR', os.path.expandvars("$FORCE_AA_WORK/165840")))
DWI = os.environ.get('FORCE_HCP_DWI', 'denoised_arr_p2s.nii.gz')
OUT = args.out_root / f'rep{args.rep}'
OUT.mkdir(parents=True, exist_ok=True)
variants = args.variants.split(',')

MAP_NAMES = ['fa', 'md', 'rd', 'ak', 'rk', 'mk', 'kfa', 'wm_fraction', 'gm_fraction',
             'csf_fraction', 'num_fibers', 'dispersion', 'nd', 'ufa_wm', 'ufa_voxel',
             'uncertainty', 'ambiguity']
LIB_MAPS = [m for m in MAP_NAMES if m not in ('uncertainty', 'ambiguity')]


def sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, shell=True).stdout.strip()


meta = {
    'rep': args.rep, 'atoms': args.atoms, 'cpus': args.cpus,
    'dipy': dipy.__version__, 'dipy_file': str(Path(dipy.__file__).resolve()),
    'dipy_force_py_sha1': sh(f'sha1sum {sims_force.__file__}').split()[0],
    'worktree_head': sh(f'git -C {args.worktree} rev-parse HEAD'),
    'numpy': np.__version__, 'python': sys.version.split()[0],
    'host': platform.node(), 'cpu_model': sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2").strip(),
    'logical_cpus': os.cpu_count(),
    'governor': sh('cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null'),
    'env': {k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
    'args': {k: str(v) for k, v in vars(args).items()},
    'start_time': time.strftime('%Y-%m-%d %H:%M:%S'),
    'load_at_start': read_loadavg(), 'gpu_at_start': gpu_snapshot(),
}
rec = Recorder(str(OUT / 'timings.json'), meta)
waited = rec.wait_quiet(max_load=args.max_load)
meta['waited_for_quiet_s'] = waited
print(f'== rep {args.rep}: waited {waited:.0f}s for load<{args.max_load}; load {read_loadavg()}', flush=True)

# ------------------------------------------------------------------ I/O: read
with rec.stage('io_read_hcp'):
    bvals, bvecs = read_bvals_bvecs(DATA / 'bvals', DATA / 'bvecs')
    gtab = gradient_table(bvals, bvecs=bvecs)
    mask_img = nib.load(DATA / 'nodif_brain_mask.nii.gz')
    mask = np.asarray(mask_img.dataobj) > 0
    img = nib.load(DATA / DWI)
    data = np.asarray(img.dataobj, dtype=np.float32)
assert data.shape[:3] == mask.shape and data.shape[3] == bvals.size
with rec.stage('io_extract_voxels'):
    coords = np.flatnonzero(mask)
    if args.voxels:
        coords = coords[:args.voxels]
    vox = np.ascontiguousarray(data.reshape(-1, data.shape[-1])[coords])
vol_shape = mask.shape
affine = img.affine
n_vox = len(coords)
meta['fit_voxels'] = int(n_vox)
meta['mask_voxels_total'] = int(mask.sum())
del data
gc.collect()

# ------------------------------------------------------- Generation + labels
bars = {}
_orig_tqdm = tqdm.tqdm


class TimedBar(_orig_tqdm):
    """Records start/end of the library's own progress bars (Simulating / DTI fitting / Kurtosis Estimation)."""

    def __init__(self, *a, **kw):
        self._bench_desc = kw.get('desc')
        super().__init__(*a, **kw)
        if self._bench_desc:
            bars[self._bench_desc] = {'start': time.perf_counter()}

    def close(self):
        if self._bench_desc and 'end' not in bars.get(self._bench_desc, {}):
            bars[self._bench_desc]['end'] = time.perf_counter()
        return super().close()


table_info = {}
_orig_table = sims_force.fiber_signal_table


def _timed_table(*a, **kw):
    with threadpool_limits(limits=args.table_threads):
        t = time.perf_counter()
        out = _orig_table(*a, **kw)
        table_info['seconds'] = time.perf_counter() - t
        table_info['shape'] = list(out.shape)
        table_info['mb'] = out.nbytes / 1e6
    return out


sims_force.fiber_signal_table = _timed_table
tqdm.tqdm = TimedBar
with rec.stage('generate_total') as st:
    simulations = sims_force.generate_force_simulations(
        gtab, num_simulations=args.atoms, num_cpus=args.cpus, batch_size=args.batch,
        compute_dti=True, compute_dki=True, verbose=False)
tqdm.tqdm = _orig_tqdm
sims_force.fiber_signal_table = _orig_table
dti_s = bars['DTI fitting']['end'] - bars['DTI fitting']['start']
dki_s = bars['Kurtosis Estimation']['end'] - bars['Kurtosis Estimation']['start']
sim_s = bars['Simulating']['end'] - bars['Simulating']['start']
rec.data['derived'] = {
    'generation_s': st.seconds - dti_s - dki_s,        # table build + signal simulation + dict assembly
    'generation_table_build_s': table_info.get('seconds'),
    'generation_simulating_bar_s': sim_s,
    'dti_labels_s': dti_s, 'dki_labels_s': dki_s, 'dti_dki_s': dti_s + dki_s,
    'table': table_info,
}
rec.flush()
print('derived', json.dumps(rec.data['derived']), flush=True)

# ------------------------------------------------------------ I/O: library
lib_path = OUT / 'force_library.npz'
with rec.stage('io_write_library'):
    save_force_simulations(simulations, lib_path)
meta['library_bytes'] = lib_path.stat().st_size
del simulations
gc.collect()
with rec.stage('io_read_library'):
    sim = load_force_simulations(lib_path)
sim = {k: np.asarray(v) for k, v in sim.items()}
assert sim['signals'].shape == (args.atoms, bvals.size)
if not args.keep_library:
    lib_path.unlink()


# ----------------------------------------------------------------- map output
def write_maps(tag, maps):
    mdir = OUT / f'maps_{tag}'
    mdir.mkdir(exist_ok=True)
    flat = np.zeros(int(np.prod(vol_shape)), dtype=np.float32)
    for name, values in maps.items():
        flat[:] = 0
        flat[coords] = values
        nib.save(nib.Nifti1Image(flat.reshape(vol_shape).copy(), affine), mdir / f'{name}.nii.gz')


def summarize(maps):
    return {k: float(np.nanmean(v)) for k, v in maps.items()}


results_means = {}
penalty = 1e-5
n_neighbors = 50
penalty_array = (penalty * sim['num_fibers']).astype(np.float32)


# --------------------------------------------------------------- CPU (Ray)
def run_cpu():
    import ray
    fit = None
    with rec.stage('match_cpu_total') as st:
        t0 = time.perf_counter()
        model = FORCEModel(gtab, simulations=sim)  # normalise library + build index
        rec.data.setdefault('derived', {})['match_cpu_index_build_s'] = time.perf_counter() - t0
        saved = {k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}
        for k in saved:
            os.environ[k] = '1'            # one BLAS/OMP thread inside each Ray worker
        t1 = time.perf_counter()
        ray.init(num_cpus=args.cpus, include_dashboard=False, logging_level='ERROR',
                 _temp_dir=os.path.expandvars("$FORCE_AA_WORK/ray"))
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        rec.data['derived']['match_cpu_ray_init_s'] = time.perf_counter() - t1
        t2 = time.perf_counter()
        fit = model.fit(vox, engine='ray', n_jobs=args.cpus, vox_per_chunk=args.match_chunk,
                        inflight_cap=2 * args.cpus)
        rec.data['derived']['match_cpu_fit_s'] = time.perf_counter() - t2
        t3 = time.perf_counter()
        maps = {name: np.asarray(getattr(fit, name), dtype=np.float32) for name in MAP_NAMES}
        rec.data['derived']['match_cpu_gather_maps_s'] = time.perf_counter() - t3
    t = time.perf_counter()
    ray.shutdown()
    rec.data['derived']['match_cpu_ray_shutdown_s'] = time.perf_counter() - t
    return fit, maps


def run_faiss(kind):
    import faiss
    faiss.omp_set_num_threads(args.cpus)
    name = f'match_{kind}_total'
    with rec.stage(name, gpu=True):
        t0 = time.perf_counter()
        lib_norm = np.linalg.norm(sim['signals'], axis=1, keepdims=True)
        lib_norm[lib_norm == 0] = 1.0
        xb = np.ascontiguousarray((sim['signals'] / lib_norm).astype(np.float32))
        res = faiss.StandardGpuResources()
        d = xb.shape[1]
        if kind == 'gpu':
            cfg = faiss.GpuIndexFlatConfig()
            cfg.device = 0
            index = faiss.GpuIndexFlatIP(res, d, cfg)
            index.add(xb)
        else:
            quantizer = faiss.IndexFlatIP(d)
            cpu_index = faiss.IndexIVFFlat(quantizer, d, 1000, faiss.METRIC_INNER_PRODUCT)
            cpu_index.train(xb)
            cfg = faiss.GpuIndexIVFFlatConfig()
            cfg.device = 0
            index = faiss.GpuIndexIVFFlat(res, cpu_index, cfg)
            index.add(xb)
            index.nprobe = 20
        rec.data.setdefault('derived', {})[f'match_{kind}_index_build_s'] = time.perf_counter() - t0
        del xb

        t1 = time.perf_counter()
        best = np.empty(n_vox, dtype=np.int64)
        unc = np.empty(n_vox, dtype=np.float32)
        amb = np.empty(n_vox, dtype=np.float32)
        starts = list(range(0, n_vox, args.gpu_chunk))

        def search(s):
            q = vox[s:s + args.gpu_chunk]
            norms = np.linalg.norm(q, axis=1, keepdims=True).astype(np.float32)
            norms[norms == 0] = 1.0
            return index.search(np.ascontiguousarray(q / norms), n_neighbors)

        with ThreadPoolExecutor(max_workers=1) as ex:       # search chunk i+1 while post-processing chunk i
            fut = ex.submit(search, starts[0])
            for i, s in enumerate(starts):
                D, I = fut.result()
                if i + 1 < len(starts):
                    fut = ex.submit(search, starts[i + 1])
                S = D - penalty_array[I]
                u, a = compute_uncertainty_ambiguity(S)
                b = np.argmax(S, axis=1)
                e = s + len(D)
                best[s:e] = I[np.arange(len(D)), b]
                unc[s:e], amb[s:e] = u, a
        rec.data['derived'][f'match_{kind}_search_loop_s'] = time.perf_counter() - t1
        t2 = time.perf_counter()
        maps = {m: sim[m][best].astype(np.float32) for m in LIB_MAPS}
        maps['uncertainty'], maps['ambiguity'] = unc, amb
        rec.data['derived'][f'match_{kind}_lookup_maps_s'] = time.perf_counter() - t2
    del index, res
    return best, maps


all_idx = {}
for v in variants:
    rec.wait_quiet(max_load=args.max_load, max_wait=300)
    print(f'== variant {v}', flush=True)
    if v == 'cpu':
        fit, maps = run_cpu()
    else:
        best, maps = run_faiss(v)
        all_idx[v] = best
    with rec.stage(f'io_write_maps_{v}'):
        write_maps(v, maps)
    results_means[v] = summarize(maps)
    rec.data['map_means'] = results_means
    if v == 'cpu' and args.cleaned_dwi:
        with rec.stage('io_write_cleaned_dwi_cpu_supplementary'):
            pred = np.stack([f_ for f_ in (np.asarray(fit.predicted_signal, dtype=np.float32))]) \
                if False else np.asarray(fit.predicted_signal, dtype=np.float32)
            vol4 = np.zeros((int(np.prod(vol_shape)), pred.shape[1]), dtype=np.float32)
            vol4[coords] = pred
            nib.save(nib.Nifti1Image(vol4.reshape(*vol_shape, pred.shape[1]), affine), OUT / 'cleaned_dwi_cpu.nii.gz')
            del vol4, pred
        (OUT / 'cleaned_dwi_cpu.nii.gz').unlink()
    if v == 'cpu':
        del fit
    gc.collect()
    rec.flush()

rec.data['meta']['end_time'] = time.strftime('%Y-%m-%d %H:%M:%S')
rec.data['meta']['load_at_end'] = read_loadavg()
rec.flush()
rec.sampler.stop()
print('DONE rep', args.rep, flush=True)
