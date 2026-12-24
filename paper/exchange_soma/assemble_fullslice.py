"""Collect the full brain-mask slice refits (fullslice.py + real_swissknife.py on mask_full_z<z>):
deliver/maps_fullslice.npz, deliver/fullslice_metrics.json, deliver/timings_fullslice.json.

usage: assemble_fullslice.py <z_ds008771> <z_cdmd>
Metrics per model on the slice brain mask (voxels fitted by both methods): Spearman rho FORCE vs
toolbox per parameter (scipy, as assemble.py), % voxels at a bound per parameter and for any
parameter (common.at_bound, 0.5 % of range, log range for t_ex). The same numbers restricted to
the slice GM+WM ROI (cortical ribbon | cerebral WM, as prep_*.py) are given for comparison.
"""
import glob
import json
import sys

import nibabel as nib
import numpy as np
from scipy.stats import spearmanr

import common as C

R = f'{C.WS}/results'
DLV = f'{C.WS}/deliver'
TBP = {'tex': 't_ex', 'Di': 'di', 'De': 'de', 'f': 'f', 'rs': 'rs', 'fs': 'fs'}
zs = {'ds008771': int(sys.argv[1]), 'cdmd': int(sys.argv[2])}
SEG = {'ds008771': 'ds008771/sub-03_ses-01_space-dwi_desc-dktaparcaseg_dseg.nii.gz',
       'cdmd': 'cdmd/sub_012_dwi_aparc+aseg.nii.gz'}
RUNS = [('ds008771', 'nexi', 'noiseless'), ('ds008771', 'smex', 'noiseless'),
        ('ds008771', 'sandix', 'noiseless'), ('cdmd', 'sandic', 'rm')]


def keys(model):
    return C.PARAMS[model] + C.DERIVED.get(model, [])


def bound(model, k, x):
    a, b = C.at_bound(k, x, *C.BOUNDS[model][k])
    return a | b


maps, met, tim = {}, {}, {}
for dataset, model, variant in RUNS:
    z = zs[dataset]
    I = np.load(f'{R}/fullslice_{dataset}_z{z}_input.npz')
    ijk = I['ijk']
    F = np.load(f'{R}/fullslice_force_{dataset}_z{z}_{model}.npz')
    d = f'{R}/sk_{dataset}_{model}_mask_full_z{z}_{variant}'
    skv = {}
    for k in C.PARAMS[model]:
        fs = [p for p in glob.glob(f'{d}/*_{TBP[k]}.nii.gz') if 'initialization' not in p]
        assert len(fs) == 1, (d, k, fs)
        skv[k] = np.asarray(nib.load(fs[0]).dataobj, np.float64)[tuple(ijk.T)]
    skd = C.derived(model, np.stack([skv[k] for k in C.PARAMS[model]], 1))
    fo = {k: F[k].astype(np.float64) for k in keys(model)}
    p0 = C.PARAMS[model][0]
    have = np.isfinite(skd[p0]) & np.isfinite(fo[p0])
    seg = np.asarray(nib.load(f'{C.WS}/data/{SEG[dataset]}').dataobj).astype(int)[tuple(ijk.T)]
    roi = ((seg >= 1000) & (seg < 3000)) | np.isin(seg, [2, 41])
    out = {'z': z, 'n_brain_mask_slice': int(I['n_brain_slice']), 'n_input': int(len(ijk)),
           'n_compared': int(have.sum()), 'n_force_fitted': int(np.isfinite(fo[p0]).sum()),
           'n_swissknife_fitted': int(np.isfinite(skd[p0]).sum())}
    for reg, sel0 in (('brain', np.ones(len(ijk), bool)), ('gm_wm_roi', roi)):
        sel = sel0 & have
        r = {'n': int(sel.sum())}
        anyf = np.zeros(sel.sum(), bool)
        anys = np.zeros(sel.sum(), bool)
        for k in keys(model):
            e = {'rho_force_vs_swissknife': float(spearmanr(fo[k][sel], skd[k][sel])[0]),
                 'force_median': float(np.median(fo[k][sel])), 'swissknife_median': float(np.median(skd[k][sel]))}
            if k in C.BOUNDS[model]:
                bf, bs = bound(model, k, fo[k][sel]), bound(model, k, skd[k][sel])
                anyf |= bf
                anys |= bs
                e['force_bound'] = float(bf.mean())
                e['swissknife_bound'] = float(bs.mean())
            r[k] = e
        r['any_bound_force'] = float(anyf.mean())
        r['any_bound_swissknife'] = float(anys.mean())
        if model == 'sandic':   # Fig. 1 f_soma tile: f or f_s at a bound
            r['f_or_fs_bound_swissknife'] = float((bound(model, 'f', skd['f'][sel]) | bound(model, 'fs', skd['fs'][sel])).mean())
            r['f_or_fs_bound_force'] = float((bound(model, 'f', fo['f'][sel]) | bound(model, 'fs', fo['fs'][sel])).mean())
        out[reg] = r
    met[f'{model}_{dataset}_{variant}'] = out
    shape = tuple(I['shape'][:2])
    for src, vals in (('force', fo), ('swissknife', skd)):
        for k in keys(model):
            img = np.full(shape, np.nan, np.float32)
            img[ijk[:, 0], ijk[:, 1]] = vals[k]
            maps[f'{dataset}_{model}_{src}_{k}'] = img
    bm = np.zeros(shape, bool)
    bm[ijk[:, 0], ijk[:, 1]] = True
    maps[f'{dataset}_brain'] = bm
    rimg = np.zeros(shape, np.int8)
    rimg[ijk[:, 0], ijk[:, 1]] = np.where((seg >= 1000) & (seg < 3000), 1, np.where(np.isin(seg, [2, 41]), 2, 3))
    maps[f'{dataset}_region'] = rimg     # 1 cortex, 2 cerebral WM, 3 other brain (deep GM, CSF, ...)
    maps[f'{dataset}_z'] = np.array(z)
    skt = json.load(open(f'{d}/timing.json'))
    ft = json.load(open(f'{R}/timing_fullslice_force_{dataset}_z{z}.json'))[model]
    tim[f'{model}_{dataset}'] = {
        'z': z, 'voxels': int(len(ijk)), 'cores': skt['cores'],
        'swissknife': {'variant': variant, 'wall_s': skt['seconds'], 'cores': skt['cores'],
                       'voxels_fitted': out['n_swissknife_fitted'], 'measured': True},
        'force': {**ft, 'cores': C.NCORES}}
np.savez_compressed(f'{DLV}/maps_fullslice.npz', **maps)
json.dump(met, open(f'{DLV}/fullslice_metrics.json', 'w'), indent=1)
json.dump(tim, open(f'{DLV}/timings_fullslice.json', 'w'), indent=1)
print(json.dumps({k: {r: {'n': v[r]['n'], 'any_sk': v[r]['any_bound_swissknife'], 'any_f': v[r]['any_bound_force']}
                      for r in ('brain', 'gm_wm_roi')} for k, v in met.items()}, indent=1))
print('ALL DONE')
