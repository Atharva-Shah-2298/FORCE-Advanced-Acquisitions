"""Full brain-mask refit of one axial slice (display slice for Fig. 1), FORCE side.

Same engine, libraries, priors and noise handling as the primary real-data runs:
  ds008771 (real-valued release): floor-free library (real_force.py ... free) for nexi, smex, sandix
  cdmd (magnitude): fixed-sigma Rician-mean libraries, 32 log bins (force_fixed_sigma.py) for sandic
Input = the toolbox's own powder average + normalised sigma over the slice brain mask.
Brain mask (both datasets): DIPY MindGrab on the mean b0 (mindgrab_masks.py ->
data/<ds>/mindgrab_brainmask.nii.gz). Every voxel of the mask on the slice is fitted.

usage: fullslice.py <dataset> <z>
writes data/<ds>/mask_full_z<z>.nii.gz, results/fullslice_<ds>_z<z>_input.npz,
       results/fullslice_force_<ds>_z<z>_<model>.npz, results/timing_fullslice_force_<ds>_z<z>.json
"""
import json
import os
import sys
import time

import nibabel as nib
import numpy as np

import common as C
from graymatter_swissknife.powderaverage.powderaverage import powder_average, normalize_sigma, save_data_as_npz

dataset, z = sys.argv[1], int(sys.argv[2])
D = f'{C.WS}/data/{dataset}'
if dataset == 'ds008771':
    pre = f'{D}/sub-03_ses-01_'
    dwi, noise = pre + 'desc-preproc_dwi.nii.gz', pre + 'desc-noisemap_dwi.nii.gz'
    bv, dl = f'{D}/bvals_ms.txt', f'{D}/delta.txt'
    models = ['nexi', 'smex', 'sandix']
else:
    dwi, noise = f'{D}/d19_dwi.nii.gz', f'{D}/noisemap.nii.gz'
    bv, dl = f'{D}/d19_bvals_ms.txt', f'{D}/d19_delta.txt'
    models = ['sandic']
ref = nib.load(f'{D}/mindgrab_brainmask.nii.gz')
brain = np.asarray(ref.dataobj) > 0
mask = np.zeros_like(brain)
mask[:, :, z] = brain[:, :, z]
mname = f'mask_full_z{z}'
nib.save(nib.Nifti1Image(mask.astype(np.uint8), ref.affine), f'{D}/{mname}.nii.gz')

out = f'{D}/pa_full_z{z}'
os.makedirs(out, exist_ok=True)
pa, b, d, um = powder_average(dwi, bv, dl, f'{D}/{mname}.nii.gz', out)
ns = normalize_sigma(dwi, noise, bv, out)
npz = np.load(save_data_as_npz(pa, b, d, um, out, normalized_sigma_filename=ns))
P = C.PROTO[dataset]
assert np.allclose(npz['b'], P['b']) and np.allclose(npz['delta'], P['delta'])
m = npz['mask'].astype(bool)
ijk = np.stack(np.nonzero(m), 1)
Y, sigma = npz['signal'].astype(np.float32), npz['sigma'].astype(np.float32)
np.savez_compressed(f'{C.WS}/results/fullslice_{dataset}_z{z}_input.npz', Y=Y, sigma=sigma, ijk=ijk,
                    z=z, shape=np.array(m.shape), n_brain_slice=int(mask.sum()))
print('voxels', len(Y), 'of', int(mask.sum()), flush=True)


def fit_bins(model, Yv, sv, edges):
    """force_fixed_sigma.fit_bins, verbatim."""
    L = np.load(f'{C.WS}/libs/{model}_lib.npz')
    S, X = L['clean'], L['X']
    centers = np.sqrt(edges[:-1] * edges[1:])
    idx = np.clip(np.searchsorted(edges, sv) - 1, 0, len(centers) - 1)
    idx[~np.isfinite(sv)] = -1
    res = None
    t_lib = t_fit = 0.0
    for j, c in enumerate(centers):
        sel = np.flatnonzero(idx == j)
        if not len(sel):
            continue
        t0 = time.perf_counter()
        fm = C.force_model(C.dipy_simulations(model, C.vec(C.rice_mean(S, c)), X, np.full(len(X), c)))
        t_lib += time.perf_counter() - t0
        fo = C.force_fit(fm, C.vec(Yv[sel]), model)
        t_fit += fo.pop('_seconds')
        if res is None:
            res = {k: np.full((len(Yv),) + v.shape[1:], np.nan, np.float32) for k, v in fo.items()}
        for k, v in fo.items():
            res[k][sel] = v
    return res, t_lib, t_fit


tim = {}
for model in models:
    if dataset == 'ds008771':   # real_force.py <ds> free
        t0 = time.perf_counter()
        Ylib, Xlib, siglib = C.load_library(model, floor=False)
        fm = C.force_model(C.dipy_simulations(model, Ylib, Xlib, siglib))
        t_setup = time.perf_counter() - t0
        fo = C.force_fit(fm, C.vec(Y), model)
        t_fit = fo.pop('_seconds')
        tim[model] = {'variant': 'floor-free library', 'n_voxels': len(Y), 'setup_s': t_setup,
                      'fit_s': t_fit, 'ms_per_voxel': t_fit / len(Y) * 1e3, 'blas_threads': C.NCORES}
    else:                       # force_fixed_sigma.py cdmd sandic
        sv = sigma.astype(float)
        lo, hi = np.nanpercentile(sv, [0.5, 99.5])
        edges = np.geomspace(lo, hi, 33)
        edges[0], edges[-1] = np.nanmin(sv) * 0.999, np.nanmax(sv) * 1.001
        fo, tl, t_fit = fit_bins(model, Y, sv, edges)
        tim[model] = {'variant': 'fixed-sigma Rician-mean libraries (32 bins)', 'n_voxels': len(Y),
                      'n_sigma_nan_unfitted': int((~np.isfinite(sv)).sum()), 'lib_floor_s': tl,
                      'fit_s': t_fit, 'ms_per_voxel': t_fit / len(Y) * 1e3, 'blas_threads': C.NCORES}
    np.savez_compressed(f'{C.WS}/results/fullslice_force_{dataset}_z{z}_{model}.npz', **fo)
    print(model, tim[model], flush=True)
json.dump(tim, open(f'{C.WS}/results/timing_fullslice_force_{dataset}_z{z}.json', 'w'), indent=1)
print('ALL DONE')
