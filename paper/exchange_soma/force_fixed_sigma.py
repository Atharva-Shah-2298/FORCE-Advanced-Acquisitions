"""FORCE with the noise floor handled exactly as the toolbox does: sigma is *known* (toolbox
normalised MP-PCA noise map for real data, true sigma in silico) instead of being a marginalised
nuisance. Implemented purely as libraries: one Rician-mean library per sigma bin (same 500k
clean toolbox signals, floor = rice_mean(S, sigma_bin)); each voxel is matched (stock FORCE)
against the library of its sigma bin. Real data: 32 log-spaced bins over the 0.5-99.5th
percentile of the ROI sigma (half-bin error <= ~2.5 %)."""
import json
import sys
import time

import numpy as np

import common as C


def fit_bins(model, Yv, sv, edges):
    L = np.load(f'{C.WS}/libs/{model}_lib.npz')
    S, X = L['clean'], L['X']
    centers = np.sqrt(edges[:-1] * edges[1:])
    idx = np.clip(np.searchsorted(edges, sv) - 1, 0, len(centers) - 1)
    idx[~np.isfinite(sv)] = -1          # toolbox sigma map NaN (sigma/b0 > 99): no fit, as in the toolbox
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


what = sys.argv[1]
tim = {}
if what == 'insilico':
    for model in sys.argv[2:]:
        for snr in (50, 20):
            f = f'{C.WS}/results/insilico_{model}_snr{snr}.npz'
            Z = dict(np.load(f))
            s = 1.0 / snr
            res, tl, tf = fit_bins(model, Z['Y'], np.full(len(Z['Y']), s), np.array([s / 1.01, s * 1.01]))
            Z.update({'Ffix_' + k: v for k, v in res.items()})
            np.savez_compressed(f, **Z)
            tim[f'{model}_snr{snr}'] = {'lib_s': tl, 'fit_s': tf}
            print(model, snr, tim[f'{model}_snr{snr}'], flush=True)
else:
    dataset = what
    I = np.load(f'{C.WS}/results/real_{dataset}_input.npz')
    sv = I['sigma'].astype(float)
    lo, hi = np.nanpercentile(sv, [0.5, 99.5])
    edges = np.geomspace(lo, hi, 33)
    edges[0], edges[-1] = np.nanmin(sv) * 0.999, np.nanmax(sv) * 1.001
    for model in sys.argv[2:] or [m for m, d in C.DATASET.items() if d == dataset]:
        res, tl, tf = fit_bins(model, I['Y'], sv, edges)
        np.savez_compressed(f'{C.WS}/results/real_forcefix_{dataset}_{model}.npz', **res)
        tim[model] = {'n_voxels': len(sv), 'n_sigma_nan_unfitted': int((~np.isfinite(sv)).sum()),
                      'n_sigma_bins': 32, 'lib_floor_s': tl, 'fit_s': tf,
                      'ms_per_voxel': tf / len(sv) * 1e3, 'blas_threads': C.NCORES}
        print(model, tim[model], flush=True)
json.dump(tim, open(f'{C.WS}/results/timing_forcefix_{what}.json', 'w'), indent=1)
print('ALL DONE')
