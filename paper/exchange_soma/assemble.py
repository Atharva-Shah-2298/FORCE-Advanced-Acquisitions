"""Collect metrics.json, timings.json, maps_slice.npz and figures."""
import glob
import json
import os
from multiprocessing import Pool

import nibabel as nib
import numpy as np
from scipy.stats import spearmanr

import common as C

R = f'{C.WS}/results'
DLV = f'{C.WS}/deliver'
os.makedirs(DLV, exist_ok=True)
TBP = {'tex': 't_ex', 'Di': 'di', 'De': 'de', 'f': 'f', 'rs': 'rs', 'fs': 'fs'}
rho = lambda a, b: float(spearmanr(a, b)[0]) if len(a) > 2 else float('nan')
med = lambda a: float(np.nanmedian(a)) if len(a) else float('nan')


def keys(model):
    return C.PARAMS[model] + C.DERIVED.get(model, [])


def bound_frac(model, k, x):
    if k not in C.BOUNDS[model]:
        return None
    lo, hi = C.BOUNDS[model][k]
    a, b = C.at_bound(k, x, lo, hi)
    return {'lower': float(a.mean()), 'upper': float(b.mean()), 'any': float((a | b).mean())}


def any_bound(model, est):
    m = np.zeros(len(next(iter(est.values()))), bool)
    for k in C.PARAMS[model]:
        lo, hi = C.BOUNDS[model][k]
        a, b = C.at_bound(k, est[k], lo, hi)
        m |= a | b
    return m


# ---------------------------------------------------------------- in silico
ins = {}
for f in sorted(glob.glob(f'{R}/insilico_*.npz')):
    tag = os.path.basename(f)[9:-4]
    model, snr = tag.rsplit('_snr', 1)
    Z = np.load(f)
    gt = C.derived(model, Z['GT'])
    sk = C.derived(model, Z['SK'])
    # Rician (MGH, SANDI): primary FORCE = library at the known sigma (as the toolbox), secondary =
    # sigma-marginalised library. Gaussian (ds008771) and SNR inf: floor-free library.
    rician = C.DATASET[model] in C.RICIAN and snr != 'inf'
    P = 'Ffix_' if rician else 'F_'
    fo = {k: Z[P + k] for k in keys(model)}
    fm = {k: Z['F_' + k] for k in keys(model)}
    cell = {'n': int(len(Z['GT'])),
            'noise': 'rician' if C.DATASET[model] in C.RICIAN else 'gaussian (real-valued)',
            'swissknife_model': 'RiceMean, true sigma' if rician else 'noiseless',
            'force_variant': 'Rician-mean library at the known sigma' if rician else 'floor-free library'}
    for k in keys(model):
        e_f, e_s = np.abs(fo[k] - gt[k]), np.abs(sk[k] - gt[k])
        cell[k] = {'force_mae': float(e_f.mean()), 'swissknife_mae': float(e_s.mean()),
                   'force_rho': rho(fo[k], gt[k]), 'swissknife_rho': rho(sk[k], gt[k]),
                   'force_bias': float((fo[k] - gt[k]).mean()), 'swissknife_bias': float((sk[k] - gt[k]).mean()),
                   'force_bound': bound_frac(model, k, fo[k]), 'swissknife_bound': bound_frac(model, k, sk[k]),
                   'truth_bound': bound_frac(model, k, gt[k]),
                   'force_median_iqr': float(np.median(Z[P + k + '_iqr'])),
                   'rho_force_iqr_vs_abs_error': rho(Z[P + k + '_iqr'], e_f)}
        if rician:
            cell[k]['force_sigma_marginal_mae'] = float(np.abs(fm[k] - gt[k]).mean())
            cell[k]['force_sigma_marginal_rho'] = rho(fm[k], gt[k])
    cell['any_bound_force'] = float(any_bound(model, fo).mean())
    cell['any_bound_swissknife'] = float(any_bound(model, sk).mean())
    cell['any_bound_truth'] = float(any_bound(model, gt).mean())
    cell['force_neff_median'] = float(np.median(np.exp(Z[P + 'entropy'])))
    ins.setdefault(model, {})['snr' + snr] = cell


# ---------------------------------------------------------------- real data
def sk_maps(dataset, model, mask, variant):
    d = f'{R}/sk_{dataset}_{model}_{mask}_{variant}'
    out = {}
    for k in C.PARAMS[model]:
        fs = [p for p in glob.glob(f'{d}/*_{TBP[k]}.nii.gz') if 'initialization' not in p]
        assert len(fs) == 1, (d, k, fs)
        out[k] = np.asarray(nib.load(fs[0]).dataobj, np.float64)
    return out, json.load(open(f'{d}/timing.json'))


def _pred(args):
    model, X, s = args
    a = C.acq(model)
    if s is None:
        m = C.find_model(C.TB_NAME[model])
        return np.array([m.get_signal(x, a) for x in X])
    m = C.find_model(C.TB_NAME[model] + 'RiceMean')
    return np.array([m.get_signal(np.r_[x, si], a) for x, si in zip(X, s)])


def sk_pred(model, X, s):
    jobs = [(model, X[i:i + 1000], None if s is None else s[i:i + 1000]) for i in range(0, len(X), 1000)]
    with Pool(C.NCORES, initializer=C.lim1) as p:
        return np.concatenate(p.map(_pred, jobs), 0)


real, maps, timing_sk = {}, {}, {}
# (dataset, model, toolbox mask, toolbox variant, FORCE primary file prefix, primary?)
# ds008771 = real-valued release -> toolbox noiseless path vs floor-free FORCE library (primary);
# toolbox Rician-mean default vs FORCE library at the noise-map sigma reported as a sensitivity run.
RUNS = [('ds008771', 'nexi', 'mask_subset', 'noiseless', 'real_forcefree', True),
        ('ds008771', 'smex', 'mask_subset2', 'noiseless', 'real_forcefree', True),
        ('ds008771', 'sandix', 'mask_subset2', 'noiseless', 'real_forcefree', True),
        ('ds008771', 'nexi', 'mask_subset', 'rm', 'real_forcefix', False),
        ('mgh', 'sandi', 'mask_subset', 'rm', 'real_forcefix', True),
        ('cdmd', 'sandic', 'mask_slice', 'rm', 'real_forcefix', True)]
for dataset, model, mask, variant, fpre, primary in RUNS:
    if not os.path.exists(f'{R}/sk_{dataset}_{model}_{mask}_{variant}/timing.json'):
        continue
    I = np.load(f'{R}/real_{dataset}_input.npz')
    F = np.load(f'{R}/{fpre}_{dataset}_{model}.npz')
    FM = np.load(f'{R}/real_force_{dataset}_{model}.npz')            # sigma-marginalised library
    ijk = I['ijk']
    skm, skt = sk_maps(dataset, model, mask, variant)
    skv = {k: v[tuple(ijk.T)] for k, v in skm.items()}
    # compared voxels: fitted by the toolbox and by FORCE (FORCE skips the 2 MGH voxels whose
    # toolbox sigma map is NaN)
    have = np.isfinite(skv[C.PARAMS[model][0]]) & np.isfinite(F[C.PARAMS[model][0]])
    # all real-data comparisons restricted to one representative axial slice (z_disp)
    onsl = ijk[:, 2] == int(I['z_disp'])
    regions = {'gm': (I['ctx'] if 'ctx' in I.files else I['gm']) & onsl, 'wm': I['wm'] & onsl}
    fo = {k: F[k] for k in keys(model)}
    skd = C.derived(model, np.stack([skv[k] for k in C.PARAMS[model]], 1))
    # fit residuals on the toolbox-fitted voxels
    Xsk = np.stack([skv[k][have] for k in C.PARAMS[model]], 1)
    psk = sk_pred(model, Xsk, I['sigma'][have] if variant == 'rm' else None)
    rm_sk = np.sqrt(((psk - I['Y'][have]) ** 2).mean(1))
    rm_fo = np.sqrt(((F['pred'][have][:, 1:] - I['Y'][have]) ** 2).mean(1))
    out = {'n_roi_voxels': int(len(ijk)), 'n_swissknife_voxels': int(have.sum()), 'mask': mask,
           'swissknife_variant': variant, 'force_library': fpre, 'primary_comparison': primary}
    for reg, rmask in regions.items():
        sel = rmask & have
        r = {'n_compared': int(sel.sum()), 'n_force_all': int(rmask.sum())}
        for k in keys(model):
            r[k] = {'rho_force_vs_swissknife': rho(fo[k][sel], skd[k][sel]),
                    'force_median': med(fo[k][sel]), 'swissknife_median': med(skd[k][sel]),
                    'force_median_all_roi_voxels': med(fo[k][rmask]),
                    'force_median_iqr': med(F[k + '_iqr'][sel]),
                    'median_abs_diff': med(np.abs(fo[k][sel] - skd[k][sel])),
                    'force_bound': bound_frac(model, k, fo[k][sel]),
                    'swissknife_bound': bound_frac(model, k, skd[k][sel]),
                    'force_sigma_marginal_median': med(FM[k][sel]),
                    'rho_force_sigma_marginal_vs_swissknife': rho(FM[k][sel], skd[k][sel])}
        r['any_bound_force'] = float(any_bound(model, {k: fo[k][sel] for k in C.PARAMS[model]}).mean())
        r['any_bound_swissknife'] = float(any_bound(model, {k: skd[k][sel] for k in C.PARAMS[model]}).mean())
        r['rmse_median_force'] = med(rm_fo[sel[have]])
        r['rmse_median_swissknife'] = med(rm_sk[sel[have]])
        r['sigma_norm_noisemap_median'] = med(I['sigma'][sel])
        r['force_sigma_marginal_posterior_sigma_median'] = med(FM['sigma'][sel])
        r['rmse_median_force_sigma_marginal'] = med(np.sqrt(((FM['pred'][sel][:, 1:] - I['Y'][sel]) ** 2).mean(1)))
        r['force_neff_median'] = med(np.exp(F['entropy'][sel]))
        out[reg] = r
    real[f'{model}_{dataset}_{variant}'] = out
    n_full = int(sum(regions[k].sum() for k in regions))
    n_fit = int(np.isfinite(skv[C.PARAMS[model][0]]).sum())
    per_vox = skt['seconds'] / n_fit
    n_slice = int((have & onsl).sum())
    timing_sk[f'{model}_{dataset}_{variant}'] = {'swissknife_wall_s': skt['seconds'], 'cores': skt['cores'],
                                       'voxels_fitted_in_run': n_fit, 's_per_voxel_wall': per_vox,
                                       'slice_gm_wm_voxels': n_slice,
                                       'slice_wall_s': per_vox * n_slice,
                                       'slice_wall_s_is_measured': bool(n_fit == n_slice)}
    if not primary:
        continue
    z = int(I['z_disp'])
    sl = ijk[:, 2] == z
    shape = tuple(I['shape'][:2])
    for src, vals in (('force', fo), ('swissknife', skd)):
        for k in keys(model):
            img = np.full(shape, np.nan, np.float32)
            v = vals[k][sl]
            img[ijk[sl, 0], ijk[sl, 1]] = v
            maps[f'{dataset}_{model}_{src}_{k}'] = img
    for k in keys(model):
        img = np.full(shape, np.nan, np.float32)
        img[ijk[sl, 0], ijk[sl, 1]] = F[k + '_iqr'][sl]
        maps[f'{dataset}_{model}_force_{k}_iqr'] = img
    reg_img = np.zeros(shape, np.int8)
    reg_img[ijk[sl, 0], ijk[sl, 1]] = np.where(regions['gm'][sl], 1, np.where(regions['wm'][sl], 2, 3))
    maps[f'{dataset}_region'] = reg_img
    maps[f'{dataset}_z'] = np.array(z)

np.savez_compressed(f'{DLV}/maps_slice.npz', **maps)
metrics = {'kernel_validation': json.load(open(f'{R}/kernel_validation.json')),
           'prep': {d: json.load(open(f'{R}/prep_{d}.json')) for d in ('ds008771', 'mgh', 'cdmd')
                    if os.path.exists(f'{R}/prep_{d}.json')},
           'insilico': ins, 'real': real,
           'force_settings': {'n_neighbors': 50, 'posterior_beta': 2000, 'use_posterior': True,
                              'library_simulations': 500000, 'seed': 2298,
                              'sigma_nuisance_prior': ['logU', *C.SIGMA_RANGE], 'priors': C.PRIORS}}
json.dump(metrics, open(f'{DLV}/metrics.json', 'w'), indent=1)

tim = {'swissknife_real': timing_sk}
for f in glob.glob(f'{R}/timing_*.json'):
    tim[os.path.basename(f)[7:-5]] = json.load(open(f))
json.dump(tim, open(f'{DLV}/timings.json', 'w'), indent=1)
print('ALL DONE')
