"""Shared protocol, priors, FORCE-library and fitting helpers (FORCE vs graymatter_swissknife).

Forward models: the library signals are produced by graymatter_swissknife's own
`model.get_signal` (v1.4.3), i.e. the exact functions its NLS minimises.
Noise floor: Rician mean (toolbox `rice_mean`) of the powder-averaged signal with a
per-simulation nuisance sigma (normalised by S0) ~ logU(SIGMA_RANGE); marginalised by FORCE.
Matching: stock DIPY FORCEModel (k=50, beta=2000, posterior mode).
"""
import os
import sys
import time

import numpy as np

WS = ""  # PUT PATH HERE: folder with data/ds008771, data/cdmd (raw datasets), libs/ and results/ (written here)
sys.path.insert(0, WS + '/gmsk')
from graymatter_swissknife.models.find_model import find_model  # noqa: E402
from graymatter_swissknife.models.parameters.acq_parameters import AcquisitionParameters  # noqa: E402
from graymatter_swissknife.models.noise.rice_mean import rice_mean  # noqa: E402

NCORES = 12
SIGMA_RANGE = (0.005, 0.1)          # normalised sigma = 1/SNR(b0): SNR 10..200

# Per-feature protocol in the toolbox powder-average order (unique Delta, then sorted b).
PROTO = {
    # OpenNeuro ds008771 (Uhl 2026, Connectome 2.0), full 15-feature protocol, delta = 5 ms
    'ds008771': dict(
        delta=np.array([12, 12, 15, 20, 27, 27, 27, 27, 27, 45, 45, 45, 45, 45, 45], float),
        b=np.array([1, 2.5, 5, 7.35, 1, 2.5, 5, 7.5, 10, 1, 2.5, 5, 7.5, 10, 12.5]),
        ndir=np.array([20, 30, 32, 34, 20, 30, 32, 34, 44, 20, 30, 32, 34, 44, 64]),
        nb0={12.0: 3, 15.0: 2, 20.0: 2, 27.0: 3, 45.0: 3}, small_delta=5.0),
    # MGH-USC HCP adult diffusion (Fan 2016), Delta 21.8 / delta 12.9 ms (SANDI's own human data)
    'mgh': dict(
        delta=np.array([21.8, 21.8, 21.8, 21.8]),
        b=np.array([1.0, 3.0, 5.0, 10.0]),
        ndir=np.array([64, 64, 128, 256]),
        nb0={21.8: 40}, small_delta=12.9),
    # CDMD (Tian 2022), Delta = 19 ms block only (Mezzano 2026 SANDI choice), delta = 8 ms
    'cdmd': dict(
        delta=np.full(8, 19.0),
        b=np.array([0.05, 0.35, 0.8, 1.5, 2.4, 3.45, 4.75, 6.0]),
        ndir=np.array([32, 32, 32, 32, 64, 64, 64, 64]),
        nb0={19.0: 50}, small_delta=8.0),
}
# 'sandic' = SANDI on CDMD (same model, second protocol)
DATASET = {'nexi': 'ds008771', 'smex': 'ds008771', 'sandix': 'ds008771', 'sandi': 'mgh', 'sandic': 'cdmd'}
TB_NAME = {'nexi': 'Nexi', 'smex': 'Smex', 'sandix': 'Sandix', 'sandi': 'Sandi', 'sandic': 'Sandi'}

# Priors: support = graymatter_swissknife classic_limits; D_i > D_e (toolbox constraint and
# Uhl 2024 simulation convention); t_ex log-uniform. Order = toolbox parameter order.
PRIORS = {
    'nexi': [('tex', 1, 150, 'log'), ('Di', 0.1, 3.5), ('De', 0.1, 3.5), ('f', 0.1, 0.9)],
    'smex': [('tex', 1, 150, 'log'), ('Di', 0.1, 3.5), ('De', 0.1, 3.5), ('f', 0.1, 0.9)],
    'sandi': [('Di', 0.1, 3.5), ('De', 0.1, 3.5), ('f', 0.05, 0.95), ('rs', 1, 30), ('fs', 0.05, 0.5)],
    'sandix': [('tex', 1, 150, 'log'), ('Di', 0.1, 3.5), ('De', 0.1, 3.5), ('f', 0.05, 0.95),
               ('rs', 1, 30), ('fs', 0.05, 0.5)],
}
PRIORS['sandic'] = PRIORS['sandi']
PARAMS = {m: [p[0] for p in v] for m, v in PRIORS.items()}
BOUNDS = {m: {p[0]: (p[1], p[2]) for p in v} for m, v in PRIORS.items()}
# derived: absolute soma / neurite signal fractions (toolbox f = intra-cellular, fs = soma share)
DERIVED = {'sandi': ['fsoma', 'fneur'], 'sandix': ['fsoma', 'fneur'], 'sandic': ['fsoma', 'fneur']}
RICIAN = {'mgh', 'cdmd'}            # magnitude releases (Rician floor present)

# DIPY FORCE label slots carrying the parameters (posterior-averaged by DIPY itself)
SLOT = {'tex': 'fa', 'Di': 'md', 'De': 'rd', 'f': 'nd', 'fs': 'gm_fraction', 'rs': 'dispersion',
        'log10tex': 'ak', 'sigma': 'csf_fraction', 'fneur': 'wm_fraction', 'fsoma': 'rk'}


def acq(model):
    P = PROTO[DATASET[model]]
    return AcquisitionParameters(P['b'], P['delta'], small_delta=P['small_delta'])


def lim1():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def sample_prior(model, n, rng):
    pri = PRIORS[model]
    out = []
    while sum(len(o) for o in out) < n:
        m = 2 * n
        cols = []
        for p in pri:
            lo, hi = p[1], p[2]
            cols.append(np.exp(rng.uniform(np.log(lo), np.log(hi), m)) if len(p) == 4
                        else rng.uniform(lo, hi, m))
        X = np.stack(cols, 1)
        iDi, iDe = PARAMS[model].index('Di'), PARAMS[model].index('De')
        out.append(X[X[:, iDi] > X[:, iDe]])
    return np.concatenate(out, 0)[:n]


def _sig_chunk(args):
    model, X = args
    m = find_model(TB_NAME[model])
    a = acq(model)
    return np.array([m.get_signal(x, a) for x in X], np.float64)


def clean_signals(model, X, n_proc=NCORES, chunk=2000):
    """Toolbox forward model for every row of X (toolbox parameter order)."""
    from multiprocessing import Pool
    jobs = [(model, X[s:s + chunk]) for s in range(0, len(X), chunk)]
    with Pool(n_proc, initializer=lim1) as pool:
        return np.concatenate(pool.map(_sig_chunk, jobs), 0)


def vec(S):
    """FORCE measurement vector: [b0 = 1, powder-averaged features]."""
    return np.concatenate([np.ones((len(S), 1)), S], 1).astype(np.float32)


def derived(model, X):
    P = PARAMS[model]
    d = {k: X[:, i] for i, k in enumerate(P)}
    if 'tex' in d:
        d['log10tex'] = np.log10(d['tex'])
    if model in DERIVED:
        d['fsoma'] = d['f'] * d['fs']
        d['fneur'] = d['f'] * (1 - d['fs'])
    return d


def dipy_simulations(model, sig, X, sigma):
    n = len(sig)
    z = np.zeros(n, np.float32)
    d = derived(model, X)
    g = lambda k: d[k].astype(np.float32) if k in d else z
    sims = {'signals': sig.astype(np.float32), 'num_fibers': z, 'mk': z, 'kfa': z,
            'labels': np.zeros((n, 1), np.int8), 'fraction_array': np.zeros((n, 1), np.float32)}
    for k, s in SLOT.items():
        sims[s] = sigma.astype(np.float32) if k == 'sigma' else g(k)
    if 'fneur' not in d:
        sims['wm_fraction'] = g('f')
    return sims


def force_model(sims):
    from dipy.core.gradients import gradient_table
    from dipy.reconst.force import FORCEModel
    nf = sims['signals'].shape[1] - 1
    bvals = np.r_[0, 1000.0 * np.arange(1, nf + 1)]
    bvecs = np.r_[[[0, 0, 0]], np.tile([[1.0, 0, 0]], (nf, 1))]
    gt = gradient_table(bvals, bvecs=bvecs, b0_threshold=10)
    return FORCEModel(gt, simulations=sims, n_neighbors=50, use_posterior=True, posterior_beta=2000.0)


def force_fit(fm, Y, model, chunk=200_000):
    """Stock DIPY FORCE fit; returns posterior means + IQR (physical units) per parameter."""
    np.seterr(all='ignore')
    keys = PARAMS[model] + (['log10tex'] if 'tex' in PARAMS[model] else []) + DERIVED.get(model, []) + ['sigma']
    out = {k: [] for k in keys}
    out.update({k + '_iqr': [] for k in keys})
    out['entropy'] = []
    out['pred'] = []
    t0 = time.perf_counter()
    for s in range(0, len(Y), chunk):
        fit = fm.fit(np.ascontiguousarray(Y[s:s + chunk], np.float32), engine='serial')
        for k in keys:
            sl = SLOT[k]
            out[k].append(np.asarray(getattr(fit, sl), np.float32))
            out[k + '_iqr'].append(np.asarray(getattr(fit, 'uncertainty_' + sl), np.float32) * fm._prior_ranges[sl])
        out['entropy'].append(np.asarray(fit.entropy, np.float32))
        out['pred'].append(np.asarray(fit.predicted_signal, np.float32))
    res = {k: np.concatenate(v, 0) for k, v in out.items()}
    res['_seconds'] = time.perf_counter() - t0
    return res


def load_library(model, floor=True):
    L = np.load(f'{WS}/libs/{model}_lib.npz')
    S = L['clean']
    sig = L['sigma'] if floor else np.zeros(len(S))
    Y = vec(rice_mean(S, sig[:, None]) if floor else S)
    return Y, L['X'], sig


def at_bound(name, x, lo, hi, tol=0.005):
    """Within tol x range (log range for t_ex) of the lower / upper bound."""
    x = np.asarray(x, float)
    if name == 'tex':
        x, lo, hi = np.log(x), np.log(lo), np.log(hi)
    t = tol * (hi - lo)
    return np.abs(x - lo) <= t, np.abs(x - hi) <= t


def swissknife_fit(model, Y, sigma, n_cores=NCORES, seed=0):
    """graymatter_swissknife's own NLS path (estimate_model / estimate_model_noiseless):
    grid-search initialisation + L-BFGS-B (analytic Jacobian, tol 1e-14), max_nls_verif = 1,
    toolbox classic_limits. sigma None -> noiseless model, else Rician-mean model with fixed sigma.
    Y: (N, F) powder-averaged signals (no b0 column)."""
    from graymatter_swissknife.nls.gridsearch import find_nls_initialization
    from graymatter_swissknife.nls.nls import nls_parallel
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[v] = '1'          # inherited by the toolbox's joblib workers (12 single-thread procs)
    np.random.seed(seed)
    name = TB_NAME[model] + ('' if sigma is None else 'RiceMean')
    m = find_model(name)
    lim = m.param_lim
    a = acq(model)
    N = len(Y)
    sg = np.zeros(N) if sigma is None else np.asarray(sigma, float)
    t0 = time.perf_counter()
    init = find_nls_initialization(Y, sg, N, a, m, lim, m.grid_search_nb_points)
    t1 = time.perf_counter()
    est, _ = nls_parallel(Y, N, m, a, nls_param_lim=lim, max_nls_verif=1, initial_gt=init, n_cores=n_cores)
    t2 = time.perf_counter()
    return est[:, :len(PARAMS[model])], {'grid_s': t1 - t0, 'nls_s': t2 - t1, 'n': N}
