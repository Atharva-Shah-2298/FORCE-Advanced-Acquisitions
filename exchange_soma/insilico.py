"""In-silico test on the exact real protocols, with the noise model of each data release.

ds008771 models (NEXI, SMEX, SANDIX): the release is complex-MP-PCA real-valued data (Uhl 2026
sec. 2.3) -> Gaussian noise per direction; SwissKnife noiseless model (its path for real-valued
data, Mezzano 2026 sec. 3.3); FORCE floor-free library.
MGH-USC (SANDI): magnitude data -> Rician noise per direction; SwissKnife Rician-mean model with
the true sigma; FORCE Rician-mean library at the true sigma (primary, written by
force_fixed_sigma.py as Ffix_*) and sigma-marginalised library (F_*, secondary).
Per-direction noise (SNR on b0), averaged over each feature's directions, normalised by the mean
noisy b0 of that Delta, clipped to [0, 1] (toolbox powder-average arithmetic)."""
import json
import os
import sys

import numpy as np

import common as C

NTEST = {'nexi': 2000, 'smex': 1500, 'sandix': 400, 'sandi': 2000, 'sandic': 2000}
N_INF = {'nexi': 500, 'smex': 500, 'sandix': 200, 'sandi': 500, 'sandic': 500}
# (noiseless cell smaller: the toolbox L-BFGS-B, tol 1e-14, is slow on exact data; SANDIX NLS
#  costs ~seconds per voxel)
if os.environ.get('GMSK_NTEST'):    # smoke test
    NTEST = {k: int(os.environ['GMSK_NTEST']) for k in NTEST}
    N_INF = dict(NTEST)
SNRS = [np.inf, 50.0, 20.0]
RICIAN = C.RICIAN


def noisy(model, S, snr, rng):
    ds = C.DATASET[model]
    P = C.PROTO[ds]
    if not np.isfinite(snr):
        return np.clip(S, 0, 1)
    s = 1.0 / snr
    if ds in RICIAN:
        meas = lambda v, n: np.abs(v + s * (rng.standard_normal((len(S), n)) + 1j * rng.standard_normal((len(S), n)))).mean(1)
    else:
        meas = lambda v, n: (v + s * rng.standard_normal((len(S), n))).mean(1)
    b0 = {d: meas(1.0, n) for d, n in P['nb0'].items()}
    out = np.empty_like(S)
    for j in range(S.shape[1]):
        out[:, j] = meas(S[:, j:j + 1], P['ndir'][j]) / b0[float(P['delta'][j])]
    return np.clip(out, 0, 1)


models = sys.argv[1:] or ['nexi', 'sandi', 'smex', 'sandix']
timing = {}
for model in models:
    rician = C.DATASET[model] in RICIAN
    rng = np.random.default_rng(12345)
    GT_all = C.sample_prior(model, NTEST[model], rng)
    S_all = C.clean_signals(model, GT_all)
    fms = {}
    for snr in SNRS:
        n = NTEST[model] if np.isfinite(snr) else N_INF[model]
        GT, S = GT_all[:n], S_all[:n]
        floor = rician and np.isfinite(snr)
        if floor not in fms:
            Ylib, Xlib, siglib = C.load_library(model, floor=floor)
            fms[floor] = C.force_model(C.dipy_simulations(model, Ylib, Xlib, siglib))
        Y = noisy(model, S, snr, np.random.default_rng(int(1000 + (snr if np.isfinite(snr) else 0))))
        fo = C.force_fit(fms[floor], C.vec(Y), model)
        sk, skt = C.swissknife_fit(model, Y, np.full(len(Y), 1.0 / snr) if floor else None)
        tag = f'{model}_snr{"inf" if not np.isfinite(snr) else int(snr)}' + ('_smoke' if os.environ.get('GMSK_NTEST') else '')
        np.savez_compressed(f'{C.WS}/results/insilico_{tag}.npz', GT=GT, Y=Y, SK=sk,
                            **{'F_' + k: v for k, v in fo.items() if not k.startswith('_')})
        timing[tag] = {'force_fit_s': fo['_seconds'], 'swissknife': skt, 'n': len(Y), 'cores': C.NCORES,
                       'noise': 'rician' if rician else 'gaussian_real_valued'}
        print(tag, timing[tag], flush=True)
        json.dump(timing, open(f'{C.WS}/results/timing_insilico_{"_".join(models)}.json', 'w'), indent=1)
print('ALL DONE')
