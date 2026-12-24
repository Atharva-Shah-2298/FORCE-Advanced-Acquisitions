"""Cross-check the toolbox forward models used for the libraries against independent
implementations (kernels_ref.py = notes-11 kernels, previously validated to 6e-16 vs the toolbox
NEXI) and check that the stored libraries are the toolbox signals."""
import json

import numpy as np

import common as C
import kernels_ref as K
from graymatter_swissknife.models.NEXI.functions.scipy_smex import smex_signal
from graymatter_swissknife.models.SANDIX.functions.scipy_sandix import sandix_signal

rng = np.random.default_rng(3)
out = {}
Pd = C.PROTO['ds008771']
t = Pd['delta'] - Pd['small_delta'] / 3
X = C.sample_prior('nexi', 300, rng)
tb = C.clean_signals('nexi', X, n_proc=4)
ref = K.nexi(X[:, 0], X[:, 1], X[:, 2], X[:, 3], Pd['b'], t)
out['nexi_toolbox_vs_GL64_maxabs'] = float(np.abs(tb - ref).max())

sm = C.clean_signals('smex', X, n_proc=4)
out['smex_vs_nexi_delta5_maxabs'] = float(np.abs(sm - tb).max())
out['smex_vs_nexi_delta5_median_abs'] = float(np.median(np.abs(sm - tb)))
# narrow-pulse limit: SMEX(delta -> 0.05 ms) vs NEXI(t = Delta)
d = np.array([np.abs(smex_signal(*x, Pd['b'], Pd['delta'], 0.05) - K.nexi(*x[:, None], Pd['b'], Pd['delta'])[0]).max()
              for x in X[:50]])
out['smex_delta0.05_vs_nexi_maxabs'] = float(d.max())

Pm = C.PROTO['mgh']
Xs = C.sample_prior('sandi', 300, rng)
tbs = C.clean_signals('sandi', Xs, n_proc=4)
Di, De, f, rs, fs = Xs.T
sph = K.sphere_gpd(rs, Pm['b'], Pm['delta'], Pm['small_delta'], 3.0)
refs = f[:, None] * (fs[:, None] * sph + (1 - fs[:, None]) * K.stick_sm_analytic(Di, Pm['b'])) \
    + (1 - f[:, None]) * np.exp(-np.outer(De, Pm['b']))
out['sandi_toolbox_vs_independent_maxabs'] = float(np.abs(tbs - refs).max())

Xx = C.sample_prior('sandix', 100, rng)
tbx = C.clean_signals('sandix', Xx, n_proc=4)
tex, Di, De, f, rs, fs = Xx.T
fst, ft = f * fs, f * (1 - fs) / (1 - f * fs)
sphx = K.sphere_gpd(rs, Pd['b'], Pd['delta'], Pd['small_delta'], 3.0)
refx = np.array([fst[i] * sphx[i] + (1 - fst[i]) * smex_signal(tex[i], Di[i], De[i], ft[i], Pd['b'], Pd['delta'], 5.0)
                 for i in range(len(Xx))])
out['sandix_toolbox_vs_sphereGPD_plus_toolboxSMEX_maxabs'] = float(np.abs(tbx - refx).max())
out['sandix_fs0_vs_smex_maxabs'] = float(max(np.abs(sandix_signal(*x[:4], 8.0, 0.0, Pd['b'], Pd['delta'], 5.0)
                                                    - smex_signal(*x[:4], Pd['b'], Pd['delta'], 5.0)).max() for x in Xx[:20]))

nu, s = np.array([0.0, 0.02, 0.05, 0.2, 0.6]), 0.03
z = rng.standard_normal((2, 2_000_000)) * s
mc = np.array([np.abs(v + z[0] + 1j * z[1]).mean() for v in nu])
out['rice_mean_vs_montecarlo_maxabs'] = float(np.abs(C.rice_mean(nu, s) - mc).max())

for m in ('nexi', 'smex', 'sandix', 'sandi'):
    L = np.load(f'{C.WS}/libs/{m}_lib.npz')
    idx = rng.choice(len(L['X']), 50, replace=False)
    out[f'library_{m}_vs_toolbox_get_signal_maxabs'] = float(np.abs(C.clean_signals(m, L['X'][idx], n_proc=4) - L['clean'][idx]).max())
print(json.dumps(out, indent=1))
json.dump(out, open(f'{C.WS}/results/kernel_validation.json', 'w'), indent=1)
print('ALL DONE')
