"""Gates for the continuous forward model (fwd.py) and the v4 simulations (eb.py).

G8  compartment formula == dipy.sims.voxel.multi_tensor with the measured
    b-tensors (no dispersion: c2 from the exact axis)
G9  Watson quadrature (10 x 8 nodes) == Monte-Carlo Watson average (2e5
    rejection samples) for kappa in {1, 5, 30}
G10 exact simulation moments vs DIPY QTI-WLS on the noise-free simulation signal
    (agreement expected up to b<=2000 cumulant truncation)
"""

import os
import json
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eb  # noqa: E402
import fwd  # noqa: E402
import qs  # noqa: E402
import qti_force as qf  # noqa: E402
from dipy.sims.voxel import multi_tensor  # noqa: E402

res = {}
mu = fwd.sph(0.7, 1.9)
c2 = ((mu[None] @ fwd.G_AX.T) ** 2)
s = 0.6 * fwd.comp(2.2e-3, 0.0, c2, fwd.B_VAL, fwd.B_DELTA) + \
    0.4 * fwd.comp(1.8e-3, 0.5e-3, c2, fwd.B_VAL, fwd.B_DELTA)
ang = (np.degrees(0.7), np.degrees(1.9))
sd, _ = multi_tensor(qs.gtab(), np.array([[2.2e-3, 0, 0], [1.8e-3, 0.5e-3, 0.5e-3]]), S0=1.0,
                     angles=[ang, ang], fractions=[60, 40], snr=None)
res["G8_comp_vs_dipy_maxabs"] = float(np.abs(s - sd).max())
print("G8 compartment vs dipy multi_tensor(btens):", res["G8_comp_vs_dipy_maxabs"],
      "PASS" if res["G8_comp_vs_dipy_maxabs"] < 1e-10 else "FAIL")

rng = np.random.default_rng(0)
worst = 0.0
for kappa in (1.0, 5.0, 30.0):
    n = rng.normal(size=(800000, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    acc = rng.uniform(size=len(n)) < np.exp(kappa * ((n @ mu) ** 2 - 1))
    n = n[acc][:200000]
    mc = np.exp(-(fwd.B_VAL * 0 + 2.2e-3 * fwd.B_VAL / 3 * (1 - fwd.B_DELTA + 3 * fwd.B_DELTA
                                                           * (n @ fwd.G_AX.T) ** 2))).mean(0)
    q = fwd.comp(2.2e-3, 0.0, (fwd.watson_dirs(mu, kappa) @ fwd.G_AX.T) ** 2, fwd.B_VAL,
                 fwd.B_DELTA)
    worst = max(worst, float(np.abs(mc - q).max()))
res["G9_watson_quadrature_vs_MC_maxabs"] = worst
print("G9 Watson quadrature vs MC (S0=1):", worst, "PASS" if worst < 5e-3 else "FAIL")

names = fwd.layout(nfib=3)
E = np.load(f"{qs.ROOT}/results/eb_params_{sys.argv[1]}.npz")
P = E["params"]
names = [str(x) for x in E["names"]]
sig, D6s, M2s = [], [], []
for i in range(400):
    s_, D6, M2, _, _ = eb.simulation(eb.jitter(P[i % len(P)], names, rng), names)
    sig.append(s_)
    D6s.append(D6)
    M2s.append(M2)
met = qf.qti_metrics_from_moments(np.array(D6s), np.array(M2s))
from dipy.reconst.qti import QtiModel  # noqa: E402

app = qf.qti_metrics(QtiModel(qs.gtab(), fit_method="WLS").fit(np.array(sig)).params)
for k in ("md", "ufa", "fa"):
    ok = np.isfinite(app[k]) & np.isfinite(met[k])
    res[f"G10_rho_exact_vs_apparent_{k}"] = float(np.corrcoef(app[k][ok], met[k][ok])[0, 1])
    print(f"G10 {k}: corr {res[f'G10_rho_exact_vs_apparent_{k}']:.3f}, median exact "
          f"{np.median(met[k][ok]):.4g} apparent {np.median(app[k][ok]):.4g}")
json.dump(res, open(f"{qs.ROOT}/results/validate_fwd.json", "w"), indent=1)
print("ALL DONE")
