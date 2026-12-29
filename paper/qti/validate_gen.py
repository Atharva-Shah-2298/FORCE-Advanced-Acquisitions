"""Gates for the new simulation components (gen_lib.py). All must PASS.

G1 closed-form powder stick == 20k-direction numerical orientation average
G2 rotation: same seed with/without per-simulation rotation -> identical
   rotation-invariant labels (exact QTI metrics, fractions), different
   signals; rotated-kernel signal == dipy single_tensor/btens synthesis of
   the rotated compartments
G3 CSF substitution with csf_d in (3.5, 3.5) == generator run with csf_d=3.5
G4 GM neurite substitution (closed form) == qti_force.apply_gm_neurites
   (500-direction numerical powder average) on the same simulations
G5 exact QTI labels vs DIPY QTI fit to the noise-free simulation signals
   (b<=2000 cumulant fit; agreement expected, not identity)
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_lib as gl  # noqa: E402
import qs  # noqa: E402
import qti_force as qf  # noqa: E402

res = {}

# G1
b, bd = gl.b_shape(qs.BTENS)
u = qf._fibonacci_dirs(20000)
nBn = np.einsum("di,mij,dj->md", u, qs.BTENS, u)
da = np.array([0.3e-3, 1.0e-3, 2.0e-3, 3.0e-3])
num = np.exp(-da[:, None, None] * nBn[None]).mean(2)
ana = gl.powder_stick(da, b, bd)
res["G1_powder_stick_maxabs"] = float(np.abs(num - ana).max())
print("G1 powder stick max |num-closed|:", res["G1_powder_stick_maxabs"],
      "PASS" if res["G1_powder_stick_maxabs"] < 1e-4 else "FAIL")

# G2
A, _, _ = gl.generate("default", 2000, 777, 2)
gl.MODELS["_rotcheck"] = dict(diff=gl.DEFAULT, rotate=True)
B_, _, _ = gl.generate("_rotcheck", 2000, 777, 2)
inv = max(float(np.nanmax(np.abs(A[f"q_{k}"] - B_[f"q_{k}"]))) for k in ("md", "ufa", "c_md", "fa"))
frac = float(np.abs(A["wm_fraction"] - B_["wm_fraction"]).max())
dsig = float(np.abs(A["signals"] - B_["signals"]).max())
res["G2_invariant_label_maxdiff"] = inv
res["G2_fraction_maxdiff"] = frac
res["G2_signal_maxdiff"] = dsig
print(f"G2 rotation: invariant-label max diff {inv:.2e}, fractions {frac:.1e}, signal diff "
      f"{dsig:.2f} (should be >0)", "PASS" if inv < 1e-3 and frac == 0 and dsig > 1 else "FAIL")
# rotated kernel vs dipy btens synthesis for one stick+zeppelin pair
from dipy.core.gradients import gradient_table  # noqa: E402
from dipy.sims.voxel import multi_tensor as dipy_mt  # noqa: E402

R = gl._random_rotation(np.random.default_rng(3))
g_or = qf.oracle_gtab(qs.gtab())
with gl.patched(qs.BTENS, False):
    import dipy.sims._multi_tensor_omp as mto
    gl._ROT[0] = R
    k = mto.multi_tensor
    mev = np.array([[2.2e-3, 0.0, 0.0], [2.2e-3, 0.8e-3, 0.8e-3]])
    ev = np.stack([np.eye(3)[:, [2, 0, 1]]] * 2)  # principal axis z
    s_k = k(mev, ev, np.array([60.0, 40.0]), g_or.bvals, g_or.bvecs)[:qs.N_COL]
gl._ROT[0] = None
ax = R @ np.array([0, 0, 1.0])
th, ph = np.degrees(np.arccos(ax[2])), np.degrees(np.arctan2(ax[1], ax[0]))
s_d, _ = dipy_mt(qs.gtab(), mev, S0=1.0, angles=[(th, ph), (th, ph)], fractions=[60, 40], snr=None)
res["G2_kernel_vs_dipy_maxabs"] = float(np.abs(s_k - s_d).max())
print("G2 rotated kernel vs dipy.sims.voxel.multi_tensor(btens):", res["G2_kernel_vs_dipy_maxabs"],
      "PASS" if res["G2_kernel_vs_dipy_maxabs"] < 1e-10 else "FAIL")

# G3
gl.MODELS["_csf_sub"] = dict(diff=gl.DEFAULT, csf_d=(3.5e-3, 3.5e-3))
gl.MODELS["_csf_gen"] = dict(diff={**gl.DEFAULT, "csf_d": 3.5e-3})
C1, _, _ = gl.generate("_csf_sub", 2000, 778, 2)
C2, _, _ = gl.generate("_csf_gen", 2000, 778, 2)
res["G3_csf_signal_maxabs"] = float(np.abs(C1["signals"] - C2["signals"]).max())
res["G3_csf_label_maxabs"] = float(np.nanmax(np.abs(C1["q_md"] - C2["q_md"])))
print("G3 CSF substitution vs generator:", res["G3_csf_signal_maxabs"], res["G3_csf_label_maxabs"],
      "PASS" if res["G3_csf_signal_maxabs"] < 1e-3 and res["G3_csf_label_maxabs"] < 1e-8 else "FAIL")

# G4
from dipy.reconst.force import FORCEModel  # noqa: E402

with gl.patched(qs.BTENS, False):
    m = FORCEModel(g_or)
    m.generate(num_simulations=2000, num_cpus=2, seed=779, use_cache=False, compute_dti=False,
               diffusivity_config=dict(gl.DEFAULT), verbose=False)
s1 = {k: np.array(v) for k, v in m.simulations.items() if hasattr(v, "__len__")}
s2 = {k: v.copy() for k, v in s1.items()}
gl.substitute_gm(s1, qs.BTENS, 3.0e-3, np.random.default_rng(5), (0.1, 0.6), (1.5e-3, 3.0e-3))
qf.apply_gm_neurites(s2, qs.BTENS, 3.0e-3, np.random.default_rng(5), n_dirs=500)
res["G4_gm_signal_maxabs_S0_100"] = float(np.abs(s1["signals"] - s2["signals"]).max())
print("G4 GM closed form vs 500-dir numerical (S0=100):", res["G4_gm_signal_maxabs_S0_100"],
      "(500-dir quadrature error; closed form exact to G1)",
      "PASS" if res["G4_gm_signal_maxabs_S0_100"] < 0.1 else "FAIL")

# G6 remix: identity re-composition, and pure-CSF re-composition
s_id = {k: np.array(v) for k, v in m.simulations.items() if hasattr(v, "__len__")}
ok = s_id["wm_fraction"] > 0.15
s_id = {k: v[ok] for k, v in s_id.items()}
ref = s_id["signals"].astype(np.float64).copy()
f_old = np.stack([s_id[k] for k in ("wm_fraction", "gm_fraction", "csf_fraction")], 1)
gl.remix_tissue(s_id, qs.N_COL, b, np.random.default_rng(1), None, 3.0e-3, (0.7e-3, 1.2e-3),
                f_new=f_old.astype(np.float64))
keep = f_old[:, 1] >= 0.01
res["G6_remix_identity_maxabs_S0_100"] = float(np.abs(s_id["signals"][keep] - ref[keep]).max())
s_c = {k: np.array(v)[ok] for k, v in m.simulations.items() if hasattr(v, "__len__")}
fc = np.tile([0.0, 0.0, 1.0], (ok.sum(), 1))
gl.remix_tissue(s_c, qs.N_COL, b, np.random.default_rng(1), None, 3.0e-3, (0.7e-3, 1.2e-3),
                f_new=fc)
res["G6_remix_pureCSF_maxabs_S0_100"] = float(np.abs(
    s_c["signals"][:, :qs.N_COL] - 100 * np.exp(-3e-3 * b)[None]).max())
print("G6 remix identity / pure-CSF:", res["G6_remix_identity_maxabs_S0_100"],
      res["G6_remix_pureCSF_maxabs_S0_100"],
      "PASS" if max(res["G6_remix_identity_maxabs_S0_100"],
                    res["G6_remix_pureCSF_maxabs_S0_100"]) < 1e-3 else "FAIL")

# G7 re-implemented mixing step with stock priors == compiled create_mixed_signal
with qf.patched_kernel(qs.BTENS):  # kernel only, stock compiled mixing step
    m7 = FORCEModel(g_or)
    m7.generate(num_simulations=2000, num_cpus=2, seed=781, use_cache=False, compute_dti=False,
                diffusivity_config=dict(gl.DEFAULT), verbose=False)
with gl.patched(qs.BTENS, False):  # kernel + python mixing step, stock priors
    m8 = FORCEModel(g_or)
    m8.generate(num_simulations=2000, num_cpus=2, seed=781, use_cache=False, compute_dti=False,
                diffusivity_config=dict(gl.DEFAULT), verbose=False)
d7 = max(float(np.abs(np.asarray(m7.simulations[k], np.float64)
                      - np.asarray(m8.simulations[k], np.float64)).max())
         for k in ("signals", "wm_fraction", "gm_fraction", "csf_fraction", "nd", "dispersion",
                   "ufa_wm", "ufa_voxel", "num_fibers", "fraction_array"))
res["G7_python_mixing_vs_compiled_maxabs"] = d7
print("G7 python mixing step (stock priors) vs compiled:", d7, "PASS" if d7 < 1e-5 else "FAIL")

# G5
from dipy.reconst.qti import QtiModel  # noqa: E402

gl.MODELS["_full"] = gl.MODELS["full"]
F, _, _ = gl.generate("_full", 2000, 780, 2)
p = QtiModel(qs.gtab(), fit_method="WLS").fit(F["signals"].astype(np.float64)).params
app = qf.qti_metrics(p)
for kk in ("md", "ufa", "fa"):
    r = np.corrcoef(app[kk], F[f"q_{kk}"])[0, 1]
    res[f"G5_rho_exact_vs_qtiapparent_{kk}"] = float(r)
    print(f"G5 {kk}: corr(exact label, QTI on noise-free simulation) = {r:.3f}; median "
          f"exact {np.median(F[f'q_{kk}']):.4g} apparent {np.nanmedian(app[kk]):.4g}")
import json  # noqa: E402

json.dump(res, open(f"{qs.ROOT}/results/validate_gen.json", "w"), indent=1)
print("ALL DONE")
