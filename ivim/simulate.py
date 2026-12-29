"""IVIM, step 1: simulate the library and test voxels with known truth.   python ivim/simulate.py

    S(b) / S0 = f exp(-b D*) + (1 - f) exp(-b D)

f: perfusion fraction, D*: pseudo-diffusivity of blood, D: tissue diffusivity (mm^2/s).
"""
import argparse
from pathlib import Path

import numpy as np
from dipy.data import get_fnames

OUT = Path(__file__).resolve().parent / "output"
# parameter ranges of the paper; f and (log) diffusivities are sampled uniformly
F, D_STAR, D = (0.0, 0.2), (5e-3, 0.1), (1e-4, 3e-3)


def signal(b, f, d_star, d):
    return f[:, None] * np.exp(-np.outer(d_star, b)) + (1 - f)[:, None] * np.exp(-np.outer(d, b))


def simulate_library(b, simulations, seed=0):
    rng = np.random.default_rng(seed)
    f = rng.uniform(*F, simulations)
    d_star = np.exp(rng.uniform(*np.log(D_STAR), simulations))
    d = np.exp(rng.uniform(*np.log(D), simulations))
    return {"signals": signal(b, f, d_star, d), "f": f, "D_star": d_star, "D": d}


def simulate_test_voxels(b, voxels=3000, seed=42):
    """Voxels with known parameters and Rician noise at SNR 10, 20 and 50."""
    rng = np.random.default_rng(seed)
    f = rng.uniform(0.02, 0.2, voxels)
    d_star = np.exp(rng.uniform(np.log(5e-3), np.log(0.1), voxels))
    d = rng.uniform(3e-4, 2.5e-3, voxels)
    clean = 1e4 * signal(b, f, d_star, d)
    test = {"f": f, "D_star": d_star, "D": d}
    for snr in (10, 20, 50):
        n1, n2 = rng.standard_normal(clean.shape), rng.standard_normal(clean.shape)
        test[f"signals_snr{snr}"] = np.sqrt((clean + 1e4 / snr * n1) ** 2 + (1e4 / snr * n2) ** 2)
    return test


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulations", type=int, default=500_000)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    b = np.loadtxt(get_fnames(name="ivim")[1])  # b-values of DIPY's IVIM dataset (s/mm^2)
    np.savez(OUT / "library.npz", **{k: v.astype(np.float32) for k, v in simulate_library(b, args.simulations).items()})
    np.savez(OUT / "test_voxels.npz", **simulate_test_voxels(b))
    print(f"IVIM library: {args.simulations} simulations x {len(b)} b-values -> {OUT / 'library.npz'}")
