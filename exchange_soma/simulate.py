"""Grey-matter models, step 1: simulate the libraries and test voxels with known truth.

    python exchange_soma/simulate.py            all four models (about 10 minutes on 24 threads)
    python exchange_soma/simulate.py nexi       one model
"""
import argparse
import time
from pathlib import Path

import numpy as np

from models import MODELS, PROTOCOLS, sample_parameters, simulate_signals

OUT = Path(__file__).resolve().parent / "output"


def add_noise(clean, snr, protocol, rng):
    """Noise on every direction and b = 0 image, then average over directions and divide by the mean b = 0."""
    s = 1.0 / snr

    def measure(value, n):
        shape = (len(clean), n)
        if protocol["rician"]:
            return np.abs(value + s * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))).mean(1)
        return (value + s * rng.standard_normal(shape)).mean(1)

    b0 = {Delta: measure(1.0, n) for Delta, n in protocol["n_b0"].items()}
    out = np.empty_like(clean)
    for j in range(clean.shape[1]):
        out[:, j] = measure(clean[:, j:j + 1], protocol["directions"][j]) / b0[float(protocol["Delta"][j])]
    return np.clip(out, 0, 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=list(MODELS), help=" ".join(MODELS))
    ap.add_argument("--simulations", type=int, default=500_000)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    for name in args.models:
        protocol, _, voxels = MODELS[name]
        t = time.time()
        x = sample_parameters(name, args.simulations, np.random.default_rng(2298))
        np.savez(OUT / f"{name}_library.npz", x=x, signals=simulate_signals(name, x).astype(np.float32))
        x = sample_parameters(name, voxels, np.random.default_rng(12345))
        clean = simulate_signals(name, x)
        noisy = {f"signals_snr{snr}": add_noise(clean, snr, PROTOCOLS[protocol], np.random.default_rng(1000 + snr))
                 for snr in (50, 20)}
        np.savez(OUT / f"{name}_test_voxels.npz", x=x, **noisy)
        print(f"{name.upper()}: {args.simulations} simulations in {time.time() - t:.0f} s -> {OUT / (name + '_library.npz')}", flush=True)
