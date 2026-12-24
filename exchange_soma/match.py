"""Grey-matter models, step 2: match the test voxels and a real brain slice.   python exchange_soma/match.py [models]

The slice inputs in exchange_soma/data are the direction averages of one brain slice (see prepare_slice.py).
Magnitude data (SANDI) have a Rician noise floor: the library is given the same floor before matching.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from models import MODELS, PROTOCOLS, parameters, rice_mean, with_b0

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from force import match  # noqa: E402

OUT = HERE / "output"


def match_model(name, signals, sigma=None):
    """signals: voxels x shells, divided by b = 0. sigma: noise level of each voxel, for magnitude data."""
    lib = np.load(OUT / f"{name}_library.npz")
    clean, params = lib["signals"], parameters(name, lib["x"])
    if sigma is None:
        return match({"signals": with_b0(clean), **params}, with_b0(signals))
    # one library per noise level: 32 levels cover the range of sigma
    lo, hi = np.percentile(sigma, [0.5, 99.5])
    edges = np.geomspace(lo, hi, 33) if hi > lo else np.array([lo / 1.01, hi * 1.01])
    edges[0], edges[-1] = min(edges[0], sigma.min() * 0.999), max(edges[-1], sigma.max() * 1.001)
    level = np.clip(np.searchsorted(edges, sigma) - 1, 0, len(edges) - 2)
    out = {}
    for j in np.unique(level):
        voxels = level == j
        floor = rice_mean(clean, np.sqrt(edges[j] * edges[j + 1]))
        for key, value in match({"signals": with_b0(floor), **params}, with_b0(signals[voxels])).items():
            out.setdefault(key, np.full(len(signals), np.nan))[voxels] = value
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=list(MODELS), help=" ".join(MODELS))
    args = ap.parse_args()
    for name in args.models:
        rician = PROTOCOLS[MODELS[name][0]]["rician"]
        test = np.load(OUT / f"{name}_test_voxels.npz")
        for snr in (50, 20):
            y = test[f"signals_snr{snr}"]
            np.savez(OUT / f"{name}_force_snr{snr}.npz", **match_model(name, y, np.full(len(y), 1 / snr) if rician else None))
        data = np.load(HERE / "data" / f"slice_{MODELS[name][0]}.npz")
        est = match_model(name, data["signals"], data["sigma"].astype(float) if rician else None)
        np.savez(OUT / f"{name}_force_slice.npz", **est)

        fig, axes = plt.subplots(1, len(est) // 2, figsize=(3 * len(est) // 2, 3.2))
        for ax, p in zip(axes, [k for k in est if not k.endswith("_iqr")]):
            img = np.full(data["shape"], np.nan)
            img[tuple(data["ij"].T)] = est[p]
            im = ax.imshow(np.rot90(img)); ax.set_title(f"{name.upper()} {p}"); ax.axis("off"); fig.colorbar(im, ax=ax, shrink=0.7)
        fig.savefig(OUT / f"{name}_maps.png", dpi=150, bbox_inches="tight"); plt.close(fig)
        print(f"{name.upper()}: {len(data['signals'])} brain voxels matched -> {OUT / (name + '_maps.png')}", flush=True)
