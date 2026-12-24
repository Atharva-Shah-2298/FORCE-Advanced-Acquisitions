"""IVIM: perfusion fraction f, tissue diffusivity D and pseudo-diffusivity D*.

1. simulated voxels with known truth    2. one brain slice of DIPY's IVIM dataset (downloaded on first use)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from dipy.data import get_fnames
from dipy.segment.mask import median_otsu
from scipy.stats import spearmanr

from force_library import match

OUT = Path(__file__).parent / "output"
RANGES = {"f": (0, 0.2), "D": (1e-4, 3e-3), "D*": (5e-3, 0.1)}  # paper ranges; diffusivities in mm^2/s


def signal(bvals, f, D, Ds):
    """The forward model."""
    return f[:, None] * np.exp(-np.outer(Ds, bvals)) + (1 - f[:, None]) * np.exp(-np.outer(D, bvals))


def simulate(bvals, n, seed):
    rng = np.random.default_rng(seed)
    f = rng.uniform(*RANGES["f"], n)
    D = np.exp(rng.uniform(*np.log(RANGES["D"]), n))
    Ds = np.exp(rng.uniform(*np.log(RANGES["D*"]), n))
    return signal(bvals, f, D, Ds), {"f": f, "D": D, "D*": Ds}


def main():
    OUT.mkdir(exist_ok=True)
    fdata, fbval, _ = get_fnames(name="ivim")
    bvals = np.loadtxt(fbval)
    library, params = simulate(bvals, 500_000, seed=0)

    # 1. known truth, Rician noise at SNR 50
    clean, truth = simulate(bvals, 2000, seed=1)
    noise = np.random.default_rng(2).normal(0, 1 / 50, (2,) + clean.shape)
    est = match(library, params, np.hypot(clean + noise[0], noise[1]))
    rho = {n: float(spearmanr(est[n], truth[n])[0]) for n in params}
    for n, r in rho.items():
        print(f"IVIM {n:3s} estimate vs truth, SNR 50: rho = {r:.2f}")

    # 2. brain slice
    data = np.asarray(nib.load(fdata).dataobj, dtype=np.float32)[:, :, 33]
    _, mask = median_otsu(data[:, :, None].mean(-1), median_radius=4, numpass=2)
    mask = mask[:, :, 0]
    est = match(library, params, data[mask])
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.4))
    for ax, n in zip(axes, params):
        img = np.full(mask.shape, np.nan)
        img[mask] = est[n]
        im = ax.imshow(np.rot90(img), vmin=RANGES[n][0], vmax=RANGES[n][1] if n != "D*" else 0.05)
        ax.set_title(f"FORCE {n}"); ax.axis("off"); fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(OUT / "ivim.png", dpi=150, bbox_inches="tight")
    print(f"IVIM slice: {mask.sum()} voxels -> {OUT / 'ivim.png'}")
    return rho["f"] > 0.6 and rho["D"] > 0.95 and rho["D*"] > 0.5


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
