"""IVIM, step 2: match the test voxels and a real brain slice to the library.   python ivim/match.py"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from dipy.data import get_fnames

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from force import match  # noqa: E402

OUT = HERE / "output"

if __name__ == "__main__":
    library = dict(np.load(OUT / "library.npz"))
    test = np.load(OUT / "test_voxels.npz")
    for snr in (10, 20, 50):
        np.savez(OUT / f"force_snr{snr}.npz", **match(library, test[f"signals_snr{snr}"]))

    # slice 33 of DIPY's IVIM dataset; the brain mask of the paper is stored in ivim/data
    data = np.asarray(nib.load(get_fnames(name="ivim")[0]).dataobj[:, :, 33], dtype=np.float32)
    mask = np.load(HERE / "data" / "reference.npz")["slice_mask"]
    est = match(library, data[mask])
    np.savez(OUT / "force_slice.npz", **est)

    fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    for j, (name, top) in enumerate((("f", 0.2), ("D", 3e-3), ("D_star", 0.1))):
        for i, (key, title, vmax) in enumerate(((name, f"FORCE {name}", top), (f"{name}_iqr", f"{name} uncertainty (IQR)", top / 2))):
            img = np.full(mask.shape, np.nan)
            img[mask] = est[key]
            im = axes[i, j].imshow(np.rot90(img), vmin=0, vmax=vmax)
            axes[i, j].set_title(title); axes[i, j].axis("off"); fig.colorbar(im, ax=axes[i, j], shrink=0.8)
    fig.savefig(OUT / "maps.png", dpi=150, bbox_inches="tight")
    print(f"IVIM: {mask.sum()} brain voxels matched -> {OUT / 'maps.png'}")
