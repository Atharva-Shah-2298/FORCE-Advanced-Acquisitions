"""QTI, step 2: match a brain slice to the library.   python qti/match.py"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dataset import METRICS, load_slice

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from force import match  # noqa: E402

OUT = HERE / "output"
SCALE = {"md": 3.5e-3, "fa": 1, "ufa": 1, "c_md": 0.3, "c_c": 1, "mk": 1.5}

if __name__ == "__main__":
    data, mask = load_slice()
    est = match(dict(np.load(OUT / "library.npz")), data[mask])
    np.savez(OUT / "force_slice.npz", **est)
    ref = np.load(HERE / "data" / "reference.npz")
    fig, axes = plt.subplots(3, 6, figsize=(15, 8))
    for j, m in enumerate(METRICS):
        for i, (lab, v, top) in enumerate((("QTI+", ref[m], SCALE[m]), ("FORCE", est[m], SCALE[m]),
                                           ("IQR", est[f"{m}_iqr"], SCALE[m] / 3))):
            img = np.full(mask.shape, np.nan)
            img[mask] = v
            axes[i, j].imshow(np.rot90(img), vmin=0, vmax=top); axes[i, j].set_title(f"{lab} {m}"); axes[i, j].axis("off")
    fig.savefig(OUT / "maps.png", dpi=130, bbox_inches="tight")
    print(f"QTI: {mask.sum()} brain voxels matched -> {OUT / 'maps.png'}")
