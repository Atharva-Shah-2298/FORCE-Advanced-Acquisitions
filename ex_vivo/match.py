"""Ex vivo brains, step 2: match a pig brain slice (OpenNeuro ds005431, CC0) to the library.   python ex_vivo/match.py

To fit another specimen, save its bvals, bvecs, data (x, y, volumes) and mask (x, y) as an npz and pass --data to
simulate.py and match.py.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from force import match  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=HERE / "data" / "pig_slice.npz")
    d = np.load(ap.parse_args().data)
    mask = d["mask"]
    est = match(dict(np.load(HERE / "output" / "library.npz")), d["data"][mask])
    np.savez(HERE / "output" / "force_slice.npz", **est)
    shown = [k for k in est if not k.endswith("_iqr")]
    fig, axes = plt.subplots(1, len(shown), figsize=(3 * len(shown), 3.4))
    for ax, k in zip(axes, shown):
        img = np.full(mask.shape, np.nan)
        img[mask] = est[k]
        im = ax.imshow(np.rot90(img)); ax.set_title(k); ax.axis("off"); fig.colorbar(im, ax=ax, shrink=0.7)
    fig.savefig(HERE / "output" / "maps.png", dpi=150, bbox_inches="tight")
    print(f"Ex vivo: {mask.sum()} voxels matched -> {HERE / 'output' / 'maps.png'}")
