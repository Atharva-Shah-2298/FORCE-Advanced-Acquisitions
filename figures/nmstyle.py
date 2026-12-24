"""Nature Methods figure style: white page, Arial, thin black axes, one vermilion accent.

FORCE = vermilion (the only accent); reference fitters = grey; every map = viridis;
reference voxels at a parameter bound = pure red overlay; non-brain = transparent.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

MM = 1 / 25.4
DOUBLE = 180 * MM
SINGLE = 88 * MM
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "figures" / "out"
PANELS = ROOT / "figures" / "panels"

FORCE = "#D55E00"       # FORCE, the only accent colour
REF = "#7F7F7F"         # reference fitters (marks)
REF_DARK = "#4D4D4D"    # reference fitters (text)
LIGHT = "#D9D9D9"       # connectors, reference lines
BOUND = "#E41A1C"       # reference voxels with a parameter at a bound
MAP_CMAP = "viridis"
INVERSE = "#0072B2"     # schematic only
ACCENTS = {"force": FORCE, "inverse": INVERSE, "ref": REF, "green": "#009E73",
           "purple": "#CC79A7", "sky": "#56B4E9", "yellow": "#E69F00"}


def apply():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 6, "axes.titlesize": 7, "axes.titleweight": "normal", "axes.labelsize": 6,
        "xtick.labelsize": 5.5, "ytick.labelsize": 5.5, "legend.fontsize": 6,
        "axes.linewidth": 0.5, "axes.edgecolor": "black", "axes.labelcolor": "black",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "axes.labelpad": 1.5, "axes.titlepad": 3,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.major.size": 2, "ytick.major.size": 2, "xtick.minor.size": 1.2,
        "ytick.minor.size": 1.2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
        "lines.linewidth": 0.8, "mathtext.default": "regular",
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "savefig.dpi": 600, "figure.dpi": 150,
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "image.interpolation": "nearest",
    })


def label(ax, s, x=-0.18, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold",
            va="bottom", ha="left")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)


def save_panel(fig, name):
    """Standalone panel at its exact canvas size (no tight bbox): SVG (text as text), PDF, 600-dpi PNG."""
    PANELS.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(PANELS / f"{name}.{ext}")
    plt.close(fig)


def imshow_map(ax, img, cmap="gray", vmin=None, vmax=None, title=None):
    im = ax.imshow(img.T, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_axis_off()
    if title:
        ax.set_title(title, pad=2)
    return im
