"""Fig. 2 render panels: f2_species (180 x 44 mm) and f2_adni_glass (62 x 50 mm).

Species: cleaned deterministic tractography on the FORCE posterior ODF (data/new_runs/species/<sp>/tracking_v2,
notes/13 §9). ADNI: HCP842 atlas bundles coloured by |Cohen's d| MCI vs CN (figures/renders/adni_glass).
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colormaps, colors
from PIL import Image

import nmstyle as S

S.apply()
plt.rcParams["mathtext.default"] = "regular"
SP = S.DATA / "new_runs" / "species"
R = S.ROOT / "figures" / "renders"


class Canvas:
    def __init__(self, w, h):
        self.W, self.H = w, h
        self.fig = plt.figure(figsize=(w * S.MM, h * S.MM))

    def ax(self, x, y, w, h):
        return self.fig.add_axes([x / self.W, 1 - (y + h) / self.H, w / self.W, h / self.H])

    def text(self, x, y, s, size=6.0, color="black", ha="left", va="baseline", **kw):
        return self.fig.text(x / self.W, 1 - y / self.H, s, fontsize=size, color=color, ha=ha, va=va, **kw)

    def image(self, path, x, y, w, h, max_px=1500, valign="center"):
        """Alpha-cropped PNG fitted inside the box (aspect kept). Returns used rect (mm)."""
        im = Image.open(path).convert("RGBA")
        im = im.crop(im.split()[3].point(lambda a: 255 if a > 8 else 0).getbbox())
        aspect = im.height / im.width
        w2, h2 = (h / aspect, h) if w * aspect > h else (w, w * aspect)
        x2 = x + (w - w2) / 2
        y2 = {"center": y + (h - h2) / 2, "bottom": y + h - h2, "top": y}[valign]
        im.thumbnail((max_px, max_px), Image.LANCZOS)
        a = self.ax(x2, y2, w2, h2)
        a.imshow(np.asarray(im), interpolation="lanczos")
        a.set_axis_off()
        return x2, y2, w2, h2

    def scalebar(self, x, y, length_mm_fig, label, color="black"):
        a = self.ax(x, y, length_mm_fig, 0.5)
        a.axhline(0.5, color=color, lw=1.0, solid_capstyle="butt")
        a.set_xlim(0, 1)
        a.set_axis_off()
        self.text(x + length_mm_fig / 2, y + 3.0, label, 4.8, color, ha="center")

    def save(self, name):
        S.save_panel(self.fig, name)


# ======================================================================== f2_species
# One row: four ex vivo species and the 7T human in vivo, every tractogram from deterministic
# tracking on the FORCE posterior ODF, seen from above.
c = Canvas(180, 44)
SPECIES = [("mouse", "Mouse", "55 µm"), ("rat", "Rat", "150 µm"), ("pig", "Pig", "0.5 mm"),
           ("macaque", "Macaque", "1 mm")]
T7 = S.DATA / "new_runs" / "7t_master" / "fig7t"
c.text(3.5, 3.6, "Same engine across species and field strength", 6.8)
c.text(3.5, 6.8, "Deterministic tracking on the FORCE posterior ODF; four ex vivo brains and one "
       "human brain at 7 T, in vivo", 5.4, S.REF)
CW = 36.0
IMG_Y, IMG_H = 9.0, 26.0


def alpha_bbox(path):
    return Image.open(path).split()[3].point(lambda a: 255 if a > 8 else 0).getbbox()


cols = []
for key, name, res in SPECIES:
    info = json.load(open(SP / key / "tracking_v2" / "tracking_v2_info.json"))
    path = SP / key / "tracking_v2" / "glass" / "glass_superior_transparent.png"
    mmpp = info["renders"]["glass/glass_superior_transparent.png"]["mm_per_px"]
    cols.append(dict(path=path, name=name, sub=f"{res} · ex vivo",
                     n=info["counts"]["after_qb_small_cluster_removal"], mm_per_px=mmpp,
                     bar={"mouse": 2, "rat": 5, "pig": 20, "macaque": 20}[key]))
# 7T render has no stored scale: the brain's largest extent E (tracking_info) spans the longest
# side of the rendered glass surface (the MindGrab mask surface)
t7 = json.load(open(T7 / "tracking_info.json"))
p7 = T7 / "glass_superior_transparent.png"
b7 = alpha_bbox(p7)
cols.append(dict(path=p7, name="Human, 7 T", sub="1 mm · in vivo", n=t7["counts"]["final"],
                 mm_per_px=t7["brain_extent_E_mm"] / max(b7[2] - b7[0], b7[3] - b7[1]), bar=50))
for k, col in enumerate(cols):
    x0 = k * CW
    ux, uy, uw, uh = c.image(col["path"], x0 + 2.0, IMG_Y, CW - 8.0, IMG_H)
    bb = alpha_bbox(col["path"])
    fig_mm_per_px = uw / (bb[2] - bb[0])
    c.scalebar(ux + uw + 0.6, uy + uh - 2.0, col["bar"] / col["mm_per_px"] * fig_mm_per_px,
               f"{col['bar']} mm")
    c.text(x0 + CW / 2, 39.0, col["name"], 6.2, ha="center",
           color=S.FORCE if col["name"].startswith("Human") else "black")
    c.text(x0 + CW / 2, 42.4, f"{col['sub']} · {col['n'] / 1e3:.0f}k streamlines", 4.9, S.REF,
           ha="center")
c.save("f2_species")

# ======================================================================== f2_adni_glass
# Top views of the 40 bundles, coloured by |Cohen's d| (MCI vs CN, mean diffusivity) where the
# bundle difference is significant.
bm = pd.read_csv(S.DATA / "perfiber" / "paper" / "data" / "adni4_ms" / "bundle_models.csv")
sel = bm[(bm.analysis == "group") & (bm.contrast == "MCI_vs_CN")]
nsig = {m: int((sel[sel.metric == m].q < 0.05).sum()) for m in ("dti_md", "force_md")}
c = Canvas(62, 50)
cmap = colors.ListedColormap(colormaps["magma_r"](np.linspace(0.10, 0.92, 256)))
norm = colors.Normalize(0.15, 0.45)
c.text(3.5, 3.6, "ADNI4 · MCI vs CN", 6.8)
c.text(3.5, 6.8, "Bundles coloured by |d|; grey, q ≥ 0.05", 5.4, S.REF)
for r, (metric, lab, col) in enumerate([("dti_md", "DTI MD", S.REF_DARK),
                                         ("force_md", "FORCE MD", S.FORCE)]):
    x0 = 3.0 + r * 29.0
    c.text(x0 + 13.0, 11.6, lab, 6.0, col, ha="center")
    c.image(R / "adni_glass" / f"{metric}_superior.png", x0, 13.0, 26.0, 26.5)
    c.text(x0 + 13.0, 42.2, f"{nsig[metric]}/40 significant", 5.4, col, ha="center")
cb = c.ax(14.0, 45.6, 36.0, 1.2)
bar = c.fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cb, orientation="horizontal")
bar.set_ticks([0.15, 0.3, 0.45], labels=["≤0.15", "0.30", "≥0.45"])
bar.outline.set_visible(False)
cb.tick_params(labelsize=5, length=1.5, pad=1, width=0.4)
c.text(12.5, 46.2, "|d|", 5.4, S.REF_DARK, ha="right", va="center")
c.save("f2_adni_glass")
