"""Extended Data Fig. 5 | Species maps -> figures/out/edfig5.{svg,pdf,png}

Run from figures/:  python edfig5.py

Mouse, rat, pig, macaque axial slice: DTI MD, FORCE MD, FORCE FA, FORCE NDI, FORCE IQR of NDI;
Spearman rho FORCE vs DTI (MD, FA) over the whole brain (brain_mask_rho.json).

Data: data/new_runs/species/<species>/maps_slice.npz (keys '<plane>__<map>', 2-D arrays in an
anatomical frame, plotted .T with origin='lower'), brain_slice.npz, metrics.json, brain_mask_rho.json,
species_summary.json.
"""
import json
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from scipy import ndimage
from matplotlib.cm import ScalarMappable

import nmstyle as S

S.apply()

SP = S.DATA / "new_runs" / "species"
F, G, GD = S.FORCE, S.REF, S.REF_DARK
SPECIES = ["mouse", "rat", "pig", "macaque"]
W = 180.0


def panel(w, h):
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))

    def ax_mm(x, y, aw, ah, **kw):  # mm, y from the top edge
        return fig.add_axes([x / w, 1 - (y + ah) / h, aw / w, ah / h], **kw)

    def text(x, y, s, **kw):  # mm, y from the top edge
        kw.setdefault("va", "center")
        return fig.text(x / w, 1 - y / h, s, **kw)

    return fig, ax_mm, text


def crop_box(mask, pad=2):
    r, c = np.where(mask)
    return (max(r.min() - pad, 0), min(r.max() + pad + 1, mask.shape[0]),
            max(c.min() - pad, 0), min(c.max() + pad + 1, mask.shape[1]))


def brain_mask(s):
    """Axial slice of the 3-D brain mask: largest connected component of (dataset mask & FORCE FW < 0.5)
    in the whole volume, holes filled, intersected with the dataset mask (computed on neuron, same rule as
    the tractography brain). 3-D connectivity keeps tissue that only joins the brain outside this slice."""
    b = np.load(SP / s / "brain_slice.npz")["axial"].T > 0
    # display only: drop in-slice islands under 1 % of the slice's brain voxels, including ones hanging on
    # a 1-2 voxel bridge (tissue that joins the brain out of plane, e.g. the rat paraflocculus). Islands are
    # found on a 2-iteration opening; the kept core is grown back by 2 voxels and intersected with the mask so
    # edges are not eroded. rho values use the full 3-D mask.
    lab, n = ndimage.label(ndimage.binary_opening(b, iterations=2))
    sz = np.bincount(lab.ravel())
    sz[0] = 0
    core = np.isin(lab, np.flatnonzero(sz >= 0.01 * b.sum()))
    return b & ndimage.binary_dilation(core, iterations=2)


# ------------------------------------------------------------------ data
summ = json.load(open(SP / "species_summary.json"))
maps, met = {}, {}
for s in SPECIES:
    z = np.load(SP / s / "maps_slice.npz")
    maps[s] = {k.split("__", 1)[1]: z[k].T.astype(float) for k in z.files if k.startswith("axial__")}
    met[s] = json.load(open(SP / s / "metrics.json"))["metrics"]
brho = json.load(open(SP / "brain_mask_rho.json"))  # whole-brain rho inside brain_mask(), all voxels, neuron

# columns: title, map key, scale factor, norm, colour-bar group
MD_NORM = colors.Normalize(0.1, 0.7)  # µm^2 ms^-1, shared by DTI and FORCE MD in every row
COLS = [
    ("DTI MD", "dti_md", 1e3, MD_NORM, "md"),
    ("FORCE MD", "force_md", 1e3, MD_NORM, "md"),
    ("FORCE FA", "force_fa", 1.0, colors.Normalize(0, 1), "fa"),
    ("FORCE NDI", "force_nd", 1.0, colors.Normalize(0, 1), "nd"),
    ("FORCE IQR (NDI)", "force_unc_iqr_nd", 1.0, colors.Normalize(0, 0.25), "iqr"),
]

X0, CW, TW, TMAX = 15.0, 33.0, 32.0, 44.0  # left edge, column pitch, tile width, max tile height
RHO_H = 4.6  # strip under each row for the rho labels
# figure height: header + tiles + rho strips + colour bars (tile heights from each species' crop aspect)
_th = []
for s in SPECIES:
    _r0, _r1, _c0, _c1 = crop_box(brain_mask(s), pad=1)
    _th.append(min(TMAX, TW * (_r1 - _r0) / (_c1 - _c0)))
H = 8.5 + sum(_th) + len(SPECIES) * RHO_H + 1.0 + 8.0
fig, ax_mm, text = panel(W, H)
cmap = plt.get_cmap(S.MAP_CMAP).copy()
cmap.set_bad((1, 1, 1, 0))

for j, (title, *_r) in enumerate(COLS):
    text(X0 + j * CW + TW / 2, 5.0, title, ha="center", fontsize=6.5,
         color=GD if title.startswith("DTI") else "black")
y = 8.5
for s in SPECIES:
    mk = brain_mask(s)
    r0, r1, c0, c1 = crop_box(mk, pad=1)
    aspect = (r1 - r0) / (c1 - c0)
    th = min(TMAX, TW * aspect)
    for j, (title, key, sc, norm, _g) in enumerate(COLS):
        a = ax_mm(X0 + j * CW, y, TW, th)
        a.set_axis_off()
        img = np.where(mk, maps[s][key] * sc, np.nan)[r0:r1, c0:c1]
        a.imshow(img, cmap=cmap, norm=norm, origin="lower", interpolation="nearest")
        a.set_aspect("equal", adjustable="datalim")
        v = img[np.isfinite(img)]
        print(f"a | {s} {title}: slice median {np.median(v):.4g}, p1 {np.percentile(v, 1):.4g}, "
              f"p99 {np.percentile(v, 99):.4g} ({'µm2/ms' if sc != 1 else 'a.u.'}; {v.size} voxels)")
    rmd = brho[s]["rho_md"]
    rfa = brho[s]["rho_fa"]
    print(f"a | {s}: rho FORCE vs DTI MD {rmd:.4f}, FA {rfa:.4f} (whole brain, "
          f"{brho[s]['brain_voxels']} of {brho[s]['mask_voxels']} mask voxels); mask fraction with DTI MD >= 1 µm2/ms "
          f"{100 * met[s]['fluid_fraction_mask_dti_md_ge_1e-3']:.1f} %; DTI: {met[s]['dti_comparator']}")
    ty = y + th + 1.6
    text(X0 + 1 * CW + TW / 2, ty, f"ρ$_{{MD}}$ = {rmd:.2f}", ha="center", fontsize=5.5, color=F)
    text(X0 + 2 * CW + TW / 2, ty, f"ρ$_{{FA}}$ = {rfa:.2f}", ha="center", fontsize=5.5, color=F)
    vx = summ[s]["voxel_mm"][0] * 1e3
    res = f"{vx:.0f} µm" if vx < 1000 else f"{vx / 1e3:.0f} mm"
    text(1.0, y + th / 2, f"{s.capitalize()}\n{res}", ha="left", fontsize=6, linespacing=1.2)
    y += th + RHO_H
# colour bars
CBY = y + 1.0
for x0, span, norm, ticks, tl, unit in (
        (X0, 2, MD_NORM, [0.1, 0.4, 0.7], ["0.1", "0.4", "0.7"], "MD (µm$^2$ ms$^{-1}$)"),
        (X0 + 2 * CW, 1, colors.Normalize(0, 1), [0, 0.5, 1], ["0", "0.5", "1"], "FA"),
        (X0 + 3 * CW, 1, colors.Normalize(0, 1), [0, 0.5, 1], ["0", "0.5", "1"], "NDI"),
        (X0 + 4 * CW, 1, colors.Normalize(0, 0.25), [0, 0.1, 0.2], ["0", "0.1", "0.2"],
         "IQR / NDI range")):
    cbw = 20.0 if span == 1 else 34.0
    cx = x0 + ((span - 1) * CW + TW - cbw) / 2
    cax = ax_mm(cx, CBY, cbw, 1.0)
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=S.MAP_CMAP), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_ticks(ticks)
    cb.set_ticklabels(tl)
    cb.minorticks_off()
    cax.tick_params(length=1.5, width=0.4, pad=1, labelsize=5)
    text(cx + cbw / 2, CBY + 6.2, unit, ha="center", fontsize=5, color=GD)
print(f"figure {W:.0f} x {H:.1f} mm; colour-bar labels end at {CBY + 7.5:.1f} mm")

S.OUT.mkdir(parents=True, exist_ok=True)
for ext in ("svg", "pdf", "png"):
    fig.savefig(S.OUT / f"edfig5.{ext}")
plt.close(fig)
print("saved", S.OUT / "edfig5.*")
