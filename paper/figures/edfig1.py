"""Extended Data Fig. 1 | b-tensor encoding (QTI) validation -> figures/out/edfig1.{svg,pdf,png}

Run from figures/:  python edfig1.py

a  QTI+ vs FORCE (DIPY master 500k library, b-tensor fibre table, broadened diffusivities,
   QTI-apparent labels) maps on the Kerkela slice z = 33:
   MD, FA, uFA, C_MD, C_c, MK; shared colour scale per column; Spearman rho over the slice mask
b  held-out-direction NRMSE, subject 1 TEST voxels: QTI-WLS, QTI+, FORCE broad library (v3) and
   FORCE library from subject-1 fits (v4)
c  cross-subject transfer, subject 2 (DIB2019, slice z = 12): held-out LTE/PTE-direction NRMSE
d  unseen encoding: FORCE fitted to LTE only predicts PTE; WM powder-average relative error vs a
   shape-blind baseline, plus the FORCE NRMSE over all PTE volumes

NRMSE = per-voxel ||pred - meas|| / ||meas|| over the predicted volumes, pooled over folds
(qti_stock/code/nrmse_eval.py -> data/new_runs/qti_stock/nrmse/nrmse_{s1,s2_z12}.json).
Maps: data/new_runs/qti_stock/maps_slice.npz; voxel counts and noise: v4_transfer/metrics.json.
Every drawn number is printed.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MaxNLocator
import pandas as pd

import nmstyle as S

S.apply()

QTI = S.DATA / "new_runs" / "qti_stock"
F, G, GD = S.FORCE, S.REF, S.REF_DARK
G_LIGHT = "#BFBFBF"  # QTI-WLS (second reference)
F_LIGHT = "#F2B48C"  # light vermilion (FORCE broad prior), as in fig1.py panel e
NUMBERS = {}  # every number drawn, printed at the end

W, H = 180.0, 141.0
fig = plt.figure(figsize=(W * S.MM, H * S.MM))


def ax_mm(x, y, aw, ah, **kw):  # mm, y from the top edge
    return fig.add_axes([x / W, 1 - (y + ah) / H, aw / W, ah / H], **kw)


def text(x, y, s, **kw):  # mm, y from the top edge
    kw.setdefault("va", "center")
    return fig.text(x / W, 1 - y / H, s, **kw)


def letter(x, y, s):
    text(x, y, s, fontsize=8, fontweight="bold", ha="left", va="top")


def spearman(a, b):
    """Spearman rho = Pearson r of average ranks (ties averaged); scipy is not installed here."""
    return np.corrcoef(pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy())[0, 1]


def crop_box(mask, pad=1):
    r, c = np.where(mask)
    return (max(r.min() - pad, 0), min(r.max() + pad + 1, mask.shape[0]),
            max(c.min() - pad, 0), min(c.max() + pad + 1, mask.shape[1]))


q = np.load(QTI / "maps_slice.npz")
qm = json.load(open(QTI / "metrics.json"))
# FORCE maps: DIPY master, 500,000 simulations on the measured b-tensors, broadened diffusivity ranges,
# QTI-apparent labels (qti_master_btens.py; maps_slice_z33.npz = the same slice and voxels)
MQ = np.load(QTI / "master_btens" / "maps_slice_z33.npz")
MJ = json.load(open(QTI / "master_btens" / "timings.json"))["wide"]
assert np.array_equal(MQ["mask"] > 0, q["mask"] > 0)
tm = json.load(open(QTI / "v4_transfer" / "metrics.json"))
N1 = json.load(open(QTI / "nrmse" / "nrmse_s1.json"))["results"]
N2 = json.load(open(QTI / "nrmse" / "nrmse_s2_z12.json"))["results"]

# ================================================================== a  maps
rot = np.rot90  # voxel order -> radiological display, as fig1.py
mask = rot(q["mask"]) > 0
r0, r1, c0, c1 = crop_box(mask)
MAPS = [  # key, title, scale factor, vmin, vmax, ticks, unit
    ("md", "MD", 1e3, 0, 3.5, [0, 1, 2, 3], "µm$^2$ ms$^{-1}$"),
    ("fa", "FA", 1, 0, 1, [0, 0.5, 1], ""),
    ("ufa", "µFA", 1, 0, 1, [0, 0.5, 1], ""),
    ("c_md", "C$_{MD}$", 1, 0, 0.3, [0, 0.15, 0.3], ""),
    ("c_c", "C$_{c}$", 1, 0, 1, [0, 0.5, 1], ""),
    ("mk", "MK", 1, 0, 1.5, [0, 0.5, 1, 1.5], ""),
]
X0 = 7.0
CW = (W - X0) / len(MAPS)
IW, TH = CW - 2.0, 27.0
T1, T2 = 6.5, 34.5  # tops of the QTI+ and FORCE rows
RHOY, CBY = 63.6, 66.2
cmap = plt.get_cmap(S.MAP_CMAP).copy()
cmap.set_bad((1, 1, 1, 0))
letter(0.5, 0.3, "a")
text(2.6, T1 + TH / 2, "QTI+", rotation=90, ha="center", fontsize=6, color=GD)
text(2.6, T2 + TH / 2, "FORCE", rotation=90, ha="center", fontsize=6, color=F)
for j, (k, title, sc, lo, hi, ticks, unit) in enumerate(MAPS):
    x = X0 + j * CW
    ref = rot(q[f"QTI+__{k}"]).astype(float) * sc
    frc = rot(MQ[f"force_master__{k}"]).astype(float) * sc
    rho = spearman(ref[mask], frc[mask])  # slice mask, all voxels finite
    NUMBERS[f"a|{k}|rho slice mask (n={mask.sum()})"] = rho
    print(f"   cross-check a|{k}: whole-brain rho (master_btens/timings.json) = "
          f"{MJ['rho_vs_QTI+'][k]:.4f}")
    norm = colors.Normalize(lo, hi)
    for img, y in ((ref, T1), (frc, T2)):
        a = ax_mm(x, y, IW, TH)
        a.set_axis_off()
        a.imshow(np.where(mask, img, np.nan)[r0:r1, c0:c1], cmap=cmap, norm=norm,
                 interpolation="nearest")
        a.set_aspect("equal", adjustable="datalim")
    text(x + IW / 2, 3.4, title, ha="center", fontsize=7)
    text(x + IW / 2, RHOY, f"ρ = {rho:.2f}", ha="center", fontsize=5.5, color=F)
    cbw = 14.0
    cx = x + (IW - cbw) / 2 - (2.5 if unit else 0)
    cax = ax_mm(cx, CBY, cbw, 1.4)
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=S.MAP_CMAP), cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.4)
    cb.set_ticks(ticks, labels=[f"{t:g}" for t in ticks])
    cax.tick_params(labelsize=5, length=1.5, pad=1)
    if unit:
        text(cx + cbw + 0.8, CBY + 0.7, unit, ha="left", fontsize=5, color=GD)

# ================================================================== dot-plot small multiples (b, c)
TISS = ["all", "WM", "GM", "CSF"]
TLAB = {"all": "All", "WM": "WM", "GM": "GM", "CSF": "CSF"}
# grid below the maps: b above c on one set of four columns; d to the right, as tall as b and c together
COLS4 = dict(lw=19.0, aw=20.5, gap=4.5)
ROWH = 4.8  # mm per method row
YB, YC, HEAD = 76.0, 108.5, 9.5  # panel tops; panel top to first axis
XD = 124.0


def dots(tag, y0, meth, res, lw, aw, gap, voxels=None, sig=None):
    """One axis per tissue; rows = methods; x = NRMSE (%)."""
    for i, t in enumerate(TISS):
        x = lw + i * (aw + gap)
        ax = ax_mm(x, y0, aw, ROWH * len(meth))
        vals = [res[k]["heldout_nrmse_pct"][t] for k, *_ in meth]
        lo, hi = min(vals), max(vals)
        span = max(hi - lo, 0.05 * hi)
        for r, ((k, lab, col, filled), v) in enumerate(zip(meth, vals)):
            NUMBERS[f"{tag}|{lab}|{t}"] = v
            ax.plot([lo - 0.3 * span, hi + 0.75 * span], [r, r], color=S.LIGHT, lw=0.4, zorder=1)
            ax.scatter(v, r, s=13, color=col if filled else "white", edgecolor=col,
                       lw=0.8 if not filled else 0, zorder=3)
            ax.text(v + 0.1 * span, r, f"{v:.2f}", va="center", ha="left", fontsize=5,
                    color=GD if k.startswith("QTI") else F)
        ax.set_ylim(len(meth) - 0.5, -0.6)
        ax.set_xlim(lo - 0.3 * span, hi + 0.75 * span)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
        ax.xaxis.set_major_formatter(plt.FormatStrFormatter("%g"))
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=2, labelsize=5.5)
        ax.tick_params(axis="x", labelsize=5.5)
        if i == 0:
            ax.set_yticks(range(len(meth)), [c[1] for c in meth])
            for tl, (k, *_rest) in zip(ax.get_yticklabels(), meth):
                tl.set_color(GD if k.startswith("QTI") else F)
        else:
            ax.set_yticks([])
        ax.set_xlabel("NRMSE (%)", fontsize=5.5, labelpad=1.5)
        head = TLAB[t]
        if voxels is not None:
            head += f" ({voxels[t]:,} vox, σ/S$_0$ {sig[t]:.1f} %)"
            NUMBERS[f"{tag}|voxels|{t}"] = voxels[t]
            NUMBERS[f"{tag}|sigma/S0 %|{t}"] = sig[t]
        text(x + aw / 2, y0 - 2.6, head, ha="center", fontsize=5.5, color="black")


# ================================================================== b  held-out directions, subject 1
letter(0.5, YB, "b")
text(5.0, YB + 1.6, "Held-out gradient directions", ha="left", fontsize=7)
BMETH = [  # result key, label, colour, filled
    ("QTI-WLS", "QTI (WLS)", G_LIGHT, True),
    ("QTI+ (SDPdc)", "QTI+", G, True),
    ("v4csf_2000k", "FORCE", F, True),
]
dots("b", YB + HEAD, BMETH, N1, **COLS4)

# ================================================================== d  unseen encoding (LTE-only fit -> PTE)
letter(XD, YB, "d")
text(XD + 4.5, YB + 1.6, "Unseen encoding: LTE-only fit predicts PTE", ha="left", fontsize=7)
DX, DBOT = XD + 10.0, YC + HEAD + 3 * ROWH  # left edge; bottom = bottom axis of c
ax = ax_mm(DX, YB + HEAD, W - 1.5 - DX, DBOT - YB - HEAD)
DMETH = [("v4csf_2000k", "FORCE", F), ("shape-blind baseline", "Shape-blind", G)]
ymax = 0
for i, b in enumerate((1000, 2000)):
    for m, (key, lab, col) in enumerate(DMETH):
        v = N1[key][f"lte2pte_powder_relerr_pct_b{b}"]["WM"]
        ymax = max(ymax, v)
        NUMBERS[f"d|{lab}|WM powder rel. error b{b}"] = v
        xx = i + (m - 0.5) * 0.36
        ax.bar(xx, v, 0.34, color=col, lw=0)
        ax.text(xx, v + 0.25, f"{v:.1f}", ha="center", va="bottom", fontsize=5,
                color=GD if key.startswith("shape") else F)
nr = N1["v4csf_2000k"]["lte2pte_nrmse_pct"]["WM"]
NUMBERS["d|FORCE|WM NRMSE all PTE volumes"] = nr
ax.text(0.02, 0.97, f"FORCE NRMSE, all PTE volumes: {nr:.1f} %",
        transform=ax.transAxes, ha="left", va="top", fontsize=5.3, color=F)
ax.set_xticks([0, 1], ["1,000", "2,000"])
ax.tick_params(axis="x", length=0, pad=2, labelsize=6)
ax.set_xlim(-0.55, 1.55)
ax.set_ylim(0, ymax * 1.18)
ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
ax.set_ylabel("WM powder-average error (%)")
ax.set_xlabel("PTE shell, b (s mm$^{-2}$)")
for m, (_, lab, col) in enumerate(DMETH):
    lx = DX + (0.0, 12.0)[m]
    fig.patches.append(plt.Rectangle((lx / W, 1 - (YB + 6.0) / H), 1.8 / W, 1.8 / H,
                                     transform=fig.transFigure, color=col, lw=0))
    text(lx + 2.4, YB + 5.1, lab, ha="left", fontsize=5.3, color=GD if lab.startswith("Shape") else F)

# ================================================================== c  cross-subject transfer, subject 2
letter(0.5, YC, "c")
s2 = tm["subject2"]
text(5.0, YC + 1.6, "Held-out gradient directions, second scanner and protocol", ha="left", fontsize=7)
CMETH = [  # result key, label, colour, filled
    ("QTI-WLS", "QTI (WLS)", G_LIGHT, True),
    ("QTI+ (SDPdc)", "QTI+", G, True),
    ("v4frozen_2000k", "FORCE", F, True),
]
dots("c", YC + HEAD, CMETH, N2, **COLS4)

for ext in ("svg", "pdf", "png"):
    fig.savefig(S.OUT / f"edfig1.{ext}")
plt.close(fig)

for k, v in NUMBERS.items():
    print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")
