"""Extended Data Fig. 6 | FORCE on whole-brain 7T data -> figures/out/edfig6.{svg,pdf,png}

Run from figures/:  python edfig6.py     (printed full page at 100 %: every label >= 5.5 pt)

a  axial z = 53: FA, MD, MK and non-physical voxels for DTI (WLS), DKI (WLS) and FORCE, one block per
   voxel, inferno; non-physical = DTI negative eigenvalue, DKI mean kurtosis outside [0, 3] or a negative
   diffusion-tensor eigenvalue (red on grey FA). Spearman rho of FORCE against the reference over the
   whole brain (MK: DKI-physical voxels only).
b  ODF glyphs, coronal y = 108, 16 x 16 voxels (i 136-151, k 64-79): MSMT-CSD (all shells, SH 8;
   ed7_msmt_cpu12.py) and the FORCE posterior ODF (SH 12), identical FURY renderer and scaling rule,
   with a coronal DEC locator of the window.
c  same slice, further maps from the same FORCE fit: on the grid of a (same tile size, columns and
   colour bars).
d  deterministic tractography on the FORCE posterior ODF, glass brain (m4_glass.py), left lateral view
   (superior view: Fig. 2c).
e  signal-fit NRMSE (16-slice slab) and whole-brain wall time (grg1, 12 workers, BLAS 1 thread;
   ed7_cpu12.py and ed7_msmt_cpu12.py).

Arrays are (i, j) or (i, k) in LAS voxel order; shown .T with origin='lower', so image right =
subject left, image up = anterior (axial) or superior (coronal).
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

import nmstyle as S

S.apply()

D = S.DATA / "new_runs" / "7t_master" / "fig7t"
R = S.DATA / "compute" / "results"
F, G, GD = S.FORCE, S.REF, S.REF_DARK
W, H = 180.0, 207.0
FS = 5.5  # smallest label (pt)
z = np.load(D / "fig7t_data.npz")
st = json.load(open(D / "fig7t_stats.json"))
sf = json.load(open(D / "signal_fit_slab.json"))
fi = json.load(open(D / "force_info.json"))
tr = json.load(open(D / "tracking_info.json"))
T = json.load(open(R / "ed7_cpu12" / "timings.json"))
M = json.load(open(R / "ed7_msmt_cpu12" / "timings.json"))
assert T["meta"]["cores"] == 12 and T["meta"]["voxels"] == fi["voxels"]
assert all(M["meta"][k] == T["meta"][k] for k in ("host", "cores", "voxels", "volumes"))

fig = plt.figure(figsize=(W * S.MM, H * S.MM))


def ax_mm(x, y, aw, ah, **kw):  # mm, y from the top edge
    return fig.add_axes([x / W, 1 - (y + ah) / H, aw / W, ah / H], **kw)


def text(x, y, s, **kw):
    kw.setdefault("va", "center")
    kw.setdefault("fontsize", FS)
    fig.text(x / W, 1 - y / H, s, **kw)


def head(x, y, s, title):
    text(x, y, s, fontsize=8, fontweight="bold", ha="left", va="top")
    text(x + 4.0, y + 1.6, title, ha="left", fontsize=7)


def cmap_of(name):
    c = plt.get_cmap(name).copy()
    c.set_bad((1, 1, 1, 0))
    return c


INF, GRAY = cmap_of("inferno"), cmap_of("gray")
mask = z["ax_mask"]
r, c = np.nonzero(mask.any(1))[0], np.nonzero(mask.any(0))[0]
I0, I1, J0, J1 = r.min() - 1, r.max() + 2, c.min() - 1, c.max() + 2
ASP = (J1 - J0) / (I1 - I0)
UM = 1e3  # mm^2 s^-1 -> µm^2 ms^-1
UNIT = "µm$^2$ ms$^{-1}$"


def cbar(x, y, w, norm, cm, ticks, unit=""):
    cb = ax_mm(x, y, w, 1.3)
    fig.colorbar(ScalarMappable(norm, cm), cax=cb, orientation="horizontal", ticks=ticks)
    cb.tick_params(labelsize=FS, length=1.5, pad=1)
    cb.set_xticklabels([f"{t:g}" for t in ticks])
    for s in cb.spines.values():
        s.set_linewidth(0.4)
    if unit:
        text(x + w / 2, y + 6.0, unit, ha="center", color=GD)


def tile(x, y, tw):
    a = ax_mm(x, y, tw, tw * ASP)
    a.set_axis_off()
    return a


def limits(a):
    a.set_xlim(-0.5, I1 - I0 - 0.5)
    a.set_ylim(-0.5, J1 - J0 - 0.5)


# ================================================================== a  comparison
COLS = [("FA", colors.Normalize(0, 1), [0, 0.5, 1], ""),
        ("MD", colors.Normalize(0.4, 2.0), [0.4, 1.2, 2.0], UNIT),
        ("MK", colors.Normalize(0, 1.5), [0, 0.75, 1.5], ""),
        ("Non-physical", None, None, "")]
ROWS = [("DTI (WLS)", {"FA": ("ax_dti_fa", 1), "MD": ("ax_dti_md", UM)}, "ax_dti_negative",
         st["dti_negative_eigenvalue_pct"]),
        ("DKI (WLS)", {"FA": ("ax_dki_fa", 1), "MD": ("ax_dki_md", UM), "MK": ("ax_dki_mk_raw", 1)},
         "ax_dki_nonphysical", st["dki_nonphysical_pct"]),
        ("FORCE", {"FA": ("ax_force_fa", 1), "MD": ("ax_force_md", UM), "MK": ("ax_force_mk", 1)},
         None, st["force_mk_outside_0_3_pct"])]
RHO = {"FA": st["rho_force_dti_fa"], "MD": st["rho_force_dti_md"], "MK": st["rho_force_dki_mk_physical"]}
X0, PITCH, TW = 13.5, 22.0, 20.6
TH = TW * ASP
head(0.5, 1.0, "a", "Same slice, three inversions")
for j, (t, *_r) in enumerate(COLS):
    text(X0 + j * PITCH + TW / 2, 7.0, t, ha="center", fontsize=6.5)
y = 9.5
for name, keys, bad_key, bad_pct in ROWS:
    is_force = name == "FORCE"
    text(X0 - 1.5, y + TH / 2, name, ha="right", fontsize=6, color=F if is_force else GD)
    for j, (t, norm, ticks, unit) in enumerate(COLS):
        x = X0 + j * PITCH
        if t == "Non-physical":
            a = tile(x, y, TW)
            fa = np.where(mask, z[keys["FA"][0]], np.nan)[I0:I1, J0:J1]
            a.imshow(fa.T, origin="lower", cmap="gray", vmin=-0.6, vmax=1.6, interpolation="nearest")
            if bad_key is not None:
                bad = np.where(z[bad_key] & mask, 1.0, np.nan)[I0:I1, J0:J1]
                a.imshow(bad.T, origin="lower", cmap=colors.ListedColormap([S.BOUND]), vmin=0, vmax=1,
                         interpolation="nearest")
            limits(a)
            text(x + TW / 2, y + TH + 1.8, f"{bad_pct:.1f} % of brain" if bad_pct else "0 %",
                 ha="center", color=S.BOUND if bad_pct > 0 else (F if is_force else GD))
        elif t not in keys:
            text(x + TW / 2, y + TH / 2, "not estimated", ha="center", color=G)
        else:
            a = tile(x, y, TW)
            k, sc = keys[t]
            a.imshow(np.where(mask, z[k] * sc, np.nan)[I0:I1, J0:J1].T, origin="lower", cmap=INF, norm=norm,
                     interpolation="nearest")
            limits(a)
            if is_force:
                text(x + TW / 2, y + TH + 1.8, f"ρ = {RHO[t]:.2f} vs {'DKI' if t == 'MK' else 'DTI'}",
                     ha="center", color=F)
    y += TH + 4.2
for j, (t, norm, ticks, unit) in enumerate(COLS[:3]):
    cbar(X0 + j * PITCH + 2.0, y + 0.3, TW - 4.0, norm, INF, ticks, unit)
text(X0 + 3 * PITCH + TW / 2, y + 1.0, "red: non-physical", ha="center", color=S.BOUND)
text(X0 + 3 * PITCH + TW / 2, y + 3.8, "grey: FA", ha="center", color=GD)
print(f"a | bottom {y + 7.5:.1f} mm")

# ================================================================== b  glyphs
# grid: map columns at X0 + k * PITCH (k = 0-4), then one right column shared by b, d and e
GS = 51.0
GX = W - 1.5 - GS  # left edge of the right column
KX, KW = X0 + 4 * PITCH, TW  # fifth map column: locator and direction key
head(KX, 1.0, "b", "ODFs, coronal window")
GYS = (9.5, 9.5 + GS + 5.5)
for yk, fn, lab, col in ((GYS[0], "glyph16_msmt_fury.png", "MSMT-CSD", GD),
                         (GYS[1], "glyph16_force_fury.png", "FORCE", F)):
    text(GX + GS / 2, yk - 2.4, lab, ha="center", fontsize=6.5, color=col)
    a = ax_mm(GX, yk, GS, GS)
    a.imshow(Image.open(D / fn), interpolation="lanczos")
    a.set_axis_off()
    text(GX + 0.8, yk + GS - 1.8, "R", color="white", ha="left")
    text(GX + GS - 0.8, yk + GS - 1.8, "L", color="white", ha="right")
co, cm_ = z["co_dec"], z["co_mask"]  # locator: coronal FORCE DEC with the window outlined
rr, cc = np.nonzero(cm_)
ci0, ci1, ck0, ck1 = rr.min() - 1, rr.max() + 2, cc.min() - 1, cc.max() + 2
LH = KW * (ck1 - ck0) / (ci1 - ci0)
la = ax_mm(KX, GYS[0], KW, LH)
rgba = np.concatenate([np.clip(co / 0.7, 0, 1), cm_[..., None].astype(float)], -1)[ci0:ci1, ck0:ck1]
la.imshow(rgba.transpose(1, 0, 2), origin="lower", interpolation="nearest")
la.add_patch(Rectangle((136 - ci0 - 0.5, 64 - ck0 - 0.5), 16, 16, fill=False, ec="white", lw=0.8))
la.set_axis_off()
text(KX + KW / 2, GYS[0] + LH + 2.2, "coronal y = 108", ha="center", color=GD)
text(KX + KW / 2, GYS[0] + LH + 5.2, "16 × 16 voxels", ha="center", color=GD)
for k, (c_, s_) in enumerate((("#FF0000", "left–right"), ("#00C000", "ant.–post."), ("#0000FF", "sup.–inf."), ("#8C8C8C", "FORCE FA"))):
    yy = GYS[0] + LH + 11.0 + 3.4 * k
    fig.add_artist(Rectangle(((KX + 2.0) / W, 1 - (yy + 0.9) / H), 3.4 / W, 1.8 / H, fc=c_, ec="none",
                             transform=fig.transFigure))
    text(KX + 6.6, yy, s_, ha="left", color=GD)
print(f"b | bottom {GYS[1] + GS:.1f} mm")

# ================================================================== c  further FORCE maps
CY = 119.5
head(0.5, CY, "c", "Further maps from the same FORCE fit")
MAPS = [("Axial kurtosis", "ak", INF, 0, 1.2, 1), ("Radial kurtosis", "rk", INF, 0, 2.0, 1), ("Kurtosis FA", "kfa", INF, 0, 0.6, 1),
        ("µFA", "ufa_voxel", INF, 0, 1, 1), ("Neurite density", "nd", INF, 0, 1, 1), ("Dispersion", "dispersion", INF, 0, 1, 1),
        ("RD", "rd", INF, 0.4, 2.0, UM), ("WM fraction", "wm_fraction", GRAY, 0, 1, 1),
        ("GM fraction", "gm_fraction", GRAY, 0, 1, 1), ("CSF fraction", "csf_fraction", GRAY, 0, 1, 1)]
RP = TH + 11.0  # row pitch: title, tile, colour bar
for j, (title, key, cm, lo, hi, sc) in enumerate(MAPS):
    x, y = X0 + (j % 5) * PITCH, CY + 8.5 + (j // 5) * RP
    text(x + TW / 2, y - 2.5, title, ha="center", fontsize=6.5)
    a = tile(x, y, TW)
    norm = colors.Normalize(lo, hi)
    a.imshow(np.where(mask, z[f"ax_force_{key}"] * sc, np.nan)[I0:I1, J0:J1].T, origin="lower", cmap=cm,
             norm=norm, interpolation="nearest")
    limits(a)
    cbar(x + 2.0, y + TH + 1.2, TW - 4.0, norm, cm, [lo, (lo + hi) / 2, hi], UNIT if sc != 1 else "")
print(f"c | bottom {y + TH + 6.0:.1f} mm")

# ================================================================== d  tractography (right of c)
head(GX, CY, "d", "Tractography on the FORCE ODF")
im = np.asarray(Image.open(D / "glass_left_lateral_transparent.png"))
ys, xs = np.nonzero(im[..., 3] > 8)
im = im[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
GH = GS * im.shape[0] / im.shape[1]
a = ax_mm(GX, CY + 5.5, GS, GH)
a.imshow(im, interpolation="lanczos")
a.set_axis_off()
text(GX + GS / 2, CY + 5.5 + GH + 1.6, f"left lateral, {tr['counts']['final']:,} streamlines", ha="center", color=GD)
print(f"d | bottom {CY + 5.5 + GH + 2.8:.1f} mm")

# ================================================================== e  numbers
# two dot plots on the right column: same axes box, right end flush with b and d
EY = CY + 8.5 + RP - 4.5  # level with the second map row
AXL, AXW, RH = GX + 14.0, GS - 14.0, 2.7
text(GX, EY, "e", fontsize=8, fontweight="bold", ha="left", va="top")
PANELS = [("Signal error (NRMSE)",
           [("DTI (WLS)", sf["DTI WLS"]["nrmse_median"], sf["DTI WLS"]["nrmse_p90"]),
            ("DKI (WLS)", sf["DKI WLS"]["nrmse_median"], sf["DKI WLS"]["nrmse_p90"]),
            ("MSMT-CSD", M["nrmse"]["nrmse_median"], M["nrmse"]["nrmse_p90"]),
            ("FORCE", sf["FORCE posterior mean"]["nrmse_median"], sf["FORCE posterior mean"]["nrmse_p90"])],
           (0, 0.62), [0, 0.25, 0.5], False),
          ("Whole-brain wall time (s)",
           [("DTI (WLS)", T["dti_wls_maps_s"], None), ("DKI (WLS)", T["dki_wls_maps_s"], None),
            ("MSMT-CSD", M["msmt_s"], None), ("FORCE", T["force_s"], None)],
           (1, 10 ** 4.96), [1, 100, 10000], True)]  # same share of the axis for the last tick (0.81)
for p, (title, rows, lim, ticks, logx) in enumerate(PANELS):
    py = EY + p * 20.0
    text(GX + 4.0, py + 1.6, title, ha="left", fontsize=7)
    a = ax_mm(AXL, py + 4.4, AXW, RH * 4)
    for k, (lab, v, p90) in enumerate(rows):
        yy, col = 3 - k, F if lab == "FORCE" else G
        end = p90 or v
        a.plot([lim[0], v], [yy] * 2, color=S.LIGHT, lw=0.8, zorder=1)
        if p90:
            a.plot([v, p90], [yy] * 2, color=col, lw=0.6, zorder=2)
        a.scatter([v], [yy], s=10, color=col, zorder=3, lw=0, clip_on=False)
        lab_v = f"{v:.3f}" if p90 else (f"{v:.1f}" if v < 100 else f"{v:,.0f}")
        a.text(end * 1.35 if logx else end + 0.02, yy, lab_v, va="center", ha="left", fontsize=FS, color=col)
    if logx:
        a.set_xscale("log")
        a.minorticks_off()
    a.set_xlim(*lim)
    a.set_xticks(ticks, [f"{t:,g}" for t in ticks])
    a.set_yticks(range(3, -1, -1), [rw[0] for rw in rows])
    a.tick_params(axis="x", labelsize=FS, length=1.5, pad=1)
    a.tick_params(axis="y", labelsize=FS, length=0, pad=2)
    for tl, rw in zip(a.get_yticklabels(), rows):
        tl.set_color(F if rw[0] == "FORCE" else GD)
    a.set_ylim(-0.6, 3.6)
    a.spines["left"].set_visible(False)
    print(f"e | {title}: " + ", ".join(f"{rw[0]} {rw[1]:.4g}" for rw in rows))

S.OUT.mkdir(parents=True, exist_ok=True)
for ext in ("svg", "pdf", "png"):
    fig.savefig(S.OUT / f"edfig6.{ext}")
plt.close(fig)
print("saved", S.OUT / "edfig6.*")
