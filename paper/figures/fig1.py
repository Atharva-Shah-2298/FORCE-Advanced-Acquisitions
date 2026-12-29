"""Fig. 1 ("is it right?") on one 180-mm canvas, Nature Methods house style -> out/fig1.{svg,pdf,png}.

Every element sits on one millimetre grid (y measured from the top edge):
  a  pipeline: forward models -> simulated library -> matching (real stock top-50 of one voxel) -> maps
  b  estimates over the brain, reference fit vs FORCE: the reference piles up at its bounds
  c  reference and FORCE maps for two parameters
  d-e one shared row per parameter: agreement with the reference fit, error against ground truth
  f  posterior IQR tracks the actual error (in silico)
Text: 7 pt titles, 6 pt everything else, one grey. Grey = reference, vermilion = FORCE.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch

import model_icons
import nmstyle as S

S.apply()
F, G, GD, LIGHT = S.FORCE, S.REF, S.REF_DARK, S.LIGHT
T_TITLE, T_TEXT, T_TICK = 7.0, 6.0, 5.5
QTI = S.DATA / "new_runs" / "qti_stock"
GMS = S.DATA / "new_runs" / "gm_swissknife"
# ivim_physio_f02.py: DIPY IvimModelVP; FORCE with f up to IvimModelVP's 0.2, D and D* on physiological ranges
IVIM = S.DATA / "ivim" / "results" / "physio_f02"
LIB = S.ROOT / "figures" / "renders" / "library_cloud_z33"
NUMBERS = {}  # every number drawn, printed at the end

# ------------------------------------------------------------------ grid (mm, y from the top)
W = 180.0
TB, SB = 3.2, 6.6                     # title and second-line baselines within a panel
A0 = 0.0                              # panel a
A_CT, A_CB = A0 + 9.0, A0 + 39.0      # pipeline content box
A_MID = (A_CT + A_CB) / 2
A_CAP = A0 + 42.6                     # caption baseline
A_CBY = A0 + 44.4                     # colourbar top
B0 = 50.0                             # panels b (histograms, left) and c (maps, right)
HW, HH = 28.0, 13.0                   # histogram axes width, height
HX = (4.0, 51.0)                      # histogram columns (axes left edges); labels to the right
HY = (B0 + 9.0, B0 + 31.5)            # histogram rows (axes top edges)
CX0 = 103.0                           # panel c left edge
TH = 17.0                             # map tile height
C_T1, C_T2 = B0 + 9.0, B0 + 27.0      # reference and FORCE tile tops
C_CBY = B0 + 46.5                     # colourbar top
D0 = 106.0                            # panels d-f
D_TOP, ROW = D0 + 9.8, 2.89           # first row centre, row pitch
H = D0 + 41.5

fig = plt.figure(figsize=(W * S.MM, H * S.MM))


def ax_mm(x, y, w, h, **kw):
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], **kw)


def text(x, y, s, size=T_TEXT, color="black", ha="left", va="baseline", **kw):
    return fig.text(x / W, 1 - y / H, s, fontsize=size, color=color, ha=ha, va=va, **kw)


def to_fig(x, y):
    return x / W, 1 - y / H


def arrow(x0, x1, y, color=GD):
    fig.patches.append(FancyArrowPatch(to_fig(x0, y), to_fig(x1, y), transform=fig.transFigure,
                                       arrowstyle="-|>,head_length=3.0,head_width=1.7", color=color,
                                       lw=0.7, shrinkA=0, shrinkB=0))


def line(x0, y0, x1, y1, color=G, lw=0.4, **kw):
    fig.add_artist(Line2D([x0 / W, x1 / W], [1 - y0 / H, 1 - y1 / H], color=color, lw=lw,
                          transform=fig.transFigure, **kw))


def hbar(x, y, w, norm, ticks, ticklabels=None, unit=None, unit_below=False):
    cax = ax_mm(x, y, w, 1.0)
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=S.MAP_CMAP), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_ticks(ticks)
    cb.set_ticklabels(ticklabels or [f"{t:g}" for t in ticks])
    cb.minorticks_off()
    cax.tick_params(length=1.5, width=0.4, pad=1.0, labelsize=T_TICK)
    if unit and unit_below:
        text(x + w / 2, y + 6.3, unit, ha="center", color=GD, size=T_TICK)
    elif unit:
        text(x + w + 1.0, y + 0.9, unit, ha="left", color=GD)


def crop_box(mask, pad=1):
    r, c = np.where(mask)
    return (max(r.min() - pad, 0), min(r.max() + pad + 1, mask.shape[0]),
            max(c.min() - pad, 0), min(c.max() + pad + 1, mask.shape[1]))


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    ra = np.argsort(np.argsort(a[ok])).astype(float)
    rb = np.argsort(np.argsort(b[ok])).astype(float)
    return np.corrcoef(ra, rb)[0, 1]


cmap = plt.get_cmap(S.MAP_CMAP).copy()
cmap.set_bad((1, 1, 1, 0))
rot = np.rot90  # voxel order -> radiological display

# ================================================================== a: pipeline
text(0.0, A0 + TB, "a", size=8, fontweight="bold")
STAGES = {  # left edge, title, second line
    "models": (3.5, "Forward model", "Only the simulator changes"),
    "library": (47.0, "Simulated library", "500,000 simulations, run once"),
    "match": (88.0, "Matching", "50 nearest simulations, weighted"),
    "maps": (124.5, "Maps", "Estimate and uncertainty in every voxel"),
}
for x, title, sub in STAGES.values():
    text(x, A0 + TB, title, size=T_TITLE)
    text(x, A0 + SB, sub, color=GD)

# --- forward models: 2 x 2 vector icons at true size (model_icons.py)
GLY = [("btensor", "QTI"), ("exchange", "NEXI · SMEX"), ("soma", "SANDI · SANDIX"), ("perfusion", "IVIM")]
CELL_W, CELL_H = model_icons.CW, 15.0
for k, (name, label) in enumerate(GLY):
    cx0 = 3.5 + (k % 2) * (CELL_W + 1.0)
    cy0 = A_CT + (k // 2) * CELL_H
    model_icons.draw(ax_mm(cx0 - 0.2, cy0, CELL_W + 0.4, model_icons.CH), name)
    text(cx0 + CELL_W / 2, cy0 + 13.4, label, ha="center")
text(3.5 + CELL_W + 0.5, A_CAP, "Any kernel, any species", ha="center", color=GD)
arrow(41.6, 45.6, A_MID)

# --- simulated library: all simulations on the first two principal components of their signals
E = np.load(LIB / "embedding.npz")
Y, UFA = E["Y"], E["q_ufa"]
TOPK = json.load(open(LIB / "topk_neighbours.json"))
T5 = np.load(LIB / "top500.npz")
yq = E["yq"]
LIB_X, LIB_W = 47.0, 37.0
PC1_LIM = (0.80, -0.20)  # PC1 reversed (sign is arbitrary) so the query sits next to the zoom
mm_per_unit = LIB_W / abs(PC1_LIM[1] - PC1_LIM[0])
PC2_HALF = (A_CB - A_CT) / 2 / mm_per_unit
la = ax_mm(LIB_X, A_CT, LIB_W, A_CB - A_CT)
rng = np.random.default_rng(0)
sub = rng.choice(len(Y), 160_000, replace=False)
la.scatter(Y[sub, 0], Y[sub, 1], s=0.12, c=UFA[sub], cmap=S.MAP_CMAP, vmin=0, vmax=1, lw=0,
           rasterized=True)
la.set_xlim(*PC1_LIM)
la.set_ylim(-PC2_HALF, PC2_HALF)
la.set_axis_off()
qx = LIB_X + (PC1_LIM[0] - yq[0]) * mm_per_unit
qy = A_MID - yq[1] * mm_per_unit
# the 500 most similar simulations fit inside this circle on the projection
d500 = np.linalg.norm(Y[T5["simulation"], :2] - yq[:2], axis=1)
rc = float(np.percentile(d500, 90)) * mm_per_unit
la.add_patch(Circle((yq[0], yq[1]), rc / mm_per_unit, fill=False, lw=0.5, ec="black"))  # equal mm scale
text(LIB_X + LIB_W / 2, A_CAP, "Simulations on two principal components", ha="center", color=GD)

# --- matching: the query's 500 most similar simulations; radius = 1 - cosine, angle = direction on the
#     same two components (PC1 reversed as above); the stock top-50 sit inside the k = 50 circle
MX, MR = 102.5, 14.5  # centre x, outer radius (rank 500)
dist = 1.0 - T5["cos"]
rad = dist / dist[-1] * MR
dpc = Y[T5["simulation"], :2] - yq[:2]
ang = np.arctan2(-dpc[:, 1], -dpc[:, 0])  # display y grows downwards; PC1 reversed
px, py = MX + rad * np.cos(ang), A_MID + rad * np.sin(ang)
w50 = np.array([n["weight"] for n in TOPK["neighbours"]])
simulations50 = np.array([n["simulation"] for n in TOPK["neighbours"]])
assert set(T5["simulation"][:50].tolist()) == set(simulations50.tolist())  # ranks 1-50 = stock k = 50 set
wmap = dict(zip(simulations50.tolist(), w50))
w = np.array([wmap[a] for a in T5["simulation"][:50]])
ma = ax_mm(MX - MR, A_MID - MR, 2 * MR, 2 * MR)
ma.set_xlim(MX - MR, MX + MR)
ma.set_ylim(A_MID + MR, A_MID - MR)
ma.set_axis_off()
ma.add_patch(Circle((MX, A_MID), MR, fill=False, lw=0.5, ec="black"))
r50 = rad[49] + 0.5 * (rad[50] - rad[49])
ma.add_patch(Circle((MX, A_MID), r50, fill=False, lw=0.5, ec=GD, ls=(0, (2, 1.2))))
ma.scatter(px[50:], py[50:], s=1.6, c=T5["q_ufa"][50:], cmap=S.MAP_CMAP, vmin=0, vmax=1, lw=0)
for i in np.argsort(w):
    ma.plot([MX, px[i]], [A_MID, py[i]], color=F, lw=0.35, alpha=0.25 + 0.75 * w[i] / w.max(),
            solid_capstyle="round", zorder=2)
ma.scatter(px[:50], py[:50], s=2.5 + 30 * w / w.max(), c=T5["q_ufa"][:50], cmap=S.MAP_CMAP,
           vmin=0, vmax=1, lw=0.3, edgecolors="black", zorder=3)
ma.scatter([MX], [A_MID], s=34, marker="*", color=F, lw=0.4, edgecolors="black", zorder=4)
# "k = 50" where it covers nothing: the spot inside the dashed circle farthest from dots and rays
LW_K, LH_K = 6.4, 2.2  # label box, mm
ray = np.linspace(0, 1, 60)[:, None]
marks = np.concatenate([np.stack([px[:50], py[:50]], 1)] + [
    np.array([MX, A_MID]) + ray * np.array([px[m] - MX, py[m] - A_MID]) for m in range(50)])
best = (-np.inf, None)
for gx_ in np.arange(MX - r50, MX + r50, 0.2):
    for gy_ in np.arange(A_MID - r50, A_MID + r50, 0.2):
        if np.hypot(abs(gx_ - MX) + LW_K / 2, abs(gy_ - A_MID) + LH_K / 2) > r50 - 0.3:
            continue
        gap = np.hypot(np.maximum(np.abs(marks[:, 0] - gx_) - LW_K / 2, 0),
                       np.maximum(np.abs(marks[:, 1] - gy_) - LH_K / 2, 0)).min()
        best = max(best, (gap, (gx_, gy_)), key=lambda b: b[0])
NUMBERS["a|k label clearance mm"] = best[0]
text(best[1][0], best[1][1] + 0.75, "k = 50", ha="center", color=GD)
# magnifier: outer tangents from the circle around the query on the library to the matching view
_d = np.hypot(MX - qx, A_MID - qy)
_th = np.arctan2(A_MID - qy, MX - qx)
for sgn in (-1, 1):
    phi = _th + sgn * np.arccos((MR - rc) / _d)
    n = np.array([np.cos(phi), np.sin(phi)])
    line(qx - rc * n[0], qy - rc * n[1], MX - MR * n[0], A_MID - MR * n[1], color=G)
text(MX, A_CAP, "Radius: 1 − cosine similarity", ha="center", color=GD)
mean_ufa = float(np.sum(w * T5["q_ufa"][:50]) / w.sum())
NUMBERS["a|query weighted-mean uFA"] = mean_ufa
NUMBERS["a|n_eff"] = TOPK["n_eff"]
arrow(118.2, 122.6, A_MID)
hbar(LIB_X + 12.0, A_CBY, 48.0, colors.Normalize(0, 1), [0, 0.5, 1], ["0", "0.5", "1"],
     unit="µFA")

# --- maps: FORCE µFA and its IQR on the same slice, same library; the query voxel is starred
q = np.load(QTI / "maps_slice.npz")
qm = json.load(open(QTI / "metrics.json"))
qmask = rot(q["mask"]) > 0
ufa = rot(q["force_old__ufa"]).astype(float)
ufa_range = float(UFA.max() - UFA.min())  # DIPY unc = weighted IQR / library range
iqr = rot(q["force_old__unc_ufa"]).astype(float) * ufa_range
i, j, _ = TOPK["query_voxel"]["ijk"]
qr, qc = q["mask"].shape[1] - 1 - j, i  # np.rot90: (i, j) -> (n - 1 - j, i)
assert abs(ufa[qr, qc] - mean_ufa) < 1e-4  # the starred pixel is the weighted mean of the 50 simulations
NUMBERS["a|query IQR"] = iqr[qr, qc]
r0, r1, c0, c1 = crop_box(qmask)
mh = A_CB - A_CT
mw = mh * (c1 - c0) / (r1 - r0)
MAP_X = (124.5, 124.5 + mw + 1.2)
for x, img, norm, ticks, cap in ((MAP_X[0], ufa, colors.Normalize(0, 1), [0, 0.5, 1], "FORCE µFA"),
                                 (MAP_X[1], iqr, colors.Normalize(0, 0.3), [0, 0.15, 0.3], "IQR")):
    a = ax_mm(x, A_CT, mw, mh)
    a.imshow(np.where(qmask, img, np.nan)[r0:r1, c0:c1], cmap=cmap, norm=norm, interpolation="nearest")
    a.set_axis_off()
    a.scatter([qc - c0], [qr - r0], s=34, marker="*", color=F, lw=0.4, edgecolors="black", zorder=3)
    a.text(qc - c0 + 2.2, qr - r0 + 0.4, f"{img[qr, qc]:.2f}", fontsize=T_TEXT, color="white",
           va="center", ha="left", fontweight="bold")
    text(x + mw / 2, A_CAP, cap, ha="center", color=GD)
    hbar(x + (mw - 18.0) / 2, A_CBY, 18.0, norm, ticks)
assert MAP_X[1] + mw <= W

# ================================================================== shared data (b-e)
FS = np.load(GMS / "maps_fullslice.npz")
FSM = json.load(open(GMS / "fullslice_metrics.json"))
FSB = {"nexi": FSM["nexi_ds008771_noiseless"]["brain"], "smex": FSM["smex_ds008771_noiseless"]["brain"],
       "sandix": FSM["sandix_ds008771_noiseless"]["brain"], "sandic": FSM["sandic_cdmd_rm"]["brain"]}
_NEXI = {"tex": (1, 150), "Di": (0.1, 3.5), "De": (0.1, 3.5), "f": (0.1, 0.9)}
_SANDI = {"Di": (0.1, 3.5), "De": (0.1, 3.5), "f": (0.05, 0.95), "rs": (1, 30), "fs": (0.05, 0.5)}
BOUNDS = {"nexi": _NEXI, "smex": _NEXI, "sandic": _SANDI, "sandix": {"tex": (1, 150), **_SANDI}}


def at_bound(name, x, lo, hi, tol=0.005):
    """SwissKnife classic_limits; within 0.5 % of the range (of log range for t_ex)."""
    x = np.asarray(x, float)
    if name == "tex":
        x, lo, hi = np.log(x), np.log(lo), np.log(hi)
    t = tol * (hi - lo)
    return (np.abs(x - lo) <= t) | (np.abs(x - hi) <= t)


def f_at_limit(f, limits):
    """IVIM f within 0.001 of one of the method's own limits."""
    return np.min([np.abs(f - v) for v in limits], axis=0) <= 1e-3


def nonphys(x):
    """µFA outside [0, 1]; unconstrained QTI returns NaN where its moments are non-physical."""
    return ~np.isfinite(x) | (x < 0) | (x > 1)


_ivf = np.load(IVIM / "slice33.npz")
ivmask = _ivf["mask"].astype(bool)
ivm = ivmask.ravel()
iv = {}
for key in ("DIPY-VP", "FORCE-physio"):
    full = np.full((ivm.size, 4), np.nan)
    full[ivm] = _ivf[f"fit|{key}"]
    iv[key] = full  # S0, f, D*, D
qti_wls_ufa = rot(q["QTI-WLS__ufa"]).astype(float)
# FORCE QTI maps: DIPY master, 500,000 simulations on the measured b-tensors, broadened diffusivities,
# QTI-apparent labels (qti_master_btens.py); same slice and voxels as maps_slice.npz
MQ = np.load(QTI / "master_btens" / "maps_slice_z33.npz")
MJ = json.load(open(QTI / "master_btens" / "timings.json"))["wide"]
assert np.array_equal(MQ["mask"] > 0, q["mask"] > 0)
force_app_ufa = rot(MQ["force_master__ufa"]).astype(float)
roi_nexi = rot(FS["ds008771_brain"])
v_ref, v_frc = iv["DIPY-VP"][:, 2], iv["FORCE-physio"][:, 2]
ivf_ref, ivf_frc = iv["DIPY-VP"][:, 1], iv["FORCE-physio"][:, 1]
nb, cb = FS["ds008771_brain"].astype(bool), FS["cdmd_brain"].astype(bool)

# ================================================================== b: estimates at a bound
text(0.0, B0 + TB, "b", size=8, fontweight="bold")
text(3.5, B0 + TB, "Reference fits pile up at their bounds", size=T_TITLE)
text(3.5, B0 + SB, "Estimates over the brain slice; dashed, parameter bounds", color=GD)
HIST = [  # title, reference name, reference, FORCE, (lo, hi), log, ticks, unit, (ref %, FORCE %), kind
    dict(title="NEXI t$_{ex}$", ref_name="SwissKnife",
         ref=FS["ds008771_nexi_swissknife_tex"][nb], frc=FS["ds008771_nexi_force_tex"][nb],
         lim=(1, 150), log=True, ticks=[1, 10, 100], unit="ms",
         pct=(100 * at_bound("tex", FS["ds008771_nexi_swissknife_tex"][nb], 1, 150).mean(),
              100 * at_bound("tex", FS["ds008771_nexi_force_tex"][nb], 1, 150).mean())),
    dict(title="SANDI f$_s$", ref_name="SwissKnife",
         ref=FS["cdmd_sandic_swissknife_fs"][cb], frc=FS["cdmd_sandic_force_fs"][cb],
         lim=(0.05, 0.5), log=False, ticks=[0.05, 0.25, 0.5], unit=None,
         pct=(100 * at_bound("fs", FS["cdmd_sandic_swissknife_fs"][cb], 0.05, 0.5).mean(),
              100 * at_bound("fs", FS["cdmd_sandic_force_fs"][cb], 0.05, 0.5).mean())),
    # IvimModelVP: convex step keeps f >= 1 - 0.89 = 0.11, final bound f <= 0.2; FORCE library f in [0, 0.2]
    dict(title="IVIM f", ref_name="VarPro", ref=ivf_ref[ivm], frc=ivf_frc[ivm],
         lim=(0.0, 0.2), log=False, ticks=[0, 0.1, 0.2], unit=None, ref_limits=(0.11, 0.2),
         pct=(100 * f_at_limit(ivf_ref[ivm], (0.11, 0.2)).mean(),
              100 * f_at_limit(ivf_frc[ivm], (0.0, 0.2)).mean())),
    dict(title="QTI µFA", ref_name="QTI", ref=qti_wls_ufa[qmask], frc=force_app_ufa[qmask],
         lim=(0.0, 1.0), log=False, ticks=[0, 0.5, 1], unit=None, nonphysical=True,
         pct=(100 * nonphys(qti_wls_ufa[qmask]).mean(), 100 * nonphys(force_app_ufa[qmask]).mean())),
]


def pct_s(p):
    return "0" if p == 0 else (f"{p:.1f}" if p < 10 else f"{p:.0f}")


for k, hspec in enumerate(HIST):
    x, y = HX[k % 2], HY[k // 2]
    lo, hi = hspec["lim"]
    edges = np.geomspace(lo, hi, 41) if hspec["log"] else np.linspace(lo, hi, 41)
    a = ax_mm(x, y, HW, HH)
    dens = {}
    for name, vals in (("ref", hspec["ref"]), ("frc", hspec["frc"])):
        v = np.asarray(vals, float)
        v = np.clip(v[np.isfinite(v)], lo, hi)
        cnt, _ = np.histogram(v, bins=edges)
        dens[name] = 100 * cnt / len(hspec["ref"])  # % of all brain voxels of the slice
    ymax = 1.6 * max(dens["frc"].max(), np.sort(dens["ref"])[-3])  # clip the edge spikes
    a.stairs(np.minimum(dens["ref"], ymax), edges, fill=True, color=G, alpha=0.45, lw=0, zorder=1)
    a.stairs(np.minimum(dens["frc"], ymax), edges, color=F, lw=0.8, zorder=3)
    for j in np.flatnonzero(dens["ref"] > ymax):  # clipped spike: its height above the bar
        xc = np.sqrt(edges[j] * edges[j + 1]) if hspec["log"] else (edges[j] + edges[j + 1]) / 2
        a.text(xc, ymax * 1.02, f"{dens['ref'][j]:.0f}", fontsize=T_TICK, color=GD, ha="center",
               va="bottom", clip_on=False)
        NUMBERS[f"b|{hspec['title']}|ref spike % (bin {j})"] = dens["ref"][j]
    for e in (lo, hi, *hspec.get("ref_limits", ())):
        a.axvline(e, color=GD, lw=0.4, ls=(0, (2.0, 1.5)), zorder=0)
    if hspec["log"]:
        a.set_xscale("log")
    a.set_xlim(lo / 1.25 if hspec["log"] else lo - 0.04 * (hi - lo),
               hi * 1.25 if hspec["log"] else hi + 0.04 * (hi - lo))
    a.set_ylim(0, ymax)
    a.set_xticks(hspec["ticks"], [f"{t:g}" for t in hspec["ticks"]])
    a.minorticks_off()
    a.set_yticks([])
    a.spines["left"].set_visible(False)
    a.tick_params(axis="x", labelsize=T_TICK, length=1.5, pad=1.0)
    rp, fp = hspec["pct"]
    NUMBERS[f"b|{hspec['title']}|ref %"], NUMBERS[f"b|{hspec['title']}|FORCE %"] = rp, fp
    what = "non-physical" if hspec.get("nonphysical") else "at a bound"
    xl = x + HW + 1.0
    text(xl, y + 2.4, hspec["title"], size=T_TEXT)
    text(xl, y + 6.0, f"{hspec['ref_name']} {pct_s(rp)} %", color=GD)
    text(xl, y + 9.0, f"FORCE {pct_s(fp)} %", color=F)
    text(xl, y + 12.0, what, color=GD, size=T_TICK)
    if hspec["unit"]:
        text(x + HW / 2, y + HH + 5.4, hspec["unit"], ha="center", size=T_TICK, color=GD)

# ================================================================== c: two maps
text(CX0 - 3.5, B0 + TB, "c", size=8, fontweight="bold")
text(CX0, B0 + TB, "Reference and FORCE maps", size=T_TITLE)
MAPS = [
    dict(title="NEXI · t$_{ex}$", ref_name="SwissKnife",
         ref=rot(FS["ds008771_nexi_swissknife_tex"]).astype(float),
         frc=rot(FS["ds008771_nexi_force_tex"]).astype(float), roi=roi_nexi,
         norm=colors.LogNorm(1, 150), ticks=[1, 10, 100], unit="ms",
         rho=FSB["nexi"]["tex"]["rho_force_vs_swissknife"]),
    dict(title="IVIM · f", ref_name="VarPro",
         ref=rot(ivf_ref.reshape(ivmask.shape)), frc=rot(ivf_frc.reshape(ivmask.shape)),
         roi=rot(ivmask), norm=colors.Normalize(0, 0.2), ticks=[0, 0.1, 0.2], unit=None,
         rho=spearman(ivf_ref[ivm], ivf_frc[ivm])),
]
MAP_CW = (W - CX0 - 7.0) / 2  # column width, after the row-label strip
for jcol, c in enumerate(MAPS):
    xc = CX0 + 7.0 + jcol * MAP_CW + MAP_CW / 2
    r0, r1, c0, c1 = crop_box(c["roi"])
    tw = TH * (c1 - c0) / (r1 - r0)
    NUMBERS[f"c|{c['title']}|rho"] = c["rho"]
    text(xc - 0.6, B0 + SB, c["title"], ha="right")
    text(xc + 0.6, B0 + SB, f"ρ = {c['rho']:.2f}", ha="left", color=F)
    for img, y in ((c["ref"], C_T1), (c["frc"], C_T2)):
        a = ax_mm(xc - tw / 2, y, tw, TH)
        a.imshow(np.where(c["roi"], img, np.nan)[r0:r1, c0:c1], cmap=cmap, norm=c["norm"],
                 interpolation="nearest")
        a.set_axis_off()
    hbar(xc - 10.0, C_CBY, 20.0, c["norm"], c["ticks"], unit=c["unit"], unit_below=True)
for y, s, col in ((C_T1, "Reference", GD), (C_T2, "FORCE", F)):
    text(CX0 + 3.0, y + TH / 2, s, ha="center", va="center", rotation=90, color=col)

# ================================================================== d-e: one row per parameter
gm = json.load(open(GMS / "metrics.json"))
ins, qins = gm["insilico"], qm["insilico"]
isim = np.load(IVIM / "sim.npz")  # truth inside IvimModelVP's bounds; columns S0, f, D*, D


def ivim_ratio(col, snr):
    """FORCE / DIPY VarPro: mean absolute error of f and D, median relative error of D* (log-uniform truth)."""
    t = isim["truth"][:, col]
    err = [np.abs(isim[f"{snr}|{m}"][:, col] - t) for m in ("force_physio", "vp")]
    out = [np.median(e / t) if col == 2 else np.mean(e) for e in err]
    return out[0] / out[1]


def ratio(mk, p, s):
    return ins[mk][s][p]["force_mae"] / ins[mk][s][p]["swissknife_mae"]


qplus = "QTI+ (SDPdc, 3k)"
ROWS = [  # label, rho, (ratio SNR 20, ratio SNR 50)
    # rho: master 500k library, whole brain; in-silico error: the published 2M library
    ("QTI µFA", MJ["rho_vs_QTI+"]["ufa"],
     tuple(qins[f"ood|{s}"]["FORCE-new"]["ufa"]["mae"] / qins[f"ood|{s}"][qplus]["ufa"]["mae"]
           for s in ("snr20", "snr50"))),
    ("NEXI t$_{ex}$", FSB["nexi"]["tex"]["rho_force_vs_swissknife"],
     (ratio("nexi", "tex", "snr20"), ratio("nexi", "tex", "snr50"))),
    ("SMEX t$_{ex}$", FSB["smex"]["tex"]["rho_force_vs_swissknife"],
     (ratio("smex", "tex", "snr20"), ratio("smex", "tex", "snr50"))),
    ("SANDIX t$_{ex}$", FSB["sandix"]["tex"]["rho_force_vs_swissknife"],
     (ratio("sandix", "tex", "snr20"), ratio("sandix", "tex", "snr50"))),
    ("SANDI f$_{soma}$", FSB["sandic"]["fsoma"]["rho_force_vs_swissknife"],
     (ratio("sandic", "fsoma", "snr20"), ratio("sandic", "fsoma", "snr50"))),
    ("IVIM f", spearman(ivf_ref[ivm], ivf_frc[ivm]), (ivim_ratio(1, 20), ivim_ratio(1, 50))),
    ("IVIM D", spearman(iv["DIPY-VP"][ivm, 3], iv["FORCE-physio"][ivm, 3]), (ivim_ratio(3, 20), ivim_ratio(3, 50))),
    ("IVIM D*", spearman(v_ref[ivm], v_frc[ivm]), (ivim_ratio(2, 20), ivim_ratio(2, 50))),
]
NR = len(ROWS)
rows_y = D_TOP + ROW * np.arange(NR)
AX_TOP, AX_H = D_TOP - ROW / 2, ROW * NR


def row_axes(x, w):
    a = ax_mm(x, AX_TOP, w, AX_H)
    a.set_ylim(AX_TOP + AX_H, AX_TOP)
    a.spines["left"].set_visible(False)
    a.tick_params(axis="y", left=False, labelleft=False)
    a.tick_params(axis="x", labelsize=T_TICK)
    for yy in rows_y:
        a.axhline(yy, color=LIGHT, lw=0.4, zorder=0)
    return a


for k, (lab, *_r) in enumerate(ROWS):
    text(21.5, rows_y[k] + 0.75, lab, ha="right")

# d: agreement
text(0.0, D0 + TB, "d", size=8, fontweight="bold")
text(3.5, D0 + TB, "Agreement with the reference fit", size=T_TITLE)
text(3.5, D0 + SB, "FORCE vs reference, brain voxels", color=GD)
ac = row_axes(23.5, 26.0)
for (lab, rho, _e), y in zip(ROWS, rows_y):
    NUMBERS[f"d|{lab}|rho"] = rho
    ac.scatter(rho, y, s=11, color=F, lw=0, zorder=3)
    text(51.0, y + 0.75, f"{rho:.2f}", color=F)
ac.set_xlim(0.5, 1.0)
ac.set_xticks([0.5, 0.75, 1.0], ["0.5", "0.75", "1"])
ac.set_xlabel("Spearman ρ", fontsize=T_TEXT)

# e: error against ground truth
EX = 64.0
text(EX - 3.5, D0 + TB, "e", size=8, fontweight="bold")
text(EX, D0 + TB, "Error against ground truth", size=T_TITLE)
ae = row_axes(EX, 26.0)
ae.axvline(1, color=G, lw=0.5, ls=(0, (2.5, 1.5)), zorder=1)
VAL_X = (102.0, 114.5)  # right edges of the SNR 20 and SNR 50 value columns
for (lab, _rho, (r20, r50)), y in zip(ROWS, rows_y):
    NUMBERS[f"e|{lab}|SNR20"], NUMBERS[f"e|{lab}|SNR50"] = r20, r50
    ae.plot([r20, r50], [y, y], color=F, lw=0.8, alpha=0.45, zorder=1, solid_capstyle="butt")
    ae.scatter(r20, y, s=11, facecolor="white", edgecolor=F, lw=0.7, zorder=3)
    ae.scatter(r50, y, s=11, color=F, lw=0, zorder=4)
    for xv, v in zip(VAL_X, (r20, r50)):
        text(xv, y + 0.75, f"{v:.2f}", ha="right", color=F)
for xv, filled, s in ((VAL_X[0], False, "SNR 20"), (VAL_X[1], True, "SNR 50")):
    text(xv, D0 + SB, s, ha="right", color=GD)
    fig.add_artist(Line2D([(xv - 10.4) / W], [1 - (D0 + SB - 0.7) / H], marker="o", ms=3.0, mew=0.7,
                          mec=F, mfc=F if filled else "white", transform=fig.transFigure))
ae.text(0.94, AX_TOP - 0.6, "← better", fontsize=T_TEXT, color=GD, ha="right", va="bottom")
ae.text(1.06, AX_TOP - 0.6, "worse →", fontsize=T_TEXT, color=GD, ha="left", va="bottom")
ae.set_xscale("log")
ae.set_xlim(0.25, 2.5)
ae.set_xticks([0.25, 0.5, 1, 2], ["0.25", "0.5", "1", "2"])
ae.minorticks_off()
ae.set_xlabel("Error ratio, FORCE / reference", fontsize=T_TEXT)

# ================================================================== f: uncertainty calibration
# Per-sample in-silico arrays (graymatter_swissknife protocols, held-out prior draws, SNR 50),
# written by exchange_soma/insilico.py. Same selection as
# gm_swissknife/code/assemble.py: Rician datasets (MGH, CDMD) use the fixed-sigma library (Ffix_).
INS = GMS / "insilico_npz"
PARAMS = {"nexi": ["tex", "Di", "De", "f"], "smex": ["tex", "Di", "De", "f"],
          "sandix": ["tex", "Di", "De", "f", "rs", "fs"], "sandic": ["Di", "De", "f", "rs", "fs"]}


def truth(model, gt_, k):
    P = PARAMS[model]
    if k == "fsoma":
        return gt_[:, P.index("f")] * gt_[:, P.index("fs")]
    return gt_[:, P.index(k)]


def rank(a):
    return np.argsort(np.argsort(a)).astype(float)


def calib(model, k, snr="50"):
    Z = np.load(INS / f"insilico_{model}_snr{snr}.npz")
    P = "Ffix_" if model in ("sandi", "sandic") and snr != "inf" else "F_"
    err = np.abs(Z[P + k] - truth(model, Z["GT"], k))
    iqr = Z[P + k + "_iqr"]
    rho_ = np.corrcoef(rank(iqr), rank(err))[0, 1]
    edges = np.quantile(iqr, np.linspace(0, 1, 11))
    dec = np.clip(np.searchsorted(edges, iqr, side="right") - 1, 0, 9)
    yv = np.array([err[dec == d].mean() for d in range(10)]) / err.mean()
    return yv, rho_, len(err)


UNC = [  # label, model, param, shade
    ("NEXI t$_{ex}$", "nexi", "tex", "#7A3300"),
    ("SMEX t$_{ex}$", "smex", "tex", "#A84600"),
    ("SANDIX t$_{ex}$", "sandix", "tex", F),
    ("SANDIX R$_s$", "sandix", "rs", "#E8925A"),
    ("SANDI f$_{soma}$", "sandic", "fsoma", "#F2B48C"),
]
FX = 126.0
text(FX - 7.5, D0 + TB, "f", size=8, fontweight="bold")
text(FX - 4.0, D0 + TB, "Posterior IQR tracks error", size=T_TITLE)
text(FX - 4.0, D0 + SB, "Simulation, SNR 50", color=GD)
af = ax_mm(FX, AX_TOP, 28.0, AX_H)
af.axhline(1, color=LIGHT, lw=0.5, zorder=0)
xd = np.arange(1, 11)
ends = []
for lab, mk, p, c in UNC:
    yv, rho_, nn = calib(mk, p)
    NUMBERS[f"f|{lab}|rho(IQR,|err|)"] = rho_
    NUMBERS[f"f|{lab}|n"] = nn
    af.plot(xd, yv, color=c, lw=0.8, marker="o", ms=1.6, mew=0, zorder=3)
    ends.append([yv[-1], lab, rho_, c])
ends.sort(key=lambda e: e[0])
pos = [e[0] for e in ends]
for _ in range(50):  # direct labels at the right end, nudged apart
    for j in range(1, len(pos)):
        if pos[j] - pos[j - 1] < 0.36:
            pos[j] = pos[j - 1] + 0.36
for (yv, lab, rho_, c), yp in zip(ends, pos):
    af.text(10.6, yp, f"{lab} {rho_:.2f}", fontsize=T_TICK, color=c, ha="left", va="center")
af.text(10.6, max(pos) + 0.5, "ρ(IQR, error)", fontsize=T_TICK, color=GD, ha="left", va="center")
af.set_xlim(0.5, 10.4)
af.set_xticks([1, 5, 10])
af.set_ylim(0, 3.6)
af.set_yticks([0, 1, 2, 3])
af.tick_params(labelsize=T_TICK)
af.set_xlabel("Posterior IQR decile", fontsize=T_TEXT)
af.set_ylabel("Error / mean error", fontsize=T_TEXT)

S.OUT.mkdir(parents=True, exist_ok=True)
for ext in ("svg", "pdf", "png"):
    fig.savefig(S.OUT / f"fig1.{ext}")
for k, v in NUMBERS.items():
    print(f"{k}: {np.round(v, 4) if np.ndim(v) else round(float(v), 4)}")
