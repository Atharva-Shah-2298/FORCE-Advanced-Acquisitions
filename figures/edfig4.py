"""Extended Data Fig. 4 | IVIM: FORCE vs DIPY's fitters -> figures/out/edfig4.{svg,pdf,png}

Run from figures/:  python edfig4.py

a  full-slice maps of f, D, D*: DIPY IvimModelVP (top) vs FORCE posterior mean (bottom), Spearman rho
b  simulation, Rician SNR 10/20/50, 3,000 voxels each, truth inside IvimModelVP's bounds: f, D*, D

Data: data/ivim/results/physio_f02 (ivim_physio_f02.py on grg1): slice33.npz (slice 33, MindGrab mask,
20,182 voxels; columns S0, f, D*, D in mm^2/s) and sim.npz. FORCE: f 0-0.2 (IvimModelVP's upper limit),
D* 5e-3-0.1 and D 1e-4-3e-3 mm^2/s (physiological ranges).
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle

import nmstyle as S

S.apply()

IVIM = S.DATA / "ivim" / "results" / "physio_f02"
F, G, GD = S.FORCE, S.REF, S.REF_DARK
W, H = 180.0, 162.0


def panel(w, h):
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))

    def ax_mm(x, y, aw, ah, **kw):  # mm, y from the top edge
        return fig.add_axes([x / w, 1 - (y + ah) / h, aw / w, ah / h], **kw)

    def text(x, y, s, **kw):  # mm, y from the top edge
        kw.setdefault("va", "center")
        return fig.text(x / w, 1 - y / h, s, **kw)

    return fig, ax_mm, text


def letter(x, y, s):
    text(x, y, s, fontsize=8, fontweight="bold", ha="left", va="top")


def avg_rank(x):
    """Ranks with ties averaged (as scipy.stats.rankdata); DIPY f has many ties at its bounds."""
    order = np.argsort(x, kind="mergesort")
    inv = np.empty_like(order)
    inv[order] = np.arange(x.size)
    xs = x[order]
    new = np.r_[True, xs[1:] != xs[:-1]]
    dense = new.cumsum()[inv]
    cnt = np.r_[np.nonzero(new)[0], x.size]
    return 0.5 * (cnt[dense] + cnt[dense - 1] + 1)


def spearman(a, b):
    """Spearman rho on finite pairs (= scipy.stats.spearmanr)."""
    s = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(avg_rank(a[s]), avg_rank(b[s]))[0, 1]


def crop_box(mask, pad=2):
    r, c = np.where(mask)
    return (max(r.min() - pad, 0), min(r.max() + pad + 1, mask.shape[0]),
            max(c.min() - pad, 0), min(c.max() + pad + 1, mask.shape[1]))


# ------------------------------------------------------------------ data
iv = np.load(IVIM / "slice33.npz")
mask = iv["mask"].astype(bool)
REFK, FK = "DIPY-VP", "FORCE-physio"
fits = {k: iv[f"fit|{k}"] for k in (REFK, FK)}  # mask voxels only, columns S0, f, D*, D
nvox = int(mask.sum())
assert len(fits[REFK]) == nvox == 20182
rmask = np.rot90(mask)
r0, r1, c0, c1 = crop_box(rmask, pad=1)


def expand(v):
    out = np.full(mask.shape, np.nan)
    out[mask] = v
    return np.rot90(out)[r0:r1, c0:c1]


fig, ax_mm, text = panel(W, H)
cmap = plt.get_cmap(S.MAP_CMAP).copy()
cmap.set_bad((1, 1, 1, 0))
UNIT = "µm$^2$ ms$^{-1}$"

# ================================================================== a  maps
MAPS = [  # title, column, scale factor, norm, ticks, unit
    ("f", 1, 1.0, colors.Normalize(0, 0.2), [0, 0.1, 0.2], ""),
    ("D", 3, 1e3, colors.Normalize(0, 3), [0, 1.5, 3], UNIT),
    ("D*", 2, 1e3, colors.LogNorm(5, 100), [5, 20, 100], UNIT)]
X0, CW, TW, TH = 12.0, 56.0, 50.0, 38.0
T1, T2 = 9.0, 48.0
letter(0.5, 1.0, "a")
for j, (name, col, sc, norm, ticks, unit) in enumerate(MAPS):
    x = X0 + j * CW
    rho = spearman(fits[REFK][:, col], fits[FK][:, col])
    print(f"a | {name}: rho {rho:.4f} (n = {nvox})")
    for k, y in ((REFK, T1), (FK, T2)):
        a = ax_mm(x, y, TW, TH)
        a.set_axis_off()
        a.imshow(expand(fits[k][:, col] * sc), cmap=cmap, norm=norm, interpolation="nearest")
    text(x + TW / 2, 5.0, name, ha="center", fontsize=7)
    text(x + TW / 2, T2 + TH + 1.8, f"ρ = {rho:.2f}", ha="center", fontsize=6.5, color=F)
    cax = ax_mm(x + TW / 2 - 11, T2 + TH + 4.4, 22, 1.2)
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=S.MAP_CMAP), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_ticks(ticks, labels=[f"{t:g}" for t in ticks])
    cb.minorticks_off()
    cax.tick_params(length=1.5, width=0.4, pad=1, labelsize=6)
    if unit:
        text(x + TW / 2 + 12.5, T2 + TH + 5.0, unit, ha="left", fontsize=6, color=GD)
text(4.0, T1 + TH / 2, "DIPY VarPro", rotation=90, ha="center", fontsize=6.5, color=GD)
text(4.0, T2 + TH / 2, "FORCE", rotation=90, ha="center", fontsize=6.5, color=F)

# ================================================================== b  simulation
CY = 98.0
sim = np.load(IVIM / "sim.npz")
truth = sim["truth"]
MET = [("vp", "DIPY VarPro", G, G, "white"), ("trr", "DIPY NLLS", "white", GD, "black"),
       ("force_physio", "FORCE", F, F, "white")]
SNRS = (10, 20, 50)
letter(0.5, CY, "b")
text(4.5, CY + 1.6, f"Simulation with known truth, Rician noise, {len(truth):,} voxels per SNR", ha="left", fontsize=7)
for m, (_k, lab, fc, ec, _c) in enumerate(MET):
    xk = 12.0 + m * 27.0
    fig.add_artist(Rectangle((xk / W, 1 - (CY + 7.2) / H), 2.4 / W, 1.8 / H, fc=fc, ec=ec, lw=0.5,
                             transform=fig.transFigure))
    text(xk + 3.4, CY + 6.3, lab, ha="left", fontsize=6, color=F if lab == "FORCE" else GD)
PAN = [(1, "f error (estimate − truth)", "diff", 1.0), (3, f"D error ({UNIT})", "diff", 1e3),
       (2, "D* estimate / truth", "ratio", 1.0)]
for j, (col, ylab, kind, sc) in enumerate(PAN):
    a = ax_mm(X0 + 1.5 + j * CW, CY + 11.0, 47.0, 43.0)
    for si, snr in enumerate(SNRS):
        for m, (key, lab, fc, ec, mc) in enumerate(MET):
            est = sim[f"{snr}|{key}"][:, col]
            e = (est - truth[:, col]) * sc if kind == "diff" else est / truth[:, col]
            q = np.nanpercentile(e, [5, 25, 50, 75, 95])
            print(f"b | {ylab} SNR {snr} {lab}: " + " ".join(f"{v:.4g}" for v in q))
            a.bxp([dict(whislo=q[0], q1=q[1], med=q[2], q3=q[3], whishi=q[4], fliers=[])],
                  positions=[si + (m - 1) * 0.26], widths=0.2, showfliers=False, patch_artist=True,
                  boxprops=dict(facecolor=fc, edgecolor=ec, lw=0.5), medianprops=dict(color=mc, lw=0.9),
                  whiskerprops=dict(color=ec, lw=0.5), capprops=dict(color=ec, lw=0.5), capwidths=0.1,
                  manage_ticks=False)
    a.axhline(0 if kind == "diff" else 1, color=S.LIGHT, lw=0.5, zorder=0)
    if kind == "ratio":
        a.set_yscale("log")
        a.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
        a.minorticks_off()
    a.set_xticks(range(3), [str(s) for s in SNRS])
    a.set_xlim(-0.5, 2.5)
    a.set_xlabel("SNR", fontsize=6)
    a.set_ylabel(ylab, fontsize=6)
    a.tick_params(labelsize=6)

S.OUT.mkdir(parents=True, exist_ok=True)
for ext in ("svg", "pdf", "png"):
    fig.savefig(S.OUT / f"edfig4.{ext}")
plt.close(fig)
print("saved", S.OUT / "edfig4.*")
