"""Extended Data Fig. 2: every parameter of the grey-matter models on real data, graymatter_swissknife
(top) vs FORCE (bottom) -> figures/out/edfig2.{svg,pdf,png}

Run from figures/:  python edfig2.py

a  NEXI t_ex, D_i, D_e, f        ds008771 z = 35 (full MindGrab brain mask of the slice)
b  SMEX t_ex, SANDIX t_ex, R_s   same slice
c  SANDI D_i, D_e, f, R_s, f_s, f_soma   CDMD (Delta 19 ms) z = 69

Data: data/new_runs/gm_swissknife/maps_fullslice.npz and fullslice_metrics.json (brain mask). Orientation
(np.rot90), white outside the brain and the toolbox at-bound rule (0.5 % of the range of a bound, log range
for t_ex) are those of fig1.py panel b. rho and bound % are recomputed and checked against
fullslice_metrics.json.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.patches import Rectangle

import nmstyle as S

S.apply()
GMS = S.DATA / "new_runs" / "gm_swissknife"
F, G, GD = S.FORCE, S.REF, S.REF_DARK
FS = np.load(GMS / "maps_fullslice.npz")
FSM = json.load(open(GMS / "fullslice_metrics.json"))
MET = {"nexi": FSM["nexi_ds008771_noiseless"], "smex": FSM["smex_ds008771_noiseless"],
       "sandix": FSM["sandix_ds008771_noiseless"], "sandic": FSM["sandic_cdmd_rm"]}
# toolbox classic_limits = FORCE prior support (metrics.json force_settings.priors)
PRI = json.load(open(GMS / "metrics.json"))["force_settings"]["priors"]
BOUNDS = {m: {p[0]: (p[1], p[2]) for p in v} for m, v in PRI.items()}
NUMBERS = {}
rot = np.rot90  # voxel order -> radiological display, as fig1.py


def panel(w, h):
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))

    def ax_mm(x, y, aw, ah, **kw):  # mm, y from the top edge
        return fig.add_axes([x / w, 1 - (y + ah) / h, aw / w, ah / h], **kw)

    def text(x, y, s, **kw):  # mm, y from the top edge
        kw.setdefault("va", "center")
        return fig.text(x / w, 1 - y / h, s, **kw)

    return fig, ax_mm, text


def save(fig, name):
    S.OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(S.OUT / f"{name}.{ext}")
    plt.close(fig)


def rankdata(a):
    """Average ranks for ties (scipy.stats.rankdata 'average'; scipy is not installed here)."""
    _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    upper = np.cumsum(cnt)
    return ((upper - cnt + 1 + upper) / 2.0)[inv]


def spearman(a, b):
    """scipy.stats.spearmanr as in assemble_fullslice.py, tie-aware."""
    return np.corrcoef(rankdata(np.asarray(a, float)), rankdata(np.asarray(b, float)))[0, 1]


def at_bound(name, x, lo, hi, tol=0.005):
    """panels_fig1.at_bound: within 0.5 % of the range of a bound (log range for t_ex)."""
    x = np.asarray(x, float)
    if name == "tex":
        x, lo, hi = np.log(x), np.log(lo), np.log(hi)
    t = tol * (hi - lo)
    return (np.abs(x - lo) <= t) | (np.abs(x - hi) <= t)


def bound_map(ds, model, k, src):
    """At-bound voxels of parameter k; f_soma (= f x f_s) uses f or f_s, as panels_fig1 f1_maps."""
    keys = ["f", "fs"] if k == "fsoma" else [k]
    out = np.zeros(FS[f"{ds}_brain"].shape, bool)
    for kk in keys:
        out |= at_bound(kk, FS[f"{ds}_{model}_{src}_{kk}"], *BOUNDS[model][kk])
    return out


def check(a, b, what):
    assert np.isclose(a, b, rtol=1e-6, atol=1e-9), (what, a, b)


D_TICKS = dict(norm=colors.Normalize(0.1, 3.5), ticks=[1, 2, 3], unit="µm$^2$ ms$^{-1}$")
TEX = dict(norm=colors.LogNorm(1, 150), ticks=[1, 10, 100], unit="ms")
SPEC = {  # param: title, colour scale (toolbox bounds; f_soma 0-0.4 as Fig. 1)
    "tex": dict(title="t$_{ex}$", **TEX),
    "Di": dict(title="D$_i$", **D_TICKS),
    "De": dict(title="D$_e$", **D_TICKS),
    "f_nexi": dict(title="f", norm=colors.Normalize(0.1, 0.9), ticks=[0.1, 0.5, 0.9], unit=""),
    "f_sandi": dict(title="f", norm=colors.Normalize(0.05, 0.95), ticks=[0.1, 0.5, 0.9], unit=""),
    "rs": dict(title="R$_s$", norm=colors.Normalize(1, 30), ticks=[1, 15, 30], unit="µm"),
    "fs": dict(title="f$_s$", norm=colors.Normalize(0.05, 0.5), ticks=[0.1, 0.3, 0.5], unit=""),
    "fsoma": dict(title="f$_{soma}$", norm=colors.Normalize(0, 0.4), ticks=[0, 0.2, 0.4], unit=""),
}
GROUPS = [  # letter, heading, dataset, [(model, param, spec key)]
    ("a", "NEXI", "ds008771", [("nexi", "tex", "tex"), ("nexi", "Di", "Di"), ("nexi", "De", "De"),
                               ("nexi", "f", "f_nexi")]),
    ("b", "SMEX · SANDIX", "ds008771", [("smex", "tex", "tex"), ("sandix", "tex", "tex"),
                                        ("sandix", "rs", "rs")]),
]
PREFIX = {"smex": "SMEX ", "sandix": "SANDIX "}  # model named in the column title when a group mixes models
GROUPS += [
    ("c", "SANDI", "cdmd", [("sandic", "Di", "Di"), ("sandic", "De", "De"), ("sandic", "f", "f_sandi"),
                            ("sandic", "rs", "rs"), ("sandic", "fs", "fs"), ("sandic", "fsoma", "fsoma")]),
]
DSLAB = {"ds008771": "ds008771", "cdmd": "CDMD"}

cmap = plt.get_cmap(S.MAP_CMAP).copy()
cmap.set_bad((1, 1, 1, 0))
rcmap = colors.ListedColormap([S.BOUND])
rcmap.set_bad((1, 1, 1, 0))


def crop_box(mask, pad=1):
    r, c = np.where(mask)
    return (max(r.min() - pad, 0), min(r.max() + pad + 1, mask.shape[0]),
            max(c.min() - pad, 0), min(c.max() + pad + 1, mask.shape[1]))


def fmt_pct(v):
    return "0" if v == 0 else (f"{v:.2f}" if v < 1 else f"{v:.1f}")


# ================================================================== figure
W, H = 180.0, 154.0
fig, ax_mm, text = panel(W, H)
X0, PITCH, GGAP = 7.0, 24.0, 1.5
TW = PITCH - 1.2  # tile width
TH = 26.0  # tile height
BLOCK_TOP = (0.0, 77.0)


def draw_block(y0, groups):
    x = X0
    for letter, heading, ds, cols in groups:
        brain = rot(FS[f"{ds}_brain"]).astype(bool)
        r0, r1, c0, c1 = crop_box(brain)
        z = int(FS[f"{ds}_z"])
        n_brain = int(brain.sum())
        text(x - 6.0 if x == X0 else x - 1.0, y0 + 1.0, letter, fontsize=8, fontweight="bold",
             ha="left", va="top")
        text(x + (-1.5 if x == X0 else 3.5), y0 + 2.6, heading, fontsize=7, ha="left")
        text(x + (-1.5 if x == X0 else 3.5), y0 + 5.6, f"{DSLAB[ds]} · z = {z} · {n_brain:,} brain voxels",
             fontsize=5.5, ha="left", color=G)
        for model, k, sk in cols:
            sp = SPEC[sk]
            met = MET[model]["brain"]
            check(n_brain, met["n"], f"n {model}")
            ref = FS[f"{ds}_{model}_swissknife_{k}"]
            frc = FS[f"{ds}_{model}_force_{k}"]
            bm = FS[f"{ds}_brain"].astype(bool)
            rho = spearman(ref[bm], frc[bm])
            check(rho, met[k]["rho_force_vs_swissknife"], f"rho {model} {k}")
            pct = {}
            for src in ("swissknife", "force"):
                b = bound_map(ds, model, k, src)
                pct[src] = 100 * b[bm].mean()
                jkey = (f"f_or_fs_bound_{src}" if k == "fsoma" else None)
                check(pct[src] / 100, met[jkey] if jkey else met[k][f"{src}_bound"], f"bound {model} {k} {src}")
            NUMBERS[f"{ds} {model} {k}|rho"] = rho
            NUMBERS[f"{ds} {model} {k}|toolbox % at bound"] = pct["swissknife"]
            NUMBERS[f"{ds} {model} {k}|FORCE % at bound"] = pct["force"]
            # column title + rho
            text(x, y0 + 9.6, PREFIX.get(model, "") + sp["title"], fontsize=6, ha="left")
            text(x + TW, y0 + 9.6, f"ρ = {rho:.2f}", fontsize=5.2, ha="right", color=F)
            for row, (img, src) in enumerate(((ref, "swissknife"), (frc, "force"))):
                ty = y0 + 12.0 + row * (TH + 1.5)
                a = ax_mm(x, ty, TW, TH)
                a.set_axis_off()
                im = np.where(brain, rot(img).astype(float), np.nan)[r0:r1, c0:c1]
                a.imshow(im, cmap=cmap, norm=sp["norm"], interpolation="nearest")
                a.set_aspect("equal", adjustable="datalim")
            cy = y0 + 12.0 + 2 * TH + 1.5 + 1.8
            cw = TW - 2.0
            cax = ax_mm(x + 1.0, cy, cw, 1.3)
            cb = plt.colorbar(plt.cm.ScalarMappable(sp["norm"], cmap), cax=cax, orientation="horizontal")
            cb.set_ticks(sp["ticks"], labels=[f"{t:g}" for t in sp["ticks"]])
            cb.ax.minorticks_off()
            cb.outline.set_linewidth(0.4)
            cb.ax.tick_params(labelsize=5, length=1.5, width=0.4, pad=1)
            if sp["unit"]:
                cb.set_label(sp["unit"], fontsize=5, color=GD, labelpad=1)
            x += PITCH
        x += GGAP
    for row, (lab, col) in enumerate((("Toolbox", GD), ("FORCE", F))):
        text(2.6, y0 + 12.0 + row * (TH + 1.5) + TH / 2, lab, rotation=90, ha="center", fontsize=6, color=col)
    return x


draw_block(BLOCK_TOP[0], GROUPS[:2])
xe = draw_block(BLOCK_TOP[1], GROUPS[2:])
save(fig, "edfig2")

for k, v in NUMBERS.items():
    print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")
print(f"TEXT|ds008771 SANDIX R_s at a bound: toolbox {NUMBERS['ds008771 sandix rs|toolbox % at bound']:.2f} %, "
      f"FORCE {NUMBERS['ds008771 sandix rs|FORCE % at bound']:.2f} % of {int(FS['ds008771_brain'].sum())} voxels")
