"""Extended Data Fig. 3: grey-matter exchange and soma models against known truth (FORCE vs
graymatter_swissknife) -> figures/out/edfig3.{svg,pdf,png}

Run from figures/:  python edfig3.py

a-d  truth vs estimate at SNR 50 (toolbox top, FORCE bottom): NEXI t_ex, SMEX t_ex, SANDIX R_s,
     SANDI f_soma (CDMD protocol)
e    MAE ratio FORCE / toolbox for every model x parameter x SNR, and % of estimates at a bound

Data: data/new_runs/gm_swissknife/insilico_npz/insilico_<model>_snr<inf|50|20>.npz (held-out prior draws;
copied from grg1, the files code/assemble.py reads) and metrics.json['insilico']. Every metric is
recomputed from the arrays with the assemble.py definitions and checked against metrics.json.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.patches import Rectangle

import nmstyle as S

S.apply()
GMS = S.DATA / "new_runs" / "gm_swissknife"
INS = GMS / "insilico_npz"
F, G, GD = S.FORCE, S.REF, S.REF_DARK
GM = json.load(open(GMS / "metrics.json"))
MI = GM["insilico"]
PRI = GM["force_settings"]["priors"]
PARAMS = {m: [p[0] for p in v] for m, v in PRI.items()}
BOUNDS = {m: {p[0]: (p[1], p[2]) for p in v} for m, v in PRI.items()}
DERIVED = {"sandi": ["fsoma"], "sandix": ["fsoma"], "sandic": ["fsoma"]}
RICIAN = {"sandi", "sandic"}  # MGH and CDMD magnitude protocols (assemble.py: Ffix_ unless SNR inf)
NUMBERS = {}


def panel(w, h):
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))

    def ax_mm(x, y, aw, ah, **kw):  # mm, y from the top edge
        return fig.add_axes([x / w, 1 - (y + ah) / h, aw / w, ah / h], **kw)

    def text(x, y, s, **kw):  # mm, y from the top edge
        kw.setdefault("va", "center")
        return fig.text(x / w, 1 - y / h, s, **kw)

    def rect(x, y, rw, rh, **kw):  # mm rectangle in figure coordinates
        fig.add_artist(Rectangle((x / w, 1 - (y + rh) / h), rw / w, rh / h,
                                 transform=fig.transFigure, **kw))

    return fig, ax_mm, text, rect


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
    """scipy.stats.spearmanr (as assemble.py / metrics.json), tie-aware."""
    return np.corrcoef(rankdata(np.asarray(a, float)), rankdata(np.asarray(b, float)))[0, 1]


def at_bound(name, x, lo, hi, tol=0.005):
    """common.at_bound: within 0.5 % of the range of a bound (log range for t_ex)."""
    x = np.asarray(x, float)
    if name == "tex":
        x, lo, hi = np.log(x), np.log(lo), np.log(hi)
    t = tol * (hi - lo)
    return (np.abs(x - lo) <= t) | (np.abs(x - hi) <= t)


def derived(model, X):
    d = {k: X[:, i] for i, k in enumerate(PARAMS[model])}
    if model in DERIVED:
        d["fsoma"] = d["f"] * d["fs"]
    return d


def load(model, snr):
    """Truth, toolbox and FORCE dicts; FORCE variant as assemble.py / panels_fig2 f2_uncert."""
    Z = np.load(INS / f"insilico_{model}_snr{snr}.npz")
    P = "Ffix_" if model in RICIAN and snr != "inf" else "F_"
    keys = PARAMS[model] + DERIVED.get(model, [])
    gt, sk = derived(model, Z["GT"]), derived(model, Z["SK"])
    fo = {k: Z[P + k].astype(float) for k in keys}
    iqr = {k: Z[P + k + "_iqr"].astype(float) for k in keys}
    return gt, sk, fo, iqr, len(Z["GT"])


def check(a, b, what):
    assert np.isclose(a, b, rtol=1e-6, atol=1e-9), (what, a, b)


# ------------------------------------------------------------------ recompute all cells
MODELS = [("nexi", "NEXI"), ("smex", "SMEX"), ("sandix", "SANDIX"), ("sandi", "SANDI · MGH"),
          ("sandic", "SANDI · CDMD")]
SNRS = [("inf", "∞"), ("50", "50"), ("20", "20")]
CELL = {}  # (model, snr) -> dict
for mk, _ in MODELS:
    for s, _ in SNRS:
        gt, sk, fo, iqr, n = load(mk, s)
        js = MI[mk][f"snr{s}"]
        check(n, js["n"], f"n {mk} {s}")
        c = {"n": n}
        for k in PARAMS[mk] + DERIVED.get(mk, []):
            mf, ms = np.abs(fo[k] - gt[k]).mean(), np.abs(sk[k] - gt[k]).mean()
            check(mf, js[k]["force_mae"], f"force_mae {mk} {s} {k}")
            check(ms, js[k]["swissknife_mae"], f"sk_mae {mk} {s} {k}")
            c[k] = {"ratio": mf / ms, "mae_f": mf, "mae_s": ms}
            if k in BOUNDS[mk]:
                bs = at_bound(k, sk[k], *BOUNDS[mk][k]).mean()
                bf = at_bound(k, fo[k], *BOUNDS[mk][k]).mean()
                check(bs, js[k]["swissknife_bound"]["any"], f"sk_bound {mk} {s} {k}")
                check(bf, js[k]["force_bound"]["any"], f"force_bound {mk} {s} {k}")
                c[k].update(bs=100 * bs, bf=100 * bf)
        anys = np.zeros(n, bool)
        anyf = np.zeros(n, bool)
        for k in PARAMS[mk]:
            anys |= at_bound(k, sk[k], *BOUNDS[mk][k])
            anyf |= at_bound(k, fo[k], *BOUNDS[mk][k])
        check(anys.mean(), js["any_bound_swissknife"], f"any sk {mk} {s}")
        check(anyf.mean(), js["any_bound_force"], f"any force {mk} {s}")
        c["any"] = {"bs": 100 * anys.mean(), "bf": 100 * anyf.mean()}
        CELL[(mk, s)] = c
        NUMBERS[f"n|{mk}|snr{s}"] = n

# ================================================================== figure
W, H = 180.0, 166.0
fig, ax_mm, text, rect = panel(W, H)


def letter(x, y, s):
    text(x, y, s, fontsize=8, fontweight="bold", ha="left", va="top")


# ------------------------------------------------------------------ a-d scatter, SNR 50
SC = [  # model, param, title, unit, scale, lim, ticks
    ("nexi", "tex", "NEXI · t$_{ex}$", "ms", "log", (1, 150), [1, 10, 100]),
    ("smex", "tex", "SMEX · t$_{ex}$", "ms", "log", (1, 150), [1, 10, 100]),
    ("sandix", "rs", "SANDIX · R$_s$", "µm", "lin", (1, 30), [1, 10, 20, 30]),
    ("sandic", "fsoma", "SANDI · f$_{soma}$ (CDMD)", "", "lin", (0, 0.5), [0, 0.25, 0.5]),
]
AX, AW, PITCH = 10.0, 32.0, 45.0
R1, R2 = 13.0, 55.5  # axes tops, toolbox and FORCE rows
for j, (mk, k, title, unit, scale, lim, ticks) in enumerate(SC):
    x0 = AX + j * PITCH
    gt, sk, fo, iqr, n = load(mk, "50")
    js = MI[mk]["snr50"][k]
    letter(x0 - 9.0, 1.0, "abcd"[j])
    text(x0 - 4.5, 2.6, title, fontsize=7, ha="left")
    text(x0 - 4.5, 5.9, f"SNR 50 · n = {n:,}", fontsize=5.5, ha="left", color=G)
    for est, y0, col, who, key in ((sk[k], R1, G, "Toolbox", "swissknife"), (fo[k], R2, F, "FORCE", "force")):
        rho = spearman(est, gt[k])
        mae = np.abs(est - gt[k]).mean()
        check(rho, js[f"{key}_rho"], f"rho {mk} {k} {key}")
        check(mae, js[f"{key}_mae"], f"mae {mk} {k} {key}")
        NUMBERS[f"scatter|{mk} {k}|{who}|rho"] = rho
        NUMBERS[f"scatter|{mk} {k}|{who}|MAE"] = mae
        ax = ax_mm(x0, y0, AW, AW)
        # 3 % padding so toolbox estimates piled on a bound stay visible at the axis edge
        if scale == "log":
            pad = (lim[1] / lim[0]) ** 0.03
            plim = (lim[0] / pad, lim[1] * pad)
        else:
            pad = 0.03 * (lim[1] - lim[0])
            plim = (lim[0] - pad, lim[1] + pad)
        ax.plot(plim, plim, color=GD, lw=0.5, ls=(0, (2.5, 1.5)), zorder=3)
        ax.scatter(gt[k], est, s=1.2, color=col, lw=0, alpha=0.45, zorder=2, rasterized=True)
        if scale == "log":
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.minorticks_off()
            tl = [str(t) for t in ticks]
        else:
            tl = [f"{t:g}" for t in ticks]
        ax.set_xlim(*plim)
        ax.set_ylim(*plim)
        ax.set_xticks(ticks, tl)
        ax.set_yticks(ticks, tl)
        ax.set_aspect("equal")
        u = f" ({unit})" if unit else ""
        ax.set_ylabel(f"{who}{u}", color=col if who == "FORCE" else GD)
        if who == "FORCE":
            ax.set_xlabel(f"Truth{u}")
        mfmt = f"{mae:.3f}" if mae < 1 else (f"{mae:.2f}" if mae < 10 else f"{mae:.1f}")
        text(x0, y0 - 1.6, f"ρ = {rho:.2f} · MAE = {mfmt}{' ' + unit if unit else ''}",
             fontsize=5.5, ha="left", color=col if who == "FORCE" else GD)

# ------------------------------------------------------------------ e heat map
EY = 99.0
letter(1.0, EY - 1.6, "e")
text(5.5, EY, "All parameters and SNRs", fontsize=7, ha="left")
text(5.5, EY + 3.3, "in silico, held-out simulated voxels; columns: model parameters and any parameter at a bound",
     fontsize=5.5, ha="left", color=G)
PL = {"tex": "t$_{ex}$", "Di": "D$_i$", "De": "D$_e$", "f": "f", "rs": "R$_s$", "fs": "f$_s$",
      "fsoma": "f$_{soma}$", "any": "any"}
cols = []  # (model, param, x)
LX, CWD, GAP = 23.0, 4.65, 1.7
x = LX
groups = []
for mk, lab in MODELS:
    gx0 = x
    for k in PARAMS[mk] + DERIVED.get(mk, []) + ["any"]:
        cols.append((mk, k, x))
        x += CWD
    groups.append((lab, gx0, x))
    x += GAP
XEND = x - GAP
NUMBERS["e|right edge mm"] = XEND
GY, PY = EY + 7.5, EY + 11.0  # model group labels, parameter labels
for lab, gx0, gx1 in groups:
    text((gx0 + gx1) / 2, GY, lab, fontsize=6, ha="center")
    fig.add_artist(plt.Line2D([(gx0 + 0.3) / W, (gx1 - 0.3) / W], [1 - (GY + 1.6) / H] * 2,
                              transform=fig.transFigure, color="black", lw=0.5))
for mk, k, cx in cols:
    text(cx + CWD / 2, PY, PL[k], fontsize=5.5, ha="center", color=GD if k == "any" else "black")

RH = 3.9  # row height
BLOCKS = [  # key, title line 1, line 2, cmap, norm
    ("ratio", "MAE ratio", "FORCE / toolbox"),
    ("bs", "Toolbox", "% at a bound"),
    ("bf", "FORCE", "% at a bound"),
]
rcmap = colors.LinearSegmentedColormap.from_list("fr", [F, "white", G])
rnorm = colors.LogNorm(0.25, 4)
bcmap = colors.LinearSegmentedColormap.from_list("bd", ["white", S.BOUND])
bnorm = colors.PowerNorm(0.5, 0, 100)
y = PY + 2.6
BY = []
for bkey, t1, t2 in BLOCKS:
    BY.append(y)
    text(1.0, y + 1.5 * RH - 1.5, t1, fontsize=6, ha="left",
         color=F if t1 == "FORCE" else (GD if t1 == "Toolbox" else "black"))
    text(1.0, y + 1.5 * RH + 1.5, t2, fontsize=5.5, ha="left", color=GD)
    for i, (s, slab) in enumerate(SNRS):
        ry = y + i * RH
        text(LX - 1.0, ry + RH / 2, slab, fontsize=5.5, ha="right", color=GD)
        for mk, k, cx in cols:
            c = CELL[(mk, s)][k]
            if bkey == "ratio":
                if k == "any":
                    continue
                v = c["ratio"]
                fc = rcmap(rnorm(v))
                lab = f"{v:.2f}"
                dark = abs(np.log(v)) > np.log(2.6)
            else:
                if bkey not in c:  # derived f_soma: no toolbox bound of its own
                    rect(cx + 0.15, ry + 0.15, CWD - 0.3, RH - 0.3, facecolor="#F4F4F4", lw=0)
                    text(cx + CWD / 2, ry + RH / 2, "–", fontsize=5, ha="center", color=G)
                    continue
                v = c[bkey]
                fc = bcmap(bnorm(v))
                lab = "0" if v == 0 else (f"{v:.1f}" if v < 10 else f"{v:.0f}")
                dark = v > 45
            NUMBERS[f"e|{bkey}|{mk} {k}|snr{s}"] = v
            rect(cx + 0.15, ry + 0.15, CWD - 0.3, RH - 0.3, facecolor=fc, lw=0)
            text(cx + CWD / 2, ry + RH / 2, lab, fontsize=5, ha="center",
                 color="white" if dark else "black")
    text(LX - 1.0, y - 1.2, "SNR", fontsize=5, ha="right", color=G)
    y += 3 * RH + 3.4

# colour keys
KY = y - 1.0
cax = ax_mm(LX, KY, 32.0, 1.6)
cb = plt.colorbar(plt.cm.ScalarMappable(rnorm, rcmap), cax=cax, orientation="horizontal")
cb.set_ticks([0.25, 0.5, 1, 2, 4], labels=["0.25", "0.5", "1", "2", "4"])
cb.ax.minorticks_off()
cb.outline.set_linewidth(0.4)
cb.ax.tick_params(labelsize=5, length=1.5, width=0.4, pad=1)
text(LX + 34.0, KY + 0.8, "MAE ratio: < 1 FORCE closer to truth", fontsize=5, ha="left", color=GD)
cax = ax_mm(LX + 85.0, KY, 32.0, 1.6)
cb = plt.colorbar(plt.cm.ScalarMappable(bnorm, bcmap), cax=cax, orientation="horizontal")
cb.set_ticks([0, 10, 25, 50, 100], labels=["0", "10", "25", "50", "100"])
cb.ax.minorticks_off()
cb.outline.set_linewidth(0.4)
cb.ax.tick_params(labelsize=5, length=1.5, width=0.4, pad=1)
text(LX + 119.0, KY + 0.8, "% of estimates at a bound", fontsize=5, ha="left", color=GD)
NUMBERS["e|key bottom mm"] = KY + 6.0
save(fig, "edfig3")

# ------------------------------------------------------------------ printed numbers
for k, v in NUMBERS.items():
    print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")
# main-text numbers: SANDIX R_s at SNR 50 (FORCE median IQR as % of the 1-30 um prior range)
r = MI["sandix"]["snr50"]["rs"]
lo, hi = BOUNDS["sandix"]["rs"]
_, _, _, iqr, _ = load("sandix", "50")
check(np.median(iqr["rs"]), r["force_median_iqr"], "rs iqr")
print(f"TEXT|SANDIX R_s SNR50: rho FORCE {r['force_rho']:.3f} toolbox {r['swissknife_rho']:.3f}; "
      f"MAE FORCE {r['force_mae']:.2f} toolbox {r['swissknife_mae']:.2f} um; "
      f"FORCE median IQR {r['force_median_iqr']:.2f} um = {100 * r['force_median_iqr'] / (hi - lo):.1f} % of range")
