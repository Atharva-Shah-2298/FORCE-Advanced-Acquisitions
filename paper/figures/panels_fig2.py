"""Fig. 2 data panels, standalone, Nature Methods house style -> figures/panels/f2_*.{svg,pdf,png}

Run from figures/:  python panels_fig2.py

f2_speed         88 x 50  wall time: reference fit, FORCE fit, one-off library (log x)
f2_reuse         88 x 50  speed-up including the one-off library vs number of subjects fitted
f2_transfer      56 x 50  new subject/scanner (QTI held-out NRMSE) and 7T (signal fit, non-physical)
f2_adni_pairs    56 x 50  ADNI4 MCI and AD vs CN: mean |d| of matched properties, FORCE vs DTI/NODDI/MSMT-CSD
f2_species_meta 180 x  8  per-species resolution, voxels, FORCE matching time

Timing sources and selections are those of fig2.py.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import nmstyle as S

S.apply()
D = S.DATA
NR = D / "new_runs"
F, G, GD = S.FORCE, S.REF, S.REF_DARK
NUMBERS = {}


def panel(w, h):
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))

    def ax_mm(x, y, aw, ah, **kw):  # mm, y from the top edge
        return fig.add_axes([x / w, 1 - (y + ah) / h, aw / w, ah / h], **kw)

    def text(x, y, s, **kw):
        kw.setdefault("va", "center")
        return fig.text(x / w, 1 - y / h, s, **kw)

    def marker(x, y, **kw):
        fig.add_artist(Line2D([x / w], [1 - y / h], transform=fig.transFigure, **kw))

    return fig, ax_mm, text, marker


# ================================================================== f2_speed
gt = json.load(open(NR / "gm_swissknife" / "timings.json"))
# QTI and IVIM whole brain on grg1, 12 worker processes for every method, BLAS at one thread
# (qti_ivim_cpu12.py: QTI-WLS, QTI+ (SDPdc); ivim_dipy_cpu12.py: DIPY IvimModelVP and IvimModelTRR;
# ivim_physio_f02.py: FORCE library with f 0-0.2, physiological D and D*, + fit, median of 3)
qi = json.load(open(D / "compute" / "results" / "qti_ivim_cpu12" / "timings.json"))
# QTI FORCE row: DIPY master with the b-tensor fibre table, 500,000 simulations, broadened diffusivities,
# QTI-apparent labels; same host, rule and 12 workers (qti_master_btens.py)
qmb = json.load(open(NR / "qti_stock" / "master_btens" / "timings.json"))
assert qmb["meta"]["host"] == qi["meta"]["host"] and qmb["meta"]["cores"] == qi["meta"]["cores"]
# HCP 100206 whole brain (unprocessed): FORCE and MSMT-CSD on grg1, same mask, same 12 CPU workers
# FORCE: force_pr_runtime.py --cpus 12 --variants cpu; MSMT-CSD: hcp_cpu_fair.py --cores 12
hcp_f = json.load(open(D / "compute" / "results" / "hcp_cpu_fair" / "rep1" / "timings.json"))
hcp_m = json.load(open(D / "compute" / "results" / "hcp_cpu_fair" / "msmt_timings.json"))
assert hcp_f["meta"]["cpus"] == hcp_m["meta"]["cores"] and hcp_f["meta"]["host"] == hcp_m["meta"]["host"]
libs = gt["libs_nexi_smex_sandix_sandi"]
# Measured wall times, FORCE and toolbox on the same full slice:
# gm_swissknife/timings_fullslice_speed.json = first full-slice run on grg1 (ds008771 z35 segmentation mask,
# 3,581 vox; CDMD z69, 4,229 vox), FORCE and toolbox on identical voxels, 12 cores each
fst = json.load(open(NR / "gm_swissknife" / "timings_fullslice_speed.json"))
# Whole-brain fit times: the measured per-voxel rate (same voxels, same cores for both methods) times the
# whole-brain voxel count. Fold changes equal the measured ones. Library builds are one-off and not scaled.
mg = json.load(open(NR / "gm_swissknife" / "mindgrab_masks.json"))  # MindGrab whole-brain masks
N_BRAIN = {"ds008771": mg["ds008771"]["mask_voxels"], "cdmd": mg["cdmd"]["mask_voxels"],
           "ivim": json.load(open(D / "ivim" / "results" / "whole_brain_voxels.json"))["whole_brain_voxels"]}
N_HCP = hcp_f["meta"]["fit_voxels"]
# every row on the same host with the same number of cores
assert {fst[k]["cores"] for k in ("smex_ds008771", "sandix_ds008771", "nexi_ds008771", "sandic_cdmd")} \
    == {qi["meta"]["cores"], hcp_f["meta"]["cpus"], hcp_m["meta"]["cores"]} == {12}
assert qi["meta"]["host"] == hcp_f["meta"]["host"] == "grg1"


def kvox(n):
    return f"{n / 1e3:.0f}k vox"


SPEED = []
# FORCE: measured on the whole MindGrab brain (toolbox powder average) on grg1, BLAS 1 thread, 12 Ray workers
# (gm_cpu12_ray.py); total = index build + ray.init + fit + gather maps. Toolbox: full-slice wall time
# (12 workers, BLAS 1 thread) scaled to the same whole-brain voxel count.
gmr = json.load(open(NR / "gm_swissknife" / "gm_cpu12" / "timings.json"))
assert gmr["meta"]["host"] == "grg1" and gmr["meta"]["cores"] == 12
for lab, mk in (("SMEX", "smex"), ("SANDIX", "sandix"), ("NEXI", "nexi")):
    r, w = fst[f"{mk}_ds008771"], gmr[f"{mk}_ds008771"]
    s = w["voxels"] / r["voxels"]
    SPEED.append(dict(lab=lab, sub=f"{kvox(w['voxels'])} · {gmr['meta']['cores']} cores",
                      refs=[("SwissKnife", r["swissknife"]["wall_s"] * s)],
                      force=w["total_s"], lib=libs[mk]["seconds"]))
# muGUIDE (release 7415c96, CPU) on the same NEXI voxels, measured, not scaled. Fit: voxel chunks over 12 single-thread
# processes (uguide_nexi.py), the rule of the other fitters. Training, once: 1e6 simulations (uguide_sims.py) + network
# training with 12 threads (uguide_nexi_t12.py), compared with the FORCE library.
ug = json.load(open(D / "compute" / "results" / "uguide_nexi" / "uguide.json"))
ug12 = json.load(open(D / "compute" / "results" / "uguide_nexi" / "uguide_8threads_snr50.json"))["snr20"]["brain_12proc"]
us = json.load(open(D / "compute" / "results" / "uguide_nexi" / "sims.json"))
w = gmr["nexi_ds008771"]
assert ug["meta"]["host"] == "grg1" and ug["meta"]["threads"] == us["cores"] == 12
assert ug["snr20"]["brain_asis"]["voxels"] == ug12["voxels"] == w["voxels"] and ug12["processes"] == 12
SPEED.append(dict(lab="NEXI, µGUIDE", sub=f"{kvox(w['voxels'])} · 12 cores", refs=[("fit", ug12["s"])],
                  force=w["total_s"], lib=libs["nexi"]["seconds"],
                  train=us["clean_s"] + us["noise_snr20_s"] + ug["snr20"]["train_s"]))
r, w = fst["sandic_cdmd"], gmr["sandic_cdmd"]
s = w["voxels"] / r["voxels"]
SPEED.append(dict(lab="SANDI", sub=f"{kvox(w['voxels'])} · {gmr['meta']['cores']} cores",
                  refs=[("SwissKnife", r["swissknife"]["wall_s"] * s)], force=w["total_s"],
                  # 500k CDMD library + the 32 fixed-sigma Rician-mean libraries (built once per protocol)
                  lib=gt["libs_sandic"]["sandic"]["seconds"] + w["lib_floor_s"]))
ivj = json.load(open(D / "ivim" / "results" / "dipy_cpu12" / "timings.json"))
ivb = json.load(open(D / "ivim" / "results" / "physio_f02" / "timings.json"))
iv, q = ivj["brain"], qi["qti"]
assert iv["voxels"] == ivb["brain"]["voxels"] == N_BRAIN["ivim"] and iv["vp_failed"] == iv["trr_failed"] == 0
for j in (ivj, ivb):
    assert j["meta"]["host"] == qi["meta"]["host"] and j["meta"]["cores"] == qi["meta"]["cores"]
SPEED.append(dict(lab="IVIM", sub=f"{kvox(iv['voxels'])} · {qi['meta']['cores']} cores",
                  refs=[("VarPro", iv["vp_s"]), ("NLLS", iv["trr_s"])], force=ivb["brain"]["force_physio_s"],
                  lib=ivb["library"]["physio"]["s"]))
SPEED.append(dict(lab="QTI", sub=f"{kvox(q['voxels'])} · {qi['meta']['cores']} cores",
                  refs=[("QTI+", q["sdpdc_s"]), ("WLS", q["wls_s"])],
                  force=qmb["wide"]["force_fit"]["total_s"],
                  lib=qmb["wide"]["library_s"]))  # 500k-simulation generation + QTI-apparent labels
SPEED.append(dict(lab="MSMT-CSD", sub=f"{kvox(N_HCP)} · {hcp_f['meta']['cpus']} cores",
                  refs=[("MSMT-CSD", hcp_m["msmt"]["total_s"])],
                  force=hcp_f["stages"]["match_cpu_total"]["seconds"],
                  lib=hcp_f["derived"]["generation_s"] + hcp_f["derived"]["dti_dki_s"]))

W, H = 88.0, 50.0
fig, ax_mm, text, marker = panel(W, H)
text(1.0, 1.8, "Whole-brain wall time", ha="left", fontsize=7)
for k, (kw, s, c) in enumerate(((dict(color=G), "reference fit", GD),
                                (dict(color=F), "FORCE fit", F),
                                (dict(color=F, mfc="white", mew=0.6), "library, built once", F))):
    x0 = (28.0, 46.0, 61.0)[k]
    marker(x0, 5.3, marker="o", ms=2.8, mew=kw.pop("mew", 0), **kw)
    text(x0 + 1.4, 5.3, s, ha="left", fontsize=5.5, color=c)
ax = ax_mm(27.0, 8.4, 47.0, 35.8)
ax.set_xscale("log")
ax.set_xlim(0.1, 1e5)
assert min(min(r["lib"], r["force"], *(v for _, v in r["refs"])) for r in SPEED) > 0.15  # no marker clipped
n = len(SPEED)


def fmt_s(v):
    return f"{v:.1f} s" if v < 10 else f"{v:,.0f} s"


for i, row in enumerate(SPEED):
    vals = [v for _, v in row["refs"]] + [row["force"], row["lib"], row.get("train", row["lib"])]
    ax.plot([min(vals), max(vals)], [i, i], color=S.LIGHT, lw=0.6, zorder=1)
    ax.plot(row["lib"], i, "o", ms=3.2, mfc="white", mec=F, mew=0.6, zorder=3)
    ax.plot(row["force"], i, "o", ms=3.2, color=F, mew=0, zorder=4)
    if "train" in row:
        ax.plot(row["train"], i, "o", ms=3.2, mfc="white", mec=G, mew=0.6, zorder=3)
        ax.text(row["train"], i - 0.33, "training", fontsize=4.5, color=GD, ha="center", va="bottom")
        NUMBERS[f"speed|{row['lab']}|training s"] = row["train"]
    NUMBERS[f"speed|{row['lab']}|FORCE fit s"] = row["force"]
    NUMBERS[f"speed|{row['lab']}|library s"] = row["lib"]
    for nm, v in row["refs"]:
        ax.plot(v, i, "o", ms=3.2, color=G, mew=0, zorder=3)
        NUMBERS[f"speed|{row['lab']}|{nm} s"] = v
        if len(row["refs"]) > 1 or "train" in row:  # name the two times (µGUIDE, IVIM, QTI)
            ax.text(v, i - 0.33, nm, fontsize=4.5, color=GD, ha="center", va="bottom")
    # fold change (reference / FORCE fit) at the right: one decimal below 10x, whole numbers above
    tr = ax.get_yaxis_transform()
    fmt = lambda x: f"{x:.1f}×" if x < 10 else f"{x:,.0f}×"
    folds = [(nm, v / row["force"]) for nm, v in row["refs"]]
    if "train" in row:
        folds.append(("training", row["train"] / row["lib"]))
    if len(folds) == 1:
        fold = folds[0][1]
        NUMBERS[f"speed|{row['lab']}|fold"] = fold
        ax.text(1.03, i, fmt(fold), transform=tr, fontsize=6, color=F if fold >= 1 else GD,
                ha="left", va="center")
    else:
        for j, (nm, fold) in enumerate(folds):
            NUMBERS[f"speed|{row['lab']}|fold vs {nm}"] = fold
            ax.text(1.03, i - 0.22 + 0.44 * j, f"{fmt(fold)} {nm.split()[0]}", transform=tr,
                    fontsize=4.8,
                    color=F if fold >= 1 else GD, ha="left", va="center")
    # row label: model + provenance
    ax.text(-0.03, i - 0.12, row["lab"], transform=tr, fontsize=6, ha="right", va="center")
    ax.text(-0.03, i + 0.3, row["sub"], transform=tr, fontsize=4.5, color=G, ha="right",
            va="center")
ax.text(1.03, -0.75, "speed-up", transform=ax.get_yaxis_transform(), fontsize=4.8, color=GD,
        ha="left", va="center")
ax.set_ylim(n - 0.45, -0.9)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xticks([0.1, 1, 10, 60, 600, 3600, 36000], ["0.1 s", "1 s", "10 s", "1 min", "10 min", "1 h", "10 h"])
ax.minorticks_off()
ax.set_xlabel("Wall time")
S.save_panel(fig, "f2_speed")

# ================================================================== f2_reuse
# Total wall time for n subjects: reference n * t_ref; FORCE library (once) + n * t_fit. The ratio
# starts at t_ref / (lib + t_fit) and rises to the fit speed-up of f2_speed.
W, H = 88.0, 50.0
fig, ax_mm, text, marker = panel(W, H)
text(1.0, 1.8, "Build once, reuse", ha="left", fontsize=7)
text(1.0, 4.6, "Speed-up including the one-off library; every method on the same 12 cores",
     ha="left", fontsize=5.5, color=G)
ax = ax_mm(12.0, 9.0, 52.0, 33.0)
nsub = np.geomspace(1, 100, 200)
ax.axhline(1, color=G, lw=0.5, ls=(0, (2.5, 1.5)), zorder=1)
SHADES = ["#5C2600", "#7A3300", "#A84600", F, "#E07A3E", "#E8925A", "#F2B48C"]
ends = []
for row, c in zip([r for r in SPEED if "train" not in r], SHADES):
    t_ref = row["refs"][0][1]  # IVIM: VarPro; QTI: QTI+ (the constrained reference)
    sp = nsub * t_ref / (row["lib"] + nsub * row["force"])
    NUMBERS[f"reuse|{row['lab']}|speed-up at 1, 10, 100 subjects"] = (sp[0], np.interp(10, nsub, sp),
                                                                       sp[-1])
    if sp[0] < 1:
        NUMBERS[f"reuse|{row['lab']}|break-even subjects"] = row["lib"] / (t_ref - row["force"])
    ax.plot(nsub, sp, color=c, lw=0.9, zorder=3)
    ends.append([np.log10(sp[-1]), row["lab"], c])
ends.sort(key=lambda e: e[0])
pos = [e[0] for e in ends]
for _ in range(60):  # direct labels at the right end, nudged apart in log space
    for j in range(1, len(pos)):
        if pos[j] - pos[j - 1] < 0.21:
            pos[j] = pos[j - 1] + 0.21
for (lv, lab, c), lp in zip(ends, pos):
    ax.text(115, 10 ** lp, lab, fontsize=5.0, color=c, ha="left", va="center")
ax.text(1.1, 1.12, "break-even", fontsize=4.8, color=GD, ha="left", va="bottom")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(1, 100)
ax.set_ylim(0.3, 3000)
ax.set_xticks([1, 10, 100], ["1", "10", "100"])
ax.set_yticks([1, 10, 100, 1000], ["1×", "10×", "100×", "1,000×"])
ax.minorticks_off()
ax.set_xlabel("Subjects fitted")
ax.set_ylabel("Reference / FORCE time")
S.save_panel(fig, "f2_reuse")

# ================================================================== f2_transfer
# New subject and scanner: Szczepankiewicz DIB2019 slice z = 12, held-out LTE/PTE directions,
# FORCE library frozen from subject 1 (Extended Data Fig. 1c). 7T: signal-fit NRMSE on the
# 16-slice slab and non-physical voxels over the whole brain (Extended Data Fig. 6a,e).
n2 = json.load(open(NR / "qti_stock" / "nrmse" / "nrmse_s2_z12.json"))["results"]
sf = json.load(open(NR / "7t_master" / "fig7t" / "signal_fit_slab.json"))
st7 = json.load(open(NR / "7t_master" / "fig7t" / "fig7t_stats.json"))
W, H = 56.0, 50.0
fig, ax_mm, text, marker = panel(W, H)
text(1.0, 1.8, "Transfer", ha="left", fontsize=7)


def dot_rows(y0, title, sub, rows, xlim, ticks, xlabel, fmt, extra=None):
    """extra: (header, values) of a second column, centred on one axis; header level with the subtitle."""
    text(1.0, y0, title, ha="left", fontsize=6)
    text(1.0, y0 + 2.8, sub, ha="left", fontsize=5.0, color=G)
    a = ax_mm(15.0, y0 + 4.5, 24.0, 3.2 * len(rows))
    for k, (lab, v, col) in enumerate(rows):
        yy = len(rows) - 1 - k
        a.axhline(yy, color=S.LIGHT, lw=0.4, zorder=0)
        a.scatter(v, yy, s=10, color=col, lw=0, zorder=3)
        a.text(xlim[0] - 0.03 * (xlim[1] - xlim[0]), yy, lab, fontsize=5.3, color=col, ha="right",
               va="center")
        a.text(xlim[1] + 0.03 * (xlim[1] - xlim[0]), yy, fmt(v), fontsize=5.3, color=col,
               ha="left", va="center")
        if extra:
            a.text(xlim[1] + (XC - 39.0) / 24.0 * (xlim[1] - xlim[0]), yy, extra[1][k], fontsize=5.3,
                   color=col, ha="center", va="center")
        NUMBERS[f"transfer|{title}|{lab}"] = v
    a.set_xlim(*xlim)
    a.set_ylim(-0.6, len(rows) - 0.4)
    a.set_yticks([])
    a.spines["left"].set_visible(False)
    a.set_xticks(ticks, [f"{t:g}" for t in ticks])
    a.tick_params(axis="x", labelsize=5.0, length=1.5, pad=1.0)
    a.set_xlabel(xlabel, fontsize=5.3, labelpad=1.0)
    if extra:
        text(XC, y0 + 2.8, extra[0], ha="center", fontsize=5.0, color=G)


XC = 50.0  # mm, centre of the second value column
dot_rows(6.6, "New subject and scanner", "QTI, held-out directions, library from subject 1",
         [("QTI", n2["QTI-WLS"]["heldout_nrmse_pct"]["all"], G),
          ("QTI+", n2["QTI+ (SDPdc)"]["heldout_nrmse_pct"]["all"], G),
          ("FORCE", n2["v4frozen_2000k"]["heldout_nrmse_pct"]["all"], F)],
         (7.5, 8.5), [7.5, 8, 8.5], "NRMSE (%)", lambda v: f"{v:.2f}")
dot_rows(28.0, "Human 7 T", "Signal fit",
         [("DTI", sf["DTI WLS"]["nrmse_median"], G), ("DKI", sf["DKI WLS"]["nrmse_median"], G),
          ("FORCE", sf["FORCE posterior mean"]["nrmse_median"], F)],
         (0, 0.2), [0, 0.1, 0.2], "NRMSE", lambda v: f"{v:.3f}",
         extra=("non-physical", [f"{st7['dti_negative_eigenvalue_pct']:.0f} %", f"{st7['dki_nonphysical_pct']:.1f} %",
                                 f"{st7['force_mk_outside_0_3_pct']:.0f} %"]))
S.save_panel(fig, "f2_transfer")

# ================================================================== f2_adni_pairs
# Matched properties, FORCE vs the named method on the same ADNI4 subjects: mean |Cohen's d| over 40
# bundles for MCI and AD vs CN; star, 95% bootstrap interval of the difference excludes 0
# (analysis/adni_pairs.py).
PR = [r for r in json.load(open(D / "derived" / "adni4_pairs.json"))["pairs"] if r["drawn"]]
W, H = 56.0, 50.0
fig, ax_mm, text, marker = panel(W, H)
text(1.0, 1.8, "Same property, one on one", ha="left", fontsize=7)
text(1.0, 4.6, "Mean effect |d| over 40 bundles, patients vs controls", ha="left", fontsize=5.5, color=G)
marker(1.8, 8.0, marker="o", ms=2.8, mew=0, color=F)
text(3.2, 8.0, "FORCE", ha="left", fontsize=5, color=F)
marker(11.8, 8.0, marker="o", ms=2.8, mew=0, color=G)
text(13.2, 8.0, "named method", ha="left", fontsize=5, color=GD)
text(30.0, 8.0, "* 95% CI of difference excludes 0", ha="left", fontsize=4.5, color=GD)
for dx, name, x0, lim, ticks in (("MCI", "MCI", 19.5, 0.32, [0, 0.1, 0.2, 0.3]),
                                 ("AD", "Alzheimer's", 38.5, 0.96, [0, 0.3, 0.6, 0.9])):
    rr = [r for r in PR if r["dx"] == dx]
    ax = ax_mm(x0, 13.4, 15.5, 28.6)
    ax.text(0, -0.95, f"{name} (n = {max(r['n_patients'] for r in rr)})", fontsize=5.3, ha="left", va="center")
    for i, r in enumerate(rr):
        a, b, (lo, hi) = r["force"], r["other"], r["ci95"]
        ax.axhline(i, color=S.LIGHT, lw=0.4, zorder=0)
        ax.plot([a, b], [i, i], color=F if a > b else G, lw=1.0, alpha=0.45, zorder=1)
        ax.plot(b, i, "o", ms=3.2, color=G, mew=0, zorder=3)
        ax.plot(a, i, "o", ms=3.2, color=F, mew=0, zorder=4)
        if lo > 0 or hi < 0:
            ax.text(max(a, b) + 0.05 * lim, i + 0.08, "*", fontsize=6.5, color=F if lo > 0 else GD, ha="left",
                    va="center")
        if dx == "MCI":
            ax.text(-0.05 * lim, i - 0.17, r["property"], fontsize=5.0, ha="right", va="center")
            ax.text(-0.05 * lim, i + 0.21, f"vs {r['method']}", fontsize=4.5, color=G, ha="right", va="center")
        NUMBERS[f"adni|{dx}|{r['property']} vs {r['method']}"] = (a, b, r["diff"], lo, hi)
    ax.set_xlim(0, lim)
    ax.set_ylim(len(rr) - 0.4, -0.6)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.set_xlabel("Mean |d|")
S.save_panel(fig, "f2_adni_pairs")

# ================================================================== f2_species_meta
summ = json.load(open(NR / "species" / "species_summary.json"))
W, H = 180.0, 8.0
fig, ax_mm, text, marker = panel(W, H)
for x, key in zip((22.5, 67.5, 112.5, 157.5), ("mouse", "rat", "pig", "macaque")):
    info = summ[key]
    tim = json.load(open(NR / "species" / key / "timings.json"))["force_matching"]
    um = info["voxel_mm"][0] * 1000
    res = f"{um:.0f} µm" if um < 1000 else f"{um / 1000:.0f} mm"
    nv = info["mask_voxels"]
    nvs = f"{nv / 1e6:.2f} M" if nv >= 1e6 else f"{nv / 1e3:.0f}k"
    NUMBERS[f"species|{key}"] = (res, nv, tim["seconds"], tim["cores"])
    text(x, 2.6, f"{res} · {nvs} voxels", ha="center", fontsize=6, color=GD)
    text(x, 5.6, f"FORCE {tim['seconds'] / 60:.1f} min", ha="center", fontsize=6, color=F)
S.save_panel(fig, "f2_species_meta")

for k, v in NUMBERS.items():
    print(f"{k}: {v}")
