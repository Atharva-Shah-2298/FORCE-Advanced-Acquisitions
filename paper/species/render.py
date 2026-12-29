"""Renders (FURY 2 / wgpu offscreen), map strip, slice npz and metrics for one species.

Streamlines are mapped to an anatomical frame (x: L->R, y: P->A, z: I->S, mm) through the
voxel grid and a per-species signed axis permutation (ORIENT), so every species is shown
with the same camera convention and the same direction colouring (R=LR, G=AP, B=SI).
"""
import json
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.stats import pearsonr, spearmanr

from common import Timer, p, update_json

# voxel axis -> anatomical axis: anat = ORIENT @ (ijk - centre)
ORIENT = {
    "macaque": [[-1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "mouse": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "rat": [[0, 1, 0], [1, 0, 0], [0, 0, -1]],  # specimen axis0=A-P, axis2=I-S flipped (scanner frame)
    "pig": [[1, 0, 0], [0, -1, 0], [0, 0, -1]],  # specimen upside-down; header LIA mislabelled
    "marmoset": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
}
N_RENDER = 100_000
BG = (0, 0, 0)
SIZE = 2000

MAPKEYS = {
    "force_fa": "fa", "force_md": "md", "force_rd": "rd", "force_nd": "nd",
    "force_odi": "dispersion", "force_wm_fraction": "wm_fraction",
    "force_gm_fraction": "gm_fraction", "force_fw": "csf_fraction",
    "force_ufa": "ufa_voxel", "force_num_fibers": "num_fibers",
    "force_unc_iqr_nd": "uncertainty_nd", "force_unc_iqr_odi": "uncertainty_dispersion",
    "force_unc_iqr_fa": "uncertainty_fa", "force_unc_iqr_wm_fraction": "uncertainty_wm_fraction",
    "force_unc_iqr_fw": "uncertainty_csf_fraction",
    "force_entropy": "entropy", "force_ambiguity_global": "ambiguity",
    "force_uncertainty_global": "uncertainty", "force_peak_count": "peak_count",
}


def to_anat(vol, M):
    """Reorient a 3-D volume so its axes are (LR, PA, IS) per the signed permutation M."""
    M = np.asarray(M)
    order = [int(np.flatnonzero(M[r])[0]) for r in range(3)]
    out = np.transpose(vol, order + list(range(3, vol.ndim)))
    for r in range(3):
        if M[r, order[r]] < 0:
            out = np.flip(out, axis=r)
    return out


def streamlines_anat(sl, affine, shape, M, vs):
    inv = np.linalg.inv(affine)
    M = np.asarray(M, float)
    c = (np.asarray(shape[:3]) - 1) / 2
    out = []
    for s in sl:
        ijk = s @ inv[:3, :3].T + inv[:3, 3]
        out.append(((ijk - c) @ M.T * vs).astype(np.float32))
    return out


def dir_colors(sl):
    cols = []
    for s in sl:
        d = np.diff(s, axis=0)
        d = np.vstack([d[:1], (d[:-1] + d[1:]) / 2, d[-1:]]) if len(d) > 1 else np.repeat(d, 2, 0)
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        cols.append(np.abs(d).astype(np.float32))
    return cols


def render(sl, cols, fname, view):
    from fury import actor, window
    sc = window.Scene(background=BG)
    a = actor.streamlines(sl, colors=np.concatenate(cols), thickness=1.0, outline_thickness=0.0)
    sc.add(a)
    sm = window.ShowManager(scene=sc, size=(SIZE // 2, SIZE // 2), window_type="offscreen")
    cam = sm.screens[0].camera
    pts = np.concatenate(sl)
    lo, hi = pts.min(0), pts.max(0)
    if view == "sagittal":  # viewed from the left, superior up, anterior to the left
        r = 0.5 * float(np.hypot(hi[1] - lo[1], hi[2] - lo[2]))
        cam.show_object((*((lo + hi) / 2), r), view_dir=(1, 0, 0), up=(0, 0, 1), scale=0.8)
    else:  # axial from above, anterior up, subject right on the right
        r = 0.5 * float(np.hypot(hi[0] - lo[0], hi[1] - lo[1]))
        cam.show_object((*((lo + hi) / 2), r), view_dir=(0, 0, -1), up=(0, 1, 0), scale=0.8)
    sm.render()
    sm.window.draw()
    sm.snapshot(fname=fname)


def main(sp, do_render=True):
    t = Timer()
    f, prep, trk = p(sp, "force"), p(sp, "prep"), p(sp, "tracking")
    out = p(sp, "deliver")
    os.makedirs(out, exist_ok=True)
    info = json.load(open(f"{prep}/prep_info.json"))
    M = ORIENT[sp]
    ref = nib.load(f"{f}/fa.nii.gz")
    affine = ref.affine
    vs = float(np.mean(nib.affines.voxel_sizes(affine)))
    mask = nib.load(f"{prep}/mask.nii.gz").get_fdata() > 0
    vols = {k: nib.load(f"{f}/{v}.nii.gz").get_fdata(dtype=np.float32) for k, v in MAPKEYS.items()}
    dti = {k: nib.load(f"{prep}/dti_{k}.nii.gz").get_fdata(dtype=np.float32) for k in ("fa", "md", "ad", "rd")}

    # ---------------- metrics ----------------
    m = mask
    fa_d = dti["fa"]
    tissue = m & (dti["md"] < 1.0e-3)  # exclude fluid / partial-fluid voxels (as in prep.py)
    wm = tissue & (fa_d >= 0.4)
    if wm.sum() < 0.01 * m.sum():
        wm = tissue & (fa_d >= np.percentile(fa_d[m], 90))
    gm = tissue & (fa_d > 0.05) & (fa_d < 0.2)
    rng = np.random.default_rng(0)
    idx = np.flatnonzero(m.ravel())
    sub = rng.choice(idx, size=min(len(idx), 500_000), replace=False)

    def corr(a, b):
        a, b = a.ravel()[sub], b.ravel()[sub]
        return {"spearman_rho": float(spearmanr(a, b)[0]), "pearson_r": float(pearsonr(a, b)[0]),
                "mae": float(np.mean(np.abs(a - b))), "median_force": float(np.median(a)),
                "median_dti": float(np.median(b))}

    med = lambda k, r: float(np.median(vols[k][r]))
    neff = np.exp(vols["force_entropy"])
    pc = vols["force_peak_count"][wm]
    metrics = {
        "species": sp,
        "mask_voxels": int(m.sum()), "wm_voxels_dti": int(wm.sum()), "gm_voxels_dti": int(gm.sum()),
        "force_vs_dti_fa": corr(vols["force_fa"], fa_d),
        "force_vs_dti_md": corr(vols["force_md"], dti["md"]),
        "force_vs_dti_rd": corr(vols["force_rd"], dti["rd"]),
        "medians_wm": {k: med(k, wm) for k in ("force_nd", "force_odi", "force_fw", "force_wm_fraction",
                                               "force_fa", "force_unc_iqr_nd", "force_unc_iqr_odi",
                                               "force_entropy", "force_num_fibers")},
        "medians_gm": {k: med(k, gm) for k in ("force_nd", "force_odi", "force_fw", "force_wm_fraction",
                                               "force_fa", "force_unc_iqr_nd", "force_unc_iqr_odi",
                                               "force_entropy")},
        "n_eff_median_wm_gm": [float(np.median(neff[wm])), float(np.median(neff[gm]))],
        "wm_peak_count_fraction_1_2_3": [float(np.mean(pc == k)) for k in (1, 2, 3)],
        "frac_mask_nd_at_0_or_1": float(np.mean((vols["force_nd"][m] <= 1e-3) | (vols["force_nd"][m] >= 0.999))),
        "wm_definition": "DTI FA>=0.4 & DTI MD<1e-3 (P90 fallback if <1% of mask)", "gm_definition": "0.05<DTI FA<0.2 & DTI MD<1e-3",
        "fluid_fraction_mask_dti_md_ge_1e-3": float(np.mean(dti["md"][m] >= 1.0e-3)),
        "dti_comparator": f"WLS DTI on b0 + smallest shell (b={info['dti_shell']:.0f}), same subset FORCE uses for its DTI labels",
    }
    if os.path.exists(f"{trk}/tracking_info.json"):
        metrics["tracking"] = json.load(open(f"{trk}/tracking_info.json"))
    t_metrics = t.lap()

    # ---------------- slices ----------------
    A = {k: to_anat(v, M) for k, v in vols.items()}
    A.update({f"dti_{k}": to_anat(v, M) for k, v in dti.items()})
    mA = to_anat(mask, M)
    wmA = to_anat(wm, M)
    # axial slice (along IS) with most DTI-WM voxels in the central 60% of the brain
    zs = np.flatnonzero(mA.any((0, 1)))
    lo, hi = zs[0] + int(0.2 * len(zs)), zs[0] + int(0.8 * len(zs))
    z = lo + int(np.argmax(wmA[:, :, lo:hi].sum((0, 1))))
    xs = np.flatnonzero(mA.any((1, 2)))
    x = int((xs[0] + xs[-1]) // 2)
    ys = np.flatnonzero(mA.any((0, 2)))
    y = ys[0] + int(np.argmax(wmA[:, ys[0]:ys[-1] + 1, :].sum((0, 2))))
    npz = {}
    for plane, sl in (("axial", np.s_[:, :, z]), ("coronal", np.s_[:, y, :]), ("sagittal", np.s_[x, :, :])):
        for k, v in A.items():
            npz[f"{plane}__{k}"] = v[sl].astype(np.float32)
        npz[f"{plane}__mask"] = mA[sl].astype(np.float32)
    npz["voxel_mm"] = np.float32(vs)
    npz["slice_index_anat_xyz"] = np.array([x, y, z], np.float32)
    readme = (
        f"FORCE cross-species slices: species={sp}. Arrays are 2-D float32 in an anatomical frame "
        "(axis order LR, PA, IS after the per-species signed permutation ORIENT in render.py; "
        "plot with .T and origin='lower'). Keys '<plane>__<map>' for plane in axial/coronal/sagittal "
        f"at anat indices x={x}, y={y}, z={z}. force_* = FORCE posterior means (k=50, beta=2000): "
        "fa, md, rd (mm2/s), nd (NDI), odi, wm/gm_fraction, fw (=csf_fraction, free water), ufa, "
        "num_fibers (posterior mean), peak_count (fibres of best-match simulation); "
        "force_unc_iqr_<p> = weighted IQR of the 50 neighbours / library range (DIPY uncertainty_<p>); "
        "force_entropy = softmax-weight entropy (n_eff = exp(entropy)); force_ambiguity_global / "
        "force_uncertainty_global = DIPY score-based global indices. dti_* = WLS DTI comparator "
        f"(b0 + b={info['dti_shell']:.0f} shell): fa, md, ad, rd. mask = brain mask.")
    npz["README"] = np.array(readme)
    np.savez_compressed(f"{out}/maps_slice.npz", **npz)
    with open(f"{out}/maps_slice_README.txt", "w") as fh:
        fh.write(readme + "\n")

    # map strip (axial + coronal rows)
    panels = [("dti_fa", "DTI FA", "gray", 0, 0.8), ("force_fa", "FORCE FA", "gray", 0, 0.8),
              ("force_nd", "NDI", "magma", 0, 1), ("force_odi", "ODI", "magma", 0, 1),
              ("force_wm_fraction", "WM fraction", "viridis", 0, 1), ("force_fw", "FW", "viridis", 0, 1),
              ("force_unc_iqr_nd", "NDI IQR", "inferno", 0, None), ("force_entropy", "entropy", "inferno", 2.5, np.log(50))]
    fig, axes = plt.subplots(2, len(panels), figsize=(3.0 * len(panels), 6.4), facecolor="k")
    for r, plane in enumerate(("axial", "coronal")):
        mk = npz[f"{plane}__mask"] > 0
        for c, (k, title, cmap, vmin, vmax) in enumerate(panels):
            ax = axes[r, c]
            im = np.where(mk, npz[f"{plane}__{k}"], np.nan)
            vm = vmax if vmax is not None else np.nanpercentile(im, 99)
            ax.imshow(im.T, origin="lower", cmap=cmap, vmin=vmin, vmax=vm, interpolation="nearest")
            ax.set_facecolor("k")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(title, color="w", fontsize=13)
    fig.suptitle(f"{sp}: FORCE (ex vivo priors) | {info['voxel_mm'][0]} mm | {info['n_volumes']} vols",
                 color="w", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{out}/map_strip.png", dpi=220, facecolor="k")
    plt.close()

    # ---------------- renders ----------------
    t.lap()
    t_render = None
    if do_render and os.path.exists(f"{trk}/force_eudx.trx"):
        from dipy.io.streamline import load_tractogram
        sft = load_tractogram(f"{trk}/force_eudx.trx", "same", bbox_valid_check=False)
        sft.to_rasmm()
        sl = list(sft.streamlines)
        if len(sl) > N_RENDER:
            sel = np.random.default_rng(2298).choice(len(sl), N_RENDER, replace=False)
            sl = [sl[i] for i in np.sort(sel)]
        sl = streamlines_anat(sl, affine, mask.shape, M, vs)
        cols = dir_colors(sl)
        for view in ("sagittal", "axial"):
            render(sl, cols, f"{out}/tracks_{view}.png", view)
        t_render = t.lap()
    update_json(p(sp, "timings_raw.json"), {"metrics_s": t_metrics, "render_s": t_render,
                                            "render_streamlines": min(N_RENDER, metrics.get("tracking", {}).get("n_streamlines", 0))})
    with open(f"{out}/metrics.json", "w") as fh:
        json.dump({"info": info, "metrics": metrics}, fh, indent=2)
    print(json.dumps(metrics, indent=1))
    print("ALL DONE")


if __name__ == "__main__":
    main(sys.argv[1], do_render="--no-render" not in sys.argv)
