"""C. adni_glass: ADNI4 MCI vs CN per-bundle |Cohen's d| on an MNI glass brain.

Rows/metrics exactly as figures/fig2.py panel d:
  bm[(analysis == 'group') & (contrast == 'MCI_vs_CN')], metric force_md / dti_md, |effect|, FDR q < 0.05.
Bundles: DIPY HCP842 80-bundle atlas (~/.dipy/bundle_atlas_hcp842/Atlas_80_Bundles/bundles/<name>.trk,
MNI RAS mm); all 40 analysis names match atlas file names one-to-one.
Glass: MNI ICBM152 2009c brain mask (cortical relief from the T1 inside the mask).
"""
import json
import os

import matplotlib
import nibabel as nib
import numpy as np
import pandas as pd
from dipy.io.streamline import load_trk
from dipy.tracking.streamline import set_number_of_points
from matplotlib.colors import ListedColormap
from scipy import ndimage as ndi

from rcommon import Glass, Renderer, merge, mesh, rgb, surface_from_mask, tube

OUT = ""  # PUT PATH HERE: folder for the images and arrays written by this script
ATLAS = os.path.expanduser("~/.dipy/bundle_atlas_hcp842/Atlas_80_Bundles/bundles")
MNI = os.path.expanduser("~/.dipy/mni_template")
VMIN, VMAX = 0.15, 0.45
CMAP_FRAC = (0.10, 0.92)  # magma_r truncated so the low end is not near-white on a white page
CMAP = ListedColormap(matplotlib.colormaps["magma_r"](np.linspace(*CMAP_FRAC, 256)), name="magma_r_trunc")
NONSIG = "#D3D3D3"
N_SL, R_TUBE = 60, 0.5  # streamlines per bundle, tube radius (mm)

VIEWS = {  # view_dir = direction the camera looks; MNI RAS (x L->R, y P->A, z I->S)
    "left": ((1.0, 0.0, 0.0), (0, 0, 1)),            # left lateral, anterior on the left
    "superior": ((0.0, 0.0, -1.0), (0, 1, 0)),       # from above, anterior up, subject right on the right
    "oblique": ((0.78, -0.55, -0.48), (0, 0, 1)),    # left-anterior-superior hero
}


def load_rows():
    bm = pd.read_csv(os.path.join(os.path.dirname(__file__), "bundle_models.csv"))
    sel = bm[(bm.analysis == "group") & (bm.contrast == "MCI_vs_CN")]
    return {m: sel[sel.metric == m].set_index("bundle") for m in ("force_md", "dti_md")}


def bundle_mesh(name, rng):
    sl = load_trk(f"{ATLAS}/{name}.trk", "same", bbox_valid_check=False).streamlines
    idx = rng.choice(len(sl), min(N_SL, len(sl)), replace=False)
    parts = []
    for i in idx:
        s = sl[i]
        L = np.sum(np.linalg.norm(np.diff(s, axis=0), axis=1))
        s = set_number_of_points(s, max(8, int(L / 1.5)))
        parts.append(tube(s, R_TUBE, seg=8, caps=True))
    return merge(parts)


def glass_brain():
    m_img = nib.load(f"{MNI}/mni_icbm152_t1_tal_nlin_asym_09c_mask.nii")
    t1 = nib.load(f"{MNI}/mni_icbm152_t1_tal_nlin_asym_09c.nii").get_fdata()
    mask = m_img.get_fdata() > 0.5
    # cortical relief: brain-masked T1, CSF in sulci excluded (threshold between CSF and GM)
    t1s = ndi.gaussian_filter(np.where(mask, t1, 0), 1.0)
    thr = np.percentile(t1s[mask], 12)
    brain = ndi.binary_fill_holes(t1s > thr) & mask
    brain = ndi.binary_opening(brain, iterations=1)
    lab, _ = ndi.label(brain)
    brain = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    brain = ndi.binary_fill_holes(brain)
    v, f = surface_from_mask(brain, m_img.affine, sigma=1.1, step=1, smooth=12)
    return v, f, thr


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    rows = load_rows()
    names = list(rows["force_md"].index)
    atlas_names = {os.path.splitext(n)[0] for n in os.listdir(ATLAS)}
    unmatched = [n for n in names if n not in atlas_names]
    rng = np.random.default_rng(0)
    meshes = {n: bundle_mesh(n, rng) for n in names if n in atlas_names}
    gv, gf, thr = glass_brain()
    centre = (gv.min(0) + gv.max(0)) / 2
    radius = 0.5 * np.linalg.norm(np.ptp(gv, 0))
    meta = {"vmin": VMIN, "vmax": VMAX, "cmap": f"matplotlib magma_r truncated to fractions {CMAP_FRAC} "
            "(ListedColormap(magma_r(np.linspace(0.10, 0.92, 256))))", "nonsig_colour": NONSIG,
            "nonsig_rule": "FDR q >= 0.05 for the metric being shown", "unmatched": unmatched,
            "t1_relief_threshold": float(thr), "bundles": {}}
    for metric in ("force_md", "dti_md"):
        R = Renderer(size=(3500, 3500), ssaa=2)
        g = Glass(gv, gf, color="#9AA3AD", a0=0.035, a1=0.5, p=2.6)
        for n, (v, f, nn) in meshes.items():
            r = rows[metric].loc[n]
            d, q = abs(float(r.effect)), float(r.q)
            col = CMAP(np.clip((d - VMIN) / (VMAX - VMIN), 0, 1))[:3] if q < 0.05 else rgb(NONSIG)
            R.add(mesh(v, f, tuple(col), n=nn))
            meta["bundles"].setdefault(n, {})[metric] = {"abs_d": d, "q": q, "significant": q < 0.05,
                                                        "rgb": [round(float(c), 4) for c in col]}
        R.add(g)
        for view, (vd, up) in VIEWS.items():
            R.camera(centre, vd, up, radius * 0.92)
            R.shot(f"{OUT}/{metric}_{view}.png")
    meta["n_sig"] = {m: int((rows[m].q < 0.05).sum()) for m in rows}
    json.dump(meta, open(f"{OUT}/colour_scale.json", "w"), indent=1)
    print("unmatched", unmatched, meta["n_sig"])
