"""Per-species preprocessing: assemble DWI/gtab/mask, gradient-frame check, DTI, ex vivo priors.

DTI (WLS) is fit on the smallest non-zero shell + b0, i.e. the same subset FORCE uses for
its DTI labels (dipy.sims.force, smallest_shell_bval), so it is both the prior source and
the FA/MD comparator.
"""
import itertools
import json
import os
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from dipy.core.gradients import gradient_table, unique_bvals_tolerance
from dipy.io.gradients import read_bvals_bvecs
from dipy.reconst.dti import TensorModel
from dipy.segment.mask import median_otsu
from dipy.sims.force import validate_diffusivity_config

from common import SPECIES, Timer, p, update_json

B0_THR = 50
CSF_D = 2.0e-3  # room-temperature free water (fixed tissue scanned at ~20 C)


def load_species(sp):
    cfg = SPECIES[sp]
    os.chdir(os.path.dirname(p(sp)))
    if sp == "macaque":
        datas, bvals, bvecs = [], [], []
        for tmpl in cfg["shells"]:
            base, name = os.path.split(tmpl.format(kind="X"))
            name = name[2:]
            img = nib.load(f"{base}/{name}.nii.gz")
            d = np.asarray(img.dataobj, dtype=np.float32)
            bv, bc = read_bvals_bvecs(f"{base}/bvals_{name}", f"{base}/bvecs_{name}")
            s0 = d[..., bv < B0_THR].mean(-1)
            ok = s0 > 0
            d[ok] /= s0[ok, None]
            d[~ok] = 0
            datas.append(d)
            bvals.append(bv)
            bvecs.append(bc)
            affine = img.affine
        data = np.concatenate(datas, -1)
        bvals, bvecs = np.concatenate(bvals), np.concatenate(bvecs)
        mask = nib.load(cfg["mask"]).get_fdata() > 0.5
        notes = "per-shell S0 normalisation (each DWI shell divided by its own mean b0), 3 shells concatenated"
    else:
        img = nib.load(cfg["dwi"])
        data = np.asarray(img.dataobj, dtype=np.float32)
        affine = img.affine
        bvals, bvecs = read_bvals_bvecs(cfg["bval"], cfg["bvec"])
        notes = ""
        if cfg["mask"]:
            mask = nib.load(cfg["mask"]).get_fdata() > 0.5
        else:
            b0 = data[..., bvals < B0_THR].mean(-1)
            _, mask = median_otsu(b0, median_radius=2, numpass=2)
            mask = ndi.binary_fill_holes(ndi.binary_opening(mask, iterations=1))
            lab, n = ndi.label(mask)
            if n > 1:
                mask = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
            notes = "mask = median_otsu(mean b0, r=2, 2 passes) + opening + hole fill + largest component"
    bvecs = bvecs / np.maximum(np.linalg.norm(bvecs, axis=1, keepdims=True), 1e-12)
    bvecs[bvals < B0_THR] = 0
    return data, affine, bvals, bvecs, mask, notes


def signed_perms():
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            if signs[0] == -1:  # P and -P act identically on axial V1
                continue
            P = np.zeros((3, 3))
            for i, (j, s) in enumerate(zip(perm, signs)):
                P[i, j] = s
            out.append(P)
    return out


def coherence(v1, wm):
    """Mean |v1(x).v1(x +/- v1(x))| over WM voxels, neighbours must be WM (voxel frame)."""
    idx = np.argwhere(wm)
    v = v1[wm]
    tot = 0.0
    for sgn in (1, -1):
        nb = np.rint(idx + sgn * v).astype(int)
        nb = np.clip(nb, 0, np.array(wm.shape) - 1)
        inwm = wm[nb[:, 0], nb[:, 1], nb[:, 2]]
        dots = np.abs(np.sum(v * v1[nb[:, 0], nb[:, 1], nb[:, 2]], axis=1))
        tot += np.mean(dots * inwm)
    return tot / 2


def round_out(lo, hi, q=0.05e-3):
    return (max(q, np.floor(lo / q) * q), np.ceil(hi / q) * q)


def main(sp):
    t = Timer()
    data, affine, bvals, bvecs, mask, notes = load_species(sp)
    t_load = t.lap()
    out = p(sp, "prep")
    os.makedirs(out, exist_ok=True)

    ub = unique_bvals_tolerance(bvals, tol=100)
    shells = {int(round(b)): int(np.sum(np.abs(bvals - b) < 100)) for b in ub}
    low = ub[ub > B0_THR].min()
    sel = (bvals < B0_THR) | (np.abs(bvals - low) < 100)

    gtab_low = gradient_table(bvals[sel], bvecs=bvecs[sel], b0_threshold=B0_THR)
    tm = TensorModel(gtab_low, fit_method="WLS")
    t.lap()
    fit = tm.fit(data[..., sel], mask=mask)
    t_dti = t.lap()
    fa = np.nan_to_num(fit.fa).astype(np.float32)
    evals = np.clip(np.nan_to_num(fit.evals), 0, None)
    ad, rd = evals[..., 0], evals[..., 1:].mean(-1)
    md = evals.mean(-1)
    v1 = np.nan_to_num(fit.evecs[..., :, 0]).astype(np.float32)

    # gradient-frame check (fibre coherence, Schilling et al. 2019 idea)
    fa_m = fa[mask]
    wm_thr = max(0.3, float(np.percentile(fa_m, 85)))
    wm = mask & (fa > wm_thr)
    scores = []
    for P in signed_perms():
        scores.append((coherence(v1 @ P.T, wm), P))
    scores.sort(key=lambda s: -s[0])
    ident = [s for s, P in scores if np.allclose(P, np.eye(3))][0]
    best_s, best_P = scores[0]
    apply = (not np.allclose(best_P, np.eye(3))) and best_s > ident * 1.02
    grad = {
        "identity_score": round(float(ident), 4),
        "best_score": round(float(best_s), 4),
        "best_transform": best_P.astype(int).tolist(),
        "applied": bool(apply),
        "wm_fa_threshold": round(wm_thr, 3),
        "top5": [[round(float(s), 4), P.astype(int).tolist()] for s, P in scores[:5]],
    }
    if apply:
        bvecs = bvecs @ best_P.T
        v1 = v1 @ best_P.T

    # priors from this specimen's DTI (recipe reproduces the mouse ex vivo config).
    # Tissue = MD below half the free-water diffusivity (excludes fluid/partial-fluid voxels,
    # e.g. the PBS layer inside the rat skull).
    tissue = mask & (md < 0.5 * CSF_D)
    wmd = tissue & (fa >= 0.4)
    wm_def = "FA>=0.4 & MD<1.0e-3"
    if wmd.sum() < 0.01 * mask.sum():
        thr = float(np.percentile(fa_m, 90))
        wmd = tissue & (fa >= thr)
        wm_def = f"FA>=P90 ({thr:.3f}) & MD<1.0e-3 because FA>=0.4 covers <1% of mask"
    gmd = tissue & (fa > 0.05) & (fa < 0.2)
    gmd &= md < np.percentile(md[gmd], 99)
    pc = lambda a, m: [float(np.percentile(a[m], 5)), float(np.percentile(a[m], 50)),
                       float(np.percentile(a[m], 95))]
    meas = {"AD_wm_p5_50_95": pc(ad, wmd), "RD_wm_p5_50_95": pc(rd, wmd),
            "MD_gm_p5_50_95": pc(md, gmd), "FA_mask_p50_p90_p99": [
                float(np.percentile(fa_m, q)) for q in (50, 90, 99)],
            "n_wm": int(wmd.sum()), "n_gm": int(gmd.sum()), "wm_definition": wm_def}
    derived = {
        "wm_d_par_range": round_out(meas["AD_wm_p5_50_95"][0], meas["AD_wm_p5_50_95"][2]),
        "wm_d_perp_range": round_out(meas["RD_wm_p5_50_95"][0], meas["RD_wm_p5_50_95"][2]),
        "gm_d_iso_range": round_out(meas["MD_gm_p5_50_95"][0], meas["MD_gm_p5_50_95"][2]),
        "csf_d": CSF_D,
    }
    fixed = SPECIES[sp].get("fixed_priors")
    priors = fixed if fixed else derived
    validate_diffusivity_config(priors)

    # save
    hdr = nib.Nifti1Header()
    nib.save(nib.Nifti1Image(data, affine), f"{out}/dwi.nii")
    np.savetxt(f"{out}/bvals", bvals[None], fmt="%.2f")
    np.savetxt(f"{out}/bvecs", bvecs.T, fmt="%.6f")
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), f"{out}/mask.nii.gz")
    for k, v in {"fa": fa, "md": md, "ad": ad, "rd": rd}.items():
        nib.save(nib.Nifti1Image(np.where(mask, v, 0).astype(np.float32), affine),
                 f"{out}/dti_{k}.nii.gz")
    nib.save(nib.Nifti1Image((v1 * mask[..., None]).astype(np.float32), affine),
             f"{out}/dti_v1.nii.gz")
    zooms = nib.affines.voxel_sizes(affine)
    info = {
        "species": sp, "shape": list(data.shape), "voxel_mm": [round(float(z), 4) for z in zooms],
        "shells_bval_count": shells, "n_volumes": int(data.shape[-1]),
        "mask_voxels": int(mask.sum()), "dti_shell": float(low),
        "prep_notes": notes, "gradient_check": grad, "dti_measured": meas,
        "priors_derived_recipe": {k: list(v) if isinstance(v, tuple) else v for k, v in derived.items()},
        "priors_used": {k: list(v) if isinstance(v, tuple) else v for k, v in priors.items()},
        "priors_source": "fixed ($FORCE_AA_WORK/mice_force_fit_api.py:28-38)" if fixed
        else "derived from this specimen's DTI: 5-95% AD/RD in WM, MD in GM, rounded outward to 0.05e-3; csf_d room-temperature water 2.0e-3",
    }
    with open(f"{out}/prep_info.json", "w") as f:
        json.dump(info, f, indent=2)
    update_json(p(sp, "timings_raw.json"), {
        "load_s": t_load, "dti_fit_s": t_dti, "dti_voxels": int(mask.sum()),
        "dti_cores": int(os.environ.get("OMP_NUM_THREADS", "1"))})
    print(json.dumps(info, indent=1))
    print("ALL DONE")


if __name__ == "__main__":
    main(sys.argv[1])
