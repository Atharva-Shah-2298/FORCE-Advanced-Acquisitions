#!/usr/bin/env python3
"""HCP 100206 unprocessed LR diffusion (dir95/96/97) for timing only: concatenate the three runs,
no denoising or correction; MindGrab brain mask on the mean b0. Writes bvals, bvecs, dwi.nii.gz,
nodif_brain_mask.nii.gz into --out."""
import os
import argparse
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from dipy.io.gradients import read_bvals_bvecs
from dipy.nn.mindgrab import MindGrab

ap = argparse.ArgumentParser()
ap.add_argument("--src", type=Path, default=Path(os.path.expandvars("$FORCE_AA_DATA/HCP_3T/100206/unprocessed/3T/Diffusion")))
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)

vols, bv, bc, aff = [], [], [], None
for d in ("dir95", "dir96", "dir97"):
    stem = args.src / f"100206_3T_DWI_{d}_LR"
    img = nib.load(f"{stem}.nii.gz")
    aff = img.affine if aff is None else aff
    vols.append(np.asarray(img.dataobj, dtype=np.float32))
    b, v = read_bvals_bvecs(f"{stem}.bval", f"{stem}.bvec")
    bv.append(b)
    bc.append(v)
data = np.concatenate(vols, axis=3)
bvals = np.concatenate(bv)
bvecs = np.concatenate(bc)
nib.save(nib.Nifti1Image(data, aff), args.out / "dwi.nii.gz")
np.savetxt(args.out / "bvals", bvals[None], fmt="%g")
np.savetxt(args.out / "bvecs", bvecs.T, fmt="%.6f")

t = time.perf_counter()
b0 = data[..., bvals < 50].mean(-1)
mask = MindGrab().predict(b0, aff) > 0
t_mask = time.perf_counter() - t
nib.save(nib.Nifti1Image(mask.astype(np.uint8), aff), args.out / "nodif_brain_mask.nii.gz")
info = {"shape": list(data.shape), "volumes": int(bvals.size), "mask_voxels": int(mask.sum()),
        "mindgrab_s": t_mask, "b0": int((bvals < 50).sum())}
(args.out / "prep.json").write_text(json.dumps(info, indent=1))
print(info)
