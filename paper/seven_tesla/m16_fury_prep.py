"""Glyph radii for the FURY (master) ODF tiles of Extended Data Figs 6b and 7b.

Display rule: glyph radius = a / max(a) * min(max(a) / Q, 1) * 0.48 voxel, Q = median of max(a) over
brain voxels with FORCE FA > 0.3 in the window (per method): white-matter glyphs fill the voxel, weaker
ODFs (grey matter, CSF) stay proportionally smaller. CSD fODF: negative lobes (SH-truncation ringing) clipped at zero (standard fODF
display). FORCE posterior diffusion ODF: minus its minimum over the sphere (min-max), which removes the
isotropic floor every diffusion ODF carries. Radii are written on a dense sphere; the FURY script fits
them in FURY's own SH basis, so the shader draws exactly this function.
Usage: m16_fury_prep.py NAME SH_SOURCE ORDER Y I0 I1 K0 K1 OUT_NPZ clip|minmax
"""
import os
import sys

import h5py
import nibabel as nib
import numpy as np
from dipy.core.sphere import HemiSphere, Sphere, disperse_charges
from dipy.reconst.shm import sh_to_sf

name, src, order, y, i0, i1, k0, k1, out, norm = sys.argv[1:11]
order, y, i0, i1, k0, k1 = map(int, (order, y, i0, i1, k0, k1))
D = ""  # PUT PATH HERE: folder with the 7 T data and fits (data on request, see paper/README.md)
if src.endswith(".pam5"):
    with h5py.File(src, "r") as f:
        sh = f["pam/shm_coeff"][i0:i1, y, k0:k1, :]
else:
    sh = np.asanyarray(nib.load(src).dataobj[i0:i1, y, k0:k1, :])
sh = np.asarray(sh, np.float64)
fa = np.asarray(nib.load(f"{D}/force_full/maps/fa.nii.gz").dataobj[i0:i1, y, k0:k1], np.float32)
mask = np.asanyarray(nib.load(f"{D}/mask/brain_mask_mindgrab.nii.gz").dataobj[i0:i1, y, k0:k1]) > 0

# 2,000-point charge-dispersed full sphere for the least-squares fit (far above (12+1)^2 = 169 terms)
rng = np.random.default_rng(0)
t = rng.uniform(0, np.pi, 1000)
p = rng.uniform(0, 2 * np.pi, 1000)
hemi, _ = disperse_charges(HemiSphere(theta=t, phi=p), 2000)
v = np.vstack([hemi.vertices, -hemi.vertices])
sf = sh_to_sf(sh, Sphere(xyz=v), sh_order_max=order, basis_type="descoteaux07", legacy=True)
sf = np.clip(sf, 0, None) if norm == "clip" else sf - sf.min(-1, keepdims=True)
mx = sf.max(-1, keepdims=True)
Q = float(np.percentile(mx[..., 0][mask & (fa > 0.3)], 50))
r = sf / np.where(mx > 0, mx, 1) * np.minimum(mx / Q, 1) * 0.48
r[~mask] = 0.0
np.savez_compressed(out, radii=r.astype(np.float32), vertices=v.astype(np.float32), fa=fa, mask=mask,
                    order=order, Q=Q)
print(name, "window", sh.shape[:2], "brain voxels", int(mask.sum()), "norm", norm, "Q", round(Q, 5), "->", out)
