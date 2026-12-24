"""B6. glyphs/species: four glass brains (mouse, rat, pig, macaque), sizes normalised.

Surfaces: marching cubes on the Gaussian-smoothed brain masks of the species runs
(<sp>/prep/mask.nii.gz), reoriented to a common anatomical
frame (x L->R, y P->A, z I->S) with the per-species signed permutations of species/code/render.py.
"""
import os

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from rcommon import PAL, Glass, Renderer, mesh, surface_from_mask

OUT = ""  # PUT PATH HERE: folder for the images and arrays written by this script
SP = ""  # PUT PATH HERE: folder with one subfolder per species
ORIENT = {  # copied from species/code/render.py
    "macaque": [[-1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "mouse": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "rat": [[0, 1, 0], [1, 0, 0], [0, 0, -1]],
    "pig": [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
}
ORDER = ("mouse", "rat", "pig", "macaque")
TINT = "#8EA3BA"  # grey with a subtle blue tint


def to_anat(vol, M):
    M = np.asarray(M)
    order = [int(np.flatnonzero(M[r])[0]) for r in range(3)]
    out = np.transpose(vol, order)
    for r in range(3):
        if M[r, order[r]] < 0:
            out = np.flip(out, axis=r)
    return out


def brain(sp):
    img = nib.load(f"{SP}/{sp}/prep/mask.nii.gz")
    m = to_anat(img.get_fdata() > 0, ORIENT[sp])
    # clean: close gaps, fill holes, open away specks/strands, keep the largest component
    ball = lambda r: np.linalg.norm(np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1], axis=0) <= r
    r = max(1, int(round(max(m.shape) / 110)))
    m = ndi.binary_closing(np.pad(m, 2 * r), ball(r))[2 * r:-2 * r, 2 * r:-2 * r, 2 * r:-2 * r]
    m = ndi.binary_fill_holes(m)
    m = ndi.binary_opening(m, ball(2 * r))
    lab, n = ndi.label(m)
    if n > 1:
        m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    m = ndi.binary_fill_holes(m)
    vs = float(np.mean(nib.affines.voxel_sizes(img.affine)))
    step = max(1, int(round(max(m.shape) / 160)))
    v, f = surface_from_mask(m, sigma=2.0 * step, step=step, smooth=40)
    # white-matter core: top-18 % DTI FA inside the eroded mask (species-agnostic threshold)
    fa = to_anat(nib.load(f"{SP}/{sp}/prep/dti_fa.nii.gz").get_fdata(), ORIENT[sp])
    inner = ndi.binary_erosion(m, iterations=2 * step)
    fa_s = ndi.gaussian_filter(np.where(inner, fa, 0), 1.0 * step)
    wm = fa_s > np.percentile(fa_s[inner], 85)
    lab, n = ndi.label(wm)
    sizes = np.bincount(lab.ravel())[1:]
    wm = np.isin(lab, 1 + np.flatnonzero(sizes >= 0.02 * sizes.max()))
    wv, wf = surface_from_mask(wm, sigma=1.2 * step, step=step, smooth=25)
    c = (v.min(0) + v.max(0)) / 2
    s = np.ptp(v, axis=0).max() / 2  # longest extent -> 2 units (sizes normalised)
    return (v - c) / s, f, (wv - c) / s, wf


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    meshes = {sp: brain(sp) for sp in ORDER}
    VIEW = np.array([1.0, 0.0, -0.3])  # from the left, slightly above; anterior on the left
    UP = (0, 0, 1)
    for layout in ("row", "grid"):
        R = Renderer(size=(3800, 1200) if layout == "row" else (3000, 2500), ssaa=2)
        for k, sp in enumerate(ORDER):
            v, f, wv, wf = meshes[sp]
            if layout == "row":
                off = np.array([0, -2.35 * k, 0.0])  # screen-right = posterior (-y)
            else:
                off = np.array([0, -2.3 * (k % 2), -1.35 * (k // 2)])
            R.add(mesh(wv + off, wf, "#7FA9D6"))
            R.add(Glass(v + off, f, color=TINT, a0=0.05, a1=0.7, p=2.2))
        ctr = np.array([0, -2.35 * 1.5, 0]) if layout == "row" else np.array([0, -1.15, -0.675])
        R.camera(ctr, VIEW, UP, 4.4 if layout == "row" else 2.6)
        R.shot(f"{OUT}/species_{layout}.png")
