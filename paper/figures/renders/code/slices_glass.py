"""D. slices_glass: whole-brain FORCE uFA (and MD) planes floating in a glass brain.

Data: Kerkela 2021 LTE/PTE in-vivo brain (DIPY qte_lte_pte, audited 121 vols, 110x110x66),
whole-brain FORCE v4 library (2M simulations, stock matching k=50, beta=2000), QTI-apparent labels:
results/apparent_vectors.npz['force_new_app__<p>'] scattered into
orig/prep.npz['mask'] (see notes/12_qti_stock.md section 8). Glass = smoothed brain mask.
Planes are unlit (true colormap colours) so the parent's colourbar matches exactly.
"""
import json
import os

import matplotlib
import numpy as np
import pygfx as gfx
from scipy import ndimage as ndi

from rcommon import Glass, Renderer, merge, mesh, srgb2lin, surface_from_mask, tube

OUT = ""  # PUT PATH HERE: folder for the images and arrays written by this script
QS = ""  # PUT PATH HERE: folder with orig/prep.npz (data as voxels x volumes, masks, b-tensors), libs/ and results/
UP_F = 8  # in-plane upsampling of the slice grids
MAPS = {"ufa": (0.0, 1.0, "FORCE uFA (QTI-apparent labels, v4 library)"),
        "md": (0.0, 3.0e-3, "FORCE MD (mm^2/s, QTI-apparent labels, v4 library)")}


def plane(vol, mask, axis, idx, affine, cmap, vmin, vmax, keep=None):
    """Unlit mesh of one slice; triangles kept only inside the (smoothed, upsampled) mask."""
    sl = [slice(None)] * 3
    sl[axis] = idx
    v2, m2 = vol[tuple(sl)], mask[tuple(sl)].astype(np.float32)
    # extend values just outside the mask so edge interpolation does not pull toward 0
    _, ind = ndi.distance_transform_edt(m2 < 0.5, return_indices=True)
    v2 = v2[tuple(ind)]
    vz = ndi.zoom(v2, UP_F, order=1)
    mz = ndi.zoom(ndi.gaussian_filter(m2, 1.0), UP_F, order=3) > 0.5
    H, W = vz.shape
    a = np.linspace(0, v2.shape[0] - 1, H)
    b = np.linspace(0, v2.shape[1] - 1, W)
    A, B = np.meshgrid(a, b, indexing="ij")
    ijk = np.zeros((H * W, 3))
    other = [k for k in range(3) if k != axis]
    ijk[:, axis] = idx
    ijk[:, other[0]], ijk[:, other[1]] = A.ravel(), B.ravel()
    pos = ijk @ affine[:3, :3].T + affine[:3, 3]
    if keep is not None:
        mz &= keep(pos).reshape(H, W)
    i, j = np.meshgrid(np.arange(H - 1), np.arange(W - 1), indexing="ij")
    p00 = (i * W + j).ravel()
    p01, p10, p11 = p00 + 1, p00 + W, p00 + W + 1
    inside = mz.ravel()
    t1 = np.c_[p00, p10, p11]
    t2 = np.c_[p00, p11, p01]
    f = np.r_[t1[inside[t1].all(1)], t2[inside[t2].all(1)]]
    col = cmap(np.clip((vz.ravel() - vmin) / (vmax - vmin), 0, 1)).astype(np.float32)
    col[:, :3] = srgb2lin(col[:, :3])
    geo = gfx.Geometry(positions=pos.astype(np.float32), indices=f.astype(np.int32), colors=col)
    mat = gfx.MeshBasicMaterial(color_mode="vertex", side="both")
    return gfx.Mesh(geo, mat)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    P = np.load(f"{QS}/orig/prep.npz", allow_pickle=True)
    mask, affine = P["mask"], P["affine"]
    app = np.load(f"{QS}/results/apparent_vectors.npz")
    import nibabel as nib
    print("axcodes", nib.aff2axcodes(affine), "vox", nib.affines.voxel_sizes(affine))
    gv, gf = surface_from_mask(ndi.binary_fill_holes(mask), affine, sigma=1.4, step=1, smooth=30)
    centre = (gv.min(0) + gv.max(0)) / 2
    radius = 0.5 * np.linalg.norm(np.ptp(gv, 0))
    # 'open corner' seen from left-anterior-superior: full axial floor (k=33, centrum semiovale /
    # ventricles), a mid-sagittal wall (corpus callosum) kept above the floor and anterior to the
    # coronal wall, and a coronal wall (40 % from the back, splenium) kept above the floor and left
    # of the sagittal wall. Planes are tested in world RAS mm.
    ii, jj, kk = np.nonzero(mask)
    zc = 33
    wpos = np.c_[ii, jj, kk] @ affine[:3, :3].T + affine[:3, 3]
    xmid = 0.5 * (np.percentile(wpos[:, 0], 2) + np.percentile(wpos[:, 0], 98))
    y0, y1 = np.percentile(wpos[:, 1], [2, 98])
    ycor = y0 + 0.4 * (y1 - y0)
    zw = (np.array([0, 0, zc, 1.0]) @ affine.T)[2]
    xc = int(round((np.linalg.inv(affine) @ [xmid, 0, 0, 1])[0]))
    yc = int(round((np.linalg.inv(affine) @ [0, ycor, 0, 1])[1]))
    xmid_s = (np.array([xc, 0, 0, 1.0]) @ affine.T)[0]
    ycor_s = (np.array([0, yc, 0, 1.0]) @ affine.T)[1]
    keep_cor = lambda p: (p[:, 2] >= zw - 1.0) & (p[:, 0] <= xmid_s + 1.5)  # overlap 1.5 mm: no seam
    keep_sag = lambda p: (p[:, 2] >= zw - 1.0) & (p[:, 1] >= ycor_s - 1.5)
    cmap = matplotlib.colormaps["viridis"]
    # white crease lines where the three planes meet (depth cue for the cut-away corner)
    inv = np.linalg.inv(affine)

    def in_mask_segment(p0, p1, n=400):
        t = np.linspace(0, 1, n)[:, None]
        p = p0 + t * (p1 - p0)
        ijk = np.rint(np.c_[p, np.ones(n)] @ inv.T)[:, :3].astype(int)
        ok = np.all((ijk >= 0) & (ijk < mask.shape), 1)
        inside = np.zeros(n, bool)
        inside[ok] = mask[tuple(ijk[ok].T)]
        k = np.flatnonzero(inside)
        return p[k[0]:k[-1] + 1]
    big = 200.0
    lines = [in_mask_segment(np.array([xmid_s, ycor_s, zw]), np.array([xmid_s, ycor_s, zw + big])),
             in_mask_segment(np.array([xmid_s, ycor_s, zw]), np.array([xmid_s, ycor_s + big, zw])),
             in_mask_segment(np.array([xmid_s, ycor_s, zw]), np.array([xmid_s - big, ycor_s, zw]))]
    creases = mesh(*merge([tube(l, 0.7, seg=12) for l in lines])[:2], "#FFFFFF",
                   n=merge([tube(l, 0.7, seg=12) for l in lines])[2])
    meta = {"data": __doc__.strip(), "slices_ijk": {"sagittal_i": xc, "coronal_j": yc, "axial_k": zc},
            "camera": {}, "maps": {}}
    VIEWS = {"oblique": ((0.74, -0.48, -0.47), (0, 0, 1))}  # from left-anterior-superior (RAS)
    for key, (vmin, vmax, label) in MAPS.items():
        vol = np.zeros(mask.shape, np.float32)
        vol[mask] = app[f"force_new_app__{key}"]
        R = Renderer(size=(3400, 3000), ssaa=2)
        R.add(plane(vol, mask, 2, zc, affine, cmap, vmin, vmax))
        R.add(plane(vol, mask, 1, yc, affine, cmap, vmin, vmax, keep=keep_cor))
        R.add(plane(vol, mask, 0, xc, affine, cmap, vmin, vmax, keep=keep_sag))
        R.add(creases)
        R.add(Glass(gv, gf, color="#9AA3AD", a0=0.03, a1=0.5, p=2.6))
        for view, (vd, up) in VIEWS.items():
            R.camera(centre, vd, up, radius * 0.78)
            R.shot(f"{OUT}/force_{key}_{view}.png")
            meta["camera"][view] = {"view_dir_RAS": vd, "up": up}
        meta["maps"][key] = {"label": label, "cmap": "viridis", "vmin": vmin, "vmax": vmax,
                             "p1_p99_in_mask": np.percentile(vol[mask], [1, 99]).tolist()}
    json.dump(meta, open(f"{OUT}/colour_scale.json", "w"), indent=1)
