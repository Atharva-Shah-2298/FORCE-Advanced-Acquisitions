"""Renders of the v2 tractograms (FURY 2.1 / pygfx, offscreen on the GPU).

Streamlines are mapped to the per-species anatomical frame of render.py (ORIENT; x L->R,
y P->A, z I->S, mm). Direction colours R=LR, G=AP, B=SI, with depth cueing (colours fade
towards the background with distance from the camera). Orthographic camera: the object's
projected extent fills the square tile (3 % margin), so every render has an exact mm/pixel.

  plain/   black- and white-background renders: sagittal (from the left, anterior left),
           axial (from above, anterior up), coronal (from the front, superior up)
  glass/   white/transparent background, translucent grey brain surface (marching cubes of
           the brain mask, Taubin-smoothed) + streamlines: left lateral, superior, 3/4 oblique
"""
import json
import os
import sys
import time

import nibabel as nib
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy import sparse

from common import p
from render import ORIENT, dir_colors, streamlines_anat
from track_v2 import brain_mask

VIEWS = {  # view_dir (camera looks along it), up
    "sagittal": ((1, 0, 0), (0, 0, 1)),
    "axial": ((0, 0, -1), (0, 1, 0)),
    "coronal": ((0, -1, 0), (0, 0, 1)),
    "oblique": ((1, -0.85, -0.6), (0, 0, 1)),
}
R = {
    "n_render": int(os.environ.get("N_RENDER", "60000")),
    "plain_size_px": 2000, "glass_size_px": 2400, "supersample": 2,
    "plain_line_px": 1.6, "glass_line_px": 2.2,
    "depth_cue_strength": 0.45, "glass_depth_cue_strength": 0.3, "margin_frac": 0.03,
    "glass_surface": {"grey": 0.6, "layers": {"back": 0.6, "front": 0.06}, "mask_grid_max_vox": 180,
                      "gauss_sigma_vox": 1.0, "taubin_iters": 20, "material": "phong"},
    "random_seed": 2298,
}
# Glass polish pass (oblique + superior, transparent): fainter front veil, thicker and more
# saturated streamlines, hole-free and smoother brain shell (same recipe for all species).
R_POLISH = {
    "glass_line_px": 2.8, "glass_depth_cue_strength": 0.2,
    "glass_surface": {"grey": 0.6, "layers": {"back": 0.6, "front": 0.025}, "mask_grid_max_vox": 180,
                      "closing_radius_vox": 2, "fill_holes": "3-D + slice-wise along all 3 axes",
                      "gauss_sigma_vox": 1.5, "taubin_iters": 50, "material": "phong",
                      "keep_largest_mesh_component": True},
}


def frame(v, u):
    v = np.asarray(v, float)
    v /= np.linalg.norm(v)
    u = np.asarray(u, float)
    u = u - (u @ v) * v
    u /= np.linalg.norm(u)
    return v, u, np.cross(v, u)  # view, up, right


def depth_colors(sl, cols, v, bg, a):
    d = [s @ v for s in sl]
    lo = min(x.min() for x in d)
    hi = max(x.max() for x in d)
    out = []
    bg = np.asarray(bg[:3], np.float32)
    for c, x in zip(cols, d):
        w = (a * (x - lo) / (hi - lo + 1e-9)).astype(np.float32)[:, None]  # far -> more bg
        out.append(c * (1 - w) + bg * w)
    return np.concatenate(out)


def taubin(vert, faces, n, lam=0.5, mu=-0.53):
    nv = len(vert)
    i = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]])
    j = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]])
    A = sparse.coo_matrix((np.ones(len(i)), (i, j)), shape=(nv, nv)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    W = sparse.diags(1 / np.maximum(deg, 1)) @ A
    x = vert.astype(np.float64)
    for _ in range(n):
        x = x + lam * (W @ x - x)
        x = x + mu * (W @ x - x)
    return x.astype(np.float32)


def solid_mask(b, r):
    """Close, then fill every cavity (3-D and in-plane along each axis); largest component."""
    pad = r + 2
    b = np.pad(b, pad)
    zz, yy, xx = np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1]
    b = ndi.binary_closing(b, structure=(xx**2 + yy**2 + zz**2) <= r * r)
    b = ndi.binary_fill_holes(b)
    for ax in range(3):
        b = np.stack([ndi.binary_fill_holes(s) for s in np.moveaxis(b, ax, 0)], axis=ax)
    lab, _ = ndi.label(b)
    sz = np.bincount(lab.ravel())
    sz[0] = 0
    b = lab == sz.argmax()
    return b[pad:-pad, pad:-pad, pad:-pad]


def largest_mesh_component(vert, faces):
    from scipy.sparse.csgraph import connected_components

    nv = len(vert)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]]])
    A = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nv, nv))
    _, lab = connected_components(A, directed=False)
    keep = lab == np.bincount(lab).argmax()
    idx = np.full(nv, -1, np.int64)
    idx[keep] = np.arange(keep.sum())
    f = faces[keep[faces[:, 0]]]
    return vert[keep], idx[f]


def brain_surface(sp, M, vs, shape, g=None):
    from skimage.measure import marching_cubes

    g = g or R["glass_surface"]
    f = p(sp, "force")
    fw = nib.load(f"{f}/csf_fraction.nii.gz").get_fdata(dtype=np.float32)
    mask = nib.load(p(sp, "prep", "mask.nii.gz")).get_fdata() > 0
    b = brain_mask(mask, fw, 0).astype(np.float32)
    k = max(1, int(np.ceil(max(b.shape) / g["mask_grid_max_vox"])))
    if k > 1:
        b = ndi.uniform_filter(b, k)[::k, ::k, ::k]
    if "closing_radius_vox" in g:
        b = solid_mask(b > 0.5, g["closing_radius_vox"]).astype(np.float32)
    pad = int(np.ceil(3 * g["gauss_sigma_vox"])) + 1  # closes the shell where the mask meets the FOV
    b = ndi.gaussian_filter(np.pad(b, pad), g["gauss_sigma_vox"])
    vert, faces, _, _ = marching_cubes(b, 0.5)
    vert -= pad
    if g.get("keep_largest_mesh_component"):
        vert, faces = largest_mesh_component(vert, faces)
    vert = taubin(vert, faces, g["taubin_iters"])
    ijk = vert * k + (k - 1) / 2.0
    c = (np.asarray(shape[:3]) - 1) / 2
    anat = ((ijk - c) @ np.asarray(M, float).T * vs).astype(np.float32)
    # wind faces so that cross-product normals point outward ("front" = side facing the viewer)
    n = np.cross(anat[faces[:, 1]] - anat[faces[:, 0]], anat[faces[:, 2]] - anat[faces[:, 0]])
    if np.sum(n * (anat[faces].mean(1) - anat.mean(0))) < 0:
        faces = faces[:, ::-1]
    return anat, faces.astype(np.int32)


def vertex_normals(vert, faces):
    fn = np.cross(vert[faces[:, 1]] - vert[faces[:, 0]], vert[faces[:, 2]] - vert[faces[:, 0]])
    n = np.zeros_like(vert)
    for kk in range(3):
        np.add.at(n, faces[:, kk], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def render_view(sl, cols, view, size, bg, line_px, fname, surf=None, extent_pts=None, rp=None):
    rp = rp or R
    from fury import actor, window

    v, u, r = frame(*VIEWS[view])
    pts = extent_pts if extent_pts is not None else np.concatenate(sl)
    pr, pu, pv = pts @ r, pts @ u, pts @ v
    W = max(np.ptp(pr), np.ptp(pu)) * (1 + 2 * R["margin_frac"])
    centre = r * (pr.min() + pr.max()) / 2 + u * (pu.min() + pu.max()) / 2 + v * (pv.min() + pv.max()) / 2
    rad = 0.5 * float(np.linalg.norm([np.ptp(pr), np.ptp(pu), np.ptp(pv)]))
    sc = window.Scene(background=bg)
    a = rp["glass_depth_cue_strength"] if surf is not None else rp["depth_cue_strength"]
    col = depth_colors(sl, cols, v, bg if bg[3] > 0 else (1, 1, 1, 0), a)
    lines = actor.streamlines(sl, colors=col, thickness=line_px, outline_thickness=0.0)
    lines.material.alpha_mode = "solid"
    sc.add(lines)
    if surf is not None:
        g = rp["glass_surface"]
        vert, faces = surf
        nrm = vertex_normals(vert, faces)
        for side, op in g["layers"].items():  # grey back shell behind the tracts + faint front veil
            s = actor.surface(vert, faces, colors=(g["grey"],) * 3, opacity=op, normals=nrm,
                              material=g["material"],
                              material_params={"flat_shading": False, "depth_write": False})
            s.material.side = side
            sc.add(s)
    ss = R["supersample"]
    sm = window.ShowManager(scene=sc, size=(size, size), window_type="offscreen", pixel_ratio=ss)
    sm.render()  # FURY auto-fits the camera on the first render; set the exact frame after it
    sm.window.draw()
    cam = sm.screens[0].camera
    cam.fov = 0
    cam.show_object((*centre, rad), view_dir=tuple(v), up=tuple(u), scale=1.0)
    cam.width = cam.height = W
    cam.zoom = 1.0
    sm.render()
    sm.window.draw()
    arr = np.asarray(sm.snapshot())
    img = Image.fromarray(arr.astype(np.uint8), "RGBA" if arr.shape[-1] == 4 else "RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.LANCZOS)
    if bg[3] > 0:
        img = img.convert("RGB")
    img.save(fname)
    return {"mm_per_px": W / size, "field_of_view_mm": W, "view_dir": v.round(4).tolist(),
            "up": u.round(4).tolist(), "size_px": size}


def main(sp, which=("plain", "glass")):
    t0 = time.perf_counter()
    from dipy.io.streamline import load_tractogram

    d = p(sp, "tracking_v2")
    sft = load_tractogram(f"{d}/force_odf_det_clean.trx", "same", bbox_valid_check=False)
    sft.to_rasmm()
    affine = sft.affine
    shape = sft.dimensions
    vs = float(np.mean(nib.affines.voxel_sizes(affine)))
    M = ORIENT[sp]
    sl = list(sft.streamlines)
    n_total = len(sl)
    if n_total > R["n_render"]:
        sel = np.random.default_rng(R["random_seed"]).choice(n_total, R["n_render"], replace=False)
        sl = [sl[i] for i in np.sort(sel)]
    sl = streamlines_anat(sl, affine, shape, M, vs)
    cols = dir_colors(sl)
    info = {"render_params": R, "n_streamlines_total": n_total, "n_rendered": len(sl), "views": {}}
    if "plain" in which:
        os.makedirs(f"{d}/plain", exist_ok=True)
        for bgname, bg in (("black", (0, 0, 0, 1)), ("white", (1, 1, 1, 1))):
            for view in ("sagittal", "axial", "coronal"):
                fn = f"{d}/plain/tracks_{view}_{bgname}.png"
                info["views"][f"plain/{os.path.basename(fn)}"] = render_view(
                    sl, cols, view, R["plain_size_px"], bg, R["plain_line_px"], fn)
    if "glass" in which:
        os.makedirs(f"{d}/glass", exist_ok=True)
        surf = brain_surface(sp, M, vs, shape)
        info["surface_vertices"] = int(len(surf[0]))
        for bgname, bg in (("white", (1, 1, 1, 1)), ("transparent", (1, 1, 1, 0))):
            for view, name in (("sagittal", "left_lateral"), ("axial", "superior"), ("oblique", "oblique")):
                fn = f"{d}/glass/glass_{name}_{bgname}.png"
                info["views"][f"glass/{os.path.basename(fn)}"] = render_view(
                    sl, cols, view, R["glass_size_px"], bg, R["glass_line_px"], fn,
                    surf=surf, extent_pts=surf[0])
    if "glass_polish" in which:
        surf = brain_surface(sp, M, vs, shape, R_POLISH["glass_surface"])
        info["surface_vertices_polish"] = int(len(surf[0]))
        for view, name in (("axial", "superior"), ("oblique", "oblique")):
            fn = f"{d}/glass/glass_{name}_transparent.png"
            if os.path.exists(fn) and not os.path.exists(fn.replace(".png", "_v1.png")):
                os.rename(fn, fn.replace(".png", "_v1.png"))
            info["views"][f"glass/{os.path.basename(fn)}"] = render_view(
                sl, cols, view, R["glass_size_px"], (1, 1, 1, 0), R_POLISH["glass_line_px"], fn,
                surf=surf, extent_pts=surf[0], rp=R_POLISH)
    info["render_s"] = time.perf_counter() - t0
    ip = f"{d}/tracking_v2_info.json"
    full = json.load(open(ip))
    old = full.setdefault("renders", {})
    if "glass_polish" in which:
        for k in info["views"]:
            if k in old:
                old.setdefault(k.replace(".png", "_v1.png"), old[k])
        info["render_params_polish"] = R_POLISH
    old.update(info["views"])
    key = "render_info_glass_polish" if which == ("glass_polish",) else "render_info"
    full[key] = {k: v for k, v in info.items() if k != "views"}
    json.dump(full, open(ip, "w"), indent=2)
    print(json.dumps(full["render_info"], indent=1))
    print("ALL DONE")


if __name__ == "__main__":
    main(sys.argv[1], tuple(sys.argv[2:]) or ("plain", "glass"))
