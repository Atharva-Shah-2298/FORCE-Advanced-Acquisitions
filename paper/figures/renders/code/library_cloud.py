"""A. library_cloud: the FORCE retrieval step made visible.

Input: out/library_cloud/embedding.npz + topk_neighbours.json written by lib_data.py
(stock DIPY FORCEModel, stock-default-prior library of 500k simulations, Kerkela LTE/PTE protocol,
PCA of L2-normalised simulation signals; one real WM crossing voxel; stock top-50 + softmax weights).
Renders: hero (whole library, oblique) and zoom (neighbourhood), transparent background.
"""
import os
import json

import matplotlib
import numpy as np

from rcommon import PAL, Renderer, icosphere, merge, mesh, rgb, tube

OUT = ""  # PUT PATH HERE: folder for the images and arrays written by this script
COLOR_BY, VMIN, VMAX = "wm_fraction", 0.0, 1.0
N_SHOW = 120_000
N_ZOOM = 3500  # local library simulations drawn around the query in the zoom
FADE = 0.5  # far simulations mixed with up to 50 % white (light depth fade)
VERM = PAL["force"]


def sphere_cloud(c, r, cols, sub=1, side=None):
    """Vectorised icosphere instances: one mesh for many spheres."""
    v, f = icosphere(sub)
    c = np.asarray(c, np.float32)
    r = np.broadcast_to(np.asarray(r, np.float32), (len(c),))
    V = (v[None] * r[:, None, None] + c[:, None]).reshape(-1, 3)
    N = np.broadcast_to(v[None], (len(c),) + v.shape).reshape(-1, 3)
    F = (f[None] + (np.arange(len(c)) * len(v))[:, None, None]).reshape(-1, 3)
    VC = np.repeat(np.asarray(cols, np.float32), len(v), 0)
    return mesh(V, F, n=N, vcolors=VC, alpha_mode="solid", side=side or "front")


def star(c, r, color=VERM, side=None):
    """Stella octangula (two interpenetrating tetrahedra), flat shaded."""
    t = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)
    tf = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])
    parts = []
    for s in (1, -1):
        v = s * t / np.sqrt(3) * r + c
        for tri in tf:
            p = v[tri if s > 0 else tri[[0, 2, 1]]]
            n = np.cross(p[1] - p[0], p[2] - p[0])
            n /= np.linalg.norm(n)
            parts.append((p, np.array([[0, 1, 2]]), np.repeat(n[None], 3, 0)))
    V, F, N = merge(parts)
    return mesh(V, F, color, n=N, flat=True, spec="#3a3a3a", side=side)


def composite(base, top, halo_px=18):
    """Alpha-composite top over base with a soft white halo under top (separates it from the cloud)."""
    from PIL import Image
    from scipy import ndimage as ndi
    b = np.asarray(base, np.float32) / 255
    t = np.asarray(top, np.float32) / 255
    ha = np.clip(ndi.gaussian_filter(ndi.maximum_filter(t[..., 3], size=int(halo_px)), halo_px / 2) * 1.6, 0, 0.85)
    def over(src_rgb, src_a, dst):
        a = src_a + dst[..., 3] * (1 - src_a)
        rgb_ = (src_rgb * src_a[..., None] + dst[..., :3] * dst[..., 3:4] * (1 - src_a[..., None])) / np.maximum(a[..., None], 1e-6)
        return np.concatenate([rgb_, a[..., None]], -1)
    o = over(np.ones_like(b[..., :3]), ha * (b[..., 3] > 0), b)
    o = over(t[..., :3], t[..., 3], o)
    return Image.fromarray((np.clip(o, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA")


def BOX(img, margin=0.02):
    a = np.asarray(img)[..., 3] > 2
    ys, xs = np.nonzero(a)
    m = int(margin * max(a.shape))
    return (max(xs.min() - m, 0), max(ys.min() - m, 0), min(xs.max() + m + 1, a.shape[1]), min(ys.max() + m + 1, a.shape[0]))


def faded(cols, pts, view, lo, hi):
    d = np.clip(((pts @ view) - lo) / (hi - lo), 0, 1)[:, None]
    return cols * (1 - FADE * d) + FADE * d


if __name__ == "__main__":
    E = np.load(f"{OUT}/embedding.npz")
    J = json.load(open(f"{OUT}/topk_neighbours.json"))
    Y = E["Y"].astype(np.float64)
    nb, W, yq = E["nb"], E["W"].astype(float), E["yq"].astype(float)
    cmap = matplotlib.colormaps["viridis"]
    val = E[COLOR_BY]
    rng = np.random.default_rng(1)
    show = np.setdiff1d(rng.choice(len(Y), N_SHOW, replace=False), nb)
    ctr = (np.percentile(Y, 0.5, 0) + np.percentile(Y, 99.5, 0)) / 2
    VIEWS = {
        "hero": dict(view=np.array([-0.55, -0.62, -0.56]), up=(0, 0, 1), centre=ctr, radius=0.62,
                     r_simulation=0.0024, r_q=0.024, r_nb=(0.0025, 0.0078), r_line=0.0009, region=None, halo=20),
        "zoom": dict(view=np.array([-0.55, -0.62, -0.56]), up=(0, 0, 1), centre=None, radius=None,
                     r_simulation=0.00075, r_q=0.0075, r_nb=(0.0011, 0.0036), r_line=0.00022, region=True, halo=14),
    }
    meta = {"colour_by": COLOR_BY, "cmap": "viridis", "vmin": VMIN, "vmax": VMAX,
            "depth_fade": f"simulations mixed with white by up to {FADE:.0%} with depth along the view",
            "embedding": J["embedding"], "pca_explained_variance_ratio": J["pca_explained_variance_ratio"],
            "views": {}}
    for name, P in VIEWS.items():
        vd = P["view"] / np.linalg.norm(P["view"])
        if P["region"]:
            nbp = Y[nb]
            centre = (nbp.max(0) + nbp.min(0)) / 2 * 0.5 + yq * 0.5
            rad = 1.2 * np.max(np.linalg.norm(np.r_[nbp, yq[None]] - centre, axis=1))
            dist = np.linalg.norm(Y - centre, axis=1)
            idx = np.setdiff1d(np.argsort(dist)[:N_ZOOM + len(nb)], nb)
        else:
            centre, rad = P["centre"], P["radius"]
            idx = show
        pts = Y[idx]
        cols = cmap((val[idx] - VMIN) / (VMAX - VMIN))[:, :3]
        dep = pts @ vd
        lo, hi = np.percentile(dep, [2, 98])
        cols = faded(cols, pts, vd, lo, hi)
        if P["region"]:  # soft spherical vignette of the local library
            rr = np.clip(np.linalg.norm(pts - centre, axis=1) / dist[idx].max(), 0, 1)[:, None]
            cols = cols * (1 - 0.55 * rr ** 2) + 0.55 * rr ** 2
        # layer 1: library simulations
        R = Renderer(size=(3400, 3400), ssaa=2)
        R.add(sphere_cloud(pts, P["r_simulation"], cols))
        R.camera(centre, vd, P["up"], rad)
        cloud = R.shot(None, crop=False)
        # layer 2: query + top-k (own depth buffer, composited on top so it is never buried)
        R = Renderer(size=(3400, 3400), ssaa=2)
        w = W / W.max()
        rn = P["r_nb"][0] + (P["r_nb"][1] - P["r_nb"][0]) * np.sqrt(w)
        ncol = cmap((val[nb] - VMIN) / (VMAX - VMIN))[:, :3]
        R.add(sphere_cloud(Y[nb], rn, ncol, sub=3))
        R.add(sphere_cloud(Y[nb], rn * 1.3, np.repeat(rgb(VERM)[None], len(nb), 0), sub=3, side="back"))
        links = []
        for a, wi in zip(nb, w):  # start just outside the star so the query glyph stays readable
            u = (Y[a] - yq) / np.linalg.norm(Y[a] - yq)
            links.append(tube(np.array([yq + u * P["r_q"] * 1.05, Y[a]]), P["r_line"] * (0.6 + 0.8 * np.sqrt(wi)),
                              seg=10, caps=False))
        V, F, N = merge(links)
        R.add(mesh(V, F, VERM, n=N, opacity=0.7))
        R.add(star(yq, P["r_q"]))
        R.add(star(yq, P["r_q"] * 1.16, color="#7A2E00", side="back"))  # dark outline (inverted hull)
        R.camera(centre, vd, P["up"], rad)
        hi_img = R.shot(None, crop=False)
        out = composite(cloud, hi_img, halo_px=P["halo"])
        for nm, im in (("", out), ("_layer_simulations", cloud), ("_layer_topk", hi_img)):
            im = im.crop(BOX(out)) if True else im
            im.save(f"{OUT}/library_{name}{nm}.png")
        print(name, out.crop(BOX(out)).size)
        meta["views"][name] = {"view_dir_pca": vd.tolist(), "up_pca": list(P["up"]),
                               "centre_pca": np.asarray(centre).tolist(), "radius": float(rad),
                               "n_simulations_drawn": int(len(idx) + len(nb))}
    json.dump(meta, open(f"{OUT}/render_meta.json", "w"), indent=1)
