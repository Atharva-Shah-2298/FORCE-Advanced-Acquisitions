"""B. glyphs: one 3D tile per forward-model family (same camera, lights, materials, scale).

Outputs (out/glyphs/): btensor.png, exchange.png, soma.png, perfusion.png, voxel.png
(square, transparent, identical crop window so all tiles share one scale).
"""
import os
import sys

import numpy as np

from rcommon import PAL, Renderer, icosphere, merge, mesh, rgb, shade, spheres, tube

OUT = ""  # PUT PATH HERE: folder for the images and arrays written by this script
os.makedirs(OUT, exist_ok=True)
SIZE = 2800
VIEW = np.array([-1.0, 1.55, -0.85])  # camera looks from front-right-above (z up)
VIEW /= np.linalg.norm(VIEW)
UP = (0, 0, 1)
RADIUS = 1.85  # identical framing radius for every tile
RIGHT = np.cross(VIEW, UP)
RIGHT /= np.linalg.norm(RIGHT)
TOWARD = -VIEW  # toward the viewer
SLATE = "#4A4F57"


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def rot_to(a, b):
    """Rotation matrix taking unit vector a to unit vector b."""
    a, b = unit(a), unit(b)
    v, c = np.cross(a, b), np.dot(a, b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else -np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1 / (1 + c))


def ellipsoid(center, semi, axis, color, sub=5, **kw):
    v, f = icosphere(sub)
    R = rot_to([0, 0, 1], axis)
    S = np.diag(semi)
    V = v @ S @ R.T + center
    N = v @ np.linalg.inv(S) @ R.T
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    return mesh(V, f, color, n=N, **kw)


def cone(base, tip, r, seg=32):
    axis = tip - base
    h = np.linalg.norm(axis)
    R = rot_to([0, 0, 1], axis)
    th = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    ring = np.c_[r * np.cos(th), r * np.sin(th), np.zeros(seg)]
    slope = r / h
    nr = np.c_[np.cos(th), np.sin(th), np.full(seg, slope)]
    nr /= np.linalg.norm(nr, axis=1, keepdims=True)
    v = np.r_[ring, np.repeat([[0, 0, h]], seg, 0), ring, [[0, 0, 0]]]
    n = np.r_[nr, nr, np.repeat([[0, 0, -1.0]], seg + 1, 0)]
    k = np.arange(seg)
    f = np.r_[np.c_[k, (k + 1) % seg, seg + k], np.c_[2 * seg + (k + 1) % seg, 2 * seg + k, np.full(seg, 3 * seg)]]
    return v @ R.T + base, f, n @ R.T


def arc_arrow(p0, p1, bulge, r=0.022, head=0.085):
    """Curved arrow p0 -> p1, bowed by vector `bulge`. Returns merged (v,f,n)."""
    t = np.linspace(0, 1, 60)[:, None]
    c = (p0 + p1) / 2 + bulge
    pts = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * c + t ** 2 * p1
    d = unit(pts[-1] - pts[-4])
    # shaft stops where the head starts
    L = np.cumsum(np.r_[0, np.linalg.norm(np.diff(pts, axis=0), axis=1)])
    keep = L <= L[-1] - head * 0.9
    shaft = tube(pts[keep], r, seg=16)
    hd = cone(pts[keep][-1], pts[keep][-1] + d * head * 1.6, head * 0.62)
    return merge([shaft, hd])


def single_layer_translucent(vfn, color, opacity):
    """Depth pre-pass + one blended pass: a union of overlapping tubes reads as ONE translucent
    surface (no darker bands where branches overlap)."""
    v, f, n = vfn
    pre = mesh(v, f, color, n=n, opacity=0.004, alpha_mode="blend")
    pre.material.depth_write = True
    pre.material.render_queue = 2600
    col = mesh(v, f, color, n=n, opacity=opacity, alpha_mode="blend")
    col.material.depth_compare = "<="
    col.material.render_queue = 2700
    return pre, col


def wiggle(p0, p1, amp, n=80, rng=None, freq=1.0):
    t = np.linspace(0, 1, n)[:, None]
    base = p0 + t * (p1 - p0)
    d = unit(p1 - p0)
    a = unit(np.cross(d, [0.3, 0.5, 0.8]))
    b = np.cross(d, a)
    ph = rng.uniform(0, 2 * np.pi, 2)
    return base + amp * (np.sin(2 * np.pi * freq * t + ph[0]) * a + np.sin(2 * np.pi * freq * 0.7 * t + ph[1]) * b)


# ---------------------------------------------------------------- tiles
def tile_btensor(R):
    blues = ["#4F7FAF", "#79A6D2", "#A9C8E6"]
    xs = (-1.22, 0.0, 1.22)
    up = np.array([0, 0, 1.0])
    # linear: prolate stick tilted 25 deg in the screen plane
    ax_lin = unit(np.cos(np.radians(25)) * up + np.sin(np.radians(25)) * RIGHT)
    R.add(ellipsoid(RIGHT * xs[0], (0.17, 0.17, 0.68), ax_lin, blues[0]))
    # planar: oblate disc, normal tilted toward the viewer so it reads as a disc
    n_pl = unit(0.9 * up + 0.45 * TOWARD - 0.25 * RIGHT)
    R.add(ellipsoid(RIGHT * xs[1], (0.56, 0.56, 0.12), n_pl, blues[1]))
    # spherical
    R.add(ellipsoid(RIGHT * xs[2], (0.42, 0.42, 0.42), up, blues[2]))


def tile_exchange(R):
    rng = np.random.default_rng(3)
    ax = unit(RIGHT + 0.75 * TOWARD + 0.2 * np.array([0, 0, 1.0]))
    e1 = unit(np.cross(ax, [0, 0, 1.0]))
    e2 = np.cross(ax, e1)
    rad, L = 0.21, 1.25
    hexc = [(0, 0)] + [(0.5 * np.cos(a), 0.5 * np.sin(a)) for a in np.radians(np.arange(0, 360, 60) + 30)]
    centers = [a * e1 + b * e2 for a, b in hexc]
    # extracellular medium: soft mint envelope
    # water: inside neurites (dark blue) and outside (teal)
    pin, pout = [], []
    for c in centers:
        for _ in range(4):
            s = rng.uniform(-L * 0.9, L * 0.9)
            rr, th = rad * 0.6 * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
            pin.append(c + s * ax + rr * (np.cos(th) * e1 + np.sin(th) * e2))
    while len(pout) < 38:
        s = rng.uniform(-L * 0.95, L * 0.95)
        rr, th = rng.uniform(0, 0.8), rng.uniform(0, 2 * np.pi)
        p = s * ax + rr * (np.cos(th) * e1 + np.sin(th) * e2)
        if min(np.linalg.norm(p - s * ax - c) for c in centers) > rad + 0.06:
            pout.append(p)
    R.add(spheres(pin, 0.045, "#2F5F8F", sub=3))
    R.add(spheres(pout, 0.045, "#3E9C78", sub=3))
    # exchange arrows across the membrane of outer neurites (in and out)
    arrows = []
    for k, (ci, s, sgn) in enumerate(((1, -0.55, 1), (3, 0.35, -1), (5, 0.7, 1), (2, -0.15, -1))):
        c = centers[ci]
        out = unit(c)
        pin_ = c + s * ax + out * rad * 0.35
        pout_ = c + s * ax + out * (rad + 0.42)
        a, b = (pin_, pout_) if sgn > 0 else (pout_, pin_)
        arrows.append(arc_arrow(a, b, 0.16 * ax * (1 if k % 2 else -1), r=0.03, head=0.11))
    R.add(mesh(*merge(arrows)[:2], SLATE, n=merge(arrows)[2]))
    # neurites: translucent cylinders (one mesh each so they sort)
    for c in centers:
        v, f, n = tube(np.array([c - L * ax, c + L * ax]), rad, seg=48)
        R.add(mesh(v, f, PAL["axon"], n=n, opacity=0.5))


def tile_soma(R):
    rng = np.random.default_rng(7)
    B = np.c_[RIGHT, unit(np.cross([0, 0, 1.0], RIGHT)), [0, 0, 1.0]].T
    somas = np.array([[-0.7, -0.1, 0.35], [0.65, 0.25, 0.4], [0.05, -0.3, -0.5]]) @ B
    radii = [0.28, 0.25, 0.23]
    parts = []
    for c, r in zip(somas, radii):
        dirs = unit(rng.normal(size=3))
        for k in range(6):
            d = unit(rng.normal(size=3))
            ln = rng.uniform(0.55, 0.9)
            t = np.linspace(0, 1, 60)[:, None]
            bend = unit(np.cross(d, rng.normal(size=3))) * rng.uniform(0.06, 0.16)
            p0 = c + d * r * 0.8
            path = p0 + t * d * ln + np.sin(np.pi * t) * bend
            parts.append(tube(path, 0.055 * (1 - 0.7 * t[:, 0]) + 0.012, seg=16))
    # isotropic neurite sticks, kept clear of the somas
    k = 0
    while k < 5:
        d = unit(rng.normal(size=3))
        o = rng.uniform(-0.9, 0.9, 3) * [1, 1, 0.8]
        o -= np.dot(o, d) * d
        pts = o + np.linspace(-1.05, 1.05, 30)[:, None] * d
        if np.min(np.linalg.norm(pts[:, None] - somas[None], axis=2)) < 0.4:
            continue
        parts.append(tube(pts, 0.03, seg=16))
        k += 1
    R.add(mesh(*merge(parts)[:2], PAL["axon"], n=merge(parts)[2]))
    R.add(spheres(somas, radii, PAL["soma"], sub=5))


def tile_perfusion(R):
    rng = np.random.default_rng(11)
    segs = []  # (path, r0, r1)

    def grow(p, d, r, depth):
        ln = 0.75 * 0.72 ** (3 - depth) if depth < 3 else 0.75
        ln = [1.15, 0.8, 0.58, 0.44][3 - depth]
        side = unit(np.cross(d, rng.normal(size=3)))
        t = np.linspace(0, 1, 40)[:, None]
        p1 = p + d * ln
        path = p + t * (p1 - p) + np.sin(np.pi * t) * side * 0.06
        segs.append((path, r, r * 0.8))
        if depth == 0:
            return
        for s in (-1, 1):
            nd = unit(d + s * 0.85 * unit(np.cross(d, side + 0.3 * rng.normal(size=3))))
            grow(path[-1], nd, r * 0.78, depth - 1)

    grow(np.array([-1.6, 0.25, -0.3]) @ np.c_[RIGHT, unit(np.cross([0, 0, 1.0], RIGHT)), [0, 0, 1.0]].T,
         unit(RIGHT + 0.1 * np.array([0, 0, 1.0])), 0.18, 3)
    rbc_c, rbc_a = [], []
    vessel = merge([tube(p, np.linspace(r0, r1, len(p)), seg=40, caps=False) for p, r0, r1 in segs])
    R.add(*single_layer_translucent(vessel, PAL["blood"], 0.5))
    for path, r0, r1 in segs:
        L = len(path)
        for i in rng.choice(np.arange(5, L - 5), size=max(2, int(L / 12)), replace=False):
            d = unit(path[min(i + 1, L - 1)] - path[i - 1])
            rbc_c.append(path[i])
            rbc_a.append(unit(d + 0.5 * rng.normal(size=3)))
    # red blood cells: small biconcave-ish discs (flattened ellipsoids), darker red, opaque
    rr = min(r1 for _, _, r1 in segs) * 0.75
    for c, a in zip(rbc_c, rbc_a):
        R.add(ellipsoid(c, (rr, rr, rr * 0.38), a, "#B63A3A", sub=3))
    # tissue cells next to the vessels
    cells = []
    allp = np.concatenate([p for p, _, _ in segs])
    for _ in range(400):
        c = rng.uniform(-1.5, 1.5, 3) * [1, 1, 0.7]
        dmin = np.min(np.linalg.norm(allp - c, axis=1))
        if 0.46 < dmin < 0.62 and all(np.linalg.norm(c - q) > 0.6 for q in cells):
            cells.append(c)
        if len(cells) == 5:
            break
    R.add(spheres(cells, 0.085, PAL["soma"], sub=4))  # nuclei
    R.add(spheres(cells, 0.23, PAL["membrane"], opacity=0.55, sub=5))  # cell bodies


def box_clip(o, d, h=1.0):
    """Parameter interval where o + t d lies inside the cube [-h, h]^3."""
    t0, t1 = -np.inf, np.inf
    for k in range(3):
        if abs(d[k]) < 1e-12:
            continue
        a, b = (-h - o[k]) / d[k], (h - o[k]) / d[k]
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
    return t0, t1


def tile_voxel(R):
    rng = np.random.default_rng(5)
    h = 1.05
    # cube: thin edges + very faint faces
    corners = np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)])
    edges = [(a, b) for a in range(8) for b in range(a + 1, 8) if np.sum(corners[a] != corners[b]) == 1]
    ep = [tube(np.array([corners[a], corners[b]]), 0.011, seg=12) for a, b in edges]
    R.add(mesh(*merge(ep)[:2], "#8A8F96", n=merge(ep)[2]))
    R.add(spheres(corners, 0.011, "#8A8F96", sub=2))
    from rcommon import icosphere as _ico  # noqa
    bv = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]]) * h
    quads = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [0, 4, 7, 3]]
    for q in quads:
        f = np.array([[q[0], q[1], q[2]], [q[0], q[2], q[3]]])
        nrm = np.cross(bv[q[1]] - bv[q[0]], bv[q[2]] - bv[q[0]])
        R.add(mesh(bv, f, "#EEF0F3", n=np.repeat(unit(nrm)[None], 8, 0), opacity=0.07, side="both"))
    # two crossing bundles (60 deg), slightly undulating, clipped to the cube
    zz = np.array([0, 0, 1.0])
    bundles = [(unit(0.95 * RIGHT + 0.15 * zz + 0.25 * TOWARD), 0.12 * TOWARD + 0.05 * zz, PAL["axon"]),
               (unit(-0.45 * RIGHT + 0.85 * zz - 0.2 * TOWARD), -0.14 * TOWARD - 0.1 * RIGHT, "#5F8FC0")]
    for d, off, col in bundles:
        a = unit(np.cross(d, [0, 0, 1.0]))
        b = np.cross(d, a)
        parts = []
        for k in range(14):
            u, w = rng.normal(0, 0.2), rng.normal(0, 0.14)
            o = off + u * a + w * b + rng.normal(0, 0.03, 3)
            dd = unit(d + rng.normal(0, 0.05, 3))
            t0, t1 = box_clip(o, dd, h - 0.02)
            if not np.isfinite(t0) or t1 - t0 < 0.5:
                continue
            path = wiggle(o + t0 * dd, o + t1 * dd, 0.015, rng=rng)
            t0b, t1b = box_clip(o, dd, h - 0.035)
            parts.append(tube(path, 0.031, seg=14))
        R.add(mesh(*merge(parts)[:2], col, n=merge(parts)[2]))
    # somas in one corner region, free water in another
    somas = np.array([0.5 * RIGHT + 0.55 * zz + 0.3 * TOWARD, 0.3 * RIGHT + 0.62 * zz + 0.45 * TOWARD, 0.62 * RIGHT + 0.4 * zz + 0.45 * TOWARD])
    R.add(spheres(somas, [0.15, 0.12, 0.11], PAL["soma"], sub=4))
    fwc = -0.52 * RIGHT - 0.52 * zz + 0.1 * TOWARD
    R.add(ellipsoid(fwc, (0.34, 0.3, 0.24), unit([0.3, -0.2, 1]), PAL["ecs"], opacity=0.8))
    fw = rng.normal(size=(12, 3)) * [0.13, 0.11, 0.09] + fwc
    R.add(spheres(fw, 0.03, "#3E9C78", sub=2))


TILES = {"btensor": tile_btensor, "exchange": tile_exchange, "soma": tile_soma,
         "perfusion": tile_perfusion, "voxel": tile_voxel}

if __name__ == "__main__":
    names = sys.argv[1:] or list(TILES)
    imgs = {}
    for name in names:
        R = Renderer(size=(SIZE, SIZE), ssaa=2)
        TILES[name](R)
        R.camera((0, 0, 0), VIEW, UP, RADIUS)
        imgs[name] = R.shot(None, crop=False)
        R.sm.window.close() if hasattr(R.sm.window, "close") else None
    # one common square crop (union of content) -> identical scale across tiles
    al = [np.asarray(im)[..., 3] > 2 for im in imgs.values()]
    ys, xs = np.nonzero(np.any(al, 0))
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    half = max(ys.max() - ys.min(), xs.max() - xs.min()) / 2 * 1.04
    box = tuple(int(round(v)) for v in (cx - half, cy - half, cx + half, cy + half))
    for name, im in imgs.items():
        im.crop(box).save(f"{OUT}/{name}.png")
        print(name, box, im.crop(box).size)
