"""Shared rendering kit for the FORCE Brief Communication 3D assets (FURY 2 / pygfx, offscreen wgpu).

One lighting rig, one material recipe and one palette for every asset:
- lights are defined in CAMERA space (key upper-left-front, fill right, rim behind) and re-placed
  for every camera, so every view of every asset is lit identically;
- Phong, low specular (#2a2a2a, shininess 24): soft, slightly glossy, no harsh highlights;
- transparent background, SSAA (render at ssaa x, box-downsample premultiplied RGBA), tight crop.
"""
import numpy as np
import pygfx as gfx
from fury import window
from PIL import Image
from skimage import measure
from scipy import ndimage as ndi

PAL = {
    "axon": "#8FB8DE", "soma": "#E7A6C9", "ecs": "#BFE3D0", "blood": "#E46C6C",
    "membrane": "#D4D4D4", "force": "#D55E00", "ref": "#8C8C8C", "glass": "#A9B0B8",
}
SPEC, SHINE = "#2a2a2a", 24.0


def rgb(h, a=None):
    h = h.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return np.array(c + ([a] if a is not None else []), np.float32)


def srgb2lin(c):
    c = np.asarray(c, np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def shade(h, f):
    """f<0 darken, f>0 lighten (mix with white)."""
    c = rgb(h)
    return c * (1 + f) if f < 0 else c + (1 - c) * f


# ------------------------------------------------------------------ geometry
def icosphere(n=3):
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t],
                  [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4],
                  [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8],
                  [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    for _ in range(n):
        cache, vl, nf = {}, list(v), []

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = (vl[a] + vl[b]) / 2
                vl.append(m / np.linalg.norm(m))
                cache[k] = len(vl) - 1
            return cache[k]
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        v, f = np.array(vl), np.array(nf)
    return v, f


def frames(path):
    """Parallel-transport frames along a polyline."""
    t = np.gradient(path, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    a = np.array([0, 0, 1.0]) if abs(t[0, 2]) < 0.9 else np.array([1.0, 0, 0])
    n = np.cross(t[0], a)
    n /= np.linalg.norm(n)
    N = [n]
    for i in range(1, len(t)):
        n = n - np.dot(n, t[i]) * t[i]
        n /= np.linalg.norm(n)
        N.append(n)
    N = np.array(N)
    return t, N, np.cross(t, N)


def tube(path, r, seg=24, caps=True):
    """Tube mesh along path (M,3); r scalar or (M,). Returns v, f, n."""
    path = np.asarray(path, float)
    M = len(path)
    r = np.broadcast_to(np.asarray(r, float), (M,))
    t, N, B = frames(path)
    th = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    ring = np.cos(th)[None, :, None] * N[:, None] + np.sin(th)[None, :, None] * B[:, None]
    v = (path[:, None] + r[:, None, None] * ring).reshape(-1, 3)
    n = ring.reshape(-1, 3)
    i, j = np.meshgrid(np.arange(M - 1), np.arange(seg), indexing="ij")
    a, b = i * seg + j, i * seg + (j + 1) % seg
    c, d = a + seg, b + seg
    f = np.concatenate([np.stack([a, c, b], -1).reshape(-1, 3), np.stack([b, c, d], -1).reshape(-1, 3)])
    if caps:
        vv, ff, nn = [v], [f], [n]
        off = len(v)
        for end, sgn in ((0, -1), (M - 1, 1)):
            ring_v = path[end] + r[end] * ring[end]
            cen = path[end]
            vv += [ring_v, cen[None]]
            nn += [np.repeat(sgn * t[end][None], seg, 0), sgn * t[end][None]]
            k = np.arange(seg)
            tri = np.stack([off + k, off + (k + 1) % seg, np.full(seg, off + seg)], -1)
            ff.append(tri if sgn > 0 else tri[:, [1, 0, 2]])
            off += seg + 1
        v, f, n = np.concatenate(vv), np.concatenate(ff), np.concatenate(nn)
    return v, f, n


def merge(parts):
    vs, fs, ns, off = [], [], [], 0
    for v, f, n in parts:
        vs.append(v)
        fs.append(f + off)
        ns.append(n)
        off += len(v)
    return np.concatenate(vs), np.concatenate(fs), np.concatenate(ns)


def vertex_normals(v, f):
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def taubin(v, f, it=30, lam=0.5, mu=-0.53):
    nb = [[] for _ in range(len(v))]
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    import scipy.sparse as sp
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                      shape=(len(v), len(v))).tocsr()
    deg = np.asarray(A.sum(1)).ravel()[:, None]
    v = v.copy()
    for _ in range(it):
        for w in (lam, mu):
            v = v + w * (A @ v / deg - v)
    return v


def surface_from_mask(mask, affine=None, sigma=1.5, level=0.5, step=1, smooth=20, pad=4):
    m = np.pad(mask.astype(np.float32), pad)
    m = ndi.gaussian_filter(m, sigma)
    v, f, _, _ = measure.marching_cubes(m, level, step_size=step)
    v -= pad
    if smooth:
        v = taubin(v, f, smooth)
    if affine is not None:
        v = v @ affine[:3, :3].T + affine[:3, 3]
    f = f[:, [0, 2, 1]] if affine is not None and np.linalg.det(affine[:3, :3]) < 0 else f
    return v.astype(np.float32), f.astype(np.int32)


# ------------------------------------------------------------------ objects
def mesh(v, f, color="#cccccc", n=None, opacity=1.0, vcolors=None, spec=SPEC, shine=SHINE,
         alpha_mode=None, side=None, flat=False):
    n = vertex_normals(v, f) if n is None else n
    kw = dict(positions=np.ascontiguousarray(v, np.float32), indices=np.ascontiguousarray(f, np.int32),
              normals=np.ascontiguousarray(n, np.float32))
    if side is None:
        side = "both" if (opacity >= 1 and alpha_mode in (None, "solid")) else "front"
    mkw = dict(specular=spec, shininess=shine, side=side, flat_shading=flat)
    if vcolors is not None:
        vc = np.asarray(vcolors, np.float32)
        if vc.shape[1] == 3:
            vc = np.c_[vc, np.ones(len(vc), np.float32)]
        vc = vc.copy()
        vc[:, :3] = srgb2lin(vc[:, :3])  # vertex colours are read as linear; uniforms as sRGB
        kw["colors"] = np.ascontiguousarray(vc)
        mkw["color_mode"] = "vertex"
    else:
        mkw["color"] = tuple(rgb(color)) if isinstance(color, str) else tuple(color)
    if alpha_mode is None:
        alpha_mode = "solid" if (opacity >= 1 and vcolors is None) else "blend"
    mat = gfx.MeshPhongMaterial(opacity=opacity, alpha_mode=alpha_mode, **mkw)
    if alpha_mode not in ("solid",):
        mat.depth_write = False
    return gfx.Mesh(gfx.Geometry(**kw), mat)


def spheres(centers, radii, colors, opacity=1.0, sub=3, alpha_mode=None):
    """Instanced icospheres; colors (N,3)/(N,4) or one hex."""
    centers = np.atleast_2d(np.asarray(centers, float))
    N = len(centers)
    radii = np.broadcast_to(np.asarray(radii, float), (N,))
    v, f = icosphere(sub)
    if isinstance(colors, str):
        colors = np.repeat(rgb(colors)[None], N, 0)
    colors = np.asarray(colors, np.float32)
    parts = [(v * r + c, f, v) for c, r in zip(centers, radii)]
    V, F, Nn = merge(parts)
    VC = np.repeat(colors, len(v), 0)
    return mesh(V, F, n=Nn, vcolors=VC, opacity=opacity, alpha_mode=alpha_mode or ("solid" if opacity >= 1 and VC.shape[1] == 3 else "blend"))


def fresnel_alpha(n, view_dir, a0=0.04, a1=0.55, p=2.5):
    """Silhouette-weighted opacity for glass shells (computed per fixed camera)."""
    c = np.abs(n @ (np.asarray(view_dir, float) / np.linalg.norm(view_dir)))
    return (a0 + (a1 - a0) * (1 - c) ** p).astype(np.float32)


class Glass:
    """Glass shell whose per-vertex alpha is refreshed for each view."""

    def __init__(self, v, f, color=PAL["glass"], a0=0.03, a1=0.5, p=2.5, tint=None):
        self.v, self.f = v, f
        self.n = vertex_normals(v, f)
        self.col = rgb(color)
        self.a = (a0, a1, p)
        self.mesh = mesh(v, f, n=self.n, vcolors=np.c_[np.repeat(self.col[None], len(v), 0), np.full(len(v), a1)],
                         alpha_mode="blend", spec="#1a1a1a", shine=16, side="both")

    def update(self, view_dir):
        a = fresnel_alpha(self.n, view_dir, *self.a)
        c = self.mesh.geometry.colors.data
        c[:, 3] = a
        self.mesh.geometry.colors.update_full()


# ------------------------------------------------------------------ renderer
LIGHTS_CAM = [  # (camera-space direction the light comes FROM: x right, y up, z toward viewer), intensity
    ((-0.55, 0.65, 0.75), 4.6),   # key
    ((0.75, -0.10, 0.55), 1.6),  # fill
    ((0.10, 0.35, -1.0), 1.3),   # rim
]
AMBIENT = 1.45


class Renderer:
    def __init__(self, size=(1600, 1600), ssaa=2, fov=30):
        self.size, self.ssaa = size, ssaa
        self.scene = window.Scene(background=(1, 1, 1, 0))
        self.sm = window.ShowManager(scene=self.scene, size=size, window_type="offscreen",
                                     pixel_ratio=ssaa, camera_light=False)
        self.cam = self.sm.screens[0].camera
        self.cam.fov = fov
        self.scene.add(gfx.AmbientLight(intensity=AMBIENT))
        self.lights = []
        for _, I in LIGHTS_CAM:
            L = gfx.DirectionalLight(intensity=I)
            self.scene.add(L)
            self.scene.add(L.target)
            self.lights.append(L)
        self.glass = []

    def add(self, *objs):
        for o in objs:
            if isinstance(o, Glass):
                self.glass.append(o)
                o = o.mesh
            self.scene.add(o)

    def camera(self, center, view_dir, up, radius, scale=1.0):
        """view_dir: direction the camera LOOKS (from eye to center)."""
        self._cam_args = (center, view_dir, up, radius, scale)
        center = np.asarray(center, float)
        vd = np.asarray(view_dir, float)
        vd /= np.linalg.norm(vd)
        self.cam.show_object((*center, float(radius)), view_dir=tuple(vd), up=tuple(up), scale=scale)
        z = -vd
        x = np.cross(np.asarray(up, float), z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        for L, (d, _) in zip(self.lights, LIGHTS_CAM):
            w = d[0] * x + d[1] * y + d[2] * z
            w /= np.linalg.norm(w)
            L.local.position = tuple(center + w * 1000.0)
            L.target.local.position = tuple(center)
        for g in self.glass:
            g.update(vd)
        self.view_dir = vd

    def shot(self, fname=None, crop=True, margin=0.02, min_long=None):
        # FURY re-frames the camera on the scene bounding sphere at the first (resize) draw:
        # draw once, then re-apply our camera so framing is exactly what was requested
        self.sm.render()
        self.sm.window.draw()
        c, vd, up, r, sc = self._cam_args
        self.cam.show_object((*np.asarray(c, float), float(r)), view_dir=tuple(np.asarray(vd, float) / np.linalg.norm(vd)),
                             up=tuple(up), scale=sc)
        self.sm.render()
        self.sm.window.draw()
        a = np.asarray(self.sm.snapshot(), np.float32) / 255.0
        s = self.ssaa
        H, W = a.shape[0] // s * s, a.shape[1] // s * s
        a = a[:H, :W]
        al = a[..., 3:4]
        pm = np.concatenate([a[..., :3] * al, al], -1)
        pm = pm.reshape(H // s, s, W // s, s, 4).mean((1, 3))
        out = np.zeros_like(pm)
        out[..., 3] = pm[..., 3]
        nz = pm[..., 3] > 1e-6
        out[nz, :3] = pm[nz, :3] / pm[nz, 3:4]
        if crop:
            ys, xs = np.nonzero(out[..., 3] > 2 / 255)
            m = int(margin * max(out.shape[:2]))
            y0, y1 = max(ys.min() - m, 0), min(ys.max() + m + 1, out.shape[0])
            x0, x1 = max(xs.min() - m, 0), min(xs.max() + m + 1, out.shape[1])
            touches = (ys.min() == 0, xs.min() == 0, ys.max() == out.shape[0] - 1, xs.max() == out.shape[1] - 1)
            if any(touches):
                print("WARNING: content touches frame edge", fname, touches)
            out = out[y0:y1, x0:x1]
        img = Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA")
        if fname:
            img.save(fname)
            print("saved", fname, img.size)
        return img
