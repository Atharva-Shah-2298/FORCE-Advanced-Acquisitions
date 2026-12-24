"""Forward-model schematics for Fig. 1a: the geometry each kernel assumes, in mm on an 18 x 10.8 mm cell.

QTI    b-tensor encoding: linear, planar and spherical b-tensors with the q-space path q(t) that gives each
       (magic-angle spinning of q, flattened by an affine transform; Westin et al. 2016, Figs. 3 and 4)
NEXI   water inside neurites (D_i) and outside (D_e), exchanging with time t_ex
SANDI  spheres of radius R_s (cell bodies) and randomly oriented sticks (neurites)
IVIM   voxel with a randomly oriented capillary network (blood, D*) and tissue water (D)
Water paths are simulated random walks confined to the drawn compartment (fixed seeds).
"""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, Polygon, Rectangle

CW, CH = 18.0, 10.8
PT = 72 / 25.4  # points per mm
INK, FILL, EDGE = "#4D4D4D", "#E8EEF4", "#5B7083"
INTRA, EXTRA, BLOOD, BLOOD_D = "#1F5FA8", "#2A8F6B", "#E3A6A0", "#B3261E"
QPATH = "#7B3F98"
FS = 5.5


def path(ax, xy, c, lw=0.45, z=4, **kw):
    ax.add_line(Line2D(xy[:, 0], xy[:, 1], color=c, lw=lw, solid_capstyle="round", solid_joinstyle="round",
                       zorder=z, **kw))


def dot(ax, xy, c, d=0.55, z=6):
    ax.add_patch(Circle(xy, d / 2, fc=c, ec="none", zorder=z))


def label(ax, x, y, s, c=INK, ha="center"):
    ax.text(x, y, s, fontsize=FS, color=c, ha=ha, va="center", zorder=8)


def walk(start, inside, n, step, seed, aniso=(1.0, 1.0)):
    """Random walk of n steps; steps leaving the compartment are rejected."""
    rng = np.random.default_rng(seed)
    p = [np.array(start, float)]
    while len(p) < n:
        q = p[-1] + step * np.array(aniso) * rng.standard_normal(2)
        if inside(q):
            p.append(q)
    return np.array(p)


def ellipsoid(ax, c, a, b, tilt, squash):
    """Ellipsoid outline with latitude and longitude lines (orthographic view)."""
    ax.add_patch(Ellipse(c, 2 * a, 2 * b, angle=tilt, fc=FILL, ec=EDGE, lw=0.6, zorder=2))
    t = np.linspace(0, 2 * np.pi, 90)
    co, si = np.cos(np.radians(tilt)), np.sin(np.radians(tilt))
    curves = [(a * np.cos(t), b * k * np.sin(t)) for k in (0.0, 0.5)]  # longitudes
    curves += [(a * h + a * squash * np.sqrt(1 - h * h) * np.cos(t), b * np.sqrt(1 - h * h) * np.sin(t))
               for h in (-0.55, 0.0, 0.55)]  # latitudes
    for u, v in curves:
        path(ax, np.stack([c[0] + co * u - si * v, c[1] + si * u + co * v], 1), EDGE, lw=0.25, z=3)


def qmas(n=600, ramp=0.16):
    """q(t) of magic-angle spinning: |q| ramps up, holds and ramps down while q turns once about z.

    The turning rate follows |q|^2, so B = integral of q q^T dt is isotropic (checked below).
    """
    t = np.linspace(0, 1, n)
    m = np.sin(np.pi / 2 * np.clip(np.minimum(t, 1 - t) / ramp, 0, 1))
    c = np.cumsum(m**2)
    psi, zeta = 2 * np.pi * (c - c[0]) / (c[-1] - c[0]), np.arccos(1 / np.sqrt(3))
    q = m[:, None] * np.stack([np.sin(zeta) * np.cos(psi), np.sin(zeta) * np.sin(psi), np.full(n, np.cos(zeta))], 1)
    ev = np.linalg.eigvalsh(q.T @ q)
    assert ev[0] / ev[2] > 0.98, ev
    return q


def project(p, c, tilt, view, az=0.0):
    """Orthographic view of points p (n, 3): sine of the elevation = view, then a roll by tilt (degrees)."""
    a, r = np.radians(az), np.radians(tilt)
    x, d = p[:, 0] * np.cos(a) - p[:, 1] * np.sin(a), p[:, 0] * np.sin(a) + p[:, 1] * np.cos(a)
    y = -p[:, 2] * np.sqrt(1 - view**2) + d * view  # page y points down
    return np.stack([c[0] + np.cos(r) * x - np.sin(r) * y, c[1] + np.sin(r) * x + np.cos(r) * y], 1)


def qpath(ax, xy, head):
    """q(t) with a dot at q = 0 and an arrowhead at sample head."""
    path(ax, xy, QPATH, lw=0.65, z=5)
    dot(ax, xy[0], QPATH, 0.65)
    d = xy[head + 3] - xy[head - 3]
    d /= np.linalg.norm(d)
    nrm = np.array([-d[1], d[0]])
    ax.add_patch(Polygon([xy[head] + 0.7 * d, xy[head] - 0.4 * d + 0.47 * nrm, xy[head] - 0.4 * d - 0.47 * nrm],
                         fc=QPATH, ec="none", zorder=7))


def btensor(ax):
    q = qmas()
    t = np.linspace(0, 2 * np.pi, 120)
    ring = np.stack([np.cos(t), np.sin(t), 0 * t], 1)
    # linear: q runs out and back along one axis
    c, tilt = (2.5, 5.4), 22
    ellipsoid(ax, c, 4.7, 0.95, tilt - 90, 0.08)
    qpath(ax, project(np.array([[0, 0, v] for v in np.linspace(0, 4.1, 60)]), c, tilt, 0.0), 53)
    # planar: thin disc seen obliquely; q loops in its plane
    c, R, tilt, view = (8.35, 5.6), 3.2, -16, 0.48
    rim = np.array([0, 0, 0.45])
    low, top = (project(R * ring - k * rim, c, tilt, view) for k in (1, 0))
    for xy in (low, top):
        ax.add_patch(Polygon(xy, fc=FILL, ec=EDGE, lw=0.6, zorder=2, joinstyle="round"))
    path(ax, project(0.5 * R * ring, c, tilt, view), EDGE, lw=0.25, z=3)
    for k in range(3):
        a = np.pi * (k + 0.5) / 3
        v = R * np.array([[np.cos(a), np.sin(a), 0]])
        path(ax, project(np.concatenate([-v, v]), c, tilt, view), EDGE, lw=0.25, z=3)
    p = q * [1, 1, 0]
    qpath(ax, project(0.82 * R * p / np.linalg.norm(p, axis=1).max(), c, tilt, view, az=60), 330)
    # spherical: q spins at the magic angle
    c, R, tilt, view = (15.0, 5.4), 2.8, -16, 0.38
    ellipsoid(ax, c, R, R, tilt - 90, view)
    qpath(ax, project(R * q, c, tilt, view, az=60), 330)
    label(ax, 8.2, 1.7, "q(t)", QPATH)


def exchange(ax):
    tubes, r = (2.0, 8.6), 1.45
    for y in tubes:
        ax.add_patch(Rectangle((0.8, y - r), 16.4, 2 * r, fc=FILL, ec="none", zorder=1))
        for s in (-r, r):
            path(ax, np.array([[0.8, y + s], [17.2, y + s]]), EDGE, lw=0.6, z=2)
        for x in (0.8, 17.2):
            ax.add_patch(Ellipse((x, y), 0.8, 2 * r, fc="white" if x < 1 else FILL, ec=EDGE, lw=0.6, zorder=2.5))
    m = 0.15
    in_mid = lambda q: abs(q[1] - 8.6) < r - m and 1.8 < q[0] < 9.4
    out = lambda q: 2.0 + r + m < q[1] < 8.6 - r - m and 8.6 < q[0] < 13.6
    a = walk((2.6, 8.6), in_mid, 90, 0.42, 5, (1.6, 0.8))
    a = a[: np.argmax(a[:, 0]) + 1]                      # up to its farthest point, where it leaves
    b = walk((a[-1][0] + 0.2, 6.2), out, 70, 0.34, 2)
    path(ax, a, INTRA)
    path(ax, np.stack([a[-1], b[0]]), INK, lw=0.7, z=5)  # membrane crossing
    path(ax, b, EXTRA)
    dot(ax, a[0], INTRA)
    dot(ax, b[-1], EXTRA)
    label(ax, 12.0, 8.6, "D$_i$", INTRA)
    label(ax, 15.2, 5.3, "D$_e$", EXTRA)
    label(ax, 6.9, 5.5, "t$_{ex}$")


def soma(ax):
    c, R = np.array([4.9, 5.4]), 4.1
    ax.add_patch(Circle(c, R, fc=FILL, ec=EDGE, lw=0.6, zorder=2))
    w = walk(c + [-1.6, 1.2], lambda q: np.hypot(*(q - c)) < R - 0.3 and not (q[1] < 5.9 and q[0] > 4.3), 170, 0.50, 3)
    path(ax, w, INTRA)
    dot(ax, w[-1], INTRA)
    e = c + R * np.array([np.cos(-0.5), np.sin(-0.5)])
    path(ax, np.stack([c, e]), INK, lw=0.6, z=5)
    dot(ax, c, INK, 0.45)
    label(ax, 5.7, 3.0, "R$_s$")
    o = np.array([13.8, 5.4])  # sticks of every orientation, seen in projection
    rng = np.random.default_rng(4)
    for k in range(9):
        az, pol = np.pi * (k + 0.5 * rng.random()) / 9, np.arccos(rng.uniform(-0.75, 0.75))
        v = 4.1 * np.sin(pol) * np.array([np.cos(az), np.sin(az)])
        path(ax, np.stack([o - v, o + v]), EDGE, lw=0.6, z=2)


def perfusion(ax):
    x0, y0, w, h = 0.6, 0.3, 16.8, 10.2
    rng = np.random.default_rng(11)
    s = 2.7  # honeycomb edge, mm: every junction joins three capillaries
    nodes, edges = {}, []
    for i in range(-2, 9):
        for j in range(-2, 7):
            cx, cy = x0 + i * s * np.sqrt(3) + (j % 2) * s * np.sqrt(3) / 2, y0 + 1.5 * s * j
            ring = [(cx + s * np.sin(k * np.pi / 3), cy + s * np.cos(k * np.pi / 3)) for k in range(6)]
            keys = [(round(px, 2), round(py, 2)) for px, py in ring]
            for k in keys:
                nodes.setdefault(k, np.array(k) + rng.uniform(-0.7, 0.7, 2))
            edges += [tuple(sorted((keys[k], keys[(k + 1) % 6]))) for k in range(6)]
    edges = sorted(set(edges))
    box = Rectangle((x0, y0), w, h, fc="white", ec=INK, lw=0.6, zorder=1)
    ax.add_patch(box)
    for lw, c, z in ((1.75, BLOOD_D, 2), (1.15, BLOOD, 2.1)):
        for a, b in edges:
            ln = Line2D(*np.stack([nodes[a], nodes[b]]).T, color=c, lw=lw, solid_capstyle="round", zorder=z)
            ax.add_line(ln)
            ln.set_clip_path(box)
    for a, b in edges:  # flow down one pressure gradient, so every junction has inflow and outflow
        p, q = sorted((nodes[a], nodes[b]), key=lambda v: v[0] + 0.35 * v[1])
        m, d = (p + q) / 2, (q - p) / np.linalg.norm(q - p)
        if np.linalg.norm(q - p) < 1.3 or not (x0 + 0.8 < m[0] < x0 + w - 0.8 and y0 + 0.8 < m[1] < y0 + h - 0.8):
            continue
        nrm = np.array([-d[1], d[0]])
        ax.add_patch(Polygon([m + 0.5 * d, m - 0.3 * d + 0.36 * nrm, m - 0.3 * d - 0.36 * nrm], fc=BLOOD_D,
                             ec="none", zorder=3))
    seg = np.concatenate([nodes[a] + np.linspace(0, 1, 12)[:, None] * (nodes[b] - nodes[a]) for a, b in edges])
    gx, gy = np.meshgrid(np.arange(x0 + 2, x0 + w - 2, 0.2), np.arange(y0 + 2, y0 + h - 2, 0.2))
    g = np.stack([gx.ravel(), gy.ravel()], 1)
    clear = np.array([np.hypot(*(seg - q).T).min() for q in g])
    tissue = g[np.argmax(clear)]  # widest tissue gap: the water path and its label
    blood = g[np.argmax(np.where(np.hypot(*(g - tissue).T) > 4.0, clear, 0))]  # next gap: the D* label
    free = lambda q: np.hypot(*(seg - q).T).min() > 0.6 and q[0] < tissue[0] + 0.1
    t = walk(tissue - [0.8, 0], free, 110, 0.28, 1)
    path(ax, t, INTRA, z=5)
    dot(ax, t[-1], INTRA)
    label(ax, tissue[0] + 1.1, tissue[1], "D", INTRA)
    label(ax, *blood, "D*", BLOOD_D)


ICONS = {"btensor": btensor, "exchange": exchange, "soma": soma, "perfusion": perfusion}


def draw(ax, name):
    ax.set_xlim(-0.2, CW + 0.2)
    ax.set_ylim(CH, 0)
    ax.set_axis_off()
    ICONS[name](ax)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    import nmstyle

    nmstyle.apply()
    fig = plt.figure(figsize=(40 / 25.4, 26 / 25.4))
    for k, n in enumerate(ICONS):
        draw(fig.add_axes([(k % 2) * 0.5 + 0.02, 0.55 - (k // 2) * 0.5, (CW + 0.4) / 40, CH / 26]), n)
    fig.savefig("out/_icons.png", dpi=800, facecolor="white")
