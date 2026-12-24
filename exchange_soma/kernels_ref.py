"""Powder-averaged exchange kernels (units: b ms/um^2, D um^2/ms, t ms, R um).

NEXI (Jelescu 2022, narrow-pulse Karger, t = Delta - delta/3; convention of the
graymatter_swissknife NEXI toolbox: r_ie = (1-f)/t_ex, r_ei = f/t_ex, so
1/t_ex = r_ie + r_ei), SM (t_ex -> inf), soma sphere (Murday-Cotts GPD) and
SANDIX-NPA = f_s * sphere + (1-f_s) * NEXI(f_n/(1-f_s)).
"""
import numpy as np

# Connectome 2.0 ds006181 protocol (preprocessed): delta = 6 ms, Delta 13/30 ms.
SMALL_DELTA = 6.0
SHELLS = [  # (Delta ms, b s/mm^2, ndirs)
    (13, 50, 32), (13, 350, 32), (13, 800, 32), (13, 1500, 32),
    (13, 2401, 64), (13, 3450, 64), (13, 4750, 64), (13, 6000, 64),
    (30, 200, 32), (30, 950, 32), (30, 2300, 32), (30, 4250, 64),
    (30, 6750, 64), (30, 9850, 64), (30, 13500, 64), (30, 17800, 64),
]
N_B0 = {13: 42, 30: 54}


def protocol(bmax=None, bmin=None):
    """Return (Delta, b[ms/um^2], ndirs) arrays for the used shells."""
    sh = [s for s in SHELLS
          if (bmax is None or s[1] <= bmax) and (bmin is None or s[1] >= bmin)]
    D = np.array([s[0] for s in sh], float)
    b = np.array([s[1] for s in sh], float) / 1000.0
    n = np.array([s[2] for s in sh], int)
    return D, b, n


def gauss_legendre_01(n=64):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


_X, _W = gauss_legendre_01(64)


def nexi(tex, Di, De, f, b, t, x=_X, w=_W):
    """Powder-averaged NEXI signal.

    Parameters are (N,) arrays; b, t are (M,) arrays. Returns (N, M).
    """
    tex, Di, De, f = (np.asarray(a, float)[:, None, None] for a in (tex, Di, De, f))
    bb = b[None, :, None]
    x2 = (x * x)[None, None, :]
    r = (t[None, :, None]) / tex
    D1 = Di * bb * x2
    D2 = De * bb
    disc = np.sqrt((r * (1 - 2 * f) + D1 - D2) ** 2 + 4 * r * r * f * (1 - f))
    s = 0.5 * (r + D1 + D2)
    lp, lm = s + 0.5 * disc, s - 0.5 * disc
    pp = (f * D1 + (1 - f) * D2 - lm) / disc
    S = pp * np.exp(-lp) + (1 - pp) * np.exp(-lm)
    return S @ w


def sm_noex(Di, De, f, b, x=_X, w=_W):
    """Spherical-mean standard model without exchange: stick + isotropic ball."""
    Di, De, f = (np.asarray(a, float)[:, None] for a in (Di, De, f))
    stick = np.exp(-Di[..., None] * b[None, :, None] * (x * x)[None, None, :]) @ w
    return f * stick + (1 - f) * np.exp(-De * b[None, :])


def stick_sm_analytic(Di, b):
    """sqrt(pi/(4 b Di)) erf(sqrt(b Di)) (exact stick spherical mean)."""
    from scipy.special import erf
    z = np.sqrt(np.outer(Di, b))
    return np.sqrt(np.pi) / 2 * erf(z) / z


# Roots mu_m of j1'(mu) = 0 for the sphere (Murday-Cotts).
def _sphere_roots(n=60):
    from scipy.optimize import brentq
    from scipy.special import spherical_jn
    g = lambda m: spherical_jn(1, m, derivative=True)
    grid = np.linspace(0.5, 400, 40000)
    v = g(grid)
    roots = [brentq(g, grid[i], grid[i + 1])
             for i in range(len(grid) - 1) if v[i] * v[i + 1] < 0]
    return np.array(roots[:n])


MU = _sphere_roots(60)


def sphere_gpd(R, b, Delta, delta=SMALL_DELTA, Ds=3.0):
    """Murday-Cotts GPD signal of a reflecting sphere. R (N,), b/Delta (M,)."""
    R = np.asarray(R, float)[:, None, None]
    a2 = (MU[None, None, :] / R) ** 2          # alpha_m^2
    Dl, dl = Delta[None, :, None], delta
    g2 = (b / (dl ** 2 * (Delta - dl / 3.0)))[None, :]  # (gamma G)^2
    aD = a2 * Ds
    num = (2 * dl / aD
           - (2 + np.exp(-aD * (Dl - dl)) - 2 * np.exp(-aD * dl)
              - 2 * np.exp(-aD * Dl) + np.exp(-aD * (Dl + dl))) / aD ** 2)
    coef = 2.0 / (a2 * (a2 * R ** 2 - 2.0))
    lnE = -g2 * np.sum(coef * num, axis=-1)
    return np.exp(lnE)


def sandix(tex, Di, De, fn, fs, Rs, b, Delta, delta=SMALL_DELTA, Ds=3.0):
    """SANDIX with narrow-pulse NEXI core (Olesen 2022 structure).

    fn, fs: absolute neurite and soma signal fractions; extra = 1 - fn - fs.
    Exchange is between neurites and extra-cellular water only.
    """
    fn, fs = np.asarray(fn, float), np.asarray(fs, float)
    t = Delta - delta / 3.0
    ftil = fn / (1.0 - fs)
    core = nexi(tex, Di, De, ftil, b, t)
    sph = sphere_gpd(Rs, b, Delta, delta, Ds)
    return fs[:, None] * sph + (1 - fs[:, None]) * core


def chunked(fun, n, chunk, *arrays):
    out = []
    for s in range(0, n, chunk):
        out.append(fun(*[a[s:s + chunk] for a in arrays]))
    return np.concatenate(out, 0)
