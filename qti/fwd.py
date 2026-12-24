"""Continuous forward model of the FORCE generator family on the measured
b-tensors (axisymmetric LTE/PTE): up to three Watson-dispersed fibres, each a
stick (Da) + zeppelin (De_par, De_perp) with intra fraction f_in, plus a GM
ball (d_gm) and a free-water ball (d_csf). The stock generator ties
De_par = Da and shares (Da, De_perp) across fibres.

Options (each a candidate missing ingredient, tested by NLLS in decomp.py):
  sm        free De_par (standard model)
  spte      PTE/LTE signal scale (shape-dependent S0 / T2 weighting)
  bpte      PTE b-value scale (b-tensor magnitude error, or a shape-dependent
            effective diffusivity from time-dependent diffusion)
  dpte      free PTE b_delta (b-tensor shape imperfection)
  daperp    intra-axonal radial diffusivity (finite radius / restriction)
  perfib    per-fibre (Da, De_par, De_perp)
  nfib      number of fibres (1-3)

Compartment signal for axisymmetric D (l_par, l_perp, axis n) and axisymmetric
B (b, b_delta, axis g):
  B:D = b l_perp + (l_par - l_perp) b/3 (1 - b_delta + 3 b_delta (n.g)^2)
Watson dispersion by deterministic stratified quadrature (inverse CDF in
cos(theta), 10 x 8 nodes; the NLLS floor in decomp.json used 16 x 12)."""

import numpy as np
from scipy.special import dawsn

import qs

_lam, _vec = np.linalg.eigh(qs.BTENS)
B_VAL = _lam.sum(1)
_prol = np.abs(_lam[:, 0] - _lam[:, 1]) <= np.abs(_lam[:, 1] - _lam[:, 2])
G_AX = np.where(_prol[:, None], _vec[:, :, 2], _vec[:, :, 0])
_bd = np.where(_prol, _lam[:, 2] - (_lam[:, 0] + _lam[:, 1]) / 2,
               _lam[:, 0] - (_lam[:, 1] + _lam[:, 2]) / 2)
B_DELTA = np.where(B_VAL > 1, _bd / np.maximum(B_VAL, 1), 0.0)
PTE = qs.BLOCK == "pte"
KT, KP = 10, 8  # the NLLS floor in decomp.json used 16 x 12 nodes
_TG = np.linspace(0, 1, 513)
_U = (np.arange(KT) + 0.5) / KT
_PHI = 2 * np.pi * ((np.arange(KP)[None, :] + 0.5) / KP + 0.618034 * np.arange(KT)[:, None])


def watson_t(kappa):
    """Stratified |cos theta| nodes of a Watson(kappa) distribution."""
    if kappa < 1e-4:
        return _U.copy()
    s = np.sqrt(kappa)
    F = np.exp(kappa * (_TG**2 - 1)) * dawsn(s * _TG) / dawsn(s)
    return np.interp(_U, F, _TG)


def watson_dirs(mu, kappa):
    mu = mu / np.linalg.norm(mu)
    a = np.array([1.0, 0, 0]) if abs(mu[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(mu, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(mu, e1)
    t = watson_t(kappa)[:, None]
    r = np.sqrt(1 - t**2)
    n = (t[..., None] * mu + r[..., None] * (np.cos(_PHI)[..., None] * e1
                                             + np.sin(_PHI)[..., None] * e2))
    return n.reshape(-1, 3)


def comp(lpar, lperp, c2, b, bd):
    """Watson-averaged axisymmetric compartment, c2 = (n.g)^2 (K, M)."""
    x = b * lperp + (lpar - lperp) * b / 3 * (1 - bd + 3 * bd * c2)
    return np.exp(-x).mean(0)


def sph(th, ph):
    return np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])


FIB = ["th", "ph", "logk", "f_in"]
FIBD = ["Da", "De_par", "De_perp"]
LO = {"logS0": -np.inf, "f_wm": 0, "g_share": 0, "d_gm": 0.1e-3, "d_csf": 1.0e-3, "Da": 0.5e-3,
      "De_perp": 0.02e-3, "De_par": 0.3e-3, "s_pte": 0.8, "b_pte": 0.8, "bd_pte": -0.5,
      "Da_perp": 0.0, "th": -np.inf, "ph": -np.inf, "logk": np.log(0.05), "f_in": 0,
      "w1": 0, "w2": 0}
HI = {"logS0": np.inf, "f_wm": 1, "g_share": 1, "d_gm": 3.0e-3, "d_csf": 6.0e-3, "Da": 3.5e-3,
      "De_perp": 2.5e-3, "De_par": 3.5e-3, "s_pte": 1.2, "b_pte": 1.2, "bd_pte": 0.0,
      "Da_perp": 0.8e-3, "th": np.inf, "ph": np.inf, "logk": np.log(300.0), "f_in": 1,
      "w1": 1, "w2": 1}
DEFAULT_OPTS = dict(sm=False, spte=False, bpte=False, dpte=False, daperp=False, perfib=False,
                    nfib=2)


def layout(sm=False, spte=False, nfib=2, bpte=False, dpte=False, daperp=False, perfib=False):
    names = ["logS0", "f_wm", "g_share", "d_gm", "d_csf"]
    if not perfib:
        names += ["Da", "De_perp"] + (["De_par"] if sm else [])
    names += (["s_pte"] if spte else []) + (["b_pte"] if bpte else []) + \
             (["bd_pte"] if dpte else []) + (["Da_perp"] if daperp else [])
    for i in range(nfib):
        names += [f"{n}{i}" for n in FIB]
        if perfib:
            names += [f"{n}{i}" for n in (FIBD if sm else FIBD[::2])]
    names += [f"w{i}" for i in range(1, nfib)]
    return names


def predict(p, names):
    d = dict(zip(names, p))
    nfib = sum(1 for n in names if n.startswith("f_in"))
    b = np.where(PTE, B_VAL * d.get("b_pte", 1.0), B_VAL)
    bd = np.where(PTE, d.get("bd_pte", -0.5), B_DELTA) if "bd_pte" in d else B_DELTA
    if nfib == 1:
        w = [1.0]
    elif nfib == 2:
        w = [d["w1"], 1 - d["w1"]]
    else:  # stick-breaking
        w = [d["w1"], (1 - d["w1"]) * d["w2"], (1 - d["w1"]) * (1 - d["w2"])]
    wm = 0.0
    for i in range(nfib):
        da = d.get(f"Da{i}", d.get("Da"))
        dpp = d.get(f"De_perp{i}", d.get("De_perp"))
        dep = d.get(f"De_par{i}", d.get("De_par", da))
        c2 = (watson_dirs(sph(d[f"th{i}"], d[f"ph{i}"]), np.exp(d[f"logk{i}"])) @ G_AX.T) ** 2
        fi = d[f"f_in{i}"]
        wm = wm + w[i] * (fi * comp(da, d.get("Da_perp", 0.0), c2, b, bd)
                          + (1 - fi) * comp(dep, dpp, c2, b, bd))
    fwm = d["f_wm"]
    fgm = (1 - fwm) * d["g_share"]
    fcsf = (1 - fwm) * (1 - d["g_share"])
    s = fwm * wm + fgm * np.exp(-b * d["d_gm"]) + fcsf * np.exp(-b * d["d_csf"])
    if "s_pte" in d:
        s = np.where(PTE, s * d["s_pte"], s)
    return np.exp(d["logS0"]) * s


def _base(n):
    for k in FIB + FIBD:
        if n.startswith(k) and n[len(k):].isdigit():
            return k
    return n


def bounds(names):
    return ([LO[_base(n)] for n in names], [HI[_base(n)] for n in names])
