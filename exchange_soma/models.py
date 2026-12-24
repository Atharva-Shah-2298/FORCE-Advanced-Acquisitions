"""NEXI, SMEX, SANDIX and SANDI: protocols, parameter ranges and signal equations.

The signal equations are those of graymatter_swissknife (pip package of the models' authors); every one gives the
direction-averaged signal of each shell. Units: ms, um^2/ms, um.
  t_ex exchange time, Di / De diffusivity inside / outside neurites, f fraction inside cells,
  rs soma radius, fs share of f that is soma (f_soma = f fs)
"""
import os
from multiprocessing import Pool

import numpy as np
from graymatter_swissknife.models.find_model import find_model
from graymatter_swissknife.models.noise.rice_mean import rice_mean  # noqa: F401  (used by match.py)
from graymatter_swissknife.models.parameters.acq_parameters import AcquisitionParameters

PROTOCOLS = {
    # OpenNeuro ds008771, Connectome 2.0: real-valued data, so Gaussian noise
    "ds008771": dict(b=np.array([1, 2.5, 5, 7.35, 1, 2.5, 5, 7.5, 10, 1, 2.5, 5, 7.5, 10, 12.5]),
                     Delta=np.array([12, 12, 15, 20, 27, 27, 27, 27, 27, 45, 45, 45, 45, 45, 45], float), delta=5.0,
                     directions=np.array([20, 30, 32, 34, 20, 30, 32, 34, 44, 20, 30, 32, 34, 44, 64]),
                     n_b0={12.0: 3, 15.0: 2, 20.0: 2, 27.0: 3, 45.0: 3}, rician=False),
    # Connectome Diffusion Microstructure Dataset, Delta = 19 ms shells: magnitude data, so Rician noise
    "cdmd": dict(b=np.array([0.05, 0.35, 0.8, 1.5, 2.4, 3.45, 4.75, 6.0]), Delta=np.full(8, 19.0), delta=8.0,
                 directions=np.array([32, 32, 32, 32, 64, 64, 64, 64]), n_b0={19.0: 50}, rician=True),
}
_NEXI = dict(t_ex=(1, 150), Di=(0.1, 3.5), De=(0.1, 3.5), f=(0.1, 0.9))
_SOMA = dict(Di=(0.1, 3.5), De=(0.1, 3.5), f=(0.05, 0.95), rs=(1, 30), fs=(0.05, 0.5))
MODELS = {  # name: protocol, parameter ranges (the toolbox's fitting limits), number of test voxels
    "nexi": ("ds008771", _NEXI, 2000),
    "smex": ("ds008771", _NEXI, 1500),
    "sandix": ("ds008771", dict(t_ex=(1, 150), **_SOMA), 400),
    "sandi": ("cdmd", _SOMA, 2000),
}


def sample_parameters(name, n, rng):
    """Uniform within the ranges (t_ex log-uniform), keeping Di > De as the toolbox does."""
    ranges, kept = MODELS[name][1], []
    while sum(map(len, kept)) < n:
        x = np.stack([np.exp(rng.uniform(np.log(lo), np.log(hi), 2 * n)) if p == "t_ex" else rng.uniform(lo, hi, 2 * n)
                      for p, (lo, hi) in ranges.items()], axis=1)
        i, e = list(ranges).index("Di"), list(ranges).index("De")
        kept.append(x[x[:, i] > x[:, e]])
    return np.concatenate(kept)[:n]


def _signals(job):
    name, x = job
    protocol = PROTOCOLS[MODELS[name][0]]
    model = find_model(name.capitalize())
    acq = AcquisitionParameters(protocol["b"], protocol["Delta"], small_delta=protocol["delta"])
    return np.array([model.get_signal(row, acq) for row in x])


def simulate_signals(name, x):
    """Noise-free signal of every parameter set (rows of x), on all CPU cores."""
    chunks = np.array_split(x, max(1, len(x) // 2000))
    with Pool(os.cpu_count()) as pool:
        return np.concatenate(pool.map(_signals, [(name, c) for c in chunks]))


def parameters(name, x):
    """Columns of x as a dict, plus the soma fraction."""
    out = {p: x[:, i] for i, p in enumerate(MODELS[name][1])}
    if "fs" in out:
        out["f_soma"] = out["f"] * out["fs"]
    return out


def with_b0(signals):
    return np.column_stack([np.ones(len(signals)), signals])
