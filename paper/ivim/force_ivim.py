"""IVIM through DIPY's FORCE engine (dipy.reconst.force.FORCEModel).

FORCE's matching core (L2-normalised library, Cython BLAS inner-product
top-k search, softmax posterior over the k neighbours, raw-dict multi-voxel
assembly) is model-agnostic; only the simulator and the parameter read-out
are WM/GM/CSF specific. This module supplies an IVIM simulation library and
overrides the two read-out hooks; FORCEModel.fit is used unchanged.

Because matching is on cosine similarity, S0 drops out and is recovered by
least squares against the matched (S0 = 1) library signal.
"""

import numpy as np
from dipy.reconst.force import FORCEFit, FORCEModel, posterior_mean_signal

# defaults (mm^2/s); the paper passes the ranges of ivim_physio_f02.py
X_BOUNDS = ((3e-3, 0.5), (1e-4, 3e-2))  # D*, D
F_BOUNDS = (0.0, 1.0)

IVIM_KEYS = ("f", "D_star", "D")


def generate_ivim_library(bvals, n, *, f_bounds=F_BOUNDS, x_bounds=X_BOUNDS,
                          seed=0):
    """Forward-simulate n noise-free IVIM signals (S0 = 1).

    Priors: f ~ U(f_bounds), D* ~ logU(x_bounds[0]), D ~ logU(x_bounds[1]),
    relabelled so that D* >= D (swap D*<->D and f<->1-f), i.e. the same
    identifiable parameter box the VarPro fit searches.
    """
    rng = np.random.default_rng(seed)
    f = rng.uniform(*f_bounds, n)
    ds = np.exp(rng.uniform(*np.log(x_bounds[0]), n))
    d = np.exp(rng.uniform(*np.log(x_bounds[1]), n))
    swap = ds < d
    ds[swap], d[swap] = d[swap], ds[swap]
    f[swap] = 1 - f[swap]
    keep = (f >= f_bounds[0]) & (f <= f_bounds[1])
    f, ds, d = f[keep], ds[keep], d[keep]
    b = np.asarray(bvals, float)
    sig = f[:, None] * np.exp(-np.outer(ds, b)) + (1 - f)[:, None] * np.exp(
        -np.outer(d, b))
    return {"signals": sig.astype(np.float32), "f": f.astype(np.float32),
            "D_star": ds.astype(np.float32), "D": d.astype(np.float32)}


class IvimFORCEFit(FORCEFit):
    @property
    def perfusion_fraction(self):
        return self._params["f"]

    @property
    def D_star(self):
        return self._params["D_star"]

    @property
    def D(self):
        return self._params["D"]


class IvimFORCEModel(FORCEModel):
    """FORCEModel whose library parameters are IVIM (f, D*, D)."""

    _fit_class = IvimFORCEFit

    @staticmethod
    def _fetch_params_batched(lib_idx, d):
        p = {k: d[k][lib_idx].astype(np.float32) for k in IVIM_KEYS}
        p["predicted_signal"] = d["signals"][lib_idx].astype(np.float32)
        return p

    @staticmethod
    def _posterior_params_batched(neighbors, W, d, lib_idx):
        p = {k: np.sum(W * d[k][neighbors], axis=1).astype(np.float32)
             for k in IVIM_KEYS}
        p["predicted_signal"] = posterior_mean_signal(d["signals"], W, neighbors)
        return p


def force_params(model, data2d):
    """Run FORCEModel.fit on (N, n_b) data; return (N, 4) [S0, f, D*, D]."""
    data2d = np.asarray(data2d, np.float32)
    mvf = model.fit(data2d[:, None, :], mask=np.ones((len(data2d), 1), bool))
    fits = mvf.fit_array[:, 0]
    out = np.zeros((len(data2d), 4))
    pred = np.stack([ft._params["predicted_signal"] for ft in fits])
    for j, k in enumerate(IVIM_KEYS, start=1):
        out[:, j] = [ft._params[k] for ft in fits]
    out[:, 0] = np.einsum("ij,ij->i", data2d, pred) / np.einsum(
        "ij,ij->i", pred, pred)
    return out
