"""Match data to any simulated library with DIPY's FORCE engine.

This is the only FORCE code the examples need. DIPY does the matching (k most similar library signals, softmax
weights); this file only tells it which parameters the library carries.
"""
import numpy as np
from dipy.core.gradients import gradient_table
from dipy.reconst.force import FORCEFit, FORCEModel, compute_microstructure_uncertainty_ambiguity


def match(signals, params, data, k=50, beta=2000.0, chunk=20_000):
    """Estimate parameters of `data` (voxels x measurements).

    signals : simulated library (atoms x measurements), same measurement order as `data`
    params : dict, parameter name -> value of every atom
    Returns a dict with the posterior mean `name` and its interquartile range `name_iqr`.
    """
    names = list(params)
    keys = names + [f"{n}_iqr" for n in names]

    class Model(FORCEModel):
        _fit_class = type("Fit", (FORCEFit,), {n: property(lambda self, n=n: self._params[n]) for n in keys})

        @staticmethod
        def _posterior_params_batched(neighbors, W, d, lib_idx):
            out = {"predicted_signal": np.einsum("ij,ijk->ik", W, d["signals"][neighbors]).astype(np.float32)}
            for n in names:
                v = d[n][neighbors]
                out[n] = np.sum(W * v, axis=1).astype(np.float32)
                out[f"{n}_iqr"] = compute_microstructure_uncertainty_ambiguity(v, W, 1.0)[0]
            return out

    signals = np.ascontiguousarray(signals, dtype=np.float32)
    n_meas = signals.shape[1]
    # DIPY asks for a gradient table; the matching itself uses only the library
    gtab = gradient_table(np.r_[0, np.full(n_meas - 1, 1000.0)], bvecs=np.r_[[[0, 0, 0]], np.tile([1.0, 0, 0], (n_meas - 1, 1))])
    library = {"signals": signals, **{n: np.asarray(v, dtype=np.float32) for n, v in params.items()}}
    model = Model(gtab, simulations=library, n_neighbors=k, use_posterior=True, posterior_beta=beta)
    fits = [model.fit(np.ascontiguousarray(data[s:s + chunk], dtype=np.float32)) for s in range(0, len(data), chunk)]
    return {n: np.concatenate([np.atleast_1d(getattr(f, n)) for f in fits]) for n in keys}
