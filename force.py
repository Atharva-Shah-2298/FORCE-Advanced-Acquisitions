"""FORCE matching for any simulated library. Used by every match.py in this repository.

For each voxel, DIPY finds the k library signals most similar to the measured signal (cosine similarity; exact top-k
search, pruned with a low-rank bound) and turns the similarities into weights (softmax, sharpness beta). An estimate is the weighted mean of the parameter over those k
simulations; its uncertainty is the weighted interquartile range (IQR).

`dipy` here is the installed DIPY package (https://dipy.org), not a folder of this repository.
"""
import numpy as np
from dipy.core.gradients import gradient_table
from dipy.reconst.force import (FORCEFit, FORCEModel, compute_microstructure_uncertainty_ambiguity,
                                posterior_mean_signal)


def match(library, data, k=50, beta=2000.0, chunk=20_000):
    """Estimate the parameters of every voxel.

    library : dict with "signals" (simulations x measurements) and one array per parameter (simulations). Optional "num_fibers":
        DIPY then subtracts 1e-5 per fibre from the similarity.
    data : array (voxels x measurements), measurements in the order of library["signals"]
    Returns a dict: "<parameter>" (estimate) and "<parameter>_iqr" (uncertainty), one value per voxel.
    """
    names = [n for n in library if n not in ("signals", "num_fibers")]

    class LibraryFit(FORCEFit):
        pass

    class LibraryModel(FORCEModel):
        _fit_class = LibraryFit

        @staticmethod
        def _posterior_params_batched(neighbors, W, d, lib_idx):
            # neighbors, W : (voxels x k) index and weight of the matched simulations
            out = {"predicted_signal": posterior_mean_signal(d["signals"], W, neighbors)}
            for n in names:
                values = d[n][neighbors]
                out[n] = np.sum(W * values, axis=1).astype(np.float32)
                out[f"{n}_iqr"] = compute_microstructure_uncertainty_ambiguity(values, W, 1.0)[0]
            return out

    results = names + [f"{n}_iqr" for n in names]
    for n in results:
        setattr(LibraryFit, n, property(lambda self, n=n: self._params[n]))

    simulations = {n: np.ascontiguousarray(v, dtype=np.float32) for n, v in library.items()}
    n_meas = simulations["signals"].shape[1]
    # DIPY requires a gradient table; the matching uses only the library signals
    gtab = gradient_table(np.r_[0, np.full(n_meas - 1, 1000.0)],
                          bvecs=np.r_[[[0, 0, 0]], np.tile([1.0, 0, 0], (n_meas - 1, 1))])
    model = LibraryModel(gtab, simulations=simulations, n_neighbors=k, use_posterior=True, posterior_beta=beta)
    fits = [model.fit(np.ascontiguousarray(data[s:s + chunk], dtype=np.float32)) for s in range(0, len(data), chunk)]
    return {n: np.concatenate([np.atleast_1d(getattr(f, n)) for f in fits]) for n in results}


def report(rows):
    """Print reproduced values next to the paper's. rows: (name, reproduced, paper, tolerance)."""
    print(f"{'':44s}{'reproduced':>11s}{'paper':>8s}")
    ok = True
    for name, value, paper, tol in rows:
        good = abs(value - paper) <= tol
        ok &= good
        print(f"{name:44s}{value:11.2f}{paper:8.2f}  {'OK' if good else 'DIFFERENT'}")
    return ok
