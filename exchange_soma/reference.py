"""Grey-matter models, optional: recompute the reference fits stored in exchange_soma/data (about 1 hour on 12 cores).

Nonlinear least squares of graymatter_swissknife with its default settings: grid search, then L-BFGS-B.
    python exchange_soma/reference.py [models]
"""
import argparse
import os
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"  # the toolbox runs one process per core

import numpy as np  # noqa: E402
from graymatter_swissknife.models.find_model import find_model  # noqa: E402
from graymatter_swissknife.models.parameters.acq_parameters import AcquisitionParameters  # noqa: E402
from graymatter_swissknife.nls.gridsearch import find_nls_initialization  # noqa: E402
from graymatter_swissknife.nls.nls import nls_parallel  # noqa: E402

from models import MODELS, PROTOCOLS  # noqa: E402

HERE = Path(__file__).resolve().parent


def fit(name, signals, sigma=None):
    """sigma None: noiseless model (real-valued data). Otherwise the toolbox's Rician-mean model."""
    protocol, ranges, _ = MODELS[name]
    p = PROTOCOLS[protocol]
    model = find_model(name.capitalize() + ("" if sigma is None else "RiceMean"))
    acq = AcquisitionParameters(p["b"], p["Delta"], small_delta=p["delta"])
    noise, n = np.zeros(len(signals)) if sigma is None else np.asarray(sigma, float), len(signals)
    np.random.seed(0)
    start = find_nls_initialization(signals, noise, n, acq, model, model.param_lim, model.grid_search_nb_points)
    est, _ = nls_parallel(signals, n, model, acq, nls_param_lim=model.param_lim, max_nls_verif=1, initial_gt=start,
                          n_cores=os.cpu_count())
    return est[:, :len(ranges)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=list(MODELS), help=" ".join(MODELS))
    for name in ap.parse_args().models:
        rician = PROTOCOLS[MODELS[name][0]]["rician"]
        test, data = np.load(HERE / "output" / f"{name}_test_voxels.npz"), np.load(HERE / "data" / f"slice_{MODELS[name][0]}.npz")
        out = {f"snr{s}": fit(name, test[f"signals_snr{s}"], np.full(len(test["x"]), 1 / s) if rician else None) for s in (50, 20)}
        out["slice"] = fit(name, data["signals"].astype(float), data["sigma"] if rician else None)
        np.savez_compressed(HERE / "output" / f"{name}_reference.npz", **out)
        print(f"-> {HERE / 'output' / (name + '_reference.npz')} (compare.py uses it from now on)", flush=True)
