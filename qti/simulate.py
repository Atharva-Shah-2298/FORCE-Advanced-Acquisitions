"""QTI, step 1: simulate the library for tensor-valued encoding.   python qti/simulate.py

DIPY's FORCE simulator draws up to three dispersed fibre populations (intra- and extra-axonal), grey matter and free
water, each a set of diffusion tensors D_i with weights w_i. For a measurement with b-tensor B the signal is

    S = sum_i w_i exp(-B:D_i)

The b-tensors are in the gradient table (gtab.btens). DIPY tabulates the fibre signals once as Chebyshev series in the
diffusivity, so that each simulation is a table look-up (dipy.sims.force.fiber_signal_table).
Labels: what DIPY's QTI reports for each noise-free signal, so that FORCE and QTI estimate the same quantity.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from dipy.sims.force import generate_force_simulations  # from the installed DIPY package

from dataset import load_gradients, qti_metrics

OUT = Path(__file__).resolve().parent / "output"
DIFFUSIVITIES = {  # ranges of the paper, mm^2/s
    "wm_d_par_range": (1.5e-3, 3.0e-3),   # along fibres
    "wm_d_perp_range": (0.2e-3, 1.5e-3),  # across fibres
    "gm_d_iso_range": (0.4e-3, 2.0e-3),   # grey matter
    "csf_d": 3.0e-3,                      # free water
}


def labels(signals):
    return {m: np.where(np.isfinite(v), v, 0) for m, v in qti_metrics(load_gradients()[0], signals).items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulations", type=int, default=500_000)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    gtab, _ = load_gradients()
    t = time.time()
    sims = generate_force_simulations(gtab, num_simulations=args.simulations, num_cpus=os.cpu_count(), seed=1, compute_dti=False,
                                      diffusivity_config=DIFFUSIVITIES, verbose=False)
    library = {k: np.array(sims[k], dtype=np.float32) for k in ("signals", "num_fibers")}
    print(f"QTI: {args.simulations} simulations x {len(gtab.bvals)} measurements simulated in {time.time() - t:.0f} s", flush=True)
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        parts = list(pool.map(labels, np.array_split(library["signals"], 4 * os.cpu_count())))
    for m in parts[0]:
        library[m] = np.concatenate([p[m] for p in parts]).astype(np.float32)
    np.savez(OUT / "library.npz", **library)
    print(f"QTI library with labels: {time.time() - t:.0f} s -> {OUT / 'library.npz'}")
