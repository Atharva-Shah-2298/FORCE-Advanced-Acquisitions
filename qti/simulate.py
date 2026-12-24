"""QTI, step 1: simulate the library for tensor-valued encoding.   python qti/simulate.py   (about 5 minutes on 16 cores)

Tissue: DIPY's FORCE simulator draws up to three dispersed fibre populations (intra- and extra-axonal), grey matter and
free water, each a set of diffusion tensors D_i with weights w_i.
Signal: for a measurement with b-tensor B,

    S = sum_i w_i exp(-B:D_i)

The released simulator only knows conventional encoding, so `btensor_signal` below replaces its signal function.
Labels: what DIPY's QTI reports for each noise-free signal, so that FORCE and QTI estimate the same quantity.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from dataset import load_gradients, qti_metrics

OUT = Path(__file__).resolve().parent / "output"
DIFFUSIVITIES = {  # ranges of the paper, mm^2/s
    "wm_d_par_range": (1.5e-3, 3.0e-3),   # along fibres
    "wm_d_perp_range": (0.2e-3, 1.5e-3),  # across fibres
    "gm_d_iso_range": (0.4e-3, 2.0e-3),   # grey matter
    "csf_d": 3.0e-3,                      # free water
}


def simulate_batch(n):
    import dipy.sims._multi_tensor_omp as dipy_signal
    from dipy.sims.force import generate_force_simulations

    gtab, _ = load_gradients()

    def btensor_signal(evals, evecs, fractions, bvals, bvecs):
        evals, evecs = np.asarray(evals, float), np.asarray(evecs, float)
        D = np.einsum("cij,cj,ckj->cik", evecs, evals, evecs)
        return np.exp(-np.einsum("mij,cij->mc", gtab.btens, D, optimize=True)) @ (np.asarray(fractions, float) / 100)

    dipy_signal.multi_tensor = btensor_signal
    sims = generate_force_simulations(gtab, num_simulations=n, num_cpus=1, compute_dti=False, verbose=False,
                                      diffusivity_config=DIFFUSIVITIES)
    signals = np.array(sims["signals"], dtype=np.float32)
    labels = {m: np.where(np.isfinite(v), v, 0) for m, v in qti_metrics(gtab, signals).items()}
    return {"signals": signals, "num_fibers": np.array(sims["num_fibers"]), **labels}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atoms", type=int, default=500_000)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    load_gradients()  # download once, before the parallel part
    t, batch = time.time(), 2000
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        parts = list(pool.map(simulate_batch, [batch] * max(1, args.atoms // batch)))
    library = {k: np.concatenate([p[k] for p in parts]).astype(np.float32) for k in parts[0]}
    np.savez(OUT / "library.npz", **library)
    print(f"QTI library: {len(library['signals'])} atoms x {library['signals'].shape[1]} measurements in "
          f"{time.time() - t:.0f} s -> {OUT / 'library.npz'}")
