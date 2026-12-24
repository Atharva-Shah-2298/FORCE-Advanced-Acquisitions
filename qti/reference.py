"""QTI, optional: recompute the reference stored in qti/data/reference.npz (about 1 minute).

QTI+ : DIPY's QTI with positivity constraints (SDPdc).   python qti/reference.py
"""
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from dataset import METRICS, load_gradients, load_slice, qti_metrics

HERE = Path(__file__).resolve().parent


def fit(signals):
    return qti_metrics(load_gradients()[0], signals, "SDPdc", cvxpy_solver="CLARABEL")


if __name__ == "__main__":
    data, mask = load_slice()
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        parts = list(pool.map(fit, np.array_split(data[mask], 4 * os.cpu_count())))
    (HERE / "output").mkdir(exist_ok=True)
    np.savez_compressed(HERE / "output" / "reference.npz", **{m: np.concatenate([p[m] for p in parts]) for m in METRICS})
    print(f"-> {HERE / 'output' / 'reference.npz'} (compare.py uses it from now on)")
