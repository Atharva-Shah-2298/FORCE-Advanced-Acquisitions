"""IVIM, optional: recompute the reference fits stored in ivim/data/reference.npz (about 5 minutes on 12 cores).

DIPY's variable projection (IvimModelVP) with default settings.   python ivim/reference.py
"""
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from dipy.core.gradients import gradient_table
from dipy.data import get_fnames
from dipy.io.gradients import read_bvals_bvecs
from dipy.reconst.ivim import IvimModelVP

HERE = Path(__file__).resolve().parent


def fit(job):
    warnings.filterwarnings("ignore")
    bvals, bvecs, signals, seed = job
    np.random.seed(seed)  # the fit starts from a random search
    model = IvimModelVP(gradient_table(bvals, bvecs=bvecs, b0_threshold=0))
    return np.array([model.fit(s).model_params for s in signals])  # S0, f, D*, D


def fit_all(bvals, bvecs, signals):
    n = os.cpu_count() or 1
    chunks = np.array_split(np.asarray(signals, float), max(n, len(signals) // 500))
    with ProcessPoolExecutor(n) as pool:
        return np.concatenate(list(pool.map(fit, [(bvals, bvecs, c, 1000 + i) for i, c in enumerate(chunks)])))


if __name__ == "__main__":
    fdata, fbval, fbvec = get_fnames(name="ivim")
    bvals, bvecs = read_bvals_bvecs(str(fbval), str(fbvec))
    test = np.load(HERE / "output" / "test_voxels.npz")
    mask = np.load(HERE / "data" / "reference.npz")["slice_mask"]
    data = np.asarray(nib.load(fdata).dataobj[:, :, 33], dtype=np.float32)
    out = {"slice_mask": mask, "slice": fit_all(bvals, bvecs, data[mask])}
    for snr in (20, 50):
        out[f"snr{snr}"] = fit_all(bvals, bvecs, test[f"signals_snr{snr}"])
    np.savez_compressed(HERE / "output" / "reference.npz", **out)
    print(f"-> {HERE / 'output' / 'reference.npz'} (compare.py uses it from now on)")
