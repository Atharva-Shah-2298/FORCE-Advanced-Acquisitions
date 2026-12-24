"""Ex vivo brains: DIPY's FORCE as shipped, with only the diffusivity ranges changed.

Fixed tissue diffuses more slowly, so the in vivo library does not describe it. Simulated ex vivo voxels with known
truth are fitted with both libraries (mouse ranges of the paper, 2 shells, SNR 50).
"""
import os

import numpy as np
from dipy.core.gradients import gradient_table
from dipy.reconst.force import FORCEModel

EX_VIVO = {"wm_d_par_range": (0.3e-3, 0.9e-3), "wm_d_perp_range": (0.05e-3, 0.30e-3),
           "gm_d_iso_range": (0.25e-3, 0.40e-3), "csf_d": 2.0e-3}  # mm^2/s


def main(atoms=20_000, voxels=1000):
    rng = np.random.default_rng(0)
    dirs = rng.normal(size=(90, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    gtab = gradient_table(np.r_[0, np.full(30, 2000.0), np.full(60, 4000.0)], bvecs=np.r_[[[0, 0, 0]], dirs])

    def library(config, n):
        model = FORCEModel(gtab, n_neighbors=50, use_posterior=True, posterior_beta=2000.0)
        model.generate(num_simulations=n, num_cpus=max(1, (os.cpu_count() or 2) - 1), diffusivity_config=config,
                       use_cache=False, verbose=False)
        return model

    truth = library(EX_VIVO, voxels).simulations
    clean = np.asarray(truth["signals"], dtype=np.float32)
    data = clean + clean[:, :1] / 50 * rng.normal(size=clean.shape).astype(np.float32)
    error = {}
    for name, config in (("ex vivo", EX_VIVO), ("in vivo", None)):
        fit = library(config, atoms).fit(data)
        error[name] = float(np.median(np.abs(fit.md / np.asarray(truth["md"]) - 1)) * 100)
        print(f"Ex vivo voxels, {name} library: median MD error {error[name]:.1f} %")
    return error["ex vivo"] < 10 and error["ex vivo"] < error["in vivo"]


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
