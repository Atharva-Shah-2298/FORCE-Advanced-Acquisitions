"""FORCE fit (stock DIPY FORCEModel, posterior mode, k=50, beta=2000) with ex vivo priors.

Memory-safe: the brain mask is processed in voxel chunks (one Ray pool, 12 workers x 1
BLAS thread); maps and FORCE peaks (force_peaks) of each chunk are scattered into volumes
and the per-voxel FORCEFit objects are dropped before the next chunk.
"""
import gc
import json
import os
import sys

import nibabel as nib
import numpy as np

from dipy.core.gradients import gradient_table
from dipy.direction.peaks import PeaksAndMetrics, _pam_from_attrs
from dipy.io.peaks import save_pam
from dipy.reconst.force import FORCEModel, force_peaks
from dipy.sims.force import default_sphere

from common import Timer, p, update_json

N_WORKERS = 12
CHUNK = 300_000
MAPS = ["fa", "md", "rd", "wm_fraction", "gm_fraction", "csf_fraction", "num_fibers",
        "dispersion", "nd", "ufa_voxel", "uncertainty", "ambiguity", "entropy",
        "uncertainty_nd", "uncertainty_dispersion", "uncertainty_fa",
        "uncertainty_wm_fraction", "uncertainty_csf_fraction",
        "ambiguity_nd", "ambiguity_dispersion"]


def main(sp):
    import ray

    prep = p(sp, "prep")
    out = p(sp, "force")
    os.makedirs(out, exist_ok=True)
    info = json.load(open(f"{prep}/prep_info.json"))
    priors = {k: tuple(v) if isinstance(v, list) else v for k, v in info["priors_used"].items()}

    t = Timer()
    img = nib.load(f"{prep}/dwi.nii")
    affine = img.affine
    data = np.asarray(img.dataobj, dtype=np.float32)
    mask = nib.load(f"{prep}/mask.nii.gz").get_fdata() > 0
    bvals = np.loadtxt(f"{prep}/bvals")
    bvecs = np.loadtxt(f"{prep}/bvecs").T
    vox = data[mask]
    del data
    gc.collect()
    t_load = t.lap()

    gtab = gradient_table(bvals, bvecs=bvecs, b0_threshold=50)
    model = FORCEModel(gtab, use_posterior=True, n_neighbors=50, posterior_beta=2000.0)
    t.lap()
    model.generate(num_simulations=500_000, num_cpus=14, diffusivity_config=priors,
                   compute_dti=True, use_cache=False, verbose=False)
    t_gen = t.lap()
    print(f"library generated in {t_gen:.1f}s", flush=True)

    ray.init(num_cpus=N_WORKERS, include_dashboard=False, log_to_driver=False,
             object_store_memory=8 * 1024**3)
    n = vox.shape[0]
    res = {k: np.zeros(n, np.float32) for k in MAPS}
    pdirs = np.zeros((n, 5, 3), np.float32)
    pvals = np.zeros((n, 5), np.float32)
    pinds = np.full((n, 5), -1, np.int32)
    t_fit = t_peaks = 0.0
    for s in range(0, n, CHUNK):
        e = min(n, s + CHUNK)
        t.lap()
        fit = model.fit(vox[s:e], engine="ray", n_jobs=N_WORKERS)
        for k in MAPS:
            v = getattr(fit, k)
            if v is not None:
                res[k][s:e] = np.asarray(v, dtype=np.float32)
        t_fit += t.lap()
        pam = force_peaks(fit)
        pdirs[s:e], pvals[s:e], pinds[s:e] = pam.peak_dirs, pam.peak_values, pam.peak_indices
        t_peaks += t.lap()
        del fit, pam
        gc.collect()
        print(f"chunk {e}/{n}: fit {t_fit:.1f}s peaks {t_peaks:.1f}s", flush=True)
    ray.shutdown()

    t.lap()
    for k, v in res.items():
        vol = np.zeros(mask.shape, np.float32)
        vol[mask] = v
        nib.save(nib.Nifti1Image(vol, affine), f"{out}/{k}.nii.gz")
    D = np.zeros(mask.shape + (5, 3), np.float32)
    V = np.zeros(mask.shape + (5,), np.float32)
    I = np.full(mask.shape + (5,), -1, np.int32)
    D[mask], V[mask], I[mask] = pdirs, pvals, pinds
    nfib = (V > 0).sum(-1).astype(np.float32)
    nib.save(nib.Nifti1Image(nfib, affine), f"{out}/peak_count.nii.gz")
    pam = _pam_from_attrs(PeaksAndMetrics, default_sphere, I, V, D, None, None, None,
                          None, None)
    pam.affine = affine
    save_pam(f"{out}/peaks.pam5", pam, affine=affine)
    t_save = t.lap()
    update_json(p(sp, "timings_raw.json"), {
        "force_load_s": t_load,
        "library_generation_s": t_gen, "library_generation_cores": 14,
        "library_simulations": 500_000, "library_volumes": int(len(bvals)),
        "force_fit_s": t_fit, "force_fit_cores": N_WORKERS, "force_fit_voxels": int(n),
        "force_fit_vox_per_s": n / t_fit,
        "force_peaks_s": t_peaks, "force_save_s": t_save, "gpu": False,
        "force_settings": {"n_neighbors": 50, "posterior_beta": 2000.0,
                           "use_posterior": True, "penalty": 1e-5,
                           "engine": "ray", "chunk_voxels": CHUNK},
    })
    print("ALL DONE")


if __name__ == "__main__":
    main(sys.argv[1])
