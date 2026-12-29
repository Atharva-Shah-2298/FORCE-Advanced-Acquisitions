"""Re-run the stock FORCE fit (identical call to fit_force.py) to keep the posterior fODF.

The first run (fit_force.py) saved the maps and the best-match-simulation peaks but dropped the
posterior ODF that FORCE computes in posterior mode (sum over the k=50 neighbours of the
softmax weight x each simulation's max-normalised ODF on the 362-direction library sphere).
Here the same model (same library seed 2298, same priors, k=50, beta=2000, penalty 1e-5) is
re-fitted and DIPY's stock `force_peaks` converts that posterior ODF to SH (order 8,
descoteaux07 legacy basis). The FORCE FA map is re-derived and compared to the saved one to
confirm that library and matching are identical to the first run.
Output: force/odf_sh8.nii (float32, X x Y x Z x 45), timings in force/odf_sh8_info.json.
"""
import gc
import json
import os
import sys

import nibabel as nib
import numpy as np

from dipy.core.gradients import gradient_table
from dipy.reconst.force import FORCEModel, force_peaks

from common import Timer, p

N_WORKERS = 12
CHUNK = 300_000
SH_ORDER = 8


def main(sp):
    import ray

    prep = p(sp, "prep")
    out = p(sp, "force")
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
    model.generate(num_simulations=500_000, num_cpus=14, diffusivity_config=priors,
                   compute_dti=True, use_cache=False, verbose=False)
    t_gen = t.lap()
    print(f"library generated in {t_gen:.1f}s", flush=True)

    ray.init(num_cpus=N_WORKERS, include_dashboard=False, log_to_driver=False,
             object_store_memory=8 * 1024**3)
    n = vox.shape[0]
    sh = None
    fa = np.zeros(n, np.float32)
    t_fit = t_sh = 0.0
    for s in range(0, n, CHUNK):
        e = min(n, s + CHUNK)
        t.lap()
        fit = model.fit(vox[s:e], engine="ray", n_jobs=N_WORKERS)
        fa[s:e] = np.asarray(fit.fa, np.float32)
        t_fit += t.lap()
        pam = force_peaks(fit, sh_order=SH_ORDER)
        if sh is None:
            sh = np.zeros((n, pam.shm_coeff.shape[-1]), np.float32)
        sh[s:e] = pam.shm_coeff
        t_sh += t.lap()
        del fit, pam
        gc.collect()
        print(f"chunk {e}/{n}: fit {t_fit:.1f}s sh {t_sh:.1f}s", flush=True)
    ray.shutdown()

    t.lap()
    fa_old = nib.load(f"{out}/fa.nii.gz").get_fdata(dtype=np.float32)[mask]
    vol = np.zeros(mask.shape + (sh.shape[1],), np.float32)
    vol[mask] = sh
    nib.save(nib.Nifti1Image(vol, affine), f"{out}/odf_sh8.nii")
    t_save = t.lap()
    res = {
        "what": "SH (order 8, descoteaux07 legacy basis, DIPY force_peaks) of the FORCE posterior "
                "ODF: sum_i w_i * ODF_i / max over the k=50 neighbours, library sphere 362 dirs",
        "settings": {"n_neighbors": 50, "posterior_beta": 2000.0, "penalty": 1e-5,
                     "library_simulations": 500_000, "library_seed": 2298, "priors": priors},
        "refit_fa_max_abs_diff_vs_first_run": float(np.max(np.abs(fa - fa_old))),
        "load_s": t_load, "library_generation_s": t_gen, "fit_s": t_fit,
        "fit_cores": N_WORKERS, "sh_conversion_s": t_sh, "save_s": t_save, "voxels": int(n),
    }
    json.dump(res, open(f"{out}/odf_sh8_info.json", "w"), indent=2)
    print(json.dumps(res, indent=1))
    print("ALL DONE")


if __name__ == "__main__":
    main(sys.argv[1])
