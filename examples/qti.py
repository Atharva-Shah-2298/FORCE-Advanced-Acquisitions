"""QTI: tensor-valued (linear + planar) encoding, one brain slice of DIPY's qte_lte_pte dataset (downloaded on first use).

FORCE's own tissue simulator is used; only its signal equation is replaced by S = sum_i w_i exp(-B:D_i), which holds
for any b-tensor. The maps are compared with DIPY's QTI fit.
"""
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from dipy.core.gradients import gradient_table
from dipy.data import get_fnames
from dipy.io.gradients import read_bvals_bvecs
from dipy.reconst.qti import QtiModel
from scipy.stats import spearmanr

from force_library import match

OUT = Path(__file__).parent / "output"
DIFFUSIVITIES = {"wm_d_par_range": (1.5e-3, 3.0e-3), "wm_d_perp_range": (0.2e-3, 1.5e-3),
                 "gm_d_iso_range": (0.4e-3, 2.0e-3), "csf_d": 3.0e-3}  # mm^2/s, paper ranges
MAPS = {"md": (0, 3e-3), "fa": (0, 1), "ufa": (0, 1)}


def load():
    fdata, fbval, fbvec, fmask = get_fnames(name="qte_lte_pte")
    bvals, bvecs = read_bvals_bvecs(str(fbval), str(fbvec))
    shape = np.array(["LTE"] * 61 + ["PTE"] * 61)
    gtab = gradient_table(bvals, bvecs=bvecs, btens=shape)
    keep = ~((bvals < 50) & (shape == "PTE"))  # the b = 0 image of the planar block is inconsistent with its data
    gtab = gradient_table(bvals[keep], bvecs=gtab.bvecs[keep], btens=gtab.btens[keep])
    z = 33
    data = np.asarray(nib.load(fdata).dataobj[:, :, z], dtype=np.float32)[..., keep]
    return gtab, data, np.asarray(nib.load(fmask).dataobj)[:, :, z] > 0


def simulate(job):
    """n atoms of DIPY's FORCE simulator with the b-tensor signal equation, and what QTI reports for each."""
    bvals, bvecs, B, n = job
    import dipy.sims._multi_tensor_omp as kernel
    from dipy.sims.force import generate_force_simulations

    def multi_tensor(evals, evecs, fractions, _bvals, _bvecs):
        D = np.einsum("cij,cj,ckj->cik", np.asarray(evecs, float), np.asarray(evals, float), np.asarray(evecs, float))
        return np.exp(-np.einsum("mij,cij->mc", B, D, optimize=True)) @ (np.asarray(fractions, float) / 100)

    kernel.multi_tensor = multi_tensor
    gtab = gradient_table(bvals, bvecs=bvecs, btens=B)
    sims = generate_force_simulations(gtab, num_simulations=n, num_cpus=1, compute_dti=False, verbose=False,
                                      diffusivity_config=DIFFUSIVITIES)
    signals = np.array(sims["signals"], dtype=np.float64)
    return signals, qti(gtab, signals)


def qti(gtab, signals):
    with np.errstate(all="ignore"):
        fit = QtiModel(gtab, fit_method="WLS").fit(signals)
        return {m: np.nan_to_num(np.asarray(getattr(fit, m), dtype=np.float64)) for m in MAPS}


def main(atoms=60_000):
    OUT.mkdir(exist_ok=True)
    gtab, data, mask = load()
    n_proc = max(1, (os.cpu_count() or 2) - 1)
    job = (gtab.bvals, gtab.bvecs, gtab.btens, 1000)
    with ProcessPoolExecutor(n_proc) as pool:
        parts = list(pool.map(simulate, [job] * (atoms // 1000)))
    library = np.concatenate([p[0] for p in parts])
    params = {m: np.concatenate([p[1][m] for p in parts]) for m in MAPS}

    est, ref = match(library, params, data[mask]), qti(gtab, data[mask])
    ok = True
    fig, axes = plt.subplots(2, 3, figsize=(8, 6))
    for j, (m, lim) in enumerate(MAPS.items()):
        rho = float(spearmanr(est[m], ref[m])[0])
        ok &= rho > 0.8
        print(f"QTI {m:3s} FORCE vs DIPY QTI, {mask.sum()} voxels: rho = {rho:.2f}")
        for i, (lab, v) in enumerate((("QTI", ref[m]), ("FORCE", est[m]))):
            img = np.full(mask.shape, np.nan)
            img[mask] = v
            axes[i, j].imshow(np.rot90(img), vmin=lim[0], vmax=lim[1]); axes[i, j].axis("off")
            axes[i, j].set_title(f"{lab} {m}")
    fig.savefig(OUT / "qti.png", dpi=150, bbox_inches="tight")
    print(f"-> {OUT / 'qti.png'}")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
