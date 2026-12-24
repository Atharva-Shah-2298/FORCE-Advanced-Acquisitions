"""How exchange_soma/data/slice_*.npz was made: direction averages of one brain slice, by graymatter_swissknife.

Not needed to run the other scripts. It needs the raw data, which are public (CC0):
  ds008771  https://openneuro.org/datasets/ds008771   sub-03 ses-01, slice 35
  cdmd      https://doi.org/10.6084/m9.figshare.16624765   sub_012, volumes with b = 0 or Delta = 19 ms, slice 69

    python exchange_soma/prepare_slice.py DWI BVALS DELTAS NOISEMAP MASK SLICE OUT.npz

BVALS in ms/um^2 and DELTAS in ms, one value per volume. NOISEMAP: MP-PCA noise level (released with ds008771; MRtrix
dwidenoise on the b <= 800 s/mm^2 volumes for cdmd). MASK: DIPY MindGrab on the mean b = 0 image.
"""
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
from graymatter_swissknife.powderaverage.powderaverage import normalize_sigma, powder_average, save_data_as_npz

if __name__ == "__main__":
    dwi, bvals, deltas, noise, mask_file, z, out = sys.argv[1:]
    img, z = nib.load(mask_file), int(z)
    brain = np.asarray(img.dataobj) > 0
    mask = np.zeros_like(brain)
    mask[:, :, z] = brain[:, :, z]
    with tempfile.TemporaryDirectory() as tmp:
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), img.affine), f"{tmp}/mask.nii.gz")
        average, b, Delta, updated = powder_average(dwi, bvals, deltas, f"{tmp}/mask.nii.gz", tmp)
        sigma = normalize_sigma(dwi, noise, bvals, tmp)
        d = np.load(save_data_as_npz(average, b, Delta, updated, tmp, normalized_sigma_filename=sigma))
        ij = np.stack(np.nonzero(d["mask"].astype(bool))[:2], axis=1)
        np.savez_compressed(Path(out), signals=d["signal"].astype(np.float32), sigma=d["sigma"].astype(np.float32), ij=ij,
                            shape=brain.shape[:2])
