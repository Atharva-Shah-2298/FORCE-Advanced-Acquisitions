"""Shared config for the cross-species FORCE runs ($FORCE_AA_WORK/species)."""
import json
import os
import time

ROOT = os.path.expandvars("$FORCE_AA_WORK/species")

# Corrected ex vivo config of $FORCE_AA_WORK/mice_force_fit_api.py:28-38 (N54900).
MOUSE_PRIORS = {
    "wm_d_par_range": (0.3e-3, 0.9e-3),
    "wm_d_perp_range": (0.05e-3, 0.30e-3),
    "gm_d_iso_range": (0.25e-3, 0.40e-3),
    "csf_d": 2.0e-3,
}

SPECIES = {
    "mouse": {
        "dwi": "mouse/N54900_denoised_p2s.nii.gz",
        "bval": "mouse/N54900_RAS_ecc_bvals.txt",
        "bvec": "mouse/N54900_RAS_ecc_bvecs.txt",
        "mask": "mouse/N54900_mask_b0gt1.nii.gz",
        "fixed_priors": MOUSE_PRIORS,
    },
    "macaque": {
        "shells": [
            "macaque/dwi_DRCMR_E4520_Resolution_1mm/b1610_dir180_no_rep/"
            "{kind}_DRCMR_dwi_exvivo_E4520_MOX4520_NEX1_b1477_DIR180_RES10",
            "macaque/dwi_DRCMR_E4520_Resolution_1mm/b4100_dir180_no_rep/"
            "{kind}_DRCMR_dwi_exvivo_E4520_MOX4520_NEX1_b4102_DIR180_RES10",
            "macaque/dwi_DRCMR_E4520_Resolution_1mm/b7700_dir180_no_rep/"
            "{kind}_DRCMR_dwi_exvivo_E4520_MOX4520_NEX1_b8040_DIR180_RES10",
        ],
        "mask": "macaque/dwi_DRCMR_E4520_Resolution_1mm/b1610_dir180_no_rep/"
        "DRCMR_mask_exvivo_E4520_MOX4520_NEX1_b1477_DIR180_RES10.nii.gz",
    },
    "rat": {
        "dwi": "rat/rawdata/RCR01/dtitot.nii.gz",
        "bval": "rat/rawdata/RCR01/bvals",
        "bvec": "rat/rawdata/RCR01/bvecs",
        "mask": "rat/derivatives/RCR01/mask.nii.gz",
    },
    "pig": {
        "dwi": "pig/sub-51JBoar_dwi.nii.gz",
        "bval": "pig/sub-51JBoar_dwi.bval",
        "bvec": "pig/sub-51JBoar_dwi.bvec",
        "mask": None,
    },
    "marmoset": {
        "dwi": "marmoset/sub-16MarmosetP8_dwi.nii",
        "bval": "marmoset/sub-16MarmosetP8_dwi.bval",
        "bvec": "marmoset/sub-16MarmosetP8_dwi.bvec",
        "mask": None,
    },
}


def p(species, *parts):
    return os.path.join(ROOT, species, *parts)


def update_json(path, entries):
    d = {}
    if os.path.exists(path):
        with open(path) as f:
            d = json.load(f)
    d.update(entries)
    with open(path, "w") as f:
        json.dump(d, f, indent=2)


class Timer:
    def __init__(self):
        self.t = time.perf_counter()

    def lap(self):
        now = time.perf_counter()
        dt, self.t = now - self.t, now
        return dt
