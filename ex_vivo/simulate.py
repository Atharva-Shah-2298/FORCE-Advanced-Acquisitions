"""Ex vivo brains, step 1: simulate the library with DIPY's FORCE simulator.   python ex_vivo/simulate.py [specimen]

Fixed tissue diffuses more slowly than living tissue. The tissue model is DIPY's; only the diffusivity ranges change.
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
from dipy.core.gradients import gradient_table
from dipy.sims.force import generate_force_simulations  # from the installed DIPY package

HERE = Path(__file__).resolve().parent
# Limits of the simulated library, mm^2/s: along fibres, across fibres, grey matter, free water. They are one broad range
# per specimen, not values of single voxels. Rat, pig, macaque: 5th to 95th percentile of the diffusivities found in the
# whole specimen with DTI, widened to the next 0.05e-3. Mouse: fixed beforehand. Free water: 2.0e-3 at room temperature.
RANGES = {
    "mouse": dict(wm_d_par_range=(0.30e-3, 0.90e-3), wm_d_perp_range=(0.05e-3, 0.30e-3), gm_d_iso_range=(0.25e-3, 0.40e-3), csf_d=2.0e-3),
    "rat": dict(wm_d_par_range=(0.30e-3, 1.25e-3), wm_d_perp_range=(0.05e-3, 0.45e-3), gm_d_iso_range=(0.25e-3, 0.85e-3), csf_d=2.0e-3),
    "pig": dict(wm_d_par_range=(0.20e-3, 0.50e-3), wm_d_perp_range=(0.05e-3, 0.20e-3), gm_d_iso_range=(0.20e-3, 0.50e-3), csf_d=2.0e-3),
    "macaque": dict(wm_d_par_range=(0.30e-3, 0.60e-3), wm_d_perp_range=(0.05e-3, 0.25e-3), gm_d_iso_range=(0.25e-3, 0.55e-3), csf_d=2.0e-3),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("specimen", nargs="?", default="pig", choices=RANGES)
    ap.add_argument("--data", type=Path, default=HERE / "data" / "pig_slice.npz", help="npz with bvals and bvecs")
    ap.add_argument("--simulations", type=int, default=500_000)
    args = ap.parse_args()
    d, t = np.load(args.data), time.time()
    gtab = gradient_table(d["bvals"], bvecs=d["bvecs"], b0_threshold=50)
    sims = generate_force_simulations(gtab, num_simulations=args.simulations, num_cpus=os.cpu_count(), compute_dti=True,
                                      verbose=False, diffusivity_config=RANGES[args.specimen])
    (HERE / "output").mkdir(exist_ok=True)
    np.savez(HERE / "output" / "library.npz", **{k: np.array(sims[k], dtype=np.float32) for k in
             ("signals", "num_fibers", "md", "fa", "nd", "dispersion", "wm_fraction", "gm_fraction", "csf_fraction")})
    print(f"Ex vivo library ({args.specimen}): {args.simulations} simulations in {time.time() - t:.0f} s -> {HERE / 'output' / 'library.npz'}")
