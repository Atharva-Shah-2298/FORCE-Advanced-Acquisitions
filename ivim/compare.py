"""IVIM, step 3: compare with DIPY's fit and with the known truth, as in Fig. 1b,d,e.   python ivim/compare.py"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from force import report  # noqa: E402

OUT = HERE / "output"

if __name__ == "__main__":
    recomputed = OUT / "reference.npz"
    ref = np.load(recomputed if recomputed.exists() else HERE / "data" / "reference.npz")  # columns S0, f, D*, D
    test, est = np.load(OUT / "test_voxels.npz"), np.load(OUT / "force_slice.npz")
    column = {"f": 1, "D_star": 2, "D": 3}
    rows = []
    for name, paper in (("f", 0.88), ("D", 0.90), ("D_star", 0.62)):
        rho = spearmanr(est[name], ref["slice"][:, column[name]])[0]
        rows.append((f"Fig. 1d  {name}: rho with DIPY VarPro", rho, paper, 0.02))
    for snr, papers in ((20, (0.58, 0.72, 1.01)), (50, (0.34, 0.40, 0.69))):
        force = np.load(OUT / f"force_snr{snr}.npz")
        for name, paper in zip(("f", "D", "D_star"), papers):
            truth = test[name]
            err = [np.abs(x - truth) for x in (force[name], ref[f"snr{snr}"][:, column[name]])]
            # mean absolute error; median relative error for D*, which spans a factor of 20
            err = [np.median(e / truth) if name == "D_star" else e.mean() for e in err]
            rows.append((f"Fig. 1e  {name}: error FORCE / VarPro, SNR {snr}", err[0] / err[1], paper, 0.03))
    at = lambda f, limits: 100 * np.mean(np.min([np.abs(f - v) for v in limits], axis=0) <= 1e-3)
    rows.append(("Fig. 1b  f at a limit, VarPro (%)", at(ref["slice"][:, 1], (0.11, 0.2)), 66, 1.5))
    rows.append(("Fig. 1b  f at a limit, FORCE (%)", at(est["f"], (0, 0.2)), 1.3, 0.5))
    raise SystemExit(0 if report(rows) else 1)
