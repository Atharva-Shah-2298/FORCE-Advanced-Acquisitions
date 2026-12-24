"""Ex vivo brains, step 3: compare with DIPY's tensor fit, as in Extended Data Fig. 5.   python ex_vivo/compare.py"""
import sys
from pathlib import Path

import numpy as np
from dipy.core.gradients import gradient_table
from dipy.reconst.dti import TensorModel
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from force import report  # noqa: E402

if __name__ == "__main__":
    d, est = np.load(HERE / "data" / "pig_slice.npz"), np.load(HERE / "output" / "force_slice.npz")
    gtab = gradient_table(d["bvals"], bvecs=d["bvecs"], b0_threshold=50)
    dti = TensorModel(gtab, fit_method="WLS").fit(d["data"][d["mask"]])
    tissue = est["csf_fraction"] < 0.5
    rows = [(f"ED Fig. 5  pig {m}: rho with DTI", spearmanr(est[k][tissue], v[tissue])[0], paper, 0.02)
            for m, k, v, paper in (("MD", "md", dti.md, 1.00), ("FA", "fa", dti.fa, 0.99))]
    raise SystemExit(0 if report(rows) else 1)
