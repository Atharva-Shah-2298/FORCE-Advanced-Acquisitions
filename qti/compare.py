"""QTI, step 3: compare with DIPY's QTI+, as in Extended Data Fig. 1a.   python qti/compare.py"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from force import report  # noqa: E402

PAPER = {"md": 0.96, "fa": 0.96, "ufa": 0.97, "c_md": 0.83, "c_c": 0.78, "mk": 0.96}

if __name__ == "__main__":
    recomputed = HERE / "output" / "reference.npz"
    ref = np.load(recomputed if recomputed.exists() else HERE / "data" / "reference.npz")
    est = np.load(HERE / "output" / "force_slice.npz")
    rows = []
    for m, paper in PAPER.items():
        ok = np.isfinite(ref[m]) & np.isfinite(est[m])
        # the library is a random draw and DIPY's simulator has changed since: small differences are expected
        rows.append((f"ED Fig. 1a  {m}: rho with QTI+", spearmanr(est[m][ok], ref[m][ok])[0], paper, 0.05))
    raise SystemExit(0 if report(rows) else 1)
