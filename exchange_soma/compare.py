"""Grey-matter models, step 3: compare with graymatter_swissknife and with the known truth, as in Fig. 1b,d,e.

    python exchange_soma/compare.py [models]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from models import MODELS, parameters

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from force import report  # noqa: E402

OUT = HERE / "output"
PAPER = {  # parameter, rho with the toolbox (Fig. 1d), error FORCE / toolbox at SNR 20 and 50 (Fig. 1e)
    "nexi": ("t_ex", 0.94, 0.69, 0.68), "smex": ("t_ex", 0.86, 0.73, 0.51),
    "sandix": ("t_ex", 0.65, 0.59, 0.46), "sandi": ("f_soma", 0.71, 0.57, 0.55)}


def at_limit(name, p, x):
    """% of voxels within 0.5 % of the range from a fitting limit (log range for t_ex)."""
    lo, hi = MODELS[name][1][p]
    if p == "t_ex":
        x, lo, hi = np.log(x), np.log(lo), np.log(hi)
    return 100 * np.mean((np.abs(x - lo) <= 0.005 * (hi - lo)) | (np.abs(x - hi) <= 0.005 * (hi - lo)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=list(MODELS), help=" ".join(MODELS))
    rows = []
    for name in ap.parse_args().models:
        recomputed = OUT / f"{name}_reference.npz"
        ref = np.load(recomputed if recomputed.exists() else HERE / "data" / f"{name}_reference.npz")
        truth = parameters(name, np.load(OUT / f"{name}_test_voxels.npz")["x"])
        p, rho, *ratios = PAPER[name]
        force, toolbox = np.load(OUT / f"{name}_force_slice.npz"), parameters(name, ref["slice"])
        ok = np.isfinite(toolbox[p]) & np.isfinite(force[p])
        rows.append((f"Fig. 1d  {name.upper()} {p}: rho with toolbox", spearmanr(force[p][ok], toolbox[p][ok])[0], rho, 0.02))
        for snr, ratio in zip((20, 50), ratios):
            err = [np.mean(np.abs(e[p] - truth[p])) for e in (np.load(OUT / f"{name}_force_snr{snr}.npz"), parameters(name, ref[f"snr{snr}"]))]
            rows.append((f"Fig. 1e  {name.upper()} {p}: error ratio, SNR {snr}", err[0] / err[1], ratio, 0.02))
        if name in ("nexi", "sandi"):
            q, papers = ("t_ex", (45, 0)) if name == "nexi" else ("fs", (73, 0))
            for lab, e, v in zip(("toolbox", "FORCE"), (toolbox, force), papers):
                rows.append((f"Fig. 1b  {name.upper()} {q} at a limit, {lab} (%)", at_limit(name, q, e[q][ok]), v, 1.0))
    raise SystemExit(0 if report(rows) else 1)
