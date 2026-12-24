"""Grey-matter models: water exchange (NEXI, SMEX) and cell bodies (SANDI, SANDIX).

The forward models are those of graymatter_swissknife, the toolbox of the models' authors. Simulated voxels with
known truth, protocol of OpenNeuro ds008771 (NEXI, SMEX, SANDIX) and of CDMD (SANDI), SNR 50.
"""
import os
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from graymatter_swissknife.models.find_model import find_model
from graymatter_swissknife.models.parameters.acq_parameters import AcquisitionParameters
from scipy.stats import spearmanr

from force_library import match

OUT = Path(__file__).parent / "output"
# b (ms/um^2), Delta (ms), directions per shell, delta (ms)
DS008771 = ([1, 2.5, 5, 7.35, 1, 2.5, 5, 7.5, 10, 1, 2.5, 5, 7.5, 10, 12.5],
            [12, 12, 15, 20, 27, 27, 27, 27, 27, 45, 45, 45, 45, 45, 45],
            [20, 30, 32, 34, 20, 30, 32, 34, 44, 20, 30, 32, 34, 44, 64], 5.0)
CDMD = ([0.05, 0.35, 0.8, 1.5, 2.4, 3.45, 4.75, 6.0], [19] * 8, [32, 32, 32, 32, 64, 64, 64, 64], 8.0)
# parameter ranges = limits of the toolbox; t_ex (ms) log-uniform; diffusivities um^2/ms; soma radius rs um
PRIORS = {
    "Nexi": (DS008771, dict(tex=(1, 150), Di=(0.1, 3.5), De=(0.1, 3.5), f=(0.1, 0.9))),
    "Smex": (DS008771, dict(tex=(1, 150), Di=(0.1, 3.5), De=(0.1, 3.5), f=(0.1, 0.9))),
    "Sandix": (DS008771, dict(tex=(1, 150), Di=(0.1, 3.5), De=(0.1, 3.5), f=(0.05, 0.95), rs=(1, 30), fs=(0.05, 0.5))),
    "Sandi": (CDMD, dict(Di=(0.1, 3.5), De=(0.1, 3.5), f=(0.05, 0.95), rs=(1, 30), fs=(0.05, 0.5))),
}
SHOW = {"Nexi": "tex", "Smex": "tex", "Sandix": "tex", "Sandi": "f_soma"}


def _signals(job):
    name, x = job
    b, Delta, _, delta = PRIORS[name][0]
    model, acq = find_model(name), AcquisitionParameters(np.array(b, float), np.array(Delta, float), small_delta=delta)
    return np.array([model.get_signal(row, acq) for row in x])


def simulate(name, n, seed, pool):
    rng, prior = np.random.default_rng(seed), PRIORS[name][1]
    draw = {p: np.exp(rng.uniform(*np.log(r), 3 * n)) if p == "tex" else rng.uniform(*r, 3 * n) for p, r in prior.items()}
    keep = np.flatnonzero(draw["Di"] > draw["De"])[:n]  # convention of the toolbox
    x = np.stack([v[keep] for v in draw.values()], axis=1)
    signals = np.concatenate(pool.map(_signals, [(name, c) for c in np.array_split(x, max(1, n // 250))]))
    params = {p: x[:, i] for i, p in enumerate(prior)}
    if "fs" in params:
        params["f_soma"] = params["f"] * params["fs"]
    return signals, params


def main(atoms=50_000, voxels=1000):
    OUT.mkdir(exist_ok=True)
    add_b0 = lambda s: np.column_stack([np.ones(len(s)), s])
    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    ok = True
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for ax, name in zip(axes, PRIORS):
            library, params = simulate(name, atoms, 0, pool)
            clean, truth = simulate(name, voxels, 1, pool)
            sd = 1 / 50 / np.sqrt(PRIORS[name][0][2])  # noise of each direction average
            est = match(add_b0(library), params, add_b0(clean + np.random.default_rng(2).normal(size=clean.shape) * sd))
            p = SHOW[name]
            rho = float(spearmanr(est[p], truth[p])[0])
            print(f"{name.upper():6s} {p} estimate vs truth, SNR 50: rho = {rho:.2f}", flush=True)
            ok &= rho > 0.5
            ax.plot(truth[p], est[p], ".", ms=2, color="#D55E00"); ax.set_title(f"{name.upper()} {p}, rho = {rho:.2f}")
            ax.set_xlabel("truth"); ax.set_ylabel("FORCE")
            if p == "tex":
                ax.set_xscale("log"); ax.set_yscale("log")
    fig.tight_layout(); fig.savefig(OUT / "exchange_soma.png", dpi=150)
    print(f"-> {OUT / 'exchange_soma.png'}")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
