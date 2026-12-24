"""muGUIDE (unmodified release 7415c96, default settings) on NEXI: training, in-silico test, whole-brain fit.

Only required arguments, device='cpu' and num_threads are passed. Run in uguide_env with the release on PYTHONPATH.
num_threads=12 for training and estimation; the whole brain is one estimate_microstructure call, as released.
usage: uguide_nexi_t12.py OUTDIR [--smoke]
"""
import json, os, platform, sys, time
from pathlib import Path
import numpy as np
import torch
import uGUIDE
from uGUIDE.config_utils import create_config_uGUIDE
from uGUIDE.data_utils import preprocess_data
from uGUIDE.estimation import estimate_microstructure
from uGUIDE.training import run_training

out, thr, smoke = Path(sys.argv[1]), 12, "--smoke" in sys.argv
assert "uGUIDE_7415c96" in uGUIDE.__file__, uGUIDE.__file__
WS = Path("")  # PUT PATH HERE: the same folder as WS in exchange_soma/common.py
PRIOR = {"tex": [1.0, 150.0], "Di": [0.1, 3.5], "De": [0.1, 3.5], "f": [0.1, 0.9]}
T = {"meta": {"host": platform.node(), "release": "7415c96", "torch": torch.__version__, "threads": thr,
              "affinity": sorted(os.sched_getaffinity(0)), "load": os.getloadavg(), "start": time.strftime("%F %T")}}
save = lambda: (out / "uguide.json").write_text(json.dumps(T, indent=1, default=str))


def estimate(Y, cfg, tag):
    x = torch.as_tensor(np.asarray(Y, np.float32))
    t = time.perf_counter()
    r = estimate_microstructure(x, cfg, verbose=True, plot=False)
    s = time.perf_counter() - t
    r = [np.asarray(v) for v in r]
    np.savez(out / f"{tag}.npz", **dict(zip(("map", "mask", "degenerate", "uncertainty", "ambiguity"), r)))
    print(tag, len(x), "voxels", round(s, 1), "s; failed", float((~r[1]).any(1).mean()), flush=True)
    return {"voxels": len(x), "s": s, "failed_any": float((~r[1]).any(1).mean()),
            "degenerate_any": float(r[2].any(1).mean())}


def main():
    for snr in (20,):
        z = np.load(out / f"train_snr{snr}.npz")
        kw = dict(max_epochs=2) if smoke else {}
        cfg = create_config_uGUIDE("NEXI", size_x=z["x"].shape[1], prior=PRIOR, folderpath=out / f"net_snr{snr}",
                                   device="cpu", num_threads=thr, random_seed=1234, **kw)
        t = time.perf_counter()
        theta, x = preprocess_data(z["theta"], z["x"])
        loss = run_training(theta, x, cfg, plot_loss=True)
        R = T[f"snr{snr}"] = {"train_s": time.perf_counter() - t, "n_train": len(x), "val_loss": loss,
                              "config": {k: v for k, v in cfg.items() if k not in ("prior", "prior_postprocessing")}}
        print("trained", snr, R["train_s"], loss, flush=True); save()
        p = np.load(WS / f"results/insilico_nexi_snr{snr}.npz")
        R["insilico"] = estimate(p["Y"][:256] if smoke else p["Y"], cfg, f"insilico_snr{snr}"); save()
        if snr == 20:  # noise level of the scan (median SNR 22)
            Y = np.load(WS / "data/ds008771/pa_wholebrain_mindgrab/powderaverage_signal.npz")["signal"]
            assert np.isfinite(Y).all() and len(Y) == 164992, Y.shape
            keep = (Y, cfg, R)
    Y, cfg, R = keep
    R["brain_asis"] = estimate(Y[:1024] if smoke else Y, cfg, "brain_asis")
    T["meta"]["end"] = time.strftime("%F %T"); save()
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    out.mkdir(exist_ok=True)
    main()
