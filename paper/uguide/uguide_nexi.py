"""muGUIDE (unmodified release 7415c96, default settings) on NEXI: training, in-silico test, whole-brain fit.

Only required arguments, device='cpu' and num_threads are passed. Run in uguide_env with the release on PYTHONPATH.
Training uses the default 8 threads. The whole brain is timed twice: voxel chunks over 12 single-thread processes
(brain_12proc, the rule of every other fitter in Fig. 2a) and one call as shipped, default 8 threads (brain_asis).
usage: uguide_nexi.py OUTDIR [--smoke]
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

out, thr, smoke, NPROC = Path(sys.argv[1]), 8, "--smoke" in sys.argv, 12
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


def _init():
    torch.set_num_threads(1)


def _chunk(a):
    y, cfg = a
    return [np.asarray(v) for v in estimate_microstructure(torch.as_tensor(y), cfg)]


def estimate_12proc(Y, cfg, tag, chunk=1000):
    """The same estimate_microstructure call on voxel chunks in 12 processes, one thread each."""
    import multiprocessing as mp
    Y, cfg = np.asarray(Y, np.float32), dict(cfg, num_threads=1)
    t = time.perf_counter()
    with mp.get_context("spawn").Pool(NPROC, initializer=_init) as pool:
        r = pool.map(_chunk, [(Y[i:i + chunk], cfg) for i in range(0, len(Y), chunk)], chunksize=1)
    r = [np.concatenate(v) for v in zip(*r)]
    s = time.perf_counter() - t
    np.savez(out / f"{tag}.npz", **dict(zip(("map", "mask", "degenerate", "uncertainty", "ambiguity"), r)))
    print(tag, len(Y), "voxels", round(s, 1), "s; failed", float((~r[1]).any(1).mean()), flush=True)
    return {"voxels": len(Y), "s": s, "processes": NPROC, "chunk": chunk, "failed_any": float((~r[1]).any(1).mean()),
            "degenerate_any": float(r[2].any(1).mean())}


def main():
    for snr in (20, 50):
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
            R["brain_12proc"] = estimate_12proc(Y[:12000] if smoke else Y, cfg, "brain_12proc"); save()
            keep = (Y, cfg, R)
    Y, cfg, R = keep
    R["brain_asis"] = estimate(Y[:1024] if smoke else Y, cfg, "brain_asis")
    T["meta"]["end"] = time.strftime("%F %T"); save()
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    out.mkdir(exist_ok=True)
    main()
