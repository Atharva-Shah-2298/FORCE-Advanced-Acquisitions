"""muGUIDE training sets for NEXI on ds008771: same simulator and priors as the FORCE library (common.py).

1,000,000 simulations (Jallais & Palombo 2024), Gaussian noise per direction as insilico.py (real-valued data),
one set per SNR. usage: uguide_sims.py N OUTDIR
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exchange_soma"))
import common as C

n, out = int(sys.argv[1]), sys.argv[2]
P = C.PROTO["ds008771"]


def noisy(S, snr, rng, step=50_000):  # insilico.py noisy(), Gaussian branch, in chunks
    s, res = 1.0 / snr, np.empty_like(S)
    for a in range(0, len(S), step):
        q = S[a:a + step]
        meas = lambda v, k: (v + s * rng.standard_normal((len(q), k))).mean(1)
        b0 = {d: meas(1.0, k) for d, k in P["nb0"].items()}
        for j in range(S.shape[1]):
            res[a:a + step, j] = meas(q[:, j:j + 1], P["ndir"][j]) / b0[float(P["delta"][j])]
    return np.clip(res, 0, 1)


if __name__ == "__main__":
    T = {}
    t = time.perf_counter()
    X = C.sample_prior("nexi", n, np.random.default_rng(1234))
    S = C.clean_signals("nexi", X)
    T["clean_s"] = time.perf_counter() - t
    for snr in (20, 50):
        t = time.perf_counter()
        Y = noisy(S, snr, np.random.default_rng(snr))
        T[f"noise_snr{snr}_s"] = time.perf_counter() - t
        np.savez(f"{out}/train_snr{snr}.npz", theta=X.astype(np.float32), x=Y.astype(np.float32))
    T["n"], T["cores"] = n, C.NCORES
    json.dump(T, open(f"{out}/sims.json", "w"), indent=1)
    print("sims", T, flush=True)
