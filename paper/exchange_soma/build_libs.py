"""Build the 500k-simulation FORCE libraries with graymatter_swissknife's own forward models."""
import json
import sys
import time

import numpy as np

import common as C

models = sys.argv[1:] or ['nexi', 'smex', 'sandix', 'sandi']
tim = {}
for model in models:
    rng = np.random.default_rng(2298)
    t0 = time.perf_counter()
    X = C.sample_prior(model, 500_000, rng)
    sigma = np.exp(rng.uniform(np.log(C.SIGMA_RANGE[0]), np.log(C.SIGMA_RANGE[1]), len(X)))
    S = C.clean_signals(model, X)
    dt = time.perf_counter() - t0
    np.savez(f'{C.WS}/libs/{model}_lib.npz', X=X, clean=S.astype(np.float32), sigma=sigma)
    tim[model] = {'seconds': dt, 'simulations': len(X), 'cores': C.NCORES,
                  'us_per_simulation_wall': dt / len(X) * 1e6, 'n_features': S.shape[1]}
    print(model, tim[model], flush=True)
    json.dump(tim, open(f'{C.WS}/results/timing_libs_{"_".join(models)}.json', 'w'), indent=1)
print('ALL DONE')
