"""Stock FORCE on every ROI voxel, input = the toolbox's own powder-averaged signal."""
import json
import sys
import time

import numpy as np

import common as C

dataset, variant = sys.argv[1:3]          # variant: free (floor-free library) | marginal (sigma nuisance)
models = [m for m, d in C.DATASET.items() if d == dataset]
R = np.load(f'{C.WS}/results/real_{dataset}_input.npz')
Y = C.vec(R['Y'])
tim = {}
for model in models:
    t0 = time.perf_counter()
    Ylib, Xlib, siglib = C.load_library(model, floor=(variant == 'marginal'))
    fm = C.force_model(C.dipy_simulations(model, Ylib, Xlib, siglib))
    t_setup = time.perf_counter() - t0
    fo = C.force_fit(fm, Y, model)
    np.savez_compressed(f'{C.WS}/results/real_force{"" if variant == "marginal" else "free"}_{dataset}_{model}.npz',
                        **{k: v for k, v in fo.items() if not k.startswith('_')})
    tim[model] = {'n_voxels': len(Y), 'setup_s': t_setup, 'fit_s': fo['_seconds'],
                  'ms_per_voxel': fo['_seconds'] / len(Y) * 1e3, 'blas_threads': C.NCORES}
    print(model, tim[model], flush=True)
json.dump(tim, open(f'{C.WS}/results/timing_real_force_{variant}_{dataset}.json', 'w'), indent=1)
print('ALL DONE')
