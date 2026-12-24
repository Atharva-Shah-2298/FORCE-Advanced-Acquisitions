"""graymatter_swissknife's own end-to-end estimators with default settings: estimate_model (powder
average, normalised MP-PCA sigma, Rician-mean model, grid search + L-BFGS-B) for magnitude data, and
estimate_model_noiseless (same, no noise-floor model) for real-valued data."""
import json
import sys
import time

import common as C
from graymatter_swissknife.estimate_model import estimate_model
from graymatter_swissknife.estimate_model_noiseless import estimate_model_noiseless

dataset, model, maskname, variant = sys.argv[1:5]       # variant: rm | noiseless
D = f'{C.WS}/data/{dataset}'
if dataset == 'ds008771':
    dwi = f'{D}/sub-03_ses-01_desc-preproc_dwi.nii.gz'
    noise = f'{D}/sub-03_ses-01_desc-noisemap_dwi.nii.gz'
elif dataset == 'mgh':
    dwi = f'{D}/diff_preproc.nii.gz'
    noise = f'{D}/noisemap.nii.gz'
else:   # cdmd, Delta = 19 ms block
    dwi = f'{D}/d19_dwi.nii.gz'
    noise = f'{D}/noisemap.nii.gz'
pre = 'd19_' if dataset == 'cdmd' else ''
bv, dt = f'{D}/{pre}bvals_ms.txt', f'{D}/{pre}delta.txt'
out = f'{C.WS}/results/sk_{dataset}_{model}_{maskname}_{variant}'
t0 = time.perf_counter()
if variant == 'rm':
    estimate_model(C.TB_NAME[model], dwi, bv, dt, C.PROTO[dataset]['small_delta'],
                   noise, out, mask_path=f'{D}/{maskname}.nii.gz', n_cores=C.NCORES)
else:
    estimate_model_noiseless(C.TB_NAME[model], dwi, bv, dt,
                             C.PROTO[dataset]['small_delta'], out, mask_path=f'{D}/{maskname}.nii.gz', n_cores=C.NCORES)
dt = time.perf_counter() - t0
json.dump({'seconds': dt, 'cores': C.NCORES, 'dataset': dataset, 'model': model, 'mask': maskname, 'variant': variant},
          open(f'{out}/timing.json', 'w'), indent=1)
print(model, dataset, maskname, dt)
print('ALL DONE')
