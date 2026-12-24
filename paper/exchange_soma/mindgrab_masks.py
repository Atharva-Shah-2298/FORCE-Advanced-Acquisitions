"""Brain masks for the Fig. 1 full-slice refits: DIPY MindGrab (dipy.nn.mindgrab, default weights,
CPU, finalize_mask=True) on the mean b0 of each release.
  ds008771: mean of the b = 0 volumes of sub-03_ses-01_desc-preproc_dwi
  cdmd:     mean of the b = 0 volumes of sub_012_dwi
writes data/<ds>/mindgrab_brainmask.nii.gz and results/mindgrab_masks.json
"""
import json
import time

import nibabel as nib
import numpy as np
from dipy.nn.mindgrab import MindGrab

import common as C

SRC = {'ds008771': ('ds008771/sub-03_ses-01_desc-preproc_dwi.nii.gz', 'ds008771/sub-03_ses-01_desc-preproc_dwi.bval',
                    'ds008771/sub-03_ses-01_space-dwi_desc-dktaparcaseg_dseg.nii.gz'),
       'cdmd': ('cdmd/sub_012_dwi.nii.gz', 'cdmd/sub_012_dwi.bval', 'cdmd/sub_012_dwi_aparc+aseg.nii.gz')}
mg = MindGrab(device='cpu', num_threads=C.NCORES)
info = {}
for ds, (dwi, bval, segf) in SRC.items():
    img = nib.load(f'{C.WS}/data/{dwi}')
    b = np.loadtxt(f'{C.WS}/data/{bval}').ravel()
    b0 = np.mean([np.asarray(img.dataobj[..., i], np.float32) for i in np.flatnonzero(b < 1)], 0)
    t0 = time.perf_counter()
    m = mg.predict(b0, img.affine).astype(bool)
    dt = time.perf_counter() - t0
    nib.save(nib.Nifti1Image(m.astype(np.uint8), img.affine), f'{C.WS}/data/{ds}/mindgrab_brainmask.nii.gz')
    seg = np.asarray(nib.load(f'{C.WS}/data/{segf}').dataobj).astype(int)
    roi = ((seg >= 1000) & (seg < 3000)) | np.isin(seg, [2, 41])
    info[ds] = {'n_b0': int((b < 1).sum()), 'mask_voxels': int(m.sum()), 'seconds': dt,
                'roi_voxels_outside_mask': int((roi & ~m).sum()), 'roi_voxels': int(roi.sum()),
                'seg_voxels_outside_mask': int(((seg > 0) & ~m).sum())}
    print(ds, info[ds], flush=True)
json.dump(info, open(f'{C.WS}/results/mindgrab_masks.json', 'w'), indent=1)
print('ALL DONE')
