"""Import toolbox runs done on neuron on a slice-only copy of the ds008771 DWI (z = 35 cut out,
duplicated to 2 slices because the toolbox squeezes the mask; the copy is masked out) back into the
full ds008771 grid, so assemble_fullslice.py reads them like local runs.

usage: import_neuron_slice.py <src_dir> <model> [z]
src_dir = copied neuron results/sk_ds008771_<model>_mask_full_z<z>_noiseless
"""
import glob
import json
import os
import sys

import nibabel as nib
import numpy as np

import common as C

src, model = sys.argv[1], sys.argv[2]
z = int(sys.argv[3]) if len(sys.argv) > 3 else 35
ref = nib.load(f'{C.WS}/data/ds008771/sub-03_ses-01_space-dwi_desc-dktaparcaseg_dseg.nii.gz')
dst = f'{C.WS}/results/sk_ds008771_{model}_mask_full_z{z}_noiseless'
os.makedirs(dst, exist_ok=True)
for f in glob.glob(f'{src}/{model}_*.nii.gz'):
    a = np.asarray(nib.load(f).dataobj, np.float32)
    out = np.full(ref.shape[:3] + a.shape[3:], np.nan, np.float32)
    out[:, :, z] = a[:, :, 0]
    nib.save(nib.Nifti1Image(out, ref.affine), f'{dst}/{os.path.basename(f)}')
t = json.load(open(f'{src}/timing.json'))
t['host'] = 'neuron (24 cores; slice-only copy of the DWI)'
json.dump(t, open(f'{dst}/timing.json', 'w'), indent=1)
print(model, 'imported', len(glob.glob(f'{src}/{model}_*.nii.gz')), 'maps')
