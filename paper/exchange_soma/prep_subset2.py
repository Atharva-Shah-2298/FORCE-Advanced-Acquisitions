"""Smaller toolbox subset for the slow SMEX/SANDIX NLS on ds008771: the display slice (GM+WM ROI)
plus 1500 random cortical and 700 random WM voxels (drawn from the first subset)."""
import nibabel as nib
import numpy as np

import common as C

D = f'{C.WS}/data/ds008771'
img = nib.load(f'{D}/mask_subset.nii.gz')
sub = np.asarray(img.dataobj).astype(bool)
roi = np.asarray(nib.load(f'{D}/mask_roi.nii.gz').dataobj).astype(bool)
seg = np.asarray(nib.load(f'{D}/sub-03_ses-01_space-dwi_desc-dktaparcaseg_dseg.nii.gz').dataobj).astype(int)
z = int(np.load(f'{C.WS}/results/real_ds008771_input.npz')['z_disp'])
ctx, wm = (seg >= 1000) & (seg < 3000), np.isin(seg, [2, 41])
out = np.zeros_like(sub)
out[:, :, z] = roi[:, :, z]
rng = np.random.default_rng(11)
for m, n in ((ctx, 1500), (wm, 700)):
    idx = np.flatnonzero(m & sub & ~out)
    out.flat[rng.choice(idx, n, replace=False)] = True
nib.save(nib.Nifti1Image(out.astype(np.uint8), img.affine), f'{D}/mask_subset2.nii.gz')
print('n', int(out.sum()), 'slice', int(roi[:, :, z].sum()))
print('ALL DONE')
