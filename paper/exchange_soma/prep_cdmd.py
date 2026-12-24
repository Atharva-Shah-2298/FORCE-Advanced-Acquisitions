"""CDMD (Tian 2022) sub_012 magnitude data, Delta = 19 ms block only (SANDI's t_d <= 20 ms regime;
as Mezzano 2026): the 50 b0 + 8 Delta=19 shells. Low-b (b <= 0.8) MP-PCA noise map (MRtrix
dwidenoise), cortical ribbon / cerebral WM from the released dwi-space aparc+aseg, toolbox powder
average + normalised sigma."""
import json
import os
import subprocess

import nibabel as nib
import numpy as np

import common as C
from graymatter_swissknife.powderaverage.powderaverage import powder_average, normalize_sigma, save_data_as_npz

D = f'{C.WS}/data/cdmd'
img = nib.load(f'{D}/sub_012_dwi.nii.gz')
b = np.loadtxt(f'{D}/sub_012_dwi.bval').ravel()
dl = np.loadtxt(f'{D}/sub_012_dwi.delta').ravel()
keep = (b == 0) | (dl == 19)
X = np.asarray(img.dataobj, dtype=np.float32)[..., keep]
nib.save(nib.Nifti1Image(X, img.affine), f'{D}/d19_dwi.nii.gz')
np.savetxt(f'{D}/d19_bvals_ms.txt', b[keep] / 1000.0, fmt='%.3f')
np.savetxt(f'{D}/d19_delta.txt', np.full(keep.sum(), 19.0), fmt='%.1f')
low = b[keep] <= 800
nib.save(nib.Nifti1Image(X[..., low], img.affine), f'{D}/lowb.nii.gz')
dn = os.path.expandvars('$FORCE_AA_WORK/miniconda3/envs/mrtrix/bin/dwidenoise')
subprocess.run([dn, f'{D}/lowb.nii.gz', f'{D}/lowb_den.nii.gz', '-noise', f'{D}/noisemap.nii.gz',
                '-nthreads', str(C.NCORES), '-force'], check=True)
del X
seg = np.asarray(nib.load(f'{D}/sub_012_dwi_aparc+aseg.nii.gz').dataobj).astype(int)
ctx = (seg >= 1000) & (seg < 3000)
wm = np.isin(seg, [2, 41])
roi = ctx | wm
nib.save(nib.Nifti1Image(roi.astype(np.uint8), img.affine), f'{D}/mask_roi.nii.gz')
z_disp = int(np.argmax(ctx.sum((0, 1))))
sl = np.zeros_like(roi)
sl[:, :, z_disp] = roi[:, :, z_disp]
nib.save(nib.Nifti1Image(sl.astype(np.uint8), img.affine), f'{D}/mask_slice.nii.gz')
out = f'{D}/pa_roi'
os.makedirs(out, exist_ok=True)
dwi = f'{D}/d19_dwi.nii.gz'
pa, bv, dv, um = powder_average(dwi, f'{D}/d19_bvals_ms.txt', f'{D}/d19_delta.txt', f'{D}/mask_roi.nii.gz', out)
ns = normalize_sigma(dwi, f'{D}/noisemap.nii.gz', f'{D}/d19_bvals_ms.txt', out)
npz = np.load(save_data_as_npz(pa, bv, dv, um, out, normalized_sigma_filename=ns))
P = C.PROTO['cdmd']
assert np.allclose(npz['b'], P['b']) and np.allclose(npz['delta'], P['delta']), (npz['b'], npz['delta'])
mask = npz['mask'].astype(bool)
np.savez_compressed(f'{C.WS}/results/real_cdmd_input.npz', Y=npz['signal'].astype(np.float32),
                    sigma=npz['sigma'].astype(np.float32), ijk=np.stack(np.nonzero(mask), 1),
                    ctx=ctx[mask], wm=wm[mask], z_disp=z_disp, shape=np.array(mask.shape))
info = {'n_roi': int(mask.sum()), 'n_ctx': int(ctx[mask].sum()), 'n_wm': int(wm[mask].sum()), 'z_disp': z_disp,
        'n_b0': int((b[keep] == 0).sum()),
        'sigma_norm_median_ctx': float(np.median(npz['sigma'][ctx[mask]])),
        'snr_b0_median_ctx': float(np.median(1 / npz['sigma'][ctx[mask]]))}
json.dump(info, open(f'{C.WS}/results/prep_cdmd.json', 'w'), indent=1)
print(info)
print('ALL DONE')
