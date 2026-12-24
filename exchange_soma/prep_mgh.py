"""MGH-USC HCP adult diffusion, subject mgh_1010 (preprocessed release; not denoised, Rician floor
present). Low-b (b <= 1 ms/um^2) MP-PCA noise map (MRtrix dwidenoise, as the toolbox README
recommends), DTI masks, subset mask, toolbox powder average + normalised sigma."""
import json
import os
import subprocess

import nibabel as nib
import numpy as np

import common as C
from graymatter_swissknife.powderaverage.powderaverage import powder_average, normalize_sigma, save_data_as_npz

D = f'{C.WS}/data/mgh'
img = nib.load(f'{D}/diff_preproc.nii.gz')
X = np.asarray(img.dataobj, dtype=np.float32)
b = np.loadtxt(f'{D}/bvals.txt').ravel()
b = np.array([0, 1000, 3000, 5000, 10000])[np.argmin(np.abs(b[:, None] - [0, 1000, 3000, 5000, 10000]), 1)] / 1000.0
np.savetxt(f'{D}/bvals_ms.txt', b, fmt='%.1f')
np.savetxt(f'{D}/delta.txt', np.full(len(b), 21.8), fmt='%.1f')

low = b <= 1.0
nib.save(nib.Nifti1Image(X[..., low], img.affine), f'{D}/lowb.nii.gz')
dn = os.path.expandvars('$FORCE_AA_WORK/miniconda3/envs/mrtrix/bin/dwidenoise')
subprocess.run([dn, f'{D}/lowb.nii.gz', f'{D}/lowb_den.nii.gz', '-noise', f'{D}/noisemap.nii.gz',
                '-nthreads', str(C.NCORES), '-force'], check=True)

from dipy.segment.mask import median_otsu  # noqa: E402
from dipy.core.gradients import gradient_table  # noqa: E402
from dipy.reconst.dti import TensorModel  # noqa: E402
bvec = np.loadtxt(f'{D}/bvecs_moco_norm.txt')
bvec = bvec if bvec.shape[-1] == 3 else bvec.T
b0 = X[..., b == 0].mean(-1)
_, brain = median_otsu(b0, median_radius=4, numpass=4)
gt = gradient_table(b[low] * 1000, bvecs=bvec[low], b0_threshold=10)
tf = TensorModel(gt).fit(X[..., low], mask=brain)
FA, MD = np.nan_to_num(tf.fa), np.nan_to_num(tf.md) * 1e3      # um^2/ms
gm = brain & (FA < 0.2) & (MD > 0.5) & (MD < 1.1)
wm = brain & (FA > 0.4)
roi = gm | wm
z_disp = int(np.argmax(gm.sum((0, 1))))
rng = np.random.default_rng(7)
sub = np.zeros_like(roi)
sub[:, :, z_disp] = roi[:, :, z_disp]
for m, n in ((gm, 8000), (wm, 4000)):
    idx = np.flatnonzero(m & ~sub)
    sub.flat[rng.choice(idx, n, replace=False)] = True
for arr, name in ((brain, 'mask_brain'), (roi, 'mask_roi'), (sub, 'mask_subset')):
    nib.save(nib.Nifti1Image(arr.astype(np.uint8), img.affine), f'{D}/{name}.nii.gz')
del X

out = f'{D}/pa_brain'
os.makedirs(out, exist_ok=True)
dwi = f'{D}/diff_preproc.nii.gz'
pa, bv, dl, um = powder_average(dwi, f'{D}/bvals_ms.txt', f'{D}/delta.txt', f'{D}/mask_brain.nii.gz', out)
ns = normalize_sigma(dwi, f'{D}/noisemap.nii.gz', f'{D}/bvals_ms.txt', out)
npz = np.load(save_data_as_npz(pa, bv, dl, um, out, normalized_sigma_filename=ns))
P = C.PROTO['mgh']
assert np.allclose(npz['b'], P['b']) and np.allclose(npz['delta'], P['delta']), (npz['b'], npz['delta'])
mask = npz['mask'].astype(bool)
np.savez_compressed(f'{C.WS}/results/real_mgh_input.npz', Y=npz['signal'].astype(np.float32),
                    sigma=npz['sigma'].astype(np.float32), ijk=np.stack(np.nonzero(mask), 1),
                    gm=gm[mask], wm=wm[mask], sub=sub[mask], fa=FA[mask], md=MD[mask],
                    z_disp=z_disp, shape=np.array(mask.shape))
info = {'n_brain': int(mask.sum()), 'n_gm': int(gm[mask].sum()), 'n_wm': int(wm[mask].sum()),
        'n_subset': int(sub[mask].sum()), 'z_disp': z_disp,
        'n_dirs': {str(v): int((b == v).sum()) for v in np.unique(b)},
        'sigma_norm_median_gm': float(np.median(npz['sigma'][gm[mask]])),
        'snr_b0_median_gm': float(np.median(1 / npz['sigma'][gm[mask]]))}
json.dump(info, open(f'{C.WS}/results/prep_mgh.json', 'w'), indent=1)
print(info)
print('ALL DONE')
