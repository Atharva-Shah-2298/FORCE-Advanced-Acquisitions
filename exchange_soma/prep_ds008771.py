"""ds008771 sub-03 ses-01: masks (DKT cortical ribbon / cerebral WM), subset masks for the
toolbox runs, and the toolbox's own powder average + normalised sigma on the full ROI."""
import json
import os

import nibabel as nib
import numpy as np

import common as C
from graymatter_swissknife.powderaverage.powderaverage import powder_average, normalize_sigma, save_data_as_npz

D = f'{C.WS}/data/ds008771'
pre = f'{D}/sub-03_ses-01_'
dwi = pre + 'desc-preproc_dwi.nii.gz'
b = np.loadtxt(pre + 'desc-preproc_dwi.bval') / 1000.0
np.savetxt(f'{D}/bvals_ms.txt', b, fmt='%.4f')
np.savetxt(f'{D}/delta.txt', np.loadtxt(pre + 'desc-preproc_dwi.delta'), fmt='%.1f')

segimg = nib.load(pre + 'space-dwi_desc-dktaparcaseg_dseg.nii.gz')
seg = np.asarray(segimg.dataobj).astype(int)
ctx = (seg >= 1000) & (seg < 3000)
wm = np.isin(seg, [2, 41])
roi = ctx | wm
z_disp = int(np.argmax(ctx.sum((0, 1))))
rng = np.random.default_rng(7)
sub = np.zeros_like(roi)
sub[:, :, z_disp] = roi[:, :, z_disp]
for m, n in ((ctx, 6000), (wm, 3000)):
    idx = np.flatnonzero(m & ~sub)
    sub.flat[rng.choice(idx, n, replace=False)] = True


def save(arr, name):
    nib.save(nib.Nifti1Image(arr.astype(np.uint8), segimg.affine), f'{D}/{name}.nii.gz')


save(roi, 'mask_roi')
save(sub, 'mask_subset')
out = f'{D}/pa_roi'
os.makedirs(out, exist_ok=True)
pa, bv, dl, um = powder_average(dwi, f'{D}/bvals_ms.txt', f'{D}/delta.txt', f'{D}/mask_roi.nii.gz', out)
ns = normalize_sigma(dwi, pre + 'desc-noisemap_dwi.nii.gz', f'{D}/bvals_ms.txt', out)
npz = np.load(save_data_as_npz(pa, bv, dl, um, out, normalized_sigma_filename=ns))
P = C.PROTO['ds008771']
assert np.allclose(npz['b'], P['b']) and np.allclose(npz['delta'], P['delta']), (npz['b'], npz['delta'])
mask = npz['mask'].astype(bool)
ijk = np.stack(np.nonzero(mask), 1)
np.savez_compressed(f'{C.WS}/results/real_ds008771_input.npz', Y=npz['signal'].astype(np.float32),
                    sigma=npz['sigma'].astype(np.float32), ijk=ijk, ctx=ctx[mask], wm=wm[mask],
                    sub=sub[mask], seg=seg[mask], z_disp=z_disp, shape=np.array(mask.shape))
info = {'n_roi': int(mask.sum()), 'n_ctx': int(ctx[mask].sum()), 'n_wm': int(wm[mask].sum()),
        'n_subset': int(sub[mask].sum()), 'z_disp': z_disp,
        'sigma_norm_median_ctx': float(np.median(npz['sigma'][ctx[mask]])),
        'snr_b0_median_ctx': float(np.median(1 / npz['sigma'][ctx[mask]]))}
json.dump(info, open(f'{C.WS}/results/prep_ds008771.json', 'w'), indent=1)
print(info)
print('ALL DONE')
