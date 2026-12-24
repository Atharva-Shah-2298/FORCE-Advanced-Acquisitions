"""Subject 2: Szczepankiewicz DIB2019 in-vivo brain (github
filip-szczepankiewicz/Szczepankiewicz_DIB_2019, BSD-3-Clause), motion-corrected
merged LTE/PTE/STE series (MD-dMRI/BRAIN_FWF_MERGED_mc.nii.gz, 377 volumes,
exact b-tensors from the xps.mat), brain mask DiB_mask.nii.gz.

Writes transfer/orig/prep.npz in the subject-1 format (vox, mask, bvals,
bvecs, btens, block, wm, gm, csf, sigma_res) and transfer/orig/qti_maps.npz
(DIPY QTI WLS and SDPdc = QTI+ on the evaluation slice; NaN elsewhere).
Tissue masks from DTI on b0 + LTE b <= 1400 with the subject-1 thresholds.

Usage: prep_dib.py EVAL_Z NCPU
"""

import os
import sys
import time

import nibabel as nib
import numpy as np
import scipy.io as sio
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qti_force as qf  # noqa: E402
from dipy.core.gradients import gradient_table  # noqa: E402
from dipy.reconst.dti import TensorModel  # noqa: E402
from dipy.reconst.qti import QtiFit, QtiModel  # noqa: E402

T = ""  # PUT PATH HERE: folder for the second subject (Szczepankiewicz et al. 2019 data)
z_eval, ncpu = int(sys.argv[1]), int(sys.argv[2])
xps = sio.loadmat(f"{T}/data/BRAIN_FWF_MERGED_mc_xps.mat")["xps"][0, 0]
bt6 = xps["bt"]
s2 = np.sqrt(2.0)
B = np.zeros((len(bt6), 3, 3))
B[:, 0, 0], B[:, 1, 1], B[:, 2, 2] = bt6[:, 0], bt6[:, 1], bt6[:, 2]
B[:, 0, 1] = B[:, 1, 0] = bt6[:, 3] / s2
B[:, 0, 2] = B[:, 2, 0] = bt6[:, 4] / s2
B[:, 1, 2] = B[:, 2, 1] = bt6[:, 5] / s2
B /= 1e6  # s/m^2 -> s/mm^2
bvals = xps["b"].ravel() / 1e6
b_delta = np.round(xps["b_delta"].ravel(), 2)
u = np.array(xps["u"], dtype=np.float64)
u[~np.isfinite(u).all(axis=1)] = [0.0, 0.0, 1.0]
block = np.where(bvals < 50, "b0L", np.where(b_delta == 1.0, "lte",
                                             np.where(b_delta == -0.5, "pte", "ste")))
lam = np.linalg.eigvalsh(B)
asym = np.minimum(np.abs(lam[:, 0] - lam[:, 1]), np.abs(lam[:, 1] - lam[:, 2]))
print("b-tensor axisymmetry max |dlambda|/b:", float(np.max(asym[bvals > 50] / bvals[bvals > 50])))
for g in ("lte", "pte", "ste"):
    m = block == g
    print(g, {int(b): int(((np.abs(bvals - b) < 50) & m).sum())
              for b in np.unique(np.round(bvals[m], -2))})
print("b0:", int((block == "b0L").sum()))

img = nib.load(f"{T}/data/BRAIN_FWF_MERGED_mc.nii.gz")
data = np.asarray(img.dataobj, dtype=np.float32)
mask = nib.load(f"{T}/data/DiB_mask.nii.gz").get_fdata() > 0.5
vox = data[mask]
z = np.nonzero(mask)[2]
print("mask voxels", vox.shape, "slices", int(z.min()), int(z.max()), "eval slice", z_eval,
      int((z == z_eval).sum()))
gtab = gradient_table(bvals, bvecs=u, btens=B, b0_threshold=50)
cols = (block == "b0L") | ((block == "lte") & (bvals < 1500))
tf = TensorModel(gradient_table(bvals[cols], bvecs=u[cols], b0_threshold=50)).fit(vox[:, cols])
fa, md = np.nan_to_num(tf.fa), np.nan_to_num(tf.md)
wm = (fa > 0.35) & (md < 1.1e-3)
gm = (fa < 0.2) & (md > 0.6e-3) & (md < 1.2e-3)
csf = md > 2.0e-3
es = z == z_eval
print("eval-slice tissue", {"WM": int((wm & es).sum()), "GM": int((gm & es).sum()),
                            "CSF": int((csf & es).sum())})

t0 = time.time()
V = vox[es].astype(np.float64)
p_wls = QtiModel(gtab, fit_method="WLS").fit(V).params
t_wls = time.time() - t0
res = V - QtiFit(p_wls).predict(gtab)
sig = float(np.sqrt(np.median(np.sum(res**2, 1)) / (V.shape[1] - 28)))
s0 = V[:, block == "b0L"].mean(1)
print(f"QTI-WLS slice {t_wls:.1f}s; sigma {sig:.1f}; SNR(b0) WM "
      f"{np.median(s0[wm[es]]) / sig:.0f}, GM {np.median(s0[gm[es]]) / sig:.0f}")


def _fit(m, v):
    return m.fit(v).params


t0 = time.time()
m = QtiModel(gtab, fit_method="SDPdc", cvxpy_solver="CLARABEL")
ch = np.array_split(np.arange(len(V)), ncpu * 8)
p_sdp = np.concatenate(Parallel(n_jobs=ncpu)(delayed(_fit)(m, V[c]) for c in ch))
t_sdp = time.time() - t0
print(f"QTI+ (SDPdc) slice {len(V)} voxels: {t_sdp:.0f}s on {ncpu} cores")
out = {}
for tag, p in (("wls", p_wls), ("sdp", p_sdp)):
    met = qf.qti_metrics(p)
    for k, v in met.items():
        full = np.full(len(vox), np.nan, np.float32)
        full[es] = v
        out[f"{tag}_{k}"] = full
np.savez(f"{T}/orig/prep.npz", vox=vox, mask=mask, affine=img.affine, bvals=bvals, bvecs=u,
         btens=B, block=block, wm=wm, gm=gm, csf=csf, fa_dti=fa, md_dti=md, sigma_res=sig,
         z_eval=z_eval)
np.savez(f"{T}/orig/qti_maps.npz", **out, t_wls_slice=t_wls, t_sdp_slice=t_sdp, cores=ncpu)
print("ALL DONE")
