"""Wall time of standard DIPY DTI and DKI (WLS) on the 7T whole brain, fit plus the maps FORCE also returns.

DTI: TensorModel(fit_method="WLS").fit -> FA, MD, RD.
DKI: DiffusionKurtosisModel(fit_method="WLS").fit -> FA, MD, RD, MK, AK, RK, KFA (DIPY defaults).
Same data and MindGrab mask as m12; one process, default BLAS threads (as a user would run it).
Usage: m18_time_maps.py DWI BVAL BVEC MASK OUT_JSON
"""
import json
import sys
import time

import nibabel as nib
import numpy as np
from dipy.core.gradients import gradient_table
from dipy.io.gradients import read_bvals_bvecs
import dipy.reconst.dki as dki
import dipy.reconst.dti as dti

dwi, bval, bvec, mpath, out = sys.argv[1:6]
data = np.asanyarray(nib.load(dwi).dataobj, dtype=np.float32)
mask = np.asanyarray(nib.load(mpath).dataobj) > 0
b, v = read_bvals_bvecs(bval, bvec)
gtab = gradient_table(b, bvecs=v)
T = {}

t = time.perf_counter()
tf = dti.TensorModel(gtab, fit_method="WLS").fit(data, mask=mask)
T["dti_fit_s"] = time.perf_counter() - t
_ = tf.fa, tf.md, tf.rd
T["dti_wls_maps_s"] = time.perf_counter() - t
print("DTI", {k: round(x, 1) for k, x in T.items()}, flush=True)

t = time.perf_counter()
kf = dki.DiffusionKurtosisModel(gtab, fit_method="WLS").fit(data, mask=mask)
T["dki_fit_s"] = time.perf_counter() - t
steps = {}
for name, fn in (("fa", lambda: kf.fa), ("md", lambda: kf.md), ("rd", lambda: kf.rd),
                 ("mk", lambda: kf.mk()), ("ak", lambda: kf.ak()), ("rk", lambda: kf.rk()),
                 ("kfa", lambda: kf.kfa)):
    s = time.perf_counter()
    fn()
    steps[name] = round(time.perf_counter() - s, 1)
T["dki_wls_maps_s"] = time.perf_counter() - t
T["dki_map_steps_s"] = steps
print("DKI", T["dki_fit_s"], steps, T["dki_wls_maps_s"], flush=True)
T["voxels"] = int(mask.sum())
json.dump(T, open(out, "w"), indent=1)
print("ALL DONE", flush=True)
