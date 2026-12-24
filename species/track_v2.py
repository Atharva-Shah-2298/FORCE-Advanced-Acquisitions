"""Tractography v2: deterministic tracking on the FORCE posterior fODF + cleaning.

Same recipe for every species; only lengths/distances scale with brain size (E = largest
bounding-box extent of the brain tissue mask, mm).

Directions: SH (order 8) of the FORCE posterior ODF (k=50 neighbours, softmax weights,
fit_odf.py). DIPY LocalTracking + DeterministicMaximumDirectionGetter (sphere repulsion724,
max angle 30 deg, pmf threshold 0.1 of the max-normalised posterior ODF), step 0.5 voxel.
Tissue (FORCE maps only):
  brain   = largest connected component of (mask & FORCE FW < 0.5), holes filled,
            eroded by 2 voxels (tracking domain);
  go      = brain & FORCE FW < 0.5 & FORCE FA >= 0.8 x T  (T = Otsu threshold of FORCE FA in brain)
  seeds   = brain & FORCE FW < 0.2 & FORCE FA >= 1.2 x T & FORCE WM fraction >= Otsu(WM fraction)
Cleaning: length in [0.10 E, 2 E]; every point inside the brain eroded by 1 voxel (one voxel
of tolerance for the terminal step and the trilinear interpolation of the stopping map);
QuickBundles (MDF threshold 0.02 E, 20 points) clusters with < 10 streamlines removed.
"""
import json
import multiprocessing as mp
import os
import sys
import time

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu

from dipy.data import get_sphere
from dipy.direction import DeterministicMaximumDirectionGetter
from dipy.io.stateful_tractogram import Space, StatefulTractogram
from dipy.io.streamline import save_tractogram
from dipy.segment.clustering import QuickBundles
from dipy.segment.featurespeed import ResampleFeature
from dipy.segment.metricspeed import AveragePointwiseEuclideanMetric
from dipy.tracking.local_tracking import LocalTracking
from dipy.tracking.stopping_criterion import ThresholdStoppingCriterion
from dipy.tracking.streamline import Streamlines, length
from dipy.tracking.utils import random_seeds_from_mask

from common import p

P = {
    "odf": "FORCE posterior ODF (k=50, beta=2000), SH order 8 descoteaux07 legacy (force/odf_sh8.nii)",
    "tracker": "dipy.tracking.local_tracking.LocalTracking",
    "direction_getter": "DeterministicMaximumDirectionGetter.from_shcoeff",
    "dg_sphere": "repulsion724",
    "max_angle_deg": 30.0,
    "pmf_threshold": 0.1,
    "step_vox": 0.5,
    "fw_brain_max": 0.5,
    "erode_vox": 2,
    "check_erode_vox": 1,
    "stop_fa_factor_of_otsu": 0.8,
    "seed_fa_factor_of_otsu": 1.2,
    "seed_fw_max": 0.2,
    "seed_wm_min": "otsu(FORCE wm_fraction in brain)",
    "n_seeds": int(os.environ.get("TRACK_SEEDS", "500000")),
    "random_seed": 2298,
    "min_len_frac_E": 0.10,
    "max_len_frac_E": 2.0,
    "qb_threshold_frac_E": 0.02,
    "qb_points": 20,
    "qb_min_cluster_size": 10,
    "workers": int(os.environ.get("TRACK_WORKERS", "14")),
}
_G = {}


def _track(seeds):
    lt = LocalTracking(_G["dg"], _G["sc"], seeds, _G["affine"], step_size=_G["step"],
                       maxlen=_G["maxlen"], return_all=True, random_seed=P["random_seed"])
    return [s.astype(np.float32) for s in lt]


def brain_mask(mask, fw, erode):
    t = mask & (fw < P["fw_brain_max"])
    lab, _ = ndi.label(t)
    sz = np.bincount(lab.ravel())
    sz[0] = 0
    b = ndi.binary_fill_holes(lab == sz.argmax())
    return ndi.binary_erosion(b, iterations=erode) if erode else b


def main(sp):
    T0 = time.perf_counter()
    f = p(sp, "force")
    out = p(sp, "tracking_v2")
    os.makedirs(out, exist_ok=True)
    ref = nib.load(f"{f}/fa.nii.gz")
    affine = ref.affine
    vs = float(np.mean(nib.affines.voxel_sizes(affine)))
    L = lambda n: nib.load(f"{f}/{n}.nii.gz").get_fdata(dtype=np.float32)
    fa, wm, fw = L("fa"), L("wm_fraction"), L("csf_fraction")
    mask = nib.load(p(sp, "prep", "mask.nii.gz")).get_fdata() > 0
    full = brain_mask(mask, fw, 0)
    brain = brain_mask(mask, fw, P["erode_vox"])
    check = brain_mask(mask, fw, P["check_erode_vox"])
    E = float(np.ptp(np.argwhere(full), axis=0).max() * vs)
    T = float(threshold_otsu(fa[full]))
    Tw = float(threshold_otsu(wm[full]))
    go = brain & (fw < P["fw_brain_max"]) & (fa >= P["stop_fa_factor_of_otsu"] * T)
    seedm = go & (fw < P["seed_fw_max"]) & (fa >= P["seed_fa_factor_of_otsu"] * T) & (wm >= Tw)
    metric = np.where(go, fa, 0).astype(np.float64)
    sc = ThresholdStoppingCriterion(metric, P["stop_fa_factor_of_otsu"] * T)
    sh = np.asarray(nib.load(f"{f}/odf_sh8.nii").dataobj, dtype=np.float64)
    dg = DeterministicMaximumDirectionGetter.from_shcoeff(
        sh, max_angle=P["max_angle_deg"], sphere=get_sphere(name=P["dg_sphere"]),
        pmf_threshold=P["pmf_threshold"])
    del sh
    step = P["step_vox"] * vs
    seeds = random_seeds_from_mask(seedm, affine, seeds_count=P["n_seeds"],
                                   seed_count_per_voxel=False, random_seed=P["random_seed"])
    _G.update(dg=dg, sc=sc, affine=affine, step=step,
              maxlen=int(np.ceil(P["max_len_frac_E"] * E / step)) + 1)
    t_setup = time.perf_counter() - T0

    t = time.perf_counter()
    chunks = np.array_split(seeds, P["workers"] * 8)
    with mp.get_context("fork").Pool(P["workers"]) as pool:
        res = pool.map(_track, chunks, chunksize=1)
    sl = Streamlines([s for r in res for s in r])
    del res
    t_track = time.perf_counter() - t

    counts = {"raw": len(sl)}
    t = time.perf_counter()
    lens = length(sl)
    lmin, lmax = P["min_len_frac_E"] * E, P["max_len_frac_E"] * E
    sl = sl[np.flatnonzero((lens >= lmin) & (lens <= lmax))]
    counts["after_length"] = len(sl)
    inv = np.linalg.inv(affine)
    ijk = np.rint(sl.get_data() @ inv[:3, :3].T + inv[:3, 3]).astype(np.int64)
    inside = np.all((ijk >= 0) & (ijk < np.array(check.shape)), axis=1)
    ijk = np.clip(ijk, 0, np.array(check.shape) - 1)
    inside &= check[tuple(ijk.T)]
    offs = np.concatenate([[0], np.cumsum(sl._lengths)]).astype(np.int64)
    ok = np.add.reduceat((~inside).astype(np.int64), offs[:-1]) == 0
    sl = sl[np.flatnonzero(ok)]
    counts["after_inside_brain_eroded_1vox"] = len(sl)
    qb_thr = P["qb_threshold_frac_E"] * E
    qb = QuickBundles(threshold=qb_thr, metric=AveragePointwiseEuclideanMetric(
        ResampleFeature(nb_points=P["qb_points"])))
    clusters = qb.cluster(sl)
    keep = np.sort(np.concatenate([np.asarray(c.indices) for c in clusters
                                   if len(c) >= P["qb_min_cluster_size"]]))
    counts["qb_clusters"] = len(clusters)
    counts["qb_clusters_kept"] = int(sum(len(c) >= P["qb_min_cluster_size"] for c in clusters))
    sl = sl[keep]
    counts["after_qb_small_cluster_removal"] = len(sl)
    t_clean = time.perf_counter() - t

    t = time.perf_counter()
    sft = StatefulTractogram(sl, ref, Space.RASMM)
    save_tractogram(sft, f"{out}/force_odf_det_clean.trx", bbox_valid_check=False)
    t_save = time.perf_counter() - t
    lf = length(sl)
    info = {
        "species": sp, "method": __doc__.strip(), "params": P,
        "voxel_mm": vs, "brain_extent_E_mm": E,
        "otsu_force_fa": T, "stop_force_fa": P["stop_fa_factor_of_otsu"] * T,
        "seed_force_fa": P["seed_fa_factor_of_otsu"] * T, "otsu_force_wm_fraction": Tw,
        "step_mm": step, "min_length_mm": lmin, "max_length_mm": lmax,
        "qb_threshold_mm": qb_thr, "maxlen_steps": _G["maxlen"],
        "voxels": {"mask": int(mask.sum()), "brain": int(full.sum()),
                   "brain_eroded_2vox": int(brain.sum()), "brain_eroded_1vox": int(check.sum()), "go": int(go.sum()), "seed": int(seedm.sum())},
        "n_seeds": int(len(seeds)), "counts": counts,
        "length_mm_p10_50_90_final": [float(x) for x in np.percentile(lf, [10, 50, 90])],
        "timings_s": {"setup": t_setup, "tracking": t_track, "tracking_workers": P["workers"],
                      "cleaning": t_clean, "save": t_save},
    }
    json.dump(info, open(f"{out}/tracking_v2_info.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in info.items() if k not in ("method", "params")}, indent=1))
    print("ALL DONE")


if __name__ == "__main__":
    main(sys.argv[1])
