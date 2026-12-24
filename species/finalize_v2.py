"""Merge provenance into tracking_v2_info.json and write the compressed delivery copy.

Adds the v1 (EuDX) diagnosis, the posterior-ODF refit record (fit_odf.py) and a
compressed copy of the cleaned tractogram (dipy compress_streamlines, max deviation
0.1 voxel) used for the local delivery; the uncompressed .trx stays on neuron.
"""
import json
import os
import sys
import time

import nibabel as nib
import numpy as np

from dipy.io.stateful_tractogram import Space, StatefulTractogram
from dipy.io.streamline import load_tractogram, save_tractogram
from dipy.tracking.streamline import Streamlines
from dipy.tracking.streamlinespeed import compress_streamlines

from common import p


def main(sp):
    d = p(sp, "tracking_v2")
    ip = f"{d}/tracking_v2_info.json"
    info = json.load(open(ip))
    info["diagnosis_v1_eudx"] = json.load(open(p(sp, "tracking", "diagnosis_v1.json")))
    info["v1_tracking_info"] = json.load(open(p(sp, "tracking", "tracking_info.json")))
    odf = json.load(open(p(sp, "force", "odf_sh8_info.json")))
    info["posterior_odf_refit"] = odf
    t = time.perf_counter()
    sft = load_tractogram(f"{d}/force_odf_det_clean.trx", "same", bbox_valid_check=False)
    sft.to_rasmm()
    vs = float(np.mean(nib.affines.voxel_sizes(sft.affine)))
    tol = 0.1 * vs
    comp = Streamlines(compress_streamlines(sft.streamlines, tol_error=tol))
    out = StatefulTractogram(comp, sft, Space.RASMM)
    save_tractogram(out, f"{d}/force_odf_det_clean_compressed.trx", bbox_valid_check=False)
    info["delivery_copy"] = {
        "file": "force_odf_det_clean_compressed.trx",
        "method": f"dipy.tracking.streamlinespeed.compress_streamlines, tol_error={tol:.4g} mm (0.1 voxel)",
        "points_full": int(len(sft.streamlines.get_data())), "points_compressed": int(len(comp.get_data())),
        "n_streamlines": int(len(comp)), "time_s": time.perf_counter() - t,
        "full_resolution_file_on_neuron": f"neuron:{d}/force_odf_det_clean.trx",
    }
    tt = info["timings_s"]
    info["timings_s_summary"] = {
        "posterior_odf_refit_library_generation_s": odf["library_generation_s"],
        "posterior_odf_refit_matching_s": odf["fit_s"], "posterior_odf_refit_cores": odf["fit_cores"],
        "posterior_odf_sh_conversion_s": odf["sh_conversion_s"],
        "tracking_setup_s": tt["setup"], "tracking_s": tt["tracking"],
        "tracking_cores": tt["tracking_workers"], "cleaning_s": tt["cleaning"],
        "render_s_all_12_pngs": info["render_info"]["render_s"],
    }
    json.dump(info, open(ip, "w"), indent=2)
    print(sp, json.dumps(info["delivery_copy"]))


if __name__ == "__main__":
    for s in sys.argv[1:]:
        main(s)
