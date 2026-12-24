"""Assemble deliver/timings.json (step -> seconds, cores, gpu) and a cross-species summary."""
import json
import os
import sys

from common import p, ROOT

SOURCES = {
    "mouse": {"source": "Duke CIVM N54900 (Badea et al.), ex vivo C57BL/6 mouse, Fomblin; copy on $FORCE_AA_WORK/mice_data (Patch2Self-denoised)",
              "license": "lab-internal copy (CIVM); confirm sharing terms before redistribution", "vivo": "ex vivo"},
    "macaque": {"source": "DRCMR E4520 rhesus ex vivo (Dyrby et al. 2011 pipeline), 1 mm version; $FORCE_AA_DATA/Rhesus_macaque/dwi_DRCMR_E4520_Resolution_1mm.zip",
                "license": "DRCMR MAP datasets (cite Dyrby et al. 2011, HBM); lab copy", "vivo": "ex vivo"},
    "rat": {"source": "Utrecht post-mortem rat connectome, RCR01 (Sinke et al. 2018, BSF), Zenodo 10.5281/zenodo.11119038",
            "license": "CC-BY-4.0", "vivo": "ex vivo (perfusion-fixed, in skull, Fomblin)"},
    "pig": {"source": "Japanese wild boar (Sus scrofa leucomystax), sub-51JBoar, OpenNeuro ds005431 'Animal Brain Collection Project' v1.3.0",
            "license": "CC0", "vivo": "ex vivo (PFA-fixed, Gd-PBS soaked, Fluorinert)"},
}


def main(species):
    summary = {}
    for sp in species:
        raw = json.load(open(p(sp, "timings_raw.json")))
        info = json.load(open(p(sp, "prep", "prep_info.json")))
        tr = json.load(open(p(sp, "tracking", "tracking_info.json")))
        n = raw["force_fit_voxels"]
        t = {
            "dti_comparator_fit": {"seconds": raw["dti_fit_s"], "cores": raw["dti_cores"], "gpu": False, "voxels": raw["dti_voxels"]},
            "library_generation": {"seconds": raw["library_generation_s"], "cores": raw["library_generation_cores"], "gpu": False,
                                   "atoms": raw["library_atoms"], "volumes": raw["library_volumes"],
                                   "note": "dipy 1.13.0.dev0+git20261105 (pre-PR#4362, no Chebyshev tabulation), incl. DTI labels"},
            "force_matching": {"seconds": raw["force_fit_s"], "cores": raw["force_fit_cores"], "gpu": False, "voxels": n,
                               "vox_per_s": raw["force_fit_vox_per_s"],
                               "note": "FORCEModel.fit engine=ray, 12 workers x 1 BLAS thread, posterior mode k=50 beta=2000, incl. per-parameter IQR/KDE uncertainty"},
            "force_peaks": {"seconds": raw["force_peaks_s"], "cores": 1, "gpu": False},
            "tracking": {"seconds": raw["tracking_s"], "cores": raw["tracking_cores"], "gpu": False,
                         "streamlines_raw": tr["n_streamlines_raw"], "streamlines_kept": tr["n_streamlines"], "seeds": tr["n_seeds"]},
            "render": {"seconds": raw.get("render_s"), "cores": 1, "gpu": "RTX 2000 Ada (wgpu/Vulkan offscreen)",
                       "streamlines_rendered": raw.get("render_streamlines")},
        }
        if "split_half" in raw:
            t["split_half"] = {"seconds": sum(raw["split_half"].values()), "cores": 14, "gpu": False,
                               "parts": raw["split_half"]}
        t["host"] = "neuron (24-core, RTX 2000 Ada 16 GB, 62 GB RAM); budget 14 cores"
        json.dump(t, open(p(sp, "deliver", "timings.json"), "w"), indent=2)
        mpath = p(sp, "deliver", "metrics.json")
        met = json.load(open(mpath))
        for extra in ("split_half", "prior_swap"):
            ep = p(sp, "deliver", f"{extra}.json")
            if os.path.exists(ep):
                met[extra] = json.load(open(ep))
        met["source"] = SOURCES[sp]
        json.dump(met, open(mpath, "w"), indent=2)
        summary[sp] = {**SOURCES[sp], "voxel_mm": info["voxel_mm"], "shape": info["shape"][:3],
                       "shells_bval_count": info["shells_bval_count"], "n_volumes": info["n_volumes"],
                       "mask_voxels": info["mask_voxels"], "priors_used": info["priors_used"],
                       "priors_source": info["priors_source"], "gradient_check": info["gradient_check"],
                       "library_generation_s": raw["library_generation_s"],
                       "force_fit_s": raw["force_fit_s"], "force_vox_per_s": raw["force_fit_vox_per_s"],
                       "tracking_s": raw["tracking_s"], "streamlines": tr["n_streamlines"],
                       "tracking_rule": {k: tr[k] for k in ("seed_rule", "stop", "step_mm", "max_angle_deg", "min_length_mm")}}
    json.dump(summary, open(os.path.join(ROOT, "species_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
