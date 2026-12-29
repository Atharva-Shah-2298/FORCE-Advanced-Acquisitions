# Scripts and results of the paper

These are the scripts as used for the paper: whole brains, timings, 7 T, tractography, ADNI4. They need the full datasets
and hours of computing. To simulate, match and check the results, use the folders at the top of the repository.

| Folder | Content | Figures |
| --- | --- | --- |
| `qti/` | Tensor-valued encoding | 1, 2a, 2d, ED 1 |
| `exchange_soma/` | NEXI, SMEX, SANDI, SANDIX against graymatter_swissknife | 1, 2a, ED 2, ED 3 |
| `ivim/` | IVIM against DIPY's fits | 1, 2a, ED 4 |
| `species/` | Mouse, rat, pig, macaque | 2c, ED 5 |
| `seven_tesla/` | 7 T against DTI, DKI and MSMT-CSD | 2c, 2d, ED 6 |
| `uguide/` | NEXI with µGUIDE (release 7415c96, unmodified) | 2a |
| `disease/` | ADNI4 effect sizes | 2e, 2f |
| `timing/` | Timing of the HCP brain and the QTI reference fits | 2a |
| `figures/` | Figure scripts; `panels_fig2.py` needs only `data/` | all |
| `data/` | Timings, metrics and group-level statistics | |

## Setup

- Paths are left empty. Search for `PUT PATH HERE`: the comment on that line says which data go there
- Extra packages: `ray`, `psutil`, `threadpoolctl`, `tqdm`, `svgutils`, `fury`, `h5py`, `scikit-image`, `cvxpy`

DIPY: the version in `requirements.txt`. Exception: the scripts for the earlier 2-million-simulation QTI library (`gen_lib.py`,
`qti_force.py`, `sim.py`, `validate_gen.py`, for Fig. 1e, Fig. 2d and Extended Data Fig. 1b-d) were run
with DIPY commit 631bda8, before the Chebyshev generator, and need its function `dipy.sims._multi_tensor_omp.multi_tensor`.

Wall times were measured on one Intel i7-13700 with 12 worker processes and one BLAS thread per process. The grey-matter
toolbox was timed on one full slice and its rate applied to the whole-brain voxel count.

## Data

| Data | Source |
| --- | --- |
| Linear and planar encoding, human | DIPY `qte_lte_pte` |
| Linear, planar and spherical encoding, human | Szczepankiewicz et al. 2019 |
| Exchange protocol, human | OpenNeuro ds008771 |
| Connectome Diffusion Microstructure Dataset, MGH-USC HCP, HCP | From their providers |
| IVIM | DIPY `ivim` |
| 7 T, human | Chris Rorden, University of South Carolina (rorden@sc.edu), on request |
| ADNI4 | [adni.loni.usc.edu](https://adni.loni.usc.edu), by application; only group-level statistics are stored here |

Derived maps are available from Atharva Shah (athshah@iu.edu) on request.
