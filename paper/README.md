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

- `FORCE_AA_WORK`: environment variable, working folder for inputs, libraries and results
- `FORCE_AA_DATA`: environment variable, folder with the downloaded datasets
- Extra packages: `ray`, `psutil`, `threadpoolctl`, `tqdm`, `svgutils`, `fury`, `h5py`, `scikit-image`, `cvxpy`

DIPY version:

| Scripts | DIPY |
| --- | --- |
| `qti/qti_master_btens.py` | `pip install "git+https://github.com/Atharva-Shah-2298/dipy.git@force-btensor-table"` (needs a C compiler) |
| Other `qti/` scripts | 1.13.0.dev0 at commit 631bda8. They replace the function `dipy.sims._multi_tensor_omp.multi_tensor`, which is also in release 1.12.1 but was later removed from the development version |
| All others | 1.13.0.dev0 (DIPY master) |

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
