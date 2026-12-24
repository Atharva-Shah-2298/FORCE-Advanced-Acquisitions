# FORCE for advanced diffusion MRI acquisitions

Code and summary results for applying [FORCE](https://github.com/Atharva-Shah-2298/FORCE) to diffusion MRI
models and acquisitions beyond the standard library: tensor-valued encoding (QTI), water exchange and cell
bodies in grey matter (NEXI, SMEX, SANDI, SANDIX), blood perfusion (IVIM), 7 T, and ex vivo brains of four
species. The matching engine is the one in [DIPY](https://dipy.org); only the simulated library changes.

Manuscript in preparation: A. J. Shah, A. Ramirez-Manzanares, R. Neto Henriques, C. Rorden, E. Garyfallidis.

## Install

```bash
# DIPY development version (1.13.0.dev0) with b-tensor encoding in the FORCE simulator
pip install "git+https://github.com/Atharva-Shah-2298/dipy.git@force-btensor-table"
pip install -r requirements.txt
```

The branch is the DIPY build used for the paper (1.13.0.dev0 with pull requests 4362, 4363 and 4364, since merged
into DIPY master) plus one commit, also stored here as `dipy/0001-force-btensor-table.patch`. Only the QTI scripts
need that commit; the others run on DIPY master.

## Example: IVIM

A new model needs a simulated library and the names of its parameters. `ivim/force_ivim.py` is the shortest case:

```python
import sys; sys.path.insert(0, "ivim")
import numpy as np
from dipy.core.gradients import gradient_table
from force_ivim import IvimFORCEModel, generate_ivim_library

bvals = np.array([0, 10, 20, 40, 60, 100, 200, 400, 700, 1000.0])
bvecs = np.tile([1.0, 0, 0], (len(bvals), 1)); bvecs[0] = 0
gtab = gradient_table(bvals, bvecs=bvecs, b0_threshold=0)
library = generate_ivim_library(bvals, 500_000, f_bounds=(0, 0.2), x_bounds=((5e-3, 0.1), (1e-4, 3e-3)))
model = IvimFORCEModel(gtab, simulations=library, use_posterior=True)

signal = 0.9 * np.exp(-bvals * 1e-3) + 0.1 * np.exp(-bvals * 0.02)   # f 0.1, D 1e-3, D* 0.02 mm^2/s
fit = model.fit(signal[None].astype(np.float32))
print(fit.perfusion_fraction, fit.D, fit.D_star)
```

## Contents

| Folder | What it does |
| --- | --- |
| `dipy/` | Patch adding b-tensor encoding to DIPY's FORCE simulator |
| `qti/` | Tensor-valued encoding: libraries, matching, held-out prediction, transfer to a second subject, checks |
| `exchange_soma/` | NEXI, SMEX, SANDI and SANDIX against graymatter_swissknife, in simulation and in vivo |
| `ivim/` | IVIM library and comparison with DIPY's `IvimModelVP` and `IvimModelTRR` |
| `seven_tesla/` | 7 T comparison with DTI, DKI and MSMT-CSD; ODF glyphs |
| `species/` | Mouse, rat, pig and macaque: preprocessing, fits, tractography, renders |
| `uguide/` | NEXI with µGUIDE (release 7415c96, unmodified): training and fit |
| `disease/` | ADNI4 effect sizes of matched properties, FORCE against DTI, NODDI and MSMT-CSD |
| `timing/` | Wall-time harness for the HCP brain and the QTI reference fits |
| `figures/` | Figure scripts |
| `data/` | Timings, metrics and group-level statistics (JSON, CSV) read by the figure scripts |

Main scripts by figure:

| Figure | Script | Computed by |
| --- | --- | --- |
| 1 | `figures/fig1.py` | `qti/`, `exchange_soma/`, `ivim/` |
| 2a,b | `figures/panels_fig2.py` | `exchange_soma/gm_cpu12_ray.py`, `ivim/ivim_dipy_cpu12.py`, `ivim/ivim_physio_f02.py`, `qti/qti_master_btens.py`, `timing/`, `uguide/` |
| 2c,e | `figures/panels_fig2_render.py` | `species/`, `figures/renders/code/` |
| 2f | `figures/panels_fig2.py` | `disease/adni_pairs.py` |
| ED 1–6 | `figures/edfig1.py` to `edfig6.py` | `qti/`, `exchange_soma/`, `ivim/`, `species/`, `seven_tesla/` |

## Running the scripts

`figures/panels_fig2.py` runs from this repository alone (`cd figures && python panels_fig2.py`). Everything else
needs image data, which are not included. The scripts are those used for the paper, with server paths replaced by
two environment variables:

- `FORCE_AA_WORK`: working folder for inputs, libraries and results (one subfolder per study)
- `FORCE_AA_DATA`: folder with the downloaded datasets

Wall times were measured on one Intel i7-13700 with 12 worker processes and one BLAS thread per process. The
grey-matter toolbox was timed on one full slice and its rate applied to the whole-brain voxel count (see
`figures/panels_fig2.py`).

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
