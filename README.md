# FORCE for advanced diffusion MRI acquisitions

[FORCE](https://github.com/Atharva-Shah-2298/FORCE) estimates tissue properties in two steps: **simulate** a library of
signals from a tissue model, then **match** each voxel to it. This repository has the full scripts for both steps, for
every model of the paper, and a third script that compares the result with the paper.

Manuscript in preparation: A. J. Shah, A. Ramirez-Manzanares, R. Neto Henriques, C. Rorden, E. Garyfallidis.

## Install

Python 3.12 or later, git and a C compiler (Linux: gcc; macOS: Xcode command line tools; Windows: Visual Studio Build
Tools).

```bash
git clone https://github.com/Atharva-Shah-2298/FORCE-Advanced-Acquisitions.git
cd FORCE-Advanced-Acquisitions
pip install -r requirements.txt
```

This installs [DIPY](https://dipy.org) 1.13 (development version), which has the FORCE engine: fast library generation with
Chebyshev series, and exact top-k matching with pruned search. The pinned commit adds b-tensor encoding for QTI. The
release on PyPI (1.12.1) has none of these three. `dipy` in the scripts always means this installed package.

## Reproduce the results

Run the three scripts of a model in order:

```bash
python ivim/simulate.py     # 1. simulate 500,000 signals with known parameters  -> ivim/output/library.npz
python ivim/match.py        # 2. match test voxels and a brain slice             -> ivim/output/maps.png
python ivim/compare.py      # 3. print each result next to the value in the paper
```

or everything at once with `python run_all.py` (about 13 minutes on 24 threads).

| Folder | Models | Brain data | Results reproduced | Time |
| --- | --- | --- | --- | --- |
| `ivim/` | IVIM | DIPY `ivim`, downloaded | Fig. 1b,d,e | 20 s |
| `exchange_soma/` | NEXI, SMEX, SANDIX, SANDI | included (one slice each) | Fig. 1b,d,e | 11 min |
| `qti/` | QTI, tensor-valued encoding | DIPY `qte_lte_pte`, downloaded | Extended Data Fig. 1a | 30 s |
| `ex_vivo/` | Fixed tissue | included (one pig slice) | Extended Data Fig. 5, pig | 30 s |

`compare.py` prints, for example:

```
                                             reproduced   paper
Fig. 1d  NEXI t_ex: rho with toolbox               0.94    0.94  OK
Fig. 1e  NEXI t_ex: error ratio, SNR 20            0.69    0.69  OK
```

The libraries have the size, parameter ranges and random seeds of the paper. The ex vivo library is a new random
draw, so its last digit can change.

## What each script does

- **`simulate.py`** has the signal equation and the parameter ranges. It writes the library and, where the paper has
  one, the test set with known truth and noise.
- **`match.py`** calls `match()` in [`force.py`](force.py), 70 lines shared by all models: find the 50 most similar
  library signals with DIPY, weight them, and return the weighted mean and its uncertainty.
- **`compare.py`** compares with the known truth and with the reference fits, which are stored in the `data` folders: DIPY
  VarPro for IVIM, graymatter_swissknife for the grey-matter models and DIPY QTI+ for QTI.

`--simulations 50000` after `simulate.py` gives a quick trial. Its results are less accurate, so `compare.py` marks some of them
`DIFFERENT`; the values of the paper need the full 500,000.

## Use your own model

```python
from force import match
library = {"signals": signals, "f": f, "D": D}   # signals: simulations x measurements; f, D: one value per simulation
estimates = match(library, data)                 # data: voxels x measurements -> estimates["f"], estimates["f_iqr"], ...
```

## Results not covered here

Whole-brain timings, 7 T, tractography and ADNI4 need large or restricted data. Their scripts and summary results are in
[paper/](paper/README.md), and `python paper/figures/panels_fig2.py` redraws the graphs of Fig. 2 from them.

## Included data

One slice each, all CC0: [ds008771](https://openneuro.org/datasets/ds008771) and
[CDMD](https://doi.org/10.6084/m9.figshare.16624765) as direction averages (made by `exchange_soma/prepare_slice.py`),
and the pig brain of [ds005431](https://openneuro.org/datasets/ds005431).

## Licence

All rights reserved until the paper is published: you may view the code, and editors and reviewers may run it for peer
review. An open-source licence will follow on publication. See [LICENSE](LICENSE).
