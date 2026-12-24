# FORCE for advanced diffusion MRI acquisitions

[FORCE](https://github.com/Atharva-Shah-2298/FORCE) simulates a library of signals and matches each voxel to it. To use
a new model or acquisition, only the simulated library changes. This repository shows it for QTI, NEXI, SMEX, SANDI,
SANDIX, IVIM and ex vivo brains.

Manuscript in preparation: A. J. Shah, A. Ramirez-Manzanares, R. Neto Henriques, C. Rorden, E. Garyfallidis.

## Run everything

Python 3.11 to 3.13. Nothing to compile, no data to prepare.

```bash
git clone https://github.com/Atharva-Shah-2298/FORCE-Advanced-Acquisitions.git
cd FORCE-Advanced-Acquisitions
pip install -r requirements.txt
python run_all.py
```

This takes about 5 minutes on a 16-thread computer, downloads two small public datasets, and prints `OK` for each step.
All `dipy` imports come from the [DIPY](https://dipy.org) package installed by `requirements.txt`.

| Step | Script | What it shows |
| --- | --- | --- |
| IVIM | `examples/ivim.py` | Known truth, then f, D and D* maps of a brain slice |
| NEXI, SMEX, SANDIX, SANDI | `examples/exchange_soma.py` | Exchange time and soma fraction against known truth |
| QTI | `examples/qti.py` | MD, FA and µFA maps of a brain slice next to DIPY's QTI |
| Ex vivo | `examples/ex_vivo.py` | Fixed tissue with the right and the wrong diffusivity ranges |
| Fig. 2 graphs | `paper/figures/panels_fig2.py` | Graphs of Fig. 2 from the stored results |

Each script also runs on its own, for example `python examples/ivim.py`. Images are saved in `examples/output/`. The
examples use smaller libraries than the paper (IVIM: the same size), so their numbers differ slightly from it.

## Use your own model

Simulate signals, name the parameters, and match:

```python
from force_library import match          # examples/force_library.py
estimates = match(library_signals, {"f": f, "D": D}, data)   # estimates["f"], estimates["f_iqr"], ...
```

## The paper's analyses

`paper/` holds the scripts that produced the paper and their summary results. They need the full datasets; see
[paper/README.md](paper/README.md).
