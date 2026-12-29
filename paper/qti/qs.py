"""Shared pieces for the stock-matching b-tensor (LTE/PTE) FORCE study.

Data: Kerkela 2021 LTE/PTE brain (DIPY ``qte_lte_pte``), audited 121-volume
version (b0 + 30 dirs x {LTE, PTE} x {1000, 2000} s/mm^2) from
``orig/prep.npz`` (copied from grg1 force_paper_experiments/qti_lte_pte).

Matching is DIPY ``FORCEModel`` as shipped (cosine top-k index, fibre-count
penalty 1e-5, softmax posterior, k=50, beta=2000, ``use_posterior=True``).
The library is passed in DIPY's simulation-dict format. QTI labels are stored
in DIPY's scalar label slots (see ``SLOT``) so the stock posterior averages
them and the stock per-parameter uncertainty (weighted IQR / prior range) is
returned for them.
"""

import os

import numpy as np

# QS_ROOT selects the dataset workspace: default = subject 1 (Kerkela LTE/PTE);
# .../qti_stock/transfer = subject 2 (Szczepankiewicz DIB2019, LTE/PTE/STE).
# Each workspace holds orig/prep.npz (+ orig/qti_maps.npz), libs/, results/.
ROOT = os.environ.get("QS_ROOT", "")  # PUT PATH HERE: folder with orig/prep.npz (data as voxels x volumes, masks,
# b-tensors), libs/ and results/
P = np.load(f"{ROOT}/orig/prep.npz", allow_pickle=True)
VOX = P["vox"]
MASK = P["mask"]
BVALS, BVECS, BTENS, BLOCK = P["bvals"], P["bvecs"], P["btens"], P["block"]
SIGMA = float(P["sigma_res"])
Z = np.nonzero(MASK)[2]
S0 = VOX[:, BVALS < 50].mean(1)
TISSUE = {"WM": P["wm"], "GM": P["gm"], "CSF": P["csf"], "all": np.ones(len(VOX), bool)}
N_COL = len(BVALS)

# held-out CV folds (identical to qti_lte_pte/eval_cv.py for subject 1): every
# 5th direction of each LTE/PTE x b-shell group held out per fold; b0 (and any
# STE volume) always kept in the fit set
N_FOLDS = 5
FOLD = np.full(N_COL, -1)
HALF = np.full(N_COL, -1)
for _g in ("lte", "pte"):
    for _b in np.unique(np.round(BVALS[BLOCK == _g], -2)):
        _idx = np.where((BLOCK == _g) & (np.abs(BVALS - _b) < 50))[0]
        FOLD[_idx] = np.arange(len(_idx)) % N_FOLDS
        HALF[_idx] = np.arange(len(_idx)) % 2
HALVES = {h: (HALF == h) | (BVALS < 50) for h in (0, 1)}

# QTI metric -> DIPY FORCE label slot (posterior-averaged by FORCEModel.fit;
# slots in MICRO_PARAMS also get stock uncertainty/ambiguity)
SLOT = {"md": "md", "fa": "fa", "ufa": "ufa_voxel", "c_md": "ak", "c_mu": "rk",
        "c_c": "kfa", "mk": "mk", "k_bulk": "rd", "k_shear": "ufa_wm"}
REPORT = ("md", "fa", "ufa", "c_md", "c_c", "mk")
STOCK = ("wm_fraction", "gm_fraction", "csf_fraction", "nd", "dispersion", "num_fibers")


def gtab(cols=None):
    from dipy.core.gradients import gradient_table

    c = np.ones(N_COL, bool) if cols is None else cols
    return gradient_table(BVALS[c], bvecs=BVECS[c], btens=BTENS[c], b0_threshold=50)


def load_lib(name, n=None):
    """libs/<name>.npz (written by gen_lib.py); n keeps the first n simulations."""
    L = dict(np.load(f"{ROOT}/libs/{name}.npz"))
    if n is not None:
        L = {k: v[:n] for k, v in L.items()}
    return L


def dipy_sims(L, cols):
    """DIPY FORCE simulation dict; signals restricted to the fitted columns."""
    d = {k: L[k] for k in STOCK + ("labels", "fraction_array")}
    for q, slot in SLOT.items():
        d[slot] = L[f"q_{q}"].astype(np.float32)
    d["signals"] = np.ascontiguousarray(L["signals"][:, cols], dtype=np.float32)
    return d


class Force:
    """Stock DIPY FORCEModel on a column subset. ``fit`` returns posterior-mean
    QTI maps, stock uncertainties, entropy and the posterior-mean signal on
    ALL 121 columns (library simulations' full signals averaged with the stock
    weights; scaled to the data by least squares on the fitted columns)."""

    def __init__(self, L, cols, k=50, beta=2000.0):
        from dipy.reconst.force import FORCEModel

        self.cols = np.asarray(cols, bool)
        self.m = FORCEModel(gtab(self.cols), simulations=dipy_sims(L, self.cols),
                            n_neighbors=k, use_posterior=True, posterior_beta=beta)
        # index is built on the fitted columns; the posterior-mean signal is
        # taken over the full protocol (held-out prediction)
        self.m.simulations["signals"] = np.ascontiguousarray(L["signals"], dtype=np.float32)

    def fit(self, V, chunk=20000):
        out = {}
        for s in range(0, len(V), chunk):
            Y = np.asarray(V[s:s + chunk], dtype=np.float32)
            f = self.m.fit(Y[:, self.cols])
            r = {q: np.asarray(getattr(f, slot), np.float64) for q, slot in SLOT.items()}
            for q, slot in SLOT.items():
                if hasattr(f, f"uncertainty_{slot}"):
                    r[f"unc_{q}"] = np.asarray(getattr(f, f"uncertainty_{slot}"), np.float64)
            for k in STOCK:
                r[k] = np.asarray(getattr(f, k), np.float64)
            r["unc_csf_fraction"] = np.asarray(f.uncertainty_csf_fraction, np.float64)
            r["entropy"] = np.asarray(f.entropy, np.float64)
            pr = np.asarray(f.predicted_signal, np.float64)
            pc = pr[:, self.cols]
            sc = np.sum(pc * Y[:, self.cols], 1) / np.maximum(np.sum(pc * pc, 1), 1e-12)
            r["pred"] = pr * sc[:, None]
            for k, v in r.items():
                out.setdefault(k, []).append(v)
        return {k: np.concatenate(v) for k, v in out.items()}


def threads(n):
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
        os.environ[v] = str(n)
