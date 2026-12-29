"""A. library_cloud data (query voxel on axial slice z = 33, the slice of the Fig. 1 maps): stock DIPY FORCEModel on the stock-default-prior 500k-simulation
library (Kerkela LTE/PTE protocol, 121 vols), PCA embedding of the cosine-normalised simulation
signals, one real WM crossing voxel, its stock top-50 neighbours and softmax weights."""
import json, os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "6"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..', '..', '..'], 'qti'))
import numpy as np
import qs
from dipy.reconst.force import softmax_stable

OUT = ""  # PUT PATH HERE: folder for the images and arrays written by this script
os.makedirs(OUT, exist_ok=True)
LIB = "default_500k_s1"
L = qs.load_lib(LIB)
cols = np.ones(qs.N_COL, bool)
F = qs.Force(L, cols)
m = F.m
Xn = m.simulations["signals"] / np.linalg.norm(m.simulations["signals"], axis=1, keepdims=True)
Xn = Xn.astype(np.float32)
mu = Xn.mean(0)
rng = np.random.default_rng(0)
sub = rng.choice(len(Xn), 100_000, replace=False)
_, sv, Vt = np.linalg.svd(Xn[sub] - mu, full_matrices=False)
P3 = Vt[:3]
evr = (sv[:3] ** 2 / (sv ** 2).sum()).tolist()
Y = (Xn - mu) @ P3.T

# candidate real voxels: DTI-WM, test (even) slice, stock posterior says crossing
wm = qs.TISSUE["WM"]
z = qs.Z
ijk_all = np.argwhere(qs.MASK)
cand = np.flatnonzero(wm & (z == 33) & (np.abs(ijk_all[:, 0] - 55) < 25) & (np.abs(ijk_all[:, 1] - 55) < 25))
cand = rng.choice(cand, min(4000, len(cand)), replace=False)
V = qs.VOX[cand].astype(np.float32)
fit = m.fit(V)
nf = np.asarray(fit.num_fibers); wmf = np.asarray(fit.wm_fraction)
fa = qs.P["fa_dti"][cand]
ok = np.flatnonzero((nf > 1.8) & (wmf > 0.6) & (fa > 0.25) & (fa < 0.45))
print("candidates", len(ok))
# pick the one whose neighbours are most compact in the embedding but not degenerate weights
best = None
for i in ok[:300]:
    q = V[i] / np.linalg.norm(V[i])
    D, nb = m._index.search(np.ascontiguousarray(q[None]), k=50)
    S = D - m._penalty_array[nb]
    W = softmax_stable(2000.0 * S, axis=1)[0]
    neff = float(np.exp(-(W * np.log(W + 1e-12)).sum()))
    spread = float(np.linalg.norm(Y[nb[0]] - Y[nb[0]].mean(0), axis=1).mean())
    # typical WM posterior: n_eff closest to the stock-library WM median (20.8, notes/12)
    if best is None or abs(neff - 20.8) < abs(best[0] - 20.8):
        best = (neff, i, nb[0], S[0], W, spread)
neff, i, nb, S, W, spread = best
vox = int(cand[i])
ijk = ijk_all[vox]
q = V[i] / np.linalg.norm(V[i])
yq = (q - mu) @ P3.T
f1 = m.fit(V[i])
params = ("wm_fraction", "gm_fraction", "csf_fraction", "nd", "dispersion", "num_fibers", "q_md", "q_fa", "q_ufa")
out = {
    "library": f"qti_stock/libs/{LIB}.npz: DIPY stock default prior (WM/GM/CSF Dirichlet(2,1,1), P(1,2,3 fibres)=(0.1,0.2,0.7)), {len(Xn)} simulations, Kerkela 2021 LTE/PTE protocol (b0 + 30 dirs x LTE/PTE x b1000/2000; 121 vols)",
    "matching": "dipy.reconst.force.FORCEModel as shipped: cosine top-k index, k=50, posterior_beta=2000, fibre-count penalty; weights = softmax(2000*(cos - penalty))",
    "embedding": "PCA (SVD on 100k random simulations) of L2-normalised simulation signals, mean-centred; all simulations + query projected with the same 3 components",
    "pca_explained_variance_ratio": evr,
    "query_voxel": {"dataset": "Kerkela 2021 LTE/PTE in-vivo brain (DIPY qte_lte_pte), audited 121-vol", "ijk": ijk.tolist(),
                     "dti_fa": float(qs.P["fa_dti"][vox]), "dti_md_mm2s": float(qs.P["md_dti"][vox]),
                     "posterior_mean": {p: float(np.asarray(getattr(f1, {"q_md": "md", "q_fa": "fa", "q_ufa": "ufa_voxel"}.get(p, p)))) for p in params},
                     "pca_xyz": yq.tolist()},
    "n_eff": neff,
    "neighbours": [{"rank": r + 1, "simulation": int(a), "cosine_minus_penalty": float(S[r]), "weight": float(W[r]),
                    **{p: float(L[p][a]) for p in params}, "pca_xyz": Y[a].tolist()} for r, a in enumerate(nb)],
    "param_notes": "wm/gm/csf_fraction, nd (neurite density), dispersion (ODI), num_fibers: DIPY stock labels; q_md (mm2/s), q_fa, q_ufa: exact DTD labels",
}
json.dump(out, open(f"{OUT}/topk_neighbours.json", "w"), indent=1)
np.savez_compressed(f"{OUT}/embedding.npz", Y=Y.astype(np.float32), **{p: L[p] for p in params}, nb=nb, W=W, yq=yq)
print("vox", ijk, "neff", neff, "evr", evr, "spread", spread, "Yrange", Y.min(0), Y.max(0))
print({p: out["query_voxel"]["posterior_mean"][p] for p in params})
