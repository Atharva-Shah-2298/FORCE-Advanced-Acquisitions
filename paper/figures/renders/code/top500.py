"""Ranks 1-500 of the stock DIPY FORCE index for the z = 33 query voxel (same library, query and
scoring as lib_data_z33.py: ranked by cosine as the stock index retrieves; score = cosine minus fibre-count penalty). Checks ranks 1-50 equal the stock k=50 set."""
import json, os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "6"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..', '..', '..'], 'qti'))
import numpy as np
import qs
OUT = ""  # PUT PATH HERE: folder for the images and arrays written by this script
t = json.load(open(f"{OUT}/topk_neighbours.json"))
L = qs.load_lib("default_500k_s1")
F = qs.Force(L, np.ones(qs.N_COL, bool))
m = F.m
i, j, k = t["query_voxel"]["ijk"]
vox = int(np.flatnonzero((qs.ijk if hasattr(qs, "ijk") else np.argwhere(qs.MASK)) .tolist().__len__() and np.all(np.argwhere(qs.MASK) == [i, j, k], axis=1))[0])
q = qs.VOX[vox].astype(np.float32)
q = q / np.linalg.norm(q)
D, nb = m._index.search(np.ascontiguousarray(q[None]), k=500)
cos = D[0]
nb = nb[0]
order = np.argsort(-cos, kind="stable")  # stock retrieval ranks by cosine; the penalty enters the softmax only
nb, cos = nb[order], cos[order]
S = cos - m._penalty_array[nb]
nb50 = np.array([n["simulation"] for n in t["neighbours"]])
print("top50 same set:", set(nb[:50].tolist()) == set(nb50.tolist()), "cos50", cos[49], "cos51", cos[50], "cos500", cos[-1])
np.savez_compressed(f"{OUT}/top500.npz", simulation=nb, cos=cos, score=S, q_ufa=L["q_ufa"][nb], ufa_range=np.array([L["q_ufa"].min(), L["q_ufa"].max()]))
