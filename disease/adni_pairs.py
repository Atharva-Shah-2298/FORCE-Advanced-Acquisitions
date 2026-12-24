"""ADNI4 effect sizes of matched properties, FORCE vs inverse methods, MCI and AD vs CN (Fig. 2f).

Per pair: same subjects, and in each bundle the rows complete for both maps. Model per bundle:
value ~ group + age + sex + protocol (OLS), d = beta / SD(CN). Statistic: mean |d| over the 40 bundles;
paired difference FORCE - other from 2000 subject resamples. The same with the absolute mean signed d
("signed_*") checks that averaging |d| does not favour the noisier map.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/perfiber/paper/data/adni4_ms/bundle_values.csv.gz"
OUT = ROOT / "data/derived/adni4_pairs.json"
N_BOOT = 2000
# property, FORCE map, other map, method, drawn in Fig. 2f
PAIRS = [("Mean diffusivity", "force_md", "dti_md", "DTI", True),
         ("Fractional anisotropy", "force_fa", "dti_fa", "DTI", True),
         ("Neurite density", "force_nd", "noddi_NDI", "NODDI", True),
         ("Dispersion", "force_dispersion", "noddi_ODI", "NODDI", True),
         ("Free water", "force_csf_fraction", "noddi_FWF", "NODDI", True),
         ("Free water", "force_csf_fraction", "msmt_csf", "MSMT-CSD", True),
         ("Mean vs axial diffusivity", "force_md", "dti_ad", "DTI", False)]

v = pd.read_csv(SRC, usecols=["subject", "bundle", "metric", "all", "dx", "age", "sex", "protocol_cat"],
                low_memory=False)
v = v[v.age.notna() & v.sex.notna()]
rows = []
for dx in ("MCI", "AD"):
    for prop, f, o, method, drawn in PAIRS:
        d = v[v.dx.isin(["CN", dx]) & v.metric.isin([f, o])]
        wide = d.pivot_table(index="subject", columns=["bundle", "metric"], values="all")
        wide = wide[wide.xs(o, axis=1, level="metric").notna().any(axis=1)]
        meta = d.drop_duplicates("subject").set_index("subject").loc[wide.index]
        g = (meta.dx == dx).to_numpy(float)
        X = np.column_stack([np.ones(len(meta)), g, meta.age, meta.sex == "F",
                             pd.get_dummies(meta.protocol_cat, drop_first=True)]).astype(float)
        per_bundle = []
        for b in wide.columns.get_level_values("bundle").unique():
            Y = wide[b][[f, o]].to_numpy(float)
            per_bundle.append((np.flatnonzero(np.isfinite(Y).all(axis=1)), Y))

        def effects(idx):
            counts = np.bincount(idx, minlength=len(g))
            out = np.empty((len(per_bundle), 2))
            for i, (ok, Y) in enumerate(per_bundle):
                r = np.repeat(ok, counts[ok])
                beta = np.linalg.lstsq(X[r], Y[r], rcond=None)[0][1]
                out[i] = beta / Y[r][g[r] == 0].std(axis=0, ddof=1)
            return out

        def stats(e):
            m, s = np.abs(e).mean(axis=0), np.abs(e.mean(axis=0))
            return m[0] - m[1], s[0] - s[1]

        rng = np.random.default_rng(2298)
        point = effects(np.arange(len(g)))
        boot = np.array([stats(effects(rng.integers(0, len(g), len(g)))) for _ in range(N_BOOT)])
        diff, signed = stats(point)
        rows.append({
            "dx": dx, "property": prop, "method": method, "force_map": f, "other_map": o, "drawn": drawn,
            "n_patients": int(g.sum()), "n_cn": int((g == 0).sum()), "bundles": len(per_bundle),
            "force": float(np.abs(point[:, 0]).mean()), "other": float(np.abs(point[:, 1]).mean()),
            "diff": float(diff), "ci95": [float(x) for x in np.quantile(boot[:, 0], (.025, .975))],
            "p_boot_two_sided": float(min(1, 2 * min((boot[:, 0] <= 0).mean(), (boot[:, 0] >= 0).mean()))),
            "signed_diff": float(signed), "bundles_force_larger": int((np.abs(point[:, 0]) > np.abs(point[:, 1])).sum())})
        r = rows[-1]
        print(dx, prop, method, r["n_patients"], r["n_cn"], f"{r['force']:.3f} {r['other']:.3f} diff {r['diff']:.3f}",
              [round(x, 3) for x in r["ci95"]], r["p_boot_two_sided"], f"signed {r['signed_diff']:.3f}",
              r["bundles_force_larger"], flush=True)
OUT.write_text(json.dumps({"n_boot": N_BOOT, "pairs": rows}, indent=1))
