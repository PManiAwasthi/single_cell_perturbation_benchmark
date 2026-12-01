"""Gene-aware uncertainty for the Section 3.9 headline contrasts (Supplementary Table S8c).

The 122 doubles share 68 perturbed genes, so perturbation-level bootstrap intervals may be too
narrow. A leave-one-perturbed-gene-out jackknife (every double containing gene g removed in turn)
gives an alternative standard error. Groups overlap (each double contains two genes), so this is an
approximate and probably conservative check.

Uses the fold-seed-averaged per-unit errors from matched.py (fold/seed sensitivity itself is in
matched.py -> Table S8a/b). Run from the repository root.
"""
import numpy as np, pandas as pd
import common as c

C1_MODELS = ["scbert", "scgpt", "gears", "geneformer", "scfoundation", "cpa"]
U = pd.read_csv(c.OUT / "matched_per_unit_mean.csv")
P = U.groupby("pert").mean(numeric_only=True)          # 122 perturbation means
V = P.additive.mean()
genes_of = {p: set(p.replace("_", "+").split("+")) - {"ctrl"} for p in P.index}
allg = sorted(set().union(*genes_of.values()))
contrasts = {"C3 advantage over additive": P.additive - P.C3,
             "model-free null (global alpha) advantage": P.additive - P.null_global,
             **{f"{m} (raw) advantage": P.additive - P[f"{m}_raw"] for m in C1_MODELS},
             **{f"unique {m} contribution (C3 minus C1)": P.C3 - P[f"C1_{m}"] for m in C1_MODELS}}
jk = []
r = np.random.default_rng(0)
for name, x in contrasts.items():
    theta = x.mean()
    loo = np.array([x[[p for p in x.index if g not in genes_of[p]]].mean() for g in allg])
    se_jk = np.sqrt((len(allg) - 1) / len(allg) * ((loo - loo.mean()) ** 2).sum())
    b = np.array([r.choice(x.values, len(x)).mean() for _ in range(c.NBOOT)])
    jk.append(dict(contrast=name, estimate=theta, se_bootstrap=b.std(ddof=1), se_gene_jackknife=se_jk,
                   ratio=se_jk / b.std(ddof=1), jk_lo=theta - 1.96 * se_jk, jk_hi=theta + 1.96 * se_jk,
                   pct_resid_var=100 * theta / V, jk_hi_pct=100 * (theta + 1.96 * se_jk) / V))
pd.DataFrame(jk).to_csv(c.OUT / "table_S8c_gene_jackknife.csv", index=False)
pd.set_option("display.width", 220)
print(pd.DataFrame(jk).round(6).to_string(index=False))
