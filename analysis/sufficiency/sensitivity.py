"""Sensitivity checks for the Section 3.9 headline contrasts (Supplementary Table S8).

1. Fold/seed sensitivity: C3 and the matched joint correctors C1 re-fitted under four further
   fold assignments / subsampling seeds (seed 0 is the analysis in consolidate.py).
2. Gene-aware uncertainty: the 122 doubles share 68 perturbed genes, so perturbation-level
   bootstrap intervals may be too narrow. A leave-one-perturbed-gene-out jackknife (every double
   containing gene g removed in turn) gives an alternative standard error. Groups overlap (each
   double contains two genes), so this is an approximate and probably conservative check.
Requires results/sufficiency/per_unit_mse.csv from consolidate.py. Run from the repository root.
"""
import numpy as np, pandas as pd
import common as c

SEEDS = [1, 2, 3, 4]
d = c.load()
pert, Yadd, R = d["pert"], d["Y_add"], d["R"]
Y, n, G = Yadd + R, len(pert), c.NGENE
mse_add = c.unit_mse(Yadd, Y)
V = c.pmean(mse_add, pert).mean()
X_C3 = c.c3_design(d)

# ---- 1. fold / seed sensitivity -------------------------------------------------------------
t1 = pd.read_csv(c.OUT / "table_S1_sufficiency.csv").set_index("method")
t2 = pd.read_csv(c.OUT / "table_S2_commonality.csv").set_index("model")
rows = [dict(seed=0, quantity="C3 % residual variance",
             value=t1.loc["Singles-only corrector (C3)", "pct_resid_var"])]
rows += [dict(seed=0, quantity=f"unique {m} contribution (% residual variance)",
              value=100 * t2.loc[m, "unique_model_adv"] / V) for m in t2.index]
for s in SEEDS:
    fold, rng = c.folds(pert, c.K, s), np.random.default_rng(s)
    mse_C3 = c.unit_mse(Yadd + c.corrector(X_C3, R, fold, rng), Y)
    rows.append(dict(seed=s, quantity="C3 % residual variance",
                     value=100 * c.pmean(mse_add - mse_C3, pert).mean() / V))
    for m in ["scbert", "geneformer", "gears"]:
        F, D = c.model_features(d, m)
        X_C1 = np.c_[X_C3, D.ravel(), np.repeat(F, G, axis=0)]
        mse_C1 = c.unit_mse(Yadd + c.corrector(X_C1, R, fold, rng), Y)
        rows.append(dict(seed=s, quantity=f"unique {m} contribution (% residual variance)",
                         value=100 * c.pmean(mse_C3 - mse_C1, pert).mean() / V))
    print(f"seed {s} done", flush=True)
seed_tab = pd.DataFrame(rows)
summ = seed_tab.groupby("quantity")["value"].agg(["mean", "min", "max", "std", "count"]).reset_index()

# ---- 2. leave-one-perturbed-gene-out jackknife -----------------------------------------------
U = pd.read_csv(c.OUT / "per_unit_mse.csv")
P = U.groupby("pert").mean(numeric_only=True)          # 122 perturbation means
genes_of = {p: set(p.replace("_", "+").split("+")) - {"ctrl"} for p in P.index}
allg = sorted(set().union(*genes_of.values()))
contrasts = {"C3 advantage over additive": P.additive - P.C3,
             "model-free null (global alpha) advantage": P.additive - P.null_global,
             **{f"{m} (raw) advantage": P.additive - P[f"{m}_raw"]
                for m in ["geneformer", "gears", "scbert", "scgpt", "scfoundation", "cpa"]}}
for m in ["scbert", "geneformer", "gears"]:
    contrasts[f"unique {m} contribution (C3 minus C1)"] = P.C3 - P[f"C1_{m}"]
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

seed_tab.to_csv(c.OUT / "table_S8a_seed_sensitivity_runs.csv", index=False)
summ.to_csv(c.OUT / "table_S8b_seed_sensitivity_summary.csv", index=False)
pd.DataFrame(jk).to_csv(c.OUT / "table_S8c_gene_jackknife.csv", index=False)
pd.set_option("display.width", 220)
print(summ.round(3).to_string(index=False))
print(pd.DataFrame(jk).round(6).to_string(index=False))
