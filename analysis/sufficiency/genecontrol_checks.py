"""Checks on the exact gene-disjoint control (Supplementary Table S10b-d; revision 2026-12-01).

  S10b  model-free nulls (global and adaptive alpha on the negative additive effect) fitted under the
        same gene-disjoint scheme as genecontrol.py: for each target double A+B, alpha is fitted only on
        doubles containing neither A nor B.
  S10c  leave-one-perturbed-gene-out jackknife and Benjamini-Hochberg q-values (five non-CPA models) for
        the gene-disjoint contrasts, from gene_disjoint_per_unit.csv.
  S10d  exposure of the deep models to gene-sharing doubles: for each held-out (split, perturbation) slot,
        the number of the 122 evaluated doubles that were NOT held out in that split (i.e. available to the
        benchmark models for training) and share a perturbed gene with the target. A lower bound, since the
        benchmark training split may contain further doubles outside the evaluated set.
Run from the repository root.
"""
import numpy as np, pandas as pd
import common as c
from sklearn.ensemble import HistGradientBoostingRegressor

NC = ["scbert", "scgpt", "gears", "geneformer", "scfoundation"]
d = c.load()
pert, Yadd, R, ctrl, split = d["pert"], d["Y_add"], d["R"], d["ctrl"], d["seed"]
Y, n = Yadd + R, len(pert)
mse_add = c.unit_mse(Yadd, Y)
V = c.pmean(mse_add, pert).mean()
genes = [frozenset(p.replace("_", "+").split("+")) - {"ctrl"} for p in pert]

# ---- S10b: gene-disjoint model-free nulls --------------------------------------------------
D0 = ctrl - Yadd
A0, W0 = c.oracle_alpha(R, D0)
SO = c.singles_summaries(d)
ag, aa = np.empty(n), np.empty(n)
for u in sorted(set(pert)):
    te = pert == u
    gu = genes[np.where(te)[0][0]]
    tr = np.array([not (g & gu) for g in genes])
    assert not (tr & te).any()
    ag[te] = (A0[tr] * W0[tr]).sum() / W0[tr].sum()
    g = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=20,
                                      l2_regularization=1.0, random_state=c.SEED).fit(SO[tr], A0[tr], sample_weight=W0[tr])
    aa[te] = np.clip(g.predict(SO[te]), 0, 1)
null = {"null_global_gd": c.unit_mse(Yadd + ag[:, None] * D0, Y), "null_adaptive_gd": c.unit_mse(Yadd + aa[:, None] * D0, Y)}
GD = pd.read_csv(c.OUT / "gene_disjoint_per_unit.csv")
assert (GD.pert.values == pert).all() and np.allclose(GD.additive.values, mse_add)
rows = []
for k, v in null.items():
    a_, lo, hi = c.boot(mse_add - v, pert)
    rows.append(dict(quantity=f"{k} advantage over additive", estimate=a_, ci_lo=lo, ci_hi=hi,
                     pct_resid_var=100 * a_ / V, p_perm=c.gperm(mse_add - v, pert)))
for k, v in null.items():
    a_, lo, hi = c.boot(v - GD.C3.values, pert)
    rows.append(dict(quantity=f"C3 minus {k} (gene-disjoint)", estimate=a_, ci_lo=lo, ci_hi=hi,
                     pct_resid_var=100 * a_ / V, p_perm=c.gperm(v - GD.C3.values, pert)))
for m in NC + ["cpa"]:                                  # does the model-informed corrector beat model-free shrinkage?
    v = null["null_adaptive_gd"] - GD[f"C1_{m}"].values
    a_, lo, hi = c.boot(v, pert)
    rows.append(dict(quantity=f"C1_{m} minus null_adaptive_gd (gene-disjoint)", estimate=a_, ci_lo=lo, ci_hi=hi,
                     pct_resid_var=100 * a_ / V, p_perm=c.gperm(v, pert)))
pd.DataFrame(rows).to_csv(c.OUT / "table_S10b_gene_disjoint_nulls.csv", index=False)

# ---- S10c: jackknife + BH on gene-disjoint contrasts ------------------------------------------
P = GD.groupby("pert").mean(numeric_only=True)
genes_of = {p: set(p.replace("_", "+").split("+")) - {"ctrl"} for p in P.index}
allg = sorted(set().union(*genes_of.values()))
con = {"C3 advantage over additive (gene-disjoint)": P.additive - P.C3,
       **{f"unique {m} contribution, C3 minus C1 (gene-disjoint)": P.C3 - P[f"C1_{m}"] for m in NC + ["cpa"]}}
S10 = pd.read_csv(c.OUT / "table_S10_gene_disjoint.csv").set_index("quantity")
jk = []
for name, x in con.items():
    loo = np.array([x[[p for p in x.index if g not in genes_of[p]]].mean() for g in allg])
    se = np.sqrt((len(allg) - 1) / len(allg) * ((loo - loo.mean()) ** 2).sum())
    th = x.mean()
    jk.append(dict(contrast=name, estimate=th, pct_resid_var=100 * th / V, se_gene_jackknife=se,
                   jk_lo=th - 1.96 * se, jk_hi=th + 1.96 * se, jk_lo_pct=100 * (th - 1.96 * se) / V,
                   jk_hi_pct=100 * (th + 1.96 * se) / V, p_perm=S10.loc[name, "p_perm"]))
jk = pd.DataFrame(jk)
sel = jk.contrast.str.startswith("unique") & ~jk.contrast.str.contains("cpa")
p = jk.loc[sel, "p_perm"].values
o = np.argsort(p)
q = np.empty_like(p)
q[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
jk["bh_q_nonCPA"] = np.nan
jk.loc[sel, "bh_q_nonCPA"] = np.minimum(q, 1)
jk.to_csv(c.OUT / "table_S10c_gene_disjoint_jackknife.csv", index=False)

# ---- S10d: exposure of benchmark training splits to gene-sharing doubles ------------------------
held = {s: set(pert[split == s]) for s in np.unique(split)}
allp = sorted(set(pert))
gp = {p: frozenset(p.replace("_", "+").split("+")) - {"ctrl"} for p in allp}
ex = []
for s in np.unique(split):
    for u in held[s]:
        ex.append(dict(split=s, pert=u, train_doubles_sharing_gene=sum(1 for q_ in allp
                       if q_ not in held[s] and (gp[q_] & gp[u]))))
ex = pd.DataFrame(ex)
ex.to_csv(c.OUT / "gene_sharing_exposure.csv", index=False)
summ = dict(slots=len(ex), median=ex.train_doubles_sharing_gene.median(), min=ex.train_doubles_sharing_gene.min(),
            max=ex.train_doubles_sharing_gene.max(), frac_slots_with_any=(ex.train_doubles_sharing_gene > 0).mean())
pd.DataFrame([summ]).to_csv(c.OUT / "table_S10d_gene_sharing_exposure.csv", index=False)

pd.set_option("display.width", 220)
print(pd.DataFrame(rows).round(5).to_string(index=False))
print(jk.round(5).to_string(index=False))
print(summ)
