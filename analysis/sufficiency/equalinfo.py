"""Equal-information (split-matched) comparison of C3 and C1 (Supplementary Table S12; revision 2026-12-01).

Added AFTER the gene-disjoint result (genecontrol.py), because neither earlier regime gives the
corrector the same measured doubles the deep models were trained on:
  * primary (grouped 10-fold): C3 calibrates on ~110 doubles, more than any model saw;
  * gene-disjoint: C3 is denied gene-sharing doubles that the models did see.

Design. For every benchmark split s, C3 and each C1 are fitted on all slots whose double is NOT held
out in split s (the doubles available to the split-s models for training, restricted to the evaluated
set), and they predict the 62 held-out slots of split s. A training slot (s', u) comes from another
split s' in which u was held out, so its model columns are genuine out-of-sample predictions of the
split-s' model. C3 and every C1 use identical training rows (asserted); no double held out in s is
used for training in s (asserted).

Decision rule (fixed before running):
  * if every non-CPA unique contribution (C3 error minus C1 error) has a 95% interval including zero,
    the headline is "no measurable information beyond a corrector given the same training doubles";
  * if any excludes zero after Benjamini-Hochberg correction across the five non-CPA models, the
    headline reports that the models add that amount.
The result is reported whichever way it falls.

Outcome (recorded 2026-12-01, after running): the second branch occurred - all five non-CPA unique
contributions were positive with BH q < 0.05. Because C3 itself was then no better than model-free
shrinkage, comparisons of C1 with shrinkage were added AFTER seeing this result, and a matched
scale-correction comparison was run separately (scale_restricted.py, fixed reading rule). The manuscript
reports the pre-stated branch and labels the later comparisons as added afterwards.

Also: model-free nulls (global and adaptive alpha) under the same scheme, gene jackknife and BH.
Outputs: table_S12_equal_information.csv, equalinfo_per_unit.csv, equalinfo_training_sizes.csv.
Run from the repository root.
"""
import numpy as np, pandas as pd
import common as c
from sklearn.ensemble import HistGradientBoostingRegressor

C1_MODELS = ["scbert", "scgpt", "gears", "geneformer", "scfoundation", "cpa"]
NC = C1_MODELS[:5]
d = c.load()
pert, Yadd, R, ctrl, split = d["pert"], d["Y_add"], d["R"], d["ctrl"], d["seed"]
Y, n, G = Yadd + R, len(pert), c.NGENE
mse_add = c.unit_mse(Yadd, Y)
V = c.pmean(mse_add, pert).mean()

F, Dd = {}, {}
for m in C1_MODELS:
    F[m], Dd[m] = c.model_features(d, m)
X_C3 = c.c3_design(d)
k3 = X_C3.shape[1]
X = {"C3": X_C3, **{f"C1_{m}": np.c_[X_C3, Dd[m].ravel(), np.repeat(F[m], G, axis=0)] for m in C1_MODELS}}
for m in C1_MODELS:
    assert np.array_equal(X[f"C1_{m}"][:, :k3], X_C3)
yR = R.ravel()
D0 = ctrl - Yadd
A0, W0 = c.oracle_alpha(R, D0)
SO = c.singles_summaries(d)

P = {k: np.empty((n, G)) for k in X}
ag, aa = np.empty(n), np.empty(n)
sizes = []
rng = np.random.default_rng(0)
for s in np.unique(split):
    held = set(pert[split == s])
    te_u = split == s
    tr_u = np.array([p not in held for p in pert])                  # slots of doubles the split-s models could train on
    assert not (tr_u & te_u).any()
    assert not (set(pert[tr_u]) & held)
    sizes.append(dict(split=int(s), heldout_doubles=len(held), train_doubles=len(set(pert[tr_u])),
                      train_slots=int(tr_u.sum())))
    idx = np.where(np.repeat(tr_u, G))[0]
    rows = rng.choice(idx, min(c.SUB, len(idx)), replace=False)      # identical rows for C3 and every C1
    te = np.repeat(te_u, G)
    for k, Xk in X.items():
        mdl = HistGradientBoostingRegressor(max_depth=6, max_iter=300, learning_rate=0.06, min_samples_leaf=50,
                                            l2_regularization=1.0, random_state=c.SEED).fit(Xk[rows], yR[rows])
        P[k][te_u] = mdl.predict(Xk[te]).reshape(-1, G)
    ag[te_u] = (A0[tr_u] * W0[tr_u]).sum() / W0[tr_u].sum()
    g = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=20,
                                      l2_regularization=1.0, random_state=c.SEED).fit(SO[tr_u], A0[tr_u], sample_weight=W0[tr_u])
    aa[te_u] = np.clip(g.predict(SO[te_u]), 0, 1)
mse = {k: c.unit_mse(Yadd + P[k], Y) for k in P}
mse["null_global"] = c.unit_mse(Yadd + ag[:, None] * D0, Y)
mse["null_adaptive"] = c.unit_mse(Yadd + aa[:, None] * D0, Y)

# gene jackknife helper on perturbation means
PM = pd.DataFrame({"pert": pert, "additive": mse_add, **mse}).groupby("pert").mean()
genes_of = {p: set(p.replace("_", "+").split("+")) - {"ctrl"} for p in PM.index}
allg = sorted(set().union(*genes_of.values()))


def jk(x):
    loo = np.array([x[[p for p in x.index if g not in genes_of[p]]].mean() for g in allg])
    se = np.sqrt((len(allg) - 1) / len(allg) * ((loo - loo.mean()) ** 2).sum())
    return x.mean() - 1.96 * se, x.mean() + 1.96 * se


rows_out = []


def add(label, v, xm):
    a_, lo, hi = c.boot(v, pert)
    jl, jh = jk(xm)
    rows_out.append(dict(quantity=label, estimate=a_, ci_lo=lo, ci_hi=hi, pct_resid_var=100 * a_ / V,
                         pct_lo=100 * lo / V, pct_hi=100 * hi / V, p_perm=c.gperm(v, pert),
                         jk_lo_pct=100 * jl / V, jk_hi_pct=100 * jh / V))


for k in ["C3", "null_global", "null_adaptive"] + [f"C1_{m}" for m in C1_MODELS]:
    add(f"{k} advantage over additive (equal information)", mse_add - mse[k], PM.additive - PM[k])
add("C3 minus null_adaptive (equal information)", mse["null_adaptive"] - mse["C3"], PM.null_adaptive - PM.C3)
add("C3 minus null_global (equal information)", mse["null_global"] - mse["C3"], PM.null_global - PM.C3)
for m in C1_MODELS:
    add(f"unique {m} contribution, C3 minus C1 (equal information)", mse["C3"] - mse[f"C1_{m}"], PM.C3 - PM[f"C1_{m}"])
for m in C1_MODELS:                                     # does the model-informed corrector beat model-free shrinkage?
    add(f"C1_{m} minus null_adaptive (equal information)", mse["null_adaptive"] - mse[f"C1_{m}"], PM.null_adaptive - PM[f"C1_{m}"])
T = pd.DataFrame(rows_out)
sel = T.quantity.str.startswith("unique") & T.quantity.str.contains("|".join(NC)) & ~T.quantity.str.contains("cpa")
p = T.loc[sel, "p_perm"].values
o = np.argsort(p)
q = np.empty_like(p)
q[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
T["bh_q_nonCPA"] = np.nan
T.loc[sel, "bh_q_nonCPA"] = np.minimum(q, 1)
T.to_csv(c.OUT / "table_S12_equal_information.csv", index=False)
pd.DataFrame(sizes).to_csv(c.OUT / "equalinfo_training_sizes.csv", index=False)
pd.DataFrame({"pert": pert, "split": split, "additive": mse_add, **mse}).to_csv(c.OUT / "equalinfo_per_unit.csv", index=False)
pd.set_option("display.width", 230)
print(pd.DataFrame(sizes).to_string(index=False))
print(T.round(4).to_string(index=False))
