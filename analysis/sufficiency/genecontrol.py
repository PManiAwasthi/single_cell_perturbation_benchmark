"""Exact gene-disjoint dependence control (Table 7 row, Supplementary Table S10; revision 2026-11-30).

The earlier "leave-perturbed-gene-out" variant (10 gene groups) held a double out with the genes of
one group only, so the model predicting A+B could still have been trained on other doubles that
contain the partner gene B (533 of the test predictions, 112 of 122 doubles). It is replaced by
this exact control:

  for every target double A+B, C3 (and, on the identical rows, C1 for every distinct model) is
  fitted ONLY on doubles that contain neither A nor B, and then predicts A+B.

Singles and control profiles of all perturbations remain available as inputs (they are inputs, not
targets); only residual labels of gene-sharing doubles are withheld. Disjointness is asserted for
every target. Run from the repository root.
"""
import numpy as np, pandas as pd
import common as c
from sklearn.ensemble import HistGradientBoostingRegressor

C1_MODELS = ["scbert", "scgpt", "gears", "geneformer", "scfoundation", "cpa"]
d = c.load()
pert, Yadd, R = d["pert"], d["Y_add"], d["R"]
Y, n, G = Yadd + R, len(pert), c.NGENE
mse_add = c.unit_mse(Yadd, Y)
V = c.pmean(mse_add, pert).mean()
genes = [frozenset(p.replace("_", "+").split("+")) - {"ctrl"} for p in pert]

F, Dd = {}, {}
for m in C1_MODELS:
    F[m], Dd[m] = c.model_features(d, m)
X_C3 = c.c3_design(d)
X = {"C3": X_C3, **{f"C1_{m}": np.c_[X_C3, Dd[m].ravel(), np.repeat(F[m], G, axis=0)] for m in C1_MODELS}}
yR = R.ravel()
rng = np.random.default_rng(0)
P = {k: np.empty((n, G)) for k in X}
ntrain = []
for u in sorted(set(pert)):
    te_u = pert == u
    gu = genes[np.where(te_u)[0][0]]
    tr_u = np.array([not (g & gu) for g in genes])                  # doubles sharing NEITHER gene
    assert not (tr_u & te_u).any()
    assert all(not (genes[i] & gu) for i in np.where(tr_u)[0])      # exact gene-disjointness
    ntrain.append(dict(pert=u, train_units=int(tr_u.sum()), train_perts=len(set(pert[tr_u]))))
    idx = np.where(np.repeat(tr_u, G))[0]
    s = rng.choice(idx, min(c.SUB, len(idx)), replace=False)         # shared by C3 and every C1
    te = np.repeat(te_u, G)
    for k, Xk in X.items():
        mdl = HistGradientBoostingRegressor(max_depth=6, max_iter=300, learning_rate=0.06, min_samples_leaf=50,
                                            l2_regularization=1.0, random_state=c.SEED).fit(Xk[s], yR[s])
        P[k][te_u] = mdl.predict(Xk[te]).reshape(-1, G)
mse = {k: c.unit_mse(Yadd + P[k], Y) for k in P}

rows = []
for k in mse:
    a_, lo, hi = c.boot(mse_add - mse[k], pert)
    rows.append(dict(quantity=f"{k} advantage over additive (gene-disjoint)", estimate=a_, ci_lo=lo, ci_hi=hi,
                     pct_resid_var=100 * a_ / V, p_perm=c.gperm(mse_add - mse[k], pert)))
for m in C1_MODELS:
    a_, lo, hi = c.boot(mse["C3"] - mse[f"C1_{m}"], pert)
    rows.append(dict(quantity=f"unique {m} contribution, C3 minus C1 (gene-disjoint)", estimate=a_, ci_lo=lo,
                     ci_hi=hi, pct_resid_var=100 * a_ / V, p_perm=c.gperm(mse["C3"] - mse[f"C1_{m}"], pert)))
nt = pd.DataFrame(ntrain)
rows.append(dict(quantity="training doubles per target (median; min-max)", estimate=nt.train_perts.median(),
                 ci_lo=nt.train_perts.min(), ci_hi=nt.train_perts.max()))
pd.DataFrame(rows).to_csv(c.OUT / "table_S10_gene_disjoint.csv", index=False)
nt.to_csv(c.OUT / "gene_disjoint_training_sizes.csv", index=False)
pd.DataFrame({"pert": pert, "split": d["seed"], "additive": mse_add, **mse}).to_csv(
    c.OUT / "gene_disjoint_per_unit.csv", index=False)
pd.set_option("display.width", 220)
print(pd.DataFrame(rows).round(5).to_string(index=False))
