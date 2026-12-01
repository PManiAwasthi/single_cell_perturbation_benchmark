"""Robustness of the singles-only corrector C3 (Table 7 / Supplementary Table S5).

  no gene index           does C3 merely memorise per-gene mean residuals?
  LOO per-gene mean       the transductive per-gene mean on its own
  shuffled target         R permuted across perturbations within each gene; preserves each gene's
                          marginal residual distribution, so it defines a FLOOR, not zero
  25% / 50% calibration   sensitivity to the number of calibration perturbations
  small model / ridge     sensitivity to model capacity
  (the earlier gene-group 'leave-perturbed-gene-out' variant was removed on 2026-11-30: it did not
   withhold doubles containing the partner gene; see genecontrol.py for the exact control)

All variants use fold assignment 0 (as in the original analysis), so their rows reproduce exactly.
Run from the repository root.
"""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
import common as c

d = c.load()
pert, Yadd, R = d["pert"], d["Y_add"], d["R"]
Y, n, G = Yadd + R, len(pert), c.NGENE
fold = c.folds(pert)
rng = np.random.default_rng(c.SEED)
mse_add = c.unit_mse(Yadd, Y)
V = c.pmean(mse_add, pert).mean()

EST = {"gb": lambda: HistGradientBoostingRegressor(max_depth=6, max_iter=300, learning_rate=0.06,
                                                   min_samples_leaf=50, l2_regularization=1.0,
                                                   random_state=c.SEED),
       "gb_small": lambda: HistGradientBoostingRegressor(max_depth=3, max_iter=100, learning_rate=0.06,
                                                         min_samples_leaf=200, l2_regularization=10.0,
                                                         random_state=c.SEED),
       "ridge": lambda: Ridge(alpha=1.0)}


def fit(X, target=None, est="gb", frac=1.0):
    y = (R if target is None else target).ravel()
    fg = np.repeat(fold, G)
    p = np.empty(len(y))
    for f in np.unique(fg):
        tr = np.where(fg != f)[0]
        te = fg == f
        if frac < 1.0:
            keep = np.isin(pert, rng.choice(np.unique(pert), int(122 * frac), replace=False))
            tr = tr[np.isin(tr // G, np.where(keep)[0])]
        s = rng.choice(tr, min(c.SUB, len(tr)), replace=False)
        mdl = EST[est]()
        mdl.fit(X[s], y[s])
        p[te] = mdl.predict(X[te])
    return c.unit_mse(Yadd + p.reshape(n, G), Y)


rows = []


def rec(tag, mse_u, note=""):
    a_, l_, h_ = c.boot(mse_add - mse_u, pert)
    rows.append(dict(variant=tag, adv=a_, ci_lo=l_, ci_hi=h_, pct_resid_var=100 * a_ / V, note=note))
    print(f"  {tag:42s} {a_:+.5f}  ({100 * a_ / V:5.1f}% of residual variance)", flush=True)


X_full = c.c3_design(d)
rec("C3, full", fit(X_full), "reference")
rec("C3 without gene identity", fit(c.c3_design(d, with_gene=False)), "memorisation check")
loo = c.loo_gene_mean(R, pert)
rec("LOO per-gene mean alone", c.unit_mse(Yadd + loo, Y), "transductive diagnostic")
Rs = R.copy()
for g in range(G):
    Rs[:, g] = R[rng.permutation(n), g]
rec("Shuffled-target control", fit(X_full, target=Rs), "floor: preserves per-gene marginal residuals")
for fr in [0.25, 0.5]:
    rec(f"C3 with {int(fr * 100)}% of calibration perturbations", fit(X_full, frac=fr))
rec("C3, small model (depth 3, 100 trees)", fit(X_full, est="gb_small"))
rec("C3, ridge regression (linear)", fit(X_full, est="ridge"))

df = pd.DataFrame(rows)
df.to_csv(c.OUT / "table_S5_robustness.csv", index=False)
print("\n" + df.round(5).to_string(index=False))
