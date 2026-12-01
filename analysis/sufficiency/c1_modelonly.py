"""Sensitivity: C1 without cross-model consensus features (Supplementary Table S14; 2026-12-01).

The primary C1 for model m includes three summaries of m's agreement with the OTHER models' predictions
(rms(D_m - consensus), cos(D_m, consensus), rms(consensus)). Its "unique contribution" is therefore not
strictly specific to model m. Here C1 is refitted with those three columns removed (model m's own
deviation and eleven own/singles summaries only), in
  * the primary regime (ten folds grouped by perturbation, five fold assignments, rows shared with C3), and
  * the split-matched regime (fitted per split on the doubles of that split's training set).
C3 and the training rows are identical to matched.py / equalinfo.py (asserted via the same seeds and design).
Run from the repository root.
"""
import numpy as np, pandas as pd
import common as c
from sklearn.ensemble import HistGradientBoostingRegressor

MODELS = ["scbert", "scgpt", "gears", "geneformer", "scfoundation", "cpa"]
NC = MODELS[:5]
CONS_COLS = [8, 9, 13]                                   # columns of model_features() built from the consensus
d = c.load()
pert, Yadd, R, split = d["pert"], d["Y_add"], d["R"], d["seed"]
Y, n, G = Yadd + R, len(pert), c.NGENE
mse_add = c.unit_mse(Yadd, Y)
V = c.pmean(mse_add, pert).mean()
X_C3 = c.c3_design(d)
X = {}
for m in MODELS:
    F, D = c.model_features(d, m)
    Fo = np.delete(F, CONS_COLS, axis=1)
    assert Fo.shape[1] == 11
    X[m] = np.c_[X_C3, D.ravel(), np.repeat(Fo, G, axis=0)]
yR = R.ravel()
rows = []


def report(regime, mC3, mC1):
    for m in MODELS:
        v = mC3 - mC1[m]
        a_, lo, hi = c.boot(v, pert)
        rows.append(dict(regime=regime, model=m, unique_pct=100 * a_ / V, pct_lo=100 * lo / V, pct_hi=100 * hi / V,
                         p_perm=c.gperm(v, pert)))


# ---- primary regime: five fold assignments, rows shared with C3 (as matched.py) ----------------------
PM = pd.read_csv(c.OUT / "matched_per_unit_by_seed.csv")
acc = {m: np.zeros(n) for m in MODELS}
for s in [0, 1, 2, 3, 4]:
    fold = c.folds(pert, c.K, s)
    rr = c.subsample_rows(fold, G, np.random.default_rng(s))
    for m in MODELS:
        acc[m] += c.unit_mse(Yadd + c.corrector(X[m], R, fold, rows=rr), Y) / 5
    print("fold seed", s, "done", flush=True)
c3_primary = pd.read_csv(c.OUT / "matched_per_unit_mean.csv")
assert (c3_primary.pert.values == pert).all()
report("primary", c3_primary.C3.values, acc)

# ---- split-matched regime (as equalinfo.py) ------------------------------------------------------------
EI = pd.read_csv(c.OUT / "equalinfo_per_unit.csv")
assert (EI.pert.values == pert).all()
P = {m: np.empty((n, G)) for m in MODELS}
rng = np.random.default_rng(0)
for s in np.unique(split):
    held = set(pert[split == s])
    te_u = split == s
    tr_u = np.array([p not in held for p in pert])
    idx = np.where(np.repeat(tr_u, G))[0]
    rows_s = rng.choice(idx, min(c.SUB, len(idx)), replace=False)   # same draw sequence as equalinfo.py
    te = np.repeat(te_u, G)
    for m in MODELS:
        mdl = HistGradientBoostingRegressor(max_depth=6, max_iter=300, learning_rate=0.06, min_samples_leaf=50,
                                            l2_regularization=1.0, random_state=c.SEED).fit(X[m][rows_s], yR[rows_s])
        P[m][te_u] = mdl.predict(X[m][te]).reshape(-1, G)
report("split-matched", EI.C3.values, {m: c.unit_mse(Yadd + P[m], Y) for m in MODELS})

T = pd.DataFrame(rows)
T["bh_q_nonCPA"] = np.nan
for rg in T.regime.unique():
    sel = (T.regime == rg) & T.model.isin(NC)
    p = T.loc[sel, "p_perm"].values
    o = np.argsort(p)
    q = np.empty_like(p)
    q[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    T.loc[sel, "bh_q_nonCPA"] = np.minimum(q, 1)
T.to_csv(c.OUT / "table_S14_c1_model_only.csv", index=False)
pd.set_option("display.width", 200)
print(T.round(4).to_string(index=False))
