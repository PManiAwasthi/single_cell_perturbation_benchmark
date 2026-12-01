"""Like-for-like scale correction under the restricted calibration regimes (Supplementary Table S13; 2026-12-01).

The C1-versus-shrinkage comparison in Table 7 compares two different estimators. This script makes the
matched comparison already used in the primary regime (Supplementary Table S7): model + adaptive alpha
against additive effect + adaptive alpha (the model-free null), with the SAME adaptive-alpha estimator and
the SAME calibration units, under
  * split-matched calibration: for split s, alpha is fitted on the slots of doubles not held out in s;
  * gene-disjoint calibration: for target double A+B, alpha is fitted on doubles containing neither A nor B.
Per-model adaptive alpha (gradient boosting of alpha* on that model's inference-visible summaries); the
null uses the four singles-only summaries, as in the primary analysis.

Reading rule (fixed before running): if any distinct non-CPA model + adaptive alpha exceeds the model-free
adaptive null with a 95% interval excluding zero (after Benjamini-Hochberg across the five) in either
regime, the paper reports it as model signal beyond model-free shrinkage in that regime; otherwise the
restricted-regime conclusion is "no model-informed scale correction beats model-free shrinkage".
Run from the repository root.
"""
import numpy as np, pandas as pd
import common as c
from sklearn.ensemble import HistGradientBoostingRegressor

MODELS = ["scbert", "scgpt", "gears", "geneformer", "scfoundation", "cpa"]
NC = MODELS[:5]
d = c.load()
pert, Yadd, R, ctrl, split = d["pert"], d["Y_add"], d["R"], d["ctrl"], d["seed"]
Y, n = Yadd + R, len(pert)
mse_add = c.unit_mse(Yadd, Y)
V = c.pmean(mse_add, pert).mean()
genes = [frozenset(p.replace("_", "+").split("+")) - {"ctrl"} for p in pert]
F, Dd, A, W = {}, {}, {}, {}
for m in MODELS:
    F[m], Dd[m] = c.model_features(d, m)
    A[m], W[m] = c.oracle_alpha(R, Dd[m])
D0 = ctrl - Yadd
A0, W0 = c.oracle_alpha(R, D0)
SO = c.singles_summaries(d)


def gb(Xtr, ytr, wtr, Xte):
    g = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=20,
                                      l2_regularization=1.0, random_state=c.SEED).fit(Xtr, ytr, sample_weight=wtr)
    return np.clip(g.predict(Xte), 0, 1)


def run(masks):
    """masks: list of (train_mask, test_mask) over units."""
    al = {k: np.full(n, np.nan) for k in MODELS + ["null"]}
    for tr, te in masks:
        assert not (tr & te).any()
        for m in MODELS:
            al[m][te] = gb(F[m][tr], A[m][tr], W[m][tr], F[m][te])
        al["null"][te] = gb(SO[tr], A0[tr], W0[tr], SO[te])
    assert all(np.isfinite(v).all() for v in al.values())
    mse = {m: c.unit_mse(Yadd + al[m][:, None] * Dd[m], Y) for m in MODELS}
    mse["null"] = c.unit_mse(Yadd + al["null"][:, None] * D0, Y)
    return mse


regimes = {
    "split-matched": [(np.array([p not in set(pert[split == s]) for p in pert]), split == s) for s in np.unique(split)],
    "gene-disjoint": [(np.array([not (g & genes[np.where(pert == u)[0][0]]) for g in genes]), pert == u)
                      for u in sorted(set(pert))],
}
rows = []
for name, masks in regimes.items():
    mse = run(masks)
    a_, lo, hi = c.boot(mse_add - mse["null"], pert)
    rows.append(dict(regime=name, quantity="model-free null + adaptive alpha, advantage over additive", estimate=a_,
                     pct_resid_var=100 * a_ / V, pct_lo=100 * lo / V, pct_hi=100 * hi / V, p_perm=c.gperm(mse_add - mse["null"], pert)))
    for m in MODELS:
        a_, lo, hi = c.boot(mse_add - mse[m], pert)
        rows.append(dict(regime=name, quantity=f"{m} + adaptive alpha, advantage over additive", estimate=a_,
                         pct_resid_var=100 * a_ / V, pct_lo=100 * lo / V, pct_hi=100 * hi / V, p_perm=c.gperm(mse_add - mse[m], pert)))
    for m in MODELS:
        v = mse["null"] - mse[m]
        a_, lo, hi = c.boot(v, pert)
        rows.append(dict(regime=name, quantity=f"{m} + adaptive alpha minus model-free null (adaptive)", estimate=a_,
                         pct_resid_var=100 * a_ / V, pct_lo=100 * lo / V, pct_hi=100 * hi / V, p_perm=c.gperm(v, pert)))
T = pd.DataFrame(rows)
T["bh_q_nonCPA"] = np.nan
for name in regimes:
    sel = (T.regime == name) & T.quantity.str.contains("minus model-free") & ~T.quantity.str.startswith("cpa")
    p = T.loc[sel, "p_perm"].values
    o = np.argsort(p)
    q = np.empty_like(p)
    q[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    T.loc[sel, "bh_q_nonCPA"] = np.minimum(q, 1)
T.to_csv(c.OUT / "table_S13_scale_restricted.csv", index=False)
pd.set_option("display.width", 220)
print(T.round(4).to_string(index=False))
