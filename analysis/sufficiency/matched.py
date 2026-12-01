"""Section 3.9 - fold-dependent diagnostics, averaged over five fold assignments (revision 2026-11-30).

For each fold seed s in 0..4 (10 folds grouped by perturbation identity):
  global / adaptive scale corrections for every model, the model-free nulls (shrinking the additive
  effect), the singles-based corrector C3, and the matched joint corrector C1 for every distinct
  model (UCE omitted from C1 as a near-duplicate of scBERT).
C3 and all C1 fits of a seed share the SAME folds, the SAME target R, the SAME unit order and the
SAME subsampled training rows; C1's design matrix is C3's design matrix plus the model's columns.
These conditions are asserted, not assumed.

Per-unit errors of every seed are written out; each method's error is then averaged over the five
seeds per (split, perturbation) unit, aggregated to the 122 perturbations and bootstrapped. This
removes dependence on any single fold assignment (seed 0 alone was the most favourable seed for
the unique deep-model contribution).

Outputs (results/sufficiency/): table_S1_sufficiency.csv, table_S2_commonality.csv,
table_S7_contrasts.csv, table_S8a_seed_runs.csv, table_S8b_seed_summary.csv,
matched_per_unit_by_seed.csv, matched_per_unit_mean.csv.   Run from the repository root.
"""
import numpy as np, pandas as pd
import common as c

SEEDS = [0, 1, 2, 3, 4]
C1_MODELS = ["scbert", "scgpt", "gears", "geneformer", "scfoundation", "cpa"]

d = c.load()
pert, Yadd, R, ctrl = d["pert"], d["Y_add"], d["R"], d["ctrl"]
Y, n, G = Yadd + R, len(pert), c.NGENE
mse_add = c.unit_mse(Yadd, Y)
V = c.pmean(mse_add, pert).mean()

F, Dd, A, W = {}, {}, {}, {}
for m in c.MODELS:
    F[m], Dd[m] = c.model_features(d, m)
    A[m], W[m] = c.oracle_alpha(R, Dd[m])
D0 = ctrl - Yadd                                         # negative additive effect (model-free null)
A0, W0 = c.oracle_alpha(R, D0)
SO = c.singles_summaries(d)
X_C3 = c.c3_design(d)
k3 = X_C3.shape[1]
X_C1 = {m: np.c_[X_C3, Dd[m].ravel(), np.repeat(F[m], G, axis=0)] for m in C1_MODELS}
for m in C1_MODELS:                                      # C1 = C3 design + model columns, nothing else
    assert np.array_equal(X_C1[m][:, :k3], X_C3)
    assert X_C1[m].shape[1] == k3 + 1 + F[m].shape[1]

fixed = {"additive": mse_add, "no_change": c.unit_mse(np.broadcast_to(ctrl, Y.shape), Y),
         "loo": c.unit_mse(Yadd + c.loo_gene_mean(R, pert), Y),
         **{f"{m}_raw": c.unit_mse(d["P"][m], Y) for m in c.MODELS}}

long = []
for s in SEEDS:
    fold = c.folds(pert, c.K, s)
    rows = c.subsample_rows(fold, G, np.random.default_rng(s))
    U = dict(fixed)
    for m in c.MODELS:
        U[f"{m}_global"] = c.unit_mse(Yadd + c.global_alpha(A[m], W[m], fold)[:, None] * Dd[m], Y)
    ah = c.gb_alpha(np.vstack([F[m] for m in c.MODELS]), np.concatenate([A[m] for m in c.MODELS]),
                    np.concatenate([W[m] for m in c.MODELS]), np.tile(fold, len(c.MODELS)))
    for i, m in enumerate(c.MODELS):
        U[f"{m}_adaptive"] = c.unit_mse(Yadd + ah[i * n:(i + 1) * n][:, None] * Dd[m], Y)
    U["null_global"] = c.unit_mse(Yadd + c.global_alpha(A0, W0, fold)[:, None] * D0, Y)
    U["null_adaptive"] = c.unit_mse(Yadd + c.gb_alpha(SO, A0, W0, fold)[:, None] * D0, Y)
    U["C3"] = c.unit_mse(Yadd + c.corrector(X_C3, R, fold, rows=rows), Y)
    for m in C1_MODELS:
        U[f"C1_{m}"] = c.unit_mse(Yadd + c.corrector(X_C1[m], R, fold, rows=rows), Y)
    long.append(pd.DataFrame({"fold_seed": s, "pert": pert, "split": d["seed"], **U}))
    print(f"fold seed {s}: C3 {100 * c.pmean(mse_add - U['C3'], pert).mean() / V:.2f}%  unique " +
          "  ".join(f"{m} {100 * c.pmean(U['C3'] - U[f'C1_{m}'], pert).mean() / V:+.2f}%" for m in C1_MODELS),
          flush=True)

L = pd.concat(long, ignore_index=True)
cols = [k for k in L.columns if k not in ("fold_seed", "pert", "split")]
M = L.groupby(["pert", "split"], sort=False)[cols].mean().reset_index()      # average over fold seeds
M = M.set_index(["pert", "split"]).loc[list(zip(pert, d["seed"]))].reset_index()
assert (M.pert.values == pert).all()
mean = {k: M[k].values for k in cols}

# ---- S1: diagnostic ladder (fold-dependent rows averaged over the five fold seeds) ------------
NAMES = [("Additive baseline", "additive", "baseline"), ("No-change baseline", "no_change", "baseline")] + \
        [(f"{m} (raw)", f"{m}_raw", "deep model") for m in c.MODELS] + \
        [(f"{m} + global alpha", f"{m}_global", "calibrated model") for m in c.MODELS] + \
        [(f"{m} + adaptive alpha", f"{m}_adaptive", "calibrated model") for m in c.MODELS] + \
        [("Additive effect + global alpha (model-free null)", "null_global", "model-free null"),
         ("Additive effect + adaptive alpha (model-free null)", "null_adaptive", "model-free null"),
         ("Singles-only corrector (C3)", "C3", "singles-only"),
         ("LOO per-gene mean (transductive)", "loo", "transductive diagnostic")]
t1 = []
for name, k, cls in NAMES:
    v = mse_add - mean[k]
    adv, lo, hi = c.boot(v, pert)
    t1.append(dict(method=name, cls=cls, mse=c.pmean(mean[k], pert).mean(), adv=adv, ci_lo=lo, ci_hi=hi,
                   p_perm=c.gperm(v, pert), pct_resid_var=100 * adv / V,
                   win=float((c.pmean(v, pert) > 0).mean())))

# ---- S2: matched C1-vs-C3 commonality ---------------------------------------------------------
fS = c.boot(mse_add - mean["C3"], pert)[0] / V
t2 = []
for m in C1_MODELS:
    fM = c.boot(mse_add - mean[f"{m}_adaptive"], pert)[0] / V
    fSM = c.boot(mse_add - mean[f"C1_{m}"], pert)[0] / V
    dm, lo, hi = c.boot(mean["C3"] - mean[f"C1_{m}"], pert)
    t2.append(dict(model=m, f_singles=100 * fS, f_model=100 * fM, f_both=100 * fSM,
                   unique_singles=100 * (fSM - fM), unique_model=100 * (fSM - fS),
                   redundant=100 * (fS + fM - fSM), unexplained=100 * (1 - fSM),
                   unique_model_adv=dm, ci_lo=lo, ci_hi=hi, unique_model_lower_pct=100 * lo / V,
                   unique_model_upper_pct=100 * hi / V, p_perm=c.gperm(mean["C3"] - mean[f"C1_{m}"], pert)))

# ---- S7: paired contrasts -----------------------------------------------------------------------
t7 = []


def contrast(label, better, worse):
    a_, lo, hi = c.boot(worse - better, pert)
    t7.append(dict(contrast=label, diff=a_, ci_lo=lo, ci_hi=hi, pct_resid_var=100 * a_ / V,
                   p_perm=c.gperm(worse - better, pert)))


for m in c.MODELS:
    contrast(f"{m}: adaptive minus global alpha", mean[f"{m}_adaptive"], mean[f"{m}_global"])
for m in c.MODELS:
    contrast(f"{m} + global alpha minus model-free null (global)", mean[f"{m}_global"], mean["null_global"])
for m in c.MODELS:
    contrast(f"{m} + adaptive alpha minus model-free null (adaptive)", mean[f"{m}_adaptive"], mean["null_adaptive"])
for m in C1_MODELS:
    contrast(f"C3 minus {m} + adaptive alpha", mean["C3"], mean[f"{m}_adaptive"])
contrast("C3 minus model-free null (adaptive)", mean["C3"], mean["null_adaptive"])

# ---- S8: per-seed spread ----------------------------------------------------------------------
runs = []
for s, g in L.groupby("fold_seed"):
    a = g.additive.values
    rec = lambda k: 100 * c.pmean(a - g[k].values, pert).mean() / V
    runs.append(dict(fold_seed=s, C3_pct=rec("C3"), null_global_pct=rec("null_global"),
                     null_adaptive_pct=rec("null_adaptive"),
                     **{f"unique_{m}_pct": 100 * c.pmean(g.C3.values - g[f"C1_{m}"].values, pert).mean() / V
                        for m in C1_MODELS}))
runs = pd.DataFrame(runs)
summ = runs.drop(columns="fold_seed").agg(["mean", "min", "max", "std"]).T.reset_index().rename(columns={"index": "quantity"})

out = c.OUT
pd.DataFrame(t1).to_csv(out / "table_S1_sufficiency.csv", index=False)
pd.DataFrame(t2).to_csv(out / "table_S2_commonality.csv", index=False)
pd.DataFrame(t7).to_csv(out / "table_S7_contrasts.csv", index=False)
runs.to_csv(out / "table_S8a_seed_runs.csv", index=False)
summ.to_csv(out / "table_S8b_seed_summary.csv", index=False)
L.to_csv(out / "matched_per_unit_by_seed.csv", index=False)
M.to_csv(out / "matched_per_unit_mean.csv", index=False)
pd.set_option("display.width", 230)
print(pd.DataFrame(t2).round(4).to_string(index=False))
print(summ.round(3).to_string(index=False))
