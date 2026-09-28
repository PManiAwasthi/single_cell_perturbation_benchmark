"""Section 3.9 - information-sufficiency diagnostics (Tables 5-6, Supplementary Tables S1-S4, S6-S7).

Convention (whole script): unit = perturbation identity (n = 122), each contributing its mean over
the splits in which it was held out; 95% percentile bootstrap over the 122 perturbations; grouped
sign-flip permutation tests. C3, C1, global and adaptive alpha are DIAGNOSTICS, not predictors.

Revision 2026-09-27:
  * model-free null for the alpha analyses: the additive effect itself, shrunk by the same global /
    adaptive alpha procedure (deviation D0 = Y_ctrl - Y_add, i.e. the no-change deviation)
  * alpha geometry: alpha* = cos(D,R) * ||R|| / ||D||, reported per model (Table S6)
  * paired contrasts with CIs (Table S7)
  * rho(residual fraction, total magnitude) and its permutation null on the 122 perturbations
    (previously computed over the 310 split-slots)
  * per-unit MSEs written out for the gene-jackknife in sensitivity.py
The random-number stream of the C3/C1 fits is unchanged, so Tables S1/S2 reproduce exactly.

Run from the repository root:  python analysis/sufficiency/consolidate.py
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import common as c

d = c.load()
pert, Yadd, R, ctrl = d["pert"], d["Y_add"], d["R"], d["ctrl"]
Y, n, G = Yadd + R, len(pert), c.NGENE
fold = c.folds(pert)
rng = np.random.default_rng(c.SEED)                  # consumed ONLY by the C3/C1 fits, in this order
mse_add = c.unit_mse(Yadd, Y)
V = c.pmean(mse_add, pert).mean()                    # additive MSE = mean squared residual (0.00920)

F, Dd, A, W = {}, {}, {}, {}
for m in c.MODELS:
    F[m], Dd[m] = c.model_features(d, m)
    A[m], W[m] = c.oracle_alpha(R, Dd[m])
ah = c.gb_alpha(np.vstack([F[m] for m in c.MODELS]), np.concatenate([A[m] for m in c.MODELS]),
                np.concatenate([W[m] for m in c.MODELS]), np.tile(fold, len(c.MODELS)))

# model-free null: shrink the additive effect (deviation of the no-change prediction from Y_add)
D0 = ctrl - Yadd
A0, W0 = c.oracle_alpha(R, D0)
null_global = c.global_alpha(A0, W0, fold)
null_adapt = c.gb_alpha(c.singles_summaries(d), A0, W0, fold)   # adaptive alpha from singles-only features

print("fitting singles-only corrector (C3) ...", flush=True)
X_C3 = c.c3_design(d)
P_C3 = c.corrector(X_C3, R, fold, rng)
mse_C3 = c.unit_mse(Yadd + P_C3, Y)
loo = c.loo_gene_mean(R, pert)
mse_loo = c.unit_mse(Yadd + loo, Y)

U = {"additive": mse_add}                            # per-unit MSEs, written out at the end
rows = []


def add(name, mse_u, cls, key=None):
    adv, lo, hi = c.boot(mse_add - mse_u, pert)
    rows.append(dict(method=name, cls=cls, mse=c.pmean(mse_u, pert).mean(), adv=adv, ci_lo=lo,
                     ci_hi=hi, p_perm=c.gperm(mse_add - mse_u, pert), pct_resid_var=100 * adv / V,
                     win=float((c.pmean(mse_add - mse_u, pert) > 0).mean())))
    if key:
        U[key] = mse_u


add("Additive baseline", mse_add, "baseline")
add("No-change baseline", c.unit_mse(np.broadcast_to(ctrl, Y.shape), Y), "baseline")
for m in c.MODELS:
    add(f"{m} (raw)", c.unit_mse(d["P"][m], Y), "deep model", f"{m}_raw")
for m in c.MODELS:
    ag = c.global_alpha(A[m], W[m], fold)
    add(f"{m} + global alpha", c.unit_mse(Yadd + ag[:, None] * Dd[m], Y), "calibrated model",
        f"{m}_global")
for i, m in enumerate(c.MODELS):
    add(f"{m} + adaptive alpha", c.unit_mse(Yadd + ah[i * n:(i + 1) * n][:, None] * Dd[m], Y),
        "calibrated model", f"{m}_adaptive")
add("Additive effect + global alpha (model-free null)",
    c.unit_mse(Yadd + null_global[:, None] * D0, Y), "model-free null", "null_global")
add("Additive effect + adaptive alpha (model-free null)",
    c.unit_mse(Yadd + null_adapt[:, None] * D0, Y), "model-free null", "null_adaptive")
add("Singles-only corrector (C3)", mse_C3, "singles-only", "C3")
add("LOO per-gene mean (transductive)", mse_loo, "transductive diagnostic", "loo")

# ---- commonality: matched joint corrector C1 (C3 features + one model's information) ------------
comm = []
fS = c.boot(mse_add - mse_C3, pert)[0] / V
for m in ["scbert", "geneformer", "gears"]:
    uf = np.repeat(F[m], G, axis=0)
    X_C1 = np.c_[X_C3, Dd[m].ravel(), uf]
    mse_C1 = c.unit_mse(Yadd + c.corrector(X_C1, R, fold, rng), Y)
    U[f"C1_{m}"] = mse_C1
    i = c.MODELS.index(m)
    mse_M = c.unit_mse(Yadd + ah[i * n:(i + 1) * n][:, None] * Dd[m], Y)
    fM = c.boot(mse_add - mse_M, pert)[0] / V
    fSM = c.boot(mse_add - mse_C1, pert)[0] / V
    dm, lo, hi = c.boot(mse_C3 - mse_C1, pert)
    comm.append(dict(model=m, f_singles=100 * fS, f_model=100 * fM, f_both=100 * fSM,
                     unique_singles=100 * (fSM - fM), unique_model=100 * (fSM - fS),
                     redundant=100 * (fS + fM - fSM), unexplained=100 * (1 - fSM),
                     unique_model_adv=dm, ci_lo=lo, ci_hi=hi,
                     unique_model_upper_pct=100 * hi / V,
                     p_perm=c.gperm(mse_C3 - mse_C1, pert)))
    print(f"  C1 {m} done", flush=True)

# ---- alpha geometry (Table S6): why a single scalar helps any positively correlated deviation -----
geo = []
for name, D, a_star in [("no-change deviation (model-free)", D0, A0)] + [(m, Dd[m], A[m]) for m in c.MODELS]:
    cos = (R * D).sum(1) / (np.linalg.norm(R, axis=1) * np.linalg.norm(D, axis=1))
    ratio = np.linalg.norm(D, axis=1) / np.linalg.norm(R, axis=1)
    pm = lambda v: c.pmean(v, pert)
    geo.append(dict(deviation=name, median_cos=pm(cos).median(), median_norm_ratio=pm(ratio).median(),
                    median_alpha_star=pm(a_star).median(),
                    pooled_alpha=(a_star * (W0 if name.startswith("no-change") else W[name])).sum()
                    / (W0 if name.startswith("no-change") else W[name]).sum()))

# ---- paired contrasts (Table S7) ---------------------------------------------------------------
con = []


def contrast(label, better, worse):
    a_, lo, hi = c.boot(worse - better, pert)
    con.append(dict(contrast=label, diff=a_, ci_lo=lo, ci_hi=hi, pct_resid_var=100 * a_ / V,
                    p_perm=c.gperm(worse - better, pert)))


for m in c.MODELS:
    contrast(f"{m}: adaptive minus global alpha", U[f"{m}_adaptive"], U[f"{m}_global"])
for m in c.MODELS:
    contrast(f"{m} + global alpha minus model-free null (global)", U[f"{m}_global"], U["null_global"])
for m in ["scbert", "geneformer", "gears"]:
    contrast(f"C3 minus {m} + adaptive alpha", U["C3"], U[f"{m}_adaptive"])
contrast("C3 minus model-free null (adaptive)", U["C3"], U["null_adaptive"])

# ---- rho(residual fraction, total magnitude) on the 122 perturbations (Table S3) ---------------
uu = pd.DataFrame({"p": pert, "rR": np.sqrt((R ** 2).mean(1)), "rT": np.sqrt(((Y - ctrl) ** 2).mean(1))})
uu = uu.groupby("p").first()                       # ground truth is split-invariant
rR, rT = uu.rR.values, uu.rT.values
obs = spearmanr(rR / rT, rT).statistic
r2 = np.random.default_rng(1)
null = np.array([spearmanr(rR[r2.permutation(len(rR))] / rT, rT).statistic for _ in range(c.NBOOT)])
rho_row = dict(unit="perturbation (n=122)", observed_rho=obs, mechanical_null_mean=null.mean(),
               null_lo=np.percentile(null, 2.5), null_hi=np.percentile(null, 97.5),
               frac_null_at_or_below_obs=float((null <= obs).mean()))

# ---- grouped vs ungrouped bootstrap (Table S4) --------------------------------------------------
proto = []
for m in c.MODELS:
    v = mse_add - U[f"{m}_raw"]
    r = np.random.default_rng(0)
    b_ug = [r.choice(v, len(v), replace=True).mean() for _ in range(c.NBOOT)]
    a_, l_, h_ = c.boot(v, pert)
    proto.append(dict(model=m, grouped_adv=a_, grouped_lo=l_, grouped_hi=h_,
                      ungrouped_adv=v.mean(), ungrouped_lo=np.percentile(b_ug, 2.5),
                      ungrouped_hi=np.percentile(b_ug, 97.5), ci_width_grouped=h_ - l_,
                      ci_width_ungrouped=np.percentile(b_ug, 97.5) - np.percentile(b_ug, 2.5)))

out = c.OUT
pd.DataFrame(rows).to_csv(out / "table_S1_sufficiency.csv", index=False)
pd.DataFrame(comm).to_csv(out / "table_S2_commonality.csv", index=False)
pd.DataFrame([rho_row]).to_csv(out / "table_S3_rho_null.csv", index=False)
pd.DataFrame(proto).to_csv(out / "table_S4_protocol.csv", index=False)
pd.DataFrame(geo).to_csv(out / "table_S6_alpha_geometry.csv", index=False)
pd.DataFrame(con).to_csv(out / "table_S7_contrasts.csv", index=False)
pd.DataFrame({"pert": pert, "seed": d["seed"], **U}).to_csv(out / "per_unit_mse.csv", index=False)
pd.set_option("display.width", 230)
for name in ["table_S1_sufficiency", "table_S2_commonality", "table_S3_rho_null",
             "table_S6_alpha_geometry", "table_S7_contrasts"]:
    print(f"\n=== {name} ===\n" + pd.read_csv(out / f"{name}.csv").round(5).to_string(index=False))
