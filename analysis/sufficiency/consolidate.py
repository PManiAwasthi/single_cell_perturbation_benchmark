"""Section 3.9 - fold-independent tables (Supplementary Tables S3, S4, S6).

Fold-dependent diagnostics (scale corrections, model-free nulls, C3, C1; Tables 5-6, S1, S2, S7, S8)
are produced by matched.py, averaged over five fold assignments (revision 2026-11-30).

  S3  rho(residual fraction, total magnitude) and its mechanical permutation null, 122 perturbations
  S4  grouped (perturbation) vs ungrouped (310 split-slots) bootstrap for every model's raw advantage
  S6  scale-correction geometry: alpha* = cos(D,R) * ||R|| / ||D|| per deviation, and pooled alpha

Run from the repository root:  python analysis/sufficiency/consolidate.py
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import common as c

d = c.load()
pert, Yadd, R, ctrl = d["pert"], d["Y_add"], d["R"], d["ctrl"]
Y, n = Yadd + R, len(pert)
mse_add = c.unit_mse(Yadd, Y)

# ---- S6: geometry ------------------------------------------------------------------------------
D0 = ctrl - Yadd
A0, W0 = c.oracle_alpha(R, D0)
geo = []
for name in ["no-change deviation (model-free)"] + c.MODELS:
    D = D0 if name.startswith("no-change") else d["P"][name] - Yadd
    A, W = c.oracle_alpha(R, D)
    cos = (R * D).sum(1) / (np.linalg.norm(R, axis=1) * np.linalg.norm(D, axis=1))
    ratio = np.linalg.norm(D, axis=1) / np.linalg.norm(R, axis=1)
    geo.append(dict(deviation=name, median_cos=c.pmean(cos, pert).median(),
                    median_norm_ratio=c.pmean(ratio, pert).median(),
                    median_alpha_star=c.pmean(A, pert).median(), pooled_alpha=(A * W).sum() / W.sum()))

# ---- S3: rho(residual fraction, total magnitude) on the 122 perturbations ------------------------
uu = pd.DataFrame({"p": pert, "rR": np.sqrt((R ** 2).mean(1)), "rT": np.sqrt(((Y - ctrl) ** 2).mean(1))})
uu = uu.groupby("p").first()                       # ground truth is split-invariant
rR, rT = uu.rR.values, uu.rT.values
obs = spearmanr(rR / rT, rT).statistic
r2 = np.random.default_rng(1)
null = np.array([spearmanr(rR[r2.permutation(len(rR))] / rT, rT).statistic for _ in range(c.NBOOT)])
rho_row = dict(unit="perturbation (n=122)", observed_rho=obs, mechanical_null_mean=null.mean(),
               null_lo=np.percentile(null, 2.5), null_hi=np.percentile(null, 97.5),
               frac_null_at_or_below_obs=float((null <= obs).mean()), n_permutations=c.NBOOT)

# ---- S4: grouped vs ungrouped bootstrap -----------------------------------------------------------
proto = []
for m in c.MODELS:
    v = mse_add - c.unit_mse(d["P"][m], Y)
    r = np.random.default_rng(0)
    b_ug = [r.choice(v, len(v), replace=True).mean() for _ in range(c.NBOOT)]
    a_, l_, h_ = c.boot(v, pert)
    proto.append(dict(model=m, grouped_adv=a_, grouped_lo=l_, grouped_hi=h_,
                      ungrouped_adv=v.mean(), ungrouped_lo=np.percentile(b_ug, 2.5),
                      ungrouped_hi=np.percentile(b_ug, 97.5), ci_width_grouped=h_ - l_,
                      ci_width_ungrouped=np.percentile(b_ug, 97.5) - np.percentile(b_ug, 2.5)))

out = c.OUT
pd.DataFrame([rho_row]).to_csv(out / "table_S3_rho_null.csv", index=False)
pd.DataFrame(proto).to_csv(out / "table_S4_protocol.csv", index=False)
pd.DataFrame(geo).to_csv(out / "table_S6_alpha_geometry.csv", index=False)
pd.set_option("display.width", 200)
for name in ["table_S3_rho_null", "table_S4_protocol", "table_S6_alpha_geometry"]:
    print(f"\n=== {name} ===\n" + pd.read_csv(out / f"{name}.csv").round(5).to_string(index=False))
