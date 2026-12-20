"""Descriptive biology of the non-additive residual (observed data only; no model predictions).

Three questions, each answered on the 122 held-out doubles x 1000 readout genes:
  1. Is the combined response smaller or larger than the additive sum?  Per double, the slope of the
     observed total response T = AB - ctrl on the additive effect a = A + B - 2 ctrl (through the origin):
     s < 1 means the double moves genes less than the two singles together (sub-additive, buffering-like).
  2. Is the residual spread evenly over readout genes, or concentrated in a few?  Share of total residual
     sum of squares carried by the top 5% of readout genes (uniform spread would give 5%).
  3. Is it spread evenly over doubles?  Share carried by the top 10% of doubles.
Intervals: percentile bootstrap over the 122 doubles (2000 resamples, seed 0).
Caveat recorded in the paper: sampling noise in the singles also pulls s below 1 (regression dilution),
so (1) is descriptive, not proof of a biological mechanism.

Run from the repository root:  python analysis/biology/residual_biology.py
Writes results/biology/{residual_biology_summary.json, slope_per_double.csv, top_genes.csv, top_doubles.csv}
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("results/biology")
OUT.mkdir(parents=True, exist_ok=True)
t = pd.read_parquet("experiments/p3b/outputs/analysis_table.parquet",
                    columns=["pert_group", "gene_name", "AB", "A", "B", "ctrl", "add"])
gt = t.drop_duplicates(["pert_group", "gene_name"]).sort_values(["pert_group", "gene_name"]).reset_index(drop=True)
assert gt.groupby("pert_group").size().nunique() == 1 and gt.pert_group.nunique() == 122
gt["a"] = gt["add"] - gt["ctrl"]
gt["T"] = gt["AB"] - gt["ctrl"]
gt["R"] = gt["AB"] - gt["add"]

# 1. sub-additivity slope per double
per = gt.groupby("pert_group").apply(lambda d: pd.Series({
    "slope": float((d["T"] * d["a"]).sum() / (d["a"] ** 2).sum()),
    "cos_a_R": float((d["a"] * d["R"]).sum() / np.sqrt((d["a"] ** 2).sum() * (d["R"] ** 2).sum())),
    "rms_R": float(np.sqrt((d["R"] ** 2).mean())),
    "rms_T": float(np.sqrt((d["T"] ** 2).mean()))}), include_groups=False)
per.to_csv(OUT / "slope_per_double.csv")
rng = np.random.default_rng(0)
s = per["slope"].values
boot = np.array([np.median(rng.choice(s, len(s), replace=True)) for _ in range(2000)])

# 2. concentration over readout genes
gss = gt.groupby("gene_name")["R"].apply(lambda r: float((r ** 2).sum())).sort_values(ascending=False)
top_g = int(round(0.05 * len(gss)))
gene_share = float(gss.iloc[:top_g].sum() / gss.sum())
gss.head(20).rename("residual_ss").to_csv(OUT / "top_genes.csv")
gboot = []
units = gt.pert_group.unique()
gidx = {u: d for u, d in gt.groupby("pert_group")}
for _ in range(500):
    pick = rng.choice(units, len(units), replace=True)
    g = pd.concat([gidx[u] for u in pick]).groupby("gene_name")["R"].apply(lambda r: float((r ** 2).sum()))
    g = g.sort_values(ascending=False)
    gboot.append(g.iloc[:top_g].sum() / g.sum())

# 3. concentration over doubles
pss = gt.groupby("pert_group")["R"].apply(lambda r: float((r ** 2).sum())).sort_values(ascending=False)
top_p = int(round(0.10 * len(pss)))
pert_share = float(pss.iloc[:top_p].sum() / pss.sum())
per.sort_values("rms_R", ascending=False).head(10).to_csv(OUT / "top_doubles.csv")

summary = dict(
    n_doubles=int(len(per)), n_genes=int(len(gss)),
    slope_median=float(np.median(s)), slope_q25=float(np.quantile(s, .25)), slope_q75=float(np.quantile(s, .75)),
    slope_median_ci=[float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
    frac_slope_below_1=float((s < 1).mean()),
    cos_a_R_median=float(per["cos_a_R"].median()), frac_cos_negative=float((per["cos_a_R"] < 0).mean()),
    top5pct_genes_n=top_g, top5pct_genes_share=gene_share,
    top5pct_genes_share_ci=[float(np.quantile(gboot, .025)), float(np.quantile(gboot, .975))],
    top10pct_doubles_n=top_p, top10pct_doubles_share=pert_share,
    top_genes=gss.head(10).index.tolist(), top_doubles=per.sort_values("rms_R", ascending=False).head(5).index.tolist(),
)
(OUT / "residual_biology_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
