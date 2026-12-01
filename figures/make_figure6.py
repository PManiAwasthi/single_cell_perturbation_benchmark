"""Figure 6 - information sufficiency of single-perturbation-derived features.

Reads results/sufficiency/table_S1_sufficiency.csv, table_S2_commonality.csv, table_S5_robustness.csv,
table_S10_gene_disjoint.csv.
scBERT and UCE are near-duplicate prediction streams and are shown as one method (scBERT/UCE).
Laid out for full-page print width (190 mm). Run from the repository root.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

RES, F = "results/sufficiency/", "results/figures/"
os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.size": 6.5, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})
t1 = pd.read_csv(RES + "table_S1_sufficiency.csv")
t2 = pd.read_csv(RES + "table_S2_commonality.csv")
t5 = pd.read_csv(RES + "table_S5_robustness.csv")

NAME = {"scbert": "scBERT/UCE", "scgpt": "scGPT", "gears": "GEARS", "geneformer": "Geneformer",
        "scfoundation": "scFoundation", "cpa": "CPA"}


def label(m):
    if m.startswith("Additive effect"):
        return "Model-free null, " + ("global α" if "global" in m else "adaptive α")
    if m.startswith("Singles-only"):
        return "Residual corrector, no model (C3)"
    if m.startswith("LOO"):
        return "LOO per-gene mean (transductive)"
    if m.endswith("baseline"):
        return m
    k = m.split()[0]
    if "(raw)" in m:
        return NAME[k] + ", uncorrected"
    return NAME[k] + (", global α" if "global" in m else ", adaptive α")


COL = {"baseline": "#4d4d4d", "deep model": "#c0392b", "calibrated model": "#2980b9",
       "model-free null": "#f39c12", "singles-only": "#1e8449", "transductive diagnostic": "#8e44ad"}
LEG = {"baseline": "baseline", "deep model": "deep model, uncorrected",
       "calibrated model": "deep model + scale correction", "model-free null": "model-free null (no model)",
       "singles-only": "residual corrector, no model", "transductive diagnostic": "transductive diagnostic"}

fig = plt.figure(figsize=(7.5, 6.4))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], wspace=1.05, hspace=.45)
ax = [fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])]

# (a) diagnostic correctors against the additive baseline -----------------------------------
s = t1[~t1.method.str.startswith("uce") & (t1.method != "cpa (raw)")].copy()
s["lab"] = s.method.map(label)
s = s.sort_values("adv")
y = np.arange(len(s))
ax[0].barh(y, s.adv, color=[COL[c] for c in s.cls], height=.75)
ax[0].errorbar(s.adv, y, xerr=[s.adv - s.ci_lo, s.ci_hi - s.adv], fmt="none", ecolor="k", lw=.7)
ax[0].set_yticks(y)
ax[0].set_yticklabels(s.lab, fontsize=6.3)
ax[0].axvline(0, color="k", lw=.8)
ax[0].set_xlabel("MSE advantage over the additive baseline")
ax[0].set_title("a  Advantage over the additive baseline\n(n = 122; uncorrected CPA off scale)",
                fontsize=7.5, loc="left")
h = [plt.Rectangle((0, 0), 1, 1, color=COL[k]) for k in LEG]
ax[0].legend(h, LEG.values(), fontsize=5.6, loc="upper left")

# (b) unique deep-model contribution, matched C1 minus C3 ---------------------------------------
t10 = pd.read_csv(RES + "table_S10_gene_disjoint.csv").set_index("quantity")
Vr = t1.set_index("method").loc["Singles-only corrector (C3)"]
Vadd = Vr.adv / Vr.pct_resid_var * 100                      # additive MSE = mean squared residual
order = ["scbert", "scgpt", "gears", "geneformer", "scfoundation", "cpa"]
b = t2.set_index("model").loc[order]
yb = np.arange(len(order))[::-1]
ax[1].errorbar(b.unique_model, yb, xerr=[b.unique_model - b.unique_model_lower_pct,
                                         b.unique_model_upper_pct - b.unique_model],
               fmt="o", color="#2c3e50", ms=3.5, lw=.9, capsize=1.8, label="primary (5 fold assignments)")
t12 = pd.read_csv(RES + "table_S12_equal_information.csv").set_index("quantity")
ei = [t12.loc[f"unique {m} contribution, C3 minus C1 (equal information)"] for m in order]
ax[1].errorbar([e.pct_resid_var for e in ei], yb - .2,
               xerr=[[e.pct_resid_var - e.pct_lo for e in ei], [e.pct_hi - e.pct_resid_var for e in ei]],
               fmt="s", mfc="white", color="#b9770e", ms=3.0, lw=.7, capsize=1.5, label="equal information")
gd = [t10.loc[f"unique {m} contribution, C3 minus C1 (gene-disjoint)"] for m in order]
ax[1].errorbar([g.pct_resid_var for g in gd], yb - .4,
               xerr=[[g.pct_resid_var - 100 * g.ci_lo / Vadd for g in gd], [100 * g.ci_hi / Vadd - g.pct_resid_var for g in gd]],
               fmt="o", mfc="white", color="#1e8449", ms=3.2, lw=.7, capsize=1.5, label="gene-disjoint training")
ax[1].axvline(0, color="k", lw=.8)
ax[1].set_yticks(yb - .2)
ax[1].set_yticklabels([NAME[m].replace("/UCE", "") for m in order], fontsize=6.3)
ax[1].set_xlabel("unique deep-model contribution\n(% of residual variance, 95% CI)")
ax[1].legend(fontsize=5.2, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3, handletextpad=.3, columnspacing=.8)
ax[1].set_title("b  Matched C1 minus C3, three calibration regimes", fontsize=7.5, loc="left")

# (c) robustness of C3 (fold assignment 0) plus exact gene-disjoint control ----------------------
g0 = t10.loc["C3 advantage over additive (gene-disjoint)"]
t5x = pd.concat([t5, pd.DataFrame([dict(variant="C3, gene-disjoint training", adv=g0.estimate, ci_lo=g0.ci_lo,
                                        ci_hi=g0.ci_hi, pct_resid_var=g0.pct_resid_var)])], ignore_index=True)
a = t5x.iloc[::-1].reset_index(drop=True)
yy = np.arange(len(a))
floor = t5.loc[t5.variant.str.startswith("Shuffled"), "pct_resid_var"].iloc[0]
V = Vadd
cols = ["#1e8449" if "gene-disjoint" in v else ("#7f8c8d" if v.startswith(("Shuffled", "LOO")) else "#34495e")
        for v in a.variant]
ax[2].barh(yy, a.pct_resid_var, color=cols, height=.7)
ax[2].errorbar(a.pct_resid_var, yy, xerr=[a.pct_resid_var - 100 * a.ci_lo / V, 100 * a.ci_hi / V - a.pct_resid_var],
               fmt="none", ecolor="k", lw=.7)
ax[2].set_yticks(yy)
ax[2].set_yticklabels([v.replace(" of calibration perturbations", " of calibration").replace("gene identity", "readout-gene index") for v in a.variant],
                      fontsize=6.2)
ax[2].axvline(floor, color="#c0392b", ls="--", lw=1)
ax[2].text(floor + .8, len(a) - .45, f"shuffled-target floor ({floor:.1f}%)", color="#c0392b", fontsize=5.6)
ax[2].set_xlabel("% residual variance (95% CI)")
ax[2].set_title("c  Robustness of C3", fontsize=7.5, loc="left")

for ext in ("png", "pdf"):
    fig.savefig(F + "Figure6_sufficiency." + ext, dpi=600, bbox_inches="tight")
print("Figure 6 written")
