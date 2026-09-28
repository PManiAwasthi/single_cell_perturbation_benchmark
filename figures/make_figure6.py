"""Figure 6 - information sufficiency of single-perturbation-derived features.

Reads results/sufficiency/table_S1_sufficiency.csv, table_S2_commonality.csv, table_S5_robustness.csv.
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
        return "Singles-based corrector (C3)"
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
       "singles-only": "singles-based corrector", "transductive diagnostic": "transductive diagnostic"}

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

# (b) commonality decomposition --------------------------------------------------------------
comp = [("unique_singles", "unique:\nsingles"), ("redundant", "shared"),
        ("unique_model", "unique:\ndeep model"), ("unexplained", "unex-\nplained")]
MC = {"scbert": "#1f77b4", "geneformer": "#9467bd", "gears": "#d62728"}
MN = {"scbert": "scBERT", "geneformer": "Geneformer", "gears": "GEARS"}
w = .26
for i, r in t2.reset_index(drop=True).iterrows():
    xs = np.arange(len(comp)) + (i - 1) * w
    ax[1].bar(xs, [r[c] for c, _ in comp], w, color=MC[r.model], edgecolor="k", lw=.4, label=MN[r.model])
    ax[1].text(xs[2], r.unique_model - 2.6, f"{r.unique_model:.1f}", ha="center", fontsize=5.5)
ax[1].axhline(0, color="k", lw=.8)
ax[1].set_xticks(np.arange(len(comp)))
ax[1].set_xticklabels([l for _, l in comp], fontsize=6.3)
ax[1].set_ylabel("% of residual variance")
ax[1].legend(fontsize=6, loc="upper left")
ax[1].set_title("b  Commonality: C3 vs matched C1", fontsize=7.5, loc="left")

# (c) robustness of C3 --------------------------------------------------------------------
a = t5.iloc[::-1].reset_index(drop=True)
yy = np.arange(len(a))
floor = t5.loc[t5.variant.str.startswith("Shuffled"), "pct_resid_var"].iloc[0]
V = t5.adv.iloc[0] / t5.pct_resid_var.iloc[0] * 100        # additive MSE (mean squared residual)
cols = ["#1e8449" if "gene-out" in v else ("#7f8c8d" if v.startswith(("Shuffled", "LOO")) else "#34495e")
        for v in a.variant]
ax[2].barh(yy, a.pct_resid_var, color=cols, height=.7)
ax[2].errorbar(a.pct_resid_var, yy, xerr=[a.pct_resid_var - 100 * a.ci_lo / V, 100 * a.ci_hi / V - a.pct_resid_var],
               fmt="none", ecolor="k", lw=.7)
ax[2].set_yticks(yy)
ax[2].set_yticklabels([v.replace(" of calibration perturbations", " of calibration") for v in a.variant],
                      fontsize=6.2)
ax[2].axvline(floor, color="#c0392b", ls="--", lw=1)
ax[2].text(floor + .8, len(a) - .45, f"shuffled-target floor ({floor:.1f}%)", color="#c0392b", fontsize=5.6)
ax[2].set_xlabel("% residual variance (95% CI)")
ax[2].set_title("c  Robustness of C3", fontsize=7.5, loc="left")

for ext in ("png", "pdf"):
    fig.savefig(F + "Figure6_sufficiency." + ext, dpi=600, bbox_inches="tight")
print("Figure 6 written")
