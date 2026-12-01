"""Conference Figure 3 - the matched comparison under three calibration regimes.

Reads results/sufficiency: table_S1, S2, S7 (primary), S12 (split-matched), S10/S10b (gene-disjoint), S13
(matched scale correction in the restricted regimes). Five distinct non-CPA models (UCE omitted as a
near-duplicate of scBERT). Run from the repository root.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

RES, F = "results/sufficiency/", "results/figures/"
os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})
NC = ["scbert", "scgpt", "gears", "geneformer", "scfoundation"]
NAME = {"scbert": "scBERT", "scgpt": "scGPT", "gears": "GEARS", "geneformer": "Geneformer", "scfoundation": "scFoundation"}
S1 = pd.read_csv(RES + "table_S1_sufficiency.csv").set_index("method")
S2 = pd.read_csv(RES + "table_S2_commonality.csv").set_index("model")
S7 = pd.read_csv(RES + "table_S7_contrasts.csv").set_index("contrast")
S10 = pd.read_csv(RES + "table_S10_gene_disjoint.csv").set_index("quantity")
S10b = pd.read_csv(RES + "table_S10b_gene_disjoint_nulls.csv").set_index("quantity")
S10c = pd.read_csv(RES + "table_S10c_gene_disjoint_jackknife.csv").set_index("contrast")
S12 = pd.read_csv(RES + "table_S12_equal_information.csv").set_index("quantity")
S13 = pd.read_csv(RES + "table_S13_scale_restricted.csv")
c3 = S1.loc["Singles-only corrector (C3)"]
V = c3.adv / c3.pct_resid_var * 100                       # additive MSE = mean squared residual
pct = lambda x: 100 * x / V

REG = ["Primary\n(~110 doubles)", "Split-matched\n(60 doubles)", "Gene-disjoint\n(~111 doubles)"]
# (value, lo, hi) in % residual variance
C3 = [(c3.pct_resid_var, pct(c3.ci_lo), pct(c3.ci_hi)),
      tuple(S12.loc["C3 advantage over additive (equal information)", ["pct_resid_var", "pct_lo", "pct_hi"]]),
      (S10.loc["C3 advantage over additive (gene-disjoint)", "pct_resid_var"],
       pct(S10.loc["C3 advantage over additive (gene-disjoint)", "ci_lo"]), pct(S10.loc["C3 advantage over additive (gene-disjoint)", "ci_hi"]))]
na = S1.loc["Additive effect + adaptive alpha (model-free null)"]
gdn = S10b.loc["null_adaptive_gd advantage over additive"]
SH = [(na.pct_resid_var, pct(na.ci_lo), pct(na.ci_hi)),
      tuple(S12.loc["null_adaptive advantage over additive (equal information)", ["pct_resid_var", "pct_lo", "pct_hi"]]),
      (gdn.pct_resid_var, pct(gdn.ci_lo), pct(gdn.ci_hi))]
C1 = [[S2.loc[m, "f_both"] for m in NC],
      [S12.loc[f"C1_{m} advantage over additive (equal information)", "pct_resid_var"] for m in NC],
      [S10.loc[f"C1_{m} advantage over additive (gene-disjoint)", "pct_resid_var"] for m in NC]]

fig = plt.figure(figsize=(4.8, 4.6))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=.75, wspace=.55)
ax = fig.add_subplot(gs[0, :])
x = np.arange(3)
w = .26
for k, (lab, data, col) in enumerate([("C3: corrector, no model", C3, "#1e8449"),
                                       ("Model-free shrinkage (adaptive α)", SH, "#e69f00")]):
    v = np.array([d[0] for d in data]); lo = np.array([d[1] for d in data]); hi = np.array([d[2] for d in data])
    ax.bar(x + (k - 1) * w, v, w, color=col, label=lab)
    ax.errorbar(x + (k - 1) * w, v, yerr=[v - lo, hi - v], fmt="none", ecolor="k", lw=.7, capsize=1.5)
c1m = np.array([np.mean(c) for c in C1])
ax.bar(x + w, c1m, w, color="#2c6fbb", label="C1: C3 + one model (dots: 5 models)")
for i, c in enumerate(C1):
    ax.scatter(np.full(len(c), i + w) + np.linspace(-.07, .07, len(c)), c, s=6, color="k", zorder=3)
ax.set_xticks(x)
ax.set_xticklabels(REG)
ax.set_ylabel("% of residual variance\nexplained (95% CI)")
ax.set_ylim(0, 52)
ax.legend(fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, handlelength=1.2, columnspacing=.8)
ax.set_title("a  What each correction achieves", loc="left", fontsize=7.5)

# (b) unique contribution C1 over C3
axb = fig.add_subplot(gs[1, 0])
yb = np.arange(len(NC))[::-1]
ser = [("primary", "#2c3e50", "o",
        [(S2.loc[m, "unique_model"], S2.loc[m, "unique_model_lower_pct"], S2.loc[m, "unique_model_upper_pct"]) for m in NC]),
       ("split-matched", "#b9770e", "s",
        [tuple(S12.loc[f"unique {m} contribution, C3 minus C1 (equal information)", ["pct_resid_var", "pct_lo", "pct_hi"]]) for m in NC]),
       ("gene-disjoint", "#1e8449", "D",
        [(S10.loc[f"unique {m} contribution, C3 minus C1 (gene-disjoint)", "pct_resid_var"],
          pct(S10.loc[f"unique {m} contribution, C3 minus C1 (gene-disjoint)", "ci_lo"]),
          pct(S10.loc[f"unique {m} contribution, C3 minus C1 (gene-disjoint)", "ci_hi"])) for m in NC])]
for j, (lab, col, mk, d) in enumerate(ser):
    v = np.array([t[0] for t in d]); lo = np.array([t[1] for t in d]); hi = np.array([t[2] for t in d])
    axb.errorbar(v, yb - .22 * (j - 1), xerr=[v - lo, hi - v], fmt=mk, color=col, ms=2.8, lw=.7, capsize=1.2,
                 mfc="white" if j else col, label=lab)
axb.axvline(0, color="k", lw=.7)
axb.set_yticks(yb)
axb.set_yticklabels([NAME[m] for m in NC])
axb.set_xlabel("C1 gain over C3 (pp)")
axb.set_title("b  Do models improve C3?", loc="left", fontsize=7.5)
h, l = axb.get_legend_handles_labels()
fig.legend(h, l, fontsize=5.8, loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=3, title="calibration regime (b, c)", title_fontsize=5.8)

# (c) matched scale correction: model + adaptive alpha minus model-free shrinkage
axc = fig.add_subplot(gs[1, 1])
pr = [(pct(S7.loc[f"{m} + adaptive alpha minus model-free null (adaptive)", "diff"]),
       pct(S7.loc[f"{m} + adaptive alpha minus model-free null (adaptive)", "ci_lo"]),
       pct(S7.loc[f"{m} + adaptive alpha minus model-free null (adaptive)", "ci_hi"])) for m in NC]
ser2 = [("primary", "#2c3e50", "o", pr)]
for rg, col, mk in [("split-matched", "#b9770e", "s"), ("gene-disjoint", "#1e8449", "D")]:
    t = S13[(S13.regime == rg) & S13.quantity.str.contains("minus model-free")].set_index(S13.quantity.str.split().str[0][
        (S13.regime == rg) & S13.quantity.str.contains("minus model-free")])
    ser2.append((rg, col, mk, [(t.loc[m, "pct_resid_var"], t.loc[m, "pct_lo"], t.loc[m, "pct_hi"]) for m in NC]))
for j, (lab, col, mk, d) in enumerate(ser2):
    v = np.array([t_[0] for t_ in d]); lo = np.array([t_[1] for t_ in d]); hi = np.array([t_[2] for t_ in d])
    axc.errorbar(v, yb - .22 * (j - 1), xerr=[v - lo, hi - v], fmt=mk, color=col, ms=2.8, lw=.7, capsize=1.2,
                 mfc="white" if j else col)
axc.axvline(0, color="k", lw=.7)
axc.set_yticks(yb)
axc.set_yticklabels([])
axc.set_xlabel("model + α minus shrinkage (pp)")
axc.set_title("c  Do models beat shrinkage?", loc="left", fontsize=7.5)
for ext in ("png", "pdf"):
    fig.savefig(F + "FigureC3_regimes." + ext, dpi=600, bbox_inches="tight")
print("conference Figure 3 written")
