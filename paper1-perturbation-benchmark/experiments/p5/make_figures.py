"""P5 figures + mechanism quantification."""
from __future__ import annotations

import json, warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "p5" / "outputs"
FIG = ROOT / "experiments" / "p5" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 140, "savefig.dpi": 200, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})

COL = {"geneformer": "#1f77b4", "gears": "#2ca02c", "scfoundation": "#9467bd",
       "scgpt": "#8c564b", "scbert": "#e377c2", "uce": "#7f7f7f", "cpa": "#bcbd22",
       "additive_model": "#000000", "no_change": "#555555"}
DEGEN = {"additive_model", "no_change"}   # pred_sd == 0, reliability undefined
FR = [0.10, 0.20, 0.30, 0.50, 1.00]

res = pd.read_csv(OUT / "per_model_reliability_metrics.csv")
prim = res[res.ranker == "reliability"]
syn = pd.read_csv(OUT / "synergy_by_reliability.csv")
ctl = pd.read_csv(OUT / "effect_size_control.csv")
perm = pd.read_csv(OUT / "permutation_reliability_control.csv")
d = pd.read_parquet(OUT / "p5_analysis_table.parquet")

# ---------------------------------------------------------- mechanism numbers
mech = []
for m, s in d.groupby("method"):
    if m in DEGEN:
        continue
    sd = s["pred_sd"].to_numpy()
    mech.append({
        "method": m,
        "corr_sd_effectsize": float(np.corrcoef(sd, s["effect_size"])[0, 1]),
        "corr_sd_abs_pred_dev": float(np.corrcoef(sd, np.abs(s["pred_minus_add"]))[0, 1]),
        "corr_sd_abs_obs_dev": float(np.corrcoef(sd, np.abs(s["obs_minus_add"]))[0, 1]),
        "mean_abs_pred_dev_top20": float(np.abs(s[s.rel_pct >= .8]["pred_minus_add"]).mean()),
        "mean_abs_pred_dev_all": float(np.abs(s["pred_minus_add"]).mean()),
        "syn_prev_top20": float(s[s.rel_pct >= .8]["is_synergy"].mean()),
        "syn_prev_all": float(s["is_synergy"].mean()),
    })
mech = pd.DataFrame(mech)
mech["syn_depletion_x"] = mech.syn_prev_all / mech.syn_prev_top20
mech["pred_dev_shrinkage_x"] = mech.mean_abs_pred_dev_all / mech.mean_abs_pred_dev_top20
mech.to_csv(OUT / "mechanism.csv", index=False)
print("MECHANISM:\n", mech.round(4).to_string(index=False))

# --------------------------------------- Fig 1: reliability vs prediction error
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
for m in sorted(prim.method.unique()):
    a = prim[prim.method == m].sort_values("fraction")
    ls = ":" if m in DEGEN else "-"
    axes[0].plot(a.fraction * 100, a.mse, marker="o", ms=4, lw=1.8, ls=ls,
                 color=COL.get(m, "#999"), label=m)
axes[0].set_xlabel("% most-reliable predictions retained"); axes[0].set_ylabel("MSE")
axes[0].set_title("Reliability filtering improves accuracy"); axes[0].set_yscale("log")
axes[0].legend(fontsize=6.3, frameon=False, ncol=2)
axes[0].invert_xaxis()
b = mech.sort_values("pred_dev_shrinkage_x")
axes[1].barh(b.method, b.pred_dev_shrinkage_x, color=[COL.get(m, "#999") for m in b.method], alpha=.85)
axes[1].axvline(1, color="k", lw=.8, ls=":")
axes[1].set_xlabel("|predicted deviation| shrinkage  (all / top-20%)")
axes[1].set_title("Reliable predictions predict LESS deviation")
fig.tight_layout(); fig.savefig(FIG / "fig1_reliability_vs_prediction_error.png", bbox_inches="tight"); plt.close(fig)

# ----------------------------------------------- Fig 2: synergy by reliability
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
for m in sorted(prim.method.unique()):
    a = prim[prim.method == m].sort_values("fraction")
    ls = ":" if m in DEGEN else "-"
    axes[0].plot(a.fraction * 100, a.syn_roc_auc, marker="o", ms=4, lw=1.8, ls=ls,
                 color=COL.get(m, "#999"), label=m)
    axes[1].plot(a.fraction * 100, a.syn_prevalence * 100, marker="o", ms=4, lw=1.8, ls=ls,
                 color=COL.get(m, "#999"))
    axes[2].plot(a.fraction * 100, a.syn_enrichment_at_N, marker="o", ms=4, lw=1.8, ls=ls,
                 color=COL.get(m, "#999"))
for ax, ttl, yl in [(axes[0], "Synergy ROC-AUC", "ROC-AUC"),
                    (axes[1], "Synergy prevalence", "prevalence (%)"),
                    (axes[2], "Synergy enrichment@N", "enrichment")]:
    ax.set_xlabel("% most-reliable retained"); ax.set_ylabel(yl); ax.set_title(ttl)
    ax.invert_xaxis()
axes[0].axhline(0.5, color="k", ls=":", lw=.8)
axes[0].legend(fontsize=6.3, frameon=False, ncol=2)
fig.suptitle("Reliability filtering DEPLETES synergy and does not improve its detection", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig2_synergy_by_reliability.png", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------- Fig 3: geneformer focus
g = prim[prim.method == "geneformer"].sort_values("fraction")
gp = perm[perm.method == "geneformer"].sort_values("fraction")
bt = pd.read_csv(OUT / "bootstrap_ci.csv")
fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.8))
axes[0].plot(g.fraction * 100, g.mse, marker="o", color="#1f77b4", lw=2)
axes[0].set_xlabel("% most-reliable retained"); axes[0].set_ylabel("MSE")
axes[0].set_title("geneformer: accuracy improves"); axes[0].invert_xaxis()
axes[1].plot(g.fraction * 100, g.syn_roc_auc, marker="o", color="#d62728", lw=2)
axes[1].axhline(0.5, color="k", ls=":", lw=.9)
axes[1].set_xlabel("% most-reliable retained"); axes[1].set_ylabel("Synergy ROC-AUC")
axes[1].set_title("geneformer: synergy detection degrades"); axes[1].invert_xaxis()
axes[2].plot(gp.fraction * 100, gp.delta_roc, marker="o", color="#2ca02c", lw=2)
axes[2].axhline(0, color="k", ls=":", lw=.9)
axes[2].set_xlabel("% most-reliable retained")
axes[2].set_ylabel("ΔROC (real − permuted)")
axes[2].set_title("geneformer: perturbation-specific signal lost"); axes[2].invert_xaxis()
fig.suptitle("geneformer — the one model with residual signal in P3-B", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig3_geneformer_reliability.png", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------- Fig 4: effect-size control
c20 = ctl[ctl.fraction == 0.20]
piv = c20.pivot_table(index="method", columns="scheme", values="roc_auc")
order = ["random_only", "reliability_only", "reliability_within_effect_decile", "effect_size_only"]
piv = piv[[c for c in order if c in piv.columns]]
fig, ax = plt.subplots(figsize=(8.6, 4.0))
x = np.arange(len(piv)); w = 0.2
cols = ["#999999", "#1f77b4", "#2ca02c", "#d62728"]
for i, c in enumerate(piv.columns):
    ax.bar(x + (i - 1.5) * w, piv[c], w, label=c, color=cols[i % 4], alpha=.88)
ax.axhline(0.5, color="k", ls=":", lw=.9)
ax.set_xticks(x); ax.set_xticklabels(piv.index, rotation=30, ha="right", fontsize=8)
ax.set_ylabel("Synergy ROC-AUC (top 20%)")
ax.set_title("Does reliability add information beyond effect size?  (No)")
ax.legend(fontsize=7.5, frameon=False)
fig.tight_layout(); fig.savefig(FIG / "fig4_effect_size_control.png", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------- Fig 5: permutation control
fig, ax = plt.subplots(figsize=(8.2, 4.0))
for m in sorted(perm.method.unique()):
    a = perm[perm.method == m].sort_values("fraction")
    ls = ":" if m in DEGEN else "-"
    ax.plot(a.fraction * 100, a.delta_roc, marker="o", ms=4, lw=1.8, ls=ls,
            color=COL.get(m, "#999"), label=m)
ax.axhline(0, color="k", ls=":", lw=1)
ax.set_xlabel("% most-reliable retained"); ax.set_ylabel("ΔROC (real − within-gene permuted)")
ax.set_title("Perturbation-specific Synergy signal by reliability stratum")
ax.legend(fontsize=6.5, frameon=False, ncol=2); ax.invert_xaxis()
fig.tight_layout(); fig.savefig(FIG / "fig5_permutation_control.png", bbox_inches="tight"); plt.close(fig)

print("\nfigures:")
for f in sorted(FIG.glob("*.png")):
    print("  ", f.name, f.stat().st_size // 1024, "KB")
