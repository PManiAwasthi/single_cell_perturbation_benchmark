"""P3-B figures."""
from __future__ import annotations

import sys, warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "p3b" / "outputs"
FIG = ROOT / "experiments" / "p3b" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"figure.dpi": 140, "savefig.dpi": 200, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})

BASE = {"no_change", "additive_model"}
CTRL_C = "#d62728"
COL = {"geneformer": "#1f77b4", "gears": "#2ca02c", "scfoundation": "#9467bd",
       "scgpt": "#8c564b", "scbert": "#e377c2", "uce": "#7f7f7f", "cpa": "#bcbd22",
       "additive_model": "#000000", "no_change": "#555555"}


def tpr_fdp(y, s):
    rng = np.random.default_rng(1)
    s = s + rng.random(len(s)) * 1e-12
    o = np.argsort(-s, kind="stable"); yy = y[o]
    tp = np.cumsum(yy); fp = np.cumsum(~yy)
    return fp / np.maximum(tp + fp, 1), tp / max(yy.sum(), 1)


df = pd.read_parquet(OUT / "analysis_table.parquet")
base = df[df.method == "additive_model"]
eff = np.abs(base["add"].to_numpy() - base["ctrl"].to_numpy())

# ---------------------------------------------------- Fig 1: TPR vs FDP, Synergy
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9))
for target, ax, name in [("is_synergy", axes[0], "strict Synergy"),
                         ("is_buffering", axes[1], "Buffering")]:
    sc = "score_directional" if target == "is_synergy" else "score_directional_buffering"
    for m in sorted(df.method.unique()):
        sub = df[df.method == m]
        f, t = tpr_fdp(sub[target].to_numpy(bool), sub[sc].to_numpy(float))
        ax.plot(f, t, lw=2.0 if m not in BASE else 1.4,
                ls="--" if m in BASE else "-", color=COL.get(m, "#999"),
                label=m, alpha=.9)
    yb = base[target].to_numpy(bool)
    f, t = tpr_fdp(yb, eff if target == "is_synergy" else eff)
    ax.plot(f, t, color=CTRL_C, lw=2.6, ls=":", label="effect_size_only (no model)")
    ax.set_xlabel("false discovery proportion"); ax.set_ylabel("TPR")
    ax.set_title(f"{name}  (prevalence {yb.mean()*100:.2f}%)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axvline(0.5, color="k", lw=.6, alpha=.4)
axes[1].legend(fontsize=6.4, loc="upper left", frameon=False, ncol=1)
fig.suptitle("P3-B  Interaction detection on Ahlmann-Eltze held-out doubles "
             "(5 seeds pooled, 1000 readout genes)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig1_tpr_vs_fdp.png", bbox_inches="tight"); plt.close(fig)

# ------------------------------------- Fig 2: model comparison vs model-free control
agg = pd.read_csv(OUT / "per_model_metrics_tiebroken.csv")
ctrl = pd.read_csv(OUT / "controls_model_free.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
for ax, tgt, name in [(axes[0], "is_synergy", "strict Synergy"),
                      (axes[1], "is_buffering", "Buffering")]:
    a = agg[agg.target == tgt].sort_values("roc_auc")
    cols = [CTRL_C if m in BASE else COL.get(m, "#1f77b4") for m in a.method]
    ax.barh(a.method, a.roc_auc, color=cols, alpha=.85)
    e = ctrl[(ctrl.target == tgt) & (ctrl.control == "effect_size_only")].roc_auc.item()
    r = ctrl[(ctrl.target == tgt) & (ctrl.control == "random")].roc_auc.item()
    ax.axvline(e, color=CTRL_C, ls=":", lw=2.4, label=f"effect_size_only = {e:.3f}")
    ax.axvline(r, color="k", ls="--", lw=1.2, label=f"random = {r:.3f}")
    ax.set_xlabel("ROC-AUC"); ax.set_title(name); ax.set_xlim(0.2, 1.0)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
fig.suptitle("Models vs a model-free effect-size score  (dashed bars = baselines)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig2_model_comparison.png", bbox_inches="tight"); plt.close(fig)

# ----------------------------------------- Fig 3: effect-size stratification
st = pd.read_csv(OUT / "effect_size_stratified.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
piv = st.pivot_table(index="eff_decile", columns="method", values="roc_auc")
for m in piv.columns:
    axes[0].plot(piv.index, piv[m], marker="o", ms=3.4, lw=1.6,
                 ls="--" if m in BASE else "-", color=COL.get(m, "#999"), label=m)
axes[0].axhline(0.5, color="k", lw=.8, ls=":")
axes[0].set_xlabel("additive effect-size decile"); axes[0].set_ylabel("Synergy ROC-AUC")
axes[0].set_title("Synergy detection within effect-size strata")
axes[0].legend(fontsize=6.2, ncol=2, frameon=False)
prev = st.groupby("eff_decile")["prevalence"].mean()
axes[1].bar(prev.index, prev.values * 100, color="#4c72b0", alpha=.85)
axes[1].set_xlabel("additive effect-size decile"); axes[1].set_ylabel("Synergy prevalence (%)")
axes[1].set_title("Synergy prevalence rises ~60x with effect size")
fig.tight_layout(); fig.savefig(FIG / "fig3_effect_size.png", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------- Fig 4: permutation control
perm = pd.read_csv(OUT / "controls_permutation.csv")
pv = perm.pivot_table(index=["method", "target"], columns="condition", values="roc_auc").reset_index()
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
for ax, tgt, name in [(axes[0], "is_synergy", "strict Synergy"),
                      (axes[1], "is_buffering", "Buffering")]:
    p = pv[pv.target == tgt].sort_values("real")
    y = np.arange(len(p))
    ax.barh(y - .2, p["real"], height=.4, label="real", color="#1f77b4")
    ax.barh(y + .2, p["permuted"], height=.4, label="predictions permuted within gene",
            color="#aec7e8")
    ax.set_yticks(y); ax.set_yticklabels(p["method"], fontsize=7.5)
    ax.axvline(0.5, color="k", ls=":", lw=.8)
    ax.set_xlabel("ROC-AUC"); ax.set_title(name); ax.legend(fontsize=7, frameon=False)
fig.suptitle("Negative control: how much survives destroying perturbation-specific information",
             fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig4_permutation_control.png", bbox_inches="tight"); plt.close(fig)

print("figures written:")
for f in sorted(FIG.glob("*.png")):
    print("  ", f.name, f.stat().st_size // 1024, "KB")
