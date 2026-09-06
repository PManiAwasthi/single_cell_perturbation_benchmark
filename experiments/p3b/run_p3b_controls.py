"""P3-B controls — is apparent interaction detection explained by a trivial confound?

Two observations from the primary run demand explicit testing:

  1. `additive_model` has a CONSTANT score (prediction == ref exactly), so its
     ROC is exactly 0.500. Its apparent 2.7x enrichment is a tie-breaking
     artifact of stable argsort, not signal. Fixed here with random tie-breaking.

  2. `no_change` -- a model that predicts no perturbation effect at all -- is the
     BEST Buffering detector (ROC 0.967). Its score is a monotone function of
     |add - ctrl|, i.e. the magnitude of the additive effect. This suggests
     apparent interaction detection may just be effect-size detection.

Control added: `effect_size_only`, a model-free score equal to the oriented
additive effect magnitude. If it matches or beats the models, the apparent
detection is a confound, not perturbation-specific information.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation" / "src"))
from perturb_eval.controls.controls import shuffle_predictions_within_gene  # noqa: E402

OUT = ROOT / "experiments" / "p3b" / "outputs"
RNG = np.random.default_rng(0)


def log(*a):
    print(*a, flush=True)


def metrics(y: np.ndarray, s: np.ndarray, jitter: bool = True) -> dict:
    """Ranking metrics with RANDOM tie-breaking (critical for constant scores)."""
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    if jitter:
        rng = np.random.default_rng(12345)
        # tie-break randomly at a scale far below any real difference
        rank_noise = rng.random(len(s)) * 1e-12
        s = s + rank_noise
    n_pos = int(y.sum())
    prev = y.mean()
    if n_pos == 0 or n_pos == len(y):
        return {}
    o = np.argsort(-s, kind="stable")
    yy = y[o]
    tp = np.cumsum(yy); fp = np.cumsum(~yy)
    fdp = fp / np.maximum(tp + fp, 1)
    out = {}
    for f in (0.25, 0.5, 0.75, 0.9):
        ok = fdp <= f
        out[f"tpr@fdp{f}"] = float(tp[ok].max() / n_pos) if ok.any() else 0.0
    prec_at_N = float(yy[:n_pos].mean())
    out.update(
        pr_auc=float(average_precision_score(y, s)),
        roc_auc=float(roc_auc_score(y, s)),
        precision_at_N=prec_at_N,
        enrichment_at_N=prec_at_N / prev,
        prevalence=float(prev),
        n_pos=n_pos,
        min_achievable_fdp=float(fdp.min()),
    )
    return out


def main():
    df = pd.read_parquet(OUT / "analysis_table.parquet")
    log(f"analysis table: {df.shape}")

    base = df[df.method == "additive_model"].copy()

    # ---------------------------------------------------------------- controls
    # C1: model-free effect-size score. |add - ctrl|, oriented for the target class.
    base["score_effect_size"] = np.abs(base["add"] - base["ctrl"])
    # C2: pure random score
    base["score_random"] = RNG.random(len(base))

    ctrl_rows = []
    for target, orient in [("is_synergy", 1.0), ("is_buffering", -1.0)]:
        y = base[target].to_numpy(bool)
        ctrl_rows.append({"control": "effect_size_only", "target": target,
                          **metrics(y, base["score_effect_size"].to_numpy())})
        ctrl_rows.append({"control": "random", "target": target,
                          **metrics(y, base["score_random"].to_numpy())})
    ctrl = pd.DataFrame(ctrl_rows)
    ctrl.to_csv(OUT / "controls_model_free.csv", index=False)
    log("\n" + "=" * 78)
    log("CONTROL 1 — model-free scores")
    log("=" * 78)
    log(ctrl[["control", "target", "roc_auc", "pr_auc", "precision_at_N",
              "enrichment_at_N", "prevalence"]].to_string(index=False))

    # ------------------------------------------- re-score all models with jitter
    rows = []
    for (m, s), sub in df.groupby(["method", "seed"]):
        for target, score in [("is_synergy", "score_directional"),
                              ("is_buffering", "score_directional_buffering")]:
            r = metrics(sub[target].to_numpy(bool), sub[score].to_numpy(float))
            if r:
                rows.append({"method": m, "seed": s, "target": target, **r})
    fixed = pd.DataFrame(rows)
    fixed.to_csv(OUT / "per_seed_metrics_tiebroken.csv", index=False)

    agg = (fixed.groupby(["method", "target"])
                .agg(roc_auc=("roc_auc", "mean"), pr_auc=("pr_auc", "mean"),
                     enrichment_at_N=("enrichment_at_N", "mean"),
                     precision_at_N=("precision_at_N", "mean"),
                     prevalence=("prevalence", "mean"),
                     min_fdp=("min_achievable_fdp", "mean"),
                     tpr50=("tpr@fdp0.5", "mean"))
                .reset_index())
    agg.to_csv(OUT / "per_model_metrics_tiebroken.csv", index=False)

    for tgt in ["is_synergy", "is_buffering"]:
        log("\n" + "=" * 78)
        log(f"RE-SCORED WITH RANDOM TIE-BREAKING — {tgt}")
        log("=" * 78)
        a = agg[agg.target == tgt].sort_values("roc_auc", ascending=False)
        log(a[["method", "roc_auc", "pr_auc", "enrichment_at_N",
               "precision_at_N", "min_fdp", "tpr50"]].to_string(index=False))
        c = ctrl[ctrl.target == tgt]
        log(f"   [control] effect_size_only : roc={c[c.control=='effect_size_only'].roc_auc.item():.4f}  "
            f"enr={c[c.control=='effect_size_only'].enrichment_at_N.item():.2f}")
        log(f"   [control] random           : roc={c[c.control=='random'].roc_auc.item():.4f}  "
            f"enr={c[c.control=='random'].enrichment_at_N.item():.2f}")

    # ------------------------------------------ C3: prediction permutation
    log("\n" + "=" * 78)
    log("CONTROL 2 — prediction permutation within gene (validated harness control)")
    log("=" * 78)
    perm_rows = []
    for m in df.method.unique():
        sub = df[df.method == m][["gene_name", "pred_minus_add", "syn_dir",
                                  "is_synergy", "is_buffering"]].copy()
        sh = shuffle_predictions_within_gene(sub.rename(columns={"gene_name": "gene"}),
                                            seed=0, pred_cols=("pred_minus_add",))
        for target, orient in [("is_synergy", 1.0), ("is_buffering", -1.0)]:
            sc = sh["pred_minus_add"].to_numpy() * sh["syn_dir"].to_numpy() * orient
            r = metrics(sh[target].to_numpy(bool), sc)
            perm_rows.append({"method": m, "target": target, "condition": "permuted", **r})
        for target, orient in [("is_synergy", 1.0), ("is_buffering", -1.0)]:
            sc = sub["pred_minus_add"].to_numpy() * sub["syn_dir"].to_numpy() * orient
            r = metrics(sub[target].to_numpy(bool), sc)
            perm_rows.append({"method": m, "target": target, "condition": "real", **r})
    perm = pd.DataFrame(perm_rows)
    perm.to_csv(OUT / "controls_permutation.csv", index=False)
    pv = perm.pivot_table(index=["method", "target"], columns="condition",
                          values="roc_auc").reset_index()
    pv["delta"] = pv["real"] - pv["permuted"]
    log(pv.sort_values(["target", "delta"], ascending=[True, False]).to_string(index=False))

    # ---------------------------- C4: does advantage survive effect-size control?
    log("\n" + "=" * 78)
    log("CONTROL 3 — enrichment stratified by additive-effect-size decile")
    log("=" * 78)
    df2 = df.copy()
    eff = np.abs(df2["add"] - df2["ctrl"])
    df2["eff_decile"] = pd.qcut(eff.rank(method="first"), 10, labels=False)
    strat_rows = []
    for (m, d), sub in df2.groupby(["method", "eff_decile"]):
        r = metrics(sub["is_synergy"].to_numpy(bool),
                    sub["score_directional"].to_numpy(float))
        if r:
            strat_rows.append({"method": m, "eff_decile": int(d), "target": "is_synergy", **r})
    strat = pd.DataFrame(strat_rows)
    strat.to_csv(OUT / "effect_size_stratified.csv", index=False)
    piv = strat.pivot_table(index="method", columns="eff_decile", values="roc_auc")
    log("ROC-AUC for strict Synergy within each additive-effect-size decile:")
    log(piv.round(3).to_string())
    log("\nSynergy prevalence per decile:")
    log(strat.pivot_table(index="eff_decile", columns=None,
                          values="prevalence", aggfunc="mean").round(5).to_string())

    json.dump({"note": "controls for P3-B", "n_rows": int(len(df))},
              open(OUT / "controls_config.json", "w"), indent=2)
    log(f"\nwrote controls to {OUT}")


if __name__ == "__main__":
    main()
