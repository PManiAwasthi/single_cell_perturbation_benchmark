"""P5 — Can prediction reliability identify where model-specific information is trustworthy?

Reliability estimator: DISAGREEMENT ACROSS SEEDS.
For each (method, perturbation, gene) we take the SD of the model's predicted
value across the seeds in which that perturbation was HELD OUT.

LEAKAGE RULE (strict): the estimator uses ONLY model predictions. It never sees
the observed response, the prediction error, or the interaction label. Those are
used exclusively after the reliability strata are fixed.

Same coordinate system as P3-B: same held-out doubles, genes, models, seeds,
labels, thresholds. Nothing redefined.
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

P3B = ROOT / "experiments" / "p3b" / "outputs"
OUT = ROOT / "experiments" / "p5" / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

FRACTIONS = [0.10, 0.20, 0.30, 0.50, 1.00]
FDPS = [0.25, 0.50, 0.75, 0.90]
BASELINES = {"no_change", "additive_model"}
JIT = np.random.default_rng(12345)


def log(*a):
    print(*a, flush=True)


def rank_metrics(y, s, jitter=True) -> dict:
    """Ranking + detection metrics with random tie-breaking (P3-B discipline)."""
    y = np.asarray(y, bool); s = np.asarray(s, float)
    if jitter:
        s = s + np.random.default_rng(7).random(len(s)) * 1e-12
    n_pos = int(y.sum()); prev = float(y.mean()) if len(y) else np.nan
    if n_pos < 5 or n_pos == len(y):
        return {"n": len(y), "n_pos": n_pos, "prevalence": prev,
                "roc_auc": np.nan, "pr_auc": np.nan, "precision_at_N": np.nan,
                "enrichment_at_N": np.nan, **{f"tpr@fdp{f}": np.nan for f in FDPS},
                "estimable": False}
    o = np.argsort(-s, kind="stable"); yy = y[o]
    tp = np.cumsum(yy); fp = np.cumsum(~yy)
    fdp = fp / np.maximum(tp + fp, 1)
    out = {f"tpr@fdp{f}": (float(tp[fdp <= f].max() / n_pos) if (fdp <= f).any() else 0.0)
           for f in FDPS}
    p_at_N = float(yy[:n_pos].mean())
    out.update(n=len(y), n_pos=n_pos, prevalence=prev,
               roc_auc=float(roc_auc_score(y, s)),
               pr_auc=float(average_precision_score(y, s)),
               precision_at_N=p_at_N, enrichment_at_N=p_at_N / prev if prev else np.nan,
               min_fdp=float(fdp.min()), estimable=True)
    return out


def accuracy_metrics(sub: pd.DataFrame) -> dict:
    """General prediction quality (uses observations -- AFTER strata are fixed)."""
    e = sub["prediction"].to_numpy(float) - sub["AB"].to_numpy(float)
    pd_, od = sub["pred_minus_add"].to_numpy(float), sub["obs_minus_add"].to_numpy(float)
    ok = np.isfinite(pd_) & np.isfinite(od)
    corr = np.nan
    if ok.sum() > 10 and np.std(pd_[ok]) > 0 and np.std(od[ok]) > 0:
        corr = float(np.corrcoef(pd_[ok], od[ok])[0, 1])
    return {"mse": float(np.mean(e ** 2)), "mae": float(np.mean(np.abs(e))),
            "rmse": float(np.sqrt(np.mean(e ** 2))),
            "pearson_dev": corr}


# ============================================================== 1. reliability
def build_reliability(df: pd.DataFrame) -> pd.DataFrame:
    """SD of the model's PREDICTION across held-out seeds. Prediction-only."""
    g = df.groupby(["method", "pert_group", "gene_name"])["prediction"]
    stat = g.agg(pred_sd="std", pred_mad=lambda v: float(np.median(np.abs(v - np.median(v)))),
                 n_seeds="size", pred_mean="mean").reset_index()
    stat = stat[stat.n_seeds >= 2].copy()
    # reliability: HIGH = trustworthy. Use negative disagreement.
    stat["reliability"] = -stat["pred_sd"]
    stat["reliability_mad"] = -stat["pred_mad"]
    return stat


def add_strata(df: pd.DataFrame, score_col: str, out_col: str) -> pd.DataFrame:
    """Per-method percentile rank of a ranking score (1.0 = best/most reliable)."""
    df = df.copy()
    df[out_col] = df.groupby("method")[score_col].rank(pct=True, method="first")
    return df


def main():
    log("=" * 78); log("P5 — reliability-aware perturbation prediction"); log("=" * 78)
    df = pd.read_parquet(P3B / "analysis_table.parquet")
    log(f"loaded P3-B analysis table: {df.shape}")

    rel = build_reliability(df)
    log(f"reliability rows (>=2 held-out seeds): {len(rel)}")
    rel.to_parquet(OUT / "reliability_scores.parquet", index=False)

    d = df.merge(rel[["method", "pert_group", "gene_name", "pred_sd", "pred_mad",
                      "reliability", "reliability_mad", "n_seeds"]],
                 on=["method", "pert_group", "gene_name"], how="inner")
    log(f"analysis rows retained: {len(d)} ({len(d)/len(df)*100:.1f}%)")

    # ---- LEAKAGE ASSERTION -------------------------------------------------
    # reliability must be uncorrelated-by-construction with the label; verify it
    # was not built from anything observation-derived.
    assert "AB" not in rel.columns and "error" not in rel.columns and "label" not in rel.columns
    log("leakage check: reliability built from `prediction` only — PASS")

    # control rankings
    d["effect_size"] = np.abs(d["add"] - d["ctrl"])
    d["rand_score"] = np.random.default_rng(0).random(len(d))
    d = add_strata(d, "reliability", "rel_pct")
    d = add_strata(d, "effect_size", "eff_pct")
    d = add_strata(d, "rand_score", "rand_pct")

    cov = (d.groupby("method").agg(n_rows=("prediction", "size"),
                                   n_perturbations=("pert_group", "nunique"),
                                   n_genes=("gene_name", "nunique"),
                                   n_synergy=("is_synergy", "sum"),
                                   mean_pred_sd=("pred_sd", "mean"),
                                   median_n_seeds=("n_seeds", "median")).reset_index())
    cov.to_csv(OUT / "reliability_coverage.csv", index=False)
    log("\n--- coverage ---"); log(cov.to_string(index=False))

    # ================================================== 2. primary: strata sweep
    log("\n" + "=" * 78)
    log("PRIMARY — prediction quality and Synergy detection by reliability stratum")
    log("=" * 78)
    rows = []
    for ranker, pct_col in [("reliability", "rel_pct"), ("effect_size", "eff_pct"),
                            ("random", "rand_pct")]:
        for m, sub_m in d.groupby("method"):
            for f in FRACTIONS:
                sub = sub_m[sub_m[pct_col] >= (1 - f)] if ranker != "reliability" \
                      else sub_m[sub_m[pct_col] >= (1 - f)]
                if len(sub) < 100:
                    continue
                rec = {"ranker": ranker, "method": m, "fraction": f, **accuracy_metrics(sub)}
                rec.update({f"syn_{k}": v for k, v in
                            rank_metrics(sub["is_synergy"], sub["score_directional"]).items()})
                rows.append(rec)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "per_model_reliability_metrics.csv", index=False)

    # NOTE: reliability = -pred_sd, so HIGH rel_pct = LOW disagreement = most reliable
    prim = res[res.ranker == "reliability"]
    log("\nMSE by reliability fraction (top X% most reliable):")
    log(prim.pivot_table(index="method", columns="fraction", values="mse").round(5).to_string())
    log("\nSynergy ROC-AUC by reliability fraction:")
    log(prim.pivot_table(index="method", columns="fraction", values="syn_roc_auc").round(4).to_string())
    log("\nSynergy enrichment@N by reliability fraction:")
    log(prim.pivot_table(index="method", columns="fraction", values="syn_enrichment_at_N").round(2).to_string())
    log("\nSynergy prevalence by reliability fraction:")
    log(prim.pivot_table(index="method", columns="fraction", values="syn_prevalence").round(5).to_string())

    # ================================================== 3. per-seed
    seed_rows = []
    for (m, s), sub_m in d.groupby(["method", "seed"]):
        for f in FRACTIONS:
            sub = sub_m[sub_m["rel_pct"] >= (1 - f)]
            if len(sub) < 100:
                continue
            rec = {"method": m, "seed": s, "fraction": f, **accuracy_metrics(sub)}
            rec.update({f"syn_{k}": v for k, v in
                        rank_metrics(sub["is_synergy"], sub["score_directional"]).items()})
            seed_rows.append(rec)
    pd.DataFrame(seed_rows).to_csv(OUT / "per_seed_reliability_metrics.csv", index=False)

    # ================================================== 4. synergy-focused table
    syn = prim[["method", "fraction", "syn_n", "syn_n_pos", "syn_prevalence",
                "syn_roc_auc", "syn_pr_auc", "syn_precision_at_N", "syn_enrichment_at_N",
                "syn_min_fdp"] + [f"syn_tpr@fdp{f}" for f in FDPS]]
    syn.to_csv(OUT / "synergy_by_reliability.csv", index=False)

    # ================================================== 5. effect-size control
    log("\n" + "=" * 78)
    log("CONTROL — does reliability add information beyond effect size?")
    log("=" * 78)
    ctrl_rows = []
    for m, sub_m in d.groupby("method"):
        # within each effect-size decile, apply reliability filtering
        sub_m = sub_m.copy()
        sub_m["eff_dec"] = pd.qcut(sub_m["effect_size"].rank(method="first"), 10, labels=False)
        for f in [0.20, 0.50, 1.00]:
            keep = []
            for dcl, g in sub_m.groupby("eff_dec"):
                thr = g["reliability"].quantile(1 - f)
                keep.append(g[g["reliability"] >= thr])
            sub = pd.concat(keep)
            r = rank_metrics(sub["is_synergy"], sub["score_directional"])
            ctrl_rows.append({"method": m, "fraction": f, "scheme":
                              "reliability_within_effect_decile", **r, **accuracy_metrics(sub)})
        # comparison arms
        for scheme, col in [("reliability_only", "rel_pct"), ("effect_size_only", "eff_pct"),
                            ("random_only", "rand_pct")]:
            for f in [0.20, 0.50, 1.00]:
                sub = sub_m[sub_m[col] >= (1 - f)]
                r = rank_metrics(sub["is_synergy"], sub["score_directional"])
                ctrl_rows.append({"method": m, "fraction": f, "scheme": scheme,
                                  **r, **accuracy_metrics(sub)})
    ctl = pd.DataFrame(ctrl_rows)
    ctl.to_csv(OUT / "effect_size_control.csv", index=False)
    piv = ctl[ctl.fraction == 0.20].pivot_table(index="method", columns="scheme",
                                                values="roc_auc").round(4)
    log("\nSynergy ROC-AUC at top-20% under each selection scheme:")
    log(piv.to_string())

    # ================================================== 6. permutation control
    log("\n" + "=" * 78)
    log("CONTROL — within-gene prediction permutation, per reliability stratum")
    log("=" * 78)
    perm_rows = []
    for m, sub_m in d.groupby("method"):
        for f in FRACTIONS:
            sub = sub_m[sub_m["rel_pct"] >= (1 - f)]
            if len(sub) < 500:
                continue
            real = rank_metrics(sub["is_synergy"], sub["score_directional"])
            sh = shuffle_predictions_within_gene(
                sub[["gene_name", "pred_minus_add", "syn_dir", "is_synergy"]]
                .rename(columns={"gene_name": "gene"}),
                seed=0, pred_cols=("pred_minus_add",))
            sc = sh["pred_minus_add"].to_numpy() * sh["syn_dir"].to_numpy()
            perm = rank_metrics(sh["is_synergy"], sc)
            perm_rows.append({"method": m, "fraction": f,
                              "roc_real": real["roc_auc"], "roc_perm": perm["roc_auc"],
                              "delta_roc": real["roc_auc"] - perm["roc_auc"],
                              "enr_real": real["enrichment_at_N"],
                              "enr_perm": perm["enrichment_at_N"],
                              "n": real["n"], "n_pos": real["n_pos"]})
    pc = pd.DataFrame(perm_rows)
    pc.to_csv(OUT / "permutation_reliability_control.csv", index=False)
    log("\ndelta ROC (real - permuted) by reliability fraction:")
    log(pc.pivot_table(index="method", columns="fraction", values="delta_roc").round(4).to_string())

    # ================================================== 7. bootstrap (perturbation)
    log("\n" + "=" * 78)
    log("BOOTSTRAP — perturbation-level CIs, top-20% reliable")
    log("=" * 78)
    boot_rows = []
    rng = np.random.default_rng(0)
    for m in d.method.unique():
        sub = d[(d.method == m) & (d.rel_pct >= 0.80)]
        if sub.is_synergy.sum() < 5:
            continue
        groups = {k: np.asarray(v) for k, v in sub.groupby(["seed", "pert_group"]).indices.items()}
        keys = list(groups.keys())
        Y = sub["is_synergy"].to_numpy(bool); S = sub["score_directional"].to_numpy(float)
        pt = rank_metrics(Y, S)
        vals_roc, vals_enr = [], []
        for _ in range(300):
            pick = rng.choice(len(keys), size=len(keys), replace=True)
            idx = np.concatenate([groups[keys[i]] for i in pick])
            yb, sb = Y[idx], S[idx]
            if yb.sum() < 5:
                continue
            r = rank_metrics(yb, sb)
            vals_roc.append(r["roc_auc"]); vals_enr.append(r["enrichment_at_N"])
        vr, ve = np.array(vals_roc), np.array(vals_enr)
        boot_rows.append({
            "method": m, "fraction": 0.20, "n_units": len(keys),
            "roc_auc": pt["roc_auc"],
            "roc_ci_low": float(np.quantile(vr, .025)) if vr.size >= 20 else np.nan,
            "roc_ci_high": float(np.quantile(vr, .975)) if vr.size >= 20 else np.nan,
            "enrichment_at_N": pt["enrichment_at_N"],
            "enr_ci_low": float(np.quantile(ve, .025)) if ve.size >= 20 else np.nan,
            "enr_ci_high": float(np.quantile(ve, .975)) if ve.size >= 20 else np.nan,
            "n_boot": int(vr.size)})
    bt = pd.DataFrame(boot_rows).sort_values("roc_auc", ascending=False)
    bt.to_csv(OUT / "bootstrap_ci.csv", index=False)
    log(bt.round(4).to_string(index=False))

    json.dump({"reliability_estimator": "SD of model prediction across held-out seeds",
               "leakage": "prediction-only; no observation/error/label used",
               "fractions": FRACTIONS, "fdps": FDPS,
               "n_rows_used": int(len(d)),
               "coverage_pct": float(len(d) / len(df) * 100),
               "n_perturbations_with_ge2_seeds": int(d.pert_group.nunique()),
               "bootstrap_unit": "perturbation within seed"},
              open(OUT / "run_config.json", "w"), indent=2)
    d.to_parquet(OUT / "p5_analysis_table.parquet", index=False)
    log(f"\nwrote outputs to {OUT}")


if __name__ == "__main__":
    main()
