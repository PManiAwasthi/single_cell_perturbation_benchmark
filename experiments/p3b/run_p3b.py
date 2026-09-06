"""P3-B — Do perturbation models detect the strict Synergy subclass?

Uses the archived Ahlmann-Eltze coordinate system throughout:
  * held-out doubles only (train label in {test, val}) -> 62 per seed
  * top-1000 expressed readout genes (expr_rank <= 1000 from ground_truth ctrl)
  * ref = additive_model prediction (verified == A + B - ctrl)
  * obs_minus_add = ground_truth - ref ; pred_minus_add = prediction - ref
  * interaction labels from the validated Python classifier, R-matched

Primary question: can a model rank true strict-Synergy observations above
non-Synergy ones, better than the simple baselines?
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation" / "src"))

from perturb_eval.metrics.interaction import Thresholds, classify_interactions  # noqa: E402
from perturb_eval.metrics.synergy import tpr_fdp_curve, tpr_at_matched_fdp      # noqa: E402

D = ROOT / "data" / "ahlmann_eltze"
OUT = ROOT / "experiments" / "p3b" / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

MANIFEST = json.load(open(D / "conversion_manifest.json"))
TH = Thresholds(upper=MANIFEST["upper_thres"], lower=MANIFEST["lower_thres"],
                source="R locfdr 1.1-8 nulltype=1 seed=1 (reproduced from raw RDS)")

# archive's evaluated method set (Rmd method_labels); uce33 is not among them
METHODS = ["no_change", "additive_model", "scgpt", "scfoundation",
           "uce", "scbert", "geneformer", "gears", "cpa"]
BASELINES = ["no_change", "additive_model"]
FDPS = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------- load + label
def load() -> pd.DataFrame:
    gt = pd.read_csv(D / "ground_truth_wide.tsv.gz", sep="\t")
    md = pd.read_csv(D / "model_predictions_heldout.tsv.gz", sep="\t")
    md = md[md.method.isin(METHODS)]

    log(f"ground truth : {gt.shape}")
    log(f"models       : {md.shape}  methods={sorted(md.method.unique())}")

    # archived interaction labels, all seeds, seed-1 thresholds (as the archive does)
    lab = classify_interactions(gt, TH)
    log("\nlabel counts (all 124 doubles x 1000 genes x 5 seeds):")
    log(lab.label.value_counts().to_string())

    # restrict to held-out doubles = the perturbations models were evaluated on
    ho = md[["seed", "perturbation"]].drop_duplicates().rename(columns={"perturbation": "pert_group"})
    lab_ho = lab.merge(ho, on=["seed", "pert_group"], how="inner")
    log(f"\nheld-out labelled observations: {len(lab_ho)}  "
        f"({lab_ho.pert_group.nunique()} unique doubles across seeds)")
    log(lab_ho.label.value_counts().to_string())

    ref = (md[md.method == "additive_model"]
           .rename(columns={"perturbation": "pert_group", "prediction": "ref"})
           [["seed", "pert_group", "gene_name", "ref"]])

    df = (md.rename(columns={"perturbation": "pert_group"})
            .merge(ref, on=["seed", "pert_group", "gene_name"], how="left")
            .merge(lab_ho[["seed", "pert_group", "gene_name", "AB", "A", "B", "ctrl",
                           "add", "error", "pert_same_dir", "label"]],
                   on=["seed", "pert_group", "gene_name"], how="inner"))

    df["obs_minus_add"] = df["AB"] - df["ref"]
    df["pred_minus_add"] = df["prediction"] - df["ref"]
    # Synergy is directional: positive deviation when ctrl < add, negative when ctrl > add.
    df["syn_dir"] = np.where(df["ctrl"] < df["add"], 1.0, -1.0)
    df["score_directional"] = df["pred_minus_add"] * df["syn_dir"]
    df["score_absolute"] = df["pred_minus_add"].abs()
    df["is_synergy"] = (df["label"].astype(str) == "Synergy")
    df["is_buffering"] = (df["label"].astype(str) == "Buffering")
    # Buffering deviates OPPOSITE to Synergy (toward ctrl), so its directional
    # score is the negation. Using the synergy orientation would anti-rank it.
    df["score_directional_buffering"] = -df["score_directional"]
    log(f"\nanalysis table: {df.shape}")
    return df


# ------------------------------------------------------------------- evaluation
def eval_one(sub: pd.DataFrame, target: str, score_col: str) -> dict:
    y = sub[target].to_numpy(bool)
    s = sub[score_col].to_numpy(float)
    if y.sum() == 0 or (~y).sum() == 0:
        return {f"tpr@fdp{f}": np.nan for f in FDPS} | {"pr_auc": np.nan, "roc_auc": np.nan,
                                                        "n_pos": int(y.sum()), "n": len(y)}
    curve = tpr_fdp_curve(y, s)
    from sklearn.metrics import average_precision_score, roc_auc_score
    out = {f"tpr@fdp{f}": tpr_at_matched_fdp(curve, f) for f in FDPS}
    out["pr_auc"] = float(average_precision_score(y, s))
    out["roc_auc"] = float(roc_auc_score(y, s))
    out["prevalence"] = float(y.mean())
    out["n_pos"] = int(y.sum())
    out["n"] = int(len(y))
    out["pr_auc_over_prevalence"] = out["pr_auc"] / out["prevalence"] if out["prevalence"] else np.nan
    # precision among the top-N ranked observations, N = number of true positives
    N = int(y.sum())
    top = np.argsort(-s)[:N]
    out["precision_at_N"] = float(y[top].mean())
    out["enrichment_at_N"] = out["precision_at_N"] / out["prevalence"] if out["prevalence"] else np.nan
    out["min_achievable_fdp"] = float(curve["fdp"].min()) if len(curve) else np.nan
    return out


def per_seed_table(df: pd.DataFrame, target="is_synergy", score="score_directional") -> pd.DataFrame:
    rows = []
    for (m, s), sub in df.groupby(["method", "seed"]):
        rows.append({"method": m, "seed": s, "target": target, "score": score,
                     **eval_one(sub, target, score)})
    return pd.DataFrame(rows)



def fast_tpr_at_fdp(y: np.ndarray, s: np.ndarray, fdp: float) -> float:
    """Vectorised max TPR subject to FDP <= target. O(n log n)."""
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    o = np.argsort(-s, kind="stable")
    yy = y[o]
    tp = np.cumsum(yy)
    fp = np.cumsum(~yy)
    fdp_c = fp / np.maximum(tp + fp, 1)
    ok = fdp_c <= fdp
    return float(tp[ok].max() / n_pos) if ok.any() else 0.0


def bootstrap_by_perturbation(df: pd.DataFrame, method: str, target: str, score: str,
                              fdp: float = 0.25, n_boot: int = 500, seed: int = 0) -> dict:
    """Resample PERTURBATIONS (the biological unit), pooled across seeds."""
    rng = np.random.default_rng(seed)
    sub = df[df.method == method]
    groups = {k: np.asarray(v) for k, v in sub.groupby(["seed", "pert_group"]).indices.items()}
    keys = list(groups.keys())
    Y = sub[target].to_numpy(bool); S = sub[score].to_numpy(float)
    point = fast_tpr_at_fdp(Y, S, fdp)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        idx = np.concatenate([groups[keys[i]] for i in pick])
        yb, sb = Y[idx], S[idx]
        if yb.sum() == 0:
            continue
        vals.append(fast_tpr_at_fdp(yb, sb, fdp))
    v = np.array(vals, float)
    lo, hi = (np.quantile(v, [0.025, 0.975]) if v.size >= 20 else (np.nan, np.nan))
    # enrichment at N is the informative statistic when TPR@FDP saturates at 0
    def enr(yv, sv):
        N = int(yv.sum())
        if N == 0: return np.nan
        top = np.argpartition(-sv, min(N, len(sv)-1))[:N]
        return float(yv[top].mean() / yv.mean())
    e_point = enr(Y, S)
    e_vals = []
    for _ in range(n_boot):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        idx = np.concatenate([groups[keys[i]] for i in pick])
        if Y[idx].sum() == 0: continue
        e_vals.append(enr(Y[idx], S[idx]))
    ev = np.array(e_vals, float)
    elo, ehi = (np.quantile(ev, [0.025, 0.975]) if ev.size >= 20 else (np.nan, np.nan))
    return {"method": method, "target": target, "fdp": fdp, "tpr": point,
            "enrichment_at_N": e_point, "enr_ci_low": float(elo), "enr_ci_high": float(ehi),
            "ci_low": float(lo), "ci_high": float(hi),
            "n_boot_valid": int(v.size), "resampling_unit": "perturbation (within seed)",
            "n_units": len(keys)}


def main():
    log("=" * 70)
    log("P3-B  strict-Synergy detection on the Ahlmann-Eltze held-out doubles")
    log("=" * 70)
    df = load()
    df.to_parquet(OUT / "analysis_table.parquet", index=False)

    # ---- coverage tables
    cov_model = (df.groupby("method")
                   .agg(n_obs=("label", "size"), n_perturbations=("pert_group", "nunique"),
                        n_seeds=("seed", "nunique"), n_genes=("gene_name", "nunique"),
                        n_synergy=("is_synergy", "sum"))
                   .reset_index())
    cov_model.to_csv(OUT / "model_coverage.csv", index=False)

    cov_pert = (df[df.method == "additive_model"]
                .groupby(["seed", "pert_group"])
                .agg(n_genes=("gene_name", "size"), n_synergy=("is_synergy", "sum"),
                     n_buffering=("is_buffering", "sum")).reset_index())
    cov_pert.to_csv(OUT / "perturbation_coverage.csv", index=False)

    cls = (df[df.method == "additive_model"].groupby(["seed", "label"], observed=False)
             .size().rename("n").reset_index())
    cls.to_csv(OUT / "synergy_classification.csv", index=False)
    log("\n--- class counts per seed (held-out doubles, top-1000 genes) ---")
    log(cls.pivot(index="seed", columns="label", values="n").to_string())

    # ---- primary: per-seed metrics, directional score
    ps = per_seed_table(df, "is_synergy", "score_directional")
    ps.to_csv(OUT / "per_seed_metrics_synergy.csv", index=False)

    agg = (ps.groupby("method")
             .agg(**{c: (c, "mean") for c in [f"tpr@fdp{f}" for f in FDPS] +
                     ["pr_auc", "roc_auc", "prevalence", "n_pos",
                      "pr_auc_over_prevalence", "precision_at_N", "enrichment_at_N",
                      "min_achievable_fdp"]},
                  tpr25_sd=("tpr@fdp0.25", "std"))
             .reset_index().sort_values("tpr@fdp0.25", ascending=False))
    agg.to_csv(OUT / "per_model_metrics_synergy.csv", index=False)
    log("\n" + "=" * 70)
    log("PRIMARY RESULT — strict Synergy, directional score, mean over 5 seeds")
    log("=" * 70)
    agg = agg.sort_values("enrichment_at_N", ascending=False)
    log(agg[["method", "tpr@fdp0.25", "tpr@fdp0.5", "tpr@fdp0.9", "pr_auc",
             "pr_auc_over_prevalence", "precision_at_N", "enrichment_at_N",
             "roc_auc", "min_achievable_fdp"]].to_string(index=False))

    # ---- secondary: buffering (the class that IS partially detectable)
    pb = per_seed_table(df, "is_buffering", "score_directional_buffering")
    pb["score"] = "score_directional_buffering"
    aggb = (pb.groupby("method").agg(**{c: (c, "mean") for c in
              [f"tpr@fdp{f}" for f in FDPS] + ["pr_auc", "roc_auc", "prevalence",
                                               "enrichment_at_N"]})
              .reset_index().sort_values("tpr@fdp0.25", ascending=False))
    pb.to_csv(OUT / "per_seed_metrics_buffering.csv", index=False)
    aggb.to_csv(OUT / "per_model_metrics_buffering.csv", index=False)
    log("\n--- SECONDARY: Buffering (same protocol) ---")
    aggb = aggb.sort_values("roc_auc", ascending=False)
    log(aggb[["method", "tpr@fdp0.25", "tpr@fdp0.5", "pr_auc", "roc_auc", "prevalence"]].to_string(index=False))

    # ---- sensitivity: undirected score
    psa = per_seed_table(df, "is_synergy", "score_absolute")
    agga = (psa.groupby("method").agg(**{c: (c, "mean") for c in
              [f"tpr@fdp{f}" for f in FDPS] + ["pr_auc", "roc_auc"]}).reset_index()
              .sort_values("tpr@fdp0.25", ascending=False))
    agga.to_csv(OUT / "per_model_metrics_synergy_absolute_score.csv", index=False)

    # ---- bootstrap CIs at perturbation level
    log("\n--- bootstrap (resampling perturbations), Synergy TPR at FDP 0.25 ---")
    boots = [bootstrap_by_perturbation(df, m, "is_synergy", "score_directional",
                                       fdp=0.25, n_boot=300, seed=0) for m in METHODS]
    bt = pd.DataFrame(boots).sort_values("tpr", ascending=False)
    bt.to_csv(OUT / "bootstrap_ci_synergy.csv", index=False)
    log(bt[["method", "enrichment_at_N", "enr_ci_low", "enr_ci_high", "tpr", "n_units"]].sort_values("enrichment_at_N", ascending=False).to_string(index=False))

    # ---- baseline comparison table
    best_base = agg[agg.method.isin(BASELINES)]["enrichment_at_N"].max()
    cmp = agg[["method", "enrichment_at_N", "precision_at_N", "pr_auc", "roc_auc", "tpr@fdp0.25"]].copy()
    cmp["is_baseline"] = cmp.method.isin(BASELINES)
    cmp["delta_vs_best_baseline"] = cmp["enrichment_at_N"] - best_base
    cmp["beats_baseline"] = cmp["delta_vs_best_baseline"] > 0
    cmp.to_csv(OUT / "baseline_comparison.csv", index=False)
    log("\n--- baseline comparison (TPR@FDP=0.25) ---")
    log(cmp.to_string(index=False))

    json.dump({"thresholds": {"upper": TH.upper, "lower": TH.lower},
               "methods": METHODS, "fdps": FDPS,
               "n_analysis_rows": int(len(df)),
               "n_synergy": int(df[df.method == "additive_model"].is_synergy.sum()),
               "n_buffering": int(df[df.method == "additive_model"].is_buffering.sum()),
               "manifest": MANIFEST},
              open(OUT / "run_config.json", "w"), indent=2)
    log(f"\nwrote outputs to {OUT}")
    return df, ps, agg


if __name__ == "__main__":
    main()
