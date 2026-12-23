"""Three robustness analyses supporting Supplementary Results S8 and S11.

All three use data already in the repository; no model is retrained and no new data are read.

  1. PR-AUC confidence intervals for interaction detection (Supplementary Results S8).
     Resamples the same unit as the existing enrichment intervals -- the (seed, perturbation)
     slot -- so the two are directly comparable. Random tie-breaking matches
     run_p3b_controls.metrics().

  2. Characterisation of the scBERT/UCE prediction stream (Supplementary Results S11).
      The two archived streams are near-identical and sit close to the control profile.
      Quantifies that: correlation of each model's prediction with Y_ctrl and with Y_add,
      the per-gene variance of each stream relative to the ground truth, and the
      scBERT-vs-UCE agreement.

  3. Residual gene concentration excluding the erythroid programme (Supplementary Results S11).
      Section 3.3 reports that 22% of residual variance sits in 5% of readout genes, led by
      haemoglobin and glycophorin genes. This recomputes the concentration after removing
      those genes, to show whether the result is carried by the erythroid programme alone.

Run from the repository root:  python analysis/robustness/detection_streams_concentration.py
Writes results/robustness/{prauc_bootstrap.csv, stream_characterisation.csv, erythroid_sensitivity.csv}
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

OUT = Path("results/robustness")
OUT.mkdir(parents=True, exist_ok=True)
TBL = Path("experiments/p3b/outputs/analysis_table.parquet")
N_BOOT = 300
SEED = 0
MODELS = ["geneformer", "gears", "scfoundation", "scbert", "uce", "scgpt", "cpa",
          "additive_model", "no_change"]


def log(*a):
    print(*a, flush=True)


def pr_auc_jittered(y: np.ndarray, s: np.ndarray, rng: np.random.Generator) -> float:
    """Average precision with random tie-breaking, as in run_p3b_controls.metrics()."""
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    return float(average_precision_score(y, s + rng.random(len(s)) * 1e-12))


# ============================================================ 1. PR-AUC intervals
def prauc_intervals(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    # model-free effect-size control, scored on the additive-model rows (one copy per slot)
    base = df[df.method == "additive_model"].copy()
    base["score_effect_size"] = np.abs(base["add"] - base["ctrl"])
    streams = [(m, df[df.method == m], "score_directional") for m in MODELS]
    streams.append(("effect_size_only (model-free control)", base, "score_effect_size"))

    for name, sub, score_col in streams:
        if sub.empty:
            continue
        groups = {k: np.asarray(v) for k, v in sub.groupby(["seed", "pert_group"]).indices.items()}
        keys = list(groups.keys())
        Y = sub["is_synergy"].to_numpy(bool)
        S = sub[score_col].to_numpy(float)
        rng = np.random.default_rng(SEED)
        point = pr_auc_jittered(Y, S, np.random.default_rng(12345))
        vals = []
        for _ in range(N_BOOT):
            pick = rng.choice(len(keys), size=len(keys), replace=True)
            idx = np.concatenate([groups[keys[i]] for i in pick])
            yb = Y[idx]
            if yb.sum() == 0:
                continue
            vals.append(pr_auc_jittered(yb, S[idx], rng))
        v = np.asarray(vals, float)
        lo, hi = (np.quantile(v, [0.025, 0.975]) if v.size >= 20 else (np.nan, np.nan))
        prev = float(Y.mean())
        rows.append({"stream": name, "pr_auc": point, "ci_low": float(lo), "ci_high": float(hi),
                     "prevalence": prev, "pr_auc_over_prevalence": point / prev if prev else np.nan,
                     "n_boot_valid": int(v.size), "n_units": len(keys),
                     "resampling_unit": "(seed, perturbation) slot"})
    out = pd.DataFrame(rows).sort_values("pr_auc", ascending=False)
    out.to_csv(OUT / "prauc_bootstrap.csv", index=False)
    log("\n--- PR-AUC with intervals (synergy) ---")
    log(out[["stream", "pr_auc", "ci_low", "ci_high", "prevalence"]].to_string(index=False))
    return out


# ================================================ 2. scBERT / UCE stream characterisation
def stream_characterisation(df: pd.DataFrame) -> pd.DataFrame:
    """Where does each archived prediction stream sit relative to Y_ctrl and Y_add?"""
    rows = []
    for m in MODELS:
        sub = df[df.method == m]
        if sub.empty:
            continue
        p = sub["prediction"].to_numpy(float)
        rows.append({
            "method": m,
            "r_with_ctrl": float(np.corrcoef(p, sub["ctrl"].to_numpy(float))[0, 1]),
            "r_with_add": float(np.corrcoef(p, sub["add"].to_numpy(float))[0, 1]),
            "r_with_truth": float(np.corrcoef(p, sub["AB"].to_numpy(float))[0, 1]),
            # how much the stream moves away from control, relative to how much truth does
            "rms_pred_minus_ctrl": float(np.sqrt(np.mean((p - sub["ctrl"].to_numpy(float)) ** 2))),
            "rms_truth_minus_ctrl": float(np.sqrt(np.mean(
                (sub["AB"].to_numpy(float) - sub["ctrl"].to_numpy(float)) ** 2))),
            # per-gene spread ACROSS DOUBLES WITHIN A SPLIT, against the truth's.
            # Grouping by (seed, gene) matters: pooling splits would mix between-split
            # variation into this number and overstate how much the stream varies with
            # the perturbation.
            "mean_within_gene_sd_pred": float(
                sub.groupby(["seed", "gene_name"])["prediction"].std().mean()),
            "mean_within_gene_sd_truth": float(
                sub.groupby(["seed", "gene_name"])["AB"].std().mean()),
        })
    out = pd.DataFrame(rows)
    out["response_fraction"] = out.rms_pred_minus_ctrl / out.rms_truth_minus_ctrl
    out["gene_spread_fraction"] = out.mean_within_gene_sd_pred / out.mean_within_gene_sd_truth

    # scBERT vs UCE agreement, aligned on the same rows
    key = ["dataset_name", "seed", "pert_group", "gene_name"]
    a = df[df.method == "scbert"].set_index(key)["prediction"].sort_index()
    b = df[df.method == "uce"].set_index(key)["prediction"].sort_index()
    both = pd.concat([a.rename("scbert"), b.rename("uce")], axis=1).dropna()
    # What is the near-constant scBERT profile? Compare the within-split mean of each stream
    # with the within-split mean of the held-out ground truths (the "dataset mean" profile).
    const_rows = []
    for m in ["scbert", "uce", "scgpt", "no_change"]:
        sub = df[df.method == m]
        if sub.empty:
            continue
        rs = []
        for sd, g in sub.groupby("seed"):
            c = g.groupby("gene_name")["prediction"].mean()
            ybar = g.groupby("gene_name")["AB"].mean()
            ctrl = g.groupby("gene_name")["ctrl"].mean()
            rs.append((float(np.corrcoef(c, ybar)[0, 1]), float(np.corrcoef(c, ctrl)[0, 1])))
        const_rows.append({"method": m,
                           "r_with_split_mean_truth": float(np.mean([a for a, _ in rs])),
                           "r_with_control": float(np.mean([b for _, b in rs]))})
    pd.DataFrame(const_rows).to_csv(OUT / "stream_constant_profile.csv", index=False)
    log("\n    within-split mean profile vs the split's mean ground truth:")
    for r in const_rows:
        log(f"      {r['method']:10s} r(mean truth) = {r['r_with_split_mean_truth']:.5f}  "
            f"r(control) = {r['r_with_control']:.5f}")

    agree = {
        "n_aligned_rows": int(len(both)),
        "pearson_scbert_uce": float(both.scbert.corr(both.uce)),
        "max_abs_difference": float((both.scbert - both.uce).abs().max()),
        "rms_difference": float(np.sqrt(((both.scbert - both.uce) ** 2).mean())),
    }
    (OUT / "stream_scbert_uce_agreement.json").write_text(json.dumps(agree, indent=2))
    out.to_csv(OUT / "stream_characterisation.csv", index=False)
    log("\n--- prediction-stream characterisation ---")
    log(out[["method", "r_with_ctrl", "r_with_add", "response_fraction",
             "gene_spread_fraction"]].to_string(index=False))
    log(f"scBERT vs UCE: r = {agree['pearson_scbert_uce']:.6f}, "
        f"max |diff| = {agree['max_abs_difference']:.3e}, rms = {agree['rms_difference']:.3e}")
    return out


# ============================================ 3. residual concentration without erythroid genes
def erythroid_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    gt = (df.drop_duplicates(["pert_group", "gene_name"])
            .sort_values(["pert_group", "gene_name"]).reset_index(drop=True))
    assert gt.pert_group.nunique() == 122, gt.pert_group.nunique()
    gt["R"] = gt["AB"] - gt["add"]
    genes = sorted(gt.gene_name.unique())

    # The erythroid programme named in Section 3.3: haemoglobin and glycophorin genes.
    ery = [g for g in genes if g.startswith("HB") or g.startswith("GYP")]
    # A wider set, adding canonical erythroid markers present in the readout panel.
    wider_extra = [g for g in genes if g in {"SLC25A37", "ALAS2", "AHSP", "CA1", "EPB42",
                                             "SLC4A1", "KLF1", "TFRC", "FECH", "UROS"}]

    rows = []
    for label, drop in [("all readout genes", []),
                        ("excluding haemoglobin and glycophorin genes", ery),
                        ("excluding a wider erythroid marker set", sorted(set(ery) | set(wider_extra)))]:
        sub = gt[~gt.gene_name.isin(drop)]
        gss = sub.groupby("gene_name")["R"].apply(lambda r: float((r ** 2).sum())).sort_values(ascending=False)
        n_top = int(round(0.05 * len(gss)))
        share = float(gss.iloc[:n_top].sum() / gss.sum())
        rows.append({"gene_set": label, "n_genes_dropped": len(drop), "n_genes": len(gss),
                     "top5pct_n": n_top, "top5pct_share": share,
                     "fold_over_even_spread": share / 0.05,
                     "total_residual_ss": float(gss.sum()),
                     "dropped_genes": ";".join(drop)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "erythroid_sensitivity.csv", index=False)
    log("\n--- residual concentration excluding the erythroid programme ---")
    log(out[["gene_set", "n_genes_dropped", "n_genes", "top5pct_share",
             "fold_over_even_spread"]].to_string(index=False))
    return out


def main():
    log("=" * 74)
    log("Robustness checks: detection intervals, prediction streams, residual concentration")
    log("=" * 74)
    df = pd.read_parquet(TBL)
    log(f"analysis table: {df.shape}")
    prauc_intervals(df)
    stream_characterisation(df)
    erythroid_sensitivity(df)
    log("\nwritten to results/robustness/")


if __name__ == "__main__":
    main()
