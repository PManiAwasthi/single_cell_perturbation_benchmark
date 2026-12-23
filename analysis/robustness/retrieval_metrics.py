"""Retrieval-based evaluation: normalised inverse rank (NIR) and perturbation discrimination
score (PDS) on the archived double-perturbation predictions.

Motivation. Miller et al. (2026, Nat. Biotechnol. 10.1038/s41587-026-03307-w) report that the
error and control-referenced metrics in common use are frequently poorly calibrated, and that
weighted and rank-based metrics are better calibrated. NIR and PDS are the two retrieval metrics
in their panel. They are computed here on the same archived predictions evaluated elsewhere in
this repository, so that the comparison with the additive baseline can be made under metrics the
calibration critique itself endorses, rather than only under the metrics it criticises.

Definition. Within each split, the held-out set is 62 double perturbations. For a predicted
profile p_i, the distance to every held-out ground-truth profile y_j is computed, and r_i is the
rank of the correct target y_i among those 62 distances (1 = closest). Ties take the average
rank. A predictor whose output does not depend on the query -- the no-change baseline, and
in this archive the scBERT stream -- induces one fixed ordering of the candidates, so the
correct target's rank is a permutation of 1..N over the queries and the mean score is
exactly chance by construction. Then

    NIR_i = 1 - (r_i - 1) / (N - 1)        Euclidean (L2) distance
    PDS_i = 1 - (r_i - 1) / (N - 1)        Manhattan (L1) distance

with N = 62. Higher is better; 1.0 means the correct target is the nearest profile, and 0.5 is
chance. This follows the description in Miller et al.; the two metrics differ only in the
distance. Values are not comparable in absolute terms with theirs, which use a different
preprocessing, gene panel and candidate pool -- the comparison that matters here is between the
models and the additive baseline within this archive.

Inference matches the rest of the paper: the metric is computed per (method, split,
perturbation), the advantage over the additive baseline is the paired difference, and the
interval is a grouped percentile bootstrap over the 122 perturbation identities (2000
resamples), so that the perturbation is the unit.

Run from the repository root:  python analysis/robustness/retrieval_metrics.py
Writes results/robustness/retrieval_metrics.csv and retrieval_per_unit.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

OUT = Path("results/robustness")
OUT.mkdir(parents=True, exist_ok=True)
TBL = Path("experiments/p3b/outputs/analysis_table.parquet")
N_BOOT = 2000
SEED = 0
BASELINE = "additive_model"
LABEL = {"additive_model": "Additive baseline", "no_change": "No-change baseline",
         "geneformer": "Geneformer", "gears": "GEARS", "scgpt": "scGPT",
         "scfoundation": "scFoundation", "scbert": "scBERT", "uce": "UCE", "cpa": "CPA"}
NON_CPA = ["scbert", "uce", "scgpt", "gears", "geneformer", "scfoundation"]


def log(*a):
    print(*a, flush=True)


def per_unit_scores(df: pd.DataFrame) -> pd.DataFrame:
    """NIR and PDS for every (method, seed, perturbation)."""
    rows = []
    for (m, s), sub in df.groupby(["method", "seed"], sort=True):
        w = sub.pivot(index="pert_group", columns="gene_name", values="prediction").sort_index()
        t = sub.pivot(index="pert_group", columns="gene_name", values="AB").sort_index()
        assert list(w.index) == list(t.index) and list(w.columns) == list(t.columns)
        P, Y = w.to_numpy(float), t.to_numpy(float)
        n = len(P)
        for name, metric in [("NIR", "euclidean"), ("PDS", "cityblock")]:
            D = cdist(P, Y, metric=metric)
            # average rank of the correct target within each row (1 = closest)
            r = np.array([rankdata(D[i])[i] for i in range(n)], float)
            score = 1.0 - (r - 1.0) / (n - 1.0)
            rows.append(pd.DataFrame({"method": m, "seed": s, "pert_group": w.index,
                                      "metric": name, "score": score}))
    return pd.concat(rows, ignore_index=True)


def grouped_bootstrap(piv: pd.DataFrame, methods, rng) -> dict:
    """Percentile bootstrap resampling the 122 perturbation identities."""
    units = np.asarray(sorted(piv.index.get_level_values("pert_group").unique()))
    by_unit = {u: piv.xs(u, level="pert_group") for u in units}
    out = {m: [] for m in methods}
    for _ in range(N_BOOT):
        pick = rng.choice(len(units), size=len(units), replace=True)
        chunk = pd.concat([by_unit[units[i]] for i in pick])
        for m in methods:
            out[m].append(chunk[m].mean() - chunk[BASELINE].mean())
    return {m: np.quantile(out[m], [0.025, 0.975]) for m in methods}


def main():
    log("=" * 74)
    log("Retrieval metrics (NIR, PDS) on the archived predictions")
    log("=" * 74)
    df = pd.read_parquet(TBL, columns=["method", "seed", "pert_group", "gene_name",
                                       "prediction", "AB"])
    pu = per_unit_scores(df)
    pu.to_csv(OUT / "retrieval_per_unit.csv", index=False)

    rows = []
    for metric in ["NIR", "PDS"]:
        sub = pu[pu.metric == metric]
        piv = sub.pivot_table(index=["pert_group", "seed"], columns="method", values="score")
        methods = [m for m in piv.columns if m != BASELINE]
        rng = np.random.default_rng(SEED)
        cis = grouped_bootstrap(piv, methods, rng)
        base = piv[BASELINE].mean()
        rows.append({"metric": metric, "method": LABEL[BASELINE], "score": base,
                     "advantage": 0.0, "ci_lo": np.nan, "ci_hi": np.nan,
                     "favours_model": False, "n_splits_favouring": 0})
        for m in methods:
            adv = piv[m].mean() - base
            lo, hi = cis[m]
            # how many of the five splits favour the model
            per_split = sub.pivot_table(index=["pert_group", "seed"], columns="method",
                                        values="score").groupby(level="seed").mean()
            nfav = int((per_split[m] > per_split[BASELINE]).sum())
            rows.append({"metric": metric, "method": LABEL[m], "score": piv[m].mean(),
                         "advantage": adv, "ci_lo": lo, "ci_hi": hi,
                         "favours_model": bool(lo > 0), "n_splits_favouring": nfav})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "retrieval_metrics.csv", index=False)

    for metric in ["NIR", "PDS"]:
        log(f"\n--- {metric} (higher is better; 0.5 = chance) ---")
        t = res[res.metric == metric].sort_values("score", ascending=False)
        log(t[["method", "score", "advantage", "ci_lo", "ci_hi",
               "favours_model", "n_splits_favouring"]].to_string(index=False))
        deep = t[~t.method.str.contains("baseline")]
        log(f"    models with an interval excluding zero in the model's favour: "
            f"{int(deep.favours_model.sum())} of {len(deep)}")
    log("\nwritten to results/robustness/retrieval_metrics.csv")


if __name__ == "__main__":
    main()
