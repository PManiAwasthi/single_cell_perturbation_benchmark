"""Point, macro-per-gene, stratification and masking metrics
(Stage 2.3, 2.7, 2.8).

Principle: aggregate and macro-per-gene are reported TOGETHER. The macro metric
never replaces the aggregate one -- the dissociation between them is the finding.
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

NOT_ESTIMABLE = float("nan")


# ------------------------------------------------------------------ pointwise
def mse(pred, obs) -> float:
    p, o = np.asarray(pred, float), np.asarray(obs, float)
    return float(np.mean((p - o) ** 2))


def mae(pred, obs) -> float:
    p, o = np.asarray(pred, float), np.asarray(obs, float)
    return float(np.mean(np.abs(p - o)))


def l2(pred, obs) -> float:
    p, o = np.asarray(pred, float), np.asarray(obs, float)
    return float(np.sqrt(np.sum((p - o) ** 2)))


def _safe_corr(x, y, method="pearson") -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return NOT_ESTIMABLE
    xs, ys = x[m], y[m]
    if np.allclose(xs, xs[0]) or np.allclose(ys, ys[0]):
        return NOT_ESTIMABLE          # constant vector -> undefined, not 0
    f = stats.pearsonr if method == "pearson" else stats.spearmanr
    return float(f(xs, ys)[0])


def pearson_delta(pred_delta, obs_delta) -> float:
    """Aggregate Pearson on the delta vector -- the field's standard metric."""
    return _safe_corr(pred_delta, obs_delta, "pearson")


def spearman_delta(pred_delta, obs_delta) -> float:
    return _safe_corr(pred_delta, obs_delta, "spearman")


# -------------------------------------------------------- macro-per-gene (2.3)
def macro_per_gene(
    df: pd.DataFrame,
    *,
    pred_col: str = "pred_delta",
    obs_col: str = "obs_delta",
    gene_col: str = "gene",
    method: str = "pearson",
    min_perturbations: int = 3,
    require_variance: bool = True,
) -> dict:
    """Fix a gene; correlate predicted vs observed delta ACROSS perturbations.

    This forces the model to rank *perturbations* differently for the same gene,
    which a perturbation-blind predictor cannot do. Genes with too few
    perturbations, or with no observed variance across them, are excluded and
    counted -- never silently scored as 0.
    """
    per_gene, excluded = {}, {"too_few": 0, "no_variance": 0}
    for g, sub in df.groupby(gene_col, observed=True):
        if len(sub) < min_perturbations:
            excluded["too_few"] += 1
            continue
        o = sub[obs_col].to_numpy(float)
        if require_variance and np.allclose(o, o[0]):
            excluded["no_variance"] += 1
            continue
        r = _safe_corr(sub[pred_col].to_numpy(float), o, method)
        if np.isfinite(r):
            per_gene[g] = r
    vals = np.array(list(per_gene.values()), float)
    return {
        "macro": float(np.mean(vals)) if vals.size else NOT_ESTIMABLE,
        "median": float(np.median(vals)) if vals.size else NOT_ESTIMABLE,
        "n_genes_scored": int(vals.size),
        "n_genes_excluded": excluded,
        "per_gene": per_gene,
        "method": method,
    }


def aggregate_and_macro(df: pd.DataFrame, **kw) -> dict:
    """Report BOTH. Never one without the other (Stage 2.3)."""
    pred_col = kw.get("pred_col", "pred_delta")
    obs_col = kw.get("obs_col", "obs_delta")
    agg_p = pearson_delta(df[pred_col], df[obs_col])
    agg_s = spearman_delta(df[pred_col], df[obs_col])
    mp = macro_per_gene(df, method="pearson", **{k: v for k, v in kw.items() if k != "method"})
    ms = macro_per_gene(df, method="spearman", **{k: v for k, v in kw.items() if k != "method"})
    return {
        "aggregate_pearson_delta": agg_p,
        "aggregate_spearman_delta": agg_s,
        "macro_per_gene_pearson_delta": mp["macro"],
        "macro_per_gene_spearman_delta": ms["macro"],
        "n_genes_scored": mp["n_genes_scored"],
        "n_genes_excluded": mp["n_genes_excluded"],
    }


# --------------------------------------------------- effect-size strata (2.7)
def effect_size(df: pd.DataFrame, *, obs_col: str = "obs_delta",
                pert_col: str = "perturbation", measure: str = "l2") -> pd.Series:
    """Per-perturbation effect size. `measure` is recorded in every report.

    l2   : L2 norm of the observed delta vector (default; cheap, stable)
    mean_abs : mean |delta|
    n_de : count of |delta| above a 1-sd threshold
    """
    g = df.groupby(pert_col, observed=True)[obs_col]
    if measure == "l2":
        return g.apply(lambda v: float(np.sqrt(np.sum(np.asarray(v, float) ** 2))))
    if measure == "mean_abs":
        return g.apply(lambda v: float(np.mean(np.abs(np.asarray(v, float)))))
    if measure == "n_de":
        sd = df[obs_col].std()
        return g.apply(lambda v: float(np.sum(np.abs(np.asarray(v, float)) > sd)))
    raise ValueError(f"unknown effect-size measure {measure!r}")


def add_effect_size_decile(df: pd.DataFrame, *, measure: str = "l2",
                           n_bins: int = 10, **kw) -> pd.DataFrame:
    es = effect_size(df, measure=measure, **kw)
    out = df.copy()
    out["effect_size"] = out["perturbation"].map(es)
    ranks = es.rank(method="first")
    dec = pd.qcut(ranks, q=min(n_bins, max(1, es.nunique())), labels=False, duplicates="drop")
    out["effect_size_decile"] = out["perturbation"].map(dec)
    out.attrs["effect_size_measure"] = measure
    return out


def stratified(df: pd.DataFrame, by: Sequence[str], fn, **kw) -> pd.DataFrame:
    """Apply a metric function within strata (overall / decile / type / context)."""
    rows = []
    for key, sub in df.groupby(list(by), observed=True, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        rec = dict(zip(by, key))
        rec.update(fn(sub, **kw))
        rec["n_rows"] = len(sub)
        rows.append(rec)
    return pd.DataFrame(rows)


# ------------------------------------------------- target-gene masking (2.8)
def target_genes(perturbation: str, sep: str = "+") -> list:
    return [p for p in str(perturbation).split(sep) if p not in ("ctrl", "control")]


def mask_target_genes(df: pd.DataFrame, *, pert_col: str = "perturbation",
                      gene_col: str = "gene", sep: str = "+") -> pd.DataFrame:
    """Drop rows where the gene is one of the perturbed genes.

    Capability only -- no scientific conclusion is drawn here. Both the masked
    and unmasked evaluation must be reported so the contribution of directly
    predicting the perturbed gene's own response is visible.
    """
    tg = df[pert_col].map(lambda p: set(target_genes(p, sep)))
    keep = [g not in t for g, t in zip(df[gene_col], tg)]
    out = df.loc[keep].copy()
    out.attrs["n_target_rows_removed"] = int(len(df) - len(out))
    return out
