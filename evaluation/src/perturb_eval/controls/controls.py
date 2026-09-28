"""Negative and positive controls (Stage 2.11, 2.12).

These exist to distinguish
    "the model cannot learn the signal"
from
    "our evaluation pipeline cannot detect the signal".
Without both controls, a null result in P3-B would be uninterpretable.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import pandas as pd


# ------------------------------------------------------- negative control 2.11
def shuffle_perturbation_labels(df: pd.DataFrame, *, seed: int = 0,
                                pert_col: str = "perturbation",
                                gene_col: str = "gene",
                                within_gene: bool = True) -> pd.DataFrame:
    """Destroy the perturbation-observation link, keeping marginals intact.

    `within_gene=True` permutes perturbation labels within each gene, which
    preserves every gene's marginal response distribution. That is the strict
    version: a metric that survives it is being satisfied by gene-level
    structure alone, not by perturbation identity.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    if within_gene:
        def perm(s):
            v = s.to_numpy().copy()
            rng.shuffle(v)
            return v
        out[pert_col] = out.groupby(gene_col, observed=True)[pert_col].transform(perm)
    else:
        v = out[pert_col].to_numpy().copy()
        rng.shuffle(v)
        out[pert_col] = v
    out.attrs["control"] = f"shuffled_labels(within_gene={within_gene}, seed={seed})"
    return out



def shuffle_predictions_within_gene(df: pd.DataFrame, *, seed: int = 0,
                                    gene_col: str = "gene",
                                    pred_cols: tuple = ("pred_delta", "prediction")) -> pd.DataFrame:
    """Break the prediction<->perturbation correspondence within each gene.

    This is the CORRECT negative control for perturbation-specific metrics.

    Note: permuting the `perturbation` label column alone is a NO-OP for any
    metric that pairs prediction with observation row-wise -- the pairing is
    unchanged. To destroy perturbation-specific signal we must permute the
    predictions across perturbations *within* a gene, which preserves each
    gene's marginal prediction and observation distributions while removing any
    information about which perturbation produced which prediction.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    cols = [c for c in pred_cols if c in out.columns]
    if not cols:
        raise ValueError(f"none of {pred_cols} present to shuffle")
    for c in cols:
        def perm(s):
            v = s.to_numpy().copy()
            rng.shuffle(v)
            return v
        out[c] = out.groupby(gene_col, observed=True)[c].transform(perm)
    out.attrs["control"] = f"shuffled_predictions_within_gene(seed={seed}, cols={cols})"
    return out


def shuffled_label_check(df: pd.DataFrame, metric_fn: Callable[[pd.DataFrame], float],
                         *, n_repeats: int = 10, seed: int = 0,
                         degrade_threshold: float = 0.5, **shuffle_kw) -> dict:
    """Real vs shuffled PREDICTIONS. The metric MUST degrade substantially.

    If it does not, the harness is measuring something that does not depend on
    perturbation identity, and the pipeline should be debugged before use.
    """
    real = float(metric_fn(df))
    vals = []
    for i in range(n_repeats):
        vals.append(float(metric_fn(shuffle_predictions_within_gene(df, seed=seed + i, **shuffle_kw))))
    vals = np.asarray(vals, float)
    shuffled_mean = float(np.nanmean(vals))
    denom = abs(real) if abs(real) > 1e-12 else np.nan
    retained = abs(shuffled_mean) / denom if np.isfinite(denom) else np.nan
    passed = bool(np.isfinite(retained) and retained < degrade_threshold)
    return {
        "real": real,
        "shuffled_mean": shuffled_mean,
        "shuffled_sd": float(np.nanstd(vals)),
        "fraction_retained": float(retained) if np.isfinite(retained) else float("nan"),
        "degrade_threshold": degrade_threshold,
        "passed": passed,
        "n_repeats": n_repeats,
        "verdict": ("PASS - metric collapses under shuffling" if passed else
                    "FAIL - metric survives label destruction; DEBUG THE HARNESS"),
    }


# ------------------------------------------------------- positive control 2.12
def plant_synergy(
    df: pd.DataFrame,
    *,
    prevalence: float = 0.05,
    magnitude: float = 0.5,
    seed: int = 0,
    ab_col: str = "AB",
    a_col: str = "A", b_col: str = "B", ctrl_col: str = "ctrl",
) -> pd.DataFrame:
    """Inject known synergistic departures from additivity.

    Modifies observed AB so that a controlled fraction of (perturbation, gene)
    cells depart from A+B-ctrl by `magnitude`, in the direction that the
    archived taxonomy calls Synergy (i.e. beyond the additive expectation, in
    the same direction as the single effects).

    Returns a copy with `planted` (bool) and recomputed `error`.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    A = out[a_col].to_numpy(float); B = out[b_col].to_numpy(float)
    C = out[ctrl_col].to_numpy(float)
    add = A + B - C

    # Only cells where both singles move in the same direction are eligible,
    # matching the pert_same_dir guard the classifier applies.
    eligible = (np.sign(A - C) == np.sign(B - C)) & (np.sign(A - C) != 0)
    idx = np.flatnonzero(eligible)
    n_plant = int(round(prevalence * len(out)))
    n_plant = min(n_plant, idx.size)
    chosen = rng.choice(idx, size=n_plant, replace=False) if n_plant else np.array([], int)

    direction = np.sign(A - C)
    newAB = out[ab_col].to_numpy(float).copy()
    newAB[chosen] = add[chosen] + direction[chosen] * magnitude

    planted = np.zeros(len(out), bool); planted[chosen] = True
    out[ab_col] = newAB
    out["error"] = newAB - add
    out["planted"] = planted
    out.attrs["positive_control"] = dict(prevalence=prevalence, magnitude=magnitude,
                                         seed=seed, n_planted=int(n_plant))
    return out


def planted_signal_check(df: pd.DataFrame, thresholds, *,
                         prevalence: float = 0.05, magnitude: float = 0.5,
                         seed: int = 0) -> dict:
    """Verify the interaction classifier recovers a planted synergy signal.

    A pipeline that cannot detect planted signal cannot be trusted to report its
    absence.
    """
    from ..metrics.interaction import classify_interactions

    planted = plant_synergy(df, prevalence=prevalence, magnitude=magnitude, seed=seed)
    lab = classify_interactions(planted, thresholds)
    is_syn = (lab["label"].astype(str) == "Synergy").to_numpy()
    truth = planted["planted"].to_numpy()

    tp = int((is_syn & truth).sum())
    recall = tp / max(int(truth.sum()), 1)
    base = classify_interactions(df, thresholds)
    base_syn = int((base["label"].astype(str) == "Synergy").sum())

    return {
        "n_planted": int(truth.sum()),
        "n_called_synergy_after": int(is_syn.sum()),
        "n_called_synergy_before": base_syn,
        "recall_of_planted": float(recall),
        "increase_in_synergy_calls": int(is_syn.sum()) - base_syn,
        "magnitude": magnitude, "prevalence": prevalence,
        "passed": bool(recall > 0.8 and is_syn.sum() > base_syn),
        "verdict": ("PASS - planted synergy recovered" if (recall > 0.8 and is_syn.sum() > base_syn)
                    else "FAIL - pipeline cannot detect planted signal; DO NOT report nulls"),
    }
