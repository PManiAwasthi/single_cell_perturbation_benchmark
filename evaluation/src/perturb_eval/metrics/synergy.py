"""Synergy / Buffering TPR and FDP across an FDR sweep (Stage 2.6).

Ground-truth interaction classes come from the archived Ahlmann-Eltze
procedure (R-derived thresholds). A model's *predicted* interactions are
obtained by applying the SAME deviation-from-additive rule to its predictions.

Comparisons are made at MATCHED FDP so that a model cannot win by simply
calling more interactions.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .interaction import Thresholds, classify_interactions

DEFAULT_FDR_SWEEP = (0.01, 0.05, 0.10)


def predicted_deviation(pred_AB, A, B, ctrl) -> np.ndarray:
    """Deviation of the PREDICTED combination from the additive expectation.

    The additive expectation uses OBSERVED singles (A, B, ctrl), matching the
    archived construction: we ask whether the model predicted a departure from
    additivity, not whether it reproduced the singles.
    """
    return np.asarray(pred_AB, float) - (np.asarray(A, float) + np.asarray(B, float)
                                         - np.asarray(ctrl, float))


def tpr_fdp_curve(truth_pos: np.ndarray, score: np.ndarray,
                  n_points: int = 200) -> pd.DataFrame:
    """TPR vs false-discovery-proportion as the calling threshold varies.

    truth_pos : boolean, ground-truth membership of the class of interest
    score     : magnitude used to call a prediction (e.g. |predicted deviation|)
    """
    truth_pos = np.asarray(truth_pos, bool)
    score = np.asarray(score, float)
    n_pos = int(truth_pos.sum())
    if n_pos == 0:
        return pd.DataFrame(columns=["threshold", "n_called", "tp", "fp", "tpr", "fdp"])
    qs = np.linspace(0, 1, n_points)
    thr = np.unique(np.quantile(score[np.isfinite(score)], qs))
    rows = []
    for t in thr[::-1]:
        called = score >= t
        tp = int((called & truth_pos).sum())
        fp = int((called & ~truth_pos).sum())
        rows.append(dict(threshold=float(t), n_called=int(called.sum()), tp=tp, fp=fp,
                         tpr=tp / n_pos, fdp=(fp / (tp + fp)) if (tp + fp) else 0.0))
    return pd.DataFrame(rows)


def tpr_at_matched_fdp(curve: pd.DataFrame, target_fdp: float) -> float:
    """Highest TPR achievable without exceeding `target_fdp`."""
    ok = curve[curve["fdp"] <= target_fdp]
    return float(ok["tpr"].max()) if len(ok) else 0.0


def synergy_analysis(
    df: pd.DataFrame,
    thresholds: Thresholds,
    *,
    pred_col: str = "pred_AB",
    target_fdps: Sequence[float] = (0.05, 0.10, 0.25, 0.50),
    classes: Sequence[str] = ("Synergy", "Buffering"),
) -> dict:
    """Full per-class synergy analysis for one model.

    `df` needs: AB (observed), A, B, ctrl, error, and `pred_col`.
    """
    truth = classify_interactions(df, thresholds)
    dev = predicted_deviation(df[pred_col], df["A"], df["B"], df["ctrl"])
    score = np.abs(dev)

    out = {"thresholds": {"upper": thresholds.upper, "lower": thresholds.lower,
                          "fdr": thresholds.fdr, "source": thresholds.source},
           "n_rows": int(len(df)), "classes": {}}

    for cls in classes:
        pos = (truth["label"].astype(str) == cls).to_numpy()
        curve = tpr_fdp_curve(pos, score)
        out["classes"][cls] = {
            "n_true": int(pos.sum()),
            "prevalence": float(pos.mean()),
            "tpr_at_fdp": {str(f): tpr_at_matched_fdp(curve, f) for f in target_fdps},
            "curve": curve,
        }

    # Aggregate interaction call (the 5,035-style count) for context
    n_int = int(((df["error"] > thresholds.upper) | (df["error"] < thresholds.lower)).sum())
    out["n_interactions_truth"] = n_int
    out["frac_interactions_truth"] = n_int / len(df) if len(df) else float("nan")
    return out


def compare_models_at_matched_fdp(results: dict, cls: str = "Synergy",
                                  fdp: float = 0.25) -> pd.DataFrame:
    """Side-by-side TPR at one matched FDP.

    `results` : {model_name: synergy_analysis(...) output}
    Thresholds are NOT tuned per model -- that would make the comparison unfair.
    """
    rows = []
    for model, r in results.items():
        c = r["classes"].get(cls)
        if c is None:
            continue
        rows.append(dict(model=model, cls=cls, matched_fdp=fdp,
                         tpr=c["tpr_at_fdp"].get(str(fdp), float("nan")),
                         n_true=c["n_true"], prevalence=c["prevalence"]))
    return pd.DataFrame(rows).sort_values("tpr", ascending=False)
