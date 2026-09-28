"""Ahlmann-Eltze interaction classification (Stage 2.4).

Faithful Python port of the archived R procedure from
`double_perturbation_analysis.Rmd` lines 550-576.

AUTHORITY NOTE
--------------
The R implementation (locfdr 1.1-8, `stage1/r_reference/`) is authoritative.
This module is a port, validated row-by-row against
`stage1/r_reference/output/per_row_reference.csv`.

The *threshold estimation* stays in R: `locfdr(error, nulltype=1)` followed by
`slice_min(abs(fdr - 0.05))` per tail. This module consumes thresholds and does
the deterministic classification, which is the part that must be identical.

Taxonomy (archived, authoritative): Synergy, Buffering, Cryptic, Other, Additive.
The obsolete "Opposite" label is NOT used.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

CLASSES = ["Additive", "Other", "Buffering", "Synergy", "Cryptic"]


@dataclass(frozen=True)
class Thresholds:
    """Interaction-calling thresholds, with provenance."""
    upper: float
    lower: float
    fdr: float = 0.05
    source: str = "R locfdr 1.1-8 nulltype=1"

    def __post_init__(self) -> None:
        if not (self.upper > 0 > self.lower):
            raise ValueError("expected upper > 0 > lower")


# Reference values reproduced by stage1/r_reference/reproduce_locfdr.R on the
# archived seed-1 Norman ground truth (124,000 rows). Recorded for tests.
AHLMANN_ELTZE_REFERENCE = Thresholds(upper=0.2017037, lower=-0.2138857)


def additive_expectation(A: np.ndarray, B: np.ndarray, ctrl: np.ndarray) -> np.ndarray:
    """A + B - ctrl (archived definition)."""
    return A + B - ctrl


def deviation(AB, A, B, ctrl) -> np.ndarray:
    """error = AB - (A + B - ctrl)."""
    return np.asarray(AB) - additive_expectation(np.asarray(A), np.asarray(B), np.asarray(ctrl))


def pert_same_dir(AB, A, B, ctrl) -> np.ndarray:
    """Archived guard (Rmd line 563).

    sign(A-ctrl) == sign(B-ctrl) AND sign(AB-ctrl) == sign(A-ctrl)
    """
    AB, A, B, ctrl = map(np.asarray, (AB, A, B, ctrl))
    return (np.sign(A - ctrl) == np.sign(B - ctrl)) & (np.sign(AB - ctrl) == np.sign(A - ctrl))


def classify_interactions(
    df: pd.DataFrame,
    thresholds: Thresholds,
    *,
    col_AB: str = "AB",
    col_A: str = "A",
    col_B: str = "B",
    col_ctrl: str = "ctrl",
    error_col: Optional[str] = "error",
) -> pd.DataFrame:
    """Return `df` with `add`, `pert_same_dir`, `label` columns.

    Ported verbatim from Rmd lines 564-576. Branch order is significant:
    `case_when` takes the FIRST matching branch, so the two Cryptic branches
    must be evaluated before the corresponding Buffering branches.
    """
    out = df.copy()
    AB = out[col_AB].to_numpy(float)
    A = out[col_A].to_numpy(float)
    B = out[col_B].to_numpy(float)
    ctrl = out[col_ctrl].to_numpy(float)

    add = additive_expectation(A, B, ctrl)
    err = out[error_col].to_numpy(float) if error_col and error_col in out else AB - add
    same = pert_same_dir(AB, A, B, ctrl)

    up, lo = thresholds.upper, thresholds.lower
    lt_add = ctrl < add          # ctrl < (A+B-ctrl)
    gt_add = ctrl > add          # ctrl > (A+B-ctrl)

    label = np.full(len(out), "Additive", dtype=object)
    assigned = np.zeros(len(out), dtype=bool)

    def branch(mask, value):
        nonlocal assigned
        m = mask & ~assigned
        label[m] = value
        assigned |= m

    # Order copied exactly from the archived case_when.
    branch(same & lt_add & (err > up), "Synergy")
    branch(same & gt_add & (err < lo), "Synergy")
    branch(same & lt_add & (err < lo) & (AB < ctrl), "Cryptic")
    branch(same & gt_add & (err < lo) & (AB > ctrl), "Cryptic")
    branch(same & lt_add & (err < lo), "Buffering")
    branch(same & gt_add & (err > up), "Buffering")
    branch((err > up) | (err < lo), "Other")
    # remainder stays "Additive"

    out["add"] = add
    out["pert_same_dir"] = same
    out["label"] = pd.Categorical(label, categories=CLASSES)
    return out


def count_interactions(df: pd.DataFrame, thresholds: Thresholds,
                       error_col: str = "error") -> dict:
    """Headline count: |error > upper| + |error < lower| (Rmd line 551)."""
    e = df[error_col].to_numpy(float)
    n_up = int((e > thresholds.upper).sum())
    n_lo = int((e < thresholds.lower).sum())
    return {
        "n_above_upper": n_up,
        "n_below_lower": n_lo,
        "n_interactions": n_up + n_lo,
        "n_total": int(len(df)),
        "fraction": (n_up + n_lo) / len(df) if len(df) else float("nan"),
    }


def class_counts(labelled: pd.DataFrame) -> pd.DataFrame:
    """Counts for all five classes, including zeros."""
    c = labelled["label"].value_counts().reindex(CLASSES, fill_value=0)
    return pd.DataFrame({"label": CLASSES, "n": c.to_numpy(),
                         "frac": c.to_numpy() / max(len(labelled), 1)})
