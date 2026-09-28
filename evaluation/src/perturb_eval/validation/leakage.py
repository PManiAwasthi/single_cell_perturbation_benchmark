"""Automated leakage assertions (Stage 2.13).

Visual inspection is not a test. Every check returns a structured verdict and
`run_all_leakage_checks` raises on any failure when `strict=True`.
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd


def _ok(name, passed, detail, **extra):
    return dict(check=name, passed=bool(passed), detail=detail, **extra)


def check_perturbation_leakage(train: pd.DataFrame, test: pd.DataFrame,
                               col: str = "perturbation") -> dict:
    a, b = set(train[col].unique()), set(test[col].unique())
    inter = a & b
    return _ok("perturbation_leakage", len(inter) == 0,
               f"{len(inter)} perturbations appear in both train and test",
               overlap=sorted(map(str, list(inter)[:20])), n_overlap=len(inter))


def check_combination_constituent_leakage(train: pd.DataFrame, test: pd.DataFrame,
                                          col: str = "perturbation", sep: str = "+") -> dict:
    """seen0/seen1/seen2 accounting for combination splits.

    Constituent overlap is NOT necessarily leakage -- seen1/seen2 are legitimate
    designs -- but it MUST be declared, so this reports the breakdown rather
    than passing silently.
    """
    def parts(p):
        return {x for x in str(p).split(sep) if x not in ("ctrl", "control")}
    seen = set().union(*[parts(p) for p in train[col].unique()]) if len(train) else set()
    counts = {"seen0": 0, "seen1": 0, "seen2": 0}
    for p in test[col].unique():
        pp = parts(p)
        if len(pp) != 2:
            continue
        counts[f"seen{len(pp & seen)}"] += 1
    return _ok("combination_constituent_overlap", True,
               "informational: seen-level breakdown must be declared in the report",
               **counts)


def check_gene_leakage(train: pd.DataFrame, test: pd.DataFrame,
                       col: str = "gene", expect_shared: bool = True) -> dict:
    a, b = set(train[col].unique()), set(test[col].unique())
    shared = a & b
    if expect_shared:
        return _ok("gene_space_consistency", len(shared) == len(b),
                   f"{len(b) - len(shared)} test genes absent from train gene space",
                   n_test_genes=len(b), n_shared=len(shared))
    return _ok("gene_leakage", len(shared) == 0, f"{len(shared)} genes shared")


def check_control_leakage(df: pd.DataFrame, pert_col: str = "perturbation",
                          control_labels: Sequence[str] = ("ctrl", "control")) -> dict:
    bad = df[df[pert_col].astype(str).str.lower().isin([c.lower() for c in control_labels])]
    return _ok("control_in_test", len(bad) == 0,
               f"{len(bad)} rows in the evaluated set are pure controls", n_rows=len(bad))


def check_normalization_leakage(train: pd.DataFrame, test: pd.DataFrame,
                                value_col: str = "observation",
                                tol: float = 1e-9) -> dict:
    """Heuristic: identical global mean/sd suggests joint normalisation.

    Normalising train and test together leaks test statistics into training.
    """
    m1, s1 = train[value_col].mean(), train[value_col].std()
    m2, s2 = test[value_col].mean(), test[value_col].std()
    suspicious = abs(m1 - m2) < tol and abs(s1 - s2) < tol
    return _ok("normalization_leakage", not suspicious,
               "train/test moments identical to machine precision -- likely joint normalisation"
               if suspicious else "train/test moments differ as expected",
               train_mean=float(m1), test_mean=float(m2))


def check_duplicate_rows(df: pd.DataFrame,
                         keys: Sequence[str] = ("model", "split", "perturbation", "gene")) -> dict:
    keys = [k for k in keys if k in df.columns]
    n = int(df.duplicated(subset=keys).sum())
    return _ok("duplicate_rows", n == 0, f"{n} duplicated rows on {keys}", n_duplicates=n)


def check_metadata_leakage(df: pd.DataFrame, target_col: str = "obs_delta",
                           metadata_cols: Optional[Iterable[str]] = None,
                           r_threshold: float = 0.99) -> dict:
    """Flag metadata columns almost perfectly predictive of the target."""
    metadata_cols = [c for c in (metadata_cols or []) if c in df.columns]
    hits = []
    for c in metadata_cols:
        if not np.issubdtype(df[c].dtype, np.number):
            continue
        v = df[[c, target_col]].dropna()
        if len(v) < 10 or v[c].nunique() < 2:
            continue
        r = abs(np.corrcoef(v[c], v[target_col])[0, 1])
        if np.isfinite(r) and r > r_threshold:
            hits.append((c, float(r)))
    return _ok("metadata_leakage", len(hits) == 0,
               f"{len(hits)} metadata columns near-perfectly correlated with the target",
               hits=hits)


def check_split_integrity(spec, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """The declared split kind must match what the tables actually look like."""
    from ..splits.taxonomy import SplitType
    a, b = set(train["perturbation"].unique()), set(test["perturbation"].unique())
    ov = len(a & b)
    if spec.kind in (SplitType.UNSEEN_SINGLE, SplitType.UNSEEN_COMBINATION):
        return _ok("split_integrity", ov == 0,
                   f"declared {spec.kind.value} but {ov} perturbations overlap", n_overlap=ov)
    if spec.kind == SplitType.IID:
        return _ok("split_integrity", True, "IID split: overlap expected", n_overlap=ov)
    return _ok("split_integrity", True, f"no assertion defined for {spec.kind.value}")


def run_all_leakage_checks(train: pd.DataFrame, test: pd.DataFrame, *,
                           spec=None, strict: bool = True,
                           metadata_cols: Optional[Iterable[str]] = None) -> pd.DataFrame:
    checks = [
        check_perturbation_leakage(train, test),
        check_combination_constituent_leakage(train, test),
        check_gene_leakage(train, test),
        check_control_leakage(test),
        check_normalization_leakage(train, test),
        check_duplicate_rows(test),
        check_metadata_leakage(test, metadata_cols=metadata_cols),
    ]
    if spec is not None:
        checks.append(check_split_integrity(spec, train, test))
    out = pd.DataFrame(checks)
    if strict:
        failed = out[~out["passed"] & (out["check"] != "combination_constituent_overlap")]
        if len(failed):
            raise AssertionError("leakage checks failed:\n" +
                                 failed[["check", "detail"]].to_string(index=False))
    return out
