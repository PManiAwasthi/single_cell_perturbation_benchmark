"""Bootstrap confidence intervals (Stage 2.10).

The resampling unit is an explicit, required argument. Resampling cells when
the biological replicate is the perturbation is pseudoreplication and will
produce intervals that are far too narrow; this module makes that choice
visible in every result it returns.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

VALID_UNITS = {"perturbation", "gene", "cell", "combination_id", "cell_context"}


def bootstrap_ci(
    df: pd.DataFrame,
    statistic: Callable[[pd.DataFrame], float],
    *,
    unit: str,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
    stratify_by: Optional[str] = None,
) -> dict:
    """Nonparametric bootstrap over whole `unit` groups.

    Returns the point estimate, percentile CI, and -- importantly -- the unit
    that was resampled, so the interval can never be reported without it.
    """
    if unit not in VALID_UNITS:
        raise ValueError(f"unit must be one of {sorted(VALID_UNITS)}; got {unit!r}")
    if unit not in df.columns:
        raise ValueError(f"resampling unit column {unit!r} not present in the table")

    rng = np.random.default_rng(seed)
    point = float(statistic(df))

    groups = {k: np.asarray(idx) for k, idx in df.groupby(unit, observed=True).indices.items()}
    keys = np.array(list(groups.keys()), dtype=object)

    if stratify_by is not None:
        strata = df.groupby(unit, observed=True)[stratify_by].first()
        by_stratum = {s: np.array([k for k in keys if strata[k] == s], dtype=object)
                      for s in strata.unique()}

    vals = np.empty(n_boot)
    vals[:] = np.nan
    for b in range(n_boot):
        if stratify_by is None:
            pick = rng.choice(keys, size=len(keys), replace=True)
        else:
            pick = np.concatenate([rng.choice(v, size=len(v), replace=True)
                                   for v in by_stratum.values() if len(v)])
        idx = np.concatenate([groups[k] for k in pick]) if len(pick) else np.array([], int)
        if idx.size == 0:
            continue
        try:
            vals[b] = statistic(df.iloc[idx])
        except Exception:
            vals[b] = np.nan

    good = vals[np.isfinite(vals)]
    lo, hi = (np.quantile(good, [alpha / 2, 1 - alpha / 2]) if good.size >= 20
              else (np.nan, np.nan))
    return {
        "point": point,
        "ci_low": float(lo), "ci_high": float(hi),
        "alpha": alpha,
        "n_boot": int(n_boot),
        "n_boot_valid": int(good.size),
        "resampling_unit": unit,          # never omitted
        "stratified_by": stratify_by,
        "n_units": int(len(keys)),
        "seed": seed,
        "warning": ("resampling unit is 'cell' -- verify this is the true biological "
                    "replicate, otherwise this is pseudoreplication"
                    if unit == "cell" else None),
    }


def paired_bootstrap_difference(
    df_a: pd.DataFrame, df_b: pd.DataFrame,
    statistic: Callable[[pd.DataFrame], float], *, unit: str,
    n_boot: int = 1000, alpha: float = 0.05, seed: int = 0,
) -> dict:
    """CI for statistic(A) - statistic(B) resampling the SAME units in both.

    Used for on/off ablations (e.g. decomposition on vs off) where the two
    tables describe the same perturbations.
    """
    rng = np.random.default_rng(seed)
    ka = set(df_a[unit].unique()); kb = set(df_b[unit].unique())
    shared = np.array(sorted(ka & kb), dtype=object)
    if shared.size == 0:
        raise ValueError("no shared units between the two tables")
    ga = {k: np.asarray(i) for k, i in df_a.groupby(unit, observed=True).indices.items()}
    gb = {k: np.asarray(i) for k, i in df_b.groupby(unit, observed=True).indices.items()}

    point = float(statistic(df_a) - statistic(df_b))
    vals = np.empty(n_boot); vals[:] = np.nan
    for i in range(n_boot):
        pick = rng.choice(shared, size=len(shared), replace=True)
        ia = np.concatenate([ga[k] for k in pick])
        ib = np.concatenate([gb[k] for k in pick])
        try:
            vals[i] = statistic(df_a.iloc[ia]) - statistic(df_b.iloc[ib])
        except Exception:
            pass
    good = vals[np.isfinite(vals)]
    lo, hi = (np.quantile(good, [alpha / 2, 1 - alpha / 2]) if good.size >= 20
              else (np.nan, np.nan))
    return {"difference": point, "ci_low": float(lo), "ci_high": float(hi),
            "excludes_zero": bool(np.isfinite(lo) and (lo > 0 or hi < 0)),
            "resampling_unit": unit, "n_shared_units": int(shared.size),
            "n_boot_valid": int(good.size), "seed": seed}
