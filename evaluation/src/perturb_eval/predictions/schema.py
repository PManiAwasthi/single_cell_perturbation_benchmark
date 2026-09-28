"""Standard prediction format (Stage 2.1).

Long-format table. One row = one (perturbation, gene) observation for one model
under one split. Nothing is coerced: if a model cannot supply a field, it stays
NA and is reported as unavailable rather than imputed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd

REQUIRED = [
    "dataset",       # e.g. "norman"
    "model",         # e.g. "scDFM", "additive", "no_change"
    "split",         # SplitType value
    "cell_context",  # e.g. "K562"; may be a constant
    "perturbation",  # condition label, e.g. "AHR+FEV"
    "gene",          # gene identifier -- MUST be a stable symbol/ID, not a position
    "prediction",    # predicted value (expression or delta -- see `value_space`)
    "observation",   # observed value, same space as prediction
]

OPTIONAL = [
    "control",         # matched control value for this gene/context
    "perturbation_A",  # combination decomposition
    "perturbation_B",
    "combination_id",
    "seed",
    "fold",
]

VALUE_SPACES = {"expression", "delta"}


class SchemaError(ValueError):
    pass


@dataclass
class PredictionSet:
    """Validated container for one model's predictions on one split."""

    table: pd.DataFrame
    value_space: str = "expression"
    gene_id_kind: str = "symbol"   # "symbol" | "ensembl" | "position"
    notes: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    # ------------------------------------------------------------------ checks
    def validate(self) -> "PredictionSet":
        df = self.table
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            raise SchemaError(f"missing required columns: {missing}")
        if self.value_space not in VALUE_SPACES:
            raise SchemaError(f"value_space must be one of {VALUE_SPACES}")

        if self.gene_id_kind == "position":
            # Guard against the scDFM failure mode: integer positional gene IDs
            # cannot be aligned to any other dataset's gene space.
            raise SchemaError(
                "gene_id_kind='position' is not usable for cross-dataset evaluation. "
                "Positional gene indices carry no identity. Resolve the mapping to "
                "symbols/Ensembl IDs first, or mark this artifact unavailable."
            )

        for c in ("prediction", "observation"):
            if not np.issubdtype(df[c].dtype, np.number):
                raise SchemaError(f"column '{c}' must be numeric")

        dup = df.duplicated(subset=["model", "split", "cell_context", "perturbation", "gene"])
        if dup.any():
            raise SchemaError(f"{int(dup.sum())} duplicated (model,split,context,perturbation,gene) rows")
        return self

    # --------------------------------------------------------------- accessors
    @property
    def genes(self) -> np.ndarray:
        return self.table["gene"].unique()

    @property
    def perturbations(self) -> np.ndarray:
        return self.table["perturbation"].unique()

    def has(self, column: str) -> bool:
        """Field availability -- never silently imputed."""
        return column in self.table.columns and self.table[column].notna().any()

    def delta(self) -> pd.DataFrame:
        """Return a table with `pred_delta`/`obs_delta`.

        If value_space == 'delta' the columns are used as-is. Otherwise a
        `control` column is required; absence is an error, not a default of 0.
        """
        df = self.table.copy()
        if self.value_space == "delta":
            df["pred_delta"] = df["prediction"]
            df["obs_delta"] = df["observation"]
            return df
        if not self.has("control"):
            raise SchemaError(
                "value_space='expression' requires a 'control' column to form deltas; "
                "none present. Refusing to assume a zero control."
            )
        df["pred_delta"] = df["prediction"] - df["control"]
        df["obs_delta"] = df["observation"] - df["control"]
        return df

    def pivot(self, value: str = "observation") -> pd.DataFrame:
        """perturbation x gene matrix."""
        return self.table.pivot_table(index="perturbation", columns="gene", values=value)


def make_prediction_set(
    df: pd.DataFrame,
    *,
    dataset: str,
    model: str,
    split: str,
    cell_context: str = "NA",
    value_space: str = "expression",
    gene_id_kind: str = "symbol",
    notes: Optional[dict] = None,
) -> PredictionSet:
    """Convenience constructor that stamps run-level constants onto a table."""
    out = df.copy()
    for k, v in dict(dataset=dataset, model=model, split=split, cell_context=cell_context).items():
        out[k] = v
    cols = [c for c in REQUIRED + OPTIONAL if c in out.columns]
    return PredictionSet(out[cols], value_space=value_space,
                         gene_id_kind=gene_id_kind, notes=notes or {})
