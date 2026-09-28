"""Split taxonomy (Stage 2.14).

A split is part of the scientific claim, not an implementation detail.
Splits are named explicitly and never collapsed to a generic "train/test".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Sequence


class SplitType(str, Enum):
    IID = "IID"
    UNSEEN_SINGLE = "unseen-single"
    UNSEEN_COMBINATION = "unseen-combination"
    UNSEEN_CONTEXT = "unseen-context"
    CROSS_CONTEXT = "cross-context"
    TEMPORAL = "temporal"


class SeenLevel(str, Enum):
    """For combinatorial splits: how many constituents were seen in training."""
    SEEN0 = "seen0"
    SEEN1 = "seen1"
    SEEN2 = "seen2"


@dataclass
class SplitSpec:
    """Fully-qualified split description, carried with every result."""
    kind: SplitType
    name: str                       # e.g. "ahlmann_eltze_62_holdout_doubles"
    source: str                     # provenance: paper / repo / generated
    seed: Optional[int] = None
    fold: Optional[str] = None
    n_train_perturbations: Optional[int] = None
    n_test_perturbations: Optional[int] = None
    seen_level: Optional[SeenLevel] = None
    gene_selection: Optional[str] = None   # e.g. "expression rank <= 1000"
    notes: dict = field(default_factory=dict)

    def key(self) -> str:
        bits = [self.kind.value, self.name]
        if self.seed is not None:
            bits.append(f"seed{self.seed}")
        if self.fold:
            bits.append(str(self.fold))
        if self.seen_level:
            bits.append(self.seen_level.value)
        return "|".join(bits)


# Known splits in this project, kept distinct on purpose (see
# stage1/norman/split_reconciliation.md). Never merge these.
AHLMANN_ELTZE_DOUBLE = SplitSpec(
    kind=SplitType.UNSEEN_COMBINATION,
    name="ahlmann_eltze_double_perturbation",
    source="linear_perturbation_prediction-Paper + Zenodo 14832393",
    n_test_perturbations=62,
    gene_selection="expression rank <= 1000",
    notes={"seeds": 5, "train": "all singles + half of 124 doubles"},
)

SCDFM_HOLDOUT = SplitSpec(
    kind=SplitType.UNSEEN_COMBINATION,
    name="scdfm_holdout",
    source="scDFM Google Drive (NOT DOWNLOADED)",
    notes={"folds": 4, "combos_per_fold": 15,
           "gene_ids": "positional 0-999 -- NOT alignable to symbols"},
)

SCDFM_ADDITIVE = SplitSpec(
    kind=SplitType.UNSEEN_COMBINATION,
    name="scdfm_additive",
    source="scDFM Google Drive (NOT DOWNLOADED)",
    notes={"folds": 4, "combos_per_fold": 37,
           "gene_ids": "positional 0-999 -- NOT alignable to symbols"},
)


def assert_same_split(a: SplitSpec, b: SplitSpec) -> None:
    """Refuse to compare results computed under different splits."""
    if a.key() != b.key():
        raise ValueError(
            f"refusing to compare across different splits: {a.key()!r} vs {b.key()!r}. "
            "Splits are part of the result; reconcile them explicitly first."
        )
