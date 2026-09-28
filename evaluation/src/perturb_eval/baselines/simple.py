"""Mandatory baselines (Stage 2.2).

These are not optional garnish. The research programme exists to test whether
sophisticated models carry perturbation-specific information beyond simple
structure, so every one of these must be reported alongside any model.

All baselines take a *training* long table and produce predictions for test
perturbations, in the same long format.

Columns expected: perturbation, gene, observation, and (where noted) control.
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd


def _grid(test_perturbations: Iterable[str], genes: Iterable[str]) -> pd.DataFrame:
    p = list(test_perturbations)
    g = list(genes)
    return pd.DataFrame({"perturbation": np.repeat(p, len(g)),
                         "gene": np.tile(g, len(p))})


def no_change(test_perturbations, genes, control: pd.Series) -> pd.DataFrame:
    """Predict perturbed == control. `control` indexed by gene."""
    out = _grid(test_perturbations, genes)
    out["prediction"] = out["gene"].map(control)
    return out


def train_mean(train: pd.DataFrame, test_perturbations, genes) -> pd.DataFrame:
    """Per-gene mean observation across TRAINING perturbations.

    This is the classic 'mean baseline'. It is perturbation-blind in the sense
    that every test perturbation receives the same profile.
    """
    m = train.groupby("gene")["observation"].mean()
    out = _grid(test_perturbations, genes)
    out["prediction"] = out["gene"].map(m)
    return out


# `mean_baseline` is an alias kept for clarity in reports.
mean_baseline = train_mean


def marginal_response(train: pd.DataFrame, test_perturbations, genes,
                      control: Optional[pd.Series] = None) -> pd.DataFrame:
    """Perturbation-blind marginal-response baseline (Stage 2.2, item 6).

    Predicts each gene's MEAN DELTA across training perturbations, ignoring the
    identity of the test perturbation entirely. Every test perturbation gets the
    same delta profile.

    This is the regression analogue of CORE's gene-prior voting baseline. Under
    macro-per-gene scoring it is uninformative by construction, which is exactly
    what makes it diagnostic: any model that fails to beat it per-gene is not
    using perturbation identity.
    """
    tr = train.copy()
    if "obs_delta" in tr:
        d = tr.groupby("gene")["obs_delta"].mean()
    else:
        if control is None:
            raise ValueError("marginal_response needs obs_delta or a control series")
        tr["_d"] = tr["observation"] - tr["gene"].map(control)
        d = tr.groupby("_gene" if "_gene" in tr else "gene")["_d"].mean()
    out = _grid(test_perturbations, genes)
    out["pred_delta"] = out["gene"].map(d)
    if control is not None:
        out["prediction"] = out["pred_delta"] + out["gene"].map(control)
    return out


def additive(singles: pd.DataFrame, combos: Iterable[str],
             control: pd.Series, sep: str = "+") -> pd.DataFrame:
    """Additive baseline for combinations: AB_hat = A + B - ctrl.

    `singles` must be a long table of single-perturbation observations with
    columns perturbation/gene/observation, where the perturbation label is the
    bare gene name (not "X+ctrl").

    This is the baseline no deep model has beaten on Norman doubles. It is the
    reference against which any synergy claim must be judged.
    """
    piv = singles.pivot_table(index="perturbation", columns="gene", values="observation")
    rows = []
    for c in combos:
        parts = [p for p in str(c).split(sep) if p not in ("ctrl", "control")]
        if len(parts) != 2:
            continue
        a, b = parts
        if a not in piv.index or b not in piv.index:
            continue  # unavailable, not imputed
        genes = piv.columns
        ctrl = control.reindex(genes).to_numpy(float)
        pred = piv.loc[a].to_numpy(float) + piv.loc[b].to_numpy(float) - ctrl
        rows.append(pd.DataFrame({"perturbation": c, "gene": genes, "prediction": pred}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["perturbation", "gene", "prediction"])


def linear_model(train: pd.DataFrame, test_perturbations, genes,
                 pert_embedding: pd.DataFrame, n_components: int = 30,
                 ridge: float = 1e-3) -> pd.DataFrame:
    """Bilinear baseline in the spirit of Ahlmann-Eltze: Y ~ G W P + b.

    `pert_embedding` : rows = perturbation, columns = embedding dims, and must
    cover both train and test perturbations.

    Implemented with a ridge-regularised least squares on the perturbation side
    after PCA on the gene side. Deliberately simple: it is a baseline.
    """
    Y = train.pivot_table(index="gene", columns="perturbation", values="observation")
    genes = [g for g in genes if g in Y.index]
    Y = Y.loc[genes]
    b = Y.mean(axis=1)
    Yc = Y.sub(b, axis=0).to_numpy(float)

    # gene-side embedding G via PCA of the centred training matrix
    U, S, Vt = np.linalg.svd(Yc, full_matrices=False)
    k = min(n_components, U.shape[1])
    G = U[:, :k] * S[:k]

    P_tr = pert_embedding.reindex(Y.columns).to_numpy(float)
    ok = ~np.isnan(P_tr).any(axis=1)
    # solve  Yc ~= G W P_tr^T   ->   W = pinv(G) Yc pinv(P^T)
    W = np.linalg.pinv(G) @ Yc[:, ok] @ np.linalg.pinv(P_tr[ok].T + ridge)

    test_perturbations = [p for p in test_perturbations if p in pert_embedding.index]
    P_te = pert_embedding.reindex(test_perturbations).to_numpy(float)
    pred = G @ W @ P_te.T + b.to_numpy(float)[:, None]

    return pd.DataFrame({
        "perturbation": np.repeat(test_perturbations, len(genes)),
        "gene": np.tile(genes, len(test_perturbations)),
        "prediction": pred.T.ravel(),
    })


ALL_BASELINES = ["no_change", "train_mean", "marginal_response", "additive", "linear_model"]
