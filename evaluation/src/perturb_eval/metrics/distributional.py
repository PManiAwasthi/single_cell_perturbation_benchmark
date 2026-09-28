"""Distributional metrics (Stage 2.9).

Deliberate choices:

* Wasserstein is **not** a primary metric. Phase 7 established documented
  high-dimensional failure modes (it can DECREASE as a predicted distribution
  becomes more concentrated). It is provided only behind an explicit flag and
  always emits a warning.
* Every estimator refuses to produce a number when the sample size is too small
  and returns NOT_ESTIMABLE instead. A misleading number is worse than a gap.
"""
from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
from scipy import linalg

NOT_ESTIMABLE = float("nan")

# Minimum cells per condition for each estimator. Conservative on purpose.
MIN_CELLS = {"mmd2": 25, "e_distance": 25, "frechet": 50}


class NotEstimable(dict):
    """Result carrying an explicit reason instead of a number."""
    def __init__(self, metric: str, reason: str, n: int, required: int):
        super().__init__(metric=metric, value=NOT_ESTIMABLE, estimable=False,
                         reason=reason, n_cells=n, required=required)


def _check(X, Y, metric):
    n, m = len(X), len(Y)
    need = MIN_CELLS[metric]
    if n < need or m < need:
        return NotEstimable(metric, f"need >= {need} cells per condition, got {n} and {m}",
                            min(n, m), need)
    return None


def _median_heuristic(X: np.ndarray, Y: np.ndarray, cap: int = 500) -> float:
    Z = np.vstack([X[:cap], Y[:cap]])
    d = np.sqrt(np.maximum(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1), 0))
    med = np.median(d[np.triu_indices_from(d, k=1)])
    return float(med) if med > 0 else 1.0


def mmd2_rbf(X: np.ndarray, Y: np.ndarray, sigma: Optional[float] = None,
             unbiased: bool = True) -> dict:
    """Squared MMD with an RBF kernel. Bandwidth via median heuristic if unset."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    bad = _check(X, Y, "mmd2")
    if bad:
        return bad
    if sigma is None:
        sigma = _median_heuristic(X, Y)
    g = 1.0 / (2.0 * sigma ** 2)

    def K(A, B):
        d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
        return np.exp(-g * d2)

    Kxx, Kyy, Kxy = K(X, X), K(Y, Y), K(X, Y)
    n, m = len(X), len(Y)
    if unbiased:
        np.fill_diagonal(Kxx, 0.0)
        np.fill_diagonal(Kyy, 0.0)
        val = Kxx.sum() / (n * (n - 1)) + Kyy.sum() / (m * (m - 1)) - 2 * Kxy.mean()
    else:
        val = Kxx.mean() + Kyy.mean() - 2 * Kxy.mean()
    return dict(metric="mmd2", value=float(val), estimable=True,
                sigma=float(sigma), unbiased=unbiased, n_cells=min(n, m))


def energy_distance(X: np.ndarray, Y: np.ndarray) -> dict:
    """E-distance: 2*E||X-Y|| - E||X-X'|| - E||Y-Y'||."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    bad = _check(X, Y, "e_distance")
    if bad:
        return bad

    def pd_(A, B):
        return np.sqrt(np.maximum(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1), 0))

    xy = pd_(X, Y).mean()
    xx = pd_(X, X).mean()
    yy = pd_(Y, Y).mean()
    return dict(metric="e_distance", value=float(2 * xy - xx - yy), estimable=True,
                n_cells=min(len(X), len(Y)))


def local_e_distance(X: np.ndarray, Y: np.ndarray, k: int = 25) -> dict:
    """Locally-weighted E-distance.

    Motivated by the 2026 finding that plain E-distance can miss subtle
    disruption of gene-gene structure. Restricts each expectation to k nearest
    neighbours, making it sensitive to local geometry rather than only to the
    global cloud.
    """
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    bad = _check(X, Y, "e_distance")
    if bad:
        return bad
    k = int(min(k, len(X) - 1, len(Y) - 1))
    if k < 2:
        return NotEstimable("local_e_distance", "k<2 after clipping", min(len(X), len(Y)), 25)

    def knn_mean(A, B):
        d = np.sqrt(np.maximum(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1), 0))
        d.sort(axis=1)
        return d[:, :k].mean()

    xy = 0.5 * (knn_mean(X, Y) + knn_mean(Y, X))
    xx, yy = knn_mean(X, X), knn_mean(Y, Y)
    return dict(metric="local_e_distance", value=float(2 * xy - xx - yy), estimable=True,
                k=k, n_cells=min(len(X), len(Y)))


def frechet_distance(X: np.ndarray, Y: np.ndarray, eps: float = 1e-6) -> dict:
    """Frechet distance between Gaussian summaries (the scFID construction).

    Whatever embedding is used must be recorded by the caller: the number is
    only interpretable relative to that space.
    """
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    bad = _check(X, Y, "frechet")
    if bad:
        return bad
    mu1, mu2 = X.mean(0), Y.mean(0)
    s1 = np.cov(X, rowvar=False) + eps * np.eye(X.shape[1])
    s2 = np.cov(Y, rowvar=False) + eps * np.eye(Y.shape[1])
    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    val = float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))
    return dict(metric="frechet", value=val, estimable=True, n_cells=min(len(X), len(Y)))


def wasserstein_1d(X: np.ndarray, Y: np.ndarray, allow: bool = False) -> dict:
    """Per-feature 1-D Wasserstein, aggregated. NOT a primary metric.

    Refuses to run unless `allow=True`, and warns when it does.
    """
    if not allow:
        return NotEstimable("wasserstein", "disabled by policy: documented high-dimensional "
                            "failure modes (can decrease under concentration). "
                            "Pass allow=True to override.", len(X), 0)
    warnings.warn("Wasserstein is not a primary metric in this harness; "
                  "report E-distance/MMD2 alongside it.", RuntimeWarning)
    from scipy.stats import wasserstein_distance
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    vals = [wasserstein_distance(X[:, j], Y[:, j]) for j in range(X.shape[1])]
    return dict(metric="wasserstein_1d_mean", value=float(np.mean(vals)),
                estimable=True, n_cells=min(len(X), len(Y)), primary=False)
