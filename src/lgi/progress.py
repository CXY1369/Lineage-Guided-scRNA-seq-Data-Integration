"""Estimate metric variances and project cells onto a whitened segment.

Inputs
------
Expression matrices and group labels.

Outputs
-------
Metric variances, whitened matrices, and segment progress values.

Design references
-----------------
v0.5 §3A.1, §3A.4 and task spec 0b1 T1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.special import digamma, polygamma

from lgi.errors import EstimationError

MetricKind = Literal["noise", "euclid", "zscore"]


@dataclass(frozen=True)
class VarianceEstimate:
    """Store the variance used for whitening and optional noise-model metadata."""

    var: np.ndarray
    pooled: np.ndarray | None
    df: float | None
    d0: float | None
    s0_sq: float | None


def _as_matrix(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} has shape {array.shape}, expected a 2-D array")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} has non-finite values: shape {array.shape}")
    return array


def _as_vector(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} has shape {array.shape}, expected a 1-D array")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} has non-finite values: shape {array.shape}")
    return array


def _as_vector_shape(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} has shape {array.shape}, expected a 1-D array")
    return array


def _as_points(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim not in (1, 2):
        raise ValueError(f"{name} has shape {array.shape}, expected a 1-D or 2-D array")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} has non-finite values: shape {array.shape}")
    return array


def _require_positive_variance(var: np.ndarray, name: str) -> None:
    invalid = ~np.isfinite(var) | (var <= 0)
    if np.any(invalid):
        raise EstimationError(
            "nonpositive_variance",
            f"{name} has {int(np.count_nonzero(invalid))} nonpositive or non-finite genes",
        )


def pooled_variance(X: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute pooled within-group gene variances.

    Parameters
    ----------
    X : numpy.ndarray
        Expression matrix with cells in rows and genes in columns.
    groups : numpy.ndarray
        One hashable group label per cell.

    Returns
    -------
    tuple[numpy.ndarray, float]
        Pooled gene variances and residual degrees of freedom.

    Raises
    ------
    ValueError
        If the matrix, labels, or their lengths have invalid shapes or values.
    EstimationError
        If the residual degrees of freedom are less than one.

    Notes
    -----
    Design ref: task spec 0b1 T1.1. Singleton groups contribute no residual sum of
    squares or degrees of freedom.
    """
    matrix = _as_matrix(X, "X")
    labels = np.asarray(groups)
    if labels.ndim != 1 or labels.shape[0] != matrix.shape[0]:
        raise ValueError(f"X shape {matrix.shape} and groups shape {labels.shape} do not match")
    distinct = list(dict.fromkeys(labels.tolist()))
    df = matrix.shape[0] - len(distinct)
    if df < 1:
        raise EstimationError(
            "too_few_df",
            f"pooled variance has residual df {df}, need >= 1 for X shape {matrix.shape}",
        )
    numerator = np.zeros(matrix.shape[1], dtype=np.float64)
    for label in distinct:
        group = matrix[labels == label]
        centered = group - group.mean(axis=0)
        numerator += np.sum(centered * centered, axis=0)
    return numerator / df, float(df)


def trigamma_inverse(y: np.ndarray) -> np.ndarray:
    """Invert the trigamma function element-wise with limma's Newton iteration.

    Parameters
    ----------
    y : numpy.ndarray
        Positive finite trigamma values.

    Returns
    -------
    numpy.ndarray
        Values whose trigamma is approximately ``y``.

    Raises
    ------
    ValueError
        If any input is non-finite or not strictly positive.
    EstimationError
        If the Newton iteration does not converge after 50 updates.

    Notes
    -----
    Design ref: task spec 0b1 T1.1. The input and iteration-limit behavior follows the
    specification's stated deviations from limma.
    """
    values = np.asarray(y, dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError(f"trigamma inverse requires finite positive y, got {values}")
    result = np.empty_like(values)
    high = values > 1e7
    low = values < 1e-6
    result[high] = 1 / np.sqrt(values[high])
    result[low] = 1 / values[low]
    middle = ~(high | low)
    if not np.any(middle):
        return result
    target = values[middle]
    current = 0.5 + 1 / target
    for _ in range(50):
        tri = polygamma(1, current)
        dif = tri * (1 - tri / target) / polygamma(2, current)
        current += dif
        if np.max(-dif / current) < 1e-8:
            result[middle] = current
            return result
    raise EstimationError("no_convergence", f"trigamma inverse did not converge for y {values}")


def squeeze_variance(s2: np.ndarray, df: float) -> tuple[np.ndarray, float, float]:
    """Apply equal-degrees-of-freedom empirical-Bayes variance shrinkage.

    Parameters
    ----------
    s2 : numpy.ndarray
        Positive finite gene-wise variances.
    df : float
        Common positive finite residual degrees of freedom.

    Returns
    -------
    tuple[numpy.ndarray, float, float]
        Shrunk variances, prior degrees of freedom, and prior variance.

    Raises
    ------
    ValueError
        If fewer than three variances are supplied or ``df`` is invalid.
    EstimationError
        If a variance is nonpositive or non-finite, or the trigamma inversion does not
        converge.

    Notes
    -----
    Design ref: task spec 0b1 T1.1. This is the equal-df legacy limma ``fitFDist`` path;
    the infinite-prior branch uses the arithmetic mean of ``s2``.
    """
    variances = _as_vector_shape(s2, "s2")
    if variances.size < 3:
        raise ValueError(f"s2 has shape {variances.shape}, need at least 3 values")
    df_array = np.asarray(df, dtype=np.float64)
    if df_array.ndim != 0 or not np.isfinite(df_array) or float(df_array) <= 0:
        raise ValueError(f"df must be finite and > 0, got {df}")
    _require_positive_variance(variances, "s2")
    degrees = float(df_array)
    e = np.log(variances) - digamma(degrees / 2) + np.log(degrees / 2)
    evar = float(np.var(e, ddof=1) - polygamma(1, degrees / 2))
    if evar > 0:
        d0 = float(2 * trigamma_inverse(np.array([evar]))[0])
        s0_sq = float(np.exp(np.mean(e) + digamma(d0 / 2) - np.log(d0 / 2)))
        shrunk = (d0 * s0_sq + degrees * variances) / (d0 + degrees)
    else:
        d0 = float("inf")
        s0_sq = float(np.mean(variances))
        shrunk = np.full_like(variances, s0_sq)
    return shrunk, d0, s0_sq


def metric_variance(
    X: np.ndarray, groups: np.ndarray | None, kind: MetricKind, *, shrink: bool = True
) -> VarianceEstimate:
    """Estimate the gene-wise variance for one progress metric.

    Parameters
    ----------
    X : numpy.ndarray
        Expression matrix with cells in rows and genes in columns.
    groups : numpy.ndarray | None
        Group labels required only by the ``"noise"`` metric.
    kind : {"noise", "euclid", "zscore"}
        Variance metric to compute.
    shrink : bool, default=True
        Apply empirical-Bayes shrinkage for the noise metric.

    Returns
    -------
    VarianceEstimate
        Variance and the metadata used to compute it.

    Raises
    ------
    ValueError
        If ``kind`` or an input shape is invalid, or noise groups are missing.
    EstimationError
        If the data have insufficient cells, degrees of freedom, or positive variance.

    Notes
    -----
    Design ref: v0.5 §3A.4 and task spec 0b1 T1.1. Shrinkage affects only the noise
    metric; Euclidean and z-score metrics ignore ``groups``.
    """
    matrix = _as_matrix(X, "X")
    if kind == "noise":
        if groups is None:
            raise ValueError("groups is required for the noise metric")
        pooled, degrees = pooled_variance(matrix, groups)
        if shrink:
            var, d0, s0_sq = squeeze_variance(pooled, degrees)
            return VarianceEstimate(var, pooled, degrees, d0, s0_sq)
        _require_positive_variance(pooled, "pooled variance")
        return VarianceEstimate(pooled, pooled, degrees, None, None)
    if kind == "euclid":
        return VarianceEstimate(np.ones(matrix.shape[1]), None, None, None, None)
    if kind == "zscore":
        if matrix.shape[0] < 2:
            raise EstimationError(
                "too_few_cells", f"X has {matrix.shape[0]} cells, need >= 2 for zscore"
            )
        var = matrix.var(axis=0, ddof=1)
        _require_positive_variance(var, "zscore variance")
        return VarianceEstimate(var, None, None, None, None)
    raise ValueError(f"unknown metric kind: {kind!r}")


def whiten(X: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Divide expression values by the square root of gene-wise variance.

    Parameters
    ----------
    X : numpy.ndarray
        One vector or a matrix of expression values.
    var : numpy.ndarray
        One positive finite variance per gene.

    Returns
    -------
    numpy.ndarray
        ``X / sqrt(var)``.

    Raises
    ------
    ValueError
        If input dimensions or the gene dimension do not match.
    EstimationError
        If a variance is nonpositive or non-finite.

    Notes
    -----
    Design ref: task spec 0b1 T1.1. The same function is used for matrices and endpoint
    vectors before projection.
    """
    values = _as_points(X, "X")
    variances = _as_vector_shape(var, "var")
    if values.shape[-1] != variances.shape[0]:
        raise ValueError(f"X shape {values.shape} and var shape {variances.shape} do not match")
    _require_positive_variance(variances, "var")
    return values / np.sqrt(variances)


def project_s(Z: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> np.ndarray | float:
    """Project points onto the directed segment from ``b0`` to ``b1``.

    Parameters
    ----------
    Z : numpy.ndarray
        One point of shape ``(G,)`` or rows of points of shape ``(n, G)``.
    b0, b1 : numpy.ndarray
        Segment endpoints in the same whitened space as ``Z``.

    Returns
    -------
    numpy.ndarray | float
        One progress value per row, or a scalar for a one-dimensional ``Z``.

    Raises
    ------
    ValueError
        If dimensions or finite-value requirements are violated.
    EstimationError
        If the endpoints define a degenerate direction.

    Notes
    -----
    Design ref: v0.5 §3A.1, §3A.4 and task spec 0b1 T1.1. All three arguments must be
    in the same whitened space. With noise variance and no shrinkage, the result is exactly
    invariant under per-gene affine transforms whose noise scales by the same factor; with
    shrinkage, exact invariance remains only for a common scalar scale.
    """
    points = _as_points(Z, "Z")
    start = _as_vector(b0, "b0")
    end = _as_vector(b1, "b1")
    if start.shape != end.shape:
        raise ValueError(f"b0 shape {start.shape} and b1 shape {end.shape} do not match")
    if points.shape[-1] != start.shape[0]:
        raise ValueError(f"Z shape {points.shape} and b0 shape {start.shape} do not match")
    direction = end - start
    denominator = float(direction @ direction)
    if denominator == 0:
        raise EstimationError(
            "degenerate_direction", f"degenerate direction: b0 and b1 are identical: {start}"
        )
    if points.ndim == 1:
        return float((points - start) @ direction / denominator)
    return (points - start) @ direction / denominator
