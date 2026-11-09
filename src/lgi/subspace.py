"""Build weighted centroid principal-component subspaces for landmark estimation.

Inputs
------
A whitened expression matrix, cell labels, and ordered simulated node names.

Outputs
-------
An orthonormal basis of the leading weighted centroid components.

Design references
-----------------
Design v0.5 erratum E1 §E1.2 and task spec 0b2a2 T2.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real

import numpy as np

from lgi import progress
from lgi.errors import EstimationError

SUBSPACE_RULES = ("fixed", "snr")
K_MIN = 2


@dataclass(frozen=True)
class Basis:
    """Store a centroid-subspace basis and its signal-to-noise diagnostics."""

    V: np.ndarray
    k: int
    ratios: np.ndarray
    trace: float


def _validate_value(value: float) -> float:
    """Validate and return one finite real scalar for the k rule."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"value must be a finite real scalar, got {value!r}")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"value must be a finite real scalar, got {value!r}")
    return result


def centroid_basis(
    Z: np.ndarray,
    labels: np.ndarray,
    nodes: Sequence[str],
    *,
    rule: str,
    value: float,
) -> Basis:
    """Build a signed orthonormal basis from weighted cluster centroids.

    Parameters
    ----------
    Z : numpy.ndarray
        Finite whitened expression matrix with cells in rows.
    labels : numpy.ndarray
        One cell label per row of ``Z``.
    nodes : sequence[str]
        Ordered node names whose non-empty labels define the centroids.
    rule : str
        Either ``"fixed"`` for a requested integer dimension or ``"snr"`` for a
        signal-to-noise ratio cutoff.
    value : float
        Positive rule value, or a positive integer for the fixed rule.

    Returns
    -------
    Basis
        Orthonormal basis columns, selected dimension, component ratios, and trace.

    Raises
    ------
    ValueError
        If inputs or the selected dimension rule are invalid.
    EstimationError
        If too few nodes, no positive within-node variance, or too few independent
        centroid components are available.

    Notes
    -----
    Design ref: erratum E1 §E1.2 and task spec 0b2a2 T2. Centroids are weighted by
    the square root of their cell counts before the SVD; signs are made deterministic
    by the first largest-magnitude entry of each component.
    """
    input_dtype = np.asarray(Z).dtype
    if not np.issubdtype(input_dtype, np.floating):
        raise ValueError(f"Z must have a floating dtype, got {input_dtype}")
    matrix = np.asarray(Z, dtype=np.float64)
    if matrix.ndim != 2 or not np.all(np.isfinite(matrix)):
        raise ValueError(f"Z must be a finite two-dimensional array: shape {matrix.shape}")
    label_values = np.asarray(labels)
    if label_values.ndim != 1 or label_values.size != matrix.shape[0]:
        raise ValueError(
            f"labels must be one-dimensional with one entry per Z row: "
            f"shape {label_values.shape}, Z shape {matrix.shape}"
        )
    node_names = list(nodes)
    if len(node_names) != len(set(node_names)):
        raise ValueError(f"nodes must not contain duplicate names: {node_names}")
    rule_value = _validate_value(value)
    if rule not in SUBSPACE_RULES:
        raise ValueError(f"rule must be one of {SUBSPACE_RULES}, got {rule!r}")
    if rule == "fixed" and (rule_value < 1 or not rule_value.is_integer()):
        raise ValueError(f"fixed value must be a positive integer, got {value!r}")
    if rule == "snr" and rule_value <= 0:
        raise ValueError(f"snr value must be > 0, got {value!r}")

    used_nodes = [node for node in node_names if np.any(label_values == node)]
    if len(used_nodes) < 2:
        raise EstimationError("too_few_cells", f"fewer than two non-empty nodes: {used_nodes}")
    used_rows = np.isin(label_values, used_nodes)
    pooled, _ = progress.pooled_variance(matrix[used_rows], label_values[used_rows])
    trace = float(pooled.sum())
    if trace <= 0:
        raise EstimationError(
            "nonpositive_variance", f"centroid input has nonpositive trace: {trace}"
        )

    counts = np.asarray([np.count_nonzero(label_values == node) for node in used_nodes])
    centroids = np.asarray(
        [matrix[label_values == node].mean(axis=0) for node in used_nodes], dtype=np.float64
    )
    weighted_mean = np.average(centroids, axis=0, weights=counts)
    centroid_matrix = np.sqrt(counts)[:, None] * (centroids - weighted_mean)
    _, singular_values, vt = np.linalg.svd(centroid_matrix, full_matrices=False)
    rank = int(np.count_nonzero(singular_values > 1e-12 * max(1.0, singular_values[0])))
    ratios = singular_values[:rank] ** 2 / trace
    if rule == "fixed":
        k = int(rule_value)
    else:
        k = max(int(np.count_nonzero(ratios >= rule_value)), K_MIN)
    if k > rank:
        raise EstimationError(
            "collinear_centroids",
            f"requested {k} components but centroid rank is {rank}",
        )

    signed = vt[:k].copy()
    for component in signed:
        pivot = int(np.argmax(np.abs(component)))
        if component[pivot] < 0:
            component *= -1
    return Basis(signed.T, k, ratios, trace)
