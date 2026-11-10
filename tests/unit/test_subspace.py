"""Test the weighted centroid subspace basis."""

from __future__ import annotations

import numpy as np
import pytest

from lgi.errors import EstimationError
from lgi.subspace import Basis, centroid_basis


def _fixture() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return the ten-row weighted-centroid fixture from the task spec."""
    rows = np.asarray(
        [
            [0, 0, 0, 0],
            [1, 0, 0, 1],
            [-1, 0, 0, -1],
            [4, 1, 0, 0],
            [4, -1, 0, 0],
            [0, 3, 1, 0],
            [0, 3, -1, 0],
            [0, 3, 0, 0],
            [0, 0, 5, 1],
            [0, 0, 5, -1],
        ],
        dtype=np.float64,
    )
    labels = np.asarray(["a"] * 3 + ["b"] * 2 + ["c"] * 3 + ["d"] * 2)
    return rows, labels, ["a", "b", "c", "d"]


def test_weighted_centroid_basis_matches_golden_values() -> None:
    """Check the weighted SVD, ratios, trace, signs, and fixed dimension (B1)."""
    Z, labels, nodes = _fixture()
    result = centroid_basis(Z, labels, nodes, rule="fixed", value=3)
    assert isinstance(result, Basis)
    assert result.trace == pytest.approx(1.6666666666666665, abs=1e-12)
    np.testing.assert_allclose(
        result.ratios,
        [26.923670129146277, 18.000000000000007, 5.776329870853728],
        atol=1e-12,
        rtol=0,
    )
    assert result.k == 3
    np.testing.assert_allclose(
        result.V,
        [
            [-0.294810058831909, 0.7960297521679912, 0.528605394292276],
            [-0.23887741509839655, -0.5970223141259933, 0.765834144571494],
            [0.9252159800648897, 0.09950371902099919, 0.3661617130907538],
            [0.0, 0.0, 0.0],
        ],
        atol=1e-12,
        rtol=0,
    )


def test_snr_dimension_selection_matches_golden_values() -> None:
    """Check SNR thresholds and the minimum-dimension floor (B2)."""
    Z, labels, nodes = _fixture()
    assert centroid_basis(Z, labels, nodes, rule="snr", value=2.0).k == 3
    assert centroid_basis(Z, labels, nodes, rule="snr", value=10.0).k == 2
    assert centroid_basis(Z, labels, nodes, rule="snr", value=20.0).k == 2


def test_fixed_dimension_above_rank_fails() -> None:
    """Check that requesting more components than the centroid rank fails (B3)."""
    Z, labels, nodes = _fixture()
    error = pytest.raises(EstimationError, centroid_basis, Z, labels, nodes, rule="fixed", value=4)
    assert error.value.reason == "collinear_centroids"


def test_projected_centroids_match_golden_values() -> None:
    """Check the two-dimensional projected centroids (B4)."""
    Z, labels, nodes = _fixture()
    result = centroid_basis(Z, labels, nodes, rule="fixed", value=2)
    projected = Z @ result.V
    centroids = np.asarray([projected[labels == node].mean(axis=0) for node in nodes])
    np.testing.assert_allclose(
        centroids,
        [
            [0.0, 0.0],
            [-1.179240235327636, 3.184119008671965],
            [-0.7166322452951897, -1.79106694237798],
            [4.626079900324449, 0.49751859510499596],
        ],
        atol=1e-12,
        rtol=0,
    )


def test_empty_nodes_are_ignored_in_order() -> None:
    """Check that an empty listed node does not alter the basis (B5)."""
    Z, labels, nodes = _fixture()
    expected = centroid_basis(Z, labels, nodes, rule="fixed", value=3)
    actual = centroid_basis(Z, labels, ["a", "b", "x", "c", "d"], rule="fixed", value=3)
    np.testing.assert_array_equal(actual.V, expected.V)
    np.testing.assert_array_equal(actual.ratios, expected.ratios)
    assert actual.k == expected.k
    assert actual.trace == expected.trace


def test_one_nonempty_node_fails() -> None:
    """Check the too-few-cells error with one non-empty node (B6)."""
    Z, labels, _ = _fixture()
    error = pytest.raises(
        EstimationError,
        centroid_basis,
        Z,
        labels,
        ["a", "x"],
        rule="fixed",
        value=2,
    )
    assert error.value.reason == "too_few_cells"


def test_dimension_rule_validation() -> None:
    """Check every invalid dimension-rule value raises ValueError (B7)."""
    Z, labels, nodes = _fixture()
    cases = [("bad", 1), ("fixed", 0), ("fixed", 1.5), ("snr", 0)]
    for rule, value in cases:
        with pytest.raises(ValueError):
            centroid_basis(Z, labels, nodes, rule=rule, value=value)


def test_non_float_Z_is_rejected() -> None:
    """Check that non-float Z arrays are rejected while float32 is accepted (B8, r2b)."""
    Z, labels, nodes = _fixture()
    with pytest.raises(ValueError, match="float"):
        centroid_basis(Z.astype(np.int64), labels, nodes, rule="fixed", value=3)
    with pytest.raises(ValueError, match="float"):
        centroid_basis(Z.astype(bool), labels, nodes, rule="fixed", value=3)
    centroid_basis(Z.astype(np.float32), labels, nodes, rule="fixed", value=3)
