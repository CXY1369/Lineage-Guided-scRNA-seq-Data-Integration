"""Test metric variance, whitening, and progress projection."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import polygamma

from lgi.errors import EstimationError
from lgi.progress import (
    metric_variance,
    pooled_variance,
    project_s,
    squeeze_variance,
    trigamma_inverse,
    whiten,
)


def test_project_s_whitens_rows_and_rejects_degenerate_direction() -> None:
    """Check F1 projection and the degenerate direction error (U1.1, F1)."""
    Z = np.array([[0.5, 2.0], [1.0, 1.0]])
    b0 = np.array([0.0, 0.0])
    b1 = np.array([1.0, 2.0])
    var = np.array([1.0, 4.0])

    result = project_s(whiten(Z, var), whiten(b0, var), whiten(b1, var))

    assert result.shape == (2,)
    assert result[0] == pytest.approx(0.75)
    with pytest.raises(EstimationError, match="degenerate") as error:
        project_s(Z, b0, b0)
    assert error.value.reason == "degenerate_direction"


def test_pooled_variance_uses_residual_degrees_of_freedom() -> None:
    """Check pooled within-group variance and singleton handling (U1.2)."""
    # Group a gives SS=(2, 2), group b gives SS=(2, 2), so pooled=(4, 4)/2=(2, 2);
    # singleton group c contributes no sum of squares or residual degrees of freedom.
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 8.0], [7.0, 10.0], [20.0, 30.0]])
    groups = np.array(["a", "a", "b", "b", "c"])

    pooled, df = pooled_variance(X, groups)

    np.testing.assert_allclose(pooled, [2.0, 2.0])
    assert df == 2.0
    with pytest.raises(EstimationError, match="df") as error:
        pooled_variance(X, np.array(["a", "b", "c", "d", "e"]))
    assert error.value.reason == "too_few_df"


def test_trigamma_inverse_matches_special_function_and_edges() -> None:
    """Check the limma inverse and both specified edge rules (U1.3)."""
    values = np.array([1e-3, 0.1, 0.7, 1.0, 10.0, 1e3])
    inverse = trigamma_inverse(values)

    np.testing.assert_allclose(polygamma(1, inverse), values, rtol=1e-8)
    assert trigamma_inverse(np.array([2e7]))[0] == 1 / np.sqrt(2e7)
    assert trigamma_inverse(np.array([1e-7]))[0] == 1 / 1e-7
    with pytest.raises(ValueError, match="positive"):
        trigamma_inverse(np.array([0.0]))


def test_squeeze_variance_matches_fixed_values_and_rejects_bad_inputs() -> None:
    """Check F3, F3b, F3c, F3d, and variance validation (U1.4)."""
    var, d0, s0_sq = squeeze_variance(np.ones(5), 4.0)
    np.testing.assert_allclose(var, 1.0, atol=1e-12, rtol=0)
    assert np.isinf(d0)
    assert s0_sq == pytest.approx(1.0, abs=1e-12)

    var_d, d0_d, s0_d = squeeze_variance(np.array([0.5, 1.0, 2.0, 1.5, 0.75]), 4.0)
    np.testing.assert_allclose(var_d, 1.15, atol=1e-12, rtol=0)
    assert np.isinf(d0_d)
    assert s0_d == pytest.approx(1.15, abs=1e-12)

    s2 = np.array([0.5, 1.0, 1.5, 2.0, 4.0, 0.25])
    var_b, d0_b, s0_b = squeeze_variance(s2, 4.0)
    np.testing.assert_allclose(
        var_b,
        [
            0.940480337435,
            1.1262074267,
            1.31193451596,
            1.49766160522,
            2.24056996227,
            0.847616792804,
        ],
        rtol=1e-9,
    )
    assert d0_b == pytest.approx(6.76848836617, rel=1e-9, abs=0)
    assert s0_b == pytest.approx(1.20079272248, rel=1e-9, abs=0)

    scaled, _, _ = squeeze_variance(3.0 * s2, 4.0)
    np.testing.assert_allclose(scaled, 3.0 * var_b, atol=1e-12, rtol=0)
    with pytest.raises(EstimationError, match="nonpositive") as error:
        squeeze_variance(np.array([1.0, 1.0, 0.0]), 4.0)
    assert error.value.reason == "nonpositive_variance"
    for invalid in (np.array([1.0, np.nan, 2.0]), np.array([1.0, np.inf, 2.0])):
        with pytest.raises(EstimationError) as error:
            squeeze_variance(invalid, 4.0)
        assert error.value.reason == "nonpositive_variance"
    with pytest.raises(ValueError, match="at least 3"):
        squeeze_variance(np.array([1.0, 1.0]), 4.0)


def test_metric_variance_selects_metrics_and_composes_shrinkage() -> None:
    """Check all metric kinds, metadata, and shrinkage composition (U1.5)."""
    X = np.array([[1.0, 2.0, 4.0], [2.0, 4.0, 6.0], [4.0, 5.0, 10.0], [8.0, 9.0, 16.0]])
    groups = np.array(["a", "a", "b", "b"])
    pooled, df = pooled_variance(X, groups)

    euclid = metric_variance(X, None, "euclid")
    np.testing.assert_array_equal(euclid.var, np.ones(3))
    assert euclid.pooled is None
    zscore = metric_variance(X, None, "zscore")
    np.testing.assert_allclose(zscore.var, X.var(axis=0, ddof=1))
    assert euclid.df is None
    assert euclid.d0 is None
    assert euclid.s0_sq is None
    assert zscore.pooled is None
    assert zscore.df is None
    assert zscore.d0 is None
    assert zscore.s0_sq is None
    noise = metric_variance(X, groups, "noise", shrink=False)
    np.testing.assert_allclose(noise.var, pooled)
    assert noise.df == df
    assert noise.d0 is None
    assert noise.s0_sq is None

    shrunk = metric_variance(X, groups, "noise", shrink=True)
    expected_var, expected_d0, expected_s0 = squeeze_variance(pooled, df)
    np.testing.assert_array_equal(shrunk.pooled, pooled)
    np.testing.assert_array_equal(shrunk.var, expected_var)
    assert shrunk.d0 == expected_d0
    assert shrunk.s0_sq == expected_s0
    assert not np.array_equal(shrunk.var, shrunk.pooled)

    composition_X = np.array([[0.0], [1.0], [0.0], [3.0], [10.0]]) * np.array(
        [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
    )
    composition_groups = np.array(["a", "a", "b", "b", "b"])
    composition = metric_variance(composition_X, composition_groups, "noise", shrink=True)
    composition_var, composition_d0, composition_s0 = squeeze_variance(
        composition.pooled, composition.df
    )
    assert composition.df == 3.0
    assert np.isfinite(composition.d0)
    np.testing.assert_array_equal(composition.var, composition_var)
    assert composition.d0 == composition_d0
    assert composition.s0_sq == composition_s0
    assert not np.array_equal(composition.var, composition.pooled)

    constant = np.column_stack([X[:, 0], np.ones(4)])
    with pytest.raises(EstimationError, match="nonpositive") as error:
        metric_variance(constant, groups, "noise", shrink=False)
    assert error.value.reason == "nonpositive_variance"


def test_whiten_divides_by_standard_deviation() -> None:
    """Check exact whitening and nonpositive variance handling (U1.6)."""
    X = np.array([[2.0, 6.0], [4.0, 8.0]])

    np.testing.assert_array_equal(whiten(X, np.array([1.0, 4.0])), [[2.0, 3.0], [4.0, 4.0]])
    with pytest.raises(EstimationError, match="nonpositive") as error:
        whiten(X, np.array([1.0, 0.0]))
    assert error.value.reason == "nonpositive_variance"
    for invalid in (np.array([1.0, np.nan]), np.array([1.0, np.inf])):
        with pytest.raises(EstimationError) as error:
            whiten(X, invalid)
        assert error.value.reason == "nonpositive_variance"
