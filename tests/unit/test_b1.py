"""Test the Phase 1 B0, B1, B1g, and late-gene estimator rules."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from lgi.b1 import (
    borrowed_map,
    bracket_offset,
    decile_priors,
    fit_b1,
    fit_b1g,
    founder_group,
    predict_b0,
    predict_b1,
    predict_b1g,
    scale_sampling_variance,
)
from lgi.errors import DataContractError


def test_b1_recovers_noiseless_affine_data() -> None:
    """Check P1's exact affine recovery with zero frozen noise."""
    x = np.array(
        [[1.0, 2.0], [2.0, 4.0], [4.0, 8.0], [3.0, 6.0]],
        dtype=float,
    )
    z = np.array(
        [[3.0, 1.0], [5.0, 5.0], [9.0, 13.0], [7.0, 9.0]],
        dtype=float,
    )
    fit = fit_b1(
        x[:3],
        z[:3],
        np.array([True, True]),
        np.zeros(2),
        np.zeros(2),
        np.ones(3),
        np.ones(3),
        scale_eps=0.0,
    )

    np.testing.assert_allclose(predict_b1(fit, x[3:]), z[3:])


def test_scale_sampling_variance_matches_the_specification() -> None:
    """Check P1c's signal and noise-only delta-method terms."""
    result = scale_sampling_variance(
        np.array([0.10, 0.15, 10.0]),
        np.array([0.10, 0.15, 10.0]),
        np.full(3, 0.04),
        np.full(3, 0.04),
        11,
        scale_eps=0.05,
    )

    assert result[0] == pytest.approx(0.1777777778)
    assert result[1] == pytest.approx(0.1)
    expected_large = 2 * (0.04 / (10 * 10.05**2))
    assert result[2] == pytest.approx(expected_large, rel=0.01)


def test_scale_sampling_variance_zero_cases_do_not_warn() -> None:
    """Check P1d and M34's masked zero cases under warnings-as-errors."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = scale_sampling_variance(
            np.array([0.0, 1.0]),
            np.array([0.0, 1.0]),
            np.array([0.0, 0.0]),
            np.array([0.0, 0.0]),
            4,
            scale_eps=0.0,
        )
    np.testing.assert_array_equal(result, np.zeros(2))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(ValueError, match="scale_eps"):
            scale_sampling_variance(
                np.array([0.0]),
                np.array([1.0]),
                np.array([0.1]),
                np.array([0.1]),
                4,
                scale_eps=0.0,
            )


def test_b1_log_scale_uses_epsilon_including_flat_genes() -> None:
    """Check P1b's log-SD-ratio formula at a flat gene."""
    x = np.array([[0.0, 1.0], [0.0, 3.0], [0.0, 5.0]])
    z = np.array([[0.0, 2.0], [0.0, 6.0], [0.0, 10.0]])
    fit = fit_b1(
        x,
        z,
        np.array([True, True]),
        np.zeros(2),
        np.zeros(2),
        np.ones(3),
        np.ones(3),
        scale_eps=0.5,
    )

    assert fit.ell_hat[0] == pytest.approx(0.0)
    assert fit.ell_hat[1] == pytest.approx(np.log(4.5 / 2.5))


def test_b1_hyperparameters_ignore_evaluation_genes() -> None:
    """Check P3: evaluation genes have gene estimates but do not shape priors."""
    x = np.array([[1.0, 2.0, 10.0], [2.0, 4.0, 11.0], [4.0, 8.0, 12.0]])
    z = np.array([[2.0, 4.0, 20.0], [3.0, 8.0, 21.0], [5.0, 16.0, 22.0]])
    mask = np.array([True, True, False])
    kwargs = dict(
        estimation_mask=mask,
        sigma_s=np.zeros(3),
        sigma_t=np.zeros(3),
        n_s=np.ones(3),
        n_t=np.ones(3),
        scale_eps=0.0,
    )
    first = fit_b1(x, z, **kwargs)
    changed = z.copy()
    changed[:, 2] += 100.0
    second = fit_b1(x, changed, **kwargs)

    np.testing.assert_allclose(first.gamma_bar, second.gamma_bar)
    np.testing.assert_allclose(first.tau2, second.tau2)
    np.testing.assert_allclose(first.ell_bar, second.ell_bar)
    np.testing.assert_allclose(first.kappa2, second.kappa2)
    assert first.gamma_hat[2] != second.gamma_hat[2]


def test_b1g_uses_global_scale_and_zero_group_effects_equal_b1() -> None:
    """Check P4 and P4b's global scale and zero residual behavior."""
    x = np.array(
        [[1.0, 2.0], [2.0, 3.0], [3.0, 7.0], [5.0, 11.0]],
        dtype=float,
    )
    z = x + np.array([1.0, 2.0])
    groups = np.array(["AB", "AB", "MS", "MS"], dtype=str)
    common = dict(
        estimation_mask=np.array([True, True]),
        sigma_s=np.zeros(2),
        sigma_t=np.zeros(2),
        n_s=np.ones(4),
        n_t=np.ones(4),
        scale_eps=0.0,
    )
    b1 = fit_b1(x, z, **common)
    b1g = fit_b1g(x, z, groups, **common)

    np.testing.assert_allclose(b1g.b1.ell_star, b1.ell_star)
    np.testing.assert_allclose(predict_b1g(b1g, x, groups), predict_b1(b1, x))
    assert b1g.tau2_grp == pytest.approx(0.0)


def test_b1g_group_variance_uses_the_global_scale_fit() -> None:
    """Check P4's group variance uses B1's global, not group-specific, scale."""
    x = np.array([[1.0], [2.0], [10.0], [20.0]])
    z = np.array([[2.0], [4.0], [40.0], [80.0]])
    fit = fit_b1g(
        x,
        z,
        np.array(["AB", "AB", "MS", "MS"]),
        np.array([True]),
        np.ones(1),
        np.ones(1),
        np.ones(4),
        np.ones(4),
        scale_eps=0.0,
    )
    expected = (1.0 + np.exp(2.0 * fit.b1.ell_star[0])) * (0.5 - 0.25)
    assert fit.group_v["AB"][0] == pytest.approx(expected)


def test_b1g_empty_group_set_is_b1_without_warning() -> None:
    """Check P4 and M55 when no group has a usable partial fold."""
    x = np.array([[1.0], [2.0], [4.0]])
    z = x + 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit = fit_b1g(
            x,
            z,
            np.array(["AB", "MS", "C"]),
            np.array([True]),
            np.zeros(1),
            np.zeros(1),
            np.ones(3),
            np.ones(3),
            scale_eps=0.0,
        )
    assert fit.tau2_grp == 0.0
    np.testing.assert_allclose(
        predict_b1g(fit, x, np.array(["AB", "MS", "C"])), predict_b1(fit.b1, x)
    )


def test_founder_group_uses_lineage_ancestry() -> None:
    """Check P5's founder and precursor assignments."""
    assert founder_group("ABalapa") == "AB"
    assert founder_group("MSapp") == "MS"
    assert founder_group("Cpa") == "C"
    assert founder_group("P3") == "pre"
    assert founder_group("EMS") == "pre"
    assert founder_group("Z2") == "P4"
    assert founder_group("Z3") == "P4"


def test_b0_is_identity() -> None:
    """Check P1's B0 identity prediction."""
    values = np.array([[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_array_equal(predict_b0(values), values)


def test_b1_shrinkage_masks_zero_sampling_variance() -> None:
    """Check P2 and M2/M22's location and scale shrinkage boundaries."""
    x = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 4.0]])
    z = np.array([[1.0, 2.0], [1.0, 3.0], [1.0, 4.0]])
    fit = fit_b1(
        x,
        z,
        np.array([True, True]),
        np.array([0.0, 1.0]),
        np.array([0.0, 1.0]),
        np.ones(3),
        np.ones(3),
    )
    assert fit.gamma_star[0] == pytest.approx(fit.gamma_hat[0])
    assert fit.gamma_star[1] == pytest.approx(fit.gamma_bar)


def test_b1g_group_variance_contains_the_partial_group_factor() -> None:
    """Check P4b/M18's ``(1/k - 1/K)`` group sampling variance."""
    x = np.array([[0.0], [1.0], [4.0], [5.0]])
    z = x + 1.0
    fit = fit_b1g(
        x,
        z,
        np.array(["AB", "AB", "MS", "MS"]),
        np.array([True]),
        np.array([2.0]),
        np.array([3.0]),
        np.ones(4),
        np.ones(4),
        scale_eps=0.0,
    )
    expected = (3.0**2 + np.exp(2.0 * fit.b1.ell_star[0]) * 2.0**2) * (0.5 - 0.25)
    assert fit.group_v["AB"][0] == pytest.approx(expected)


def test_decile_priors_and_borrowed_map_use_estimation_levels() -> None:
    """Check P21/P25's linear quantiles, endpoint deciles, and borrowed affine map."""
    levels = np.arange(10.0)
    priors = decile_priors(
        levels,
        np.arange(10.0),
        np.zeros(10),
        np.array([True] * 8 + [False, False]),
    )
    np.testing.assert_allclose(
        priors.breakpoints,
        np.quantile(np.arange(8.0), np.arange(0.1, 1.0, 0.1), method="linear"),
    )
    assert priors.deciles[0] == 1
    assert priors.deciles[-1] == 10
    mapped = borrowed_map(
        np.array([[2.0]]), np.array([1.0]), np.array([0.5]), np.array([np.log(2.0)])
    )
    np.testing.assert_allclose(mapped, np.array([[3.5]]))


def test_decile_priors_average_the_estimation_genes_of_each_decile() -> None:
    """Check §7's priors: each decile's mean of gamma-hat and l-hat over its estimation genes."""
    # Breakpoints over the estimation levels {1, 1, 2, 3} (linear, position 3p):
    # b_1..b_9 = 1, 1, 1, 1.2, 1.5, 1.8, 2.1, 2.4, 2.7. Genes 0 and 1 (level 1) are
    # both in decile 1; level 2 is in decile 7 (1.8 < 2 <= 2.1); level 3 in decile 10.
    # Gene 4 is also at level 1 but is not an estimation gene, so its values must
    # not enter decile 1's mean.
    priors = decile_priors(
        np.array([1.0, 1.0, 2.0, 3.0, 1.0]),
        np.array([1.0, 3.0, 5.0, 7.0, 100.0]),
        np.array([0.5, 1.5, 0.0, 0.0, 9.0]),
        np.array([True, True, True, True, False]),
    )
    assert priors.deciles.tolist() == [1, 1, 7, 10, 1]
    assert priors.gamma_bar[0] == pytest.approx(2.0)
    assert priors.ell_bar[0] == pytest.approx(1.0)


def _bracket_fixture() -> tuple[
    list[tuple[str, str, str]],
    dict[str, tuple[list[str], np.ndarray]],
    dict[str, tuple[list[str], np.ndarray]],
]:
    """Two bracket rows that share the Cole 15 state E.

    Cole embryo c4 is complete for both Cole 28 states; Tintori units share embryo t2.

    Gene 1 holds the values below; gene 2 holds the same values.
    """
    rows = [("E", "L1", "U1"), ("E", "L2", "U2")]
    cole = {
        "E": (["c1", "c2"], np.array([[0.0, 0.0], [4.0, 4.0]])),
        "L1": (["c3", "c4"], np.array([[8.0, 8.0], [12.0, 12.0]])),
        "L2": (["c4", "c5"], np.array([[6.0, 6.0], [10.0, 10.0]])),
    }
    tintori = {
        "U1": (["t1", "t2"], np.array([[1.0, 1.0], [3.0, 3.0]])),
        "U2": (["t2", "t3"], np.array([[3.0, 3.0], [5.0, 5.0]])),
    }
    return rows, cole, tintori


def test_bracket_offset_deletes_embryos_with_the_two_dataset_jackknife() -> None:
    """P24/M29: gamma_hat_br, and its embryo jackknife summed over the two datasets."""
    rows, cole, tintori = _bracket_fixture()
    result = bracket_offset(
        rows,
        cole,
        tintori,
        np.array([5.0, 5.0]),
        np.zeros(10),
        np.array([1, 1]),
        np.array([True, True]),
        gamma_bar=np.zeros(10),
        lambda_24=0.25,
    )
    # ell_bar = 0, so the centered Tintori value is y_T24 itself, whatever m_S is.
    # Row 1: 0.75 * 2 + 0.25 * 10 - 2 = 2.0; row 2: 0.75 * 2 + 0.25 * 8 - 4 = -0.5.
    np.testing.assert_allclose(result.gamma_hat, [0.75, 0.75])
    # Cole deletions c1..c5 give 2.25, -0.75, 1.0, 0.75, 0.5 (mean 0.75; deleting c4
    # moves both L1 and L2): 4/5 * 4.625 = 111/30. Tintori deletions t1..t3 give
    # 0.25, 0.75, 1.25: 2/3 * 0.5 = 10/30.
    np.testing.assert_allclose(result.variance, [121.0 / 30.0, 121.0 / 30.0])
    # Deleting bracket rows instead would give the other row's offset: -0.5 and 2.0.
    independent_row_variance = 0.5 * ((-0.5 - 0.75) ** 2 + (2.0 - 0.75) ** 2)
    assert np.all(result.variance > independent_row_variance)
    # (0.75 - 0)^2 < 121/30, so tau2_br is floored at 0 and gamma-star is the prior, 0.
    assert result.tau2_br == 0.0
    np.testing.assert_allclose(result.gamma_star, [0.0, 0.0])


@pytest.mark.parametrize("dataset", ["cole", "tintori"])
def test_bracket_offset_rejects_a_state_no_row_names(dataset: str) -> None:
    """T-3: an unused state's embryos would add no-change deletions to the jackknife."""
    rows, cole, tintori = _bracket_fixture()
    extra = (["x1", "x2"], np.array([[1.0, 1.0], [2.0, 2.0]]))
    if dataset == "cole":
        cole["X"] = extra
    else:
        tintori["X"] = extra
    with pytest.raises(DataContractError, match=f"bracket {dataset} states that no row names"):
        bracket_offset(
            rows,
            cole,
            tintori,
            np.array([5.0, 5.0]),
            np.zeros(10),
            np.array([1, 1]),
            np.array([True, True]),
            gamma_bar=np.zeros(10),
            lambda_24=0.25,
        )


def test_bracket_offset_prior_is_b1_tc_gamma_bar() -> None:
    """P24/M75: the centered offset, tau2_br against B1_tc's gamma_bar, and the shrinkage."""
    rows, cole, tintori = _bracket_fixture()
    gamma_bar = np.zeros(10)
    gamma_bar[0], gamma_bar[1] = -2.0, 1.0
    ell_bar = np.zeros(10)
    ell_bar[1] = np.log(2.0)
    result = bracket_offset(
        rows,
        cole,
        tintori,
        np.array([5.0, 1.0]),
        ell_bar,
        np.array([1, 2]),
        np.array([True, False]),
        gamma_bar=gamma_bar,
        lambda_24=0.25,
    )
    # Gene 2 is centered with exp(ell_bar) = 2 and m_S = 1: the Tintori term is 2 y - 1.
    # Row 1: 4.0 - 3.0 = 1.0; row 2: 3.5 - 7.0 = -3.5.
    np.testing.assert_allclose(result.gamma_hat, [0.75, -1.25])
    # Gene 2's Tintori deviations double: 111/30 + 4 * 10/30 = 151/30.
    np.testing.assert_allclose(result.variance, [121.0 / 30.0, 151.0 / 30.0])
    # tau2_br uses gene 1 only, against gamma_bar_1 = -2: (0.75 + 2)^2 - 121/30.
    tau2 = 2.75**2 - 121.0 / 30.0
    assert result.tau2_br == pytest.approx(tau2)
    v = np.array([121.0 / 30.0, 151.0 / 30.0])
    expected = (tau2 * np.array([0.75, -1.25]) + v * np.array([-2.0, 1.0])) / (tau2 + v)
    np.testing.assert_allclose(result.gamma_star, expected)


def test_b1_accepts_single_replicate_windows_with_frozen_sigma() -> None:
    """Check P27's frozen-sigma rule when a refit has one replicate per window."""
    fit = fit_b1(
        np.array([[1.0], [3.0]]),
        np.array([[2.0], [4.0]]),
        np.array([True]),
        np.array([0.5]),
        np.array([0.5]),
        np.ones(2),
        np.ones(2),
    )
    assert np.isfinite(fit.v[0]) and np.isfinite(fit.w[0])
    assert fit.q_s[0] == pytest.approx(0.25)
    assert fit.q_t[0] == pytest.approx(0.25)


def test_b1_shrinks_location_and_log_scale_by_hand_with_positive_prior_variances() -> None:
    """P2 (FR6.4): gamma* and ell* by hand when tau^2 > 0 and kappa^2 > 0.

    Three windows, three estimation genes, one replicate per side and sigma = 0.1, so
    q = 0.01 on both sides. Every quantity below is written from §3.2's formulas, not
    taken from the library.
    """
    x = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 4.0], [2.0, 4.0, 8.0]])
    z = np.column_stack([x[:, 0] + 2.0, 2.0 * x[:, 1], 0.5 * x[:, 2] + 3.0])
    eps, q, k = 0.05, 0.01, 3
    fit = fit_b1(
        x, z, np.ones(3, dtype=bool), np.full(3, 0.1), np.full(3, 0.1), np.ones(3), np.ones(3)
    )

    # Location: gamma_hat = m_T - m_S, v = (q_S + q_T) / K.
    gamma_hat = np.array([2.0, 2.0, 1.0])
    v = 2 * q / k
    gamma_bar = 5.0 / 3.0
    tau2 = np.var(gamma_hat, ddof=1) - v
    assert tau2 > 0 and fit.tau2 == pytest.approx(tau2)
    gamma_star = (tau2 * gamma_hat + v * gamma_bar) / (tau2 + v)
    np.testing.assert_allclose(fit.gamma_star, gamma_star, rtol=1e-12)
    assert not np.allclose(fit.gamma_star, gamma_hat)

    # Log scale: s_S = (1, 2, 4), s_T = (1, 4, 2); every s^2 > q, so one side's term is
    # (4 q (s^2 - q) + 2 q^2) / ((K - 1) * 4 s^2 (s + eps)^2).
    s_s, s_t = np.array([1.0, 2.0, 4.0]), np.array([1.0, 4.0, 2.0])
    ell_hat = np.log((s_t + eps) / (s_s + eps))

    def term(s: np.ndarray) -> np.ndarray:
        return (4 * q * (s**2 - q) + 2 * q**2) / ((k - 1) * 4 * s**2 * (s + eps) ** 2)

    w = term(s_s) + term(s_t)
    ell_bar = ell_hat.mean()
    kappa2 = np.var(ell_hat, ddof=1) - w.mean()
    assert kappa2 > 0 and fit.kappa2 == pytest.approx(kappa2)
    ell_star = (kappa2 * ell_hat + w * ell_bar) / (kappa2 + w)
    np.testing.assert_allclose(fit.ell_star, ell_star, rtol=1e-12)
    # The shrinkage is real: genes 1 and 2, whose estimates differ from the prior mean
    # (gene 0's is exactly the mean, 0), move toward it.
    assert np.all(np.abs(fit.ell_star - ell_hat)[1:] > 1e-3)
    assert np.all(np.abs(fit.ell_star[1:]) < np.abs(ell_hat[1:]))
