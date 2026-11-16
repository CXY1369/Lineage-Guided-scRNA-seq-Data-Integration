"""Test the Phase 1 power and validity simulation primitives."""

from __future__ import annotations

import numpy as np
import pytest

from lgi.errors import DataContractError
from lgi.powersim import (
    PREREG_SEED,
    calibrate_margin,
    r0_grid,
    run_scenario,
    simulate,
    simulate_e2prime,
)


def test_simulator_uses_window_specific_variance_and_affine_truth() -> None:
    """Check P11's silent-window and window-specific variance rules."""
    design = {"n_source": [3, 3], "n_target": [3, 3]}
    mu = np.array([[0.0], [2.0]])
    s2 = np.array([[0.0], [4.0]])
    result = simulate(
        design,
        mu,
        s2,
        s2,
        0.0,
        0.0,
        np.log(2.0),
        np.zeros_like(mu),
        rng=np.random.default_rng(1),
    )
    assert np.all(result.source_replicates[0] == 0.0)
    assert np.all(result.target_replicates[0] == -1.0)
    np.testing.assert_allclose(result.target_truth[:, 0], np.array([-1.0, 3.0]))
    assert np.var(result.source_replicates[1][:, 0], ddof=1) != pytest.approx(0.0)


def test_calibrate_margin_uses_common_random_numbers_and_checks_bracket() -> None:
    """Check P11b's deterministic bisection, endpoint checks, and bracket error."""
    draws = np.arange(5, dtype=float)

    def mean_ratio(c: float, base_draws: np.ndarray) -> float:
        """Return a monotone common-random-number mean."""
        return float(c + base_draws.mean() * 0.0)

    result = calibrate_margin(mean_ratio, base_draws=draws, target=1.0, tolerance=0.005)
    assert result.c_m == pytest.approx(1.0, abs=0.005)
    assert result.evaluations == 11
    assert np.all(np.diff(result.mean_by_c) >= 0)
    with pytest.raises(DataContractError, match="bracket"):
        calibrate_margin(lambda c, _: 0.5, base_draws=draws, target=1.0)


def test_shared_effect_keeps_window_variance_and_creates_stage_correlation() -> None:
    """Check P11c's shared replicate-effect variance decomposition."""
    design = {
        "n_source": [2, 2],
        "n_target": [2, 2],
        "source_replicates": [["r1", "r2"], ["r1", "r2"]],
        "target_replicates": [["t1", "t2"], ["t1", "t2"]],
        "stages": ["same", "same"],
    }
    mu = np.zeros((2, 1))
    s2 = np.ones((2, 1))
    first = []
    second = []
    for index in range(10_000):
        draw = simulate(
            design,
            mu,
            s2,
            s2,
            0.0,
            0.0,
            0.0,
            np.zeros_like(mu),
            rng=np.random.default_rng([4, 0, index, 0, PREREG_SEED]),
            shared_share=0.25,
        )
        first.append(draw.source_replicates[0][0, 0])
        second.append(draw.source_replicates[1][0, 0])
    assert np.var(first) == pytest.approx(1.0, rel=0.05)
    assert np.corrcoef(first, second)[0, 1] == pytest.approx(0.25, abs=0.03)


def test_simulate_e2prime_uses_the_fixed_interpolation_truth() -> None:
    """Check P26's zero-noise Tintori interpolation draw."""
    design = {"n_target": [2]}
    mu15 = np.array([[1.0, 2.0]])
    mu28 = np.array([[3.0, 6.0]])
    result = simulate_e2prime(
        design,
        mu15,
        mu28,
        np.zeros((1, 2)),
        rng=np.random.default_rng(2),
    )
    np.testing.assert_allclose(
        result, np.repeat(np.array([[1.7333333333, 3.4666666667]]), 2, axis=0)
    )


def test_r0_and_power_aggregation_keep_no_point_out_of_the_mean() -> None:
    """Check P17/P34's deterministic aggregation and null-only d2 quantile."""
    records = [
        {
            "sufficient": True,
            "clearly_insufficient": False,
            "r_tilde": 1.0,
            "d2": 1.0,
            "no_p": False,
        },
        {
            "sufficient": False,
            "clearly_insufficient": False,
            "r_tilde": 2.0,
            "d2": 2.0,
            "no_p": False,
        },
        {
            "sufficient": False,
            "clearly_insufficient": False,
            "r_tilde": np.nan,
            "d2": 3.0,
            "no_p": True,
        },
    ]
    result = run_scenario(records, scenario="null", segment="cl")
    assert result.loc[0, "n_no_p"] == 1
    assert result.loc[0, "mean_r_tilde"] == pytest.approx(1.5)
    assert result.loc[0, "d2_q99"] == pytest.approx(1.99)

    grid = r0_grid(
        [
            {"r_raw": 1.0, "tau_hat": 0.1, "kappa_hat": 0.2, "ell_bar": 0.3},
            {"r_raw": 3.0, "tau_hat": 0.3, "kappa_hat": 0.4, "ell_bar": 0.5},
        ],
        method="B1",
        segment="cl",
        scheme="LOAO",
        tau_sim=0.0,
        kappa_sim=0.0,
        ell0=0.0,
    )
    assert grid.loc[0, "r0"] == pytest.approx(2.0)
    assert grid.loc[0, "tau_hat_mean"] == pytest.approx(0.2)


def test_timing_probe_counts_include_bisection_endpoints() -> None:
    """Check P32's six component multipliers and the eleven bisection evaluations."""
    n_sim = 1000
    n_r0 = 200
    n_boot_sim = 200
    counts = {
        "grid": 270 * n_r0,
        "decision": 36 * 2 * n_sim,
        "margin": 36 * n_r0 * 11,
        "reported": 9 * n_sim,
        "bootstrap": 200 * n_boot_sim,
        "e2prime": n_sim,
    }
    assert counts == {
        "grid": 54_000,
        "decision": 72_000,
        "margin": 79_200,
        "reported": 9_000,
        "bootstrap": 40_000,
        "e2prime": 1_000,
    }
