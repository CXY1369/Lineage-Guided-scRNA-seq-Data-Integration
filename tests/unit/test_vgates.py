"""Test pure V-gate statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lgi.vgates import (
    METRIC_DIFFERENCES_COLUMNS,
    PAIR_OUTCOME_COLUMNS,
    PAIRING_RATES_COLUMNS,
    POOLED_PAIRING_COLUMNS,
    bias_difference_bootstrap,
    clopper_pearson,
    fisher_lower,
    mcnemar_exact,
    median_bootstrap,
    metric_differences,
    pair_outcomes,
    pairing_rates,
    pairing_table,
    pooled_pairing,
)


def _pair_rows() -> pd.DataFrame:
    """Build the six hand-made pairing rows from the task specification."""
    lo_a = [0.30, 0.30, 0.30, 0.30, np.nan, 0.30]
    hi_a = [0.50] * 4 + [np.nan, 0.50]
    lo_b = [0.45, 0.55, 0.40, 0.70, 0.40, 0.20]
    hi_b = [0.60, 0.70, 0.60, 0.90, 0.60, 0.29]
    delta = [0.02, 0.04, 0.30, 0.35, 0.01, 0.20]
    rows = []
    for replicate, (a_lo, a_hi, b_lo, b_hi, difference) in enumerate(
        zip(lo_a, hi_a, lo_b, hi_b, delta, strict=True)
    ):
        for dataset, truth, estimate, lo, hi in (
            ("A", 0.40, 0.40, a_lo, a_hi),
            ("B", 0.40 + difference, 0.41 + difference, b_lo, b_hi),
        ):
            rows.append(
                {
                    "pair": "p",
                    "dataset": dataset,
                    "scenario": "s",
                    "replicate": replicate,
                    "variant": "within",
                    "metric": "noise_shrink",
                    "space": "fixed4",
                    "target": "s",
                    "truth_pop": truth,
                    "estimate": estimate,
                    "post_lo": lo,
                    "post_hi": hi,
                }
            )
    return pd.DataFrame(rows)


def test_fisher_lower_matches_golden_values() -> None:
    """Check the Fisher lower bound and its invalid-input errors (V1)."""
    assert fisher_lower(0.6, 60) == pytest.approx(0.4018631547930035, rel=1e-12)
    assert fisher_lower(0.3, 60) == pytest.approx(0.042216262228081114, rel=1e-12)
    assert fisher_lower(0.85, 40) == pytest.approx(0.7279774841815572, rel=1e-12)
    assert fisher_lower(-0.2, 60) == pytest.approx(-0.4382080326862271, rel=1e-12)
    for rho, n in ((1.0, 60), (0.6, 3), (np.nan, 60)):
        with pytest.raises(ValueError):
            fisher_lower(rho, n)


def test_pairing_table_matches_hand_fixture() -> None:
    """Check pairing columns, deltas, intersections, and key validation (V2)."""
    rows = _pair_rows()
    table = pairing_table(rows)
    assert tuple(table.columns) == (
        "pair",
        "replicate",
        "variant",
        "metric",
        "space",
        "truth_pop_a",
        "truth_pop_b",
        "delta_truth",
        "estimate_a",
        "estimate_b",
        "post_lo_a",
        "post_hi_a",
        "post_lo_b",
        "post_hi_b",
        "intersect",
    )
    np.testing.assert_allclose(table["delta_truth"], [0.02, 0.04, 0.30, 0.35, 0.01, 0.20])
    assert table["intersect"].tolist() == [True, False, True, False, False, False]
    with pytest.raises(ValueError):
        pairing_table(pd.concat([rows, rows.iloc[[0]]], ignore_index=True))
    with pytest.raises(ValueError):
        pairing_table(rows.drop(index=1))
    invalid = rows.copy()
    invalid.loc[0, "dataset"] = "C"
    with pytest.raises(ValueError):
        pairing_table(invalid)


def test_pairing_rates_match_hand_fixture() -> None:
    """Check near/far rates, bias, and interval-width summaries (V3)."""
    table = pairing_table(_pair_rows())
    result = pairing_rates(table, near=0.05, far=0.25).iloc[0]
    assert result["n_near"] == 3
    assert result["rate_near"] == pytest.approx(1 / 3, abs=1e-12)
    assert result["n_far"] == 2
    assert result["rate_far"] == pytest.approx(1 / 2, abs=1e-12)
    assert result["n_bias"] == 6
    assert result["bias_diff"] == pytest.approx(0.01, abs=1e-12)
    assert result["n_width_a"] == 5
    assert result["median_width_a"] == pytest.approx(0.20, abs=1e-12)
    assert result["n_width_b"] == 6
    assert result["median_width_b"] == pytest.approx(0.175, abs=1e-12)
    with pytest.raises(ValueError):
        pairing_rates(table, near=0.3, far=0.2)
    with pytest.raises(ValueError):
        pairing_rates(table, near=0.05, far=np.inf)


def test_metric_differences_matches_hand_fixture() -> None:
    """Check V5 differences and reference-key validation (V4)."""
    rows = []
    for replicate in range(2):
        for metric, values in (
            ("noise_shrink", [0.1 + replicate, 0.2 + replicate, 0.3 + replicate]),
            ("euclid", [0.2 + replicate, 0.1 + replicate, 0.5 + replicate]),
            ("zscore", [0.0 + replicate, 0.4 + replicate, 0.2 + replicate]),
        ):
            for target, estimate in zip(("tau_start", "tau_end", "s"), values, strict=True):
                rows.append(
                    {
                        "scenario": "s",
                        "replicate": replicate,
                        "variant": "within",
                        "metric": metric,
                        "space": "fixed4",
                        "target": target,
                        "estimate": estimate,
                    }
                )
    result = metric_differences(pd.DataFrame(rows))
    assert tuple(result.columns) == METRIC_DIFFERENCES_COLUMNS
    euclid_s = result.loc[(result["metric"] == "euclid") & (result["target"] == "s")].iloc[0]
    assert euclid_s["n"] == 2
    assert euclid_s["median_abs_diff"] == pytest.approx(0.2, abs=1e-12)
    assert euclid_s["q90_abs_diff"] == pytest.approx(0.2, abs=1e-12)
    assert (
        tuple(pairing_rates(pairing_table(_pair_rows()), near=0.05, far=0.25).columns)
        == PAIRING_RATES_COLUMNS
    )
    with pytest.raises(ValueError):
        metric_differences(pd.concat([pd.DataFrame(rows), pd.DataFrame(rows).iloc[[0]]]))
    missing = pd.DataFrame(rows).query("metric != 'noise_shrink'")
    with pytest.raises(ValueError):
        metric_differences(missing)


def _outcome_rows() -> pd.DataFrame:
    """Build the fourteen-row J7 pairing fixture."""
    post_b = {"T": (0.45, 0.60), "F": (0.55, 0.70), "N": (np.nan, np.nan)}
    prior_b = {"T": (0.50, 0.80), "F": (0.65, 0.90), "N": (np.nan, np.nan)}
    rows = [
        (0, 0.02, "T", "T"),
        (1, 0.03, "N", "T"),
        (2, 0.04, "F", "T"),
        (3, 0.01, "T", "N"),
        (4, 0.30, "F", "T"),
        (5, 0.30, "N", "T"),
        (6, 0.35, "F", "N"),
        (7, 0.40, "T", "T"),
        (8, 0.26, "F", "T"),
        (9, 0.28, "N", "N"),
        (10, 0.15, "N", "T"),
        (11, None, "T", "T"),
        (12, 0.05, "T", "T"),
        (13, 0.25, "F", "T"),
    ]
    output = []
    for replicate, delta, post_flag, prior_flag in rows:
        for dataset in ("A", "B"):
            post_lo, post_hi = (0.30, 0.50) if dataset == "A" else post_b[post_flag]
            prior_lo, prior_hi = (0.20, 0.60) if dataset == "A" else prior_b[prior_flag]
            truth = 0.0 if dataset == "A" else (np.nan if delta is None else delta)
            estimate = 0.0 if dataset == "A" else truth + 0.01
            output.append(
                {
                    "pair": "p",
                    "dataset": dataset,
                    "scenario": dataset,
                    "replicate": replicate,
                    "variant": "within",
                    "metric": "noise_shrink",
                    "space": "fixed4",
                    "target": "s",
                    "truth_pop": truth,
                    "estimate": estimate,
                    "post_lo": post_lo,
                    "post_hi": post_hi,
                    "prior_lo": prior_lo,
                    "prior_hi": prior_hi,
                }
            )
    return pd.DataFrame(output)


def test_pair_outcomes_scores_nonfinite_tails() -> None:
    """Check J7 pairing outcome columns, scoring, and boundaries (W1)."""
    result = pair_outcomes(_outcome_rows(), near=0.05, far=0.25)
    assert tuple(result.columns) == PAIR_OUTCOME_COLUMNS
    expected_tail = [
        "near",
        "near",
        "near",
        "near",
        "far",
        "far",
        "far",
        "far",
        "far",
        "far",
        "middle",
        "nonfinite",
        "near",
        "far",
    ]
    assert result["tail"].tolist() == expected_tail
    assert result["post_finite"].tolist() == [
        True,
        False,
        True,
        True,
        True,
        False,
        True,
        True,
        True,
        False,
        False,
        True,
        True,
        True,
    ]
    assert result["prior_finite"].tolist() == [
        True,
        True,
        True,
        False,
        True,
        True,
        False,
        True,
        True,
        False,
        True,
        True,
        True,
        True,
    ]
    assert result["post_raw"].tolist() == [
        True,
        False,
        False,
        True,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        True,
        True,
        False,
    ]
    assert result["prior_raw"].tolist() == [
        True,
        True,
        True,
        False,
        True,
        True,
        False,
        True,
        True,
        False,
        True,
        True,
        True,
        True,
    ]
    assert result["post_scored"].tolist() == [
        True,
        False,
        False,
        True,
        False,
        True,
        False,
        True,
        False,
        True,
        False,
        True,
        True,
        False,
    ]
    assert result["prior_scored"].tolist() == [
        True,
        True,
        True,
        False,
        True,
        True,
        False,
        True,
        True,
        False,
        True,
        True,
        True,
        True,
    ]
    with pytest.raises(ValueError):
        pair_outcomes(_outcome_rows(), near=0.3, far=0.2)


def test_pooled_pairing_matches_j7_counts() -> None:
    """Check pooled rates, exact intervals, and McNemar's p-value (W2)."""
    outcomes = pair_outcomes(_outcome_rows(), near=0.05, far=0.25)
    result = pooled_pairing(
        outcomes.assign(platform="P47"), by=("platform", "variant", "metric", "space")
    ).iloc[0]
    assert (
        tuple(
            pooled_pairing(
                outcomes.assign(platform="P47"), by=("platform", "variant", "metric", "space")
            ).columns
        )
        == POOLED_PAIRING_COLUMNS
    )
    assert result["n_rows"] == 14
    assert result["n_delta_nonfinite"] == 1
    assert result["n_near"] == 5
    assert result["k_near"] == 3
    assert result["rate_near"] == pytest.approx(0.6, abs=1e-12)
    assert result["near_cp_lo"] == pytest.approx(0.14663279963467313, rel=1e-12)
    assert result["near_cp_hi"] == pytest.approx(0.9472550494736831, rel=1e-12)
    assert result["n_far"] == 7
    assert result["k_far_post"] == 3
    assert result["rate_far"] == pytest.approx(3 / 7, abs=1e-12)
    assert result["far_cp_lo"] == pytest.approx(0.09898827844250786, rel=1e-12)
    assert result["far_cp_hi"] == pytest.approx(0.8159484323599169, rel=1e-12)
    assert result["k_far_prior"] == 5
    assert result["rate_far_prior"] == pytest.approx(5 / 7, abs=1e-12)
    assert result["post_only"] == 1
    assert result["prior_only"] == 3
    assert result["mcnemar_p"] == pytest.approx(0.625, abs=1e-12)


def test_exact_binomial_helpers_match_fixtures() -> None:
    """Check Clopper–Pearson and exact McNemar edge cases (W3)."""
    expected = {
        (0, 20): (0.0, 0.16843347098308528),
        (4, 20): (0.05733399705003277, 0.4366140029966683),
        (18, 20): (0.6830172859809177, 0.9876514728297052),
        (20, 20): (0.8315665290169146, 1.0),
        (3, 45): (0.01396509704437054, 0.1826844565782268),
    }
    for key, values in expected.items():
        assert clopper_pearson(*key) == pytest.approx(values, rel=1e-12)
    assert mcnemar_exact(1, 3) == pytest.approx(0.625, abs=1e-12)
    assert np.isnan(mcnemar_exact(0, 0))
    for values in ((-1, 20), (21, 20), (0, 0)):
        with pytest.raises(ValueError):
            clopper_pearson(*values)


def test_bootstrap_statistics_are_stratified_and_keyed() -> None:
    """Check joint stratified and median bootstrap fixtures (W4/W5)."""
    err_a = [
        np.array([0.00, 0.02, -0.01, 0.03, 0.01]),
        np.array([0.05, 0.04, 0.06, 0.02]),
    ]
    err_b = [
        np.array([0.10, 0.12, 0.08, 0.15, 0.11]),
        np.array([0.20, 0.18, 0.25, 0.22]),
    ]
    result = bias_difference_bootstrap(
        err_a, err_b, rng=np.random.default_rng([9001, 1, 0, 0]), n_draws=2000
    )
    assert result == pytest.approx((0.13, 0.09999999999999999, 0.13), rel=1e-12)
    values = np.array([0.03, -0.01, 0.02, 0.05, -0.02, 0.04, 0.01, 0.00, 0.06, -0.03])
    result = median_bootstrap(values, rng=np.random.default_rng([9002, 1, 0, 0]), n_draws=2000)
    assert result == pytest.approx((0.015, -0.01, 0.04), rel=1e-12)
    with pytest.raises(ValueError):
        bias_difference_bootstrap(
            [np.array([0.0])], [np.array([0.0, 1.0])], rng=np.random.default_rng(1)
        )
    with pytest.raises(ValueError):
        bias_difference_bootstrap(
            [np.array([np.nan])], [np.array([0.0])], rng=np.random.default_rng(1)
        )
    with pytest.raises(ValueError):
        bias_difference_bootstrap([np.array([])], [np.array([])], rng=np.random.default_rng(1))
    with pytest.raises(ValueError):
        median_bootstrap(np.array([np.nan]), rng=np.random.default_rng(1))
