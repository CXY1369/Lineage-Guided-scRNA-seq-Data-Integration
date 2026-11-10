"""Test pure V-gate statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lgi.vgates import (
    METRIC_DIFFERENCES_COLUMNS,
    PAIRING_RATES_COLUMNS,
    fisher_lower,
    metric_differences,
    pairing_rates,
    pairing_table,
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
