"""Test within-dataset ceilings, bias bounds, V4, and late-gene flags."""

from __future__ import annotations

from itertools import product
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lgi.ceiling import (
    bias_bound,
    bias_bound_mixture,
    bias_rule,
    late_genes,
    no_primary_anchor,
    noise_ceiling,
    same_partition,
    separating_stage,
    v4_statistic,
)
from lgi.errors import DataContractError
from lgi.tables import write_tsv
from scripts.expr0c2 import _apply_bias_and_update


def test_noise_ceiling_uses_only_windows_with_two_replicates_and_computes_sigma_on() -> None:
    """Check E7's unbiased residual formula, one-replicate skip, and own on mask."""
    windows = [
        np.asarray([[0.5, 0.0], [0.7, 0.0]]),
        np.asarray([[0.3, 0.1], [0.5, 0.3]]),
        np.asarray([[0.9, 0.9]]),
    ]

    sigma, n_windows, n_replicates, sigma_on, n_on, n_reps_on = noise_ceiling(
        windows, on_threshold=0.5
    )

    assert n_windows == 2
    assert n_replicates == 4
    np.testing.assert_allclose(sigma, [np.sqrt(0.02), 0.1])
    np.testing.assert_allclose(sigma_on[0], np.sqrt(0.02))
    assert np.isnan(sigma_on[1])
    np.testing.assert_array_equal(n_on, [1, 0])
    np.testing.assert_array_equal(n_reps_on, [2, 0])
    with pytest.raises(DataContractError, match="two replicates"):
        noise_ceiling([np.asarray([[1.0, 2.0]])])


def test_same_partition_compares_distinct_label_sets_not_unions() -> None:
    """Check E20's equality and two different-partition counterexamples."""
    assert same_partition({"A|B", "C|D"}, {"A|B", "C|D"})
    assert not same_partition({"A|B"}, {"A", "B"})
    assert not same_partition({"A|B", "C|D"}, {"A|C", "B|D"})


def test_bias_bounds_match_vertex_maxima_for_two_three_and_four_members() -> None:
    """Check E8's general k-member bound and share-weighted mixture."""
    means = np.asarray([[0.0, 3.0], [2.0, 1.0], [1.0, 0.0], [4.0, 2.0]])
    h = 0.5
    for k in (2, 3, 4):
        member_means = means[:k]
        lower = (1 - h) / k
        upper = (1 + h) / k
        candidates = []
        if k == 2:
            candidates = [[lower, upper], [upper, lower]]
        elif k == 3:
            candidates = [
                weights
                for weights in product([lower, 1 / k, upper], repeat=k)
                if np.isclose(sum(weights), 1.0)
            ]
        else:
            candidates = [
                weights
                for weights in product([lower, upper], repeat=k)
                if np.isclose(sum(weights), 1.0)
            ]
        brute = np.asarray(
            [
                max(
                    abs(
                        sum(
                            (weight - 1 / k) * value
                            for weight, value in zip(weights, gene, strict=True)
                        )
                    )
                    for weights in candidates
                )
                for gene in member_means.T
            ]
        )
        np.testing.assert_allclose(bias_bound(member_means, h), brute)

    first = np.asarray([[0.0], [2.0]])
    second = np.asarray([[1.0], [1.0]])
    singleton = np.asarray([[5.0]])
    expected = 0.5 * bias_bound(first, h) + 0.3 * bias_bound(second, h)
    np.testing.assert_allclose(
        bias_bound_mixture([first, second, singleton], [0.5, 0.3, 0.2], h), expected
    )


def test_separating_stage_uses_nearest_stage_and_earlier_tie() -> None:
    """Check E9's all-members separator rule, nearest stage, and tie behavior."""
    obs = pd.DataFrame(
        {
            "label_set": ["A", "B", "A", "B", "A"],
            "stage_nominal": ["15", "15", "28", "51", "51"],
        }
    )
    assert separating_stage({"A", "B"}, obs, "28", ["15", "28", "51"]) == "15"
    assert separating_stage({"A", "B"}, obs, "51", ["15", "51"]) == "51"
    incomplete = obs.loc[obs["stage_nominal"] != "15"]
    assert separating_stage({"A", "B"}, incomplete, "28", ["15", "51"]) == "51"
    assert separating_stage({"A", "B"}, obs, "28", ["51"]) == "51"


def test_bias_rule_uses_estimation_genes_and_excludes_zero_sigma() -> None:
    """Check E10's inclusive threshold, estimation-only rule, and zero-sigma count."""
    bound = np.asarray([0.25, 0.25, 100.0])
    sigma = np.asarray([1.0, 1.0, 1.0])
    estimation = np.asarray([True, True, False])

    result = bias_rule(bound, sigma, estimation)

    assert result["rho"] == pytest.approx(0.25)
    assert result["pass"] is True
    assert result["n_genes_excluded_zero_sigma"] == 0
    assert bias_rule(bound, sigma, [True, True, True])["pass"] is False
    assert bias_rule(np.asarray([0.2501, 0.2501]), sigma[:2], [True, True])["pass"] is False
    assert (
        bias_rule(bound, np.asarray([1.0, 1.0, 0.0]), [True, True, True])[
            "n_genes_excluded_zero_sigma"
        ]
        == 1
    )


def test_v4_statistic_has_the_hand_computed_two_batch_ratio_and_boundaries() -> None:
    """Check E11's E0 terms, ten-cell inclusion, dropping, and zero-denominator guard."""
    values = {
        "A": {
            "b1": np.arange(10, dtype=float)[:, None],
            "b2": np.arange(10, dtype=float)[:, None] + 1,
        },
        "B": {"b1": np.arange(9, dtype=float)[:, None], "b2": np.arange(10, dtype=float)[:, None]},
    }
    result = v4_statistic(values, gene_deciles=[1])

    assert result["n_identities"] == 1
    assert result["n_pairs"] == 2
    assert result["n_batches"] == 2
    expected = (2 * 1.0**2) / (2 * (np.var(np.arange(10), ddof=1) / 10) * 2)
    assert result["R"] == pytest.approx(expected)
    assert result["pass"] is True
    with pytest.raises(DataContractError, match="E0"):
        v4_statistic({"A": {"b1": np.ones((10, 1)), "b2": np.ones((10, 1))}})


def test_late_genes_and_no_primary_anchor_use_both_primary_datasets() -> None:
    """Check E12/E23's two-dataset primary silence and outside-universe flags."""
    index = ["g1", "g2", "g3", "g4", "g5"]
    primary_a = pd.DataFrame({"w1": [0.0, 0.5, 0.0, 0.0, 0.0]}, index=index)
    primary_b = pd.DataFrame({"w1": [0.0, 0.0, 0.5, 0.0, 0.0]}, index=index)
    bracket_a = pd.DataFrame({"w16": [0.6, 0.6, 0.6, 0.0, 0.0]}, index=index)
    bracket_b = pd.DataFrame({"w16": [0.0, 0.0, 0.0, 0.0, 0.0]}, index=index)
    universe = {"g1", "g2", "g3", "g4"}

    late = late_genes(primary_a, primary_b, bracket_a, bracket_b, universe)
    no_anchor = no_primary_anchor(primary_a, primary_b, universe)

    assert bool(late.loc["g1"])
    assert not bool(late.loc["g2"])
    assert not bool(late.loc["g3"])
    assert not bool(late.loc["g4"])
    assert pd.isna(late.loc["g5"])
    assert bool(no_anchor.loc["g1"])
    assert not bool(no_anchor.loc["g2"])
    assert not bool(no_anchor.loc["g3"])
    assert bool(no_anchor.loc["g4"])
    assert bool(no_anchor.loc["g5"])


def test_candidate_ceiling_keeps_a_failed_pending_window_in_the_reference_set() -> None:
    """Check E22's candidate ceiling, rule denominator, and failed-window status."""
    candidate = [
        np.asarray([[0.0, 0.0], [1.0, 1.0]]),
        np.asarray([[0.0, 0.0], [2.0, 2.0]]),
    ]
    candidate_sigma, n_windows, _, _, _, _ = noise_ceiling(candidate)
    assert n_windows == 2
    cl_rows = pd.DataFrame(
        {
            "unit_id": ["U1"],
            "stage_a": ["28"],
            "stage_b": [""],
            "status_b": ["pending_bias_bound"],
            "status_0c2": ["pending_bias_bound"],
            "_row_order": [0],
            "separating_stages_b": ["15"],
        }
    )
    eligibility = pd.DataFrame(
        {
            "unit_id": ["U1"],
            "stage_a": ["28"],
            "eligible_b": ["true"],
            "label_set": ["A|B"],
        }
    )
    cole_obs = pd.DataFrame(
        {
            "obs_id": ["a1", "b1"],
            "stage_nominal": ["15", "15"],
            "label_set": ["A", "B"],
            "embryo_id": ["e1", "e1"],
            "cells_per_library": [1, 1],
        }
    )
    cole_adata = SimpleNamespace(
        X=np.asarray([[100, 1], [1, 100]], dtype=float),
        obs_names=pd.Index(["a1", "b1"]),
        var_names=pd.Index(["g1", "g2"]),
        n_vars=2,
    )
    groups = pd.DataFrame(
        {
            "wbgene": ["g1", "g2"],
            "group_cl": ["estimation", "estimation"],
        }
    )

    sigma, bias, _bias_genes = _apply_bias_and_update(
        cl_rows,
        eligibility,
        cole_obs,
        cole_adata,
        ["g1", "g2"],
        groups,
        candidate,
    )

    np.testing.assert_allclose(sigma, candidate_sigma)
    assert bias.loc[0, "rms_ceiling"] == pytest.approx(
        np.sqrt(np.mean(candidate_sigma**2))
    )
    assert cl_rows.loc[0, "status_0c2"] == "sensitivity_only"


def test_nullable_late_flag_writes_empty_outside_the_tc_universe(tmp_path) -> None:
    """Check E23's nullable flag and deterministic empty TSV field."""
    index = ["g1", "g2"]
    primary = pd.DataFrame({"w1": [0.0, 0.0]}, index=index)
    late = late_genes(primary, primary, primary, primary, {"g1"})
    no_anchor = no_primary_anchor(primary, primary, {"g1"})
    assert late.dtype == pd.BooleanDtype()
    assert no_anchor.dtype == pd.BooleanDtype()
    frame = pd.DataFrame({"late_tc": late, "no_tc_primary_anchor": no_anchor})
    path = tmp_path / "flags.tsv"
    write_tsv(frame, path)
    assert path.read_text(encoding="utf-8") == (
        "late_tc\tno_tc_primary_anchor\nfalse\ttrue\n\ttrue\n"
    )
