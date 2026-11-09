"""Test calibration statistics and lineage-pair construction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lgi.calibrate import (
    cluster_label_sets,
    corrected_distance,
    depth_summary,
    dispersion_by_gene,
    lineage_pairs,
    pair_rows,
    select_genes,
    sister_pairs,
    snapshot_clusters,
    zero_fraction,
)
from lgi.errors import DataContractError


def test_corrected_distance_matches_fixture_and_floors() -> None:
    """Check noise correction and the zero floor (C1, C1b)."""
    a = np.array([[0.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]])
    b = np.array([[5.0, 0.0, 0.0, 0.0], [5.0, 2.0, 0.0, 0.0], [5.0, -2.0, 0.0, 0.0]])
    c = np.array([[0.5, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])

    assert corrected_distance(a, b) == pytest.approx(3.559026084010437, abs=1e-12)
    assert corrected_distance(a, c) == 0.0
    with pytest.raises(ValueError):
        corrected_distance(np.empty((0, 4)), b)


def test_select_genes_matches_fixture() -> None:
    """Check pooled variance, residual degrees of freedom, and inclusive mean filter (C2)."""
    X = np.array(
        [
            [1.0, 0.1, 2.0, 0.5, 0.25],
            [1.2, 0.2, 2.0, 0.5, 0.5],
            [0.8, 0.0, 2.0, 0.5, 0.75],
            [3.0, 0.1, 4.0, 0.5, 0.25],
            [3.1, 0.2, 4.0, 0.5, 0.5],
            [2.9, 0.0, 4.0, 0.5, 0.75],
        ]
    )
    clusters = {("1", "a"): np.array([0, 1, 2]), ("2", "b"): np.array([3, 4, 5])}

    selection = select_genes(X, clusters)

    np.testing.assert_allclose(selection.mean, [2.0, 0.1, 3.0, 0.5, 0.5], atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        selection.pooled, [0.025, 0.01, 0.0, 0.0, 0.0625], atol=1e-12, rtol=0
    )
    assert selection.df == 4.0
    np.testing.assert_array_equal(selection.keep, [True, False, False, False, True])


def test_lineage_pairs_sisters_and_pair_rows_match_fixture() -> None:
    """Check lineage classification, sister detection, and required row ordering (C3, C3b)."""
    clusters = [
        ("1", "P0"),
        ("2", "AB"),
        ("2", "P1"),
        ("4", "AB"),
        ("4", "ABa"),
        ("4", "ABp"),
        ("4", "EMS"),
        ("4", "mix"),
    ]
    label_sets = {
        ("1", "P0"): frozenset({"P0"}),
        ("2", "AB"): frozenset({"AB"}),
        ("2", "P1"): frozenset({"P1"}),
        ("4", "AB"): frozenset({"AB"}),
        ("4", "ABa"): frozenset({"ABa"}),
        ("4", "ABp"): frozenset({"ABp"}),
        ("4", "EMS"): frozenset({"EMS"}),
        ("4", "mix"): frozenset({"ABa", "EMS"}),
    }
    parents = {"AB": "P0", "P1": "P0", "ABa": "AB", "ABp": "AB", "EMS": "P1"}

    pairs = lineage_pairs(clusters, label_sets, parents.__getitem__)
    sisters = sister_pairs(pairs)
    rows = pair_rows(pairs, sisters)

    assert pairs == [
        (("1", "P0"), ("2", "AB"), "child"),
        (("1", "P0"), ("2", "P1"), "child"),
        (("2", "AB"), ("4", "AB"), "same"),
        (("2", "AB"), ("4", "ABa"), "child"),
        (("2", "AB"), ("4", "ABp"), "child"),
        (("2", "P1"), ("4", "EMS"), "child"),
    ]
    assert sisters == [
        (("1", "P0"), ("2", "AB"), ("2", "P1")),
        (("2", "AB"), ("4", "ABa"), ("4", "ABp")),
    ]
    assert [row[0] for row in rows] == [
        "child",
        "child",
        "sister",
        "same",
        "child",
        "child",
        "sister",
        "child",
    ]


def test_dispersion_by_gene_matches_fixture() -> None:
    """Check median-depth scaling and per-cluster dispersion (C4)."""
    counts = np.array(
        [[10, 0, 4], [30, 0, 6], [20, 1, 5], [40, 2, 0], [60, 2, 10], [50, 2, 5]],
        dtype=np.float64,
    )
    clusters = [np.array([0, 1, 2]), np.array([3, 4, 5])]

    values = dispersion_by_gene(counts, clusters, np.array([True, True, True]))

    np.testing.assert_allclose(
        values,
        [-0.025767739427347038, -0.6219952374054168, 0.24548066577665723],
        atol=1e-12,
        rtol=0,
    )


def test_depth_summary_matches_fixture_and_rejects_zero() -> None:
    """Check the median and sample log-depth standard deviation (C5)."""
    median, log_sd = depth_summary(np.array([100.0, 1000.0, 10000.0, 1000.0]))

    assert median == 1000.0
    assert log_sd == pytest.approx(1.8800528557247886, abs=1e-12)
    with pytest.raises(ValueError):
        depth_summary(np.array([0.0, 1.0]))


def test_snapshot_clusters_matches_fixture() -> None:
    """Check ordered clusters and excluded row positions (C6)."""
    obs = pd.DataFrame(
        {
            "stage_nominal": ["2", "2", "2", "2", "2", "4", "4", "4", "4"],
            "label_raw": ["A", "A", "A", "B", "B", "A", "A", "A", "A"],
        }
    )

    clusters, excluded = snapshot_clusters(obs)

    assert list(clusters) == [("2", "A"), ("4", "A")]
    np.testing.assert_array_equal(clusters[("2", "A")], [0, 1, 2])
    np.testing.assert_array_equal(clusters[("4", "A")], [5, 6, 7, 8])
    np.testing.assert_array_equal(excluded, [3, 4])


def test_cluster_label_sets_rejects_disagreement_and_zero_fraction() -> None:
    """Check cluster label consistency and the zero-entry fraction (C7)."""
    obs = pd.DataFrame({"label_set": ["A", "B"]})
    clusters = {("1", "x"): np.array([0, 1])}
    with pytest.raises(DataContractError, match="1.*x"):
        cluster_label_sets(obs, clusters)

    counts = np.array(
        [[10, 0, 4], [30, 0, 6], [20, 1, 5], [40, 2, 0], [60, 2, 10], [50, 2, 5]],
        dtype=np.float64,
    )
    assert zero_fraction(counts, np.arange(6), np.ones(3, dtype=bool)) == pytest.approx(
        1 / 6, abs=1e-15
    )
