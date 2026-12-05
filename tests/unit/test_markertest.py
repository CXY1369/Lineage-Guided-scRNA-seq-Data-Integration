"""Check the approved marker protocol using synthetic inputs and hand oracles."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import types
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from lgi import markertest as mt
from lgi.errors import ChecksumError, DataContractError
from lgi.tables import write_tsv
from scripts import marker0d

markertest = mt


def test_t1_contrasts():
    """T1, mutant lines 524–525. Equal window weights and unequal replicate counts."""
    means = np.array([[8.0, 12.0], [1.0, 6.0], [3.0, 2.0]])
    counts = np.array([2, 3, 5])
    sigma = np.array([2.0, 4.0])
    expected_delta = [6.0, 8.0]
    expected_c = math.sqrt(1 / 2 + 1 / 12 + 1 / 20)
    expected_z = [3 / expected_c, 2 / expected_c]
    effects = mt.contrasts(means, counts, sigma)
    np.testing.assert_allclose(effects.delta[0], expected_delta)
    np.testing.assert_allclose(effects.y[0], [3.0, 2.0])
    np.testing.assert_allclose(effects.z[0], expected_z)


def test_t2_scale_and_shift():
    """T2, mutant lines 526–527. Raw differences change ranks under the affine map."""
    g = np.arange(1.0, 121.0)
    means = np.stack([g, -g, g / 2])
    a = 1 / g**2
    b = np.linspace(-0.01, 0.03, len(g))
    counts = np.array([3, 4, 5])
    sigma = np.ones_like(g)
    before = mt.contrasts(means, counts, sigma)
    after = mt.contrasts(means * a + b, counts, sigma * a)
    assert before.delta[0, 0] < before.delta[0, -1]
    assert after.delta[0, 0] > after.delta[0, -1]
    expected = np.array([[1.0, -1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, 1.0]])
    np.testing.assert_allclose(
        mt._stage_profiles((before, after), np.ones(120, dtype=bool)), expected, atol=1e-12
    )
    extended = np.column_stack([means, np.full(3, 2.0)])
    flags = mt.stage_gene_filter(
        (extended, extended + np.arange(121)),
        (np.ones(121), np.ones(121)),
    )
    assert flags.kept.tolist() == [True] * 120 + [False]


def test_t4_identity():
    """T4, mutant lines 531–533. Rival direction, sister exemption, and exact ties."""
    units = tuple("abcde")
    sisters = {u: frozenset() for u in units}
    genes = np.arange(120)
    planted = np.stack([np.sin((i + 1) * genes / 13) for i in range(5)])
    planted[1] += 0.2 * planted[0]
    matrix = mt.profile_matrix(planted, planted)
    for unit, result in mt.identity_check(matrix, units, sisters).items():
        assert result.passed
        assert mt.outcome(
            True, 120, True, matrix[units.index(unit), units.index(unit)], 0.5, result.passed
        ) == ("conserved", "")
    swapped = planted[[1, 0, 2, 3, 4]]
    matrix = mt.profile_matrix(planted, swapped)
    for i, u in enumerate("ab"):
        result = mt.identity_check(matrix, units, sisters)[u]
        assert result.passed is False
        assert mt.outcome(True, 120, True, matrix[i, i], 0.1, result.passed) == (
            "weak",
            "lost_to_non_sister",
        )
    # The same asymmetric profile fixture is evaluated in both directions.
    mixed = planted.copy()
    mixed[0] = 0.5 * planted[0] + 0.85 * planted[1]
    matrix = mt.profile_matrix(planted, mixed)
    for scores, signs in [(matrix, (False, True)), (matrix.T, (True, False))]:
        result = mt.identity_check(scores, units, sisters)["a"]
        assert (result.margin_a > 0, result.margin_b > 0) == signs
        assert result.passed is False
    sisters.update(a=frozenset("b"), b=frozenset("a"))
    matrix = np.eye(5) * 0.5
    matrix[0, 1] = 0.8
    result = mt.identity_check(matrix, units, sisters)["a"]
    assert result.passed is True and result.sister_beats is True
    matrix[0, 2] = 0.5
    result = mt.identity_check(matrix, units, sisters)["a"]
    assert result.margin_b == 0 and result.passed is False
    result = mt.identity_check(matrix.T, units, sisters)["a"]
    assert result.margin_a == 0 and result.passed is False


def test_t6_jackknife():
    """T6, mutant lines 537–539. Separate dataset weights and shared deletions."""
    cluster_a = ("A:0", "A:1", "A:2")
    cluster_b = ("B:0", "B:1")
    deletions = dict(zip(cluster_a + cluster_b, [0.2, 0.5, 0.8, 0.1, 0.7], strict=True))
    expected_se = math.sqrt(0.21)
    expected_q = 6.313751514675
    expected_lower = 0.7 - expected_q * expected_se
    result, q = mt.stage_jackknife(0.7, deletions, cluster_a, cluster_b)
    assert q == pytest.approx(expected_q)
    assert result.se == pytest.approx(expected_se)
    assert result.lo == pytest.approx(expected_lower)

    values = {
        "u": np.array([[2.0, 6.0], [4.0, 8.0]]),
        "v": np.array([[5.0, 1.0], [1.0, 5.0], [1.0, 5.0]]),
    }
    replicates = {"u": ("shared", "one"), "v": ("shared", "two", "three")}
    np.testing.assert_array_equal(
        mt.window_means(values, replicates, ("u", "v"), "shared")[0],
        [[4.0, 8.0], [1.0, 5.0]],
    )
    constant = np.ones(120)
    ranks = np.arange(120)
    missing = mt.profile_matrix(constant[None, :], ranks[None, :])[0, 0]
    result, _ = mt.stage_jackknife(0.7, deletions | {"A:1": missing}, cluster_a, cluster_b)
    assert math.isnan(result.se) and math.isnan(result.lo)

    # With r0 removed in A, its u profile is constant while the full profile varies.
    g = np.arange(1.0, 121.0)
    zero = np.zeros(120)
    a = _replicated([g, zero], 2)
    a[0, 0] = 2 * g
    a[0, 1] = 1
    b = _replicated([g, zero], 2)
    rows = _record_rows(mt.analyze([_stage((a, b))]), "windows")
    assert float(rows[0]["s_self"]) == pytest.approx(1.0)
    assert rows[0]["se_jk"] == rows[0]["lower"] == ""


@pytest.mark.parametrize(
    ("reference", "n", "rivals", "s", "lower", "passed", "expected"),
    [
        (False, 0, False, np.nan, np.nan, None, ("not assessable", "no_stage_reference")),
        (True, 99, True, 1.0, 1.0, True, ("not assessable", "few_genes")),
        (True, 99, False, np.nan, np.nan, None, ("not assessable", "few_genes;no_non_sister")),
        (True, 100, False, np.nan, np.nan, None, ("not assessable", "no_non_sister")),
        (
            True,
            100,
            True,
            np.nan,
            np.nan,
            None,
            ("not assessable", "s_self_undefined;identity_undefined;bound_undefined"),
        ),
        (True, 100, True, 0.1, np.nan, False, ("not assessable", "bound_undefined")),
        (True, 100, True, 0.1, 0.1, None, ("not assessable", "identity_undefined")),
        (True, 100, True, 0.0, -1.0, False, ("not conserved", "")),
        (True, 100, True, 0.0, np.nan, False, ("not assessable", "bound_undefined")),
        (True, 100, True, -0.5, -1.0, None, ("not assessable", "identity_undefined")),
        (True, 100, True, 0.5, 0.1, True, ("conserved", "")),
        (True, 100, True, 0.5, 0.0, True, ("weak", "bound_not_positive")),
        (True, 100, True, 0.5, 0.1, False, ("weak", "lost_to_non_sister")),
        (True, 100, True, 0.5, 0.0, False, ("weak", "lost_to_non_sister;bound_not_positive")),
    ],
)
def test_t7_outcome(reference, n, rivals, s, lower, passed, expected):
    """T7, mutant lines 534–535, 540, 556 and review R05. Outcome precedence and exact reasons."""
    assert mt.outcome(reference, n, rivals, s, lower, passed) == expected


@pytest.mark.parametrize(
    ("status", "reason", "tier", "ab", "pair", "expected"),
    [
        ("weak", "", "primary", False, False, True),
        ("not assessable", "few_genes", "primary", False, False, True),
        ("conserved", "", "primary", False, False, False),
        ("weak", "", "sensitivity_only", False, False, False),
        ("not assessable", "no_stage_reference", "primary", False, False, False),
        ("not assessable", "no_non_sister", "primary", True, False, False),
        ("not assessable", "few_genes;no_non_sister", "primary", True, False, False),
        ("reversed", "", "sensitivity_only", False, True, True),
        ("consistent", "", "primary", False, True, False),
        ("not conserved", "", "primary", False, False, True),
        ("weak", "", "primary", False, True, True),
    ],
)
def test_t7_author_list(status, reason, tier, ab, pair, expected):
    """T7, mutant lines 557, 561–564, 613–614. Window and pair author-list rules."""
    assert mt.author_list(status, reason, tier, canonical_ab=ab, pair=pair) is expected


def test_t8_zero_sigma():
    """T8, mutant lines 542–543. Zero sigma takes precedence across both datasets."""
    m_a = np.array([[0.0, 0.0, 0.0], [2.0, 3.0, 4.0]])
    m_b = np.array([[0.0, 0.0, 0.0], [0.0, 3.0, 4.0]])
    sigma = (np.array([0.0, 1.0, 1.0]), np.array([1.0, 0.0, 1.0]))
    flags = mt.stage_gene_filter((m_a, m_b), sigma)
    assert flags.kept.tolist() == [False, False, True]
    assert flags.reasons.tolist() == ["sigma0", "sigma0", ""]
    assert flags.sigma0[0].sum() == flags.sigma0[1].sum() == 1
    assert pd.isna(flags.constant[0][0]) and flags.constant[1][0]
    a = mt.contrasts(m_a, np.array([2, 2]), sigma[0])
    assert np.isnan(a.y[:, 0]).all() and np.isnan(a.z[:, 0]).all()


def test_t9_marker_lists():
    """T9, mutant lines 544–545. Inclusive calls, ordering, caps, and nulls."""
    genes = tuple(f"G{i:02d}" for i in range(28))
    z_a = np.array([[3.0] * 22 + [-3.0, 5.0, 3.0, 2.0, 1.0, 0.0], [0.0] * 28, [-3.0] * 28])
    z_b = np.array([[3.0] * 22 + [-3.0, -3.0, 0.0, 3.0, 1.0, 0.0], [0.0] * 28, [-5.0] * 28])
    z_a[0, 27], z_b[0, 27] = -6.0, 6.0
    expected_conserved = list(genes[:20])
    expected_discordant = [genes[27], genes[23]]
    result = mt.marker_lists(
        ("a", "b", "c"), (z_a, z_b), genes, dict(zip(genes, genes, strict=True))
    )
    counts, rows = result["a"]
    assert counts == {
        "n_cons_up": 22,
        "n_cons_down": 1,
        "n_discordant": 2,
        "null_cons_median": 1.0,
        "null_cons_max": 2.0,
    }
    assert [r["wbgene"] for r in rows if r["kind"] == "conserved"] == expected_conserved
    assert [r["wbgene"] for r in rows if r["kind"] == "discordant"] == expected_discordant
    assert rows[0]["stouffer"] == pytest.approx(6 / math.sqrt(2))
    assert rows[20]["stouffer"] == 0


def test_t12_stage_constant():
    """T12, mutant lines 527–528. Normalized range above tolerance survives scaling."""
    m = np.array([[0.0, 1.0, 0.0], [1e-6, np.nextafter(1.0, 2.0), 2e-12]])
    sigma = np.ones(3)
    expected = [True, False, True]
    assert mt.stage_gene_filter((m, m), (sigma, sigma)).kept.tolist() == expected
    assert mt.stage_gene_filter((m, 0.1 * m), (sigma, 0.1 * sigma)).kept.tolist() == expected


def test_t13_round_trip(tmp_path):
    """T13, mutant line 549. Exact binary64 replay including a decision boundary."""
    fixtures = [
        ("marker_z.tsv", "z", [3.0, -3.0]),
        ("marker_profiles.tsv", "s", [0.1234567891234, 0.1234567891235]),
        ("marker_windows.tsv", "lower", [0.0]),
    ]
    for name, column, expected in fixtures:
        frame = mt._output_frame(name, [{column: x} for x in [*expected, np.nan]])
        path = tmp_path / name
        write_tsv(frame, path)
        cells = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)[column].tolist()
        assert [float(cell) for cell in cells[:-1]] == expected
        assert cells[-1] == ""


def test_t19_best_match():
    """T19, mutant line 623. Best-match ties, missing scores, undecided sister flag."""
    scores = np.array([[0.6, 0.6, np.nan], [0.6, 0.3, np.nan], [np.nan, np.nan, np.nan]])
    units = ("b", "a", "c")
    sisters = {"a": frozenset("c"), "b": frozenset(), "c": frozenset("a")}
    checks = mt.identity_check(scores, units, sisters)
    assert checks["b"].best_a == checks["b"].best_b == "a"
    assert checks["c"].best_a is None and checks["c"].best_b is None
    assert checks["a"].sister_beats is None


def _stage(
    values,
    *,
    segment="cl",
    stage_a="15",
    units=None,
    sigma=None,
    sisters=(),
    replicate_names=None,
    tier="primary",
):
    n_windows, _, n_genes = values[0].shape
    units = units or tuple(f"U{i:04d}" for i in range(n_windows))
    genes = tuple(f"Gene{i:03d}" for i in range(n_genes))
    if sigma is None:
        sigma = (np.ones(n_genes), np.ones(n_genes))
    if replicate_names is None:
        replicate_names = tuple(tuple(f"r{i}" for i in range(v.shape[1])) for v in values)
    return mt.Stage(
        segment=segment,
        stage_a=stage_a,
        windows=units,
        metadata={u: {"tier": tier, "status_0c2": tier, "same_partition": None} for u in units},
        sisters={
            u: frozenset(b if u == a else a for a, b in sisters if u in (a, b)) for u in units
        },
        replicates=tuple(dict.fromkeys(units, labels) for labels in replicate_names),
        values=tuple(dict(zip(units, side, strict=True)) for side in values),
        sigma=sigma,
        genes=genes,
        names={g: f"name-{g}" for g in genes},
    )


def _replicated(means, n):
    return np.repeat(np.array(means)[:, None, :], n, axis=1)


def _record_rows(tables, name):
    return tables[f"marker_{name}.tsv"].to_dict("records")


def test_t7_canonical_stage(monkeypatch):
    """T7, mutant lines 541, 555, 557, 561. AB reuses the signed pair result."""
    # Reversal and exact zero are independent of replicate deletion on these fixtures.
    g = np.arange(1.0, 121.0)
    x = np.tile([1.0, 2.0, 3.0, 4.0], 30)
    z = np.tile([3.0, 1.0, 4.0, 2.0], 30)
    pair = ("U0001", "U0098")
    expected = [
        (g, -g, -1.0, True, "U0098", "reversed"),
        (x, z, 0.0, False, "U0001", "reversed"),
        (g, g, 1.0, False, "U0001", "consistent"),
    ]
    monkeypatch.setattr(mt, "identity_check", lambda *a, **k: pytest.fail("AB called identity"))
    for a, b, p, beats, best, status in expected:
        stage = _stage(
            (_replicated([a, np.zeros(120)], 5), _replicated([b, np.zeros(120)], 4)),
            segment="tc",
            stage_a="2",
            units=pair,
            sisters=(pair,),
        )
        tables = mt.analyze([stage])
        [win], [duo] = _record_rows(tables, "windows"), _record_rows(tables, "pairs")
        assert (win["unit_id"], win["partner_id"], win["reason"]) == (*pair, "no_non_sister")
        assert win["outcome"] == "not assessable" and win["author_list"] is False
        assert duo["status"] == status and duo["author_list"] is (status != "consistent")
        assert float(win["s_self"]) == pytest.approx(p)
        assert (win["s_self"], win["se_jk"], win["lower"]) == (duo["p"], duo["se_jk"], duo["lower"])
        assert win["best_a"] == win["best_b"] == best
        assert win["sister_beats"] is beats
        assert win["identity_pass"] is None and win["stability_num"] is None
        assert win["margin_a"] == win["margin_b"] == win["stability"] == ""
        assert [float(r["s"]) for r in _record_rows(tables, "profiles")] == pytest.approx(
            [p, -p, -p, p]
        )
        assert {r["row_kind"] for r in _record_rows(tables, "jackknife")} == {"pair"}


def test_t10_generic_exact_tie(monkeypatch):
    """T10, mutant lines 554, 560. z can split a tie and y preserves it."""
    sigma = np.arange(1, 121) / 100
    means = np.stack([sigma, np.zeros(120), np.zeros(120)])
    effects = tuple(mt.contrasts(means, np.full(3, n), sigma) for n in (5, 4))
    expected = np.ones(120)
    for side in effects:
        np.testing.assert_array_equal(side.y[0], expected)
    assert len(np.unique(effects[0].z[0])) > 1
    assert len(np.unique(effects[1].z[0])) > 1
    monkeypatch.setattr(mt, "spearmanr", lambda *args: pytest.fail("constant Spearman input"))
    assert np.isnan(mt._stage_profiles(effects, np.ones(120, dtype=bool))).all()


def test_t10_near_tie_and_one_ulp():
    """T10, mutant lines 554, 559. Adjacent y values can merge in z."""
    a = np.r_[0.15, np.nextafter(0.15, 1.0), np.arange(1.0, 119.0)]
    b = np.r_[0.13, 0.15, np.arange(1.0, 119.0)]
    zeros = np.zeros(120)
    counts = np.full(3, 5)
    effects = tuple(
        mt.contrasts(np.stack([side, zeros, zeros]), counts, np.ones(120)) for side in (a, b)
    )
    assert effects[0].y[0, 0] < effects[0].y[0, 1]
    assert effects[0].z[0, 0] == effects[0].z[0, 1]
    scaled_y = effects[0].y[0] / math.sqrt(1.5 / 5)
    assert scaled_y[0] == scaled_y[1]
    score = mt._stage_profiles(effects, np.ones(120, dtype=bool))[0, 0]
    assert score == pytest.approx(1.0)
    assert score - spearmanr(effects[0].z[0], effects[1].z[0]).statistic > 1e-7

    ulp = np.array([1.0, np.nextafter(1.0, 2.0)] * 60)
    assert mt.profile_matrix(ulp[None, :], ulp[None, :])[0, 0] == pytest.approx(1.0)


def test_t10_pair_contrasts():
    """T10, mutant lines 546–548. Scale invariance, pair filter, and its active labels."""
    g = np.arange(1.0, 121.0)
    a = np.r_[g, 0.0]
    b = np.r_[g, 0.0]
    zeros = np.zeros(121)
    pair = ("U0000", "U0001")
    per_gene_scale = np.r_[1.0 / g**2, 1.0]
    means = (np.stack([a, zeros, np.ones(121)]), np.stack([b, zeros, np.ones(121)]))
    mask = np.ones(121, dtype=bool)
    expected_mask = [True] * 120 + [False]
    expected_score, expected_q = 1.0, 6.313751514675
    transformed = (means[0], means[1] * per_gene_scale)
    original, keep = mt.pair_contrasts(means, (np.ones(121), np.ones(121)), 0, 1, mask)
    adjusted, keep_adjusted = mt.pair_contrasts(
        transformed, (np.ones(121), per_gene_scale), 0, 1, mask
    )
    assert (transformed[1][0, 0] - transformed[1][1, 0]) > (
        transformed[1][0, 119] - transformed[1][1, 119]
    )
    assert keep.tolist() == keep_adjusted.tolist() == expected_mask
    assert mt._spearman(original[0][keep], original[1][keep]) == pytest.approx(expected_score)
    assert mt._spearman(adjusted[0][keep], adjusted[1][keep]) == pytest.approx(expected_score)

    for sign, status in [(1, "consistent"), (-1, "reversed")]:
        stage = _stage(
            (_replicated(means[0], 3), _replicated(sign * means[1], 2)),
            sisters=(pair,),
            tier="sensitivity_only",
        )
        stage.replicates[0]["U0002"] = ("only-third-a", "r1", "r2")
        stage.replicates[1]["U0002"] = ("only-third-b", "r1")
        tables = mt.analyze([stage])
        [row] = _record_rows(tables, "pairs")
        assert row["status"] == status and int(row["n_genes"]) == 120
        assert row["author_list"] is (status == "reversed")
        assert float(row["p"]) == pytest.approx(sign * expected_score)
        assert float(row["q"]) == pytest.approx(expected_q)
        deletions = [r for r in _record_rows(tables, "jackknife") if r["row_kind"] == "pair"]
        assert len(deletions) == 5
        assert {r["replicate"] for r in deletions} == {"r0", "r1", "r2"}


def test_t10_pair_status_and_canonical_undefined():
    """T10. Nonfinite pair reasons, zero boundaries, and equality with AB self."""
    for n, p, lower, result in [
        (120, np.nan, np.nan, ("not assessable", "p_undefined;bound_undefined")),
        (120, -0.2, np.nan, ("not assessable", "bound_undefined")),
        (120, 0.0, 0.0, ("reversed", "")),
        (120, 0.2, 0.0, ("weak", "")),
        (99, np.nan, np.nan, ("not assessable", "few_genes")),
    ]:
        assert mt._pair_status(n, p, lower) == result
    pair = ("U0001", "U0098")
    g = np.arange(1.0, 121.0)
    zero = np.zeros(120)
    for sigma, expected in [(np.ones(120), 1.0), (g, None)]:
        stage = _stage(
            (_replicated([g, zero], 5), _replicated([g, zero], 4)),
            segment="tc",
            stage_a="2",
            units=pair,
            sisters=(pair,),
            sigma=(sigma, sigma),
        )
        tables = mt.analyze([stage])
        [row], [window] = _record_rows(tables, "pairs"), _record_rows(tables, "windows")
        assert row["p"] == window["s_self"]
        if expected is None:
            assert row["p"] == row["se_jk"] == row["lower"] == ""
            assert row["reason"] == "p_undefined;bound_undefined"
            assert all(r["s"] == "" for r in _record_rows(tables, "profiles"))
        else:
            assert float(row["p"]) == pytest.approx(expected)

    stage = _stage(
        (_replicated([g, zero], 3), _replicated([-g, zero], 2)), sisters=(("U0000", "U0001"),)
    )
    stage.values[1]["U0000"][0] = -2 * g + 1
    stage.values[1]["U0000"][1] = -1
    [row] = _record_rows(mt.analyze([stage]), "pairs")
    assert float(row["p"]) == pytest.approx(-1.0)
    assert row["reason"] == "bound_undefined"
    assert row["status"] == "not assessable"


def test_t11_stability():
    """T11. A deletion with undefined identity is not in the denominator."""
    units = ("a", "b")
    sisters = {u: frozenset() for u in units}
    sample_matrices = [
        np.array([[0.8, 0.2], [0.1, 0.9]]),
        np.array([[0.8, 0.9], [0.1, 0.9]]),
        np.array([[0.8, 0.2], [np.nan, 0.9]]),
        np.array([[0.8, 0.2], [0.1, 0.9]]),
    ]
    expected = (2, 3, 2 / 3)
    checks = (mt.identity_check(matrix, units, sisters)["a"] for matrix in sample_matrices)
    assert mt._stability(checks) == expected


def test_t16_frozen_masks(monkeypatch):
    """T16, mutant lines 552–553. Both masks and scored vector lengths stay frozen."""
    g = np.arange(1.0, 121.0)
    zero = np.zeros(120)
    a = _replicated([g, -g, g / 3], 2)
    b = a.copy()
    # Deleting r0 in A makes gene 0 equal in the pair and constant across the stage.
    a[:, 1, 0] = 0
    stage = _stage((a, b), sisters=(("U0000", "U0001"),))
    expected_length = 120
    expected_calls = 5 * 9 + 5
    original = mt._spearman
    lengths = []

    def spy(x, y):
        lengths.append((len(x), len(y)))
        return original(x, y)

    monkeypatch.setattr(mt, "_spearman", spy)
    tables = mt.analyze([stage])
    [pair] = _record_rows(tables, "pairs")
    assert pair["n_genes"] == expected_length
    assert {r["n_genes"] for r in _record_rows(tables, "windows")} == {expected_length}
    assert lengths == [(expected_length, expected_length)] * expected_calls
    assert zero[0] == a[0, 1, 0] == a[1, 1, 0] == a[2, 1, 0]


def _margin_fixture():
    g = np.arange(120)
    a = np.array(
        [
            [np.sin((u + 1) * g / 11 + r * 0.7) + np.cos(g * (r + 1) / 19 + u) for r in range(3)]
            for u in range(3)
        ]
    )
    b = np.array(
        [
            [
                np.sin((u + 1) * g / 11 + r * 0.86) + np.cos(g * (r + 1) / 17 + u * 0.82)
                for r in range(2)
            ]
            for u in range(3)
        ]
    )
    return a, b


def test_t17_stage_clusters():
    """T17, mutant line 621. Another stage's clusters cannot affect this bound."""
    a, b = _margin_fixture()
    first = _stage((a, b))
    second = _stage((a, b), stage_a="28", replicate_names=(("other", "r1", "r2"), ("r0", "r1")))
    expected_se = 0.32285331034361475
    tables = mt.analyze([first, second])
    win = next(
        r
        for r in _record_rows(tables, "windows")
        if r["stage_a"] == "15" and r["unit_id"] == "U0000"
    )
    assert float(win["se_jk"]) == pytest.approx(expected_se, abs=1e-14)
    assert (win["k_a"], win["k_b"]) == (3, 2)
    assert all(
        r["replicate"] != "other" for r in _record_rows(tables, "jackknife") if r["stage_a"] == "15"
    )


def test_t18_margin_ses(monkeypatch):
    """T18, mutant line 622. Both sides vary and the maximizing rivals switch."""
    expected_delete = np.array(
        [
            [0.7433155080213903, 0.6379748593652337],
            [0.873449545107299, 0.7654976040002777],
            [1.221216751163275, 1.2849295089936799],
            [1.067942218209598, 1.036349746510174],
            [0.48763108549204803, 0.47372039724980897],
        ]
    )
    expected_margins = [1.1188554760747271, 1.0422112646711574]
    expected_se = [0.4069186739695815, 0.48551064314469283]
    expected_rivals = [(2, 1), (2, 1), (1, 2), (1, 2), (2, 1)]
    matrices = []
    real_profiles = mt.profile_matrix

    def capture_rivals(a, b):
        scores = real_profiles(a, b)
        matrices.append(scores)
        return scores

    monkeypatch.setattr(mt, "profile_matrix", capture_rivals)
    a, b = _margin_fixture()
    tables = mt.analyze([_stage((a, b))])
    assert [(1 + s[1:, 0].argmax(), 1 + s[0, 1:].argmax()) for s in matrices[1:]] == expected_rivals
    win = next(r for r in _record_rows(tables, "windows") if r["unit_id"] == "U0000")
    ds = [r for r in _record_rows(tables, "jackknife") if r["unit_id"] == "U0000"]
    assert [float(win[f"margin_{side}"]) for side in "ab"] == pytest.approx(expected_margins)
    assert [float(win[f"se_margin_{side}"]) for side in "ab"] == pytest.approx(expected_se)
    np.testing.assert_allclose(
        [[float(r["margin_a"]), float(r["margin_b"])] for r in ds],
        expected_delete,
        atol=1e-14,
        rtol=0,
    )
    assert np.var(expected_delete[:3], axis=0).min() > 0
    assert np.var(expected_delete[3:], axis=0).min() > 0


_INPUT_EXPR = "derived/expr0c2"
_INPUT_CENSUS = "derived/census0c1"
_INPUT_ONTOLOGY = "derived/ontology/sulston_cells.tsv"
_INPUT_ANCHORS = f"{_INPUT_EXPR}/anchor_sets.tsv"
_INPUT_REPLICATES = f"{_INPUT_EXPR}/replicates.tsv"
_INPUT_GROUPS = f"{_INPUT_EXPR}/gene_groups.tsv"
_INPUT_NOISE = f"{_INPUT_EXPR}/noise_ceiling.tsv"
_INPUT_SECOND_PB = f"{_INPUT_EXPR}/pseudobulk_cl_large.tsv"
_INPUT_FIRST_PB = f"{_INPUT_EXPR}/pseudobulk_cl_cole.tsv"
_INPUT_BRACKET_PB = f"{_INPUT_EXPR}/pseudobulk_tc_tintori.tsv"
_INPUT_PB_KEYS = ("unit_id", "stage_a", "stage_b", "replicate")
_INPUT_SIGMA_KEYS = ("segment", "dataset", "anchor_set", "wbgene")
_INPUT_ANCHOR_COLUMNS = (
    "segment",
    "unit_id",
    "stage_a",
    "stage_b",
    "status_0c1",
    "status_0c2",
    "in_gene_windows",
    "in_tc_primary",
    "in_cl_candidate",
    "in_cl_with_sensitivity",
    "same_partition",
)
_INPUT_REPLICATE_COLUMNS = (
    "segment",
    "dataset",
    "unit_id",
    "stage_a",
    "stage_b",
    "status_0c2",
    "in_tc_primary",
    "in_cl_candidate",
    "in_cl_with_sensitivity",
    "same_partition",
    "replicate",
    "n_obs",
    "weight_sum",
    "n_rescaled_labels",
)
_INPUT_GENE_COLUMNS = ("wbgene", "public_name", "group_tc", "group_cl", "eval_reason")
_INPUT_MARKERS = {
    "WBGene00000561": "cnd-1",
    "WBGene00000857": "cwn-1",
    "WBGene00007776": "dmd-4",
    "WBGene00012436": "flh-3",
    "WBGene00001974": "hmg-4",
    "WBGene00002990": "lin-1",
    "WBGene00004862": "sma-9",
    "WBGene00009743": "sptf-1",
    "WBGene00006543": "tbx-2",
    "WBGene00006775": "unc-39",
}
_INPUT_TC_MARKERS = {"WBGene00012436", "WBGene00001974", "WBGene00004862"}
_INPUT_DEFAULT_GENES = ("WBGene00000001", "WBGene00000002")
_INPUT_EVALUATION = "WBGene00099999"


def _input_tsv(rows):
    buffer = io.StringIO(newline="")
    csv.writer(buffer, delimiter="\t", lineterminator="\n").writerows(rows)
    return buffer.getvalue().encode()


def marker_fixture(tmp_path, *, genes=_INPUT_DEFAULT_GENES):
    """Write synthetic §4 inputs with the frozen producer schemas and no pins."""
    data_root = tmp_path / "data"
    contents = {}
    anchor_rows = [_INPUT_ANCHOR_COLUMNS]
    replicate_rows = [_INPUT_REPLICATE_COLUMNS]
    windows = {
        "cl": [
            ("U0120", "15", "", "MSaaa", "primary"),
            ("U0121", "15", "", "MSaap|MSpap", "sensitivity_only"),
            ("U0122", "15", "", "E", "primary"),
        ],
        "tc": [
            ("U0097", "1-cell", "1", "P0", "primary"),
            ("U0001", "2-cell", "2", "AB", "primary"),
            ("U0098", "2-cell", "2", "P1", "primary"),
            ("U0060", "8-cell", "8", "C", "primary"),
            ("U0100", "8-cell", "8", "P3", "primary"),
            ("U0071", "8-cell", "8", "E", "primary"),
            ("U0079", "8-cell", "8", "MS", "primary"),
            ("U0031", "8-cell", "8", "ABal|ABar", "primary"),
            ("U0600", "16-cell", "15|28", "ABala", "bracket"),
        ],
    }
    datasets = {"cl": ("cole", "large"), "tc": ("tintori", "cole")}
    census = {"cl": "unitwin_cole_large.tsv", "tc": "unitwin_tintori_cole.tsv"}
    noise_rows = [
        (
            *_INPUT_SIGMA_KEYS,
            "sigma",
            "n_windows",
            "n_replicates",
            "sigma_on",
            "n_windows_on",
            "n_replicates_on",
        )
    ]
    for seg, entries in windows.items():
        contents[f"{_INPUT_CENSUS}/{census[seg]}"] = _input_tsv(
            [("unit_id", "cells", "unused"), *((u, c, "ignored") for u, _, _, c, _ in entries)]
        )
        markers = tuple(m for m in _INPUT_MARKERS if seg == "cl" or m in _INPUT_TC_MARKERS)
        pseudobulk = {}
        for window_index, (unit, stage, stage_b, _cells, status) in enumerate(entries):
            flags = (
                "true" if seg == "tc" and status == "primary" else "false",
                "true" if seg == "cl" and status == "primary" else "false",
                "true" if seg == "cl" else "false",
            )
            same_partition = "true" if seg == "cl" else ""
            anchor_rows.append(
                (seg, unit, stage, stage_b, status, status, "true", *flags, same_partition)
            )
            for side, dataset in enumerate(datasets[seg]):
                if window_index == 0:
                    pb_rows = [(*_INPUT_PB_KEYS, *genes, *markers, _INPUT_EVALUATION)]
                else:
                    pb_rows = pseudobulk[dataset]
                if status == "bracket":
                    reps = ("bracket\nreplicate",)
                    pb_rows.insert(1, ())
                    pb_rows.insert(
                        2,
                        (
                            unit,
                            stage,
                            stage_b,
                            reps[0],
                            *(("LEAK",) * (len(genes) + len(markers) + 1)),
                        ),
                    )
                    pb_rows.insert(3, ())
                else:
                    reps = ("001", "NA", "003") if window_index % 2 == 0 else ("001", "NA")
                    for rep_index, rep in enumerate(reps):
                        values = [
                            1 + 100 * side + (window_index + 1) * (gene_index + 1) + rep_index
                            for gene_index in range(len(genes))
                        ]
                        pb_rows.append(
                            (unit, stage, stage_b, rep, *values, *(("LEAK",) * (len(markers) + 1)))
                        )
                for rep in reps:
                    replicate_rows.append(
                        (
                            seg,
                            dataset,
                            unit,
                            stage,
                            stage_b,
                            status,
                            *flags,
                            same_partition,
                            rep,
                            "1",
                            "1",
                            "0",
                        )
                    )
                pseudobulk[dataset] = pb_rows
        for side, dataset in enumerate(datasets[seg]):
            contents[f"{_INPUT_EXPR}/pseudobulk_{seg}_{dataset}.tsv"] = _input_tsv(
                pseudobulk[dataset]
            )
            for anchor_set in ("candidate", "with_sensitivity") if seg == "cl" else ("primary",):
                for index, gene in enumerate(genes):
                    sigma = 100 * (seg == "cl") + 10 * side + index + 1
                    if anchor_set == "candidate":
                        sigma += 1_000
                    noise_rows.append((seg, dataset, anchor_set, gene, sigma, 3, 9, "UNUSED", 3, 9))
                for excluded in (*markers, _INPUT_EVALUATION):
                    noise_rows.append(
                        (seg, dataset, anchor_set, excluded, "LEAK", 3, 9, "UNUSED", 3, 9)
                    )
    contents[_INPUT_ANCHORS] = _input_tsv(anchor_rows)
    contents[_INPUT_REPLICATES] = _input_tsv(replicate_rows)
    contents[_INPUT_NOISE] = _input_tsv(noise_rows)
    contents[_INPUT_GROUPS] = _input_tsv(
        [
            (*_INPUT_GENE_COLUMNS, "unused"),
            *(
                (g, f"test-{i}", "estimation", "estimation", "", "ignored")
                for i, g in enumerate(genes)
            ),
            *(
                (
                    g,
                    name,
                    "estimation" if g in _INPUT_TC_MARKERS else "not_expressed",
                    "estimation",
                    "",
                    "ignored",
                )
                for g, name in _INPUT_MARKERS.items()
            ),
            (_INPUT_EVALUATION, "eval", "evaluation", "evaluation", "held_out", "ignored"),
        ]
    )
    contents[_INPUT_ONTOLOGY] = _input_tsv(
        [
            ("name", "parent", "unused"),
            ("P0", "", "ignored"),
            ("AB", "P0", "ignored"),
            ("P1", "P0", "ignored"),
            ("P2", "P1", "ignored"),
            ("P3", "P2", "ignored"),
            ("C", "P2", "ignored"),
            ("EMS", "P1", "ignored"),
            ("E", "EMS", "ignored"),
            ("MS", "EMS", "ignored"),
            ("MSaa", "MS", "ignored"),
            ("MSpa", "MS", "ignored"),
            ("MSaaa", "MSaa", "ignored"),
            ("MSaap", "MSaa", "ignored"),
            ("MSpap", "MSpa", "ignored"),
            ("ABal", "AB", "ignored"),
            ("ABar", "AB", "ignored"),
            ("ABala", "ABal", "ignored"),
        ]
    )
    for relative, payload in contents.items():
        path = data_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    return data_root, {
        relative: hashlib.sha256(payload).hexdigest() for relative, payload in contents.items()
    }


def _input_replace(data_root, pins, relative, change):
    path = data_root / relative
    payload = change(path.read_bytes())
    path.write_bytes(payload)
    pins[relative] = hashlib.sha256(payload).hexdigest()
    return payload


def _input_parser_spy(monkeypatch, module, calls, *, aliases=True):
    readers = (module.pd.read_csv, module.pd.read_table)

    def instrument(reader):
        def watched(source, *args, **kwargs):
            calls.append((hashlib.sha256(source.getvalue()).hexdigest(), kwargs.copy()))
            return reader(source, *args, **kwargs)

        return watched

    wrapped = tuple(instrument(reader) for reader in readers)
    if aliases:
        for name, obj in tuple(vars(module).items()):
            for reader, watcher in zip(readers, wrapped, strict=True):
                if obj is reader:
                    monkeypatch.setattr(module, name, watcher)
    monkeypatch.setattr(module.pd, "read_csv", wrapped[0])
    monkeypatch.setattr(module.pd, "read_table", wrapped[1])


def _input_key_columns():
    return {
        _INPUT_ANCHORS: set(_INPUT_ANCHOR_COLUMNS),
        _INPUT_REPLICATES: set(_INPUT_REPLICATE_COLUMNS),
        _INPUT_GROUPS: set(_INPUT_GENE_COLUMNS),
        _INPUT_ONTOLOGY: {"name", "parent"},
        f"{_INPUT_CENSUS}/unitwin_cole_large.tsv": {"unit_id", "cells"},
        f"{_INPUT_CENSUS}/unitwin_tintori_cole.tsv": {"unit_id", "cells"},
        **{
            f"{_INPUT_EXPR}/pseudobulk_{segment}_{dataset}.tsv": set(_INPUT_PB_KEYS)
            for segment, datasets in {"cl": ("cole", "large"), "tc": ("tintori", "cole")}.items()
            for dataset in datasets
        },
        _INPUT_NOISE: set(_INPUT_SIGMA_KEYS),
    }


def _assert_input_key_calls(calls, pins, allowed):
    paths = {digest: path for path, digest in pins.items()}
    count = Counter()
    headers = Counter()
    for digest, kwargs in calls:
        assert digest in paths, "parser call did not receive a fixture snapshot"
        path = paths[digest]
        assert kwargs["sep"] == "\t"
        assert kwargs["engine"] == "c"
        assert kwargs["dtype"] is str
        assert kwargs["keep_default_na"] is False
        assert kwargs["skip_blank_lines"] is False
        if kwargs.get("header", "infer") is None:
            assert kwargs.get("nrows") == 1
            assert "skiprows" not in kwargs
            headers[path] += 1
        else:
            assert set(kwargs.get("usecols") or ()) == allowed[path], path
            assert "skiprows" not in kwargs
            count[path] += 1
    assert set(count) == set(allowed), "missing key-column parser call"
    assert headers == Counter({path: 1 for path in allowed})


def _assert_input_value_calls(calls, pins):
    keys = _input_key_columns()
    paths = {digest: path for path, digest in pins.items()}
    expected = {
        _INPUT_FIRST_PB: set(),
        _INPUT_SECOND_PB: set(),
        _INPUT_BRACKET_PB: {1, 2, 3},
        f"{_INPUT_EXPR}/pseudobulk_tc_cole.tsv": {1, 2, 3},
        # Each cl dataset has candidate then with_sensitivity, each of 13 records.
        # The first two records are estimation genes in every set. Each tc set has 6.
        _INPUT_NOISE: set(range(1, 65)) - {14, 15, 40, 41, 53, 54, 59, 60},
    }
    seen = set()
    for digest, kwargs in calls:
        assert digest in paths, "parser call did not receive a fixture snapshot"
        path = paths[digest]
        assert path in expected, f"unexpected value-pass input {path}"
        seen.add(path)
        values = {"sigma"} if path == _INPUT_NOISE else set(_INPUT_DEFAULT_GENES)
        assert set(kwargs.get("usecols") or ()) == keys[path] | values, path
        assert kwargs.get("skiprows") is not None, path
        assert set(kwargs["skiprows"]) == expected[path], path
        assert kwargs["dtype"] == dict.fromkeys(keys[path], str) | dict.fromkeys(values, float)
        assert kwargs["sep"] == "\t"
        assert kwargs["engine"] == "c"
        assert kwargs["keep_default_na"] is False
        assert kwargs["skip_blank_lines"] is False
    assert seen == set(expected), "missing value-pass input"


def _input_tree(root):
    return {p.relative_to(root): None if p.is_dir() else p.read_bytes() for p in root.rglob("*")}


def _input_marker_names(path):
    return {entry.name for entry in path.glob("marker0d*")}


def test_t3_row_safe_parser_and_dry_run(tmp_path, monkeypatch):
    """r16 T3 l500, W1, mutants l529–530, l577–578, l595–596, l603–604, l610, l619."""
    data_root, approved = marker_fixture(tmp_path)
    assert len(set(approved.values())) == len(approved)
    real_derived = markertest.DERIVED_DIR
    real_before = _input_marker_names(real_derived)
    monkeypatch.setattr(markertest, "DERIVED_DIR", data_root / "derived")
    assert not (data_root / "derived/marker0d_pins.tsv").exists()
    tree_before = _input_tree(tmp_path)
    calls = []
    _input_parser_spy(monkeypatch, markertest, calls)

    summary = markertest.dry_run(data_root)
    _assert_input_key_calls(calls, approved, _input_key_columns())
    assert set(summary) == set(approved)
    for path, item in summary.items():
        assert item == {
            "records": len(
                list(csv.reader(io.StringIO((data_root / path).read_text()), delimiter="\t"))
            )
            - 1,
            "blank_records": 2 if "pseudobulk_tc_" in path else 0,
            "roster_ok": True,
            "sha256": approved[path],
        }
    assert _input_tree(tmp_path) == tree_before
    assert _input_marker_names(real_derived) == real_before
    calls.clear()

    path = data_root / _INPUT_SECOND_PB
    original_payload = path.read_bytes()
    original_read = Path.read_bytes
    read_counts = Counter()
    snapshots = {}
    key_call_counts = []

    def count_read(source):
        if source.is_relative_to(data_root):
            read_counts[source.relative_to(data_root).as_posix()] += 1
        return original_read(source)

    def replace_after_keys():
        key_call_counts.append(len(calls))
        after = original_payload.replace(b"\t102\t103\t", b"\t202\t203\t", 1)
        assert after != original_payload
        path.write_bytes(after)

    def record_snapshot(source, digest):
        snapshots[Path(source).relative_to(data_root).as_posix()] = digest

    monkeypatch.setattr(Path, "read_bytes", count_read)
    stages = markertest.read_inputs(
        data_root, approved, on_snapshot=record_snapshot, before_values=replace_after_keys
    )
    assert len(key_call_counts) == 1
    cut = key_call_counts[0]
    _assert_input_key_calls(calls[:cut], approved, _input_key_columns())
    _assert_input_value_calls(calls[cut:], approved)
    assert read_counts == Counter({p: 1 for p in approved})
    assert snapshots == approved
    cl = next(stage for stage in stages if stage.segment == "cl")
    assert cl.replicates[1]["U0120"] == ("001", "003", "NA")
    assert cl.metadata["U0120"]["stage_b"] == ""
    np.testing.assert_array_equal(cl.values[1]["U0120"], [[102, 103], [104, 105], [103, 104]])
    for stage in stages:
        assert stage.genes == _INPUT_DEFAULT_GENES
        assert all(np.isfinite(values).all() for side in stage.values for values in side.values())
        assert all(np.isfinite(sigma).all() for sigma in stage.sigma)
        assert "U0600" not in stage.windows
    calls.clear()
    with pytest.raises(ChecksumError) as caught:
        markertest.read_inputs(data_root, approved)
    failure = str(caught.value)
    assert path.name in failure
    assert approved[_INPUT_SECOND_PB] in failure
    assert hashlib.sha256(original_read(path)).hexdigest() in failure
    assert all(kwargs["dtype"] is str for _, kwargs in calls)


def test_t3_parser_spy_detects_import_alias(monkeypatch):
    """r16 T3 l500 harness self-check for the l577 parser coverage requirement."""
    module = types.SimpleNamespace(pd=pd, arbitrary_name=pd.read_csv)
    relative = "synthetic.tsv"
    payload = b"key\nvalue\n"
    pins = {relative: hashlib.sha256(payload).hexdigest()}
    options = dict(sep="\t", engine="c", dtype=str, keep_default_na=False, skip_blank_lines=False)
    calls = []
    with monkeypatch.context() as context:
        _input_parser_spy(context, module, calls, aliases=False)
        module.arbitrary_name(io.BytesIO(payload), usecols=["key"], **options)
    with pytest.raises(AssertionError, match="missing key-column parser call"):
        _assert_input_key_calls(calls, pins, {relative: {"key"}})
    with monkeypatch.context() as context:
        _input_parser_spy(context, module, calls)
        module.arbitrary_name(io.BytesIO(payload), header=None, nrows=1, **options)
        module.arbitrary_name(io.BytesIO(payload), usecols=["key"], **options)
    _assert_input_key_calls(calls, pins, {relative: {"key"}})


@pytest.mark.parametrize(
    ("defect", "relative", "error", "message"),
    [
        ("wrong_digest", _INPUT_SECOND_PB, ChecksumError, "SHA-256"),
        ("wrong_digest", _INPUT_GROUPS, ChecksumError, "SHA-256"),
        ("missing_roster", _INPUT_SECOND_PB, DataContractError, "U0120.*15"),
        ("missing_window", _INPUT_REPLICATES, DataContractError, "U0120.*0 replicate"),
        ("few_replicates", _INPUT_REPLICATES, DataContractError, "U0120.*1 replicate"),
        ("duplicate_expected", _INPUT_REPLICATES, DataContractError, "duplicate.*U0120"),
        ("duplicate_file", _INPUT_SECOND_PB, DataContractError, "duplicate.*U0120"),
        ("duplicate_file", _INPUT_BRACKET_PB, DataContractError, "duplicate.*U0600"),
        ("duplicate_header", _INPUT_SECOND_PB, DataContractError, "duplicate.*unit_id"),
        ("missing_gene", _INPUT_SECOND_PB, DataContractError, "WBGene00000001"),
    ],
    ids=[
        "wrong-digest-pb",
        "wrong-digest-metadata",
        "missing-roster",
        "missing-window",
        "few-replicates",
        "duplicate-expected",
        "duplicate-file",
        "duplicate-bracket",
        "duplicate-header",
        "missing-gene",
    ],
)
def test_t3_key_pass_errors_precede_all_values(
    tmp_path, monkeypatch, defect, relative, error, message
):
    """r16 T3 l500 and T7 l504, mutants l565, l583, l618–620."""
    data_root, approved = marker_fixture(tmp_path)
    path = data_root / relative
    if defect == "wrong_digest":
        actual = approved[relative]
        approved[relative] = "0" * 64
    else:

        def corrupt(payload):
            if defect == "duplicate_header":
                return payload.replace(b"unit_id\t", b"unit_id\tunit_id\t", 1)
            if defect == "missing_gene":
                return payload.replace(b"WBGene00000001", b"BAD_GENE", 1)
            if defect == "missing_roster":
                return b"\n".join(payload.split(b"\n")[:1] + payload.split(b"\n")[2:])
            if defect == "duplicate_file" and relative == _INPUT_BRACKET_PB:
                bracket = payload.split(b"\n")[2:4]
                return payload + b"\n".join(bracket) + b"\n"
            if defect == "duplicate_file":
                return payload + payload.splitlines(keepends=True)[1]
            replicate_rows = payload.splitlines(keepends=True)
            matching = [row for row in replicate_rows if row.startswith(b"cl\tlarge\tU0120\t")]
            assert len(matching) == 3
            if defect == "duplicate_expected":
                return payload + matching[0]
            removed = matching if defect == "missing_window" else matching[:2]
            return b"".join(row for row in replicate_rows if row not in removed)

        _input_replace(data_root, approved, relative, corrupt)
    calls = []
    _input_parser_spy(monkeypatch, markertest, calls)
    conversions = []
    with pytest.raises(error, match=message) as caught:
        markertest.read_inputs(data_root, approved, before_values=lambda: conversions.append(True))
    assert path.name in str(caught.value)
    assert not conversions
    assert all(kwargs["dtype"] is str for _, kwargs in calls)
    if defect == "wrong_digest":
        assert actual in str(caught.value)
        assert approved[relative] in str(caught.value)


@pytest.mark.parametrize(
    ("relative", "old", "bad", "message"),
    [
        (_INPUT_SECOND_PB, b"\t102\t103\t", b"\tinf\t103\t", "non-finite.*WBGene00000001"),
        (
            _INPUT_SECOND_PB,
            b"\t102\t103\t",
            b"\tBAD\t103\t",
            r"unparseable WBGene00000001 for key \('U0120', '15', '', '001'\): 'BAD'",
        ),
        (
            _INPUT_SECOND_PB,
            b"\t102\t103\t",
            b"\t1_000\t103\t",
            "cannot safely convert passed user dtype",
        ),
        (_INPUT_NOISE, b"\t101\t3\t9\t", b"\t-1\t3\t9\t", "negative.*sigma"),
    ],
)
def test_t3_value_pass_contract_errors(tmp_path, relative, old, bad, message):
    """T3, r16 K5 and L8 value-pass checks, including review mutant R06."""
    data_root, approved = marker_fixture(tmp_path)
    payload = _input_replace(data_root, approved, relative, lambda data: data.replace(old, bad, 1))
    assert bad in payload
    conversions = []
    with pytest.raises(DataContractError, match=message) as caught:
        markertest.read_inputs(data_root, approved, before_values=lambda: conversions.append(True))
    assert Path(relative).name in str(caught.value)
    assert conversions == [True]


def test_t3_unparseable_cell_reparse_scope(tmp_path, monkeypatch):
    """T3, review mutant R07. Re-parse only the value pass's own cells."""
    data_root, approved = marker_fixture(tmp_path)
    _input_replace(
        data_root,
        approved,
        _INPUT_SECOND_PB,
        lambda data: data.replace(b"\t102\t103\t", b"\tBAD\t103\t", 1),
    )
    calls = []
    marks = []
    _input_parser_spy(monkeypatch, markertest, calls)
    with pytest.raises(DataContractError, match="unparseable WBGene00000001"):
        markertest.read_inputs(data_root, approved, before_values=lambda: marks.append(len(calls)))
    value_calls = calls[marks[0] :]
    target = [kwargs for digest, kwargs in value_calls if digest == approved[_INPUT_SECOND_PB]]
    assert len(target) == 2
    first, retry = target
    assert isinstance(first["dtype"], dict)
    assert retry["dtype"] is str
    assert "usecols" in retry and "skiprows" in retry
    assert set(retry["usecols"]) == set(first["usecols"])
    assert set(retry["skiprows"]) == set(first["skiprows"])
    assert value_calls[-1][1] is retry


def test_t5_sisters_share_any_parent():
    """r16 T5 l502, mutant l536."""
    windows = {
        "merged": ("Aal", "Aar"),
        "exact": ("Apl", "Apr"),
        "one": ("MSaaa",),
        "partial": ("MSaap", "MSpap"),
        "root": ("P0",),
    }
    ontology = {
        "Aal": "AL",
        "Apl": "AL",
        "Aar": "AR",
        "Apr": "AR",
        "MSaaa": "MSaa",
        "MSaap": "MSaa",
        "MSpap": "MSpa",
        "P0": "",
    }
    assert markertest.sister_sets(windows, ontology) == {
        "merged": frozenset({"exact"}),
        "exact": frozenset({"merged"}),
        "one": frozenset({"partial"}),
        "partial": frozenset({"one"}),
        "root": frozenset(),
    }


def test_t14_d90_uses_gene_id(tmp_path, monkeypatch):
    """r16 T14 l511, mutant l550."""
    data_root, approved = marker_fixture(tmp_path)
    listed = b"WBGene00000561\tcnd-1"
    _input_replace(
        data_root,
        approved,
        _INPUT_GROUPS,
        lambda data: data.replace(listed, b"WBGene00070001\tcnd-1"),
    )
    calls = []
    _input_parser_spy(monkeypatch, markertest, calls)
    with pytest.raises(DataContractError, match=r"gene_groups.tsv.*WBGene00000561"):
        markertest.read_inputs(data_root, approved)
    assert all(kwargs["dtype"] is str for _, kwargs in calls)

    _input_replace(
        data_root,
        approved,
        _INPUT_GROUPS,
        lambda data: data.replace(b"WBGene00070001\tcnd-1", b"WBGene00000561\trenamed"),
    )
    stages = markertest.read_inputs(data_root, approved)
    assert all(stage.genes == _INPUT_DEFAULT_GENES for stage in stages)


def test_t15_selects_segment_sigma_set(tmp_path):
    """r16 T15 l512, mutant l551."""
    data_root, approved = marker_fixture(tmp_path)
    stages = markertest.read_inputs(data_root, approved)
    for stage in stages:
        expected = [[101, 102], [111, 112]] if stage.segment == "cl" else [[1, 2], [11, 12]]
        np.testing.assert_array_equal(stage.sigma, expected)
    assert {stage.segment for stage in stages} == {"cl", "tc"}


def _driver_pins(data_root, rows):
    """Write synthetic pins and return the digest of the fixture bytes."""
    pins = data_root / mt.PINS_PATH
    content = "path\tsha256\n" + "".join(f"{path}\t{digest}\n" for path, digest in rows)
    raw = content.encode("utf-8")
    pins.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def marker_driver_fixture(tmp_path, monkeypatch):
    """Create synthetic inputs and isolate the run record from the real Git checkout."""
    data_root, approved = marker_fixture(tmp_path)
    runs_dir = tmp_path / "runs"
    pins_sha256 = _driver_pins(data_root, approved.items())
    monkeypatch.setattr(marker0d.provenance, "git_state", lambda: ("synthetic", False))
    return data_root, runs_dir, pins_sha256, approved


def _finish_calls(monkeypatch, runs_dir, error=None):
    """Count and check every finish call, optionally simulating a write failure."""
    calls = []
    original = marker0d.provenance.RunRecord.finish

    def finish(record, destination):
        calls.append(destination)
        assert destination == runs_dir
        if error is not None:
            raise error
        return original(record, destination)

    monkeypatch.setattr(marker0d.provenance.RunRecord, "finish", finish)
    return calls


def _only_marker_record(runs_dir):
    """Read the sole synthetic record."""
    (path,) = sorted(runs_dir.iterdir())
    assert path.name.endswith("_marker0d.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _block_driver_reads(monkeypatch, data_root):
    """Fail if preflight starts a run or opens a fixture file."""

    def unexpected_start(*args, **kwargs):
        pytest.fail("preflight must stop before start_run")

    original = Path.open

    def open_path(path, *args, **kwargs):
        if path.is_relative_to(data_root):
            pytest.fail(f"preflight opened {path}")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(marker0d.provenance, "start_run", unexpected_start)
    monkeypatch.setattr(Path, "open", open_path)


def _assert_no_record(runs_dir):
    assert not runs_dir.exists() or list(runs_dir.iterdir()) == []


def test_t3_driver_key_error(marker_driver_fixture, monkeypatch):
    """T3(a), r16 lines 566, 568, 599, 601: record before refusing a retry."""
    data_root, runs_dir, _, approved = marker_driver_fixture
    path = "derived/expr0c2/pseudobulk_cl_large.tsv"
    broken = data_root / path
    raw = broken.read_bytes().replace(b"\treplicate\t", b"\tbad_replicate\t", 1)
    broken.write_bytes(raw)
    approved[path] = hashlib.sha256(raw).hexdigest()
    pins_sha256 = _driver_pins(data_root, approved.items())
    calls = _finish_calls(monkeypatch, runs_dir)
    read_paths = []
    open_path = Path.open

    def track_reads(file, *args, **kwargs):
        if file.is_relative_to(data_root):
            read_paths.append(file.relative_to(data_root).as_posix())
        return open_path(file, *args, **kwargs)

    monkeypatch.setattr(Path, "open", track_reads)
    with pytest.raises(marker0d.DataContractError) as caught:
        marker0d.main(data_root=data_root, runs_dir=runs_dir, pins_sha256=pins_sha256)
    assert path in str(caught.value)
    assert "replicate" in str(caught.value)
    assert path in read_paths
    record = _only_marker_record(runs_dir)
    assert record["outputs"] == []
    assert record["parameters"]["run_status"] == "failed"
    assert record["parameters"]["diagnostic"] == f"DataContractError: {caught.value}"
    assert record["parameters"]["values_read"] is False
    assert record["parameters"]["pins_sha256"] == pins_sha256
    available = {**approved, mt.PINS_PATH: pins_sha256}
    assert record["inputs"] == [
        {"path": str(data_root / name), "sha256": available[name]} for name in read_paths
    ]
    assert calls == [runs_dir]

    def unexpected_parse(*args, **kwargs):
        pytest.fail("the locked invocation parsed input")

    monkeypatch.setattr(mt, "_parse", unexpected_parse)
    first_read_paths = read_paths[:]
    with pytest.raises(FileExistsError, match=r"marker0d\.partial"):
        marker0d.main(data_root=data_root, runs_dir=runs_dir, pins_sha256=pins_sha256)
    assert read_paths == first_read_paths
    assert calls == [runs_dir]
    assert _only_marker_record(runs_dir) == record


def test_t3_driver_output_error(marker_driver_fixture, monkeypatch):
    """T3(b), r16 lines 567–569, 600, 602: retain and record one partial output."""
    data_root, runs_dir, pins_sha256, _ = marker_driver_fixture
    calls = _finish_calls(monkeypatch, runs_dir)
    attempted = []
    original = marker0d.tables.write_tsv
    injected = RuntimeError("injected output write error")

    def write(frame, path):
        attempted.append(path.name)
        if len(attempted) == 2:
            raise injected
        original(frame, path)

    monkeypatch.setattr(marker0d.tables, "write_tsv", write)
    with pytest.raises(RuntimeError) as caught:
        marker0d.main(data_root=data_root, runs_dir=runs_dir, pins_sha256=pins_sha256)
    assert caught.value is injected
    assert attempted == list(mt.OUTPUT_FILES[:2])
    record = _only_marker_record(runs_dir)
    assert record["outputs"] == []
    assert record["parameters"]["run_status"] == "failed"
    assert record["parameters"]["diagnostic"] == "RuntimeError: injected output write error"
    assert record["parameters"]["values_read"] is True
    assert record["parameters"]["partial_outputs"] == attempted[:1]
    partial = data_root / "derived/marker0d.partial"
    assert sorted(file.name for file in partial.iterdir()) == attempted[:1]
    assert not partial.with_name("marker0d").exists()
    assert calls == [runs_dir]


def test_t3_driver_interrupt(marker_driver_fixture, monkeypatch):
    """T3, review mutant R02. A recorded interrupt propagates."""
    data_root, runs_dir, pins_sha256, _ = marker_driver_fixture
    calls = _finish_calls(monkeypatch, runs_dir)

    def interrupt(stages):
        raise KeyboardInterrupt("injected interrupt")

    monkeypatch.setattr(marker0d.markertest, "analyze", interrupt)
    with pytest.raises(KeyboardInterrupt):
        marker0d.main(data_root=data_root, runs_dir=runs_dir, pins_sha256=pins_sha256)
    assert runs_dir.is_dir()
    assert len(list(runs_dir.iterdir())) == 1
    record = _only_marker_record(runs_dir)
    assert record["outputs"] == []
    assert record["parameters"]["run_status"] == "failed"
    assert record["parameters"]["diagnostic"] == "KeyboardInterrupt: injected interrupt"
    assert record["parameters"]["values_read"] is True
    assert calls == [runs_dir]


def test_t3_driver_input_digest_mismatch(marker_driver_fixture, monkeypatch):
    """T3, review mutant R01. Record the actual digest of a mismatched snapshot."""
    data_root, runs_dir, pins_sha256, approved = marker_driver_fixture
    relative = _INPUT_SECOND_PB
    changed = (data_root / relative).read_bytes() + b"\n"
    (data_root / relative).write_bytes(changed)
    actual = hashlib.sha256(changed).hexdigest()
    assert actual != approved[relative]
    calls = _finish_calls(monkeypatch, runs_dir)
    with pytest.raises(ChecksumError) as caught:
        marker0d.main(data_root=data_root, runs_dir=runs_dir, pins_sha256=pins_sha256)
    assert actual in str(caught.value) and approved[relative] in str(caught.value)
    record = _only_marker_record(runs_dir)
    assert record["parameters"]["run_status"] == "failed"
    assert record["parameters"]["values_read"] is False
    assert record["inputs"][-1] == {"path": str(data_root / relative), "sha256": actual}
    assert calls == [runs_dir]


def test_t3_driver_success(marker_driver_fixture, monkeypatch):
    """T3(c), r16 line 500: publish and record exactly the seven staged outputs."""
    data_root, runs_dir, pins_sha256, approved = marker_driver_fixture
    output_hashes = []
    original = marker0d.provenance.sha256_file
    calls = _finish_calls(monkeypatch, runs_dir)

    def sha256_file(path):
        output_hashes.append(path)
        return original(path)

    monkeypatch.setattr(marker0d.provenance, "sha256_file", sha256_file)
    marker0d.main(data_root=data_root, runs_dir=runs_dir, pins_sha256=pins_sha256)
    final = data_root / "derived/marker0d"
    partial = final.with_name("marker0d.partial")
    assert not partial.exists()
    assert sorted(path.name for path in final.iterdir()) == sorted(mt.OUTPUT_FILES)
    assert output_hashes == [partial / name for name in mt.OUTPUT_FILES]
    record = _only_marker_record(runs_dir)
    assert record["parameters"]["run_status"] == "completed"
    assert record["parameters"]["values_read"] is True
    assert record["parameters"]["pins_sha256"] == pins_sha256
    assert sorted(record["inputs"], key=lambda item: item["path"]) == [
        {"path": str(data_root / path), "sha256": digest}
        for path, digest in sorted({**approved, mt.PINS_PATH: pins_sha256}.items())
    ]
    assert record["outputs"] == [
        {"path": str(final / name), "sha256": original(final / name)} for name in mt.OUTPUT_FILES
    ]
    assert calls == [runs_dir]


@pytest.mark.parametrize("folder", ["marker0d", "marker0d.partial"])
def test_t3_driver_existing_folder(marker_driver_fixture, monkeypatch, folder):
    """T3(d), r16 line 574: preserve an existing final folder or reservation."""
    data_root, runs_dir, pins_sha256, _ = marker_driver_fixture
    derived = data_root / "derived"
    (derived / folder).mkdir()
    mkdir_calls = []
    original = Path.mkdir

    def mkdir(path, *args, **kwargs):
        mkdir_calls.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", mkdir)
    _block_driver_reads(monkeypatch, data_root)
    with pytest.raises(FileExistsError, match=folder.replace(".", r"\.")):
        marker0d.main(data_root=data_root, runs_dir=runs_dir, pins_sha256=pins_sha256)
    _assert_no_record(runs_dir)
    if folder == "marker0d":
        assert mkdir_calls == []
        assert not (derived / "marker0d.partial").exists()


@pytest.mark.parametrize("kwargs", [{}, {"pins_sha256": "A" * 64}, {"pins_sha256": "f" * 63}])
def test_t3_driver_unapproved_pins(marker_driver_fixture, monkeypatch, kwargs):
    """T3(e), r16 line 500: reject missing and malformed digests before reading."""
    data_root, runs_dir, _, _ = marker_driver_fixture
    _block_driver_reads(monkeypatch, data_root)
    with pytest.raises(ValueError, match="pins_sha256"):
        marker0d.main(data_root=data_root, runs_dir=runs_dir, **kwargs)
    assert not (data_root / "derived/marker0d.partial").exists()
    _assert_no_record(runs_dir)


@pytest.mark.parametrize("fail_before_finish", [True, False])
def test_t3_driver_finish_error(marker_driver_fixture, monkeypatch, fail_before_finish):
    """T3(f), r16 lines 572–573: finish once and preserve the first failure."""
    data_root, runs_dir, pins_sha256, _ = marker_driver_fixture
    finish_error = OSError("injected record-write error")
    calls = _finish_calls(monkeypatch, runs_dir, finish_error)
    input_error = RuntimeError("injected reader error")
    if fail_before_finish:

        def fail(*args, **kwargs):
            raise input_error

        monkeypatch.setattr(mt, "read_inputs", fail)
    with pytest.raises(RuntimeError if fail_before_finish else OSError) as caught:
        marker0d.main(data_root=data_root, runs_dir=runs_dir, pins_sha256=pins_sha256)
    assert caught.value is (input_error if fail_before_finish else finish_error)
    final = data_root / "derived/marker0d"
    if fail_before_finish:
        assert any(
            "OSError: injected record-write error" in note for note in caught.value.__notes__
        )
        assert not final.exists()
    else:
        assert final.is_dir()
        assert not final.with_name("marker0d.partial").exists()
    assert calls == [runs_dir]
    _assert_no_record(runs_dir)


@pytest.mark.parametrize("bad_row", ["missing", "duplicate", "extra", "digest", "wide"])
def test_t3_driver_bad_pin_rows(marker_driver_fixture, monkeypatch, bad_row):
    """T3(g), r16 lines 571 and 597: exact pin coverage and actionable errors."""
    data_root, runs_dir, _, approved = marker_driver_fixture
    rows = list(approved.items())
    path, digest = rows[0]
    other_digest = "0" * 64
    assert digest != other_digest
    offending = path
    if bad_row == "missing":
        rows.pop(0)
    elif bad_row == "duplicate":
        rows.insert(0, (path, other_digest))
    elif bad_row == "extra":
        offending = "derived/unapproved.tsv"
        rows.append((offending, other_digest))
    elif bad_row == "digest":
        rows[0] = (path, "bad-digest")
    else:
        offending = "path and sha256"
        rows = [(f"extra\t{pin_path}", pin_digest) for pin_path, pin_digest in rows]
    pins_sha256 = _driver_pins(data_root, rows)

    def read_inputs(*args, **kwargs):
        pytest.fail("an invalid pins table reached the analysis inputs")

    monkeypatch.setattr(mt, "read_inputs", read_inputs)
    with pytest.raises(marker0d.DataContractError) as caught:
        marker0d.main(data_root=data_root, runs_dir=runs_dir, pins_sha256=pins_sha256)
    assert mt.PINS_PATH in str(caught.value)
    assert offending in str(caught.value)
    record = _only_marker_record(runs_dir)
    assert record["parameters"]["values_read"] is False
    assert record["parameters"]["run_status"] == "failed"


def test_t3_driver_replaced_pins(marker_driver_fixture, monkeypatch):
    """T3(g), r16 lines 570, 583, 609: replacement cannot alter approved pins."""
    data_root, runs_dir, pins_sha256, approved = marker_driver_fixture
    path = "derived/expr0c2/pseudobulk_cl_cole.tsv"
    replaced = (data_root / path).read_bytes() + b"\n"
    (data_root / path).write_bytes(replaced)
    approved[path] = hashlib.sha256(replaced).hexdigest()
    actual_pins = _driver_pins(data_root, approved.items())
    assert actual_pins != pins_sha256
    parsed = []
    original = mt._parse

    def parse(*args, **kwargs):
        parsed.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(mt, "_parse", parse)
    with pytest.raises(mt.ChecksumError) as caught:
        marker0d.main(data_root=data_root, runs_dir=runs_dir, pins_sha256=pins_sha256)
    assert parsed == []
    message = str(caught.value)
    assert mt.PINS_PATH in message
    assert pins_sha256 in message
    assert actual_pins in message
    record = _only_marker_record(runs_dir)
    assert record["parameters"]["values_read"] is False
    assert record["inputs"] == [{"path": str(data_root / mt.PINS_PATH), "sha256": actual_pins}]


def test_t3_driver_reservation_permission_error(marker_driver_fixture, monkeypatch):
    """T3(h), r16 line 605: a lock failure never starts a run."""
    data_root, runs_dir, pins_sha256, _ = marker_driver_fixture
    partial = data_root / "derived/marker0d.partial"
    original = Path.mkdir
    error = PermissionError("injected lock permission error")

    def mkdir(path, *args, **kwargs):
        if path == partial:
            raise error
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", mkdir)
    _block_driver_reads(monkeypatch, data_root)
    with pytest.raises(PermissionError) as caught:
        marker0d.main(data_root=data_root, runs_dir=runs_dir, pins_sha256=pins_sha256)
    assert caught.value is error
    _assert_no_record(runs_dir)


@pytest.mark.parametrize("fault", ["register", "after_rename", "inventory"])
def test_t3_driver_publication_errors(marker_driver_fixture, monkeypatch, fault):
    """T3(i), r16 lines 576, 584, 606–607: diagnose the actual publication state."""
    data_root, runs_dir, pins_sha256, _ = marker_driver_fixture
    final = data_root / "derived/marker0d"
    partial = final.with_name("marker0d.partial")
    calls = _finish_calls(monkeypatch, runs_dir)
    if fault == "after_rename":
        original = Path.rename

        def rename(path, destination):
            original(path, destination)
            if path == partial:
                raise RuntimeError("injected post-rename error")

        monkeypatch.setattr(Path, "rename", rename)
        expected_error = "injected post-rename error"
    else:
        original_add = marker0d.provenance.RunRecord.add_output

        def add_output(record, path, sha256=None):
            if path.name == mt.OUTPUT_FILES[-1]:
                raise RuntimeError("injected add_output error")
            return original_add(record, path, sha256)

        monkeypatch.setattr(marker0d.provenance.RunRecord, "add_output", add_output)
        expected_error = "injected add_output error"
    if fault == "inventory":
        original_iterdir = Path.iterdir

        def iterdir(path):
            if path == partial:
                raise OSError("injected inventory error")
            return original_iterdir(path)

        monkeypatch.setattr(Path, "iterdir", iterdir)
    with pytest.raises(RuntimeError, match=expected_error):
        marker0d.main(data_root=data_root, runs_dir=runs_dir, pins_sha256=pins_sha256)
    record = _only_marker_record(runs_dir)
    assert calls == [runs_dir]
    assert record["outputs"] == []
    assert record["parameters"]["run_status"] == "failed"
    assert record["parameters"]["diagnostic"].startswith(f"RuntimeError: {expected_error}")
    if fault == "after_rename":
        assert final.is_dir()
        assert not partial.exists()
        assert record["parameters"]["partial_outputs"] == []
        assert "ineligible" in record["parameters"]["diagnostic"]
    else:
        assert partial.is_dir()
        assert not final.exists()
        if fault == "inventory":
            assert record["parameters"]["partial_outputs"] is None
            assert "OSError: injected inventory error" in record["parameters"]["diagnostic"]
        else:
            assert record["parameters"]["partial_outputs"] == sorted(mt.OUTPUT_FILES)


def test_t3_driver_concurrent_publication(marker_driver_fixture, monkeypatch):
    """T3(j), r16 line 575: recheck publication inside the reservation."""
    data_root, runs_dir, pins_sha256, _ = marker_driver_fixture
    final = data_root / "derived/marker0d"
    partial = final.with_name("marker0d.partial")
    original_mkdir = Path.mkdir
    original_open = Path.open
    preserved = final / "preserved.tsv"
    hook_calls = []

    def mkdir(path, *args, **kwargs):
        if path == partial:
            hook_calls.append(path)
            original_mkdir(final)
            with original_open(preserved, "wb") as file:
                file.write(b"published by another invocation\n")
        return original_mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", mkdir)
    _block_driver_reads(monkeypatch, data_root)
    with pytest.raises(FileExistsError, match=r"marker0d$"):
        marker0d.main(data_root=data_root, runs_dir=runs_dir, pins_sha256=pins_sha256)
    assert hook_calls == [partial]
    assert list(final.iterdir()) == [preserved]
    with original_open(preserved, "rb") as file:
        assert file.read() == b"published by another invocation\n"
    assert not partial.exists()
    _assert_no_record(runs_dir)


def test_t3_driver_environment(tmp_path, monkeypatch):
    """T3 environment, r16 line 608: only a valid supplied digest is accepted."""
    import builtins

    def marker_names():
        directory = marker0d.RUNS_DIR
        if not directory.is_dir():
            return []
        return sorted(path.name for path in directory.iterdir() if "marker0d" in path.name)

    def opened(*args, **kwargs):
        pytest.fail("environment validation opened a file")

    names_before = marker_names()
    with monkeypatch.context() as patches:
        patches.setattr(marker0d, "DATA_DIR", tmp_path)
        patches.setattr(Path, "open", opened)
        patches.setattr(builtins, "open", opened)
        patches.delenv("MARKER0D_PINS_SHA256", raising=False)
        with pytest.raises(ValueError, match="MARKER0D_PINS_SHA256"):
            marker0d.pins_digest_from_env()
        for invalid in ("A" * 64, "a" * 63):
            patches.setenv("MARKER0D_PINS_SHA256", invalid)
            with pytest.raises(ValueError, match="MARKER0D_PINS_SHA256"):
                marker0d.pins_digest_from_env()
        valid = "01abcdef" * 8
        patches.setenv("MARKER0D_PINS_SHA256", valid)
        assert marker0d.pins_digest_from_env() == valid
    assert marker_names() == names_before


_T21_OUTPUT_NAMES = [
    "marker_windows.tsv",
    "marker_profiles.tsv",
    "marker_pairs.tsv",
    "marker_pair_y.tsv",
    "marker_jackknife.tsv",
    "marker_z.tsv",
    "marker_genes.tsv",
]
_T21_RECORD_NAME = "20261203T120000Z_marker0d.json"
_T21_PRIOR_NAME = "20261203T110000Z_marker0d.json"


@pytest.fixture
def t21_run(tmp_path):
    """Create a complete record and seven outputs under the synthetic data root."""
    data_root = tmp_path / "data"
    out_dir = data_root / "derived/marker0d"
    out_dir.mkdir(parents=True)
    runs_dir = data_root / "derived/runs"
    runs_dir.mkdir()

    def make_entry(path, payload):
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(payload)
        return {"path": str(path), "sha256": hashlib.sha256(payload).hexdigest()}

    inputs = {
        relative: make_entry(data_root / relative, b"synthetic input\n")
        for relative in mt.INPUT_FILES
    }
    pins = make_entry(data_root / mt.PINS_PATH, b"synthetic pins\n")
    outputs = [make_entry(out_dir / name, name.encode()) for name in _T21_OUTPUT_NAMES]
    addendum = {
        "git_commit": "a" * 40,
        "pins_sha256": pins["sha256"],
        "inputs": {relative: entry["sha256"] for relative, entry in inputs.items()},
    }
    record = {
        "script": "marker0d",
        "git_commit": addendum["git_commit"],
        "git_dirty": False,
        "started_utc": "2026-12-03T12:00:00Z",
        "finished_utc": "2026-12-03T12:00:01Z",
        "python_version": "3.13.0",
        "packages": {},
        "parameters": {"run_status": "completed", "pins_sha256": addendum["pins_sha256"]},
        "inputs": [*inputs.values(), pins],
        "outputs": outputs,
    }
    _write_t21_record(runs_dir, record)
    return data_root, runs_dir, out_dir, addendum, record


def _write_t21_record(runs_dir, record, name=_T21_RECORD_NAME):
    (runs_dir / name).write_text(json.dumps(record), encoding="utf-8")


def _accept_t21(t21_run, monkeypatch, prior_records=None):
    data_root, runs_dir, out_dir, addendum, _ = t21_run
    inputs = {data_root / name for name in (*mt.INPUT_FILES, mt.PINS_PATH)}
    input_reads = []
    real_open = Path.open

    def watch_open(path, *args, **kwargs):
        resolved = path.resolve()
        if resolved in inputs:
            input_reads.append(resolved)
        return real_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", watch_open)
        result = mt.accept_run(runs_dir, out_dir, data_root, addendum, prior_records)
    assert input_reads == []
    return result


def test_t21_complete_run(t21_run, monkeypatch):
    """T21, r16 lines 518 and 590."""
    assert _accept_t21(t21_run, monkeypatch) == ([], [])


def test_t21_repository_relative_paths(t21_run, tmp_path, monkeypatch):
    """T21, r16 lines 424–425 and 446."""
    from lgi import provenance

    _, runs_dir, _, _, record = t21_run
    monkeypatch.setattr(provenance, "PROJECT_ROOT", tmp_path)
    for entry in record["inputs"] + record["outputs"]:
        entry["path"] = Path(entry["path"]).relative_to(tmp_path).as_posix()
    _write_t21_record(runs_dir, record)
    assert _accept_t21(t21_run, monkeypatch) == ([], [])


@pytest.mark.parametrize(
    "case",
    [
        "missing-both",
        "missing-record",
        "extra-folder",
        "extra-record",
        "other-folder",
        "dot-store",
        "digest",
    ],
)
def test_t21_output_defects(t21_run, monkeypatch, case):
    """T21, r16 lines 518, 579–582 and 589."""
    _, runs_dir, out_dir, _, record = t21_run
    pair_file = out_dir / "marker_pairs.tsv"
    pair_entry = next(entry for entry in record["outputs"] if entry["path"] == str(pair_file))
    if case == "missing-both":
        record["outputs"].remove(pair_entry)
        pair_file.unlink()
        reason = "output directory entries"
    elif case == "missing-record":
        record["outputs"].remove(pair_entry)
        reason = "output record paths"
    elif case == "extra-folder":
        (out_dir / "extra.tsv").touch()
        reason = "output directory entries"
    elif case == "extra-record":
        record["outputs"].append({**pair_entry, "path": str(out_dir / "extra.tsv")})
        reason = "output record paths"
    elif case == "other-folder":
        other_file = out_dir.parent / "elsewhere" / pair_file.name
        other_file.parent.mkdir()
        other_file.write_bytes(pair_file.read_bytes())
        pair_entry["path"] = str(other_file)
        reason = "output record paths"
    elif case == "dot-store":
        (out_dir / ".DS_Store").touch()
        reason = "output directory entries"
    else:
        pair_file.write_bytes(b"different bytes")
        reason = "output digest"
    _write_t21_record(runs_dir, record)
    assert reason in _accept_t21(t21_run, monkeypatch)[0]


@pytest.mark.parametrize(
    ("case", "failure"),
    [
        ("failed", "run_status"),
        ("dirty", "git_dirty"),
        ("commit", "git_commit"),
        ("input-missing", "input paths"),
        ("input-extra", "input paths"),
        ("pins-entry-missing", "input paths"),
        ("input-digest", "input digest"),
        ("pins-digest", "pins_sha256"),
    ],
)
def test_t21_record_mismatches(t21_run, monkeypatch, case, failure):
    """T21, r16 line 518 and review mutant R04."""
    data_root, runs_dir, _, _, record = t21_run
    if case == "failed":
        record["parameters"]["run_status"] = "failed"
    elif case == "dirty":
        record["git_dirty"] = True
    elif case == "commit":
        record["git_commit"] = "b" * 40
    elif case == "input-missing":
        record["inputs"].pop(0)
    elif case == "pins-entry-missing":
        pins_path = str(data_root / mt.PINS_PATH)
        record["inputs"] = [entry for entry in record["inputs"] if entry["path"] != pins_path]
        assert len(record["inputs"]) == len(mt.INPUT_FILES)
    elif case == "input-extra":
        record["inputs"].append({"path": str(data_root / "extra.tsv"), "sha256": "b" * 64})
    elif case == "input-digest":
        record["inputs"][0]["sha256"] = "b" * 64
    else:
        record["parameters"]["pins_sha256"] = "b" * 64
    _write_t21_record(runs_dir, record)
    assert failure in _accept_t21(t21_run, monkeypatch)[0]


@pytest.mark.parametrize("section", ["inputs", "outputs"])
def test_t21_duplicate_entry(t21_run, monkeypatch, section):
    """T21, r16 lines 518 and 587."""
    _, runs_dir, _, _, record = t21_run
    record[section].append(record[section][0].copy())
    _write_t21_record(runs_dir, record)
    assert f"{section} record count" in _accept_t21(t21_run, monkeypatch)[0]


@pytest.mark.parametrize(
    "case",
    [
        "invalid-json",
        "list",
        "parameters-list",
        "missing-pins",
        "numeric-dirty",
        "null-git",
        "missing-sha256",
        "malformed-sha256",
        "input-missing-sha256",
        "input-not-object",
        "missing-key",
    ],
)
def test_t21_unreadable_record(t21_run, monkeypatch, case):
    """T21, r16 lines 518 and 591–592, confirmation W2 and review mutant R03."""
    _, runs_dir, _, _, record = t21_run
    if case == "invalid-json":
        (runs_dir / _T21_RECORD_NAME).write_text("{", encoding="utf-8")
    else:
        if case == "list":
            record = []
        elif case == "parameters-list":
            record["parameters"] = []
        elif case == "missing-pins":
            del record["parameters"]["pins_sha256"]
        elif case == "numeric-dirty":
            record["git_dirty"] = 0
        elif case == "null-git":
            record["git_commit"] = None
            record["git_dirty"] = None
        elif case == "missing-sha256":
            del record["outputs"][0]["sha256"]
        elif case == "malformed-sha256":
            record["outputs"][0]["sha256"] = "A" * 64
        elif case == "input-missing-sha256":
            del record["inputs"][0]["sha256"]
        elif case == "input-not-object":
            record["inputs"][0] = record["inputs"][0]["path"]
        else:
            del record["finished_utc"]
        _write_t21_record(runs_dir, record)
    assert "record unreadable" in _accept_t21(t21_run, monkeypatch)[0]


@pytest.mark.parametrize(
    ("count", "reason"), [(0, "no marker0d record"), (2, "multiple marker0d records")]
)
def test_t21_record_count(t21_run, monkeypatch, count, reason):
    """T21, r16 line 518."""
    _, runs_dir, _, _, record = t21_run
    if count == 0:
        (runs_dir / _T21_RECORD_NAME).unlink()
    else:
        _write_t21_record(runs_dir, record, _T21_PRIOR_NAME)
    assert reason in _accept_t21(t21_run, monkeypatch)[0]


def test_t21_prior_failed_record(t21_run, monkeypatch):
    """T21, r16 line 518."""
    _, runs_dir, _, _, record = t21_run
    prior = {
        **record,
        "inputs": [],
        "outputs": [],
        "parameters": {**record["parameters"], "run_status": "failed"},
    }
    _write_t21_record(runs_dir, prior, _T21_PRIOR_NAME)
    assert _accept_t21(t21_run, monkeypatch, [_T21_PRIOR_NAME]) == ([], [])


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("multiple-new", "multiple marker0d records"),
        ("no-new", "no marker0d record"),
        ("missing-prior", "prior_records missing"),
    ],
    ids=["multiple-new", "no-new", "missing-prior"],
)
def test_t21_prior_record_defects(t21_run, monkeypatch, case, reason):
    """T21, r16 lines 518, 585 and 588."""
    _, runs_dir, _, _, record = t21_run
    if case != "missing-prior":
        _write_t21_record(runs_dir, record, _T21_PRIOR_NAME)
    if case == "no-new":
        (runs_dir / _T21_RECORD_NAME).unlink()
    elif case == "multiple-new":
        _write_t21_record(runs_dir, record, "20261203T130000Z_marker0d.json")
    assert reason in _accept_t21(t21_run, monkeypatch, [_T21_PRIOR_NAME])[0]


@pytest.mark.parametrize("kind", ["file", "directory"])
def test_t21_nonempty_partial(t21_run, monkeypatch, kind):
    """T21, r16 lines 518 and 586."""
    data_root, _, _, _, _ = t21_run
    partial = data_root / "derived/marker0d.partial"
    partial.mkdir()
    if kind == "file":
        (partial / "leftover").touch()
    else:
        (partial / "leftover").mkdir()
    assert "marker0d.partial not empty" in _accept_t21(t21_run, monkeypatch)[0]


def test_t21_empty_partial(t21_run, monkeypatch):
    """T21, r16 lines 518 and 598."""
    data_root, _, _, _, _ = t21_run
    (data_root / "derived/marker0d.partial").mkdir()
    assert _accept_t21(t21_run, monkeypatch) == ([], ["marker0d.partial empty"])


@pytest.mark.parametrize("kind", ["symlink", "directory"])
def test_t21_nonregular_output(t21_run, monkeypatch, kind):
    """T21, r16 lines 518 and 593–594, confirmation W3."""
    data_root, runs_dir, out_dir, _, record = t21_run
    path = out_dir / "marker_pairs.tsv"
    path.unlink()
    if kind == "symlink":
        target = data_root / mt.INPUT_FILES[0]
        pair_entry = next(entry for entry in record["outputs"] if entry["path"] == str(path))
        pair_entry["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
        path.symlink_to(target)
        _write_t21_record(runs_dir, record)
    else:
        path.mkdir()

    hash_attempts = []
    real_hash = mt.sha256_file

    def watch_hash(candidate):
        hash_attempts.append(candidate)
        return real_hash(candidate)

    monkeypatch.setattr(mt, "sha256_file", watch_hash)
    failures, _ = _accept_t21(t21_run, monkeypatch)
    assert path not in hash_attempts
    assert "not regular" in failures


def test_t3_published_record_uses_snapshot(marker_driver_fixture, monkeypatch):
    """T3 changed-file case, mutant lines 611–612. Record the bytes that were scored."""
    data_root, runs_dir, pins, approved = marker_driver_fixture
    relative = _INPUT_SECOND_PB
    path = data_root / relative
    original = path.read_bytes()
    changed = original.replace(b"\t102\t103\t", b"\t202\t203\t", 1)
    assert original != changed
    expected_values = [[102, 103], [104, 105], [103, 104]]
    expected_digest = approved[relative]
    reads = Counter()
    read_bytes = Path.read_bytes
    read_inputs = mt.read_inputs
    analyze = mt.analyze

    def count_reads(source):
        if source.is_relative_to(data_root):
            reads[source.relative_to(data_root).as_posix()] += 1
        return read_bytes(source)

    def read_with_between_pass_change(data_root, approved, *, on_snapshot, before_values):
        def replace():
            path.write_bytes(changed)
            before_values()

        return read_inputs(data_root, approved, on_snapshot=on_snapshot, before_values=replace)

    def check_values(stages):
        stage = next(stage for stage in stages if stage.segment == "cl")
        np.testing.assert_array_equal(stage.values[1]["U0120"], expected_values)
        return analyze(stages)

    monkeypatch.setattr(Path, "read_bytes", count_reads)
    monkeypatch.setattr(mt, "read_inputs", read_with_between_pass_change)
    monkeypatch.setattr(mt, "analyze", check_values)
    marker0d.main(data_root=data_root, runs_dir=runs_dir, pins_sha256=pins)
    record = _only_marker_record(runs_dir)
    recorded = {item["path"]: item["sha256"] for item in record["inputs"]}
    assert recorded[str(path)] == expected_digest
    assert reads == Counter(dict.fromkeys([*approved, mt.PINS_PATH], 1))
    assert hashlib.sha256(read_bytes(path)).hexdigest() != expected_digest


def _replay_input(tmp_path, supported):
    genes = tuple(f"WBGene001{i:05d}" for i in range(123))
    g = np.arange(123)
    # The first 24 genes differ from the third cl window but are equal in the sisters.
    cl = np.where(g < 24, 0.0, g + 1.0)
    ab = np.where(g < 30, 4.0 + g, np.where(g < 60, -4.0 - g, (g - 59) / 64))
    ab[0], ab[30], ab[60], ab[61] = 3.0, -3.0, 4.0, -5.0
    if not supported:
        ab[99:] = 0
    ab_b = ab.copy()
    ab_b[[60, 61]] *= -1
    data_root, pins = marker_fixture(tmp_path, genes=genes)
    tc_middle = np.where(g < 80, g + 1.0, 0.0)
    zeros = np.zeros(123)
    means = {
        "cl": {
            u: (vector, vector)
            for u, vector in zip(
                ("U0120", "U0121", "U0122"), (cl, -cl, np.full(123, 2.0)), strict=True
            )
        },
        "tc": {
            "U0097": (zeros, zeros),
            "U0001": (ab, ab_b),
            "U0098": (zeros, zeros),
            **{
                u: (i * tc_middle, i * tc_middle)
                for i, u in enumerate(("U0031", "U0060", "U0071", "U0079", "U0100"))
            },
        },
    }
    dataset_order = {"cl": ("cole", "large"), "tc": ("tintori", "cole")}
    for segment, datasets in dataset_order.items():
        for side, dataset in enumerate(datasets):
            relative = f"derived/expr0c2/pseudobulk_{segment}_{dataset}.tsv"
            path = data_root / relative
            frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
            # Remove the third replicate of P1 to make c exactly 1 at the two-cell stage.
            frame = frame.loc[~((frame["unit_id"] == "U0098") & (frame["replicate"] == "003"))]
            for unit, values in means[segment].items():
                frame.loc[frame["unit_id"] == unit, list(genes)] = [str(x) for x in values[side]]
            frame.to_csv(path, sep="\t", index=False)
            pins[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    replicates = data_root / _INPUT_REPLICATES
    f = pd.read_csv(replicates, sep="\t", dtype=str, keep_default_na=False)
    f = f.loc[~((f["unit_id"] == "U0098") & (f["replicate"] == "003"))]
    f.to_csv(replicates, sep="\t", index=False)
    pins[_INPUT_REPLICATES] = hashlib.sha256(replicates.read_bytes()).hexdigest()
    noise = data_root / _INPUT_NOISE
    f = pd.read_csv(noise, sep="\t", dtype=str, keep_default_na=False)
    sigma = {"cl": (np.ones(123), np.ones(123)), "tc": (np.ones(123), np.ones(123))}
    sigma["tc"][0][-2:] = 0
    sigma["tc"][1][-1] = 0
    for segment, datasets in dataset_order.items():
        for side, dataset in enumerate(datasets):
            for gene, value in zip(genes, sigma[segment][side], strict=True):
                f.loc[
                    (f["segment"] == segment) & (f["dataset"] == dataset) & (f["wbgene"] == gene),
                    "sigma",
                ] = str(value)
    f.to_csv(noise, sep="\t", index=False)
    pins[_INPUT_NOISE] = hashlib.sha256(noise.read_bytes()).hexdigest()
    return data_root, _driver_pins(data_root, pins.items()), genes, means, sigma


def _replay_rank(a, b):
    if len(set(a)) == 1 or len(set(b)) == 1:
        return math.nan
    return float(spearmanr(a, b).statistic)


def _replay_support(data_root, supported):
    genes, means, sigma = data_root
    layouts = {
        ("cl", "15"): (("U0120", "U0121", "U0122"), (3, 2, 3)),
        ("tc", "1-cell"): (("U0097",), (3,)),
        ("tc", "2-cell"): (("U0001", "U0098"), (2, 2)),
        ("tc", "8-cell"): (("U0031", "U0060", "U0071", "U0079", "U0100"), (2, 2, 2, 3, 3)),
    }
    support = {"15": 123, "1-cell": 0, "2-cell": 121 if supported else 99, "8-cell": 80}
    dataset_order = {"cl": ("cole", "large"), "tc": ("tintori", "cole")}
    for (segment, stage), (units, counts) in layouts.items():
        ds = dataset_order[segment]
        n_genes = support[stage]
        y, z, zero, constant = {}, {}, {}, {}
        for side, dataset in enumerate(ds):
            s = tuple(sigma[segment][side])
            for g, gene in enumerate(genes):
                zero[dataset, gene] = s[g] == 0
                constant[dataset, gene] = (
                    None
                    if len(units) == 1 or s[g] == 0
                    else len({means[segment][u][side][g] for u in units}) == 1
                )
            for i, unit in enumerate(units):
                reference = [j for j in range(len(units)) if j != i]
                factor = (
                    math.sqrt(
                        1 / counts[i] + sum(1 / counts[j] for j in reference) / len(reference) ** 2
                    )
                    if reference
                    else math.nan
                )
                for g, gene in enumerate(genes):
                    if not reference or s[g] == 0:
                        y[unit, dataset, gene] = z[unit, dataset, gene] = math.nan
                    else:
                        delta = means[segment][unit][side][g] - (
                            sum(means[segment][units[j]][side][g] for j in reference)
                            / len(reference)
                        )
                        y[unit, dataset, gene] = delta / s[g]
                        z[unit, dataset, gene] = delta / (s[g] * factor)
        yield (segment, stage), units, counts, ds, n_genes, y, z, zero, constant


def _replay_optional_float(cell):
    return math.nan if cell == "" else float(cell)


def _replay_score(cell, expected):
    actual = _replay_optional_float(cell)
    if math.isnan(expected):
        assert math.isnan(actual)
    else:
        assert actual == pytest.approx(expected, rel=1e-13, abs=1e-15)


def _replay_calls(z, unit, units, a, b, genes):
    def classify(first, second):
        return (
            first >= 3 and second >= 3,
            first <= -3 and second <= -3,
            (first >= 3 and second <= -3) or (first <= -3 and second >= 3),
        )

    indicators = {g: classify(z[unit, a, g], z[unit, b, g]) for g in genes}
    counts = [sum(row[i] for row in indicators.values()) for i in range(3)]
    rival_counts = [
        sum(any(classify(z[unit, a, g], z[v, b, g])[:2]) for g in genes) for v in units if v != unit
    ]
    stouffer = {g: (z[unit, a, g] + z[unit, b, g]) / math.sqrt(2) for g in genes}
    cons = sorted(
        (g for g in genes if any(indicators[g][:2])), key=lambda g: (-abs(stouffer[g]), g)
    )
    disc = sorted(
        (g for g in genes if indicators[g][2]),
        key=lambda g: (-min(abs(z[unit, a, g]), abs(z[unit, b, g])), g),
    )
    return (*counts, float(np.median(rival_counts)), max(rival_counts)), cons[:20], disc, stouffer


@pytest.mark.parametrize("supported", [False, True], ids=["sub-floor", "supported"])
def test_t20_output_replay(tmp_path, monkeypatch, supported):
    """T20 and T7, mutant lines 558, 561, 615–617. Replay the seven output tables."""
    data_root, pins, genes, means, sigma = _replay_input(tmp_path, supported)
    expected = list(_replay_support((genes, means, sigma), supported))
    expected_pairs = {
        ("cl", "15"): [("U0120", "U0121", 99)],
        ("tc", "1-cell"): [],
        ("tc", "2-cell"): [("U0001", "U0098", 121 if supported else 99)],
        ("tc", "8-cell"): [("U0060", "U0100", 80), ("U0071", "U0079", 80)],
    }
    expected_partner_counts = (30, 30, 2, 2, 2)
    expected_window_q = {"15": 2.919985580355516, "2-cell": 6.313751514675037}
    names = [
        "marker_windows.tsv",
        "marker_profiles.tsv",
        "marker_pairs.tsv",
        "marker_pair_y.tsv",
        "marker_jackknife.tsv",
        "marker_z.tsv",
        "marker_genes.tsv",
    ]
    monkeypatch.setattr(marker0d.provenance, "git_state", lambda: ("synthetic", False))
    window_means = mt.window_means

    def only_assessable_windows(values, replicates, units, *args, **kwargs):
        assert units != ("U0097",), "P0 should skip window-mean computation"
        return window_means(values, replicates, units, *args, **kwargs)

    monkeypatch.setattr(mt, "window_means", only_assessable_windows)
    marker0d.main(data_root=data_root, runs_dir=tmp_path / "runs", pins_sha256=pins)
    out_dir = data_root / "derived/marker0d"
    tables = {
        name: pd.read_csv(out_dir / name, sep="\t", dtype=str, keep_default_na=False).to_dict(
            "records"
        )
        for name in names
    }
    counts_keys = ("n_cons_up", "n_cons_down", "n_discordant", "null_cons_median", "null_cons_max")
    total_z, total_profiles, total_pair_y, total_marks, total_deletions, total_windows = (0,) * 6
    for (segment, stage), units, count, datasets, n_genes, y, z, zero, constant in expected:

        def table(kind, segment=segment, stage=stage):
            return [
                r
                for r in tables[f"marker_{kind}.tsv"]
                if (r["segment"], r["stage_a"]) == (segment, stage)
            ]

        a, b = datasets
        kept = [
            g
            for g in genes
            if stage != "1-cell"
            and not (zero[a, g] or zero[b, g] or constant[a, g] or constant[b, g])
        ]
        assert len(kept) == n_genes
        actual_y, actual_z = {}, {}
        for r in table("z"):
            u, d, gene = r["unit_id"], r["dataset"], r["wbgene"]
            key = (u, d, gene)
            assert key not in actual_y
            actual_y[key], actual_z[key] = map(_replay_optional_float, (r["y"], r["z"]))
            _replay_score(r["y"], y[key])
            _replay_score(r["z"], z[key])
            assert r["kept"] == str(gene in kept).lower()
            for name, label in zip("ab", datasets, strict=True):
                assert r[f"sigma0_{name}"] == str(zero[label, gene]).lower()
                value = constant[label, gene]
                assert r[f"stage_constant_{name}"] == ("" if value is None else str(value).lower())
            reason = (
                "sigma0"
                if zero[a, gene] or zero[b, gene]
                else ("stage_constant" if constant[a, gene] or constant[b, gene] else "")
            )
            assert r["drop_reason"] == reason
        assert actual_y.keys() == y.keys()
        total_z += len(y)

        windows = {r["unit_id"]: r for r in table("windows")}
        representative = units[:-1] if stage == "2-cell" else units
        assert tuple(windows) == representative
        total_windows += len(windows)
        for u, row in windows.items():
            i = units.index(u)
            assert row["n_a"] == row["n_b"] == str(count[i])
            assert row["n_sigma0_a"] == str(sum(zero[a, g] for g in genes))
            assert row["n_sigma0_b"] == str(sum(zero[b, g] for g in genes))
            one_side = [r for r in table("z") if r["unit_id"] == u and r["dataset"] == a]
            for side in "ab":
                replayed_sigma_zero = sum(r[f"sigma0_{side}"] == "true" for r in one_side)
                assert row[f"n_sigma0_{side}"] == str(replayed_sigma_zero)
            assert row["n_genes"] == ("" if stage == "1-cell" else str(n_genes))
            assert row["n_const"] == (
                ""
                if stage == "1-cell"
                else str(len(genes) - sum(zero[a, g] or zero[b, g] for g in genes) - n_genes)
            )
            assert row["partner_id"] == ("U0098" if stage == "2-cell" else "")
            if n_genes < 100:
                assert row["outcome"] == "not assessable"
                assert (
                    row["reason"]
                    == {
                        "1-cell": "no_stage_reference",
                        "2-cell": "few_genes;no_non_sister",
                        "8-cell": "few_genes",
                    }[stage]
                )
                for field in (
                    *counts_keys,
                    *(f"partner_{x}" for x in counts_keys),
                    "q",
                    "s_self",
                    "se_jk",
                    "lower",
                    "best_a",
                    "best_b",
                    "margin_a",
                    "margin_b",
                    "sister_beats",
                    "identity_pass",
                    "stability_num",
                    "stability_den",
                    "stability",
                    "se_margin_a",
                    "se_margin_b",
                ):
                    assert row[field] == ""
                assert row["author_list"] == ("true" if stage == "8-cell" else "false")
            else:
                assert float(row["q"]) == pytest.approx(expected_window_q[stage])
                if stage == "2-cell":
                    assert row["reason"] == "no_non_sister" and row["outcome"] == "not assessable"
                    assert row["author_list"] == "false"
                else:
                    reason = (
                        "s_self_undefined;identity_undefined;bound_undefined"
                        if u == units[2]
                        else "identity_undefined"
                    )
                    assert row["outcome"] == "not assessable" and row["reason"] == reason
                    if u == units[2]:
                        assert row["s_self"] == row["se_jk"] == row["lower"] == ""
                    else:
                        assert float(row["s_self"]) == pytest.approx(1.0)
                        assert float(row["se_jk"]) == pytest.approx(0.0)
                        assert float(row["lower"]) == pytest.approx(1.0)
            if stage == "1-cell":
                assert row["k_a"] == row["k_b"] == ""
            else:
                assert row["k_a"] == row["k_b"] == str(max(count))

        profiles = {(r["u_a"], r["v_b"]): r for r in table("profiles")}
        if n_genes >= 100:
            scores = {}
            for u in units:
                for v in units:
                    scores[u, v] = _replay_rank(
                        [y[u, a, g] for g in kept], [y[v, b, g] for g in kept]
                    )
                    r = profiles[u, v]
                    assert r["n_genes"] == str(n_genes)
                    assert r["is_self"] == str(u == v).lower()
                    sister = any({u, v} == {x, y} for x, y, _ in expected_pairs[segment, stage])
                    assert r["is_sister"] == str(sister).lower()
                    _replay_score(r["s"], scores[u, v])
                    replayed = _replay_rank(
                        [actual_y[u, a, g] for g in kept], [actual_y[v, b, g] for g in kept]
                    )
                    _replay_score(r["s"], replayed)
            assert profiles.keys() == scores.keys()
            total_profiles += len(scores)
            for u in units:
                figures = [r for r in table("genes") if r["unit_id"] == u]
                hand, cons, discord, stouffer = _replay_calls(z, u, units, a, b, kept)
                replayed, cons_replay, disc_replay, _ = _replay_calls(
                    actual_z, u, units, a, b, kept
                )
                assert (replayed, cons_replay, disc_replay) == (hand, cons, discord)
                row = windows[units[0]] if u == "U0098" else windows[u]
                prefix = "partner_" if u == "U0098" else ""
                assert tuple(float(row[prefix + k]) for k in counts_keys) == hand
                if prefix:
                    assert hand == expected_partner_counts
                    assert len(cons) == 20 and actual_z[u, a, genes[0]] == -3
                    assert actual_z[u, a, genes[30]] == 3
                for kind, ranked in (("conserved", cons), ("discordant", discord)):
                    marks = [r for r in figures if r["kind"] == kind]
                    assert [r["wbgene"] for r in marks] == ranked
                    for i, r in enumerate(marks, 1):
                        gene = r["wbgene"]
                        assert (
                            r["rank"] == str(i) and r["public_name"] == f"test-{genes.index(gene)}"
                        )
                        _replay_score(r["z_a"], z[u, a, gene])
                        _replay_score(r["z_b"], z[u, b, gene])
                        _replay_score(r["stouffer"], stouffer[gene])
                    total_marks += len(marks)
        else:
            assert not profiles and not table("genes")

        pairs = {(r["unit_u"], r["unit_v"]): r for r in table("pairs")}
        assert pairs.keys() == {(u, v) for u, v, _ in expected_pairs[segment, stage]}
        for u, v, n_pair in expected_pairs[segment, stage]:
            r = pairs[u, v]
            assert r["n_genes"] == str(n_pair)
            active = max(count[units.index(u)], count[units.index(v)])
            assert r["k_a"] == r["k_b"] == str(active)
            pair_y = {
                (d, g): (means[segment][u][side][i] - means[segment][v][side][i])
                / sigma[segment][side][i]
                for side, d in enumerate(datasets)
                for i, g in enumerate(genes)
                if g in kept
            }
            pair_keep = [g for g in kept if abs(pair_y[a, g]) > 1e-12 and abs(pair_y[b, g]) > 1e-12]
            assert len(pair_keep) == n_pair
            actual = {
                (r["dataset"], r["wbgene"]): r
                for r in table("pair_y")
                if (r["unit_u"], r["unit_v"]) == (u, v)
            }
            assert actual.keys() == pair_y.keys()
            total_pair_y += len(pair_y)
            for key, value in pair_y.items():
                _replay_score(actual[key]["y"], value)
                assert actual[key]["kept"] == str(key[1] in pair_keep).lower()
            replayed_pair_keep = [
                g for g in kept if all(abs(float(actual[d, g]["y"])) > 1e-12 for d in datasets)
            ]
            assert replayed_pair_keep == pair_keep
            deletions = [
                r
                for r in table("jackknife")
                if r["row_kind"] == "pair" and (r["unit_u"], r["unit_v"]) == (u, v)
            ]
            if n_pair < 100:
                assert r["status"] == "not assessable" and r["reason"] == "few_genes"
                assert r["p"] == r["q"] == r["se_jk"] == r["lower"] == ""
                assert not deletions
            else:
                p = _replay_rank(
                    [pair_y[a, g] for g in pair_keep], [pair_y[b, g] for g in pair_keep]
                )
                assert r["status"] == "consistent" and r["reason"] == ""
                _replay_score(r["p"], p)
                p_replayed = _replay_rank(
                    [float(actual[a, g]["y"]) for g in replayed_pair_keep],
                    [float(actual[b, g]["y"]) for g in replayed_pair_keep],
                )
                _replay_score(r["p"], p_replayed)
                _replay_score(r["lower"], p)
                assert float(r["se_jk"]) == pytest.approx(0.0, abs=1e-15)
                assert float(r["q"]) == pytest.approx(6.313751514675)
                assert len(deletions) == 2 * active
                for deletion in deletions:
                    _replay_score(deletion["p"], p)
                total_deletions += len(deletions)
        window_deletions = [r for r in table("jackknife") if r["row_kind"] == "window"]
        if segment == "cl":
            assert len(window_deletions) == 2 * max(count) * len(units)
            for row in window_deletions:
                assert row["identity_defined"] == "false" and row["identity_pass"] == ""
                _replay_score(row["s_self"], scores[row["unit_id"], row["unit_id"]])
            total_deletions += len(window_deletions)
        else:
            assert not window_deletions
    assert len(tables["marker_windows.tsv"]) == total_windows
    assert len(tables["marker_z.tsv"]) == total_z
    assert len(tables["marker_profiles.tsv"]) == total_profiles
    assert len(tables["marker_pair_y.tsv"]) == total_pair_y
    assert len(tables["marker_genes.tsv"]) == total_marks
    assert len(tables["marker_jackknife.tsv"]) == total_deletions
