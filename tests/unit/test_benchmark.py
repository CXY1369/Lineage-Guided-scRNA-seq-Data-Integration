"""Test the 0d2a benchmark frame (design note r3, rules B1-B8) on hand-built cells."""

from __future__ import annotations

from dataclasses import fields, replace

import numpy as np
import pytest

import lgi.benchmark as bench
from lgi.benchmark import (
    BenchmarkRow,
    Cells,
    MethodOutput,
    Row,
    StateScore,
    contrast_jackknife,
    drop_replicate,
    eligible_rows,
    parametric_score,
    phase3_hold,
    score_state,
    transfer,
    window_predictions,
)
from lgi.errors import DataContractError

SIGMA2 = np.array([1.0, 3.0])
P_PREDICTION = {"A": np.array([3.0, 3.0]), "B": np.array([20.0, 20.0])}
WINDOW_CELLS = {"A": frozenset({"A"}), "B": frozenset({"B"})}


def _cells(rows: list[tuple[str, str, str, float, float, float]]) -> Cells:
    """Build cells from (obs_id, window, replicate, weight, value, coordinate)."""
    ids, windows, replicates, weights, values, coordinates = zip(*rows, strict=True)
    value = np.asarray(values, dtype=float)
    return Cells(
        np.asarray(ids),
        np.asarray(windows),
        np.asarray(replicates),
        np.asarray(windows),
        np.asarray(weights, dtype=float),
        np.column_stack([value, value]),
        np.asarray(coordinates, dtype=float)[:, None],
    )


def _target() -> Cells:
    return _cells(
        [
            ("t1", "A", "b1", 1.0, 1.0, 0.1),
            ("t2", "A", "b1", 1.0, 3.0, -0.1),
            ("t3", "A", "b2", 1.0, 5.0, 0.2),
            ("t4", "B", "b1", 1.0, 10.0, 10.0),
            ("t5", "B", "b2", 1.0, 20.0, 10.2),
            ("t6", "B", "b2", 1.0, 30.0, 9.9),
            ("t7", "", "b3", 1.0, 100.0, 50.0),
        ]
    )


def _source() -> Cells:
    return _cells(
        [
            ("s1", "A", "e1", 1.0, 0.0, 0.0),
            ("s2", "A", "e2", 3.0, 4.0, 0.4),
            ("s3", "B", "e1", 1.0, 20.0, 10.0),
        ]
    )


def _by_coordinate(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
    return MethodOutput("coordinates", source.features, donors.features)


def _by_expression(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
    return MethodOutput("expression", source.expression)


def _score(method, **kwargs) -> StateScore:
    options = {"k_max": 2, "floor": 1, "seed": 7} | kwargs
    return score_state(_source(), _target(), method, P_PREDICTION, SIGMA2, **options)


def test_eligible_rows_cap_k_by_the_cells_in_other_replicates() -> None:
    """Check B1: k is the smaller of k_max and the same-window cells elsewhere."""
    rows = eligible_rows(_source(), _target(), k_max=2, floor=1)
    assert rows == (Row("A", "b1", 1), Row("A", "b2", 2), Row("B", "b1", 2), Row("B", "b2", 1))


def test_eligible_rows_apply_the_floor_and_need_two_replicates_and_a_source() -> None:
    """Check B1's three exclusions and its parameter contract."""
    assert eligible_rows(_source(), _target(), k_max=2, floor=2) == (
        Row("A", "b2", 2),
        Row("B", "b1", 2),
    )
    one_replicate = drop_replicate(_target(), "b2")
    assert eligible_rows(_source(), one_replicate, k_max=2, floor=1) == ()
    no_source = _source().take(_source().window != "B")
    assert {row.window for row in eligible_rows(no_source, _target(), k_max=2, floor=1)} == {"A"}
    zero_weight = _source()
    zero_weight.weight[2] = 0.0
    assert {row.window for row in eligible_rows(zero_weight, _target(), k_max=2, floor=1)} == {"A"}
    for k_max, floor in ((0, 1), (2, 0), (1, 2)):
        with pytest.raises(DataContractError):
            eligible_rows(_source(), _target(), k_max=k_max, floor=floor)


def test_transfer_breaks_a_distance_tie_by_donor_id() -> None:
    """Check B3: of two donors at the same distance the smaller id is taken."""
    predicted, chosen = transfer(
        np.array([[0.0]]),
        np.array([[1.0], [-1.0], [3.0]]),
        np.array([[10.0], [20.0], [30.0]]),
        np.array(["b", "a", "c"]),
        1,
    )
    assert chosen.tolist() == [[1]]
    assert predicted.tolist() == [[20.0]]
    with pytest.raises(DataContractError):
        transfer(np.zeros((1, 1)), np.zeros((2, 1)), np.zeros((2, 1)), np.array(["a", "b"]), 3)
    with pytest.raises(DataContractError):
        transfer(np.zeros((1, 2)), np.zeros((2, 1)), np.zeros((2, 1)), np.array(["a", "b"]), 1)


def test_score_state_matches_the_hand_computed_coordinates_case() -> None:
    """Check B2-B4 on four rows: predictions 5, 2, 25, 10 against targets 2, 5, 10, 25."""
    state = _score(_by_coordinate)
    assert state.status == "computed" and not state.transductive
    assert [(row.window, row.replicate, row.k) for row in state.rows] == [
        ("A", "b1", 1),
        ("A", "b2", 2),
        ("B", "b1", 2),
        ("B", "b2", 1),
    ]
    assert [row.prediction.tolist() for row in state.rows] == [[5, 5], [2, 2], [25, 25], [10, 10]]
    assert [row.d2_method for row in state.rows] == [18.0, 18.0, 450.0, 450.0]
    assert [row.d2_p for row in state.rows] == [2.0, 8.0, 200.0, 50.0]
    assert state.r_method == pytest.approx(58.5)
    assert state.r_p == pytest.approx(16.25)
    assert state.contrast == pytest.approx(42.25)
    assert [row.m_eff for row in state.rows] == [1.0, 1.0, 1.0, 1.0]
    assert state.r_descriptive == pytest.approx(29.25)


def test_window_weights_make_each_window_count_once() -> None:
    """Check B4: a window with three rows weighs the same as a window with two."""
    extra = _cells([("t8", "A", "b4", 1.0, 5.0, 0.2)])
    target = Cells(
        *(
            np.concatenate([a, b])
            for a, b in zip(vars(_target()).values(), vars(extra).values(), strict=True)
        )
    )
    state = score_state(
        _source(), target, _by_expression, P_PREDICTION, SIGMA2, k_max=2, floor=1, seed=1
    )
    assert [(row.window, row.replicate) for row in state.rows][:3] == [
        ("A", "b1"),
        ("A", "b2"),
        ("A", "b4"),
    ]
    # A: z = 2, 5, 5 against 3 -> 2, 8, 8 (mean 6); B: 200, 50 (mean 125); divisor 2 * 4.
    assert state.r_method == pytest.approx((6.0 + 125.0) / 8.0)


def test_expression_output_is_scored_with_the_library_weights() -> None:
    """Check B3: weights 1 and 3 on predictions 0 and 4 give 3, the value P predicts."""
    state = _score(_by_expression)
    assert [row.prediction.tolist() for row in state.rows] == [[3, 3], [3, 3], [20, 20], [20, 20]]
    assert state.r_method == pytest.approx(16.25)
    assert state.contrast == pytest.approx(0.0)
    assert state.r_descriptive == pytest.approx(16.25)  # no donor, so no donor-noise factor
    assert all(np.isinf(row.m_eff) for row in state.rows)


def test_m_eff_counts_donor_replicates_by_weight() -> None:
    """Check B4's descriptive m: two donors in two replicates give m = 2."""
    target = _cells(
        [
            ("t1", "A", "b1", 1.0, 1.0, 0.0),
            ("t3", "A", "b2", 1.0, 5.0, 0.2),
            ("t8", "A", "b3", 1.0, 7.0, 0.3),
        ]
    )
    source = _cells([("s1", "A", "e1", 1.0, 0.0, 0.0)])
    state = score_state(
        source, target, _by_coordinate, {"A": np.zeros(2)}, SIGMA2, k_max=2, floor=1, seed=1
    )
    first = state.rows[0]
    assert (first.replicate, first.k, first.m_eff) == ("b1", 2, 2.0)
    assert first.prediction.tolist() == [6.0, 6.0]
    # three rows, k = 2: m = 2, 2, 2; z = 1, 5, 7 against 6, 4, 3 -> d2 = 50, 2, 32.
    assert [row.m_eff for row in state.rows] == [2.0, 2.0, 2.0]
    assert state.r_method == pytest.approx(84.0 / 12.0)
    assert state.r_descriptive == pytest.approx(84.0 / 18.0)


def test_the_target_is_the_weighted_pseudobulk_of_the_row() -> None:
    """Check B4: target weights 1 and 3 on values 1 and 3 give z = 2.5, not 2."""
    target = _target()
    target.weight[1] = 3.0
    state = score_state(
        _source(), target, _by_expression, P_PREDICTION, SIGMA2, k_max=2, floor=1, seed=1
    )
    assert state.rows[0].d2_method == pytest.approx(2 * 0.5**2)


def test_the_target_replicate_is_never_among_the_fitted_or_donor_cells() -> None:
    """Check B2: one call per target replicate, each without that replicate's cells."""
    seen: list[tuple[str, ...]] = []

    def method(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
        seen.append(tuple(sorted(set(donors.replicate.tolist()))))
        assert seed == 7 and len(source.obs_id) == 3
        return _by_coordinate(source, donors, seed=seed)

    _score(method)
    assert seen == [("b2", "b3"), ("b1", "b3")]


def test_a_label_using_method_is_refitted_per_row_with_that_window_blanked() -> None:
    """Check B2: four rows give four calls, each without the scored window's labels."""
    seen: list[tuple[tuple[str, ...], tuple[str, ...]]] = []

    def method(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
        seen.append((tuple(source.labels.tolist()), tuple(sorted(set(donors.labels.tolist())))))
        return _by_coordinate(source, donors, seed=seed)

    method.uses_labels = True
    state = _score(method, window_cells=WINDOW_CELLS)
    assert state.status == "computed" and len(seen) == 4
    assert seen[0] == (("", "", "B"), ("", "B"))
    assert seen[2] == (("A", "A", ""), ("", "A"))
    assert state.r_method == pytest.approx(58.5)


@pytest.mark.parametrize(
    ("output", "reason"),
    [
        (lambda s, d: (_ for _ in ()).throw(ValueError("boom")), "method_failed:ValueError"),
        (
            lambda s, d: MethodOutput("coordinates", s.features * np.nan, d.features),
            "method_failed:DataContractError",
        ),
        (
            lambda s, d: MethodOutput("coordinates", s.features, d.features[:-1]),
            "method_failed:DataContractError",
        ),
        (
            lambda s, d: MethodOutput("expression", s.expression[:, :1]),
            "method_failed:DataContractError",
        ),
        (lambda s, d: MethodOutput("graph", s.features), "method_failed:DataContractError"),
        (lambda s, d: None, "method_failed:DataContractError"),
    ],
)
def test_any_method_failure_makes_the_whole_state_not_computed(output, reason) -> None:
    """Check B5: a raise, a non-finite value or a wrong shape scores no row at all."""
    state = _score(lambda source, donors, *, seed: output(source, donors))
    assert (state.status, state.reason, state.rows) == ("not_computed", reason, ())
    assert np.isnan(state.contrast)


def test_a_failure_in_a_later_fit_discards_the_earlier_rows() -> None:
    """Check B5: no partial row set survives a failure of the second fit."""
    calls: list[int] = []

    def method(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("second fit")
        return _by_coordinate(source, donors, seed=seed)

    state = _score(method)
    assert (state.status, state.reason, state.rows) == (
        "not_computed",
        "method_failed:RuntimeError",
        (),
    )


def test_a_state_without_eligible_rows_and_bad_frame_inputs() -> None:
    """Check the no-row status and the frame's own contract breaches."""
    one = drop_replicate(_target(), "b2")
    state = score_state(
        _source(), one, _by_coordinate, P_PREDICTION, SIGMA2, k_max=2, floor=1, seed=1
    )
    assert (state.status, state.reason) == ("not_computed", "no_eligible_row")
    with pytest.raises(DataContractError):
        score_state(
            _source(),
            _target(),
            _by_coordinate,
            {"A": np.zeros(2)},
            SIGMA2,
            k_max=2,
            floor=1,
            seed=1,
        )
    # r2.4 C8 M34: the divisor check also refuses a zero sum; this names sigma2_t's own check
    for sigma2 in (np.array([1.0]), np.array([0.0, 0.0]), np.array([1.0, np.nan])):
        with pytest.raises(DataContractError, match="sigma2_t"):
            score_state(
                _source(), _target(), _by_coordinate, P_PREDICTION, sigma2, k_max=2, floor=1, seed=1
            )
    bad_p = {"A": np.array([np.nan, 0.0]), "B": np.zeros(2)}
    with pytest.raises(DataContractError):
        score_state(_source(), _target(), _by_coordinate, bad_p, SIGMA2, k_max=2, floor=1, seed=1)


def test_a_transductive_fit_sees_every_target_cell_and_cannot_enter_a_contrast() -> None:
    """Check B2: the transductive call is one fit on all cells and is refused by B6."""
    seen: list[int] = []

    def method(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
        seen.append(len(donors.obs_id))
        return _by_coordinate(source, donors, seed=seed)

    state = _score(method, transductive=True)
    assert seen == [7] and state.transductive
    assert state.r_method == pytest.approx(58.5)
    with pytest.raises(DataContractError):
        contrast_jackknife(
            "m", state, {"s1": _state(0.0), "t1": _state(0.0)}, ["s1"], ["t1"], m_count=1
        )
    mixed = {"s1": state, "t1": _state(0.0)}
    with pytest.raises(DataContractError):
        contrast_jackknife("m", _state(0.0), mixed, ["s1"], ["t1"], m_count=1)
    clean = {"s1": _state(0.0), "t1": _state(0.0)}
    assert (
        contrast_jackknife("m", _state(0.0), clean, ["s1"], ["t1"], m_count=1).status == "computed"
    )


def _state(contrast: float, status: str = "computed", reason: str = "") -> StateScore:
    # r_method differs from the contrast so that reading the wrong field is caught
    return StateScore(status, reason, contrast + 100.0, 100.0, contrast, 0.0, (), False)


def test_contrast_jackknife_matches_the_hand_value() -> None:
    """Check B6: se^2 = (1/2)(0.08) + (1/2)(0.5) = 0.29 and z_M for M = 12."""
    deletions = {"s1": _state(0.8), "s2": _state(1.2), "t1": _state(1.0), "t2": _state(2.0)}
    row = contrast_jackknife("m", _state(1.0), deletions, ["s1", "s2"], ["t1", "t2"], m_count=12)
    assert row.status == "computed"
    assert row.z_m == pytest.approx(2.6382573, abs=1e-6)
    assert row.se == pytest.approx(np.sqrt(0.29))
    assert row.adjusted_hi == pytest.approx(1.0 + 2.6382573 * np.sqrt(0.29), abs=1e-6)
    assert phase3_hold([row]) == ""


def test_a_not_computed_state_holds_phase_3() -> None:
    """Check B6 and B7: one failed deletion leaves no bound and names the benchmark."""
    deletions = {
        "s1": _state(0.8),
        "s2": _state(np.nan, "not_computed", "method_failed:X"),
        "t1": _state(1.0),
        "t2": _state(2.0),
    }
    row = contrast_jackknife("m", _state(1.0), deletions, ["s1", "s2"], ["t1", "t2"], m_count=3)
    assert (row.status, row.reason) == ("not_computed", "method_failed:X")
    assert np.isnan(row.adjusted_hi) and np.isnan(row.contrast)
    good = BenchmarkRow("ok", "computed", "", 0.0, 0.1, 2.0, 0.2)
    assert phase3_hold([good, row]) == "benchmark_not_computed:m"
    assert phase3_hold([]) == ""
    unbounded = BenchmarkRow("nb", "computed", "", 0.0, np.nan, 2.0, np.nan)
    assert phase3_hold([unbounded]) == "benchmark_not_computed:nb"
    with pytest.raises(DataContractError):
        contrast_jackknife("m", _state(1.0), {"s1": _state(0.8)}, ["s1", "s2"], ["t1"], m_count=3)
    with pytest.raises(DataContractError, match="list is empty"):
        contrast_jackknife("m", _state(1.0), deletions, ["s1", "s2"], ["t1", "t2"], m_count=0)


def test_window_predictions_average_the_eligible_rows() -> None:
    """Check B8: A is the mean of 5 and 2, B of 25 and 10; a failed state has none."""
    means = window_predictions(_score(_by_coordinate))
    assert {key: value.tolist() for key, value in means.items()} == {
        "A": [3.5, 3.5],
        "B": [17.5, 17.5],
    }
    with pytest.raises(DataContractError):
        window_predictions(_state(np.nan, "not_computed", "x"))


def test_the_lower_squared_error_gets_the_lower_score_and_contrast() -> None:
    """Check the ranking property: the divisor does not depend on the method."""

    def shifted(amount: float):
        def method(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
            return MethodOutput("expression", source.expression + amount)

        return method

    near, far = _score(shifted(0.5)), _score(shifted(6.0))
    d2 = lambda state: sum(row.d2_method for row in state.rows)  # noqa: E731
    assert d2(near) < d2(far)
    assert near.r_method < far.r_method and near.contrast < far.contrast


def test_identity_embedding_beats_uncorrected_components_under_a_batch_offset() -> None:
    """Check on simulated cells that the frame separates a correct from a naive embedding."""
    rng = np.random.default_rng(20261130)
    n_windows, n_genes = 6, 60
    mu = rng.normal(0.0, 1.0, (n_windows, n_genes))
    rows_t, rows_s = [], []
    for window in range(n_windows):
        for replicate in ("b1", "b2", "b3"):
            for cell in range(4):
                rows_t.append((f"t{window}{replicate}{cell}", f"w{window}", replicate))
        for library in range(3):
            rows_s.append((f"s{window}{library}", f"w{window}", f"e{library}"))

    def build(rows, offset):
        ids, windows, replicates = (np.asarray(col) for col in zip(*rows, strict=True))
        index = np.array([int(name[1:]) for name in windows])
        expression = mu[index] + offset + rng.normal(0.0, 0.3, (len(rows), n_genes))
        return Cells(
            ids,
            windows,
            replicates,
            windows,
            np.ones(len(rows)),
            expression,
            np.eye(n_windows)[index],
        ), expression

    target, _ = build(rows_t, 0.0)
    source, source_expression = build(rows_s, 3.0)

    def identity(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
        return MethodOutput("coordinates", source.features, donors.features)

    def components(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
        both = np.vstack([source.expression, donors.expression])
        centred = both - both.mean(axis=0)
        basis = np.linalg.svd(centred, full_matrices=False)[2][:5].T
        return MethodOutput(
            "coordinates",
            centred[: len(source.obs_id)] @ basis,
            centred[len(source.obs_id) :] @ basis,
        )

    p = {f"w{window}": mu[window] for window in range(n_windows)}
    options = {"k_max": 5, "floor": 2, "seed": 1}
    good = score_state(source, target, identity, p, np.full(n_genes, 0.09), **options)
    naive = score_state(source, target, components, p, np.full(n_genes, 0.09), **options)
    assert source_expression.mean() > 2.0
    assert good.status == naive.status == "computed"
    assert good.r_method < 0.7 and naive.r_method > 3.0 * good.r_method


def test_review_round_contracts() -> None:
    """Check the input contracts added after the prototype review (2026-11-30)."""
    score = lambda **kw: score_state(  # noqa: E731
        **(
            {
                "source": _source(),
                "target": _target(),
                "method": _by_coordinate,
                "p_prediction": P_PREDICTION,
                "sigma2_t": SIGMA2,
                "k_max": 2,
                "floor": 1,
                "seed": 1,
            }
            | kw
        )
    )
    with pytest.raises(DataContractError):  # a prediction of the wrong length must not broadcast
        score(p_prediction={"A": np.array([3.0]), "B": np.array([20.0])})
    with pytest.raises(DataContractError):
        score(sigma2_t=np.array([-1.0, 2.0]))
    duplicated = _source()  # source ids never reach the transfer, so only this check sees them
    duplicated.obs_id[1] = "s1"
    with pytest.raises(DataContractError):
        score(source=duplicated)
    negative = _source()
    negative.weight[0] = -1.0
    with pytest.raises(DataContractError):
        score(source=negative)
    broken = _target()
    broken.expression[6, 0] = np.nan  # a donor that is never chosen
    with pytest.raises(DataContractError):
        score(target=broken)
    with pytest.raises(DataContractError):
        transfer(np.zeros((1, 1)), np.zeros((2, 1)), np.zeros((2, 1)), np.array(["a", "a"]), 1)
    with pytest.raises(DataContractError):
        transfer(np.zeros((1, 1)), np.zeros((2, 1)), np.zeros((2, 1)), np.array(["a", "a", "b"]), 1)
    with pytest.raises(DataContractError):
        contrast_jackknife("m", _state(1.0), {"x": _state(0.5)}, ["x"], ["x"], m_count=1)
    both = {"x": _state(0.5), "y": _state(0.5)}
    with pytest.raises(DataContractError, match="list is empty"):
        contrast_jackknife("m", _state(1.0), both, ["x"], ["y"], m_count=-1)


def test_fix_round_contracts() -> None:
    """Check each contract of the confirmation review (2026-11-30), each by its own message."""
    score = lambda **kw: score_state(  # noqa: E731
        **(
            {
                "source": _source(),
                "target": _target(),
                "method": _by_coordinate,
                "p_prediction": P_PREDICTION,
                "sigma2_t": SIGMA2,
                "k_max": 2,
                "floor": 1,
                "seed": 1,
            }
            | kw
        )
    )
    for bad in (np.nan, np.inf):  # K3: a non-finite weight, not only a negative one
        source = _source()
        source.weight[0] = bad
        with pytest.raises(DataContractError, match="weights must be finite"):
            score(source=source)
    target = _target()  # K4: the target cells are checked too
    target.obs_id[1] = "t1"
    with pytest.raises(DataContractError, match="^observation ids are not unique"):
        score(target=target)
    target = _target()
    target.weight[0] = -0.5  # the replicate's weights still have a positive sum
    with pytest.raises(DataContractError, match="weights must be finite"):
        score(target=target)
    with pytest.raises(DataContractError, match="coordinates and one id"):  # K2
        transfer(np.zeros((1, 0)), np.zeros((2, 0)), np.zeros((2, 1)), np.array(["a", "b"]), 1)
    for expression in (np.zeros(2), np.zeros((2, 1, 1))):  # K9
        with pytest.raises(DataContractError, match="at least k donors"):
            transfer(np.zeros((1, 1)), np.zeros((2, 1)), expression, np.array(["a", "b"]), 1)
    both = {"x": _state(0.5), "y": _state(0.5)}
    with pytest.raises(DataContractError, match="listed twice"):  # K5: twice on one side
        contrast_jackknife("m", _state(1.0), both, ["x", "x"], ["y"], m_count=1)
    for alpha in (0.0, 1.0, 1.5, np.nan):  # K7
        with pytest.raises(DataContractError, match="alpha"):
            contrast_jackknife("m", _state(1.0), both, ["x"], ["y"], m_count=3, alpha=alpha)
    extra = both | {"z": _state(np.nan, "not_computed", "method_failed:X")}
    with pytest.raises(DataContractError, match="unknown clusters"):  # K8
        contrast_jackknife("m", _state(1.0), extra, ["x"], ["y"], m_count=1)


@pytest.mark.parametrize(
    "output",
    [
        lambda s, d: MethodOutput("coordinates", s.features, d.features * np.nan),
        lambda s, d: MethodOutput("expression", s.expression * np.nan),
        lambda s, d: MethodOutput("coordinates", s.features[:-1], d.features),
        lambda s, d: MethodOutput("coordinates", np.zeros((len(s), 0)), np.zeros((len(d), 0))),
    ],
)
def test_more_malformed_outputs_are_a_status(output) -> None:
    """Check B5 for non-finite donors, non-finite expression, a short source, no dimension."""
    state = _score(lambda source, donors, *, seed: output(source, donors))
    assert (state.status, state.reason) == ("not_computed", "method_failed:DataContractError")


def test_distance_is_euclidean_in_two_dimensions() -> None:
    """Check B3: (2, 2) is nearer than (3, 0) by the Euclidean distance, farther by the L1."""
    predicted, chosen = transfer(
        np.array([[0.0, 0.0]]),
        np.array([[3.0, 0.0], [2.0, 2.0]]),
        np.array([[10.0], [20.0]]),
        np.array(["a", "b"]),
        1,
    )
    assert (chosen.tolist(), predicted.tolist()) == ([[1]], [[20.0]])


def test_m_eff_uses_the_library_weights() -> None:
    """Check B4: weights 3/4 and 1/4 on libraries borrowing from b2 and b3 give m = 1.6."""
    target = _cells(
        [
            ("t1", "A", "b1", 1.0, 1.0, 0.0),
            ("t3", "A", "b2", 1.0, 5.0, 0.2),
            ("t8", "A", "b3", 1.0, 7.0, 0.9),
        ]
    )
    source = _cells([("s1", "A", "e1", 3.0, 0.0, 0.2), ("s2", "A", "e2", 1.0, 0.0, 0.9)])
    state = score_state(
        source, target, _by_coordinate, {"A": np.zeros(2)}, SIGMA2, k_max=1, floor=1, seed=1
    )
    first = state.rows[0]
    assert (first.replicate, first.k) == ("b1", 1)
    assert first.prediction.tolist() == [5.5, 5.5]  # 3/4 * 5 + 1/4 * 7
    assert first.m_eff == pytest.approx(1.0 / (0.75**2 + 0.25**2))


def test_a_transductive_label_using_method_is_still_fitted_per_row() -> None:
    """Check B2 after the review: four rows give four calls also when transductive."""
    calls: list[int] = []

    def method(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
        calls.append(len(donors))
        return _by_coordinate(source, donors, seed=seed)

    method.uses_labels = True
    state = _score(method, transductive=True, window_cells=WINDOW_CELLS)
    assert state.status == "computed" and calls == [7, 7, 7, 7]


def test_the_benchmark_row_lists_what_survived_each_state() -> None:
    """Check B6: (state, windows, rows) for the full data and every deletion, in order."""
    full = _score(_by_coordinate)
    less = score_state(
        _source(),
        drop_replicate(_target(), "b2"),
        _by_coordinate,
        P_PREDICTION,
        SIGMA2,
        k_max=2,
        floor=1,
        seed=7,
    )
    row = contrast_jackknife("m", full, {"e1": full, "b2": less}, ["e1"], ["b2"], m_count=1)
    assert row.survival == (("full", 2, 4), ("e1", 2, 4), ("b2", 0, 0))
    assert (row.status, row.reason) == ("not_computed", "no_eligible_row")
    row = contrast_jackknife("m", full, {"e1": full, "b2": full}, ["e1"], ["b2"], m_count=1)
    assert row.status == "computed"
    assert row.survival == (("full", 2, 4), ("e1", 2, 4), ("b2", 2, 4))


# 0d2a.2 library changes (design note r2 section 1, (a) to (f))


def _wide(cells: Cells, third: list[float]) -> Cells:
    """Add a third expression column (a V6-only gene) to hand-built cells."""
    column = np.asarray(third, dtype=float)[:, None]
    return Cells(
        cells.obs_id,
        cells.window,
        cells.replicate,
        cells.labels,
        cells.weight,
        np.hstack([cells.expression, column]),
        cells.features,
    )


def test_a_score_mask_scores_the_evaluation_genes_and_keeps_every_prediction_column() -> None:
    """(a): an error on an unscored column changes no score; predictions keep that column."""
    base = _score(_by_coordinate)
    target = _wide(_target(), [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    source = _wide(_source(), [1e6, 1e6, 1e6])
    mask = np.array([True, True, False])
    state = score_state(
        source,
        target,
        _by_expression,
        P_PREDICTION,
        SIGMA2,
        k_max=2,
        floor=1,
        seed=7,
        score_mask=mask,
    )
    plain = _score(_by_expression)
    assert (state.r_method, state.r_p, state.contrast) == (
        plain.r_method,
        plain.r_p,
        plain.contrast,
    )
    assert all(row.prediction.shape == (3,) and row.prediction[2] == 1e6 for row in state.rows)
    assert all(row.z.shape == (2,) for row in state.rows)
    coordinate = score_state(
        _source(),
        _wide(_target(), [9.0] * 7),
        _by_coordinate,
        P_PREDICTION,
        SIGMA2,
        k_max=2,
        floor=1,
        seed=7,
        score_mask=mask,
    )
    assert coordinate.r_method == base.r_method and coordinate.denominator == base.denominator
    assert coordinate.rows[0].prediction[2] == 9.0
    for bad, match in (
        (np.array([1, 1, 0]), "score_mask"),
        (np.array([True, True]), "score_mask"),
        (np.array([False, False, False]), "score_mask"),
        (np.array([True, False, False]), "sigma2_t"),
    ):
        with pytest.raises(DataContractError, match=match):
            score_state(
                _source(),
                target,
                _by_coordinate,
                P_PREDICTION,
                SIGMA2,
                k_max=2,
                floor=1,
                seed=7,
                score_mask=bad,
            )


def test_a_second_parametric_prediction_is_scored_on_the_same_rows_and_divisor() -> None:
    """(b): B1g beside B1 without a second fit; same rows, same divisor, same order of sums."""
    calls: list[int] = []

    def method(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
        calls.append(1)
        return _by_coordinate(source, donors, seed=seed)

    state = _score(method)
    r_p, d2 = parametric_score(state, P_PREDICTION)
    assert r_p == state.r_p and d2 == tuple(row.d2_p for row in state.rows) and len(calls) == 2
    other = {"A": np.array([4.0, 2.0]), "B": np.array([25.0, 15.0])}
    r_other, d2_other = parametric_score(state, other)
    hand = [
        sum((row.z - other[row.window]) ** 2) for row in state.rows
    ]  # rows A/b1, A/b2, B/b1, B/b2; each window has two rows
    assert d2_other == pytest.approx(tuple(hand))
    assert r_other == pytest.approx(sum(value / 2.0 for value in hand) / state.denominator)
    assert state.denominator == pytest.approx(2.0 * SIGMA2.sum())
    with pytest.raises(DataContractError, match="missing"):
        parametric_score(state, {"A": other["A"]})
    with pytest.raises(DataContractError, match="shape"):
        parametric_score(state, {"A": np.zeros(3), "B": np.zeros(2)})
    with pytest.raises(DataContractError, match="prediction of A is not finite"):  # r2.3 N10
        parametric_score(state, {"A": np.array([np.nan, 0.0]), "B": np.zeros(2)})
    with pytest.raises(DataContractError, match="computed state"):
        parametric_score(_state(0.0, "not_computed", "x"), P_PREDICTION)


@pytest.mark.parametrize(
    "field",
    ["obs_id", "window", "replicate", "labels", "weight", "expression", "features"],
)
def test_cells_check_their_shapes_on_construction(field: str) -> None:
    """(c): every array has one entry per observation; the two matrices are two-dimensional."""
    good = _target()
    arrays = {name: getattr(good, name) for name in good.__dataclass_fields__}
    short = dict(arrays, **{field: arrays[field][:-1]})
    with pytest.raises(DataContractError, match="one"):
        Cells(**short)
    flat = arrays[field].reshape(-1) if arrays[field].ndim == 2 else arrays[field][:, None]
    with pytest.raises(DataContractError, match="one"):
        Cells(**dict(arrays, **{field: flat}))


def test_a_zero_weight_row_raises_before_any_method_is_called() -> None:
    """(d): an eligible row whose target weights sum to zero is a data error, not a skip."""
    calls: list[int] = []

    def method(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
        calls.append(1)
        return _by_coordinate(source, donors, seed=seed)

    target = _target()
    target.weight[5] = 0.0
    target.weight[4] = 0.0  # window B, replicate b2
    with pytest.raises(DataContractError, match="zero weight in window B"):
        score_state(_source(), target, method, P_PREDICTION, SIGMA2, k_max=2, floor=1, seed=7)
    assert calls == []


def test_a_non_finite_parametric_prediction_raises_before_any_method_is_called() -> None:
    """r2.1 FX4: P's predictions are checked before the first fit, not after the last."""
    calls: list[int] = []

    def method(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
        calls.append(1)
        return _by_coordinate(source, donors, seed=seed)

    bad = {**P_PREDICTION, "B": np.array([np.nan, 20.0])}
    with pytest.raises(DataContractError, match="prediction of B is not finite"):
        score_state(_source(), _target(), method, bad, SIGMA2, k_max=2, floor=1, seed=7)
    assert calls == []


def test_fits_that_return_different_output_kinds_are_not_computed() -> None:
    """r2.1 D61 = A: a method whose fits differ in output kind is not scored."""
    calls: list[int] = []

    def method(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
        calls.append(1)
        chosen = _by_expression if len(calls) == 1 else _by_coordinate
        return chosen(source, donors, seed=seed)

    state = _score(method)
    assert (state.status, state.reason, state.rows) == (
        "not_computed",
        "method_failed:mixed_kinds",
        (),
    )
    assert len(calls) == 2  # two inductive fits (b1, b2): the second differs
    assert _score(_by_expression).status == "computed"  # one kind throughout is scored


@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_an_infinite_parametric_prediction_raises_before_any_method_is_called(bad) -> None:
    """r2.2 FX18: +inf and -inf in P are refused like NaN, before the first fit."""
    calls: list[int] = []

    def method(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
        calls.append(1)
        return _by_coordinate(source, donors, seed=seed)

    with pytest.raises(DataContractError, match="prediction of A is not finite"):
        score_state(
            _source(),
            _target(),
            method,
            {**P_PREDICTION, "A": np.array([3.0, bad])},
            SIGMA2,
            k_max=2,
            floor=1,
            seed=7,
        )
    assert calls == []


@pytest.mark.parametrize("transductive", [False, True])
def test_a_mixed_kinds_state_keeps_its_transductive_flag(transductive) -> None:
    """r2.2 FX18: the D61 status keeps the state's transductive flag."""
    calls: list[int] = []

    def method(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
        calls.append(1)
        chosen = _by_expression if len(calls) == 1 else _by_coordinate
        return chosen(source, donors, seed=seed)

    method.uses_labels = True  # one fit per row, also when transductive
    state = _score(method, transductive=transductive, window_cells=WINDOW_CELLS)
    assert (state.status, state.reason, state.transductive) == (
        "not_computed",
        "method_failed:mixed_kinds",
        transductive,
    )


def _overflowing_expression(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
    return MethodOutput("expression", np.full_like(source.expression, 1e200))


def _overflowing_coordinates(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
    return MethodOutput("coordinates", source.features * 1e200, donors.features * 1e200)


@pytest.mark.parametrize("method", [_overflowing_expression, _overflowing_coordinates])
@pytest.mark.parametrize("transductive", [False, True])
def test_an_output_whose_scoring_overflows_is_a_method_failure(method, transductive) -> None:
    """r2.2 D62 = B: finite but huge outputs overflow; the state is not_computed (B5).

    A squared error of 1e200 is inf, and squared donor distances of 1e200 are inf,
    which would make k-NN pick donors in id order with a finite score.
    """
    state = _score(method, transductive=transductive)
    assert (state.status, state.reason, state.rows, state.transductive) == (
        "not_computed",
        "method_failed:FloatingPointError",
        (),
        transductive,
    )
    assert _score(_by_coordinate, transductive=transductive).status == "computed"


def test_only_one_fit_is_held_at_a_time() -> None:
    """(e): the cells of one fit are released before the next fit is built."""
    import gc
    import weakref

    held: list[weakref.ref] = []
    alive_at_call: list[int] = []

    def method(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
        gc.collect()
        alive_at_call.append(sum(ref() is not None for ref in held))
        held.append(weakref.ref(donors))
        output = _by_coordinate(source, donors, seed=seed)
        coordinates = np.array(output.donors, dtype=float)  # held only by this fit's output
        held.append(weakref.ref(coordinates))
        return MethodOutput("coordinates", output.source, coordinates)

    method.uses_labels = True
    state = _score(method, window_cells=WINDOW_CELLS)
    assert state.status == "computed" and alive_at_call == [0, 0, 0, 0]
    assert state.r_method == pytest.approx(58.5)


def test_a_held_out_window_label_is_blanked_wherever_it_occurs() -> None:
    """(f): every observation whose label set shares a cell with the window loses its label."""
    seen: dict[str, tuple[list[str], list[str]]] = {}

    def method(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
        key = "A" if "A" not in set(source.labels) else "B"
        seen.setdefault(key, (source.labels.tolist(), donors.labels.tolist()))
        return _by_coordinate(source, donors, seed=seed)

    method.uses_labels = True
    target = _target()
    target = Cells(**{**target.__dict__, "labels": target.labels.astype(object)})
    target.labels[6] = "A|Z"  # outside every window, shares the cell A
    source = Cells(
        np.array(["s1", "s2", "s3", "s4", "s5"]),
        np.array(["A", "A", "B", "", ""]),
        np.array(["e1", "e2", "e1", "e9", "e9"]),
        np.array(["A", "A", "B", "A", "Z"]),
        np.array([1.0, 3.0, 1.0, 0.0, 0.0]),
        np.zeros((5, 2)),
        np.array([[0.0], [0.4], [10.0], [0.2], [5.0]]),
    )
    state = score_state(
        source,
        target,
        method,
        P_PREDICTION,
        SIGMA2,
        k_max=2,
        floor=1,
        seed=7,
        window_cells=WINDOW_CELLS,
    )
    assert state.status == "computed"
    assert seen["A"][0] == ["", "", "B", "", "Z"]
    assert "A|Z" not in seen["A"][1] and "A" not in seen["A"][1]
    assert seen["B"][0] == ["A", "A", "", "A", "Z"] and "A|Z" in seen["B"][1]
    with pytest.raises(DataContractError, match="cells of every window"):
        score_state(source, target, method, P_PREDICTION, SIGMA2, k_max=2, floor=1, seed=7)
    with pytest.raises(DataContractError, match="window cells are missing"):
        score_state(
            source,
            target,
            method,
            P_PREDICTION,
            SIGMA2,
            k_max=2,
            floor=1,
            seed=7,
            window_cells={"A": frozenset({"A"})},
        )


# r2.3 (after the r2.2 review): the frame is scored first, published values are checked,
# and tiny coordinates are refused (D63 = B)

BIG = float(np.finfo(float).max)


def _counted() -> tuple[object, list[int]]:
    calls: list[int] = []

    def method(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
        calls.append(seed)
        return MethodOutput("expression", source.expression)

    return method, calls


def _huge_target_expression() -> Cells:
    return replace(_target(), expression=_target().expression * 1e200)


def _with_weights(cells: Cells, value: float) -> Cells:
    return replace(cells, weight=np.full_like(cells.weight, value))


FRAME_CASES = {  # inputs, and the error each must give
    "P_1e200": (
        {"p_prediction": {"A": np.array([1e200, 1e200]), "B": np.array([20.0, 20.0])}},
        "inputs overflow",
    ),
    "target_expression_x1e200": ({"target": _huge_target_expression()}, "inputs overflow"),
    "target_weights_1e308": ({"target": _with_weights(_target(), 1e308)}, "inputs overflow"),
    "source_weights_1e308": ({"source": _with_weights(_source(), 1e308)}, "inputs overflow"),
    "sigma2_1e308": ({"sigma2_t": np.array([1e308, 1e308])}, "sigma2_t"),
    # r2.6 FX47: a subnormal divisor is below the floor (was "score of the frame")
    "sigma2_1e-320": ({"sigma2_t": np.array([1e-320, 1e-320])}, "frame's divisor"),
    # r2.6: a divisor above the floor (4e-290) under finite row errors (~1e20): R_P overflows
    "parametric_score_overflows": (
        {
            "sigma2_t": np.array([1e-290, 1e-290]),
            "p_prediction": {"A": np.array([1e10, 1e10]), "B": np.array([1e10, 1e10])},
        },
        "score of the frame",
    ),
    # a finite sum (1.1e308) over two windows makes the divisor overflow
    "divisor_overflows": ({"sigma2_t": np.array([1e308, 1e307])}, "divisor"),
    # r2.4 FX35: half of the smallest float rounds to 0, so the divisor would be 0
    "divisor_zero": ({"sigma2_t": np.array([5e-324, 0.0])}, "divisor"),
    # r2.4 FX35: a finite divisor (1.2e308) whose descriptive one (up to 2x) overflows
    "descriptive_divisor_overflows": ({"sigma2_t": np.array([6e307, 0.0])}, "divisor"),
}


@pytest.mark.parametrize("case", list(FRAME_CASES))
def test_an_overflowing_frame_is_a_contract_error_before_any_fit(case) -> None:
    """FX25: our own inputs overflowing is never reported as the method's failure.

    At r2.2 these gave method_failed:FloatingPointError, or a computed R of 0 or inf.
    """
    method, calls = _counted()
    inputs = {
        "source": _source(),
        "target": _target(),
        "p_prediction": P_PREDICTION,
        "sigma2_t": SIGMA2,
    } | FRAME_CASES[case][0]
    with pytest.raises(DataContractError, match=FRAME_CASES[case][1]):
        score_state(
            inputs["source"],
            inputs["target"],
            method,
            inputs["p_prediction"],
            inputs["sigma2_t"],
            k_max=2,
            floor=1,
            seed=7,
        )
    assert calls == []


def _one_donor_batch(n_sources: int, sigma2: float, transductive: bool) -> StateScore:
    """One window, two target batches of one cell each, k = 1: each row's donors are one batch."""
    return score_state(
        _cells([(f"s{i}", "A", "e1", 1.0, 0.0, 0.0) for i in range(n_sources)]),
        _cells([("a", "A", "b1", 1.0, 1.0, 1.0), ("b", "A", "b2", 1.0, 3.0, 1.0)]),
        _by_coordinate,
        {"A": np.ones(2)},
        np.array([sigma2, 0.0]),
        k_max=1,
        floor=1,
        seed=7,
        transductive=transductive,
    )


@pytest.mark.parametrize("transductive", [False, True])
@pytest.mark.parametrize("n_sources", [1, 9, 11])
def test_the_largest_accepted_divisor_scores_exactly(n_sources, transductive) -> None:
    """r2.5 FX40/FX42: the divisor M/2 is accepted and scored exactly; the next float is not.

    One donor batch makes m_eff exactly 1 and r_descriptive exactly r_method / 2, each
    row's error being 8. At r2.4, nine or eleven equal source weights summed to a share
    of 1.0000000000000002, m_eff was 0.9999999999999996, the descriptive divisor
    overflowed and r_descriptive was published as 0.0.
    """
    half = np.finfo(float).max / 2
    state = _one_donor_batch(n_sources, half, transductive)
    assert (state.status, state.denominator) == ("computed", half)
    assert [row.m_eff for row in state.rows] == [1.0, 1.0]
    assert state.r_method == pytest.approx(8.0 / half, rel=1e-12, abs=0)
    assert state.r_descriptive == pytest.approx(state.r_method / 2, rel=0, abs=0)
    # the frame refuses it before any fit; FX41's later check names the descriptive divisor
    with pytest.raises(DataContractError, match="frame's divisor"):
        _one_donor_batch(n_sources, np.nextafter(half, np.inf), transductive)


def _one_gene_tie(prediction: float, sigma2: float, transductive: bool):
    """One window, two target batches at 0, one gene scored; the method predicts a constant."""
    method, calls = _counted()
    state = score_state(
        _cells([("s", "A", "e1", 1.0, prediction, 0.0)]),
        _cells([("a", "A", "b1", 1.0, 0.0, 0.0), ("b", "A", "b2", 1.0, 0.0, 0.0)]),
        method,
        {"A": np.zeros(1)},
        np.array([sigma2]),
        k_max=1,
        floor=1,
        seed=7,
        transductive=transductive,
        score_mask=np.array([True, False]),
    )
    return state, calls


@pytest.mark.parametrize("transductive", [False, True])
def test_the_smallest_accepted_divisor_scores_exactly(transductive) -> None:
    """r2.6 FX47, D66 = A: the divisor 2**-970 is accepted and scored exactly; below, refused.

    3 * 2**-486 squared is 2.25 * 2**-970, so R is exactly 2.25 and B1 (predicting 0) scores 0.
    At r2.5 a divisor of 2**-1071 was accepted: each row error was 2**-1074, half of it
    rounded to 0, and a method whose exact excess over B1 is 1/8 was published as a tie.
    """
    state, calls = _one_gene_tie(3 * 2.0**-486, 2.0**-970, transductive)
    assert (state.status, state.denominator, len(calls)) == (
        "computed",
        2.0**-970,
        2 - transductive,
    )
    assert (state.r_method, state.r_p, state.contrast) == (2.25, 0.0, 2.25)
    for sigma2, prediction in (
        (np.nextafter(2.0**-970, 0.0), 3 * 2.0**-486),
        (2.0**-1071, 2.0**-537),
    ):
        # r2.7 FX55: the refusal names the floor
        with pytest.raises(DataContractError, match=r"frame's divisor .* at least 2\*\*-970"):
            _one_gene_tie(prediction, sigma2, transductive)


@pytest.mark.parametrize(
    ("sizes", "sigma2"), [((2, 3), 4.49423283715579e307), ((3, 5, 7, 2), 2.247116418577895e307)]
)
@pytest.mark.parametrize("transductive", [False, True])
def test_a_boundary_divisor_summed_over_unequal_windows_is_accepted(
    transductive, sizes, sigma2
) -> None:
    """r2.6 FX48: windows of 2 and 3 rows add up to exactly M/2 in row order.

    Summed in reverse the same terms give the next float, whose double overflows; so both
    divisor sums must add the rows in the same order as each other (the FX40 proof). r2.7
    FX55: on windows of 3, 5, 7 and 2 rows (Gemini's witness), rows sorted by replicate and
    then window give a descriptive divisor of inf while the frame's is exactly M/2.
    """
    state = score_state(
        _cells([(f"s{w}", w, "e1", 1.0, 0.0, 0.0) for w in "ABCD"[: len(sizes)]]),
        _cells(
            [
                (f"{w}{i}", w, f"b{i}", 1.0, float(i), 0.0)
                for w, n in zip("ABCD"[: len(sizes)], sizes, strict=True)
                for i in range(n)
            ]
        ),
        _by_coordinate,
        {w: np.zeros(2) for w in "ABCD"[: len(sizes)]},
        np.array([sigma2, 0.0]),
        k_max=1,
        floor=1,
        seed=7,
        transductive=transductive,
    )
    assert (state.status, state.denominator) == ("computed", np.finfo(float).max / 2)


def test_m_eff_is_at_least_one_for_any_k_and_any_number_of_donor_batches() -> None:
    """r2.6 FX49: rounded shares give 1 / sum(share**2) = 0.9999999999999996; the clamp gives 1.

    (a) three equal sources, k = 3, one donor batch; (b) nine equal sources and one of
    weight 1e-20 whose donor is in a second batch, so every row has two donor batches.
    """
    one_batch = score_state(
        _cells([(f"s{i}", "A", "e1", 1.0, 0.0, 0.0) for i in range(3)]),
        _cells(
            [
                (f"{r}{i}", "A", r, 1.0, v, 1.0)
                for r, v in (("b1", 1.0), ("b2", 3.0))
                for i in range(3)
            ]
        ),
        _by_coordinate,
        {"A": np.ones(2)},
        np.ones(2),
        k_max=3,
        floor=1,
        seed=7,
    )
    assert [(row.k, row.m_eff) for row in one_batch.rows] == [(3, 1.0), (3, 1.0)]
    two_batches = score_state(
        _cells(
            [(f"s{i}", "A", "e1", 1.0, 0.0, 0.0) for i in range(9)]
            + [("tiny", "A", "e1", 1e-20, 0.0, 10.0)]
        ),
        _cells(
            [
                ("c1", "A", "b1", 1.0, 1.0, 0.1),
                ("c2", "A", "b2", 1.0, 2.0, 0.0),
                ("c3", "A", "b3", 1.0, 3.0, 10.0),
            ]
        ),
        _by_coordinate,
        {"A": np.ones(2)},
        np.ones(2),
        k_max=1,
        floor=1,
        seed=7,
    )
    assert [row.m_eff for row in two_batches.rows] == [1.0, 1.0, 1.0]


def test_an_overflowing_descriptive_divisor_is_a_contract_error(monkeypatch) -> None:
    """r2.6 FX50: FX41 cannot fire after FX40, so force m_eff = 0.25 (factor 5) at divisor M/4.

    The frame accepts M/4; 5 * M/4 overflows. The refusal is ours, not the method's.
    """
    score_row = bench._score_row
    monkeypatch.setattr(
        bench, "_score_row", lambda *a, **k: replace(score_row(*a, **k), m_eff=0.25)
    )
    with pytest.raises(DataContractError, match="descriptive divisor inf is not finite"):
        score_state(
            _source(),
            _target(),
            _by_coordinate,
            P_PREDICTION,
            np.array([np.finfo(float).max / 8, 0.0]),
            k_max=2,
            floor=1,
            seed=7,
        )


def _constant(value: float):
    def method(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
        return MethodOutput("expression", np.full_like(source.expression, value))

    return method


def _eleven_per_window() -> Cells:
    """Eleven equal-weight sources per window: a matrix product of BIG overflows silently."""
    rows = [(f"a{i}", "A", "e1", 1.0, 0.0, 0.0) for i in range(11)]
    rows += [(f"b{i}", "B", "e1", 1.0, 20.0, 10.0) for i in range(11)]
    return _cells(rows)


def _big_unscored_column(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
    output = source.expression.copy()
    output[:, 1] = BIG  # only the column outside the score mask, as for a V6-only gene
    return MethodOutput("expression", output)


@pytest.mark.parametrize("transductive", [False, True])
def test_a_non_finite_published_value_is_a_method_failure(transductive) -> None:
    """FX26: values the guard cannot see are checked: sum, matrix product, V6 columns.

    7e153 gives finite row errors whose weighted sum overflows; BIG over eleven sources
    gives an infinite prediction without any floating-point error; and an infinite
    prediction in an unscored column would reach V6 with a finite R. r2.4 FX36: the
    state keeps its transductive flag.
    """
    rows_finite = _score(_constant(7e153), transductive=transductive)
    product = score_state(
        _eleven_per_window(),
        _target(),
        _constant(BIG),
        P_PREDICTION,
        SIGMA2,
        k_max=2,
        floor=1,
        seed=7,
        transductive=transductive,
    )
    unscored = score_state(
        _eleven_per_window(),
        _target(),
        _big_unscored_column,
        {key: value[:1] for key, value in P_PREDICTION.items()},
        SIGMA2[:1],
        k_max=2,
        floor=1,
        seed=7,
        score_mask=np.array([True, False]),
        transductive=transductive,
    )
    for state in (rows_finite, product, unscored):
        assert (state.status, state.reason, state.rows, state.transductive) == (
            "not_computed",
            "method_failed:non_finite",
            (),
            transductive,
        )
    below = _score(_constant(1e153), transductive=transductive)  # finite and scored
    assert (below.status, below.transductive) == ("computed", transductive)


def _scaled_coordinates(scale: float):
    def method(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
        return MethodOutput("coordinates", source.features * scale, donors.features * scale)

    return method


@pytest.mark.parametrize("transductive", [False, True])
@pytest.mark.parametrize("scale", [1e-170, 1e-200])
def test_coordinates_whose_distances_underflow_are_a_method_failure(scale, transductive) -> None:
    """FX27, D63 = B: distances rounding to zero would pick the donors by id (75.03).

    1e-150 still gives the true 58.5 of the hand-computed coordinates case. r2.4 FX36:
    a transductive fit is refused too, and keeps its flag.
    """
    state = _score(_scaled_coordinates(scale), transductive=transductive)
    assert (state.status, state.reason, state.rows, state.transductive) == (
        "not_computed",
        "method_failed:FloatingPointError",
        (),
        transductive,
    )
    kept = _score(_scaled_coordinates(1e-150), transductive=transductive)
    assert kept.r_method == pytest.approx(58.5)


@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_parametric_score_refuses_an_infinite_or_overflowing_prediction(bad) -> None:
    """FX28: B1 and B1g are frame methods; their non-finite score is a contract error."""
    state = _score(_by_expression)
    with pytest.raises(DataContractError, match="prediction of A is not finite"):
        parametric_score(state, {"A": np.array([3.0, bad]), "B": np.array([20.0, 20.0])})
    with pytest.raises(DataContractError, match="prediction of A overflows"):
        parametric_score(state, {"A": np.array([1e200, 1e200]), "B": np.array([20.0, 20.0])})
    # 9e153: each row's error is finite (1.6e308), their weighted sum is not
    with pytest.raises(DataContractError, match="parametric score is not finite"):
        parametric_score(state, {"A": np.array([9e153, 9e153]), "B": np.array([9e153, 9e153])})


def test_parametric_score_refuses_a_ratio_that_overflows_on_a_small_divisor() -> None:
    """r2.4 FX37: each row error and their sum are finite; the ratio to a tiny divisor is not."""
    state = score_state(
        _source(),
        _target(),
        _by_expression,
        P_PREDICTION,
        np.array([1e-290, 1e-290]),  # r2.6: above the FX47 floor (was 1e-300)
        k_max=2,
        floor=1,
        seed=7,
    )
    assert state.status == "computed" and state.denominator == pytest.approx(4e-290, abs=0)
    with pytest.raises(DataContractError, match="parametric score is not finite"):
        parametric_score(state, {"A": np.array([1e10, 1e10]), "B": np.array([1e10, 1e10])})


def _unscored_column(value: float):
    def method(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
        output = source.expression.copy()
        output[:, 1] = value  # a V6-only column: finite, outside the score mask
        return MethodOutput("expression", output)

    return method


@pytest.mark.parametrize("transductive", [False, True])
def test_a_window_mean_that_overflows_is_a_method_failure(transductive) -> None:
    """r2.4 FX34, D64 = A: each window has two rows; 2 x 9.1e307 overflows, 2 x 8.9e307 not.

    At r2.3 the state was computed and its window mean infinite, so V6 saw every window
    tie and named the earliest as the peak.
    """

    def state(value: float) -> StateScore:
        return score_state(
            _source(),
            _target(),
            _unscored_column(value),
            {key: p[:1] for key, p in P_PREDICTION.items()},
            SIGMA2[:1],
            k_max=2,
            floor=1,
            seed=7,
            transductive=transductive,
            score_mask=np.array([True, False]),
        )

    over = state(9.1e307)
    assert (over.status, over.reason, over.rows, over.transductive) == (
        "not_computed",
        "method_failed:FloatingPointError",
        (),
        transductive,
    )
    kept = state(8.9e307)
    assert kept.status == "computed"
    means = window_predictions(kept)
    assert [means[w][1] for w in ("A", "B")] == pytest.approx([8.9e307, 8.9e307])


@pytest.mark.parametrize("transductive", [False, True])
@pytest.mark.parametrize("uses_labels", [False, True])
def test_a_window_mean_that_overflows_only_in_a_later_window_fails(
    uses_labels, transductive
) -> None:
    """r2.5 FX44: window A is finite; only window B's mean (2 x 9.1e307) overflows.

    Checks every window, not the first or the first two rows, and label-using fits too.
    """

    def method(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
        output = source.expression.copy()
        output[:, 1] = np.where(source.window == "B", 9.1e307, 1.0)  # outside the mask
        return MethodOutput("expression", output)

    method.uses_labels = uses_labels
    state = score_state(
        _source(),
        _target(),
        method,
        {key: p[:1] for key, p in P_PREDICTION.items()},
        SIGMA2[:1],
        k_max=2,
        floor=1,
        seed=7,
        transductive=transductive,
        score_mask=np.array([True, False]),
        window_cells=WINDOW_CELLS,
    )
    assert (state.status, state.reason, state.rows, state.transductive) == (
        "not_computed",
        "method_failed:FloatingPointError",
        (),
        transductive,
    )


def test_a_window_mean_error_that_is_not_floating_point_is_not_hidden(monkeypatch) -> None:
    """r2.5 FX44: only an overflow of a window mean is the method's failure; a bug raises."""

    def broken(rows):
        raise RuntimeError("a bug in the window means")

    monkeypatch.setattr(bench, "_window_means", broken)
    with pytest.raises(RuntimeError, match="window means"):
        _score(_by_expression)


def test_window_predictions_sum_in_the_order_score_state_checked() -> None:
    """r2.5 FX45: rows give -0.6M, 0.6M, 0.6M; in row order the sum is finite, reversed not.

    So the published V6 means must be the very sums that D64's overflow check computed.
    """
    big = 0.6 * np.finfo(float).max
    value = {"b1": -big, "b2": big, "b3": big}

    def by_left_out(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
        (missing,) = {"b1", "b2", "b3"} - set(donors.replicate.tolist())
        output = source.expression.copy()
        output[:, 1] = value[missing]  # outside the mask
        return MethodOutput("expression", output)

    state = score_state(
        _cells([("s1", "A", "e1", 1.0, 0.0, 0.0)]),
        _cells([(f"t{r}", "A", r, 1.0, 1.0, 0.0) for r in ("b1", "b2", "b3")]),
        by_left_out,
        {"A": np.zeros(1)},
        np.ones(1),
        k_max=1,
        floor=1,
        seed=7,
        score_mask=np.array([True, False]),
    )
    assert state.status == "computed"
    assert [row.replicate for row in state.rows] == ["b1", "b2", "b3"]
    assert window_predictions(state)["A"][1] == pytest.approx(big / 3, rel=1e-12, abs=0)


def test_a_scoring_error_that_is_not_floating_point_is_not_hidden(monkeypatch) -> None:
    """FX29: only a FloatingPointError is the method's failure; a bug in scoring raises."""

    def broken(*args, **kwargs):
        raise ZeroDivisionError("a bug in scoring")

    monkeypatch.setattr(bench, "transfer", broken)
    with pytest.raises(ZeroDivisionError):
        _score(_by_coordinate)


def test_a_label_using_fit_that_overflows_after_others_fails_the_state() -> None:
    """FX30: the third of four per-row fits overflows; the state keeps no rows.

    Coordinates of 1e200 would otherwise tie every distance and choose donors by id.
    """
    calls: list[int] = []

    def method(source: Cells, donors: Cells, *, seed: int) -> MethodOutput:
        calls.append(seed)
        scale = 1e200 if len(calls) == 3 else 1.0
        return MethodOutput("coordinates", source.features * scale, donors.features * scale)

    method.uses_labels = True
    state = _score(method, window_cells=WINDOW_CELLS)
    assert (state.status, state.reason, state.rows, len(calls)) == (
        "not_computed",
        "method_failed:FloatingPointError",
        (),
        3,
    )


@pytest.mark.parametrize("transductive", [False, True])
def test_the_divisor_floor_applies_to_the_pooled_divisor(transductive) -> None:
    """r2.7 FX54: two windows whose variance sums are 2**-971 pool to exactly 2**-970.

    Each of four rows has error (3 * 2**-486)**2 = 9 * 2**-972 and weight 1/2, so R is 4.5;
    B1 predicts 2**-487, a positive numerator 2**-973 below the floor, so R_P is 1/8.
    """
    state = score_state(
        _cells([(f"s{w}", w, "e1", 1.0, 3 * 2.0**-486, 0.0) for w in "AB"]),
        _cells([(f"{w}{i}", w, f"b{i}", 1.0, 0.0, 0.0) for w in "AB" for i in range(2)]),
        _by_expression,
        {w: np.full(1, 2.0**-487) for w in "AB"},
        np.array([2.0**-971]),
        k_max=1,
        floor=1,
        seed=7,
        transductive=transductive,
        score_mask=np.array([True, False]),
    )
    assert (state.status, state.denominator) == ("computed", 2.0**-970)
    assert (state.r_method, state.r_p, state.contrast) == (4.5, 0.125, 4.375)


def _weighted_third_cell(side: str, weight: float, transductive: bool):
    """Cells weighted (1, weight) with values (0, 2**1023) on one side, the other side at 0."""
    method, calls = _counted()
    pair = [(1.0, 0.0), (weight, 2.0**1023)]
    source = [("s", "A", "e1", 1.0, 0.0, 0.0)]
    target = [(f"{r}0", "A", r, 1.0, 0.0, 0.0) for r in ("b1", "b2")]
    if side == "source":
        source = [(f"s{i}", "A", "e1", w, v, 0.0) for i, (w, v) in enumerate(pair)]
    else:
        target = [
            (f"{r}{i}", "A", r, w, v, 0.0) for r in ("b1", "b2") for i, (w, v) in enumerate(pair)
        ]
    state = score_state(
        _cells(source),
        _cells(target),
        method,
        {"A": np.zeros(1)},
        np.array([4.0]),
        k_max=1,
        floor=1,
        seed=7,
        transductive=transductive,
        score_mask=np.array([True, False]),
    )
    return state, calls


@pytest.mark.parametrize("transductive", [False, True])
@pytest.mark.parametrize("side", ["source", "target"])
def test_a_positive_weight_needs_a_share_of_at_least_2_to_the_minus_1022(
    side, transductive
) -> None:
    """r2.7 FX53, D67 = A: a positive weight whose share is subnormal is the frame's error.

    Weights (1, 2**-1022) sum to 1 in floating point, so the share is exactly 2**-1022, its
    product with 2**1023 is 2 and every row's error is 4 over a divisor of 4: R = 1. On the
    source side B1 (predicting 0 against targets at 0) scores 0; on the target side the target
    profile is 2, so both score 1. This fixture pins the threshold only: with weights (1, w)
    the share is w itself, so no share rounds to 0 here (r2.8 FX59, GPT-Sol r2.7 S1). The
    r2.6 erasure, a share rounded to 0 that lost a term and published an exact contrast of 1
    as 0 (GPT-Sol r2.6 S1), is FX57's (2**-1074, 1, 1) case.
    """
    state, calls = _weighted_third_cell(side, 2.0**-1022, transductive)
    expected_p = 0.0 if side == "source" else 1.0
    assert (state.status, state.r_method, state.r_p) == ("computed", 1.0, expected_p)
    for weight in (np.nextafter(2.0**-1022, 0.0), 2.0**-1074, 2 * 2.0**-1074, 3 * 2.0**-1074):
        with pytest.raises(
            DataContractError, match=f"positive {side} weight .* below 2\\*\\*-1022"
        ):
            _weighted_third_cell(side, weight, transductive)


_NORMAL, _TINY = 2.0**-1022, 2.0**-1074


def _share_floor_case(side: str, weights, place: tuple[str, str], transductive: bool):
    """Two windows of three source cells and two replicates of three target cells each.

    Every weight is 1 except the three cells at ``place`` (window, replicate) on ``side``,
    which take ``weights``; on the source side only the window counts. All values are 0.
    """
    method, calls = _counted()
    window, replicate = place
    source = [
        (f"s{w}{i}", w, "e1", weights[i] if side == "source" and w == window else 1.0, 0.0, 0.0)
        for w in ("A", "B")
        for i in range(3)
    ]
    target = [
        (
            f"t{w}{r}{i}",
            w,
            r,
            weights[i] if side == "target" and (w, r) == (window, replicate) else 1.0,
            0.0,
            0.0,
        )
        for w in ("A", "B")
        for r in ("b1", "b2")
        for i in range(3)
    ]

    def run() -> StateScore:
        return score_state(
            _cells(source),
            _cells(target),
            method,
            {"A": np.zeros(1), "B": np.zeros(1)},
            np.array([1.0]),
            k_max=1,
            floor=1,
            seed=7,
            transductive=transductive,
            score_mask=np.array([True, False]),
        )

    return run, calls


@pytest.mark.parametrize("transductive", [False, True])
@pytest.mark.parametrize("place", [("A", "b1"), ("B", "b2")])
@pytest.mark.parametrize("side", ["source", "target"])
@pytest.mark.parametrize(
    ("weights", "refused"),
    [
        ((_NORMAL, 2.0, 0.0), True),
        ((_TINY, 1.0, 1.0), True),
        ((_TINY, _TINY, 0.0), False),
        ((_NORMAL, 1.0, 0.0), False),
    ],
)
def test_the_share_floor_checks_the_share_of_every_positive_weight(
    weights, refused, side, place, transductive
) -> None:
    """r2.8 FX57 (GPT-Sol r2.7 S1, Gemini G-r27-1): the floor is on shares, not raw weights.

    (2**-1022, 2, 0): the raw weight is normal but its share is half that: refused.
    (2**-1074, 1, 1): the share rounds to 0, so a check of positive shares would skip it.
    (2**-1074, 2**-1074, 0): the raw weights are subnormal but each share is 1/2: accepted.
    (2**-1022, 1, 0): the share is exactly 2**-1022, beside a zero-weight cell: accepted.
    The small weight comes first, sits in either window and either replicate, and the
    refusal names its window and is raised before any fit.
    """
    run, calls = _share_floor_case(side, weights, place, transductive)
    if refused:
        with pytest.raises(
            DataContractError,
            match=f"^a positive {side} weight in window {place[0]} has a share below 2\\*\\*-1022$",
        ):
            run()
        assert calls == []
    else:
        state = run()
        assert (state.status, state.r_method, state.r_p) == ("computed", 0.0, 0.0)
        assert calls != []


@pytest.mark.parametrize("place", [("A", "b2"), ("B", "b1")])
@pytest.mark.parametrize("side", ["source", "target"])
@pytest.mark.parametrize(
    "weights", [(1.0, _TINY, 1.0), (1.0, 1.0, _TINY), (1.0, _NORMAL, 1.0), (1.0, 1.0, _NORMAL)]
)
def test_the_share_floor_checks_every_cell_of_every_row(weights, side, place) -> None:
    """r2.9 FX62 (GPT-Sol r2.8 S1, Gemini G-r28-3): no cell or row is skipped.

    The share of 2**-1074 among (1, 1) rounds to 0, so each case is refused. The small weight
    sits in the middle or last cell, in the rows FX57 leaves out: (A, b2) and (B, b1).
    r2.10 FX67 (Gemini r2.9 GM58/GM59, claude-sub r2.9 X1/X2): a raw weight of 2**-1022 is
    normal, but its share among (1, 1) is 2**-1023, so a check of raw weights or of weights
    over the largest one would accept it.
    """
    run, calls = _share_floor_case(side, weights, place, False)
    with pytest.raises(
        DataContractError,
        match=f"^a positive {side} weight in window {place[0]} has a share below 2\\*\\*-1022$",
    ):
        run()
    assert calls == []


@pytest.mark.parametrize("transductive", [False, True])
@pytest.mark.parametrize(
    ("n", "variance", "divisor"),
    [
        (6, "0x1.0000000000000p+1023", "0x1.fffffffffffffp+1022"),
        (3, "0x1.fffffffffffffp+1022", "0x1.ffffffffffffep+1022"),
    ],
)
def test_the_descriptive_divisor_scales_each_rounded_frame_term(
    n, variance, divisor, transductive
) -> None:
    """r2.8 FX58, r2.9 FX63: w * sum(sigma2) is rounded before the factor 1 + 1/m_eff.

    n one-cell replicates in one window give w = fl(1/n) < 1/n, so the frame divisor, the sum
    of n rounded terms fl(w * s), passes the FX35 guard just below 2**1023. With m_eff = 1
    the descriptive divisor doubles each of those terms, so R_descriptive = R_method / 2
    exactly. Scaling s by 2 before w (GM36, GPT-Sol r2.7 S2) overflows at n = 6; dividing s by
    n instead of multiplying by w (GM54, Gemini r2.8 G-r28-1) rounds the n = 3 term up by one
    ulp and overflows. Both are refused through FX41. Both fit modes (G-r28-2).
    """
    source = _cells([("s", "A", "e1", 1.0, 0.0, 0.0)])
    target = _cells([(f"t{i}", "A", f"b{i}", 1.0, float(i), 0.0) for i in range(n)])
    state = score_state(
        source,
        target,
        _by_coordinate,
        {"A": np.zeros(2)},
        np.array([float.fromhex(variance), 0.0]),
        k_max=1,
        floor=1,
        seed=1,
        transductive=transductive,
    )
    assert state.status == "computed"
    assert {row.m_eff for row in state.rows} == {1.0}
    assert state.denominator == float.fromhex(divisor)
    assert state.r_descriptive == state.r_method / 2 > 0


def test_the_descriptive_divisor_uses_the_frames_sum_of_variances() -> None:
    """r2.10 FX68 (claude-sub r2.9 F2): both divisors use one rounded sum(sigma2).

    sigma2 = (a, h, h) with a = 0x1.fffffffffffffp+1022 and h = 0x1.4p+968, less than half an
    ulp of a. Summed in order, each h is lost and the sum is a; summed in reverse, or exactly
    (math.fsum), the two h make 2**1023. With two one-cell replicates the frame divisor is a
    and R_descriptive = R_method / 2; another sum would overflow the descriptive divisor.
    """
    variances = np.array(
        [float.fromhex("0x1.fffffffffffffp+1022"), *[float.fromhex("0x1.4p+968")] * 2]
    )

    def three_genes(cells: Cells) -> Cells:
        return replace(cells, expression=np.repeat(cells.expression[:, :1], 3, axis=1))

    for transductive in (False, True):
        state = score_state(
            three_genes(_cells([("s", "A", "e1", 1.0, 0.0, 0.0)])),
            three_genes(_cells([(f"t{i}", "A", f"b{i}", 1.0, float(i), 0.0) for i in range(2)])),
            _by_coordinate,
            {"A": np.zeros(3)},
            variances,
            k_max=1,
            floor=1,
            seed=1,
            transductive=transductive,
        )
        assert state.status == "computed"
        assert state.denominator == variances[0]
        assert state.r_descriptive == state.r_method / 2 > 0


@pytest.mark.parametrize("uses_labels", [False, True])
@pytest.mark.parametrize("transductive", [False, True])
@pytest.mark.parametrize("side", ["source", "donors"])
@pytest.mark.parametrize("name", [field.name for field in fields(Cells)])
def test_a_method_cannot_write_its_inputs(name, side, transductive, uses_labels) -> None:
    """r2.10 FX66 (GPT-Sol r2.9 ISO-1): every input array is a read-only view.

    A write, even of the same value, fails the method, so no write reaches the caller's
    arrays, the next fit or the next benchmark. r2.11 FX73: also for a label-using method,
    whose inputs are blanked copies sharing the other arrays (claude-sub r2.10 Y1, Gemini
    GM66); the write is reached, not refused earlier (GPT-Sol r2.10); and the caller's own
    arrays stay writable: only the views are locked (GPT-Sol TEST-1, Gemini GM67).
    """
    source, target = _source(), _target()
    before = [getattr(cells, f.name).copy() for cells in (source, target) for f in fields(Cells)]
    reached: list[str] = []

    def writer(src: Cells, donors: Cells, *, seed: int) -> MethodOutput:
        array = getattr(src if side == "source" else donors, name)
        reached.append(name)
        array[:1] = array[:1]
        return MethodOutput("expression", src.expression)

    writer.uses_labels = uses_labels
    state = score_state(
        source,
        target,
        writer,
        P_PREDICTION,
        SIGMA2,
        k_max=2,
        floor=1,
        seed=7,
        transductive=transductive,
        window_cells=WINDOW_CELLS,
    )
    assert reached
    assert (state.status, state.reason) == ("not_computed", "method_failed:ValueError")
    after = [getattr(cells, f.name) for cells in (source, target) for f in fields(Cells)]
    assert all(np.array_equal(b, a) for b, a in zip(before, after, strict=True))
    assert all(array.flags.writeable for array in after)


@pytest.mark.parametrize(
    ("transductive", "uses_labels", "fits"),
    [(False, False, 2), (True, False, 1), (False, True, 4), (True, True, 4)],
)
def test_every_fit_gets_read_only_inputs(transductive, uses_labels, fits) -> None:
    """r2.12 FX80 (claude-sub r2.11 Z3, GPT-Sol TEST-2, Gemini GM74): not only the first fit.

    FX73's writer fails on its first call, so later fits were never checked. This method
    tries to write every field of both inputs on every call, records whether each write was
    refused, and returns a valid output, so every fit runs. The fixture has 4 rows over
    replicates b1, b2 and windows A, B: one fit per replicate inductively (2), one
    transductively (1), and one per replicate and window for a label-using method (4).
    """
    source, target = _source(), _target()
    before = [getattr(cells, f.name).copy() for cells in (source, target) for f in fields(Cells)]
    refused: list[bool] = []

    def late_writer(src: Cells, donors: Cells, *, seed: int) -> MethodOutput:
        for cells in (src, donors):
            for field in fields(Cells):
                array = getattr(cells, field.name)
                try:
                    array[:1] = array[:1]
                except ValueError:
                    refused.append(True)
                else:
                    refused.append(False)
        return MethodOutput("expression", src.expression)

    def plain(src: Cells, donors: Cells, *, seed: int) -> MethodOutput:
        return MethodOutput("expression", src.expression)

    options = {
        "k_max": 2,
        "floor": 1,
        "seed": 7,
        "transductive": transductive,
        "window_cells": WINDOW_CELLS,
    }
    late_writer.uses_labels = plain.uses_labels = uses_labels
    state = score_state(source, target, late_writer, P_PREDICTION, SIGMA2, **options)
    assert state.status == "computed"
    assert len(refused) == fits * 2 * len(fields(Cells))
    assert all(refused)
    after = [getattr(cells, f.name) for cells in (source, target) for f in fields(Cells)]
    assert all(np.array_equal(b, a) for b, a in zip(before, after, strict=True))
    assert all(array.flags.writeable for array in after)
    alone = score_state(_source(), _target(), plain, P_PREDICTION, SIGMA2, **options)
    assert (state.r_method, state.r_p) == (alone.r_method, alone.r_p)
