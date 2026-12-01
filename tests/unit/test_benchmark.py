"""Test the 0d2a benchmark frame (design note r3, rules B1-B8) on hand-built cells."""

from __future__ import annotations

import numpy as np
import pytest

from lgi.benchmark import (
    BenchmarkRow,
    Cells,
    MethodOutput,
    Row,
    StateScore,
    contrast_jackknife,
    drop_replicate,
    eligible_rows,
    phase3_hold,
    score_state,
    transfer,
    window_predictions,
)
from lgi.errors import DataContractError

SIGMA2 = np.array([1.0, 3.0])
P_PREDICTION = {"A": np.array([3.0, 3.0]), "B": np.array([20.0, 20.0])}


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
    state = _score(method)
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
    for sigma2 in (np.array([1.0]), np.array([0.0, 0.0]), np.array([1.0, np.nan])):
        with pytest.raises(DataContractError):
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
    state = _score(method, transductive=True)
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
