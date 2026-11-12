"""Test virtual junction geometry, bootstrap estimators, and clock posteriors."""

from __future__ import annotations

import copy

import numpy as np
import pytest

import lgi.landmarks as landmarks
from lgi.errors import ESTIMATION_REASONS, EstimationError
from lgi.landmarks import (
    TAU_CENTERS,
    TAU_WIDTH,
    Cluster,
    Junction,
    SegmentGeometry,
    bootstrap_junction,
    cluster_direction,
    division_plane,
    estimate_junction,
    intersect_lines_2d,
    posterior_quantiles,
    posterior_summary,
    resample_units,
    s_interval,
    s_interval_resampled,
    segment_s,
    tau_posterior,
    tau_prior,
)
from lgi.progress import project_s

_REAL_ESTIMATE_JUNCTION = landmarks.estimate_junction
_REAL_RESAMPLE_UNITS = landmarks.resample_units


def _cluster(cells: np.ndarray, units: list[str] | None = None) -> Cluster:
    """Build a validated cluster for the landmark fixtures."""
    labels = units if units is not None else [f"e{i + 1}" for i in range(cells.shape[0])]
    return Cluster(np.asarray(cells, dtype=np.float64), np.asarray(labels))


def _f6_f7(
    spoiled: bool = False,
) -> tuple[Cluster, Cluster, Cluster, tuple[tuple[Cluster, Cluster], tuple[Cluster, Cluster]]]:
    """Build the fixed F6 and F7 geometry from the task specification."""
    B = np.array([1.0, -1.0, 0.5, 2.0])
    vm = np.array([2.0, 0.0, 0.0, 0.0])
    w = np.array([0.0, 2.0, 0.0, 0.0])
    v1 = vm + w
    v2 = vm - w
    mother = _cluster(np.array([B + t * vm for t in (-0.5, -0.4, -0.3)]))
    d1_cells = np.array([B + u * v1 for u in (0.2, 0.3, 0.4)])
    if spoiled:
        d1_cells[:, 1] += np.array([0.0, 0.3, -0.3])
    d1 = _cluster(d1_cells)
    d2 = _cluster(np.array([B + u * v2 for u in (0.25, 0.3, 0.35)]))
    w1 = np.array([0.0, 0.0, 2.0, 0.0])
    w2 = np.array([0.0, 0.0, 0.0, 2.0])
    g1a = _cluster(np.array([(B + v1) + 0.3 * (v1 + w1)]), ["e1"])
    g1b = _cluster(np.array([(B + v1) + 0.3 * (v1 - w1)]), ["e1"])
    g2a = _cluster(np.array([(B + v2) + 0.3 * (v2 + w2)]), ["e1"])
    g2b = _cluster(np.array([(B + v2) + 0.3 * (v2 - w2)]), ["e1"])
    return mother, d1, d2, ((g1a, g1b), (g2a, g2b))


def _g2_segment_fixture() -> tuple[
    Cluster,
    Cluster,
    Cluster,
    Cluster,
    Cluster,
    tuple[tuple[Cluster, Cluster], tuple[Cluster, Cluster]],
    tuple[tuple[Cluster, Cluster], tuple[Cluster, Cluster]],
    list[Cluster],
]:
    """Build the fixed G2 segment-bootstrap fixture from U2.12b."""
    mother, query, sister, _ = _f6_f7()
    B = np.array([1.0, -1.0, 0.5, 2.0])
    vm = np.array([2.0, 0.0, 0.0, 0.0])
    w = np.array([0.0, 2.0, 0.0, 0.0])
    v1 = vm + w
    v2 = vm - w
    w1 = np.array([0.0, 0.0, 2.0, 0.0])
    w2 = np.array([0.0, 0.0, 0.0, 2.0])
    units = ["e1", "e2", "e3"]

    def repeated(point: np.ndarray) -> Cluster:
        return _cluster(np.repeat(point[None, :], 3, axis=0), units)

    c0 = B + v1 + 0.3 * (v1 + w1)
    c1 = B + v1 + 0.3 * (v1 - w1)
    sister_c0 = B + v2 + 0.3 * (v2 + w2)
    sister_c1 = B + v2 + 0.3 * (v2 - w2)
    child0 = repeated(c0)
    child1 = repeated(c1)
    sister_child0 = repeated(sister_c0)
    sister_child1 = repeated(sister_c1)
    child0_child0 = repeated(c0 + 0.3 * (v1 + w1 + w2))
    child0_child1 = repeated(c0 + 0.3 * (v1 + w1 - w2))
    child1_child0 = repeated(c1 + 0.3 * (v1 - w1 + w2))
    child1_child1 = repeated(c1 + 0.3 * (v1 - w1 - w2))
    grandchildren_start = ((child0, child1), (sister_child0, sister_child1))
    grandchildren_end = ((child0_child0, child0_child1), (child1_child0, child1_child1))
    distinct = [
        mother,
        query,
        sister,
        child0,
        child1,
        sister_child0,
        sister_child1,
        child0_child0,
        child0_child1,
        child1_child0,
        child1_child1,
    ]
    return (
        mother,
        query,
        sister,
        child0,
        child1,
        grandchildren_start,
        grandchildren_end,
        distinct,
    )


def _run_segment_with_spies(
    monkeypatch: pytest.MonkeyPatch,
    mother: Cluster,
    query: Cluster,
    sister: Cluster,
    child0: Cluster,
    child1: Cluster,
    *,
    variant: str,
    n_boot: int,
    seed: int,
    grandchildren_start: tuple[tuple[Cluster, Cluster], tuple[Cluster, Cluster]] | None = None,
    grandchildren_end: tuple[tuple[Cluster, Cluster], tuple[Cluster, Cluster]] | None = None,
) -> tuple[landmarks.SegmentBootstrap, list[dict[str, object]]]:
    """Run a segment bootstrap while grouping estimator calls by resample replicate."""
    original_estimate = _REAL_ESTIMATE_JUNCTION
    original_resample = _REAL_RESAMPLE_UNITS
    groups: list[dict[str, object]] = []

    def wrapped_resample(
        unit_arrays: list[np.ndarray], *, rng: np.random.Generator, strata: object = None
    ) -> list[np.ndarray]:
        indices = original_resample(unit_arrays, rng=rng, strata=strata)
        groups.append(
            {
                "unit_arrays": [array.copy() for array in unit_arrays],
                "indices": [index.copy() for index in indices],
                "calls": [],
            }
        )
        return indices

    def wrapped_estimate(
        current_mother: Cluster,
        current_d1: Cluster,
        current_d2: Cluster,
        **kwargs: object,
    ) -> landmarks.Junction:
        record: dict[str, object] = {
            "mother": current_mother,
            "d1": current_d1,
            "d2": current_d2,
            "kwargs": kwargs,
        }
        calls = groups[-1]["calls"]
        assert isinstance(calls, list)
        calls.append(record)
        try:
            result = original_estimate(current_mother, current_d1, current_d2, **kwargs)
        except EstimationError as error:
            record["outcome"] = error.reason
            raise
        else:
            record["outcome"] = result
            return result

    monkeypatch.setattr(landmarks, "resample_units", wrapped_resample)
    monkeypatch.setattr(landmarks, "estimate_junction", wrapped_estimate)
    result = landmarks.bootstrap_segment_s(
        mother,
        query,
        sister,
        child0,
        child1,
        variant=variant,  # type: ignore[arg-type]
        grandchildren_start=grandchildren_start,
        grandchildren_end=grandchildren_end,
        n_boot=n_boot,
        rng=np.random.default_rng(seed),
    )
    return result, groups


def test_intersect_lines_and_parallel_error() -> None:
    """Check F2 line intersection and parallel-line failure (U2.1, F2)."""
    points = np.array([[0.0, 2.0], [1.0, 0.0], [0.0, 1.0]])
    dirs = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]) / np.array([[1.0], [1.0], [np.sqrt(2.0)]])

    np.testing.assert_allclose(intersect_lines_2d(points, dirs), [1.0, 2.0], atol=1e-12, rtol=0)
    with pytest.raises(EstimationError, match="parallel") as error:
        intersect_lines_2d(np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([[1.0, 0.0], [1.0, 0.0]]))
    assert error.value.reason == "parallel_lines"


def test_division_plane_and_cluster_direction_validation() -> None:
    """Check orthogonal division planes, PCA directions, and degeneracy errors (U2.2, U2.3)."""
    origin = np.zeros(4)
    c1 = np.array([1.0, 0.0, 0.0, 0.0])
    c2 = np.array([0.0, 1.0, 0.0, 0.0])
    _, Q = division_plane(origin, c1, c2)
    np.testing.assert_allclose(Q.T @ Q, np.eye(2), atol=1e-12, rtol=0)
    with pytest.raises(EstimationError, match="collinear") as error:
        division_plane(origin, c1, 2.0 * c1)
    assert error.value.reason == "collinear_centroids"

    cells = np.array([t * np.array([0.6, 0.8, 0.0, 0.0]) for t in (-1.0, 0.0, 1.0)])
    direction = cluster_direction(cells, origin, np.eye(4, 2))
    np.testing.assert_allclose(direction, [0.6, 0.8], atol=1e-12, rtol=0)
    with pytest.raises(EstimationError, match="cells") as error:
        cluster_direction(cells[:1], origin, np.eye(4, 2))
    assert error.value.reason == "too_few_cells"
    with pytest.raises(EstimationError, match="degenerate") as error:
        cluster_direction(np.zeros((3, 4)), origin, np.eye(4, 2))
    assert error.value.reason == "degenerate_direction"


def test_f6_within_junction() -> None:
    """Check the noise-free within-cluster junction fixture (U2.4, F6)."""
    mother, d1, d2, _ = _f6_f7()
    B = np.array([1.0, -1.0, 0.5, 2.0])

    junction = estimate_junction(mother, d1, d2, variant="within")

    assert junction.variant == "within"
    assert junction.tau == pytest.approx(4 / 7, abs=1e-12)
    np.testing.assert_allclose(junction.point, B, atol=1e-12, rtol=0)
    np.testing.assert_allclose(junction.on_line, B, atol=1e-12, rtol=0)
    for cluster in (mother, d1, d2):
        np.testing.assert_array_equal(cluster.units, np.array(["e1", "e2", "e3"]))


def test_f7_distinguishes_junction_variants() -> None:
    """Check the spoiled daughter fixture for both geometry variants (U2.5, F7)."""
    mother, d1, d2, grandchildren = _f6_f7(spoiled=True)
    B = np.array([1.0, -1.0, 0.5, 2.0])

    within = estimate_junction(mother, d1, d2, variant="within")
    next_generation = estimate_junction(
        mother, d1, d2, variant="next_generation", grandchildren=grandchildren
    )

    assert within.tau == pytest.approx(0.7775102123986707, abs=1e-9)
    assert next_generation.tau == pytest.approx(4 / 7, abs=1e-12)
    np.testing.assert_allclose(next_generation.point, B, atol=1e-12, rtol=0)
    np.testing.assert_allclose(next_generation.on_line, B, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        next_generation.mother_centroid,
        mother.cells.mean(axis=0),
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_allclose(
        next_generation.daughter_midpoint,
        (d1.cells.mean(axis=0) + d2.cells.mean(axis=0)) / 2,
        atol=1e-12,
        rtol=0,
    )


def test_junction_argument_errors_and_single_cell_g2_daughters() -> None:
    """Check variant argument contracts and one-cell next-generation daughters (U2.6)."""
    mother, d1, d2, grandchildren = _f6_f7()
    one_d1 = Cluster(d1.cells[:1], d1.units[:1])
    one_d2 = Cluster(d2.cells[:1], d2.units[:1])

    estimate_junction(
        mother, one_d1, one_d2, variant="next_generation", grandchildren=grandchildren
    )
    with pytest.raises(ValueError, match="unknown variant"):
        estimate_junction(mother, d1, d2, variant="bad")
    with pytest.raises(ValueError, match="grandchildren"):
        estimate_junction(mother, d1, d2, variant="next_generation")
    with pytest.raises(ValueError, match="grandchildren"):
        estimate_junction(mother, d1, d2, variant="within", grandchildren=grandchildren)


def test_resample_units_is_joint_and_seeded() -> None:
    """Check joint unit resampling and same-seed reproducibility (U2.7)."""
    arrays = [
        np.array(["a", "a", "b", "c"]),
        np.array(["a", "b", "b", "c"]),
        np.array(["a", "b", "c", "c"]),
    ]
    first = resample_units(arrays, rng=np.random.default_rng(0))
    second = resample_units(arrays, rng=np.random.default_rng(0))
    expected_draws = np.random.default_rng(0).choice(3, size=3, replace=True)
    unit_order = np.array(["a", "b", "c"])

    for got, same_seed, original in zip(first, second, arrays, strict=True):
        np.testing.assert_array_equal(got, same_seed)
        for index, unit in enumerate(unit_order):
            assert np.count_nonzero(original[got] == unit) == np.count_nonzero(
                expected_draws == index
            ) * np.count_nonzero(original == unit)


def test_resample_units_stratifies_in_sorted_order() -> None:
    """Check exact stage-stratified draws and the pooled contrast (L1, L1b)."""
    arrays = [np.array(["a0", "a0", "a1", "a2"]), np.array(["b1", "b0", "b1"])]
    strata = {"a0": "s0", "a1": "s0", "a2": "s0", "b0": "s1", "b1": "s1"}
    np.testing.assert_array_equal(
        resample_units(arrays, rng=np.random.default_rng(3), strata=strata)[0],
        np.array([3, 0, 1, 0, 1]),
    )
    np.testing.assert_array_equal(
        resample_units(arrays, rng=np.random.default_rng(3), strata=strata)[1],
        np.array([1, 1]),
    )
    pooled = resample_units(arrays, rng=np.random.default_rng(3), strata=None)
    np.testing.assert_array_equal(pooled[0], np.array([0, 1, 0, 1, 2, 0, 1]))
    np.testing.assert_array_equal(pooled[1], np.array([0, 2]))

    swapped = {"a0": "s1", "a1": "s1", "a2": "s1", "b0": "s0", "b1": "s0"}
    swapped_result = resample_units(arrays, rng=np.random.default_rng(3), strata=swapped)
    np.testing.assert_array_equal(swapped_result[0], np.array([0, 1, 0, 1, 0, 1]))
    np.testing.assert_array_equal(swapped_result[1], np.array([0, 2, 1]))


def test_resample_units_strata_validation() -> None:
    """Check missing and non-string strata, while ignoring extra keys (L2)."""
    arrays = [np.array(["a", "b"])]
    with pytest.raises(ValueError, match="missing"):
        resample_units(arrays, rng=np.random.default_rng(0), strata={"a": "s0"})
    with pytest.raises(ValueError, match="stratum"):
        resample_units(arrays, rng=np.random.default_rng(0), strata={"a": "s0", "b": 1})
    result = resample_units(
        arrays,
        rng=np.random.default_rng(0),
        strata={"a": "s0", "b": "s0", "extra": "ignored"},
    )
    assert result[0].dtype == np.int64


def test_resample_units_empty_strata_consumes_no_draw() -> None:
    """Check that empty stratified input returns int64 and consumes no draw (L6)."""
    rng = np.random.default_rng(0)
    result = resample_units([np.array([], dtype=str)], rng=rng, strata={})

    assert len(result) == 1
    assert result[0].dtype == np.int64
    assert result[0].size == 0
    assert rng.random() == np.random.default_rng(0).random()


def test_bootstrap_forwards_strata_to_resampling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check both bootstrap APIs forward mapping and None unchanged (L3)."""
    mother, d1, d2, _ = _f6_f7()
    child0 = _cluster(d1.cells + 1.0, d1.units.copy())
    child1 = _cluster(d2.cells + 1.0, d2.units.copy())
    original = landmarks.resample_units
    seen: list[object] = []

    def spy(
        unit_arrays: list[np.ndarray], *, rng: np.random.Generator, strata: object = None
    ) -> list[np.ndarray]:
        seen.append(strata)
        return original(unit_arrays, rng=rng, strata=strata)

    monkeypatch.setattr(landmarks, "resample_units", spy)
    mapping = {f"e{i}": "stage" for i in range(1, 4)}
    bootstrap_junction(
        mother, d1, d2, variant="within", n_boot=2, rng=np.random.default_rng(0), strata=mapping
    )
    bootstrap_junction(
        mother, d1, d2, variant="within", n_boot=2, rng=np.random.default_rng(0), strata=None
    )
    landmarks.bootstrap_segment_s(
        mother,
        d1,
        d2,
        child0,
        child1,
        variant="within",
        n_boot=2,
        rng=np.random.default_rng(0),
        strata=mapping,
    )
    landmarks.bootstrap_segment_s(
        mother,
        d1,
        d2,
        child0,
        child1,
        variant="within",
        n_boot=2,
        rng=np.random.default_rng(0),
        strata=None,
    )
    assert seen[:2] == [mapping, mapping]
    assert seen[2:4] == [None, None]
    assert seen[4:6] == [mapping, mapping]
    assert seen[6:8] == [None, None]


def test_bootstrap_junction_checks_joint_replicates_and_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check joint resampling, per-replicate geometry, and failures (U2.8)."""
    mother, d1, d2, _ = _f6_f7()
    true_B = np.array([1.0, -1.0, 0.5, 2.0])
    original_estimate = landmarks.estimate_junction
    original_resample = landmarks.resample_units

    def run(
        seed: int,
    ) -> tuple[landmarks.BootstrapResult, list[dict[str, object]], list[dict[str, object]]]:
        resamples: list[dict[str, object]] = []
        estimates: list[dict[str, object]] = []

        def wrapped_resample(
            unit_arrays: list[np.ndarray], *, rng: np.random.Generator, strata: object = None
        ) -> list[np.ndarray]:
            indices = original_resample(unit_arrays, rng=rng, strata=strata)
            resamples.append(
                {
                    "units": [array.copy() for array in unit_arrays],
                    "indices": [index.copy() for index in indices],
                }
            )
            return indices

        def wrapped_estimate(
            current_mother: Cluster,
            current_d1: Cluster,
            current_d2: Cluster,
            **kwargs: object,
        ) -> landmarks.Junction:
            record: dict[str, object] = {
                "mother": current_mother,
                "d1": current_d1,
                "d2": current_d2,
            }
            estimates.append(record)
            try:
                result = original_estimate(current_mother, current_d1, current_d2, **kwargs)
            except EstimationError as error:
                record["outcome"] = error.reason
                raise
            else:
                record["outcome"] = result
                return result

        monkeypatch.setattr(landmarks, "resample_units", wrapped_resample)
        monkeypatch.setattr(landmarks, "estimate_junction", wrapped_estimate)
        result = bootstrap_junction(
            mother,
            d1,
            d2,
            variant="within",
            n_boot=200,
            rng=np.random.default_rng(seed),
        )
        return result, resamples, estimates

    first, first_resamples, first_estimates = run(1)
    second, _, _ = run(1)
    assert first.n_failed + first.taus.size == 200
    assert sum(first.failures.values()) == first.n_failed
    assert set(first.failures) <= set(ESTIMATION_REASONS)
    np.testing.assert_array_equal(first.taus, second.taus)
    assert np.all(np.isfinite(first.taus))
    assert np.ptp(first.taus) > 1e-3
    assert first.failures.get("degenerate_direction", 0) > 0
    assert len(first_resamples) == 200
    assert len(first_estimates) == 200

    returned_taus: list[float] = []
    failure_reasons: dict[str, int] = {}
    for resample, estimate in zip(first_resamples, first_estimates, strict=True):
        units = resample["units"]
        indices = resample["indices"]
        assert isinstance(units, list)
        assert isinstance(indices, list)
        assert len(units) == 3
        assert len(indices) == 3
        for original, recorded_units, index in zip((mother, d1, d2), units, indices, strict=True):
            np.testing.assert_array_equal(recorded_units, original.units)
            np.testing.assert_array_equal(
                estimate["mother"].cells
                if original is mother
                else estimate["d1"].cells
                if original is d1
                else estimate["d2"].cells,
                original.cells[index],
            )
            np.testing.assert_array_equal(
                estimate["mother"].units
                if original is mother
                else estimate["d1"].units
                if original is d1
                else estimate["d2"].units,
                original.units[index],
            )
        outcome = estimate["outcome"]
        if isinstance(outcome, str):
            failure_reasons[outcome] = failure_reasons.get(outcome, 0) + 1
            continue
        assert isinstance(outcome, landmarks.Junction)
        returned_taus.append(outcome.tau)
        np.testing.assert_allclose(outcome.point, true_B, atol=1e-9, rtol=0)
        cm = estimate["mother"].cells.mean(axis=0)
        midpoint = (estimate["d1"].cells.mean(axis=0) + estimate["d2"].cells.mean(axis=0)) / 2
        direction = midpoint - cm
        expected_tau = (true_B - cm) @ direction / (direction @ direction)
        assert outcome.tau == pytest.approx(expected_tau, abs=1e-9)
    np.testing.assert_array_equal(first.taus, returned_taus)
    assert failure_reasons == first.failures

    all_one_unit = _cluster(mother.cells, ["e1", "e1", "e1"])
    failed = bootstrap_junction(
        all_one_unit,
        d1,
        d2,
        variant="within",
        n_boot=200,
        rng=np.random.default_rng(1),
    )
    assert failed.failures["too_few_cells"] > 0


def test_bootstrap_junction_g2_resamples_grandchildren_jointly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check G2 joint resampling includes all seven cluster arrays (U2.8b)."""
    mother, d1, d2, grandchildren = _f6_f7(spoiled=True)
    original_resample = landmarks.resample_units
    original_estimate = landmarks.estimate_junction
    originals = [mother, d1, d2, *grandchildren[0], *grandchildren[1]]
    resamples: list[dict[str, object]] = []
    estimates: list[dict[str, object]] = []

    def wrapped_resample(
        unit_arrays: list[np.ndarray], *, rng: np.random.Generator, strata: object = None
    ) -> list[np.ndarray]:
        indices = original_resample(unit_arrays, rng=rng, strata=strata)
        resamples.append(
            {
                "units": [array.copy() for array in unit_arrays],
                "indices": [index.copy() for index in indices],
            }
        )
        return indices

    def wrapped_estimate(
        current_mother: Cluster,
        current_d1: Cluster,
        current_d2: Cluster,
        **kwargs: object,
    ) -> landmarks.Junction:
        record: dict[str, object] = {
            "mother": current_mother,
            "d1": current_d1,
            "d2": current_d2,
            "kwargs": kwargs,
        }
        estimates.append(record)
        try:
            result = original_estimate(current_mother, current_d1, current_d2, **kwargs)
        except EstimationError as error:
            record["outcome"] = error.reason
            raise
        else:
            record["outcome"] = result
            return result

    monkeypatch.setattr(landmarks, "resample_units", wrapped_resample)
    monkeypatch.setattr(landmarks, "estimate_junction", wrapped_estimate)
    result = bootstrap_junction(
        mother,
        d1,
        d2,
        variant="next_generation",
        grandchildren=grandchildren,
        n_boot=30,
        rng=np.random.default_rng(1),
    )

    assert len(resamples) == len(estimates) == 30
    assert result.n_failed + result.taus.size == 30
    assert sum(result.failures.values()) == result.n_failed
    for resample, estimate in zip(resamples, estimates, strict=True):
        units = resample["units"]
        indices = resample["indices"]
        assert isinstance(units, list)
        assert isinstance(indices, list)
        assert len(units) == len(indices) == 7
        for original, recorded_units, index in zip(originals, units, indices, strict=True):
            np.testing.assert_array_equal(recorded_units, original.units)
            assert isinstance(estimate, dict)
            current = (
                estimate["mother"]
                if original is mother
                else estimate["d1"]
                if original is d1
                else estimate["d2"]
                if original is d2
                else estimate["kwargs"]["grandchildren"][0][0]
                if original is grandchildren[0][0]
                else estimate["kwargs"]["grandchildren"][0][1]
                if original is grandchildren[0][1]
                else estimate["kwargs"]["grandchildren"][1][0]
                if original is grandchildren[1][0]
                else estimate["kwargs"]["grandchildren"][1][1]
            )
            assert isinstance(current, Cluster)
            np.testing.assert_array_equal(current.cells, original.cells[index])
            np.testing.assert_array_equal(current.units, original.units[index])


def test_tau_prior_variants_and_validation() -> None:
    """Check fixed prior summaries, speed ratio, and interval validation (U2.9, F4a, F4b, F4c)."""
    prior_a = tau_prior((0.6, 0.6), (0.3, 0.3))
    index_a = int(np.flatnonzero(prior_a > 0)[0])
    assert np.count_nonzero(prior_a) == 1
    assert TAU_CENTERS[index_a] == pytest.approx(0.5715)
    assert prior_a[index_a] == pytest.approx(1000.0, rel=1e-12, abs=0)

    prior_b = tau_prior((0.5, 0.7), (0.2, 0.4))
    mean_b = float(np.sum(TAU_CENTERS * prior_b * TAU_WIDTH))
    assert mean_b == pytest.approx(0.5724334, abs=5e-7)

    prior_c = tau_prior((0.6, 0.6), (0.3, 0.3), speed_ratio=2.0)
    index_c = int(np.flatnonzero(prior_c > 0)[0])
    assert np.count_nonzero(prior_c) == 1
    assert TAU_CENTERS[index_c] == pytest.approx(0.7275)
    assert prior_c[index_c] == pytest.approx(1000.0, rel=1e-12, abs=0)
    with pytest.raises(ValueError, match="phi"):
        tau_prior((0.7, 0.5), (0.3, 0.3))
    with pytest.raises(ValueError, match="denominator"):
        tau_prior((1.0, 1.0), (0.0, 0.0))


def test_posterior_summary_and_no_overlap() -> None:
    """Check F5 posterior summaries and the no-overlap estimation error (U2.10, F5)."""
    prior = np.exp(-0.5 * ((TAU_CENTERS - 0.5) / 0.1) ** 2)
    prior /= np.sum(prior) * TAU_WIDTH
    post = tau_posterior(prior, 0.7, 0.1)

    assert post.mean == pytest.approx(0.6, abs=1e-9)
    assert post.q025 == pytest.approx(0.4615, abs=1e-9)
    assert post.q975 == pytest.approx(0.7385, abs=1e-9)
    assert post.info_gain == pytest.approx(0.596573590, abs=1e-6)
    assert post.shift == pytest.approx(0.1, abs=1e-9)
    prior_summary = posterior_summary(prior, prior)
    assert prior_summary.info_gain == pytest.approx(0.0, abs=1e-12)
    assert prior_summary.shift == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(EstimationError, match="overlap") as error:
        tau_posterior(np.zeros_like(prior), 0.5, 0.1)
    assert error.value.reason == "no_overlap"


def test_s_interval_and_quantiles() -> None:
    """Check point-mass and non-degenerate s intervals (U2.11, U2.11b)."""
    mother, d1, d2, _ = _f6_f7()
    start = estimate_junction(mother, d1, d2, variant="within")
    prior_a = tau_prior((0.6, 0.6), (0.3, 0.3))
    post_a = posterior_summary(prior_a, prior_a)
    prior_c = tau_prior((0.6, 0.6), (0.3, 0.3), speed_ratio=2.0)
    post_c = posterior_summary(prior_c, prior_c)
    query = d1.cells.mean(axis=0)
    v1 = np.array([2.0, 2.0, 0.0, 0.0])
    end = Junction(
        tau=0.0,
        point=query,
        on_line=query,
        mother_centroid=query,
        daughter_midpoint=query + 2.0 * v1,
        variant="within",
    )
    lo, hi = s_interval(query, start, post_a, end, post_c)
    start_probability = 0.5715
    end_probability = 0.7275
    start_point = start.mother_centroid + start_probability * (
        start.daughter_midpoint - start.mother_centroid
    )
    end_point_value = end.mother_centroid + end_probability * (
        end.daughter_midpoint - end.mother_centroid
    )
    expected = project_s(query, start_point, end_point_value)
    assert lo == expected
    assert hi == expected

    prior = np.exp(-0.5 * ((TAU_CENTERS - 0.5) / 0.1) ** 2)
    prior /= np.sum(prior) * TAU_WIDTH
    post = tau_posterior(prior, 0.7, 0.1)
    lo, hi = s_interval(query, start, post, end, post)
    midpoint = project_s(
        query,
        start.mother_centroid
        + posterior_quantiles(post, np.array([0.5]))[0]
        * (start.daughter_midpoint - start.mother_centroid),
        end.mother_centroid
        + posterior_quantiles(post, np.array([0.5]))[0]
        * (end.daughter_midpoint - end.mother_centroid),
    )
    assert lo == pytest.approx(0.155756, abs=1e-6)
    assert hi == pytest.approx(0.246795, abs=1e-6)
    assert lo < midpoint < hi


def _pooled_interval_fixture() -> tuple[
    tuple[SegmentGeometry, SegmentGeometry, SegmentGeometry],
    landmarks.Posterior,
    landmarks.Posterior,
]:
    """Build the fixed geometries and posteriors for pooled s-interval tests."""
    prior = tau_prior((0.35, 0.65), (0.35, 0.65))
    start_post = tau_posterior(prior, 0.45, 0.08)
    end_post = tau_posterior(prior, 0.55, 0.10)

    def make_geometry(
        query: list[float],
        start_mother: list[float],
        start_daughter: list[float],
        end_mother: list[float],
        end_daughter: list[float],
    ) -> SegmentGeometry:
        """Build a geometry from its five vectors."""
        start = Junction(
            0.0,
            np.asarray(start_mother, dtype=np.float64),
            np.asarray(start_mother, dtype=np.float64),
            np.asarray(start_mother, dtype=np.float64),
            np.asarray(start_daughter, dtype=np.float64),
            "within",
        )
        end = Junction(
            0.0,
            np.asarray(end_mother, dtype=np.float64),
            np.asarray(end_mother, dtype=np.float64),
            np.asarray(end_mother, dtype=np.float64),
            np.asarray(end_daughter, dtype=np.float64),
            "within",
        )
        return SegmentGeometry(np.asarray(query, dtype=np.float64), start, end)

    geometries = (
        make_geometry([2.0, 0.2], [0.0, 0.0], [2.0, 0.0], [2.0, 0.0], [4.0, 0.0]),
        make_geometry([2.1, -0.1], [0.1, 0.1], [2.1, -0.1], [1.9, 0.1], [3.8, 0.2]),
        make_geometry([1.9, 0.3], [0.0, 0.0], [2.0, 0.0], [2.0, 0.0], [4.0, 0.0]),
    )
    return geometries, start_post, end_post


def test_s_interval_resampled_matches_single_geometry() -> None:
    """Check one pooled geometry equals s_interval and the golden values (L4)."""
    geometries, start_post, end_post = _pooled_interval_fixture()
    direct = s_interval(
        geometries[0].query, geometries[0].start, start_post, geometries[0].end, end_post
    )
    result = s_interval_resampled([geometries[0]], start_post, end_post)

    assert result[0] == direct[0]
    assert result[1] == direct[1]
    assert result[0] == pytest.approx(0.4327817993795243, rel=1e-12)
    assert result[1] == pytest.approx(0.5742619926199263, rel=1e-12)
    assert result[2] == 1


def test_s_interval_resampled_pools_geometries() -> None:
    """Check pooled geometry quantiles and the geometry count (L4b)."""
    geometries, start_post, end_post = _pooled_interval_fixture()
    lo, hi, n_used = s_interval_resampled(geometries, start_post, end_post)

    assert lo == pytest.approx(0.4017221997644428, rel=1e-12)
    assert hi == pytest.approx(0.6238158296763231, rel=1e-12)
    assert n_used == 3


def test_s_interval_resampled_skips_degenerate_geometries() -> None:
    """Check degenerate geometries are skipped and empty inputs fail (L4c)."""
    geometries, start_post, end_post = _pooled_interval_fixture()
    degenerate = SegmentGeometry(
        geometries[0].query.copy(),
        geometries[0].start,
        Junction(
            0.0,
            geometries[0].start.mother_centroid.copy(),
            geometries[0].start.mother_centroid.copy(),
            geometries[0].start.mother_centroid.copy(),
            geometries[0].start.daughter_midpoint.copy(),
            "within",
        ),
    )

    expected = s_interval_resampled([geometries[0]], start_post, end_post)
    assert s_interval_resampled([geometries[0], degenerate], start_post, end_post) == expected
    with pytest.raises(EstimationError, match="degenerate") as error:
        s_interval_resampled([degenerate], start_post, end_post)
    assert error.value.reason == "degenerate_direction"
    with pytest.raises(ValueError, match="non-empty"):
        s_interval_resampled([], start_post, end_post)


def test_s_interval_resampled_validates_all_geometry_dimensions() -> None:
    """Check geometry validation precedes the grid and permits independent dimensions (L4d)."""
    geometries, start_post, end_post = _pooled_interval_fixture()
    bad_query = SegmentGeometry(
        np.append(geometries[0].query, 0.0), geometries[0].start, geometries[0].end
    )
    bad_nan = SegmentGeometry(
        geometries[0].query.copy(),
        Junction(
            0.0,
            np.array([np.nan, 0.0]),
            np.array([np.nan, 0.0]),
            np.array([np.nan, 0.0]),
            np.array([2.0, 0.0]),
            "within",
        ),
        geometries[0].end,
    )
    with pytest.raises(ValueError):
        s_interval_resampled([geometries[0], bad_query], start_post, end_post)
    with pytest.raises(ValueError):
        s_interval_resampled([geometries[0], bad_nan], start_post, end_post)
    degenerate = SegmentGeometry(
        geometries[0].query.copy(),
        geometries[0].start,
        Junction(
            0.0,
            geometries[0].start.mother_centroid.copy(),
            geometries[0].start.mother_centroid.copy(),
            geometries[0].start.mother_centroid.copy(),
            geometries[0].start.daughter_midpoint.copy(),
            "within",
        ),
    )
    for bad in (bad_query, bad_nan):
        with pytest.raises(ValueError):
            s_interval_resampled([degenerate, bad], start_post, end_post)

    def embed(vector: np.ndarray) -> np.ndarray:
        """Embed a two-dimensional vector in three dimensions."""
        return np.append(vector, 0.0)

    geometry_3d = SegmentGeometry(
        embed(geometries[0].query),
        Junction(
            0.0,
            embed(geometries[0].start.point),
            embed(geometries[0].start.on_line),
            embed(geometries[0].start.mother_centroid),
            embed(geometries[0].start.daughter_midpoint),
            "within",
        ),
        Junction(
            0.0,
            embed(geometries[0].end.point),
            embed(geometries[0].end.on_line),
            embed(geometries[0].end.mother_centroid),
            embed(geometries[0].end.daughter_midpoint),
            "within",
        ),
    )
    result = s_interval_resampled([geometries[0], geometry_3d], start_post, end_post)
    assert result[0] == pytest.approx(0.4327817993795243, rel=1e-12)
    assert result[1] == pytest.approx(0.5742619926199263, rel=1e-12)
    assert result[2] == 2


def _random_geometries_for_a7(
    rng: np.random.Generator, n: int, dimension: int, noise: float = 0.05
) -> list[SegmentGeometry]:
    """Build the random geometries used by the A7 fixtures."""
    base = rng.normal(size=(5, dimension))
    geometries = []
    for _ in range(n):
        values = base + noise * rng.normal(size=(5, dimension))
        start = Junction(0.0, values[1], values[1], values[1], values[2], "within")
        end = Junction(0.0, values[3], values[3], values[3], values[4], "within")
        geometries.append(SegmentGeometry(values[0], start, end))
    return geometries


def _reference_s_interval_resampled(
    geometries: list[SegmentGeometry],
    start_post: landmarks.Posterior,
    end_post: landmarks.Posterior,
) -> tuple[float, float, int]:
    """Return the current unprojected geometry-loop reference for L7."""
    probabilities = (np.arange(99, dtype=np.float64) + 0.5) / 99
    start_tau = posterior_quantiles(start_post, probabilities)
    end_tau = posterior_quantiles(end_post, probabilities)
    values = []
    n_used = 0
    for geometry in geometries:
        start_points = geometry.start.mother_centroid + start_tau[:, None] * (
            geometry.start.daughter_midpoint - geometry.start.mother_centroid
        )
        end_points = geometry.end.mother_centroid + end_tau[:, None] * (
            geometry.end.daughter_midpoint - geometry.end.mother_centroid
        )
        directions = end_points[None, :, :] - start_points[:, None, :]
        denominators = np.sum(directions * directions, axis=2)
        if np.any(denominators == 0):
            continue
        points = geometry.query[None, None, :] - start_points[:, None, :]
        values.append((np.sum(points * directions, axis=2) / denominators).ravel())
        n_used += 1
    quantiles = np.quantile(np.concatenate(values), [0.025, 0.975])
    return float(quantiles[0]), float(quantiles[1]), n_used


def test_s_interval_resampled_projected_golden_values() -> None:
    """Check projected full-space values against the A7 fixtures (L7)."""
    prior = tau_prior((0.35, 0.65), (0.35, 0.65))
    start_post = tau_posterior(prior, 0.45, 0.08)
    end_post = tau_posterior(prior, 0.55, 0.10)
    cases = (
        (1, 3, 5, (-0.5752873357702772, -0.40160898072600026, 3)),
        (2, 20, 50, (0.41157640854318256, 0.49731228419561446, 20)),
        (3, 10, 300, None),
    )
    for seed, n, dimension, expected in cases:
        geometries = _random_geometries_for_a7(np.random.default_rng(seed), n, dimension)
        result = s_interval_resampled(geometries, start_post, end_post)
        reference = _reference_s_interval_resampled(geometries, start_post, end_post)
        assert result[0] == pytest.approx(reference[0], rel=1e-12)
        assert result[1] == pytest.approx(reference[1], rel=1e-12)
        assert result[2] == reference[2]
        if expected is not None:
            assert result[0] == pytest.approx(expected[0], rel=1e-12)
            assert result[1] == pytest.approx(expected[1], rel=1e-12)
            assert result[2] == expected[2]


def test_s_interval_resampled_keeps_low_dimensions_exact() -> None:
    """Check the unchanged dimension-two and dimension-four paths (L7b)."""
    prior = tau_prior((0.35, 0.65), (0.35, 0.65))
    start_post = tau_posterior(prior, 0.45, 0.08)
    end_post = tau_posterior(prior, 0.55, 0.10)
    for seed, dimension in ((5, 2), (6, 4)):
        geometries = _random_geometries_for_a7(np.random.default_rng(seed), 30, dimension)
        result = s_interval_resampled(geometries, start_post, end_post)
        reference = _reference_s_interval_resampled(geometries, start_post, end_post)
        assert result == reference


def test_s_interval_resampled_full_space_degeneracy_and_underflow_guard() -> None:
    """Check exact input-space degeneracy and projected zero-denominator handling (L7c)."""
    prior = tau_prior((0.35, 0.65), (0.35, 0.65))
    start_post = tau_posterior(prior, 0.45, 0.08)
    end_post = tau_posterior(prior, 0.55, 0.10)
    good = _random_geometries_for_a7(np.random.default_rng(7), 1, 10)[0]
    degenerate = SegmentGeometry(
        good.query,
        good.start,
        Junction(
            0.0,
            good.start.mother_centroid.copy(),
            good.start.mother_centroid.copy(),
            good.start.mother_centroid.copy(),
            good.start.daughter_midpoint.copy(),
            "within",
        ),
    )
    assert s_interval_resampled([good, degenerate], start_post, end_post) == s_interval_resampled(
        [good], start_post, end_post
    )
    with pytest.raises(EstimationError) as error:
        s_interval_resampled([degenerate], start_post, end_post)
    assert error.value.reason == "degenerate_direction"

    prior = tau_prior((0.0, 1.0), (0.0, 1.0), speed_ratio=1.0)
    prior_post = posterior_summary(prior, prior)
    midpoint = float(posterior_quantiles(prior_post, (np.arange(99) + 0.5) / 99)[49])
    padding = np.zeros(6)
    start_mother = np.r_[0.0, 0.0, 0.0, 0.0, padding]
    start_daughter = np.r_[1.0, 0.0, 0.0, 0.0, padding]
    end_mother = np.r_[midpoint, -midpoint, 0.0, 0.0, padding]
    end_daughter = np.r_[midpoint, 1.0 - midpoint, 0.0, 0.0, padding]
    gemini = SegmentGeometry(
        np.r_[0.25, 0.25, 0.0, 0.0, padding],
        Junction(
            0.0,
            start_mother,
            start_mother,
            start_mother,
            start_daughter,
            "within",
        ),
        Junction(
            0.0,
            end_mother,
            end_mother,
            end_mother,
            end_daughter,
            "within",
        ),
    )
    with pytest.raises(EstimationError) as error:
        s_interval_resampled([gemini] * 3, prior_post, prior_post)
    assert error.value.reason == "degenerate_direction"

    zero_prior = tau_prior((0.0, 1.0), (0.0, 1.0), speed_ratio=1.0)
    zero_post = posterior_summary(zero_prior, zero_prior)
    tiny = np.r_[np.zeros(9), 1e-170]
    start_mother = np.zeros(10)
    start_daughter = np.r_[1.0, 2.0, np.zeros(8)]
    underflow = SegmentGeometry(
        np.r_[0.5, 1.0, np.zeros(8)],
        Junction(0.0, start_mother, start_mother, start_mother, start_daughter, "within"),
        Junction(
            0.0,
            start_mother + tiny,
            start_mother + tiny,
            start_mother + tiny,
            start_daughter + tiny,
            "within",
        ),
    )
    other = _random_geometries_for_a7(np.random.default_rng(9), 1, 10)[0]
    result = s_interval_resampled([underflow, other], zero_post, zero_post)
    assert result[2] == 1
    assert result[0] == pytest.approx(0.2992072989670948, rel=1e-12)
    assert result[1] == pytest.approx(0.5994954128873756, rel=1e-12)


def _assert_segment_run(
    result: landmarks.SegmentBootstrap,
    groups: list[dict[str, object]],
    originals: list[Cluster],
    *,
    n_boot: int,
    expected_arrays: int,
    start_grandchildren: tuple[int, int, int, int] | None = None,
    end_grandchildren: tuple[int, int, int, int] | None = None,
) -> None:
    """Check one complete segment-bootstrap spy run against its returned result."""
    assert len(groups) == n_boot
    successful_s: list[float] = []
    successful_start: list[float] = []
    successful_end: list[float] = []
    successful_queries: list[np.ndarray] = []
    failure_reasons: dict[str, int] = {}
    for group in groups:
        unit_arrays = group["unit_arrays"]
        indices = group["indices"]
        calls = group["calls"]
        assert isinstance(unit_arrays, list)
        assert isinstance(indices, list)
        assert isinstance(calls, list)
        assert len(unit_arrays) == expected_arrays
        assert len(indices) == expected_arrays
        for original, recorded_units in zip(originals, unit_arrays, strict=True):
            np.testing.assert_array_equal(recorded_units, original.units)
        assert len(calls) in (1, 2)
        if len(calls) == 1:
            outcome = calls[0]["outcome"]
            assert isinstance(outcome, str)
            failure_reasons[outcome] = failure_reasons.get(outcome, 0) + 1
            continue

        start_call, end_call = calls
        assert isinstance(start_call["outcome"], landmarks.Junction)
        assert start_call["d1"] is end_call["mother"]
        for call, positions in (
            (start_call, (0, 1, 2)),
            (end_call, (1, 3, 4)),
        ):
            for name, position in zip(("mother", "d1", "d2"), positions, strict=True):
                current = call[name]
                original = originals[position]
                np.testing.assert_array_equal(current.cells, original.cells[indices[position]])
                np.testing.assert_array_equal(current.units, original.units[indices[position]])
        if start_grandchildren is not None and end_grandchildren is not None:
            start_kwargs = start_call["kwargs"]
            end_kwargs = end_call["kwargs"]
            assert isinstance(start_kwargs, dict)
            assert isinstance(end_kwargs, dict)
            for kwargs, positions in (
                (start_kwargs, start_grandchildren),
                (end_kwargs, end_grandchildren),
            ):
                grandchildren = kwargs["grandchildren"]
                for pair, pair_positions in zip(
                    grandchildren, (positions[:2], positions[2:]), strict=True
                ):
                    for current, position in zip(pair, pair_positions, strict=True):
                        original = originals[position]
                        np.testing.assert_array_equal(
                            current.cells, original.cells[indices[position]]
                        )
                        np.testing.assert_array_equal(
                            current.units, original.units[indices[position]]
                        )
            start_grandchildren_value = start_kwargs["grandchildren"]
            assert start_grandchildren_value[0][0] is end_call["d1"]
            assert start_grandchildren_value[0][1] is end_call["d2"]

        end_outcome = end_call["outcome"]
        if not isinstance(end_outcome, landmarks.Junction):
            assert isinstance(end_outcome, str)
            failure_reasons[end_outcome] = failure_reasons.get(end_outcome, 0) + 1
            continue
        start_outcome = start_call["outcome"]
        assert isinstance(start_outcome, landmarks.Junction)
        try:
            value = segment_s(start_call["d1"].cells.mean(0), start_outcome, end_outcome)
        except EstimationError as error:
            failure_reasons[error.reason] = failure_reasons.get(error.reason, 0) + 1
        else:
            successful_s.append(value)
            successful_start.append(start_outcome.tau)
            successful_end.append(end_outcome.tau)
            successful_queries.append(start_call["d1"].cells.mean(axis=0))

    assert len(result.s) == len(result.tau_start) == len(result.tau_end) == len(successful_s)
    assert len(successful_s) + result.n_failed == n_boot
    np.testing.assert_array_equal(result.s, successful_s)
    np.testing.assert_array_equal(result.tau_start, successful_start)
    np.testing.assert_array_equal(result.tau_end, successful_end)
    assert len(result.geometry) == len(successful_s)
    for geometry, expected_query in zip(result.geometry, successful_queries, strict=True):
        np.testing.assert_array_equal(geometry.query, expected_query)
    assert failure_reasons == result.failures


def test_segment_bootstrap_groups_replicates_and_shares_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check direct segment geometry and full bootstrap results (U2.12, L5)."""
    query_mean = np.array([1.0, 0.0])
    start_direct = Junction(
        0.0,
        np.array([0.0, 1.0]),
        np.array([0.0, 0.0]),
        np.array([0.0, 5.0]),
        np.array([0.0, -2.0]),
        "within",
    )
    end_direct = Junction(
        0.0,
        np.array([2.0, 3.0]),
        np.array([2.0, 0.0]),
        np.array([4.0, 5.0]),
        np.array([1.0, -2.0]),
        "within",
    )
    assert segment_s(query_mean, start_direct, end_direct) == 0.5
    assert isinstance(segment_s(query_mean, start_direct, end_direct), float)
    assert project_s(query_mean, start_direct.on_line, end_direct.on_line) == 0.5
    assert project_s(query_mean, start_direct.point, end_direct.point) == 0.0
    assert project_s(query_mean, start_direct.mother_centroid, end_direct.mother_centroid) == 0.25
    assert (
        project_s(query_mean, start_direct.daughter_midpoint, end_direct.daughter_midpoint) == 1.0
    )

    mother, query, sister, _ = _f6_f7()
    child0 = _cluster(query.cells + np.array([1.0, 1.0, 0.0, 0.0]), query.units.copy())
    child1 = _cluster(sister.cells + np.array([1.0, -1.0, 0.0, 0.0]), sister.units.copy())
    originals = [mother, query, sister, child0, child1]
    first, first_groups = _run_segment_with_spies(
        monkeypatch,
        mother,
        query,
        sister,
        child0,
        child1,
        variant="within",
        n_boot=5,
        seed=4,
    )
    second, second_groups = _run_segment_with_spies(
        monkeypatch,
        mother,
        query,
        sister,
        child0,
        child1,
        variant="within",
        n_boot=5,
        seed=4,
    )

    _assert_segment_run(first, first_groups, originals, n_boot=5, expected_arrays=5)
    _assert_segment_run(second, second_groups, originals, n_boot=5, expected_arrays=5)
    np.testing.assert_array_equal(first.s, second.s)
    np.testing.assert_array_equal(first.tau_start, second.tau_start)
    np.testing.assert_array_equal(first.tau_end, second.tau_end)


def test_segment_bootstrap_g2_deduplicates_shared_objects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check G2 distinct-object resampling and grandchild identity (U2.12b)."""
    (
        mother,
        query,
        sister,
        child0,
        child1,
        grandchildren_start,
        grandchildren_end,
        distinct,
    ) = _g2_segment_fixture()
    result, groups = _run_segment_with_spies(
        monkeypatch,
        mother,
        query,
        sister,
        child0,
        child1,
        variant="next_generation",
        n_boot=50,
        seed=4,
        grandchildren_start=grandchildren_start,
        grandchildren_end=grandchildren_end,
    )

    _assert_segment_run(
        result,
        groups,
        distinct,
        n_boot=50,
        expected_arrays=11,
        start_grandchildren=(3, 4, 5, 6),
        end_grandchildren=(7, 8, 9, 10),
    )
    assert result.s.size >= 1


def test_cluster_stores_validated_arrays_without_conversion() -> None:
    """Check the Cluster validation exception to array conversion (T2.1)."""
    cells = np.zeros((2, 3), dtype=np.float64)
    units = np.array(["a", "b"])
    cluster = Cluster(cells, units)
    assert cluster.cells is cells
    assert cluster.units is units
    with pytest.raises(ValueError, match="float64"):
        Cluster(np.zeros((2, 3), dtype=np.float32), units)
    with pytest.raises(ValueError, match="string"):
        Cluster(cells, np.array([1, 2]))


def test_count_validation_and_rng_contracts() -> None:
    """Check integer counts, no-draw failures, and vector-shape validation (r2e)."""
    mother, query, sister, _ = _f6_f7()
    child0 = _cluster(query.cells + np.array([1.0, 1.0, 0.0, 0.0]), query.units.copy())
    child1 = _cluster(sister.cells + np.array([1.0, -1.0, 0.0, 0.0]), sister.units.copy())

    for bad_count in (2.0, True, -1):
        junction_rng = np.random.default_rng(11)
        junction_state = copy.deepcopy(junction_rng.bit_generator.state)
        with pytest.raises(ValueError):
            bootstrap_junction(
                mother,
                query,
                sister,
                variant="within",
                n_boot=bad_count,
                rng=junction_rng,
            )
        assert junction_rng.bit_generator.state == junction_state

        segment_rng = np.random.default_rng(11)
        segment_state = copy.deepcopy(segment_rng.bit_generator.state)
        with pytest.raises(ValueError):
            landmarks.bootstrap_segment_s(
                mother,
                query,
                sister,
                child0,
                child1,
                variant="within",
                n_boot=bad_count,
                rng=segment_rng,
            )
        assert segment_rng.bit_generator.state == segment_state

    junction_result = bootstrap_junction(
        mother,
        query,
        sister,
        variant="within",
        n_boot=np.int64(2),
        rng=np.random.default_rng(11),
    )
    assert type(junction_result.n_failed) is int
    segment_result = landmarks.bootstrap_segment_s(
        mother,
        query,
        sister,
        child0,
        child1,
        variant="within",
        n_boot=np.int64(2),
        rng=np.random.default_rng(11),
    )
    assert type(segment_result.n_failed) is int

    with pytest.raises(ValueError):
        tau_prior((0.6, 0.6), (0.3, 0.3), n_grid=True)

    direct_start = Junction(
        0.0,
        np.zeros(4),
        np.zeros(4),
        np.zeros(4),
        np.ones(4),
        "within",
    )
    direct_end = Junction(
        0.0,
        np.ones(4),
        np.ones(4),
        np.ones(4),
        2.0 * np.ones(4),
        "within",
    )
    with pytest.raises(ValueError):
        segment_s(np.zeros((1, 4)), direct_start, direct_end)

    bad_variant_rng = np.random.default_rng(17)
    bad_variant_state = copy.deepcopy(bad_variant_rng.bit_generator.state)
    with pytest.raises(ValueError, match="unknown variant"):
        bootstrap_junction(
            mother,
            query,
            sister,
            variant="bad",
            n_boot=2,
            rng=bad_variant_rng,
        )
    assert bad_variant_rng.bit_generator.state == bad_variant_state
