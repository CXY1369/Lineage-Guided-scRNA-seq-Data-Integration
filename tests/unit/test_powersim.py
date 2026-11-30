"""Test the Phase 1 power and validity simulation primitives."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lgi.errors import DataContractError
from lgi.powersim import (
    PREREG_SEED,
    SimulationResult,
    _run_dataset,
    calibrate_margin,
    null_d2_quantile,
    r0_grid,
    run_scenario,
    simulate,
    simulate_e2prime,
)
from scripts.prereg0d1 import (
    _aggregate_indexed_records,
    _bootstrap_null_component,
    _bootstrap_probe,
    _dataset_worker,
    _decision_component,
    _decision_summary,
    _e2prime_component,
    _e2prime_dataset,
    _evaluate_margin,
    _fixed_bootstrap_values,
    _full_run_components,
    _initialize_worker,
    _parallel_bootstrap_null_component,
    _parallel_component_tasks,
    _parallel_decision_component,
    _parallel_e2prime_component,
    _parallel_margin_evaluate,
    _parallel_r0_grid_component,
    _parallel_reported_component,
    _prepare_probe,
    _prereg_input_paths,
    _probe_availability,
    _probe_mean_time,
    _probe_projection_seconds,
    _probe_worker_context,
    _r0_grid_component,
    _reported_component,
    _run_component_dataset,
    _time_component,
    main,
    timing_probe,
)


def _cell_count_availability(
    *,
    sufficient_vertices: set[tuple[float, float, float]],
    adverse_vertices: set[tuple[float, float, float]] | None = None,
) -> pd.DataFrame:
    """Build a complete 4 x 3 x 3 decision lattice for P35."""
    if adverse_vertices is None:
        adverse_vertices = sufficient_vertices
    return pd.DataFrame(
        [
            {
                "segment": "cl",
                "tau": tau,
                "kappa": kappa,
                "ell0": ell0,
                "sufficient": (tau, kappa, ell0) in sufficient_vertices,
                "adverse_valid": (tau, kappa, ell0) in adverse_vertices,
            }
            for tau in (0.0, 0.5, 1.0, 2.0)
            for kappa in (0.0, 0.5, 1.0)
            for ell0 in (-1.0, 0.0, 1.0)
        ]
    )


def test_decision_summary_enumerates_12_cells_from_their_vertices() -> None:
    """Check P35/M67's direct vertex enumeration on the decision lattice."""
    axes = ((0.0, 0.5, 1.0, 2.0), (0.0, 0.5, 1.0), (-1.0, 0.0, 1.0))
    top_vertices = {
        (tau, kappa, ell0)
        for tau in axes[0][2:4]
        for kappa in axes[1][1:3]
        for ell0 in axes[2][1:3]
    }
    top = _decision_summary(_cell_count_availability(sufficient_vertices=top_vertices), ("cl",))
    assert int(top.loc[0, "n_sufficient_cells"]) == 1

    all_points = {(tau, kappa, ell0) for tau in axes[0] for kappa in axes[1] for ell0 in axes[2]}
    every = _decision_summary(_cell_count_availability(sufficient_vertices=all_points), ("cl",))
    assert int(every.loc[0, "n_sufficient_cells"]) == 12

    failing_vertex = {
        (tau, kappa, ell0)
        for tau in axes[0]
        for kappa in axes[1]
        for ell0 in axes[2]
        if (tau, kappa, ell0) != (0.5, 0.5, 0.0)
    }
    one_inner_failure = _decision_summary(
        _cell_count_availability(sufficient_vertices=failing_vertex), ("cl",)
    )
    assert int(one_inner_failure.loc[0, "n_sufficient_cells"]) == 4


def test_e2prime_dataset_reads_ea_states_and_fits_primary_tc_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P26/M65: E2-prime uses U0073's 3/4/4 states and a primary-window B1 fit."""
    read_calls: list[tuple[int, int, int]] = []
    fit_calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def fake_reader(genes: list[str]) -> dict[str, np.ndarray]:
        del genes
        read_calls.append((3, 4, 4))
        return {
            "cole15": np.full((3, 2), 1.0),
            "cole28": np.full((4, 2), 3.0),
            "tintori": np.full((4, 2), 2.0),
        }

    def fake_fit(
        source: np.ndarray,
        target: np.ndarray,
        estimation_mask: np.ndarray,
        sigma_source: np.ndarray,
        sigma_target: np.ndarray,
        n_source: np.ndarray,
        n_target: np.ndarray,
    ) -> object:
        del estimation_mask, sigma_source, sigma_target
        fit_calls.append((source.shape, target.shape))
        assert n_source.tolist() == [2, 2]
        assert n_target.tolist() == [2, 2]
        return SimpleNamespace(ell_star=np.zeros(2))

    monkeypatch.setattr("scripts.prereg0d1._read_e2prime_unit", fake_reader)
    monkeypatch.setattr("scripts.prereg0d1.fit_b1", fake_fit)
    monkeypatch.setattr("scripts.prereg0d1.predict_b1", lambda _fit, values: np.asarray(values))
    data = {
        "genes": ["g1", "g2"],
        "design": {"n_source": [2, 2], "n_target": [2, 2]},
        "mu": np.ones((2, 2)),
        "s2_source": np.ones((2, 2)),
        "s2_target": np.ones((2, 2)),
        "sigma_source": np.ones(2),
        "sigma_target": np.ones(2),
        "estimation_mask": np.ones(2, dtype=bool),
        "evaluation_mask": np.ones(2, dtype=bool),
    }
    value = _e2prime_dataset(data, rng=np.random.default_rng(5))
    assert np.isfinite(value)
    assert read_calls == [(3, 4, 4)]
    assert fit_calls == [((2, 2), (2, 2))]


def test_e2prime_dataset_ignores_non_primary_genes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check P26/M68 that non-primary genes do not enter E2-prime's sums."""
    monkeypatch.setattr(
        "scripts.prereg0d1.fit_b1",
        lambda *args, **kwargs: SimpleNamespace(ell_star=np.zeros(2)),
    )
    monkeypatch.setattr(
        "scripts.prereg0d1.predict_b1",
        lambda _fit, values: np.asarray(values),
    )
    data = {
        "genes": ["g_primary", "g_non_primary"],
        "design": {"n_source": [2, 2], "n_target": [2, 2]},
        "mu": np.ones((2, 2)),
        "s2_source": np.ones((2, 2)),
        "s2_target": np.ones((2, 2)),
        "sigma_source": np.ones(2),
        "sigma_target": np.ones(2),
        "estimation_mask": np.ones(2, dtype=bool),
        "evaluation_mask": np.array([True, False]),
    }
    states = {
        "cole15": np.ones((3, 2)),
        "cole28": np.full((4, 2), 3.0),
        "tintori": np.full((4, 2), 2.0),
    }
    baseline = _e2prime_dataset(data, rng=np.random.default_rng(5), states=states)
    altered = {key: value.copy() for key, value in states.items()}
    altered["cole28"][0, 1] += 1_000_000.0
    changed_non_primary = _e2prime_dataset(
        data,
        rng=np.random.default_rng(5),
        states=altered,
    )
    assert changed_non_primary == pytest.approx(baseline)


def test_e2prime_component_reads_ea_states_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check P26's component-level reuse of the frozen U0073 states."""
    calls = 0

    def fake_reader(genes: list[str]) -> dict[str, np.ndarray]:
        nonlocal calls
        calls += 1
        assert genes == ["g1", "g2"]
        return {
            "cole15": np.ones((3, 2)),
            "cole28": np.full((4, 2), 3.0),
            "tintori": np.full((4, 2), 2.0),
        }

    monkeypatch.setattr("scripts.prereg0d1._read_e2prime_unit", fake_reader)
    monkeypatch.setattr(
        "scripts.prereg0d1.fit_b1",
        lambda *args, **kwargs: SimpleNamespace(ell_star=np.zeros(2)),
    )
    monkeypatch.setattr(
        "scripts.prereg0d1.predict_b1",
        lambda _fit, values: np.asarray(values),
    )
    data = {
        "genes": ["g1", "g2"],
        "design": {"n_source": [2, 2], "n_target": [2, 2]},
        "mu": np.ones((2, 2)),
        "s2_source": np.ones((2, 2)),
        "s2_target": np.ones((2, 2)),
        "sigma_source": np.ones(2),
        "sigma_target": np.ones(2),
        "estimation_mask": np.ones(2, dtype=bool),
        "evaluation_mask": np.ones(2, dtype=bool),
    }
    result = _e2prime_component(data, n_datasets=3)
    assert np.isfinite(result["r0"])
    assert calls == 1


def test_worker_uses_task_i_and_j_for_stream_five_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check P17b/M69 that stream 5 ignores label-only task fields for its seed."""
    monkeypatch.setattr(
        "scripts.prereg0d1._e2prime_dataset",
        lambda _data, *, rng, states: float(rng.normal()),
    )
    _initialize_worker({"data": {"mu": np.zeros((1, 1))}})
    result = _dataset_worker(
        {
            "component": "e2prime",
            "stream": 5,
            "segment": 1,
            "segment_name": "tc",
            "i": 0,
            "j": 1,
            "point_index": 99,
            "dataset_index": 1,
        }
    )
    expected = np.random.default_rng([5, 1, 0, 1, PREREG_SEED]).normal()
    assert result["r0"] == pytest.approx(expected)
    assert result["i"] == 0
    assert result["j"] == 1


def test_worker_uses_independent_generators_for_multiple_datasets() -> None:
    """Check P17b(ii): each worker dataset has its own indexed generator."""
    tasks = [
        {
            "component": "random_probe",
            "stream": 5,
            "segment": 1,
            "i": 0,
            "j": index,
        }
        for index in (0, 1)
    ]
    results = [_dataset_worker(task) for task in tasks]
    expected = [np.random.default_rng([5, 1, 0, index, PREREG_SEED]).normal() for index in (0, 1)]
    assert [result["value"] for result in results] == pytest.approx(expected)


def test_stream_five_and_six_component_tasks_use_table_indices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check P17b/M69 that stream-5 and stream-6 constructors use their table rows."""
    captured: dict[str, list[tuple[int, int]]] = {}

    def fake_parallel(
        tasks: list[dict[str, object]], *, workers: int, context: dict[str, object]
    ) -> list[dict[str, object]]:
        del workers, context
        component = str(tasks[0]["component"])
        captured[component] = [(int(task["i"]), int(task["j"])) for task in tasks]
        if component == "e2prime":
            return [
                {"stream": 5, "segment": 1, "i": int(task["i"]), "j": int(task["j"]), "r0": 1.0}
                for task in tasks
            ]
        return [
            {
                "stream": 6,
                "segment": 0,
                "i": int(task["i"]),
                "j": int(task["j"]),
                "bootstrap_rows": [
                    {
                        "segment": "cl",
                        "statistic": "R_tilde",
                        "dataset_index": int(task["dataset_index"]),
                        "mean_lo": 0.9,
                        "mean_hi": 1.1,
                        "coverage": 1.0,
                        "discarded": 0,
                        "computed": True,
                    }
                ],
            }
            for task in tasks
        ]

    monkeypatch.setattr("scripts.prereg0d1._parallel_component_tasks", fake_parallel)
    monkeypatch.setattr("scripts.prereg0d1._lattice_keys", lambda _table, _segment: [])
    monkeypatch.setattr(
        "scripts.prereg0d1._read_e2prime_unit",
        lambda genes: {
            "cole15": np.ones((3, len(genes))),
            "cole28": np.ones((4, len(genes))),
            "tintori": np.ones((4, len(genes))),
        },
    )
    _parallel_e2prime_component({"genes": ["g1"]}, n_datasets=2, workers=1)
    _parallel_bootstrap_null_component(
        {"design": {}, "genes": []},
        "cl",
        pd.DataFrame(),
        pd.DataFrame(),
        n_datasets=2,
        n_boot_sim=1,
        workers=1,
    )
    assert captured["e2prime"] == [(0, 0), (0, 1)]
    assert captured["bootstrap_null"] == [(0, 0), (1, 0)]


class _NoRealArrays(dict):
    """A data mapping that fails the test if the probe reads a real replicate array."""

    def __getitem__(self, key: str) -> object:
        if key in {"source_arrays", "target_arrays"}:
            raise AssertionError(f"the timing probe read data[{key!r}] (FR6.2/F1, §14.4)")
        return super().__getitem__(key)


def _probe_draw(source: list[np.ndarray], target: list[np.ndarray]) -> SimulationResult:
    """Build the simulated draw a probe test hands to ``_bootstrap_probe``."""
    target_means = np.asarray([array.mean(axis=0) for array in target])
    width = source[0].shape[1]
    return SimulationResult(
        list(source),
        list(target),
        np.asarray([array.mean(axis=0) for array in source]),
        target_means,
        target_means,
        np.zeros(width),
        np.ones(width),
    )


def test_bootstrap_probe_keeps_labels_and_full_data_r0(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check P9b (iii)/M71 that the probe fixes full-data R0 without inversion."""
    data = {
        "design": {
            "anchors": pd.DataFrame(
                {
                    "unit_id": ["u1", "u2", "u3", "u4"],
                    "group": ["AB", "AB", "C", "C"],
                }
            ),
            "source_replicates": [["s1", "s2"], ["s1", "s3"], ["s2", "s3"], ["s1", "s3"]],
            "target_replicates": [["t1", "t2"], ["t1", "t3"], ["t2", "t3"], ["t1", "t3"]],
            "n_source": [2, 2, 2, 2],
            "n_target": [2, 2, 2, 2],
        },
        "sigma_source": np.ones(1),
        "sigma_target": np.ones(1),
        "estimation_mask": np.ones(1, dtype=bool),
        "genes": ["g1"],
    }
    data = _NoRealArrays(data, source_arrays=object(), target_arrays=object())
    draw = _probe_draw([np.array([[1.0], [2.0]])] * 4, [np.array([[2.0], [3.0]])] * 4)
    seen: dict[str, object] = {}
    inverse_calls = 0

    def fake_bootstrap(
        source: object, target: object, statistic: object, **kwargs: object
    ) -> object:
        del kwargs
        seen["source"] = source
        seen["target"] = target

        def pack(
            windows: dict[str, dict[str, np.ndarray]],
        ) -> dict[str, tuple[list[str], np.ndarray]]:
            """Convert the full labelled windows to the callback's resample form."""
            return {
                unit: (list(values), np.concatenate(list(values.values()), axis=0))
                for unit, values in windows.items()
            }

        value = statistic(pack(source), pack(target))
        return SimpleNamespace(lo=value, hi=value, discarded=0, computed=True)

    def fake_inverse(*args: object, **kwargs: object) -> object:
        del args, kwargs
        nonlocal inverse_calls
        inverse_calls += 1
        return (0.0, 1.0, False, 0.0)

    monkeypatch.setattr("lgi.powersim.r0_inverse", fake_inverse)

    def forbidden_inverse(*args: object, **kwargs: object) -> object:
        """Reject a resample-time R0 inversion."""
        nonlocal inverse_calls
        inverse_calls += 1
        raise AssertionError("bootstrap resample inverted R0")

    monkeypatch.setattr("scripts.prereg0d1._endpoint.r0_inverse", forbidden_inverse)
    monkeypatch.setattr("scripts.prereg0d1.hierarchical_bootstrap", fake_bootstrap)
    availability = pd.DataFrame(
        [{"tau": 0.0, "kappa": 0.0, "ell0": 0.0, "sufficient": True, "adverse_valid": True}]
    )
    result = _bootstrap_probe(
        data,
        draw,
        pd.DataFrame(),
        availability,
        "cl",
        rng=np.random.default_rng(7),
        n_boot=1,
    )
    assert result.computed
    # FR6.2/F1: the windows the bootstrap resamples are the simulated draw's rows.
    assert seen["source"]["u1"]["s1"] is not None
    np.testing.assert_array_equal(seen["source"]["u1"]["s2"], np.array([[2.0]]))
    np.testing.assert_array_equal(seen["target"]["u1"]["t1"], np.array([[2.0]]))
    assert isinstance(seen["source"]["u1"], dict)
    assert inverse_calls == 2


def test_fixed_bootstrap_scores_the_windows_present_on_both_sides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check that a window dropped on one side is dropped from the paired score."""
    units = ["u1", "u2", "u3", "u4", "u5"]
    data = {
        "design": {
            "anchors": pd.DataFrame({"unit_id": units, "group": ["AB", "AB", "C", "C", "C"]}),
            "evaluation_mask": np.array([True]),
        },
        "sigma_source": np.ones(1),
        "sigma_target": np.ones(1),
        "estimation_mask": np.array([True]),
        "genes": ["g1"],
    }
    source = {unit: ([f"s{unit}"], np.array([[1.0]])) for unit in units[:-1]}
    target = {unit: ([f"t{unit}"], np.array([[2.0]])) for unit in units}
    seen: list[tuple[str, ...]] = []

    def fake_score(*args: object, **kwargs: object) -> float:
        design = args[1]
        seen.append(tuple(design["anchors"]["unit_id"]))
        del kwargs
        return 1.0

    monkeypatch.setattr("scripts.prereg0d1._score_method", fake_score)
    result = _fixed_bootstrap_values(data, "cl", source, target, {"B1": 2.0, "B1g": 3.0})
    assert result == {"B1": 1.0, "B1g": 1.0}
    assert seen == [tuple(units[:-1]), tuple(units[:-1])]


def test_full_run_records_every_frozen_input(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """FR4A-5: the reduced runner records every file used by the full path."""
    import scripts.prereg0d1 as prereg

    monkeypatch.setattr(prereg, "DERIVED_DIR", tmp_path / "derived")
    input_paths = _prereg_input_paths()
    for path in input_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"frozen input")

    class FakeRun:
        """Capture the reduced runner's provenance calls."""

        def __init__(self) -> None:
            self.inputs: list[Path] = []

        def add_input(self, path: Path) -> None:
            self.inputs.append(path)

        def add_output(self, path: Path) -> None:
            del path

        def finish(self) -> None:
            return None

    record = FakeRun()
    monkeypatch.setattr(prereg, "start_run", lambda *args, **kwargs: record)
    monkeypatch.setattr(
        prereg,
        "_segment_inputs",
        lambda segment, *, anchor_set: {"segment": segment, "anchor_set": anchor_set},
    )
    monkeypatch.setattr(
        prereg,
        "_full_run_components",
        lambda inputs, *, workers: {"r0.tsv": pd.DataFrame({"value": [1]})},
    )
    monkeypatch.setattr(prereg, "_write_design_and_folds", lambda output: [])

    assert prereg.full_run() == 0
    assert record.inputs == input_paths


def test_probe_projection_includes_parallel_setup_and_bootstrap_resample_units() -> None:
    """P32: projection terms add disjoint setup and bootstrap time is per resample."""
    assert _probe_mean_time(40.0, "bootstrap_null", 20) == pytest.approx(0.1)
    assert _probe_mean_time(15.0, "decision", 5) == pytest.approx(3.0)
    assert _probe_projection_seconds(2.0, 3.0, (10.0, 20.0), (2.0, 4.0)) == pytest.approx(15.0)


def test_stream6_reuses_one_generator_for_draw_and_both_bootstraps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P17/M stream-6: draw, R-tilde bootstrap, and contrast share one generator."""
    rng_ids: list[int] = []
    min_windows: list[int] = []
    design = {
        "anchors": pd.DataFrame({"unit_id": ["u1", "u2", "u3"], "batch": ["b1", "b2", "b3"]}),
        "n_source": [2, 2, 2],
        "n_target": [2, 2, 2],
        "source_replicates": [["s1", "s2"]] * 3,
        "target_replicates": [["t1", "t2"]] * 3,
    }
    data = {
        "design": design,
        "mu": np.ones((3, 1)),
        "s2_source": np.ones((3, 1)),
        "s2_target": np.ones((3, 1)),
        "sigma_source": np.ones(1),
        "sigma_target": np.ones(1),
        "estimation_mask": np.ones(1, dtype=bool),
        "genes": ["g1"],
    }
    simulated = SimulationResult(
        [np.ones((2, 1))] * 3,
        [np.ones((2, 1))] * 3,
        np.ones((3, 1)),
        np.ones((3, 1)),
        np.ones((3, 1)),
        np.zeros(1),
        np.ones(1),
    )

    def fake_simulate(*args: object, **kwargs: object) -> SimulationResult:
        del args
        rng_ids.append(id(kwargs["rng"]))
        return simulated

    def fake_bootstrap(*args: object, **kwargs: object) -> object:
        del args
        rng_ids.append(id(kwargs["rng"]))
        min_windows.append(int(kwargs["min_train_windows"]))
        return SimpleNamespace(lo=0.9, hi=1.1, discarded=0, computed=True)

    monkeypatch.setattr("scripts.prereg0d1.simulate", fake_simulate)
    monkeypatch.setattr(
        "scripts.prereg0d1._run_component_dataset",
        lambda *args, **kwargs: [
            {"method": "B1", "r_tilde": 1.0, "r0": 1.0},
            {"method": "B1g", "r_tilde": 1.0, "r0": 1.0},
        ],
    )
    monkeypatch.setattr("scripts.prereg0d1.hierarchical_bootstrap", fake_bootstrap)
    _initialize_worker({"data": data, "r0": pd.DataFrame(), "availability": pd.DataFrame()})
    _dataset_worker(
        {
            "component": "bootstrap_null",
            "stream": 6,
            "segment": 0,
            "segment_name": "cl",
            "i": 0,
            "j": 0,
            "dataset_index": 0,
            "n_boot_sim": 1,
        }
    )
    assert len(rng_ids) == 3
    assert len(set(rng_ids)) == 1
    assert min_windows == [4, 4]


def test_component_dataset_scopes_request_specified_methods_and_schemes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR2-2: each simulation component requests only its specified paths."""
    calls: list[tuple[tuple[str, ...], tuple[str, ...], bool]] = []

    def spy(*args: object, **kwargs: object) -> list[dict[str, object]]:
        """Record the method, scheme, and jackknife request."""
        del args
        calls.append((tuple(kwargs["methods"]), tuple(kwargs["schemes"]), kwargs["with_jackknife"]))
        return []

    monkeypatch.setattr("scripts.prereg0d1._run_dataset", spy)
    common = {
        "design": {},
        "draw": None,
        "sigma_source": np.array([1.0]),
        "sigma_target": np.array([1.0]),
        "estimation_mask": np.array([True]),
        "r0_table": pd.DataFrame(),
        "availability": pd.DataFrame(),
        "segment": "cl",
    }
    for component in ("r0_grid", "decision", "margin", "reported", "bootstrap_null"):
        _run_component_dataset(component, **common)
    assert calls == [
        (("B0", "B1", "B1g"), ("LOAO", "LOCO", "LOBO", "stage"), False),
        (("B1",), ("LOAO",), True),
        (("B1",), ("LOAO",), False),
        (("B1",), ("LOAO",), True),
        (("B1", "B1g"), ("LOAO",), False),
    ]


def test_timing_probe_prepares_one_table_and_lattice_per_lookup_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR2-3: probe setup builds one shared table and one cached lattice per key."""
    monkeypatch.setattr(
        "scripts.prereg0d1._segment_inputs",
        lambda segment, *, anchor_set: {"segment": segment, "anchor_set": anchor_set},
    )
    prepared = _prepare_probe("cl")
    assert prepared["data"] == {"segment": "cl", "anchor_set": "candidate"}
    assert prepared["table_build_seconds"] >= 0.0
    assert prepared["lattice_build_seconds"] >= 0.0
    assert prepared["lattice_keys"] == [
        ("B0", "cl", "LOAO", "candidate"),
        ("B0", "cl", "LOCO", "candidate"),
        ("B0", "cl", "LOBO", "candidate"),
        ("B0", "cl", "stage", "candidate"),
        ("B1", "cl", "LOAO", "candidate"),
        ("B1", "cl", "LOCO", "candidate"),
        ("B1", "cl", "LOBO", "candidate"),
        ("B1", "cl", "stage", "candidate"),
        ("B1g", "cl", "LOAO", "candidate"),
        ("B1g", "cl", "LOCO", "candidate"),
        ("B1g", "cl", "LOBO", "candidate"),
        ("B1g", "cl", "stage", "candidate"),
    ]
    context = _probe_worker_context(prepared)
    assert context["r0"] is prepared["table"]
    assert context["availability"] is prepared["availability"]


def test_reduced_full_run_orders_components_and_uses_calibrated_margin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR2-4/P17: reduced script orchestration is ordered and schema-complete."""
    order: list[str] = []
    margin_c = 0.375

    def r0(*args: object, **kwargs: object) -> pd.DataFrame:
        """Record the R0-grid component."""
        del args, kwargs
        order.append("r0")
        return pd.DataFrame({"method": ["B1"], "segment": ["cl"], "r0": [1.0]})

    def calibration(*args: object, **kwargs: object) -> pd.DataFrame:
        """Record margin calibration and return one calibrated point."""
        del kwargs
        order.append("calibration")
        return pd.DataFrame(
            {
                "segment": [args[1]],
                "tau": [0.0],
                "kappa": [0.0],
                "ell0": [0.0],
                "c_m": [margin_c],
                "p_sufficient": [0.8],
                "no_p_count": [0],
            }
        )

    def decision(*args: object, **kwargs: object) -> pd.DataFrame:
        """Record decision scenarios and check the margin scale."""
        segment = str(args[1])
        scenario = str(kwargs["scenario"])
        order.append(scenario)
        if scenario == "at_margin":
            assert kwargs["margin_c"][(0.0, 0.0, 0.0)] == margin_c
        result = pd.DataFrame(
            {
                "segment": [segment],
                "scenario": [scenario],
                "tau": [0.0],
                "kappa": [0.0],
                "ell0": [0.0],
                "p_sufficient": [0.8],
                "p_sufficient_lower": [0.8],
                "p_sufficient_upper": [0.01],
                "p_clearly_upper": [0.01],
            }
        )
        result.attrs["records"] = [
            {"segment": segment, "scenario": scenario, "d2": 1.0, "no_p": False}
        ]
        return result

    def reported(*args: object, **kwargs: object) -> pd.DataFrame:
        """Record reported scenarios."""
        del args, kwargs
        order.append("reported")
        return pd.DataFrame({"segment": ["cl"], "scenario": ["reported"]})

    def bootstrap(*args: object, **kwargs: object) -> pd.DataFrame:
        """Record the bootstrap-null check."""
        del args, kwargs
        order.append("bootstrap")
        return pd.DataFrame(
            {
                "segment": ["cl"],
                "statistic": ["R_tilde"],
                "mean_lo": [0.9],
                "mean_hi": [1.1],
                "coverage": [1.0],
            }
        )

    def e2prime(*args: object, **kwargs: object) -> pd.DataFrame:
        """Record the E2-prime component."""
        del args, kwargs
        order.append("e2prime")
        return pd.DataFrame({"segment": ["tc"], "r0": [1.0], "r0_se": [0.1]})

    monkeypatch.setattr("scripts.prereg0d1._r0_grid_component", r0)
    monkeypatch.setattr("scripts.prereg0d1._calibration_component", calibration)
    monkeypatch.setattr("scripts.prereg0d1._decision_component", decision)
    monkeypatch.setattr("scripts.prereg0d1._reported_component", reported)
    monkeypatch.setattr("scripts.prereg0d1._bootstrap_null_component", bootstrap)
    monkeypatch.setattr("scripts.prereg0d1._e2prime_component", e2prime)
    result = _full_run_components(
        {"cl": object(), "tc": object()},
        segments=("cl", "tc"),
        grid_points=((0.0, 0.0, 0.0),),
        decision_points=((0.0, 0.0, 0.0),),
        n_r0=5,
        n_sim=5,
        n_boot_sim=5,
    )
    assert order == [
        "r0",
        "r0",
        "calibration",
        "calibration",
        "null",
        "at_margin",
        "null",
        "at_margin",
        "reported",
        "reported",
        "bootstrap",
        "bootstrap",
        "e2prime",
    ]
    assert set(result) == {
        "r0.tsv",
        "power.tsv",
        "margin_calibration.tsv",
        "availability.tsv",
        "bootstrap_null.tsv",
        "e2prime_r0.tsv",
        "summary0d1.tsv",
    }
    assert {"method", "segment", "r0"}.issubset(result["r0.tsv"].columns)
    assert {"scenario", "segment"}.issubset(result["power.tsv"].columns)
    assert {"c_m", "p_sufficient", "no_p_count", "segment"}.issubset(
        result["margin_calibration.tsv"].columns
    )
    assert result["margin_calibration.tsv"].loc[0, "p_sufficient"] == pytest.approx(0.8)
    assert {"sufficient", "adverse_valid"}.issubset(result["availability.tsv"].columns)
    assert {"mean_lo", "mean_hi", "coverage"}.issubset(result["bootstrap_null.tsv"].columns)
    assert {"r0", "r0_se"}.issubset(result["e2prime_r0.tsv"].columns)
    assert {
        "n_sufficient_points",
        "n_adverse_points",
        "n_sufficient_cells",
        "n_adverse_valid_cells",
    }.issubset(result["summary0d1.tsv"].columns)
    assert result["summary0d1.tsv"]["n_sufficient_points"].tolist() == [1, 1]
    assert result["summary0d1.tsv"].loc[0, "status"] == "completed"


def test_reduced_component_runner_is_byte_deterministic(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """P17: the script component runner repeats every reduced table byte-for-byte."""
    anchors = pd.DataFrame(
        {
            "unit_id": [f"u{index}" for index in range(5)],
            "clade": ["ABal", "ABar", "C", "MS", "E"],
            "group": ["AB", "AB", "C", "MS", "E"],
            "stage": ["15", "28", "51", "51", "51"],
            "batch": ["b1|b2"] * 5,
        }
    )
    design = {
        "anchors": anchors,
        "n_source": [2] * 5,
        "n_target": [2] * 5,
        "source_replicates": [["s1", "s2"]] * 5,
        "target_replicates": [["b1", "b2"]] * 5,
    }
    data = {
        "design": design,
        "mu": np.arange(10, dtype=float).reshape(5, 2) + 1.0,
        "s2_source": np.ones((5, 2)),
        "s2_target": np.ones((5, 2)),
        "sigma_source": np.ones(2) * 0.1,
        "sigma_target": np.ones(2) * 0.1,
        "estimation_mask": np.ones(2, dtype=bool),
        "genes": ["g1", "g2"],
        "anchor_set": "candidate",
    }
    monkeypatch.setattr(
        "scripts.prereg0d1._segment_inputs",
        lambda _segment, *, anchor_set: {**data, "anchor_set": anchor_set},
    )
    monkeypatch.setattr("scripts.prereg0d1._fit_coordinates", lambda *args: (0.0, 0.0, 0.0))
    monkeypatch.setattr("lgi.powersim._fit_coordinates", lambda *args: (0.0, 0.0, 0.0))
    monkeypatch.setattr(
        "scripts.prereg0d1.calibrate_margin",
        lambda _evaluate, *, base_draws: SimpleNamespace(
            c_m=0.5, steps=9, evaluations=11, no_p_count=0
        ),
    )
    outputs: list[dict[str, bytes]] = []
    for run_index in (1, 2):
        frames = _full_run_components(
            {"cl": data},
            segments=("cl",),
            grid_points=((0.0, 0.0, 0.0),),
            decision_points=((0.0, 0.0, 0.0),),
            n_r0=5,
            n_sim=5,
            n_boot_sim=5,
        )
        directory = tmp_path / f"run{run_index}"
        directory.mkdir()
        outputs.append({})
        for name, frame in frames.items():
            path = directory / name
            frame.to_csv(path, sep="\t", index=False, lineterminator="\n")
            outputs[-1][name] = path.read_bytes()
    assert outputs[0] == outputs[1]


def test_parallel_workers_are_deterministic_reusable_and_index_ordered(tmp_path) -> None:
    """P17b: worker counts, worker reuse, and aggregation preserve fixed results."""
    tasks = [
        {"component": "random_probe", "stream": 9, "segment": 1, "i": index, "j": 0}
        for index in range(5)
    ]
    one = _parallel_component_tasks(tasks, workers=1, context={})
    two = _parallel_component_tasks(tasks, workers=2, context={})
    one_path = tmp_path / "one.tsv"
    two_path = tmp_path / "two.tsv"
    pd.DataFrame(one).to_csv(one_path, sep="\t", index=False, lineterminator="\n")
    pd.DataFrame(two).to_csv(two_path, sep="\t", index=False, lineterminator="\n")
    assert one_path.read_bytes() == two_path.read_bytes()
    expected = [
        float(np.random.default_rng([9, 1, index, 0, PREREG_SEED]).normal()) for index in range(5)
    ]
    assert [row["value"] for row in one] == expected
    reversed_records = [
        {"stream": 1, "segment": 0, "i": index, "j": 0, "value": value}
        for index, value in reversed(list(enumerate([1.0e16, 1.0, -1.0e16, 1.0])))
    ]
    ordered_total = 0.0
    for value in [1.0e16, 1.0, -1.0e16, 1.0]:
        ordered_total += value
    assert _aggregate_indexed_records(reversed_records) == ordered_total / 4.0


def test_each_component_matches_one_worker_on_a_reduced_configuration(monkeypatch) -> None:
    """P17b(iv)/M69: streams 1--6 use the same indexed serial and worker draws."""
    import scripts.prereg0d1 as prereg

    def component_data(genes: list[str], *, anchor_set: str) -> dict[str, object]:
        anchors = pd.DataFrame(
            {
                "unit_id": [f"u{index}" for index in range(5)],
                "clade": ["ABal", "ABar", "C", "MS", "E"],
                "group": ["AB", "AB", "C", "MS", "E"],
                "stage": ["15", "28", "51", "51", "51"],
                "batch": ["b0|b1"] * 5,
            }
        )
        source_arrays = [np.asarray([[1.0, 2.0], [2.0, 3.0]]) + index for index in range(5)]
        target_arrays = [array + 0.5 for array in source_arrays]
        design = {
            "anchors": anchors,
            "n_source": [2] * 5,
            "n_target": [2] * 5,
            "source_replicates": [["s1", "s2"]] * 5,
            "target_replicates": [["b0", "b1"]] * 5,
            "evaluation_mask": np.ones(len(genes), dtype=bool),
        }
        return {
            "design": design,
            "mu": np.asarray([array.mean(axis=0) for array in source_arrays]),
            "s2_source": np.ones((5, len(genes))),
            "s2_target": np.ones((5, len(genes))),
            "sigma_source": np.ones(len(genes)) * 0.1,
            "sigma_target": np.ones(len(genes)) * 0.1,
            "estimation_mask": np.ones(len(genes), dtype=bool),
            "evaluation_mask": np.ones(len(genes), dtype=bool),
            "source_arrays": source_arrays,
            "target_arrays": target_arrays,
            "genes": genes,
            "anchor_set": anchor_set,
        }

    cl = component_data(["g1", "g2"], anchor_set="candidate")
    points = ((0.0, 0.0, 0.0),)
    availability = _probe_availability()
    serial_r0 = _r0_grid_component(
        cl, "cl", grid_points=points, n_datasets=2, anchor_set="candidate"
    )
    worker_r0 = _parallel_r0_grid_component(
        cl,
        "cl",
        grid_points=points,
        n_datasets=2,
        workers=1,
        anchor_set="candidate",
    )
    pd.testing.assert_frame_equal(serial_r0, worker_r0)

    decision_points = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    serial_decision = _decision_component(
        cl,
        "cl",
        serial_r0,
        availability,
        pd.DataFrame(),
        decision_points,
        scenario="null",
        n_datasets=2,
    )
    worker_decision = _parallel_decision_component(
        cl,
        "cl",
        serial_r0,
        availability,
        decision_points=decision_points,
        scenario="null",
        n_datasets=2,
        workers=1,
    )
    pd.testing.assert_frame_equal(serial_decision, worker_decision)

    serial_margin = _evaluate_margin(
        0.5,
        [0, 1],
        component=cl,
        segment="cl",
        point_index=1,
        tau=0.0,
        kappa=0.0,
        ell0=0.0,
        r0=serial_r0,
    )
    worker_margin = _parallel_margin_evaluate(
        0.5,
        [0, 1],
        component=cl,
        segment="cl",
        point_index=1,
        tau=0.0,
        kappa=0.0,
        ell0=0.0,
        r0=serial_r0,
        workers=1,
    )
    assert worker_margin[1] == serial_margin[1]
    if np.isnan(serial_margin[0]):
        assert np.isnan(worker_margin[0])
    else:
        assert worker_margin[0] == pytest.approx(serial_margin[0])

    serial_reported = _reported_component(cl, "cl", serial_r0, availability, n_datasets=2)
    worker_reported = _parallel_reported_component(
        cl, "cl", serial_r0, availability, n_datasets=2, workers=1
    )
    pd.testing.assert_frame_equal(serial_reported, worker_reported)

    serial_bootstrap = _bootstrap_null_component(
        cl, "cl", serial_r0, availability, n_datasets=2, n_boot_sim=2
    )
    worker_bootstrap = _parallel_bootstrap_null_component(
        cl, "cl", serial_r0, availability, n_datasets=2, n_boot_sim=2, workers=1
    )
    pd.testing.assert_frame_equal(serial_bootstrap, worker_bootstrap)

    tc_genes = ["WBGene00000001", "WBGene00000004"]
    tc = component_data(tc_genes, anchor_set="primary")
    states = {
        "cole15": np.asarray([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]]),
        "cole28": np.asarray([[2.0, 3.0], [3.0, 4.0], [4.0, 5.0], [5.0, 6.0]]),
        "tintori": np.asarray([[1.5, 2.5], [2.5, 3.5], [3.5, 4.5], [4.5, 5.5]]),
    }
    monkeypatch.setattr(prereg, "_read_e2prime_unit", lambda _genes: states)
    serial_e2prime = _e2prime_component(tc, n_datasets=2)
    worker_e2prime = _parallel_e2prime_component(tc, n_datasets=2, workers=1)
    assert worker_e2prime == pytest.approx(serial_e2prime)


def test_parallel_decision_component_tables_and_worker_reuse(tmp_path) -> None:
    """P17b(i)/(ii): reduced tables and per-index worker draws are deterministic."""
    design = {
        "anchors": pd.DataFrame(
            {
                "unit_id": ["u1", "u2", "u3"],
                "clade": ["ABal", "ABar", "C"],
                "group": ["AB", "AB", "C"],
                "stage": ["15", "28", "51"],
                "batch": ["b1", "b2", "b3"],
            }
        ),
        "n_source": [2, 2, 2],
        "n_target": [2, 2, 2],
        "source_replicates": [["s1", "s2"]] * 3,
        "target_replicates": [["t1", "t2"]] * 3,
        "evaluation_mask": np.array([True, True]),
    }
    data = {
        "design": design,
        "mu": np.ones((3, 2)),
        "s2_source": np.ones((3, 2)),
        "s2_target": np.ones((3, 2)),
        "sigma_source": np.ones(2),
        "sigma_target": np.ones(2),
        "estimation_mask": np.array([True, True]),
        "genes": ["g1", "g2"],
    }
    r0 = pd.DataFrame(
        [
            {
                "method": "B1",
                "segment": "cl",
                "scheme": "LOAO",
                "anchor_set": "candidate",
                "tau_sim": 0.0,
                "kappa_sim": 0.0,
                "ell0": 0.0,
                "r0": 1.0,
                "tau_hat_mean": 0.0,
                "kappa_hat_mean": 0.0,
                "ell_hat_mean": 0.0,
                "tau_hat_sd": 1.0,
                "kappa_hat_sd": 1.0,
                "ell_hat_sd": 1.0,
            }
        ]
    )
    availability = pd.DataFrame(
        [{"tau": 0.0, "kappa": 0.0, "ell0": 0.0, "sufficient": True, "adverse_valid": True}]
    )
    one = _parallel_decision_component(
        data,
        "cl",
        r0,
        availability,
        decision_points=((0.0, 0.0, 0.0),),
        scenario="null",
        n_datasets=5,
        workers=1,
    )
    two = _parallel_decision_component(
        data,
        "cl",
        r0,
        availability,
        decision_points=((0.0, 0.0, 0.0),),
        scenario="null",
        n_datasets=5,
        workers=2,
    )
    one_path = tmp_path / "one.tsv"
    two_path = tmp_path / "two.tsv"
    one.to_csv(one_path, sep="\t", index=False, lineterminator="\n")
    two.to_csv(two_path, sep="\t", index=False, lineterminator="\n")
    assert one_path.read_bytes() == two_path.read_bytes()

    tasks = [
        {
            "component": "decision",
            "stream": 2,
            "segment": 0,
            "segment_name": "cl",
            "point_index": 0,
            "dataset_index": dataset_index,
            "i": 0,
            "j": dataset_index,
            "tau": 0.0,
            "kappa": 0.0,
            "ell0": 0.0,
            "scenario": "null",
            "shared_share": 0.0,
        }
        for dataset_index in (0, 1)
    ]
    records = _parallel_component_tasks(
        tasks,
        workers=1,
        context={"data": data, "r0": r0, "availability": availability},
    )
    for task, record in zip(tasks, records, strict=True):
        fresh_rng = np.random.default_rng([2, 0, 0, task["dataset_index"], PREREG_SEED])
        fresh_draw = simulate(
            data["design"],
            data["mu"],
            data["s2_source"],
            data["s2_target"],
            0.0,
            0.0,
            0.0,
            np.zeros_like(data["mu"]),
            rng=fresh_rng,
        )
        fresh_records = _run_component_dataset(
            "decision",
            design=data["design"],
            draw=fresh_draw,
            sigma_source=data["sigma_source"],
            sigma_target=data["sigma_target"],
            estimation_mask=data["estimation_mask"],
            r0_table=r0,
            availability=availability,
            segment="cl",
        )
        expected = next(
            item for item in fresh_records if item["method"] == "B1" and item["scheme"] == "LOAO"
        )
        assert record["r_tilde"] == pytest.approx(expected["r_tilde"])


def test_parallel_components_initialize_their_process_local_lattice_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR2-7: parallel inverse workers receive one table and its segment keys."""
    captured: dict[str, object] = {}

    def spy(tasks: object, *, workers: int, context: dict[str, object]) -> list[dict[str, object]]:
        del tasks, workers
        captured.update(context)
        return []

    monkeypatch.setattr("scripts.prereg0d1._parallel_component_tasks", spy)
    monkeypatch.setattr("scripts.prereg0d1._power_table", lambda records, segment: pd.DataFrame())
    table = pd.DataFrame(
        [
            {
                "method": method,
                "segment": "cl",
                "scheme": scheme,
                "anchor_set": "candidate",
            }
            for method in ("B0", "B1", "B1g")
            for scheme in ("LOAO", "LOCO", "LOBO", "stage")
        ]
    )
    _parallel_decision_component(
        {},
        "cl",
        table,
        pd.DataFrame(),
        decision_points=((0.0, 0.0, 0.0),),
        scenario="null",
        n_datasets=1,
        workers=1,
    )
    assert captured["table"] is table
    assert captured["lattice_keys"] == [
        (method, "cl", scheme, "candidate")
        for method in ("B0", "B1", "B1g")
        for scheme in ("LOAO", "LOCO", "LOBO", "stage")
    ]


def test_no_argument_main_runs_full_run_without_a_second_timing_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR2-8: the probe flag is probe-only; the no-argument path runs §5."""
    calls: list[str] = []
    monkeypatch.setattr(sys, "argv", ["prereg0d1.py"])
    monkeypatch.setattr(
        "scripts.prereg0d1.timing_probe",
        lambda: pytest.fail("no-argument execution must not run the timing probe"),
    )
    monkeypatch.setattr("scripts.prereg0d1.full_run", lambda: calls.append("full") or 0)
    assert main() == 0
    assert calls == ["full"]


def test_parallel_margin_evaluation_can_reuse_one_initialized_executor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR2-7: bisection ordinates use the component's existing worker pool."""
    calls: list[object] = []

    def pool_results(executor: object, tasks: object) -> list[dict[str, object]]:
        calls.append(executor)
        del tasks
        return [
            {
                "r_tilde": 1.0,
                "no_p": False,
                "d2": 0.0,
                "sufficient": False,
                "clearly_insufficient": False,
            }
        ]

    monkeypatch.setattr("scripts.prereg0d1._pool_results", pool_results)
    monkeypatch.setattr(
        "scripts.prereg0d1._parallel_component_tasks",
        lambda *args, **kwargs: pytest.fail("calibration must reuse the supplied executor"),
    )
    executor = object()
    mean, no_p = _parallel_margin_evaluate(
        0.5,
        [0],
        component={},
        segment="cl",
        point_index=0,
        tau=0.0,
        kappa=0.0,
        ell0=0.0,
        r0=pd.DataFrame(columns=["method", "segment", "scheme", "anchor_set"]),
        workers=1,
        executor=executor,
    )
    assert mean == 1.0 and no_p == 0
    assert calls == [executor]


def test_run_dataset_executes_b_family_fits_jackknife_and_category() -> None:
    """Require the §5 per-dataset path rather than aggregation-only records."""
    design = {
        "anchors": [
            {"unit_id": "u1", "clade": "ABal", "group": "AB", "stage": "15", "batch": "b1"},
            {"unit_id": "u2", "clade": "ABar", "group": "AB", "stage": "28", "batch": "b2"},
            {"unit_id": "u3", "clade": "C", "group": "C", "stage": "51", "batch": "b3"},
        ],
        "n_source": [2, 2, 2],
        "n_target": [2, 2, 2],
        "source_replicates": [["s1", "s2"], ["s1", "s2"], ["s1", "s2"]],
        "target_replicates": [["t1", "t2"], ["t1", "t2"], ["t1", "t2"]],
    }
    mu = np.array([[1.0, 2.0], [2.0, 3.0], [4.0, 5.0]])
    variance = np.full_like(mu, 0.01)
    draw = simulate(
        design,
        mu,
        variance,
        variance,
        0.0,
        0.0,
        0.0,
        None,
        rng=np.random.default_rng(17),
    )
    r0_rows = []
    for method in ("B0", "B1", "B1g"):
        for tau in (0.0, 1.0):
            for kappa in (0.0, 1.0):
                for ell in (-1.0, 1.0):
                    r0_rows.append(
                        {
                            "method": method,
                            "segment": "cl",
                            "scheme": "LOAO",
                            "anchor_set": "candidate",
                            "tau_sim": tau,
                            "kappa_sim": kappa,
                            "ell0": ell,
                            "r0": 1.0,
                            "tau_hat_mean": 0.0,
                            "kappa_hat_mean": 0.0,
                            "ell_hat_mean": 0.0,
                            "tau_hat_sd": 1.0,
                            "kappa_hat_sd": 1.0,
                            "ell_hat_sd": 1.0,
                        }
                    )
    availability = pd.DataFrame(
        [
            {
                "tau": tau,
                "kappa": kappa,
                "ell0": ell,
                "sufficient": True,
                "adverse_valid": True,
            }
            for tau in (0.0, 1.0)
            for kappa in (0.0, 1.0)
            for ell in (-1.0, 1.0)
        ]
    )
    records = _run_dataset(
        design,
        draw,
        np.full(2, 0.1),
        np.full(2, 0.1),
        np.array([True, True]),
        pd.DataFrame(r0_rows),
        availability,
        "cl",
        schemes=("LOAO",),
        with_jackknife=True,
    )
    assert {record["method"] for record in records} == {"B0", "B1", "B1g"}
    b1 = next(record for record in records if record["method"] == "B1")
    assert np.isfinite(b1["r_tilde"])
    assert np.isfinite(b1["jackknife_lo"])
    assert b1["category"] in {
        "Plan A is sufficient",
        "Insufficient evidence",
        "Clearly insufficient",
    }


def test_run_dataset_holds_an_out_of_range_sufficient_cell() -> None:
    """Require an out-of-range cell to suppress the sufficient category."""
    from types import SimpleNamespace

    design = {
        "anchors": [
            {"unit_id": "u1", "clade": "ABal", "group": "AB", "stage": "15", "batch": "b1"},
            {"unit_id": "u2", "clade": "ABar", "group": "AB", "stage": "28", "batch": "b2"},
            {"unit_id": "u3", "clade": "C", "group": "C", "stage": "51", "batch": "b3"},
        ],
        "n_source": [2, 2, 2],
        "n_target": [2, 2, 2],
        "source_replicates": [["s1", "s2"]] * 3,
        "target_replicates": [["t1", "t2"]] * 3,
    }
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr("lgi.powersim._fit_coordinates", lambda *args: (0.0, 0.0, 0.0))
        monkeypatch.setattr(
            "lgi.powersim.r0_inverse",
            lambda *args, **kwargs: ((0.0, 0.0, 0.0), 1.0, True, 0.0),
        )
        monkeypatch.setattr(
            "lgi.powersim.decision_cell",
            lambda *args, **kwargs: SimpleNamespace(sufficient=True, adverse_valid=True),
        )
        monkeypatch.setattr("lgi.powersim._score_method", lambda *args, **kwargs: 1.0)
        monkeypatch.setattr(
            "lgi.powersim.jackknife",
            lambda *args, **kwargs: SimpleNamespace(lo=1.0, hi=1.0, se=0.0),
        )
        records = _run_dataset(
            design,
            simulate(
                design,
                np.ones((3, 1)),
                np.ones((3, 1)),
                np.ones((3, 1)),
                0.0,
                0.0,
                0.0,
                np.zeros((3, 1)),
                rng=np.random.default_rng(12),
            ),
            np.ones(1),
            np.ones(1),
            np.ones(1, dtype=bool),
            pd.DataFrame(),
            pd.DataFrame(),
            "cl",
            schemes=("LOAO",),
            methods=("B1",),
            with_jackknife=True,
        )
    finally:
        monkeypatch.undo()
    assert np.isnan(records[0]["jackknife_hi"])
    assert records[0]["category"] == "held_for_author"
    assert records[0]["reason"] == "out_of_range"
    assert not records[0]["sufficient"]


def test_runner_is_deterministic_with_fresh_generators() -> None:
    """P17: two reduced §5 runner calls with the same seed give identical records."""
    design = {
        "anchors": [
            {"unit_id": "u1", "clade": "ABal", "group": "AB", "stage": "15", "batch": "b1"},
            {"unit_id": "u2", "clade": "ABar", "group": "AB", "stage": "28", "batch": "b2"},
            {"unit_id": "u3", "clade": "C", "group": "C", "stage": "51", "batch": "b3"},
        ],
        "n_source": [2, 2, 2],
        "n_target": [2, 2, 2],
        "source_replicates": [["s1", "s2"], ["s1", "s2"], ["s1", "s2"]],
        "target_replicates": [["t1", "t2"], ["t1", "t2"], ["t1", "t2"]],
    }
    mu = np.array([[1.0, 2.0], [2.0, 3.0], [4.0, 5.0]])
    variance = np.full_like(mu, 0.01)
    r0_rows = []
    for method in ("B0", "B1", "B1g"):
        for tau in (0.0, 1.0):
            for kappa in (0.0, 1.0):
                for ell in (-1.0, 1.0):
                    r0_rows.append(
                        {
                            "method": method,
                            "segment": "cl",
                            "scheme": "LOAO",
                            "anchor_set": "candidate",
                            "tau_sim": tau,
                            "kappa_sim": kappa,
                            "ell0": ell,
                            "r0": 1.0,
                            "tau_hat_mean": 0.0,
                            "kappa_hat_mean": 0.0,
                            "ell_hat_mean": 0.0,
                            "tau_hat_sd": 1.0,
                            "kappa_hat_sd": 1.0,
                            "ell_hat_sd": 1.0,
                        }
                    )
    availability = pd.DataFrame(
        [
            {"tau": tau, "kappa": kappa, "ell0": ell, "sufficient": True, "adverse_valid": True}
            for tau in (0.0, 1.0)
            for kappa in (0.0, 1.0)
            for ell in (-1.0, 1.0)
        ]
    )
    draws = [
        simulate(
            design,
            mu,
            variance,
            variance,
            0.0,
            0.0,
            0.0,
            None,
            rng=np.random.default_rng([2, 0, index, 0, PREREG_SEED]),
        )
        for index in (0, 0)
    ]
    records = [
        _run_dataset(
            design,
            draw,
            np.full(2, 0.1),
            np.full(2, 0.1),
            np.array([True, True]),
            pd.DataFrame(r0_rows),
            availability,
            "cl",
            schemes=("LOAO",),
            with_jackknife=False,
        )
        for draw in draws
    ]
    pd.testing.assert_frame_equal(pd.DataFrame(records[0]), pd.DataFrame(records[1]))


def test_null_d2_quantile_uses_only_segment_null_records() -> None:
    """P34: availability's d² reference excludes at-margin records."""
    records = [
        {"segment": "cl", "scenario": "null", "d2": 1.0},
        {"segment": "cl", "scenario": "null", "d2": 2.0, "no_p": False},
        {"segment": "cl", "scenario": "at_margin", "d2": 100.0},
        {"segment": "tc", "scenario": "null", "d2": 1000.0},
    ]
    assert null_d2_quantile(records, segment="cl") == pytest.approx(1.99)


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
    draws = np.zeros(5, dtype=float)

    def mean_ratio(c: float, base_draws: np.ndarray) -> float:
        """Return a monotone common-random-number mean."""
        return float(c + base_draws.mean())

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


def test_lobo_with_fewer_than_three_training_windows_is_not_computed() -> None:
    """P28b: a LOBO fold with fewer than three training windows has no pooled statistic."""
    design = {
        "anchors": pd.DataFrame(
            {
                "unit_id": ["u1", "u2", "u3"],
                "clade": ["ABal", "ABar", "C"],
                "group": ["AB", "AB", "C"],
                "stage": ["15", "28", "51"],
                "batch": ["b1", "b2", "b3"],
            }
        ),
        "n_source": [2, 2, 2],
        "n_target": [3, 3, 3],
        "source_replicates": [["s1", "s2"]] * 3,
        "target_replicates": [["b1", "b2", "b3"]] * 3,
        "evaluation_mask": np.array([True]),
    }
    draw = simulate(
        design,
        np.ones((3, 1)),
        np.ones((3, 1)),
        np.ones((3, 1)),
        0.0,
        0.0,
        0.0,
        None,
        rng=np.random.default_rng(22),
    )
    r0 = pd.DataFrame(
        [
            {
                "method": "B1",
                "segment": "cl",
                "scheme": "LOBO",
                "anchor_set": "candidate",
                "tau_sim": 0.0,
                "kappa_sim": 0.0,
                "ell0": 0.0,
                "r0": 1.0,
                "tau_hat_mean": 0.0,
                "kappa_hat_mean": 0.0,
                "ell_hat_mean": 0.0,
                "tau_hat_sd": 1.0,
                "kappa_hat_sd": 1.0,
                "ell_hat_sd": 1.0,
            }
        ]
    )
    result = _run_dataset(
        design,
        draw,
        np.ones(1),
        np.ones(1),
        np.ones(1, dtype=bool),
        r0,
        pd.DataFrame(
            [{"tau": 0.0, "kappa": 0.0, "ell0": 0.0, "sufficient": True, "adverse_valid": True}]
        ),
        "cl",
        schemes=("LOBO",),
        methods=("B1",),
    )
    assert len(result) == 1
    assert result[0]["reason"] == "no_test_term"
    assert np.isnan(result[0]["r_tilde"])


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
            "r_tilde": 100.0,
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
    out_of_range = run_scenario(
        [
            {
                "sufficient": False,
                "clearly_insufficient": False,
                "r_tilde": 3.0,
                "out_of_range": True,
            },
            {"sufficient": False, "clearly_insufficient": False, "r_tilde": np.nan, "no_p": True},
        ],
        scenario="null",
        segment="cl",
    )
    assert out_of_range.loc[0, "mean_r_tilde"] == pytest.approx(3.0)
    assert out_of_range.loc[0, "n_no_p"] == 1


def test_timing_probe_counts_include_bisection_endpoints(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check P32's six component multipliers and the eleven bisection evaluations."""

    class Future:
        def result(self) -> int:
            return 1

    class Executor:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs

        def __enter__(self) -> Executor:
            return self

        def __exit__(self, *args: object) -> None:
            del args

        def submit(self, *args: object, **kwargs: object) -> Future:
            del args, kwargs
            return Future()

    monkeypatch.setattr("scripts.prereg0d1.PREREG_WORKERS", 1)
    monkeypatch.setattr(
        "scripts.prereg0d1._prepare_probe",
        lambda _segment: {
            "data": {},
            "table": pd.DataFrame(),
            "availability": pd.DataFrame(),
            "table_build_seconds": 0.0,
            "lattice_build_seconds": 0.0,
        },
    )
    monkeypatch.setattr("scripts.prereg0d1.ProcessPoolExecutor", Executor)
    monkeypatch.setattr("scripts.prereg0d1._probe_worker_context", lambda _preparation: {})
    monkeypatch.setattr("scripts.prereg0d1._initialize_worker", lambda _context: None)
    monkeypatch.setattr("scripts.prereg0d1._time_component", lambda *args, **kwargs: 1.0)
    monkeypatch.setattr("scripts.prereg0d1._probe_tasks", lambda *args, **kwargs: [])
    monkeypatch.setattr("scripts.prereg0d1._pool_results", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        "scripts.prereg0d1._probe_projection_seconds",
        lambda *args: 0.0,
    )
    timing_probe()
    output = capsys.readouterr().out
    for count in (54_000, 72_000, 79_200, 9_000, 40_000, 1_000):
        assert f"x {count} =" in output


def test_timing_component_stream_five_uses_table_index(monkeypatch: pytest.MonkeyPatch) -> None:
    """P17b(iv)/M69: timing's E2-prime task uses [5, segment, 0, index, seed]."""
    seen: list[float] = []
    monkeypatch.setattr(
        "scripts.prereg0d1._e2prime_dataset",
        lambda _data, *, rng, states: seen.append(float(rng.normal())) or 0.0,
    )
    _time_component(
        5,
        1,
        2,
        prepared={"data": {}, "table": pd.DataFrame(), "availability": {}, "e2prime_states": {}},
    )
    expected = [np.random.default_rng([5, 1, 0, index, PREREG_SEED]).normal() for index in range(2)]
    assert seen == pytest.approx(expected)


def test_r0_and_power_components_keep_the_frozen_output_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check P18/P23 source paths retain the full grid and d² output columns."""
    monkeypatch.setattr("scripts.prereg0d1.simulate", lambda *args, **kwargs: object())
    monkeypatch.setattr("scripts.prereg0d1._fit_coordinates", lambda *args: (0.0, 0.0, 0.0))
    monkeypatch.setattr("scripts.prereg0d1._score_method", lambda *args: 1.0)
    r0 = _r0_grid_component(
        {
            "design": {},
            "mu": np.zeros((1, 1)),
            "s2_source": np.zeros((1, 1)),
            "s2_target": np.zeros((1, 1)),
            "sigma_source": np.ones(1),
            "sigma_target": np.ones(1),
            "estimation_mask": np.ones(1, dtype=bool),
        },
        "cl",
        n_datasets=1,
    )
    assert len(r0) == 270 * 3 * 4

    point = (0.0, 0.0, 0.0)
    null = pd.DataFrame(
        [
            {
                "segment": "cl",
                "tau": point[0],
                "kappa": point[1],
                "ell0": point[2],
                "p_sufficient_lower": 0.9,
                "p_clearly_upper": 0.01,
                "d2_median": 2.0,
                "d2_q99": 2.98,
                "n_no_p": 0,
            }
        ]
    )
    null.attrs["records"] = [
        {"segment": "cl", "scenario": "null", "d2": 1.0, "no_p": False},
        {"segment": "cl", "scenario": "null", "d2": 3.0, "no_p": False},
    ]
    margin = null.copy()
    margin["p_sufficient_upper"] = 0.01
    calibration = pd.DataFrame(
        [{"segment": "cl", "tau": 0.0, "kappa": 0.0, "ell0": 0.0, "c_m": 1.0, "p_sufficient": 0.9}]
    )
    monkeypatch.setattr("scripts.prereg0d1._r0_grid_component", lambda *args, **kwargs: r0)
    monkeypatch.setattr(
        "scripts.prereg0d1._calibration_component", lambda *args, **kwargs: calibration
    )
    monkeypatch.setattr(
        "scripts.prereg0d1._decision_component",
        lambda *args, **kwargs: null if kwargs.get("scenario") == "null" else margin,
    )
    monkeypatch.setattr(
        "scripts.prereg0d1._reported_component", lambda *args, **kwargs: pd.DataFrame()
    )
    monkeypatch.setattr(
        "scripts.prereg0d1._bootstrap_null_component",
        lambda *args, **kwargs: pd.DataFrame(),
    )
    outputs = _full_run_components(
        {"cl": {"anchor_set": "with_sensitivity"}},
        segments=("cl",),
        grid_points=(point,),
        decision_points=(point,),
        n_r0=1,
        n_sim=1,
        n_boot_sim=1,
    )
    assert {"d2_median", "d2_q99", "n_no_p"}.issubset(outputs["power.tsv"].columns)
    assert outputs["availability.tsv"].loc[0, "d2_q99"] == pytest.approx(2.98)


def test_bootstrap_timing_probe_runs_the_hierarchical_resample_path() -> None:
    """FR3: the bootstrap probe calls the resample-and-refit path, not one fit."""
    design = {
        "anchors": pd.DataFrame(
            {
                "unit_id": ["u1", "u2", "u3"],
                "clade": ["ABal", "ABar", "C"],
                "group": ["AB", "AB", "C"],
                "stage": ["15", "28", "51"],
                "batch": ["b1", "b2", "b3"],
            }
        ),
        "n_source": [2, 2, 2],
        "n_target": [2, 2, 2],
        "source_replicates": [["s1", "s2"]] * 3,
        "target_replicates": [["t1", "t2"]] * 3,
    }
    rows = [
        {
            "method": method,
            "segment": "cl",
            "scheme": "LOAO",
            "anchor_set": "candidate",
            "tau_sim": tau,
            "kappa_sim": kappa,
            "ell0": ell,
            "r0": 1.0,
            "tau_hat_mean": 0.0,
            "kappa_hat_mean": 0.0,
            "ell_hat_mean": 0.0,
            "tau_hat_sd": 1.0,
            "kappa_hat_sd": 1.0,
            "ell_hat_sd": 1.0,
        }
        for method in ("B1", "B1g")
        for tau in (0.0, 1.0)
        for kappa in (0.0, 1.0)
        for ell in (-1.0, 1.0)
    ]
    data = {
        "design": design,
        "sigma_source": np.array([0.1]),
        "sigma_target": np.array([0.1]),
        "estimation_mask": np.array([True]),
        "genes": ["g1"],
    }
    draw = _probe_draw(
        [np.ones((2, 1)) * value for value in (1.0, 2.0, 3.0)],
        [np.ones((2, 1)) * value for value in (2.0, 3.0, 4.0)],
    )
    result = _bootstrap_probe(
        _NoRealArrays(data, source_arrays=object(), target_arrays=object()),
        draw,
        pd.DataFrame(rows),
        pd.DataFrame(
            [
                {"tau": tau, "kappa": kappa, "ell0": ell, "sufficient": True, "adverse_valid": True}
                for tau in (0.0, 1.0)
                for kappa in (0.0, 1.0)
                for ell in (-1.0, 1.0)
            ]
        ),
        "cl",
        rng=np.random.default_rng(1),
        n_boot=2,
    )
    assert result.n_boot == 2


_FR6_DESIGN = {
    "anchors": [
        {"unit_id": "u1", "clade": "ABal", "group": "AB", "stage": "15", "batch": "b1"},
        {"unit_id": "u2", "clade": "ABar", "group": "AB", "stage": "28", "batch": "b2"},
        {"unit_id": "u3", "clade": "C", "group": "C", "stage": "51", "batch": "b3"},
    ],
    "n_source": [2, 2, 2],
    "n_target": [2, 2, 2],
    "source_replicates": [["s1", "s2"]] * 3,
    "target_replicates": [["t1", "t2"]] * 3,
}
_FR6_KEYS = {
    "method",
    "segment",
    "scheme",
    "r_raw",
    "r_tilde",
    "r0",
    "p_star",
    "out_of_range",
    "no_p",
    "d2",
    "sum_d2",
    "sum_v",
    "jackknife_lo",
    "jackknife_hi",
    "jackknife_se",
    "adverse_valid",
    "deciding",
    "sufficient",
    "clearly_insufficient",
    "category",
    "reason",
}
_FR6_BOOLEANS = (
    "out_of_range",
    "no_p",
    "adverse_valid",
    "deciding",
    "sufficient",
    "clearly_insufficient",
)
# Hand deletion values per method: the full value, then s1, s2 (source), t1, t2 (target).
_FR6_VALUES = {
    "B0": (2.0, {"s1": 1.8, "s2": 2.4, "t1": 2.1, "t2": 1.9}),
    "B1": (1.0, {"s1": 0.9, "s2": 1.1, "t1": 1.0, "t2": 1.0}),
    "B1g": (1.5, {"s1": 1.5, "s2": 1.5, "t1": 1.2, "t2": 1.8}),
}


def _fr6_records(
    monkeypatch: pytest.MonkeyPatch,
    *,
    inverse: tuple[object, float, bool, float],
    score: object | None = None,
    cell: tuple[bool, bool] = (True, True),
    **kwargs: object,
) -> list[dict[str, object]]:
    """Run ``_run_dataset`` on a 3-window design with a fixed inverse and hand scores."""

    def hand_score(
        draw: object,
        _design: object,
        _segment: str,
        _scheme: str,
        method: str,
        *_a: object,
        **_k: object,
    ) -> float:
        full, deleted = _FR6_VALUES[method]
        return deleted[draw[2]] if isinstance(draw, tuple) else full

    monkeypatch.setattr("lgi.powersim._fit_coordinates", lambda *args: (0.0, 0.0, 0.0))
    monkeypatch.setattr("lgi.powersim.r0_inverse", lambda *args, **kw: inverse)
    monkeypatch.setattr(
        "lgi.powersim.decision_cell",
        lambda *args, **kw: SimpleNamespace(sufficient=cell[0], adverse_valid=cell[1]),
    )
    monkeypatch.setattr("lgi.powersim._score_method", score or hand_score)
    monkeypatch.setattr(
        "lgi.powersim._delete_replicate",
        lambda _draw, _design, side, label: ("deleted", side, label),
    )
    draw = simulate(
        _FR6_DESIGN,
        np.ones((3, 1)),
        np.ones((3, 1)),
        np.ones((3, 1)),
        0.0,
        0.0,
        0.0,
        np.zeros((3, 1)),
        rng=np.random.default_rng(12),
    )
    return _run_dataset(
        _FR6_DESIGN,
        draw,
        np.ones(1),
        np.ones(1),
        np.ones(1, dtype=bool),
        pd.DataFrame(),
        pd.DataFrame(),
        "cl",
        **kwargs,
    )


def _fr6_hand_interval(method: str) -> tuple[float, float, float]:
    """Compute the delete-1 cluster jackknife of ``_FR6_VALUES`` by explicit arithmetic (§4.4)."""
    full, deleted = _FR6_VALUES[method]
    source = [deleted["s1"], deleted["s2"]]
    target = [deleted["t1"], deleted["t2"]]
    variance = 0.5 * sum((value - sum(source) / 2) ** 2 for value in source)
    variance += 0.5 * sum((value - sum(target) / 2) ** 2 for value in target)
    se = variance**0.5
    return full - 1.6448536 * se, full + 1.6448536 * se, se


def test_run_dataset_writes_one_schema_for_all_four_outcomes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """FR6.1(b)/F2/F3/R2: no p*, no test term, out of range and ordinary share one schema."""
    point = (0.0, 0.0, 0.0)
    kwargs = {"schemes": ("LOAO", "LOCO"), "methods": ("B0", "B1"), "with_jackknife": True}
    no_p = _fr6_records(monkeypatch, inverse=(None, float("nan"), True, float("inf")), **kwargs)
    no_term = _fr6_records(
        monkeypatch, inverse=(point, 1.0, False, 0.5), score=lambda *a, **k: float("nan"), **kwargs
    )
    out = _fr6_records(monkeypatch, inverse=(point, 2.0, True, 0.5), **kwargs)
    ordinary = _fr6_records(monkeypatch, inverse=(point, 2.0, False, 0.5), **kwargs)
    for records in (no_p, no_term, out, ordinary):
        assert len(records) == 4
        for record in records:
            assert set(record) == _FR6_KEYS
            assert all(type(record[key]) is bool for key in _FR6_BOOLEANS)
            assert record["deciding"] is (record["method"] == "B1" and record["scheme"] == "LOAO")
            if not record["deciding"]:
                assert record["category"] == ""
            assert np.isnan(record["sum_d2"]) and np.isnan(record["sum_v"])

    def deciding(records: list[dict[str, object]]) -> dict[str, object]:
        return next(record for record in records if record["deciding"])

    row = deciding(no_p)
    assert (row["category"], row["reason"]) == ("held_for_author", "no_lattice_point")
    assert row["no_p"] and row["out_of_range"] and not row["adverse_valid"]
    assert np.isnan(row["r_tilde"]) and np.isnan(row["r0"]) and np.isnan(row["jackknife_lo"])
    assert all(record["reason"] == "no_lattice_point" for record in no_p)

    row = deciding(no_term)
    assert (row["category"], row["reason"]) == ("held_for_author", "no_test_term")
    assert not row["no_p"] and np.isnan(row["r_tilde"]) and row["r0"] == 1.0
    assert np.isnan(row["jackknife_hi"]) and not row["adverse_valid"]

    row = deciding(out)
    assert (row["category"], row["reason"]) == ("held_for_author", "out_of_range")
    assert row["r_tilde"] == 1.0 and row["r_raw"] == 2.0 and row["out_of_range"]
    assert np.isnan(row["jackknife_lo"]) and not row["sufficient"]
    assert all(record["reason"] == "out_of_range" for record in out)

    row = deciding(ordinary)
    lo, hi, se = _fr6_hand_interval("B1")
    assert row["jackknife_lo"] == pytest.approx(lo) and row["jackknife_hi"] == pytest.approx(hi)
    assert row["jackknife_se"] == pytest.approx(se) and row["reason"] == ""
    assert row["category"] == "Plan A is sufficient" and row["sufficient"]

    # One frame of all four outcomes must be writable: every boolean column stays boolean.
    from lgi.tables import write_tsv

    frame = pd.DataFrame([deciding(no_p), deciding(no_term), deciding(out), deciding(ordinary)])
    frame["p_star"] = frame["p_star"].astype(str)
    write_tsv(frame, tmp_path / "records.tsv")


def test_run_dataset_jackknifes_every_method_and_categorizes_b1_loao_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR6.1(b)/F4, §4.4 and §4.5: intervals for B0 and B1g; a category only on B1 LOAO."""
    records = _fr6_records(
        monkeypatch,
        inverse=((0.0, 0.0, 0.0), 1.0, False, 0.5),
        schemes=("LOAO", "LOCO"),
        methods=("B0", "B1", "B1g"),
        with_jackknife=True,
    )
    assert [record["deciding"] for record in records] == [False, False, True, False, False, False]
    for record in records:
        lo, hi, se = _fr6_hand_interval(str(record["method"]))
        assert record["jackknife_lo"] == pytest.approx(lo)
        assert record["jackknife_hi"] == pytest.approx(hi)
        assert record["jackknife_se"] == pytest.approx(se)
        if not record["deciding"]:
            assert record["category"] == "" and not record["sufficient"]
    # B0's hand numbers: variance 0.5 * 0.18 + 0.5 * 0.02 = 0.10.
    assert records[0]["jackknife_se"] == pytest.approx(0.1**0.5)
    without = _fr6_records(
        monkeypatch, inverse=((0.0, 0.0, 0.0), 1.0, False, 0.5), schemes=("LOAO",), methods=("B1",)
    )
    assert np.isnan(without[0]["jackknife_lo"])
    assert without[0]["category"] == "Insufficient evidence"


def test_run_dataset_out_of_range_jackknife_is_opt_in_and_never_decides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR6.1(b)/D30 = A2: the driver may ask for the interval out of range; it stays held."""
    kwargs = {"schemes": ("LOAO",), "methods": ("B1",), "with_jackknife": True}
    inverse = ((0.0, 0.0, 0.0), 1.0, True, 0.5)
    default = _fr6_records(monkeypatch, inverse=inverse, **kwargs)
    asked = _fr6_records(monkeypatch, inverse=inverse, jackknife_when_out_of_range=True, **kwargs)
    lo, hi, _ = _fr6_hand_interval("B1")
    assert np.isnan(default[0]["jackknife_lo"])
    assert asked[0]["jackknife_lo"] == pytest.approx(lo) and asked[0][
        "jackknife_hi"
    ] == pytest.approx(hi)
    for record in (default[0], asked[0]):
        assert (record["category"], record["reason"]) == ("held_for_author", "out_of_range")
        assert not record["sufficient"] and not record["clearly_insufficient"]


def test_run_scenario_reports_the_held_share_with_its_bounds() -> None:
    """FR6.1(c)/F7, §5.3: envelope exits and no-p* count; the three rates are unchanged."""
    from scipy.stats import beta

    records = [
        {"sufficient": False, "clearly_insufficient": False, "r_tilde": 3.0, "out_of_range": True},
        {"sufficient": False, "clearly_insufficient": False, "r_tilde": np.nan, "no_p": True},
        {"sufficient": True, "clearly_insufficient": False, "r_tilde": 1.0, "out_of_range": False},
        {"sufficient": False, "clearly_insufficient": False, "r_tilde": 1.2, "no_p": False},
    ]
    row = run_scenario(records, scenario="null", segment="cl").iloc[0]
    assert row["n"] == 4 and row["n_no_p"] == 1 and row["n_out_of_range"] == 2
    assert row["out_of_range_share"] == pytest.approx(0.5)
    # One-sided Clopper–Pearson bounds at CP_LEVEL = 0.95 for 2 of 4.
    assert row["out_of_range_lower"] == pytest.approx(beta.ppf(0.05, 2, 3))
    assert row["out_of_range_upper"] == pytest.approx(beta.ppf(0.95, 3, 2))
    assert row["p_sufficient"] == pytest.approx(0.25)
    assert row["p_insufficient_evidence"] == pytest.approx(0.75)
    assert row["p_clearly_insufficient"] == pytest.approx(0.0)


def test_reported_group_noise_scales_each_window_by_its_own_variance() -> None:
    """FR6.2/F8, §5.2: one draw per founder group, scaled by each window's own V-bar."""
    from scripts.prereg0d1 import _group_noise

    variance = np.array([[1.0, 4.0], [4.0, 16.0], [9.0, 1.0]])
    groups = ["AB", "AB", "C"]
    xi = _group_noise(variance, groups, rng=np.random.default_rng(5))
    reference = np.random.default_rng(5)
    z_ab = reference.normal(0.0, 1.0, size=2)
    z_c = reference.normal(0.0, 1.0, size=2)
    np.testing.assert_allclose(xi[0], np.sqrt(variance[0]) * z_ab)
    np.testing.assert_allclose(xi[1], np.sqrt(variance[1]) * z_ab)
    np.testing.assert_allclose(xi[2], np.sqrt(variance[2]) * z_c)
    # The two AB windows share the draw and differ by their own scale (2x here).
    np.testing.assert_allclose(xi[1], 2.0 * xi[0])


def test_bootstrap_null_table_counts_the_computed_datasets() -> None:
    """FR6.2/T2: coverage is over the computed datasets, and their number is written."""
    from scripts.prereg0d1 import _bootstrap_null_table

    rows = [
        {
            "segment": "cl",
            "statistic": "R_tilde",
            "dataset_index": 0,
            "mean_lo": 0.8,
            "mean_hi": 1.2,
            "coverage": 1.0,
            "discarded": 1,
            "computed": True,
        },
        {
            "segment": "cl",
            "statistic": "R_tilde",
            "dataset_index": 1,
            "mean_lo": 1.1,
            "mean_hi": 1.3,
            "coverage": 0.0,
            "discarded": 0,
            "computed": True,
        },
        {
            "segment": "cl",
            "statistic": "R_tilde",
            "dataset_index": 2,
            "mean_lo": np.nan,
            "mean_hi": np.nan,
            "coverage": np.nan,
            "discarded": 5,
            "computed": False,
        },
    ]
    table = _bootstrap_null_table(rows)
    row = table.iloc[0]
    assert (row["n"], row["n_computed"], row["discarded"]) == (3, 2, 6)
    assert row["coverage"] == pytest.approx(0.5)
    assert row["mean_lo"] == pytest.approx(0.95)
