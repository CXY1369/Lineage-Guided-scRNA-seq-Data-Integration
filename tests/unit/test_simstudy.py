"""Test the one-replicate simulation-study harness and summaries."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from lgi import landmarks, simstudy, simulate
from lgi.errors import EstimationError
from lgi.landmarks import BootstrapResult
from lgi.simstudy import (
    CONFIGS,
    REPLICATE_COLUMNS,
    Scenario,
    analyze_replicate,
    prior_interval,
    run_replicate,
    simulate_replicate,
    summarize,
    windows,
)


def _base(**changes: Any) -> Scenario:
    """Build the fixed S-test base scenario with selected replacements."""
    values = {
        "name": "test",
        "n_genes": 50,
        "segment_length": 30.0,
        "divergence_deg": 30.0,
        "curvature": 0.0,
        "n_units": 4,
        "window_width": 0.3,
        "drop_prob": 0.0,
        "platform": "gaussian",
        "affine_log_sd": 0.7,
        "counts_sigma": 0.2,
        "depth_median": 50000.0,
        "depth_log_sd": 0.775,
        "dispersion": 0.079,
        "zero_inflation": 0.0,
        "bias_magnitude": 0.0,
        "bias_gene_fraction": 0.0,
        "corruption": "none",
        "corruption_prob": 0.0,
        "prior_shift": 0.0,
        "prior_width_scale": 1.0,
        "prior_speed_ratio": 1.0,
    }
    values.update(changes)
    return Scenario(**values)


def _numeric_equal(first: pd.DataFrame, second: pd.DataFrame) -> None:
    """Compare numeric replicate columns with the TSV precision tolerance."""
    for column in (column for column in REPLICATE_COLUMNS if column in first and column in second):
        if column in {
            "scenario",
            "variant",
            "metric",
            "target",
            "reason",
            "boot_failures",
            "post_reason",
        }:
            assert first[column].tolist() == second[column].tolist()
        else:
            np.testing.assert_allclose(
                first[column].to_numpy(),
                second[column].to_numpy(),
                rtol=1e-9,
                atol=0,
                equal_nan=True,
            )


class RecordingGenerator(np.random.Generator):
    """Record outermost generator methods for the simulator draw-order test."""

    def __init__(self, seed: int) -> None:
        super().__init__(np.random.PCG64(seed))
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any], Any]] = []
        self._depth = 0

    def _invoke(self, name: str, method: Any, *args: Any, **kwargs: Any) -> Any:
        self._depth += 1
        try:
            result = method(*args, **kwargs)
        finally:
            self._depth -= 1
        if self._depth == 0:
            self.calls.append((name, args, kwargs, result))
        return result

    def standard_normal(self, *args: Any, **kwargs: Any) -> Any:
        """Record a standard-normal draw."""
        return self._invoke("standard_normal", super().standard_normal, *args, **kwargs)

    def uniform(self, *args: Any, **kwargs: Any) -> Any:
        """Record a uniform draw."""
        return self._invoke("uniform", super().uniform, *args, **kwargs)

    def random(self, *args: Any, **kwargs: Any) -> Any:
        """Record a unit-interval draw."""
        return self._invoke("random", super().random, *args, **kwargs)

    def choice(self, *args: Any, **kwargs: Any) -> Any:
        """Record a choice draw."""
        return self._invoke("choice", super().choice, *args, **kwargs)

    def gamma(self, *args: Any, **kwargs: Any) -> Any:
        """Record a gamma draw."""
        return self._invoke("gamma", super().gamma, *args, **kwargs)

    def poisson(self, *args: Any, **kwargs: Any) -> Any:
        """Record a Poisson draw."""
        return self._invoke("poisson", super().poisson, *args, **kwargs)

    def permutation(self, *args: Any, **kwargs: Any) -> Any:
        """Record a permutation draw."""
        return self._invoke("permutation", super().permutation, *args, **kwargs)


def _argument(call: tuple[str, tuple[Any, ...], dict[str, Any], Any], index: int, name: str) -> Any:
    """Read a positional or keyword argument from a recorded call."""
    return call[1][index] if index < len(call[1]) else call[2].get(name)


def test_prior_interval_matches_fixture() -> None:
    """Check shifted and scaled clipped prior intervals (S1)."""
    assert prior_interval(0.3, 0.0, 1.0) == pytest.approx((0.35, 0.65), abs=1e-12)
    assert prior_interval(0.3, 0.1, 2.0) == pytest.approx((0.3, 0.9), abs=1e-12)
    assert prior_interval(0.3, 0.4, 2.0) == pytest.approx((0.6, 1.0), abs=1e-12)
    assert prior_interval(0.0, 0.0, 1.0) == pytest.approx((0.5, 0.5), abs=1e-12)


def test_windows_matches_fixture() -> None:
    """Check the four generation sampling windows (S2)."""
    np.testing.assert_allclose(
        windows(0.3), [(7, 13), (27, 33), (47, 53), (67, 73)], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        windows(1.0), [(0, 20), (20, 40), (40, 60), (60, 80)], atol=1e-12, rtol=0
    )


def test_summarize_matches_values_and_column_order() -> None:
    """Check summary metrics, coverage MCSE, failure order, and zero-bias MCSE edge case (S3)."""
    rows = pd.DataFrame(
        {
            "scenario": ["x"] * 4,
            "variant": ["within"] * 4,
            "metric": ["noise_raw"] * 4,
            "target": ["tau_start"] * 4,
            "truth": [0.6] * 4,
            "estimate": [0.5, 0.7, np.nan, 0.4],
            "reason": ["", "", "too_few_cells", ""],
            **{
                f"{kind}_{bound}": [0.4, 0.65, np.nan, 0.1]
                if bound == "lo"
                else [0.7, 0.9, np.nan, 0.5]
                for kind in ("boot", "post", "prior")
                for bound in ("lo", "hi")
            },
        }
    )
    result = summarize(rows)

    assert list(result.columns) == [
        "scenario",
        "variant",
        "metric",
        "target",
        "n_rep",
        "n_ok",
        "failures",
        "bias",
        "bias_mcse",
        "rmse",
        "mae",
        "n_boot",
        "cover_boot",
        "cover_boot_mcse",
        "width_boot",
        "n_post",
        "cover_post",
        "cover_post_mcse",
        "width_post",
        "n_prior",
        "cover_prior",
        "cover_prior_mcse",
        "width_prior",
    ]
    row = result.iloc[0]
    assert row["n_rep"] == 4
    assert row["n_ok"] == 3
    assert row["failures"] == "too_few_cells=1"
    assert row["bias"] == pytest.approx(-0.0666666666667, abs=1e-12)
    assert row["bias_mcse"] == pytest.approx(0.08819171036881968, abs=1e-12)
    assert row["rmse"] == pytest.approx(0.14142135623730948, abs=1e-12)
    assert row["mae"] == pytest.approx(0.1333333333333, abs=1e-12)
    for kind in ("boot", "post", "prior"):
        assert row[f"n_{kind}"] == 3
        assert row[f"cover_{kind}"] == pytest.approx(1 / 3, abs=1e-12)
        assert row[f"cover_{kind}_mcse"] == pytest.approx(0.2721655269759087, abs=1e-12)
        assert row[f"width_{kind}"] == pytest.approx(0.31666666666666665, abs=1e-12)

    failure_rows = rows.copy()
    failure_rows["reason"] = ["parallel_lines", "", "too_few_cells", "parallel_lines"]
    assert summarize(failure_rows).iloc[0]["failures"] == "too_few_cells=1;parallel_lines=2"
    two_rows = rows.iloc[[0, 2]].copy()
    assert np.isnan(summarize(two_rows).iloc[0]["bias_mcse"])


def test_truth_is_exact_on_straight_trajectory() -> None:
    """Check simulator truth against phase means on a straight trajectory (S4)."""
    scenario = _base()
    for seed in range(3):
        rep = simulate_replicate(scenario, rng=np.random.default_rng(seed))
        means = {
            node: rep.obs.loc[rep.obs["node"] == node, :].index.to_numpy() for node in rep.lineage
        }
        phase_means = {
            node: float(rep.obs.loc[rep.obs["node"] == node, "phase"].mean())
            for node in rep.lineage
        }
        phi_r0 = phase_means["r0"]
        phi_r1 = phase_means["r1"]
        assert phi_r0 == phi_r1
        expected_tau_start = (1 - phase_means["r"]) / (
            (1 - phase_means["r"]) + phi_r0 * np.cos(np.deg2rad(scenario.divergence_deg))
        )
        expected_tau_end = (1 - phi_r0) / (
            (1 - phi_r0) + phase_means["r00"] * np.cos(np.deg2rad(scenario.divergence_deg))
        )
        assert rep.truth["s_oracle"] == pytest.approx(rep.truth["s"], abs=1e-12)
        assert rep.truth["tau_start"] == pytest.approx(expected_tau_start, abs=1e-12)
        assert rep.truth["tau_end"] == pytest.approx(expected_tau_end, abs=1e-12)
        assert all(index.size > 0 for index in means.values())


def test_low_noise_recovery() -> None:
    """Check all eight configurations recover low-noise truth within 0.02 (S5)."""
    scenario = _base(n_genes=20, segment_length=1000.0, n_units=20)
    for seed in range(5):
        data_rng = np.random.default_rng(seed)
        config_rngs = [np.random.default_rng(100 + index) for index in range(8)]
        rows, _ = run_replicate(
            scenario, seed, data_rng=data_rng, config_rngs=config_rngs, n_boot=20
        )
        assert not rows["reason"].astype(bool).any()
        errors = np.abs(rows["estimate"].to_numpy() - rows["truth"].to_numpy())
        assert np.nanmax(errors) < 0.02


def test_run_replicate_is_deterministic_and_configurations_are_independent() -> None:
    """Check repeatability, independent bootstrap streams, and output dtypes (S6)."""
    scenario = _base(curvature=0.2)
    first, calibration_first = run_replicate(
        scenario,
        3,
        data_rng=np.random.default_rng(7),
        config_rngs=[np.random.default_rng(8 + index) for index in range(8)],
        n_boot=10,
    )
    second, calibration_second = run_replicate(
        scenario,
        3,
        data_rng=np.random.default_rng(7),
        config_rngs=[np.random.default_rng(8 + index) for index in range(8)],
        n_boot=10,
    )
    pd.testing.assert_frame_equal(first, second)
    assert calibration_first == calibration_second
    assert tuple(first.columns) == REPLICATE_COLUMNS
    for column in (
        "scenario",
        "variant",
        "metric",
        "target",
        "reason",
        "boot_failures",
        "post_reason",
    ):
        assert str(first[column].dtype) == "object"
        assert all(isinstance(value, str) for value in first[column])
    assert str(first["replicate"].dtype) == "int64"
    assert str(first["boot_ok"].dtype) == "int64"

    rep = simulate_replicate(scenario, rng=np.random.default_rng(7))
    alone = analyze_replicate(
        rep,
        scenario,
        variant=CONFIGS[5][0],
        metric=CONFIGS[5][1],
        n_boot=10,
        rng=np.random.default_rng(13),
    )
    full_config = first.loc[
        (first["variant"] == CONFIGS[5][0]) & (first["metric"] == CONFIGS[5][1])
    ]
    _numeric_equal(full_config.reset_index(drop=True), alone.reset_index(drop=True))


def test_failed_replicate_is_recorded() -> None:
    """Check that a gene-filter failure fills all 24 rows without raising (S7)."""
    rows, _ = run_replicate(
        _base(drop_prob=1.0),
        0,
        data_rng=np.random.default_rng(7),
        config_rngs=[np.random.default_rng(8 + index) for index in range(8)],
        n_boot=5,
    )
    assert len(rows) == 24
    assert set(rows["reason"]) == {"too_few_df"}
    assert set(rows["post_reason"]) == {"estimate_failed"}
    assert set(rows["boot_ok"]) == {0}
    assert rows["truth"].isna().all()


def test_corruption_is_after_platform_and_uses_truth_node() -> None:
    """Check label corruption leaves expression and truth unchanged and swaps sister labels (S8)."""
    plain = simulate_replicate(_base(), rng=np.random.default_rng(11))
    swapped = simulate_replicate(
        _base(corruption="swap", corruption_prob=1.0), rng=np.random.default_rng(11)
    )
    np.testing.assert_array_equal(plain.X, swapped.X)
    assert plain.truth == swapped.truth
    for row in swapped.obs.itertuples():
        sister = swapped.lineage[row.node].sister
        expected = sister if sister is not None else "r"
        assert row.label == expected


def test_simulator_draw_order_and_gaussian_parameter_sizes() -> None:
    """Check the complete T2.3 draw sequence for three platform/corruption cases (S9)."""
    base = _base(n_genes=200, n_units=2)
    cases = [
        base,
        replace(
            base, platform="counts", zero_inflation=0.2, corruption="swap", corruption_prob=0.5
        ),
        replace(base, bias_magnitude=1.0, bias_gene_fraction=0.4, corruption="shuffle"),
    ]
    expected_prefix = ["standard_normal"] * 23
    snapshot_calls = []
    for generation in range(4):
        for _ in range(2):
            snapshot_calls.append("uniform")
            snapshot_calls.extend(["random"] * (2**generation))
    expected = expected_prefix + snapshot_calls + ["standard_normal"] * 4
    for case in cases:
        recording = RecordingGenerator(0)
        rep = simulate_replicate(case, rng=recording)
        names = [call[0] for call in recording.calls]
        if case.platform == "counts":
            expected_case = (
                expected_prefix
                + snapshot_calls
                + [
                    "standard_normal",
                    "standard_normal",
                    "standard_normal",
                    "gamma",
                    "poisson",
                    "random",
                    "random",
                ]
            )
        elif case.bias_magnitude > 0:
            expected_case = expected + ["choice", "choice"]
            expected_case = (
                expected_prefix
                + snapshot_calls
                + ["choice", "choice"]
                + ["standard_normal"] * 4
                + ["permutation"] * 4
            )
        else:
            expected_case = expected + []
        assert names == expected_case
        if case.platform != "counts":
            parameter_offset = 2 if case.bias_magnitude > 0 else 0
            assert all(
                _argument(
                    recording.calls[23 + len(snapshot_calls) + parameter_offset + i], 0, "size"
                )
                == 200
                for i in range(3)
            )
        if case is base:
            assert rep.reason == ""
            assert rep.calibration["n_cells"] == len(rep.obs)
            assert rep.calibration["n_genes_kept"] == 200
            for field in ("n_genes_calib", "child_median", "sister_median", "zero_fraction"):
                assert np.isnan(rep.calibration[field])


def test_scenario_validation_covers_every_rule() -> None:
    """Check all Scenario range, membership, and silently-ignored-setting rules (S10)."""
    cases = [
        {"name": ""},
        {"n_genes": 2},
        {"n_units": 0},
        {"segment_length": 0},
        {"divergence_deg": -1},
        {"divergence_deg": 90},
        {"curvature": -1},
        {"window_width": -0.1},
        {"window_width": 1.1},
        {"drop_prob": -0.1},
        {"drop_prob": 1.1},
        {"platform": "bad"},
        {"affine_log_sd": -1},
        {"counts_sigma": 0},
        {"depth_median": 0},
        {"depth_log_sd": -1},
        {"dispersion": -1},
        {"zero_inflation": -0.1},
        {"bias_magnitude": -1},
        {"bias_gene_fraction": 1.1},
        {"corruption": "bad"},
        {"corruption_prob": -0.1},
        {"prior_shift": -0.6},
        {"prior_width_scale": 0},
        {"prior_speed_ratio": 0},
        {"corruption_prob": 0.1},
        {"corruption": "shuffle", "corruption_prob": 0.1},
        {"bias_gene_fraction": 0.1},
    ]
    for changes in cases:
        with pytest.raises(ValueError):
            _base(**changes)


def test_constant_bootstrap_is_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check zero bootstrap spread produces insufficient_boot and posterior failure (S11)."""
    scenario = _base()
    rep = simulate_replicate(scenario, rng=np.random.default_rng(7))

    def fake(*args: Any, **kwargs: Any) -> BootstrapResult:
        """Return a constant successful bootstrap sample."""
        return BootstrapResult(np.full(5, 0.5), 0, {})

    monkeypatch.setattr(landmarks, "bootstrap_junction", fake)
    rows = analyze_replicate(
        rep, scenario, variant="within", metric="noise_raw", n_boot=5, rng=np.random.default_rng(8)
    )
    tau_rows = rows.iloc[:2]
    assert set(tau_rows["boot_ok"]) == {5}
    assert set(tau_rows["boot_sd"]) == {0.0}
    assert set(tau_rows["post_reason"]) == {"insufficient_boot"}
    assert tau_rows["post_mean"].isna().all()
    assert rows.iloc[2]["post_reason"] == "posterior_failed"


def test_failed_s_estimate_skips_s_intervals_and_preserves_tau(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check a failed s point estimate is recorded without calling s_interval (S12a)."""
    scenario = _base()
    rep = simulate_replicate(scenario, rng=np.random.default_rng(7))
    baseline = analyze_replicate(
        rep, scenario, variant="within", metric="noise_raw", n_boot=5, rng=np.random.default_rng(8)
    )

    def fail_segment(*args: Any, **kwargs: Any) -> float:
        """Raise the requested segment estimation error."""
        raise EstimationError("degenerate_direction", "forced segment failure")

    def fail_interval(*args: Any, **kwargs: Any) -> tuple[float, float]:
        """Fail if the implementation calls an s interval after a failed estimate."""
        raise AssertionError("s_interval must not be called")

    monkeypatch.setattr(landmarks, "segment_s", fail_segment)
    monkeypatch.setattr(landmarks, "s_interval", fail_interval)
    rows = analyze_replicate(
        rep, scenario, variant="within", metric="noise_raw", n_boot=5, rng=np.random.default_rng(8)
    )
    assert rows.iloc[2]["reason"] == "degenerate_direction"
    assert rows.iloc[2]["post_reason"] == "estimate_failed"
    assert rows.iloc[2][["prior_lo", "prior_hi", "post_lo", "post_hi"]].isna().all()
    pd.testing.assert_frame_equal(
        rows.iloc[:2].reset_index(drop=True), baseline.iloc[:2].reset_index(drop=True)
    )


def test_failed_prior_s_interval_is_recorded_and_post_interval_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check prior interval failure precedence when the posterior interval succeeds (S12b)."""
    scenario = _base()
    rep = simulate_replicate(scenario, rng=np.random.default_rng(7))
    original = landmarks.s_interval
    calls = 0

    def fail_first(*args: Any, **kwargs: Any) -> tuple[float, float]:
        """Fail the first interval call and delegate subsequent calls."""
        nonlocal calls
        calls += 1
        if calls == 1:
            raise EstimationError("degenerate_direction", "forced interval failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(landmarks, "s_interval", fail_first)
    rows = analyze_replicate(
        rep, scenario, variant="within", metric="noise_raw", n_boot=5, rng=np.random.default_rng(8)
    )
    s_row = rows.iloc[2]
    assert calls == 2
    assert s_row["prior_lo"] != s_row["prior_lo"]
    assert np.isfinite(s_row["post_lo"])
    assert np.isfinite(s_row["post_hi"])
    assert s_row["post_reason"] == "degenerate_direction"


def test_failed_tau_point_estimate_uses_estimate_failed_post_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check failed tau estimates preserve their reason and use estimate_failed (S13)."""
    scenario = _base()
    rep = simulate_replicate(scenario, rng=np.random.default_rng(7))
    baseline = analyze_replicate(
        rep, scenario, variant="within", metric="noise_raw", n_boot=5, rng=np.random.default_rng(8)
    )
    original = landmarks.estimate_junction
    calls = 0

    def fail_end(*args: Any, **kwargs: Any) -> Any:
        """Raise the requested error on the second junction estimate."""
        nonlocal calls
        calls += 1
        if calls == 2:
            raise EstimationError("too_few_cells", "forced end-junction failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(landmarks, "estimate_junction", fail_end)
    rows = analyze_replicate(
        rep, scenario, variant="within", metric="noise_raw", n_boot=5, rng=np.random.default_rng(8)
    )
    tau_end = rows.iloc[1]
    assert tau_end["reason"] == "too_few_cells"
    assert tau_end["post_reason"] == "estimate_failed"
    assert tau_end[["estimate", "post_mean", "post_lo", "post_hi"]].isna().all()
    s_row = rows.iloc[2]
    assert s_row["reason"] == "too_few_cells"
    assert s_row["post_reason"] == "estimate_failed"
    pd.testing.assert_series_equal(rows.iloc[0], baseline.iloc[0])


def test_one_child_cluster_contributes_one_child_pair() -> None:
    """Check calibration counts each clustered child independently (S14)."""
    scenario = _base(n_genes=3)
    lineage = simulate.binary_lineage([20.0] * 4)
    nodes = ["r"] * 3 + ["r0"] * 3 + ["r00"] * 3 + ["r01"] * 2
    obs = pd.DataFrame({"label": nodes})
    center = np.asarray([0.0] * 3 + [10.0] * 3 + [25.0] * 3 + [30.0] * 2)
    error = np.asarray([-1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -0.5, 0.5])
    X_all = np.column_stack((center + error, center + 2 * error, center - error))
    calibration = simstudy._simulation_calibration(scenario, lineage, obs, X_all, 3, None)

    assert calibration["n_genes_calib"] == 3
    assert calibration["child_median"] == pytest.approx(18.69434804797685, abs=1e-12)
    assert np.isnan(calibration["sister_median"])
    assert np.isnan(calibration["zero_fraction"])
