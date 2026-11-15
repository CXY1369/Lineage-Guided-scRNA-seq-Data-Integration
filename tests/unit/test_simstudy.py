"""Test the one-replicate simulation-study harness and summaries."""

from __future__ import annotations

import inspect
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from lgi import landmarks, progress, simstudy, simulate, subspace
from lgi.errors import EstimationError
from lgi.landmarks import BootstrapResult, SegmentBootstrap
from lgi.simstudy import (
    CONFIGS,
    INTERVAL_KINDS,
    PAIR_COLUMNS,
    REPLICATE_COLUMNS,
    TARGETS,
    PairScenario,
    Scenario,
    analysis_prior_interval,
    analyze_replicate,
    prior_interval,
    run_pair_replicate,
    run_replicate,
    simulate_replicate,
    summarize,
    windows,
)
from lgi.subspace import Basis
from lgi.vgates import fisher_lower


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
        "window_centre_spread": 0.0,
        "counts_base": "normal",
        "boot_method": "pooled_sd",
        "min_boot_ok": 2,
        "s_interval": "tau_only",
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
            "space",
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
            "space": ["full"] * 4,
            "target": ["tau_start"] * 4,
            "truth": [0.6] * 4,
            "truth_pop": [0.6] * 4,
            "k": [np.nan] * 4,
            "estimate": [0.5, 0.7, np.nan, 0.4],
            "boot_scale": [0.1, 0.1, np.nan, 0.1],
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
        "space",
        "target",
        "n_rep",
        "n_ok",
        "failures",
        "bias",
        "bias_mcse",
        "rmse",
        "mae",
        "mae_median",
        "info_spearman",
        "info_slope",
        "k_median",
        "scale_ratio",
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
        "cover_boot_pop",
        "cover_boot_pop_mcse",
        "cover_post_pop",
        "cover_post_pop_mcse",
        "cover_prior_pop",
        "cover_prior_pop_mcse",
        "info_spearman_pop",
        "info_lower_pop",
        "cover_boot_pop_all",
        "cover_post_pop_all",
        "cover_prior_pop_all",
    ]
    row = result.iloc[0]
    assert row["n_rep"] == 4
    assert row["n_ok"] == 3
    assert row["failures"] == "too_few_cells=1"
    assert row["bias"] == pytest.approx(-0.0666666666667, abs=1e-12)
    assert row["bias_mcse"] == pytest.approx(0.08819171036881968, abs=1e-12)
    assert row["rmse"] == pytest.approx(0.14142135623730948, abs=1e-12)
    assert row["mae"] == pytest.approx(0.1333333333333, abs=1e-12)
    assert row["mae_median"] == pytest.approx(0.1, abs=1e-12)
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
        config_rngs = [np.random.default_rng(100 + index) for index in range(20)]
        rows, _ = run_replicate(
            scenario,
            seed,
            data_rng=data_rng,
            config_ids=range(20),
            config_rngs=config_rngs,
            n_boot=20,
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
        config_ids=range(20),
        config_rngs=[np.random.default_rng(8 + index) for index in range(20)],
        n_boot=10,
    )
    second, calibration_second = run_replicate(
        scenario,
        3,
        data_rng=np.random.default_rng(7),
        config_ids=range(20),
        config_rngs=[np.random.default_rng(8 + index) for index in range(20)],
        n_boot=10,
    )
    pd.testing.assert_frame_equal(first, second)
    assert calibration_first == calibration_second
    assert tuple(first.columns) == REPLICATE_COLUMNS
    for column in (
        "scenario",
        "variant",
        "metric",
        "space",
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
        space=CONFIGS[5][2],
        n_boot=10,
        rng=np.random.default_rng(13),
    )
    full_config = first.loc[
        (first["variant"] == CONFIGS[5][0])
        & (first["metric"] == CONFIGS[5][1])
        & (first["space"] == CONFIGS[5][2])
    ]
    _numeric_equal(full_config.reset_index(drop=True), alone.reset_index(drop=True))


def test_failed_replicate_is_recorded() -> None:
    """Check that a gene-filter failure fills all 24 rows without raising (S7)."""
    rows, _ = run_replicate(
        _base(drop_prob=1.0),
        0,
        data_rng=np.random.default_rng(7),
        config_ids=range(20),
        config_rngs=[np.random.default_rng(8 + index) for index in range(20)],
        n_boot=5,
    )
    assert len(rows) == 60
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
        replace(
            base,
            platform="counts",
            counts_base="cole",
            zero_inflation=0.2,
            corruption="swap",
            corruption_prob=0.5,
        ),
        replace(base, window_centre_spread=0.2),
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
        rep = simulate_replicate(
            case,
            rng=recording,
            base_log_expr=np.linspace(-9, -5, 200) if case.counts_base == "cole" else None,
        )
        names = [call[0] for call in recording.calls]
        centre_offset = 1 if case.window_centre_spread > 0 else 0
        if case.platform == "counts":
            base_count = 2 if case.counts_base == "cole" else 3
            expected_case = (
                expected_prefix
                + snapshot_calls
                + ["standard_normal"] * base_count
                + ["gamma", "poisson", "random", "random"]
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
        if case.window_centre_spread > 0:
            expected_case = ["uniform"] + expected_case
        assert names == expected_case
        if case.platform != "counts":
            parameter_offset = centre_offset + (2 if case.bias_magnitude > 0 else 0)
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
        if case.window_centre_spread > 0:
            expected_centres = 0.5 + np.random.default_rng(0).uniform(-0.2, 0.2, size=4)
            np.testing.assert_array_equal(
                [rep.calibration[f"centre_g{i}"] for i in range(4)], expected_centres
            )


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
        {"window_centre_spread": -0.1},
        {"window_centre_spread": 0.4},
        {"counts_base": "bad"},
        {"counts_base": "cole"},
        {"boot_method": "bad"},
        {"corruption_prob": 0.1},
        {"corruption": "shuffle", "corruption_prob": 0.1},
        {"bias_gene_fraction": 0.1},
    ]
    for changes in cases:
        with pytest.raises(ValueError):
            _base(**changes)
    rep = simulate_replicate(_base(), rng=np.random.default_rng(7))
    with pytest.raises(ValueError):
        analyze_replicate(
            rep,
            _base(),
            variant="within",
            metric="euclid",
            space="snr5",
            n_boot=1,
            rng=np.random.default_rng(8),
        )


def test_scenario_validates_bootstrap_minimum_and_s_interval() -> None:
    """Check the new bootstrap minimum and s-interval choices (S28)."""
    for changes in (
        {"min_boot_ok": 1},
        {"min_boot_ok": 2.5},
        {"min_boot_ok": True},
        {"s_interval": "x"},
    ):
        with pytest.raises(ValueError):
            _base(**changes)


def test_bootstrap_values_respects_requested_minimum() -> None:
    """Check bootstrap statistics are withheld below the requested minimum (S29)."""
    below = simstudy._bootstrap_values(np.arange(49, dtype=np.float64), {}, 50)
    assert below[0] == 49
    assert all(np.isnan(value) for value in below[2:])
    above = simstudy._bootstrap_values(np.arange(50, dtype=np.float64), {}, 50)
    assert above[0] == 50
    assert all(np.isfinite(value) for value in above[2:])


def test_boot_geometry_minimum_controls_s_posterior(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check s posterior gating uses both bootstrap success and geometry counts (S29b/S37)."""
    base = _base(n_genes=20, segment_length=1000.0, n_units=20)
    rep = simulate_replicate(base, rng=np.random.default_rng(7))
    counts = {"tau": 49, "s": 49}

    def fake_junction(*args: Any, **kwargs: Any) -> BootstrapResult:
        """Return a controlled tau bootstrap vector."""
        return BootstrapResult(np.linspace(0.4, 0.6, counts["tau"]), 0, {})

    def fake_segment(*args: Any, **kwargs: Any) -> SegmentBootstrap:
        """Return a controlled segment bootstrap vector."""
        return SegmentBootstrap(
            np.linspace(0.3, 0.7, counts["s"]),
            np.linspace(0.4, 0.6, counts["s"]),
            np.linspace(0.4, 0.6, counts["s"]),
            0,
            {},
        )

    monkeypatch.setattr(landmarks, "bootstrap_junction", fake_junction)
    monkeypatch.setattr(landmarks, "bootstrap_segment_s", fake_segment)
    interval_used = 49

    def fake_interval(*args: Any, **kwargs: Any) -> tuple[float, float, int]:
        """Return a controlled number of usable geometries."""
        return 0.1, 0.2, interval_used

    scenario = replace(base, min_boot_ok=50, s_interval="boot_geometry")
    monkeypatch.setattr(landmarks, "s_interval_resampled", fake_interval)
    rows = analyze_replicate(
        rep,
        scenario,
        variant="within",
        metric="noise_raw",
        space="full",
        n_boot=100,
        rng=np.random.default_rng(8),
    )
    assert rows.iloc[2]["post_reason"] == "insufficient_boot"
    assert rows.iloc[2][["prior_lo", "prior_hi", "post_lo", "post_hi"]].isna().all()

    counts["tau"] = 50
    counts["s"] = 49
    interval_used = 50
    rows = analyze_replicate(
        rep,
        scenario,
        variant="within",
        metric="noise_raw",
        space="full",
        n_boot=100,
        rng=np.random.default_rng(8),
    )
    assert np.isnan(rows.iloc[2]["n_geometry"])
    assert rows.iloc[2]["post_reason"] == "insufficient_boot"
    assert rows.iloc[2][["prior_lo", "prior_hi", "post_lo", "post_hi"]].isna().all()
    counts["s"] = 50
    interval_used = 50
    rows = analyze_replicate(
        rep,
        scenario,
        variant="within",
        metric="noise_raw",
        space="full",
        n_boot=100,
        rng=np.random.default_rng(8),
    )
    assert rows.iloc[2]["n_geometry"] == 50
    assert rows.iloc[2]["post_reason"] == ""
    assert rows.iloc[2][["prior_lo", "prior_hi", "post_lo", "post_hi"]].notna().all()


def test_run_replicate_selects_config_ids_and_validates_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check selected configuration order, generator pairing, and validation (S30)."""
    scenario = _base(n_genes=20, segment_length=1000.0, n_units=20)
    original = simstudy.analyze_replicate
    seen: list[Any] = []

    def spy(*args: Any, **kwargs: Any) -> pd.DataFrame:
        """Record the selected configuration's generator."""
        seen.append((kwargs["variant"], kwargs["metric"], kwargs["space"], kwargs["rng"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(simstudy, "analyze_replicate", spy)
    generators = [np.random.default_rng(1), np.random.default_rng(2)]
    rows, _ = run_replicate(
        scenario,
        0,
        data_rng=np.random.default_rng(3),
        config_ids=(10, 8),
        config_rngs=generators,
        n_boot=1,
    )
    assert len(rows) == 6
    assert tuple(rows.loc[::3, "space"]) == (CONFIGS[10][2], CONFIGS[8][2])
    assert seen[0][3] is generators[0]
    assert seen[1][3] is generators[1]
    for bad_ids, bad_generators in (
        ((10, 10), generators),
        ((24,), [generators[0]]),
        ((10, 8), None),
    ):
        with pytest.raises(ValueError):
            run_replicate(
                scenario,
                0,
                data_rng=np.random.default_rng(3),
                config_ids=bad_ids,
                config_rngs=bad_generators,
                n_boot=1,
            )
    with pytest.raises(ValueError):
        run_replicate(
            scenario,
            0,
            data_rng=np.random.default_rng(3),
            config_ids=(10, 8),
            config_rngs=[generators[0]],
            n_boot=1,
        )


def test_s_interval_n_used_controls_geometry_posterior(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check n_geometry is retained and independently gates the s posterior (S37)."""
    base = _base(n_genes=20, segment_length=1000.0, n_units=20)
    scenario = replace(base, min_boot_ok=50, s_interval="boot_geometry")
    rep = simulate_replicate(base, rng=np.random.default_rng(7))
    values = np.linspace(0.3, 0.7, 100)
    monkeypatch.setattr(
        landmarks, "bootstrap_junction", lambda *args, **kwargs: BootstrapResult(values, 0, {})
    )
    monkeypatch.setattr(
        landmarks,
        "bootstrap_segment_s",
        lambda *args, **kwargs: SegmentBootstrap(values, values, values, 0, {}),
    )
    used = 49

    def fake_interval(*args: Any, **kwargs: Any) -> tuple[float, float, int]:
        """Return a finite interval with the controlled geometry count."""
        return 0.1, 0.2, used

    monkeypatch.setattr(landmarks, "s_interval_resampled", fake_interval)
    rows = analyze_replicate(
        rep,
        scenario,
        variant="within",
        metric="noise_raw",
        space="full",
        n_boot=100,
        rng=np.random.default_rng(8),
    )
    assert rows.iloc[2]["n_geometry"] == 49
    assert rows.iloc[2]["post_reason"] == "insufficient_boot"
    assert rows.iloc[2][["prior_lo", "prior_hi", "post_lo", "post_hi"]].isna().all()
    used = 50
    rows = analyze_replicate(
        rep,
        scenario,
        variant="within",
        metric="noise_raw",
        space="full",
        n_boot=100,
        rng=np.random.default_rng(8),
    )
    assert rows.iloc[2]["n_geometry"] == 50
    assert rows.iloc[2]["post_reason"] == ""
    assert rows.iloc[2][["prior_lo", "prior_hi", "post_lo", "post_hi"]].notna().all()


def test_s_interval_geometry_counts_are_tracked_per_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check distinct prior and posterior geometry counts (S38, R2)."""
    base = _base(n_genes=20, segment_length=1000.0, n_units=20)
    scenario = replace(base, min_boot_ok=50, s_interval="boot_geometry")
    rep = simulate_replicate(base, rng=np.random.default_rng(7))
    values = np.linspace(0.3, 0.7, 100)
    monkeypatch.setattr(
        landmarks,
        "bootstrap_junction",
        lambda *args, **kwargs: BootstrapResult(values, 0, {}),
    )
    monkeypatch.setattr(
        landmarks,
        "bootstrap_segment_s",
        lambda *args, **kwargs: SegmentBootstrap(values, values, values, 0, {}),
    )
    counts = iter((50, 49))

    def fake_interval(*args: Any, **kwargs: Any) -> tuple[float, float, int]:
        """Return a different geometry count for each s interval call."""
        return 0.1, 0.2, next(counts)

    monkeypatch.setattr(landmarks, "s_interval_resampled", fake_interval)
    rows = analyze_replicate(
        rep,
        scenario,
        variant="within",
        metric="noise_raw",
        space="full",
        n_boot=100,
        rng=np.random.default_rng(8),
    )
    assert rows.iloc[2][["prior_lo", "prior_hi"]].notna().all()
    assert rows.iloc[2][["post_lo", "post_hi"]].isna().all()
    assert rows.iloc[2]["n_geometry"] == 49
    assert rows.iloc[2]["post_reason"] == "insufficient_boot"

    counts = iter((49, 50))
    rows = analyze_replicate(
        rep,
        scenario,
        variant="within",
        metric="noise_raw",
        space="full",
        n_boot=100,
        rng=np.random.default_rng(8),
    )
    assert rows.iloc[2][["prior_lo", "prior_hi"]].isna().all()
    assert rows.iloc[2][["post_lo", "post_hi"]].notna().all()
    assert rows.iloc[2]["n_geometry"] == 50
    assert rows.iloc[2]["post_reason"] == "insufficient_boot"


def test_prior_shift_changes_only_prior_dependent_streams() -> None:
    """Check paired prior-free columns stay identical under a prior shift (S39, J1)."""
    scenario = _base(n_genes=20, segment_length=1000.0, n_units=20)
    shifted = replace(scenario, prior_shift=0.1)
    config_ids = (8, 10)
    first, _ = run_replicate(
        scenario,
        0,
        data_rng=np.random.default_rng([0, 0, 0, 7]),
        config_ids=config_ids,
        config_rngs=[np.random.default_rng([0, 0, 1 + c, 7]) for c in config_ids],
        n_boot=2,
    )
    second, _ = run_replicate(
        shifted,
        0,
        data_rng=np.random.default_rng([0, 0, 0, 7]),
        config_ids=config_ids,
        config_rngs=[np.random.default_rng([0, 0, 1 + c, 7]) for c in config_ids],
        n_boot=2,
    )
    prior_free = [
        "truth",
        "truth_pop",
        "oracle",
        "estimate",
        "reason",
        "k",
        "boot_ok",
        "boot_failures",
        "boot_sd",
        "boot_scale",
        "boot_lo",
        "boot_hi",
    ]
    _numeric_equal(first[prior_free], second[prior_free])

    pair = PairScenario("pair", scenario, shifted, 0.1)
    copy = PairScenario("pair", scenario, replace(shifted, prior_shift=0.2), 0.1)
    first_pair = run_pair_replicate(
        pair,
        0,
        data_rng=np.random.default_rng([0, 0, 0, 7]),
        config_ids=config_ids,
        config_rngs_a=[np.random.default_rng([0, 0, 1 + c, 7]) for c in config_ids],
        config_rngs_b=[np.random.default_rng([0, 0, 1001 + c, 7]) for c in config_ids],
        n_boot=2,
    )
    second_pair = run_pair_replicate(
        copy,
        0,
        data_rng=np.random.default_rng([0, 0, 0, 7]),
        config_ids=config_ids,
        config_rngs_a=[np.random.default_rng([0, 0, 1 + c, 7]) for c in config_ids],
        config_rngs_b=[np.random.default_rng([0, 0, 1001 + c, 7]) for c in config_ids],
        n_boot=2,
    )
    _numeric_equal(
        first_pair.loc[first_pair["dataset"] == "A"],
        second_pair.loc[second_pair["dataset"] == "A"],
    )
    _numeric_equal(
        first_pair.loc[first_pair["dataset"] == "B", prior_free],
        second_pair.loc[second_pair["dataset"] == "B", prior_free],
    )


def test_analyze_replicate_accepts_only_configured_metric_spaces() -> None:
    """Check the four V5 configurations and triple validation (S31)."""
    scenario = _base(n_genes=20, segment_length=1000.0, n_units=20)
    rep = simulate_replicate(scenario, rng=np.random.default_rng(7))
    for config_id in (20, 23):
        variant, metric, space = CONFIGS[config_id]
        rows = analyze_replicate(
            rep,
            scenario,
            variant=variant,
            metric=metric,
            space=space,
            n_boot=1,
            rng=np.random.default_rng(8),
        )
        assert len(rows) == 3
    with pytest.raises(ValueError, match="configuration"):
        analyze_replicate(
            rep,
            scenario,
            variant="within",
            metric="euclid",
            space="snr5",
            n_boot=1,
            rng=np.random.default_rng(8),
        )


def test_boot_geometry_calls_resampled_intervals_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check full and subspace geometry calls and the tau-only fallback (S32)."""
    base = _base(n_genes=20, segment_length=1000.0, n_units=20)
    rep = simulate_replicate(base, rng=np.random.default_rng(7))
    original = landmarks.s_interval_resampled
    calls: list[tuple[tuple[landmarks.SegmentGeometry, ...], Any, Any]] = []

    def spy(geometries: Any, start_post: Any, end_post: Any) -> tuple[float, float, int]:
        """Record geometry calls and delegate."""
        calls.append((geometries, start_post, end_post))
        return original(geometries, start_post, end_post)

    monkeypatch.setattr(landmarks, "s_interval_resampled", spy)
    scenario = replace(base, s_interval="boot_geometry")
    for space in ("full", "fixed4"):
        calls.clear()
        rows = analyze_replicate(
            rep,
            scenario,
            variant="within",
            metric="noise_shrink",
            space=space,
            n_boot=3,
            rng=np.random.default_rng(8),
        )
        assert len(calls) == 2
        assert calls[0][1] is calls[0][2]
        assert calls[1][0] is calls[0][0]
        for posterior, row in ((calls[1][1], rows.iloc[0]), (calls[1][2], rows.iloc[1])):
            assert posterior.q025 == pytest.approx(row["post_lo"], abs=1e-12)
            assert posterior.q975 == pytest.approx(row["post_hi"], abs=1e-12)
        assert calls[0][1].q025 == pytest.approx(rows.iloc[0]["prior_lo"], abs=1e-12)
        assert calls[0][1].q975 == pytest.approx(rows.iloc[0]["prior_hi"], abs=1e-12)
        expected_prior = original(*calls[0])
        expected_post = original(*calls[1])
        assert rows.iloc[2]["prior_lo"] == pytest.approx(expected_prior[0], abs=1e-12)
        assert rows.iloc[2]["prior_hi"] == pytest.approx(expected_prior[1], abs=1e-12)
        assert rows.iloc[2]["post_lo"] == pytest.approx(expected_post[0], abs=1e-12)
        assert rows.iloc[2]["post_hi"] == pytest.approx(expected_post[1], abs=1e-12)
        assert rows.iloc[2]["n_geometry"] == expected_post[2]
    calls.clear()
    tau_only = analyze_replicate(
        rep,
        base,
        variant="within",
        metric="noise_shrink",
        space="full",
        n_boot=3,
        rng=np.random.default_rng(8),
    )
    assert len(calls) == 0
    assert np.isnan(tau_only.iloc[2]["n_geometry"])


def test_subspace_bootstrap_collects_geometry_in_bootstrap_basis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check stored subspace geometry uses the resampled basis and query (S33)."""
    scenario = _base(n_genes=20, segment_length=1000.0, n_units=20)
    rep = simulate_replicate(scenario, rng=np.random.default_rng(7))
    original = landmarks.resample_units
    captured: list[list[np.ndarray]] = []

    def duplicate_r0(
        unit_arrays: list[np.ndarray], *, rng: np.random.Generator, strata: object = None
    ) -> list[np.ndarray]:
        """Duplicate one local r0 position and drop another."""
        result = original(unit_arrays, rng=rng, strata=strata)
        result[1] = result[1].copy()
        result[1][0] = result[1][1]
        captured.append([index.copy() for index in result])
        return result

    monkeypatch.setattr(landmarks, "resample_units", duplicate_r0)
    analyze_replicate(
        rep,
        scenario,
        variant="within",
        metric="noise_shrink",
        space="fixed4",
        n_boot=1,
        rng=np.random.default_rng(8),
    )
    estimate = progress.metric_variance(rep.X, rep.obs["label"].to_numpy(), "noise", shrink=True)
    Z = progress.whiten(rep.X, estimate.var)
    labels = rep.obs["label"].to_numpy()
    nodes = list(rep.lineage)
    node_rows = [np.flatnonzero(labels == node) for node in nodes]
    rows_b = np.concatenate(
        [node_rows[index][positions] for index, positions in enumerate(captured[0])]
    )
    Zb = Z[rows_b]
    labels_b = labels[rows_b]
    basis_b = subspace.centroid_basis(Zb, labels_b, nodes, rule="fixed", value=4)
    expected_query = (Zb[labels_b == "r0"] @ basis_b.V).mean(axis=0)
    point_basis = subspace.centroid_basis(Z, labels, nodes, rule="fixed", value=4)
    point_query = (Z[labels == "r0"] @ point_basis.V).mean(axis=0)
    assert np.linalg.norm(expected_query - point_query) > 1e-6

    # The tau-only path does not expose the interval call, so request geometry mode
    # only after the point check; the stored geometry is the same bootstrap object.
    scenario = replace(scenario, s_interval="boot_geometry", min_boot_ok=2)
    captured_geometry: list[tuple[landmarks.SegmentGeometry, ...]] = []

    def capture_interval(
        geometries: tuple[landmarks.SegmentGeometry, ...], *args: Any
    ) -> tuple[float, float, int]:
        """Capture the stored geometry without changing the interval result."""
        captured_geometry.append(geometries)
        return 0.1, 0.2, len(geometries)

    monkeypatch.setattr(landmarks, "s_interval_resampled", capture_interval)
    analyze_replicate(
        rep,
        scenario,
        variant="within",
        metric="noise_shrink",
        space="fixed4",
        n_boot=2,
        rng=np.random.default_rng(8),
    )
    assert len(captured_geometry) == 2
    np.testing.assert_allclose(captured_geometry[0][0].query, expected_query, rtol=1e-12, atol=0)


def test_simulate_pair_shares_trajectory_and_draws_centres_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check paired sampling shares biology but keeps independent datasets (S34/S34b)."""
    scenario = _base(n_genes=20, segment_length=1000.0, n_units=20, window_centre_spread=0.1)
    b_scenario = replace(scenario, name="test_b", window_centre_spread=0.05, prior_shift=0.1)
    pair = PairScenario("pair", scenario, b_scenario, 0.1)
    trajectory_calls: list[Any] = []
    dataset_calls: list[tuple[np.ndarray, Any]] = []
    original_trajectory = simulate.simulate_trajectory
    original_dataset = simstudy._simulate_dataset

    def trajectory_spy(*args: Any, **kwargs: Any) -> Any:
        """Record the one trajectory call."""
        result = original_trajectory(*args, **kwargs)
        trajectory_calls.append(result)
        return result

    def dataset_spy(*args: Any, **kwargs: Any) -> Any:
        """Record centres and the shared trajectory."""
        dataset_calls.append((args[3].copy(), args[2], args[0]))
        return original_dataset(*args, **kwargs)

    monkeypatch.setattr(simulate, "simulate_trajectory", trajectory_spy)
    monkeypatch.setattr(simstudy, "_simulate_dataset", dataset_spy)
    first, second = simstudy.simulate_pair(pair, rng=np.random.default_rng(13))
    assert len(trajectory_calls) == 1
    assert first.lineage is second.lineage
    assert len(dataset_calls) == 2
    assert dataset_calls[0][1] is dataset_calls[1][1]
    assert dataset_calls[0][2] is scenario
    assert dataset_calls[1][2] is b_scenario
    assert all(0.4 <= first.calibration[f"centre_g{i}"] <= 0.6 for i in range(4))
    assert all(0.55 <= second.calibration[f"centre_g{i}"] <= 0.65 for i in range(4))
    assert not np.array_equal(first.X, second.X)

    rng = np.random.default_rng(13)
    lineage = simulate.binary_lineage([simstudy.CYCLE_MINUTES] * simstudy.N_GENERATIONS)
    centres_a = simstudy._draw_centres(scenario, rng)
    centres_b = simstudy._draw_centres(b_scenario, rng) + pair.offset
    np.testing.assert_array_equal([second.calibration[f"centre_g{i}"] for i in range(4)], centres_b)
    trajectory = simulate.simulate_trajectory(
        lineage,
        scenario.n_genes,
        segment_length=scenario.segment_length,
        divergence_deg=scenario.divergence_deg,
        curvature=scenario.curvature,
        rng=rng,
    )
    expected_a = original_dataset(
        scenario, lineage, trajectory, centres_a, rng=rng, base_log_expr=None
    )
    expected_b = original_dataset(
        b_scenario, lineage, trajectory, centres_b, rng=rng, base_log_expr=None
    )
    np.testing.assert_array_equal(first.X, expected_a.X)
    np.testing.assert_array_equal(second.X, expected_b.X)


def test_run_pair_replicate_validates_generators_and_forwards_each_side(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check pair configuration streams, validation order, and Cole-base errors (S34c/S35)."""
    scenario = _base(n_genes=20, segment_length=1000.0, n_units=20)
    b_scenario = replace(scenario, name="test_b", prior_shift=0.1)
    pair = PairScenario("pair", scenario, b_scenario, 0.0)
    calls: list[Any] = []
    simulated: list[Any] = []
    original_simulate_pair = simstudy.simulate_pair

    def simulate_spy(*args: Any, **kwargs: Any) -> Any:
        """Record the two simulated replicates."""
        result = original_simulate_pair(*args, **kwargs)
        simulated.append(result)
        return result

    def fake_analyze(*args: Any, **kwargs: Any) -> pd.DataFrame:
        """Record replicate, scenario and generator; return valid-shaped failure rows."""
        calls.append((args[0], args[1], kwargs["rng"]))
        return simstudy._failure_rows(args[0], kwargs["variant"], kwargs["metric"], kwargs["space"])

    monkeypatch.setattr(simstudy, "simulate_pair", simulate_spy)
    monkeypatch.setattr(simstudy, "analyze_replicate", fake_analyze)
    generators_a = [np.random.default_rng(1), np.random.default_rng(2)]
    generators_b = [np.random.default_rng(3), np.random.default_rng(4)]
    result = simstudy.run_pair_replicate(
        pair,
        0,
        data_rng=np.random.default_rng(5),
        config_ids=(10, 8),
        config_rngs_a=generators_a,
        config_rngs_b=generators_b,
        n_boot=1,
    )
    assert tuple(result.columns) == PAIR_COLUMNS
    rep_a, rep_b = simulated[0]
    assert [call[2] for call in calls] == [*generators_a, *generators_b]
    assert all(
        call[0] is rep for call, rep in zip(calls, (rep_a, rep_a, rep_b, rep_b), strict=True)
    )
    assert all(
        call[1] is chosen
        for call, chosen in zip(calls, (scenario, scenario, b_scenario, b_scenario), strict=True)
    )
    assert result["scenario"].tolist() == ["test"] * 6 + ["test_b"] * 6
    assert result["dataset"].tolist()[:6] == ["A"] * 6
    assert result["dataset"].tolist()[6:] == ["B"] * 6

    original_pair = simstudy.simulate_pair
    monkeypatch.setattr(simstudy, "simulate_pair", lambda *args, **kwargs: pytest.fail("simulated"))
    for bad_ids, a_generators, b_generators in (
        ((True, 8), generators_a, generators_b),
        ((8, 8), generators_a, generators_b),
        ((8, 10), generators_a, [generators_b[0]]),
        ((8, 10), generators_a, None),
    ):
        with pytest.raises(ValueError):
            simstudy.run_pair_replicate(
                pair,
                0,
                data_rng=np.random.default_rng(5),
                config_ids=bad_ids,
                config_rngs_a=a_generators,
                config_rngs_b=b_generators,
                n_boot=1,
            )
    monkeypatch.setattr(simstudy, "simulate_pair", original_pair)
    cole = _base(n_genes=20, segment_length=1000.0, platform="counts", counts_base="cole")
    cole_pair = PairScenario("cole", scenario, cole, 0.0)
    with pytest.raises(ValueError, match="base_log_expr"):
        simstudy.simulate_pair(cole_pair, rng=np.random.default_rng(5))
    with pytest.raises(ValueError):
        PairScenario("bad", scenario, replace(scenario, segment_length=31.0), 0.0)
    with pytest.raises(ValueError):
        PairScenario("bad", scenario, scenario, np.inf)
    with pytest.raises(ValueError):
        PairScenario("bad", scenario, scenario, 0.5)


def test_constant_bootstrap_is_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check zero bootstrap spread produces insufficient_boot and posterior failure (S11)."""
    scenario = _base()
    rep = simulate_replicate(scenario, rng=np.random.default_rng(7))

    def fake(*args: Any, **kwargs: Any) -> BootstrapResult:
        """Return a constant successful bootstrap sample."""
        return BootstrapResult(np.full(5, 0.5), 0, {})

    monkeypatch.setattr(landmarks, "bootstrap_junction", fake)
    rows = analyze_replicate(
        rep,
        scenario,
        variant="within",
        metric="noise_raw",
        space="full",
        n_boot=5,
        rng=np.random.default_rng(8),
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
        rep,
        scenario,
        variant="within",
        metric="noise_raw",
        space="full",
        n_boot=5,
        rng=np.random.default_rng(8),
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
        rep,
        scenario,
        variant="within",
        metric="noise_raw",
        space="full",
        n_boot=5,
        rng=np.random.default_rng(8),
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
        rep,
        scenario,
        variant="within",
        metric="noise_raw",
        space="full",
        n_boot=5,
        rng=np.random.default_rng(8),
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
        rep,
        scenario,
        variant="within",
        metric="noise_raw",
        space="full",
        n_boot=5,
        rng=np.random.default_rng(8),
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
        rep,
        scenario,
        variant="within",
        metric="noise_raw",
        space="full",
        n_boot=5,
        rng=np.random.default_rng(8),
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


def _summary_rows(estimates: list[float], truths: list[float]) -> pd.DataFrame:
    """Build complete replicate rows for the summary fixtures."""
    rows = []
    for estimate, truth in zip(estimates, truths, strict=True):
        row = {column: np.nan for column in REPLICATE_COLUMNS}
        row.update(
            {
                "scenario": "t",
                "replicate": 0,
                "variant": "within",
                "metric": "noise_shrink",
                "space": "full",
                "target": "tau_start",
                "truth": truth,
                "estimate": estimate,
                "reason": "",
                "boot_failures": "",
                "post_reason": "",
            }
        )
        rows.append(row)
    return pd.DataFrame(rows, columns=REPLICATE_COLUMNS)


def test_information_summary_matches_golden_values() -> None:
    """Check median absolute error, Spearman, and slope information values (S15/S15b)."""
    result = summarize(_summary_rows([0.1, 0.4, 0.35, 0.8, np.nan], [0.2, 0.3, 0.5, 0.7, 0.6]))
    row = result.iloc[0]
    assert row["n_ok"] == 4
    assert row["info_spearman"] == pytest.approx(0.8, abs=1e-12)
    assert row["info_slope"] == pytest.approx(1.1779661016949157, abs=1e-12)
    assert row["mae_median"] == pytest.approx(0.1, abs=1e-12)

    tied = summarize(_summary_rows([0.5, 0.5, 0.6, 0.7], [0.1, 0.2, 0.3, 0.3])).iloc[0]
    assert tied["info_spearman"] == pytest.approx(0.888888888888889, abs=1e-12)
    assert tied["info_slope"] == pytest.approx(0.818181818181818, abs=1e-12)
    assert tied["mae_median"] == pytest.approx(0.35, abs=1e-12)


def test_summary_information_is_nan_for_constant_truth() -> None:
    """Check that constant truth does not produce information statistics (S3)."""
    result = summarize(_summary_rows([0.1, 0.2, 0.3], [0.2, 0.2, 0.2])).iloc[0]
    assert np.isnan(result["info_spearman"])
    assert np.isnan(result["info_slope"])


def test_summary_information_is_exact_for_small_nonconstant_values() -> None:
    """Check exact zero-variance detection for small nonconstant values (S15c, r2b)."""
    result = summarize(_summary_rows([0.0, 1e-5, 2e-5], [0.0, 1e-5, 2e-5])).iloc[0]
    assert result["info_spearman"] == pytest.approx(1.0, abs=1e-12)
    assert result["info_slope"] == pytest.approx(1.0, abs=1e-12)


def test_bootstrap_values_reports_sd_and_mad_scale() -> None:
    """Check the standard deviation and 1.4826-MAD bootstrap summaries (S22)."""
    result = simstudy._bootstrap_values(np.array([0.1, 0.2, 0.2, 0.4, 1.0]), {}, 2)
    assert result[0] == 5
    assert result[2] == pytest.approx(0.363318042491699, abs=1e-15)
    assert result[3] == pytest.approx(0.14826, abs=1e-15)


def test_bootstrap_method_selects_posterior_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check pooled and stratified methods pass their designated scale to the posterior (S22b)."""
    values = np.array([0.45, 0.5, 0.55, 0.6, 0.65])
    original_posterior = landmarks.tau_posterior
    seen: list[float] = []

    def fake_bootstrap(*args: Any, **kwargs: Any) -> BootstrapResult:
        """Return known draws with different sd and MAD scale."""
        return BootstrapResult(values, 0, {})

    def spy_posterior(prior: np.ndarray, estimate: float, sd: float) -> Any:
        """Record the scale used by the posterior and delegate."""
        seen.append(sd)
        return original_posterior(prior, estimate, sd)

    monkeypatch.setattr(landmarks, "bootstrap_junction", fake_bootstrap)
    monkeypatch.setattr(landmarks, "tau_posterior", spy_posterior)
    rep = simulate_replicate(
        _base(n_genes=20, segment_length=1000.0, n_units=20), rng=np.random.default_rng(7)
    )
    pooled = _base(n_genes=20, segment_length=1000.0, n_units=20, boot_method="pooled_sd")
    stratified = replace(pooled, boot_method="stratified_mad")
    analyze_replicate(
        rep,
        pooled,
        variant="within",
        metric="noise_raw",
        space="full",
        n_boot=5,
        rng=np.random.default_rng(8),
    )
    analyze_replicate(
        rep,
        stratified,
        variant="within",
        metric="noise_raw",
        space="full",
        n_boot=5,
        rng=np.random.default_rng(8),
    )
    sd = float(np.std(values, ddof=1))
    scale = float(1.4826 * np.median(np.abs(values - np.median(values))))
    assert seen[:2] == pytest.approx([sd, sd], abs=1e-15)
    assert seen[2:] == pytest.approx([scale, scale], abs=1e-15)
    assert sd != scale


def test_stratified_mad_zero_scale_is_insufficient_boot(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check zero MAD is insufficient even when the bootstrap sd is positive (S22c)."""
    values = np.r_[np.full(99, 0.5), 0.9]

    def fake_junction(*args: Any, **kwargs: Any) -> BootstrapResult:
        """Return a bootstrap with zero MAD and positive standard deviation."""
        return BootstrapResult(values, 0, {})

    def fake_segment(*args: Any, **kwargs: Any) -> SegmentBootstrap:
        """Return matching segment bootstrap draws."""
        return SegmentBootstrap(values, values, values, 0, {})

    monkeypatch.setattr(landmarks, "bootstrap_junction", fake_junction)
    monkeypatch.setattr(landmarks, "bootstrap_segment_s", fake_segment)
    scenario = _base(n_genes=20, segment_length=1000.0, n_units=20, boot_method="stratified_mad")
    rep = simulate_replicate(scenario, rng=np.random.default_rng(7))
    rows = analyze_replicate(
        rep,
        scenario,
        variant="within",
        metric="noise_raw",
        space="full",
        n_boot=100,
        rng=np.random.default_rng(8),
    )
    assert set(rows.iloc[:2]["post_reason"]) == {"insufficient_boot"}


def test_summary_scale_ratio_and_population_coverage() -> None:
    """Check population-target scale ratios and interval coverage columns (S23/S23c)."""
    estimates = [0.3, 0.4, 0.5, 0.6, 0.8]
    rows = _summary_rows(estimates, estimates)
    rows["truth_pop"] = 0.5
    rows["boot_scale"] = [0.1, 0.2, 0.3, 0.4, 0.5]
    result = summarize(rows).iloc[0]
    assert result["scale_ratio"] == pytest.approx(2.0234722784297863, rel=1e-12, abs=1e-12)

    asymmetric = rows.copy()
    asymmetric["boot_scale"] = [0.1, 0.1, 0.1, 0.1, 0.9]
    assert summarize(asymmetric).iloc[0]["scale_ratio"] == pytest.approx(
        0.6744907594765954, rel=1e-12, abs=1e-12
    )
    missing = pd.concat([rows, rows.iloc[[0]].assign(truth_pop=np.nan)], ignore_index=True)
    assert summarize(missing).iloc[0]["scale_ratio"] == pytest.approx(
        2.0234722784297863, rel=1e-12, abs=1e-12
    )
    assert np.isnan(summarize(rows.iloc[:2]).iloc[0]["scale_ratio"])

    for kind in INTERVAL_KINDS:
        rows[f"{kind}_lo"] = rows["estimate"] - 0.05
        rows[f"{kind}_hi"] = rows["estimate"] + 0.05
    covered = summarize(rows).iloc[0]
    for kind in INTERVAL_KINDS:
        assert covered[f"cover_{kind}"] == pytest.approx(1.0, abs=1e-12)
        assert covered[f"cover_{kind}_pop"] == pytest.approx(0.2, abs=1e-12)
        assert covered[f"cover_{kind}_pop_mcse"] == pytest.approx(0.1788854381999832, abs=1e-12)
    columns = list(summarize(rows).columns)
    assert columns[-11:-5] == [
        "cover_boot_pop",
        "cover_boot_pop_mcse",
        "cover_post_pop",
        "cover_post_pop_mcse",
        "cover_prior_pop",
        "cover_prior_pop_mcse",
    ]
    assert columns[-5:] == [
        "info_spearman_pop",
        "info_lower_pop",
        "cover_boot_pop_all",
        "cover_post_pop_all",
        "cover_prior_pop_all",
    ]


def test_summary_population_information_and_all_coverage() -> None:
    """Check population information and coverage with failures included (S36)."""
    rows = _summary_rows([0.3, 0.4, 0.5, 0.6, 0.8], [0.3, 0.4, 0.5, 0.6, 0.8])
    rows["truth_pop"] = [0.3, 0.35, 0.5, 0.5, 0.1]
    for kind, (lo, hi) in {
        "boot": ([0.1, 0.2, np.nan, 0.4, 0.0], [0.5, 0.3, np.nan, 0.9, 0.2]),
        "post": ([0.1, 0.2, np.nan, 0.4, 0.0], [0.5, 0.3, np.nan, 0.9, 0.2]),
        "prior": ([0.1, 0.2, np.nan, 0.4, 0.0], [0.5, 0.3, np.nan, 0.9, 0.2]),
    }.items():
        rows[f"{kind}_lo"] = lo
        rows[f"{kind}_hi"] = hi
    result = summarize(rows).iloc[0]
    for kind in INTERVAL_KINDS:
        assert result[f"cover_{kind}_pop_all"] == pytest.approx(0.6, abs=1e-12)
        assert result[f"cover_{kind}_pop"] == pytest.approx(0.75, abs=1e-12)
    assert result["info_lower_pop"] == pytest.approx(
        fisher_lower(result["info_spearman_pop"], 5), abs=1e-12
    )
    small = _summary_rows([0.1, 0.2, 0.4], [0.1, 0.3, 0.2])
    small["truth_pop"] = [0.1, 0.3, 0.2]
    assert np.isnan(summarize(small).iloc[0]["info_lower_pop"])


def test_varying_windows_and_analysis_prior_match_golden_values() -> None:
    """Check centre-specific windows and the widened analysis prior (S16/S17)."""
    np.testing.assert_allclose(
        windows(0.3, centres=(0.4, 0.5, 0.6, 0.3)),
        [(5, 11), (27, 33), (49, 55), (63, 69)],
        atol=1e-12,
        rtol=0,
    )
    with pytest.raises(ValueError):
        windows(0.3, centres=(0.4, 0.5, 0.6))
    scenario = _base(window_centre_spread=0.2)
    assert analysis_prior_interval(scenario) == pytest.approx((0.15, 0.85), abs=1e-12)
    rep = simulate_replicate(scenario, rng=np.random.default_rng(7))
    rows = analyze_replicate(
        rep,
        scenario,
        variant=CONFIGS[0][0],
        metric=CONFIGS[0][1],
        space=CONFIGS[0][2],
        n_boot=5,
        rng=np.random.default_rng(8),
    )
    prior = landmarks.tau_prior((0.15, 0.85), (0.15, 0.85), speed_ratio=1.0)
    expected = landmarks.posterior_summary(prior, prior)
    np.testing.assert_allclose(
        rows.loc[:1, ["prior_lo", "prior_hi"]].to_numpy(),
        [[expected.q025, expected.q975]] * 2,
        atol=1e-12,
        rtol=0,
    )


def test_subspace_low_noise_recovery() -> None:
    """Check the eight subspace configurations recover low-noise truth (S18)."""
    scenario = _base(n_genes=20, segment_length=1000.0, n_units=20)
    for seed in range(5):
        rows, _ = run_replicate(
            scenario,
            seed,
            data_rng=np.random.default_rng(seed),
            config_ids=range(20),
            config_rngs=[np.random.default_rng(100 + index) for index in range(20)],
            n_boot=20,
        )
        subspace_rows = rows.loc[rows["space"] != "full"]
        assert not subspace_rows["reason"].astype(bool).any()
        assert np.nanmax(np.abs(subspace_rows["estimate"] - subspace_rows["truth"])) < 0.02


def test_subspace_bootstrap_and_point_k(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check recomputed subspace bootstraps and point dimensions (S18b/S19)."""
    scenario = _base(n_genes=20, segment_length=1000.0, n_units=20)
    rep = simulate_replicate(scenario, rng=np.random.default_rng(0))
    original = subspace.centroid_basis
    returned: list[Basis] = []
    calls: list[list[np.ndarray]] = []

    def spy(*args: Any, **kwargs: Any) -> Basis:
        """Record basis calls and delegate."""
        basis = original(*args, **kwargs)
        returned.append(basis)
        return basis

    monkeypatch.setattr(subspace, "centroid_basis", spy)
    rows = []
    for index in range(8, 20):
        variant, metric, space = simstudy.CONFIGS[index]
        rows.append(
            analyze_replicate(
                rep,
                scenario,
                variant=variant,
                metric=metric,
                space=space,
                n_boot=20,
                rng=np.random.default_rng(100 + index),
            )
        )
    combined = pd.concat(rows, ignore_index=True)
    assert len(returned) == 8 * 21 + 4
    assert all(combined["boot_ok"] == 20)
    assert set(combined["boot_failures"]) == {""}
    assert np.isfinite(combined["boot_sd"]).all()
    assert (combined["boot_sd"] > 0).all()
    assert (combined["boot_lo"] < combined["boot_hi"]).all()
    for index, frame in zip(range(8, 20), rows, strict=True):
        point_index = (index - 8) * 21 if index < 16 else 8 * 21 + index - 16
        assert set(frame["k"]) == {returned[point_index].k}
        expected_k = 4 if index in {8, 10, 16, 17} else 8
        assert returned[point_index].k == expected_k

    original_resample = landmarks.resample_units

    def resample_spy(
        unit_arrays: list[np.ndarray], *, rng: np.random.Generator, strata: object = None
    ) -> list[np.ndarray]:
        """Record one node-wise resampling call and delegate."""
        calls.append(unit_arrays)
        return original_resample(unit_arrays, rng=rng, strata=strata)

    monkeypatch.setattr(landmarks, "resample_units", resample_spy)
    small_rep = simulate_replicate(_base(), rng=np.random.default_rng(7))
    before = len(returned)
    analyze_replicate(
        small_rep,
        _base(),
        variant="within",
        metric="noise_shrink",
        space="fixed4",
        n_boot=7,
        rng=np.random.default_rng(8),
    )
    assert len(calls) == 7
    assert all(len(unit_arrays) == 15 for unit_arrays in calls)
    assert len(returned) - before == 8


def test_subspace_bootstrap_projects_with_its_basis(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check bootstrap projections use each replicate's recomputed basis (S19b)."""
    scenario = _base()
    rep = simulate_replicate(scenario, rng=np.random.default_rng(7))
    plain = analyze_replicate(
        rep,
        scenario,
        variant="within",
        metric="noise_shrink",
        space="fixed4",
        n_boot=7,
        rng=np.random.default_rng(8),
    )
    original = subspace.centroid_basis
    calls = 0
    point_basis: Basis | None = None

    def span_changing_spy(*args: Any, **kwargs: Any) -> Basis:
        """Replace bootstrap bases with a different coordinate span."""
        nonlocal calls, point_basis
        basis = original(*args, **kwargs)
        calls += 1
        if calls == 1:
            point_basis = basis
            return basis
        return Basis(np.eye(args[0].shape[1])[:, : basis.k], basis.k, basis.ratios, basis.trace)

    monkeypatch.setattr(subspace, "centroid_basis", span_changing_spy)
    altered = analyze_replicate(
        rep,
        scenario,
        variant="within",
        metric="noise_shrink",
        space="fixed4",
        n_boot=7,
        rng=np.random.default_rng(8),
    )
    assert point_basis is not None
    np.testing.assert_allclose(plain["estimate"], altered["estimate"], atol=0, rtol=0)
    assert not np.array_equal(plain["boot_sd"], altered["boot_sd"])


def test_subspace_bootstrap_maps_local_positions_through_node_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check node-local resampling positions are mapped to rows of Z (S20b)."""
    scenario = _base()
    rep = simulate_replicate(scenario, rng=np.random.default_rng(7))
    original_basis = subspace.centroid_basis
    basis_inputs: list[tuple[np.ndarray, np.ndarray]] = []

    def identity_resample(
        unit_arrays: list[np.ndarray], *, rng: np.random.Generator, strata: object = None
    ) -> list[np.ndarray]:
        """Keep each node's local rows in their original order."""
        return [np.arange(len(units), dtype=np.int64) for units in unit_arrays]

    def record_basis(*args: Any, **kwargs: Any) -> Basis:
        """Record the matrix and labels passed to every basis call."""
        basis_inputs.append((args[0].copy(), args[1].copy()))
        return original_basis(*args, **kwargs)

    monkeypatch.setattr(landmarks, "resample_units", identity_resample)
    monkeypatch.setattr(subspace, "centroid_basis", record_basis)
    analyze_replicate(
        rep,
        scenario,
        variant="within",
        metric="noise_shrink",
        space="fixed4",
        n_boot=1,
        rng=np.random.default_rng(8),
    )
    Z, labels = basis_inputs[0]
    nodes = list(rep.lineage)
    order = np.concatenate([np.flatnonzero(labels == node) for node in nodes])
    assert not np.array_equal(order, np.arange(len(order)))
    np.testing.assert_array_equal(basis_inputs[1][0], Z[order])
    np.testing.assert_array_equal(basis_inputs[1][1], labels[order])


def test_subspace_bootstrap_records_one_reason_per_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check first-failure precedence for each bootstrap target (S20c)."""
    scenario = _base(n_genes=20, segment_length=1000.0, n_units=20)
    rep = simulate_replicate(scenario, rng=np.random.default_rng(0))
    original = landmarks.estimate_junction
    calls = 0

    def fail_first_bootstrap(*args: Any, **kwargs: Any) -> Any:
        """Fail the first bootstrap start and end estimates only."""
        nonlocal calls
        calls += 1
        if calls == 3:
            raise EstimationError("degenerate_direction", "forced start failure")
        if calls == 4:
            raise EstimationError("parallel_lines", "forced end failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(landmarks, "estimate_junction", fail_first_bootstrap)
    rows = analyze_replicate(
        rep,
        scenario,
        variant="within",
        metric="noise_shrink",
        space="fixed4",
        n_boot=5,
        rng=np.random.default_rng(108),
    )
    assert rows.loc[0, "boot_failures"] == "degenerate_direction=1"
    assert rows.loc[1, "boot_failures"] == "parallel_lines=1"
    assert rows.loc[2, "boot_failures"] == "degenerate_direction=1"
    assert set(rows["boot_ok"]) == {4}


def test_stratified_bootstraps_forward_stage_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check stage mappings reach full and subspace resampling, with pooled None (S24/S26)."""
    original = landmarks.resample_units
    calls: list[tuple[object, list[np.ndarray], list[np.ndarray]]] = []

    def spy(
        unit_arrays: list[np.ndarray], *, rng: np.random.Generator, strata: object = None
    ) -> list[np.ndarray]:
        """Record strata, input units, and returned local positions."""
        result = original(unit_arrays, rng=rng, strata=strata)
        calls.append(
            (strata, [array.copy() for array in unit_arrays], [index.copy() for index in result])
        )
        return result

    monkeypatch.setattr(landmarks, "resample_units", spy)
    scenario = _base(n_genes=20, segment_length=1000.0, n_units=20, boot_method="stratified_mad")
    rep = simulate_replicate(scenario, rng=np.random.default_rng(7))
    expected = {
        str(unit): str(stage) for unit, stage in zip(rep.obs["unit"], rep.obs["stage"], strict=True)
    }
    analyze_replicate(
        rep,
        scenario,
        variant="within",
        metric="noise_raw",
        space="full",
        n_boot=2,
        rng=np.random.default_rng(8),
    )
    analyze_replicate(
        rep,
        scenario,
        variant="within",
        metric="noise_shrink",
        space="fixed4",
        n_boot=2,
        rng=np.random.default_rng(9),
    )
    assert len(calls) == 8
    assert all(strata == expected for strata, _, _ in calls)
    for strata, unit_arrays, indices in calls:
        assert isinstance(strata, dict)
        for units, selected in zip(unit_arrays, indices, strict=True):
            original_units = np.asarray(units)
            drawn_units = original_units[selected]
            for stage in set(strata[str(unit)] for unit in original_units):
                stage_units = sorted(
                    {str(unit) for unit in original_units if strata[str(unit)] == stage}
                )
                assert sum(
                    np.count_nonzero(drawn_units == unit) / np.count_nonzero(original_units == unit)
                    for unit in stage_units
                ) == len(stage_units)

    calls.clear()
    pooled = replace(scenario, boot_method="pooled_sd")
    analyze_replicate(
        rep,
        pooled,
        variant="within",
        metric="noise_raw",
        space="full",
        n_boot=1,
        rng=np.random.default_rng(8),
    )
    assert len(calls) == 3
    assert all(strata is None for strata, _, _ in calls)


def test_stratified_bootstrap_rejects_units_with_multiple_stages() -> None:
    """Check the structural unit-stage conflict is detected before resampling (S24b)."""
    scenario = _base(boot_method="stratified_mad")
    rep = simulate_replicate(scenario, rng=np.random.default_rng(7))
    obs = rep.obs.copy()
    duplicate_unit = str(obs["unit"].value_counts().idxmax())
    other = obs.index[obs["unit"].astype(str) == duplicate_unit][1]
    obs.loc[other, "stage"] = 99
    bad_rep = replace(rep, obs=obs)
    with pytest.raises(ValueError, match="multiple stages"):
        analyze_replicate(
            bad_rep,
            scenario,
            variant="within",
            metric="noise_raw",
            space="full",
            n_boot=1,
            rng=np.random.default_rng(8),
        )


def test_frozen_subspace_bootstrap_reuses_point_basis(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check frozen arms call the basis once while their twins recompute it (S25)."""
    scenario = _base(n_genes=20, segment_length=1000.0, n_units=20)
    rep = simulate_replicate(scenario, rng=np.random.default_rng(7))
    original = subspace.centroid_basis
    calls = 0

    def spy(*args: Any, **kwargs: Any) -> Basis:
        """Count centroid basis calls and delegate."""
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(subspace, "centroid_basis", spy)
    analyze_replicate(
        rep,
        scenario,
        variant="within",
        metric="noise_shrink",
        space="fixed4_frozen",
        n_boot=3,
        rng=np.random.default_rng(8),
    )
    assert calls == 1
    analyze_replicate(
        rep,
        scenario,
        variant="within",
        metric="noise_shrink",
        space="fixed4",
        n_boot=3,
        rng=np.random.default_rng(8),
    )
    assert calls == 5


def test_frozen_bootstrap_projects_with_point_basis(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check frozen bootstrap clusters use Zb multiplied by a non-axis point basis (S25b)."""
    scenario = _base(n_genes=20, segment_length=1000.0, n_units=20)
    rep = simulate_replicate(scenario, rng=np.random.default_rng(7))
    original_basis = subspace.centroid_basis
    basis_inputs: list[tuple[np.ndarray, np.ndarray]] = []
    point_basis = np.linalg.qr(np.arange(1.0, 81.0).reshape(20, 4))[0]
    fixed_basis = Basis(point_basis, 4, np.ones(4), 1.0)
    cluster_calls: list[dict[str, landmarks.Cluster]] = []
    original_points = simstudy._estimate_points

    def basis_spy(*args: Any, **kwargs: Any) -> Basis:
        """Return a fixed non-axis-aligned basis and record its input."""
        basis_inputs.append((args[0].copy(), args[1].copy()))
        original_basis(*args, **kwargs)
        return fixed_basis

    def identity_resample(
        unit_arrays: list[np.ndarray], *, rng: np.random.Generator, strata: object = None
    ) -> list[np.ndarray]:
        """Return each node's local positions in order."""
        return [np.arange(len(units), dtype=np.int64) for units in unit_arrays]

    def points_spy(clusters: dict[str, landmarks.Cluster], variant: str) -> Any:
        """Record point and bootstrap cluster matrices."""
        cluster_calls.append(clusters)
        return original_points(clusters, variant)

    monkeypatch.setattr(subspace, "centroid_basis", basis_spy)
    monkeypatch.setattr(landmarks, "resample_units", identity_resample)
    monkeypatch.setattr(simstudy, "_estimate_points", points_spy)
    analyze_replicate(
        rep,
        scenario,
        variant="within",
        metric="noise_shrink",
        space="fixed4_frozen",
        n_boot=1,
        rng=np.random.default_rng(8),
    )
    Z, labels = basis_inputs[0]
    node_rows = np.flatnonzero(labels == "r")
    np.testing.assert_allclose(
        cluster_calls[1]["r"].cells, Z[node_rows] @ fixed_basis.V, atol=1e-12, rtol=0
    )


def test_population_truth_is_equal_for_zero_width_windows() -> None:
    """Check deterministic population truth equals sample truth at zero window width (S27)."""
    rep = simulate_replicate(_base(window_width=0.0), rng=np.random.default_rng(7))
    for target in TARGETS:
        assert rep.truth_pop[target] == pytest.approx(rep.truth[target], abs=1e-12)


def test_population_truth_uses_deterministic_grid() -> None:
    """Check the population grid against a large snapshot and exposes no RNG parameter (S27b)."""
    assert "rng" not in inspect.signature(simstudy._population_truth).parameters
    scenario = _base()
    lineage = simulate.binary_lineage([simstudy.CYCLE_MINUTES] * simstudy.N_GENERATIONS)
    trajectory = simulate.simulate_trajectory(
        lineage,
        scenario.n_genes,
        segment_length=scenario.segment_length,
        divergence_deg=scenario.divergence_deg,
        curvature=scenario.curvature,
        rng=np.random.default_rng(0),
    )
    bounds = windows(scenario.window_width)
    latent, obs = simulate.sample_snapshot(
        lineage, trajectory, bounds, 4000, drop_prob=0.0, rng=np.random.default_rng(1)
    )
    sample_truth = simstudy._truth(lineage, trajectory, latent, obs)
    population_truth = simstudy._population_truth(lineage, trajectory, bounds)
    for target in TARGETS:
        assert abs(sample_truth[target] - population_truth[target]) < 0.01


def test_window_centres_match_one_uniform_draw_and_phase_bounds() -> None:
    """Check centre draws precede simulation and bound sampled phases (S20)."""
    scenario = _base(window_centre_spread=0.2)
    rep = simulate_replicate(scenario, rng=np.random.default_rng(7))
    centres = 0.5 + np.random.default_rng(7).uniform(-0.2, 0.2, size=4)
    np.testing.assert_array_equal([rep.calibration[f"centre_g{i}"] for i in range(4)], centres)
    for generation, centre in enumerate(centres):
        phases = rep.obs.loc[rep.obs["generation"] == generation, "phase"]
        assert np.all((phases >= centre - 0.15) & (phases <= centre + 0.15))


def test_cole_base_is_forwarded_and_validated(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the Cole expression profile is required and passed unchanged (S21/S21b)."""
    scenario = _base(n_genes=200, platform="counts", counts_base="cole")
    vector = np.linspace(-9, -5, 200)
    original = simulate.platform_counts
    seen: list[np.ndarray] = []

    def record_counts(*args: Any, **kwargs: Any) -> np.ndarray:
        """Record the supplied baseline and delegate to the simulator."""
        seen.append(kwargs["base_log_expr"])
        return original(*args, **kwargs)

    monkeypatch.setattr(simulate, "platform_counts", record_counts)
    simulate_replicate(scenario, rng=np.random.default_rng(7), base_log_expr=vector)
    np.testing.assert_array_equal(seen[0], vector)
    with pytest.raises(ValueError):
        simulate_replicate(scenario, rng=np.random.default_rng(7))
    with pytest.raises(ValueError):
        simulate_replicate(
            _base(counts_base="normal"), rng=np.random.default_rng(7), base_log_expr=vector
        )

    seen.clear()
    run_replicate(
        scenario,
        0,
        data_rng=np.random.default_rng([0, 0, 0, 20261108]),
        config_ids=range(20),
        config_rngs=[np.random.default_rng([0, 0, 1 + c, 20261108]) for c in range(20)],
        n_boot=2,
        base_log_expr=vector,
    )
    np.testing.assert_array_equal(seen[0], vector)
