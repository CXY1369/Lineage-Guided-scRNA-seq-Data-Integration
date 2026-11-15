"""Test the phase-0b3 counts-platform diagnosis module."""

from __future__ import annotations

import importlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import lgi.diag0b3 as diag
from lgi import progress, simstudy, simulate, subspace, vgate_prereg


def _scenario(**changes: Any) -> simstudy.Scenario:
    """Build a small valid Gaussian or counts scenario for diagnosis tests."""
    values: dict[str, Any] = {
        "name": "test_counts",
        "n_genes": 24,
        "segment_length": 70.0,
        "divergence_deg": 30.0,
        "curvature": 0.0,
        "n_units": 4,
        "window_width": 0.3,
        "drop_prob": 0.0,
        "platform": "counts",
        "affine_log_sd": 0.7,
        "counts_sigma": 0.5,
        "depth_median": 50000.0,
        "depth_log_sd": 0.3,
        "dispersion": 0.079027,
        "zero_inflation": 0.0,
        "bias_magnitude": 0.0,
        "bias_gene_fraction": 0.0,
        "corruption": "none",
        "corruption_prob": 0.0,
        "prior_shift": 0.0,
        "prior_width_scale": 1.0,
        "prior_speed_ratio": 1.0,
        "window_centre_spread": 0.0,
        "counts_base": "cole",
        "boot_method": "stratified_mad",
        "min_boot_ok": 2,
        "s_interval": "boot_geometry",
    }
    values.update(changes)
    return simstudy.Scenario(**values)


def _base_log_expr(n_genes: int) -> np.ndarray:
    """Return a deterministic Cole-like baseline for a test scenario."""
    return np.linspace(-1.0, 1.0, n_genes, dtype=np.float64)


def _count_parts(seed: int = 7) -> diag.CountParts:
    """Build count-platform parts for transform tests."""
    latent = np.arange(18, dtype=np.float64).reshape(3, 6) / 10
    return diag.platform_counts_parts(
        latent,
        np.full(6, 0.5),
        base_log_expr=np.linspace(-1.0, 1.0, 6),
        depth_median=1000.0,
        depth_log_sd=0.2,
        dispersion=0.079027,
        zero_inflation=0.0,
        rng=np.random.default_rng(seed),
    )


def _counts_rep(seed: int = 7) -> tuple[simstudy.Scenario, diag.DiagReplicate]:
    """Simulate one small counts replicate for tests that need all arms."""
    scenario = _scenario()
    rep = diag.simulate_counts_replicate(
        scenario,
        rng=np.random.default_rng(seed),
        base_log_expr=_base_log_expr(scenario.n_genes),
    )
    return scenario, rep


def _full_row(
    *,
    scenario: str,
    replicate: int,
    variant: str,
    target: str = "s",
    estimate: float = 0.5,
    truth: float = 0.45,
    truth_pop: float = 0.4,
    post_lo: float = 0.2,
    post_hi: float = 0.7,
    prior_lo: float = 0.1,
    prior_hi: float = 0.8,
    metric: str = "noise_shrink",
    space: str = "fixed4",
    reason: str = "",
) -> dict[str, object]:
    """Build one raw replicate row with all estimator columns."""
    return {
        "scenario": scenario,
        "replicate": replicate,
        "variant": variant,
        "metric": metric,
        "space": space,
        "k": 4.0,
        "target": target,
        "truth": truth,
        "truth_pop": truth_pop,
        "oracle": 0.4,
        "estimate": estimate,
        "reason": reason,
        "boot_ok": 2,
        "boot_failures": "",
        "boot_sd": 0.1,
        "boot_scale": 0.1,
        "boot_lo": 0.2,
        "boot_hi": 0.7,
        "post_reason": "",
        "post_mean": 0.5,
        "post_lo": post_lo,
        "post_hi": post_hi,
        "info_gain": 0.1,
        "shift": 0.0,
        "prior_lo": prior_lo,
        "prior_hi": prior_hi,
        "n_geometry": 2.0,
    }


def _raw_screen_tables(
    *,
    n_rep: int = 3,
    candidate_errors: dict[str, float] | None = None,
    eta_error: float = 0.0,
    eta_late: bool = False,
    eta_balanced_misses: bool = False,
    coverage: bool = True,
    coverage_arm: str | None = None,
    finite_failure_arm: str | None = None,
    theta10_location_arm: str | None = None,
    pair_bias: dict[str, float] | None = None,
    near_floor_arm: str | None = None,
    near_rate_arm: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build compact raw tables for screen branch tests."""
    candidate_errors = candidate_errors or {"pearson": 0.01, "shiftlog": 0.01}
    pair_bias = pair_bias or {"pearson": 0.0, "shiftlog": 0.0, "log1p": 0.0}
    scenarios = [
        "cole_counts_L47",
        "cole_counts_L70",
        "cole_counts_L110",
        "cole_counts_L70_theta10",
        "cole_counts_L70_large_depth",
    ]
    replicate_rows: list[dict[str, object]] = []
    for scenario in scenarios:
        for arm in ("eta", "log1p", "pearson", "shiftlog"):
            for variant in ("within", "next_generation"):
                for replicate in range(n_rep):
                    error = eta_error if arm == "eta" else candidate_errors.get(arm, 0.01)
                    if scenario == "cole_counts_L70_theta10" and arm == theta10_location_arm:
                        error = 0.1
                    estimate = 0.4 + error
                    if arm == finite_failure_arm and replicate == 0:
                        estimate = np.nan
                    late = (
                        eta_late
                        and arm == "eta"
                        and scenario in {"cole_counts_L47", "cole_counts_L110"}
                    )
                    balanced = (
                        eta_balanced_misses
                        and arm == "eta"
                        and scenario in {"cole_counts_L47", "cole_counts_L110"}
                        and variant == "next_generation"
                    )
                    if balanced and replicate % 2 == 0:
                        post_lo, post_hi = 0.55, 0.7
                    elif balanced:
                        post_lo, post_hi = 0.2, 0.3
                    else:
                        post_lo = 0.55 if late and variant == "next_generation" else 0.2
                        coverage_failure = (
                            not coverage
                            and scenario == "cole_counts_L110"
                            and (coverage_arm is None or arm == coverage_arm)
                        )
                        post_hi = 0.3 if coverage_failure else 0.7
                    replicate_rows.append(
                        {
                            "arm": arm,
                            **_full_row(
                                scenario=scenario,
                                replicate=replicate,
                                variant=variant,
                                estimate=estimate,
                                truth=0.35,
                                truth_pop=0.4,
                                post_lo=post_lo,
                                post_hi=post_hi,
                            ),
                        }
                    )
    pair_rows: list[dict[str, object]] = []
    for platform in ("P47", "P70", "P110"):
        for offset in (0, 10, 20, 25):
            pair = f"{platform}_d{offset}"
            for replicate in range(n_rep):
                for variant in ("within", "next_generation"):
                    pair_rows.append(
                        {
                            "arm": "gaussian",
                            "pair": pair,
                            "dataset": "A",
                            **_full_row(
                                scenario="nominal",
                                replicate=replicate,
                                variant=variant,
                                estimate=0.4,
                                truth=0.35,
                                truth_pop=0.4,
                            ),
                        }
                    )
                    for arm in ("log1p", "pearson", "shiftlog"):
                        bias = pair_bias.get(arm, 0.0)
                        truth_pop = 0.36
                        if near_floor_arm in {"all", arm} and offset == 25:
                            truth_pop = 0.2
                        estimate = truth_pop + bias
                        post_lo, post_hi = 0.2, 0.7
                        if near_rate_arm == arm and offset in (0, 10):
                            post_lo, post_hi = 0.8, 0.9
                        pair_rows.append(
                            {
                                "arm": arm,
                                "pair": pair,
                                "dataset": "B",
                                **_full_row(
                                    scenario="cole_counts_L70",
                                    replicate=replicate,
                                    variant=variant,
                                    estimate=estimate,
                                    truth=0.35,
                                    truth_pop=truth_pop,
                                    post_lo=post_lo,
                                    post_hi=post_hi,
                                ),
                            }
                        )
    return pd.DataFrame(replicate_rows), pd.DataFrame(pair_rows), pd.DataFrame()


def test_platform_counts_parts_matches_platform_counts_and_state() -> None:
    """Check exact count replay and generator state for all dispersion/dropout cases (D1)."""
    latent = np.arange(24, dtype=np.float64).reshape(4, 6) / 10
    sigma = np.full(6, 0.5)
    baseline = np.linspace(-1.0, 1.0, 6)
    for dispersion in (0.0, 0.079027):
        for zero_inflation in (0.0, 0.2):
            expected_rng = np.random.default_rng(7)
            actual_rng = np.random.default_rng(7)
            expected = simulate.platform_counts(
                latent,
                sigma,
                base_log_expr=baseline,
                depth_median=1000.0,
                depth_log_sd=0.2,
                dispersion=dispersion,
                zero_inflation=zero_inflation,
                rng=expected_rng,
            )
            parts = diag.platform_counts_parts(
                latent,
                sigma,
                base_log_expr=baseline,
                depth_median=1000.0,
                depth_log_sd=0.2,
                dispersion=dispersion,
                zero_inflation=zero_inflation,
                rng=actual_rng,
            )
            np.testing.assert_array_equal(parts.counts, expected)
            assert actual_rng.random() == expected_rng.random()


def test_platform_counts_parts_replays_every_intermediate_draw() -> None:
    """Check eta, probabilities, depths, and counts against seven manual draws (D1b)."""
    latent = np.arange(24, dtype=np.float64).reshape(4, 6) / 10
    sigma = np.full(6, 0.5)
    baseline = np.linspace(-1.0, 1.0, 6)
    actual_rng = np.random.default_rng(7)
    parts = diag.platform_counts_parts(
        latent,
        sigma,
        base_log_expr=baseline,
        depth_median=1000.0,
        depth_log_sd=0.2,
        dispersion=0.079027,
        zero_inflation=0.2,
        rng=actual_rng,
    )
    manual_rng = np.random.default_rng(7)
    noise = manual_rng.standard_normal(latent.shape)
    eta = baseline + sigma * (latent + noise)
    eta_max = eta.max(axis=1, keepdims=True)
    probabilities = np.exp(eta - eta_max)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    depths = 1000.0 * np.exp(0.2 * manual_rng.standard_normal(latent.shape[0]))
    expected = depths[:, None] * probabilities
    expected = manual_rng.gamma(1 / 0.079027, 0.079027 * expected)
    counts = manual_rng.poisson(expected)
    dropout = manual_rng.random(latent.shape)
    counts[dropout < 0.2] = 0
    np.testing.assert_array_equal(parts.eta, eta)
    np.testing.assert_array_equal(parts.probabilities, probabilities)
    np.testing.assert_array_equal(parts.depths, depths)
    np.testing.assert_array_equal(parts.counts, counts)


def test_transform_log1p_uses_the_existing_pipeline() -> None:
    """Check log1p is exactly simulate.log_normalize (D2)."""
    parts = _count_parts()
    np.testing.assert_array_equal(
        diag.transform("log1p", parts, dispersion=0.079027),
        simulate.log_normalize(parts.counts),
    )


def test_transform_eta_logp_and_meanmap_are_stable_and_exact() -> None:
    """Check the three non-count transforms and stable logsumexp behavior (D3, M6, M15)."""
    eta = np.asarray([[1000.0, 999.0, 998.0], [0.0, 1.0, 2.0]])
    probabilities = np.exp(eta - eta.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    parts = diag.CountParts(
        counts=np.asarray([[1, 2, 3], [4, 5, 6]], dtype=np.int64),
        eta=eta,
        probabilities=probabilities,
        depths=np.asarray([6.0, 15.0]),
    )
    np.testing.assert_array_equal(diag.transform("eta", parts, dispersion=0.1), eta)
    expected_logp = eta - (
        eta.max(axis=1, keepdims=True)
        + np.log(np.exp(eta - eta.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True))
    )
    np.testing.assert_allclose(
        diag.transform("logp", parts, dispersion=0.1), expected_logp, rtol=1e-12
    )
    np.testing.assert_array_equal(
        diag.transform("meanmap", parts, dispersion=0.1), np.log1p(1e4 * probabilities)
    )


def test_transform_pearson_matches_hand_values_and_rejects_zero_rows() -> None:
    """Check analytic Pearson residuals, clipping, zero genes, and zero-row failure (D4)."""
    counts = np.asarray([[10, 0, 0, 0], [0, 20, 5, 0], [2, 3, 0, 0]], dtype=np.int64)
    parts = diag.CountParts(
        counts=counts,
        eta=np.zeros((3, 4)),
        probabilities=np.full((3, 4), 0.25),
        depths=counts.sum(axis=1).astype(float),
    )
    result = diag.transform("pearson", parts, dispersion=0.079027)
    row_sums = counts.sum(axis=1).astype(float)
    p_hat = counts.sum(axis=0) / row_sums.sum()
    mu = row_sums[:, None] * p_hat
    raw = np.divide(counts - mu, np.sqrt(mu + mu**2 / 100), out=np.zeros_like(mu), where=mu > 0)
    expected = np.clip(raw, -np.sqrt(3), np.sqrt(3))
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)
    assert result[0, 0] == pytest.approx(np.sqrt(3))
    assert np.all(result[:, 3] == 0)
    zero_parts = replace(parts, counts=np.vstack([np.zeros(4, dtype=np.int64), counts[1:]]))
    with pytest.raises(ValueError):
        diag.transform("pearson", zero_parts, dispersion=0.079027)


def test_transform_shiftlog_matches_hand_formula_and_rejects_invalid_inputs() -> None:
    """Check shifted-log pseudo-count, dispersion validation, and zero-row failure (D5)."""
    parts = diag.CountParts(
        counts=np.asarray([[10, 0, 0, 0], [0, 20, 5, 0], [2, 3, 0, 0]], dtype=np.int64),
        eta=np.zeros((3, 4)),
        probabilities=np.full((3, 4), 0.25),
        depths=np.asarray([10.0, 25.0, 5.0]),
    )
    y0 = 1 / (4 * 0.079027)
    size = parts.counts.sum(axis=1) / parts.counts.sum(axis=1).mean()
    expected = np.log(parts.counts / size[:, None] + y0)
    np.testing.assert_allclose(diag.transform("shiftlog", parts, dispersion=0.079027), expected)
    with pytest.raises(ValueError):
        diag.transform("shiftlog", parts, dispersion=0.0)
    with pytest.raises(ValueError):
        diag.transform(
            "shiftlog", replace(parts, counts=np.zeros((3, 4), dtype=np.int64)), dispersion=0.079027
        )


def test_simulate_counts_replicate_reproduces_simstudy_counts_pipeline() -> None:
    """Check latent data, truth, log1p X, and masks against simstudy (D6)."""
    scenario = _scenario()
    baseline = _base_log_expr(scenario.n_genes)
    expected = simstudy.simulate_replicate(
        scenario, rng=np.random.default_rng(7), base_log_expr=baseline
    )
    actual = diag.simulate_counts_replicate(
        scenario, rng=np.random.default_rng(7), base_log_expr=baseline
    )
    pd.testing.assert_frame_equal(actual.obs, expected.obs)
    assert actual.truth == expected.truth
    assert actual.truth_pop == expected.truth_pop
    np.testing.assert_array_equal(actual.arms["log1p"].X, expected.X)
    pooled, _ = progress.pooled_variance(actual.x_all["log1p"], actual.obs["label"].to_numpy())
    np.testing.assert_array_equal(actual.keep["log1p"], pooled > 0)


def test_true_junction_points_match_population_truth_oracle() -> None:
    """Check deterministic centroid-line points project to population s_oracle (D7, M7)."""
    scenario, rep = _counts_rep()
    displacements = dict(rep.trajectory.displacement)
    displacements["r1"] = displacements["r1"] + 0.3
    trajectory = replace(rep.trajectory, displacement=displacements)
    bounds = simstudy.windows(scenario.window_width, rep.centres)
    start, end = diag.true_junction_points(rep.lineage, trajectory, bounds)
    truth = simstudy._population_truth(rep.lineage, trajectory, bounds)
    latent_rows = []
    node_rows = []
    for lo, hi in bounds:
        times = lo + (np.arange(simstudy.POP_GRID) + 0.5) * (hi - lo) / simstudy.POP_GRID
        for node_name, node in rep.lineage.items():
            alive = (node.birth <= times) & (times < node.division)
            phase = (times[alive] - node.birth) / (node.division - node.birth)
            if phase.size:
                latent_rows.append(simulate.position(trajectory, node_name, phase))
                node_rows.extend([node_name] * phase.size)
    population_latent = np.vstack(latent_rows)
    query = population_latent[np.asarray(node_rows) == "r0"].mean(axis=0)
    np.testing.assert_allclose(
        progress.project_s(query, start, end), truth["s_oracle"], rtol=1e-12, atol=0
    )


def test_junction_image_eta_is_exact_and_count_image_matches_meanmap_limit() -> None:
    """Check eta's no-draw image and high-depth log1p image (D8, M1)."""
    scenario, rep = _counts_rep()
    point = rep.latent[0]
    eta_image = diag.junction_image(point, "eta", scenario, rep.base_log_expr, n_cells=20, rng=None)
    np.testing.assert_array_equal(eta_image, rep.base_log_expr + scenario.counts_sigma * point)
    untouched = np.random.default_rng(7)
    before = untouched.random()
    untouched = np.random.default_rng(7)
    diag.junction_image(point, "eta", scenario, rep.base_log_expr, n_cells=20, rng=untouched)
    assert untouched.random() == before
    high_depth = replace(scenario, depth_median=1e9, depth_log_sd=0.0, dispersion=0.0)
    actual_rng = np.random.default_rng(7)
    image = diag.junction_image(
        point, "log1p", high_depth, rep.base_log_expr, n_cells=2000, rng=actual_rng
    )
    manual_rng = np.random.default_rng(7)
    noise = manual_rng.standard_normal((2000, scenario.n_genes))
    eta = rep.base_log_expr + scenario.counts_sigma * (point + noise)
    probabilities = np.exp(eta - eta.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    expected = np.log1p(1e4 * probabilities).mean(axis=0)
    np.testing.assert_allclose(image, expected, atol=1e-3, rtol=0)


def test_junction_image_logp_and_meanmap_replay_eta_draws() -> None:
    """Check Monte Carlo logp and meanmap images and reject non-image arms (D8b)."""
    scenario, rep = _counts_rep()
    point = rep.latent[0]
    for arm in ("logp", "meanmap"):
        rng = np.random.default_rng(7)
        actual = diag.junction_image(point, arm, scenario, rep.base_log_expr, n_cells=20, rng=rng)
        manual_rng = np.random.default_rng(7)
        eta = rep.base_log_expr + scenario.counts_sigma * (
            point + manual_rng.standard_normal((20, scenario.n_genes))
        )
        probs = np.exp(eta - eta.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        expected = (
            eta
            - (
                eta.max(axis=1, keepdims=True)
                + np.log(np.exp(eta - eta.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True))
            )
            if arm == "logp"
            else np.log1p(1e4 * probs)
        ).mean(axis=0)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)
    with pytest.raises(ValueError):
        diag.junction_image(
            point, "pearson", scenario, rep.base_log_expr, n_cells=20, rng=np.random.default_rng(7)
        )


def test_point_s_matches_unchanged_analyzer_for_every_arm_and_variant() -> None:
    """Check point_s against analyze_replicate for both frozen variants (D9)."""
    scenario, rep = _counts_rep()
    for arm in diag.ARMS:
        analysis_rep = rep.arms[arm]
        if analysis_rep.X is None:
            continue
        for variant in simstudy.VARIANTS:
            actual, reason = diag.point_s(
                analysis_rep.X,
                analysis_rep.obs["label"].to_numpy(),
                analysis_rep.obs["unit"].to_numpy(),
                analysis_rep.lineage,
                variant=variant,
            )
            rows = simstudy.analyze_replicate(
                analysis_rep,
                scenario,
                variant=variant,
                metric="noise_shrink",
                space="fixed4",
                n_boot=2,
                rng=np.random.default_rng(7),
            )
            expected = float(rows.loc[rows["target"] == "s", "estimate"].iloc[0])
            assert reason == str(rows.loc[rows["target"] == "s", "reason"].iloc[0])
            if np.isnan(expected):
                assert np.isnan(actual)
            else:
                assert actual == pytest.approx(expected, rel=1e-12, abs=0)


def test_point_s_given_junctions_uses_supplied_variance_and_none_variant() -> None:
    """Check projected r0 query, supplied variance, and variant validation (D9b, M8)."""
    scenario, rep = _counts_rep()
    arm_rep = rep.arms["log1p"]
    assert arm_rep.X is not None
    var_est = progress.metric_variance(arm_rep.X, arm_rep.obs["label"].to_numpy(), "noise").var
    var = var_est * 1.7
    start = np.linspace(-0.2, 0.3, arm_rep.X.shape[1])
    end = np.linspace(0.4, 0.9, arm_rep.X.shape[1])
    actual, reason = diag.point_s(
        arm_rep.X,
        arm_rep.obs["label"].to_numpy(),
        arm_rep.obs["unit"].to_numpy(),
        arm_rep.lineage,
        variant="none",
        var=var,
        junctions=(start, end),
    )
    Z = progress.whiten(arm_rep.X, var)
    basis = subspace.centroid_basis(
        Z, arm_rep.obs["label"].to_numpy(), list(arm_rep.lineage), rule="fixed", value=4
    )
    expected = float(
        progress.project_s(
            Z[arm_rep.obs["label"].to_numpy() == "r0"].mean(axis=0) @ basis.V,
            progress.whiten(start, var) @ basis.V,
            progress.whiten(end, var) @ basis.V,
        )
    )
    assert reason == ""
    assert actual == pytest.approx(expected, rel=1e-12, abs=0)
    with pytest.raises(ValueError):
        diag.point_s(
            arm_rep.X,
            arm_rep.obs["label"].to_numpy(),
            arm_rep.obs["unit"].to_numpy(),
            arm_rep.lineage,
            variant="within",
            junctions=(start, end),
        )
    with pytest.raises(ValueError):
        diag.point_s(
            arm_rep.X,
            arm_rep.obs["label"].to_numpy(),
            arm_rep.obs["unit"].to_numpy(),
            arm_rep.lineage,
            variant="none",
        )


def test_ladder_rows_records_oracle_variance_failure_and_slices_images() -> None:
    """Check oracle_var_zero and full-length image slicing by the large keep mask (D10, M17)."""
    scenario, rep = _counts_rep()
    large = diag.large_sample(rep, scenario, n_units=10, rng=np.random.default_rng(9))
    x_all = dict(large.x_all)
    keep = dict(large.keep)
    arms = dict(large.arms)
    mask = rep.keep["log1p"]
    mutated = x_all["log1p"].copy()
    selected = np.flatnonzero(mask)
    mutated[:, selected[8]] = 0.0
    x_all["log1p"] = mutated
    keep["log1p"] = np.zeros_like(keep["log1p"], dtype=bool)
    keep["log1p"][selected[:8]] = True
    arms["log1p"] = replace(arms["log1p"], X=mutated[:, keep["log1p"]], reason="")
    large = replace(large, x_all=x_all, keep=keep, arms=arms)
    images = {
        (arm, endpoint): (
            np.arange(scenario.n_genes, dtype=float)
            if endpoint == "start"
            else np.arange(scenario.n_genes, dtype=float) ** 2
        )
        for arm in diag.IMAGE_ARMS
        for endpoint in ("start", "end")
    }
    rows = diag.ladder_rows(rep, large, scenario, images)
    assert len(rows) == 6 * 2 * 3 + 4
    oracle = rows.loc[(rows["arm"] == "log1p") & (rows["step"] == "oracle_sigma")]
    assert set(oracle["reason"]) == {"oracle_var_zero"}
    image_rows = rows.loc[
        (rows["arm"] == "log1p") & (rows["step"] == "large_n_latent_junction_image")
    ]
    assert len(image_rows) == 1
    assert image_rows["reason"].eq("").all()
    assert image_rows["estimate"].notna().all()


def test_ladder_rows_propagates_in_data_and_large_only_filter_failures() -> None:
    """Check failed-filter reasons and in-data consistency checks (D10b)."""
    scenario, rep = _counts_rep()
    large = diag.large_sample(rep, scenario, n_units=10, rng=np.random.default_rng(9))
    images = {
        (arm, endpoint): np.arange(scenario.n_genes, dtype=float)
        for arm in diag.IMAGE_ARMS
        for endpoint in ("start", "end")
    }

    failed_arms = dict(rep.arms)
    failed_arms["log1p"] = replace(failed_arms["log1p"], X=None, reason="in_data_filter")
    failed_rep = replace(rep, arms=failed_arms)
    failed_rows = diag.ladder_rows(failed_rep, large, scenario, images)
    failed_log1p = failed_rows.loc[failed_rows["arm"] == "log1p"]
    assert set(failed_log1p["reason"]) == {"in_data_filter"}
    raw = pd.DataFrame(
        [
            {
                "arm": row["arm"],
                **_full_row(
                    scenario=row["scenario"],
                    replicate=int(row["replicate"]),
                    variant=row["variant"],
                    estimate=float(row["estimate"]),
                ),
            }
            for _, row in failed_rows.loc[failed_rows["step"] == "in_data"].iterrows()
        ]
    )
    diag.check_in_data(raw, failed_rows)

    large_failed_arms = dict(large.arms)
    large_failed_arms["log1p"] = replace(large_failed_arms["log1p"], X=None, reason="large_filter")
    large_failed = replace(large, arms=large_failed_arms)
    large_failed_rows = diag.ladder_rows(rep, large_failed, scenario, images)
    large_log1p = large_failed_rows.loc[large_failed_rows["arm"] == "log1p"]
    oracle = large_log1p.loc[large_log1p["step"] == "oracle_sigma"]
    assert oracle["reason"].eq("").all()
    assert np.isfinite(oracle["estimate"].to_numpy(dtype=float)).all()
    assert (
        large_log1p.loc[large_log1p["step"] == "large_n", "reason"].eq("large_large_filter").all()
    )
    assert (
        large_log1p.loc[large_log1p["step"] == "large_n_latent_junction_image", "reason"]
        .eq("large_large_filter")
        .all()
    )
    raw_large = pd.DataFrame(
        [
            {
                "arm": row["arm"],
                **_full_row(
                    scenario=row["scenario"],
                    replicate=int(row["replicate"]),
                    variant=row["variant"],
                    estimate=float(row["estimate"]),
                ),
            }
            for _, row in large_failed_rows.loc[large_failed_rows["step"] == "in_data"].iterrows()
        ]
    )
    diag.check_in_data(raw_large, large_failed_rows)


def test_screen_uses_truth_pop_and_respects_persistence_and_candidate_order() -> None:
    """Check screen statistics, all outcome branches, and individual criteria (D11, M9-M12, M16)."""
    reps, pairs, _ = _raw_screen_tables(n_rep=6, eta_error=0.0, eta_late=False)
    result = diag.screen(
        reps, pairs, pd.DataFrame(), n_rep=6, seed=7, make_rng=np.random.default_rng
    )
    assert result["screen"]["label"].eq("exploratory").all()
    assert result["outcome"].iloc[0]["label"] == "exploratory"
    assert result["outcome"].iloc[0]["outcome"] == "advance:pearson,shiftlog"
    assert result["singles_summary"].loc[
        (result["singles_summary"]["arm"] == "eta")
        & (result["singles_summary"]["variant"] == "next_generation"),
        "median_err",
    ].iloc[0] == pytest.approx(0.0)
    reps_pivot, _, _ = _raw_screen_tables(n_rep=6, eta_error=0.11, eta_late=True)
    assert (
        diag.screen(
            reps_pivot, pairs, pd.DataFrame(), n_rep=6, seed=7, make_rng=np.random.default_rng
        )["outcome"].iloc[0]["outcome"]
        == "pivot_intrinsic"
    )
    reps_intrinsic_no_miss, pairs_intrinsic_no_miss, _ = _raw_screen_tables(
        n_rep=6, eta_error=0.11, eta_late=False
    )
    assert (
        diag.screen(
            reps_intrinsic_no_miss,
            pairs_intrinsic_no_miss,
            pd.DataFrame(),
            n_rep=6,
            seed=7,
            make_rng=np.random.default_rng,
        )["outcome"].iloc[0]["outcome"]
        == "advance:pearson,shiftlog"
    )
    reps_middle, _, _ = _raw_screen_tables(
        n_rep=6, candidate_errors={"pearson": 0.1, "shiftlog": 0.1}
    )
    assert (
        diag.screen(
            reps_middle, pairs, pd.DataFrame(), n_rep=6, seed=7, make_rng=np.random.default_rng
        )["outcome"].iloc[0]["outcome"]
        == "middle"
    )
    reps_one, _, _ = _raw_screen_tables(
        n_rep=6, candidate_errors={"pearson": 0.01, "shiftlog": 0.1}
    )
    assert (
        diag.screen(
            reps_one, pairs, pd.DataFrame(), n_rep=6, seed=7, make_rng=np.random.default_rng
        )["outcome"].iloc[0]["outcome"]
        == "advance:pearson"
    )
    truth_swap = reps.copy()
    truth_swap.loc[truth_swap["arm"] == "pearson", "truth"] = (
        truth_swap.loc[truth_swap["arm"] == "pearson", "truth_pop"] + 100
    )
    assert (
        diag.screen(
            truth_swap, pairs, pd.DataFrame(), n_rep=6, seed=7, make_rng=np.random.default_rng
        )["outcome"].iloc[0]["outcome"]
        == "advance:pearson,shiftlog"
    )
    late_swap = reps.copy()
    late_swap.loc[late_swap["arm"] == "eta", "post_lo"] = 0.1
    late_swap.loc[late_swap["arm"] == "eta", "post_hi"] = 1.0
    assert (
        diag.screen(
            late_swap, pairs, pd.DataFrame(), n_rep=6, seed=7, make_rng=np.random.default_rng
        )["outcome"].iloc[0]["outcome"]
        == "advance:pearson,shiftlog"
    )
    large_depth_fail = reps.copy()
    large_depth_fail.loc[
        (large_depth_fail["arm"] == "pearson")
        & (large_depth_fail["scenario"] == "cole_counts_L70_large_depth"),
        "estimate",
    ] += 0.1
    assert (
        diag.screen(
            large_depth_fail, pairs, pd.DataFrame(), n_rep=6, seed=7, make_rng=np.random.default_rng
        )["outcome"].iloc[0]["outcome"]
        == "advance:shiftlog"
    )


def test_screen_each_criterion_fails_alone_and_persistence_requires_late_misses() -> None:
    """Check each candidate criterion and each persistence failure mode independently (D11)."""

    def assert_only_false(result: dict[str, pd.DataFrame], candidate: str, criterion: str) -> None:
        rows = result["screen"].loc[result["screen"]["candidate"] == candidate]
        assert not bool(rows.loc[rows["criterion"] == criterion, "met"].iloc[0])
        other = rows.loc[~rows["criterion"].eq(criterion), "met"]
        assert other.all()

    cases = (
        ({"finite_failure_arm": "pearson"}, "finite_rows"),
        ({"coverage": False, "coverage_arm": "pearson"}, "coverage"),
        ({"pair_bias": {"pearson": 0.1, "shiftlog": 0.0, "log1p": 0.0}}, "pair_bias"),
        ({"near_floor_arm": "all"}, "near_pairing"),
        ({"near_rate_arm": "pearson"}, "near_pairing"),
        ({"theta10_location_arm": "pearson"}, "location"),
    )
    for changes, criterion in cases:
        reps, pairs, _ = _raw_screen_tables(n_rep=6, **changes)
        result = diag.screen(
            reps, pairs, pd.DataFrame(), n_rep=6, seed=7, make_rng=np.random.default_rng
        )
        assert_only_false(result, "pearson", criterion)
        expected_outcome = (
            "middle" if changes.get("near_floor_arm") == "all" else "advance:shiftlog"
        )
        assert result["outcome"].iloc[0]["outcome"] == expected_outcome

    balanced_reps, balanced_pairs, _ = _raw_screen_tables(
        n_rep=6, eta_error=0.11, eta_balanced_misses=True
    )
    balanced = diag.screen(
        balanced_reps,
        balanced_pairs,
        pd.DataFrame(),
        n_rep=6,
        seed=7,
        make_rng=np.random.default_rng,
    )
    persistence = (
        balanced["screen"]
        .loc[balanced["screen"]["criterion"] == "persistence_before_counting"]
        .iloc[0]
    )
    assert not bool(persistence["met"])
    eta_summary = balanced["singles_summary"].loc[
        (balanced["singles_summary"]["arm"] == "eta")
        & (balanced["singles_summary"]["variant"] == "next_generation")
        & balanced["singles_summary"]["scenario"].isin(("cole_counts_L47", "cole_counts_L110"))
    ]
    assert (eta_summary["median_err"] >= 0.10).all()
    assert (eta_summary["late_miss"] == eta_summary["early_miss"]).all()
    assert (eta_summary["late_miss"] > 0).all()

    no_miss_reps, no_miss_pairs, _ = _raw_screen_tables(n_rep=6, eta_error=0.11)
    no_miss = diag.screen(
        no_miss_reps,
        no_miss_pairs,
        pd.DataFrame(),
        n_rep=6,
        seed=7,
        make_rng=np.random.default_rng,
    )
    no_miss_persistence = (
        no_miss["screen"]
        .loc[no_miss["screen"]["criterion"] == "persistence_before_counting"]
        .iloc[0]
    )
    assert not bool(no_miss_persistence["met"])


def test_pairs_summary_bias_diff_matches_bias_result_and_empty_strata() -> None:
    """Check stratified bias bootstrap points and empty-offset behavior (D12)."""
    reps, pairs, _ = _raw_screen_tables(n_rep=3)
    pairs = pairs.loc[(pairs["arm"] == "pearson") | (pairs["arm"] == "gaussian")].copy()
    requested: list[list[int]] = []

    def recording_rng(key: list[int]) -> np.random.Generator:
        requested.append(key)
        return np.random.default_rng(key)

    result = diag.screen(reps, pairs, pd.DataFrame(), n_rep=3, seed=7, make_rng=recording_rng)
    assert [9101, 0, 1, 4, 7] in requested
    assert "bias_state" not in result["pairs_summary"]
    row = (
        result["pairs_summary"]
        .loc[
            (result["pairs_summary"]["platform"] == "P47")
            & (result["pairs_summary"]["arm"] == "pearson")
            & (result["pairs_summary"]["variant"] == "next_generation")
        ]
        .iloc[0]
    )
    names = [f"P47_d{offset}" for offset in (0, 10, 20, 25)]
    errors_a, errors_b, _ = vgate_prereg._pair_strata(pairs, names, "next_generation")
    point, *_ = vgate_prereg._bias_result(
        errors_a, errors_b, required=12, make_rng=np.random.default_rng, key=[9101, 0, 1, 4, 7]
    )
    assert row["bias_diff"] == pytest.approx(point)
    empty = pairs.loc[~pairs["pair"].str.startswith("P70")]
    empty_result = diag.screen(
        reps, empty, pd.DataFrame(), n_rep=3, seed=7, make_rng=np.random.default_rng
    )
    assert np.isnan(
        empty_result["pairs_summary"]
        .loc[empty_result["pairs_summary"]["platform"] == "P70", "bias_diff"]
        .iloc[0]
    )


def test_stream_key_and_script_use_one_bootstrap_key_per_arm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check stream validation and equal per-config bootstrap keys across arms (D13)."""
    assert diag.stream_key(30, 2, 9, 7) == [30, 2, 9, 7]
    with pytest.raises(ValueError):
        diag.stream_key(-1, 0, 0, 7)
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "scripts"))
    script = importlib.import_module("diag0b3")
    original = script.np.random.default_rng
    requested: list[list[int]] = []

    def recording(key: Any) -> np.random.Generator:
        if isinstance(key, (list, tuple, np.ndarray)):
            requested.append([int(value) for value in key])
        return original(key)

    monkeypatch.setattr(script.np.random, "default_rng", recording)
    scenario = _scenario(n_genes=12, n_units=2)
    script._run_counts_replicate(
        scenario,
        stream_index=30,
        replicate=0,
        seed=7,
        n_boot=2,
        base_log_expr=_base_log_expr(scenario.n_genes),
    )
    for config_id in (8, 10):
        key = [30, 0, 1 + config_id, 7]
        assert requested.count(key) == len(diag.ARMS)
    bootstrap_keys = [key for key in requested if key[2] in (9, 11)]
    assert set(map(tuple, bootstrap_keys)) == {(30, 0, 9, 7), (30, 0, 11, 7)}


def test_check_in_data_rejects_a_relative_mismatch() -> None:
    """Check in-data ladder consistency and its relative tolerance (D14, M14)."""
    row = _full_row(scenario="x", replicate=0, variant="within", estimate=0.5)
    replicates = pd.DataFrame([{"arm": "log1p", **row}, {"arm": "gaussian", **row}])
    ladder = pd.DataFrame(
        [
            {
                "scenario": "x",
                "replicate": 0,
                "arm": "log1p",
                "variant": "within",
                "step": "in_data",
                "estimate": 0.5,
            }
        ]
    )
    diag.check_in_data(replicates, ladder)
    with pytest.raises(ValueError, match="missing ladder"):
        diag.check_in_data(replicates, ladder.iloc[0:0])
    with pytest.raises(ValueError, match="duplicate keys"):
        diag.check_in_data(replicates, pd.concat([ladder, ladder], ignore_index=True))
    ladder.loc[0, "estimate"] = 0.5000000005
    with pytest.raises(ValueError):
        diag.check_in_data(replicates, ladder)


def test_simulate_counts_pair_reuses_a_and_shared_b_draw_order() -> None:
    """Check pair A identity and B latent, observations, and log1p X against simstudy (D15, M18)."""
    a = _scenario(name="nominal", platform="gaussian", counts_base="normal")
    b = _scenario(name="cole_counts_L70", segment_length=70.0)
    pair = simstudy.PairScenario("P70_d0", a, b, 0.0)
    baseline = _base_log_expr(b.n_genes)
    expected_a, expected_b = simstudy.simulate_pair(
        pair, rng=np.random.default_rng(7), base_log_expr_b=baseline
    )
    actual_a, actual_b = diag.simulate_counts_pair(
        pair, rng=np.random.default_rng(7), base_log_expr_b=baseline
    )
    pd.testing.assert_frame_equal(actual_a.obs, expected_a.obs)
    assert actual_a.truth == expected_a.truth
    np.testing.assert_array_equal(actual_a.X, expected_a.X)
    pd.testing.assert_frame_equal(actual_b.obs, expected_b.obs)
    np.testing.assert_array_equal(actual_b.arms["log1p"].X, expected_b.X)


def test_pairs_summary_pairing_counts_match_vgate_evaluate_fixture() -> None:
    """Check n_near and k_near against evaluate's pooled pairing rows (D16)."""
    reps, pairs, _ = _raw_screen_tables(n_rep=3)
    result = diag.screen(
        reps, pairs, pd.DataFrame(), n_rep=3, seed=7, make_rng=np.random.default_rng
    )
    single = pd.DataFrame([_full_row(scenario="nominal", replicate=0, variant="within")])
    evaluate = vgate_prereg.evaluate(
        single,
        pairs.loc[pairs["arm"].isin(("gaussian", "log1p"))].drop(columns=["arm"]),
        pd.DataFrame(),
        n_rep=3,
        seed=7,
        make_rng=np.random.default_rng,
    )
    evaluated = (
        evaluate["pairing"]
        .loc[
            (evaluate["pairing"]["platform"] == "P47")
            & (evaluate["pairing"]["variant"] == "next_generation")
            & (evaluate["pairing"]["metric"] == "noise_shrink")
            & (evaluate["pairing"]["space"] == "fixed4")
            & (evaluate["pairing"]["scope"] == "pooled")
            & (evaluate["pairing"]["set"] == "correct")
        ]
        .iloc[0]
    )
    actual = (
        result["pairs_summary"]
        .loc[
            (result["pairs_summary"]["platform"] == "P47")
            & (result["pairs_summary"]["arm"] == "log1p")
            & (result["pairs_summary"]["variant"] == "next_generation")
        ]
        .iloc[0]
    )
    assert actual["n_near"] == evaluated["n_near"]
    assert actual["k_near"] == evaluated["k_near"]
    mismatch = pairs.copy()
    mismatch.loc[
        (mismatch["arm"] == "pearson")
        & (mismatch["pair"] == "P110_d0")
        & (mismatch["dataset"] == "B")
        & (mismatch["variant"] == "next_generation"),
        "truth_pop",
    ] = 0.2
    with pytest.raises(ValueError, match="n_near differs"):
        diag.screen(reps, mismatch, pd.DataFrame(), n_rep=3, seed=7, make_rng=np.random.default_rng)
