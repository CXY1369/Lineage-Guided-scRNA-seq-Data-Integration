"""Test simulator output through landmark estimation and clock posteriors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lgi.landmarks import (
    TAU_WIDTH,
    Cluster,
    estimate_junction,
    segment_s,
    tau_posterior,
    tau_prior,
)
from lgi.progress import metric_variance, whiten
from lgi.simulate import (
    binary_lineage,
    division_point,
    platform_gaussian,
    sample_snapshot,
    simulate_trajectory,
)


def _clusters(latent: np.ndarray, obs: pd.DataFrame) -> dict[str, Cluster]:
    """Build one whitened cluster per lineage node from snapshot metadata."""
    return {
        node: Cluster(
            latent[obs["node"].to_numpy() == node],
            obs.loc[obs["node"] == node, "unit"].to_numpy(),
        )
        for node in sorted(obs["node"].unique())
    }


def _estimate_all(
    latent: np.ndarray,
    obs: pd.DataFrame,
    *,
    shrink: bool,
) -> tuple[float, float, float]:
    """Whiten an expression matrix and estimate both root junction variants and s."""
    variance = metric_variance(
        latent,
        obs["node"].to_numpy(),
        "noise",
        shrink=shrink,
    ).var
    whitened = whiten(latent, variance)
    clusters = _clusters(whitened, obs)
    start_within = estimate_junction(
        clusters["r"],
        clusters["r0"],
        clusters["r1"],
        variant="within",
    )
    start_next = estimate_junction(
        clusters["r"],
        clusters["r0"],
        clusters["r1"],
        variant="next_generation",
        grandchildren=((clusters["r00"], clusters["r01"]), (clusters["r10"], clusters["r11"])),
    )
    end = estimate_junction(
        clusters["r0"],
        clusters["r00"],
        clusters["r01"],
        variant="within",
    )
    query_mean = clusters["r0"].cells.mean(axis=0)
    progress = segment_s(query_mean, start_within, end)
    return start_within.tau, start_next.tau, progress


def test_affine_platform_invariance_across_landmarks() -> None:
    """Check F8 invariance through metric variance, junctions, and segment progress (U4.1)."""
    genes = 30
    lineage = binary_lineage([20.0, 20.0, 20.0])
    rng_sim = np.random.default_rng(3)
    trajectory = simulate_trajectory(
        lineage,
        genes,
        segment_length=50.0,
        divergence_deg=30.0,
        curvature=0.0,
        rng=rng_sim,
    )
    latent, obs = sample_snapshot(
        lineage,
        trajectory,
        [(12.0, 16.0), (24.0, 28.0), (44.0, 48.0)],
        8,
        drop_prob=0.0,
        rng=rng_sim,
    )
    rng_par = np.random.default_rng(9)
    a = np.exp(rng_par.normal(0.0, 1.0, genes))
    b = rng_par.normal(0.0, 3.0, genes)
    sigma = np.exp(rng_par.normal(0.0, 0.5, genes))
    X1 = platform_gaussian(latent, sigma, rng=np.random.default_rng(4))
    X2 = platform_gaussian(
        latent,
        sigma,
        a=a,
        b=b,
        rng=np.random.default_rng(4),
    )
    X3 = platform_gaussian(
        latent,
        sigma,
        a=np.full(genes, 2.5),
        rng=np.random.default_rng(4),
    )

    first_no_shrink = _estimate_all(X1, obs, shrink=False)
    second_no_shrink = _estimate_all(X2, obs, shrink=False)
    first_shrink = _estimate_all(X1, obs, shrink=True)
    third_shrink = _estimate_all(X3, obs, shrink=True)
    np.testing.assert_allclose(first_no_shrink, second_no_shrink, atol=1e-10, rtol=0)
    np.testing.assert_allclose(first_shrink, third_shrink, atol=1e-10, rtol=0)


def test_low_noise_landmark_recovery() -> None:
    """Check both junction variants recover noise-free tau at low noise (U4.2)."""
    lineage = binary_lineage([20.0, 20.0, 20.0])
    for seed in range(5):
        rng_sim = np.random.default_rng(seed)
        trajectory = simulate_trajectory(
            lineage,
            20,
            segment_length=1000.0,
            divergence_deg=30.0,
            curvature=0.0,
            rng=rng_sim,
        )
        latent, obs = sample_snapshot(
            lineage,
            trajectory,
            [(12.0, 16.0), (24.0, 28.0), (44.0, 48.0)],
            20,
            drop_prob=0.0,
            rng=rng_sim,
        )
        expression = platform_gaussian(latent, np.ones(20), rng=rng_sim)
        variance = metric_variance(
            expression,
            obs["node"].to_numpy(),
            "noise",
            shrink=False,
        ).var
        whitened = whiten(expression, variance)
        clusters = _clusters(whitened, obs)
        start_within = estimate_junction(
            clusters["r"], clusters["r0"], clusters["r1"], variant="within"
        )
        start_next = estimate_junction(
            clusters["r"],
            clusters["r0"],
            clusters["r1"],
            variant="next_generation",
            grandchildren=((clusters["r00"], clusters["r01"]), (clusters["r10"], clusters["r11"])),
        )
        truth_clusters = _clusters(latent, obs)
        mother_centroid = truth_clusters["r"].cells.mean(axis=0)
        daughter_midpoint = (
            truth_clusters["r0"].cells.mean(axis=0) + truth_clusters["r1"].cells.mean(axis=0)
        ) / 2
        edge = daughter_midpoint - mother_centroid
        true_tau = float((division_point(trajectory, "r") - mother_centroid) @ edge / (edge @ edge))
        assert abs(start_within.tau - true_tau) < 0.02
        assert abs(start_next.tau - true_tau) < 0.02
        assert start_within.variant == "within"
        assert start_next.variant == "next_generation"
        assert start_within.tau != start_next.tau


def test_misspecified_clock_prior_has_finite_posterior() -> None:
    """Check a finite posterior from F6 geometry and a misspecified prior (U4.3)."""
    B = np.array([1.0, -1.0, 0.5, 2.0])
    vm = np.array([2.0, 0.0, 0.0, 0.0])
    w = np.array([0.0, 2.0, 0.0, 0.0])
    v1 = vm + w
    v2 = vm - w
    mother = Cluster(
        np.array([B + t * vm for t in (-0.5, -0.4, -0.3)]),
        np.array(["e1", "e2", "e3"]),
    )
    d1 = Cluster(
        np.array([B + u * v1 for u in (0.2, 0.3, 0.4)]),
        np.array(["e1", "e2", "e3"]),
    )
    d2 = Cluster(
        np.array([B + u * v2 for u in (0.25, 0.3, 0.35)]),
        np.array(["e1", "e2", "e3"]),
    )
    junction = estimate_junction(mother, d1, d2, variant="within")
    prior = tau_prior((0.0, 0.1), (0.9, 1.0))
    posterior = tau_posterior(prior, junction.tau, 0.05)
    assert np.all(np.isfinite(posterior.pdf))
    assert np.sum(posterior.pdf) * TAU_WIDTH == pytest.approx(1.0, abs=1e-12)
    assert posterior.q025 <= posterior.mean <= posterior.q975
