"""Test seeded lineage simulation, platform transforms, and label corruption."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lgi.simulate import (
    SimNode,
    Trajectory,
    binary_lineage,
    contaminate_labels,
    division_point,
    log_normalize,
    platform_counts,
    platform_gaussian,
    position,
    sample_dense,
    sample_snapshot,
    shuffle_labels_within_generation,
    simulate_trajectory,
    state_bias,
    swap_sister_labels,
)


def _trajectory(n_genes: int = 8) -> tuple[dict[str, SimNode], Trajectory]:
    """Build a small deterministic lineage and trajectory fixture."""
    lineage = binary_lineage([10.0, 10.0, 10.0])
    trajectory = simulate_trajectory(
        lineage,
        n_genes,
        segment_length=40.0,
        divergence_deg=30.0,
        curvature=0.2,
        rng=np.random.default_rng(0),
    )
    return lineage, trajectory


def test_binary_lineage_builds_ordered_full_tree() -> None:
    """Check node names, timing, sisters, generations, and validation (U3.1)."""
    lineage = binary_lineage([10.0, 12.0, 15.0])

    assert list(lineage) == ["r", "r0", "r1", "r00", "r01", "r10", "r11"]
    assert len(lineage) == 7
    assert lineage["r1"].parent == "r"
    assert lineage["r1"].sister == "r0"
    assert lineage["r1"].generation == 1
    assert lineage["r1"].birth == 10.0
    assert lineage["r1"].division == 22.0
    assert lineage["r01"].parent == "r0"
    assert lineage["r01"].birth == 22.0
    assert lineage["r01"].division == 37.0
    assert lineage["r01"].sister == "r00"
    assert lineage["r01"].generation == 2
    assert lineage["r00"].children == ()
    assert lineage["r11"].children == ()
    with pytest.raises(ValueError, match="positive"):
        binary_lineage([10.0, 0.0])


def test_simulate_trajectory_has_branching_geometry() -> None:
    """Check segment lengths, divergence, starts, bends, and endpoint positions (U3.2)."""
    lineage, trajectory = _trajectory(50)
    theta = np.cos(np.deg2rad(30.0))

    for name, displacement in trajectory.displacement.items():
        assert np.linalg.norm(displacement) == pytest.approx(40.0, abs=1e-10)
        assert np.dot(displacement, trajectory.bend[name]) == pytest.approx(0.0, abs=1e-10)
        assert np.linalg.norm(trajectory.bend[name]) == pytest.approx(8.0, abs=1e-10)
        np.testing.assert_allclose(
            position(trajectory, name, 0.0), trajectory.start[name], atol=1e-10, rtol=0
        )
        np.testing.assert_allclose(
            position(trajectory, name, 1.0),
            trajectory.start[name] + displacement,
            atol=1e-10,
            rtol=0,
        )
    for name, node in lineage.items():
        if not node.children:
            continue
        parent_direction = trajectory.displacement[name] / np.linalg.norm(
            trajectory.displacement[name]
        )
        children = [trajectory.displacement[child] for child in node.children]
        for child in children:
            assert np.dot(child / np.linalg.norm(child), parent_direction) == pytest.approx(
                theta, abs=1e-10
            )
        np.testing.assert_allclose(
            children[0] + children[1],
            2 * 40.0 * theta * parent_direction,
            atol=1e-10,
            rtol=0,
        )
        for child in node.children:
            np.testing.assert_array_equal(trajectory.start[child], division_point(trajectory, name))


def test_random_functions_are_deterministic_for_same_seed() -> None:
    """Check same-seed equality and different-seed latent trajectories (U3.3)."""
    lineage, trajectory = _trajectory()
    latent_snapshot, obs_snapshot = sample_snapshot(
        lineage,
        trajectory,
        [(12.0, 14.0)],
        2,
        rng=np.random.default_rng(5),
    )
    latent_snapshot_2, obs_snapshot_2 = sample_snapshot(
        lineage,
        trajectory,
        [(12.0, 14.0)],
        2,
        rng=np.random.default_rng(5),
    )
    np.testing.assert_array_equal(latent_snapshot, latent_snapshot_2)
    assert obs_snapshot.equals(obs_snapshot_2)

    latent_dense, obs_dense = sample_dense(
        lineage, trajectory, 20, (0.0, 29.9), 3, rng=np.random.default_rng(5)
    )
    latent_dense_2, obs_dense_2 = sample_dense(
        lineage, trajectory, 20, (0.0, 29.9), 3, rng=np.random.default_rng(5)
    )
    np.testing.assert_array_equal(latent_dense, latent_dense_2)
    assert obs_dense.equals(obs_dense_2)

    sigma = np.ones(8)
    gaussian = platform_gaussian(latent_snapshot, sigma, rng=np.random.default_rng(5))
    gaussian_2 = platform_gaussian(latent_snapshot, sigma, rng=np.random.default_rng(5))
    np.testing.assert_array_equal(gaussian, gaussian_2)
    bias = state_bias(
        obs_snapshot,
        8,
        nodes=["r0"],
        magnitude=1.0,
        gene_fraction=0.5,
        rng=np.random.default_rng(5),
    )
    bias_2 = state_bias(
        obs_snapshot,
        8,
        nodes=["r0"],
        magnitude=1.0,
        gene_fraction=0.5,
        rng=np.random.default_rng(5),
    )
    np.testing.assert_array_equal(bias, bias_2)
    counts = platform_counts(
        latent_snapshot,
        sigma,
        base_log_expr=np.zeros(8),
        depth_median=1000.0,
        depth_log_sd=0.0,
        dispersion=0.0,
        rng=np.random.default_rng(5),
    )
    counts_2 = platform_counts(
        latent_snapshot,
        sigma,
        base_log_expr=np.zeros(8),
        depth_median=1000.0,
        depth_log_sd=0.0,
        dispersion=0.0,
        rng=np.random.default_rng(5),
    )
    np.testing.assert_array_equal(counts, counts_2)
    swapped = swap_sister_labels(obs_snapshot, lineage, prob=0.5, rng=np.random.default_rng(5))
    swapped_2 = swap_sister_labels(obs_snapshot, lineage, prob=0.5, rng=np.random.default_rng(5))
    assert swapped.equals(swapped_2)
    shuffled = shuffle_labels_within_generation(obs_snapshot, rng=np.random.default_rng(5))
    shuffled_2 = shuffle_labels_within_generation(obs_snapshot, rng=np.random.default_rng(5))
    assert shuffled.equals(shuffled_2)
    contaminated = contaminate_labels(
        obs_snapshot,
        source_label="r0",
        target_label="r1",
        prob=0.5,
        rng=np.random.default_rng(5),
    )
    contaminated_2 = contaminate_labels(
        obs_snapshot,
        source_label="r0",
        target_label="r1",
        prob=0.5,
        rng=np.random.default_rng(5),
    )
    assert contaminated.equals(contaminated_2)

    different = simulate_trajectory(
        lineage,
        8,
        segment_length=40.0,
        divergence_deg=30.0,
        curvature=0.2,
        rng=np.random.default_rng(6),
    )
    assert not np.array_equal(trajectory.displacement["r"], different.displacement["r"])


def test_sample_snapshot_matches_alive_nodes_and_empty_drop() -> None:
    """Check snapshot ordering, phases, dtypes, and drop behavior (U3.4)."""
    lineage, trajectory = _trajectory()
    latent, obs = sample_snapshot(
        lineage,
        trajectory,
        [(2.0, 4.0), (12.0, 14.0)],
        [2, 2],
        drop_prob=0.0,
        rng=np.random.default_rng(2),
    )
    assert list(obs.index) == [f"c{i}" for i in range(len(obs))]
    assert obs["generation"].dtype == np.dtype("int64")
    assert obs["stage"].dtype == np.dtype("int64")
    assert obs["time"].dtype == np.dtype("float64")
    assert obs["phase"].dtype == np.dtype("float64")
    for row, value in zip(obs.itertuples(), latent, strict=True):
        node = lineage[row.node]
        assert node.birth <= row.time < node.division
        assert 0.0 <= row.phase < 1.0
        np.testing.assert_allclose(value, position(trajectory, row.node, row.phase))
    with pytest.raises(ValueError, match="alive"):
        sample_snapshot(lineage, trajectory, [(31.0, 32.0)], 1, rng=np.random.default_rng(2))

    empty_latent, empty_obs = sample_snapshot(
        lineage,
        trajectory,
        [(2.0, 4.0)],
        1,
        drop_prob=1.0,
        rng=np.random.default_rng(2),
    )
    assert empty_latent.shape == (0, 8)
    assert list(empty_obs.columns) == [
        "node",
        "label",
        "generation",
        "time",
        "phase",
        "unit",
        "stage",
    ]
    assert empty_obs.empty


def test_sample_dense_matches_alive_nodes_and_ranges() -> None:
    """Check dense sampling semantics, metadata, and validation (U3.4b)."""
    lineage, trajectory = _trajectory()
    latent, obs = sample_dense(
        lineage,
        trajectory,
        300,
        (0.0, 29.9),
        4,
        rng=np.random.default_rng(7),
    )
    assert list(obs.index) == [f"c{i}" for i in range(300)]
    assert set(obs["unit"]) <= {"b0", "b1", "b2", "b3"}
    assert set(obs["stage"]) == {-1}
    for row, value in zip(obs.itertuples(), latent, strict=True):
        node = lineage[row.node]
        assert node.birth <= row.time < node.division
        assert row.phase == pytest.approx((row.time - node.birth) / (node.division - node.birth))
        np.testing.assert_allclose(value, position(trajectory, row.node, row.phase))
    with pytest.raises(ValueError, match="alive"):
        sample_dense(lineage, trajectory, 1, (31.0, 32.0), 4, rng=np.random.default_rng(7))
    with pytest.raises(ValueError, match="n_units"):
        sample_dense(lineage, trajectory, 1, (0.0, 1.0), 0, rng=np.random.default_rng(7))


def test_platform_gaussian_affine_properties() -> None:
    """Check proportional and nonproportional affine platform formulas (U3.5)."""
    latent = np.arange(12.0).reshape(3, 4) / 10.0
    sigma = np.array([0.5, 1.0, 2.0, 3.0])
    a = np.array([2.0, 3.0, 4.0, 5.0])
    b = np.array([1.0, -1.0, 2.0, 0.5])
    base = platform_gaussian(latent, sigma, rng=np.random.default_rng(8))
    proportional = platform_gaussian(latent, sigma, a=a, b=b, rng=np.random.default_rng(8))
    additive = platform_gaussian(
        latent,
        sigma,
        a=a,
        b=b,
        proportional_noise=False,
        rng=np.random.default_rng(8),
    )
    np.testing.assert_allclose(proportional, a * base + b, atol=1e-10, rtol=0)
    np.testing.assert_allclose(additive - base, (a - 1) * sigma * latent + b, atol=1e-10, rtol=0)


def test_state_bias_changes_only_selected_states_and_genes() -> None:
    """Check state-dependent gene selection, signs, and magnitude bounds (U3.6)."""
    obs = pd.DataFrame({"node": ["r", "r0", "r0"], "phase": [0.5, 0.25, 0.75]})
    bias = state_bias(
        obs,
        10,
        nodes=["r0"],
        magnitude=2.0,
        gene_fraction=0.3,
        rng=np.random.default_rng(9),
    )
    assert np.all(bias[0] == 0)
    assert np.count_nonzero(np.any(bias[1:] != 0, axis=0)) == round(0.3 * 10)
    assert np.max(np.abs(bias)) <= 2.0
    assert np.all(
        np.isin(
            bias[1:],
            [
                0.0,
                2.0 * np.sin(np.pi * 0.25),
                -2.0 * np.sin(np.pi * 0.25),
                2.0 * np.sin(np.pi * 0.75),
                -2.0 * np.sin(np.pi * 0.75),
            ],
        )
    )


def test_platform_counts_matches_multinomial_means() -> None:
    """Check count dtype, nonnegativity, and the fixed mean fixture (U3.7)."""
    G = 50
    n = 4000
    latent = np.zeros((n, G))
    sigma = np.full(G, 1e-8)
    base_log_expr = np.linspace(-2.0, 2.0, G)
    counts = platform_counts(
        latent,
        sigma,
        base_log_expr=base_log_expr,
        depth_median=10_000.0,
        depth_log_sd=0.0,
        dispersion=0.0,
        rng=np.random.default_rng(2),
    )
    reference = np.exp(base_log_expr - np.max(base_log_expr))
    reference /= reference.sum()
    keep = reference >= 0.01
    assert counts.dtype == np.dtype("int64")
    assert np.all(counts >= 0)
    np.testing.assert_allclose(counts.mean(axis=0)[keep] / 10_000.0, reference[keep], rtol=0.05)


def test_platform_counts_zero_inflation_draws_last() -> None:
    """Check gene-level zero inflation, draw order, and range validation (U3.7b)."""
    G = 50
    n = 4000
    latent = np.zeros((n, G))
    sigma = np.full(G, 1e-8)
    base_log_expr = np.linspace(-2.0, 2.0, G)
    plain = platform_counts(
        latent,
        sigma,
        base_log_expr=base_log_expr,
        depth_median=10_000.0,
        depth_log_sd=0.0,
        dispersion=0.0,
        rng=np.random.default_rng(3),
    )
    inflated = platform_counts(
        latent,
        sigma,
        base_log_expr=base_log_expr,
        depth_median=10_000.0,
        depth_log_sd=0.0,
        dispersion=0.0,
        zero_inflation=0.5,
        rng=np.random.default_rng(3),
    )
    reference = np.exp(base_log_expr - np.max(base_log_expr))
    reference /= reference.sum()
    keep = reference >= 0.01
    assert np.all((inflated == 0) | (inflated == plain))
    fractions = (inflated[:, keep] == 0).mean(axis=0)
    assert np.all((fractions >= 0.47) & (fractions <= 0.53))
    with pytest.raises(ValueError, match="zero_inflation"):
        platform_counts(
            latent[:1],
            sigma,
            base_log_expr=base_log_expr,
            depth_median=1000.0,
            depth_log_sd=0.0,
            dispersion=0.0,
            zero_inflation=1.5,
            rng=np.random.default_rng(3),
        )


def test_log_normalize_matches_fixed_values_and_rejects_zero_rows() -> None:
    """Check S9 log normalization and zero-row errors (U3.8, S9)."""
    counts = np.array([[1.0, 3.0], [0.0, 4.0]])
    expected = np.array([[7.824445930878, 8.92279162397], [0.0, 9.210440366977]])
    np.testing.assert_allclose(log_normalize(counts), expected, rtol=1e-10)
    with pytest.raises(ValueError, match="row 0"):
        log_normalize(np.array([[0.0, 0.0], [1.0, 0.0]]))


def test_label_corruption_preserves_truth_and_multisets() -> None:
    """Check sister swaps, generation shuffles, and their label-only effects (U3.9)."""
    lineage, trajectory = _trajectory()
    _, obs = sample_snapshot(
        lineage,
        trajectory,
        [(2.0, 4.0)],
        2,
        rng=np.random.default_rng(10),
    )
    unchanged = swap_sister_labels(obs, lineage, prob=0.0, rng=np.random.default_rng(10))
    assert unchanged.equals(obs)
    swapped = swap_sister_labels(obs, lineage, prob=1.0, rng=np.random.default_rng(10))
    assert np.array_equal(swapped["node"], obs["node"])
    for index, row in obs.iterrows():
        sister = lineage[row.node].sister
        expected = sister if sister is not None else row.label
        assert swapped.loc[index, "label"] == expected
    shuffled = shuffle_labels_within_generation(obs, rng=np.random.default_rng(10))
    for generation in sorted(obs["generation"].unique()):
        before = sorted(obs.loc[obs["generation"] == generation, "label"])
        after = sorted(shuffled.loc[shuffled["generation"] == generation, "label"])
        assert before == after
    assert np.array_equal(shuffled["node"], obs["node"])


def test_contaminate_labels_is_asymmetric_and_validates_before_draw() -> None:
    """Check one-directional contamination and argument validation (U3.10)."""
    obs = pd.DataFrame({"node": ["a", "b", "c"], "label": ["source", "target", "source"]})
    all_source = contaminate_labels(
        obs,
        source_label="source",
        target_label="target",
        prob=1.0,
        rng=np.random.default_rng(11),
    )
    assert list(all_source["label"]) == ["target", "target", "target"]
    none = contaminate_labels(
        obs,
        source_label="source",
        target_label="target",
        prob=0.0,
        rng=np.random.default_rng(11),
    )
    assert none.equals(obs)
    assert np.array_equal(all_source["node"], obs["node"])
    with pytest.raises(ValueError, match="different"):
        contaminate_labels(
            obs,
            source_label="source",
            target_label="source",
            prob=0.5,
            rng=np.random.default_rng(11),
        )
    with pytest.raises(ValueError, match="source"):
        contaminate_labels(
            obs,
            source_label="absent",
            target_label="target",
            prob=0.5,
            rng=np.random.default_rng(11),
        )


def test_count_arguments_require_integer_values() -> None:
    """Check the r2e integer-count rule across simulator entry points."""
    lineage, trajectory = _trajectory()
    with pytest.raises(ValueError):
        simulate_trajectory(
            lineage,
            3.0,
            segment_length=40.0,
            divergence_deg=30.0,
            curvature=0.2,
            rng=np.random.default_rng(1),
        )
    with pytest.raises(ValueError):
        sample_snapshot(lineage, trajectory, [(2.0, 4.0)], 2.0, rng=np.random.default_rng(1))
    with pytest.raises(ValueError):
        sample_snapshot(lineage, trajectory, [(2.0, 4.0)], [1, 2.0], rng=np.random.default_rng(1))
    with pytest.raises(ValueError):
        sample_dense(lineage, trajectory, 1.0, (0.0, 1.0), 1, rng=np.random.default_rng(1))
    with pytest.raises(ValueError):
        sample_dense(lineage, trajectory, 1, (0.0, 1.0), True, rng=np.random.default_rng(1))
    with pytest.raises(ValueError):
        state_bias(
            pd.DataFrame({"node": ["r"], "phase": [0.5]}),
            8.0,
            nodes=["r"],
            magnitude=1.0,
            gene_fraction=0.5,
            rng=np.random.default_rng(1),
        )
