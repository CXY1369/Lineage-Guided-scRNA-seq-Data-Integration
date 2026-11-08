"""Test seeded lineage simulation, platform transforms, and label corruption."""

from __future__ import annotations

import copy
from typing import Any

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


class RecordingGenerator(np.random.Generator):
    """Record only outermost random-generator calls for draw-order tests."""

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
        """Record an outermost standard-normal draw."""
        return self._invoke("standard_normal", super().standard_normal, *args, **kwargs)

    def uniform(self, *args: Any, **kwargs: Any) -> Any:
        """Record an outermost uniform draw."""
        return self._invoke("uniform", super().uniform, *args, **kwargs)

    def random(self, *args: Any, **kwargs: Any) -> Any:
        """Record an outermost uniform-on-the-unit-interval draw."""
        return self._invoke("random", super().random, *args, **kwargs)

    def integers(self, *args: Any, **kwargs: Any) -> Any:
        """Record an outermost integer draw."""
        return self._invoke("integers", super().integers, *args, **kwargs)

    def choice(self, *args: Any, **kwargs: Any) -> Any:
        """Record an outermost choice draw."""
        return self._invoke("choice", super().choice, *args, **kwargs)

    def gamma(self, *args: Any, **kwargs: Any) -> Any:
        """Record an outermost gamma draw."""
        return self._invoke("gamma", super().gamma, *args, **kwargs)

    def poisson(self, *args: Any, **kwargs: Any) -> Any:
        """Record an outermost Poisson draw."""
        return self._invoke("poisson", super().poisson, *args, **kwargs)

    def permutation(self, *args: Any, **kwargs: Any) -> Any:
        """Record an outermost permutation draw."""
        return self._invoke("permutation", super().permutation, *args, **kwargs)


def _recorded_argument(
    call: tuple[str, tuple[Any, ...], dict[str, Any], Any],
    position: int,
    name: str,
    default: Any = None,
) -> Any:
    """Read a recorded argument from its position or numpy keyword name."""
    if position < len(call[1]):
        return call[1][position]
    return call[2].get(name, default)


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
    for leaf in ("r00", "r01", "r10", "r11"):
        assert lineage[leaf].children == ()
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


def test_position_checks_interior_scalar_and_vector_phases() -> None:
    """Check the scalar and vector bend formula at interior phases (U3.2b)."""
    lineage, trajectory = _trajectory(50)
    for name in lineage:
        start = trajectory.start[name]
        displacement = trajectory.displacement[name]
        bend = trajectory.bend[name]
        expected_half = start + 0.5 * displacement + bend
        np.testing.assert_allclose(
            position(trajectory, name, 0.5), expected_half, atol=1e-10, rtol=0
        )
        phases = np.array([0.0, 0.25, 1.0])
        vector_result = position(trajectory, name, phases)
        assert vector_result.shape == (3, 50)
        for index, phase in enumerate(phases):
            np.testing.assert_allclose(
                vector_result[index],
                position(trajectory, name, phase),
                atol=1e-10,
                rtol=0,
            )
        np.testing.assert_allclose(
            vector_result[1],
            start + 0.25 * displacement + 0.75 * bend,
            atol=1e-10,
            rtol=0,
        )


def test_simulate_trajectory_reconstructs_recorded_draws() -> None:
    """Check the three-pass trajectory construction and sister sign (U3.2c)."""
    lineage = binary_lineage([10.0, 10.0, 10.0])
    recording = RecordingGenerator(7)
    trajectory = simulate_trajectory(
        lineage,
        8,
        segment_length=40.0,
        divergence_deg=30.0,
        curvature=0.2,
        rng=recording,
    )
    assert len(recording.calls) == 11
    assert [call[0] for call in recording.calls] == ["standard_normal"] * 11
    draws = [np.asarray(call[3]) for call in recording.calls]

    def unit(value: np.ndarray) -> np.ndarray:
        return value / np.linalg.norm(value)

    cosine = np.cos(np.deg2rad(30.0))
    sine = np.sin(np.deg2rad(30.0))
    expected_displacement = {"r": 40.0 * unit(draws[0])}
    internal_nodes = [name for name, value in lineage.items() if value.children]
    for index, node in enumerate(internal_nodes, 1):
        parent_direction = unit(expected_displacement[node])
        sister_direction = unit(
            draws[index] - np.dot(draws[index], parent_direction) * parent_direction
        )
        child0, child1 = lineage[node].children
        expected_displacement[child0] = 40.0 * (cosine * parent_direction + sine * sister_direction)
        expected_displacement[child1] = 40.0 * (cosine * parent_direction - sine * sister_direction)
    for name, expected in expected_displacement.items():
        np.testing.assert_allclose(trajectory.displacement[name], expected, atol=1e-10, rtol=0)
    for index, name in enumerate(lineage, 4):
        direction = unit(expected_displacement[name])
        expected_bend = (
            0.2 * 40.0 * unit(draws[index] - np.dot(draws[index], direction) * direction)
        )
        np.testing.assert_allclose(trajectory.bend[name], expected_bend, atol=1e-10, rtol=0)


def test_random_functions_are_deterministic_for_same_seed() -> None:
    """Check same-seed equality and different-seed latent trajectories (U3.3)."""
    lineage, trajectory = _trajectory()
    same_seed_trajectory = simulate_trajectory(
        lineage,
        8,
        segment_length=40.0,
        divergence_deg=30.0,
        curvature=0.2,
        rng=np.random.default_rng(5),
    )
    same_seed_trajectory_2 = simulate_trajectory(
        lineage,
        8,
        segment_length=40.0,
        divergence_deg=30.0,
        curvature=0.2,
        rng=np.random.default_rng(5),
    )
    for node in lineage:
        np.testing.assert_array_equal(
            same_seed_trajectory.start[node], same_seed_trajectory_2.start[node]
        )
        np.testing.assert_array_equal(
            same_seed_trajectory.displacement[node], same_seed_trajectory_2.displacement[node]
        )
        np.testing.assert_array_equal(
            same_seed_trajectory.bend[node], same_seed_trajectory_2.bend[node]
        )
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

    seeded_latents = []
    for seed in (5, 6):
        seeded_rng = np.random.default_rng(seed)
        seeded_trajectory = simulate_trajectory(
            lineage,
            8,
            segment_length=40.0,
            divergence_deg=30.0,
            curvature=0.2,
            rng=seeded_rng,
        )
        seeded_latent, _ = sample_snapshot(
            lineage,
            seeded_trajectory,
            [(2.0, 4.0), (12.0, 14.0)],
            [2, 2],
            drop_prob=0.0,
            rng=seeded_rng,
        )
        seeded_latents.append(seeded_latent)
    assert seeded_latents[0].shape == seeded_latents[1].shape
    assert not np.array_equal(seeded_latents[0], seeded_latents[1])


def test_random_draw_sequences_are_pinned() -> None:
    """Check the documented outermost RNG call sequences (U3.3b)."""
    lineage = binary_lineage([10.0, 10.0, 10.0])
    trajectory = simulate_trajectory(
        lineage,
        8,
        segment_length=40.0,
        divergence_deg=30.0,
        curvature=0.2,
        rng=np.random.default_rng(0),
    )

    trajectory_recording = RecordingGenerator(0)
    simulate_trajectory(
        lineage,
        8,
        segment_length=40.0,
        divergence_deg=30.0,
        curvature=0.0,
        rng=trajectory_recording,
    )
    assert len(trajectory_recording.calls) == 11
    assert [call[0] for call in trajectory_recording.calls] == ["standard_normal"] * 11
    assert all(_recorded_argument(call, 0, "size") == 8 for call in trajectory_recording.calls)

    snapshot_recording = RecordingGenerator(1)
    sample_snapshot(
        lineage,
        trajectory,
        [(2.0, 4.0), (12.0, 14.0)],
        [1, 2],
        drop_prob=0.0,
        rng=snapshot_recording,
    )
    assert [call[0] for call in snapshot_recording.calls] == [
        "uniform",
        "random",
        "uniform",
        "random",
        "random",
        "uniform",
        "random",
        "random",
    ]
    for index, (low, high) in ((0, (2.0, 4.0)), (2, (12.0, 14.0)), (5, (12.0, 14.0))):
        call = snapshot_recording.calls[index]
        assert _recorded_argument(call, 0, "low") == low
        assert _recorded_argument(call, 1, "high") == high
        assert _recorded_argument(call, 2, "size") is None
    for index in (1, 3, 4, 6, 7):
        assert _recorded_argument(snapshot_recording.calls[index], 0, "size") is None

    dense_recording = RecordingGenerator(2)
    _, dense_obs = sample_dense(
        lineage,
        trajectory,
        3,
        (12.0, 14.0),
        5,
        rng=dense_recording,
    )
    assert len(dense_recording.calls) == 9
    assert [call[0] for call in dense_recording.calls] == [
        "uniform",
        "integers",
        "integers",
    ] * 3
    for index in range(0, 9, 3):
        uniform = dense_recording.calls[index]
        assert _recorded_argument(uniform, 0, "low") == 12.0
        assert _recorded_argument(uniform, 1, "high") == 14.0
        assert _recorded_argument(uniform, 2, "size") is None
        first_integer = dense_recording.calls[index + 1]
        assert _recorded_argument(first_integer, 0, "low") == 2
        assert _recorded_argument(first_integer, 1, "high") is None
        assert _recorded_argument(first_integer, 2, "size") is None
        second_integer = dense_recording.calls[index + 2]
        assert _recorded_argument(second_integer, 0, "low") == 5
        assert _recorded_argument(second_integer, 1, "high") is None
        assert _recorded_argument(second_integer, 2, "size") is None

    bias_recording = RecordingGenerator(3)
    state_bias(
        dense_obs,
        10,
        nodes=["r0"],
        magnitude=1.0,
        gene_fraction=0.3,
        rng=bias_recording,
    )
    assert [call[0] for call in bias_recording.calls] == ["choice", "choice"]
    first_choice = bias_recording.calls[0]
    assert _recorded_argument(first_choice, 0, "a") == 10
    assert _recorded_argument(first_choice, 1, "size") == 3
    assert _recorded_argument(first_choice, 2, "replace", True) is False
    second_choice = bias_recording.calls[1]
    np.testing.assert_array_equal(_recorded_argument(second_choice, 0, "a"), [-1.0, 1.0])
    assert _recorded_argument(second_choice, 1, "size") == 3

    count_recording = RecordingGenerator(4)
    platform_counts(
        np.zeros((6, 5)),
        np.ones(5),
        base_log_expr=np.zeros(5),
        depth_median=100.0,
        depth_log_sd=0.5,
        dispersion=0.5,
        zero_inflation=0.2,
        rng=count_recording,
    )
    assert [call[0] for call in count_recording.calls] == [
        "standard_normal",
        "standard_normal",
        "gamma",
        "poisson",
        "random",
    ]
    assert _recorded_argument(count_recording.calls[0], 0, "size") == (6, 5)
    assert _recorded_argument(count_recording.calls[1], 0, "size") == 6
    assert _recorded_argument(count_recording.calls[2], 0, "shape") == 2.0
    assert np.asarray(_recorded_argument(count_recording.calls[2], 1, "scale")).shape == (6, 5)
    assert np.asarray(_recorded_argument(count_recording.calls[3], 0, "lam")).shape == (6, 5)
    assert _recorded_argument(count_recording.calls[4], 0, "size") == (6, 5)

    label_lineage, label_trajectory = _trajectory()
    _, label_obs = sample_snapshot(
        label_lineage,
        label_trajectory,
        [(2.0, 4.0), (12.0, 14.0), (22.0, 24.0)],
        2,
        rng=np.random.default_rng(10),
    )
    swap_recording = RecordingGenerator(13)
    swap_sister_labels(
        label_obs,
        label_lineage,
        prob=0.5,
        rng=swap_recording,
    )
    assert [call[0] for call in swap_recording.calls] == ["random"]
    assert _recorded_argument(swap_recording.calls[0], 0, "size") == len(label_obs)

    contaminate_fixture = pd.DataFrame(
        {
            "node": ["a", "b", "c", "d"],
            "label": ["source", "target", "other", "source"],
        }
    )
    contaminate_recording = RecordingGenerator(14)
    contaminate_labels(
        contaminate_fixture,
        source_label="source",
        target_label="target",
        prob=0.5,
        rng=contaminate_recording,
    )
    assert [call[0] for call in contaminate_recording.calls] == ["random"]
    assert _recorded_argument(contaminate_recording.calls[0], 0, "size") == 4


def test_sample_snapshot_matches_alive_nodes_and_empty_drop() -> None:
    """Check snapshot ordering, phases, dtypes, and drop behavior (U3.4)."""
    lineage, trajectory = _trajectory()
    windows = [(2.0, 4.0), (12.0, 14.0)]
    latent, obs = sample_snapshot(
        lineage,
        trajectory,
        windows,
        [2, 2],
        drop_prob=0.0,
        rng=np.random.default_rng(2),
    )
    assert list(obs.index) == [f"c{i}" for i in range(len(obs))]
    assert obs["generation"].dtype == np.dtype("int64")
    assert obs["stage"].dtype == np.dtype("int64")
    assert obs["time"].dtype == np.dtype("float64")
    assert obs["phase"].dtype == np.dtype("float64")
    expected_units = ["s0u0", "s0u1", "s1u0", "s1u1"]
    assert obs["unit"].drop_duplicates().tolist() == expected_units
    for unit, group in obs.groupby("unit", sort=False):
        assert group["time"].nunique() == 1
        time = float(group["time"].iloc[0])
        stage = int(group["stage"].iloc[0])
        lo, hi = windows[stage]
        assert lo <= time <= hi
        alive = [name for name, node in lineage.items() if node.birth <= time < node.division]
        assert group["node"].tolist() == alive
        assert group["unit"].eq(unit).all()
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


def test_platform_counts_depth_and_dispersion_moments() -> None:
    """Check log-depth variation and negative-binomial dispersion moments (U3.7c)."""
    G = 20
    n = 4000
    latent = np.zeros((n, G))
    sigma = np.full(G, 1e-8)
    base_log_expr = np.zeros(G)
    depth_counts = platform_counts(
        latent,
        sigma,
        base_log_expr=base_log_expr,
        depth_median=10_000.0,
        depth_log_sd=1.0,
        dispersion=0.0,
        rng=np.random.default_rng(5),
    )
    log_depth = np.log(depth_counts.sum(axis=1))
    assert 0.95 < np.std(log_depth, ddof=0) < 1.05

    dispersion_counts = platform_counts(
        latent,
        sigma,
        base_log_expr=base_log_expr,
        depth_median=1000.0,
        depth_log_sd=0.0,
        dispersion=0.5,
        rng=np.random.default_rng(6),
    )
    means = dispersion_counts.mean(axis=0)
    variances = dispersion_counts.var(axis=0, ddof=1)
    moment_ratio = (variances / means - 1.0) / means
    assert np.all((moment_ratio > 0.4) & (moment_ratio < 0.6))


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
    windows = [(2.0, 4.0), (12.0, 14.0), (22.0, 24.0)]
    _, obs = sample_snapshot(
        lineage,
        trajectory,
        windows,
        2,
        rng=np.random.default_rng(10),
    )
    assert set(obs["generation"]) == {0, 1, 2}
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


def test_shuffle_labels_applies_each_generation_permutation() -> None:
    """Check one ascending permutation per generation and its application (U3.9b)."""
    lineage, trajectory = _trajectory()
    _, obs = sample_snapshot(
        lineage,
        trajectory,
        [(2.0, 4.0), (12.0, 14.0), (22.0, 24.0)],
        2,
        rng=np.random.default_rng(10),
    )
    recording = RecordingGenerator(12)
    shuffled = shuffle_labels_within_generation(obs, rng=recording)
    assert len(recording.calls) == 3
    assert [call[0] for call in recording.calls] == ["permutation"] * 3
    for generation, call in enumerate(recording.calls):
        positions = np.flatnonzero(obs["generation"].to_numpy() == generation)
        permutation = np.asarray(call[3])
        assert _recorded_argument(call, 0, "x") == len(positions)
        original = obs.iloc[positions]["label"].to_numpy()
        actual = shuffled.iloc[positions]["label"].to_numpy()
        np.testing.assert_array_equal(actual, original[permutation])


def test_contaminate_labels_is_asymmetric_and_validates_before_draw() -> None:
    """Check one-directional contamination and argument validation (U3.10)."""
    obs = pd.DataFrame(
        {
            "node": ["a", "b", "c", "d"],
            "label": ["source", "target", "other", "source"],
        }
    )
    all_source = contaminate_labels(
        obs,
        source_label="source",
        target_label="target",
        prob=1.0,
        rng=np.random.default_rng(11),
    )
    assert list(all_source["label"]) == ["target", "target", "other", "target"]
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


def test_contaminate_labels_validates_before_any_draw() -> None:
    """Check invalid contamination arguments leave a fresh RNG unchanged (U3.10b)."""
    fixture = pd.DataFrame(
        {
            "node": ["a", "b", "c", "d"],
            "label": ["source", "target", "other", "source"],
        }
    )
    cases = (
        ("source", "source", 0.5),
        ("absent", "target", 0.5),
        ("source", "target", 1.5),
    )
    for source_label, target_label, probability in cases:
        rng = np.random.default_rng(11)
        state = copy.deepcopy(rng.bit_generator.state)
        with pytest.raises(ValueError):
            contaminate_labels(
                fixture,
                source_label=source_label,
                target_label=target_label,
                prob=probability,
                rng=rng,
            )
        assert rng.bit_generator.state == state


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
