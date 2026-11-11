"""Run one-replicate simulation studies with full and centroid-subspace configurations.

Inputs
------
A validated ``Scenario`` and caller-owned NumPy generators.

Outputs
-------
Simulated truth, long-format analysis rows, calibration statistics, and summaries.

Design references
-----------------
v0.5 §3A.6, erratum E1 §E1.2, and task spec 0b2a2 T3.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from lgi import calibrate, landmarks, progress, simulate, subspace
from lgi.errors import ESTIMATION_REASONS, EstimationError

CYCLE_MINUTES = 20.0
N_GENERATIONS = 4
PLATFORMS = ("gaussian", "gaussian_nonprop", "counts")
CORRUPTIONS = ("none", "swap", "shuffle", "contaminate")
VARIANTS = ("within", "next_generation")
METRICS = ("noise_shrink", "noise_raw", "euclid", "zscore")
BOOT_METHODS = ("pooled_sd", "stratified_mad")
S_INTERVALS = ("tau_only", "boot_geometry")
SPACES = ("full", "fixed4", "snr3", "snr5", "snr10", "fixed4_frozen", "snr5_frozen")
SPACE_RULES = {
    "fixed4": ("fixed", 4),
    "snr3": ("snr", 3.0),
    "snr5": ("snr", 5.0),
    "snr10": ("snr", 10.0),
    "fixed4_frozen": ("fixed", 4),
    "snr5_frozen": ("snr", 5.0),
}
FROZEN_SPACES = ("fixed4_frozen", "snr5_frozen")
CONFIGS = tuple((variant, metric, "full") for variant in VARIANTS for metric in METRICS) + (
    ("within", "noise_shrink", "fixed4"),
    ("within", "noise_shrink", "snr3"),
    ("next_generation", "noise_shrink", "fixed4"),
    ("next_generation", "noise_shrink", "snr3"),
    ("within", "noise_shrink", "snr5"),
    ("within", "noise_shrink", "snr10"),
    ("next_generation", "noise_shrink", "snr5"),
    ("next_generation", "noise_shrink", "snr10"),
    ("within", "noise_shrink", "fixed4_frozen"),
    ("next_generation", "noise_shrink", "fixed4_frozen"),
    ("within", "noise_shrink", "snr5_frozen"),
    ("next_generation", "noise_shrink", "snr5_frozen"),
    ("within", "euclid", "fixed4"),
    ("next_generation", "euclid", "fixed4"),
    ("within", "zscore", "fixed4"),
    ("next_generation", "zscore", "fixed4"),
)
TARGETS = ("tau_start", "tau_end", "s")
INTERVAL_KINDS = ("boot", "post", "prior")
SIGMA_LOG_SD = 0.5
BIAS_NODES = ("r0",)
POP_GRID = 1000


def _finite(value: float, field: str) -> float:
    """Validate and return one finite scalar."""
    scalar = np.asarray(value, dtype=np.float64)
    if scalar.ndim != 0 or not np.isfinite(scalar):
        raise ValueError(f"{field} must be finite, got {value!r}")
    return float(scalar)


def _count(value: object, field: str, minimum: int) -> int:
    """Validate and return one integer count."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{field} must be an integer, got {value!r}")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{field} must be >= {minimum}, got {value!r}")
    return result


def _probability(value: float, field: str) -> float:
    """Validate and return a probability in the closed unit interval."""
    result = _finite(value, field)
    if not 0 <= result <= 1:
        raise ValueError(f"{field} must lie in [0, 1], got {value!r}")
    return result


@dataclass(frozen=True)
class Scenario:
    """Describe one complete simulation scenario without hidden defaults."""

    name: str
    n_genes: int
    segment_length: float
    divergence_deg: float
    curvature: float
    n_units: int
    window_width: float
    drop_prob: float
    platform: str
    affine_log_sd: float
    counts_sigma: float
    depth_median: float
    depth_log_sd: float
    dispersion: float
    zero_inflation: float
    bias_magnitude: float
    bias_gene_fraction: float
    corruption: str
    corruption_prob: float
    prior_shift: float
    prior_width_scale: float
    prior_speed_ratio: float
    window_centre_spread: float
    counts_base: str
    boot_method: str
    min_boot_ok: int
    s_interval: str

    def __post_init__(self) -> None:
        """Validate every field and reject settings that would be silently ignored."""
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"name must be a non-empty str, got {self.name!r}")
        _count(self.n_genes, "n_genes", 3)
        _count(self.n_units, "n_units", 1)
        if _finite(self.segment_length, "segment_length") <= 0:
            raise ValueError(f"segment_length must be > 0, got {self.segment_length!r}")
        divergence = _finite(self.divergence_deg, "divergence_deg")
        if not 0 <= divergence < 90:
            raise ValueError(
                f"divergence_deg must satisfy 0 <= value < 90, got {self.divergence_deg!r}"
            )
        if _finite(self.curvature, "curvature") < 0:
            raise ValueError(f"curvature must be >= 0, got {self.curvature!r}")
        _probability(self.window_width, "window_width")
        _probability(self.drop_prob, "drop_prob")
        _probability(self.zero_inflation, "zero_inflation")
        _probability(self.bias_gene_fraction, "bias_gene_fraction")
        _probability(self.corruption_prob, "corruption_prob")
        if self.platform not in PLATFORMS:
            raise ValueError(f"platform must be one of {PLATFORMS}, got {self.platform!r}")
        if self.corruption not in CORRUPTIONS:
            raise ValueError(f"corruption must be one of {CORRUPTIONS}, got {self.corruption!r}")
        if _finite(self.affine_log_sd, "affine_log_sd") < 0:
            raise ValueError(f"affine_log_sd must be >= 0, got {self.affine_log_sd!r}")
        if _finite(self.counts_sigma, "counts_sigma") <= 0:
            raise ValueError(f"counts_sigma must be > 0, got {self.counts_sigma!r}")
        if _finite(self.depth_median, "depth_median") <= 0:
            raise ValueError(f"depth_median must be > 0, got {self.depth_median!r}")
        if _finite(self.depth_log_sd, "depth_log_sd") < 0:
            raise ValueError(f"depth_log_sd must be >= 0, got {self.depth_log_sd!r}")
        if _finite(self.dispersion, "dispersion") < 0:
            raise ValueError(f"dispersion must be >= 0, got {self.dispersion!r}")
        if _finite(self.bias_magnitude, "bias_magnitude") < 0:
            raise ValueError(f"bias_magnitude must be >= 0, got {self.bias_magnitude!r}")
        if abs(_finite(self.prior_shift, "prior_shift")) > 0.5:
            raise ValueError(
                f"prior_shift must satisfy abs(value) <= 0.5, got {self.prior_shift!r}"
            )
        if _finite(self.prior_width_scale, "prior_width_scale") <= 0:
            raise ValueError(f"prior_width_scale must be > 0, got {self.prior_width_scale!r}")
        if _finite(self.prior_speed_ratio, "prior_speed_ratio") <= 0:
            raise ValueError(f"prior_speed_ratio must be > 0, got {self.prior_speed_ratio!r}")
        spread = _finite(self.window_centre_spread, "window_centre_spread")
        if spread < 0 or spread + _finite(self.window_width, "window_width") / 2 > 0.5:
            raise ValueError(
                "window_centre_spread + window_width / 2 must be <= 0.5, "
                f"got {self.window_centre_spread!r} and {self.window_width!r}"
            )
        if self.counts_base not in {"normal", "cole"}:
            raise ValueError(f"counts_base must be 'normal' or 'cole', got {self.counts_base!r}")
        if self.counts_base == "cole" and self.platform != "counts":
            raise ValueError(
                f"counts_base='cole' requires platform='counts', got {self.platform!r}"
            )
        if self.boot_method not in BOOT_METHODS:
            raise ValueError(f"boot_method must be one of {BOOT_METHODS}, got {self.boot_method!r}")
        _count(self.min_boot_ok, "min_boot_ok", 2)
        if self.s_interval not in S_INTERVALS:
            raise ValueError(f"s_interval must be one of {S_INTERVALS}, got {self.s_interval!r}")
        if self.corruption in {"none", "shuffle"} and self.corruption_prob != 0:
            raise ValueError(
                f"corruption_prob must be 0 for corruption {self.corruption!r}, "
                f"got {self.corruption_prob!r}"
            )
        if self.bias_magnitude == 0 and self.bias_gene_fraction != 0:
            raise ValueError(
                "bias_gene_fraction must be 0 when bias_magnitude is 0, "
                f"got {self.bias_gene_fraction!r}"
            )


def windows(
    window_width: float, centres: Sequence[float] | None = None
) -> list[tuple[float, float]]:
    """Return the four generation sampling windows.

    Parameters
    ----------
    window_width : float
        Phase width in [0, 1].
    centres : sequence[float], optional
        Four generation-specific phase centres. If omitted, all centres are 0.5.

    Returns
    -------
    list[tuple[float, float]]
        Four cycle-minute windows, one per generation.

    Raises
    ------
    ValueError
        If ``window_width`` is not in [0, 1] or ``centres`` does not have four finite
        values.

    Notes
    -----
    Design ref: task spec 0b2a2 T3.2. Each generation uses its specified phase centre.
    """
    width = _probability(window_width, "window_width")
    if centres is None:
        centre_values = np.full(N_GENERATIONS, 0.5, dtype=np.float64)
    else:
        centre_values = np.asarray(centres, dtype=np.float64)
        if centre_values.ndim != 1 or centre_values.size != N_GENERATIONS:
            raise ValueError(f"centres must have length {N_GENERATIONS}, got {centres!r}")
        if not np.all(np.isfinite(centre_values)):
            raise ValueError(f"centres must be finite, got {centres!r}")
    return [
        (
            20.0 * generation + 20.0 * (centre_values[generation] - width / 2),
            20.0 * generation + 20.0 * (centre_values[generation] + width / 2),
        )
        for generation in range(N_GENERATIONS)
    ]


def prior_interval(window_width: float, shift: float, scale: float) -> tuple[float, float]:
    """Return the clipped clock-prior phase interval.

    Parameters
    ----------
    window_width : float
        Sampling-window phase width in [0, 1].
    shift : float
        Prior-center shift, constrained to [-0.5, 0.5].
    scale : float
        Positive multiplier for the half-width.

    Returns
    -------
    tuple[float, float]
        Clipped lower and upper phase bounds.

    Raises
    ------
    ValueError
        If any parameter violates its range.

    Notes
    -----
    Design ref: task spec 0b2a T2.2. The interval is used for both ``phi`` and ``psi``.
    """
    width = _probability(window_width, "window_width")
    center_shift = _finite(shift, "shift")
    if abs(center_shift) > 0.5:
        raise ValueError(f"shift must satisfy abs(value) <= 0.5, got {shift!r}")
    width_scale = _finite(scale, "scale")
    if width_scale <= 0:
        raise ValueError(f"scale must be > 0, got {scale!r}")
    center = 0.5 + center_shift
    half_width = width / 2 * width_scale
    return max(0.0, center - half_width), min(1.0, center + half_width)


def analysis_prior_interval(scenario: Scenario) -> tuple[float, float]:
    """Return the clock prior interval widened for varying window centres.

    Parameters
    ----------
    scenario : Scenario
        Scenario containing the sampling-window and prior parameters.

    Returns
    -------
    tuple[float, float]
        Clipped prior bounds for analysis.

    Raises
    ------
    ValueError
        If the scenario prior parameters are invalid.

    Notes
    -----
    Design ref: task spec 0b2a2 T3.2. The prior spans the full range of phase windows
    allowed by ``window_centre_spread``.
    """
    return prior_interval(
        scenario.window_width + 2 * scenario.window_centre_spread,
        scenario.prior_shift,
        scenario.prior_width_scale,
    )


@dataclass(frozen=True)
class SimReplicate:
    """Store simulated analysis data, truth, calibration, and the original lineage."""

    X: np.ndarray | None
    obs: pd.DataFrame
    truth: dict[str, float]
    reason: str
    calibration: dict[str, float | int]
    lineage: dict[str, simulate.SimNode]
    truth_pop: dict[str, float]


def _truth(
    lineage: dict[str, simulate.SimNode],
    trajectory: simulate.Trajectory,
    latent: np.ndarray,
    obs: pd.DataFrame,
) -> dict[str, float]:
    """Compute true junction coordinates and progress from uncorrupted identities."""
    nodes = obs["node"].to_numpy()
    phases = obs["phase"].to_numpy(dtype=np.float64)
    centroids: dict[str, np.ndarray] = {}
    phase_means: dict[str, float] = {}
    for node in lineage:
        selected = nodes == node
        if np.any(selected):
            centroids[node] = latent[selected].mean(axis=0)
            phase_means[node] = float(phases[selected].mean())

    def junction(mother: str, daughter_a: str, daughter_b: str) -> tuple[float, np.ndarray] | None:
        """Return the true tau and centroid-line point when all nodes are observed."""
        if not {mother, daughter_a, daughter_b} <= centroids.keys():
            return None
        mother_centroid = centroids[mother]
        daughter_direction = (centroids[daughter_a] + centroids[daughter_b]) / 2 - mother_centroid
        denominator = float(daughter_direction @ daughter_direction)
        if denominator == 0:
            return None
        division = simulate.division_point(trajectory, mother)
        tau = float((division - mother_centroid) @ daughter_direction / denominator)
        return tau, mother_centroid + tau * daughter_direction

    start = junction("r", "r0", "r1")
    end = junction("r0", "r00", "r01")
    s = phase_means.get("r0", np.nan)
    if start is None or end is None or "r0" not in centroids:
        s_oracle = np.nan
    else:
        s_oracle = float(progress.project_s(centroids["r0"], start[1], end[1]))
    return {
        "tau_start": np.nan if start is None else start[0],
        "tau_end": np.nan if end is None else end[0],
        "s": s,
        "s_oracle": s_oracle,
    }


def _population_truth(
    lineage: dict[str, simulate.SimNode],
    trajectory: simulate.Trajectory,
    bounds: Sequence[tuple[float, float]],
) -> dict[str, float]:
    """Compute deterministic population truth on midpoint grids for each window."""
    latent_rows: list[np.ndarray] = []
    nodes: list[str] = []
    phases: list[float] = []
    for lo, hi in bounds:
        times = lo + (np.arange(POP_GRID, dtype=np.float64) + 0.5) * (hi - lo) / POP_GRID
        for node_name, node in lineage.items():
            alive = (node.birth <= times) & (times < node.division)
            if not np.any(alive):
                continue
            node_phases = (times[alive] - node.birth) / (node.division - node.birth)
            latent_rows.append(simulate.position(trajectory, node_name, node_phases))
            nodes.extend([node_name] * int(node_phases.size))
            phases.extend(node_phases.tolist())
    latent = np.vstack(latent_rows).astype(np.float64, copy=False)
    obs = pd.DataFrame({"node": nodes, "phase": np.asarray(phases, dtype=np.float64)})
    return _truth(lineage, trajectory, latent, obs)


def _empty_calibration(n_cells: int, centres: np.ndarray) -> dict[str, float | int]:
    """Return the specified calibration shape for a failed gene filter."""
    calibration: dict[str, float | int] = {
        "n_cells": n_cells,
        "n_genes_kept": np.nan,
        "n_genes_calib": np.nan,
        "child_median": np.nan,
        "sister_median": np.nan,
        "zero_fraction": np.nan,
    }
    calibration.update({f"centre_g{index}": float(value) for index, value in enumerate(centres)})
    return calibration


def _simulation_calibration(
    scenario: Scenario,
    lineage: dict[str, simulate.SimNode],
    obs: pd.DataFrame,
    X_all: np.ndarray,
    analysis_genes: int,
    counts: np.ndarray | None,
) -> dict[str, float | int]:
    """Compute T2.5 calibration values on a gene set separate from analysis genes."""
    labels = obs["label"].astype(str).to_numpy()
    clusters: dict[tuple[str, str], np.ndarray] = {}
    for node, metadata in lineage.items():
        positions = np.flatnonzero(labels == node).astype(np.int64)
        if positions.size >= calibrate.MIN_CLUSTER_CELLS:
            clusters[(str(metadata.generation), node)] = positions
    if not clusters:
        return {
            "n_cells": len(obs),
            "n_genes_kept": analysis_genes,
            "n_genes_calib": np.nan,
            "child_median": np.nan,
            "sister_median": np.nan,
            "zero_fraction": np.nan,
        }
    mean_threshold = calibrate.MIN_MEAN_LOG if scenario.platform == "counts" else -np.inf
    selection = calibrate.select_genes(X_all, clusters, min_mean=mean_threshold)
    calibration_space = progress.whiten(X_all[:, selection.keep], selection.pooled[selection.keep])
    child_distances: list[float] = []
    sister_distances: list[float] = []
    for node, metadata in lineage.items():
        if metadata.generation > 2:
            continue
        mother_key = (str(metadata.generation), node)
        if mother_key not in clusters:
            continue
        child_keys = [
            (str(lineage[child].generation), child)
            for child in metadata.children
            if (str(lineage[child].generation), child) in clusters
        ]
        for child_key in child_keys:
            child_distances.append(
                calibrate.corrected_distance(
                    calibration_space[clusters[mother_key]], calibration_space[clusters[child_key]]
                )
            )
        if len(child_keys) == 2:
            sister_distances.append(
                calibrate.corrected_distance(
                    calibration_space[clusters[child_keys[0]]],
                    calibration_space[clusters[child_keys[1]]],
                )
            )
    cluster_rows = np.concatenate(list(clusters.values()))
    return {
        "n_cells": len(obs),
        "n_genes_kept": analysis_genes,
        "n_genes_calib": int(np.count_nonzero(selection.keep)),
        "child_median": float(np.median(child_distances)) if child_distances else np.nan,
        "sister_median": float(np.median(sister_distances)) if sister_distances else np.nan,
        "zero_fraction": (
            calibrate.zero_fraction(counts, cluster_rows, selection.keep)
            if counts is not None
            else np.nan
        ),
    }


def _validate_base_log_expr(scenario: Scenario, base_log_expr: np.ndarray | None) -> None:
    """Validate the optional Cole profile before any simulation draw."""
    if scenario.counts_base == "cole":
        if base_log_expr is None:
            raise ValueError("base_log_expr is required when counts_base is 'cole'")
        base_values = np.asarray(base_log_expr)
        if base_values.ndim != 1 or base_values.size != scenario.n_genes:
            raise ValueError(
                f"base_log_expr must have length {scenario.n_genes}: shape {base_values.shape}"
            )
    elif base_log_expr is not None:
        raise ValueError("base_log_expr must be None when counts_base is 'normal'")


def _draw_centres(scenario: Scenario, rng: np.random.Generator) -> np.ndarray:
    """Draw one scenario's generation centres in the simulator's existing order."""
    if scenario.window_centre_spread > 0:
        return 0.5 + rng.uniform(
            -scenario.window_centre_spread,
            scenario.window_centre_spread,
            size=N_GENERATIONS,
        )
    return np.full(N_GENERATIONS, 0.5, dtype=np.float64)


def _simulate_dataset(
    scenario: Scenario,
    lineage: dict[str, simulate.SimNode],
    trajectory: simulate.Trajectory,
    centres: np.ndarray,
    *,
    rng: np.random.Generator,
    base_log_expr: np.ndarray | None,
) -> SimReplicate:
    """Sample and platform one dataset from shared lineage and trajectory objects."""
    latent, obs = simulate.sample_snapshot(
        lineage,
        trajectory,
        windows(scenario.window_width, centres),
        scenario.n_units,
        drop_prob=scenario.drop_prob,
        rng=rng,
    )
    if scenario.bias_magnitude > 0:
        observed = latent + simulate.state_bias(
            obs,
            scenario.n_genes,
            nodes=BIAS_NODES,
            magnitude=scenario.bias_magnitude,
            gene_fraction=scenario.bias_gene_fraction,
            rng=rng,
        )
    else:
        observed = latent
    counts: np.ndarray | None = None
    if scenario.platform in {"gaussian", "gaussian_nonprop"}:
        sigma = np.exp(SIGMA_LOG_SD * rng.standard_normal(scenario.n_genes))
        affine_scale = np.exp(scenario.affine_log_sd * rng.standard_normal(scenario.n_genes))
        affine_offset = rng.standard_normal(scenario.n_genes)
        X_all = simulate.platform_gaussian(
            observed,
            sigma,
            a=affine_scale,
            b=affine_offset,
            proportional_noise=scenario.platform == "gaussian",
            rng=rng,
        )
    else:
        if scenario.counts_base == "normal":
            base_log_expr = rng.standard_normal(scenario.n_genes)
        counts = simulate.platform_counts(
            observed,
            np.full(scenario.n_genes, scenario.counts_sigma),
            base_log_expr=base_log_expr,
            depth_median=scenario.depth_median,
            depth_log_sd=scenario.depth_log_sd,
            dispersion=scenario.dispersion,
            zero_inflation=scenario.zero_inflation,
            rng=rng,
        )
        X_all = simulate.log_normalize(counts)
    if scenario.corruption == "swap":
        obs = simulate.swap_sister_labels(obs, lineage, prob=scenario.corruption_prob, rng=rng)
    elif scenario.corruption == "shuffle":
        obs = simulate.shuffle_labels_within_generation(obs, rng=rng)
    elif scenario.corruption == "contaminate":
        obs = simulate.contaminate_labels(
            obs, source_label="r1", target_label="r0", prob=scenario.corruption_prob, rng=rng
        )
    truth = _truth(lineage, trajectory, latent, obs)
    truth_pop = _population_truth(lineage, trajectory, windows(scenario.window_width, centres))
    try:
        pooled, _ = progress.pooled_variance(X_all, obs["label"].to_numpy())
    except EstimationError as error:
        return SimReplicate(
            None,
            obs,
            truth,
            error.reason,
            _empty_calibration(len(obs), centres),
            lineage,
            truth_pop,
        )
    keep = np.greater(pooled, 0)
    analysis = X_all[:, keep]
    calibration = _simulation_calibration(
        scenario,
        lineage,
        obs,
        X_all,
        int(np.count_nonzero(keep)),
        counts,
    )
    calibration.update({f"centre_g{index}": float(value) for index, value in enumerate(centres)})
    return SimReplicate(analysis, obs, truth, "", calibration, lineage, truth_pop)


def simulate_replicate(
    scenario: Scenario,
    *,
    rng: np.random.Generator,
    base_log_expr: np.ndarray | None = None,
) -> SimReplicate:
    """Simulate one lineage snapshot, apply the analysis gene filter, and record truth.

    Parameters
    ----------
    scenario : Scenario
        Fully validated simulation parameters.
    rng : numpy.random.Generator
        Generator owning every draw in the specified T2.3 order.
    base_log_expr : numpy.ndarray, optional
        Cole gene log-expression profile for the counts platform.

    Returns
    -------
    SimReplicate
        Analysis-scale expression, possibly corrupted metadata, truth, calibration, and
        the lineage used to construct the data.

    Raises
    ------
    EstimationError
        Never for a failed analysis gene filter; such an error is recorded in ``reason``.
    ValueError
        If the simulator itself rejects a parameter or produces an all-zero count row.

    Notes
    -----
    Design ref: task spec 0b2a2 T3.3 and 0b1 T3. The platform is applied before label
    corruption, and all random draws come from the caller's generator in fixed order.
    """
    _validate_base_log_expr(scenario, base_log_expr)
    lineage = simulate.binary_lineage([CYCLE_MINUTES] * N_GENERATIONS)
    centres = _draw_centres(scenario, rng)
    trajectory = simulate.simulate_trajectory(
        lineage,
        scenario.n_genes,
        segment_length=scenario.segment_length,
        divergence_deg=scenario.divergence_deg,
        curvature=scenario.curvature,
        rng=rng,
    )
    return _simulate_dataset(
        scenario,
        lineage,
        trajectory,
        centres,
        rng=rng,
        base_log_expr=base_log_expr,
    )


@dataclass(frozen=True)
class PairScenario:
    """Describe two datasets sampled from one biological trajectory."""

    name: str
    a: Scenario
    b: Scenario
    offset: float

    def __post_init__(self) -> None:
        """Validate shared trajectory fields and the shifted B sampling windows."""
        trajectory_fields = ("n_genes", "segment_length", "divergence_deg", "curvature")
        for field in trajectory_fields:
            if getattr(self.a, field) != getattr(self.b, field):
                raise ValueError(f"a and b must agree on trajectory field {field!r}")
        offset = _finite(self.offset, "offset")
        lower = 0.5 + offset - self.b.window_centre_spread - self.b.window_width / 2
        upper = 0.5 + offset + self.b.window_centre_spread + self.b.window_width / 2
        if lower < 0 or upper > 1:
            raise ValueError("every B window must stay within [0, 1]")


def simulate_pair(
    pair: PairScenario,
    *,
    rng: np.random.Generator,
    base_log_expr_a: np.ndarray | None = None,
    base_log_expr_b: np.ndarray | None = None,
) -> tuple[SimReplicate, SimReplicate]:
    """Simulate two independently sampled datasets on one shared trajectory."""
    _validate_base_log_expr(pair.a, base_log_expr_a)
    _validate_base_log_expr(pair.b, base_log_expr_b)
    lineage = simulate.binary_lineage([CYCLE_MINUTES] * N_GENERATIONS)
    centres_a = _draw_centres(pair.a, rng)
    centres_b = _draw_centres(pair.b, rng) + pair.offset
    trajectory = simulate.simulate_trajectory(
        lineage,
        pair.a.n_genes,
        segment_length=pair.a.segment_length,
        divergence_deg=pair.a.divergence_deg,
        curvature=pair.a.curvature,
        rng=rng,
    )
    replicate_a = _simulate_dataset(
        pair.a,
        lineage,
        trajectory,
        centres_a,
        rng=rng,
        base_log_expr=base_log_expr_a,
    )
    replicate_b = _simulate_dataset(
        pair.b,
        lineage,
        trajectory,
        centres_b,
        rng=rng,
        base_log_expr=base_log_expr_b,
    )
    return replicate_a, replicate_b


def _failure_rows(
    rep: SimReplicate,
    variant: str,
    metric: str,
    space: str,
    *,
    reason: str | None = None,
) -> pd.DataFrame:
    """Build the three rows used when simulation, basis, or metric estimation failed."""
    rows = []
    failure_reason = rep.reason if reason is None else reason
    for target in TARGETS:
        rows.append(
            {
                "variant": variant,
                "metric": metric,
                "space": space,
                "k": np.nan,
                "target": target,
                "truth": rep.truth[target],
                "truth_pop": rep.truth_pop[target],
                "oracle": rep.truth["s_oracle"] if target == "s" else np.nan,
                "estimate": np.nan,
                "reason": failure_reason,
                "boot_ok": 0,
                "boot_failures": "",
                "boot_sd": np.nan,
                "boot_scale": np.nan,
                "boot_lo": np.nan,
                "boot_hi": np.nan,
                "post_reason": "estimate_failed",
                "post_mean": np.nan,
                "post_lo": np.nan,
                "post_hi": np.nan,
                "info_gain": np.nan,
                "shift": np.nan,
                "prior_lo": np.nan,
                "prior_hi": np.nan,
                "n_geometry": np.nan,
            }
        )
    return pd.DataFrame(rows)


def _failure_string(failures: dict[str, int]) -> str:
    """Format estimation failure counts in the fixed reason order."""
    return ";".join(
        f"{reason}={failures[reason]}"
        for reason in ESTIMATION_REASONS
        if failures.get(reason, 0) > 0
    )


def _bootstrap_values(
    values: np.ndarray, failures: dict[str, int], min_boot_ok: int
) -> tuple[int, str, float, float, float, float]:
    """Summarize one bootstrap vector with the requested minimum-success rule."""
    boot_ok = int(values.size)
    boot_failures = _failure_string(failures)
    if boot_ok < min_boot_ok:
        return boot_ok, boot_failures, np.nan, np.nan, np.nan, np.nan
    boot_sd = float(np.std(values, ddof=1))
    median = float(np.median(values))
    boot_scale = float(1.4826 * np.median(np.abs(values - median)))
    boot_lo, boot_hi = np.quantile(values, [0.025, 0.975], method="linear")
    return boot_ok, boot_failures, boot_sd, boot_scale, float(boot_lo), float(boot_hi)


@dataclass(frozen=True)
class _PointEstimates:
    """Store point junction and segment estimates for one cluster map."""

    start: landmarks.Junction | None
    end: landmarks.Junction | None
    s_value: float
    start_reason: str
    end_reason: str
    s_reason: str
    grandchildren_start: tuple[tuple[landmarks.Cluster, landmarks.Cluster], ...] | None
    grandchildren_end: tuple[tuple[landmarks.Cluster, landmarks.Cluster], ...] | None


def _estimate_points(clusters: dict[str, landmarks.Cluster], variant: str) -> _PointEstimates:
    """Estimate both junctions and s from one cluster map for T3.4."""
    grandchildren_start = None
    grandchildren_end = None
    if variant == "next_generation":
        grandchildren_start = (
            (clusters["r00"], clusters["r01"]),
            (clusters["r10"], clusters["r11"]),
        )
        grandchildren_end = (
            (clusters["r000"], clusters["r001"]),
            (clusters["r010"], clusters["r011"]),
        )
    start = None
    end = None
    start_reason = ""
    end_reason = ""
    s_value = np.nan
    s_reason = ""
    try:
        start = landmarks.estimate_junction(
            clusters["r"],
            clusters["r0"],
            clusters["r1"],
            variant=variant,
            grandchildren=grandchildren_start,
        )
    except EstimationError as error:
        start_reason = error.reason
    try:
        end = landmarks.estimate_junction(
            clusters["r0"],
            clusters["r00"],
            clusters["r01"],
            variant=variant,
            grandchildren=grandchildren_end,
        )
    except EstimationError as error:
        end_reason = error.reason
    if start is not None and end is not None:
        try:
            s_value = landmarks.segment_s(clusters["r0"].cells.mean(axis=0), start, end)
        except EstimationError as error:
            s_reason = error.reason
    return _PointEstimates(
        start,
        end,
        s_value,
        start_reason,
        end_reason,
        next((reason for reason in (start_reason, end_reason, s_reason) if reason), ""),
        grandchildren_start,
        grandchildren_end,
    )


def _subspace_bootstrap_summaries(
    Z: np.ndarray,
    labels: np.ndarray,
    units: np.ndarray,
    nodes: list[str],
    *,
    variant: str,
    rule: str,
    value: float,
    n_boot: int,
    min_boot_ok: int,
    rng: np.random.Generator,
    strata: dict[str, str] | None = None,
    point_basis: subspace.Basis | None = None,
) -> tuple[
    dict[str, tuple[int, str, float, float, float, float]],
    tuple[landmarks.SegmentGeometry, ...],
]:
    """Bootstrap subspace estimates with one jointly resampled basis per replicate."""
    node_rows = [np.flatnonzero(labels == node) for node in nodes]
    successful: dict[str, list[float]] = {target: [] for target in TARGETS}
    failures: dict[str, dict[str, int]] = {target: {} for target in TARGETS}
    geometries: list[landmarks.SegmentGeometry] = []

    def add_failure(target: str, reason: str) -> None:
        """Record one failure for one target in one bootstrap replicate."""
        failures[target][reason] = failures[target].get(reason, 0) + 1

    for _ in range(n_boot):
        indices = landmarks.resample_units(
            [units[rows] for rows in node_rows], rng=rng, strata=strata
        )
        rows_b = np.concatenate(
            [rows[index] for rows, index in zip(node_rows, indices, strict=True)]
        )
        Zb = Z[rows_b]
        labels_b = labels[rows_b]
        units_b = units[rows_b]
        if point_basis is None:
            try:
                basis_b = subspace.centroid_basis(Zb, labels_b, nodes, rule=rule, value=value)
            except EstimationError as error:
                for target in TARGETS:
                    add_failure(target, error.reason)
                continue
        else:
            basis_b = point_basis
        Pb = Zb @ basis_b.V
        clusters_b = {
            node: landmarks.Cluster(Pb[labels_b == node], units_b[labels_b == node])
            for node in nodes
        }
        point_b = _estimate_points(clusters_b, variant)
        if point_b.start_reason:
            add_failure("tau_start", point_b.start_reason)
            add_failure("s", point_b.start_reason)
        else:
            assert point_b.start is not None
            successful["tau_start"].append(point_b.start.tau)
        if point_b.end_reason:
            add_failure("tau_end", point_b.end_reason)
            if not point_b.start_reason:
                add_failure("s", point_b.end_reason)
        else:
            assert point_b.end is not None
            successful["tau_end"].append(point_b.end.tau)
        if not point_b.start_reason and not point_b.end_reason:
            if point_b.s_reason:
                add_failure("s", point_b.s_reason)
            else:
                successful["s"].append(point_b.s_value)
                geometries.append(
                    landmarks.SegmentGeometry(
                        clusters_b["r0"].cells.mean(axis=0), point_b.start, point_b.end
                    )
                )
    return (
        {
            target: _bootstrap_values(np.asarray(successful[target]), failures[target], min_boot_ok)
            for target in TARGETS
        },
        tuple(geometries),
    )


def analyze_replicate(
    rep: SimReplicate,
    scenario: Scenario,
    *,
    variant: str,
    metric: str,
    space: str,
    n_boot: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Analyze one simulated replicate under one junction variant and metric.

    Parameters
    ----------
    rep : SimReplicate
        Simulated data and truth.
    scenario : Scenario
        Scenario controlling the clock prior and analysis configuration.
    variant : str
        One member of ``VARIANTS``.
    metric : str
        One member of ``METRICS``.
    space : str
        One member of ``SPACES``; non-full spaces use the centroid basis.
    n_boot : int
        Number of bootstrap replicates for each of the three bootstrap calls.
    rng : numpy.random.Generator
        Generator used only by the three bootstraps.

    Returns
    -------
    pandas.DataFrame
        Three target rows with columns from ``variant`` through ``prior_hi``.

    Raises
    ------
    ValueError
        If the variant, metric, or bootstrap count is invalid.
    EstimationError
        Never for specified point-estimate or posterior failures; those are recorded.

    Notes
    -----
    Design ref: task spec 0b2a2 T3.4. Calls go through the imported ``landmarks``,
    ``progress`` and ``subspace`` modules so tests can monkeypatch the library functions.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant: {variant!r}")
    if metric not in METRICS:
        raise ValueError(f"unknown metric: {metric!r}")
    if space not in SPACES:
        raise ValueError(f"unknown space: {space!r}")
    if (variant, metric, space) not in CONFIGS:
        raise ValueError(f"configuration {(variant, metric, space)!r} is not in CONFIGS")
    _count(n_boot, "n_boot", 1)
    if rep.reason:
        return _failure_rows(rep, variant, metric, space)
    if rep.X is None:
        raise ValueError("rep.X is None for a successful replicate")
    strata: dict[str, str] | None = None
    if scenario.boot_method == "stratified_mad":
        seen_stages: dict[str, str] = {}
        for unit_value, stage_value in zip(rep.obs["unit"], rep.obs["stage"], strict=True):
            unit = str(unit_value)
            stage = str(stage_value)
            previous = seen_stages.get(unit)
            if previous is not None and previous != stage:
                raise ValueError(f"unit {unit!r} has multiple stages: {previous!r}, {stage!r}")
            seen_stages[unit] = stage
        strata = seen_stages
    metric_kind = {
        "noise_shrink": ("noise", True),
        "noise_raw": ("noise", False),
        "euclid": ("euclid", True),
        "zscore": ("zscore", True),
    }[metric]
    labels = rep.obs["label"].to_numpy()
    units = rep.obs["unit"].to_numpy()
    try:
        estimate = progress.metric_variance(rep.X, labels, metric_kind[0], shrink=metric_kind[1])
    except EstimationError as error:
        failed = SimReplicate(
            None, rep.obs, rep.truth, error.reason, rep.calibration, rep.lineage, rep.truth_pop
        )
        return _failure_rows(failed, variant, metric, space)
    Z = progress.whiten(rep.X, estimate.var)
    k = np.nan
    point_basis: subspace.Basis | None = None
    if space == "full":
        analysis_matrix = Z
    else:
        rule, value = SPACE_RULES[space]
        try:
            point_basis = subspace.centroid_basis(
                Z,
                labels,
                list(rep.lineage),
                rule=rule,
                value=value,
            )
        except EstimationError as error:
            return _failure_rows(rep, variant, metric, space, reason=error.reason)
        analysis_matrix = Z @ point_basis.V
        k = float(point_basis.k)
    clusters = {
        node: landmarks.Cluster(analysis_matrix[labels == node], units[labels == node])
        for node in rep.lineage
    }
    points = _estimate_points(clusters, variant)
    start = points.start
    end = points.end
    s_value = points.s_value
    start_reason = points.start_reason
    end_reason = points.end_reason
    s_reason = points.s_reason
    grandchildren_start = points.grandchildren_start
    grandchildren_end = points.grandchildren_end

    if space == "full":
        start_boot = landmarks.bootstrap_junction(
            clusters["r"],
            clusters["r0"],
            clusters["r1"],
            variant=variant,
            grandchildren=grandchildren_start,
            n_boot=n_boot,
            rng=rng,
            strata=strata,
        )
        end_boot = landmarks.bootstrap_junction(
            clusters["r0"],
            clusters["r00"],
            clusters["r01"],
            variant=variant,
            grandchildren=grandchildren_end,
            n_boot=n_boot,
            rng=rng,
            strata=strata,
        )
        segment_boot = landmarks.bootstrap_segment_s(
            clusters["r"],
            clusters["r0"],
            clusters["r1"],
            clusters["r00"],
            clusters["r01"],
            variant=variant,
            grandchildren_start=grandchildren_start,
            grandchildren_end=grandchildren_end,
            n_boot=n_boot,
            rng=rng,
            strata=strata,
        )
        boot_summaries = {
            "tau_start": _bootstrap_values(
                start_boot.taus, start_boot.failures, scenario.min_boot_ok
            ),
            "tau_end": _bootstrap_values(end_boot.taus, end_boot.failures, scenario.min_boot_ok),
            "s": _bootstrap_values(segment_boot.s, segment_boot.failures, scenario.min_boot_ok),
        }
        geometries = segment_boot.geometry
    else:
        rule, value = SPACE_RULES[space]
        boot_summaries, geometries = _subspace_bootstrap_summaries(
            Z,
            labels,
            units,
            list(rep.lineage),
            variant=variant,
            rule=rule,
            value=value,
            n_boot=n_boot,
            min_boot_ok=scenario.min_boot_ok,
            rng=rng,
            strata=strata,
            point_basis=point_basis if space in FROZEN_SPACES else None,
        )
    phi = analysis_prior_interval(scenario)
    prior = landmarks.tau_prior(phi, phi, speed_ratio=scenario.prior_speed_ratio)
    prior_post = landmarks.posterior_summary(prior, prior)
    tau_posteriors: dict[str, landmarks.Posterior | None] = {
        "tau_start": None,
        "tau_end": None,
    }
    rows: list[dict[str, Any]] = []
    point_values = {
        "tau_start": np.nan if start is None else start.tau,
        "tau_end": np.nan if end is None else end.tau,
    }
    point_reasons_by_target = {"tau_start": start_reason, "tau_end": end_reason}
    for target in ("tau_start", "tau_end"):
        boot_ok, boot_failures, boot_sd, boot_scale, boot_lo, boot_hi = boot_summaries[target]
        sd_used = boot_scale if scenario.boot_method == "stratified_mad" else boot_sd
        post_reason = "estimate_failed" if point_reasons_by_target[target] else ""
        post_mean = post_lo = post_hi = info_gain = shift = np.nan
        if not post_reason:
            if boot_ok < scenario.min_boot_ok or sd_used == 0:
                post_reason = "insufficient_boot"
            else:
                try:
                    posterior = landmarks.tau_posterior(prior, point_values[target], sd_used)
                except EstimationError as error:
                    post_reason = error.reason
                else:
                    tau_posteriors[target] = posterior
                    post_mean = posterior.mean
                    post_lo = posterior.q025
                    post_hi = posterior.q975
                    info_gain = posterior.info_gain
                    shift = posterior.shift
        rows.append(
            {
                "variant": variant,
                "metric": metric,
                "space": space,
                "k": k,
                "target": target,
                "truth": rep.truth[target],
                "truth_pop": rep.truth_pop[target],
                "oracle": np.nan,
                "estimate": point_values[target],
                "reason": point_reasons_by_target[target],
                "boot_ok": boot_ok,
                "boot_failures": boot_failures,
                "boot_sd": boot_sd,
                "boot_scale": boot_scale,
                "boot_lo": boot_lo,
                "boot_hi": boot_hi,
                "post_reason": post_reason,
                "post_mean": post_mean,
                "post_lo": post_lo,
                "post_hi": post_hi,
                "info_gain": info_gain,
                "shift": shift,
                "prior_lo": prior_post.q025,
                "prior_hi": prior_post.q975,
                "n_geometry": np.nan,
            }
        )
    prior_lo = prior_hi = post_lo = post_hi = np.nan
    n_geometry = np.nan
    s_post_reason = ""
    boot_ok, boot_failures, boot_sd, boot_scale, boot_lo, boot_hi = boot_summaries["s"]
    if s_reason:
        s_post_reason = "estimate_failed"
    elif scenario.s_interval == "boot_geometry" and boot_ok < scenario.min_boot_ok:
        s_post_reason = "insufficient_boot"
    else:
        query = clusters["r0"].cells.mean(axis=0)
        prior_error = ""
        if scenario.s_interval == "boot_geometry":
            try:
                prior_lo, prior_hi, n_prior = landmarks.s_interval_resampled(
                    geometries, prior_post, prior_post
                )
            except EstimationError as error:
                prior_error = error.reason
            else:
                if n_prior < scenario.min_boot_ok:
                    prior_lo = prior_hi = np.nan
                    prior_error = "insufficient_boot"
        else:
            try:
                prior_lo, prior_hi = landmarks.s_interval(query, start, prior_post, end, prior_post)
            except EstimationError as error:
                prior_error = error.reason
        post_error = ""
        if tau_posteriors["tau_start"] is not None and tau_posteriors["tau_end"] is not None:
            try:
                if scenario.s_interval == "boot_geometry":
                    post_lo, post_hi, used = landmarks.s_interval_resampled(
                        geometries,
                        tau_posteriors["tau_start"],
                        tau_posteriors["tau_end"],
                    )
                    n_geometry = float(used)
                    if used < scenario.min_boot_ok:
                        post_lo = post_hi = np.nan
                        post_error = "insufficient_boot"
                else:
                    post_lo, post_hi = landmarks.s_interval(
                        query,
                        start,
                        tau_posteriors["tau_start"],
                        end,
                        tau_posteriors["tau_end"],
                    )
            except EstimationError as error:
                post_error = error.reason
        else:
            post_error = "posterior_failed"
        s_post_reason = prior_error or post_error
    rows.append(
        {
            "variant": variant,
            "metric": metric,
            "space": space,
            "k": k,
            "target": "s",
            "truth": rep.truth["s"],
            "truth_pop": rep.truth_pop["s"],
            "oracle": rep.truth["s_oracle"],
            "estimate": s_value,
            "reason": s_reason,
            "boot_ok": boot_ok,
            "boot_failures": boot_failures,
            "boot_sd": boot_sd,
            "boot_scale": boot_scale,
            "boot_lo": boot_lo,
            "boot_hi": boot_hi,
            "post_reason": s_post_reason,
            "post_mean": np.nan,
            "post_lo": post_lo,
            "post_hi": post_hi,
            "info_gain": np.nan,
            "shift": np.nan,
            "prior_lo": prior_lo,
            "prior_hi": prior_hi,
            "n_geometry": n_geometry,
        }
    )
    return pd.DataFrame(rows)


REPLICATE_COLUMNS = (
    "scenario",
    "replicate",
    "variant",
    "metric",
    "space",
    "k",
    "target",
    "truth",
    "truth_pop",
    "oracle",
    "estimate",
    "reason",
    "boot_ok",
    "boot_failures",
    "boot_sd",
    "boot_scale",
    "boot_lo",
    "boot_hi",
    "post_reason",
    "post_mean",
    "post_lo",
    "post_hi",
    "info_gain",
    "shift",
    "prior_lo",
    "prior_hi",
    "n_geometry",
)


PAIR_COLUMNS = ("pair", "dataset", *REPLICATE_COLUMNS)


def _validate_config_ids(
    config_ids: Sequence[int], *config_rngs: Sequence[np.random.Generator]
) -> tuple[int, ...]:
    """Validate selected configuration ids and matching generator sequences."""
    try:
        ids = list(config_ids)
    except TypeError as error:
        raise ValueError("config_ids must be a sequence") from error
    if not ids:
        raise ValueError("config_ids must be non-empty")
    if any(
        isinstance(config_id, bool) or not isinstance(config_id, (int, np.integer))
        for config_id in ids
    ):
        raise ValueError("config_ids must contain only integer ids")
    if len(set(ids)) != len(ids):
        raise ValueError("config_ids must be unique")
    if any(config_id < 0 or config_id >= len(CONFIGS) for config_id in ids):
        raise ValueError(f"config_ids must lie in range({len(CONFIGS)})")
    for generators in config_rngs:
        try:
            n_generators = len(generators)
        except TypeError as error:
            raise ValueError("config_rngs must be sequences") from error
        if n_generators != len(ids):
            raise ValueError(f"config_rngs has length {n_generators}, expected {len(ids)}")
    return tuple(int(config_id) for config_id in ids)


def _format_replicate_rows(
    frames: Sequence[pd.DataFrame], *, scenario: str, replicate: int
) -> pd.DataFrame:
    """Apply the fixed columns and dtypes to analyzed target frames."""
    analysis_columns = [
        column for column in REPLICATE_COLUMNS if column not in {"scenario", "replicate"}
    ]
    result = pd.concat(frames, ignore_index=True)[analysis_columns]
    result.insert(0, "replicate", int(replicate))
    result.insert(0, "scenario", scenario)
    string_columns = (
        "scenario",
        "variant",
        "metric",
        "space",
        "target",
        "reason",
        "boot_failures",
        "post_reason",
    )
    for column in string_columns:
        result[column] = result[column].map(str).astype(object)
    result["replicate"] = result["replicate"].astype(np.int64)
    result["boot_ok"] = result["boot_ok"].astype(np.int64)
    numeric_columns = [
        column
        for column in REPLICATE_COLUMNS
        if column not in string_columns and column not in {"replicate", "boot_ok"}
    ]
    for column in numeric_columns:
        result[column] = result[column].astype(np.float64)
    return result


def run_replicate(
    scenario: Scenario,
    replicate: int,
    *,
    data_rng: np.random.Generator,
    config_ids: Sequence[int],
    config_rngs: Sequence[np.random.Generator],
    n_boot: int,
    base_log_expr: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Simulate once and analyze the same data under selected configurations.

    Parameters
    ----------
    scenario : Scenario
        Scenario to simulate.
    replicate : int
        Replicate identifier written into every row.
    data_rng : numpy.random.Generator
        Generator used only for simulation draws.
    config_ids : sequence[int]
        Selected configuration indices in output order.
    config_rngs : sequence[numpy.random.Generator]
        Independent bootstrap generators paired with ``config_ids``.
    n_boot : int
        Number of bootstrap replicates per configuration and target.
    base_log_expr : numpy.ndarray, optional
        Cole gene log-expression profile forwarded unchanged to the simulator.

    Returns
    -------
    tuple[pandas.DataFrame, dict[str, object]]
        Three target rows per selected configuration and the calibration row.

    Raises
    ------
    ValueError
        If configuration ids or generator counts are invalid.

    Notes
    -----
    Design ref: task spec 0b2a2 T3.3. Separate generators preserve configuration
    independence while keeping common simulated data for paired comparisons.
    """
    ids = _validate_config_ids(config_ids, config_rngs)
    _count(n_boot, "n_boot", 1)
    rep = simulate_replicate(scenario, rng=data_rng, base_log_expr=base_log_expr)
    frames = []
    for config_id, config_rng in zip(ids, config_rngs, strict=True):
        variant, metric, space = CONFIGS[config_id]
        frame = analyze_replicate(
            rep,
            scenario,
            variant=variant,
            metric=metric,
            space=space,
            n_boot=n_boot,
            rng=config_rng,
        ).copy()
        frames.append(frame)
    result = _format_replicate_rows(frames, scenario=scenario.name, replicate=replicate)
    calibration = {"scenario": scenario.name, "replicate": int(replicate), "reason": rep.reason}
    calibration.update(rep.calibration)
    return result, calibration


def run_pair_replicate(
    pair: PairScenario,
    replicate: int,
    *,
    data_rng: np.random.Generator,
    config_ids: Sequence[int],
    config_rngs_a: Sequence[np.random.Generator],
    config_rngs_b: Sequence[np.random.Generator],
    n_boot: int,
    base_log_expr_a: np.ndarray | None = None,
    base_log_expr_b: np.ndarray | None = None,
) -> pd.DataFrame:
    """Simulate and analyze both datasets of one paired replicate."""
    ids = _validate_config_ids(config_ids, config_rngs_a, config_rngs_b)
    _count(n_boot, "n_boot", 1)
    rep_a, rep_b = simulate_pair(
        pair,
        rng=data_rng,
        base_log_expr_a=base_log_expr_a,
        base_log_expr_b=base_log_expr_b,
    )
    dataset_frames: list[pd.DataFrame] = []
    for dataset, scenario, rep, generators in (
        ("A", pair.a, rep_a, config_rngs_a),
        ("B", pair.b, rep_b, config_rngs_b),
    ):
        frames = []
        for config_id, config_rng in zip(ids, generators, strict=True):
            variant, metric, space = CONFIGS[config_id]
            frames.append(
                analyze_replicate(
                    rep,
                    scenario,
                    variant=variant,
                    metric=metric,
                    space=space,
                    n_boot=n_boot,
                    rng=config_rng,
                )
            )
        result = _format_replicate_rows(frames, scenario=scenario.name, replicate=replicate)
        result.insert(0, "dataset", dataset)
        result.insert(0, "pair", pair.name)
        dataset_frames.append(result)
    return pd.concat(dataset_frames, ignore_index=True)[list(PAIR_COLUMNS)]


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    """Summarize replicate bias, error, and interval coverage by analysis target.

    Parameters
    ----------
    rows : pandas.DataFrame
        Long-format rows from ``run_replicate`` or an equivalent fixture.

    Returns
    -------
    pandas.DataFrame
        First-appearance ordered summary rows with Monte Carlo standard errors.

    Raises
    ------
    KeyError
        If required grouping or metric columns are absent.

    Notes
    -----
    Design ref: task spec 0b2a2 T3.5. Failure strings follow ``ESTIMATION_REASONS``;
    information statistics use average ranks and ddof-one covariance.
    """
    from lgi import vgates

    group_columns = ["scenario", "variant", "metric", "space", "target"]
    output: list[dict[str, object]] = []
    for keys, group in rows.groupby(group_columns, sort=False, dropna=False):
        scenario, variant, metric, space, target = keys
        finite = np.isfinite(group["estimate"].to_numpy(dtype=np.float64)) & np.isfinite(
            group["truth"].to_numpy(dtype=np.float64)
        )
        errors = group.loc[finite, "estimate"].to_numpy(dtype=np.float64) - group.loc[
            finite, "truth"
        ].to_numpy(dtype=np.float64)
        n_ok = int(errors.size)
        nonempty_reasons = group.loc[group["reason"].astype(str) != "", "reason"].astype(str)
        failures = ";".join(
            f"{reason}={int(np.count_nonzero(nonempty_reasons.to_numpy() == reason))}"
            for reason in ESTIMATION_REASONS
            if np.count_nonzero(nonempty_reasons.to_numpy() == reason) > 0
        )
        summary: dict[str, object] = {
            "scenario": scenario,
            "variant": variant,
            "metric": metric,
            "space": space,
            "target": target,
            "n_rep": int(len(group)),
            "n_ok": n_ok,
            "failures": failures,
            "bias": float(np.mean(errors)) if n_ok else np.nan,
            "bias_mcse": float(np.std(errors, ddof=1) / np.sqrt(n_ok)) if n_ok >= 2 else np.nan,
            "rmse": float(np.sqrt(np.mean(errors**2))) if n_ok else np.nan,
            "mae": float(np.mean(np.abs(errors))) if n_ok else np.nan,
            "mae_median": float(np.median(np.abs(errors))) if n_ok else np.nan,
        }
        if n_ok >= 3:
            truth_values = group.loc[finite, "truth"].to_numpy(dtype=np.float64)
            estimate_values = group.loc[finite, "estimate"].to_numpy(dtype=np.float64)
            truth_centered = truth_values - truth_values.mean()
            estimate_centered = estimate_values - estimate_values.mean()
            truth_var = float(truth_centered @ truth_centered / (n_ok - 1))
            if np.ptp(truth_values) == 0 or np.ptp(estimate_values) == 0:
                info_spearman = info_slope = np.nan
            else:
                truth_rank = pd.Series(truth_values).rank(method="average").to_numpy().copy()
                estimate_rank = pd.Series(estimate_values).rank(method="average").to_numpy().copy()
                truth_rank -= truth_rank.mean()
                estimate_rank -= estimate_rank.mean()
                info_spearman = float(
                    (truth_rank @ estimate_rank)
                    / np.sqrt((truth_rank @ truth_rank) * (estimate_rank @ estimate_rank))
                )
                info_slope = float((truth_centered @ estimate_centered) / (n_ok - 1) / truth_var)
        else:
            info_spearman = info_slope = np.nan
        k_values = group["k"].to_numpy(dtype=np.float64)
        finite_k = k_values[np.isfinite(k_values)]
        summary["info_spearman"] = info_spearman
        summary["info_slope"] = info_slope
        summary["k_median"] = float(np.median(finite_k)) if finite_k.size else np.nan
        truth_pop_values = group["truth_pop"].to_numpy(dtype=np.float64)
        pop_finite = np.isfinite(group["estimate"].to_numpy(dtype=np.float64)) & np.isfinite(
            truth_pop_values
        )
        pop_truth = truth_pop_values[pop_finite]
        pop_estimate = group.loc[pop_finite, "estimate"].to_numpy(dtype=np.float64)
        n_pop_info = int(pop_truth.size)
        if n_pop_info >= 3 and np.ptp(pop_truth) != 0 and np.ptp(pop_estimate) != 0:
            pop_truth_rank = pd.Series(pop_truth).rank(method="average").to_numpy().copy()
            pop_estimate_rank = pd.Series(pop_estimate).rank(method="average").to_numpy().copy()
            pop_truth_rank -= pop_truth_rank.mean()
            pop_estimate_rank -= pop_estimate_rank.mean()
            info_spearman_pop = float(
                (pop_truth_rank @ pop_estimate_rank)
                / np.sqrt(
                    (pop_truth_rank @ pop_truth_rank) * (pop_estimate_rank @ pop_estimate_rank)
                )
            )
        else:
            info_spearman_pop = np.nan
        if n_pop_info <= 3 or not np.isfinite(info_spearman_pop) or abs(info_spearman_pop) == 1:
            info_lower_pop = np.nan
        else:
            info_lower_pop = vgates.fisher_lower(info_spearman_pop, n_pop_info)
        summary["info_spearman_pop"] = info_spearman_pop
        summary["info_lower_pop"] = info_lower_pop
        scale_valid = (
            np.isfinite(group["estimate"].to_numpy(dtype=np.float64))
            & np.isfinite(group["truth_pop"].to_numpy(dtype=np.float64))
            & np.isfinite(group["boot_scale"].to_numpy(dtype=np.float64))
        )
        scale_errors = group.loc[scale_valid, "estimate"].to_numpy(dtype=np.float64) - group.loc[
            scale_valid, "truth_pop"
        ].to_numpy(dtype=np.float64)
        if scale_errors.size >= 3:
            error_median = float(np.median(scale_errors))
            error_scale = float(1.4826 * np.median(np.abs(scale_errors - error_median)))
            scale_ratio = (
                float(np.median(group.loc[scale_valid, "boot_scale"]) / error_scale)
                if error_scale != 0
                else np.nan
            )
        else:
            scale_ratio = np.nan
        summary["scale_ratio"] = scale_ratio
        for kind in INTERVAL_KINDS:
            lower = group[f"{kind}_lo"].to_numpy(dtype=np.float64)
            upper = group[f"{kind}_hi"].to_numpy(dtype=np.float64)
            truth = group["truth"].to_numpy(dtype=np.float64)
            valid = np.isfinite(lower) & np.isfinite(upper) & np.isfinite(truth)
            n_interval = int(np.count_nonzero(valid))
            coverage = (
                float(np.mean((lower[valid] <= truth[valid]) & (truth[valid] <= upper[valid])))
                if n_interval
                else np.nan
            )
            summary[f"n_{kind}"] = n_interval
            summary[f"cover_{kind}"] = coverage
            summary[f"cover_{kind}_mcse"] = (
                float(np.sqrt(coverage * (1 - coverage) / n_interval)) if n_interval else np.nan
            )
            summary[f"width_{kind}"] = (
                float(np.mean(upper[valid] - lower[valid])) if n_interval else np.nan
            )
            pop_valid = np.isfinite(lower) & np.isfinite(upper) & np.isfinite(truth_pop_values)
            n_pop_interval = int(np.count_nonzero(pop_valid))
            pop_coverage = (
                float(
                    np.mean(
                        (lower[pop_valid] <= truth_pop_values[pop_valid])
                        & (truth_pop_values[pop_valid] <= upper[pop_valid])
                    )
                )
                if n_pop_interval
                else np.nan
            )
            summary[f"cover_{kind}_pop"] = pop_coverage
            summary[f"cover_{kind}_pop_mcse"] = (
                float(np.sqrt(pop_coverage * (1 - pop_coverage) / n_pop_interval))
                if n_pop_interval
                else np.nan
            )
            summary[f"cover_{kind}_pop_all"] = float(
                np.count_nonzero(
                    pop_valid & (lower <= truth_pop_values) & (truth_pop_values <= upper)
                )
                / len(group)
            )
        output.append(summary)
    columns = [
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
        *[
            item
            for kind in INTERVAL_KINDS
            for item in (f"n_{kind}", f"cover_{kind}", f"cover_{kind}_mcse", f"width_{kind}")
        ],
        *[
            item
            for kind in INTERVAL_KINDS
            for item in (f"cover_{kind}_pop", f"cover_{kind}_pop_mcse")
        ],
        "info_spearman_pop",
        "info_lower_pop",
        *[f"cover_{kind}_pop_all" for kind in INTERVAL_KINDS],
    ]
    return pd.DataFrame(output, columns=columns)
