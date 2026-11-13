"""Run the exploratory phase-0b3 diagnosis of late counts-platform bias.

Inputs
------
Simulation scenarios, caller-owned NumPy generators, and raw simulation result tables.

Outputs
-------
Count-platform intermediate parts, six arm-specific replicates, oracle-ladder rows,
screen summaries, and one exploratory outcome.

Design references
-----------------
Task spec 0b3 §§1–8, especially T1.1–T1.14; implementation charter §§2.1, 2.6 and 2.8.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from lgi import landmarks, progress, simstudy, simulate, subspace, vgates
from lgi.errors import EstimationError
from lgi.simstudy import (
    _draw_centres,
    _empty_calibration,
    _estimate_points,
    _simulate_dataset,
    _truth,
    _validate_base_log_expr,
)
from lgi.vgate_prereg import _bias_result, _coverage, _pair_strata

DIAG_SEED = 20261113
DIAG_SMOKE_SEED = 20261114
N_REP = 60
N_BOOT = 100
CONFIG_IDS = (8, 10)
ARMS = ("log1p", "eta", "logp", "meanmap", "pearson", "shiftlog")
CANDIDATES = ("pearson", "shiftlog")
PAIR_ARMS = ("log1p", "pearson", "shiftlog")
IMAGE_ARMS = ("log1p", "eta", "logp", "meanmap")
PLATFORM_INDEX = {"P47": 0, "P70": 1, "P110": 2}
VARIANT_INDEX = {"within": 0, "next_generation": 1}
PEARSON_THETA = 100.0
N_UNITS_LARGE = 100
N_IMAGE = 2000
SCALE = 1e4
LOCATION_MARGIN = 0.05
BIAS_MARGIN = 0.05
PERSISTENCE_MARGIN = 0.10
COVER_MIN = (9, 10)
NEAR = 0.05
FAR = 0.25
NEAR_ROW_FLOOR = 20


@dataclass(frozen=True)
class CountParts:
    """Store all intermediate arrays from one counts-platform draw."""

    counts: np.ndarray
    eta: np.ndarray
    probabilities: np.ndarray
    depths: np.ndarray


@dataclass(frozen=True)
class DiagReplicate:
    """Store one counts replicate and its six filtered analysis arms."""

    arms: dict[str, simstudy.SimReplicate]
    x_all: dict[str, np.ndarray]
    keep: dict[str, np.ndarray]
    parts: CountParts
    lineage: dict[str, simulate.SimNode]
    trajectory: simulate.Trajectory
    centres: np.ndarray
    base_log_expr: np.ndarray
    latent: np.ndarray
    obs: pd.DataFrame
    truth: dict[str, float]
    truth_pop: dict[str, float]


def _matrix(value: np.ndarray, name: str) -> np.ndarray:
    """Validate and return one finite two-dimensional float matrix."""
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite 2-D array, got shape {array.shape}")
    return array


def _vector(value: np.ndarray, name: str) -> np.ndarray:
    """Validate and return one finite one-dimensional float vector."""
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite 1-D array, got shape {array.shape}")
    return array


def _finite(value: float, name: str) -> float:
    """Validate and return one finite scalar."""
    scalar = np.asarray(value, dtype=np.float64)
    if scalar.ndim != 0 or not np.isfinite(scalar):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return float(scalar)


def _probability(value: float, name: str) -> float:
    """Validate and return one probability."""
    result = _finite(value, name)
    if not 0 <= result <= 1:
        raise ValueError(f"{name} must lie in [0, 1], got {value!r}")
    return result


def _nonnegative_int(value: object, name: str) -> int:
    """Validate and return one nonnegative integer."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 0:
        raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")
    return int(value)


def _stable_logp(eta: np.ndarray) -> np.ndarray:
    """Return row-wise log-softmax values using a row maximum."""
    row_max = np.max(eta, axis=1, keepdims=True)
    shifted = eta - row_max
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def platform_counts_parts(
    latent: np.ndarray,
    sigma: np.ndarray,
    *,
    base_log_expr: np.ndarray,
    depth_median: float,
    depth_log_sd: float,
    dispersion: float,
    zero_inflation: float = 0.0,
    rng: np.random.Generator,
) -> CountParts:
    """Replay the counts platform while returning its intermediate arrays.

    Parameters
    ----------
    latent : numpy.ndarray
        Finite latent matrix with cells in rows.
    sigma : numpy.ndarray
        Positive per-gene noise scales.
    base_log_expr : numpy.ndarray
        Finite natural-log baseline expression per gene.
    depth_median : float
        Positive median sequencing depth.
    depth_log_sd : float
        Nonnegative log-depth standard deviation.
    dispersion : float
        Nonnegative gamma-Poisson dispersion.
    zero_inflation : float, default=0.0
        Gene-level dropout probability.
    rng : numpy.random.Generator
        Caller-owned generator for the exact simulator draw order.

    Returns
    -------
    CountParts
        Counts, linear predictors, expected fractions, and cell depths.

    Raises
    ------
    ValueError
        If any input or platform parameter is invalid.

    Notes
    -----
    Design ref: task spec 0b3 T1.2 and ``simulate.platform_counts``. The seven draws
    are replayed locally because ``src/lgi`` never builds a generator and the existing
    public simulator returns counts only.
    """
    values = _matrix(latent, "latent")
    n_cells, n_genes = values.shape
    scales = _vector(sigma, "sigma")
    if scales.shape != (n_genes,) or np.any(scales <= 0):
        raise ValueError(f"sigma shape {scales.shape} must be ({n_genes},) with positive values")
    baseline = _vector(base_log_expr, "base_log_expr")
    if baseline.shape != (n_genes,):
        raise ValueError(f"base_log_expr shape {baseline.shape} must be ({n_genes},)")
    median = _finite(depth_median, "depth_median")
    log_sd = _finite(depth_log_sd, "depth_log_sd")
    overdispersion = _finite(dispersion, "dispersion")
    dropout = _probability(zero_inflation, "zero_inflation")
    if median <= 0:
        raise ValueError(f"depth_median must be > 0: {depth_median}")
    if log_sd < 0:
        raise ValueError(f"depth_log_sd must be >= 0: {depth_log_sd}")
    if overdispersion < 0:
        raise ValueError(f"dispersion must be >= 0: {dispersion}")

    noise = rng.standard_normal((n_cells, n_genes))
    eta = baseline + scales * (values + noise)
    if n_cells:
        eta_max = np.max(eta, axis=1, keepdims=True)
        probabilities = np.exp(eta - eta_max)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
    else:
        probabilities = np.empty((0, n_genes), dtype=np.float64)
    depths = median * np.exp(log_sd * rng.standard_normal(n_cells))
    expected = depths[:, None] * probabilities
    if overdispersion > 0:
        rate = rng.gamma(1 / overdispersion, overdispersion * expected)
    else:
        rate = expected
    counts = rng.poisson(rate)
    if dropout > 0:
        zero_draw = rng.random((n_cells, n_genes))
        counts[zero_draw < dropout] = 0
    return CountParts(
        np.asarray(counts, dtype=np.int64),
        np.asarray(eta, dtype=np.float64),
        np.asarray(probabilities, dtype=np.float64),
        np.asarray(depths, dtype=np.float64),
    )


def transform(arm: str, parts: CountParts, *, dispersion: float) -> np.ndarray:
    """Transform count-platform parts into one of the six diagnostic arms.

    Parameters
    ----------
    arm : str
        One of ``ARMS``.
    parts : CountParts
        Intermediate arrays from :func:`platform_counts_parts`.
    dispersion : float
        Scenario dispersion used by the shifted-log arm.

    Returns
    -------
    numpy.ndarray
        The arm-specific cell-by-gene matrix.

    Raises
    ------
    ValueError
        If the arm is unknown, a shifted-log dispersion is nonpositive, or Pearson or
        shifted-log receives a zero-count cell.

    Notes
    -----
    Design ref: task spec 0b3 §3 and T1.3. The ``log1p`` branch calls
    ``simulate.log_normalize``; ``logp`` uses the private ``_stable_logp`` helper.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm!r}")
    counts = np.asarray(parts.counts, dtype=np.int64)
    if counts.ndim != 2:
        raise ValueError(f"parts.counts must be 2-D, got shape {counts.shape}")
    if arm == "log1p":
        return simulate.log_normalize(counts, scale=SCALE)
    if arm == "eta":
        return np.asarray(parts.eta, dtype=np.float64)
    if arm == "logp":
        return _stable_logp(np.asarray(parts.eta, dtype=np.float64))
    if arm == "meanmap":
        return np.log1p(SCALE * np.asarray(parts.probabilities, dtype=np.float64))

    row_sums = counts.sum(axis=1).astype(np.float64)
    if np.any(row_sums == 0):
        raise ValueError(f"row {int(np.flatnonzero(row_sums == 0)[0])} has zero count sum")
    if arm == "shiftlog":
        overdispersion = _finite(dispersion, "dispersion")
        if overdispersion <= 0:
            raise ValueError(f"dispersion must be > 0 for shiftlog, got {dispersion!r}")
        size_factors = row_sums / row_sums.mean()
        return np.log(counts / size_factors[:, None] + 1 / (4 * overdispersion))

    total = row_sums.sum()
    p_hat = counts.sum(axis=0).astype(np.float64) / total
    mu = row_sums[:, None] * p_hat[None, :]
    raw = np.divide(
        counts - mu,
        np.sqrt(mu + mu**2 / PEARSON_THETA),
        out=np.zeros_like(mu, dtype=np.float64),
        where=mu > 0,
    )
    bound = np.sqrt(counts.shape[0])
    return np.clip(raw, -bound, bound)


def _counts_dataset(
    scenario: simstudy.Scenario,
    lineage: dict[str, simulate.SimNode],
    trajectory: simulate.Trajectory,
    centres: np.ndarray,
    *,
    rng: np.random.Generator,
    base_log_expr: np.ndarray,
) -> DiagReplicate:
    """Sample one counts dataset and build all six filtered arms."""
    latent, obs = simulate.sample_snapshot(
        lineage,
        trajectory,
        simstudy.windows(scenario.window_width, centres),
        scenario.n_units,
        drop_prob=scenario.drop_prob,
        rng=rng,
    )
    parts = platform_counts_parts(
        latent,
        np.full(scenario.n_genes, scenario.counts_sigma, dtype=np.float64),
        base_log_expr=base_log_expr,
        depth_median=scenario.depth_median,
        depth_log_sd=scenario.depth_log_sd,
        dispersion=scenario.dispersion,
        zero_inflation=scenario.zero_inflation,
        rng=rng,
    )
    truth = _truth(lineage, trajectory, latent, obs)
    truth_pop = simstudy._population_truth(
        lineage, trajectory, simstudy.windows(scenario.window_width, centres)
    )
    arms: dict[str, simstudy.SimReplicate] = {}
    x_all: dict[str, np.ndarray] = {}
    keep: dict[str, np.ndarray] = {}
    labels = obs["label"].to_numpy()
    for arm in ARMS:
        matrix = transform(arm, parts, dispersion=scenario.dispersion)
        x_all[arm] = matrix
        try:
            pooled, _ = progress.pooled_variance(matrix, labels)
        except EstimationError as error:
            arm_keep = np.zeros(scenario.n_genes, dtype=bool)
            arms[arm] = simstudy.SimReplicate(
                None,
                obs,
                truth,
                error.reason,
                _empty_calibration(len(obs), centres),
                lineage,
                truth_pop,
            )
        else:
            arm_keep = pooled > 0
            arms[arm] = simstudy.SimReplicate(
                matrix[:, arm_keep],
                obs,
                truth,
                "",
                _empty_calibration(len(obs), centres),
                lineage,
                truth_pop,
            )
        keep[arm] = arm_keep
    return DiagReplicate(
        arms,
        x_all,
        keep,
        parts,
        lineage,
        trajectory,
        np.asarray(centres, dtype=np.float64),
        np.asarray(base_log_expr, dtype=np.float64),
        latent,
        obs,
        truth,
        truth_pop,
    )


def simulate_counts_replicate(
    scenario: simstudy.Scenario,
    *,
    rng: np.random.Generator,
    base_log_expr: np.ndarray,
) -> DiagReplicate:
    """Simulate one counts scenario with the 0b2c draw order and six arms.

    Parameters
    ----------
    scenario : simstudy.Scenario
        Counts scenario satisfying the 0b3 restrictions.
    rng : numpy.random.Generator
        Caller-owned data generator.
    base_log_expr : numpy.ndarray
        Cole baseline log-expression vector.

    Returns
    -------
    DiagReplicate
        Shared simulation data and six filtered arm replicates.

    Raises
    ------
    ValueError
        If the scenario is not an uncorrupted Cole counts scenario.

    Notes
    -----
    Design ref: task spec 0b3 T1.5. Uses ``simstudy._validate_base_log_expr`` and
    ``simstudy._draw_centres`` to preserve the existing simulation sequence.
    """
    if (
        scenario.platform != "counts"
        or scenario.counts_base != "cole"
        or scenario.bias_magnitude != 0
        or scenario.corruption != "none"
    ):
        raise ValueError("scenario must be an uncorrupted Cole counts scenario")
    _validate_base_log_expr(scenario, base_log_expr)
    lineage = simulate.binary_lineage([simstudy.CYCLE_MINUTES] * simstudy.N_GENERATIONS)
    centres = _draw_centres(scenario, rng)
    trajectory = simulate.simulate_trajectory(
        lineage,
        scenario.n_genes,
        segment_length=scenario.segment_length,
        divergence_deg=scenario.divergence_deg,
        curvature=scenario.curvature,
        rng=rng,
    )
    return _counts_dataset(
        scenario,
        lineage,
        trajectory,
        centres,
        rng=rng,
        base_log_expr=base_log_expr,
    )


def simulate_counts_pair(
    pair: simstudy.PairScenario,
    *,
    rng: np.random.Generator,
    base_log_expr_b: np.ndarray,
) -> tuple[simstudy.SimReplicate, DiagReplicate]:
    """Simulate a Gaussian A dataset and a six-arm counts B dataset on one trajectory.

    Parameters
    ----------
    pair : simstudy.PairScenario
        Pair whose A counts base is normal and whose B satisfies T1.5.
    rng : numpy.random.Generator
        Caller-owned data generator.
    base_log_expr_b : numpy.ndarray
        Cole baseline for dataset B.

    Returns
    -------
    tuple[simstudy.SimReplicate, DiagReplicate]
        The unchanged A replicate and diagnostic B replicate.

    Raises
    ------
    ValueError
        If either pair side violates the required platform restrictions.

    Notes
    -----
    Design ref: task spec 0b3 T1.6. The B dataset starts at ``sample_snapshot`` after
    A has been simulated; ``simstudy._validate_base_log_expr``, ``_draw_centres`` and
    ``_simulate_dataset`` are used to preserve the existing pair draw order.
    """
    if pair.a.counts_base != "normal":
        raise ValueError("pair.a.counts_base must be 'normal'")
    b = pair.b
    if (
        b.platform != "counts"
        or b.counts_base != "cole"
        or b.bias_magnitude != 0
        or b.corruption != "none"
    ):
        raise ValueError("pair.b must be an uncorrupted Cole counts scenario")
    _validate_base_log_expr(pair.a, None)
    _validate_base_log_expr(pair.b, base_log_expr_b)
    lineage = simulate.binary_lineage([simstudy.CYCLE_MINUTES] * simstudy.N_GENERATIONS)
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
        base_log_expr=None,
    )
    replicate_b = _counts_dataset(
        pair.b,
        lineage,
        trajectory,
        centres_b,
        rng=rng,
        base_log_expr=base_log_expr_b,
    )
    return replicate_a, replicate_b


def large_sample(
    rep: DiagReplicate,
    scenario: simstudy.Scenario,
    *,
    n_units: int,
    rng: np.random.Generator,
) -> DiagReplicate:
    """Draw the fixed-lineage large sample used by the oracle ladder.

    Parameters
    ----------
    rep : DiagReplicate
        In-data replicate supplying lineage, trajectory, centres, and baseline.
    scenario : simstudy.Scenario
        Counts scenario to replace with the requested unit count.
    n_units : int
        Number of units per generation window.
    rng : numpy.random.Generator
        Caller-owned large-sample generator.

    Returns
    -------
    DiagReplicate
        Large sample with the same deterministic population truth.

    Raises
    ------
    AssertionError
        If deterministic population truth changes unexpectedly.

    Notes
    -----
    Design ref: task spec 0b3 T1.7. Uses the private ``_counts_dataset`` helper and
    asserts its ``truth_pop`` matches the original replicate.
    """
    scenario_large = replace(scenario, n_units=n_units)
    result = _counts_dataset(
        scenario_large,
        rep.lineage,
        rep.trajectory,
        rep.centres,
        rng=rng,
        base_log_expr=rep.base_log_expr,
    )
    assert result.truth_pop == rep.truth_pop
    return result


def true_junction_points(
    lineage: dict[str, simulate.SimNode],
    trajectory: simulate.Trajectory,
    bounds: Sequence[tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Return the two deterministic population centroid-line junction points.

    Parameters
    ----------
    lineage : dict[str, simulate.SimNode]
        Ordered binary lineage.
    trajectory : simulate.Trajectory
        Latent trajectory used by the simulator.
    bounds : sequence[tuple[float, float]]
        Four phase-window bounds in cycle minutes.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Start and end latent centroid-line points.

    Raises
    ------
    ValueError
        If the bounds do not produce the required population cells.
    EstimationError
        If either centroid-line junction is degenerate.

    Notes
    -----
    Design ref: task spec 0b3 §4 and T1.8. The midpoint grid matches
    ``simstudy._population_truth`` without using its private scalar-only return.
    """
    latent_rows: list[np.ndarray] = []
    node_rows: list[str] = []
    for lo, hi in bounds:
        times = (
            lo
            + (np.arange(simstudy.POP_GRID, dtype=np.float64) + 0.5) * (hi - lo) / simstudy.POP_GRID
        )
        for node_name, node in lineage.items():
            alive = (node.birth <= times) & (times < node.division)
            if np.any(alive):
                phase = (times[alive] - node.birth) / (node.division - node.birth)
                latent_rows.append(simulate.position(trajectory, node_name, phase))
                node_rows.extend([node_name] * int(phase.size))
    if not latent_rows:
        raise ValueError("bounds produce no population cells")
    latent = np.vstack(latent_rows).astype(np.float64, copy=False)
    nodes = np.asarray(node_rows)
    centroids = {
        node: latent[nodes == node].mean(axis=0) for node in lineage if np.any(nodes == node)
    }

    def junction(mother: str, daughter_a: str, daughter_b: str) -> np.ndarray:
        """Return one population centroid-line junction point."""
        if not {mother, daughter_a, daughter_b} <= centroids.keys():
            raise ValueError(
                f"missing population centroid for {mother}, {daughter_a}, {daughter_b}"
            )
        mother_centroid = centroids[mother]
        midpoint = (centroids[daughter_a] + centroids[daughter_b]) / 2
        direction = midpoint - mother_centroid
        denominator = float(direction @ direction)
        if denominator == 0:
            raise EstimationError(
                "degenerate_direction", f"degenerate population junction {mother}"
            )
        division = simulate.division_point(trajectory, mother)
        tau = float((division - mother_centroid) @ direction / denominator)
        return mother_centroid + tau * direction

    return junction("r", "r0", "r1"), junction("r0", "r00", "r01")


def junction_image(
    point: np.ndarray,
    arm: str,
    scenario: simstudy.Scenario,
    base_log_expr: np.ndarray,
    *,
    n_cells: int,
    rng: np.random.Generator | None,
) -> np.ndarray:
    """Return the full-length Monte Carlo image of one latent junction point.

    Parameters
    ----------
    point : numpy.ndarray
        Full-length latent point.
    arm : str
        One member of ``IMAGE_ARMS``.
    scenario : simstudy.Scenario
        Counts scenario supplying noise, depth, and dispersion parameters.
    base_log_expr : numpy.ndarray
        Full-length Cole baseline.
    n_cells : int
        Number of image draws or cells.
    rng : numpy.random.Generator or None
        Generator for stochastic arms. ``eta`` ignores it and may receive ``None``.

    Returns
    -------
    numpy.ndarray
        Full-length mean image vector.

    Raises
    ------
    ValueError
        If the arm, point, baseline, or cell count is invalid.

    Notes
    -----
    Design ref: task spec 0b3 §4 and T1.9. ``eta`` draws nothing; ``logp`` and
    ``meanmap`` average T1.3's transform over eta-noise draws; ``log1p`` calls
    ``platform_counts_parts`` and ``simulate.log_normalize`` through ``transform``.
    """
    if arm not in IMAGE_ARMS:
        raise ValueError(f"arm {arm!r} is not an image arm")
    count = _nonnegative_int(n_cells, "n_cells")
    values = _vector(point, "point")
    baseline = _vector(base_log_expr, "base_log_expr")
    if values.size != scenario.n_genes or baseline.size != scenario.n_genes:
        raise ValueError("point and base_log_expr must have scenario.n_genes entries")
    sigma = np.full(scenario.n_genes, scenario.counts_sigma, dtype=np.float64)
    if arm == "eta":
        return baseline + sigma * values
    if rng is None:
        raise ValueError(f"rng is required for image arm {arm!r}")
    if arm == "log1p":
        parts = platform_counts_parts(
            np.repeat(values[None, :], count, axis=0),
            sigma,
            base_log_expr=baseline,
            depth_median=scenario.depth_median,
            depth_log_sd=scenario.depth_log_sd,
            dispersion=scenario.dispersion,
            zero_inflation=scenario.zero_inflation,
            rng=rng,
        )
        return transform("log1p", parts, dispersion=scenario.dispersion).mean(axis=0)
    eta = baseline + sigma * (values[None, :] + rng.standard_normal((count, scenario.n_genes)))
    if arm == "logp":
        return _stable_logp(eta).mean(axis=0)
    probabilities = np.exp(eta - eta.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return np.log1p(SCALE * probabilities).mean(axis=0)


def point_s(
    X: np.ndarray,
    labels: np.ndarray,
    units: np.ndarray,
    lineage: Mapping[str, simulate.SimNode],
    *,
    variant: str,
    var: np.ndarray | None = None,
    junctions: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[float, str]:
    """Compute one point progress estimate using the unchanged fixed4 estimator geometry.

    Parameters
    ----------
    X : numpy.ndarray
        Filtered expression matrix.
    labels : numpy.ndarray
        Cell labels.
    units : numpy.ndarray
        Cell unit labels.
    lineage : mapping
        Ordered lineage nodes.
    variant : str
        Estimator variant, or ``"none"`` when supplied junctions are used.
    var : numpy.ndarray, optional
        Variance to use; estimated with ``progress.metric_variance`` when omitted.
    junctions : tuple[numpy.ndarray, numpy.ndarray], optional
        Observed-space endpoint vectors for the ``"none"`` variant.

    Returns
    -------
    tuple[float, str]
        Point estimate and empty or estimator failure reason.

    Raises
    ------
    ValueError
        If the variant/junction combination is invalid.
    EstimationError
        Never for expected estimator failures; those become the returned reason.

    Notes
    -----
    Design ref: task spec 0b3 T1.10. Uses ``progress.metric_variance``,
    ``subspace.centroid_basis`` and ``simstudy._estimate_points``; supplied junctions
    are whitened with the supplied variance and projected by the same basis.
    """
    if junctions is None:
        if variant not in simstudy.VARIANTS:
            raise ValueError(f"unknown variant: {variant!r}")
    elif variant != "none":
        raise ValueError("variant must be 'none' when junctions are supplied")
    elif len(junctions) != 2:
        raise ValueError("junctions must contain start and end")
    elif var is None:
        raise ValueError("var is required when junctions are supplied")
    try:
        labels_array = np.asarray(labels)
        units_array = np.asarray(units)
        estimate = (
            progress.metric_variance(X, labels_array, "noise", shrink=True) if var is None else None
        )
        used_var = estimate.var if estimate is not None else np.asarray(var, dtype=np.float64)
        Z = progress.whiten(X, used_var)
        basis = subspace.centroid_basis(Z, labels_array, list(lineage), rule="fixed", value=4)
        projected = Z @ basis.V
        if junctions is None:
            clusters = {
                node: landmarks.Cluster(
                    projected[labels_array == node], units_array[labels_array == node]
                )
                for node in lineage
            }
            points = _estimate_points(clusters, variant)
            return float(points.s_value), points.s_reason
        start = progress.whiten(junctions[0], used_var) @ basis.V
        end = progress.whiten(junctions[1], used_var) @ basis.V
        query = projected[labels_array == "r0"].mean(axis=0)
        return float(progress.project_s(query, start, end)), ""
    except EstimationError as error:
        return np.nan, error.reason


def _ladder_value(
    estimate: float,
    reason: str,
    *,
    scenario: simstudy.Scenario,
    rep: DiagReplicate,
    arm: str,
    variant: str,
    step: str,
) -> dict[str, object]:
    """Build one ladder row."""
    return {
        "scenario": scenario.name,
        "replicate": 0,
        "arm": arm,
        "variant": variant,
        "step": step,
        "estimate": estimate,
        "reason": reason,
        "truth": rep.truth["s"],
        "truth_pop": rep.truth_pop["s"],
        "s_oracle": rep.truth["s_oracle"],
    }


def ladder_rows(
    rep: DiagReplicate,
    large: DiagReplicate,
    scenario: simstudy.Scenario,
    images: Mapping[tuple[str, str], np.ndarray],
) -> pd.DataFrame:
    """Return the fixed oracle-ladder point rows for one counts replicate.

    Parameters
    ----------
    rep : DiagReplicate
        In-data replicate.
    large : DiagReplicate
        Same-lineage large sample.
    scenario : simstudy.Scenario
        Counts scenario.
    images : mapping
        Full-length start/end image vectors keyed by image arm and endpoint.

    Returns
    -------
    pandas.DataFrame
        Ladder rows with the ten specified columns.

    Raises
    ------
    ValueError
        If the required arm data or image key is malformed.

    Notes
    -----
    Design ref: task spec 0b3 §4 and T1.11. Uses ``progress.metric_variance`` and
    ``point_s``; the private ``_empty_calibration`` is used upstream by T1.5a.
    Failed in-data filters propagate to all steps, while large-only failures receive
    the required ``large_`` prefix.
    """
    rows: list[dict[str, object]] = []
    labels = rep.obs["label"].to_numpy()
    units = rep.obs["unit"].to_numpy()
    labels_large = large.obs["label"].to_numpy()
    units_large = large.obs["unit"].to_numpy()
    for arm in ARMS:
        in_rep = rep.arms[arm]
        large_rep = large.arms[arm]
        if in_rep.reason or in_rep.X is None:
            variant_values = {
                variant: {
                    step: (np.nan, in_rep.reason) for step in ("in_data", "oracle_sigma", "large_n")
                }
                for variant in simstudy.VARIANTS
            }
            image_value = (np.nan, in_rep.reason)
        else:
            in_values = {
                variant: point_s(in_rep.X, labels, units, rep.lineage, variant=variant)
                for variant in simstudy.VARIANTS
            }
            try:
                oracle_var = progress.metric_variance(
                    large.x_all[arm][:, rep.keep[arm]],
                    labels_large,
                    "noise",
                    shrink=True,
                ).var
            except EstimationError as error:
                oracle_value = (
                    np.nan,
                    "oracle_var_zero" if error.reason == "nonpositive_variance" else error.reason,
                )
                oracle_var = None
            else:
                oracle_value = None
            if large_rep.reason or large_rep.X is None:
                large_values = {
                    variant: (np.nan, f"large_{large_rep.reason}") for variant in simstudy.VARIANTS
                }
                image_value = (np.nan, f"large_{large_rep.reason}")
            else:
                try:
                    large_var = progress.metric_variance(
                        large_rep.X, labels_large, "noise", shrink=True
                    ).var
                except EstimationError as error:
                    large_values = {
                        variant: (np.nan, f"large_{error.reason}") for variant in simstudy.VARIANTS
                    }
                    image_value = (np.nan, f"large_{error.reason}")
                else:
                    large_values = {
                        variant: point_s(
                            large_rep.X,
                            labels_large,
                            units_large,
                            large.lineage,
                            variant=variant,
                            var=large_var,
                        )
                        for variant in simstudy.VARIANTS
                    }
                    if arm in IMAGE_ARMS:
                        start = images[(arm, "start")][large.keep[arm]]
                        end = images[(arm, "end")][large.keep[arm]]
                        image_value = point_s(
                            large_rep.X,
                            labels_large,
                            units_large,
                            large.lineage,
                            variant="none",
                            var=large_var,
                            junctions=(start, end),
                        )
            variant_values = {
                variant: {
                    "in_data": in_values[variant],
                    "oracle_sigma": (
                        point_s(
                            in_rep.X,
                            labels,
                            units,
                            rep.lineage,
                            variant=variant,
                            var=oracle_var,
                        )
                        if oracle_var is not None
                        else oracle_value
                    ),
                    "large_n": large_values[variant],
                }
                for variant in simstudy.VARIANTS
            }
        for variant in simstudy.VARIANTS:
            for step, (estimate, reason) in variant_values[variant].items():
                rows.append(
                    _ladder_value(
                        estimate,
                        reason,
                        scenario=scenario,
                        rep=rep,
                        arm=arm,
                        variant=variant if step != "large_n_latent_junction_image" else "none",
                        step=step,
                    )
                )
        if arm in IMAGE_ARMS:
            estimate, reason = image_value
            rows.append(
                _ladder_value(
                    estimate,
                    reason,
                    scenario=scenario,
                    rep=rep,
                    arm=arm,
                    variant="none",
                    step="large_n_latent_junction_image",
                )
            )
    return pd.DataFrame(
        rows,
        columns=[
            "scenario",
            "replicate",
            "arm",
            "variant",
            "step",
            "estimate",
            "reason",
            "truth",
            "truth_pop",
            "s_oracle",
        ],
    )


def stream_key(stream_index: int, replicate: int, stream: int, seed: int) -> list[int]:
    """Return and validate one four-part NumPy stream key.

    Parameters
    ----------
    stream_index, replicate, stream, seed : int
        Nonnegative stream identifiers and root seed.

    Returns
    -------
    list[int]
        ``[stream_index, replicate, stream, seed]``.

    Raises
    ------
    ValueError
        If any argument is not a nonnegative integer.

    Notes
    -----
    Design ref: task spec 0b3 §6 and T1.12. The script creates generators from this
    key; ``src/lgi`` never constructs one.
    """
    return [
        _nonnegative_int(stream_index, "stream_index"),
        _nonnegative_int(replicate, "replicate"),
        _nonnegative_int(stream, "stream"),
        _nonnegative_int(seed, "seed"),
    ]


def check_in_data(replicates: pd.DataFrame, ladder: pd.DataFrame) -> None:
    """Check that every ladder in-data point equals its raw replicate estimate.

    Parameters
    ----------
    replicates : pandas.DataFrame
        Raw rows with arm and estimator columns.
    ladder : pandas.DataFrame
        T1.11 rows containing the ``in_data`` step.

    Returns
    -------
    None
        The function returns when all corresponding values agree.

    Raises
    ------
    ValueError
        If a key is missing, duplicated, or differs beyond relative tolerance 1e-12.

    Notes
    -----
    Design ref: task spec 0b3 T1.13. The raw rows are selected by target ``s``,
    ``noise_shrink`` and ``fixed4``; no estimator is recomputed here.
    """
    raw = replicates.loc[
        replicates["arm"].isin(ARMS)
        & (replicates["target"] == "s")
        & (replicates["metric"] == "noise_shrink")
        & (replicates["space"] == "fixed4")
    ]
    key = ["scenario", "replicate", "arm", "variant"]
    ladder_key = [*key, "step"]
    if ladder.duplicated(ladder_key).any():
        raise ValueError("ladder contains duplicate keys")
    if raw.duplicated(key).any():
        raise ValueError("replicates contain duplicate in-data keys")
    indexed = raw.set_index(key)
    checks = ladder.loc[ladder["step"] == "in_data"]
    check_keys = set(checks.set_index(key).index)
    for values in indexed.index:
        if values not in check_keys:
            raise ValueError(f"missing ladder in-data row for key {values!r}")
    for _, row in checks.iterrows():
        values = tuple(row[column] for column in key)
        if values not in indexed.index:
            raise ValueError(f"missing in-data replicate row for key {values!r}")
        expected = float(indexed.loc[values, "estimate"])
        actual = float(row["estimate"])
        equal = (np.isnan(expected) and np.isnan(actual)) or bool(
            np.isclose(expected, actual, rtol=1e-12, atol=0, equal_nan=False)
        )
        if not equal:
            raise ValueError(f"in-data mismatch for key {values!r}: {actual} != {expected}")


def _single_summary(replicates: pd.DataFrame, n_rep: int) -> pd.DataFrame:
    """Build T1.14a summary rows from raw single-arm tables."""
    rows: list[dict[str, object]] = []
    grouped = replicates.loc[
        (replicates["target"] == "s")
        & (replicates["metric"] == "noise_shrink")
        & (replicates["space"] == "fixed4")
    ].groupby(["scenario", "arm", "variant"], sort=False, dropna=False)
    for (scenario, arm, variant), group in grouped:
        estimate = group["estimate"].to_numpy(dtype=np.float64)
        truth = group["truth_pop"].to_numpy(dtype=np.float64)
        finite = np.isfinite(estimate) & np.isfinite(truth)
        errors = estimate[finite] - truth[finite]
        post_lo = group["post_lo"].to_numpy(dtype=np.float64)
        post_hi = group["post_hi"].to_numpy(dtype=np.float64)
        post = np.isfinite(post_lo) & np.isfinite(post_hi)
        covered_post, _ = _coverage(group, "post", n_rep)
        misses = post & np.isfinite(truth)
        prior_lo = group["prior_lo"].to_numpy(dtype=np.float64)
        prior_hi = group["prior_hi"].to_numpy(dtype=np.float64)
        prior = np.isfinite(prior_lo) & np.isfinite(prior_hi) & np.isfinite(truth)
        prior_mid_err = (prior_lo[prior] + prior_hi[prior]) / 2 - truth[prior]
        rows.append(
            {
                "scenario": scenario,
                "arm": arm,
                "variant": variant,
                "n_rep": int(n_rep),
                "n_finite": int(np.count_nonzero(finite)),
                "median_err": float(np.median(errors)) if errors.size else np.nan,
                "n_post": int(np.count_nonzero(post)),
                "covered_post": int(covered_post),
                "late_miss": int(np.count_nonzero(post_lo[misses] > truth[misses])),
                "early_miss": int(np.count_nonzero(post_hi[misses] < truth[misses])),
                "median_width_post": (
                    float(np.median(post_hi[post] - post_lo[post])) if np.any(post) else np.nan
                ),
                "median_prior_mid_err": (
                    float(np.median(prior_mid_err)) if prior_mid_err.size else np.nan
                ),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "scenario",
            "arm",
            "variant",
            "n_rep",
            "n_finite",
            "median_err",
            "n_post",
            "covered_post",
            "late_miss",
            "early_miss",
            "median_width_post",
            "median_prior_mid_err",
        ],
    )


def _ladder_summary(ladder: pd.DataFrame) -> pd.DataFrame:
    """Build T1.14b ladder error summaries."""
    columns = [
        "scenario",
        "arm",
        "variant",
        "step",
        "n_finite",
        "median_err",
        "q25_err",
        "q75_err",
    ]
    if ladder.empty:
        return pd.DataFrame(columns=columns)
    rows: list[dict[str, object]] = []
    for keys, group in ladder.groupby(["scenario", "arm", "variant", "step"], sort=False):
        errors = group["estimate"].to_numpy(dtype=np.float64) - group["truth_pop"].to_numpy(
            dtype=np.float64
        )
        errors = errors[np.isfinite(errors)]
        rows.append(
            {
                "scenario": keys[0],
                "arm": keys[1],
                "variant": keys[2],
                "step": keys[3],
                "n_finite": int(errors.size),
                "median_err": float(np.median(errors)) if errors.size else np.nan,
                "q25_err": float(np.quantile(errors, 0.25)) if errors.size else np.nan,
                "q75_err": float(np.quantile(errors, 0.75)) if errors.size else np.nan,
            }
        )
    return pd.DataFrame(rows, columns=columns)


def _pair_platform(pair: str) -> str:
    """Extract the preregistered platform prefix from a pair name."""
    for platform in PLATFORM_INDEX:
        if str(pair).startswith(platform + "_"):
            return platform
    raise ValueError(f"unknown pair platform: {pair!r}")


def _pairs_summary(
    pairs: pd.DataFrame,
    *,
    n_rep: int,
    seed: int,
    make_rng: Callable[[list[int]], Any],
) -> pd.DataFrame:
    """Build T1.14c summaries for candidates and log1p."""
    rows: list[dict[str, object]] = []
    for arm in PAIR_ARMS:
        arm_index = ARMS.index(arm)
        selected = pairs.loc[
            pairs["arm"].isin(("gaussian", arm))
            & pairs["pair"]
            .map(lambda value: _pair_platform(str(value)))
            .isin(PLATFORM_INDEX.keys())
            & (pairs["target"] == "s")
            & (pairs["metric"] == "noise_shrink")
            & (pairs["space"] == "fixed4")
        ].copy()
        selected["platform"] = selected["pair"].map(_pair_platform)
        for platform_index, platform in enumerate(PLATFORM_INDEX):
            names = [f"{platform}_d{offset}" for offset in (0, 10, 20, 25)]
            for variant_index, variant in enumerate(simstudy.VARIANTS):
                frame = selected.loc[
                    selected["platform"].eq(platform) & selected["variant"].eq(variant)
                ]
                errors_a, errors_b, _ = _pair_strata(frame, names, variant)
                bias_diff, bias_lo, bias_hi, n_bias, _, _ = _bias_result(
                    errors_a,
                    errors_b,
                    required=4 * n_rep,
                    make_rng=make_rng,
                    key=[9101, platform_index, variant_index, arm_index, seed],
                )
                n_near = k_near = np.nan
                if not frame.empty and set(frame["dataset"].astype(str)) == {"A", "B"}:
                    outcome_input = frame.copy()
                    outcomes = vgates.pair_outcomes(outcome_input, near=NEAR, far=FAR)
                    if not outcomes.empty:
                        pooled = vgates.pooled_pairing(
                            outcomes.assign(platform=platform),
                            by=("platform", "variant", "metric", "space"),
                        )
                        if not pooled.empty:
                            n_near = int(pooled.iloc[0]["n_near"])
                            k_near = int(pooled.iloc[0]["k_near"])
                rows.append(
                    {
                        "platform": platform,
                        "arm": arm,
                        "variant": variant,
                        "bias_diff": bias_diff,
                        "bias_lo": bias_lo,
                        "bias_hi": bias_hi,
                        "n_bias": n_bias,
                        "n_near": n_near,
                        "k_near": k_near,
                    }
                )
    return pd.DataFrame(
        rows,
        columns=[
            "platform",
            "arm",
            "variant",
            "bias_diff",
            "bias_lo",
            "bias_hi",
            "n_bias",
            "n_near",
            "k_near",
        ],
    )


def _summary_lookup(
    summary: pd.DataFrame, scenario: str, arm: str, variant: str
) -> pd.Series | None:
    """Return one single summary row or None."""
    rows = summary.loc[
        (summary["scenario"] == scenario)
        & (summary["arm"] == arm)
        & (summary["variant"] == variant)
    ]
    return None if rows.empty else rows.iloc[0]


def _screen_row(
    candidate: str,
    criterion: str,
    value: float,
    margin: float,
    met: bool,
    detail: str = "",
) -> dict[str, object]:
    """Build one screen row."""
    return {
        "candidate": candidate,
        "criterion": criterion,
        "value": value,
        "margin": margin,
        "met": bool(met),
        "detail": detail,
        "label": "exploratory",
    }


def screen(
    replicates: pd.DataFrame,
    pairs: pd.DataFrame,
    ladder: pd.DataFrame,
    *,
    n_rep: int,
    seed: int,
    make_rng: Callable[[list[int]], Any],
) -> dict[str, pd.DataFrame]:
    """Summarize raw diagnosis tables and apply the prespecified exploratory screen.

    Parameters
    ----------
    replicates : pandas.DataFrame
        Raw single-arm rows.
    pairs : pandas.DataFrame
        Raw paired A/B rows.
    ladder : pandas.DataFrame
        Raw oracle-ladder rows.
    n_rep : int
        Number of planned replicates.
    seed : int
        Root seed used in the screen bootstrap key.
    make_rng : callable
        Callable accepting a five-integer screen key and returning a generator.

    Returns
    -------
    dict[str, pandas.DataFrame]
        ``singles_summary``, ``ladder_summary``, ``pairs_summary``, ``screen`` and
        one-row ``outcome`` tables.

    Raises
    ------
    ValueError
        If n_rep is not a positive integer or raw tables lack required columns.

    Notes
    -----
    Design ref: task spec 0b3 T1.14 and §8. Uses the private ``_coverage``,
    ``_pair_strata`` and ``_bias_result`` helpers from ``vgate_prereg``. Every screen
    statistic uses ``truth_pop``; persistence is evaluated before candidate counting.
    """
    if isinstance(n_rep, bool) or not isinstance(n_rep, (int, np.integer)) or n_rep < 1:
        raise ValueError(f"n_rep must be a positive integer, got {n_rep!r}")
    single_summary = _single_summary(replicates, int(n_rep))
    ladder_summary = _ladder_summary(ladder)
    pair_summary = _pairs_summary(pairs, n_rep=int(n_rep), seed=int(seed), make_rng=make_rng)
    cole_like = (
        "cole_counts_L47",
        "cole_counts_L70",
        "cole_counts_L110",
        "cole_counts_L70_theta10",
        "cole_counts_L70_large_depth",
    )
    screen_rows: list[dict[str, object]] = []
    eta_rows = [
        _summary_lookup(single_summary, scenario, "eta", "next_generation")
        for scenario in cole_like
    ]
    persistence_medians = [
        float(row["median_err"]) if row is not None else np.nan
        for row in eta_rows[:1] + eta_rows[2:3]
    ]
    persistence_misses = [
        row is not None
        and float(row["median_err"]) >= PERSISTENCE_MARGIN
        and int(row["late_miss"]) > int(row["early_miss"])
        for row in eta_rows[:1] + eta_rows[2:3]
    ]
    persistence = bool(
        len(persistence_medians) == 2
        and all(np.isfinite(value) and value >= PERSISTENCE_MARGIN for value in persistence_medians)
        and all(persistence_misses)
    )
    screen_rows.append(
        _screen_row(
            "eta",
            "persistence_before_counting",
            float(min(persistence_medians))
            if persistence_medians and all(np.isfinite(persistence_medians))
            else np.nan,
            PERSISTENCE_MARGIN,
            persistence,
            "both L47 and L110 require median_err >= 0.10 and late_miss > early_miss",
        )
    )

    log_near_row = pair_summary.loc[
        (pair_summary["platform"] == "P110")
        & (pair_summary["arm"] == "log1p")
        & (pair_summary["variant"] == "next_generation")
    ]
    log_n_near = (
        int(log_near_row.iloc[0]["n_near"])
        if not log_near_row.empty and np.isfinite(log_near_row.iloc[0]["n_near"])
        else 0
    )
    log_k_near = (
        int(log_near_row.iloc[0]["k_near"])
        if not log_near_row.empty and np.isfinite(log_near_row.iloc[0]["k_near"])
        else 0
    )
    for platform in PLATFORM_INDEX:
        for variant in simstudy.VARIANTS:
            log_rows = pair_summary.loc[
                (pair_summary["platform"] == platform)
                & (pair_summary["arm"] == "log1p")
                & (pair_summary["variant"] == variant)
            ]
            if log_rows.empty:
                continue
            log_value = log_rows.iloc[0]["n_near"]
            for candidate in CANDIDATES:
                candidate_rows = pair_summary.loc[
                    (pair_summary["platform"] == platform)
                    & (pair_summary["arm"] == candidate)
                    & (pair_summary["variant"] == variant)
                ]
                if candidate_rows.empty:
                    continue
                candidate_value = candidate_rows.iloc[0]["n_near"]
                if (
                    np.isfinite(log_value)
                    and np.isfinite(candidate_value)
                    and int(log_value) != int(candidate_value)
                ):
                    raise ValueError(
                        f"n_near differs for {platform} {variant}: "
                        f"log1p={log_value}, {candidate}={candidate_value}"
                    )
    screen_rows.append(
        _screen_row(
            "log1p",
            "reference_near",
            float(log_k_near / log_n_near) if log_n_near else np.nan,
            float(log_n_near),
            True,
            f"n_near={log_n_near}, k_near={log_k_near}",
        )
    )

    passing: list[str] = []
    for candidate in CANDIDATES:
        rows = [
            _summary_lookup(single_summary, scenario, candidate, "next_generation")
            for scenario in cole_like
        ]
        finite_pass = all(
            row is not None and COVER_MIN[1] * int(row["n_finite"]) >= COVER_MIN[0] * int(n_rep)
            for row in rows
        )
        finite_values = [int(row["n_finite"]) / int(n_rep) for row in rows if row is not None]
        location_rows = rows
        median_values = [float(row["median_err"]) for row in location_rows if row is not None]
        location_pass = len(median_values) == len(location_rows) and all(
            np.isfinite(value) and abs(value) < LOCATION_MARGIN for value in median_values
        )
        coverage_row = _summary_lookup(
            single_summary, "cole_counts_L110", candidate, "next_generation"
        )
        covered = int(coverage_row["covered_post"]) if coverage_row is not None else 0
        coverage_pass = COVER_MIN[1] * covered >= COVER_MIN[0] * int(n_rep)
        bias_rows = pair_summary.loc[
            (pair_summary["arm"] == candidate)
            & (pair_summary["variant"] == "next_generation")
            & pair_summary["platform"].isin(("P47", "P70", "P110"))
        ]
        bias_values = bias_rows["bias_diff"].to_numpy(dtype=np.float64)
        bias_pass = (
            len(bias_rows) == 3
            and np.all(np.isfinite(bias_values))
            and np.all(np.abs(bias_values) < BIAS_MARGIN)
        )
        near_row = pair_summary.loc[
            (pair_summary["platform"] == "P110")
            & (pair_summary["arm"] == candidate)
            & (pair_summary["variant"] == "next_generation")
        ]
        if near_row.empty or not np.isfinite(near_row.iloc[0]["n_near"]):
            near_pass = False
            n_near = 0
            k_near = 0
        else:
            n_near = int(near_row.iloc[0]["n_near"])
            k_near = int(near_row.iloc[0]["k_near"])
            near_pass = n_near >= NEAR_ROW_FLOOR and k_near * log_n_near >= log_k_near * n_near
        criteria = {
            "finite_rows": finite_pass,
            "location": location_pass,
            "coverage": coverage_pass,
            "pair_bias": bias_pass,
            "near_pairing": near_pass,
        }
        screen_rows.extend(
            [
                _screen_row(
                    candidate,
                    "finite_rows",
                    min(finite_values) if finite_values else np.nan,
                    COVER_MIN[0] / COVER_MIN[1],
                    finite_pass,
                ),
                _screen_row(
                    candidate,
                    "location",
                    max(np.abs(median_values)) if median_values else np.nan,
                    LOCATION_MARGIN,
                    location_pass,
                ),
                _screen_row(
                    candidate,
                    "coverage",
                    covered / int(n_rep),
                    COVER_MIN[0] / COVER_MIN[1],
                    coverage_pass,
                ),
                _screen_row(
                    candidate,
                    "pair_bias",
                    float(np.max(np.abs(bias_values)))
                    if bias_values.size and np.all(np.isfinite(bias_values))
                    else np.nan,
                    BIAS_MARGIN,
                    bias_pass,
                ),
                _screen_row(
                    candidate,
                    "near_pairing",
                    float(k_near / n_near) if n_near else np.nan,
                    float(log_k_near / log_n_near) if log_n_near else np.nan,
                    near_pass,
                    f"n_near={n_near}, k_near={k_near}, "
                    f"log1p_n_near={log_n_near}, log1p_k_near={log_k_near}",
                ),
            ]
        )
        if all(criteria.values()):
            passing.append(candidate)
    outcome = (
        "pivot_intrinsic"
        if persistence
        else f"advance:{','.join(passing)}"
        if passing
        else "middle"
    )
    return {
        "singles_summary": single_summary,
        "ladder_summary": ladder_summary,
        "pairs_summary": pair_summary,
        "screen": pd.DataFrame(
            screen_rows,
            columns=["candidate", "criterion", "value", "margin", "met", "detail", "label"],
        ),
        "outcome": pd.DataFrame(
            [
                {
                    "outcome": outcome,
                    "persistence": persistence,
                    "passing_candidates": ",".join(passing),
                    "label": "exploratory",
                }
            ]
        ),
    }
