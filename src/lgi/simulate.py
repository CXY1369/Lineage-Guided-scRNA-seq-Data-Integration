"""Simulate branching trajectories, platform effects, and label corruption.

Inputs
------
A binary lineage tree, trajectory parameters, pandas cell metadata, and a Generator.

Outputs
-------
Latent whitened positions, cell metadata, platform-transformed expression, and labels.

Design references
-----------------
v0.5 §3A.6 (V1, V7, V8) and task spec 0b1 T3.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SimNode:
    """Describe one node of a simulated binary lineage."""

    name: str
    parent: str | None
    sister: str | None
    children: tuple[str, ...]
    generation: int
    birth: float
    division: float


@dataclass(frozen=True)
class Trajectory:
    """Store start points, displacements, and bends for every lineage node."""

    start: dict[str, np.ndarray]
    displacement: dict[str, np.ndarray]
    bend: dict[str, np.ndarray]


def _finite_scalar(value: float, name: str) -> float:
    scalar = np.asarray(value, dtype=np.float64)
    if scalar.ndim != 0 or not np.isfinite(scalar):
        raise ValueError(f"{name} must be finite: {value}")
    return float(scalar)


def _count(value: object, name: str, *, minimum: int = 1) -> int:
    """Validate an integer count before converting it to a Python int."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    count = int(value)
    if count < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return count


def _matrix(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} has shape {array.shape}, expected a 2-D array")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} has non-finite values: shape {array.shape}")
    return array


def _vector(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} has shape {array.shape}, expected a 1-D array")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} has non-finite values: shape {array.shape}")
    return array


def _unit(value: np.ndarray, name: str) -> np.ndarray:
    norm = float(np.linalg.norm(value))
    if norm == 0:
        raise ValueError(f"{name} has zero norm")
    return value / norm


def binary_lineage(
    cycle_minutes: Sequence[float], *, root: str = "r", start: float = 0.0
) -> dict[str, SimNode]:
    """Build a full binary lineage with generation-specific cycle times.

    Parameters
    ----------
    cycle_minutes : sequence[float]
        One positive finite cycle length per generation.
    root : str, default="r"
        Name of the root node.
    start : float, default=0.0
        Birth time of the root in minutes.

    Returns
    -------
    dict[str, SimNode]
        Nodes ordered by generation and then by name.

    Raises
    ------
    ValueError
        If no generations are supplied, a cycle is nonpositive or nonfinite, or the
        root start time is nonfinite.

    Notes
    -----
    Design ref: task spec 0b1 T3.1. Children are named by appending 0 and 1.
    """
    cycles = np.asarray(cycle_minutes, dtype=np.float64)
    if cycles.ndim != 1 or cycles.size < 1:
        raise ValueError(f"cycle_minutes must contain at least one generation: {cycle_minutes}")
    if not np.all(np.isfinite(cycles)) or np.any(cycles <= 0):
        raise ValueError(f"cycle_minutes must be finite and positive: {cycle_minutes}")
    root_start = _finite_scalar(start, "start")
    nodes: dict[str, SimNode] = {}
    for generation in range(cycles.size):
        if generation == 0:
            names = [root]
        else:
            names = [root + format(index, f"0{generation}b") for index in range(2**generation)]
        for name in names:
            parent = name[:-1] if generation > 0 else None
            sister = None
            if parent is not None:
                sister = parent + ("1" if name[-1] == "0" else "0")
            children = (name + "0", name + "1") if generation + 1 < cycles.size else ()
            birth = root_start if parent is None else nodes[parent].division
            division = birth + float(cycles[generation])
            nodes[name] = SimNode(name, parent, sister, children, generation, birth, division)
    return nodes


def simulate_trajectory(
    lineage: dict[str, SimNode],
    n_genes: int,
    *,
    segment_length: float,
    divergence_deg: float,
    curvature: float,
    rng: np.random.Generator,
) -> Trajectory:
    """Simulate a branching trajectory with fixed three-pass random draw order.

    Parameters
    ----------
    lineage : dict[str, SimNode]
        Binary lineage whose insertion order defines every draw pass.
    n_genes : int
        Number of latent genes.
    segment_length : float
        Length of every trajectory segment in latent whitened units.
    divergence_deg : float
        Sister divergence angle in degrees, in [0, 90).
    curvature : float
        Nonnegative bend magnitude as a fraction of segment length.
    rng : numpy.random.Generator
        Generator used for all random draws.

    Returns
    -------
    Trajectory
        Start, displacement, and bend vectors for every lineage node.

    Raises
    ------
    ValueError
        If a parameter is invalid or a random orthogonal direction is degenerate.

    Notes
    -----
    Design ref: v0.5 §3A.6 and task spec 0b1 T3.1. Draws occur in root, internal-node,
    and all-node passes; bend draws happen even when curvature is zero.
    """
    gene_count = _count(n_genes, "n_genes", minimum=3)
    length = _finite_scalar(segment_length, "segment_length")
    angle = _finite_scalar(divergence_deg, "divergence_deg")
    bend_scale = _finite_scalar(curvature, "curvature")
    if length <= 0:
        raise ValueError(f"segment_length must be > 0: {segment_length}")
    if angle < 0 or angle >= 90:
        raise ValueError(f"divergence_deg must satisfy 0 <= divergence_deg < 90: {divergence_deg}")
    if bend_scale < 0:
        raise ValueError(f"curvature must be >= 0: {curvature}")
    if not lineage:
        raise ValueError("lineage must contain at least one node")
    root_name = next(iter(lineage))
    starts: dict[str, np.ndarray] = {root_name: np.zeros(gene_count, dtype=np.float64)}
    displacements: dict[str, np.ndarray] = {}
    bends: dict[str, np.ndarray] = {}

    root_draw = rng.standard_normal(gene_count)
    displacements[root_name] = length * _unit(root_draw, "root trajectory draw")
    cosine = np.cos(np.deg2rad(angle))
    sine = np.sin(np.deg2rad(angle))

    for name, node in lineage.items():
        if not node.children:
            continue
        if len(node.children) != 2:
            raise ValueError(f"node {name} must have two children: {node.children}")
        parent_direction = _unit(displacements[name], f"displacement for {name}")
        direction_draw = rng.standard_normal(gene_count)
        orthogonal = direction_draw - np.dot(direction_draw, parent_direction) * parent_direction
        sister_direction = _unit(orthogonal, f"sister direction draw for {name}")
        displacements[node.children[0]] = length * (
            cosine * parent_direction + sine * sister_direction
        )
        displacements[node.children[1]] = length * (
            cosine * parent_direction - sine * sister_direction
        )
        for child in node.children:
            starts[child] = starts[name] + displacements[name]

    for name in lineage:
        bend_draw = rng.standard_normal(gene_count)
        direction = _unit(displacements[name], f"displacement for {name}")
        orthogonal = bend_draw - np.dot(bend_draw, direction) * direction
        bends[name] = bend_scale * length * _unit(orthogonal, f"bend direction draw for {name}")
    return Trajectory(starts, displacements, bends)


def position(traj: Trajectory, node: str, phase: np.ndarray) -> np.ndarray:
    """Evaluate a trajectory node at one or more phases.

    Parameters
    ----------
    traj : Trajectory
        Simulated trajectory.
    node : str
        Node name present in traj.
    phase : numpy.ndarray
        Scalar or one-dimensional phase values in [0, 1].

    Returns
    -------
    numpy.ndarray
        A gene vector for a scalar phase or an (n, G) matrix for a phase vector.

    Raises
    ------
    ValueError
        If phase values are nonfinite, outside [0, 1], or have invalid dimensionality.

    Notes
    -----
    Design ref: task spec 0b1 T3.1. The bend term is 4 phase (1-phase) bend.
    """
    values = np.asarray(phase, dtype=np.float64)
    if values.ndim not in (0, 1) or not np.all(np.isfinite(values)):
        raise ValueError(f"phase must be a finite scalar or 1-D array: shape {values.shape}")
    if np.any((values < 0) | (values > 1)):
        raise ValueError(f"phase must lie in [0, 1]: {phase}")
    start = traj.start[node]
    displacement = traj.displacement[node]
    bend = traj.bend[node]
    if values.ndim == 0:
        return start + values * displacement + 4 * values * (1 - values) * bend
    return (
        start[None, :]
        + values[:, None] * displacement[None, :]
        + 4 * values[:, None] * (1 - values[:, None]) * bend[None, :]
    )


def division_point(traj: Trajectory, node: str) -> np.ndarray:
    """Return the endpoint of a node's trajectory segment.

    Parameters
    ----------
    traj : Trajectory
        Simulated trajectory.
    node : str
        Node whose division point is requested.

    Returns
    -------
    numpy.ndarray
        The start point plus displacement.

    Raises
    ------
    KeyError
        If node is not present in the trajectory.

    Notes
    -----
    Design ref: task spec 0b1 T3.1.
    """
    return traj.start[node] + traj.displacement[node]


def _time_range(value: tuple[float, float], name: str = "time_range") -> tuple[float, float]:
    bounds = np.asarray(value, dtype=np.float64)
    if bounds.shape != (2,) or not np.all(np.isfinite(bounds)):
        raise ValueError(f"{name} must contain two finite bounds: {value}")
    lo, hi = (float(item) for item in bounds)
    if lo > hi:
        raise ValueError(f"{name} must satisfy lo <= hi: {value}")
    return lo, hi


def _probability(value: float, name: str) -> float:
    probability = _finite_scalar(value, name)
    if probability < 0 or probability > 1:
        raise ValueError(f"{name} must lie in [0, 1]: {value}")
    return probability


def _metadata_frame(
    records: dict[str, list[object]], n_genes: int
) -> tuple[np.ndarray, pd.DataFrame]:
    columns = ["node", "label", "generation", "time", "phase", "unit", "stage"]
    obs = pd.DataFrame(records, columns=columns)
    obs["generation"] = obs["generation"].astype(np.int64)
    obs["stage"] = obs["stage"].astype(np.int64)
    obs["time"] = obs["time"].astype(np.float64)
    obs["phase"] = obs["phase"].astype(np.float64)
    obs.index = [f"c{i}" for i in range(len(obs))]
    latent = np.empty((len(obs), n_genes), dtype=np.float64)
    return latent, obs


def _alive(lineage: dict[str, SimNode], time: float) -> list[str]:
    return [name for name, node in lineage.items() if node.birth <= time < node.division]


def sample_snapshot(
    lineage: dict[str, SimNode],
    traj: Trajectory,
    windows: Sequence[tuple[float, float]],
    units_per_window: int | Sequence[int],
    *,
    drop_prob: float = 0.0,
    rng: np.random.Generator,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Sample one cell per alive node per snapshot unit.

    Parameters
    ----------
    lineage : dict[str, SimNode]
        Lineage whose dict order defines alive-node row order.
    traj : Trajectory
        Latent trajectory.
    windows : sequence[tuple[float, float]]
        Time windows, one per stage.
    units_per_window : int or sequence[int]
        Positive number of units per window.
    drop_prob : float, default=0.0
        Independent cell-drop probability.
    rng : numpy.random.Generator
        Generator used for all time and drop draws.

    Returns
    -------
    tuple[numpy.ndarray, pandas.DataFrame]
        Latent rows and seven-column cell metadata.

    Raises
    ------
    ValueError
        If arguments are invalid or a sampled time has no alive nodes.

    Notes
    -----
    Design ref: task spec 0b1 T3.2. A time draw and one drop uniform per alive node are
    always made, including when the bounds are equal or drop probability is zero.
    """
    window_list = list(windows)
    validated_windows = [
        _time_range(window, f"windows[{index}]") for index, window in enumerate(window_list)
    ]
    if isinstance(units_per_window, (int, np.integer)) and not isinstance(units_per_window, bool):
        counts = [_count(units_per_window, "units_per_window")] * len(validated_windows)
    else:
        try:
            raw_counts = list(units_per_window)
        except TypeError as error:
            raise ValueError(
                "units_per_window must be an integer or a sequence of integers: "
                f"{units_per_window!r}"
            ) from error
        if len(raw_counts) != len(validated_windows):
            raise ValueError(
                f"units_per_window has length {len(raw_counts)}, expected {len(validated_windows)}"
            )
        counts = [_count(count, "units_per_window") for count in raw_counts]
    probability = _probability(drop_prob, "drop_prob")
    n_genes = next(iter(traj.start.values())).shape[0]
    records: dict[str, list[object]] = {
        "node": [],
        "label": [],
        "generation": [],
        "time": [],
        "phase": [],
        "unit": [],
        "stage": [],
    }
    latent_rows: list[np.ndarray] = []
    for stage, (bounds, count) in enumerate(zip(validated_windows, counts, strict=True)):
        lo, hi = bounds
        for unit_index in range(count):
            time = float(rng.uniform(lo, hi))
            alive = _alive(lineage, time)
            if not alive:
                raise ValueError(f"no alive nodes at sampled time {time}")
            for node_name in alive:
                keep = float(rng.random()) >= probability
                if not keep:
                    continue
                node = lineage[node_name]
                phase = (time - node.birth) / (node.division - node.birth)
                records["node"].append(node_name)
                records["label"].append(node_name)
                records["generation"].append(node.generation)
                records["time"].append(time)
                records["phase"].append(phase)
                records["unit"].append(f"s{stage}u{unit_index}")
                records["stage"].append(stage)
                latent_rows.append(np.asarray(position(traj, node_name, phase), dtype=np.float64))
    _, obs = _metadata_frame(records, n_genes)
    latent = (
        np.vstack(latent_rows).astype(np.float64, copy=False)
        if latent_rows
        else np.empty((0, n_genes), dtype=np.float64)
    )
    return latent, obs


def sample_dense(
    lineage: dict[str, SimNode],
    traj: Trajectory,
    n_cells: int,
    time_range: tuple[float, float],
    n_units: int,
    *,
    rng: np.random.Generator,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Sample dissociated cells from a pooled dense lineage trajectory.

    Parameters
    ----------
    lineage : dict[str, SimNode]
        Lineage whose dict order defines alive-node choices.
    traj : Trajectory
        Latent trajectory.
    n_cells : int
        Number of sampled cells, allowed to be zero.
    time_range : tuple[float, float]
        Inclusive sampling bounds for the time draw.
    n_units : int
        Positive number of pooled units.
    rng : numpy.random.Generator
        Generator used for time, node, and unit draws.

    Returns
    -------
    tuple[numpy.ndarray, pandas.DataFrame]
        Latent rows and seven-column cell metadata.

    Raises
    ------
    ValueError
        If arguments are invalid or a sampled time has no alive nodes.

    Notes
    -----
    Design ref: task spec 0b1 T3.2. Each cell draws time, alive-node index, and unit in
    exactly that order.
    """
    cell_count = _count(n_cells, "n_cells", minimum=0)
    unit_count = _count(n_units, "n_units")
    lo, hi = _time_range(time_range)
    n_genes = next(iter(traj.start.values())).shape[0]
    records: dict[str, list[object]] = {
        "node": [],
        "label": [],
        "generation": [],
        "time": [],
        "phase": [],
        "unit": [],
        "stage": [],
    }
    latent_rows: list[np.ndarray] = []
    for _ in range(cell_count):
        time = float(rng.uniform(lo, hi))
        alive = _alive(lineage, time)
        if not alive:
            raise ValueError(f"no alive nodes at sampled time {time}")
        node_name = alive[int(rng.integers(len(alive)))]
        unit = int(rng.integers(unit_count))
        node = lineage[node_name]
        phase = (time - node.birth) / (node.division - node.birth)
        records["node"].append(node_name)
        records["label"].append(node_name)
        records["generation"].append(node.generation)
        records["time"].append(time)
        records["phase"].append(phase)
        records["unit"].append(f"b{unit}")
        records["stage"].append(-1)
        latent_rows.append(np.asarray(position(traj, node_name, phase), dtype=np.float64))
    _, obs = _metadata_frame(records, n_genes)
    latent = (
        np.vstack(latent_rows).astype(np.float64, copy=False)
        if latent_rows
        else np.empty((0, n_genes), dtype=np.float64)
    )
    return latent, obs


def _platform_parameters(
    sigma: np.ndarray,
    a: np.ndarray | None,
    b: np.ndarray | None,
    n_genes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scales = _vector(sigma, "sigma")
    if scales.shape != (n_genes,) or np.any(scales <= 0):
        raise ValueError(f"sigma shape {scales.shape} must be ({n_genes},) with positive values")
    if a is None:
        affine_scale = np.ones(n_genes, dtype=np.float64)
    else:
        affine_scale = _vector(a, "a")
    if b is None:
        affine_offset = np.zeros(n_genes, dtype=np.float64)
    else:
        affine_offset = _vector(b, "b")
    if affine_scale.shape != (n_genes,) or np.any(affine_scale <= 0):
        raise ValueError(f"a shape {affine_scale.shape} must be ({n_genes},) with positive values")
    if affine_offset.shape != (n_genes,):
        raise ValueError(f"b shape {affine_offset.shape} must be ({n_genes},)")
    return scales, affine_scale, affine_offset


def platform_gaussian(
    latent: np.ndarray,
    sigma: np.ndarray,
    *,
    a: np.ndarray | None = None,
    b: np.ndarray | None = None,
    proportional_noise: bool = True,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply an affine Gaussian platform transform to latent positions.

    Parameters
    ----------
    latent : numpy.ndarray
        Finite latent matrix with cells in rows.
    sigma : numpy.ndarray
        Positive within-state noise scale per gene.
    a, b : numpy.ndarray | None, optional
        Positive per-gene scale and finite offset.
    proportional_noise : bool, default=True
        Scale noise by a when true, or leave noise unscaled when false.
    rng : numpy.random.Generator
        Generator used for the standard-normal noise draw.

    Returns
    -------
    numpy.ndarray
        Platform-transformed expression matrix.

    Raises
    ------
    ValueError
        If an array, scale, or affine parameter is invalid.

    Notes
    -----
    Design ref: v0.5 §3A.1 and task spec 0b1 T3.3. Exactly one standard-normal matrix
    is drawn per call.
    """
    values = _matrix(latent, "latent")
    scales, affine_scale, affine_offset = _platform_parameters(sigma, a, b, values.shape[1])
    noise = rng.standard_normal(values.shape)
    if proportional_noise:
        return affine_scale * scales * (values + noise) + affine_offset
    return affine_scale * scales * values + affine_offset + scales * noise


def state_bias(
    obs: pd.DataFrame,
    n_genes: int,
    *,
    nodes: Sequence[str],
    magnitude: float,
    gene_fraction: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a non-affine state-dependent gene bias.

    Parameters
    ----------
    obs : pandas.DataFrame
        Cell metadata with node and phase columns.
    n_genes : int
        Number of genes.
    nodes : sequence[str]
        Node names receiving the bias.
    magnitude : float
        Absolute bias magnitude at phase one half.
    gene_fraction : float
        Fraction of genes selected without replacement.
    rng : numpy.random.Generator
        Generator used first for gene indices and then for signs.

    Returns
    -------
    numpy.ndarray
        An (n, n_genes) bias matrix.

    Raises
    ------
    ValueError
        If metadata, gene count, magnitude, or gene fraction is invalid.

    Notes
    -----
    Design ref: v0.5 §3A.6 V1 and task spec 0b1 T3.3. The gene-set draw precedes the
    sign draw exactly as specified.
    """
    gene_count = _count(n_genes, "n_genes")
    if not {"node", "phase"} <= set(obs.columns):
        raise ValueError("obs must contain node and phase columns")
    bias_magnitude = _finite_scalar(magnitude, "magnitude")
    fraction = _probability(gene_fraction, "gene_fraction")
    phases = np.asarray(obs["phase"], dtype=np.float64)
    if not np.all(np.isfinite(phases)):
        raise ValueError("obs phase contains non-finite values")
    selected_count = int(round(fraction * gene_count))
    selected = rng.choice(gene_count, size=selected_count, replace=False)
    signs = rng.choice([-1.0, 1.0], size=selected_count)
    bias = np.zeros((len(obs), gene_count), dtype=np.float64)
    matching = np.isin(obs["node"].to_numpy(), list(nodes))
    if selected_count:
        weights = bias_magnitude * np.sin(np.pi * phases[matching])
        bias[np.ix_(matching, selected)] = weights[:, None] * signs[None, :]
    return bias


def platform_counts(
    latent: np.ndarray,
    sigma: np.ndarray,
    *,
    base_log_expr: np.ndarray,
    a: np.ndarray | None = None,
    b: np.ndarray | None = None,
    depth_median: float,
    depth_log_sd: float,
    dispersion: float,
    zero_inflation: float = 0.0,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply a sequencing-depth, overdispersed count platform.

    Parameters
    ----------
    latent : numpy.ndarray
        Finite latent matrix with cells in rows.
    sigma : numpy.ndarray
        Positive within-state noise scale per gene.
    base_log_expr : numpy.ndarray
        Finite baseline natural-log expression per gene.
    a, b : numpy.ndarray | None, optional
        Positive per-gene scale and finite offset.
    depth_median : float
        Positive median sequencing depth.
    depth_log_sd : float
        Nonnegative log-depth standard deviation.
    dispersion : float
        Nonnegative gamma-Poisson dispersion; zero skips the gamma draw.
    zero_inflation : float, default=0.0
        Gene-level dropout probability in [0, 1].
    rng : numpy.random.Generator
        Generator used in the exact eight-step draw order.

    Returns
    -------
    numpy.ndarray
        Nonnegative int64 counts.

    Raises
    ------
    ValueError
        If any input or parameter is invalid.

    Notes
    -----
    Design ref: v0.5 §3A.6 V1 and task spec 0b1 T3.3. Zero-inflation uniforms, when
    enabled, are drawn after Poisson counts.
    """
    values = _matrix(latent, "latent")
    n_cells, n_genes = values.shape
    scales, affine_scale, affine_offset = _platform_parameters(sigma, a, b, n_genes)
    baseline = _vector(base_log_expr, "base_log_expr")
    if baseline.shape != (n_genes,):
        raise ValueError(f"base_log_expr shape {baseline.shape} must be ({n_genes},)")
    median = _finite_scalar(depth_median, "depth_median")
    log_sd = _finite_scalar(depth_log_sd, "depth_log_sd")
    overdispersion = _finite_scalar(dispersion, "dispersion")
    dropout = _probability(zero_inflation, "zero_inflation")
    if median <= 0:
        raise ValueError(f"depth_median must be > 0: {depth_median}")
    if log_sd < 0:
        raise ValueError(f"depth_log_sd must be >= 0: {depth_log_sd}")
    if overdispersion < 0:
        raise ValueError(f"dispersion must be >= 0: {dispersion}")
    noise = rng.standard_normal((n_cells, n_genes))
    eta = affine_scale * (baseline + scales * (values + noise)) + affine_offset
    if n_cells:
        eta_max = np.max(eta, axis=1, keepdims=True)
        probabilities = np.exp(eta - eta_max)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
    else:
        probabilities = np.empty((0, n_genes), dtype=np.float64)
    depth_noise = rng.standard_normal(n_cells)
    depths = median * np.exp(log_sd * depth_noise)
    expected = depths[:, None] * probabilities
    if overdispersion > 0:
        rate = rng.gamma(1 / overdispersion, overdispersion * expected)
    else:
        rate = expected
    counts = rng.poisson(rate)
    if dropout > 0:
        zero_draw = rng.random((n_cells, n_genes))
        counts[zero_draw < dropout] = 0
    return np.asarray(counts, dtype=np.int64)


def log_normalize(counts: np.ndarray, *, scale: float = 1e4) -> np.ndarray:
    """Normalize counts by row totals and apply log1p.

    Parameters
    ----------
    counts : numpy.ndarray
        Finite nonnegative count matrix.
    scale : float, default=1e4
        Positive normalization scale.

    Returns
    -------
    numpy.ndarray
        The log-normalized count matrix.

    Raises
    ------
    ValueError
        If counts, scale, or any row total is invalid.

    Notes
    -----
    Design ref: task spec 0b1 T3.3.
    """
    values = _matrix(counts, "counts")
    if np.any(values < 0):
        raise ValueError("counts must be nonnegative")
    normalization_scale = _finite_scalar(scale, "scale")
    if normalization_scale <= 0:
        raise ValueError(f"scale must be > 0: {scale}")
    row_sums = values.sum(axis=1)
    zero_rows = np.flatnonzero(row_sums == 0)
    if zero_rows.size:
        raise ValueError(f"row {int(zero_rows[0])} has zero count sum")
    return np.log1p(values / row_sums[:, None] * normalization_scale)


def _validate_label_obs(obs: pd.DataFrame, columns: set[str]) -> None:
    missing = columns - set(obs.columns)
    if missing:
        raise ValueError(f"obs is missing columns: {sorted(missing)}")


def swap_sister_labels(
    obs: pd.DataFrame,
    lineage: dict[str, SimNode],
    *,
    prob: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Swap labels to sister names with one uniform draw per row.

    Parameters
    ----------
    obs : pandas.DataFrame
        Metadata with node and label columns.
    lineage : dict[str, SimNode]
        Truth lineage used to find sisters.
    prob : float
        Probability of replacing a label by its sister.
    rng : numpy.random.Generator
        Generator for one uniform draw per row.

    Returns
    -------
    pandas.DataFrame
        Copy of obs with only label changed.

    Raises
    ------
    ValueError
        If metadata or probability is invalid.

    Notes
    -----
    Design ref: v0.5 §3A.6 V7 and task spec 0b1 T3.4. Root rows have no sister and keep
    their labels.
    """
    _validate_label_obs(obs, {"node", "label"})
    probability = _probability(prob, "prob")
    result = obs.copy()
    uniforms = rng.random(len(result))
    labels = result["label"].to_numpy(copy=True)
    for index, (node_name, uniform) in enumerate(
        zip(result["node"].to_numpy(), uniforms, strict=True)
    ):
        sister = lineage[node_name].sister
        if sister is not None and uniform < probability:
            labels[index] = sister
    result["label"] = labels
    return result


def shuffle_labels_within_generation(
    obs: pd.DataFrame,
    *,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Shuffle labels within each generation while preserving its multiset.

    Parameters
    ----------
    obs : pandas.DataFrame
        Metadata with generation and label columns.
    rng : numpy.random.Generator
        Generator used for one permutation per generation.

    Returns
    -------
    pandas.DataFrame
        Copy of obs with only labels shuffled.

    Raises
    ------
    ValueError
        If required metadata columns are missing.

    Notes
    -----
    Design ref: v0.5 §3A.6 V7 and task spec 0b1 T3.4. Rows retain their current order
    within each ascending generation.
    """
    _validate_label_obs(obs, {"generation", "label"})
    result = obs.copy()
    label_position = result.columns.get_loc("label")
    generations = sorted(pd.unique(result["generation"]))
    for generation in generations:
        positions = np.flatnonzero(result["generation"].to_numpy() == generation)
        labels = result.iloc[positions, label_position].to_numpy(copy=True)
        shuffled = labels[rng.permutation(len(labels))]
        result.iloc[positions, label_position] = shuffled
    return result


def contaminate_labels(
    obs: pd.DataFrame,
    *,
    source_label: str,
    target_label: str,
    prob: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Move a random fraction of source labels into one target label.

    Parameters
    ----------
    obs : pandas.DataFrame
        Metadata with label and node columns.
    source_label : str
        Existing label whose rows may be changed.
    target_label : str
        Different label assigned to selected source rows.
    prob : float
        Probability of changing each source row.
    rng : numpy.random.Generator
        Generator for one uniform draw per row.

    Returns
    -------
    pandas.DataFrame
        Copy of obs with only selected source labels changed.

    Raises
    ------
    ValueError
        If labels, probability, or source presence is invalid.

    Notes
    -----
    Design ref: v0.5 §3A.6 V1 and task spec 0b1 T3.4. All validation occurs before the
    required uniform draw.
    """
    _validate_label_obs(obs, {"node", "label"})
    probability = _probability(prob, "prob")
    if source_label == target_label:
        raise ValueError("source_label and target_label must be different")
    source_mask = obs["label"].to_numpy() == source_label
    if not np.any(source_mask):
        raise ValueError(f"source_label is absent: {source_label!r}")
    result = obs.copy()
    uniforms = rng.random(len(result))
    change = source_mask & (uniforms < probability)
    result.loc[change, "label"] = target_label
    return result
