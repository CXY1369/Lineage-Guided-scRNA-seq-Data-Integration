"""Estimate virtual lineage junctions, bootstrap them, and summarize clock priors.

Inputs
------
Whitened clusters of cells with unit labels, junction summaries, and probability densities.

Outputs
-------
Virtual junctions, bootstrap distributions, tau priors and posteriors, and s intervals.

Design references
-----------------
v0.5 §3A.1, §3A.3, §3A.4 and task spec 0b1 T2.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from lgi.errors import EstimationError
from lgi.progress import project_s

TAU_EDGES = np.linspace(-0.5, 1.5, 2001)
TAU_CENTERS = (TAU_EDGES[:-1] + TAU_EDGES[1:]) / 2
TAU_WIDTH = float(TAU_EDGES[1] - TAU_EDGES[0])


@dataclass(frozen=True)
class Cluster:
    """Hold a whitened cluster without converting or copying its arrays."""

    cells: np.ndarray
    units: np.ndarray

    def __post_init__(self) -> None:
        """Validate arrays without converting or copying them."""
        if not isinstance(self.cells, np.ndarray):
            raise ValueError("cells must be an np.ndarray")
        if self.cells.ndim != 2 or self.cells.dtype != np.dtype(np.float64):
            raise ValueError(f"cells must have dtype float64 and ndim 2, got {self.cells.shape}")
        if not np.all(np.isfinite(self.cells)):
            raise ValueError(f"cells has non-finite values: shape {self.cells.shape}")
        if not isinstance(self.units, np.ndarray):
            raise ValueError("units must be an np.ndarray")
        if self.units.ndim != 1 or self.units.shape[0] != self.cells.shape[0]:
            raise ValueError(
                f"cells shape {self.cells.shape} and units shape {self.units.shape} do not match"
            )
        if not all(isinstance(unit, (str, np.str_)) for unit in self.units):
            raise ValueError(f"units must contain only string labels: {self.units}")


@dataclass(frozen=True)
class Junction:
    """Describe a virtual division junction and its centroid-line embedding."""

    tau: float
    point: np.ndarray
    on_line: np.ndarray
    mother_centroid: np.ndarray
    daughter_midpoint: np.ndarray
    variant: str


@dataclass(frozen=True)
class BootstrapResult:
    """Store successful junction taus and failure counts by estimation reason."""

    taus: np.ndarray
    n_failed: int
    failures: dict[str, int]


@dataclass(frozen=True)
class SegmentGeometry:
    """Store one successful bootstrap replicate's query and endpoint geometry."""

    query: np.ndarray
    start: Junction
    end: Junction


@dataclass(frozen=True)
class SegmentBootstrap:
    """Store joint bootstrap s values, endpoint taus, and failure counts."""

    s: np.ndarray
    tau_start: np.ndarray
    tau_end: np.ndarray
    n_failed: int
    failures: dict[str, int]
    geometry: tuple[SegmentGeometry, ...] = ()


def _vector(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} has shape {array.shape}, expected a 1-D array")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} has non-finite values: shape {array.shape}")
    return array


def _matrix(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} has shape {array.shape}, expected a 2-D array")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} has non-finite values: shape {array.shape}")
    return array


def _count(value: object, name: str, *, minimum: int = 1) -> int:
    """Validate an integer count before converting it to a Python int."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    count = int(value)
    if count < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return count


def _cluster_centroid(cluster: Cluster, name: str) -> np.ndarray:
    if cluster.cells.shape[0] == 0:
        raise EstimationError("too_few_cells", f"{name} cluster has 0 cells, need >= 1")
    return cluster.cells.mean(axis=0)


def _validate_cluster_dimensions(clusters: Sequence[tuple[str, Cluster]]) -> None:
    shapes = {name: cluster.cells.shape for name, cluster in clusters}
    gene_counts = {shape[1] for shape in shapes.values()}
    if len(gene_counts) != 1:
        raise ValueError(f"cluster cell shapes do not share gene dimension: {shapes}")


def division_plane(cm: np.ndarray, c1: np.ndarray, c2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Construct an orthonormal plane from three cluster centroids.

    Parameters
    ----------
    cm, c1, c2 : numpy.ndarray
        Mother and daughter centroids in whitened gene space.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        The mother centroid and the reduced QR basis of the division plane.

    Raises
    ------
    ValueError
        If centroid shapes or values are invalid.
    EstimationError
        If the daughter centroid vectors are collinear or degenerate.

    Notes
    -----
    Design ref: task spec 0b1 T2.2. The plane is defined by the two daughter vectors
    relative to the mother centroid.
    """
    mother = _vector(cm, "cm")
    daughter1 = _vector(c1, "c1")
    daughter2 = _vector(c2, "c2")
    if mother.shape != daughter1.shape or mother.shape != daughter2.shape:
        raise ValueError(
            "centroid shapes do not match: "
            f"cm {mother.shape}, c1 {daughter1.shape}, c2 {daughter2.shape}"
        )
    columns = np.column_stack([daughter1 - mother, daughter2 - mother])
    if columns.shape[0] < 2:
        raise EstimationError("collinear_centroids", f"centroids have shape {mother.shape}")
    Q, R = np.linalg.qr(columns, mode="reduced")
    if abs(R[0, 0]) == 0 or abs(R[1, 1]) <= 1e-9 * abs(R[0, 0]):
        raise EstimationError(
            "collinear_centroids",
            f"collinear centroids cm={mother}, c1={daughter1}, c2={daughter2}",
        )
    return mother, Q


def cluster_direction(cells: np.ndarray, origin: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Estimate the first in-plane principal direction of a cluster.

    Parameters
    ----------
    cells : numpy.ndarray
        Whitened cells in rows.
    origin : numpy.ndarray
        Origin of the in-plane coordinates.
    Q : numpy.ndarray
        Matrix with shape ``(G, 2)`` whose columns span the plane.

    Returns
    -------
    numpy.ndarray
        A deterministic unit direction in the two-dimensional plane.

    Raises
    ------
    ValueError
        If input shapes or values are invalid.
    EstimationError
        If fewer than two cells or a degenerate direction is supplied.

    Notes
    -----
    Design ref: task spec 0b1 T2.2. Directions are estimated only after projection into
    the plane of the three centroids.
    """
    matrix = _matrix(cells, "cells")
    origin_array = _vector(origin, "origin")
    plane = np.asarray(Q, dtype=np.float64)
    if plane.ndim != 2:
        raise ValueError(f"Q has shape {plane.shape}, expected a 2-D array")
    if matrix.shape[1] != origin_array.shape[0] or plane.shape != (matrix.shape[1], 2):
        raise ValueError(
            f"cells shape {matrix.shape}, origin shape {origin_array.shape}, "
            f"and Q shape {plane.shape} do not match"
        )
    if not np.all(np.isfinite(plane)):
        raise ValueError(f"Q has non-finite values: shape {plane.shape}")
    if matrix.shape[0] < 2:
        raise EstimationError("too_few_cells", f"cluster has {matrix.shape[0]} cells, need >= 2")
    projected = (matrix - origin_array) @ plane
    centered = projected - projected.mean(axis=0)
    _, singular_values, vh = np.linalg.svd(centered, full_matrices=False)
    if singular_values[0] <= 1e-12 * max(1.0, float(np.max(np.abs(projected)))):
        raise EstimationError(
            "degenerate_direction", f"cluster direction is degenerate: cells shape {matrix.shape}"
        )
    direction = vh[0]
    largest = int(np.argmax(np.abs(direction)))
    if direction[largest] < 0:
        direction = -direction
    return direction


def intersect_lines_2d(points: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """Find the least-squares intersection of two or more two-dimensional lines.

    Parameters
    ----------
    points : numpy.ndarray
        One point per line, shape ``(k, 2)``.
    dirs : numpy.ndarray
        One nonzero direction per line, shape ``(k, 2)``.

    Returns
    -------
    numpy.ndarray
        The least-squares intersection point in two dimensions.

    Raises
    ------
    ValueError
        If dimensions or values are invalid, or fewer than two lines are supplied.
    EstimationError
        If a direction is degenerate or the lines are effectively parallel.

    Notes
    -----
    Design ref: task spec 0b1 T2.2. Each direction is normalized inside the function.
    """
    line_points = _matrix(points, "points")
    directions = _matrix(dirs, "dirs")
    if line_points.shape != directions.shape or line_points.shape[1] != 2:
        raise ValueError(
            f"points shape {line_points.shape} and dirs shape {directions.shape} do not match"
        )
    if line_points.shape[0] < 2:
        raise ValueError(f"points shape {line_points.shape} needs at least 2 lines")
    norms = np.linalg.norm(directions, axis=1)
    if np.any(norms == 0):
        raise EstimationError("degenerate_direction", f"dirs has zero norm: {directions}")
    unit_dirs = directions / norms[:, None]
    identity = np.eye(2)
    A = np.zeros((2, 2), dtype=np.float64)
    r = np.zeros(2, dtype=np.float64)
    for point, direction in zip(line_points, unit_dirs, strict=True):
        projector = identity - np.outer(direction, direction)
        A += projector
        r += projector @ point
    eigenvalues = np.linalg.eigvalsh(A)
    if eigenvalues[0] <= 1e-9 * eigenvalues[-1]:
        raise EstimationError("parallel_lines", f"parallel lines have eigenvalues {eigenvalues}")
    return np.linalg.solve(A, r)


def estimate_junction(
    mother: Cluster,
    d1: Cluster,
    d2: Cluster,
    *,
    variant: Literal["within", "next_generation"],
    grandchildren: tuple[tuple[Cluster, Cluster], tuple[Cluster, Cluster]] | None = None,
) -> Junction:
    """Estimate a virtual junction from a mother and two daughter clusters.

    Parameters
    ----------
    mother, d1, d2 : Cluster
        Whitened mother and daughter clusters.
    variant : {"within", "next_generation"}
        Whether daughter directions come from within-cluster spread or grandchildren.
    grandchildren : tuple, optional
        Child pairs for d1 and d2 under the ``"next_generation"`` variant.

    Returns
    -------
    Junction
        The least-squares intersection and its projection onto the centroid line.

    Raises
    ------
    ValueError
        If the variant or its required arguments are invalid, or cluster dimensions differ.
    EstimationError
        If the data do not define a junction.

    Notes
    -----
    Design ref: v0.5 §3A.3 and task spec 0b1 T2.2. The mother direction remains
    within-cluster for both variants; G2 changes only daughter directions.
    """
    if variant not in {"within", "next_generation"}:
        raise ValueError(f"unknown variant: {variant!r}")
    if variant == "next_generation" and grandchildren is None:
        raise ValueError("grandchildren are required for next_generation")
    if variant == "within" and grandchildren is not None:
        raise ValueError("grandchildren are forbidden for within")
    cluster_list: list[tuple[str, Cluster]] = [("mother", mother), ("d1", d1), ("d2", d2)]
    if grandchildren is not None:
        cluster_list.extend(
            [
                ("g1a", grandchildren[0][0]),
                ("g1b", grandchildren[0][1]),
                ("g2a", grandchildren[1][0]),
                ("g2b", grandchildren[1][1]),
            ]
        )
    _validate_cluster_dimensions(cluster_list)
    cm = _cluster_centroid(mother, "mother")
    c1 = _cluster_centroid(d1, "d1")
    c2 = _cluster_centroid(d2, "d2")
    origin, Q = division_plane(cm, c1, c2)
    points = np.vstack([(centroid - origin) @ Q for centroid in (cm, c1, c2)])
    mother_direction = cluster_direction(mother.cells, origin, Q)
    if variant == "within":
        daughter_directions = [
            cluster_direction(d1.cells, origin, Q),
            cluster_direction(d2.cells, origin, Q),
        ]
    else:
        daughter_directions = []
        assert grandchildren is not None
        for centroid, pair in zip((c1, c2), grandchildren, strict=True):
            child0 = _cluster_centroid(pair[0], "grandchild")
            child1 = _cluster_centroid(pair[1], "grandchild")
            height = (child0 + child1) / 2 - centroid
            in_plane = height @ Q
            if np.linalg.norm(in_plane) <= 1e-12 * max(1.0, np.linalg.norm(height)):
                raise EstimationError(
                    "degenerate_direction", f"grandchild direction is degenerate: {height}"
                )
            daughter_directions.append(in_plane / np.linalg.norm(in_plane))
    intersection = intersect_lines_2d(
        points, np.vstack([mother_direction, daughter_directions[0], daughter_directions[1]])
    )
    point = origin + Q @ intersection
    midpoint = (c1 + c2) / 2
    direction = midpoint - cm
    denominator = float(direction @ direction)
    if denominator == 0:
        raise EstimationError(
            "degenerate_direction", f"centroid line is degenerate: {cm}, {midpoint}"
        )
    tau = float((point - cm) @ direction / denominator)
    on_line = cm + tau * direction
    return Junction(tau, point, on_line, cm, midpoint, variant)


def resample_units(
    unit_arrays: Sequence[np.ndarray],
    *,
    rng: np.random.Generator,
    strata: Mapping[str, str] | None = None,
) -> list[np.ndarray]:
    """Jointly resample units and return cell-index arrays for each cluster.

    Parameters
    ----------
    unit_arrays : sequence[numpy.ndarray]
        One-dimensional unit labels for each cluster.
    rng : numpy.random.Generator
        Generator used for the joint unit draw (one draw per stratum when `strata` is given).
    strata : mapping, optional
        Mapping from unit label to stratum label. When supplied, units are resampled
        independently within each stratum.

    Returns
    -------
    list[numpy.ndarray]
        Int64 cell indices, one array per input cluster.

    Raises
    ------
    ValueError
        If no arrays are supplied or an array is not one-dimensional.

    Notes
    -----
    Design ref: task spec 0b1 T2.3. One embryo or batch draw applies to every input
    cluster, preserving dependence across clusters.
    """
    arrays = [np.asarray(units) for units in unit_arrays]
    if not arrays:
        raise ValueError("unit_arrays must contain at least one array")
    if any(array.ndim != 1 for array in arrays):
        raise ValueError(
            f"unit arrays must be one-dimensional: {[array.shape for array in arrays]}"
        )
    units = np.unique(np.concatenate(arrays))
    if strata is None:
        draws = rng.choice(len(units), size=len(units), replace=True)
    else:
        unit_strata: list[str] = []
        for unit in units:
            key = str(unit)
            if key not in strata:
                raise ValueError(f"strata is missing unit {key!r}")
            stratum = strata[key]
            if not isinstance(stratum, str):
                raise ValueError(f"stratum for unit {key!r} must be a string")
            unit_strata.append(stratum)
        draws_parts = []
        for stratum in sorted(set(unit_strata)):
            members = np.flatnonzero(np.asarray(unit_strata) == stratum)
            picks = rng.choice(members.size, size=members.size, replace=True)
            draws_parts.append(members[picks])
        draws = (
            np.concatenate(draws_parts).astype(np.int64, copy=False)
            if draws_parts
            else np.empty(0, dtype=np.int64)
        )
    result: list[np.ndarray] = []
    for array in arrays:
        if len(draws) == 0:
            result.append(np.empty(0, dtype=np.int64))
            continue
        result.append(
            np.concatenate([np.flatnonzero(array == units[draw]) for draw in draws]).astype(
                np.int64, copy=False
            )
        )
    return result


def bootstrap_junction(
    mother: Cluster,
    d1: Cluster,
    d2: Cluster,
    *,
    variant: Literal["within", "next_generation"],
    grandchildren: tuple[tuple[Cluster, Cluster], tuple[Cluster, Cluster]] | None = None,
    n_boot: int,
    rng: np.random.Generator,
    strata: Mapping[str, str] | None = None,
) -> BootstrapResult:
    """Bootstrap a virtual junction by jointly resampling its units.

    Parameters
    ----------
    mother, d1, d2 : Cluster
        Whitened clusters defining the junction.
    variant : {"within", "next_generation"}
        Junction direction variant.
    grandchildren : tuple, optional
        Grandchildren required by the next-generation variant.
    n_boot : int
        Number of bootstrap replicates.
    rng : numpy.random.Generator
        Generator used for all unit draws.
    strata : mapping, optional
        Mapping forwarded to joint unit resampling.

    Returns
    -------
    BootstrapResult
        Successful taus in replicate order and failure counts by reason.

    Raises
    ------
    ValueError
        If ``n_boot`` is less than one or junction arguments are invalid.
    EstimationError
        Only individual replicate estimation errors are counted in the result.

    Notes
    -----
    Design ref: task spec 0b1 T2.3. The already-whitened clusters are not re-estimated
    inside the bootstrap.
    """
    boot_count = _count(n_boot, "n_boot")
    if variant not in {"within", "next_generation"}:
        raise ValueError(f"unknown variant: {variant!r}")
    clusters = [mother, d1, d2]
    if variant == "next_generation":
        if grandchildren is None:
            raise ValueError("grandchildren are required for next_generation")
        clusters.extend(
            [grandchildren[0][0], grandchildren[0][1], grandchildren[1][0], grandchildren[1][1]]
        )
    elif variant == "within" and grandchildren is not None:
        raise ValueError("grandchildren are forbidden for within")
    taus: list[float] = []
    failures: dict[str, int] = {}
    for _ in range(boot_count):
        indices = resample_units([cluster.units for cluster in clusters], rng=rng, strata=strata)
        resampled = [
            Cluster(cluster.cells[index], cluster.units[index])
            for cluster, index in zip(clusters, indices, strict=True)
        ]
        try:
            if variant == "next_generation":
                result = estimate_junction(
                    resampled[0],
                    resampled[1],
                    resampled[2],
                    variant=variant,
                    grandchildren=((resampled[3], resampled[4]), (resampled[5], resampled[6])),
                )
            else:
                result = estimate_junction(
                    resampled[0], resampled[1], resampled[2], variant=variant
                )
        except EstimationError as error:
            failures[error.reason] = failures.get(error.reason, 0) + 1
        else:
            taus.append(result.tau)
    return BootstrapResult(
        np.asarray(taus, dtype=np.float64), int(boot_count - len(taus)), failures
    )


def segment_s(query_mean: np.ndarray, start: Junction, end: Junction) -> float:
    """Project a query mean onto the centroid-line segment between two junctions.

    Parameters
    ----------
    query_mean : numpy.ndarray
        Whitened query mean.
    start, end : Junction
        Segment endpoint junctions.

    Returns
    -------
    float
        Geometry-only progress ``ŝ_geo``.

    Raises
    ------
    ValueError
        If the point and endpoint shapes are invalid.
    EstimationError
        If the endpoint line is degenerate.

    Notes
    -----
    Design ref: v0.5 §3A.3 and task spec 0b1 T2.3. This is the value used by the V gates.
    """
    query = _vector(query_mean, "query_mean")
    return float(project_s(query, start.on_line, end.on_line))


def bootstrap_segment_s(
    mother: Cluster,
    query: Cluster,
    sister: Cluster,
    child0: Cluster,
    child1: Cluster,
    *,
    variant: Literal["within", "next_generation"],
    grandchildren_start: tuple[tuple[Cluster, Cluster], tuple[Cluster, Cluster]] | None = None,
    grandchildren_end: tuple[tuple[Cluster, Cluster], tuple[Cluster, Cluster]] | None = None,
    n_boot: int,
    rng: np.random.Generator,
    strata: Mapping[str, str] | None = None,
) -> SegmentBootstrap:
    """Jointly bootstrap endpoint junctions and the query progress value.

    Parameters
    ----------
    mother, query, sister, child0, child1 : Cluster
        Whitened clusters for the start and end junctions.
    variant : {"within", "next_generation"}
        Junction direction variant used at both endpoints.
    grandchildren_start, grandchildren_end : tuple, optional
        Grandchildren for the start and end junctions under G2.
    n_boot : int
        Number of bootstrap replicates.
    rng : numpy.random.Generator
        Generator used for joint unit draws.
    strata : mapping, optional
        Mapping forwarded to joint unit resampling.

    Returns
    -------
    SegmentBootstrap
        Successful s values and endpoint taus in replicate order, plus failures by reason.

    Raises
    ------
    ValueError
        If ``n_boot`` or the variant-specific arguments are invalid.

    Notes
    -----
    Design ref: task spec 0b1 T2.3. Distinct input objects are resampled once per
    replicate. The endpoint posteriors are treated as shared through the query object.
    """
    boot_count = _count(n_boot, "n_boot")
    if variant == "within":
        if grandchildren_start is not None or grandchildren_end is not None:
            raise ValueError("grandchildren are forbidden for within")
    elif variant == "next_generation":
        if grandchildren_start is None or grandchildren_end is None:
            raise ValueError("both grandchild tuples are required for next_generation")
    else:
        raise ValueError(f"unknown variant: {variant!r}")
    originals = [mother, query, sister, child0, child1]
    if variant == "next_generation":
        assert grandchildren_start is not None and grandchildren_end is not None
        originals.extend(
            [
                grandchildren_start[0][0],
                grandchildren_start[0][1],
                grandchildren_start[1][0],
                grandchildren_start[1][1],
                grandchildren_end[0][0],
                grandchildren_end[0][1],
                grandchildren_end[1][0],
                grandchildren_end[1][1],
            ]
        )
    distinct: list[Cluster] = []
    positions: dict[int, Cluster] = {}
    for cluster in originals:
        if id(cluster) not in positions:
            positions[id(cluster)] = cluster
            distinct.append(cluster)
    successful_s: list[float] = []
    successful_start: list[float] = []
    successful_end: list[float] = []
    successful_geometry: list[SegmentGeometry] = []
    failures: dict[str, int] = {}
    for _ in range(boot_count):
        indices = resample_units([cluster.units for cluster in distinct], rng=rng, strata=strata)
        resampled_by_id = {
            id(cluster): Cluster(cluster.cells[index], cluster.units[index])
            for cluster, index in zip(distinct, indices, strict=True)
        }
        try:
            mother_r = resampled_by_id[id(mother)]
            query_r = resampled_by_id[id(query)]
            sister_r = resampled_by_id[id(sister)]
            child0_r = resampled_by_id[id(child0)]
            child1_r = resampled_by_id[id(child1)]
            if variant == "next_generation":
                assert grandchildren_start is not None and grandchildren_end is not None
                start_grandchildren = tuple(
                    tuple(resampled_by_id[id(cluster)] for cluster in pair)
                    for pair in grandchildren_start
                )
                end_grandchildren = tuple(
                    tuple(resampled_by_id[id(cluster)] for cluster in pair)
                    for pair in grandchildren_end
                )
                start = estimate_junction(
                    mother_r,
                    query_r,
                    sister_r,
                    variant=variant,
                    grandchildren=start_grandchildren,  # type: ignore[arg-type]
                )
                end = estimate_junction(
                    query_r,
                    child0_r,
                    child1_r,
                    variant=variant,
                    grandchildren=end_grandchildren,  # type: ignore[arg-type]
                )
            else:
                start = estimate_junction(mother_r, query_r, sister_r, variant=variant)
                end = estimate_junction(query_r, child0_r, child1_r, variant=variant)
            value = segment_s(query_r.cells.mean(axis=0), start, end)
        except EstimationError as error:
            failures[error.reason] = failures.get(error.reason, 0) + 1
        else:
            successful_s.append(value)
            successful_start.append(start.tau)
            successful_end.append(end.tau)
            successful_geometry.append(SegmentGeometry(query_r.cells.mean(axis=0), start, end))
    return SegmentBootstrap(
        np.asarray(successful_s, dtype=np.float64),
        np.asarray(successful_start, dtype=np.float64),
        np.asarray(successful_end, dtype=np.float64),
        int(boot_count - len(successful_s)),
        failures,
        tuple(successful_geometry),
    )


@dataclass(frozen=True)
class Posterior:
    """Summarize a density on the fixed tau grid."""

    pdf: np.ndarray
    mean: float
    q025: float
    q975: float
    info_gain: float
    shift: float


def _density(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != TAU_CENTERS.shape:
        raise ValueError(f"{name} has shape {array.shape}, expected {TAU_CENTERS.shape}")
    if not np.all(np.isfinite(array)) or np.any(array < 0):
        raise ValueError(f"{name} must be finite and non-negative")
    integral = float(np.sum(array) * TAU_WIDTH)
    if abs(integral - 1) > 1e-9:
        raise ValueError(f"{name} integrates to {integral}, expected 1")
    return array


def _density_quantile(pdf: np.ndarray, probability: float) -> float:
    cdf = np.cumsum(pdf * TAU_WIDTH)
    index = int(np.searchsorted(cdf, probability, side="left"))
    if index >= len(TAU_CENTERS):
        positive = np.flatnonzero(pdf > 0)
        if len(positive) == 0:
            raise ValueError("density has no positive mass")
        index = int(positive[-1])
    return float(TAU_CENTERS[index])


def tau_prior(
    phi: tuple[float, float],
    psi: tuple[float, float],
    *,
    speed_ratio: float = 1.0,
    n_grid: int = 401,
) -> np.ndarray:
    """Discretize the clock-induced prior on tau.

    Parameters
    ----------
    phi, psi : tuple[float, float]
        Closed phase intervals for the mother and daughters.
    speed_ratio : float, default=1.0
        Ratio ``L_m / (L_d cos(theta))``.
    n_grid : int, default=401
        Midpoint grid size per phase interval.

    Returns
    -------
    numpy.ndarray
        Density on ``TAU_CENTERS``.

    Raises
    ------
    ValueError
        If an interval, speed ratio, grid size, or denominator is invalid.

    Notes
    -----
    Design ref: v0.5 §3A.3 and task spec 0b1 T2.4. The default speed ratio is one and
    the sisters' phase difference is ignored as specified.
    """

    def interval(value: tuple[float, float], name: str) -> tuple[float, float]:
        array = np.asarray(value, dtype=np.float64)
        if array.shape != (2,) or not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must contain two finite bounds: {value}")
        lo, hi = (float(item) for item in array)
        if lo < 0 or hi > 1 or lo > hi:
            raise ValueError(f"{name} must satisfy 0 <= lo <= hi <= 1: {value}")
        return lo, hi

    phi_lo, phi_hi = interval(phi, "phi")
    psi_lo, psi_hi = interval(psi, "psi")
    ratio = float(np.asarray(speed_ratio, dtype=np.float64))
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError(f"speed_ratio must be finite and > 0: {speed_ratio}")
    grid_size = _count(n_grid, "n_grid")
    phi_grid = phi_lo + (np.arange(grid_size) + 0.5) / grid_size * (phi_hi - phi_lo)
    psi_grid = psi_lo + (np.arange(grid_size) + 0.5) / grid_size * (psi_hi - psi_lo)
    denominator = ratio * (1 - phi_grid[:, None]) + psi_grid[None, :]
    if np.any(denominator <= 0):
        raise ValueError(f"tau prior has a nonpositive denominator: min={denominator.min()}")
    tau = ratio * (1 - phi_grid[:, None]) / denominator
    counts, _ = np.histogram(tau.ravel(), bins=TAU_EDGES)
    return counts / (counts.sum() * TAU_WIDTH)


def posterior_summary(pdf: np.ndarray, prior_pdf: np.ndarray) -> Posterior:
    """Summarize a posterior density and its prior on the fixed tau grid.

    Parameters
    ----------
    pdf : numpy.ndarray
        Posterior density on ``TAU_CENTERS``.
    prior_pdf : numpy.ndarray
        Prior density on ``TAU_CENTERS``.

    Returns
    -------
    Posterior
        Mean, centre-based quantiles, KL information gain, and mean shift.

    Raises
    ------
    ValueError
        If either density is invalid or positive posterior mass has zero prior mass.

    Notes
    -----
    Design ref: task spec 0b1 T2.4. Quantiles use the first bin centre whose cumulative
    mass reaches the requested probability.
    """
    posterior = _density(pdf, "pdf")
    prior = _density(prior_pdf, "prior_pdf")
    mean = float(np.sum(TAU_CENTERS * posterior * TAU_WIDTH))
    prior_mean = float(np.sum(TAU_CENTERS * prior * TAU_WIDTH))
    positive = posterior > 0
    if np.any(prior[positive] == 0):
        raise ValueError("prior_pdf is zero where pdf has positive mass")
    info_gain = float(
        np.sum(posterior[positive] * np.log(posterior[positive] / prior[positive]) * TAU_WIDTH)
    )
    return Posterior(
        posterior,
        mean,
        _density_quantile(posterior, 0.025),
        _density_quantile(posterior, 0.975),
        info_gain,
        mean - prior_mean,
    )


def tau_posterior(prior_pdf: np.ndarray, tau_hat: float, sd: float) -> Posterior:
    """Combine a tau prior with a Gaussian geometry likelihood.

    Parameters
    ----------
    prior_pdf : numpy.ndarray
        Prior density on ``TAU_CENTERS``.
    tau_hat : float
        Geometry estimate of tau.
    sd : float
        Positive standard deviation of the geometry estimate.

    Returns
    -------
    Posterior
        Normalized posterior summary.

    Raises
    ------
    ValueError
        If the estimate, standard deviation, or prior is invalid.
    EstimationError
        If the likelihood and prior have no numerical overlap.

    Notes
    -----
    Design ref: v0.5 §3A.3 and task spec 0b1 T2.4. Computation is performed in log space.
    """
    estimate = float(np.asarray(tau_hat, dtype=np.float64))
    standard_deviation = float(np.asarray(sd, dtype=np.float64))
    if not np.isfinite(estimate):
        raise ValueError(f"tau_hat must be finite: {tau_hat}")
    if not np.isfinite(standard_deviation) or standard_deviation <= 0:
        raise ValueError(f"sd must be finite and > 0: {sd}")
    prior_array = np.asarray(prior_pdf, dtype=np.float64)
    if (
        prior_array.shape != TAU_CENTERS.shape
        or not np.all(np.isfinite(prior_array))
        or np.any(prior_array < 0)
    ):
        raise ValueError(
            f"prior_pdf must be finite, non-negative, and have shape {TAU_CENTERS.shape}"
        )
    if np.sum(prior_array) == 0:
        raise EstimationError("no_overlap", f"prior has no overlap with tau_hat={tau_hat}, sd={sd}")
    prior = _density(prior_array, "prior_pdf")
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        log_posterior = np.log(prior) - 0.5 * ((TAU_CENTERS - estimate) / standard_deviation) ** 2
    if np.all(np.isneginf(log_posterior)):
        raise EstimationError("no_overlap", f"prior has no overlap with tau_hat={tau_hat}, sd={sd}")
    maximum = np.max(log_posterior)
    unnormalized = np.exp(log_posterior - maximum)
    posterior = unnormalized / (np.sum(unnormalized) * TAU_WIDTH)
    return posterior_summary(posterior, prior)


def posterior_quantiles(post: Posterior, probs: np.ndarray) -> np.ndarray:
    """Return centre-based quantiles for an existing posterior summary.

    Parameters
    ----------
    post : Posterior
        Posterior density summary.
    probs : numpy.ndarray
        Probabilities in the closed interval [0, 1].

    Returns
    -------
    numpy.ndarray
        One tau centre per requested probability.

    Raises
    ------
    ValueError
        If probabilities are non-finite or outside [0, 1].

    Notes
    -----
    Design ref: task spec 0b1 T2.4. The final positive-mass centre is used if floating
    point rounding leaves the final cumulative mass just below one.
    """
    probabilities = np.asarray(probs, dtype=np.float64)
    if not np.all(np.isfinite(probabilities)) or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError(f"probs must lie in [0, 1]: {probs}")
    posterior = _density(post.pdf, "post.pdf")
    result = np.array(
        [_density_quantile(posterior, float(probability)) for probability in probabilities.flat]
    )
    return result.reshape(probabilities.shape)


def s_interval(
    query_mean: np.ndarray,
    start: Junction,
    start_post: Posterior,
    end: Junction,
    end_post: Posterior,
) -> tuple[float, float]:
    """Propagate independent endpoint tau posteriors to an s interval.

    Parameters
    ----------
    query_mean : numpy.ndarray
        Whitened query mean.
    start, end : Junction
        Endpoint junction geometry.
    start_post, end_post : Posterior
        Endpoint tau posterior summaries.

    Returns
    -------
    tuple[float, float]
        The 2.5% and 97.5% quantiles of the 99-by-99 s grid.

    Raises
    ------
    ValueError
        If posterior densities or query geometry are invalid.
    EstimationError
        If any endpoint pair defines a degenerate segment.

    Notes
    -----
    Design ref: v0.5 §3A.3 and task spec 0b1 T2.4. The two endpoint posteriors are treated
    as independent even though they share the query cluster; the joint version is
    ``bootstrap_segment_s``.
    """
    query = _vector(query_mean, "query_mean")
    probabilities = (np.arange(99, dtype=np.float64) + 0.5) / 99
    start_tau = posterior_quantiles(start_post, probabilities)
    end_tau = posterior_quantiles(end_post, probabilities)
    start_direction = start.daughter_midpoint - start.mother_centroid
    end_direction = end.daughter_midpoint - end.mother_centroid
    start_points = start.mother_centroid + start_tau[:, None] * start_direction
    end_points = end.mother_centroid + end_tau[:, None] * end_direction
    values = np.array(
        [
            project_s(query, start_point, end_point)
            for start_point in start_points
            for end_point in end_points
        ]
    )
    quantiles = np.quantile(values, [0.025, 0.975])
    return float(quantiles[0]), float(quantiles[1])


def s_interval_resampled(
    geometries: Sequence[SegmentGeometry], start_post: Posterior, end_post: Posterior
) -> tuple[float, float, int]:
    """Pool tau-quantile s grids over successful bootstrap geometries.

    Dimensions through four use the current input-space grid arithmetic exactly. Higher
    dimensions use an orthonormal four-dimensional projection, after checking exact
    endpoint degeneracy in the input space; a projected zero denominator is the
    underflow exception to that input-space check and skips the geometry.
    """
    if not geometries:
        raise ValueError("geometries must be non-empty")

    validated: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for geometry in geometries:
        vectors = (
            _vector(geometry.query, "geometry.query"),
            _vector(geometry.start.mother_centroid, "geometry.start.mother_centroid"),
            _vector(geometry.start.daughter_midpoint, "geometry.start.daughter_midpoint"),
            _vector(geometry.end.mother_centroid, "geometry.end.mother_centroid"),
            _vector(geometry.end.daughter_midpoint, "geometry.end.daughter_midpoint"),
        )
        lengths = {vector.size for vector in vectors}
        if len(lengths) != 1 or next(iter(lengths)) == 0:
            raise ValueError("geometry vectors must have one common positive length")
        validated.append(vectors)

    probabilities = (np.arange(99, dtype=np.float64) + 0.5) / 99
    start_tau = posterior_quantiles(start_post, probabilities)
    end_tau = posterior_quantiles(end_post, probabilities)
    pooled: list[np.ndarray] = []
    n_used = 0
    for query, start_mother, start_daughter, end_mother, end_daughter in validated:
        start_points = start_mother + start_tau[:, None] * (start_daughter - start_mother)
        end_points = end_mother + end_tau[:, None] * (end_daughter - end_mother)
        if query.size <= 4:
            directions = end_points[None, :, :] - start_points[:, None, :]
            denominators = np.sum(directions * directions, axis=2)
            if np.any(denominators == 0):
                continue
            points = query[None, None, :] - start_points[:, None, :]
            values = np.sum(points * directions, axis=2) / denominators
        else:
            candidates = np.argwhere(start_points[:, 0][:, None] == end_points[:, 0][None, :])
            if any(np.array_equal(start_points[i], end_points[j]) for i, j in candidates):
                continue
            basis = np.column_stack(
                [
                    query - start_mother,
                    start_daughter - start_mother,
                    end_mother - start_mother,
                    end_daughter - start_mother,
                ]
            )
            r = np.linalg.qr(basis, mode="r")
            query_coordinates, start_daughter_coordinates = r[:, 0], r[:, 1]
            end_mother_coordinates, end_daughter_coordinates = r[:, 2], r[:, 3]
            start_coordinates = start_tau[:, None] * start_daughter_coordinates
            end_coordinates = end_mother_coordinates + end_tau[:, None] * (
                end_daughter_coordinates - end_mother_coordinates
            )
            directions = end_coordinates[None, :, :] - start_coordinates[:, None, :]
            denominators = np.sum(directions * directions, axis=2)
            if np.any(denominators == 0):
                continue
            points = query_coordinates[None, None, :] - start_coordinates[:, None, :]
            values = np.sum(points * directions, axis=2) / denominators
        pooled.append(values.ravel())
        n_used += 1
    if not pooled:
        raise EstimationError(
            "degenerate_direction", "every geometry has a degenerate endpoint direction"
        )
    quantiles = np.quantile(np.concatenate(pooled), [0.025, 0.975])
    return float(quantiles[0]), float(quantiles[1]), n_used
