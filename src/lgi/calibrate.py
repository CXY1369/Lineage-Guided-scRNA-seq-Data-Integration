"""Compute calibration statistics from the phase 0a single-cell data.

Inputs
------
The phase 0a ``.h5ad`` files and a Sulston parent function.

Outputs
-------
Calibration summaries, lineage-pair distances, gene filters, excluded-cell tables, and
the Cole counts simulation base.

Design references
-----------------
v0.5 §3A.6 and task spec 0b2a T1.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import anndata
import numpy as np
import pandas as pd

from lgi import progress, simulate
from lgi.anchors import stage_sort_key
from lgi.errors import DataContractError
from lgi.labels import parse_label_set

SNAPSHOT_DATASETS = ("tintori", "cole")
MIN_CLUSTER_CELLS = 3
MIN_MEAN_LOG = 0.5


@dataclass(frozen=True)
class Snapshot:
    """Store qc-passing counts, metadata, and genes for one phase 0a snapshot."""

    dataset: str
    counts: np.ndarray
    obs: pd.DataFrame
    genes: np.ndarray


def load_snapshot(dataset: str, path: Path) -> Snapshot:
    """Load qc-passing counts and metadata from one phase 0a AnnData file.

    Parameters
    ----------
    dataset : str
        Snapshot name, one of ``"tintori"`` or ``"cole"``.
    path : pathlib.Path
        AnnData file to read.

    Returns
    -------
    Snapshot
        Dense float64 counts in h5ad row order and matching metadata.

    Raises
    ------
    ValueError
        If ``dataset`` is not a supported snapshot name.
    OSError
        If the AnnData file cannot be read.

    Notes
    -----
    Design ref: task spec 0b2a T1.1. QC selection is based on ``obs.qc_pass`` and
    counts are the mapped h5ad matrix, not ``obs.n_counts``.
    """
    if dataset not in SNAPSHOT_DATASETS:
        raise ValueError(f"unknown snapshot dataset: {dataset!r}")
    adata = anndata.read_h5ad(path)
    qc_pass = np.asarray(adata.obs["qc_pass"], dtype=bool)
    matrix = adata.X[qc_pass].toarray().astype(np.float64)
    obs = adata.obs.loc[qc_pass].copy()
    genes = adata.var.index.astype(str).to_numpy()
    return Snapshot(dataset, matrix, obs, genes)


def load_depth(path: Path) -> np.ndarray:
    """Load qc-passing row-sum depths without densifying the AnnData matrix.

    Parameters
    ----------
    path : pathlib.Path
        AnnData file to read.

    Returns
    -------
    numpy.ndarray
        Float64 row sums for qc-passing cells in h5ad row order.

    Raises
    ------
    OSError
        If the AnnData file cannot be read.

    Notes
    -----
    Design ref: task spec 0b2a T1.1 and §0.1. Depth is the h5ad row sum, which keeps
    the Large calculation sparse and avoids the pre-mapping ``n_counts`` field.
    """
    adata = anndata.read_h5ad(path)
    qc_pass = np.asarray(adata.obs["qc_pass"], dtype=bool)
    return np.asarray(adata.X[qc_pass].sum(axis=1)).ravel().astype(np.float64)


def snapshot_clusters(
    obs: pd.DataFrame, *, min_cells: int = MIN_CLUSTER_CELLS
) -> tuple[dict[tuple[str, str], np.ndarray], np.ndarray]:
    """Group snapshot rows by stage and raw label, retaining sufficiently large groups.

    Parameters
    ----------
    obs : pandas.DataFrame
        Snapshot metadata with ``stage_nominal`` and ``label_raw`` columns.
    min_cells : int, default=3
        Minimum number of rows required to retain a cluster.

    Returns
    -------
    tuple[dict[tuple[str, str], numpy.ndarray], numpy.ndarray]
        Ordered retained clusters and ascending excluded row positions.

    Raises
    ------
    ValueError
        If ``min_cells`` is not a positive integer or required columns are absent.

    Notes
    -----
    Design ref: task spec 0b2a T1.2. Ordering uses ``anchors.stage_sort_key`` followed
    by the raw label, while row positions remain h5ad order.
    """
    if isinstance(min_cells, bool) or not isinstance(min_cells, (int, np.integer)):
        raise ValueError(f"min_cells must be an integer, got {min_cells!r}")
    if min_cells < 1:
        raise ValueError(f"min_cells must be >= 1, got {min_cells!r}")
    required = {"stage_nominal", "label_raw"}
    missing = sorted(required - set(obs.columns))
    if missing:
        raise ValueError(f"obs is missing columns: {missing}")
    stages = obs["stage_nominal"].astype(str).to_numpy()
    labels = obs["label_raw"].astype(str).to_numpy()
    grouped: dict[tuple[str, str], list[int]] = {}
    for position, key in enumerate(zip(stages, labels, strict=True)):
        grouped.setdefault(key, []).append(position)
    ordered_keys = sorted(grouped, key=lambda key: (stage_sort_key(key[0]), key[1]))
    clusters: dict[tuple[str, str], np.ndarray] = {}
    excluded: list[int] = []
    for key in ordered_keys:
        positions = np.asarray(grouped[key], dtype=np.int64)
        if positions.size >= min_cells:
            clusters[key] = positions
        else:
            excluded.extend(positions.tolist())
    return clusters, np.asarray(sorted(excluded), dtype=np.int64)


@dataclass(frozen=True)
class GeneSelection:
    """Store mean expression, pooled variance, residual df, and the gene filter."""

    mean: np.ndarray
    pooled: np.ndarray
    df: float
    keep: np.ndarray


@dataclass(frozen=True)
class CountsBase:
    """Store the kept-gene profile used by the Cole counts simulator."""

    genes: np.ndarray
    total: np.ndarray
    base_log_expr: np.ndarray
    kept_fraction: np.ndarray


def counts_base(snapshot: Snapshot, keep: np.ndarray) -> CountsBase:
    """Compute a kept-gene expression profile and per-cell kept-count fractions.

    Parameters
    ----------
    snapshot : Snapshot
        QC-passing snapshot counts and genes in h5ad order.
    keep : numpy.ndarray
        One-dimensional Boolean gene mask with one entry per snapshot gene.

    Returns
    -------
    CountsBase
        Kept genes, integer gene totals, normalized gene log-expression, and per-cell
        fractions of counts in kept genes.

    Raises
    ------
    ValueError
        If the mask or snapshot shapes are invalid, counts are not finite nonnegative
        integers, a row has zero total counts, or a kept gene has zero total counts.

    Notes
    -----
    Design ref: task spec 0b2a2 T1. The profile uses the h5ad row-sum depth and the
    kept genes from the existing Cole calibration filter.
    """
    counts = np.asarray(snapshot.counts, dtype=np.float64)
    mask = np.asarray(keep)
    if (
        counts.ndim != 2
        or counts.shape[0] != len(snapshot.obs)
        or counts.shape[1] != len(snapshot.genes)
    ):
        raise ValueError(
            f"counts shape {counts.shape}, obs rows {len(snapshot.obs)}, "
            f"genes {len(snapshot.genes)}"
        )
    if mask.ndim != 1 or mask.dtype != np.bool_ or mask.size != counts.shape[1]:
        raise ValueError(
            f"keep must be a one-dimensional Boolean array of length {counts.shape[1]}: "
            f"shape {mask.shape}, dtype {mask.dtype}"
        )
    if not np.all(np.isfinite(counts)) or np.any(counts < 0) or np.any(counts != np.floor(counts)):
        raise ValueError("snapshot counts must be finite, nonnegative, and integer-valued")
    row_total = counts.sum(axis=1)
    if np.any(row_total == 0):
        raise ValueError(f"snapshot has a zero row total: {row_total}")
    total = counts[:, mask].sum(axis=0).astype(np.int64)
    if np.any(total == 0):
        raise ValueError(f"a kept gene has zero total counts: {total}")
    total_sum = int(total.sum())
    return CountsBase(
        genes=np.asarray(snapshot.genes[mask], dtype=str),
        total=total,
        base_log_expr=np.log(total / total_sum),
        kept_fraction=counts[:, mask].sum(axis=1) / row_total,
    )


def select_genes(
    X: np.ndarray,
    clusters: Mapping[tuple[str, str], np.ndarray],
    *,
    min_mean: float = MIN_MEAN_LOG,
) -> GeneSelection:
    """Compute the clustered pooled-variance gene filter.

    Parameters
    ----------
    X : numpy.ndarray
        Log-normalized all-gene matrix with cells in rows.
    clusters : mapping[tuple[str, str], numpy.ndarray]
        Ordered cluster row positions.
    min_mean : float, default=0.5
        Inclusive minimum clustered mean expression.

    Returns
    -------
    GeneSelection
        Gene means, pooled variances, residual degrees of freedom, and keep mask.

    Raises
    ------
    ValueError
        If ``X`` or the cluster positions are invalid.
    EstimationError
        If the clustered data have insufficient residual degrees of freedom.

    Notes
    -----
    Design ref: task spec 0b2a T1.3. The groups argument is a one-dimensional integer
    cluster index array; the tuple keys are never passed to ``pooled_variance``.
    """
    matrix = np.asarray(X, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"X has shape {matrix.shape}, expected a 2-D array")
    threshold = float(np.asarray(min_mean, dtype=np.float64))
    if not np.isfinite(threshold) and not np.isneginf(threshold):
        raise ValueError(f"min_mean must be finite or -inf, got {min_mean}")
    positions = list(clusters.values())
    if not positions:
        raise ValueError("clusters must contain at least one cluster")
    arrays = [np.asarray(position, dtype=np.int64) for position in positions]
    if any(array.ndim != 1 for array in arrays):
        raise ValueError(f"cluster positions must be one-dimensional: {[a.shape for a in arrays]}")
    if any(np.any((array < 0) | (array >= matrix.shape[0])) for array in arrays):
        raise ValueError(f"cluster positions exceed X shape {matrix.shape}")
    clustered = matrix[np.concatenate(arrays)]
    groups = np.concatenate(
        [np.full(array.size, index, dtype=np.int64) for index, array in enumerate(arrays)]
    )
    pooled, df = progress.pooled_variance(clustered, groups)
    mean = clustered.mean(axis=0)
    keep = (mean >= threshold) & np.greater(pooled, 0)
    return GeneSelection(mean, pooled, df, keep)


def corrected_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Compute a noise-corrected distance between two whitened cell clusters.

    Parameters
    ----------
    a, b : numpy.ndarray
        Non-empty whitened matrices with cells in rows and matching gene columns.

    Returns
    -------
    float
        Square root of the floored bias-corrected squared centroid distance.

    Raises
    ------
    ValueError
        If either cluster is empty, not two-dimensional, non-finite, or mismatched.

    Notes
    -----
    Design ref: task spec 0b2a T1.3. The correction subtracts the expected centroid
    noise term ``G * (1/n_a + 1/n_b)`` and floors negative results at zero.
    """
    first = np.asarray(a, dtype=np.float64)
    second = np.asarray(b, dtype=np.float64)
    if first.ndim != 2 or second.ndim != 2 or first.shape[1:] != second.shape[1:]:
        raise ValueError(f"a shape {first.shape} and b shape {second.shape} do not match")
    if first.shape[0] == 0 or second.shape[0] == 0:
        raise ValueError(f"a and b must be non-empty: shapes {first.shape}, {second.shape}")
    if not np.all(np.isfinite(first)) or not np.all(np.isfinite(second)):
        raise ValueError(f"a or b has non-finite values: shapes {first.shape}, {second.shape}")
    gene_count = first.shape[1]
    difference = first.mean(axis=0) - second.mean(axis=0)
    squared = float(difference @ difference) - gene_count * (
        1 / first.shape[0] + 1 / second.shape[0]
    )
    return float(np.sqrt(max(0.0, squared)))


def cluster_label_sets(
    obs: pd.DataFrame, clusters: Mapping[tuple[str, str], np.ndarray]
) -> dict[tuple[str, str], frozenset[str]]:
    """Parse one consistent Sulston label set for every retained cluster.

    Parameters
    ----------
    obs : pandas.DataFrame
        Snapshot metadata with a serialized ``label_set`` column.
    clusters : mapping[tuple[str, str], numpy.ndarray]
        Cluster row positions.

    Returns
    -------
    dict[tuple[str, str], frozenset[str]]
        Cluster keys mapped to their parsed label sets.

    Raises
    ------
    DataContractError
        If rows within one cluster disagree on their serialized label set.

    Notes
    -----
    Design ref: task spec 0b2a T1.4. The check prevents a metadata inconsistency from
    being silently converted into a lineage pair.
    """
    if "label_set" not in obs:
        raise DataContractError("obs is missing label_set")
    values = obs["label_set"].astype(str).to_numpy()
    result: dict[tuple[str, str], frozenset[str]] = {}
    for key, positions in clusters.items():
        labels = {str(values[position]) for position in positions}
        if len(labels) != 1:
            raise DataContractError(f"cluster {key!r} has disagreeing label_set values: {labels}")
        result[key] = parse_label_set(next(iter(labels)))
    return result


def lineage_pairs(
    clusters: Sequence[tuple[str, str]],
    label_sets: Mapping[tuple[str, str], frozenset[str]],
    parent: Callable[[str], str | None],
) -> list[tuple[tuple[str, str], tuple[str, str], str]]:
    """Classify same-identity and child pairs between adjacent sampled stages.

    Parameters
    ----------
    clusters : sequence[tuple[str, str]]
        Cluster keys in the required within-stage order.
    label_sets : mapping[tuple[str, str], frozenset[str]]
        Parsed Sulston identities for each cluster.
    parent : callable
        Sulston parent lookup.

    Returns
    -------
    list[tuple]
        ``(mother, daughter, kind)`` rows in mother and daughter order.

    Raises
    ------
    KeyError
        If a cluster key is missing from ``label_sets``.

    Notes
    -----
    Design ref: task spec 0b2a T1.4. Only the next distinct sampled stage is compared;
    the last sampled stage has no outgoing pairs.
    """
    keys = list(clusters)
    stages = sorted({key[0] for key in keys}, key=stage_sort_key)
    by_stage = {stage: [key for key in keys if key[0] == stage] for stage in stages}
    result: list[tuple[tuple[str, str], tuple[str, str], str]] = []
    for stage_index, stage in enumerate(stages[:-1]):
        next_stage = stages[stage_index + 1]
        for mother in by_stage[stage]:
            mother_set = label_sets[mother]
            for daughter in by_stage[next_stage]:
                daughter_set = label_sets[daughter]
                if mother_set == daughter_set:
                    result.append((mother, daughter, "same"))
                elif all(parent(cell) in mother_set for cell in daughter_set):
                    result.append((mother, daughter, "child"))
    return result


def sister_pairs(
    pairs: Sequence[tuple[tuple[str, str], tuple[str, str], str]],
) -> list[tuple[tuple[str, str], tuple[str, str], tuple[str, str]]]:
    """Find mothers with exactly two child pairs and return their sister rows.

    Parameters
    ----------
    pairs : sequence[tuple]
        Lineage pairs from :func:`lineage_pairs`.

    Returns
    -------
    list[tuple]
        ``(mother, first_daughter, second_daughter)`` sister rows.

    Raises
    ------
    None

    Notes
    -----
    Design ref: task spec 0b2a T1.4. Same-identity rows are deliberately excluded from
    the child count.
    """
    children: dict[tuple[str, str], list[tuple[str, str]]] = {}
    order: list[tuple[str, str]] = []
    for mother, daughter, kind in pairs:
        if mother not in children:
            children[mother] = []
            order.append(mother)
        if kind == "child":
            children[mother].append(daughter)
    return [
        (mother, daughters[0], daughters[1])
        for mother in order
        if len(daughters := children[mother]) == 2
    ]


def pair_rows(
    pairs: Sequence[tuple[tuple[str, str], tuple[str, str], str]],
    sisters: Sequence[tuple[tuple[str, str], tuple[str, str], tuple[str, str]]],
) -> list[tuple[str, tuple[str, str], tuple[str, str], tuple[str, str]]]:
    """Insert each sister row immediately after its mother's last lineage pair.

    Parameters
    ----------
    pairs : sequence[tuple]
        Ordered child and same-identity lineage pairs.
    sisters : sequence[tuple]
        Sister rows keyed by their mother.

    Returns
    -------
    list[tuple]
        Ordered ``(kind, mother, daughter_a, daughter_b)`` table rows.

    Raises
    ------
    ValueError
        If a sister row refers to a mother absent from ``pairs``.

    Notes
    -----
    Design ref: task spec 0b2a T1.4, including revision r2. Sister rows are inserted at
    the last pair of their mother rather than appended at the end of a dataset.
    """
    last_pair: dict[tuple[str, str], int] = {}
    for index, (mother, _, _) in enumerate(pairs):
        last_pair[mother] = index
    sister_by_mother = {row[0]: row for row in sisters}
    missing = sorted(set(sister_by_mother) - set(last_pair))
    if missing:
        raise ValueError(f"sister mothers have no lineage pair: {missing}")
    result: list[tuple[str, tuple[str, str], tuple[str, str], tuple[str, str]]] = []
    for index, (mother, daughter, kind) in enumerate(pairs):
        result.append((kind, mother, mother, daughter))
        if last_pair[mother] == index and mother in sister_by_mother:
            _, first, second = sister_by_mother[mother]
            result.append(("sister", mother, first, second))
    return result


def depth_summary(depth: np.ndarray) -> tuple[float, float]:
    """Return the median depth and sample standard deviation of log depth.

    Parameters
    ----------
    depth : numpy.ndarray
        Positive finite one-dimensional row-sum depths.

    Returns
    -------
    tuple[float, float]
        ``(median_depth, sd(log(depth), ddof=1))``.

    Raises
    ------
    ValueError
        If fewer than two depths are supplied or any depth is nonpositive or nonfinite.

    Notes
    -----
    Design ref: task spec 0b2a T1.5. The logarithm is natural ``np.log``.
    """
    values = np.asarray(depth, dtype=np.float64)
    if (
        values.ndim != 1
        or values.size < 2
        or not np.all(np.isfinite(values))
        or np.any(values <= 0)
    ):
        raise ValueError(f"depth must contain at least two finite positive values: {depth}")
    return float(np.median(values)), float(np.std(np.log(values), ddof=1))


def dispersion_by_gene(
    counts: np.ndarray, clusters: Sequence[np.ndarray], keep: np.ndarray
) -> np.ndarray:
    """Estimate per-gene negative-binomial dispersion by cluster.

    Parameters
    ----------
    counts : numpy.ndarray
        Nonnegative count matrix with cells in rows and genes in columns.
    clusters : sequence[numpy.ndarray]
        Retained cluster row positions.
    keep : numpy.ndarray
        Boolean gene mask.

    Returns
    -------
    numpy.ndarray
        Per-gene median method-of-moments dispersions, with NaN for unused genes.

    Raises
    ------
    ValueError
        If shapes, values, or depths are invalid.

    Notes
    -----
    Design ref: task spec 0b2a T1.5 and judgment call J5. Every cell is first scaled to
    the all-cell median depth; per-cluster depth scaling is not used.
    """
    matrix = np.asarray(counts, dtype=np.float64)
    mask = np.asarray(keep, dtype=bool)
    if matrix.ndim != 2 or mask.ndim != 1 or mask.size != matrix.shape[1]:
        raise ValueError(f"counts shape {matrix.shape} and keep shape {mask.shape} do not match")
    if not np.all(np.isfinite(matrix)) or np.any(matrix < 0):
        raise ValueError(f"counts must be finite and nonnegative: shape {matrix.shape}")
    depths = matrix.sum(axis=1)
    if np.any(depths <= 0):
        raise ValueError(f"counts has nonpositive row depths: {depths}")
    median_depth = float(np.median(depths))
    normalized = matrix * (median_depth / depths)[:, None]
    values: list[list[float]] = [[] for _ in range(matrix.shape[1])]
    for positions in clusters:
        indices = np.asarray(positions, dtype=np.int64)
        if indices.ndim != 1 or np.any((indices < 0) | (indices >= matrix.shape[0])):
            raise ValueError(f"cluster positions are invalid for counts shape {matrix.shape}")
        cluster = normalized[indices]
        means = cluster.mean(axis=0)
        variances = cluster.var(axis=0, ddof=1)
        for gene in np.flatnonzero(mask & (means >= 1)):
            values[gene].append(float((variances[gene] - means[gene]) / means[gene] ** 2))
    result = np.full(matrix.shape[1], np.nan, dtype=np.float64)
    for gene, gene_values in enumerate(values):
        if gene_values:
            result[gene] = float(np.median(gene_values))
    return result


def zero_fraction(counts: np.ndarray, cells: np.ndarray, keep: np.ndarray) -> float:
    """Compute the fraction of zero entries in selected cells and genes.

    Parameters
    ----------
    counts : numpy.ndarray
        Count matrix with cells in rows and genes in columns.
    cells : numpy.ndarray
        Row positions to include.
    keep : numpy.ndarray
        Boolean gene mask.

    Returns
    -------
    float
        Fraction of selected entries equal to zero.

    Raises
    ------
    ValueError
        If the matrix, row positions, or gene mask are invalid.

    Notes
    -----
    Design ref: task spec 0b2a T1.5. The denominator is the full selected cell-by-gene
    rectangle, including zeros.
    """
    matrix = np.asarray(counts, dtype=np.float64)
    positions = np.asarray(cells, dtype=np.int64)
    mask = np.asarray(keep, dtype=bool)
    if matrix.ndim != 2 or positions.ndim != 1 or mask.ndim != 1 or mask.size != matrix.shape[1]:
        raise ValueError(
            f"counts shape {matrix.shape}, cells shape {positions.shape}, keep shape {mask.shape}"
        )
    if np.any((positions < 0) | (positions >= matrix.shape[0])):
        raise ValueError(f"cells exceed counts shape {matrix.shape}: {cells}")
    selected = matrix[np.ix_(positions, mask)]
    if selected.size == 0:
        raise ValueError("selected cells and genes must not be empty")
    return float(np.mean(selected == 0))


@dataclass(frozen=True)
class CalibrationResult:
    """Store one dataset's calibration summary and supporting tables."""

    summary: dict[str, object]
    pairs: pd.DataFrame
    genes: pd.DataFrame
    excluded: pd.DataFrame


def calibrate_snapshot(
    snapshot: Snapshot, parent: Callable[[str], str | None]
) -> CalibrationResult:
    """Compute all calibration statistics and tables for one snapshot.

    Parameters
    ----------
    snapshot : Snapshot
        QC-passing counts, metadata, and h5ad genes.
    parent : callable
        Sulston parent lookup used for lineage pairing.

    Returns
    -------
    CalibrationResult
        Summary values and the pair, gene, and exclusion tables for the dataset.

    Raises
    ------
    ValueError
        If the snapshot arrays or metadata violate the stated input contract.
    DataContractError
        If a retained cluster contains inconsistent label sets.

    Notes
    -----
    Design ref: task spec 0b2a T1.6. The computation order is clusters, log normalization,
    gene selection, whitening, lineage pairs, distances, depth, dispersion, and zeros.
    """
    counts = np.asarray(snapshot.counts, dtype=np.float64)
    if (
        counts.ndim != 2
        or counts.shape[0] != len(snapshot.obs)
        or counts.shape[1] != len(snapshot.genes)
    ):
        raise ValueError(
            f"counts shape {counts.shape}, obs rows {len(snapshot.obs)}, "
            f"genes {len(snapshot.genes)}"
        )
    clusters, excluded_positions = snapshot_clusters(snapshot.obs)
    X = simulate.log_normalize(counts)
    selection = select_genes(X, clusters)
    Z = progress.whiten(X[:, selection.keep], selection.pooled[selection.keep])
    label_sets = cluster_label_sets(snapshot.obs, clusters)
    cluster_keys = list(clusters)
    pairs = lineage_pairs(cluster_keys, label_sets, parent)
    sisters = sister_pairs(pairs)
    ordered_pair_rows = pair_rows(pairs, sisters)

    pair_records: list[dict[str, object]] = []
    distances: dict[str, list[float]] = {"child": [], "same": [], "sister": []}
    for kind, mother, first, second in ordered_pair_rows:
        distance = corrected_distance(Z[clusters[first]], Z[clusters[second]])
        distances[kind].append(distance)
        pair_records.append(
            {
                "dataset": snapshot.dataset,
                "kind": kind,
                "stage_m": mother[0],
                "label_m": mother[1],
                "stage_a": first[0],
                "label_a": first[1],
                "stage_b": second[0],
                "label_b": second[1],
                "n_a": len(clusters[first]),
                "n_b": len(clusters[second]),
                "distance": distance,
            }
        )

    stage_values = snapshot.obs["stage_nominal"].astype(str).to_numpy()
    label_values = snapshot.obs["label_raw"].astype(str).to_numpy()
    all_group_sizes = {
        key: int(np.count_nonzero((stage_values == key[0]) & (label_values == key[1])))
        for key in set(zip(stage_values, label_values, strict=True))
    }
    excluded_records = [
        {
            "dataset": snapshot.dataset,
            "cell": str(snapshot.obs.index[position]),
            "stage_nominal": stage_values[position],
            "label_raw": label_values[position],
            "cluster_size": all_group_sizes[(stage_values[position], label_values[position])],
        }
        for position in excluded_positions
    ]
    clustered_cells = np.concatenate(list(clusters.values()))
    dispersion = dispersion_by_gene(counts, list(clusters.values()), selection.keep)
    depth_median, depth_log_sd = depth_summary(counts.sum(axis=1))
    pair_medians = {
        kind: float(np.median(values)) if values else np.nan for kind, values in distances.items()
    }
    units = []
    for stage in sorted(set(stage_values), key=stage_sort_key):
        stage_mask = stage_values == stage
        units.append(f"{stage}:{snapshot.obs.loc[stage_mask, 'embryo_id'].astype(str).nunique()}")

    summary: dict[str, object] = {
        "dataset": snapshot.dataset,
        "n_cells": len(counts),
        "n_clusters": len(clusters),
        "n_clustered_cells": int(sum(len(values) for values in clusters.values())),
        "n_excluded_cells": len(excluded_positions),
        "df": selection.df,
        "n_genes_total": len(snapshot.genes),
        "n_genes_kept": int(np.count_nonzero(selection.keep)),
        "depth_median": depth_median,
        "depth_log_sd": depth_log_sd,
        "dispersion_median": float(np.nanmedian(dispersion)),
        "zero_fraction": zero_fraction(counts, clustered_cells, selection.keep),
        "n_child_pairs": len(distances["child"]),
        "child_median": pair_medians["child"],
        "n_same_pairs": len(distances["same"]),
        "same_median": pair_medians["same"],
        "n_sister_pairs": len(distances["sister"]),
        "sister_median": pair_medians["sister"],
        "units_per_stage": ";".join(units),
    }
    pair_columns = [
        "dataset",
        "kind",
        "stage_m",
        "label_m",
        "stage_a",
        "label_a",
        "stage_b",
        "label_b",
        "n_a",
        "n_b",
        "distance",
    ]
    gene_table = pd.DataFrame(
        {
            "dataset": snapshot.dataset,
            "gene": snapshot.genes.astype(str),
            "mean": selection.mean,
            "pooled_var": selection.pooled,
            "keep": selection.keep,
        }
    )
    excluded_columns = ["dataset", "cell", "stage_nominal", "label_raw", "cluster_size"]
    return CalibrationResult(
        summary,
        pd.DataFrame(pair_records, columns=pair_columns),
        gene_table,
        pd.DataFrame(excluded_records, columns=excluded_columns),
    )
