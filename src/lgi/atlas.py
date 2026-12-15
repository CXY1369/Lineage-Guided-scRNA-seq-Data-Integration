"""Build the Large lineage-node atlas from metadata and dense counts.

Inputs
------
Observation and ontology frames, and arrays of raw counts or node values.

Outputs
-------
Atlas tables, expression summaries, and component coordinates.

Design references
-----------------
Design v0.5 §3.7 and atlas v1 step 1 spec §§3, 5–6.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from itertools import combinations, pairwise
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from lgi.errors import DataContractError
from lgi.labels import parse_label_set, serialize_label_set
from lgi.pseudobulk import CP_SCALE

if TYPE_CHECKING:
    from anndata import AnnData

# Atlas v1 step 1 spec §3 and §5.
ATLAS_T_MAX = 400.0
ATLAS_BIN = 50.0
TIER_A_MIN_BATCHES = 3
TIER_A_MIN_CELLS = 10
SCALE_COMPARISON_MIN = 0.1
MAX_NODES = 9999
SELECTION_STATUSES = (
    "not_candidate",
    "not_lineage",
    "time_not_finite",
    "time_not_positive",
    "time_above_max",
    "selected",
)
NODE_COLUMNS = (
    "node_id",
    "label_set",
    "n_members",
    "founder",
    "generation",
    "bin_start",
    "bin_end",
    "n_cells",
    "n_batches",
    "batches",
    "tier",
    "min_cells_per_batch",
    "n_single_cell_batches",
    "share_of_label",
    "time_min",
    "time_median",
    "time_max",
    "time_mean_of_batches",
    "median_counts",
)
BATCH_COLUMNS = ("replicate_id", "node_id", "batch", "n_cells", "median_counts", "sum_counts")
EDGE_COLUMNS = ("edge_id", "from_node", "to_node", "bins_skipped")
LINK_COLUMNS = (
    "link_id",
    "parent_label_set",
    "child_label_set",
    "n_witnesses",
    "complete",
    "parent_seen_by_child_first_bin",
    "modal_from_node",
    "modal_to_node",
    "modal_bin_shift",
    "design_from_node",
    "design_to_node",
    "design_bin_shift",
)
WITNESS_COLUMNS = ("link_id", "parent_member", "child_member")
OVERLAP_COLUMNS = ("label_set_a", "label_set_b", "shared_members", "a_contains_b", "b_contains_a")
SUMMARY_COLUMNS = ("bin_start", "tier", "n_nodes", "n_cells", "n_replicates", "n_distinct_batches")
FLOAT_COLUMNS = frozenset(
    (
        "bin_start",
        "bin_end",
        "share_of_label",
        "time_min",
        "time_median",
        "time_max",
        "time_mean_of_batches",
        "median_counts",
    )
)
INT_COLUMNS = frozenset(
    (
        "n_members",
        "generation",
        "n_cells",
        "n_batches",
        "min_cells_per_batch",
        "n_single_cell_batches",
        "sum_counts",
        "bins_skipped",
        "n_witnesses",
        "modal_bin_shift",
        "design_bin_shift",
        "n_nodes",
        "n_replicates",
        "n_distinct_batches",
    )
)
BOOL_COLUMNS = frozenset(
    (
        "complete",
        "parent_seen_by_child_first_bin",
        "a_contains_b",
        "b_contains_a",
    )
)


def _frame(rows: list[tuple], columns: tuple[str, ...]) -> pd.DataFrame:
    dtypes = {
        name: (
            "float64"
            if name in FLOAT_COLUMNS
            else "int64"
            if name in INT_COLUMNS
            else "bool"
            if name in BOOL_COLUMNS
            else object
        )
        for name in columns
    }
    return pd.DataFrame(rows, columns=columns).astype(dtypes)


def assign_bins(times: np.ndarray, width: float, t_max: float) -> np.ndarray:
    """Assign selected times to their occupied bin starts.

    Parameters
    ----------
    times : ndarray
        One-dimensional array of selected cell times.
    width, t_max : float
        Bin width and inclusive maximum time.

    Returns
    -------
    ndarray
        Float64 bin starts.

    Raises
    ------
    DataContractError
        If bin arguments or times violate the time-axis contract.

    Notes
    -----
    Atlas v1 step 1 spec §3 closes the final bin at the maximum.
    """
    if not (np.isfinite(width) and width > 0):
        raise DataContractError(f"width must be positive and finite: {width}")
    if not (np.isfinite(t_max) and t_max > 0):
        raise DataContractError(f"t_max must be positive and finite: {t_max}")
    ratio = t_max / width
    if not np.isfinite(ratio) or ratio != round(ratio):
        raise DataContractError(f"t_max must be a multiple of width: {t_max}, {width}")
    times = np.asarray(times, dtype=np.float64)
    if times.ndim != 1:
        raise DataContractError(f"times must be one-dimensional: {times.shape}")
    if not np.isfinite(times).all():
        raise DataContractError("times must be finite")
    if np.any((times <= 0) | (times > t_max)):
        raise DataContractError(f"times must be in (0, t_max]: t_max={t_max}")
    return np.minimum(np.floor(times / width) * width, t_max - width)


def select_cells(source_obs: pd.DataFrame, candidates: pd.DataFrame, t_max: float) -> pd.DataFrame:
    """Assign a selection status to every source observation.

    Parameters
    ----------
    source_obs, candidates : DataFrame
        Source observation metadata and the anchor observations.
    t_max : float
        Inclusive maximum selected time.

    Returns
    -------
    DataFrame
        Observation identifiers, label kinds and statuses, sorted by identifier.

    Raises
    ------
    DataContractError
        If identifiers repeat or selected cells have invalid batch or label metadata.

    Notes
    -----
    Atlas v1 step 1 spec §3 defines the precedence of status rules.
    """
    ids = source_obs.index.astype(str)
    if not ids.is_unique:
        raise DataContractError("obs_id is not unique")
    statuses = {}
    for row in candidates.itertuples(index=False):
        time = row.large_time
        if row.label_kind != "lineage":
            status = "not_lineage"
        elif not np.isfinite(time):
            status = "time_not_finite"
        elif time <= 0:
            status = "time_not_positive"
        elif time > t_max:
            status = "time_above_max"
        else:
            status = "selected"
            if pd.isna(row.batch) or row.batch == "":
                raise DataContractError(f"empty batch: {row.obs_id}")
            if pd.isna(row.label_set) or row.label_set == "":
                raise DataContractError(f"empty label set: {row.obs_id}")
            if serialize_label_set(parse_label_set(row.label_set)) != row.label_set:
                raise DataContractError(
                    f"label set is not canonical: {row.obs_id}, {row.label_set}"
                )
        statuses[row.obs_id] = status
    return _frame(
        [
            (obs_id, kind, statuses.get(obs_id, "not_candidate"))
            for obs_id, kind in zip(ids, source_obs["label_kind"], strict=True)
        ],
        ("obs_id", "label_kind", "status"),
    ).sort_values("obs_id", ignore_index=True)


def _lineage(
    label: str,
    ontology: pd.DataFrame,
) -> tuple[int, str, int]:
    members = sorted(parse_label_set(label))
    if not members:
        raise DataContractError("empty label set")
    missing = set(members).difference(ontology.index)
    if missing:
        raise DataContractError(f"member not in ontology: {label}, {sorted(missing)}")
    clades = ontology.loc[members, "clade"]
    generations = ontology.loc[members, "generation_within_clade"]
    if clades.isna().any() or (clades == "").any():
        raise DataContractError(f"missing clade: {label}")
    if clades.nunique() != 1:
        raise DataContractError(f"label set spans clades: {label}")
    if generations.isna().any() or (generations == "").any():
        raise DataContractError(f"missing generation: {label}")
    if generations.nunique() != 1:
        raise DataContractError(f"label set spans generations: {label}")
    try:
        generation = int(generations.iloc[0])
    except ValueError as error:
        raise DataContractError(f"invalid generation: {label}, {generations.iloc[0]}") from error
    return len(members), clades.iloc[0], generation


def node_table(
    selected: pd.DataFrame,
    n_counts: pd.Series,
    ontology: pd.DataFrame,
    width: float,
    t_max: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Summarize selected cells as nodes, replicates and memberships.

    Parameters
    ----------
    selected : DataFrame
        Selected candidates, with identifier, batch, label set and time.
    n_counts : Series
        Integer library totals indexed by observation identifier.
    ontology : DataFrame
        Named lineage members with parent, clade and generation.
    width, t_max : float
        Bin width and inclusive maximum time.

    Returns
    -------
    tuple of DataFrame
        Node metadata, replicate metadata, and cell membership.

    Raises
    ------
    DataContractError
        If the bin, counts, node limit or ontology contract is broken.

    Notes
    -----
    Atlas v1 step 1 spec §§3 and 5 define the grouping and ordering.
    """
    work = selected.assign(bin_start=assign_bins(selected["large_time"].to_numpy(), width, t_max))
    totals = n_counts.reindex(work["obs_id"])
    if totals.isna().any() or not pd.api.types.is_integer_dtype(totals):
        raise DataContractError("n_counts must provide integer totals by obs_id")
    work["n_counts"] = totals.to_numpy()
    work["label_set"] = work["label_set"].astype(str).astype(object)
    work["batch"] = work["batch"].astype(str).astype(object)
    groups = work.groupby(["label_set", "bin_start"], sort=True, observed=True)
    if groups.ngroups > MAX_NODES:
        raise DataContractError(f"too many nodes: {groups.ngroups}")
    label_sizes = Counter(work["label_set"])
    ontology = ontology.set_index("name")
    lineage = {label: _lineage(label, ontology) for label in label_sizes}
    nodes, replicates, cells = [], [], []
    for number, ((label, start), group) in enumerate(groups, start=1):
        node_id = f"N{number:04d}"
        n_members, founder, generation = lineage[label]
        by_batch = group.groupby("batch", sort=True, observed=True)
        sizes = by_batch.size()
        times = group["large_time"]
        nodes.append(
            (
                node_id,
                label,
                n_members,
                founder,
                generation,
                start,
                start + width,
                len(group),
                len(sizes),
                "|".join(sizes.index),
                support_tier(len(group), len(sizes)),
                sizes.min(),
                (sizes == 1).sum(),
                len(group) / label_sizes[label],
                times.min(),
                times.median(),
                times.max(),
                by_batch["large_time"].mean().mean(),
                group["n_counts"].median(),
            )
        )
        for batch, replicate in by_batch:
            replicate_id = f"R{len(replicates) + 1:05d}"
            counts = replicate["n_counts"]
            replicates.append(
                (replicate_id, node_id, batch, len(replicate), counts.median(), counts.sum())
            )
            cells.extend((obs_id, node_id, replicate_id, batch) for obs_id in replicate["obs_id"])
    return (
        _frame(nodes, NODE_COLUMNS),
        _frame(replicates, BATCH_COLUMNS),
        _frame(sorted(cells), ("obs_id", "node_id", "replicate_id", "batch")),
    )


def support_tier(n_cells: int, n_batches: int) -> str:
    """Classify a node by its batch and cell support.

    Parameters
    ----------
    n_cells, n_batches : int
        Counts of selected cells and of represented batches.

    Returns
    -------
    str
        Support tier A, B or C.

    Raises
    ------
    DataContractError
        If the number of batches is outside the range from one to the cell count.

    Notes
    -----
    Atlas v1 step 1 spec §3 defines the tiers.
    """
    if not 1 <= n_batches <= n_cells:
        raise DataContractError(f"invalid batch count: {n_batches} batches for {n_cells} cells")
    if n_batches >= TIER_A_MIN_BATCHES and n_cells >= TIER_A_MIN_CELLS:
        return "A"
    if n_batches >= 2:
        return "B"
    return "C"


def log_cp10k_counts(counts: np.ndarray) -> np.ndarray:
    """Convert each cell to the main log1p CP10k scale.

    Parameters
    ----------
    counts : ndarray
        Dense integer-valued cell-by-gene matrix.

    Returns
    -------
    ndarray
        Float64 cell-by-gene expression matrix.

    Raises
    ------
    DataContractError
        If counts are non-finite, negative, non-integer, or have nonpositive row totals.

    Notes
    -----
    Atlas v1 step 1 spec §3 uses the same expression as pseudobulk.log_cp10k.
    """
    values = np.asarray(counts, dtype=np.float64)
    if values.ndim != 2:
        raise DataContractError(f"counts must be two-dimensional: {values.shape}")
    if not np.isfinite(values).all():
        raise DataContractError("counts must be finite")
    if (values < 0).any():
        raise DataContractError("counts must be non-negative")
    if (values != np.floor(values)).any():
        raise DataContractError("counts must be integers")
    totals = values.sum(axis=1)
    if (totals <= 0).any():
        raise DataContractError("row total is not positive")
    return np.log1p(CP_SCALE * values / totals[:, None])


def replicate_arrays(
    counts: np.ndarray,
    batch_of_cell: Sequence[str] | np.ndarray,
) -> dict[str, list[str] | np.ndarray]:
    """Compute batch-level summaries for one node.

    Parameters
    ----------
    counts : ndarray
        Dense cell-by-gene counts.
    batch_of_cell : sequence of str
        Batch names aligned with the cell rows.

    Returns
    -------
    dict
        Sorted batches, mean and pooled expression, cell sums, sizes and count sums.

    Raises
    ------
    DataContractError
        If batches are misaligned, a pooled total is nonpositive or cell counts are invalid.

    Notes
    -----
    Atlas v1 step 1 spec §3 defines the sum-first diagnostic.
    """
    batch_vector = np.asarray(batch_of_cell)
    if counts.ndim != 2 or batch_vector.shape != (len(counts),) or not len(counts):
        raise DataContractError("batches must match a nonempty counts matrix")
    batches = sorted(set(batch_vector))
    masks = [batch_vector == batch for batch in batches]
    pooled = np.stack([counts[mask].sum(axis=0, dtype=np.float64) for mask in masks])
    totals = pooled.sum(axis=1)
    if (totals <= 0).any():
        raise DataContractError("pooled total is not positive")
    y = log_cp10k_counts(counts)
    return {
        "batches": batches,
        "m": np.stack([y[mask].mean(axis=0) for mask in masks]),
        "s": np.log1p(CP_SCALE * pooled / totals[:, None]),
        "cell_sum": np.stack([y[mask].sum(axis=0) for mask in masks]),
        "n_cells": np.array([mask.sum() for mask in masks], dtype=np.int64),
        "sum_counts": totals.astype(np.int64),
    }


def node_arrays(
    m: np.ndarray,
    cell_sum: np.ndarray,
    n_cells: np.ndarray,
    s: np.ndarray,
) -> dict[str, np.ndarray]:
    """Aggregate a node's replicate arrays.

    Parameters
    ----------
    m, cell_sum, s : ndarray
        Batch means, sums of cell log expression and pooled log expression.
    n_cells : ndarray
        Number of cells per batch.

    Returns
    -------
    dict
        Node value, standard error, cell mean and sum-first.

    Raises
    ------
    DataContractError
        If the arrays are empty, misaligned or have nonpositive batch sizes.

    Notes
    -----
    Atlas v1 step 1 spec §3 gives equal weight to each batch on the main scale.
    """
    if (
        m.ndim != 2
        or m.shape != cell_sum.shape
        or m.shape != s.shape
        or not len(m)
        or n_cells.shape != (len(m),)
        or (n_cells <= 0).any()
    ):
        raise DataContractError("invalid node replicate arrays")
    n_batches = len(m)
    value = m.mean(axis=0)
    if n_batches == 1:
        se = np.full_like(value, np.nan)
    else:
        se = np.sqrt(((m - value) ** 2).sum(axis=0) / (n_batches * (n_batches - 1)))
    return {
        "value": value,
        "se": se,
        "cell_mean": cell_sum.sum(axis=0) / n_cells.sum(),
        "sum_first": s.mean(axis=0),
    }


def division_links(label_sets: Iterable[str], parents: Mapping[str, str]) -> pd.DataFrame:
    """Find label-set division links and their parent-child witnesses.

    Parameters
    ----------
    label_sets : iterable of str
        Canonical label sets represented by selected cells.
    parents : mapping
        Ontology mapping from member name to its parent name.

    Returns
    -------
    DataFrame
        Sorted witnesses, with a completeness flag for each link.

    Raises
    ------
    None

    Notes
    -----
    Atlas v1 step 1 spec §3 uses ontology parents.
    """
    members = {text: parse_label_set(text) for text in dict.fromkeys(label_sets)}
    containing = defaultdict(list)
    for label, names in members.items():
        for name in names:
            containing[name].append(label)
    links = defaultdict(list)
    for child, names in members.items():
        for name in names:
            if parent := parents.get(name):
                for label in containing[parent]:
                    if label != child:
                        links[label, child].append((parent, name))
    rows = [
        (parent, child, p, c, len(witnesses) == len(members[child]))
        for (parent, child), witnesses in links.items()
        for p, c in witnesses
    ]
    return _frame(sorted(rows), (*LINK_COLUMNS[1:3], "parent_member", "child_member", "complete"))


def persistence_edges(nodes: pd.DataFrame, width: float) -> pd.DataFrame:
    """Connect each occupied bin to its label set's next occupied bin.

    Parameters
    ----------
    nodes : DataFrame
        Node table with label sets, starts and identifiers.
    width : float
        Bin width.

    Returns
    -------
    DataFrame
        Persistence edges with the number of bins skipped.

    Raises
    ------
    DataContractError
        If the width is nonpositive.

    Notes
    -----
    Atlas v1 step 1 spec §3 keeps gaps and records their sizes.
    """
    if width <= 0:
        raise DataContractError(f"width must be positive: {width}")
    edges = [
        (a.node_id, b.node_id, round((b.bin_start - a.bin_start) / width) - 1)
        for _, group in nodes.sort_values("bin_start").groupby("label_set", observed=True)
        for a, b in pairwise(group.itertuples(index=False))
    ]
    return _frame(
        [(f"E{i:04d}", *edge) for i, edge in enumerate(sorted(edges), start=1)], EDGE_COLUMNS
    )


def division_link_ends(
    nodes: pd.DataFrame,
    links: pd.DataFrame,
    width: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach modal and design bin projections to label-set links.

    Parameters
    ----------
    nodes, links : DataFrame
        Node metadata and link witnesses.
    width : float
        Bin width used to report signed shifts.

    Returns
    -------
    tuple of DataFrame
        Division links and division witnesses.

    Raises
    ------
    DataContractError
        If the width is nonpositive or a link label set has no nodes.

    Notes
    -----
    Atlas v1 step 1 spec §3, decisions D134 and D141, define both projections.
    """
    if width <= 0:
        raise DataContractError(f"width must be positive: {width}")
    ends = {}
    for label, group in nodes.sort_values("bin_start").groupby("label_set", observed=True):
        first, last = group.iloc[0], group.iloc[-1]
        modal = group.loc[group["n_cells"].idxmax()]
        ends[label] = (first, last, modal)
    rows, witnesses = [], []
    groups = links.sort_values(["parent_member", "child_member"]).groupby(
        ["parent_label_set", "child_label_set"],
        sort=True,
        observed=True,
    )
    for i, ((parent, child), group) in enumerate(groups, start=1):
        if parent not in ends or child not in ends:
            raise DataContractError(f"division link has no nodes: {parent}, {child}")
        p_first, p_last, p_modal = ends[parent]
        c_first, _, c_modal = ends[child]
        link_id = f"L{i:04d}"
        rows.append(
            (
                link_id,
                parent,
                child,
                len(group),
                group["complete"].iloc[0],
                p_first.bin_start <= c_first.bin_start,
                p_modal.node_id,
                c_modal.node_id,
                round((c_modal.bin_start - p_modal.bin_start) / width),
                p_last.node_id,
                c_first.node_id,
                round((c_first.bin_start - p_last.bin_start) / width),
            )
        )
        witnesses.extend(
            (link_id, row.parent_member, row.child_member) for row in group.itertuples(index=False)
        )
    return _frame(rows, LINK_COLUMNS), _frame(witnesses, WITNESS_COLUMNS)


def label_overlaps(label_sets: Iterable[str]) -> pd.DataFrame:
    """List overlapping label sets and their containment relationships.

    Parameters
    ----------
    label_sets : iterable of str
        Canonical label sets represented in the atlas.

    Returns
    -------
    DataFrame
        Lexically ordered pairs with serialized intersections and containment flags.

    Raises
    ------
    None

    Notes
    -----
    Atlas v1 step 1 spec §3 preserves overlapping label sets as separate identities.
    """
    members = {text: parse_label_set(text) for text in sorted(set(label_sets))}
    return _frame(
        [
            (a, b, serialize_label_set(shared), members[b] <= members[a], members[a] <= members[b])
            for a, b in combinations(members, 2)
            if (shared := members[a] & members[b])
        ],
        OVERLAP_COLUMNS,
    )


def gene_support(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Count detected cells and mark detected genes for one node.

    Parameters
    ----------
    counts : ndarray
        A node's dense cell-by-gene counts.

    Returns
    -------
    tuple of ndarray
        Cell detection counts and node detection flags per gene.

    Raises
    ------
    DataContractError
        If the matrix is not two-dimensional.

    Notes
    -----
    Atlas v1 step 1 spec §3 defines detection as a strictly positive count.
    """
    if counts.ndim != 2:
        raise DataContractError(f"counts must be two-dimensional: {counts.shape}")
    detected = counts > 0
    return detected.sum(axis=0, dtype=np.int64), detected.any(axis=0)


def scale_comparison(
    main: np.ndarray, other: np.ndarray, threshold: float
) -> dict[str, int | float]:
    """Compare two node summaries over their union of expressed genes.

    Parameters
    ----------
    main, other : ndarray
        Aligned one-dimensional expression vectors.
    threshold : float
        Strict expression cutoff for either vector.

    Returns
    -------
    dict
        Number of genes, median and quantiles of differences, and Pearson correlation.

    Raises
    ------
    DataContractError
        If the vectors are misaligned or non-finite.

    Notes
    -----
    Atlas v1 step 1 spec §5 defines differences as other minus main.
    """
    if main.ndim != 1 or main.shape != other.shape:
        raise DataContractError("scale vectors must be aligned and one-dimensional")
    if not np.isfinite(main).all() or not np.isfinite(other).all():
        raise DataContractError("scale vectors must be finite")
    keep = (main > threshold) | (other > threshold)
    a, b = main[keep], other[keep]
    correlation = q10 = median = q90 = np.nan
    if len(a):
        q10, median, q90 = np.quantile(b - a, [0.1, 0.5, 0.9], method="linear")
    if len(a) >= 2 and np.any(a != a[0]) and np.any(b != b[0]):
        correlation = np.corrcoef(a, b)[0, 1]
    return {
        "n_genes": len(a),
        "median_diff": float(median),
        "q10_diff": float(q10),
        "q90_diff": float(q90),
        "pearson": float(correlation),
    }


def summary_table(nodes: pd.DataFrame, node_batches: pd.DataFrame) -> pd.DataFrame:
    """Summarize support by occupied bin and tier.

    Parameters
    ----------
    nodes, node_batches : DataFrame
        Node and replicate metadata.

    Returns
    -------
    DataFrame
        Node, cell, replicate and distinct batch counts per group.

    Raises
    ------
    None

    Notes
    -----
    Atlas v1 step 1 spec §5 counts a batch name once within a group.
    """
    rows = []
    for (start, tier), group in nodes.groupby(["bin_start", "tier"], sort=True, observed=True):
        batches = node_batches.loc[node_batches["node_id"].isin(group["node_id"]), "batch"]
        rows.append(
            (start, tier, len(group), group["n_cells"].sum(), len(batches), batches.nunique())
        )
    return _frame(rows, SUMMARY_COLUMNS)


def weighted_basis(
    values: np.ndarray,
    weights: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a weighted, centred basis with deterministic component signs.

    Parameters
    ----------
    values : ndarray
        Node expression matrix.
    weights : ndarray
        Positive weight per node.
    k : int
        Number of components.

    Returns
    -------
    tuple of ndarray
        Weighted centre, component rows and all singular values.

    Raises
    ------
    DataContractError
        If dimensions or weights are invalid, or the numerical rank is below k.

    Notes
    -----
    Atlas v1 step 1 spec §6 weights centred rows by the square roots of weights.
    """
    if (
        values.ndim != 2
        or weights.shape != (len(values),)
        or not len(values)
        or k < 1
        or (weights <= 0).any()
        or not np.isfinite(weights).all()
        or not np.isfinite(values).all()
    ):
        raise DataContractError("invalid values, weights or component count")
    w = weights / weights.sum()
    centre = w @ values
    _, singular, right = np.linalg.svd(np.sqrt(w)[:, None] * (values - centre), full_matrices=False)
    tol = singular[0] * max(values.shape) * np.finfo(float).eps if singular.size else 0.0
    rank = np.count_nonzero(singular > tol)
    if rank < k:
        raise DataContractError(f"rank below k: k={k}, rank={rank}")
    basis = right[:k].copy()
    pivots = np.argmax(np.abs(basis), axis=1)
    basis[basis[np.arange(k), pivots] < 0] *= -1
    return centre, basis, singular


def project(values: np.ndarray, centre: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Project node values into the supplied component space.

    Parameters
    ----------
    values, centre, basis : ndarray
        Node matrix, fitted centre and component rows.

    Returns
    -------
    ndarray
        Component coordinates for each node.

    Raises
    ------
    DataContractError
        If expression, centre and basis dimensions are incompatible.

    Notes
    -----
    Atlas v1 step 1 spec §6 uses the same centre for fit and held-out rows.
    """
    if (
        values.ndim != 2
        or centre.shape != values.shape[1:]
        or (basis.ndim != 2 or basis.shape[1] != values.shape[1])
    ):
        raise DataContractError("projection dimensions do not agree")
    return (values - centre) @ basis.T


def _column_kind(column: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(column):
        return "bool"
    if pd.api.types.is_numeric_dtype(column):
        return "number"
    return "text"


def _frames_equal(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if list(a.columns) != list(b.columns) or list(a.index.astype(str)) != list(b.index.astype(str)):
        return False
    for name in a.columns:
        x, y = a[name], b[name]
        if _column_kind(x) != _column_kind(y):
            return False
        missing = x.isna().to_numpy()
        if not np.array_equal(missing, y.isna().to_numpy()) or not np.array_equal(
            x.to_numpy()[~missing], y.to_numpy()[~missing]
        ):
            return False
    return True


def node_tables_equal(a: AnnData, b: AnnData) -> bool:
    """Compare the contents of two atlas AnnData tables.

    Parameters
    ----------
    a, b : AnnData
        Atlas node or replicate tables.

    Returns
    -------
    bool
        Whether their metadata, expression and layers agree.

    Raises
    ------
    None

    Notes
    -----
    Atlas v1 step 1 spec §§5 and 9 exclude the commit from content equality.
    """
    if "atlas" not in a.uns or "atlas" not in b.uns:
        return False
    atlas_a = {key: value for key, value in a.uns["atlas"].items() if key != "git_commit"}
    atlas_b = {key: value for key, value in b.uns["atlas"].items() if key != "git_commit"}
    return (
        atlas_a == atlas_b
        and _frames_equal(a.obs, b.obs)
        and _frames_equal(a.var, b.var)
        and set(a.layers) == set(b.layers)
        and np.array_equal(a.X, b.X, equal_nan=True)
        and all(np.array_equal(a.layers[k], b.layers[k], equal_nan=True) for k in a.layers)
    )
