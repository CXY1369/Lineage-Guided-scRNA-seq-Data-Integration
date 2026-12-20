"""Build own-scale atlas nodes and verify cross-dataset maps.

Inputs
------
Library metadata, lineage ontology, windows, pseudobulks, gene annotations, and arrays.

Outputs
-------
Node, replicate, assignment, support, relation and route tables, plus fitted maps,
value arrays, and the late-rule diagnostic.

Design references
-----------------
Atlas v1 step 2 spec r5 §§3, 5, 7 and 8, and the part A implementation contract.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from lgi.anchors import stage_sort_key
from lgi.atlas import node_arrays
from lgi.b1 import (
    SCALE_EPS,
    B1Fit,
    B1gFit,
    _shrink,
    decile_priors,
    fit_b1,
    fit_b1g,
    founder_group,
    predict_b1,
    predict_b1g,
)
from lgi.errors import DataContractError
from lgi.labels import parse_label_set, serialize_label_set

# Step 2 spec r5 §3 and part A §4.1 pin the fill ranges, tier, and identifiers.
CL_FILL_STAGES = ("15", "28", "51")
TC_FILL_STAGES = ("1-cell", "2-cell", "4-cell", "8-cell")
TIER_A_MIN_EMBRYOS = 3
MAX_OWN_NODES = 9999
MAX_OWN_REPLICATES = 99999
DATASETS = ("cole", "tintori")
NODE_PREFIX = {"cole": "C", "tintori": "T"}
REPLICATE_PREFIX = {"cole": "CR", "tintori": "TR"}
SEGMENTS = {
    "cl": {
        "flag": "in_cl_candidate",
        "anchor_set": "candidate",
        "source": "cole",
        "target": "large",
        "group_column": "group_cl",
        "fill_stages": CL_FILL_STAGES,
    },
    "tc": {
        "flag": "in_tc_primary",
        "anchor_set": "primary",
        "source": "tintori",
        "target": "cole",
        "group_column": "group_tc",
        "fill_stages": TC_FILL_STAGES,
    },
}

# Step 2 spec r5 §5 and part A §4.1 pin the table layouts and keys.
NODE_COLUMNS = (
    "node_id",
    "dataset",
    "label_set",
    "stage",
    "founder",
    "depth",
    "b1g_group",
    "library_kind",
    "window_lo",
    "window_hi",
    "n_libraries",
    "n_embryos",
    "n_exact_embryos",
    "n_under_embryos",
    "n_over_embryos",
    "tier",
)
REPLICATE_COLUMNS = ("replicate_id", "node_id", "embryo_id", "n_libraries", "cells_sum", "coverage")
ASSIGNMENT_COLUMNS = ("obs_id", "dataset", "node_id", "replicate_id")
RELATION_TYPES = (
    "equal",
    "contained_in",
    "contains",
    "overlaps",
    "parent_of",
    "child_of",
    "ancestor_of",
    "descendant_of",
)
RELATION_KEY = [
    "source_dataset",
    "source_label_set",
    "target_dataset",
    "target_label_set",
    "relation",
]
LATE_MAP_COLUMNS = (
    "decile",
    "gamma_bar",
    "ell_bar",
    "m_s",
    "gamma_hat_br",
    "v_br",
    "gamma_star_br",
    "tau2_br",
    "offset",
)
PB_KEY = ["unit_id", "stage_a", "stage_b", "replicate"]
WINDOW_KEY = ["unit_id", "stage_a", "stage_b"]

# Step 2 spec r5 §8 allows for each TSV field's decimal round trip.
FILE_TOLERANCE = 1e-9
SHRINK_TOLERANCE = 1e-8


def _flag(series: pd.Series) -> np.ndarray:
    return series.map(
        lambda value: value if isinstance(value, (bool, np.bool_)) else str(value).lower() == "true"
    ).to_numpy(dtype=bool)


def _empty_text(value: object) -> bool:
    return pd.isna(value) or str(value).lower() in {"", "nan"}


def _positive_integral(value: object) -> bool:
    """Return whether a raw metadata value is a positive integer, booleans excluded."""
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        return False
    return bool(np.isfinite(value)) and float(value).is_integer() and value >= 1


def select_libraries(source_obs: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    """Classify every source library and validate the selected rows.

    Parameters
    ----------
    source_obs : DataFrame
        Source observations indexed by observation id.
    candidates : DataFrame
        Candidate observations from ``lgi.anchors.observations``.

    Returns
    -------
    DataFrame
        Observation id, dataset and selection status, ordered by id.

    Raises
    ------
    DataContractError
        If source ids repeat, the raw cells_per_library is missing or invalid, or a candidate
        is not a source row or has incomplete or invalid metadata.

    Notes
    -----
    Step 2 spec r5 §3 defines selection before any grouping by node.
    """
    if not source_obs.index.is_unique:
        raise DataContractError("obs_id is not unique in source observations")
    if "cells_per_library" not in source_obs.columns:
        raise DataContractError("source observations have no cells_per_library")
    raw_counts = source_obs["cells_per_library"].set_axis(source_obs.index.astype(str))
    for row in candidates.itertuples(index=False):
        if row.obs_id not in raw_counts.index:
            raise DataContractError(f"candidate {row.obs_id!r} is not a source observation")
        if not _positive_integral(raw_counts[row.obs_id]):
            raise DataContractError(
                f"source cells_per_library is not positive integral for {row.obs_id!r}"
            )
        for field in ("embryo_id", "stage_nominal", "label_set"):
            if _empty_text(getattr(row, field)):
                raise DataContractError(f"empty {field} for {row.obs_id!r}")
        if serialize_label_set(parse_label_set(row.label_set)) != row.label_set:
            raise DataContractError(
                f"label set is not canonical for {row.obs_id!r}: {row.label_set!r}"
            )
        try:
            count = int(row.cells_per_library)
        except (TypeError, ValueError, OverflowError):
            count = 0
        if count < 1 or (
            not isinstance(row.cells_per_library, str) and count != row.cells_per_library
        ):
            raise DataContractError(
                f"cells_per_library is not positive integral for {row.obs_id!r}"
            )
    return (
        source_obs[["dataset"]]
        .rename_axis("obs_id")
        .reset_index()
        .assign(
            status=lambda frame: np.where(
                frame["obs_id"].isin(candidates["obs_id"]), "selected", "not_candidate"
            )
        )
        .sort_values("obs_id", ignore_index=True)
    )


def lineage_columns(label_set: str, ontology: pd.DataFrame) -> tuple[str, int]:
    """Determine the common founder and absolute lineage depth.

    Parameters
    ----------
    label_set : str
        Canonical pipe-separated lineage members.
    ontology : DataFrame
        Ontology rows with name, parent and clade.

    Returns
    -------
    tuple[str, int]
        Founder and number of parent steps to P0.

    Raises
    ------
    DataContractError
        If a member is absent, has no path to P0, or disagrees on founder or depth.

    Notes
    -----
    Step 2 spec r5 §3 uses the member itself when its clade is empty.
    """
    lineage = ontology.set_index("name")
    founders: set[str] = set()
    depths: set[int] = set()
    for member in parse_label_set(label_set):
        if member not in lineage.index:
            raise DataContractError(f"{member!r} not in ontology for {label_set!r}")
        clade = lineage.at[member, "clade"]
        founders.add(member if _empty_text(clade) else clade)
        cell, depth = member, 0
        while not _empty_text(cell) and cell != "P0" and depth <= len(lineage):
            cell = lineage.at[cell, "parent"] if cell in lineage.index else ""
            depth += 1
        if _empty_text(cell) or cell != "P0" or depth > len(lineage):
            raise DataContractError(f"lineage of {member!r} does not reach P0")
        depths.add(depth)
    if len(founders) != 1:
        raise DataContractError(f"label set spans founders: {label_set!r}")
    if len(depths) != 1:
        raise DataContractError(f"label set spans depths: {label_set!r}")
    return founders.pop(), depths.pop()


def coverage(cells_sum: int, n_members: int) -> str:
    """Classify a replicate's cell coverage.

    Parameters
    ----------
    cells_sum : int
        Total cells represented by its libraries.
    n_members : int
        Number of members in the node's label set.

    Returns
    -------
    str
        Exact, under or over coverage.

    Raises
    ------
    None

    Notes
    -----
    Step 2 spec r5 §§2–3 defines coverage by represented cells.
    """
    if cells_sum == n_members:
        return "exact"
    return "under" if cells_sum < n_members else "over"


def own_node_table(
    selected: pd.DataFrame, ontology: pd.DataFrame, windows: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Construct own nodes, their embryo replicates and library assignments.

    Parameters
    ----------
    selected : DataFrame
        Selected libraries for Cole and Tintori.
    ontology : DataFrame
        Lineage names, parents and clades.
    windows : DataFrame
        Stage bounds keyed by dataset and stage.

    Returns
    -------
    tuple of DataFrame
        Ordered nodes, replicates and assignments.

    Raises
    ------
    DataContractError
        If the lineage, library kind, stage window or id limits fail the contract.

    Notes
    -----
    Step 2 spec r5 §§3 and 5 define node identities, coverage and tiers.
    """
    nodes, replicates, assignments = [], [], []
    stage_windows = windows.set_index(["dataset", "stage"])[["lo", "hi"]]
    for dataset in DATASETS:
        libraries = selected.loc[selected["dataset"].eq(dataset)]
        by_node = libraries.groupby(["label_set", "stage_nominal"], sort=False)
        if by_node.ngroups > MAX_OWN_NODES:
            raise DataContractError(f"too many own nodes for {dataset}")
        node_keys = sorted(by_node.groups, key=lambda key: (key[0], stage_sort_key(key[1])))
        replicate_number = 0
        for node_number, (label, stage) in enumerate(node_keys, start=1):
            node_id = f"{NODE_PREFIX[dataset]}{node_number:04d}"
            node_libraries = by_node.get_group((label, stage))
            founder, depth = lineage_columns(label, ontology)
            members = parse_label_set(label)
            groups = {founder_group(member) for member in members}
            if len(groups) != 1:
                raise DataContractError(f"label set spans founder groups: {label!r}")
            cell_counts = node_libraries["cells_per_library"].astype("int64")
            kinds = set(cell_counts)
            if kinds not in ({1}, {2}):
                raise DataContractError(f"node mixes library kinds: {dataset}/{label}/{stage}")
            library_kind = "single" if kinds == {1} else "pooled_pair"
            if (dataset, stage) not in stage_windows.index:
                raise DataContractError(f"no stage window for {dataset}/{stage}")
            lo, hi = stage_windows.loc[(dataset, stage)]
            coverage_counts: Counter[str] = Counter()
            by_embryo = node_libraries.groupby("embryo_id", sort=True)
            for embryo_id, embryo in by_embryo:
                replicate_number += 1
                if replicate_number > MAX_OWN_REPLICATES:
                    raise DataContractError(f"too many own replicates for {dataset}")
                replicate_id = f"{REPLICATE_PREFIX[dataset]}{replicate_number:05d}"
                cells_sum = int(embryo["cells_per_library"].astype("int64").sum())
                status = coverage(cells_sum, len(members))
                coverage_counts[status] += 1
                replicates.append(
                    (replicate_id, node_id, embryo_id, len(embryo), cells_sum, status)
                )
                assignments.extend(
                    (obs_id, dataset, node_id, replicate_id) for obs_id in embryo["obs_id"]
                )
            exact = coverage_counts["exact"]
            tier = "A" if exact >= TIER_A_MIN_EMBRYOS else {2: "B", 1: "C"}.get(exact, "none")
            nodes.append(
                (
                    node_id,
                    dataset,
                    label,
                    stage,
                    founder,
                    depth,
                    groups.pop(),
                    library_kind,
                    lo,
                    hi,
                    len(node_libraries),
                    by_embryo.ngroups,
                    exact,
                    coverage_counts["under"],
                    coverage_counts["over"],
                    tier,
                )
            )
    node_dtypes = dict.fromkeys(NODE_COLUMNS, "str")
    node_dtypes.update(dict.fromkeys(("depth", *NODE_COLUMNS[10:15]), "int64"))
    node_dtypes.update({"window_lo": "float64", "window_hi": "float64"})
    replicate_dtypes = dict.fromkeys(REPLICATE_COLUMNS, "str")
    replicate_dtypes.update({"n_libraries": "int64", "cells_sum": "int64"})
    return (
        pd.DataFrame(nodes, columns=NODE_COLUMNS).astype(node_dtypes),
        pd.DataFrame(replicates, columns=REPLICATE_COLUMNS).astype(replicate_dtypes),
        pd.DataFrame(assignments, columns=ASSIGNMENT_COLUMNS)
        .astype("str")
        .sort_values(["dataset", "obs_id"], ignore_index=True),
    )


def replicate_value(y: np.ndarray, cells_per_library: np.ndarray) -> np.ndarray:
    """Aggregate library values on the replicate's source scale.

    Parameters
    ----------
    y : ndarray
        Libraries by genes.
    cells_per_library : ndarray
        Positive cell counts aligned to the libraries.

    Returns
    -------
    ndarray
        Cell-count-weighted mean by gene.

    Raises
    ------
    DataContractError
        If the arrays are empty or misaligned, or weights are invalid.

    Notes
    -----
    Step 2 spec r5 §3 weights the log-CP10k values by library cell counts.
    """
    y = np.asarray(y, dtype=float)
    weights = np.asarray(cells_per_library, dtype=float)
    if (
        y.ndim != 2
        or not len(y)
        or weights.shape != (len(y),)
        or not (weights > 0).all()
        or not np.isfinite(weights).all()
    ):
        raise DataContractError("invalid replicate arrays")
    return (weights[:, None] * y).sum(axis=0) / weights.sum()


def own_node_values(
    replicate_values: np.ndarray, coverages: Sequence[str] | np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact-embryo values and the all-embryo diagnostic.

    Parameters
    ----------
    replicate_values : ndarray
        Embryos by genes.
    coverages : array-like of str
        Coverage of each embryo in row order.

    Returns
    -------
    tuple of ndarray
        Main mean, its standard error, and the all-embryo mean.

    Raises
    ------
    DataContractError
        If the arrays are empty or misaligned.

    Notes
    -----
    Step 2 spec r5 §3 reuses step 1's standard error with exact embryos as replicates.
    """
    values = np.asarray(replicate_values, dtype=float)
    coverages = np.asarray(coverages, dtype=str)
    if values.ndim != 2 or not len(values) or coverages.shape != (len(values),):
        raise DataContractError("invalid node arrays")
    exact = values[coverages == "exact"]
    all_embryos = values.mean(axis=0)
    if not len(exact):
        return np.full(values.shape[1], np.nan), np.full(values.shape[1], np.nan), all_embryos
    result = node_arrays(exact, exact, np.ones(len(exact)), exact)
    return result["value"], result["se"], all_embryos


def segment_windows(anchor_sets: pd.DataFrame, unitwin: pd.DataFrame, segment: str) -> pd.DataFrame:
    """Join flagged anchors to their census windows.

    Parameters
    ----------
    anchor_sets : DataFrame
        Anchor keys and selection flags, in fit order.
    unitwin : DataFrame
        Census windows with cells and complete embryos.
    segment : str
        Segment identifier, cl or tc.

    Returns
    -------
    DataFrame
        Flagged windows in anchor order, including the B1g group.

    Raises
    ------
    DataContractError
        If no windows are flagged, their keys cannot join uniquely, or a match is absent.

    Notes
    -----
    The full key and anchor row order follow Phase 1a and step 2 spec r5 §3.
    """
    config = SEGMENTS[segment]
    anchors = anchor_sets.loc[
        anchor_sets["segment"].eq(segment) & _flag(anchor_sets[config["flag"]])
    ].astype(dict.fromkeys(WINDOW_KEY, str))
    if anchors.empty:
        raise DataContractError(f"no {segment} windows")
    census = unitwin.astype(dict.fromkeys(WINDOW_KEY, str))
    census = census.loc[
        pd.MultiIndex.from_frame(census[WINDOW_KEY]).isin(
            pd.MultiIndex.from_frame(anchors[WINDOW_KEY])
        )
    ]
    try:
        windows = anchors.merge(
            census, on=WINDOW_KEY, how="left", validate="one_to_one", indicator=True
        )
    except pd.errors.MergeError as error:
        raise DataContractError(f"{segment} cannot join unit-window keys one-to-one") from error
    unmatched = windows.loc[windows["_merge"].ne("both"), WINDOW_KEY]
    if not unmatched.empty:
        key = "/".join(unmatched.iloc[0])
        raise DataContractError(f"{segment}/{key} has no unit-window row")
    windows = windows.drop(columns="_merge")
    windows["group"] = windows["cells"].map(lambda cells: founder_group(cells.split("|")[0]))
    return windows


def window_membership(
    libraries: pd.DataFrame,
    unitwin: pd.DataFrame,
    anchor_sets: pd.DataFrame,
    segment: str,
    side: str,
) -> pd.DataFrame:
    """Mark libraries represented by any window and used in the fit.

    Parameters
    ----------
    libraries : DataFrame
        Observation ids, label sets, nominal stages and embryo ids.
    unitwin, anchor_sets : DataFrame
        Census windows and anchor flags.
    segment : str
        Segment identifier, cl or tc.
    side : str
        Window side, a for source or b for target.

    Returns
    -------
    DataFrame
        Observation ids and boolean in_window and fitted flags in input order.

    Raises
    ------
    DataContractError
        If the segment windows do not satisfy the join contract.

    Notes
    -----
    Step 2 spec r5 §3 combines label-set containment, stage and embryo completeness.
    """
    windows = segment_windows(anchor_sets, unitwin, segment)
    members = libraries["label_set"].map(parse_label_set)
    stages = libraries["stage_nominal"].astype(str)
    embryo_ids = libraries["embryo_id"].astype(str)
    in_window = np.zeros(len(libraries), dtype=bool)
    fitted = np.zeros(len(libraries), dtype=bool)
    for stage, cells, complete in windows[
        [f"stage_{side}", "cells", f"p3_complete_embryos_{side}"]
    ].itertuples(index=False, name=None):
        window_cells = parse_label_set(cells)
        hits = stages.eq(stage).to_numpy() & members.map(window_cells.issuperset).to_numpy()
        embryos = set(complete.split(";")) - {""}
        in_window |= hits
        fitted |= hits & embryo_ids.isin(embryos).to_numpy()
    return pd.DataFrame(
        {
            "obs_id": libraries["obs_id"].to_numpy(),
            "in_window": in_window,
            "fitted": fitted,
        }
    )


def _window_rows(frame: pd.DataFrame, keys: pd.DataFrame, key: tuple[str, ...]) -> pd.DataFrame:
    unit_id, stage_a, stage_b = key
    return frame.loc[
        keys["unit_id"].eq(unit_id) & keys["stage_a"].eq(stage_a) & keys["stage_b"].eq(stage_b)
    ]


type _FitInputs = dict[str, str | list[str] | np.ndarray | pd.DataFrame]


def segment_fit_inputs(
    anchor_sets: pd.DataFrame,
    gene_groups: pd.DataFrame,
    noise_ceiling: pd.DataFrame,
    source_pb: pd.DataFrame,
    target_pb: pd.DataFrame,
    unitwin: pd.DataFrame,
    segment: str,
) -> _FitInputs:
    """Assemble ordered arrays for the full-data B1 and B1g fits.

    Parameters
    ----------
    anchor_sets, gene_groups, noise_ceiling : DataFrame
        Anchor flags, genes and their roles, and frozen noise ceilings.
    source_pb, target_pb : DataFrame
        Source and target replicate pseudobulks keyed by window and replicate.
    unitwin : DataFrame
        Census windows.
    segment : str
        Segment identifier, cl or tc.

    Returns
    -------
    dict
        Segment, ordered genes and windows, means, counts, noise, mask and groups.

    Raises
    ------
    DataContractError
        If window keys fail to join, no gene is common, pseudobulk keys repeat, or rows or
        sigma are missing.

    Notes
    -----
    Step 2 spec r5 §3 requires the Phase 1a reduction order, including row order
    within windows, to reproduce the full-precision expression deciles.
    """
    windows = segment_windows(anchor_sets, unitwin, segment)
    config = SEGMENTS[segment]
    for side, table in (("source", source_pb), ("target", target_pb)):
        if table.duplicated(PB_KEY).any():
            raise DataContractError(f"{segment} {side} pseudobulk key is not unique")
    genes = [
        gene
        for gene in gene_groups.loc[_flag(gene_groups[f"in_{segment}"]), "wbgene"].astype(str)
        if gene in source_pb.columns and gene in target_pb.columns
    ]
    if not genes:
        raise DataContractError(f"no common {segment} genes")
    source_keys = source_pb[WINDOW_KEY].astype(str)
    target_keys = target_pb[WINDOW_KEY].astype(str)
    x, z, n_s, n_t = [], [], [], []
    for key in windows[WINDOW_KEY].itertuples(index=False, name=None):
        source_rows = _window_rows(source_pb, source_keys, key)
        target_rows = _window_rows(target_pb, target_keys, key)
        if source_rows.empty or target_rows.empty:
            raise DataContractError(f"missing pseudobulk rows for {segment}/{key[0]}")
        x.append(source_rows[genes].to_numpy(float).mean(axis=0))
        z.append(target_rows[genes].to_numpy(float).mean(axis=0))
        n_s.append(len(source_rows))
        n_t.append(len(target_rows))
    ceiling = noise_ceiling.loc[
        noise_ceiling["segment"].eq(segment)
        & noise_ceiling["anchor_set"].eq(config["anchor_set"])
        & noise_ceiling["wbgene"].isin(genes)
    ]
    sigma_s, sigma_t = (
        pd.to_numeric(
            ceiling.loc[ceiling["dataset"].eq(config[side])]
            .set_index("wbgene")["sigma"]
            .reindex(genes),
            errors="coerce",
        ).to_numpy(float)
        for side in ("source", "target")
    )
    if not np.isfinite(sigma_s).all() or not np.isfinite(sigma_t).all():
        raise DataContractError(f"frozen sigma is incomplete for {segment}")
    gene_index = gene_groups.set_index("wbgene").reindex(genes)
    estimation_mask = gene_index[config["group_column"]].eq("estimation").to_numpy(dtype=bool)
    return {
        "segment": segment,
        "genes": genes,
        "x": np.asarray(x),
        "z": np.asarray(z),
        "n_s": np.asarray(n_s, dtype=np.int64),
        "n_t": np.asarray(n_t, dtype=np.int64),
        "sigma_s": sigma_s,
        "sigma_t": sigma_t,
        "estimation_mask": estimation_mask,
        "groups": windows["group"].to_numpy(str),
        "windows": windows,
    }


def fit_segment(inputs: _FitInputs) -> tuple[B1Fit, B1gFit]:
    """Fit the two maps on one segment's complete window set.

    Parameters
    ----------
    inputs : dict
        Output of ``segment_fit_inputs``.

    Returns
    -------
    tuple[B1Fit, B1gFit]
        Fitted B1 and B1g maps in the same gene order.

    Raises
    ------
    DataContractError
        If the input arrays violate the underlying fit contracts.

    Notes
    -----
    Step 2 spec r5 §3 uses the same fit inputs for the two methods.
    """
    common = tuple(inputs[key] for key in ("estimation_mask", "sigma_s", "sigma_t", "n_s", "n_t"))
    return (
        fit_b1(inputs["x"], inputs["z"], *common),
        fit_b1g(inputs["x"], inputs["z"], inputs["groups"], *common),
    )


def fill_status(nodes: pd.DataFrame, segment: str) -> pd.Series:
    """Give the fill status of each source node in one segment.

    Parameters
    ----------
    nodes : DataFrame
        Source dataset, stage and exact-embryo count by node.
    segment : str
        Segment identifier, cl or tc.

    Returns
    -------
    Series
        Fill status indexed like the input nodes.

    Raises
    ------
    DataContractError
        If the frame includes nodes from outside the segment's source dataset.

    Notes
    -----
    Step 2 spec r5 §3 gives stage range priority over exact-embryo availability.
    """
    source = SEGMENTS[segment]["source"]
    if not nodes["dataset"].eq(source).all():
        raise DataContractError(f"fill_status for {segment} takes {source} nodes only")
    in_range = nodes["stage"].isin(SEGMENTS[segment]["fill_stages"])
    no_exact = nodes["n_exact_embryos"].eq(0)
    status = np.select(
        [~in_range, no_exact], ["stage_out_of_range", "no_exact_embryo"], default="filled"
    )
    return pd.Series(status, index=nodes.index, name="fill_status")


def reindex_genes(
    values: np.ndarray, from_genes: Sequence[str], to_genes: Sequence[str]
) -> np.ndarray:
    """Take columns by gene identifier in the requested order.

    Parameters
    ----------
    values : ndarray
        Rows by source genes.
    from_genes, to_genes : sequence of str
        Source and requested gene orders.

    Returns
    -------
    ndarray
        Values in the requested gene order.

    Raises
    ------
    DataContractError
        If source genes repeat or a requested gene is absent.

    Notes
    -----
    Step 2 spec r5 §3 specifies WBGene-based alignment between var and fit orders.
    """
    source = pd.Index(from_genes)
    if not source.is_unique:
        raise DataContractError("source genes repeat")
    positions = source.get_indexer(to_genes)
    if (positions < 0).any():
        missing = np.asarray(to_genes)[positions < 0].tolist()
        raise DataContractError(f"genes not in the source gene list: {missing}")
    return values[:, positions]


def corrected_values(
    fit_b1: B1Fit,
    fit_b1g: B1gFit,
    x_fit: np.ndarray,
    se_fit: np.ndarray,
    groups: np.ndarray,
    fit_genes: Sequence[str],
    main_genes: Sequence[str],
) -> dict[str, np.ndarray]:
    """Predict on all fit genes and return only the main-layer genes.

    Parameters
    ----------
    fit_b1, fit_b1g : B1Fit, B1gFit
        Fits in the order of fit_genes.
    x_fit, se_fit : ndarray
        Filled rows by fit genes, with finite expression and possibly missing SE.
    groups : ndarray
        One B1g founder group per row.
    fit_genes, main_genes : sequence of str
        Fit and main-layer gene orders.

    Returns
    -------
    dict of ndarray
        B1, B1g and scaled standard error in main gene order.

    Raises
    ------
    DataContractError
        If arrays are invalid or gene orders do not align.

    Notes
    -----
    Step 2 spec r5 §3 scales source SE by the B1 slope on both prediction layers.
    """
    if (
        x_fit.ndim != 2
        or x_fit.shape != se_fit.shape
        or x_fit.shape[1] != len(fit_genes)
        or not np.isfinite(x_fit).all()
    ):
        raise DataContractError("x_fit must be finite rows by fit genes")
    b1 = predict_b1(fit_b1, x_fit)
    b1g = predict_b1g(fit_b1g, x_fit, groups)
    se_scaled = np.exp(fit_b1.ell_star) * se_fit
    return {
        "b1": reindex_genes(b1, fit_genes, main_genes),
        "b1g": reindex_genes(b1g, fit_genes, main_genes),
        "se_scaled": reindex_genes(se_scaled, fit_genes, main_genes),
    }


def distance_layer(window_means: np.ndarray, s_s: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Compute the signed standardized distance to the fitted window range.

    Parameters
    ----------
    window_means : ndarray
        Source training windows by main-layer genes.
    s_s : ndarray
        Source window sample SD by main-layer gene.
    x : ndarray
        Source node values by main-layer gene.

    Returns
    -------
    ndarray
        Signed distances with zero inside the range and NaN at missing values.

    Raises
    ------
    None

    Notes
    -----
    Step 2 spec r5 §3 uses the Phase 1 scale stabilizer for this diagnostic.
    """
    clipped = np.clip(x, window_means.min(axis=0), window_means.max(axis=0))
    return (x - clipped) / (s_s + SCALE_EPS)


def _support_counts(
    nodes: pd.DataFrame, membership: pd.DataFrame, applies: pd.Series, prefix: str
) -> dict[str, pd.Series]:
    flags = ("in_window", "fitted")
    counts = membership.groupby("node_id")[list(flags)].sum()
    return {
        f"{prefix}{name}_libraries": nodes["node_id"]
        .map(counts[flag])
        .fillna(0)
        .astype("Int64")
        .where(applies)
        for flag, name in zip(flags, ("window", "fitted"), strict=True)
    }


def support_columns(
    nodes: pd.DataFrame,
    membership: Mapping[str, pd.DataFrame],
    windows: pd.DataFrame,
    fit_b1g: B1gFit,
    segment: str,
) -> pd.DataFrame:
    """Describe the segment's training support on applicable nodes.

    Parameters
    ----------
    nodes : DataFrame
        Own nodes from both datasets.
    membership : mapping of str to DataFrame
        Library membership and node ids on available sides.
    windows : DataFrame
        Segment windows used in the fit.
    fit_b1g : B1gFit
        Window groups and fitted group terms.
    segment : str
        Segment identifier, cl or tc.

    Returns
    -------
    DataFrame
        Nullable integer counts and boolean flags on the node index.

    Raises
    ------
    None

    Notes
    -----
    Step 2 spec r5 §3 distinguishes group support from a fitted term.
    Part A §4.4 passes the windows separately to supply the stage and cell labels.
    """
    config = SEGMENTS[segment]
    source = nodes["dataset"].eq(config["source"])
    columns = _support_counts(nodes, membership["a"], source, f"{segment}_n_")
    groups = nodes["b1g_group"]
    columns[f"{segment}_founder_in_fit"] = (
        groups.isin(fit_b1g.groups).astype("boolean").where(source)
    )
    columns[f"{segment}_b1g_term_fitted"] = (
        groups.isin(fit_b1g.group_star).astype("boolean").where(source)
    )
    if segment == "cl":
        prefixes = {
            cell[:4]
            for label in windows["cells"]
            for cell in label.split("|")
            if cell.startswith("AB") and len(cell) >= 4
        }
        subclades = nodes["label_set"].map(
            lambda label: all(member[:4] in prefixes for member in parse_label_set(label))
        )
        columns["cl_ab_subclade_in_fit"] = subclades.astype("boolean").where(
            source & nodes["founder"].eq("AB")
        )
    stages = nodes["stage"]
    columns[f"{segment}_stage_without_window"] = (
        (~stages.isin(windows["stage_a"]))
        .astype("boolean")
        .where(source & stages.isin(config["fill_stages"]))
    )
    if segment == "tc":
        columns["tc_early_excess"] = (
            stages.isin(("1-cell", "2-cell")).astype("boolean").where(source)
        )
        target = nodes["dataset"].eq(config["target"])
        columns.update(_support_counts(nodes, membership["b"], target, "tc_n_target_"))
    return pd.DataFrame(columns, index=nodes.index)


def _advance(frontier: Counter[str], neighbors: Callable[[str], Iterable[str]]) -> Counter[str]:
    next_frontier: Counter[str] = Counter()
    for cell, count in frontier.items():
        for neighbor in neighbors(cell):
            next_frontier[neighbor] += count
    return next_frontier


def _relation_hits(
    frontier: Counter[str], target_members: Mapping[str, frozenset[str]]
) -> dict[str, int]:
    return {
        label: count
        for label, members in target_members.items()
        if (count := sum(frontier[member] for member in members))
    }


def _nearest_relations(
    frontier: Counter[str],
    neighbors: Callable[[str], Iterable[str]],
    target_members: Mapping[str, frozenset[str]],
    max_depth: int,
) -> list[tuple[str, int, int]]:
    for depth in range(2, max_depth + 1):
        if not frontier:
            break
        frontier = _advance(frontier, neighbors)
        hits = _relation_hits(frontier, target_members)
        if hits:
            return [(label, depth, count) for label, count in hits.items()]
    return []


def relations(
    sources: Iterable[str],
    targets: pd.DataFrame,
    parents: Mapping[str, str],
    source_dataset: str,
    target_dataset: str,
    pooled: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Relate source label sets to one target collection.

    Parameters
    ----------
    sources : iterable of str
        Source label sets from one dataset.
    targets : DataFrame
        Target nodes with label sets and, for Large, cell counts and bin starts.
    parents : mapping of str to str
        Ontology parents, with an empty string for a root.
    source_dataset, target_dataset : str
        Names included in each relation's key.
    pooled : set of str
        Source label sets representing pooled-pair nodes.

    Returns
    -------
    tuple of DataFrame
        Ordered relation rows and per-source intermediate and no-relation flags.

    Raises
    ------
    None

    Notes
    -----
    Step 2 spec r5 §3 chooses one nearest generation per direction across the
    target collection. Each frontier counts witnesses separately for each source member.
    """
    children: dict[str, list[str]] = defaultdict(list)
    for cell, parent in parents.items():
        if parent:
            children[parent].append(cell)

    def down(cell: str) -> Iterable[str]:
        return children.get(cell, ())

    def up(cell: str) -> Iterable[str]:
        parent = parents.get(cell, "")
        return (parent,) if parent else ()

    target_members = {}
    target_nodes = {}
    for label, nodes in targets.groupby("label_set", sort=True):
        target_members[label] = parse_label_set(label)
        ids = "|".join(sorted(nodes["node_id"]))
        modal = ""
        if target_dataset == "large":
            modal = nodes.sort_values(["n_cells", "bin_start"], ascending=[False, True])[
                "node_id"
            ].iloc[0]
        target_nodes[label] = (ids, modal)

    rows, flags = [], []
    for label in sorted(set(sources)):
        members = parse_label_set(label)
        pooled_equal = label in pooled and label in target_members
        comparable = {
            target: cells
            for target, cells in target_members.items()
            if not (pooled_equal and label == target)
        }
        hits_by_type: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
        has_set_relation = pooled_equal
        for target, cells in comparable.items():
            shared = members & cells
            if not shared:
                continue
            has_set_relation = True
            if members == cells:
                relation = "equal"
            elif members < cells:
                relation = "contained_in"
            elif members > cells:
                relation = "contains"
            else:
                relation = "overlaps"
            hits_by_type[relation].append((target, 0, len(shared)))

        direction_present = []
        for neighbors, direct, distant in (
            (down, "parent_of", "ancestor_of"),
            (up, "child_of", "descendant_of"),
        ):
            frontier = _advance(Counter(members), neighbors)
            hits = _relation_hits(frontier, comparable)
            hits_by_type[direct] = [(target, 1, count) for target, count in hits.items()]
            if not has_set_relation and not hits:
                hits_by_type[distant] = _nearest_relations(
                    frontier, neighbors, comparable, len(parents)
                )
            direction_present.append(bool(hits_by_type[direct] or hits_by_type[distant]))
        flags.append(
            (
                label,
                not has_set_relation and all(direction_present),
                not has_set_relation and not any(direction_present),
            )
        )
        for relation in RELATION_TYPES:
            for target, generations, count in sorted(hits_by_type[relation]):
                rows.append(
                    (
                        source_dataset,
                        label,
                        target_dataset,
                        target,
                        relation,
                        generations,
                        count,
                        *target_nodes[target],
                    )
                )
    row_columns = [*RELATION_KEY, "generations", "n_witnesses", "target_nodes", "target_modal_node"]
    return (
        pd.DataFrame(rows, columns=row_columns).astype(
            {"generations": "int64", "n_witnesses": "int64"}
        ),
        pd.DataFrame(flags, columns=["source_label_set", "intermediate", "no_relation"]).astype(
            {"intermediate": bool, "no_relation": bool}
        ),
    )


def gene_routes(
    gene_groups: pd.DataFrame,
    noise_ceiling: pd.DataFrame,
    var_names: Mapping[str, pd.Series],
    late_rules: pd.DataFrame,
) -> pd.DataFrame:
    """Assign gene routes and fit membership over the union of dataset genes.

    Parameters
    ----------
    gene_groups : DataFrame
        Gene-level fit, estimation and late-gene metadata.
    noise_ceiling : DataFrame
        Frozen counts of windows with expression.
    var_names : mapping of str to Series
        One series of public names indexed by WBGene per dataset.
    late_rules : DataFrame
        WBGene and frozen late-gene stratum.

    Returns
    -------
    DataFrame
        Public names, flags, routes and late-rule status in WBGene order.

    Raises
    ------
    DataContractError
        If public names conflict or are missing, a group gene is absent from
        every var, or a required noise-ceiling row is missing.

    Notes
    -----
    Step 2 spec r5 §3 pins precedence of the six tc routing predicates.
    """
    names_by_gene: dict[str, set[str]] = defaultdict(set)
    for names in var_names.values():
        for gene, name in names.items():
            public = names_by_gene[gene]
            if not _empty_text(name):
                public.add(name)
    genes = sorted(names_by_gene)
    public_names = []
    for gene in genes:
        names = names_by_gene[gene]
        if len(names) != 1:
            raise DataContractError(f"ws290_name is missing or differs for {gene}")
        public_names.append(next(iter(names)))
    missing = sorted(set(gene_groups["wbgene"]) - names_by_gene.keys())
    if missing:
        raise DataContractError(f"absent from every var: {missing}")
    groups = gene_groups.set_index("wbgene").reindex(genes)
    in_cl, in_tc, fit_cl, fit_tc, no_anchor, late_tc = (
        _flag(groups[column])
        for column in (
            "in_cl",
            "in_tc",
            "expressed_cl",
            "expressed_tc",
            "no_tc_primary_anchor",
            "late_tc",
        )
    )
    in_main_tc = fit_tc & ~no_anchor
    held_out = (
        groups["eval_reason"].astype(str).str.contains("held_out", na=False).to_numpy(dtype=bool)
    )
    candidate = noise_ceiling.loc[
        noise_ceiling["segment"].eq("cl") & noise_ceiling["anchor_set"].eq("candidate")
    ].set_index(["wbgene", "dataset"])["n_windows_on"]
    cl_genes = np.asarray(genes, dtype=str)[fit_cl]
    counts = (
        pd.to_numeric(
            candidate.reindex(pd.MultiIndex.from_product([cl_genes, ["cole", "large"]])),
            errors="coerce",
        )
        .to_numpy(float)
        .reshape(-1, 2)
    )
    missing_counts = ~np.isfinite(counts).all(axis=1)
    if missing_counts.any():
        raise DataContractError(
            f"no cl candidate noise-ceiling row for {cl_genes[missing_counts][0]}"
        )
    silent = np.zeros(len(genes), dtype=bool)
    silent[fit_cl] = (counts[:, 0] == 0) & (counts[:, 1] == 0)

    cl_without_anchor = fit_cl & no_anchor
    route_tc = np.select(
        [
            in_main_tc,
            cl_without_anchor & late_tc,
            cl_without_anchor & in_tc,
            cl_without_anchor,
            fit_cl & in_tc,
            fit_cl,
        ],
        ["own_fit", "bracket_rule", "borrowed_rule", "no_tintori", "gap", "no_tintori"],
        default="no_map",
    )
    strata = late_rules.set_index("wbgene")["stratum"]
    return pd.DataFrame(
        {
            "wbgene": genes,
            "public_name": public_names,
            "in_cl": in_cl,
            "in_tc": in_tc,
            "fit_cl": fit_cl,
            "fit_tc": fit_tc,
            "in_main_cl": fit_cl,
            "in_main_tc": in_main_tc,
            "estimation_cl": groups["group_cl"]
            .eq("estimation")
            .to_numpy(dtype=bool, na_value=False),
            "estimation_tc": groups["group_tc"]
            .eq("estimation")
            .to_numpy(dtype=bool, na_value=False),
            "evaluation_cl": groups["group_cl"]
            .eq("evaluation")
            .to_numpy(dtype=bool, na_value=False),
            "evaluation_tc": groups["group_tc"]
            .eq("evaluation")
            .to_numpy(dtype=bool, na_value=False),
            "held_out_cl": held_out & fit_cl,
            "held_out_tc": held_out & fit_tc,
            "cl_fit_windows_silent": silent,
            "route_cl": np.where(fit_cl, "own_fit", "no_map"),
            "route_tc": route_tc,
            "late_stratum": [strata.get(gene) for gene in genes],
            "late_rule_status": np.where(
                np.isin(route_tc, ["bracket_rule", "borrowed_rule"]), "not_applied", None
            ).tolist(),
        }
    )


def within_file_tolerance(
    parsed: float | np.ndarray, value: float | np.ndarray
) -> np.bool_ | np.ndarray:
    """Compare a parsed TSV float against its full-precision reference.

    Parameters
    ----------
    parsed, value : float or ndarray
        Parsed and reference values, broadcast element-wise.

    Returns
    -------
    bool or ndarray
        Whether each parsed value is within its reference tolerance.

    Raises
    ------
    None

    Notes
    -----
    Step 2 spec r5 §8 gives the mixed absolute and relative TSV tolerance.
    """
    parsed, value = np.asarray(parsed), np.asarray(value)
    return np.abs(parsed - value) <= FILE_TOLERANCE * np.maximum(1, np.abs(value))


def shrinkage_identity_holds(
    gamma_hat: float | Sequence[float] | np.ndarray,
    v: float | Sequence[float] | np.ndarray,
    gamma_bar: float | Sequence[float] | np.ndarray,
    tau2: float | Sequence[float] | np.ndarray,
    gamma_star: float | Sequence[float] | np.ndarray,
) -> np.bool_ | np.ndarray:
    """Check the shrinkage identity on values parsed from a TSV.

    Parameters
    ----------
    gamma_hat, v : float or array-like
        Estimates and sampling variances.
    gamma_bar, tau2 : float or array-like
        Prior means and variances.
    gamma_star : float or array-like
        Parsed shrunk estimates.

    Returns
    -------
    bool or ndarray
        Whether each shrunk estimate satisfies the propagated tolerance.

    Raises
    ------
    None

    Notes
    -----
    Step 2 spec r5 §8 scales the tolerance by the two input shifts so it
    remains valid when they nearly cancel.
    """
    gamma_hat, v, gamma_bar, tau2, gamma_star = np.broadcast_arrays(
        *[np.asarray(values, dtype=float) for values in (gamma_hat, v, gamma_bar, tau2, gamma_star)]
    )
    recomputed = np.asarray(
        [
            _shrink(np.array([estimate]), np.array([variance]), float(prior), float(prior_var))[0]
            for estimate, variance, prior, prior_var in zip(
                gamma_hat.flat, v.flat, gamma_bar.flat, tau2.flat, strict=True
            )
        ]
    ).reshape(gamma_hat.shape)
    scale = np.maximum(1, np.maximum(np.abs(gamma_hat), np.abs(gamma_bar)))
    return np.abs(recomputed - gamma_star) <= SHRINK_TOLERANCE * scale


def _parse(values: pd.Series, name: str) -> np.ndarray:
    try:
        parsed = np.asarray([float(value) for value in values])
    except (TypeError, ValueError) as error:
        raise DataContractError(f"check 10.{name}: a {name} value is not a number") from error
    if not np.isfinite(parsed).all():
        raise DataContractError(f"check 10.{name}: a {name} value is not finite")
    return parsed


def late_rules_check(
    late_rules: pd.DataFrame,
    fit_cl: B1Fit,
    fit_tc: B1Fit,
    inputs_cl: _FitInputs,
    inputs_tc: _FitInputs,
    gene_groups: pd.DataFrame,
) -> dict[str, int | float]:
    """Verify the frozen late-gene table against independent segment refits.

    Parameters
    ----------
    late_rules : DataFrame
        Frozen late rules read as text, including literal empty fields.
    fit_cl, fit_tc : B1Fit
        Independently fitted segment maps.
    inputs_cl, inputs_tc : dict
        Matching fit inputs with ordered genes and estimation flags.
    gene_groups : DataFrame
        Gene-group flags used for strata and donor selection.

    Returns
    -------
    dict
        Overlap gene count and maximum absolute difference in the diagnostic.

    Raises
    ------
    DataContractError
        If a check-10 condition fails or there is no overlap for the diagnostic.

    Notes
    -----
    Step 2 spec r5 §8 assigns deciles using full-precision Cole levels and
    compares copies of the same written value as text.
    """
    if late_rules["wbgene"].duplicated().any():
        raise DataContractError("check 10.unique: late-rule wbgene repeats")
    groups = gene_groups.set_index("wbgene")
    no_anchor = _flag(groups["no_tc_primary_anchor"])
    cl_without_anchor = _flag(groups["expressed_cl"]) & no_anchor
    expected_strata = dict(
        zip(
            groups.index[cl_without_anchor],
            np.select(
                [
                    _flag(groups["late_tc"])[cl_without_anchor],
                    _flag(groups["in_tc"])[cl_without_anchor],
                ],
                ["late_tc", "borrowed"],
                default="outside_tc_universe",
            ),
            strict=True,
        )
    )
    if late_rules.set_index("wbgene")["stratum"].to_dict() != expected_strata:
        raise DataContractError("check 10.strata: late-rule strata differ from gene groups")
    cl_levels = pd.Series(fit_cl.m_s, index=inputs_cl["genes"])
    levels = cl_levels.reindex(late_rules["wbgene"]).to_numpy(float)
    if not within_file_tolerance(_parse(late_rules["level"], "level"), levels).all():
        raise DataContractError("check 10.level: levels differ from the cl refit")

    excluded = late_rules["stratum"].eq("outside_tc_universe")
    mapped = late_rules.loc[~excluded]
    tc_levels = cl_levels.reindex(inputs_tc["genes"]).to_numpy(float)
    keep = np.isfinite(tc_levels)
    anchored = ~_flag(groups.reindex(inputs_tc["genes"])["no_tc_primary_anchor"])
    donors = inputs_tc["estimation_mask"] & anchored
    priors = decile_priors(
        tc_levels[keep],
        fit_tc.gamma_hat[keep],
        fit_tc.ell_hat[keep],
        donors[keep],
        target_levels=levels[~excluded.to_numpy()],
    )
    if not np.array_equal(_parse(mapped["decile"], "decile"), priors.deciles):
        raise DataContractError("check 10.decile: mapped deciles differ from the refit")
    for field, refit in (("gamma_bar", priors.gamma_bar), ("ell_bar", priors.ell_bar)):
        if not within_file_tolerance(_parse(mapped[field], field), refit[priors.deciles - 1]).all():
            raise DataContractError(f"check 10.{field}: mapped prior differs from the refit")

    borrowed = late_rules.loc[late_rules["stratum"].eq("borrowed")]
    late = late_rules.loc[late_rules["stratum"].eq("late_tc")]
    bracket_columns = ["gamma_hat_br", "v_br", "gamma_star_br", "tau2_br"]
    if not borrowed["offset"].eq(borrowed["gamma_bar"]).all():
        raise DataContractError("check 10.borrowed_offset: offset differs from gamma_bar")
    if not borrowed[bracket_columns].eq("").to_numpy().all():
        raise DataContractError("check 10.borrowed_bracket: bracket fields must be empty")
    if not late["offset"].eq(late["gamma_star_br"]).all():
        raise DataContractError("check 10.late_offset: offset differs from gamma_star_br")
    if not shrinkage_identity_holds(
        *[
            _parse(late[field], "shrinkage")
            for field in ("gamma_hat_br", "v_br", "gamma_bar", "tau2_br", "gamma_star_br")
        ]
    ).all():
        raise DataContractError("check 10.shrinkage: bracket shift violates the shrinkage identity")
    if not late_rules.loc[excluded, list(LATE_MAP_COLUMNS)].eq("").to_numpy().all():
        raise DataContractError("check 10.excluded: excluded rows must have empty map fields")

    tc_means = pd.Series(fit_tc.m_s, index=inputs_tc["genes"])
    overlap = late.loc[late["wbgene"].isin(tc_means.index)]
    if overlap.empty:
        raise DataContractError("check 10.diagnostic: no late rule overlaps the tc fit genes")
    difference = (
        _parse(overlap["m_s"], "diagnostic") - tc_means.reindex(overlap["wbgene"]).to_numpy()
    )
    return {
        "n_overlap_genes": len(overlap),
        "max_abs_m_s_difference": float(np.abs(difference).max()),
    }
