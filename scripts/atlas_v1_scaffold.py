"""Build and verify the Large-only atlas v1 scaffold."""

from __future__ import annotations

import csv
import os
from collections import Counter
from collections.abc import Callable, Iterable
from io import StringIO
from itertools import islice, pairwise, zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata
import numpy as np
import pandas as pd

from lgi import atlas
from lgi.anchors import observations
from lgi.atlas import ATLAS_BIN, ATLAS_T_MAX
from lgi.errors import DataContractError
from lgi.labels import parse_label_set
from lgi.paths import DERIVED_DIR, RUNS_DIR
from lgi.provenance import git_state, sha256_file, start_run
from lgi.pseudobulk import CP_SCALE, log_cp10k
from lgi.tables import write_tsv

NODE_FILE = "large_scaffold.h5ad"
REPLICATE_FILE = "large_scaffold_replicates.h5ad"
ONTOLOGY_COLUMNS = ["name", "parent", "clade", "generation_within_clade"]
SCALE_COLUMNS = (
    "node_id",
    "tier",
    "n_cells",
    "min_cells_per_batch",
    "median_counts",
    "median_pooled_counts",
    *(
        f"{prefix}_{stat}"
        for prefix in ("sf", "cm")
        for stat in ("n_genes", "median_diff", "q10_diff", "q90_diff", "pearson")
    ),
)
TABLE_COLUMNS = {
    "cell_assignment.tsv": ("obs_id", "label_kind", "status", "node_id"),
    "nodes.tsv": atlas.NODE_COLUMNS,
    "node_batches.tsv": atlas.BATCH_COLUMNS,
    "persistence_edges.tsv": atlas.EDGE_COLUMNS,
    "division_links.tsv": atlas.LINK_COLUMNS,
    "division_witnesses.tsv": atlas.WITNESS_COLUMNS,
    "label_overlaps.tsv": atlas.OVERLAP_COLUMNS,
    "scale_comparison.tsv": SCALE_COLUMNS,
    "summary.tsv": atlas.SUMMARY_COLUMNS,
}
OUTPUT_FILES = (*TABLE_COLUMNS, NODE_FILE, REPLICATE_FILE)
ATLAS_KEYS = {
    "schema",
    "kind",
    "width",
    "t_max",
    "tier_a_min_batches",
    "tier_a_min_cells",
    "cp_scale",
    "scale",
    "sha256_large_h5ad",
    "sha256_sulston_cells",
    "git_commit",
}
ABS_TOL = 1e-12  # Atlas v1 step 1 spec §8.


def production_arguments(width: float) -> dict[str, object]:
    """Return the pinned arguments for the approved production configuration.

    Parameters
    ----------
    width : float
        Requested atlas bin width.

    Returns
    -------
    dict
        Input and output paths, pinned input hashes and expected counts.

    Raises
    ------
    DataContractError
        If the width has no production count table.

    Notes
    -----
    Atlas v1 step 1 spec §§4 and 8 pin the inputs and count table.
    """
    if width != 50.0:
        raise DataContractError(f"no production table for this width: {width}")
    return {
        "large_path": DERIVED_DIR / "h5ad/large.h5ad",
        "ontology_path": DERIVED_DIR / "ontology/sulston_cells.tsv",
        "output_dir": DERIVED_DIR / "atlas_v1_w50",
        "runs_dir": RUNS_DIR,
        "expected_sha256": {
            "large_h5ad": "78417763d90549789c6698bafbe57155e7ddf64e197af46d09ec71e0f7d65926",
            "sulston_cells": "c37bcaee99cad0dfa3c9d498ae248950ebd5f8f9168a4f7faf3826074b7d236a",
        },
        "expected_counts": {
            "source_rows": 106388,
            "not_candidate": 71126,
            "candidates": 35262,
            "selected": 25612,
            "not_lineage": 8703,
            "time_not_finite": 0,
            "time_not_positive": 0,
            "time_above_max": 947,
            "genes": 19984,
            "nodes": 1023,
            "tier_a": 543,
            "tier_b": 303,
            "tier_c": 177,
            "replicates": 3456,
            "one_cell_replicates": 1046,
            "persistence_edges": 698,
            "persistence_edges_skipping": 14,
            "division_links": 310,
            "witness_rows": 597,
            "links_incomplete": 4,
            "modal_shift_negative": 0,
            "modal_shift_zero": 75,
            "modal_shift_positive": 235,
            "design_shift_negative": 229,
            "design_shift_zero": 77,
            "design_shift_positive": 4,
            "parent_seen_true": 297,
            "parent_seen_false": 13,
            "overlap_pairs": 12,
        },
    }


def _write_tables(stage_dir: Path, tables: dict[str, pd.DataFrame]) -> None:
    for name, frame in tables.items():
        write_tsv(frame, stage_dir / name)


def _write_h5ad(path: Path, adata: anndata.AnnData) -> None:
    adata.write_h5ad(path, compression="gzip")


def _check(ok: bool, condition: str, detail: str | Callable[[], str]) -> None:
    if not ok:
        raise DataContractError(f"check {condition}: {detail() if callable(detail) else detail}")


def _first(rows: Iterable) -> list:
    return list(islice(rows, 5))


def _differences(ids: Iterable, actual: Iterable, expected: Iterable) -> list[tuple]:
    return _first(
        (key, found, wanted)
        for key, found, wanted in zip(ids, actual, expected, strict=True)
        if found != wanted
    )


def _key_differences(actual: dict, expected: Iterable) -> list[tuple]:
    wanted = set(expected)
    keys = sorted(actual.keys() ^ wanted)
    return _first((actual.get(key, key), key in actual, key in wanted) for key in keys)


def _duplicates(keys: list, ids: Iterable) -> list[tuple]:
    counts = Counter(keys)
    return _first(
        (row_id, key, counts[key], 1)
        for key, row_id in zip(keys, ids, strict=True)
        if counts[key] > 1
    )


def _roster_detail(assignment_ids: pd.Series, source_ids: pd.Index) -> str:
    counts = Counter(assignment_ids)
    source = set(source_ids)
    bad_ids = sorted(counts.keys() ^ source | {key for key, value in counts.items() if value > 1})
    detail = [(key, counts[key], int(key in source)) for key in bad_ids[:5]]
    return (
        f"cell_assignment.tsv obs_id roster has {len(assignment_ids)} rows, "
        f"source obs has {len(source_ids)}; (obs_id, staged count, source count): {detail}"
    )


def _membership_count_detail(
    frame: pd.DataFrame, keys: Iterable, ids: pd.Series, counts: Counter, name: str, total: int
) -> str:
    actual = frame["n_cells"]
    bad = _differences(ids, actual, map(counts.__getitem__, keys))
    return (
        f"{name} n_cells total {actual.sum()}, expected {total} selected in cell_assignment.tsv; "
        f"(row ID, n_cells, assigned): {bad}"
    )


def _counts(tables: dict[str, pd.DataFrame], genes: int) -> dict[str, int]:
    assignment = tables["cell_assignment.tsv"]
    nodes, batches = tables["nodes.tsv"], tables["node_batches.tsv"]
    edges, links = tables["persistence_edges.tsv"], tables["division_links.tsv"]
    statuses, tiers = Counter(assignment["status"]), Counter(nodes["tier"])
    return {
        "source_rows": len(assignment),
        "candidates": len(assignment) - statuses["not_candidate"],
        **{status: statuses[status] for status in atlas.SELECTION_STATUSES},
        "genes": genes,
        "nodes": len(nodes),
        **{f"tier_{tier.lower()}": tiers[tier] for tier in "ABC"},
        "replicates": len(batches),
        "one_cell_replicates": int((batches["n_cells"] == 1).sum()),
        "persistence_edges": len(edges),
        "persistence_edges_skipping": int((edges["bins_skipped"] > 0).sum()),
        "division_links": len(links),
        "witness_rows": len(tables["division_witnesses.tsv"]),
        "links_incomplete": int((~links["complete"]).sum()),
        **{
            f"{end}_shift_{name}": int((np.sign(links[f"{end}_bin_shift"]) == sign).sum())
            for end in ("modal", "design")
            for name, sign in (("negative", -1), ("zero", 0), ("positive", 1))
        },
        "parent_seen_true": int(links["parent_seen_by_child_first_bin"].sum()),
        "parent_seen_false": int((~links["parent_seen_by_child_first_bin"]).sum()),
        "overlap_pairs": len(tables["label_overlaps.tsv"]),
    }


def _output_var(source: pd.DataFrame) -> pd.DataFrame:
    var = source.copy()
    var.index = var.index.astype(object)
    for name in var.select_dtypes(include=["object", "str"]).columns:
        var[name] = var[name].astype("category")
    return var


def _atlas_adata(
    arrays: dict[str, np.ndarray],
    metadata: pd.DataFrame,
    index: str,
    var: pd.DataFrame,
    uns: dict[str, str | float | int],
) -> anndata.AnnData:
    obs = metadata.set_index(index)
    obs.index = obs.index.astype(object)
    for name in obs.select_dtypes(include=["object", "str"]).columns:
        obs[name] = obs[name].astype("category")
    return anndata.AnnData(
        X=arrays["X"],
        obs=obs,
        var=var,
        uns={"atlas": uns},
        layers={name: values for name, values in arrays.items() if name != "X"},
    )


def _dense_rows(adata: anndata.AnnData, positions: np.ndarray) -> np.ndarray:
    rows = adata.X[positions]
    return rows.toarray() if hasattr(rows, "toarray") else np.asarray(rows)


def _write_stage(
    stage: Path,
    adata: anndata.AnnData,
    ontology: pd.DataFrame,
    hashes: dict[str, str],
    expected_counts: dict[str, int],
) -> None:
    candidates = observations(adata.obs)
    assignment = atlas.select_cells(adata.obs, candidates, ATLAS_T_MAX)
    n_counts = adata.obs["n_counts"]
    selected = candidates.loc[
        candidates["obs_id"].isin(assignment.loc[assignment["status"] == "selected", "obs_id"])
    ]
    nodes, batches, cells = atlas.node_table(selected, n_counts, ontology, ATLAS_BIN, ATLAS_T_MAX)
    assignment["node_id"] = (
        assignment["obs_id"].map(cells.set_index("obs_id")["node_id"]).fillna("")
    )
    parents = dict(zip(ontology["name"], ontology["parent"], strict=True))
    links = atlas.division_links(nodes["label_set"], parents)
    division, witnesses = atlas.division_link_ends(nodes, links, ATLAS_BIN)
    tables = {
        "cell_assignment.tsv": assignment,
        "nodes.tsv": nodes,
        "node_batches.tsv": batches,
        "persistence_edges.tsv": atlas.persistence_edges(nodes, ATLAS_BIN),
        "division_links.tsv": division,
        "division_witnesses.tsv": witnesses,
        "label_overlaps.tsv": atlas.label_overlaps(nodes["label_set"]),
        "summary.tsv": atlas.summary_table(nodes, batches),
    }
    actual = _counts(tables, adata.n_vars)
    for key, count in actual.items():
        expected = expected_counts.get(key)
        _check(
            count == expected,
            f"1.{key}",
            f"{stage.name} {key} count from {adata.filename}: found {count}, expected {expected}",
        )

    replicates = {
        name: np.empty((len(batches), adata.n_vars), dtype=np.float64)
        for name in ("X", "sum_first", "cell_sum")
    }
    values = {
        name: np.empty((len(nodes), adata.n_vars), dtype=np.float64)
        for name in ("X", "se", "sum_first", "cell_mean")
    }
    cells_detected = np.zeros(adata.n_vars, dtype=np.int64)
    nodes_detected = np.zeros(adata.n_vars, dtype=np.int64)
    cells_by_node = cells.groupby("node_id", sort=False)
    batches_by_node = batches.groupby("node_id", sort=False)
    comparisons = []
    bad = []
    for i, node in enumerate(nodes.itertuples(index=False)):
        group = cells_by_node.get_group(node.node_id)
        node_batches = batches_by_node.get_group(node.node_id)
        ids = group["obs_id"].to_numpy()
        positions = adata.obs_names.get_indexer(ids)
        order = np.argsort(positions)
        counts = _dense_rows(adata, positions[order])
        ids = ids[order]
        batch_of_cell = group["batch"].to_numpy()[order]
        expected = n_counts.loc[ids].to_numpy()
        actual_totals = counts.sum(axis=1, dtype=np.int64)
        mismatches = np.flatnonzero(actual_totals != expected)
        if len(mismatches):
            bad.extend((ids[j], int(actual_totals[j]), int(expected[j])) for j in mismatches)
            continue
        rep = atlas.replicate_arrays(counts, batch_of_cell)
        for layer, key in (("X", "m"), ("sum_first", "s"), ("cell_sum", "cell_sum")):
            replicates[layer][node_batches.index] = rep[key]
        summary = atlas.node_arrays(rep["m"], rep["cell_sum"], rep["n_cells"], rep["s"])
        for layer, key in (
            ("X", "value"),
            ("se", "se"),
            ("sum_first", "sum_first"),
            ("cell_mean", "cell_mean"),
        ):
            values[layer][i] = summary[key]
        cell_support, node_support = atlas.gene_support(counts)
        cells_detected += cell_support
        nodes_detected += node_support
        comparison = [
            node.node_id,
            node.tier,
            node.n_cells,
            node.min_cells_per_batch,
            node.median_counts,
            node_batches["sum_counts"].median(),
        ]
        for layer in ("sum_first", "cell_mean"):
            stats = atlas.scale_comparison(
                summary["value"], summary[layer], atlas.SCALE_COMPARISON_MIN
            )
            comparison.extend(stats.values())
        comparisons.append(comparison)
    _check(
        not bad,
        "4.1",
        lambda: (
            f"{len(bad)} of {len(cells)} cells: row sum of X differs from n_counts; "
            f"first (obs_id, row sum, n_counts): {bad[:10]} in {adata.filename}"
        ),
    )
    stage.mkdir()
    tables["scale_comparison.tsv"] = pd.DataFrame(comparisons, columns=SCALE_COLUMNS).astype(
        {"sf_n_genes": "int64", "cm_n_genes": "int64"},
    )
    var = _output_var(adata.var)
    node_var = var.assign(n_cells_detected=cells_detected, n_nodes_detected=nodes_detected)
    uns = {
        "schema": "lgi-node-table-1",
        "width": ATLAS_BIN,
        "t_max": ATLAS_T_MAX,
        "tier_a_min_batches": atlas.TIER_A_MIN_BATCHES,
        "tier_a_min_cells": atlas.TIER_A_MIN_CELLS,
        "cp_scale": CP_SCALE,
        "scale": "log1p_cp10k",
        "sha256_large_h5ad": hashes["large_h5ad"],
        "sha256_sulston_cells": hashes["sulston_cells"],
        "git_commit": git_state()[0] or "",
    }
    _write_tables(stage, {name: tables[name] for name in TABLE_COLUMNS})
    _write_h5ad(
        stage / REPLICATE_FILE,
        _atlas_adata(
            replicates,
            batches,
            "replicate_id",
            var,
            {**uns, "kind": "replicate"},
        ),
    )
    _write_h5ad(
        stage / NODE_FILE,
        _atlas_adata(
            values,
            nodes,
            "node_id",
            node_var,
            {**uns, "kind": "node"},
        ),
    )


def _read_tables(folder: Path) -> dict[str, pd.DataFrame]:
    frames = {}
    for name, columns in TABLE_COLUMNS.items():
        expected = list(columns)
        try:
            frame = pd.read_csv(folder / name, sep="\t", dtype=str, keep_default_na=False)
        except pd.errors.EmptyDataError as error:
            raise DataContractError(
                f"check 0.1: {name} columns: found [], expected {expected}"
            ) from error
        found = list(frame.columns)
        _check(found == expected, "0.1", f"{name} columns: found {found}, expected {expected}")
        for column in columns:
            if column in atlas.BOOL_COLUMNS:
                frame[column] = frame[column].map({"true": True, "false": False}).astype("boolean")
            elif column in atlas.INT_COLUMNS or column.endswith("_n_genes"):
                frame[column] = frame[column].astype("int64")
            elif (
                column in atlas.FLOAT_COLUMNS
                or column == "median_pooled_counts"
                or (column.startswith(("sf_", "cm_")))
            ):
                frame[column] = frame[column].replace("", np.nan).astype("float64")
        frames[name] = frame
    return frames


def _check_membership(
    assignment: pd.DataFrame,
    nodes: pd.DataFrame,
    batches: pd.DataFrame,
    source: pd.DataFrame,
) -> None:
    assignment_ids = assignment["obs_id"]
    source_ids = source.index.astype(str)
    _check(
        assignment_ids.is_unique and sorted(assignment_ids) == sorted(source_ids),
        "2.9",
        lambda: _roster_detail(assignment_ids, source_ids),
    )
    columns = ("label_kind", "status")
    staged = assignment.sort_values("obs_id")
    expected = atlas.select_cells(source, observations(source), ATLAS_T_MAX)
    staged_labels = _rows(staged, columns)
    expected_labels = _rows(expected, columns)
    _check(
        staged_labels == expected_labels,
        "2.10",
        lambda: (
            f"cell_assignment.tsv {columns} differ from source obs; "
            "(obs_id, staged, expected): "
            f"{_differences(staged['obs_id'], staged_labels, expected_labels)}"
        ),
    )
    selected = assignment["status"] == "selected"
    total = selected.sum()
    _check(
        nodes["n_cells"].sum() == total,
        "2.1",
        lambda: _membership_count_detail(
            nodes,
            nodes["node_id"],
            nodes["node_id"],
            Counter(assignment.loc[selected, "node_id"]),
            "nodes.tsv",
            total,
        ),
    )
    _check(
        batches["n_cells"].sum() == total,
        "2.2",
        lambda: _membership_count_detail(
            batches,
            _rows(batches, ("node_id", "batch")),
            batches["replicate_id"],
            Counter(
                zip(
                    assignment.loc[selected, "node_id"],
                    source.loc[assignment.loc[selected, "obs_id"], "batch"],
                    strict=True,
                )
            ),
            "node_batches.tsv",
            total,
        ),
    )
    excluded_with_node = ~selected & (assignment["node_id"] != "")
    _check(
        not excluded_with_node.any(),
        "2.3",
        lambda: (
            "cell_assignment.tsv excluded cells must have node_id ''; (obs_id, node_id): "
            f"{_rows(assignment.loc[excluded_with_node].head(5), ('obs_id', 'node_id'))}"
        ),
    )
    chosen = assignment.loc[selected]
    _check(
        (chosen["node_id"] != "").all(),
        "2.4",
        lambda: (
            "cell_assignment.tsv selected cells must have a node_id, found '' for obs_id: "
            f"{chosen.loc[chosen['node_id'] == '', 'obs_id'].head(5).tolist()}"
        ),
    )
    meta = source.loc[chosen["obs_id"]]
    times = meta["large_smoothed_embryo_time"].to_numpy()
    starts = np.minimum(np.floor(times / ATLAS_BIN) * ATLAS_BIN, ATLAS_T_MAX - ATLAS_BIN)
    lookup = {(row.label_set, row.bin_start): row.node_id for row in nodes.itertuples(index=False)}
    expected_nodes = [lookup.get(key) for key in zip(meta["label_set"], starts, strict=True)]
    _check(
        expected_nodes == chosen["node_id"].tolist(),
        "2.5",
        lambda: (
            "cell_assignment.tsv node_id differs from source label/bin; "
            "(obs_id, staged, expected): "
            f"{_differences(chosen['obs_id'], chosen['node_id'], expected_nodes)}"
        ),
    )
    node_sizes = Counter(expected_nodes)
    node_ids = nodes["node_id"]
    _check(
        all(row.n_cells == node_sizes[row.node_id] for row in nodes.itertuples(index=False)),
        "2.6",
        lambda: (
            "nodes.tsv membership differs; (node_id, n_cells, expected): "
            f"{_differences(node_ids, nodes['n_cells'], map(node_sizes.__getitem__, node_ids))}"
        ),
    )
    replicate_sizes = Counter(zip(expected_nodes, meta["batch"], strict=True))
    batch_keys = list(batches[["node_id", "batch"]].itertuples(index=False, name=None))
    expected_sizes = [replicate_sizes[key] for key in batch_keys]
    _check(
        set(batch_keys) == set(replicate_sizes),
        "2.7",
        lambda: (
            "node_batches.tsv keys differ from source; ((node_id, batch), staged, expected): "
            f"{_key_differences(dict(zip(batch_keys, batch_keys, strict=True)), replicate_sizes)}"
        ),
    )
    _check(
        list(batches["n_cells"]) == expected_sizes,
        "2.8",
        lambda: (
            "node_batches.tsv membership differs; (replicate_id, n_cells, expected): "
            f"{_differences(batches['replicate_id'], batches['n_cells'], expected_sizes)}"
        ),
    )


def _expected_graph(
    assignment: pd.DataFrame,
    nodes: pd.DataFrame,
    ontology: pd.DataFrame,
    width: float,
) -> tuple[
    dict[tuple[str, str], int], set[tuple[str, str, str, str]], dict[tuple[str, str], tuple]
]:
    occupied = {}
    edges = {}
    sizes = Counter(assignment.loc[assignment["status"] == "selected", "node_id"])
    for label, group in nodes.groupby("label_set", sort=False):
        bins = sorted((row.bin_start, row.node_id) for row in group.itertuples(index=False))
        occupied[label] = bins
        for (a, source), (b, target) in pairwise(bins):
            edges[source, target] = round((b - a) / width) - 1
    parent_map = ontology.set_index("name")["parent"].to_dict()
    members = {label: parse_label_set(label) for label in occupied}
    witnesses = set()
    links = {}
    for parent, ps in members.items():
        for child, cs in members.items():
            if parent == child:
                continue
            pairs = {(parent_map.get(c), c) for c in cs if parent_map.get(c) in ps}
            if not pairs:
                continue
            witnesses.update((parent, child, p, c) for p, c in pairs)
            p_bins, c_bins = occupied[parent], occupied[child]
            pm, pn = min(p_bins, key=lambda row: (-sizes[row[1]], row[0]))
            cm, cn = min(c_bins, key=lambda row: (-sizes[row[1]], row[0]))
            first, cf = c_bins[0]
            last, pl = p_bins[-1]
            links[parent, child] = (
                len(pairs) == len(cs),
                p_bins[0][0] <= first,
                (pn, cn, pl, cf),
                (round((cm - pm) / width), round((first - last) / width)),
            )
    return edges, witnesses, links


def _rows(frame: pd.DataFrame, columns: tuple[str, ...]) -> list[tuple]:
    return list(frame.loc[:, list(columns)].itertuples(index=False, name=None))


def _unknown_ends(ids: pd.Series, ends: list[tuple], labels: dict) -> list[tuple]:
    return _first(
        (key, [end for end in row if end not in labels])
        for key, row in zip(ids, ends, strict=True)
        if any(end not in labels for end in row)
    )


def _unexpected_edges(ids: pd.Series, edges: list[tuple], expected: dict) -> list[tuple]:
    targets = dict(expected.keys())
    return _first(
        (key, (a, b), targets.get(a))
        for key, (a, b) in zip(ids, edges, strict=True)
        if (a, b) not in expected
    )


def _check_graph(tables: dict[str, pd.DataFrame], ontology: pd.DataFrame) -> None:
    nodes, assignment = tables["nodes.tsv"], tables["cell_assignment.tsv"]
    edges, links = tables["persistence_edges.tsv"], tables["division_links.tsv"]
    witnesses = tables["division_witnesses.tsv"]
    labels = nodes.set_index("node_id")["label_set"].to_dict()
    starts = nodes.set_index("node_id")["bin_start"].to_dict()
    expected_edges, expected_witnesses, expected_links = _expected_graph(
        assignment,
        nodes,
        ontology,
        ATLAS_BIN,
    )
    edge_keys = _rows(edges, ("from_node", "to_node"))
    edge_ids = edges["edge_id"]
    _check(
        all(a in labels and b in labels for a, b in edge_keys),
        "3.1",
        lambda: (
            "persistence_edges.tsv ends missing from nodes.tsv, expected existing node_ids: "
            f"{_unknown_ends(edge_ids, edge_keys, labels)}"
        ),
    )
    from_labels = [labels[a] for a, _ in edge_keys]
    to_labels = [labels[b] for _, b in edge_keys]
    _check(
        from_labels == to_labels,
        "3.2",
        lambda: (
            "persistence_edges.tsv ends must share a label set; (edge_id, from label, to label): "
            f"{_differences(edges['edge_id'], from_labels, to_labels)}"
        ),
    )
    _check(
        len(set(edge_keys)) == len(edge_keys),
        "3.3",
        lambda: (
            "persistence_edges.tsv duplicates (edge_id, ends, staged count, expected count): "
            f"{_duplicates(edge_keys, edges['edge_id'])}"
        ),
    )
    _check(
        all(key in expected_edges for key in edge_keys),
        "3.4",
        lambda: (
            "persistence_edges.tsv ends must be consecutive occupied bins; "
            "(edge_id, staged ends, expected next node): "
            f"{_unexpected_edges(edge_ids, edge_keys, expected_edges)}"
        ),
    )
    skips = [round((starts[b] - starts[a]) / ATLAS_BIN) - 1 for a, b in edge_keys]
    _check(
        list(edges["bins_skipped"]) == skips,
        "3.5",
        lambda: (
            "persistence_edges.tsv bins_skipped differ; (edge_id, staged, expected): "
            f"{_differences(edges['edge_id'], edges['bins_skipped'], skips)}"
        ),
    )
    _check(
        set(edge_keys) == set(expected_edges),
        "3.6",
        lambda: (
            "persistence_edges.tsv edges differ; (edge ID or ends, staged, expected): "
            f"{_key_differences(dict(zip(edge_keys, edge_ids, strict=True)), expected_edges)}"
        ),
    )
    link_keys = _rows(links, ("parent_label_set", "child_label_set"))
    link_ids = links["link_id"]
    self_links = ((key, p, c) for key, (p, c) in zip(link_ids, link_keys, strict=True) if p == c)
    _check(
        all(p != c for p, c in link_keys),
        "3.7",
        lambda: (
            "division_links.tsv parent and child must differ; (link_id, parent, child): "
            f"{_first(self_links)}"
        ),
    )
    _check(
        len(set(link_keys)) == len(link_keys),
        "3.8",
        lambda: (
            "division_links.tsv duplicates (link_id, label sets, staged count, expected count): "
            f"{_duplicates(link_keys, link_ids)}"
        ),
    )
    ends = _rows(links, ("modal_from_node", "modal_to_node", "design_from_node", "design_to_node"))
    _check(
        all(end in labels for row in ends for end in row),
        "3.9",
        lambda: (
            "division_links.tsv ends missing from nodes.tsv, expected existing node_ids: "
            f"{_unknown_ends(link_ids, ends, labels)}"
        ),
    )
    end_labels = [tuple(labels[end] for end in row) for row in ends]
    expected_end_labels = [key * 2 for key in link_keys]
    _check(
        end_labels == expected_end_labels,
        "3.10",
        lambda: (
            "division_links.tsv end label sets differ; (link_id, staged, expected): "
            f"{_differences(link_ids, end_labels, expected_end_labels)}"
        ),
    )
    link_by_id = dict(zip(link_ids, link_keys, strict=True))
    witness_ids = witnesses["link_id"]
    _check(
        witness_ids.isin(link_by_id).all(),
        "3.11",
        lambda: (
            "division_witnesses.tsv link_id missing from division_links.tsv, "
            "expected a known link: "
            f"{witness_ids.loc[~witness_ids.isin(link_by_id)].head(5).tolist()}"
        ),
    )
    counts = Counter(witness_ids)
    bad_witness_counts = (
        (row.link_id, row.n_witnesses, counts[row.link_id])
        for row in links.itertuples(index=False)
        if not row.n_witnesses == counts[row.link_id] >= 1
    )
    _check(
        all(row.n_witnesses == counts[row.link_id] >= 1 for row in links.itertuples(index=False)),
        "3.12",
        lambda: (
            "division_links.tsv witness count must match division_witnesses.tsv and be at least 1; "
            "(link_id, n_witnesses, counted): "
            f"{_first(bad_witness_counts)}"
        ),
    )
    witness_rows = [
        (*link_by_id[key], p, c) for key, p, c in witnesses.itertuples(index=False, name=None)
    ]
    valid_members = [
        p in parse_label_set(parent) and c in parse_label_set(child)
        for parent, child, p, c in witness_rows
    ]
    outside = (
        (key, (p, c), (parent, child))
        for key, (parent, child, p, c), valid in zip(
            witness_ids, witness_rows, valid_members, strict=True
        )
        if not valid
    )
    _check(
        all(valid_members),
        "3.13",
        lambda: (
            "division_witnesses.tsv members outside their link's label sets; "
            "(link_id, members, expected containing sets): "
            f"{_first(outside)}"
        ),
    )
    witness_keys = {row: (key, row[2:]) for row, key in zip(witness_rows, witness_ids, strict=True)}
    _check(
        len(set(witness_rows)) == len(witness_rows),
        "3.14",
        lambda: (
            "division_witnesses.tsv duplicates (link_id, witness, staged count, expected count): "
            f"{_duplicates(witness_rows, witness_ids)}"
        ),
    )
    _check(
        set(witness_rows) == expected_witnesses,
        "3.15",
        lambda: (
            "division_witnesses.tsv differs from ontology; ((link_id, members) or witness, "
            "staged, expected): "
            f"{_key_differences(witness_keys, expected_witnesses)}"
        ),
    )
    expected = [expected_links[key] for key in link_keys]
    completeness = links["complete"]
    expected_complete = [row[0] for row in expected]
    _check(
        completeness.notna().all() and list(completeness) == expected_complete,
        "3.16",
        lambda: (
            "division_links.tsv complete flags differ; (link_id, staged, expected): "
            f"{_differences(link_ids, completeness.astype(str), map(str, expected_complete))}"
        ),
    )
    seen = links["parent_seen_by_child_first_bin"]
    expected_seen = [row[1] for row in expected]
    _check(
        seen.notna().all() and list(seen) == expected_seen,
        "3.17",
        lambda: (
            "division_links.tsv parent_seen_by_child_first_bin flags differ; "
            "(link_id, staged, expected): "
            f"{_differences(link_ids, seen.astype(str), map(str, expected_seen))}"
        ),
    )
    _check(
        ends == [row[2] for row in expected],
        "3.18",
        lambda: (
            "division_links.tsv modal/design nodes differ; (link_id, staged, expected): "
            f"{_differences(link_ids, ends, (row[2] for row in expected))}"
        ),
    )
    shifts = _rows(links, ("modal_bin_shift", "design_bin_shift"))
    _check(
        shifts == [row[3] for row in expected],
        "3.19",
        lambda: (
            "division_links.tsv modal/design shifts differ; (link_id, staged, expected): "
            f"{_differences(link_ids, shifts, (row[3] for row in expected))}"
        ),
    )


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    return np.allclose(a, b, atol=ABS_TOL, rtol=0, equal_nan=True)


def _array_difference(
    actual: np.ndarray,
    expected: np.ndarray | float,
    genes: pd.Index,
    row_ids: pd.Index | None = None,
) -> str:
    actual, expected = np.broadcast_arrays(actual, expected)
    bad = ~np.isclose(actual, expected, atol=ABS_TOL, rtol=0, equal_nan=True)
    finite = bad & np.isfinite(actual) & np.isfinite(expected)
    differences = np.where(bad & ~finite, np.inf, 0.0)
    np.subtract(actual, expected, where=finite, out=differences)
    absolute = np.abs(differences)
    position = np.unravel_index(absolute.argmax(), absolute.shape)
    difference = (
        "undefined"
        if np.isnan(actual[position]) or np.isnan(expected[position])
        else absolute[position]
    )
    row = f"{row_ids[position[0]]}, " if row_ids is not None else ""
    return (
        f"{row}gene {genes[position[-1]]}: staged {actual[position]}, "
        f"expected {expected[position]}, largest absolute difference {difference}"
    )


def _check_resample(
    source: anndata.AnnData,
    node_data: anndata.AnnData,
    rep: anndata.AnnData,
    nodes: pd.DataFrame,
    assignment: pd.DataFrame,
) -> None:
    """Recompute every node and replicate from the source counts."""
    if nodes.empty:
        return
    position = pd.Series(np.arange(source.n_obs), index=source.obs_names.astype(str))
    chosen = assignment.loc[assignment["node_id"] != "", ["obs_id", "node_id"]]
    chosen = chosen.assign(position=position.loc[chosen["obs_id"]].to_numpy()).sort_values(
        "position"
    )
    ids_by_node = chosen.groupby("node_id", sort=False)["obs_id"].apply(list)
    rep_nodes = rep.obs["node_id"].astype(str).to_numpy()
    rep_batches = rep.obs["batch"].astype(str).to_numpy()
    for index, node_id in enumerate(nodes["node_id"]):
        _check(
            node_id in ids_by_node,
            "5.1",
            f"{NODE_FILE} node_id {node_id}: no selected cell in cell_assignment.tsv",
        )
        ids = ids_by_node[node_id]
        batches = source.obs.loc[ids, "batch"].to_numpy()
        y = log_cp10k(source, ids)
        means = pd.DataFrame(y).groupby(batches, sort=True, observed=True).mean()
        main = means.mean().to_numpy()
        se = means.sem().to_numpy()
        raw = _dense_rows(source, source.obs_names.get_indexer(ids))
        pooled = pd.DataFrame(raw).groupby(batches, sort=True, observed=True).sum().to_numpy()
        sum_first = np.log1p(CP_SCALE * pooled.astype(float) / pooled.sum(axis=1)[:, None])
        for condition, layer, actual, expected in (
            ("5.1", "X", node_data.X[index], main),
            ("5.2", "se", node_data.layers["se"][index], se),
            ("5.3", "cell_mean", node_data.layers["cell_mean"][index], y.mean(axis=0)),
            ("5.4", "sum_first", node_data.layers["sum_first"][index], sum_first.mean(axis=0)),
        ):
            _check(
                _same(actual, expected),
                condition,
                lambda layer=layer, node_id=node_id, actual=actual, expected=expected: (
                    f"{NODE_FILE} {layer}, node_id {node_id}, resampled from {source.filename}; "
                    f"{_array_difference(actual, expected, node_data.var_names)}"
                ),
            )
        for b in sorted(set(batches)):
            row = np.flatnonzero((rep_nodes == node_id) & (rep_batches == b))
            _check(
                len(row) == 1,
                "5.5",
                f"{REPLICATE_FILE} replicate key {(node_id, b)}: found {len(row)} rows, expected 1",
            )
            in_b = batches == b
            pooled_b = raw[in_b].sum(axis=0)
            for condition, layer, actual, expected in (
                ("5.5", "X", rep.X[row[0]], y[in_b].mean(axis=0)),
                (
                    "5.6",
                    "sum_first",
                    rep.layers["sum_first"][row[0]],
                    np.log1p(CP_SCALE * pooled_b.astype(float) / pooled_b.sum()),
                ),
                ("5.7", "cell_sum", rep.layers["cell_sum"][row[0]], y[in_b].sum(axis=0)),
            ):
                _check(
                    _same(actual, expected),
                    condition,
                    lambda layer=layer, node_id=node_id, b=b, actual=actual, expected=expected: (
                        f"{REPLICATE_FILE} {layer}, replicate key {(node_id, b)}, "
                        f"resampled from {source.filename}; "
                        f"{_array_difference(actual, expected, rep.var_names)}"
                    ),
                )


def _check_schema(
    source: anndata.AnnData,
    node: anndata.AnnData,
    rep: anndata.AnnData,
    expected_counts: dict[str, int],
) -> None:
    genes = expected_counts["genes"]
    datasets = ((node, NODE_FILE), (rep, REPLICATE_FILE))
    for (data, file), kind, condition in zip(
        datasets, ("nodes", "replicates"), ("6.1", "6.2"), strict=True
    ):
        expected = (expected_counts[kind], genes)
        _check(data.shape == expected, condition, f"{file} shape {data.shape}, expected {expected}")
    for data, file in datasets:
        _check(
            data.var_names.equals(source.var_names),
            "6.3",
            lambda file=file, data=data: (
                f"{file} gene order differs from {source.filename}; (position, staged, expected): "
                f"{_differences(range(genes), data.var_names, source.var_names)}"
            ),
        )
    source_columns = list(source.var.columns)
    for data, file in datasets:
        columns = list(data.var.columns[: len(source_columns)])
        _check(
            columns == source_columns,
            "6.6",
            lambda file=file, columns=columns: (
                f"{file} source var column order: found {columns}, expected {source_columns}"
            ),
        )
    for data, file in datasets:
        for name in source.var:
            actual, expected = data.var[name].astype(str), source.var[name].astype(str)
            _check(
                actual.equals(expected),
                "6.4",
                lambda file=file, name=name, data=data, actual=actual, expected=expected: (
                    f"{file} var column {name} differs from {source.filename}; "
                    f"(gene, staged, expected): {_differences(data.var_names, actual, expected)}"
                ),
            )
    for data, file in datasets:
        keys = set(data.uns.get("atlas", {}))
        _check(
            keys == ATLAS_KEYS,
            "6.5",
            lambda file=file, keys=keys: (
                f"{file} uns['atlas'] keys: extra {sorted(keys - ATLAS_KEYS)}, "
                f"missing {sorted(ATLAS_KEYS - keys)}"
            ),
        )


def _check_ranges(
    node: anndata.AnnData,
    rep: anndata.AnnData,
    nodes: pd.DataFrame,
    selected: int,
) -> None:
    for data, file, names, condition in (
        (rep, REPLICATE_FILE, ("sum_first", "cell_sum"), "7.1"),
        (node, NODE_FILE, ("sum_first", "cell_mean"), "7.2"),
    ):
        for layer, matrix in (("X", data.X), *((name, data.layers[name]) for name in names)):
            _check(
                np.isfinite(matrix).all() and (matrix >= 0).all(),
                condition,
                lambda file=file, layer=layer, matrix=matrix, data=data: (
                    f"{file} {layer} must be finite and non-negative; "
                    "(row ID, gene, staged): "
                    f"{_unexpected_entries(matrix, ~np.isfinite(matrix) | (matrix < 0), data)}"
                ),
            )
    se = node.layers["se"]
    single_batch = nodes["tier"].to_numpy() == "C"
    _check(
        np.isfinite(se[~single_batch]).all(),
        "7.3",
        lambda: (
            f"{NODE_FILE} se on tiers A/B must be finite; (node_id, gene, staged): "
            f"{_unexpected_entries(se, ~single_batch[:, None] & ~np.isfinite(se), node)}"
        ),
    )
    _check(
        np.isnan(se[single_batch]).all(),
        "7.4",
        lambda: (
            f"{NODE_FILE} se on tier C must be NaN; (node_id, gene, staged): "
            f"{_unexpected_entries(se, single_batch[:, None] & ~np.isnan(se), node)}"
        ),
    )
    _check(
        (se[~single_batch] >= 0).all(),
        "7.5",
        lambda: (
            f"{NODE_FILE} se on tiers A/B must be non-negative; (node_id, gene, staged): "
            f"{_unexpected_entries(se, ~single_batch[:, None] & (se < 0), node)}"
        ),
    )
    for name, maximum, condition in (
        ("n_cells_detected", selected, "7.6"),
        ("n_nodes_detected", len(nodes), "7.7"),
    ):
        counts = node.var[name]
        _check(
            counts.between(0, maximum).all(),
            condition,
            lambda name=name, maximum=maximum, counts=counts: (
                f"{NODE_FILE} var {name} expected in [0, {maximum}]; (gene, staged): "
                f"{list(counts.loc[~counts.between(0, maximum)].head(5).items())}"
            ),
        )


def _unexpected_entries(matrix: np.ndarray, bad: np.ndarray, data: anndata.AnnData) -> list[tuple]:
    return _first(
        (data.obs_names[i], data.var_names[j], float(matrix[i, j]))
        for i, row in enumerate(bad)
        for j in np.flatnonzero(row)
    )


def _check_aggregation(
    node: anndata.AnnData,
    rep: anndata.AnnData,
    nodes: pd.DataFrame,
    batches: pd.DataFrame,
) -> None:
    one = nodes["n_cells"].to_numpy() == 1
    one_x = node.X[one]
    one_sum_first = node.layers["sum_first"][one]
    _check(
        _same(one_sum_first, one_x),
        "8.1",
        lambda: (
            f"{NODE_FILE} one-cell sum_first differs from X; "
            f"{_array_difference(one_sum_first, one_x, node.var_names, node.obs_names[one])}"
        ),
    )
    groups = batches.groupby("node_id", sort=False)
    uniform = groups["n_cells"].nunique()
    equal_sizes = nodes["node_id"].map(uniform).to_numpy() == 1
    equal_x = node.X[equal_sizes]
    equal_cell_mean = node.layers["cell_mean"][equal_sizes]
    _check(
        _same(equal_cell_mean, equal_x),
        "8.2",
        lambda: (
            f"{NODE_FILE} equal-batch-size cell_mean differs from X; "
            + _array_difference(
                equal_cell_mean, equal_x, node.var_names, node.obs_names[equal_sizes]
            )
        ),
    )
    for index, node_id in enumerate(nodes["node_id"]):
        group = groups.get_group(node_id)
        indices = group.index
        m = rep.X[indices]
        value = m.mean(axis=0)
        b = len(m)
        se = np.sqrt(((m - value) ** 2).sum(axis=0) / (b * (b - 1))) if b > 1 else np.nan
        for condition, layer, actual, expected in (
            ("9.1", "X", node.X[index], value),
            (
                "9.2",
                "sum_first",
                node.layers["sum_first"][index],
                rep.layers["sum_first"][indices].mean(axis=0),
            ),
            ("9.3", "se", node.layers["se"][index], se),
            (
                "9.4",
                "cell_mean",
                node.layers["cell_mean"][index],
                rep.layers["cell_sum"][indices].sum(axis=0) / group["n_cells"].sum(),
            ),
        ):
            _check(
                _same(actual, expected),
                condition,
                lambda layer=layer, node_id=node_id, actual=actual, expected=expected: (
                    f"{NODE_FILE} {layer}, node_id {node_id}, reconstructed from {REPLICATE_FILE}; "
                    f"{_array_difference(actual, expected, node.var_names)}"
                ),
            )


def _check_metadata(
    stage: Path,
    node: anndata.AnnData,
    rep: anndata.AnnData,
    tables: dict[str, pd.DataFrame],
) -> None:
    datasets = (
        (node, NODE_FILE, "nodes.tsv", "10.1"),
        (rep, REPLICATE_FILE, "node_batches.tsv", "10.2"),
    )
    for data, file, name, _ in datasets:
        obs_columns = [data.obs.index.name, *data.obs.columns]
        tsv_columns = list(tables[name].columns)
        _check(
            obs_columns == tsv_columns,
            "10.3",
            lambda file=file, obs_columns=obs_columns, tsv_columns=tsv_columns, name=name: (
                f"{file} obs columns {obs_columns}, expected {tsv_columns} from {name}"
            ),
        )
    with TemporaryDirectory() as directory:
        for data, file, name, condition in datasets:
            target = Path(directory) / name
            obs = data.obs.reset_index()
            columns = list(TABLE_COLUMNS[name])
            _check(
                set(columns) == set(obs.columns),
                condition,
                lambda file=file, obs=obs, columns=columns, name=name: (
                    f"{file} obs columns {list(obs.columns)}, expected {columns} for {name}"
                ),
            )
            write_tsv(obs[columns], target)
            actual = target.read_text(encoding="utf-8")
            expected = (stage / name).read_text(encoding="utf-8")
            _check(
                actual == expected,
                condition,
                lambda file=file, name=name, actual=actual, expected=expected: (
                    f"{file} obs differs from {name}; (formatted h5ad row, TSV row): "
                    f"{_tsv_differences(actual, expected)}"
                ),
            )
    nodes, comparisons = tables["nodes.tsv"], tables["scale_comparison.tsv"]
    different_ids = (
        (a, b) for a, b in zip_longest(comparisons["node_id"], nodes["node_id"]) if a != b
    )
    _check(
        comparisons["node_id"].equals(nodes["node_id"]),
        "11.1",
        lambda: (
            "scale_comparison.tsv node_id order differs from nodes.tsv; "
            f"(staged, expected): {_first(different_ids)}"
        ),
    )
    for prefix in ("sf_", "cm_"):
        q10, median, q90 = (
            comparisons[prefix + suffix] for suffix in ("q10_diff", "median_diff", "q90_diff")
        )
        present = q10.notna() & median.notna() & q90.notna()
        in_order = (q10 <= median) & (median <= q90)
        _check(
            in_order[present].all(),
            "11.2",
            lambda prefix=prefix, present=present, in_order=in_order: (
                f"scale_comparison.tsv {prefix} quantiles must satisfy q10 <= median <= q90; "
                "(node_id, q10, median, q90): "
                f"{_bad_quantiles(comparisons, prefix, present & ~in_order)}"
            ),
        )
    for prefix in ("sf_", "cm_"):
        pearson = comparisons[prefix + "pearson"].dropna()
        _check(
            pearson.between(-1, 1).all(),
            "11.3",
            lambda pearson=pearson: (
                f"scale_comparison.tsv {pearson.name} expected in [-1, 1]; (node_id, staged): "
                f"{_scale_rows(pearson, ~pearson.between(-1, 1), comparisons)}"
            ),
        )
    one = nodes["n_cells"] == 1
    for statistic in ("median_diff", "q10_diff", "q90_diff"):
        diffs = comparisons.loc[one, "sf_" + statistic].dropna()
        _check(
            (diffs.abs() <= ABS_TOL).all(),
            "11.4",
            lambda diffs=diffs: (
                f"scale_comparison.tsv one-cell {diffs.name} expected 0 within {ABS_TOL}; "
                f"(node_id, staged): {_scale_rows(diffs, diffs.abs() > ABS_TOL, comparisons)}"
            ),
        )
    summary, overlaps = tables["summary.tsv"], tables["label_overlaps.tsv"]
    for column, expected, condition in (
        ("n_nodes", len(nodes), "12.1"),
        ("n_cells", (tables["cell_assignment.tsv"]["status"] == "selected").sum(), "12.2"),
        ("n_replicates", len(tables["node_batches.tsv"]), "12.3"),
    ):
        _check(
            summary[column].sum() == expected,
            condition,
            lambda column=column, expected=expected: (
                f"summary.tsv {column} total {summary[column].sum()}, expected {expected}"
            ),
        )
    pairs = _rows(overlaps, ("label_set_a", "label_set_b"))
    _check(
        all(parse_label_set(a) & parse_label_set(b) for a, b in pairs),
        "12.4",
        lambda: (
            "label_overlaps.tsv (label_set_a, label_set_b) intersection is empty, "
            "expected a member: "
            f"{_first((a, b) for a, b in pairs if not parse_label_set(a) & parse_label_set(b))}"
        ),
    )
    _check(
        all(a < b for a, b in pairs),
        "12.5",
        lambda: (
            "label_overlaps.tsv expected label_set_a < label_set_b; (staged, sorted pair): "
            f"{_first(((a, b), tuple(sorted((a, b)))) for a, b in pairs if a >= b)}"
        ),
    )


def _bad_quantiles(comparisons: pd.DataFrame, prefix: str, bad: pd.Series) -> list[tuple]:
    columns = ("node_id", *(prefix + stat for stat in ("q10_diff", "median_diff", "q90_diff")))
    return _rows(comparisons.loc[bad].head(5), columns)


def _scale_rows(values: pd.Series, bad: pd.Series, comparisons: pd.DataFrame) -> list[tuple]:
    return list(values.loc[bad].head(5).rename(index=comparisons["node_id"]).items())


def _tsv_differences(actual: str, expected: str) -> list[tuple]:
    return _first(
        (found, wanted)
        for found, wanted in zip_longest(
            csv.reader(StringIO(actual), delimiter="\t"),
            csv.reader(StringIO(expected), delimiter="\t"),
        )
        if found != wanted
    )


def run_scaffold(
    large_path: Path,
    ontology_path: Path,
    output_dir: Path,
    runs_dir: Path,
    expected_sha256: dict[str, str],
    expected_counts: dict[str, int],
) -> Path:
    """Build, verify and publish the atlas with a run record.

    Parameters
    ----------
    large_path, ontology_path : Path
        Backed expression file and lineage ontology TSV.
    output_dir, runs_dir : Path
        Final scaffold and provenance destinations.
    expected_sha256 : dict of str
        Pinned hashes for both inputs.
    expected_counts : dict of int
        Pinned selection, node, replicate and graph counts.

    Returns
    -------
    Path
        Finished run record.

    Raises
    ------
    DataContractError
        If the inputs, destinations or any staged-output check violate the contract.
    OSError
        If reading, writing or publishing fails.

    Notes
    -----
    Atlas v1 step 1 spec §§5 and 8 publish only after staged files pass validation.
    """
    stage = output_dir.with_name(output_dir.name + ".partial")
    if output_dir.exists():
        raise DataContractError(f"output folder exists: {output_dir}")
    if stage.exists():
        raise DataContractError(f"stage folder exists: {stage}")
    inputs = {"large_h5ad": large_path, "sulston_cells": ontology_path}
    hashes = {key: sha256_file(path) for key, path in inputs.items()}
    for key, digest in hashes.items():
        if digest != expected_sha256.get(key):
            raise DataContractError(f"input hash mismatch: {inputs[key]}, found {digest}")
    run = start_run(
        "atlas_v1_scaffold",
        {
            "atlas_t_max": ATLAS_T_MAX,
            "atlas_bin": ATLAS_BIN,
            "tier_a_min_batches": atlas.TIER_A_MIN_BATCHES,
            "tier_a_min_cells": atlas.TIER_A_MIN_CELLS,
            "scale_comparison_min": atlas.SCALE_COMPARISON_MIN,
            "max_nodes": atlas.MAX_NODES,
            "cp_scale": CP_SCALE,
        },
    )
    for key, path in inputs.items():
        run.add_input(path, sha256=hashes[key])
    ontology = pd.read_csv(
        ontology_path, sep="\t", dtype=str, keep_default_na=False, usecols=ONTOLOGY_COLUMNS
    )
    if (ontology["name"] == "").any() or not ontology["name"].is_unique:
        raise DataContractError(f"ontology names must be nonempty and unique: {ontology_path}")
    source = anndata.read_h5ad(large_path, backed="r")
    try:
        _write_stage(stage, source, ontology, hashes, expected_counts)
        tables = _read_tables(stage)
        node, rep = anndata.read_h5ad(stage / NODE_FILE), anndata.read_h5ad(stage / REPLICATE_FILE)
        for name, data, expected_layers in (
            (NODE_FILE, node, {"se", "sum_first", "cell_mean"}),
            (REPLICATE_FILE, rep, {"sum_first", "cell_sum"}),
        ):
            # AnnData 0.13 exposes X as layers[None]. The schema lists only named layers.
            found_layers = set(data.layers) - {None}
            _check(
                found_layers == expected_layers,
                "0.2",
                f"{name} layers: found {sorted(found_layers)}, expected {sorted(expected_layers)}",
            )
        assignment, nodes, batches = (
            tables["cell_assignment.tsv"],
            tables["nodes.tsv"],
            tables["node_batches.tsv"],
        )
        _check_membership(assignment, nodes, batches, source.obs)
        _check_graph(tables, ontology)
        _check_schema(source, node, rep, expected_counts)
        _check_ranges(node, rep, nodes, expected_counts["selected"])
        _check_resample(source, node, rep, nodes, assignment)
        _check_aggregation(node, rep, nodes, batches)
        _check_metadata(stage, node, rep, tables)
    finally:
        source.file.close()
    staged_hashes = {name: sha256_file(stage / name) for name in OUTPUT_FILES}
    os.rename(stage, output_dir)
    for name, digest in staged_hashes.items():
        run.add_output(output_dir / name, sha256=digest)
    return run.finish(runs_dir)


if __name__ == "__main__":
    run_scaffold(**production_arguments(ATLAS_BIN))
