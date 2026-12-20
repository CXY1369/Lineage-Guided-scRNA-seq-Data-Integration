"""Verify the atlas scripts against a synthetic root and controlled staged corruptions."""

from __future__ import annotations

import ast
import json
import pathlib
import sys
from collections.abc import Callable
from itertools import combinations
from pathlib import Path

import anndata
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from lgi.errors import DataContractError
from lgi.paths import DERIVED_DIR, PROJECT_ROOT, RUNS_DIR
from lgi.provenance import sha256_file
from scripts import atlas_v1_scaffold as scaffold

GENES = ["end-1", "end-3", "elt-2", "elt-7", "med-1", "med-2", "tbx-35", "ceh-51", "pal-1",
         "hlh-1", "pha-4", "elt-1", "lin-26", "nhr-25", "syn-1", "syn-2"]  # fmt: skip
ONTOLOGY = [  # name, parent, clade, generation_within_clade
    ("P0", "", "", ""), ("AB", "P0", "AB", "0"), ("P1", "P0", "", ""), ("EMS", "P1", "", "2"),
    ("P2", "P1", "", ""), ("ABa", "AB", "AB", "1"), ("ABp", "AB", "AB", "1"),
    ("ABal", "ABa", "AB", "2"), ("ABar", "ABa", "AB", "2"), ("ABpl", "ABp", "AB", "2"),
    ("ABala", "ABal", "AB", "3"), ("ABara", "ABar", "AB", "3"), ("MS", "EMS", "MS", "0"),
    ("E", "EMS", "E", "0"),
    ("MSa", "MS", "MS", "1"), ("MSp", "MS", "MS", "1"), ("C", "P2", "C", "0"),
    ("Ca", "C", "C", "1"),
]  # fmt: skip
# label_kind, label_set, time, {batch: number of cells}
GROUPS = [
    ("lineage", "ABa", 120.0, {"b1": 1}),
    ("lineage", "ABa", 160.0, {"b1": 3, "b2": 2, "b3": 5}),
    ("lineage", "ABa", 270.0, {"b1": 2, "b2": 2}),
    ("lineage", "ABal", 150.0, {"b1": 1, "b2": 2}),
    ("lineage", "ABal", 230.0, {"b1": 2, "b2": 1, "b3": 1}),
    ("lineage", "ABal|ABar", 210.0, {"b1": 2, "b2": 3}),
    ("lineage", "ABal|ABar", 255.0, {"b1": 3, "b2": 2}),
    ("lineage", "ABar|ABpl", 175.0, {"b2": 2, "b3": 2}),
    ("lineage", "ABpl", 100.0, {"b1": 1, "b2": 1}),
    ("lineage", "ABala", 110.0, {"b1": 2}),
    ("lineage", "ABala", 205.0, {"b1": 1, "b2": 1, "b3": 1}),
    ("lineage", "ABala|ABara", 260.0, {"b1": 2, "b3": 1}),
    ("lineage", "MS", 130.0, {"b1": 2, "b2": 2}),
    ("lineage", "MS", 160.0, {"b3": 1}),
    ("lineage", "MSa|MSp", 199.999, {"b1": 2, "b2": 1}),
    ("lineage", "MSa|MSp", 200.0, {"b1": 1}),
    ("lineage", "C", 400.0, {"b1": 1}),
    ("lineage", "C", 365.0, {"b2": 1}),
    ("lineage", "Ca", 310.0, {"b3": 1}),
    ("lineage", "ABa", 450.0, {"b1": 1}),           # time_above_max
    ("lineage", "ABa", 0.0, {"b1": 1}),             # time_not_positive
    ("lineage", "ABa", float("nan"), {"b2": 1}),    # time_not_finite (large_time_valid false)
    ("cross_lineage", "ABa|MS", 120.0, {"b1": 1}),  # not_lineage
    ("cross_lineage", "ABa|MS", 450.0, {"b2": 1}),  # not_lineage, although time is above 400
    ("unassigned", "", 90.0, {"b1": 2}),            # not_candidate
    ("special", "", 60.0, {"b3": 1}),               # not_candidate
]  # fmt: skip


def build_root(root: pathlib.Path, seed: int = 20261214, n_counts_offset: int = 0) -> dict:
    """Write ``h5ad/large.h5ad`` and ``ontology/sulston_cells.tsv`` under ``root``.

    ``n_counts_offset`` is added to the recorded ``n_counts`` of one selected cell (check 4).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for kind, label, time, batches in GROUPS:
        for batch, n in batches.items():
            for _ in range(n):
                rows.append((kind, label, time, batch))
    n = len(rows)
    counts = rng.integers(0, 6, size=(n, len(GENES))).astype(np.int32)
    counts[:, -1] += 1  # every cell has a positive total
    first_aba = next(i for i, r in enumerate(rows) if r[1] == "ABa" and r[2] == 160.0)
    first_ms = next(i for i, r in enumerate(rows) if r[1] == "MS")
    counts[first_ms] = counts[first_aba][::-1]  # equal totals, different profiles, two nodes
    order = rng.permutation(n)  # the file's row order; obs_id follows the unshuffled order
    n_counts = counts.sum(axis=1).astype("int64")
    n_counts[first_aba] += n_counts_offset
    obs = pd.DataFrame(
        {
            "dataset": "large",
            "embryo_id": [r[3] for r in rows],
            "batch": [r[3] for r in rows],
            "stage_nominal": "",
            "label_raw": [r[1] for r in rows],
            "label_set": [r[1] for r in rows],
            "label_kind": [r[0] for r in rows],
            "cells_per_library": 1,
            "qc_pass": True,
            "n_counts": n_counts,
            "large_time_valid": [not np.isnan(r[2]) for r in rows],
            "large_smoothed_embryo_time": [r[2] for r in rows],
        },
        index=pd.Index([f"cell{k:03d}" for k in range(n)], dtype=object),
    )
    for column in ("dataset", "embryo_id", "batch", "stage_nominal", "label_raw", "label_set",
                   "label_kind"):  # fmt: skip
        obs[column] = obs[column].astype("category")
    var = pd.DataFrame(
        {
            "ws290_name": pd.Categorical([f"ws-{g}" for g in GENES]),
            "source_identifier": pd.Categorical([f"src-{g}" for g in GENES]),
            "biotype": pd.Categorical(["protein_coding"] * len(GENES)),
            "large_elegans_gene_short_name": pd.Categorical(GENES),
        },
        index=pd.Index([f"WBGene{k:08d}" for k in range(1, len(GENES) + 1)], dtype=object),
    )
    adata = anndata.AnnData(X=sparse.csr_matrix(counts[order]), obs=obs.iloc[order], var=var)
    large = root / "h5ad" / "large.h5ad"
    large.parent.mkdir(parents=True)
    adata.write_h5ad(large)
    ontology = root / "ontology" / "sulston_cells.tsv"
    ontology.parent.mkdir(parents=True)
    table = pd.DataFrame(ONTOLOGY, columns=["name", "parent", "clade", "generation_within_clade"])
    table.insert(2, "birth_time", "")  # a column the script must not need
    table.to_csv(ontology, sep="\t", index=False, lineterminator="\n")
    return {
        "large": large,
        "ontology": ontology,
        "equal_total_ids": (f"cell{first_aba:03d}", f"cell{first_ms:03d}"),
    }


EXPECTED_COUNTS = {
    "source_rows": 66,
    "not_candidate": 3,
    "candidates": 63,
    "selected": 58,
    "not_lineage": 2,
    "time_not_finite": 1,
    "time_not_positive": 1,
    "time_above_max": 1,
    "genes": 16,
    "nodes": 18,
    "tier_a": 1,
    "tier_b": 12,
    "tier_c": 5,
    "replicates": 34,
    "one_cell_replicates": 16,
    "persistence_edges": 7,
    "persistence_edges_skipping": 2,
    "division_links": 10,
    "witness_rows": 13,
    "links_incomplete": 3,
    "modal_shift_negative": 1,
    "modal_shift_zero": 3,
    "modal_shift_positive": 6,
    "design_shift_negative": 6,
    "design_shift_zero": 2,
    "design_shift_positive": 2,
    "parent_seen_true": 7,
    "parent_seen_false": 3,
    "overlap_pairs": 4,
}

TABLE_COLUMNS = {
    "cell_assignment.tsv": "obs_id label_kind status node_id",
    "nodes.tsv": (
        "node_id label_set n_members founder generation bin_start bin_end n_cells "
        "n_batches batches tier min_cells_per_batch n_single_cell_batches share_of_label time_min "
        "time_median time_max time_mean_of_batches median_counts"
    ),
    "node_batches.tsv": "replicate_id node_id batch n_cells median_counts sum_counts",
    "persistence_edges.tsv": "edge_id from_node to_node bins_skipped",
    "division_links.tsv": (
        "link_id parent_label_set child_label_set n_witnesses complete "
        "parent_seen_by_child_first_bin modal_from_node modal_to_node modal_bin_shift "
        "design_from_node design_to_node design_bin_shift"
    ),
    "division_witnesses.tsv": "link_id parent_member child_member",
    "label_overlaps.tsv": "label_set_a label_set_b shared_members a_contains_b b_contains_a",
    "scale_comparison.tsv": (
        "node_id tier n_cells min_cells_per_batch median_counts median_pooled_counts "
        "sf_n_genes sf_median_diff sf_q10_diff sf_q90_diff sf_pearson "
        "cm_n_genes cm_median_diff cm_q10_diff cm_q90_diff cm_pearson"
    ),
    "summary.tsv": "bin_start tier n_nodes n_cells n_replicates n_distinct_batches",
}
FILES = {*TABLE_COLUMNS, "large_scaffold.h5ad", "large_scaffold_replicates.h5ad"}


def _arguments(tmp_path: Path, n_counts_offset: int = 0) -> dict:
    root = build_root(tmp_path / "data", n_counts_offset=n_counts_offset)
    return {
        "large_path": root["large"],
        "ontology_path": root["ontology"],
        "output_dir": tmp_path / "data/atlas_v1_w50",
        "runs_dir": tmp_path / "runs",
        "expected_sha256": {
            "large_h5ad": sha256_file(root["large"]),
            "sulston_cells": sha256_file(root["ontology"]),
        },
        "expected_counts": EXPECTED_COUNTS.copy(),
    }


def _run(tmp_path: Path) -> tuple[Path, Path]:
    args = _arguments(tmp_path)
    return args["output_dir"], scaffold.run_scaffold(**args)


def _tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", keep_default_na=False)


def _record_hashes(entries: list[dict[str, str]]) -> dict[Path, str]:
    return {(PROJECT_ROOT / item["path"]).resolve(): item["sha256"] for item in entries}


def _assert_scale_row(
    saved: pd.Series,
    main: np.ndarray,
    summaries: tuple[np.ndarray, np.ndarray],
    pooled_totals: np.ndarray,
) -> tuple[bool, bool]:
    pooled_median = np.median(pooled_totals)
    assert saved["median_pooled_counts"] == pooled_median
    medians = []
    for prefix, other in zip(("sf_", "cm_"), summaries, strict=True):
        keep = (main > 0.1) | (other > 0.1)
        a, b = main[keep], other[keep]
        assert saved[prefix + "n_genes"] == len(a)
        q10, median, q90 = np.quantile(b - a, [0.1, 0.5, 0.9], method="linear")
        medians.append(median)
        for key, expected in zip(
            ("q10_diff", "median_diff", "q90_diff"), (q10, median, q90), strict=True
        ):
            assert float(saved[prefix + key]) == pytest.approx(expected, rel=1e-9, abs=1e-10)
        if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
            assert saved[prefix + "pearson"] == ""
        else:
            assert float(saved[prefix + "pearson"]) == pytest.approx(np.corrcoef(a, b)[0, 1])
    return pooled_median != np.mean(pooled_totals), not np.isclose(*medians)


def test_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify staged outputs and independently evaluate every synthetic node."""
    dense_rows = scaffold._dense_rows
    ordered_reads = 0

    def check_order(adata: anndata.AnnData, positions: np.ndarray) -> np.ndarray:
        nonlocal ordered_reads
        np.testing.assert_array_less(positions[:-1], positions[1:])
        ordered_reads += 1
        return dense_rows(adata, positions)

    monkeypatch.setattr(scaffold, "_dense_rows", check_order)
    output, record_path = _run(tmp_path)
    assert {path.name for path in output.iterdir()} == FILES
    assert not output.with_name(output.name + ".partial").exists()
    for name, columns in TABLE_COLUMNS.items():
        assert list(_tsv(output / name).columns) == columns.split()
    large = output.parent / "h5ad/large.h5ad"
    ontology = output.parent / "ontology/sulston_cells.tsv"
    data = anndata.read_h5ad(output / "large_scaffold.h5ad")
    replicates = anndata.read_h5ad(output / "large_scaffold_replicates.h5ad")
    record = json.loads(record_path.read_text())
    shared = {
        "schema": "lgi-node-table-1",
        "width": 50.0,
        "t_max": 400.0,
        "tier_a_min_batches": 3,
        "tier_a_min_cells": 10,
        "cp_scale": 10000.0,
        "scale": "log1p_cp10k",
        "sha256_large_h5ad": sha256_file(large),
        "sha256_sulston_cells": sha256_file(ontology),
        "git_commit": record["git_commit"] or "",
    }
    assert data.uns["atlas"] == {**shared, "kind": "node"}
    assert replicates.uns["atlas"] == {**shared, "kind": "replicate"}
    expected_arrays = {
        "large_scaffold.h5ad": ("X", "layers/se", "layers/sum_first", "layers/cell_mean"),
        "large_scaffold_replicates.h5ad": ("X", "layers/sum_first", "layers/cell_sum"),
    }
    for name, arrays in expected_arrays.items():
        with h5py.File(output / name, "r") as handle:
            for array in arrays:
                assert handle[array].compression == "gzip", (name, array)
    source = anndata.read_h5ad(large)
    obs = source.obs
    time = obs["large_smoothed_embryo_time"]
    selected = obs.loc[(obs["label_kind"] == "lineage") & time.gt(0) & time.le(400)].copy()
    selected["bin"] = time.loc[selected.index].floordiv(50).clip(upper=7) * 50
    expected_nodes = [
        ("ABa", 100, 1, 1, "C"),
        ("ABa", 150, 10, 3, "A"),
        ("ABa", 250, 4, 2, "B"),
        ("ABal", 150, 3, 2, "B"),
        ("ABal", 200, 4, 3, "B"),
        ("ABala", 100, 2, 1, "C"),
        ("ABala", 200, 3, 3, "B"),
        ("ABala|ABara", 250, 3, 2, "B"),
        ("ABal|ABar", 200, 5, 2, "B"),
        ("ABal|ABar", 250, 5, 2, "B"),
        ("ABar|ABpl", 150, 4, 2, "B"),
        ("ABpl", 100, 2, 2, "B"),
        ("C", 350, 2, 2, "B"),
        ("Ca", 300, 1, 1, "C"),
        ("MS", 100, 4, 2, "B"),
        ("MS", 150, 1, 1, "C"),
        ("MSa|MSp", 150, 3, 2, "B"),
        ("MSa|MSp", 200, 1, 1, "C"),
    ]
    cols = ["label_set", "bin_start", "n_cells", "n_batches", "tier"]
    assert list(data.obs[cols].itertuples(index=False, name=None)) == expected_nodes
    assert ordered_reads == 2 * len(expected_nodes)
    scale = _tsv(output / "scale_comparison.tsv").set_index("node_id")
    rep_rows = {
        (str(row.node_id), str(row.batch)): i for i, row in enumerate(replicates.obs.itertuples())
    }
    checked_replicates = set()
    cells_detected = np.zeros(source.n_vars, dtype=np.int64)
    nodes_detected = np.zeros(source.n_vars, dtype=np.int64)
    scale_distinctions = []
    for i, ((label, start), node) in enumerate(
        selected.groupby(["label_set", "bin"], observed=True)
    ):
        node_id = f"N{i + 1:04d}"
        assert data.obs_names[i] == node_id
        assert (data.obs.iloc[i]["label_set"], data.obs.iloc[i]["bin_start"]) == (label, start)
        values = source.X[source.obs_names.get_indexer(node.index)].toarray().astype(float)
        logs = np.log1p(10000.0 * values / values.sum(axis=1, keepdims=True))
        raw = pd.DataFrame(values, index=node.index)
        grouped_raw = raw.groupby(node["batch"], observed=True).sum().to_numpy()
        grouped_logs = pd.DataFrame(logs, index=node.index).groupby(node["batch"], observed=True)
        means = grouped_logs.mean()
        pooled_totals = grouped_raw.sum(axis=1)
        pooled_log = np.log1p(10000.0 * grouped_raw / pooled_totals[:, None])
        main, cell_mean, sum_first = (
            means.mean().to_numpy(),
            logs.mean(axis=0),
            pooled_log.mean(axis=0),
        )
        for layer, actual, expected in (
            ("X", data.X[i], main),
            ("se", data.layers["se"][i], means.sem().to_numpy()),
            ("cell_mean", data.layers["cell_mean"][i], cell_mean),
            ("sum_first", data.layers["sum_first"][i], sum_first),
        ):
            np.testing.assert_allclose(
                actual,
                expected,
                rtol=0,
                atol=1e-12,
                equal_nan=True,
                err_msg=f"{node_id} node {layer} from raw counts",
            )
        for batch in means.index:
            key = (node_id, str(batch))
            j = rep_rows[key]
            rows = node["batch"].to_numpy() == batch
            batch_raw = values[rows]
            batch_totals = batch_raw.sum(axis=1)
            batch_pooled = batch_raw.sum(axis=0)
            for layer, actual, expected in (
                ("X", replicates.X[j], logs[rows].mean(axis=0)),
                (
                    "sum_first",
                    replicates.layers["sum_first"][j],
                    np.log1p(10000.0 * batch_pooled / batch_pooled.sum()),
                ),
                ("cell_sum", replicates.layers["cell_sum"][j], logs[rows].sum(axis=0)),
            ):
                np.testing.assert_allclose(
                    actual,
                    expected,
                    rtol=0,
                    atol=1e-12,
                    err_msg=f"{key} replicate {layer} from raw counts",
                )
            assert replicates.obs.iloc[j]["sum_counts"] == batch_totals.sum(), key
            assert replicates.obs.iloc[j]["median_counts"] == np.median(batch_totals), key
            checked_replicates.add(key)
        cells_detected += (values > 0).sum(axis=0)
        nodes_detected += (values > 0).any(axis=0)
        if node_id in {"N0001", "N0002", "N0004"}:
            scale_distinctions.append(
                _assert_scale_row(scale.loc[node_id], main, (sum_first, cell_mean), pooled_totals)
            )
    assert len(checked_replicates) == replicates.n_obs
    np.testing.assert_array_equal(data.var["n_cells_detected"], cells_detected)
    np.testing.assert_array_equal(data.var["n_nodes_detected"], nodes_detected)
    assert np.any(nodes_detected < data.n_obs)
    assert np.any(cells_detected != nodes_detected)
    assert len(scale_distinctions) == 3
    assert all(np.any(scale_distinctions, axis=0))
    assert record_path.name.endswith("_atlas_v1_scaffold.json")
    assert record["parameters"] == {
        "atlas_t_max": 400.0,
        "atlas_bin": 50.0,
        "tier_a_min_batches": 3,
        "tier_a_min_cells": 10,
        "scale_comparison_min": 0.1,
        "max_nodes": 9999,
        "cp_scale": 10000.0,
    }
    assert _record_hashes(record["inputs"]) == {
        path.resolve(): sha256_file(path) for path in (large, ontology)
    }
    assert _record_hashes(record["outputs"]) == {
        (output / name).resolve(): sha256_file(output / name) for name in FILES
    }


@pytest.mark.parametrize("key", ["large_h5ad", "sulston_cells"])
def test_hash(tmp_path: Path, key: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject either input hash before parsing any input."""
    args = _arguments(tmp_path)
    args["expected_sha256"][key] = "0" * 64

    def unexpected_read(*_args: object, **_kwargs: object) -> None:
        pytest.fail("parsed an input before validating both hashes")

    monkeypatch.setattr(scaffold.pd, "read_csv", unexpected_read)
    monkeypatch.setattr(scaffold.anndata, "read_h5ad", unexpected_read)
    with pytest.raises(DataContractError, match="input hash mismatch"):
        scaffold.run_scaffold(**args)
    assert not (tmp_path / "data/atlas_v1_w50.partial").exists()


@pytest.mark.parametrize("folder", ["output", "stage"])
def test_folders(tmp_path: Path, folder: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse either pre-existing folder before hashing the inputs."""
    args = _arguments(tmp_path)
    output = args["output_dir"]
    stage = output.with_name(output.name + ".partial")
    (output if folder == "output" else stage).mkdir()

    def unexpected_hash(_path: Path) -> None:
        pytest.fail("hashed an input before validating the destination")

    monkeypatch.setattr(scaffold, "sha256_file", unexpected_hash)
    with pytest.raises(DataContractError, match=f"{folder} folder exists"):
        scaffold.run_scaffold(**args)


def test_production_arguments() -> None:
    """Pin the real configuration without starting a real run."""
    with pytest.raises(DataContractError, match="no production table for this width"):
        scaffold.production_arguments(25.0)
    assert scaffold.production_arguments(50.0) == {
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


@pytest.mark.parametrize("key", EXPECTED_COUNTS)
def test_check_1(tmp_path: Path, key: str) -> None:
    """Require every pinned count before creating a stage folder."""
    args = _arguments(tmp_path)
    args["expected_counts"][key] += 1
    with pytest.raises(DataContractError, match=rf"^check 1\.{key}:"):
        scaffold.run_scaffold(**args)
    assert not args["output_dir"].exists()
    assert not (tmp_path / "data/atlas_v1_w50.partial").exists()


def test_check_4(tmp_path: Path) -> None:
    """Report raw-count mismatches from two nodes before making a stage folder."""
    args = _arguments(tmp_path, n_counts_offset=1)
    with h5py.File(args["large_path"], "r+") as source:
        ids = source["obs/_index"].asstr()[:]
        second = np.flatnonzero(ids == "cell046").item()
        source["obs/n_counts"][second] += 1
    args["expected_sha256"]["large_h5ad"] = sha256_file(args["large_path"])
    with pytest.raises(DataContractError, match=r"^check 4\.1:") as error:
        scaffold.run_scaffold(**args)
    assert "2 of" in str(error.value)
    assert "cell001" in str(error.value)
    assert "cell046" in str(error.value)
    assert not args["output_dir"].exists()
    assert not (tmp_path / "data/atlas_v1_w50.partial").exists()


def _swap(frame: pd.DataFrame, column: str, first: int, second: int) -> None:
    frame.loc[[first, second], column] = frame.loc[[second, first], column].to_numpy()


def _corrupt_membership(code: str, case: str, data: dict[str, pd.DataFrame]) -> None:
    nodes, batches = data["nodes.tsv"], data["node_batches.tsv"]
    assignment = data["cell_assignment.tsv"]
    if code == "2.1":
        nodes.loc[0, "n_cells"] += 1
    elif code == "2.2":
        batches.loc[0, "n_cells"] += 1
    elif code == "2.3":
        assignment.loc[assignment.index[assignment["status"] == "not_lineage"][0], "node_id"] = (
            "N0001"
        )
    elif code == "2.4":
        assignment.loc[assignment.index[assignment["status"] == "selected"][0], "node_id"] = ""
    elif code == "2.5":
        a = assignment.index[assignment["node_id"] == "N0003"][0]
        b = assignment.index[assignment["node_id"] == "N0005"][0]
        _swap(assignment, "node_id", a, b)
    elif code == "2.6":
        _swap(nodes, "n_cells", 0, 1)
    elif code == "2.7":
        batches.loc[0, "batch"] = "b9"
    elif code == "2.8":
        a, b = batches.index[batches["node_id"] == "N0004"]
        _swap(batches, "n_cells", a, b)
    elif code == "2.9":
        if case == "missing":
            data["cell_assignment.tsv"] = assignment.iloc[:-1]
        elif case == "foreign":
            assignment.loc[assignment["obs_id"] == "cell065", "obs_id"] = "cell999"
        else:
            assignment.loc[assignment["obs_id"] == "cell017", "obs_id"] = "cell016"
    elif code == "2.10":
        if case == "label_kind":
            unassigned = assignment["status"].eq("not_candidate") & assignment["label_kind"].eq(
                "unassigned"
            )
            assignment.loc[assignment.index[unassigned][0], "label_kind"] = "lineage"
        else:
            a = assignment.index[assignment["status"] == "not_lineage"][0]
            b = assignment.index[assignment["status"] == "selected"][0]
            _swap(assignment, "status", a, b)
            _swap(assignment, "node_id", a, b)


def _corrupt_graph(code: str, case: str, data: dict[str, pd.DataFrame]) -> None:
    edges, links = data["persistence_edges.tsv"], data["division_links.tsv"]
    witnesses = data["division_witnesses.tsv"]
    if code == "3.1":
        edges.loc[0, "from_node"] = "N9999"
    elif code == "3.2":
        edges.loc[0, "to_node"] = "N0004"
    elif code == "3.3":
        edges.iloc[1] = edges.iloc[0]
    elif code == "3.4":
        row = edges.index[edges["from_node"] == "N0002"][0]
        edges.loc[row, "from_node"] = "N0001"
        edges.loc[row, "bins_skipped"] = 2
    elif code == "3.5":
        edges.loc[0, "bins_skipped"] += 1
    elif code == "3.6":
        data["persistence_edges.tsv"] = edges.drop(index=0)
    elif code == "3.7":
        links.loc[0, "child_label_set"] = links.loc[0, "parent_label_set"]
    elif code == "3.8":
        cols = ["parent_label_set", "child_label_set"]
        links.loc[0, cols] = links.loc[1, cols]
    elif code == "3.9":
        links.loc[0, "modal_from_node"] = "N9999"
    elif code == "3.10":
        links.loc[0, case or "modal_from_node"] = "N0015"
    elif code == "3.11":
        witnesses.loc[0, "link_id"] = "L9999"
    elif code == "3.12":
        links.loc[0, "n_witnesses"] += 1
    elif code == "3.13":
        witnesses.loc[0, case or "child_member"] = "P0"
    elif code in ("3.14", "3.15"):
        parent, child = ("ABa", "ABal|ABar") if code == "3.14" else ("ABal|ABar", "ABala|ABara")
        link_id = links.loc[
            (links["parent_label_set"] == parent) & (links["child_label_set"] == child), "link_id"
        ].item()
        a, b = witnesses.index[witnesses["link_id"] == link_id]
        if code == "3.14":
            witnesses.loc[b] = witnesses.loc[a]
        else:
            _swap(witnesses, "child_member", a, b)
    elif code == "3.16":
        links.loc[0, "complete"] = not links.loc[0, "complete"]
    elif code == "3.17":
        col = "parent_seen_by_child_first_bin"
        links.loc[0, col] = not links.loc[0, col]
    elif code == "3.18":
        row = links.index[links["child_label_set"] == "ABal"][0]
        column = case or "modal_to_node"
        replacement = {
            "modal_to_node": "N0004",
            "design_from_node": "N0002",
            "design_to_node": "N0005",
        }
        links.loc[row, column] = replacement[column]
    elif code == "3.19":
        links.loc[0, case or "modal_bin_shift"] += 1


def _corrupt_summaries(code: str, case: str, data: dict[str, pd.DataFrame]) -> None:
    scale = data["scale_comparison.tsv"]
    overlaps = data["label_overlaps.tsv"]
    if code == "11.1":
        _swap(scale, "node_id", 0, 1)
    elif code == "11.2":
        prefix, tail = case.split("-")
        sign = 1 if tail == "q10" else -1
        scale.loc[1, f"{prefix}_{tail}_diff"] = scale.loc[1, f"{prefix}_median_diff"] + sign
    elif code == "11.3":
        scale.loc[1, f"{case}_pearson"] = 1.5
    elif code == "11.4":
        rows = scale["node_id"] == "N0014"
        assert (scale.loc[rows, ["sf_q10_diff", "sf_median_diff", "sf_q90_diff"]] == 0).all().all()
        if case == "q10":
            scale.loc[rows, "sf_q10_diff"] = -0.5
        elif case == "q90":
            scale.loc[rows, "sf_q90_diff"] = 0.5
        else:
            scale.loc[rows, "sf_median_diff"] = 0.5
            scale.loc[rows, ["sf_q10_diff", "sf_q90_diff"]] = np.nan
    elif code in ("12.1", "12.2", "12.3"):
        column = {"12.1": "n_nodes", "12.2": "n_cells", "12.3": "n_replicates"}[code]
        data["summary.tsv"].loc[0, column] += 1
    elif code == "12.4":
        overlaps.loc[0, "label_set_b"] = "MS"
    elif code == "12.5":
        overlaps.loc[0, ["label_set_a", "label_set_b"]] = overlaps.loc[
            0,
            ["label_set_b", "label_set_a"],
        ].to_numpy()


TABLE_CHECKS = [
    f"{group}.{condition}"
    for group, last in [(2, 8), (3, 19), (11, 1), (12, 5)]
    for condition in range(1, last + 1)
] + [
    "0.1",
    "2.9-duplicate",
    "2.9-missing",
    "2.9-foreign",
    "2.10",
    "2.10-label_kind",
    "3.10-modal_to_node",
    "3.10-design_from_node",
    "3.10-design_to_node",
    "3.13-parent_member",
    "3.18-design_from_node",
    "3.18-design_to_node",
    "3.19-design_bin_shift",
    *(f"11.2-{prefix}-{quantile}" for prefix in ("sf", "cm") for quantile in ("q10", "q90")),
    "11.3-sf",
    "11.3-cm",
    "11.4-q10",
    "11.4-q90",
    "11.4-median",
]
H5AD_CHECKS = [
    f"{group}.{condition}"
    for group, last in [(5, 7), (6, 6), (7, 7), (10, 3)]
    for condition in range(1, last + 1)
    if (group, condition) not in {(7, 1), (7, 2)}
] + [
    "0.2",
    "5.1-first",
    "5.1-last",
    "5.1-two_batches",
    "5.1-outside_old_sample",
    "5.5-outside_old_sample",
    "6.3-replicate",
    "6.4-replicate",
    "6.5-replicate",
    "6.6-replicate",
    "10.2-reordered_replicates",
    "10.3-replicate",
    *(
        f"{code}-{layer}-{value}"
        for code, layers in (
            ("7.1", ("X", "sum_first", "cell_sum")),
            ("7.2", ("X", "sum_first", "cell_mean")),
        )
        for layer in layers
        for value in ("negative", "nonfinite")
    ),
]


@pytest.mark.parametrize("variant", TABLE_CHECKS)
def test_staged_table_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str) -> None:
    """Reject a single independently corrupted staged TSV condition."""
    condition, _, case = variant.partition("-")
    args = _arguments(tmp_path)
    original = scaffold._write_tables

    def corrupt(stage: Path, data: dict[str, pd.DataFrame]) -> None:
        if condition == "0.1":
            data["nodes.tsv"] = data["nodes.tsv"].drop(columns="n_cells")
        else:
            _corrupt_membership(condition, case, data)
            _corrupt_graph(condition, case, data)
            _corrupt_summaries(condition, case, data)
        original(stage, data)

    monkeypatch.setattr(scaffold, "_write_tables", corrupt)
    with pytest.raises(
        DataContractError, match=rf"^check {condition.replace('.', r'\.')}:"
    ) as error:
        scaffold.run_scaffold(**args)
    if condition == "0.1":
        assert "nodes.tsv" in str(error.value)
    assert not args["output_dir"].exists()
    assert (tmp_path / "data/atlas_v1_w50.partial").is_dir()


def _outside_old_sample(nodes: pd.DataFrame, replicates: anndata.AnnData) -> str:
    two_batches = nodes.loc[nodes["n_batches"] == 2, "node_id"]
    assert not two_batches.empty
    old_sample = {
        nodes["node_id"].iloc[0],
        nodes["node_id"].iloc[-1],
        nodes.loc[nodes["n_cells"].idxmax(), "node_id"],
        two_batches.iloc[0],
    }
    for node_id in two_batches.loc[~two_batches.isin(old_sample)]:
        rows = np.flatnonzero(replicates.obs["node_id"].to_numpy() == node_id)
        assert len(rows) == 2
        if not np.allclose(replicates.X[rows[0]], replicates.X[rows[1]], rtol=0, atol=1e-12):
            return node_id
    pytest.fail("expected a node outside the old sample with two different replicate rows")


def _corrupt_h5ad(
    code: str, case: str, data: anndata.AnnData, outside_node_id: str | None = None
) -> anndata.AnnData:
    if code in ("6.1", "6.2") or case == "reordered_replicates":
        rows = np.arange(data.n_obs)
        if case == "reordered_replicates":
            # Reorder complete replicate rows. The resampling check joins on batch.
            a, b = np.flatnonzero(data.obs["node_id"].to_numpy() == "N0003")
            rows[[a, b]] = rows[[b, a]]
        else:
            rows = rows[:-1]
        return anndata.AnnData(
            data.X[rows],
            obs=data.obs.iloc[rows].copy(),
            var=data.var.copy(),
            uns=data.uns,
            layers={name: values[rows] for name, values in data.layers.items() if name is not None},
        )
    if code in ("5.5", "5.6", "5.7"):
        layer = {"5.5": "X", "5.6": "sum_first", "5.7": "cell_sum"}[code]
        node_id = outside_node_id or "N0003"
        rows = np.flatnonzero(data.obs["node_id"].to_numpy() == node_id)
        assert len(rows) == 2
        matrix = data.X if layer == "X" else data.layers[layer]
        assert not np.array_equal(matrix[rows[0]], matrix[rows[1]])
        matrix[rows] = matrix[rows[::-1]]
        return data
    if code == "0.2":
        del data.layers["cell_sum"]
    elif code == "6.3":
        ids = data.var_names.tolist()
        ids[0], ids[1] = ids[1], ids[0]
        data.var_names = pd.Index(ids, name=data.var_names.name, dtype=object)
    elif code == "6.4":
        source = data.var["biotype"].cat.add_categories(["altered"])
        source.iloc[0] = "altered"
        data.var["biotype"] = source
    elif code == "6.5":
        del data.uns["atlas"]["scale"]
    elif code == "6.6":
        columns = data.var.columns.to_list()
        columns[0], columns[1] = columns[1], columns[0]
        data.var = data.var[columns]
    elif code in ("7.1", "7.2"):
        layer, value = case.split("-")
        matrix = data.X if layer == "X" else data.layers[layer]
        matrix[0, 0] = -1 if value == "negative" else np.inf
    elif code in ("7.3", "7.4", "7.5"):
        row, value = {"7.3": (3, np.nan), "7.4": (13, 0.5), "7.5": (3, -1)}[code]
        data.layers["se"][row, 0] = value
    elif code == "7.6":
        data.var.iloc[0, data.var.columns.get_loc("n_cells_detected")] = 59
    elif code == "7.7":
        data.var.iloc[0, data.var.columns.get_loc("n_nodes_detected")] = 19
    elif code == "10.1":
        data.obs.iloc[0, data.obs.columns.get_loc("time_min")] += 1
    elif code == "10.2":
        data.obs.iloc[0, data.obs.columns.get_loc("median_counts")] += 1
    elif code == "10.3":
        columns = data.obs.columns.to_list()
        columns[0], columns[1] = columns[1], columns[0]
        data.obs = data.obs[columns]
    else:
        group, condition = code.split(".")
        if group == "8":
            layer, row = (
                ("sum_first", 13)
                if condition == "1"
                else ("cell_mean", 5 if case == "one_batch" else 14)
            )
        else:
            order = (
                ("X", "se", "cell_mean", "sum_first")
                if group == "5"
                else (
                    "X",
                    "sum_first",
                    "se",
                    "cell_mean",
                )
            )
            layer = order[int(condition) - 1]
            sampled = {"": 1, "first": 0, "last": 17, "two_batches": 2}
            if outside_node_id is not None:
                row = data.obs_names.get_loc(outside_node_id)
            else:
                row = sampled[case] if group == "5" else 3
        matrix = data.X if layer == "X" else data.layers[layer]
        matrix[row, 0] += 0.5
    return data


@pytest.mark.parametrize("variant", H5AD_CHECKS)
def test_staged_h5ad_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str) -> None:
    """Reject a single independently corrupted staged H5AD condition."""
    condition, _, case = variant.partition("-")
    args = _arguments(tmp_path)
    original = scaffold._write_h5ad
    replicate = case == "replicate" or condition in {
        "0.2",
        "5.5",
        "5.6",
        "5.7",
        "6.2",
        "7.1",
        "10.2",
    }
    target = "large_scaffold_replicates.h5ad" if replicate else "large_scaffold.h5ad"

    def corrupt(path: Path, data: anndata.AnnData) -> None:
        if path.name == target:
            outside_node_id = None
            if case == "outside_old_sample":
                nodes = _tsv(path.with_name("nodes.tsv"))
                replicates = (
                    data
                    if replicate
                    else anndata.read_h5ad(path.with_name("large_scaffold_replicates.h5ad"))
                )
                outside_node_id = _outside_old_sample(nodes, replicates)
            data = _corrupt_h5ad(condition, case, data, outside_node_id)
        original(path, data)

    monkeypatch.setattr(scaffold, "_write_h5ad", corrupt)
    with pytest.raises(
        DataContractError, match=rf"^check {condition.replace('.', r'\.')}:"
    ) as error:
        scaffold.run_scaffold(**args)
    if condition == "0.2":
        assert target in str(error.value)
    assert not args["output_dir"].exists()
    assert (tmp_path / "data/atlas_v1_w50.partial").is_dir()


def _aggregation_inputs(
    folder: Path,
) -> tuple[anndata.AnnData, anndata.AnnData, pd.DataFrame, pd.DataFrame]:
    tables = scaffold._read_tables(folder)
    node = anndata.read_h5ad(folder / "large_scaffold.h5ad")
    rep = anndata.read_h5ad(folder / "large_scaffold_replicates.h5ad")
    return node, rep, tables["nodes.tsv"], tables["node_batches.tsv"]


@pytest.fixture(scope="module")
def aggregation_output(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Produce a synthetic scaffold and verify the clean aggregation checks once."""
    output, _ = _run(tmp_path_factory.mktemp("atlas-aggregation"))
    scaffold._check_aggregation(*_aggregation_inputs(output))
    return output


@pytest.mark.parametrize("variant", ["8.1", "8.2", "8.2-one_batch", "9.1", "9.2", "9.3", "9.4"])
def test_aggregation_check_conditions(aggregation_output: Path, variant: str) -> None:
    """Check each aggregation condition directly, after reading the staged values."""
    condition, _, case = variant.partition("-")
    node, rep, nodes, batches = _aggregation_inputs(aggregation_output)
    node = _corrupt_h5ad(condition, case, node)
    with pytest.raises(DataContractError, match=rf"^check {condition.replace('.', r'\.')}:"):
        scaffold._check_aggregation(node, rep, nodes, batches)


def test_resample_empty_node(aggregation_output: Path) -> None:
    """Name the node with no assigned cell before trying to read its counts."""
    node, rep, nodes, batches = _aggregation_inputs(aggregation_output)
    assignment = _tsv(aggregation_output / "cell_assignment.tsv")
    node_id = nodes.loc[0, "node_id"]
    assert batches["node_id"].eq(node_id).any()
    rows = assignment["node_id"] == node_id
    assert rows.any()
    assignment.loc[rows, "node_id"] = ""
    nodes.loc[0, "n_cells"] = 0
    # Call check 5 directly because the missing assignments would fail check 2 first.
    source = anndata.read_h5ad(aggregation_output.parent / "h5ad" / "large.h5ad", backed="r")
    try:
        with pytest.raises(DataContractError, match=rf"^check 5\.1: .*{node_id}: no selected cell"):
            scaffold._check_resample(source, node, rep, nodes, assignment)
    finally:
        source.file.close()


_AUDIT_ROOT: Path | None = None
_TOUCHED: set[Path] = set()


def _record_touch(path: object) -> None:
    if _AUDIT_ROOT is not None and isinstance(path, (str, Path)):
        path = Path(path)
        if path.is_relative_to(_AUDIT_ROOT):
            _TOUCHED.add(path)


def _audit(event: str, args: tuple) -> None:
    if event == "open":
        _record_touch(args[0])


sys.addaudithook(_audit)


@pytest.fixture
def figure_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[[Path, Path, Path], Path]:
    """Import the figure script after choosing an isolated Matplotlib configuration directory."""
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path.parent / "atlas-mpl-config"))
    from scripts import atlas_v1_scaffold_figures

    return atlas_v1_scaffold_figures.run_figures


def test_files_touched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    figure_runner: Callable,
) -> None:
    """Audit Python and HDF5 file opens under the synthetic roots."""
    global _AUDIT_ROOT
    args = _arguments(tmp_path)
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs/20260101T000000Z_other_script.json").write_text("unrelated record\n")
    original = h5py.File.__init__

    def h5_init(obj: h5py.File, name: Path | str, *args: object, **kwargs: object) -> None:
        _record_touch(name)
        original(obj, name, *args, **kwargs)

    monkeypatch.setattr(h5py.File, "__init__", h5_init)
    _TOUCHED.clear()
    _AUDIT_ROOT = tmp_path
    try:
        record = scaffold.run_scaffold(**args)
        scaffold_paths = _TOUCHED.copy()
        _TOUCHED.clear()
        figures = tmp_path / "figures"
        fig_record = figure_runner(args["output_dir"], args["runs_dir"], figures)
        figure_paths = _TOUCHED.copy()
    finally:
        _AUDIT_ROOT = None
    assert scaffold_paths == {
        args["large_path"],
        args["ontology_path"],
        record,
        *(tmp_path / "data/atlas_v1_w50.partial" / name for name in FILES),
    }
    assert figure_paths == {
        record,
        fig_record,
        *figures.iterdir(),
        *(args["output_dir"] / name for name in FILES),
    }


def test_imports() -> None:
    """Reject forbidden imports in each production artifact."""
    forbidden = {
        "b1",
        "endpoint",
        "powersim",
        "benchmark",
        "benchmark_inputs",
        "markertest",
        "u0067",
    }
    for name in (
        "src/lgi/atlas.py",
        "scripts/atlas_v1_scaffold.py",
        "scripts/atlas_v1_scaffold_figures.py",
    ):
        tree = ast.parse((PROJECT_ROOT / name).read_text())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
                imported.update(f"{node.module}.{alias.name}" for alias in node.names)
        assert not any(f"lgi.{module}" in imported for module in forbidden)
        if name != "scripts/atlas_v1_scaffold_figures.py":
            assert not any(module.split(".")[0] == "matplotlib" for module in imported)


@pytest.fixture(scope="module")
def figure_bundle(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    """Render the shared synthetic bundle once for the read-back tests."""
    root = tmp_path_factory.mktemp("atlas-figures")
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("MPLCONFIGDIR", str(root.parent / "atlas-mpl-config"))
        from scripts.atlas_v1_scaffold_figures import run_figures

        output, scaffold_record = _run(root)
        figures = root / "figures"
        record = run_figures(output, scaffold_record.parent, figures)
    return output, figures, record


FIGURE_FOUNDERS = ("AB", "MS", "C", "D", "E")


def _caption_fields(figures: Path, stem: str) -> dict[str, str]:
    lines = (figures / f"{stem}.caption.txt").read_text().splitlines()
    return dict(line.split(": ", 1) for line in lines if ": " in line)


def test_figure_bundle(figure_bundle: tuple[Path, Path, Path]) -> None:
    """Check figure sizes, provenance, captions and the graph's caption counts."""
    import matplotlib
    from matplotlib.image import imread

    output, figures, record = figure_bundle
    sizes = {
        "fig1_support": (12, 8),
        "fig2_graph": (9, 10),
        "fig3_components": (11, 8),
        "fig4_depth_scale": (13, 4),
        **{f"fig5_{gene}": (14, 3.8) for gene in GENES[:14]},
    }
    assert {p.name for p in figures.iterdir()} == {
        f"{stem}.{suffix}" for stem in sizes for suffix in ("png", "caption.txt", "data.tsv")
    }
    assert record.name.endswith("_atlas_v1_scaffold_figures.json")
    provenance = json.loads(record.read_text())
    assert len(provenance["inputs"]) == 12
    assert provenance["parameters"] == {
        "matplotlib": matplotlib.__version__,
        "dpi": 200,
        "genes": GENES[:14],
    }
    assert _record_hashes(provenance["outputs"]) == {
        path.resolve(): sha256_file(path) for path in figures.iterdir()
    }
    clock = (
        "Large's smoothed time is compressed and shifted early and moves in 10-minute steps there. "
        "A bin is a label of that estimate, not a measured age."
    )
    first_lines = {
        "fig1": "Left grid colour: tier (A, B, C); right grid colour: minimum cells per batch; "
        "numbers: cells in the node.",
        "fig2": "Marker colour: tier; marker size: cells. Solid lines: persistence edges; "
        "dotted: persistence edges that skip bins; dashed: division links.",
        "fig3": "Colour: founder. Filled markers: tier A or B (in the basis); hollow markers: "
        "tier C (projected, not in the basis). Solid lines: persistence edges; "
        "dotted: persistence edges that skip bins; dashed: division links.",
        "fig4": "These panels describe associations and make no causal claim about depth.",
        "fig5": "Filled markers with bars: tier A or B node value and SE; hollow markers: "
        "tier C (no SE). Solid lines: persistence edges; dotted: persistence edges that skip bins; "
        "dashed vertical line: the founder's first occupied bin.",
    }
    header = (
        "Data are from Large 2025 embryonic single-cell RNA-seq.\n"
        "Cells are QC-passing lineage observations with finite smoothed time in (0, 400] minutes.\n"
        "Bin convention [start, start + 50), last bin closed.\n"
    )
    shared = f"{header}{clock}\n"
    for stem, (width, height) in sizes.items():
        assert imread(figures / f"{stem}.png").shape[:2] == (int(height * 200), int(width * 200))
        caption = (figures / f"{stem}.caption.txt").read_text()
        assert caption.startswith(shared)
        family = stem.split("_", 1)[0]
        assert caption[len(shared) :].splitlines()[0] == first_lines[family]
        if family == "fig5":
            assert "division" not in caption.casefold()
    links = _tsv(output / "division_links.tsv")
    nodes = _tsv(output / "nodes.tsv")
    expected = {}
    for projection in ("modal", "design"):
        signs = np.sign(links[projection + "_bin_shift"])
        expected.update(
            {
                f"{projection}_{name}": int((signs == sign).sum())
                for name, sign in (("backward", -1), ("same_bin", 0), ("forward", 1))
            }
        )
    expected["parent_not_seen"] = int((~links["parent_seen_by_child_first_bin"]).sum())
    expected["nodes_before_modal_bin"] = sum(
        (
            group["bin_start"]
            < group.sort_values(["n_cells", "bin_start"], ascending=[False, True]).iloc[0][
                "bin_start"
            ]
        ).sum()
        for _, group in nodes.groupby("label_set")
    )
    caption = _caption_fields(figures, "fig2_graph")
    assert {key: int(caption[key]) for key in expected} == expected
    assert list(expected.values())[:7] == [1, 3, 6, 6, 2, 2, 3]


def test_figure_1_table(figure_bundle: tuple[Path, Path, Path]) -> None:
    """Compare the support grid rows and values with the node table."""
    output, figures, _ = figure_bundle
    nodes = _tsv(output / "nodes.tsv")
    support = _tsv(figures / "fig1_support.data.tsv")
    assert support["node_id"].is_unique
    assert set(support["node_id"]) == set(nodes["node_id"])
    assert support["founder"].drop_duplicates().tolist() == [
        founder for founder in FIGURE_FOUNDERS if founder in set(nodes["founder"])
    ]
    separates_order = False
    for founder in FIGURE_FOUNDERS:
        group = nodes.loc[nodes["founder"] == founder]
        labels = (
            group.sort_values(["generation", "label_set"])["label_set"].drop_duplicates().tolist()
        )
        separates_order |= labels != sorted(labels)
        actual = support.loc[support["founder"] == founder]
        by_row = actual.sort_values("row").drop_duplicates("label_set")
        assert by_row["label_set"].tolist() == labels
        assert (
            actual["row"].tolist()
            == actual["label_set"].map({label: row for row, label in enumerate(labels)}).tolist()
        )
        assert (
            actual["node_id"].tolist()
            == actual.sort_values(["row", "bin_start"])["node_id"].tolist()
        )
    assert separates_order
    columns = [
        "founder",
        "label_set",
        "generation",
        "tier",
        "n_cells",
        "min_cells_per_batch",
        "bin_start",
    ]
    expected = nodes.set_index("node_id").loc[support["node_id"], columns]
    pd.testing.assert_frame_equal(support.set_index("node_id")[columns], expected)


def test_figure_2_table(figure_bundle: tuple[Path, Path, Path]) -> None:
    """Compare the stacked positions and edge endpoints with the scaffold tables."""
    output, figures, _ = figure_bundle
    graph = _tsv(figures / "fig2_graph.data.tsv")
    nodes = _tsv(output / "nodes.tsv")
    edges = _tsv(output / "persistence_edges.tsv")
    links = _tsv(output / "division_links.tsv")
    assert nodes["founder"].nunique() >= 2
    positions = {}
    offset = 0
    for founder in FIGURE_FOUNDERS:
        group = nodes.loc[nodes["founder"] == founder]
        labels = group.sort_values(["generation", "label_set"])["label_set"].unique()
        order = {label: offset + row for row, label in enumerate(labels)}
        positions.update(
            {
                row.node_id: (row.bin_start, order[row.label_set])
                for row in group.itertuples(index=False)
            }
        )
        offset += len(labels)
    assert graph["kind"].drop_duplicates().tolist() == ["node", "persistence", "division"]
    points = graph.loc[graph["kind"] == "node"].set_index("id")
    assert points.index.tolist() == sorted(positions)
    for node in nodes.itertuples(index=False):
        actual = points.loc[node.node_id]
        assert (actual["x"], actual["y"]) == positions[node.node_id]
        assert (actual["founder"], float(actual["n_cells"]), actual["tier"]) == (
            node.founder,
            node.n_cells,
            node.tier,
        )
    persistence = graph.loc[graph["kind"] == "persistence"].set_index("id")
    division = graph.loc[graph["kind"] == "division"].set_index("id")
    assert persistence.index.tolist() == sorted(edges["edge_id"])
    assert division.index.tolist() == sorted(links["link_id"])
    xy_columns = ["x", "y", "x_to", "y_to"]
    for edge in edges.itertuples(index=False):
        drawn = persistence.loc[edge.edge_id]
        assert tuple(drawn[xy_columns].astype(float)) == (
            *positions[edge.from_node],
            *positions[edge.to_node],
        )
        assert float(drawn["bins_skipped"]) == edge.bins_skipped
    separates_ends = False
    for link in links.itertuples(index=False):
        drawn = tuple(division.loc[link.link_id, xy_columns].astype(float))
        assert drawn == (*positions[link.modal_from_node], *positions[link.modal_to_node])
        if (link.design_from_node, link.design_to_node) != (
            link.modal_from_node,
            link.modal_to_node,
        ):
            assert drawn != (*positions[link.design_from_node], *positions[link.design_to_node])
            separates_ends = True
    assert separates_ends


def _tsv_precision(values: np.ndarray) -> np.ndarray:
    # Atlas TSVs preserve ten significant digits.
    return np.array([float(f"{value:.10g}") for value in values])


def test_figure_3_table(figure_bundle: tuple[Path, Path, Path]) -> None:
    """Recompute both bases, tier C projections and caption statistics with NumPy."""
    output, figures, _ = figure_bundle
    nodes = _tsv(output / "nodes.tsv")
    data = anndata.read_h5ad(output / "large_scaffold.h5ad")
    matrix = data.X[data.obs_names.get_indexer(nodes["node_id"])]
    table = _tsv(figures / "fig3_components.data.tsv")
    caption = _caption_fields(figures, "fig3_components")
    fit = nodes["tier"].isin(("A", "B")).to_numpy()
    assert fit.any() and (~fit).any()
    fit_founders = nodes.loc[fit, "founder"]
    sizes = fit_founders.value_counts()
    expected_weights = {
        "weighted": 1 / (len(sizes) * fit_founders.map(sizes).to_numpy()),
        "unweighted": np.full(fit.sum(), 1 / fit.sum()),
    }
    assert table["basis"].drop_duplicates().tolist() == list(expected_weights)
    pc_names = ["pc1", "pc2", "pc3", "pc4"]
    rendered_pc1 = []
    separates_correlation = False
    for name, weights in expected_weights.items():
        actual = table.loc[table["basis"] == name].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            actual[["node_id", "founder", "tier"]], nodes[["node_id", "founder", "tier"]]
        )
        np.testing.assert_array_equal(actual["in_basis"], fit)
        expected_full_weights = np.zeros(len(fit))
        expected_full_weights[fit] = weights
        np.testing.assert_allclose(
            actual["weight"], _tsv_precision(expected_full_weights), rtol=0, atol=1e-15
        )
        centre = weights @ matrix[fit]
        _, singular, vectors = np.linalg.svd(
            np.sqrt(weights)[:, None] * (matrix[fit] - centre), full_matrices=False
        )
        basis = vectors[:4].copy()
        largest = np.abs(basis).argmax(axis=1)
        basis *= np.sign(basis[np.arange(4), largest])[:, None]
        scores = (matrix - centre) @ basis.T
        np.testing.assert_allclose(actual[pc_names], scores, rtol=1e-9, atol=1e-10)
        assert not np.allclose(actual.loc[~fit, pc_names], 0)
        rendered_pc1.append(actual["pc1"].to_numpy())
        for i, component in enumerate(pc_names):
            key = f"{name}_{component}"
            assert float(caption[f"{key}_variance_share"]) == pytest.approx(
                singular[i] ** 2 / (singular @ singular), rel=1e-9, abs=1e-10
            )
            for column in ("bin_start", "median_counts"):
                on_fit = np.corrcoef(scores[fit, i], nodes.loc[fit, column])[0, 1]
                on_all = np.corrcoef(scores[:, i], nodes[column])[0, 1]
                assert float(caption[f"{key}_r_{column}"]) == pytest.approx(
                    on_fit, rel=1e-9, abs=1e-10
                )
                separates_correlation |= not np.isclose(on_fit, on_all)
    assert not np.allclose(*rendered_pc1)
    assert separates_correlation


def test_figure_4_table(figure_bundle: tuple[Path, Path, Path]) -> None:
    """Compare table values and exercise the batch-floor grouping boundaries."""
    from scripts import atlas_v1_scaffold_figures as figures_script

    output, figures, _ = figure_bundle
    nodes = _tsv(output / "nodes.tsv")
    scale = _tsv(output / "scale_comparison.tsv")
    table = _tsv(figures / "fig4_depth_scale.data.tsv")
    columns = (
        "node_id tier n_cells min_cells_per_batch batch_floor_group one_cell time_median "
        "median_counts median_pooled_counts sf_median_diff cm_median_diff"
    ).split()
    assert list(table.columns) == columns
    source = nodes.merge(
        scale[["node_id", "median_pooled_counts", "sf_median_diff", "cm_median_diff"]],
        on="node_id",
        validate="one_to_one",
    ).sort_values("node_id")
    floor = source["min_cells_per_batch"]
    groups = pd.cut(floor, bins=[0, 1, 4, np.inf], labels=["1", "2-4", "5+"])
    assert groups.nunique() >= 2
    expected = source.assign(
        batch_floor_group=groups.astype(str), one_cell=source["n_cells"].eq(1)
    )[columns].reset_index(drop=True)
    assert table["one_cell"].any() and (~table["one_cell"]).any()
    pd.testing.assert_frame_equal(table, expected, check_dtype=False)

    if not floor.eq(5).any():
        # The shared synthetic root does not distinguish the two upper boundaries.
        ids = [f"N{i:04d}" for i in range(1, 6)]
        boundary_nodes = pd.DataFrame(
            {
                "node_id": ids,
                "tier": ["C", "B", "B", "B", "B"],
                "n_cells": [1, 4, 8, 10, 12],
                "min_cells_per_batch": [1, 2, 4, 5, 6],
                "time_median": [100, 105, 110, 115, 120],
                "median_counts": [30, 35, 40, 45, 50],
            }
        )
        boundary_scale = pd.DataFrame(
            {
                "node_id": ids,
                "median_pooled_counts": [30, 70, 160, 225, 300],
                "sf_median_diff": [0, 0.1, 0.2, 0.3, 0.4],
                "cm_median_diff": [0, -0.1, 0.2, -0.3, 0.4],
            }
        )
        fig, boundary = figures_script._depth(boundary_nodes, boundary_scale)
        try:
            assert boundary["batch_floor_group"].tolist() == ["1", "2-4", "2-4", "5+", "5+"]
        finally:
            figures_script.plt.close(fig)


def test_figure_4_layout(figure_bundle: tuple[Path, Path, Path]) -> None:
    """Keep pooled-count tick labels legible at six-digit depths."""
    from scripts import atlas_v1_scaffold_figures as figures_script

    output, _, _ = figure_bundle
    nodes = _tsv(output / "nodes.tsv")
    scale = _tsv(output / "scale_comparison.tsv")
    scale["median_pooled_counts"] = np.linspace(1, 180_000, len(scale))
    fig, _ = figures_script._depth(nodes, scale)
    try:
        fig.draw_without_rendering()
        ax = fig.axes[1]
        lower, upper = ax.get_xlim()
        tick_bounds = [
            label.get_window_extent()
            for label in ax.get_xticklabels()
            if lower <= label.get_position()[0] <= upper
        ]
        assert len(tick_bounds) >= 2
        assert all(not left.overlaps(right) for left, right in combinations(tick_bounds, 2))
        assert ax.get_xlabel() == "Median pooled counts (thousands)"
    finally:
        figures_script.plt.close(fig)


def test_figure_5_table(figure_bundle: tuple[Path, Path, Path]) -> None:
    """Compare every gene table and caption with the staged node data."""
    output, figures, _ = figure_bundle
    nodes = _tsv(output / "nodes.tsv")
    data = anndata.read_h5ad(output / "large_scaffold.h5ad")
    node_columns = ["node_id", "founder", "label_set", "tier", "time_median"]
    expected = nodes[node_columns].sort_values("node_id").reset_index(drop=True)
    fit = expected["tier"].isin(("A", "B"))
    rows = data.obs_names.get_indexer(expected["node_id"])
    names = data.var["large_elegans_gene_short_name"].to_numpy()
    e_nodes = nodes.loc[nodes["founder"] == "E"]
    e_sentence = "E has no node."
    if not e_nodes.empty:
        n = e_nodes["label_set"].nunique()
        t = e_nodes["time_min"].min()
        e_sentence = f"E has {n} label sets and no cell before {t:g} minutes."
    rendered_values = []
    for gene in GENES[:14]:
        index = np.flatnonzero(names == gene)
        assert len(index) == 1
        column = index[0]
        stem = f"fig5_{gene}"
        table = pd.read_csv(figures / f"{stem}.data.tsv", sep="\t")
        pd.testing.assert_frame_equal(table[node_columns], expected)
        np.testing.assert_allclose(
            table["value"], _tsv_precision(data.X[rows, column]), rtol=0, atol=1e-14
        )
        np.testing.assert_allclose(
            table["se"], _tsv_precision(data.layers["se"][rows, column]), rtol=0, atol=1e-14
        )
        assert not np.allclose(table.loc[fit, "se"], data.layers["cell_mean"][rows[fit], column])
        rendered_values.append(table["value"].to_numpy())
        caption = _caption_fields(figures, stem)
        for founder in FIGURE_FOUNDERS:
            group = nodes.loc[nodes["founder"] == founder]
            assert int(caption[f"nodes_{founder}"]) == len(group)
            assert int(caption[f"cells_{founder}"]) == group["n_cells"].sum()
        assert e_sentence in (figures / f"{stem}.caption.txt").read_text()
    assert not np.allclose(rendered_values[0], rendered_values[1])


def _line_endpoints(axis, style: str) -> set[tuple[float, ...]]:
    return {
        (*line.get_xydata()[0], *line.get_xydata()[-1])
        for line in axis.lines
        if line.get_linestyle() == style
    }


def _legend_labels(legend) -> set[str]:
    return {label.get_text() for label in legend.get_texts()}


def _assert_inside_figure(fig, bounds) -> None:
    assert fig.bbox.contains(*bounds.p0)
    assert fig.bbox.contains(*bounds.p1)


def _figure_legend_labels(fig) -> set[str]:
    assert len(fig.legends) == 1
    assert all(ax.get_legend() is None for ax in fig.axes)
    legend = fig.legends[0]
    bounds = legend.get_window_extent()
    _assert_inside_figure(fig, bounds)
    assert all(not bounds.overlaps(ax.get_window_extent()) for ax in fig.axes)
    return _legend_labels(legend)


def _hollow_offsets(axis) -> list[tuple[float, ...]]:
    from matplotlib.collections import PathCollection

    return sorted(
        tuple(point)
        for artist in axis.collections
        if isinstance(artist, PathCollection) and artist.get_facecolors().size == 0
        for point in artist.get_offsets()
    )


def test_figure_5_layout(figure_bundle: tuple[Path, Path, Path]) -> None:
    """Keep the legend within the image and the founder panels on one time axis."""
    from scripts import atlas_v1_scaffold_figures as figures_script

    output, _, _ = figure_bundle
    nodes = _tsv(output / "nodes.tsv")
    edges = _tsv(output / "persistence_edges.tsv")
    data = anndata.read_h5ad(output / "large_scaffold.h5ad")
    gene = "end-1"
    index = np.flatnonzero(data.var["large_elegans_gene_short_name"].to_numpy() == gene)
    (column,) = index
    fig, _, _ = figures_script._gene(nodes, data, edges, gene, column)
    try:
        fig.draw_without_rendering()
        assert _figure_legend_labels(fig) == {
            "tier C (no SE)",
            "persistence",
            "persistence, bins skipped",
            "first occupied bin",
        }
        assert len(fig.axes) == 5
        widths = [ax.get_position().width for ax in fig.axes]
        np.testing.assert_allclose(widths, max(widths), rtol=0.02, atol=0)
        first = fig.axes[0]
        assert all(ax.get_shared_x_axes().joined(first, ax) for ax in fig.axes)
        start_bins = nodes.groupby("founder")["bin_start"].min()
        later_founder = start_bins.idxmax()
        assert start_bins[later_founder] > start_bins[FIGURE_FOUNDERS[0]]
        later = fig.axes[FIGURE_FOUNDERS.index(later_founder)]
        assert later.get_xlim() == first.get_xlim()
    finally:
        figures_script.plt.close(fig)


@pytest.mark.usefixtures("figure_runner")
def test_figure_5_e_sentence() -> None:
    """Use distinct label sets and the earliest cell to describe founder E."""
    from scripts import atlas_v1_scaffold_figures as figures_script

    nodes = pd.DataFrame(
        [
            ("N0001", "AB", "ABa", "B", 2, 50, 71, 77),
            ("N0002", "E", "Ea", "B", 3, 150, 161.25, 173),
            ("N0003", "E", "Ea", "B", 2, 200, 204, 210),
            ("N0004", "E", "Ep", "C", 1, 150, 184, 184),
        ],
        columns=[
            "node_id",
            "founder",
            "label_set",
            "tier",
            "n_cells",
            "bin_start",
            "time_min",
            "time_median",
        ],
    )
    data = anndata.AnnData(np.array([[2.0], [3.0], [4.0], [5.0]]))
    data.layers["se"] = np.array([[0.2], [0.1], [0.3], [np.nan]])
    edges = pd.DataFrame(columns=["from_node", "to_node", "bins_skipped"])
    fig, _, caption = figures_script._gene(nodes, data, edges, "end-1", 0)
    try:
        assert "E has 2 label sets and no cell before 161.25 minutes." in caption
    finally:
        figures_script.plt.close(fig)


def test_figure_artists(figure_bundle: tuple[Path, Path, Path]) -> None:
    """Check rendered line endpoints, marker fill, expression and error bars."""
    from scripts import atlas_v1_scaffold_figures as figures_script

    output, figures, _ = figure_bundle
    nodes = _tsv(output / "nodes.tsv")
    edges = _tsv(output / "persistence_edges.tsv")
    links = _tsv(output / "division_links.tsv")
    data = anndata.read_h5ad(output / "large_scaffold.h5ad")
    support = _tsv(figures / "fig1_support.data.tsv")
    graph_key = {"persistence", "persistence, bins skipped", "division link (most-populated bins)"}

    fig = figures_script._support_figure(support)
    try:
        fig.draw_without_rendering()
        tier_legends = [
            legend
            for legend in [*fig.legends, *(ax.get_legend() for ax in fig.axes)]
            if legend is not None and legend.get_title().get_text() == "Tier"
        ]
        assert len(tier_legends) == 1
        legend = tier_legends[0]
        assert _legend_labels(legend) == {"A", "B", "C"}
        legend_bounds = legend.get_window_extent()
        _assert_inside_figure(fig, legend_bounds)

        colorbar_axes = [
            ax
            for ax in fig.axes
            if ax.get_xlabel() == "Minimum cells per batch (one scale for all panels)"
        ]
        assert len(colorbar_axes) == 1
        colorbar_ax = colorbar_axes[0]
        colorbar_bounds = colorbar_ax.get_window_extent()
        _assert_inside_figure(fig, colorbar_bounds)
        assert all(
            not colorbar_bounds.overlaps(ax.get_window_extent())
            for ax in fig.axes
            if ax is not colorbar_ax
        )
        panel_axes = [ax for ax in fig.axes if ax not in (legend.axes, colorbar_ax)]
        assert len(panel_axes) == 2 * len(FIGURE_FOUNDERS)
        assert all(not legend_bounds.overlaps(ax.get_window_extent()) for ax in panel_axes)
        assert all(
            not legend_bounds.overlaps(title.get_window_extent())
            for ax in fig.axes
            for title in (ax.title, ax._left_title)
        )
        # The visible gap ends at each panel title and starts below its key's text.
        first_support, first_depth = panel_axes[:2]
        key_bottoms = (legend_bounds.y0, colorbar_ax.get_tightbbox().y0)
        title_tops = (
            first_support._left_title.get_window_extent().y1,
            first_depth.title.get_window_extent().y1,
        )
        assert all(
            0 <= (bottom - top) / fig.dpi < 0.6
            for bottom, top in zip(key_bottoms, title_tops, strict=True)
        )
        tick_labels = [label.get_text() for label in colorbar_ax.get_xticklabels()]
        assert tick_labels and all(label.isdecimal() for label in tick_labels)
    finally:
        figures_script.plt.close(fig)

    graph = pd.read_csv(figures / "fig2_graph.data.tsv", sep="\t")
    fig, _ = figures_script._graph_figure(graph, nodes, links)
    try:
        fig.draw_without_rendering()
        ax = fig.axes[0]
        assert _figure_legend_labels(fig) == {"A", "B", "C", *graph_key}
        for style, mask in (
            ("--", graph["kind"].eq("division")),
            (":", graph["kind"].eq("persistence") & graph["bins_skipped"].gt(0)),
        ):
            expected = {
                tuple(row) for row in graph.loc[mask, ["x", "y", "x_to", "y_to"]].to_numpy()
            }
            assert expected
            assert _line_endpoints(ax, style) == expected
    finally:
        figures_script.plt.close(fig)

    pcs = _tsv(figures / "fig3_components.data.tsv")
    fig, _, _ = figures_script._components(nodes, data, edges, links)
    try:
        fig.draw_without_rendering()
        founders = set(nodes["founder"])
        assert _figure_legend_labels(fig) == {*founders, "tier C (not in the basis)", *graph_key}
        widths = [ax.get_position().width for ax in fig.axes]
        np.testing.assert_allclose(widths, max(widths), rtol=0.02, atol=0)
        panels = [
            ("weighted", 1, 2),
            ("weighted", 3, 4),
            ("unweighted", 1, 2),
            ("unweighted", 3, 4),
        ]
        for ax, (basis, i, j) in zip(fig.axes, panels, strict=True):
            assert (ax.get_title(), ax.get_xlabel(), ax.get_ylabel()) == (
                basis.capitalize(),
                f"PC {i}",
                f"PC {j}",
            )
            points = pcs.loc[pcs["basis"] == basis].set_index("node_id")
            coordinates = [f"pc{i}", f"pc{j}"]
            expected = {
                (
                    *points.loc[row.modal_from_node, coordinates],
                    *points.loc[row.modal_to_node, coordinates],
                )
                for row in links.itertuples(index=False)
            }
            np.testing.assert_allclose(
                sorted(_line_endpoints(ax, "--")), sorted(expected), rtol=1e-9, atol=1e-10
            )
            hollow = points.loc[points["tier"].eq("C"), coordinates].to_numpy()
            assert len(hollow)
            np.testing.assert_allclose(
                _hollow_offsets(ax), sorted(map(tuple, hollow)), rtol=1e-9, atol=1e-10
            )
    finally:
        figures_script.plt.close(fig)

    names = data.var["large_elegans_gene_short_name"].to_numpy()
    genes = ("end-1", "end-3")
    assert not np.allclose(data.X[:, names == genes[0]], data.X[:, names == genes[1]])
    for gene in genes:
        table = pd.read_csv(figures / f"fig5_{gene}.data.tsv", sep="\t")
        (column,) = np.flatnonzero(names == gene)
        assert table["value"].gt(0).any() and table["se"].gt(0).any()
        fig, _, _ = figures_script._gene(nodes, data, edges, gene, column)
        try:
            for founder, ax in zip(FIGURE_FOUNDERS, fig.axes, strict=True):
                group = table.loc[table["founder"] == founder]
                if group.empty:
                    continue
                measured = group.loc[group["tier"].isin(("A", "B"))]
                (container,) = ax.containers
                points, _, (bars,) = container.lines
                np.testing.assert_allclose(
                    points.get_xdata(orig=False), measured["time_median"], rtol=0, atol=1e-12
                )
                measured_rows = data.obs_names.get_indexer(measured["node_id"])
                np.testing.assert_allclose(
                    points.get_ydata(orig=False), data.X[measured_rows, column], rtol=0, atol=1e-12
                )
                segments = np.asarray(bars.get_segments()).reshape(-1, 2, 2)
                np.testing.assert_allclose(
                    (segments[:, 1, 1] - segments[:, 0, 1]) / 2,
                    data.layers["se"][measured_rows, column],
                    rtol=0,
                    atol=1e-12,
                )
                hollow = group.loc[group["tier"] == "C"]
                hollow_rows = data.obs_names.get_indexer(hollow["node_id"])
                expected_hollow = sorted(
                    zip(hollow["time_median"], data.X[hollow_rows, column], strict=True)
                )
                np.testing.assert_allclose(_hollow_offsets(ax), expected_hollow, rtol=0, atol=1e-12)
                first_bin = nodes.loc[nodes["founder"] == founder, "bin_start"].min()
                assert _line_endpoints(ax, "--") == {(first_bin, 0, first_bin, 1)}
        finally:
            figures_script.plt.close(fig)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("missing", "no scaffold run record"),
        ("multiple", "several scaffold run records"),
        ("hash", "output hash mismatch"),
        ("exists", "figures folder exists"),
        ("missing_gene", "gene name not found"),
        ("multiple_gene", "gene name not unique"),
        ("unknown_founder", "founder outside .*: \\['P'\\]"),
    ],
)
def test_figure_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    figure_runner: Callable,
    case: str,
    message: str,
) -> None:
    """Require a matching record, untouched outputs, a new destination and valid inputs."""
    if case in ("missing_gene", "multiple_gene"):
        genes = GENES.copy()
        if case == "missing_gene":
            genes[0] = "other"
        else:
            genes[-1] = "end-1"
        monkeypatch.setitem(globals(), "GENES", genes)
    output, record = _run(tmp_path)
    figures = tmp_path / "figures"
    if case == "missing":
        record.unlink()
    elif case == "multiple":
        (record.parent / "20000101T000000Z_atlas_v1_scaffold.json").write_bytes(record.read_bytes())
    elif case == "hash":
        with (output / "summary.tsv").open("a") as handle:
            handle.write("\n")
    elif case == "exists":
        figures.mkdir()
    elif case == "unknown_founder":
        nodes_path = output / "nodes.tsv"
        nodes = _tsv(nodes_path)
        nodes.loc[nodes["founder"] == "C", "founder"] = "P"
        nodes.to_csv(nodes_path, sep="\t", index=False)
        provenance = json.loads(record.read_text())
        for entry in provenance["outputs"]:
            if (PROJECT_ROOT / entry["path"]).resolve() == nodes_path.resolve():
                entry["sha256"] = sha256_file(nodes_path)
                break
        else:
            pytest.fail("nodes.tsv not found in the scaffold run record")
        record.write_text(json.dumps(provenance))
    with pytest.raises(DataContractError, match=message):
        figure_runner(output, record.parent, figures)
    if case == "unknown_founder":
        assert not figures.exists()
