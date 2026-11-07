"""Check generated h5ad outputs when upstream mappings permit their construction."""

from __future__ import annotations

import json
from pathlib import Path

import anndata
import pandas as pd
import pytest

from lgi.h5ad_schema import validate_adata
from lgi.io_tintori import read_table_s1
from lgi.paths import PROJECT_ROOT, RUNS_DIR
from lgi.provenance import sha256_file

pytestmark = pytest.mark.data


def test_generated_h5ad_files_validate(derived_file) -> None:
    """Check all three generated h5ad files and their schema (T5.6)."""
    for dataset in ("tintori", "cole", "large"):
        path = derived_file(f"h5ad/{dataset}.h5ad")
        validate_adata(anndata.read_h5ad(path), dataset)


def test_h5ad_counts_and_matrix_checks(derived_file) -> None:
    """Check T5.6 gene, platform, label, QC, and Large matrix counts."""
    adata = {
        dataset: anndata.read_h5ad(derived_file(f"h5ad/{dataset}.h5ad"))
        for dataset in ("tintori", "cole", "large")
    }
    assert {dataset: value.n_vars for dataset, value in adata.items()} == {
        "tintori": 31071,
        "cole": 20078,
        "large": 19984,
    }
    assert int((adata["large"].obs["platform"].astype(str) == "10x_v3").sum()) == 25011
    assert int((~adata["cole"].obs["qc_pass"].astype(bool)).sum()) == 26

    labels = adata["tintori"].obs["label_raw"].astype(str).value_counts().to_dict()
    expected_labels = {
        **{
            label: 5
            for label in (
                "P0",
                "AB",
                "P1",
                "ABa",
                "ABp",
                "EMS",
                "P2",
                "ABal",
                "ABar",
                "ABpl",
                "ABpr",
                "E",
                "C",
                "P3",
            )
        },
        "MS": 4,
        "ABalx": 10,
        "ABarx": 12,
        "ABplx": 11,
        "ABprx": 12,
        "Cx1": 5,
        "Cx2": 6,
        "D": 6,
        "Ea": 4,
        "Ep": 6,
        "MSx1": 5,
        "MSx2": 7,
        "P4": 6,
    }
    assert labels == expected_labels

    checks = adata["large"].uns["large_matrix_checks"]
    assert {key: int(checks[key]) for key in checks} == {
        "n_entries_total": 361532011,
        "n_entries_kept": 94058903,
        "n_explicit_zeros_kept": 1968042,
        "nnz_after_eliminate": 92090861,
        "max_value": 9423,
        "cb_unique_count_sum": 0,
        "n_colsum_equal_numi": 106388,
    }


def test_h5ad_provenance_matches_manifest(derived_file, raw_file) -> None:
    """Check ordered h5ad provenance paths and manifest hashes (T5.6, S2)."""
    manifest = pd.read_csv(raw_file("MANIFEST.tsv"), sep="\t", dtype=str)
    manifest_sha = dict(zip(manifest["dest"], manifest["sha256"], strict=True))
    adata = {
        dataset: anndata.read_h5ad(derived_file(f"h5ad/{dataset}.h5ad"))
        for dataset in ("tintori", "cole", "large")
    }
    expected_paths = {
        "cole": [
            "cole2024/table_s1_characteristics.docx",
            "cole2024/table_s4_inferred_states.docx",
            "cole2024/table_s5_state_assignments.xlsx",
            "cole2024/GSE83523_family.soft.gz",
            "cole2024/GSE83523_CE_blastomeres_rawcounts.txt.gz",
        ],
        "large": [
            "large2025/GSE292756_cell_annotations.csv.gz",
            "large2025/GSE292756_gene_annotations.csv.gz",
            "large2025/GSE292756_expression_matrix.mtx.gz",
        ],
    }
    for dataset, value in adata.items():
        provenance = value.uns["provenance"]
        paths = [str(path) for path in list(provenance["input_paths"])]
        hashes = [str(sha256) for sha256 in list(provenance["input_sha256"])]
        assert len(paths) == len(hashes)
        assert [manifest_sha[path] for path in paths] == hashes
        if dataset in expected_paths:
            assert paths == expected_paths[dataset]
    tintori_paths = [str(path) for path in list(adata["tintori"].uns["provenance"]["input_paths"])]
    assert tintori_paths[0] == "tintori2016/table_s1_samples.xls"
    assert len(tintori_paths) == 165
    usable = set(
        read_table_s1(raw_file("tintori2016/table_s1_samples.xls"))
        .loc[lambda frame: frame["Usable Quality?"] == "Yes", "NCBI GEO accession"]
        .astype(str)
    )
    assert {Path(path).name.split("_", 1)[0] for path in tintori_paths[1:]} == usable


def test_exclusion_tables_have_pinned_counts_and_order(derived_file) -> None:
    """Check T5.7 entity/reason counts, totals, and source ordering."""
    expected = {
        "tintori": {("sample", "usable_quality:No"): 55},
        "cole": {("raw_column", "not_in_table_s5"): 1441},
        "large": {
            ("cell", "species:C.briggsae"): 182986,
            ("cell", "genotype:mec-3"): 46552,
            ("cell", "genotype:ceh-9"): 45747,
            ("cell", "genotype:M03D44"): 37363,
            ("cell", "filter:doublet"): 4739,
            ("cell", "filter:damaged"): 1399,
            ("gene_row", "no_elegans_id"): 7154,
        },
    }
    for dataset, counts in expected.items():
        table = pd.read_csv(
            derived_file(f"h5ad/{dataset}_excluded.tsv"),
            sep="\t",
            dtype=str,
            keep_default_na=False,
        )
        assert len(table) == sum(counts.values())
        assert table[["entity", "source_id"]].values.tolist() == sorted(
            table[["entity", "source_id"]].values.tolist()
        )
        actual = table.groupby(["entity", "reason"], sort=False).size().to_dict()
        assert actual == counts


def test_build_h5ad_run_record_inputs(raw_file) -> None:
    """Check the latest build_h5ad run-record inputs and hashes (T0.2, L2a)."""
    run_paths = sorted(RUNS_DIR.glob("*_build_h5ad.json"))
    if not run_paths:
        pytest.skip("missing *_build_h5ad.json run record")
    record = json.loads(run_paths[-1].read_text(encoding="utf-8"))
    inputs = record["inputs"]

    assert len(inputs) == 177
    paths = [item["path"] for item in inputs]
    assert sum(path.startswith("data/raw/tintori2016/rpkm/") for path in paths) == 164
    assert sum(path.startswith("data/raw/") for path in paths) == 174
    assert sum(path.startswith("data/derived/genes/") for path in paths) == 3
    assert all(not Path(path).is_absolute() for path in paths)

    manifest = pd.read_csv(raw_file("MANIFEST.tsv"), sep="\t", dtype=str, keep_default_na=False)
    manifest_sha = dict(zip(manifest["dest"], manifest["sha256"], strict=True))
    for item in inputs:
        path = item["path"]
        if path.startswith("data/raw/"):
            assert item["sha256"] == manifest_sha[path.removeprefix("data/raw/")]
        elif path.startswith("data/derived/genes/"):
            assert item["sha256"] == sha256_file(PROJECT_ROOT / path)
