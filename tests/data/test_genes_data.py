"""Check WS290 and dataset mapping counts against pinned raw data."""

from __future__ import annotations

import gzip

import pandas as pd

from lgi.genes import read_dataset_gene_list, read_ws290_gene_ids
from lgi.paths import RAW_DIR


def test_ws290_and_input_gene_counts(raw_file) -> None:
    """Check N10, N12, N15, and N18 source counts (T4.4)."""
    gene_ids = read_ws290_gene_ids(raw_file("wormbase/c_elegans.PRJNA13758.WS290.geneIDs.txt.gz"))
    assert int((gene_ids["status"] == "Live").sum()) == 49175
    large = pd.read_csv(
        raw_file("large2025/GSE292756_gene_annotations.csv.gz"),
        usecols=["elegans_id"],
        dtype=str,
        keep_default_na=False,
    )
    assert int((large["elegans_id"] != "NA").sum()) == 19984
    assert len(read_dataset_gene_list("tintori", RAW_DIR)) == 31383
    assert len(read_dataset_gene_list("cole", RAW_DIR)) == 20687
    assert len(read_dataset_gene_list("large", RAW_DIR)) == 19984
    header = pd.read_csv(
        raw_file("cole2024/GSE83523_CE_blastomeres_rawcounts.txt.gz"),
        sep="\t",
        index_col=0,
        nrows=0,
    )
    assert header.shape[1] == 2281
    with gzip.open(raw_file("wormbase/c_elegans.PRJNA13758.WS290.gene_product_info.gpi2.gz"), "rt") as handle:
        gene_lines = sum(not line.startswith("!") and line.rstrip("\n").split("\t")[4] == "gene" for line in handle)
    assert gene_lines == 49175


def test_mapping_outputs_have_pinned_summary_counts(derived_file) -> None:
    """Check N19–N21 and pinned rule counts from generated mapping tables (T4.4)."""
    summary = pd.read_csv(derived_file("genes/mapping_summary.tsv"), sep="\t")
    assert summary[["dataset", "n_rows", "n_kept"]].to_dict("records") == [
        {"dataset": "tintori", "n_rows": 31383, "n_kept": 31071},
        {"dataset": "cole", "n_rows": 20687, "n_kept": 20078},
        {"dataset": "large", "n_rows": 19984, "n_kept": 19984},
    ]
    assert summary.loc[summary["dataset"] == "tintori", "n_dead_name_collision"].item() == 0
    assert summary.loc[summary["dataset"] == "cole", "n_dead_name_collision"].item() == 0
    assert summary.loc[summary["dataset"] == "large", "n_dead_name_collision"].item() == 0
