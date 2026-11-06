"""Check WS290 and dataset mapping counts against pinned raw data."""

from __future__ import annotations

import gzip

import pandas as pd
import pytest

from lgi.genes import read_dataset_gene_list, read_gene_mapping, read_ws290_gene_ids
from lgi.paths import RAW_DIR

pytestmark = pytest.mark.data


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
    with gzip.open(
        raw_file("wormbase/c_elegans.PRJNA13758.WS290.gene_product_info.gpi2.gz"), "rt"
    ) as handle:
        gene_lines = sum(
            not line.startswith("!") and line.rstrip("\n").split("\t")[4] == "gene"
            for line in handle
        )
    assert gene_lines == 49175


def test_mapping_outputs_have_pinned_summary_counts(derived_file) -> None:
    """Check T4.4 mapping rows, reasons, rules, duplicates, and collision counts."""
    summary = pd.read_csv(derived_file("genes/mapping_summary.tsv"), sep="\t")
    expected = {
        "tintori": {
            "n_rows": 31383,
            "n_kept": 31071,
            "reason_ambiguous": 0,
            "reason_not_live": 41,
            "reason_unmapped": 257,
            "reason_duplicate_target": 14,
            "rule_wbgene": 1321,
            "rule_public": 8889,
            "rule_sequence": 20695,
            "rule_synonym": 189,
            "rule_dead_name": 32,
            "rule_none": 257,
            "n_dead_name_collision": 0,
        },
        "cole": {
            "n_rows": 20687,
            "n_kept": 20078,
            "reason_ambiguous": 3,
            "reason_not_live": 47,
            "reason_unmapped": 555,
            "reason_duplicate_target": 4,
            "rule_wbgene": 0,
            "rule_public": 1,
            "rule_sequence": 20080,
            "rule_synonym": 4,
            "rule_dead_name": 47,
            "rule_none": 555,
            "n_dead_name_collision": 0,
        },
        "large": {
            "n_rows": 19984,
            "n_kept": 19984,
            "reason_ambiguous": 0,
            "reason_not_live": 0,
            "reason_unmapped": 0,
            "reason_duplicate_target": 0,
            "rule_wbgene": 19984,
            "rule_public": 0,
            "rule_sequence": 0,
            "rule_synonym": 0,
            "rule_dead_name": 0,
            "rule_none": 0,
            "n_dead_name_collision": 0,
        },
    }
    assert summary["dataset"].tolist() == ["tintori", "cole", "large"]
    for dataset, values in expected.items():
        row = summary.loc[summary["dataset"] == dataset].iloc[0]
        for column, value in values.items():
            assert int(row[column]) == value, f"{dataset} {column}"

    mappings = {
        dataset: read_gene_mapping(derived_file(f"genes/mapping_{dataset}.tsv"))
        for dataset in expected
    }
    for dataset, mapping in mappings.items():
        assert len(mapping) == expected[dataset]["n_rows"]
        kept = mapping.loc[mapping["keep"], "wbgene"]
        assert kept.is_unique
        assert not mapping["dead_name_collision"].any()

    cole = mappings["cole"]
    cla = cole.loc[cole["wbgene"] == "WBGene00018468"]
    assert cla.loc[cla["keep"], "identifier"].tolist() == ["F45E4.3"]
    assert set(cla.loc[~cla["keep"], "identifier"]) == {"F32E10.7", "F45E4.4"}
    assert int(mappings["tintori"]["reason"].eq("duplicate_target").sum()) == 14
    assert int(mappings["cole"]["reason"].eq("duplicate_target").sum()) == 4
