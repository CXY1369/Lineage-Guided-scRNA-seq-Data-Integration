"""Test WS290 name indexes and mapping rules."""

from __future__ import annotations

import gzip
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal

from lgi.genes import (
    NameIndex,
    build_name_index,
    map_dataset_genes,
    map_identifier,
    read_gene_mapping,
    read_ws290_gene_ids,
    read_ws290_synonyms,
    summarize_mapping,
    write_gene_mapping,
)


def _index() -> NameIndex:
    ws290 = pd.DataFrame(
        [
            ["6239", "WBGene00000001", "pub", "SEQ1", "Live", "protein", "SEQ1"],
            ["6239", "WBGene00000002", "", "SEQ2", "Live", "protein", "SEQ2"],
            ["6239", "WBGene00000003", "dead", "DEAD1", "Dead", "protein", "DEAD1"],
            ["6239", "WBGene00000004", "dup", "DUP1", "Live", "protein", "DUP1"],
            ["6239", "WBGene00000005", "dup", "DUP2", "Live", "protein", "DUP2"],
        ],
        columns=[
            "taxon_id",
            "wbgene",
            "public_name",
            "sequence_name",
            "status",
            "biotype",
            "ws290_name",
        ],
    )
    synonyms = pd.DataFrame(
        [["WBGene00000001", "syn"], ["WBGene00000002", "old"], ["WBGene00000002", "DUP1"]],
        columns=["wbgene", "synonym"],
    )
    return build_name_index(ws290, synonyms)


def test_map_identifier_covers_rules_and_dead_collision() -> None:
    """Check empty, WBGene, name, ambiguity, dead, and unmapped rules (T4.4)."""
    index = _index()

    assert map_identifier("  ", index).reason == "empty"
    assert map_identifier("WBGene00000001", index).rule == "wbgene"
    assert map_identifier("WBGene00000003", index).reason == "not_live"
    assert map_identifier("WBGene00000099", index).reason == "unknown_wbgene"
    assert map_identifier("pub", index).rule == "public"
    assert map_identifier("SEQ2", index).rule == "sequence"
    assert map_identifier("old", index).rule == "synonym"
    assert map_identifier("dead", index).reason == "not_live"
    assert map_identifier("unknown", index).reason == "unmapped"
    assert map_identifier("dup", index).reason == "ambiguous"
    assert map_identifier("DUP1", index).dead_name_collision is False


def test_first_matching_index_wins_over_later_unique_index() -> None:
    """Check an ambiguous public name stops before a unique synonym (T4.4)."""
    index = _index()
    index = NameIndex(
        **{
            **index.__dict__,
            "by_public": {"hit": frozenset({"WBGene00000001", "WBGene00000002"})},
            "by_synonym": {"hit": frozenset({"WBGene00000001"})},
        }
    )

    result = map_identifier("hit", index)

    assert (result.rule, result.reason) == ("public", "ambiguous")


def test_dead_name_collision_is_recorded_for_synonym_mapping() -> None:
    """Check that a live synonym matching a dead name is marked for review (T4.4)."""
    index = _index()
    index = NameIndex(
        **{**index.__dict__, "dead_names": {"syn": frozenset({"WBGene00000003"})}}
    )

    result = map_identifier("syn", index)

    assert result.wbgene == "WBGene00000001"
    assert result.dead_name_collision is True


def test_duplicate_target_priority_prefers_sequence_over_synonym() -> None:
    """Check duplicate-target priority when no identifier equals ws290_name (T4.4)."""
    index = _index()
    index = NameIndex(
        **{
            **index.__dict__,
            "ws290_name": {**index.ws290_name, "WBGene00000001": "canonical"},
        }
    )

    frame = map_dataset_genes(["syn", "SEQ1"], index)

    assert bool(frame.loc[1, "keep"])
    assert frame.loc[0, "reason"] == "duplicate_target"


def test_read_ws290_gene_ids_falls_back_to_sequence_name(tmp_path: Path) -> None:
    """Check ws290_name uses sequence_name when public_name is empty (T4.1)."""
    path = tmp_path / "geneIDs.txt.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("6239,WBGene00000001,,SEQ1,Live,protein\n")

    result = read_ws290_gene_ids(path)

    assert result.loc[0, "ws290_name"] == "SEQ1"


def test_duplicate_target_priority_and_round_trip(tmp_path) -> None:
    """Check duplicate winner rules and mapping TSV round-trip (T4.4)."""
    index = _index()
    frame = map_dataset_genes(["SEQ2", "old", "DUP1", "DUP1"], index)
    assert bool(frame.loc[0, "keep"])
    assert not bool(frame.loc[1, "keep"])
    assert bool(frame.loc[2, "keep"])
    assert frame.loc[3, "reason"] == "duplicate_target"
    path = tmp_path / "mapping.tsv"
    write_gene_mapping(frame, path)
    assert_frame_equal(read_gene_mapping(path), frame)
    assert summarize_mapping(frame, "test")["n_rows"] == 4


def test_read_ws290_synonyms_skips_non_gene_object_ids(tmp_path: Path) -> None:
    """Check that valid transcript rows are ignored before object-ID validation (T4.1)."""
    path = tmp_path / "gene_product_info.gpi2.gz"
    transcript = "\t".join(
        ["WB:2L52.1a", "x", "x", "transcript_name", "transcript", "x", "x", "x", "x", "x", "x"]
    )
    gene = "\t".join(
        ["WB:WBGene00000001", "x", "x", "synonym", "gene", "x", "x", "x", "x", "x", "x"]
    )
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(f"{transcript}\n{gene}\n")

    result = read_ws290_synonyms(path)

    assert result.to_dict("records") == [{"wbgene": "WBGene00000001", "synonym": "synonym"}]
