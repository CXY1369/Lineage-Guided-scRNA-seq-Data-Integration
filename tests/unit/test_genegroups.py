"""Test deterministic marker mapping, expression groups, and deciles."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lgi.errors import DataContractError
from lgi.genegroups import deciles, gene_groups, hash_unit, map_names, read_literature_markers


def test_hash_unit_is_salted_and_deterministic() -> None:
    """Check E4's pinned salted hash value and argument-only dependence."""
    assert hash_unit("WBGene00000001") == 0.8508236356444473
    assert hash_unit("WBGene00000001") == hash_unit("WBGene00000001")
    assert hash_unit("WBGene00000001") != hash_unit("WBGene00000002")


def test_read_literature_markers_reads_the_first_column_of_the_docx_table(tmp_path: Path) -> None:
    """Check E6's standard-library DOCX table parser and header skipping."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
      <w:body><w:tbl>
        <w:tr><w:tc><w:p><w:r><w:t>Gene</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>PMID</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Title</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Reference</w:t></w:r></w:p></w:tc></w:tr>
        <w:tr><w:tc><w:p><w:r><w:t>g-1</w:t></w:r></w:p></w:tc><w:tc/><w:tc/><w:tc/></w:tr>
        <w:tr><w:tc><w:p><w:r><w:t>g-2</w:t></w:r></w:p></w:tc><w:tc/><w:tc/><w:tc/></w:tr>
      </w:tbl></w:body>
    </w:document>"""
    path = tmp_path / "markers.docx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", xml)

    assert read_literature_markers(path) == ["g-1", "g-2"]


def test_map_names_requires_exactly_one_live_gene() -> None:
    """Check E5's sequence/public-name mapping and zero-or-multiple errors."""
    ws290 = pd.DataFrame(
        {
            "wbgene": ["W1", "W2", "W3"],
            "public_name": ["pub-1", "", "dup"],
            "sequence_name": ["seq-1", "missing", "dup"],
            "status": ["Live", "Dead", "Live"],
        }
    )

    assert map_names(["pub-1", "seq-1", "dup"], ws290) == {
        "pub-1": "W1",
        "seq-1": "W1",
        "dup": "W3",
    }
    with pytest.raises(DataContractError, match="unmapped"):
        map_names(["missing"], ws290)
    ambiguous = pd.concat([ws290, ws290.iloc[[2]].assign(wbgene="W4")], ignore_index=True)
    with pytest.raises(DataContractError, match="multiple"):
        map_names(["dup"], ambiguous)


def test_deciles_break_equal_levels_by_wbgene() -> None:
    """Check E21's 1-based ten-decile rank formula and WBGene tie-break."""
    wbgenes = [f"W{i:02d}" for i in range(25, 0, -1)]
    result = deciles(np.ones(25), wbgenes)
    expected_by_gene = {f"W{i:02d}": 1 + (10 * (i - 1)) // 25 for i in range(1, 26)}
    expected = np.asarray([expected_by_gene[gene] for gene in wbgenes], dtype=np.int64)
    np.testing.assert_array_equal(result, expected)
    assert set(result) == set(range(1, 11))


def test_gene_groups_orders_all_three_evaluation_reasons() -> None:
    """Check E3/E5's expression threshold and global evaluation reason order."""
    wbgenes = ["WBGene00000012", "WBGene00000013", "WBGene00000014"]
    ws290 = pd.DataFrame(
        {
            "wbgene": wbgenes,
            "public_name": ["g1", "g2", "g3"],
            "sequence_name": ["s1", "s2", "s3"],
            "status": ["Live"] * 3,
        }
    )
    max_means = pd.DataFrame(
        {
            "max_mean_tintori_tc": [0.5, 0.49, np.nan],
            "max_mean_cole_tc": [0.5, 0.51, np.nan],
            "max_mean_cole_cl": [0.5, np.nan, 0.6],
            "max_mean_large_cl": [0.5, np.nan, 0.6],
        },
        index=wbgenes,
    )
    result = gene_groups(
        ws290,
        max_means,
        {wbgenes[0], wbgenes[1]},
        {wbgenes[0], wbgenes[2]},
        {wbgenes[0]},
        {wbgenes[0]},
        pd.Series([False, False, True], index=wbgenes, dtype="boolean"),
        pd.Series([False, False, pd.NA], index=wbgenes, dtype="boolean"),
    ).set_index("wbgene")

    assert bool(result.loc[wbgenes[0], "expressed_tc"])
    assert not bool(result.loc[wbgenes[1], "expressed_tc"])
    assert result.loc[wbgenes[0], "eval_reason"] == "v6_candidate;negative_control;held_out"
    assert result.loc[wbgenes[0], "group_tc"] == "evaluation"
    assert bool(result.loc[wbgenes[2], "no_tc_primary_anchor"])
    assert pd.isna(result.loc[wbgenes[2], "late_tc"])
