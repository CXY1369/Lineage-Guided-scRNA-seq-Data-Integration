"""Check raw-data contracts for Tintori, Cole, and Large readers."""

from __future__ import annotations

import pytest

from lgi.io_cole import (
    MISALIGNED_CELL_COUNT,
    MISALIGNED_EMBRYOS,
    filter_misaligned_cells,
    read_raw_counts,
    read_s1,
    read_s4,
    read_s5,
)
from lgi.io_large import read_cell_annotations, read_mtx_header, select_backbone
from lgi.io_tintori import read_rpkm_file, read_table_s1
from lgi.paths import RAW_DIR

pytestmark = pytest.mark.data


def test_tintori_raw_reader_counts(raw_file) -> None:
    """Check N11 and N12 Tintori source counts (T5.2/T5.6)."""
    table = read_table_s1(raw_file("tintori2016/table_s1_samples.xls"))
    assert len(table) == 219
    assert int((table["Usable Quality?"] == "Yes").sum()) == 164
    reference = sorted((RAW_DIR / "tintori2016/rpkm").glob("*_RPKM.txt.gz"))[0]
    assert len(read_rpkm_file(reference)) == 31383


def test_cole_metadata_and_misalignment_counts(raw_file) -> None:
    """Check N13, N14, and N16 Cole metadata and closed QC report (T5.3/T5.6)."""
    s1 = read_s1(raw_file("cole2024/table_s1_characteristics.docx"))
    s4 = read_s4(raw_file("cole2024/table_s4_inferred_states.docx"))
    s5 = read_s5(raw_file("cole2024/table_s5_state_assignments.xlsx"))
    counts = read_raw_counts(raw_file("cole2024/GSE83523_CE_blastomeres_rawcounts.txt.gz"))
    assert len(s1) == 38
    assert len(s4) == 119
    assert len(s5) == 840
    _, report = filter_misaligned_cells(s5, counts)
    assert report["removed_embryos"] == list(MISALIGNED_EMBRYOS)
    assert len(report["out_of_range_cells"]) == MISALIGNED_CELL_COUNT
    assert sum(str(value) in MISALIGNED_EMBRYOS for value in s5["Embryo ID"]) == 26


def test_large_annotation_and_matrix_header_counts(raw_file) -> None:
    """Check N4, N5, N6, and N9 without loading the Large matrix body (T5.4/T5.6)."""
    annotations = read_cell_annotations(raw_file("large2025/GSE292756_cell_annotations.csv.gz"))
    backbone = select_backbone(annotations)
    assert len(annotations) == 425174
    assert len(backbone) == 106388
    assert int((annotations.iloc[backbone]["smoothed.embryo.time"] <= 0).sum()) == 144
    assert read_mtx_header(raw_file("large2025/GSE292756_expression_matrix.mtx.gz")) == (
        27138,
        425174,
        361532011,
    )
