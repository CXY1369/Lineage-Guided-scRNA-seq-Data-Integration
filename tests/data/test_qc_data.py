"""Check the Tintori 16-cell completeness result when h5ad outputs exist."""

from __future__ import annotations

import pandas as pd
import pytest

pytestmark = pytest.mark.data


def test_tintori_16_cell_counts_and_completeness(derived_file) -> None:
    """Check N17's 16-tube and complete Tintori embryos and text booleans (T6)."""
    path = derived_file("qc/tintori_16cell_completeness.tsv")
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    assert table.loc[table["n_tubes"] == "16", "embryo_id"].tolist() == ["T16_r1", "T16_r3"]
    assert table.loc[table["complete"] == "true", "embryo_id"].tolist() == ["T16_r1"]
    r3 = table.loc[table["embryo_id"] == "T16_r3"].iloc[0]
    assert r3["missing_labels"] == "MSx1"
    assert r3["excess_labels"] == "MSx2"
