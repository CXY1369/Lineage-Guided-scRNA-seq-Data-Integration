"""Check the Tintori 16-cell completeness result when h5ad outputs exist."""

from __future__ import annotations

import pandas as pd


def test_tintori_complete_embryos_are_r1_and_r3(derived_file) -> None:
    """Check N17's two complete Tintori 16-cell embryos (T6)."""
    path = derived_file("qc/tintori_16cell_completeness.tsv")
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    assert table.loc[table["complete"] == "true", "embryo_id"].tolist() == ["T16_r1", "T16_r3"]
