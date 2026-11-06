"""Test the single TSV writer used by phase 0a."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lgi.errors import DataContractError
from lgi.tables import write_tsv


def test_write_tsv_formats_bool_nullable_int_and_float(tmp_path: Path) -> None:
    """Check phase 0a TSV formatting and preservation of the input frame (T0.7)."""
    frame = pd.DataFrame(
        {
            "flag": pd.Series([True, False], dtype=bool),
            "count": pd.Series([3, pd.NA], dtype="Int64"),
            "value": pd.Series([1.23456789, np.nan], dtype="float64"),
        }
    )
    original_dtype = frame["flag"].dtype
    path = tmp_path / "nested" / "table.tsv"

    write_tsv(frame, path)

    assert path.read_text(encoding="utf-8") == (
        "flag\tcount\tvalue\ntrue\t3\t1.23456789\nfalse\t\t\n"
    )
    assert frame["flag"].dtype == original_dtype
    assert frame["count"].dtype == pd.Int64Dtype()


def test_write_tsv_formats_categorical_bool(tmp_path: Path) -> None:
    """Check that a categorical boolean column uses lowercase boolean text (T0.7)."""
    frame = pd.DataFrame({"flag": pd.Series(pd.Categorical([True, False]))})

    write_tsv(frame, tmp_path / "table.tsv")

    assert (tmp_path / "table.tsv").read_text(encoding="utf-8") == "flag\ntrue\nfalse\n"


def test_write_tsv_rejects_bool_values_in_object_column(tmp_path: Path) -> None:
    """Check that mixed object columns containing booleans raise DataContractError (T0.7)."""
    frame = pd.DataFrame({"mixed": [True, None]})

    with pytest.raises(DataContractError, match="mixed"):
        write_tsv(frame, tmp_path / "table.tsv")
