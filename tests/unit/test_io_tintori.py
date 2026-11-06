"""Test Tintori RPKM parsing contracts."""

from __future__ import annotations

from pathlib import Path

import pytest

from lgi.errors import DataContractError
from lgi.io_tintori import read_rpkm_file


def test_read_rpkm_file_rejects_non_integer_reads(tmp_path: Path) -> None:
    """Check that non-integer read counts raise DataContractError (T5.6)."""
    path = tmp_path / "bad.txt"
    path.write_text("gene\t1.5\t10\t2.0\n", encoding="utf-8")

    with pytest.raises(DataContractError, match="integers"):
        read_rpkm_file(path)


def test_read_rpkm_file_rejects_five_columns(tmp_path: Path) -> None:
    """Check that every RPKM row must contain exactly four columns (T5.2)."""
    path = tmp_path / "five_columns.txt"
    path.write_text("gene\t1\t10\t2.0\textra\n", encoding="utf-8")

    with pytest.raises(DataContractError, match="expected 4"):
        read_rpkm_file(path)
