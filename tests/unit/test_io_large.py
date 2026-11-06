"""Test streamed MatrixMarket column selection."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from lgi.errors import DataContractError
from lgi.io_large import read_mtx_columns

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures"


def _gz_fixture(source: Path, destination: Path) -> None:
    destination.write_bytes(gzip.compress(source.read_bytes()))


def test_read_mtx_columns_selects_cells_and_eliminates_zero(tmp_path: Path) -> None:
    """Check MatrixMarket orientation, filtering, sums, and explicit zero handling (T5.6)."""
    source = FIXTURE_DIR / "tiny.mtx"
    path = tmp_path / "tiny.mtx.gz"
    _gz_fixture(source, path)
    matrix, sums, stats = read_mtx_columns(
        path, np.array([0, 1, 2, 4], dtype=np.int64), chunk_rows=2
    )

    expected = sp.csr_matrix(
        np.array([[2, 0, 0, 0], [0, 0, 0, 0], [0, 3, 0, 0], [0, 0, 4, 0]], dtype=np.int32)
    )
    assert (matrix != expected).nnz == 0
    np.testing.assert_array_equal(sums, np.array([2, 0, 3, 4], dtype=np.int64))
    assert stats == {
        "n_entries_total": 5,
        "n_entries_kept": 4,
        "n_explicit_zeros_kept": 1,
        "nnz_after_eliminate": 3,
        "max_value": 5,
    }


def test_read_mtx_columns_rejects_duplicate_kept_coordinate(tmp_path: Path) -> None:
    """Check duplicate kept MatrixMarket coordinates raise DataContractError (T5.6)."""
    source = FIXTURE_DIR / "tiny_duplicate.mtx"
    path = tmp_path / "duplicate.mtx.gz"
    _gz_fixture(source, path)

    with pytest.raises(DataContractError, match="duplicate"):
        read_mtx_columns(path, np.array([0], dtype=np.int64), chunk_rows=1)
