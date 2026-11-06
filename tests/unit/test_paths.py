"""Test project path validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from lgi.paths import require_file


def test_require_file_returns_existing_path(tmp_path: Path) -> None:
    """Check that require_file returns an existing regular file unchanged (T0.6)."""
    path = tmp_path / "present.txt"
    path.write_text("ok", encoding="utf-8")

    assert require_file(path) == path


def test_require_file_names_missing_path(tmp_path: Path) -> None:
    """Check that require_file reports a missing path in FileNotFoundError (T0.6)."""
    path = tmp_path / "missing.txt"

    with pytest.raises(FileNotFoundError, match=str(path)):
        require_file(path)
