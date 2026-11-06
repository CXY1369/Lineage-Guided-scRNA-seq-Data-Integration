"""Provide factories for optional raw and derived data files."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from lgi.paths import DERIVED_DIR, RAW_DIR


@pytest.fixture
def raw_file() -> Callable[[str], Path]:
    """Return a factory for files relative to ``data/raw``."""

    def get(relative: str) -> Path:
        path = RAW_DIR / relative
        if not path.is_file():
            pytest.skip(f"missing {relative}")
        return path

    return get


@pytest.fixture
def derived_file() -> Callable[[str], Path]:
    """Return a factory for files relative to ``data/derived``."""

    def get(relative: str) -> Path:
        path = DERIVED_DIR / relative
        if not path.is_file():
            pytest.skip(f"missing {relative}")
        return path

    return get
