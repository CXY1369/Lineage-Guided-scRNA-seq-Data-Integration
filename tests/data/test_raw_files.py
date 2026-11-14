"""Check the presence and integrity of fetched raw files when available."""

from __future__ import annotations

import pandas as pd
import pytest

from lgi.fetch import load_sources
from lgi.paths import CONFIG_DIR, RAW_DIR
from lgi.provenance import sha256_file

pytestmark = pytest.mark.data


def test_fixed_raw_sources_have_expected_checksums(raw_file) -> None:
    """Check fixed source files against configured checksums (T1.5)."""
    sources = load_sources(CONFIG_DIR / "sources.toml")
    for source in sources:
        path = raw_file(source.dest)
        if source.sha256 is not None:
            assert sha256_file(path) == source.sha256


def test_tintori_rpkm_and_manifest_have_expected_counts(raw_file) -> None:
    """Check 219 Tintori RPKM files and 249 manifest rows (0c1 T1; T1.5)."""
    raw_file("MANIFEST.tsv")
    rpkm_files = sorted((RAW_DIR / "tintori2016/rpkm").glob("*_RPKM.txt.gz"))
    table = pd.read_csv(RAW_DIR / "MANIFEST.tsv", sep="\t", dtype=str)

    assert len(rpkm_files) == 219
    assert len(table) == 249  # 0c1 T1 adds the 17 CShaper sources.
