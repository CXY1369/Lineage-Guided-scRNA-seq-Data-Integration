"""Check phase 0c1 timing outputs against the frozen metadata contracts."""

from __future__ import annotations

import hashlib
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pytest

from lgi.timing import (
    TINTORI_STAGE_SIZES,
    member_intervals,
    read_cshaper,
    read_lineage_times,
    stage_windows,
)

pytestmark = pytest.mark.data


def _read(path: Path) -> pd.DataFrame:
    """Read one generated TSV while preserving empty fields."""
    return pd.read_csv(path, sep="\t", keep_default_na=False)


def _bool(value: object) -> bool:
    """Parse a deterministic TSV boolean."""
    return str(value).lower() == "true"


def _hashes(directory: Path) -> dict[str, str]:
    """Return SHA-256 hashes for all TSVs in a derived-output directory."""
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.glob("*.tsv"))
    }


def test_unwidened_stage_windows_match_s6_contract(derived_file) -> None:
    """Check D16's raw composition windows and nonempty widened windows."""
    table = _read(derived_file("timing/stage_windows.tsv"))
    expected = {
        ("cole", "1"): (-np.inf, 1.0, False),
        ("cole", "2"): (1.0, 17.0, False),
        ("cole", "4"): (17.0, 34.0, False),
        ("cole", "8"): (43.0, 52.0, False),
        ("cole", "15"): (67.0, 74.0, False),
        ("cole", "28"): (97.0, 104.0, False),
        ("cole", "51"): (116.0, 133.0, False),
        ("cole", "102"): (166.0, 163.0, True),
        ("tintori", "1-cell"): (-np.inf, 1.0, False),
        ("tintori", "2-cell"): (1.0, 17.0, False),
        ("tintori", "4-cell"): (17.0, 34.0, False),
        ("tintori", "8-cell"): (43.0, 52.0, False),
        ("tintori", "16-cell"): (76.0, 87.0, False),
    }
    assert set(zip(table["dataset"], table["stage"], strict=True)) == set(expected)
    for row in table.itertuples(index=False):
        raw_lo, raw_hi, raw_empty = expected[(row.dataset, row.stage)]
        assert float(row.raw_lo) == raw_lo
        assert float(row.raw_hi) == raw_hi
        assert _bool(row.raw_empty) is raw_empty
        assert not _bool(row.empty)


def test_tintori_golden_phase_intervals_with_zero_spread(derived_file) -> None:
    """Check D17's hand-written Tintori 16-cell phase intervals within 0.001."""
    times = read_lineage_times(derived_file("ontology/sulston_cells.tsv"))
    spread = _read(derived_file("timing/cshaper_spread.tsv"))
    spread["spread"] = 0.0
    h5ad_path = derived_file("h5ad/tintori.h5ad")
    adata = anndata.read_h5ad(h5ad_path, backed="r")
    try:
        from lgi.anchors import observations

        obs = observations(adata.obs)
    finally:
        adata.file.close()
    windows = stage_windows(obs, times, spread, expected=TINTORI_STAGE_SIZES)
    intervals = member_intervals(obs, times, spread, rule="stage_window", windows=windows)
    actual = intervals.loc[intervals["stage_nominal"].eq("16-cell")].groupby("cell").first()
    expected = {
        **{cell: (0.0667, 0.4333) for cell in actual.index if cell.startswith("AB")},
        "MSa": (0.5926, 1.0),
        "MSp": (0.5926, 1.0),
        "Ea": (0.2955, 0.5455),
        "Ep": (0.2826, 0.5217),
        "Ca": (0.3, 0.6667),
        "Cp": (0.3, 0.6667),
        "D": (0.0, 0.275),
        "P4": (0.0, 0.1642),
    }
    assert set(actual.index) == set(expected)
    for cell, (phase_lo, phase_hi) in expected.items():
        assert actual.loc[cell, "phase_lo"] == pytest.approx(phase_lo, abs=0.001)
        assert actual.loc[cell, "phase_hi"] == pytest.approx(phase_hi, abs=0.001)


def test_cshaper_outputs_cover_all_s6_events(raw_file, derived_file) -> None:
    """Check D18's 17 embryos and one output row for every S6 event."""
    embryo_ids = []
    for number in range(4, 21):
        path = raw_file(f"cshaper2020/CDSample{number:02d}.txt")
        read_cshaper(path)
        embryo_ids.append(f"{number:02d}")
    assert embryo_ids == [f"{number:02d}" for number in range(4, 21)]
    spread = _read(derived_file("timing/cshaper_spread.tsv"))
    assert int((spread["event"] == "birth").sum()) == 1341
    assert int((spread["event"] == "division").sum()) == 671


def test_large_lifespan_intervals_are_all_nonempty(derived_file) -> None:
    """Check D19's valid-time sentinel and Large observation count."""
    intervals = _read(derived_file("timing/intervals_large_a.tsv"))
    assert not intervals["empty"].map(_bool).any()
    assert intervals["obs_id"].nunique() == 35262
