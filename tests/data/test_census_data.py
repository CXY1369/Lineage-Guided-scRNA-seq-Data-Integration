"""Check phase 0c1 census outputs against the frozen metadata contracts."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lgi.paths import PROJECT_ROOT
from lgi.timing import read_lineage_times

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


def test_single_stage_cole_large_windows_match_0a_counts(derived_file) -> None:
    """Check D20's 48 single-stage windows and 1,756 Large observations."""
    table = _read(derived_file("census0c1/unitwin_cole_large.tsv"))
    eligible = table.loc[
        table["p1_union_equal"].map(_bool)
        & table["p2_disjoint_a"].map(_bool)
        & table["p2_disjoint_b"].map(_bool)
        & ~table["has_cross_lineage"].map(_bool)
    ]
    stage_counts = eligible.groupby("unit_id")["stage_a"].nunique()
    eligible = eligible.loc[eligible["unit_id"].isin(stage_counts[stage_counts == 1].index)]
    assert len(eligible) == 48
    assert int(pd.to_numeric(eligible["n_obs_large"]).sum()) == 1756


def test_bracket_table_is_complete_and_marks_only_ea(derived_file) -> None:
    """Check D21's earlier/later bracket coverage and interpolation marker."""
    table = _read(derived_file("census0c1/tintori_bracket.tsv"))
    assert not table["earlier"].eq("").any()
    assert not table["later"].eq("").any()
    assert table.loc[table["interpolation_check_unit"].map(_bool), "cell"].tolist() == ["Ea"]
    assert int(table["interpolation_check_unit"].map(_bool).sum()) == 1


def test_bracket_counts_match_cover_and_complete_contract(derived_file) -> None:
    """Check D29's bracket columns and hand-written coverage/completeness values."""
    table = _read(derived_file("census0c1/tintori_bracket.tsv"))
    assert table.columns.tolist() == [
        "cell",
        "tintori_label",
        "earlier",
        "later",
        "n_cover_cole15",
        "n_complete_cole15",
        "n_cover_cole28",
        "n_complete_cole28",
        "same_cell_all_three",
        "interpolation_check_unit",
    ]
    expected = {
        "ABplaa": (5, 0, 6, 0),
        "ABalap": (4, 4, 4, 3),
        "Ea": (3, 3, 4, 4),
    }
    for cell, values in expected.items():
        row = table.loc[table["cell"].eq(cell)].iloc[0]
        actual = tuple(int(row[column]) for column in table.columns[4:8])
        assert actual == values
    complete = table[
        ["n_cover_cole15", "n_complete_cole15", "n_cover_cole28", "n_complete_cole28"]
    ].apply(pd.to_numeric)
    differs = (complete.iloc[:, 0] != complete.iloc[:, 1]) | (
        complete.iloc[:, 2] != complete.iloc[:, 3]
    )
    assert int(differs.sum()) == 13
    assert (
        int(((complete["n_complete_cole15"] == 0) & (complete["n_complete_cole28"] == 0)).sum())
        == 12
    )


def test_stage_split_and_support_counts_match_spec(derived_file) -> None:
    """Check D24's stage-split effects, support count, and 52-window total."""
    cole_large = _read(derived_file("census0c1/unitwin_cole_large.tsv"))
    for unit_id in ("U0264", "U0286"):
        rows = cole_large.loc[cole_large["unit_id"].eq(unit_id)]
        assert rows["stage_a"].astype(str).tolist() == ["28", "51"]
        assert rows["p1_union_equal"].map(_bool).all()
        assert rows["p2_disjoint_a"].map(_bool).all()
        assert rows["p2_disjoint_b"].map(_bool).all()
    u0013 = cole_large.loc[
        cole_large["unit_id"].eq("U0013") & cole_large["stage_a"].astype(str).isin(["51", "102"])
    ]
    assert (~u0013["p1_union_equal"].map(_bool)).all()
    assert (u0013["status"].eq("excluded_cross_lineage")).all()

    tintori_cole = _read(derived_file("census0c1/unitwin_tintori_cole.tsv"))
    p3 = tintori_cole.loc[
        tintori_cole["unit_id"].eq("U0100")
        & tintori_cole["stage_a"].astype(str).eq("8-cell")
        & tintori_cole["stage_b"].astype(str).eq("8")
    ]
    assert len(p3) == 1
    assert int(p3.iloc[0]["p3_n_complete_b"]) == 3

    eligible = cole_large.loc[
        cole_large["p1_union_equal"].map(_bool)
        & cole_large["p2_disjoint_a"].map(_bool)
        & cole_large["p2_disjoint_b"].map(_bool)
        & ~cole_large["has_cross_lineage"].map(_bool)
    ]
    assert len(eligible) == 52
    assert int(pd.to_numeric(eligible["n_obs_large"]).sum()) == 1792

    u0013 = cole_large.loc[
        cole_large["unit_id"].eq("U0013") & cole_large["stage_a"].astype(str).isin(["51", "102"])
    ].set_index("stage_a")
    assert int(u0013.loc[102, "n_removed_b"]) == 18
    assert int(u0013.loc[51, "n_removed_b"]) == 92

    u0286_28 = cole_large.loc[
        cole_large["unit_id"].eq("U0286") & cole_large["stage_a"].astype(str).eq("28")
    ].iloc[0]
    assert u0286_28["class_b"] == "separable"
    assert u0286_28["separating_datasets_b"] == "cole"
    assert u0286_28["separating_stages_b"] == "51"
    assert u0286_28["status_b"] == "pending_bias_bound"


def test_large_sensitivity_table_reports_rule_changes(derived_file) -> None:
    """Check the per-observation (a)/(b) sensitivity totals and status changes."""
    all_table = _read(derived_file("census0c1/c4_sensitivity_cole_large.tsv"))
    windows = _read(derived_file("census0c1/unitwin_cole_large.tsv"))
    supported = windows.loc[
        windows["p1_union_equal"].map(_bool)
        & windows["p2_disjoint_a"].map(_bool)
        & windows["p2_disjoint_b"].map(_bool)
        & ~windows["has_cross_lineage"].map(_bool)
    ][["unit_id", "stage_a"]]
    table = all_table.merge(supported, on=["unit_id", "stage_a"], how="inner")
    assert int(pd.to_numeric(table["n_obs_large"]).sum()) == 1792
    assert int(pd.to_numeric(table["n_eligible_a"]).sum()) == 1792
    assert int(pd.to_numeric(table["n_eligible_b"]).sum()) == 1742
    assert int(pd.to_numeric(table["n_removed_b"]).sum()) == 50
    assert int((pd.to_numeric(table["n_removed_b"]) > 0).sum()) == 15
    assert int(table["status_changed"].map(_bool).sum()) == 0

    supported_status = table.loc[
        table["status_b"].isin(["sensitivity_only", "pending_bias_bound", "primary"])
    ]
    assert len(supported_status) == 28
    assert supported_status["class_b"].value_counts().to_dict() == {
        "unseparable": 17,
        "separable": 9,
        "singleton": 2,
    }

    assert all_table["status_b"].value_counts().to_dict() == {
        "insufficient_embryos": 23,
        "sensitivity_only": 17,
        "pending_bias_bound": 9,
        "excluded_cross_lineage": 6,
        "primary": 2,
        "insufficient_batches": 1,
    }


def test_large_band_upper_end_respects_open_boundary(derived_file) -> None:
    """Check D25's finite upper band bound and first-open-row rule."""
    band = _read(derived_file("timing/large_time_band.tsv"))
    times = read_lineage_times(derived_file("ontology/sulston_cells.tsv"))
    max_division = float(times["division"].max())
    numeric_u = pd.to_numeric(band["u"])
    finite_u = numeric_u[np.isfinite(numeric_u)]
    assert (finite_u <= max_division).all()
    fitted = band.loc[~band["low_n"].map(_bool)].copy()
    numeric_u_raw = pd.to_numeric(fitted["u_raw"])
    open_rows = fitted.loc[np.isinf(numeric_u_raw)]
    assert not open_rows.empty
    t_star = float(open_rows["large_time"].iloc[0])
    before = fitted.loc[pd.to_numeric(fitted["large_time"]) < t_star, "u"]
    after = fitted.loc[pd.to_numeric(fitted["large_time"]) >= t_star, "u"]
    assert not np.isinf(pd.to_numeric(before)).any()
    assert np.isinf(pd.to_numeric(after)).all()


def test_timing_and_census_tsvs_are_deterministic(derived_file) -> None:
    """Check D22 by rebuilding both metadata-only output directories twice."""
    timing_dir = derived_file("timing/stage_windows.tsv").parent
    census_dir = derived_file("census0c1/unitwin_cole_large.tsv").parent
    before = (_hashes(timing_dir), _hashes(census_dir))
    for _ in range(2):
        subprocess.run([sys.executable, "scripts/build_timing.py"], cwd=PROJECT_ROOT, check=True)
        subprocess.run([sys.executable, "scripts/census0c1.py"], cwd=PROJECT_ROOT, check=True)
    after = (_hashes(timing_dir), _hashes(census_dir))
    assert before == after
