"""Build the metadata-only phase 0c1 unit-window census tables."""

from __future__ import annotations

from pathlib import Path

import anndata
import pandas as pd

from lgi import census
from lgi.anchors import build_units, observations
from lgi.labels import parse_label_set
from lgi.paths import DERIVED_DIR
from lgi.provenance import start_run
from lgi.tables import write_tsv
from lgi.timing import read_lineage_times


def _read_tsv(path: Path) -> pd.DataFrame:
    """Read one deterministic phase-0 TSV while preserving empty fields."""
    frame = pd.read_csv(path, sep="\t", keep_default_na=False)
    for column in frame.columns:
        values = set(frame[column].astype(str))
        if values and values <= {"true", "false"}:
            frame[column] = frame[column].map({"true": True, "false": False}).astype(bool)
    return frame


def _read_observations(path: Path) -> pd.DataFrame:
    """Read one AnnData file in backed mode and return its anchor observations."""
    adata = anndata.read_h5ad(path, backed="r")
    try:
        return observations(adata.obs)
    finally:
        adata.file.close()


def _atomic_count(frame: pd.DataFrame, label_sets: frozenset[frozenset[str]], stage: str) -> int:
    """Count the atomic cells in one unit-window side."""
    selected = frame.loc[
        frame["stage_nominal"].astype(str).eq(stage)
        & frame["label_set"].map(parse_label_set).isin(label_sets)
    ]
    if selected.empty:
        return 0
    return len(frozenset().union(*(parse_label_set(value) for value in selected["label_set"])))


def _window_row(
    window: census.UnitWindow,
    obs_a: pd.DataFrame,
    obs_b: pd.DataFrame,
    intervals_a: pd.DataFrame,
    intervals_b: pd.DataFrame,
    *,
    obs_tintori: pd.DataFrame | None = None,
) -> dict[str, object]:
    """Check one window and attach deterministic stage and size fields."""
    row = census.check_unit_window(
        window,
        obs_a,
        obs_b,
        intervals_a,
        intervals_b,
        obs_tintori=obs_tintori,
    )
    row.update(
        {
            "unit_id": window.unit.unit_id,
            "stage_a": window.stage_a,
            "stage_b": window.stage_b,
            "layer": window.layer,
            "n_atomic_a": _atomic_count(obs_a, window.unit.label_sets_a, window.stage_a),
            "n_atomic_b": (
                _atomic_count(obs_b, window.unit.label_sets_b, window.stage_b)
                if window.stage_b
                else len(window.unit.cells)
            ),
        }
    )
    return row


def _sensitivity_row(row: dict[str, object]) -> dict[str, object]:
    """Extract the fixed sensitivity fields from one Cole–Large row."""
    n_obs = int(row["n_obs_large"])
    n_a = int(row["n_eligible_a"])
    n_b = int(row["n_eligible_b"])
    return {
        "unit_id": row["unit_id"],
        "stage_a": row["stage_a"],
        "n_obs_large": n_obs,
        "n_eligible_a": n_a,
        "n_eligible_b": n_b,
        "n_removed_b": n_obs - n_b,
        "n_batches_a": row["n_batches_a"],
        "n_batches_b": row["n_batches_b"],
        "c4_pass_a": row["c4_pass_a"],
        "c4_pass_b": row["c4_pass_b"],
        "class_a": row["class_a"],
        "class_b": row["class_b"],
        "status_a": row["status_a"],
        "status_b": row["status_b"],
        "status_changed": row["status_a"] != row["status_b"],
    }


def _eligibility_rows(row: dict[str, object], band: pd.DataFrame) -> pd.DataFrame:
    """Combine rule-(a) and rule-(b) Large eligibility rows for one window."""
    eligible_a = row.pop("large_eligibility_a")
    eligible_b = row.pop("large_eligibility_b")
    assert isinstance(eligible_a, pd.DataFrame)
    assert isinstance(eligible_b, pd.DataFrame)
    columns = ["obs_id", "batch", "large_time", "label_set"]
    result = eligible_b[columns + ["eligible", "reason", "failing_cells"]].copy()
    result = result.rename(
        columns={
            "eligible": "eligible_b",
            "reason": "reason_b",
            "failing_cells": "failing_cells_b",
        }
    )
    result["eligible_a"] = (
        eligible_a.set_index("obs_id").loc[result["obs_id"].astype(str), "eligible"].to_numpy()
    )
    band_index = band.set_index("large_time")[["l", "u"]]
    result["band_l"] = [band_index.loc[float(value), "l"] for value in result["large_time"]]
    result["band_u"] = [band_index.loc[float(value), "u"] for value in result["large_time"]]
    result.insert(0, "stage_a", row["stage_a"])
    result.insert(0, "unit_id", row["unit_id"])
    return result[
        [
            "unit_id",
            "stage_a",
            "obs_id",
            "batch",
            "large_time",
            "label_set",
            "eligible_a",
            "eligible_b",
            "reason_b",
            "failing_cells_b",
            "band_l",
            "band_u",
        ]
    ]


if __name__ == "__main__":
    run = start_run("census0c1", {})
    timing_dir = DERIVED_DIR / "timing"
    ontology_path = DERIVED_DIR / "ontology/sulston_cells.tsv"
    timing_paths = [
        timing_dir / name
        for name in (
            "stage_windows.tsv",
            "large_time_band.tsv",
            "intervals_tintori.tsv",
            "intervals_cole.tsv",
            "intervals_large_b.tsv",
            "intervals_large_a.tsv",
        )
    ]
    stage_windows = _read_tsv(timing_paths[0])
    band = _read_tsv(timing_paths[1])
    intervals_tintori = _read_tsv(timing_paths[2])
    intervals_cole = _read_tsv(timing_paths[3])
    intervals_large_b = _read_tsv(timing_paths[4])
    intervals_large_a = _read_tsv(timing_paths[5])
    intervals_large = pd.concat([intervals_large_a, intervals_large_b], ignore_index=True)
    del stage_windows
    h5ad_paths = {
        dataset: DERIVED_DIR / f"h5ad/{dataset}.h5ad" for dataset in ("tintori", "cole", "large")
    }
    obs = {dataset: _read_observations(path) for dataset, path in h5ad_paths.items()}
    times = read_lineage_times(ontology_path)

    units_tc = build_units(obs["tintori"], obs["cole"])
    windows_tc = census.unit_windows(units_tc, obs["tintori"], obs["cole"], "tintori", "cole")
    rows_tc = [
        _window_row(window, obs["tintori"], obs["cole"], intervals_tintori, intervals_cole)
        for window in windows_tc
    ]

    units_cl = build_units(obs["cole"], obs["large"])
    windows_cl = census.unit_windows(units_cl, obs["cole"], obs["large"], "cole", "large")
    rows_cl = []
    eligibility_rows = []
    sensitivity_rows = []
    for window in windows_cl:
        row = _window_row(
            window,
            obs["cole"],
            obs["large"],
            intervals_cole,
            intervals_large,
            obs_tintori=obs["tintori"],
        )
        eligibility_rows.append(_eligibility_rows(row, band))
        sensitivity_rows.append(_sensitivity_row(row))
        rows_cl.append(row)

    output_dir = DERIVED_DIR / "census0c1"
    unitwin_tc = pd.DataFrame(rows_tc).sort_values(
        ["unit_id", "stage_a", "stage_b"], ignore_index=True
    )
    unitwin_cl = pd.DataFrame(rows_cl).sort_values(["unit_id", "stage_a"], ignore_index=True)
    eligibility = pd.concat(eligibility_rows, ignore_index=True).sort_values(
        ["unit_id", "stage_a", "obs_id"], ignore_index=True
    )
    sensitivity = pd.DataFrame(sensitivity_rows).sort_values(
        ["unit_id", "stage_a"], ignore_index=True
    )
    summary_tc = census.census_summary(unitwin_tc, pair="tintori_cole")
    summary_cl = census.census_summary(unitwin_cl, pair="cole_large")
    bracket = census.bracket_table(obs["tintori"], obs["cole"], times)
    outputs = {
        "unitwin_tintori_cole.tsv": unitwin_tc,
        "unitwin_cole_large.tsv": unitwin_cl,
        "large_eligibility_cole_large.tsv": eligibility,
        "c4_sensitivity_cole_large.tsv": sensitivity,
        "census0c1_tintori_cole.tsv": summary_tc,
        "census0c1_cole_large.tsv": summary_cl,
        "tintori_bracket.tsv": bracket,
    }
    output_paths = []
    for name, frame in outputs.items():
        path = output_dir / name
        write_tsv(frame, path)
        output_paths.append(path)

    for path in timing_paths:
        run.add_input(path)
    run.add_input(ontology_path)
    for path in h5ad_paths.values():
        run.add_input(path)
    for path in output_paths:
        run.add_output(path)
    run.finish()
    print(f"wrote {len(output_paths)} census tables under {output_dir}")
