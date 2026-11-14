"""Test metadata-only timing tables and phase intervals."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lgi.errors import DataContractError
from lgi.timing import (
    LARGE_BAND_MIN_N,
    LARGE_POOL_HALF_WIDTH,
    OPEN_CAP,
    cshaper_events,
    cshaper_fits,
    cshaper_spread,
    event_spread,
    large_time_band,
    member_intervals,
    read_cshaper,
    read_lineage_times,
    stage_windows,
    widened_lifespan,
)

FIXTURES = Path(__file__).parents[1] / "fixtures"


def _spread(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    """Build a small spread table from cell/event/spread tuples."""
    return pd.DataFrame(rows, columns=["cell", "event", "spread"])


def _large_observations(rows: list[tuple[str, str, str, float]]) -> pd.DataFrame:
    """Build the metadata columns required by the Large timing functions."""
    return pd.DataFrame(
        [
            {
                "obs_id": obs_id,
                "dataset": "large",
                "embryo_id": "",
                "batch": batch,
                "stage_nominal": "",
                "label_set": label_set,
                "label_kind": "lineage",
                "large_time": time,
            }
            for obs_id, batch, label_set, time in rows
        ]
    )


def _large_times() -> pd.DataFrame:
    """Return the lineage times used by the Large band tests."""
    return pd.DataFrame(
        {
            "parent": ["P0", "P0", "P0", "P0", "P0", "P0", "Z2"],
            "birth": [np.nan, 100.0, 50.0, 40.0, 1.0, 2.0, 2.0],
            "division": [np.nan, 200.0, 60.0, 50.0, np.nan, np.nan, np.nan],
        },
        index=pd.Index(["P0", "A", "B", "C", "D", "Z2", "Z3"], name="name"),
    )


def test_read_lineage_times_keeps_empty_parent_and_nan_events() -> None:
    """Read the S6 timing columns with the required missing-value semantics."""
    times = read_lineage_times(FIXTURES / "lineage_tiny.tsv")

    assert times.index.name == "name"
    assert list(times.columns) == ["parent", "birth", "division"]
    assert times.loc["P0", "parent"] == ""
    assert np.isnan(times.loc["P0", "birth"])
    assert np.isnan(times.loc["Z2", "division"])
    assert times["birth"].dtype == np.dtype("float64")


def test_read_cshaper_accepts_crlf_and_rejects_header_or_duplicate(tmp_path: Path) -> None:
    """Validate the exact CShaper header and unique Cell/Time pairs."""
    source = FIXTURES / "cshaper" / "CDSample04.txt"
    crlf = tmp_path / "crlf.txt"
    crlf.write_bytes(source.read_bytes().replace(b"\n", b"\r\n"))
    frame = read_cshaper(crlf)
    assert list(frame.columns) == ["cell", "frame"]
    assert frame["frame"].dtype == np.dtype("int64")
    assert len(frame) == 5

    wrong_header = tmp_path / "wrong.txt"
    wrong_header.write_text("Cell Time X Y Z\nA 1 0 0 0\n", encoding="utf-8")
    with pytest.raises(DataContractError, match="header"):
        read_cshaper(wrong_header)

    duplicate = tmp_path / "duplicate.txt"
    duplicate.write_text("Cell Time Z X Y\nA 1 0 0 0\nA 1 0 0 0\n", encoding="utf-8")
    with pytest.raises(DataContractError, match="duplicate"):
        read_cshaper(duplicate)


def test_cshaper_events_records_censoring_and_unknown_cells() -> None:
    """Record kept events and every censored or unresolvable event."""
    frames = read_cshaper(FIXTURES / "cshaper" / "CDSample04.txt")
    times = read_lineage_times(FIXTURES / "lineage_tiny.tsv")

    events, excluded = cshaper_events({"04": frames}, times)

    assert list(events[["cell", "event", "frame"]].itertuples(index=False, name=None)) == [
        ("A", "division", 3),
        ("B", "birth", 2),
    ]
    assert set(excluded[["cell", "event", "reason"]].itertuples(index=False, name=None)) == {
        ("A", "birth", "birth_censored"),
        ("B", "division", "division_censored"),
        ("Y", "birth", "not_in_s6"),
        ("Y", "division", "not_in_s6"),
    }


def test_cshaper_fits_recovers_exact_conversion_and_pooled_medians() -> None:
    """Fit the Richards conversion from exact birth events."""
    events = pd.DataFrame(
        {
            "embryo": ["04"] * 3,
            "cell": ["A", "B", "C"],
            "event": ["birth"] * 3,
            "frame": [1, 2, 3],
            "s6_time": [12.0, 14.0, 16.0],
        }
    )

    fits = cshaper_fits(events)

    assert len(fits) == 2
    assert fits.iloc[0]["slope"] == pytest.approx(2.0)
    assert fits.iloc[0]["intercept"] == pytest.approx(10.0)
    assert fits.iloc[0]["n_births"] == 3
    assert fits.iloc[0]["last_frame_richards"] == pytest.approx(16.0)
    assert fits.iloc[1]["embryo"] == "pooled"
    assert fits.iloc[1]["slope"] == pytest.approx(2.0)
    assert fits.iloc[1]["intercept"] == pytest.approx(10.0)
    assert fits.iloc[1]["n_births"] == 3


def test_event_spread_uses_median_offset_and_max_deviation() -> None:
    """Compute the pinned conservative spread formula."""
    assert event_spread(np.array([-1.0, 0.0, 3.0])) == pytest.approx(3.0)
    assert event_spread(np.array([2.0, 2.0, 4.0])) == pytest.approx(4.0)


def test_cshaper_spread_uses_measured_neighbour_and_global_fallbacks() -> None:
    """Use the maximum nearby measured spread rather than the nearest one."""
    embryos = [f"{index:02d}" for index in range(10)]
    fit_rows = [
        {
            "embryo": embryo,
            "slope": 1.0,
            "intercept": float(index),
            "n_births": 1,
            "last_frame": 1,
            "last_frame_richards": 1.0 + index,
        }
        for index, embryo in enumerate(embryos)
    ]
    fits = pd.DataFrame(fit_rows + [{**fit_rows[0], "embryo": "pooled"}])
    events = pd.DataFrame(
        [
            {"embryo": embryo, "cell": "A", "event": "birth", "frame": 100, "s6_time": 100.0}
            for embryo in embryos
        ]
        + [
            {
                "embryo": embryo,
                "cell": "B",
                "event": "birth",
                "frame": 125 - index,
                "s6_time": 125.0,
            }
            for index, embryo in enumerate(embryos)
        ]
        + [
            {"embryo": "00", "cell": "C", "event": "birth", "frame": 130, "s6_time": 130.0},
            {"embryo": "00", "cell": "D", "event": "birth", "frame": 1000, "s6_time": 1000.0},
        ]
        + [
            {
                "embryo": f"{index:02d}",
                "cell": "E",
                "event": "birth",
                "frame": 2000 + index,
                "s6_time": 2000.0,
            }
            for index in range(10)
        ]
    )
    times = pd.DataFrame(
        {
            "parent": "P0",
            "birth": [100.0, 125.0, 130.0, 1000.0, 2000.0],
            "division": np.nan,
        },
        index=pd.Index(["A", "B", "C", "D", "E"], name="name"),
    )

    spread = cshaper_spread(events, fits, times)

    rows = spread.set_index(["cell", "event"])
    assert rows.loc[("A", "birth"), "source"] == "measured"
    assert rows.loc[("A", "birth"), "spread"] == pytest.approx(9.0)
    assert rows.loc[("B", "birth"), "spread"] == pytest.approx(0.0)
    assert rows.loc[("C", "birth"), "source"] == "neighbour"
    assert rows.loc[("C", "birth"), "spread"] == pytest.approx(9.0)
    assert rows.loc[("D", "birth"), "source"] == "global"
    assert rows.loc[("D", "birth"), "spread"] == pytest.approx(18.0)


def test_stage_windows_reports_raw_and_widened_bounds_and_rejects_size() -> None:
    """Compute stage windows and enforce the pinned composition size."""
    times = read_lineage_times(FIXTURES / "lineage_tiny.tsv").loc[["A", "B", "C"]]
    spread = _spread(
        [
            ("A", "birth", 1.0),
            ("A", "division", 3.0),
            ("B", "birth", 2.0),
            ("B", "division", 0.0),
            ("C", "birth", 0.0),
            ("C", "division", 4.0),
        ]
    )
    obs = pd.DataFrame(
        {
            "dataset": ["tintori"],
            "obs_id": ["o1"],
            "stage_nominal": ["3"],
            "label_set": ["A|B|C"],
        }
    )

    windows = stage_windows(obs, times, spread, expected={"3": 3})

    row = windows.iloc[0]
    assert row["raw_lo"] == pytest.approx(12.0)
    assert row["raw_hi"] == pytest.approx(18.0)
    assert not bool(row["raw_empty"])
    assert row["lo"] == pytest.approx(11.0)
    assert row["hi"] == pytest.approx(22.0)
    assert row["lo_event"] == "C:birth"
    assert row["hi_event"] == "C:division"

    empty_obs = obs.assign(label_set="A|B|C")
    empty_times = times.copy()
    empty_times.loc["A", "birth"] = 10.0
    empty_times.loc["A", "division"] = 9.0
    widened = stage_windows(empty_obs, empty_times, spread, expected={"3": 3})
    assert bool(widened.iloc[0]["raw_empty"])
    assert not bool(widened.iloc[0]["empty"])

    with pytest.raises(DataContractError, match="expected 2"):
        stage_windows(obs, times, spread, expected={"3": 2})


def test_large_time_band_applies_inclusive_pooling_monotonicity_and_open_cap() -> None:
    """Build a prediction band from lifespan bounds and fit monotone ends."""
    rows: list[tuple[str, str, str, float]] = []
    rows.extend((f"t10_{index}", "b10", "A", 10.0) for index in range(29))
    rows.extend(
        [
            ("t20", "b20", "B", 20.0),
            ("t20_5", "b20", "A", 20.5),
        ]
    )
    rows.extend((f"t50_{index}", "b50", "C", 50.0) for index in range(30))
    rows.extend((f"t70_{index}", "b70", "D", 70.0) for index in range(30))
    rows.extend((f"t80_{index}", "b80", "A", 80.0) for index in range(30))
    rows.extend([("invalid_zero", "bad", "A", 0.0), ("invalid_negative", "bad", "A", -1.0)])
    rows.append(("low_n", "b1000", "A", 1000.0))
    obs = _large_observations(rows)

    band = large_time_band(obs, _large_times())
    indexed = band.set_index("large_time")

    assert LARGE_POOL_HALF_WIDTH == 10.0
    assert indexed.loc[10.0, "n_pool"] == 30
    assert not bool(indexed.loc[10.0, "low_n"])
    assert indexed.loc[20.5, "n_pool"] == 2
    assert bool(indexed.loc[20.5, "low_n"])
    assert indexed.loc[50.0, "l"] >= indexed.loc[20.0, "l"]
    assert indexed.loc[70.0, "u_raw"] == np.inf
    assert indexed.loc[70.0, "u"] == np.inf
    assert indexed.loc[80.0, "u"] == np.inf
    assert np.isfinite(indexed.loc[20.0, "u"])
    assert indexed.loc[0.0, "n_pool"] == 29
    assert indexed.loc[-1.0, "n_pool"] == 0
    assert bool(indexed.loc[1000.0, "low_n"])
    assert (band.loc[np.isfinite(band["u"]), "u"] < 1000.0).all()
    assert OPEN_CAP == 10000.0

    excluded = large_time_band(obs, _large_times(), exclude_batches=("b50",))
    assert bool(excluded.set_index("large_time").loc[50.0, "low_n"])
    assert excluded.set_index("large_time").loc[50.0, "n_pool"] == 0
    assert LARGE_BAND_MIN_N == 30


def test_large_time_band_discards_open_quantile_from_isotonic_fit() -> None:
    """Convert an interpolated OPEN_CAP quantile to infinity before fitting (T4)."""
    rows = [(f"finite_{index}", "b", "A", 100.0) for index in range(29)]
    rows.append(("open", "b", "Z2", 100.0))

    band = large_time_band(_large_observations(rows), _large_times())
    row = band.set_index("large_time").loc[100.0]

    assert row["n_pool"] == 30
    assert row["u_raw"] == np.inf
    assert row["u"] == np.inf


def test_member_intervals_records_empty_intersection_with_own_lifespan() -> None:
    """Record an empty clipped interval as outside the member's widened lifespan (T5)."""
    times = read_lineage_times(FIXTURES / "lineage_tiny.tsv")
    obs = pd.DataFrame(
        {
            "dataset": ["cole"],
            "obs_id": ["outside"],
            "embryo_id": ["e1"],
            "batch": ["b1"],
            "stage_nominal": ["3"],
            "large_time": [np.nan],
            "label_set": ["A"],
        }
    )
    windows = pd.DataFrame({"dataset": ["cole"], "stage": ["3"], "lo": [35.0], "hi": [40.0]})

    intervals = member_intervals(
        obs,
        times,
        _spread([("A", "birth", 0.0), ("A", "division", 0.0)]),
        rule="stage_window",
        windows=windows,
    )

    assert bool(intervals.loc[0, "empty"])
    assert intervals.loc[0, "reason"] == "outside_own_lifespan"


def test_member_intervals_computes_phase_and_keeps_open_germline_rows() -> None:
    """Compute half-open member intervals and NaN phases for open lifespans."""
    times = read_lineage_times(FIXTURES / "lineage_tiny.tsv")
    spread = _spread(
        [
            ("A", "birth", 2.0),
            ("A", "division", 3.0),
            ("Z2", "birth", 0.0),
            ("Z3", "birth", 0.0),
        ]
    )
    windows = pd.DataFrame({"dataset": ["tintori"], "stage": ["3"], "lo": [12.0], "hi": [20.0]})
    obs = pd.DataFrame(
        {
            "dataset": ["tintori", "tintori"],
            "obs_id": ["closed", "germline"],
            "embryo_id": ["e1", "e1"],
            "batch": ["b1", "b1"],
            "stage_nominal": ["3", "3"],
            "large_time": [np.nan, np.nan],
            "label_set": ["A", "Z2|Z3"],
        }
    )

    intervals = member_intervals(obs, times, spread, rule="stage_window", windows=windows)
    closed = intervals[intervals["obs_id"] == "closed"].iloc[0]
    germline = intervals[intervals["obs_id"] == "germline"]
    assert widened_lifespan("A", times, spread) == (8.0, 33.0)
    assert closed["time_lo"] == pytest.approx(12.0)
    assert closed["time_hi"] == pytest.approx(20.0)
    assert closed["phase_lo"] == pytest.approx(0.16)
    assert closed["phase_hi"] == pytest.approx(0.48)
    assert np.isnan(germline["phase_lo"]).all()
    assert np.isnan(germline["phase_hi"]).all()
    assert bool((~germline["empty"]).all())


def test_member_intervals_marks_invalid_large_time_without_using_expression() -> None:
    """Exclude nonpositive Large times with the required sentinel reason."""
    times = read_lineage_times(FIXTURES / "lineage_tiny.tsv")
    obs = _large_observations([("bad", "b", "A", 0.0)])
    intervals = member_intervals(
        obs,
        times,
        _spread([("A", "birth", 0.0), ("A", "division", 0.0)]),
        rule="large_lifespan",
    )

    row = intervals.iloc[0]
    assert bool(row["empty"])
    assert row["reason"] == "no_valid_time"


def test_stage_windows_unions_atomic_members_separately_by_stage() -> None:
    """Build each stage composition from only its QC-passing observations (T3)."""
    times = read_lineage_times(FIXTURES / "lineage_tiny.tsv").loc[["A", "B", "C"]]
    spread = _spread(
        [(cell, event, 0.0) for cell in ("A", "B", "C") for event in ("birth", "division")]
    )
    obs = pd.DataFrame(
        {
            "dataset": ["cole", "cole"],
            "stage_nominal": ["1", "2"],
            "label_set": ["A|B", "C"],
        }
    )

    windows = stage_windows(obs, times, spread, expected={"1": 2, "2": 1})

    assert windows[["stage", "n_atomic"]].values.tolist() == [["1", 2], ["2", 1]]
    assert windows.set_index("stage").loc["1", "raw_lo"] == pytest.approx(12.0)
