"""Build metadata-only timing tables for phase 0c1.

This module implements the timing rules in the approved phase 0c1 specification, including
the O1b amendment §§2.2–2.4. It reads lineage metadata, CShaper frame metadata, and the
``.obs``-level observation tables only; expression values are never accessed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import isotonic_regression
from scipy.stats import theilslopes

from lgi.errors import DataContractError
from lgi.labels import parse_label_set

TIME_BASE = "richards"
CSHAPER_FIRST_FRAME = 1
CSHAPER_MIN_EMBRYOS = 10
CSHAPER_NEIGHBOUR_MIN = 30.0
LARGE_POOL_HALF_WIDTH = 10.0
LARGE_BAND_Q = (0.025, 0.975)
LARGE_BAND_MIN_N = 30
OPEN_CAP = 10000.0
COLE_STAGE_SIZES = {"1": 1, "2": 2, "4": 4, "8": 8, "15": 15, "28": 28, "51": 51, "102": 102}
TINTORI_STAGE_SIZES = {"1-cell": 1, "2-cell": 2, "4-cell": 4, "8-cell": 8, "16-cell": 24}

_LINEAGE_COLUMNS = ("parent", "birth", "division")
_EVENT_COLUMNS = ("embryo", "cell", "event", "frame", "s6_time")
_EXCLUDED_COLUMNS = ("embryo", "cell", "event", "reason")
_SPREAD_COLUMNS = (
    "cell",
    "event",
    "s6_time",
    "n_embryos",
    "median_residual",
    "max_abs_dev",
    "spread",
    "source",
)


def _read_numeric_column(frame: pd.DataFrame, column: str) -> pd.Series:
    """Convert an empty-preserving text column to float values."""
    raw = frame[column].astype(str)
    converted = pd.to_numeric(raw.replace("", np.nan), errors="coerce")
    invalid = raw.ne("") & converted.isna()
    if invalid.any():
        values = raw.loc[invalid].tolist()
        raise DataContractError(f"Lineage column {column!r} contains non-numeric values: {values}")
    return converted.astype(float)


def read_lineage_times(path: Path) -> pd.DataFrame:
    """Read the S6 lineage names, parents, birth times, and division times.

    Parameters
    ----------
    path : pathlib.Path
        Tab-separated lineage timing table with ``name``, ``parent``, ``birth_time``, and
        ``division_time`` columns.

    Returns
    -------
    pandas.DataFrame
        A frame indexed by ``name`` with columns ``parent``, ``birth``, and ``division``.

    Raises
    ------
    DataContractError
        If required columns are missing, names repeat, or timing values are not numeric.
    OSError
        If the input cannot be read.
    """
    frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    required = {"name", "parent", "birth_time", "division_time"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise DataContractError(f"Lineage timing table missing columns {missing}: {path}")
    names = frame["name"].astype(str)
    if names.eq("").any() or names.duplicated().any():
        raise DataContractError(f"Lineage timing table has empty or duplicate names: {path}")
    result = pd.DataFrame(
        {
            "parent": frame["parent"].astype(str).to_numpy(),
            "birth": _read_numeric_column(frame, "birth_time").to_numpy(),
            "division": _read_numeric_column(frame, "division_time").to_numpy(),
        },
        index=pd.Index(names, name="name"),
    )
    return result.loc[:, _LINEAGE_COLUMNS]


def read_cshaper(path: Path) -> pd.DataFrame:
    """Read a whitespace-separated CShaper frame table.

    Parameters
    ----------
    path : pathlib.Path
        CShaper table whose exact header is ``Cell Time Z X Y``.

    Returns
    -------
    pandas.DataFrame
        ``cell`` and positive integer ``frame`` columns.

    Raises
    ------
    DataContractError
        If the header, frame values, or Cell/Time uniqueness contract is invalid.
    OSError
        If the input cannot be read.
    """
    frame = pd.read_csv(path, sep=r"\s+", engine="python", dtype=str, keep_default_na=False)
    expected = ["Cell", "Time", "Z", "X", "Y"]
    if list(frame.columns) != expected:
        raise DataContractError(f"CShaper header must be exactly {' '.join(expected)}: {path}")
    numeric = pd.to_numeric(frame["Time"], errors="coerce")
    invalid = numeric.isna() | ~np.isfinite(numeric) | (numeric <= 0) | (numeric % 1 != 0)
    if invalid.any():
        raise DataContractError("CShaper Time must contain positive integers")
    result = pd.DataFrame({"cell": frame["Cell"].astype(str), "frame": numeric.astype("int64")})
    if result.duplicated(["cell", "frame"]).any():
        raise DataContractError(f"CShaper table has duplicate (Cell, Time) pairs: {path}")
    return result


def _lineage_time(times: pd.DataFrame, cell: str, event: str) -> float:
    """Return one S6 event time as a float, preserving missing values as NaN."""
    column = "birth" if event == "birth" else "division"
    if cell not in times.index:
        raise KeyError(cell)
    return float(times.at[cell, column]) if not pd.isna(times.at[cell, column]) else np.nan


def cshaper_events(
    embryos: Mapping[str, pd.DataFrame], times: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert CShaper cell appearances into uncensored birth and division events.

    Parameters
    ----------
    embryos : mapping[str, pandas.DataFrame]
        CShaper frames keyed by embryo identifier.
    times : pandas.DataFrame
        S6 timing frame indexed by cell, with ``birth`` and ``division`` columns.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        Kept events and an exclusion record for every event that was not kept.

    Raises
    ------
    DataContractError
        If an embryo frame lacks the required CShaper columns or the S6 timing columns.
    """
    if not {"birth", "division"}.issubset(times.columns) or times.index.has_duplicates:
        raise DataContractError("times must be indexed by unique cells with birth and division")
    kept: list[dict[str, object]] = []
    excluded: list[dict[str, object]] = []
    for embryo, frame in sorted(embryos.items()):
        if not {"cell", "frame"}.issubset(frame.columns):
            raise DataContractError(f"CShaper embryo {embryo!r} lacks cell/frame columns")
        if frame.empty:
            raise DataContractError(f"CShaper embryo {embryo!r} is empty")
        last_frame = int(frame["frame"].max())
        for cell, cell_frame in frame.groupby("cell", sort=True):
            name = str(cell)
            first = int(cell_frame["frame"].min())
            last = int(cell_frame["frame"].max())
            if name not in times.index:
                excluded.extend(
                    {
                        "embryo": str(embryo),
                        "cell": name,
                        "event": event,
                        "reason": "not_in_s6",
                    }
                    for event in ("birth", "division")
                )
                continue
            birth = _lineage_time(times, name, "birth")
            if first <= CSHAPER_FIRST_FRAME:
                excluded.append(
                    {
                        "embryo": str(embryo),
                        "cell": name,
                        "event": "birth",
                        "reason": "birth_censored",
                    }
                )
            elif np.isnan(birth):
                excluded.append(
                    {"embryo": str(embryo), "cell": name, "event": "birth", "reason": "no_s6_birth"}
                )
            else:
                kept.append(
                    {
                        "embryo": str(embryo),
                        "cell": name,
                        "event": "birth",
                        "frame": first,
                        "s6_time": birth,
                    }
                )
            division = _lineage_time(times, name, "division")
            if last >= last_frame:
                excluded.append(
                    {
                        "embryo": str(embryo),
                        "cell": name,
                        "event": "division",
                        "reason": "division_censored",
                    }
                )
            elif np.isnan(division):
                excluded.append(
                    {
                        "embryo": str(embryo),
                        "cell": name,
                        "event": "division",
                        "reason": "no_s6_division",
                    }
                )
            else:
                kept.append(
                    {
                        "embryo": str(embryo),
                        "cell": name,
                        "event": "division",
                        "frame": last + 1,
                        "s6_time": division,
                    }
                )
    events = pd.DataFrame(kept, columns=_EVENT_COLUMNS)
    excluded_frame = pd.DataFrame(excluded, columns=_EXCLUDED_COLUMNS)
    if not events.empty:
        events["frame"] = events["frame"].astype("int64")
        events["s6_time"] = events["s6_time"].astype(float)
    return events, excluded_frame


def cshaper_fits(events: pd.DataFrame) -> pd.DataFrame:
    """Fit the per-embryo Richards-time conversion and append its pooled median row.

    Parameters
    ----------
    events : pandas.DataFrame
        CShaper events with the columns returned by :func:`cshaper_events`.

    Returns
    -------
    pandas.DataFrame
        One fit per embryo followed by a ``pooled`` median fit.

    Raises
    ------
    DataContractError
        If birth events are absent or an embryo has too few births for a line fit.
    """
    if not set(_EVENT_COLUMNS).issubset(events.columns):
        raise DataContractError(f"events must contain columns {_EVENT_COLUMNS}")
    births = events.loc[events["event"].astype(str) == "birth"]
    if births.empty:
        raise DataContractError("cshaper_fits needs at least one birth event")
    rows: list[dict[str, object]] = []
    for embryo, group in births.groupby("embryo", sort=True):
        if len(group) < 2:
            raise DataContractError(f"Embryo {embryo!r} has fewer than two birth events")
        fit = theilslopes(group["s6_time"].to_numpy(float), group["frame"].to_numpy(float))
        last_frame = int(events.loc[events["embryo"] == embryo, "frame"].max())
        rows.append(
            {
                "embryo": str(embryo),
                "slope": float(fit.slope),
                "intercept": float(fit.intercept),
                "n_births": int(len(group)),
                "last_frame": last_frame,
                "last_frame_richards": float(fit.intercept + fit.slope * last_frame),
            }
        )
    pooled_slope = float(np.median([row["slope"] for row in rows]))
    pooled_intercept = float(np.median([row["intercept"] for row in rows]))
    pooled_last = int(events["frame"].max())
    rows.append(
        {
            "embryo": "pooled",
            "slope": pooled_slope,
            "intercept": pooled_intercept,
            "n_births": int(len(births)),
            "last_frame": pooled_last,
            "last_frame_richards": float(pooled_intercept + pooled_slope * pooled_last),
        }
    )
    return pd.DataFrame(
        rows,
        columns=[
            "embryo",
            "slope",
            "intercept",
            "n_births",
            "last_frame",
            "last_frame_richards",
        ],
    )


def event_spread(residuals: np.ndarray) -> float:
    """Return the absolute median offset plus the maximum centered deviation."""
    values = np.asarray(residuals, dtype=float)
    if values.size == 0 or not np.isfinite(values).all():
        raise DataContractError("event_spread needs finite residuals")
    median = float(np.median(values))
    return abs(median) + float(np.max(np.abs(values - median)))


def cshaper_spread(events: pd.DataFrame, fits: pd.DataFrame, times: pd.DataFrame) -> pd.DataFrame:
    """Assign measured, neighbouring, or global conservative spread to every S6 event."""
    if not set(_EVENT_COLUMNS).issubset(events.columns):
        raise DataContractError(f"events must contain columns {_EVENT_COLUMNS}")
    fit_columns = {"embryo", "slope", "intercept"}
    if not fit_columns.issubset(fits.columns):
        raise DataContractError(f"fits must contain columns {sorted(fit_columns)}")
    fit_map = {
        str(row.embryo): (float(row.slope), float(row.intercept))
        for row in fits.itertuples(index=False)
        if str(row.embryo) != "pooled"
    }
    measured_rows: list[dict[str, object]] = []
    all_rows: list[dict[str, object]] = []
    for cell in times.index.astype(str):
        for event in ("birth", "division"):
            s6_time = _lineage_time(times, cell, event)
            if np.isnan(s6_time):
                continue
            match = events.loc[
                (events["cell"].astype(str) == cell) & (events["event"].astype(str) == event)
            ]
            residuals = []
            for row in match.itertuples(index=False):
                embryo = str(row.embryo)
                if embryo not in fit_map:
                    raise DataContractError(f"No fit for CShaper embryo {embryo!r}")
                slope, intercept = fit_map[embryo]
                residuals.append(intercept + slope * float(row.frame) - s6_time)
            values = np.asarray(residuals, dtype=float)
            median = float(np.median(values)) if values.size else np.nan
            max_abs_dev = float(np.max(np.abs(values - median))) if values.size else np.nan
            row_data: dict[str, object] = {
                "cell": cell,
                "event": event,
                "s6_time": s6_time,
                "n_embryos": int(values.size),
                "median_residual": median,
                "max_abs_dev": max_abs_dev,
                "spread": np.nan,
                "source": "",
            }
            if values.size >= CSHAPER_MIN_EMBRYOS:
                row_data["spread"] = event_spread(values)
                row_data["source"] = "measured"
                measured_rows.append(row_data)
            all_rows.append(row_data)
    if not measured_rows:
        raise DataContractError("cshaper_spread has no measured event")
    measured = pd.DataFrame(measured_rows)
    global_spread = float(measured["spread"].max())
    for row in all_rows:
        if row["source"] == "measured":
            continue
        nearby = measured.loc[
            np.abs(measured["s6_time"].to_numpy(float) - float(row["s6_time"]))
            <= CSHAPER_NEIGHBOUR_MIN
        ]
        if nearby.empty:
            row["spread"] = global_spread
            row["source"] = "global"
        else:
            row["spread"] = float(nearby["spread"].max())
            row["source"] = "neighbour"
    return pd.DataFrame(all_rows, columns=_SPREAD_COLUMNS)


def _spread_value(spread: pd.DataFrame, cell: str, event: str) -> float:
    """Look up one finite CShaper event spread."""
    required = {"cell", "event", "spread"}
    if not required.issubset(spread.columns):
        raise DataContractError(f"spread must contain columns {sorted(required)}")
    rows = spread.loc[(spread["cell"].astype(str) == cell) & (spread["event"] == event)]
    if len(rows) != 1 or not np.isfinite(float(rows.iloc[0]["spread"])):
        raise DataContractError(f"Missing or invalid spread for {cell}:{event}")
    return float(rows.iloc[0]["spread"])


def _stage_key(stage: str) -> tuple[int, str]:
    """Return a stable numeric-leading stage sort key."""
    digits = ""
    for character in str(stage):
        if not character.isdigit():
            break
        digits += character
    if not digits:
        raise DataContractError(f"Stage has no leading digits: {stage!r}")
    return int(digits), str(stage)


def stage_windows(
    obs: pd.DataFrame,
    times: pd.DataFrame,
    spread: pd.DataFrame,
    *,
    expected: Mapping[str, int],
) -> pd.DataFrame:
    """Compute raw and CShaper-widened windows for each observed stage composition."""
    required = {"dataset", "stage_nominal", "label_set"}
    if not required.issubset(obs.columns):
        raise DataContractError(f"obs must contain columns {sorted(required)}")
    rows: list[dict[str, object]] = []
    for stage in sorted(obs["stage_nominal"].astype(str).unique(), key=_stage_key):
        stage_obs = obs.loc[obs["stage_nominal"].astype(str) == stage]
        cells = sorted(
            frozenset().union(*(parse_label_set(str(value)) for value in stage_obs["label_set"]))
        )
        if stage not in expected:
            raise DataContractError(f"Stage {stage!r} is absent from expected composition sizes")
        if len(cells) != expected[stage]:
            raise DataContractError(
                f"Stage {stage!r} has {len(cells)} atomic cells, expected {expected[stage]}"
            )
        values: list[tuple[str, float, float, float, float]] = []
        for cell in cells:
            if cell not in times.index:
                raise DataContractError(f"Stage {stage!r} contains unknown S6 cell {cell!r}")
            birth = _lineage_time(times, cell, "birth")
            division = _lineage_time(times, cell, "division")
            birth_spread = 0.0 if np.isnan(birth) else _spread_value(spread, cell, "birth")
            division_spread = 0.0 if np.isnan(division) else _spread_value(spread, cell, "division")
            raw_birth = -np.inf if np.isnan(birth) else birth
            raw_division = np.inf if np.isnan(division) else division
            values.append(
                (
                    cell,
                    raw_birth,
                    raw_division,
                    raw_birth - birth_spread,
                    raw_division + division_spread,
                )
            )
        raw_lo = max(value[1] for value in values)
        raw_hi = min(value[2] for value in values)
        lo_value = max(value[3] for value in values)
        hi_value = min(value[4] for value in values)
        lo_cell = next(value[0] for value in values if value[3] == lo_value)
        hi_cell = next(value[0] for value in values if value[4] == hi_value)
        dataset_values = stage_obs["dataset"].astype(str).unique()
        if len(dataset_values) != 1:
            raise DataContractError(f"Stage {stage!r} contains multiple datasets")
        rows.append(
            {
                "dataset": dataset_values[0],
                "stage": stage,
                "n_atomic": len(cells),
                "raw_lo": raw_lo,
                "raw_hi": raw_hi,
                "raw_empty": bool(raw_lo >= raw_hi),
                "lo": lo_value,
                "hi": hi_value,
                "empty": bool(lo_value >= hi_value),
                "lo_event": f"{lo_cell}:birth",
                "hi_event": f"{hi_cell}:division",
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "dataset",
            "stage",
            "n_atomic",
            "raw_lo",
            "raw_hi",
            "raw_empty",
            "lo",
            "hi",
            "empty",
            "lo_event",
            "hi_event",
        ],
    )


def _member_bounds(label_set: object, times: pd.DataFrame) -> tuple[float, float]:
    """Return the minimum birth and maximum division bound for one label set."""
    cells = parse_label_set(str(label_set))
    if not cells:
        raise DataContractError("Observation label_set cannot be empty")
    lows = []
    highs = []
    for cell in cells:
        if cell not in times.index:
            raise DataContractError(f"Observation contains unknown S6 cell {cell!r}")
        birth = _lineage_time(times, cell, "birth")
        division = _lineage_time(times, cell, "division")
        lows.append(-np.inf if np.isnan(birth) else birth)
        highs.append(np.inf if np.isnan(division) else division)
    return min(lows), max(highs)


def large_time_band(
    obs_large: pd.DataFrame,
    times: pd.DataFrame,
    *,
    exclude_batches: Sequence[str] = (),
) -> pd.DataFrame:
    """Fit the monotone Large lineage-time prediction band from lifespan bounds."""
    required = {"label_set", "label_kind", "batch", "large_time"}
    if not required.issubset(obs_large.columns):
        raise DataContractError(f"obs_large must contain columns {sorted(required)}")
    numeric_time = pd.to_numeric(obs_large["large_time"], errors="coerce")
    target_times = sorted(float(value) for value in numeric_time.dropna().unique())
    excluded = {str(batch) for batch in exclude_batches}
    fit_rows: list[dict[str, float]] = []
    for position, row in obs_large.reset_index(drop=True).iterrows():
        time = (
            float(numeric_time.iloc[position])
            if not pd.isna(numeric_time.iloc[position])
            else np.nan
        )
        if (
            str(row["label_kind"]) != "lineage"
            or not np.isfinite(time)
            or time <= 0
            or str(row["batch"]) in excluded
        ):
            continue
        low, high = _member_bounds(row["label_set"], times)
        fit_rows.append({"time": time, "lo": low, "hi": OPEN_CAP if np.isinf(high) else high})
    fitted_rows: list[dict[str, object]] = []
    for time in target_times:
        pool = [row for row in fit_rows if abs(row["time"] - time) <= LARGE_POOL_HALF_WIDTH]
        n_pool = len(pool)
        if n_pool < LARGE_BAND_MIN_N:
            fitted_rows.append(
                {
                    "large_time": time,
                    "n_pool": n_pool,
                    "l_raw": -np.inf,
                    "u_raw": np.inf,
                    "l": -np.inf,
                    "u": np.inf,
                    "low_n": True,
                }
            )
            continue
        low_values = np.asarray([row["lo"] for row in pool], dtype=float)
        high_values = np.asarray([row["hi"] for row in pool], dtype=float)
        u_raw = float(np.quantile(high_values, LARGE_BAND_Q[1]))
        finite_high = high_values[np.isfinite(high_values) & (high_values < OPEN_CAP)]
        if finite_high.size == 0 or u_raw > float(np.max(finite_high)):
            u_raw = np.inf
        fitted_rows.append(
            {
                "large_time": time,
                "n_pool": n_pool,
                "l_raw": float(np.quantile(low_values, LARGE_BAND_Q[0])),
                "u_raw": u_raw,
                "l": np.nan,
                "u": np.nan,
                "low_n": False,
            }
        )
    finite_rows = [index for index, row in enumerate(fitted_rows) if not row["low_n"]]
    if finite_rows:
        lower_values = np.asarray(
            [fitted_rows[index]["l_raw"] for index in finite_rows], dtype=float
        )
        weights = np.asarray([fitted_rows[index]["n_pool"] for index in finite_rows], dtype=float)
        lower_fit = isotonic_regression(lower_values, weights=weights, increasing=True).x
        for index, value in zip(finite_rows, lower_fit, strict=True):
            fitted_rows[index]["l"] = float(value)
        first_open = next(
            (index for index in finite_rows if np.isinf(fitted_rows[index]["u_raw"])), None
        )
        if first_open is None:
            upper_rows = finite_rows
        else:
            upper_rows = [index for index in finite_rows if index < first_open]
        if upper_rows:
            upper_values = np.asarray(
                [fitted_rows[index]["u_raw"] for index in upper_rows], dtype=float
            )
            upper_weights = np.asarray(
                [fitted_rows[index]["n_pool"] for index in upper_rows], dtype=float
            )
            upper_fit = isotonic_regression(upper_values, weights=upper_weights, increasing=True).x
            for index, value in zip(upper_rows, upper_fit, strict=True):
                fitted_rows[index]["u"] = float(value)
        if first_open is not None:
            open_time = float(fitted_rows[first_open]["large_time"])
            for index in finite_rows:
                if float(fitted_rows[index]["large_time"]) >= open_time:
                    fitted_rows[index]["u"] = np.inf
    return pd.DataFrame(
        fitted_rows,
        columns=["large_time", "n_pool", "l_raw", "u_raw", "l", "u", "low_n"],
    )


def widened_lifespan(cell: str, times: pd.DataFrame, spread: pd.DataFrame) -> tuple[float, float]:
    """Return the CShaper-widened half-open lifespan of one S6 cell."""
    if cell not in times.index:
        raise DataContractError(f"Unknown S6 cell {cell!r}")
    birth = _lineage_time(times, cell, "birth")
    division = _lineage_time(times, cell, "division")
    low = -np.inf if np.isnan(birth) else birth - _spread_value(spread, cell, "birth")
    high = np.inf if np.isnan(division) else division + _spread_value(spread, cell, "division")
    return float(low), float(high)


def _window_row(windows: pd.DataFrame, dataset: str, stage: str) -> pd.Series:
    """Find one stage-window row for a dataset and stage."""
    if not {"stage", "lo", "hi"}.issubset(windows.columns):
        raise DataContractError("windows must contain stage, lo, and hi columns")
    match = windows.loc[windows["stage"].astype(str) == stage]
    if "dataset" in windows.columns:
        dataset_match = match.loc[match["dataset"].astype(str) == dataset]
        if not dataset_match.empty:
            match = dataset_match
    if len(match) != 1:
        raise DataContractError(f"Expected one stage window for {dataset!r}, {stage!r}")
    return match.iloc[0]


def _band_row(band: pd.DataFrame, time: float) -> pd.Series:
    """Find the exact Large-band row for one valid Large time."""
    if not {"large_time", "l", "u"}.issubset(band.columns):
        raise DataContractError("band must contain large_time, l, and u columns")
    match = band.loc[np.isclose(band["large_time"].astype(float), time, rtol=0.0, atol=0.0)]
    if len(match) != 1:
        raise DataContractError(f"Expected one Large band row for time {time}")
    return match.iloc[0]


def member_intervals(
    obs: pd.DataFrame,
    times: pd.DataFrame,
    spread: pd.DataFrame,
    *,
    rule: str,
    windows: pd.DataFrame | None = None,
    band: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Write one widened time and phase interval for every atomic observation member."""
    if rule not in {"stage_window", "large_band", "large_lifespan"}:
        raise DataContractError(f"Unknown member interval rule {rule!r}")
    required = {
        "dataset",
        "obs_id",
        "embryo_id",
        "batch",
        "stage_nominal",
        "large_time",
        "label_set",
    }
    if not required.issubset(obs.columns):
        raise DataContractError(f"obs must contain columns {sorted(required)}")
    rows: list[dict[str, object]] = []
    for observation in obs.itertuples(index=False):
        values = observation._asdict()
        dataset = str(values["dataset"])
        stage = str(values["stage_nominal"])
        large_time = float(values["large_time"]) if not pd.isna(values["large_time"]) else np.nan
        valid_large_time = np.isfinite(large_time) and large_time > 0
        cells = sorted(parse_label_set(str(values["label_set"])))
        for cell in cells:
            life_lo, life_hi = widened_lifespan(cell, times, spread)
            reason = ""
            if rule in {"large_band", "large_lifespan"} and not valid_large_time:
                time_lo = np.nan
                time_hi = np.nan
                empty = True
                reason = "no_valid_time"
            else:
                if rule == "stage_window":
                    if windows is None:
                        raise DataContractError("stage_window rule needs windows")
                    window = _window_row(windows, dataset, stage)
                    source_lo = float(window["lo"])
                    source_hi = float(window["hi"])
                elif rule == "large_band":
                    if band is None:
                        raise DataContractError("large_band rule needs band")
                    band_row = _band_row(band, large_time)
                    source_lo = float(band_row["l"])
                    source_hi = float(band_row["u"])
                else:
                    source_lo = life_lo
                    source_hi = life_hi
                time_lo = max(source_lo, life_lo)
                time_hi = min(source_hi, life_hi)
                empty = bool(time_lo >= time_hi)
                if empty:
                    reason = "outside_own_lifespan"
            if empty or not np.isfinite(life_lo) or not np.isfinite(life_hi):
                phase_lo = np.nan
                phase_hi = np.nan
            else:
                lifetime = life_hi - life_lo
                phase_lo = (time_lo - life_lo) / lifetime
                phase_hi = (time_hi - life_lo) / lifetime
            rows.append(
                {
                    "dataset": dataset,
                    "obs_id": str(values["obs_id"]),
                    "embryo_id": str(values["embryo_id"]),
                    "batch": str(values["batch"]),
                    "stage_nominal": stage,
                    "large_time": large_time,
                    "cell": cell,
                    "life_lo": life_lo,
                    "life_hi": life_hi,
                    "time_lo": time_lo,
                    "time_hi": time_hi,
                    "empty": empty,
                    "phase_lo": phase_lo,
                    "phase_hi": phase_hi,
                    "rule": rule,
                    "reason": reason,
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "dataset",
            "obs_id",
            "embryo_id",
            "batch",
            "stage_nominal",
            "large_time",
            "cell",
            "life_lo",
            "life_hi",
            "time_lo",
            "time_hi",
            "empty",
            "phase_lo",
            "phase_hi",
            "rule",
            "reason",
        ],
    )
