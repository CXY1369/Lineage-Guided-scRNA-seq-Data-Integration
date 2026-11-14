"""Build metadata-only unit windows and the milestone 0c1 census.

Inputs
------
Anchor ``Unit`` objects, metadata-only observation frames, timing interval tables, and
the Sulston lineage-time table.

Outputs
-------
Unit-window checks, per-observation Large eligibility tables, census summaries, and the
Tintori bracket table.

Design references
-----------------
v0.5 §3.4–§3.6 and task spec 0c1 §§7–10, D9–D15, and D23.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Any

import numpy as np
import pandas as pd

import lgi.anchors
import lgi.timing
from lgi.labels import parse_label_set, serialize_label_set

TC_PRIMARY: dict[str, str] = {
    "1-cell": "1",
    "2-cell": "2",
    "4-cell": "4",
    "8-cell": "8",
}
TC_BRACKET: dict[str, tuple[str, str]] = {"16-cell": ("15", "28")}
MIN_COMPLETE_EMBRYOS = 2
MIN_LARGE_BATCHES = 2
_STATUSES = (
    "bracket",
    "excluded_cross_lineage",
    "excluded_germline",
    "fail_c1",
    "fail_c2",
    "insufficient_embryos",
    "fail_c4",
    "insufficient_batches",
    "sensitivity_only",
    "pending_bias_bound",
    "primary",
)


@dataclass(frozen=True)
class UnitWindow:
    """Identify one unit restricted to one stage pairing and census layer."""

    unit: lgi.anchors.Unit
    stage_a: str
    stage_b: str
    layer: str


def _parse(value: object) -> frozenset[str]:
    return value if isinstance(value, frozenset) else parse_label_set(str(value))


def _unit_frame(
    frame: pd.DataFrame, label_sets: frozenset[frozenset[str]], stage: str | None
) -> pd.DataFrame:
    parsed = frame["label_set"].map(_parse)
    selected = frame.loc[parsed.isin(label_sets)]
    if stage is not None:
        selected = selected.loc[selected["stage_nominal"].astype(str) == stage]
    return selected.copy()


def _stage_values(frame: pd.DataFrame, label_sets: frozenset[frozenset[str]]) -> set[str]:
    if frame.empty:
        return set()
    parsed = frame["label_set"].map(_parse)
    return {
        str(value) for value in frame.loc[parsed.isin(label_sets), "stage_nominal"] if str(value)
    }


def unit_windows(
    units: Sequence[lgi.anchors.Unit],
    obs_a: pd.DataFrame,
    obs_b: pd.DataFrame,
    side_a: str,
    side_b: str,
) -> list[UnitWindow]:
    """Split anchor units into the stage-specific windows required by 0c1.

    Parameters
    ----------
    units : sequence of lgi.anchors.Unit
        Unchanged 0a anchor units.
    obs_a, obs_b : pandas.DataFrame
        Metadata-only observation tables for the two sides.
    side_a, side_b : str
        Dataset names, either ``tintori``/``cole`` or ``cole``/``large``.

    Returns
    -------
    list[UnitWindow]
        Deterministically ordered unit windows.

    Raises
    ------
    ValueError
        If the dataset pair is not one of the two 0c1 pairs.

    Notes
    -----
    Design ref: task spec 0c1 §7 and D15. Cole stages are never pooled within a unit.
    """
    if (side_a, side_b) not in {("tintori", "cole"), ("cole", "large")}:
        raise ValueError(f"Invalid census dataset pair: {side_a!r}, {side_b!r}")
    windows: list[UnitWindow] = []
    for unit in units:
        stages_a = _stage_values(obs_a, unit.label_sets_a)
        stages_b = _stage_values(obs_b, unit.label_sets_b)
        if (side_a, side_b) == ("tintori", "cole"):
            for stage_a, stage_b in TC_PRIMARY.items():
                if stage_a in stages_a and stage_b in stages_b:
                    windows.append(UnitWindow(unit, stage_a, stage_b, "primary"))
            if "16-cell" in stages_a:
                for stage_b in TC_BRACKET["16-cell"]:
                    if stage_b in stages_b:
                        windows.append(UnitWindow(unit, "16-cell", stage_b, "bracket"))
        elif stages_a and stages_b:
            for stage_a in sorted(stages_a, key=lgi.anchors.stage_sort_key):
                windows.append(UnitWindow(unit, stage_a, "", "primary"))
        elif stages_a and unit.label_sets_b and not stages_b:
            for stage_a in sorted(stages_a, key=lgi.anchors.stage_sort_key):
                if not _unit_frame(obs_b, unit.label_sets_b, None).empty:
                    windows.append(UnitWindow(unit, stage_a, "", "primary"))
    return windows


def _interval_rows(
    intervals: pd.DataFrame,
    obs_id: str,
    cell: str,
    rule: str,
) -> pd.DataFrame:
    if intervals.empty:
        return intervals
    mask = (
        intervals["obs_id"].astype(str).eq(obs_id)
        & intervals["cell"].astype(str).eq(cell)
        & intervals["rule"].astype(str).eq(rule)
    )
    return intervals.loc[mask]


def _is_empty(row: Mapping[str, Any]) -> bool:
    if bool(row.get("empty", False)):
        return True
    lo = float(row.get("time_lo", np.nan))
    hi = float(row.get("time_hi", np.nan))
    return not (isfinite(lo) or lo == -np.inf) or not (isfinite(hi) or hi == np.inf) or lo >= hi


def _intersects(first: Mapping[str, Any], second: Mapping[str, Any]) -> bool:
    first_lo = float(first["time_lo"])
    first_hi = float(first["time_hi"])
    second_lo = float(second["time_lo"])
    second_hi = float(second["time_hi"])
    return max(first_lo, second_lo) < min(first_hi, second_hi)


def _first_interval(
    intervals: pd.DataFrame, obs_id: str, cell: str, rule: str
) -> Mapping[str, Any] | None:
    rows = _interval_rows(intervals, obs_id, cell, rule)
    if rows.empty:
        return None
    return rows.iloc[0].to_dict()


def _first_stage_interval(
    intervals: pd.DataFrame, cell: str, stage: str
) -> Mapping[str, Any] | None:
    if intervals.empty:
        return None
    rows = intervals.loc[
        intervals["cell"].astype(str).eq(cell)
        & intervals["stage_nominal"].astype(str).eq(stage)
        & intervals["rule"].astype(str).eq("stage_window")
    ]
    if rows.empty:
        return None
    nonempty = rows.loc[~rows.apply(_is_empty, axis=1)]
    return (nonempty if not nonempty.empty else rows).iloc[0].to_dict()


def _valid_time(value: object) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return isfinite(number) and number > 0


def _eligibility_record(
    obs_row: Mapping[str, Any],
    cells: frozenset[str],
    intervals_cole: pd.DataFrame,
    intervals_large: pd.DataFrame,
    stage: str,
    rule: str,
) -> dict[str, object]:
    obs_id = str(obs_row["obs_id"])
    large_rows = {
        cell: _first_interval(
            intervals_large, obs_id, cell, "large_band" if rule == "b" else "large_lifespan"
        )
        for cell in cells
    }
    cole_rows = {cell: _first_stage_interval(intervals_cole, cell, stage) for cell in cells}
    invalid = not _valid_time(obs_row.get("large_time", np.nan))
    outside = {cell for cell, row in large_rows.items() if row is None or _is_empty(row)}
    no_overlap = {
        cell
        for cell in cells
        if cell not in outside
        and (
            cole_rows[cell] is None
            or _is_empty(cole_rows[cell])
            or not _intersects(large_rows[cell], cole_rows[cell])
        )
    }
    if invalid:
        reason = "no_valid_time"
        failing = set(cells)
    elif outside:
        reason = "outside_own_lifespan"
        failing = outside | no_overlap
    elif no_overlap:
        reason = "no_overlap"
        failing = no_overlap
    else:
        reason = ""
        failing = set()
    band_row = next((row for row in large_rows.values() if row is not None), {})
    return {
        "obs_id": obs_id,
        "batch": str(obs_row.get("batch", "")),
        "large_time": obs_row.get("large_time", np.nan),
        "label_set": serialize_label_set(cells),
        "eligible": not reason,
        "reason": reason,
        "failing_cells": serialize_label_set(frozenset(failing)),
        "band_l": band_row.get("band_l", band_row.get("time_lo", np.nan)),
        "band_u": band_row.get("band_u", band_row.get("time_hi", np.nan)),
    }


def large_eligibility(
    window: UnitWindow,
    obs_large: pd.DataFrame,
    intervals_a: pd.DataFrame,
    intervals_b: pd.DataFrame,
    *,
    rule: str,
) -> pd.DataFrame:
    """Check every Large observation independently under rule (a) or (b).

    Parameters
    ----------
    window : UnitWindow
        Cole–Large unit-window.
    obs_large : pandas.DataFrame
        QC-passing Large observations.
    intervals_a, intervals_b : pandas.DataFrame
        Cole and Large member-interval tables; their order is immaterial because the
        ``dataset`` column identifies each side.
    rule : {"a", "b"}
        Whole-lifespan rule (a) or calibrated-band rule (b).

    Returns
    -------
    pandas.DataFrame
        One row per Large observation with eligibility, reason, failing cells, and band
        endpoints.

    Raises
    ------
    ValueError
        If ``rule`` is not ``"a"`` or ``"b"``.

    Notes
    -----
    Design ref: task spec 0c1 §7, D9, and D14. Large intervals are never unioned across
    observations, and reason precedence is fixed as no-valid-time, outside-lifespan,
    then no-overlap.
    """
    if rule not in {"a", "b"}:
        raise ValueError(f"Unknown Large eligibility rule: {rule!r}")
    large_dataset = (
        intervals_a["dataset"].astype(str).eq("large").any() if "dataset" in intervals_a else False
    )
    if large_dataset:
        intervals_large, intervals_cole = intervals_a, intervals_b
    else:
        intervals_cole, intervals_large = intervals_a, intervals_b
    selected = _unit_frame(obs_large, window.unit.label_sets_b, None)
    rows = [
        _eligibility_record(
            row._asdict(),
            _parse(row.label_set),
            intervals_cole,
            intervals_large,
            window.stage_a,
            rule,
        )
        for row in selected.itertuples(index=False)
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "obs_id",
            "batch",
            "large_time",
            "label_set",
            "eligible",
            "reason",
            "failing_cells",
            "band_l",
            "band_u",
        ],
    )


def _condition_four_tintori_cole(
    window: UnitWindow,
    obs_a: pd.DataFrame,
    obs_b: pd.DataFrame,
    intervals_a: pd.DataFrame,
    intervals_b: pd.DataFrame,
) -> tuple[bool, str]:
    failing: list[str] = []
    for cell in sorted(window.unit.cells):
        rows_a = intervals_a.loc[
            intervals_a["obs_id"].astype(str).isin(obs_a["obs_id"].astype(str))
            & intervals_a["cell"].astype(str).eq(cell)
            & intervals_a["rule"].astype(str).eq("stage_window")
        ]
        rows_b = intervals_b.loc[
            intervals_b["obs_id"].astype(str).isin(obs_b["obs_id"].astype(str))
            & intervals_b["cell"].astype(str).eq(cell)
            & intervals_b["rule"].astype(str).eq("stage_window")
        ]
        row_a = next((row.to_dict() for _, row in rows_a.iterrows() if not _is_empty(row)), None)
        row_b = next((row.to_dict() for _, row in rows_b.iterrows() if not _is_empty(row)), None)
        if row_a is None or row_b is None:
            failing.append(cell)
        elif not _intersects(row_a, row_b):
            failing.append(cell)
    if not failing:
        return True, ""
    current_a = intervals_a.loc[
        intervals_a["obs_id"].astype(str).isin(obs_a["obs_id"].astype(str))
        & intervals_a["rule"].astype(str).eq("stage_window")
    ]
    current_b = intervals_b.loc[
        intervals_b["obs_id"].astype(str).isin(obs_b["obs_id"].astype(str))
        & intervals_b["rule"].astype(str).eq("stage_window")
    ]
    stage_empty = any(
        not frame.empty and all(_is_empty(row) for _, row in frame.iterrows())
        for frame in (current_a, current_b)
    )
    reason = "stage_window_empty" if stage_empty else f"no_overlap:{'|'.join(failing)}"
    return False, reason


def _label_counts(frame: pd.DataFrame) -> str:
    counts: dict[str, int] = {}
    for value in frame.get("label_set", pd.Series(dtype=str)):
        label = str(value)
        counts[label] = counts.get(label, 0) + 1
    return ";".join(f"{label}:{counts[label]}" for label in sorted(counts))


def _stage_size(dataset: str, stage: str) -> int | float:
    sizes = getattr(lgi.timing, f"{dataset.upper()}_STAGE_SIZES", {})
    return sizes.get(stage, np.nan)


def _separability_details(
    label_sets: Iterable[frozenset[str]], obs_cole: pd.DataFrame, obs_tintori: pd.DataFrame
) -> tuple[str, str, str]:
    labels = list(label_sets)
    if labels and all(len(label) == 1 for label in labels):
        return "singleton", "", ""
    singleton_sources: dict[str, set[tuple[str, str]]] = {}
    for dataset, frame in (("cole", obs_cole), ("tintori", obs_tintori)):
        if frame.empty:
            continue
        for row in frame.itertuples(index=False):
            label = _parse(row.label_set)
            if len(label) == 1:
                singleton_sources.setdefault(next(iter(label)), set()).add(
                    (dataset, str(row.stage_nominal))
                )
    missing = {
        cell
        for label in labels
        if len(label) > 1
        for cell in label
        if cell not in singleton_sources
    }
    if missing:
        return "unseparable", "", ""
    sources = sorted(
        {source for label in labels for cell in label for source in singleton_sources[cell]}
    )
    datasets = ";".join(sorted({dataset for dataset, _ in sources}))
    stages = (
        ";".join(sorted({stage for _, stage in sources}, key=lgi.anchors.stage_sort_key))
        if sources
        else ""
    )
    return "separable", datasets, stages


def separability(
    label_sets: Iterable[frozenset[str] | str],
    obs_cole: pd.DataFrame,
    obs_tintori: pd.DataFrame,
) -> str:
    """Classify eligible Large labels as singleton, separable, or unseparable.

    Parameters
    ----------
    label_sets : iterable
        Eligible Large label sets.
    obs_cole, obs_tintori : pandas.DataFrame
        QC-passing Cole and Tintori metadata used for one-member separators.

    Returns
    -------
    str
        One of ``singleton``, ``separable``, or ``unseparable``.

    Raises
    ------
    None

    Notes
    -----
    Design ref: task spec 0c1 §7 and D12. A multi-member label is separable only when
    every member has a one-member label somewhere on Cole or Tintori; another
    multi-member label does not separate it.
    """
    parsed = [_parse(value) for value in label_sets]
    return _separability_details(parsed, obs_cole, obs_tintori)[0]


def window_status(window: UnitWindow, row: Mapping[str, Any], *, rule: str | None = None) -> str:
    """Apply the fixed first-match status ordering to one checked unit-window.

    Parameters
    ----------
    window : UnitWindow
        Unit-window being summarized.
    row : mapping
        Condition and support fields from ``check_unit_window``.
    rule : {"a", "b"}, optional
        Select suffixed Cole–Large fields; omitted for generic or Tintori–Cole rows.

    Returns
    -------
    str
        The first matching status from task spec §7.

    Raises
    ------
    ValueError
        If ``rule`` is not ``None``, ``"a"``, or ``"b"``.

    Notes
    -----
    Design ref: task spec 0c1 §7 and D11/D23. Bracket, cross-lineage, and germline
    exclusions precede condition and support failures; condition-4 failure precedes
    insufficient Large batches.
    """
    if rule not in {None, "a", "b"}:
        raise ValueError(f"Unknown status rule: {rule!r}")
    suffix = "" if rule is None else f"_{rule}"
    if window.layer == "bracket":
        return "bracket"
    if bool(row.get("has_cross_lineage", False)):
        return "excluded_cross_lineage"
    if window.unit.cells & {"Z2", "Z3"}:
        return "excluded_germline"
    if not bool(row.get("p1_union_equal", False)):
        return "fail_c1"
    if not bool(row.get("p2_disjoint_a", False)) or not bool(row.get("p2_disjoint_b", False)):
        return "fail_c2"
    for key in ("p3_n_complete_a", "p3_n_complete_b"):
        value = int(row.get(key, -1))
        if value >= 0 and value < MIN_COMPLETE_EMBRYOS:
            return "insufficient_embryos"
    c4_pass = bool(row.get(f"c4_pass{suffix}", row.get("c4_pass", False)))
    if not c4_pass:
        return "fail_c4"
    n_batches = row.get(f"n_batches{suffix}", row.get("n_batches", None))
    if n_batches is not None and int(n_batches) < MIN_LARGE_BATCHES:
        return "insufficient_batches"
    class_name = str(row.get(f"class{suffix}", row.get("class", "")))
    if class_name == "unseparable":
        return "sensitivity_only"
    if class_name == "separable":
        return "pending_bias_bound"
    return "primary"


def check_unit_window(
    window: UnitWindow,
    obs_a: pd.DataFrame,
    obs_b: pd.DataFrame,
    intervals_a: pd.DataFrame,
    intervals_b: pd.DataFrame,
    *,
    obs_tintori: pd.DataFrame | None = None,
) -> dict[str, object]:
    """Check conditions 1–4, support, classes, and statuses for one window.

    Parameters
    ----------
    window : UnitWindow
        Stage-specific anchor unit.
    obs_a, obs_b : pandas.DataFrame
        Metadata-only observation frames for the two datasets.
    intervals_a, intervals_b : pandas.DataFrame
        Member-interval frames produced by ``lgi.timing.member_intervals``.
    obs_tintori : pandas.DataFrame, optional
        Full QC-passing Tintori observations used for Cole–Large separability. Required
        for Cole–Large and unused for Tintori–Cole.

    Returns
    -------
    dict
        The unchanged anchor row plus condition-4, class, support, weights, and status
        fields required by the 0c1 census.

    Raises
    ------
    ValueError
        If the observation frames do not describe one of the two supported pairs, or if
        Cole–Large is called without ``obs_tintori``.

    Notes
    -----
    Design ref: task spec 0c1 §7 and D9–D15/D23. Conditions 1–3 are delegated to the
    unchanged ``lgi.anchors.check_unit`` implementation.
    """
    datasets_a = set(obs_a.get("dataset", pd.Series(dtype=str)).astype(str))
    datasets_b = set(obs_b.get("dataset", pd.Series(dtype=str)).astype(str))
    side_a = next(iter(datasets_a), "")
    side_b = next(iter(datasets_b), "")
    if (side_a, side_b) not in {("tintori", "cole"), ("cole", "large")}:
        raise ValueError(f"Invalid census dataset pair: {side_a!r}, {side_b!r}")
    if side_b == "large" and obs_tintori is None:
        raise ValueError("Cole–Large checks require the full Tintori observation frame")
    selected_a = _unit_frame(obs_a, window.unit.label_sets_a, window.stage_a)
    selected_b = _unit_frame(
        obs_b, window.unit.label_sets_b, window.stage_b if side_b == "cole" else None
    )
    row = dict(lgi.anchors.check_unit(window.unit, selected_a, selected_b, side_a, side_b))
    if side_b == "cole":
        c4_pass, c4_reason = _condition_four_tintori_cole(
            window, selected_a, selected_b, intervals_a, intervals_b
        )
        row.update(
            {
                "c4_pass": c4_pass,
                "c4_reason": c4_reason,
                "member_weights_a": "equal",
                "member_weights_b": "equal",
            }
        )
        row["status"] = window_status(window, row)
        return row

    eligibilities: dict[str, pd.DataFrame] = {
        rule: large_eligibility(window, selected_b, intervals_a, intervals_b, rule=rule)
        for rule in ("a", "b")
    }
    cole_intervals = intervals_a.loc[
        intervals_a["obs_id"].astype(str).isin(selected_a["obs_id"].astype(str))
        & intervals_a["rule"].astype(str).eq("stage_window")
    ]
    cole_stage_empty = not cole_intervals.empty and all(
        _is_empty(row) for _, row in cole_intervals.iterrows()
    )
    for rule, eligibility in eligibilities.items():
        eligible = eligibility.loc[eligibility["eligible"].astype(bool)]
        covered = (
            frozenset().union(*(_parse(value) for value in eligible["label_set"]))
            if not eligible.empty
            else frozenset()
        )
        c4_pass = covered == window.unit.cells
        if cole_stage_empty:
            c4_pass = False
            c4_reason = "stage_window_empty"
        elif c4_pass:
            c4_reason = ""
        elif eligibility.empty or not eligibility["eligible"].astype(bool).any():
            c4_reason = "union_lost"
        else:
            c4_reason = "union_lost"
        batches = int(eligible["batch"].nunique()) if not eligible.empty else 0
        label_sets = [_parse(value) for value in eligible["label_set"]]
        class_name, datasets, stages = _separability_details(label_sets, obs_a, obs_tintori)
        row.update(
            {
                f"c4_pass_{rule}": c4_pass,
                f"c4_reason_{rule}": c4_reason,
                f"n_eligible_{rule}": len(eligible),
                f"n_batches_{rule}": batches,
                f"class_{rule}": class_name,
                f"separating_datasets_{rule}": datasets,
                f"separating_stages_{rule}": stages,
                f"large_label_counts_{rule}": _label_counts(eligible),
            }
        )
        row[f"status_{rule}"] = window_status(window, row, rule=rule)
    row["n_obs_large"] = len(selected_b)
    row["n_removed_b"] = int(row["n_obs_large"]) - int(row["n_eligible_b"])
    row["c4_pass"] = row["c4_pass_b"]
    row["c4_reason"] = row["c4_reason_b"]
    row["status"] = row["status_b"]
    row["large_eligibility_a"] = eligibilities["a"]
    row["large_eligibility_b"] = eligibilities["b"]
    return row


def _summary_row(
    group: list[Mapping[str, Any]], layer: str, stage_a: str, stage_b: str
) -> dict[str, object]:
    is_large = any("status_a" in item or "c4_pass_a" in item for item in group)
    row: dict[str, object] = {
        "layer": layer,
        "stage_a": stage_a,
        "stage_b": stage_b,
        "n_atomic_a": _stage_size("cole" if is_large else "tintori", stage_a),
        "n_atomic_b": np.nan if is_large else _stage_size("cole", stage_b),
        "n_unit_windows": len(group),
        "n_c1_pass": sum(bool(item.get("p1_union_equal", False)) for item in group),
        "n_c2_pass": sum(
            bool(item.get("p2_disjoint_a", False) and item.get("p2_disjoint_b", False))
            for item in group
        ),
        "n_c3_a_ge2": sum(
            int(item.get("p3_n_complete_a", -1)) >= MIN_COMPLETE_EMBRYOS for item in group
        ),
        "n_c3_b_ge2": (
            np.nan
            if is_large
            else sum(int(item.get("p3_n_complete_b", -1)) >= MIN_COMPLETE_EMBRYOS for item in group)
        ),
        "n_c4_pass": sum(bool(item.get("c4_pass_b", item.get("c4_pass", False))) for item in group),
        "n_cross_lineage": sum(bool(item.get("has_cross_lineage", False)) for item in group),
    }
    for status in _STATUSES:
        row[f"n_status_{status}"] = sum(
            item.get("status_b", item.get("status")) == status for item in group
        )
    if is_large:
        row["n_c4_pass_a"] = sum(bool(item.get("c4_pass_a", False)) for item in group)
        for status in _STATUSES:
            row[f"n_status_{status}_a"] = sum(item.get("status_a") == status for item in group)
        for class_name in ("singleton", "separable", "unseparable"):
            row[f"n_{class_name}_a"] = sum(item.get("class_a") == class_name for item in group)
            row[f"n_{class_name}_b"] = sum(item.get("class_b") == class_name for item in group)
        row["n_obs_large"] = sum(int(item.get("n_obs_large", 0)) for item in group)
        row["n_eligible_a"] = sum(int(item.get("n_eligible_a", 0)) for item in group)
        row["n_eligible_b"] = sum(int(item.get("n_eligible_b", 0)) for item in group)
        row["n_large_support_a"] = sum(
            int(item.get("n_batches_a", 0)) >= MIN_LARGE_BATCHES for item in group
        )
        row["n_large_support_b"] = sum(
            int(item.get("n_batches_b", 0)) >= MIN_LARGE_BATCHES for item in group
        )
    return row


def census_summary(
    rows: Iterable[Mapping[str, Any]] | pd.DataFrame,
    *,
    pair: str | None = None,
) -> pd.DataFrame:
    """Aggregate checked unit-windows into the frozen census summary columns.

    Parameters
    ----------
    rows : iterable of mappings or pandas.DataFrame
        Unit-window check rows.
    pair : {"tintori_cole", "cole_large"}, optional
        Select the Large sensitivity columns when summarizing Cole–Large rows.

    Returns
    -------
    pandas.DataFrame
        One row per stage pairing, with condition, status, class, and eligibility counts.

    Raises
    ------
    ValueError
        If ``pair`` is not recognized.

    Notes
    -----
    Design ref: task spec 0c1 §§8 and 10. The input rows retain each condition's own
    result; the summary adds counts without replacing those results.
    """
    if pair not in {None, "tintori_cole", "cole_large"}:
        raise ValueError(f"Unknown census summary pair: {pair!r}")
    records = rows.to_dict("records") if isinstance(rows, pd.DataFrame) else list(rows)
    groups: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    for item in records:
        key = (
            str(item.get("layer", "primary")),
            str(item.get("stage_a", "")),
            str(item.get("stage_b", "")),
        )
        groups.setdefault(key, []).append(item)
    output = [_summary_row(group, *key) for key, group in sorted(groups.items())]
    return pd.DataFrame(output)


def _stage_label_unions(frame: pd.DataFrame, stage: str) -> list[frozenset[str]]:
    selected = frame.loc[frame["stage_nominal"].astype(str).eq(stage)].copy()
    unions: list[frozenset[str]] = []
    for _, embryo in selected.groupby("embryo_id", sort=True, dropna=False):
        cells = frozenset().union(*(_parse(value) for value in embryo["label_set"]))
        if cells:
            unions.append(cells)
    return unions


def _bracket_counts(frame: pd.DataFrame, stage: str, target: frozenset[str]) -> tuple[int, int]:
    """Count coverage and complete embryos for one bracket target label set."""
    if not target:
        return 0, 0
    selected = frame.loc[frame["stage_nominal"].astype(str).eq(stage)]
    n_cover = 0
    n_complete = 0
    for _, embryo in selected.groupby("embryo_id", sort=True, dropna=False):
        intersecting = embryo.loc[
            embryo["label_set"].map(lambda value: bool(_parse(value) & target))
        ]
        if intersecting.empty:
            continue
        label_union = frozenset().union(*(_parse(value) for value in intersecting["label_set"]))
        if not target.issubset(label_union):
            continue
        n_cover += 1
        library_cells = int(intersecting["cells_per_library"].sum())
        if label_union == target and library_cells == len(target):
            n_complete += 1
    return n_cover, n_complete


def bracket_table(
    obs_tintori: pd.DataFrame,
    obs_cole: pd.DataFrame,
    times: pd.DataFrame,
) -> pd.DataFrame:
    """Build the Tintori 16-cell earlier/later bracket table.

    Parameters
    ----------
    obs_tintori, obs_cole : pandas.DataFrame
        Metadata-only observation frames.
    times : pandas.DataFrame
        Sulston lineage-time table indexed by cell, with a ``parent`` column.

    Returns
    -------
    pandas.DataFrame
        One row per atomic Tintori 16-cell member with bracket labels and counts.

    Raises
    ------
    KeyError
        If a bracket cell is absent from ``times``.

    Notes
    -----
    Design ref: task spec 0c1 §9 and D13. ``later`` uses only direct children; it never
    falls through to grandchildren. Cole counts retain coverage and separately apply
    the complete-embryo rule to observations whose labels intersect the target.
    """
    k24_list = _stage_label_unions(obs_tintori, "16-cell")
    k15_list = _stage_label_unions(obs_cole, "15")
    k28_list = _stage_label_unions(obs_cole, "28")
    k24 = frozenset().union(*k24_list) if k24_list else frozenset()
    k15 = frozenset().union(*k15_list) if k15_list else frozenset()
    k28 = frozenset().union(*k28_list) if k28_list else frozenset()
    parent_column = "parent" if "parent" in times.columns else "parent_cell"
    rows: list[dict[str, object]] = []
    labels: dict[str, str] = {}
    for record in obs_tintori.loc[
        obs_tintori["stage_nominal"].astype(str).eq("16-cell")
    ].itertuples(index=False):
        for cell in _parse(record.label_set):
            labels.setdefault(cell, str(record.label_raw))
    for cell in sorted(k24):
        if cell in k15:
            earlier = cell
        else:
            parent = str(times.loc[cell, parent_column])
            earlier = parent if parent in k15 else ""
        if cell in k28:
            later = cell
        else:
            children = [name for name, value in times[parent_column].items() if str(value) == cell]
            later = "|".join(sorted(child for child in children if child in k28))
        cover15, complete15 = _bracket_counts(obs_cole, "15", _parse(earlier))
        cover28, complete28 = _bracket_counts(obs_cole, "28", _parse(later))
        rows.append(
            {
                "cell": cell,
                "tintori_label": labels.get(cell, ""),
                "earlier": earlier,
                "later": later,
                "n_cover_cole15": cover15,
                "n_complete_cole15": complete15,
                "n_cover_cole28": cover28,
                "n_complete_cole28": complete28,
                "same_cell_all_three": cell in k15 and cell in k24 and cell in k28,
                "interpolation_check_unit": cell == "Ea",
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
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
        ],
    )
