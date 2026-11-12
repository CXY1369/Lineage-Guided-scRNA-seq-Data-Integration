"""Encode the approved phase-0 V-gate preregistration, revision r2.1.

This module implements ``docs/plans/2026-11-10-phase0-vgate-preregistration-claude.md``.
Any change to its rules, constants, or ordering is a deviation under section 8 of that
preregistration.  Random generators are injected by the caller so this module never
constructs one itself.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lgi import simstudy, vgates

STUDY_SEED = 20261110
SMOKE_SEED = 20261111
N_REP = 60
N_BOOT = 100
MIN_BOOT_OK = 50
N_DRAWS = 2000

SET_M = {
    "nominal": 0,
    "tintori_like": 27,
    "cole_counts_L47": 30,
    "cole_counts_L70": 31,
    "cole_counts_L110": 32,
}
SET_THETA = {"theta_0": 4, "theta_10": 5, "cole_counts_L70_theta10": 33}
SET_C = {"swap_0.5": 20, "shuffle": 21}
SET_P = {
    "prior_shift_0.1": 23,
    "prior_width_0.5": 24,
    "prior_width_2": 25,
    "prior_speed_true": 26,
}
SET_B = {
    "L_half": 1,
    "L_double": 2,
    "L_200": 3,
    "theta_60": 6,
    "units_3": 7,
    "units_10": 8,
    "units_20": 9,
    "curv_0": 10,
    "curv_0.5": 11,
    "window_0.1": 12,
    "window_0.6": 13,
    "drop_0.2": 14,
    "nonprop": 15,
    "counts": 16,
    "counts_sigma_0.5": 17,
    "counts_zi_0.2": 18,
    "state_bias": 19,
    "contaminate_0.2": 22,
    "stress_counts_drop_curv": 28,
    "stress_units3_contaminate": 29,
}
VARIANT_CONFIG = {"within": 8, "next_generation": 10}
V5_CONFIGS = {
    ("within", "euclid"): 20,
    ("next_generation", "euclid"): 21,
    ("within", "zscore"): 22,
    ("next_generation", "zscore"): 23,
}
SINGLE_CONFIGS_M = (0, 4, 8, 10, 20, 21, 22, 23)
SINGLE_CONFIGS = (8, 10, 20, 21, 22, 23)
PAIR_CONFIGS = (8, 10)
FULL_CONFIGS = (0, 4)
PLATFORMS = {
    "P47": (None, "cole_counts_L47"),
    "P70": (70.0, "cole_counts_L70"),
    "P110": (110.0, "cole_counts_L110"),
}
OFFSETS = (0.0, 0.10, 0.20, 0.25)
PAIR_INDEX = {
    (platform, offset): 34 + platform_index * 4 + offset_index
    for platform_index, platform in enumerate(PLATFORMS)
    for offset_index, offset in enumerate(OFFSETS)
}
INFO_MIN = 0.3
COVER_MIN = (9, 10)
BIAS_MARGIN = 0.10
V5_MAX = 0.20
NEAR = 0.05
FAR = 0.25
RATE_NEAR_MIN = (9, 10)
RATE_FAR_MAX = (1, 5)
ROW_FLOOR = 20
SCALE_RATIO_FLAG = 2.0
DELTA_BINS = (0.0, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, np.inf)
TARGET_ORDER = ("tau_start", "tau_end", "s")
GATE_ORDER = ("V1", "V5", "V7", "V8")
STRING_COLUMNS = {
    "scenario",
    "pair",
    "dataset",
    "variant",
    "metric",
    "space",
    "target",
    "reason",
    "post_reason",
    "failures",
    "boot_failures",
}


@dataclass(frozen=True)
class RunSpec:
    """One single or paired run in the preregistered study plan."""

    kind: str
    set: str
    index: int
    stream_index: int
    scenario: simstudy.Scenario | simstudy.PairScenario
    platform: str
    offset: float | None
    config_ids: tuple[int, ...]
    base_log_expr: np.ndarray | None
    base_log_expr_a: np.ndarray | None
    base_log_expr_b: np.ndarray | None


def _frozen(scenario: simstudy.Scenario, **changes: Any) -> simstudy.Scenario:
    """Apply the frozen estimator fields."""
    return replace(
        scenario,
        boot_method="stratified_mad",
        min_boot_ok=MIN_BOOT_OK,
        s_interval="boot_geometry",
        **changes,
    )


def study_plan(all_scenarios: Sequence[simstudy.Scenario], cole_base: np.ndarray) -> list[RunSpec]:
    """Build singles and correct-prior/twin pairs in preregistration order."""
    if len(all_scenarios) != 34:
        raise ValueError(f"all_scenarios must contain 34 scenarios, got {len(all_scenarios)}")
    base = np.asarray(cole_base)
    by_name = {scenario.name: scenario for scenario in all_scenarios}
    set_by_index = {
        **{index: "M" for index in SET_M.values()},
        **{index: "Theta" for index in SET_THETA.values()},
        **{index: "C" for index in SET_C.values()},
        **{index: "P" for index in SET_P.values()},
        **{index: "B" for index in SET_B.values()},
    }
    plan: list[RunSpec] = []
    for index, scenario in enumerate(all_scenarios):
        frozen = _frozen(scenario)
        config_ids = SINGLE_CONFIGS_M if index in SET_M.values() else SINGLE_CONFIGS
        base_value = base if frozen.counts_base == "cole" else None
        plan.append(
            RunSpec(
                "single",
                set_by_index[index],
                index,
                0 if index in SET_P.values() else index,
                frozen,
                "",
                None,
                config_ids,
                base_value,
                None,
                None,
            )
        )
    for platform, (a_length, b_name) in PLATFORMS.items():
        for offset in OFFSETS:
            a_changes = {"segment_length": a_length} if a_length is not None else {}
            a = _frozen(by_name["nominal"], window_centre_spread=0.1, **a_changes)
            b = _frozen(by_name[b_name], window_centre_spread=0.1, prior_shift=offset)
            index = PAIR_INDEX[(platform, offset)]
            pair_name = f"{platform}_d{round(100 * offset):d}"
            pair = simstudy.PairScenario(pair_name, a, b, offset)
            plan.append(
                RunSpec(
                    "pair",
                    "pair",
                    index,
                    index,
                    pair,
                    platform,
                    offset,
                    PAIR_CONFIGS,
                    None,
                    None,
                    base,
                )
            )
            if offset > 0:
                twin_b = _frozen(by_name[b_name], window_centre_spread=0.1, prior_shift=0.0)
                twin_name = f"{pair_name}_twin"
                twin = simstudy.PairScenario(twin_name, a, twin_b, offset)
                plan.append(
                    RunSpec(
                        "pair",
                        "twin",
                        index,
                        index,
                        twin,
                        platform,
                        offset,
                        PAIR_CONFIGS,
                        None,
                        None,
                        base,
                    )
                )
    return plan


def read_tables(input_dir: Path, prefix: str) -> dict[str, pd.DataFrame]:
    """Read simulation tables as strings, then convert their numeric columns."""
    tables = {}
    for name in ("scenarios", "replicates", "summary", "pairs"):
        frame = pd.read_csv(
            input_dir / f"{prefix}_{name}.tsv", sep="\t", dtype=str, keep_default_na=False
        )
        string_columns = STRING_COLUMNS
        if name == "scenarios":
            string_columns = STRING_COLUMNS | {
                "name",
                "set",
                "platform",
                "pair_platform",
                "counts_base",
                "boot_method",
                "s_interval",
                "corruption",
            }
        for column in frame.columns:
            if column not in string_columns:
                frame[column] = pd.to_numeric(frame[column].replace("", np.nan))
        tables[name] = frame
    return tables


def gate_state(states: Sequence[str]) -> str:
    """Collapse rule states with fail taking precedence over insufficient."""
    values = list(states)
    if not values or any(value not in {"pass", "fail", "insufficient"} for value in values):
        raise ValueError(f"unknown or empty gate states: {values!r}")
    if "fail" in values:
        return "fail"
    if "insufficient" in values:
        return "insufficient"
    return "pass"


def _config_id(row: pd.Series) -> int:
    """Map a replicate row's configuration fields to its integer id."""
    triple = (row["variant"], row["metric"], row["space"])
    try:
        return simstudy.CONFIGS.index(triple)
    except ValueError as error:
        raise ValueError(f"unknown configuration {triple!r}") from error


def _canonical_replicates(rows: pd.DataFrame) -> pd.DataFrame:
    """Sort replicate rows independently of their input order."""
    frame = rows.copy()
    key = ["scenario", "replicate", "variant", "metric", "space", "target"]
    if frame.duplicated(key).any():
        raise ValueError("replicate rows must have unique keys")
    frame["_configuration"] = frame.apply(_config_id, axis=1)
    frame["_target_order"] = frame["target"].map({name: i for i, name in enumerate(TARGET_ORDER)})
    if frame["_target_order"].isna().any():
        raise ValueError("unknown target")
    scenario_order = {
        name: index for index, name in enumerate([*SET_M, *SET_THETA, *SET_C, *SET_P, *SET_B])
    }
    frame["_scenario_order"] = frame["scenario"].map(scenario_order)
    if frame["_scenario_order"].isna().any():
        raise ValueError("unknown scenario")
    return frame.sort_values(
        ["_scenario_order", "_configuration", "_target_order", "replicate"], kind="stable"
    ).drop(columns=["_configuration", "_target_order", "_scenario_order"])


def _canonical_pairs(rows: pd.DataFrame) -> pd.DataFrame:
    """Sort pair rows independently of their input order."""
    frame = rows.copy()
    key = ["pair", "dataset", "replicate", "variant", "metric", "space", "target"]
    if frame.duplicated(key).any():
        raise ValueError("pair rows must have unique keys")
    frame["_configuration"] = frame.apply(_config_id, axis=1)
    frame["_target_order"] = frame["target"].map({name: i for i, name in enumerate(TARGET_ORDER)})
    if frame["_target_order"].isna().any():
        raise ValueError("unknown target")
    pair_order = {
        f"{platform}_d{round(100 * offset):d}": index
        for (platform, offset), index in PAIR_INDEX.items()
    }
    pair_order.update({f"{name}_twin": index for name, index in pair_order.items()})
    frame["_pair_order"] = frame["pair"].map(pair_order)
    if frame["_pair_order"].isna().any():
        raise ValueError("unknown pair")
    return frame.sort_values(
        ["_pair_order", "pair", "_configuration", "dataset", "_target_order", "replicate"],
        kind="stable",
    ).drop(columns=["_configuration", "_target_order", "_pair_order"])


def _group_single(
    rows: pd.DataFrame, scenario: str, config_id: int, target: str | None = None
) -> pd.DataFrame:
    """Select one single-run configuration and optionally one target."""
    variant, metric, space = simstudy.CONFIGS[config_id]
    mask = (
        (rows["scenario"] == scenario)
        & (rows["variant"] == variant)
        & (rows["metric"] == metric)
        & (rows["space"] == space)
    )
    if target is not None:
        mask &= rows["target"] == target
    return rows.loc[mask]


def _complete_rows(
    rows: pd.DataFrame, key_columns: Sequence[str], expected: Sequence[dict[str, object]]
) -> pd.DataFrame:
    """Complete an expected key grid with typed rows of missing values."""
    key_columns = tuple(key_columns)
    indexed = rows.set_index(list(key_columns), drop=False)
    output: list[dict[str, object]] = []
    for key_values in expected:
        key = tuple(key_values[column] for column in key_columns)
        if key in indexed.index:
            row = indexed.loc[key]
            if isinstance(row, pd.DataFrame):
                raise ValueError(f"duplicate key {key!r}")
            output.append(row.to_dict())
            continue
        row = {column: np.nan for column in rows.columns}
        for column in key_columns:
            row[column] = key_values[column]
        for column in rows.columns:
            if column in STRING_COLUMNS and column not in key_columns:
                row[column] = ""
        output.append(row)
    completed = pd.DataFrame(output, columns=rows.columns)
    for column in completed.columns:
        if column in STRING_COLUMNS:
            completed[column] = completed[column].astype(object)
        elif column == "replicate":
            completed[column] = completed[column].astype(np.int64)
        else:
            completed[column] = pd.to_numeric(completed[column]).astype(np.float64)
    return completed


def _complete_single_rows(rows: pd.DataFrame, n_rep: int) -> pd.DataFrame:
    """Complete all single-run keys used by the preregistered rules."""
    scenario_order = [*SET_M, *SET_THETA, *SET_C, *SET_P, *SET_B]
    expected = []
    for scenario in scenario_order:
        config_ids = SINGLE_CONFIGS_M if scenario in SET_M else SINGLE_CONFIGS
        for config_id in config_ids:
            variant, metric, space = simstudy.CONFIGS[config_id]
            for target in TARGET_ORDER:
                for replicate in range(n_rep):
                    expected.append(
                        {
                            "scenario": scenario,
                            "replicate": replicate,
                            "variant": variant,
                            "metric": metric,
                            "space": space,
                            "target": target,
                        }
                    )
    return _complete_rows(
        rows,
        ("scenario", "replicate", "variant", "metric", "space", "target"),
        expected,
    )


def _pair_names() -> list[str]:
    """Return all correct-prior and twin pair names in preregistration order."""
    names = []
    for platform in PLATFORMS:
        for offset in OFFSETS:
            pair_name = f"{platform}_d{round(100 * offset):d}"
            names.append(pair_name)
            if offset > 0:
                names.append(f"{pair_name}_twin")
    return names


def _complete_pair_rows(rows: pd.DataFrame, n_rep: int) -> pd.DataFrame:
    """Complete all pair keys used by the preregistered rules."""
    expected = []
    for pair in _pair_names():
        for config_id in PAIR_CONFIGS:
            variant, metric, space = simstudy.CONFIGS[config_id]
            for target in TARGET_ORDER:
                for dataset in ("A", "B"):
                    for replicate in range(n_rep):
                        expected.append(
                            {
                                "pair": pair,
                                "dataset": dataset,
                                "replicate": replicate,
                                "variant": variant,
                                "metric": metric,
                                "space": space,
                                "target": target,
                            }
                        )
    return _complete_rows(
        rows,
        ("pair", "dataset", "replicate", "variant", "metric", "space", "target"),
        expected,
    )


def _finite_info(group: pd.DataFrame) -> tuple[int, float, float]:
    """Return n, Spearman rho, and its Fisher lower bound for population truth."""
    if group.empty:
        return 0, np.nan, np.nan
    estimate = group["estimate"].to_numpy(dtype=np.float64)
    truth = group["truth_pop"].to_numpy(dtype=np.float64)
    valid = np.isfinite(estimate) & np.isfinite(truth)
    estimate = estimate[valid]
    truth = truth[valid]
    n = int(truth.size)
    if n < 3 or np.ptp(estimate) == 0 or np.ptp(truth) == 0:
        return n, np.nan, np.nan
    estimate_rank = pd.Series(estimate).rank(method="average").to_numpy(dtype=np.float64).copy()
    truth_rank = pd.Series(truth).rank(method="average").to_numpy(dtype=np.float64).copy()
    estimate_rank -= estimate_rank.mean()
    truth_rank -= truth_rank.mean()
    rho = float(
        (estimate_rank @ truth_rank)
        / np.sqrt((estimate_rank @ estimate_rank) * (truth_rank @ truth_rank))
    )
    lower = np.nan if abs(rho) == 1 or n <= 3 else vgates.fisher_lower(rho, n)
    return n, rho, lower


def _summary_value(
    summary: pd.DataFrame, group: pd.DataFrame, column: str, default: float = np.nan
) -> float:
    """Read one summary value, falling back to the replicate group when needed."""
    key = ["scenario", "variant", "metric", "space", "target"]
    if not group.empty and column in summary and all(name in summary for name in key):
        mask = np.ones(len(summary), dtype=bool)
        for name in key:
            mask &= summary[name].to_numpy() == group.iloc[0][name]
        match = summary.loc[mask]
        if len(match) == 1 and column in match:
            return float(match.iloc[0][column])
    return default


def _coverage(group: pd.DataFrame, kind: str, n_rep: int) -> tuple[int, float]:
    """Count interval coverage against truth_pop over all required rows."""
    if group.empty:
        return 0, 0.0
    lower = group[f"{kind}_lo"].to_numpy(dtype=np.float64)
    upper = group[f"{kind}_hi"].to_numpy(dtype=np.float64)
    truth = group["truth_pop"].to_numpy(dtype=np.float64)
    covered = np.isfinite(lower) & np.isfinite(upper) & np.isfinite(truth)
    covered &= lower <= truth
    covered &= truth <= upper
    count = int(np.count_nonzero(covered))
    return count, float(count / n_rep)


def _checked_coverage(
    summary: pd.DataFrame,
    group: pd.DataFrame,
    present: pd.DataFrame,
    kind: str,
    n_rep: int,
) -> tuple[int, float]:
    """Count row-level coverage and check the corresponding stored summary value."""
    count, coverage = _coverage(group, kind, n_rep)
    summary_value = _summary_value(summary, group, f"cover_{kind}_pop_all")
    if len(present) and np.isfinite(summary_value):
        denominator = len(present)
        row_coverage = count / denominator if denominator else np.nan
        if not np.isfinite(row_coverage) or abs(row_coverage - summary_value) > 1e-9:
            raise ValueError(f"summary coverage disagrees for {kind}")
    return count, coverage


def _state_coverage(covered: int, n_rep: int) -> str:
    """Apply the preregistered integer coverage comparison."""
    return "pass" if COVER_MIN[1] * covered >= COVER_MIN[0] * n_rep else "fail"


def _rule(
    gate: str,
    section: str,
    rule: str,
    variant: str,
    unit: str,
    target: str,
    metric: str,
    *,
    value: float = np.nan,
    ci_lo: float = np.nan,
    ci_hi: float = np.nan,
    comparator: float | str = np.nan,
    threshold: float = np.nan,
    n_required: int | float = np.nan,
    n_available: int | float = np.nan,
    state: str,
    descriptive: bool = False,
    detail: str = "",
) -> dict[str, object]:
    """Build one output rule row."""
    return {
        "gate": gate,
        "section": section,
        "rule": rule,
        "variant": variant,
        "unit": unit,
        "target": target,
        "metric": metric,
        "value": value,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "comparator": comparator,
        "threshold": threshold,
        "n_required": n_required,
        "n_available": n_available,
        "state": state,
        "descriptive": descriptive,
        "detail": detail,
    }


def _descriptive(state: str, value: float) -> bool:
    """Return whether an insufficient rule has a finite descriptive value."""
    return state == "insufficient" and bool(np.isfinite(value))


def _pair_group(pairs: pd.DataFrame, names: Sequence[str], variant: str) -> pd.DataFrame:
    """Select one variant of a set of pair names."""
    return pairs.loc[
        pairs["pair"].isin(names)
        & (pairs["variant"] == variant)
        & (pairs["metric"] == "noise_shrink")
        & (pairs["space"] == "fixed4")
    ]


def _pair_strata(
    pairs: pd.DataFrame, names: Sequence[str], variant: str
) -> tuple[list[np.ndarray], list[np.ndarray], int]:
    """Build sorted A/B error strata for the bias bootstrap."""
    errors_a: list[np.ndarray] = []
    errors_b: list[np.ndarray] = []
    n_available = 0
    for name in names:
        group = _pair_group(pairs, [name], variant)
        group = group.loc[group["target"] == "s"]
        a = group.loc[group["dataset"] == "A"].set_index("replicate")
        b = group.loc[group["dataset"] == "B"].set_index("replicate")
        common = sorted(set(a.index) & set(b.index))
        if common:
            av = a.loc[common]
            bv = b.loc[common]
            valid = (
                np.isfinite(av["estimate"].to_numpy(dtype=np.float64))
                & np.isfinite(bv["estimate"].to_numpy(dtype=np.float64))
                & np.isfinite(av["truth_pop"].to_numpy(dtype=np.float64))
                & np.isfinite(bv["truth_pop"].to_numpy(dtype=np.float64))
            )
            a_values = av.loc[valid, "estimate"].to_numpy() - av.loc[valid, "truth_pop"].to_numpy()
            b_values = bv.loc[valid, "estimate"].to_numpy() - bv.loc[valid, "truth_pop"].to_numpy()
        else:
            a_values = np.empty(0, dtype=np.float64)
            b_values = np.empty(0, dtype=np.float64)
        errors_a.append(a_values)
        errors_b.append(b_values)
        n_available += int(a_values.size)
    return errors_a, errors_b, n_available


def _bias_result(
    errors_a: Sequence[np.ndarray],
    errors_b: Sequence[np.ndarray],
    *,
    required: int,
    make_rng: Callable[[list[int]], Any],
    key: list[int],
) -> tuple[float, float, float, int, str, bool]:
    """Compute a bias result and its state without drawing empty strata."""
    available = sum(values.size for values in errors_a)
    if any(values.size == 0 for values in errors_a):
        return np.nan, np.nan, np.nan, available, "insufficient", False
    point, lo, hi = vgates.bias_difference_bootstrap(
        errors_a, errors_b, rng=make_rng(key), n_draws=N_DRAWS
    )
    state = (
        "pass"
        if available == required and lo > -BIAS_MARGIN and hi < BIAS_MARGIN
        else ("insufficient" if available != required else "fail")
    )
    return point, lo, hi, available, state, available != required


def _pairing_state(row: pd.Series, rule: str, n_required: int) -> str:
    """Apply the point-count pairing rules and row floors."""
    if rule == "near":
        if row["n_near"] < ROW_FLOOR:
            return "insufficient"
        return (
            "pass"
            if RATE_NEAR_MIN[1] * row["k_near"] >= RATE_NEAR_MIN[0] * row["n_near"]
            else "fail"
        )
    if row["n_far"] < ROW_FLOOR:
        return "insufficient"
    if rule == "far":
        return (
            "pass"
            if RATE_FAR_MAX[1] * row["k_far_post"] <= RATE_FAR_MAX[0] * row["n_far"]
            else "fail"
        )
    return "pass" if row["k_far_post"] < row["k_far_prior"] else "fail"


def _pairing_row(
    pooled: pd.Series | None,
    *,
    platform: str,
    variant: str,
    set_name: str,
    scope: str,
    state: str,
) -> dict[str, object]:
    """Add set and scope fields to one pooled pairing row."""
    if pooled is None:
        values = {column: np.nan for column in vgates.POOLED_PAIRING_COLUMNS}
        values.update(
            {"platform": platform, "variant": variant, "metric": "noise_shrink", "space": "fixed4"}
        )
    else:
        values = pooled.to_dict()
    values.update({"set": set_name, "scope": scope})
    values["state_near"] = state if scope == "pooled" else ""
    values["state_far"] = state if scope == "pooled" else ""
    values["state_baseline"] = state if scope == "pooled" else ""
    return values


def _bonett_lower(rho: float, n: int) -> float:
    """Return the descriptive Bonett–Wright lower bound."""
    if not np.isfinite(rho) or n <= 3 or abs(rho) == 1:
        return np.nan
    return float(np.tanh(np.arctanh(rho) - vgates.Z975 * np.sqrt((1 + rho * rho / 2) / (n - 3))))


def _failure_row(
    group: pd.DataFrame,
    *,
    pair: str = "",
    dataset: str = "",
    reason_levels: Sequence[str],
    post_reason_levels: Sequence[str],
) -> dict[str, object]:
    """Summarize failure reasons and causes for one canonical key group."""
    first = group.iloc[0]
    reason_values = group["reason"].astype(str)
    post_values = group["post_reason"].astype(str)
    row: dict[str, object] = {
        "pair": pair,
        "dataset": dataset,
        "scenario": first["scenario"],
        "configuration": simstudy.CONFIGS.index(
            (first["variant"], first["metric"], first["space"])
        ),
        "target": first["target"],
        "n_rows": len(group),
    }
    failure_columns = sorted(
        [f"reason={'none' if value == '' else value}" for value in reason_levels]
        + [f"post_reason={'none' if value == '' else value}" for value in post_reason_levels]
    )
    for column in failure_columns:
        prefix, name = column.split("=", 1)
        value = "" if name == "none" else name
        values = reason_values if prefix == "reason" else post_values
        row[column] = int(np.count_nonzero(values == value))
    row.update(
        {
            "boot_ok_min": float(group["boot_ok"].min()),
            "boot_ok_median": float(group["boot_ok"].median()),
            "n_geometry_min": float(group["n_geometry"].min()),
            "n_geometry_median": float(group["n_geometry"].median()),
            "cause_boot_ok": 0,
            "cause_n_geometry": 0,
            "cause_prior_only": 0,
            "cause_other": 0,
        }
    )
    selected = group.loc[(group["target"] == "s") & (post_values == "insufficient_boot")]
    for _, item in selected.iterrows():
        if item["boot_ok"] < MIN_BOOT_OK:
            row["cause_boot_ok"] += 1
        elif not np.isfinite(item["n_geometry"]):
            row["cause_other"] += 1
        elif item["n_geometry"] < MIN_BOOT_OK:
            row["cause_n_geometry"] += 1
        elif np.isfinite(item["post_lo"]) and np.isfinite(item["post_hi"]):
            row["cause_prior_only"] += 1
        else:
            row["cause_other"] += 1
    return row


def evaluate(
    replicates: pd.DataFrame,
    pairs: pd.DataFrame,
    summary: pd.DataFrame,
    *,
    n_rep: int,
    seed: int,
    make_rng: Callable[[list[int]], Any],
) -> dict[str, pd.DataFrame]:
    """Evaluate every rule and reported table of the approved preregistration."""
    if isinstance(n_rep, bool) or not isinstance(n_rep, (int, np.integer)) or n_rep < 1:
        raise ValueError("n_rep must be a positive integer")
    raw_reps = _canonical_replicates(replicates)
    raw_pair_rows = _canonical_pairs(pairs) if not pairs.empty else pairs.copy()
    reps = _complete_single_rows(raw_reps, n_rep)
    pair_rows = _complete_pair_rows(raw_pair_rows, n_rep)
    summary_rows = summary.copy()
    rules: list[dict[str, object]] = []
    bias_offsets: list[dict[str, object]] = []
    pairing_rows: list[dict[str, object]] = []
    g1g2_rows: list[dict[str, object]] = []

    bias_cache: dict[tuple[str, int, str], tuple[float, float, float, int, str, bool]] = {}
    for platform_index, platform in enumerate(PLATFORMS):
        names = [f"{platform}_d{round(100 * offset):d}" for offset in OFFSETS]
        for variant_index, variant in enumerate(("within", "next_generation")):
            errors_a, errors_b, _ = _pair_strata(pair_rows, names, variant)
            bias_cache[(platform, variant_index, "pooled")] = _bias_result(
                errors_a,
                errors_b,
                required=4 * n_rep,
                make_rng=make_rng,
                key=[9001, int(seed), platform_index, variant_index],
            )
    for platform_index, platform in enumerate(PLATFORMS):
        for variant_index, variant in enumerate(("within", "next_generation")):
            for offset_index, offset in enumerate(OFFSETS):
                name = f"{platform}_d{round(100 * offset):d}"
                errors_a, errors_b, _ = _pair_strata(pair_rows, [name], variant)
                bias_cache[(platform, variant_index, f"offset_{offset_index}")] = _bias_result(
                    errors_a,
                    errors_b,
                    required=n_rep,
                    make_rng=make_rng,
                    key=[9001, int(seed), platform_index, variant_index, offset_index + 1],
                )

    metric_frames: list[pd.DataFrame] = []
    scenario_order = [*SET_M, *SET_THETA, *SET_C, *SET_P, *SET_B]
    for scenario in scenario_order:
        for variant, main_config in VARIANT_CONFIG.items():
            for metric_name in ("euclid", "zscore"):
                arm_config = V5_CONFIGS[(variant, metric_name)]
                for target in TARGET_ORDER:
                    reference = _group_single(reps, scenario, main_config, target)
                    arm = _group_single(reps, scenario, arm_config, target)
                    metric_frames.append(
                        vgates.metric_differences(
                            pd.concat([reference, arm], ignore_index=True),
                            reference="noise_shrink",
                            space="fixed4",
                        )
                    )
    metric_frame = (
        pd.concat(metric_frames, ignore_index=True)
        if metric_frames
        else pd.DataFrame(columns=vgates.METRIC_DIFFERENCES_COLUMNS)
    )

    for variant_index, variant in enumerate(("within", "next_generation")):
        main_config = VARIANT_CONFIG[variant]
        for scenario in SET_M:
            group = _group_single(reps, scenario, main_config, "s")
            n_available, _, lower = _finite_info(group)
            lower = _summary_value(summary_rows, group, "info_lower_pop", lower)
            rules.append(
                _rule(
                    "V1",
                    "2.1",
                    "information",
                    variant,
                    scenario,
                    "s",
                    "noise_shrink",
                    value=lower,
                    threshold=INFO_MIN,
                    n_required=n_rep,
                    n_available=n_available,
                    state=(
                        "insufficient"
                        if n_available < n_rep
                        else "pass"
                        if lower > INFO_MIN
                        else "fail"
                    ),
                    descriptive=_descriptive(
                        "insufficient"
                        if n_available < n_rep
                        else "pass"
                        if lower > INFO_MIN
                        else "fail",
                        lower,
                    ),
                )
            )
        for scenario in (*SET_M, *SET_THETA):
            group = _group_single(reps, scenario, main_config, "s")
            present = _group_single(raw_reps, scenario, main_config, "s")
            covered, coverage = _checked_coverage(
                summary_rows, group, present, "boot", n_rep
            )
            rules.append(
                _rule(
                    "V1",
                    "2.2",
                    "boot_coverage",
                    variant,
                    scenario,
                    "s",
                    "noise_shrink",
                    value=coverage,
                    threshold=COVER_MIN[0] / COVER_MIN[1],
                    n_required=n_rep,
                    n_available=len(present),
                    state=_state_coverage(covered, n_rep),
                )
            )
        for platform in PLATFORMS:
            names = [f"{platform}_d{round(100 * offset):d}" for offset in OFFSETS]
            point, lo, hi, n_available, state, descriptive = bias_cache[
                (platform, variant_index, "pooled")
            ]
            rules.append(
                _rule(
                    "V1",
                    "2.3",
                    "bias_equivalence",
                    variant,
                    platform,
                    "s",
                    "noise_shrink",
                    value=point,
                    ci_lo=lo,
                    ci_hi=hi,
                    threshold=BIAS_MARGIN,
                    n_required=4 * n_rep,
                    n_available=n_available,
                    state=state,
                    descriptive=descriptive,
                )
            )
            for offset_index, offset in enumerate(OFFSETS):
                point_o, lo_o, hi_o, n_offset, state_o, descriptive_o = bias_cache[
                    (platform, variant_index, f"offset_{offset_index}")
                ]
                bias_offsets.append(
                    {
                        "platform": platform,
                        "variant": variant,
                        "offset": offset,
                        "n_available": n_offset,
                        "bias_diff": point_o,
                        "ci_lo": lo_o,
                        "ci_hi": hi_o,
                        "state": state_o,
                        "descriptive": descriptive_o,
                    }
                )
        for metric_name in ("euclid", "zscore"):
            for scenario in SET_M:
                metric = metric_frame.loc[
                    (metric_frame["scenario"] == scenario)
                    & (metric_frame["variant"] == variant)
                    & (metric_frame["metric"] == metric_name)
                    & (metric_frame["target"] == "s")
                ]
                if len(metric) == 1:
                    q90 = float(metric.iloc[0]["q90_abs_diff"])
                    reference = _group_single(
                        reps,
                        scenario,
                        VARIANT_CONFIG[variant],
                        "s",
                    ).loc[:, ["replicate", "estimate", "truth_pop"]]
                    arm = _group_single(
                        reps,
                        scenario,
                        V5_CONFIGS[(variant, metric_name)],
                        "s",
                    ).loc[:, ["replicate", "estimate", "truth_pop"]]
                    joined = reference.merge(arm, on="replicate", suffixes=("_reference", "_arm"))
                    valid = np.ones(len(joined), dtype=bool)
                    for column in (
                        "estimate_reference",
                        "truth_pop_reference",
                        "estimate_arm",
                        "truth_pop_arm",
                    ):
                        valid &= np.isfinite(joined[column].to_numpy(dtype=np.float64))
                    n_available = int(np.count_nonzero(valid))
                else:
                    n_available = 0
                    q90 = np.nan
                state = (
                    "insufficient" if n_available < n_rep else ("pass" if q90 <= V5_MAX else "fail")
                )
                rules.append(
                    _rule(
                        "V5",
                        "3",
                        "metric_q90",
                        variant,
                        scenario,
                        "s",
                        metric_name,
                        value=q90,
                        threshold=V5_MAX,
                        n_required=n_rep,
                        n_available=n_available,
                        state=state,
                        descriptive=_descriptive(state, q90),
                    )
                )
        for scenario in SET_C:
            group = _group_single(reps, scenario, main_config, "s")
            present = _group_single(raw_reps, scenario, main_config, "s")
            n_available, _, lower = _finite_info(group)
            lower = _summary_value(summary_rows, group, "info_lower_pop", lower)
            covered, coverage = _checked_coverage(
                summary_rows, group, present, "boot", n_rep
            )
            information_pass = n_available == n_rep and lower > INFO_MIN
            coverage_pass = COVER_MIN[1] * covered >= COVER_MIN[0] * n_rep
            information_passed = information_pass
            coverage_detected = not coverage_pass
            detail = (
                "both"
                if not information_passed and coverage_detected
                else "information"
                if not information_passed
                else "coverage"
                if coverage_detected
                else "neither"
            )
            rules.append(
                _rule(
                    "V7",
                    "4",
                    "negative_control",
                    variant,
                    scenario,
                    "s",
                    "noise_shrink",
                    value=lower,
                    comparator=coverage,
                    n_required=n_rep,
                    n_available=n_available,
                    state="fail" if information_pass and coverage_pass else "pass",
                    detail=detail,
                )
            )
        for scenario in (*SET_M, *SET_THETA):
            targets = TARGET_ORDER
            for target in targets:
                group = _group_single(reps, scenario, main_config, target)
                present = _group_single(raw_reps, scenario, main_config, target)
                covered, coverage = _checked_coverage(
                    summary_rows, group, present, "post", n_rep
                )
                rules.append(
                    _rule(
                        "V8",
                        "5.1",
                        "post_coverage",
                        variant,
                        scenario,
                        target,
                        "noise_shrink",
                        value=coverage,
                        threshold=COVER_MIN[0] / COVER_MIN[1],
                        n_required=n_rep,
                        n_available=len(present),
                        state=_state_coverage(covered, n_rep),
                    )
                )
        for scenario in SET_P:
            for target in ("tau_start", "tau_end"):
                group = _group_single(reps, scenario, main_config, target)
                present = _group_single(raw_reps, scenario, main_config, target)
                covered, coverage = _checked_coverage(
                    summary_rows, group, present, "post", n_rep
                )
                rules.append(
                    _rule(
                        "V8",
                        "5.1",
                        "post_coverage",
                        variant,
                        scenario,
                        target,
                        "noise_shrink",
                        value=coverage,
                        threshold=COVER_MIN[0] / COVER_MIN[1],
                        n_required=n_rep,
                        n_available=len(present),
                        state=_state_coverage(covered, n_rep),
                    )
                )
        for platform in PLATFORMS:
            correct_names = [f"{platform}_d{round(100 * offset):d}" for offset in OFFSETS]
            twin_names = [correct_names[0], *(f"{name}_twin" for name in correct_names[1:])]
            for set_name, names in (("correct", correct_names), ("twin", twin_names)):
                for scope, selected in (
                    ("pooled", names),
                    *[
                        (f"offset_{offset:.2f}", [name])
                        for offset, name in zip(OFFSETS, names, strict=True)
                    ],
                ):
                    selected_rows = _pair_group(pair_rows, selected, variant)
                    try:
                        outcomes = vgates.pair_outcomes(selected_rows, near=NEAR, far=FAR)
                    except ValueError:
                        pooled = None
                    else:
                        outcomes["platform"] = platform
                        pooled = (
                            vgates.pooled_pairing(
                                outcomes, by=("platform", "variant", "metric", "space")
                            ).iloc[0]
                            if not outcomes.empty
                            else None
                        )
                    if pooled is None:
                        pairing_rows.append(
                            _pairing_row(
                                None,
                                platform=platform,
                                variant=variant,
                                set_name=set_name,
                                scope=scope,
                                state="insufficient",
                            )
                        )
                    else:
                        states = {
                            name: _pairing_state(pooled, name, n_rep)
                            for name in ("near", "far", "clock_baseline")
                        }
                        if pooled["n_delta_nonfinite"] > 0:
                            states = dict.fromkeys(states, "insufficient")
                        pairing_value = pooled.to_dict()
                        pairing_value.update({"set": set_name, "scope": scope})
                        pairing_value["state_near"] = states["near"] if scope == "pooled" else ""
                        pairing_value["state_far"] = states["far"] if scope == "pooled" else ""
                        pairing_value["state_baseline"] = (
                            states["clock_baseline"] if scope == "pooled" else ""
                        )
                        pairing_rows.append(pairing_value)
                    if pooled is None:
                        if set_name != "correct" or scope != "pooled":
                            continue
                        for pairing_rule in ("near", "far", "clock_baseline"):
                            rules.append(
                                _rule(
                                    "V8",
                                    "5.2",
                                    pairing_rule,
                                    variant,
                                    platform,
                                    "s",
                                    "noise_shrink",
                                    threshold=(
                                        0.9
                                        if pairing_rule == "near"
                                        else 0.2
                                        if pairing_rule == "far"
                                        else np.nan
                                    ),
                                    n_required=ROW_FLOOR,
                                    n_available=0,
                                    state="insufficient",
                                )
                            )
                        continue
                    if set_name == "correct" and scope == "pooled":
                        rule_states = {
                            name: _pairing_state(pooled, name, n_rep)
                            for name in ("near", "far", "clock_baseline")
                        }
                        if pooled["n_delta_nonfinite"] > 0:
                            rule_states = dict.fromkeys(rule_states, "insufficient")
                        for pairing_rule in ("near", "far", "clock_baseline"):
                            value_column = "rate_near" if pairing_rule == "near" else "rate_far"
                            interval_prefix = "near_cp" if pairing_rule == "near" else "far_cp"
                            value = float(pooled[value_column])
                            ci_lo = (
                                float(pooled[f"{interval_prefix}_lo"])
                                if pairing_rule != "clock_baseline"
                                else np.nan
                            )
                            ci_hi = (
                                float(pooled[f"{interval_prefix}_hi"])
                                if pairing_rule != "clock_baseline"
                                else np.nan
                            )
                            rules.append(
                                _rule(
                                    "V8",
                                    "5.2",
                                    pairing_rule,
                                    variant,
                                    platform,
                                    "s",
                                    "noise_shrink",
                                    value=value,
                                    ci_lo=ci_lo,
                                    ci_hi=ci_hi,
                                    comparator=(
                                        pooled["rate_far_prior"]
                                        if pairing_rule == "clock_baseline"
                                        else np.nan
                                    ),
                                    threshold=(
                                        0.9
                                        if pairing_rule == "near"
                                        else 0.2
                                        if pairing_rule == "far"
                                        else np.nan
                                    ),
                                    n_required=ROW_FLOOR,
                                    n_available=int(
                                        pooled["n_near" if pairing_rule == "near" else "n_far"]
                                    ),
                                    state=rule_states[pairing_rule],
                                    descriptive=_descriptive(rule_states[pairing_rule], value),
                                )
                            )
        for scenario in SET_P:
            for target in TARGET_ORDER:
                scenario_group = _group_single(reps, scenario, main_config, target)
                nominal_group = _group_single(reps, "nominal", main_config, target)
                scenario_present = _group_single(raw_reps, scenario, main_config, target)
                nominal_present = _group_single(raw_reps, "nominal", main_config, target)
                scenario_covered, _ = _checked_coverage(
                    summary_rows, scenario_group, scenario_present, "post", n_rep
                )
                nominal_covered, _ = _checked_coverage(
                    summary_rows, nominal_group, nominal_present, "post", n_rep
                )
                scenario_pass = COVER_MIN[1] * scenario_covered >= COVER_MIN[0] * n_rep
                nominal_pass = COVER_MIN[1] * nominal_covered >= COVER_MIN[0] * n_rep
                detail = (
                    f"{'pass' if nominal_pass else 'fail'}→{'pass' if scenario_pass else 'fail'}"
                )
                rules.append(
                    _rule(
                        "V8",
                        "5.3",
                        "no_flip",
                        variant,
                        scenario,
                        target,
                        "noise_shrink",
                        value=scenario_covered / n_rep,
                        comparator=nominal_covered / n_rep,
                        threshold=COVER_MIN[0] / COVER_MIN[1],
                        n_required=n_rep,
                        n_available=len(scenario_present),
                        state="pass" if scenario_pass == nominal_pass else "fail",
                        detail=detail,
                    )
                )
        for scenario, index in SET_M.items() if variant == "within" else ():
            for target_index, target in enumerate(("s", "tau_start", "tau_end")):
                g1 = _group_single(reps, scenario, VARIANT_CONFIG["within"], target)
                g2 = _group_single(reps, scenario, VARIANT_CONFIG["next_generation"], target)
                joined = g1.merge(
                    g2,
                    on="replicate",
                    suffixes=("_g1", "_g2"),
                    how="inner",
                )
                valid = (
                    np.isfinite(joined["estimate_g1"].to_numpy(dtype=np.float64))
                    & np.isfinite(joined["truth_pop_g1"].to_numpy(dtype=np.float64))
                    & np.isfinite(joined["estimate_g2"].to_numpy(dtype=np.float64))
                    & np.isfinite(joined["truth_pop_g2"].to_numpy(dtype=np.float64))
                )
                differences = (
                    np.abs(
                        joined.loc[valid, "estimate_g2"] - joined.loc[valid, "truth_pop_g2"]
                    ).to_numpy()
                    - np.abs(
                        joined.loc[valid, "estimate_g1"] - joined.loc[valid, "truth_pop_g1"]
                    ).to_numpy()
                )
                if differences.size:
                    _, lo, hi = vgates.median_bootstrap(
                        differences,
                        rng=make_rng([9002, int(seed), index, target_index]),
                        n_draws=N_DRAWS,
                    )
                    median = float(np.median(differences))
                    state = "computed" if differences.size == n_rep else "insufficient"
                else:
                    median = lo = hi = np.nan
                    state = "insufficient"
                g1g2_rows.append(
                    {
                        "scenario": scenario,
                        "variant_a": "within",
                        "variant_b": "next_generation",
                        "target": target,
                        "n_available": int(differences.size),
                        "median_diff": median,
                        "ci_lo": lo,
                        "ci_hi": hi,
                        "state": state,
                    }
                )

    section_order = {
        "2.1": 0,
        "2.2": 1,
        "2.3": 2,
        "3": 3,
        "4": 4,
        "5.1": 5,
        "5.2": 6,
        "5.3": 7,
    }
    unit_order = {
        name: index
        for index, name in enumerate([*SET_M, *SET_THETA, *SET_C, *SET_P, *SET_B, *PLATFORMS])
    }
    target_order = {name: index for index, name in enumerate(TARGET_ORDER)}
    metric_order = {"": 0, "euclid": 1, "zscore": 2, "noise_shrink": 0}
    rule_order = {"near": 0, "far": 1, "clock_baseline": 2}
    rules.sort(
        key=lambda row: (
            section_order[row["section"]],
            0 if row["variant"] == "within" else 1,
            unit_order[row["unit"]],
            metric_order.get(row["metric"], 0),
            target_order.get(row["target"], 0),
            rule_order.get(row["rule"], 0),
        )
    )
    rules_frame = pd.DataFrame(rules)
    verdict_rows = []
    for gate in GATE_ORDER:
        for variant in ("within", "next_generation"):
            selected = rules_frame.loc[
                (rules_frame["gate"] == gate) & (rules_frame["variant"] == variant)
            ]
            states = selected["state"].tolist()
            verdict_rows.append(
                {
                    "gate": gate,
                    "variant": variant,
                    "state": gate_state(states),
                    "n_rules": len(selected),
                    "n_pass": int(np.count_nonzero(selected["state"] == "pass")),
                    "n_fail": int(np.count_nonzero(selected["state"] == "fail")),
                    "n_insufficient": int(np.count_nonzero(selected["state"] == "insufficient")),
                }
            )

    labels: list[dict[str, object]] = []
    for variant in ("within", "next_generation"):
        for scenario in (*SET_M, *SET_THETA):
            for target in TARGET_ORDER:
                group = _group_single(reps, scenario, VARIANT_CONFIG[variant], target)
                n_available, rho, lower = _finite_info(group)
                lower = _summary_value(summary_rows, group, "info_lower_pop", lower)
                rho = _summary_value(summary_rows, group, "info_spearman_pop", rho)
                labels.append(
                    {
                        "scenario": scenario,
                        "variant": variant,
                        "target": target,
                        "info_lower_pop": lower,
                        "info_lower_bw": _bonett_lower(rho, n_available),
                        "n_available": n_available,
                        "label": scenario in SET_THETA
                        or (target != "s" and (not np.isfinite(lower) or lower <= INFO_MIN)),
                    }
                )

    tolerance_rows = []
    for platform in PLATFORMS:
        for variant in ("within", "next_generation"):
            offset_states = [
                row["state"]
                for row in bias_offsets
                if row["platform"] == platform and row["variant"] == variant
            ]
            tolerance = "none"
            for offset, state in zip(OFFSETS, offset_states, strict=True):
                if state == "pass" and all(
                    value == "pass" for value in offset_states[: OFFSETS.index(offset) + 1]
                ):
                    tolerance = offset
                else:
                    break
            tolerance_rows.append(
                {"platform": platform, "variant": variant, "tolerance": tolerance}
            )

    single_rows: list[dict[str, object]] = []
    scenario_order = list(SET_M) + list(SET_THETA) + list(SET_C) + list(SET_P) + list(SET_B)
    for scenario in scenario_order:
        for config_id, (variant, metric, space) in enumerate(simstudy.CONFIGS):
            if not _group_single(raw_reps, scenario, config_id).empty:
                for target in TARGET_ORDER:
                    group = _group_single(raw_reps, scenario, config_id, target)
                    if group.empty:
                        continue
                    role = "reference_arm" if config_id in FULL_CONFIGS else "reported"
                    if config_id in VARIANT_CONFIG.values() and (
                        scenario in (*SET_M, *SET_THETA, *SET_P)
                        or (scenario in SET_C and target == "s")
                    ):
                        role = "rule"
                    if config_id in V5_CONFIGS.values() and scenario in SET_M and target == "s":
                        role = "rule"
                    median_width = {
                        kind: float(np.nanmedian(group[f"{kind}_hi"] - group[f"{kind}_lo"]))
                        if np.isfinite(
                            group[f"{kind}_hi"].to_numpy(dtype=np.float64)
                            - group[f"{kind}_lo"].to_numpy(dtype=np.float64)
                        ).any()
                        else np.nan
                        for kind in ("boot", "post", "prior")
                    }
                    info = _summary_value(
                        summary_rows, group, "info_lower_pop", _finite_info(group)[2]
                    )
                    scale = _summary_value(summary_rows, group, "scale_ratio")
                    single_rows.append(
                        {
                            "scenario": scenario,
                            "variant": variant,
                            "metric": metric,
                            "space": space,
                            "target": target,
                            "role": role,
                            "cover_boot_pop_all": _checked_coverage(
                                summary_rows, group, group, "boot", n_rep
                            )[1],
                            "cover_post_pop_all": _checked_coverage(
                                summary_rows, group, group, "post", n_rep
                            )[1],
                            "cover_prior_pop_all": _checked_coverage(
                                summary_rows, group, group, "prior", n_rep
                            )[1],
                            "info_lower_pop": info,
                            "scale_ratio": scale,
                            "scale_ratio_flag": bool(
                                np.isfinite(scale) and scale > SCALE_RATIO_FLAG
                            ),
                            "median_width_boot": median_width["boot"],
                            "median_width_post": median_width["post"],
                            "median_width_prior": median_width["prior"],
                        }
                    )

    reason_levels = sorted(
        set(raw_reps["reason"].astype(str)) | set(raw_pair_rows["reason"].astype(str))
    )
    post_reason_levels = sorted(
        set(raw_reps["post_reason"].astype(str)) | set(raw_pair_rows["post_reason"].astype(str))
    )
    failures: list[dict[str, object]] = []
    for (_scenario, _variant, _metric, _space, _target), group in raw_reps.groupby(
        ["scenario", "variant", "metric", "space", "target"], sort=False
    ):
        failures.append(
            _failure_row(
                group,
                reason_levels=reason_levels,
                post_reason_levels=post_reason_levels,
            )
        )
    if not raw_pair_rows.empty:
        for (
            pair,
            dataset,
            _scenario,
            _variant,
            _metric,
            _space,
            _target,
        ), group in raw_pair_rows.groupby(
            ["pair", "dataset", "scenario", "variant", "metric", "space", "target"],
            sort=False,
        ):
            failures.append(
                _failure_row(
                    group,
                    pair=pair,
                    dataset=dataset,
                    reason_levels=reason_levels,
                    post_reason_levels=post_reason_levels,
                )
            )

    def compare_streams(
        left: pd.DataFrame,
        right: pd.DataFrame,
        comparison: str,
        dataset: str,
        keys: Sequence[str],
        columns: Sequence[str],
        expected_config_ids: Sequence[int],
    ) -> list[dict[str, object]]:
        """Compare expected keys and requested columns, treating missing keys as mismatches."""
        left_indexed = left.set_index(list(keys))
        right_indexed = right.set_index(list(keys))
        expected = []
        for config_id in expected_config_ids:
            variant, metric, space = simstudy.CONFIGS[config_id]
            expected.extend(
                (replicate, variant, metric, space, target)
                for target in TARGET_ORDER
                for replicate in range(n_rep)
            )
        output = []
        for column in columns:
            mismatches = 0
            for key in expected:
                if key not in left_indexed.index or key not in right_indexed.index:
                    mismatches += 1
                    continue
                value_left = left_indexed.loc[key, column]
                value_right = right_indexed.loc[key, column]
                if isinstance(value_left, str) or isinstance(value_right, str):
                    equal = value_left == value_right
                else:
                    equal = bool(
                        np.isclose(value_left, value_right, rtol=0, atol=0, equal_nan=True)
                    )
                mismatches += not equal
            output.append(
                {
                    "comparison": comparison,
                    "dataset": dataset,
                    "column": column,
                    "n_rows": len(expected),
                    "n_mismatch": mismatches,
                }
            )
        return output

    paired_streams: list[dict[str, object]] = []
    compare_columns = ["replicate", "variant", "metric", "space", "target"]
    prior_free_columns = (
        "truth",
        "truth_pop",
        "oracle",
        "estimate",
        "reason",
        "k",
        "boot_ok",
        "boot_failures",
        "boot_sd",
        "boot_scale",
        "boot_lo",
        "boot_hi",
    )
    for scenario in SET_P:
        left = raw_reps.loc[raw_reps["scenario"] == scenario]
        right = raw_reps.loc[raw_reps["scenario"] == "nominal"]
        paired_streams.extend(
            compare_streams(
                left,
                right,
                f"{scenario}_vs_nominal",
                "",
                compare_columns,
                prior_free_columns,
                SINGLE_CONFIGS,
            )
        )
    for platform in PLATFORMS:
        for offset in OFFSETS[1:]:
            pair_name = f"{platform}_d{round(100 * offset):d}"
            twin_name = f"{pair_name}_twin"
            for dataset in ("A", "B"):
                left = raw_pair_rows.loc[
                    (raw_pair_rows["pair"] == twin_name) & (raw_pair_rows["dataset"] == dataset)
                ]
                right = raw_pair_rows.loc[
                    (raw_pair_rows["pair"] == pair_name) & (raw_pair_rows["dataset"] == dataset)
                ]
                paired_streams.extend(
                    compare_streams(
                        left,
                        right,
                        f"{twin_name}_vs_{pair_name}",
                        dataset,
                        compare_columns,
                        (
                            [
                                column
                                for column in left.columns
                                if column not in {"pair", "scenario", *compare_columns}
                            ]
                            if dataset == "A"
                            else prior_free_columns
                        ),
                        PAIR_CONFIGS,
                    )
                )

    outcomes_by_set: list[dict[str, object]] = []
    for set_name in ("correct", "twin"):
        for platform in PLATFORMS:
            correct_names = [f"{platform}_d{round(100 * offset):d}" for offset in OFFSETS]
            twin_names = [correct_names[0], *(f"{name}_twin" for name in correct_names[1:])]
            names = correct_names if set_name == "correct" else twin_names
            for variant in ("within", "next_generation"):
                selected = _pair_group(pair_rows, names, variant)
                try:
                    outcomes = vgates.pair_outcomes(selected, near=NEAR, far=FAR)
                except ValueError:
                    continue
                outcomes["platform"] = platform
                outcomes["set"] = set_name
                outcomes_by_set.extend(outcomes.to_dict("records"))
    outcome_frame = pd.DataFrame(outcomes_by_set)
    if not outcome_frame.empty:
        for (set_name, platform, variant), group in outcome_frame.groupby(
            ["set", "platform", "variant"], sort=False
        ):
            bins = pd.cut(group["delta_truth"], DELTA_BINS, right=True, include_lowest=True)
            for interval in bins.cat.categories:
                selected = group.loc[bins == interval]
                outcomes_by_set.append(
                    {
                        "set": set_name,
                        "platform": platform,
                        "variant": variant,
                        "bin": str(interval),
                        "n": len(selected),
                        "n_post_nonfinite": int(np.count_nonzero(~selected["post_finite"])),
                        "rate_post_raw": float(selected["post_raw"].mean())
                        if len(selected)
                        else np.nan,
                    }
                )
    pairing_bins = pd.DataFrame(
        [row for row in outcomes_by_set if "bin" in row],
        columns=["set", "platform", "variant", "bin", "n", "n_post_nonfinite", "rate_post_raw"],
    )

    twin_compare_rows = []
    for platform in PLATFORMS:
        for variant in ("within", "next_generation"):
            correct = next(
                (
                    row
                    for row in pairing_rows
                    if row.get("set") == "correct"
                    and row.get("platform") == platform
                    and row.get("variant") == variant
                    and row.get("scope") == "pooled"
                ),
                None,
            )
            twin = next(
                (
                    row
                    for row in pairing_rows
                    if row.get("set") == "twin"
                    and row.get("platform") == platform
                    and row.get("variant") == variant
                    and row.get("scope") == "pooled"
                ),
                None,
            )
            for pairing_rule in ("near", "far", "clock_baseline"):
                state_column = f"state_{pairing_rule.replace('clock_baseline', 'baseline')}"
                twin_compare_rows.append(
                    {
                        "platform": platform,
                        "variant": variant,
                        "rule": pairing_rule,
                        "state_correct": correct.get(state_column, "insufficient")
                        if correct
                        else "insufficient",
                        "state_twin": twin.get(state_column, "insufficient")
                        if twin
                        else "insufficient",
                        "differs": (correct.get(state_column) if correct else None)
                        != (twin.get(state_column) if twin else None),
                    }
                )

    for frame in (reps, pair_rows):
        if "_configuration" in frame:
            frame.drop(columns=["_configuration"], inplace=True)
    rules_frame = rules_frame[
        [
            "gate",
            "section",
            "rule",
            "variant",
            "unit",
            "target",
            "metric",
            "value",
            "ci_lo",
            "ci_hi",
            "comparator",
            "threshold",
            "n_required",
            "n_available",
            "state",
            "descriptive",
            "detail",
        ]
    ]
    pairing_columns = [
        *vgates.POOLED_PAIRING_COLUMNS,
        "set",
        "scope",
        "state_near",
        "state_far",
        "state_baseline",
    ]
    return {
        "rules": rules_frame,
        "verdicts": pd.DataFrame(verdict_rows),
        "labels": pd.DataFrame(labels),
        "bias_offsets": pd.DataFrame(bias_offsets),
        "tolerance": pd.DataFrame(tolerance_rows),
        "pairing": pd.DataFrame(pairing_rows, columns=pairing_columns),
        "pairing_bins": pairing_bins,
        "twin_compare": pd.DataFrame(twin_compare_rows),
        "g1g2": pd.DataFrame(g1g2_rows),
        "single": pd.DataFrame(single_rows),
        "metric": metric_frame,
        "failures": pd.DataFrame(failures),
        "paired_streams": pd.DataFrame(paired_streams),
    }
