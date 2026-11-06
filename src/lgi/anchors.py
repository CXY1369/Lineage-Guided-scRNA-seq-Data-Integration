"""Build metadata-only cross-dataset anchor units and preliminary censuses.

Inputs
------
Only phase 0a AnnData ``obs`` frames; expression matrices are intentionally not accepted.

Outputs
-------
Observation tables, overlap-connected ``Unit`` objects, premise checks, and census rows.

Design references
-----------------
v0.5 §3.1–§3.4 and task spec 0a T7.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from lgi.errors import DataContractError
from lgi.labels import parse_label_set, serialize_label_set

OBS_COLUMNS_READ: tuple[str, ...] = (
    "dataset",
    "embryo_id",
    "batch",
    "stage_nominal",
    "label_raw",
    "label_set",
    "label_kind",
    "cells_per_library",
    "qc_pass",
)


def observations(obs: pd.DataFrame) -> pd.DataFrame:
    """Build the metadata-only observation table.

    Parameters
    ----------
    obs : pandas.DataFrame
        AnnData ``obs`` frame; expression matrices are not accepted by this interface.

    Returns
    -------
    pandas.DataFrame
        QC-passing lineage/cross-lineage observations sorted by ``obs_id``.

    Raises
    ------
    DataContractError
        If required columns are missing or multiple datasets are present.

    Notes
    -----
    Design ref: v0.5 §3.1–§3.2 and task spec 0a T7.1. Only the listed metadata columns
    are copied before any work occurs.
    """
    required = list(OBS_COLUMNS_READ)
    datasets = set(obs["dataset"].astype(str)) if "dataset" in obs else set()
    if missing := [column for column in required if column not in obs.columns]:
        raise DataContractError(f"Observation frame is missing columns {missing}")
    if len(datasets) > 1:
        raise DataContractError(f"Observation frame contains multiple datasets: {sorted(datasets)}")
    dataset = next(iter(datasets), "")
    columns = required.copy()
    if dataset == "large":
        columns.extend(["large_time_valid", "large_smoothed_embryo_time"])
        if missing := [column for column in columns if column not in obs.columns]:
            raise DataContractError(f"Large observation frame is missing columns {missing}")
    frame = obs[columns].copy()
    selected = frame.loc[
        frame["qc_pass"].astype(bool)
        & frame["label_kind"].astype(str).isin({"lineage", "cross_lineage"})
    ].copy()
    selected.index.name = None
    selected.insert(0, "obs_id", selected.index.astype(str))
    text_columns = [
        "obs_id",
        "dataset",
        "embryo_id",
        "batch",
        "stage_nominal",
        "label_raw",
        "label_set",
        "label_kind",
    ]
    for column in text_columns:
        selected[column] = selected[column].astype(str)
    selected["cells_per_library"] = selected["cells_per_library"].astype("int64")
    if dataset == "large":
        selected["large_time"] = np.where(
            selected["large_time_valid"].astype(bool),
            selected["large_smoothed_embryo_time"].astype(float),
            np.nan,
        )
    else:
        selected["large_time"] = np.nan
    selected = selected[
        [
            "obs_id",
            "dataset",
            "embryo_id",
            "batch",
            "stage_nominal",
            "label_raw",
            "label_set",
            "label_kind",
            "cells_per_library",
            "large_time",
        ]
    ]
    return selected.sort_values("obs_id", ignore_index=True)


@dataclass(frozen=True)
class Unit:
    """Represent one connected component of overlapping label sets."""

    unit_id: str
    cells: frozenset[str]
    label_sets_a: frozenset[frozenset[str]]
    label_sets_b: frozenset[frozenset[str]]


class _UnionFind:
    def __init__(self, items: list[frozenset[str]]) -> None:
        self.parent = {item: item for item in items}

    def find(self, item: frozenset[str]) -> frozenset[str]:
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, first: frozenset[str], second: frozenset[str]) -> None:
        root_first = self.find(first)
        root_second = self.find(second)
        if root_first != root_second:
            self.parent[root_second] = root_first


def build_units(obs_a: pd.DataFrame, obs_b: pd.DataFrame) -> list[Unit]:
    """Build overlap-connected components of label sets from two sides.

    Parameters
    ----------
    obs_a : pandas.DataFrame
        Observation table for side A.
    obs_b : pandas.DataFrame
        Observation table for side B.

    Returns
    -------
    list[Unit]
        Components ordered by serialized cell union and numbered ``U0001`` onward.

    Raises
    ------
    DataContractError
        If required ``label_set`` columns are absent.

    Notes
    -----
    Design ref: task spec 0a T7.2. Union-find makes overlap transitivity explicit.
    """
    if "label_set" not in obs_a or "label_set" not in obs_b:
        raise DataContractError("Both observation tables need a label_set column")
    sets_a = {parse_label_set(str(value)) for value in obs_a["label_set"]}
    sets_b = {parse_label_set(str(value)) for value in obs_b["label_set"]}
    nodes = sorted(sets_a | sets_b, key=serialize_label_set)
    union_find = _UnionFind(nodes)
    for index, first in enumerate(nodes):
        for second in nodes[index + 1 :]:
            if first & second:
                union_find.union(first, second)
    components: dict[frozenset[str], list[frozenset[str]]] = defaultdict(list)
    for node in nodes:
        components[union_find.find(node)].append(node)
    ordered = []
    for component in components.values():
        cells = frozenset().union(*component)
        component_set = set(component)
        ordered.append(
            (
                serialize_label_set(cells),
                cells,
                frozenset(component_set & sets_a),
                frozenset(component_set & sets_b),
            )
        )
    ordered.sort(key=lambda row: row[0])
    return [
        Unit(f"U{index:04d}", cells, label_sets_a, label_sets_b)
        for index, (_, cells, label_sets_a, label_sets_b) in enumerate(ordered, start=1)
    ]


def stage_sort_key(stage: str) -> tuple[int, str]:
    """Return the numeric-leading stage sort key.

    Parameters
    ----------
    stage : str
        Stage value such as ``16-cell`` or ``28``.

    Returns
    -------
    tuple[int, str]
        Leading integer and original stage string.

    Raises
    ------
    DataContractError
        If no leading digits are present.

    Notes
    -----
    Design ref: task spec 0a T7.3.
    """
    match = re.match(r"^(\d+)", str(stage))
    if match is None:
        raise DataContractError(f"Stage has no leading digits: {stage!r}")
    return int(match.group(1)), str(stage)


def _side_observations(frame: pd.DataFrame, label_sets: frozenset[frozenset[str]]) -> pd.DataFrame:
    parsed = frame["label_set"].map(parse_label_set)
    return frame.loc[parsed.isin(label_sets)].copy()


def _label_union(frame: pd.DataFrame) -> frozenset[str]:
    if frame.empty:
        return frozenset()
    return frozenset().union(*(parse_label_set(value) for value in frame["label_set"]))


def _pairwise_disjoint(frame: pd.DataFrame) -> bool:
    sets = [parse_label_set(value) for value in frame["label_set"].drop_duplicates()]
    return all(
        not (first & second) for index, first in enumerate(sets) for second in sets[index + 1 :]
    )


def _complete_embryos(frame: pd.DataFrame, unit: Unit) -> list[str]:
    complete = []
    for embryo_id, embryo in frame.groupby("embryo_id", sort=True, dropna=False):
        if _label_union(embryo) == unit.cells and int(embryo["cells_per_library"].sum()) == len(
            unit.cells
        ):
            complete.append(str(embryo_id))
    return complete


def check_unit(
    unit: Unit,
    obs_a: pd.DataFrame,
    obs_b: pd.DataFrame,
    side_a: str,
    side_b: str,
) -> dict[str, Any]:
    """Check premises 1–3 and summarize one overlap-connected unit.

    Parameters
    ----------
    unit : Unit
        Unit to inspect.
    obs_a : pandas.DataFrame
        Observation table for side A.
    obs_b : pandas.DataFrame
        Observation table for side B.
    side_a, side_b : str
        Dataset names; each must be ``tintori``, ``cole``, or ``large``.

    Returns
    -------
    dict[str, Any]
        The complete T7.3 unit summary row.

    Raises
    ------
    DataContractError
        If side names or dataset values are invalid.

    Notes
    -----
    Design ref: v0.5 §3.3–§3.4 and task spec 0a T7.3. No expression values are read.
    """
    if (
        side_a == side_b
        or side_a not in {"tintori", "cole", "large"}
        or side_b not in {"tintori", "cole", "large"}
    ):
        raise DataContractError(f"Invalid dataset pair: {side_a!r}, {side_b!r}")
    if set(obs_a["dataset"].astype(str)) - {side_a}:
        raise DataContractError(f"Side A contains a dataset other than {side_a!r}")
    if set(obs_b["dataset"].astype(str)) - {side_b}:
        raise DataContractError(f"Side B contains a dataset other than {side_b!r}")
    side_frame_a = _side_observations(obs_a, unit.label_sets_a)
    side_frame_b = _side_observations(obs_b, unit.label_sets_b)
    union_a = _label_union(side_frame_a)
    union_b = _label_union(side_frame_b)
    if not union_a:
        p1_reason = "one_sided_b" if union_b else "union_mismatch"
    elif not union_b:
        p1_reason = "one_sided_a"
    elif union_a != union_b:
        p1_reason = "union_mismatch"
    else:
        p1_reason = ""
    p1_pass = bool(union_a and union_b and union_a == union_b)
    complete_a = [] if side_a == "large" else _complete_embryos(side_frame_a, unit)
    complete_b = [] if side_b == "large" else _complete_embryos(side_frame_b, unit)
    large_frame = side_frame_a if side_a == "large" else side_frame_b if side_b == "large" else None
    if large_frame is None:
        n_batches_large = -1
        large_min = np.nan
        large_max = np.nan
    else:
        n_batches_large = int(large_frame["batch"].nunique())
        times = large_frame["large_time"].dropna()
        large_min = float(times.min()) if not times.empty else np.nan
        large_max = float(times.max()) if not times.empty else np.nan

    def stages(frame: pd.DataFrame) -> str:
        values = sorted(
            {str(value) for value in frame["stage_nominal"] if str(value)},
            key=stage_sort_key,
        )
        return ";".join(values)

    return {
        "unit_id": unit.unit_id,
        "cells": serialize_label_set(unit.cells),
        "n_cells": len(unit.cells),
        "labels_a": ";".join(sorted(set(side_frame_a["label_raw"].astype(str)))),
        "labels_b": ";".join(sorted(set(side_frame_b["label_raw"].astype(str)))),
        "n_obs_a": len(side_frame_a),
        "n_obs_b": len(side_frame_b),
        "p1_union_equal": p1_pass,
        "p1_reason": p1_reason,
        "p2_disjoint_a": _pairwise_disjoint(side_frame_a),
        "p2_disjoint_b": _pairwise_disjoint(side_frame_b),
        "p3_complete_embryos_a": "not_applicable" if side_a == "large" else ";".join(complete_a),
        "p3_complete_embryos_b": "not_applicable" if side_b == "large" else ";".join(complete_b),
        "p3_n_complete_a": -1 if side_a == "large" else len(complete_a),
        "p3_n_complete_b": -1 if side_b == "large" else len(complete_b),
        "has_cross_lineage": bool(
            (side_frame_a["label_kind"].astype(str) == "cross_lineage").any()
            or (side_frame_b["label_kind"].astype(str) == "cross_lineage").any()
        ),
        "n_batches_large": n_batches_large,
        "large_time_min": large_min,
        "large_time_max": large_max,
        "stages_a": stages(side_frame_a),
        "stages_b": stages(side_frame_b),
    }
