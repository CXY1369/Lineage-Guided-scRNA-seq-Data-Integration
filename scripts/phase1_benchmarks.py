"""Score the 0d2 benchmark methods beside B1 and B1g on the Phase 1 data (reported only).

Inputs
------
A data root laid out like ``data/derived`` (the Phase 1 driver's inputs, the ``.h5ad``
files and the 0c1 Large eligibility table). The root is required; there is no default.

Outputs
-------
``phase1_benchmarks/benchmarks.tsv``, ``benchmark_rows.tsv`` and ``benchmark_v6.tsv``
under the root, and a run record under ``runs/`` that names the Phase 1 driver's sha256.

Design references
-----------------
Phase 0d2a.2 design note r2 §3 and r2.1 (D60, D61); spec r5.22 §11–§12 (R5.22-1).
Benchmarks choose nothing (R5.20-1). This script imports the driver's loaders and never
changes the driver.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import anndata
import numpy as np
import pandas as pd

from lgi import anchors as anchor_module
from lgi.benchmark import (
    K_FLOOR,
    K_MAX,
    Cells,
    StateScore,
    drop_replicate,
    eligible_rows,
    parametric_score,
    score_state,
    window_predictions,
)
from lgi.benchmark_inputs import side_cells
from lgi.errors import DataContractError
from lgi.labels import parse_label_set
from lgi.provenance import sha256_file, start_run
from lgi.tables import write_tsv
from scripts import phase1_d7 as driver

DRIVER_PATH = Path(driver.__file__).resolve()
OUTPUT = "phase1_benchmarks"
BENCHMARK_COLUMNS = [
    "segment",
    "method",
    "kind",
    "status",
    "reason",
    "seed",
    "rows",
    "windows",
    "k_max",
    "floor",
    "r_m",
    "r_b1",
    "r_b1g",
    "contrast_b1",
    "contrast_b1g",
    "r_descriptive",
    "survival",
]  # survival: "state:windows:rows" from eligibility counts only, not scored states
ROW_COLUMNS = [
    "segment",
    "method",
    "window",
    "replicate",
    "k",
    "m_eff",
    "d2_m",
    "d2_b1",
    "d2_b1g",
]
V6_BENCHMARK_COLUMNS = [*driver.V6_COLUMNS, "reason"]
SEGMENTS = {
    "cl": ("unitwin_cole_large.tsv", ("cole", "a"), ("large", "b")),
    "tc": ("unitwin_tintori_cole.tsv", ("tintori", "a"), ("cole", "b")),
}


@dataclass(frozen=True)
class Benchmark:
    """One listed method: its name, its callable and the seed handed to it."""

    name: str
    method: Callable[..., object]
    seed: int


BENCHMARKS: tuple[Benchmark, ...] = ()  # the frozen list; 0d2b adds methods


def _parametric_predictions(
    config: dict[str, object], segment: str
) -> dict[str, dict[str, np.ndarray]]:
    """Return B1's and B1g's LOAO window predictions on the evaluation genes (full data)."""
    result: dict[str, dict[str, np.ndarray]] = {}
    for method in ("B1", "B1g"):
        terms = driver._fold_terms(
            config["draw"],
            config["design"],
            segment,
            "LOAO",
            method,
            config["sigma_source"],
            config["sigma_target"],
            config["estimation_mask"],
            config["evaluation_mask"],
        )
        by_window: dict[str, np.ndarray] = {}
        for term in terms:
            for unit, prediction in zip(term.test_units, term.prediction, strict=True):
                if unit in by_window:
                    raise DataContractError(f"window {unit} has two LOAO predictions")
                by_window[unit] = np.asarray(prediction, dtype=float)
        result[method] = by_window
    return result


def _segment_inputs(root: Path, segment: str) -> dict[str, object]:
    """Load one segment: the driver's config, P's predictions, both sides' cells."""
    config = driver._observed_segment(root, segment)
    groups = driver._read(root, "gene_groups.tsv")
    genes = list(config["genes"])
    evaluation = {g for g, keep in zip(genes, config["evaluation_mask"], strict=True) if keep}
    v6_genes, _ = driver._v6_genes(groups, segment, genes)
    loaded = [g for g in genes if g in evaluation or g in set(v6_genes)]
    unitwin_name, (source_name, source_side), (target_name, target_side) = SEGMENTS[segment]
    unitwin = driver._read(root, unitwin_name)
    keys = ["unit_id", "stage_a", "stage_b"]
    for column in keys:
        unitwin[column] = unitwin[column].astype(str)
    anchors = config["anchors"]
    window_rows = []
    for anchor in anchors[keys].astype(str).itertuples(index=False):
        match = unitwin.loc[
            unitwin["unit_id"].eq(anchor.unit_id)
            & unitwin["stage_a"].eq(anchor.stage_a)
            & unitwin["stage_b"].eq(anchor.stage_b)
        ]
        if len(match) != 1:
            raise DataContractError(f"{unitwin_name} has no one row for {anchor.unit_id}")
        window_rows.append(match.iloc[0].to_dict())
    eligibility = (
        driver._read(root, "large_eligibility_cole_large.tsv") if segment == "cl" else None
    )
    sides = {}
    for role, (name, side) in (
        ("source", (source_name, source_side)),
        ("target", (target_name, target_side)),
    ):
        adata = anndata.read_h5ad(driver._input(root, f"h5ad/{name}.h5ad"), backed="r")
        try:
            sides[role] = side_cells(
                adata,
                anchor_module.observations(adata.obs.copy()),
                window_rows,
                side,
                loaded,
                role=role,
                eligibility=eligibility if name == "large" else None,
            )
        finally:
            adata.file.close()
    return {
        "config": config,
        "groups": groups,
        "loaded": loaded,
        "mask": np.array([g in evaluation for g in loaded], dtype=bool),
        "sigma2": np.asarray(config["sigma_target"], dtype=float)[
            np.asarray(config["evaluation_mask"], dtype=bool)
        ]
        ** 2,
        "window_cells": {
            str(row["unit_id"]): parse_label_set(str(row["cells"])) for row in window_rows
        },
        "parametric": _parametric_predictions(config, segment),
        "source": sides["source"],
        "target": sides["target"],
    }


def _survival(inputs: dict[str, object], segment: str) -> str:
    """Eligible windows and rows on the full data and after each D7 replicate deletion.

    Counts need no expression, so each side drops its columns first (zero-width views):
    a deletion then copies no expression matrix.
    """
    source, target = (
        replace(cells, expression=cells.expression[:, :0], features=cells.features[:, :0])
        for cells in (inputs["source"], inputs["target"])
    )
    source_labels, target_labels = driver._replicate_labels(inputs["config"])
    states: list[tuple[str, Cells, Cells]] = [("full", source, target)]
    for labels, cells, side in (
        (source_labels, source, "source"),
        (target_labels, target, "target"),
    ):
        for label in labels:
            if not np.any(cells.replicate == label):
                raise DataContractError(f"D7 replicate {label} is absent from the {side} cells")
            states.append(
                (label, drop_replicate(source, label), target)
                if side == "source"
                else (label, source, drop_replicate(target, label))
            )
    parts = []
    for name, s, t in states:
        rows = eligible_rows(s, t, k_max=K_MAX[segment], floor=K_FLOOR[segment])
        parts.append(f"{name}:{len({row.window for row in rows})}:{len(rows)}")
    return "|".join(parts)


def _v6_benchmark_rows(
    root: Path, segment: str, name: str, inputs: dict[str, object], state: StateScore
) -> list[dict[str, object]]:
    """V6 of one benchmark, with the guard: a qualifying group needs every window predicted.

    A state that is not computed predicts no window (D60 = A): each qualifying group gets
    a ``not_computable`` row whose reason starts with the state's reason.
    """
    config = inputs["config"]
    genes_v6, excluded = driver._v6_genes(inputs["groups"], segment, list(config["genes"]))
    counts = {"gene_count": len(genes_v6), "genes_excluded": excluded}
    computed = state.status == "computed"
    axes = driver._progress_axes(root, config, segment)
    units = config["anchors"]["unit_id"].astype(str).tolist()
    window_groups = config["anchors"]["group"].astype(str).tolist()
    finite = {u: bool(axes.get(u)) and np.isfinite(axes[u][0]) for u in units}
    positions: dict[str, set[float]] = {}
    for unit, group in zip(units, window_groups, strict=True):
        if finite[unit]:
            positions.setdefault(group, set()).add(float(axes[unit][0]))
    qualifying = {group for group, values in positions.items() if len(values) >= 3}
    predicted = window_predictions(state) if computed else {}
    genes = list(config["genes"])
    values = np.full((len(units), len(genes)), np.nan)
    columns = [genes.index(g) for g in inputs["loaded"]]
    for i, unit in enumerate(units):
        if unit in predicted:
            values[i, columns] = predicted[unit]
    incomplete = {
        group: sorted(
            u
            for u, g in zip(units, window_groups, strict=True)
            if g == group and finite[u] and u not in predicted
        )
        for group in qualifying
    }
    rows = []
    # a failed method's values are all NaN; the guard below drops its group rows
    for row in driver._v6_rows(segment, config, {name: values}, axes, inputs["groups"]):
        if row.get("status") == "computed" and incomplete.get(str(row["group"])):
            continue
        row = {**row, "method": name, "b_family_identical": pd.NA, "reason": state.reason}
        rows.append(row)
    prefix = "" if computed else state.reason + ";"
    for group, missing in sorted(incomplete.items()):
        if missing:
            rows.append(
                {
                    "segment": segment,
                    "method": name,
                    "group": group,
                    "status": "not_computable",
                    "reason": prefix + "no_prediction:" + "|".join(missing),
                    **counts,
                }
            )
    return rows


def _run_tables(root: Path, benchmarks: Sequence[Benchmark]) -> list[Path]:
    """Compute and write the three tables; return their paths."""
    records: list[dict[str, object]] = []
    row_records: list[dict[str, object]] = []
    v6_records: list[dict[str, object]] = []
    for segment in SEGMENTS if benchmarks else ():
        inputs = _segment_inputs(root, segment)
        survival = _survival(inputs, segment)
        for bench in benchmarks:
            state = score_state(
                inputs["source"],
                inputs["target"],
                bench.method,
                inputs["parametric"]["B1"],
                inputs["sigma2"],
                k_max=K_MAX[segment],
                floor=K_FLOOR[segment],
                seed=bench.seed,
                score_mask=inputs["mask"],
                window_cells=inputs["window_cells"],
            )
            r_b1g, d2_b1g = (float("nan"), ())
            if state.status == "computed":
                r_b1g, d2_b1g = parametric_score(state, inputs["parametric"]["B1g"])
            kinds = {"expression" if np.isinf(row.m_eff) else "coordinates" for row in state.rows}
            records.append(
                {
                    "segment": segment,
                    "method": bench.name,
                    "kind": "|".join(sorted(kinds)),
                    "status": state.status,
                    "reason": state.reason,
                    "seed": bench.seed,
                    "rows": len(state.rows),
                    "windows": len({row.window for row in state.rows}),
                    "k_max": K_MAX[segment],
                    "floor": K_FLOOR[segment],
                    "r_m": state.r_method,
                    "r_b1": state.r_p,
                    "r_b1g": r_b1g,
                    "contrast_b1": state.r_method - state.r_p,
                    "contrast_b1g": state.r_method - r_b1g,
                    "r_descriptive": state.r_descriptive,
                    "survival": survival,
                }
            )
            for row, d2g in zip(state.rows, d2_b1g, strict=True):
                row_records.append(
                    {
                        "segment": segment,
                        "method": bench.name,
                        "window": row.window,
                        "replicate": row.replicate,
                        "k": row.k,
                        "m_eff": row.m_eff,
                        "d2_m": row.d2_method,
                        "d2_b1": row.d2_p,
                        "d2_b1g": d2g,
                    }
                )
            v6_records.extend(_v6_benchmark_rows(root, segment, bench.name, inputs, state))
    output = root / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    tables = {
        "benchmarks.tsv": pd.DataFrame(records, columns=BENCHMARK_COLUMNS),
        "benchmark_rows.tsv": pd.DataFrame(row_records, columns=ROW_COLUMNS),
        "benchmark_v6.tsv": pd.DataFrame(v6_records, columns=V6_BENCHMARK_COLUMNS),
    }
    tables["benchmark_v6.tsv"]["aligned"] = tables["benchmark_v6.tsv"]["aligned"].astype("boolean")
    tables["benchmark_v6.tsv"]["b_family_identical"] = tables["benchmark_v6.tsv"][
        "b_family_identical"
    ].astype("boolean")
    paths = []
    for name, frame in tables.items():
        write_tsv(frame, output / name)
        paths.append(output / name)
    return paths


def run(data_root: Path, benchmarks: Sequence[Benchmark] = BENCHMARKS) -> Path:
    """Run every listed benchmark and write the tables and the run record.

    The output directory must be absent or empty. The record names every file read,
    with its sha256, every table written, and the Phase 1 driver's sha256.
    """
    output = data_root / OUTPUT
    if output.exists() and any(output.iterdir()):
        raise DataContractError(f"Benchmark output directory is not empty: {output}")
    driver._INPUTS.clear()
    record = start_run(
        "phase1_benchmarks",
        {
            "driver": str(DRIVER_PATH),
            "driver_sha256": sha256_file(DRIVER_PATH),
            "K_MAX": dict(K_MAX),
            "K_FLOOR": dict(K_FLOOR),
            "benchmarks": [[b.name, b.seed] for b in benchmarks],
            "data_root": str(data_root),
        },
    )
    try:
        paths = _run_tables(data_root, benchmarks)
        record.add_input(DRIVER_PATH)
        for path in driver._INPUTS:
            record.add_input(path)
        for path in paths:
            record.add_output(path)
        record.finish(runs_dir=data_root / "runs")
    finally:
        driver._INPUTS.clear()
    return output / "benchmarks.tsv"


def main() -> int:
    """Parse the required data root and run the listed benchmarks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    args = parser.parse_args()
    run(args.data_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
