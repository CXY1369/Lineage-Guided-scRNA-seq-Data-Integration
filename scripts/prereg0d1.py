"""Run the Phase 0d1 power simulation or its runtime projection.

Inputs
------
The frozen 0c1/0c2 TSV inputs under ``data/derived`` for a full run.

Outputs
-------
The preregistration tables under ``data/derived/prereg0d1`` and a provenance run record;
``--timing-probe`` writes no derived files.

Design references
-----------------
Phase 0d1 task spec §§5.2–5.3 and implementation charter §§2.7–2.8.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Mapping
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from lgi.b1 import founder_group
from lgi.endpoint import _clade_from_cells, _r0_lattice, e2prime, folds, hierarchical_bootstrap
from lgi.errors import DataContractError
from lgi.paths import DERIVED_DIR
from lgi.powersim import (
    PREREG_SEED,
    SimulationResult,
    _fit_coordinates,
    _run_dataset,
    _score_method,
    calibrate_margin,
    null_d2_quantile,
    r0_grid,
    run_scenario,
    simulate,
    simulate_e2prime,
)
from lgi.provenance import start_run
from lgi.tables import write_tsv

N_BOOT_SIM = 200
N_R0 = 200
N_SIM = 1000
N_BOOT = 2000
POWER_MIN = 0.80
VALIDITY_MAX = 0.05
TAU_GRID = (0.0, 0.25, 0.5, 1.0, 2.0, 3.0)
KAPPA_GRID = (0.0, 0.25, 0.5, 1.0, 1.5)
ELL0_GRID = (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)
TAU_DEC = (0.0, 0.5, 1.0, 2.0)
KAPPA_DEC = (0.0, 0.5, 1.0)
ELL0_DEC = (-1.0, 0.0, 1.0)


def _read_tsv(path: Path) -> pd.DataFrame:
    """Read one frozen TSV while preserving empty text fields."""
    return pd.read_csv(path, sep="\t", keep_default_na=False)


def _flag(values: pd.Series) -> pd.Series:
    """Normalize frozen boolean columns without relying on pandas inference."""
    return values.astype(str).str.lower().eq("true")


def _truth_group(cells: str) -> str:
    """Derive one founder group from the cells in a frozen anchor window."""
    groups = {founder_group(cell) for cell in str(cells).split("|") if cell}
    if len(groups) != 1:
        raise ValueError(f"Anchor window has multiple founder groups: {cells!r}")
    return next(iter(groups))


def _segment_inputs(segment: str, *, anchor_set: str) -> dict[str, object]:
    """Load one segment's observed means, variances, sigma and fold metadata."""
    expr_dir = DERIVED_DIR / "expr0c2"
    census_dir = DERIVED_DIR / "census0c1"
    anchors = _read_tsv(expr_dir / "anchor_sets.tsv")
    groups = _read_tsv(expr_dir / "gene_groups.tsv")
    ceiling = _read_tsv(expr_dir / "noise_ceiling.tsv")
    if segment == "cl":
        if anchor_set not in {"candidate", "with_sensitivity"}:
            raise DataContractError(
                f"anchor_set {anchor_set!r} is invalid for cl; expected candidate or "
                "with_sensitivity"
            )
        flag = "in_cl_candidate" if anchor_set == "candidate" else "in_cl_with_sensitivity"
        source_name, target_name = "cole", "large"
        source_path = expr_dir / "pseudobulk_cl_cole.tsv"
        target_path = expr_dir / "pseudobulk_cl_large.tsv"
        unitwin_path = census_dir / "unitwin_cole_large.tsv"
    elif segment == "tc":
        if anchor_set != "primary":
            raise DataContractError("anchor_set for tc must be primary")
        flag = "in_tc_primary"
        source_name, target_name = "tintori", "cole"
        source_path = expr_dir / "pseudobulk_tc_tintori.tsv"
        target_path = expr_dir / "pseudobulk_tc_cole.tsv"
        unitwin_path = census_dir / "unitwin_tintori_cole.tsv"
    else:
        raise DataContractError(f"Unknown segment {segment!r}")
    anchor_rows = anchors.loc[
        anchors["segment"].astype(str).eq(segment) & _flag(anchors[flag])
    ].copy()
    if anchor_rows.empty:
        raise DataContractError(f"No frozen anchors for {segment!r}/{anchor_set!r}")
    unitwin = pd.read_csv(
        unitwin_path,
        sep="\t",
        keep_default_na=False,
        dtype={"stage_a": str},
    ).drop_duplicates(["unit_id", "stage_a"], keep="first")
    cells = unitwin.set_index(["unit_id", "stage_a"])["cells"].astype(str)
    anchor_rows["stage"] = anchor_rows["stage_a"].astype(str)
    anchor_rows["cells"] = [
        cells.loc[(str(unit), str(stage))]
        for unit, stage in zip(anchor_rows.unit_id, anchor_rows.stage_a, strict=True)
    ]
    anchor_rows["group"] = anchor_rows["cells"].map(_truth_group)
    anchor_rows["clade"] = [
        _clade_from_cells(value, segment=segment) for value in anchor_rows["cells"]
    ]
    source = _read_tsv(source_path)
    target = _read_tsv(target_path)
    expressed = _flag(groups[f"expressed_{segment}"])
    genes = [str(value) for value in groups.loc[expressed, "wbgene"]]
    genes = [gene for gene in genes if gene in source.columns and gene in target.columns]
    if not genes:
        raise DataContractError(f"No common expressed genes for segment {segment!r}")
    source_means: list[np.ndarray] = []
    target_means: list[np.ndarray] = []
    source_variances: list[np.ndarray] = []
    target_variances: list[np.ndarray] = []
    source_labels: list[list[str]] = []
    target_labels: list[list[str]] = []
    for row in anchor_rows.itertuples(index=False):
        source_rows = source.loc[source["unit_id"].astype(str).eq(str(row.unit_id))]
        target_rows = target.loc[target["unit_id"].astype(str).eq(str(row.unit_id))]
        if source_rows.empty or target_rows.empty:
            raise DataContractError(f"Missing pseudobulk rows for {segment}/{row.unit_id}")
        source_values = source_rows[genes].to_numpy(float)
        target_values = target_rows[genes].to_numpy(float)
        source_means.append(source_values.mean(axis=0))
        target_means.append(target_values.mean(axis=0))
        source_variances.append(source_values.var(axis=0, ddof=1))
        target_variances.append(target_values.var(axis=0, ddof=1))
        source_labels.append(source_rows["replicate"].astype(str).tolist())
        target_labels.append(target_rows["replicate"].astype(str).tolist())
    sigma_source = (
        ceiling.loc[
            ceiling["segment"].astype(str).eq(segment)
            & ceiling["dataset"].astype(str).eq(source_name)
            & ceiling["anchor_set"]
            .astype(str)
            .eq(
                "with_sensitivity"
                if anchor_set == "with_sensitivity"
                else ("candidate" if segment == "cl" else "primary")
            )
            & ceiling["wbgene"].astype(str).isin(genes)
        ]
        .set_index("wbgene")
        .reindex(genes)["sigma"]
        .to_numpy(float)
    )
    sigma_target = (
        ceiling.loc[
            ceiling["segment"].astype(str).eq(segment)
            & ceiling["dataset"].astype(str).eq(target_name)
            & ceiling["anchor_set"]
            .astype(str)
            .eq(
                "with_sensitivity"
                if anchor_set == "with_sensitivity"
                else ("candidate" if segment == "cl" else "primary")
            )
            & ceiling["wbgene"].astype(str).isin(genes)
        ]
        .set_index("wbgene")
        .reindex(genes)["sigma"]
        .to_numpy(float)
    )
    if not np.isfinite(sigma_source).all() or not np.isfinite(sigma_target).all():
        raise DataContractError(f"Frozen sigma is incomplete for segment {segment!r}")
    gene_rows = groups.set_index("wbgene").reindex(genes)
    estimation_mask = gene_rows[f"group_{segment}"].astype(str).eq("estimation").to_numpy()
    evaluation_mask = (
        gene_rows["eval_reason"].astype(str).str.contains("held_out")
        & _flag(gene_rows[f"expressed_{segment}"])
    ).to_numpy()
    anchor_rows["batch"] = ["|".join(dict.fromkeys(labels)) for labels in target_labels]
    design = {
        "anchors": anchor_rows[["unit_id", "clade", "group", "stage", "batch"]].copy(),
        "n_source": [len(labels) for labels in source_labels],
        "n_target": [len(labels) for labels in target_labels],
        "source_replicates": source_labels,
        "target_replicates": target_labels,
        "evaluation_mask": evaluation_mask,
    }
    return {
        "design": design,
        "mu": np.asarray(source_means),
        "source_arrays": [
            source.loc[source["unit_id"].astype(str).eq(str(row.unit_id))][genes].to_numpy(float)
            for row in anchor_rows.itertuples(index=False)
        ],
        "target_arrays": [
            target.loc[target["unit_id"].astype(str).eq(str(row.unit_id))][genes].to_numpy(float)
            for row in anchor_rows.itertuples(index=False)
        ],
        "s2_source": np.asarray(source_variances),
        "s2_target": np.asarray(target_variances),
        "sigma_source": sigma_source,
        "sigma_target": sigma_target,
        "estimation_mask": estimation_mask,
        "evaluation_mask": evaluation_mask,
        "genes": genes,
        "anchors": anchor_rows,
        "source_name": source_name,
        "target_name": target_name,
        "anchor_set": anchor_set,
    }


def _synthetic_r0_table() -> pd.DataFrame:
    """Build the smallest regular R0 table used only by the timing probe."""
    rows = []
    for tau, kappa, ell in product((0.0, 3.0), (0.0, 1.5), (-2.0, 2.0)):
        rows.append(
            {
                "method": "B1",
                "segment": "cl",
                "scheme": "LOAO",
                "tau_sim": tau,
                "kappa_sim": kappa,
                "ell0": ell,
                "r0": 1.0 + tau + kappa + ell,
                "tau_hat_mean": tau,
                "kappa_hat_mean": kappa,
                "ell_hat_mean": ell,
                "tau_hat_sd": 0.1,
                "kappa_hat_sd": 0.1,
                "ell_hat_sd": 0.1,
            }
        )
    return pd.DataFrame(rows)


def _probe_availability() -> pd.DataFrame:
    """Return a fully available decision lattice for timing-only execution."""
    return pd.DataFrame(
        [
            {
                "tau": tau,
                "kappa": kappa,
                "ell0": ell,
                "sufficient": True,
                "adverse_valid": True,
            }
            for tau in TAU_DEC
            for kappa in KAPPA_DEC
            for ell in ELL0_DEC
        ]
    )


def _synthetic_r0_lookup() -> pd.DataFrame:
    """Return a regular timing lookup for every method and fold scheme."""
    rows = []
    for method in ("B0", "B1", "B1g"):
        for segment in ("cl", "tc"):
            for scheme in ("LOAO", "LOCO", "LOBO", "stage"):
                for tau, kappa, ell in product((0.0, 3.0), (0.0, 1.5), (-2.0, 2.0)):
                    rows.append(
                        {
                            "method": method,
                            "segment": segment,
                            "scheme": scheme,
                            "tau_sim": tau,
                            "kappa_sim": kappa,
                            "ell0": ell,
                            "r0": 1.0,
                            "tau_hat_mean": 0.0,
                            "kappa_hat_mean": 0.0,
                            "ell_hat_mean": 0.0,
                            "tau_hat_sd": 1.0,
                            "kappa_hat_sd": 1.0,
                            "ell_hat_sd": 1.0,
                        }
                    )
    return pd.DataFrame(rows)


def _grid_probe(data: dict[str, object], draw: object, segment: str, table: pd.DataFrame) -> None:
    """Run the R0-grid dataset path without reading an R0 value."""
    design = data["design"]
    for method in ("B0", "B1", "B1g"):
        schemes = (
            ("LOAO", "LOCO", "LOBO", "stage") if segment == "cl" else ("LOAO", "LOCO", "stage")
        )
        for scheme in schemes:
            _score_method(
                draw,
                design,
                segment,
                scheme,
                method,
                data["sigma_source"],
                data["sigma_target"],
                data["estimation_mask"],
                1.0,
            )
    del table


def _run_component_dataset(
    component: str,
    *,
    design: dict[str, object],
    draw: SimulationResult,
    sigma_source: np.ndarray,
    sigma_target: np.ndarray,
    estimation_mask: np.ndarray,
    r0_table: pd.DataFrame,
    availability: pd.DataFrame,
    segment: str,
) -> list[dict[str, object]]:
    """Run one simulated dataset under a §5.2 component's exact scope.

    Notes
    -----
    Design ref: phase 0d1 §5.2. The component scope is centralized so the timed,
    simulated, and parallel paths cannot silently request different methods or folds.
    """
    if component == "r0_grid":
        methods = ("B0", "B1", "B1g")
        schemes = ("LOAO", "LOCO", "LOBO", "stage") if segment == "cl" else (
            "LOAO",
            "LOCO",
            "stage",
        )
        with_jackknife = False
    elif component in {"decision", "reported"}:
        methods = ("B1",)
        schemes = ("LOAO",)
        with_jackknife = True
    elif component == "margin":
        methods = ("B1",)
        schemes = ("LOAO",)
        with_jackknife = False
    elif component == "bootstrap_null":
        methods = ("B1", "B1g")
        schemes = ("LOAO",)
        with_jackknife = False
    else:
        raise DataContractError(f"Unknown preregistration component {component!r}")
    return _run_dataset(
        design,
        draw,
        sigma_source,
        sigma_target,
        estimation_mask,
        r0_table,
        availability,
        segment,
        schemes=schemes,
        methods=methods,
        with_jackknife=with_jackknife,
    )


def _prepare_probe(segment: str) -> dict[str, object]:
    """Build the probe's frozen-design table and all inverse lattices once."""
    data = _segment_inputs(
        segment,
        anchor_set="candidate" if segment == "cl" else "primary",
    )
    table_started = time.perf_counter()
    table = _synthetic_r0_lookup()
    table_build_seconds = time.perf_counter() - table_started
    schemes = ("LOAO", "LOCO", "LOBO", "stage") if segment == "cl" else (
        "LOAO",
        "LOCO",
        "stage",
    )
    lattice_keys = [
        (method, segment, scheme)
        for method in ("B0", "B1", "B1g")
        for scheme in schemes
    ]
    lattice_started = time.perf_counter()
    for method, lattice_segment, scheme in lattice_keys:
        _r0_lattice(table, method, lattice_segment, scheme)
    lattice_build_seconds = time.perf_counter() - lattice_started
    return {
        "data": data,
        "table": table,
        "availability": _probe_availability(),
        "table_build_seconds": table_build_seconds,
        "lattice_build_seconds": lattice_build_seconds,
        "lattice_keys": lattice_keys,
    }


def _bootstrap_probe(
    data: dict[str, object],
    table: pd.DataFrame,
    availability: pd.DataFrame,
    segment: str,
    *,
    rng: np.random.Generator,
    n_boot: int,
) -> object:
    """Run the real hierarchical bootstrap refit path for timing."""
    units = data["design"]["anchors"]["unit_id"].astype(str).tolist()
    source = {unit: value for unit, value in zip(units, data["source_arrays"], strict=True)}
    target = {unit: value for unit, value in zip(units, data["target_arrays"], strict=True)}

    def statistic(source_draw: dict[str, np.ndarray], target_draw: dict[str, np.ndarray]) -> float:
        design = dict(data["design"])
        design["n_source"] = [source_draw[unit].shape[0] for unit in units]
        design["n_target"] = [target_draw[unit].shape[0] for unit in units]
        design["source_replicates"] = [
            [f"{unit}_s{index}" for index in range(source_draw[unit].shape[0])] for unit in units
        ]
        design["target_replicates"] = [
            [f"{unit}_t{index}" for index in range(target_draw[unit].shape[0])] for unit in units
        ]
        draw = SimulationResult(
            [source_draw[unit] for unit in units],
            [target_draw[unit] for unit in units],
            np.asarray([source_draw[unit].mean(axis=0) for unit in units]),
            np.asarray([target_draw[unit].mean(axis=0) for unit in units]),
            np.asarray([target_draw[unit].mean(axis=0) for unit in units]),
            np.zeros(len(data["genes"])),
            np.ones(len(data["genes"])),
        )
        record = next(
            item
            for item in _run_dataset(
                design,
                draw,
                data["sigma_source"],
                data["sigma_target"],
                data["estimation_mask"],
                table,
                availability,
                segment,
                schemes=("LOAO",),
            )
            if item["method"] == "B1"
        )
        if not np.isfinite(record["r_tilde"]):
            raise ValueError("bootstrap statistic is unavailable")
        return float(record["r_tilde"])

    return hierarchical_bootstrap(
        source,
        target,
        statistic,
        rng=rng,
        n_boot=n_boot,
        min_train_windows=3,
    )


def _time_component(
    stream: int,
    segment: int,
    probe_size: int,
    *,
    prepared: dict[str, object],
) -> float:
    """Time the actual §5.2 component path on one frozen-design segment."""
    segment_name = "cl" if segment == 0 else "tc"
    data = prepared["data"]
    table = prepared["table"]
    availability = prepared["availability"]
    started = time.perf_counter()
    for index in range(probe_size):
        rng = np.random.default_rng([stream, segment, index, 0, PREREG_SEED])
        if stream == 5:
            simulate_e2prime(
                {"n_target": data["design"]["n_target"]},
                data["mu"],
                data["mu"] * 1.1,
                data["s2_target"],
                rng=rng,
            )
            continue
        draw = simulate(
            data["design"],
            data["mu"],
            data["s2_source"],
            data["s2_target"],
            0.5,
            0.25,
            0.0,
            np.zeros_like(data["mu"]),
            rng=rng,
        )
        if stream == 1:
            _grid_probe(data, draw, segment_name, table)
        elif stream in {2, 4}:
            _run_component_dataset(
                "decision" if stream == 2 else "reported",
                design=data["design"],
                draw=draw,
                sigma_source=data["sigma_source"],
                sigma_target=data["sigma_target"],
                estimation_mask=data["estimation_mask"],
                r0_table=table,
                availability=availability,
                segment=segment_name,
            )
        elif stream == 3:
            _run_component_dataset(
                "margin",
                design=data["design"],
                draw=draw,
                sigma_source=data["sigma_source"],
                sigma_target=data["sigma_target"],
                estimation_mask=data["estimation_mask"],
                r0_table=table,
                availability=availability,
                segment=segment_name,
            )
        elif stream == 6:
            _bootstrap_probe(
                data,
                table,
                availability,
                segment_name,
                rng=rng,
                n_boot=probe_size,
            )
        else:
            _run_dataset(
                data["design"],
                draw,
                data["sigma_source"],
                data["sigma_target"],
                data["estimation_mask"],
                table,
                availability,
                segment_name,
                with_jackknife=False,
            )
    return (time.perf_counter() - started) / float(probe_size)


def timing_probe() -> float:
    """Print the §5.2 component projection and return projected hours."""
    counts = {
        "R0-grid dataset": 270 * N_R0,
        "decision dataset with jackknife": 36 * 2 * N_SIM,
        "margin-bisection dataset at one c": 36 * N_R0 * 11,
        "reported scenario with jackknife": 9 * N_SIM,
        "bootstrap-null resample": 200 * N_BOOT_SIM,
        "E2-prime dataset": N_SIM,
    }
    streams = {
        "R0-grid dataset": 1,
        "decision dataset with jackknife": 2,
        "margin-bisection dataset at one c": 3,
        "reported scenario with jackknife": 4,
        "bootstrap-null resample": 6,
        "E2-prime dataset": 5,
    }
    preparations = {segment: _prepare_probe(segment) for segment in ("cl", "tc")}
    one_time_seconds = sum(
        float(preparation["table_build_seconds"])
        + float(preparation["lattice_build_seconds"])
        for preparation in preparations.values()
    )
    for segment, preparation in preparations.items():
        print(
            f"{segment} one-time table/lattice cost: "
            f"{float(preparation['table_build_seconds']) + float(preparation['lattice_build_seconds']):.6f} s "
            f"(table {float(preparation['table_build_seconds']):.6f} s, "
            f"lattices {float(preparation['lattice_build_seconds']):.6f} s)"
        )
    projected_seconds = one_time_seconds
    for name, count in counts.items():
        probe_size = 20 if name == "bootstrap-null resample" else 5
        segments = ("tc",) if name == "E2-prime dataset" else ("cl", "tc")
        per_segment_count = count if name == "E2-prime dataset" else count
        for segment_name in segments:
            segment_index = 0 if segment_name == "cl" else 1
            measured = _time_component(
                streams[name],
                segment_index,
                probe_size,
                prepared=preparations[segment_name],
            )
            component_seconds = measured * per_segment_count
            projected_seconds += component_seconds
            print(
                f"{name} [{segment_name}]: mean {measured:.6f} s x {per_segment_count} = "
                f"{component_seconds / 3600:.3f} h"
            )
    projected_hours = projected_seconds / 3600.0
    print(f"Projected total over both segments: {projected_hours:.3f} h")
    if projected_hours > 24.0:
        print("Projected sum exceeds 24 hours; stopping before the full run.")
    return projected_hours


def _write_design_and_folds(output: Path) -> list[Path]:
    """Write the frozen design and fold inventory for a full run."""
    expr_dir = DERIVED_DIR / "expr0c2"
    anchor_sets = pd.read_csv(expr_dir / "anchor_sets.tsv", sep="\t", keep_default_na=False)
    replicates = pd.read_csv(expr_dir / "replicates.tsv", sep="\t", keep_default_na=False)
    census_dir = DERIVED_DIR / "census0c1"
    design_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []
    for segment, flag in (("cl", "in_cl_candidate"), ("tc", "in_tc_primary")):
        anchors = anchor_sets.loc[
            anchor_sets["segment"].astype(str).eq(segment) & _flag(anchor_sets[flag])
        ].copy()
        unitwin_name = "unitwin_cole_large.tsv" if segment == "cl" else "unitwin_tintori_cole.tsv"
        unitwin = pd.read_csv(
            census_dir / unitwin_name,
            sep="\t",
            keep_default_na=False,
            dtype={"stage_a": str},
        ).drop_duplicates(["unit_id", "stage_a"], keep="first")
        cell_lookup = unitwin.set_index(["unit_id", "stage_a"])["cells"]
        anchors["clade"] = [
            _clade_from_cells(
                str(cell_lookup.loc[(str(unit), str(stage))]),
                segment=segment,
            )
            for unit, stage in zip(anchors["unit_id"], anchors["stage_a"], strict=True)
        ]
        anchors["stage"] = anchors["stage_a"].astype(str)
        target_dataset = "large" if segment == "cl" else "cole"
        target_replicates = replicates.loc[
            (replicates["segment"].astype(str) == segment)
            & (replicates["dataset"].astype(str) == target_dataset)
            & _flag(replicates[flag])
        ]
        target_batches = (
            target_replicates.groupby("unit_id", sort=False)["replicate"]
            .agg(lambda values: "|".join(dict.fromkeys(values.astype(str))))
            .to_dict()
        )
        anchors["batch"] = [str(target_batches.get(str(unit), "")) for unit in anchors["unit_id"]]
        for dataset in ("cole", "large") if segment == "cl" else ("tintori", "cole"):
            mask = (
                (replicates["segment"].astype(str) == segment)
                & (replicates["dataset"].astype(str) == dataset)
                & _flag(replicates[flag])
            )
            selected = replicates.loc[mask]
            for unit_id, group in selected.groupby("unit_id", sort=False):
                design_rows.append(
                    {
                        "segment": segment,
                        "dataset": dataset,
                        "unit_id": str(unit_id),
                        "replicates": "|".join(dict.fromkeys(group["replicate"].astype(str))),
                        "n": int(len(group)),
                    }
                )
        schemes = (
            ("LOAO", "LOCO", "LOBO", "stage") if segment == "cl" else ("LOAO", "LOCO", "stage")
        )
        for scheme in schemes:
            for fold in folds(scheme, anchors, segment=segment):
                fold_rows.append(
                    {
                        "segment": segment,
                        "scheme": scheme,
                        "fold": fold.label,
                        "test": "|".join(fold.test),
                        "train": "|".join(fold.train),
                        "held_out_batch": fold.held_out_batch or "",
                    }
                )
    paths = [output / "design.tsv", output / "folds.tsv"]
    write_tsv(pd.DataFrame(design_rows), paths[0])
    write_tsv(pd.DataFrame(fold_rows), paths[1])
    return paths


def _r0_grid_component(
    data: dict[str, object],
    segment: str,
    *,
    grid_points: tuple[tuple[float, float, float], ...] | None = None,
    n_datasets: int = N_R0,
    anchor_set: str = "candidate",
) -> pd.DataFrame:
    """Compute the §5.2 R0 grid from simulated dataset records."""
    rows: list[pd.DataFrame] = []
    points = grid_points or tuple(product(TAU_GRID, KAPPA_GRID, ELL0_GRID))
    for point_index, (tau, kappa, ell0) in enumerate(points):
        grouped: dict[tuple[str, str], list[dict[str, float]]] = {
            (method, scheme): []
            for method in ("B0", "B1", "B1g")
            for scheme in (
                ("LOAO", "LOCO", "LOBO", "stage")
                if segment == "cl"
                else ("LOAO", "LOCO", "stage")
            )
        }
        for dataset_index in range(n_datasets):
            rng = np.random.default_rng(
                [1, 0 if segment == "cl" else 1, point_index, dataset_index, PREREG_SEED]
            )
            draw = simulate(
                data["design"],
                data["mu"],
                data["s2_source"],
                data["s2_target"],
                tau,
                kappa,
                ell0,
                np.zeros_like(data["mu"]),
                rng=rng,
            )
            coordinates = _fit_coordinates(
                draw,
                data["design"],
                data["sigma_source"],
                data["sigma_target"],
                data["estimation_mask"],
            )
            for method, scheme in grouped:
                grouped[(method, scheme)].append(
                    {
                        "r_raw": _score_method(
                            draw,
                            data["design"],
                            segment,
                            scheme,
                            method,
                            data["sigma_source"],
                            data["sigma_target"],
                            data["estimation_mask"],
                            1.0,
                        ),
                        "tau_hat": coordinates[0],
                        "kappa_hat": coordinates[1],
                        "ell_bar": coordinates[2],
                    }
                )
        for (method, scheme), records in grouped.items():
            rows.append(
                r0_grid(
                    records,
                    method=method,
                    segment=segment,
                    scheme=scheme,
                    tau_sim=tau,
                    kappa_sim=kappa,
                    ell0=ell0,
                )
            )
    result = pd.concat(rows, ignore_index=True)
    result.insert(3, "anchor_set", anchor_set)
    return result


def _decision_records(
    data: dict[str, object],
    segment: str,
    table: pd.DataFrame,
    scenario: str,
    stream: int,
    *,
    count: int = N_SIM,
    extra_error: float = 0.0,
    decision_points: tuple[tuple[float, float, float], ...] | None = None,
    margin_c: Mapping[tuple[float, float, float], float] | None = None,
    availability: pd.DataFrame | None = None,
) -> list[dict[str, object]]:
    """Run null, margin or reported datasets through the complete runner."""
    records: list[dict[str, object]] = []
    segment_index = 0 if segment == "cl" else 1
    points = decision_points or tuple(product(TAU_DEC, KAPPA_DEC, ELL0_DEC))
    availability_frame = _probe_availability() if availability is None else availability
    for point_index, (tau, kappa, ell0) in enumerate(points):
        for dataset_index in range(count):
            rng = np.random.default_rng(
                [stream, segment_index, point_index, dataset_index, PREREG_SEED]
            )
            eta = np.zeros_like(data["mu"])
            if scenario == "at_margin":
                if margin_c is None:
                    raise DataContractError("at-margin records need calibrated margin values")
                extra_error = float(margin_c[(tau, kappa, ell0)])
            if extra_error:
                variance = (
                    data["sigma_target"][None, :] ** 2
                    / np.asarray(data["design"]["n_target"])[:, None]
                )
                variance += (
                    np.exp(2.0 * ell0)
                    * data["sigma_source"][None, :] ** 2
                    / np.asarray(data["design"]["n_source"])[:, None]
                )
                eta = extra_error * rng.normal(0.0, np.sqrt(variance), size=data["mu"].shape)
            draw = simulate(
                data["design"],
                data["mu"],
                data["s2_source"],
                data["s2_target"],
                tau,
                kappa,
                ell0,
                eta,
                rng=rng,
            )
            dataset_records = _run_component_dataset(
                "decision" if scenario in {"null", "at_margin"} else "reported",
                design=data["design"],
                draw=draw,
                sigma_source=data["sigma_source"],
                sigma_target=data["sigma_target"],
                estimation_mask=data["estimation_mask"],
                r0_table=table,
                availability=availability_frame,
                segment=segment,
            )
            selected = next(
                record
                for record in dataset_records
                if record["method"] == "B1" and record["scheme"] == "LOAO"
            )
            selected = dict(selected)
            selected.update(
                {
                    "scenario": scenario,
                    "tau": tau,
                    "kappa": kappa,
                    "ell0": ell0,
                    "dataset_index": dataset_index,
                }
            )
            records.append(selected)
    return records


def _power_table(records: list[dict[str, object]], segment: str) -> pd.DataFrame:
    """Aggregate per-dataset B1 LOAO records into power rows."""
    output: list[pd.DataFrame] = []
    frame = pd.DataFrame(records)
    for (scenario, tau, kappa, ell0), group in frame.groupby(
        ["scenario", "tau", "kappa", "ell0"], sort=True
    ):
        summary = run_scenario(group.to_dict("records"), scenario=str(scenario), segment=segment)
        summary.insert(1, "tau", float(tau))
        summary.insert(2, "kappa", float(kappa))
        summary.insert(3, "ell0", float(ell0))
        output.append(summary)
    return pd.concat(output, ignore_index=True)


def _calibration_component(
    data: dict[str, object],
    segment: str,
    r0: pd.DataFrame,
    decision_points: tuple[tuple[float, float, float], ...],
    *,
    n_datasets: int,
) -> pd.DataFrame:
    """Calibrate c_m for every requested decision point before margin simulation."""
    rows: list[dict[str, object]] = []
    for point_index, (tau, kappa, ell0) in enumerate(decision_points):
        calibration = calibrate_margin(
            partial(
                _evaluate_margin,
                component=data,
                segment=segment,
                point_index=point_index,
                tau=tau,
                kappa=kappa,
                ell0=ell0,
                r0=r0,
            ),
            base_draws=list(range(n_datasets)),
        )
        rows.append(
            {
                "segment": segment,
                "tau": tau,
                "kappa": kappa,
                "ell0": ell0,
                "c_m": calibration.c_m,
                "steps": calibration.steps,
                "evaluations": calibration.evaluations,
                "no_p_count": calibration.no_p_count,
            }
        )
    return pd.DataFrame(rows)


def _decision_component(
    data: dict[str, object],
    segment: str,
    r0: pd.DataFrame,
    availability: pd.DataFrame,
    calibration: pd.DataFrame,
    decision_points: tuple[tuple[float, float, float], ...],
    *,
    scenario: str,
    n_datasets: int,
    margin_c: Mapping[tuple[float, float, float], float] | None = None,
) -> pd.DataFrame:
    """Run one null or calibrated at-margin decision component."""
    records = _decision_records(
        data,
        segment,
        r0,
        scenario,
        2,
        count=n_datasets,
        decision_points=decision_points,
        margin_c=margin_c,
        availability=availability,
    )
    return _power_table(records, segment)


def _reported_records(
    data: dict[str, object],
    segment: str,
    r0: pd.DataFrame,
    availability: pd.DataFrame,
    *,
    scenario: str,
    scenario_index: int,
    c: float,
    count: int,
    shared_share: float = 0.0,
) -> list[dict[str, object]]:
    """Generate one reported sensitivity curve at the null decision point."""
    records: list[dict[str, object]] = []
    groups = data["design"]["anchors"]["group"].astype(str).tolist()
    unique_groups = list(dict.fromkeys(groups))
    variance = (
        data["sigma_target"][None, :] ** 2 / np.asarray(data["design"]["n_target"])[:, None]
    )
    variance += data["sigma_source"][None, :] ** 2 / np.asarray(data["design"]["n_source"])[:, None]
    for dataset_index in range(count):
        rng = np.random.default_rng([4, 0 if segment == "cl" else 1, scenario_index, dataset_index, PREREG_SEED])
        if scenario.startswith("reported_group"):
            group_noise = {
                group: rng.normal(0.0, np.sqrt(variance[0]))
                for group in unique_groups
            }
            xi = np.asarray([group_noise[group] for group in groups])
        else:
            xi = rng.normal(0.0, np.sqrt(variance), size=data["mu"].shape)
        eta = c * xi
        draw = simulate(
            data["design"],
            data["mu"],
            data["s2_source"],
            data["s2_target"],
            0.0,
            0.0,
            0.0,
            eta,
            rng=rng,
            shared_share=shared_share,
        )
        selected = next(
            item
            for item in _run_component_dataset(
                "reported",
                design=data["design"],
                draw=draw,
                sigma_source=data["sigma_source"],
                sigma_target=data["sigma_target"],
                estimation_mask=data["estimation_mask"],
                r0_table=r0,
                availability=availability,
                segment=segment,
            )
            if item["method"] == "B1" and item["scheme"] == "LOAO"
        )
        selected = dict(selected)
        selected.update(
            {
                "scenario": scenario,
                "tau": 0.0,
                "kappa": 0.0,
                "ell0": 0.0,
                "dataset_index": dataset_index,
            }
        )
        records.append(selected)
    return records


def _reported_component(
    data: dict[str, object],
    segment: str,
    r0: pd.DataFrame,
    availability: pd.DataFrame,
    *,
    n_datasets: int,
) -> pd.DataFrame:
    """Compute the anchor, group, and shared-replicate reported curves."""
    frames: list[pd.DataFrame] = []
    scenario_index = 0
    for level, prefix in (("anchor", "reported_anchor"), ("group", "reported_group")):
        del level
        for c in (0.25, 0.5, 0.75, 1.0):
            records = _reported_records(
                data,
                segment,
                r0,
                availability,
                scenario=f"{prefix}_{c:g}",
                scenario_index=scenario_index,
                c=c,
                count=n_datasets,
            )
            frames.append(_power_table(records, segment))
            scenario_index += 1
    shared_records = _reported_records(
        data,
        segment,
        r0,
        availability,
        scenario="reported_shared_replicate",
        scenario_index=scenario_index,
        c=0.0,
        count=n_datasets,
        shared_share=0.25,
    )
    frames.append(_power_table(shared_records, segment))
    return pd.concat(frames, ignore_index=True)


def _bootstrap_null_component(
    data: dict[str, object],
    segment: str,
    r0: pd.DataFrame,
    availability: pd.DataFrame,
    *,
    n_datasets: int,
    n_boot_sim: int,
) -> pd.DataFrame:
    """Check the reported bootstrap for B1 R-tilde and the B1g contrast."""
    units = data["design"]["anchors"]["unit_id"].astype(str).tolist()
    source = {unit: value for unit, value in zip(units, data["source_arrays"], strict=True)}
    target = {unit: value for unit, value in zip(units, data["target_arrays"], strict=True)}
    rows: list[dict[str, object]] = []
    segment_index = 0 if segment == "cl" else 1
    for dataset_index in range(min(200, n_datasets)):
        draw_rng = np.random.default_rng([6, segment_index, dataset_index, 0, PREREG_SEED])
        draw = simulate(
            data["design"],
            data["mu"],
            data["s2_source"],
            data["s2_target"],
            0.0,
            0.0,
            0.0,
            np.zeros_like(data["mu"]),
            rng=draw_rng,
        )
        base_source = {unit: values for unit, values in zip(units, draw.source_replicates, strict=True)}
        base_target = {unit: values for unit, values in zip(units, draw.target_replicates, strict=True)}

        def statistic(
            source_draw: dict[str, np.ndarray],
            target_draw: dict[str, np.ndarray],
            statistic_name: str,
        ) -> float:
            """Score one resampled null dataset under one reported statistic."""
            resampled_design = dict(data["design"])
            resampled_design["n_source"] = [source_draw[unit].shape[0] for unit in units]
            resampled_design["n_target"] = [target_draw[unit].shape[0] for unit in units]
            resampled_design["source_replicates"] = [
                [f"{unit}_s{index}" for index in range(source_draw[unit].shape[0])]
                for unit in units
            ]
            resampled_design["target_replicates"] = [
                [f"{unit}_t{index}" for index in range(target_draw[unit].shape[0])]
                for unit in units
            ]
            resampled = SimulationResult(
                [source_draw[unit] for unit in units],
                [target_draw[unit] for unit in units],
                np.asarray([source_draw[unit].mean(axis=0) for unit in units]),
                np.asarray([target_draw[unit].mean(axis=0) for unit in units]),
                np.asarray([target_draw[unit].mean(axis=0) for unit in units]),
                np.zeros(len(data["genes"])),
                np.ones(len(data["genes"])),
            )
            records = _run_component_dataset(
                "bootstrap_null",
                design=resampled_design,
                draw=resampled,
                sigma_source=data["sigma_source"],
                sigma_target=data["sigma_target"],
                estimation_mask=data["estimation_mask"],
                r0_table=r0,
                availability=availability,
                segment=segment,
            )
            values = {
                str(item["method"]): float(item["r_tilde"])
                for item in records
                if np.isfinite(item["r_tilde"])
            }
            if statistic_name == "R_tilde":
                return values["B1"]
            return values["B1g"] - values["B1"]

        bootstrap_results: list[tuple[str, object, float]] = []
        for statistic_name, null_value in (("R_tilde", 1.0), ("contrast", 0.0)):
            bootstrap_rng = np.random.default_rng(
                [6, segment_index, dataset_index, 1 if statistic_name == "contrast" else 0, PREREG_SEED]
            )
            result = hierarchical_bootstrap(
                base_source,
                base_target,
                lambda left, right, name=statistic_name: statistic(left, right, name),
                rng=bootstrap_rng,
                n_boot=n_boot_sim,
                min_train_windows=3,
            )
            bootstrap_results.append((statistic_name, result, null_value))
        for statistic_name, result, null_value in bootstrap_results:
            rows.append(
                {
                    "segment": segment,
                    "statistic": statistic_name,
                    "dataset_index": dataset_index,
                    "mean_lo": result.lo,
                    "mean_hi": result.hi,
                    "coverage": float(result.lo <= null_value <= result.hi)
                    if result.computed
                    else np.nan,
                    "discarded": result.discarded,
                    "computed": result.computed,
                }
            )
    frame = pd.DataFrame(rows)
    return (
        frame.groupby(["segment", "statistic"], sort=True)
        .agg(
            n=("dataset_index", "size"),
            mean_lo=("mean_lo", "mean"),
            mean_hi=("mean_hi", "mean"),
            coverage=("coverage", "mean"),
            discarded=("discarded", "sum"),
        )
        .reset_index()
    )


def _full_run_components(
    inputs: Mapping[str, object],
    *,
    segments: tuple[str, ...] = ("cl", "tc"),
    grid_points: tuple[tuple[float, float, float], ...] | None = None,
    decision_points: tuple[tuple[float, float, float], ...] | None = None,
    n_r0: int = N_R0,
    n_sim: int = N_SIM,
    n_boot_sim: int = N_BOOT_SIM,
) -> dict[str, pd.DataFrame]:
    """Compute every §5.2 component before any §5.3 table is written."""
    points = decision_points or tuple(product(TAU_DEC, KAPPA_DEC, ELL0_DEC))
    r0_frames: list[pd.DataFrame] = []
    for segment in segments:
        data = inputs[segment]
        if isinstance(data, Mapping):
            r0_frames.append(
                _r0_grid_component(
                    data,
                    segment,
                    grid_points=grid_points,
                    n_datasets=n_r0,
                    anchor_set=str(data.get("anchor_set", "candidate" if segment == "cl" else "primary")),
                )
            )
            if segment == "cl" and str(data.get("anchor_set")) == "candidate":
                sensitivity = _segment_inputs("cl", anchor_set="with_sensitivity")
                sensitivity_r0 = _r0_grid_component(
                    sensitivity,
                    segment,
                    grid_points=grid_points,
                    n_datasets=n_r0,
                    anchor_set="with_sensitivity",
                )
                sensitivity_r0 = sensitivity_r0.loc[
                    sensitivity_r0["method"].eq("B1") & sensitivity_r0["scheme"].eq("LOAO")
                ]
                r0_frames.append(sensitivity_r0)
        else:
            r0_frames.append(_r0_grid_component(data, segment))
    r0 = pd.concat(r0_frames, ignore_index=True)

    calibration_frames: list[pd.DataFrame] = []
    for segment in segments:
        data = inputs[segment]
        calibration_frames.append(
            _calibration_component(
                data,
                segment,
                r0,
                points,
                n_datasets=n_r0,
            )
        )
    calibration = pd.concat(calibration_frames, ignore_index=True)
    margin_lookup = {
        (str(row.segment), float(row.tau), float(row.kappa), float(row.ell0)): float(row.c_m)
        for row in calibration.itertuples(index=False)
    }

    null_frames: list[pd.DataFrame] = []
    margin_frames: list[pd.DataFrame] = []
    reported_frames: list[pd.DataFrame] = []
    availability_rows: list[dict[str, object]] = []
    for segment in segments:
        data = inputs[segment]
        availability = _probe_availability()
        segment_margin = {
            point: margin_lookup[(segment, *point)] for point in points
        }
        null_power = _decision_component(
            data,
            segment,
            r0,
            availability,
            calibration,
            points,
            scenario="null",
            n_datasets=n_sim,
        )
        margin_power = _decision_component(
            data,
            segment,
            r0,
            availability,
            calibration,
            points,
            scenario="at_margin",
            n_datasets=n_sim,
            margin_c=segment_margin,
        )
        null_frames.append(null_power)
        margin_frames.append(margin_power)
        if {"tau", "kappa", "ell0"}.issubset(null_power.columns):
            for point in points:
                tau, kappa, ell0 = point
                null_row = null_power.loc[
                    (null_power["tau"] == tau)
                    & (null_power["kappa"] == kappa)
                    & (null_power["ell0"] == ell0)
                ].iloc[0]
                margin_row = margin_power.loc[
                    (margin_power["tau"] == tau)
                    & (margin_power["kappa"] == kappa)
                    & (margin_power["ell0"] == ell0)
                ].iloc[0]
                availability_rows.append(
                    {
                        "segment": segment,
                        "tau": tau,
                        "kappa": kappa,
                        "ell0": ell0,
                        "sufficient": bool(
                            null_row["p_sufficient_lower"] >= POWER_MIN
                            and margin_row["p_sufficient_upper"] <= VALIDITY_MAX
                        ),
                        "adverse_valid": bool(
                            null_row["p_clearly_upper"] <= VALIDITY_MAX
                        ),
                        "power_lower": null_row["p_sufficient_lower"],
                        "validity_upper": margin_row["p_sufficient_upper"],
                        "adverse_upper": null_row["p_clearly_upper"],
                        "power_min": POWER_MIN,
                        "validity_max": VALIDITY_MAX,
                        "d2_q99": null_row["d2_q99"],
                    }
                )
    for segment in segments:
        reported_frames.append(
            _reported_component(
                inputs[segment],
                segment,
                r0,
                _probe_availability(),
                n_datasets=n_sim,
            )
        )

    power = pd.concat([*null_frames, *margin_frames, *reported_frames], ignore_index=True)
    bootstrap_frames = [
        _bootstrap_null_component(
            inputs[segment],
            segment,
            r0,
            _probe_availability(),
            n_datasets=n_sim,
            n_boot_sim=n_boot_sim,
        )
        for segment in segments
    ]
    bootstrap = pd.concat(bootstrap_frames, ignore_index=True)
    if "tc" in segments:
        e2prime_result = _e2prime_component(inputs["tc"], n_datasets=n_sim)
        e2prime = (
            e2prime_result
            if isinstance(e2prime_result, pd.DataFrame)
            else pd.DataFrame([e2prime_result])
        )
    else:
        e2prime = pd.DataFrame(columns=["segment", "r0", "r0_se"])
    summary = pd.DataFrame(
        [
            {
                "status": "completed",
                "n_r0_rows": len(r0),
                "n_power_rows": len(power),
                "n_availability_rows": len(availability_rows),
            }
        ]
    )
    return {
        "r0.tsv": r0,
        "power.tsv": power,
        "margin_calibration.tsv": calibration,
        "availability.tsv": pd.DataFrame(
            availability_rows,
            columns=[
                "segment",
                "tau",
                "kappa",
                "ell0",
                "sufficient",
                "adverse_valid",
                "power_lower",
                "validity_upper",
                "adverse_upper",
                "power_min",
                "validity_max",
                "d2_q99",
            ],
        ),
        "bootstrap_null.tsv": bootstrap,
        "e2prime_r0.tsv": e2prime,
        "summary0d1.tsv": summary,
    }


def _e2prime_component(
    data: dict[str, object], *, n_datasets: int = N_SIM
) -> dict[str, float]:
    """Compute the E2-prime null ratio from simulated bracket-state replicates."""
    values: list[float] = []
    counts = np.asarray(data["design"]["n_target"], dtype=int)
    variance = data["sigma_target"][None, :] ** 2 / counts[:, None]
    for dataset_index in range(n_datasets):
        rng = np.random.default_rng([5, 1, 0, dataset_index, PREREG_SEED])
        draw = simulate_e2prime(
            {"n_target": counts},
            data["mu"],
            data["mu"] * 1.01,
            data["s2_target"],
            rng=rng,
        )
        means: list[np.ndarray] = []
        offset = 0
        for count in counts:
            means.append(draw[offset : offset + count].mean(axis=0))
            offset += count
        values.append(float(e2prime(data["mu"], np.asarray(means), variance)))
    array = np.asarray(values, dtype=float)
    return {
        "segment": "tc",
        "r0": float(array.mean()),
        "r0_se": float(array.std(ddof=0) / np.sqrt(array.size)),
    }


def _evaluate_margin(
    c: float,
    indices: list[int],
    *,
    component: dict[str, object],
    segment: str,
    point_index: int,
    tau: float,
    kappa: float,
    ell0: float,
    r0: pd.DataFrame,
) -> tuple[float, int]:
    """Evaluate one common-random-number margin-bisection ordinate."""
    records: list[dict[str, object]] = []
    for dataset_index in indices:
        rng = np.random.default_rng(
            [3, 0 if segment == "cl" else 1, point_index, dataset_index, PREREG_SEED]
        )
        variance = (
            component["sigma_target"][None, :] ** 2
            / np.asarray(component["design"]["n_target"])[:, None]
        )
        variance += (
            np.exp(2.0 * ell0)
            * component["sigma_source"][None, :] ** 2
            / np.asarray(component["design"]["n_source"])[:, None]
        )
        eta = c * rng.normal(0.0, np.sqrt(variance), size=component["mu"].shape)
        draw = simulate(
            component["design"],
            component["mu"],
            component["s2_source"],
            component["s2_target"],
            tau,
            kappa,
            ell0,
            eta,
            rng=rng,
        )
        selected = next(
            item
            for item in _run_component_dataset(
                "margin",
                design=component["design"],
                draw=draw,
                sigma_source=component["sigma_source"],
                sigma_target=component["sigma_target"],
                estimation_mask=component["estimation_mask"],
                r0_table=r0,
                availability=_probe_availability(),
                segment=segment,
            )
            if item["method"] == "B1" and item["scheme"] == "LOAO"
        )
        records.append(selected)
    summary = run_scenario(records, scenario="margin", segment=segment).iloc[0]
    return float(summary["mean_r_tilde"]), int(summary["n_no_p"])


def full_run() -> int:
    """Run every §5.2 component and write only tables computed by those components."""
    output = DERIVED_DIR / "prereg0d1"
    output.mkdir(parents=True, exist_ok=True)
    run = start_run(
        "prereg0d1",
        {
            "PREREG_SEED": PREREG_SEED,
            "index_scheme": "np.random.default_rng([stream, segment, i, j, PREREG_SEED])",
            "N_SIM": N_SIM,
            "N_R0": N_R0,
            "N_BOOT_SIM": N_BOOT_SIM,
            "N_BOOT": N_BOOT,
        },
    )
    inputs = {
        segment: _segment_inputs(
            segment,
            anchor_set="candidate" if segment == "cl" else "primary",
        )
        for segment in ("cl", "tc")
    }
    frames = _full_run_components(inputs)
    paths = _write_design_and_folds(output)
    for name, frame in frames.items():
        path = output / name
        write_tsv(frame, path)
        paths.append(path)
    for path in paths:
        run.add_output(path)
    run.finish()
    return 0


def main() -> int:
    """Parse the one optional timing flag and run the preregistration script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing-probe", action="store_true")
    args = parser.parse_args()
    if args.timing_probe:
        timing_probe()
        return 0
    if timing_probe() > 24.0:
        return 0
    return full_run()


if __name__ == "__main__":
    raise SystemExit(main())
