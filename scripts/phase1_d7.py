"""Run the synthetic-testable Phase 1 B-family D7 driver.

Inputs
------
Frozen Phase 0d1-style TSV inputs rooted at the required ``--data-root`` argument.

Outputs
-------
``phase1/phase1_summary.tsv`` under the supplied data root.

Design references
-----------------
Phase 0d1 task spec §§4, 7–12 and implementation charter §§2.1, 2.7.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import anndata
import numpy as np
import pandas as pd

from lgi import anchors as anchor_module
from lgi import census, genegroups, pseudobulk, timing
from lgi.b1 import (
    B1Fit,
    DecilePriors,
    borrowed_map,
    bracket_offset,
    decile_priors,
    fit_b1,
    fit_b1g,
    founder_group,
    predict_b0,
    predict_b1,
    predict_b1g,
)
from lgi.endpoint import (
    D7_MARGIN,
    LAMBDA_24,
    N_BOOT,
    V9_MAX,
    Z_CI,
    BootstrapDiscard,
    _bootstrap_resample_status,
    _clade_from_cells,
    e2prime,
    e2prime_category,
    folds,
    hab_position,
    hierarchical_bootstrap,
    hierarchical_bootstrap_vector,
    interpolate_24,
    jackknife,
    phase3_choice,
    r0_inverse,
    r_raw,
    v6_alignment,
    v6_positions,
    v9,
    v_weights,
)
from lgi.errors import DataContractError
from lgi.labels import parse_label_set, serialize_label_set
from lgi.powersim import (
    PREREG_SEED,
    SimulationResult,
    _delete_replicate,
    _fit_coordinates,
    _fold_arrays,
    _run_dataset,
    _score_method,
)
from lgi.provenance import start_run
from lgi.tables import write_tsv

_INPUTS: dict[Path, None] = {}
_OUTPUTS: list[Path] = []
INDEX_SCHEME = "np.random.default_rng([stream, segment, i, j, PREREG_SEED])"


def _register(path: Path) -> Path:
    """Note one file the driver reads, once, in first-seen order, for the run record (§12)."""
    _INPUTS.setdefault(Path(path).resolve(), None)
    return path


def _write(frame: pd.DataFrame, path: Path) -> None:
    """Write one Phase 1 table and note it as an output of the run."""
    write_tsv(frame, path)
    _OUTPUTS.append(path)


def _required_column(table: pd.DataFrame, name: str) -> str:
    """Return ``name`` if ``gene_groups.tsv`` carries it; there is no substitute (§12)."""
    if name not in table:
        raise DataContractError(f"gene_groups.tsv lacks the column {name!r}")
    return name


def _held_status(record: Mapping[str, object]) -> tuple[str, str]:
    """Return the status and reason of an R0-based value, from its D7 record.

    No lattice point or no tested term: ``not_computed``. Out of range with a p*: the
    value is computed and flagged ``out_of_range`` (§4.6, as the tier; D30 = A2). Else
    ``computed``. A status never makes a value a conclusion; only the deciding row's
    category does (§4.5).
    """
    if bool(record.get("no_p", False)):
        return "not_computed", "no_lattice_point"
    if not np.isfinite(float(record.get("r_tilde", np.nan))):
        return "not_computed", str(record.get("reason") or "no_test_term")
    if bool(record.get("out_of_range", False)):
        return "out_of_range", "out_of_range"
    return "computed", ""


def _pair_status(
    states: Mapping[str, tuple[str, str]], methods: tuple[str, str]
) -> tuple[str, str]:
    """Combine two methods' states into their contrast's status and reason."""
    missing = [name for name in methods if states[name][0] == "not_computed"]
    if missing:
        return "not_computed", f"{missing[0]}:{states[missing[0]][1]}"
    if any(states[name][0] == "out_of_range" for name in methods):
        return "out_of_range", "out_of_range"
    return "computed", ""


_CONTRAST_METHODS = {"B0_minus_B1": ("B0", "B1"), "B1g_minus_B1": ("B1", "B1g")}


def _require_status_parity(
    d7_results: pd.DataFrame, bootstrap: pd.DataFrame, contrasts: pd.DataFrame
) -> None:
    """Raise if ``bootstrap.tsv`` or ``contrasts.tsv`` states a segment differently from D7.

    Both tables score the full data again; their status and reason must be the ones the
    ``d7_results`` rows of the same segment, method and scheme imply. The one state they
    add is the bootstrap's own ``bootstrap_discards``, allowed only where D7 has a value.
    """
    states = {
        (str(row["segment"]), str(row["method"]), str(row["scheme"])): _held_status(row)
        for row in d7_results.to_dict("records")
        if str(row["scheme"]) in {"LOAO", "LOCO"}
    }
    for row in bootstrap.to_dict("records"):
        segment = str(row["segment"])
        expected = states[(segment, "B1", "LOAO")]
        found = (str(row["status"]), str(row["reason"]))
        discards = found == ("not_computed", "bootstrap_discards")
        if found != expected and not (discards and expected[0] != "not_computed"):
            raise DataContractError(
                f"bootstrap.tsv states {segment} as {found}, d7_results as {expected}"
            )
    for row in contrasts.to_dict("records"):
        segment, scheme = str(row["segment"]), str(row["scheme"])
        methods = _CONTRAST_METHODS[str(row["statistic"])]
        expected = _pair_status(
            {method: states[(segment, method, scheme)] for method in methods}, methods
        )
        found = (str(row["status"]), str(row["reason"]))
        if found != expected:
            raise DataContractError(
                f"contrasts.tsv states {segment} {scheme} {row['statistic']} as {found}, "
                f"d7_results as {expected}"
            )


def _require_disjoint_labels(config: Mapping[str, object]) -> None:
    """Raise if one replicate label is on both sides: the jackknife could not tell them apart."""
    design = config["design"]
    source = {str(label) for labels in design.get("source_replicates", ()) for label in labels}
    target = {str(label) for labels in design.get("target_replicates", ()) for label in labels}
    if source & target:
        raise DataContractError(f"replicate label {sorted(source & target)[0]!r} is on both sides")


def _input(root: Path, name: str) -> Path:
    """Find one synthetic input at the root or in its standard subdirectory."""
    candidates = (
        root / name,
        root / "expr0c2" / name,
        root / "prereg0d1" / name,
        root / "census0c1" / name,
    )
    for path in candidates:
        if path.is_file():
            return _register(path)
    raise FileNotFoundError(f"Synthetic Phase 1 input is absent: {root / name}")


def _read(root: Path, name: str) -> pd.DataFrame:
    """Read one required TSV with literal empty strings."""
    dtype = (
        {"replicate": str, "stage_a": str, "stage_b": str}
        if name.startswith("pseudobulk_")
        else None
    )
    return pd.read_csv(_input(root, name), sep="\t", keep_default_na=False, dtype=dtype)


def _decision_availability(availability: pd.DataFrame, segment: str) -> pd.DataFrame:
    """Build the Phase 1 decision lattice from the segment's validity bounds."""
    required = {"segment", "validity_upper", "validity_max"}
    if not required.issubset(availability.columns):
        raise DataContractError(
            f"availability is missing columns {sorted(required - set(availability.columns))}"
        )
    result = availability.loc[availability["segment"].astype(str).eq(segment)].copy()
    if result.empty:
        raise DataContractError(f"availability has no rows for segment {segment!r}")
    upper = pd.to_numeric(result["validity_upper"], errors="coerce")
    maximum = pd.to_numeric(result["validity_max"], errors="coerce")
    if (
        not np.isfinite(upper.to_numpy(float)).all()
        or not np.isfinite(maximum.to_numpy(float)).all()
    ):
        raise DataContractError(f"availability validity bounds are not finite for {segment!r}")
    result["sufficient"] = upper <= maximum
    return result


def _flag(values: pd.Series) -> pd.Series:
    """Normalize serialized booleans from a TSV."""

    def normalize(value: object) -> bool:
        """Normalize one serialized boolean."""
        return value if isinstance(value, (bool, np.bool_)) else str(value).lower() == "true"

    if isinstance(values, pd.Series):
        return values.map(normalize)
    return normalize(values)


def _pseudobulk_means(
    frame: pd.DataFrame, units: Sequence[str], genes: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Average replicate pseudobulks within each requested unit."""
    required = {"unit_id", "replicate", *genes}
    if not required.issubset(frame.columns):
        raise DataContractError(
            f"Pseudobulk table is missing columns {sorted(required - set(frame.columns))}"
        )
    rows: list[np.ndarray] = []
    counts: list[int] = []
    for unit in units:
        selected = frame.loc[frame["unit_id"].astype(str).eq(str(unit))]
        if selected.empty:
            raise DataContractError(f"Pseudobulk table has no rows for anchor {unit!r}")
        rows.append(selected[list(genes)].to_numpy(float).mean(axis=0))
        counts.append(int(selected["replicate"].nunique()))
    return np.asarray(rows), np.asarray(counts, dtype=float)


def _lobo_refit(
    *,
    window: object,
    obs_large: pd.DataFrame,
    times: pd.DataFrame,
    spread: pd.DataFrame,
    intervals_cole: pd.DataFrame,
    intervals_large_a: pd.DataFrame,
    exclude_batches: Sequence[str] = (),
    timing_refit: Mapping[str, pd.DataFrame] | None = None,
) -> dict[str, object]:
    """Run the six-step LOBO timing and eligibility refit for one unit-window."""
    if (
        "dataset" not in intervals_cole
        or not intervals_cole["dataset"].astype(str).eq("cole").all()
    ):
        raise DataContractError("LOBO intervals_cole must be labelled dataset=cole")
    if (
        "dataset" not in intervals_large_a
        or not intervals_large_a["dataset"].astype(str).eq("large").all()
    ):
        raise DataContractError("LOBO intervals_large_a must be labelled dataset=large")
    if timing_refit is None:
        band = timing.large_time_band(obs_large, times, exclude_batches=tuple(exclude_batches))
        intervals_large_b = timing.member_intervals(
            obs_large,
            times,
            spread,
            rule="large_band",
            band=band,
        )
    else:
        band = timing_refit["band"]
        intervals_large_b = timing_refit["intervals_large_b"]
    intervals_large = pd.concat([intervals_large_a, intervals_large_b], ignore_index=True)
    eligible_a = census.large_eligibility(
        window, obs_large, intervals_cole, intervals_large, rule="a"
    )
    eligible_b = census.large_eligibility(
        window, obs_large, intervals_cole, intervals_large, rule="b"
    )
    if "obs_id" not in eligible_b or "obs_id" not in eligible_a:
        raise DataContractError("LOBO eligibility must contain obs_id")
    combined = eligible_b.copy()
    combined = combined.rename(
        columns={
            "eligible": "eligible_b",
            "reason": "reason_b",
            "failing_cells": "failing_cells_b",
        }
    )
    a_lookup = eligible_a.set_index(eligible_a["obs_id"].astype(str))
    combined["eligible_a"] = [
        bool(a_lookup.loc[str(obs_id), "eligible"]) for obs_id in combined["obs_id"]
    ]
    if "unit_id" not in combined and hasattr(window, "unit"):
        combined.insert(0, "unit_id", str(window.unit.unit_id))
    if "stage_a" not in combined and hasattr(window, "stage_a"):
        combined.insert(1, "stage_a", str(window.stage_a))
    if not band.empty and {"large_time", "l", "u"}.issubset(band.columns):
        band_lookup = band.set_index(band["large_time"].astype(float))
        times_float = pd.to_numeric(combined["large_time"], errors="coerce")
        combined["band_l"] = [
            float(band_lookup.loc[float(value), "l"]) if np.isfinite(value) else np.nan
            for value in times_float
        ]
        combined["band_u"] = [
            float(band_lookup.loc[float(value), "u"]) if np.isfinite(value) else np.nan
            for value in times_float
        ]
    else:
        combined["band_l"] = np.nan
        combined["band_u"] = np.nan
    excluded = {str(value) for value in exclude_batches}
    test_obs_ids = tuple(
        str(value) for value in combined.loc[combined["eligible_b"].astype(bool), "obs_id"]
    )
    train_obs_ids = tuple(
        str(value)
        for value in combined.loc[
            combined["eligible_b"].astype(bool) & ~combined["batch"].astype(str).isin(excluded),
            "obs_id",
        ]
    )
    return {
        "band": band,
        "intervals_large_b": intervals_large_b,
        "intervals_large": intervals_large,
        "eligibility": combined,
        "test_obs_ids": test_obs_ids,
        "train_obs_ids": train_obs_ids,
    }


def _lobo_refit_draws(
    root: Path,
    config: dict[str, object],
    *,
    exclude_batches: Sequence[str] | None = None,
) -> dict[str, tuple[dict[str, object], SimulationResult]]:
    """Build one refitted Large draw and design for each held-out LOBO batch."""
    required = (
        root / "anchors" / "observations_cole.tsv",
        root / "anchors" / "observations_large.tsv",
        root / "ontology" / "sulston_cells.tsv",
        root / "timing" / "cshaper_spread.tsv",
        root / "timing" / "intervals_cole.tsv",
        root / "timing" / "intervals_large_a.tsv",
        root / "h5ad" / "large.h5ad",
        root / "h5ad" / "cole.h5ad",
        root / "h5ad" / "tintori.h5ad",
    )
    missing = next((path for path in required if not path.is_file()), None)
    if missing is not None:
        raise DataContractError(f"LOBO refit input is missing: {missing}")
    for path in required:
        _register(path)

    def read_observations(path: Path) -> pd.DataFrame:
        """Read and close one backed AnnData observation table."""
        adata = anndata.read_h5ad(path, backed="r")
        try:
            return anchor_module.observations(adata.obs.copy())
        finally:
            adata.file.close()

    obs_cole = read_observations(required[7])
    obs_large = read_observations(required[6])
    obs_tintori = read_observations(required[8])
    times = timing.read_lineage_times(required[2])
    spread = pd.read_csv(required[3], sep="\t", keep_default_na=False)
    intervals_cole = pd.read_csv(required[4], sep="\t", keep_default_na=False)
    intervals_large_a = pd.read_csv(required[5], sep="\t", keep_default_na=False)
    units = anchor_module.build_units(obs_cole, obs_large)
    windows = census.unit_windows(units, obs_cole, obs_large, "cole", "large")
    window_rows: dict[tuple[str, str], tuple[object, dict[str, object]]] = {}
    refit_exclusions = (
        None if exclude_batches is None else tuple(str(value) for value in exclude_batches)
    )
    base_band = timing.large_time_band(obs_large, times, exclude_batches=())
    base_intervals_b = timing.member_intervals(
        obs_large, times, spread, rule="large_band", band=base_band
    )
    intervals_large = pd.concat([intervals_large_a, base_intervals_b], ignore_index=True)
    for window in windows:
        row = census.check_unit_window(
            window,
            obs_cole,
            obs_large,
            intervals_cole,
            intervals_large,
            obs_tintori=obs_tintori,
        )
        row.update(
            {
                "unit_id": window.unit.unit_id,
                "stage_a": window.stage_a,
                "stage_b": window.stage_b,
                "cells": serialize_label_set(window.unit.cells),
            }
        )
        window_rows[(str(window.unit.unit_id), str(window.stage_a))] = (window, row)
    anchors = config["design"]["anchors"]
    result: dict[str, tuple[dict[str, object], SimulationResult]] = {}
    target_cache: dict[tuple[str, ...], tuple[list[np.ndarray], list[list[str]], list[int]]] = {}
    large_adata = anndata.read_h5ad(required[6], backed="r")
    try:
        gene_positions = large_adata.var_names.get_indexer([str(gene) for gene in config["genes"]])
        if (gene_positions < 0).any():
            raise DataContractError("Large AnnData is missing Phase 1 genes")
        for fold in folds("LOBO", anchors, segment="cl"):
            held_out = (str(fold.held_out_batch),) if refit_exclusions is None else refit_exclusions
            band = timing.large_time_band(obs_large, times, exclude_batches=held_out)
            intervals_large_b = timing.member_intervals(
                obs_large,
                times,
                spread,
                rule="large_band",
                band=band,
            )
            timing_refit = {"band": band, "intervals_large_b": intervals_large_b}
            cached = target_cache.get(held_out)
            if cached is None:
                target_arrays = []
                target_labels = []
                kept_positions = []
                for position, row in enumerate(anchors.itertuples(index=False)):
                    window, window_row = window_rows[(str(row.unit_id), str(row.stage))]
                    refit = _lobo_refit(
                        window=window,
                        obs_large=obs_large,
                        times=times,
                        spread=spread,
                        intervals_cole=intervals_cole,
                        intervals_large_a=intervals_large_a,
                        exclude_batches=held_out,
                        timing_refit=timing_refit,
                    )
                    metadata, values = pseudobulk.replicate_pseudobulks(
                        window_row,
                        "b",
                        obs_large,
                        large_adata,
                        eligibility=refit["eligibility"],
                    )
                    if metadata.empty:
                        continue
                    kept_positions.append(position)
                    target_arrays.append(values[:, gene_positions])
                    target_labels.append(metadata["replicate"].astype(str).tolist())
                target_cache[held_out] = (target_arrays, target_labels, kept_positions)
            else:
                target_arrays, target_labels, kept_positions = cached
            if not target_arrays:
                result[str(fold.held_out_batch)] = (
                    {**config["design"], "anchors": anchors.iloc[[]].copy()},
                    SimulationResult(
                        [],
                        [],
                        np.empty((0, len(config["genes"]))),
                        np.empty((0, len(config["genes"]))),
                        np.empty((0, len(config["genes"]))),
                        np.zeros(len(config["genes"])),
                        np.ones(len(config["genes"])),
                    ),
                )
                continue
            design = dict(config["design"])
            design["anchors"] = anchors.iloc[kept_positions].copy().reset_index(drop=True)
            design["anchors"]["batch"] = [
                "|".join(dict.fromkeys(labels)) for labels in target_labels
            ]
            design["source_replicates"] = [
                config["design"]["source_replicates"][index] for index in kept_positions
            ]
            design["n_source"] = [config["design"]["n_source"][index] for index in kept_positions]
            design["n_target"] = [len(values) for values in target_arrays]
            design["target_replicates"] = target_labels
            source_arrays = [config["source_arrays"][index] for index in kept_positions]
            source_means = np.asarray([values.mean(axis=0) for values in source_arrays])
            target_means = np.asarray([values.mean(axis=0) for values in target_arrays])
            draw = SimulationResult(
                source_arrays,
                target_arrays,
                source_means,
                target_means,
                target_means,
                np.zeros(len(config["genes"])),
                np.ones(len(config["genes"])),
            )
            result[str(fold.held_out_batch)] = (design, draw)
    finally:
        large_adata.file.close()
    return result


def _rebuild_lobo_eligibility(derived_dir: Path) -> pd.DataFrame:
    """Rebuild the frozen Cole--Large eligibility table through LOBO steps 1--5."""
    anchors_dir = derived_dir / "anchors"
    timing_dir = derived_dir / "timing"
    required = (
        anchors_dir / "observations_cole.tsv",
        anchors_dir / "observations_large.tsv",
        derived_dir / "ontology" / "sulston_cells.tsv",
        timing_dir / "cshaper_spread.tsv",
        timing_dir / "intervals_cole.tsv",
        timing_dir / "intervals_large_a.tsv",
    )
    missing = next((path for path in required if not path.is_file()), None)
    if missing is not None:
        raise DataContractError(f"LOBO eligibility input is missing: {missing}")
    for path in required:
        _register(path)
    obs_cole = pd.read_csv(required[0], sep="\t", keep_default_na=False)
    obs_large = pd.read_csv(required[1], sep="\t", keep_default_na=False)
    obs_large["large_time"] = pd.to_numeric(obs_large["large_time"], errors="coerce")
    times = timing.read_lineage_times(required[2])
    spread = pd.read_csv(required[3], sep="\t", keep_default_na=False)
    intervals_cole = pd.read_csv(required[4], sep="\t", keep_default_na=False)
    intervals_large_a = pd.read_csv(required[5], sep="\t", keep_default_na=False)
    band = timing.large_time_band(obs_large, times, exclude_batches=())
    intervals_large_b = timing.member_intervals(
        obs_large, times, spread, rule="large_band", band=band
    )
    intervals_large = pd.concat([intervals_large_a, intervals_large_b], ignore_index=True)
    units = anchor_module.build_units(obs_cole, obs_large)
    windows = census.unit_windows(units, obs_cole, obs_large, "cole", "large")
    rows: list[pd.DataFrame] = []
    band_index = band.set_index("large_time")[["l", "u"]]
    for window in windows:
        eligible_a = census.large_eligibility(
            window, obs_large, intervals_cole, intervals_large, rule="a"
        )
        eligible_b = census.large_eligibility(
            window, obs_large, intervals_cole, intervals_large, rule="b"
        )
        result = eligible_b[
            ["obs_id", "batch", "large_time", "label_set", "eligible", "reason", "failing_cells"]
        ].copy()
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
        result["band_l"] = [band_index.loc[float(value), "l"] for value in result["large_time"]]
        result["band_u"] = [band_index.loc[float(value), "u"] for value in result["large_time"]]
        result.insert(0, "stage_a", str(window.stage_a))
        result.insert(0, "unit_id", str(window.unit.unit_id))
        rows.append(
            result[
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
        )
    if not rows:
        raise DataContractError("LOBO rebuild found no Cole--Large unit-windows")
    return pd.concat(rows, ignore_index=True).sort_values(
        ["unit_id", "stage_a", "obs_id"], kind="stable", ignore_index=True
    )


def _window_rows(frame: pd.DataFrame, unit: str, stage_a: str, stage_b: str) -> pd.DataFrame:
    """Select one window's pseudobulk rows by its full key (unit_id, stage_a, stage_b)."""
    missing = {"unit_id", "stage_a", "stage_b"} - set(frame.columns)
    if missing:
        raise DataContractError(f"Pseudobulk table is missing key columns {sorted(missing)}")
    return frame.loc[
        frame["unit_id"].astype(str).eq(unit)
        & frame["stage_a"].astype(str).eq(stage_a)
        & frame["stage_b"].astype(str).eq(stage_b)
    ]


def _observed_segment(root: Path, segment: str, anchor_set: str | None = None) -> dict[str, object]:
    """Load one synthetic or frozen segment into the common D7 runner design.

    ``anchor_set`` picks cl's tier: ``candidate`` (D7's, the default) or
    ``with_sensitivity`` (§4.6's reported tier). Its windows and its ``sigma`` go
    together. tc has the ``primary`` tier only.
    """
    anchors = _read(root, "anchor_sets.tsv")
    groups = _read(root, "gene_groups.tsv")
    ceiling = _read(root, "noise_ceiling.tsv")
    if segment == "cl":
        anchor_set = anchor_set or "candidate"
        if anchor_set not in {"candidate", "with_sensitivity"}:
            raise DataContractError(f"Unknown cl anchor set {anchor_set!r}")
        flag = f"in_cl_{anchor_set}"
        source_name, target_name = "pseudobulk_cl_cole.tsv", "pseudobulk_cl_large.tsv"
        source_dataset, target_dataset = "cole", "large"
        group_column = "group_cl"
    elif segment == "tc":
        if anchor_set not in (None, "primary"):
            raise DataContractError(f"Unknown tc anchor set {anchor_set!r}")
        flag = "in_tc_primary"
        source_name, target_name = "pseudobulk_tc_tintori.tsv", "pseudobulk_tc_cole.tsv"
        source_dataset, target_dataset, anchor_set = "tintori", "cole", "primary"
        group_column = "group_tc"
    else:
        raise DataContractError(f"Unknown Phase 1 segment {segment!r}")
    anchor_rows = anchors.loc[
        anchors["segment"].astype(str).eq(segment) & _flag(anchors[flag])
    ].copy()
    if anchor_rows.empty:
        raise DataContractError(f"No {segment} {anchor_set} anchors")
    source = _read(root, source_name)
    target = _read(root, target_name)
    genes = [
        str(value)
        for value in groups.loc[_flag(groups[f"in_{segment}"]), "wbgene"]
        if str(value) in source.columns and str(value) in target.columns
    ]
    if not genes:
        raise DataContractError(f"No common {segment} genes")
    units = anchor_rows["unit_id"].astype(str).tolist()
    windows = list(
        zip(
            units,
            anchor_rows["stage_a"].astype(str),
            anchor_rows["stage_b"].astype(str),
            strict=True,
        )
    )
    source_arrays: list[np.ndarray] = []
    target_arrays: list[np.ndarray] = []
    source_labels: list[list[str]] = []
    target_labels: list[list[str]] = []
    for unit, stage_a, stage_b in windows:
        source_rows = _window_rows(source, unit, stage_a, stage_b)
        target_rows = _window_rows(target, unit, stage_a, stage_b)
        if source_rows.empty or target_rows.empty:
            raise DataContractError(f"Missing pseudobulk rows for {segment}/{unit}")
        source_arrays.append(source_rows[genes].to_numpy(float))
        target_arrays.append(target_rows[genes].to_numpy(float))
        source_labels.append(source_rows["replicate"].astype(str).tolist())
        target_labels.append(target_rows["replicate"].astype(str).tolist())
    source_means = np.asarray([array.mean(axis=0) for array in source_arrays])
    target_means = np.asarray([array.mean(axis=0) for array in target_arrays])
    source_variance = np.asarray([array.var(axis=0, ddof=1) for array in source_arrays])
    target_variance = np.asarray([array.var(axis=0, ddof=1) for array in target_arrays])
    ceiling_key = ceiling["anchor_set"].astype(str).eq(anchor_set)
    sigma_source = (
        ceiling.loc[
            ceiling["segment"].astype(str).eq(segment)
            & ceiling["dataset"].astype(str).eq(source_dataset)
            & ceiling_key
            & ceiling["wbgene"].astype(str).isin(genes)
        ]
        .set_index("wbgene")
        .reindex(genes)["sigma"]
        .to_numpy(float)
    )
    sigma_target = (
        ceiling.loc[
            ceiling["segment"].astype(str).eq(segment)
            & ceiling["dataset"].astype(str).eq(target_dataset)
            & ceiling_key
            & ceiling["wbgene"].astype(str).isin(genes)
        ]
        .set_index("wbgene")
        .reindex(genes)["sigma"]
        .to_numpy(float)
    )
    if not np.isfinite(sigma_source).all() or not np.isfinite(sigma_target).all():
        raise DataContractError(f"Frozen sigma is incomplete for {segment}")
    gene_index = groups.set_index("wbgene").reindex(genes)
    estimation_mask = gene_index[group_column].astype(str).eq("estimation").to_numpy()
    expressed_column = _required_column(gene_index, f"expressed_{segment}")
    evaluation_mask = (
        gene_index[_required_column(gene_index, "eval_reason")].astype(str).str.contains("held_out")
        & _flag(gene_index[expressed_column])
    ).to_numpy()
    if not evaluation_mask.any():
        raise DataContractError(f"No held-out evaluation genes for {segment}")

    unitwin_name = "unitwin_cole_large.tsv" if segment == "cl" else "unitwin_tintori_cole.tsv"
    unitwin = _read(root, unitwin_name)
    key_columns = ["unit_id", "stage_a", "stage_b"]
    missing_columns = [column for column in [*key_columns, "cells"] if column not in unitwin]
    if missing_columns:
        raise DataContractError(f"{unitwin_name} is missing columns {sorted(missing_columns)}")
    for frame in (anchor_rows, unitwin):
        for column in key_columns:
            frame[column] = frame[column].astype(str)
    selected_unitwin = unitwin.loc[:, [*key_columns, "cells"]].copy()
    selected_unitwin = selected_unitwin.loc[
        selected_unitwin.set_index(key_columns).index.isin(anchor_rows.set_index(key_columns).index)
    ]
    if selected_unitwin.duplicated(key_columns).any():
        repeated = (
            selected_unitwin.loc[selected_unitwin.duplicated(key_columns, keep=False), key_columns]
            .astype(str)
            .agg("/".join, axis=1)
        )
        raise DataContractError(f"{unitwin_name} has repeated unit-window key {repeated.iloc[0]!r}")
    try:
        anchor_rows = anchor_rows.merge(
            selected_unitwin,
            on=key_columns,
            how="left",
            validate="one_to_one",
            indicator=True,
        )
    except (KeyError, pd.errors.MergeError, ValueError) as error:
        raise DataContractError(f"{unitwin_name} cannot join anchor unit-window keys") from error
    missing = anchor_rows.loc[anchor_rows["_merge"].ne("both"), key_columns]
    if not missing.empty:
        key = "/".join(str(value) for value in missing.iloc[0])
        raise DataContractError(f"{unitwin_name} has no cells row for {key}")
    anchor_rows = anchor_rows.drop(columns="_merge")
    anchor_rows["cells"] = anchor_rows["cells"].astype(str)
    if anchor_rows["cells"].eq("").any():
        key = "/".join(
            str(value)
            for value in anchor_rows.loc[anchor_rows["cells"].eq(""), key_columns].iloc[0]
        )
        raise DataContractError(f"{unitwin_name} has no cells for {key}")
    clades = [_clade_from_cells(value, segment=segment) for value in anchor_rows["cells"]]
    groups_by_window = [founder_group(str(value).split("|")[0]) for value in anchor_rows["cells"]]
    anchor_rows["clade"] = clades
    anchor_rows["group"] = groups_by_window
    anchor_rows["stage"] = anchor_rows["stage_a"].astype(str)
    anchor_rows["batch"] = ["|".join(dict.fromkeys(labels)) for labels in target_labels]
    design = {
        "anchors": anchor_rows[["unit_id", "cells", "clade", "group", "stage", "batch"]].copy(),
        "n_source": [len(values) for values in source_arrays],
        "n_target": [len(values) for values in target_arrays],
        "source_replicates": source_labels,
        "target_replicates": target_labels,
        "evaluation_mask": evaluation_mask,
    }
    draw = SimulationResult(
        source_arrays,
        target_arrays,
        source_means,
        target_means,
        target_means,
        np.zeros(len(genes), dtype=float),
        np.ones(len(genes), dtype=float),
    )
    return {
        "segment": segment,
        "anchor_set": anchor_set,
        "design": design,
        "draw": draw,
        "mu": source_means,
        "source_arrays": source_arrays,
        "target_arrays": target_arrays,
        "sigma_source": sigma_source,
        "sigma_target": sigma_target,
        "estimation_mask": estimation_mask,
        "evaluation_mask": evaluation_mask,
        "genes": genes,
        "anchors": anchor_rows,
        "source_variance": source_variance,
        "target_variance": target_variance,
    }


def _e2prime_states(root: Path, genes: Sequence[str]) -> dict[str, np.ndarray]:
    """Build the U0073 Ea bracket states and their embryo labels from the AnnData inputs."""
    unitwin = _read(root, "unitwin_tintori_cole.tsv")
    bracket = _read(root, "tintori_bracket.tsv")
    selected = bracket.loc[bracket["interpolation_check_unit"].map(_flag).astype(bool)]
    if len(selected) != 1 or str(selected.iloc[0]["tintori_label"]) != "Ea":
        raise DataContractError("E2-prime needs one U0073 Ea interpolation row")
    ea = unitwin.loc[
        unitwin["unit_id"].astype(str).eq("U0073")
        & unitwin["stage_b"].astype(str).isin({"15", "28"})
    ].copy()
    rows = {stage: ea.loc[ea["stage_b"].astype(str).eq(stage)] for stage in ("15", "28")}
    if any(len(frame) != 1 for frame in rows.values()):
        raise DataContractError("E2-prime needs one U0073 Cole row at each bracket stage")
    required = {"h5ad/cole.h5ad", "h5ad/tintori.h5ad"}
    paths = {name: _input(root, name) for name in required}
    cole_adata = anndata.read_h5ad(paths["h5ad/cole.h5ad"], backed="r")
    tintori_adata = anndata.read_h5ad(paths["h5ad/tintori.h5ad"], backed="r")
    try:
        cole_obs = anchor_module.observations(cole_adata.obs.copy())
        tintori_obs = anchor_module.observations(tintori_adata.obs.copy())
        position = cole_adata.var_names.get_indexer([str(gene) for gene in genes])
        if (position < 0).any():
            raise DataContractError("Cole AnnData is missing E2-prime genes")
        tintori_position = tintori_adata.var_names.get_indexer([str(gene) for gene in genes])
        if (tintori_position < 0).any():
            raise DataContractError("Tintori AnnData is missing E2-prime genes")
        states: dict[str, np.ndarray] = {}
        for stage, frame in rows.items():
            metadata, values = pseudobulk.replicate_pseudobulks(
                frame.iloc[0].to_dict(), "b", cole_obs, cole_adata
            )
            expected = int(selected.iloc[0][f"n_complete_cole{stage}"])
            if len(metadata) != expected:
                raise DataContractError(
                    f"U0073 Cole {stage} complete count is {len(metadata)}, expected {expected}"
                )
            states[f"cole{stage}"] = values[:, position]
            states[f"cole{stage}_labels"] = metadata["replicate"].astype(str).to_numpy()
        metadata, values = pseudobulk.replicate_pseudobulks(
            rows["15"].iloc[0].to_dict(), "a", tintori_obs, tintori_adata
        )
        expected = int(rows["15"].iloc[0]["p3_n_complete_a"])
        if len(metadata) != expected:
            raise DataContractError(
                f"U0073 Tintori complete count is {len(metadata)}, expected {expected}"
            )
        states["tintori"] = values[:, tintori_position]
        states["tintori_labels"] = metadata["replicate"].astype(str).to_numpy()
        return states
    finally:
        cole_adata.file.close()
        tintori_adata.file.close()


def _bootstrap_index_table(config: dict[str, object], segment: str) -> pd.DataFrame:
    """Draw and serialize stream-101 paired hierarchical-bootstrap indices."""
    rng = np.random.default_rng([101, 0 if segment == "cl" else 1, 0, 0, PREREG_SEED])
    labels = {
        side: list(
            dict.fromkeys(
                str(label) for row in config["design"][f"{side}_replicates"] for label in row
            )
        )
        for side in ("source", "target")
    }
    rows: list[dict[str, object]] = []
    for draw in range(N_BOOT):
        source_indices = rng.integers(0, len(labels["source"]), size=len(labels["source"]))
        target_indices = rng.integers(0, len(labels["target"]), size=len(labels["target"]))
        rows.append(
            {
                "segment": segment,
                "draw": draw,
                "source_indices": "|".join(str(value) for value in source_indices),
                "target_indices": "|".join(str(value) for value in target_indices),
            }
        )
    return pd.DataFrame(rows)


def _bootstrap_summary(
    config: dict[str, object],
    r0: pd.DataFrame,
    availability: pd.DataFrame,
    segment: str,
    *,
    index_table: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Report a computed hierarchical-bootstrap interval for the observed B1 statistic."""
    if "segment" in availability.columns:
        availability = availability.loc[availability["segment"].astype(str).eq(segment)].copy()
    units = config["design"]["anchors"]["unit_id"].astype(str).tolist()
    source = {
        unit: {str(label): values[index : index + 1] for index, label in enumerate(labels)}
        for unit, values, labels in zip(
            units, config["source_arrays"], config["design"]["source_replicates"], strict=True
        )
    }
    target = {
        unit: {str(label): values[index : index + 1] for index, label in enumerate(labels)}
        for unit, values, labels in zip(
            units, config["target_arrays"], config["design"]["target_replicates"], strict=True
        )
    }
    if index_table is None:
        index_table = _bootstrap_index_table(config, segment)
    matrix = {
        side: [
            [int(value) for value in str(row[f"{side}_indices"]).split("|") if value]
            for _, row in index_table.sort_values("draw").iterrows()
        ]
        for side in ("source", "target")
    }
    full_records = _run_dataset(
        config["design"],
        config["draw"],
        config["sigma_source"],
        config["sigma_target"],
        config["estimation_mask"],
        r0,
        availability,
        segment,
        schemes=("LOAO",),
    )
    full_record = next(
        record for record in full_records if record["method"] == "B1" and record["scheme"] == "LOAO"
    )
    status, reason = _held_status(full_record)
    if status == "not_computed":
        return pd.DataFrame(
            [
                {
                    "segment": segment,
                    "statistic": "B1_LOAO_R_tilde",
                    "lo": np.nan,
                    "hi": np.nan,
                    "discarded": 0,
                    "n_boot": N_BOOT,
                    "computed": False,
                    "status": status,
                    "reason": reason,
                }
            ]
        )
    full_r0 = float(full_record["r0"])

    def statistic(
        source_draw: dict[str, tuple[list[str], np.ndarray]],
        target_draw: dict[str, tuple[list[str], np.ndarray]],
    ) -> float:
        paired_units, discard = _bootstrap_resample_status(
            "LOAO", config["design"]["anchors"], source_draw, target_draw, segment=segment
        )
        if discard:
            raise BootstrapDiscard("bootstrap left fewer than four paired LOAO windows")
        design = dict(config["design"])
        positions = [units.index(unit) for unit in paired_units]
        source_arrays = [source_draw[unit][1] for unit in paired_units]
        target_arrays = [target_draw[unit][1] for unit in paired_units]
        design["anchors"] = design["anchors"].iloc[positions].reset_index(drop=True)
        design["n_source"] = [array.shape[0] for array in source_arrays]
        design["n_target"] = [array.shape[0] for array in target_arrays]
        design["source_replicates"] = [source_draw[unit][0] for unit in paired_units]
        design["target_replicates"] = [target_draw[unit][0] for unit in paired_units]
        draw = SimulationResult(
            source_arrays,
            target_arrays,
            np.asarray([array.mean(axis=0) for array in source_arrays]),
            np.asarray([array.mean(axis=0) for array in target_arrays]),
            np.asarray([array.mean(axis=0) for array in target_arrays]),
            np.zeros(len(config["genes"])),
            np.ones(len(config["genes"])),
        )
        value = _score_method(
            draw,
            design,
            segment,
            "LOAO",
            "B1",
            config["sigma_source"],
            config["sigma_target"],
            config["estimation_mask"],
            full_r0,
        )
        if not np.isfinite(value):
            raise BootstrapDiscard("bootstrap B1 statistic has no tested term")
        return float(value)

    result = hierarchical_bootstrap(
        source,
        target,
        statistic,
        rng=np.random.default_rng([101, 0 if segment == "cl" else 1, 0, 0, PREREG_SEED]),
        n_boot=N_BOOT,
        index_matrix=matrix,
        min_train_windows=4,
    )
    return pd.DataFrame(
        [
            {
                "segment": segment,
                "statistic": "B1_LOAO_R_tilde",
                "lo": result.lo,
                "hi": result.hi,
                "discarded": result.discarded,
                "n_boot": result.n_boot,
                "computed": bool(result.computed),
                "status": status if result.computed else "not_computed",
                "reason": reason if result.computed else "bootstrap_discards",
            }
        ]
    )


def _e2prime_phase1(
    root: Path, config: dict[str, object], e2prime_r0: pd.DataFrame
) -> dict[str, object]:
    """Compute the Phase 1 Ea interpolation statistic and its §4.4 jackknife."""
    r0_rows = e2prime_r0.loc[e2prime_r0["segment"].astype(str).eq("tc")]
    if "r0" not in r0_rows or len(r0_rows) != 1:
        raise DataContractError("e2prime_r0.tsv needs exactly one tc R0 row")
    r0_value = float(r0_rows.iloc[0]["r0"])
    if not np.isfinite(r0_value) or r0_value <= 0:
        raise DataContractError("e2prime_r0.tsv has an invalid tc R0")
    states = _e2prime_states(root, config["genes"])
    arrays = {key: np.asarray(states[key], dtype=float) for key in ("cole15", "cole28", "tintori")}
    labels = {
        key: [str(label) for label in states[f"{key}_labels"]]
        for key in ("cole15", "cole28", "tintori")
    }
    primary = {
        side: sorted(
            {str(label) for row in config["design"][f"{side}_replicates"] for label in row}
        )
        for side in ("source", "target")
    }
    overlap = sorted(
        (set(labels["tintori"]) & set(primary["source"]))
        | ((set(labels["cole15"]) | set(labels["cole28"])) & set(primary["target"]))
    )
    if overlap:
        raise DataContractError(f"E2-prime Ea embryos are also tc primary replicates: {overlap}")

    def fit_primary(draw: SimulationResult):
        """Refit B1_tc on one primary-window deletion state."""
        return fit_b1(
            draw.source_means,
            draw.target_means,
            config["estimation_mask"],
            config["sigma_source"],
            config["sigma_target"],
            np.asarray([array.shape[0] for array in draw.source_replicates]),
            np.asarray([array.shape[0] for array in draw.target_replicates]),
        )

    def score(left: Mapping[str, np.ndarray], current_fit: object) -> float:
        interpolation = interpolate_24(
            left["cole15"].mean(axis=0), left["cole28"].mean(axis=0), lambda_24=LAMBDA_24
        )
        predicted = predict_b1(current_fit, left["tintori"].mean(axis=0, keepdims=True))[0]
        variance = config["sigma_target"] ** 2 * (
            (1.0 - LAMBDA_24) ** 2 / left["cole15"].shape[0]
            + LAMBDA_24**2 / left["cole28"].shape[0]
        )
        variance += (
            np.exp(2.0 * current_fit.ell_star)
            * config["sigma_source"] ** 2
            / left["tintori"].shape[0]
        )
        mask = np.asarray(config["evaluation_mask"], dtype=bool)
        return float(e2prime(interpolation[mask], predicted[mask], variance[mask]))

    fit = fit_primary(config["draw"])
    value = score(arrays, fit)
    deleted: dict[str, float] = {}
    clusters: dict[str, list[str]] = {"tintori": [], "cole": []}
    ea_embryos = {
        "tintori": list(dict.fromkeys(labels["tintori"])),
        "cole": list(dict.fromkeys(labels["cole15"] + labels["cole28"])),
    }
    for dataset, embryos in ea_embryos.items():
        keys = ("tintori",) if dataset == "tintori" else ("cole15", "cole28")
        for embryo in embryos:
            left = dict(arrays)
            for key in keys:
                keep = np.asarray([label != embryo for label in labels[key]], dtype=bool)
                if not keep.any():
                    raise DataContractError(f"E2-prime deletion of {embryo} empties {key}")
                left[key] = arrays[key][keep]
            name = f"ea_{dataset}:{embryo}"
            deleted[name] = score(left, fit)
            clusters[dataset].append(name)
    for side, dataset in (("source", "tintori"), ("target", "cole")):
        for label in primary[side]:
            deleted_draw = _delete_replicate(config["draw"], config["design"], side, label)
            name = f"primary_{dataset}:{label}"
            deleted[name] = score(arrays, fit_primary(deleted_draw))
            clusters[dataset].append(name)
    jk = jackknife(value, deleted, clusters["tintori"], clusters["cole"])
    lo, hi = jk.lo / r0_value, jk.hi / r0_value
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return {
            "segment": "tc",
            "r_e2prime": value,
            "status": "not_computed",
            "r0": r0_value,
            "r_tilde": value / r0_value,
            "jackknife_se": np.nan,
            "jackknife_lo": np.nan,
            "jackknife_hi": np.nan,
            "category": "",
        }
    return {
        "segment": "tc",
        "r_e2prime": value,
        "status": "computed",
        "r0": r0_value,
        "r_tilde": value / r0_value,
        "jackknife_se": jk.se / r0_value,
        "jackknife_lo": lo,
        "jackknife_hi": hi,
        "category": e2prime_category(lo, hi),
    }


def _progress_axes(root: Path, config: dict[str, object], segment: str) -> dict[str, list[float]]:
    """Return widened timing midpoints for the segment's anchor windows."""
    dataset = "cole" if segment == "cl" else "tintori"
    intervals = pd.read_csv(
        _input(root, f"timing/intervals_{dataset}.tsv"), sep="\t", keep_default_na=False
    )
    required = {"stage_nominal", "cell", "time_lo", "time_hi"}
    if not required.issubset(intervals.columns):
        raise DataContractError(
            f"{dataset} intervals are missing columns {sorted(required - set(intervals.columns))}"
        )
    result: dict[str, list[float]] = {}
    for row in config["anchors"].itertuples(index=False):
        cells = {cell for cell in str(row.cells).split("|") if cell}
        selected = intervals.loc[
            intervals["stage_nominal"].astype(str).eq(str(row.stage))
            & intervals["cell"].astype(str).isin(cells)
        ]
        lo = pd.to_numeric(selected["time_lo"], errors="coerce")
        hi = pd.to_numeric(selected["time_hi"], errors="coerce")
        finite = np.isfinite(lo.to_numpy(float)) & np.isfinite(hi.to_numpy(float))
        if not finite.any():
            result[str(row.unit_id)] = []
        else:
            result[str(row.unit_id)] = [
                float(np.mean((lo.to_numpy(float)[finite] + hi.to_numpy(float)[finite]) / 2.0))
            ]
    return result


def _complete_embryo_ids(obs: pd.DataFrame, stage: str, cells: str) -> list[str]:
    """Return embryos complete for one bracket state under the frozen census rule."""
    target = parse_label_set(cells)
    result: list[str] = []
    selected = obs.loc[obs["stage_nominal"].astype(str).eq(str(stage))]
    for embryo, frame in selected.groupby("embryo_id", sort=True):
        intersecting = frame.loc[
            frame["label_set"].map(lambda value: bool(parse_label_set(value) & target))
        ]
        if intersecting.empty:
            continue
        union = frozenset().union(*(parse_label_set(value) for value in intersecting["label_set"]))
        cells_per_library = pd.to_numeric(intersecting["cells_per_library"], errors="coerce")
        if union == target and cells_per_library.sum() == len(target):
            result.append(str(embryo))
    return result


# Spec §10 line 704: Tintori's AB labels were assigned with these genes (0c2 §4.3), so
# they are dropped from every tc AB computation of §8.
AB_LABEL_GENES = ("hlh-27", "ref-1", "tbx-38")
HAB_UNITS = ("U0008", "U0028")


def _ab_label_wbgenes(groups: pd.DataFrame) -> set[str]:
    """Return the WBGene IDs of the three AB-label genes, one per public name."""
    names = groups["public_name"].astype(str)
    found: set[str] = set()
    for name in AB_LABEL_GENES:
        ids = groups.loc[names.eq(name), "wbgene"].astype(str).unique().tolist()
        if len(ids) != 1:
            raise DataContractError(f"AB-label gene {name!r} has WBGene IDs {ids}")
        found.add(ids[0])
    return found


def _hab_phase1(
    root: Path,
    config: dict[str, object],
    groups: pd.DataFrame,
    bracket: tuple[
        list[tuple[str, str, str]],
        dict[str, tuple[list[str], np.ndarray]],
        dict[str, tuple[list[str], np.ndarray]],
    ],
    bracket_genes: Sequence[str],
) -> pd.DataFrame:
    """Compute H-AB's positions and §4.4 jackknife for the two complete AB units (§8.4)."""
    rows, cole_states, tintori_units = bracket
    genes = [str(gene) for gene in config["genes"]]
    positions = pd.Index([str(gene) for gene in bracket_genes]).get_indexer(genes)
    if (positions < 0).any():
        raise DataContractError("H-AB bracket inputs are missing tc genes")
    ab_genes = _ab_label_wbgenes(groups)
    in_cl = _flag(groups.drop_duplicates("wbgene").set_index("wbgene")["in_cl"].reindex(genes))
    mask = (
        np.asarray(config["evaluation_mask"], dtype=bool)
        & in_cl.to_numpy(dtype=bool)
        & ~np.isin(genes, sorted(ab_genes))
    )
    if not mask.any():
        raise DataContractError("H-AB has no evaluation gene left")
    primary = {
        side: list(
            dict.fromkeys(
                str(label) for row in config["design"][f"{side}_replicates"] for label in row
            )
        )
        for side in ("source", "target")
    }

    def fit_primary(draw: SimulationResult):
        """Refit B1_tc on one primary-window deletion state."""
        return fit_b1(
            draw.source_means,
            draw.target_means,
            config["estimation_mask"],
            config["sigma_source"],
            config["sigma_target"],
            np.asarray([array.shape[0] for array in draw.source_replicates]),
            np.asarray([array.shape[0] for array in draw.target_replicates]),
        )

    fit = fit_primary(config["draw"])
    primary_fits = {
        f"primary_{dataset}:{label}": fit_primary(
            _delete_replicate(config["draw"], config["design"], side, label)
        )
        for side, dataset in (("source", "tintori"), ("target", "cole"))
        for label in primary[side]
    }
    maternal_genes, zygotic_genes = _hab_gene_lists(root, groups, ab_genes)

    def pooled(
        pairs: Sequence[tuple[str, str]],
        left_tintori: np.ndarray,
        left_states: Mapping[str, np.ndarray],
        current_fit: object,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return a unit's B1_tc prediction and its rows' state means, row by row."""
        prediction = predict_b1(current_fit, left_tintori.mean(axis=0, keepdims=True))[0]
        earlier = np.asarray([left_states[first].mean(axis=0) for first, _ in pairs])
        later = np.asarray([left_states[second].mean(axis=0) for _, second in pairs])
        return np.repeat(prediction[None, :], len(pairs), axis=0), earlier, later

    def position(
        pairs: Sequence[tuple[str, str]],
        left_tintori: np.ndarray,
        left_states: Mapping[str, np.ndarray],
        current_fit: object,
    ) -> float:
        """Return lambda-hat, pooling the unit's rows with equal weight."""
        predictions, earlier, later = pooled(pairs, left_tintori, left_states, current_fit)
        return hab_position(predictions, earlier, later, evaluation_mask=mask)

    output: list[dict[str, object]] = []
    for unit_id in HAB_UNITS:
        pairs = [(earlier, later) for earlier, later, unit in rows if unit == unit_id]
        if len(pairs) != 4 or unit_id not in tintori_units:
            raise DataContractError(f"H-AB unit {unit_id!r} needs four rows and its Tintori unit")
        tintori_labels = [str(label) for label in tintori_units[unit_id][0]]
        tintori = np.asarray(tintori_units[unit_id][1], dtype=float)[:, positions]
        keys = list(dict.fromkeys(key for pair in pairs for key in pair))
        states = {
            key: (
                [str(label) for label in cole_states[key][0]],
                np.asarray(cole_states[key][1], dtype=float)[:, positions],
            )
            for key in keys
        }
        cole_embryos = list(dict.fromkeys(label for key in keys for label in states[key][0]))
        overlap = sorted(
            (set(tintori_labels) & set(primary["source"]))
            | (set(cole_embryos) & set(primary["target"]))
        )
        if overlap:
            raise DataContractError(
                f"H-AB {unit_id} embryos are also tc primary replicates: {overlap}"
            )

        full_states = {key: values for key, (_, values) in states.items()}
        value = position(pairs, tintori, full_states, fit)
        deleted: dict[str, float] = {}
        clusters: dict[str, list[str]] = {"tintori": [], "cole": []}
        for embryo in dict.fromkeys(tintori_labels):
            keep = np.asarray([label != embryo for label in tintori_labels], dtype=bool)
            if not keep.any():
                raise DataContractError(f"H-AB deletion of {embryo} empties {unit_id}")
            deleted[f"tintori:{embryo}"] = position(pairs, tintori[keep], full_states, fit)
            clusters["tintori"].append(f"tintori:{embryo}")
        for embryo in cole_embryos:
            left: dict[str, np.ndarray] = {}
            for key, (labels, values) in states.items():
                keep = np.asarray([label != embryo for label in labels], dtype=bool)
                if not keep.any():
                    raise DataContractError(f"H-AB deletion of {embryo} empties {key}")
                left[key] = values[keep]
            deleted[f"cole:{embryo}"] = position(pairs, tintori, left, fit)
            clusters["cole"].append(f"cole:{embryo}")
        for name, primary_fit in primary_fits.items():
            deleted[name] = position(pairs, tintori, full_states, primary_fit)
            clusters["tintori" if name.startswith("primary_tintori") else "cole"].append(name)
        jk = jackknife(value, deleted, clusters["tintori"], clusters["cole"])
        # G9: rank genes on the pooled residual that lambda-hat minimizes.
        predictions, earlier, later = pooled(pairs, tintori, full_states, fit)
        residual = predictions.mean(axis=0) - (
            (1.0 - value) * earlier.mean(axis=0) + value * later.mean(axis=0)
        )
        contribution = residual[mask] ** 2
        top_genes = np.asarray(genes, dtype=str)[mask][
            np.argsort(-contribution, kind="stable")[:20]
        ]
        output.append(
            {
                "segment": "tc",
                "unit_id": unit_id,
                "lambda_hat": value,
                "jackknife_lo": jk.lo,
                "jackknife_hi": jk.hi,
                "jackknife_se": jk.se,
                "nearer": "cole15" if value <= 0.5 else "cole28",
                "top_contributors": "|".join(str(gene) for gene in top_genes),
                "maternal_genes": maternal_genes,
                "zygotic_genes": zygotic_genes,
                "status": "computed",
            }
        )
    return pd.DataFrame(output)


def _hab_gene_lists(root: Path, groups: pd.DataFrame, excluded: set[str]) -> tuple[str, str]:
    """Build H-AB's maternal and zygotic lists over the in_tc genes minus ``excluded``."""
    universe = groups.loc[_flag(groups["in_tc"]).to_numpy(dtype=bool)]
    universe = universe.loc[~universe["wbgene"].astype(str).isin(excluded)]
    genes = universe["wbgene"].astype(str).tolist()
    unitwin = _read(root, "unitwin_tintori_cole.tsv")
    p0_rows = unitwin.loc[
        unitwin["unit_id"].astype(str).eq("U0097") & unitwin["stage_a"].astype(str).eq("1-cell")
    ]
    if len(p0_rows) != 1:
        raise DataContractError("H-AB needs one Tintori P0 unit-window")
    adata = anndata.read_h5ad(_input(root, "h5ad/tintori.h5ad"), backed="r")
    try:
        obs = anchor_module.observations(adata.obs.copy())
        metadata, values = pseudobulk.replicate_pseudobulks(
            p0_rows.iloc[0].to_dict(), "a", obs, adata
        )
        if metadata.empty:
            raise DataContractError("H-AB Tintori P0 has no complete replicates")
        positions = adata.var_names.get_indexer(genes)
        if (positions < 0).any():
            raise DataContractError("H-AB Tintori AnnData is missing in_tc genes")
        mean_values = values[:, positions].mean(axis=0)
    finally:
        adata.file.close()
    maternal = np.asarray(genes, dtype=str)[mean_values >= genegroups.EXPR_MIN]
    zygotic = np.asarray(genes, dtype=str)[_flag(universe["late_tc"]).to_numpy(dtype=bool)]
    return "|".join(maternal.tolist()), "|".join(zygotic.tolist())


def _fit_without_replicate(config: dict[str, object], side: str, label: str) -> object:
    """Refit the segment's B1, on all its genes, after deleting one labelled replicate."""
    arrays = config[f"{side}_arrays"]
    labels = config["design"][f"{side}_replicates"]
    kept_arrays: list[np.ndarray] = []
    counts: list[int] = []
    for values, row_labels in zip(arrays, labels, strict=True):
        keep = np.asarray([str(value) != str(label) for value in row_labels], dtype=bool)
        if not keep.any():
            raise DataContractError(f"V9 deletion empties {side} window for {label!r}")
        kept_arrays.append(np.asarray(values)[keep])
        counts.append(int(keep.sum()))
    means = np.asarray([values.mean(axis=0) for values in kept_arrays])
    other = "target" if side == "source" else "source"
    other_means = np.asarray(
        [np.asarray(values).mean(axis=0) for values in config[f"{other}_arrays"]]
    )
    source_means = means if side == "source" else other_means
    target_means = means if side == "target" else other_means
    n_source = counts if side == "source" else config["design"]["n_source"]
    n_target = counts if side == "target" else config["design"]["n_target"]
    return fit_b1(
        source_means,
        target_means,
        config["estimation_mask"],
        config["sigma_source"],
        config["sigma_target"],
        np.asarray(n_source),
        np.asarray(n_target),
    )


def _v9_genes(
    groups: pd.DataFrame, tc_genes: Sequence[str], cl_genes: Sequence[str]
) -> tuple[list[str], int]:
    """Return §6's V9 genes in tc order, and how many the no_tc_primary_anchor rule drops.

    Eligible: held-out evaluation genes expressed in both segments and not
    ``no_tc_primary_anchor``.
    """
    reason = groups["eval_reason"].astype(str)
    expressed = (
        reason.str.contains("held_out")
        & _flag(groups["expressed_tc"])
        & _flag(groups["expressed_cl"])
    )
    eligible = expressed & ~_flag(groups["no_tc_primary_anchor"])
    names = set(groups.loc[eligible, "wbgene"].astype(str))
    missing = sorted((names - set(tc_genes)) | (names - set(cl_genes)))
    if missing:
        raise DataContractError(f"V9 genes have no segment values: {missing[:5]}")
    genes = [gene for gene in tc_genes if gene in names]
    if not genes:
        raise DataContractError("V9 has no eligible genes")
    return genes, int((expressed & ~eligible).sum())


def _v9_phase1(configs: Mapping[str, dict[str, object]], groups: pd.DataFrame) -> pd.DataFrame:
    """Compute §6's V9: leave-one-Cole-embryo changes in the chained B1_cl ∘ B1_tc map.

    Both maps are the segments' own B1 fits on all their genes, refitted without the
    embryo in the segment that contains it; the chain is evaluated at the V9 genes.
    """
    if set(configs) != {"cl", "tc"}:
        raise DataContractError("V9 requires both cl and tc configurations")
    cl = configs["cl"]
    tc = configs["tc"]
    genes, excluded = _v9_genes(groups, tc["genes"], cl["genes"])
    tc_positions = [tc["genes"].index(gene) for gene in genes]
    cl_positions = [cl["genes"].index(gene) for gene in genes]
    tc_source = tc["draw"].source_means

    def full_fit(config: dict[str, object]) -> object:
        """Fit the segment's B1 on all its genes."""
        return fit_b1(
            config["draw"].source_means,
            config["draw"].target_means,
            config["estimation_mask"],
            config["sigma_source"],
            config["sigma_target"],
            np.asarray(config["design"]["n_source"]),
            np.asarray(config["design"]["n_target"]),
        )

    def chain(tc_map: object, cl_map: object) -> np.ndarray:
        """Map the Tintori window means to Large at the V9 genes."""
        cole = predict_b1(tc_map, tc_source)[:, tc_positions]
        on_cl = np.full((cole.shape[0], len(cl["genes"])), np.nan)
        on_cl[:, cl_positions] = cole
        return predict_b1(cl_map, on_cl)[:, cl_positions]

    tc_fit = full_fit(tc)
    cl_fit = full_fit(cl)
    full_chain = chain(tc_fit, cl_fit)
    labels = {
        "tc": list(
            dict.fromkeys(str(label) for row in tc["design"]["target_replicates"] for label in row)
        ),
        "cl": list(
            dict.fromkeys(str(label) for row in cl["design"]["source_replicates"] for label in row)
        ),
    }
    overlap = sorted(set(labels["tc"]) & set(labels["cl"]))
    if overlap:
        raise DataContractError(f"V9 Cole embryos are in both segments: {overlap}")
    segment_of: dict[str, str] = {}
    rows: list[dict[str, object]] = []
    for segment, segment_labels in labels.items():
        for label in segment_labels:
            if segment == "tc":
                changed = chain(_fit_without_replicate(tc, "target", label), cl_fit)
            else:
                changed = chain(tc_fit, _fit_without_replicate(cl, "source", label))
            delta = np.sqrt(np.mean((changed - full_chain) ** 2, axis=0))
            segment_of[label] = segment
            rows.extend(
                {"embryo": label, "gene": gene, "delta": value}
                for gene, value in zip(genes, delta, strict=True)
            )
    if not rows:
        raise DataContractError("V9 found no Cole embryos")
    result = v9(pd.DataFrame(rows), cl["sigma_target"][cl_positions], threshold=V9_MAX)
    return pd.DataFrame(
        [
            {
                "segment": segment_of[embryo],
                "embryo": embryo,
                "v9_e": value,
                "v9": result.value,
                "median": result.median,
                "passes": result.passes,
                "gene_count": len(genes),
                "genes_excluded": excluded,
            }
            for embryo, value in result.per_embryo.items()
        ]
    )


V6_COLUMNS = [
    "segment",
    "method",
    "group",
    "gene",
    "peak_axis",
    "target_peak_axis",
    "aligned",
    "group_positions",
    "alignment",
    "b_family_identical",
    "status",
    "gene_count",
    "genes_excluded",
]


def _v6_genes(groups: pd.DataFrame, segment: str, genes: Sequence[str]) -> tuple[list[str], int]:
    """Return §9's V6 genes for one segment, in its gene order, and how many are dropped.

    The V6 genes are the ``v6_candidate`` genes expressed in the segment; a candidate
    that is not expressed there is counted as excluded.
    """
    candidate = groups["eval_reason"].astype(str).str.contains("v6_candidate")
    expressed = _flag(groups[f"expressed_{segment}"])
    names = set(groups.loc[candidate & expressed, "wbgene"].astype(str))
    missing = sorted(names - set(genes))
    if missing:
        raise DataContractError(f"V6 genes have no {segment} values: {missing[:5]}")
    return [gene for gene in genes if gene in names], int((candidate & ~expressed).sum())


def _v6_rows(
    segment: str,
    config: dict[str, object],
    predictions: Mapping[str, np.ndarray],
    axes_by_unit: Mapping[str, Sequence[float]],
    groups: pd.DataFrame,
) -> list[dict[str, object]]:
    """Return §9's V6 rows: each method's peaks against the observed target's peaks.

    ``predictions`` holds each method's window-by-gene values on ``config["genes"]``.
    The reference is the observed target window means (Large in ``cl``; R5.15-1). A
    segment with no qualifying founder group, or no V6 gene, gets one not_computable row.
    """
    genes, excluded = _v6_genes(groups, segment, config["genes"])
    columns = [config["genes"].index(gene) for gene in genes]
    anchors = config["design"]["anchors"]
    units = anchors["unit_id"].astype(str).tolist()
    window_groups = anchors["group"].astype(str).tolist()
    axis = [axes_by_unit[unit][0] if axes_by_unit.get(unit) else np.nan for unit in units]
    group_axes = {
        group: sorted(
            {
                float(value)
                for value, other in zip(axis, window_groups, strict=True)
                if other == group and np.isfinite(float(value))
            }
        )
        for group in sorted(set(window_groups))
    }

    def peaks(values: np.ndarray) -> dict[str, dict[str, float]]:
        """Peak positions of one window-by-gene table, at the V6 genes."""
        frame = pd.DataFrame(
            [
                {"gene": gene, "group": group, "unit_id": unit, "axis": position, "value": value}
                for unit, group, position, row in zip(
                    units, window_groups, axis, np.asarray(values)[:, columns], strict=True
                )
                for gene, value in zip(genes, row, strict=True)
            ],
            columns=["gene", "group", "unit_id", "axis", "value"],
        )
        return v6_positions(frame, "value")

    target = peaks(config["draw"].target_means)
    counts = {"gene_count": len(genes), "genes_excluded": excluded}
    if not genes or not target:
        return [{"segment": segment, "status": "not_computable", **counts}]
    by_method = {method: peaks(values) for method, values in predictions.items()}
    b_family = [by_method[method] for method in ("B0", "B1", "B1g") if method in by_method]
    rows: list[dict[str, object]] = []
    for method, positions in by_method.items():
        for group, by_gene in positions.items():
            axes = {group: group_axes[group]}
            identical = all(other[group] == by_gene for other in b_family)
            for gene, peak in by_gene.items():
                reference = target[group][gene]
                rows.append(
                    {
                        "segment": segment,
                        "method": method,
                        "group": group,
                        "gene": gene,
                        "peak_axis": peak,
                        "target_peak_axis": reference,
                        "aligned": v6_alignment(
                            {group: {gene: reference}}, {group: {gene: peak}}, group_positions=axes
                        )
                        == 1.0,
                        "group_positions": "|".join(str(value) for value in group_axes[group]),
                        "alignment": v6_alignment(
                            {group: target[group]}, {group: by_gene}, group_positions=axes
                        ),
                        "b_family_identical": identical,
                        "status": "computed",
                        **counts,
                    }
                )
    return rows


def _v6_table(rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    """Return v6.tsv's frame with its two boolean columns kept boolean.

    A segment with no V6 gene writes one ``not_computable`` row that has no ``aligned``
    or ``b_family_identical`` value. Beside another segment's computed rows that must
    stay an empty cell of a boolean column, not turn the column into mixed objects.
    """
    table = pd.DataFrame(rows, columns=V6_COLUMNS)
    for column in ("aligned", "b_family_identical"):
        table[column] = table[column].astype("boolean")
    return table


def _score_segment(
    data_root: Path,
    config: dict[str, object],
    r0: pd.DataFrame,
    availability: pd.DataFrame,
    segment: str,
    *,
    lobo_refits: Mapping[str, tuple[dict[str, object], SimulationResult]] | None = None,
) -> list[dict[str, object]]:
    """Score one segment, refitting Large pseudobulks for every LOBO batch.

    ``lobo_refits`` passes refits already built by ``_lobo_refit_draws``.
    """
    if "segment" in availability.columns:
        availability = availability.loc[availability["segment"].astype(str).eq(segment)].copy()
    schemes = ("LOAO", "LOCO", "LOBO", "stage") if segment == "cl" else ("LOAO", "LOCO", "stage")
    _require_disjoint_labels(config)
    if lobo_refits is None:
        lobo_refits = _lobo_refit_draws(data_root, config) if segment == "cl" else {}
    if not lobo_refits:
        if segment == "cl":
            raise DataContractError("LOBO refit produced no folds")
        return _run_dataset(
            config["design"],
            config["draw"],
            config["sigma_source"],
            config["sigma_target"],
            config["estimation_mask"],
            r0,
            availability,
            segment,
            schemes=schemes,
            with_jackknife=True,
            jackknife_when_out_of_range=True,
        )
    records = _run_dataset(
        config["design"],
        config["draw"],
        config["sigma_source"],
        config["sigma_target"],
        config["estimation_mask"],
        r0,
        availability,
        segment,
        schemes=tuple(scheme for scheme in schemes if scheme != "LOBO"),
        with_jackknife=True,
        jackknife_when_out_of_range=True,
    )
    all_coordinates = _fit_coordinates(
        config["draw"],
        config["design"],
        config["sigma_source"],
        config["sigma_target"],
        config["estimation_mask"],
    )
    for batch, (lobo_design, lobo_draw) in lobo_refits.items():
        lobo_anchors = lobo_design.get("anchors")
        if isinstance(lobo_anchors, pd.DataFrame) and lobo_anchors.empty:
            continue
        batch_records = _run_dataset(
            lobo_design,
            lobo_draw,
            config["sigma_source"],
            config["sigma_target"],
            config["estimation_mask"],
            r0,
            availability,
            segment,
            schemes=("LOBO",),
            with_jackknife=False,
            fold_label=batch,
            coordinates=all_coordinates,
        )
        for record in batch_records:
            record["fold"] = batch
        records.extend(batch_records)
    for method in ("B0", "B1", "B1g"):
        batch_rows = [
            record
            for record in records
            if record.get("scheme") == "LOBO"
            and record.get("method") == method
            and record.get("fold") not in (None, "pooled")
            and not bool(record.get("no_p", False))
            and np.isfinite(float(record.get("sum_d2", np.nan)))
            and np.isfinite(float(record.get("sum_v", np.nan)))
        ]
        if not batch_rows:
            # No batch has an R-tilde (for example no lattice point): the pooled row is
            # still written, not computed, with the batches' own reason (§12).
            held = [
                record
                for record in records
                if record.get("scheme") == "LOBO"
                and record.get("method") == method
                and record.get("fold") not in (None, "pooled")
            ]
            if held:
                pooled = dict(held[0])
                pooled.update(
                    {
                        "fold": "pooled",
                        "r_raw": np.nan,
                        "r_tilde": np.nan,
                        "sum_d2": np.nan,
                        "sum_v": np.nan,
                        "n_batches_not_computed": len(lobo_refits),
                    }
                )
                records.append(pooled)
            continue
        sum_d2 = float(sum(float(record["sum_d2"]) for record in batch_rows))
        sum_v = float(sum(float(record["sum_v"]) for record in batch_rows))
        if sum_v <= 0:
            raise DataContractError("pooled LOBO sum V must be positive")
        r0_value = float(batch_rows[0]["r0"])
        pooled = dict(batch_rows[0])
        pooled.update(
            {
                "fold": "pooled",
                "r_raw": sum_d2 / sum_v,
                "r_tilde": sum_d2 / sum_v / r0_value,
                "sum_d2": sum_d2,
                "sum_v": sum_v,
                "n_batches_not_computed": len(lobo_refits) - len(batch_rows),
            }
        )
        records.append(pooled)
    return records


def _availability_d2_q99(availability: pd.DataFrame, segment: str) -> float:
    """Read the one frozen null d² reference for a Phase 1 segment."""
    required = {"segment", "d2_q99"}
    if not required.issubset(availability.columns):
        raise DataContractError("availability lacks the segment d2_q99 reference")
    values = (
        pd.to_numeric(
            availability.loc[availability["segment"].astype(str).eq(segment), "d2_q99"],
            errors="coerce",
        )
        .dropna()
        .unique()
    )
    if len(values) != 1:
        raise DataContractError(
            f"availability must contain one finite d2_q99 for segment {segment!r}"
        )
    return float(values[0])


def _phase1_contrasts(
    config: dict[str, object],
    r0: pd.DataFrame,
    availability: pd.DataFrame,
    segment: str,
    index_table: pd.DataFrame,
) -> pd.DataFrame:
    """Compute the paired Phase 1 B-family contrasts and their intervals.

    A contrast whose method has no R-tilde is written ``not_computed`` with the reason;
    one whose method is out of range is computed and flagged (D30 = A2).
    """
    _require_disjoint_labels(config)
    if "segment" in availability.columns:
        availability = availability.loc[availability["segment"].astype(str).eq(segment)].copy()
    units = config["design"]["anchors"]["unit_id"].astype(str).tolist()
    source = {
        unit: {str(label): values[index : index + 1] for index, label in enumerate(labels)}
        for unit, values, labels in zip(
            units, config["source_arrays"], config["design"]["source_replicates"], strict=True
        )
    }
    target = {
        unit: {str(label): values[index : index + 1] for index, label in enumerate(labels)}
        for unit, values, labels in zip(
            units, config["target_arrays"], config["design"]["target_replicates"], strict=True
        )
    }
    matrix = {
        side: [
            [int(value) for value in str(row[f"{side}_indices"]).split("|") if value]
            for _, row in index_table.sort_values("draw").iterrows()
        ]
        for side in ("source", "target")
    }
    rows: list[dict[str, object]] = []
    for scheme in ("LOAO", "LOCO"):
        full_records = _run_dataset(
            config["design"],
            config["draw"],
            config["sigma_source"],
            config["sigma_target"],
            config["estimation_mask"],
            r0,
            availability,
            segment,
            schemes=(scheme,),
            methods=("B0", "B1", "B1g"),
        )
        point = {
            str(record["method"]): float(record["r_tilde"])
            for record in full_records
            if np.isfinite(float(record.get("r_tilde", np.nan)))
        }
        fixed_r0 = {
            str(record["method"]): float(record["r0"])
            for record in full_records
            if np.isfinite(float(record.get("r0", np.nan)))
        }
        state = {str(record["method"]): _held_status(record) for record in full_records}
        gene_count = int(np.asarray(config["evaluation_mask"], dtype=bool).sum())

        b0_status, b0_reason = _pair_status(state, ("B0", "B1"))
        b0_row = {
            "segment": segment,
            "scheme": scheme,
            "statistic": "B0_minus_B1",
            "estimate": point["B0"] - point["B1"] if b0_status != "not_computed" else np.nan,
            "gene_count": gene_count,
            "status": b0_status,
            "reason": b0_reason,
        }
        pair_status, pair_reason = _pair_status(state, ("B1", "B1g"))
        if pair_status == "not_computed":
            rows.append(
                {
                    "segment": segment,
                    "scheme": scheme,
                    "statistic": "B1g_minus_B1",
                    "estimate": np.nan,
                    "jackknife_lo": np.nan,
                    "jackknife_hi": np.nan,
                    "jackknife_se": np.nan,
                    "bootstrap_lo": np.nan,
                    "bootstrap_hi": np.nan,
                    "bootstrap_discarded": 0,
                    "bootstrap_n": 0,
                    "bootstrap_computed": False,
                    "gene_count": gene_count,
                    "status": pair_status,
                    "reason": pair_reason,
                }
            )
            rows.append(b0_row)
            continue

        source_labels = sorted(
            {str(label) for labels in config["design"]["source_replicates"] for label in labels}
        )
        target_labels = sorted(
            {str(label) for labels in config["design"]["target_replicates"] for label in labels}
        )
        deleted: dict[str, float] = {}
        for side, labels in (("source", source_labels), ("target", target_labels)):
            for label in labels:
                draw = _delete_replicate(config["draw"], config["design"], side, label)
                values = {
                    method: _score_method(
                        draw,
                        config["design"],
                        segment,
                        scheme,
                        method,
                        config["sigma_source"],
                        config["sigma_target"],
                        config["estimation_mask"],
                        fixed_r0[method],
                    )
                    for method in ("B1", "B1g")
                }
                if not all(np.isfinite(value) for value in values.values()):
                    raise DataContractError(
                        f"Phase 1 contrast deletion is unavailable for {label!r}"
                    )
                deleted[label] = values["B1g"] - values["B1"]
        contrast = point["B1g"] - point["B1"]
        jk = jackknife(contrast, deleted, source_labels, target_labels)

        def statistic(
            source_draw: dict[str, tuple[list[str], np.ndarray]],
            target_draw: dict[str, tuple[list[str], np.ndarray]],
            *,
            current_scheme: str = scheme,
            current_r0: dict[str, float] = fixed_r0,
        ) -> float:
            """Score the paired B1g-minus-B1 bootstrap contrast."""
            paired, discard = _bootstrap_resample_status(
                current_scheme,
                config["design"]["anchors"],
                source_draw,
                target_draw,
                segment=segment,
            )
            if discard:
                raise BootstrapDiscard("bootstrap contrast has too few training windows")
            positions = [units.index(unit) for unit in paired]
            design = dict(config["design"])
            design["anchors"] = design["anchors"].iloc[positions].reset_index(drop=True)
            source_arrays = [source_draw[unit][1] for unit in paired]
            target_arrays = [target_draw[unit][1] for unit in paired]
            design["n_source"] = [array.shape[0] for array in source_arrays]
            design["n_target"] = [array.shape[0] for array in target_arrays]
            design["source_replicates"] = [source_draw[unit][0] for unit in paired]
            design["target_replicates"] = [target_draw[unit][0] for unit in paired]
            draw = SimulationResult(
                source_arrays,
                target_arrays,
                np.asarray([array.mean(axis=0) for array in source_arrays]),
                np.asarray([array.mean(axis=0) for array in target_arrays]),
                np.asarray([array.mean(axis=0) for array in target_arrays]),
                np.zeros(len(config["genes"])),
                np.ones(len(config["genes"])),
            )
            values = {
                method: _score_method(
                    draw,
                    design,
                    segment,
                    current_scheme,
                    method,
                    config["sigma_source"],
                    config["sigma_target"],
                    config["estimation_mask"],
                    current_r0[method],
                )
                for method in ("B1", "B1g")
            }
            contrast_value = float(values["B1g"] - values["B1"])
            if not np.isfinite(contrast_value):
                raise BootstrapDiscard("bootstrap contrast has no tested term")
            return contrast_value

        bootstrap = hierarchical_bootstrap(
            source,
            target,
            statistic,
            rng=np.random.default_rng([101, 0 if segment == "cl" else 1, 0, 0, PREREG_SEED]),
            n_boot=len(matrix["source"]),
            index_matrix=matrix,
            min_train_windows=4 if scheme == "LOAO" else 3,
        )
        rows.append(
            {
                "segment": segment,
                "scheme": scheme,
                "statistic": "B1g_minus_B1",
                "estimate": contrast,
                "jackknife_lo": jk.lo,
                "jackknife_hi": jk.hi,
                "jackknife_se": jk.se,
                "bootstrap_lo": bootstrap.lo,
                "bootstrap_hi": bootstrap.hi,
                "bootstrap_discarded": bootstrap.discarded,
                "bootstrap_n": bootstrap.n_boot,
                "bootstrap_computed": bootstrap.computed,
                "gene_count": gene_count,
                "status": pair_status,
                "reason": pair_reason,
            }
        )
        rows.append(b0_row)
    result = pd.DataFrame(rows)
    if "bootstrap_computed" in result:
        result["bootstrap_computed"] = result["bootstrap_computed"].astype("boolean")
    return result


def _cl_levels(tc_config: dict[str, object], cl_config: dict[str, object]) -> np.ndarray:
    """Return each tc gene's cl Cole level, NaN where the gene is not cl-expressed."""
    levels = np.asarray(cl_config["draw"].source_means, dtype=float).mean(axis=0)
    by_gene = dict(zip(cl_config["genes"], levels, strict=True))
    return np.asarray([by_gene.get(gene, np.nan) for gene in tc_config["genes"]], dtype=float)


def _tc_primary_anchored(groups: pd.DataFrame, tc_config: dict[str, object]) -> np.ndarray:
    """Return, for each tc gene, whether it has a tc primary anchor (not primary-silent)."""
    flags = dict(zip(groups["wbgene"].astype(str), groups["no_tc_primary_anchor"], strict=True))
    missing = [gene for gene in tc_config["genes"] if gene not in flags]
    if missing:
        raise DataContractError(f"gene_groups.tsv has no row for tc genes {missing[:5]}")
    return np.asarray([not _flag(flags[gene]) for gene in tc_config["genes"]], dtype=bool)


def _tc_decile_priors(
    fit: B1Fit,
    tc_levels: np.ndarray,
    prior_genes: np.ndarray,
    target_levels: np.ndarray,
) -> DecilePriors:
    """Compute §7's decile priors from one B1_tc fit over the cl-expressed tc genes.

    ``prior_genes`` marks the estimation genes with a tc primary anchor (r5.13).
    """
    cl_expressed = np.isfinite(tc_levels)
    prior_mask = np.asarray(prior_genes, dtype=bool) & cl_expressed
    if not prior_mask.any():
        raise DataContractError("No tc estimation gene with a tc primary anchor is cl-expressed")
    return decile_priors(
        tc_levels[cl_expressed],
        fit.gamma_hat[cl_expressed],
        fit.ell_hat[cl_expressed],
        prior_mask[cl_expressed],
        target_levels=np.asarray(target_levels, dtype=float),
    )


def _late_gene_rules(
    groups: pd.DataFrame,
    cl_config: dict[str, object],
    tc_config: dict[str, object],
) -> pd.DataFrame:
    """Classify the three late-gene strata and attach B1_tc's decile priors (§7)."""
    required = {"wbgene", "in_tc", "late_tc", "no_tc_primary_anchor"}
    if not required.issubset(groups.columns):
        raise DataContractError(
            f"gene_groups.tsv is missing columns {sorted(required - set(groups))}"
        )
    cl_genes = list(cl_config["genes"])
    cl_levels = np.asarray(cl_config["draw"].source_means, dtype=float).mean(axis=0)
    tc_fit = fit_b1(
        tc_config["draw"].source_means,
        tc_config["draw"].target_means,
        tc_config["estimation_mask"],
        tc_config["sigma_source"],
        tc_config["sigma_target"],
        np.asarray(tc_config["design"]["n_source"]),
        np.asarray(tc_config["design"]["n_target"]),
    )
    rows: list[dict[str, object]] = []
    for _, row in groups.iterrows():
        gene = str(row["wbgene"])
        if gene not in cl_genes or not _flag(row["no_tc_primary_anchor"]):
            continue
        if _flag(row["late_tc"]):
            stratum, flag = "late_tc", "bracket_offset"
        elif _flag(row["in_tc"]):
            stratum, flag = "borrowed", "borrowed_offset"
        else:
            stratum, flag = "outside_tc_universe", "no_tintori_values"
        rows.append(
            {
                "wbgene": gene,
                "stratum": stratum,
                "flag": flag,
                "excluded": flag == "no_tintori_values",
                "gene_count": 1,
                "level": float(cl_levels[cl_genes.index(gene)]),
            }
        )
    if not rows:
        raise DataContractError("gene_groups.tsv has no cl-expressed late-gene rows")
    result = pd.DataFrame(rows).sort_values("wbgene", ignore_index=True)
    priors = _tc_decile_priors(
        tc_fit,
        _cl_levels(tc_config, cl_config),
        tc_config["estimation_mask"] & _tc_primary_anchored(groups, tc_config),
        result["level"].to_numpy(float),
    )
    mapped = ~result["excluded"].to_numpy(bool)
    result["decile"] = pd.array(np.where(mapped, priors.deciles, 0), dtype="Int64")
    result.loc[~mapped, "decile"] = pd.NA
    result["gamma_bar"] = np.where(mapped, priors.gamma_bar[priors.deciles - 1], np.nan)
    result["ell_bar"] = np.where(mapped, priors.ell_bar[priors.deciles - 1], np.nan)
    if not np.isfinite(result.loc[mapped, ["gamma_bar", "ell_bar"]].to_numpy(float)).all():
        raise DataContractError("A late gene falls in a decile with no estimation gene")
    return result


def _gene_positions(adata: anndata.AnnData, genes: Sequence[str], dataset: str) -> np.ndarray:
    """Return the column of each requested gene in one AnnData object."""
    positions = adata.var_names.get_indexer([str(gene) for gene in genes])
    if (positions < 0).any():
        missing = [str(gene) for gene, index in zip(genes, positions, strict=True) if index < 0]
        raise DataContractError(f"{dataset}.h5ad has no genes {missing[:5]}")
    return positions


def _tc_primary_pseudobulks(
    root: Path, tc_config: dict[str, object], genes: Sequence[str]
) -> tuple[list[np.ndarray], list[np.ndarray], list[list[str]], list[list[str]]]:
    """Rebuild the tc primary windows' replicate pseudobulks from the .h5ad files (§7).

    Returns the Tintori (side a) and Cole (side b) replicate arrays over ``genes`` and
    their replicate labels, in the order of ``tc_config["anchors"]``.
    """
    unitwin = _read(root, "unitwin_tintori_cole.tsv")
    key_columns = ["unit_id", "stage_a", "stage_b"]
    for column in key_columns:
        unitwin[column] = unitwin[column].astype(str)
    tintori_adata = anndata.read_h5ad(_input(root, "h5ad/tintori.h5ad"), backed="r")
    cole_adata = anndata.read_h5ad(_input(root, "h5ad/cole.h5ad"), backed="r")
    try:
        sides = (
            (
                "a",
                anchor_module.observations(tintori_adata.obs.copy()),
                tintori_adata,
                _gene_positions(tintori_adata, genes, "tintori"),
            ),
            (
                "b",
                anchor_module.observations(cole_adata.obs.copy()),
                cole_adata,
                _gene_positions(cole_adata, genes, "cole"),
            ),
        )
        arrays: dict[str, list[np.ndarray]] = {"a": [], "b": []}
        labels: dict[str, list[list[str]]] = {"a": [], "b": []}
        anchors = tc_config["anchors"][key_columns].astype(str)
        for anchor in anchors.itertuples(index=False):
            window = unitwin.loc[
                unitwin["unit_id"].eq(anchor.unit_id)
                & unitwin["stage_a"].eq(anchor.stage_a)
                & unitwin["stage_b"].eq(anchor.stage_b)
            ]
            if len(window) != 1:
                raise DataContractError(f"unitwin_tintori_cole.tsv has no one row for {anchor}")
            for side, obs, adata, positions in sides:
                metadata, values = pseudobulk.replicate_pseudobulks(
                    window.iloc[0].to_dict(), side, obs, adata
                )
                if metadata.empty:
                    raise DataContractError(f"tc primary window {anchor.unit_id} has no replicates")
                arrays[side].append(values[:, positions])
                labels[side].append(metadata["replicate"].astype(str).tolist())
        return arrays["a"], arrays["b"], labels["a"], labels["b"]
    finally:
        tintori_adata.file.close()
        cole_adata.file.close()


def _tintori_primary_mean(tintori_primary: Sequence[np.ndarray]) -> np.ndarray:
    """Return m_S: the mean over the tc primary windows of each window's replicate mean."""
    return np.mean([values.mean(axis=0) for values in tintori_primary], axis=0)


def _bracket_rows(bracket: pd.DataFrame, unitwin: pd.DataFrame) -> pd.DataFrame:
    """List §8.2's bracket rows, whether each is used, and its Tintori unit."""
    listing = bracket[["cell", "tintori_label", "earlier", "later"]].astype(str).copy()
    counts = bracket[["n_complete_cole15", "n_complete_cole28"]].apply(
        pd.to_numeric, errors="raise"
    )
    listing["n_complete_cole15"] = counts["n_complete_cole15"].astype(int).to_numpy()
    listing["n_complete_cole28"] = counts["n_complete_cole28"].astype(int).to_numpy()
    listing["used"] = (listing["n_complete_cole15"] > 0) & (listing["n_complete_cole28"] > 0)
    unit_ids: list[str] = []
    for row in listing.itertuples(index=False):
        if not row.used:
            unit_ids.append("")
            continue
        units = unitwin.loc[unitwin["labels_a"].astype(str).eq(row.tintori_label), "unit_id"]
        found = units.astype(str).unique().tolist()
        if len(found) != 1:
            raise DataContractError(f"Bracket label {row.tintori_label!r} has units {found}")
        unit_ids.append(found[0])
    listing["unit_id"] = unit_ids
    if not listing["used"].any():
        raise DataContractError("tintori_bracket.tsv has no row with complete Cole embryos")
    return listing


def _bracket_inputs(
    root: Path, listing: pd.DataFrame, genes: Sequence[str]
) -> tuple[
    list[tuple[str, str, str]],
    dict[str, tuple[list[str], np.ndarray]],
    dict[str, tuple[list[str], np.ndarray]],
]:
    """Build the used bracket rows' per-embryo Cole states and Tintori units (§8.2)."""
    unitwin = _read(root, "unitwin_tintori_cole.tsv")
    cole_adata = anndata.read_h5ad(_input(root, "h5ad/cole.h5ad"), backed="r")
    tintori_adata = anndata.read_h5ad(_input(root, "h5ad/tintori.h5ad"), backed="r")
    try:
        cole_obs = anchor_module.observations(cole_adata.obs.copy())
        tintori_obs = anchor_module.observations(tintori_adata.obs.copy())
        cole_positions = _gene_positions(cole_adata, genes, "cole")
        tintori_positions = _gene_positions(tintori_adata, genes, "tintori")
        rows: list[tuple[str, str, str]] = []
        cole_states: dict[str, tuple[list[str], np.ndarray]] = {}
        tintori_units: dict[str, tuple[list[str], np.ndarray]] = {}
        for row in listing.loc[listing["used"].astype(bool)].itertuples(index=False):
            if row.unit_id not in tintori_units:
                window = unitwin.loc[unitwin["unit_id"].astype(str).eq(row.unit_id)].iloc[0]
                metadata, values = pseudobulk.replicate_pseudobulks(
                    window.to_dict(), "a", tintori_obs, tintori_adata
                )
                if metadata.empty:
                    raise DataContractError(f"Bracket unit {row.unit_id!r} has no Tintori values")
                tintori_units[row.unit_id] = (
                    metadata["replicate"].astype(str).tolist(),
                    values[:, tintori_positions],
                )
            keys: list[str] = []
            for stage, state, expected in (
                ("15", row.earlier, row.n_complete_cole15),
                ("28", row.later, row.n_complete_cole28),
            ):
                key = f"{stage}:{state}"
                keys.append(key)
                embryos = _complete_embryo_ids(cole_obs, stage, state)
                if len(embryos) != int(expected):
                    raise DataContractError(f"Bracket count mismatch for {row.cell!r} at {stage}")
                if key in cole_states:
                    continue
                window_row = {
                    "unit_id": row.cell,
                    "cells": state,
                    "stage_b": stage,
                    "p3_complete_embryos_b": ";".join(embryos),
                }
                metadata, values = pseudobulk.replicate_pseudobulks(
                    window_row, "b", cole_obs, cole_adata
                )
                cole_states[key] = (
                    metadata["replicate"].astype(str).tolist(),
                    values[:, cole_positions],
                )
            rows.append((keys[0], keys[1], row.unit_id))
        return rows, cole_states, tintori_units
    finally:
        cole_adata.file.close()
        tintori_adata.file.close()


def _late_gene_maps(
    rules: pd.DataFrame,
    groups: pd.DataFrame,
    cl_config: dict[str, object],
    tc_config: dict[str, object],
    m_s: Mapping[str, float],
    bracket: tuple[
        list[tuple[str, str, str]],
        dict[str, tuple[list[str], np.ndarray]],
        dict[str, tuple[list[str], np.ndarray]],
    ],
    bracket_genes: Sequence[str],
) -> pd.DataFrame:
    """Attach §7's bracket and borrowed map parameters to the late-gene rows.

    Every mapped row's map is x -> m_s + offset + exp(ell_bar) (x - m_s).
    """
    tc_fit = fit_b1(
        tc_config["draw"].source_means,
        tc_config["draw"].target_means,
        tc_config["estimation_mask"],
        tc_config["sigma_source"],
        tc_config["sigma_target"],
        np.asarray(tc_config["design"]["n_source"]),
        np.asarray(tc_config["design"]["n_target"]),
    )
    tc_levels = _cl_levels(tc_config, cl_config)
    prior_genes = tc_config["estimation_mask"] & _tc_primary_anchored(groups, tc_config)
    prior_mask = prior_genes & np.isfinite(tc_levels)
    late = rules.loc[rules["stratum"].eq("late_tc")]
    late_genes = late["wbgene"].astype(str).tolist()
    estimation_genes = np.asarray(tc_config["genes"], dtype=str)[prior_mask].tolist()
    if set(estimation_genes) & set(late_genes):
        raise DataContractError("A late gene is among the bracket estimation genes")
    genes = [*estimation_genes, *late_genes]
    priors = _tc_decile_priors(
        tc_fit,
        tc_levels,
        prior_genes,
        np.concatenate([tc_levels[prior_mask], late["level"].to_numpy(float)]),
    )
    column = {gene: index for index, gene in enumerate(bracket_genes)}
    missing = [gene for gene in genes if gene not in column]
    if missing:
        raise DataContractError(f"The bracket arrays have no genes {missing[:5]}")
    selected = np.asarray([column[gene] for gene in genes], dtype=int)
    rows, cole_states, tintori_units = bracket
    result = bracket_offset(
        rows,
        {key: (ids, values[:, selected]) for key, (ids, values) in cole_states.items()},
        {key: (ids, values[:, selected]) for key, (ids, values) in tintori_units.items()},
        np.concatenate(
            [tc_fit.m_s[prior_mask], np.asarray([m_s[gene] for gene in late_genes], dtype=float)]
        ),
        priors.ell_bar,
        priors.deciles,
        np.arange(len(genes)) < len(estimation_genes),
        gamma_bar=priors.gamma_bar,
        lambda_24=LAMBDA_24,
    )
    output = rules.copy()
    mapped = ~output["excluded"].to_numpy(bool)
    is_late = output["stratum"].eq("late_tc").to_numpy()
    output["m_s"] = [
        float(m_s[gene]) if keep else np.nan
        for gene, keep in zip(output["wbgene"].astype(str), mapped, strict=True)
    ]
    index = {gene: len(estimation_genes) + offset for offset, gene in enumerate(late_genes)}
    late_index = [index.get(gene, -1) for gene in output["wbgene"].astype(str)]
    for name, values in (
        ("gamma_hat_br", result.gamma_hat),
        ("v_br", result.variance),
        ("gamma_star_br", result.gamma_star),
    ):
        output[name] = [
            float(values[position]) if flag else np.nan
            for position, flag in zip(late_index, is_late, strict=True)
        ]
    output["tau2_br"] = np.where(is_late, result.tau2_br, np.nan)
    output["offset"] = np.where(
        is_late, output["gamma_star_br"], np.where(mapped, output["gamma_bar"], np.nan)
    )
    return output


def _borrowing_genes(
    tc_config: dict[str, object], cl_config: dict[str, object]
) -> tuple[np.ndarray, np.ndarray]:
    """Return the tc primary genes the borrowing check scores, and those it excludes."""
    cl_expressed = np.isfinite(_cl_levels(tc_config, cl_config))
    evaluation = np.asarray(tc_config["design"]["evaluation_mask"], dtype=bool)
    return evaluation & cl_expressed, evaluation & ~cl_expressed


def _borrowing_check(
    groups: pd.DataFrame,
    tc_config: dict[str, object],
    cl_config: dict[str, object],
    r0: pd.DataFrame,
) -> pd.DataFrame:
    """Score §7's borrowing check: tc LOAO with each gene's map replaced by its decile priors."""
    design = tc_config["design"]
    draw = tc_config["draw"]
    estimation_mask = np.asarray(tc_config["estimation_mask"], dtype=bool)
    sigma_source = np.asarray(tc_config["sigma_source"], dtype=float)
    sigma_target = np.asarray(tc_config["sigma_target"], dtype=float)
    prior_genes = estimation_mask & _tc_primary_anchored(groups, tc_config)
    tc_levels = _cl_levels(tc_config, cl_config)
    entered, excluded = _borrowing_genes(tc_config, cl_config)
    if not entered.any():
        raise DataContractError("No tc primary gene is cl-expressed")
    anchors = design["anchors"]
    unit_ids = anchors["unit_id"].astype(str).tolist()
    errors: dict[str, list[np.ndarray]] = {"borrowed": [], "B1": []}
    variances: dict[str, list[np.ndarray]] = {"borrowed": [], "B1": []}
    for fold in folds("LOAO", anchors, segment="tc"):
        x_train, z_train, x_test, z_test, train_counts, test_counts, single_target = _fold_arrays(
            draw, design, fold, unit_ids
        )
        fit = fit_b1(
            x_train,
            z_train,
            estimation_mask,
            sigma_source,
            sigma_target,
            train_counts[:, 0],
            train_counts[:, 1],
        )
        priors = _tc_decile_priors(fit, tc_levels, prior_genes, tc_levels[entered])
        gamma_bar = priors.gamma_bar[priors.deciles - 1]
        ell_bar = priors.ell_bar[priors.deciles - 1]
        if not (np.isfinite(gamma_bar).all() and np.isfinite(ell_bar).all()):
            raise DataContractError(
                "A borrowing-check gene falls in a decile with no estimation gene"
            )
        predictions = {
            "borrowed": borrowed_map(x_test[:, entered], fit.m_s[entered], gamma_bar, ell_bar),
            "B1": predict_b1(fit, x_test)[:, entered],
        }
        betas = {"borrowed": np.exp(2.0 * ell_bar), "B1": np.exp(2.0 * fit.ell_star[entered])}
        for method, prediction in predictions.items():
            errors[method].append((z_test[:, entered] - prediction).reshape(-1))
            variances[method].append(
                v_weights(
                    sigma_target[entered],
                    sigma_source[entered],
                    test_counts[:, 1, None],
                    test_counts[:, 0, None],
                    betas[method],
                    single_target=single_target,
                ).reshape(-1)
            )
    coordinates = _fit_coordinates(draw, design, sigma_source, sigma_target, estimation_mask)
    p_star, r0_value, out_of_range, _ = r0_inverse(
        r0, "B1", "tc", "LOAO", coordinates, anchor_set="primary"
    )
    rows: list[dict[str, object]] = []
    for method in ("borrowed", "B1"):
        error_values = np.concatenate(errors[method])
        variance_values = np.concatenate(variances[method])
        raw = r_raw(error_values, variance_values)
        rows.append(
            {
                "segment": "tc",
                "scheme": "LOAO",
                "method": method,
                "n_genes": int(entered.sum()),
                "n_genes_excluded": int(excluded.sum()),
                "sum_d2": float(np.sum(error_values**2)),
                "sum_v": float(np.sum(variance_values)),
                "r_raw": raw,
                "r0": r0_value if p_star is not None else np.nan,
                "r_tilde": raw / r0_value if p_star is not None else np.nan,
                "out_of_range": bool(out_of_range),
                "status": (
                    "not_computed"
                    if p_star is None
                    else "out_of_range"
                    if out_of_range
                    else "computed"
                ),
                "reason": (
                    "no_lattice_point" if p_star is None else "out_of_range" if out_of_range else ""
                ),
            }
        )
    return pd.DataFrame(rows)


B_METHODS = ("B0", "B1", "B1g")


@dataclass(frozen=True)
class FoldTerms:
    """One scored fold's held-out terms over a gene mask: z, the prediction and V."""

    label: str
    test_units: tuple[str, ...]
    z: np.ndarray
    prediction: np.ndarray
    variance: np.ndarray


def _fold_terms(
    draw: SimulationResult,
    design: Mapping[str, object],
    segment: str,
    scheme: str,
    method: str,
    sigma_source: np.ndarray,
    sigma_target: np.ndarray,
    estimation_mask: np.ndarray,
    gene_mask: np.ndarray,
    *,
    fold_label: str | None = None,
) -> list[FoldTerms]:
    """Return each scored fold's held-out terms, fitted as ``powersim`` scores D7.

    The fold loop, its skip rules and the method fits follow
    ``powersim._score_method_terms`` line for line, so that the strata, the descriptives
    and the silent share read the terms D7 scores. ``powersim`` itself is not changed
    (D19 = B); a test keeps the two equal bit for bit, on the full data and after every
    replicate deletion (FR5-2c2 design review synthesis R-7).
    """
    anchors = design["anchors"]
    frame = anchors if isinstance(anchors, pd.DataFrame) else pd.DataFrame(anchors)
    frame = frame.copy()
    frame["unit_id"] = frame["unit_id"].astype(str)
    ids = frame["unit_id"].tolist()
    if "group" not in frame:
        raise DataContractError("fold terms need founder groups")
    groups = frame["group"].astype(str).to_numpy()
    mask = np.asarray(gene_mask, dtype=bool)
    sigma_s = np.asarray(sigma_source, dtype=float)
    sigma_t = np.asarray(sigma_target, dtype=float)
    estimation = np.asarray(estimation_mask, dtype=bool)
    if mask.shape != sigma_s.shape:
        raise DataContractError("fold-term gene mask is not aligned with the genes")
    scheme_folds = folds(scheme, frame, segment=segment)
    if fold_label is not None:
        scheme_folds = [fold for fold in scheme_folds if fold.label == fold_label]
    terms: list[FoldTerms] = []
    for fold in scheme_folds:
        if scheme.lower().replace("_", "") in {"lobo", "batch", "batchout"} and len(fold.train) < 3:
            continue
        if len(fold.train) < 2:
            continue
        x_train, z_train, x_test, z_test, train_counts, test_counts, single_target = _fold_arrays(
            draw, design, fold, ids
        )
        groups_train = groups[[ids.index(unit) for unit in fold.train]]
        groups_test = groups[[ids.index(unit) for unit in fold.test]]
        if method == "B0":
            prediction = predict_b0(x_test)
            beta = np.ones(x_test.shape[1], dtype=float)
        elif method == "B1":
            fit = fit_b1(
                x_train,
                z_train,
                estimation,
                sigma_s,
                sigma_t,
                train_counts[:, 0],
                train_counts[:, 1],
            )
            prediction = predict_b1(fit, x_test)
            beta = np.exp(2.0 * fit.ell_star)
        elif method == "B1g":
            fit = fit_b1g(
                x_train,
                z_train,
                groups_train,
                estimation,
                sigma_s,
                sigma_t,
                train_counts[:, 0],
                train_counts[:, 1],
            )
            prediction = predict_b1g(fit, x_test, groups_test)
            beta = np.exp(2.0 * fit.b1.ell_star)
        else:
            raise DataContractError(f"Unknown B-family method {method!r}")
        variance = v_weights(
            sigma_t[mask],
            sigma_s[mask],
            test_counts[:, 1, None],
            test_counts[:, 0, None],
            beta[mask],
            single_target=single_target,
        )
        terms.append(
            FoldTerms(
                str(fold.label),
                tuple(str(unit) for unit in fold.test),
                np.asarray(z_test, dtype=float)[:, mask],
                np.asarray(prediction, dtype=float)[:, mask],
                np.asarray(variance, dtype=float),
            )
        )
    return terms


def _pooled_terms(
    terms: Sequence[FoldTerms], columns: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pool z, the prediction and V over the folds, in powersim's (fold, window, gene) order."""
    if not terms:
        empty = np.empty(0, dtype=float)
        return empty, empty, empty

    def pick(values: np.ndarray) -> np.ndarray:
        return (values if columns is None else values[:, columns]).reshape(-1)

    return (
        np.concatenate([pick(term.z) for term in terms]),
        np.concatenate([pick(term.prediction) for term in terms]),
        np.concatenate([pick(term.variance) for term in terms]),
    )


def _terms_r_tilde(
    terms: Sequence[FoldTerms], r0_value: float, columns: np.ndarray | None = None
) -> tuple[float, float, float]:
    """Return R-tilde, sum D^2 and sum V over the pooled terms (NaN with no term)."""
    if not np.isfinite(r0_value) or r0_value <= 0:
        raise DataContractError("R0 must be positive and finite")
    z, prediction, variance = _pooled_terms(terms, columns)
    if z.size == 0:
        return float("nan"), float("nan"), float("nan")
    errors = z - prediction
    raw = r_raw(errors, variance)
    return float(raw / r0_value), float(np.sum(errors**2)), float(np.sum(variance))


def _replicate_labels(config: dict[str, object]) -> tuple[list[str], list[str]]:
    """Return the segment's sorted source and target replicate labels (§4.4's deletions)."""
    design = config["design"]
    return tuple(  # type: ignore[return-value]
        sorted({str(label) for labels in design[f"{side}_replicates"] for label in labels})
        for side in ("source", "target")
    )


def _loao_terms(
    config: dict[str, object], segment: str, gene_mask: np.ndarray
) -> dict[str, dict[str, list[FoldTerms]]]:
    """Return the LOAO terms of B0, B1 and B1g on the full data and after each deletion.

    Keys are ``"full"`` and each replicate label; a deletion refits every fold on the
    segment's draw without that replicate (§4.4), as ``powersim`` does for D7.
    """
    source_labels, target_labels = _replicate_labels(config)
    draws: dict[str, SimulationResult] = {"full": config["draw"]}
    for side, labels in (("source", source_labels), ("target", target_labels)):
        for label in labels:
            if label in draws:
                raise DataContractError(f"replicate label {label!r} is on both sides")
            draws[label] = _delete_replicate(config["draw"], config["design"], side, label)
    return {
        key: {
            method: _fold_terms(
                draw,
                config["design"],
                segment,
                "LOAO",
                method,
                config["sigma_source"],
                config["sigma_target"],
                config["estimation_mask"],
                gene_mask,
            )
            for method in B_METHODS
        }
        for key, draw in draws.items()
    }


DESCRIPTIVE_STATISTICS = ("rho", "slope", "mad_d")


def _segment_gene_table(config: dict[str, object], groups: pd.DataFrame) -> pd.DataFrame:
    """Return gene_groups.tsv's rows for the segment's genes, in the segment's order."""
    table = groups.assign(wbgene=groups["wbgene"].astype(str)).set_index("wbgene")
    missing = [gene for gene in config["genes"] if gene not in table.index]
    if missing:
        raise DataContractError(f"gene_groups.tsv has no row for genes {missing[:5]}")
    return table.reindex(config["genes"])


def _d7_gene_counts(groups: pd.DataFrame, segment: str) -> tuple[int, int]:
    """Return D7's gene counts: the held-out genes entered, and those excluded (R5.17-1).

    The excluded ones fail the segment's expressed rule, which includes not being in
    the segment (§4.1, line 416).
    """
    held_out = groups["eval_reason"].astype(str).str.contains("held_out")
    expressed = _flag(groups[f"expressed_{segment}"]).astype(bool)
    return int((held_out & expressed).sum()), int((held_out & ~expressed).sum())


def _decile_strata(
    config: dict[str, object], groups: pd.DataFrame, segment: str
) -> dict[str, tuple[np.ndarray, int]]:
    """Return §4.6's decile strata: each decile's primary genes and its excluded count.

    The deciles are cut by ``genegroups.deciles`` over the segment's expressed genes, by
    the source mean over the segment's primary windows, once on the full data (R5.15-2).
    A decile's pool is its expressed genes; those not primary are excluded (R5.17-1).
    """
    table = _segment_gene_table(config, groups)
    column = _required_column(table, f"expressed_{segment}")
    expressed = _flag(table[column]).to_numpy(dtype=bool)
    primary = np.asarray(config["evaluation_mask"], dtype=bool)
    levels = np.asarray(config["draw"].source_means, dtype=float).mean(axis=0)
    genes = np.asarray(config["genes"], dtype=str)
    deciles = np.zeros(len(genes), dtype=int)
    deciles[expressed] = genegroups.deciles(levels[expressed], genes[expressed])
    return {
        f"decile_{decile}": (
            primary & (deciles == decile),
            int((expressed & (deciles == decile) & ~primary).sum()),
        )
        for decile in range(1, 11)
    }


def _descriptive_values(terms: Sequence[FoldTerms], columns: np.ndarray) -> np.ndarray:
    """Return rho, the OLS slope of z on the prediction, and the MAD of D, pooled (§4.6)."""
    z, prediction, _ = _pooled_terms(terms, columns)
    if z.size == 0:
        return np.full(len(DESCRIPTIVE_STATISTICS), np.nan)
    errors = z - prediction
    if z.size > 1 and np.std(prediction) > 0 and np.std(z) > 0:
        rho = float(np.corrcoef(prediction, z)[0, 1])
    else:
        rho = np.nan
    centered = prediction - prediction.mean()
    denominator = float(np.sum(centered**2))
    slope = float(np.sum(centered * (z - z.mean())) / denominator) if denominator > 0 else np.nan
    mad = float(np.median(np.abs(errors - np.median(errors))))
    return np.asarray([rho, slope, mad], dtype=float)


def _labelled_windows(
    config: dict[str, object],
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]]]:
    """Return each window's replicate rows keyed by label, for the bootstrap."""
    units = config["design"]["anchors"]["unit_id"].astype(str).tolist()
    return tuple(  # type: ignore[return-value]
        {
            unit: {str(label): values[index : index + 1] for index, label in enumerate(labels)}
            for unit, values, labels in zip(
                units, config[f"{side}_arrays"], config["design"][f"{side}_replicates"], strict=True
            )
        }
        for side in ("source", "target")
    )


def _index_matrix(index_table: pd.DataFrame) -> dict[str, list[list[int]]]:
    """Parse the stream-101 index table into the bootstrap's index matrix."""
    return {
        side: [
            [int(value) for value in str(row[f"{side}_indices"]).split("|") if value]
            for _, row in index_table.sort_values("draw").iterrows()
        ]
        for side in ("source", "target")
    }


def _resampled_inputs(
    config: dict[str, object],
    segment: str,
    scheme: str,
    source_draw: dict[str, tuple[list[str], np.ndarray]],
    target_draw: dict[str, tuple[list[str], np.ndarray]],
) -> tuple[dict[str, object], SimulationResult]:
    """Build one resample's design and draw, or raise §4.4's discard for the scheme."""
    paired, discard = _bootstrap_resample_status(
        scheme, config["design"]["anchors"], source_draw, target_draw, segment=segment
    )
    if discard:
        raise BootstrapDiscard(f"bootstrap {scheme} resample has too few training windows")
    units = config["design"]["anchors"]["unit_id"].astype(str).tolist()
    design = dict(config["design"])
    design["anchors"] = design["anchors"].iloc[[units.index(unit) for unit in paired]]
    design["anchors"] = design["anchors"].reset_index(drop=True)
    source_arrays = [source_draw[unit][1] for unit in paired]
    target_arrays = [target_draw[unit][1] for unit in paired]
    design["n_source"] = [array.shape[0] for array in source_arrays]
    design["n_target"] = [array.shape[0] for array in target_arrays]
    design["source_replicates"] = [source_draw[unit][0] for unit in paired]
    design["target_replicates"] = [target_draw[unit][0] for unit in paired]
    target_means = np.asarray([array.mean(axis=0) for array in target_arrays])
    draw = SimulationResult(
        source_arrays,
        target_arrays,
        np.asarray([array.mean(axis=0) for array in source_arrays]),
        target_means,
        target_means,
        np.zeros(len(config["genes"])),
        np.ones(len(config["genes"])),
    )
    return design, draw


def _descriptive_rows(
    config: dict[str, object],
    segment: str,
    groups: pd.DataFrame,
    loao: Mapping[str, Mapping[str, list[FoldTerms]]],
    scored: np.ndarray,
    index_table: pd.DataFrame,
) -> pd.DataFrame:
    """Compute §4.6's D7 descriptives under LOAO, pooled over the folds (J19; M81).

    One row per method, stratum (all primary genes, and each decile) and statistic,
    with §4.4's jackknife over the replicate deletions and the stream-101 bootstrap
    through one vector pass per resample (D18 = A). ``loao`` holds the full-data and
    deletion terms over the ``scored`` genes (``_loao_terms``).
    """
    entered, excluded = _d7_gene_counts(groups, segment)
    primary = np.asarray(config["evaluation_mask"], dtype=bool)
    strata = {"all": (primary, excluded), **_decile_strata(config, groups, segment)}
    columns = {name: mask[scored] for name, (mask, _) in strata.items()}
    source_labels, target_labels = _replicate_labels(config)
    components = [
        (method, name, statistic)
        for method in B_METHODS
        for name in strata
        for statistic in DESCRIPTIVE_STATISTICS
    ]

    def values_for(terms_by_method: Mapping[str, list[FoldTerms]]) -> np.ndarray:
        return np.concatenate(
            [
                _descriptive_values(terms_by_method[method], columns[name])
                for method in B_METHODS
                for name in strata
            ]
        )

    full = values_for(loao["full"])
    deleted = {label: values_for(loao[label]) for label in [*source_labels, *target_labels]}

    def statistic(
        source_draw: dict[str, tuple[list[str], np.ndarray]],
        target_draw: dict[str, tuple[list[str], np.ndarray]],
    ) -> np.ndarray:
        """Score every descriptive on one resample, from one LOAO pass per method."""
        design, draw = _resampled_inputs(config, segment, "LOAO", source_draw, target_draw)
        terms = {
            method: _fold_terms(
                draw,
                design,
                segment,
                "LOAO",
                method,
                config["sigma_source"],
                config["sigma_target"],
                config["estimation_mask"],
                scored,
            )
            for method in B_METHODS
        }
        if not any(terms.values()):
            raise BootstrapDiscard("bootstrap descriptives have no tested term")
        return values_for(terms)

    source, target = _labelled_windows(config)
    matrix = _index_matrix(index_table)
    bootstrap = hierarchical_bootstrap_vector(
        source,
        target,
        statistic,
        n_components=len(components),
        rng=np.random.default_rng([101, 0 if segment == "cl" else 1, 0, 0, PREREG_SEED]),
        n_boot=len(matrix["source"]),
        index_matrix=matrix,
        min_train_windows=4,
    )
    rows: list[dict[str, object]] = []
    for index, (method, name, statistic_name) in enumerate(components):
        jk = jackknife(
            full[index],
            {label: values[index] for label, values in deleted.items()},
            source_labels,
            target_labels,
        )
        mask, stratum_excluded = strata[name]
        z, _, _ = _pooled_terms(loao["full"][method], columns[name])
        rows.append(
            {
                "segment": segment,
                "method": method,
                "scheme": "LOAO",
                "stratum": name,
                "statistic": statistic_name,
                "estimate": full[index],
                "jackknife_lo": jk.lo,
                "jackknife_hi": jk.hi,
                "jackknife_se": jk.se,
                "bootstrap_lo": bootstrap[index].lo,
                "bootstrap_hi": bootstrap[index].hi,
                "bootstrap_discarded": bootstrap[index].discarded,
                "bootstrap_n": bootstrap[index].n_boot,
                "bootstrap_computed": bootstrap[index].computed,
                "n_terms": int(z.size),
                "gene_count": int(mask.sum()),
                "genes_excluded": stratum_excluded,
            }
        )
    if int(primary.sum()) != entered:
        raise DataContractError(f"{segment} primary genes disagree with gene_groups.tsv")
    result = pd.DataFrame(rows)
    result["bootstrap_computed"] = result["bootstrap_computed"].astype("boolean")
    return result


def _rtilde_strata(
    config: dict[str, object], groups: pd.DataFrame, segment: str
) -> dict[str, tuple[np.ndarray, int]]:
    """Return §4.6's R-tilde strata: masks over the segment's genes and excluded counts.

    The ten deciles (``_decile_strata``); the negative controls, which are the segment's
    expressed ones, out of all 13 (a control that is also primary stays in both); and
    the late strata, the primary genes with ``no_tc_primary_anchor`` by §7 group, which
    exclude those with no Tintori values (R5.15-3, R5.17-1).
    """
    table = _segment_gene_table(config, groups)
    column = _required_column(table, f"expressed_{segment}")
    expressed = _flag(table[column]).to_numpy(dtype=bool)
    primary = np.asarray(config["evaluation_mask"], dtype=bool)
    reason = table[_required_column(table, "eval_reason")].astype(str)
    negative = reason.str.contains("negative_control").to_numpy(dtype=bool) & expressed
    all_negative = int(groups["eval_reason"].astype(str).str.contains("negative_control").sum())
    late = primary & _flag(table["no_tc_primary_anchor"]).to_numpy(dtype=bool)
    late_tc = _flag(table["late_tc"]).to_numpy(dtype=bool)
    in_tc = _flag(table["in_tc"]).to_numpy(dtype=bool)
    no_tintori = int((late & ~in_tc).sum())
    return {
        **_decile_strata(config, groups, segment),
        "negative_control": (negative, all_negative - int(negative.sum())),
        "late_tc": (late & late_tc, no_tintori),
        "borrowed": (late & ~late_tc & in_tc, no_tintori),
    }


def _scored_mask(config: dict[str, object], groups: pd.DataFrame, segment: str) -> np.ndarray:
    """Return the genes whose held-out terms §4.6 reads: the primary genes and the controls."""
    negative, _ = _rtilde_strata(config, groups, segment)["negative_control"]
    return np.asarray(config["evaluation_mask"], dtype=bool) | negative


def _strata_rows(
    config: dict[str, object],
    segment: str,
    groups: pd.DataFrame,
    loao: Mapping[str, Mapping[str, list[FoldTerms]]],
    scored: np.ndarray,
    d7_by_method: Mapping[str, Mapping[str, object]],
) -> pd.DataFrame:
    """Compute §4.6's per-stratum R-tilde under LOAO, with the jackknife (descriptive).

    Each stratum's R-tilde is sum D^2 / sum V over its terms, divided by the segment's
    R0 for that method and scheme (R5.15-3), for B0, B1 and B1g (D20 = A).
    ``d7_by_method`` is each method's LOAO D7 record: a method with no lattice point is
    ``not_computed``; one out of range is computed and flagged (D30 = A2).
    """
    strata = _rtilde_strata(config, groups, segment)
    source_labels, target_labels = _replicate_labels(config)
    rows: list[dict[str, object]] = []
    for method in B_METHODS:
        record = d7_by_method.get(method, {"no_p": True})
        r0_value = float(record.get("r0", np.nan))
        if bool(record.get("no_p", False)) or not np.isfinite(r0_value) or r0_value <= 0:
            method_status, method_reason = "not_computed", "no_lattice_point"
        elif bool(record.get("out_of_range", False)):
            method_status, method_reason = "out_of_range", "out_of_range"
        else:
            method_status, method_reason = "computed", ""
        for name, (mask, excluded) in strata.items():
            row: dict[str, object] = {
                "segment": segment,
                "method": method,
                "scheme": "LOAO",
                "stratum": name,
                "gene_count": int(mask.sum()),
                "genes_excluded": excluded,
                "r0": r0_value,
                "r_tilde": np.nan,
                "jackknife_lo": np.nan,
                "jackknife_hi": np.nan,
                "jackknife_se": np.nan,
                "status": method_status,
                "reason": method_reason,
                "label": "descriptive",
            }
            if not mask.any():
                row.update({"status": "empty", "reason": ""})
            elif method_status != "not_computed":
                columns = mask[scored]
                value = _terms_r_tilde(loao["full"][method], r0_value, columns)[0]
                deletions = {
                    label: _terms_r_tilde(loao[label][method], r0_value, columns)[0]
                    for label in [*source_labels, *target_labels]
                }
                jk = jackknife(value, deletions, source_labels, target_labels)
                row.update(
                    {
                        "r_tilde": value,
                        "jackknife_lo": jk.lo,
                        "jackknife_hi": jk.hi,
                        "jackknife_se": jk.se,
                    }
                )
            rows.append(row)
    return pd.DataFrame(rows)


def _sensitivity_tier_rows(
    config: dict[str, object], r0: pd.DataFrame, groups: pd.DataFrame
) -> pd.DataFrame:
    """Score B1's LOAO R-tilde on cl's with_sensitivity tier (§4.6; C15).

    The tier's windows and ``sigma`` come from ``config`` (``_observed_segment`` with
    ``anchor_set="with_sensitivity"``); its R0 is r0.tsv's with_sensitivity row at the
    tier's own fitted coordinates. An out-of-range R0 is written with its flag; only no
    lattice point leaves the tier not computed (§4.3; R5.17-1).
    """
    if config.get("anchor_set") != "with_sensitivity":
        raise DataContractError("the sensitivity tier needs the with_sensitivity windows")
    _require_disjoint_labels(config)
    coordinates = _fit_coordinates(
        config["draw"],
        config["design"],
        config["sigma_source"],
        config["sigma_target"],
        config["estimation_mask"],
    )
    p_star, r0_value, out_of_range, d2 = r0_inverse(
        r0, "B1", "cl", "LOAO", coordinates, anchor_set="with_sensitivity"
    )
    entered, excluded = _d7_gene_counts(groups, "cl")
    source_labels, target_labels = _replicate_labels(config)
    row: dict[str, object] = {
        "segment": "cl",
        "anchor_set": "with_sensitivity",
        "method": "B1",
        "scheme": "LOAO",
        "n_windows": len(config["design"]["anchors"]),
        "n_source_labels": len(source_labels),
        "n_target_labels": len(target_labels),
        "gene_count": entered,
        "genes_excluded": excluded,
        "p_star": p_star,
        "r0": np.nan,
        "out_of_range": bool(out_of_range),
        "d2": d2,
        "r_tilde": np.nan,
        "jackknife_lo": np.nan,
        "jackknife_hi": np.nan,
        "jackknife_se": np.nan,
        "status": "not_computed",
        "reason": "no_lattice_point",
    }
    if p_star is None:
        return pd.DataFrame([row])
    mask = np.asarray(config["evaluation_mask"], dtype=bool)
    args = (config["sigma_source"], config["sigma_target"], config["estimation_mask"], mask)
    value = _terms_r_tilde(
        _fold_terms(config["draw"], config["design"], "cl", "LOAO", "B1", *args), r0_value
    )[0]
    deletions: dict[str, float] = {}
    for side, labels in (("source", source_labels), ("target", target_labels)):
        for label in labels:
            draw = _delete_replicate(config["draw"], config["design"], side, label)
            terms = _fold_terms(draw, config["design"], "cl", "LOAO", "B1", *args)
            deletions[label] = _terms_r_tilde(terms, r0_value)[0]
    jk = jackknife(value, deletions, source_labels, target_labels)
    row.update(
        {
            "r0": r0_value,
            "r_tilde": value,
            "jackknife_lo": jk.lo,
            "jackknife_hi": jk.hi,
            "jackknife_se": jk.se,
            "status": "out_of_range" if out_of_range else "computed",
            "reason": "out_of_range" if out_of_range else "",
        }
    )
    return pd.DataFrame([row])


def _silent_share_rows(
    config: dict[str, object],
    segment: str,
    lobo_refits: Mapping[str, tuple[dict[str, object], SimulationResult]],
) -> pd.DataFrame:
    """Report §4.1's silent share per fold, for every scheme the segment scores (C19).

    The denominator is the fold's (held-out window, primary gene) pairs; a pair is
    silent when its z is below ``EXPR_MIN``. z is the value D7 scores, so a LOBO fold
    reads its own refit (R5.8-1; R5.17-1).
    """
    mask = np.asarray(config["evaluation_mask"], dtype=bool)
    args = (config["sigma_source"], config["sigma_target"], config["estimation_mask"], mask)
    jobs: list[tuple[str, object, Mapping[str, object], str | None]] = [
        (scheme, config["draw"], config["design"], None) for scheme in ("LOAO", "LOCO", "stage")
    ]
    if segment == "cl":
        for batch, (design, draw) in lobo_refits.items():
            anchors = design.get("anchors")
            if isinstance(anchors, pd.DataFrame) and anchors.empty:
                continue
            jobs.append(("LOBO", draw, design, batch))
    rows: list[dict[str, object]] = []
    for scheme, draw, design, batch in jobs:
        for term in _fold_terms(draw, design, segment, scheme, "B0", *args, fold_label=batch):
            silent = int((term.z < genegroups.EXPR_MIN).sum())
            rows.append(
                {
                    "segment": segment,
                    "scheme": scheme,
                    "fold": term.label,
                    "n_windows": len(term.test_units),
                    "n_pairs": int(term.z.size),
                    "n_silent": silent,
                    "silent_share": silent / term.z.size if term.z.size else np.nan,
                    "gene_count": int(mask.sum()),
                }
            )
    return pd.DataFrame(rows)


D7_ORDER = {"Plan A is sufficient": 0, "Insufficient evidence": 1, "Clearly insufficient": 2}


def _d7_conclusion(d7_results: pd.DataFrame) -> pd.DataFrame:
    """Return each segment's D7 category and the overall Phase 1 conclusion (§4.5).

    The overall conclusion is the worse of the two segments, in the order sufficient <
    insufficient evidence < clearly insufficient. A held segment makes the overall
    conclusion held, whatever the other says: the author decides before anything is
    reported as a conclusion.
    """
    deciding = d7_results.loc[d7_results["deciding"].astype(bool)]
    rows: list[dict[str, object]] = []
    for segment in ("cl", "tc"):
        chosen = deciding.loc[deciding["segment"].astype(str).eq(segment)]
        if len(chosen) != 1:
            raise DataContractError(f"D7 needs exactly one deciding row for {segment}")
        category_value = str(chosen.iloc[0]["category"])
        if category_value != "held_for_author" and category_value not in D7_ORDER:
            raise DataContractError(f"unknown D7 category for {segment}: {category_value!r}")
        rows.append(
            {
                "segment": segment,
                "category": category_value,
                "reason": str(chosen.iloc[0]["reason"]),
                "deciding_method": "B1",
                "deciding_scheme": "LOAO",
            }
        )
    held = [row for row in rows if row["category"] == "held_for_author"]
    if held:
        overall = "held_for_author"
        reason = ";".join(f"{row['segment']}:{row['reason']}" for row in held)
    else:
        overall = str(max(rows, key=lambda row: D7_ORDER[str(row["category"])])["category"])
        reason = ""
    rows.append(
        {
            "segment": "overall",
            "category": overall,
            "reason": reason,
            "deciding_method": "B1",
            "deciding_scheme": "LOAO",
        }
    )
    return pd.DataFrame(rows)


def _phase3_row(d7_results: pd.DataFrame, contrasts: pd.DataFrame) -> dict[str, object]:
    """Return ``phase3.tsv``'s row: the parametric method P, or a hold (§11).

    Phase 3 is conditioned on cl's D7 category. If that category is held, or the cl LOAO
    B1g-minus-B1 contrast is not computed or is out of range, nothing is chosen: the row
    is ``held_for_author`` and ``phase3_choice`` is not called. No default counts as
    passing.
    """
    deciding = d7_results.loc[
        d7_results["deciding"].astype(bool) & d7_results["segment"].astype(str).eq("cl")
    ]
    if len(deciding) != 1:
        raise DataContractError("Phase 3 needs exactly one deciding cl row")
    cl_category = str(deciding.iloc[0]["category"])
    cl_reason = str(deciding.iloc[0]["reason"])
    primary_contrast = contrasts.loc[
        (contrasts["segment"].astype(str).eq("cl"))
        & (contrasts["scheme"].astype(str).eq("LOAO"))
        & (contrasts["statistic"].astype(str).eq("B1g_minus_B1"))
    ]
    if len(primary_contrast) != 1:
        raise DataContractError("Phase 3 needs one cl LOAO B1g-minus-B1 contrast")
    primary_row = primary_contrast.iloc[0]
    row: dict[str, object] = {
        "primary": "",
        "benchmark": "",
        "z_m": np.nan,
        "contrast_b1g_minus_b1": float(primary_row["estimate"]),
        "cl_category": cl_category,
        "cl_reason": cl_reason,
        "status": "held_for_author",
        "reason": cl_reason,
    }
    if cl_category == "held_for_author":
        return row
    contrast_status = str(primary_row["status"])
    if contrast_status != "computed":
        row["reason"] = f"contrast_{contrast_status}"
        return row
    choice = phase3_choice(
        {
            "lo": primary_row["bootstrap_lo"],
            "hi": primary_row["bootstrap_hi"],
            "jackknife_hi": primary_row["jackknife_hi"],
            "bootstrap_computed": bool(primary_row["bootstrap_computed"]),
        },
        [],
        [],
    )
    row.update(
        {
            "primary": choice.primary,
            "benchmark": choice.benchmark or "",
            "z_m": choice.z_m if choice.z_m is not None else np.nan,
            "status": "computed",
            "reason": "",
        }
    )
    return row


def _run_tables(data_root: Path) -> Path:
    """Compute and write every Phase 1 table; ``run`` wraps this with the run record."""
    r0 = _read(data_root, "r0.tsv")
    availability = _read(data_root, "availability.tsv")
    groups = _read(data_root, "gene_groups.tsv")
    decision_availability = {
        segment: _decision_availability(availability, segment) for segment in ("cl", "tc")
    }
    configs: dict[str, dict[str, object]] = {}
    lobo_refits: dict[str, Mapping[str, tuple[dict[str, object], SimulationResult]]] = {}
    records: list[dict[str, object]] = []
    for segment in ("cl", "tc"):
        config = _observed_segment(data_root, segment)
        configs[segment] = config
        lobo_refits[segment] = _lobo_refit_draws(data_root, config) if segment == "cl" else {}
        records.extend(
            _score_segment(
                data_root,
                config,
                r0,
                decision_availability[segment],
                segment,
                lobo_refits=lobo_refits[segment],
            )
        )
    if not records:
        raise DataContractError("Phase 1 found no segment data")
    output_dir = data_root / "phase1"
    output_dir.mkdir(parents=True, exist_ok=True)
    d7_results = pd.DataFrame(records)
    d2_references = {segment: _availability_d2_q99(availability, segment) for segment in configs}
    d7_results["d2_q99"] = d7_results["segment"].map(d2_references)
    d7_counts = {segment: _d7_gene_counts(groups, segment) for segment in configs}
    for segment, config in configs.items():
        if d7_counts[segment][0] != int(np.asarray(config["evaluation_mask"], dtype=bool).sum()):
            raise DataContractError(f"{segment} primary genes disagree with gene_groups.tsv")
    d7_results["gene_count"] = d7_results["segment"].map(lambda key: d7_counts[key][0])
    d7_results["genes_excluded"] = d7_results["segment"].map(lambda key: d7_counts[key][1])
    _write(d7_results, output_dir / "d7_results.tsv")
    if "cl" in configs:
        lobo = _rebuild_lobo_eligibility(data_root)
        _write(lobo, output_dir / "lobo_eligibility.tsv")
    summaries: list[dict[str, object]] = []
    for (segment, method, scheme), group in d7_results.groupby(
        ["segment", "method", "scheme"], sort=True
    ):
        if scheme == "LOBO" and "fold" in group:
            pooled = group.loc[group["fold"].astype(str).eq("pooled")]
            if not pooled.empty:
                group = pooled
        values = pd.to_numeric(group["r_tilde"], errors="coerce").dropna()
        summaries.append(
            {
                "segment": segment,
                "method": method,
                "scheme": scheme,
                "n_rows": len(group),
                "mean_r_tilde": float(values.mean()) if not values.empty else np.nan,
                "n_no_p": int(group["no_p"].astype(bool).sum()),
                "out_of_range": bool(group["out_of_range"].astype(bool).any()),
                "category": str(group.iloc[0]["category"]),
                "reason": str(group.iloc[0]["reason"]),
                "deciding": bool(group.iloc[0]["deciding"]),
            }
        )
    _write(pd.DataFrame(summaries), output_dir / "d7_summary.tsv")
    _write(_d7_conclusion(d7_results), output_dir / "d7_conclusion.tsv")
    _write(d7_results, output_dir / "phase1_summary.tsv")
    index_tables = [_bootstrap_index_table(config, segment) for segment, config in configs.items()]
    _write(
        pd.concat(index_tables, ignore_index=True),
        output_dir / "bootstrap_index_matrix.tsv",
    )
    bootstrap_tables = [
        _bootstrap_summary(
            config,
            r0,
            decision_availability[segment],
            segment,
            index_table=index_table,
        )
        for (segment, config), index_table in zip(configs.items(), index_tables, strict=True)
    ]
    bootstrap = pd.concat(bootstrap_tables, ignore_index=True)
    _write(bootstrap, output_dir / "bootstrap.tsv")
    scored = {segment: _scored_mask(config, groups, segment) for segment, config in configs.items()}
    loao = {
        segment: _loao_terms(config, segment, scored[segment])
        for segment, config in configs.items()
    }
    descriptive_tables = [
        _descriptive_rows(config, segment, groups, loao[segment], scored[segment], index_table)
        for (segment, config), index_table in zip(configs.items(), index_tables, strict=True)
    ]
    loao_r0 = d7_results.loc[d7_results["scheme"].astype(str).eq("LOAO")]
    strata_tables = [
        _strata_rows(
            config,
            segment,
            groups,
            loao[segment],
            scored[segment],
            {
                str(row["method"]): row.to_dict()
                for _, row in loao_r0.loc[loao_r0["segment"].astype(str).eq(segment)].iterrows()
            },
        )
        for segment, config in configs.items()
    ]
    _write(pd.concat(strata_tables, ignore_index=True), output_dir / "strata.tsv")
    _write(
        _sensitivity_tier_rows(
            _observed_segment(data_root, "cl", anchor_set="with_sensitivity"), r0, groups
        ),
        output_dir / "sensitivity_tier.tsv",
    )
    _write(pd.concat(descriptive_tables, ignore_index=True), output_dir / "descriptives.tsv")
    contrast_tables = [
        _phase1_contrasts(config, r0, decision_availability[segment], segment, index_table)
        for (segment, config), index_table in zip(configs.items(), index_tables, strict=True)
    ]
    contrasts = pd.concat(contrast_tables, ignore_index=True)
    contrasts["genes_excluded"] = contrasts["segment"].map(lambda key: d7_counts[key][1])
    _require_status_parity(d7_results, bootstrap, contrasts)
    _write(contrasts, output_dir / "contrasts.tsv")
    _write(
        pd.concat(
            [
                _silent_share_rows(config, segment, lobo_refits[segment])
                for segment, config in configs.items()
            ],
            ignore_index=True,
        ),
        output_dir / "silent_share.tsv",
    )
    _write(_v9_phase1(configs, groups), output_dir / "v9.tsv")
    late_output = _late_gene_rules(groups, configs["cl"], configs["tc"])
    mapped_genes = late_output.loc[~late_output["excluded"].astype(bool), "wbgene"].tolist()
    tintori_primary, _, _, _ = _tc_primary_pseudobulks(data_root, configs["tc"], mapped_genes)
    m_s = dict(
        zip(
            mapped_genes,
            _tintori_primary_mean(tintori_primary),
            strict=True,
        )
    )
    bracket_listing = _bracket_rows(
        _read(data_root, "tintori_bracket.tsv"), _read(data_root, "unitwin_tintori_cole.tsv")
    )
    bracket_genes = list(
        dict.fromkeys(
            [
                *configs["tc"]["genes"],
                *late_output.loc[late_output["stratum"].eq("late_tc"), "wbgene"].astype(str),
            ]
        )
    )
    bracket_inputs = _bracket_inputs(data_root, bracket_listing, bracket_genes)
    late_output = _late_gene_maps(
        late_output,
        groups,
        configs["cl"],
        configs["tc"],
        m_s,
        bracket_inputs,
        bracket_genes,
    )
    _write(late_output, output_dir / "late_gene_rules.tsv")
    _write(bracket_listing, output_dir / "bracket_rows.tsv")
    _write(
        _borrowing_check(groups, configs["tc"], configs["cl"], r0),
        output_dir / "borrowing_check.tsv",
    )
    e2_rows: list[dict[str, object]] = []
    hab_rows: list[dict[str, object]] = []
    v6_rows: list[dict[str, object]] = []
    for segment, config in configs.items():
        if segment == "tc":
            e2_rows.append(_e2prime_phase1(data_root, config, _read(data_root, "e2prime_r0.tsv")))
        else:
            e2_rows.append({"segment": segment, "r_e2prime": np.nan, "status": "not_applicable"})
        if segment == "tc":
            hab_rows.extend(
                _hab_phase1(data_root, config, groups, bracket_inputs, bracket_genes).to_dict(
                    "records"
                )
            )
        else:
            hab_rows.append({"segment": segment, "lambda_hat": np.nan, "status": "not_applicable"})
        fit = fit_b1(
            config["draw"].source_means,
            config["draw"].target_means,
            config["estimation_mask"],
            config["sigma_source"],
            config["sigma_target"],
            config["design"]["n_source"],
            config["design"]["n_target"],
        )
        axes_by_unit = _progress_axes(data_root, config, segment)
        b1g_fit = fit_b1g(
            config["draw"].source_means,
            config["draw"].target_means,
            config["design"]["anchors"]["group"].astype(str).to_numpy(),
            config["estimation_mask"],
            config["sigma_source"],
            config["sigma_target"],
            np.asarray(config["design"]["n_source"]),
            np.asarray(config["design"]["n_target"]),
        )
        predictions = {
            "B0": predict_b0(config["draw"].source_means),
            "B1": predict_b1(fit, config["draw"].source_means),
            "B1g": predict_b1g(
                b1g_fit,
                config["draw"].source_means,
                config["design"]["anchors"]["group"].astype(str).to_numpy(),
            ),
        }
        v6_rows.extend(_v6_rows(segment, config, predictions, axes_by_unit, groups))
    _write(pd.DataFrame(e2_rows), output_dir / "e2prime.tsv")
    _write(pd.DataFrame(hab_rows), output_dir / "h_ab.tsv")
    _write(_v6_table(v6_rows), output_dir / "v6.tsv")
    _write(pd.DataFrame([_phase3_row(d7_results, contrasts)]), output_dir / "phase3.tsv")
    return output_dir / "phase1_summary.tsv"


def run(data_root: Path) -> Path:
    """Run the complete Phase 1 D7 and auxiliary path, and write its run record.

    The output directory must be absent or empty: a Phase 1 run never writes beside the
    tables of another. The record lists every file read, once, with its sha256, and
    every table written (§12); it goes to ``<data_root>/runs``.
    """
    output_dir = data_root / "phase1"
    if output_dir.exists() and any(output_dir.iterdir()):
        raise DataContractError(f"Phase 1 output directory is not empty: {output_dir}")
    _INPUTS.clear()
    _OUTPUTS.clear()
    record = start_run(
        "phase1_d7",
        {
            "PREREG_SEED": PREREG_SEED,
            "index_scheme": INDEX_SCHEME,
            "N_BOOT": N_BOOT,
            "Z_CI": Z_CI,
            "D7_MARGIN": D7_MARGIN,
            "data_root": str(data_root),
        },
    )
    try:
        summary = _run_tables(data_root)
        for path in _INPUTS:
            record.add_input(path)
        for path in _OUTPUTS:
            record.add_output(path)
        record.finish(runs_dir=data_root / "runs")
    finally:
        _INPUTS.clear()
        _OUTPUTS.clear()
    return summary


def main() -> int:
    """Parse the required synthetic data root and run the driver."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    args = parser.parse_args()
    run(args.data_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
