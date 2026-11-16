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
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from lgi import anchors as anchor_module
from lgi import census, timing
from lgi.b1 import (
    fit_b1,
    fit_b1g,
    founder_group,
    predict_b0,
    predict_b1,
    predict_b1g,
)
from lgi.endpoint import (
    _clade_from_cells,
    category,
    decision_cell,
    e2prime,
    folds,
    hierarchical_bootstrap,
    interpolate_24,
    phase3_choice,
    r0_inverse,
    r_raw,
    v6_positions,
    v9,
    v_weights,
)
from lgi.errors import DataContractError
from lgi.powersim import PREREG_SEED, SimulationResult, _run_dataset
from lgi.tables import write_tsv


def _input(root: Path, name: str) -> Path:
    """Find one synthetic input at the root or in its standard subdirectory."""
    candidates = (root / name, root / "expr0c2" / name, root / "prereg0d1" / name)
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Synthetic Phase 1 input is absent: {root / name}")


def _read(root: Path, name: str) -> pd.DataFrame:
    """Read one required TSV with literal empty strings."""
    return pd.read_csv(_input(root, name), sep="\t", keep_default_na=False)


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


def _fit_method(
    method: str,
    x_train: np.ndarray,
    z_train: np.ndarray,
    x_test: np.ndarray,
    groups_train: np.ndarray,
    groups_test: np.ndarray,
    estimation_mask: np.ndarray,
    sigma_s: np.ndarray,
    sigma_t: np.ndarray,
    n_s: np.ndarray,
    n_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one B-family method and predict its held-out rows."""
    if method == "B0":
        return predict_b0(x_test), np.ones(x_test.shape[1])
    if method == "B1":
        fit = fit_b1(x_train, z_train, estimation_mask, sigma_s, sigma_t, n_s, n_t)
        return predict_b1(fit, x_test), np.exp(2.0 * fit.ell_star)
    fit = fit_b1g(
        x_train,
        z_train,
        groups_train,
        estimation_mask,
        sigma_s,
        sigma_t,
        n_s,
        n_t,
    )
    return predict_b1g(fit, x_test, groups_test), np.exp(2.0 * fit.b1.ell_star)


def _lobo_refit(
    *,
    window: object,
    obs_large: pd.DataFrame,
    times: pd.DataFrame,
    spread: pd.DataFrame,
    intervals_cole: pd.DataFrame,
    intervals_large_a: pd.DataFrame,
    exclude_batches: Sequence[str] = (),
) -> dict[str, object]:
    """Run the six-step LOBO timing and eligibility refit for one unit-window."""
    band = timing.large_time_band(obs_large, times, exclude_batches=tuple(exclude_batches))
    intervals_large_b = timing.member_intervals(
        obs_large,
        times,
        spread,
        rule="large_band",
        band=band,
    )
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


def _rebuild_lobo_eligibility(derived_dir: Path) -> pd.DataFrame:
    """Rebuild the frozen Cole--Large eligibility table through LOBO steps 1--5."""
    anchors_dir = derived_dir / "anchors"
    timing_dir = derived_dir / "timing"
    obs_cole = pd.read_csv(anchors_dir / "observations_cole.tsv", sep="\t", keep_default_na=False)
    obs_large = pd.read_csv(anchors_dir / "observations_large.tsv", sep="\t", keep_default_na=False)
    obs_large["large_time"] = pd.to_numeric(obs_large["large_time"], errors="coerce")
    times = timing.read_lineage_times(derived_dir / "ontology" / "sulston_cells.tsv")
    spread = pd.read_csv(timing_dir / "cshaper_spread.tsv", sep="\t", keep_default_na=False)
    intervals_cole = pd.read_csv(timing_dir / "intervals_cole.tsv", sep="\t", keep_default_na=False)
    intervals_large_a = pd.read_csv(
        timing_dir / "intervals_large_a.tsv", sep="\t", keep_default_na=False
    )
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


def _observed_segment(root: Path, segment: str) -> dict[str, object]:
    """Load one synthetic or frozen segment into the common D7 runner design."""
    anchors = _read(root, "anchor_sets.tsv")
    groups = _read(root, "gene_groups.tsv")
    ceiling = _read(root, "noise_ceiling.tsv")
    if segment == "cl":
        flag = "in_cl_candidate"
        source_name, target_name = "pseudobulk_cl_cole.tsv", "pseudobulk_cl_large.tsv"
        source_dataset, target_dataset, anchor_set = "cole", "large", "candidate"
        group_column = "group_cl"
    elif segment == "tc":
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
        raise DataContractError(f"No {segment} primary anchors")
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
    source_arrays: list[np.ndarray] = []
    target_arrays: list[np.ndarray] = []
    source_labels: list[list[str]] = []
    target_labels: list[list[str]] = []
    for unit in units:
        source_rows = source.loc[source["unit_id"].astype(str).eq(unit)]
        target_rows = target.loc[target["unit_id"].astype(str).eq(unit)]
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
    expressed_column = (
        f"expressed_{segment}" if f"expressed_{segment}" in gene_index else f"in_{segment}"
    )
    evaluation_mask = (
        gene_index.get("eval_reason", pd.Series("", index=gene_index.index))
        .astype(str)
        .str.contains("held_out")
        & _flag(gene_index[expressed_column])
    ).to_numpy()
    if not evaluation_mask.any():
        evaluation_mask = np.ones(len(genes), dtype=bool)
    if "cells" in anchor_rows:
        clades = [
            _clade_from_cells(value, segment=segment) for value in anchor_rows["cells"].astype(str)
        ]
        groups_by_window = [
            founder_group(str(value).split("|")[0]) for value in anchor_rows["cells"]
        ]
    else:
        if "clade" not in anchor_rows:
            raise DataContractError("Phase 1 anchors need frozen cells or clade metadata")
        clades = anchor_rows["clade"].astype(str).tolist()
        groups_by_window = ["AB"] * len(anchor_rows)
    anchor_rows["clade"] = clades
    anchor_rows["group"] = groups_by_window
    anchor_rows["stage"] = anchor_rows["stage_a"].astype(str)
    anchor_rows["batch"] = ["|".join(dict.fromkeys(labels)) for labels in target_labels]
    design = {
        "anchors": anchor_rows[["unit_id", "clade", "group", "stage", "batch"]].copy(),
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


def _legacy_run(data_root: Path) -> Path:
    """Run the B0/B1/B1g LOAO path on one supplied synthetic data root.

    Parameters
    ----------
    data_root : pathlib.Path
        Required root of the synthetic frozen-input directory.

    Returns
    -------
    pathlib.Path
        Written Phase 1 summary table.

    Raises
    ------
    DataContractError
        If a required input is malformed or a fit cannot be formed.

    Notes
    -----
    Design ref: phase 0d1 §§4.2, 4.3, 4.5, 5.1, and 12. The driver has no default data
    root, so the 0d1 implementation cannot accidentally run on the real data.
    """
    anchors = _read(data_root, "anchor_sets.tsv")
    groups = _read(data_root, "gene_groups.tsv")
    ceiling = _read(data_root, "noise_ceiling.tsv")
    r0 = _read(data_root, "r0.tsv")
    availability = _read(data_root, "availability.tsv")
    output_rows: list[dict[str, object]] = []
    for segment, flag, source_name, target_name, anchor_set, source_dataset, target_dataset in (
        (
            "cl",
            "in_cl_candidate",
            "pseudobulk_cl_cole.tsv",
            "pseudobulk_cl_large.tsv",
            "candidate",
            "cole",
            "large",
        ),
        (
            "tc",
            "in_tc_primary",
            "pseudobulk_tc_tintori.tsv",
            "pseudobulk_tc_cole.tsv",
            "primary",
            "tintori",
            "cole",
        ),
    ):
        anchor_rows = anchors.loc[
            (anchors["segment"].astype(str) == segment) & _flag(anchors[flag])
        ].copy()
        if anchor_rows.empty:
            continue
        units = anchor_rows["unit_id"].astype(str).tolist()
        genes = [
            str(value)
            for value in groups.loc[groups[f"in_{segment}"].map(_flag), "wbgene"]
            if str(value) in _read(data_root, source_name).columns
            and str(value) in _read(data_root, target_name).columns
        ]
        if not genes:
            raise DataContractError(f"No common expressed genes for segment {segment!r}")
        source = _read(data_root, source_name)
        target = _read(data_root, target_name)
        x, n_s_all = _pseudobulk_means(source, units, genes)
        z, n_t_all = _pseudobulk_means(target, units, genes)
        sigma_s = (
            ceiling.loc[
                (ceiling["segment"].astype(str) == segment)
                & (ceiling["dataset"].astype(str) == source_dataset)
                & (ceiling["anchor_set"].astype(str) == anchor_set)
                & ceiling["wbgene"].astype(str).isin(genes)
            ]
            .set_index("wbgene")
            .reindex(genes)["sigma"]
            .to_numpy(float)
        )
        sigma_t = (
            ceiling.loc[
                (ceiling["segment"].astype(str) == segment)
                & (ceiling["dataset"].astype(str) == target_dataset)
                & (ceiling["anchor_set"].astype(str) == anchor_set)
                & ceiling["wbgene"].astype(str).isin(genes)
            ]
            .set_index("wbgene")
            .reindex(genes)["sigma"]
            .to_numpy(float)
        )
        if not np.isfinite(sigma_s).all() or not np.isfinite(sigma_t).all():
            raise DataContractError(f"Frozen sigma is incomplete for segment {segment!r}")
        estimation_mask = (
            groups.set_index("wbgene")
            .reindex(genes)[f"group_{segment}"]
            .astype(str)
            .eq("estimation")
            .to_numpy()
        )
        anchor_rows["clade"] = anchor_rows.get(
            "clade", pd.Series(["AB"] * len(anchor_rows))
        ).astype(str)
        anchor_rows["stage"] = anchor_rows["stage_a"].astype(str)
        anchor_rows["batch"] = "batch"
        for scheme in ("LOAO",):
            for fold in folds(scheme, anchor_rows, segment=segment):
                train_index = [units.index(unit) for unit in fold.train]
                test_index = [units.index(unit) for unit in fold.test]
                groups_train = np.array(["AB"] * len(train_index))
                groups_test = np.array(["AB"] * len(test_index))
                for method in ("B0", "B1", "B1g"):
                    prediction, beta = _fit_method(
                        method,
                        x[train_index],
                        z[train_index],
                        x[test_index],
                        groups_train,
                        groups_test,
                        estimation_mask,
                        sigma_s,
                        sigma_t,
                        n_s_all[train_index],
                        n_t_all[train_index],
                    )
                    errors = z[test_index] - prediction
                    variance = v_weights(
                        sigma_t,
                        sigma_s,
                        n_t_all[test_index][:, None],
                        n_s_all[test_index][:, None],
                        beta,
                    )
                    ratio = r_raw(errors, variance)
                    if method == "B0":
                        r_tilde = ratio
                        inverse_reason = ""
                        available = False
                    else:
                        full_fit = fit_b1(x, z, estimation_mask, sigma_s, sigma_t, n_s_all, n_t_all)
                        inverse = r0_inverse(
                            r0,
                            method,
                            segment,
                            scheme,
                            (full_fit.tau, full_fit.kappa, full_fit.ell_bar),
                        )
                        p_star, r0_value, out_of_range, _ = inverse
                        if p_star is None:
                            r_tilde = np.nan
                            inverse_reason = "no_lattice_point"
                            available = False
                        elif out_of_range:
                            r_tilde = np.nan
                            inverse_reason = "out_of_range"
                            available = False
                        else:
                            r_tilde = ratio / r0_value
                            cell = decision_cell(p_star, availability)
                            available = cell.sufficient
                            inverse_reason = ""
                    interval_lo = r_tilde
                    interval_hi = r_tilde
                    if np.isfinite(r_tilde):
                        result = category(interval_lo, interval_hi, available)
                    else:
                        result = "held_for_author"
                    output_rows.append(
                        {
                            "segment": segment,
                            "scheme": scheme,
                            "fold": fold.label,
                            "method": method,
                            "r_tilde": r_tilde,
                            "lo": interval_lo,
                            "hi": interval_hi,
                            "category": result,
                            "reason": inverse_reason,
                            "n_genes": len(genes),
                        }
                    )
    destination = data_root / "phase1" / "phase1_summary.tsv"
    write_tsv(pd.DataFrame(output_rows), destination)
    return destination


def _bootstrap_index_table(config: dict[str, object], segment: str) -> pd.DataFrame:
    """Draw and serialize stream-101 paired hierarchical-bootstrap indices."""
    rng = np.random.default_rng([101, 0 if segment == "cl" else 1, 0, 0, PREREG_SEED])
    rows: list[dict[str, object]] = []
    for draw in range(2000):
        for side, key in (("source", "n_source"), ("target", "n_target")):
            for window, count in enumerate(config["design"][key]):
                indices = rng.integers(0, int(count), size=int(count))
                rows.append(
                    {
                        "segment": segment,
                        "draw": draw,
                        "side": side,
                        "window": window,
                        "indices": "|".join(str(value) for value in indices),
                    }
                )
    return pd.DataFrame(rows)


def _bootstrap_summary(
    config: dict[str, object],
    r0: pd.DataFrame,
    availability: pd.DataFrame,
    segment: str,
) -> pd.DataFrame:
    """Report a computed hierarchical-bootstrap interval for the observed B1 statistic."""
    units = config["design"]["anchors"]["unit_id"].astype(str).tolist()
    source = {unit: values for unit, values in zip(units, config["source_arrays"], strict=True)}
    target = {unit: values for unit, values in zip(units, config["target_arrays"], strict=True)}

    def statistic(source_draw: dict[str, np.ndarray], target_draw: dict[str, np.ndarray]) -> float:
        if set(source_draw) != set(units) or set(target_draw) != set(units):
            raise DataContractError("bootstrap dropped a required D7 window")
        design = dict(config["design"])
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
            np.zeros(len(config["genes"])),
            np.ones(len(config["genes"])),
        )
        records = _run_dataset(
            design,
            draw,
            config["sigma_source"],
            config["sigma_target"],
            config["estimation_mask"],
            r0,
            availability,
            segment,
            schemes=("LOAO",),
        )
        value = next(record["r_tilde"] for record in records if record["method"] == "B1")
        if not np.isfinite(value):
            raise DataContractError("bootstrap B1 statistic is unavailable")
        return float(value)

    result = hierarchical_bootstrap(
        source,
        target,
        statistic,
        rng=np.random.default_rng([101, 0 if segment == "cl" else 1, 0, 0, PREREG_SEED]),
        n_boot=2000,
        min_train_windows=3,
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
                "computed": result.computed,
            }
        ]
    )


def run(data_root: Path) -> Path:
    """Run the complete synthetic-testable Phase 1 D7 and auxiliary path."""
    r0 = _read(data_root, "r0.tsv")
    availability = _read(data_root, "availability.tsv")
    configs: dict[str, dict[str, object]] = {}
    records: list[dict[str, object]] = []
    for segment in ("cl", "tc"):
        try:
            config = _observed_segment(data_root, segment)
        except FileNotFoundError:
            continue
        except DataContractError as error:
            if segment == "tc" and str(error) == "No tc primary anchors":
                continue
            raise
        configs[segment] = config
        schemes = (
            ("LOAO", "LOCO", "LOBO", "stage") if segment == "cl" else ("LOAO", "LOCO", "stage")
        )
        records.extend(
            _run_dataset(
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
            )
        )
    if not records:
        raise DataContractError("Phase 1 found no segment data")
    output_dir = data_root / "phase1"
    output_dir.mkdir(parents=True, exist_ok=True)
    d7_results = pd.DataFrame(records)
    write_tsv(d7_results, output_dir / "d7_results.tsv")
    if "cl" in configs and (data_root / "anchors" / "observations_large.tsv").is_file():
        lobo = _rebuild_lobo_eligibility(data_root)
        write_tsv(lobo, output_dir / "lobo_eligibility.tsv")
    summaries: list[dict[str, object]] = []
    for (segment, method, scheme), group in d7_results.groupby(
        ["segment", "method", "scheme"], sort=True
    ):
        values = pd.to_numeric(group["r_tilde"], errors="coerce").dropna()
        summaries.append(
            {
                "segment": segment,
                "method": method,
                "scheme": scheme,
                "n_folds": len(group),
                "mean_r_tilde": float(values.mean()) if not values.empty else np.nan,
                "n_no_p": int(group["no_p"].astype(bool).sum()),
                "category": str(group.iloc[0]["category"]),
            }
        )
    write_tsv(pd.DataFrame(summaries), output_dir / "d7_summary.tsv")
    write_tsv(d7_results, output_dir / "phase1_summary.tsv")
    index_tables = [_bootstrap_index_table(config, segment) for segment, config in configs.items()]
    write_tsv(
        pd.concat(index_tables, ignore_index=True),
        output_dir / "bootstrap_index_matrix.tsv",
    )
    bootstrap_tables = [
        _bootstrap_summary(config, r0, availability, segment) for segment, config in configs.items()
    ]
    write_tsv(pd.concat(bootstrap_tables, ignore_index=True), output_dir / "bootstrap.tsv")
    v9_rows: list[dict[str, object]] = []
    for segment, config in configs.items():
        changes = pd.DataFrame(
            [
                {"embryo": unit, "gene": gene, "delta": delta}
                for unit, source, target in zip(
                    config["design"]["anchors"]["unit_id"],
                    config["source_arrays"],
                    config["target_arrays"],
                    strict=True,
                )
                for gene, delta in zip(
                    config["genes"], target.mean(axis=0) - source.mean(axis=0), strict=True
                )
            ]
        )
        result = v9(changes, config["sigma_target"])
        v9_rows.extend(
            {
                "segment": segment,
                "embryo": embryo,
                "v9_e": value,
                "v9": result.value,
                "median": result.median,
                "passes": result.passes,
            }
            for embryo, value in result.per_embryo.items()
        )
    write_tsv(pd.DataFrame(v9_rows), output_dir / "v9.tsv")
    groups = _read(data_root, "gene_groups.tsv")
    late_mask = (
        _flag(groups["late_tc"]) if "late_tc" in groups else pd.Series(False, index=groups.index)
    )
    late_rows = groups.loc[late_mask]
    late_output = (
        late_rows[["wbgene", "late_tc"]].assign(rule="late_gene_stratum")
        if not late_rows.empty
        else pd.DataFrame([{"wbgene": "", "late_tc": False, "rule": "not_applicable"}])
    )
    write_tsv(late_output, output_dir / "late_gene_rules.tsv")
    e2_rows: list[dict[str, object]] = []
    hab_rows: list[dict[str, object]] = []
    v6_rows: list[dict[str, object]] = []
    for segment, config in configs.items():
        if segment == "tc":
            interpolated = interpolate_24(
                config["source_arrays"][0].mean(axis=0),
                config["target_arrays"][0].mean(axis=0),
            )
            variance = config["sigma_target"] ** 2 / config["design"]["n_target"][0]
            e2_rows.append(
                {
                    "segment": segment,
                    "r_e2prime": e2prime(
                        interpolated,
                        config["target_arrays"][0].mean(axis=0),
                        variance,
                    ),
                    "status": "computed",
                }
            )
        else:
            e2_rows.append({"segment": segment, "r_e2prime": np.nan, "status": "not_applicable"})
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
        prediction = predict_b1(fit, config["draw"].source_means)
        value_rows = [
            {
                "gene": gene,
                "group": group,
                "unit_id": unit,
                "axis": float(stage),
                "value_b1": value,
            }
            for unit, group, stage, values in zip(
                config["design"]["anchors"]["unit_id"],
                config["design"]["anchors"]["group"],
                config["design"]["anchors"]["stage"],
                prediction,
                strict=True,
            )
            for gene, value in zip(config["genes"], values, strict=True)
        ]
        positions = v6_positions(pd.DataFrame(value_rows), "value_b1")
        for group, by_gene in positions.items():
            for gene, axis in by_gene.items():
                v6_rows.append(
                    {"segment": segment, "group": group, "gene": gene, "peak_axis": axis}
                )
    write_tsv(pd.DataFrame(e2_rows), output_dir / "e2prime.tsv")
    write_tsv(pd.DataFrame(hab_rows), output_dir / "h_ab.tsv")
    write_tsv(
        pd.DataFrame(v6_rows)
        if v6_rows
        else pd.DataFrame([{"segment": "", "group": "", "gene": "", "peak_axis": np.nan}]),
        output_dir / "v6.tsv",
    )
    b1 = d7_results.loc[(d7_results.method == "B1") & (d7_results.scheme == "LOAO"), "r_tilde"]
    b1g = d7_results.loc[(d7_results.method == "B1g") & (d7_results.scheme == "LOAO"), "r_tilde"]
    contrast = float(b1g.mean() - b1.mean())
    choice = phase3_choice(
        {"hi": contrast, "jackknife_hi": contrast, "bootstrap_computed": True},
        [],
        [],
    )
    write_tsv(
        pd.DataFrame(
            [
                {
                    "primary": choice.primary,
                    "benchmark": choice.benchmark or "",
                    "z_m": choice.z_m if choice.z_m is not None else np.nan,
                    "contrast_b1g_minus_b1": contrast,
                }
            ]
        ),
        output_dir / "phase3.tsv",
    )
    return output_dir / "phase1_summary.tsv"


def main() -> int:
    """Parse the required synthetic data root and run the driver."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    args = parser.parse_args()
    run(args.data_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
