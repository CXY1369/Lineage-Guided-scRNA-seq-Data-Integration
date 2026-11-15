"""Reproducibility data test for the 0b2a nominal pilot row."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lgi.simstudy import run_replicate

pytestmark = pytest.mark.data


def test_0b2a_nominal_replicate_is_reproducible(derived_file) -> None:
    """Check the first eight 0b2a configurations remain byte-compatible numerically (R1)."""
    old_path = derived_file("sim/pilot_replicates.tsv")
    old = pd.read_csv(old_path, sep="\t", keep_default_na=False)
    calibration = pd.read_csv(
        derived_file("sim/calibration_summary.tsv"), sep="\t", keep_default_na=False
    )
    from scripts.sim_pilot import _scenarios

    scenario = _scenarios(calibration)[0]
    rows, _ = run_replicate(
        scenario,
        0,
        data_rng=np.random.default_rng([0, 0, 0, 20261107]),
        config_ids=range(20),
        config_rngs=[np.random.default_rng([0, 0, 1 + c, 20261107]) for c in range(20)],
        n_boot=100,
    )
    old_rows = old.loc[(old["scenario"] == "nominal") & (old["replicate"] == 0)].reset_index(
        drop=True
    )
    new_rows = rows.iloc[:24].reset_index(drop=True)
    for column in old.columns:
        if column in {
            "scenario",
            "variant",
            "metric",
            "target",
            "reason",
            "boot_failures",
            "post_reason",
        }:
            assert old_rows[column].tolist() == new_rows[column].tolist()
        else:
            old_values = pd.to_numeric(old_rows[column], errors="coerce").to_numpy()
            new_values = pd.to_numeric(new_rows[column], errors="coerce").to_numpy()
            np.testing.assert_allclose(old_values, new_values, rtol=1e-9, atol=0, equal_nan=True)


def _pilot2_nominal(derived_file):
    """Build pilot 2 scenario zero from its recorded calibration inputs."""
    calibration = pd.read_csv(
        derived_file("sim/calibration_summary.tsv"), sep="\t", keep_default_na=False
    )
    cole_base_summary = pd.read_csv(derived_file("sim/cole_counts_base_summary.tsv"), sep="\t")
    scripts_dir = str(Path(__file__).parents[2] / "scripts")
    sys.path.insert(0, scripts_dir)
    try:
        from sim_pilot2 import _scenarios
    finally:
        sys.path.pop(0)

    return _scenarios(calibration, float(cole_base_summary.loc[0, "kept_fraction_median"]))[0]


def _run_nominal(scenario, *, boot_method: str):
    """Run pilot 2 nominal replicate zero with its original streams."""
    from lgi.simstudy import run_replicate

    return run_replicate(
        replace(scenario, boot_method=boot_method),
        0,
        data_rng=np.random.default_rng([0, 0, 0, 20261108]),
        config_ids=range(20),
        config_rngs=[np.random.default_rng([0, 0, 1 + c, 20261108]) for c in range(20)],
        n_boot=100,
    )[0]


def test_pilot2_nominal_replicate_matches_all_columns(derived_file) -> None:
    """Check pooled 0b2a2 output matches pilot 2 for all stored columns (R2)."""
    old = pd.read_csv(derived_file("sim/pilot2_replicates.tsv"), sep="\t", keep_default_na=False)
    new = _run_nominal(_pilot2_nominal(derived_file), boot_method="pooled_sd").iloc[:48]
    old = old.loc[(old["scenario"] == "nominal") & (old["replicate"] == 0)].iloc[:48]
    for column in old.columns:
        if column in {
            "scenario",
            "space",
            "variant",
            "metric",
            "target",
            "reason",
            "boot_failures",
            "post_reason",
        }:
            assert old[column].tolist() == new[column].tolist()
        else:
            np.testing.assert_allclose(
                pd.to_numeric(old[column], errors="coerce").to_numpy(),
                pd.to_numeric(new[column], errors="coerce").to_numpy(),
                rtol=1e-9,
                atol=0,
                equal_nan=True,
            )


def test_stratified_nominal_preserves_pilot2_point_values(derived_file) -> None:
    """Check stratification changes no truth, point estimate, or subspace dimension (R3)."""
    old = pd.read_csv(derived_file("sim/pilot2_replicates.tsv"), sep="\t", keep_default_na=False)
    new = _run_nominal(_pilot2_nominal(derived_file), boot_method="stratified_mad").iloc[:48]
    old = old.loc[(old["scenario"] == "nominal") & (old["replicate"] == 0)].iloc[:48]
    for column in ("truth", "estimate", "k"):
        np.testing.assert_allclose(
            pd.to_numeric(old[column], errors="coerce").to_numpy(),
            pd.to_numeric(new[column], errors="coerce").to_numpy(),
            rtol=1e-9,
            atol=0,
            equal_nan=True,
        )


def test_population_truth_matches_golden_nominal_replicate(derived_file) -> None:
    """Check sample and population truth for pilot 2 nominal replicate zero (R4)."""
    rows = _run_nominal(_pilot2_nominal(derived_file), boot_method="stratified_mad")
    first_config = rows.iloc[:3]
    np.testing.assert_allclose(
        first_config["truth"].to_numpy(),
        [0.5405116286063092, 0.6138150941517353, 0.4816740991552555],
        rtol=1e-9,
        atol=0,
    )
    np.testing.assert_allclose(
        first_config["truth_pop"].to_numpy(),
        [0.5793445788437686, 0.6044371500385478, 0.46199887323847266],
        rtol=1e-9,
        atol=0,
    )


def _pilot3_scenario31(derived_file, *, min_boot_ok: int, s_interval: str):
    """Build pilot 3 scenario 31 with explicit 0b2b fields."""
    calibration = pd.read_csv(
        derived_file("sim/calibration_summary.tsv"), sep="\t", keep_default_na=False
    )
    cole_base_summary = pd.read_csv(derived_file("sim/cole_counts_base_summary.tsv"), sep="\t")
    cole_base = pd.read_csv(derived_file("sim/cole_counts_base.tsv"), sep="\t")[
        "base_log_expr"
    ].to_numpy()
    scripts_dir = str(Path(__file__).parents[2] / "scripts")
    sys.path.insert(0, scripts_dir)
    try:
        from sim_pilot2 import _scenarios

        scenario = _scenarios(calibration, float(cole_base_summary.loc[0, "kept_fraction_median"]))[
            31
        ]
    finally:
        sys.path.pop(0)
    return replace(
        scenario,
        boot_method="stratified_mad",
        min_boot_ok=min_boot_ok,
        s_interval=s_interval,
    ), cole_base


def test_pilot3_counts_replicate_matches_all_columns(derived_file) -> None:
    """Check the counts refactor reproduces pilot 3 scenario 31 (R5)."""
    scenario, cole_base = _pilot3_scenario31(derived_file, min_boot_ok=2, s_interval="tau_only")
    old = pd.read_csv(derived_file("sim/pilot3_replicates.tsv"), sep="\t", keep_default_na=False)
    rows, _ = run_replicate(
        scenario,
        0,
        data_rng=np.random.default_rng([31, 0, 0, 20261108]),
        config_ids=range(20),
        config_rngs=[np.random.default_rng([31, 0, 1 + c, 20261108]) for c in range(20)],
        n_boot=100,
        base_log_expr=cole_base,
    )
    old_rows = old.loc[
        (old["scenario"] == "cole_counts_L70") & (old["replicate"] == 0)
    ].reset_index(drop=True)
    new_rows = rows.reset_index(drop=True)
    for column in old.columns:
        if column in {
            "scenario",
            "variant",
            "metric",
            "space",
            "target",
            "reason",
            "boot_failures",
            "post_reason",
        }:
            assert old_rows[column].tolist() == new_rows[column].tolist()
        else:
            np.testing.assert_allclose(
                pd.to_numeric(old_rows[column], errors="coerce").to_numpy(),
                pd.to_numeric(new_rows[column], errors="coerce").to_numpy(),
                rtol=1e-9,
                atol=0,
                equal_nan=True,
            )
    assert new_rows["n_geometry"].isna().all()


def test_pilot3_fixed4_boot_geometry_reuses_point_values(derived_file) -> None:
    """Check pilot 3 fixed4 point values reproduce under boot_geometry (R6)."""
    scenario, cole_base = _pilot3_scenario31(
        derived_file, min_boot_ok=50, s_interval="boot_geometry"
    )
    old = pd.read_csv(derived_file("sim/pilot3_replicates.tsv"), sep="\t", keep_default_na=False)
    config_ids = (8, 10)
    rows, _ = run_replicate(
        scenario,
        0,
        data_rng=np.random.default_rng([31, 0, 0, 20261108]),
        config_ids=config_ids,
        config_rngs=[np.random.default_rng([31, 0, 1 + c, 20261108]) for c in config_ids],
        n_boot=100,
        base_log_expr=cole_base,
    )
    old_rows = old.loc[
        (old["scenario"] == "cole_counts_L70") & (old["replicate"] == 0) & old["space"].eq("fixed4")
    ].reset_index(drop=True)
    new_rows = rows.reset_index(drop=True)
    for column in (
        "truth",
        "truth_pop",
        "estimate",
        "k",
        "boot_ok",
        "boot_sd",
        "boot_scale",
        "boot_lo",
        "boot_hi",
    ):
        np.testing.assert_allclose(
            old_rows[column].to_numpy(dtype=np.float64),
            new_rows[column].to_numpy(dtype=np.float64),
            rtol=1e-9,
            atol=0,
            equal_nan=True,
        )
    for index in (0, 1, 3, 4):
        if old_rows.loc[index, "boot_ok"] >= 50:
            for column in ("post_mean", "post_lo", "post_hi"):
                np.testing.assert_allclose(
                    float(old_rows.loc[index, column]),
                    new_rows.loc[index, column],
                    rtol=1e-9,
                    atol=0,
                )
    assert np.isfinite(new_rows.loc[[2, 5], "n_geometry"]).all()


def test_pilot4_nominal_replicate_matches_all_columns(derived_file) -> None:
    """Check pilot 4 nominal replicate zero across its eight configurations (R7)."""
    calibration = pd.read_csv(
        derived_file("sim/calibration_summary.tsv"), sep="\t", keep_default_na=False
    )
    cole_summary = pd.read_csv(derived_file("sim/cole_counts_base_summary.tsv"), sep="\t")
    scripts_dir = str(Path(__file__).parents[2] / "scripts")
    sys.path.insert(0, scripts_dir)
    try:
        from sim_pilot2 import _scenarios

        scenario = _scenarios(calibration, float(cole_summary.loc[0, "kept_fraction_median"]))[0]
    finally:
        sys.path.pop(0)
    scenario = replace(
        scenario,
        boot_method="stratified_mad",
        min_boot_ok=50,
        s_interval="boot_geometry",
    )
    config_ids = (0, 4, 8, 10, 20, 21, 22, 23)
    rows, _ = run_replicate(
        scenario,
        0,
        data_rng=np.random.default_rng([0, 0, 0, 20261108]),
        config_ids=config_ids,
        config_rngs=[np.random.default_rng([0, 0, 1 + c, 20261108]) for c in config_ids],
        n_boot=100,
    )
    expected = pd.read_csv(
        derived_file("sim/pilot4_replicates.tsv"), sep="\t", keep_default_na=False
    )
    expected = expected.loc[
        (expected["scenario"] == "nominal") & (expected["replicate"] == 0)
    ].reset_index(drop=True)
    actual = rows.reset_index(drop=True)
    for column in expected.columns:
        if column in {
            "scenario",
            "variant",
            "metric",
            "space",
            "target",
            "reason",
            "boot_failures",
            "post_reason",
        }:
            assert expected[column].tolist() == actual[column].tolist()
        else:
            np.testing.assert_allclose(
                pd.to_numeric(expected[column], errors="coerce").to_numpy(),
                pd.to_numeric(actual[column], errors="coerce").to_numpy(),
                rtol=1e-9,
                atol=0,
                equal_nan=True,
            )
