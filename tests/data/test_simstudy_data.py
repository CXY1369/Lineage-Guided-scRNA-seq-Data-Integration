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
