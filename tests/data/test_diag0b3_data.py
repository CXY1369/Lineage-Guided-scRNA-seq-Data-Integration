"""Check phase-0b3 log1p fidelity against the committed 0b2c study rows."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lgi import simstudy
from lgi.paths import DERIVED_DIR
from lgi.vgate_prereg import STUDY_SEED, study_plan

pytestmark = pytest.mark.data


def _compare_columns(
    actual: pd.DataFrame, expected: pd.DataFrame, columns: tuple[str, ...]
) -> None:
    """Compare selected raw-table columns at the specified TSV precision."""
    string_columns = {
        "scenario",
        "pair",
        "dataset",
        "variant",
        "metric",
        "space",
        "target",
        "reason",
        "boot_failures",
        "post_reason",
    }
    for column in columns:
        if column in string_columns:
            assert actual[column].tolist() == expected[column].tolist(), column
        else:
            np.testing.assert_allclose(
                pd.to_numeric(actual[column], errors="coerce").to_numpy(dtype=np.float64),
                pd.to_numeric(expected[column], errors="coerce").to_numpy(dtype=np.float64),
                rtol=1e-9,
                atol=0,
                equal_nan=True,
                err_msg=column,
            )


def _study_inputs() -> tuple[list[simstudy.Scenario], np.ndarray]:
    """Load the existing 0b2c scenario grid and Cole baseline."""
    calibration_path = DERIVED_DIR / "sim" / "calibration_summary.tsv"
    cole_path = DERIVED_DIR / "sim" / "cole_counts_base.tsv"
    cole_summary_path = DERIVED_DIR / "sim" / "cole_counts_base_summary.tsv"
    if not all(path.is_file() for path in (calibration_path, cole_path, cole_summary_path)):
        pytest.skip("0b2c derived inputs are absent")
    calibration = pd.read_csv(calibration_path, sep="\t", keep_default_na=False)
    cole_base = pd.read_csv(cole_path, sep="\t")["base_log_expr"].to_numpy()
    kept_fraction = float(pd.read_csv(cole_summary_path, sep="\t").loc[0, "kept_fraction_median"])
    scripts_dir = str(Path(__file__).parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from sim_pilot2 import _scenarios as pilot2_scenarios

    return pilot2_scenarios(calibration, kept_fraction), cole_base


def test_diag0b3_reproduces_0b2c_log1p_rows() -> None:
    """Reproduce the specified L70 and P110 rows from the 0b2c study (T3.2)."""
    scenarios, cole_base = _study_inputs()
    import diag0b3 as script

    plan = study_plan(scenarios, cole_base)
    l70 = next(
        item for item in plan if item.kind == "single" and item.scenario.name == "cole_counts_L70"
    )
    p110 = next(
        item
        for item in plan
        if item.kind == "pair" and item.set == "pair" and item.scenario.name == "P110_d0"
    )
    assert l70.stream_index == 31
    assert p110.scenario.name == "P110_d0"
    assert p110.stream_index == 42

    expected_replicates = pd.read_csv(
        DERIVED_DIR / "sim" / "study0b2c_replicates.tsv",
        sep="\t",
        keep_default_na=False,
    )
    generated_replicates: list[pd.DataFrame] = []
    for replicate in (0, 1):
        data_rng = np.random.default_rng([31, replicate, 0, STUDY_SEED])
        rep = script.simulate_counts_replicate(
            l70.scenario,
            rng=data_rng,
            base_log_expr=cole_base,
        )
        generated_replicates.append(
            script._analyze_counts_replicate(
                rep,
                l70.scenario,
                stream_index=31,
                replicate=replicate,
                seed=STUDY_SEED,
                n_boot=100,
            ).loc[lambda frame: frame["arm"] == "log1p", simstudy.REPLICATE_COLUMNS]
        )
    actual_replicates = pd.concat(generated_replicates, ignore_index=True)
    expected_replicates = expected_replicates.loc[
        (expected_replicates["scenario"] == "cole_counts_L70")
        & expected_replicates["replicate"].isin((0, 1))
        & expected_replicates["variant"].isin(("within", "next_generation"))
        & (expected_replicates["metric"] == "noise_shrink")
        & (expected_replicates["space"] == "fixed4")
    ].reset_index(drop=True)
    _compare_columns(actual_replicates, expected_replicates, simstudy.REPLICATE_COLUMNS)

    expected_pairs = pd.read_csv(
        DERIVED_DIR / "sim" / "study0b2c_pairs.tsv",
        sep="\t",
        keep_default_na=False,
    )
    pair = p110.scenario
    actual_pairs = script._run_pair_replicate(
        pair,
        stream_index=42,
        replicate=0,
        seed=STUDY_SEED,
        n_boot=100,
        base_log_expr=cole_base,
    )
    actual_pairs = actual_pairs.loc[
        actual_pairs["arm"].eq("gaussian") | actual_pairs["arm"].eq("log1p")
    ].drop(columns=["arm"])
    expected_pairs = expected_pairs.loc[
        (expected_pairs["pair"] == "P110_d0")
        & (expected_pairs["replicate"] == 0)
        & expected_pairs["variant"].isin(("within", "next_generation"))
        & (expected_pairs["metric"] == "noise_shrink")
        & (expected_pairs["space"] == "fixed4")
    ].reset_index(drop=True)
    _compare_columns(actual_pairs, expected_pairs, simstudy.PAIR_COLUMNS)
