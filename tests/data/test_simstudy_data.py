"""Reproducibility data test for the 0b2a nominal pilot row."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lgi.simstudy import REPLICATE_COLUMNS, run_replicate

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
        config_rngs=[np.random.default_rng([0, 0, 1 + c, 20261107]) for c in range(16)],
        n_boot=100,
    )
    old_rows = old.loc[(old["scenario"] == "nominal") & (old["replicate"] == 0)].reset_index(
        drop=True
    )
    new_rows = rows.iloc[:24].reset_index(drop=True)
    for column in old.columns:
        if column in {"scenario", "variant", "metric", "target", "reason", "boot_failures", "post_reason"}:
            assert old_rows[column].tolist() == new_rows[column].tolist()
        else:
            old_values = pd.to_numeric(old_rows[column], errors="coerce").to_numpy()
            new_values = pd.to_numeric(new_rows[column], errors="coerce").to_numpy()
            np.testing.assert_allclose(old_values, new_values, rtol=1e-9, atol=0, equal_nan=True)
