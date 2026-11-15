"""Evaluate the phase-0b2c smoke V gates."""

from __future__ import annotations

from sim_smoke0b2c import SMOKE_DIR
from vgate_report0b2c import run

from lgi.vgate_prereg import SMOKE_SEED

if __name__ == "__main__":
    run(
        expected_seed=SMOKE_SEED,
        input_dir=SMOKE_DIR,
        prefix="smoke0b2c",
        output_dir=SMOKE_DIR,
        out_prefix="vgate0b2c_smoke",
        runs_dir=SMOKE_DIR / "runs",
    )
