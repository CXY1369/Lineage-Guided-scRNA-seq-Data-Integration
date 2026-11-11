"""Run the phase-0b2c smoke simulation on its separate seed."""

from __future__ import annotations

from sim_study0b2c import run

from lgi.paths import PROJECT_ROOT
from lgi.vgate_prereg import SMOKE_SEED

SMOKE_DIR = PROJECT_ROOT / "docs" / "impl" / "smoke0b2c"


if __name__ == "__main__":
    run(
        seed=SMOKE_SEED,
        n_rep=3,
        n_boot=60,
        output_dir=SMOKE_DIR,
        runs_dir=SMOKE_DIR / "runs",
        prefix="smoke0b2c",
    )
