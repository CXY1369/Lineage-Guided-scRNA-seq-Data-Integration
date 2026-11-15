"""Run the phase-0b3 smoke diagnosis without arguments."""

from __future__ import annotations

from pathlib import Path

from diag0b3 import DIAG_SMOKE_SEED, run

if __name__ == "__main__":
    run(
        seed=DIAG_SMOKE_SEED,
        n_rep=3,
        n_boot=60,
        output_dir=Path("docs/impl/smoke0b3"),
        runs_dir=Path("docs/impl/smoke0b3"),
        prefix="smoke0b3",
    )
