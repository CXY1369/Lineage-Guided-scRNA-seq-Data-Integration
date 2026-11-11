"""Evaluate the approved phase-0b2c V gates from simulation tables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from lgi.paths import DERIVED_DIR, RUNS_DIR
from lgi.provenance import start_run
from lgi.tables import write_tsv
from lgi.vgate_prereg import SMOKE_SEED, STUDY_SEED, evaluate, read_tables


def run(
    *,
    expected_seed: int,
    input_dir: Path,
    prefix: str,
    output_dir: Path,
    out_prefix: str,
    runs_dir: Path,
) -> None:
    """Read one study or smoke table set and write every preregistered report table."""
    if expected_seed == STUDY_SEED:
        if output_dir.resolve() != (DERIVED_DIR / "sim").resolve():
            raise ValueError("the study report requires data/derived/sim as output_dir")
    elif expected_seed == SMOKE_SEED:
        if output_dir.resolve().is_relative_to(DERIVED_DIR.resolve()):
            raise ValueError("a smoke report output_dir must be outside data/derived")
    else:
        raise ValueError("unsupported expected_seed")
    tables = read_tables(input_dir, prefix)
    scenarios = tables["scenarios"]
    seeds = pd.unique(scenarios["seed"])
    reps = pd.unique(scenarios["n_rep"])
    if len(seeds) != 1 or int(seeds[0]) != expected_seed:
        raise ValueError("input seed does not match expected_seed")
    if len(reps) != 1:
        raise ValueError("input scenarios have multiple n_rep values")
    n_rep = int(reps[0])
    result = evaluate(
        tables["replicates"],
        tables["pairs"],
        tables["summary"],
        n_rep=n_rep,
        seed=expected_seed,
        make_rng=np.random.default_rng,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    run_record = start_run(
        "vgate_report0b2c" if expected_seed == STUDY_SEED else "vgate_smoke0b2c",
        {"seed": expected_seed, "n_rep": n_rep, "input_prefix": prefix},
    )
    for name in ("scenarios", "replicates", "summary", "pairs"):
        run_record.add_input(input_dir / f"{prefix}_{name}.tsv")
    for name, frame in result.items():
        path = output_dir / f"{out_prefix}_{name}.tsv"
        write_tsv(frame, path)
        run_record.add_output(path)
    print(result["verdicts"].to_string(index=False))
    print(f"run_record: {run_record.finish(runs_dir=runs_dir)}")
    if not result["paired_streams"].empty and result["paired_streams"]["n_mismatch"].gt(0).any():
        raise SystemExit(1)


if __name__ == "__main__":
    run(
        expected_seed=STUDY_SEED,
        input_dir=DERIVED_DIR / "sim",
        prefix="study0b2c",
        output_dir=DERIVED_DIR / "sim",
        out_prefix="vgate0b2c",
        runs_dir=RUNS_DIR,
    )
