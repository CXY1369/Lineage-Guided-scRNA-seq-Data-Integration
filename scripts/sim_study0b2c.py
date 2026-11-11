"""Run the preregistered phase-0b2c simulation study or its smoke variant."""

from __future__ import annotations

from dataclasses import asdict, fields
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from lgi.paths import DERIVED_DIR, RUNS_DIR
from lgi.provenance import start_run
from lgi.simstudy import (
    PAIR_COLUMNS,
    REPLICATE_COLUMNS,
    Scenario,
    run_pair_replicate,
    run_replicate,
    summarize,
)
from lgi.tables import write_tsv
from lgi.vgate_prereg import SMOKE_SEED, STUDY_SEED, study_plan


def _check_route(seed: int, output_dir: Path) -> None:
    """Validate the seed/output pairing before any simulation or write."""
    derived_sim = DERIVED_DIR / "sim"
    if seed == STUDY_SEED:
        if output_dir.resolve() != derived_sim.resolve():
            raise ValueError("the study seed requires data/derived/sim as output_dir")
    elif output_dir.resolve().is_relative_to(DERIVED_DIR.resolve()):
        raise ValueError("a smoke output_dir must be outside data/derived")
    elif seed != SMOKE_SEED:
        raise ValueError(f"unsupported seed {seed}")


def _inputs() -> tuple[Path, Path, Path]:
    """Return the calibration and Cole input paths."""
    directory = DERIVED_DIR / "sim"
    return (
        directory / "calibration_summary.tsv",
        directory / "cole_counts_base.tsv",
        directory / "cole_counts_base_summary.tsv",
    )


def run(
    *, seed: int, n_rep: int, n_boot: int, output_dir: Path, runs_dir: Path, prefix: str
) -> None:
    """Run every single and paired plan item and write the simulation tables."""
    _check_route(seed, output_dir)
    calibration_path, cole_path, cole_summary_path = _inputs()
    calibration_summary = pd.read_csv(calibration_path, sep="\t", keep_default_na=False)
    cole_base = pd.read_csv(cole_path, sep="\t")["base_log_expr"].to_numpy()
    from sim_pilot2 import _scenarios as pilot2_scenarios

    plan = study_plan(
        pilot2_scenarios(
            calibration_summary,
            float(pd.read_csv(cole_summary_path, sep="\t").loc[0, "kept_fraction_median"]),
        ),
        cole_base,
    )
    run_record = start_run(
        prefix,
        {
            "seed": seed,
            "n_rep": n_rep,
            "n_boot": n_boot,
            "mode": "study" if seed == STUDY_SEED else "smoke",
            "seed_scheme": (
                "default_rng([stream_index, replicate, stream, seed]); stream 0=data, "
                "1 + config_id=single/A config, 1001 + config_id=B config"
            ),
            "single_config_ids": (0, 4, 8, 10, 20, 21, 22, 23),
            "other_single_config_ids": (8, 10, 20, 21, 22, 23),
            "pair_config_ids": (8, 10),
        },
    )
    for path in (calibration_path, cole_path, cole_summary_path):
        run_record.add_input(path)

    single_frames: list[pd.DataFrame] = []
    pair_frames: list[pd.DataFrame] = []
    scenario_rows: list[dict[str, object]] = []
    runtime_rows: list[dict[str, object]] = []
    pair_runtime: dict[int, tuple[float, int]] = {}
    for item in plan:
        started = perf_counter()
        if item.kind == "single":
            scenario = item.scenario
            assert isinstance(scenario, Scenario)
            for replicate in range(n_rep):
                data_rng = np.random.default_rng([item.stream_index, replicate, 0, seed])
                config_rngs = [
                    np.random.default_rng([item.stream_index, replicate, 1 + config_id, seed])
                    for config_id in item.config_ids
                ]
                rows, _ = run_replicate(
                    scenario,
                    replicate,
                    data_rng=data_rng,
                    config_ids=item.config_ids,
                    config_rngs=config_rngs,
                    n_boot=n_boot,
                    base_log_expr=item.base_log_expr,
                )
                single_frames.append(rows)
            scenario_rows.append(
                {
                    "index": item.index,
                    "stream_index": item.stream_index,
                    "set": item.set,
                    "pair": "",
                    "dataset": "",
                    "pair_platform": "",
                    "offset": np.nan,
                    "seed": seed,
                    "n_rep": n_rep,
                    "n_boot": n_boot,
                    **asdict(scenario),
                }
            )
            runtime_rows.append(
                {
                    "index": item.index,
                    "pair": "",
                    "dataset": "",
                    "scenario": scenario.name,
                    "n_rep": n_rep,
                    "seconds": perf_counter() - started,
                }
            )
        else:
            pair = item.scenario
            assert hasattr(pair, "a")
            for replicate in range(n_rep):
                data_rng = np.random.default_rng([item.stream_index, replicate, 0, seed])
                config_rngs_a = [
                    np.random.default_rng([item.stream_index, replicate, 1 + config_id, seed])
                    for config_id in item.config_ids
                ]
                config_rngs_b = [
                    np.random.default_rng([item.stream_index, replicate, 1001 + config_id, seed])
                    for config_id in item.config_ids
                ]
                pair_frames.append(
                    run_pair_replicate(
                        pair,
                        replicate,
                        data_rng=data_rng,
                        config_ids=item.config_ids,
                        config_rngs_a=config_rngs_a,
                        config_rngs_b=config_rngs_b,
                        n_boot=n_boot,
                        base_log_expr_a=item.base_log_expr_a,
                        base_log_expr_b=item.base_log_expr_b,
                    )
                )
            elapsed, count = pair_runtime.get(item.index, (0.0, 0))
            pair_runtime[item.index] = (elapsed + perf_counter() - started, count + 1)
            for dataset, scenario in (("A", pair.a), ("B", pair.b)):
                scenario_rows.append(
                    {
                        "index": item.index,
                        "stream_index": item.stream_index,
                        "set": item.set,
                        "pair": pair.name,
                        "dataset": dataset,
                        "pair_platform": item.platform,
                        "offset": item.offset,
                        "seed": seed,
                        "n_rep": n_rep,
                        "n_boot": n_boot,
                        **asdict(scenario),
                    }
                )

    for item in plan:
        if item.kind == "pair" and item.index in pair_runtime:
            elapsed, count = pair_runtime[item.index]
            if count == 1 or not any(row["index"] == item.index for row in runtime_rows):
                pair = item.scenario
                runtime_rows.append(
                    {
                        "index": item.index,
                        "pair": pair.name,
                        "dataset": "",
                        "scenario": pair.name,
                        "n_rep": n_rep,
                        "seconds": elapsed,
                    }
                )

    output_dir.mkdir(parents=True, exist_ok=True)
    scenarios_path = output_dir / f"{prefix}_scenarios.tsv"
    replicates_path = output_dir / f"{prefix}_replicates.tsv"
    summary_path = output_dir / f"{prefix}_summary.tsv"
    pairs_path = output_dir / f"{prefix}_pairs.tsv"
    runtime_path = output_dir / f"{prefix}_runtime.tsv"
    scenario_columns = [
        "index",
        "stream_index",
        "set",
        "pair",
        "dataset",
        "pair_platform",
        "offset",
        "seed",
        "n_rep",
        "n_boot",
        *(field.name for field in fields(Scenario)),
    ]
    all_replicates = pd.concat(single_frames, ignore_index=True)[list(REPLICATE_COLUMNS)]
    all_pairs = pd.concat(pair_frames, ignore_index=True)[list(PAIR_COLUMNS)]
    write_tsv(pd.DataFrame(scenario_rows, columns=scenario_columns), scenarios_path)
    write_tsv(all_replicates, replicates_path)
    write_tsv(summarize(all_replicates), summary_path)
    write_tsv(all_pairs, pairs_path)
    write_tsv(
        pd.DataFrame(
            runtime_rows,
            columns=["index", "pair", "dataset", "scenario", "n_rep", "seconds"],
        ),
        runtime_path,
    )
    for path in (scenarios_path, replicates_path, summary_path, pairs_path, runtime_path):
        run_record.add_output(path)
    print(f"run_record: {run_record.finish(runs_dir=runs_dir)}")


if __name__ == "__main__":
    run(
        seed=STUDY_SEED,
        n_rep=60,
        n_boot=100,
        output_dir=DERIVED_DIR / "sim",
        runs_dir=RUNS_DIR,
        prefix="study0b2c",
    )
