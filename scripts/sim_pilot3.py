"""Run pilot 3 with stage-stratified robust bootstrap diagnostics."""

from __future__ import annotations

from dataclasses import asdict, fields, replace
from time import perf_counter

import numpy as np
import pandas as pd
from sim_pilot2 import PILOT2_SEED
from sim_pilot2 import _scenarios as pilot2_scenarios

from lgi.paths import DERIVED_DIR
from lgi.provenance import start_run
from lgi.simstudy import REPLICATE_COLUMNS, Scenario, run_replicate, summarize
from lgi.tables import write_tsv

PILOT3_SEED = PILOT2_SEED
N_REP = 40
N_BOOT = 100


if __name__ == "__main__":
    output_dir = DERIVED_DIR / "sim"
    calibration_path = output_dir / "calibration_summary.tsv"
    cole_base_path = output_dir / "cole_counts_base.tsv"
    cole_base_summary_path = output_dir / "cole_counts_base_summary.tsv"
    calibration_summary = pd.read_csv(calibration_path, sep="\t", keep_default_na=False)
    cole_base = pd.read_csv(cole_base_path, sep="\t")["base_log_expr"].to_numpy()
    cole_base_summary = pd.read_csv(cole_base_summary_path, sep="\t")
    kept_fraction = float(cole_base_summary.loc[0, "kept_fraction_median"])
    scenarios = [
        replace(scenario, boot_method="stratified_mad")
        for scenario in pilot2_scenarios(calibration_summary, kept_fraction)
    ]
    run = start_run(
        "sim_pilot3",
        {
            "pilot3_seed": PILOT3_SEED,
            "n_rep": N_REP,
            "n_boot": N_BOOT,
            "boot_method": "stratified_mad",
            "seed_scheme": (
                "default_rng([scenario_index, replicate, stream, pilot3_seed]); "
                "stream 0 = data, stream 1 + config_index = config"
            ),
        },
    )
    for path in (calibration_path, cole_base_path, cole_base_summary_path):
        run.add_input(path)

    replicate_frames: list[pd.DataFrame] = []
    runtime_rows: list[dict[str, object]] = []
    for scenario_index, scenario in enumerate(scenarios):
        started = perf_counter()
        for replicate in range(N_REP):
            data_rng = np.random.default_rng([scenario_index, replicate, 0, PILOT3_SEED])
            config_rngs = [
                np.random.default_rng([scenario_index, replicate, 1 + config, PILOT3_SEED])
                for config in range(20)
            ]
            rows, _ = run_replicate(
                scenario,
                replicate,
                data_rng=data_rng,
                config_ids=range(20),
                config_rngs=config_rngs,
                n_boot=N_BOOT,
                base_log_expr=cole_base if scenario_index >= 30 else None,
            )
            replicate_frames.append(rows)
        runtime_rows.append(
            {"scenario": scenario.name, "n_rep": N_REP, "seconds": perf_counter() - started}
        )

    scenario_path = output_dir / "pilot3_scenarios.tsv"
    replicate_path = output_dir / "pilot3_replicates.tsv"
    summary_path = output_dir / "pilot3_summary.tsv"
    runtime_path = output_dir / "pilot3_runtime.tsv"
    scenario_rows = [
        {"index": index, **asdict(scenario)} for index, scenario in enumerate(scenarios)
    ]
    scenario_columns = ["index", *(field.name for field in fields(Scenario))]
    all_replicates = pd.concat(replicate_frames, ignore_index=True)[list(REPLICATE_COLUMNS)]
    write_tsv(pd.DataFrame(scenario_rows, columns=scenario_columns), scenario_path)
    write_tsv(all_replicates, replicate_path)
    write_tsv(summarize(all_replicates), summary_path)
    write_tsv(pd.DataFrame(runtime_rows, columns=["scenario", "n_rep", "seconds"]), runtime_path)

    for path in (scenario_path, replicate_path, summary_path, runtime_path):
        run.add_output(path)
    print(f"run_record: {run.finish()}")
