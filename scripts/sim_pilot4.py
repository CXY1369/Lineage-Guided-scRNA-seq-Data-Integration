"""Run the phase 0b2b single- and two-dataset pilot."""

from __future__ import annotations

from dataclasses import asdict, fields, replace
from time import perf_counter

import numpy as np
import pandas as pd
from sim_pilot2 import PILOT2_SEED
from sim_pilot2 import _scenarios as pilot2_scenarios

from lgi.paths import DERIVED_DIR
from lgi.provenance import start_run
from lgi.simstudy import (
    PAIR_COLUMNS,
    REPLICATE_COLUMNS,
    PairScenario,
    Scenario,
    run_pair_replicate,
    run_replicate,
    summarize,
)
from lgi.tables import write_tsv
from lgi.vgates import pairing_table

PILOT4_SEED = PILOT2_SEED
N_REP = 40
N_BOOT = 100
SINGLE_CONFIG_IDS = (0, 4, 8, 10, 20, 21, 22, 23)
PAIR_CONFIG_IDS = (8, 10)
SINGLE_INDICES = (0, 27, 30, 31, 32, 4, 5, 33)
PAIR_INDICES = (34, 35, 36)


def _single_scenarios(all_scenarios: list[Scenario]) -> list[tuple[int, Scenario]]:
    """Build the eight pilot 4 single-dataset scenarios."""
    return [
        (
            index,
            replace(
                all_scenarios[index],
                boot_method="stratified_mad",
                min_boot_ok=50,
                s_interval="boot_geometry",
            ),
        )
        for index in SINGLE_INDICES
    ]


def _pair_scenarios(all_scenarios: list[Scenario]) -> list[tuple[int, PairScenario]]:
    """Build the three forced-offset paired scenarios."""
    nominal = all_scenarios[0]
    cole = all_scenarios[30]
    pairs = []
    for index, offset in zip(PAIR_INDICES, (0.0, 0.1, 0.2), strict=True):
        a = replace(
            nominal,
            window_centre_spread=0.1,
            boot_method="stratified_mad",
            min_boot_ok=50,
            s_interval="boot_geometry",
        )
        b = replace(
            cole,
            window_centre_spread=0.1,
            prior_shift=offset,
            boot_method="stratified_mad",
            min_boot_ok=50,
            s_interval="boot_geometry",
        )
        pairs.append((index, PairScenario(f"pair_d{int(offset * 100)}", a, b, offset)))
    return pairs


if __name__ == "__main__":
    output_dir = DERIVED_DIR / "sim"
    calibration_path = output_dir / "calibration_summary.tsv"
    cole_base_path = output_dir / "cole_counts_base.tsv"
    cole_base_summary_path = output_dir / "cole_counts_base_summary.tsv"
    calibration_summary = pd.read_csv(calibration_path, sep="\t", keep_default_na=False)
    cole_base = pd.read_csv(cole_base_path, sep="\t")["base_log_expr"].to_numpy()
    cole_base_summary = pd.read_csv(cole_base_summary_path, sep="\t")
    kept_fraction = float(cole_base_summary.loc[0, "kept_fraction_median"])
    all_scenarios = pilot2_scenarios(calibration_summary, kept_fraction)
    singles = _single_scenarios(all_scenarios)
    pairs = _pair_scenarios(all_scenarios)

    run = start_run(
        "sim_pilot4",
        {
            "pilot4_seed": PILOT4_SEED,
            "n_rep": N_REP,
            "n_boot": N_BOOT,
            "single_config_ids": SINGLE_CONFIG_IDS,
            "pair_config_ids": PAIR_CONFIG_IDS,
            "boot_method": "stratified_mad",
            "min_boot_ok": 50,
            "s_interval": "boot_geometry",
            "seed_scheme": (
                "default_rng([scenario_index, replicate, stream, pilot4_seed]); "
                "stream 0 = data, 1 + config_id = single/A config, "
                "1001 + config_id = B config"
            ),
        },
    )
    for path in (calibration_path, cole_base_path, cole_base_summary_path):
        run.add_input(path)

    single_replicate_frames: list[pd.DataFrame] = []
    pair_frames: list[pd.DataFrame] = []
    runtime_rows: list[dict[str, object]] = []
    for scenario_index, scenario in singles:
        started = perf_counter()
        for replicate in range(N_REP):
            data_rng = np.random.default_rng([scenario_index, replicate, 0, PILOT4_SEED])
            config_rngs = [
                np.random.default_rng([scenario_index, replicate, 1 + config, PILOT4_SEED])
                for config in SINGLE_CONFIG_IDS
            ]
            rows, _ = run_replicate(
                scenario,
                replicate,
                data_rng=data_rng,
                config_ids=SINGLE_CONFIG_IDS,
                config_rngs=config_rngs,
                n_boot=N_BOOT,
                base_log_expr=cole_base if scenario.counts_base == "cole" else None,
            )
            single_replicate_frames.append(rows)
        runtime_rows.append(
            {"scenario": scenario.name, "n_rep": N_REP, "seconds": perf_counter() - started}
        )

    for scenario_index, pair in pairs:
        started = perf_counter()
        for replicate in range(N_REP):
            data_rng = np.random.default_rng([scenario_index, replicate, 0, PILOT4_SEED])
            config_rngs_a = [
                np.random.default_rng([scenario_index, replicate, 1 + config, PILOT4_SEED])
                for config in PAIR_CONFIG_IDS
            ]
            config_rngs_b = [
                np.random.default_rng([scenario_index, replicate, 1001 + config, PILOT4_SEED])
                for config in PAIR_CONFIG_IDS
            ]
            pair_frames.append(
                run_pair_replicate(
                    pair,
                    replicate,
                    data_rng=data_rng,
                    config_ids=PAIR_CONFIG_IDS,
                    config_rngs_a=config_rngs_a,
                    config_rngs_b=config_rngs_b,
                    n_boot=N_BOOT,
                    base_log_expr_b=cole_base,
                )
            )
        runtime_rows.append(
            {"scenario": pair.name, "n_rep": N_REP, "seconds": perf_counter() - started}
        )

    scenario_rows: list[dict[str, object]] = []
    for index, scenario in singles:
        scenario_rows.append({"index": index, "pair": "", "dataset": "", **asdict(scenario)})
    for index, pair in pairs:
        scenario_rows.extend(
            [
                {"index": index, "pair": pair.name, "dataset": "A", **asdict(pair.a)},
                {"index": index, "pair": pair.name, "dataset": "B", **asdict(pair.b)},
            ]
        )
    scenario_columns = ["index", "pair", "dataset", *(field.name for field in fields(Scenario))]
    replicate_frame = pd.concat(single_replicate_frames, ignore_index=True)[list(REPLICATE_COLUMNS)]
    pair_frame = pd.concat(pair_frames, ignore_index=True)[list(PAIR_COLUMNS)]
    pairing_frame = pairing_table(pair_frame)

    scenario_path = output_dir / "pilot4_scenarios.tsv"
    replicate_path = output_dir / "pilot4_replicates.tsv"
    summary_path = output_dir / "pilot4_summary.tsv"
    pairs_path = output_dir / "pilot4_pairs.tsv"
    pairing_path = output_dir / "pilot4_pairing.tsv"
    runtime_path = output_dir / "pilot4_runtime.tsv"
    write_tsv(pd.DataFrame(scenario_rows, columns=scenario_columns), scenario_path)
    write_tsv(replicate_frame, replicate_path)
    write_tsv(summarize(replicate_frame), summary_path)
    write_tsv(pair_frame, pairs_path)
    write_tsv(pairing_frame, pairing_path)
    write_tsv(pd.DataFrame(runtime_rows, columns=["scenario", "n_rep", "seconds"]), runtime_path)

    for path in (
        scenario_path,
        replicate_path,
        summary_path,
        pairs_path,
        pairing_path,
        runtime_path,
    ):
        run.add_output(path)
    print(f"run_record: {run.finish()}")
