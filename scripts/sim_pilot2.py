"""Run the 34-scenario, 20-configuration phase 0b2a2 pilot."""

from __future__ import annotations

from dataclasses import asdict, fields, replace
from time import perf_counter

import numpy as np
import pandas as pd
from sim_pilot import _scenarios as pilot_scenarios

from lgi.paths import DERIVED_DIR
from lgi.provenance import start_run
from lgi.simstudy import REPLICATE_COLUMNS, Scenario, run_replicate, summarize
from lgi.tables import write_tsv

PILOT2_SEED = 20261108
N_REP = 40
N_BOOT = 100
SPREAD = 0.2


def _scenarios(calibration_summary: pd.DataFrame, kept_fraction: float) -> list[Scenario]:
    """Build the 30 varying-window scenarios and four Cole counts scenarios."""
    base = pilot_scenarios(calibration_summary)
    varying = [replace(scenario, window_centre_spread=SPREAD) for scenario in base]
    cole_depth = float(
        _calibration_row(calibration_summary, "cole")["depth_median"] * kept_fraction
    )
    nominal = base[0]
    varying.extend(
        [
            replace(
                nominal,
                name="cole_counts_L47",
                platform="counts",
                counts_base="cole",
                counts_sigma=0.5,
                depth_median=cole_depth,
                window_centre_spread=SPREAD,
            ),
            replace(
                nominal,
                name="cole_counts_L70",
                platform="counts",
                counts_base="cole",
                counts_sigma=0.5,
                depth_median=cole_depth,
                segment_length=70.0,
                window_centre_spread=SPREAD,
            ),
            replace(
                nominal,
                name="cole_counts_L110",
                platform="counts",
                counts_base="cole",
                counts_sigma=0.5,
                depth_median=cole_depth,
                segment_length=110.0,
                window_centre_spread=SPREAD,
            ),
            replace(
                nominal,
                name="cole_counts_L70_theta10",
                platform="counts",
                counts_base="cole",
                counts_sigma=0.5,
                depth_median=cole_depth,
                segment_length=70.0,
                divergence_deg=10.0,
                window_centre_spread=SPREAD,
            ),
        ]
    )
    if len(varying) != 34:
        raise ValueError(f"pilot2 scenario grid has {len(varying)} rows, expected 34")
    return varying


def _calibration_row(summary: pd.DataFrame, dataset: str) -> pd.Series:
    """Return one dataset row from the calibration summary."""
    matches = summary.loc[summary["dataset"].astype(str) == dataset]
    if len(matches) != 1:
        raise ValueError(f"calibration summary has {len(matches)} rows for {dataset!r}")
    return matches.iloc[0]


def _calibration_comparison(
    calibration: pd.DataFrame, scenarios: list[Scenario], real: pd.Series
) -> pd.DataFrame:
    """Compare Cole-based simulated calibration values with the real Cole row."""
    rows: list[dict[str, object]] = []
    for scenario_index in range(30, 34):
        scenario_name = scenarios[scenario_index].name
        scenario_rows = calibration.loc[
            (calibration["scenario"] == scenario_name) & (calibration["reason"] == "")
        ]
        for statistic in ("child_median", "sister_median", "zero_fraction"):
            values = scenario_rows[statistic].to_numpy(dtype=np.float64)
            values = values[np.isfinite(values)]
            if values.size:
                sim_median = float(np.median(values))
                sim_q25, sim_q75 = np.quantile(values, [0.25, 0.75], method="linear")
                sim_q25 = float(sim_q25)
                sim_q75 = float(sim_q75)
            else:
                sim_median = sim_q25 = sim_q75 = np.nan
            real_value = float(real[statistic])
            rows.append(
                {
                    "scenario": scenario_name,
                    "statistic": statistic,
                    "real": real_value,
                    "n_ok": int(values.size),
                    "sim_median": sim_median,
                    "sim_q25": sim_q25,
                    "sim_q75": sim_q75,
                    "difference": sim_median - real_value,
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "scenario",
            "statistic",
            "real",
            "n_ok",
            "sim_median",
            "sim_q25",
            "sim_q75",
            "difference",
        ],
    )


if __name__ == "__main__":
    output_dir = DERIVED_DIR / "sim"
    calibration_path = output_dir / "calibration_summary.tsv"
    cole_base_path = output_dir / "cole_counts_base.tsv"
    cole_base_summary_path = output_dir / "cole_counts_base_summary.tsv"
    calibration_summary = pd.read_csv(calibration_path, sep="\t", keep_default_na=False)
    cole_base = pd.read_csv(cole_base_path, sep="\t")["base_log_expr"].to_numpy()
    cole_base_summary = pd.read_csv(cole_base_summary_path, sep="\t")
    kept_fraction = float(cole_base_summary.loc[0, "kept_fraction_median"])
    scenarios = _scenarios(calibration_summary, kept_fraction)
    run = start_run(
        "sim_pilot2",
        {
            "pilot2_seed": PILOT2_SEED,
            "n_rep": N_REP,
            "n_boot": N_BOOT,
            "spread": SPREAD,
            "seed_scheme": (
                "default_rng([scenario_index, replicate, stream, pilot2_seed]); "
                "stream 0 = data, stream 1 + config_index = config"
            ),
        },
    )
    for path in (calibration_path, cole_base_path, cole_base_summary_path):
        run.add_input(path)

    replicate_frames: list[pd.DataFrame] = []
    calibration_rows: list[dict[str, object]] = []
    runtime_rows: list[dict[str, object]] = []
    for scenario_index, scenario in enumerate(scenarios):
        started = perf_counter()
        for replicate in range(N_REP):
            data_rng = np.random.default_rng([scenario_index, replicate, 0, PILOT2_SEED])
            config_rngs = [
                np.random.default_rng([scenario_index, replicate, 1 + config, PILOT2_SEED])
                for config in range(20)
            ]
            rows, calibration = run_replicate(
                scenario,
                replicate,
                data_rng=data_rng,
                config_ids=range(20),
                config_rngs=config_rngs,
                n_boot=N_BOOT,
                base_log_expr=cole_base if scenario_index >= 30 else None,
            )
            replicate_frames.append(rows)
            calibration_rows.append(calibration)
        runtime_rows.append(
            {"scenario": scenario.name, "n_rep": N_REP, "seconds": perf_counter() - started}
        )

    scenario_path = output_dir / "pilot2_scenarios.tsv"
    replicate_path = output_dir / "pilot2_replicates.tsv"
    calibration_output_path = output_dir / "pilot2_sim_calibration.tsv"
    summary_path = output_dir / "pilot2_summary.tsv"
    comparison_path = output_dir / "pilot2_calibration_comparison.tsv"
    runtime_path = output_dir / "pilot2_runtime.tsv"

    scenario_rows = [
        {"index": index, **asdict(scenario)} for index, scenario in enumerate(scenarios)
    ]
    scenario_columns = ["index", *(field.name for field in fields(Scenario))]
    all_replicates = pd.concat(replicate_frames, ignore_index=True)[list(REPLICATE_COLUMNS)]
    calibration_columns = [
        "scenario",
        "replicate",
        "reason",
        "centre_g0",
        "centre_g1",
        "centre_g2",
        "centre_g3",
        "n_cells",
        "n_genes_kept",
        "n_genes_calib",
        "child_median",
        "sister_median",
        "zero_fraction",
    ]
    calibration_frame = pd.DataFrame(calibration_rows, columns=calibration_columns)
    write_tsv(pd.DataFrame(scenario_rows, columns=scenario_columns), scenario_path)
    write_tsv(all_replicates, replicate_path)
    write_tsv(calibration_frame, calibration_output_path)
    write_tsv(summarize(all_replicates), summary_path)
    write_tsv(
        _calibration_comparison(
            calibration_frame, scenarios, _calibration_row(calibration_summary, "cole")
        ),
        comparison_path,
    )
    write_tsv(pd.DataFrame(runtime_rows, columns=["scenario", "n_rep", "seconds"]), runtime_path)

    for path in (
        scenario_path,
        replicate_path,
        calibration_output_path,
        summary_path,
        comparison_path,
        runtime_path,
    ):
        run.add_output(path)
    print(f"run_record: {run.finish()}")
