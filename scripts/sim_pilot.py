"""Run the 30-scenario pilot for the phase 0b2a simulation study."""

from __future__ import annotations

from dataclasses import asdict, fields, replace
from time import perf_counter

import numpy as np
import pandas as pd

from lgi.paths import DERIVED_DIR
from lgi.provenance import start_run
from lgi.simstudy import REPLICATE_COLUMNS, Scenario, run_replicate, summarize
from lgi.tables import write_tsv

PILOT_SEED = 20261107
N_REP = 20
N_BOOT = 100


def _calibration_row(summary: pd.DataFrame, dataset: str) -> pd.Series:
    """Return one dataset row from the calibration summary."""
    matches = summary.loc[summary["dataset"].astype(str) == dataset]
    if len(matches) != 1:
        raise ValueError(f"calibration summary has {len(matches)} rows for {dataset!r}")
    return matches.iloc[0]


def _scenarios(summary: pd.DataFrame) -> list[Scenario]:
    """Build the nominal scenario and the 29 frozen pilot replacements."""
    cole = _calibration_row(summary, "cole")
    tintori = _calibration_row(summary, "tintori")
    nominal = Scenario(
        name="nominal",
        n_genes=int(cole["n_genes_kept"]),
        segment_length=float(cole["child_median"]),
        divergence_deg=30.0,
        curvature=0.2,
        n_units=5,
        window_width=0.3,
        drop_prob=0.0,
        platform="gaussian",
        affine_log_sd=0.7,
        counts_sigma=0.2,
        depth_median=float(cole["depth_median"]),
        depth_log_sd=float(cole["depth_log_sd"]),
        dispersion=float(cole["dispersion_median"]),
        zero_inflation=0.0,
        bias_magnitude=0.0,
        bias_gene_fraction=0.0,
        corruption="none",
        corruption_prob=0.0,
        prior_shift=0.0,
        prior_width_scale=1.0,
        prior_speed_ratio=1.0,
        window_centre_spread=0.0,
        counts_base="normal",
        boot_method="pooled_sd",
        min_boot_ok=2,
        s_interval="tau_only",
    )
    changes: list[tuple[str, dict[str, object]]] = [
        ("nominal", {}),
        ("L_half", {"segment_length": nominal.segment_length * 0.5}),
        ("L_double", {"segment_length": nominal.segment_length * 2}),
        ("L_200", {"segment_length": 200.0}),
        ("theta_0", {"divergence_deg": 0.0}),
        ("theta_10", {"divergence_deg": 10.0}),
        ("theta_60", {"divergence_deg": 60.0}),
        ("units_3", {"n_units": 3}),
        ("units_10", {"n_units": 10}),
        ("units_20", {"n_units": 20}),
        ("curv_0", {"curvature": 0.0}),
        ("curv_0.5", {"curvature": 0.5}),
        ("window_0.1", {"window_width": 0.1}),
        ("window_0.6", {"window_width": 0.6}),
        ("drop_0.2", {"drop_prob": 0.2}),
        ("nonprop", {"platform": "gaussian_nonprop"}),
        ("counts", {"platform": "counts"}),
        ("counts_sigma_0.5", {"platform": "counts", "counts_sigma": 0.5}),
        ("counts_zi_0.2", {"platform": "counts", "zero_inflation": 0.2}),
        ("state_bias", {"bias_magnitude": 1.0, "bias_gene_fraction": 0.1}),
        ("swap_0.5", {"corruption": "swap", "corruption_prob": 0.5}),
        ("shuffle", {"corruption": "shuffle"}),
        ("contaminate_0.2", {"corruption": "contaminate", "corruption_prob": 0.2}),
        ("prior_shift_0.1", {"prior_shift": 0.1}),
        ("prior_width_0.5", {"prior_width_scale": 0.5}),
        ("prior_width_2", {"prior_width_scale": 2.0}),
        ("prior_speed_true", {"prior_speed_ratio": 1 / np.cos(np.deg2rad(30.0))}),
        (
            "tintori_like",
            {
                "n_genes": int(tintori["n_genes_kept"]),
                "segment_length": float(tintori["child_median"]),
            },
        ),
        (
            "stress_counts_drop_curv",
            {"platform": "counts", "zero_inflation": 0.2, "drop_prob": 0.2, "curvature": 0.5},
        ),
        (
            "stress_units3_contaminate",
            {"n_units": 3, "corruption": "contaminate", "corruption_prob": 0.2},
        ),
    ]
    if len(changes) != 30:
        raise ValueError(f"pilot scenario grid has {len(changes)} rows, expected 30")
    return [replace(nominal, name=name, **values) for name, values in changes]


if __name__ == "__main__":
    calibration_path = DERIVED_DIR / "sim/calibration_summary.tsv"
    calibration_summary = pd.read_csv(calibration_path, sep="\t", keep_default_na=False)
    scenarios = _scenarios(calibration_summary)
    run = start_run(
        "sim_pilot",
        {
            "pilot_seed": PILOT_SEED,
            "n_rep": N_REP,
            "n_boot": N_BOOT,
            "seed_scheme": (
                "default_rng([scenario_index, replicate, stream, pilot_seed]); "
                "stream 0 = data, 1 + config_index = config"
            ),
            "min_boot_ok": 2,
        },
    )
    run.add_input(calibration_path)

    replicate_frames: list[pd.DataFrame] = []
    calibration_rows: list[dict[str, object]] = []
    runtime_rows: list[dict[str, object]] = []
    for scenario_index, scenario in enumerate(scenarios):
        started = perf_counter()
        for replicate in range(N_REP):
            data_rng = np.random.default_rng([scenario_index, replicate, 0, PILOT_SEED])
            config_rngs = [
                np.random.default_rng([scenario_index, replicate, 1 + config, PILOT_SEED])
                for config in range(20)
            ]
            rows, calibration = run_replicate(
                scenario,
                replicate,
                data_rng=data_rng,
                config_ids=range(20),
                config_rngs=config_rngs,
                n_boot=N_BOOT,
            )
            replicate_frames.append(rows)
            calibration_rows.append(calibration)
        runtime_rows.append(
            {"scenario": scenario.name, "n_rep": N_REP, "seconds": perf_counter() - started}
        )

    output_dir = DERIVED_DIR / "sim"
    scenario_path = output_dir / "pilot_scenarios.tsv"
    replicate_path = output_dir / "pilot_replicates.tsv"
    calibration_output_path = output_dir / "pilot_sim_calibration.tsv"
    summary_path = output_dir / "pilot_summary.tsv"
    runtime_path = output_dir / "pilot_runtime.tsv"

    scenario_rows = [
        {"index": index, **asdict(scenario)} for index, scenario in enumerate(scenarios)
    ]
    scenario_columns = ["index", *(field.name for field in fields(Scenario))]
    all_replicates = pd.concat(replicate_frames, ignore_index=True)[list(REPLICATE_COLUMNS)]
    calibration_columns = [
        "scenario",
        "replicate",
        "reason",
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
    write_tsv(pd.DataFrame(runtime_rows, columns=["scenario", "n_rep", "seconds"]), runtime_path)

    for path in (
        scenario_path,
        replicate_path,
        calibration_output_path,
        summary_path,
        runtime_path,
    ):
        run.add_output(path)
    print(f"run_record: {run.finish()}")
