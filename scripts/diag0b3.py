"""Run the phase-0b3 exploratory counts-platform diagnosis without arguments."""

from __future__ import annotations

from dataclasses import asdict, fields, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from lgi import diag0b3, simstudy
from lgi.diag0b3 import (
    ARMS,
    CONFIG_IDS,
    DIAG_SEED,
    DIAG_SMOKE_SEED,
    IMAGE_ARMS,
    N_BOOT,
    N_IMAGE,
    N_REP,
    N_UNITS_LARGE,
    PAIR_ARMS,
    junction_image,
    ladder_rows,
    large_sample,
    screen,
    simulate_counts_pair,
    simulate_counts_replicate,
    stream_key,
    true_junction_points,
)
from lgi.paths import DERIVED_DIR, RUNS_DIR
from lgi.provenance import start_run
from lgi.tables import write_tsv
from lgi.vgate_prereg import study_plan


def _check_route(seed: int, output_dir: Path) -> None:
    """Validate the two permitted seeds and their output routes."""
    derived_diag = DERIVED_DIR / "diag0b3"
    if seed == DIAG_SEED:
        if output_dir.resolve() != derived_diag.resolve():
            raise ValueError("the diagnostic seed requires data/derived/diag0b3 as output_dir")
    elif seed == DIAG_SMOKE_SEED:
        if output_dir.resolve().is_relative_to(DERIVED_DIR.resolve()):
            raise ValueError("the smoke output_dir must be outside data/derived")
    else:
        raise ValueError(f"unsupported seed {seed}")


def _inputs() -> tuple[Path, Path, Path]:
    """Return the calibration and Cole input paths reused from 0b2c."""
    directory = DERIVED_DIR / "sim"
    return (
        directory / "calibration_summary.tsv",
        directory / "cole_counts_base.tsv",
        directory / "cole_counts_base_summary.tsv",
    )


def _pair_stream_index(pair_name: str) -> int:
    """Return the prescribed input stream for a named pair."""
    platform = pair_name.split("_", 1)[0]
    offset = int(pair_name.split("d", 1)[1])
    return {"P47": 34, "P70": 38, "P110": 42}[platform] + (0, 10, 20, 25).index(offset)


def _format_arm_rows(
    frames: list[pd.DataFrame], *, scenario: str, replicate: int, arm: str
) -> pd.DataFrame:
    """Format estimator frames and prepend the diagnostic arm."""
    result = simstudy._format_replicate_rows(frames, scenario=scenario, replicate=replicate)
    result.insert(0, "arm", arm)
    return result[["arm", *simstudy.REPLICATE_COLUMNS]]


def _analyze_arm(
    rep: simstudy.SimReplicate,
    scenario: simstudy.Scenario,
    *,
    config_rngs: list[np.random.Generator],
    n_boot: int,
) -> list[pd.DataFrame]:
    """Analyze one arm under configs 8 and 10."""
    frames = []
    for config_id, config_rng in zip(CONFIG_IDS, config_rngs, strict=True):
        variant, metric, space = simstudy.CONFIGS[config_id]
        frames.append(
            simstudy.analyze_replicate(
                rep,
                scenario,
                variant=variant,
                metric=metric,
                space=space,
                n_boot=n_boot,
                rng=config_rng,
            )
        )
    return frames


def _analyze_counts_replicate(
    rep: diag0b3.DiagReplicate,
    scenario: simstudy.Scenario,
    *,
    stream_index: int,
    replicate: int,
    seed: int,
    n_boot: int,
) -> pd.DataFrame:
    """Analyze one simulated counts replicate without drawing ladder inputs.

    The function calls ``simstudy.analyze_replicate`` through ``_analyze_arm`` with
    the same per-configuration generators used by ``_run_counts_replicate``. The
    fidelity test calls this split-out function directly so it shares the run path
    without drawing a large sample or any junction images.
    """
    frames: list[pd.DataFrame] = []
    for arm in ARMS:
        config_rngs = [
            np.random.default_rng(stream_key(stream_index, replicate, 1 + config_id, seed))
            for config_id in CONFIG_IDS
        ]
        frames.append(
            _format_arm_rows(
                _analyze_arm(rep.arms[arm], scenario, config_rngs=config_rngs, n_boot=n_boot),
                scenario=scenario.name,
                replicate=replicate,
                arm=arm,
            )
        )
    return pd.concat(frames, ignore_index=True)


def _run_counts_analysis(
    scenario: simstudy.Scenario,
    *,
    stream_index: int,
    replicate: int,
    seed: int,
    n_boot: int,
    base_log_expr: np.ndarray,
) -> tuple[diag0b3.DiagReplicate, pd.DataFrame]:
    """Simulate and analyze one counts replicate without ladder work.

    The data generator uses stream 0, and ``_analyze_counts_replicate`` then creates
    the shared per-configuration bootstrap generators for all six arms. This helper
    is the no-ladder path used by the fidelity test and by ``_run_counts_replicate``.
    """
    data_rng = np.random.default_rng(stream_key(stream_index, replicate, 0, seed))
    rep = simulate_counts_replicate(scenario, rng=data_rng, base_log_expr=base_log_expr)
    rows = _analyze_counts_replicate(
        rep,
        scenario,
        stream_index=stream_index,
        replicate=replicate,
        seed=seed,
        n_boot=n_boot,
    )
    return rep, rows


def _run_counts_replicate(
    scenario: simstudy.Scenario,
    *,
    stream_index: int,
    replicate: int,
    seed: int,
    n_boot: int,
    base_log_expr: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Run one counts replicate, its large sample, images, and ladder.

    Notes
    -----
    Design ref: task spec 0b3 §§4, 6 and 9; this is the per-replicate function used by
    unit test D13 to verify that each arm receives a fresh generator from the same
    configuration key.
    """
    rep, rows = _run_counts_analysis(
        scenario,
        stream_index=stream_index,
        replicate=replicate,
        seed=seed,
        n_boot=n_boot,
        base_log_expr=base_log_expr,
    )
    ladder_started = perf_counter()
    large_rng = np.random.default_rng(stream_key(stream_index, replicate, 5000, seed))
    large = large_sample(rep, scenario, n_units=N_UNITS_LARGE, rng=large_rng)
    start, end = true_junction_points(
        rep.lineage,
        rep.trajectory,
        simstudy.windows(scenario.window_width, rep.centres),
    )
    images: dict[tuple[str, str], np.ndarray] = {}
    for arm_index, arm in enumerate(IMAGE_ARMS):
        for endpoint_index, point in enumerate((start, end)):
            image_rng = None
            if arm != "eta":
                image_rng = np.random.default_rng(
                    stream_key(stream_index, replicate, 6000 + 2 * arm_index + endpoint_index, seed)
                )
            images[(arm, "start" if endpoint_index == 0 else "end")] = junction_image(
                point,
                arm,
                scenario,
                rep.base_log_expr,
                n_cells=N_IMAGE,
                rng=image_rng,
            )
    ladder = ladder_rows(rep, large, scenario, images)
    ladder["replicate"] = int(replicate)
    return rows, ladder, perf_counter() - ladder_started


def _run_nominal_replicate(
    scenario: simstudy.Scenario,
    *,
    stream_index: int,
    replicate: int,
    seed: int,
    n_boot: int,
) -> pd.DataFrame:
    """Run one nominal Gaussian replicate under configs 8 and 10."""
    data_rng = np.random.default_rng(stream_key(stream_index, replicate, 0, seed))
    config_rngs = [
        np.random.default_rng(stream_key(stream_index, replicate, 1 + config_id, seed))
        for config_id in CONFIG_IDS
    ]
    frames = _analyze_arm(
        simstudy.simulate_replicate(scenario, rng=data_rng),
        scenario,
        config_rngs=config_rngs,
        n_boot=n_boot,
    )
    return _format_arm_rows(frames, scenario=scenario.name, replicate=replicate, arm="gaussian")


def _run_pair_replicate(
    pair: simstudy.PairScenario,
    *,
    stream_index: int,
    replicate: int,
    seed: int,
    n_boot: int,
    base_log_expr: np.ndarray,
) -> pd.DataFrame:
    """Run one pair with A once and B under the three screen arms."""
    data_rng = np.random.default_rng(stream_key(stream_index, replicate, 0, seed))
    rep_a, rep_b = simulate_counts_pair(pair, rng=data_rng, base_log_expr_b=base_log_expr)
    dataset_frames: list[pd.DataFrame] = []
    a_rngs = [
        np.random.default_rng(stream_key(stream_index, replicate, 1 + config_id, seed))
        for config_id in CONFIG_IDS
    ]
    a = _format_arm_rows(
        _analyze_arm(rep_a, pair.a, config_rngs=a_rngs, n_boot=n_boot),
        scenario=pair.a.name,
        replicate=replicate,
        arm="gaussian",
    )
    a.insert(0, "dataset", "A")
    a.insert(0, "pair", pair.name)
    dataset_frames.append(a)
    for arm in PAIR_ARMS:
        b_rngs = [
            np.random.default_rng(stream_key(stream_index, replicate, 1001 + config_id, seed))
            for config_id in CONFIG_IDS
        ]
        b = _format_arm_rows(
            _analyze_arm(rep_b.arms[arm], pair.b, config_rngs=b_rngs, n_boot=n_boot),
            scenario=pair.b.name,
            replicate=replicate,
            arm=arm,
        )
        b.insert(0, "dataset", "B")
        b.insert(0, "pair", pair.name)
        dataset_frames.append(b)
    return pd.concat(dataset_frames, ignore_index=True)[["arm", *simstudy.PAIR_COLUMNS]]


def _selected_plan(
    calibration_summary: pd.DataFrame,
    cole_base: np.ndarray,
    kept_fraction: float,
) -> tuple[
    dict[str, simstudy.Scenario],
    dict[str, int],
    list[simstudy.PairScenario],
    float,
    float,
]:
    """Build the named 0b3 singles and non-twin pairs with stream assertions."""
    from sim_pilot2 import _scenarios as pilot2_scenarios

    plan = study_plan(pilot2_scenarios(calibration_summary, kept_fraction), cole_base)
    singles_by_name: dict[str, simstudy.Scenario] = {}
    pairs: list[simstudy.PairScenario] = []
    expected_singles = {
        "nominal": ("single", "M", 0),
        "cole_counts_L47": ("single", "M", 30),
        "cole_counts_L70": ("single", "M", 31),
        "cole_counts_L110": ("single", "M", 32),
        "cole_counts_L70_theta10": ("single", "Theta", 33),
    }
    single_streams = {name: stream_index for name, (_, _, stream_index) in expected_singles.items()}
    for name, (kind, set_name, stream_index) in expected_singles.items():
        matches = [item for item in plan if item.kind == kind and item.scenario.name == name]
        if len(matches) != 1:
            raise ValueError(f"study plan has {len(matches)} items named {name!r}")
        item = matches[0]
        if (item.kind, item.set, item.stream_index) != (kind, set_name, stream_index):
            raise ValueError(
                f"plan mismatch for {name!r}: {item.kind}, {item.set}, {item.stream_index}"
            )
        if not isinstance(item.scenario, simstudy.Scenario):
            raise ValueError(f"single item {name!r} is not a Scenario")
        if not set(CONFIG_IDS).issubset(set(item.config_ids)):
            raise ValueError(f"single item {name!r} lacks configs {CONFIG_IDS}")
        singles_by_name[name] = item.scenario
    large_row = calibration_summary.loc[calibration_summary["dataset"].astype(str) == "large"]
    cole_row = calibration_summary.loc[calibration_summary["dataset"].astype(str) == "cole"]
    if len(large_row) != 1 or len(cole_row) != 1:
        raise ValueError("calibration summary must contain one large and one cole row")
    depth_median = float(large_row.iloc[0]["depth_median"] * kept_fraction)
    depth_log_sd = float(large_row.iloc[0]["depth_log_sd"])
    large_depth = replace(
        singles_by_name["cole_counts_L70"],
        name="cole_counts_L70_large_depth",
        depth_median=depth_median,
        depth_log_sd=depth_log_sd,
    )
    singles_by_name[large_depth.name] = large_depth
    single_streams[large_depth.name] = 46
    expected_pairs = {
        **{f"P47_d{offset}": 34 + index for index, offset in enumerate((0, 10, 20, 25))},
        **{f"P70_d{offset}": 38 + index for index, offset in enumerate((0, 10, 20, 25))},
        **{f"P110_d{offset}": 42 + index for index, offset in enumerate((0, 10, 20, 25))},
    }
    for name, stream_index in expected_pairs.items():
        matches = [
            item
            for item in plan
            if item.kind == "pair" and item.set == "pair" and item.scenario.name == name
        ]
        if len(matches) != 1:
            raise ValueError(f"study plan has {len(matches)} non-twin items named {name!r}")
        item = matches[0]
        if item.stream_index != stream_index or not isinstance(
            item.scenario, simstudy.PairScenario
        ):
            raise ValueError(f"pair plan mismatch for {name!r}")
        pairs.append(item.scenario)
    return singles_by_name, single_streams, pairs, depth_median, depth_log_sd


def run(
    *,
    seed: int,
    n_rep: int,
    n_boot: int,
    output_dir: Path,
    runs_dir: Path,
    prefix: str,
) -> None:
    """Run the named 0b3 singles and pairs and write all diagnosis tables."""
    _check_route(seed, output_dir)
    calibration_path, cole_path, cole_summary_path = _inputs()
    calibration_summary = pd.read_csv(calibration_path, sep="\t", keep_default_na=False)
    cole_base = pd.read_csv(cole_path, sep="\t")["base_log_expr"].to_numpy()
    kept_fraction = float(pd.read_csv(cole_summary_path, sep="\t").loc[0, "kept_fraction_median"])
    singles, single_streams, pairs, large_depth_median, large_depth_log_sd = _selected_plan(
        calibration_summary, cole_base, kept_fraction
    )
    run_record = start_run(
        "diag0b3" if seed == DIAG_SEED else "diag0b3_smoke",
        {
            "seed": seed,
            "n_rep": n_rep,
            "n_boot": n_boot,
            "label": "exploratory",
            "large_depth_median": large_depth_median,
            "large_depth_log_sd": large_depth_log_sd,
            "seed_scheme": (
                "default_rng([stream_index, replicate, stream, seed]); stream 0=data, "
                "1 + config_id=single/A bootstrap, 1001 + config_id=B bootstrap, "
                "5000=large sample, 6000 + 2*k + endpoint=image, "
                "screen=[9101, platform_index, variant_index, arm_index, seed]"
            ),
            "D": large_depth_median,
            "S": large_depth_log_sd,
        },
    )
    for path in (calibration_path, cole_path, cole_summary_path):
        run_record.add_input(path)
    single_frames: list[pd.DataFrame] = []
    pair_frames: list[pd.DataFrame] = []
    ladder_frames: list[pd.DataFrame] = []
    scenario_rows: list[dict[str, object]] = []
    runtime_rows: list[dict[str, object]] = []
    ladder_seconds = 0.0
    stage_started = perf_counter()
    for name, scenario in singles.items():
        started = perf_counter()
        for replicate in range(n_rep):
            if name == "nominal":
                single_frames.append(
                    _run_nominal_replicate(
                        scenario,
                        stream_index=single_streams[name],
                        replicate=replicate,
                        seed=seed,
                        n_boot=n_boot,
                    )
                )
            else:
                rows, ladder, replicate_ladder_seconds = _run_counts_replicate(
                    scenario,
                    stream_index=single_streams[name],
                    replicate=replicate,
                    seed=seed,
                    n_boot=n_boot,
                    base_log_expr=cole_base,
                )
                single_frames.append(rows)
                ladder_frames.append(ladder)
                ladder_seconds += replicate_ladder_seconds
        scenario_rows.append(
            {
                "index": single_streams[name],
                "stream_index": single_streams[name],
                "set": (
                    "Theta"
                    if name == "cole_counts_L70_theta10"
                    else ""
                    if name.endswith("large_depth")
                    else "M"
                ),
                "pair": "",
                "dataset": "",
                "pair_platform": "",
                "offset": np.nan,
                "seed": seed,
                "n_rep": n_rep,
                "n_boot": n_boot,
                "arm_set": "gaussian" if name == "nominal" else "|".join(ARMS),
                "label": "exploratory",
                **asdict(scenario),
            }
        )
        runtime_rows.append(
            {
                "index": scenario_rows[-1]["index"],
                "pair": "",
                "dataset": "",
                "scenario": name,
                "n_rep": n_rep,
                "seconds": perf_counter() - started,
            }
        )
    singles_seconds = perf_counter() - stage_started - ladder_seconds
    stage_pairs_started = perf_counter()
    for pair in pairs:
        started = perf_counter()
        for replicate in range(n_rep):
            pair_frames.append(
                _run_pair_replicate(
                    pair,
                    stream_index=_pair_stream_index(pair.name),
                    replicate=replicate,
                    seed=seed,
                    n_boot=n_boot,
                    base_log_expr=cole_base,
                )
            )
        platform = pair.name.split("_", 1)[0]
        offset = float(pair.name.split("d", 1)[1]) / 100
        for dataset, scenario, arm_set in (
            ("A", pair.a, "gaussian"),
            ("B", pair.b, "|".join(PAIR_ARMS)),
        ):
            scenario_rows.append(
                {
                    "index": _pair_stream_index(pair.name),
                    "stream_index": _pair_stream_index(pair.name),
                    "set": "pair",
                    "pair": pair.name,
                    "dataset": dataset,
                    "pair_platform": platform,
                    "offset": offset,
                    "seed": seed,
                    "n_rep": n_rep,
                    "n_boot": n_boot,
                    "arm_set": arm_set,
                    "label": "exploratory",
                    **asdict(scenario),
                }
            )
        runtime_rows.append(
            {
                "index": scenario_rows[-1]["index"],
                "pair": pair.name,
                "dataset": "",
                "scenario": pair.name,
                "n_rep": n_rep,
                "seconds": perf_counter() - started,
            }
        )
    pairs_seconds = perf_counter() - stage_pairs_started
    all_replicates = pd.concat(single_frames, ignore_index=True)[
        ["arm", *simstudy.REPLICATE_COLUMNS]
    ]
    all_pairs = pd.concat(pair_frames, ignore_index=True)[["arm", *simstudy.PAIR_COLUMNS]]
    all_ladder = pd.concat(ladder_frames, ignore_index=True)
    diag0b3.check_in_data(all_replicates, all_ladder)
    stage_screen_started = perf_counter()
    results = screen(
        all_replicates,
        all_pairs,
        all_ladder,
        n_rep=n_rep,
        seed=seed,
        make_rng=np.random.default_rng,
    )
    screen_seconds = perf_counter() - stage_screen_started
    output_dir.mkdir(parents=True, exist_ok=True)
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
        "arm_set",
        "label",
        *(field.name for field in fields(simstudy.Scenario)),
    ]
    paths = {
        "scenarios": output_dir / f"{prefix}_scenarios.tsv",
        "replicates": output_dir / f"{prefix}_replicates.tsv",
        "pairs": output_dir / f"{prefix}_pairs.tsv",
        "ladder": output_dir / f"{prefix}_ladder.tsv",
        "singles_summary": output_dir / f"{prefix}_singles_summary.tsv",
        "ladder_summary": output_dir / f"{prefix}_ladder_summary.tsv",
        "pairs_summary": output_dir / f"{prefix}_pairs_summary.tsv",
        "screen": output_dir / f"{prefix}_screen.tsv",
        "outcome": output_dir / f"{prefix}_outcome.tsv",
        "runtime": output_dir / f"{prefix}_runtime.tsv",
    }
    write_tsv(pd.DataFrame(scenario_rows, columns=scenario_columns), paths["scenarios"])
    write_tsv(all_replicates, paths["replicates"])
    write_tsv(all_pairs, paths["pairs"])
    write_tsv(all_ladder, paths["ladder"])
    write_tsv(results["singles_summary"], paths["singles_summary"])
    write_tsv(results["ladder_summary"], paths["ladder_summary"])
    write_tsv(results["pairs_summary"], paths["pairs_summary"])
    write_tsv(results["screen"], paths["screen"])
    write_tsv(results["outcome"], paths["outcome"])
    write_tsv(
        pd.DataFrame(
            runtime_rows, columns=["index", "pair", "dataset", "scenario", "n_rep", "seconds"]
        ),
        paths["runtime"],
    )
    for path in paths.values():
        run_record.add_output(path)
    print(f"stage singles_seconds: {singles_seconds:.6f}")
    print(f"stage ladder_seconds: {ladder_seconds:.6f}")
    print(f"stage pairs_seconds: {pairs_seconds:.6f}")
    print(f"stage screen_seconds: {screen_seconds:.6f}")
    print(f"run_record: {run_record.finish(runs_dir=runs_dir)}")


if __name__ == "__main__":
    run(
        seed=DIAG_SEED,
        n_rep=N_REP,
        n_boot=N_BOOT,
        output_dir=DERIVED_DIR / "diag0b3",
        runs_dir=RUNS_DIR,
        prefix="diag0b3",
    )
