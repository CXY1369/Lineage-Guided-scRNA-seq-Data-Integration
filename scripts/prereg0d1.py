"""Run the Phase 0d1 power simulation or its runtime projection.

Inputs
------
The frozen 0c1/0c2 TSV inputs under ``data/derived`` for a full run.

Outputs
-------
The preregistration tables under ``data/derived/prereg0d1`` and a provenance run record;
``--timing-probe`` writes no derived files.

Design references
-----------------
Phase 0d1 task spec §§5.2–5.3 and implementation charter §§2.7–2.8.
"""

from __future__ import annotations

import argparse
import importlib
import multiprocessing as mp
import os
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from itertools import product
from pathlib import Path

for _thread_variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_thread_variable] = "1"

np = importlib.import_module("numpy")
pd = importlib.import_module("pandas")

founder_group = importlib.import_module("lgi.b1").founder_group
fit_b1 = importlib.import_module("lgi.b1").fit_b1
predict_b1 = importlib.import_module("lgi.b1").predict_b1
_endpoint = importlib.import_module("lgi.endpoint")
_clade_from_cells = _endpoint._clade_from_cells
BootstrapDiscard = _endpoint.BootstrapDiscard
_r0_lattice = _endpoint._r0_lattice
decision_cell = _endpoint.decision_cell
e2prime = _endpoint.e2prime
folds = _endpoint.folds
hierarchical_bootstrap = _endpoint.hierarchical_bootstrap
_errors = importlib.import_module("lgi.errors")
DataContractError = _errors.DataContractError
DERIVED_DIR = importlib.import_module("lgi.paths").DERIVED_DIR
_powersim = importlib.import_module("lgi.powersim")
PREREG_SEED = _powersim.PREREG_SEED
LAMBDA_24 = _powersim.LAMBDA_24
SimulationResult = _powersim.SimulationResult
_fit_coordinates = _powersim._fit_coordinates
_run_dataset = _powersim._run_dataset
_score_method = _powersim._score_method
calibrate_margin = _powersim.calibrate_margin
r0_grid = _powersim.r0_grid
run_scenario = _powersim.run_scenario
simulate = _powersim.simulate
simulate_e2prime = _powersim.simulate_e2prime
start_run = importlib.import_module("lgi.provenance").start_run
write_tsv = importlib.import_module("lgi.tables").write_tsv

N_BOOT_SIM = 200
N_R0 = 200
N_SIM = 1000
N_BOOT = 2000
PREREG_WORKERS = os.cpu_count() or 1
POWER_MIN = 0.80
VALIDITY_MAX = 0.05
TAU_GRID = (0.0, 0.25, 0.5, 1.0, 2.0, 3.0)
KAPPA_GRID = (0.0, 0.25, 0.5, 1.0, 1.5)
ELL0_GRID = (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)
TAU_DEC = (0.0, 0.5, 1.0, 2.0)
KAPPA_DEC = (0.0, 0.5, 1.0)
ELL0_DEC = (-1.0, 0.0, 1.0)

_WORKER_CONTEXT: dict[str, object] = {}


def _initialize_worker(context: dict[str, object]) -> None:
    """Initialize one process with its private preregistration context and cache."""
    global _WORKER_CONTEXT
    _WORKER_CONTEXT = context
    table = context.get("table")
    lattice_keys = context.get("lattice_keys", ())
    if isinstance(table, pd.DataFrame):
        for method, segment, scheme, anchor_set in lattice_keys:
            _r0_lattice(table, method, segment, scheme, anchor_set=anchor_set)


def _worker_warmup() -> None:
    """Force one submitted task through an initialized worker process."""


def _dataset_worker(task: Mapping[str, object]) -> dict[str, object]:
    """Execute one importable worker task using only its own indexed generator."""
    component = str(task["component"])
    if component == "random_probe":
        rng = np.random.default_rng(
            [int(task["stream"]), int(task["segment"]), int(task["i"]), int(task["j"]), PREREG_SEED]
        )
        return {
            "stream": int(task["stream"]),
            "segment": int(task["segment"]),
            "i": int(task["i"]),
            "j": int(task["j"]),
            "value": float(rng.normal()),
        }
    context = _WORKER_CONTEXT
    data = context.get("data")
    if not isinstance(data, Mapping):
        raise DataContractError("worker context is missing simulation data")
    segment = str(task["segment_name"])
    segment_index = int(task["segment"])
    stream = int(task["stream"])
    if stream == 5:
        point_index = 0
        dataset_index = int(task["j"])
    elif stream == 6:
        point_index = int(task["i"])
        dataset_index = int(task["i"])
    else:
        point_index = int(task["i"])
        dataset_index = int(task["j"])
    rng = np.random.default_rng(
        [stream, segment_index, int(task["i"]), int(task["j"]), PREREG_SEED]
    )
    tau = float(task.get("tau", 0.0))
    kappa = float(task.get("kappa", 0.0))
    ell0 = float(task.get("ell0", 0.0))
    eta = np.zeros_like(data["mu"])
    if component == "reported" and float(task.get("c", 0.0)):
        variance = (
            data["sigma_target"][None, :] ** 2 / np.asarray(data["design"]["n_target"])[:, None]
        )
        variance += (
            data["sigma_source"][None, :] ** 2 / np.asarray(data["design"]["n_source"])[:, None]
        )
        if str(task.get("reported_kind")) == "group":
            groups = data["design"]["anchors"]["group"].astype(str).tolist()
            group_noise = {
                group: rng.normal(0.0, np.sqrt(variance[0])) for group in dict.fromkeys(groups)
            }
            xi = np.asarray([group_noise[group] for group in groups])
        else:
            xi = rng.normal(0.0, np.sqrt(variance), size=data["mu"].shape)
        eta = float(task["c"]) * xi
    if component in {"decision", "margin"} and str(task.get("scenario")) == "at_margin":
        variance = (
            data["sigma_target"][None, :] ** 2 / np.asarray(data["design"]["n_target"])[:, None]
        )
        variance += (
            np.exp(2.0 * ell0)
            * data["sigma_source"][None, :] ** 2
            / np.asarray(data["design"]["n_source"])[:, None]
        )
        eta = float(task["margin_c"]) * rng.normal(0.0, np.sqrt(variance), size=data["mu"].shape)
    if component == "r0_grid":
        draw = simulate(
            data["design"],
            data["mu"],
            data["s2_source"],
            data["s2_target"],
            tau,
            kappa,
            ell0,
            eta,
            rng=rng,
        )
        coordinates = _fit_coordinates(
            draw,
            data["design"],
            data["sigma_source"],
            data["sigma_target"],
            data["estimation_mask"],
        )
        schemes = (
            ("LOAO", "LOCO", "LOBO", "stage")
            if segment == "cl"
            else (
                "LOAO",
                "LOCO",
                "stage",
            )
        )
        records = [
            {
                "method": method,
                "scheme": scheme,
                "r_raw": _score_method(
                    draw,
                    data["design"],
                    segment,
                    scheme,
                    method,
                    data["sigma_source"],
                    data["sigma_target"],
                    data["estimation_mask"],
                    1.0,
                ),
                "tau_hat": coordinates[0],
                "kappa_hat": coordinates[1],
                "ell_bar": coordinates[2],
            }
            for method in ("B0", "B1", "B1g")
            for scheme in schemes
        ]
        return {
            "stream": stream,
            "segment": segment_index,
            "i": dataset_index,
            "j": int(task["j"]),
            "point_index": point_index,
            "tau": tau,
            "kappa": kappa,
            "ell0": ell0,
            "records": records,
        }
    if component == "e2prime":
        return {
            "stream": stream,
            "segment": segment_index,
            "i": int(task["i"]),
            "j": int(task["j"]),
            "r0": _e2prime_dataset(data, rng=rng, states=context.get("e2prime_states")),
        }
    if component == "bootstrap_null":
        units = data["design"]["anchors"]["unit_id"].astype(str).tolist()
        draw = simulate(
            data["design"],
            data["mu"],
            data["s2_source"],
            data["s2_target"],
            0.0,
            0.0,
            0.0,
            np.zeros_like(data["mu"]),
            rng=rng,
        )
        base_source = _labelled_windows(
            draw.source_replicates, data["design"]["source_replicates"], units
        )
        base_target = _labelled_windows(
            draw.target_replicates, data["design"]["target_replicates"], units
        )
        full_records = _run_component_dataset(
            "bootstrap_null",
            design=data["design"],
            draw=draw,
            sigma_source=data["sigma_source"],
            sigma_target=data["sigma_target"],
            estimation_mask=data["estimation_mask"],
            r0_table=context["r0"],
            availability=context["availability"],
            segment=segment,
        )
        fixed_r0 = {
            str(item["method"]): float(item["r0"])
            for item in full_records
            if str(item["method"]) in {"B1", "B1g"}
        }

        def statistic(
            source_draw: dict[str, tuple[list[str], np.ndarray]],
            target_draw: dict[str, tuple[list[str], np.ndarray]],
            statistic_name: str,
        ) -> float:
            """Score one resampled null dataset under one bootstrap statistic."""
            values = _fixed_bootstrap_values(
                data,
                segment,
                source_draw,
                target_draw,
                fixed_r0,
            )
            return values["B1"] if statistic_name == "R_tilde" else values["B1g"] - values["B1"]

        output: list[dict[str, object]] = []
        for statistic_name, null_value in (("R_tilde", 1.0), ("contrast", 0.0)):
            result = hierarchical_bootstrap(
                base_source,
                base_target,
                lambda left, right, name=statistic_name: statistic(left, right, name),
                rng=rng,
                n_boot=int(task["n_boot_sim"]),
                min_train_windows=4,
            )
            output.append(
                {
                    "segment": segment,
                    "statistic": statistic_name,
                    "dataset_index": dataset_index,
                    "mean_lo": result.lo,
                    "mean_hi": result.hi,
                    "coverage": float(result.lo <= null_value <= result.hi)
                    if result.computed
                    else np.nan,
                    "discarded": result.discarded,
                    "computed": result.computed,
                }
            )
        return {
            "stream": stream,
            "segment": segment_index,
            "i": int(task["i"]),
            "j": int(task["j"]),
            "bootstrap_rows": output,
        }
    if component in {"decision", "margin", "reported"}:
        draw = simulate(
            data["design"],
            data["mu"],
            data["s2_source"],
            data["s2_target"],
            tau,
            kappa,
            ell0,
            eta,
            rng=rng,
            shared_share=float(task.get("shared_share", 0.0)),
        )
        records = _run_component_dataset(
            component,
            design=data["design"],
            draw=draw,
            sigma_source=data["sigma_source"],
            sigma_target=data["sigma_target"],
            estimation_mask=data["estimation_mask"],
            r0_table=context["r0"],
            availability=context["availability"],
            segment=segment,
        )
        selected = next(
            item for item in records if item["method"] == "B1" and item["scheme"] == "LOAO"
        )
        result = dict(selected)
        result.update(
            {
                "stream": stream,
                "segment_index": segment_index,
                "segment": segment_index,
                "segment_name": segment,
                "i": int(task["i"]),
                "j": int(task["j"]),
                "scenario": str(task.get("scenario", "")),
                "tau": tau,
                "kappa": kappa,
                "ell0": ell0,
                "dataset_index": dataset_index,
            }
        )
        return result
    raise DataContractError(f"Unknown worker component {component!r}")


def _parallel_component_tasks(
    tasks: Sequence[Mapping[str, object]],
    *,
    workers: int,
    context: dict[str, object],
) -> list[dict[str, object]]:
    """Run indexed tasks in processes and return them in preregistration order."""
    if workers < 1:
        raise DataContractError("workers must be positive")
    task_list = [dict(task) for task in tasks]
    process_context = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=process_context,
        initializer=_initialize_worker,
        initargs=(context,),
    ) as executor:
        futures = [executor.submit(_dataset_worker, task) for task in task_list]
        results = [future.result() for future in as_completed(futures)]
    return sorted(
        results,
        key=lambda row: (
            int(row["stream"]),
            int(row["segment"]),
            int(row["i"]),
            int(row["j"]),
        ),
    )


def _pool_results(
    executor: ProcessPoolExecutor, tasks: Sequence[Mapping[str, object]]
) -> list[dict[str, object]]:
    """Collect pool results and sort them by the frozen task index."""
    futures = [executor.submit(_dataset_worker, dict(task)) for task in tasks]
    results = [future.result() for future in as_completed(futures)]
    return sorted(
        results,
        key=lambda row: (
            int(row["stream"]),
            int(row["segment"]),
            int(row["i"]),
            int(row["j"]),
        ),
    )


def _aggregate_indexed_records(
    records: Sequence[Mapping[str, object]], *, value_key: str = "value"
) -> float:
    """Aggregate records in fixed stream/segment/index order."""
    ordered = sorted(
        records,
        key=lambda row: (
            int(row["stream"]),
            int(row["segment"]),
            int(row["i"]),
            int(row["j"]),
        ),
    )
    if not ordered:
        raise DataContractError("cannot aggregate an empty record sequence")
    total = 0.0
    for row in ordered:
        total += float(row[value_key])
    return total / len(ordered)


def _worker_ready() -> int:
    """Return after a pool worker initializer has completed."""
    return 1


def _lattice_keys(table: pd.DataFrame, segment: str) -> list[tuple[str, str, str, str]]:
    """Return available inverse-cache keys in the frozen method/scheme order."""
    anchor_set = "candidate" if segment == "cl" else "primary"
    expected = [
        (method, segment, scheme, anchor_set)
        for method in ("B0", "B1", "B1g")
        for scheme in (
            ("LOAO", "LOCO", "LOBO", "stage") if segment == "cl" else ("LOAO", "LOCO", "stage")
        )
    ]
    available = set(
        zip(
            table["method"].astype(str),
            table["segment"].astype(str),
            table["scheme"].astype(str),
            table["anchor_set"].astype(str),
            strict=True,
        )
    )
    return [key for key in expected if key in available]


def _read_tsv(path: Path) -> pd.DataFrame:
    """Read one frozen TSV while preserving empty text fields."""
    return pd.read_csv(path, sep="\t", keep_default_na=False)


def _flag(values: pd.Series) -> pd.Series:
    """Normalize frozen boolean columns without relying on pandas inference."""
    return values.astype(str).str.lower().eq("true")


def _truth_group(cells: str) -> str:
    """Derive one founder group from the cells in a frozen anchor window."""
    groups = {founder_group(cell) for cell in str(cells).split("|") if cell}
    if len(groups) != 1:
        raise ValueError(f"Anchor window has multiple founder groups: {cells!r}")
    return next(iter(groups))


def _segment_inputs(segment: str, *, anchor_set: str) -> dict[str, object]:
    """Load one segment's observed means, variances, sigma and fold metadata."""
    expr_dir = DERIVED_DIR / "expr0c2"
    census_dir = DERIVED_DIR / "census0c1"
    anchors = _read_tsv(expr_dir / "anchor_sets.tsv")
    groups = _read_tsv(expr_dir / "gene_groups.tsv")
    ceiling = _read_tsv(expr_dir / "noise_ceiling.tsv")
    if segment == "cl":
        if anchor_set not in {"candidate", "with_sensitivity"}:
            raise DataContractError(
                f"anchor_set {anchor_set!r} is invalid for cl; expected candidate or "
                "with_sensitivity"
            )
        flag = "in_cl_candidate" if anchor_set == "candidate" else "in_cl_with_sensitivity"
        source_name, target_name = "cole", "large"
        source_path = expr_dir / "pseudobulk_cl_cole.tsv"
        target_path = expr_dir / "pseudobulk_cl_large.tsv"
        unitwin_path = census_dir / "unitwin_cole_large.tsv"
    elif segment == "tc":
        if anchor_set != "primary":
            raise DataContractError("anchor_set for tc must be primary")
        flag = "in_tc_primary"
        source_name, target_name = "tintori", "cole"
        source_path = expr_dir / "pseudobulk_tc_tintori.tsv"
        target_path = expr_dir / "pseudobulk_tc_cole.tsv"
        unitwin_path = census_dir / "unitwin_tintori_cole.tsv"
    else:
        raise DataContractError(f"Unknown segment {segment!r}")
    anchor_rows = anchors.loc[
        anchors["segment"].astype(str).eq(segment) & _flag(anchors[flag])
    ].copy()
    if anchor_rows.empty:
        raise DataContractError(f"No frozen anchors for {segment!r}/{anchor_set!r}")
    unitwin = pd.read_csv(
        unitwin_path,
        sep="\t",
        keep_default_na=False,
        dtype={"stage_a": str},
    ).drop_duplicates(["unit_id", "stage_a"], keep="first")
    cells = unitwin.set_index(["unit_id", "stage_a"])["cells"].astype(str)
    anchor_rows["stage"] = anchor_rows["stage_a"].astype(str)
    anchor_rows["cells"] = [
        cells.loc[(str(unit), str(stage))]
        for unit, stage in zip(anchor_rows.unit_id, anchor_rows.stage_a, strict=True)
    ]
    anchor_rows["group"] = anchor_rows["cells"].map(_truth_group)
    anchor_rows["clade"] = [
        _clade_from_cells(value, segment=segment) for value in anchor_rows["cells"]
    ]
    source = _read_tsv(source_path)
    target = _read_tsv(target_path)
    expressed = _flag(groups[f"expressed_{segment}"])
    genes = [str(value) for value in groups.loc[expressed, "wbgene"]]
    genes = [gene for gene in genes if gene in source.columns and gene in target.columns]
    if not genes:
        raise DataContractError(f"No common expressed genes for segment {segment!r}")
    source_means: list[np.ndarray] = []
    target_means: list[np.ndarray] = []
    source_variances: list[np.ndarray] = []
    target_variances: list[np.ndarray] = []
    source_labels: list[list[str]] = []
    target_labels: list[list[str]] = []
    for row in anchor_rows.itertuples(index=False):
        source_rows = source.loc[source["unit_id"].astype(str).eq(str(row.unit_id))]
        target_rows = target.loc[target["unit_id"].astype(str).eq(str(row.unit_id))]
        if source_rows.empty or target_rows.empty:
            raise DataContractError(f"Missing pseudobulk rows for {segment}/{row.unit_id}")
        source_values = source_rows[genes].to_numpy(float)
        target_values = target_rows[genes].to_numpy(float)
        source_means.append(source_values.mean(axis=0))
        target_means.append(target_values.mean(axis=0))
        source_variances.append(source_values.var(axis=0, ddof=1))
        target_variances.append(target_values.var(axis=0, ddof=1))
        source_labels.append(source_rows["replicate"].astype(str).tolist())
        target_labels.append(target_rows["replicate"].astype(str).tolist())
    sigma_source = (
        ceiling.loc[
            ceiling["segment"].astype(str).eq(segment)
            & ceiling["dataset"].astype(str).eq(source_name)
            & ceiling["anchor_set"]
            .astype(str)
            .eq(
                "with_sensitivity"
                if anchor_set == "with_sensitivity"
                else ("candidate" if segment == "cl" else "primary")
            )
            & ceiling["wbgene"].astype(str).isin(genes)
        ]
        .set_index("wbgene")
        .reindex(genes)["sigma"]
        .to_numpy(float)
    )
    sigma_target = (
        ceiling.loc[
            ceiling["segment"].astype(str).eq(segment)
            & ceiling["dataset"].astype(str).eq(target_name)
            & ceiling["anchor_set"]
            .astype(str)
            .eq(
                "with_sensitivity"
                if anchor_set == "with_sensitivity"
                else ("candidate" if segment == "cl" else "primary")
            )
            & ceiling["wbgene"].astype(str).isin(genes)
        ]
        .set_index("wbgene")
        .reindex(genes)["sigma"]
        .to_numpy(float)
    )
    if not np.isfinite(sigma_source).all() or not np.isfinite(sigma_target).all():
        raise DataContractError(f"Frozen sigma is incomplete for segment {segment!r}")
    gene_rows = groups.set_index("wbgene").reindex(genes)
    estimation_mask = gene_rows[f"group_{segment}"].astype(str).eq("estimation").to_numpy()
    evaluation_mask = (
        gene_rows["eval_reason"].astype(str).str.contains("held_out")
        & _flag(gene_rows[f"expressed_{segment}"])
    ).to_numpy()
    anchor_rows["batch"] = ["|".join(dict.fromkeys(labels)) for labels in target_labels]
    design = {
        "anchors": anchor_rows[["unit_id", "clade", "group", "stage", "batch"]].copy(),
        "n_source": [len(labels) for labels in source_labels],
        "n_target": [len(labels) for labels in target_labels],
        "source_replicates": source_labels,
        "target_replicates": target_labels,
        "evaluation_mask": evaluation_mask,
    }
    return {
        "design": design,
        "mu": np.asarray(source_means),
        "source_arrays": [
            source.loc[source["unit_id"].astype(str).eq(str(row.unit_id))][genes].to_numpy(float)
            for row in anchor_rows.itertuples(index=False)
        ],
        "target_arrays": [
            target.loc[target["unit_id"].astype(str).eq(str(row.unit_id))][genes].to_numpy(float)
            for row in anchor_rows.itertuples(index=False)
        ],
        "s2_source": np.asarray(source_variances),
        "s2_target": np.asarray(target_variances),
        "sigma_source": sigma_source,
        "sigma_target": sigma_target,
        "estimation_mask": estimation_mask,
        "evaluation_mask": evaluation_mask,
        "genes": genes,
        "anchors": anchor_rows,
        "source_name": source_name,
        "target_name": target_name,
        "anchor_set": anchor_set,
    }


def _synthetic_r0_table() -> pd.DataFrame:
    """Build the smallest regular R0 table used only by the timing probe."""
    rows = []
    for tau, kappa, ell in product((0.0, 3.0), (0.0, 1.5), (-2.0, 2.0)):
        rows.append(
            {
                "method": "B1",
                "segment": "cl",
                "scheme": "LOAO",
                "tau_sim": tau,
                "kappa_sim": kappa,
                "ell0": ell,
                "r0": 1.0 + tau + kappa + ell,
                "tau_hat_mean": tau,
                "kappa_hat_mean": kappa,
                "ell_hat_mean": ell,
                "tau_hat_sd": 0.1,
                "kappa_hat_sd": 0.1,
                "ell_hat_sd": 0.1,
            }
        )
    return pd.DataFrame(rows)


def _probe_availability() -> pd.DataFrame:
    """Return the all-available lattice used while simulation determines availability.

    The real run uses this non-circular lattice while it computes the power and validity
    tables; the simulated rates, not this helper, determine the final availability table.
    """
    return pd.DataFrame(
        [
            {
                "tau": tau,
                "kappa": kappa,
                "ell0": ell,
                "sufficient": True,
                "adverse_valid": True,
            }
            for tau in TAU_DEC
            for kappa in KAPPA_DEC
            for ell in ELL0_DEC
        ]
    )


def _synthetic_r0_lookup() -> pd.DataFrame:
    """Return a regular timing lookup for every method and fold scheme."""
    rows = []
    for method in ("B0", "B1", "B1g"):
        for segment in ("cl", "tc"):
            for scheme in ("LOAO", "LOCO", "LOBO", "stage"):
                for tau, kappa, ell in product((0.0, 3.0), (0.0, 1.5), (-2.0, 2.0)):
                    rows.append(
                        {
                            "method": method,
                            "segment": segment,
                            "scheme": scheme,
                            "anchor_set": "candidate" if segment == "cl" else "primary",
                            "tau_sim": tau,
                            "kappa_sim": kappa,
                            "ell0": ell,
                            "r0": 1.0,
                            "tau_hat_mean": 0.0,
                            "kappa_hat_mean": 0.0,
                            "ell_hat_mean": 0.0,
                            "tau_hat_sd": 1.0,
                            "kappa_hat_sd": 1.0,
                            "ell_hat_sd": 1.0,
                        }
                    )
    return pd.DataFrame(rows)


def _grid_probe(data: dict[str, object], draw: object, segment: str, table: pd.DataFrame) -> None:
    """Run the R0-grid dataset path without reading an R0 value."""
    design = data["design"]
    for method in ("B0", "B1", "B1g"):
        schemes = (
            ("LOAO", "LOCO", "LOBO", "stage") if segment == "cl" else ("LOAO", "LOCO", "stage")
        )
        for scheme in schemes:
            _score_method(
                draw,
                design,
                segment,
                scheme,
                method,
                data["sigma_source"],
                data["sigma_target"],
                data["estimation_mask"],
                1.0,
            )
    del table


def _run_component_dataset(
    component: str,
    *,
    design: dict[str, object],
    draw: SimulationResult,
    sigma_source: np.ndarray,
    sigma_target: np.ndarray,
    estimation_mask: np.ndarray,
    r0_table: pd.DataFrame,
    availability: pd.DataFrame,
    segment: str,
) -> list[dict[str, object]]:
    """Run one simulated dataset under a §5.2 component's exact scope.

    Notes
    -----
    Design ref: phase 0d1 §5.2. The component scope is centralized so the timed,
    simulated, and parallel paths cannot silently request different methods or folds.
    """
    if component == "r0_grid":
        methods = ("B0", "B1", "B1g")
        schemes = (
            ("LOAO", "LOCO", "LOBO", "stage")
            if segment == "cl"
            else (
                "LOAO",
                "LOCO",
                "stage",
            )
        )
        with_jackknife = False
    elif component in {"decision", "reported"}:
        methods = ("B1",)
        schemes = ("LOAO",)
        with_jackknife = True
    elif component == "margin":
        methods = ("B1",)
        schemes = ("LOAO",)
        with_jackknife = False
    elif component == "bootstrap_null":
        methods = ("B1", "B1g")
        schemes = ("LOAO",)
        with_jackknife = False
    else:
        raise DataContractError(f"Unknown preregistration component {component!r}")
    return _run_dataset(
        design,
        draw,
        sigma_source,
        sigma_target,
        estimation_mask,
        r0_table,
        availability,
        segment,
        schemes=schemes,
        methods=methods,
        with_jackknife=with_jackknife,
    )


def _prepare_probe(segment: str) -> dict[str, object]:
    """Build the probe's frozen-design table and all inverse lattices once."""
    data = _segment_inputs(
        segment,
        anchor_set="candidate" if segment == "cl" else "primary",
    )
    table_started = time.perf_counter()
    table = _synthetic_r0_lookup()
    table_build_seconds = time.perf_counter() - table_started
    schemes = (
        ("LOAO", "LOCO", "LOBO", "stage")
        if segment == "cl"
        else (
            "LOAO",
            "LOCO",
            "stage",
        )
    )
    lattice_keys = [
        (method, segment, scheme, "candidate" if segment == "cl" else "primary")
        for method in ("B0", "B1", "B1g")
        for scheme in schemes
    ]
    lattice_started = time.perf_counter()
    for method, lattice_segment, scheme, anchor_set in lattice_keys:
        _r0_lattice(table, method, lattice_segment, scheme, anchor_set=anchor_set)
    lattice_build_seconds = time.perf_counter() - lattice_started
    preparation = {
        "data": data,
        "table": table,
        "availability": _probe_availability(),
        "table_build_seconds": table_build_seconds,
        "lattice_build_seconds": lattice_build_seconds,
        "lattice_keys": lattice_keys,
    }
    if segment == "tc":
        preparation["e2prime_states"] = _read_e2prime_unit(list(data["genes"]))
    return preparation


def _probe_worker_context(preparation: Mapping[str, object]) -> dict[str, object]:
    """Build the complete process context for one prepared timing-probe segment."""
    return {
        "data": preparation["data"],
        "table": preparation["table"],
        "r0": preparation["table"],
        "availability": preparation["availability"],
        "lattice_keys": preparation["lattice_keys"],
        "e2prime_states": preparation.get("e2prime_states"),
    }


def _probe_tasks(
    component: str,
    segment: str,
    count: int,
    *,
    bootstrap_resamples: int = N_BOOT_SIM,
) -> list[dict[str, object]]:
    """Build the indexed worker tasks used for one component speedup measurement."""
    segment_index = 0 if segment == "cl" else 1
    stream = {
        "r0_grid": 1,
        "decision": 2,
        "margin": 3,
        "reported": 4,
        "e2prime": 5,
        "bootstrap_null": 6,
    }[component]
    tasks: list[dict[str, object]] = []
    for index in range(count):
        task: dict[str, object] = {
            "component": component,
            "stream": stream,
            "segment": segment_index,
            "segment_name": segment,
            "i": index if component == "bootstrap_null" else 0,
            "j": index if component != "bootstrap_null" else 0,
            "point_index": 0,
            "dataset_index": index,
            "tau": 0.5,
            "kappa": 0.25,
            "ell0": 0.0,
            "scenario": "null",
        }
        if component == "margin":
            task.update({"scenario": "at_margin", "margin_c": 0.5})
        elif component == "reported":
            task.update({"scenario": "reported_anchor_0.5", "c": 0.5, "reported_kind": "anchor"})
        elif component == "bootstrap_null":
            task["n_boot_sim"] = bootstrap_resamples
        tasks.append(task)
    return tasks


def _parallel_r0_grid_component(
    data: dict[str, object],
    segment: str,
    *,
    grid_points: tuple[tuple[float, float, float], ...],
    n_datasets: int,
    workers: int,
    anchor_set: str,
) -> pd.DataFrame:
    """Compute the R0 grid with one process task per simulated dataset."""
    tasks = [
        {
            "component": "r0_grid",
            "stream": 1,
            "segment": 0 if segment == "cl" else 1,
            "segment_name": segment,
            "i": point_index,
            "j": dataset_index,
            "point_index": point_index,
            "tau": tau,
            "kappa": kappa,
            "ell0": ell0,
            "dataset_index": dataset_index,
        }
        for point_index, (tau, kappa, ell0) in enumerate(grid_points)
        for dataset_index in range(n_datasets)
    ]
    results = _parallel_component_tasks(tasks, workers=workers, context={"data": data})
    grouped: dict[tuple[int, str, str], list[dict[str, object]]] = {}
    for result in results:
        for record in result["records"]:
            grouped.setdefault(
                (int(result["point_index"]), str(record["method"]), str(record["scheme"])), []
            ).append(record)
    rows: list[pd.DataFrame] = []
    for point_index, (tau, kappa, ell0) in enumerate(grid_points):
        for method in ("B0", "B1", "B1g"):
            schemes = (
                ("LOAO", "LOCO", "LOBO", "stage")
                if segment == "cl"
                else (
                    "LOAO",
                    "LOCO",
                    "stage",
                )
            )
            for scheme in schemes:
                rows.append(
                    r0_grid(
                        grouped[(point_index, method, scheme)],
                        method=method,
                        segment=segment,
                        scheme=scheme,
                        tau_sim=tau,
                        kappa_sim=kappa,
                        ell0=ell0,
                    )
                )
    result = pd.concat(rows, ignore_index=True)
    result.insert(3, "anchor_set", anchor_set)
    return result


def _parallel_decision_component(
    data: dict[str, object],
    segment: str,
    r0: pd.DataFrame,
    availability: pd.DataFrame,
    *,
    decision_points: tuple[tuple[float, float, float], ...],
    scenario: str,
    n_datasets: int,
    workers: int,
    margin_c: Mapping[tuple[float, float, float], float] | None = None,
) -> pd.DataFrame:
    """Compute null or at-margin decision records in indexed worker tasks."""
    tasks = []
    for point_index, (tau, kappa, ell0) in enumerate(decision_points):
        for dataset_index in range(n_datasets):
            task: dict[str, object] = {
                "component": "decision",
                "stream": 2,
                "segment": 0 if segment == "cl" else 1,
                "segment_name": segment,
                "i": point_index,
                "j": dataset_index,
                "point_index": point_index,
                "tau": tau,
                "kappa": kappa,
                "ell0": ell0,
                "scenario": scenario,
                "dataset_index": dataset_index,
            }
            if scenario == "at_margin":
                if margin_c is None:
                    raise DataContractError("at-margin worker tasks need calibrated c_m")
                task["margin_c"] = margin_c[(tau, kappa, ell0)]
            tasks.append(task)
    results = _parallel_component_tasks(
        tasks,
        workers=workers,
        context={
            "data": data,
            "r0": r0,
            "table": r0,
            "lattice_keys": _lattice_keys(r0, segment),
            "availability": availability,
        },
    )
    output = _power_table(results, segment)
    output.attrs["records"] = results
    return output


def _parallel_margin_evaluate(
    c: float,
    indices: Sequence[int],
    *,
    component: dict[str, object],
    segment: str,
    point_index: int,
    tau: float,
    kappa: float,
    ell0: float,
    r0: pd.DataFrame,
    workers: int,
    executor: ProcessPoolExecutor | None = None,
) -> tuple[float, int]:
    """Evaluate one bisection ordinate with indexed no-jackknife workers."""
    tasks = [
        {
            "component": "margin",
            "stream": 3,
            "segment": 0 if segment == "cl" else 1,
            "segment_name": segment,
            "i": point_index,
            "j": dataset_index,
            "point_index": point_index,
            "dataset_index": dataset_index,
            "tau": tau,
            "kappa": kappa,
            "ell0": ell0,
            "scenario": "at_margin",
            "margin_c": c,
        }
        for dataset_index in indices
    ]
    context = {
        "data": component,
        "r0": r0,
        "table": r0,
        "lattice_keys": _lattice_keys(r0, segment),
        "availability": _probe_availability(),
    }
    if executor is None:
        results = _parallel_component_tasks(tasks, workers=workers, context=context)
    else:
        results = _pool_results(executor, tasks)
    summary = run_scenario(results, scenario="margin", segment=segment).iloc[0]
    return float(summary["mean_r_tilde"]), int(summary["n_no_p"])


def _parallel_reported_component(
    data: dict[str, object],
    segment: str,
    r0: pd.DataFrame,
    availability: pd.DataFrame,
    *,
    n_datasets: int,
    workers: int,
) -> pd.DataFrame:
    """Compute all reported sensitivity curves with indexed worker tasks."""
    tasks: list[dict[str, object]] = []
    scenario_index = 0
    for reported_kind, prefix in (("anchor", "reported_anchor"), ("group", "reported_group")):
        for c in (0.25, 0.5, 0.75, 1.0):
            for dataset_index in range(n_datasets):
                tasks.append(
                    {
                        "component": "reported",
                        "stream": 4,
                        "segment": 0 if segment == "cl" else 1,
                        "segment_name": segment,
                        "i": scenario_index,
                        "j": dataset_index,
                        "point_index": scenario_index,
                        "dataset_index": dataset_index,
                        "scenario": f"{prefix}_{c:g}",
                        "c": c,
                        "reported_kind": reported_kind,
                    }
                )
            scenario_index += 1
    for dataset_index in range(n_datasets):
        tasks.append(
            {
                "component": "reported",
                "stream": 4,
                "segment": 0 if segment == "cl" else 1,
                "segment_name": segment,
                "i": scenario_index,
                "j": dataset_index,
                "point_index": scenario_index,
                "dataset_index": dataset_index,
                "scenario": "reported_shared_replicate",
                "c": 0.0,
                "shared_share": 0.25,
                "reported_kind": "anchor",
            }
        )
    results = _parallel_component_tasks(
        tasks,
        workers=workers,
        context={
            "data": data,
            "r0": r0,
            "table": r0,
            "lattice_keys": _lattice_keys(r0, segment),
            "availability": availability,
        },
    )
    return _power_table(results, segment)


def _parallel_bootstrap_null_component(
    data: dict[str, object],
    segment: str,
    r0: pd.DataFrame,
    availability: pd.DataFrame,
    *,
    n_datasets: int,
    n_boot_sim: int,
    workers: int,
) -> pd.DataFrame:
    """Compute the bootstrap-null rows with one worker task per null dataset."""
    tasks = [
        {
            "component": "bootstrap_null",
            "stream": 6,
            "segment": 0 if segment == "cl" else 1,
            "segment_name": segment,
            "i": dataset_index,
            "j": 0,
            "point_index": dataset_index,
            "dataset_index": dataset_index,
            "n_boot_sim": n_boot_sim,
        }
        for dataset_index in range(min(200, n_datasets))
    ]
    results = _parallel_component_tasks(
        tasks,
        workers=workers,
        context={
            "data": data,
            "r0": r0,
            "table": r0,
            "lattice_keys": _lattice_keys(r0, segment),
            "availability": availability,
        },
    )
    rows = [row for result in results for row in result["bootstrap_rows"]]
    return (
        pd.DataFrame(rows)
        .groupby(["segment", "statistic"], sort=True)
        .agg(
            n=("dataset_index", "size"),
            mean_lo=("mean_lo", "mean"),
            mean_hi=("mean_hi", "mean"),
            coverage=("coverage", "mean"),
            discarded=("discarded", "sum"),
        )
        .reset_index()
    )


def _parallel_e2prime_component(
    data: dict[str, object], *, n_datasets: int, workers: int
) -> dict[str, float]:
    """Compute E2-prime null draws in indexed workers."""
    tasks = [
        {
            "component": "e2prime",
            "stream": 5,
            "segment": 1,
            "segment_name": "tc",
            "i": 0,
            "j": dataset_index,
            "point_index": 0,
            "dataset_index": dataset_index,
        }
        for dataset_index in range(n_datasets)
    ]
    states = _read_e2prime_unit(list(data["genes"]))
    results = _parallel_component_tasks(
        tasks,
        workers=workers,
        context={"data": data, "e2prime_states": states},
    )
    values = np.asarray([float(result["r0"]) for result in results], dtype=float)
    return {
        "segment": "tc",
        "r0": float(values.mean()),
        "r0_se": float(values.std(ddof=0) / np.sqrt(values.size)),
    }


def _labelled_windows(
    arrays: Sequence[np.ndarray], labels: Sequence[Sequence[str]], units: Sequence[str]
) -> dict[str, dict[str, np.ndarray]]:
    """Attach each replicate row to its frozen label for bootstrap resampling."""
    if len(arrays) != len(labels) or len(arrays) != len(units):
        raise DataContractError("bootstrap arrays, labels and windows are not aligned")
    result: dict[str, dict[str, np.ndarray]] = {}
    for unit, values, row_labels in zip(units, arrays, labels, strict=True):
        if len(row_labels) != values.shape[0] or len(set(row_labels)) != len(row_labels):
            raise DataContractError(f"bootstrap labels are invalid for window {unit!r}")
        result[str(unit)] = {
            str(label): np.asarray(values[index : index + 1], dtype=float)
            for index, label in enumerate(row_labels)
        }
    return result


def _fixed_bootstrap_values(
    data: Mapping[str, object],
    segment: str,
    source_draw: Mapping[str, tuple[list[str], np.ndarray]],
    target_draw: Mapping[str, tuple[list[str], np.ndarray]],
    fixed_r0: Mapping[str, float],
) -> dict[str, float]:
    """Score B1 and B1g on labelled draws with the full-data R0 values."""
    units = data["design"]["anchors"]["unit_id"].astype(str).tolist()
    kept_units, discard = _endpoint._bootstrap_resample_status(
        "LOAO", data["design"]["anchors"], source_draw, target_draw, segment=segment
    )
    if discard:
        raise BootstrapDiscard("bootstrap left fewer than four paired LOAO windows")
    kept_indices = [units.index(unit) for unit in kept_units]
    source_arrays = [source_draw[unit][1] for unit in kept_units]
    target_arrays = [target_draw[unit][1] for unit in kept_units]
    design = dict(data["design"])
    anchors = design["anchors"]
    design["anchors"] = anchors.iloc[kept_indices].reset_index(drop=True)
    design["n_source"] = [array.shape[0] for array in source_arrays]
    design["n_target"] = [array.shape[0] for array in target_arrays]
    design["source_replicates"] = [source_draw[unit][0] for unit in kept_units]
    design["target_replicates"] = [target_draw[unit][0] for unit in kept_units]
    draw = SimulationResult(
        source_arrays,
        target_arrays,
        np.asarray([array.mean(axis=0) for array in source_arrays]),
        np.asarray([array.mean(axis=0) for array in target_arrays]),
        np.asarray([array.mean(axis=0) for array in target_arrays]),
        np.zeros(len(data["genes"])),
        np.ones(len(data["genes"])),
    )
    values: dict[str, float] = {}
    for method in ("B1", "B1g"):
        if method not in fixed_r0:
            raise DataContractError(f"full-data R0 is missing for bootstrap method {method!r}")
        value = _score_method(
            draw,
            design,
            segment,
            "LOAO",
            method,
            data["sigma_source"],
            data["sigma_target"],
            data["estimation_mask"],
            fixed_r0[method],
        )
        if not np.isfinite(value):
            raise BootstrapDiscard(f"bootstrap {method} statistic has no tested term")
        values[method] = float(value)
    return values


def _bootstrap_probe(
    data: dict[str, object],
    table: pd.DataFrame,
    availability: pd.DataFrame,
    segment: str,
    *,
    rng: np.random.Generator,
    n_boot: int,
) -> object:
    """Run the real hierarchical bootstrap refit path for timing."""
    units = data["design"]["anchors"]["unit_id"].astype(str).tolist()
    source = _labelled_windows(data["source_arrays"], data["design"]["source_replicates"], units)
    target = _labelled_windows(data["target_arrays"], data["design"]["target_replicates"], units)
    full_draw = SimulationResult(
        list(data["source_arrays"]),
        list(data["target_arrays"]),
        np.asarray([array.mean(axis=0) for array in data["source_arrays"]]),
        np.asarray([array.mean(axis=0) for array in data["target_arrays"]]),
        np.asarray([array.mean(axis=0) for array in data["target_arrays"]]),
        np.zeros(len(data["genes"])),
        np.ones(len(data["genes"])),
    )
    full_records = _run_component_dataset(
        "bootstrap_null",
        design=data["design"],
        draw=full_draw,
        sigma_source=data["sigma_source"],
        sigma_target=data["sigma_target"],
        estimation_mask=data["estimation_mask"],
        r0_table=table,
        availability=availability,
        segment=segment,
    )
    fixed_r0 = {
        str(item["method"]): float(item["r0"])
        for item in full_records
        if str(item["method"]) in {"B1", "B1g"}
    }

    result: object = None
    for statistic_name in ("R_tilde", "contrast"):
        result = hierarchical_bootstrap(
            source,
            target,
            lambda left, right, name=statistic_name: (
                lambda values: values["B1"] if name == "R_tilde" else values["B1g"] - values["B1"]
            )(_fixed_bootstrap_values(data, segment, left, right, fixed_r0)),
            rng=rng,
            n_boot=n_boot,
            min_train_windows=4,
        )
    return result


def _probe_mean_time(elapsed: float, component: str, probe_size: int) -> float:
    """Convert a probe batch duration to the component's reported unit."""
    repetitions = probe_size * probe_size if component == "bootstrap_null" else probe_size
    return float(elapsed) / float(repetitions)


def _probe_projection_seconds(
    parent_one_time: float,
    parallel_one_time: float,
    serial_seconds: Sequence[float],
    speedups: Sequence[float],
) -> float:
    """Add the disjoint probe setup and speedup-adjusted component terms."""
    if len(serial_seconds) != len(speedups) or any(float(value) <= 0 for value in speedups):
        raise DataContractError("probe projection terms are not aligned and positive")
    return (
        float(parent_one_time)
        + float(parallel_one_time)
        + sum(
            float(seconds) / float(speedup)
            for seconds, speedup in zip(serial_seconds, speedups, strict=True)
        )
    )


def _time_component(
    stream: int,
    segment: int,
    probe_size: int,
    *,
    prepared: dict[str, object],
) -> float:
    """Time the actual §5.2 component path on one frozen-design segment."""
    segment_name = "cl" if segment == 0 else "tc"
    data = prepared["data"]
    table = prepared["table"]
    availability = prepared["availability"]
    started = time.perf_counter()
    for index in range(probe_size):
        if stream == 5:
            rng = np.random.default_rng([stream, segment, 0, index, PREREG_SEED])
        else:
            rng = np.random.default_rng([stream, segment, index, 0, PREREG_SEED])
        if stream == 5:
            _e2prime_dataset(data, rng=rng, states=prepared.get("e2prime_states"))
            continue
        draw = simulate(
            data["design"],
            data["mu"],
            data["s2_source"],
            data["s2_target"],
            0.5,
            0.25,
            0.0,
            np.zeros_like(data["mu"]),
            rng=rng,
        )
        if stream == 1:
            _grid_probe(data, draw, segment_name, table)
        elif stream in {2, 4}:
            _run_component_dataset(
                "decision" if stream == 2 else "reported",
                design=data["design"],
                draw=draw,
                sigma_source=data["sigma_source"],
                sigma_target=data["sigma_target"],
                estimation_mask=data["estimation_mask"],
                r0_table=table,
                availability=availability,
                segment=segment_name,
            )
        elif stream == 3:
            _run_component_dataset(
                "margin",
                design=data["design"],
                draw=draw,
                sigma_source=data["sigma_source"],
                sigma_target=data["sigma_target"],
                estimation_mask=data["estimation_mask"],
                r0_table=table,
                availability=availability,
                segment=segment_name,
            )
        elif stream == 6:
            _bootstrap_probe(
                data,
                table,
                availability,
                segment_name,
                rng=rng,
                n_boot=probe_size,
            )
        else:
            _run_dataset(
                data["design"],
                draw,
                data["sigma_source"],
                data["sigma_target"],
                data["estimation_mask"],
                table,
                availability,
                segment_name,
                with_jackknife=False,
            )
    return _probe_mean_time(
        time.perf_counter() - started,
        "bootstrap_null" if stream == 6 else "dataset",
        probe_size,
    )


def timing_probe() -> float:
    """Print the §5.2 component projection and return projected hours."""
    specs = (
        ("R0-grid dataset", "r0_grid", 270 * N_R0, 5, 1, ("cl", "tc")),
        ("decision dataset with jackknife", "decision", 36 * 2 * N_SIM, 5, 2, ("cl", "tc")),
        ("margin-bisection dataset at one c", "margin", 36 * N_R0 * 11, 5, 3, ("cl", "tc")),
        ("reported scenario with jackknife", "reported", 9 * N_SIM, 5, 4, ("cl", "tc")),
        ("bootstrap-null resample", "bootstrap_null", 200 * N_BOOT_SIM, 20, 6, ("cl", "tc")),
        ("E2-prime dataset", "e2prime", N_SIM, 5, 5, ("tc",)),
    )
    preparations = {segment: _prepare_probe(segment) for segment in ("cl", "tc")}
    for segment, preparation in preparations.items():
        total_setup = float(preparation["table_build_seconds"]) + float(
            preparation["lattice_build_seconds"]
        )
        print(
            f"{segment} one-time table/lattice cost: {total_setup:.6f} s "
            f"(table {float(preparation['table_build_seconds']):.6f} s, "
            f"lattices {float(preparation['lattice_build_seconds']):.6f} s)"
        )
    parent_one_time = sum(
        float(preparation["table_build_seconds"]) for preparation in preparations.values()
    )
    parallel_one_time = 0.0
    serial_terms: list[float] = []
    speedup_terms: list[float] = []
    for segment in ("cl", "tc"):
        preparation = preparations[segment]
        context = _probe_worker_context(preparation)
        pool_started = time.perf_counter()
        with ProcessPoolExecutor(
            max_workers=PREREG_WORKERS,
            mp_context=mp.get_context("spawn"),
            initializer=_initialize_worker,
            initargs=(context,),
        ) as executor:
            ready = [executor.submit(_worker_ready) for _ in range(PREREG_WORKERS)]
            for future in ready:
                future.result()
            segment_parallel_one_time = time.perf_counter() - pool_started
            parallel_one_time += segment_parallel_one_time
            print(
                f"{segment} parallel one-time worker/lattice cost: "
                f"{segment_parallel_one_time:.6f} s"
            )
            for name, component, count, probe_size, stream, segments in specs:
                if segment not in segments:
                    continue
                measured = _time_component(
                    stream,
                    0 if segment == "cl" else 1,
                    probe_size,
                    prepared=preparation,
                )
                serial_seconds = measured * count
                tasks = _probe_tasks(
                    component,
                    segment,
                    4 * PREREG_WORKERS,
                    bootstrap_resamples=probe_size if component == "bootstrap_null" else N_BOOT_SIM,
                )
                _initialize_worker(context)
                serial_started = time.perf_counter()
                for task in tasks:
                    _dataset_worker(task)
                serial_batch = time.perf_counter() - serial_started
                parallel_started = time.perf_counter()
                _pool_results(executor, tasks)
                parallel_batch = time.perf_counter() - parallel_started
                speedup = serial_batch / parallel_batch if parallel_batch > 0 else 1.0
                serial_terms.append(serial_seconds)
                speedup_terms.append(speedup)
                print(
                    f"{name} [{segment}]: mean {measured:.6f} s x {count} = "
                    f"{serial_seconds / 3600:.3f} h; pool speedup {speedup:.3f}; "
                    f"serial_k {serial_seconds:.3f} s; parallel_k {serial_seconds / speedup:.3f} s"
                )
    print(f"Parent one-time cost: {parent_one_time:.6f} s")
    print(f"Parallel one-time cost: {parallel_one_time:.6f} s")
    component_projection = sum(
        seconds / speedup for seconds, speedup in zip(serial_terms, speedup_terms, strict=True)
    )
    print(f"Serial/speedup component total: {component_projection:.6f} s")
    print("Projection terms: parent + parallel + serial/speedup")
    projected_seconds = _probe_projection_seconds(
        parent_one_time, parallel_one_time, serial_terms, speedup_terms
    )
    projected_hours = projected_seconds / 3600.0
    print(f"Projected total over both segments: {projected_hours:.3f} h")
    if projected_hours > 24.0:
        print("Projected sum exceeds 24 hours; stopping before the full run.")
    return projected_hours


def _write_design_and_folds(output: Path) -> list[Path]:
    """Write the frozen design and fold inventory for a full run."""
    expr_dir = DERIVED_DIR / "expr0c2"
    anchor_sets = pd.read_csv(expr_dir / "anchor_sets.tsv", sep="\t", keep_default_na=False)
    replicates = pd.read_csv(expr_dir / "replicates.tsv", sep="\t", keep_default_na=False)
    census_dir = DERIVED_DIR / "census0c1"
    design_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []
    for segment, flag in (("cl", "in_cl_candidate"), ("tc", "in_tc_primary")):
        anchors = anchor_sets.loc[
            anchor_sets["segment"].astype(str).eq(segment) & _flag(anchor_sets[flag])
        ].copy()
        unitwin_name = "unitwin_cole_large.tsv" if segment == "cl" else "unitwin_tintori_cole.tsv"
        unitwin = pd.read_csv(
            census_dir / unitwin_name,
            sep="\t",
            keep_default_na=False,
            dtype={"stage_a": str},
        ).drop_duplicates(["unit_id", "stage_a"], keep="first")
        cell_lookup = unitwin.set_index(["unit_id", "stage_a"])["cells"]
        anchors["clade"] = [
            _clade_from_cells(
                str(cell_lookup.loc[(str(unit), str(stage))]),
                segment=segment,
            )
            for unit, stage in zip(anchors["unit_id"], anchors["stage_a"], strict=True)
        ]
        anchors["stage"] = anchors["stage_a"].astype(str)
        target_dataset = "large" if segment == "cl" else "cole"
        target_replicates = replicates.loc[
            (replicates["segment"].astype(str) == segment)
            & (replicates["dataset"].astype(str) == target_dataset)
            & _flag(replicates[flag])
        ]
        target_batches = (
            target_replicates.groupby("unit_id", sort=False)["replicate"]
            .agg(lambda values: "|".join(dict.fromkeys(values.astype(str))))
            .to_dict()
        )
        anchors["batch"] = [str(target_batches.get(str(unit), "")) for unit in anchors["unit_id"]]
        for dataset in ("cole", "large") if segment == "cl" else ("tintori", "cole"):
            mask = (
                (replicates["segment"].astype(str) == segment)
                & (replicates["dataset"].astype(str) == dataset)
                & _flag(replicates[flag])
            )
            selected = replicates.loc[mask]
            for unit_id, group in selected.groupby("unit_id", sort=False):
                design_rows.append(
                    {
                        "segment": segment,
                        "dataset": dataset,
                        "unit_id": str(unit_id),
                        "replicates": "|".join(dict.fromkeys(group["replicate"].astype(str))),
                        "n": int(len(group)),
                    }
                )
        schemes = (
            ("LOAO", "LOCO", "LOBO", "stage") if segment == "cl" else ("LOAO", "LOCO", "stage")
        )
        for scheme in schemes:
            for fold in folds(scheme, anchors, segment=segment):
                fold_rows.append(
                    {
                        "segment": segment,
                        "scheme": scheme,
                        "fold": fold.label,
                        "test": "|".join(fold.test),
                        "train": "|".join(fold.train),
                        "held_out_batch": fold.held_out_batch or "",
                    }
                )
    paths = [output / "design.tsv", output / "folds.tsv"]
    write_tsv(pd.DataFrame(design_rows), paths[0])
    write_tsv(pd.DataFrame(fold_rows), paths[1])
    return paths


def _prereg_input_paths() -> list[Path]:
    """Return every unique frozen file read by the preregistration run."""
    expr_dir = DERIVED_DIR / "expr0c2"
    census_dir = DERIVED_DIR / "census0c1"
    return [
        expr_dir / "anchor_sets.tsv",
        expr_dir / "gene_groups.tsv",
        expr_dir / "noise_ceiling.tsv",
        expr_dir / "pseudobulk_cl_cole.tsv",
        expr_dir / "pseudobulk_cl_large.tsv",
        expr_dir / "pseudobulk_tc_tintori.tsv",
        expr_dir / "pseudobulk_tc_cole.tsv",
        expr_dir / "replicates.tsv",
        census_dir / "unitwin_cole_large.tsv",
        census_dir / "unitwin_tintori_cole.tsv",
    ]


def _r0_grid_component(
    data: dict[str, object],
    segment: str,
    *,
    grid_points: tuple[tuple[float, float, float], ...] | None = None,
    n_datasets: int = N_R0,
    anchor_set: str = "candidate",
) -> pd.DataFrame:
    """Compute the §5.2 R0 grid from simulated dataset records."""
    rows: list[pd.DataFrame] = []
    points = grid_points or tuple(product(TAU_GRID, KAPPA_GRID, ELL0_GRID))
    for point_index, (tau, kappa, ell0) in enumerate(points):
        grouped: dict[tuple[str, str], list[dict[str, float]]] = {
            (method, scheme): []
            for method in ("B0", "B1", "B1g")
            for scheme in (
                ("LOAO", "LOCO", "LOBO", "stage") if segment == "cl" else ("LOAO", "LOCO", "stage")
            )
        }
        for dataset_index in range(n_datasets):
            rng = np.random.default_rng(
                [1, 0 if segment == "cl" else 1, point_index, dataset_index, PREREG_SEED]
            )
            draw = simulate(
                data["design"],
                data["mu"],
                data["s2_source"],
                data["s2_target"],
                tau,
                kappa,
                ell0,
                np.zeros_like(data["mu"]),
                rng=rng,
            )
            coordinates = _fit_coordinates(
                draw,
                data["design"],
                data["sigma_source"],
                data["sigma_target"],
                data["estimation_mask"],
            )
            for method, scheme in grouped:
                grouped[(method, scheme)].append(
                    {
                        "r_raw": _score_method(
                            draw,
                            data["design"],
                            segment,
                            scheme,
                            method,
                            data["sigma_source"],
                            data["sigma_target"],
                            data["estimation_mask"],
                            1.0,
                        ),
                        "tau_hat": coordinates[0],
                        "kappa_hat": coordinates[1],
                        "ell_bar": coordinates[2],
                    }
                )
        for (method, scheme), records in grouped.items():
            rows.append(
                r0_grid(
                    records,
                    method=method,
                    segment=segment,
                    scheme=scheme,
                    tau_sim=tau,
                    kappa_sim=kappa,
                    ell0=ell0,
                )
            )
    result = pd.concat(rows, ignore_index=True)
    result.insert(3, "anchor_set", anchor_set)
    return result


def _decision_records(
    data: dict[str, object],
    segment: str,
    table: pd.DataFrame,
    scenario: str,
    stream: int,
    *,
    count: int = N_SIM,
    extra_error: float = 0.0,
    decision_points: tuple[tuple[float, float, float], ...] | None = None,
    margin_c: Mapping[tuple[float, float, float], float] | None = None,
    availability: pd.DataFrame | None = None,
) -> list[dict[str, object]]:
    """Run null, margin or reported datasets through the complete runner."""
    records: list[dict[str, object]] = []
    segment_index = 0 if segment == "cl" else 1
    points = decision_points or tuple(product(TAU_DEC, KAPPA_DEC, ELL0_DEC))
    availability_frame = _probe_availability() if availability is None else availability
    for point_index, (tau, kappa, ell0) in enumerate(points):
        for dataset_index in range(count):
            rng = np.random.default_rng(
                [stream, segment_index, point_index, dataset_index, PREREG_SEED]
            )
            eta = np.zeros_like(data["mu"])
            if scenario == "at_margin":
                if margin_c is None:
                    raise DataContractError("at-margin records need calibrated margin values")
                extra_error = float(margin_c[(tau, kappa, ell0)])
            if extra_error:
                variance = (
                    data["sigma_target"][None, :] ** 2
                    / np.asarray(data["design"]["n_target"])[:, None]
                )
                variance += (
                    np.exp(2.0 * ell0)
                    * data["sigma_source"][None, :] ** 2
                    / np.asarray(data["design"]["n_source"])[:, None]
                )
                eta = extra_error * rng.normal(0.0, np.sqrt(variance), size=data["mu"].shape)
            draw = simulate(
                data["design"],
                data["mu"],
                data["s2_source"],
                data["s2_target"],
                tau,
                kappa,
                ell0,
                eta,
                rng=rng,
            )
            dataset_records = _run_component_dataset(
                "decision" if scenario in {"null", "at_margin"} else "reported",
                design=data["design"],
                draw=draw,
                sigma_source=data["sigma_source"],
                sigma_target=data["sigma_target"],
                estimation_mask=data["estimation_mask"],
                r0_table=table,
                availability=availability_frame,
                segment=segment,
            )
            selected = next(
                record
                for record in dataset_records
                if record["method"] == "B1" and record["scheme"] == "LOAO"
            )
            selected = dict(selected)
            selected.update(
                {
                    "scenario": scenario,
                    "tau": tau,
                    "kappa": kappa,
                    "ell0": ell0,
                    "dataset_index": dataset_index,
                }
            )
            records.append(selected)
    return records


def _power_table(records: list[dict[str, object]], segment: str) -> pd.DataFrame:
    """Aggregate per-dataset B1 LOAO records into power rows."""
    output: list[pd.DataFrame] = []
    frame = pd.DataFrame(records)
    for (scenario, tau, kappa, ell0), group in frame.groupby(
        ["scenario", "tau", "kappa", "ell0"], sort=True
    ):
        summary = run_scenario(group.to_dict("records"), scenario=str(scenario), segment=segment)
        summary.insert(1, "tau", float(tau))
        summary.insert(2, "kappa", float(kappa))
        summary.insert(3, "ell0", float(ell0))
        output.append(summary)
    return pd.concat(output, ignore_index=True)


def _decision_summary(availability: pd.DataFrame, segments: Sequence[str]) -> pd.DataFrame:
    """Count passing decision points and locally certified cells per segment."""
    rows: list[dict[str, object]] = []
    for segment in segments:
        frame = availability.loc[availability["segment"].astype(str).eq(segment)].copy()
        if frame.empty:
            raise DataContractError(f"availability is missing segment {segment!r}")
        sufficient_points = int(frame["sufficient"].astype(bool).sum())
        adverse_points = int(frame["adverse_valid"].astype(bool).sum())
        axes = tuple(
            sorted(frame[column].astype(float).unique()) for column in ("tau", "kappa", "ell0")
        )
        sufficient_cells = 0
        adverse_cells = 0
        if all(len(axis) >= 2 for axis in axes):
            lookup = {
                (float(row["tau"]), float(row["kappa"]), float(row["ell0"])): row
                for row in frame.to_dict("records")
            }
            for i in range(len(axes[0]) - 1):
                for j in range(len(axes[1]) - 1):
                    for k in range(len(axes[2]) - 1):
                        vertices = product(
                            axes[0][i : i + 2], axes[1][j : j + 2], axes[2][k : k + 2]
                        )
                        vertex_rows = []
                        for vertex in vertices:
                            key = tuple(float(value) for value in vertex)
                            if key not in lookup:
                                raise DataContractError(
                                    f"availability is missing vertex {key} for segment {segment!r}"
                                )
                            vertex_rows.append(lookup[key])
                        sufficient_cells += int(all(bool(row["sufficient"]) for row in vertex_rows))
                        adverse_cells += int(all(bool(row["adverse_valid"]) for row in vertex_rows))
        rows.append(
            {
                "segment": segment,
                "n_sufficient_points": sufficient_points,
                "n_adverse_points": adverse_points,
                "n_sufficient_cells": sufficient_cells,
                "n_adverse_valid_cells": adverse_cells,
                "status": "completed",
            }
        )
    return pd.DataFrame(rows)


def _calibration_component(
    data: dict[str, object],
    segment: str,
    r0: pd.DataFrame,
    decision_points: tuple[tuple[float, float, float], ...],
    *,
    n_datasets: int,
    workers: int | None = None,
) -> pd.DataFrame:
    """Calibrate c_m for every requested decision point before margin simulation."""
    rows: list[dict[str, object]] = []
    if workers is None:
        executor_context = None
        executor = None
    else:
        executor_context = {
            "data": data,
            "r0": r0,
            "table": r0,
            "lattice_keys": _lattice_keys(r0, segment),
            "availability": _probe_availability(),
        }
        executor = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=_initialize_worker,
            initargs=(executor_context,),
        )
    try:
        if executor is not None:
            # Make the pool's per-process lattice caches part of the setup cost,
            # not an unmeasured cost of the first bisection ordinate.
            warmup = [executor.submit(_worker_warmup) for _ in range(workers)]
            for future in warmup:
                future.result()
        for point_index, (tau, kappa, ell0) in enumerate(decision_points):
            evaluator = (
                partial(
                    _parallel_margin_evaluate,
                    component=data,
                    segment=segment,
                    point_index=point_index,
                    tau=tau,
                    kappa=kappa,
                    ell0=ell0,
                    r0=r0,
                    workers=workers,
                    executor=executor,
                )
                if workers is not None
                else partial(
                    _evaluate_margin,
                    component=data,
                    segment=segment,
                    point_index=point_index,
                    tau=tau,
                    kappa=kappa,
                    ell0=ell0,
                    r0=r0,
                )
            )
            calibration = calibrate_margin(
                evaluator,
                base_draws=list(range(n_datasets)),
            )
            rows.append(
                {
                    "segment": segment,
                    "tau": tau,
                    "kappa": kappa,
                    "ell0": ell0,
                    "c_m": calibration.c_m,
                    "steps": calibration.steps,
                    "evaluations": calibration.evaluations,
                    "no_p_count": calibration.no_p_count,
                }
            )
    finally:
        if executor is not None:
            executor.shutdown()
    return pd.DataFrame(rows)


def _decision_component(
    data: dict[str, object],
    segment: str,
    r0: pd.DataFrame,
    availability: pd.DataFrame,
    calibration: pd.DataFrame,
    decision_points: tuple[tuple[float, float, float], ...],
    *,
    scenario: str,
    n_datasets: int,
    margin_c: Mapping[tuple[float, float, float], float] | None = None,
) -> pd.DataFrame:
    """Run one null or calibrated at-margin decision component."""
    records = _decision_records(
        data,
        segment,
        r0,
        scenario,
        2,
        count=n_datasets,
        decision_points=decision_points,
        margin_c=margin_c,
        availability=availability,
    )
    output = _power_table(records, segment)
    output.attrs["records"] = records
    return output


def _reported_records(
    data: dict[str, object],
    segment: str,
    r0: pd.DataFrame,
    availability: pd.DataFrame,
    *,
    scenario: str,
    scenario_index: int,
    c: float,
    count: int,
    shared_share: float = 0.0,
) -> list[dict[str, object]]:
    """Generate one reported sensitivity curve at the null decision point."""
    records: list[dict[str, object]] = []
    groups = data["design"]["anchors"]["group"].astype(str).tolist()
    unique_groups = list(dict.fromkeys(groups))
    variance = data["sigma_target"][None, :] ** 2 / np.asarray(data["design"]["n_target"])[:, None]
    variance += data["sigma_source"][None, :] ** 2 / np.asarray(data["design"]["n_source"])[:, None]
    for dataset_index in range(count):
        rng = np.random.default_rng(
            [4, 0 if segment == "cl" else 1, scenario_index, dataset_index, PREREG_SEED]
        )
        eta = np.zeros_like(data["mu"])
        if c != 0:
            if scenario.startswith("reported_group"):
                group_noise = {
                    group: rng.normal(0.0, np.sqrt(variance[0])) for group in unique_groups
                }
                xi = np.asarray([group_noise[group] for group in groups])
            else:
                xi = rng.normal(0.0, np.sqrt(variance), size=data["mu"].shape)
            eta = c * xi
        draw = simulate(
            data["design"],
            data["mu"],
            data["s2_source"],
            data["s2_target"],
            0.0,
            0.0,
            0.0,
            eta,
            rng=rng,
            shared_share=shared_share,
        )
        selected = next(
            item
            for item in _run_component_dataset(
                "reported",
                design=data["design"],
                draw=draw,
                sigma_source=data["sigma_source"],
                sigma_target=data["sigma_target"],
                estimation_mask=data["estimation_mask"],
                r0_table=r0,
                availability=availability,
                segment=segment,
            )
            if item["method"] == "B1" and item["scheme"] == "LOAO"
        )
        selected = dict(selected)
        selected.update(
            {
                "scenario": scenario,
                "tau": 0.0,
                "kappa": 0.0,
                "ell0": 0.0,
                "dataset_index": dataset_index,
            }
        )
        records.append(selected)
    return records


def _reported_component(
    data: dict[str, object],
    segment: str,
    r0: pd.DataFrame,
    availability: pd.DataFrame,
    *,
    n_datasets: int,
) -> pd.DataFrame:
    """Compute the anchor, group, and shared-replicate reported curves."""
    frames: list[pd.DataFrame] = []
    scenario_index = 0
    for level, prefix in (("anchor", "reported_anchor"), ("group", "reported_group")):
        del level
        for c in (0.25, 0.5, 0.75, 1.0):
            records = _reported_records(
                data,
                segment,
                r0,
                availability,
                scenario=f"{prefix}_{c:g}",
                scenario_index=scenario_index,
                c=c,
                count=n_datasets,
            )
            frames.append(_power_table(records, segment))
            scenario_index += 1
    shared_records = _reported_records(
        data,
        segment,
        r0,
        availability,
        scenario="reported_shared_replicate",
        scenario_index=scenario_index,
        c=0.0,
        count=n_datasets,
        shared_share=0.25,
    )
    frames.append(_power_table(shared_records, segment))
    return pd.concat(frames, ignore_index=True)


def _bootstrap_null_component(
    data: dict[str, object],
    segment: str,
    r0: pd.DataFrame,
    availability: pd.DataFrame,
    *,
    n_datasets: int,
    n_boot_sim: int,
) -> pd.DataFrame:
    """Check the reported bootstrap for B1 R-tilde and the B1g contrast."""
    units = data["design"]["anchors"]["unit_id"].astype(str).tolist()
    rows: list[dict[str, object]] = []
    segment_index = 0 if segment == "cl" else 1
    for dataset_index in range(min(200, n_datasets)):
        draw_rng = np.random.default_rng([6, segment_index, dataset_index, 0, PREREG_SEED])
        draw = simulate(
            data["design"],
            data["mu"],
            data["s2_source"],
            data["s2_target"],
            0.0,
            0.0,
            0.0,
            np.zeros_like(data["mu"]),
            rng=draw_rng,
        )
        base_source = _labelled_windows(
            draw.source_replicates, data["design"]["source_replicates"], units
        )
        base_target = _labelled_windows(
            draw.target_replicates, data["design"]["target_replicates"], units
        )
        full_records = _run_component_dataset(
            "bootstrap_null",
            design=data["design"],
            draw=draw,
            sigma_source=data["sigma_source"],
            sigma_target=data["sigma_target"],
            estimation_mask=data["estimation_mask"],
            r0_table=r0,
            availability=availability,
            segment=segment,
        )
        fixed_r0 = {
            str(item["method"]): float(item["r0"])
            for item in full_records
            if str(item["method"]) in {"B1", "B1g"}
        }

        bootstrap_results: list[tuple[str, object, float]] = []
        for statistic_name, null_value in (("R_tilde", 1.0), ("contrast", 0.0)):
            result = hierarchical_bootstrap(
                base_source,
                base_target,
                lambda left, right, name=statistic_name, fixed=fixed_r0: (
                    lambda values: (
                        values["B1"] if name == "R_tilde" else values["B1g"] - values["B1"]
                    )
                )(_fixed_bootstrap_values(data, segment, left, right, fixed_r0=fixed)),
                rng=draw_rng,
                n_boot=n_boot_sim,
                min_train_windows=4,
            )
            bootstrap_results.append((statistic_name, result, null_value))
        for statistic_name, result, null_value in bootstrap_results:
            rows.append(
                {
                    "segment": segment,
                    "statistic": statistic_name,
                    "dataset_index": dataset_index,
                    "mean_lo": result.lo,
                    "mean_hi": result.hi,
                    "coverage": float(result.lo <= null_value <= result.hi)
                    if result.computed
                    else np.nan,
                    "discarded": result.discarded,
                    "computed": result.computed,
                }
            )
    frame = pd.DataFrame(rows)
    return (
        frame.groupby(["segment", "statistic"], sort=True)
        .agg(
            n=("dataset_index", "size"),
            mean_lo=("mean_lo", "mean"),
            mean_hi=("mean_hi", "mean"),
            coverage=("coverage", "mean"),
            discarded=("discarded", "sum"),
        )
        .reset_index()
    )


def _full_run_components(
    inputs: Mapping[str, object],
    *,
    segments: tuple[str, ...] = ("cl", "tc"),
    grid_points: tuple[tuple[float, float, float], ...] | None = None,
    decision_points: tuple[tuple[float, float, float], ...] | None = None,
    n_r0: int = N_R0,
    n_sim: int = N_SIM,
    n_boot_sim: int = N_BOOT_SIM,
    workers: int | None = None,
) -> dict[str, pd.DataFrame]:
    """Compute every §5.2 component before any §5.3 table is written."""
    points = decision_points or tuple(product(TAU_DEC, KAPPA_DEC, ELL0_DEC))
    r0_frames: list[pd.DataFrame] = []
    for segment in segments:
        data = inputs[segment]
        if isinstance(data, Mapping):
            anchor_set = str(data.get("anchor_set", "candidate" if segment == "cl" else "primary"))
            points_for_r0 = grid_points or tuple(product(TAU_GRID, KAPPA_GRID, ELL0_GRID))
            if workers is None:
                primary_r0 = _r0_grid_component(
                    data,
                    segment,
                    grid_points=grid_points,
                    n_datasets=n_r0,
                    anchor_set=anchor_set,
                )
            else:
                primary_r0 = _parallel_r0_grid_component(
                    data,
                    segment,
                    grid_points=points_for_r0,
                    n_datasets=n_r0,
                    workers=workers,
                    anchor_set=anchor_set,
                )
            r0_frames.append(primary_r0)
            if segment == "cl" and str(data.get("anchor_set")) == "candidate":
                sensitivity = _segment_inputs("cl", anchor_set="with_sensitivity")
                if workers is None:
                    sensitivity_r0 = _r0_grid_component(
                        sensitivity,
                        segment,
                        grid_points=grid_points,
                        n_datasets=n_r0,
                        anchor_set="with_sensitivity",
                    )
                else:
                    sensitivity_r0 = _parallel_r0_grid_component(
                        sensitivity,
                        segment,
                        grid_points=points_for_r0,
                        n_datasets=n_r0,
                        workers=workers,
                        anchor_set="with_sensitivity",
                    )
                sensitivity_r0 = sensitivity_r0.loc[
                    sensitivity_r0["method"].eq("B1") & sensitivity_r0["scheme"].eq("LOAO")
                ]
                r0_frames.append(sensitivity_r0)
        else:
            r0_frames.append(_r0_grid_component(data, segment))
    r0 = pd.concat(r0_frames, ignore_index=True)

    calibration_frames: list[pd.DataFrame] = []
    for segment in segments:
        data = inputs[segment]
        calibration_frames.append(
            _calibration_component(
                data,
                segment,
                r0,
                points,
                n_datasets=n_r0,
                workers=workers,
            )
        )
    calibration = pd.concat(calibration_frames, ignore_index=True)
    margin_lookup = {
        (str(row.segment), float(row.tau), float(row.kappa), float(row.ell0)): float(row.c_m)
        for row in calibration.itertuples(index=False)
    }

    null_frames: list[pd.DataFrame] = []
    margin_frames: list[pd.DataFrame] = []
    reported_frames: list[pd.DataFrame] = []
    availability_rows: list[dict[str, object]] = []
    for segment in segments:
        data = inputs[segment]
        availability = _probe_availability()
        segment_margin = {point: margin_lookup[(segment, *point)] for point in points}
        if workers is None:
            null_power = _decision_component(
                data,
                segment,
                r0,
                availability,
                calibration,
                points,
                scenario="null",
                n_datasets=n_sim,
            )
            margin_power = _decision_component(
                data,
                segment,
                r0,
                availability,
                calibration,
                points,
                scenario="at_margin",
                n_datasets=n_sim,
                margin_c=segment_margin,
            )
        else:
            null_power = _parallel_decision_component(
                data,
                segment,
                r0,
                availability,
                decision_points=points,
                scenario="null",
                n_datasets=n_sim,
                workers=workers,
            )
            margin_power = _parallel_decision_component(
                data,
                segment,
                r0,
                availability,
                decision_points=points,
                scenario="at_margin",
                n_datasets=n_sim,
                workers=workers,
                margin_c=segment_margin,
            )
        null_frames.append(null_power)
        margin_frames.append(margin_power)
        d2_records = [
            dict(record, segment=record.get("segment_name", record.get("segment")))
            for record in null_power.attrs.get("records", [])
        ]
        d2_q99 = _powersim.null_d2_quantile(d2_records, segment=segment)
        if {"tau", "kappa", "ell0"}.issubset(null_power.columns):
            for point in points:
                tau, kappa, ell0 = point
                null_row = null_power.loc[
                    (null_power["tau"] == tau)
                    & (null_power["kappa"] == kappa)
                    & (null_power["ell0"] == ell0)
                ].iloc[0]
                margin_row = margin_power.loc[
                    (margin_power["tau"] == tau)
                    & (margin_power["kappa"] == kappa)
                    & (margin_power["ell0"] == ell0)
                ].iloc[0]
                availability_rows.append(
                    {
                        "segment": segment,
                        "tau": tau,
                        "kappa": kappa,
                        "ell0": ell0,
                        "sufficient": bool(
                            null_row["p_sufficient_lower"] >= POWER_MIN
                            and margin_row["p_sufficient_upper"] <= VALIDITY_MAX
                        ),
                        "adverse_valid": bool(null_row["p_clearly_upper"] <= VALIDITY_MAX),
                        "power_lower": null_row["p_sufficient_lower"],
                        "validity_upper": margin_row["p_sufficient_upper"],
                        "adverse_upper": null_row["p_clearly_upper"],
                        "power_min": POWER_MIN,
                        "validity_max": VALIDITY_MAX,
                        "d2_q99": d2_q99,
                    }
                )
    for segment in segments:
        reported_frames.append(
            _reported_component(
                inputs[segment],
                segment,
                r0,
                _probe_availability(),
                n_datasets=n_sim,
            )
            if workers is None
            else _parallel_reported_component(
                inputs[segment],
                segment,
                r0,
                _probe_availability(),
                n_datasets=n_sim,
                workers=workers,
            )
        )

    power = pd.concat([*null_frames, *margin_frames, *reported_frames], ignore_index=True)
    margin_power = pd.concat(margin_frames, ignore_index=True)
    if "p_sufficient" not in calibration.columns:
        calibration = calibration.merge(
            margin_power[["segment", "tau", "kappa", "ell0", "p_sufficient"]],
            on=["segment", "tau", "kappa", "ell0"],
            how="left",
            validate="one_to_one",
        )
    bootstrap_frames = [
        (
            _bootstrap_null_component(
                inputs[segment],
                segment,
                r0,
                _probe_availability(),
                n_datasets=n_sim,
                n_boot_sim=n_boot_sim,
            )
            if workers is None
            else _parallel_bootstrap_null_component(
                inputs[segment],
                segment,
                r0,
                _probe_availability(),
                n_datasets=n_sim,
                n_boot_sim=n_boot_sim,
                workers=workers,
            )
        )
        for segment in segments
    ]
    bootstrap = pd.concat(bootstrap_frames, ignore_index=True)
    if "tc" in segments:
        e2prime_result = (
            _e2prime_component(inputs["tc"], n_datasets=n_sim)
            if workers is None
            else _parallel_e2prime_component(inputs["tc"], n_datasets=n_sim, workers=workers)
        )
        e2prime = (
            e2prime_result
            if isinstance(e2prime_result, pd.DataFrame)
            else pd.DataFrame([e2prime_result])
        )
    else:
        e2prime = pd.DataFrame(columns=["segment", "r0", "r0_se"])
    summary = _decision_summary(pd.DataFrame(availability_rows), segments)
    summary.insert(1, "n_r0_rows", len(r0))
    summary.insert(2, "n_power_rows", len(power))
    summary.insert(3, "n_availability_rows", len(availability_rows))
    return {
        "r0.tsv": r0,
        "power.tsv": power,
        "margin_calibration.tsv": calibration,
        "availability.tsv": pd.DataFrame(
            availability_rows,
            columns=[
                "segment",
                "tau",
                "kappa",
                "ell0",
                "sufficient",
                "adverse_valid",
                "power_lower",
                "validity_upper",
                "adverse_upper",
                "power_min",
                "validity_max",
                "d2_q99",
            ],
        ),
        "bootstrap_null.tsv": bootstrap,
        "e2prime_r0.tsv": e2prime,
        "summary0d1.tsv": summary,
    }


def _read_e2prime_unit(genes: list[str]) -> dict[str, np.ndarray]:
    """Read the frozen U0073 Cole and Tintori replicate states for E2-prime."""
    expr_dir = DERIVED_DIR / "expr0c2"
    cole = _read_tsv(expr_dir / "pseudobulk_tc_cole.tsv")
    tintori = _read_tsv(expr_dir / "pseudobulk_tc_tintori.tsv")
    cole_unit = cole.loc[cole["unit_id"].astype(str).eq("U0073")]
    tintori_unit = tintori.loc[tintori["unit_id"].astype(str).eq("U0073")]
    cole15 = cole_unit.loc[cole_unit["stage_b"].astype(str).eq("15"), genes]
    cole28 = cole_unit.loc[cole_unit["stage_b"].astype(str).eq("28"), genes]
    tintori_unique = tintori_unit.drop_duplicates("replicate", keep="first")
    tintori_values = tintori_unique[genes]
    if len(cole15) != 3 or len(cole28) != 4 or len(tintori_values) != 4:
        raise DataContractError("U0073 E2-prime replicate counts are not 3, 4, and 4")
    return {
        "cole15": cole15.to_numpy(float),
        "cole28": cole28.to_numpy(float),
        "tintori": tintori_values.to_numpy(float),
    }


def _e2prime_dataset(
    data: dict[str, object],
    *,
    rng: np.random.Generator,
    states: Mapping[str, np.ndarray] | None = None,
) -> float:
    """Simulate and score one U0073 E2-prime dataset."""
    primary = simulate(
        data["design"],
        data["mu"],
        data["s2_source"],
        data["s2_target"],
        0.0,
        0.0,
        0.0,
        np.zeros_like(data["mu"]),
        rng=rng,
    )
    if states is None:
        states = _read_e2prime_unit(list(data["genes"]))
    cole15 = states["cole15"]
    cole28 = states["cole28"]
    tintori = states["tintori"]
    mu15 = cole15.mean(axis=0)
    mu28 = cole28.mean(axis=0)
    tintori_truth = (1.0 - LAMBDA_24) * mu15 + LAMBDA_24 * mu28
    cole15_draw = mu15 + rng.normal(0.0, np.sqrt(cole15.var(axis=0, ddof=1)), size=cole15.shape)
    cole28_draw = mu28 + rng.normal(0.0, np.sqrt(cole28.var(axis=0, ddof=1)), size=cole28.shape)
    tintori_draw = tintori_truth + rng.normal(
        0.0, np.sqrt(tintori.var(axis=0, ddof=1)), size=tintori.shape
    )
    fit = fit_b1(
        primary.source_means,
        primary.target_means,
        data["estimation_mask"],
        data["sigma_source"],
        data["sigma_target"],
        np.asarray(data["design"]["n_source"]),
        np.asarray(data["design"]["n_target"]),
    )
    predicted = predict_b1(fit, tintori_draw.mean(axis=0, keepdims=True))[0]
    interpolation = (1.0 - LAMBDA_24) * cole15_draw.mean(axis=0) + LAMBDA_24 * cole28_draw.mean(
        axis=0
    )
    variance = data["sigma_target"] ** 2 * (
        (1.0 - LAMBDA_24) ** 2 / cole15.shape[0] + LAMBDA_24**2 / cole28.shape[0]
    )
    variance += np.exp(2.0 * fit.ell_star) * data["sigma_source"] ** 2 / tintori.shape[0]
    evaluation_mask = np.asarray(data["evaluation_mask"], dtype=bool)
    if evaluation_mask.shape != (len(data["genes"]),) or not evaluation_mask.any():
        raise DataContractError("E2-prime evaluation_mask is invalid")
    return float(
        e2prime(
            interpolation[evaluation_mask],
            predicted[evaluation_mask],
            variance[evaluation_mask],
        )
    )


def _e2prime_component(data: dict[str, object], *, n_datasets: int = N_SIM) -> dict[str, float]:
    """Compute the E2-prime null ratio from simulated bracket-state replicates."""
    states = _read_e2prime_unit(list(data["genes"]))
    values: list[float] = []
    for dataset_index in range(n_datasets):
        rng = np.random.default_rng([5, 1, 0, dataset_index, PREREG_SEED])
        values.append(_e2prime_dataset(data, rng=rng, states=states))
    array = np.asarray(values, dtype=float)
    return {
        "segment": "tc",
        "r0": float(array.mean()),
        "r0_se": float(array.std(ddof=0) / np.sqrt(array.size)),
    }


def _evaluate_margin(
    c: float,
    indices: list[int],
    *,
    component: dict[str, object],
    segment: str,
    point_index: int,
    tau: float,
    kappa: float,
    ell0: float,
    r0: pd.DataFrame,
) -> tuple[float, int]:
    """Evaluate one common-random-number margin-bisection ordinate."""
    records: list[dict[str, object]] = []
    for dataset_index in indices:
        rng = np.random.default_rng(
            [3, 0 if segment == "cl" else 1, point_index, dataset_index, PREREG_SEED]
        )
        variance = (
            component["sigma_target"][None, :] ** 2
            / np.asarray(component["design"]["n_target"])[:, None]
        )
        variance += (
            np.exp(2.0 * ell0)
            * component["sigma_source"][None, :] ** 2
            / np.asarray(component["design"]["n_source"])[:, None]
        )
        eta = c * rng.normal(0.0, np.sqrt(variance), size=component["mu"].shape)
        draw = simulate(
            component["design"],
            component["mu"],
            component["s2_source"],
            component["s2_target"],
            tau,
            kappa,
            ell0,
            eta,
            rng=rng,
        )
        selected = next(
            item
            for item in _run_component_dataset(
                "margin",
                design=component["design"],
                draw=draw,
                sigma_source=component["sigma_source"],
                sigma_target=component["sigma_target"],
                estimation_mask=component["estimation_mask"],
                r0_table=r0,
                availability=_probe_availability(),
                segment=segment,
            )
            if item["method"] == "B1" and item["scheme"] == "LOAO"
        )
        records.append(selected)
    summary = run_scenario(records, scenario="margin", segment=segment).iloc[0]
    return float(summary["mean_r_tilde"]), int(summary["n_no_p"])


def full_run() -> int:
    """Run every §5.2 component and write only tables computed by those components."""
    output = DERIVED_DIR / "prereg0d1"
    output.mkdir(parents=True, exist_ok=True)
    run = start_run(
        "prereg0d1",
        {
            "PREREG_SEED": PREREG_SEED,
            "index_scheme": "np.random.default_rng([stream, segment, i, j, PREREG_SEED])",
            "N_SIM": N_SIM,
            "N_R0": N_R0,
            "N_BOOT_SIM": N_BOOT_SIM,
            "N_BOOT": N_BOOT,
            "PREREG_WORKERS": PREREG_WORKERS,
            "start_method": mp.get_start_method(allow_none=True) or "spawn",
        },
    )
    for path in _prereg_input_paths():
        run.add_input(path)
    inputs = {
        segment: _segment_inputs(
            segment,
            anchor_set="candidate" if segment == "cl" else "primary",
        )
        for segment in ("cl", "tc")
    }
    frames = _full_run_components(inputs, workers=PREREG_WORKERS)
    paths = _write_design_and_folds(output)
    for name, frame in frames.items():
        path = output / name
        write_tsv(frame, path)
        paths.append(path)
    for path in paths:
        run.add_output(path)
    run.finish()
    return 0


def main() -> int:
    """Parse the one optional timing flag and run the preregistration script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing-probe", action="store_true")
    args = parser.parse_args()
    if args.timing_probe:
        timing_probe()
        return 0
    return full_run()


if __name__ == "__main__":
    raise SystemExit(main())
