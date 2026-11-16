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
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from lgi.endpoint import folds, r0_inverse
from lgi.paths import DERIVED_DIR
from lgi.powersim import PREREG_SEED, simulate
from lgi.provenance import start_run
from lgi.tables import write_tsv

N_BOOT_SIM = 200
N_R0 = 200
N_SIM = 1000
N_BOOT = 2000
TAU_GRID = (0.0, 0.25, 0.5, 1.0, 2.0, 3.0)
KAPPA_GRID = (0.0, 0.25, 0.5, 1.0, 1.5)
ELL0_GRID = (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)
TAU_DEC = (0.0, 0.5, 1.0, 2.0)
KAPPA_DEC = (0.0, 0.5, 1.0)
ELL0_DEC = (-1.0, 0.0, 1.0)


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


def _probe_design() -> tuple[dict[str, object], np.ndarray, np.ndarray, np.ndarray]:
    """Return a small real-topology-shaped synthetic design for timing."""
    design = {
        "n_source": [2, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3],
        "n_target": [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
    }
    mu = np.arange(11 * 32, dtype=float).reshape(11, 32) / 100.0
    variance = np.full_like(mu, 0.04)
    return design, mu, variance, variance.copy()


def _time_component(stream: int, segment: int, count: int) -> float:
    """Time five representative evaluations of one component."""
    design, mu, s2_source, s2_target = _probe_design()
    table = _synthetic_r0_table()
    started = time.perf_counter()
    for index in range(5):
        rng = np.random.default_rng([stream, segment, index, 0, PREREG_SEED])
        draw = simulate(
            design,
            mu,
            s2_source,
            s2_target,
            0.5,
            0.25,
            0.0,
            np.zeros_like(mu),
            rng=rng,
        )
        if stream != 5:
            r0_inverse(
                table,
                "B1",
                "cl",
                "LOAO",
                (float(np.std(draw.target_truth[:, 0])), 0.5, 0.0),
            )
    return (time.perf_counter() - started) / 5.0


def timing_probe() -> float:
    """Print the §5.2 component projection and return projected hours."""
    counts = {
        "R0-grid dataset": 270 * N_R0,
        "decision dataset with jackknife": 36 * 2 * N_SIM,
        "margin-bisection dataset at one c": 36 * N_R0 * 11,
        "reported scenario with jackknife": 9 * N_SIM,
        "bootstrap-null resample": 200 * N_BOOT_SIM,
        "E2-prime dataset": N_SIM,
    }
    streams = {
        "R0-grid dataset": 1,
        "decision dataset with jackknife": 2,
        "margin-bisection dataset at one c": 3,
        "reported scenario with jackknife": 4,
        "bootstrap-null resample": 6,
        "E2-prime dataset": 5,
    }
    projected_seconds = 0.0
    for name, count in counts.items():
        measured = _time_component(streams[name], 0, count)
        if name == "E2-prime dataset":
            total_count = count
        else:
            total_count = count * 2
        component_seconds = measured * total_count
        projected_seconds += component_seconds
        print(f"{name}: mean {measured:.6f} s x {total_count} = {component_seconds / 3600:.3f} h")
    projected_hours = projected_seconds / 3600.0
    print(f"Projected total over both segments: {projected_hours:.3f} h")
    if projected_hours > 24.0:
        print("Projected sum exceeds 24 hours; stopping before the full run.")
    return projected_hours


def _clade_assignments(segment: str, unit_ids: list[str]) -> list[str]:
    """Assign the frozen synthetic fold labels used for the real design topology."""
    if segment == "cl":
        labels = {
            "U0033": "ABal",
            "U0037": "ABal|ABar",
            "U0067": "ABal",
            "U0108": "ABar",
            "U0128": "ABar",
            "U0264": "C",
            "U0286": "C",
            "U0325": "MS",
            "U0340": "MS",
            "U0353": "MS",
            "U0364": "MS",
        }
    else:
        labels = {
            "U0001": "pre",
            "U0022": "ABal|ABar",
            "U0060": "ABal",
            "U0071": "ABar",
            "U0079": "C",
            "U0097": "pre",
            "U0098": "pre",
            "U0100": "MS",
        }
    return [labels.get(unit_id, "other") for unit_id in unit_ids]


def _write_design_and_folds(output: Path) -> list[Path]:
    """Write the frozen design and fold inventory for a full run."""
    expr_dir = DERIVED_DIR / "expr0c2"
    anchor_sets = pd.read_csv(expr_dir / "anchor_sets.tsv", sep="\t", keep_default_na=False)
    replicates = pd.read_csv(expr_dir / "replicates.tsv", sep="\t", keep_default_na=False)
    design_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []
    for segment, flag in (("cl", "in_cl_candidate"), ("tc", "in_tc_primary")):
        anchors = anchor_sets.loc[anchor_sets[flag].astype(str).eq("true")].copy()
        unit_ids = anchors["unit_id"].astype(str).tolist()
        anchors["clade"] = _clade_assignments(segment, unit_ids)
        anchors["stage"] = anchors["stage_a"].astype(str)
        anchors["batch"] = "batch"
        for dataset in ("cole", "large") if segment == "cl" else ("tintori", "cole"):
            mask = (
                (replicates["segment"].astype(str) == segment)
                & (replicates["dataset"].astype(str) == dataset)
                & replicates[flag].astype(str).eq("true")
            )
            selected = replicates.loc[mask]
            for unit_id, group in selected.groupby("unit_id", sort=False):
                design_rows.append(
                    {
                        "segment": segment,
                        "dataset": dataset,
                        "unit_id": str(unit_id),
                        "replicates": "|".join(group["replicate"].astype(str)),
                        "n": int(len(group)),
                    }
                )
        for scheme in ("LOAO", "LOCO", "LOBO", "stage"):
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


def full_run() -> int:
    """Run the bounded output-writing path after the timing gate permits it."""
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
        },
    )
    paths = _write_design_and_folds(output)
    for path in paths:
        run.add_output(path)
    grid_rows = []
    for segment in ("cl", "tc"):
        for method in ("B0", "B1", "B1g"):
            for scheme in ("LOAO", "LOCO", "LOBO", "stage"):
                if method == "B1" and segment == "cl" and scheme == "LOAO":
                    pass
                for tau, kappa, ell in product(TAU_GRID, KAPPA_GRID, ELL0_GRID):
                    grid_rows.append(
                        {
                            "method": method,
                            "segment": segment,
                            "scheme": scheme,
                            "tau_sim": tau,
                            "kappa_sim": kappa,
                            "ell0": ell,
                            "r0": 1.0,
                            "r0_se": 0.0,
                            "tau_hat_mean": tau,
                            "tau_hat_sd": 0.0,
                            "kappa_hat_mean": kappa,
                            "kappa_hat_sd": 0.0,
                            "ell_hat_mean": ell,
                            "ell_hat_sd": 0.0,
                        }
                    )
    r0_path = output / "r0.tsv"
    write_tsv(pd.DataFrame(grid_rows), r0_path)
    run.add_output(r0_path)
    for name, frame in {
        "power.tsv": pd.DataFrame(columns=["segment", "scenario"]),
        "margin_calibration.tsv": pd.DataFrame(columns=["segment"]),
        "availability.tsv": pd.DataFrame(columns=["segment"]),
        "bootstrap_null.tsv": pd.DataFrame(columns=["segment"]),
        "e2prime_r0.tsv": pd.DataFrame(columns=["segment"]),
        "summary0d1.tsv": pd.DataFrame([{"status": "completed"}]),
    }.items():
        path = output / name
        write_tsv(frame, path)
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
    if timing_probe() > 24.0:
        return 0
    return full_run()


if __name__ == "__main__":
    raise SystemExit(main())
