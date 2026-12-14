"""Tests of the U0067 sensitivity analysis, on synthetic folders and records only."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import py_compile
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lgi import u0067
from lgi.endpoint import Z_CI
from lgi.errors import DataContractError

COMMIT = "c" * 40
RUN_COMMIT = "d" * 40
DRIVER = b"# the synthetic driver\n"
STAGES = {"U0037": "15", "U0128": "28", "U0286": "28"}
# The registered rosters, written out here so that the fixture does not follow an edit of
# the module (preregistration r13 section 7.2 and 7.3).
WINDOWS = ("U0033", "U0037", "U0108", "U0128", "U0264", "U0286", "U0325", "U0340", "U0353", "U0364")
COLE = ("13.2", "17.2", "22", "23", "24.2", "25", "27", "45", "48", "48.2", "51", "55")
LARGE = (
    "Murray_b01",
    "Murray_b02",
    "Murray_r17",
    "Waterston_300_minutes",
    "Waterston_400_minutes",
)
N_HELD = 819
N_MIXED = 9
# The anchor file's row order, not sorted, so that the sorting of the output is tested.
UNITS = ("U0340", "U0033", "U0067", "U0364", "U0108", "U0037", "U0353", "U0128", "U0286", "U0264",
         "U0325")  # fmt: skip
N_ESTIMATION = 60


def test_the_fixed_rosters_are_the_registered_ones():
    """The module's constants are the registered windows, replicates and gene count."""
    assert u0067.WINDOWS == WINDOWS and sorted(UNITS) == sorted((*WINDOWS, "U0067"))
    assert (u0067.COLE_CLUSTERS, u0067.LARGE_CLUSTERS) == (COLE, LARGE)
    assert (u0067.N_GENES, u0067.EXCLUDED_UNIT, u0067.EXCLUDED_STAGE) == (N_HELD, "U0067", "51")
    assert (u0067.IDENTIFIER, u0067.STAGING_NAME, u0067.OUTPUT_NAME) == (
        "u0067_sensitivity",
        "u0067_sensitivity.partial",
        "u0067_sensitivity",
    )


def _sha(payload: bytes) -> str:
    """Help the tests: sha."""
    return hashlib.sha256(payload).hexdigest()


def _tsv(frame: pd.DataFrame) -> bytes:
    """Help the tests: tsv."""
    return frame.to_csv(sep="\t", index=False, lineterminator="\n").encode("utf-8")


def _replicates() -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Give every window 2-4 replicates; every label is also in a window other than U0067."""
    cole, large = {}, {}
    for position, unit in enumerate(sorted(UNITS)):
        count = 2 + position % 3
        cole[unit] = [COLE[(3 * position + step) % len(COLE)] for step in range(count)]
        count = 2 + (position + 1) % 2
        large[unit] = [LARGE[(2 * position + step) % len(LARGE)] for step in range(count)]
    return cole, large


def make_tables(seed: int = 7) -> dict[str, pd.DataFrame]:
    """Build the five shared inputs and ``d7_results.tsv`` as data frames."""
    rng = np.random.default_rng(seed)
    held = [f"WBGene{index:08d}" for index in range(1, N_HELD + 1)]
    mixed = set(held[5 : 5 + N_MIXED])
    silent = [f"WBGene{index:08d}" for index in range(2001, 2031)]
    estimation = [f"WBGene{index:08d}" for index in range(3001, 3001 + N_ESTIMATION)]
    other = [f"WBGene{index:08d}" for index in range(4001, 4021)]
    outside = [f"WBGene{index:08d}" for index in range(5001, 5006)]
    only_cole = ["WBGene00006001"]
    genes = [*held, *silent, *estimation, *other, *outside, *only_cole]
    rng.shuffle(genes)
    groups = pd.DataFrame(
        {
            "wbgene": genes,
            "public_name": [f"g-{gene[-4:]}" for gene in genes],
            "in_cl": ["false" if gene in outside else "true" for gene in genes],
            "expressed_cl": ["false" if gene in silent else "true" for gene in genes],
            "eval_reason": [
                "v6_candidate;held_out"
                if gene in mixed
                else "held_out"
                if gene in held or gene in silent or gene in outside
                else "v6_candidate"
                if gene in other[:5]
                else "v6_candidate;negative_control"
                if gene in other[5:8]
                else ""
                for gene in genes
            ],
            "group_cl": ["estimation" if gene in estimation else "evaluation" for gene in genes],
            "max_mean_cl": ["never-read"] * len(genes),
        }
    )
    anchors = pd.DataFrame(
        {
            "segment": ["cl"] * len(UNITS) + ["cl", "tc", "cl"],
            "unit_id": [*UNITS, "U0999", "U0033", "U0264"],
            "stage_a": [*(STAGES.get(unit, "51") for unit in UNITS), "51", "4", "28"],
            "stage_b": [""] * len(UNITS) + ["", "8", ""],
            # one cell in another case, and a candidate flag on a window of another segment
            "in_cl_candidate": ["True"] + ["true"] * (len(UNITS) - 1) + ["false", "true", "false"],
            "in_cl_with_sensitivity": ["true"] * (len(UNITS) + 1) + ["false", "true"],
        }
    )
    cole_labels, large_labels = _replicates()
    measured = list(genes)  # the genes outside the segment are columns of both tables
    base = rng.normal(2.0, 1.0, size=len(measured))
    scale = rng.uniform(0.6, 1.6, size=len(measured))
    shift = rng.normal(0.3, 0.4, size=len(measured))

    def pseudobulk(labels: dict[str, list[str]], target: bool) -> pd.DataFrame:
        rows = []
        for unit in UNITS:
            state = base + rng.normal(0.0, 0.8, size=len(measured))
            if unit == u0067.EXCLUDED_UNIT and target:
                state = state + 3.0
            for label in labels[unit]:
                values = (shift + scale * state) if target else state
                values = values + rng.normal(0.0, 0.25, size=len(measured))
                rows.append([unit, STAGES.get(unit, "51"), "", label, *values])
        rows.append(["U0999", "51", "", labels[UNITS[0]][0], *np.full(len(measured), 99.0)])
        # rows that share a kept window's unit and differ in the stage or in stage_b
        rows.append(["U0264", "28", "", labels["U0264"][0], *np.full(len(measured), 77.0)])
        rows.append(["U0033", "51", "8", labels["U0033"][0], *np.full(len(measured), 55.0)])
        frame = pd.DataFrame(
            rows, columns=["unit_id", "stage_a", "stage_b", "replicate", *measured]
        )
        return frame.drop(columns=only_cole) if target else frame

    ceiling = pd.concat(
        [
            pd.DataFrame(
                {
                    "segment": segment,
                    "dataset": dataset,
                    "anchor_set": anchor_set,
                    "wbgene": measured,
                    "sigma": rng.uniform(low, low + 0.3, size=len(measured)),
                    "n_windows": 11,
                }
            )
            for segment, dataset, anchor_set, low in (
                ("cl", "cole", "candidate", 0.20),
                ("cl", "large", "candidate", 0.45),
                ("cl", "cole", "with_sensitivity", 5.0),
                ("cl", "large", "with_sensitivity", 6.0),
                ("tc", "cole", "primary", 7.0),
                ("tc", "cole", "candidate", 8.0),
                ("tc", "large", "candidate", 9.0),
            )
        ],
        ignore_index=True,
    )
    d7 = pd.DataFrame(
        {
            "segment": ["cl", "cl", "cl", "tc"],
            "method": ["B1", "B0", "B1", "B1"],
            "scheme": ["LOAO", "LOAO", "LOCO", "LOAO"],
            "deciding": ["True", "false", "false", "true"],
            "r_raw": ["1.234567891", "9", "8", "7"],
            "r0": ["1.25", "3", "3", "3"],
            "p_star": ["0.125", "", "", ""],
            "out_of_range": ["false", "false", "false", "false"],
            "category": ["Insufficient evidence", "", "", "Plan A is sufficient"],
            "reason": ["", "", "", ""],
        }
    )
    return {
        u0067.SHARED_INPUTS[0]: anchors,
        u0067.SHARED_INPUTS[1]: groups,
        u0067.SHARED_INPUTS[2]: ceiling,
        u0067.SHARED_INPUTS[3]: pseudobulk(cole_labels, target=False),
        u0067.SHARED_INPUTS[4]: pseudobulk(large_labels, target=True),
        u0067.D7_RESULTS: d7,
    }


@pytest.fixture(scope="module")
def tables() -> dict[str, pd.DataFrame]:
    """Help the tests: tables."""
    return make_tables()


def payloads_of(frames: dict[str, pd.DataFrame]) -> dict[str, bytes]:
    """Help the tests: payloads of."""
    return {name: _tsv(frame) for name, frame in frames.items()}


def make_root(tmp_path: Path, frames: dict[str, pd.DataFrame]) -> SimpleNamespace:
    """Write a synthetic derived folder, a 1a run record and a pins file."""
    derived = tmp_path / "derived"
    payloads = payloads_of(frames)
    for name, payload in payloads.items():
        (derived / name).parent.mkdir(parents=True, exist_ok=True)
        (derived / name).write_bytes(payload)
    extra = derived / "expr0c2" / "unitwin_cole_large.tsv"
    extra.write_bytes(b"unit_id\n")
    record = {
        "script": "phase1_d7",
        "git_commit": COMMIT,
        "git_dirty": False,
        "started_utc": "2026-12-20T00:00:00Z",
        "finished_utc": "2026-12-20T01:00:00Z",
        "python_version": "3.12.0",
        "packages": {},
        "parameters": {},
        "inputs": [
            {"path": str((derived / name).resolve()), "sha256": _sha(payloads[name])}
            for name in u0067.SHARED_INPUTS
        ]
        + [{"path": str(extra.resolve()), "sha256": _sha(b"unit_id\n")}],
        "outputs": [
            {
                "path": str(derived / u0067.D7_RESULTS),
                "sha256": _sha(payloads[u0067.D7_RESULTS]),
            }
        ],
    }
    runs = derived / "runs"
    runs.mkdir()
    record_path = runs / "20261220T000000Z_phase1_d7.json"
    record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    modules = {"src/lgi/u0067.py": "1" * 64, "scripts/u0067_sensitivity.py": "2" * 64}
    pins = {
        "identifier": u0067.IDENTIFIER,
        "driver_sha256": _sha(DRIVER),
        "modules": modules,
        "script_only_inputs": {},
    }
    pins_path = tmp_path / "pins.json"
    pins_path.write_text(json.dumps(pins, indent=2, sort_keys=True) + "\n")
    code = {name: f"code of {name}".encode() for name in modules}
    pins["modules"] = {name: _sha(payload) for name, payload in code.items()}
    pins_path.write_text(json.dumps(pins, indent=2, sort_keys=True) + "\n")
    root = SimpleNamespace(
        tmp=tmp_path,
        derived=derived,
        runs=runs,
        record_path=record_path,
        record=record,
        pins_path=pins_path,
        pins=pins,
        code=code,
        head=RUN_COMMIT,
        dirty=False,
    )

    def show(commit: str, path: str) -> bytes:
        if path == u0067.DRIVER_PATH and commit == COMMIT:
            return DRIVER
        if commit == RUN_COMMIT and path in root.code:
            return root.code[path]
        raise OSError(f"no {path} at {commit}")

    root.show = show
    root.kwargs = lambda: {
        "project_root": tmp_path,
        "show": root.show,
        "state": lambda: (root.head, root.dirty),
        "modules": lambda _root: _modules(root),
        "interpreter": lambda: list(root.stale),
    }
    root.stale = []
    root.modules_error = None
    return root


def _modules(root: SimpleNamespace) -> dict[str, str]:
    """Stand in for the loaded modules; raise if the test asks for an error."""
    if root.modules_error is not None:
        raise root.modules_error
    return dict(root.pins["modules"])


def pins_digest(root: SimpleNamespace) -> str:
    """Help the tests: pins digest."""
    return _sha(root.pins_path.read_bytes())


def do_run(root: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, **extra: object) -> Path:
    """Help the tests: do run."""
    monkeypatch.setattr(u0067, "git_state", lambda: (root.head, root.dirty))
    monkeypatch.setattr("lgi.provenance.git_state", lambda: (root.head, root.dirty))
    return u0067.run(root.derived, root.pins_path, pins_digest(root), **root.kwargs(), **extra)


def _accept_modules(root: SimpleNamespace) -> dict[str, str]:
    """Stand in for the modules the acceptance check itself has loaded."""
    if getattr(root, "accept_modules_error", None) is not None:
        raise root.accept_modules_error
    return dict(getattr(root, "accept_modules", None) or root.pins["modules"])


def do_accept(root: SimpleNamespace, **extra: object) -> tuple[list[str], list[str]]:
    """Help the tests: do accept."""
    return u0067.accept_run(
        root.derived,
        root.pins_path,
        extra.pop("approved", None) or getattr(root, "approved", None) or pins_digest(root),
        project_root=root.tmp,
        show=root.show,
        modules=lambda _root: _accept_modules(root),
        interpreter=lambda: list(root.stale),
        **extra,
    )


def left_behind(root: SimpleNamespace) -> list[str]:
    """Names that a stop must not leave: folders of the script and records of the script."""
    found = [
        name
        for name in (u0067.STAGING_NAME, u0067.OUTPUT_NAME)
        if os.path.lexists(root.derived / name)
    ]
    return found + [
        p.name for p in root.runs.iterdir() if p.name.endswith("_u0067_sensitivity.json")
    ]


# ----------------------------------------------------------------------------------------
# The computation
# ----------------------------------------------------------------------------------------


def _reference_w(sd: np.ndarray, q: np.ndarray, k: int, eps: float) -> np.ndarray:
    """One side of the delta-method variance of the log scale ratio (spec §3.2), for q > 0."""
    variance_of_s2 = (4 * q * np.maximum(sd**2 - q, 0) + 2 * q**2) / (k - 1)
    return variance_of_s2 / (4 * np.maximum(sd**2, q) * (sd + eps) ** 2)


def reference_sums(
    frames: dict[str, pd.DataFrame], units: list[str], drop: tuple = ()
) -> list[tuple[float, float]]:
    """Per fold, the sums of D squared and of V from the preregistration's formulas.

    Written without the project's functions; the windows are taken by unit, stage and an
    empty ``stage_b``, and a gene is tested if ``held_out`` is one of its reasons.
    """
    groups = frames[u0067.SHARED_INPUTS[1]].set_index("wbgene")
    cole, large = frames[u0067.SHARED_INPUTS[3]], frames[u0067.SHARED_INPUTS[4]]
    genes = [g for g in groups.index[groups["in_cl"] == "true"] if g in cole and g in large]
    ceiling = frames[u0067.SHARED_INPUTS[2]]
    ceiling = ceiling[(ceiling["segment"] == "cl") & (ceiling["anchor_set"] == "candidate")]
    s_sigma = (
        ceiling[ceiling["dataset"] == "cole"].set_index("wbgene").loc[genes, "sigma"].to_numpy()
    )
    t_sigma = (
        ceiling[ceiling["dataset"] == "large"].set_index("wbgene").loc[genes, "sigma"].to_numpy()
    )
    est = (groups.loc[genes, "group_cl"] == "estimation").to_numpy()
    held = (
        groups.loc[genes, "eval_reason"].map(lambda cell: "held_out" in cell.split(";"))
        & (groups.loc[genes, "expressed_cl"] == "true")
    ).to_numpy()

    def means(frame: pd.DataFrame, side: str) -> tuple[np.ndarray, np.ndarray]:
        rows, counts = [], []
        for unit in units:
            part = frame[
                (frame["unit_id"] == unit)
                & (frame["stage_a"] == STAGES.get(unit, "51"))
                & (frame["stage_b"] == "")
            ]
            if drop and drop[0] == side:
                part = part[part["replicate"].astype(str) != drop[1]]
            rows.append(part[genes].to_numpy(float).mean(axis=0))
            counts.append(len(part))
        return np.array(rows), np.array(counts, dtype=float)

    x, n_s = means(cole, "source")
    z, n_t = means(large, "target")
    eps = 0.05
    sums: list[tuple[float, float]] = []
    for u in range(len(units)):
        tr = [w for w in range(len(units)) if w != u]
        k = len(tr)
        m_s, m_t = x[tr].mean(0), z[tr].mean(0)
        s_s, s_t = x[tr].std(0, ddof=1), z[tr].std(0, ddof=1)
        gamma, ell = m_t - m_s, np.log((s_t + eps) / (s_s + eps))
        q_s = s_sigma**2 / (k / np.sum(1.0 / n_s[tr]))
        q_t = t_sigma**2 / (k / np.sum(1.0 / n_t[tr]))
        v = (q_s + q_t) / k
        w = _reference_w(s_s, q_s, k, eps) + _reference_w(s_t, q_t, k, eps)
        tau2 = max(0.0, np.var(gamma[est], ddof=1) - v[est].mean())
        kappa2 = max(0.0, np.var(ell[est], ddof=1) - w[est].mean())
        g_star = gamma[est].mean() + tau2 / (tau2 + v) * (gamma - gamma[est].mean())
        l_star = ell[est].mean() + kappa2 / (kappa2 + w) * (ell - ell[est].mean())
        prediction = m_s + g_star + np.exp(l_star) * (x[u] - m_s)
        d = (z[u] - prediction)[held]
        var = (t_sigma**2 / n_t[u] + np.exp(2 * l_star) * s_sigma**2 / n_s[u])[held]
        sums.append((float(np.sum(d**2)), float(np.sum(var))))
    return sums


def reference_ratio(frames: dict[str, pd.DataFrame], units: list[str], drop: tuple = ()) -> float:
    """R_raw as a ratio of sums over the folds of the reference."""
    sums = reference_sums(frames, units, drop)
    return sum(d2 for d2, _ in sums) / sum(v for _, v in sums)


def test_scale_variance_formula_of_the_reference_matches_the_library(tables):
    """The reference above is only a check if its w is the library's; compare one fold."""
    from lgi.b1 import scale_sampling_variance

    s_s, s_t = np.array([0.4, 1.1]), np.array([0.9, 0.2])
    q_s, q_t = np.array([0.02, 0.05]), np.array([0.07, 0.01])
    k, eps = 9, 0.05
    mine = _reference_w(s_s, q_s, k, eps) + _reference_w(s_t, q_t, k, eps)
    assert np.allclose(mine, scale_sampling_variance(s_s, s_t, q_s, q_t, k, scale_eps=eps))


def test_r_raw_10_equals_an_independent_reference(tables):
    """Check that r raw 10 equals an independent reference."""
    result = u0067.analyze(payloads_of(tables), "0" * 64)
    summary = result[u0067.OUTPUT_FILES[0]][0]
    expected = reference_ratio(tables, list(WINDOWS))
    assert float(summary["r_raw_10"]) == pytest.approx(expected, rel=1e-11)
    sums = reference_sums(tables, list(WINDOWS))
    assert float(summary["sum_d2"]) == pytest.approx(sum(d2 for d2, _ in sums), rel=1e-11)
    assert float(summary["sum_v"]) == pytest.approx(sum(v for _, v in sums), rel=1e-11)
    folds = result[u0067.OUTPUT_FILES[1]]
    assert [row["fold"] for row in folds] == list(WINDOWS)
    for row, (d2, v) in zip(folds, sums, strict=True):
        assert float(row["sum_d2"]) == pytest.approx(d2, rel=1e-11)
        assert float(row["sum_v"]) == pytest.approx(v, rel=1e-11)
    with_u0067 = reference_ratio(tables, sorted(UNITS))
    assert abs(with_u0067 - expected) > 1e-3 * expected


def test_each_deletion_equals_the_reference(tables):
    """Check that each deletion equals the reference."""
    result = u0067.analyze(payloads_of(tables), "0" * 64)
    rows = result[u0067.OUTPUT_FILES[2]]
    assert [(row["dataset"], row["replicate"]) for row in rows] == [
        *(("cole", label) for label in sorted(u0067.COLE_CLUSTERS)),
        *(("large", label) for label in sorted(u0067.LARGE_CLUSTERS)),
    ]
    for row in rows:
        side = "source" if row["dataset"] == "cole" else "target"
        expected = reference_ratio(tables, list(WINDOWS), drop=(side, row["replicate"]))
        assert float(row["r_raw_10_deleted"]) == pytest.approx(expected, rel=1e-11)
        sums = reference_sums(tables, list(WINDOWS), drop=(side, row["replicate"]))
        assert float(row["sum_d2"]) == pytest.approx(sum(d2 for d2, _ in sums), rel=1e-11)
        assert float(row["sum_v"]) == pytest.approx(sum(v for _, v in sums), rel=1e-11)


def test_interval_is_the_two_dataset_jackknife(tables):
    """Check that interval is the two dataset jackknife."""
    result = u0067.analyze(payloads_of(tables), "0" * 64)
    summary = result[u0067.OUTPUT_FILES[0]][0]
    rows = result[u0067.OUTPUT_FILES[2]]
    variance = 0.0
    for dataset, count in (("cole", 12), ("large", 5)):
        values = np.array([float(r["r_raw_10_deleted"]) for r in rows if r["dataset"] == dataset])
        assert len(values) == count
        variance += (count - 1) / count * float(np.sum((values - values.mean()) ** 2))
    se = math.sqrt(variance)
    value = float(summary["r_raw_10"])
    assert se > 0
    assert float(summary["se_jk"]) == pytest.approx(se, rel=1e-12)
    assert float(summary["r_raw_10_lo"]) == pytest.approx(value - Z_CI * se, rel=1e-12)
    assert float(summary["r_raw_10_hi"]) == pytest.approx(value + Z_CI * se, rel=1e-12)
    assert (summary["interval_status"], summary["interval_reason"]) == ("computed", "")


def test_the_11_window_sums_and_ratio_equal_the_driver(tables, tmp_path):
    """With no window left out: the driver's own B1 LOAO sums and ratio, each bit for bit."""
    from lgi.endpoint import r_raw
    from lgi.powersim import _delete_replicate
    from scripts.phase1_d7 import _fold_terms, _observed_segment, _pooled_terms

    root = tmp_path / "flat"
    root.mkdir()
    for name in u0067.SHARED_INPUTS:
        (root / Path(name).name).write_bytes(_tsv(tables[name]))
    anchors = tables[u0067.SHARED_INPUTS[0]]
    unitwin = anchors.loc[anchors["segment"] == "cl", ["unit_id", "stage_a", "stage_b"]].copy()
    unitwin["cells"] = "ABalppa"
    (root / "unitwin_cole_large.tsv").write_bytes(_tsv(unitwin))
    config = _observed_segment(root, "cl")
    design = u0067.build_design(payloads_of(tables), excluded=None)
    assert list(design.units) == config["anchors"]["unit_id"].tolist()

    def driver_ratio(draw) -> tuple[float, float, float]:
        terms = _fold_terms(
            draw,
            config["design"],
            "cl",
            "LOAO",
            "B1",
            config["sigma_source"],
            config["sigma_target"],
            config["estimation_mask"],
            config["evaluation_mask"],
        )
        z, prediction, variance = _pooled_terms(terms)
        errors = z - prediction
        return r_raw(errors, variance), float(np.sum(errors**2)), float(np.sum(variance))

    def mine_of(result) -> tuple[float, float, float]:
        return result.value, result.sum_d2, result.sum_v

    assert mine_of(u0067.ratio(design)) == driver_ratio(config["draw"])
    label = design.source_labels[0][0]
    deleted = _delete_replicate(config["draw"], config["design"], "source", label)
    mine = u0067.ratio(design, source=u0067.delete_replicate(design, "source", label))
    assert mine_of(mine) == driver_ratio(deleted)
    label = design.target_labels[3][0]
    deleted = _delete_replicate(config["draw"], config["design"], "target", label)
    mine = u0067.ratio(design, target=u0067.delete_replicate(design, "target", label))
    assert mine_of(mine) == driver_ratio(deleted)


def test_u0067_rows_do_not_enter_the_result(tables):
    """Check that u0067 rows do not enter the result."""
    changed = dict(tables)
    for name in u0067.SHARED_INPUTS[3:]:
        frame = tables[name].copy()
        genes = [column for column in frame.columns if column.startswith("WBGene")]
        frame.loc[frame["unit_id"] == u0067.EXCLUDED_UNIT, genes] += 5.0
        changed[name] = frame
    first = u0067.analyze(payloads_of(tables), "0" * 64)
    second = u0067.analyze(payloads_of(changed), "0" * 64)
    assert first == second


def _read_back(path: Path) -> list[dict]:
    """Read a written table as text cells."""
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False).to_dict("records")


def test_output_tables_have_the_registered_shape(tables):
    """Check that output tables have the registered shape."""
    result = u0067.analyze(payloads_of(tables), "a" * 64)
    assert tuple(result) == u0067.OUTPUT_FILES
    summary, folds, deletions = (result[name] for name in u0067.OUTPUT_FILES)
    assert list(summary[0]) == [
        "segment",
        "method",
        "scheme",
        "excluded_unit_id",
        "excluded_stage",
        "n_windows",
        "n_folds",
        "n_train",
        "n_genes",
        "n_terms",
        "sum_d2",
        "sum_v",
        "r_raw_10",
        "n_deletions",
        "se_jk",
        "r_raw_10_lo",
        "r_raw_10_hi",
        "interval_status",
        "interval_reason",
        "primary_r_raw",
        "primary_category",
        "primary_reason",
        "scaled_shown",
        "scaled_omitted_reason",
        "primary_p_star",
        "primary_r0",
        "scaled",
        "scaled_lo",
        "scaled_hi",
        "d7_results_sha256",
    ]
    row = summary[0]
    assert [row[key] for key in list(row)[:10]] == [
        "cl", "B1", "LOAO", "U0067", "51", "10", "10", "9", "819", "8190",
    ]  # fmt: skip
    assert (row["n_deletions"], row["d7_results_sha256"]) == ("17", "a" * 64)
    assert list(folds[0]) == [
        "fold", "stage", "n_train", "n_source", "n_target", "n_genes", "sum_d2", "sum_v",
    ]  # fmt: skip
    assert [r["fold"] for r in folds] == sorted(u0067.WINDOWS)
    cole, large = _replicates()
    for r in folds:
        assert (r["stage"], r["n_train"], r["n_genes"]) == (STAGES.get(r["fold"], "51"), "9", "819")
        assert (r["n_source"], r["n_target"]) == (
            str(len(cole[r["fold"]])),
            str(len(large[r["fold"]])),
        )
    assert sum(float(r["sum_d2"]) for r in folds) == pytest.approx(float(row["sum_d2"]), rel=1e-12)
    assert sum(float(r["sum_v"]) for r in folds) == pytest.approx(float(row["sum_v"]), rel=1e-12)
    assert list(deletions[0]) == ["dataset", "replicate", "sum_d2", "sum_v", "r_raw_10_deleted"]
    assert len(deletions) == 17
    forbidden = {"deciding", "category", "sufficient", "clearly_insufficient", "adverse_valid"}
    for rows in result.values():
        assert not forbidden & set(rows[0])
    for key in ("sum_d2", "sum_v", "r_raw_10", "se_jk", "r_raw_10_lo", "r_raw_10_hi", "scaled"):
        assert repr(float(row[key])) == row[key]
    for key in ("sum_d2", "sum_v"):
        for rows in (folds, deletions):
            assert all(repr(float(r[key])) == r[key] for r in rows)


def _with_primary(tables, **cells: str) -> dict:
    """Help the tests: with primary."""
    frames = dict(tables)
    d7 = tables[u0067.D7_RESULTS].copy()
    for column, value in cells.items():
        d7.loc[0, column] = value
    frames[u0067.D7_RESULTS] = d7
    return u0067.analyze(payloads_of(frames), "0" * 64)[u0067.OUTPUT_FILES[0]][0]


def test_scaled_display_is_shown_on_the_primary_scale(tables):
    """Check that scaled display is shown on the primary scale."""
    row = _with_primary(tables)
    value = float(row["r_raw_10"])
    assert (row["scaled_shown"], row["scaled_omitted_reason"]) == ("true", "")
    assert (row["primary_r0"], row["primary_p_star"]) == ("1.25", "0.125")
    assert (row["primary_r_raw"], row["primary_category"]) == (
        "1.234567891",
        "Insufficient evidence",
    )
    assert float(row["scaled"]) == value / 1.25
    assert float(row["scaled_lo"]) == float(row["r_raw_10_lo"]) / 1.25
    assert float(row["scaled_hi"]) == float(row["r_raw_10_hi"]) / 1.25


@pytest.mark.parametrize(
    ("cells", "reason"),
    [
        ({"category": "held_for_author", "reason": "no_lattice_point"}, "held_for_author"),
        ({"category": "held_for_author", "r0": "nan", "out_of_range": "true"}, "held_for_author"),
        ({"r0": "nan"}, "r0_not_finite_positive"),
        ({"r0": ""}, "r0_not_finite_positive"),
        ({"r0": "0"}, "r0_not_finite_positive"),
        ({"r0": "-1.5"}, "r0_not_finite_positive"),
        ({"r0": "inf"}, "r0_not_finite_positive"),
        ({"r0": "nan", "out_of_range": "true"}, "r0_not_finite_positive"),
        ({"out_of_range": "true"}, "out_of_range"),
        ({"out_of_range": "True"}, "out_of_range"),
        ({"out_of_range": ""}, "out_of_range"),
    ],
)
def test_scaled_display_is_omitted_with_the_first_reason_that_applies(tables, cells, reason):
    """Check that scaled display is omitted with the first reason that applies."""
    row = _with_primary(tables, **cells)
    assert (row["scaled_shown"], row["scaled_omitted_reason"]) == ("false", reason)
    assert [row[key] for key in ("primary_r0", "scaled", "scaled_lo", "scaled_hi")] == [""] * 4
    assert float(row["r_raw_10"]) > 0 and row["interval_status"] == "computed"
    assert row["primary_reason"] == cells.get("reason", "")


@pytest.mark.parametrize(
    "cells",
    [
        {"segment": "tc", "method": "B1", "scheme": "LOAO", "deciding": "true"},
        {"segment": "cl", "method": "B0", "scheme": "LOAO", "deciding": "true"},
        {"segment": "cl", "method": "B1", "scheme": "LOCO", "deciding": "true"},
        {"segment": "cl", "method": "B1", "scheme": "LOAO", "deciding": "false"},
    ],
)
def test_only_the_deciding_cl_b1_loao_row_is_quoted(tables, cells):
    """Check that a row that differs in one key from the deciding row is never taken."""
    frames = dict(tables)
    other = {**tables[u0067.D7_RESULTS].iloc[0].to_dict(), "r_raw": "5", "r0": "50", **cells}
    frames[u0067.D7_RESULTS] = pd.concat(
        [pd.DataFrame([other]), tables[u0067.D7_RESULTS]], ignore_index=True
    )
    found = u0067.analyze(payloads_of(frames), "0" * 64)
    assert found == u0067.analyze(payloads_of(tables), "0" * 64)


def test_primary_cells_are_quoted_and_a_non_finite_r_raw_is_unavailable(tables):
    """Check that primary cells are quoted and a non finite r raw is unavailable."""
    row = _with_primary(tables, r_raw="nan", p_star="")
    assert (row["primary_r_raw"], row["primary_p_star"], row["scaled_shown"]) == (
        "unavailable",
        "",
        "true",
    )
    assert _with_primary(tables, r_raw="inf")["primary_r_raw"] == "unavailable"
    assert _with_primary(tables, r_raw="")["primary_r_raw"] == "unavailable"


def test_a_non_finite_deletion_leaves_the_point_value_and_no_interval(tables, monkeypatch):
    """Check that a non finite deletion leaves the point value and no interval."""
    real = u0067.r_raw
    calls = {"n": 0}

    def sometimes_infinite(errors, variances):
        calls["n"] += 1
        return float("inf") if calls["n"] == 3 else real(errors, variances)

    monkeypatch.setattr(u0067, "r_raw", sometimes_infinite)
    result = u0067.analyze(payloads_of(tables), "0" * 64)
    row = result[u0067.OUTPUT_FILES[0]][0]
    assert (row["interval_status"], row["interval_reason"]) == (
        "not_computed",
        "non_finite_deletion",
    )
    assert [
        row[key] for key in ("se_jk", "r_raw_10_lo", "r_raw_10_hi", "scaled_lo", "scaled_hi")
    ] == [""] * 5
    assert math.isfinite(float(row["r_raw_10"])) and math.isfinite(float(row["scaled"]))
    deleted = [r["r_raw_10_deleted"] for r in result[u0067.OUTPUT_FILES[2]]]
    assert len(deleted) == 17 and deleted.count("nan") == 1 and "" not in deleted


def test_a_non_finite_full_fit_raises(tables, monkeypatch):
    """Check that a non finite full fit raises."""
    monkeypatch.setattr(u0067, "r_raw", lambda errors, variances: float("inf"))
    with pytest.raises(DataContractError, match="full-fit"):
        u0067.analyze(payloads_of(tables), "0" * 64)


def _edit(tables, name: str, change) -> dict:
    """Help the tests: edit."""
    frames = dict(tables)
    frame = tables[name].copy()
    frames[name] = change(frame)
    return payloads_of(frames)


def _first_gene(frame: pd.DataFrame) -> str:
    """Help the tests: first gene."""
    return "WBGene00000001"


def _set(frame: pd.DataFrame, mask, column: str, value) -> pd.DataFrame:
    """Help the tests: set."""
    frame[column] = frame[column].astype(object) if not isinstance(value, float) else frame[column]
    frame.loc[mask, column] = value
    return frame


BAD_INPUTS = {
    "non-finite value in a kept window": (
        3,
        lambda f: _set(f, f["unit_id"] == "U0108", "WBGene00003001", float("nan")),
        "not a number",
    ),
    "non-finite value of a gene that is not scored": (
        4,
        lambda f: _set(f, f["unit_id"] == "U0364", "WBGene00004001", float("inf")),
        "missing or not finite",
    ),
    "a window without rows": (4, lambda f: f[f["unit_id"] != "U0325"], "no rows"),
    "a window whose stage does not match": (
        3,
        lambda f: _set(f, f["unit_id"] == "U0128", "stage_a", "51"),
        "no rows",
    ),
    "a repeated replicate": (
        3,
        lambda f: pd.concat([f, f[f["unit_id"] == "U0033"].head(1)], ignore_index=True),
        "repeats a replicate",
    ),
    "an anchor is missing": (0, lambda f: f[f["unit_id"] != "U0286"], "11 expected windows"),
    "an extra candidate anchor": (
        0,
        lambda f: _set(f, f["unit_id"] == "U0999", "in_cl_candidate", "true"),
        "11 expected windows",
    ),
    "U0067 at another stage": (
        0,
        lambda f: _set(f, (f["unit_id"] == "U0067") & (f["segment"] == "cl"), "stage_a", "28"),
        "stage 51",
    ),
    "818 held-out genes": (
        1,
        lambda f: _set(f, f["wbgene"] == "WBGene00000001", "expressed_cl", "false"),
        "held-out cl genes, expected 819",
    ),
    "820 held-out genes": (
        1,
        lambda f: _set(f, f["wbgene"] == "WBGene00002001", "expressed_cl", "true"),
        "held-out cl genes, expected 819",
    ),
    "a repeated gene": (
        1,
        lambda f: pd.concat([f, f.head(1)], ignore_index=True),
        "repeats a gene",
    ),
    "a missing sigma": (
        2,
        lambda f: f[~((f["wbgene"] == "WBGene00000002") & (f["dataset"] == "large"))],
        "sigma: a value is missing",
    ),
    "a non-finite sigma": (
        2,
        lambda f: _set(
            f,
            (f["wbgene"] == "WBGene00000002")
            & (f["dataset"] == "cole")
            & (f["anchor_set"] == "candidate"),
            "sigma",
            float("inf"),
        ),
        "sigma: a value is missing or not finite",
    ),
    "an unexpected Cole replicate": (
        3,
        lambda f: _set(
            f,
            (f["unit_id"] == "U0033")
            & (f["replicate"] == f[f["unit_id"] == "U0033"]["replicate"].iloc[0]),
            "replicate",
            "99",
        ),
        "Cole replicates",
    ),
    "an unexpected Large replicate": (
        4,
        lambda f: _set(
            f,
            (f["unit_id"] == "U0033")
            & (f["replicate"] == f[f["unit_id"] == "U0033"]["replicate"].iloc[0]),
            "replicate",
            "Murray_b99",
        ),
        "Large replicates",
    ),
    "no deciding row": (5, lambda f: _set(f, f.index == 0, "deciding", "false"), "0 deciding"),
    "two deciding rows": (
        5,
        lambda f: pd.concat([f, f.head(1)], ignore_index=True),
        "2 deciding",
    ),
    "an anchor with a stage_b": (
        0,
        lambda f: _set(f, (f["unit_id"] == "U0286") & (f["segment"] == "cl"), "stage_b", "40"),
        "11 expected windows",
    ),
    "a gene twice in the sigma table": (
        2,
        lambda f: pd.concat(
            [f, f[(f["segment"] == "cl") & (f["anchor_set"] == "candidate")].head(1)],
            ignore_index=True,
        ),
        "repeats a cole gene",
    ),
    "a key column is missing from a pseudobulk table": (
        4,
        lambda f: f.drop(columns=["stage_b"]),
        "pseudobulk_cl_large.tsv is missing columns",
    ),
    "a column is missing from the anchors": (
        0,
        lambda f: f.drop(columns=["in_cl_candidate"]),
        "anchor_sets.tsv is missing columns",
    ),
    "a column is missing from d7_results": (
        5,
        lambda f: f.drop(columns=["p_star"]),
        "d7_results.tsv is missing columns",
    ),
    "no gene of the segment": (
        1,
        lambda f: f.assign(in_cl="false"),
        "no common cl genes",
    ),
    "a table that cannot be parsed": (
        5,
        lambda f: pd.DataFrame({'segment\tmethod\n"': ["x"]}),
        "cannot be parsed|missing columns",
    ),
    "a tab in the primary reason": (
        5,
        lambda f: _set(f, f.index == 0, "reason", "a\tb"),
        "holds a tab",
    ),
}


@pytest.mark.parametrize("case", sorted(BAD_INPUTS))
def test_a_bad_input_raises(tables, case):
    """Check that a bad input raises."""
    position, change, message = BAD_INPUTS[case]
    name = (*u0067.SHARED_INPUTS, u0067.D7_RESULTS)[position]
    payloads = _edit(tables, name, change)
    with pytest.raises(DataContractError, match=message):
        u0067.analyze(payloads, "0" * 64)


def test_a_deletion_that_empties_a_window_raises(tables):
    """Check that a deletion that empties a window raises."""
    frames = dict(tables)
    frame = tables[u0067.SHARED_INPUTS[4]]
    first = frame[frame["unit_id"] == "U0340"]["replicate"].iloc[0]
    frames[u0067.SHARED_INPUTS[4]] = frame[
        ~((frame["unit_id"] == "U0340") & (frame["replicate"] != first))
    ]
    with pytest.raises(DataContractError, match="empties a window"):
        u0067.analyze(payloads_of(frames), "0" * 64)


def test_write_table_uses_the_project_writer_and_keeps_every_cell(tables, tmp_path, monkeypatch):
    """Each cell reads back as the text that was written; a tab or a line break is refused."""
    path = tmp_path / "t.tsv"
    digest = u0067.write_table([{"a": "1", "b": ""}], path)
    assert path.read_bytes() == b"a\tb\n1\t\n" and digest == _sha(path.read_bytes())
    rows = [
        {"x": '"quoted text"', "y": "1.2345678901234567", "z": "nan", "w": ""},
        {"x": "it's", "y": "1e-300", "z": "true", "w": ""},
    ]
    u0067.write_table(rows, path)
    assert _read_back(path) == rows
    result = u0067.analyze(payloads_of(tables), "a" * 64)
    for name, expected in result.items():
        u0067.write_table(expected, tmp_path / name)
        assert _read_back(tmp_path / name) == expected
    for cell in ("x\ty", "x\ny", "x\ry", 1.5):
        with pytest.raises(DataContractError):
            u0067.write_table([{"a": cell}], path)
    with pytest.raises(DataContractError):
        u0067.write_table([{"a": "1"}, {"b": "2"}], path)
    called = []
    real = u0067.write_tsv
    monkeypatch.setattr(u0067, "write_tsv", lambda *args: (called.append(1), real(*args))[1])
    u0067.write_table([{"a": "1"}], path)
    assert called == [1]


def test_the_fit_uses_the_scale_constant_that_the_record_carries(tables, monkeypatch):
    """The epsilon written into the record is the one handed to the fit."""
    first = u0067.analyze(payloads_of(tables), "0" * 64)[u0067.OUTPUT_FILES[0]][0]
    monkeypatch.setattr(u0067, "SCALE_EPS", 0.5)
    second = u0067.analyze(payloads_of(tables), "0" * 64)[u0067.OUTPUT_FILES[0]][0]
    assert first["r_raw_10"] != second["r_raw_10"]


def test_the_folds_and_deletions_are_sorted_whatever_the_anchor_order(tables):
    """The anchor file of the fixture is not sorted; the two tables are."""
    anchors = tables[u0067.SHARED_INPUTS[0]]
    assert anchors["unit_id"].tolist()[:11] != sorted(anchors["unit_id"].tolist()[:11])
    result = u0067.analyze(payloads_of(tables), "0" * 64)
    assert [row["fold"] for row in result[u0067.OUTPUT_FILES[1]]] == sorted(WINDOWS)
    assert [row["replicate"] for row in result[u0067.OUTPUT_FILES[2]]] == [
        *sorted(COLE),
        *sorted(LARGE),
    ]


def test_the_fixture_holds_the_cases_that_tell_alternatives_apart(tables):
    """The decoys are there: mixed tags, other stages, other segments, another case."""
    groups = tables[u0067.SHARED_INPUTS[1]]
    tested = groups[(groups["expressed_cl"] == "true") & (groups["in_cl"] == "true")]
    assert (tested["eval_reason"] == "held_out").sum() == N_HELD - N_MIXED
    assert (tested["eval_reason"] == "v6_candidate;held_out").sum() == N_MIXED
    outside = groups[groups["in_cl"] == "false"]
    assert len(outside) == 5 and (outside["eval_reason"] == "held_out").all()
    for name in u0067.SHARED_INPUTS[3:]:
        frame = tables[name]
        assert set(outside["wbgene"]) <= set(frame.columns)
        assert ((frame["unit_id"] == "U0264") & (frame["stage_a"] == "28")).sum() == 1
        assert ((frame["unit_id"] == "U0033") & (frame["stage_b"] == "8")).sum() == 1
    anchors = tables[u0067.SHARED_INPUTS[0]]
    assert ((anchors["segment"] == "tc") & (anchors["in_cl_candidate"] == "true")).sum() == 1
    assert (anchors["in_cl_candidate"] == "True").sum() == 1
    ceiling = tables[u0067.SHARED_INPUTS[2]]
    assert ((ceiling["segment"] == "tc") & (ceiling["anchor_set"] == "candidate")).any()
    assert ((groups["eval_reason"] == "held_out") & (groups["expressed_cl"] == "false")).sum() == 30
    cole, large = (tables[name] for name in u0067.SHARED_INPUTS[3:])
    assert "WBGene00006001" in cole.columns and "WBGene00006001" not in large.columns
    assert anchors["unit_id"].tolist()[:11] != sorted(anchors["unit_id"].tolist()[:11])


def test_the_module_does_not_reach_the_deciding_code_or_a_random_generator():
    """Check that the module does not reach the deciding code or a random generator."""
    tree = ast.parse(Path(u0067.__file__).read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported.add(node.module)
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)} | {
        node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    }
    assert "lgi.powersim" not in imported and "powersim" not in imported
    banned = {"_run_dataset", "r0_inverse", "decision_cell", "category", "default_rng", "random"}
    assert not banned & (names | imported)
    assert {"fit_b1", "predict_b1", "v_weights", "r_raw", "jackknife"} <= imported


# ----------------------------------------------------------------------------------------
# Preflight and the reservation
# ----------------------------------------------------------------------------------------


def _rewrite_record(root, change) -> None:
    """Help the tests: rewrite record."""
    record = json.loads(root.record_path.read_text())
    change(record)
    root.record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")


def _rewrite_pins(root, change) -> None:
    """Help the tests: rewrite pins."""
    pins = json.loads(root.pins_path.read_text())
    change(pins)
    root.pins_path.write_text(json.dumps(pins, indent=2, sort_keys=True) + "\n")
    root.pins = pins


def _second_record(root, text: str | None = None) -> None:
    """Help the tests: second record."""
    (root.runs / "20261221T000000Z_phase1_d7.json").write_text(
        root.record_path.read_text() if text is None else text
    )


def _drop_input(record, name: str) -> None:
    """Help the tests: drop input."""
    record["inputs"] = [entry for entry in record["inputs"] if not entry["path"].endswith(name)]


def _append(root, name: str) -> None:
    """Help the tests: append."""
    with (root.derived / name).open("ab") as handle:
        handle.write(b"\n")


STOPS = {
    "0 pins file absent": (lambda r: r.pins_path.unlink(), "check 0"),
    "0 pins file is a link": (
        lambda r: (
            r.pins_path.rename(r.tmp / "real.json"),
            r.pins_path.symlink_to(r.tmp / "real.json"),
        ),
        "check 0",
    ),
    "0 pins not JSON": (lambda r: r.pins_path.write_text("{"), "check 0"),
    "0 pins extra key": (lambda r: _rewrite_pins(r, lambda p: p.update(extra=1)), "check 0"),
    "0 pins other identifier": (
        lambda r: _rewrite_pins(r, lambda p: p.update(identifier="phase1_d7")),
        "check 0",
    ),
    "0 pins names a script-only input": (
        lambda r: _rewrite_pins(r, lambda p: p.update(script_only_inputs={"x": "0" * 64})),
        "check 0",
    ),
    "0 pins without modules": (
        lambda r: _rewrite_pins(r, lambda p: p.update(modules={})),
        "check 0",
    ),
    "1 no 1a record": (lambda r: r.record_path.unlink(), "check 1"),
    "1 two 1a records": (lambda r: _second_record(r), "check 1"),
    "1 a second 1a record that does not parse": (lambda r: _second_record(r, "{"), "check 1"),
    "1 a second 1a record of another script": (
        lambda r: _second_record(r, r.record_path.read_text().replace('"phase1_d7"', '"d7"')),
        "check 1",
    ),
    "1 record without a key": (
        lambda r: _rewrite_record(r, lambda x: x.pop("packages")),
        "check 1",
    ),
    "1 record with another script": (
        lambda r: _rewrite_record(r, lambda x: x.update(script="xphase1_d7")),
        "check 1",
    ),
    "1 record with no start time": (
        lambda r: _rewrite_record(r, lambda x: x.update(started_utc=None)),
        "check 1",
    ),
    "1 record with a finish time of another form": (
        lambda r: _rewrite_record(r, lambda x: x.update(finished_utc="20261220T010000Z")),
        "check 1",
    ),
    "1 record with no python version": (
        lambda r: _rewrite_record(r, lambda x: x.update(python_version=None)),
        "check 1",
    ),
    "1 record with no packages": (
        lambda r: _rewrite_record(r, lambda x: x.update(packages=None)),
        "check 1",
    ),
    "1 record is a link": (
        lambda r: (
            r.record_path.rename(r.tmp / "moved_record.json"),
            r.record_path.symlink_to(r.tmp / "moved_record.json"),
        ),
        "check 1",
    ),
    "4 Python not started as the addendum fixes": (
        lambda r: setattr(r, "stale", ["-X pycache_prefix is missing"]),
        "check 4: Python was not started as the addendum fixes",
    ),
    "an interrupt in a check": (
        lambda r: setattr(r, "modules_error", KeyboardInterrupt()),
        "interrupted \\(Ctrl-C\\) before the reservation",
    ),
    "1 record with text after a time": (
        lambda r: _rewrite_record(r, lambda x: x.update(started_utc="2026-12-20T00:00:00Zx")),
        "check 1",
    ),
    "1 record with a time of another form": (
        lambda r: _rewrite_record(r, lambda x: x.update(started_utc="2026-12-20T0:00:00Z")),
        "check 1",
    ),
    "1 record with a time that is no date": (
        lambda r: _rewrite_record(r, lambda x: x.update(started_utc="2026-99-99T99:99:99Z")),
        "check 1",
    ),
    "1 record with an empty python version": (
        lambda r: _rewrite_record(r, lambda x: x.update(python_version="")),
        "check 1",
    ),
    "1 record with a commit that is not text": (
        lambda r: _rewrite_record(r, lambda x: x.update(git_commit=7)),
        "check 1",
    ),
    "1 record whose parameters are a list": (
        lambda r: _rewrite_record(r, lambda x: x.update(parameters=[])),
        "check 1",
    ),
    "1 record whose inputs are a mapping": (
        lambda r: _rewrite_record(r, lambda x: x.update(inputs={})),
        "check 1",
    ),
    "1 record with an entry whose sha256 is not a digest": (
        lambda r: _rewrite_record(r, lambda x: x["inputs"][0].update(sha256="abc")),
        "check 1",
    ),
    "1 record with an entry without a path": (
        lambda r: _rewrite_record(r, lambda x: x["outputs"][0].pop("path")),
        "check 1",
    ),
    "1 record with an entry whose path is empty": (
        lambda r: _rewrite_record(r, lambda x: x["inputs"][0].update(path="")),
        "check 1",
    ),
    "1 record with an entry whose path cannot be encoded": (
        lambda r: _rewrite_record(r, lambda x: x["inputs"][0].update(path="a\ud800b")),
        "check 1",
    ),
    "1 record with an entry whose path is not text": (
        lambda r: _rewrite_record(r, lambda x: x["inputs"][0].update(path=7)),
        "check 1",
    ),
    "1 record with an entry whose path holds a NUL": (
        lambda r: _rewrite_record(r, lambda x: x["inputs"][0].update(path="a\0b")),
        "check 1",
    ),
    "5 input is a link": (
        lambda r: (
            (r.derived / u0067.SHARED_INPUTS[3]).rename(r.tmp / "moved_input.tsv"),
            (r.derived / u0067.SHARED_INPUTS[3]).symlink_to(r.tmp / "moved_input.tsv"),
        ),
        "check 5",
    ),
    "7 staging name is a dangling link": (
        lambda r: (r.derived / u0067.STAGING_NAME).symlink_to(r.tmp / "nowhere"),
        "check 7",
    ),
    "an unexpected error in a check": (
        lambda r: setattr(r, "modules_error", OSError("cannot read a module")),
        "unexpected error before the reservation: OSError",
    ),
    "the runs name is not a folder": (
        lambda r: (r.runs.rename(r.tmp / "runs_moved"), r.runs.write_text("a file")),
        "unexpected error before the reservation: NotADirectoryError",
    ),
    "2 record dirty": (lambda r: _rewrite_record(r, lambda x: x.update(git_dirty=True)), "check 2"),
    "1 record dirty unknown": (
        lambda r: _rewrite_record(r, lambda x: x.update(git_dirty=None)),
        "check 1",
    ),
    "2 driver at the commit differs": (
        lambda r: _rewrite_pins(r, lambda p: p.update(driver_sha256="e" * 64)),
        "check 2",
    ),
    "2 commit unknown": (
        lambda r: _rewrite_record(r, lambda x: x.update(git_commit="f" * 40)),
        "check 2",
    ),
    "3 dirty tree": (lambda r: setattr(r, "dirty", True), "check 3"),
    "3 no git": (lambda r: (setattr(r, "head", None), setattr(r, "dirty", None)), "check 3"),
    "5 input changed": (lambda r: _append(r, u0067.SHARED_INPUTS[3]), "check 5"),
    "5 d7_results changed": (lambda r: _append(r, u0067.D7_RESULTS), "check 5"),
    "5 input absent": (lambda r: (r.derived / u0067.SHARED_INPUTS[1]).unlink(), "check 5"),
    "5 input not in the record": (
        lambda r: _rewrite_record(r, lambda x: _drop_input(x, "noise_ceiling.tsv")),
        "check 5",
    ),
    "5 input twice in the record": (
        lambda r: _rewrite_record(r, lambda x: x["inputs"].append(dict(x["inputs"][0]))),
        "check 5",
    ),
    "5 d7_results not an output of the record": (
        lambda r: _rewrite_record(
            r, lambda x: (x["inputs"].extend(x["outputs"]), x["outputs"].clear())
        ),
        "check 5",
    ),
    "7 staging folder exists": (lambda r: (r.derived / u0067.STAGING_NAME).mkdir(), "check 7"),
    "7 output folder exists": (lambda r: (r.derived / u0067.OUTPUT_NAME).mkdir(), "check 7"),
    "7 output name is a dangling link": (
        lambda r: (r.derived / u0067.OUTPUT_NAME).symlink_to(r.tmp / "nowhere"),
        "check 7",
    ),
    "8 own record exists": (
        lambda r: (r.runs / "20261222T000000Z_u0067_sensitivity.json").write_text("{}"),
        "check 8",
    ),
    "8 own record that does not parse": (
        lambda r: (r.runs / "x_u0067_sensitivity.json").write_text("not json"),
        "check 8",
    ),
}


@pytest.mark.parametrize("case", sorted(STOPS))
def test_a_preflight_stop_consumes_no_run(tables, tmp_path, monkeypatch, case):
    """Check that a preflight stop consumes no run."""
    root = make_root(tmp_path, tables)
    change, message = STOPS[case]
    change(root)
    digest = pins_digest(root) if root.pins_path.exists() else "0" * 64
    before = sorted(str(p) for p in root.tmp.rglob("*"))
    called = []
    monkeypatch.setattr(u0067, "analyze", lambda *args: called.append(args))
    monkeypatch.setattr(u0067, "_table", lambda *args, **kwargs: called.append(args))
    with pytest.raises(u0067.PreflightStop, match=message):
        u0067.run(root.derived, root.pins_path, digest, **root.kwargs(), compute=u0067.analyze)
    assert not called
    assert sorted(str(p) for p in root.tmp.rglob("*")) == before


def test_check_0_compares_the_pins_file_with_the_supplied_digest(tables, tmp_path):
    """Check that check 0 compares the pins file with the supplied digest."""
    root = make_root(tmp_path, tables)
    for digest in ("0" * 64, pins_digest(root).upper(), "", pins_digest(root)[:-1]):
        with pytest.raises(u0067.PreflightStop, match="check 0"):
            u0067.preflight(root.derived, root.pins_path, digest, **root.kwargs())
    assert left_behind(root) == []


@pytest.mark.parametrize(
    "change",
    [
        lambda m: m.update({"src/lgi/u0067.py": "9" * 64}),
        lambda m: m.update({"src/lgi/powersim.py": "9" * 64}),
        lambda m: m.pop("scripts/u0067_sensitivity.py"),
    ],
)
def test_check_4_needs_exactly_the_pinned_modules(tables, tmp_path, change):
    """Check that check 4 needs exactly the pinned modules."""
    root = make_root(tmp_path, tables)
    loaded = dict(root.pins["modules"])
    change(loaded)
    kwargs = {**root.kwargs(), "modules": lambda _root: loaded}
    with pytest.raises(u0067.PreflightStop, match="check 4"):
        u0067.preflight(root.derived, root.pins_path, pins_digest(root), **kwargs)


def test_check_4_ties_an_imported_driver_to_the_pinned_driver(tables, tmp_path):
    """Check that check 4 ties an imported driver to the pinned driver."""
    root = make_root(tmp_path, tables)
    _rewrite_pins(root, lambda p: p["modules"].update({u0067.DRIVER_PATH: "8" * 64}))
    with pytest.raises(u0067.PreflightStop, match="imported driver"):
        u0067.preflight(root.derived, root.pins_path, pins_digest(root), **root.kwargs())


def _fake_project(tmp_path: Path, monkeypatch) -> dict[str, Path]:
    """Make a project tree with three loaded modules: under scripts, src/lgi and elsewhere."""
    files = {}
    for name, relative in (
        ("__main__", "scripts/tool.py"),
        ("lgi_fake.part", "src/lgi/sub/part.py"),
        ("elsewhere", "other/elsewhere.py"),
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"VALUE = {len(name)}\n")
        module = types.ModuleType(name)
        module.__file__ = str(path)
        monkeypatch.setitem(sys.modules, name, module)
        files[relative] = path
    return files


def test_check_4_lists_loaded_files_under_scripts_and_src_lgi_only(tmp_path, monkeypatch):
    """The main program under scripts/ and a module in a subfolder of src/lgi are both listed."""
    files = _fake_project(tmp_path, monkeypatch)
    assert u0067.loaded_project_modules(tmp_path) == {
        "scripts/tool.py": _sha(files["scripts/tool.py"].read_bytes()),
        "src/lgi/sub/part.py": _sha(files["src/lgi/sub/part.py"].read_bytes()),
    }


def _python(*options: str, code: str, cwd: Path, env: dict | None = None) -> str:
    """Run this interpreter in a new process with the given options; return what it prints."""
    done = subprocess.run(
        [sys.executable, *options, "-c", code],
        cwd=cwd,
        env={"PATH": os.environ.get("PATH", ""), **(env or {})},
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


PROBLEMS = (
    "import sys; sys.path.insert(0, {src!r}); "
    "from lgi import u0067; print(u0067.interpreter_problems())"
)


def test_the_start_the_addendum_fixes_has_no_problem_and_each_lack_is_named(tmp_path):
    """The real interpreter, started with and without each option of the command."""
    code = PROBLEMS.format(src=str(Path(u0067.__file__).parents[1]))  # the module under test
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    prefix = f"pycache_prefix={fresh}"
    assert _python("-E", "-B", "-X", prefix, code=code, cwd=tmp_path) == "[]"
    assert not any(fresh.iterdir())  # -B: nothing was written there
    # without -B Python writes compiled copies into the folder while it imports
    second = tmp_path / "second"
    second.mkdir()
    assert _python("-E", "-X", f"pycache_prefix={second}", code=code, cwd=tmp_path) == (
        "['-B is missing', 'the pycache_prefix folder is not an empty folder']"
    )
    used = tmp_path / "used"
    used.mkdir()
    (used / "something").write_text("")
    assert _python("-E", "-B", "-X", f"pycache_prefix={used}", code=code, cwd=tmp_path) == (
        "['the pycache_prefix folder is not an empty folder']"
    )
    assert _python(
        "-E", "-B", "-X", f"pycache_prefix={tmp_path / 'absent'}", code=code, cwd=tmp_path
    ) == ("['the pycache_prefix folder cannot be read']")
    (tmp_path / "a_file").write_text("")
    assert _python(
        "-E", "-B", "-X", f"pycache_prefix={tmp_path / 'a_file'}", code=code, cwd=tmp_path
    ) == ("['the pycache_prefix folder is not an empty folder']")
    assert _python("-B", "-X", prefix, code=code, cwd=tmp_path) == "['-E is missing']"
    assert _python("-E", "-B", code=code, cwd=tmp_path) == "['-X pycache_prefix is missing']"
    assert _python("-E", "-B", "-O", "-X", prefix, code=code, cwd=tmp_path) == (
        "['an optimization option is set']"
    )
    assert _python("-E", "-B", "-W", "error", "-X", prefix, code=code, cwd=tmp_path) == (
        "['a -W option is set']"
    )
    assert not any(fresh.iterdir())
    # a prefix given through the shell is not seen under -E
    assert _python(
        "-E", "-B", code=code, cwd=tmp_path, env={"PYTHONPYCACHEPREFIX": str(fresh)}
    ) == ("['-X pycache_prefix is missing']")
    assert _python(code=code, cwd=tmp_path, env={"PYTHONDONTWRITEBYTECODE": "1"}) == (
        "['-E is missing', '-X pycache_prefix is missing']"
    )


def test_python_runs_a_stale_compiled_copy_unless_started_as_the_addendum_fixes(tmp_path):
    """What the start protects against, shown with Python itself on a one-line module."""
    source = tmp_path / "value.py"
    source.write_text("VALUE = 1\n")
    py_compile.compile(str(source))  # a compiled copy of VALUE = 1 in __pycache__
    moment = int(source.stat().st_mtime)
    source.write_text("VALUE = 2\n")  # the same size
    os.utime(source, (moment, moment))  # and the same second
    code = "import value; print(value.VALUE)"
    assert _python("-E", "-B", code=code, cwd=tmp_path) == "1"  # the stale copy runs
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    assert _python("-E", "-B", "-X", f"pycache_prefix={fresh}", code=code, cwd=tmp_path) == "2"
    assert not any(fresh.iterdir())


def test_git_show_reads_a_file_at_a_full_commit_id(tmp_path):
    """The real ``git show`` call, on a small repository whose path holds a space."""
    repo = tmp_path / "a repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "tool.py").write_bytes(b"first\n")

    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        )
        return done.stdout.strip()

    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "one")
    first = git("rev-parse", "HEAD")
    (repo / "scripts" / "tool.py").write_bytes(b"second\n")
    git("commit", "-q", "-am", "two")
    assert u0067.git_show(first, "scripts/tool.py", project_root=repo) == b"first\n"
    assert u0067.git_show(git("rev-parse", "HEAD"), "scripts/tool.py", project_root=repo) == (
        b"second\n"
    )
    for commit in ("HEAD", first[:12], first.upper(), ""):
        with pytest.raises(DataContractError, match="full commit id"):
            u0067.git_show(commit, "scripts/tool.py", project_root=repo)
    with pytest.raises(subprocess.CalledProcessError):
        u0067.git_show("0" * 40, "scripts/tool.py", project_root=repo)
    with pytest.raises(subprocess.CalledProcessError):
        u0067.git_show(first, "scripts/absent.py", project_root=repo)


def test_loaded_project_modules_lists_the_files_under_src_lgi_and_scripts():
    """Check that loaded project modules lists the files under src lgi and scripts."""
    from lgi.paths import PROJECT_ROOT

    found = u0067.loaded_project_modules(PROJECT_ROOT)
    for name in ("src/lgi/u0067.py", "src/lgi/b1.py", "src/lgi/endpoint.py", "src/lgi/errors.py",
                 "src/lgi/provenance.py", "src/lgi/paths.py", "src/lgi/tables.py",
                 "src/lgi/__init__.py"):  # fmt: skip
        assert found[name] == _sha((PROJECT_ROOT / name).read_bytes())
    assert all(name.startswith(("src/lgi/", "scripts/")) for name in found)
    assert not any("site-packages" in name or name.startswith("tests/") for name in found)


def test_preflight_returns_only_bytes_that_passed(tables, tmp_path):
    """Check that preflight returns only bytes that passed."""
    root = make_root(tmp_path, tables)
    verified = u0067.preflight(root.derived, root.pins_path, pins_digest(root), **root.kwargs())
    assert set(verified.payloads) == {*u0067.SHARED_INPUTS, u0067.D7_RESULTS}
    for name, payload in verified.payloads.items():
        assert payload == (root.derived / name).read_bytes()
        assert verified.digests[name] == _sha(payload)
    assert verified.d7_record_sha256 == _sha(root.record_path.read_bytes())
    assert left_behind(root) == []


def test_listed_earlier_records_are_set_aside_and_must_be_there(tables, tmp_path):
    """Check that listed earlier records are set aside and must be there."""
    root = make_root(tmp_path, tables)
    earlier = "20261222T000000Z_u0067_sensitivity.json"
    (root.runs / earlier).write_text("not json")
    args = (root.derived, root.pins_path, pins_digest(root))
    u0067.preflight(*args, **root.kwargs(), prior_records=[earlier])
    with pytest.raises(u0067.PreflightStop, match="check 8"):
        u0067.preflight(
            *args, **root.kwargs(), prior_records=[earlier, "gone_u0067_sensitivity.json"]
        )
    (root.runs / "20261223T000000Z_u0067_sensitivity.json").write_text("{}")
    with pytest.raises(u0067.PreflightStop, match="check 8"):
        u0067.preflight(*args, **root.kwargs(), prior_records=[earlier])


def test_the_reservation_is_exclusive_and_gives_the_folder_back_on_failure(tables, tmp_path):
    """Check that the reservation is exclusive and gives the folder back on failure."""
    root = make_root(tmp_path, tables)
    staging = u0067.reserve(root.derived)
    assert staging.is_dir() and not any(staging.iterdir())
    with pytest.raises(u0067.PreflightStop, match="reservation"):
        u0067.reserve(root.derived)
    assert staging.is_dir()
    staging.rmdir()
    (root.derived / u0067.OUTPUT_NAME).mkdir()
    with pytest.raises(u0067.PreflightStop, match="output folder"):
        u0067.reserve(root.derived)
    assert not staging.exists()
    (root.derived / u0067.OUTPUT_NAME).rmdir()
    (root.runs / "x_u0067_sensitivity.json").write_text("{}")
    with pytest.raises(u0067.PreflightStop, match="check 8"):
        u0067.reserve(root.derived)
    assert not staging.exists()
    assert u0067.reserve(root.derived, ["x_u0067_sensitivity.json"]).is_dir()


@pytest.mark.parametrize("error", [KeyboardInterrupt(), PermissionError("no listing")])
def test_an_error_during_the_recheck_gives_the_folder_back_and_is_a_stop(
    tables, tmp_path, monkeypatch, error
):
    """An interrupt or an unforeseen error in the recheck: no folder, so no run consumed."""
    root = make_root(tmp_path, tables)

    def fails(*args):
        raise error

    monkeypatch.setattr(u0067, "check_no_own_record", fails)
    what = "interrupted" if isinstance(error, KeyboardInterrupt) else "PermissionError"
    with pytest.raises(u0067.PreflightStop, match=f"reservation: {what}"):
        u0067.reserve(root.derived)
    assert left_behind(root) == []


def test_a_staging_folder_already_gone_at_cleanup_is_a_stop(tables, tmp_path, monkeypatch):
    """If the folder is not there when it is to be removed, nothing is left: a stop."""
    root = make_root(tmp_path, tables)

    def removes_then_fails(*args):
        (root.derived / u0067.STAGING_NAME).rmdir()
        raise u0067.PreflightStop("check 8: a run record of this script exists")

    monkeypatch.setattr(u0067, "check_no_own_record", removes_then_fails)
    with pytest.raises(u0067.PreflightStop, match="check 8"):
        u0067.reserve(root.derived)
    assert left_behind(root) == []


def test_an_earlier_record_listed_twice_is_a_stop(tables, tmp_path):
    """A repeated name would complete a run that could never be accepted."""
    root = make_root(tmp_path, tables)
    earlier = "20261222T000000Z_u0067_sensitivity.json"
    (root.runs / earlier).write_text("{}")
    args = (root.derived, root.pins_path, pins_digest(root))
    with pytest.raises(u0067.PreflightStop, match="check 8: an earlier record is listed twice"):
        u0067.run(*args, **root.kwargs(), prior_records=[earlier, earlier])
    assert left_behind(root) == [earlier]


def test_a_reservation_whose_folder_cannot_be_removed_is_a_consumed_run(
    tables, tmp_path, monkeypatch
):
    """The folder stays, there is no record, and the error says the run is consumed."""
    root = make_root(tmp_path, tables)
    (root.runs / "x_u0067_sensitivity.json").write_text("{}")

    def cannot(self):
        raise PermissionError("no removal")

    monkeypatch.setattr(Path, "rmdir", cannot)
    with pytest.raises(u0067.RunConsumed, match="consumed") as caught:
        u0067.reserve(root.derived)
    assert "check 8" in str(caught.value) and not isinstance(caught.value, u0067.PreflightStop)
    assert (root.derived / u0067.STAGING_NAME).is_dir()
    monkeypatch.undo()
    monkeypatch.setattr(Path, "rmdir", cannot)
    monkeypatch.setattr(
        u0067, "check_no_own_record", lambda *args: (_ for _ in ()).throw(KeyboardInterrupt())
    )
    (root.derived / u0067.STAGING_NAME).rename(root.tmp / "first-staging")
    with pytest.raises(u0067.RunConsumed, match="KeyboardInterrupt"):
        u0067.reserve(root.derived)


# ----------------------------------------------------------------------------------------
# The one run and the acceptance check
# ----------------------------------------------------------------------------------------


@pytest.fixture
def done(tables, tmp_path, monkeypatch):
    """Return a synthetic root with one completed run."""
    root = make_root(tmp_path, tables)
    root.run_record = do_run(root, monkeypatch)
    root.approved = pins_digest(root)
    return root


def _own_record(root) -> dict:
    """Help the tests: own record."""
    return json.loads(root.run_record.read_text())


def _rewrite_own(root, change) -> None:
    """Help the tests: rewrite own."""
    record = _own_record(root)
    change(record)
    root.run_record.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")


def test_a_completed_run_is_accepted(done, tables):
    """Check that a completed run is accepted."""
    root = done
    out = root.derived / u0067.OUTPUT_NAME
    assert sorted(p.name for p in out.iterdir()) == sorted(u0067.OUTPUT_FILES)
    assert not (root.derived / u0067.STAGING_NAME).exists()
    record = _own_record(root)
    assert record["script"] == "u0067_sensitivity" and record["git_commit"] == RUN_COMMIT
    assert record["parameters"]["run_status"] == "completed"
    assert record["parameters"]["values_read"] is True
    assert record["parameters"]["preflight_commit"] == RUN_COMMIT
    assert record["parameters"]["d7_record"] == root.record_path.name
    assert record["parameters"]["prior_records"] == []
    assert record["parameters"]["pins_sha256"] == pins_digest(root)
    assert record["parameters"]["d7_record_sha256"] == _sha(root.record_path.read_bytes())
    assert [Path(e["path"]).name for e in record["inputs"]] == [
        "pins.json",
        root.record_path.name,
        *(Path(name).name for name in u0067.SHARED_INPUTS),
        "d7_results.tsv",
    ]
    for entry in record["inputs"]:
        assert entry["sha256"] == _sha(Path(entry["path"]).read_bytes())
    for entry in record["outputs"]:
        assert entry["sha256"] == _sha(Path(entry["path"]).read_bytes())
    expected = u0067.analyze(payloads_of(tables), _sha(_tsv(tables[u0067.D7_RESULTS])))
    for name in u0067.OUTPUT_FILES:
        assert _read_back(out / name) == expected[name]
    assert do_accept(root) == ([], [])


def test_a_second_run_stops_and_leaves_the_first_accepted(done, monkeypatch):
    """Check that a second run stops and leaves the first accepted."""
    before = sorted(str(p) for p in done.tmp.rglob("*"))
    with pytest.raises(u0067.PreflightStop, match="check 7"):
        do_run(done, monkeypatch)
    assert sorted(str(p) for p in done.tmp.rglob("*")) == before
    assert do_accept(done) == ([], [])


@pytest.mark.parametrize("error", [DataContractError("bad input"), KeyboardInterrupt()])
def test_a_run_that_fails_after_the_reservation_is_recorded_as_failed(
    tables, tmp_path, monkeypatch, error
):
    """Check that a run that fails after the reservation is recorded as failed."""
    root = make_root(tmp_path, tables)

    def compute(payloads, digest):
        raise error

    with pytest.raises(type(error)):
        do_run(root, monkeypatch, compute=compute)
    assert (root.derived / u0067.STAGING_NAME).is_dir()
    assert not (root.derived / u0067.OUTPUT_NAME).exists()
    records = [p for p in root.runs.iterdir() if p.name.endswith("_u0067_sensitivity.json")]
    assert len(records) == 1
    record = json.loads(records[0].read_text())
    assert record["parameters"]["run_status"] == "failed" and record["outputs"] == []
    assert record["parameters"]["values_read"] is True
    assert type(error).__name__ in record["parameters"]["diagnostic"]
    failures, _ = do_accept(root)
    assert {"run_status", "output directory entries", "staging folder left behind"} <= set(failures)
    with pytest.raises(u0067.PreflightStop, match="check 7"):
        do_run(root, monkeypatch)


def test_a_run_that_fails_while_writing_leaves_a_failed_record(tables, tmp_path, monkeypatch):
    """Check that a run that fails while writing leaves a failed record."""
    root = make_root(tmp_path, tables)
    real = u0067.write_table
    calls = []

    def second_fails(rows, path):
        calls.append(1)
        if len(calls) == 2:
            raise OSError("disk full")
        return real(rows, path)

    monkeypatch.setattr(u0067, "write_table", second_fails)
    with pytest.raises(OSError, match="disk full"):
        do_run(root, monkeypatch)
    staging = root.derived / u0067.STAGING_NAME
    assert [p.name for p in staging.iterdir()] == [u0067.OUTPUT_FILES[0]]
    failures, _ = do_accept(root)
    assert {"run_status", "staging folder not empty", "outputs record count"} <= set(failures)
    records = [p for p in root.runs.iterdir() if p.name.endswith("_u0067_sensitivity.json")]
    assert json.loads(records[0].read_text())["outputs"] == []


@pytest.mark.parametrize("stray", [False, True])
def test_an_output_folder_that_appears_during_the_run_fails_the_run(
    tables, tmp_path, monkeypatch, stray
):
    """An output folder that appears, empty or not, is never replaced by the run's tables."""
    root = make_root(tmp_path, tables)
    out = root.derived / u0067.OUTPUT_NAME

    def compute(payloads, digest):
        out.mkdir()
        if stray:
            (out / "stray.txt").write_text("x")
        return u0067.analyze(payloads, digest)

    with pytest.raises(DataContractError, match="appeared during the run"):
        do_run(root, monkeypatch, compute=compute)
    assert [p.name for p in out.iterdir()] == (["stray.txt"] if stray else [])
    assert sorted(p.name for p in (root.derived / u0067.STAGING_NAME).iterdir()) == sorted(
        u0067.OUTPUT_FILES
    )
    records = [p for p in root.runs.iterdir() if p.name.endswith("_u0067_sensitivity.json")]
    assert json.loads(records[0].read_text())["parameters"]["run_status"] == "failed"
    failures, notices = do_accept(root)
    assert {"run_status", "output directory entries", "staging folder not empty"} <= set(failures)
    assert notices == []


def test_a_computation_that_returns_other_tables_fails_the_run(tables, tmp_path, monkeypatch):
    """Check that the names of the returned tables are compared with the planned ones."""
    root = make_root(tmp_path, tables)

    def compute(payloads, digest):
        result = u0067.analyze(payloads, digest)
        return {name: result[name] for name in reversed(u0067.OUTPUT_FILES)}

    with pytest.raises(DataContractError, match="three planned tables"):
        do_run(root, monkeypatch, compute=compute)
    assert not (root.derived / u0067.OUTPUT_NAME).exists()


def _no_record(self, runs_dir=None):
    """Stand in for a record that cannot be written."""
    raise OSError("record folder not writable")


def test_a_completed_run_whose_record_cannot_be_written_is_not_accepted(
    tables, tmp_path, monkeypatch
):
    """The tables are published with no record; acceptance refuses; a second run stops."""
    root = make_root(tmp_path, tables)
    monkeypatch.setattr("lgi.provenance.RunRecord.finish", _no_record)
    with pytest.raises(OSError, match="not writable") as caught:
        do_run(root, monkeypatch)
    assert "the writing of the run record did not finish" in "".join(caught.value.__notes__)
    assert left_behind(root) == [u0067.OUTPUT_NAME]
    assert do_accept(root) == (["no u0067_sensitivity record"], [])
    monkeypatch.undo()
    with pytest.raises(u0067.PreflightStop, match="check 7"):
        do_run(root, monkeypatch)


def test_a_failed_run_whose_record_cannot_be_written_keeps_its_own_error(
    tables, tmp_path, monkeypatch
):
    """The computation's error is raised, with a note that the record was not written."""
    root = make_root(tmp_path, tables)
    monkeypatch.setattr("lgi.provenance.RunRecord.finish", _no_record)

    def compute(payloads, digest):
        raise DataContractError("bad input")

    with pytest.raises(DataContractError, match="bad input") as caught:
        do_run(root, monkeypatch, compute=compute)
    note = "".join(caught.value.__notes__)
    assert "the writing of the failed run's record did not finish (OSError" in note
    assert "may be missing, incomplete or whole" in note
    assert left_behind(root) == [u0067.STAGING_NAME]
    assert do_accept(root) == (["no u0067_sensitivity record"], [])
    monkeypatch.undo()
    with pytest.raises(u0067.PreflightStop, match="check 7"):
        do_run(root, monkeypatch)


@pytest.mark.parametrize("error", [OSError("no clock"), KeyboardInterrupt()])
def test_a_run_whose_record_cannot_be_started_leaves_the_folder_and_no_record(
    tables, tmp_path, monkeypatch, error
):
    """An error between the reservation and the computation consumes the run, with no record."""
    root = make_root(tmp_path, tables)
    called = []

    def no_start(*args):
        raise error

    monkeypatch.setattr(u0067, "start_run", no_start)
    with pytest.raises(type(error)) as caught:
        do_run(root, monkeypatch, compute=lambda *args: called.append(args))
    assert "no run record" in "".join(caught.value.__notes__)
    assert not called and left_behind(root) == [u0067.STAGING_NAME]
    assert do_accept(root) == (["no u0067_sensitivity record"], [])


def _cli():
    """Import the command script as a module (it runs nothing at import)."""
    from scripts import u0067_sensitivity

    return u0067_sensitivity


def test_the_command_passes_its_arguments_and_reports_each_ending(monkeypatch, capsys, tmp_path):
    """Exit codes 0, 3 and 4 of ``run``; what is passed on; what the operator reads."""
    cli = _cli()
    seen = {}

    def run(derived, pins, digest, **kwargs):
        seen.update(derived=derived, pins=pins, digest=digest, **kwargs)
        return tmp_path / "record.json"

    monkeypatch.setattr(cli.u0067, "run", run)
    args = ["run", "--pins", "p.json", "--pins-sha256", "a" * 64]
    assert cli.main([*args, "--prior-record", "x.json", "--prior-record", "y.json"]) == 0
    assert seen == {
        "derived": cli.DERIVED_DIR,
        "pins": Path("p.json"),
        "digest": "a" * 64,
        "project_root": cli.PROJECT_ROOT,
        "prior_records": ["x.json", "y.json"],
    }
    out = capsys.readouterr().out
    assert "completed: " in out and "accepted only by" in out

    def stop(*args, **kwargs):
        raise u0067.PreflightStop("check 7: u0067_sensitivity exists")

    monkeypatch.setattr(cli.u0067, "run", stop)
    assert cli.main(args) == 3
    err = capsys.readouterr().err
    assert "STOPPED, no run consumed: check 7" in err and "FAILED" not in err

    for error in (DataContractError("bad input"), KeyboardInterrupt(), u0067.RunConsumed("left")):

        def fail(*args, error=error, **kwargs):
            raise error

        monkeypatch.setattr(cli.u0067, "run", fail)
        assert cli.main(args) == 4
        err = capsys.readouterr().err
        assert "FAILED after the reservation: the one run is consumed" in err
        assert type(error).__name__ in err and "STOPPED" not in err


def _command_on(root, monkeypatch):
    """Point the command at a synthetic root, with stand-ins for git and the loaded modules."""
    cli = _cli()
    monkeypatch.setattr(cli, "DERIVED_DIR", root.derived)
    monkeypatch.setattr(cli, "PROJECT_ROOT", root.tmp)
    real = u0067.preflight
    monkeypatch.setattr(
        u0067, "preflight", lambda *args, **kwargs: real(*args, **{**kwargs, **root.kwargs()})
    )
    monkeypatch.setattr("lgi.provenance.git_state", lambda: (root.head, root.dirty))
    return cli, ["run", "--pins", str(root.pins_path), "--pins-sha256", pins_digest(root)]


@pytest.mark.parametrize("where", ["a check", "the recheck"])
@pytest.mark.parametrize("error", [KeyboardInterrupt(), PermissionError("no access")])
def test_the_command_reports_no_run_consumed_when_nothing_is_left(
    tables, tmp_path, monkeypatch, capsys, where, error
):
    """The run function and the command together, before the staging folder is kept."""
    root = make_root(tmp_path, tables)
    cli, args = _command_on(root, monkeypatch)

    calls = []
    real = u0067.check_no_own_record

    def fails_the_second_time(*a):
        calls.append(a)
        if len(calls) == 2:  # the first call is check 8; the second is the recheck
            raise error
        return real(*a)

    if where == "a check":
        root.modules_error = error
    else:
        monkeypatch.setattr(u0067, "check_no_own_record", fails_the_second_time)
    before = sorted(str(p) for p in root.tmp.rglob("*"))
    assert cli.main(args) == 3
    err = capsys.readouterr().err
    assert "STOPPED, no run consumed" in err and "FAILED" not in err
    assert type(error).__name__ in err and "Traceback" in err
    assert ("STOPPED, no run consumed: reservation: " in err) == (where == "the recheck")
    assert ("the staging folder was removed" in err) == (where == "the recheck")
    assert len(calls) == (2 if where == "the recheck" else 0)
    assert sorted(str(p) for p in root.tmp.rglob("*")) == before


@pytest.mark.parametrize("made", [False, True])
def test_an_interrupt_while_the_staging_folder_is_made_is_judged_by_what_is_left(
    tables, tmp_path, monkeypatch, capsys, made
):
    """Ctrl-C at the ``mkdir``: no folder is a stop; a folder is a consumed run."""
    root = make_root(tmp_path, tables)
    cli, args = _command_on(root, monkeypatch)
    real = Path.mkdir

    def mkdir(self, *a, **k):
        if self.name == u0067.STAGING_NAME:
            if made:
                real(self, *a, **k)
            raise KeyboardInterrupt()
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "mkdir", mkdir)
    code = cli.main(args)
    err = capsys.readouterr().err
    if made:
        assert code == 4 and "FAILED after the reservation: the one run is consumed" in err
        assert "a staging folder is there" in err and "STOPPED" not in err
        assert left_behind(root) == [u0067.STAGING_NAME]
    else:
        assert code == 3 and "FAILED" not in err
        assert "STOPPED, no run consumed: reservation: interrupted (Ctrl-C); no staging" in err
        assert left_behind(root) == []


@pytest.mark.parametrize("made", [False, True])
def test_a_look_at_the_staging_folder_that_fails_is_not_taken_as_nothing_left(
    tables, tmp_path, monkeypatch, capsys, made
):
    """Ctrl-C at the ``mkdir`` and then the look fails: only "not there" is a stop."""
    root = make_root(tmp_path, tables)
    cli, args = _command_on(root, monkeypatch)
    real_mkdir, real_lstat = Path.mkdir, os.lstat
    looks = []

    def mkdir(self, *a, **k):
        if self.name == u0067.STAGING_NAME:
            if made:
                real_mkdir(self, *a, **k)
            looks.append("armed")
            raise KeyboardInterrupt()
        return real_mkdir(self, *a, **k)

    def lstat(path, *a, **k):
        if looks and Path(os.fsdecode(path)).name == u0067.STAGING_NAME:
            looks.append("looked")
            raise PermissionError("no access to the folder above")
        return real_lstat(path, *a, **k)

    monkeypatch.setattr(Path, "mkdir", mkdir)
    monkeypatch.setattr(os, "lstat", lstat)
    code = cli.main(args)
    err = capsys.readouterr().err
    monkeypatch.undo()
    assert looks == ["armed", "looked"]
    assert code == 4 and "FAILED after the reservation: the one run is consumed" in err
    assert "whether a staging folder is left cannot be told: unknown (PermissionError" in err
    assert "the run is counted as consumed" in err and "STOPPED" not in err
    assert left_behind(root) == ([u0067.STAGING_NAME] if made else [])


def test_an_interrupt_right_after_the_staging_folder_is_removed_is_a_stop(
    tables, tmp_path, monkeypatch, capsys
):
    """Ctrl-C between the removal and the stop: nothing is left, so no run is consumed."""
    root = make_root(tmp_path, tables)
    cli, args = _command_on(root, monkeypatch)
    calls = []
    real_check, real_rmdir = u0067.check_no_own_record, Path.rmdir

    def recheck_fails(*a):
        calls.append(a)
        if len(calls) == 2:
            raise u0067.PreflightStop("check 8: a run record of this script exists")
        return real_check(*a)

    def rmdir(self):
        real_rmdir(self)
        raise KeyboardInterrupt()

    monkeypatch.setattr(u0067, "check_no_own_record", recheck_fails)
    monkeypatch.setattr(Path, "rmdir", rmdir)
    assert cli.main(args) == 3
    err = capsys.readouterr().err
    assert "STOPPED, no run consumed: reservation: interrupted (Ctrl-C); no staging" in err
    assert "FAILED" not in err and left_behind(root) == []


def test_a_stop_raised_after_the_reservation_is_a_consumed_run(tables, tmp_path, monkeypatch):
    """Past the reservation no error, whatever its type, is reported as consuming no run."""
    root = make_root(tmp_path, tables)

    def compute(payloads, digest):
        raise u0067.PreflightStop("check 5: raised late")

    with pytest.raises(u0067.RunConsumed, match="after the reservation: check 5") as caught:
        do_run(root, monkeypatch, compute=compute)
    assert not isinstance(caught.value, u0067.PreflightStop)
    assert u0067.STAGING_NAME in left_behind(root)
    record = json.loads(next(root.runs.glob("*_u0067_sensitivity.json")).read_text())
    assert record["parameters"]["run_status"] == "failed" and record["outputs"] == []


def test_a_stop_raised_while_the_record_is_written_is_a_consumed_run(tables, tmp_path, monkeypatch):
    """The last step too: a stop-type error from the record writing is not a stop."""
    root = make_root(tmp_path, tables)
    from lgi.provenance import RunRecord

    real = RunRecord.finish

    def finish(self, runs_dir):
        real(self, runs_dir)
        raise u0067.PreflightStop("check 1: raised late")

    monkeypatch.setattr(RunRecord, "finish", finish)
    with pytest.raises(u0067.RunConsumed, match="after the reservation: check 1") as caught:
        do_run(root, monkeypatch)
    assert not isinstance(caught.value, u0067.PreflightStop)
    assert isinstance(caught.value.__cause__, u0067.PreflightStop)
    note = "".join(caught.value.__notes__)
    assert "did not finish" in note and "the acceptance check tells" in note
    assert u0067.OUTPUT_NAME in left_behind(root)


def test_a_record_written_before_an_interrupt_is_judged_by_the_acceptance_check(
    tables, tmp_path, monkeypatch
):
    """Ctrl-C after the record is on disk: the note does not say the record is missing."""
    root = make_root(tmp_path, tables)
    from lgi.provenance import RunRecord

    real = RunRecord.finish

    def finish(self, runs_dir):
        real(self, runs_dir)
        raise KeyboardInterrupt()

    monkeypatch.setattr(RunRecord, "finish", finish)
    with pytest.raises(KeyboardInterrupt) as caught:
        do_run(root, monkeypatch)
    note = "".join(caught.value.__notes__)
    assert "did not finish" in note and "the acceptance check tells" in note
    monkeypatch.undo()
    root.run_record = next(root.runs.glob("*_u0067_sensitivity.json"))
    assert do_accept(root) == ([], [])


def test_the_command_does_not_start_python_when_the_new_folder_cannot_be_made(tmp_path):
    """The shell line of the addendum: a failed ``mktemp`` ends it before Python is started."""
    line = 'cache_dir=$(mktemp -d) && echo started "$cache_dir"'  # echo stands for Python
    failing = tmp_path / "bin"
    failing.mkdir()
    (failing / "mktemp").write_text("#!/bin/sh\necho 'mktemp: failed' >&2\nexit 1\n")
    (failing / "mktemp").chmod(0o755)
    path = os.environ.get("PATH", "/usr/bin:/bin")
    bad = subprocess.run(
        ["/bin/sh", "-c", line], env={"PATH": f"{failing}:{path}"}, capture_output=True, text=True
    )
    assert bad.returncode != 0 and "started" not in bad.stdout
    (tmp_path / "there").mkdir()
    good = subprocess.run(
        ["/bin/sh", "-c", line],
        env={"PATH": path, "TMPDIR": str(tmp_path / "there")},
        capture_output=True,
        text=True,
        check=True,
    )
    made = Path(good.stdout.strip().removeprefix("started "))
    assert made.is_dir() and not any(made.iterdir())
    # the form of r3, with the call inside the argument, starts the program all the same
    old = subprocess.run(
        ["/bin/sh", "-c", 'echo started "$(mktemp -d)"'],
        env={"PATH": f"{failing}:{path}"},
        capture_output=True,
        text=True,
    )
    assert old.stdout.strip() == "started"


def test_the_command_says_when_the_failures_are_about_the_check_itself(monkeypatch, capsys):
    """Failures about the check's own start or code are told apart from failures of the run."""
    cli = _cli()
    own = "acceptance: Python was not started as the addendum fixes"
    args = ["accept", "--pins", "pins.json", "--pins-sha256", "0" * 64]
    monkeypatch.setattr(u0067, "accept_run", lambda *a, **k: ([own], []))
    assert cli.main(args) == 1
    out = capsys.readouterr().out
    assert "not about the run" in out and "NOT ACCEPTED" in out
    monkeypatch.setattr(u0067, "accept_run", lambda *a, **k: ([own, "git_dirty"], []))
    assert cli.main(args) == 1
    assert "not about the run" not in capsys.readouterr().out
    monkeypatch.setattr(u0067, "accept_run", lambda *a, **k: ([], []))
    assert cli.main(args) == 0
    assert "not about the run" not in capsys.readouterr().out


def test_the_command_reports_a_consumed_run_for_an_interrupt_past_the_reservation(
    tables, tmp_path, monkeypatch, capsys
):
    """The run function and the command together, after the staging folder is kept."""
    root = make_root(tmp_path, tables)
    cli, args = _command_on(root, monkeypatch)
    monkeypatch.setattr(u0067, "start_run", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    assert cli.main(args) == 4
    err = capsys.readouterr().err
    assert "FAILED after the reservation: the one run is consumed" in err and "STOPPED" not in err
    assert left_behind(root) == [u0067.STAGING_NAME]
    assert cli.main(args) == 3  # a further invocation: check 7, and nothing more is consumed
    assert "STOPPED, no run consumed: check 7" in capsys.readouterr().err
    assert left_behind(root) == [u0067.STAGING_NAME]


def test_the_command_completes_a_run_on_a_synthetic_root(tables, tmp_path, monkeypatch, capsys):
    """The run function and the command together: a completed run, then a stop at check 7."""
    root = make_root(tmp_path, tables)
    cli, args = _command_on(root, monkeypatch)
    assert cli.main(args) == 0
    assert "completed: " in capsys.readouterr().out
    root.run_record = next(
        p for p in root.runs.iterdir() if p.name.endswith("_u0067_sensitivity.json")
    )
    assert do_accept(root) == ([], [])
    assert cli.main(args) == 3


def test_the_command_prints_the_verdict_of_the_acceptance_check(monkeypatch, capsys):
    """Exit code 0 only when accepted; every notice and failure is printed."""
    cli = _cli()
    seen = {}

    def accept(derived, pins, digest, **kwargs):
        seen.update(derived=derived, pins=pins, digest=digest, **kwargs)
        return seen["answer"]

    monkeypatch.setattr(cli.u0067, "accept_run", accept)
    args = ["accept", "--pins", "p.json", "--pins-sha256", "b" * 64, "--prior-record", "x.json"]
    seen["answer"] = ([], ["staging folder empty"])
    assert cli.main(args) == 0
    assert capsys.readouterr().out.splitlines() == ["notice: staging folder empty", "ACCEPTED"]
    assert (seen["derived"], seen["pins"], seen["digest"], seen["prior_records"]) == (
        cli.DERIVED_DIR,
        Path("p.json"),
        "b" * 64,
        ["x.json"],
    )
    seen["answer"] = (["run_status", "git_dirty"], [])
    assert cli.main(args) == 1
    assert capsys.readouterr().out.splitlines() == [
        "FAILURE: run_status",
        "FAILURE: git_dirty",
        "NOT ACCEPTED",
    ]


def _swap_output(root, name: str) -> None:
    """Help the tests: swap output."""
    path = root.derived / u0067.OUTPUT_NAME / name
    target = root.tmp / "elsewhere.tsv"
    path.rename(target)
    path.symlink_to(target)


def _second_own(root) -> None:
    """Help the tests: second own."""
    (root.runs / "20270101T000000Z_u0067_sensitivity.json").write_text(root.run_record.read_text())


def _retie(root, change) -> None:
    """Change the 1a record, and carry its new digest into the script's record."""
    _rewrite_record(root, change)
    digest = _sha(root.record_path.read_bytes())

    def carry(record):
        record["parameters"]["d7_record_sha256"] = digest
        record["inputs"][1]["sha256"] = digest

    _rewrite_own(root, carry)


REJECTIONS = {
    "no record": (lambda r: r.run_record.unlink(), "no u0067_sensitivity record"),
    "two records": (_second_own, "multiple u0067_sensitivity records"),
    "a second record that does not parse": (
        lambda r: (r.runs / "x_u0067_sensitivity.json").write_text("{"),
        "multiple u0067_sensitivity records",
    ),
    "record not JSON": (lambda r: r.run_record.write_text("{"), "record unreadable"),
    "record without a key": (
        lambda r: _rewrite_own(r, lambda x: x.pop("packages")),
        "record unreadable",
    ),
    "record of another script": (
        lambda r: _rewrite_own(r, lambda x: x.update(script="phase1_d7")),
        "record unreadable",
    ),
    "record is a link": (
        lambda r: (
            r.run_record.rename(r.tmp / "r.json"),
            r.run_record.symlink_to(r.tmp / "r.json"),
        ),
        "record unreadable",
    ),
    "record with no start time": (
        lambda r: _rewrite_own(r, lambda x: x.update(started_utc=None)),
        "record unreadable",
    ),
    "record with no packages": (
        lambda r: _rewrite_own(r, lambda x: x.update(packages=None)),
        "record unreadable",
    ),
    "the runs name is not a folder": (
        lambda r: (r.runs.rename(r.tmp / "runs_moved"), r.runs.write_text("a file")),
        "runs folder unreadable",
    ),
    "the commit changed during the run": (
        lambda r: _rewrite_own(r, lambda x: x["parameters"].update(preflight_commit=COMMIT)),
        "commit changed during the run",
    ),
    "the record names other earlier records": (
        lambda r: _rewrite_own(r, lambda x: x["parameters"].update(prior_records=["a.json"])),
        "prior_records of the record",
    ),
    "the record names another 1a record": (
        lambda r: _rewrite_own(r, lambda x: x["parameters"].update(d7_record="other.json")),
        "1a record name",
    ),
    "the 1a record is not complete": (
        lambda r: _retie(r, lambda x: x.update(packages=None)),
        "1a record unreadable",
    ),
    "the 1a record does not list an input": (
        lambda r: _retie(r, lambda x: _drop_input(x, "gene_groups.tsv")),
        "input digest: expr0c2/gene_groups.tsv",
    ),
    "the 1a record lists an input twice": (
        lambda r: _retie(r, lambda x: x["inputs"].append(dict(x["inputs"][0]))),
        "input digest: expr0c2/anchor_sets.tsv",
    ),
    "the pins entry is left out of the record": (
        lambda r: _rewrite_own(r, lambda x: x["inputs"].pop(0)),
        "input digest: pins",
    ),
    "the staging name is a dangling link": (
        lambda r: (r.derived / u0067.STAGING_NAME).symlink_to(r.tmp / "nowhere"),
        "staging name is not a folder",
    ),
    "the staging name is a link to an empty folder": (
        lambda r: (
            (r.tmp / "empty").mkdir(),
            (r.derived / u0067.STAGING_NAME).symlink_to(r.tmp / "empty"),
        ),
        "staging name is not a folder",
    ),
    "the output folder is a link to the moved folder": (
        lambda r: (
            (r.derived / u0067.OUTPUT_NAME).rename(r.tmp / "moved"),
            (r.derived / u0067.OUTPUT_NAME).symlink_to(r.tmp / "moved"),
        ),
        "output folder is not a folder",
    ),
    "the output name is a file": (
        lambda r: (
            (r.derived / u0067.OUTPUT_NAME).rename(r.tmp / "moved"),
            (r.derived / u0067.OUTPUT_NAME).write_text(""),
        ),
        "output folder is not a folder",
    ),
    "an empty staging folder beside a run that is not accepted": (
        lambda r: (
            (r.derived / u0067.STAGING_NAME).mkdir(),
            _rewrite_own(r, lambda x: x.update(git_dirty=True)),
        ),
        "staging folder left behind",
    ),
    "record with a time that is no date": (
        lambda r: _rewrite_own(r, lambda x: x.update(finished_utc="2026-99-99T99:99:99Z")),
        "record unreadable",
    ),
    "record with an empty python version": (
        lambda r: _rewrite_own(r, lambda x: x.update(python_version="")),
        "record unreadable",
    ),
    "record with an entry whose path holds a NUL": (
        lambda r: _rewrite_own(r, lambda x: x["inputs"][2].update(path="a\0b")),
        "record unreadable",
    ),
    "record with an entry whose path cannot be encoded": (
        lambda r: _rewrite_own(r, lambda x: x["inputs"][2].update(path="a\ud800b")),
        "record unreadable",
    ),
    "the check cannot read its own code": (
        lambda r: setattr(r, "accept_modules_error", PermissionError("no access")),
        "acceptance: the loaded modules cannot be read",
    ),
    "record whose outputs are a mapping": (
        lambda r: _rewrite_own(r, lambda x: x.update(outputs={})),
        "record unreadable",
    ),
    "the check's Python was not started as the addendum fixes": (
        lambda r: setattr(r, "stale", ["-B is missing"]),
        "acceptance: Python was not started as the addendum fixes",
    ),
    "the check's own code is not the pinned code": (
        lambda r: setattr(r, "accept_modules", {**r.pins["modules"], "src/lgi/u0067.py": "9" * 64}),
        "acceptance: the loaded modules are not the pinned ones",
    ),
    "the check loaded a module that is not pinned": (
        lambda r: setattr(
            r, "accept_modules", {**r.pins["modules"], "src/lgi/powersim.py": "9" * 64}
        ),
        "acceptance: the loaded modules are not the pinned ones",
    ),
    "git_dirty": (lambda r: _rewrite_own(r, lambda x: x.update(git_dirty=True)), "git_dirty"),
    "git_dirty unknown": (
        lambda r: _rewrite_own(r, lambda x: x.update(git_dirty=None)),
        "record unreadable",
    ),
    "run_status failed": (
        lambda r: _rewrite_own(r, lambda x: x["parameters"].update(run_status="failed")),
        "run_status",
    ),
    "run_status absent": (
        lambda r: _rewrite_own(r, lambda x: x["parameters"].pop("run_status")),
        "run_status",
    ),
    "pins file changed": (
        lambda r: r.pins_path.write_text(r.pins_path.read_text() + "\n"),
        "pins file digest",
    ),
    "pins file absent": (lambda r: r.pins_path.unlink(), "pins file unreadable"),
    "record carries another pins digest": (
        lambda r: _rewrite_own(r, lambda x: x["parameters"].update(pins_sha256="0" * 64)),
        "pins_sha256",
    ),
    "the script at the commit is not the pinned one": (
        lambda r: r.code.update({"scripts/u0067_sensitivity.py": b"other"}),
        "code at commit: scripts/u0067_sensitivity.py",
    ),
    "a module at the commit is not the pinned one": (
        lambda r: r.code.update({"src/lgi/u0067.py": b"other"}),
        "code at commit: src/lgi/u0067.py",
    ),
    "the record's commit is unknown": (
        lambda r: _rewrite_own(r, lambda x: x.update(git_commit="f" * 40)),
        "code at commit unreadable: src/lgi/u0067.py",
    ),
    "1a record changed": (
        lambda r: _rewrite_record(r, lambda x: x["parameters"].update(a=1)),
        "1a record digest",
    ),
    "1a record absent": (lambda r: r.record_path.unlink(), "0 phase1_d7 records"),
    "two 1a records": (lambda r: _second_record(r), "2 phase1_d7 records"),
    "an input left out of the record": (
        lambda r: _rewrite_own(r, lambda x: x["inputs"].pop(3)),
        "input paths",
    ),
    "an extra input in the record": (
        lambda r: _rewrite_own(
            r, lambda x: x["inputs"].append({"path": str(r.tmp / "other.tsv"), "sha256": "0" * 64})
        ),
        "input paths",
    ),
    "an input twice in the record": (
        lambda r: _rewrite_own(r, lambda x: x["inputs"].append(dict(x["inputs"][4]))),
        "inputs record count",
    ),
    "a shared input digest that is not 1a's": (
        lambda r: _rewrite_own(r, lambda x: x["inputs"][5].update(sha256="0" * 64)),
        "input digest: expr0c2/pseudobulk_cl_cole.tsv",
    ),
    "a d7_results digest that is not 1a's": (
        lambda r: _rewrite_own(r, lambda x: x["inputs"][7].update(sha256="0" * 64)),
        "input digest: phase1/d7_results.tsv",
    ),
    "the pins entry carries another digest": (
        lambda r: _rewrite_own(r, lambda x: x["inputs"][0].update(sha256="0" * 64)),
        "input digest: pins",
    ),
    "the 1a record entry carries another digest": (
        lambda r: _rewrite_own(r, lambda x: x["inputs"][1].update(sha256="0" * 64)),
        "input digest: 1a record",
    ),
    "an extra file in the output folder": (
        lambda r: (r.derived / u0067.OUTPUT_NAME / ".DS_Store").write_text(""),
        "output directory entries",
    ),
    "an output file is missing": (
        lambda r: (r.derived / u0067.OUTPUT_NAME / u0067.OUTPUT_FILES[1]).unlink(),
        "output directory entries",
    ),
    "the output folder is missing": (
        lambda r: (r.derived / u0067.OUTPUT_NAME).rename(r.tmp / "moved"),
        "output directory entries",
    ),
    "an output file changed": (
        lambda r: _append(r, f"{u0067.OUTPUT_NAME}/{u0067.OUTPUT_FILES[2]}"),
        f"output digest: {u0067.OUTPUT_FILES[2]}",
    ),
    "an output file is a link": (
        lambda r: _swap_output(r, u0067.OUTPUT_FILES[0]),
        f"not regular: {u0067.OUTPUT_FILES[0]}",
    ),
    "an output left out of the record": (
        lambda r: _rewrite_own(r, lambda x: x["outputs"].pop()),
        "outputs record count",
    ),
    "an output recorded under another path": (
        lambda r: _rewrite_own(r, lambda x: x["outputs"][0].update(path=str(r.tmp / "a.tsv"))),
        "output record paths",
    ),
    "the staging folder holds a file": (
        lambda r: (
            (r.derived / u0067.STAGING_NAME).mkdir(),
            (r.derived / u0067.STAGING_NAME / "x").write_text(""),
        ),
        "staging folder not empty",
    ),
}


@pytest.mark.parametrize("case", sorted(REJECTIONS))
def test_acceptance_names_each_way_a_run_is_not_accepted(done, case):
    """Check that acceptance names each way a run is not accepted."""
    change, failure = REJECTIONS[case]
    assert do_accept(done) == ([], [])
    change(done)
    failures, notices = do_accept(done)
    assert failure in failures and notices == []


def test_acceptance_compares_the_pins_with_the_approved_digest(done):
    """Check that acceptance compares the pins with the approved digest."""
    failures, _ = do_accept(done, approved="0" * 64)
    assert {"pins file digest", "pins_sha256", "input digest: pins"} <= set(failures)


def test_an_empty_staging_folder_beside_an_accepted_run_is_a_notice(done):
    """Check that an empty staging folder beside an accepted run is a notice."""
    (done.derived / u0067.STAGING_NAME).mkdir()
    assert do_accept(done) == ([], ["staging folder empty"])


def test_a_staging_folder_that_cannot_be_listed_is_a_failure(done, monkeypatch):
    """Check that acceptance names a staging folder it cannot read."""
    staging = done.derived / u0067.STAGING_NAME
    staging.mkdir()
    real = Path.iterdir

    def iterdir(self):
        if self == staging:
            raise PermissionError("no listing")
        return real(self)

    monkeypatch.setattr(Path, "iterdir", iterdir)
    assert do_accept(done) == (["staging folder unreadable"], [])


def test_after_a_failed_run_the_listed_records_are_kept_and_set_aside(
    tables, tmp_path, monkeypatch
):
    """Check that after a failed run the listed records are kept and set aside."""
    root = make_root(tmp_path, tables)

    def compute(payloads, digest):
        raise DataContractError("first attempt")

    with pytest.raises(DataContractError):
        do_run(root, monkeypatch, compute=compute)
    earlier = [p.name for p in root.runs.iterdir() if p.name.endswith("_u0067_sensitivity.json")]
    (root.runs / "20261224T000000Z_u0067_sensitivity.json").write_text("{}")  # a second one
    earlier = sorted([*earlier, "20261224T000000Z_u0067_sensitivity.json"])
    (root.derived / u0067.STAGING_NAME).rename(root.tmp / "archived-staging")
    # A record is named by its start time to the second: a rerun in the same second as the
    # earlier record could not write its own. The clock is moved for that reason.
    monkeypatch.setattr("lgi.provenance._utc_now", lambda: "2026-12-25T00:00:00Z")
    root.run_record = do_run(root, monkeypatch, prior_records=earlier[::-1])  # in another order
    assert json.loads(root.run_record.read_text())["parameters"]["prior_records"] == earlier
    assert do_accept(root, prior_records=earlier) == ([], [])
    assert do_accept(root, prior_records=earlier[::-1]) == ([], [])
    assert do_accept(root, prior_records=[*earlier, earlier[0]]) == (
        ["prior_records listed twice"],
        [],
    )
    failures, _ = do_accept(root)
    assert "multiple u0067_sensitivity records" in failures
    (root.runs / earlier[0]).unlink()
    failures, _ = do_accept(root, prior_records=earlier)
    assert "prior_records missing" in failures
    root.run_record.unlink()
    (root.runs / earlier[0]).write_text("{}")
    failures, _ = do_accept(root, prior_records=earlier)
    assert failures == ["no u0067_sensitivity record"]
