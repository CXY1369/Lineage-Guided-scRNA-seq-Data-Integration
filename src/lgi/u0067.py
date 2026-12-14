"""The sensitivity analysis of Phase 1a without the anchor window U0067.

Design ref: Phase 1 preregistration r13 §7 (the computation and the output tables) and the
U0067 amendment r10 §2.4 (the preflight checks 0-8, the reservation, the one run and the
acceptance check). The analysis decides nothing: it has no category of its own.

The module reads each input once, as bytes, compares the digest of those bytes with its
reference, and parses only those bytes. It never calls ``lgi.powersim._run_dataset``,
``r0_inverse``, ``decision_cell`` or ``category``, and it creates no random generator.
"""

from __future__ import annotations

import datetime
import hashlib
import io
import json
import math
import os
import re
import stat
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from lgi.b1 import SCALE_EPS, fit_b1, predict_b1
from lgi.endpoint import Z_CI, jackknife, r_raw, v_weights
from lgi.errors import DataContractError
from lgi.provenance import RunRecord, git_state, start_run
from lgi.tables import write_tsv

IDENTIFIER = "u0067_sensitivity"
D7_IDENTIFIER = "phase1_d7"
DRIVER_PATH = "scripts/phase1_d7.py"
STAGING_NAME = "u0067_sensitivity.partial"
OUTPUT_NAME = "u0067_sensitivity"
RUNS_NAME = "runs"
D7_RESULTS = "phase1/d7_results.tsv"
SHARED_INPUTS = (
    "expr0c2/anchor_sets.tsv",
    "expr0c2/gene_groups.tsv",
    "expr0c2/noise_ceiling.tsv",
    "expr0c2/pseudobulk_cl_cole.tsv",
    "expr0c2/pseudobulk_cl_large.tsv",
)
OUTPUT_FILES = (
    "u0067_sensitivity.tsv",
    "u0067_sensitivity_folds.tsv",
    "u0067_sensitivity_jackknife.tsv",
)

EXCLUDED_UNIT = "U0067"
EXCLUDED_STAGE = "51"
WINDOWS = (
    "U0033",
    "U0037",
    "U0108",
    "U0128",
    "U0264",
    "U0286",
    "U0325",
    "U0340",
    "U0353",
    "U0364",
)
COLE_CLUSTERS = ("13.2", "17.2", "22", "23", "24.2", "25", "27", "45", "48", "48.2", "51", "55")
LARGE_CLUSTERS = (
    "Murray_b01",
    "Murray_b02",
    "Murray_r17",
    "Waterston_300_minutes",
    "Waterston_400_minutes",
)
N_GENES = 819

RECORD_KEYS = frozenset(
    {
        "script",
        "git_commit",
        "git_dirty",
        "started_utc",
        "finished_utc",
        "python_version",
        "packages",
        "parameters",
        "inputs",
        "outputs",
    }
)
PINS_KEYS = frozenset({"identifier", "driver_sha256", "modules", "script_only_inputs"})
_DIGEST = re.compile(r"[0-9a-f]{64}")
_UTC = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")
_GROUP_COLUMNS = ("wbgene", "in_cl", "expressed_cl", "eval_reason", "group_cl")
_CEILING_COLUMNS = ("segment", "dataset", "anchor_set", "wbgene", "sigma")
_KEY_COLUMNS = ("unit_id", "stage_a", "stage_b", "replicate")
_D7_COLUMNS = (
    "segment",
    "method",
    "scheme",
    "deciding",
    "r_raw",
    "r0",
    "p_star",
    "out_of_range",
    "category",
    "reason",
)

GitShow = Callable[[str, str], bytes]


class PreflightStop(Exception):
    """A stop at preflight checks 0-8 or at the reservation: no run is consumed."""


class RunConsumed(Exception):
    """An ending that keeps the staging folder and writes no run record: the run is consumed."""


def is_digest(value: object) -> bool:
    """Return whether ``value`` is a lowercase sha256 hex digest."""
    return isinstance(value, str) and _DIGEST.fullmatch(value) is not None


def sha256_bytes(payload: bytes) -> str:
    """Return the sha256 hex digest of ``payload``."""
    return hashlib.sha256(payload).hexdigest()


def git_show(commit: str, path: str, *, project_root: Path) -> bytes:
    """Return the bytes of ``path`` at ``commit`` (``git show``), without a checkout."""
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise DataContractError(f"not a full commit id: {commit!r}")
    return subprocess.run(
        ["git", "show", f"{commit}:{path}"],
        cwd=project_root,
        capture_output=True,
        check=True,
    ).stdout


# ----------------------------------------------------------------------------------------
# Records and pins
# ----------------------------------------------------------------------------------------


def _usable_path(text: object) -> bool:
    """Return whether ``text`` can name a file: a non-empty text the system can encode."""
    if not isinstance(text, str) or not text or "\0" in text:
        return False
    try:
        os.fsencode(text)
    except ValueError:
        return False
    return True


def _what(error: BaseException) -> str:
    """Say in a few words what ``error`` is, for the line the operator reads."""
    if isinstance(error, KeyboardInterrupt):
        return "interrupted (Ctrl-C)"
    return f"{type(error).__name__}: {error}"


def _complete_record(record: object, script: str) -> bool:
    """Return whether ``record`` is a complete run record of ``script``, by its shape."""
    if not isinstance(record, dict) or record.keys() != RECORD_KEYS:
        return False
    if record["script"] != script or not isinstance(record["git_commit"], str):
        return False
    if type(record["git_dirty"]) is not bool or not isinstance(record["parameters"], dict):
        return False
    for key in ("started_utc", "finished_utc"):
        if not (isinstance(record[key], str) and _UTC.fullmatch(record[key])):
            return False
        try:
            datetime.datetime.strptime(record[key], "%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            return False
    if not (isinstance(record["python_version"], str) and record["python_version"]):
        return False
    if not isinstance(record["packages"], dict):
        return False
    for section in ("inputs", "outputs"):
        entries = record[section]
        if not isinstance(entries, list):
            return False
        for entry in entries:
            if not (
                isinstance(entry, dict)
                and _usable_path(entry.get("path"))
                and is_digest(entry.get("sha256"))
            ):
                return False
    return True


def _read_regular(path: Path) -> bytes:
    """Read one regular file (never a link, a folder or a pipe) as bytes."""
    if not stat.S_ISREG(os.lstat(path).st_mode):
        raise DataContractError(f"{path}: not a regular file")
    return path.read_bytes()


def parse_pins(payload: bytes) -> dict:
    """Parse the pins file: the identifier, the driver hash and the module hashes."""
    try:
        pins = json.loads(payload.decode("utf-8"))
    except (ValueError, RecursionError) as error:
        raise DataContractError("the pins file is not valid JSON") from error
    if not isinstance(pins, dict) or pins.keys() != PINS_KEYS:
        raise DataContractError("the pins file does not have exactly the expected keys")
    modules = pins["modules"]
    if (
        pins["identifier"] != IDENTIFIER
        or not is_digest(pins["driver_sha256"])
        or not isinstance(modules, dict)
        or not modules
        or not all(isinstance(key, str) and is_digest(value) for key, value in modules.items())
        or pins["script_only_inputs"] != {}
    ):
        raise DataContractError("the pins file has an unexpected value")
    return pins


def _candidates(runs_dir: Path, identifier: str) -> list[str]:
    """Return the names under ``runs_dir`` that end in ``_<identifier>.json``, sorted."""
    try:
        names = [entry.name for entry in runs_dir.iterdir()]
    except FileNotFoundError:
        return []
    return sorted(name for name in names if name.endswith(f"_{identifier}.json"))


def read_d7_record(runs_dir: Path) -> tuple[Path, bytes, dict]:
    """Return the one Phase 1a run record (check 1): its path, its bytes and its content."""
    names = _candidates(runs_dir, D7_IDENTIFIER)
    parsed: list[tuple[Path, bytes, dict]] = []
    for name in names:
        path = runs_dir / name
        try:
            payload = _read_regular(path)
            record = json.loads(payload.decode("utf-8"))
        except (OSError, ValueError, RecursionError, DataContractError) as error:
            raise PreflightStop(f"check 1: {name} cannot be read as a run record") from error
        if not _complete_record(record, D7_IDENTIFIER):
            raise PreflightStop(f"check 1: {name} is not a complete {D7_IDENTIFIER} record")
        parsed.append((path, payload, record))
    if len(parsed) != 1:
        raise PreflightStop(f"check 1: {len(parsed)} {D7_IDENTIFIER} run records, expected 1")
    return parsed[0]


def _resolved_entries(entries: Sequence[Mapping[str, str]], project_root: Path) -> dict:
    """Map each recorded path, resolved, to its digests (a list, so repeats are seen)."""
    found: dict[Path, list[str]] = {}
    for entry in entries:
        path = Path(entry["path"])
        resolved = (path if path.is_absolute() else project_root / path).resolve()
        found.setdefault(resolved, []).append(entry["sha256"])
    return found


def _loaded_files(project_root: Path) -> list[tuple[str, Path, str]]:
    """List the loaded modules under ``src/lgi`` or ``scripts``: name, file, relative path."""
    roots = [(project_root / "src" / "lgi").resolve(), (project_root / "scripts").resolve()]
    found: list[tuple[str, Path, str]] = []
    for module_name, module in list(sys.modules.items()):
        name = getattr(module, "__file__", None)
        if not name:
            continue
        path = Path(name).resolve()
        if any(root == path.parent or root in path.parents for root in roots):
            found.append((module_name, path, path.relative_to(project_root.resolve()).as_posix()))
    return found


def loaded_project_modules(project_root: Path) -> dict[str, str]:
    """Return the sha256 of every loaded module file under ``src/lgi`` or ``scripts``."""
    return {
        relative: sha256_bytes(path.read_bytes())
        for _, path, relative in _loaded_files(project_root)
    }


def interpreter_problems() -> list[str]:
    """Return what differs from the start the addendum fixes; an empty list is a right start.

    Python runs the compiled copy kept for a source file when the time and size recorded
    in the copy match the source, whatever the source holds, and it would do so before
    any check of this module could run. So the command starts Python with
    ``-X pycache_prefix`` set to a new, empty folder: Python then looks for those copies
    only there, finds none and compiles each source file it imports. ``-B`` keeps it from
    writing any, and ``-E`` keeps the ``PYTHON*`` variables of the shell out. This is
    about the copies kept for source files; that each project module is a source file
    with the pinned bytes is what check 4 compares.
    """
    problems: list[str] = []
    if not sys.dont_write_bytecode:
        problems.append("-B is missing")
    if not sys.flags.ignore_environment:
        problems.append("-E is missing")
    if sys.flags.optimize:
        problems.append("an optimization option is set")
    if sys.warnoptions:
        problems.append("a -W option is set")
    prefix = sys.pycache_prefix
    if prefix is None:
        problems.append("-X pycache_prefix is missing")
    else:
        try:
            if not stat.S_ISDIR(os.lstat(prefix).st_mode) or any(Path(prefix).iterdir()):
                problems.append("the pycache_prefix folder is not an empty folder")
        except OSError:
            problems.append("the pycache_prefix folder cannot be read")
    return problems


# ----------------------------------------------------------------------------------------
# Preflight (checks 0-8) and the reservation
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Verified:
    """What preflight verified: the bytes that the run then uses, and their digests."""

    pins: dict
    pins_path: Path
    pins_sha256: str
    head: str
    d7_record_path: Path
    d7_record_sha256: str
    payloads: dict[str, bytes]
    digests: dict[str, str]


def preflight(
    derived_dir: Path,
    pins_path: Path,
    pins_sha256: str,
    *,
    project_root: Path,
    prior_records: Sequence[str] = (),
    show: GitShow | None = None,
    state: Callable[[], tuple[str | None, bool | None]] = git_state,
    modules: Callable[[Path], dict[str, str]] = loaded_project_modules,
    interpreter: Callable[[], list[str]] = interpreter_problems,
) -> Verified:
    """Run preflight checks 0-8 of the U0067 amendment §2.4, in order, before any fit.

    A failure raises :class:`PreflightStop`; nothing is written and no run is consumed.
    The bytes of the shared inputs and of ``d7_results.tsv`` are read here, once, and only
    bytes whose digest equals the one in the Phase 1a record are returned.
    """
    show = show or (lambda commit, path: git_show(commit, path, project_root=project_root))
    runs_dir = derived_dir / RUNS_NAME
    # 0: the pins file has the digest supplied at start.
    if not is_digest(pins_sha256):
        raise PreflightStop("check 0: the supplied pins digest is not a sha256")
    try:
        pins_payload = _read_regular(pins_path)
    except (OSError, DataContractError) as error:
        raise PreflightStop("check 0: the pins file cannot be read") from error
    if sha256_bytes(pins_payload) != pins_sha256:
        raise PreflightStop("check 0: the pins file does not have the supplied digest")
    try:
        pins = parse_pins(pins_payload)
    except DataContractError as error:
        raise PreflightStop(f"check 0: {error}") from error
    # 1: exactly one Phase 1a run record.
    record_path, record_payload, record = read_d7_record(runs_dir)
    # 2: that record is clean, and the driver at its commit is the pinned driver.
    if record["git_dirty"] is not False:
        raise PreflightStop("check 2: the Phase 1a record does not show git_dirty false")
    try:
        driver = show(record["git_commit"], DRIVER_PATH)
    except (OSError, subprocess.SubprocessError, DataContractError) as error:
        raise PreflightStop("check 2: the driver cannot be read at the record's commit") from error
    if sha256_bytes(driver) != pins["driver_sha256"]:
        raise PreflightStop("check 2: the driver at the record's commit is not the pinned one")
    # 3: a clean, committed tree.
    head, dirty = state()
    if head is None or dirty is not False:
        raise PreflightStop("check 3: the tree is not clean and committed")
    # 4: the project modules actually loaded are exactly the pinned ones.
    loaded = modules(project_root)
    if loaded != pins["modules"]:
        differing = sorted(
            name
            for name in loaded.keys() | pins["modules"].keys()
            if loaded.get(name) != pins["modules"].get(name)
        )
        raise PreflightStop(f"check 4: loaded project modules differ from the pins: {differing}")
    if DRIVER_PATH in loaded and loaded[DRIVER_PATH] != pins["driver_sha256"]:
        raise PreflightStop("check 4: the imported driver is not the pinned driver")
    if problems := interpreter():
        raise PreflightStop(f"check 4: Python was not started as the addendum fixes: {problems}")
    # 5: every input shared with 1a, and d7_results.tsv, has the digest in 1a's record.
    recorded_inputs = _resolved_entries(record["inputs"], project_root)
    recorded_outputs = _resolved_entries(record["outputs"], project_root)
    payloads: dict[str, bytes] = {}
    digests: dict[str, str] = {}
    for name in (*SHARED_INPUTS, D7_RESULTS):
        path = derived_dir / name
        listed = (recorded_outputs if name == D7_RESULTS else recorded_inputs).get(path.resolve())
        if listed is None or len(listed) != 1:
            raise PreflightStop(f"check 5: the Phase 1a record does not list {name} exactly once")
        try:
            payload = _read_regular(path)
        except (OSError, DataContractError) as error:
            raise PreflightStop(f"check 5: {name} cannot be read") from error
        digest = sha256_bytes(payload)
        if digest != listed[0]:
            raise PreflightStop(f"check 5: {name} does not have the digest in the 1a record")
        payloads[name], digests[name] = payload, digest
    # 6: there is no fixed input that only the script reads (parse_pins requires none).
    # 7: neither the staging folder nor the output folder exists.
    for name in (STAGING_NAME, OUTPUT_NAME):
        if os.path.lexists(derived_dir / name):
            raise PreflightStop(f"check 7: {name} exists")
    # 8: no run record of this script, beside those a dated decision lists.
    check_no_own_record(runs_dir, prior_records)
    return Verified(
        pins,
        pins_path,
        pins_sha256,
        head,
        record_path,
        sha256_bytes(record_payload),
        payloads,
        digests,
    )


def check_no_own_record(runs_dir: Path, prior_records: Sequence[str]) -> None:
    """Check 8: no ``*_u0067_sensitivity.json`` exists beside the listed earlier ones."""
    names = set(_candidates(runs_dir, IDENTIFIER))
    prior = set(prior_records)
    if len(prior) != len(prior_records):
        raise PreflightStop("check 8: an earlier record is listed twice")
    if prior - names:
        raise PreflightStop(f"check 8: a listed earlier record is absent: {sorted(prior - names)}")
    if names - prior:
        raise PreflightStop(f"check 8: a run record of this script exists: {sorted(names - prior)}")


def reserve(derived_dir: Path, prior_records: Sequence[str] = ()) -> Path:
    """Reserve the one run: create the staging folder exclusively, then check again.

    A failure here, an interrupt included, removes the staging folder this invocation
    made, writes no record, consumes no run and is raised as a :class:`PreflightStop`. If
    the folder cannot be removed, :class:`RunConsumed` is raised: the folder stays, there
    is no record, and the run is consumed.
    """
    staging = derived_dir / STAGING_NAME
    try:
        staging.mkdir(exist_ok=False)
    except OSError as error:
        raise PreflightStop("reservation: the staging folder cannot be created") from error
    try:
        if os.path.lexists(derived_dir / OUTPUT_NAME):
            raise PreflightStop("reservation: the output folder exists")
        check_no_own_record(derived_dir / RUNS_NAME, prior_records)
    except BaseException as error:
        try:
            staging.rmdir()
        except FileNotFoundError:
            pass
        except OSError as left:
            raise RunConsumed(
                f"the reservation failed ({type(error).__name__}: {error}) and the staging "
                f"folder could not be removed ({left}); the run is consumed, with no record"
            ) from error
        if isinstance(error, PreflightStop):
            raise
        raise PreflightStop(
            f"reservation: {_what(error)}; the staging folder was removed"
        ) from error
    return staging


# ----------------------------------------------------------------------------------------
# The computation (preregistration §7.3)
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Design:
    """The parsed inputs of the reduced fit, aligned on one gene order."""

    units: tuple[str, ...]
    stages: tuple[str, ...]
    source: tuple[np.ndarray, ...]
    target: tuple[np.ndarray, ...]
    source_labels: tuple[tuple[str, ...], ...]
    target_labels: tuple[tuple[str, ...], ...]
    sigma_source: np.ndarray
    sigma_target: np.ndarray
    estimation_mask: np.ndarray
    evaluation_mask: np.ndarray


@dataclass(frozen=True)
class Ratio:
    """R_raw over the folds of one data set, with the per-fold sums."""

    value: float
    sum_d2: float
    sum_v: float
    fold_d2: tuple[float, ...]
    fold_v: tuple[float, ...]
    n_terms: int


def _table(payload: bytes, name: str, **kwargs: object) -> pd.DataFrame:
    """Parse one TSV from verified bytes, with literal empty strings."""
    try:
        return pd.read_csv(io.BytesIO(payload), sep="\t", keep_default_na=False, **kwargs)
    except (ValueError, pd.errors.ParserError) as error:
        raise DataContractError(f"{name} cannot be parsed") from error


def _true(values: pd.Series) -> pd.Series:
    """Read serialized booleans as the driver does (``true`` in any case)."""
    return values.map(lambda value: str(value).lower() == "true")


def _floats(values: pd.DataFrame | pd.Series, name: str) -> np.ndarray:
    """Return the values as finite floats; an empty, unreadable or non-finite cell raises."""
    try:
        result = values.to_numpy(float)
    except (TypeError, ValueError) as error:
        raise DataContractError(f"{name}: a value is not a number") from error
    if not np.isfinite(result).all():
        raise DataContractError(f"{name}: a value is missing or not finite")
    return result


def _window(frame: pd.DataFrame, unit: str, stage: str) -> pd.DataFrame:
    """Select one window's pseudobulk rows by its full key, as the driver does."""
    return frame.loc[
        frame["unit_id"].eq(unit) & frame["stage_a"].eq(stage) & frame["stage_b"].eq("")
    ]


def build_design(payloads: Mapping[str, bytes], *, excluded: str | None = EXCLUDED_UNIT) -> Design:
    """Parse the five frozen ``cl`` inputs and align them as the driver's ``cl`` path does.

    ``excluded`` is U0067 in the analysis. ``None`` keeps all 11 windows; the tests use it
    to compare this code with the driver's own leave-one-anchor-out terms.
    """
    anchors = _table(payloads[SHARED_INPUTS[0]], "anchor_sets.tsv", dtype=str)
    groups = _table(
        payloads[SHARED_INPUTS[1]], "gene_groups.tsv", dtype=str, usecols=list(_GROUP_COLUMNS)
    )
    ceiling = _table(
        payloads[SHARED_INPUTS[2]],
        "noise_ceiling.tsv",
        usecols=list(_CEILING_COLUMNS),
        dtype={column: str for column in _CEILING_COLUMNS[:4]},
    )
    key_dtype = {column: str for column in _KEY_COLUMNS}
    source = _table(payloads[SHARED_INPUTS[3]], "pseudobulk_cl_cole.tsv", dtype=key_dtype)
    target = _table(payloads[SHARED_INPUTS[4]], "pseudobulk_cl_large.tsv", dtype=key_dtype)
    for name, frame, columns in (
        (
            "anchor_sets.tsv",
            anchors,
            ("segment", "unit_id", "stage_a", "stage_b", "in_cl_candidate"),
        ),
        ("pseudobulk_cl_cole.tsv", source, _KEY_COLUMNS),
        ("pseudobulk_cl_large.tsv", target, _KEY_COLUMNS),
    ):
        if missing := sorted(set(columns) - set(frame.columns)):
            raise DataContractError(f"{name} is missing columns {missing}")

    rows = anchors.loc[anchors["segment"].eq("cl") & _true(anchors["in_cl_candidate"])]
    keys = list(zip(rows["unit_id"], rows["stage_a"], rows["stage_b"], strict=True))
    units = [unit for unit, _, _ in keys]
    if sorted(units) != sorted((*WINDOWS, EXCLUDED_UNIT)) or any(stage_b for _, _, stage_b in keys):
        raise DataContractError("the cl candidate anchors are not the 11 expected windows")
    if dict(zip(units, rows["stage_a"], strict=True))[EXCLUDED_UNIT] != EXCLUDED_STAGE:
        raise DataContractError("U0067 is not at stage 51")
    kept = [(unit, stage) for unit, stage, _ in keys if unit != excluded]

    if groups["wbgene"].duplicated().any():
        raise DataContractError("gene_groups.tsv repeats a gene")
    genes = [
        gene
        for gene in groups.loc[_true(groups["in_cl"]), "wbgene"]
        if gene in source.columns and gene in target.columns
    ]
    if not genes:
        raise DataContractError("no common cl genes")
    index = groups.set_index("wbgene").reindex(genes)
    estimation_mask = index["group_cl"].eq("estimation").to_numpy()
    evaluation_mask = (
        index["eval_reason"].str.contains("held_out") & _true(index["expressed_cl"])
    ).to_numpy()

    def side(frame: pd.DataFrame, name: str) -> tuple[list[np.ndarray], list[tuple[str, ...]]]:
        arrays: list[np.ndarray] = []
        labels: list[tuple[str, ...]] = []
        for unit, stage in kept:
            selected = _window(frame, unit, stage)
            if selected.empty:
                raise DataContractError(f"{name} has no rows for window {unit}")
            if selected["replicate"].duplicated().any():
                raise DataContractError(f"{name} repeats a replicate of window {unit}")
            values = _floats(selected[genes], f"{name}, window {unit}")
            arrays.append(values)
            labels.append(tuple(selected["replicate"]))
        return arrays, labels

    source_arrays, source_labels = side(source, "pseudobulk_cl_cole.tsv")
    target_arrays, target_labels = side(target, "pseudobulk_cl_large.tsv")

    def sigma(dataset: str) -> np.ndarray:
        selected = ceiling.loc[
            ceiling["segment"].eq("cl")
            & ceiling["dataset"].eq(dataset)
            & ceiling["anchor_set"].eq("candidate")
            & ceiling["wbgene"].isin(genes)
        ]
        if selected["wbgene"].duplicated().any():
            raise DataContractError(f"noise_ceiling.tsv repeats a {dataset} gene")
        return _floats(
            selected.set_index("wbgene").reindex(genes)["sigma"], f"the frozen {dataset} sigma"
        )

    return Design(
        tuple(unit for unit, _ in kept),
        tuple(stage for _, stage in kept),
        tuple(source_arrays),
        tuple(target_arrays),
        tuple(source_labels),
        tuple(target_labels),
        sigma("cole"),
        sigma("large"),
        estimation_mask,
        evaluation_mask,
    )


def check_reduced_design(design: Design) -> None:
    """Check the fixed roster of the analysis: 10 windows, 819 genes, 12 + 5 replicates."""
    if design.units != tuple(unit for unit in design.units if unit in WINDOWS) or sorted(
        design.units
    ) != sorted(WINDOWS):
        raise DataContractError("the reduced design does not hold exactly the 10 windows")
    if int(design.evaluation_mask.sum()) != N_GENES:
        raise DataContractError(
            f"{int(design.evaluation_mask.sum())} held-out cl genes, expected {N_GENES}"
        )
    for labels, expected, name in (
        (design.source_labels, COLE_CLUSTERS, "Cole"),
        (design.target_labels, LARGE_CLUSTERS, "Large"),
    ):
        found = sorted({label for row in labels for label in row})
        if found != sorted(expected):
            raise DataContractError(f"the {name} replicates are not the expected ones: {found}")


def ratio(
    design: Design,
    source: Sequence[np.ndarray] | None = None,
    target: Sequence[np.ndarray] | None = None,
) -> Ratio:
    """Return R_raw over the leave-one-window-out folds of B1 (preregistration §7.3).

    ``source`` and ``target`` replace the design's replicate arrays after a deletion. A
    non-finite tested term or a sum of V that is not positive raises (``r_raw``); so does
    an empty set of tested terms.
    """
    source = design.source if source is None else source
    target = design.target if target is None else target
    mask = design.evaluation_mask
    x = np.asarray([array.mean(axis=0) for array in source])
    z = np.asarray([array.mean(axis=0) for array in target])
    n_s = np.asarray([array.shape[0] for array in source], dtype=float)
    n_t = np.asarray([array.shape[0] for array in target], dtype=float)
    errors: list[np.ndarray] = []
    variances: list[np.ndarray] = []
    for test in range(len(design.units)):
        train = [position for position in range(len(design.units)) if position != test]
        fit = fit_b1(
            x[train],
            z[train],
            design.estimation_mask,
            design.sigma_source,
            design.sigma_target,
            n_s[train],
            n_t[train],
            scale_eps=SCALE_EPS,
        )
        prediction = predict_b1(fit, x[[test]])
        variance = v_weights(
            design.sigma_target[mask],
            design.sigma_source[mask],
            n_t[[test], None],
            n_s[[test], None],
            np.exp(2.0 * fit.ell_star)[mask],
        )
        errors.append((z[[test]] - prediction)[:, mask].reshape(-1))
        variances.append(np.asarray(variance, dtype=float).reshape(-1))
    pooled_errors = np.concatenate(errors)
    pooled_variances = np.concatenate(variances)
    if pooled_errors.size == 0:
        raise DataContractError("no tested term")
    value = r_raw(pooled_errors, pooled_variances)
    return Ratio(
        value,
        float(np.sum(pooled_errors**2)),
        float(np.sum(pooled_variances)),
        tuple(float(np.sum(values**2)) for values in errors),
        tuple(float(np.sum(values)) for values in variances),
        int(pooled_errors.size),
    )


def delete_replicate(design: Design, side: str, label: str) -> tuple[np.ndarray, ...]:
    """Return one side's replicate arrays without ``label``, in every window it is in."""
    arrays = design.source if side == "source" else design.target
    labels = design.source_labels if side == "source" else design.target_labels
    kept = tuple(
        array[np.asarray([value != label for value in row], dtype=bool)]
        for array, row in zip(arrays, labels, strict=True)
    )
    if any(array.shape[0] == 0 for array in kept):
        raise DataContractError(f"deleting replicate {label!r} empties a window")
    return kept


def _text(value: float) -> str:
    """Write a float so that it reads back exactly; a non-finite value is ``nan``."""
    return repr(float(value)) if math.isfinite(value) else "nan"


def _primary_row(payload: bytes) -> dict[str, str]:
    """Return 1a's deciding ``cl`` row (B1, LOAO) of ``d7_results.tsv``, as text cells."""
    frame = _table(payload, "d7_results.tsv", dtype=str)
    if missing := sorted(set(_D7_COLUMNS) - set(frame.columns)):
        raise DataContractError(f"d7_results.tsv is missing columns {missing}")
    rows = frame.loc[
        frame["segment"].eq("cl")
        & frame["method"].eq("B1")
        & frame["scheme"].eq("LOAO")
        & _true(frame["deciding"])
    ]
    if len(rows) != 1:
        raise DataContractError(f"d7_results.tsv has {len(rows)} deciding cl rows, expected 1")
    return {column: str(rows.iloc[0][column]) for column in _D7_COLUMNS}


def _number(text: str) -> float:
    """Read a table cell as a float; an empty or unreadable cell is NaN."""
    try:
        return float(text)
    except ValueError:
        return float("nan")


def analyze(payloads: Mapping[str, bytes], d7_results_sha256: str) -> dict[str, list[dict]]:
    """Compute the three output tables of preregistration §7.4 from verified bytes."""
    primary = _primary_row(payloads[D7_RESULTS])
    design = build_design(payloads)
    check_reduced_design(design)
    full = ratio(design)
    if not math.isfinite(full.value):
        raise DataContractError("the full-fit R_raw(10) is not finite")
    if full.n_terms != len(WINDOWS) * N_GENES:
        raise DataContractError(f"{full.n_terms} tested terms, expected {len(WINDOWS) * N_GENES}")

    deletions: dict[str, Ratio] = {}
    for label in COLE_CLUSTERS:
        deletions[label] = ratio(design, source=delete_replicate(design, "source", label))
    for label in LARGE_CLUSTERS:
        if label in deletions:
            raise DataContractError(f"replicate label {label!r} is on both sides")
        deletions[label] = ratio(design, target=delete_replicate(design, "target", label))
    result = jackknife(
        full.value,
        {label: item.value for label, item in deletions.items()},
        COLE_CLUSTERS,
        LARGE_CLUSTERS,
        z=Z_CI,
    )
    computed = math.isfinite(result.se)

    r0 = _number(primary["r0"])
    if primary["category"] == "held_for_author":
        omitted = "held_for_author"
    elif not (math.isfinite(r0) and r0 > 0):
        omitted = "r0_not_finite_positive"
    elif primary["out_of_range"].lower() != "false":
        omitted = "out_of_range"
    else:
        omitted = ""
    shown = omitted == ""
    for name in ("category", "reason", "p_star"):
        if re.search(r"[\t\r\n]", primary[name]):
            raise DataContractError(f"the primary {name} holds a tab or a line break")

    summary = {
        "segment": "cl",
        "method": "B1",
        "scheme": "LOAO",
        "excluded_unit_id": EXCLUDED_UNIT,
        "excluded_stage": EXCLUDED_STAGE,
        "n_windows": str(len(design.units)),
        "n_folds": str(len(design.units)),
        "n_train": str(len(design.units) - 1),
        "n_genes": str(int(design.evaluation_mask.sum())),
        "n_terms": str(full.n_terms),
        "sum_d2": _text(full.sum_d2),
        "sum_v": _text(full.sum_v),
        "r_raw_10": _text(full.value),
        "n_deletions": str(len(deletions)),
        "se_jk": _text(result.se) if computed else "",
        "r_raw_10_lo": _text(result.lo) if computed else "",
        "r_raw_10_hi": _text(result.hi) if computed else "",
        "interval_status": "computed" if computed else "not_computed",
        "interval_reason": "" if computed else "non_finite_deletion",
        "primary_r_raw": primary["r_raw"]
        if math.isfinite(_number(primary["r_raw"]))
        else "unavailable",
        "primary_category": primary["category"],
        "primary_reason": primary["reason"],
        "scaled_shown": "true" if shown else "false",
        "scaled_omitted_reason": omitted,
        "primary_p_star": primary["p_star"],
        "primary_r0": primary["r0"] if shown else "",
        "scaled": _text(full.value / r0) if shown else "",
        "scaled_lo": _text(result.lo / r0) if shown and computed else "",
        "scaled_hi": _text(result.hi / r0) if shown and computed else "",
        "d7_results_sha256": d7_results_sha256,
    }
    folds = [
        {
            "fold": unit,
            "stage": stage,
            "n_train": str(len(design.units) - 1),
            "n_source": str(design.source[position].shape[0]),
            "n_target": str(design.target[position].shape[0]),
            "n_genes": str(int(design.evaluation_mask.sum())),
            "sum_d2": _text(full.fold_d2[position]),
            "sum_v": _text(full.fold_v[position]),
        }
        for position, (unit, stage) in enumerate(zip(design.units, design.stages, strict=True))
    ]
    jackknife_rows = [
        {
            "dataset": dataset,
            "replicate": label,
            "sum_d2": _text(deletions[label].sum_d2),
            "sum_v": _text(deletions[label].sum_v),
            "r_raw_10_deleted": _text(deletions[label].value),
        }
        for dataset, labels in (("cole", COLE_CLUSTERS), ("large", LARGE_CLUSTERS))
        for label in sorted(labels)
    ]
    return {
        OUTPUT_FILES[0]: [summary],
        OUTPUT_FILES[1]: sorted(folds, key=lambda row: row["fold"]),
        OUTPUT_FILES[2]: jackknife_rows,
    }


def write_table(rows: Sequence[Mapping[str, str]], path: Path) -> str:
    """Write text rows with the project's table writer; return the sha256 of the file.

    Every cell is text already (floats as ``repr``), so the writer changes no value. A
    cell with a tab or a line break is refused.
    """
    columns = list(rows[0])
    for row in rows:
        if list(row) != columns or any(
            not isinstance(row[column], str) or re.search(r"[\t\r\n]", row[column])
            for column in columns
        ):
            raise DataContractError("an output row does not fit the table")
    frame = pd.DataFrame([[row[column] for column in columns] for row in rows], columns=columns)
    write_tsv(frame.astype(str), path)
    return sha256_bytes(_read_regular(path))


# ----------------------------------------------------------------------------------------
# The one run
# ----------------------------------------------------------------------------------------


def run(
    derived_dir: Path,
    pins_path: Path,
    pins_sha256: str,
    *,
    project_root: Path,
    prior_records: Sequence[str] = (),
    show: GitShow | None = None,
    state: Callable[[], tuple[str | None, bool | None]] = git_state,
    modules: Callable[[Path], dict[str, str]] = loaded_project_modules,
    interpreter: Callable[[], list[str]] = interpreter_problems,
    compute: Callable[[Mapping[str, bytes], str], dict[str, list[dict]]] = analyze,
) -> Path:
    """Run preflight, reserve the one run, compute, publish and write the run record.

    A :class:`PreflightStop` leaves nothing behind and consumes no run; an interrupt or an
    unforeseen error before the reservation is raised as one. After the
    reservation the run is consumed, and a run record is written with ``run_status``
    ``completed`` or ``failed``, unless the record itself cannot be started or written:
    then the staging folder (or, after publication, the output folder) is left with no
    record, which the acceptance check refuses.
    """
    try:
        verified = preflight(
            derived_dir,
            pins_path,
            pins_sha256,
            project_root=project_root,
            prior_records=prior_records,
            show=show,
            state=state,
            modules=modules,
            interpreter=interpreter,
        )
    except PreflightStop:
        raise
    except BaseException as error:
        if isinstance(error, KeyboardInterrupt):
            raise PreflightStop("interrupted (Ctrl-C) before the reservation") from error
        raise PreflightStop(
            f"unexpected error before the reservation: {type(error).__name__}: {error}"
        ) from error
    try:
        staging = reserve(derived_dir, prior_records)
    except (PreflightStop, RunConsumed):
        raise
    except BaseException as error:
        # An interrupt while the folder was being made or removed: what is on disk decides,
        # and only a look that answers "not there" counts as nothing left.
        try:
            os.lstat(derived_dir / STAGING_NAME)
        except FileNotFoundError:
            left = "no"
        except OSError as look:
            left = f"unknown ({type(look).__name__}: {look})"
        else:
            left = "yes"
        if left == "no":
            raise PreflightStop(
                f"reservation: {_what(error)}; no staging folder is left"
            ) from error
        if left == "yes":
            raise RunConsumed(
                f"the reservation ended early ({_what(error)}) and a staging folder is "
                "there; the run is consumed, with no record"
            ) from error
        raise RunConsumed(
            f"the reservation ended early ({_what(error)}) and whether a staging folder is "
            f"left cannot be told: {left}; the run is counted as consumed, with no record"
        ) from error
    final = derived_dir / OUTPUT_NAME
    record: RunRecord | None = None
    failure: BaseException | None = None
    try:
        record = start_run(
            IDENTIFIER,
            {
                "pins_sha256": pins_sha256,
                "preflight_commit": verified.head,
                "d7_record": verified.d7_record_path.name,
                "d7_record_sha256": verified.d7_record_sha256,
                "prior_records": sorted(prior_records),
                "values_read": True,
                "Z_CI": Z_CI,
                "SCALE_EPS": SCALE_EPS,
            },
        )
        record.add_input(verified.pins_path, verified.pins_sha256)
        record.add_input(verified.d7_record_path, verified.d7_record_sha256)
        for name in (*SHARED_INPUTS, D7_RESULTS):
            record.add_input(derived_dir / name, verified.digests[name])
        tables = compute(verified.payloads, verified.digests[D7_RESULTS])
        if tuple(tables) != OUTPUT_FILES:
            raise DataContractError("the computation did not return the three planned tables")
        for name in OUTPUT_FILES:
            record.add_output(final / name, write_table(tables[name], staging / name))
        if os.path.lexists(final):
            raise DataContractError("the output folder appeared during the run")
        record.parameters["run_status"] = "completed"
        staging.rename(final)
    except BaseException as error:
        failure = error
        if isinstance(error, PreflightStop):
            # Past the reservation nothing is a stop that consumes no run.
            failure = RunConsumed(f"after the reservation: {error}")
            failure.__cause__ = error
        if record is not None:
            record.outputs.clear()
            record.parameters["run_status"] = "failed"
            record.parameters["diagnostic"] = f"{type(error).__name__}: {error}"
    if record is None:
        assert failure is not None
        failure.add_note("no run record: the record could not be started")
        raise failure
    try:
        path = record.finish(derived_dir / RUNS_NAME)
    except BaseException as record_error:
        if failure is None:
            note = (
                "the tables are published, but the writing of the run record did not finish: "
                "the record may be missing, incomplete or whole; the acceptance check tells"
            )
            if isinstance(record_error, PreflightStop):
                # Past the reservation nothing is a stop that consumes no run.
                late = RunConsumed(f"after the reservation: {record_error}")
                late.add_note(note)
                raise late from record_error
            record_error.add_note(note)
            raise
        failure.add_note(
            "the writing of the failed run's record did not finish "
            f"({type(record_error).__name__}: {record_error}): the record may be missing, "
            "incomplete or whole"
        )
    if failure is not None:
        raise failure
    return path


# ----------------------------------------------------------------------------------------
# The acceptance check
# ----------------------------------------------------------------------------------------


def accept_run(
    derived_dir: Path,
    pins_path: Path,
    approved_pins_sha256: str,
    *,
    project_root: Path,
    prior_records: Sequence[str] = (),
    show: GitShow | None = None,
    modules: Callable[[Path], dict[str, str]] = loaded_project_modules,
    interpreter: Callable[[], list[str]] = interpreter_problems,
) -> tuple[list[str], list[str]]:
    """Check the one run against the U0067 amendment §2.4; return failures and notices.

    The run is accepted only if the list of failures is empty. The check opens the run
    records, the pins file and the three output tables (to hash them); it opens no input
    table. The code that ran is checked by reading the script and every pinned module at
    the record's ``git_commit`` and comparing each with the pins. The check's own code is
    compared with the pins as well, and its Python must be started as the run's is.
    """
    show = show or (lambda commit, path: git_show(commit, path, project_root=project_root))
    runs_dir = derived_dir / RUNS_NAME
    failures: list[str] = []
    notices: list[str] = []

    def entry_path(path: Path) -> Path:
        return (path if path.is_absolute() else project_root / path).resolve()

    # The record: the candidates are counted before any is parsed.
    try:
        names = set(_candidates(runs_dir, IDENTIFIER))
        d7_names = _candidates(runs_dir, D7_IDENTIFIER)
    except OSError:
        return ["runs folder unreadable"], notices
    prior = set(prior_records)
    if len(prior) != len(prior_records):
        failures.append("prior_records listed twice")
    if prior - names:
        failures.append("prior_records missing")
    selected = sorted(names - prior)
    if not selected:
        return [*failures, f"no {IDENTIFIER} record"], notices
    if len(selected) != 1:
        return [*failures, f"multiple {IDENTIFIER} records"], notices
    try:
        record = json.loads(_read_regular(runs_dir / selected[0]).decode("utf-8"))
    except (OSError, ValueError, RecursionError, DataContractError):
        return [*failures, "record unreadable"], notices
    if not _complete_record(record, IDENTIFIER):
        return [*failures, "record unreadable"], notices
    parameters = record["parameters"]
    if record["git_dirty"] is not False:
        failures.append("git_dirty")
    if parameters.get("run_status") != "completed":
        failures.append("run_status")
    if parameters.get("preflight_commit") != record["git_commit"]:
        failures.append("commit changed during the run")
    if parameters.get("prior_records") != sorted(prior):
        failures.append("prior_records of the record")

    # The pins: the file against the approved digest; the record carries the same digest.
    pins: dict | None = None
    try:
        pins_payload = _read_regular(pins_path)
        if sha256_bytes(pins_payload) != approved_pins_sha256:
            failures.append("pins file digest")
        else:
            pins = parse_pins(pins_payload)
    except (OSError, DataContractError):
        failures.append("pins file unreadable")
    if parameters.get("pins_sha256") != approved_pins_sha256:
        failures.append("pins_sha256")

    # The code of this check itself: started as the addendum fixes, and the pinned code.
    if interpreter():
        failures.append("acceptance: Python was not started as the addendum fixes")
    if pins is not None:
        try:
            if modules(project_root) != pins["modules"]:
                failures.append("acceptance: the loaded modules are not the pinned ones")
        except OSError:
            failures.append("acceptance: the loaded modules cannot be read")

    # The code that ran: the script and every pinned module, read at the record's commit.
    if pins is not None:
        for name, digest in sorted(pins["modules"].items()):
            try:
                if sha256_bytes(show(record["git_commit"], name)) != digest:
                    failures.append(f"code at commit: {name}")
            except (OSError, subprocess.SubprocessError, DataContractError):
                failures.append(f"code at commit unreadable: {name}")

    # 1a's record: exactly one, and its bytes are those the preflight verified.
    d7_record: dict | None = None
    if len(d7_names) != 1:
        failures.append(f"{len(d7_names)} {D7_IDENTIFIER} records")
    else:
        if parameters.get("d7_record") != d7_names[0]:
            failures.append("1a record name")
        try:
            d7_payload = _read_regular(runs_dir / d7_names[0])
            if sha256_bytes(d7_payload) != parameters.get("d7_record_sha256"):
                failures.append("1a record digest")
            else:
                d7_record = json.loads(d7_payload.decode("utf-8"))
                if not _complete_record(d7_record, D7_IDENTIFIER):
                    d7_record = None
                    failures.append("1a record unreadable")
        except (OSError, ValueError, RecursionError, DataContractError):
            failures.append("1a record unreadable")

    # The inputs: the roster, each once, each against its one reference.
    recorded = _resolved_entries(record["inputs"], project_root)
    planned = {entry_path(derived_dir / name): name for name in (*SHARED_INPUTS, D7_RESULTS)}
    pins_key = entry_path(pins_path)
    d7_key = entry_path(runs_dir / d7_names[0]) if len(d7_names) == 1 else None
    expected_keys = {*planned, pins_key} | ({d7_key} if d7_key is not None else set())
    if len(record["inputs"]) != len(planned) + 2 or any(len(v) != 1 for v in recorded.values()):
        failures.append("inputs record count")
    if recorded.keys() != expected_keys:
        failures.append("input paths")
    if recorded.get(pins_key, [None])[0] != approved_pins_sha256:
        failures.append("input digest: pins")
    if d7_key is not None and recorded.get(d7_key, [None])[0] != parameters.get("d7_record_sha256"):
        failures.append("input digest: 1a record")
    if d7_record is not None:
        references = {
            D7_RESULTS: _resolved_entries(d7_record["outputs"], project_root),
            **{
                name: _resolved_entries(d7_record["inputs"], project_root) for name in SHARED_INPUTS
            },
        }
        for key, name in planned.items():
            listed = references[name].get(key)
            if listed is None or len(listed) != 1 or recorded.get(key, [None])[0] != listed[0]:
                failures.append(f"input digest: {name}")

    # The outputs: the record's roster, the folder's entries, and each file's bytes.
    out_dir = derived_dir / OUTPUT_NAME
    output_names: set[str] = set()
    try:
        if os.path.lexists(out_dir):
            if stat.S_ISDIR(os.lstat(out_dir).st_mode):
                output_names = {entry.name for entry in out_dir.iterdir()}
            else:
                failures.append("output folder is not a folder")
    except OSError:
        failures.append("output directory unreadable")
    if output_names != set(OUTPUT_FILES):
        failures.append("output directory entries")
    recorded_outputs = _resolved_entries(record["outputs"], project_root)
    if len(record["outputs"]) != len(OUTPUT_FILES):
        failures.append("outputs record count")
    if recorded_outputs.keys() != {entry_path(out_dir / name) for name in OUTPUT_FILES}:
        failures.append("output record paths")
    for name in sorted(output_names):
        path = out_dir / name
        try:
            if not stat.S_ISREG(os.lstat(path).st_mode):
                failures.append(f"not regular: {name}")
                continue
            listed = recorded_outputs.get(entry_path(path)) if name in OUTPUT_FILES else None
            if listed is not None and sha256_bytes(path.read_bytes()) != listed[0]:
                failures.append(f"output digest: {name}")
        except OSError:
            failures.append(f"output unreadable: {name}")

    # The staging folder: absent, or empty beside an accepted output folder (a notice).
    staging = derived_dir / STAGING_NAME
    try:
        if not os.path.lexists(staging):
            pass
        elif not stat.S_ISDIR(os.lstat(staging).st_mode):
            failures.append("staging name is not a folder")
        elif list(staging.iterdir()):
            failures.append("staging folder not empty")
        elif parameters.get("run_status") == "completed" and not failures:
            notices.append("staging folder empty")
        else:
            failures.append("staging folder left behind")
    except OSError:
        failures.append("staging folder unreadable")
    return failures, notices
