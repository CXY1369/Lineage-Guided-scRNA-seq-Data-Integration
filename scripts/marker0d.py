"""Publish the Phase 0d marker test and its provenance record."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from pandas import RangeIndex

from lgi import markertest, provenance, tables
from lgi.errors import DataContractError
from lgi.paths import DATA_DIR, RUNS_DIR


def pins_digest_from_env() -> str:
    """Return the approved digest supplied by the invocation."""
    digest = os.environ.get("MARKER0D_PINS_SHA256")
    if not markertest._is_digest(digest):
        raise ValueError("MARKER0D_PINS_SHA256 must contain 64 lowercase hexadecimal characters")
    return digest


def _read_pins(data_root: Path, expected: str, run: provenance.RunRecord) -> dict[str, str]:
    """Check the pins snapshot before accepting its table of input digests."""
    path = data_root / markertest.PINS_PATH
    payload = path.read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    run.add_input(path, actual)
    markertest._check_digest(path, expected, actual)
    frame = markertest._parse(path, payload, dtype=str)
    if set(frame.columns) != {"path", "sha256"}:
        raise DataContractError(f"{path}: expected columns path and sha256, got {list(frame)}")
    if not isinstance(frame.index, RangeIndex):
        raise DataContractError(f"{path}: expected only path and sha256 fields in every row")
    pins = {}
    for row in frame.itertuples(index=False):
        if row.path not in markertest.INPUT_FILES:
            raise DataContractError(f"{path}: unexpected path {row.path!r}")
        if row.path in pins:
            raise DataContractError(f"{path}: duplicate path {row.path!r}")
        if not markertest._is_digest(row.sha256):
            raise DataContractError(f"{path}: invalid sha256 for path {row.path!r}")
        pins[row.path] = row.sha256
    if missing := sorted(set(markertest.INPUT_FILES).difference(pins)):
        raise DataContractError(f"{path}: missing paths {missing}")
    return pins


def main(
    data_root: Path = DATA_DIR,
    runs_dir: Path = RUNS_DIR,
    pins_sha256: str | None = None,
) -> None:
    """Run against approved input snapshots and publish the seven output tables."""
    if not markertest._is_digest(pins_sha256):
        raise ValueError("pins_sha256 must contain 64 lowercase hexadecimal characters")
    final = data_root / "derived/marker0d"
    partial = data_root / "derived/marker0d.partial"
    if final.exists():
        raise FileExistsError(final)
    partial.mkdir(exist_ok=False)
    if final.exists():
        partial.rmdir()
        raise FileExistsError(final)

    run = provenance.start_run("marker0d", {"pins_sha256": pins_sha256, "values_read": False})

    def record_input(path: Path, digest: str) -> None:
        run.add_input(path, digest)

    def before_values() -> None:
        run.parameters["values_read"] = True

    failure = None
    try:
        pins = _read_pins(data_root, pins_sha256, run)
        stages = markertest.read_inputs(
            data_root, pins, on_snapshot=record_input, before_values=before_values
        )
        frames = markertest.analyze(stages)
        digests = {}
        for name in markertest.OUTPUT_FILES:
            tables.write_tsv(frames[name], partial / name)
            digests[name] = provenance.sha256_file(partial / name)
        for name, digest in digests.items():
            run.add_output(final / name, digest)
        run.parameters["run_status"] = "completed"
        partial.rename(final)
    except BaseException as error:
        failure = error
        run.outputs.clear()
        run.parameters["run_status"] = "failed"
        diagnostic = f"{type(error).__name__}: {error}"
        try:
            if final.exists():
                diagnostic += f"; {final} is not recorded as complete and is ineligible"
            partial_outputs = (
                sorted(entry.name for entry in partial.iterdir() if entry.is_file())
                if partial.exists()
                else []
            )
        except BaseException as inventory_error:
            partial_outputs = None
            diagnostic += f"; inventory error {type(inventory_error).__name__}: {inventory_error}"
        run.parameters["partial_outputs"] = partial_outputs
        run.parameters["diagnostic"] = diagnostic

    try:
        run.finish(runs_dir)
    except BaseException as record_error:
        if failure is None:
            raise
        failure.add_note(f"Run record write failed: {type(record_error).__name__}: {record_error}")
    if failure is not None:
        raise failure


if __name__ == "__main__":
    main(pins_sha256=pins_digest_from_env())
