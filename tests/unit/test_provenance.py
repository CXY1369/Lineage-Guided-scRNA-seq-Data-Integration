"""Test provenance hashing and run records."""

from __future__ import annotations

import json
from pathlib import Path

from lgi.provenance import RunRecord, sha256_file


def test_sha256_file_reads_known_content(tmp_path: Path) -> None:
    """Check SHA-256 for the pinned abc fixture (T1.5)."""
    path = tmp_path / "abc"
    path.write_bytes(b"abc")

    assert sha256_file(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_run_record_contains_all_schema_keys(tmp_path: Path) -> None:
    """Check that finish writes every charter run-record key (T1.5)."""
    input_path = tmp_path / "input"
    output_path = tmp_path / "output"
    input_path.write_text("input", encoding="utf-8")
    output_path.write_text("output", encoding="utf-8")
    record = RunRecord("unit", {}, "2026-11-05T21:03:04Z")
    record.add_input(input_path)
    record.add_output(output_path)

    result = record.finish(tmp_path / "runs")
    data = json.loads(result.read_text(encoding="utf-8"))

    assert set(data) == {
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
