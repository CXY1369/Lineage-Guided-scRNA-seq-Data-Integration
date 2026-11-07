"""Test provenance hashing and run records."""

from __future__ import annotations

import json
from pathlib import Path

import lgi.provenance as provenance_module
from lgi.provenance import RunRecord, h5ad_provenance, sha256_file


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


def test_h5ad_provenance_preserves_input_order_and_hashes(tmp_path: Path) -> None:
    """Check ordered relative paths and SHA-256 values for h5ad provenance (T5.6)."""
    raw_dir = tmp_path / "raw"
    first = raw_dir / "first.txt"
    second = raw_dir / "nested" / "second.txt"
    first.parent.mkdir(parents=True)
    second.parent.mkdir(parents=True)
    first.write_text("first", encoding="utf-8")
    second.write_text("second", encoding="utf-8")

    provenance = h5ad_provenance(raw_dir, [first, second])

    assert provenance["input_paths"] == ["first.txt", "nested/second.txt"]
    assert provenance["input_sha256"] == [sha256_file(first), sha256_file(second)]
    assert len(provenance["input_paths"]) == len(provenance["input_sha256"])


def test_run_record_keeps_symlink_input_path_lexical(tmp_path: Path, monkeypatch) -> None:
    """Check that a symlink input is recorded relative to the project root (T0.1)."""
    outside = tmp_path / "outside"
    data = tmp_path / "data" / "raw"
    outside.mkdir()
    data.mkdir(parents=True)
    target = outside / "target.txt"
    target.write_text("target", encoding="utf-8")
    path = data / "f.txt"
    path.symlink_to(Path("../../outside/target.txt"))
    monkeypatch.setattr(provenance_module, "PROJECT_ROOT", tmp_path)
    record = RunRecord("unit", {}, "2026-11-05T21:03:04Z")

    record.add_input(path)

    assert record.inputs[0]["path"] == "data/raw/f.txt"


def test_run_record_uses_absolute_fallback_outside_project(tmp_path: Path, monkeypatch) -> None:
    """Check that paths outside the project use the exact string fallback (T0.1)."""
    project = tmp_path / "proj"
    path = tmp_path / "elsewhere" / "h.txt"
    path.parent.mkdir()
    path.write_text("h", encoding="utf-8")
    monkeypatch.setattr(provenance_module, "PROJECT_ROOT", project)
    record = RunRecord("unit", {}, "2026-11-05T21:03:04Z")

    record.add_input(path)

    assert record.inputs[0]["path"] == str(path)
