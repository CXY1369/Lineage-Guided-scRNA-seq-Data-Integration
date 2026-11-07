"""Test source validation and local fetch behavior."""

from __future__ import annotations

import hashlib
import stat
from pathlib import Path

import pandas as pd
import pytest

from lgi.errors import ChecksumError, DataContractError
from lgi.fetch import FetchResult, Source, fetch_source, load_sources, write_raw_manifest
from lgi.provenance import sha256_file


def _write_sources(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def test_load_sources_rejects_duplicate_id(tmp_path: Path) -> None:
    """Check that duplicate source identifiers raise DataContractError (T1.5)."""
    path = tmp_path / "sources.toml"
    _write_sources(
        path,
        '[[source]]\nid="x"\nkind="url"\nurl="https://x"\ndest="a"\n\n[[source]]\nid="x"\nkind="url"\nurl="https://y"\ndest="b"\n',
    )

    with pytest.raises(DataContractError, match="duplicate id"):
        load_sources(path)


def test_load_sources_rejects_case_insensitive_destination(tmp_path: Path) -> None:
    """Check that destinations differing only by case are rejected (T1.5)."""
    path = tmp_path / "sources.toml"
    _write_sources(
        path,
        '[[source]]\nid="a"\nkind="url"\nurl="https://x"\ndest="A"\n\n[[source]]\nid="b"\nkind="url"\nurl="https://y"\ndest="a"\n',
    )

    with pytest.raises(DataContractError, match="duplicate destination"):
        load_sources(path)


def test_load_sources_rejects_path_escape(tmp_path: Path) -> None:
    """Check that a parent destination is rejected (T1.5)."""
    path = tmp_path / "sources.toml"
    _write_sources(path, '[[source]]\nid="x"\nkind="url"\nurl="https://x"\ndest="../a"\n')

    with pytest.raises(DataContractError, match="relative path"):
        load_sources(path)


def test_load_sources_rejects_url_with_local_path(tmp_path: Path) -> None:
    """Check that URL sources cannot include local_path (T1.5)."""
    path = tmp_path / "sources.toml"
    _write_sources(
        path, '[[source]]\nid="x"\nkind="url"\nurl="https://x"\nlocal_path="a"\ndest="a"\n'
    )

    with pytest.raises(DataContractError, match="forbidden"):
        load_sources(path)


def test_load_sources_rejects_unknown_field(tmp_path: Path) -> None:
    """Check that an unknown source field is rejected (T1.5)."""
    path = tmp_path / "sources.toml"
    _write_sources(path, '[[source]]\nid="x"\nkind="url"\nurl="https://x"\ndest="a"\nextra="x"\n')

    with pytest.raises(DataContractError, match="unknown field"):
        load_sources(path)


def test_load_sources_rejects_invalid_sha(tmp_path: Path) -> None:
    """Check that an invalid SHA-256 field is rejected (T1.5)."""
    path = tmp_path / "sources.toml"
    _write_sources(
        path, '[[source]]\nid="x"\nkind="url"\nurl="https://x"\ndest="a"\nsha256="ABC"\n'
    )

    with pytest.raises(DataContractError, match="sha256"):
        load_sources(path)


def test_fetch_source_copies_and_verifies_read_only_file(tmp_path: Path) -> None:
    """Check local copying, digest verification, and read-only mode (T1.5)."""
    origin = tmp_path / "origin"
    origin.write_bytes(b"payload")
    digest = hashlib.sha256(b"payload").hexdigest()
    source = Source("local", "local_copy", "nested/file", local_path=str(origin), sha256=digest)

    result = fetch_source(source, tmp_path / "raw")
    destination = tmp_path / "raw/nested/file"

    assert result.action == "copied"
    assert destination.read_bytes() == b"payload"
    assert stat.S_IMODE(destination.stat().st_mode) == 0o444


def test_fetch_source_does_not_overwrite_existing_file(tmp_path: Path) -> None:
    """Check that an existing destination is verified instead of overwritten (T1.5)."""
    origin = tmp_path / "origin"
    origin.write_bytes(b"new")
    destination = tmp_path / "raw/file"
    destination.parent.mkdir()
    destination.write_bytes(b"old")
    source = Source("local", "local_copy", "file", local_path=str(origin))

    result = fetch_source(source, tmp_path / "raw")

    assert result.action == "verified_existing"
    assert destination.read_bytes() == b"old"


def test_fetch_source_removes_bad_checksum_copy(tmp_path: Path) -> None:
    """Check that a checksum failure removes the newly copied destination (T1.5)."""
    origin = tmp_path / "origin"
    origin.write_bytes(b"payload")
    source = Source("local", "local_copy", "file", local_path=str(origin), sha256="0" * 64)

    with pytest.raises(ChecksumError):
        fetch_source(source, tmp_path / "raw")

    assert not (tmp_path / "raw/file").exists()


def test_write_raw_manifest_keeps_symlink_destination_lexical(tmp_path: Path) -> None:
    """Check that a symlink destination is recorded relative to raw (T0.1)."""
    outside = tmp_path / "outside"
    raw = tmp_path / "raw"
    outside.mkdir()
    raw.mkdir()
    target = outside / "target.txt"
    target.write_text("target", encoding="utf-8")
    destination = raw / "f.txt"
    destination.symlink_to(Path("../outside/target.txt"))
    result = FetchResult(
        "source",
        destination,
        "origin",
        target.stat().st_size,
        sha256_file(target),
        "copied",
    )

    write_raw_manifest([result], raw / "MANIFEST.tsv")

    manifest = pd.read_csv(raw / "MANIFEST.tsv", sep="\t", dtype=str)
    assert manifest.loc[0, "dest"] == "f.txt"


def test_write_raw_manifest_rejects_destination_outside_manifest_parent(tmp_path: Path) -> None:
    """Check that a manifest destination outside its parent raises DataContractError (T0.1)."""
    destination = tmp_path / "elsewhere" / "g.txt"
    destination.parent.mkdir()
    destination.write_text("g", encoding="utf-8")
    result = FetchResult("source", destination, "origin", 1, "0" * 64, "copied")

    with pytest.raises(DataContractError, match="manifest dest"):
        write_raw_manifest([result], tmp_path / "raw" / "MANIFEST.tsv")
