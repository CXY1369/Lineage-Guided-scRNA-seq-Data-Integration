"""Compute file hashes and write reproducible script run records.

Inputs
------
Files, script parameters, and the current Git checkout.

Outputs
-------
SHA-256 strings and JSON records under ``data/derived/runs``.

Design references
-----------------
Implementation charter §7.4 and task spec 0a T1.2.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lgi.paths import PROJECT_ROOT, RUNS_DIR


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return a file's lowercase SHA-256 digest, reading in chunks.

    Parameters
    ----------
    path : Path
        File to hash.
    chunk_size : int, default=1 << 20
        Number of bytes read per iteration.

    Returns
    -------
    str
        Lowercase hexadecimal SHA-256 digest.

    Raises
    ------
    OSError
        If the file cannot be opened or read.

    Notes
    -----
    Design ref: task spec 0a T1.2.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def h5ad_provenance(raw_dir: Path, paths: Sequence[Path]) -> dict[str, object]:
    """Build the ordered raw-input provenance stored inside an AnnData object.

    Parameters
    ----------
    raw_dir : Path
        Root directory used to make input paths relative.
    paths : sequence of pathlib.Path
        Raw files in the order read by the loader.

    Returns
    -------
    dict[str, object]
        Specification tag, Git commit, relative input paths, and matching SHA-256 lists.

    Raises
    ------
    ValueError
        If an input path is outside ``raw_dir``.
    OSError
        If an input cannot be read for hashing.

    Notes
    -----
    Design ref: task spec 0a T1.2 and T5.1. Lists preserve loader order so run records can
    be reconstructed without embedding paths containing HDF5 group separators as keys.
    """
    commit, _ = git_state()
    return {
        "spec": "phase0a",
        "git_commit": commit or "",
        "input_paths": [path.relative_to(raw_dir).as_posix() for path in paths],
        "input_sha256": [sha256_file(path) for path in paths],
    }


def _utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _record_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


@dataclass
class RunRecord:
    """Collect inputs and outputs for one script invocation."""

    script: str
    parameters: dict[str, Any]
    started_utc: str
    inputs: list[dict[str, str]] = field(default_factory=list)
    outputs: list[dict[str, str]] = field(default_factory=list)

    def add_input(self, path: Path, sha256: str | None = None) -> None:
        """Append one input path and its digest to the record.

        Parameters
        ----------
        path : Path
            Input file to record.
        sha256 : str | None, optional
            Existing digest, or ``None`` to calculate it.

        Returns
        -------
        None
            The record is updated in place.

        Raises
        ------
        OSError
            If a digest must be calculated and the file cannot be read.

        Notes
        -----
        Design ref: task spec 0a T1.2.
        """
        self.inputs.append({"path": _record_path(path), "sha256": sha256 or sha256_file(path)})

    def add_output(self, path: Path, sha256: str | None = None) -> None:
        """Append one output path and its digest to the record.

        Parameters
        ----------
        path : Path
            Output file to record.
        sha256 : str | None, optional
            Existing digest, or ``None`` to calculate it.

        Returns
        -------
        None
            The record is updated in place.

        Raises
        ------
        OSError
            If a digest must be calculated and the file cannot be read.

        Notes
        -----
        Design ref: task spec 0a T1.2.
        """
        self.outputs.append({"path": _record_path(path), "sha256": sha256 or sha256_file(path)})

    def finish(self, runs_dir: Path | None = None) -> Path:
        """Complete and write this run record.

        Parameters
        ----------
        runs_dir : Path | None, optional
            Destination directory; defaults to ``paths.RUNS_DIR``.

        Returns
        -------
        Path
            Written JSON path.

        Raises
        ------
        FileExistsError
            If the timestamped record path already exists.
        OSError
            If the record cannot be written.

        Notes
        -----
        Design ref: implementation charter §7.4 and task spec 0a T1.2. Git and package
        metadata are captured at finish time.
        """
        finished_utc = _utc_now()
        git_commit, git_dirty = git_state()
        packages: dict[str, str | None] = {}
        for name in ("numpy", "pandas", "scipy", "anndata"):
            try:
                packages[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                packages[name] = None
        record = {
            "script": self.script,
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "started_utc": self.started_utc,
            "finished_utc": finished_utc,
            "python_version": platform.python_version(),
            "packages": packages,
            "parameters": self.parameters,
            "inputs": self.inputs,
            "outputs": self.outputs,
        }
        destination = runs_dir or RUNS_DIR
        destination.mkdir(parents=True, exist_ok=True)
        stamp = self.started_utc.replace("-", "").replace(":", "").replace("T", "T")
        path = destination / f"{stamp}_{self.script}.json"
        if path.exists():
            raise FileExistsError(path)
        path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path


def start_run(script: str, parameters: dict[str, Any]) -> RunRecord:
    """Return a new run record with a UTC start timestamp.

    Parameters
    ----------
    script : str
        Script identifier.
    parameters : dict[str, Any]
        Parameters supplied to the script.

    Returns
    -------
    RunRecord
        New record initialized at whole-second UTC precision.

    Raises
    ------
    None

    Notes
    -----
    Design ref: task spec 0a T1.2.
    """
    return RunRecord(script=script, parameters=parameters, started_utc=_utc_now())


def git_state() -> tuple[str | None, bool | None]:
    """Return the current Git commit and dirty status without raising.

    Parameters
    ----------
    None.

    Returns
    -------
    tuple[str | None, bool | None]
        ``(HEAD, dirty)`` or ``(None, None)`` when Git is unavailable.

    Raises
    ------
    None
        All subprocess failures are converted to the unavailable result.

    Notes
    -----
    Design ref: task spec 0a T1.2.
    """
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None, None
    return head, bool(status)
