"""Load, expand, fetch, and manifest raw data sources.

Inputs
------
``config/sources.toml``, Tintori Table S1, local files, and approved URLs.

Outputs
-------
Raw files and ``data/raw/MANIFEST.tsv``.

Design references
-----------------
Task spec 0a T1.1–T1.4.
"""

from __future__ import annotations

import csv
import http.client
import shutil
import time
import tomllib
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from lgi.errors import ChecksumError, DataContractError
from lgi.io_tintori import parse_sample_name, read_table_s1
from lgi.provenance import sha256_file


@dataclass(frozen=True)
class Source:
    """Describe one raw input source."""

    id: str
    kind: Literal["url", "local_copy"]
    dest: str
    url: str | None = None
    local_path: str | None = None
    sha256: str | None = None


@dataclass(frozen=True)
class FetchResult:
    """Describe one fetched raw file."""

    source_id: str
    dest: Path
    origin: str
    n_bytes: int
    sha256: str
    action: Literal["downloaded", "copied", "verified_existing"]


_SOURCE_FIELDS = {"id", "kind", "url", "local_path", "dest", "sha256"}


def _source_error(source_id: object, field: str, message: str) -> DataContractError:
    return DataContractError(f"Source {source_id!r} field {field!r}: {message}")


def _validate_dest(source_id: object, dest: object, raw_dir: Path | None = None) -> str:
    if not isinstance(dest, str) or not dest:
        raise _source_error(source_id, "dest", "must be a non-empty string")
    path = Path(dest)
    if path.is_absolute() or ".." in path.parts:
        raise _source_error(source_id, "dest", "must be a relative path without '..'")
    if raw_dir is not None and raw_dir.joinpath(path).resolve() not in {
        raw_dir.resolve(),
        *raw_dir.resolve().parents,
    }:
        try:
            raw_dir.joinpath(path).resolve().relative_to(raw_dir.resolve())
        except ValueError as error:
            raise _source_error(source_id, "dest", "escapes raw_dir") from error
    return dest


def load_sources(path: Path) -> list[Source]:
    """Parse and validate the fixed source list in a TOML file.

    Parameters
    ----------
    path : Path
        TOML source manifest.

    Returns
    -------
    list[Source]
        Sources in TOML order.

    Raises
    ------
    DataContractError
        If any source violates the T1.1 input contract.

    Notes
    -----
    Design ref: task spec 0a T1.1 and T1.3.
    """
    with path.open("rb") as handle:
        document = tomllib.load(handle)
    rows = document.get("source")
    if not isinstance(rows, list):
        raise DataContractError(f"sources.toml must contain [[source]] tables: {path}")
    sources: list[Source] = []
    ids: set[str] = set()
    dests: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise DataContractError(f"Each source must be a table: {path}")
        unknown = set(row) - _SOURCE_FIELDS
        source_id = row.get("id", "<missing>")
        if unknown:
            raise _source_error(source_id, sorted(unknown)[0], "unknown field")
        for field in ("id", "kind", "dest"):
            if not isinstance(row.get(field), str) or not row[field]:
                raise _source_error(source_id, field, "must be a non-empty string")
        kind = row["kind"]
        if kind not in {"url", "local_copy"}:
            raise _source_error(source_id, "kind", "must be 'url' or 'local_copy'")
        if kind == "url":
            if not isinstance(row.get("url"), str) or not row["url"]:
                raise _source_error(source_id, "url", "is required for url sources")
            if "local_path" in row:
                raise _source_error(source_id, "local_path", "is forbidden for url sources")
        else:
            if not isinstance(row.get("local_path"), str) or not row["local_path"]:
                raise _source_error(source_id, "local_path", "is required for local_copy sources")
            if "url" in row:
                raise _source_error(source_id, "url", "is forbidden for local_copy sources")
        sha = row.get("sha256")
        if sha is not None:
            if (
                not isinstance(sha, str)
                or len(sha) != 64
                or any(character not in "0123456789abcdef" for character in sha)
            ):
                raise _source_error(
                    source_id, "sha256", "must be 64 lowercase hexadecimal characters"
                )
        dest = _validate_dest(source_id, row["dest"])
        if row["id"] in ids:
            raise _source_error(source_id, "id", "duplicate id")
        if dest.lower() in dests:
            raise _source_error(source_id, "dest", "duplicate destination")
        ids.add(row["id"])
        dests.add(dest.lower())
        sources.append(
            Source(
                id=row["id"],
                kind=kind,
                dest=dest,
                url=row.get("url"),
                local_path=row.get("local_path"),
                sha256=sha,
            )
        )
    return sources


def expand_tintori_sources(table_s1_path: Path) -> list[Source]:
    """Build all 219 Tintori RPKM sources from Table S1.

    Parameters
    ----------
    table_s1_path : Path
        Local Table S1 workbook.

    Returns
    -------
    list[Source]
        RPKM sources in Table S1 row order.

    Raises
    ------
    DataContractError
        If Table S1 or a sample name violates its contract.

    Notes
    -----
    Design ref: task spec 0a T1.1 and T1.3. SHA-256 values are intentionally omitted for
    these 219 sources.
    """
    table = read_table_s1(table_s1_path)
    sources: list[Source] = []
    for _, row in table.iterrows():
        sample = str(row["sample"])
        gsm = str(row["NCBI GEO accession"])
        parsed = parse_sample_name(sample)
        st_id = str(parsed["st_id"])
        url_prefix = gsm[:-3] + "nnn"
        filename = f"{gsm}_{st_id}_RPKM.txt.gz"
        sources.append(
            Source(
                id=f"tintori_rpkm_{gsm}",
                kind="url",
                url=f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{url_prefix}/{gsm}/suppl/{filename}",
                dest=f"tintori2016/rpkm/{filename}",
            )
        )
    return sources


def _is_retryable(error: BaseException) -> bool:
    if isinstance(error, urllib.error.HTTPError):
        return error.code >= 500
    return isinstance(
        error,
        (urllib.error.URLError, TimeoutError, ConnectionError, http.client.IncompleteRead),
    )


def _download_once(source: Source, destination: Path) -> None:
    request = urllib.request.Request(
        source.url or "", headers={"User-Agent": "lgi-data-fetch/0.0.1"}
    )
    with urllib.request.urlopen(request, timeout=60) as response, destination.open("wb") as handle:
        expected = response.headers.get("Content-Length")
        expected_bytes = int(expected) if expected is not None else None
        n_bytes = 0
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)
            n_bytes += len(chunk)
        if expected_bytes is not None and n_bytes != expected_bytes:
            raise http.client.IncompleteRead(b"", expected_bytes)


def fetch_source(source: Source, raw_dir: Path) -> FetchResult:
    """Fetch one source, verify its checksum, and make it read-only.

    Parameters
    ----------
    source : Source
        Validated source description.
    raw_dir : Path
        Root directory for raw data.

    Returns
    -------
    FetchResult
        Result metadata for the destination.

    Raises
    ------
    ChecksumError
        If an existing or newly fetched file has the wrong digest.
    FileNotFoundError
        If a local-copy source does not exist.
    OSError
        If fetching or copying fails.

    Notes
    -----
    Design ref: task spec 0a T1.3. URL downloads are streamed in 1 MiB chunks and retry
    only the listed transient failures.
    """
    destination = raw_dir / source.dest
    if destination.exists():
        digest = sha256_file(destination)
        if source.sha256 is not None and digest != source.sha256:
            raise ChecksumError(
                f"Checksum mismatch for {source.id} at {destination}: {digest} != {source.sha256}"
            )
        destination.chmod(0o444)
        return FetchResult(
            source.id,
            destination,
            source.url or source.local_path or "",
            destination.stat().st_size,
            digest,
            "verified_existing",
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.kind == "local_copy":
        origin = source.local_path or ""
        if not Path(origin).is_file():
            raise FileNotFoundError(origin)
        try:
            shutil.copy2(origin, destination)
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
        action: Literal["downloaded", "copied", "verified_existing"] = "copied"
    else:
        part = Path(f"{destination}.part")
        for attempt in range(3):
            part.unlink(missing_ok=True)
            try:
                _download_once(source, part)
                part.replace(destination)
                break
            except BaseException as error:
                part.unlink(missing_ok=True)
                if not _is_retryable(error) or attempt == 2:
                    raise
                time.sleep((5, 15)[attempt])
        action = "downloaded"
        origin = source.url or ""
    digest = sha256_file(destination)
    if source.sha256 is not None and digest != source.sha256:
        destination.unlink(missing_ok=True)
        raise ChecksumError(
            f"Checksum mismatch for {source.id} at {destination}: {digest} != {source.sha256}"
        )
    destination.chmod(0o444)
    return FetchResult(source.id, destination, origin, destination.stat().st_size, digest, action)


def write_raw_manifest(results: Sequence[FetchResult], path: Path) -> None:
    """Write the sorted raw-file manifest as a TSV.

    Parameters
    ----------
    results : Sequence[FetchResult]
        Fetch results to serialize.
    path : Path
        Manifest path, normally ``data/raw/MANIFEST.tsv``.

    Returns
    -------
    None
        The manifest is rewritten in place.

    Raises
    ------
    OSError
        If the manifest cannot be written.

    Notes
    -----
    Design ref: task spec 0a T1.3. The destination is serialized relative to the manifest's
    parent directory and the manifest remains writable.
    """
    rows = []
    for result in results:
        try:
            dest = result.dest.resolve().relative_to(path.parent.resolve()).as_posix()
        except ValueError:
            dest = result.dest.as_posix()
        rows.append(
            {
                "source_id": result.source_id,
                "dest": dest,
                "origin": result.origin,
                "n_bytes": result.n_bytes,
                "sha256": result.sha256,
                "action": result.action,
            }
        )
    rows.sort(key=lambda row: row["dest"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["source_id", "dest", "origin", "n_bytes", "sha256", "action"],
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
