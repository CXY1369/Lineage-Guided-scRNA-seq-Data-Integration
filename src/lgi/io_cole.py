"""Read Cole-Yanai data and resolve its lineage labels.

Inputs
------
Cole Table S1/S4/S5, GEO SOFT metadata, and the raw count matrix under ``data/raw/cole2024``.

Outputs
-------
Ported metadata parsers, validated Cole AnnData, and exclusion records.

Design references
-----------------
Task spec 0a T5.3 and T5.7. ``_docx_table``, ``read_s1``, ``read_s4``, ``read_s5``,
``read_soft_titles``, ``gzip_open_text``, state parsers/matchers, validation helpers, and
misalignment helpers are ported from CHACAM ``c5c11088``; logic unchanged.
"""

from __future__ import annotations

import gzip
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

import anndata
import numpy as np
import pandas as pd
import scipy.sparse as sp

from lgi.errors import DataContractError, UnresolvableLabelError
from lgi.genes import summarize_mapping
from lgi.h5ad_schema import COMMON_OBS_COLUMNS, COMMON_VAR_COLUMNS, to_categorical_text
from lgi.labels import LabelRecord, serialize_label_set
from lgi.ontology import Ontology
from lgi.provenance import git_state, sha256_file

MISALIGNED_EMBRYOS = ("4c3", "4c5", "7c1", "8c1", "8c2")
MISALIGNED_CELL_COUNT = 25
SPECIAL_IDENTITIES = {
    "MSxaap": ("MSaaap", "MSaapp", "MSpaap", "MSpapp"),
    "MSxpaa": ("MSapaa", "MSapap", "MSppaa", "MSppap"),
}
STATE_CORRECTIONS = {"Abpxpaa": "ABpxpaa", "P0": "P"}


def parse_s4_state(value: Any) -> tuple[tuple[str, ...], int | None]:
    """Parse one Table S4 identity cell before splitting identities.

    Parameters
    ----------
    value : Any
        Raw Table S4 state cell.

    Returns
    -------
    tuple[tuple[str, ...], int | None]
        Parsed identities and optional stage.

    Raises
    ------
    DataContractError
        If stage is specified twice or no identities are present.

    Notes
    -----
    Ported from CHACAM c5c11088, logic unchanged.
    """
    text = str(value).strip()
    stage: int | None = None
    parenthetical = re.search(r"\s*\((\d+)-cell stage\)\s*$", text)
    if parenthetical:
        stage = int(parenthetical.group(1))
        text = text[: parenthetical.start()].strip()
    suffix = re.search(r"_(\d+)$", text)
    if suffix:
        if stage is not None:
            raise DataContractError(f"Table S4 state has two stage annotations: {value!r}")
        stage = int(suffix.group(1))
        text = text[: suffix.start()].strip()
    identities = tuple(text.split())
    if not identities:
        raise DataContractError(f"Table S4 state has no identities: {value!r}")
    return identities, stage


def parse_s5_state(value: Any) -> tuple[str, int | None]:
    """Normalize one Table S5 state name and return its optional stage.

    Parameters
    ----------
    value : Any
        Raw Table S5 state cell.

    Returns
    -------
    tuple[str, int | None]
        Normalized name and optional stage.

    Raises
    ------
    DataContractError
        If no state name remains.

    Notes
    -----
    Ported from CHACAM c5c11088, logic unchanged.
    """
    text = str(value).strip()
    stage: int | None = None
    parenthetical = re.search(r"\s*\((\d+)-cell stage\)\s*$", text)
    if parenthetical:
        stage = int(parenthetical.group(1))
        text = text[: parenthetical.start()].strip()
    else:
        suffix = re.search(r"\s+(\d+)$", text)
        if suffix:
            stage = int(suffix.group(1))
            text = text[: suffix.start()].strip()
    if not text:
        raise DataContractError(f"Table S5 state has no name: {value!r}")
    return text, stage


def _state_pattern_matches(pattern: str, identity: str) -> bool:
    """Match a CHACAM state pattern, retaining its aplr-only wildcard rule."""
    if len(pattern) != len(identity):
        return False
    return all(
        expected == actual or (expected == "x" and actual in "aplr")
        for expected, actual in zip(pattern, identity, strict=True)
    )


def _state_correction(name: str) -> str:
    """Apply the closed CHACAM state-name corrections."""
    return STATE_CORRECTIONS.get(name, name)


def match_s5_state(value: Any, s4_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Match a Table S5 state to exactly one parsed Table S4 row.

    Parameters
    ----------
    value : Any
        Raw Table S5 state name.
    s4_rows : Sequence[Mapping[str, Any]]
        Parsed Table S4 rows.

    Returns
    -------
    dict[str, Any]
        Matched state metadata.

    Raises
    ------
    DataContractError
        If the value matches zero or multiple Table S4 rows.

    Notes
    -----
    Ported from CHACAM c5c11088, logic unchanged.
    """
    name, stage = parse_s5_state(value)
    if name == "P0" and stage is None:
        stage = 0
    corrected_name = _state_correction(name)
    if corrected_name in SPECIAL_IDENTITIES:
        target = set(SPECIAL_IDENTITIES[corrected_name])
        candidates = [row for row in s4_rows if set(row["identities"]) == target]
    elif "x" in corrected_name:
        candidates = [
            row
            for row in s4_rows
            if len(row["identities"]) >= 2
            and all(
                _state_pattern_matches(corrected_name, identity) for identity in row["identities"]
            )
        ]
    else:
        candidates = [row for row in s4_rows if row["identities"][0] == corrected_name]
    if stage is not None:
        stage_candidates = [row for row in candidates if row.get("stage") == stage]
        if stage_candidates:
            candidates = stage_candidates
    if len(candidates) != 1:
        raise DataContractError(
            f"Table S5 state {value!r} must match exactly one Table S4 row; "
            f"matched {len(candidates)}"
        )
    row = candidates[0]
    identities = tuple(row["identities"])
    label_kind = "fine" if len(identities) == 1 else "equivalence"
    label = identities[0] if label_kind == "fine" else corrected_name
    return {
        "state_id": str(row["state_id"]),
        "s4_state": " ".join(identities),
        "identities": identities,
        "label": label,
        "label_kind": label_kind,
        "normalized_name": corrected_name,
        "stage": stage,
    }


def validate_cell_counts(
    s4_rows: Sequence[Mapping[str, Any]], matched_s4_states: Sequence[str]
) -> dict[str, Any]:
    """Check Table S5 counts against Table S4, preserving the registered MS exception.

    Parameters
    ----------
    s4_rows : Sequence[Mapping[str, Any]]
        Parsed Table S4 rows.
    matched_s4_states : Sequence[str]
        Matched S4 state IDs from Table S5.

    Returns
    -------
    dict[str, Any]
        ``{"exceptions": [...]}`` report.

    Raises
    ------
    DataContractError
        If any count differs outside the registered exception.

    Notes
    -----
    Ported from CHACAM c5c11088, logic unchanged.
    """
    observed = Counter(str(state_id) for state_id in matched_s4_states)
    exceptions: list[dict[str, Any]] = []
    for row in s4_rows:
        state_id = str(row["state_id"])
        declared = int(row["declared_count"])
        actual = int(observed.get(state_id, 0))
        if actual == declared:
            continue
        if (
            state_id == "20"
            and tuple(row["identities"]) == ("MSa", "MSp")
            and declared == 12
            and actual == 6
        ):
            exceptions.append({"state_id": state_id, "declared": declared, "observed": actual})
            continue
        raise DataContractError(
            f"Table S4 cell count mismatch for state {state_id}: "
            f"declared {declared}, observed {actual}"
        )
    return {"exceptions": exceptions}


def normalize_embryo_id(value: Any) -> str:
    """Map Table S5 embryo identifiers to Table S1 identifiers.

    Parameters
    ----------
    value : Any
        Raw embryo identifier.

    Returns
    -------
    str
        Normalized identifier.

    Raises
    ------
    DataContractError
        If the identifier has no supported format.

    Notes
    -----
    Ported from CHACAM c5c11088, logic unchanged.
    """
    text = str(value).strip()
    p0 = re.fullmatch(r"P0(\d+)", text)
    if p0:
        return f"1.{int(p0.group(1))}"
    cell = re.fullmatch(r"(\d+)c(\d*)", text)
    if cell:
        number, replicate = cell.groups()
        return f"{number}.{int(replicate)}" if replicate else number
    raise DataContractError(f"invalid embryo ID {value!r}")


def validate_soft_titles(s5: pd.DataFrame, soft_titles: Mapping[str, str]) -> None:
    """Require every Table S5 GEO accession to have the same SOFT title.

    Parameters
    ----------
    s5 : pandas.DataFrame
        Table S5 data.
    soft_titles : Mapping[str, str]
        SOFT accession-to-title mapping.

    Returns
    -------
    None

    Raises
    ------
    DataContractError
        If an accession title differs or is missing.

    Notes
    -----
    Ported from CHACAM c5c11088, logic unchanged.
    """
    for row in s5.to_dict(orient="records"):
        accession = str(row["GEO entry"])
        expected = str(row["sample name"])
        observed = soft_titles.get(accession)
        if observed != expected:
            raise DataContractError(
                f"SOFT sample title mismatch for {accession}: "
                f"Table S5 {expected!r}, SOFT {observed!r}"
            )


def filter_misaligned_cells(
    s5: pd.DataFrame, raw_counts: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply the closed transcript-count ratio interval and remove whole embryos.

    Parameters
    ----------
    s5 : pandas.DataFrame
        Table S5 rows.
    raw_counts : pandas.DataFrame
        Raw Cole count matrix.

    Returns
    -------
    tuple[pandas.DataFrame, dict[str, Any]]
        Rows retained after whole-embryo removal and a full ratio report.

    Raises
    ------
    DataContractError
        If a cell is missing or has an empty raw library.

    Notes
    -----
    Ported from CHACAM c5c11088, logic unchanged.
    """
    out_of_range: list[str] = []
    details: list[dict[str, Any]] = []
    ratios: dict[str, float] = {}
    for row in s5.to_dict(orient="records"):
        cell_id = str(row["GEO entry"])
        if cell_id not in raw_counts.columns:
            raise DataContractError(f"raw count matrix is missing {cell_id}")
        library_size = float(pd.to_numeric(raw_counts[cell_id], errors="raise").sum())
        if library_size <= 0:
            raise DataContractError(f"raw count matrix has empty library for {cell_id}")
        ratio = float(row["Number of transcripts"]) / library_size
        ratios[cell_id] = ratio
        if ratio < 0.95 or ratio > 1.06:
            out_of_range.append(cell_id)
            details.append(
                {
                    "cell_id": cell_id,
                    "sample_name": str(row["sample name"]),
                    "embryo_id": str(row["Embryo ID"]),
                    "ratio": ratio,
                }
            )
    removed_embryos = list(
        dict.fromkeys(
            str(row["Embryo ID"])
            for row in s5.to_dict(orient="records")
            if str(row["GEO entry"]) in out_of_range
        )
    )
    kept = s5.loc[~s5["Embryo ID"].astype(str).isin(removed_embryos)].copy()
    report = {
        "out_of_range_cells": out_of_range,
        "out_of_range_details": details,
        "removed_embryos": removed_embryos,
        "ratios": ratios,
    }
    return kept.reset_index(drop=True), report


def _docx_table(path: Path) -> list[list[str]]:
    """Read the single table in a DOCX file."""
    namespace = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with zipfile.ZipFile(path) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
    tables = root.findall(".//w:tbl", namespace)
    if len(tables) != 1:
        raise DataContractError(f"expected one table in {path}, found {len(tables)}")
    rows: list[list[str]] = []
    for tr in tables[0].findall("./w:tr", namespace):
        cells = []
        for tc in tr.findall("./w:tc", namespace):
            value = "".join(text.text or "" for text in tc.findall(".//w:t", namespace))
            cells.append(value.strip())
        rows.append(cells)
    return rows


def read_s4(path: Path) -> list[dict[str, Any]]:
    """Read Cole Table S4 from DOCX.

    Parameters
    ----------
    path : Path
        Table S4 DOCX path.

    Returns
    -------
    list[dict[str, Any]]
        Parsed Table S4 state rows.

    Raises
    ------
    DataContractError
        If the header or row values are invalid.

    Notes
    -----
    Ported from CHACAM c5c11088, logic unchanged.
    """
    rows = _docx_table(path)
    if not rows or rows[0][:3] != ["Cell-state", "Cell identities", "# cells"]:
        raise DataContractError(f"unexpected Table S4 header: {path}")
    parsed = []
    for row in rows[1:]:
        identities, stage = parse_s4_state(row[1])
        parsed.append(
            {
                "state_id": str(row[0]),
                "identities": identities,
                "declared_count": int(row[2]),
                "stage": stage,
            }
        )
    return parsed


def read_s1(path: Path) -> dict[str, dict[str, Any]]:
    """Read Cole Table S1 embryo metadata from DOCX.

    Parameters
    ----------
    path : Path
        Table S1 DOCX path.

    Returns
    -------
    dict[str, dict[str, Any]]
        Embryo metadata keyed by source embryo ID.

    Raises
    ------
    DataContractError
        If the header or embryo identifiers are invalid.

    Notes
    -----
    Ported from CHACAM c5c11088, logic unchanged.
    """
    rows = _docx_table(path)
    expected_header = [
        "Embryo ID",
        "# Cells Collected",
        "Intended Stage",
        "# Transcripts",
        "# Genes",
    ]
    if not rows or rows[0][:5] != expected_header:
        raise DataContractError(f"unexpected Table S1 header: {path}")
    result = {}
    for row in rows[1:]:
        embryo_id = str(row[0])
        if embryo_id in result:
            raise DataContractError(f"duplicate Table S1 embryo {embryo_id}: {path}")
        result[embryo_id] = {
            "embryo_id": embryo_id,
            "stage": int(row[2]),
            "transcripts": int(row[3]),
            "cells": int(row[1]),
        }
    return result


def read_s5(path: Path) -> pd.DataFrame:
    """Read Cole Table S5 state assignments from Excel.

    Parameters
    ----------
    path : Path
        Table S5 workbook path.

    Returns
    -------
    pandas.DataFrame
        Table S5 rows.

    Raises
    ------
    DataContractError
        If required columns are missing.

    Notes
    -----
    Ported from CHACAM c5c11088, logic unchanged.
    """
    frame = pd.read_excel(path, sheet_name="Table S5", header=0)
    required = {"GEO entry", "sample name", "Embryo ID", "Annotated State", "Number of transcripts"}
    missing = required.difference(frame.columns)
    if missing:
        raise DataContractError(
            f"Table S5 is missing columns: {', '.join(sorted(missing))}: {path}"
        )
    return frame.copy()


def read_soft_titles(path: Path) -> dict[str, str]:
    """Read SOFT accession-to-title mappings.

    Parameters
    ----------
    path : Path
        Gzipped SOFT file.

    Returns
    -------
    dict[str, str]
        GEO accession to sample title.

    Raises
    ------
    OSError
        If the SOFT file cannot be read.

    Notes
    -----
    Ported from CHACAM c5c11088, logic unchanged.
    """
    titles: dict[str, str] = {}
    current_title: str | None = None
    with gzip_open_text(path) as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if line.startswith("!Sample_title ="):
                current_title = line.split("=", 1)[1].strip().strip("'")
            elif line.startswith("!Sample_geo_accession ="):
                accession = line.split("=", 1)[1].strip()
                if current_title is not None:
                    titles[accession] = current_title
    return titles


def gzip_open_text(path: Path) -> TextIO:
    """Open a gzipped text file with replacement decoding."""
    return gzip.open(path, "rt", encoding="utf-8", errors="replace")


def _validate_embryo_mapping(s5: pd.DataFrame, s1: Mapping[str, Mapping[str, Any]]) -> pd.DataFrame:
    """Attach normalized embryo IDs and stages after validating S1/S5 coverage."""
    frame = s5.copy()
    frame["normalized_embryo_id"] = frame["Embryo ID"].map(normalize_embryo_id)
    counts = frame["normalized_embryo_id"].value_counts()
    expected_counts = counts.index.to_series().map(lambda value: s1.get(value, {}).get("cells", -1))
    if (counts > expected_counts).any():
        raise DataContractError("Table S5 cell count exceeds the corresponding Table S1 row")
    missing = sorted(set(s1) - set(frame["normalized_embryo_id"]))
    extra = sorted(set(frame["normalized_embryo_id"]) - set(s1))
    if missing or extra:
        raise DataContractError(
            f"Table S5/Table S1 embryo mismatch; missing={missing}, extra={extra}"
        )
    frame["stage"] = frame["normalized_embryo_id"].map(lambda value: int(s1[value]["stage"]))
    return frame


COLE_IDENTITY_TO_SULSTON: dict[str, frozenset[str]] = {
    "P": frozenset({"P0"}),
    "P4a": frozenset({"Z2", "Z3"}),
    "P4p": frozenset({"Z2", "Z3"}),
}


def resolve_cole_label(
    s5_state: str, s4_rows: Sequence[Mapping[str, Any]], ontology: Ontology
) -> LabelRecord:
    """Resolve a Cole Table S5 state through its Table S4 identities.

    Parameters
    ----------
    s5_state : str
        Raw S5 annotated state.
    s4_rows : Sequence[Mapping[str, Any]]
        Parsed S4 rows.
    ontology : Ontology
        Sulston ontology.

    Returns
    -------
    LabelRecord
        Union of the resolved Sulston identities.

    Raises
    ------
    UnresolvableLabelError
        If any S4 identity is neither a Sulston cell nor one of the three allowed special names.

    Notes
    -----
    Design ref: task spec 0a T5.3. Cole state parsing is ported from CHACAM c5c11088,
    logic unchanged.
    """
    match = match_s5_state(s5_state, s4_rows)
    cells: set[str] = set()
    for identity in match["identities"]:
        if identity in ontology.cells:
            cells.add(identity)
        elif identity in COLE_IDENTITY_TO_SULSTON:
            cells.update(COLE_IDENTITY_TO_SULSTON[identity])
        else:
            raise UnresolvableLabelError(
                f"Cole identity {identity!r} is not resolvable: {s5_state!r}"
            )
    return LabelRecord(str(s5_state), frozenset(cells), "lineage", 1, "cole_s4")


def read_raw_counts(path: Path) -> pd.DataFrame:
    """Read and validate the Cole raw count matrix.

    Parameters
    ----------
    path : Path
        Gzipped tab-separated raw counts.

    Returns
    -------
    pandas.DataFrame
        20,687 gene rows by 2,281 sample columns.

    Raises
    ------
    DataContractError
        If identifiers, shape, dtype, or value bounds differ from T5.3.

    Notes
    -----
    Design ref: task spec 0a T5.3. This follows the CHACAM ``read_csv`` call and does not
    normalize counts.
    """
    try:
        frame = pd.read_csv(path, sep="\t", index_col=0)
    except (ValueError, pd.errors.ParserError) as error:
        raise DataContractError(f"Cole raw count matrix is not a valid TSV: {path}") from error
    if frame.index.name != "sample:":
        raise DataContractError(
            f"Cole raw count index name is {frame.index.name!r}, expected 'sample:': {path}"
        )
    if frame.shape != (20687, 2281):
        raise DataContractError(
            f"Cole raw count matrix has shape {frame.shape}, expected (20687, 2281): {path}"
        )
    if frame.index.duplicated().any() or frame.columns.duplicated().any():
        raise DataContractError(f"Cole raw count matrix has duplicate identifiers: {path}")
    if not all(re.fullmatch(r"GSM\d+", str(column)) for column in frame.columns):
        raise DataContractError(f"Cole raw count matrix has an invalid sample column: {path}")
    try:
        values = frame.to_numpy(copy=False)
        if not np.issubdtype(values.dtype, np.integer):
            raise DataContractError(f"Cole raw count matrix is not integer-valued: {path}")
        if values.size and (values.min() < 0 or values.max() > np.iinfo(np.int32).max):
            raise DataContractError(f"Cole raw count matrix contains out-of-range values: {path}")
    except (TypeError, ValueError) as error:
        raise DataContractError(f"Cole raw count matrix is not integer-valued: {path}") from error
    return frame


def _categorize(frame: pd.DataFrame, text_columns: set[str]) -> pd.DataFrame:
    for column in text_columns:
        frame[column] = to_categorical_text(frame[column].tolist())
    return frame


def _provenance(raw_dir: Path, paths: list[Path]) -> dict[str, object]:
    commit, _ = git_state()
    return {
        "spec": "phase0a",
        "git_commit": commit or "",
        "inputs": {path.relative_to(raw_dir).as_posix(): sha256_file(path) for path in paths},
    }


def load_cole(
    raw_dir: Path, ontology: Ontology, gene_map: pd.DataFrame
) -> tuple[anndata.AnnData, pd.DataFrame]:
    """Load all 840 Cole cells, marking but retaining misaligned embryos.

    Parameters
    ----------
    raw_dir : Path
        Root directory containing Cole raw files.
    ontology : Ontology
        Sulston ontology.
    gene_map : pandas.DataFrame
        T4 mapping table for raw count gene rows.

    Returns
    -------
    tuple[anndata.AnnData, pandas.DataFrame]
        Cole AnnData and raw-column exclusion table.

    Raises
    ------
    DataContractError
        If metadata, count, mapping, or pinned misalignment checks fail.

    Notes
    -----
    Design ref: task spec 0a T5.3 and T5.7. Misaligned cells remain in X and are marked
    ``qc_pass=False``.
    """
    s1_path = raw_dir / "cole2024/table_s1_characteristics.docx"
    s4_path = raw_dir / "cole2024/table_s4_inferred_states.docx"
    s5_path = raw_dir / "cole2024/table_s5_state_assignments.xlsx"
    soft_path = raw_dir / "cole2024/GSE83523_family.soft.gz"
    counts_path = raw_dir / "cole2024/GSE83523_CE_blastomeres_rawcounts.txt.gz"
    s1 = read_s1(s1_path)
    s4_rows = read_s4(s4_path)
    s5 = read_s5(s5_path)
    titles = read_soft_titles(soft_path)
    raw_counts = read_raw_counts(counts_path)
    validate_soft_titles(s5, titles)
    attached = _validate_embryo_mapping(s5, s1)
    matches = [match_s5_state(value, s4_rows) for value in attached["Annotated State"]]
    count_report = validate_cell_counts(s4_rows, [match["state_id"] for match in matches])
    expected_report = {"exceptions": [{"state_id": "20", "declared": 12, "observed": 6}]}
    if count_report != expected_report:
        raise DataContractError(f"Cole Table S4 count report differs: {count_report}")
    _, report = filter_misaligned_cells(attached, raw_counts)
    if report["removed_embryos"] != list(MISALIGNED_EMBRYOS):
        raise DataContractError(f"Cole removed embryos differ: {report['removed_embryos']}")
    if len(report["out_of_range_cells"]) != MISALIGNED_CELL_COUNT:
        raise DataContractError(
            f"Cole out-of-range cells {len(report['out_of_range_cells'])}, "
            f"expected {MISALIGNED_CELL_COUNT}"
        )
    geo_ids = attached["GEO entry"].astype(str).tolist()
    if len(set(geo_ids)) != len(geo_ids):
        raise DataContractError("Cole Table S5 GEO entry values are not unique")
    missing_geo = sorted(set(geo_ids) - set(raw_counts.columns))
    if missing_geo:
        raise DataContractError(f"Cole raw count matrix is missing GEO entries: {missing_geo}")
    identifiers = raw_counts.index.astype(str).tolist()
    if len(gene_map) != len(identifiers) or gene_map["identifier"].tolist() != identifiers:
        raise DataContractError("Cole gene mapping identifiers do not match raw count rows")
    all_counts = raw_counts.loc[identifiers, geo_ids].to_numpy(dtype=np.int64)
    keep = gene_map["keep"].to_numpy(dtype=bool)
    kept_map = gene_map.loc[keep].reset_index(drop=True)
    kept_counts = all_counts[keep].T.astype(np.int32, copy=False)
    obs_rows: list[dict[str, object]] = []
    for row_number, (_, row) in enumerate(attached.iterrows()):
        match = matches[row_number]
        record = resolve_cole_label(str(row["Annotated State"]), s4_rows, ontology)
        embryo_id = str(row["normalized_embryo_id"])
        qc_pass = str(row["Embryo ID"]) not in MISALIGNED_EMBRYOS
        obs_rows.append(
            {
                "dataset": "cole",
                "platform": "CEL-Seq2",
                "batch": embryo_id,
                "embryo_id": embryo_id,
                "stage_nominal": str(row["stage"]),
                "label_raw": record.label_raw,
                "label_set": serialize_label_set(record.label_set),
                "label_kind": record.label_kind,
                "label_rule": record.label_rule,
                "cells_per_library": record.cells_per_library,
                "label_exact": record.label_exact,
                "n_counts": int(all_counts[:, row_number].sum()),
                "n_genes_detected": int((kept_counts[row_number] > 0).sum()),
                "qc_pass": qc_pass,
                "qc_reason": "" if qc_pass else "misaligned_embryo",
                "cole_sample_name": str(row["sample name"]),
                "cole_s5_embryo_id": str(row["Embryo ID"]),
                "cole_s4_state_id": str(match["state_id"]),
                "cole_n_transcripts_s5": int(row["Number of transcripts"]),
                "cole_cells_collected_s1": int(s1[embryo_id]["cells"]),
                "cole_misalignment_ratio": float(report["ratios"][str(row["GEO entry"])]),
            }
        )
    obs = pd.DataFrame(obs_rows, index=geo_ids)
    obs.index.name = None
    common_text = {column for column, kind in COMMON_OBS_COLUMNS.items() if kind == "category"}
    extras = {
        column
        for column in obs.columns
        if column.startswith("cole_") and obs[column].dtype == object
    }
    obs = _categorize(obs, common_text | extras)
    var = pd.DataFrame(
        {
            "ws290_name": kept_map["ws290_name"].tolist(),
            "source_identifier": kept_map["identifier"].tolist(),
            "biotype": kept_map["biotype"].tolist(),
        },
        index=kept_map["wbgene"].tolist(),
    )
    var.index.name = None
    var = _categorize(var, set(COMMON_VAR_COLUMNS))
    adata = anndata.AnnData(X=sp.csr_matrix(kept_counts), obs=obs, var=var)
    adata.uns["provenance"] = _provenance(
        raw_dir, [s1_path, s4_path, s5_path, soft_path, counts_path]
    )
    adata.uns["gene_mapping_summary"] = summarize_mapping(gene_map, "cole")
    selected = set(geo_ids)
    exclusions = pd.DataFrame(
        [
            {"entity": "raw_column", "source_id": str(column), "reason": "not_in_table_s5"}
            for column in raw_counts.columns
            if str(column) not in selected
        ],
        columns=["entity", "source_id", "reason"],
    ).sort_values(["entity", "source_id"], ignore_index=True)
    return adata, exclusions
