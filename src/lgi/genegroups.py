"""Build expression-based estimation and evaluation gene groups.

Inputs
------
WS290 gene metadata, segment-specific window means, and Cole's literature-marker DOCX.

Outputs
-------
Deterministic gene-group rows, literature marker mappings, salted hold-out values, and
expression deciles.

Design references
-----------------
O1b amendment §§2.8–2.9 and phase 0c2 task spec §4 and T2.
"""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Collection, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from lgi.errors import DataContractError

EXPR_MIN = 0.5
EVAL_FRACTION = 0.2
HASH_SALT = "lgi-0c2:"
N_DECILES = 10

# Amendment §2.9: independent signal-dependent negative controls, including the three
# r2 additions and excluding med-1/med-2, which are maternal SKN-1 targets.
NEGATIVE_CONTROLS = (
    "ref-1",
    "hlh-26",
    "hlh-28",
    "hlh-29",
    "hlh-25",
    "hlh-27",
    "tbx-37",
    "tbx-38",
    "lin-12",
    "end-1",
    "end-3",
    "sdz-23",
    "sdz-26",
)


def read_literature_markers(path: Path) -> list[str]:
    """Read the Gene column from Cole Table S2's first DOCX table.

    Parameters
    ----------
    path : pathlib.Path
        DOCX file containing the ``Gene, PMID, Title, Reference`` table.

    Returns
    -------
    list[str]
        Gene names in source row order, excluding the header row.

    Raises
    ------
    DataContractError
        If the document, table, rows, or four-column schema is invalid.

    Notes
    -----
    Design ref: phase 0c2 §2 and §4.3, E6. The parser uses only ``zipfile`` and
    ``xml.etree.ElementTree`` so the literature source adds no dependency.
    """
    namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    try:
        with zipfile.ZipFile(path) as archive:
            document = archive.read("word/document.xml")
    except (OSError, KeyError, zipfile.BadZipFile) as error:
        raise DataContractError(f"Cannot read literature markers DOCX: {path}") from error
    try:
        root = ET.fromstring(document)
    except ET.ParseError as error:
        raise DataContractError(f"Literature markers DOCX has invalid XML: {path}") from error
    tables = root.findall(f".//{namespace}tbl")
    if len(tables) != 1:
        raise DataContractError(
            f"Literature markers DOCX has {len(tables)} tables, expected 1: {path}"
        )
    rows: list[list[str]] = []
    for row in tables[0].findall(f"{namespace}tr"):
        cells: list[str] = []
        for cell in row.findall(f"{namespace}tc"):
            cells.append("".join(text.text or "" for text in cell.iter(f"{namespace}t")).strip())
        rows.append(cells)
    if not rows or rows[0] != ["Gene", "PMID", "Title", "Reference"]:
        raise DataContractError(f"Literature markers table header is invalid: {path}")
    if any(len(row) != 4 for row in rows):
        raise DataContractError(f"Literature markers table does not have four columns: {path}")
    genes = [row[0] for row in rows[1:]]
    if any(not gene for gene in genes):
        raise DataContractError(f"Literature markers table has an empty gene name: {path}")
    return genes


def map_names(names: Sequence[str], ws290: pd.DataFrame) -> dict[str, str]:
    """Map literature names to exactly one Live WS290 WBGene.

    Parameters
    ----------
    names : sequence of str
        Public or sequence names from Cole Table S2.
    ws290 : pandas.DataFrame
        WS290 table with ``wbgene``, ``public_name``, ``sequence_name``, and ``status``.

    Returns
    -------
    dict[str, str]
        Each requested name mapped to its unique WBGene identifier.

    Raises
    ------
    DataContractError
        If a name has zero or multiple distinct Live WBGene matches, or required columns
        are absent.

    Notes
    -----
    Design ref: phase 0c2 §4.3 and E5. Matching is restricted to ``status == Live`` and
    accepts either ``sequence_name`` or ``public_name``.
    """
    required = {"wbgene", "public_name", "sequence_name", "status"}
    if not required.issubset(ws290.columns):
        raise DataContractError(f"WS290 table is missing columns {sorted(required)}")
    live = ws290.loc[ws290["status"].astype(str).eq("Live")]
    result: dict[str, str] = {}
    for name in names:
        text = str(name)
        matches = (
            live.loc[
                live["sequence_name"].astype(str).eq(text)
                | live["public_name"].astype(str).eq(text),
                "wbgene",
            ]
            .astype(str)
            .unique()
        )
        if len(matches) == 0:
            raise DataContractError(f"Literature gene {text!r} is unmapped in WS290")
        if len(matches) != 1:
            raise DataContractError(f"Literature gene {text!r} maps to multiple WBGene IDs")
        result[text] = str(matches[0])
    return result


def hash_unit(wbgene: str) -> float:
    """Return the deterministic hold-out hash value for one WBGene.

    Parameters
    ----------
    wbgene : str
        WBGene identifier.

    Returns
    -------
    float
        The SHA-256 integer divided by ``2**256``.

    Raises
    ------
    None

    Notes
    -----
    Design ref: phase 0c2 §4.3 and E4. This is a deterministic hash split, not a random
    draw, and includes the frozen ``HASH_SALT``.
    """
    digest = hashlib.sha256(f"{HASH_SALT}{wbgene}".encode()).hexdigest()
    return int(digest, 16) / 16**64


def deciles(levels: Sequence[float], wbgenes: Sequence[str]) -> np.ndarray:
    """Assign ten deterministic expression deciles with WBGene tie-breaking.

    Parameters
    ----------
    levels : sequence of float
        One dataset's mean window level per expressed gene.
    wbgenes : sequence of str
        WBGene identifiers aligned with ``levels``.

    Returns
    -------
    numpy.ndarray
        Integer deciles 1 through 10 aligned with the input order.

    Raises
    ------
    DataContractError
        If lengths differ, WBGene identifiers repeat, or a level is non-finite.

    Notes
    -----
    Design ref: phase 0c2 §4.4 and E21. Ranks are ascending by (level, WBGene), and
    ``1 + floor(10 * (rank - 1) / n)`` is used without quantile-edge ambiguity.
    """
    values = np.asarray(levels, dtype=float)
    names = np.asarray([str(value) for value in wbgenes], dtype=str)
    if len(values) != len(names):
        raise DataContractError("Decile levels and WBGene identifiers have different lengths")
    if len(set(names)) != len(names):
        raise DataContractError("Decile WBGene identifiers are not unique")
    if not np.isfinite(values).all():
        raise DataContractError("Decile levels must be finite")
    if len(values) == 0:
        return np.empty(0, dtype=np.int64)
    order = np.lexsort((names, values))
    ranks = np.empty(len(values), dtype=np.int64)
    ranks[order] = np.arange(1, len(values) + 1, dtype=np.int64)
    return 1 + (N_DECILES * (ranks - 1)) // len(values)


def gene_groups(
    ws290: pd.DataFrame,
    max_means: pd.DataFrame,
    universe_tc: Collection[str],
    universe_cl: Collection[str],
    v6_wbgenes: Collection[str],
    negative_wbgenes: Collection[str],
    no_tc_primary_anchor: pd.Series,
    late_tc: pd.Series,
) -> pd.DataFrame:
    """Build one global evaluation split and the two segment-specific groups.

    Parameters
    ----------
    ws290 : pandas.DataFrame
        WS290 metadata containing unique WBGene IDs and public names.
    max_means : pandas.DataFrame
        Index by WBGene with the four segment/dataset maximum-mean columns.
    universe_tc, universe_cl : collection of str
        WBGene universes shared by Tintori–Cole and Cole–Large.
    v6_wbgenes, negative_wbgenes : collection of str
        Mapped literature candidates and the frozen negative-control module.
    no_tc_primary_anchor, late_tc : pandas.Series
        Nullable-boolean flags aligned by WBGene; outside the tc universe they are true
        and missing respectively.

    Returns
    -------
    pandas.DataFrame
        The exact ``gene_groups.tsv`` columns, sorted by WBGene.

    Raises
    ------
    DataContractError
        If WBGene metadata, means, or flag indexes do not cover the union exactly.

    Notes
    -----
    Design ref: phase 0c2 §4, §8, §9 and E3/E5/E12/E23. Evaluation membership is global;
    expressed genes in that group are excluded from estimation in both segments.
    """
    required_ws290 = {"wbgene", "public_name"}
    required_means = {
        "max_mean_tintori_tc",
        "max_mean_cole_tc",
        "max_mean_cole_cl",
        "max_mean_large_cl",
    }
    if not required_ws290.issubset(ws290.columns):
        raise DataContractError(f"WS290 table is missing columns {sorted(required_ws290)}")
    if not required_means.issubset(max_means.columns):
        raise DataContractError(f"Maximum means are missing columns {sorted(required_means)}")
    if ws290["wbgene"].astype(str).duplicated().any():
        raise DataContractError("WS290 WBGene identifiers are not unique")
    tc = {str(value) for value in universe_tc}
    cl = {str(value) for value in universe_cl}
    wbgenes = sorted(tc | cl)
    means = max_means.copy()
    means.index = means.index.astype(str)
    if not set(wbgenes).issubset(means.index):
        missing = sorted(set(wbgenes) - set(means.index))
        raise DataContractError(f"Maximum means are missing WBGene rows: {missing}")
    metadata = ws290.copy()
    metadata["wbgene"] = metadata["wbgene"].astype(str)
    metadata = metadata.set_index("wbgene")
    if not set(wbgenes).issubset(metadata.index):
        missing = sorted(set(wbgenes) - set(metadata.index))
        raise DataContractError(f"WS290 metadata is missing WBGene rows: {missing}")
    no_anchor = no_tc_primary_anchor.reindex(wbgenes).astype("boolean")
    late = late_tc.reindex(wbgenes).astype("boolean")
    tc_rows = sorted(set(wbgenes) & tc)
    outside_tc = sorted(set(wbgenes) - tc)
    no_anchor.loc[outside_tc] = True
    late.loc[outside_tc] = pd.NA
    if no_anchor.loc[tc_rows].isna().any() or late.loc[tc_rows].isna().any():
        raise DataContractError("Gene flags are missing required WBGene values")
    rows: list[dict[str, object]] = []
    v6 = {str(value) for value in v6_wbgenes}
    negative = {str(value) for value in negative_wbgenes}
    for wbgene in wbgenes:
        row_means = means.loc[wbgene]
        in_tc = wbgene in tc
        in_cl = wbgene in cl
        expressed_tc = in_tc and all(
            float(row_means[column]) >= EXPR_MIN
            for column in ("max_mean_tintori_tc", "max_mean_cole_tc")
        )
        expressed_cl = in_cl and all(
            float(row_means[column]) >= EXPR_MIN
            for column in ("max_mean_cole_cl", "max_mean_large_cl")
        )
        reasons = []
        if wbgene in v6:
            reasons.append("v6_candidate")
        if wbgene in negative:
            reasons.append("negative_control")
        value = hash_unit(wbgene)
        if value < EVAL_FRACTION:
            reasons.append("held_out")
        evaluation = bool(reasons)
        rows.append(
            {
                "wbgene": wbgene,
                "public_name": str(metadata.loc[wbgene, "public_name"]),
                "in_tc": in_tc,
                "in_cl": in_cl,
                "max_mean_tintori_tc": row_means["max_mean_tintori_tc"],
                "max_mean_cole_tc": row_means["max_mean_cole_tc"],
                "max_mean_cole_cl": row_means["max_mean_cole_cl"],
                "max_mean_large_cl": row_means["max_mean_large_cl"],
                "expressed_tc": expressed_tc,
                "expressed_cl": expressed_cl,
                "hash_u": value,
                "evaluation": evaluation,
                "eval_reason": ";".join(reasons),
                "group_tc": (
                    "not_in_universe"
                    if not in_tc
                    else "not_expressed"
                    if not expressed_tc
                    else "evaluation"
                    if evaluation
                    else "estimation"
                ),
                "group_cl": (
                    "not_in_universe"
                    if not in_cl
                    else "not_expressed"
                    if not expressed_cl
                    else "evaluation"
                    if evaluation
                    else "estimation"
                ),
                "no_tc_primary_anchor": no_anchor.loc[wbgene],
                "late_tc": late.loc[wbgene],
            }
        )
    result = pd.DataFrame(rows)
    for column in ("no_tc_primary_anchor", "late_tc"):
        result[column] = result[column].astype("boolean")
    return result[
        [
            "wbgene",
            "public_name",
            "in_tc",
            "in_cl",
            "max_mean_tintori_tc",
            "max_mean_cole_tc",
            "max_mean_cole_cl",
            "max_mean_large_cl",
            "expressed_tc",
            "expressed_cl",
            "hash_u",
            "evaluation",
            "eval_reason",
            "group_tc",
            "group_cl",
            "no_tc_primary_anchor",
            "late_tc",
        ]
    ]
