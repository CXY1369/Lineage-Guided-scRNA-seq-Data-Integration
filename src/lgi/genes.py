"""Map dataset gene identifiers to live WS290 WBGene identifiers.

Inputs
------
WS290 ``geneIDs`` and GPI2 files plus the three raw dataset gene lists.

Outputs
-------
Validated name indexes, per-row mapping tables, and mapping summaries.

Design references
-----------------
v0.5 D3–D5 and task spec 0a T4.
"""

from __future__ import annotations

import gzip
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from lgi.errors import DataContractError

_GENE_ID_COLUMNS = ["taxon_id", "wbgene", "public_name", "sequence_name", "status", "biotype"]
_WBGENE_PATTERN = re.compile(r"^WBGene\d{8}$")
_RULE_PRIORITY = {
    "wbgene": 0,
    "public": 1,
    "sequence": 2,
    "synonym": 3,
    "public_cf": 4,
    "sequence_cf": 5,
    "synonym_cf": 6,
}


def read_ws290_gene_ids(path: Path) -> pd.DataFrame:
    """Read and validate WS290 gene IDs.

    Parameters
    ----------
    path : Path
        Gzipped six-field WS290 geneIDs file.

    Returns
    -------
    pandas.DataFrame
        String columns plus ``ws290_name``.

    Raises
    ------
    DataContractError
        If a line does not have six fields or WBGene IDs repeat.

    Notes
    -----
    Design ref: task spec 0a T4.1. Empty names stay empty; ``ws290_name`` falls back to
    ``sequence_name`` when ``public_name`` is empty.
    """
    rows: list[list[str]] = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        for line_number, line in enumerate(handle, start=1):
            fields = line.rstrip("\r\n").split(",")
            if len(fields) != 6:
                raise DataContractError(
                    f"WS290 geneIDs line {line_number} has {len(fields)} fields, expected 6: {path}"
                )
            rows.append(fields)
    frame = pd.DataFrame(rows, columns=_GENE_ID_COLUMNS, dtype=str)
    if frame["wbgene"].duplicated().any():
        raise DataContractError(f"WS290 geneIDs has duplicate wbgene values: {path}")
    frame["ws290_name"] = frame["public_name"].where(
        frame["public_name"] != "", frame["sequence_name"]
    )
    return frame


def read_ws290_synonyms(path: Path) -> pd.DataFrame:
    """Read gene synonyms from GPI2 gene rows.

    Parameters
    ----------
    path : Path
        Gzipped 11-field GPI2 file.

    Returns
    -------
    pandas.DataFrame
        Sorted unique ``wbgene``/``synonym`` rows.

    Raises
    ------
    DataContractError
        If a non-comment line has the wrong number of fields or an invalid object ID.

    Notes
    -----
    Design ref: task spec 0a T4.1. Only field 5 equal to ``gene`` contributes synonyms;
    transcript rows are ignored.
    """
    rows: set[tuple[str, str]] = set()
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.startswith("!"):
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 11:
                raise DataContractError(
                    f"GPI2 line {line_number} has {len(fields)} fields, expected 11: {path}"
                )
            if not fields[0].startswith("WB:WBGene"):
                raise DataContractError(
                    f"GPI2 line {line_number} has invalid object ID {fields[0]!r}: {path}"
                )
            if fields[4] != "gene":
                continue
            wbgene = fields[0][3:]
            for synonym in fields[3].split("|"):
                synonym = synonym.strip()
                if synonym:
                    rows.add((wbgene, synonym))
    return pd.DataFrame(sorted(rows), columns=["wbgene", "synonym"], dtype=str)


@dataclass(frozen=True)
class NameIndex:
    """Index live WS290 names, synonyms, and dead-name collisions."""

    live: frozenset[str]
    status: dict[str, str]
    ws290_name: dict[str, str]
    biotype: dict[str, str]
    by_public: dict[str, frozenset[str]]
    by_sequence: dict[str, frozenset[str]]
    by_synonym: dict[str, frozenset[str]]
    by_public_cf: dict[str, frozenset[str]]
    by_sequence_cf: dict[str, frozenset[str]]
    by_synonym_cf: dict[str, frozenset[str]]
    dead_names: dict[str, frozenset[str]]


def _freeze_index(values: dict[str, set[str]]) -> dict[str, frozenset[str]]:
    return {key: frozenset(value) for key, value in values.items()}


def _casefold_index(values: dict[str, frozenset[str]]) -> dict[str, frozenset[str]]:
    merged: dict[str, set[str]] = defaultdict(set)
    for key, targets in values.items():
        merged[key.lower()].update(targets)
    return _freeze_index(merged)


def build_name_index(ws290: pd.DataFrame, synonyms: pd.DataFrame) -> NameIndex:
    """Build exact and case-insensitive indexes for WS290 names.

    Parameters
    ----------
    ws290 : pandas.DataFrame
        Output of :func:`read_ws290_gene_ids`.
    synonyms : pandas.DataFrame
        Output of :func:`read_ws290_synonyms`.

    Returns
    -------
    NameIndex
        Frozen-set name indexes and live/dead metadata.

    Raises
    ------
    DataContractError
        If required columns are missing.

    Notes
    -----
    Design ref: task spec 0a T4.2. Empty names are never keys, and non-Live synonym rows
    are ignored.
    """
    required_ws290 = set(_GENE_ID_COLUMNS + ["ws290_name"])
    if missing := sorted(required_ws290 - set(ws290.columns)):
        raise DataContractError(f"WS290 index input missing columns {missing}")
    if missing := sorted({"wbgene", "synonym"} - set(synonyms.columns)):
        raise DataContractError(f"WS290 synonym input missing columns {missing}")
    status = dict(zip(ws290["wbgene"], ws290["status"], strict=True))
    names = dict(zip(ws290["wbgene"], ws290["ws290_name"], strict=True))
    biotypes = dict(zip(ws290["wbgene"], ws290["biotype"], strict=True))
    live = frozenset(ws290.loc[ws290["status"] == "Live", "wbgene"])
    exact: dict[str, dict[str, set[str]]] = {
        "public": defaultdict(set),
        "sequence": defaultdict(set),
        "synonym": defaultdict(set),
    }
    dead: dict[str, set[str]] = defaultdict(set)
    for row in ws290.itertuples(index=False):
        values = row._asdict()
        wbgene = str(values["wbgene"])
        is_live = wbgene in live
        for key in ("public_name", "sequence_name"):
            value = str(values[key])
            if not value:
                continue
            if is_live:
                exact["public" if key == "public_name" else "sequence"][value].add(wbgene)
            else:
                dead[value].add(wbgene)
    for row in synonyms.itertuples(index=False):
        wbgene = str(row.wbgene)
        if wbgene in live and str(row.synonym):
            exact["synonym"][str(row.synonym)].add(wbgene)
    by_public = _freeze_index(exact["public"])
    by_sequence = _freeze_index(exact["sequence"])
    by_synonym = _freeze_index(exact["synonym"])
    return NameIndex(
        live=live,
        status=status,
        ws290_name=names,
        biotype=biotypes,
        by_public=by_public,
        by_sequence=by_sequence,
        by_synonym=by_synonym,
        by_public_cf=_casefold_index(by_public),
        by_sequence_cf=_casefold_index(by_sequence),
        by_synonym_cf=_casefold_index(by_synonym),
        dead_names=_freeze_index(dead),
    )


@dataclass(frozen=True)
class GeneMapping:
    """Describe one source identifier's mapping result."""

    identifier: str
    wbgene: str | None
    rule: str
    reason: str
    dead_name_collision: bool


def map_identifier(identifier: str, index: NameIndex) -> GeneMapping:
    """Map one source identifier using the fixed T4.2 rule order.

    Parameters
    ----------
    identifier : str
        Source gene identifier.
    index : NameIndex
        WS290 name indexes.

    Returns
    -------
    GeneMapping
        Mapping result and reason.

    Raises
    ------
    None

    Notes
    -----
    Design ref: task spec 0a T4.2. Exact indexes are checked before case-insensitive
    indexes; expression data is never consulted.
    """
    value = identifier.strip()
    if not value:
        return GeneMapping(value, None, "", "empty", False)
    if _WBGENE_PATTERN.fullmatch(value):
        if value in index.live:
            return GeneMapping(value, value, "wbgene", "", False)
        reason = "not_live" if value in index.status else "unknown_wbgene"
        return GeneMapping(value, None, "wbgene", reason, False)
    exact_indexes = (
        ("public", index.by_public, value),
        ("sequence", index.by_sequence, value),
        ("synonym", index.by_synonym, value),
        ("public_cf", index.by_public_cf, value.lower()),
        ("sequence_cf", index.by_sequence_cf, value.lower()),
        ("synonym_cf", index.by_synonym_cf, value.lower()),
    )
    for rule, names, key in exact_indexes:
        if key not in names:
            continue
        targets = names[key]
        if len(targets) != 1:
            return GeneMapping(value, None, rule, "ambiguous", False)
        wbgene = next(iter(targets))
        collision = rule in {"synonym", "synonym_cf"} and value in index.dead_names
        return GeneMapping(value, wbgene, rule, "", collision)
    if value in index.dead_names:
        return GeneMapping(value, None, "dead_name", "not_live", False)
    return GeneMapping(value, None, "", "unmapped", False)


def read_dataset_gene_list(dataset: str, raw_dir: Path) -> list[str]:
    """Read one dataset's source gene identifiers in file order.

    Parameters
    ----------
    dataset : str
        One of ``tintori``, ``cole``, or ``large``.
    raw_dir : Path
        Raw-data directory.

    Returns
    -------
    list[str]
        Source identifiers in their original order.

    Raises
    ------
    ValueError
        If ``dataset`` is unknown.

    Notes
    -----
    Design ref: task spec 0a T4.3. Reads use string dtype and preserve literal ``NA``.
    """
    if dataset == "tintori":
        files = sorted((raw_dir / "tintori2016/rpkm").glob("*_RPKM.txt.gz"))
        if not files:
            raise DataContractError(f"No Tintori RPKM files found under {raw_dir}")
        frame = pd.read_csv(
            files[0],
            sep="\t",
            header=None,
            usecols=[0],
            dtype=str,
            keep_default_na=False,
        )
        return frame.iloc[:, 0].tolist()
    if dataset == "cole":
        frame = pd.read_csv(
            raw_dir / "cole2024/GSE83523_CE_blastomeres_rawcounts.txt.gz",
            sep="\t",
            usecols=[0],
            dtype=str,
            keep_default_na=False,
        )
        return frame.iloc[:, 0].tolist()
    if dataset == "large":
        frame = pd.read_csv(
            raw_dir / "large2025/GSE292756_gene_annotations.csv.gz",
            usecols=["elegans_id"],
            dtype=str,
            keep_default_na=False,
        )
        return frame.loc[frame["elegans_id"] != "NA", "elegans_id"].tolist()
    raise ValueError(f"Unknown dataset name: {dataset}")


def map_dataset_genes(identifiers: Sequence[str], index: NameIndex) -> pd.DataFrame:
    """Map every source gene row and mark duplicate targets.

    Parameters
    ----------
    identifiers : Sequence[str]
        Source identifiers in input-file order.
    index : NameIndex
        WS290 name indexes.

    Returns
    -------
    pandas.DataFrame
        One row per input identifier with mapping and retention columns.

    Raises
    ------
    None

    Notes
    -----
    Design ref: task spec 0a T4.2. Duplicate targets use ws290-name equality first,
    then rule priority and input row index.
    """
    rows: list[dict[str, object]] = []
    for row_index, identifier in enumerate(identifiers):
        mapping = map_identifier(str(identifier), index)
        wbgene = mapping.wbgene
        rows.append(
            {
                "row_index": row_index,
                "identifier": mapping.identifier,
                "wbgene": wbgene or "",
                "rule": mapping.rule,
                "reason": mapping.reason,
                "ws290_name": index.ws290_name[wbgene] if wbgene else "",
                "biotype": index.biotype[wbgene] if wbgene else "",
                "renamed": bool(
                    wbgene
                    and mapping.rule != "wbgene"
                    and mapping.identifier != index.ws290_name[wbgene]
                ),
                "dead_name_collision": mapping.dead_name_collision,
                "keep": bool(wbgene),
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame.astype(
            {
                "row_index": "int64",
                "identifier": str,
                "wbgene": str,
                "rule": str,
                "reason": str,
                "ws290_name": str,
                "biotype": str,
                "renamed": bool,
                "dead_name_collision": bool,
                "keep": bool,
            }
        )
    for wbgene, group in frame[frame["wbgene"] != ""].groupby("wbgene", sort=False):
        exact_name = group[group["identifier"] == index.ws290_name[str(wbgene)]]
        if len(exact_name) == 1:
            winner = int(exact_name.index[0])
        else:
            winner = min(
                group.index,
                key=lambda position: (
                    _RULE_PRIORITY.get(str(frame.at[position, "rule"]), 99),
                    int(frame.at[position, "row_index"]),
                ),
            )
        for position in group.index:
            if position != winner:
                frame.at[position, "reason"] = "duplicate_target"
                frame.at[position, "keep"] = False
    return frame


SUMMARY_COLUMNS: tuple[str, ...] = (
    "dataset",
    "n_rows",
    "n_kept",
    "reason_empty",
    "reason_ambiguous",
    "reason_not_live",
    "reason_unknown_wbgene",
    "reason_unmapped",
    "reason_duplicate_target",
    "rule_wbgene",
    "rule_public",
    "rule_sequence",
    "rule_synonym",
    "rule_public_cf",
    "rule_sequence_cf",
    "rule_synonym_cf",
    "rule_dead_name",
    "rule_none",
    "n_dead_name_collision",
)


def summarize_mapping(df: pd.DataFrame, dataset: str) -> dict[str, int | str]:
    """Summarize mapping reasons and rules with fixed output keys.

    Parameters
    ----------
    df : pandas.DataFrame
        Result of :func:`map_dataset_genes`.
    dataset : str
        Dataset identifier.

    Returns
    -------
    dict[str, int | str]
        Exactly the keys in ``SUMMARY_COLUMNS`` and Python integer values.

    Raises
    ------
    None

    Notes
    -----
    Design ref: task spec 0a T4.2. Reason counts include duplicate-target rows; rule counts
    count all input rows.
    """
    result: dict[str, int | str] = {"dataset": dataset}
    result["n_rows"] = int(len(df))
    result["n_kept"] = int(df["keep"].sum())
    for reason in (
        "empty",
        "ambiguous",
        "not_live",
        "unknown_wbgene",
        "unmapped",
        "duplicate_target",
    ):
        result[f"reason_{reason}"] = int((df["reason"] == reason).sum())
    rules = (
        "wbgene",
        "public",
        "sequence",
        "synonym",
        "public_cf",
        "sequence_cf",
        "synonym_cf",
        "dead_name",
    )
    for rule in rules:
        result[f"rule_{rule}"] = int((df["rule"] == rule).sum())
    result["rule_none"] = int((df["rule"] == "").sum())
    result["n_dead_name_collision"] = int(df["dead_name_collision"].sum())
    return {column: result[column] for column in SUMMARY_COLUMNS}


def write_gene_mapping(df: pd.DataFrame, path: Path) -> None:
    """Write a gene mapping data frame as a deterministic TSV.

    Parameters
    ----------
    df : pandas.DataFrame
        Mapping data frame from :func:`map_dataset_genes`.
    path : Path
        Output TSV path.

    Returns
    -------
    None

    Raises
    ------
    OSError
        If the output cannot be written.

    Notes
    -----
    Design ref: implementation charter §7.1 and task spec 0a T4.2.
    """
    output = df.copy()
    for column in ("renamed", "dead_name_collision", "keep"):
        output[column] = output[column].map({True: "true", False: "false"})
    path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(
        path,
        sep="\t",
        index=False,
        na_rep="",
        lineterminator="\n",
        float_format="%.10g",
    )


def read_gene_mapping(path: Path) -> pd.DataFrame:
    """Read a gene mapping TSV written by :func:`write_gene_mapping`.

    Parameters
    ----------
    path : Path
        Mapping TSV path.

    Returns
    -------
    pandas.DataFrame
        Mapping frame with integer and boolean columns restored.

    Raises
    ------
    DataContractError
        If required columns are missing or boolean text is invalid.

    Notes
    -----
    Design ref: task spec 0a T4.2.
    """
    frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    required = {
        "row_index",
        "identifier",
        "wbgene",
        "rule",
        "reason",
        "ws290_name",
        "biotype",
        "renamed",
        "dead_name_collision",
        "keep",
    }
    if missing := sorted(required - set(frame.columns)):
        raise DataContractError(f"Gene mapping missing columns {missing}: {path}")
    frame["row_index"] = frame["row_index"].astype("int64")
    for column in ("renamed", "dead_name_collision", "keep"):
        values = set(frame[column])
        if not values <= {"true", "false"}:
            raise DataContractError(
                f"Gene mapping column {column} has invalid values {values}: {path}"
            )
        frame[column] = frame[column].map({"true": True, "false": False}).astype(bool)
    return frame
