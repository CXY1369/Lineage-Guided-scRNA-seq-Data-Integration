"""Read Tintori sample metadata used for source expansion.

Inputs
------
Tintori Table S1 Excel workbook under ``data/raw/tintori2016``.

Outputs
-------
Validated Table S1 data frames and parsed sample-name fields.

Design references
-----------------
Task spec 0a T1.1, T1.3, and T5.2.
"""

from __future__ import annotations

import re
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import scipy.sparse as sp

from lgi.errors import DataContractError
from lgi.genes import summarize_mapping
from lgi.h5ad_schema import COMMON_OBS_COLUMNS, COMMON_VAR_COLUMNS, to_categorical_text
from lgi.labels import resolve_tintori_label, serialize_label_set
from lgi.ontology import Ontology
from lgi.provenance import git_state, sha256_file

SAMPLE_PATTERN = re.compile(r"^(st\d+)_([A-Za-z0-9]+)_(\d+)-cell_r(\d+)$")

_TABLE_S1_COLUMNS = (
    "sample",
    "NCBI GEO accession",
    "Usable Quality?",
    "estimated pg mRNA",
    "Number of Genes Detected",
    "Number of Unique Worm Reads",
    "Number of ERCC reads",
)


def read_table_s1(path: Path) -> pd.DataFrame:
    """Read and validate Tintori Table S1.

    Parameters
    ----------
    path : Path
        Tintori Table S1 workbook.

    Returns
    -------
    pandas.DataFrame
        The 219 rows in source order.

    Raises
    ------
    DataContractError
        If required columns, row count, or identifier uniqueness is invalid.

    Notes
    -----
    Design ref: task spec 0a T1.3 and T5.2. The workbook is read with xlrd as specified.
    """
    frame = pd.read_excel(path, engine="xlrd", header=0)
    missing = [column for column in _TABLE_S1_COLUMNS if column not in frame.columns]
    if missing:
        raise DataContractError(f"Table S1 missing columns {missing}: {path}")
    if len(frame) != 219:
        raise DataContractError(f"Table S1 has {len(frame)} rows, expected 219: {path}")
    for column in ("sample", "NCBI GEO accession"):
        if frame[column].duplicated().any():
            raise DataContractError(f"Table S1 has duplicate {column}: {path}")
    return frame


def parse_sample_name(name: str) -> dict[str, str | int]:
    """Parse a Tintori sample name into its stable components.

    Parameters
    ----------
    name : str
        Sample name from Table S1.

    Returns
    -------
    dict[str, str | int]
        ``st_id``, ``raw_label``, ``stage_cells``, and ``replicate`` fields.

    Raises
    ------
    DataContractError
        If ``name`` does not match the pinned sample-name grammar.

    Notes
    -----
    Design ref: task spec 0a T1.1 and T5.2.
    """
    match = SAMPLE_PATTERN.fullmatch(name)
    if match is None:
        raise DataContractError(f"Invalid Tintori sample name {name!r}")
    st_id, raw_label, stage_cells, replicate = match.groups()
    return {
        "st_id": st_id,
        "raw_label": raw_label,
        "stage_cells": int(stage_cells),
        "replicate": int(replicate),
    }


def read_rpkm_file(path: Path) -> pd.DataFrame:
    """Read and validate one Tintori four-column RPKM file.

    Parameters
    ----------
    path : Path
        Gzipped tab-separated RPKM file.

    Returns
    -------
    pandas.DataFrame
        Columns ``gene``, ``reads``, ``length``, and ``rpkm`` with validated numeric types.

    Raises
    ------
    DataContractError
        If the shape, numeric ranges, or gene uniqueness is invalid.

    Notes
    -----
    Design ref: task spec 0a T5.2. Reads and lengths are bounded by the int32 X contract.
    """
    try:
        frame = pd.read_csv(
            path,
            sep="\t",
            header=None,
            names=["gene", "reads", "length", "rpkm"],
            dtype={"gene": str, "reads": str, "length": str, "rpkm": str},
            keep_default_na=False,
        )
    except (ValueError, pd.errors.ParserError) as error:
        raise DataContractError(f"Tintori RPKM file has invalid columns: {path}") from error
    if frame.shape[1] != 4:
        raise DataContractError(
            f"Tintori RPKM file has {frame.shape[1]} columns, expected 4: {path}"
        )
    if frame["gene"].duplicated().any():
        raise DataContractError(f"Tintori RPKM file has duplicate genes: {path}")
    try:
        reads = pd.to_numeric(frame["reads"], errors="raise")
        lengths = pd.to_numeric(frame["length"], errors="raise")
        rpkm = pd.to_numeric(frame["rpkm"], errors="raise")
    except (TypeError, ValueError) as error:
        raise DataContractError(f"Tintori RPKM file has non-numeric values: {path}") from error
    if not (reads == reads.astype("int64")).all() or not (lengths == lengths.astype("int64")).all():
        raise DataContractError(f"Tintori RPKM reads and length must be integers: {path}")
    if (
        (reads < 0).any()
        or (lengths < 0).any()
        or (reads > np.iinfo(np.int32).max).any()
        or (lengths > np.iinfo(np.int32).max).any()
    ):
        raise DataContractError(f"Tintori RPKM reads and length exceed allowed range: {path}")
    if (rpkm < 0).any():
        raise DataContractError(f"Tintori RPKM values must be non-negative: {path}")
    return pd.DataFrame(
        {
            "gene": frame["gene"].astype(str),
            "reads": reads.astype("int64"),
            "length": lengths.astype("int64"),
            "rpkm": rpkm.astype("float64"),
        }
    )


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


def load_tintori(
    raw_dir: Path, ontology: Ontology, gene_map: pd.DataFrame
) -> tuple[anndata.AnnData, pd.DataFrame]:
    """Load usable Tintori libraries into the common AnnData schema.

    Parameters
    ----------
    raw_dir : Path
        Root directory containing Tintori raw files.
    ontology : Ontology
        Sulston ontology used for closed-label resolution.
    gene_map : pandas.DataFrame
        T4 mapping table for the reference RPKM gene order.

    Returns
    -------
    tuple[anndata.AnnData, pandas.DataFrame]
        AnnData for 164 usable samples and the 55-row exclusion table.

    Raises
    ------
    DataContractError
        If source rows, gene order, or mapping contracts differ.

    Notes
    -----
    Design ref: task spec 0a T5.2 and T5.7. Raw reads are retained as int32 X; no
    normalization is performed.
    """
    table_path = raw_dir / "tintori2016/table_s1_samples.xls"
    table = read_table_s1(table_path)
    usable = table[table["Usable Quality?"] == "Yes"].copy()
    reference_path = sorted((raw_dir / "tintori2016/rpkm").glob("*_RPKM.txt.gz"))[0]
    reference = read_rpkm_file(reference_path)
    if len(gene_map) != len(reference):
        raise DataContractError(
            f"Tintori gene mapping has {len(gene_map)} rows, expected {len(reference)}: "
            f"{reference_path}"
        )
    if gene_map["identifier"].tolist() != reference["gene"].tolist():
        raise DataContractError(f"Tintori gene mapping identifiers do not match: {reference_path}")
    keep = gene_map["keep"].to_numpy(dtype=bool)
    kept_map = gene_map.loc[keep].reset_index(drop=True)
    obs_rows: list[dict[str, object]] = []
    matrices: list[np.ndarray] = []
    rpkm_matrices: list[np.ndarray] = []
    used_paths = [table_path]
    for _, row in usable.iterrows():
        values = row
        sample = str(values["sample"])
        gsm = str(values["NCBI GEO accession"])
        parsed = parse_sample_name(sample)
        st_id = str(parsed["st_id"])
        path = raw_dir / f"tintori2016/rpkm/{gsm}_{st_id}_RPKM.txt.gz"
        current = read_rpkm_file(path)
        used_paths.append(path)
        if current["gene"].tolist() != reference["gene"].tolist():
            raise DataContractError(f"Tintori gene order differs for {path}")
        record = resolve_tintori_label(str(parsed["raw_label"]), ontology)
        reads = current["reads"].to_numpy(dtype=np.int64)
        matrices.append(reads[keep].astype(np.int32, copy=False))
        rpkm_matrices.append(current["rpkm"].to_numpy(dtype=np.float32)[keep])
        obs_rows.append(
            {
                "dataset": "tintori",
                "platform": "SMARTer",
                "batch": f"T{parsed['stage_cells']}_r{parsed['replicate']}",
                "embryo_id": f"T{parsed['stage_cells']}_r{parsed['replicate']}",
                "stage_nominal": f"{parsed['stage_cells']}-cell",
                "label_raw": record.label_raw,
                "label_set": serialize_label_set(record.label_set),
                "label_kind": record.label_kind,
                "label_rule": record.label_rule,
                "cells_per_library": record.cells_per_library,
                "label_exact": record.label_exact,
                "n_counts": int(reads.sum()),
                "n_genes_detected": int((reads[keep] > 0).sum()),
                "qc_pass": True,
                "qc_reason": "",
                "tintori_sample": sample,
                "tintori_st_id": parsed["st_id"],
                "tintori_replicate": int(parsed["replicate"]),
                "tintori_estimated_pg_mrna": float(values["estimated pg mRNA"]),
                "tintori_n_genes_detected_s1": int(values["Number of Genes Detected"]),
                "tintori_n_worm_reads_s1": int(values["Number of Unique Worm Reads"]),
                "tintori_n_ercc_reads_s1": int(values["Number of ERCC reads"]),
            }
        )
    obs = pd.DataFrame(obs_rows)
    obs.index = usable["NCBI GEO accession"].astype(str).tolist()
    obs.index.name = None
    common_text = {column for column, kind in COMMON_OBS_COLUMNS.items() if kind == "category"}
    extras = {
        column
        for column in obs.columns
        if column.startswith("tintori_") and obs[column].dtype == object
    }
    obs = _categorize(obs, common_text | extras)
    var = pd.DataFrame(
        {
            "ws290_name": kept_map["ws290_name"].tolist(),
            "source_identifier": kept_map["identifier"].tolist(),
            "biotype": kept_map["biotype"].tolist(),
            "tintori_length": reference.loc[keep, "length"].astype("int64").tolist(),
        },
        index=kept_map["wbgene"].tolist(),
    )
    var.index.name = None
    var = _categorize(var, set(COMMON_VAR_COLUMNS))
    adata = anndata.AnnData(
        X=sp.csr_matrix(np.vstack(matrices), dtype=np.int32),
        obs=obs,
        var=var,
        layers={"rpkm": sp.csr_matrix(np.vstack(rpkm_matrices), dtype=np.float32)},
    )
    adata.uns["provenance"] = _provenance(raw_dir, used_paths)
    adata.uns["gene_mapping_summary"] = summarize_mapping(gene_map, "tintori")
    exclusions = pd.DataFrame(
        [
            {
                "entity": "sample",
                "source_id": str(row["NCBI GEO accession"]),
                "reason": "usable_quality:No",
            }
            for _, row in table[table["Usable Quality?"] != "Yes"].iterrows()
        ],
        columns=["entity", "source_id", "reason"],
    ).sort_values(["entity", "source_id"], ignore_index=True)
    return adata, exclusions
