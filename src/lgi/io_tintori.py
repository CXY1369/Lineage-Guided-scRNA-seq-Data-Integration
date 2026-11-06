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

import pandas as pd

from lgi.errors import DataContractError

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
