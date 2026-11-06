"""Write deterministic TSV tables for phase 0a.

Inputs
------
Pandas data frames and output paths.

Outputs
-------
UTF-8 TSV files with stable missing-value, boolean, and float formatting.

Design references
-----------------
Implementation charter §7.1 and task spec 0a T0.7.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from lgi.errors import DataContractError


def write_tsv(df: pd.DataFrame, path: Path) -> None:
    """Write a data frame as a deterministic phase 0a TSV.

    Parameters
    ----------
    df : pandas.DataFrame
        Table to write. The input frame is not modified.
    path : Path
        Destination TSV path; parent directories are created as needed.

    Returns
    -------
    None
        The table is written to ``path``.

    Raises
    ------
    DataContractError
        If a non-boolean column contains a Python or NumPy boolean value.
    OSError
        If the destination cannot be created or written.

    Notes
    -----
    Design ref: implementation charter §7.1 and task spec 0a T0.7. Boolean columns are
    written as lowercase ``true``/``false``. Category and nullable ``Int64`` columns need
    no special handling: pandas writes category labels and missing nullable integers as
    empty fields.
    """
    output = df.copy()
    for column in output.columns:
        series = output[column]
        if pd.api.types.is_bool_dtype(series.dtype):
            output[column] = series.map(
                lambda value: "" if pd.isna(value) else str(bool(value)).lower()
            )
            continue
        if any(isinstance(value, (bool, np.bool_)) for value in series.dropna().tolist()):
            raise DataContractError(
                f"TSV column {column!r} contains boolean values but is not boolean dtype"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(
        path,
        sep="\t",
        index=False,
        na_rep="",
        lineterminator="\n",
        float_format="%.10g",
    )
