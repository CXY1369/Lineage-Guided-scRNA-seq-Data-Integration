"""Define and validate the phase 0a AnnData schema.

Inputs
------
AnnData objects and phase 0a ``obs``/``var`` data frames.

Outputs
-------
Categorical text columns, schema validation, and content comparisons for ``.h5ad`` files.

Design references
-----------------
Implementation charter §7.3 and task spec 0a T5.1.
"""

from __future__ import annotations

import re
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import scipy.sparse as sp

from lgi.errors import DataContractError

COMMON_OBS_COLUMNS: dict[str, str] = {
    "dataset": "category",
    "platform": "category",
    "batch": "category",
    "embryo_id": "category",
    "stage_nominal": "category",
    "label_raw": "category",
    "label_set": "category",
    "label_kind": "category",
    "label_rule": "category",
    "cells_per_library": "int64",
    "label_exact": "bool",
    "n_counts": "int64",
    "n_genes_detected": "int64",
    "qc_pass": "bool",
    "qc_reason": "category",
}

COMMON_VAR_COLUMNS: dict[str, str] = {
    "ws290_name": "category",
    "source_identifier": "category",
    "biotype": "category",
}


def to_categorical_text(values: list[str] | tuple[str, ...] | pd.Series) -> pd.Categorical:
    """Return text values as a deterministic string categorical.

    Parameters
    ----------
    values : sequence[str]
        Text values to encode.

    Returns
    -------
    pandas.Categorical
        Values with sorted string categories.

    Raises
    ------
    None

    Notes
    -----
    Design ref: task spec 0a T5.1. Explicit categories keep h5ad text-column types stable
    across datasets and writes.
    """
    text = [str(value) for value in values]
    return pd.Categorical(text, categories=sorted(set(text)))


def _check_dtype(series: pd.Series, expected: str, location: str) -> None:
    if expected == "category":
        if not isinstance(series.dtype, pd.CategoricalDtype):
            raise DataContractError(f"{location} must have category dtype")
        if not all(isinstance(value, str) for value in series.cat.categories):
            raise DataContractError(f"{location} categories must be strings")
    elif str(series.dtype) != expected:
        raise DataContractError(f"{location} must have dtype {expected}, found {series.dtype}")


def validate_adata(adata: anndata.AnnData, dataset: str) -> None:
    """Validate a phase 0a AnnData object against the common schema.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object to validate.
    dataset : str
        Dataset-specific prefix and expected ``obs.dataset`` value.

    Returns
    -------
    None

    Raises
    ------
    DataContractError
        If the first schema check fails.

    Notes
    -----
    Design ref: task spec 0a T5.1. The check is intentionally strict about CSR int32 raw
    counts and dataset-prefixed extra fields.
    """
    for column, expected in COMMON_OBS_COLUMNS.items():
        if column not in adata.obs:
            raise DataContractError(f"obs is missing common column {column}")
        _check_dtype(adata.obs[column], expected, f"obs[{column!r}]")
    for column, expected in COMMON_VAR_COLUMNS.items():
        if column not in adata.var:
            raise DataContractError(f"var is missing common column {column}")
        _check_dtype(adata.var[column], expected, f"var[{column!r}]")
    values = set(adata.obs["dataset"].astype(str))
    if not values <= {dataset}:
        raise DataContractError(f"obs['dataset'] contains values other than {dataset!r}: {values}")
    if not adata.obs_names.is_unique:
        raise DataContractError("obs_names are not unique")
    if not adata.var_names.is_unique:
        raise DataContractError("var_names are not unique")
    if not all(re.fullmatch(r"WBGene\d{8}", str(name)) for name in adata.var_names):
        raise DataContractError("var_names contain a value that is not a WBGene ID")
    if not isinstance(adata.X, sp.csr_matrix):
        raise DataContractError("X must be a scipy.sparse.csr_matrix")
    if adata.X.dtype != np.dtype("int32"):
        raise DataContractError(f"X must have dtype int32, found {adata.X.dtype}")
    if np.any(adata.X.data < 0):
        raise DataContractError("X contains negative values")
    prefix = f"{dataset}_"
    for column in adata.obs.columns:
        if column not in COMMON_OBS_COLUMNS and not column.startswith(prefix):
            raise DataContractError(f"obs extra column {column!r} lacks prefix {prefix!r}")
    for column in adata.var.columns:
        if column not in COMMON_VAR_COLUMNS and not column.startswith(prefix):
            raise DataContractError(f"var extra column {column!r} lacks prefix {prefix!r}")
    for frame, common, location in (
        (adata.obs, COMMON_OBS_COLUMNS, "obs"),
        (adata.var, COMMON_VAR_COLUMNS, "var"),
    ):
        for column, series in frame.items():
            if column in common:
                continue
            dtype = series.dtype
            if pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
                continue
            _check_dtype(series, "category", f"{location}[{column!r}]")


def _sparse_equal(left: sp.spmatrix, right: sp.spmatrix) -> bool:
    if left.shape != right.shape:
        return False
    return (
        np.array_equal(left.indptr, right.indptr)
        and np.array_equal(left.indices, right.indices)
        and np.array_equal(left.data, right.data)
    )


def adata_content_equal(path_a: Path, path_b: Path) -> bool:
    """Compare the content fields relevant to deterministic h5ad output.

    Parameters
    ----------
    path_a : Path
        First h5ad file.
    path_b : Path
        Second h5ad file.

    Returns
    -------
    bool
        Whether X, obs, var, and layers are equal.

    Raises
    ------
    OSError
        If either file cannot be read.

    Notes
    -----
    Design ref: implementation charter §7.3 and task spec 0a T5.1. File-level HDF5
    timestamps are intentionally not compared.
    """
    first = anndata.read_h5ad(path_a)
    second = anndata.read_h5ad(path_b)
    try:
        if not _sparse_equal(first.X, second.X):
            return False
        pd.testing.assert_frame_equal(first.obs, second.obs)
        pd.testing.assert_frame_equal(first.var, second.var)
        if set(first.layers) != set(second.layers):
            return False
        for name in first.layers:
            if not _sparse_equal(first.layers[name], second.layers[name]):
                return False
    except (AssertionError, AttributeError, TypeError):
        return False
    return True
