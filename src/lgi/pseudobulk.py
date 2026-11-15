"""Compute within-dataset expression values and replicate pseudobulks.

Inputs
------
Backed or in-memory AnnData count matrices and the metadata rows from ``lgi.anchors``.

Outputs
-------
Log1p CP10k observation matrices and replicate-level weighted pseudobulk matrices.

Design references
-----------------
O1b amendment §2.6, design v0.5 §3.4, and phase 0c2 task spec §3 and T1.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import anndata
import numpy as np
import pandas as pd
from scipy import sparse

from lgi.errors import DataContractError
from lgi.labels import parse_label_set, serialize_label_set

CP_SCALE = 10000.0


def log_cp10k(adata: anndata.AnnData, obs_ids: Sequence[str]) -> np.ndarray:
    """Convert selected count rows to log1p CP10k values in requested order.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object whose ``X`` contains raw integer counts.
    obs_ids : sequence of str
        Observation identifiers in the order to read from ``adata``.

    Returns
    -------
    numpy.ndarray
        A float array with one log1p CP10k row per requested observation.

    Raises
    ------
    DataContractError
        If an observation is absent or has a non-positive total count.

    Notes
    -----
    Design ref: phase 0c2 §3 and E1. Only the requested rows are read, and the row order
    is preserved. Tintori's RPKM layer is intentionally not used.
    """
    requested = [str(value) for value in obs_ids]
    positions = adata.obs_names.get_indexer(requested)
    missing = [requested[index] for index, position in enumerate(positions) if position < 0]
    if missing:
        raise DataContractError(f"Observation IDs are absent from AnnData: {missing}")
    counts = adata.X[positions]
    if sparse.issparse(counts):
        values = counts.toarray()
    else:
        values = np.asarray(counts)
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    totals = values.sum(axis=1)
    invalid = (~np.isfinite(totals)) | (totals <= 0)
    if invalid.any():
        bad = [requested[index] for index in np.flatnonzero(invalid)]
        raise DataContractError(f"Observation count total is not positive: {bad}")
    return np.log1p(CP_SCALE * values / totals[:, None])


def label_weights(obs_of_one_embryo: pd.DataFrame) -> np.ndarray:
    """Compute atom-equal weights for observations from one embryo.

    Parameters
    ----------
    obs_of_one_embryo : pandas.DataFrame
        Rows from one embryo with ``label_set`` and ``cells_per_library`` columns.

    Returns
    -------
    numpy.ndarray
        One weight per input row, in the input order.

    Raises
    ------
    DataContractError
        If required columns are missing, a label set is empty, or a group has an invalid
        cell-count total.

    Notes
    -----
    Design ref: phase 0c2 §3 and R5. For every serialized label set L, the group total is
    |L| and the observation weight is |L| times its cells-per-library share.
    """
    required = {"label_set", "cells_per_library"}
    if not required.issubset(obs_of_one_embryo.columns):
        raise DataContractError(f"Embryo rows are missing columns {sorted(required)}")
    parsed = [parse_label_set(str(value)) for value in obs_of_one_embryo["label_set"]]
    if any(not cells for cells in parsed):
        raise DataContractError("Embryo rows contain an empty label_set")
    cells_per_library = pd.to_numeric(obs_of_one_embryo["cells_per_library"], errors="coerce")
    if cells_per_library.isna().any() or (cells_per_library <= 0).any():
        raise DataContractError("cells_per_library must be positive for embryo rows")
    totals: dict[frozenset[str], float] = {}
    for cells, count in zip(parsed, cells_per_library, strict=True):
        totals[cells] = totals.get(cells, 0.0) + float(count)
    weights = np.empty(len(parsed), dtype=float)
    for index, (cells, count) in enumerate(zip(parsed, cells_per_library, strict=True)):
        denominator = totals[cells]
        if denominator <= 0:
            raise DataContractError(
                f"Label set {serialize_label_set(cells)!r} has non-positive library total"
            )
        weights[index] = len(cells) * float(count) / denominator
    return weights


def _window_label_sets(window_row: Mapping[str, Any], side: str) -> frozenset[frozenset[str]]:
    """Read the semicolon-separated label sets for one unit-window side."""
    if "cells" in window_row and str(window_row.get("cells", "")):
        return frozenset({parse_label_set(str(window_row["cells"]))})
    raw = str(window_row.get(f"labels_{side}", ""))
    labels = frozenset(parse_label_set(value) for value in raw.split(";") if value)
    if not labels:
        raise DataContractError(f"Window {window_row.get('unit_id', '')!r} has no labels_{side}")
    return labels


def _complete_replicates(window_row: Mapping[str, Any], side: str) -> frozenset[str]:
    """Parse the complete-embryo list stored by the 0c1 census."""
    raw = str(window_row.get(f"p3_complete_embryos_{side}", ""))
    values = frozenset(value for value in raw.split(";") if value and value != "not_applicable")
    return values


def _eligible_ids(
    window_row: Mapping[str, Any], eligibility: pd.DataFrame, obs_ids: pd.Series
) -> frozenset[str]:
    """Return eligible Large observation IDs for one unit-window."""
    required = {"obs_id", "eligible_b"}
    if not required.issubset(eligibility.columns):
        raise DataContractError(f"Large eligibility is missing columns {sorted(required)}")
    selected = eligibility
    if "unit_id" in selected.columns:
        selected = selected.loc[
            selected["unit_id"].astype(str).eq(str(window_row.get("unit_id", "")))
        ]
    if "stage_a" in selected.columns:
        selected = selected.loc[
            selected["stage_a"].astype(str).eq(str(window_row.get("stage_a", "")))
        ]
    flag = selected["eligible_b"].map(
        lambda value: value if isinstance(value, (bool, np.bool_)) else str(value).lower() == "true"
    )
    ids = set(selected.loc[flag.astype(bool), "obs_id"].astype(str))
    available = set(obs_ids.astype(str))
    return frozenset(ids & available)


def _count_rescaled_groups(group: pd.DataFrame, weights: np.ndarray) -> int:
    """Count label groups whose atom-preserving weights differ from library counts."""
    count = 0
    offset = 0
    for _, label_group in group.groupby(group["label_set"].astype(str), sort=False):
        length = len(label_group)
        expected = pd.to_numeric(label_group["cells_per_library"], errors="raise").to_numpy(float)
        if np.any(np.abs(weights[offset : offset + length] - expected) > 1e-12):
            count += 1
        offset += length
    return count


def replicate_pseudobulks(
    window_row: Mapping[str, Any],
    side: str,
    obs: pd.DataFrame,
    adata: anndata.AnnData,
    eligibility: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Build one dataset's replicate pseudobulks for a 0c1 unit-window.

    Parameters
    ----------
    window_row : mapping
        One row from a 0c1 unit-window table.
    side : {"a", "b"}
        Side whose stage, labels, and complete-embryo list are selected.
    obs : pandas.DataFrame
        The QC-passing anchor observations for the AnnData dataset.
    adata : anndata.AnnData
        The matching raw-count AnnData object.
    eligibility : pandas.DataFrame, optional
        The 0c1 Large eligibility table when building Large side ``b`` replicates.

    Returns
    -------
    tuple[pandas.DataFrame, numpy.ndarray]
        Replicate metadata and a matrix of weighted mean log1p CP10k values, with rows
        matching the metadata and columns matching ``adata.var_names``.

    Raises
    ------
    DataContractError
        If the side, metadata, stage, complete-replicate list, or Large eligibility
        contract is invalid.

    Notes
    -----
    Design ref: phase 0c2 §§3 and 10, R5, and E2. Tintori and Cole use complete embryos;
    Large uses eligible observations and batches. The weighted mean is taken after the
    per-observation log1p CP10k transform.
    """
    if side not in {"a", "b"}:
        raise DataContractError(f"Replicate side must be 'a' or 'b', got {side!r}")
    required = {"obs_id", "stage_nominal", "label_set", "embryo_id", "batch"}
    if not required.issubset(obs.columns):
        raise DataContractError(f"Observation metadata is missing columns {sorted(required)}")
    dataset_values = set(obs.get("dataset", pd.Series(dtype=str)).astype(str))
    dataset = next(iter(dataset_values), "")
    if dataset not in {"tintori", "cole", "large"}:
        raise DataContractError(
            f"Observation metadata has invalid dataset values: {dataset_values}"
        )
    labels = _window_label_sets(window_row, side)
    parsed_labels = obs["label_set"].map(parse_label_set)
    target_cells = frozenset().union(*labels)
    selected = obs.loc[
        parsed_labels.map(lambda value: value in labels or value.issubset(target_cells))
    ].copy()
    stage = str(window_row.get(f"stage_{side}", ""))
    if dataset != "large":
        selected = selected.loc[selected["stage_nominal"].astype(str).eq(stage)].copy()
    if dataset == "large" and eligibility is not None:
        eligible_ids = _eligible_ids(window_row, eligibility, selected["obs_id"])
        selected = selected.loc[selected["obs_id"].astype(str).isin(eligible_ids)].copy()
    elif dataset == "large" and eligibility is None:
        raise DataContractError("Large replicate pseudobulks require eligibility")
    if dataset != "large":
        complete = _complete_replicates(window_row, side)
        selected = selected.loc[selected["embryo_id"].astype(str).isin(complete)].copy()
    if selected.empty:
        return pd.DataFrame(
            columns=["replicate", "n_obs", "weight_sum", "n_rescaled_labels"]
        ), np.empty((0, adata.n_vars), dtype=float)
    grouped = selected.groupby("batch" if dataset == "large" else "embryo_id", sort=True)
    metadata: list[dict[str, object]] = []
    values: list[np.ndarray] = []
    for replicate, group in grouped:
        group = group.copy()
        ids = group["obs_id"].astype(str).tolist()
        observation_values = log_cp10k(adata, ids)
        if dataset == "large":
            weights = np.ones(len(group), dtype=float)
            n_rescaled = 0
        else:
            weights = label_weights(group)
            n_rescaled = _count_rescaled_groups(group, weights)
        weight_sum = float(weights.sum())
        metadata.append(
            {
                "replicate": str(replicate),
                "n_obs": int(len(group)),
                "weight_sum": weight_sum,
                "n_rescaled_labels": n_rescaled,
            }
        )
        values.append(np.average(observation_values, axis=0, weights=weights))
    order = np.argsort([str(row["replicate"]) for row in metadata], kind="stable")
    ordered_metadata = [metadata[index] for index in order]
    ordered_values = np.asarray([values[index] for index in order], dtype=float)
    return (
        pd.DataFrame(
            ordered_metadata, columns=["replicate", "n_obs", "weight_sum", "n_rescaled_labels"]
        ),
        ordered_values,
    )
