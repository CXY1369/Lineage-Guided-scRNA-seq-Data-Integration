"""Build the benchmark library's cells from the Phase 1 inputs.

Inputs
------
One dataset's AnnData (raw counts and observation metadata), its anchor observation
table, the segment's unit-window rows, and for Large the frozen eligibility table.

Outputs
-------
Window members with their pseudobulk weights, chunked log1p CP10k values on chosen
genes, and the ``Cells`` of one side of a segment.

Design references
-----------------
Phase 0d2a.2 design note r2 §2; phase 0c2 §3 (``replicate_pseudobulks``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import anndata
import numpy as np
import pandas as pd
from scipy import sparse

from lgi.benchmark import Cells
from lgi.errors import DataContractError
from lgi.labels import parse_label_set
from lgi.pseudobulk import (
    CP_SCALE,
    _complete_replicates,
    _eligible_ids,
    _window_label_sets,
    label_weights,
)

LABELLED_KINDS = frozenset({"lineage", "cross_lineage"})


def window_members(
    window_row: Mapping[str, Any],
    side: str,
    obs: pd.DataFrame,
    eligibility: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """List the observations one replicate pseudobulk of a window averages, with weights.

    Parameters
    ----------
    window_row : mapping
        One 0c1 unit-window row.
    side : {"a", "b"}
        Side whose stage and complete-embryo list are used.
    obs : pandas.DataFrame
        The anchor observations of one dataset (``lgi.anchors.observations``).
    eligibility : pandas.DataFrame, optional
        The 0c1 Large eligibility table; required for Large.

    Returns
    -------
    pandas.DataFrame
        Columns ``obs_id``, ``replicate`` and ``weight``, grouped by replicate in sorted
        order: weight 1 for Large, ``label_weights`` within each embryo otherwise.

    Raises
    ------
    DataContractError
        If the side or the metadata is invalid, or Large has no eligibility table.

    Notes
    -----
    Design ref: 0d2a.2 r2 §2. The selection is that of
    ``pseudobulk.replicate_pseudobulks``, so the weighted mean of a replicate's members
    is its frozen pseudobulk; a test keeps the two equal.
    """
    if side not in {"a", "b"}:
        raise DataContractError(f"Replicate side must be 'a' or 'b', got {side!r}")
    required = {"obs_id", "stage_nominal", "label_set", "embryo_id", "batch"}
    if not required.issubset(obs.columns):
        raise DataContractError(f"Observation metadata is missing columns {sorted(required)}")
    datasets = set(obs.get("dataset", pd.Series(dtype=str)).astype(str))
    dataset = next(iter(datasets), "")
    if len(datasets) != 1 or dataset not in {"tintori", "cole", "large"}:
        raise DataContractError(f"Observation metadata has invalid dataset values: {datasets}")
    target_cells = frozenset().union(*_window_label_sets(window_row, side))
    parsed = obs["label_set"].map(parse_label_set)
    selected = obs.loc[parsed.map(lambda value: bool(value & target_cells))]
    if dataset == "large":
        if eligibility is None:
            raise DataContractError("Large window members require eligibility")
        eligible = _eligible_ids(window_row, eligibility, selected["obs_id"])
        selected = selected.loc[selected["obs_id"].astype(str).isin(eligible)]
    else:
        stage = str(window_row.get(f"stage_{side}", ""))
        selected = selected.loc[selected["stage_nominal"].astype(str).eq(stage)]
        complete = _complete_replicates(window_row, side)
        selected = selected.loc[selected["embryo_id"].astype(str).isin(complete)]
    frames = []
    key = "batch" if dataset == "large" else "embryo_id"
    for replicate, group in selected.groupby(key, sort=True):
        weights = np.ones(len(group)) if dataset == "large" else label_weights(group)
        frames.append(
            pd.DataFrame(
                {
                    "obs_id": group["obs_id"].astype(str).to_numpy(),
                    "replicate": str(replicate),
                    "weight": np.asarray(weights, dtype=float),
                }
            )
        )
    if not frames:
        return pd.DataFrame({"obs_id": [], "replicate": [], "weight": []})
    return pd.concat(frames, ignore_index=True)


def log_cp10k_columns(
    adata: anndata.AnnData,
    obs_ids: Sequence[str],
    positions: Sequence[int],
    *,
    chunk: int = 4096,
) -> np.ndarray:
    """Return log1p CP10k values of chosen genes, reading rows in chunks.

    Parameters
    ----------
    adata : anndata.AnnData
        Raw integer counts; may be backed.
    obs_ids : sequence of str
        Unique observation ids, in the order of the result's rows.
    positions : sequence of int
        Gene columns to keep; library sizes use every gene.
    chunk : int, default=4096
        Rows read at a time.

    Returns
    -------
    numpy.ndarray
        Equal to ``pseudobulk.log_cp10k(adata, obs_ids)[:, positions]``.

    Raises
    ------
    DataContractError
        If an id is absent or repeated, a library size is not positive, a gene
        position is outside the matrix, or ``chunk`` is below 1.

    Notes
    -----
    Design ref: 0d2a.2 r2 §2. Apart from the dense result (one row per id, one column per
    kept gene), a sparse ``X`` makes only the kept columns of one chunk dense; a dense ``X``
    is read a whole chunk of rows at a time, then sliced (r2.11 FX78, GPT-Sol r2.10 DOC-1;
    r2.12 FX82, GPT-Sol r2.11 DOC-2). The real files are CSR.
    """
    if chunk < 1:
        raise DataContractError(f"chunk must be at least 1, got {chunk}")
    columns = np.asarray(positions, dtype=int)
    if columns.ndim != 1 or (columns < 0).any() or (columns >= adata.n_vars).any():
        raise DataContractError(f"gene positions must lie in [0, {adata.n_vars})")
    requested = [str(value) for value in obs_ids]
    if len(set(requested)) != len(requested):
        raise DataContractError("Observation IDs are repeated")
    rows = np.asarray(adata.obs_names.get_indexer(requested))
    if (rows < 0).any():
        missing = [requested[index] for index in np.flatnonzero(rows < 0)]
        raise DataContractError(f"Observation IDs are absent from AnnData: {missing[:5]}")
    result = np.empty((len(requested), len(columns)), dtype=float)
    order = np.argsort(rows, kind="stable")
    for start in range(0, len(order), chunk):
        take = order[start : start + chunk]
        block = adata.X[rows[take]]
        if sparse.issparse(block):
            totals = np.asarray(block.sum(axis=1), dtype=float).reshape(-1)
            values = np.asarray(block[:, columns].toarray(), dtype=float)
        else:
            dense = np.asarray(block, dtype=float).reshape(len(take), -1)
            totals = dense.sum(axis=1)
            values = dense[:, columns]
        invalid = (~np.isfinite(totals)) | (totals <= 0)
        if invalid.any():
            bad = [requested[index] for index in take[invalid]]
            raise DataContractError(f"Observation count total is not positive: {bad[:5]}")
        result[take] = np.log1p(CP_SCALE * values / totals[:, None])
    return result


def side_cells(
    adata: anndata.AnnData,
    anchor_obs: pd.DataFrame,
    window_rows: Sequence[Mapping[str, Any]],
    side: str,
    genes: Sequence[str],
    *,
    role: str,
    eligibility: pd.DataFrame | None = None,
) -> Cells:
    """Build one side of a segment: every QC-passing observation, windows marked.

    Parameters
    ----------
    adata : anndata.AnnData
        The side's dataset.
    anchor_obs : pandas.DataFrame
        Its anchor observations, from which window members are selected.
    window_rows : sequence of mapping
        The segment's unit-window rows; a window is named by its ``unit_id``.
    side : {"a", "b"}
        The side's letter in the unit-window rows.
    genes : sequence of str
        The loaded genes (evaluation and V6), in the order of the expression columns.
    role : {"source", "target"}
        Target weights are the member weights. Source weights are two-level: each
        complete embryo of a window carries an equal share, split by its label weights.
    eligibility : pandas.DataFrame, optional
        The Large eligibility table.

    Returns
    -------
    Cells
        One row per QC-passing observation in ``obs_names`` order; weight 0 and an
        empty window outside every window; labels only for lineage and cross-lineage
        observations; ``features`` has no column (each method's input is 0d2b's).

    Raises
    ------
    DataContractError
        If an observation belongs to two windows, a member is not QC-passing, a
        member's replicate disagrees with its metadata, or a gene is absent.

    Notes
    -----
    Design ref: 0d2a.2 r2 §2 (D55 A, S1, S4).
    """
    if role not in {"source", "target"}:
        raise DataContractError(f"Unknown side role {role!r}")
    obs = adata.obs
    qc = obs["qc_pass"].astype(bool).to_numpy()
    ids = np.asarray(obs.index.astype(str))[qc]
    dataset = str(obs["dataset"].astype(str).iloc[0]) if len(obs) else ""
    key = "batch" if dataset == "large" else "embryo_id"
    replicate = obs[key].astype(str).to_numpy()[qc].astype(object)
    kinds = obs["label_kind"].astype(str).to_numpy()[qc]
    labels = np.where(
        np.isin(kinds, list(LABELLED_KINDS)), obs["label_set"].astype(str).to_numpy()[qc], ""
    ).astype(object)
    position = {obs_id: index for index, obs_id in enumerate(ids)}
    window = np.full(len(ids), "", dtype=object)
    weight = np.zeros(len(ids), dtype=float)
    for row in window_rows:
        unit = str(row["unit_id"])
        members = window_members(row, side, anchor_obs, eligibility)
        if members.empty:
            continue
        missing = [value for value in members["obs_id"] if value not in position]
        if missing:
            raise DataContractError(
                f"window {unit} has members that are not QC-passing: {missing[:5]}"
            )
        index = np.array([position[value] for value in members["obs_id"]], dtype=int)
        taken = window[index] != ""
        if taken.any():
            raise DataContractError(
                f"observation {ids[index[taken][0]]} is in windows "
                f"{window[index[taken][0]]} and {unit}"
            )
        if not np.array_equal(
            replicate[index].astype(str), members["replicate"].astype(str).to_numpy()
        ):
            raise DataContractError(f"window {unit} members disagree with their replicate labels")
        values = members["weight"].to_numpy(float)
        if role == "source":
            sums = (
                members.groupby("replicate", sort=False)["weight"].transform("sum").to_numpy(float)
            )
            values = values / sums / members["replicate"].nunique()
        window[index] = unit
        weight[index] = values
    gene_positions = adata.var_names.get_indexer([str(gene) for gene in genes])
    if (gene_positions < 0).any():
        absent = [g for g, p in zip(genes, gene_positions, strict=True) if p < 0]
        raise DataContractError(f"{dataset} has no genes {absent[:5]}")
    expression = log_cp10k_columns(adata, ids.tolist(), gene_positions)
    return Cells(
        ids.astype(object),
        window,
        replicate,
        labels,
        weight,
        expression,
        np.zeros((len(ids), 0)),
    )
