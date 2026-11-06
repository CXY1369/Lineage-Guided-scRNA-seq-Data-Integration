"""Summarize phase 0a AnnData quality-control metadata.

Inputs
------
Validated phase 0a AnnData objects and their observation metadata.

Outputs
-------
QC count tables, batch library-size quantiles, and Tintori completeness tables.

Design references
-----------------
Task spec 0a T6.
"""

from __future__ import annotations

from collections import Counter

import anndata
import numpy as np
import pandas as pd


def qc_counts(adata: anndata.AnnData) -> pd.DataFrame:
    """Count observations by stage, label, and QC status.

    Parameters
    ----------
    adata : anndata.AnnData
        Validated phase 0a AnnData object.

    Returns
    -------
    pandas.DataFrame
        Columns ``stage_nominal``, ``label_raw``, ``qc_pass``, ``qc_reason``, and ``n_obs``.

    Raises
    ------
    KeyError
        If required observation columns are absent.

    Notes
    -----
    Design ref: task spec 0a T6.1. Large naturally groups by its empty stage value.
    """
    columns = ["stage_nominal", "label_raw", "qc_pass", "qc_reason"]
    result = (
        adata.obs.groupby(columns, sort=True, observed=True, dropna=False)
        .size()
        .reset_index(name="n_obs")
    )
    result["n_obs"] = result["n_obs"].astype("int64")
    return result


def library_size_quantiles(adata: anndata.AnnData) -> pd.DataFrame:
    """Summarize library-size and detected-gene quantiles by QC-passing batch.

    Parameters
    ----------
    adata : anndata.AnnData
        Validated phase 0a AnnData object.

    Returns
    -------
    pandas.DataFrame
        One row per batch with seven quantiles for counts and detected genes.

    Raises
    ------
    KeyError
        If required observation columns are absent.

    Notes
    -----
    Design ref: task spec 0a T6.1. Quantiles use NumPy's linear interpolation method.
    """
    quantile_names = ("q000", "q005", "q025", "q050", "q075", "q095", "q100")
    probabilities = np.array([0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
    columns = ["batch", "n_obs"]
    columns.extend(f"n_counts_{name}" for name in quantile_names)
    columns.extend(f"n_genes_detected_{name}" for name in quantile_names)
    rows: list[dict[str, object]] = []
    passing = adata.obs.loc[adata.obs["qc_pass"].astype(bool)]
    for batch, frame in passing.groupby("batch", sort=True, observed=True, dropna=False):
        counts = np.quantile(
            frame["n_counts"].to_numpy(dtype=float), probabilities, method="linear"
        )
        genes = np.quantile(
            frame["n_genes_detected"].to_numpy(dtype=float), probabilities, method="linear"
        )
        row: dict[str, object] = {"batch": str(batch), "n_obs": int(len(frame))}
        row.update(
            {f"n_counts_{name}": value for name, value in zip(quantile_names, counts, strict=True)}
        )
        row.update(
            {
                f"n_genes_detected_{name}": value
                for name, value in zip(quantile_names, genes, strict=True)
            }
        )
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def tintori_embryo_completeness(adata: anndata.AnnData) -> pd.DataFrame:
    """Assess completeness of Tintori 16-cell embryos.

    Parameters
    ----------
    adata : anndata.AnnData
        Tintori AnnData object with embryo and raw label metadata.

    Returns
    -------
    pandas.DataFrame
        Per-embryo tube counts, completeness, and multiset differences.

    Raises
    ------
    KeyError
        If ``embryo_id`` or ``label_raw`` is absent.

    Notes
    -----
    Design ref: task spec 0a T6.1. Missing and excess labels preserve multiplicity.
    """
    expected = Counter(
        {
            "ABalx": 2,
            "ABarx": 2,
            "ABplx": 2,
            "ABprx": 2,
            "MSx1": 1,
            "MSx2": 1,
            "Cx1": 1,
            "Cx2": 1,
            "Ea": 1,
            "Ep": 1,
            "D": 1,
            "P4": 1,
        }
    )
    rows: list[dict[str, object]] = []
    selected = adata.obs.loc[adata.obs["embryo_id"].astype(str).str.startswith("T16_")]
    for embryo_id, frame in selected.groupby("embryo_id", sort=True, observed=True):
        observed = Counter(str(label) for label in frame["label_raw"])
        missing = sorted((expected - observed).elements())
        excess = sorted((observed - expected).elements())
        missing_text = "|".join(missing)
        excess_text = "|".join(excess)
        rows.append(
            {
                "embryo_id": str(embryo_id),
                "n_tubes": int(len(frame)),
                "complete": missing_text == "" and excess_text == "",
                "missing_labels": missing_text,
                "excess_labels": excess_text,
            }
        )
    return pd.DataFrame(
        rows,
        columns=["embryo_id", "n_tubes", "complete", "missing_labels", "excess_labels"],
    )
