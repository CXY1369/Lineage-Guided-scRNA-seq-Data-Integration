"""Read Large 2025 annotations and stream its MatrixMarket counts.

Inputs
------
Large cell/gene annotations and the gzipped coordinate matrix under ``data/raw/large2025``.

Outputs
-------
Validated annotation frames, streamed backbone count matrices, Large AnnData, and exclusions.

Design references
-----------------
v0.5 §0, §1 F2, §2.1 and task spec 0a T5.4–T5.7.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import scipy.sparse as sp

from lgi.errors import DataContractError
from lgi.genes import summarize_mapping
from lgi.h5ad_schema import COMMON_OBS_COLUMNS, COMMON_VAR_COLUMNS, to_categorical_text
from lgi.labels import resolve_large_label, serialize_label_set
from lgi.ontology import Ontology
from lgi.provenance import h5ad_provenance

BACKBONE_FILTER = {"species": "C.elegans", "genotype": "wt", "filter": "none"}
V3_BATCHES = frozenset({"Ce_wt_600_minutes"})
LARGE_CELL_COLUMNS: dict[str, str] = {
    "cell_type": "str",
    "lineage_broad": "str",
    "species": "str",
    "n.umi": "int64",
    "barcode": "str",
    "packer_cell.type": "str",
    "packer_cell.subtype": "str",
    "packer_plot.cell.type": "str",
    "packer_lineage": "str",
    "smoothed.embryo.time": "float64",
    "embryo.time.bin": "str",
    "germline_pseudotime": "float64",
    "time.point": "str",
    "batch": "str",
    "genotype": "str",
    "filter": "str",
    "mt.frac": "float64",
    "cel_lineage_broad": "str",
    "cbr_lineage_broad": "str",
    "cel_lineage_complete": "str",
    "cbr_lineage_complete": "str",
    "lineage_complete": "str",
}

_MATRIX_BANNER = "%%MatrixMarket matrix coordinate integer general"
_MATRIX_SIZE = (27138, 425174, 361532011)


def read_cell_annotations(path: Path) -> pd.DataFrame:
    """Read and validate the Large cell annotation table.

    Parameters
    ----------
    path : Path
        Gzipped Large cell annotations CSV.

    Returns
    -------
    pandas.DataFrame
        425,174 typed annotation rows.

    Raises
    ------
    DataContractError
        If columns, row count, barcodes, or empty text values differ from T5.4.

    Notes
    -----
    Design ref: task spec 0a T5.4. ``keep_default_na=False`` preserves literal strings.
    """
    frame = pd.read_csv(path, keep_default_na=False, dtype=LARGE_CELL_COLUMNS)
    columns = list(frame.columns)
    if columns != list(LARGE_CELL_COLUMNS):
        raise DataContractError(f"Large cell annotation columns differ from specification: {path}")
    if len(frame) != 425174:
        raise DataContractError(
            f"Large cell annotations has {len(frame)} rows, expected 425174: {path}"
        )
    if frame["barcode"].duplicated().any():
        raise DataContractError(f"Large cell annotations has duplicate barcodes: {path}")
    text_columns = [column for column, dtype in LARGE_CELL_COLUMNS.items() if dtype == "str"]
    if (frame[text_columns] == "").any().any():
        raise DataContractError(f"Large cell annotations contain empty text values: {path}")
    return frame


def read_gene_annotations(path: Path) -> pd.DataFrame:
    """Read and validate the Large gene annotation table.

    Parameters
    ----------
    path : Path
        Gzipped Large gene annotations CSV.

    Returns
    -------
    pandas.DataFrame
        27,138 string annotation rows.

    Raises
    ------
    DataContractError
        If row or column counts differ from T5.4.

    Notes
    -----
    Design ref: task spec 0a T5.4. Missing ``elegans_id`` values remain literal ``NA``.
    """
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if len(frame) != 27138 or frame.shape[1] != 7:
        raise DataContractError(
            f"Large gene annotations has shape {frame.shape}, expected (27138, 7): {path}"
        )
    if "elegans_id" not in frame or "elegans_gene_short_name" not in frame:
        raise DataContractError(f"Large gene annotations is missing required columns: {path}")
    return frame


def select_backbone(annotations: pd.DataFrame) -> np.ndarray:
    """Return sorted row positions satisfying the pinned Large backbone filter.

    Parameters
    ----------
    annotations : pandas.DataFrame
        Large cell annotation frame.

    Returns
    -------
    numpy.ndarray
        Sorted zero-based row positions.

    Raises
    ------
    DataContractError
        If the selected count is not 106,388.

    Notes
    -----
    Design ref: v0.5 §1 F2 and task spec 0a T5.4.
    """
    mask = (
        (annotations["species"] == BACKBONE_FILTER["species"])
        & (annotations["genotype"] == BACKBONE_FILTER["genotype"])
        & (annotations["filter"] == BACKBONE_FILTER["filter"])
    )
    positions = np.flatnonzero(mask.to_numpy())
    if len(positions) != 106388:
        raise DataContractError(f"Large backbone has {len(positions)} cells, expected 106388")
    return positions


def read_mtx_header(path: Path) -> tuple[int, int, int]:
    """Read and validate a gzipped MatrixMarket banner and size line.

    Parameters
    ----------
    path : Path
        Gzipped coordinate MatrixMarket file.

    Returns
    -------
    tuple[int, int, int]
        Gene rows, cell columns, and coordinate count.

    Raises
    ------
    DataContractError
        If the banner, size line, or integer fields are invalid.

    Notes
    -----
    Design ref: task spec 0a T5.4. The data line is required immediately after the banner.
    """
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        banner = handle.readline().rstrip("\n")
        size_line = handle.readline().strip()
    if banner != _MATRIX_BANNER:
        raise DataContractError(f"Large matrix has invalid MatrixMarket banner {banner!r}: {path}")
    if not size_line or size_line.startswith("%"):
        raise DataContractError(f"Large matrix size line is invalid: {path}")
    fields = size_line.split()
    if len(fields) != 3:
        raise DataContractError(f"Large matrix size line has {len(fields)} fields: {path}")
    try:
        return tuple(int(field) for field in fields)  # type: ignore[return-value]
    except ValueError as error:
        raise DataContractError(f"Large matrix size line is not integer-valued: {path}") from error


def read_mtx_columns(
    path: Path, keep_columns: np.ndarray, *, chunk_rows: int = 20_000_000
) -> tuple[sp.csr_matrix, np.ndarray, dict[str, int]]:
    """Stream a gzipped MatrixMarket coordinate matrix for selected cell columns.

    Parameters
    ----------
    path : Path
        Gzipped coordinate MatrixMarket matrix.
    keep_columns : numpy.ndarray
        Sorted unique zero-based cell positions to retain.
    chunk_rows : int, default=20_000_000
        Maximum coordinate rows passed to pandas per chunk.

    Returns
    -------
    tuple[scipy.sparse.csr_matrix, numpy.ndarray, dict[str, int]]
        Cell-by-gene CSR matrix, full-gene column sums, and pinned streaming statistics.

    Raises
    ------
    DataContractError
        If the header, coordinates, values, duplicate pairs, or total count is invalid.

    Notes
    -----
    Design ref: task spec 0a T5.4. This helper accepts any positive MatrixMarket dimensions;
    ``load_large`` enforces the fixed Large dimensions before calling it. The coordinate stream
    is never loaded as a whole; explicit zeros are accepted, counted, then eliminated after
    duplicate checking.
    """
    header = read_mtx_header(path)
    if any(value <= 0 for value in header):
        raise DataContractError(f"Large matrix header must contain positive sizes: {path}")
    keep = np.asarray(keep_columns, dtype=np.int64)
    if len(keep) and (np.any(keep < 0) or np.any(keep >= header[1])):
        raise DataContractError("Large matrix keep_columns contains an out-of-range position")
    if len(keep) and (np.any(np.diff(keep) <= 0)):
        raise DataContractError("Large matrix keep_columns must be sorted and unique")
    lookup = np.zeros(header[1], dtype=bool)
    lookup[keep] = True
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    values: list[np.ndarray] = []
    column_sums = np.zeros(len(keep), dtype=np.int64)
    n_total = 0
    n_kept = 0
    n_zeros = 0
    max_value = 0
    try:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            handle.readline()
            handle.readline()
            chunks = pd.read_csv(
                handle,
                sep=" ",
                header=None,
                names=["gene", "cell", "value"],
                dtype="int64",
                chunksize=chunk_rows,
            )
            for chunk in chunks:
                n_total += len(chunk)
                gene = chunk["gene"].to_numpy(dtype=np.int64) - 1
                cell = chunk["cell"].to_numpy(dtype=np.int64) - 1
                value = chunk["value"].to_numpy(dtype=np.int64)
                if (
                    np.any(gene < 0)
                    or np.any(gene >= header[0])
                    or np.any(cell < 0)
                    or np.any(cell >= header[1])
                ):
                    raise DataContractError(f"Large matrix coordinate is out of range: {path}")
                if np.any(value < 0) or np.any(value > np.iinfo(np.int32).max):
                    raise DataContractError(f"Large matrix contains out-of-range values: {path}")
                if len(value):
                    max_value = max(max_value, int(value.max()))
                selected = lookup[cell]
                if not selected.any():
                    continue
                selected_cell = cell[selected]
                selected_gene = gene[selected]
                selected_value = value[selected]
                keep_positions = np.searchsorted(keep, selected_cell)
                np.add.at(column_sums, keep_positions, selected_value)
                n_kept += len(selected_value)
                n_zeros += int((selected_value == 0).sum())
                rows.append(keep_positions.astype(np.int64, copy=False))
                cols.append(selected_gene.astype(np.int64, copy=False))
                values.append(selected_value.astype(np.int32, copy=False))
    except (ValueError, pd.errors.ParserError) as error:
        raise DataContractError(f"Large MatrixMarket data stream is invalid: {path}") from error
    if n_total != header[2]:
        raise DataContractError(f"Large matrix has {n_total} entries, expected {header[2]}: {path}")
    row_values = np.concatenate(rows) if rows else np.empty(0, dtype=np.int64)
    col_values = np.concatenate(cols) if cols else np.empty(0, dtype=np.int64)
    data_values = np.concatenate(values) if values else np.empty(0, dtype=np.int32)
    matrix = sp.csr_matrix(
        (data_values, (row_values, col_values)),
        shape=(len(keep), header[0]),
        dtype=np.int32,
    )
    if matrix.nnz != n_kept:
        raise DataContractError(f"Large matrix has duplicate kept coordinates: {path}")
    matrix.eliminate_zeros()
    stats = {
        "n_entries_total": int(n_total),
        "n_entries_kept": int(n_kept),
        "n_explicit_zeros_kept": int(n_zeros),
        "nnz_after_eliminate": int(matrix.nnz),
        "max_value": int(max_value),
    }
    return matrix, column_sums, stats


def _categorize(frame: pd.DataFrame, text_columns: set[str]) -> pd.DataFrame:
    for column in text_columns:
        frame[column] = to_categorical_text(frame[column].tolist())
    return frame


def _large_exclusions(annotations: pd.DataFrame, backbone: np.ndarray) -> pd.DataFrame:
    backbone_set = set(backbone.tolist())
    rows = []
    for position, row in annotations.iterrows():
        if position in backbone_set:
            continue
        if row["species"] != BACKBONE_FILTER["species"]:
            reason = f"species:{row['species']}"
        elif row["genotype"] != BACKBONE_FILTER["genotype"]:
            reason = f"genotype:{row['genotype']}"
        else:
            reason = f"filter:{row['filter']}"
        rows.append({"entity": "cell", "source_id": str(row["barcode"]), "reason": reason})
    return pd.DataFrame(rows, columns=["entity", "source_id", "reason"])


def load_large(
    raw_dir: Path, ontology: Ontology, gene_map: pd.DataFrame
) -> tuple[anndata.AnnData, pd.DataFrame]:
    """Load the Large WT backbone with streamed matrix validation.

    Parameters
    ----------
    raw_dir : Path
        Root directory containing Large raw files.
    ontology : Ontology
        Sulston ontology used for ``lineage_complete`` labels.
    gene_map : pandas.DataFrame
        T4 mapping for the 19,984 C. elegans gene rows.

    Returns
    -------
    tuple[anndata.AnnData, pandas.DataFrame]
        Backbone AnnData and cell/gene-row exclusions.

    Raises
    ------
    DataContractError
        If matrix checks, annotation order, labels, or pinned statistics differ.

    Notes
    -----
    Design ref: v0.5 §1 F2, §2.1 and task spec 0a T5.4–T5.7. The 1.1 GB matrix is read
    only through :func:`read_mtx_columns`; its fixed header dimensions are checked before the
    generic streaming helper is called.
    """
    cell_path = raw_dir / "large2025/GSE292756_cell_annotations.csv.gz"
    gene_path = raw_dir / "large2025/GSE292756_gene_annotations.csv.gz"
    matrix_path = raw_dir / "large2025/GSE292756_expression_matrix.mtx.gz"
    annotations = read_cell_annotations(cell_path)
    gene_annotations = read_gene_annotations(gene_path)
    backbone = select_backbone(annotations)
    matrix_header = read_mtx_header(matrix_path)
    if matrix_header != _MATRIX_SIZE:
        raise DataContractError(
            f"Large matrix header {matrix_header}, expected {_MATRIX_SIZE}: {matrix_path}"
        )
    matrix, column_sums, stats = read_mtx_columns(matrix_path, backbone)
    umi = annotations.iloc[backbone]["n.umi"].to_numpy(dtype=np.int64)
    unequal = np.flatnonzero(column_sums != umi)
    if len(unequal):
        barcodes = annotations.iloc[backbone].iloc[unequal[:5]]["barcode"].tolist()
        raise DataContractError(
            f"Large column sums differ from n.umi for {len(unequal)} cells; "
            f"first barcodes {barcodes}"
        )
    cb_unique_rows = np.flatnonzero(gene_annotations["gene.type"].to_numpy() == "cb.unique")
    cb_unique_count_sum = int(matrix[:, cb_unique_rows].sum())
    if cb_unique_count_sum != 0:
        raise DataContractError(f"Large cb.unique count sum is {cb_unique_count_sum}, expected 0")
    expected_stats = {
        "n_entries_total": 361532011,
        "n_entries_kept": 94058903,
        "n_explicit_zeros_kept": 1968042,
        "nnz_after_eliminate": 92090861,
        "max_value": 9423,
    }
    if stats != expected_stats:
        raise DataContractError(f"Large matrix stats {stats}, expected {expected_stats}")
    elegans_rows = np.flatnonzero(gene_annotations["elegans_id"].to_numpy() != "NA")
    if len(gene_map) != len(elegans_rows):
        raise DataContractError(
            f"Large gene mapping has {len(gene_map)} rows, expected {len(elegans_rows)}"
        )
    if (
        gene_map["identifier"].tolist()
        != gene_annotations.iloc[elegans_rows]["elegans_id"].tolist()
    ):
        raise DataContractError("Large gene mapping identifiers do not match gene annotation order")
    keep = gene_map["keep"].to_numpy(dtype=bool)
    kept_map = gene_map.loc[keep].reset_index(drop=True)
    kept_gene_rows = elegans_rows[keep]
    kept_counts = matrix[:, kept_gene_rows]
    backbone_annotations = annotations.iloc[backbone].reset_index(drop=True)
    obs_rows: list[dict[str, object]] = []
    for position, row in backbone_annotations.iterrows():
        record = resolve_large_label(str(row["lineage_complete"]), ontology)
        obs_rows.append(
            {
                "dataset": "large",
                "platform": "10x_v3" if row["batch"] in V3_BATCHES else "10x_v2",
                "batch": str(row["batch"]),
                "embryo_id": "",
                "stage_nominal": "",
                "label_raw": record.label_raw,
                "label_set": serialize_label_set(record.label_set),
                "label_kind": record.label_kind,
                "label_rule": record.label_rule,
                "cells_per_library": record.cells_per_library,
                "label_exact": record.label_exact,
                "n_counts": int(column_sums[position]),
                "n_genes_detected": int(kept_counts[position].getnnz()),
                "qc_pass": True,
                "qc_reason": "",
            }
        )
    obs = pd.DataFrame(obs_rows, index=backbone_annotations["barcode"].astype(str).tolist())
    obs.index.name = None
    for column in annotations.columns:
        output_name = f"large_{column.replace('.', '_')}"
        obs[output_name] = backbone_annotations[column].tolist()
    obs["large_time_valid"] = backbone_annotations["smoothed.embryo.time"].to_numpy() > 0
    common_text = {column for column, kind in COMMON_OBS_COLUMNS.items() if kind == "category"}
    extras = {
        column
        for column in obs.columns
        if column.startswith("large_")
        and (
            pd.api.types.is_string_dtype(obs[column])
            or pd.api.types.is_object_dtype(obs[column])
        )
    }
    obs = _categorize(obs, common_text | extras)
    var = pd.DataFrame(
        {
            "ws290_name": kept_map["ws290_name"].tolist(),
            "source_identifier": kept_map["identifier"].tolist(),
            "biotype": kept_map["biotype"].tolist(),
            "large_elegans_gene_short_name": gene_annotations.iloc[kept_gene_rows][
                "elegans_gene_short_name"
            ].tolist(),
        },
        index=kept_map["wbgene"].tolist(),
    )
    var.index.name = None
    var = _categorize(var, set(COMMON_VAR_COLUMNS) | {"large_elegans_gene_short_name"})
    adata = anndata.AnnData(X=kept_counts.tocsr().astype(np.int32), obs=obs, var=var)
    adata.uns["provenance"] = h5ad_provenance(raw_dir, [cell_path, gene_path, matrix_path])
    adata.uns["gene_mapping_summary"] = summarize_mapping(gene_map, "large")
    adata.uns["large_matrix_checks"] = {
        **stats,
        "cb_unique_count_sum": cb_unique_count_sum,
        "n_colsum_equal_numi": int(len(unequal) == 0) * len(backbone),
    }
    exclusions = _large_exclusions(annotations, backbone)
    gene_exclusions = pd.DataFrame(
        [
            {"entity": "gene_row", "source_id": f"gene_row:{int(row)}", "reason": "no_elegans_id"}
            for row in np.flatnonzero(gene_annotations["elegans_id"].to_numpy() == "NA")
        ],
        columns=["entity", "source_id", "reason"],
    )
    exclusions = pd.concat([exclusions, gene_exclusions], ignore_index=True)
    exclusions = exclusions.sort_values(["entity", "source_id"], ignore_index=True)
    return adata, exclusions.reset_index(drop=True)
