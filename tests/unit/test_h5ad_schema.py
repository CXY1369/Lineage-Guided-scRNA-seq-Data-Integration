"""Test AnnData schema validation and content comparison."""

from __future__ import annotations

from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from lgi.errors import DataContractError
from lgi.h5ad_schema import (
    adata_content_equal,
    to_categorical_text,
    validate_adata,
)
from lgi.provenance import h5ad_provenance


def _valid_adata() -> anndata.AnnData:
    obs = pd.DataFrame(
        {
            "dataset": to_categorical_text(["test", "test"]),
            "platform": to_categorical_text(["x", "x"]),
            "batch": to_categorical_text(["b", "b"]),
            "embryo_id": to_categorical_text(["e", "e"]),
            "stage_nominal": to_categorical_text(["1", "1"]),
            "label_raw": to_categorical_text(["A", "A"]),
            "label_set": to_categorical_text(["A", "A"]),
            "label_kind": to_categorical_text(["lineage", "lineage"]),
            "label_rule": to_categorical_text(["x", "x"]),
            "cells_per_library": np.array([1, 1], dtype=np.int64),
            "label_exact": np.array([True, True], dtype=bool),
            "n_counts": np.array([1, 2], dtype=np.int64),
            "n_genes_detected": np.array([1, 1], dtype=np.int64),
            "qc_pass": np.array([True, True], dtype=bool),
            "qc_reason": to_categorical_text(["", ""]),
            "test_note": to_categorical_text(["x", "x"]),
        },
        index=pd.Index(["cell1", "cell2"], dtype=object),
    )
    var = pd.DataFrame(
        {
            "ws290_name": to_categorical_text(["a", "b"]),
            "source_identifier": to_categorical_text(["a", "b"]),
            "biotype": to_categorical_text(["protein", "protein"]),
        },
        index=pd.Index(["WBGene00000001", "WBGene00000002"], dtype=object),
    )
    return anndata.AnnData(
        X=sp.csr_matrix(np.array([[1, 0], [0, 2]], dtype=np.int32)), obs=obs, var=var
    )


def test_valid_adata_schema_and_write_round_trip(tmp_path: Path) -> None:
    """Check schema validation and deterministic h5ad content equality (T5.6)."""
    first = _valid_adata()
    raw_dir = tmp_path / "raw"
    first_input = raw_dir / "first.txt"
    second_input = raw_dir / "nested" / "second.txt"
    raw_dir.mkdir()
    second_input.parent.mkdir()
    first_input.write_text("first\n", encoding="utf-8")
    second_input.write_text("second\n", encoding="utf-8")
    provenance = h5ad_provenance(raw_dir, [first_input, second_input])
    expected_paths = [str(value) for value in provenance["input_paths"]]
    expected_hashes = [str(value) for value in provenance["input_sha256"]]
    first.uns["provenance"] = provenance
    validate_adata(first, "test")
    path_a = tmp_path / "a.h5ad"
    path_b = tmp_path / "b.h5ad"
    first.write_h5ad(path_a, compression="gzip")
    first.write_h5ad(path_b, compression="gzip")

    loaded = anndata.read_h5ad(path_a)
    validate_adata(loaded, "test")
    assert [str(value) for value in loaded.uns["provenance"]["input_paths"]] == expected_paths
    assert [str(value) for value in loaded.uns["provenance"]["input_sha256"]] == expected_hashes
    assert adata_content_equal(path_a, path_b)


@pytest.mark.parametrize(
    "failure",
    ["missing", "dtype", "dataset", "obs_names", "var_names", "x", "extra", "extra_text"],
)
def test_validate_adata_rejects_each_contract_failure(failure: str) -> None:
    """Check each major schema validation failure has a DataContractError (T5.6)."""
    adata = _valid_adata()
    if failure == "missing":
        del adata.obs["platform"]
    elif failure == "dtype":
        adata.obs["platform"] = ["x", "x"]
    elif failure == "dataset":
        adata.obs["dataset"] = to_categorical_text(["other", "other"])
    elif failure == "obs_names":
        adata.obs_names = ["cell1", "cell1"]
    elif failure == "var_names":
        adata.var_names = ["bad", "WBGene00000002"]
    elif failure == "x":
        adata.X = sp.csr_matrix(np.array([[1, -1], [0, 2]], dtype=np.int64))
    elif failure == "extra_text":
        adata.obs["test_text"] = pd.Series(["x", "y"], index=adata.obs.index, dtype="string")
    else:
        adata.obs["unexpected"] = to_categorical_text(["x", "x"])

    with pytest.raises(DataContractError):
        validate_adata(adata, "test")
