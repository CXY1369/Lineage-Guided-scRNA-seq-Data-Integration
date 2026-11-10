"""Golden-value data tests for phase 0b2a calibration outputs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lgi.calibrate import calibrate_snapshot, depth_summary, load_depth, load_snapshot
from lgi.ontology import Ontology, read_table_s6

pytestmark = pytest.mark.data


def _result(dataset: str, derived_file, raw_file):
    """Load the ontology and compute one real-data calibration result."""
    packer = raw_file("packer2019/tables_s1_s6_s9_s12_s13_s15_s16.xlsx")
    ontology = Ontology.from_table_s6(read_table_s6(packer))
    snapshot = load_snapshot(dataset, derived_file(f"h5ad/{dataset}.h5ad"))
    return calibrate_snapshot(snapshot, ontology.parent)


def _assert_summary(result, expected: dict[str, object]) -> None:
    """Assert one calibration summary against the spec's golden values."""
    for key, value in expected.items():
        actual = result.summary[key]
        if isinstance(value, str) or isinstance(value, int):
            assert actual == value
        elif np.isnan(value):
            assert np.isnan(actual)
        else:
            assert actual == pytest.approx(value, rel=1e-9, abs=0)


def _assert_child_stage_values(result, expected: dict[str, tuple[int, float]]) -> None:
    """Assert child-pair counts and medians by mother stage."""
    child = result.pairs.loc[result.pairs["kind"] == "child"]
    for stage, (count, median) in expected.items():
        values = child.loc[child["stage_m"] == stage, "distance"]
        assert len(values) == count
        assert float(values.median()) == pytest.approx(median, abs=1e-4, rel=0)


def test_tintori_calibration_matches_golden_values(derived_file, raw_file) -> None:
    """Check every Tintori calibration summary and pair-table golden value (D1)."""
    result = _result("tintori", derived_file, raw_file)
    _assert_summary(
        result,
        {
            "dataset": "tintori",
            "n_cells": 164,
            "n_clusters": 27,
            "n_clustered_cells": 164,
            "n_excluded_cells": 0,
            "df": 137,
            "n_genes_total": 31071,
            "n_genes_kept": 2908,
            "depth_median": 1448579.5,
            "depth_log_sd": 0.7888230939478355,
            "dispersion_median": 0.782851190117,
            "zero_fraction": 0.140340356292,
            "n_child_pairs": 22,
            "child_median": 27.6894592896,
            "n_same_pairs": 0,
            "same_median": np.nan,
            "n_sister_pairs": 11,
            "sister_median": 16.0509559574,
            "units_per_stage": "1-cell:5;2-cell:5;4-cell:5;8-cell:5;16-cell:6",
        },
    )
    _assert_child_stage_values(
        result,
        {"1-cell": (2, 0.0), "2-cell": (4, 0.0), "4-cell": (8, 27.6895), "8-cell": (8, 46.9598)},
    )
    assert len(result.genes) == 31071
    assert int(result.genes["keep"].sum()) == 2908
    assert result.excluded.empty


def test_cole_calibration_matches_golden_values(derived_file, raw_file) -> None:
    """Check every Cole calibration summary and pair-table golden value (D2)."""
    result = _result("cole", derived_file, raw_file)
    _assert_summary(
        result,
        {
            "dataset": "cole",
            "n_cells": 814,
            "n_clusters": 113,
            "n_clustered_cells": 805,
            "n_excluded_cells": 9,
            "df": 692,
            "n_genes_total": 20078,
            "n_genes_kept": 2629,
            "depth_median": 50231.5,
            "depth_log_sd": 0.7753600144032189,
            "dispersion_median": 0.0790265948657,
            "zero_fraction": 0.0580080279917,
            "n_child_pairs": 92,
            "child_median": 47.2475097003,
            "n_same_pairs": 4,
            "same_median": 27.3856009176,
            "n_sister_pairs": 23,
            "sister_median": 0.0,
            "units_per_stage": "1:3;2:4;4:1;8:3;15:5;28:6;51:5;102:6",
        },
    )
    _assert_child_stage_values(
        result,
        {
            "1": (2, 0.0),
            "8": (10, 38.6745),
            "15": (18, 46.1673),
            "28": (31, 60.5671),
            "51": (31, 44.1890),
        },
    )
    assert len(result.genes) == 20078
    assert int(result.genes["keep"].sum()) == 2629
    assert len(result.excluded) == 9


def test_large_depth_matches_golden_values(derived_file) -> None:
    """Check Large qc-passing cell count and row-sum depth statistics (D3)."""
    depth = load_depth(derived_file("h5ad/large.h5ad"))
    median, log_sd = depth_summary(depth)
    assert len(depth) == 106388
    assert median == 1516.0
    assert log_sd == pytest.approx(0.6728831220065399, rel=1e-9, abs=0)


def test_calibration_tables_are_consistent(derived_file) -> None:
    """Check table row counts, exclusions, and sister-to-child consistency (D4)."""
    genes = pd.read_csv(derived_file("sim/calibration_genes.tsv"), sep="\t", keep_default_na=False)
    excluded = pd.read_csv(
        derived_file("sim/calibration_excluded.tsv"), sep="\t", keep_default_na=False
    )
    pairs = pd.read_csv(derived_file("sim/calibration_pairs.tsv"), sep="\t")
    summary = pd.read_csv(
        derived_file("sim/calibration_summary.tsv"), sep="\t", keep_default_na=False
    )
    assert len(genes) == 31071 + 20078
    for dataset in ("tintori", "cole"):
        expected = int(summary.loc[summary["dataset"] == dataset, "n_genes_kept"].iloc[0])
        kept = genes.loc[genes["dataset"] == dataset, "keep"].astype(str).str.lower() == "true"
        assert int(kept.sum()) == expected
    assert len(excluded) == 9
    assert set(excluded["dataset"]) == {"cole"}
    sisters = pairs.loc[pairs["kind"] == "sister"]
    children = pairs.loc[pairs["kind"] == "child"]
    for sister in sisters.itertuples(index=False):
        matching = children.loc[
            (children["dataset"] == sister.dataset)
            & (children["stage_m"] == sister.stage_m)
            & (children["label_m"] == sister.label_m)
        ]
        first = matching.loc[
            (matching["stage_b"] == sister.stage_a) & (matching["label_b"] == sister.label_a)
        ]
        second = matching.loc[
            (matching["stage_b"] == sister.stage_b) & (matching["label_b"] == sister.label_b)
        ]
        assert len(first) == 1
        assert len(second) == 1
        assert sister.n_a == first.iloc[0]["n_b"]
        assert sister.n_b == second.iloc[0]["n_b"]


def test_cole_counts_base_matches_golden_values(derived_file) -> None:
    """Check the Cole counts base table and summary against §0.1 (D5)."""
    base = pd.read_csv(derived_file("sim/cole_counts_base.tsv"), sep="\t")
    summary = pd.read_csv(derived_file("sim/cole_counts_base_summary.tsv"), sep="\t")
    assert len(base) == 2629
    assert len(summary) == 1
    assert int(summary.loc[0, "n_cells"]) == 814
    assert int(summary.loc[0, "n_genes"]) == 2629
    assert summary.loc[0, "kept_fraction_median"] == pytest.approx(
        0.861696126248, rel=1e-9, abs=0
    )
    assert summary.loc[0, "kept_fraction_pooled"] == pytest.approx(
        0.827366235577, rel=1e-9, abs=0
    )
    assert int(base["total"].min()) == 2932
    values = base["base_log_expr"].to_numpy()
    assert float(values.mean()) == pytest.approx(-8.30145225372, rel=1e-9, abs=0)
    assert float(values.std(ddof=1)) == pytest.approx(0.798453267771, rel=1e-9, abs=0)
    assert float(values.min()) == pytest.approx(-9.69269091582, rel=1e-9, abs=0)
    assert float(values.max()) == pytest.approx(-4.53620277024, rel=1e-9, abs=0)
    assert base.loc[0, "gene"] == "WBGene00014999"
    assert base.loc[0, "base_log_expr"] == pytest.approx(-8.92055100668, rel=1e-9, abs=0)
    assert base.loc[len(base) - 1, "gene"] == "WBGene00007068"
    assert base.loc[len(base) - 1, "base_log_expr"] == pytest.approx(
        -7.9670173216, rel=1e-9, abs=0
    )
    assert np.logaddexp.reduce(values) == pytest.approx(0.0, abs=1e-12)
