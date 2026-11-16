"""Check the frozen 0c design and any completed Phase 0d1 output tables."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lgi.endpoint import folds
from lgi.paths import DERIVED_DIR


def _bool(values: pd.Series) -> pd.Series:
    """Normalize a serialized boolean column."""
    return values.astype(str).str.lower().eq("true")


@pytest.mark.data
def test_p14_design_matches_the_frozen_0c2_windows() -> None:
    """Check P14's anchor, replicate, and minimum-replicate counts."""
    anchors = pd.read_csv(
        DERIVED_DIR / "expr0c2" / "anchor_sets.tsv", sep="\t", keep_default_na=False
    )
    replicates = pd.read_csv(
        DERIVED_DIR / "expr0c2" / "replicates.tsv", sep="\t", keep_default_na=False
    )
    expected = {"cl": ("in_cl_candidate", 11, 12, 5), "tc": ("in_tc_primary", 8, 15, 10)}
    for segment, (flag, n_windows, n_source, n_target) in expected.items():
        selected = anchors.loc[(anchors.segment == segment) & _bool(anchors[flag])]
        assert len(selected) == n_windows
        subset = replicates.loc[(replicates.segment == segment) & _bool(replicates[flag])]
        assert (
            subset.loc[
                subset.dataset == ("cole" if segment == "cl" else "tintori"), "replicate"
            ].nunique()
            == n_source
        )
        assert (
            subset.loc[
                subset.dataset == ("large" if segment == "cl" else "cole"), "replicate"
            ].nunique()
            == n_target
        )
        assert subset.groupby(["dataset", "unit_id"])["replicate"].nunique().min() >= 2


@pytest.mark.data
def test_p15_frozen_fold_counts_and_u0037_assignment() -> None:
    """Check P15's four LOCO groups, LOBO batches, and U0037 single test."""
    cl_ids = [
        "U0033",
        "U0037",
        "U0067",
        "U0108",
        "U0128",
        "U0264",
        "U0286",
        "U0325",
        "U0340",
        "U0353",
        "U0364",
    ]
    clades = ["ABal", "ABal|ABar", "ABal", "ABar", "ABar", "C", "C", "MS", "MS", "MS", "MS"]
    cl = pd.DataFrame(
        {
            "unit_id": cl_ids,
            "clade": clades,
            "stage": ["51", "15", "51", "51", "28", "28", "28", "51", "51", "51", "51"],
            "batch": ["b1", "b1", "b2", "b3", "b3", "b3", "b4", "b4", "b4", "b5", "b5"],
        }
    )
    assert len(folds("LOAO", cl)) == 11
    loco = folds("LOCO", cl, segment="cl")
    assert len(loco) == 4
    assert sum("U0037" in fold.test for fold in loco) == 1
    assert len(folds("LOBO", cl)) == 5

    tc = pd.DataFrame(
        {
            "unit_id": ["U0001", "U0022", "U0060", "U0071", "U0079", "U0097", "U0098", "U0100"],
            "clade": ["P3", "ABal|ABar", "ABal", "ABar", "C", "E", "pre", "MS"],
            "stage": ["2", "8", "8", "8", "8", "1", "2", "8"],
            "batch": ["b1"] * 8,
        }
    )
    assert len(folds("LOAO", tc)) == 8
    assert len(folds("LOCO", tc, segment="tc")) == 5
    assert len(folds("stage", tc)) == 3


@pytest.mark.data
def test_p16_primary_gene_counts_are_frozen() -> None:
    """Check P16's held-out evaluation-gene counts."""
    groups = pd.read_csv(DERIVED_DIR / "expr0c2" / "gene_groups.tsv", sep="\t")
    held_out = groups["eval_reason"].fillna("").astype(str).str.contains("held_out")
    assert int((held_out & groups["expressed_cl"]).sum()) == 819
    assert int((held_out & groups["expressed_tc"]).sum()) == 966


@pytest.mark.data
def test_p18_and_p23_validate_outputs_when_the_full_run_exists() -> None:
    """Check P18/P23 output contracts, or skip because the timing gate stopped the run."""
    output = DERIVED_DIR / "prereg0d1"
    if not (output / "r0.tsv").is_file():
        pytest.skip(
            "Full prereg0d1 run was not started after the timing projection exceeded 24 hours"
        )
    r0 = pd.read_csv(output / "r0.tsv", sep="\t")
    assert np.isfinite(
        r0[["r0", "r0_se", "tau_hat_mean", "kappa_hat_mean", "ell_hat_mean"]].to_numpy()
    ).all()
    assert len(r0) >= 3 * 2 * 4 * 270
    power = pd.read_csv(output / "power.tsv", sep="\t")
    availability = pd.read_csv(output / "availability.tsv", sep="\t")
    assert {"d2_median", "d2_q99", "n_no_p"}.issubset(power.columns)
    assert {"sufficient", "adverse_valid"}.issubset(availability.columns)


@pytest.mark.data
def test_p19_has_no_real_phase1_run_record() -> None:
    """Check P19's prohibition on a real-data Phase 1 run in 0d1."""
    runs = DERIVED_DIR / "runs"
    names = [path.name.lower() for path in runs.glob("*")] if runs.is_dir() else []
    assert not any("phase1" in name for name in names)


@pytest.mark.data
def test_p29_reproduces_the_frozen_lobo_chain_sort_order() -> None:
    """Check P29's 58-window, 2,508-row string-stage reproduction contract."""
    path = DERIVED_DIR / "census0c1" / "large_eligibility_cole_large.tsv"
    frame = pd.read_csv(path, sep="\t", keep_default_na=False, dtype={"stage_a": str})
    assert len(frame) == 2508
    assert frame[["unit_id", "stage_a"]].drop_duplicates().shape[0] == 58
    sorted_frame = frame.sort_values(["unit_id", "stage_a", "obs_id"], kind="stable").reset_index(
        drop=True
    )
    pd.testing.assert_frame_equal(frame.reset_index(drop=True), sorted_frame)
