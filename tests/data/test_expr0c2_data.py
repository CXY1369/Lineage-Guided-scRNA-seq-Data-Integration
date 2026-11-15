"""Validate the phase 0c2 expression outputs against frozen data pins."""

from __future__ import annotations

import hashlib
import subprocess

import pandas as pd
import pytest

from lgi.genegroups import NEGATIVE_CONTROLS, map_names, read_literature_markers
from lgi.paths import DERIVED_DIR, PROJECT_ROOT, RAW_DIR

pytestmark = pytest.mark.data


def _read(relative: str) -> pd.DataFrame:
    """Read one existing phase 0c2 table while preserving empty fields."""
    path = DERIVED_DIR / "expr0c2" / relative
    if not path.is_file():
        pytest.skip(f"missing expr0c2/{relative}")
    return pd.read_csv(path, sep="\t", keep_default_na=False)


def _read_groups() -> pd.DataFrame:
    """Read gene groups with empty strings converted to missing values only where needed."""
    frame = _read("gene_groups.tsv")
    boolean_values = {"true": True, "false": False, True: True, False: False}
    for column in ("in_tc", "in_cl", "expressed_tc", "expressed_cl", "evaluation"):
        frame[column] = frame[column].map(boolean_values)
    for column in ("no_tc_primary_anchor", "late_tc"):
        frame[column] = frame[column].map(boolean_values)
    return frame


def test_e13_literature_markers_and_negative_controls_are_pinned() -> None:
    """Check E13's 70 Table S2 rows, 49 genes, and 13-control overlap."""
    markers_path = RAW_DIR / "cole2024/literature_markers.docx"
    ws290 = pd.read_csv(DERIVED_DIR / "genes/ws290_genes.tsv", sep="\t", dtype=str)
    names = read_literature_markers(markers_path)
    mapped = map_names(sorted(set(names)), ws290)
    assert len(names) == 70
    assert len(mapped) == 49
    negative = map_names(NEGATIVE_CONTROLS, ws290)
    assert len(negative) == 13
    assert len(set(mapped.values()) & set(negative.values())) == 6


def test_e14_gene_group_counts_are_pinned() -> None:
    """Check E14's per-segment dataset, expression, evaluation, and estimation counts."""
    groups = _read_groups()
    assert int(groups["in_cl"].sum()) == 19389
    assert int(groups["in_tc"].sum()) == 20060
    cl = groups.loc[groups["in_cl"] & groups["expressed_cl"]]
    tc = groups.loc[groups["in_tc"] & groups["expressed_tc"]]
    assert len(cl) == 4129
    assert len(tc) == 4702
    assert (cl["group_cl"] == "evaluation").sum() == 849
    assert (cl["group_cl"] == "estimation").sum() == 3280
    assert (tc["group_tc"] == "evaluation").sum() == 988
    assert (tc["group_tc"] == "estimation").sum() == 3714
    assert int((cl["hash_u"].astype(float) < 0.2).sum()) == 819
    assert int((tc["hash_u"].astype(float) < 0.2).sum()) == 966


def test_e15_anchor_sets_and_replicates_are_pinned() -> None:
    """Check E15's candidate, sensitivity, and Tintori–Cole primary replicate counts."""
    anchors = _read("anchor_sets.tsv")
    replicates = _read("replicates.tsv")
    boolean_values = {"true": True, "false": False, True: True, False: False}
    for column in (
        "in_tc_primary",
        "in_cl_candidate",
        "in_cl_with_sensitivity",
        "same_partition",
    ):
        anchors[column] = anchors[column].map(boolean_values)
        replicates[column] = replicates[column].map(boolean_values)
    candidate = replicates.loc[replicates["in_cl_candidate"]]
    sensitivity = replicates.loc[replicates["in_cl_with_sensitivity"]]
    tc_primary = replicates.loc[replicates["in_tc_primary"]]
    assert candidate.groupby("unit_id").ngroups == 11
    assert candidate.loc[candidate["segment"] == "cl"].groupby("dataset").size().to_dict() == {
        "cole": 31,
        "large": 29,
    }
    assert sensitivity.groupby("unit_id").ngroups == 28
    assert sensitivity.groupby("dataset").size().to_dict() == {"cole": 87, "large": 78}
    assert tc_primary.groupby("unit_id").ngroups == 8
    assert tc_primary.groupby("dataset").size().to_dict() == {"cole": 25, "tintori": 39}


def test_e16_bias_rule_uses_the_pinned_separating_stages() -> None:
    """Check E16's Cole stage 51 exception for U0286 and own-stage use elsewhere."""
    bias = _read("bias_bound.tsv")
    assert bias.loc[bias["unit_id"] == "U0286", "separating_stage"].astype(str).tolist() == ["51"]
    other = bias.loc[bias["unit_id"] != "U0286"]
    assert (other["separating_stage"].astype(str) == other["stage_a"].astype(str)).all()


def test_e17_v4_counts_and_unassigned_batch_are_pinned() -> None:
    """Check E17's V4 identities, pairs, batches, and v3 batch exclusion."""
    pairs = _read("v4_pairs.tsv")
    summary = _read("v4_summary.tsv")
    overall = summary.loc[summary["scope"] == "overall"].set_index("key")["value"]
    assert len(pairs["identity"].unique()) == 57
    assert len(pairs) == 145
    assert int(float(overall["n_batches"])) == 6
    assert "Ce_wt_600_minutes" not in pairs["batch"].tolist()


def test_e18_late_and_no_anchor_counts_are_pinned() -> None:
    """Check E18's late-gene and primary-anchor flag counts."""
    groups = _read_groups()
    summary = _read("summary0c2.tsv").set_index("item")["value"]
    late = groups["late_tc"].eq(True)
    no_anchor = groups["no_tc_primary_anchor"].eq(True)
    cl = groups["in_cl"] & groups["expressed_cl"]
    assert int(late.sum()) == 694
    assert int((late & cl).sum()) == 271
    assert int((no_anchor & cl).sum()) == 560
    assert int((no_anchor & late & cl).sum()) == 271
    assert int((no_anchor & ~late & cl).sum()) == 289
    assert int(summary["n_no_tc_primary_anchor_cl_expressed"]) == 560
    assert int(summary["n_no_anchor_and_late"]) == 271
    assert int(summary["n_no_anchor_not_late"]) == 289


def test_e19_running_the_script_twice_preserves_tsv_hashes() -> None:
    """Check E19's byte-identical deterministic output requirement."""
    script = PROJECT_ROOT / "scripts/expr0c2.py"
    subprocess.run([str(PROJECT_ROOT / ".venv/bin/python"), str(script)], check=True)
    first = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((DERIVED_DIR / "expr0c2").glob("*.tsv"))
    }
    subprocess.run([str(PROJECT_ROOT / ".venv/bin/python"), str(script)], check=True)
    second = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((DERIVED_DIR / "expr0c2").glob("*.tsv"))
    }
    assert first == second


def test_e24_counts_exactly_two_rescaled_label_groups() -> None:
    """Check E24's two rescaled U0134/102 embryo-label groups."""
    replicates = _read("replicates.tsv")
    rescaled = replicates.loc[replicates["n_rescaled_labels"].astype(int) > 0]
    assert int(rescaled["n_rescaled_labels"].astype(int).sum()) == 2
    assert set(rescaled["unit_id"]) == {"U0134"}
    assert set(rescaled["stage_a"]) == {"102"}
    assert set(rescaled["replicate"]) == {"96.2"}


def test_e25_same_partition_counts_are_pinned() -> None:
    """Check E25's same-partition status counts by final tier."""
    anchors = _read("anchor_sets.tsv")
    anchors["same_partition"] = anchors["same_partition"].map(
        {"true": True, "false": False, True: True, False: False}
    ).astype("boolean")
    for status, expected_true, expected_false in (
        ("sensitivity_only", 15, 2),
        ("primary", 2, 0),
        ("pending_bias_bound", 1, 8),
    ):
        selected = anchors.loc[anchors["status_0c1"] == status]
        assert int(selected["same_partition"].sum()) == expected_true
        assert int((~selected["same_partition"]).sum()) == expected_false


def test_e26_universes_and_union_rows_are_pinned() -> None:
    """Check E26's 20,060/19,389 universes, union row count, and cl-only count."""
    groups = _read_groups()
    assert len(groups) == 20077
    assert int(groups["in_tc"].sum()) == 20060
    assert int(groups["in_cl"].sum()) == 19389
    assert int((groups["in_cl"] & ~groups["in_tc"]).sum()) == 17


def test_e27_sigma_on_empty_counts_are_pinned() -> None:
    """Check E27's own-dataset sigma_on empties for candidate and primary ceilings."""
    ceiling = _read("noise_ceiling.tsv")
    groups = _read_groups()
    assert len(ceiling) == 25920
    expressed_by_segment = {
        "tc": set(groups.loc[groups["expressed_tc"], "wbgene"]),
        "cl": set(groups.loc[groups["expressed_cl"], "wbgene"]),
    }
    assert all(
        row.wbgene in expressed_by_segment[row.segment]
        for row in ceiling[["segment", "wbgene"]].itertuples(index=False)
    )
    candidate = ceiling.loc[(ceiling["segment"] == "cl") & (ceiling["anchor_set"] == "candidate")]
    sensitivity = ceiling.loc[
        (ceiling["segment"] == "cl") & (ceiling["anchor_set"] == "with_sensitivity")
    ]
    primary = ceiling.loc[(ceiling["segment"] == "tc") & (ceiling["anchor_set"] == "primary")]
    assert candidate.groupby("dataset")["sigma_on"].apply(
        lambda values: values.eq("").sum()
    ).to_dict() == {
        "cole": 390,
        "large": 558,
    }
    assert sensitivity["sigma_on"].eq("").sum() == 0
    assert primary.groupby("dataset")["sigma_on"].apply(
        lambda values: values.eq("").sum()
    ).to_dict() == {
        "cole": 527,
        "tintori": 321,
    }
