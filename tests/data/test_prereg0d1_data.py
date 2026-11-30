"""Check the frozen 0c design and any completed Phase 0d1 output tables."""

from __future__ import annotations

from types import SimpleNamespace

import anndata
import numpy as np
import pandas as pd
import pytest

from lgi.paths import DERIVED_DIR
from scripts.phase1_d7 import (
    _bracket_inputs,
    _bracket_rows,
    _d7_gene_counts,
    _e2prime_states,
    _lobo_refit_draws,
    _observed_segment,
    _rebuild_lobo_eligibility,
    _rtilde_strata,
    _tc_primary_pseudobulks,
    _tintori_primary_mean,
    _v6_genes,
    _v9_genes,
)
from scripts.prereg0d1 import _segment_inputs, _write_design_and_folds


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
def test_fr2_1_segment_inputs_require_matching_anchor_sets() -> None:
    """FR2-1: the simulation inputs use candidate/primary windows and matching sigma."""
    cl = _segment_inputs("cl", anchor_set="candidate")
    tc = _segment_inputs("tc", anchor_set="primary")
    # FR6.2/F1, §14.4: the loader hands no paired real replicate arrays to any caller.
    for inputs in (cl, tc):
        assert "source_arrays" not in inputs and "target_arrays" not in inputs
    cl_anchors = cl["anchors"]
    tc_anchors = tc["anchors"]
    assert len(cl_anchors) == 11
    assert len({label for row in cl["design"]["source_replicates"] for label in row}) == 12
    assert len({label for row in cl["design"]["target_replicates"] for label in row}) == 5
    assert len(tc_anchors) == 8
    assert len({label for row in tc["design"]["source_replicates"] for label in row}) == 15
    assert len({label for row in tc["design"]["target_replicates"] for label in row}) == 10
    with pytest.raises(TypeError):
        _segment_inputs("cl")


@pytest.mark.data
def test_p15_frozen_fold_membership_from_frozen_inputs(tmp_path) -> None:
    """Check P15 from the frozen cells and replicate membership, not a fixture."""
    anchors = pd.read_csv(
        DERIVED_DIR / "expr0c2" / "anchor_sets.tsv", sep="\t", keep_default_na=False
    )
    _write_design_and_folds(tmp_path)
    folds_frame = pd.read_csv(tmp_path / "folds.tsv", sep="\t", keep_default_na=False)
    assert folds_frame.groupby(["segment", "scheme"]).size().to_dict() == {
        ("cl", "LOAO"): 11,
        ("cl", "LOCO"): 4,
        ("cl", "LOBO"): 5,
        ("cl", "stage"): 3,
        ("tc", "LOAO"): 8,
        ("tc", "LOCO"): 5,
        ("tc", "stage"): 3,
    }

    def tests(segment: str, scheme: str, label: str) -> tuple[str, ...]:
        row = folds_frame.loc[
            (folds_frame.segment == segment)
            & (folds_frame.scheme == scheme)
            & (folds_frame.fold == label)
        ].iloc[0]
        return tuple(value for value in row["test"].split("|") if value)

    assert tests("tc", "LOCO", "ABal|ABar") == ("U0022",)
    assert tests("tc", "LOCO", "C") == ("U0060",)
    assert tests("tc", "LOCO", "E") == ("U0071",)
    assert tests("tc", "LOCO", "MS") == ("U0079",)
    assert tests("tc", "LOCO", "P3") == ("U0100",)
    assert tests("cl", "LOCO", "ABal") == ("U0033", "U0037", "U0067")
    assert tests("cl", "LOCO", "ABar") == ("U0108", "U0128")
    assert tests("cl", "LOCO", "C") == ("U0264", "U0286")
    assert tests("cl", "LOCO", "MS") == ("U0325", "U0340", "U0353", "U0364")
    lobo = folds_frame.loc[(folds_frame.segment == "cl") & (folds_frame.scheme == "LOBO")]
    assert lobo.set_index("fold").loc["Murray_b01", "test"] == "|".join(
        [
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
    )
    assert (
        lobo.set_index("fold").loc["Murray_r17", "test"]
        == lobo.set_index("fold").loc["Murray_b01", "test"]
    )
    assert lobo.set_index("fold").loc["Murray_b02", "test"] == "U0108|U0325|U0340"
    assert lobo.set_index("fold").loc["Waterston_300_minutes", "test"] == "U0353|U0364"
    assert lobo.set_index("fold").loc["Waterston_400_minutes", "test"] == "U0325|U0353"
    all_cl_windows = set(
        anchors.loc[
            anchors["segment"].astype(str).eq("cl") & _bool(anchors["in_cl_candidate"]),
            "unit_id",
        ].astype(str)
    )
    assert all(
        set(value for value in row.train.split("|") if value) == all_cl_windows
        for row in lobo.itertuples()
    )


@pytest.mark.data
def test_p16_primary_gene_counts_are_frozen() -> None:
    """Check P16's held-out evaluation-gene counts."""
    groups = pd.read_csv(DERIVED_DIR / "expr0c2" / "gene_groups.tsv", sep="\t")
    held_out = groups["eval_reason"].fillna("").astype(str).str.contains("held_out")
    assert int((held_out & groups["expressed_cl"]).sum()) == 819
    assert int((held_out & groups["expressed_tc"]).sum()) == 966


@pytest.mark.data
def test_fr5_2c_v9_and_v6_gene_sets_from_metadata() -> None:
    """§6 and §9 on the frozen inputs: the driver's V9 and V6 gene lists.

    Metadata only: gene_groups.tsv and the pseudobulk headers (nrows=0), no values.
    """
    expr = DERIVED_DIR / "expr0c2"
    groups = pd.read_csv(expr / "gene_groups.tsv", sep="\t", dtype=str, keep_default_na=False)
    header = {
        name: pd.read_csv(expr / f"pseudobulk_{name}.tsv", sep="\t", nrows=0).columns
        for name in ("tc_tintori", "tc_cole", "cl_cole", "cl_large")
    }
    in_segment = {
        segment: set(groups.loc[_bool(groups[f"in_{segment}"]), "wbgene"])
        for segment in ("tc", "cl")
    }
    genes = {
        segment: [
            gene
            for gene in header[f"{segment}_{source}"]
            if gene in in_segment[segment] and gene in set(header[f"{segment}_{target}"])
        ]
        for segment, source, target in (("tc", "tintori", "cole"), ("cl", "cole", "large"))
    }
    v9_genes, v9_excluded = _v9_genes(groups, genes["tc"], genes["cl"])
    assert (len(v9_genes), v9_excluded) == (666, 25)
    assert (len(genes["tc"]), len(genes["cl"])) == (4702, 4129)
    # 49 v6_candidate genes: 37 expressed in cl, 27 in tc; the rest are counted as excluded.
    v6 = {segment: _v6_genes(groups, segment, genes[segment]) for segment in ("tc", "cl")}
    assert {segment: (len(names), excluded) for segment, (names, excluded) in v6.items()} == {
        "tc": (27, 22),
        "cl": (37, 12),
    }


@pytest.mark.data
def test_fr5_2c2_gene_counts_strata_and_tier_from_metadata() -> None:
    """§4.6 and R5.17-1 on the frozen inputs: the driver's pools, strata and tier design.

    Metadata only: gene_groups.tsv, anchor_sets.tsv, the pseudobulk headers (nrows=0)
    and their key and replicate columns. The decile sizes need expression levels and
    are not checked here; the source levels are set to zero.
    """
    expr = DERIVED_DIR / "expr0c2"
    groups = pd.read_csv(expr / "gene_groups.tsv", sep="\t", dtype=str, keep_default_na=False)
    assert {segment: _d7_gene_counts(groups, segment) for segment in ("cl", "tc")} == {
        "cl": (819, 3214),
        "tc": (966, 3067),
    }
    held_out = groups["eval_reason"].str.contains("held_out")
    for segment, outside in (("cl", 141), ("tc", 4)):
        assert int((held_out & ~_bool(groups[f"in_{segment}"])).sum()) == outside
    expected = {
        "cl": {"negative_control": (5, 8), "late_tc": (50, 1), "borrowed": (48, 1)},
        "tc": {"negative_control": (9, 4), "late_tc": (49, 0), "borrowed": (0, 0)},
    }
    for segment, (source, target) in (("cl", ("cole", "large")), ("tc", ("tintori", "cole"))):
        header = [
            set(pd.read_csv(expr / f"pseudobulk_{segment}_{name}.tsv", sep="\t", nrows=0).columns)
            for name in (source, target)
        ]
        genes = [
            gene
            for gene in groups.loc[_bool(groups[f"in_{segment}"]), "wbgene"]
            if gene in header[0] and gene in header[1]
        ]
        table = groups.set_index("wbgene").reindex(genes)
        config = {
            "genes": genes,
            "evaluation_mask": (
                table["eval_reason"].str.contains("held_out") & _bool(table[f"expressed_{segment}"])
            ).to_numpy(bool),
            "draw": SimpleNamespace(source_means=np.zeros((1, len(genes)))),
        }
        strata = _rtilde_strata(config, groups, segment)
        assert {
            name: (int(strata[name][0].sum()), strata[name][1]) for name in expected[segment]
        } == expected[segment]
    # The tier: 28 cl windows; their Cole embryos and Large batches are the deletions.
    anchors = pd.read_csv(expr / "anchor_sets.tsv", sep="\t", dtype=str, keep_default_na=False)
    tier = anchors.loc[anchors["segment"].eq("cl") & _bool(anchors["in_cl_with_sensitivity"])]
    assert len(tier) == 28
    labels = {}
    for name in ("cole", "large"):
        rows = pd.read_csv(
            expr / f"pseudobulk_cl_{name}.tsv",
            sep="\t",
            usecols=["unit_id", "stage_a", "stage_b", "replicate"],
            dtype=str,
            keep_default_na=False,
        )
        keys = rows.merge(tier[["unit_id", "stage_a", "stage_b"]], how="inner")
        labels[name] = keys["replicate"].nunique()
    assert labels == {"cole": 21, "large": 6}


@pytest.mark.data
def test_p18_and_p23_validate_outputs_when_the_full_run_exists() -> None:
    """Check P18/P23 output contracts, or skip because the timing gate stopped the run."""
    output = DERIVED_DIR / "prereg0d1"
    if not (output / "r0.tsv").is_file():
        pytest.skip(
            "Full prereg0d1 run was not started after the timing projection exceeded 24 hours"
        )
    r0 = pd.read_csv(output / "r0.tsv", sep="\t", keep_default_na=False)
    assert np.isfinite(
        r0[
            [
                "r0",
                "r0_se",
                "tau_hat_mean",
                "tau_hat_sd",
                "kappa_hat_mean",
                "kappa_hat_sd",
                "ell_hat_mean",
                "ell_hat_sd",
            ]
        ].to_numpy()
    ).all()
    assert len(r0) == 270 * (3 * 4 + 3 * 3 + 1)
    sensitivity = r0[r0["anchor_set"] == "with_sensitivity"]
    assert len(sensitivity) == 270
    assert set(sensitivity["method"]) == {"B1"}
    assert set(sensitivity["segment"]) == {"cl"}
    assert set(sensitivity["scheme"]) == {"LOAO"}
    power = pd.read_csv(output / "power.tsv", sep="\t", keep_default_na=False)
    calibration = pd.read_csv(output / "margin_calibration.tsv", sep="\t", keep_default_na=False)
    availability = pd.read_csv(output / "availability.tsv", sep="\t", keep_default_na=False)
    summary = pd.read_csv(output / "summary0d1.tsv", sep="\t", keep_default_na=False)
    assert {"d2_median", "d2_q99", "n_no_p"}.issubset(power.columns)
    assert {"p_sufficient", "no_p_count"}.issubset(calibration.columns)
    assert {"sufficient", "adverse_valid"}.issubset(availability.columns)
    assert {
        "n_sufficient_points",
        "n_adverse_points",
        "n_sufficient_cells",
        "n_adverse_valid_cells",
    }.issubset(summary.columns)
    assert power.groupby("segment").size().to_dict() == {"cl": 81, "tc": 81}
    assert availability.groupby("segment").size().to_dict() == {"cl": 36, "tc": 36}
    for segment, cells in availability.groupby("segment", sort=False):
        null = power[(power["segment"] == segment) & (power["scenario"] == "null")]
        margin = power[(power["segment"] == segment) & (power["scenario"] == "at_margin")]
        assert len(null) == 36
        assert len(margin) == 36
        assert availability.loc[availability.segment == segment, "d2_q99"].nunique() == 1
        assert (
            pd.to_numeric(
                availability.loc[availability.segment == segment, "d2_q99"], errors="coerce"
            )
            .notna()
            .all()
        )
        assert (
            pd.to_numeric(
                availability.loc[availability.segment == segment, "d2_q99"], errors="coerce"
            )
            > 0
        ).all()
        merged = cells.merge(
            null[["tau", "kappa", "ell0", "p_sufficient_lower", "p_clearly_upper"]],
            on=["tau", "kappa", "ell0"],
            validate="one_to_one",
        ).merge(
            margin[["tau", "kappa", "ell0", "p_sufficient_upper"]],
            on=["tau", "kappa", "ell0"],
            validate="one_to_one",
        )
        assert (
            merged["sufficient"]
            == (
                (merged["p_sufficient_lower"] >= merged["power_min"])
                & (merged["p_sufficient_upper"] <= merged["validity_max"])
            )
        ).all()
        assert (
            merged["adverse_valid"] == (merged["p_clearly_upper"] <= merged["validity_max"])
        ).all()
        lookup = cells.set_index(["tau", "kappa", "ell0"])
        axes = ((0.0, 0.5, 1.0, 2.0), (0.0, 0.5, 1.0), (-1.0, 0.0, 1.0))
        sufficient_cells = 0
        adverse_cells = 0
        for i in range(len(axes[0]) - 1):
            for j in range(len(axes[1]) - 1):
                for k in range(len(axes[2]) - 1):
                    vertices = [
                        (tau, kappa, ell0)
                        for tau in axes[0][i : i + 2]
                        for kappa in axes[1][j : j + 2]
                        for ell0 in axes[2][k : k + 2]
                    ]
                    sufficient_cells += int(
                        all(bool(lookup.loc[v, "sufficient"]) for v in vertices)
                    )
                    adverse_cells += int(
                        all(bool(lookup.loc[v, "adverse_valid"]) for v in vertices)
                    )
        summary_row = summary.loc[summary["segment"] == segment].iloc[0]
        assert int(summary_row["n_sufficient_points"]) == int(_bool(cells["sufficient"]).sum())
        assert int(summary_row["n_adverse_points"]) == int(_bool(cells["adverse_valid"]).sum())
        assert int(summary_row["n_sufficient_cells"]) == sufficient_cells
        assert int(summary_row["n_adverse_valid_cells"]) == adverse_cells


@pytest.mark.data
def test_p19_has_no_real_phase1_run_record() -> None:
    """Check P19's prohibition on a real-data Phase 1 run in 0d1."""
    runs = DERIVED_DIR / "runs"
    names = [path.name.lower() for path in runs.glob("*")] if runs.is_dir() else []
    assert not any("phase1" in name for name in names)


@pytest.mark.data
def test_p29_reproduces_the_frozen_lobo_chain_sort_order() -> None:
    """Check P29's six-step chain against all frozen 58 unit-windows."""
    path = DERIVED_DIR / "census0c1" / "large_eligibility_cole_large.tsv"
    frame = pd.read_csv(path, sep="\t", keep_default_na=False, dtype={"stage_a": str})
    rebuilt = _rebuild_lobo_eligibility(DERIVED_DIR)
    pd.testing.assert_frame_equal(rebuilt, frame, check_dtype=False)


@pytest.mark.data
def test_p13b_lobo_step6_without_batch_exclusion_reproduces_large_pseudobulks() -> None:
    """P13b: no-exclusion LOBO step 6 reproduces all 11 frozen Large windows.

    The config is the driver's own (``_observed_segment``), as in Phase 1: the
    preregistration loader no longer hands out replicate arrays (FR6.2/F1).
    """
    config = _observed_segment(DERIVED_DIR, "cl")
    refits = _lobo_refit_draws(DERIVED_DIR, config, exclude_batches=())
    frozen = pd.read_csv(
        DERIVED_DIR / "expr0c2" / "pseudobulk_cl_large.tsv",
        sep="\t",
        keep_default_na=False,
    )
    frozen["stage_a"] = frozen["stage_a"].astype(str)
    genes = list(config["genes"])
    expected = frozen.set_index(["unit_id", "stage_a", "replicate"])[genes]
    design, draw = next(iter(refits.values()))
    assert len(draw.target_replicates) == 11
    observed_rows: list[dict[str, object]] = []
    for anchor, labels, values in zip(
        design["anchors"].itertuples(index=False),
        design["target_replicates"],
        draw.target_replicates,
        strict=True,
    ):
        assert len(labels) == values.shape[0]
        for label, value in zip(labels, values, strict=True):
            observed_rows.append(
                {
                    "unit_id": str(anchor.unit_id),
                    "stage_a": str(anchor.stage),
                    "replicate": str(label),
                    **dict(zip(genes, value, strict=True)),
                }
            )
    observed = pd.DataFrame(observed_rows).set_index(["unit_id", "stage_a", "replicate"])
    pd.testing.assert_index_equal(observed.index, expected.loc[observed.index].index)
    np.testing.assert_allclose(
        observed[genes].to_numpy(), expected.loc[observed.index].to_numpy(), rtol=0, atol=5e-6
    )


@pytest.mark.data
def test_p38_phase1_loader_uses_the_frozen_unit_window_cells() -> None:
    """P38: load both frozen segments without fitting, scoring, or running the driver."""
    frozen_design = pd.read_csv(
        DERIVED_DIR / "prereg0d1" / "design.tsv", sep="\t", keep_default_na=False
    )
    cl = _observed_segment(DERIVED_DIR, "cl")
    tc = _observed_segment(DERIVED_DIR, "tc")
    for segment, design in (("cl", cl["design"]), ("tc", tc["design"])):
        anchors = design["anchors"].set_index("unit_id")
        assert anchors["cells"].astype(str).ne("").all()
        expected = frozen_design.loc[frozen_design["segment"].eq(segment)]
        expected_by_key = expected.set_index(["dataset", "unit_id"])
        source_dataset, target_dataset = (
            ("cole", "large") if segment == "cl" else ("tintori", "cole")
        )
        # spec line 843: the loader's windows are exactly design.tsv's windows,
        # for the source and for the target dataset.
        for dataset in (source_dataset, target_dataset):
            assert sorted(anchors.index.astype(str)) == sorted(
                expected.loc[expected["dataset"].eq(dataset), "unit_id"].astype(str)
            )
        for unit_id, anchor in anchors.iterrows():
            source = expected_by_key.loc[(source_dataset, unit_id)]
            target = expected_by_key.loc[(target_dataset, unit_id)]
            assert len(design["source_replicates"][anchors.index.get_loc(unit_id)]) == int(
                source["n"]
            )
            assert len(design["target_replicates"][anchors.index.get_loc(unit_id)]) == int(
                target["n"]
            )
            assert design["source_replicates"][anchors.index.get_loc(unit_id)] == str(
                source["replicates"]
            ).split("|")
            assert design["target_replicates"][anchors.index.get_loc(unit_id)] == str(
                target["replicates"]
            ).split("|")
            assert design["n_source"][anchors.index.get_loc(unit_id)] == int(source["n"])
            assert design["n_target"][anchors.index.get_loc(unit_id)] == int(target["n"])
        assert anchors.loc["U0037" if segment == "cl" else "U0022", "clade"] == "ABal|ABar"


@pytest.mark.data
def test_s7_h5ad_builds_reproduce_the_tc_pseudobulks() -> None:
    """§7: the driver's .h5ad builds reproduce 0c2's tc primary pseudobulks.

    The bracket states are built and checked for their embryos and shapes, not their
    values: 0c2 has no bracket pseudobulks to compare with (author decisions D8, D9).
    """
    config = _observed_segment(DERIVED_DIR, "tc")
    genes = list(config["genes"])
    tintori, cole, tintori_labels, cole_labels = _tc_primary_pseudobulks(DERIVED_DIR, config, genes)
    assert len(tintori) == len(cole) == 8
    assert tintori_labels == config["design"]["source_replicates"]
    assert cole_labels == config["design"]["target_replicates"]
    for built, frozen in zip(
        [*tintori, *cole], [*config["source_arrays"], *config["target_arrays"]], strict=True
    ):
        np.testing.assert_allclose(built, frozen, rtol=0, atol=5e-6)
    # m_S is the mean of the 8 window means, as B1_tc's is, not a mean over replicates.
    frozen_mean = np.mean([values.mean(axis=0) for values in config["source_arrays"]], axis=0)
    np.testing.assert_allclose(_tintori_primary_mean(tintori), frozen_mean, rtol=0, atol=5e-6)

    census = DERIVED_DIR / "census0c1"
    listing = _bracket_rows(
        pd.read_csv(census / "tintori_bracket.tsv", sep="\t", keep_default_na=False),
        pd.read_csv(census / "unitwin_tintori_cole.tsv", sep="\t", keep_default_na=False),
    )
    assert len(listing) == 24
    excluded = listing.loc[~listing["used"]]
    assert sorted(excluded["cell"]) == sorted(
        ["ABplaa", "ABplap", "ABplpa", "ABplpp", "ABpraa", "ABprap"]
        + ["ABprpa", "ABprpp", "Ca", "Cp", "MSa", "MSp"]
    )
    assert excluded["unit_id"].eq("").all()
    used = listing.loc[listing["used"]]
    assert used["cell"].tolist() == [
        "ABalaa",
        "ABalap",
        "ABalpa",
        "ABalpp",
        "ABaraa",
        "ABarap",
        "ABarpa",
        "ABarpp",
        "D",
        "Ea",
        "Ep",
        "P4",
    ]
    assert dict(zip(used["tintori_label"], used["unit_id"], strict=True)) == {
        "ABalx": "U0008",
        "ABarx": "U0028",
        "D": "U0068",
        "Ea": "U0073",
        "Ep": "U0076",
        "P4": "U0101",
    }
    groups = pd.read_csv(DERIVED_DIR / "expr0c2" / "gene_groups.tsv", sep="\t")
    flags = groups[["in_tc", "expressed_cl", "no_tc_primary_anchor"]].astype(str).eq("True")
    mapped = groups.loc[flags.all(axis=1), "wbgene"].astype(str).tolist()
    assert len(mapped) == 555
    for name in ("tintori", "cole"):
        adata = anndata.read_h5ad(DERIVED_DIR / "h5ad" / f"{name}.h5ad", backed="r")
        try:
            assert set(mapped) <= set(adata.var_names)
            assert set(genes) <= set(adata.var_names)
        finally:
            adata.file.close()

    rows, cole_states, tintori_units = _bracket_inputs(DERIVED_DIR, listing, mapped)
    assert [unit for _, _, unit in rows] == used["unit_id"].tolist()
    assert sorted(tintori_units) == ["U0008", "U0028", "U0068", "U0073", "U0076", "U0101"]
    expected_states = {f"15:{state}" for state in used["earlier"]}
    expected_states |= {f"28:{state}" for state in used["later"]}
    assert set(cole_states) == expected_states
    for row in used.itertuples(index=False):
        assert len(cole_states[f"15:{row.earlier}"][0]) == row.n_complete_cole15
        assert len(cole_states[f"28:{row.later}"][0]) == row.n_complete_cole28
    for ids, values in [*cole_states.values(), *tintori_units.values()]:
        assert values.shape == (len(ids), len(mapped))
        assert np.isfinite(values).all()
    # The 6 units share only 6 distinct Tintori embryos (design note §7.1).
    assert len({embryo for ids, _ in tintori_units.values() for embryo in ids}) == 6

    # D12 (FR5-2b): E2-prime's Ea states carry replicates.tsv's U0073 embryo labels
    # (Figure 1 of the FR5-2b design note), and none is a tc primary replicate.
    replicates = pd.read_csv(
        DERIVED_DIR / "expr0c2" / "replicates.tsv",
        sep="\t",
        keep_default_na=False,
        dtype={"replicate": str, "stage_b": str},
    )
    tc_rows = replicates.loc[replicates["segment"].eq("tc")]
    ea_rows = tc_rows.loc[tc_rows["unit_id"].eq("U0073")]
    ea = _e2prime_states(DERIVED_DIR, genes)
    expected_ea = {
        "cole15_labels": ("cole", "15", ["13.2", "14.2", "17.2"]),
        "cole28_labels": ("cole", "28", ["23", "24.1", "25", "27"]),
        "tintori_labels": ("tintori", "15", ["T16_r1", "T16_r3", "T16_r7", "T16_r8"]),
    }
    for key, (dataset, stage, labels) in expected_ea.items():
        frozen = ea_rows.loc[ea_rows["dataset"].eq(dataset) & ea_rows["stage_b"].eq(stage)]
        assert sorted(frozen["replicate"]) == labels
        assert sorted(ea[key].tolist()) == labels
        assert ea[key.removesuffix("_labels")].shape == (len(labels), len(genes))
    primary = set(
        tc_rows.loc[tc_rows["in_tc_primary"].astype(str).str.lower().eq("true"), "replicate"]
    )
    assert len(primary) == 25
    assert primary.isdisjoint({label for key in expected_ea for label in ea[key]})

    # D12 (FR5-2b): H-AB's two units get Figure 1's embryos: the same 11 Cole embryos over
    # each unit's states (one embryo is complete for several states) and replicates.tsv's
    # Tintori embryos, none of them a tc primary replicate.
    figure1_cole = ["13", "13.2", "14.2", "15", "17.2", "22", "23", "24.1", "24.2", "25", "27"]
    for unit in ("U0008", "U0028"):
        pairs = [(earlier, later) for earlier, later, owner in rows if owner == unit]
        assert len(pairs) == 4
        cole_embryos = {label for pair in pairs for key in pair for label in cole_states[key][0]}
        assert sorted(cole_embryos, key=float) == figure1_cole
        frozen = tc_rows.loc[
            tc_rows["unit_id"].eq(unit) & tc_rows["dataset"].eq("tintori"), "replicate"
        ]
        assert sorted(tintori_units[unit][0]) == sorted(frozen)
        assert primary.isdisjoint(cole_embryos | set(tintori_units[unit][0]))
