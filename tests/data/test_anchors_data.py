"""Check generated anchor observations and censuses when h5ad outputs exist."""

from __future__ import annotations

import anndata
import pandas as pd
import pytest

from lgi.anchors import build_units, check_unit, observations
from lgi.paths import DERIVED_DIR

pytestmark = pytest.mark.data


def _computed_units(side_a: str, side_b: str) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    adata = {
        dataset: anndata.read_h5ad(DERIVED_DIR / f"h5ad/{dataset}.h5ad")
        for dataset in (side_a, side_b)
    }
    obs = {dataset: observations(value.obs) for dataset, value in adata.items()}
    units = build_units(obs[side_a], obs[side_b])
    rows = [check_unit(unit, obs[side_a], obs[side_b], side_a, side_b) for unit in units]
    return obs, pd.DataFrame(rows).sort_values("unit_id", ignore_index=True)


def test_anchor_outputs_and_determinism(derived_file) -> None:
    """Check T7.5 counts and deterministic unit serialization."""
    expected_observations = {"tintori": 164, "cole": 814, "large": 35262}
    for dataset, expected in expected_observations.items():
        table = pd.read_csv(
            derived_file(f"anchors/observations_{dataset}.tsv"),
            sep="\t",
            keep_default_na=False,
        )
        assert len(table) == expected

    expected_units = {"tintori_cole": 102, "cole_large": 384}
    for pair, expected in expected_units.items():
        table = pd.read_csv(
            derived_file(f"anchors/units_{pair}.tsv"), sep="\t", keep_default_na=False
        )
        assert len(table) == expected

    for side_a, side_b in (("tintori", "cole"), ("cole", "large")):
        first_obs, first_units = _computed_units(side_a, side_b)
        second_obs, second_units = _computed_units(side_a, side_b)
        assert first_units.to_csv(
            sep="\t", index=False, lineterminator="\n"
        ) == second_units.to_csv(sep="\t", index=False, lineterminator="\n")
        assert first_obs[side_a].to_csv(sep="\t", index=False, lineterminator="\n") == (
            second_obs[side_a].to_csv(sep="\t", index=False, lineterminator="\n")
        )


def test_tintori_cole_anchor_identities(derived_file) -> None:
    """Check the 13 early units and two later lineage units from T7.5."""
    table = pd.read_csv(
        derived_file("anchors/units_tintori_cole.tsv"), sep="\t", keep_default_na=False
    )
    early = {
        "P0",
        "AB",
        "P1",
        "ABa",
        "ABp",
        "EMS",
        "P2",
        "MS",
        "E",
        "C",
        "P3",
        "ABal|ABar",
        "ABpl|ABpr",
    }
    early_table = table.loc[table["cells"].isin(early)]
    assert set(early_table["cells"]) == early
    assert len(early_table) == 13
    assert early_table["p1_union_equal"].all()
    assert early_table["p2_disjoint_a"].all() and early_table["p2_disjoint_b"].all()

    later = table.loc[table["cells"].isin({"MSa|MSp", "Ca|Cp"})]
    assert set(later["cells"]) == {"MSa|MSp", "Ca|Cp"}
    assert later["p1_union_equal"].all()


def test_anchor_summary_counts(derived_file) -> None:
    """Check the complete T7.5 pair summaries and stage censuses."""
    pair_expected = {
        "tintori_cole": {
            "n_units": 102,
            "p1": 22,
            "p2": 100,
            "p1_p2": 22,
            "one_sided_a": 0,
            "one_sided_b": 80,
            "union_mismatch": 0,
            "cross": 0,
            "max_cells": 8,
        },
        "cole_large": {
            "n_units": 384,
            "p1": 55,
            "p2": 371,
            "p1_p2": 51,
            "one_sided_a": 26,
            "one_sided_b": 303,
            "union_mismatch": 0,
            "cross": 78,
            "max_cells": 12,
        },
    }
    for pair, expected in pair_expected.items():
        table = pd.read_csv(
            derived_file(f"anchors/units_{pair}.tsv"), sep="\t", keep_default_na=False
        )
        assert {
            "n_units": len(table),
            "p1": int(table["p1_union_equal"].sum()),
            "p2": int((table["p2_disjoint_a"] & table["p2_disjoint_b"]).sum()),
            "p1_p2": int(
                (table["p1_union_equal"] & table["p2_disjoint_a"] & table["p2_disjoint_b"]).sum()
            ),
            "one_sided_a": int((table["p1_reason"] == "one_sided_a").sum()),
            "one_sided_b": int((table["p1_reason"] == "one_sided_b").sum()),
            "union_mismatch": int((table["p1_reason"] == "union_mismatch").sum()),
            "cross": int(table["has_cross_lineage"].sum()),
            "max_cells": int(table["n_cells"].max()),
        } == expected

    expected_tintori_cole = pd.DataFrame(
        [
            ["1-cell", 1, 1, 1, 1, 1, 0],
            ["2-cell", 2, 2, 2, 2, 2, 0],
            ["4-cell", 4, 4, 4, 4, 0, 0],
            ["8-cell", 6, 6, 6, 6, 5, 0],
            ["16-cell", 9, 9, 9, 9, 7, 0],
            ["", 80, 0, 78, 0, 51, 0],
        ],
        columns=[
            "stages_a",
            "n_units",
            "n_p1_pass",
            "n_p2_pass",
            "n_p3_a_ge2",
            "n_p3_b_ge2",
            "n_cross_lineage",
        ],
    )
    expected_cole_large = pd.DataFrame(
        [
            ["1", 1, 0, 1, 1, 0, 0],
            ["2", 2, 0, 2, 2, 0, 0],
            ["4", 4, 0, 4, 0, 0, 0],
            ["8", 5, 0, 5, 4, 0, 0],
            ["8;15", 1, 0, 1, 1, 0, 0],
            ["15", 5, 4, 5, 5, 0, 0],
            ["15;28", 2, 0, 2, 2, 0, 0],
            ["28", 13, 6, 13, 12, 0, 0],
            ["28;51", 3, 2, 1, 3, 0, 0],
            ["51", 20, 19, 19, 16, 0, 2],
            ["51;102", 1, 1, 0, 0, 0, 1],
            ["102", 24, 23, 24, 5, 0, 2],
            ["", 303, 0, 294, 0, 0, 73],
        ],
        columns=expected_tintori_cole.columns,
    )
    for name, expected in (
        ("tintori_cole", expected_tintori_cole),
        ("cole_large", expected_cole_large),
    ):
        actual = pd.read_csv(
            derived_file(f"anchors/census_prelim_{name}.tsv"),
            sep="\t",
            dtype={"stages_a": str},
            keep_default_na=False,
        )
        pd.testing.assert_frame_equal(actual, expected)
