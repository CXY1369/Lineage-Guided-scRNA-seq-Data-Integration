"""Test metadata-only anchor construction and premise checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lgi.anchors import build_units, check_unit, observations, stage_sort_key
from lgi.errors import DataContractError


def _obs(rows: list[dict[str, object]], dataset: str) -> pd.DataFrame:
    if rows:
        frame = pd.DataFrame(rows)
    else:
        frame = pd.DataFrame(
            columns=[
                "obs_id",
                "embryo_id",
                "batch",
                "stage_nominal",
                "label_raw",
                "label_set",
                "cells_per_library",
            ]
        )
    frame["dataset"] = dataset
    frame["qc_pass"] = True
    frame["label_kind"] = "lineage"
    frame["large_time_valid"] = False
    frame["large_smoothed_embryo_time"] = np.nan
    return observations(frame.set_index("obs_id"))


def test_single_cell_has_two_complete_embryos() -> None:
    """Check p1, p2, and two p3-complete embryos for a singleton unit (T7.5)."""
    rows_a = [
        {
            "obs_id": f"a{i}",
            "embryo_id": f"e{i}",
            "batch": f"b{i}",
            "stage_nominal": "1",
            "label_raw": "A",
            "label_set": "A",
            "cells_per_library": 1,
        }
        for i in range(2)
    ]
    rows_b = [
        {
            "obs_id": f"b{i}",
            "embryo_id": f"e{i}",
            "batch": f"b{i}",
            "stage_nominal": "1",
            "label_raw": "A",
            "label_set": "A",
            "cells_per_library": 1,
        }
        for i in range(2)
    ]
    obs_a, obs_b = _obs(rows_a, "tintori"), _obs(rows_b, "cole")
    row = check_unit(build_units(obs_a, obs_b)[0], obs_a, obs_b, "tintori", "cole")

    assert row["p1_union_equal"] and row["p2_disjoint_a"] and row["p2_disjoint_b"]
    assert row["p3_n_complete_a"] == 2 and row["p3_n_complete_b"] == 2


def test_ab_pair_and_four_singletons_form_one_unit() -> None:
    """Check ABalx overlap with four Cole cells and incomplete p3 (T7.5)."""
    tintori_rows = [
        {
            "obs_id": "a1",
            "embryo_id": "e1",
            "batch": "b",
            "stage_nominal": "16-cell",
            "label_raw": "ABalx",
            "label_set": "ABala|ABalp|ABalpa|ABalpp",
            "cells_per_library": 2,
        },
    ]
    cole_rows = [
        {
            "obs_id": f"c{i}",
            "embryo_id": "e1",
            "batch": "b",
            "stage_nominal": "28",
            "label_raw": label,
            "label_set": label,
            "cells_per_library": 1,
        }
        for i, label in enumerate(("ABala", "ABalp", "ABalpa", "ABalpp"))
    ]
    obs_a, obs_b = _obs(tintori_rows, "tintori"), _obs(cole_rows, "cole")
    units = build_units(obs_a, obs_b)
    row = check_unit(units[0], obs_a, obs_b, "tintori", "cole")

    assert len(units) == 1 and row["p1_union_equal"]
    assert row["p3_n_complete_a"] == 0


def test_union_mismatch_and_one_sided_reasons() -> None:
    """Check union mismatch and one-sided p1 failure reasons (T7.5)."""
    a = _obs(
        [
            {
                "obs_id": "a",
                "embryo_id": "e",
                "batch": "b",
                "stage_nominal": "1",
                "label_raw": "MSa|MSp",
                "label_set": "MSa|MSp",
                "cells_per_library": 2,
            }
        ],
        "tintori",
    )
    b = _obs(
        [
            {
                "obs_id": "b",
                "embryo_id": "e",
                "batch": "b",
                "stage_nominal": "1",
                "label_raw": "MSa",
                "label_set": "MSa",
                "cells_per_library": 1,
            }
        ],
        "cole",
    )
    row = check_unit(build_units(a, b)[0], a, b, "tintori", "cole")
    assert row["p1_reason"] == "union_mismatch"
    one = check_unit(build_units(a, _obs([], "cole"))[0], a, _obs([], "cole"), "tintori", "cole")
    assert one["p1_reason"] == "one_sided_a"


def test_p2_overlap_and_transitive_units() -> None:
    """Check p2 overlap failure and transitive union-find connectivity (T7.5)."""
    a = _obs(
        [
            {
                "obs_id": "a1",
                "embryo_id": "e",
                "batch": "b",
                "stage_nominal": "1",
                "label_raw": "ABala",
                "label_set": "ABala",
                "cells_per_library": 1,
            },
            {
                "obs_id": "a2",
                "embryo_id": "e",
                "batch": "b",
                "stage_nominal": "1",
                "label_raw": "ABala+ABalp",
                "label_set": "ABala|ABalp",
                "cells_per_library": 2,
            },
        ],
        "tintori",
    )
    b = _obs(
        [
            {
                "obs_id": "b1",
                "embryo_id": "e",
                "batch": "b",
                "stage_nominal": "1",
                "label_raw": "ABalp",
                "label_set": "ABalp",
                "cells_per_library": 1,
            },
            {
                "obs_id": "b2",
                "embryo_id": "e",
                "batch": "b",
                "stage_nominal": "1",
                "label_raw": "ABara",
                "label_set": "ABara",
                "cells_per_library": 1,
            },
        ],
        "cole",
    )
    units = build_units(a, b)
    assert len(units) == 2
    first = check_unit(units[0], a, b, "tintori", "cole")
    assert first["p2_disjoint_a"] is False


def test_stage_sort_key_rejects_non_numeric_stage() -> None:
    """Check stage_sort_key's leading-digit contract (T7.5)."""
    assert stage_sort_key("16-cell") == (16, "16-cell")
    with pytest.raises(DataContractError):
        stage_sort_key("")
