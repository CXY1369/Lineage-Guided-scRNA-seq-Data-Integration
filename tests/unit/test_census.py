"""Test metadata-only unit-window census rules from milestone 0c1."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lgi.anchors import Unit
from lgi.census import (
    UnitWindow,
    bracket_table,
    census_summary,
    check_unit_window,
    large_eligibility,
    separability,
    unit_windows,
    window_status,
)


def _obs(rows: list[dict[str, object]], dataset: str) -> pd.DataFrame:
    """Build a small metadata-only observation frame for census tests."""
    frame = pd.DataFrame(rows)
    if frame.empty:
        frame = pd.DataFrame(
            columns=[
                "obs_id",
                "dataset",
                "embryo_id",
                "batch",
                "stage_nominal",
                "label_raw",
                "label_set",
                "label_kind",
                "cells_per_library",
                "large_time",
            ]
        )
    frame["dataset"] = dataset
    frame["label_kind"] = frame.get("label_kind", "lineage")
    frame["large_time"] = frame.get("large_time", np.nan)
    return frame


def _intervals(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Build the timing.member_intervals-shaped frame used by census tests."""
    columns = [
        "dataset",
        "obs_id",
        "embryo_id",
        "batch",
        "stage_nominal",
        "large_time",
        "cell",
        "life_lo",
        "life_hi",
        "time_lo",
        "time_hi",
        "empty",
        "phase_lo",
        "phase_hi",
        "rule",
        "reason",
    ]
    return pd.DataFrame(rows, columns=columns)


def test_large_eligibility_records_all_failing_members_and_reason_precedence() -> None:
    """Check D9's per-observation checks and outside-lifespan precedence."""
    unit = Unit(
        "U0001",
        frozenset({"A", "B"}),
        frozenset({frozenset({"A", "B"})}),
        frozenset({frozenset({"A", "B"})}),
    )
    window = UnitWindow(unit, "28", "", "primary")
    obs = _obs(
        [
            {
                "obs_id": "l1",
                "embryo_id": "e1",
                "batch": "b1",
                "stage_nominal": "28",
                "label_raw": "A/B",
                "label_set": "A|B",
                "large_time": 10.0,
            }
        ],
        "large",
    )
    cole = _intervals(
        [
            {
                "dataset": "cole",
                "obs_id": "c1",
                "embryo_id": "e1",
                "batch": "c1",
                "stage_nominal": "28",
                "large_time": np.nan,
                "cell": "A",
                "life_lo": 0.0,
                "life_hi": 20.0,
                "time_lo": 5.0,
                "time_hi": 15.0,
                "empty": False,
                "phase_lo": 0.0,
                "phase_hi": 1.0,
                "rule": "stage_window",
                "reason": "",
            },
            {
                "dataset": "cole",
                "obs_id": "c1",
                "embryo_id": "e1",
                "batch": "c1",
                "stage_nominal": "28",
                "large_time": np.nan,
                "cell": "B",
                "life_lo": 0.0,
                "life_hi": 20.0,
                "time_lo": 5.0,
                "time_hi": 15.0,
                "empty": False,
                "phase_lo": 0.0,
                "phase_hi": 1.0,
                "rule": "stage_window",
                "reason": "",
            },
        ]
    )
    large = _intervals(
        [
            {
                "dataset": "large",
                "obs_id": "l1",
                "embryo_id": "e1",
                "batch": "b1",
                "stage_nominal": "",
                "large_time": 10.0,
                "cell": "A",
                "life_lo": 0.0,
                "life_hi": 20.0,
                "time_lo": 10.0,
                "time_hi": 10.0,
                "empty": True,
                "phase_lo": 0.0,
                "phase_hi": 0.0,
                "rule": "large_band",
                "reason": "outside_own_lifespan",
            },
            {
                "dataset": "large",
                "obs_id": "l1",
                "embryo_id": "e1",
                "batch": "b1",
                "stage_nominal": "",
                "large_time": 10.0,
                "cell": "B",
                "life_lo": 0.0,
                "life_hi": 20.0,
                "time_lo": 30.0,
                "time_hi": 40.0,
                "empty": False,
                "phase_lo": 0.0,
                "phase_hi": 0.0,
                "rule": "large_band",
                "reason": "",
            },
        ]
    )

    result = large_eligibility(window, obs, cole, large, rule="b")

    assert not bool(result.loc[0, "eligible"])
    assert result.loc[0, "reason"] == "outside_own_lifespan"
    assert result.loc[0, "failing_cells"] == "A|B"
    assert "band_l" not in result.columns
    assert "band_u" not in result.columns


def test_large_eligibility_uses_the_window_stage_and_requires_each_cole_member() -> None:
    """Check D26's stage-specific Cole intervals and absent-member rule."""
    unit = Unit(
        "U0001",
        frozenset({"A", "B"}),
        frozenset({frozenset({"A", "B"})}),
        frozenset({frozenset({"A", "B"})}),
    )
    obs_large = _obs(
        [
            {
                "obs_id": "l1",
                "embryo_id": "e1",
                "batch": "b1",
                "stage_nominal": "",
                "label_raw": "A/B",
                "label_set": "A|B",
                "large_time": 10.0,
            }
        ],
        "large",
    )
    cole = _intervals(
        [
            {
                "dataset": "cole",
                "obs_id": f"c_{stage}_{cell}",
                "embryo_id": "e1",
                "batch": "c1",
                "stage_nominal": stage,
                "large_time": np.nan,
                "cell": cell,
                "life_lo": 0.0,
                "life_hi": 40.0,
                "time_lo": lo,
                "time_hi": hi,
                "empty": False,
                "phase_lo": np.nan,
                "phase_hi": np.nan,
                "rule": "stage_window",
                "reason": "",
            }
            for stage, lo, hi, cells in (
                ("28", 0.0, 20.0, ("A", "B")),
                ("51", 5.0, 15.0, ("A",)),
            )
            for cell in cells
        ]
    )
    large = _intervals(
        [
            {
                "dataset": "large",
                "obs_id": "l1",
                "embryo_id": "e1",
                "batch": "b1",
                "stage_nominal": "",
                "large_time": 10.0,
                "cell": cell,
                "life_lo": 0.0,
                "life_hi": 40.0,
                "time_lo": 5.0,
                "time_hi": 15.0,
                "empty": False,
                "phase_lo": np.nan,
                "phase_hi": np.nan,
                "rule": "large_band",
                "reason": "",
            }
            for cell in ("A", "B")
        ]
    )

    result_28 = large_eligibility(
        UnitWindow(unit, "28", "", "primary"), obs_large, cole, large, rule="b"
    )
    result_51 = large_eligibility(
        UnitWindow(unit, "51", "", "primary"), obs_large, cole, large, rule="b"
    )

    assert bool(result_28.loc[0, "eligible"])
    assert not bool(result_51.loc[0, "eligible"])
    assert result_51.loc[0, "reason"] == "no_overlap"
    assert result_51.loc[0, "failing_cells"] == "B"


def test_condition_four_reports_union_lost_without_combining_large_intervals() -> None:
    """Check D10 that an eligible subset cannot be rescued by interval unioning."""
    unit = Unit(
        "U0001",
        frozenset({"A", "B"}),
        frozenset({frozenset({"A", "B"})}),
        frozenset({frozenset({"A"}), frozenset({"A", "B"})}),
    )
    window = UnitWindow(unit, "28", "", "primary")
    large = _obs(
        [
            {
                "obs_id": "l1",
                "embryo_id": "e1",
                "batch": "b1",
                "stage_nominal": "",
                "label_raw": "A",
                "label_set": "A",
                "large_time": 10.0,
            },
            {
                "obs_id": "l2",
                "embryo_id": "e2",
                "batch": "b2",
                "stage_nominal": "",
                "label_raw": "A/B",
                "label_set": "A|B",
                "large_time": 10.0,
            },
        ],
        "large",
    )
    cole_intervals = _intervals(
        [
            {
                "dataset": "cole",
                "obs_id": "c1",
                "embryo_id": "e1",
                "batch": "c1",
                "stage_nominal": "28",
                "large_time": np.nan,
                "cell": "A",
                "life_lo": 0.0,
                "life_hi": 20.0,
                "time_lo": 5.0,
                "time_hi": 15.0,
                "empty": False,
                "phase_lo": np.nan,
                "phase_hi": np.nan,
                "rule": "stage_window",
                "reason": "",
            },
            {
                "dataset": "cole",
                "obs_id": "c2",
                "embryo_id": "e2",
                "batch": "c2",
                "stage_nominal": "28",
                "large_time": np.nan,
                "cell": "A",
                "life_lo": 0.0,
                "life_hi": 20.0,
                "time_lo": 5.0,
                "time_hi": 15.0,
                "empty": False,
                "phase_lo": np.nan,
                "phase_hi": np.nan,
                "rule": "stage_window",
                "reason": "",
            },
            {
                "dataset": "cole",
                "obs_id": "c2",
                "embryo_id": "e2",
                "batch": "c2",
                "stage_nominal": "28",
                "large_time": np.nan,
                "cell": "B",
                "life_lo": 0.0,
                "life_hi": 20.0,
                "time_lo": 5.0,
                "time_hi": 15.0,
                "empty": False,
                "phase_lo": np.nan,
                "phase_hi": np.nan,
                "rule": "stage_window",
                "reason": "",
            },
        ]
    )
    large_intervals = _intervals(
        [
            {
                "dataset": "large",
                "obs_id": "l1",
                "embryo_id": "e1",
                "batch": "b1",
                "stage_nominal": "",
                "large_time": 10.0,
                "cell": "A",
                "life_lo": 0.0,
                "life_hi": 20.0,
                "time_lo": 5.0,
                "time_hi": 15.0,
                "empty": False,
                "phase_lo": np.nan,
                "phase_hi": np.nan,
                "rule": "large_band",
                "reason": "",
            },
            {
                "dataset": "large",
                "obs_id": "l2",
                "embryo_id": "e2",
                "batch": "b2",
                "stage_nominal": "",
                "large_time": 10.0,
                "cell": "A",
                "life_lo": 0.0,
                "life_hi": 20.0,
                "time_lo": 5.0,
                "time_hi": 15.0,
                "empty": False,
                "phase_lo": np.nan,
                "phase_hi": np.nan,
                "rule": "large_band",
                "reason": "",
            },
            {
                "dataset": "large",
                "obs_id": "l2",
                "embryo_id": "e2",
                "batch": "b2",
                "stage_nominal": "",
                "large_time": 10.0,
                "cell": "B",
                "life_lo": 0.0,
                "life_hi": 20.0,
                "time_lo": 30.0,
                "time_hi": 40.0,
                "empty": False,
                "phase_lo": np.nan,
                "phase_hi": np.nan,
                "rule": "large_band",
                "reason": "",
            },
        ]
    )

    eligibility = large_eligibility(window, large, cole_intervals, large_intervals, rule="b")

    assert eligibility["eligible"].tolist() == [True, False]
    assert eligibility.loc[1, "reason"] == "no_overlap"


def test_check_unit_window_evaluates_both_large_rules() -> None:
    """Check that the Large checker can select lifespan and calibrated intervals."""
    unit = Unit(
        "U0001",
        frozenset({"A"}),
        frozenset({frozenset({"A"})}),
        frozenset({frozenset({"A"})}),
    )
    cole = _obs(
        [
            {
                "obs_id": "c1",
                "embryo_id": "e1",
                "batch": "c1",
                "stage_nominal": "28",
                "label_raw": "A",
                "label_set": "A",
                "cells_per_library": 1,
            },
            {
                "obs_id": "c_multi",
                "embryo_id": "e_multi",
                "batch": "b_multi",
                "stage_nominal": "28",
                "label_raw": "A/B",
                "label_set": "A|B",
                "cells_per_library": 2,
            },
        ],
        "cole",
    )
    large = _obs(
        [
            {
                "obs_id": "l1",
                "embryo_id": "e1",
                "batch": "b1",
                "stage_nominal": "",
                "label_raw": "A",
                "label_set": "A",
                "large_time": 10.0,
            }
        ],
        "large",
    )
    cole_intervals = _intervals(
        [
            {
                "dataset": "cole",
                "obs_id": "c1",
                "embryo_id": "e1",
                "batch": "c1",
                "stage_nominal": "28",
                "large_time": np.nan,
                "cell": "A",
                "life_lo": 0.0,
                "life_hi": 20.0,
                "time_lo": 0.0,
                "time_hi": 5.0,
                "empty": False,
                "phase_lo": np.nan,
                "phase_hi": np.nan,
                "rule": "stage_window",
                "reason": "",
            }
        ]
    )
    large_intervals = _intervals(
        [
            {
                "dataset": "large",
                "obs_id": "l1",
                "embryo_id": "e1",
                "batch": "b1",
                "stage_nominal": "",
                "large_time": 10.0,
                "cell": "A",
                "life_lo": 0.0,
                "life_hi": 20.0,
                "time_lo": 0.0,
                "time_hi": 20.0,
                "empty": False,
                "phase_lo": np.nan,
                "phase_hi": np.nan,
                "rule": "large_lifespan",
                "reason": "",
            },
            {
                "dataset": "large",
                "obs_id": "l1",
                "embryo_id": "e1",
                "batch": "b1",
                "stage_nominal": "",
                "large_time": 10.0,
                "cell": "A",
                "life_lo": 0.0,
                "life_hi": 20.0,
                "time_lo": 10.0,
                "time_hi": 20.0,
                "empty": False,
                "phase_lo": np.nan,
                "phase_hi": np.nan,
                "rule": "large_band",
                "reason": "",
            },
        ]
    )
    row = check_unit_window(
        UnitWindow(unit, "28", "", "primary"),
        cole,
        large,
        cole_intervals,
        large_intervals,
        obs_tintori=_obs([], "tintori"),
    )

    assert row["n_eligible_a"] == 1
    assert row["n_eligible_b"] == 0


def test_unit_windows_split_cole_stages() -> None:
    """Check D15 that Cole stages become independent windows."""
    unit = Unit(
        "U0001", frozenset({"A"}), frozenset({frozenset({"A"})}), frozenset({frozenset({"A"})})
    )
    tintori = _obs(
        [
            {
                "obs_id": "t1",
                "embryo_id": "e1",
                "batch": "b1",
                "stage_nominal": "1-cell",
                "label_raw": "A",
                "label_set": "A",
                "cells_per_library": 1,
            }
        ],
        "tintori",
    )
    cole = _obs(
        [
            {
                "obs_id": "c1",
                "embryo_id": "e1",
                "batch": "b1",
                "stage_nominal": "1",
                "label_raw": "A",
                "label_set": "A",
                "cells_per_library": 1,
            },
            {
                "obs_id": "c2",
                "embryo_id": "e2",
                "batch": "b2",
                "stage_nominal": "2",
                "label_raw": "A",
                "label_set": "A",
                "cells_per_library": 1,
            },
        ],
        "cole",
    )

    windows = unit_windows([unit], tintori, cole, "tintori", "cole")

    assert [(item.stage_a, item.stage_b, item.layer) for item in windows] == [
        ("1-cell", "1", "primary")
    ]


def test_large_rule_classes_use_each_rule_eligible_set() -> None:
    """Check that the (a) class is not borrowed from the calibrated-band set."""
    unit = Unit(
        "U0001",
        frozenset({"A", "B"}),
        frozenset({frozenset({"A"}), frozenset({"B"})}),
        frozenset({frozenset({"A", "B"}), frozenset({"A"})}),
    )
    window = UnitWindow(unit, "28", "", "primary")
    cole = _obs(
        [
            {
                "obs_id": "cA",
                "embryo_id": "eA",
                "batch": "cA",
                "stage_nominal": "28",
                "label_raw": "A",
                "label_set": "A",
                "cells_per_library": 1,
            },
            {
                "obs_id": "cB",
                "embryo_id": "eB",
                "batch": "cB",
                "stage_nominal": "28",
                "label_raw": "B",
                "label_set": "B",
                "cells_per_library": 1,
            },
        ],
        "cole",
    )
    large = _obs(
        [
            {
                "obs_id": "l_multi",
                "embryo_id": "e1",
                "batch": "b1",
                "stage_nominal": "28",
                "label_raw": "A/B",
                "label_set": "A|B",
                "large_time": 10.0,
            },
            {
                "obs_id": "l_single",
                "embryo_id": "e2",
                "batch": "b2",
                "stage_nominal": "28",
                "label_raw": "A",
                "label_set": "A",
                "large_time": 10.0,
            },
        ],
        "large",
    )
    cole_intervals = _intervals(
        [
            {
                "dataset": "cole",
                "obs_id": obs_id,
                "embryo_id": obs_id,
                "batch": obs_id,
                "stage_nominal": "28",
                "large_time": np.nan,
                "cell": cell,
                "life_lo": 0.0,
                "life_hi": 20.0,
                "time_lo": 0.0,
                "time_hi": 20.0,
                "empty": False,
                "phase_lo": np.nan,
                "phase_hi": np.nan,
                "rule": "stage_window",
                "reason": "",
            }
            for obs_id, cell in (("cA", "A"), ("cB", "B"))
        ]
    )
    large_intervals = _intervals(
        [
            {
                "dataset": "large",
                "obs_id": obs_id,
                "embryo_id": obs_id,
                "batch": "b1" if obs_id == "l_multi" else "b2",
                "stage_nominal": "",
                "large_time": 10.0,
                "cell": cell,
                "life_lo": 0.0,
                "life_hi": 20.0,
                "time_lo": 0.0,
                "time_hi": 20.0,
                "empty": False,
                "phase_lo": np.nan,
                "phase_hi": np.nan,
                "rule": rule,
                "reason": "",
            }
            for obs_id, cells in (("l_multi", ("A", "B")), ("l_single", ("A",)))
            for cell in cells
            for rule in ("large_lifespan", "large_band")
        ]
    )
    large_intervals.loc[
        (large_intervals["obs_id"] == "l_multi")
        & (large_intervals["cell"] == "A")
        & (large_intervals["rule"] == "large_band"),
        ["time_lo", "time_hi", "empty"],
    ] = [30.0, 40.0, True]

    row = check_unit_window(
        window,
        cole,
        large,
        cole_intervals,
        large_intervals,
        obs_tintori=_obs([], "tintori"),
    )

    assert row["class_a"] == "separable"
    assert row["class_b"] == "singleton"
    assert row["c4_pass_b"] is False


def test_cole_large_class_uses_full_cole_and_tintori_frames() -> None:
    """Check D27's full-frame separator sources and required Tintori input."""
    unit = Unit(
        "U0001",
        frozenset({"A", "B"}),
        frozenset({frozenset({"A", "B"}), frozenset({"A"})}),
        frozenset({frozenset({"A", "B"})}),
    )
    cole = _obs(
        [
            {
                "obs_id": "c28",
                "embryo_id": "e28",
                "batch": "c28",
                "stage_nominal": "28",
                "label_raw": "A/B",
                "label_set": "A|B",
                "cells_per_library": 2,
            },
            {
                "obs_id": "c51_a",
                "embryo_id": "e51",
                "batch": "c51",
                "stage_nominal": "51",
                "label_raw": "A",
                "label_set": "A",
                "cells_per_library": 1,
            },
        ],
        "cole",
    )
    tintori = _obs(
        [
            {
                "obs_id": "t16_b",
                "embryo_id": "t16",
                "batch": "t16",
                "stage_nominal": "16-cell",
                "label_raw": "B",
                "label_set": "B",
                "cells_per_library": 1,
            }
        ],
        "tintori",
    )
    large = _obs(
        [
            {
                "obs_id": "l_multi",
                "embryo_id": "el",
                "batch": "l1",
                "stage_nominal": "",
                "label_raw": "A/B",
                "label_set": "A|B",
                "large_time": 10.0,
            }
        ],
        "large",
    )
    cole_intervals = _intervals(
        [
            {
                "dataset": "cole",
                "obs_id": "c28",
                "embryo_id": "e28",
                "batch": "c28",
                "stage_nominal": "28",
                "large_time": np.nan,
                "cell": cell,
                "life_lo": 0.0,
                "life_hi": 20.0,
                "time_lo": 0.0,
                "time_hi": 20.0,
                "empty": False,
                "phase_lo": np.nan,
                "phase_hi": np.nan,
                "rule": "stage_window",
                "reason": "",
            }
            for cell in ("A", "B")
        ]
    )
    large_intervals = _intervals(
        [
            {
                "dataset": "large",
                "obs_id": "l_multi",
                "embryo_id": "el",
                "batch": "l1",
                "stage_nominal": "",
                "large_time": 10.0,
                "cell": cell,
                "life_lo": 0.0,
                "life_hi": 20.0,
                "time_lo": 0.0,
                "time_hi": 20.0,
                "empty": False,
                "phase_lo": np.nan,
                "phase_hi": np.nan,
                "rule": rule,
                "reason": "",
            }
            for cell in ("A", "B")
            for rule in ("large_lifespan", "large_band")
        ]
    )

    row = check_unit_window(
        UnitWindow(unit, "28", "", "primary"),
        cole,
        large,
        cole_intervals,
        large_intervals,
        obs_tintori=tintori,
    )
    assert row["class_b"] == "separable"
    assert row["separating_datasets_b"] == "cole;tintori"
    assert row["separating_stages_b"] == "16-cell;51"
    with pytest.raises(ValueError, match="Tintori"):
        check_unit_window(
            UnitWindow(unit, "28", "", "primary"),
            cole,
            large,
            cole_intervals,
            large_intervals,
        )

    large_only = _obs(
        [
            {
                "obs_id": "l_multi",
                "embryo_id": "el",
                "batch": "l1",
                "stage_nominal": "",
                "label_raw": "A/B",
                "label_set": "A|B",
                "large_time": 10.0,
            },
            {
                "obs_id": "l_a",
                "embryo_id": "ela",
                "batch": "l2",
                "stage_nominal": "",
                "label_raw": "A",
                "label_set": "A",
                "large_time": 10.0,
            },
        ],
        "large",
    )
    large_only_intervals = _intervals(
        [
            {
                "dataset": "large",
                "obs_id": obs_id,
                "embryo_id": obs_id,
                "batch": batch,
                "stage_nominal": "",
                "large_time": 10.0,
                "cell": cell,
                "life_lo": 0.0,
                "life_hi": 20.0,
                "time_lo": 0.0,
                "time_hi": 20.0,
                "empty": False,
                "phase_lo": np.nan,
                "phase_hi": np.nan,
                "rule": rule,
                "reason": "",
            }
            for obs_id, batch, cells in (
                ("l_multi", "l1", ("A", "B")),
                ("l_a", "l2", ("A",)),
            )
            for cell in cells
            for rule in ("large_lifespan", "large_band")
        ]
    )
    row_large_only = check_unit_window(
        UnitWindow(unit, "28", "", "primary"),
        cole.iloc[[0]],
        large_only,
        cole_intervals,
        large_only_intervals,
        obs_tintori=_obs([], "tintori"),
    )
    assert row_large_only["class_b"] == "unseparable"


def test_cole_large_separability_ignores_singleton_large_labels() -> None:
    """Check D30 that only members of multi-member Large labels need separators."""
    unit = Unit(
        "U0001",
        frozenset({"A", "B", "C"}),
        frozenset({frozenset({"A", "B", "C"})}),
        frozenset({frozenset({"A"}), frozenset({"B", "C"})}),
    )
    cole = _obs(
        [
            {
                "obs_id": "c28",
                "embryo_id": "e28",
                "batch": "c28",
                "stage_nominal": "28",
                "label_raw": "A/B/C",
                "label_set": "A|B|C",
                "cells_per_library": 3,
            },
            {
                "obs_id": "c51_b",
                "embryo_id": "e51b",
                "batch": "c51b",
                "stage_nominal": "51",
                "label_raw": "B",
                "label_set": "B",
                "cells_per_library": 1,
            },
            {
                "obs_id": "c51_c",
                "embryo_id": "e51c",
                "batch": "c51c",
                "stage_nominal": "51",
                "label_raw": "C",
                "label_set": "C",
                "cells_per_library": 1,
            },
        ],
        "cole",
    )
    large = _obs(
        [
            {
                "obs_id": "l_a",
                "embryo_id": "el_a",
                "batch": "l_a",
                "stage_nominal": "",
                "label_raw": "A",
                "label_set": "A",
                "large_time": 10.0,
            },
            {
                "obs_id": "l_bc",
                "embryo_id": "el_bc",
                "batch": "l_bc",
                "stage_nominal": "",
                "label_raw": "B/C",
                "label_set": "B|C",
                "large_time": 10.0,
            },
        ],
        "large",
    )
    tintori_a_only = _obs(
        [
            {
                "obs_id": "t8_a",
                "embryo_id": "t8",
                "batch": "t8",
                "stage_nominal": "8-cell",
                "label_raw": "A",
                "label_set": "A",
                "cells_per_library": 1,
            }
        ],
        "tintori",
    )
    cole_intervals = _intervals(
        [
            {
                "dataset": "cole",
                "obs_id": "c28",
                "embryo_id": "e28",
                "batch": "c28",
                "stage_nominal": "28",
                "large_time": np.nan,
                "cell": cell,
                "life_lo": 0.0,
                "life_hi": 20.0,
                "time_lo": 0.0,
                "time_hi": 20.0,
                "empty": False,
                "phase_lo": np.nan,
                "phase_hi": np.nan,
                "rule": "stage_window",
                "reason": "",
            }
            for cell in ("A", "B", "C")
        ]
        + [
            {
                "dataset": "cole",
                "obs_id": obs_id,
                "embryo_id": embryo_id,
                "batch": batch,
                "stage_nominal": "51",
                "large_time": np.nan,
                "cell": cell,
                "life_lo": 0.0,
                "life_hi": 20.0,
                "time_lo": 0.0,
                "time_hi": 20.0,
                "empty": False,
                "phase_lo": np.nan,
                "phase_hi": np.nan,
                "rule": "stage_window",
                "reason": "",
            }
            for obs_id, embryo_id, batch, cell in (
                ("c51_b", "e51b", "c51b", "B"),
                ("c51_c", "e51c", "c51c", "C"),
            )
        ]
    )
    large_intervals = _intervals(
        [
            {
                "dataset": "large",
                "obs_id": obs_id,
                "embryo_id": obs_id,
                "batch": obs_id,
                "stage_nominal": "",
                "large_time": 10.0,
                "cell": cell,
                "life_lo": 0.0,
                "life_hi": 20.0,
                "time_lo": 0.0,
                "time_hi": 20.0,
                "empty": False,
                "phase_lo": np.nan,
                "phase_hi": np.nan,
                "rule": rule,
                "reason": "",
            }
            for obs_id, cells in (("l_a", ("A",)), ("l_bc", ("B", "C")))
            for cell in cells
            for rule in ("large_lifespan", "large_band")
        ]
    )

    row_a_only = check_unit_window(
        UnitWindow(unit, "28", "", "primary"),
        cole,
        large,
        cole_intervals,
        large_intervals,
        obs_tintori=tintori_a_only,
    )
    assert row_a_only["class_a"] == "separable"
    assert row_a_only["class_b"] == "separable"
    assert row_a_only["separating_datasets_a"] == "cole"
    assert row_a_only["separating_datasets_b"] == "cole"
    assert row_a_only["separating_stages_a"] == "51"
    assert row_a_only["separating_stages_b"] == "51"

    row_a_nowhere = check_unit_window(
        UnitWindow(unit, "28", "", "primary"),
        cole,
        large,
        cole_intervals,
        large_intervals,
        obs_tintori=_obs([], "tintori"),
    )
    assert row_a_nowhere["class_a"] == "separable"
    assert row_a_nowhere["class_b"] == "separable"
    assert row_a_nowhere["separating_datasets_a"] == "cole"
    assert row_a_nowhere["separating_datasets_b"] == "cole"
    assert row_a_nowhere["separating_stages_a"] == "51"
    assert row_a_nowhere["separating_stages_b"] == "51"


def test_census_summary_uses_stage_compositions_and_large_support() -> None:
    """Check D28's composition sizes, blanks, and separate Large support counts."""
    rows = [
        {
            "layer": "primary",
            "stage_a": "28",
            "stage_b": "",
            "unit_id": "U0001",
            "n_atomic_a": 1,
            "n_atomic_b": 1,
            "p1_union_equal": True,
            "p2_disjoint_a": True,
            "p2_disjoint_b": True,
            "p3_n_complete_a": 2,
            "p3_n_complete_b": -1,
            "c4_pass_b": True,
            "c4_pass_a": True,
            "has_cross_lineage": False,
            "status": "primary",
            "status_a": "primary",
            "status_b": "primary",
            "class_a": "singleton",
            "class_b": "singleton",
            "n_batches_a": 2,
            "n_batches_b": 1,
            "n_obs_large": 3,
            "n_eligible_a": 3,
            "n_eligible_b": 3,
        },
        {
            "layer": "primary",
            "stage_a": "28",
            "stage_b": "",
            "unit_id": "U0002",
            "n_atomic_a": 2,
            "n_atomic_b": 2,
            "p1_union_equal": True,
            "p2_disjoint_a": True,
            "p2_disjoint_b": True,
            "p3_n_complete_a": 2,
            "p3_n_complete_b": -1,
            "c4_pass_b": True,
            "c4_pass_a": True,
            "has_cross_lineage": False,
            "status": "primary",
            "status_a": "primary",
            "status_b": "primary",
            "class_a": "singleton",
            "class_b": "singleton",
            "n_batches_a": 2,
            "n_batches_b": 2,
            "n_obs_large": 2,
            "n_eligible_a": 2,
            "n_eligible_b": 2,
        },
    ]

    result = census_summary(rows, pair="cole_large")
    summary = result.iloc[0]

    assert int(summary["n_atomic_a"]) == 28
    assert summary["n_atomic_b"] != summary["n_atomic_b"]
    assert summary["n_c3_b_ge2"] != summary["n_c3_b_ge2"]
    assert int(summary["n_large_support_a"]) == 2
    assert int(summary["n_large_support_b"]) == 1


def test_cole_large_windows_use_cole_stage_when_large_stage_is_blank() -> None:
    """Build Cole–Large windows from Cole stages because Large has no stage label (T6)."""
    unit = Unit(
        "U0001", frozenset({"A"}), frozenset({frozenset({"A"})}), frozenset({frozenset({"A"})})
    )
    cole = _obs(
        [
            {
                "obs_id": "c1",
                "embryo_id": "e1",
                "batch": "b1",
                "stage_nominal": "28",
                "label_raw": "A",
                "label_set": "A",
                "cells_per_library": 1,
            },
            {
                "obs_id": "c2",
                "embryo_id": "e2",
                "batch": "b2",
                "stage_nominal": "51",
                "label_raw": "A",
                "label_set": "A",
                "cells_per_library": 1,
            },
        ],
        "cole",
    )
    large = _obs(
        [
            {
                "obs_id": "l1",
                "embryo_id": "e1",
                "batch": "b1",
                "stage_nominal": "",
                "label_raw": "A",
                "label_set": "A",
                "cells_per_library": 1,
                "large_time": 10.0,
            }
        ],
        "large",
    )

    windows = unit_windows([unit], cole, large, "cole", "large")

    assert [(item.stage_a, item.stage_b, item.layer) for item in windows] == [
        ("28", "", "primary"),
        ("51", "", "primary"),
    ]


def test_separability_requires_singleton_labels() -> None:
    """Check D12 singleton, one-member separation, and unseparable classes."""
    assert separability([frozenset({"A"})], _obs([], "cole"), _obs([], "tintori")) == "singleton"
    labels = [frozenset({"A", "B"})]
    cole = _obs(
        [
            {
                "obs_id": "c",
                "embryo_id": "e",
                "batch": "b",
                "stage_nominal": "28",
                "label_raw": "A",
                "label_set": "A",
                "cells_per_library": 1,
            },
            {
                "obs_id": "c_multi",
                "embryo_id": "e_multi",
                "batch": "b_multi",
                "stage_nominal": "28",
                "label_raw": "A/B",
                "label_set": "A|B",
                "cells_per_library": 2,
            },
        ],
        "cole",
    )
    assert separability(labels, cole, _obs([], "tintori")) == "unseparable"
    cole.loc[len(cole)] = {
        "obs_id": "c2",
        "embryo_id": "e2",
        "batch": "b2",
        "stage_nominal": "28",
        "label_raw": "B",
        "label_set": "B",
        "cells_per_library": 1,
        "dataset": "cole",
        "label_kind": "lineage",
        "large_time": np.nan,
    }
    assert separability(labels, cole, _obs([], "tintori")) == "separable"


def test_window_status_prioritizes_fail_c4_over_batch_support() -> None:
    """Check D11 status precedence when condition 4 and Large support both fail."""
    unit = Unit(
        "U0001", frozenset({"A"}), frozenset({frozenset({"A"})}), frozenset({frozenset({"A"})})
    )
    window = UnitWindow(unit, "28", "", "primary")
    row = {
        "has_cross_lineage": False,
        "p1_union_equal": True,
        "p2_disjoint_a": True,
        "p2_disjoint_b": True,
        "p3_n_complete_a": 2,
        "p3_n_complete_b": -1,
        "c4_pass": False,
        "n_batches": 1,
        "class": "singleton",
    }

    assert window_status(window, row) == "fail_c4"


def test_window_status_covers_every_fixed_status_line() -> None:
    """Check D11's complete status precedence table, including germline exclusion."""
    base = {
        "has_cross_lineage": False,
        "p1_union_equal": True,
        "p2_disjoint_a": True,
        "p2_disjoint_b": True,
        "p3_n_complete_a": 2,
        "p3_n_complete_b": -1,
        "c4_pass": True,
        "n_batches": 2,
        "class": "singleton",
    }
    unit = Unit(
        "U0001", frozenset({"A"}), frozenset({frozenset({"A"})}), frozenset({frozenset({"A"})})
    )
    window = UnitWindow(unit, "28", "", "primary")
    cases = [
        (UnitWindow(unit, "16-cell", "15", "bracket"), base, "bracket"),
        (window, {**base, "has_cross_lineage": True}, "excluded_cross_lineage"),
        (
            UnitWindow(
                Unit("U0002", frozenset({"Z2"}), frozenset(), frozenset()), "28", "", "primary"
            ),
            base,
            "excluded_germline",
        ),
        (window, {**base, "p1_union_equal": False}, "fail_c1"),
        (window, {**base, "p2_disjoint_b": False}, "fail_c2"),
        (window, {**base, "p3_n_complete_a": 1}, "insufficient_embryos"),
        (window, {**base, "c4_pass": False}, "fail_c4"),
        (window, {**base, "n_batches": 1}, "insufficient_batches"),
        (window, {**base, "class": "unseparable"}, "sensitivity_only"),
        (window, {**base, "class": "separable"}, "pending_bias_bound"),
        (window, base, "primary"),
    ]

    assert [window_status(item, row) for item, row, _ in cases] == [
        expected for _, _, expected in cases
    ]


def test_invalid_large_times_fail_both_rules() -> None:
    """Check D14 that NaN, zero, and negative Large times are sentinel exclusions."""
    unit = Unit(
        "U0001",
        frozenset({"A"}),
        frozenset({frozenset({"A"})}),
        frozenset({frozenset({"A"})}),
    )
    window = UnitWindow(unit, "28", "", "primary")
    obs = _obs(
        [
            {
                "obs_id": "nan",
                "embryo_id": "e1",
                "batch": "b1",
                "stage_nominal": "",
                "label_raw": "A",
                "label_set": "A",
                "large_time": np.nan,
            },
            {
                "obs_id": "zero",
                "embryo_id": "e2",
                "batch": "b2",
                "stage_nominal": "",
                "label_raw": "A",
                "label_set": "A",
                "large_time": 0.0,
            },
            {
                "obs_id": "negative",
                "embryo_id": "e3",
                "batch": "b3",
                "stage_nominal": "",
                "label_raw": "A",
                "label_set": "A",
                "large_time": -1.0,
            },
        ],
        "large",
    )
    cole = _intervals([])
    large = _intervals([])

    for rule in ("a", "b"):
        result = large_eligibility(window, obs, cole, large, rule=rule)
        assert result["eligible"].tolist() == [False, False, False]
        assert result["reason"].tolist() == ["no_valid_time"] * 3


def test_germline_window_is_excluded_after_intervals_are_available() -> None:
    """Check D23 that Z2/Z3 exclusion is status-only and does not erase intervals."""
    unit = Unit(
        "U0001",
        frozenset({"Z2"}),
        frozenset({frozenset({"Z2"})}),
        frozenset({frozenset({"Z2"})}),
    )
    window = UnitWindow(unit, "102", "", "primary")
    row = {
        "has_cross_lineage": False,
        "p1_union_equal": True,
        "p2_disjoint_a": True,
        "p2_disjoint_b": True,
        "p3_n_complete_a": 2,
        "p3_n_complete_b": -1,
        "c4_pass_a": True,
        "c4_pass_b": True,
        "n_batches_a": 2,
        "n_batches_b": 2,
        "class_a": "singleton",
        "class_b": "singleton",
    }

    assert window_status(window, row, rule="a") == "excluded_germline"
    assert window_status(window, row, rule="b") == "excluded_germline"


def test_bracket_table_uses_parent_and_children_without_grandchildren() -> None:
    """Check D13 bracket lookup for same-cell, mother, child, and missing-ancestor cases."""
    times = pd.DataFrame(
        {
            "parent": ["", "P0", "P0", "AB", "AB", "P0", "XY", "XYa"],
            "birth": [np.nan, 1.0, 1.0, 2.0, 2.0, 1.0, 2.0, 3.0],
            "division": [1.0, 2.0, 2.0, 3.0, 3.0, 2.0, 3.0, 4.0],
        },
        index=pd.Index(["P0", "AB", "CD", "ABa", "ABp", "XY", "XYa", "XYaa"], name="name"),
    )
    tintori = _obs(
        [
            {
                "obs_id": "t",
                "embryo_id": "te",
                "batch": "tb",
                "stage_nominal": "16-cell",
                "label_raw": "ABa",
                "label_set": "ABa",
                "cells_per_library": 1,
            },
            {
                "obs_id": "t_missing_child",
                "embryo_id": "te2",
                "batch": "tb2",
                "stage_nominal": "16-cell",
                "label_raw": "XY",
                "label_set": "XY",
                "cells_per_library": 1,
            },
        ],
        "tintori",
    )
    cole = _obs(
        [
            {
                "obs_id": "c15",
                "embryo_id": "e15",
                "batch": "b",
                "stage_nominal": "15",
                "label_raw": "AB",
                "label_set": "AB",
                "cells_per_library": 1,
            },
            {
                "obs_id": "c28",
                "embryo_id": "e28",
                "batch": "b",
                "stage_nominal": "28",
                "label_raw": "ABa",
                "label_set": "ABa",
                "cells_per_library": 1,
            },
            {
                "obs_id": "c28_grandchild",
                "embryo_id": "e28_grandchild",
                "batch": "b",
                "stage_nominal": "28",
                "label_raw": "XYaa",
                "label_set": "XYaa",
                "cells_per_library": 1,
            },
        ],
        "cole",
    )

    result = bracket_table(tintori, cole, times)

    assert result.loc[result["cell"] == "ABa", "earlier"].item() == "AB"
    assert result.loc[result["cell"] == "ABa", "later"].item() == "ABa"
    assert result.loc[result["cell"] == "XY", "later"].item() == ""


def test_bracket_table_separates_coverage_from_completeness() -> None:
    """Check D13's cover-versus-complete bracket counts."""
    times = pd.DataFrame(
        {
            "parent": ["", "P0", "P0", "P0"],
            "birth": [np.nan, 1.0, 1.0, 1.0],
            "division": [1.0, 2.0, 2.0, 2.0],
        },
        index=pd.Index(["P0", "X", "Y", "Z"], name="name"),
    )
    tintori = _obs(
        [
            {
                "obs_id": "t",
                "embryo_id": "te",
                "batch": "tb",
                "stage_nominal": "16-cell",
                "label_raw": "X",
                "label_set": "X",
                "cells_per_library": 1,
            }
        ],
        "tintori",
    )
    cole = _obs(
        [
            {
                "obs_id": "c15_alone",
                "embryo_id": "e_alone",
                "batch": "b",
                "stage_nominal": "15",
                "label_raw": "X",
                "label_set": "X",
                "cells_per_library": 1,
            },
            {
                "obs_id": "c15_larger",
                "embryo_id": "e_larger",
                "batch": "b",
                "stage_nominal": "15",
                "label_raw": "X/Y",
                "label_set": "X|Y",
                "cells_per_library": 2,
            },
            {
                "obs_id": "c15_duplicate_1",
                "embryo_id": "e_duplicate",
                "batch": "b",
                "stage_nominal": "15",
                "label_raw": "X",
                "label_set": "X",
                "cells_per_library": 1,
            },
            {
                "obs_id": "c15_duplicate_2",
                "embryo_id": "e_duplicate",
                "batch": "b",
                "stage_nominal": "15",
                "label_raw": "X",
                "label_set": "X",
                "cells_per_library": 1,
            },
            {
                "obs_id": "c28",
                "embryo_id": "e28",
                "batch": "b",
                "stage_nominal": "28",
                "label_raw": "X",
                "label_set": "X",
                "cells_per_library": 1,
            },
        ],
        "cole",
    )

    result = bracket_table(tintori, cole, times)
    row = result.loc[result["cell"] == "X"].iloc[0]

    assert int(row["n_cover_cole15"]) == 3
    assert int(row["n_complete_cole15"]) == 1


def test_rule_specific_status_uses_its_own_separability_class() -> None:
    """Keep the (a) and (b) status classes independent in the sensitivity table (T7)."""
    unit = Unit("U0001", frozenset({"A", "B"}), frozenset(), frozenset())
    window = UnitWindow(unit, "28", "", "primary")
    row = {
        "has_cross_lineage": False,
        "p1_union_equal": True,
        "p2_disjoint_a": True,
        "p2_disjoint_b": True,
        "p3_n_complete_a": 2,
        "p3_n_complete_b": -1,
        "c4_pass_a": True,
        "c4_pass_b": True,
        "n_batches_a": 2,
        "n_batches_b": 2,
        "class_a": "unseparable",
        "class_b": "singleton",
    }

    assert window_status(window, row, rule="a") == "sensitivity_only"
    assert window_status(window, row, rule="b") == "primary"
