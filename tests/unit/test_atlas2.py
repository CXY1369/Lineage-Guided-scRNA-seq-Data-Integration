"""Exercise the step-2 pure functions on hand-built synthetic fixtures."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lgi import atlas2
from lgi.anchors import OBS_COLUMNS_READ, observations
from lgi.b1 import _shrink, decile_priors, fit_b1, fit_b1g
from lgi.errors import DataContractError
from lgi.tables import write_tsv
from scripts.phase1_d7 import _late_gene_rules, _observed_segment, _read

# --- ontology

ONTOLOGY_ROWS = [
    # name, parent, clade, generation_within_clade
    ("P0", "", "", ""),
    ("AB", "P0", "AB", "0"),
    ("P1", "P0", "", ""),
    ("ABa", "AB", "AB", "1"),
    ("ABp", "AB", "AB", "1"),
    ("EMS", "P1", "", "2"),
    ("P2", "P1", "", ""),
    ("ABal", "ABa", "AB", "2"),
    ("ABar", "ABa", "AB", "2"),
    ("ABpl", "ABp", "AB", "2"),
    ("ABpr", "ABp", "AB", "2"),
    ("MS", "EMS", "MS", "0"),
    ("E", "EMS", "E", "0"),
    ("C", "P2", "C", "0"),
    ("P3", "P2", "", ""),
    ("ABala", "ABal", "AB", "3"),
    ("ABalp", "ABal", "AB", "3"),
    ("ABara", "ABar", "AB", "3"),
    ("ABarp", "ABar", "AB", "3"),
    ("ABpla", "ABpl", "AB", "3"),
    ("MSa", "MS", "MS", "1"),
    ("MSp", "MS", "MS", "1"),
    ("Ea", "E", "E", "1"),
    ("Ep", "E", "E", "1"),
    ("Ca", "C", "C", "1"),
    ("Cp", "C", "C", "1"),
    ("D", "P3", "D", "0"),
    ("P4", "P3", "", ""),
    ("ABplaa", "ABpla", "AB", "4"),
    ("Z2", "P4", "Z2/Z3", "0"),
    ("Z3", "P4", "Z2/Z3", "0"),
    ("Orphan", "", "Q", "0"),
    ("Da", "P3", "C", "1"),
]


def _ontology() -> pd.DataFrame:
    return pd.DataFrame(
        ONTOLOGY_ROWS, columns=["name", "parent", "clade", "generation_within_clade"]
    )


def _parents() -> dict[str, str]:
    return {name: parent for name, parent, _, _ in ONTOLOGY_ROWS}


@pytest.mark.parametrize(
    ("label", "founder", "depth"),
    [("P0", "P0", 0), ("P2", "P2", 2), ("EMS", "EMS", 2), ("MSa", "MS", 4), ("Z2|Z3", "Z2/Z3", 5)],
)
def test_lineage_columns(label: str, founder: str, depth: int) -> None:
    """Founder falls back to the member name on an empty clade; depth counts parent steps."""
    assert atlas2.lineage_columns(label, _ontology()) == (founder, depth)


@pytest.mark.parametrize(
    ("label", "message"),
    [
        ("Ea|MSa", "spans founders"),
        ("MS|MSa", "spans depths"),
        ("Nope", "not in ontology"),
        ("Orphan", "does not reach P0"),
    ],
)
def test_lineage_columns_raise(label: str, message: str) -> None:
    """Members must share founder and depth, exist, and descend from P0."""
    with pytest.raises(DataContractError, match=message):
        atlas2.lineage_columns(label, _ontology())


# --- selection and nodes

OBS_COLUMNS = [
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
SELECTED_ROWS = [
    # obs_id, dataset, embryo_id, stage_nominal, label_set, cells_per_library
    ("o01", "cole", "e1", "15", "ABal", 1),
    ("o02", "cole", "e2", "15", "ABal", 1),
    ("o03", "cole", "e2", "15", "ABal", 1),
    ("o04", "cole", "e3", "102", "ABal", 1),
    ("o05", "cole", "e4", "51", "ABala|ABalp", 1),
    ("o06", "cole", "e5", "51", "ABala|ABalp", 1),
    ("o07", "cole", "e5", "51", "ABala|ABalp", 1),
    ("o08", "cole", "e6", "15", "E", 1),
    ("o09", "cole", "e7", "15", "E", 1),
    ("o10", "cole", "e8", "15", "E", 1),
    ("o11", "cole", "e9", "102", "Z2|Z3", 1),
    ("o12", "cole", "e9", "102", "Z2|Z3", 1),
    ("o13", "cole", "e10", "51", "Ca|Cp", 1),
    ("o14", "cole", "e11", "15", "ABal", 1),
    ("t01", "tintori", "te1", "1-cell", "P0", 1),
    ("t02", "tintori", "te2", "16-cell", "ABala|ABalp|ABara|ABarp", 2),
    ("t03", "tintori", "te2", "16-cell", "ABala|ABalp|ABara|ABarp", 2),
    ("t04", "tintori", "te3", "16-cell", "ABala|ABalp|ABara|ABarp", 2),
]
WINDOWS = pd.DataFrame(
    [
        ("cole", "15", 60.5, 81.5),
        ("cole", "51", 105.5, 137.5),
        ("cole", "102", 154.5, 176.5),
        ("tintori", "1-cell", -np.inf, 30.5),
        ("tintori", "16-cell", 69.5, 93.5),
    ],
    columns=["dataset", "stage", "lo", "hi"],
)


def _selected(rows: list[tuple] = SELECTED_ROWS) -> pd.DataFrame:
    return pd.DataFrame(
        [(o, d, e, "b", s, lab, lab, "lineage", c, np.nan) for o, d, e, s, lab, c in rows],
        columns=OBS_COLUMNS,
    )


def test_select_libraries_statuses() -> None:
    """Rows observations() did not return are not_candidate; the rest are selected."""
    source = pd.DataFrame(
        {"dataset": ["cole"] * 3, "label_kind": ["lineage"] * 3, "cells_per_library": [1] * 3},
        index=pd.Index(["o02", "o01", "x9"], name="obs_id"),
    )
    candidates = _selected([SELECTED_ROWS[0], SELECTED_ROWS[1]])
    out = atlas2.select_libraries(source, candidates)
    assert out.to_dict("list") == {
        "obs_id": ["o01", "o02", "x9"],
        "dataset": ["cole", "cole", "cole"],
        "status": ["selected", "selected", "not_candidate"],
    }


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("embryo_id", "", "empty embryo_id"),
        ("stage_nominal", "", "empty stage_nominal"),
        ("label_set", "", "empty label_set"),
        ("label_set", "ABar|ABal", "not canonical"),
        ("cells_per_library", 0, "not positive"),
    ],
)
def test_select_libraries_raise(column: str, value: object, message: str) -> None:
    """Selected rows need an embryo, a stage, a canonical label set and a positive count."""
    source = pd.DataFrame(
        {"dataset": ["cole"], "cells_per_library": [1]}, index=pd.Index(["o01"], name="obs_id")
    )
    candidates = _selected([SELECTED_ROWS[0]])
    candidates[column] = [value]
    with pytest.raises(DataContractError, match=message):
        atlas2.select_libraries(source, candidates)


def test_select_libraries_unique_ids() -> None:
    """A repeated obs_id raises."""
    source = pd.DataFrame(
        {"dataset": ["cole"] * 2, "cells_per_library": [1] * 2}, index=pd.Index(["o01", "o01"])
    )
    with pytest.raises(DataContractError, match="not unique"):
        atlas2.select_libraries(source, _selected([SELECTED_ROWS[0]]))


def _raw_obs(count: object) -> pd.DataFrame:
    """One Cole AnnData obs row with the given raw cells_per_library, as the h5ad gives it."""
    row = {
        "dataset": "cole",
        "embryo_id": "e1",
        "batch": "b",
        "stage_nominal": "15",
        "label_raw": "ABal",
        "label_set": "ABal",
        "label_kind": "lineage",
        "cells_per_library": count,
        "qc_pass": True,
    }
    return pd.DataFrame([row], index=pd.Index(["o01"]))[list(OBS_COLUMNS_READ)]


@pytest.mark.parametrize("count", [1.5, True], ids=["fraction", "bool"])
def test_select_libraries_checks_the_raw_count(count: object) -> None:
    """observations() casts the count to int64, so the raw value must be checked (spec line 233)."""
    obs = _raw_obs(count)
    candidates = observations(obs)
    assert candidates["cells_per_library"].tolist() == [1]  # the cast hides the bad value
    with pytest.raises(DataContractError, match="source cells_per_library is not positive"):
        atlas2.select_libraries(obs, candidates)


@pytest.mark.parametrize(
    "count",
    [1.5, True, np.True_, "1", np.nan, np.inf, 0, -2, 0.0, None],
    ids=[
        "fraction",
        "bool",
        "np-bool",
        "text",
        "nan",
        "inf",
        "zero",
        "negative",
        "zero-float",
        "none",
    ],
)
def test_select_libraries_raw_count_raises(count: object) -> None:
    """A raw count that is not a positive integer raises, whatever the candidate frame holds."""
    source = pd.DataFrame(
        {"dataset": ["cole"], "cells_per_library": pd.Series([count], index=["o01"], dtype=object)},
        index=pd.Index(["o01"]),
    )
    assert source.at["o01", "cells_per_library"] is count  # the raw value, unconverted
    with pytest.raises(DataContractError, match="source cells_per_library is not positive"):
        atlas2.select_libraries(source, _selected([SELECTED_ROWS[0]]))


@pytest.mark.parametrize(
    "count",
    [1, 2, np.int64(2), 2.0, np.float32(2.0), 3],
    ids=["one", "two", "int64", "float", "float32", "three"],
)
def test_select_libraries_raw_count_passes(count: object) -> None:
    """Integral raw counts of 1 or more pass (3 is left to own_node_table); the files hold 1, 2."""
    source = pd.DataFrame(
        {"dataset": ["cole"], "cells_per_library": pd.Series([count], index=["o01"], dtype=object)},
        index=pd.Index(["o01"]),
    )
    assert source.at["o01", "cells_per_library"] is count  # the raw value, unconverted
    out = atlas2.select_libraries(source, _selected([SELECTED_ROWS[0]]))
    assert out["status"].tolist() == ["selected"]


def test_select_libraries_raw_count_by_id() -> None:
    """Each candidate's own raw count is checked; a non-candidate's bad count is not (spec 227)."""
    rows = [SELECTED_ROWS[0], ("o02", "cole", "e2", "15", "ABal", 1)]
    for counts, raises in (([1, 1.5], True), ([1.5, 1], True), ([1, 1], False)):
        source = pd.DataFrame(
            {"dataset": ["cole"] * 2, "cells_per_library": pd.Series(counts, index=["o01", "o02"])},
            index=pd.Index(["o01", "o02"]),
        )
        if raises:
            with pytest.raises(DataContractError, match="source cells_per_library"):
                atlas2.select_libraries(source, _selected(rows))
        else:
            assert atlas2.select_libraries(source, _selected(rows))["status"].tolist() == [
                "selected",
                "selected",
            ]
    source = pd.DataFrame(
        {"dataset": ["cole"] * 2, "cells_per_library": pd.Series([1, 1.5], index=["o01", "o02"])},
        index=pd.Index(["o01", "o02"]),
    )
    out = atlas2.select_libraries(source, _selected(rows[:1]))  # o02 is not a candidate
    assert out["status"].tolist() == ["selected", "not_candidate"]


def test_select_libraries_source_contract() -> None:
    """The source must hold the raw count column, and every candidate must be a source row."""
    with pytest.raises(DataContractError, match="no cells_per_library"):
        atlas2.select_libraries(
            pd.DataFrame({"dataset": ["cole"]}, index=pd.Index(["o01"])),
            _selected([SELECTED_ROWS[0]]),
        )
    with pytest.raises(DataContractError, match="is not a source observation"):
        atlas2.select_libraries(
            pd.DataFrame({"dataset": ["cole"], "cells_per_library": [1]}, index=pd.Index(["o02"])),
            _selected([SELECTED_ROWS[0]]),
        )


EXPECTED_NODES = [
    # node_id, dataset, label_set, stage, founder, depth, b1g_group, library_kind,
    # window_lo, window_hi, n_libraries, n_embryos, exact, under, over, tier
    ("C0001", "cole", "ABal", "15", "AB", 3, "AB", "single", 60.5, 81.5, 4, 3, 2, 0, 1, "B"),
    ("C0002", "cole", "ABal", "102", "AB", 3, "AB", "single", 154.5, 176.5, 1, 1, 1, 0, 0, "C"),
    (
        "C0003",
        "cole",
        "ABala|ABalp",
        "51",
        "AB",
        4,
        "AB",
        "single",
        105.5,
        137.5,
        3,
        2,
        1,
        1,
        0,
        "C",
    ),
    ("C0004", "cole", "Ca|Cp", "51", "C", 4, "C", "single", 105.5, 137.5, 1, 1, 0, 1, 0, "none"),
    ("C0005", "cole", "E", "15", "E", 3, "E", "single", 60.5, 81.5, 3, 3, 3, 0, 0, "A"),
    ("C0006", "cole", "Z2|Z3", "102", "Z2/Z3", 5, "P4", "single", 154.5, 176.5, 2, 1, 1, 0, 0, "C"),
    (
        "T0001",
        "tintori",
        "ABala|ABalp|ABara|ABarp",
        "16-cell",
        "AB",
        4,
        "AB",
        "pooled_pair",
        69.5,
        93.5,
        3,
        2,
        1,
        1,
        0,
        "C",
    ),
    (
        "T0002",
        "tintori",
        "P0",
        "1-cell",
        "P0",
        0,
        "pre",
        "single",
        -np.inf,
        30.5,
        1,
        1,
        1,
        0,
        0,
        "C",
    ),
]
EXPECTED_REPLICATES = [
    ("CR00001", "C0001", "e1", 1, 1, "exact"),
    ("CR00002", "C0001", "e11", 1, 1, "exact"),
    ("CR00003", "C0001", "e2", 2, 2, "over"),
    ("CR00004", "C0002", "e3", 1, 1, "exact"),
    ("CR00005", "C0003", "e4", 1, 1, "under"),
    ("CR00006", "C0003", "e5", 2, 2, "exact"),
    ("CR00007", "C0004", "e10", 1, 1, "under"),
    ("CR00008", "C0005", "e6", 1, 1, "exact"),
    ("CR00009", "C0005", "e7", 1, 1, "exact"),
    ("CR00010", "C0005", "e8", 1, 1, "exact"),
    ("CR00011", "C0006", "e9", 2, 2, "exact"),
    ("TR00001", "T0001", "te2", 2, 4, "exact"),
    ("TR00002", "T0001", "te3", 1, 2, "under"),
    ("TR00003", "T0002", "te1", 1, 1, "exact"),
]


def test_own_node_table() -> None:
    """Node order (dataset, label text, stage key), ids, coverage, tiers and assignments."""
    nodes, replicates, assignments = atlas2.own_node_table(_selected(), _ontology(), WINDOWS)
    assert list(nodes.columns) == list(atlas2.NODE_COLUMNS)
    assert [tuple(r) for r in nodes.itertuples(index=False)] == EXPECTED_NODES
    assert [tuple(r) for r in replicates.itertuples(index=False)] == EXPECTED_REPLICATES
    expected = {o: (d, n) for o, d, *_ in SELECTED_ROWS for n in [None]}
    assert assignments["obs_id"].tolist() == sorted(expected, key=lambda o: (expected[o][0], o))
    by_obs = assignments.set_index("obs_id")
    assert by_obs.loc["o03", ["node_id", "replicate_id"]].tolist() == ["C0001", "CR00003"]
    assert by_obs.loc["o14", ["node_id", "replicate_id"]].tolist() == ["C0001", "CR00002"]
    assert by_obs.loc["t03", ["node_id", "replicate_id"]].tolist() == ["T0001", "TR00001"]
    assert by_obs.loc["t01", ["node_id", "replicate_id"]].tolist() == ["T0002", "TR00003"]


@pytest.mark.parametrize(
    ("rows", "windows", "message"),
    [
        (
            [*SELECTED_ROWS[:2], ("o99", "cole", "e1", "15", "ABal", 2)],
            WINDOWS,
            "mixes library kinds",
        ),
        ([("o99", "cole", "e1", "15", "ABal", 3)], WINDOWS, "mixes library kinds"),
        ([("o99", "cole", "e1", "8", "ABal", 1)], WINDOWS, "no stage window"),
        ([("o99", "cole", "e1", "51", "Ca|Da", 1)], WINDOWS, "founder groups"),
    ],
    ids=["mixed-kind", "three-cells", "no-window", "founder-group"],
)
def test_own_node_table_raises(rows: list[tuple], windows: pd.DataFrame, message: str) -> None:
    """A node is all 1 or all 2 cells per library, has a window and one founder group."""
    with pytest.raises(DataContractError, match=message):
        atlas2.own_node_table(_selected(rows), _ontology(), windows)


@pytest.mark.parametrize(
    ("cells_sum", "n_members", "expected"),
    [(1, 1, "exact"), (1, 2, "under"), (3, 2, "over"), (4, 4, "exact")],
)
def test_coverage(cells_sum: int, n_members: int, expected: str) -> None:
    """Exact means c == |L|; a pooled embryo of 2 tubes x 2 cells covers a 4-member set."""
    assert atlas2.coverage(cells_sum, n_members) == expected


def test_replicate_value_weights_by_cells() -> None:
    """The replicate value is sum(c * y) / sum(c), not the unweighted mean."""
    y = np.array([[1.0, 2.0], [4.0, 8.0]])
    np.testing.assert_array_equal(atlas2.replicate_value(y, np.array([1, 2])), [3.0, 6.0])


def test_own_node_values() -> None:
    """Main and SE over exact embryos only; all_embryos over every embryo."""
    main, se, every = atlas2.own_node_values(
        np.array([[1.0], [3.0], [10.0]]), np.array(["exact", "exact", "under"])
    )
    assert main.tolist() == [2.0] and se.tolist() == [1.0]
    assert every[0] == pytest.approx(14.0 / 3.0, abs=1e-12)
    main, se, _ = atlas2.own_node_values(np.array([[1.0]]), np.array(["exact"]))
    assert main.tolist() == [1.0] and np.isnan(se).all()
    main, se, _ = atlas2.own_node_values(np.array([[2.5], [2.5]]), np.array(["exact", "exact"]))
    assert se.tolist() == [0.0]
    main, se, every = atlas2.own_node_values(np.array([[1.0], [3.0]]), np.array(["under", "over"]))
    assert np.isnan(main).all() and np.isnan(se).all() and every.tolist() == [2.0]
    main, se, every = atlas2.own_node_values(np.array([[1.0], [5.0]]), np.array(["under", "under"]))
    assert np.isnan(main).all() and np.isnan(se).all() and every.tolist() == [3.0]


# --- windows


def _libraries(rows: list[tuple]) -> pd.DataFrame:
    """Rows: obs_id, node_id, label_set, stage_nominal, embryo_id."""
    return pd.DataFrame(
        rows, columns=["obs_id", "node_id", "label_set", "stage_nominal", "embryo_id"]
    )


def _anchor_frame(rows: list[tuple]) -> pd.DataFrame:
    """Rows: segment, unit_id, stage_a, stage_b, flagged (text, as read from the TSV)."""
    return pd.DataFrame(
        [
            {
                "segment": seg,
                "unit_id": unit,
                "stage_a": sa,
                "stage_b": sb,
                "in_tc_primary": "true" if seg == "tc" and flagged else "false",
                "in_cl_candidate": "true" if seg == "cl" and flagged else "false",
            }
            for seg, unit, sa, sb, flagged in rows
        ]
    )


def _unitwin_frame(rows: list[tuple]) -> pd.DataFrame:
    """Rows: unit_id, stage_a, stage_b, cells, p3_complete_embryos_a, p3_complete_embryos_b."""
    return pd.DataFrame(
        rows,
        columns=[
            "unit_id",
            "stage_a",
            "stage_b",
            "cells",
            "p3_complete_embryos_a",
            "p3_complete_embryos_b",
        ],
    )


def test_window_membership() -> None:
    """Member subset at the window's stage; fitted only from the window's complete embryos."""
    anchors = _anchor_frame([("cl", "U1", "4", "", True), ("cl", "U2", "4", "", False)])
    unitwin = _unitwin_frame(
        [("U1", "4", "", "ABa|ABp", "e1", ""), ("U2", "4", "", "ABa|ABp", "e9", "")]
    )
    libraries = _libraries(
        [
            ("L1", "N", "ABa", "4", "e1"),
            ("L2", "N", "ABa", "8", "e1"),
            ("L3", "N", "ABa", "4", "e9"),
            ("L4", "N", "ABal", "4", "e1"),
            ("L5", "N", "ABa|ABp", "4", "e1"),
        ]
    )
    out = atlas2.window_membership(libraries, unitwin, anchors, "cl", "a")
    assert out["obs_id"].tolist() == ["L1", "L2", "L3", "L4", "L5"]
    assert out["in_window"].tolist() == [True, False, True, False, True]
    assert out["fitted"].tolist() == [True, False, False, False, True]


def test_window_membership_compares_ids_as_text() -> None:
    """Integer stage and embryo ids in the library frame match the windows' text ids."""
    anchors = _anchor_frame([("cl", "U1", "4", "", True)])
    unitwin = _unitwin_frame([("U1", "4", "", "ABa|ABp", "1;2", "")])
    libraries = _libraries(
        [("L1", "N", "ABa", 4, 1), ("L2", "N", "ABa", 4, 9), ("L3", "N", "ABa", 4, "01")]
    )
    out = atlas2.window_membership(libraries, unitwin, anchors, "cl", "a")
    assert out["in_window"].tolist() == [True, True, True]
    assert out["fitted"].tolist() == [True, False, False]  # text "01" is not embryo "1"


# --- fit inputs (Phase 1 root)

DONORS = [f"d{i:02d}" for i in range(1, 17)]
CL_GENES = [*DONORS, "ev1", "L1", "L2", "L3", "B1", "O1"]
TC_GENES = [*DONORS, "ev1", "L1", "L2"]
CL_WINDOWS = [
    ("U0001", "15", "", "ABal|ABar", 2, 3, "e1;e2", "b1;b2;b3"),
    ("U0002", "28", "", "ABala|ABalp", 3, 2, "e3;e4;e5", "b4;b5"),
    ("U0003", "28", "", "Ca|Cp", 2, 2, "e6;e7", "b6;b7"),
    ("U0004", "51", "", "MSaa|MSap", 4, 3, "e8;e9;e10;e11", "b8;b9;b10"),
    ("U0005", "51", "", "MSpa|MSpp", 2, 4, "e12;e13", "b11;b12;b13;b14"),
]
CL_OFF_WINDOW = ("U0002", "51", "", "ABalaa|ABalap", 2, 2, "e14;e15", "b15;b16")
TC_WINDOWS = [
    ("U0101", "1-cell", "1", "P0", 3, 2, "t1;t2;t3", "c1;c2"),
    ("U0102", "2-cell", "2", "P1", 2, 3, "t4;t5", "c3;c4;c5"),
    ("U0103", "2-cell", "2", "AB", 2, 2, "t6;t7", "c6;c7"),
    ("U0104", "8-cell", "8", "ABal|ABar", 4, 2, "t8;t9;t10;t11", "c8;c9"),
    ("U0105", "8-cell", "8", "MS", 2, 3, "t12;t13", "c10;c11;c12"),
]
PHASE1_NAMES = (
    "anchor_sets.tsv",
    "gene_groups.tsv",
    "noise_ceiling.tsv",
    "pseudobulk_cl_cole.tsv",
    "pseudobulk_cl_large.tsv",
    "pseudobulk_tc_tintori.tsv",
    "pseudobulk_tc_cole.tsv",
    "unitwin_cole_large.tsv",
    "unitwin_tintori_cole.tsv",
)


def _gene_group_rows(overlap: bool = True) -> list[dict[str, object]]:
    rows = []

    def add(
        wbgene: str,
        in_tc: bool,
        e_tc: bool,
        reason: str,
        g_tc: str,
        g_cl: str,
        no_anchor: bool,
        late: str,
    ) -> None:
        rows.append(
            {
                "wbgene": wbgene,
                "public_name": wbgene,
                "in_tc": in_tc,
                "in_cl": True,
                "expressed_tc": e_tc,
                "expressed_cl": True,
                "hash_u": 0.5,
                "evaluation": g_cl == "evaluation",
                "eval_reason": reason,
                "group_tc": g_tc,
                "group_cl": g_cl,
                "no_tc_primary_anchor": no_anchor,
                "late_tc": late,
            }
        )

    for gene in DONORS:
        add(gene, True, True, "", "estimation", "estimation", False, "false")
    add("ev1", True, True, "held_out", "evaluation", "evaluation", False, "false")
    late = "true" if overlap else "false"
    add("L1", True, True, "", "estimation", "estimation", overlap, late)
    add("L2", True, True, "held_out", "evaluation", "evaluation", overlap, late)
    add("L3", True, False, "", "not_expressed", "estimation", True, "true")
    add("B1", True, False, "", "not_expressed", "estimation", True, "false")
    add("O1", False, False, "", "not_in_universe", "estimation", True, "")
    return rows


def _phase1_root(root: Path, seed: int = 20261216, overlap: bool = True) -> Path:
    """Write the six input kinds that _observed_segment reads, with step 2's edge cases."""
    rng = np.random.default_rng(seed)
    expr, census = root / "expr0c2", root / "census0c1"
    expr.mkdir(parents=True)
    census.mkdir(parents=True)
    pd.DataFrame(_gene_group_rows(overlap)).to_csv(expr / "gene_groups.tsv", sep="\t", index=False)
    anchors, unitwin = [], []
    tables = {name: [] for name in ("cl_cole", "cl_large", "tc_tintori", "tc_cole")}
    base = {gene: rng.uniform(0.5, 3.0) for gene in CL_GENES}
    for segment, windows, names, genes in (
        ("cl", [*CL_WINDOWS, CL_OFF_WINDOW], ("cl_cole", "cl_large"), CL_GENES),
        ("tc", TC_WINDOWS, ("tc_tintori", "tc_cole"), TC_GENES),
    ):
        for index, (unit, sa, sb, cells, n_a, n_b, comp_a, comp_b) in enumerate(windows):
            flagged = (unit, sa) != CL_OFF_WINDOW[:2]
            anchors.append(
                {
                    "segment": segment,
                    "unit_id": unit,
                    "stage_a": sa,
                    "stage_b": sb,
                    "in_tc_primary": segment == "tc",
                    "in_cl_candidate": segment == "cl" and flagged,
                    "in_cl_with_sensitivity": segment == "cl",
                }
            )
            unitwin.append(
                {
                    "segment": segment,
                    "unit_id": unit,
                    "stage_a": sa,
                    "stage_b": sb,
                    "cells": cells,
                    "p3_complete_embryos_a": comp_a,
                    "p3_complete_embryos_b": comp_b,
                }
            )
            for side, (name, n) in enumerate(((names[0], n_a), (names[1], n_b))):
                shift = 0.3 * index + (0.7 if side else 0.0) + (0.0 if flagged else 5.0)
                for r in range(n):
                    row = {
                        "unit_id": unit,
                        "stage_a": sa,
                        "stage_b": sb,
                        "replicate": f"{index + 1}.{r + 1}" if side == 0 else f"r{index}{r}",
                    }
                    for gene in genes:
                        row[gene] = base[gene] * (1.0 + 0.4 * side) + shift + rng.normal(0, 0.2)
                    tables[name].append(row)
    pd.DataFrame(anchors).to_csv(expr / "anchor_sets.tsv", sep="\t", index=False)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(expr / f"pseudobulk_{name}.tsv", sep="\t", index=False)
    frame = pd.DataFrame(unitwin)
    for segment, name in (("cl", "unitwin_cole_large.tsv"), ("tc", "unitwin_tintori_cole.tsv")):
        frame.loc[frame["segment"].eq(segment)].drop(columns="segment").to_csv(
            census / name, sep="\t", index=False
        )
    ceiling = []
    for segment, dataset, anchor_set, genes, sigma in (
        ("cl", "cole", "candidate", CL_GENES, 0.11),
        ("cl", "large", "candidate", CL_GENES, 0.13),
        ("cl", "cole", "with_sensitivity", CL_GENES, 0.29),
        ("cl", "large", "with_sensitivity", CL_GENES, 0.31),
        ("tc", "tintori", "primary", TC_GENES, 0.17),
        ("tc", "cole", "primary", TC_GENES, 0.19),
    ):
        for i, gene in enumerate(genes):
            ceiling.append(
                {
                    "segment": segment,
                    "dataset": dataset,
                    "anchor_set": anchor_set,
                    "wbgene": gene,
                    "sigma": sigma + 0.01 * i,
                    "n_windows": 5,
                    "n_replicates": 2,
                    "sigma_on": "",
                    "n_windows_on": 3,
                    "n_replicates_on": 0,
                }
            )
    pd.DataFrame(ceiling).to_csv(expr / "noise_ceiling.tsv", sep="\t", index=False)
    return root


def _frames(root: Path) -> dict[str, pd.DataFrame]:
    return {name: _read(root, name) for name in PHASE1_NAMES}


def _inputs(frames: dict[str, pd.DataFrame], segment: str) -> dict:
    names = {
        "cl": ("pseudobulk_cl_cole.tsv", "pseudobulk_cl_large.tsv", "unitwin_cole_large.tsv"),
        "tc": ("pseudobulk_tc_tintori.tsv", "pseudobulk_tc_cole.tsv", "unitwin_tintori_cole.tsv"),
    }[segment]
    return atlas2.segment_fit_inputs(
        frames["anchor_sets.tsv"],
        frames["gene_groups.tsv"],
        frames["noise_ceiling.tsv"],
        frames[names[0]],
        frames[names[1]],
        frames[names[2]],
        segment,
    )


@pytest.mark.parametrize("segment", ["cl", "tc"])
def test_segment_fit_inputs_equal_phase1(tmp_path: Path, segment: str) -> None:
    """Genes, x, z, n, sigma, mask and groups equal _observed_segment exactly."""
    root = _phase1_root(tmp_path / "root")
    inputs = _inputs(_frames(root), segment)
    config = _observed_segment(root, segment)
    assert inputs["genes"] == config["genes"]
    np.testing.assert_array_equal(inputs["x"], config["draw"].source_means)
    np.testing.assert_array_equal(inputs["z"], config["draw"].target_means)
    assert inputs["n_s"].tolist() == config["design"]["n_source"]
    assert inputs["n_t"].tolist() == config["design"]["n_target"]
    np.testing.assert_array_equal(inputs["sigma_s"], config["sigma_source"])
    np.testing.assert_array_equal(inputs["sigma_t"], config["sigma_target"])
    np.testing.assert_array_equal(inputs["estimation_mask"], config["estimation_mask"])
    assert inputs["groups"].tolist() == config["design"]["anchors"]["group"].tolist()


def test_segment_fit_inputs_fixture_facts(tmp_path: Path) -> None:
    """The fixture separates the alternatives the fit-input mutants pick."""
    frames = _frames(_phase1_root(tmp_path / "root"))
    cl, tc = _inputs(frames, "cl"), _inputs(frames, "tc")
    assert cl["genes"] == CL_GENES and tc["genes"] == TC_GENES
    assert cl["n_s"].tolist() == [2, 3, 2, 4, 2] and cl["n_t"].tolist() == [3, 2, 2, 3, 4]
    assert tc["groups"].tolist() == ["pre", "pre", "AB", "AB", "MS"]
    assert tc["estimation_mask"][TC_GENES.index("L1")]  # no_tc_primary_anchor, estimation
    assert int(tc["estimation_mask"].sum()) == 17 and int(cl["estimation_mask"].sum()) == 20
    assert cl["sigma_s"][0] == 0.11 and tc["sigma_t"][0] == 0.19


def test_pseudobulk_key_must_be_unique(tmp_path: Path) -> None:
    """A repeated four-part key raises, also with an empty stage_b; stage_b alone separates keys."""
    frames = _frames(_phase1_root(tmp_path / "root"))
    table = frames["pseudobulk_cl_cole.tsv"]
    assert table["stage_b"].eq("").all()
    frames["pseudobulk_cl_cole.tsv"] = pd.concat([table, table.iloc[[0]]], ignore_index=True)
    with pytest.raises(DataContractError, match="key is not unique"):
        _inputs(frames, "cl")
    frames = _frames(tmp_path / "root")
    before = _inputs(frames, "tc")
    table = frames["pseudobulk_tc_tintori.tsv"]
    extra = table.iloc[[0]].copy()
    extra["stage_b"] = "99"
    frames["pseudobulk_tc_tintori.tsv"] = pd.concat([table, extra], ignore_index=True)
    after = _inputs(frames, "tc")
    np.testing.assert_array_equal(after["x"], before["x"])


def _assert_same(left: object, right: object) -> None:
    """Field by field, arrays bit for bit, dicts by key."""
    if isinstance(left, dict):
        assert sorted(left) == sorted(right)
        for key in left:
            _assert_same(left[key], right[key])
    elif hasattr(left, "__dataclass_fields__"):
        for field in fields(left):
            _assert_same(getattr(left, field.name), getattr(right, field.name))
    else:
        np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("segment", ["cl", "tc"])
def test_fit_segment_passes_each_input_once(tmp_path: Path, segment: str) -> None:
    """Both fits equal direct fit_b1 / fit_b1g calls with each array in its own argument.

    The references are computed first, from a copy the wrapper never sees, so a wrapper that
    rewrites its input dict cannot make the references agree with it.
    """
    inputs = _inputs(_frames(_phase1_root(tmp_path / "root")), segment)
    assert not np.array_equal(inputs["n_s"], inputs["n_t"])  # the fixture separates the counts
    assert not np.array_equal(inputs["sigma_s"], inputs["sigma_t"])  # and the two noise levels
    kept = deepcopy(inputs)
    arrays = {key: kept[key] for key in ("x", "z", "sigma_s", "sigma_t", "n_s", "n_t")}
    expected = fit_b1(estimation_mask=kept["estimation_mask"], **arrays)
    expected_g = fit_b1g(groups=kept["groups"], estimation_mask=kept["estimation_mask"], **arrays)
    fit, fit_g = atlas2.fit_segment(inputs)
    _assert_same(fit, expected)
    _assert_same(fit_g, expected_g)


@pytest.mark.parametrize("segment", ["cl", "tc"])
def test_segment_fit_inputs_needs_a_common_gene(tmp_path: Path, segment: str) -> None:
    """No in_<segment> gene in both pseudobulks raises, as Phase 1a does.

    Two ways: no gene in the universe, or universe genes that no target column carries.
    """
    frames = _frames(_phase1_root(tmp_path / "root"))
    no_universe = dict(frames)
    no_universe["gene_groups.tsv"] = frames["gene_groups.tsv"].assign(**{f"in_{segment}": "false"})
    with pytest.raises(DataContractError, match=f"no common {segment} genes"):
        _inputs(no_universe, segment)
    target = {"cl": "pseudobulk_cl_large.tsv", "tc": "pseudobulk_tc_cole.tsv"}[segment]
    no_columns = dict(frames)
    no_columns[target] = frames[target][[*atlas2.PB_KEY]]
    assert _flag_true(frames["gene_groups.tsv"][f"in_{segment}"]).any()
    with pytest.raises(DataContractError, match=f"no common {segment} genes"):
        _inputs(no_columns, segment)


def _flag_true(values: pd.Series) -> pd.Series:
    return values.astype(str).str.lower().eq("true")


# --- fill, corrected, distance


def test_fill_status() -> None:
    """Out of range first, then no exact embryo; counts of exact embryos, not all embryos."""
    cole = pd.DataFrame(
        [("8", 1, 1), ("15", 1, 1), ("102", 1, 1), ("102", 0, 1), ("51", 0, 2), ("51", 2, 2)],
        columns=["stage", "n_exact_embryos", "n_embryos"],
    ).assign(dataset="cole")
    assert atlas2.fill_status(cole, "cl").tolist() == [
        "stage_out_of_range",
        "filled",
        "stage_out_of_range",
        "stage_out_of_range",
        "no_exact_embryo",
        "filled",
    ]
    tintori = pd.DataFrame(
        [("4-cell", 1, 1), ("16-cell", 1, 1)], columns=["stage", "n_exact_embryos", "n_embryos"]
    ).assign(dataset="tintori")
    assert atlas2.fill_status(tintori, "tc").tolist() == ["filled", "stage_out_of_range"]
    with pytest.raises(DataContractError, match="takes cole nodes only"):
        atlas2.fill_status(tintori, "cl")


FIT_GENES = ["g1", "g2", "g3", "g4", "g5"]
MAIN_GENES = ["g1", "g3", "g5"]
VAR_GENES = ["g4", "g2", "g5", "g1", "g3"]


def _small_fits() -> tuple:
    rng = np.random.default_rng(7)
    x = rng.uniform(0.0, 4.0, size=(5, 5))
    z = np.array([0.5, -1.0, 2.0, 0.0, 1.5]) + np.array([0.6, 1.4, 0.9, 2.0, 1.1]) * x
    z = z + rng.normal(0.0, 0.3, size=z.shape)
    groups = np.array(["AB", "AB", "MS", "MS", "C"])
    args = (np.full(5, 0.1), np.full(5, 0.1), np.full(5, 2), np.full(5, 2))
    mask = np.array([True, True, True, True, False])
    return fit_b1(x, z, mask, *args), fit_b1g(x, z, groups, mask, *args)


def test_corrected_values_width_order_and_groups() -> None:
    """Predict on every fit gene (reindexed by WBGene), then take the main genes by WBGene."""
    fb1, fb1g = _small_fits()
    assert sorted(fb1g.group_star) == ["AB", "MS"]
    x_var = np.array(
        [[1.0, 2.0, 3.0, 4.0, 5.0], [0.5, 1.5, 2.5, 3.5, 4.5], [9.0, 8.0, 7.0, 6.0, 5.0]]
    )
    se_var = np.array([[0.1, 0.2, 0.3, 0.4, 0.5], [0.6, 0.7, 0.8, 0.9, 1.0], [np.nan] * 5])
    groups = np.array(["AB", "MS", "C"])
    x_fit = atlas2.reindex_genes(x_var, VAR_GENES, FIT_GENES)
    se_fit = atlas2.reindex_genes(se_var, VAR_GENES, FIT_GENES)
    out = atlas2.corrected_values(fb1, fb1g, x_fit, se_fit, groups, FIT_GENES, MAIN_GENES)
    for i, group in enumerate(groups):
        for k, gene in enumerate(MAIN_GENES):
            j, v = FIT_GENES.index(gene), VAR_GENES.index(gene)
            b1 = (
                fb1.m_s[j]
                + fb1.gamma_star[j]
                + np.exp(fb1.ell_star[j]) * (x_var[i, v] - fb1.m_s[j])
            )
            term = fb1g.group_star[group][j] if group in fb1g.group_star else 0.0
            assert out["b1"][i, k] == pytest.approx(b1, abs=1e-12)
            assert out["b1g"][i, k] == pytest.approx(b1 + term, abs=1e-12)
            se = np.exp(fb1.ell_star[j]) * se_var[i, v]
            if np.isnan(se):
                assert np.isnan(out["se_scaled"][i, k])
            else:
                assert out["se_scaled"][i, k] == pytest.approx(se, abs=1e-12)
    np.testing.assert_array_equal(out["b1g"][2], out["b1"][2])  # C has k = 1: no term
    assert not np.allclose(out["b1g"][0] - out["b1"][0], out["b1g"][1] - out["b1"][1])


def test_reindex_genes_raises_on_a_missing_gene() -> None:
    """A fit gene absent from the source var raises."""
    with pytest.raises(DataContractError, match="not in"):
        atlas2.reindex_genes(np.ones((1, 2)), ["g1", "g2"], ["g1", "g3"])


def test_distance_layer() -> None:
    """Zero exactly inside; signed outside; s_S = 0 uses eps; NaN stays NaN."""
    means = np.array([[1.0, 0.0], [3.0, 0.0]])
    s_s = np.array([0.95, 0.0])
    x = np.array([[0.5, 1.0], [2.0, 0.0], [4.0, np.nan]])
    d = atlas2.distance_layer(means, s_s, x)
    assert d[0, 0] == pytest.approx(-0.5, abs=1e-12)
    assert d[0, 1] == pytest.approx(20.0, abs=1e-12)
    assert d[1, 0] == 0.0 and d[1, 1] == 0.0
    assert d[2, 0] == pytest.approx(1.0, abs=1e-12)
    assert np.isnan(d[2, 1])


# --- support columns

SUPPORT_NODES = pd.DataFrame(
    [
        # node_id, dataset, label_set, stage, founder, b1g_group
        ("C1", "cole", "ABala", "15", "AB", "AB"),
        ("C2", "cole", "ABpl", "28", "AB", "AB"),
        ("C3", "cole", "ABa", "15", "AB", "AB"),
        ("C4", "cole", "Ca", "51", "C", "C"),
        ("C5", "cole", "ABalaa|ABalap", "102", "AB", "AB"),
        ("C6", "cole", "ABal", "8", "AB", "AB"),
        ("C7", "cole", "ABala", "28", "AB", "AB"),
        ("C8", "cole", "E", "15", "E", "E"),
        ("T1", "tintori", "P0", "1-cell", "P0", "pre"),
        ("T2", "tintori", "ABal", "4-cell", "AB", "AB"),
        ("T3", "tintori", "ABal|ABar", "8-cell", "AB", "AB"),
    ],
    columns=["node_id", "dataset", "label_set", "stage", "founder", "b1g_group"],
)
COLE_LIBRARIES = _libraries(
    [
        ("c1", "C1", "ABala", "15", "e1"),
        ("c2", "C1", "ABala", "15", "e5"),
        ("c3", "C2", "ABpl", "28", "e1"),
        ("c4", "C3", "ABa", "15", "e1"),
        ("c5", "C4", "Ca", "51", "e1"),
        ("c6", "C5", "ABalaa|ABalap", "102", "e1"),
        ("c7", "C6", "ABal", "8", "e2"),
        ("c8", "C6", "ABal", "8", "e7"),
        ("c9", "C7", "ABala", "28", "e1"),
        ("c10", "C8", "E", "15", "e1"),
    ]
)
TINTORI_LIBRARIES = _libraries(
    [
        ("t1", "T1", "P0", "1-cell", "te1"),
        ("t2", "T2", "ABal", "4-cell", "te9"),
        ("t3", "T3", "ABal|ABar", "8-cell", "te2"),
    ]
)
SUPPORT_ANCHORS = _anchor_frame(
    [
        ("cl", "U1", "15", "", True),
        ("cl", "U2", "28", "", True),
        ("cl", "U3", "28", "", True),
        ("tc", "U4", "1-cell", "1", True),
        ("tc", "U5", "8-cell", "8", True),
        ("tc", "U6", "2-cell", "2", True),
    ]
)
SUPPORT_UNITWIN = _unitwin_frame(
    [
        ("U1", "15", "", "ABala|ABalp|ABara|ABarp", "e1", ""),
        ("U2", "28", "", "Caa|Cpa", "e1", ""),
        ("U3", "28", "", "ABalaa|ABalap", "e1", ""),
        ("U4", "1-cell", "1", "P0", "te1", "e1"),
        ("U5", "8-cell", "8", "ABal|ABar", "te2", "e2"),
        ("U6", "2-cell", "2", "P1", "te3", "e3"),
    ]
)


def _membership(libraries: pd.DataFrame, segment: str, side: str) -> pd.DataFrame:
    out = atlas2.window_membership(libraries, SUPPORT_UNITWIN, SUPPORT_ANCHORS, segment, side)
    return out.assign(node_id=libraries["node_id"].to_numpy())


def _column(frame: pd.DataFrame, name: str) -> list:
    return [None if pd.isna(v) else v for v in frame[name].tolist()]


def test_support_columns_cl() -> None:
    """The cl columns are on Cole nodes; NA (never false) on Tintori nodes and outside each set."""
    windows = atlas2.segment_windows(SUPPORT_ANCHORS, SUPPORT_UNITWIN, "cl")
    assert windows["group"].tolist() == ["AB", "C", "AB"]
    fit = SimpleNamespace(groups=np.array(["AB", "C", "AB"]), group_star={"AB": np.zeros(1)})
    out = atlas2.support_columns(
        SUPPORT_NODES, {"a": _membership(COLE_LIBRARIES, "cl", "a")}, windows, fit, "cl"
    )
    na3 = [None] * 3
    assert _column(out, "cl_n_window_libraries") == [2, 0, 0, 0, 0, 0, 0, 0, *na3]
    assert _column(out, "cl_n_fitted_libraries") == [1, 0, 0, 0, 0, 0, 0, 0, *na3]
    assert _column(out, "cl_founder_in_fit") == [True] * 7 + [False, *na3]
    assert _column(out, "cl_b1g_term_fitted") == [
        True,
        True,
        True,
        False,
        True,
        True,
        True,
        False,
        *na3,
    ]
    assert _column(out, "cl_ab_subclade_in_fit") == [
        True,
        False,
        False,
        None,
        True,
        True,
        True,
        None,
        *na3,
    ]
    assert _column(out, "cl_stage_without_window") == [
        False,
        False,
        False,
        True,
        None,
        None,
        False,
        False,
        *na3,
    ]
    assert str(out["cl_n_window_libraries"].dtype) == "Int64"
    assert str(out["cl_founder_in_fit"].dtype) == "boolean"


def test_support_columns_tc() -> None:
    """The tc own columns are on Tintori nodes (side a); target columns on Cole nodes (side b)."""
    windows = atlas2.segment_windows(SUPPORT_ANCHORS, SUPPORT_UNITWIN, "tc")
    assert windows["group"].tolist() == ["pre", "AB", "pre"]
    fit = SimpleNamespace(groups=np.array(["pre", "AB", "pre"]), group_star={"pre": np.zeros(1)})
    side_a_of_cole = _membership(COLE_LIBRARIES, "tc", "a")
    assert not side_a_of_cole["in_window"].any()  # side a holds none of the Cole libraries
    membership = {
        "a": _membership(TINTORI_LIBRARIES, "tc", "a"),
        "b": _membership(COLE_LIBRARIES, "tc", "b"),
    }
    out = atlas2.support_columns(SUPPORT_NODES, membership, windows, fit, "tc")
    na8 = [None] * 8
    assert _column(out, "tc_n_window_libraries") == [*na8, 1, 0, 1]
    assert _column(out, "tc_n_fitted_libraries") == [*na8, 1, 0, 1]
    assert _column(out, "tc_founder_in_fit") == [*na8, True, True, True]
    assert _column(out, "tc_b1g_term_fitted") == [*na8, True, False, False]
    assert _column(out, "tc_stage_without_window") == [*na8, False, True, False]
    assert _column(out, "tc_early_excess") == [*na8, True, False, False]
    assert _column(out, "tc_n_target_window_libraries") == [
        0,
        0,
        0,
        0,
        0,
        2,
        0,
        0,
        None,
        None,
        None,
    ]
    assert _column(out, "tc_n_target_fitted_libraries") == [
        0,
        0,
        0,
        0,
        0,
        1,
        0,
        0,
        None,
        None,
        None,
    ]
    assert "cl_ab_subclade_in_fit" not in out


def test_term_fitted_outside_the_fill_range() -> None:
    """A stage-102 Cole node whose group has a term: term true, corrected row out of range."""
    node = SUPPORT_NODES.iloc[[4]].assign(n_exact_embryos=2)
    assert node["stage"].tolist() == ["102"]
    windows = atlas2.segment_windows(SUPPORT_ANCHORS, SUPPORT_UNITWIN, "cl")
    fit = SimpleNamespace(groups=np.array(["AB", "C", "AB"]), group_star={"AB": np.zeros(1)})
    membership = {"a": _membership(COLE_LIBRARIES.iloc[[5]], "cl", "a")}
    out = atlas2.support_columns(node, membership, windows, fit, "cl")
    assert _column(out, "cl_b1g_term_fitted") == [True]
    assert atlas2.fill_status(node, "cl").tolist() == ["stage_out_of_range"]


def test_ab_subclade_above_the_prefix_generation() -> None:
    """ABp is above the four-letter prefixes: false even when an ABpl cell is in a window."""
    nodes = pd.DataFrame(
        [("C1", "cole", "ABp", "15", "AB", "AB"), ("C2", "cole", "ABpl", "15", "AB", "AB")],
        columns=SUPPORT_NODES.columns,
    )
    anchors = _anchor_frame([("cl", "U1", "15", "", True)])
    unitwin = _unitwin_frame([("U1", "15", "", "ABpla|ABplp", "e1", "")])
    windows = atlas2.segment_windows(anchors, unitwin, "cl")
    libraries = _libraries([("c1", "C1", "ABp", "15", "e1"), ("c2", "C2", "ABpl", "15", "e1")])
    membership = atlas2.window_membership(libraries, unitwin, anchors, "cl", "a")
    fit = SimpleNamespace(groups=np.array(["AB"]), group_star={"AB": np.zeros(1)})
    out = atlas2.support_columns(
        nodes, {"a": membership.assign(node_id=libraries["node_id"])}, windows, fit, "cl"
    )
    assert _column(out, "cl_ab_subclade_in_fit") == [False, True]


# --- relations

ROW_COLUMNS = ["source_label_set", "relation", "target_label_set", "generations", "n_witnesses"]


def _large(rows: list[tuple]) -> pd.DataFrame:
    """Rows: node_id, label_set, n_cells, bin_start."""
    return pd.DataFrame(rows, columns=["node_id", "label_set", "n_cells", "bin_start"])


def _rows(
    sources: list[str],
    targets: pd.DataFrame,
    pooled: frozenset[str] | set[str] = frozenset(),
    source: str = "cole",
    target: str = "large",
) -> tuple[list[tuple], pd.DataFrame, pd.DataFrame]:
    table, flags = atlas2.relations(sources, targets, _parents(), source, target, set(pooled))
    assert table["source_dataset"].eq(source).all() and table["target_dataset"].eq(target).all()
    rows = [tuple(r) for r in table[ROW_COLUMNS].itertuples(index=False)]
    return rows, flags.set_index("source_label_set"), table


def test_relations_set_and_one_generation() -> None:
    """Set relations, parent_of / child_of, n_witnesses, target nodes and the modal node."""
    targets = _large(
        [
            ("N0003", "ABal|ABar", 9, 200.0),
            ("N0001", "ABal|ABar", 5, 100.0),
            ("N0002", "ABal|ABar", 9, 150.0),
            ("N0004", "ABar|ABpl", 3, 100.0),
            ("N0005", "ABa", 4, 50.0),
            ("N0006", "ABala|ABara", 2, 250.0),
        ]
    )
    rows, flags, table = _rows(["ABal|ABar", "ABal", "ABal|ABar|ABpl"], targets)
    assert rows == [
        ("ABal", "contained_in", "ABal|ABar", 0, 1),
        ("ABal", "parent_of", "ABala|ABara", 1, 1),
        ("ABal", "child_of", "ABa", 1, 1),
        ("ABal|ABar", "equal", "ABal|ABar", 0, 2),
        ("ABal|ABar", "overlaps", "ABar|ABpl", 0, 1),
        ("ABal|ABar", "parent_of", "ABala|ABara", 1, 2),
        ("ABal|ABar", "child_of", "ABa", 1, 2),
        ("ABal|ABar|ABpl", "contains", "ABal|ABar", 0, 2),
        ("ABal|ABar|ABpl", "contains", "ABar|ABpl", 0, 2),
        ("ABal|ABar|ABpl", "parent_of", "ABala|ABara", 1, 2),
        ("ABal|ABar|ABpl", "child_of", "ABa", 1, 2),
    ]
    equal = table.loc[table["relation"].eq("equal")].iloc[0]
    assert equal["target_nodes"] == "N0001|N0002|N0003"
    assert equal["target_modal_node"] == "N0002"  # 9 cells at 150 and 200: earliest bin
    assert not flags["intermediate"].any() and not flags["no_relation"].any()


def test_relations_intermediate_germline_and_pooled() -> None:
    """parent_of + child_of is intermediate; no row is no_relation; a pooled equality is neither."""
    targets = _large([("N1", "P1", 1, 50.0), ("N2", "MS", 1, 50.0)])
    rows, flags, _ = _rows(["EMS"], targets)
    assert rows == [("EMS", "parent_of", "MS", 1, 1), ("EMS", "child_of", "P1", 1, 1)]
    assert flags.loc["EMS"].tolist() == [True, False]
    rows, flags, _ = _rows(["P4"], _large([("N1", "ABa", 1, 50.0), ("N2", "MS", 1, 50.0)]))
    assert rows == [] and flags.loc["P4"].tolist() == [False, True]
    targets = _large([("N1", "Ea|Ep", 1, 50.0), ("N2", "EMS", 1, 50.0)])
    rows, flags, _ = _rows(["Ea|Ep"], targets, pooled={"Ea|Ep"})
    assert rows == [] and flags.loc["Ea|Ep"].tolist() == [False, False]
    rows, _, _ = _rows(["Ea|Ep"], targets)
    assert rows == [("Ea|Ep", "equal", "Ea|Ep", 0, 2)]


def test_relations_nearest() -> None:
    """One k* per (source, collection); blocks per collection; ties all kept; upward rows."""
    rows, _, _ = _rows(["P1"], _large([("N1", "EMS", 1, 50.0), ("N2", "MS", 1, 50.0)]))
    assert rows == [("P1", "parent_of", "EMS", 1, 1)]
    rows, _, _ = _rows(["P1"], _large([("N2", "MS", 1, 50.0)]))
    assert rows == [("P1", "ancestor_of", "MS", 2, 1)]
    rows, _, _ = _rows(["ABa|ABp"], _large([("N1", "ABala", 1, 50.0), ("N2", "ABplaa", 1, 50.0)]))
    assert rows == [("ABa|ABp", "ancestor_of", "ABala", 2, 1)]
    rows, _, _ = _rows(["ABa"], _large([("N1", "ABala|ABalp", 1, 50.0), ("N2", "ABara", 1, 50.0)]))
    assert rows == [
        ("ABa", "ancestor_of", "ABala|ABalp", 2, 2),
        ("ABa", "ancestor_of", "ABara", 2, 1),
    ]
    rows, flags, _ = _rows(["ABala"], _large([("N1", "ABa", 1, 50.0)]))
    assert rows == [("ABala", "descendant_of", "ABa", 2, 1)]
    assert flags.loc["ABala"].tolist() == [False, False]
    rows, _, _ = _rows(["Ea|Ep"], _large([("N1", "E", 1, 50.0), ("N2", "P1", 1, 50.0)]))
    assert rows == [("Ea|Ep", "child_of", "E", 1, 2)]  # child_of blocks the upward search


def test_relations_cole_target_and_two_source_datasets() -> None:
    """Cole targets have no modal node; one label set from both datasets gives two rows."""
    targets = pd.DataFrame({"node_id": ["C0002", "C0001"], "label_set": ["ABal", "ABal"]})
    _, _, cole = _rows(["ABal"], targets, source="cole", target="cole")
    _, _, tintori = _rows(["ABal"], targets, source="tintori", target="cole")
    both = pd.concat([cole, tintori], ignore_index=True)
    assert len(both) == 2 and not both.duplicated(atlas2.RELATION_KEY).any()
    assert both["target_modal_node"].tolist() == ["", ""]
    assert both["target_nodes"].tolist() == ["C0001|C0002"] * 2


# --- gene routes

ROUTE_GENES = [
    # wbgene, in_tc, in_cl, e_tc, e_cl, no_anchor, late_tc, group_tc, group_cl, eval_reason
    ("G01", "true", "true", "true", "true", "false", "false", "estimation", "estimation", ""),
    ("G02", "true", "true", "false", "true", "true", "true", "not_expressed", "estimation", ""),
    ("G03", "true", "true", "false", "true", "true", "false", "not_expressed", "estimation", ""),
    ("G04", "false", "true", "false", "true", "true", "", "not_in_universe", "estimation", ""),
    (
        "G05",
        "true",
        "true",
        "false",
        "true",
        "false",
        "false",
        "not_expressed",
        "evaluation",
        "held_out",
    ),
    ("G06", "false", "true", "false", "true", "false", "", "not_in_universe", "estimation", ""),
    (
        "G07",
        "true",
        "true",
        "false",
        "false",
        "false",
        "false",
        "not_expressed",
        "not_expressed",
        "",
    ),
    ("G08", "true", "true", "true", "false", "true", "true", "estimation", "not_expressed", ""),
    (
        "G09",
        "true",
        "true",
        "true",
        "true",
        "false",
        "false",
        "evaluation",
        "evaluation",
        "v6_candidate",
    ),
    ("G10", "true", "true", "true", "true", "false", "false", "estimation", "estimation", ""),
]
ROUTE_ON = {"G01": (0, 0), "G10": (0, 2)}  # n_windows_on (cole, large); every other cl gene (3, 3)


def _route_inputs() -> tuple:
    groups = pd.DataFrame(
        ROUTE_GENES,
        columns=[
            "wbgene",
            "in_tc",
            "in_cl",
            "expressed_tc",
            "expressed_cl",
            "no_tc_primary_anchor",
            "late_tc",
            "group_tc",
            "group_cl",
            "eval_reason",
        ],
    ).assign(public_name=lambda f: f["wbgene"].str.lower())
    rows = []
    for gene, *flags in ROUTE_GENES:
        if flags[3] != "true":  # expressed_cl
            continue
        for side, dataset in enumerate(("cole", "large")):
            rows.append(("cl", dataset, "candidate", gene, ROUTE_ON.get(gene, (3, 3))[side]))
            rows.append(("cl", dataset, "with_sensitivity", gene, 0))
    ceiling = pd.DataFrame(
        rows, columns=["segment", "dataset", "anchor_set", "wbgene", "n_windows_on"]
    )
    names = {f"G{i:02d}": f"name-{i}" for i in range(1, 12)}
    names["G01"] = "new-1"  # gene_groups' public_name is "g01": the route table uses var
    var_names = {
        "cole": pd.Series({g: names[g] for g in [f"G{i:02d}" for i in range(1, 11)]}),
        "tintori": pd.Series({"G01": "new-1", "G02": ""}),
        "large": pd.Series({"G03": "name-3", "G11": "name-11"}),
    }
    late = pd.DataFrame(
        {"wbgene": ["G02", "G03", "G04"], "stratum": ["late_tc", "borrowed", "outside_tc_universe"]}
    )
    return groups, ceiling, var_names, late


def test_gene_routes() -> None:
    """One gene per route row, the flags, and late-gene stratum and status."""
    routes = atlas2.gene_routes(*_route_inputs()).set_index("wbgene")
    assert routes.index.tolist() == [f"G{i:02d}" for i in range(1, 12)]
    assert routes["route_tc"].tolist() == [
        "own_fit",
        "bracket_rule",
        "borrowed_rule",
        "no_tintori",
        "gap",
        "no_tintori",
        "no_map",
        "no_map",
        "own_fit",
        "own_fit",
        "no_map",
    ]
    assert routes["route_cl"].tolist() == ["own_fit"] * 6 + ["no_map", "no_map"] + [
        "own_fit"
    ] * 2 + ["no_map"]
    assert routes.loc["G08", ["fit_tc", "in_main_tc"]].tolist() == [True, False]
    assert routes.loc["G09", ["evaluation_cl", "held_out_cl"]].tolist() == [True, False]
    assert routes.loc["G09", ["evaluation_tc", "held_out_tc"]].tolist() == [True, False]
    assert routes.loc["G05", ["held_out_cl", "held_out_tc"]].tolist() == [True, False]
    assert routes["cl_fit_windows_silent"].tolist() == [True] + [False] * 10
    flags = [c for c in routes.columns if routes[c].dtype == bool]
    assert len(flags) == 13 and not routes.loc["G11", flags].any()
    assert (
        routes.loc["G01", "public_name"] == "new-1"
        and routes.loc["G11", "public_name"] == "name-11"
    )
    strata = {"G02": "late_tc", "G03": "borrowed", "G04": "outside_tc_universe"}
    assert _column(routes, "late_stratum") == [strata.get(g) for g in routes.index]
    assert _column(routes, "late_rule_status") == [
        "not_applied" if g in ("G02", "G03") else None for g in routes.index
    ]


def test_gene_routes_overlap_and_held_out_tc() -> None:
    """A cl-expressed, tc-expressed late gene with no primary anchor goes to the bracket rule."""
    groups, ceiling, var_names, late = _route_inputs()
    extra = pd.DataFrame(
        [
            # an overlap gene, held out: fit_tc true, in_main_tc false, route bracket_rule
            # (spec line 313); held_out_tc follows fit_tc, not in_main_tc (spec line 295)
            (
                "G12",
                "true",
                "true",
                "true",
                "true",
                "true",
                "true",
                "evaluation",
                "evaluation",
                "held_out",
            ),
            # a tc own-fit gene held out on both sides
            (
                "G13",
                "true",
                "true",
                "true",
                "true",
                "false",
                "false",
                "evaluation",
                "evaluation",
                "held_out",
            ),
        ],
        columns=[c for c in groups.columns if c != "public_name"],
    ).assign(public_name=lambda f: f["wbgene"].str.lower())
    groups = pd.concat([groups, extra], ignore_index=True)
    rows = [
        ("cl", dataset, anchor_set, gene, 3)
        for gene in ("G12", "G13")
        for dataset in ("cole", "large")
        for anchor_set in ("candidate", "with_sensitivity")
    ]
    ceiling = pd.concat([ceiling, pd.DataFrame(rows, columns=ceiling.columns)], ignore_index=True)
    var_names = dict(
        var_names,
        cole=pd.concat([var_names["cole"], pd.Series({"G12": "name-12", "G13": "name-13"})]),
    )
    late = pd.concat(
        [late, pd.DataFrame({"wbgene": ["G12"], "stratum": ["late_tc"]})], ignore_index=True
    )
    routes = atlas2.gene_routes(groups, ceiling, var_names, late).set_index("wbgene")
    columns = ["fit_tc", "in_main_tc", "held_out_tc", "route_tc", "late_stratum"]
    columns.append("late_rule_status")
    assert routes.loc["G12", columns].tolist() == [
        True,
        False,
        True,
        "bracket_rule",
        "late_tc",
        "not_applied",
    ]
    columns = ["evaluation_tc", "held_out_tc", "held_out_cl", "route_tc"]
    assert routes.loc["G13", columns].tolist() == [True, True, True, "own_fit"]


def test_gene_routes_name_conflict_raises() -> None:
    """Two datasets naming one gene differently raise."""
    groups, ceiling, var_names, late = _route_inputs()
    var_names["large"] = pd.Series({"G01": "other-1"})
    with pytest.raises(DataContractError, match="ws290_name"):
        atlas2.gene_routes(groups, ceiling, var_names, late)


# --- late-gene check (check 10)

BRACKET = {"L1": (0.4, 0.05, 0.02), "L2": (-0.3, 0.1, 0.0), "L3": (0.9, 0.0, 0.0)}
M_S_SHIFT = {"L1": 0.25, "L2": -0.5}  # the hand value of the diagnostic maximum is 0.5
NINE = [
    "decile",
    "gamma_bar",
    "ell_bar",
    "m_s",
    "gamma_hat_br",
    "v_br",
    "gamma_star_br",
    "tau2_br",
    "offset",
]


def _late_setup(tmp_path: Path, overlap: bool = True) -> dict:
    """Phase 1a's own _late_gene_rules on the synthetic root, plus hand-set bracket columns."""
    root = _phase1_root(tmp_path / "root", overlap=overlap)
    frames = _frames(root)
    inputs = {segment: _inputs(frames, segment) for segment in ("cl", "tc")}
    fits = {segment: atlas2.fit_segment(inputs[segment])[0] for segment in ("cl", "tc")}
    rules = _late_gene_rules(
        frames["gene_groups.tsv"], _observed_segment(root, "cl"), _observed_segment(root, "tc")
    )
    table = rules.copy()
    mapped = ~table["excluded"].astype(bool).to_numpy()
    late = table["stratum"].eq("late_tc").to_numpy()
    tc_index = {gene: k for k, gene in enumerate(inputs["tc"]["genes"])}
    table["m_s"] = [
        fits["tc"].m_s[tc_index[g]] + M_S_SHIFT[g] if g in M_S_SHIFT else (1.5 if m else np.nan)
        for g, m in zip(table["wbgene"], mapped, strict=True)
    ]
    for column in ("gamma_hat_br", "v_br", "gamma_star_br", "tau2_br"):
        table[column] = np.nan
    for k in np.flatnonzero(late):
        gamma_hat, v, tau2 = BRACKET[table.at[k, "wbgene"]]
        star = _shrink(np.array([gamma_hat]), np.array([v]), table.at[k, "gamma_bar"], tau2)[0]
        table.loc[k, ["gamma_hat_br", "v_br", "gamma_star_br", "tau2_br"]] = [
            gamma_hat,
            v,
            star,
            tau2,
        ]
    table["offset"] = np.where(
        late, table["gamma_star_br"], np.where(mapped, table["gamma_bar"], np.nan)
    )
    return {
        "table": table,
        "fits": fits,
        "inputs": inputs,
        "groups": frames["gene_groups.tsv"],
        "dir": tmp_path,
    }


def _as_text(setup: dict, table: pd.DataFrame) -> pd.DataFrame:
    path = setup["dir"] / "late_gene_rules.tsv"
    write_tsv(table, path)
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def _check(setup: dict, text: pd.DataFrame) -> dict:
    fits, inputs = setup["fits"], setup["inputs"]
    return atlas2.late_rules_check(
        text, fits["cl"], fits["tc"], inputs["cl"], inputs["tc"], setup["groups"]
    )


def test_late_rules_fixture_facts(tmp_path: Path) -> None:
    """The synthetic late table has every stratum, both overlap genes and a zero-denominator row."""
    table = _late_setup(tmp_path)["table"]
    assert table["wbgene"].tolist() == ["B1", "L1", "L2", "L3", "O1"]
    assert table["stratum"].tolist() == [
        "borrowed",
        "late_tc",
        "late_tc",
        "late_tc",
        "outside_tc_universe",
    ]
    assert table["decile"].tolist()[:4] == [10, 9, 5, 7]


def test_late_rules_check_passes(tmp_path: Path) -> None:
    """A table written by write_tsv from full precision passes; the diagnostic has no gene id."""
    setup = _late_setup(tmp_path)
    diagnostic = _check(setup, _as_text(setup, setup["table"]))
    assert set(diagnostic) == {"n_overlap_genes", "max_abs_m_s_difference"}
    assert diagnostic["n_overlap_genes"] == 2
    assert abs(diagnostic["max_abs_m_s_difference"] - 0.5) <= 1e-9


def _shift_cut(setup: dict, table: pd.DataFrame) -> pd.DataFrame:
    """Recompute L2's decile as if its upper cutpoint had moved below its level."""
    fits, inputs = setup["fits"], setup["inputs"]
    cl_index = {g: k for k, g in enumerate(inputs["cl"]["genes"])}
    tc_genes = inputs["tc"]["genes"]
    levels = np.array([fits["cl"].m_s[cl_index[g]] if g in cl_index else np.nan for g in tc_genes])
    donors = inputs["tc"]["estimation_mask"] & ~np.isin(tc_genes, ["L1", "L2"])
    keep = np.isfinite(levels)
    priors = decile_priors(
        levels[keep], fits["tc"].gamma_hat[keep], fits["tc"].ell_hat[keep], donors[keep]
    )
    k = table.index[table["wbgene"].eq("L2")][0]
    level = table.at[k, "level"]
    cuts = priors.breakpoints.copy()
    decile = int(table.at[k, "decile"])
    cuts[decile - 1] = level - 1e-6  # the cut just below L2's level: L2 moves up one decile
    new = int(np.searchsorted(cuts, level, side="left") + 1)
    assert new == decile + 1 and np.isfinite(priors.gamma_bar[new - 1])
    out = table.copy()
    out.at[k, "decile"] = new
    out.at[k, "gamma_bar"] = priors.gamma_bar[new - 1]
    out.at[k, "ell_bar"] = priors.ell_bar[new - 1]
    gamma_hat, v, tau2 = BRACKET["L2"]
    star = _shrink(np.array([gamma_hat]), np.array([v]), out.at[k, "gamma_bar"], tau2)[0]
    out.at[k, "gamma_star_br"] = star
    out.at[k, "offset"] = star
    return out


def _set(column: str, gene: str, value: object) -> Callable[[dict, pd.DataFrame], pd.DataFrame]:
    def corrupt(setup: dict, table: pd.DataFrame) -> pd.DataFrame:
        out = table.copy()
        out.loc[out["wbgene"].eq(gene), column] = value
        return out

    return corrupt


def _swap_ids(setup: dict, table: pd.DataFrame) -> pd.DataFrame:
    out = table.copy()
    a, b = out.index[out["wbgene"].eq("L1")][0], out.index[out["wbgene"].eq("L3")][0]
    assert out.at[a, "level"] != out.at[b, "level"]
    out.loc[[a, b], "wbgene"] = ["L3", "L1"]
    return out


def _star_off(setup: dict, table: pd.DataFrame) -> pd.DataFrame:
    out = table.copy()
    k = out.index[out["wbgene"].eq("L1")][0]
    out.at[k, "gamma_star_br"] += 1e-6
    out.at[k, "offset"] = out.at[k, "gamma_star_br"]
    return out


@pytest.mark.parametrize(
    ("corrupt", "condition"),
    [
        (_shift_cut, "decile"),
        (_set("decile", "L3", 8), "decile"),
        (_swap_ids, "level"),
        (_set("offset", "L1", 0.123), "late_offset"),
        (_star_off, "shrinkage"),
        (_set("v_br", "B1", 0.5), "borrowed_bracket"),
        (_set("level", "O1", np.nan), "level"),
        *[(_set(column, "O1", 0.5 if column != "decile" else 3), "excluded") for column in NINE],
    ],
    ids=[
        "shifted-cut",
        "decile",
        "swapped-ids",
        "late-offset",
        "shrinkage",
        "borrowed-bracket",
        "excluded-level",
        *[f"excluded-{column}" for column in NINE],
    ],
)
def test_late_rules_check_corruptions(tmp_path: Path, corrupt, condition: str) -> None:
    """Each isolated corruption trips its own condition."""
    setup = _late_setup(tmp_path)
    text = _as_text(setup, corrupt(setup, setup["table"]))
    with pytest.raises(DataContractError, match=rf"check 10\.{condition}:"):
        _check(setup, text)


def _within_tolerance(text: str) -> str:
    """Move the number by one unit in its last written digit: inside the file tolerance."""
    value = float(text)
    last_place = 10.0 ** (np.floor(np.log10(abs(value))) - 9)  # one unit in the 10th digit
    shifted = f"{value + last_place:.10g}"
    assert shifted != text and atlas2.within_file_tolerance(float(shifted), value)
    return shifted


def _same_number(text: str) -> str:
    """Write the same float differently, with a trailing zero on the mantissa."""
    mantissa, _, exponent = text.partition("e")
    other = (mantissa if "." in mantissa else mantissa + ".") + "0"
    other = other + ("e" + exponent if exponent else "")
    assert other != text and float(other) == float(text)
    return other


@pytest.mark.parametrize(
    ("gene", "copy_of", "condition"),
    [("B1", "gamma_bar", "borrowed_offset"), ("L1", "gamma_star_br", "late_offset")],
    ids=["borrowed", "late"],
)
@pytest.mark.parametrize("rewrite", [_within_tolerance, _same_number], ids=["tolerance", "format"])
def test_late_rules_copies_compared_as_text(
    tmp_path: Path, gene: str, copy_of: str, condition: str, rewrite: Callable[[str], str]
) -> None:
    """An offset equal to its source within the tolerance, or as a number, fails (spec 695)."""
    setup = _late_setup(tmp_path)
    text = _as_text(setup, setup["table"])
    k = text.index[text["wbgene"].eq(gene)][0]
    assert text.at[k, "offset"] == text.at[k, copy_of]
    text.at[k, "offset"] = rewrite(text.at[k, copy_of])
    with pytest.raises(DataContractError, match=rf"check 10\.{condition}:"):
        _check(setup, text)


def test_late_rules_deciles_from_full_precision_levels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mapped rows' deciles come from the refit's levels, not the table's rounded text."""
    setup = _late_setup(tmp_path)
    text = _as_text(setup, setup["table"])
    seen = {}

    def spy(*args: object, target_levels: np.ndarray, **kwargs: object) -> object:
        seen["target_levels"] = np.array(target_levels, dtype=float)
        return decile_priors(*args, target_levels=target_levels, **kwargs)

    monkeypatch.setattr(atlas2, "decile_priors", spy)
    _check(setup, text)
    mapped = text.loc[text["stratum"].ne("outside_tc_universe")]
    cl_index = {g: k for k, g in enumerate(setup["inputs"]["cl"]["genes"])}
    full = np.array([setup["fits"]["cl"].m_s[cl_index[g]] for g in mapped["wbgene"]])
    rounded = mapped["level"].astype(float).to_numpy()
    assert not np.array_equal(full, rounded)  # the fixture separates the two
    np.testing.assert_array_equal(seen["target_levels"], full)


def test_file_tolerance_pinned() -> None:
    """|parsed - value| <= 1e-9 * max(1, |value|)."""
    assert atlas2.within_file_tolerance(1.0, 1.0000000005)
    assert not atlas2.within_file_tolerance(1.0, 1.000000002)


def _written(value: float) -> float:
    return float(f"{value:.10g}")


def test_shrinkage_identity_pinned() -> None:
    """Near-cancelling inputs pass; an order-1 error of 1e-6 fails; a zero denominator passes."""
    gamma_hat, v, gamma_bar, tau2 = 1000.00000049, 1.0, -1000.0, 1.0
    star = _shrink(np.array([gamma_hat]), np.array([v]), gamma_bar, tau2)[0]
    assert atlas2.shrinkage_identity_holds(
        [_written(gamma_hat)], [v], [_written(gamma_bar)], [tau2], [_written(star)]
    ).all()
    assert not np.isclose(0.0, _written(star), rtol=1e-8, atol=1e-8)  # r3's rule would reject it
    star = _shrink(np.array([0.8]), np.array([0.5]), 0.3, 0.7)[0]
    assert not atlas2.shrinkage_identity_holds(
        [0.8], [0.5], [0.3], [0.7], [_written(star + 1e-6)]
    ).all()
    assert atlas2.shrinkage_identity_holds([0.9], [0.0], [0.4], [0.0], [0.9]).all()


# --- guards


def _gamma_bar_off(setup: dict, table: pd.DataFrame) -> pd.DataFrame:
    out = table.copy()
    k = out.index[out["wbgene"].eq("B1")][0]
    out.at[k, "gamma_bar"] += 1e-6
    out.at[k, "offset"] = out.at[k, "gamma_bar"]
    return out


@pytest.mark.parametrize(
    ("corrupt", "condition"),
    [
        (lambda s, t: pd.concat([t, t.iloc[[0]]], ignore_index=True), "unique"),
        (lambda s, t: t.iloc[1:], "strata"),
        (_set("stratum", "B1", "late_tc"), "strata"),
        (_gamma_bar_off, "gamma_bar"),
        (_set("ell_bar", "L3", 7.5), "ell_bar"),
    ],
    ids=["unique", "missing-row", "stratum", "gamma-bar", "ell-bar"],
)
def test_late_rules_check_table_guards(tmp_path: Path, corrupt, condition: str) -> None:
    """Repeated ids, a missing row, a wrong stratum and wrong priors each raise."""
    setup = _late_setup(tmp_path)
    text = _as_text(setup, corrupt(setup, setup["table"]))
    with pytest.raises(DataContractError, match=rf"check 10\.{condition}:"):
        _check(setup, text)


def test_fit_input_guards(tmp_path: Path) -> None:
    """A window without a unit-window row, without pseudobulk rows, or without sigma raises."""
    frames = _frames(_phase1_root(tmp_path / "root"))
    broken = dict(frames)
    unitwin = frames["unitwin_cole_large.tsv"]
    broken["unitwin_cole_large.tsv"] = unitwin.loc[unitwin["unit_id"].ne("U0003")]
    with pytest.raises(DataContractError, match="has no unit-window row"):
        _inputs(broken, "cl")
    broken = dict(frames)
    table = frames["pseudobulk_cl_large.tsv"]
    broken["pseudobulk_cl_large.tsv"] = table.loc[table["unit_id"].ne("U0003")]
    with pytest.raises(DataContractError, match="missing pseudobulk rows"):
        _inputs(broken, "cl")
    broken = dict(frames)
    ceiling = frames["noise_ceiling.tsv"]
    broken["noise_ceiling.tsv"] = ceiling.loc[
        ~(ceiling["wbgene"].eq("d03") & ceiling["dataset"].eq("tintori"))
    ]
    with pytest.raises(DataContractError, match="sigma is incomplete"):
        _inputs(broken, "tc")
    broken = dict(frames)
    anchors = frames["anchor_sets.tsv"]
    broken["anchor_sets.tsv"] = anchors.loc[anchors["segment"].ne("tc")]
    with pytest.raises(DataContractError, match="no tc windows"):
        _inputs(broken, "tc")


def test_window_keys_join_one_to_one(tmp_path: Path) -> None:
    """A flagged window key repeated in the anchors or in the unit-window table raises."""
    frames = _frames(_phase1_root(tmp_path / "root"))
    anchors = frames["anchor_sets.tsv"]
    repeated = anchors.loc[anchors["segment"].eq("cl") & anchors["unit_id"].eq("U0003")]
    assert len(repeated) == 1
    broken = dict(frames, **{"anchor_sets.tsv": pd.concat([anchors, repeated], ignore_index=True)})
    with pytest.raises(DataContractError, match="one-to-one"):
        _inputs(broken, "cl")
    unitwin = frames["unitwin_cole_large.tsv"]
    repeated = unitwin.loc[unitwin["unit_id"].eq("U0003")]
    assert len(repeated) == 1
    broken = dict(
        frames, **{"unitwin_cole_large.tsv": pd.concat([unitwin, repeated], ignore_index=True)}
    )
    with pytest.raises(DataContractError, match="one-to-one"):
        _inputs(broken, "cl")


def test_gene_routes_guards() -> None:
    """A gene_groups gene in no var, or a cl fit gene with no candidate ceiling row, raises."""
    groups, ceiling, var_names, late = _route_inputs()
    short = dict(var_names, cole=var_names["cole"].drop("G07"))
    with pytest.raises(DataContractError, match="absent from every var"):
        atlas2.gene_routes(groups, ceiling, short, late)
    partial = ceiling.loc[~(ceiling["wbgene"].eq("G05") & ceiling["anchor_set"].eq("candidate"))]
    with pytest.raises(DataContractError, match="no cl candidate noise-ceiling row"):
        atlas2.gene_routes(groups, partial, var_names, late)


def test_node_and_replicate_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """More nodes or replicates than the id width allows raises."""
    monkeypatch.setattr(atlas2, "MAX_OWN_NODES", 5)
    with pytest.raises(DataContractError, match="too many own nodes"):
        atlas2.own_node_table(_selected(), _ontology(), WINDOWS)
    monkeypatch.setattr(atlas2, "MAX_OWN_NODES", 9999)
    monkeypatch.setattr(atlas2, "MAX_OWN_REPLICATES", 10)
    with pytest.raises(DataContractError, match="too many own replicates"):
        atlas2.own_node_table(_selected(), _ontology(), WINDOWS)


@pytest.mark.parametrize(
    ("y", "weights"),
    [
        (np.array([1.0, 2.0]), np.array([1])),
        (np.ones((2, 2)), np.array([1])),
        (np.ones((0, 2)), np.array([], dtype=int)),
        (np.ones((2, 2)), np.array([1, 0])),
    ],
    ids=["one-dimensional", "length", "empty", "zero-weight"],
)
def test_replicate_value_raises(y: np.ndarray, weights: np.ndarray) -> None:
    """Broken replicate arrays raise."""
    with pytest.raises(DataContractError, match="invalid replicate arrays"):
        atlas2.replicate_value(y, weights)


@pytest.mark.parametrize(
    ("values", "coverages"),
    [(np.ones((2, 1)), np.array(["exact"])), (np.ones((0, 1)), np.array([], dtype=str))],
    ids=["length", "empty"],
)
def test_own_node_values_raises(values: np.ndarray, coverages: np.ndarray) -> None:
    """Broken node arrays raise."""
    with pytest.raises(DataContractError, match="invalid node arrays"):
        atlas2.own_node_values(values, coverages)


def test_reindex_genes_raises_on_repeated_source_genes() -> None:
    """A repeated gene in the source list raises."""
    with pytest.raises(DataContractError, match="source genes repeat"):
        atlas2.reindex_genes(np.ones((1, 2)), ["g1", "g1"], ["g1"])


def test_corrected_values_raises() -> None:
    """A non-finite x, or an SE array of another shape, raises."""
    fb1, fb1g = _small_fits()
    x = np.ones((1, 5))
    groups = np.array(["AB"])
    with pytest.raises(DataContractError, match="x_fit must be finite"):
        atlas2.corrected_values(
            fb1, fb1g, np.full((1, 5), np.nan), x, groups, FIT_GENES, MAIN_GENES
        )
    with pytest.raises(DataContractError, match="x_fit must be finite"):
        atlas2.corrected_values(fb1, fb1g, x, np.ones((1, 4)), groups, FIT_GENES, MAIN_GENES)


def test_late_rules_check_non_finite_field(tmp_path: Path) -> None:
    """A level written as inf raises the level condition."""
    setup = _late_setup(tmp_path)
    text = _as_text(setup, _set("level", "O1", np.inf)(setup, setup["table"]))
    with pytest.raises(DataContractError, match=r"check 10\.level: .*not finite"):
        _check(setup, text)


def test_late_rules_check_needs_an_overlap_gene(tmp_path: Path) -> None:
    """A late table with no late_tc gene among the tc fit genes raises."""
    setup = _late_setup(tmp_path, overlap=False)
    assert setup["table"]["wbgene"].tolist() == ["B1", "L3", "O1"]
    with pytest.raises(DataContractError, match=r"check 10\.diagnostic:"):
        _check(setup, _as_text(setup, setup["table"]))
