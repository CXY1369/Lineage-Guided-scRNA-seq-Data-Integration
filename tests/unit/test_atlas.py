"""Exercise the pure atlas contracts with hand-computed fixtures."""

from __future__ import annotations

from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from lgi import atlas
from lgi.errors import DataContractError
from lgi.pseudobulk import log_cp10k


def test_bin_edges() -> None:
    """Keep interior boundaries half-open and the final boundary closed."""
    np.testing.assert_array_equal(
        atlas.assign_bins(np.array([50, 99.999, 100, 399.999, 400]), 50, 400),
        [50, 50, 100, 350, 350],
    )
    np.testing.assert_array_equal(atlas.assign_bins(np.array([375, 400]), 25, 400), [375, 375])


@pytest.mark.parametrize(
    ("times", "width", "t_max", "guard"),
    [
        ([50], 0, 400, "width must be positive"),
        ([50], -50, 400, "width must be positive"),
        ([50], np.inf, 400, "width must be positive and finite"),
        ([], 50, 0, "t_max must be positive"),
        ([50], 50, -400, "t_max must be positive"),
        ([50], 50, np.inf, "t_max must be positive and finite"),
        ([50], 30, 400, "t_max must be a multiple of width"),
        ([np.nan], 50, 400, "times must be finite"),
        ([np.inf], 50, 400, "times must be finite"),
        ([-np.inf], 50, 400, "times must be finite"),
        ([0], 50, 400, r"times must be in \(0, t_max\]"),
        ([-1], 50, 400, r"times must be in \(0, t_max\]"),
        ([400.001], 50, 400, r"times must be in \(0, t_max\]"),
    ],
    ids=[
        "width-zero",
        "width-negative",
        "width-infinite",
        "max-empty",
        "max-negative",
        "max-infinite",
        "multiple",
        "nan",
        "positive-inf",
        "negative-inf",
        "zero",
        "negative",
        "above-max",
    ],
)
def test_bin_arguments(times: list[float], width: float, t_max: float, guard: str) -> None:
    """Name the bin argument or time guard that fails."""
    with pytest.raises(DataContractError, match=guard):
        atlas.assign_bins(np.array(times), width, t_max)


def _candidates(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["obs_id", "label_kind", "batch", "label_set", "large_time"])


def test_selection() -> None:
    """Apply selection precedence and preserve every source row."""
    candidates = _candidates(
        [
            ("h", "lineage", "", "", -np.inf),
            ("g", "lineage", "", "", np.inf),
            ("f", "lineage", "b", "A", 400),
            ("e", "lineage", "", "", 401),
            ("d", "lineage", "", "", 0),
            ("c", "lineage", "", "", np.nan),
            ("b", "cross_lineage", "", "", 450),
        ]
    )
    source = candidates.set_index("obs_id")[["label_kind"]]
    source.loc["a"] = "special"
    result = atlas.select_cells(source, candidates, 400)
    assert result["obs_id"].tolist() == list("abcdefgh")
    assert result["status"].tolist() == [
        "not_candidate",
        "not_lineage",
        "time_not_finite",
        "time_not_positive",
        "time_above_max",
        "selected",
        "time_not_finite",
        "time_not_finite",
    ]


@pytest.mark.parametrize(
    ("batch", "label", "duplicate", "guard"),
    [
        ("b", "A", True, "obs_id is not unique"),
        ("", "A", False, "empty batch"),
        ("b", "", False, "empty label set"),
        ("b", "B|A", False, "label set is not canonical"),
    ],
    ids=["unique", "batch", "label", "canonical"],
)
def test_selection_guards(batch: str, label: str, duplicate: bool, guard: str) -> None:
    """Validate only selected label metadata and all source identifiers."""
    candidates = _candidates([("a", "lineage", batch, label, 100)])
    index = ["a", "a"] if duplicate else ["a"]
    source = pd.DataFrame({"label_kind": "lineage"}, index=index)
    with pytest.raises(DataContractError, match=guard):
        atlas.select_cells(source, candidates, 400)


def _metadata() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    selected = _candidates(
        [
            ("c", "lineage", "z", "A", 190),
            ("a", "lineage", "a", "A", 160),
            ("b", "lineage", "z", "A", 170),
            ("d", "lineage", "a", "A", 244),
            ("e", "lineage", "a", "B", 120),
        ]
    )
    totals = pd.Series([99, 12, 9, 3, 1], index=list("edcba"), dtype="int64")
    ontology = pd.DataFrame(
        [("A", "", "AB", "1"), ("B", "", "AB", "1")],
        columns=["name", "parent", "clade", "generation_within_clade"],
    )
    return selected, totals, ontology


def test_node_order_and_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use label-first node order and one-based IDs, independent of row order."""
    selected, counts, ontology = _metadata()
    nodes, batches, cells = atlas.node_table(selected, counts, ontology, 50, 400)
    assert list(
        nodes[["node_id", "label_set", "bin_start"]].itertuples(index=False, name=None)
    ) == [
        ("N0001", "A", 150),
        ("N0002", "A", 200),
        ("N0003", "B", 100),
    ]
    assert batches["replicate_id"].tolist() == ["R00001", "R00002", "R00003", "R00004"]
    assert cells["replicate_id"].tolist() == ["R00001", "R00002", "R00002", "R00003", "R00004"]
    shuffled = atlas.node_table(selected.iloc[::-1], counts, ontology, 50, 400)
    for original, reordered in zip((nodes, batches, cells), shuffled, strict=True):
        pd.testing.assert_frame_equal(original, reordered)
    categorical = selected.assign(
        label_set=pd.Categorical(selected["label_set"], categories=["B", "A"]),
        batch=pd.Categorical(selected["batch"], categories=["z", "a"]),
    )
    categorical_nodes, _, _ = atlas.node_table(categorical, counts, ontology, 50, 400)
    assert categorical_nodes.loc[0, "node_id"] == "N0001"
    assert categorical_nodes.loc[0, "label_set"] == "A"
    assert categorical_nodes.loc[0, "batches"] == "a|z"
    monkeypatch.setattr(atlas, "MAX_NODES", 2)
    with pytest.raises(DataContractError, match="too many nodes"):
        atlas.node_table(selected, counts, ontology, 50, 400)


@pytest.mark.parametrize(
    ("clade", "generation", "label", "guard"),
    [
        ("MS", "1", "A|B", "label set spans clades"),
        ("AB", "2", "A|B", "label set spans generations"),
        ("AB", "", "A|B", "missing generation"),
        ("", "1", "A|B", "missing clade"),
        ("AB", "1", "A|Q", "member not in ontology"),
    ],
)
def test_founder_generation(clade: str, generation: str, label: str, guard: str) -> None:
    """Require agreement across every member of a node label set."""
    selected, counts, ontology = _metadata()
    ontology.loc[1, ["clade", "generation_within_clade"]] = [clade, generation]
    selected = selected.iloc[[0]].assign(label_set=label)
    with pytest.raises(DataContractError, match=guard):
        atlas.node_table(selected, counts, ontology, 50, 400)


def test_log_formula(tmp_path: Path) -> None:
    """Match both literal values and the backed pseudobulk formula."""
    counts = np.array([[1, 3], [2, 2]], dtype=np.int32)
    source = anndata.AnnData(
        sparse.csr_matrix(counts),
        obs=pd.DataFrame({"cell": [1, 2]}, index=pd.Index(["a", "b"], dtype=object)),
        var=pd.DataFrame({"gene": [1, 2]}, index=pd.Index(["g", "h"], dtype=object)),
    )
    path = tmp_path / "counts.h5ad"
    source.write_h5ad(path)
    backed = anndata.read_h5ad(path, backed="r")
    try:
        actual = atlas.log_cp10k_counts(counts)
        np.testing.assert_array_equal(actual, log_cp10k(backed, ["a", "b"]))
    finally:
        backed.file.close()
    np.testing.assert_allclose(
        actual,
        [[7.824445930877619, 8.922791623969636], [8.517393171418904, 8.517393171418904]],
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("counts", "guard"),
    [
        ([[np.nan, 2]], "counts must be finite"),
        ([[-1, 2]], "counts must be non-negative"),
        ([[0.5, 2]], "counts must be integers"),
        ([[0, 0]], "row total is not positive"),
    ],
    ids=["finite", "negative", "integer", "total"],
)
def test_count_guards(counts: list[list[float]], guard: str) -> None:
    """Reject input for the matching raw-count guard."""
    with pytest.raises(DataContractError, match=guard):
        atlas.log_cp10k_counts(np.array(counts))


def _unequal_batches() -> dict[str, np.ndarray]:
    return atlas.node_arrays(
        np.array([[1.0], [5.0]]),
        np.array([[1.0], [15.0]]),
        np.array([1, 3]),
        np.array([[1.0], [5.0]]),
    )


def test_weighting() -> None:
    """Give batches equal weight even with one versus three cells."""
    assert _unequal_batches()["value"].item() == 3.0


def test_se() -> None:
    """Use the between-batch sample variance and leave one-batch SE missing."""
    assert _unequal_batches()["se"].item() == 2.0
    m = np.array([[1.0], [3.0], [5.0]])
    assert atlas.node_arrays(m, m, np.ones(3), m)["se"].item() == pytest.approx(1.1547005383792515)
    assert np.isnan(atlas.node_arrays(m[:1], m[:1], np.ones(1), m[:1])["se"].item())


def test_cell_mean() -> None:
    """Weight the cell mean by cells."""
    assert _unequal_batches()["cell_mean"].item() == 4.0


def test_sum_first() -> None:
    """Pool raw counts within batches, then average the pooled log values equally."""
    counts = np.array([[1, 3], [8, 0], [1, 1]], dtype=np.int32)
    rep = atlas.replicate_arrays(counts, ["a", "b", "b"])
    assert rep["batches"] == ["a", "b"]
    assert rep["n_cells"].tolist() == [1, 2]
    assert rep["sum_counts"].tolist() == [4, 10]
    np.testing.assert_allclose(
        rep["s"],
        [[7.824445930877619, 8.922791623969636], [9.105090961257085, 6.90875477931522]],
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_array_equal(rep["s"][0], rep["m"][0])
    node = atlas.node_arrays(rep["m"], rep["cell_sum"], rep["n_cells"], rep["s"])
    np.testing.assert_allclose(
        node["sum_first"], [8.464768446067352, 7.915773201642428], rtol=0, atol=1e-12
    )
    with pytest.raises(DataContractError, match="pooled total is not positive"):
        atlas.replicate_arrays(np.array([[1, 2], [0, 0], [0, 0]]), ["a", "b", "b"])


def test_tiers() -> None:
    """Cover both tier A floors and the tier B and C distinctions."""
    assert [atlas.support_tier(n, b) for n, b in [(9, 3), (10, 3), (50, 2), (50, 1)]] == [
        "B",
        "A",
        "B",
        "C",
    ]
    for n, b in [(1, 2), (0, 0)]:
        with pytest.raises(DataContractError, match="invalid batch count"):
            atlas.support_tier(n, b)


def test_support_columns() -> None:
    """Check label shares, batch support, count summaries and batch-weighted time."""
    _, _, ontology = _metadata()
    selected = _candidates(
        [
            ("b", "lineage", "z", "A|B", 170),
            ("a", "lineage", "a", "A|B", 160),
            ("c", "lineage", "z", "A|B", 190),
            ("d", "lineage", "z", "A|B", 195),
            ("e", "lineage", "a", "A|B", 244),
            ("f", "lineage", "a", "B", 120),
        ]
    )
    counts = pd.Series([1, 3, 9, 24, 99, 12], index=list("abcdef"))
    nodes, batches, _ = atlas.node_table(selected, counts, ontology, 50, 400)
    first = nodes.iloc[0]
    assert first["min_cells_per_batch"] == 1
    assert first["n_single_cell_batches"] == 1
    assert first["share_of_label"] == 0.8
    assert first["time_mean_of_batches"] == 172.5
    assert first["median_counts"] == 6
    assert batches.iloc[1]["sum_counts"] == 36
    assert batches.iloc[1]["median_counts"] == 9
    assert first["batches"] == "a|z"
    assert first["time_min"] == 160
    assert first["time_median"] == 180
    assert first["time_max"] == 195
    assert first["bin_end"] == 200
    assert first["n_members"] == 2
    assert first["generation"] == 1


def _nodes(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["node_id", "label_set", "bin_start", "n_cells"])


def test_persistence() -> None:
    """Connect occupied bins across gaps and number edges in node order."""
    nodes = _nodes([("N0001", "A", 100, 1), ("N0002", "A", 150, 1), ("N0003", "A", 300, 1)])
    expected = [("E0001", "N0001", "N0002", 0), ("E0002", "N0002", "N0003", 2)]
    for table in (nodes, nodes.iloc[::-1]):
        edges = atlas.persistence_edges(table, 50)
        assert list(edges.itertuples(index=False, name=None)) == expected


def test_persistence_fractional_width() -> None:
    """Recover the integer gap when division lands just below three bins."""
    width = 0.1
    nodes = _nodes([("N0001", "A", 2 * width, 1), ("N0002", "A", 5 * width, 1)])
    edges = atlas.persistence_edges(nodes, width)
    assert list(edges.itertuples(index=False, name=None)) == [("E0001", "N0001", "N0002", 2)]


def test_division_links() -> None:
    """Find exact ontology witnesses, including multiple parents and a partial link."""
    labels = ["P2", "MS", "EMS", "E|MS", "E", "C"]
    links = atlas.division_links(labels, {"MS": "EMS", "E": "EMS", "C": "P2", "P2": ""})
    assert list(links.itertuples(index=False, name=None)) == [
        ("EMS", "E", "EMS", "E", True),
        ("EMS", "E|MS", "EMS", "E", True),
        ("EMS", "E|MS", "EMS", "MS", True),
        ("EMS", "MS", "EMS", "MS", True),
        ("P2", "C", "P2", "C", True),
    ]
    links = atlas.division_links(
        ["B|C", "A|P", "A", "C", "Q"], {"B": "A", "C": "P", "Q": "", "A": "P"}
    )
    assert list(links.itertuples(index=False, name=None)) == [
        ("A", "B|C", "A", "B", False),
        ("A|P", "A", "P", "A", True),
        ("A|P", "B|C", "A", "B", True),
        ("A|P", "B|C", "P", "C", True),
        ("A|P", "C", "P", "C", True),
    ]


def test_division_witness_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sort witnesses even when label members arrive in reverse order."""
    monkeypatch.setattr(
        atlas, "parse_label_set", lambda text: tuple(sorted(text.split("|"), reverse=True))
    )
    links = atlas.division_links(
        ["B|C", "A|P", "A", "C", "Q"], {"B": "A", "C": "P", "Q": "", "A": "P"}
    )
    assert list(links.itertuples(index=False, name=None)) == [
        ("A", "B|C", "A", "B", False),
        ("A|P", "A", "P", "A", True),
        ("A|P", "B|C", "A", "B", True),
        ("A|P", "B|C", "P", "C", True),
        ("A|P", "C", "P", "C", True),
    ]


def test_division_ends() -> None:
    """Apply modal and design ends, signed shifts, and the inclusive timing flag."""
    nodes = _nodes(
        [
            ("N0001", "A", 100, 1),
            ("N0002", "A", 200, 3),
            ("N0003", "A", 250, 3),
            ("N0004", "X", 100, 4),
            ("N0005", "X", 150, 1),
            ("N0006", "B", 150, 1),
            ("N0007", "Y", 100, 1),
            ("N0008", "Y", 200, 4),
            ("N0009", "Z", 200, 3),
            ("N0010", "Q", 100, 1),
            ("N0011", "Q", 200, 3),
            ("N0012", "W", 200, 2),
        ]
    )
    parents = {"X": "A", "Y": "B", "Z": "A", "A": "Q", "W": "B"}
    witnesses = atlas.division_links(nodes["label_set"], parents)
    expected = [
        ("L0001", "A", "X", 1, True, True, "N0002", "N0004", -2, "N0003", "N0004", -3),
        ("L0002", "A", "Z", 1, True, True, "N0002", "N0009", 0, "N0003", "N0009", -1),
        ("L0003", "B", "W", 1, True, True, "N0006", "N0012", 1, "N0006", "N0012", 1),
        ("L0004", "B", "Y", 1, True, False, "N0006", "N0008", 1, "N0006", "N0007", -1),
        ("L0005", "Q", "A", 1, True, True, "N0011", "N0002", 0, "N0011", "N0001", -2),
    ]
    for current, links in ((nodes, witnesses), (nodes.iloc[::-1], witnesses.iloc[::-1])):
        ends, witness_table = atlas.division_link_ends(current, links, 50)
        assert list(ends.itertuples(index=False, name=None)) == expected
        assert {"from_node", "to_node"}.isdisjoint(ends.columns)
        assert witness_table["link_id"].tolist() == ["L0001", "L0002", "L0003", "L0004", "L0005"]
    extra = _nodes([("N0013", "K", 200, 2)])
    ends, _ = atlas.division_link_ends(
        pd.concat([nodes, extra], ignore_index=True),
        atlas.division_links(["K", "Z"], {"Z": "K"}),
        50,
    )
    assert ends.loc[0, "design_bin_shift"] == 0


def test_division_ends_fractional_width() -> None:
    """Recover both integer shifts when division lands just below three bins."""
    width = 0.1
    nodes = _nodes([("N0001", "A", 2 * width, 1), ("N0002", "B", 5 * width, 1)])
    links = atlas.division_links(["A", "B"], {"B": "A"})
    ends, _ = atlas.division_link_ends(nodes, links, width)
    assert ends.loc[0, "modal_bin_shift"] == 3
    assert ends.loc[0, "design_bin_shift"] == 3


def test_overlaps() -> None:
    """Keep lexical pair order even when the longer set comes first."""
    frame = atlas.label_overlaps(["C", "A|C", "A|B", "A"])
    assert list(frame.itertuples(index=False, name=None)) == [
        ("A", "A|B", "A", False, True),
        ("A", "A|C", "A", False, True),
        ("A|B", "A|C", "A", False, False),
        ("A|C", "C", "C", True, False),
    ]


def test_gene_support() -> None:
    """Count cells per gene and any detection per node."""
    cells, nodes = atlas.gene_support(np.array([[1, 0, 2, 0, 0], [3, 1, 0, 4, 0]]))
    np.testing.assert_array_equal(cells, [2, 1, 1, 1, 0])
    np.testing.assert_array_equal(nodes, [True, True, True, True, False])
    assert cells.dtype == np.int64
    assert nodes.dtype == bool


def test_scale_comparison() -> None:
    """Use the strict threshold and other-minus-main differences."""
    stats = atlas.scale_comparison(np.array([0.1, 1.0, 2.0]), np.array([0.1, 2.0, 5.0]), 0.1)
    assert stats == pytest.approx(
        {"n_genes": 2, "median_diff": 2.0, "q10_diff": 1.2, "q90_diff": 2.8, "pearson": 1.0}
    )
    empty = atlas.scale_comparison(np.array([0.1]), np.array([0.1]), 0.1)
    assert empty["n_genes"] == 0
    assert all(np.isnan(empty[key]) for key in ("median_diff", "q10_diff", "q90_diff", "pearson"))
    lone = atlas.scale_comparison(np.array([0.0]), np.array([1.0]), 0.1)
    assert lone["n_genes"] == 1 and lone["median_diff"] == 1 and np.isnan(lone["pearson"])
    constant = atlas.scale_comparison(np.array([1.0, 1.0]), np.array([1.0, 2.0]), 0.1)
    assert np.isnan(constant["pearson"])
    constant_other = atlas.scale_comparison(np.array([1.0, 2.0]), np.array([1.0, 1.0]), 0.1)
    assert np.isnan(constant_other["pearson"])


def test_summary() -> None:
    """Deduplicate batch names across a bin and tier."""
    nodes = _nodes([("N0001", "A", 100, 3), ("N0002", "B", 100, 4)]).assign(tier="B", n_batches=2)
    batches = pd.DataFrame(
        {"node_id": ["N0001", "N0001", "N0002", "N0002"], "batch": ["b1", "b2", "b1", "b3"]}
    )
    assert list(atlas.summary_table(nodes, batches).itertuples(index=False, name=None)) == [
        (100, "B", 2, 7, 4, 3),
    ]


def test_basis() -> None:
    """Check weighted centre, singular variance, sign, projection and rank."""
    values = np.array([[0.0, 0.0], [4.0, 0.0], [1.0, 2.0], [1.0, -2.0]])
    centre, basis, singular = atlas.weighted_basis(values, np.array([1.0, 3.0, 4.0, 4.0]), 2)
    np.testing.assert_allclose(centre, [1.6666666666666667, 0.0], atol=1e-14)
    np.testing.assert_allclose(basis, [[0.0, 1.0], [1.0, 0.0]], atol=1e-14)
    assert (singular[0] ** 2 / (singular**2).sum()) == pytest.approx(0.5853658536585366)
    np.testing.assert_allclose(
        atlas.project(np.array([[3.0, 4.0]]), centre, basis), [[4.0, 1.3333333333333333]]
    )
    line = np.array([[0.0, 0.0], [2.0, -2.0]])
    _, tied, _ = atlas.weighted_basis(line, np.ones(2), 1)
    np.testing.assert_allclose(tied, [[0.7071067811865475, -0.7071067811865475]])
    with pytest.raises(DataContractError, match="rank below k"):
        atlas.weighted_basis(line, np.ones(2), 2)
    axes = np.diag([1.0, 1.0, 1.0, 2.0**-35])
    _, basis, _ = atlas.weighted_basis(np.vstack([axes, -axes]), np.ones(8), 4)
    assert basis.shape == (4, 4)
    axes[3, 3] = 0.0
    with pytest.raises(DataContractError, match="rank below k: k=4, rank=3"):
        atlas.weighted_basis(np.vstack([axes, -axes]), np.ones(8), 4)


def test_equality() -> None:
    """Compare content and metadata while ignoring commit and equating NaNs."""
    original = anndata.AnnData(
        np.array([[1.0, np.nan]]),
        obs=pd.DataFrame({"label": np.array(["A"], dtype=object)}, index=["n"]),
        var=pd.DataFrame({"score": [1.0, 2.0], "flag": [True, False]}, index=["a", "b"]),
        layers={"se": np.array([[np.nan, 1.0]])},
        uns={"atlas": {"git_commit": "a", "width": 50.0}},
    )
    copy = original.copy()
    assert atlas.node_tables_equal(original, copy)
    copy.uns["atlas"]["git_commit"] = "b"
    assert atlas.node_tables_equal(original, copy)
    copy.layers["se"][0, 1] = 3.0
    assert not atlas.node_tables_equal(original, copy)
    copy = original.copy()
    copy.uns["atlas"]["width"] = 25.0
    assert not atlas.node_tables_equal(original, copy)
    copy = original.copy()
    copy.var = copy.var.iloc[::-1]
    assert not atlas.node_tables_equal(original, copy)
    copy = original.copy()
    copy.obs["label"] = copy.obs["label"].astype("category")
    assert atlas.node_tables_equal(original, copy)
    copy = original.copy()
    copy.X[0, 0] = 2.0
    assert not atlas.node_tables_equal(original, copy)
    copy = original.copy()
    copy.obs.loc["n", "label"] = "B"
    assert not atlas.node_tables_equal(original, copy)
    copy = original.copy()
    del copy.layers["se"]
    assert not atlas.node_tables_equal(original, copy)
    copy = original.copy()
    copy.layers["extra"] = original.layers["se"].copy()
    assert not atlas.node_tables_equal(original, copy)
    copy = original.copy()
    copy.var["score"] = ["1.0", "2.0"]
    assert not atlas.node_tables_equal(original, copy)
    copy = original.copy()
    copy.var["flag"] = [1, 0]
    assert not atlas.node_tables_equal(original, copy)
    copy = original.copy()
    copy.var.loc["a", "score"] = np.nan
    assert not atlas.node_tables_equal(copy, original)
    assert not atlas.node_tables_equal(original, copy)
    copy = original.copy()
    del copy.uns["atlas"]
    assert not atlas.node_tables_equal(original, copy)
    assert not atlas.node_tables_equal(copy, original)
