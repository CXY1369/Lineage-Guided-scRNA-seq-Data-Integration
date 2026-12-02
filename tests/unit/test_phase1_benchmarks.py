"""Test the 0d2a.2 benchmark inputs and script on a synthetic root (design r2 §2-§4).

The root is built here, not from ``test_endpoint.py``'s fixture: it needs QC-failing,
unassigned and special cells, a non-window batch and embryo, a V6-only gene, a
three-window AB group and unequal embryo weight sums.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from lgi import anchors as anchor_module
from lgi import pseudobulk
from lgi.b1 import fit_b1, fit_b1g, founder_group, predict_b1, predict_b1g
from lgi.benchmark import MethodOutput
from lgi.benchmark_inputs import log_cp10k_columns, side_cells, window_members
from lgi.errors import DataContractError
from scripts import phase1_benchmarks as bench
from scripts import phase1_d7 as driver

GENES = ["e1", "e2", "v1", "v2", "s1", "s2", "s3"]
LOADED = ["e1", "e2", "v1", "v2"]  # evaluation genes e1, e2, v2; V6 genes v1, v2
EVAL = np.array([True, True, False, True])
SIGMA = 0.5  # target noise SD
SIGMA_SOURCE = 0.7  # source noise SD; the divisor must not use it
TABLE_RTOL = 1e-9  # the tables carry 10 significant digits
# Two cl rows recomputed by hand by both reviewers of the prototype (synthesis C4):
# (d2_m, d2_b1, d2_b1g); B1g differs from B1 in U2/b1
PINNED = {
    ("U1", "b1"): (0.6843141579, 1.2592297416, 1.2592297416),
    ("U2", "b1"): (0.6158259741, 4.6136215024, 4.8848701042),
}
CL_UNITS = {"U1": "ABal|ABar", "U2": "ABpl", "U3": "ABpr", "U4": "Caa", "U5": "Cap"}
TC_UNITS = {"T1": "ABa", "T2": "ABp", "T3": "EMS", "T4": "P2"}
AXIS = {"ABal": 10, "ABar": 10, "ABpl": 20, "ABpr": 30, "Caa": 40, "Cap": 50}
C_SHIFT = 8  # Large C cells: 8x counts on e1, s1, s2; the s genes set B1g's group prior


# r2.2 FX15: V6 candidates not expressed in a segment are excluded there and counted
# (real data: 12 in cl, 22 in tc). x1-x3 are in no h5ad file and expressed nowhere.
# A per-segment difference would need a gene the segment loads, which would change the
# tc inputs that other tests pin, so both segments exclude three. r2.3 FX31: three, not
# two, so the excluded count differs from the V6 gene count (2) and a swap is seen.
EXCLUDED_V6 = [
    {
        "wbgene": "x1",
        "in_cl": False,
        "in_tc": False,
        "expressed_cl": False,
        "expressed_tc": False,
        "eval_reason": "v6_candidate",
        "group_cl": "",
        "group_tc": "",
    },
    {
        "wbgene": "x2",
        "in_cl": False,
        "in_tc": False,
        "expressed_cl": False,
        "expressed_tc": False,
        "eval_reason": "v6_candidate",
        "group_cl": "",
        "group_tc": "",
    },
    {
        "wbgene": "x3",
        "in_cl": False,
        "in_tc": False,
        "expressed_cl": False,
        "expressed_tc": False,
        "eval_reason": "v6_candidate",
        "group_cl": "",
        "group_tc": "",
    },
]
EXCLUDED = {"cl": 3, "tc": 3}


def _obs(obs_id, dataset, embryo, stage, label, kind="lineage", qc=True, label_set=None):
    # Large batches are not embryos (as in the real data); Cole and Tintori use the embryo
    return {
        "obs_id": obs_id,
        "dataset": dataset,
        "embryo_id": f"emb_{obs_id}" if dataset == "large" else embryo,
        "batch": embryo,
        "stage_nominal": stage,
        "label_raw": label,
        "label_set": label if label_set is None else label_set,
        "label_kind": kind,
        "cells_per_library": 1,
        "qc_pass": qc,
        "large_time_valid": True,
        "large_smoothed_embryo_time": 50.0,
    }


def _specs(thin_u3: bool) -> dict[str, list[dict[str, object]]]:
    cole = []
    for embryo, labels in (
        ("31.1", ["ABal", "ABar", "ABpl", "ABpr", "Caa", "Cap"]),
        ("31.2", ["ABal", "ABpl", "ABpr", "Caa", "Cap"]),
    ):
        cole += [_obs(f"cl_{embryo}_{lab}", "cole", embryo, "28", lab) for lab in labels]
    cole.append(_obs("cl_40_ABpl", "cole", "40", "28", "ABpl"))  # incomplete embryo
    cole.append(_obs("cl_31.1_qcfail", "cole", "31.1", "28", "ABpl", qc=False))
    for embryo in ("c1", "c2", "c3"):
        cole += [_obs(f"tc_{embryo}_{lab}", "cole", embryo, "4", lab) for lab in TC_UNITS.values()]
    cole.append(_obs("tc_c9_ABa", "cole", "c9", "4", "ABa"))  # incomplete embryo
    tintori = []
    for embryo in ("t1", "t2"):
        tintori += [
            _obs(f"t_{embryo}_{lab}", "tintori", embryo, "4-cell", lab) for lab in TC_UNITS.values()
        ]
    tintori.append(_obs("t_t3_AB", "tintori", "t3", "2-cell", "AB"))
    large = []
    layout = {
        "ABal": ["b1", "b2", "b3"],
        "ABar": ["b1", "b2"],
        "ABpl": ["b1", "b2", "b3"],
        "ABpr": (["b1"] if thin_u3 else ["b1", "b1"]) + ["b2"],
        "Caa": ["b1", "b1", "b2", "b2"],
        "Cap": ["b1", "b2", "b2"],
    }
    for label, batches in layout.items():
        large += [_obs(f"L_{label}_{i}", "large", b, "", label) for i, b in enumerate(batches)]
    large.append(_obs("L_ABpl_b4", "large", "b4", "", "ABpl"))  # batch outside the windows
    large.append(_obs("L_ABal_inelig", "large", "b1", "", "ABal"))  # not eligible
    large += [_obs(f"L_un_{i}", "large", "b4", "", "", kind="unassigned") for i in range(3)]
    large.append(_obs("L_special", "large", "b2", "", "", kind="special", label_set="Z2|Z3"))
    large.append(_obs("L_qcfail", "large", "b1", "", "ABpl", qc=False))
    return {"cole": cole, "tintori": tintori, "large": large}


def _adata(
    rows: list[dict[str, object]], rng: np.random.Generator, copy_from=None, shift=None
) -> anndata.AnnData:
    obs = pd.DataFrame(rows).set_index("obs_id")
    obs.index.name = None
    counts = rng.poisson(lam=rng.uniform(2, 12, size=len(GENES)), size=(len(obs), len(GENES))) + 1
    if copy_from is not None:  # unassigned Large cells copy a U1 Cole library's counts
        for target_index, values in copy_from:
            counts[target_index] = values
    if shift is not None:  # Large C cells: C_SHIFT times the counts of e1, s1 and s2
        counts[np.ix_(shift, [0, 4, 5])] *= C_SHIFT
    for column in (
        "dataset",
        "embryo_id",
        "batch",
        "stage_nominal",
        "label_raw",
        "label_set",
        "label_kind",
    ):
        obs[column] = pd.Categorical(obs[column].astype(str))
    # a var frame with no columns makes anndata read a deprecated pandas option
    var = pd.DataFrame({"ws290_name": pd.Categorical(GENES)}, index=GENES)
    # CSR int32 counts, as in the real h5ad files
    return anndata.AnnData(X=sparse.csr_matrix(counts.astype(np.int32)), obs=obs, var=var)


def _root(tmp_path: Path, *, thin_u3: bool = False) -> Path:
    root = tmp_path / "root"
    for sub in ("expr0c2", "census0c1", "timing", "h5ad"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    specs = _specs(thin_u3)
    rng = np.random.default_rng(11)
    cole = _adata(specs["cole"], rng)
    tintori = _adata(specs["tintori"], rng)
    source_row = cole.X[cole.obs_names.get_loc("cl_31.2_ABal")].toarray().ravel()
    names = [row["obs_id"] for row in specs["large"]]
    copies = [(names.index(f"L_un_{i}"), source_row) for i in range(3)]
    c_cells = np.array([row["label_set"] in {"Caa", "Cap"} for row in specs["large"]])
    large = _adata(specs["large"], rng, copy_from=copies, shift=c_cells)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=pd.errors.Pandas4Warning)
        for name, adata in (("cole", cole), ("tintori", tintori), ("large", large)):
            adata.write_h5ad(root / "h5ad" / f"{name}.h5ad")
    flags = {"in_cl": True, "in_tc": True, "expressed_cl": True, "expressed_tc": True}
    reasons = {
        "e1": "held_out",
        "e2": "held_out",
        "v1": "v6_candidate",
        "v2": "v6_candidate;held_out",
    }
    pd.DataFrame(
        [
            {
                "wbgene": g,
                **flags,
                "eval_reason": reasons.get(g, ""),
                "group_cl": "estimation" if g.startswith("s") else "evaluation",
                "group_tc": "estimation" if g.startswith("s") else "evaluation",
            }
            for g in GENES
        ]
        + EXCLUDED_V6
    ).to_csv(root / "expr0c2/gene_groups.tsv", sep="\t", index=False)
    cl_rows = [
        {
            "unit_id": u,
            "cells": c,
            "stage_a": "28",
            "stage_b": "",
            "p3_complete_embryos_a": "31.1;31.2",
            "p3_complete_embryos_b": "",
        }
        for u, c in CL_UNITS.items()
    ]
    tc_rows = [
        {
            "unit_id": u,
            "cells": c,
            "stage_a": "4-cell",
            "stage_b": "4",
            "p3_complete_embryos_a": "t1;t2",
            "p3_complete_embryos_b": "c1;c2;c3",
        }
        for u, c in TC_UNITS.items()
    ]
    other_stage = {**cl_rows[0], "stage_a": "24"}  # a unit-window row that is not an anchor
    pd.DataFrame([*cl_rows, other_stage]).to_csv(
        root / "census0c1/unitwin_cole_large.tsv", sep="\t", index=False
    )
    # r2.10 FX69 (Gemini r2.9 GM61): as U0073 and U0076 in the real table, a row that differs
    # from an anchor in stage_b only
    other_stage_b = {**tc_rows[0], "stage_b": "8"}
    pd.DataFrame([*tc_rows, other_stage_b]).to_csv(
        root / "census0c1/unitwin_tintori_cole.tsv", sep="\t", index=False
    )
    pd.DataFrame(
        [
            {
                "segment": "cl",
                "unit_id": r["unit_id"],
                "stage_a": "28",
                "stage_b": "",
                "in_cl_candidate": True,
                "in_cl_with_sensitivity": True,
                "in_tc_primary": False,
            }
            for r in cl_rows
        ]
        + [
            {
                "segment": "tc",
                "unit_id": r["unit_id"],
                "stage_a": "4-cell",
                "stage_b": "4",
                "in_cl_candidate": False,
                "in_cl_with_sensitivity": False,
                "in_tc_primary": True,
            }
            for r in tc_rows
        ]
    ).to_csv(root / "expr0c2/anchor_sets.tsv", sep="\t", index=False)
    pd.DataFrame(
        [
            {"segment": s, "dataset": d, "anchor_set": a, "wbgene": g, "sigma": sd}
            for s, a, ds in (
                ("cl", "candidate", ("cole", "large")),
                ("tc", "primary", ("tintori", "cole")),
            )
            for d, sd in zip(ds, (SIGMA_SOURCE, SIGMA), strict=True)
            for g in GENES
        ]
    ).to_csv(root / "expr0c2/noise_ceiling.tsv", sep="\t", index=False)
    large_obs = anchor_module.observations(large.obs.copy())
    eligibility = pd.DataFrame(
        [
            {"unit_id": u, "stage_a": "28", "obs_id": o, "eligible_b": o != "L_ABal_inelig"}
            for u, cells in CL_UNITS.items()
            for o, lab, b in zip(
                large_obs["obs_id"], large_obs["label_set"], large_obs["batch"], strict=True
            )
            if lab in cells.split("|") and b != "b4"
        ]
    )
    eligibility.to_csv(root / "census0c1/large_eligibility_cole_large.tsv", sep="\t", index=False)

    def table(adata, rows, side, elig=None):
        obs = anchor_module.observations(adata.obs.copy())
        records = []
        for row in rows:
            meta, values = pseudobulk.replicate_pseudobulks(row, side, obs, adata, eligibility=elig)
            for i, m in meta.iterrows():
                records.append(
                    {
                        "unit_id": row["unit_id"],
                        "stage_a": row["stage_a"],
                        "stage_b": row["stage_b"],
                        "replicate": str(m["replicate"]),
                        **dict(zip(GENES, values[i], strict=True)),
                    }
                )
        return pd.DataFrame(records)

    table(cole, cl_rows, "a").to_csv(root / "expr0c2/pseudobulk_cl_cole.tsv", sep="\t", index=False)
    table(large, cl_rows, "b", eligibility).to_csv(
        root / "expr0c2/pseudobulk_cl_large.tsv", sep="\t", index=False
    )
    table(tintori, tc_rows, "a").to_csv(
        root / "expr0c2/pseudobulk_tc_tintori.tsv", sep="\t", index=False
    )
    table(cole, tc_rows, "b").to_csv(root / "expr0c2/pseudobulk_tc_cole.tsv", sep="\t", index=False)
    pd.DataFrame(
        [
            {"stage_nominal": "28", "cell": c, "time_lo": t - 1, "time_hi": t + 1}
            for c, t in AXIS.items()
        ]
    ).to_csv(root / "timing/intervals_cole.tsv", sep="\t", index=False)
    pd.DataFrame(
        [
            {"stage_nominal": "4-cell", "cell": c, "time_lo": 1, "time_hi": 3}
            for c in TC_UNITS.values()
        ]
    ).to_csv(root / "timing/intervals_tintori.tsv", sep="\t", index=False)
    return root


def _read(root: Path, name: str) -> anndata.AnnData:
    return anndata.read_h5ad(root / f"h5ad/{name}.h5ad")


@pytest.fixture(scope="module")
def root(tmp_path_factory) -> Path:
    """Build the shared synthetic root (read-only tests use it)."""
    return _root(tmp_path_factory.mktemp("bench"))


@pytest.fixture(scope="module")
def cl(root: Path) -> dict[str, object]:
    """Build the cl segment's inputs as the script does."""
    return bench._segment_inputs(root, "cl")


@pytest.fixture(scope="module")
def tc(root: Path) -> dict[str, object]:
    """Build the tc segment's inputs as the script does."""
    return bench._segment_inputs(root, "tc")


def _table(root: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(
        root / f"expr0c2/{name}",
        sep="\t",
        dtype={"replicate": str, "stage_b": str},
        keep_default_na=False,
    )


# --- inputs (design r2 section 2) ---


def test_the_donor_pool_is_every_qc_passing_cell_and_windows_follow_the_pseudobulk_rule(cl) -> None:
    """r2 §2 rows and windows: every QC-passing cell is a donor; non-window cells weigh 0."""
    target, source = cl["target"], cl["source"]
    ids = dict(zip(target.obs_id, target.window, strict=True))
    assert "L_qcfail" not in ids and "cl_31.1_qcfail" not in set(source.obs_id)
    for outside in ("L_un_0", "L_un_1", "L_un_2", "L_special", "L_ABpl_b4", "L_ABal_inelig"):
        assert ids[outside] == ""
    assert len(target) == 24  # 18 window cells, b4, the ineligible cell, 3 unassigned, 1 special
    assert ids["L_ABal_0"] == "U1" and ids["L_ABar_1"] == "U1" and ids["L_Caa_3"] == "U4"
    assert dict(zip(source.obs_id, source.window, strict=True))["cl_40_ABpl"] == ""
    assert np.all(target.weight[target.window != ""] == 1.0)  # Large members weigh 1 each
    assert np.all(target.weight[target.window == ""] == 0) and np.all(
        source.weight[source.window == ""] == 0
    )
    labels = dict(zip(target.obs_id, target.labels, strict=True))
    assert labels["L_un_0"] == "" and labels["L_special"] == "" and labels["L_ABpl_b4"] == "ABpl"


def test_source_weights_are_two_level_and_give_d7s_source_mean(cl) -> None:
    """r2 §2 weights: w_i / W_e / E_u reproduces the driver's source mean."""
    source = cl["source"]
    weight = dict(zip(source.obs_id, source.weight, strict=True))
    assert (weight["cl_31.1_ABal"], weight["cl_31.1_ABar"], weight["cl_31.2_ABal"]) == (
        0.25,
        0.25,
        0.5,
    )
    config = cl["config"]
    columns = [list(config["genes"]).index(g) for g in LOADED]
    for i, unit in enumerate(config["anchors"]["unit_id"].astype(str)):
        w = source.weight * (source.window == unit)
        assert w.sum() == pytest.approx(1.0)
        np.testing.assert_allclose(
            w @ source.expression, config["draw"].source_means[i, columns], rtol=0, atol=1e-12
        )


@pytest.mark.parametrize("segment", ["cl", "tc"])
def test_each_rows_target_is_the_frozen_pseudobulk(segment, root, cl, tc) -> None:
    """r2 §2 weights: each row's weighted target equals the frozen pseudobulk."""
    inputs = cl if segment == "cl" else tc
    target = inputs["target"]
    frozen = _table(
        root, "pseudobulk_cl_large.tsv" if segment == "cl" else "pseudobulk_tc_cole.tsv"
    )
    assert len(frozen) == 12
    for row in frozen.itertuples(index=False):
        in_row = (target.window == row.unit_id) & (target.replicate == row.replicate)
        z = (target.weight[in_row] / target.weight[in_row].sum()) @ target.expression[in_row]
        np.testing.assert_allclose(z, [getattr(row, g) for g in LOADED], rtol=0, atol=1e-12)


def test_an_observation_in_two_windows_raises(root) -> None:
    """r2 §2 windows: an observation selected by two windows raises."""
    adata = _read(root, "cole")
    rows = [
        {"unit_id": "X", "cells": "ABal", "stage_a": "28", "p3_complete_embryos_a": "31.1;31.2"},
        {
            "unit_id": "Y",
            "cells": "ABal|ABar",
            "stage_a": "28",
            "p3_complete_embryos_a": "31.1;31.2",
        },
    ]
    with pytest.raises(DataContractError, match="is in windows X and Y"):
        side_cells(
            adata, anchor_module.observations(adata.obs.copy()), rows, "a", LOADED, role="source"
        )


def test_side_cells_refuse_inconsistent_members_and_absent_genes(root) -> None:
    """r2 §2: members must be QC-passing and agree on replicate; every gene must exist."""
    adata = _read(root, "cole")
    rows = [
        {"unit_id": "U2", "cells": "ABpl", "stage_a": "28", "p3_complete_embryos_a": "31.1;31.2"}
    ]
    obs = anchor_module.observations(adata.obs.copy())
    moved = obs.copy()
    moved.loc[moved["obs_id"].eq("cl_31.1_ABpl"), "embryo_id"] = "31.2"
    with pytest.raises(DataContractError, match="disagree with their replicate"):
        side_cells(adata, moved, rows, "a", LOADED, role="source")
    passed = adata.obs.copy()
    passed["qc_pass"] = True
    with pytest.raises(DataContractError, match="not QC-passing"):
        side_cells(adata, anchor_module.observations(passed), rows, "a", LOADED, role="source")
    with pytest.raises(DataContractError, match="has no genes"):
        side_cells(adata, obs, rows, "a", [*LOADED, "absent"], role="source")


def test_chunked_log_cp10k_equals_the_pseudobulk_transform(root) -> None:
    """r2 §2: chunked column reads equal log_cp10k, dense and sparse."""
    adata = _read(root, "large")
    assert sparse.isspmatrix_csr(adata.X)
    ids = list(reversed(adata.obs_names[:9]))
    expected = pseudobulk.log_cp10k(adata, ids)[:, [0, 2, 3]]
    np.testing.assert_array_equal(log_cp10k_columns(adata, ids, [0, 2, 3], chunk=4), expected)
    backed = anndata.read_h5ad(root / "h5ad/large.h5ad", backed="r")
    try:
        np.testing.assert_array_equal(log_cp10k_columns(backed, ids, [0, 2, 3], chunk=2), expected)
    finally:
        backed.file.close()
    adata.X = adata.X.toarray()
    np.testing.assert_array_equal(log_cp10k_columns(adata, ids, [0, 2, 3], chunk=2), expected)
    with pytest.raises(DataContractError, match="repeated"):
        log_cp10k_columns(adata, [ids[0], ids[0]], [0])
    empty = anndata.AnnData(
        X=np.array([[0.0, 0.0], [1.0, 2.0]], dtype=np.float32),
        obs=pd.DataFrame({"qc_pass": [True, True]}, index=["o1", "o2"]),
        var=pd.DataFrame({"ws290_name": pd.Categorical(["g1", "g2"])}, index=["g1", "g2"]),
    )
    with pytest.raises(DataContractError, match="not positive"):
        log_cp10k_columns(empty, ["o2", "o1"], [0])
    empty.X = np.array([[np.nan, 1.0], [1.0, 2.0]], dtype=np.float32)  # r2.10 FX70, GM62
    with pytest.raises(DataContractError, match="not positive"):
        log_cp10k_columns(empty, ["o1"], [0])
    empty.X = np.array([[np.inf, 1.0], [1.0, 2.0]], dtype=np.float32)  # r2.11 FX74, GM71
    with pytest.raises(DataContractError, match="not positive"):
        log_cp10k_columns(empty, ["o1"], [1])
    for row in ([0.0, 0.0], [np.inf, 1.0]):  # r2.12 FX81 (claude-sub r2.11 Z5): the CSR path
        empty.X = sparse.csr_matrix(np.array([row, [1.0, 2.0]], dtype=np.float32))
        with pytest.raises(DataContractError, match="not positive"):
            log_cp10k_columns(empty, ["o1"], [1])


def test_inputs_refuse_bad_ids_positions_eligibility_and_roles(root) -> None:
    """r2 §2 guards (r2.1 FX3, FX4): bad ids, positions, chunk, eligibility and role.

    An absent id, a gene position outside the matrix or not one-dimensional, a chunk
    below 1, a Large window without eligibility and an unknown side role each raise.
    """
    large = _read(root, "large")
    first = [str(large.obs_names[0])]
    with pytest.raises(DataContractError, match="absent from AnnData"):
        log_cp10k_columns(large, ["no_such_cell"], [0])
    for positions in ([-1], [len(GENES)]):
        with pytest.raises(DataContractError, match="gene positions must lie in"):
            log_cp10k_columns(large, first, positions)
    for chunk in (0, -1):  # r2.2 FX18: a negative chunk would read nothing
        with pytest.raises(DataContractError, match="chunk must be at least 1"):
            log_cp10k_columns(large, first, [0], chunk=chunk)
    with pytest.raises(DataContractError, match="gene positions must lie in"):
        log_cp10k_columns(large, first, [[0, 1]])  # r2.2 FX18: positions are one-dimensional
    obs = anchor_module.observations(large.obs.copy())
    with pytest.raises(DataContractError, match="require eligibility"):
        window_members({"unit_id": "U2", "cells": "ABpl", "stage_a": "28"}, "b", obs)
    cole = _read(root, "cole")
    rows = [
        {"unit_id": "U2", "cells": "ABpl", "stage_a": "28", "p3_complete_embryos_a": "31.1;31.2"}
    ]
    cole_obs = anchor_module.observations(cole.obs.copy())
    with pytest.raises(DataContractError, match="invalid dataset values"):  # FX70, GM64
        window_members(rows[0], "a", cole_obs.assign(dataset="other"))
    with pytest.raises(DataContractError, match="Unknown side role"):
        side_cells(cole, cole_obs, rows, "a", LOADED, role="donor")


def test_window_members_match_replicate_pseudobulks_counts(root) -> None:
    """r2 §2: window_members selects what replicate_pseudobulks counts."""
    adata = _read(root, "cole")
    obs = anchor_module.observations(adata.obs.copy())
    row = {
        "unit_id": "U1",
        "cells": "ABal|ABar",
        "stage_a": "28",
        "p3_complete_embryos_a": "31.1;31.2",
    }
    members = window_members(row, "a", obs)
    meta, _ = pseudobulk.replicate_pseudobulks(row, "a", obs, adata)
    counted = members.groupby("replicate")["weight"].agg(["size", "sum"]).reset_index()
    assert counted["replicate"].tolist() == meta["replicate"].tolist()
    assert (
        counted["size"].tolist() == meta["n_obs"].tolist()
        and counted["sum"].tolist() == meta["weight_sum"].tolist()
    )


# --- the script (design r2 section 3) ---


def test_survival_deletes_each_d7_replicate_from_its_own_side(cl, monkeypatch) -> None:
    """r2 §3 survival: a source deletion removes source libraries; an absent label raises.

    r2.1 FX5: the counts need no expression, so no deletion copies an expression column.
    """
    from dataclasses import replace

    from lgi.benchmark import drop_replicate

    widths: list[int] = []
    # r2.2 FX17: give both sides a feature column, so a view that keeps features is seen
    featured = {
        **cl,
        **{
            side: replace(cl[side], features=np.ones((len(cl[side].obs_id), 1)))
            for side in ("source", "target")
        },
    }

    def spy(cells, label):
        widths.append(cells.expression.shape[1] + cells.features.shape[1])
        return drop_replicate(cells, label)

    with monkeypatch.context() as patch:
        patch.setattr(bench, "drop_replicate", spy)
        survival = bench._survival(featured, "cl")
    assert survival == "full:5:10|31.1:5:10|31.2:5:10|b1:1:1|b2:1:1|b3:4:6"
    assert len(widths) == 5 and set(widths) == {0}
    thinned = {**cl, "source": cl["source"].take(cl["source"].obs_id != "cl_31.2_Cap")}
    # U5's only source library is then embryo 31.1's, so deleting 31.1 loses U5
    assert bench._survival(thinned, "cl") == "full:5:10|31.1:4:9|31.2:5:10|b1:1:1|b2:1:1|b3:4:6"
    with pytest.raises(DataContractError, match="b3 is absent from the target"):
        bench._survival({**cl, "target": drop_replicate(cl["target"], "b3")}, "cl")


def _expression(source, donors, *, seed):
    return MethodOutput("expression", source.expression)


def _coordinates(source, donors, *, seed):
    return MethodOutput("coordinates", source.expression, donors.expression)


def _seeded(source, donors, *, seed):
    return MethodOutput("expression", source.expression + seed)


def _failing(source, donors, *, seed):
    raise RuntimeError("boom")


def _writing(source, donors, *, seed):  # r2.10 FX66: writes its input, then fails
    source.expression[:] = 0
    raise RuntimeError("boom")


def _run(root: Path, benchmarks) -> dict[str, pd.DataFrame]:
    bench.run(root, benchmarks)
    out = root / bench.OUTPUT
    return {
        name: pd.read_csv(out / name, sep="\t", keep_default_na=False, dtype={"replicate": str})
        for name in ("benchmarks.tsv", "benchmark_rows.tsv", "benchmark_v6.tsv")
    }


def _loao_p(root: Path, segment: str) -> dict[str, dict[str, np.ndarray]]:
    """B1 and B1g leave-one-window-out predictions on the evaluation genes.

    Fitted here with ``lgi.b1`` from the frozen pseudobulk tables, not taken from the
    script (r2.1 FX2): window means over replicates, replicate counts, estimation genes
    s1-s3, founder groups, and the source and target noise SDs.
    """
    if segment == "cl":
        units, names = CL_UNITS, ("pseudobulk_cl_cole.tsv", "pseudobulk_cl_large.tsv")
    else:
        units, names = TC_UNITS, ("pseudobulk_tc_tintori.tsv", "pseudobulk_tc_cole.tsv")
    source, target = (_table(root, name) for name in names)
    windows = list(units)
    x, z = (
        np.array([t.loc[t["unit_id"].eq(u), GENES].to_numpy(float).mean(axis=0) for u in windows])
        for t in (source, target)
    )
    n_s, n_t = (
        np.array([float(t["unit_id"].eq(u).sum()) for u in windows]) for t in (source, target)
    )
    groups = np.array([founder_group(units[u].split("|")[0]) for u in windows])
    estimation = np.array([g.startswith("s") for g in GENES])
    sd_s, sd_t = np.full(len(GENES), SIGMA_SOURCE), np.full(len(GENES), SIGMA)
    scored = [GENES.index(g) for g, keep in zip(LOADED, EVAL, strict=True) if keep]
    out: dict[str, dict[str, np.ndarray]] = {"B1": {}, "B1g": {}}
    for i, unit in enumerate(windows):
        fold = [j for j in range(len(windows)) if j != i]
        args = (estimation, sd_s, sd_t, n_s[fold], n_t[fold])
        b1 = fit_b1(x[fold], z[fold], *args)
        b1g = fit_b1g(x[fold], z[fold], groups[fold], *args)
        out["B1"][unit] = predict_b1(b1, x[i : i + 1])[0][scored]
        out["B1g"][unit] = predict_b1g(b1g, x[i : i + 1], groups[i : i + 1])[0][scored]
    return out


def _hand_rows(root: Path, inputs, segment: str, predict) -> list[tuple]:
    """(window, replicate, d2_m, d2_b1, d2_b1g, k, m_eff) by hand from the frozen tables.

    ``predict(window, replicate, k)`` returns the method's window prediction and m_eff.
    """
    frozen = _table(
        root, "pseudobulk_cl_large.tsv" if segment == "cl" else "pseudobulk_tc_cole.tsv"
    )
    p = _loao_p(root, segment)
    rows = []
    counts = frozen.groupby("unit_id").size().to_dict()
    for row in frozen.sort_values(["unit_id", "replicate"]).itertuples(index=False):
        others = counts[row.unit_id] - 1
        target = inputs["target"]
        n_other = int(((target.window == row.unit_id) & (target.replicate != row.replicate)).sum())
        if n_other < (2 if segment == "cl" else 1) or others < 1:
            continue
        z = np.array([getattr(row, g) for g in LOADED])[EVAL]
        k = min(5 if segment == "cl" else 2, n_other)
        y, m_eff = predict(row.unit_id, row.replicate, k)
        rows.append(
            (
                row.unit_id,
                row.replicate,
                float(((z - y[EVAL]) ** 2).sum()),
                float(((z - p["B1"][row.unit_id]) ** 2).sum()),
                float(((z - p["B1g"][row.unit_id]) ** 2).sum()),
                k,
                m_eff,
            )
        )
    return rows


def _r(rows, column: int) -> float:
    per = pd.Series([r[0] for r in rows]).value_counts().to_dict()
    num = sum(r[column] / per[r[0]] for r in rows)
    den = sum(3 * SIGMA**2 / per[r[0]] for r in rows)
    return num / den


def _r_descriptive(rows) -> float:
    """Return the descriptive ratio: each row's divisor carries the factor 1 + 1/m."""
    per = pd.Series([r[0] for r in rows]).value_counts().to_dict()
    num = sum(r[2] / per[r[0]] for r in rows)
    den = sum(3 * SIGMA**2 * (1 + 1 / r[6]) / per[r[0]] for r in rows)
    return num / den


def _check_summary(row, *, kind, seed, rows, windows, k_max, floor, hand) -> None:
    """Every column of one benchmarks.tsv row against the hand rows."""
    assert (row["status"], row["reason"], row["kind"]) == ("computed", "", kind)
    assert [int(row[c]) for c in ("seed", "rows", "windows", "k_max", "floor")] == [
        seed,
        rows,
        windows,
        k_max,
        floor,
    ]
    r_m, r_b1, r_b1g = (_r(hand, column) for column in (2, 3, 4))
    for name, value in (
        ("r_m", r_m),
        ("r_b1", r_b1),
        ("r_b1g", r_b1g),
        ("contrast_b1", r_m - r_b1),
        ("contrast_b1g", r_m - r_b1g),
        ("r_descriptive", _r_descriptive(hand)),
    ):
        assert float(row[name]) == pytest.approx(value, rel=TABLE_RTOL), name


def _check_rows(got, hand) -> None:
    """Every column of benchmark_rows.tsv against the hand rows, in order."""
    assert got[["window", "replicate"]].values.tolist() == [[r[0], r[1]] for r in hand]
    np.testing.assert_allclose(
        got[["d2_m", "d2_b1", "d2_b1g"]].to_numpy(float), [r[2:5] for r in hand], rtol=TABLE_RTOL
    )
    assert got["k"].astype(int).tolist() == [r[5] for r in hand]
    np.testing.assert_allclose(got["m_eff"].to_numpy(float), [r[6] for r in hand], rtol=TABLE_RTOL)


def test_the_expression_method_scores_match_a_hand_computation(tmp_path) -> None:
    """r2 §3 scoring and survival, by hand from the frozen tables."""
    root = _root(tmp_path)
    tables = _run(root, [bench.Benchmark("expr", _expression, 7)])
    inputs = bench._segment_inputs(root, "cl")
    config = inputs["config"]
    columns = [list(config["genes"]).index(g) for g in LOADED]
    units = list(config["anchors"]["unit_id"].astype(str))
    hand = _hand_rows(
        root,
        inputs,
        "cl",
        lambda u, b, k: (config["draw"].source_means[units.index(u), columns], np.inf),
    )
    assert [(r[0], r[1]) for r in hand] == [
        ("U1", "b1"),
        ("U1", "b2"),
        ("U1", "b3"),
        ("U2", "b1"),
        ("U2", "b2"),
        ("U2", "b3"),
        ("U3", "b2"),
        ("U4", "b1"),
        ("U4", "b2"),
        ("U5", "b1"),
    ]
    got = tables["benchmark_rows.tsv"].query("segment == 'cl'")
    _check_rows(got, hand)
    for (window, replicate), values in PINNED.items():
        pinned = got.loc[got["window"].eq(window) & got["replicate"].eq(replicate)]
        np.testing.assert_allclose(
            pinned[["d2_m", "d2_b1", "d2_b1g"]].to_numpy(float)[0], values, rtol=1e-8
        )
    row = tables["benchmarks.tsv"].query("segment == 'cl'").iloc[0]
    _check_summary(row, kind="expression", seed=7, rows=10, windows=5, k_max=5, floor=2, hand=hand)
    assert not np.allclose([r[3] for r in hand], [r[4] for r in hand])  # B1g is not B1 here
    assert row["survival"] == "full:5:10|31.1:5:10|31.2:5:10|b1:1:1|b2:1:1|b3:4:6"
    tc_inputs = bench._segment_inputs(root, "tc")
    tc_config = tc_inputs["config"]
    tc_columns = [list(tc_config["genes"]).index(g) for g in LOADED]
    tc_units = list(tc_config["anchors"]["unit_id"].astype(str))
    tc_hand = _hand_rows(
        root,
        tc_inputs,
        "tc",
        lambda u, b, k: (tc_config["draw"].source_means[tc_units.index(u), tc_columns], np.inf),
    )
    assert len(tc_hand) == 12
    _check_rows(tables["benchmark_rows.tsv"].query("segment == 'tc'"), tc_hand)
    tc_row = tables["benchmarks.tsv"].query("segment == 'tc'").iloc[0]
    _check_summary(
        tc_row, kind="expression", seed=7, rows=12, windows=4, k_max=2, floor=1, hand=tc_hand
    )
    assert tc_row["survival"] == "full:4:12|t1:4:12|t2:4:12|c1:4:8|c2:4:8|c3:4:8"


def test_the_coordinate_method_borrows_from_every_qc_passing_donor(tmp_path) -> None:
    """r2 §3 scoring with k-NN transfer over the full donor pool."""
    root = _root(tmp_path)
    fitted: list[set[str]] = []
    seeds: list[int] = []

    def method(source, donors, *, seed):
        fitted.append({str(name) for name in donors.replicate})
        seeds.append(seed)
        return _coordinates(source, donors, seed=seed)

    tables = _run(root, [bench.Benchmark("knn", method, 5)])
    assert set(seeds) == {5}
    inputs = bench._segment_inputs(root, "cl")
    source, target = inputs["source"], inputs["target"]
    # inductive fits: one per cl target replicate with a row, each without that replicate
    every = {str(name) for name in target.replicate}
    cl_fits = [seen for seen in fitted if seen <= every]
    assert sorted(sorted(every - seen) for seen in cl_fits) == [["b1"], ["b2"], ["b3"]]

    def predict(unit, replicate, k, window_only=False):
        donors = (target.replicate != replicate) & ((target.window != "") | (not window_only))
        d_expr, d_ids = target.expression[donors], target.obs_id[donors].astype(str)
        d_batch = target.replicate[donors].astype(str)
        libs = (source.window == unit) & (source.weight > 0)
        out = np.zeros(len(LOADED))
        share: dict[str, float] = {}  # each donor batch's share of the prediction
        for w, x in zip(source.weight[libs], source.expression[libs], strict=True):
            order = sorted(
                range(len(d_ids)), key=lambda j: (float(((d_expr[j] - x) ** 2).sum()), d_ids[j])
            )[:k]
            out += w * d_expr[order].mean(axis=0)
            for j in order:
                share[d_batch[j]] = share.get(d_batch[j], 0.0) + w / k
        return out, 1.0 / sum(value**2 for value in share.values())

    hand = _hand_rows(root, inputs, "cl", predict)
    assert all(np.isfinite(r[6]) and r[6] >= 1 for r in hand)
    assert len({round(r[6], 9) for r in hand}) > 1  # m_eff varies between rows here
    _check_rows(tables["benchmark_rows.tsv"].query("segment == 'cl'"), hand)
    # the unassigned cells copy a U1 library: a window-only donor pool scores differently
    narrow = _hand_rows(root, inputs, "cl", lambda u, b, k: predict(u, b, k, window_only=True))
    assert not np.allclose([r[2] for r in narrow], [r[2] for r in hand])
    row = tables["benchmarks.tsv"].query("segment == 'cl'").iloc[0]
    _check_summary(row, kind="coordinates", seed=5, rows=10, windows=5, k_max=5, floor=2, hand=hand)
    assert _r_descriptive(hand) < _r(hand, 2)  # the donor-noise factor matters here


def test_v6_is_scored_only_when_every_window_of_the_group_is_predicted(tmp_path) -> None:
    """r2 §3 V6 guard: a group with an unpredicted window is not_computable."""
    root = _root(tmp_path)
    v6 = _run(root, [bench.Benchmark("expr", _expression, 0)])["benchmark_v6.tsv"]
    cl_rows = v6.query("segment == 'cl'")
    assert set(cl_rows["status"]) == {"computed"} and set(cl_rows["gene"]) == {"v1", "v2"}
    config = bench._segment_inputs(root, "cl")["config"]
    units, genes = list(config["anchors"]["unit_id"].astype(str)), list(config["genes"])
    ab_axis = {"U1": 10.0, "U2": 20.0, "U3": 30.0}
    for gene in ("v1", "v2"):  # an expression method predicts each window's source mean
        means = {u: config["draw"].source_means[units.index(u), genes.index(gene)] for u in ab_axis}
        peak = ab_axis[max(means, key=means.get)]
        assert peak != 10.0  # the earliest window is not the peak, so an all-NaN gene is seen
        got = cl_rows.loc[cl_rows["gene"].eq(gene), "peak_axis"].astype(float).tolist()
        assert got == [peak]
    assert set(cl_rows["group"]) == {"AB"} and (cl_rows["b_family_identical"] == "").all()
    assert v6.query("segment == 'tc'")["status"].tolist() == ["not_computable"]
    # aligned: the peaks are equal or adjacent among the AB positions 10, 20, 30;
    # the reference peaks come from the frozen target pseudobulks
    frozen = _table(root, "pseudobulk_cl_large.tsv")
    reference = {
        gene: ab_axis[frozen.groupby("unit_id")[gene].mean()[list(ab_axis)].idxmax()]
        for gene in ("v1", "v2")
    }
    assert reference == {"v1": 10.0, "v2": 30.0}
    order = sorted(ab_axis.values())

    def aligned(peak: float, gene: str) -> str:
        return str(abs(order.index(peak) - order.index(reference[gene])) <= 1).lower()

    assert cl_rows["target_peak_axis"].astype(float).tolist() == [10.0, 30.0]
    hand_aligned = [
        aligned(float(p), g) for p, g in zip(cl_rows["peak_axis"], cl_rows["gene"], strict=True)
    ]
    assert cl_rows["aligned"].tolist() == hand_aligned
    # r2.2 FX14: the group's positions, its aligned share, the method, an empty reason
    # on computed rows, and the counts with two excluded candidates (FX15)
    share = sum(a == "true" for a in hand_aligned) / len(hand_aligned)
    assert cl_rows["alignment"].astype(float).tolist() == [share, share]
    assert cl_rows["group_positions"].tolist() == ["10.0|20.0|30.0"] * 2
    assert (
        cl_rows[["method", "reason", "gene_count", "genes_excluded"]].astype(str).values.tolist()
        == [["expr", "", "2", str(EXCLUDED["cl"])]] * 2
    )
    tc_row = v6.query("segment == 'tc'")[["reason", "gene_count", "genes_excluded"]]
    assert tc_row.astype(str).values.tolist() == [["", "2", str(EXCLUDED["tc"])]]  # FX31

    def peak_at_u3(source, donors, *, seed):  # moves v1's peak two positions from its target
        values = source.expression.copy()
        values[:, LOADED.index("v1")] = np.where(source.window == "U3", 100.0, 0.0)
        return MethodOutput("expression", values)

    moved = _run(_root(tmp_path / "moved"), [bench.Benchmark("moved", peak_at_u3, 0)])
    moved_rows = moved["benchmark_v6.tsv"].query("segment == 'cl'")
    moved_values = moved_rows[["gene", "peak_axis", "aligned"]].values
    assert [[g, float(x), a] for g, x, a in moved_values] == [
        ["v1", 30.0, aligned(30.0, "v1")],
        ["v2", float(cl_rows["peak_axis"].iloc[1]), "true"],
    ]
    assert aligned(30.0, "v1") == "false"  # the table writes lowercase booleans
    assert moved_rows["alignment"].astype(float).tolist() == [0.5, 0.5]  # one of two aligned
    # U3 keeps two replicates, but each row has one donor, below K_FLOOR["cl"] = 2
    sparse_root = _root(tmp_path / "sparse", thin_u3=True)
    v6 = _run(sparse_root, [bench.Benchmark("expr", _expression, 0)])["benchmark_v6.tsv"]
    cl_rows = v6.query("segment == 'cl'")
    assert cl_rows[["group", "status", "reason", "gene_count", "genes_excluded"]].astype(
        str
    ).values.tolist() == [["AB", "not_computable", "no_prediction:U3", "2", str(EXCLUDED["cl"])]]


def test_a_failing_method_writes_a_not_computed_row_and_no_rows(tmp_path) -> None:
    """r2 §3: a method failure is a status, not an exception.

    r2.1 D60 = A: its V6 rows name each qualifying group, the failure and the windows.
    """
    root = _root(tmp_path)
    tables = _run(root, [bench.Benchmark("bad", _failing, 0)])
    row = tables["benchmarks.tsv"].query("segment == 'cl'").iloc[0]
    assert (row["status"], row["reason"], row["r_m"], row["r_b1g"]) == (
        "not_computed",
        "method_failed:RuntimeError",
        "",
        "",
    )
    assert tables["benchmark_rows.tsv"].empty
    v6 = tables["benchmark_v6.tsv"][
        ["segment", "method", "group", "status", "reason", "gene_count", "genes_excluded"]
    ]
    failed = "method_failed:RuntimeError"
    cl_x, tc_x = str(EXCLUDED["cl"]), str(EXCLUDED["tc"])
    assert v6.astype(str).values.tolist() == [
        ["cl", "bad", "AB", "not_computable", f"{failed};no_prediction:U1|U2|U3", "2", cl_x],
        ["tc", "bad", "", "not_computable", failed, "2", tc_x],
    ]


def test_a_v6_window_mean_that_overflows_fails_the_state(tmp_path) -> None:
    """r2.4 FX34, D64 = A: v1 at 1e308, 1.1e308, 1.2e308 in U1-U3 (three rows each in U1, U2).

    Each prediction is finite, but a window's sum overflows. At r2.3 benchmark_v6.tsv
    said computed, peak 10, aligned, alignment 1, against the method's true peak 30.
    """

    def huge(source, donors, *, seed):
        values = source.expression.copy()
        values[:, LOADED.index("v1")] = 0.0
        for window, value in (("U1", 1.0e308), ("U2", 1.1e308), ("U3", 1.2e308)):
            values[source.window == window, LOADED.index("v1")] = value
        return MethodOutput("expression", values)

    tables = _run(_root(tmp_path), [bench.Benchmark("huge", huge, 0)])
    row = tables["benchmarks.tsv"].query("segment == 'cl'").iloc[0]
    failed = "method_failed:FloatingPointError"
    assert (row["status"], row["reason"]) == ("not_computed", failed)
    v6 = tables["benchmark_v6.tsv"].query("segment == 'cl'")[
        ["group", "status", "reason", "gene_count", "genes_excluded"]
    ]
    assert v6.astype(str).values.tolist() == [
        ["AB", "not_computable", f"{failed};no_prediction:U1|U2|U3", "2", str(EXCLUDED["cl"])]
    ]


def test_benchmarks_listed_together_score_as_each_does_alone(tmp_path) -> None:
    """r2.2 FX22: nothing carries from one listed benchmark to the next.

    A failing method sits between computed ones; each has its own seed, and one method's
    output depends on its seed. r2.10 FX66 (GPT-Sol r2.9 ISO-1): the first method writes
    its input in place before failing.
    """
    listed = [
        bench.Benchmark("writer", _writing, 1),
        bench.Benchmark("expr", _expression, 0),
        bench.Benchmark("bad", _failing, 3),
        bench.Benchmark("coord", _coordinates, 5),
        bench.Benchmark("seeded", _seeded, 9),  # its output depends on the seed it is given
    ]

    def written(root: Path, benchmarks) -> dict[str, pd.DataFrame]:  # the cells as text
        bench.run(root, benchmarks)
        return {
            name: pd.read_csv(
                root / bench.OUTPUT / name, sep="\t", dtype=str, keep_default_na=False
            )
            for name in ("benchmarks.tsv", "benchmark_rows.tsv", "benchmark_v6.tsv")
        }

    together = written(_root(tmp_path / "all"), listed)
    for benchmark in listed:
        alone = written(_root(tmp_path / benchmark.name), [benchmark])
        for name, table in together.items():
            mine = table[table["method"] == benchmark.name].reset_index(drop=True)
            assert len(mine) == len(alone[name]), (benchmark.name, name)
            pd.testing.assert_frame_equal(mine, alone[name])


def test_a_label_using_method_never_sees_the_scored_windows_identity(tmp_path) -> None:
    """r2 (d): the scored window's labels are blanked everywhere."""
    root = _root(tmp_path)
    seen: dict[str, tuple[set[str], set[str]]] = {}

    def method(source, donors, *, seed):
        labels = set(source.labels)
        if "Caa" in labels and "ABpl" not in labels:  # the cl fit that scores U2
            seen["U2"] = (labels, set(donors.labels))
        return MethodOutput("expression", source.expression)

    method.uses_labels = True
    tables = _run(root, [bench.Benchmark("lab", method, 0)])
    assert tables["benchmarks.tsv"].query("segment == 'cl'")["status"].tolist() == ["computed"]
    source_labels, donor_labels = seen["U2"]
    assert "ABpl" not in source_labels and "ABpl" not in donor_labels  # embryo 40 and batch b4 too
    assert "ABal" in source_labels and "ABal" in donor_labels


def test_the_empty_list_writes_header_only_tables_and_a_run_record(tmp_path) -> None:
    """r2 §3 tables and refusals: header-only output; a second run refuses."""
    root = _root(tmp_path)
    tables = _run(root, ())
    assert (
        list(tables["benchmarks.tsv"].columns) == bench.BENCHMARK_COLUMNS
        and tables["benchmarks.tsv"].empty
    )
    assert list(tables["benchmark_rows.tsv"].columns) == bench.ROW_COLUMNS
    assert list(tables["benchmark_v6.tsv"].columns) == bench.V6_BENCHMARK_COLUMNS
    with pytest.raises(DataContractError, match="not empty"):
        bench.run(root, ())


def test_the_run_record_names_the_driver_and_every_input(tmp_path) -> None:
    """r2 §3 refusals: the run record has driver_sha256 and every file."""
    from lgi.provenance import sha256_file

    root = _root(tmp_path)
    _run(root, [bench.Benchmark("expr", _expression, 0)])
    record = json.loads(next((root / "runs").glob("*phase1_benchmarks*")).read_text())
    driver_hash = sha256_file(Path(driver.__file__))
    assert record["parameters"]["driver_sha256"] == driver_hash
    inputs = {Path(entry["path"]).name: entry["sha256"] for entry in record["inputs"]}
    assert inputs["phase1_d7.py"] == driver_hash
    outputs = {Path(entry["path"]).name for entry in record["outputs"]}
    assert outputs == {"benchmarks.tsv", "benchmark_rows.tsv", "benchmark_v6.tsv"}
    text = " ".join([*inputs, *outputs])
    for name in (
        "large.h5ad",
        "cole.h5ad",
        "tintori.h5ad",
        "large_eligibility_cole_large.tsv",
        "pseudobulk_cl_large.tsv",
        "benchmarks.tsv",
        "benchmark_v6.tsv",
    ):
        assert name in text
