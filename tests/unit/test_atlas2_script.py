"""Test the atlas v1 step 2 script on a synthetic root (spec r5 §§4, 5, 7 and 8)."""

from __future__ import annotations

import ast
import copy
import json
import re
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

import anndata
import h5py
import numpy as np
import pandas as pd
import pytest
from anndata.io import read_elem, write_elem
from scipy import sparse

from lgi.atlas import node_tables_equal
from lgi.b1 import _shrink, fit_b1, fit_b1g
from lgi.errors import DataContractError
from lgi.paths import DERIVED_DIR, PROJECT_ROOT, RUNS_DIR
from lgi.provenance import sha256_file
from lgi.tables import write_tsv
from scripts import atlas_v1_step2 as step2
from scripts.phase1_d7 import _late_gene_rules, _observed_segment

COLE_SOURCE = (
    "Cole counts from the GEO count matrix, mapped to WS290; "
    "the five embryos excluded under the design's rule stay excluded."
)
PHASE1A_COMMIT = "a607510136493c3708f1133d33157e8e81d370fa"
LATE_NOTE = (
    "Limits of the evidence: the cl late strata are descriptive, with intervals wholly above "
    "1.25; the borrowing check is not a measurement on the 284 borrowers; the bracket sees "
    "only ABalx, ABarx, D, Ea, Ep and P4, and E2' is undetermined. No B1g version exists."
)
INPUTS = {
    "cole_h5ad": "h5ad/cole.h5ad",
    "tintori_h5ad": "h5ad/tintori.h5ad",
    "large_h5ad": "h5ad/large.h5ad",
    "large_scaffold": "atlas_v1_w50/large_scaffold.h5ad",
    "ontology": "ontology/sulston_cells.tsv",
    "stage_windows": "timing/stage_windows.tsv",
    "scaffold_nodes": "atlas_v1_w50/nodes.tsv",
    "anchor_sets": "expr0c2/anchor_sets.tsv",
    "gene_groups": "expr0c2/gene_groups.tsv",
    "noise_ceiling": "expr0c2/noise_ceiling.tsv",
    "pseudobulk_cl_cole": "expr0c2/pseudobulk_cl_cole.tsv",
    "pseudobulk_cl_large": "expr0c2/pseudobulk_cl_large.tsv",
    "pseudobulk_tc_tintori": "expr0c2/pseudobulk_tc_tintori.tsv",
    "pseudobulk_tc_cole": "expr0c2/pseudobulk_tc_cole.tsv",
    "unitwin_cole_large": "census0c1/unitwin_cole_large.tsv",
    "unitwin_tintori_cole": "census0c1/unitwin_tintori_cole.tsv",
    "late_gene_rules": "phase1/late_gene_rules.tsv",
    "scaffold_record": "runs/20261215T102914Z_atlas_v1_scaffold.json",
    "phase1_record": "runs/20261214T225531Z_phase1_d7.json",
}
OUTPUTS = {
    "library_assignment.tsv",
    "own_nodes.tsv",
    "own_replicates.tsv",
    "relations.tsv",
    "gene_routes.tsv",
    "map_summary.tsv",
    "maps_cl.tsv",
    "maps_tc.tsv",
    "summary.tsv",
    "late_rules_diagnostic.tsv",
    "cole_nodes.h5ad",
    "tintori_nodes.h5ad",
    "cole_replicates.h5ad",
    "tintori_replicates.h5ad",
    "cole_on_large.h5ad",
    "tintori_on_cole.h5ad",
}

# --- the synthetic ontology: name, parent, clade, generation_within_clade

ONTOLOGY = [
    ("P0", "", "", ""),
    ("AB", "P0", "AB", "0"),
    ("P1", "P0", "", ""),
    ("ABa", "AB", "AB", "1"),
    ("ABp", "AB", "AB", "1"),
    ("EMS", "P1", "", "2"),
    ("P2", "P1", "", ""),
    ("ABal", "ABa", "AB", "2"),
    ("ABar", "ABa", "AB", "2"),
    ("MS", "EMS", "MS", "0"),
    ("E", "EMS", "E", "0"),
    ("C", "P2", "C", "0"),
    ("P3", "P2", "", ""),
    ("ABala", "ABal", "AB", "3"),
    ("ABalp", "ABal", "AB", "3"),
    ("ABara", "ABar", "AB", "3"),
    ("ABarp", "ABar", "AB", "3"),
    ("MSa", "MS", "MS", "1"),
    ("MSp", "MS", "MS", "1"),
    ("Ca", "C", "C", "1"),
    ("Cp", "C", "C", "1"),
    ("D", "P3", "D", "0"),
    ("P4", "P3", "", ""),
    ("ABalaa", "ABala", "AB", "4"),
    ("ABalap", "ABala", "AB", "4"),
    ("ABalpa", "ABalp", "AB", "4"),
    ("ABarpa", "ABarp", "AB", "4"),
    ("MSaa", "MSa", "MS", "2"),
    ("MSap", "MSa", "MS", "2"),
    ("MSpa", "MSp", "MS", "2"),
    ("MSpp", "MSp", "MS", "2"),
    ("Caa", "Ca", "C", "2"),
    ("Cap", "Ca", "C", "2"),
    ("Z2", "P4", "Z2/Z3", "1"),
    ("Z3", "P4", "Z2/Z3", "1"),
]

# --- libraries: obs_id, embryo_id, stage_nominal, label_set, cells_per_library, qc_pass

COLE = [
    ("c01", "e01", "1", "P0", 1, True),
    ("c02", "e02", "1", "P0", 1, True),
    ("c03", "e03", "1", "P0", 1, True),
    ("c04", "e04", "2", "AB", 1, True),
    ("c05", "e04", "2", "P1", 1, True),
    ("c06", "e05", "2", "AB", 1, True),
    ("c07", "e05", "2", "P1", 1, True),
    ("c08", "e06", "4", "ABa", 1, True),
    ("c09", "e06", "4", "EMS", 1, True),
    ("c10", "e07", "8", "ABal", 1, True),
    ("c11", "e07", "8", "ABar", 1, True),
    ("c12", "e07", "8", "MS", 1, True),
    ("c13", "e08", "8", "ABal", 1, True),
    ("c14", "e08", "8", "MS", 1, True),
    ("c15", "e08", "8", "E", 1, True),
    ("c16", "e09", "15", "ABala", 1, True),
    ("c17", "e09", "15", "ABalp", 1, True),
    ("c18", "e09", "15", "P3", 1, True),
    ("c19", "e10", "15", "ABala", 1, True),
    ("c20", "e10", "15", "Ca", 1, True),
    ("c21", "e11", "15", "ABala", 1, True),
    ("c22", "e12", "28", "ABalaa", 1, True),
    ("c23", "e12", "28", "ABalap", 1, True),
    ("c24", "e12", "28", "Ca|Cp", 1, True),
    ("c25", "e12", "28", "P4", 1, True),
    ("c26", "e13", "28", "ABalaa", 1, True),
    ("c27", "e13", "28", "Ca|Cp", 1, True),
    ("c28", "e13", "28", "Ca|Cp", 1, True),
    ("c29", "e14", "51", "MSaa", 1, True),
    ("c30", "e14", "51", "MSap", 1, True),
    ("c31", "e14", "51", "ABalaa|ABalap", 1, True),
    ("c32", "e15", "51", "MSaa", 1, True),
    ("c33", "e15", "51", "MSpa", 1, True),
    ("c34", "e16", "102", "Z2|Z3", 1, True),
    ("c35", "e16", "102", "Z2|Z3", 1, True),
    ("c36", "e17", "102", "ABalaa|ABalap", 1, True),
    ("c37", "e17", "102", "ABalaa|ABalap", 1, True),
    ("c38", "e17", "102", "ABalaa|ABalap", 1, True),
    ("c39", "e18", "51", "MSaa", 1, False),
    ("c40", "e05", "8", "ABar", 1, False),
]
POOLED = "ABala|ABalp|ABara|ABarp"
TINTORI = [
    *((f"t{i:02d}", f"t{i:02d}", "1-cell", "P0", 1, True) for i in (1, 2, 3)),
    *(
        (f"t{label}{i:02d}", f"t{i:02d}", "2-cell", label, 1, True)
        for label in ("AB", "P1")
        for i in (4, 5, 6)
    ),
    *(
        (f"t{label}{i:02d}", f"t{i:02d}", "4-cell", label, 1, True)
        for label in ("ABa", "EMS")
        for i in (7, 8, 9)
    ),
    *(
        (f"t{label}{i:02d}", f"t{i:02d}", "8-cell", label, 1, True)
        for label in ("ABal", "ABar", "MS", "E", "P3")
        for i in (10, 11, 12)
    ),
    *(
        (f"tpool{i:02d}{tube}", f"t{i:02d}", "16-cell", POOLED, 2, True)
        for i, tubes in ((13, "ab"), (14, "ab"), (15, "ab"), (16, "a"))
        for tube in tubes
    ),
    *((f"tCa{i:02d}", f"t{i:02d}", "16-cell", "Ca|Cp", 2, True) for i in (13, 14, 15)),
    *((f"tP4{i:02d}", f"t{i:02d}", "16-cell", "P4", 1, True) for i in (13, 14, 15)),
]
STAGE_WINDOWS = [
    ("cole", "1", "-inf", "20.0"),
    ("cole", "2", "15.0", "35.0"),
    ("cole", "4", "30.0", "50.0"),
    ("cole", "8", "45.0", "70.0"),
    ("cole", "15", "65.0", "95.0"),
    ("cole", "28", "90.0", "120.0"),
    ("cole", "51", "115.0", "145.0"),
    ("cole", "102", "140.0", "172.5"),
    ("tintori", "1-cell", "-inf", "20.0"),
    ("tintori", "2-cell", "15.0", "35.0"),
    ("tintori", "4-cell", "30.0", "50.0"),
    ("tintori", "8-cell", "45.0", "70.0"),
    ("tintori", "16-cell", "65.0", "95.0"),
]
SCAFFOLD = [  # node_id, label_set, bin_start, n_cells
    ("L0001", "AB", 0.0, 9),
    ("L0002", "ABa", 0.0, 10),
    ("L0003", "ABa", 50.0, 12),
    ("L0004", "ABal", 50.0, 5),
    ("L0005", "ABal", 100.0, 5),
    ("L0006", "ABala|ABalp", 100.0, 7),
    ("L0007", "ABalaa", 150.0, 4),
    ("L0008", "ABalap|ABalpa", 150.0, 3),
    ("L0009", "ABarpa", 150.0, 2),
    ("L0010", "Ca", 150.0, 4),
    ("L0011", "E", 50.0, 3),
    ("L0012", "EMS", 0.0, 2),
    ("L0013", "MS", 50.0, 6),
    ("L0014", "MSp", 100.0, 6),
]

# --- windows: unit_id, stage_a, stage_b, cells, n_a, n_b, complete_a, complete_b, flagged

CL_WINDOWS = [
    ("U0001", "15", "", "ABala|ABalp", 2, 3, "e09;e10", "b01;b02;b03", True),
    ("U0002", "28", "", "ABalaa|ABalap", 3, 2, "e12;e13", "b04;b05", True),
    ("U0003", "28", "", "Ca|Cp", 2, 2, "e13", "b06;b07", True),
    ("U0004", "51", "", "MSaa|MSap", 4, 3, "e14", "b08;b09;b10", True),
    ("U0005", "51", "", "MSpa|MSpp", 2, 4, "e15", "b11;b12;b13;b14", True),
    ("U0006", "51", "", "Caa|Cap", 2, 2, "e16", "b15;b16", False),
]
TC_WINDOWS = [
    ("U0101", "1-cell", "1", "P0", 3, 2, "t01;t02;t03", "e01;e02;e03", True),
    ("U0102", "2-cell", "2", "P1", 2, 3, "t04;t05;t06", "e04;e05", True),
    ("U0103", "2-cell", "2", "AB", 2, 2, "t04;t05", "e04;e05", True),
    ("U0104", "8-cell", "8", "ABal|ABar", 4, 2, "t10;t11;t12", "e07", True),
    ("U0105", "8-cell", "8", "MS", 2, 3, "t10;t11", "e07;e08", True),
    ("U0106", "8-cell", "8", "E", 3, 2, "t10", "e08", True),
]

# --- genes: name -> (in_tc, in_cl, expressed_tc, expressed_cl, eval_reason, group_tc, group_cl,
#     no_tc_primary_anchor, late_tc)

DONORS = [f"D{i:02d}" for i in range(1, 17)]
GENES: dict[str, tuple] = {
    **{d: (True, True, True, True, "", "estimation", "estimation", False, False) for d in DONORS},
    "EV1": (True, True, True, True, "held_out", "evaluation", "evaluation", False, False),
    "EV2": (True, True, True, True, "v6_candidate", "evaluation", "evaluation", False, False),
    "L1": (True, True, True, True, "", "estimation", "estimation", True, True),
    "L2": (True, True, True, True, "held_out", "evaluation", "evaluation", True, True),
    "L3": (True, True, False, True, "", "not_expressed", "estimation", True, True),
    "B1": (True, True, False, True, "", "not_expressed", "estimation", True, False),
    "O1": (False, True, False, True, "", "not_in_universe", "estimation", True, False),
    "GAP": (True, True, False, True, "held_out", "not_expressed", "evaluation", False, False),
    "TCO": (True, True, True, False, "", "estimation", "not_expressed", False, False),
    "PS1": (True, True, True, False, "", "estimation", "not_expressed", True, True),
    "SIL": (True, True, True, True, "", "estimation", "estimation", False, False),
    "NM1": (True, True, False, False, "", "not_expressed", "not_expressed", False, False),
}
EXTRA = ["X01", "X02", "X03"]  # only in the cole, tintori and large var
WBGENE = {name: f"WBGene{1001 + i:08d}" for i, name in enumerate([*GENES, *EXTRA])}
CL_FIT = [g for g, v in GENES.items() if v[3]]
TC_FIT = [g for g, v in GENES.items() if v[2]]
SILENT = {"SIL": (0, 0), "GAP": (0, 0), "EV2": (0, 2)}  # n_windows_on (cole, large)
COLE_VAR = ["X01", *reversed([*GENES])]
TC_UNIVERSE = [*(g for g, v in GENES.items() if v[0]), "X02"]
TINTORI_VAR = TC_UNIVERSE[::2] + TC_UNIVERSE[1::2]
LARGE_VAR = sorted([*CL_FIT, "NM1", "X03"])
EMPTY_NAME = {("cole", "D01")}  # an empty ws290_name; tintori and large name the gene
BRACKET = {"L1": (0.4, 0.05, 0.02), "L2": (-0.3, 0.1, 0.0), "L3": (0.9, 0.0, 0.0)}
M_S_SHIFT = {"L1": 0.25, "L2": -0.5}
LATE_COLUMNS = ["wbgene", "stratum", "flag", "excluded", "gene_count", "level", "decile",
                "gamma_bar", "ell_bar", "m_s", "gamma_hat_br", "v_br", "gamma_star_br",
                "tau2_br", "offset"]  # fmt: skip


def _obs(rows: list[tuple], dataset: str, permutation: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "dataset": dataset,
            "platform": "synthetic",
            "batch": [r[1] for r in rows],
            "embryo_id": [r[1] for r in rows],
            "stage_nominal": [r[2] for r in rows],
            "label_raw": [r[3] for r in rows],
            "label_set": [r[3] for r in rows],
            "label_kind": "lineage",
            "label_rule": "synthetic",
            "cells_per_library": np.array([r[4] for r in rows], dtype="int64"),
            "label_exact": True,
            "n_counts": 0,
            "n_genes_detected": 0,
            "qc_pass": np.array([r[5] for r in rows], dtype=bool),
            "qc_reason": "",
        },
        index=pd.Index([r[0] for r in rows], dtype=object),
    )
    for column in frame.select_dtypes(include=["object", "str"]).columns:
        frame[column] = frame[column].astype("category")
    return frame.iloc[permutation]


def _var(names: list[str], dataset: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ws290_name": pd.Categorical(
                ["" if (dataset, g) in EMPTY_NAME else f"name-{g.lower()}" for g in names]
            ),
            "source_identifier": pd.Categorical([f"src-{g}" for g in names]),
            "biotype": pd.Categorical(["protein_coding"] * len(names)),
        },
        index=pd.Index([WBGENE[g] for g in names], dtype=object),
    )


def _write_h5ad(path: Path, rows: list[tuple], dataset: str, genes: list[str], seed: int) -> None:
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(rows))
    counts = rng.integers(0, 9, size=(len(rows), len(genes))).astype(np.int64)
    counts[:, 0] += 1
    obs = _obs(rows, dataset, permutation)
    obs["n_counts"] = counts[permutation].sum(axis=1)
    layers = {"rpkm": sparse.csr_matrix(counts[permutation] * 1.5)} if dataset == "tintori" else {}
    data = anndata.AnnData(
        X=sparse.csr_matrix(counts[permutation]), obs=obs, var=_var(genes, dataset), layers=layers
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    data.write_h5ad(path)


def _tsv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, sep="\t", index=False, lineterminator="\n")


def _gene_groups() -> pd.DataFrame:
    rows = []
    for name, (in_tc, in_cl, e_tc, e_cl, reason, g_tc, g_cl, silent, late) in GENES.items():
        rows.append(
            {
                "wbgene": WBGENE[name],
                "public_name": f"name-{name.lower()}",
                "in_tc": in_tc,
                "in_cl": in_cl,
                "max_mean_tintori_tc": 9.0,
                "max_mean_cole_tc": 9.0,
                "max_mean_cole_cl": 9.0,
                "max_mean_large_cl": 9.0,
                "expressed_tc": e_tc,
                "expressed_cl": e_cl,
                "hash_u": 0.5,
                "evaluation": g_cl == "evaluation",
                "eval_reason": reason,
                "group_tc": g_tc,
                "group_cl": g_cl,
                "no_tc_primary_anchor": silent,
                "late_tc": late,
            }
        )
    return pd.DataFrame(rows)


def _phase1_tables(root: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    base = {g: rng.uniform(0.5, 3.0) for g in GENES}
    anchors, tables = [], {n: [] for n in ("cl_cole", "cl_large", "tc_tintori", "tc_cole")}
    for segment, windows, names, genes, unitwin in (
        ("cl", CL_WINDOWS, ("cl_cole", "cl_large"), CL_FIT, "unitwin_cole_large.tsv"),
        ("tc", TC_WINDOWS, ("tc_tintori", "tc_cole"), TC_FIT, "unitwin_tintori_cole.tsv"),
    ):
        unit_rows = []
        for index, (unit, sa, sb, cells, n_a, n_b, comp_a, comp_b, flagged) in enumerate(windows):
            anchors.append(
                {
                    "segment": segment,
                    "unit_id": unit,
                    "stage_a": sa,
                    "stage_b": sb,
                    "status_0c1": "anchor",
                    "in_tc_primary": segment == "tc",
                    "in_cl_candidate": segment == "cl" and flagged,
                    "in_cl_with_sensitivity": segment == "cl",
                }
            )
            unit_rows.append(
                {
                    "unit_id": unit,
                    "cells": cells,
                    "n_cells": len(cells.split("|")),
                    "p3_complete_embryos_a": comp_a,
                    "p3_complete_embryos_b": comp_b,
                    "status": "anchor",
                    "stage_a": sa,
                    "stage_b": sb,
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
                        on = SILENT.get(gene, (3, 3))[side] > 0 or segment == "tc"
                        value = base[gene] * (1.0 + 0.4 * side) + shift + rng.normal(0, 0.2)
                        row[WBGENE[gene]] = value if on else 0.0
                    tables[name].append(row)
        _tsv(pd.DataFrame(unit_rows), root / "census0c1" / unitwin)
    _tsv(pd.DataFrame(anchors), root / "expr0c2/anchor_sets.tsv")
    for name, rows in tables.items():
        _tsv(pd.DataFrame(rows), root / f"expr0c2/pseudobulk_{name}.tsv")
    _tsv(_gene_groups(), root / "expr0c2/gene_groups.tsv")
    ceiling = []
    for segment, dataset, anchor_set, genes, sigma in (
        ("cl", "cole", "candidate", CL_FIT, 0.11),
        ("cl", "large", "candidate", CL_FIT, 0.13),
        ("cl", "cole", "with_sensitivity", CL_FIT, 0.29),
        ("cl", "large", "with_sensitivity", CL_FIT, 0.31),
        ("tc", "tintori", "primary", TC_FIT, 0.17),
        ("tc", "cole", "primary", TC_FIT, 0.19),
    ):
        side = 1 if dataset == "large" else 0
        for i, gene in enumerate(genes):
            on = SILENT.get(gene, (3, 3))[side] if segment == "cl" else 6
            ceiling.append(
                {
                    "segment": segment,
                    "dataset": dataset,
                    "anchor_set": anchor_set,
                    "wbgene": WBGENE[gene],
                    "sigma": sigma + 0.01 * i,
                    "n_windows": 5 if segment == "cl" else 6,
                    "n_replicates": 2,
                    "sigma_on": "",
                    "n_windows_on": on,
                    "n_replicates_on": 0,
                }
            )
    _tsv(pd.DataFrame(ceiling), root / "expr0c2/noise_ceiling.tsv")


def _late_table(root: Path) -> pd.DataFrame:
    """Phase 1a's own _late_gene_rules on the synthetic root, plus hand bracket columns."""
    groups = pd.read_csv(root / "expr0c2/gene_groups.tsv", sep="\t", keep_default_na=False)
    cl, tc = _observed_segment(root, "cl"), _observed_segment(root, "tc")
    table = _late_gene_rules(groups, cl, tc)
    name = {v: k for k, v in WBGENE.items()}
    tc_fit = fit_b1(
        tc["draw"].source_means,
        tc["draw"].target_means,
        tc["estimation_mask"],
        tc["sigma_source"],
        tc["sigma_target"],
        np.asarray(tc["design"]["n_source"]),
        np.asarray(tc["design"]["n_target"]),
    )
    tc_index = {gene: k for k, gene in enumerate(tc["genes"])}
    mapped = ~table["excluded"].astype(bool).to_numpy()
    late = table["stratum"].eq("late_tc").to_numpy()
    table["m_s"] = [
        tc_fit.m_s[tc_index[g]] + M_S_SHIFT[name[g]]
        if name[g] in M_S_SHIFT
        else (1.5 if m else np.nan)
        for g, m in zip(table["wbgene"], mapped, strict=True)
    ]
    for column in ("gamma_hat_br", "v_br", "gamma_star_br", "tau2_br"):
        table[column] = np.nan
    for k in np.flatnonzero(late):
        gamma_hat, v, tau2 = BRACKET[name[table.at[k, "wbgene"]]]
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
    return table[LATE_COLUMNS]


def build_root(root: Path, seed: int = 20261217) -> dict[str, Path]:
    """Write every §4 input under ``root`` and return the paths, keyed as the script's inputs."""
    paths = {key: root / name for key, name in INPUTS.items()}
    _write_h5ad(paths["cole_h5ad"], COLE, "cole", COLE_VAR, seed)
    _write_h5ad(paths["tintori_h5ad"], TINTORI, "tintori", TINTORI_VAR, seed + 1)
    _write_h5ad(
        paths["large_h5ad"], [("l01", "b01", "", "AB", 1, True)], "large", LARGE_VAR, seed + 2
    )
    _write_h5ad(paths["large_scaffold"], [("L0001", "b01", "", "AB", 1, True)], "large", LARGE_VAR,
                seed + 3)  # fmt: skip
    ontology = pd.DataFrame(
        ONTOLOGY, columns=["name", "parent", "clade", "generation_within_clade"]
    )
    ontology.insert(2, "birth_time", "")
    _tsv(ontology, paths["ontology"])
    windows = pd.DataFrame(STAGE_WINDOWS, columns=["dataset", "stage", "lo", "hi"])
    windows.insert(2, "n_atomic", 1)
    _tsv(windows, paths["stage_windows"])
    scaffold = pd.DataFrame(SCAFFOLD, columns=["node_id", "label_set", "bin_start", "n_cells"])
    scaffold.insert(2, "founder", "AB")
    scaffold["tier"] = "A"
    _tsv(scaffold, paths["scaffold_nodes"])
    _phase1_tables(root, seed + 4)
    write_tsv(_late_table(root), paths["late_gene_rules"])
    paths["scaffold_record"].parent.mkdir(parents=True, exist_ok=True)
    paths["scaffold_record"].write_text(
        json.dumps(
            {
                "script": "atlas_v1_scaffold",
                "git_commit": "39d336130d3a1776821e3259491809195715e74e",
                "git_dirty": False,
                "inputs": [
                    {"path": str(paths["large_h5ad"]), "sha256": sha256_file(paths["large_h5ad"])}
                ],
                "outputs": [
                    {"path": str(paths[key]), "sha256": sha256_file(paths[key])}
                    for key in ("scaffold_nodes", "large_scaffold")
                ],
            }
        )
    )
    paths["phase1_record"].write_text(
        json.dumps(
            {
                "script": "phase1_d7",
                "git_commit": PHASE1A_COMMIT,
                "git_dirty": False,
                "outputs": [
                    {
                        "path": str(paths["late_gene_rules"]),
                        "sha256": sha256_file(paths["late_gene_rules"]),
                    }
                ],
            }
        )
    )
    return paths


# --- the hand-derived counts of check 1 on the synthetic root

SUPPORT = {  # (dataset, stage) -> column -> int, (sum, nodes) or (true, false, na)
    ("cole", "1"): {"cl_n_window_libraries": (0, 0), "cl_n_fitted_libraries": 0,
                    "tc_n_target_window_libraries": 3, "tc_n_target_fitted_libraries": 3,
                    "cl_founder_in_fit": (0, 1, 0), "cl_b1g_term_fitted": (0, 1, 0),
                    "cl_ab_subclade_in_fit": (0, 0, 1), "cl_stage_without_window": (0, 0, 1)},
    ("cole", "2"): {"cl_n_window_libraries": (0, 0), "cl_n_fitted_libraries": 0,
                    "tc_n_target_window_libraries": 4, "tc_n_target_fitted_libraries": 4,
                    "cl_founder_in_fit": (1, 1, 0), "cl_b1g_term_fitted": (1, 1, 0),
                    "cl_ab_subclade_in_fit": (0, 1, 1), "cl_stage_without_window": (0, 0, 2)},
    ("cole", "4"): {"cl_n_window_libraries": (0, 0), "cl_n_fitted_libraries": 0,
                    "tc_n_target_window_libraries": 0, "tc_n_target_fitted_libraries": 0,
                    "cl_founder_in_fit": (1, 1, 0), "cl_b1g_term_fitted": (1, 1, 0),
                    "cl_ab_subclade_in_fit": (0, 1, 1), "cl_stage_without_window": (0, 0, 2)},
    ("cole", "8"): {"cl_n_window_libraries": (0, 0), "cl_n_fitted_libraries": 0,
                    "tc_n_target_window_libraries": 6, "tc_n_target_fitted_libraries": 5,
                    "cl_founder_in_fit": (3, 1, 0), "cl_b1g_term_fitted": (3, 1, 0),
                    "cl_ab_subclade_in_fit": (1, 1, 2), "cl_stage_without_window": (0, 0, 4)},
    ("cole", "15"): {"cl_n_window_libraries": (4, 2), "cl_n_fitted_libraries": 3,
                     "tc_n_target_window_libraries": 0, "tc_n_target_fitted_libraries": 0,
                     "cl_founder_in_fit": (3, 1, 0), "cl_b1g_term_fitted": (2, 2, 0),
                     "cl_ab_subclade_in_fit": (2, 0, 2), "cl_stage_without_window": (0, 4, 0)},
    ("cole", "28"): {"cl_n_window_libraries": (6, 3), "cl_n_fitted_libraries": 5,
                     "tc_n_target_window_libraries": 0, "tc_n_target_fitted_libraries": 0,
                     "cl_founder_in_fit": (3, 1, 0), "cl_b1g_term_fitted": (2, 2, 0),
                     "cl_ab_subclade_in_fit": (2, 0, 2), "cl_stage_without_window": (0, 4, 0)},
    ("cole", "51"): {"cl_n_window_libraries": (4, 3), "cl_n_fitted_libraries": 3,
                     "tc_n_target_window_libraries": 0, "tc_n_target_fitted_libraries": 0,
                     "cl_founder_in_fit": (4, 0, 0), "cl_b1g_term_fitted": (4, 0, 0),
                     "cl_ab_subclade_in_fit": (1, 0, 3), "cl_stage_without_window": (0, 4, 0)},
    ("cole", "102"): {"cl_n_window_libraries": (0, 0), "cl_n_fitted_libraries": 0,
                      "tc_n_target_window_libraries": 0, "tc_n_target_fitted_libraries": 0,
                      "cl_founder_in_fit": (1, 1, 0), "cl_b1g_term_fitted": (1, 1, 0),
                      "cl_ab_subclade_in_fit": (1, 0, 1), "cl_stage_without_window": (0, 0, 2)},
    ("tintori", "1-cell"): {"tc_n_window_libraries": (3, 1), "tc_n_fitted_libraries": 3,
                            "tc_founder_in_fit": (1, 0, 0), "tc_b1g_term_fitted": (1, 0, 0),
                            "tc_stage_without_window": (0, 1, 0), "tc_early_excess": (1, 0, 0)},
    ("tintori", "2-cell"): {"tc_n_window_libraries": (6, 2), "tc_n_fitted_libraries": 5,
                            "tc_founder_in_fit": (2, 0, 0), "tc_b1g_term_fitted": (2, 0, 0),
                            "tc_stage_without_window": (0, 2, 0), "tc_early_excess": (2, 0, 0)},
    ("tintori", "4-cell"): {"tc_n_window_libraries": (0, 0), "tc_n_fitted_libraries": 0,
                            "tc_founder_in_fit": (2, 0, 0), "tc_b1g_term_fitted": (2, 0, 0),
                            "tc_stage_without_window": (2, 0, 0), "tc_early_excess": (0, 2, 0)},
    ("tintori", "8-cell"): {"tc_n_window_libraries": (12, 4), "tc_n_fitted_libraries": 9,
                            "tc_founder_in_fit": (5, 0, 0), "tc_b1g_term_fitted": (3, 2, 0),
                            "tc_stage_without_window": (0, 5, 0), "tc_early_excess": (0, 5, 0)},
    ("tintori", "16-cell"): {"tc_n_window_libraries": (0, 0), "tc_n_fitted_libraries": 0,
                             "tc_founder_in_fit": (1, 2, 0), "tc_b1g_term_fitted": (1, 2, 0),
                             "tc_stage_without_window": (0, 0, 3), "tc_early_excess": (0, 3, 0)},
}  # fmt: skip
SUPPORT_NA = {
    "cole": ("tc_b1g_term_fitted", "tc_early_excess", "tc_founder_in_fit", "tc_n_fitted_libraries",
             "tc_n_window_libraries", "tc_stage_without_window"),
    "tintori": ("cl_ab_subclade_in_fit", "cl_b1g_term_fitted", "cl_founder_in_fit",
                "cl_n_fitted_libraries", "cl_n_window_libraries", "cl_stage_without_window",
                "tc_n_target_fitted_libraries", "tc_n_target_window_libraries"),
}  # fmt: skip
RELATIONS = {  # pair -> (equal, contained_in, contains, overlaps, parent_of, child_of,
    #                    ancestor_of, descendant_of, sources, intermediate, no_relation)
    "cole_large": (8, 3, 2, 1, 11, 11, 1, 2, 22, 1, 3),
    "tintori_large": (6, 0, 2, 0, 11, 6, 1, 0, 13, 1, 2),
    "tintori_cole": (11, 0, 3, 0, 15, 11, 0, 0, 13, 0, 0),
}
RELATION_NODE_FLAGS = {
    "cole": {"intermediate_large": (1, 22, 0), "no_relation_large": (3, 20, 0),
             "intermediate_cole": (0, 0, 23), "no_relation_cole": (0, 0, 23)},
    "tintori": {"intermediate_large": (1, 12, 0), "no_relation_large": (2, 11, 0),
                "intermediate_cole": (0, 13, 0), "no_relation_cole": (0, 13, 0)},
}  # fmt: skip
KINDS = ("equal", "contained_in", "contains", "overlaps", "parent_of", "child_of", "ancestor_of",
         "descendant_of")  # fmt: skip


def expand_counts(
    base: dict[str, object],
    support: dict,
    support_na: dict,
    relations: dict,
    node_flags: dict,
) -> dict[str, object]:
    """Flatten the compact count tables into check 1's keys."""
    counts = dict(base)
    for pair, numbers in relations.items():
        for kind, number in zip(KINDS, numbers[:8], strict=True):
            counts[f"relations_{pair}_{kind}"] = number
        for name, number in zip(
            ("sources", "intermediate", "no_relation"), numbers[8:], strict=True
        ):
            counts[f"relations_{pair}_{name}"] = number
    for dataset, columns in node_flags.items():
        for name, triple in columns.items():
            counts[f"{name}_{dataset}"] = triple
    for dataset, columns in support_na.items():
        counts[f"support_{dataset}_na_columns"] = columns
    for (dataset, stage), columns in support.items():
        for name, value in columns.items():
            key = f"support_{dataset}_{stage}_{name}"
            if name in ("cl_n_window_libraries", "tc_n_window_libraries"):
                counts[key], counts[f"{key}_nodes"] = value
            else:
                counts[key] = value
    return counts


BASE_COUNTS = {
    "source_rows_cole": 40, "selected_cole": 38, "nodes_cole": 23,
    "tier_a_cole": 2, "tier_b_cole": 6, "tier_c_cole": 13, "tier_none_cole": 2,
    "replicates_cole": 34, "coverage_exact_cole": 31, "coverage_under_cole": 2,
    "coverage_over_cole": 1, "empty_clade_nodes_cole": 5,
    "source_rows_tintori": 43, "selected_tintori": 43, "nodes_tintori": 13,
    "tier_a_tintori": 13, "tier_b_tintori": 0, "tier_c_tintori": 0, "tier_none_tintori": 0,
    "replicates_tintori": 40, "coverage_exact_tintori": 39, "coverage_under_tintori": 1,
    "coverage_over_tintori": 0, "empty_clade_nodes_tintori": 5,
    "fill_stage_out_of_range_cole": 11, "fill_no_exact_embryo_cole": 1, "fill_filled_cole": 11,
    "fill_stage_out_of_range_tintori": 3, "fill_no_exact_embryo_tintori": 0,
    "fill_filled_tintori": 10,
    "fit_genes_cl": 25, "fit_genes_tc": 23, "main_genes_cl": 25, "main_genes_tc": 20,
    "estimation_mask_tc": 20, "row_role_main_tc": 20, "row_role_primary_silent_tc": 3,
    "cl_window_libraries": 14, "cl_fitted_libraries": 11, "tc_window_libraries": 21,
    "tc_fitted_libraries": 17, "tc_target_window_libraries": 13, "tc_target_fitted_libraries": 12,
    "b1g_terms_cl": ("AB", "MS"), "b1g_terms_tc": ("AB", "pre"),
    "route_tc_own_fit": 20, "route_tc_bracket_rule": 3, "route_tc_borrowed_rule": 1,
    "route_tc_no_tintori": 1, "route_tc_gap": 1, "route_tc_row6": 0, "route_tc_no_map": 2,
    "route_tc_no_map_union": 5, "route_cl_own_fit": 25, "gene_union": 31, "gene_union_absent": 3,
    "estimation_cl": 21, "evaluation_cl": 4, "held_out_cl": 3,
    "estimation_tc_fit": 20, "evaluation_tc_fit": 3, "held_out_tc_fit": 2,
    "estimation_tc_main": 18, "evaluation_tc_main": 2, "held_out_tc_main": 1,
    "cl_fit_windows_silent": 2, "cl_fit_windows_silent_estimation": 1,
    "cl_fit_windows_silent_evaluation": 1, "cl_fit_windows_silent_held_out": 1,
    "late_rows": 5, "late_overlap_genes": 2, "late_stratum_late_tc": 3, "late_stratum_borrowed": 1,
    "late_stratum_outside_tc_universe": 1, "late_rule_status_not_applied": 4,
    "z2z3_nodes_cole": 1, "z2z3_libraries_cole": 2, "z2z3_depths_cole": (5,),
    "map_summary_keys": tuple(sorted([
        "cl|b1|", "cl|b1g|", "cl|b1g|AB", "cl|b1g|C", "cl|b1g|MS", "tc|b1|", "tc|b1g|",
        "tc|b1g|AB", "tc|b1g|E", "tc|b1g|MS", "tc|b1g|pre", "tc|late_rules_phase1a|",
    ])),
}  # fmt: skip
EXPECTED_COUNTS = expand_counts(BASE_COUNTS, SUPPORT, SUPPORT_NA, RELATIONS, RELATION_NODE_FLAGS)


# --- running the script


@pytest.fixture(scope="module")
def root_paths(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """One synthetic root, read-only for every test that shares it."""
    return build_root(tmp_path_factory.mktemp("root") / "data")


def _arguments(paths: dict[str, Path], tmp: Path) -> dict[str, object]:
    (tmp / "out").mkdir(exist_ok=True)
    return {
        "paths": dict(paths),
        "output_dir": tmp / "out/atlas_v1_step2",
        "runs_dir": tmp / "runs",
        "expected_sha256": {key: sha256_file(path) for key, path in paths.items()},
        "expected_counts": copy.deepcopy(EXPECTED_COUNTS),
    }


@pytest.fixture(scope="module")
def published(
    root_paths: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
) -> tuple[dict[str, object], Path]:
    """One successful run on the shared root."""
    args = _arguments(root_paths, tmp_path_factory.mktemp("published"))
    return args, step2.run_step2(**args)


def _table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


COLE_NODES = [
    ("C0001", "AB", "2"), ("C0002", "ABa", "4"), ("C0003", "ABal", "8"), ("C0004", "ABala", "15"),
    ("C0005", "ABalaa", "28"), ("C0006", "ABalaa|ABalap", "51"), ("C0007", "ABalaa|ABalap", "102"),
    ("C0008", "ABalap", "28"), ("C0009", "ABalp", "15"), ("C0010", "ABar", "8"),
    ("C0011", "Ca", "15"), ("C0012", "Ca|Cp", "28"), ("C0013", "E", "8"), ("C0014", "EMS", "4"),
    ("C0015", "MS", "8"), ("C0016", "MSaa", "51"), ("C0017", "MSap", "51"),
    ("C0018", "MSpa", "51"), ("C0019", "P0", "1"), ("C0020", "P1", "2"), ("C0021", "P3", "15"),
    ("C0022", "P4", "28"), ("C0023", "Z2|Z3", "102"),
]  # fmt: skip
TINTORI_NODES = [
    ("T0001", "AB", "2-cell"), ("T0002", "ABa", "4-cell"), ("T0003", "ABal", "8-cell"),
    ("T0004", POOLED, "16-cell"), ("T0005", "ABar", "8-cell"), ("T0006", "Ca|Cp", "16-cell"),
    ("T0007", "E", "8-cell"), ("T0008", "EMS", "4-cell"), ("T0009", "MS", "8-cell"),
    ("T0010", "P0", "1-cell"), ("T0011", "P1", "2-cell"), ("T0012", "P3", "8-cell"),
    ("T0013", "P4", "16-cell"),
]  # fmt: skip
COLE_FILL = [  # fill_status in C0001 ... C0023 order
    "stage_out_of_range", "stage_out_of_range", "stage_out_of_range", "filled", "filled",
    "no_exact_embryo", "stage_out_of_range", "filled", "filled", "stage_out_of_range", "filled",
    "filled", "stage_out_of_range", "stage_out_of_range", "stage_out_of_range", "filled",
    "filled", "filled", "stage_out_of_range", "stage_out_of_range", "filled", "filled",
    "stage_out_of_range",
]  # fmt: skip
TINTORI_FILL = (
    ["filled"] * 3
    + ["stage_out_of_range", "filled", "stage_out_of_range"]
    + ["filled"] * 6
    + ["stage_out_of_range"]
)


def test_end_to_end(published: tuple[dict[str, object], Path]) -> None:
    """Publish every output with a run record; spot-check the tables against hand values."""
    args, record_path = published
    out, paths = args["output_dir"], args["paths"]
    assert {path.name for path in out.iterdir()} == OUTPUTS
    assert not out.with_name(out.name + ".partial").exists()
    record = json.loads(record_path.read_text())
    assert record["script"] == "atlas_v1_step2"
    assert {e["path"]: e["sha256"] for e in record["inputs"]} == {
        str(path): sha256_file(path) for path in paths.values()
    }
    assert {e["path"]: e["sha256"] for e in record["outputs"]} == {
        str(out / name): sha256_file(out / name) for name in OUTPUTS
    }
    parameters = record["parameters"]
    assert parameters["late_gene_pointer"] == {
        "path": str(paths["late_gene_rules"]),
        "sha256": sha256_file(paths["late_gene_rules"]),
        "run_id": "20261214T225531Z_phase1_d7",
        "git_commit": PHASE1A_COMMIT,
    }
    assert parameters["cole_source"] == COLE_SOURCE
    assert parameters["cl_fill_stages"] == ["15", "28", "51"]
    assert parameters["tc_fill_stages"] == ["1-cell", "2-cell", "4-cell", "8-cell"]
    assert parameters["tier_a_min_embryos"] == 3
    nodes = _table(out / "own_nodes.tsv")
    assert list(nodes[["node_id", "label_set", "stage"]].itertuples(index=False, name=None)) == [
        *COLE_NODES,
        *TINTORI_NODES,
    ]
    assert nodes.loc[nodes["label_set"].eq("Z2|Z3"), ["founder", "depth"]].values.tolist() == [
        ["Z2/Z3", "5"]
    ]
    # window U0001 (stage 15, cells ABala|ABalp): ABala has c16, c19, c21; ABalp has c17
    support = nodes.set_index("node_id")["cl_n_window_libraries"]
    assert support[["C0004", "C0009"]].tolist() == ["3", "1"]
    # of those, fitted if the embryo is in U0001's e09;e10 (spec r5 line 263): c21 is e11
    fitted = nodes.set_index("node_id")["cl_n_fitted_libraries"]
    assert fitted[["C0004", "C0009"]].tolist() == ["2", "1"]
    replicates = _table(out / "own_replicates.tsv")
    assert replicates["replicate_id"].tolist() == [f"CR{i:05d}" for i in range(1, 35)] + [
        f"TR{i:05d}" for i in range(1, 41)
    ]
    library = _table(out / "library_assignment.tsv")
    assert len(library) == 83
    unselected = library.loc[library["status"].eq("not_candidate")]
    assert unselected[["obs_id", "node_id", "replicate_id"]].values.tolist() == [
        ["c39", "", ""],
        ["c40", "", ""],
    ]
    summary = _table(out / "summary.tsv").set_index("quantity")["value"]
    assert summary["cole_source"] == COLE_SOURCE
    assert summary["nodes_cole"] == "23"
    # a flag column's count is written "true|false|NA", in that order (P209, P243)
    assert summary["support_cole_8_cl_stage_without_window"] == "0|0|4"
    assert summary["support_cole_51_cl_ab_subclade_in_fit"] == "1|0|3"
    diagnostic = pd.read_csv(out / "late_rules_diagnostic.tsv", sep="\t")
    assert list(diagnostic.columns) == ["n_overlap_genes", "max_abs_m_s_difference"]
    assert diagnostic["n_overlap_genes"].tolist() == [2]
    assert abs(diagnostic["max_abs_m_s_difference"].iloc[0] - 0.5) <= 1e-9
    late = _table(out / "map_summary.tsv").set_index("method").loc["late_rules_phase1a"]
    columns = ["run_id", "n_bracket", "n_borrowed", "n_excluded", "applied", "check10_passed"]
    assert late[columns].tolist() == ["20261214T225531Z_phase1_d7", "3", "1", "1", "false", "true"]
    assert late["note"] == LATE_NOTE
    maps_tc = _table(out / "maps_tc.tsv")
    assert maps_tc["wbgene"].tolist() == [WBGENE[g] for g in TC_FIT]
    silent = {WBGENE[g] for g in ("L1", "L2", "PS1")}
    assert maps_tc["row_role"].tolist() == [
        "fit_byproduct_primary_silent" if g in silent else "main" for g in maps_tc["wbgene"]
    ]
    files = {name: anndata.read_h5ad(out / name) for name in OUTPUTS if name.endswith(".h5ad")}
    on_large, on_cole = files["cole_on_large.h5ad"], files["tintori_on_cole.h5ad"]
    assert on_large.shape == (23, 25) and on_cole.shape == (13, 20)
    assert on_large.var_names.tolist() == [WBGENE[g] for g in CL_FIT]
    assert on_cole.var_names.tolist() == [WBGENE[g] for g in TC_FIT if g not in ("L1", "L2", "PS1")]
    assert on_large.obs["fill_status"].astype(str).tolist() == COLE_FILL
    assert on_cole.obs["fill_status"].astype(str).tolist() == TINTORI_FILL
    assert files["cole_nodes.h5ad"].var_names.tolist() == [WBGENE[g] for g in COLE_VAR]
    assert files["tintori_nodes.h5ad"].var_names.tolist() == [WBGENE[g] for g in TINTORI_VAR]
    for name, data in files.items():
        assert ("cole_source" in data.uns["atlas"]) == (
            name not in {"tintori_nodes.h5ad", "tintori_replicates.h5ad"}
        )
        if "cole_source" in data.uns["atlas"]:
            assert data.uns["atlas"]["cole_source"] == COLE_SOURCE
    for name, ids in (
        ("cole_nodes.h5ad", [n for n, _, _ in COLE_NODES]),
        ("tintori_nodes.h5ad", [n for n, _, _ in TINTORI_NODES]),
        ("cole_replicates.h5ad", [f"CR{i:05d}" for i in range(1, 35)]),
        ("tintori_replicates.h5ad", [f"TR{i:05d}" for i in range(1, 41)]),
    ):
        assert files[name].obs_names.tolist() == ids
        assert files[name].obs.index.name == ("node_id" if "nodes" in name else "replicate_id")
    assert np.nanmax(np.abs(on_large.layers["d"][np.array(COLE_FILL) == "filled"])) > 10
    single = on_large.obs["n_exact_embryos"].to_numpy() == 1
    filled = on_large.obs["fill_status"].astype(str).eq("filled").to_numpy()
    assert np.isnan(on_large.layers["se_scaled"][single & filled]).all()
    assert np.isnan(on_large.layers["b1"][~filled]).all()


@pytest.mark.parametrize("key", list(INPUTS))
def test_hash(
    root_paths: dict[str, Path], tmp_path: Path, key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A wrong pinned hash raises before any input is parsed or any folder is made."""
    args = _arguments(root_paths, tmp_path)
    args["expected_sha256"][key] = "0" * 64

    def unexpected(*_args: object, **_kwargs: object) -> None:
        pytest.fail("parsed an input before checking every hash")

    monkeypatch.setattr(step2.pd, "read_csv", unexpected)
    monkeypatch.setattr(step2.h5py, "File", unexpected)
    monkeypatch.setattr(step2.json, "loads", unexpected)
    monkeypatch.setattr(step2.Path, "read_text", unexpected)
    with pytest.raises(DataContractError, match="input hash mismatch"):
        step2.run_step2(**args)
    assert list((tmp_path / "out").iterdir()) == []


@pytest.mark.parametrize("folder", ["output", "stage"])
def test_folders(
    root_paths: dict[str, Path], tmp_path: Path, folder: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Either existing folder is refused before any input is hashed."""
    args = _arguments(root_paths, tmp_path)
    output = args["output_dir"]
    (output if folder == "output" else output.with_name(output.name + ".partial")).mkdir()

    def unexpected(_path: Path) -> None:
        pytest.fail("hashed an input before checking the folders")

    monkeypatch.setattr(step2, "sha256_file", unexpected)
    with pytest.raises(DataContractError, match=f"{folder} folder exists"):
        step2.run_step2(**args)


RECORD_CASES = {
    "scaffold-nodes": ("scaffold_record", lambda r: r["outputs"].pop(0)),
    "scaffold-hash": ("scaffold_record", lambda r: r["outputs"][1].update(sha256="0" * 64)),
    "scaffold-input": ("scaffold_record", lambda r: r.update(inputs=[])),
    "phase1-hash": ("phase1_record", lambda r: r["outputs"][0].update(sha256="0" * 64)),
    "phase1-commit": ("phase1_record", lambda r: r.update(git_commit="0" * 40)),
    "phase1-dirty": ("phase1_record", lambda r: r.update(git_dirty=True)),
}


@pytest.mark.parametrize("case", list(RECORD_CASES))
def test_run_record_guards(root_paths: dict[str, Path], tmp_path: Path, case: str) -> None:
    """The step-1 and Phase 1a run records must name the pinned files, commit and clean state."""
    key, edit = RECORD_CASES[case]
    record = json.loads(root_paths[key].read_text())
    edit(record)
    changed = tmp_path / "records" / root_paths[key].name
    changed.parent.mkdir()
    changed.write_text(json.dumps(record))
    args = _arguments({**root_paths, key: changed}, tmp_path)
    with pytest.raises(DataContractError, match="run record"):
        step2.run_step2(**args)
    assert list((tmp_path / "out").iterdir()) == []


_TOUCHED: set[Path] = set()
_AUDIT_ROOT: list[Path] = []


def _audit(event: str, args: tuple) -> None:
    if event == "open" and _AUDIT_ROOT and isinstance(args[0], (str, Path)):
        path = Path(args[0])
        if path.is_relative_to(_AUDIT_ROOT[0]):
            _TOUCHED.add(path)


sys.addaudithook(_audit)


def test_files_read(
    root_paths: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Record every file opened and every HDF5 dataset read (spec r5 §7)."""
    args = _arguments(root_paths, tmp_path)
    opened: list[Path] = []
    datasets: list[tuple[Path, str]] = []
    original_init = h5py.File.__init__
    original_get = h5py.Dataset.__getitem__
    original_direct = h5py.Dataset.read_direct

    def init(obj: h5py.File, name: object, *a: object, **k: object) -> None:
        if isinstance(name, (str, Path)):
            opened.append(Path(name))
        original_init(obj, name, *a, **k)

    def get(obj: h5py.Dataset, *a: object, **k: object) -> object:
        datasets.append((Path(obj.file.filename), obj.name))
        return original_get(obj, *a, **k)

    def direct(obj: h5py.Dataset, *a: object, **k: object) -> object:
        datasets.append((Path(obj.file.filename), obj.name))
        return original_direct(obj, *a, **k)

    monkeypatch.setattr(h5py.File, "__init__", init)
    monkeypatch.setattr(h5py.Dataset, "__getitem__", get)
    monkeypatch.setattr(h5py.Dataset, "read_direct", direct)
    roots = [root_paths["cole_h5ad"].parents[1], tmp_path]
    _TOUCHED.clear()
    _AUDIT_ROOT[:] = [Path("/")]
    try:
        record = step2.run_step2(**args)
    finally:
        _AUDIT_ROOT.clear()
    touched = {p for p in _TOUCHED if any(p.is_relative_to(r) for r in roots)}
    stage = args["output_dir"].with_name("atlas_v1_step2.partial")
    staged = [stage / name for name in OUTPUTS]
    final = [args["output_dir"] / name for name in OUTPUTS]
    assert {*root_paths.values(), record} <= touched
    assert touched <= {*root_paths.values(), *staged, *final, record}
    h5ad = {root_paths[k] for k in ("cole_h5ad", "tintori_h5ad", "large_h5ad")}
    outputs_h5ad = {p for p in (*staged, *final) if p.suffix == ".h5ad"}
    assert h5ad <= set(opened) <= h5ad | outputs_h5ad
    assert root_paths["large_scaffold"] not in opened
    read = {(file, name) for file, name in datasets}
    assert not any(name.startswith("/layers") for file, name in read if file in h5ad)
    assert {name.split("/")[1] for file, name in read if file == root_paths["large_h5ad"]} == {
        "var"
    }
    assert {name.split("/")[1] for file, name in read if file == root_paths["tintori_h5ad"]} == {
        "obs",
        "var",
        "X",
    }


def test_imports() -> None:
    """The step-2 code imports none of the forbidden modules, and no matplotlib."""
    forbidden = {"endpoint", "powersim", "benchmark", "benchmark_inputs", "markertest", "u0067"}
    for name in ("src/lgi/atlas2.py", "scripts/atlas_v1_step2.py"):
        tree = ast.parse((PROJECT_ROOT / name).read_text())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
                imported.update(f"{node.module}.{alias.name}" for alias in node.names)
        assert not any(f"lgi.{module}" in imported for module in forbidden), name
        assert not any(module.split(".")[0] in {"matplotlib", "scripts"} for module in imported)


PRODUCTION_SHA256 = {
    "cole_h5ad": "2dfd628ebcaff1a0b7ee515e02c3938fb30dc07db7cbbb077db8b451bef93e80",
    "tintori_h5ad": "5da20bcf923e141105cbd918b4f7ac8009334ddbd13f6fbab248e1881e175a79",
    "large_h5ad": "78417763d90549789c6698bafbe57155e7ddf64e197af46d09ec71e0f7d65926",
    "large_scaffold": "cde5d98508cacd964f5eb804a333ec413e5a74cfc6de99b8719058a2ae8ab385",
    "ontology": "c37bcaee99cad0dfa3c9d498ae248950ebd5f8f9168a4f7faf3826074b7d236a",
    "stage_windows": "6ce383cb355f30c6aeea3bb034b0eaa832e30a020afd95e5fd4fe09c05c39a8c",
    "scaffold_nodes": "27fe492893e5fa6b958b2f5bc59a8e7087f5d2b605f761f8b435c81703bfc563",
    "anchor_sets": "a3e74ee6e105ad39476ea53fef0b62f0c71e0b50dec5974e906ecbab1c207901",
    "gene_groups": "782dd0c62fededef9fbc53252e18b42f02e859a1fc3fb1fa8058d0026948e37b",
    "noise_ceiling": "f7b13177aa0a4b37ca5ab59dbc32a7a5773e793a6273c5af94e3935fe5686ffd",
    "pseudobulk_cl_cole": "92616befd6dd7f3092c0bf0130a47ee20bfa19e07d893b35e34c2de95257c488",
    "pseudobulk_cl_large": "1cdc5e4aca32d2d8e7479ec632b6990a9355f740cac43ec33a7c798182620eba",
    "pseudobulk_tc_tintori": "654be8d9bd5fcafadcae367bd86228dad6c732e86e1c5e0e365790fe8ca0eef0",
    "pseudobulk_tc_cole": "d54b41b8e7dfbae077f4e406e10aea1e11cc483bee1cefc726eba0bdd3febd43",
    "unitwin_cole_large": "e79e39f091bc64b1deca7805fecaa4c0465c54953178b35d43fd1c2da3b0728a",
    "unitwin_tintori_cole": "4bdea91c211bb3b550b35dae0e7408e778e66b914a258dedbcc7fd366c4ccb1e",
    "late_gene_rules": "63ee56f8fc34c5891ef7441e1044c4181a972f8eeff983fb88e9609d0899614f",
    "scaffold_record": "2224d17c1939563c2a2e9c2ff8f703b6ab8320959bd7c74fb7a2280440eaf635",
    "phase1_record": "349d1d504a5e039f8add6b239aed3b3bc31ef95436b36303a099fc39e44208e8",
}
PRODUCTION_BASE = {
    "source_rows_cole": 840, "selected_cole": 814, "nodes_cole": 119, "tier_a_cole": 65,
    "tier_b_cole": 19, "tier_c_cole": 22, "tier_none_cole": 13, "replicates_cole": 527,
    "coverage_exact_cole": 319, "coverage_under_cole": 165, "coverage_over_cole": 43,
    "empty_clade_nodes_cole": 8, "source_rows_tintori": 164, "selected_tintori": 164,
    "nodes_tintori": 25, "tier_a_tintori": 25, "tier_b_tintori": 0, "tier_c_tintori": 0,
    "tier_none_tintori": 0, "replicates_tintori": 131, "coverage_exact_tintori": 129,
    "coverage_under_tintori": 2, "coverage_over_tintori": 0, "empty_clade_nodes_tintori": 6,
    "fill_stage_out_of_range_cole": 50, "fill_no_exact_embryo_cole": 1, "fill_filled_cole": 68,
    "fill_stage_out_of_range_tintori": 10, "fill_no_exact_embryo_tintori": 0,
    "fill_filled_tintori": 15, "fit_genes_cl": 4129, "fit_genes_tc": 4702,
    "main_genes_cl": 4129, "main_genes_tc": 4443, "estimation_mask_tc": 3714,
    "row_role_main_tc": 4443, "row_role_primary_silent_tc": 259, "cl_window_libraries": 95,
    "cl_fitted_libraries": 57, "tc_window_libraries": 44, "tc_fitted_libraries": 44,
    "tc_target_window_libraries": 30, "tc_target_fitted_libraries": 27,
    "b1g_terms_cl": ("AB", "C", "MS"), "b1g_terms_tc": ("AB", "pre"),
    "route_tc_own_fit": 4443, "route_tc_bracket_rule": 271, "route_tc_borrowed_rule": 284,
    "route_tc_no_tintori": 5, "route_tc_gap": 284, "route_tc_row6": 0, "route_tc_no_map": 14790,
    "route_tc_no_map_union": 26144, "route_cl_own_fit": 4129, "gene_union": 31431,
    "gene_union_absent": 11354, "estimation_cl": 3280, "evaluation_cl": 849, "held_out_cl": 819,
    "estimation_tc_fit": 3714, "evaluation_tc_fit": 988, "held_out_tc_fit": 966,
    "estimation_tc_main": 3512, "evaluation_tc_main": 931, "held_out_tc_main": 917,
    "cl_fit_windows_silent": 147, "cl_fit_windows_silent_estimation": 110,
    "cl_fit_windows_silent_evaluation": 37, "cl_fit_windows_silent_held_out": 32,
    "late_rows": 560, "late_overlap_genes": 128, "late_stratum_late_tc": 271,
    "late_stratum_borrowed": 284, "late_stratum_outside_tc_universe": 5,
    "late_rule_status_not_applied": 555, "z2z3_nodes_cole": 1, "z2z3_libraries_cole": 8,
    "z2z3_depths_cole": (5,),
    "map_summary_keys": tuple(sorted([
        "cl|b1|", "cl|b1g|", "cl|b1g|AB", "cl|b1g|C", "cl|b1g|MS", "tc|b1|", "tc|b1g|",
        "tc|b1g|AB", "tc|b1g|C", "tc|b1g|E", "tc|b1g|MS", "tc|b1g|pre", "tc|late_rules_phase1a|",
    ])),
}  # fmt: skip
COLE_COLUMNS = ("cl_n_window_libraries", "cl_n_fitted_libraries", "tc_n_target_window_libraries",
                "tc_n_target_fitted_libraries", "cl_founder_in_fit", "cl_b1g_term_fitted",
                "cl_ab_subclade_in_fit", "cl_stage_without_window")  # fmt: skip
TINTORI_COLUMNS = ("tc_n_window_libraries", "tc_n_fitted_libraries", "tc_founder_in_fit",
                   "tc_b1g_term_fitted", "tc_stage_without_window", "tc_early_excess")  # fmt: skip
PRODUCTION_SUPPORT_ROWS = {  # the r5 dry-run record §4, row by row
    "cole": {
        "1": ((0, 0), 0, 3, 3, (0, 1, 0), (0, 1, 0), (0, 0, 1), (0, 0, 1)),
        "2": ((0, 0), 0, 8, 8, (1, 1, 0), (1, 1, 0), (0, 1, 1), (0, 0, 2)),
        "4": ((0, 0), 0, 0, 0, (2, 2, 0), (2, 2, 0), (0, 2, 2), (0, 0, 4)),
        "8": ((0, 0), 0, 19, 16, (4, 2, 0), (4, 2, 0), (1, 1, 4), (0, 0, 6)),
        "15": ((17, 4), 8, 0, 0, (8, 3, 0), (8, 3, 0), (4, 2, 5), (0, 11, 0)),
        "28": ((18, 3), 12, 0, 0, (16, 4, 0), (16, 4, 0), (8, 4, 8), (0, 20, 0)),
        "51": ((60, 14), 37, 0, 0, (34, 4, 0), (34, 4, 0), (14, 8, 16), (0, 38, 0)),
        "102": ((0, 0), 0, 0, 0, (33, 4, 0), (33, 4, 0), (15, 8, 14), (0, 0, 37)),
    },
    "tintori": {
        "1-cell": ((5, 1), 5, (1, 0, 0), (1, 0, 0), (0, 1, 0), (1, 0, 0)),
        "2-cell": ((10, 2), 10, (2, 0, 0), (2, 0, 0), (0, 2, 0), (2, 0, 0)),
        "4-cell": ((0, 0), 0, (4, 0, 0), (4, 0, 0), (4, 0, 0), (0, 4, 0)),
        "8-cell": ((29, 6), 29, (8, 0, 0), (5, 3, 0), (0, 8, 0), (0, 8, 0)),
        "16-cell": ((0, 0), 0, (8, 2, 0), (4, 6, 0), (0, 0, 10), (0, 10, 0)),
    },
}
PRODUCTION_RELATIONS = {
    "cole_large": (25, 32, 32, 14, 193, 70, 20, 5, 115, 11, 2),
    "tintori_large": (2, 0, 1, 6, 35, 4, 14, 0, 25, 1, 1),
    "tintori_cole": (17, 4, 8, 8, 68, 28, 0, 0, 25, 0, 0),
}
PRODUCTION_NODE_FLAGS = {
    "cole": {"intermediate_large": (11, 108, 0), "no_relation_large": (3, 116, 0),
             "intermediate_cole": (0, 0, 119), "no_relation_cole": (0, 0, 119)},
    "tintori": {"intermediate_large": (1, 24, 0), "no_relation_large": (1, 24, 0),
                "intermediate_cole": (0, 25, 0), "no_relation_cole": (0, 25, 0)},
}  # fmt: skip


def test_production_arguments() -> None:
    """The production paths, hashes and counts equal the numbers typed here (spec r5 §§4, 8)."""
    args = step2.production_arguments()
    assert set(args) == {"paths", "output_dir", "runs_dir", "expected_sha256", "expected_counts"}
    assert args["paths"] == {key: DERIVED_DIR / name for key, name in INPUTS.items()}
    assert args["output_dir"] == DERIVED_DIR / "atlas_v1_step2"
    assert args["runs_dir"] == RUNS_DIR
    assert args["expected_sha256"] == PRODUCTION_SHA256
    support = {
        (dataset, stage): dict(zip(COLE_COLUMNS if dataset == "cole" else TINTORI_COLUMNS, row,
                                   strict=True))
        for dataset, rows in PRODUCTION_SUPPORT_ROWS.items()
        for stage, row in rows.items()
    }  # fmt: skip
    assert args["expected_counts"] == expand_counts(
        PRODUCTION_BASE, support, SUPPORT_NA, PRODUCTION_RELATIONS, PRODUCTION_NODE_FLAGS
    )


# --- each check, failing once on one corruption (spec r5 §7)


@pytest.fixture(scope="module")
def context(published: tuple[dict[str, object], Path]) -> dict[str, object]:
    """Rebuild the in-memory state every check reads from the published run."""
    args, record = published
    paths = args["paths"]
    frames = step2._read_inputs(paths)
    hashes = {key: sha256_file(path) for key, path in paths.items()}
    staged = step2._read_stage(args["output_dir"])
    rebuilt = {segment: step2._rebuild_inputs(frames, segment) for segment in ("cl", "tc")}
    assigned = step2._check_assignment(staged, frames)
    return {
        "paths": paths,
        "frames": frames,
        "hashes": hashes,
        "pointer": step2._check_records(paths, hashes),
        "staged": staged,
        "rebuilt": rebuilt,
        "refits": {segment: step2._refit(rebuilt[segment]) for segment in rebuilt},
        "assigned": assigned,
        "recomputed": step2._check_values(staged, paths, assigned),
        "parameters": json.loads(record.read_text())["parameters"],
        "expected": copy.deepcopy(EXPECTED_COUNTS),
    }


def _fresh(context: dict[str, object]) -> dict[str, object]:
    staged = context["staged"]
    return {
        **context,
        "frames": {k: v.copy() for k, v in context["frames"].items()},
        "staged": {
            "tables": {k: v.copy() for k, v in staged["tables"].items()},
            "files": {k: v.copy() for k, v in staged["files"].items()},
            "folder": staged["folder"],
        },
        "assigned": copy.deepcopy(context["assigned"]),
        "recomputed": copy.deepcopy(context["recomputed"]),
        "parameters": copy.deepcopy(context["parameters"]),
        "expected": copy.deepcopy(context["expected"]),
    }


def _run_check(c: dict[str, object], number: int) -> None:
    staged, frames = c["staged"], c["frames"]
    if number == 1:
        step2._check_counts(staged, frames, c["expected"])
    elif number == 2:
        step2._check_assignment(staged, frames)
    elif number == 3:
        step2._check_corrected(staged, c["rebuilt"], c["refits"], c["recomputed"], c["assigned"])
    elif number == 4:
        step2._check_distance(staged, c["rebuilt"], c["refits"], c["recomputed"])
    elif number == 5:
        step2._check_values(staged, c["paths"], c["assigned"])
    elif number == 6:
        step2._check_metadata(staged, frames, c["paths"], c["hashes"])
    elif number == 7:
        step2._check_relations(staged, frames)
    elif number == 8:
        step2._check_fit_genes(frames, c["rebuilt"], c["expected"])
    elif number == 9:
        step2._check_maps(staged, frames, c["rebuilt"], c["refits"])
    else:
        step2._check_late(
            staged, frames, c["rebuilt"], c["refits"], c["pointer"], c["parameters"],
            c["expected"],
        )  # fmt: skip


@pytest.mark.parametrize("number", range(1, 11))
def test_checks_pass_unchanged(context: dict[str, object], number: int) -> None:
    """Each check passes on the published run."""
    _run_check(_fresh(context), number)


def _set(table: str, row: object, column: str, value: str) -> Callable[[dict], None]:
    def edit(c: dict) -> None:
        frame = c["staged"]["tables"][table]
        frame.loc[frame.index[row] if isinstance(row, int) else row, column] = value

    return edit


def _where(table: str, column: str, equals: str, target: str, value: str) -> Callable[[dict], None]:
    def edit(c: dict) -> None:
        frame = c["staged"]["tables"][table]
        frame.loc[frame[column].eq(equals), target] = value

    return edit


def _layer(file: str, layer: str, row: int, change: Callable[[np.ndarray], np.ndarray]) -> Callable:
    def edit(c: dict) -> None:
        data = c["staged"]["files"][file]
        values = data.X if layer == "X" else data.layers[layer]
        values[row] = change(values[row])

    return edit


def _cole_row(stage_label: tuple[str, str]) -> int:
    return [(label, stage) for _, label, stage in COLE_NODES].index(stage_label)


def _filled_with_term() -> int:
    return _cole_row(("ABala", "15"))


def _swap(table: str, column: str, a: int, b: int) -> Callable[[dict], None]:
    def edit(c: dict) -> None:
        frame = c["staged"]["tables"][table]
        i, j = frame.index[a], frame.index[b]
        frame.loc[[i, j], column] = frame.loc[[j, i], column].to_numpy()

    return edit


def _uns(file: str, key: str, value: object) -> Callable[[dict], None]:
    def edit(c: dict) -> None:
        c["staged"]["files"][file].uns["atlas"][key] = value

    return edit


def _append_relation(row: dict) -> Callable[[dict], None]:
    def edit(c: dict) -> None:
        tables = c["staged"]["tables"]
        tables["relations.tsv"] = pd.concat([tables["relations.tsv"], pd.DataFrame([row])],
                                            ignore_index=True)  # fmt: skip

    return edit


def _relation(source: str, target: str, kind: str) -> Callable[[pd.DataFrame], pd.Series]:
    return lambda f: (
        f["source_label_set"].eq(source) & f["target_label_set"].eq(target) & f["relation"].eq(kind)
    )


def _edit_relation(source: str, target: str, kind: str, column: str, value: str) -> Callable:
    def edit(c: dict) -> None:
        frame = c["staged"]["tables"]["relations.tsv"]
        frame.loc[_relation(source, target, kind)(frame), column] = value

    return edit


def _drop_relation(source: str, target: str, kind: str) -> Callable:
    def edit(c: dict) -> None:
        tables = c["staged"]["tables"]
        frame = tables["relations.tsv"]
        tables["relations.tsv"] = frame.loc[~_relation(source, target, kind)(frame)]

    return edit


def _plus(delta: float) -> Callable[[np.ndarray], np.ndarray]:
    return lambda values: values + delta


def _obs_edit(file: str, edit: Callable[[pd.DataFrame], None]) -> Callable[[dict], None]:
    def run(c: dict) -> None:
        edit(c["staged"]["files"][file].obs)

    return run


def _rename_index(obs: pd.DataFrame) -> None:
    obs.index.name = "id"


def _late_text(column: str, gene: str, value: str) -> Callable[[dict], None]:
    def edit(c: dict) -> None:
        late = c["frames"]["late_gene_rules"]
        late.loc[late["wbgene"].eq(WBGENE[gene]), column] = value

    return edit


def _unexpress(c: dict) -> None:
    groups = c["frames"]["gene_groups"]
    groups.loc[groups["wbgene"].eq(WBGENE["D01"]), "expressed_cl"] = False


def _maps_off(segment: str, column: str, gene: str, factor: float) -> Callable[[dict], None]:
    def edit(c: dict) -> None:
        frame = c["staged"]["tables"][f"maps_{segment}.tsv"]
        at = frame["wbgene"].eq(WBGENE[gene])
        frame.loc[at, column] = f"{float(frame.loc[at, column].iloc[0]) * factor + 1e-6:.10g}"

    return edit


def _summary(method: str, group: str, column: str, value: str) -> Callable[[dict], None]:
    def edit(c: dict) -> None:
        frame = c["staged"]["tables"]["map_summary.tsv"]
        at = frame["method"].eq(method) & frame["group"].eq(group)
        frame.loc[at, column] = value

    return edit


def _drop_row(table: str, column: str, value: str) -> Callable[[dict], None]:
    def edit(c: dict) -> None:
        frame = c["staged"]["tables"][table]
        c["staged"]["tables"][table] = frame.loc[frame[column].ne(value)]

    return edit


def _first_over(obs: pd.DataFrame) -> None:
    obs.iloc[0, obs.columns.get_loc("coverage")] = "over"


def _drop_group_column(c: dict) -> None:
    tables = c["staged"]["tables"]
    tables["maps_cl.tsv"] = tables["maps_cl.tsv"].drop(columns="r_MS")


def _extra_summary_row(c: dict) -> None:
    tables = c["staged"]["tables"]
    frame = tables["map_summary.tsv"]
    row = frame.loc[frame["method"].eq("b1g") & frame["group"].eq("C")].assign(group="D")
    tables["map_summary.tsv"] = pd.concat([frame, row], ignore_index=True)


def _repeat_late_row(c: dict) -> None:
    tables = c["staged"]["tables"]
    frame = tables["map_summary.tsv"]
    late = frame.loc[frame["method"].eq("late_rules_phase1a")]
    tables["map_summary.tsv"] = pd.concat([frame, late], ignore_index=True)


def _diagnostic_with_gene(c: dict) -> None:
    table = c["staged"]["tables"]["late_rules_diagnostic.tsv"]
    table.insert(0, "wbgene", WBGENE["L1"])


def _pointer_commit(c: dict) -> None:
    c["parameters"]["late_gene_pointer"]["git_commit"] = "0" * 40


def _expected(key: str, value: object) -> Callable[[dict], None]:
    def edit(c: dict) -> None:
        c["expected"][key] = value

    return edit


def _d_inside(c: dict) -> None:
    data = c["staged"]["files"]["cole_on_large.h5ad"]
    d = data.layers["d"]
    zero = np.argwhere(d == 0.0)[0]
    d[tuple(zero)] = 1e-13


def _d_nan(c: dict) -> None:
    data = c["staged"]["files"]["cole_on_large.h5ad"]
    d = data.layers["d"]
    finite = np.argwhere(np.isfinite(d))[0]
    d[tuple(finite)] = np.nan


def _d_outside(c: dict) -> None:
    data = c["staged"]["files"]["tintori_on_cole.h5ad"]
    d = data.layers["d"]
    outside = np.argwhere(np.abs(d) > 0.01)[0]
    d[tuple(outside)] *= 1.0 + 1e-9


def _se_scaled_zero(c: dict) -> None:
    data = c["staged"]["files"]["cole_on_large.h5ad"]
    data.layers["se_scaled"][_cole_row(("ABalp", "15"))] = 0.0


def _no_term(c: dict) -> None:
    data = c["staged"]["files"]["cole_on_large.h5ad"]
    row = _filled_with_term()
    data.layers["b1g"][row] = data.layers["b1"][row]


def _extra_layer(c: dict) -> None:
    data = c["staged"]["files"]["tintori_nodes.h5ad"]
    data.layers["extra"] = data.X.copy()


def _var_name(c: dict) -> None:
    var = c["staged"]["files"]["cole_replicates.h5ad"].var
    var["ws290_name"] = var["ws290_name"].cat.rename_categories(lambda name: name + "x")


def _flip_coverage(c: dict) -> None:
    frame = c["staged"]["tables"]["own_replicates.tsv"]
    first = frame.index[0]
    frame.loc[first, "coverage"] = "under" if frame.loc[first, "coverage"] == "exact" else "exact"


def _no_parent(c: dict) -> None:
    ontology = c["frames"]["ontology"]
    ontology.loc[ontology["name"].eq("AB"), "parent"] = ""


def _other_clade(c: dict) -> None:
    ontology = c["frames"]["ontology"]
    ontology.loc[ontology["name"].eq("ABalap"), "clade"] = "MS"


def _assigned_exact(c: dict) -> None:
    nodes = c["assigned"]["nodes"]
    nodes.loc[nodes["node_id"].eq("C0004"), "n_exact_embryos"] = 1


def _swap_fill(obs: pd.DataFrame) -> None:
    rows, column = [0, _filled_with_term()], obs.columns.get_loc("fill_status")
    obs.iloc[rows, column] = obs.iloc[rows[::-1], column].to_numpy()


def _lose_gene(c: dict) -> None:
    genes = c["recomputed"]["cole"]["genes"]
    genes[genes.index(WBGENE["D05"])] = "WBGene99999999"


def _phantom_gene(c: dict) -> None:
    groups = c["frames"]["gene_groups"]
    row = groups.iloc[[0]].assign(wbgene="WBGene99999999", expressed_cl=True)
    c["frames"]["gene_groups"] = pd.concat([groups, row], ignore_index=True)


def _diagnostic_max(c: dict) -> None:
    c["staged"]["tables"]["late_rules_diagnostic.tsv"].loc[0, "max_abs_m_s_difference"] = "0.6"


def _summary_order(c: dict) -> None:
    frame = c["staged"]["tables"]["summary.tsv"]
    order = [1, 0, *range(2, len(frame))]
    c["staged"]["tables"]["summary.tsv"] = frame.iloc[order].reset_index(drop=True)


def _mixed_kind(c: dict) -> None:
    c["frames"]["cole_obs"].loc["c16", "cells_per_library"] = 2  # C0004 keeps c19, c21 at 1


def _repeat_route(c: dict) -> None:
    frame = c["staged"]["tables"]["gene_routes.tsv"]
    c["staged"]["tables"]["gene_routes.tsv"] = pd.concat([frame.iloc[:1], frame], ignore_index=True)


def _overlap_both(c: dict) -> None:
    c["expected"]["late_overlap_genes"] = 3
    c["staged"]["tables"]["late_rules_diagnostic.tsv"].loc[0, "n_overlap_genes"] = "3"


CORRUPTIONS = {
    "1.tier_c_cole": (1, _expected("tier_c_cole", 12)),
    "1.support_cole_28_cl_n_window_libraries": (
        1,
        _expected("support_cole_28_cl_n_window_libraries", 5),
    ),
    "1.summary": (1, _set("summary.tsv", 0, "value", "999")),
    "1.summary-row": (1, _drop_row("summary.tsv", "quantity", "cole_source")),
    "1.summary-order": (1, _summary_order),
    "2.status": (2, _where("library_assignment.tsv", "obs_id", "c39", "status", "selected")),
    "2.nodes": (2, _set("own_nodes.tsv", 0, "window_hi", "0")),
    "2.nodes-group": (2, _where("own_nodes.tsv", "node_id", "C0015", "b1g_group", "AB")),
    "2.nodes-exact": (2, _where("own_nodes.tsv", "node_id", "C0004", "n_exact_embryos", "1")),
    "2.replicates": (2, _set("own_replicates.tsv", 0, "cells_sum", "9")),
    "2.replicates-coverage": (2, _flip_coverage),
    "2.lineage": (2, _no_parent),
    "2.lineage-founder": (2, _other_clade),
    "2.lineage-kind": (2, _mixed_kind),
    "2.node": (2, _swap("library_assignment.tsv", "node_id", 15, 16)),
    "2.node-replicate": (2, _swap("library_assignment.tsv", "replicate_id", 15, 18)),
    "2.total": (2, _set("own_nodes.tsv", 0, "n_libraries", "3")),
    "2.roster": (2, _drop_row("library_assignment.tsv", "obs_id", "c17")),
    "2.unselected": (2, _where("library_assignment.tsv", "obs_id", "c40", "node_id", "C0010")),
    "3.empty": (3, _layer("cole_on_large.h5ad", "b1", 0, lambda v: np.zeros_like(v))),
    "3.b1": (3, _layer("cole_on_large.h5ad", "b1", 3, _plus(1e-9))),
    "3.b1g": (3, _no_term),
    "3.se_scaled": (3, _se_scaled_zero),
    "3.se_scaled-exact": (3, _assigned_exact),
    "3.fill_status": (3, _obs_edit("cole_on_large.h5ad", _swap_fill)),
    "3.genes": (3, _lose_gene),
    "3.se_scaled-value": (3, _layer("cole_on_large.h5ad", "se_scaled", 3, _plus(1e-9))),
    "3.finite": (3, _layer("tintori_on_cole.h5ad", "b1g", 0, lambda v: np.where(
        np.arange(v.size) == 0, np.nan, v))),
    "4.inside": (4, _d_inside),
    "4.outside": (4, _d_outside),
    "4.nan": (4, _d_nan),
    "4.genes": (4, _lose_gene),
    "5.X": (5, _layer("cole_nodes.h5ad", "X", -1, _plus(1e-9))),
    "5.se": (5, _layer("tintori_nodes.h5ad", "se", -1, _plus(1e-9))),
    "5.all_embryos": (5, _layer("cole_nodes.h5ad", "all_embryos", -1, _plus(1e-9))),
    "5.replicates": (5, _layer("cole_replicates.h5ad", "X", -1, _plus(1e-9))),
    "5.corrected_x": (5, _layer("tintori_on_cole.h5ad", "X", -1, _plus(1e-9))),
    "6.uns_keys": (6, _uns("cole_nodes.h5ad", "width", 50.0)),
    "6.uns_type": (6, _uns("cole_on_large.h5ad", "cp_scale", True)),
    "6.uns_type-int": (6, _uns("cole_on_large.h5ad", "cp_scale", 10000)),
    "6.routes": (6, _swap("gene_routes.tsv", "wbgene", 0, 1)),
    "6.routes-repeat": (6, _repeat_route),
    "6.var-subset": (6, _phantom_gene),
    "6.uns_value": (6, _uns("tintori_on_cole.h5ad", "fill_stages", "1-cell|2-cell|4-cell")),
    "6.uns_value-commit": (6, _uns("cole_nodes.h5ad", "git_commit", "0" * 40)),
    "6.layers": (6, _extra_layer),
    "6.shape": (6, _drop_row("own_nodes.tsv", "node_id", "C0023")),
    "6.index": (6, _swap("own_nodes.tsv", "node_id", 0, 1)),
    "6.obs_columns": (6, _obs_edit("cole_nodes.h5ad", lambda o: o.__setitem__("extra", "x"))),
    "6.var": (6, _var_name),
    "6.index_name": (6, _obs_edit("cole_nodes.h5ad", _rename_index)),
    "6.id_column": (6, _obs_edit("tintori_nodes.h5ad", lambda o: o.insert(0, "node_id", o.index))),
    "6.obs_text": (6, _obs_edit("cole_replicates.h5ad", _first_over)),
    "6.obs_text-value": (6, _set("own_nodes.tsv", 0, "tier", "A")),
    "7.unique": (7, lambda c: _append_relation(
        c["staged"]["tables"]["relations.tsv"].iloc[0].to_dict())(c)),
    "7.generations": (7, _edit_relation("ABar", "ABarpa", "ancestor_of", "generations", "1")),
    "7.labels": (7, _edit_relation("ABar", "ABarpa", "ancestor_of", "target_label_set", "ABarp")),
    "7.pooled": (7, _append_relation({
        "source_dataset": "tintori", "source_label_set": "Ca|Cp", "target_dataset": "cole",
        "target_label_set": "Ca|Cp", "relation": "equal", "generations": "0",
        "n_witnesses": "2", "target_nodes": "C0012", "target_modal_node": ""})),
    "7.rows": (7, _drop_relation("MSaa", "MS", "descendant_of")),
    "7.target_nodes": (7, _edit_relation("ABa", "ABa", "equal", "target_modal_node", "L0002")),
    "7.flags": (7, _where("own_nodes.tsv", "node_id", "C0010", "intermediate_large", "false")),
    "7.flags-cole": (7, _where("own_nodes.tsv", "node_id", "C0001", "intermediate_cole", "false")),
    "8.genes": (8, _unexpress),
    "8.mask": (8, _expected("estimation_mask_tc", 19)),
    "9.wbgene": (9, _swap("maps_cl.tsv", "wbgene", 0, 1)),
    "9.estimation": (9, _set("maps_tc.tsv", 0, "estimation", "false")),
    "9.row_role": (9, _set("maps_tc.tsv", 0, "row_role", "fit_byproduct_primary_silent")),
    "9.groups": (9, _drop_group_column),
    "9.values": (9, _maps_off("cl", "gamma_star", "D05", 1.0)),
    "9.values-w_max": (9, _maps_off("tc", "w_max", "TCO", 1.0)),
    "9.summary": (9, _summary("b1g", "", "tau2_grp", "0.123")),
    "9.summary-k": (9, _summary("b1g", "C", "k", "2")),
    "9.summary_keys": (9, _extra_summary_row),
    "10.rows": (10, _expected("late_rows", 6)),
    "10.routes": (10, _where("gene_routes.tsv", "wbgene", WBGENE["B1"], "route_tc", "gap")),
    "10.decile": (10, _late_text("decile", "L1", "1")),
    "10.summary": (10, _summary("late_rules_phase1a", "", "run_id", "20261214T225531Z_other")),
    "10.summary-count": (10, _summary("late_rules_phase1a", "", "n_bracket", "2")),
    "10.summary-applied": (10, _summary("late_rules_phase1a", "", "applied", "true")),
    "10.summary-rows": (10, _repeat_late_row),
    "10.run_record": (10, _pointer_commit),
    "10.diagnostic": (10, _diagnostic_with_gene),
    "10.diagnostic-max": (10, _diagnostic_max),
    "10.diagnostic-result": (10, _overlap_both),
    "10.diagnostic-text": (10, _set("late_rules_diagnostic.tsv", 0, "max_abs_m_s_difference",
                                    "bad")),
}  # fmt: skip


@pytest.mark.parametrize("case", list(CORRUPTIONS))
def test_check_fails_once(context: dict[str, object], case: str) -> None:
    """One corruption makes its check raise with its own condition name."""
    number, edit = CORRUPTIONS[case]
    fresh = _fresh(context)
    edit(fresh)
    condition = case.split("-")[0].replace(".", r"\.")
    with pytest.raises(DataContractError, match=rf"^check {condition}:"):
        _run_check(fresh, number)


def test_check_4_accepts_the_boundary_band(context: dict[str, object]) -> None:
    """An x within 1e-12 of a bound passes whichever side the staged d fell on."""
    fresh = _fresh(context)
    data = fresh["staged"]["files"]["cole_on_large.h5ad"]
    genes = data.var_names.astype(str).tolist()
    rebuilt = fresh["rebuilt"]["cl"]
    window = step2.atlas2.reindex_genes(rebuilt["x"], rebuilt["genes"], genes)
    low = window.min(axis=0)
    recomputed = fresh["recomputed"]["cole"]
    column = recomputed["genes"].index(genes[0])
    row = _filled_with_term()
    recomputed["X"][row, column] = low[0] + 5e-13
    data.layers["d"][row, 0] = -1e-14
    _run_check(fresh, 4)
    data.layers["d"][row, 0] = -1e-3
    with pytest.raises(DataContractError, match=r"^check 4\.boundary:"):
        _run_check(fresh, 4)


@pytest.mark.parametrize("segment", ["cl", "tc"])
def test_check_9_windows(context: dict[str, object], segment: str) -> None:
    """A flagged window without its unit-window row fails the independent rebuild."""
    frames = _fresh(context)["frames"]
    key = "unitwin_cole_large" if segment == "cl" else "unitwin_tintori_cole"
    frames[key] = frames[key].iloc[1:]
    with pytest.raises(DataContractError, match=r"^check 9\.windows:"):
        step2._rebuild_inputs(frames, segment)


UNS_COMMON = {"schema", "kind", "dataset", "scale", "cp_scale", "git_commit"} | {
    f"sha256_{Path(name).stem}" for name in INPUTS.values()
}
UNS_FILES = {  # file -> (kind, dataset, segment, fill_stages, cole_source)
    "cole_nodes.h5ad": ("own_node", "cole", None, None, True),
    "tintori_nodes.h5ad": ("own_node", "tintori", None, None, False),
    "cole_replicates.h5ad": ("own_replicate", "cole", None, None, True),
    "tintori_replicates.h5ad": ("own_replicate", "tintori", None, None, False),
    "cole_on_large.h5ad": ("corrected", "cole", "cl", "15|28|51", True),
    "tintori_on_cole.h5ad": ("corrected", "tintori", "tc", "1-cell|2-cell|4-cell|8-cell", True),
}


@pytest.mark.parametrize("name", list(UNS_FILES))
def test_uns_round_trip(
    published: tuple[dict[str, object], Path], tmp_path: Path, name: str
) -> None:
    """The uns keys and values of spec r5 §5, typed here; a written copy reads back equal."""
    args, _ = published
    data = anndata.read_h5ad(args["output_dir"] / name)
    kind, dataset, segment, fill_stages, cole = UNS_FILES[name]
    keys = UNS_COMMON | ({"segment", "fill_stages"} if segment else set())
    keys |= {"cole_source"} if cole else set()
    found = data.uns["atlas"]
    assert set(found) == keys
    for value in found.values():
        assert isinstance(value, (str, int, float)) and not isinstance(value, (bool, np.bool_))
    assert (found["schema"], found["kind"], found["dataset"], found["scale"]) == (
        "lgi-node-table-2",
        kind,
        dataset,
        "log1p_cp10k",
    )
    assert found["cp_scale"] == 10000.0
    for key, path in args["paths"].items():
        assert found[f"sha256_{path.stem}"] == args["expected_sha256"][key]
    if segment:
        assert (found["segment"], found["fill_stages"]) == (segment, fill_stages)
    data.obs.index = data.obs.index.astype(object)
    data.var.index = data.var.index.astype(object)
    data.write_h5ad(tmp_path / name, compression="gzip")
    assert node_tables_equal(data, anndata.read_h5ad(tmp_path / name))


def test_gene_groups_read_without_max_mean(root_paths: dict[str, Path]) -> None:
    """The gene-group table is read without its max_mean_* columns (D140)."""
    frames = step2._read_inputs(root_paths)
    assert not [c for c in frames["gene_groups"].columns if c.startswith("max_mean_")]
    assert "late_tc" in frames["gene_groups"].columns


def test_input_keys(root_paths: dict[str, Path], tmp_path: Path) -> None:
    """A missing input key is refused before any hash is computed."""
    args = _arguments(root_paths, tmp_path)
    del args["paths"]["ontology"]
    with pytest.raises(DataContractError, match="input keys differ"):
        step2.run_step2(**args)


@pytest.mark.parametrize("name", ["P0", ""])
def test_ontology_names(root_paths: dict[str, Path], tmp_path: Path, name: str) -> None:
    """A repeated or empty ontology name is refused when the inputs are read."""
    ontology = pd.read_csv(root_paths["ontology"], sep="\t", dtype=str, keep_default_na=False)
    ontology.loc[len(ontology)] = [name, "P0", "", "", ""]
    path = tmp_path / "sulston_cells.tsv"
    _tsv(ontology, path)
    with pytest.raises(DataContractError, match="ontology names"):
        step2._read_inputs({**root_paths, "ontology": path})


def test_summary_rows_group_terms() -> None:
    """Group rows: one per group present, method b1g; no term at k = 1 or k = K (spec r5 §7)."""
    rng = np.random.default_rng(7)
    x = rng.normal(size=(3, 6))
    z = x + 0.3 + rng.normal(scale=0.1, size=(3, 6))
    arguments = (
        np.ones(6, dtype=bool),
        np.full(6, 0.2),
        np.full(6, 0.2),
        np.full(3, 3),
        np.full(3, 3),
    )
    for groups, wanted in (
        (["AB", "AB", "C"], {"AB": (2, True), "C": (1, False)}),
        (["MS", "MS", "MS"], {"MS": (3, False)}),
    ):
        fit = fit_b1(x, z, *arguments)
        fit_g = fit_b1g(x, z, np.array(groups), *arguments)
        rows = step2._summary_rows("cl", fit, fit_g)
        group_rows = [row for row in rows if row["group"] != ""]
        assert len(group_rows) == len(wanted)
        assert [row["method"] for row in rows if row["group"] == ""] == ["b1", "b1g"]
        assert {row["group"]: (row["k"], row["term_fitted"]) for row in group_rows} == wanted
        assert {row["method"] for row in group_rows} == {"b1g"}


@pytest.mark.parametrize("side", ["high", "low", "high-inside", "low-inside"])
def test_check_4_classifies_by_the_signed_difference(context: dict[str, object], side: str) -> None:
    """A point is outside (or inside) when its signed distance from a bound exceeds 1e-12.

    The cases are those where bound ± 1e-12 rounds onto x, so the addition form calls
    them boundary-band points instead.
    """
    bound, tol = 1.5, 1e-12  # spec r5 §8 check 4: "by more than 1e-12"
    high = side.startswith("high")
    inward = side.endswith("inside")
    x = bound + tol if high != inward else bound - tol
    if not inward:
        beyond = x - bound if high else bound - x
        in_band = not (x > bound + tol) if high else not (x < bound - tol)
    else:
        beyond = bound - x if high else x - bound
        in_band = not (x < bound - tol) if high else not (x > bound + tol)
    assert beyond > tol and in_band  # the case the signed difference decides
    other = bound - 1.0 if high else bound + 1.0
    fresh = _fresh(context)
    fresh["rebuilt"] = copy.deepcopy(context["rebuilt"])
    data = fresh["staged"]["files"]["cole_on_large.h5ad"]
    gene = data.var_names[0]
    rebuilt = fresh["rebuilt"]["cl"]
    fit_column = rebuilt["genes"].index(gene)
    rebuilt["x"][:, fit_column] = other
    rebuilt["x"][0, fit_column] = bound
    recomputed = fresh["recomputed"]["cole"]
    column = recomputed["genes"].index(gene)
    finite = np.isfinite(recomputed["X"][:, column])
    row = _filled_with_term()
    assert finite[row]
    recomputed["X"][finite, column] = (bound + other) / 2
    recomputed["X"][row, column] = x
    d = data.layers["d"]
    d[finite, 0] = 0.0
    s_s = fresh["refits"]["cl"][0].s_s[fit_column]
    if not inward:
        d[row, 0] = (x - bound) / (s_s + step2.SCALE_EPS)
        _run_check(fresh, 4)
        return
    d[row, 0] = 0.5e-12 / (s_s + step2.SCALE_EPS)  # small enough for the boundary band
    with pytest.raises(DataContractError, match=r"^check 4\.inside:"):
        _run_check(fresh, 4)


def test_selected_count_must_be_an_integer(context: dict[str, object]) -> None:
    """A missing count raises DataContractError on a selected row and is ignored elsewhere."""
    obs = _fresh(context)["frames"]["cole_obs"]
    selected = step2._selected(obs)
    obs["cells_per_library"] = obs["cells_per_library"].astype(float)
    obs.loc[~selected, "cells_per_library"] = np.nan
    assert len(step2._candidates(obs, "cole")) == int(selected.sum())
    obs.loc[selected[selected].index[0], "cells_per_library"] = np.nan
    with pytest.raises(DataContractError, match="^cole selected rows:"):
        step2._candidates(obs, "cole")


def test_build_ignores_a_missing_unselected_count(context: dict[str, object]) -> None:
    """A NaN count on c39, which is not selected, does not stop the build (spec r5 §3)."""
    fresh = _fresh(context)
    obs = fresh["frames"]["cole_obs"]
    assert not step2._selected(obs)["c39"]
    obs["cells_per_library"] = obs["cells_per_library"].astype(float)
    obs.loc["c39", "cells_per_library"] = np.nan
    built = step2._build(fresh["frames"], fresh["paths"], fresh["hashes"], fresh["pointer"])
    library = built["library"]
    row = library.loc[library["dataset"].eq("cole") & library["obs_id"].eq("c39")]
    assert row["status"].tolist() == ["not_candidate"]
    assert row[["node_id", "replicate_id"]].fillna("").astype(str).values.tolist() == [["", ""]]


def test_build_refuses_a_missing_selected_count(context: dict[str, object]) -> None:
    """The build itself reads counts through ``_candidates``: a NaN on c01 raises before output."""
    fresh = _fresh(context)
    obs = fresh["frames"]["cole_obs"]
    assert step2._selected(obs)["c01"]
    obs["cells_per_library"] = obs["cells_per_library"].astype(float)
    obs.loc["c01", "cells_per_library"] = np.nan
    with pytest.raises(DataContractError, match="^cole selected rows:"):
        step2._build(fresh["frames"], fresh["paths"], fresh["hashes"], fresh["pointer"])


@pytest.mark.parametrize(
    ("key", "change"),
    [("X", "no_gzip"), ("X", "float32"), ("layers/se", "no_gzip"), ("X", "sparse")],
)
def test_check_6_storage(context: dict[str, object], tmp_path: Path, key: str, change: str) -> None:
    """A staged X or layer that is not a dense gzip float64 array fails check 6."""
    fresh = _fresh(context)
    for name in step2.H5AD_FILES:
        shutil.copy(fresh["staged"]["folder"] / name, tmp_path / name)
    with h5py.File(tmp_path / "cole_nodes.h5ad", "r+") as handle:
        values, attrs = handle[key][()], dict(handle[key].attrs)
        del handle[key]
        if change == "no_gzip":
            handle.create_dataset(key, data=values).attrs.update(attrs)
        elif change == "float32":
            array = handle.create_dataset(key, data=values.astype(np.float32), compression="gzip")
            array.attrs.update(attrs)
        else:  # a CSR group in place of the dense array
            group = handle.create_group(key)
            group.attrs.update({"encoding-type": "csr_matrix", "encoding-version": "0.1.0",
                                "shape": values.shape})  # fmt: skip
            rows, cols = np.nonzero(values)
            group.create_dataset("data", data=values[rows, cols], compression="gzip")
            group.create_dataset("indices", data=cols, compression="gzip")
            group.create_dataset("indptr", data=np.searchsorted(rows, np.arange(len(values) + 1)))
    fresh["staged"]["folder"] = tmp_path
    with pytest.raises(DataContractError, match=r"^check 6\.storage:"):
        _run_check(fresh, 6)


CHECKS = (  # the run order: checks 1, 2, 6, 7, 8, 9, 5, 3, 4, 10
    "_check_counts", "_check_assignment", "_check_metadata", "_check_relations",
    "_check_fit_genes", "_check_maps", "_check_values", "_check_corrected",
    "_check_distance", "_check_late",
)  # fmt: skip


class _Stop(Exception):
    pass


@pytest.mark.parametrize("name", [*CHECKS, None])
def test_run_calls_every_check(
    root_paths: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str | None,
) -> None:
    """Every check runs once, in order; one that fails publishes nothing and writes no record.

    With no failure (``name`` None) the run publishes and records, and checks 3 and 5 get
    the very object check 2 returned (spec r5 §8: "from check 2").
    """
    args = _arguments(root_paths, tmp_path)
    calls: list[tuple[str, tuple, object]] = []
    originals = {check: getattr(step2, check) for check in CHECKS}
    for check in CHECKS:

        def spy(*a: object, _check: str = check, _run: Callable = originals[check],
                **k: object) -> object:  # fmt: skip
            if _check == name:
                calls.append((_check, a, None))
                raise _Stop(_check)
            result = _run(*a, **k)
            calls.append((_check, a, result))
            return result

        monkeypatch.setattr(step2, check, spy)
    if name is not None:
        with pytest.raises(_Stop):
            step2.run_step2(**args)
        assert [call[0] for call in calls] == list(CHECKS[: CHECKS.index(name) + 1])
        assert not args["output_dir"].exists()
        assert not args["runs_dir"].exists() or not any(args["runs_dir"].iterdir())
        return
    record = step2.run_step2(**args)
    assert [call[0] for call in calls] == list(CHECKS)
    assert {path.name for path in args["output_dir"].iterdir()} == OUTPUTS
    assert record.is_file() and record.parent == args["runs_dir"]
    by_name = {call[0]: call for call in calls}
    assigned = by_name["_check_assignment"][2]
    assert by_name["_check_values"][1][-1] is assigned
    assert by_name["_check_corrected"][1][-1] is assigned


KEYED = {
    "library_assignment.tsv": ("library",),
    "own_nodes.tsv": ("own_nodes",),
    "own_replicates.tsv": ("replicates",),
    "relations.tsv": ("relations",),
    "gene_routes.tsv": ("routes",),
    "map_summary.tsv": ("map_summary",),
    "maps_cl.tsv": ("maps", "cl"),
    "maps_tc.tsv": ("maps", "tc"),
}


@pytest.fixture(scope="module")
def built(context: dict[str, object]) -> dict[str, object]:
    """Build the published run again, in memory."""
    fresh = _fresh(context)
    return step2._build(fresh["frames"], fresh["paths"], fresh["hashes"], fresh["pointer"])


KEYS = {  # spec r5 §5 "Unique keys"
    "library_assignment.tsv": ("dataset", "obs_id"),
    "own_nodes.tsv": ("node_id",),
    "own_replicates.tsv": ("replicate_id",),
    "relations.tsv": (
        "source_dataset", "source_label_set", "target_dataset", "target_label_set", "relation",
    ),
    "gene_routes.tsv": ("wbgene",),
    "map_summary.tsv": ("segment", "method", "group"),
    "maps_cl.tsv": ("wbgene",),
    "maps_tc.tsv": ("wbgene",),
}  # fmt: skip


def _other_value(value: object) -> object:
    if isinstance(value, (bool, np.bool_)):
        return not value
    if isinstance(value, (int, float, np.integer, np.floating)):
        return value + 1
    return f"{value}x"


@pytest.mark.parametrize("name", list(KEYED))
def test_write_stage_refuses_repeated_keys(
    context: dict[str, object], built: dict[str, object], tmp_path: Path, name: str
) -> None:
    """A repeated output key raises before the stage folder is made (spec r5 §5).

    The added row repeats only the key: one other field differs, so the rows are not equal.
    """
    changed = {**built, "maps": dict(built["maps"])}
    holder, key = (
        (changed, *KEYED[name]) if len(KEYED[name]) == 1 else (changed["maps"], KEYED[name][1])
    )
    table, columns = holder[key], list(KEYS[name])
    if len(columns) > 1:  # legal rows that differ in one key part stay in the table
        assert any(
            table.duplicated(subset=[c for c in columns if c != part]).any() for part in columns
        )
    row = table.iloc[:1].astype(object)
    other = next(column for column in table.columns if column not in columns)
    row.iloc[0, row.columns.get_loc(other)] = _other_value(row.iloc[0][other])
    holder[key] = pd.concat([table.astype(object), row], ignore_index=True)
    stage = tmp_path / "stage"
    with pytest.raises(DataContractError, match=rf"^check output keys: {re.escape(name)} repeats"):
        step2._write_stage(
            stage, changed, context["frames"], context["paths"], context["hashes"],
            context["expected"],
        )  # fmt: skip
    assert not stage.exists()


def test_check_5_uses_the_rebuilt_coverage(context: dict[str, object]) -> None:
    """Check 5 takes coverage from check 2's rebuild, so a staged coverage edit does not move it."""
    fresh = _fresh(context)
    _flip_coverage(fresh)
    _run_check(fresh, 5)


def test_checks_3_to_5_look_genes_up_themselves(
    context: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checks 3–5 take columns by gene id with their own lookup, not the build's reindex."""

    def refuse(*_a: object, **_k: object) -> None:
        raise AssertionError("a check called atlas2.reindex_genes")

    monkeypatch.setattr(step2.atlas2, "reindex_genes", refuse)
    for number in (5, 3, 4):
        _run_check(_fresh(context), number)


def test_check_3_ignores_the_staged_group(context: dict[str, object]) -> None:
    """Check 3 shifts by check 2's group, so a staged b1g_group edit alone does not move it."""
    fresh = _fresh(context)
    nodes = fresh["staged"]["tables"]["own_nodes.tsv"]
    node = nodes["node_id"].iloc[_filled_with_term()]
    assert nodes.loc[nodes["node_id"].eq(node), "b1g_group"].tolist() == ["AB"]
    nodes.loc[nodes["node_id"].eq(node), "b1g_group"] = "C"
    _run_check(fresh, 3)


class _Parents(dict):
    """A parent map that fails after many lookups, so an unbounded walk ends in the test."""

    def get(self, *a: object) -> object:
        self.calls = getattr(self, "calls", 0) + 1
        if self.calls > 1000:
            raise AssertionError("the ancestor walk did not stop")
        return super().get(*a)


def test_ancestor_walk_stops_on_a_cycle(context: dict[str, object]) -> None:
    """A cycle in a corrupt ontology ends the walk short of P0; check 2 then names it."""
    chain = step2._ancestors("ABa", _Parents({"AB": "ABa", "ABa": "AB", "P0": ""}))
    assert chain[-1] != "P0" and len(chain) <= 3
    fresh = _fresh(context)
    ontology = fresh["frames"]["ontology"]
    ontology.loc[ontology["name"].eq("AB"), "parent"] = "ABa"
    with pytest.raises(DataContractError, match=r"^check 2\.lineage:"):
        _run_check(fresh, 2)


def test_number_reads_text_that_is_not_a_number_as_nan() -> None:
    """A staged maximum that is not a number reads as NaN, never as a value such as 0."""
    assert np.isnan(step2._number("bad")) and np.isnan(step2._number(""))
    assert step2._number("0.5") == 0.5


def test_ancestor_walk_keeps_a_deep_chain() -> None:
    """A valid chain deeper than the fixture's (12 steps) is walked in full, up to P0."""
    parents = {"P0": "", "x1": "P0", **{f"x{i}": f"x{i - 1}" for i in range(2, 13)}}
    assert step2._ancestors("x12", parents) == [*(f"x{i}" for i in range(11, 0, -1)), "P0"]


def test_write_stage_keys_library_rows_by_dataset_and_obs_id(
    context: dict[str, object], built: dict[str, object], tmp_path: Path
) -> None:
    """The same obs_id in two datasets is not a repeated key (spec r5 §5: dataset, obs_id)."""
    library = built["library"].copy()
    library.loc[library.index[library["dataset"].eq("tintori")][0], "obs_id"] = "c01"
    assert library.loc[library["obs_id"].eq("c01"), "dataset"].tolist() == ["cole", "tintori"]
    stage = tmp_path / "stage"
    step2._write_stage(
        stage, {**built, "library": library}, context["frames"], context["paths"],
        context["hashes"], context["expected"],
    )  # fmt: skip
    assert (stage / "library_assignment.tsv").is_file()


# --- the figure script (part C, spec r5 §6 with erratum r5.1)

FIG_GENES = ("short-d04", "short-gap", "short-nm1")  # both maps; cl map only; no map
FIG_WBGENE = "WBGene00001004"  # short-d04: filled rows with d == 0 and d != 0 in cl and tc
# Synthetic: L0012 (label EMS) is put in D so that all five step-1 founder panels hold a node.
SCAFFOLD_FOUNDER = {"AB": "AB", "Ca": "C", "E": "E", "EMS": "D", "MS": "MS"}
SCAFFOLD_TIER = ["A", "B", "C", "A", "C", "B", "A", "C", "A", "B", "C", "A", "B", "A"]
# Synthetic edges. Step 1's edges join nodes of one label set; E0003 (MS -> MSp) does not, so that
# the fixture has a dotted edge. The figure script checks only ends and founders (r5.1 E2).
EDGES = [("E0001", "L0002", "L0003", 0), ("E0002", "L0004", "L0005", 0),
         ("E0003", "L0013", "L0014", 1)]  # fmt: skip
COLE_STAGES = ["1", "2", "4", "8", "15", "28", "51", "102"]
TINTORI_STAGES = ["1-cell", "2-cell", "4-cell", "8-cell", "16-cell"]
RELATION_TYPES_TEXT = ("equal", "contained_in", "contains", "overlaps", "parent_of", "child_of",
                       "ancestor_of", "descendant_of")  # fmt: skip
CLADE_ORDER = ("AB", "MS", "C", "D", "E")


def _write_scaffold_nodes(path: Path, seed: int) -> None:
    """Write a step-1-like scaffold node table: 14 nodes, X and layer ``se``, short names."""
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame(SCAFFOLD, columns=["node_id", "label_set", "bin_start", "n_cells"])
    obs["founder"] = [SCAFFOLD_FOUNDER[next(k for k in sorted(SCAFFOLD_FOUNDER, key=len,
                      reverse=True) if s.startswith(k))] for s in obs["label_set"]]  # fmt: skip
    obs["tier"] = SCAFFOLD_TIER
    obs["time_min"] = obs["bin_start"] + 5.0
    obs["time_median"] = obs["bin_start"] + 20.0
    obs = obs.set_index(pd.Index(obs.pop("node_id"), dtype=object))
    for column in ("label_set", "founder", "tier"):
        obs[column] = obs[column].astype("category")
    var = _var(LARGE_VAR, "large")
    var["large_elegans_gene_short_name"] = pd.Categorical([f"short-{g.lower()}" for g in LARGE_VAR])
    data = anndata.AnnData(
        X=rng.uniform(0, 3, size=(len(obs), len(var))),
        obs=obs,
        var=var,
        layers={"se": rng.uniform(0.05, 0.3, size=(len(obs), len(var)))},
    )
    data.write_h5ad(path)


def _write_edges(path: Path) -> None:
    edges = pd.DataFrame(EDGES, columns=["edge_id", "from_node", "to_node", "bins_skipped"])
    edges.to_csv(path, sep="\t", index=False)


def _relink_step1(paths: dict[str, Path], edges: Path) -> None:
    """Point the step-1 record at the rewritten scaffold and add the persistence edges."""
    record = json.loads(paths["scaffold_record"].read_text())
    for item in record["outputs"]:
        if item["path"] == str(paths["large_scaffold"]):
            item["sha256"] = sha256_file(paths["large_scaffold"])
    record["outputs"].append({"path": str(edges), "sha256": sha256_file(edges)})
    paths["scaffold_record"].write_text(json.dumps(record))


@pytest.fixture(scope="module")
def figure_bundle(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    """Run step 2 on a root with a real scaffold node table, then the figure script."""
    from scripts import atlas_v1_step2_figures as figures

    tmp = tmp_path_factory.mktemp("figures")
    paths = build_root(tmp / "data")
    _write_scaffold_nodes(paths["large_scaffold"], 7)
    edges = paths["large_scaffold"].parent / "persistence_edges.tsv"
    _write_edges(edges)
    _relink_step1(paths, edges)
    args = _arguments(paths, tmp)
    step2_record = step2.run_step2(**args)
    before = {p.name: sha256_file(p) for p in [*args["output_dir"].iterdir(), step2_record]}
    figures_dir = tmp / "figs"
    captured: dict[str, object] = {}
    save = figures._save

    def capture(folder, stem, fig, data, caption):  # noqa: ANN001, ANN202
        captured[stem] = fig
        return save(folder, stem, fig, data, caption)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(figures, "GENES", FIG_GENES)
        patch.setattr(figures, "_save", capture)
        fig_record = figures.run_figures(args["output_dir"], args["runs_dir"], figures_dir)
    return {"args": args, "paths": paths, "step2_record": step2_record, "edges": edges,
            "figures": figures_dir, "record": fig_record, "module": figures,
            "captured": captured, "before": before}  # fmt: skip


def _fig_table(bundle: dict[str, object], stem: str) -> pd.DataFrame:
    return _table(bundle["figures"] / f"{stem}.data.tsv")


def _floats(values: pd.Series) -> np.ndarray:
    return values.replace("", "nan").astype(float).to_numpy()


def _axes(fig: object, gid: str) -> object:
    found = [ax for ax in fig.axes if ax.get_gid() == gid]
    assert len(found) == 1, gid
    return found[0]


def _marks(ax: object, prefix: str) -> list[tuple[float, float, bool, list]]:
    """(x, y, hollow, error segments) of every errorbar point whose label starts with prefix."""
    marks = []
    for container in ax.containers:
        label = container.get_label() or ""
        if not label.startswith(prefix):
            continue
        line, _, bars = container.lines
        hollow = line.get_markerfacecolor() == "none"
        segments = (
            [s for s in bars[0].get_segments() if len(s) == 2 and np.isfinite(s).all()]
            if bars
            else []
        )
        for x, y in zip(line.get_xdata(), line.get_ydata(), strict=True):
            mine = [s for s in segments if np.isclose(s[0][0], x) and np.isclose(
                (s[0][1] + s[1][1]) / 2, y)]  # fmt: skip
            marks.append((float(x), float(y), hollow, mine))
    return marks


def _lines(ax: object, prefix: str) -> dict[str, object]:
    return {line.get_gid(): line for line in ax.lines if (line.get_gid() or "").startswith(prefix)}


def test_figure_files(figure_bundle: dict[str, object]) -> None:
    """Every figure has a PNG at 200 dpi, a caption and a data table; the record holds all."""
    module, figures, record_path = (figure_bundle[k] for k in ("module", "figures", "record"))
    stems = ["fig1_support", "fig2_relations", *(f"fig3_{g}" for g in FIG_GENES)]
    assert {p.name for p in figures.iterdir()} == {
        f"{s}.{ext}" for s in stems for ext in ("png", "caption.txt", "data.tsv")
    }
    record = json.loads(record_path.read_text())
    assert record_path.name.endswith("_atlas_v1_step2_figures.json")
    assert record["script"] == "atlas_v1_step2_figures"
    import matplotlib

    assert record["parameters"] == {
        "matplotlib": matplotlib.__version__,
        "dpi": 200,
        "genes": list(FIG_GENES),
        "one_cell_position": "2-cell window lower bound minus the 2-cell window width",
        "figure_3a": "five step-1 founder panels with persistence edges (spec r5.1 E1)",
        "cole_source": COLE_SOURCE,
    }
    outputs = {Path(i["path"]).name: i["sha256"] for i in record["outputs"]}
    assert outputs == {p.name: sha256_file(p) for p in figures.iterdir()}
    inputs = {Path(i["path"]).name: i["sha256"] for i in record["inputs"]}
    out_dir, paths = figure_bundle["args"]["output_dir"], figure_bundle["paths"]
    assert inputs == {
        **{name: sha256_file(out_dir / name) for name in OUTPUTS},
        figure_bundle["step2_record"].name: sha256_file(figure_bundle["step2_record"]),
        "large_scaffold.h5ad": sha256_file(paths["large_scaffold"]),
        "nodes.tsv": sha256_file(paths["scaffold_nodes"]),
        paths["scaffold_record"].name: sha256_file(paths["scaffold_record"]),
        "persistence_edges.tsv": sha256_file(figure_bundle["edges"]),
    }
    from matplotlib.image import imread

    assert imread(figures / "fig1_support.png").shape[0] > 0
    assert imread(figures / f"fig3_{FIG_GENES[0]}.png").shape[:2] == (1600, 3400)
    assert imread(figures / "fig2_relations.png").shape[:2] == (1920, 2400)
    for stem in stems:
        caption = (figures / f"{stem}.caption.txt").read_text()
        assert caption.startswith(
            "Data are from atlas v1 step 2: Cole and Tintori own nodes, with step 1's Large "
            "scaffold in figure 3(a).\nEach dataset keeps its own clock. Stage windows are on the "
            "S6 clock, widened by CShaper; no panel puts two clocks on one axis.\n"
        )
        assert "Table sorted by" in caption
    assert module.FIGURE_3A == record["parameters"]["figure_3a"]


def test_figure_run_leaves_the_outputs(figure_bundle: dict[str, object]) -> None:
    """The figure run changes nothing in the step-2 outputs or the step-2 record."""
    out_dir, record = figure_bundle["args"]["output_dir"], figure_bundle["step2_record"]
    after = {p.name: sha256_file(p) for p in [*out_dir.iterdir(), record]}
    assert after == figure_bundle["before"]
    assert {p.name for p in out_dir.iterdir()} == OUTPUTS


COLE_ROWS = ["P0", "AB", "ABa", "ABal", "ABar", "ABala", "ABalp", "ABalaa", "ABalaa|ABalap",
             "ABalap", "P1", "EMS", "MS", "MSaa", "MSap", "MSpa", "E", "Ca", "Ca|Cp", "P3",
             "P4", "Z2|Z3"]  # fmt: skip
TINTORI_ROWS = ["P0", "AB", "ABa", "ABal", "ABar", POOLED, "P1", "EMS", "MS", "E", "Ca|Cp",
                "P3", "P4"]  # fmt: skip


def test_figure_1_table(figure_bundle: dict[str, object]) -> None:
    """Rows by founder, then depth, then text; fill range, stages and fitted libraries."""
    support = _fig_table(figure_bundle, "fig1_support")
    assert len(support) == 23 + 13
    for dataset, rows, stages, fixture in (("cole", COLE_ROWS, COLE_STAGES, COLE_NODES),
                                           ("tintori", TINTORI_ROWS, TINTORI_STAGES,
                                            TINTORI_NODES)):  # fmt: skip
        part = support.loc[support["dataset"] == dataset]
        order = part.drop_duplicates("row").sort_values("row", key=lambda s: s.astype(int))
        assert order["label_set"].tolist() == rows
        assert order["row"].tolist() == [str(i) for i in range(len(rows))]
        columns = part.drop_duplicates("column").sort_values("column", key=lambda s: s.astype(int))
        assert columns["stage"].tolist() == stages
        # every fixture node, by its id: label, stage, row and column from the fixture lists
        cells = part.set_index("node_id")
        assert sorted(cells.index) == sorted(node_id for node_id, _, _ in fixture)
        for node_id, label, stage in fixture:
            cell = cells.loc[node_id]
            assert (cell["label_set"], cell["stage"]) == (label, stage), node_id
            assert int(cell["row"]) == rows.index(label), node_id
            assert int(cell["column"]) == stages.index(stage), node_id
    cole = support.loc[support["dataset"] == "cole"].set_index("node_id")
    assert cole.loc[["C0004", "C0009", "C0019"], "fitted_libraries"].tolist() == ["2", "1", "0"]
    assert set(cole.loc[cole["in_fill_range"] == "true", "stage"]) == {"15", "28", "51"}
    tintori = support.loc[support["dataset"] == "tintori"]
    fitted = tintori.groupby("stage")["fitted_libraries"].agg(lambda s: s.astype(int).sum())
    assert fitted.to_dict() == {"1-cell": 3, "2-cell": 5, "4-cell": 0, "8-cell": 9, "16-cell": 0}
    assert set(tintori.loc[tintori["in_fill_range"] == "true", "stage"]) == {
        "1-cell", "2-cell", "4-cell", "8-cell"
    }  # fmt: skip
    nodes = _table(figure_bundle["args"]["output_dir"] / "own_nodes.tsv").set_index("node_id")
    both = support.set_index("node_id")
    assert both["tier"].to_dict() == nodes["tier"].to_dict()
    assert both["n_exact_embryos"].to_dict() == nodes["n_exact_embryos"].to_dict()
    for dataset, column in (
        ("cole", "cl_n_fitted_libraries"),
        ("tintori", "tc_n_fitted_libraries"),
    ):
        ids = nodes.index[nodes["dataset"] == dataset]
        assert _floats(both.loc[ids, "fitted_libraries"]).tolist() == pytest.approx(
            _floats(nodes.loc[ids, column]).tolist(), nan_ok=True
        )


def test_figure_1_artists(figure_bundle: dict[str, object]) -> None:
    """Each node's cell has its tier colour and embryo count; the side grid its fitted count."""
    from matplotlib.colors import to_rgba

    fig = figure_bundle["captured"]["fig1_support"]
    nodes = _table(figure_bundle["args"]["output_dir"] / "own_nodes.tsv")
    cell = _fig_table(figure_bundle, "fig1_support").set_index("node_id")
    fills = {"A": TIER_A, "B": TIER_B, "C": TIER_C, "none": "#ffffff"}
    for dataset, fitted, fill in (("cole", "cl_n_fitted_libraries", {"15", "28", "51"}),
                                  ("tintori", "tc_n_fitted_libraries",
                                   {"1-cell", "2-cell", "4-cell", "8-cell"})):  # fmt: skip
        cells, side = _axes(fig, f"support_{dataset}"), _axes(fig, f"fitted_{dataset}")
        rects = {p.get_gid(): p for p in cells.patches}
        texts = {t.get_gid(): t.get_text() for t in cells.texts}
        side_texts = {t.get_gid(): t.get_text() for t in side.texts}
        where = {t.get_gid(): t.get_position() for t in [*cells.texts, *side.texts]}
        for node in nodes.loc[nodes["dataset"] == dataset].itertuples(index=False):
            at = (
                int(cell.loc[node.node_id, "column"]) + 0.5,
                int(cell.loc[node.node_id, "row"]) + 0.5,
            )
            assert where[f"embryos_{node.node_id}"] == at
            assert where[f"fitted_{node.node_id}"] == at
            assert rects[f"node_{node.node_id}"].get_facecolor() == to_rgba(fills[node.tier])
            assert texts[f"embryos_{node.node_id}"] == node.n_exact_embryos
            value = getattr(node, fitted)
            assert side_texts[f"fitted_{node.node_id}"] == (
                "" if value == "" else f"{float(value):g}"
            )
        for ax in (cells, side):
            outlined = {p.get_gid().removeprefix("fill_") for p in ax.patches
                        if (p.get_gid() or "").startswith("fill_")}  # fmt: skip
            assert outlined == fill


TIER_A, TIER_B, TIER_C = "#225e96", "#67a7c5", "#d2dadd"


def _expected_relations(bundle: dict[str, object]) -> pd.DataFrame:
    """Count each node's relation rows by type, independently of the figure script."""
    out_dir = bundle["args"]["output_dir"]
    relations, nodes = _table(out_dir / "relations.tsv"), _table(out_dir / "own_nodes.tsv")
    rows = []
    for source, target in (("cole", "large"), ("tintori", "large"), ("tintori", "cole")):
        mine = relations.loc[(relations["source_dataset"] == source)
                             & (relations["target_dataset"] == target)]  # fmt: skip
        for node in nodes.loc[nodes["dataset"] == source].itertuples(index=False):
            for relation in RELATION_TYPES_TEXT:
                count = ((mine["source_label_set"] == node.label_set)
                         & (mine["relation"] == relation)).sum()  # fmt: skip
                rows.append((f"{source}_{target}", node.stage, node.founder, relation,
                             node.node_id, int(count)))  # fmt: skip
    frame = pd.DataFrame(rows, columns=["pair", "stage", "founder", "relation", "node", "n"])
    return frame.groupby(["pair", "stage", "founder", "relation"]).agg(
        n_nodes=("node", "nunique"), n_relations=("n", "sum")
    )


def test_figure_2_table(figure_bundle: dict[str, object]) -> None:
    """Every (pair, stage, founder, type) count; all six flag lines of the caption, exactly."""
    data = _fig_table(figure_bundle, "fig2_relations")
    got = data.set_index(["pair", "stage", "founder", "relation"])[["n_nodes", "n_relations"]]
    expected = _expected_relations(figure_bundle)
    assert got.astype(int).sort_index().equals(expected.sort_index())
    nodes = _table(figure_bundle["args"]["output_dir"] / "own_nodes.tsv")
    order = {s: i for i, s in enumerate([*COLE_STAGES, *TINTORI_STAGES])}
    lines = []
    for source, target, suffix in (("cole", "large", "large"), ("tintori", "large", "large"),
                                   ("tintori", "cole", "cole")):  # fmt: skip
        for kind in ("intermediate", "no_relation"):
            chosen = nodes.loc[(nodes["dataset"] == source) & (nodes[f"{kind}_{suffix}"] == "true")]
            groups = sorted(chosen.groupby("label_set"), key=lambda x: x[0])
            parts = [f"{label} ({', '.join(sorted(g['stage'], key=order.get))})"
                     for label, g in groups]  # fmt: skip
            names = {"cole": "Cole", "tintori": "Tintori", "large": "Large"}
            lines.append(f"{kind}, {names[source]} → {names[target]}: "
                         f"{'; '.join(parts) if parts else 'none'}")  # fmt: skip
    caption = (figure_bundle["figures"] / "fig2_relations.caption.txt").read_text()
    flagged = [x for x in caption.splitlines() if x.startswith(("intermediate,", "no_relation,"))]
    assert flagged == lines
    assert "P4 (28)" in lines[1]


def test_figure_2_artists(figure_bundle: dict[str, object]) -> None:
    """Bar heights and bottoms are the independent counts, stacked in relation-type order."""
    fig = figure_bundle["captured"]["fig2_relations"]
    expected = _expected_relations(figure_bundle)["n_relations"]
    data = _fig_table(figure_bundle, "fig2_relations")
    for pair in ("cole_large", "tintori_large", "tintori_cole"):
        ax = _axes(fig, f"relations_{pair}")
        groups = data.loc[data["pair"] == pair, ["stage", "founder"]].drop_duplicates()
        bottom = np.zeros(len(groups))
        containers = {c.get_label(): c for c in ax.containers}
        assert list(containers) == list(RELATION_TYPES_TEXT)
        for relation in RELATION_TYPES_TEXT:
            heights = [expected[(pair, s, f, relation)] for s, f in groups.itertuples(index=False)]
            bars = containers[relation].patches
            assert [b.get_height() for b in bars] == heights
            assert [b.get_y() for b in bars] == bottom.tolist()
            bottom += heights
        assert ax.get_ylim() == pytest.approx((0, 1.05 * bottom.max()))


def _fig3(bundle: dict[str, object], gene: str) -> tuple[pd.DataFrame, str]:
    folder = bundle["figures"]
    return (
        _table(folder / f"fig3_{gene}.data.tsv"),
        (folder / f"fig3_{gene}.caption.txt").read_text(),
    )


def test_figure_3_one_cell_position(figure_bundle: dict[str, object]) -> None:
    """The 1-cell nodes sit at a finite fixed x, with a bar open to the left in (b) and (d)."""
    table, caption = _fig3(figure_bundle, FIG_GENES[0])
    for panel, node in (("b", "C0019"), ("d", "T0010")):
        rows = table.loc[(table["panel"] == panel) & (table["node_id"] == node)]
        assert not rows.empty
        assert set(rows["position"]) == {"categorical_1cell"}
        assert {float(x) for x in rows["x"]} == {15.0 - (35.0 - 15.0)}
        assert set(rows["x_lo"]) == {""} and set(rows["x_hi"]) == {"20"}
    assert np.isfinite(table["x"].astype(float)).all()
    window = table.loc[(table["panel"] == "b") & (table["node_id"] == "C0004")]
    assert window[["x", "x_lo", "x_hi", "position"]].values.tolist() == [
        ["80", "65", "95", "window_midpoint"]
    ]
    assert "1-cell (window open below)" in caption
    fig = figure_bundle["captured"][f"fig3_{FIG_GENES[0]}"]
    for panel, prefix, node, method in (
        ("b", "b", "C0019", "source"),
        ("d", "d|b1", "T0010", "b1"),
        ("d", "d|b1g", "T0010", "b1g"),
    ):
        rows = table.loc[(table["panel"] == panel) & (table["method"] == method)
                         & (table["drawn"] == "true")]  # fmt: skip
        # Hand-computed from STAGE_WINDOWS. (b): span 172.5 - -5 = 177.5, so half the 1-cell
        # window (12.5) binds. (d): filled stages end at 70, span 75, so a tenth (7.5) binds.
        stub = {"b": -17.5, "d": -12.5}[panel]
        value = float(rows.loc[rows["node_id"] == node, "value"].iloc[0])
        lines = _lines(_axes(fig, panel), prefix)
        opened = lines[f"{prefix}|open|{node}"]
        assert opened.get_marker() == "<" and list(opened.get_xdata()) == [stub]
        assert list(opened.get_ydata()) == pytest.approx([value], rel=1e-8)
        window = lines[f"{prefix}|window|{node}"]
        assert list(window.get_xdata()) == [stub, 20.0]
        assert list(window.get_ydata()) == pytest.approx([value, value], rel=1e-8)
        marks = [m for m in _marks(_axes(fig, panel), f"{prefix}|") if m[0] == -5.0]
        assert len(marks) == 1
    fig.canvas.draw()
    for panel in ("b", "d"):
        ax = _axes(fig, panel)
        (label,) = [t for t in ax.texts if t.get_gid() == "one_cell_label"]
        assert label.get_text() == "1-cell (window open below)" and label.xy[0] == -5.0
        rows = table.loc[(table["panel"] == panel) & (table["drawn"] == "true")
                         & (table["position"] == "categorical_1cell")]  # fmt: skip
        box = label.get_window_extent()
        assert ax.get_window_extent().contains(box.x0, box.y0)
        assert ax.get_window_extent().contains(box.x1, box.y1)
        for y in rows["value"].astype(float):
            assert not box.contains(*ax.transData.transform((-5.0, y)))


def test_figure_3_values(figure_bundle: dict[str, object]) -> None:
    """Every panel's x, value, SE, d and flags are the files' values; captions carry the notes."""
    out_dir, paths = figure_bundle["args"]["output_dir"], figure_bundle["paths"]
    table, caption = _fig3(figure_bundle, FIG_GENES[0])
    for panel, file in (("c", "cole_on_large.h5ad"), ("d", "tintori_on_cole.h5ad")):
        data = anndata.read_h5ad(out_dir / file)
        column = list(data.var_names).index(FIG_WBGENE)
        filled = (data.obs["fill_status"] == "filled").to_numpy()
        d = data.layers["d"][:, column]
        for method in ("b1", "b1g"):
            rows = table.loc[(table["panel"] == panel) & (table["method"] == method)]
            assert rows["node_id"].tolist() == list(data.obs_names)
            value = data.layers[method][:, column]
            np.testing.assert_allclose(_floats(rows["value"]), value, rtol=1e-9)
            np.testing.assert_allclose(_floats(rows["se"]), data.layers["se_scaled"][:, column],
                                       rtol=1e-9)  # fmt: skip
            np.testing.assert_allclose(_floats(rows["d"]), d, rtol=1e-9)
            assert rows["hollow"].tolist() == [
                "true" if np.isfinite(x) and x != 0 else "false" for x in d
            ]
            assert rows["filled"].tolist() == ["true" if f else "false" for f in filled]
            drawn = filled & np.isfinite(value)
            assert rows["drawn"].tolist() == ["true" if f else "false" for f in drawn]
            zero = rows.loc[(rows["drawn"] == "true").to_numpy() & (_floats(rows["d"]) == 0)]
            assert len(zero) and set(zero["hollow"]) == {"false"}
    source = anndata.read_h5ad(out_dir / "cole_nodes.h5ad")
    column = list(source.var_names).index(FIG_WBGENE)
    rows = table.loc[table["panel"] == "b"]
    np.testing.assert_allclose(_floats(rows["value"]), source.X[:, column], rtol=1e-9)
    np.testing.assert_allclose(_floats(rows["se"]), source.layers["se"][:, column], rtol=1e-9)
    scaffold = anndata.read_h5ad(paths["large_scaffold"])
    column = list(scaffold.var_names).index(FIG_WBGENE)
    rows = table.loc[table["panel"] == "a"]
    assert rows["node_id"].tolist() == [s[0] for s in SCAFFOLD]
    tier_c = np.array([t == "C" for t in SCAFFOLD_TIER])
    np.testing.assert_allclose(_floats(rows["value"]), scaffold.X[:, column], rtol=1e-9)
    np.testing.assert_allclose(_floats(rows["x"]), [s[2] + 20.0 for s in SCAFFOLD], rtol=1e-9)
    se = np.where(tier_c, np.nan, scaffold.layers["se"][:, column])
    np.testing.assert_allclose(_floats(rows["se"]), se, rtol=1e-9)
    assert rows["hollow"].tolist() == ["true" if c else "false" for c in tier_c]
    assert f"Panels (b)–(d): {COLE_SOURCE}" in caption
    assert ("B1 large circles and B1g small squares, at the same x and each at its own value; "
            "hollow where d ≠ 0. Vertical bars: the source SE in (b), `se_scaled` in (c), (d).\n"
            ) in caption and "inside" not in caption  # fmt: skip
    fig = figure_bundle["captured"][f"fig3_{FIG_GENES[0]}"]
    (legend,) = fig.legends
    keys = [text.get_text() for text in legend.get_texts()]
    assert "B1g (smaller square, same x as B1)" in keys
    (handle,) = [h for h in legend.legend_handles if h.get_label().startswith("B1g")]
    assert handle.get_marker() == "s"
    assert (
        "The label sits at the axis end farther from the 1-cell values; where that end is "
        "crowded, the y axis is widened on that side. Left of the 1-cell marker, the bar "
        "extends by the smaller of half the distance from the marker to the window's upper "
        "bound and a tenth of the panel's x span.\n"
    ) in caption
    assert not any("inside" in key for key in keys)
    assert "carry only the source SE, not the map's uncertainty" in caption
    assert "Bin convention [start, start + 50), last bin closed." in caption
    assert "Large's smoothed time is compressed and shifted early" in caption
    for founder in CLADE_ORDER:
        members = [(s[0], s[3]) for s, f in zip(SCAFFOLD, _scaffold_founders(), strict=True)
                   if f == founder]  # fmt: skip
        ids = {m[0] for m in members}
        n_edges = sum(e[1] in ids for e in EDGES)
        assert (f"nodes_{founder}: {len(members)}; cells_{founder}: "
                f"{sum(m[1] for m in members)}; edges_{founder}: {n_edges}") in caption  # fmt: skip
    assert "E has 1 label sets and no cell before 55 minutes." in caption
    assert "Founder-wide panels dilute genes of sub-lineages." in caption
    assert "\nno map in" not in caption
    nodes = _table(out_dir / "own_nodes.tsv").set_index("node_id")
    for row in table.loc[table["panel"] != "a"].itertuples(index=False):
        node = nodes.loc[row.node_id]
        lo, hi = float(node["window_lo"]), float(node["window_hi"])
        if np.isneginf(lo):
            own = nodes.loc[nodes["dataset"] == node["dataset"]]
            two = own.loc[own["stage"].isin(["2", "2-cell"])].iloc[0]
            two_lo, two_hi = float(two["window_lo"]), float(two["window_hi"])
            assert (float(row.x), row.x_lo) == (two_lo - (two_hi - two_lo), "")
        else:
            assert (float(row.x), float(row.x_lo)) == ((lo + hi) / 2, lo)
        assert float(row.x_hi) == hi


def _scaffold_founders() -> list[str]:
    return [SCAFFOLD_FOUNDER[next(k for k in sorted(SCAFFOLD_FOUNDER, key=len, reverse=True)
            if s[1].startswith(k))] for s in SCAFFOLD]  # fmt: skip


def _same_points(drawn: list[tuple[float, float]], expected: list[tuple[float, float]]) -> None:
    assert len(drawn) == len(expected)
    np.testing.assert_allclose(np.array(sorted(drawn)), np.array(sorted(expected)), rtol=1e-8)


def test_figure_3_artists(figure_bundle: dict[str, object]) -> None:
    """Each drawn row is one mark at its x and value, hollow as flagged, with its SE bar."""
    table, _ = _fig3(figure_bundle, FIG_GENES[0])
    fig = figure_bundle["captured"][f"fig3_{FIG_GENES[0]}"]
    for panel, method, prefix in (("b", "source", "b|"), ("c", "b1", "c|b1|"),
                                  ("c", "b1g", "c|b1g|"), ("d", "b1", "d|b1|"),
                                  ("d", "b1g", "d|b1g|")):  # fmt: skip
        rows = table.loc[(table["panel"] == panel) & (table["method"] == method)
                         & (table["drawn"] == "true")]  # fmt: skip
        marks = _marks(_axes(fig, panel), prefix)
        _same_points(
            [(m[0], m[1]) for m in marks],
            list(zip(rows["x"].astype(float), rows["value"].astype(float), strict=True)),
        )
        for row in rows.itertuples(index=False):
            (mark,) = [m for m in marks if np.isclose(m[0], float(row.x))
                       and np.isclose(m[1], float(row.value), rtol=1e-8)]  # fmt: skip
            assert mark[2] == (row.hollow == "true")
            se = float(row.se) if row.se else np.nan
            if np.isfinite(se):
                assert len(mark[3]) == 1
                assert mark[3][0][1][1] - mark[3][0][0][1] == pytest.approx(2 * se)
            else:
                assert mark[3] == []
            gid = f"{prefix}window|{row.node_id}"
            window = _lines(_axes(fig, panel), gid)[gid]
            assert list(window.get_ydata()) == pytest.approx([float(row.value)] * 2, rel=1e-8)
            if row.position == "window_midpoint":
                assert list(window.get_xdata()) == [float(row.x_lo), float(row.x_hi)]
    for panel in ("c", "d"):
        b1 = {(m[0], m[1]) for m in _marks(_axes(fig, panel), f"{panel}|b1|")}
        rows = table.loc[(table["panel"] == panel) & (table["drawn"] == "true")]
        assert {float(x) for x in rows["x"]} == {m[0] for m in b1} | {
            m[0] for m in _marks(_axes(fig, panel), f"{panel}|b1g|")
        }  # fmt: skip
    window = _lines(_axes(fig, "b"), "b|window|C0004")["b|window|C0004"]
    assert list(window.get_xdata()) == [65.0, 95.0]
    for panel in ("c", "d"):
        style = {}
        for container in _axes(fig, panel).containers:
            line = container.lines[0]
            method = container.get_label().split("|")[1]
            style.setdefault(method, set()).add((line.get_marker(), line.get_markersize()))
            assert line.get_alpha() == 0.8
        ((b1_marker, b1_size),), ((b1g_marker, b1g_size),) = style["b1"], style["b1g"]
        assert (b1_marker, b1g_marker) == ("o", "s") and b1g_size < b1_size
    top = sorted((ax for ax in fig.axes if (ax.get_gid() or "").startswith("a|")),
                 key=lambda ax: ax.get_position().x0)  # fmt: skip
    assert [ax.get_gid() for ax in top] == [f"a|{f}" for f in CLADE_ORDER]
    for ax in top[1:]:
        assert ax.get_shared_x_axes().joined(ax, top[0])
        assert ax.get_shared_y_axes().joined(ax, top[0])
    from matplotlib.colors import to_rgba

    from scripts.atlas_v1_scaffold_figures import FOUNDER_COLORS as STEP1_COLORS

    colours = {**STEP1_COLORS, **dict.fromkeys(("P0", "P1", "EMS", "P2", "P3", "P4", "Z2/Z3"),
                                               "0.35")}  # fmt: skip
    for ax in fig.axes:
        for container in ax.containers:
            founder, kind = container.get_label().split("|")[-2:]
            line, want = container.lines[0], to_rgba(colours[founder])
            assert to_rgba(line.get_color()) == want
            assert to_rgba(line.get_markeredgecolor()) == want
            if kind == "solid":
                assert to_rgba(line.get_markerfacecolor()) == want
            else:
                assert line.get_markerfacecolor() == "none"
    row_b = [_axes(fig, p).get_position() for p in ("b", "c", "d")]
    assert [p.x0 for p in row_b] == sorted(p.x0 for p in row_b)
    assert all(p.y1 < top[0].get_position().y0 for p in row_b)
    founders = dict(zip([s[0] for s in SCAFFOLD], _scaffold_founders(), strict=True))
    rows = table.loc[table["panel"] == "a"].set_index("node_id")
    for founder in CLADE_ORDER:
        ax = _axes(fig, f"a|{founder}")
        mine = [i for i, f in founders.items() if f == founder]
        marks = _marks(ax, "a|")
        _same_points(
            [(m[0], m[1]) for m in marks],
            [(float(rows.loc[i, "x"]), float(rows.loc[i, "value"])) for i in mine],
        )
        for i in mine:
            mark = next(m for m in marks if np.isclose(m[0], float(rows.loc[i, "x"]))
                        and np.isclose(m[1], float(rows.loc[i, "value"])))  # fmt: skip
            assert mark[2] == (rows.loc[i, "hollow"] == "true")
            if rows.loc[i, "se"] == "":
                assert mark[3] == []
            else:
                assert len(mark[3]) == 1
                value, se = float(rows.loc[i, "value"]), float(rows.loc[i, "se"])
                ends = sorted([mark[3][0][0][1], mark[3][0][1][1]])
                assert ends == pytest.approx([value - se, value + se])
        first = _lines(ax, "first_bin|")[f"first_bin|{founder}"]
        assert set(first.get_xdata()) == {min(s[2] for s in SCAFFOLD if s[0] in mine)}
        assert first.get_linestyle() == "--"
        edges = _lines(ax, "edge|")
        assert set(edges) == {f"edge|{e[0]}" for e in EDGES if e[1] in mine}
        for edge in EDGES:
            if edge[1] in mine:
                line = edges[f"edge|{edge[0]}"]
                assert line.get_linestyle() == (":" if edge[3] else "-")
                assert list(line.get_xdata()) == [float(rows.loc[edge[1], "x"]),
                                                  float(rows.loc[edge[2], "x"])]  # fmt: skip
                assert list(line.get_ydata()) == pytest.approx(
                    [float(rows.loc[edge[1], "value"]), float(rows.loc[edge[2], "value"])], rel=1e-8
                )


def test_figure_3a_caption(figure_bundle: dict[str, object]) -> None:
    """Panel (a)'s caption: E's label sets and earliest cell; an empty founder says so."""
    import matplotlib.pyplot as plt

    module = figure_bundle["module"]
    obs = pd.DataFrame(
        {"founder": ["E", "E", "E", "AB"], "label_set": ["E", "Ea", "Ea", "AB"],
         "tier": ["A", "B", "C", "A"], "bin_start": [50.0, 100.0, 150.0, 0.0],
         "time_min": [60.0, 105.0, 151.0, 2.0], "time_median": [70.0, 120.0, 160.0, 20.0],
         "n_cells": [3, 4, 5, 9]},
        index=pd.Index(["N1", "N2", "N3", "N4"], dtype=object),
    )  # fmt: skip
    var = pd.DataFrame({"n": [1]}, index=pd.Index(["W1"], dtype=object))
    data = anndata.AnnData(np.ones((4, 1)), obs=obs, var=var, layers={"se": np.full((4, 1), 0.1)})
    edges = pd.DataFrame({"edge_id": ["E1", "E2"], "from_node": ["N1", "N2"],
                          "to_node": ["N2", "N3"], "bins_skipped": [0, 0]})  # fmt: skip
    fig, axes = plt.subplots(1, 5)
    try:
        table, caption = module._panel_a(list(axes), data, edges, 0)
    finally:
        plt.close(fig)
    assert caption.startswith("E has 2 label sets and no cell before 60 minutes. ")
    assert "nodes_E: 3; cells_E: 12; edges_E: 2\n" in caption
    assert "nodes_MS: 0; cells_MS: 0; edges_MS: 0\n" in caption
    assert [t.get_text() for t in axes[1].texts] == ["no node"]
    assert table["node_id"].tolist() == ["N1", "N2", "N3", "N4"]


def test_figure_3_unfilled_not_drawn(figure_bundle: dict[str, object]) -> None:
    """A finite value in an unfilled row stays undrawn (step 2 writes NaN there; check 3.empty)."""
    import matplotlib.pyplot as plt

    module, out_dir = figure_bundle["module"], figure_bundle["args"]["output_dir"]
    paths = figure_bundle["paths"]
    scaffold = anndata.read_h5ad(paths["large_scaffold"])
    edges = _table(figure_bundle["edges"]).astype({"bins_skipped": int})
    nodes = _table(out_dir / "own_nodes.tsv")
    sources = {d: anndata.read_h5ad(out_dir / f"{d}_nodes.h5ad") for d in ("cole", "tintori")}
    files = {"cl": "cole_on_large.h5ad", "tc": "tintori_on_cole.h5ad"}
    corrected = {s: anndata.read_h5ad(out_dir / f) for s, f in files.items()}
    data = corrected["cl"]
    row = int(np.flatnonzero(data.obs["fill_status"].astype(str) != "filled")[0])
    column = list(data.var_names).index(FIG_WBGENE)
    for layer in ("b1", "b1g"):
        data.layers[layer][row, column] = 1.0
    positions = {d: module._positions(nodes, d) for d in ("cole", "tintori")}
    fig, table, _ = module._gene(FIG_GENES[0], FIG_WBGENE, scaffold, edges, nodes, sources,
                                 corrected, positions)  # fmt: skip
    try:
        rows = table.loc[(table["panel"] == "c") & (table["node_id"] == data.obs_names[row])]
        assert rows["drawn"].tolist() == [False, False]
        assert not _lines(_axes(fig, "c"), "c|b1|window|" + data.obs_names[row])
        drawn = table.loc[(table["panel"] == "c") & table["drawn"]]
        assert len(_marks(_axes(fig, "c"), "c|")) == len(drawn)
    finally:
        plt.close(fig)


def test_figure_3_one_cell_label_side(
    figure_bundle: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The 1-cell label takes the axis end farther from the 1-cell values of B1 and B1g both."""
    import matplotlib.pyplot as plt

    module, out_dir = figure_bundle["module"], figure_bundle["args"]["output_dir"]
    scaffold = anndata.read_h5ad(figure_bundle["paths"]["large_scaffold"])
    edges = _table(figure_bundle["edges"]).astype({"bins_skipped": int})
    nodes = _table(out_dir / "own_nodes.tsv")
    sources = {d: anndata.read_h5ad(out_dir / f"{d}_nodes.h5ad") for d in ("cole", "tintori")}
    files = {"cl": "cole_on_large.h5ad", "tc": "tintori_on_cole.h5ad"}
    positions = {d: module._positions(nodes, d) for d in ("cole", "tintori")}
    limits = {}  # axes -> (limits before the label, limits after it)
    tick = module._one_cell_tick

    def recorded(ax, points):
        before = ax.get_ylim()
        tick(ax, points)
        limits[ax] = (before, ax.get_ylim())

    monkeypatch.setattr(module, "_one_cell_tick", recorded)
    data = anndata.read_h5ad(out_dir / files["tc"])
    row = list(data.obs_names).index("T0010")
    column = list(data.var_names).index(FIG_WBGENE)
    filled = (data.obs["fill_status"].astype(str) == "filled").to_numpy()
    values = data.layers["b1"][filled, column]
    low, high = float(np.nanmin(values)), float(np.nanmax(values))
    width = high - low
    # Panel (d) as drawn from the fixture: its limits before the label is placed.
    fig, _, _ = module._gene(FIG_GENES[0], FIG_WBGENE, scaffold, edges, nodes, sources,
                             {"cl": anndata.read_h5ad(out_dir / files["cl"]), "tc": data},
                             positions)  # fmt: skip
    base_low, base_high = limits[_axes(fig, "d")][0]
    plt.close(fig)
    calm = (base_low + 0.25 * (base_high - base_low), base_low + 0.35 * (base_high - base_low))
    # (B1, B1g) at the 1-cell row, and the end the label must take. The first case sits low
    # inside the panel: the top keeps about 65% of the axis free, so no limit may change.
    cases = [(calm, 1),
             ((low - 5 * width, low - 5 * width), 1), ((high + 5 * width, high + 5 * width), 0),
             ((low + width / 2, high + 10 * width), 0), ((high + 10 * width, low + width / 2), 0),
             # far outside the data, so they set the limits; the freer end keeps about a
             # quarter of the axis, too little for the label unless the axis is widened
             ((high - 25 * width, high - 100 * width), 1),
             ((low + 25 * width, low + 100 * width), 0),
             ((low - 10 * width, high + 10 * width), None),
             ((high + 10 * width, low - 10 * width), None)]  # fmt: skip
    for (b1, b1g), end in cases:
        changed = data.copy()
        changed.layers["b1"][row, column] = b1
        changed.layers["b1g"][row, column] = b1g
        corrected = {"cl": anndata.read_h5ad(out_dir / files["cl"]), "tc": changed}
        fig, _, _ = module._gene(FIG_GENES[0], FIG_WBGENE, scaffold, edges, nodes, sources,
                                 corrected, positions)  # fmt: skip
        try:
            ax = _axes(fig, "d")
            (label,) = [t for t in ax.texts if t.get_gid() == "one_cell_label"]
            if end is not None:
                assert label.xy[1] == end
            fig.canvas.draw()
            box, frame = label.get_window_extent(), ax.get_window_extent()
            assert frame.contains(box.x0, box.y0) and frame.contains(box.x1, box.y1)
            for value in (b1, b1g):
                assert not box.contains(*ax.transData.transform((label.xy[0], value)))
            before, after = limits[ax]
            if (b1, b1g) == calm:
                assert before == (base_low, base_high)  # the case did not move the limits
                assert after == before
            assert after[0] <= before[0] and after[1] >= before[1]  # never pulled inward
            side = int(label.xy[1])  # the end the label took
            assert after[1 - side] == before[1 - side]  # the end away from the label stays
            (xlo, xhi), (ylo, yhi) = ax.get_xlim(), ax.get_ylim()
            for line in ax.lines:  # every drawn point stays inside the plot, in x and in y
                xs = np.asarray(line.get_xdata(), dtype=float)
                ys = np.asarray(line.get_ydata(), dtype=float)
                keep = np.isfinite(xs) & np.isfinite(ys)
                assert ((xs >= xlo) & (xs <= xhi))[keep].all(), line.get_gid()
                assert ((ys >= ylo) & (ys <= yhi))[keep].all(), line.get_gid()
        finally:
            plt.close(fig)


def test_figure_3_no_map(figure_bundle: dict[str, object]) -> None:
    """A gene without a map in a segment gets the words on the panel, and no rows for it."""
    table, caption = _fig3(figure_bundle, "short-gap")
    assert "no map in `tc`." in caption and "no map in `cl`." not in caption
    assert set(table["panel"]) == {"a", "b", "c"}
    fig = figure_bundle["captured"]["fig3_short-gap"]
    assert [t.get_text() for t in _axes(fig, "d").texts if t.get_gid() == "no_map"] == [
        "no map in `tc`"
    ]
    table, caption = _fig3(figure_bundle, "short-nm1")
    assert "no map in `cl`." in caption and "no map in `tc`." in caption
    assert set(table["panel"]) == {"a", "b"}
    fig = figure_bundle["captured"]["fig3_short-nm1"]
    for panel, segment in (("c", "cl"), ("d", "tc")):
        texts = [t.get_text() for t in _axes(fig, panel).texts if t.get_gid() == "no_map"]
        assert texts == [f"no map in `{segment}`"]


def _refigure(bundle: dict[str, object], tmp_path: Path, genes: tuple[str, ...] = FIG_GENES,
              output_dir: Path | None = None, runs_dir: Path | None = None) -> Path:  # fmt: skip
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(bundle["module"], "GENES", genes)
        return bundle["module"].run_figures(
            output_dir or bundle["args"]["output_dir"],
            runs_dir or bundle["args"]["runs_dir"],
            tmp_path / "figs",
        )


def test_figure_guards(figure_bundle: dict[str, object], tmp_path: Path) -> None:
    """The figure run refuses an existing folder, a missing gene and a changed step-1 record."""
    (tmp_path / "figs").mkdir()
    with pytest.raises(DataContractError, match="^figures folder exists"):
        _refigure(figure_bundle, tmp_path)
    (tmp_path / "figs").rmdir()
    with pytest.raises(DataContractError, match="^gene name not found: short-absent"):
        _refigure(figure_bundle, tmp_path, ("short-absent",))
    assert not (tmp_path / "figs").exists()
    step1 = figure_bundle["paths"]["scaffold_record"]
    text = step1.read_text()
    try:
        step1.write_text(text.replace(str(figure_bundle["paths"]["large_scaffold"]), "elsewhere"))
        with pytest.raises(DataContractError, match="^step-1 record hash mismatch"):
            _refigure(figure_bundle, tmp_path)
    finally:
        step1.write_text(text)


def _runs_with(bundle: dict[str, object], tmp_path: Path, *records: dict) -> Path:
    runs = tmp_path / "runs"
    runs.mkdir()
    for index, record in enumerate(records):
        (runs / f"2026121{index}T000000Z_atlas_v1_step2.json").write_text(json.dumps(record))
    return runs


def test_figure_record_lookup(figure_bundle: dict[str, object], tmp_path: Path) -> None:
    """The step-2 record is found by its outputs; any changed output stops the figure run."""
    module, args = figure_bundle["module"], figure_bundle["args"]
    with pytest.raises(DataContractError, match="^no step-2 run record"):
        module.run_figures(args["output_dir"], tmp_path / "no-runs", tmp_path / "figs")
    for name in ("relations.tsv", "library_assignment.tsv"):
        target = args["output_dir"] / name
        text = target.read_bytes()
        try:
            target.write_bytes(text + b"\n")
            with pytest.raises(DataContractError, match="^output hash mismatch"):
                _refigure(figure_bundle, tmp_path)
        finally:
            target.write_bytes(text)


def test_figure_record_selection(figure_bundle: dict[str, object], tmp_path: Path) -> None:
    """Only a parsed record of this script with the 16 outputs once each is selected."""
    record = json.loads(figure_bundle["step2_record"].read_text())
    other = copy.deepcopy(record)
    for item in other["outputs"]:
        item["path"] = str(tmp_path / "elsewhere" / Path(item["path"]).name)
    runs = _runs_with(figure_bundle, tmp_path, record, other)
    _refigure(figure_bundle, tmp_path, runs_dir=runs)
    shutil.rmtree(tmp_path / "figs")
    (runs / "20261219T000000Z_atlas_v1_step2.json").write_text("{")
    with pytest.raises(DataContractError, match="^run record does not parse: .*20261219T"):
        _refigure(figure_bundle, tmp_path, runs_dir=runs)
    for bad in ([{"sha256": "0" * 64}], "x", [["a", "b"]], None):
        changed = copy.deepcopy(record)
        changed["outputs"] = bad
        if bad is None:
            del changed["outputs"]
        shutil.rmtree(tmp_path / "runs")
        runs = _runs_with(figure_bundle, tmp_path, changed)
        with pytest.raises(DataContractError, match="^run record has a malformed outputs list"):
            _refigure(figure_bundle, tmp_path, runs_dir=runs)
    missing = copy.deepcopy(record)
    del missing["inputs"]
    shutil.rmtree(tmp_path / "runs")
    runs = _runs_with(figure_bundle, tmp_path, missing)
    message = r"^run record has a malformed inputs list: .*_atlas_v1_step2\.json"
    with pytest.raises(DataContractError, match=message):
        _refigure(figure_bundle, tmp_path, runs_dir=runs)
    for change in (lambda r: r.update(script="atlas_v1_scaffold"),
                   lambda r: r["outputs"].append(dict(r["outputs"][0]))):  # fmt: skip
        changed = copy.deepcopy(record)
        change(changed)
        shutil.rmtree(tmp_path / "runs")
        runs = _runs_with(figure_bundle, tmp_path, changed)
        with pytest.raises(DataContractError, match="^no step-2 run record"):
            _refigure(figure_bundle, tmp_path, runs_dir=runs)


def test_figure_no_partial_output(figure_bundle: dict[str, object], tmp_path: Path) -> None:
    """A bad window bound stops the run before the figure folder is made."""
    out = tmp_path / "out"
    shutil.copytree(figure_bundle["args"]["output_dir"], out)
    nodes = _table(out / "own_nodes.tsv")
    nodes.loc[nodes["stage"] == "8-cell", "window_hi"] = ""
    write_tsv(nodes, out / "own_nodes.tsv")
    record = json.loads(figure_bundle["step2_record"].read_text())
    for item in record["outputs"]:
        item["path"] = str(out / Path(item["path"]).name)
        item["sha256"] = sha256_file(Path(item["path"]))
    runs = _runs_with(figure_bundle, tmp_path, record)
    with pytest.raises(DataContractError, match="^tintori: a window bound is missing"):
        _refigure(figure_bundle, tmp_path, output_dir=out, runs_dir=runs)
    assert not (tmp_path / "figs").exists()


def test_figure_step1_record_link(figure_bundle: dict[str, object], tmp_path: Path) -> None:
    """A step-1 record listed under its own name but linked to other bytes' name still passes."""
    paths = figure_bundle["paths"]
    store = tmp_path / "store"
    store.mkdir()
    target = store / "backing.json"
    shutil.copy(paths["scaffold_record"], target)
    linked = tmp_path / "linked" / paths["scaffold_record"].name
    linked.parent.mkdir()
    linked.symlink_to(target)
    record = json.loads(figure_bundle["step2_record"].read_text())
    for item in record["inputs"]:
        if Path(item["path"]).name == linked.name:
            item["path"] = str(linked)
    runs = _runs_with(figure_bundle, tmp_path, record)
    _refigure(figure_bundle, tmp_path, runs_dir=runs)
    assert (tmp_path / "figs" / "fig1_support.png").is_file()


def test_figure_output_aliases(figure_bundle: dict[str, object], tmp_path: Path) -> None:
    """Two output names on one file stop the run; a linked file is read under its own name."""
    out = tmp_path / "out"
    shutil.copytree(figure_bundle["args"]["output_dir"], out)
    (out / "summary.tsv").unlink()
    (out / "summary.tsv").symlink_to(out / "map_summary.tsv")
    with pytest.raises(DataContractError, match="^two step-2 output names resolve to one file"):
        _refigure(figure_bundle, tmp_path, output_dir=out)
    (out / "summary.tsv").unlink()
    store = tmp_path / "store"
    store.mkdir()
    shutil.copy(figure_bundle["args"]["output_dir"] / "summary.tsv", store / "s.tsv")
    (out / "summary.tsv").symlink_to(store / "s.tsv")
    record = json.loads(figure_bundle["step2_record"].read_text())
    for item in record["outputs"]:
        item["path"] = str(out / Path(item["path"]).name)
    runs = _runs_with(figure_bundle, tmp_path, record)
    _refigure(figure_bundle, tmp_path, output_dir=out, runs_dir=runs)
    assert (tmp_path / "figs" / "fig1_support.png").is_file()


def test_figure_several_records(figure_bundle: dict[str, object], tmp_path: Path) -> None:
    """Two step-2 records naming the same outputs stop the figure run."""
    module, args = figure_bundle["module"], figure_bundle["args"]
    runs = tmp_path / "runs"
    runs.mkdir()
    source = figure_bundle["step2_record"]
    shutil.copy(source, runs / source.name)
    shutil.copy(source, runs / source.name.replace("Z_", "Z0_"))
    with pytest.raises(DataContractError, match="^several step-2 run records"):
        module.run_figures(args["output_dir"], runs, tmp_path / "figs")


def test_figure_paths(figure_bundle: dict[str, object], tmp_path: Path,
                      monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    """Paths are resolved before they are compared, and the verified files are the ones read."""
    module, args = figure_bundle["module"], figure_bundle["args"]
    link = tmp_path / "link"
    link.symlink_to(args["output_dir"], target_is_directory=True)
    _refigure(figure_bundle, tmp_path, output_dir=link)
    shutil.rmtree(tmp_path / "figs")
    root, other = tmp_path / "root", tmp_path / "other"
    for base in (root, other):
        shutil.copytree(args["output_dir"], base / "rel" / "atlas_v1_step2")
    record = json.loads(figure_bundle["step2_record"].read_text())
    for item in record["outputs"]:
        item["path"] = "rel/atlas_v1_step2/" + Path(item["path"]).name
    runs = _runs_with(figure_bundle, tmp_path, record)
    monkeypatch.setattr(module, "PROJECT_ROOT", root)
    monkeypatch.chdir(other)
    with pytest.raises(DataContractError, match="^no step-2 run record"):
        _refigure(figure_bundle, tmp_path, output_dir=Path("rel/atlas_v1_step2"), runs_dir=runs)
    monkeypatch.chdir(root)
    _refigure(figure_bundle, tmp_path, output_dir=Path("rel/atlas_v1_step2"), runs_dir=runs)


def _link_record(bundle: dict[str, object], tmp_path: Path, outputs: list[dict] | None = None,
                 drop: str | None = None, extra: dict | None = None,
                 script: str = "atlas_v1_scaffold") -> dict:  # fmt: skip
    paths = bundle["paths"]
    scaffold, nodes, edges = paths["large_scaffold"], paths["scaffold_nodes"], bundle["edges"]
    step1 = tmp_path / "20261215T102914Z_atlas_v1_scaffold.json"
    if outputs is None:
        outputs = [{"path": str(p), "sha256": sha256_file(p)} for p in (scaffold, nodes, edges)]
    step1.write_text(json.dumps({"script": script, "outputs": outputs}))
    inputs = [{"path": str(p), "sha256": sha256_file(p)} for p in (scaffold, nodes, step1)
              if p.name != drop]  # fmt: skip
    return {"inputs": inputs + ([extra] if extra else [])}


def test_figure_scaffold_link(figure_bundle: dict[str, object], tmp_path: Path) -> None:
    """One scaffold, one nodes table and one step-1 record, each listed once with its hash."""
    module, paths = figure_bundle["module"], figure_bundle["paths"]
    scaffold, nodes, edges = (
        paths["large_scaffold"],
        paths["scaffold_nodes"],
        figure_bundle["edges"],
    )
    where = tmp_path / "x_atlas_v1_step2.json"
    good, field = module._scaffold(_link_record(figure_bundle, tmp_path), where)
    assert field == "sha256_20261215T102914Z_atlas_v1_scaffold"
    assert {k: v[0] for k, v in good.items()} == {
        "scaffold": scaffold.resolve(), "nodes": nodes.resolve(),
        "step1": (tmp_path / "20261215T102914Z_atlas_v1_scaffold.json").resolve(),
        "edges": edges.resolve(),
    }  # fmt: skip

    def entry(path: Path, digest: str | None = None) -> dict:
        return {"path": str(path), "sha256": digest or sha256_file(path)}

    cases = [
        ({"drop": "large_scaffold.h5ad"}, "^expected one large_scaffold.h5ad among the step-2"),
        ({"extra": entry(scaffold)}, "^expected one large_scaffold.h5ad among the step-2"),
        ({"drop": "nodes.tsv"}, "^expected one step-1 nodes.tsv among the step-2"),
        ({"outputs": [entry(nodes), entry(edges)]}, "^the step-1 run record does not name .*large"),
        ({"outputs": [entry(scaffold, "0" * 64), entry(nodes), entry(edges)]},
         "^the step-1 run record does not name .*large"),
        ({"outputs": [entry(scaffold), entry(scaffold), entry(nodes), entry(edges)]},
         "^the step-1 run record does not name .*large"),
        ({"outputs": [entry(scaffold), entry(edges)]},
         "^the step-1 run record does not name .*nodes"),
        ({"outputs": [entry(scaffold), entry(nodes)]}, "^expected one persistence_edges.tsv"),
        ({"outputs": [entry(scaffold), entry(nodes), entry(edges, "0" * 64)]},
         "^persistence edges hash mismatch"),
        ({"script": "atlas_v1_step2"}, "^not a step-1 scaffold run record"),
        ({"outputs": [entry(scaffold), entry(nodes), {"path": str(edges)}]},
         "^run record has a malformed outputs list: .*_atlas_v1_scaffold.json"),
        ({"extra": {"path": str(scaffold)}}, "^run record has a malformed inputs list: .*x_atlas"),
    ]  # fmt: skip
    for kwargs, message in cases:
        with pytest.raises(DataContractError, match=message):
            module._scaffold(_link_record(figure_bundle, tmp_path, **kwargs), where)
    record = _link_record(figure_bundle, tmp_path)
    record["inputs"][0]["sha256"] = "0" * 64
    with pytest.raises(DataContractError, match="^scaffold hash mismatch"):
        module._scaffold(record, where)


def test_figure_uns_link(figure_bundle: dict[str, object], tmp_path: Path) -> None:
    """A second consistent scaffold and step-1 record, named in the step-2 record, is refused."""
    paths = figure_bundle["paths"]
    alt = tmp_path / "alt"
    alt.mkdir()
    scaffold = alt / "large_scaffold.h5ad"
    _write_scaffold_nodes(scaffold, 8)
    step1 = json.loads(paths["scaffold_record"].read_text())
    for item in step1["outputs"]:
        if Path(item["path"]).name == "large_scaffold.h5ad":
            item.update(path=str(scaffold), sha256=sha256_file(scaffold))
    step1_alt = alt / paths["scaffold_record"].name
    step1_alt.write_text(json.dumps(step1))
    record = json.loads(figure_bundle["step2_record"].read_text())
    for item in record["inputs"]:
        for path in (scaffold, step1_alt):
            if Path(item["path"]).name == path.name:
                item.update(path=str(path), sha256=sha256_file(path))
    runs = _runs_with(figure_bundle, tmp_path, record)
    with pytest.raises(DataContractError, match=r"uns sha256_large_scaffold does not match"):
        _refigure(figure_bundle, tmp_path, runs_dir=runs)


def test_figure_uns_each_file(figure_bundle: dict[str, object], tmp_path: Path) -> None:
    """Each of the six h5ad files must carry the scaffold, nodes and step-1 record hashes."""
    module, out_dir = figure_bundle["module"], figure_bundle["args"]["output_dir"]
    step2_record = figure_bundle["step2_record"]
    step1, field_1 = module._scaffold(json.loads(step2_record.read_text()), step2_record)
    files = {name: out_dir / name for name in OUTPUTS}
    module._check_uns(files, step1, field_1)
    stem = figure_bundle["paths"]["scaffold_record"].stem
    h5ads = sorted(n for n in OUTPUTS if n.endswith(".h5ad"))
    assert len(h5ads) == 6
    for name in h5ads:
        for field in ("sha256_large_scaffold", "sha256_nodes", f"sha256_{stem}"):
            changed = tmp_path / name
            shutil.copy(out_dir / name, changed)
            with h5py.File(changed, "r+") as handle:
                atlas = handle["uns/atlas"]
                assert read_elem(atlas[field]) == sha256_file(
                    {"sha256_large_scaffold": step1["scaffold"][0],
                     "sha256_nodes": step1["nodes"][0]}.get(field, step1["step1"][0])
                )  # fmt: skip
                del atlas[field]
                write_elem(atlas, field, "0" * 64)
            with pytest.raises(DataContractError, match=f"^{name}: uns {field} does not match"):
                module._check_uns({**files, name: changed}, step1, field_1)


def test_figure_scaffold_checks(figure_bundle: dict[str, object]) -> None:
    """A scaffold founder outside the five clades, or a malformed edge, stops the run."""
    module = figure_bundle["module"]
    obs = pd.DataFrame({"founder": pd.Categorical(["AB", "AB", "MS"])},
                       index=pd.Index(["N1", "N2", "N3"], dtype=object))  # fmt: skip
    data = anndata.AnnData(np.zeros((3, 1)), obs=obs,
                           var=pd.DataFrame({"n": [1]},
                                            index=pd.Index(["W1"], dtype=object)))  # fmt: skip
    edges = pd.DataFrame({"from_node": ["N1"], "to_node": ["N2"]})
    module._check_scaffold(data, edges)
    with pytest.raises(DataContractError, match="^a persistence edge ends outside the scaffold"):
        module._check_scaffold(data, pd.DataFrame({"from_node": ["N1"], "to_node": ["N9"]}))
    with pytest.raises(DataContractError, match="^a persistence edge joins two founders"):
        module._check_scaffold(data, pd.DataFrame({"from_node": ["N1"], "to_node": ["N3"]}))
    bad = data.copy()
    bad.obs["founder"] = pd.Categorical(["AB", "AB", "EMS"])
    with pytest.raises(DataContractError, match=r"^scaffold founder outside .*\['EMS'\]"):
        module._check_scaffold(bad, edges)


def test_figure_scaffold_checks_run(figure_bundle: dict[str, object], tmp_path: Path) -> None:
    """The figure run checks the scaffold and edges it read before drawing."""
    module, seen = figure_bundle["module"], []

    def refuse(scaffold: anndata.AnnData, edges: pd.DataFrame) -> None:
        seen.append((scaffold.n_obs, edges["edge_id"].tolist()))
        raise DataContractError("refused")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "_check_scaffold", refuse)
        with pytest.raises(DataContractError, match="^refused"):
            _refigure(figure_bundle, tmp_path)
    assert seen == [(len(SCAFFOLD), [e[0] for e in EDGES])]
    assert not (tmp_path / "figs").exists()


def test_figure_imports() -> None:
    """The figure script imports none of the forbidden modules; it alone imports matplotlib."""
    forbidden = {"endpoint", "powersim", "benchmark", "benchmark_inputs", "markertest", "u0067"}
    tree = ast.parse((PROJECT_ROOT / "scripts/atlas_v1_step2_figures.py").read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
            imported.update(f"{node.module}.{alias.name}" for alias in node.names)
    assert not any(f"lgi.{module}" in imported for module in forbidden)
    assert "matplotlib" in imported


def test_figure_helpers(figure_bundle: dict[str, object]) -> None:
    """Founders, 1-cell placement, gene lookup and repeated genes each stop on bad input."""
    module = figure_bundle["module"]
    with pytest.raises(DataContractError, match=r"^founder outside .*\['XYZ'\]"):
        module._founder_rank(pd.Series(["AB", "XYZ"]))
    nodes = _table(figure_bundle["args"]["output_dir"] / "own_nodes.tsv")
    for dataset, eight in (("cole", "8"), ("tintori", "8-cell")):
        own = nodes.loc[nodes["dataset"] == dataset]
        two = "2" if dataset == "cole" else "2-cell"
        with pytest.raises(DataContractError, match=f"^{dataset} has no 2-cell node"):
            module._positions(own.loc[own["stage"] != two], dataset)
        opened = own.copy()
        opened.loc[opened["stage"] == eight, "window_lo"] = "-inf"
        with pytest.raises(DataContractError, match=f"^{dataset}: an open window other than"):
            module._positions(opened, dataset)
        opened = own.copy()
        opened.loc[opened["stage"] == eight, "window_hi"] = "inf"
        with pytest.raises(DataContractError, match=f"^{dataset}: an open window other than"):
            module._positions(opened, dataset)
        for bound in ("window_lo", "window_hi"):
            for stage in (two, eight):
                missing = own.copy()
                missing.loc[missing["stage"] == stage, bound] = ""
                with pytest.raises(DataContractError,
                                   match=f"^{dataset}: a window bound is missing"):  # fmt: skip
                    module._positions(missing, dataset)
            spelled = own.copy()
            spelled.loc[spelled["stage"] == eight, bound] = "nan"
            with pytest.raises(DataContractError, match=f"^not a number in column {bound}"):
                module._positions(spelled, dataset)
    var = pd.DataFrame({"large_elegans_gene_short_name": ["a", "b", "b"]}, index=["W1", "W2", "W3"])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "GENES", ("a",))
        assert module._wbgenes(var) == {"a": "W1"}
        patch.setattr(module, "GENES", ("b",))
        with pytest.raises(DataContractError, match="^gene name not unique: b"):
            module._wbgenes(var)
        patch.setattr(module, "GENES", ("c",))
        with pytest.raises(DataContractError, match="^gene name not found: c"):
            module._wbgenes(var)
    with pytest.warns(UserWarning, match="Variable names are not unique"):
        data = anndata.AnnData(
            np.zeros((1, 3)),
            obs=pd.DataFrame({"tier": ["A"]}, index=pd.Index(["n1"], dtype=object)),
            var=pd.DataFrame({"n": [1, 2, 3]}, index=pd.Index(["W1", "W2", "W2"], dtype=object)),
        )
    assert module._gene_columns(data, "W1") == 0 and module._gene_columns(data, "W9") is None
    with pytest.raises(DataContractError, match="^gene repeated in var: W2"):
        module._gene_columns(data, "W2")


def test_figure_record_parse(tmp_path: Path) -> None:
    """A record that is not a JSON object stops with the file named."""
    from scripts import atlas_v1_step2_figures as figures

    path = tmp_path / "x_atlas_v1_step2.json"
    path.write_text("[1]")
    with pytest.raises(DataContractError, match="^run record is not an object: .*x_atlas"):
        figures._load_record(path)
    path.write_bytes(b"\xff\xfe")
    with pytest.raises(DataContractError, match="^run record does not parse"):
        figures._load_record(path)
