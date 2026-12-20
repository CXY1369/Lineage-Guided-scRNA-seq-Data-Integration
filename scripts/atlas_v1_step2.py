"""Build atlas v1 step 2: Cole and Tintori own nodes, relations and corrected values.

Inputs
------
The pinned files of atlas v1 step 2 spec r5 §4.

Outputs
-------
``data/derived/atlas_v1_step2/`` (spec §5) and one run record.

Design references
-----------------
Atlas v1 step 2 task spec r5 (D142 addendum 6); D143, D144, D146 and D147.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata
import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem, sparse_dataset

from lgi import atlas, atlas2
from lgi.anchors import observations, stage_sort_key
from lgi.b1 import SCALE_EPS, fit_b1, fit_b1g, founder_group
from lgi.errors import DataContractError
from lgi.labels import parse_label_set
from lgi.paths import DERIVED_DIR, PROJECT_ROOT, RUNS_DIR
from lgi.provenance import git_state, sha256_file, start_run
from lgi.pseudobulk import CP_SCALE, log_cp10k
from lgi.tables import write_tsv

SCRIPT = "atlas_v1_step2"
SCHEMA = "lgi-node-table-2"
PHASE1A_COMMIT = "a607510136493c3708f1133d33157e8e81d370fa"
COLE_SOURCE = (
    "Cole counts from the GEO count matrix, mapped to WS290; "
    "the five embryos excluded under the design's rule stay excluded."
)
LATE_NOTE = (
    "Limits of the evidence: the cl late strata are descriptive, with intervals wholly above "
    "1.25; the borrowing check is not a measurement on the 284 borrowers; the bracket sees "
    "only ABalx, ABarx, D, Ea, Ep and P4, and E2' is undetermined. No B1g version exists."
)
ABS_TOL = 1e-12  # Atlas v1 step 2 spec r5 §8, in memory against in memory.
MAP_COLUMNS = (
    "m_s",
    "m_t",
    "s_s",
    "s_t",
    "gamma_hat",
    "ell_hat",
    "v",
    "w",
    "gamma_star",
    "ell_star",
)
INPUT_FILES = {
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
SEGMENT_FILES = {
    "cl": ("pseudobulk_cl_cole", "pseudobulk_cl_large", "unitwin_cole_large"),
    "tc": ("pseudobulk_tc_tintori", "pseudobulk_tc_cole", "unitwin_tintori_cole"),
}
SOURCE_H5AD = {"cole": "cole_h5ad", "tintori": "tintori_h5ad"}
CORRECTED = {"cl": ("cole", "cole_on_large.h5ad"), "tc": ("tintori", "tintori_on_cole.h5ad")}
RELATION_PAIRS = (("cole", "large"), ("tintori", "large"), ("tintori", "cole"))
RELATION_FLAGS = (
    "intermediate_large",
    "no_relation_large",
    "intermediate_cole",
    "no_relation_cole",
)
CL_SUPPORT = (
    "cl_n_window_libraries",
    "cl_n_fitted_libraries",
    "cl_founder_in_fit",
    "cl_b1g_term_fitted",
    "cl_ab_subclade_in_fit",
    "cl_stage_without_window",
)
TC_SUPPORT = (
    "tc_n_window_libraries",
    "tc_n_fitted_libraries",
    "tc_founder_in_fit",
    "tc_b1g_term_fitted",
    "tc_stage_without_window",
    "tc_early_excess",
    "tc_n_target_window_libraries",
    "tc_n_target_fitted_libraries",
)
SUPPORT_COUNTS = {
    "cl_n_window_libraries",
    "cl_n_fitted_libraries",
    "tc_n_window_libraries",
    "tc_n_fitted_libraries",
    "tc_n_target_window_libraries",
    "tc_n_target_fitted_libraries",
}
OWN_NODE_COLUMNS = (*atlas2.NODE_COLUMNS, *RELATION_FLAGS, *CL_SUPPORT, *TC_SUPPORT)
RELATION_COLUMNS = (*atlas2.RELATION_KEY, "generations", "n_witnesses", "target_nodes",
                    "target_modal_node")  # fmt: skip
SUMMARY_COLUMNS = (
    "segment",
    "method",
    "group",
    "gamma_bar",
    "tau2",
    "ell_bar",
    "kappa2",
    "tau2_grp",
    "k",
    "term_fitted",
    "path",
    "sha256",
    "run_id",
    "git_commit",
    "n_bracket",
    "n_borrowed",
    "n_excluded",
    "applied",
    "check10_passed",
    "note",
)
HYPERPARAMETERS = ("gamma_bar", "tau2", "ell_bar", "kappa2")
STRATUM_ROUTE = {
    "late_tc": "bracket_rule",
    "borrowed": "borrowed_rule",
    "outside_tc_universe": "no_tintori",
}
LATE_ROUTES = {"late_tc": "bracket_rule", "borrowed": "borrowed_rule"}
TABLE_FILES = (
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
)
H5AD_FILES = (
    "cole_nodes.h5ad",
    "tintori_nodes.h5ad",
    "cole_replicates.h5ad",
    "tintori_replicates.h5ad",
    "cole_on_large.h5ad",
    "tintori_on_cole.h5ad",
)
OUTPUT_FILES = (*TABLE_FILES, *H5AD_FILES)
LAYERS = {"own_node": {"se", "all_embryos"}, "own_replicate": set(),
          "corrected": {"b1", "b1g", "se_scaled", "d"}}  # fmt: skip
COLE_BEARING = {"cole_nodes.h5ad", "cole_replicates.h5ad", "cole_on_large.h5ad",
                "tintori_on_cole.h5ad"}  # fmt: skip


def production_arguments() -> dict[str, object]:
    """Return the pinned arguments of the approved production run.

    Returns
    -------
    dict
        ``paths``, ``output_dir``, ``runs_dir``, ``expected_sha256`` and ``expected_counts``.

    Notes
    -----
    Atlas v1 step 2 spec r5 §§4 and 8 and the r5 dry-run record pin these values.
    """
    return {
        "paths": {key: DERIVED_DIR / name for key, name in INPUT_FILES.items()},
        "output_dir": DERIVED_DIR / "atlas_v1_step2",
        "runs_dir": RUNS_DIR,
        "expected_sha256": dict(PRODUCTION_SHA256),
        "expected_counts": _production_counts(),
    }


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
# Spec r5 §8, check 1, and §2 for the late-gene roster.
PRODUCTION_BASE = {
    "source_rows_cole": 840, "source_rows_tintori": 164,
    "selected_cole": 814, "selected_tintori": 164,
    "nodes_cole": 119, "nodes_tintori": 25,
    "tier_a_cole": 65, "tier_b_cole": 19, "tier_c_cole": 22, "tier_none_cole": 13,
    "tier_a_tintori": 25, "tier_b_tintori": 0, "tier_c_tintori": 0, "tier_none_tintori": 0,
    "replicates_cole": 527, "replicates_tintori": 131,
    "coverage_exact_cole": 319, "coverage_under_cole": 165, "coverage_over_cole": 43,
    "coverage_exact_tintori": 129, "coverage_under_tintori": 2, "coverage_over_tintori": 0,
    "fit_genes_cl": 4129, "fit_genes_tc": 4702,
    "estimation_mask_tc": 3714, "main_genes_cl": 4129, "main_genes_tc": 4443,
    "row_role_main_tc": 4443, "row_role_primary_silent_tc": 259,
    "fill_stage_out_of_range_cole": 50, "fill_no_exact_embryo_cole": 1, "fill_filled_cole": 68,
    "fill_stage_out_of_range_tintori": 10, "fill_no_exact_embryo_tintori": 0,
    "fill_filled_tintori": 15,
    "cl_window_libraries": 95, "cl_fitted_libraries": 57,
    "tc_window_libraries": 44, "tc_fitted_libraries": 44,
    "tc_target_window_libraries": 30, "tc_target_fitted_libraries": 27,
    "b1g_terms_cl": ("AB", "C", "MS"), "b1g_terms_tc": ("AB", "pre"),
    "route_tc_own_fit": 4443, "route_tc_bracket_rule": 271, "route_tc_borrowed_rule": 284,
    "route_tc_no_tintori": 5, "route_tc_gap": 284, "route_tc_row6": 0, "route_tc_no_map": 14790,
    "route_tc_no_map_union": 26144, "route_cl_own_fit": 4129,
    "gene_union": 31431, "gene_union_absent": 11354,
    "estimation_cl": 3280, "evaluation_cl": 849, "held_out_cl": 819,
    "estimation_tc_fit": 3714, "evaluation_tc_fit": 988, "held_out_tc_fit": 966,
    "estimation_tc_main": 3512, "evaluation_tc_main": 931, "held_out_tc_main": 917,
    "cl_fit_windows_silent": 147, "cl_fit_windows_silent_estimation": 110,
    "cl_fit_windows_silent_evaluation": 37, "cl_fit_windows_silent_held_out": 32,
    "late_rows": 560, "late_overlap_genes": 128, "late_stratum_late_tc": 271,
    "late_stratum_borrowed": 284, "late_stratum_outside_tc_universe": 5,
    "late_rule_status_not_applied": 555,
    "empty_clade_nodes_cole": 8, "empty_clade_nodes_tintori": 6,
    "z2z3_nodes_cole": 1, "z2z3_libraries_cole": 8, "z2z3_depths_cole": (5,),
    "map_summary_keys": tuple(sorted((
        "cl|b1|", "cl|b1g|", "tc|b1|", "tc|b1g|",
        "cl|b1g|AB", "cl|b1g|C", "cl|b1g|MS",
        "tc|b1g|AB", "tc|b1g|C", "tc|b1g|E", "tc|b1g|MS", "tc|b1g|pre",
        "tc|late_rules_phase1a|",
    ))),
}  # fmt: skip

# Dry-run record §§2–3. Relation types follow RELATION_TYPES, then the three source counts.
PRODUCTION_RELATIONS = {
    "cole_large": (25, 32, 32, 14, 193, 70, 20, 5, 115, 11, 2),
    "tintori_large": (2, 0, 1, 6, 35, 4, 14, 0, 25, 1, 1),
    "tintori_cole": (17, 4, 8, 8, 68, 28, 0, 0, 25, 0, 0),
}
PRODUCTION_NODE_FLAGS = {
    "cole": ((11, 108, 0), (3, 116, 0), (0, 0, 119), (0, 0, 119)),
    "tintori": ((1, 24, 0), (1, 24, 0), (0, 25, 0), (0, 25, 0)),
}

# Dry-run record §4. Window counts pair libraries with nodes. Flags are true, false, NA.
COLE_DRY_RUN_COLUMNS = (*CL_SUPPORT[:2], *TC_SUPPORT[-2:], *CL_SUPPORT[2:])
TINTORI_DRY_RUN_COLUMNS = TC_SUPPORT[:-2]
PRODUCTION_SUPPORT = {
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


def _production_counts() -> dict[str, object]:
    counts = dict(PRODUCTION_BASE)
    relation_counts = (*atlas2.RELATION_TYPES, "sources", "intermediate", "no_relation")
    for pair, values in PRODUCTION_RELATIONS.items():
        for name, value in zip(relation_counts, values, strict=True):
            counts[f"relations_{pair}_{name}"] = value
    for dataset, values in PRODUCTION_NODE_FLAGS.items():
        for name, value in zip(RELATION_FLAGS, values, strict=True):
            counts[f"{name}_{dataset}"] = value
    for dataset, columns in (("cole", COLE_DRY_RUN_COLUMNS), ("tintori", TINTORI_DRY_RUN_COLUMNS)):
        counts[f"support_{dataset}_na_columns"] = tuple(
            sorted(set(CL_SUPPORT + TC_SUPPORT).difference(columns))
        )
        for stage, values in PRODUCTION_SUPPORT[dataset].items():
            for name, value in zip(columns, values, strict=True):
                key = f"support_{dataset}_{stage}_{name}"
                if name in ("cl_n_window_libraries", "tc_n_window_libraries"):
                    counts[key], counts[f"{key}_nodes"] = value
                else:
                    counts[key] = value
    return counts


# --- small helpers


def _check(ok: bool, condition: str, detail: str | Callable[[], str]) -> None:
    if not ok:
        raise DataContractError(f"check {condition}: {detail() if callable(detail) else detail}")


def _is_true(value: object) -> bool:
    return value if isinstance(value, (bool, np.bool_)) else str(value).lower() == "true"


def _flags(values: pd.Series) -> np.ndarray:
    return values.map(_is_true).to_numpy(bool)


def _recorded(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path)


def _same(actual: np.ndarray, expected: np.ndarray) -> bool:
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    if (
        a.shape != b.shape
        or not np.array_equal(np.isnan(a), np.isnan(b))
        or np.isinf(a).any()
        or np.isinf(b).any()
    ):
        return False
    finite = ~np.isnan(a)
    return bool(np.all(np.abs(a[finite] - b[finite]) <= ABS_TOL))


def _text(frame: pd.DataFrame) -> str:
    with TemporaryDirectory() as folder:
        path = Path(folder) / "frame.tsv"
        write_tsv(frame, path)
        return path.read_text(encoding="utf-8")


def _render(value: object) -> str:
    if isinstance(value, tuple):
        return "|".join(str(item) for item in value)
    return str(value)


def _check_unique(table: pd.DataFrame, columns: tuple[str, ...], name: str, condition: str) -> None:
    duplicates = table.duplicated(subset=list(columns), keep=False)
    _check(
        not duplicates.any(),
        condition,
        lambda: f"{name} repeats {columns}: {table.loc[duplicates, list(columns)].head()}",
    )


def _triple(values: pd.Series) -> tuple[int, int, int]:
    present = values.dropna().astype(bool)
    return int(present.sum()), int((~present).sum()), int(values.isna().sum())


# --- reading


def _hash_inputs(paths: dict[str, Path], expected: dict[str, str]) -> dict[str, str]:
    if set(paths) != set(INPUT_FILES):
        raise DataContractError(f"input keys differ: {sorted(set(paths) ^ set(INPUT_FILES))}")
    hashes = {}
    for key in INPUT_FILES:
        digest = sha256_file(paths[key])
        if digest != expected.get(key):
            raise DataContractError(f"input hash mismatch: {paths[key]}, found {digest}")
        hashes[key] = digest
    return hashes


def _read_record(path: Path) -> dict[str, object]:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return record if isinstance(record, dict) else {}


def _record_entry(
    record: dict[str, object], field: str, path: Path, digest: str, name: str
) -> None:
    section = record.get(field)
    entries = (
        [
            entry
            for entry in section
            if isinstance(entry, dict) and entry.get("path") == _recorded(path)
        ]
        if isinstance(section, list)
        else []
    )
    if len(entries) != 1 or entries[0].get("sha256") != digest:
        raise DataContractError(f"{name} does not name {path} with its hash among its {field}")


def _check_records(paths: dict[str, Path], hashes: dict[str, str]) -> dict[str, str]:
    scaffold = _read_record(paths["scaffold_record"])
    for field, key in (
        ("outputs", "scaffold_nodes"),
        ("outputs", "large_scaffold"),
        ("inputs", "large_h5ad"),
    ):
        _record_entry(scaffold, field, paths[key], hashes[key], "the step-1 run record")
    phase1 = _read_record(paths["phase1_record"])
    _record_entry(
        phase1,
        "outputs",
        paths["late_gene_rules"],
        hashes["late_gene_rules"],
        "the Phase 1a run record",
    )
    if phase1.get("git_commit") != PHASE1A_COMMIT or phase1.get("git_dirty") is not False:
        raise DataContractError("the Phase 1a run record is not at the pinned clean commit")
    return {
        "path": _recorded(paths["late_gene_rules"]),
        "sha256": hashes["late_gene_rules"],
        "run_id": paths["phase1_record"].stem,
        "git_commit": PHASE1A_COMMIT,
    }


def _metadata(path: Path, parts: tuple[str, ...]) -> tuple[pd.DataFrame, ...]:
    with h5py.File(path, "r") as handle:
        return tuple(read_elem(handle[part]) for part in parts)


def _phase1_frame(path: Path, **kwargs: object) -> pd.DataFrame:
    """Read a frozen Phase 1 table exactly as ``scripts/phase1_d7._read`` does."""
    return pd.read_csv(path, sep="\t", keep_default_na=False, **kwargs)


def _read_inputs(paths: dict[str, Path]) -> dict[str, object]:
    pseudobulk = {"replicate": str, "stage_a": str, "stage_b": str}
    frames: dict[str, object] = {
        "ontology": pd.read_csv(
            paths["ontology"],
            sep="\t",
            dtype=str,
            keep_default_na=False,
            usecols=["name", "parent", "clade"],
        ),  # fmt: skip
        "stage_windows": pd.read_csv(
            paths["stage_windows"],
            sep="\t",
            dtype={"dataset": str, "stage": str},
            keep_default_na=False,
            usecols=["dataset", "stage", "lo", "hi"],
        ),  # fmt: skip
        "scaffold_nodes": pd.read_csv(
            paths["scaffold_nodes"],
            sep="\t",
            dtype={"node_id": str, "label_set": str},
            keep_default_na=False,
            usecols=["node_id", "label_set", "n_cells", "bin_start"],
        ),  # fmt: skip
        "anchor_sets": _phase1_frame(paths["anchor_sets"]),
        "gene_groups": _phase1_frame(
            paths["gene_groups"], usecols=lambda name: not name.startswith("max_mean_")
        ),
        "noise_ceiling": _phase1_frame(paths["noise_ceiling"]),
        "late_gene_rules": pd.read_csv(
            paths["late_gene_rules"], sep="\t", dtype=str, keep_default_na=False
        ),
    }
    for keys in SEGMENT_FILES.values():
        frames[keys[0]] = _phase1_frame(paths[keys[0]], dtype=pseudobulk)
        frames[keys[1]] = _phase1_frame(paths[keys[1]], dtype=pseudobulk)
        frames[keys[2]] = _phase1_frame(paths[keys[2]])
    if not frames["ontology"]["name"].is_unique or frames["ontology"]["name"].eq("").any():
        raise DataContractError(f"ontology names must be nonempty and unique: {paths['ontology']}")
    for dataset, key in SOURCE_H5AD.items():
        frames[f"{dataset}_obs"], frames[f"{dataset}_var"] = _metadata(paths[key], ("obs", "var"))
    (frames["large_var"],) = _metadata(paths["large_h5ad"], ("var",))
    return frames


# --- building


def _node_values(
    path: Path,
    obs: pd.DataFrame,
    nodes: pd.DataFrame,
    replicates: pd.DataFrame,
    assignments: pd.DataFrame,
    n_genes: int,
) -> dict[str, np.ndarray]:
    values = {name: np.empty((len(nodes), n_genes)) for name in ("X", "se", "all_embryos")}
    rep_x = np.empty((len(replicates), n_genes))
    rep_row = {rid: i for i, rid in enumerate(replicates["replicate_id"])}
    cells = obs["cells_per_library"]
    by_node = assignments.groupby("node_id", sort=False)
    reps_by_node = replicates.groupby("node_id", sort=False)
    with h5py.File(path, "r") as handle:
        matrix = sparse_dataset(handle["X"])
        for i, node_id in enumerate(nodes["node_id"]):
            group = by_node.get_group(node_id)
            positions = obs.index.get_indexer(group["obs_id"])
            order = np.argsort(positions)
            positions = positions[order]
            replicate_of = group["replicate_id"].to_numpy()[order]
            weights = cells.iloc[positions].to_numpy(dtype=np.int64)
            rows = matrix[positions]
            log_values = atlas.log_cp10k_counts(rows.toarray())
            node_reps = reps_by_node.get_group(node_id)
            block = np.vstack(
                [
                    atlas2.replicate_value(
                        log_values[replicate_of == rid], weights[replicate_of == rid]
                    )
                    for rid in node_reps["replicate_id"]
                ]
            )
            rep_x[[rep_row[rid] for rid in node_reps["replicate_id"]]] = block
            main, se, all_embryos = atlas2.own_node_values(
                block, node_reps["coverage"].to_numpy(str)
            )
            values["X"][i], values["se"][i], values["all_embryos"][i] = main, se, all_embryos
    return {"nodes": values, "replicates": rep_x}


def _segment_inputs(frames: dict[str, object], segment: str) -> dict[str, object]:
    source, target, unitwin = SEGMENT_FILES[segment]
    return atlas2.segment_fit_inputs(
        frames["anchor_sets"],
        frames["gene_groups"],
        frames["noise_ceiling"],
        frames[source],
        frames[target],
        frames[unitwin],
        segment,
    )


def _main_genes(gene_groups: pd.DataFrame, genes: list[str], segment: str) -> list[str]:
    if segment == "cl":
        return list(genes)
    silent = dict(
        zip(
            gene_groups["wbgene"].astype(str),
            _flags(gene_groups["no_tc_primary_anchor"]),
            strict=True,
        )
    )
    return [gene for gene in genes if not silent[gene]]


def _maps_table(inputs: dict, fit: object, fit_g: object, main: list[str]) -> pd.DataFrame:
    genes = inputs["genes"]
    table = pd.DataFrame({"wbgene": genes})
    for name in ("m_s", "m_t", "s_s", "s_t"):
        table[name] = getattr(fit, name)
    table["w_min"] = inputs["x"].min(axis=0)
    table["w_max"] = inputs["x"].max(axis=0)
    for name in ("gamma_hat", "ell_hat", "v", "w", "gamma_star", "ell_star"):
        table[name] = getattr(fit, name)
    table["estimation"] = np.asarray(inputs["estimation_mask"], dtype=bool)
    for group in sorted(fit_g.group_star):
        table[f"r_{group}"] = fit_g.group_star[group]
    main_set = set(main)
    table["row_role"] = ["main" if g in main_set else "fit_byproduct_primary_silent" for g in genes]
    return table


def _summary_rows(segment: str, fit: object, fit_g: object) -> list[dict[str, object]]:
    rows = [
        {
            "segment": segment,
            "method": "b1",
            "group": "",
            **{h: getattr(fit, h) for h in HYPERPARAMETERS},
        },
        {
            "segment": segment,
            "method": "b1g",
            "group": "",
            **{h: getattr(fit_g.b1, h) for h in HYPERPARAMETERS},
            "tau2_grp": fit_g.tau2_grp,
        },
    ]
    k = Counter(str(group) for group in fit_g.groups)
    for group in sorted(k):
        rows.append(
            {
                "segment": segment,
                "method": "b1g",
                "group": group,
                "k": k[group],
                "term_fitted": group in fit_g.group_star,
            }
        )
    return rows


def _late_row(pointer: dict[str, str], late: pd.DataFrame) -> dict[str, object]:
    strata = Counter(late["stratum"])
    return {
        "segment": "tc",
        "method": "late_rules_phase1a",
        "group": "",
        **pointer,
        "n_bracket": strata["late_tc"],
        "n_borrowed": strata["borrowed"],
        "n_excluded": strata["outside_tc_universe"],
        "applied": False,
        "check10_passed": True,
        "note": LATE_NOTE,
    }


def _map_summary(rows: list[dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows).reindex(columns=list(SUMMARY_COLUMNS))
    for name in ("k", "n_bracket", "n_borrowed", "n_excluded"):
        frame[name] = frame[name].astype("Int64")
    for name in ("term_fitted", "applied", "check10_passed"):
        frame[name] = frame[name].astype("boolean")
    for name in ("group", "path", "sha256", "run_id", "git_commit", "note"):
        frame[name] = frame[name].fillna("").astype(str)
    return frame


def _relation_tables(
    nodes: pd.DataFrame, scaffold: pd.DataFrame, ontology: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    parents = dict(zip(ontology["name"], ontology["parent"], strict=True))
    tables, flags = [], {}
    for source, target in RELATION_PAIRS:
        own = nodes.loc[nodes["dataset"].eq(source)]
        sources = sorted(set(own["label_set"]))
        pooled = set(own.loc[own["library_kind"].eq("pooled_pair"), "label_set"])
        targets = (
            scaffold
            if target == "large"
            else nodes.loc[nodes["dataset"].eq(target), ["node_id", "label_set"]]
        )
        rows, flag = atlas2.relations(sources, targets, parents, source, target, pooled)
        tables.append(rows)
        flags[(source, target)] = flag.set_index("source_label_set")
    table = pd.concat(tables, ignore_index=True).reindex(columns=list(RELATION_COLUMNS))
    columns = pd.DataFrame(index=nodes.index)
    for target in ("large", "cole"):
        for name in ("intermediate", "no_relation"):
            values = [
                bool(flags[(d, target)].at[label, name]) if (d, target) in flags else None
                for d, label in zip(nodes["dataset"], nodes["label_set"], strict=True)
            ]
            columns[f"{name}_{target}"] = pd.array(values, dtype="boolean")
    return table, columns[list(RELATION_FLAGS)]


def _membership(
    frames: dict[str, object], selected: pd.DataFrame, segment: str
) -> dict[str, pd.DataFrame]:
    _, _, unitwin = SEGMENT_FILES[segment]
    spec = atlas2.SEGMENTS[segment]
    sides = {"a": spec["source"]} if segment == "cl" else {"a": spec["source"], "b": spec["target"]}
    result = {}
    for side, dataset in sides.items():
        libraries = selected.loc[selected["dataset"].eq(dataset)]
        member = atlas2.window_membership(
            libraries, frames[unitwin], frames["anchor_sets"], segment, side
        )
        result[side] = member.merge(libraries[["obs_id", "node_id"]], on="obs_id", how="left")
    return result


def _output_var(source: pd.DataFrame) -> pd.DataFrame:
    var = source.copy()
    var.index = var.index.astype(object)
    for name in var.select_dtypes(include=["object", "str"]).columns:
        var[name] = var[name].astype("category")
    return var


def _adata(
    arrays: dict[str, np.ndarray], metadata: pd.DataFrame, index: str, var: pd.DataFrame, uns: dict
) -> anndata.AnnData:
    obs = metadata.set_index(index)
    obs.index = obs.index.astype(object)
    for name in obs.select_dtypes(include=["object", "str"]).columns:
        obs[name] = obs[name].astype("category")
    return anndata.AnnData(
        X=arrays["X"],
        obs=obs,
        var=var,
        uns={"atlas": uns},
        layers={name: values for name, values in arrays.items() if name != "X"},
    )


def _uns(kind: str, dataset: str, file: str, hashes: dict[str, str], paths: dict[str, Path],
         segment: str | None = None) -> dict[str, object]:  # fmt: skip
    uns: dict[str, object] = {
        "schema": SCHEMA,
        "kind": kind,
        "dataset": dataset,
        "scale": "log1p_cp10k",
        "cp_scale": float(CP_SCALE),
        "git_commit": git_state()[0] or "",
        **{f"sha256_{paths[key].stem}": hashes[key] for key in INPUT_FILES},
    }
    if segment is not None:
        uns["segment"] = segment
        uns["fill_stages"] = "|".join(atlas2.SEGMENTS[segment]["fill_stages"])
    if file in COLE_BEARING:
        uns["cole_source"] = COLE_SOURCE
    return uns


def _candidates(obs: pd.DataFrame, dataset: str) -> pd.DataFrame:
    try:
        return observations(obs)
    except (TypeError, ValueError) as error:
        raise DataContractError(f"{dataset} selected rows: {error}") from error


def _build(
    frames: dict[str, object],
    paths: dict[str, Path],
    hashes: dict[str, str],
    pointer: dict[str, str],
) -> dict[str, object]:
    ontology = frames["ontology"]
    statuses, selected_parts = [], []
    for dataset in atlas2.DATASETS:
        obs = frames[f"{dataset}_obs"]
        candidates = _candidates(obs, dataset)
        status = atlas2.select_libraries(obs, candidates)
        statuses.append(status)
        chosen = status.loc[status["status"].eq("selected"), "obs_id"]
        selected_parts.append(candidates.loc[candidates["obs_id"].isin(chosen)])
    selected = pd.concat(selected_parts, ignore_index=True)
    nodes, replicates, assignments = atlas2.own_node_table(
        selected, ontology, frames["stage_windows"]
    )
    library = pd.concat(statuses, ignore_index=True).merge(
        assignments[["obs_id", "dataset", "node_id", "replicate_id"]],
        on=["obs_id", "dataset"],
        how="left",
    )
    library[["node_id", "replicate_id"]] = library[["node_id", "replicate_id"]].fillna("")
    selected = selected.merge(
        assignments[["obs_id", "dataset", "node_id"]], on=["obs_id", "dataset"]
    )

    values = {}
    for dataset in atlas2.DATASETS:
        own = nodes["dataset"].eq(dataset)
        reps = replicates.loc[replicates["node_id"].isin(nodes.loc[own, "node_id"])]
        values[dataset] = _node_values(
            paths[SOURCE_H5AD[dataset]],
            frames[f"{dataset}_obs"],
            nodes.loc[own],
            reps,
            assignments.loc[assignments["dataset"].eq(dataset)],
            len(frames[f"{dataset}_var"]),
        )

    inputs, fits, support = {}, {}, []
    for segment in atlas2.SEGMENTS:
        inputs[segment] = _segment_inputs(frames, segment)
        fits[segment] = atlas2.fit_segment(inputs[segment])
        membership = _membership(frames, selected, segment)
        support.append(
            atlas2.support_columns(
                nodes, membership, inputs[segment]["windows"], fits[segment][1], segment
            )
        )
    relation_table, relation_flags = _relation_tables(nodes, frames["scaffold_nodes"], ontology)
    own_nodes = pd.concat([nodes, relation_flags, *support], axis=1).reindex(
        columns=list(OWN_NODE_COLUMNS)
    )

    late = frames["late_gene_rules"]
    routes = atlas2.gene_routes(
        frames["gene_groups"],
        frames["noise_ceiling"],
        {
            dataset: frames[f"{dataset}_var"]["ws290_name"].astype(str)
            for dataset in ("cole", "tintori", "large")
        },
        late[["wbgene", "stratum"]],
    )

    maps, summary_rows, corrected = {}, [], {}
    for segment, (dataset, _) in CORRECTED.items():
        fit, fit_g = fits[segment]
        genes = inputs[segment]["genes"]
        main = _main_genes(frames["gene_groups"], genes, segment)
        maps[segment] = _maps_table(inputs[segment], fit, fit_g, main)
        summary_rows.extend(_summary_rows(segment, fit, fit_g))
        own = own_nodes.loc[own_nodes["dataset"].eq(dataset)].reset_index(drop=True)
        var_genes = frames[f"{dataset}_var"].index.astype(str).tolist()
        node_x, node_se = values[dataset]["nodes"]["X"], values[dataset]["nodes"]["se"]
        status = atlas2.fill_status(own, segment)
        filled = status.eq("filled").to_numpy()
        x_fit = atlas2.reindex_genes(node_x[filled], var_genes, genes)
        se_fit = atlas2.reindex_genes(node_se[filled], var_genes, genes)
        result = atlas2.corrected_values(
            fit, fit_g, x_fit, se_fit, own.loc[filled, "b1g_group"].to_numpy(str), genes, main
        )
        layers = {}
        for name in ("b1", "b1g", "se_scaled"):
            layer = np.full((len(own), len(main)), np.nan)
            layer[filled] = result[name]
            layers[name] = layer
        x_main = atlas2.reindex_genes(node_x, var_genes, main)
        layers["d"] = atlas2.distance_layer(
            atlas2.reindex_genes(inputs[segment]["x"], genes, main),
            atlas2.reindex_genes(fit.s_s[None, :], genes, main)[0],
            x_main,
        )
        corrected[segment] = {"X": x_main, **layers, "fill_status": status, "genes": main}
    summary_rows.append(_late_row(pointer, late))
    return {
        "library": library,
        "own_nodes": own_nodes,
        "replicates": replicates,
        "relations": relation_table,
        "routes": routes,
        "maps": maps,
        "map_summary": _map_summary(summary_rows),
        "values": values,
        "corrected": corrected,
        "inputs": inputs,
    }


def _write_stage(
    stage: Path,
    built: dict[str, object],
    frames: dict[str, object],
    paths: dict[str, Path],
    hashes: dict[str, str],
    expected_counts: dict[str, object],
) -> None:
    own_nodes, replicates = built["own_nodes"], built["replicates"]
    keyed_tables = (
        ("library_assignment.tsv", built["library"], ("dataset", "obs_id")),
        ("own_nodes.tsv", own_nodes, ("node_id",)),
        ("own_replicates.tsv", replicates, ("replicate_id",)),
        ("relations.tsv", built["relations"], tuple(atlas2.RELATION_KEY)),
        ("gene_routes.tsv", built["routes"], ("wbgene",)),
        ("map_summary.tsv", built["map_summary"], ("segment", "method", "group")),
        *((f"maps_{segment}.tsv", table, ("wbgene",)) for segment, table in built["maps"].items()),
    )
    for name, table, columns in keyed_tables:
        _check_unique(table, columns, name, "output keys")
    stage.mkdir()
    for name, table, _ in keyed_tables:
        write_tsv(table, stage / name)
    summary = pd.DataFrame(
        [(key, _render(value)) for key, value in expected_counts.items()]
        + [("cole_source", COLE_SOURCE)],
        columns=["quantity", "value"],
    )
    write_tsv(summary, stage / "summary.tsv")
    for dataset in atlas2.DATASETS:
        var = _output_var(frames[f"{dataset}_var"])
        own = own_nodes.loc[own_nodes["dataset"].eq(dataset)]
        reps = replicates.loc[replicates["node_id"].isin(own["node_id"])]
        node_arrays = built["values"][dataset]["nodes"]
        name = f"{dataset}_nodes.h5ad"
        _adata(
            node_arrays, own, "node_id", var, _uns("own_node", dataset, name, hashes, paths)
        ).write_h5ad(stage / name, compression="gzip")
        name = f"{dataset}_replicates.h5ad"
        _adata(
            {"X": built["values"][dataset]["replicates"]},
            reps,
            "replicate_id",
            var,
            _uns("own_replicate", dataset, name, hashes, paths),
        ).write_h5ad(stage / name, compression="gzip")
    for segment, (dataset, name) in CORRECTED.items():
        result = built["corrected"][segment]
        var = _output_var(frames[f"{dataset}_var"]).loc[result["genes"]]
        own = own_nodes.loc[own_nodes["dataset"].eq(dataset)].reset_index(drop=True)
        own = own.assign(fill_status=result["fill_status"].to_numpy(str))
        arrays = {key: result[key] for key in ("X", "b1", "b1g", "se_scaled", "d")}
        _adata(
            arrays, own, "node_id", var, _uns("corrected", dataset, name, hashes, paths, segment)
        ).write_h5ad(stage / name, compression="gzip")


# --- checks


def _read_stage(stage: Path) -> dict[str, object]:
    tables = {
        name: pd.read_csv(stage / name, sep="\t", dtype=str, keep_default_na=False)
        for name in TABLE_FILES
    }
    files = {name: anndata.read_h5ad(stage / name) for name in H5AD_FILES}
    return {"tables": tables, "files": files, "folder": stage}


def _counts(staged: dict[str, object], frames: dict[str, object]) -> dict[str, object]:
    tables, files = staged["tables"], staged["files"]
    library, nodes = tables["library_assignment.tsv"], tables["own_nodes.tsv"]
    reps, routes = tables["own_replicates.tsv"], tables["gene_routes.tsv"]
    relations, summary = tables["relations.tsv"], tables["map_summary.tsv"]
    maps_tc = tables["maps_tc.tsv"]
    counts: dict[str, object] = {}
    node_dataset = dict(zip(nodes["node_id"], nodes["dataset"], strict=True))
    for dataset in atlas2.DATASETS:
        rows = library.loc[library["dataset"].eq(dataset)]
        own = nodes.loc[nodes["dataset"].eq(dataset)]
        own_reps = reps.loc[reps["node_id"].map(node_dataset).eq(dataset)]
        counts[f"source_rows_{dataset}"] = len(rows)
        counts[f"selected_{dataset}"] = int(rows["status"].eq("selected").sum())
        counts[f"nodes_{dataset}"] = len(own)
        for tier in ("A", "B", "C", "none"):
            counts[f"tier_{tier.lower()}_{dataset}"] = int(own["tier"].eq(tier).sum())
        counts[f"replicates_{dataset}"] = len(own_reps)
        for kind in ("exact", "under", "over"):
            counts[f"coverage_{kind}_{dataset}"] = int(own_reps["coverage"].eq(kind).sum())
        counts[f"empty_clade_nodes_{dataset}"] = int(
            own["founder"].isin({"P0", "P1", "P2", "P3", "P4", "EMS"}).sum()
        )
    for segment, (dataset, name) in CORRECTED.items():
        fill = Counter(files[name].obs["fill_status"].astype(str))
        for status in ("stage_out_of_range", "no_exact_embryo", "filled"):
            counts[f"fill_{status}_{dataset}"] = fill[status]
        counts[f"fit_genes_{segment}"] = len(tables[f"maps_{segment}.tsv"])
        counts[f"main_genes_{segment}"] = files[name].n_vars
    counts["estimation_mask_tc"] = int(maps_tc["estimation"].eq("true").sum())
    counts["row_role_main_tc"] = int(maps_tc["row_role"].eq("main").sum())
    counts["row_role_primary_silent_tc"] = int(
        maps_tc["row_role"].eq("fit_byproduct_primary_silent").sum()
    )
    for name in ("cl_n_window_libraries", "cl_n_fitted_libraries", "tc_n_window_libraries",
                 "tc_n_fitted_libraries", "tc_n_target_window_libraries",
                 "tc_n_target_fitted_libraries"):  # fmt: skip
        key = name.replace("_n_", "_", 1)
        counts[key] = int(pd.to_numeric(nodes[name].replace("", np.nan)).sum())
    groups = summary.loc[summary["method"].eq("b1g") & summary["group"].ne("")]
    for segment in atlas2.SEGMENTS:
        rows = groups.loc[groups["segment"].eq(segment) & groups["term_fitted"].eq("true")]
        counts[f"b1g_terms_{segment}"] = tuple(sorted(rows["group"]))
    in_groups = routes["wbgene"].isin(set(frames["gene_groups"]["wbgene"].astype(str)))
    known = routes.loc[in_groups]
    for route in ("own_fit", "bracket_rule", "borrowed_rule", "no_tintori", "gap", "no_map"):
        counts[f"route_tc_{route}"] = int(known["route_tc"].eq(route).sum())
    counts["route_tc_row6"] = int(
        (known["route_tc"].eq("no_tintori") & known["late_stratum"].eq("")).sum()
    )
    counts["route_tc_no_map_union"] = int(routes["route_tc"].eq("no_map").sum())
    counts["route_cl_own_fit"] = int(routes["route_cl"].eq("own_fit").sum())
    counts["gene_union"] = len(routes)
    counts["gene_union_absent"] = int((~in_groups).sum())
    for label, fit in (("cl", "fit_cl"), ("tc_fit", "fit_tc"), ("tc_main", "in_main_tc")):
        segment = label[:2]
        chosen = routes[fit].eq("true")
        counts[f"estimation_{label}"] = int(
            (chosen & routes[f"estimation_{segment}"].eq("true")).sum()
        )
        counts[f"evaluation_{label}"] = int(
            (chosen & routes[f"evaluation_{segment}"].eq("true")).sum()
        )
        counts[f"held_out_{label}"] = int((chosen & routes[f"held_out_{segment}"].eq("true")).sum())
    silent = routes["cl_fit_windows_silent"].eq("true")
    counts["cl_fit_windows_silent"] = int(silent.sum())
    for kind in ("estimation", "evaluation", "held_out"):
        counts[f"cl_fit_windows_silent_{kind}"] = int(
            (silent & routes[f"{kind}_cl"].eq("true")).sum()
        )
    late = frames["late_gene_rules"]
    counts["late_rows"] = len(late)
    counts["late_overlap_genes"] = int(
        tables["late_rules_diagnostic.tsv"]["n_overlap_genes"].iloc[0]
    )
    for stratum in ("late_tc", "borrowed", "outside_tc_universe"):
        counts[f"late_stratum_{stratum}"] = int(routes["late_stratum"].eq(stratum).sum())
    counts["late_rule_status_not_applied"] = int(routes["late_rule_status"].eq("not_applied").sum())
    z2z3 = nodes.loc[nodes["dataset"].eq("cole") & nodes["label_set"].eq("Z2|Z3")]
    counts["z2z3_nodes_cole"] = len(z2z3)
    counts["z2z3_libraries_cole"] = int(z2z3["n_libraries"].astype(int).sum())
    counts["z2z3_depths_cole"] = tuple(sorted(z2z3["depth"].astype(int)))
    counts["map_summary_keys"] = tuple(
        sorted(
            f"{s}|{m}|{g}"
            for s, m, g in summary[["segment", "method", "group"]].itertuples(index=False)
        )
    )
    for source, target in RELATION_PAIRS:
        pair = f"{source}_{target}"
        rows = relations.loc[
            relations["source_dataset"].eq(source) & relations["target_dataset"].eq(target)
        ]
        kinds = Counter(rows["relation"])
        for kind in atlas2.RELATION_TYPES:
            counts[f"relations_{pair}_{kind}"] = kinds[kind]
        own = nodes.loc[nodes["dataset"].eq(source)].drop_duplicates("label_set")
        counts[f"relations_{pair}_sources"] = len(own)
        for name in ("intermediate", "no_relation"):
            counts[f"relations_{pair}_{name}"] = int(own[f"{name}_{target}"].eq("true").sum())
    for dataset in atlas2.DATASETS:
        own = nodes.loc[nodes["dataset"].eq(dataset)]
        for name in RELATION_FLAGS:
            counts[f"{name}_{dataset}"] = _triple(
                own[name].replace({"": None, "true": True, "false": False})
            )
        all_na = [name for name in (*CL_SUPPORT, *TC_SUPPORT) if own[name].eq("").all()]
        counts[f"support_{dataset}_na_columns"] = tuple(sorted(all_na))
        for stage in sorted(set(own["stage"]), key=stage_sort_key):
            at = own.loc[own["stage"].eq(stage)]
            for name in (*CL_SUPPORT, *TC_SUPPORT):
                if name in all_na:
                    continue
                key = f"support_{dataset}_{stage}_{name}"
                if name in SUPPORT_COUNTS:
                    numbers = pd.to_numeric(at[name].replace("", np.nan))
                    counts[key] = int(numbers.sum())
                    if name in ("cl_n_window_libraries", "tc_n_window_libraries"):
                        counts[f"{key}_nodes"] = int((numbers > 0).sum())
                else:
                    counts[key] = _triple(
                        at[name].replace({"": None, "true": True, "false": False})
                    )
    return counts


def _check_counts(
    staged: dict[str, object], frames: dict[str, object], expected: dict[str, object]
) -> None:
    actual = _counts(staged, frames)
    for key in sorted(actual.keys() | expected.keys()):
        _check(
            key in expected and key in actual and actual[key] == expected[key],
            f"1.{key}",
            lambda key=key: (
                f"found {actual.get(key, 'absent')}, expected {expected.get(key, 'absent')}"
            ),
        )
    summary = staged["tables"]["summary.tsv"]
    wanted = [[key, _render(value)] for key, value in expected.items()]
    _check(
        list(summary.columns) == ["quantity", "value"]
        and summary.to_numpy().tolist() == [*wanted, ["cole_source", COLE_SOURCE]],
        "1.summary",
        "summary.tsv differs from the counts and D147's sentence",
    )


def _selected(obs: pd.DataFrame) -> pd.Series:
    return obs["qc_pass"].astype(bool) & obs["label_kind"].astype(str).isin(
        {"lineage", "cross_lineage"}
    )


def _first_difference(found: str, wanted: str) -> str:
    for number, (a, b) in enumerate(zip(found.splitlines(), wanted.splitlines(), strict=False)):
        if a != b:
            return f"line {number}: {a!r}, expected {b!r}"
    return "the row counts differ"


def _assignment_tables(frames: dict[str, object]) -> dict[str, object]:
    """Rebuild the node and replicate tables and each library's place from ``obs`` (check 2)."""
    lineage = frames["ontology"].set_index("name")
    parents = lineage["parent"].to_dict()
    windows = {
        (str(row.dataset), str(row.stage)): (float(row.lo), float(row.hi))
        for row in frames["stage_windows"].itertuples(index=False)
    }
    node_rows, replicate_rows, place = [], [], {}
    for dataset in atlas2.DATASETS:
        prefix = {"cole": "C", "tintori": "T"}[dataset]
        chosen = frames[f"{dataset}_obs"].loc[lambda obs: _selected(obs)]
        libraries = pd.DataFrame(
            {
                "obs_id": chosen.index.astype(str),
                "label_set": chosen["label_set"].astype(str).to_numpy(),
                "stage": chosen["stage_nominal"].astype(str).to_numpy(),
                "embryo_id": chosen["embryo_id"].astype(str).to_numpy(),
                "cells": chosen["cells_per_library"].astype("int64").to_numpy(),
            }
        )
        keys = sorted(
            set(zip(libraries["label_set"], libraries["stage"], strict=True)),
            key=lambda key: (key[0], stage_sort_key(key[1])),
        )
        replicate_number = 0
        for node_number, (label, stage) in enumerate(keys, start=1):
            node_id = f"{prefix}{node_number:04d}"
            part = libraries.loc[libraries["label_set"].eq(label) & libraries["stage"].eq(stage)]
            members = parse_label_set(label)
            chains = {member: [member, *_ancestors(member, parents)] for member in members}
            _check(
                all(member in parents and chain[-1] == "P0" for member, chain in chains.items()),
                "2.lineage",
                f"{dataset} {label}: a member does not reach P0",
            )
            founders = {lineage.at[member, "clade"] or member for member in members}
            depths = {len(chain) - 1 for chain in chains.values()}
            groups = {founder_group(member) for member in members}
            kinds = set(part["cells"].tolist())
            _check(
                len(founders) == len(depths) == len(groups) == 1
                and kinds in ({1}, {2})
                and (dataset, stage) in windows,
                "2.lineage",
                f"{dataset} {label} {stage}: founder, depth, group, kind or window",
            )
            coverage: Counter[str] = Counter()
            for embryo in sorted(set(part["embryo_id"])):
                replicate_number += 1
                replicate_id = f"{prefix}R{replicate_number:05d}"
                own = part.loc[part["embryo_id"].eq(embryo)]
                cells = int(own["cells"].sum())
                covered = (
                    "exact"
                    if cells == len(members)
                    else ("under" if cells < len(members) else "over")
                )
                coverage[covered] += 1
                replicate_rows.append((replicate_id, node_id, embryo, len(own), cells, covered))
                place.update(
                    {(dataset, obs_id): (node_id, replicate_id) for obs_id in own["obs_id"]}
                )
            exact = coverage["exact"]
            tier = (
                "A" if exact >= atlas2.TIER_A_MIN_EMBRYOS else {2: "B", 1: "C"}.get(exact, "none")
            )
            node_rows.append(
                (
                    node_id,
                    dataset,
                    label,
                    stage,
                    founders.pop(),
                    depths.pop(),
                    groups.pop(),
                    "single" if kinds == {1} else "pooled_pair",
                    *windows[(dataset, stage)],
                    len(part),
                    len(set(part["embryo_id"])),
                    exact,
                    coverage["under"],
                    coverage["over"],
                    tier,
                )
            )
    return {
        "nodes": pd.DataFrame(node_rows, columns=list(atlas2.NODE_COLUMNS)),
        "replicates": pd.DataFrame(replicate_rows, columns=list(atlas2.REPLICATE_COLUMNS)),
        "place": place,
    }


def _check_assignment(staged: dict[str, object], frames: dict[str, object]) -> dict[str, object]:
    tables = staged["tables"]
    library, nodes, reps = (
        tables["library_assignment.tsv"],
        tables["own_nodes.tsv"],
        tables["own_replicates.tsv"],
    )
    assigned = _assignment_tables(frames)
    datasets_valid = library["dataset"].isin(atlas2.DATASETS).all()
    for dataset in atlas2.DATASETS:
        obs = frames[f"{dataset}_obs"]
        rows = library.loc[library["dataset"].eq(dataset)].set_index("obs_id")
        _check(
            datasets_valid and sorted(rows.index) == sorted(obs.index.astype(str)),
            "2.roster",
            f"{dataset} library_assignment.tsv rows differ from the source obs",
        )
        keep = _selected(obs)
        for obs_id in obs.index:
            entry = rows.loc[str(obs_id)]
            wanted = "selected" if keep.loc[obs_id] else "not_candidate"
            _check(entry["status"] == wanted, "2.status", f"{dataset} {obs_id}: {entry['status']}")
            if wanted != "selected":
                _check(
                    entry["node_id"] == "" and entry["replicate_id"] == "",
                    "2.unselected",
                    f"{dataset} {obs_id} has a node",
                )
                continue
            _check(
                assigned["place"][(dataset, str(obs_id))]
                == (entry["node_id"], entry["replicate_id"]),
                "2.node",
                f"{dataset} {obs_id}: node {entry['node_id']}, replicate {entry['replicate_id']}",
            )
    selected = int(library["status"].eq("selected").sum())
    _check(
        nodes["n_libraries"].astype(int).sum() == selected == reps["n_libraries"].astype(int).sum(),
        "2.total",
        f"library totals differ from the selected count {selected}",
    )
    for condition, table, rebuilt in (
        ("2.nodes", nodes, assigned["nodes"]),
        ("2.replicates", reps, assigned["replicates"]),
    ):
        found = _text(table.reindex(columns=rebuilt.columns).reset_index(drop=True))
        wanted_text = _text(rebuilt)
        _check(
            found == wanted_text,
            condition,
            lambda found=found, wanted_text=wanted_text: _first_difference(found, wanted_text),
        )
    return assigned


def _check_metadata(
    staged: dict[str, object],
    frames: dict[str, object],
    paths: dict[str, Path],
    hashes: dict[str, str],
) -> None:
    tables, files = staged["tables"], staged["files"]
    git = git_state()[0] or ""
    for name, data in files.items():
        dataset = name.split("_")[0]
        kind = (
            "corrected"
            if name in {v[1] for v in CORRECTED.values()}
            else ("own_node" if name.endswith("_nodes.h5ad") else "own_replicate")
        )
        segment = next((s for s, (_, f) in CORRECTED.items() if f == name), None)
        wanted = {
            "schema": SCHEMA,
            "kind": kind,
            "dataset": dataset,
            "scale": "log1p_cp10k",
            "cp_scale": CP_SCALE,
            "git_commit": git,
        }
        wanted.update({f"sha256_{paths[key].stem}": digest for key, digest in hashes.items()})
        if segment is not None:
            wanted.update(
                segment=segment, fill_stages="|".join(atlas2.SEGMENTS[segment]["fill_stages"])
            )
        if dataset == "cole" or segment == "tc":
            wanted["cole_source"] = COLE_SOURCE
        found = dict(data.uns.get("atlas", {}))
        _check(
            set(found) == set(wanted), "6.uns_keys", f"{name}: {sorted(set(found) ^ set(wanted))}"
        )
        for key, value in found.items():
            _check(
                isinstance(value, (str, int, float)) and not isinstance(value, (bool, np.bool_)),
                "6.uns_type",
                f"{name} {key}: {type(value).__name__}",
            )
            _check(key == "git_commit" or value == wanted[key], "6.uns_value", f"{name} {key}")
        _check(
            isinstance(found.get("cp_scale"), float),
            "6.uns_type",
            f"{name} cp_scale: {type(found.get('cp_scale')).__name__}",
        )
        with h5py.File(staged["folder"] / name, "r") as handle:
            arrays = [handle["X"], *(handle["layers"].values() if "layers" in handle else ())]
            _check(
                all(
                    isinstance(array, h5py.Dataset)
                    and array.compression == "gzip"
                    and array.dtype == np.float64
                    for array in arrays
                ),
                "6.storage",
                f"{name} arrays are not dense gzip float64",
            )
        _check(found.get("git_commit") == git, "6.uns_value", f"{name} git_commit")
        _check(
            set(data.layers) - {None} == LAYERS[kind],
            "6.layers",
            f"{name}: {sorted(set(data.layers) - {None})}",
        )
        source_var = frames[f"{dataset}_var"]
        if kind == "corrected":
            table = tables["own_nodes.tsv"].loc[tables["own_nodes.tsv"]["dataset"].eq(dataset)]
            index_name = "node_id"
            groups = frames["gene_groups"]
            in_main = _flags(groups[f"expressed_{segment}"])
            if segment == "tc":
                in_main = in_main & ~_flags(groups["no_tc_primary_anchor"])
            genes = groups.loc[in_main, "wbgene"].astype(str).tolist()
            _check(
                set(genes) <= set(source_var.index.astype(str)),
                "6.var",
                f"{name}: a main-layer gene is not in the source var",
            )
            source_var = source_var.loc[genes]
        elif kind == "own_node":
            table = tables["own_nodes.tsv"].loc[tables["own_nodes.tsv"]["dataset"].eq(dataset)]
            index_name = "node_id"
        else:
            own_ids = set(
                tables["own_nodes.tsv"].loc[
                    tables["own_nodes.tsv"]["dataset"].eq(dataset), "node_id"
                ]
            )
            table = tables["own_replicates.tsv"].loc[
                tables["own_replicates.tsv"]["node_id"].isin(own_ids)
            ]
            index_name = "replicate_id"
        _check(data.shape == (len(table), len(source_var)), "6.shape", f"{name}: {data.shape}")
        _check(
            data.var_names.astype(str).tolist() == source_var.index.astype(str).tolist()
            and _text(data.var.reset_index(drop=True)) == _text(source_var.reset_index(drop=True)),
            "6.var",
            f"{name} var differs from the source var",
        )
        _check(data.obs.index.name == index_name, "6.index_name", f"{name}: {data.obs.index.name}")
        _check(
            data.obs_names.astype(str).tolist() == table[index_name].tolist(),
            "6.index",
            f"{name} obs index differs from the table ids",
        )
        _check(index_name not in data.obs.columns, "6.id_column", f"{name} repeats {index_name}")
        obs_columns = [c for c in table.columns if c != index_name]
        if kind == "corrected":
            obs_columns = [*obs_columns, "fill_status"]
        _check(list(data.obs.columns) == obs_columns, "6.obs_columns", f"{name} obs columns differ")
        rendered = _text(
            data.obs.reset_index(drop=True)[[c for c in obs_columns if c != "fill_status"]]
        )
        _check(
            rendered == _text(table.drop(columns=index_name).reset_index(drop=True)),
            "6.obs_text",
            f"{name} obs text differs from the table",
        )
    routes = tables["gene_routes.tsv"]["wbgene"].tolist()
    _check(
        all(a < b for a, b in zip(routes, routes[1:], strict=False)),
        "6.routes",
        "gene_routes.tsv is not sorted by a unique wbgene",
    )


def _number(text: object) -> float:
    """Read one staged number; text that is not a number reads as NaN."""
    try:
        return float(text)
    except (TypeError, ValueError):
        return float("nan")


def _ancestors(cell: str, parents: dict[str, str]) -> list[str]:
    """Walk up the parents, at most ``len(parents)`` steps.

    The bound only ensures the walk ends. A member caught in a cycle that does not hold P0
    then fails "does not reach P0" (check 2).
    """
    chain = []
    while parents.get(cell, "") and len(chain) < len(parents):
        cell = parents[cell]
        chain.append(cell)
    return chain


def _expected_relations(
    sources: list[str], pooled: set[str], targets: pd.DataFrame, parents: dict[str, str]
) -> tuple[set[tuple], dict[str, tuple[bool, bool]], dict[str, tuple[str, str]]]:
    """Recompute relation rows and flags from the ontology, without ``atlas2.relations``."""
    chains = {cell: _ancestors(cell, parents) for cell in parents}
    label_sets = sorted(set(targets["label_set"]))
    members = {label: set(parse_label_set(label)) for label in label_sets}
    rows, flags = set(), {}
    for source in sources:
        s = set(parse_label_set(source))
        found, set_relation = [], source in pooled and source in members
        for target in label_sets:
            t = members[target]
            shared = s & t
            if shared and not (source in pooled and s == t):
                set_relation = True
                kind = (
                    "equal"
                    if s == t
                    else "contained_in"
                    if s < t
                    else "contains"
                    if s > t
                    else "overlaps"
                )
                found.append((target, kind, 0, len(shared)))
            down = sum(1 for cell in t if chains[cell][:1] and chains[cell][0] in s)
            up = sum(1 for cell in s if chains[cell][:1] and chains[cell][0] in t)
            if down:
                found.append((target, "parent_of", 1, down))
            if up:
                found.append((target, "child_of", 1, up))
        kinds = {row[1] for row in found}
        if not set_relation and "parent_of" not in kinds:
            depth = {}
            for target in label_sets:
                for cell in members[target]:
                    for k, ancestor in enumerate(chains[cell], start=1):
                        if ancestor in s and k >= 2:
                            depth.setdefault(target, []).append(k)
            if depth:
                k_star = min(min(ks) for ks in depth.values())
                for target, ks in depth.items():
                    if k_star in ks:
                        found.append((target, "ancestor_of", k_star, ks.count(k_star)))
        if not set_relation and "child_of" not in kinds:
            hits = {}
            for cell in s:
                for k, ancestor in enumerate(chains[cell], start=1):
                    if k >= 2:
                        for target in label_sets:
                            if ancestor in members[target]:
                                hits.setdefault(k, Counter())[target] += 1
            if hits:
                k_star = min(hits)
                found.extend((t, "descendant_of", k_star, n) for t, n in hits[k_star].items())
        kinds = {row[1] for row in found}
        down = bool(kinds & {"parent_of", "ancestor_of"})
        up = bool(kinds & {"child_of", "descendant_of"})
        flags[source] = (down and up and not set_relation, not found and not set_relation)
        rows.update((source, *row) for row in found)
    nodes_of = targets.groupby("label_set")["node_id"].apply(lambda ids: "|".join(sorted(ids)))
    extra = {}
    for label in label_sets:
        modal = ""
        if "n_cells" in targets:
            part = targets.loc[targets["label_set"].eq(label)]
            top = part.loc[part["n_cells"].astype(int).eq(part["n_cells"].astype(int).max())]
            modal = str(top.loc[top["bin_start"].astype(float).idxmin(), "node_id"])
        extra[label] = (nodes_of[label], modal)
    return rows, flags, extra


def _check_relations(staged: dict[str, object], frames: dict[str, object]) -> None:
    tables = staged["tables"]
    relations, nodes = tables["relations.tsv"], tables["own_nodes.tsv"]
    ontology, scaffold = frames["ontology"], frames["scaffold_nodes"]
    parents = dict(zip(ontology["name"], ontology["parent"], strict=True))
    _check_unique(relations, tuple(atlas2.RELATION_KEY), "relations.tsv", "7.unique")
    generations = relations["generations"].astype(int)
    kinds = relations["relation"]
    set_kinds = kinds.isin({"equal", "contained_in", "contains", "overlaps"})
    one = kinds.isin({"parent_of", "child_of"})
    _check(
        (generations.eq(0) == set_kinds).all()
        and (generations.eq(1) == one).all()
        and (generations.ge(2) == ~(set_kinds | one)).all(),
        "7.generations",
        "generations do not match the relation types",
    )
    pairs = set(relations[["source_dataset", "target_dataset"]].itertuples(index=False, name=None))
    for source, target in RELATION_PAIRS:
        own = nodes.loc[nodes["dataset"].eq(source)]
        targets = (
            scaffold
            if target == "large"
            else nodes.loc[nodes["dataset"].eq(target), ["node_id", "label_set"]]
        )
        rows = relations.loc[
            relations["source_dataset"].eq(source) & relations["target_dataset"].eq(target)
        ]
        _check(
            pairs <= set(RELATION_PAIRS)
            and set(rows["source_label_set"]) <= set(own["label_set"])
            and set(rows["target_label_set"]) <= set(targets["label_set"].astype(str)),
            "7.labels",
            f"{source} -> {target}: a label set is not in its dataset",
        )
        pooled = set(own.loc[own["library_kind"].eq("pooled_pair"), "label_set"])
        _check(
            not (rows["relation"].eq("equal") & rows["source_label_set"].isin(pooled)).any(),
            "7.pooled",
            f"{source} -> {target}: an equal row has a pooled_pair source",
        )
        expected, flags, extra = _expected_relations(
            sorted(set(own["label_set"])), pooled, targets, parents
        )
        found = {
            (
                r.source_label_set,
                r.target_label_set,
                r.relation,
                int(r.generations),
                int(r.n_witnesses),
            )
            for r in rows.itertuples(index=False)
        }
        _check(
            found == expected,
            "7.rows",
            f"{source} -> {target}: {sorted(found ^ expected)[:5]}",
        )
        for r in rows.itertuples(index=False):
            _check(
                (r.target_nodes, r.target_modal_node) == extra[r.target_label_set],
                "7.target_nodes",
                f"{source} -> {target} {r.target_label_set}",
            )
        for label, (intermediate, none) in flags.items():
            at = own.loc[own["label_set"].eq(label)]
            _check(
                at[f"intermediate_{target}"].eq(str(intermediate).lower()).all()
                and at[f"no_relation_{target}"].eq(str(none).lower()).all(),
                "7.flags",
                f"{source} -> {target} {label}",
            )
    _check(
        nodes.loc[nodes["dataset"].eq("cole"), ["intermediate_cole", "no_relation_cole"]]
        .eq("")
        .all()
        .all(),
        "7.flags",
        "a Cole node has a Cole relation flag",
    )


def _rebuild_inputs(frames: dict[str, object], segment: str) -> dict[str, object]:
    """Rebuild the fit inputs without ``segment_fit_inputs`` (check 9)."""
    spec = atlas2.SEGMENTS[segment]
    source_key, target_key, unitwin_key = SEGMENT_FILES[segment]
    key = ["unit_id", "stage_a", "stage_b"]
    anchors = frames["anchor_sets"]
    flagged = anchors.loc[
        anchors["segment"].astype(str).eq(segment) & _flags(anchors[spec["flag"]])
    ]
    unitwin = frames[unitwin_key].astype({name: str for name in key})
    windows = flagged[key].astype(str).merge(unitwin, on=key, how="left", validate="one_to_one")
    _check(
        windows["cells"].notna().all(), "9.windows", f"{segment}: a window has no unit-window row"
    )
    groups = frames["gene_groups"]
    source, target = frames[source_key], frames[target_key]
    genes = [
        gene
        for gene in groups.loc[_flags(groups[f"in_{segment}"]), "wbgene"].astype(str)
        if gene in source.columns and gene in target.columns
    ]
    x, z, n_s, n_t = [], [], [], []
    for window in windows.itertuples(index=False):
        for table, means, counts in ((source, x, n_s), (target, z, n_t)):
            rows = table.loc[
                table["unit_id"].astype(str).eq(window.unit_id)
                & table["stage_a"].astype(str).eq(window.stage_a)
                & table["stage_b"].astype(str).eq(window.stage_b)
            ]
            means.append(rows[genes].to_numpy(float).mean(axis=0))
            counts.append(len(rows))
    ceiling = frames["noise_ceiling"]
    sigma = {}
    for dataset in (spec["source"], spec["target"]):
        rows = ceiling.loc[
            ceiling["segment"].astype(str).eq(segment)
            & ceiling["dataset"].astype(str).eq(dataset)
            & ceiling["anchor_set"].astype(str).eq(spec["anchor_set"])
        ]
        sigma[dataset] = (
            rows.set_index(rows["wbgene"].astype(str))["sigma"].reindex(genes).to_numpy(float)
        )
    by_gene = groups.set_index(groups["wbgene"].astype(str))
    return {
        "genes": genes,
        "x": np.asarray(x),
        "z": np.asarray(z),
        "n_s": np.asarray(n_s),
        "n_t": np.asarray(n_t),
        "sigma_s": sigma[spec["source"]],
        "sigma_t": sigma[spec["target"]],
        "estimation_mask": by_gene[f"group_{segment}"]
        .reindex(genes)
        .astype(str)
        .eq("estimation")
        .to_numpy(),
        "groups": np.array([founder_group(str(c).split("|")[0]) for c in windows["cells"]]),
    }


def _refit(rebuilt: dict[str, object]) -> tuple[object, object]:
    arguments = (
        rebuilt["estimation_mask"],
        rebuilt["sigma_s"],
        rebuilt["sigma_t"],
        rebuilt["n_s"],
        rebuilt["n_t"],
    )
    fit = fit_b1(rebuilt["x"], rebuilt["z"], *arguments)
    fit_g = fit_b1g(rebuilt["x"], rebuilt["z"], rebuilt["groups"], *arguments)
    return fit, fit_g


def _check_fit_genes(
    frames: dict[str, object], rebuilt: dict[str, dict], expected: dict[str, object]
) -> None:
    groups = frames["gene_groups"]
    for segment in atlas2.SEGMENTS:
        wanted = set(groups.loc[_flags(groups[f"expressed_{segment}"]), "wbgene"].astype(str))
        _check(
            set(rebuilt[segment]["genes"]) == wanted,
            "8.genes",
            f"{segment} fit genes differ from expressed_{segment}",
        )
    count = int(np.sum(rebuilt["tc"]["estimation_mask"]))
    _check(
        count == expected.get("estimation_mask_tc"),
        "8.mask",
        f"tc estimation mask has {count} genes",
    )


def _check_maps(
    staged: dict[str, object], frames: dict[str, object], rebuilt: dict, refits: dict
) -> None:
    tables = staged["tables"]
    for segment in atlas2.SEGMENTS:
        table = tables[f"maps_{segment}.tsv"]
        fit, fit_g = refits[segment]
        genes = rebuilt[segment]["genes"]
        _check(table["wbgene"].tolist() == genes, "9.wbgene", f"maps_{segment}.tsv genes differ")
        mask = ["true" if value else "false" for value in rebuilt[segment]["estimation_mask"]]
        _check(
            table["estimation"].tolist() == mask,
            "9.estimation",
            segment,
        )
        routes = tables["gene_routes.tsv"]
        in_main = dict(zip(routes["wbgene"], routes[f"in_main_{segment}"], strict=True))
        roles = [
            "main" if in_main.get(g) == "true" else "fit_byproduct_primary_silent" for g in genes
        ]
        _check(table["row_role"].tolist() == roles, "9.row_role", segment)
        group_columns = sorted(c for c in table.columns if c.startswith("r_"))
        _check(group_columns == sorted(f"r_{g}" for g in fit_g.group_star), "9.groups", segment)
        wanted = {name: getattr(fit, name) for name in MAP_COLUMNS}
        wanted["w_min"] = rebuilt[segment]["x"].min(axis=0)
        wanted["w_max"] = rebuilt[segment]["x"].max(axis=0)
        wanted.update({f"r_{g}": values for g, values in fit_g.group_star.items()})
        for name, values in wanted.items():
            parsed = pd.to_numeric(table[name]).to_numpy(float)
            _check(
                bool(np.all(atlas2.within_file_tolerance(parsed, values))),
                "9.values",
                f"maps_{segment}.tsv {name}",
            )
    summary = tables["map_summary.tsv"]
    fitted = summary.loc[summary["method"].ne("late_rules_phase1a")]
    keys = set(fitted[["segment", "method", "group"]].itertuples(index=False, name=None))
    wanted_keys = set()
    for segment, (fit, fit_g) in refits.items():
        wanted_keys |= {(segment, "b1", ""), (segment, "b1g", "")}
        k = Counter(str(g) for g in fit_g.groups)
        wanted_keys |= {(segment, "b1g", g) for g in k}
        for method, source in (("b1", fit), ("b1g", fit_g.b1)):
            row = fitted.loc[
                fitted["segment"].eq(segment) & fitted["method"].eq(method) & fitted["group"].eq("")
            ]
            names = [*HYPERPARAMETERS, *(("tau2_grp",) if method == "b1g" else ())]
            values = [getattr(source, h) for h in HYPERPARAMETERS] + (
                [fit_g.tau2_grp] if method == "b1g" else []
            )
            for name, value in zip(names, values, strict=True):
                _check(
                    len(row) == 1
                    and bool(atlas2.within_file_tolerance(float(row[name].iloc[0]), value)),
                    "9.summary",
                    f"{segment} {method} {name}",
                )
        for group, count in k.items():
            row = fitted.loc[fitted["segment"].eq(segment) & fitted["group"].eq(group)]
            _check(
                len(row) == 1
                and row["k"].iloc[0] == str(count)
                and row["term_fitted"].iloc[0] == str(group in fit_g.group_star).lower(),
                "9.summary",
                f"{segment} group {group}",
            )
    _check(keys == wanted_keys, "9.summary_keys", lambda: f"{sorted(keys ^ wanted_keys)}")


def _take(values: np.ndarray, genes: list[str], wanted: list[str], condition: str) -> np.ndarray:
    """Columns of ``values`` for the ``wanted`` genes, by the checks' own id lookup."""
    position = {gene: i for i, gene in enumerate(genes)}
    _check(all(gene in position for gene in wanted), condition, "a gene is missing")
    return np.asarray(values)[:, [position[gene] for gene in wanted]]


def _recompute_values(
    path: Path, nodes: pd.DataFrame, reps: pd.DataFrame, library: pd.DataFrame
) -> dict:
    """Read every node again, through ``lgi.pseudobulk.log_cp10k`` and a group-by (check 5)."""
    with h5py.File(path, "r") as handle:
        source = anndata.AnnData(
            X=read_elem(handle["X"]), obs=read_elem(handle["obs"]), var=read_elem(handle["var"])
        )
    cells = source.obs["cells_per_library"].astype(float)
    chosen = library.loc[library["replicate_id"].ne("")]
    rep_values = {}
    for replicate_id, group in chosen.groupby("replicate_id", sort=True):
        ids = group["obs_id"].tolist()
        weights = cells.loc[ids].to_numpy()
        values = log_cp10k(source, ids)
        rep_values[replicate_id] = (weights[:, None] * values).sum(axis=0) / weights.sum()
    n_genes = source.n_vars
    main, se, all_embryos = (np.full((len(nodes), n_genes), np.nan) for _ in range(3))
    for i, node_id in enumerate(nodes["node_id"]):
        part = reps.loc[reps["node_id"].eq(node_id)]
        everything = np.vstack([rep_values[r] for r in part["replicate_id"]])
        all_embryos[i] = everything.mean(axis=0)
        exact = everything[part["coverage"].eq("exact").to_numpy()]
        if len(exact):
            main[i] = exact.mean(axis=0)
            b = len(exact)
            se[i] = (
                np.sqrt(((exact - main[i]) ** 2).sum(axis=0) / (b * (b - 1))) if b > 1 else np.nan
            )
    replicate_x = np.array([rep_values[r] for r in reps["replicate_id"]]).reshape(
        len(reps), n_genes
    )
    return {"X": main, "se": se, "all_embryos": all_embryos, "replicates": replicate_x}


def _check_values(
    staged: dict[str, object], paths: dict[str, Path], assigned: dict[str, object]
) -> dict[str, dict]:
    files, nodes, reps = staged["files"], assigned["nodes"], assigned["replicates"]
    recomputed = {}
    for dataset in atlas2.DATASETS:
        own = nodes.loc[nodes["dataset"].eq(dataset)]
        own_reps = reps.loc[reps["node_id"].isin(set(own["node_id"]))]
        library = pd.DataFrame(
            [
                (obs_id, replicate_id)
                for (source, obs_id), (_, replicate_id) in assigned["place"].items()
                if source == dataset
            ],
            columns=["obs_id", "replicate_id"],
        )
        values = _recompute_values(paths[SOURCE_H5AD[dataset]], own, own_reps, library)
        node_file, rep_file = files[f"{dataset}_nodes.h5ad"], files[f"{dataset}_replicates.h5ad"]
        _check(
            _same(rep_file.X, values["replicates"]), "5.replicates", f"{dataset} replicate values"
        )
        for layer in ("X", "se", "all_embryos"):
            staged_values = node_file.X if layer == "X" else node_file.layers[layer]
            _check(_same(staged_values, values[layer]), f"5.{layer}", f"{dataset} node {layer}")
        values["genes"] = node_file.var_names.astype(str).tolist()
        recomputed[dataset] = values
    for dataset, name in CORRECTED.values():
        data = files[name]
        genes = data.var_names.astype(str).tolist()
        expected = _take(
            recomputed[dataset]["X"], recomputed[dataset]["genes"], genes, "5.corrected_x"
        )
        _check(_same(data.X, expected), "5.corrected_x", f"{name} X")
    return recomputed


def _check_corrected(
    staged: dict, rebuilt: dict, refits: dict, recomputed: dict, assigned: dict
) -> None:
    files, nodes = staged["files"], assigned["nodes"]
    for segment, (dataset, name) in CORRECTED.items():
        data = files[name]
        fit, fit_g = refits[segment]
        genes, main = rebuilt[segment]["genes"], data.var_names.astype(str).tolist()
        own = nodes.loc[nodes["dataset"].eq(dataset)].reset_index(drop=True)
        exact = own["n_exact_embryos"].to_numpy()
        status = np.where(
            ~own["stage"].isin(atlas2.SEGMENTS[segment]["fill_stages"]),
            "stage_out_of_range",
            np.where(exact == 0, "no_exact_embryo", "filled"),
        )
        _check(
            data.obs["fill_status"].astype(str).tolist() == status.tolist(),
            "3.fill_status",
            f"{name} fill_status differs from the stage and exact-embryo rule",
        )
        filled = status == "filled"
        b1, b1g, se_scaled = (data.layers[k] for k in ("b1", "b1g", "se_scaled"))
        for layer, values in (("b1", b1), ("b1g", b1g), ("se_scaled", se_scaled)):
            _check(
                bool(np.isnan(values[~filled]).all()),
                "3.empty",
                f"{name} {layer} not empty outside fill",
            )
        _check(
            bool(np.isfinite(b1[filled]).all() and np.isfinite(b1g[filled]).all()),
            "3.finite",
            f"{name} filled b1 or b1g is nonfinite",
        )
        two = filled & (exact >= 2)
        one = filled & (exact == 1)
        _check(
            bool(np.isfinite(se_scaled[two]).all()) and bool(np.isnan(se_scaled[one]).all()),
            "3.se_scaled",
            f"{name} se_scaled finiteness",
        )
        source_genes = recomputed[dataset]["genes"]
        x = _take(recomputed[dataset]["X"][filled], source_genes, main, "3.genes")
        se = _take(recomputed[dataset]["se"][filled], source_genes, main, "3.genes")
        m_s, gamma, ell = (
            _take(vector[None, :], genes, main, "3.genes")[0]
            for vector in (fit.m_s, fit.gamma_star, fit.ell_star)
        )
        scale = np.exp(ell)
        _check(_same(b1[filled], m_s + gamma + scale * (x - m_s)), "3.b1", f"{name} b1")
        groups = own.loc[filled, "b1g_group"].astype(str).to_numpy()
        shift = (
            np.vstack(
                [
                    _take(fit_g.group_star[g][None, :], genes, main, "3.genes")[0]
                    if g in fit_g.group_star
                    else np.zeros(len(main))
                    for g in groups
                ]
            )
            if filled.any()
            else np.empty((0, len(main)))
        )
        _check(_same(b1g[filled] - b1[filled], shift), "3.b1g", f"{name} b1g - b1")
        _check(_same(se_scaled[filled], scale * se), "3.se_scaled", f"{name} se_scaled")


def _check_distance(staged: dict, rebuilt: dict, refits: dict, recomputed: dict) -> None:
    for segment, (dataset, name) in CORRECTED.items():
        data = staged["files"][name]
        genes, main = rebuilt[segment]["genes"], data.var_names.astype(str).tolist()
        window = _take(rebuilt[segment]["x"], genes, main, "4.genes")
        low, high = window.min(axis=0), window.max(axis=0)
        s_s = _take(refits[segment][0].s_s[None, :], genes, main, "4.genes")[0]
        x = _take(recomputed[dataset]["X"], recomputed[dataset]["genes"], main, "4.genes")
        d = data.layers["d"]
        _check(
            np.array_equal(np.isnan(d), np.isnan(x)),
            "4.nan",
            f"{name} d is NaN off the main values",
        )
        inside = (x - low > ABS_TOL) & (high - x > ABS_TOL)
        outside = (low - x > ABS_TOL) | (x - high > ABS_TOL)
        near = np.isfinite(x) & ~inside & ~outside
        _check(bool(np.all(d[inside] == 0.0)), "4.inside", f"{name} d inside the range is not 0")
        formula = (x - np.clip(x, low, high)) / (s_s + SCALE_EPS)
        _check(
            bool(np.all(np.abs(d[outside] - formula[outside]) <= ABS_TOL)),
            "4.outside",
            f"{name} d outside",
        )
        band = np.abs(d * (s_s + SCALE_EPS))
        _check(bool(np.all(band[near] <= ABS_TOL)), "4.boundary", f"{name} d at a bound")


def _check_late(
    staged: dict, frames: dict, rebuilt: dict, refits: dict, pointer: dict, parameters: dict,
    expected: dict,
) -> None:  # fmt: skip
    late = frames["late_gene_rules"]
    routes = staged["tables"]["gene_routes.tsv"]
    _check(len(late) == expected.get("late_rows"), "10.rows", f"{len(late)} late-gene rows")
    route_of = dict(zip(routes["wbgene"], routes["route_tc"], strict=True))
    strata = dict(zip(late["wbgene"], late["stratum"], strict=True))
    ruled = {gene for gene, route in route_of.items() if route in LATE_ROUTES.values()}
    _check(
        all(route_of.get(gene) == STRATUM_ROUTE.get(stratum) for gene, stratum in strata.items())
        and ruled <= set(strata),
        "10.routes",
        "late strata differ from route_tc",
    )
    result = atlas2.late_rules_check(
        late, refits["cl"][0], refits["tc"][0], rebuilt["cl"], rebuilt["tc"], frames["gene_groups"]
    )
    diagnostic = staged["tables"]["late_rules_diagnostic.tsv"]
    summary = staged["tables"]["map_summary.tsv"]
    row = summary.loc[summary["method"].eq("late_rules_phase1a")]
    counts = Counter(late["stratum"])
    _check(len(row) == 1, "10.summary", "no late-gene summary row")
    row = row.iloc[0]
    for name, value in (
        *pointer.items(),
        ("n_bracket", str(counts["late_tc"])),
        ("n_borrowed", str(counts["borrowed"])),
        ("n_excluded", str(counts["outside_tc_universe"])),
        ("applied", "false"),
        ("check10_passed", "true"),
        ("note", LATE_NOTE),
        ("segment", "tc"),
    ):
        _check(row[name] == value, "10.summary", f"late-gene summary {name}: {row[name]}")
    _check(
        parameters.get("late_gene_pointer") == pointer,
        "10.run_record",
        "run-record late-gene pointer",
    )
    _check(
        list(diagnostic.columns) == ["n_overlap_genes", "max_abs_m_s_difference"]
        and len(diagnostic) == 1
        and diagnostic["n_overlap_genes"].iloc[0]
        == str(expected.get("late_overlap_genes"))
        == str(result["n_overlap_genes"])
        and np.isfinite(maximum := _number(diagnostic["max_abs_m_s_difference"].iloc[0]))
        and bool(
            atlas2.within_file_tolerance(
                maximum,
                result["max_abs_m_s_difference"],
            )
        ),
        "10.diagnostic",
        "late_rules_diagnostic.tsv",
    )


def run_step2(
    paths: dict[str, Path],
    output_dir: Path,
    runs_dir: Path,
    expected_sha256: dict[str, str],
    expected_counts: dict[str, object],
) -> Path:
    """Build, check and publish atlas v1 step 2 with a run record.

    Parameters
    ----------
    paths : dict of Path
        The inputs of spec r5 §4, keyed as ``INPUT_FILES``.
    output_dir, runs_dir : Path
        The output folder and the run-record folder.
    expected_sha256 : dict of str
        Pinned full hashes, keyed as ``paths``.
    expected_counts : dict
        The counts of check 1 and the dry-run numbers.

    Returns
    -------
    Path
        The run record.

    Raises
    ------
    DataContractError
        If an input, a destination or any staged-output check breaks the contract.

    Notes
    -----
    Atlas v1 step 2 spec r5 §§4, 5 and 8. Nothing is published unless every check passes.
    """
    stage = output_dir.with_name(output_dir.name + ".partial")
    if output_dir.exists():
        raise DataContractError(f"output folder exists: {output_dir}")
    if stage.exists():
        raise DataContractError(f"stage folder exists: {stage}")
    hashes = _hash_inputs(paths, expected_sha256)
    pointer = _check_records(paths, hashes)
    parameters = {
        "cl_fill_stages": list(atlas2.CL_FILL_STAGES),
        "tc_fill_stages": list(atlas2.TC_FILL_STAGES),
        "tier_a_min_embryos": atlas2.TIER_A_MIN_EMBRYOS,
        "max_own_nodes": atlas2.MAX_OWN_NODES,
        "max_own_replicates": atlas2.MAX_OWN_REPLICATES,
        "cp_scale": CP_SCALE,
        "scale_eps": SCALE_EPS,
        "file_tolerance": atlas2.FILE_TOLERANCE,
        "shrink_tolerance": atlas2.SHRINK_TOLERANCE,
        "late_gene_pointer": pointer,
        "cole_source": COLE_SOURCE,
    }
    run = start_run(SCRIPT, parameters)
    for key in INPUT_FILES:
        run.add_input(paths[key], sha256=hashes[key])
    frames = _read_inputs(paths)
    built = _build(frames, paths, hashes, pointer)
    rebuilt = {segment: _rebuild_inputs(frames, segment) for segment in atlas2.SEGMENTS}
    refits = {segment: _refit(rebuilt[segment]) for segment in atlas2.SEGMENTS}
    diagnostic = atlas2.late_rules_check(
        frames["late_gene_rules"],
        refits["cl"][0],
        refits["tc"][0],
        rebuilt["cl"],
        rebuilt["tc"],
        frames["gene_groups"],
    )
    _write_stage(stage, built, frames, paths, hashes, expected_counts)
    write_tsv(pd.DataFrame([diagnostic]), stage / "late_rules_diagnostic.tsv")
    staged = _read_stage(stage)
    _check_counts(staged, frames, expected_counts)
    assigned = _check_assignment(staged, frames)
    _check_metadata(staged, frames, paths, hashes)
    _check_relations(staged, frames)
    _check_fit_genes(frames, rebuilt, expected_counts)
    _check_maps(staged, frames, rebuilt, refits)
    recomputed = _check_values(staged, paths, assigned)
    _check_corrected(staged, rebuilt, refits, recomputed, assigned)
    _check_distance(staged, rebuilt, refits, recomputed)
    _check_late(staged, frames, rebuilt, refits, pointer, run.parameters, expected_counts)
    staged_hashes = {name: sha256_file(stage / name) for name in OUTPUT_FILES}
    os.rename(stage, output_dir)
    for name, digest in staged_hashes.items():
        run.add_output(output_dir / name, sha256=digest)
    return run.finish(runs_dir)


if __name__ == "__main__":
    run_step2(**production_arguments())
