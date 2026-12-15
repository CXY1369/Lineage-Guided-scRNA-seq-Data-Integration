"""Test the Phase 1 D7 endpoint, hold-outs, intervals, and auxiliary rules."""

from __future__ import annotations

import ast
import warnings
from itertools import pairwise, product
from pathlib import Path
from types import SimpleNamespace

import anndata
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from lgi import anchors as anchor_module
from lgi import pseudobulk
from lgi.b1 import SCALE_EPS, bracket_offset, fit_b1, predict_b1
from lgi.census import bracket_table
from lgi.endpoint import (
    LAMBDA_24,
    V9_MAX,
    BootstrapDiscard,
    _bootstrap_resample_status,
    _clade_from_cells,
    _r0_lattice,
    category,
    decision_cell,
    e2prime,
    e2prime_category,
    folds,
    hab_position,
    hierarchical_bootstrap,
    hierarchical_bootstrap_vector,
    interpolate_24,
    jackknife,
    phase3_choice,
    r0_inverse,
    r_raw,
    v6_alignment,
    v6_positions,
    v9,
    v_weights,
)
from lgi.errors import DataContractError
from lgi.powersim import (
    PREREG_SEED,
    SimulationResult,
    _delete_replicate,
    _run_dataset,
    _score_method,
    _score_method_terms,
)
from scripts.phase1_d7 import (
    _ab_label_wbgenes,
    _bootstrap_index_table,
    _bootstrap_summary,
    _borrowing_check,
    _borrowing_genes,
    _bracket_rows,
    _decision_availability,
    _descriptive_rows,
    _e2prime_phase1,
    _e2prime_states,
    _fold_terms,
    _hab_gene_lists,
    _hab_phase1,
    _late_gene_maps,
    _late_gene_rules,
    _loao_terms,
    _lobo_refit,
    _lobo_refit_draws,
    _observed_segment,
    _phase1_contrasts,
    _rebuild_lobo_eligibility,
    _score_segment,
    _sensitivity_tier_rows,
    _silent_share_rows,
    _strata_rows,
    _terms_r_tilde,
    _v6_rows,
    _v9_phase1,
    run,
)


def _phase1_fixture_root(root: Path) -> Path:
    """Build the small layout-faithful root used by every Phase 1 driver test."""
    expr = root / "expr0c2"
    census = root / "census0c1"
    prereg = root / "prereg0d1"
    anchors_dir = root / "anchors"
    timing_dir = root / "timing"
    ontology_dir = root / "ontology"
    h5ad_dir = root / "h5ad"
    for directory in (expr, census, prereg, anchors_dir, timing_dir, ontology_dir, h5ad_dir):
        directory.mkdir(parents=True, exist_ok=True)

    genes = ["g1", "g2", "late"]
    # S-V6: genes with zero counts everywhere, as in the real files. "out" is outside
    # the tc universe and "notcl" outside the cl universe, so gene_groups.tsv carries the
    # real empty cells (late_tc and the max_mean columns) without changing any value.
    # The last three are the AB-label genes, which the driver looks up by public name.
    ab_label_genes = {
        "WBGene00001966": "hlh-27",
        "WBGene00004334": "ref-1",
        "WBGene00006557": "tbx-38",
    }
    zero_genes = ["out", "notcl", *ab_label_genes]
    tc_expressed = ["g1", "g2"]
    cl_cells = ["ABal|ABar", "ABala|ABalp|ABara|ABarp", "C", "E", "MS"]
    cl_unit_ids = {
        "ABal|ABar": "U0002",
        "ABala|ABalp|ABara|ABarp": "U0001",
        "C": "U0003",
        "E": "U0004",
        "MS": "U0006",
    }
    tc_units = [
        ("U0097", "P0", "1-cell", "1"),
        ("U0022", "ABal|ABar", "2-cell", "2"),
        ("U0060", "C", "4-cell", "4"),
        ("U0071", "E", "8-cell", "8"),
        ("U0079", "MS", "8-cell", "8"),
    ]

    anchor_rows: list[dict[str, object]] = []
    for cell in cl_cells:
        anchor_rows.append(
            {
                "segment": "cl",
                "unit_id": cl_unit_ids[cell],
                "stage_a": "15",
                "stage_b": "",
                "status_0c1": "primary",
                "status_0c2": "primary",
                "in_gene_windows": True,
                "in_tc_primary": False,
                "in_cl_candidate": True,
                "in_cl_with_sensitivity": True,
                "same_partition": "false",
            }
        )
    for unit_id, _cell, stage_a, stage_b in tc_units:
        anchor_rows.append(
            {
                "segment": "tc",
                "unit_id": unit_id,
                "stage_a": stage_a,
                "stage_b": stage_b,
                "status_0c1": "primary",
                "status_0c2": "primary",
                "in_gene_windows": True,
                "in_tc_primary": True,
                "in_cl_candidate": False,
                "in_cl_with_sensitivity": False,
                "same_partition": "",
            }
        )
    pd.DataFrame(anchor_rows).to_csv(expr / "anchor_sets.tsv", sep="\t", index=False)

    gene_rows = []
    for gene in genes:
        late = gene == "late"
        gene_rows.append(
            {
                "wbgene": gene,
                "public_name": gene,
                # A real late_tc gene is in the tc universe but not tc-expressed.
                "in_tc": True,
                "in_cl": True,
                "max_mean_tintori_tc": "0.1" if late else "1",
                "max_mean_cole_tc": "0.1" if late else "1",
                "max_mean_cole_cl": "1",
                "max_mean_large_cl": "1",
                "expressed_tc": not late,
                "expressed_cl": True,
                "hash_u": 0.0,
                "evaluation": True,
                "eval_reason": "held_out",
                "group_tc": "estimation" if not late else "not_expressed",
                "group_cl": "estimation",
                "no_tc_primary_anchor": late,
                "late_tc": "true" if late else "false",
            }
        )
    for gene, in_tc in (("out", False), ("notcl", True)):
        gene_rows.append(
            {
                "wbgene": gene,
                "public_name": "",
                "in_tc": in_tc,
                "in_cl": not in_tc,
                "max_mean_tintori_tc": "0" if in_tc else "",
                "max_mean_cole_tc": "0" if in_tc else "",
                "max_mean_cole_cl": "" if in_tc else "0",
                "max_mean_large_cl": "" if in_tc else "0",
                "expressed_tc": False,
                "expressed_cl": False,
                "hash_u": 0.5,
                "evaluation": False,
                "eval_reason": "",
                "group_tc": "not_expressed" if in_tc else "not_in_universe",
                "group_cl": "not_in_universe" if in_tc else "not_expressed",
                "no_tc_primary_anchor": True,
                "late_tc": "false" if in_tc else "",
            }
        )
    for gene, name in ab_label_genes.items():
        gene_rows.append(
            {
                "wbgene": gene,
                "public_name": name,
                "in_tc": True,
                "in_cl": True,
                "max_mean_tintori_tc": "0",
                "max_mean_cole_tc": "0",
                "max_mean_cole_cl": "0",
                "max_mean_large_cl": "0",
                "expressed_tc": False,
                "expressed_cl": False,
                "hash_u": 0.5,
                "evaluation": False,
                "eval_reason": "",
                "group_tc": "not_expressed",
                "group_cl": "not_expressed",
                "no_tc_primary_anchor": True,
                "late_tc": "false",
            }
        )
    pd.DataFrame(gene_rows).to_csv(expr / "gene_groups.tsv", sep="\t", index=False)

    ceiling_rows = []
    for segment, dataset, anchor_set, selected_genes in (
        ("cl", "cole", "candidate", genes),
        ("cl", "large", "candidate", genes),
        ("cl", "cole", "with_sensitivity", genes),
        ("cl", "large", "with_sensitivity", genes),
        ("tc", "tintori", "primary", genes[:2]),
        ("tc", "cole", "primary", genes[:2]),
    ):
        for gene in selected_genes:
            ceiling_rows.append(
                {
                    "segment": segment,
                    "dataset": dataset,
                    "anchor_set": anchor_set,
                    "wbgene": gene,
                    "sigma": 0.2 if anchor_set == "with_sensitivity" else 0.1,
                    "n_windows": 5,
                    "n_replicates": 2,
                    "sigma_on": "",
                    "n_windows_on": 0,
                    "n_replicates_on": 0,
                }
            )
    pd.DataFrame(ceiling_rows).to_csv(expr / "noise_ceiling.tsv", sep="\t", index=False)

    def unitwin_row(
        unit_id: str,
        cells: str,
        stage_a: str,
        stage_b: str,
        layer: str = "primary",
        complete_a: str = "",
        complete_b: str = "",
    ) -> dict[str, object]:
        return {
            "unit_id": unit_id,
            "cells": cells,
            "n_cells": 1,
            "labels_a": cells,
            "labels_b": cells,
            "n_obs_a": 2,
            "n_obs_b": 2,
            "p1_union_equal": True,
            "p1_reason": "",
            "p2_disjoint_a": True,
            "p2_disjoint_b": True,
            "p3_complete_embryos_a": complete_a,
            "p3_complete_embryos_b": complete_b,
            "p3_n_complete_a": len([v for v in complete_a.split(";") if v]),
            "p3_n_complete_b": len([v for v in complete_b.split(";") if v]),
            "has_cross_lineage": False,
            "n_batches_large": 2,
            "large_time_min": 50.0,
            "large_time_max": 50.0,
            "stages_a": stage_a,
            "stages_b": stage_b,
            "c4_pass_a": True,
            "c4_reason_a": "",
            "n_eligible_a": 30,
            "n_batches_a": 2,
            "class_a": "singleton",
            "separating_datasets_a": "",
            "separating_stages_a": "",
            "large_label_counts_a": f"{cells}:30",
            "status_a": "primary",
            "c4_pass_b": True,
            "c4_reason_b": "",
            "n_eligible_b": 30,
            "n_batches_b": 2,
            "class_b": "singleton",
            "separating_datasets_b": "",
            "separating_stages_b": "",
            "large_label_counts_b": f"{cells}:30",
            "status_b": "primary",
            "n_obs_large": 30,
            "n_removed_b": 0,
            "c4_pass": True,
            "c4_reason": "",
            "status": layer,
            "stage_a": stage_a,
            "stage_b": stage_b,
            "layer": layer,
            "n_atomic_a": 1,
            "n_atomic_b": 1,
        }

    # S-V6: Cole embryo labels are numeric strings, as in the real files, where pandas
    # reads them as floats. Both the decimal ("13.2") and the integer-like ("23") form occur.
    cole_label = {
        **{
            f"cl_{cell}_{r}": f"{31 + i}.{r + 1}"
            for i, cell in enumerate(cl_cells)
            for r in range(2)
        },
        **{f"br_ABal_15_{r}": f"11.{r + 1}" for r in range(2)},
        **{f"br_ABar_15_{r}": f"12.{r + 1}" for r in range(2)},
        **{f"br_ABal_28_{r}": label for r, label in enumerate(("21", "22"))},
        **{f"br_ABar_28_{r}": label for r, label in enumerate(("26", "29"))},
        **{
            f"tc_{cell}_{r}": label
            for cell, labels in (
                ("P0", ("1.1", "1.2")),
                ("ABal|ABar", ("2.1", "2.3")),
                ("C", ("4.1", "4.2")),
                ("E", ("8.3", "8.4")),
                ("MS", ("10.1", "10")),
            )
            for r, label in enumerate(labels)
        },
        **{f"ea_15_{r}": label for r, label in enumerate(("13.2", "14.2", "17.2"))},
        **{f"ea_28_{r}": label for r, label in enumerate(("23", "24.1", "25", "27"))},
    }
    cole_specs: list[tuple[str, str, str, str]] = []
    for cell in cl_cells:
        for replicate in range(2):
            name = f"cl_{cell}_{replicate}"
            cole_specs.append((name, cell, "15", cole_label[name]))
    for cell in ("ABal", "ABar"):
        for stage in ("15", "28"):
            for replicate in range(2):
                name = f"br_{cell}_{stage}_{replicate}"
                cole_specs.append((name, cell, stage, cole_label[name]))
    for _unit_id, cell, _stage_a, stage_b in tc_units:
        for replicate in range(2):
            name = f"tc_{cell}_{replicate}"
            cole_specs.append((name, cell, stage_b, cole_label[name]))
    for stage, count in (("15", 3), ("28", 4)):
        for replicate in range(count):
            name = f"ea_{stage}_{replicate}"
            cole_specs.append((name, "Ea", stage, cole_label[name]))

    tintori_specs: list[tuple[str, str, str, str]] = []
    for _unit_id, cell, stage_a, _stage_b in tc_units:
        for replicate in range(2):
            tintori_specs.append(
                (f"tc_t_{cell}_{replicate}", cell, stage_a, f"tc_t_{cell}_{replicate}")
            )
    for cell in ("Ea", "ABalx", "ABarx"):
        for replicate in range(4):
            tintori_specs.append(
                (f"br_t_{cell}_{replicate}", cell, "16-cell", f"br_t_{cell}_{replicate}")
            )
    tintori_specs.append(("p0_t_0", "P0", "1-cell", "p0_t_0"))

    large_specs: list[tuple[str, str, str, str]] = []
    for cell in cl_cells:
        for replicate in sorted(range(30), key=str):
            large_specs.append((f"large_{cell}_{replicate}", cell, "", f"b{replicate % 2 + 1}"))

    def categorical(values: list[object]) -> pd.Categorical:
        # An array, not a Series: a Series would align on its RangeIndex and give NaN.
        return pd.Categorical(values)

    def build_adata(dataset: str, specs: list[tuple[str, str, str, str]]) -> anndata.AnnData:
        rows: dict[str, list[object]] = {
            "dataset": [],
            "platform": [],
            "batch": [],
            "embryo_id": [],
            "stage_nominal": [],
            "label_raw": [],
            "label_set": [],
            "label_kind": [],
            "label_rule": [],
            "cells_per_library": [],
            "label_exact": [],
            "n_counts": [],
            "n_genes_detected": [],
            "qc_pass": [],
            "qc_reason": [],
        }
        if dataset == "cole":
            rows.update(
                {
                    "cole_sample_name": [],
                    "cole_s5_embryo_id": [],
                    "cole_s4_state_id": [],
                    "cole_n_transcripts_s5": [],
                    "cole_cells_collected_s1": [],
                    "cole_misalignment_ratio": [],
                }
            )
        elif dataset == "tintori":
            rows.update(
                {
                    "tintori_sample": [],
                    "tintori_st_id": [],
                    "tintori_replicate": [],
                    "tintori_estimated_pg_mrna": [],
                    "tintori_n_genes_detected_s1": [],
                    "tintori_n_worm_reads_s1": [],
                    "tintori_n_ercc_reads_s1": [],
                }
            )
        else:
            rows.update(
                {
                    "large_cell_type": [],
                    "large_lineage_broad": [],
                    "large_species": [],
                    "large_n_umi": [],
                    "large_barcode": [],
                    "large_packer_cell_type": [],
                    "large_packer_cell_subtype": [],
                    "large_packer_plot_cell_type": [],
                    "large_packer_lineage": [],
                    "large_smoothed_embryo_time": [],
                    "large_embryo_time_bin": [],
                    "large_germline_pseudotime": [],
                    "large_time_point": [],
                    "large_batch": [],
                    "large_genotype": [],
                    "large_filter": [],
                    "large_mt_frac": [],
                    "large_cel_lineage_broad": [],
                    "large_cbr_lineage_broad": [],
                    "large_cel_lineage_complete": [],
                    "large_cbr_lineage_complete": [],
                    "large_lineage_complete": [],
                    "large_time_valid": [],
                }
            )
        for index, (obs_id, cell, stage, replicate) in enumerate(specs):
            rows["dataset"].append(dataset)
            rows["platform"].append(dataset)
            rows["batch"].append(replicate if dataset == "large" else replicate)
            rows["embryo_id"].append(replicate)
            rows["stage_nominal"].append(stage)
            rows["label_raw"].append(cell)
            rows["label_set"].append(cell)
            rows["label_kind"].append("lineage")
            rows["label_rule"].append("fixture")
            rows["cells_per_library"].append(1)
            rows["label_exact"].append(True)
            rows["n_counts"].append(6)
            rows["n_genes_detected"].append(3)
            rows["qc_pass"].append(True)
            rows["qc_reason"].append("")
            if dataset == "cole":
                rows["cole_sample_name"].append(replicate)
                rows["cole_s5_embryo_id"].append(replicate)
                rows["cole_s4_state_id"].append(cell)
                rows["cole_n_transcripts_s5"].append(6)
                rows["cole_cells_collected_s1"].append(1)
                rows["cole_misalignment_ratio"].append(0.0)
            elif dataset == "tintori":
                rows["tintori_sample"].append(replicate)
                rows["tintori_st_id"].append(replicate)
                rows["tintori_replicate"].append(index)
                rows["tintori_estimated_pg_mrna"].append(1.0)
                rows["tintori_n_genes_detected_s1"].append(3)
                rows["tintori_n_worm_reads_s1"].append(6)
                rows["tintori_n_ercc_reads_s1"].append(0)
            else:
                rows["large_cell_type"].append(cell)
                rows["large_lineage_broad"].append(cell)
                rows["large_species"].append("elegans")
                rows["large_n_umi"].append(6)
                rows["large_barcode"].append(obs_id)
                rows["large_packer_cell_type"].append(cell)
                rows["large_packer_cell_subtype"].append(cell)
                rows["large_packer_plot_cell_type"].append(cell)
                rows["large_packer_lineage"].append(cell)
                rows["large_smoothed_embryo_time"].append(50.0)
                rows["large_embryo_time_bin"].append("50")
                rows["large_germline_pseudotime"].append(0.0)
                rows["large_time_point"].append("50")
                rows["large_batch"].append(replicate)
                rows["large_genotype"].append("N2")
                rows["large_filter"].append("pass")
                rows["large_mt_frac"].append(0.0)
                rows["large_cel_lineage_broad"].append(cell)
                rows["large_cbr_lineage_broad"].append(cell)
                rows["large_cel_lineage_complete"].append("yes")
                rows["large_cbr_lineage_complete"].append("yes")
                rows["large_lineage_complete"].append("yes")
                rows["large_time_valid"].append(True)
        obs = pd.DataFrame(rows, index=[spec[0] for spec in specs])
        for column in obs.columns:
            if pd.api.types.is_object_dtype(obs[column]) or pd.api.types.is_string_dtype(
                obs[column]
            ):
                obs[column] = categorical(obs[column].tolist())
        if dataset == "large":
            for column in ("cells_per_library", "n_counts", "n_genes_detected", "large_n_umi"):
                obs[column] = obs[column].astype("int64")
            for column in ("label_exact", "qc_pass", "large_time_valid"):
                obs[column] = obs[column].astype(bool)
            obs["large_smoothed_embryo_time"] = obs["large_smoothed_embryo_time"].astype(float)
            obs["large_germline_pseudotime"] = obs["large_germline_pseudotime"].astype(float)
            obs["large_mt_frac"] = obs["large_mt_frac"].astype(float)
        elif dataset == "cole":
            for column in (
                "cells_per_library",
                "n_counts",
                "n_genes_detected",
                "cole_n_transcripts_s5",
                "cole_cells_collected_s1",
            ):
                obs[column] = obs[column].astype("int64")
            for column in ("label_exact", "qc_pass"):
                obs[column] = obs[column].astype(bool)
            obs["cole_misalignment_ratio"] = obs["cole_misalignment_ratio"].astype(float)
        else:
            for column in (
                "cells_per_library",
                "n_counts",
                "n_genes_detected",
                "tintori_replicate",
                "tintori_n_genes_detected_s1",
                "tintori_n_worm_reads_s1",
                "tintori_n_ercc_reads_s1",
            ):
                obs[column] = obs[column].astype("int64")
            for column in ("label_exact", "qc_pass"):
                obs[column] = obs[column].astype(bool)
            obs["tintori_estimated_pg_mrna"] = obs["tintori_estimated_pg_mrna"].astype(float)
        var_columns = {
            "cole": ["ws290_name", "source_identifier", "biotype"],
            "tintori": ["ws290_name", "source_identifier", "biotype", "tintori_length"],
            "large": [
                "ws290_name",
                "source_identifier",
                "biotype",
                "large_elegans_gene_short_name",
            ],
        }[dataset]
        all_genes = [*genes, *zero_genes]
        var = pd.DataFrame(
            {column: categorical(all_genes) for column in var_columns}, index=all_genes
        )
        if dataset == "tintori":
            var["tintori_length"] = pd.Series([1] * len(all_genes), index=all_genes, dtype="int64")
        X = np.asarray(
            [
                [index + 1, index + 2, index + 3, *[0] * len(zero_genes)]
                for index in range(len(specs))
            ],
            dtype=np.int64,
        )
        return anndata.AnnData(X=X, obs=obs, var=var)

    cole_adata = build_adata("cole", cole_specs)
    tintori_adata = build_adata("tintori", tintori_specs)
    large_adata = build_adata("large", large_specs)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=pd.errors.Pandas4Warning)
        cole_adata.write_h5ad(h5ad_dir / "cole.h5ad")
        tintori_adata.write_h5ad(h5ad_dir / "tintori.h5ad")
        large_adata.write_h5ad(h5ad_dir / "large.h5ad")

    cole_obs = anchor_module.observations(cole_adata.obs.copy())
    tintori_obs = anchor_module.observations(tintori_adata.obs.copy())
    large_obs = anchor_module.observations(large_adata.obs.copy())
    cole_obs.to_csv(anchors_dir / "observations_cole.tsv", sep="\t", index=False)
    tintori_obs.to_csv(anchors_dir / "observations_tintori.tsv", sep="\t", index=False)
    large_obs.to_csv(anchors_dir / "observations_large.tsv", sep="\t", index=False)

    lineage_cells = sorted(
        {
            cell
            for value in set(cole_obs.label_set)
            | set(tintori_obs.label_set)
            | set(large_obs.label_set)
            for cell in str(value).split("|")
        }
    )
    # S-V6: as in the real file, P0 has no birth time and no clade generation, and a
    # terminal cell (here one no observation uses) has no division time.
    terminal = "ABalaaaalal"
    sulston_names = [*lineage_cells, terminal]
    pd.DataFrame(
        {
            "name": sulston_names,
            "parent": [""] * len(sulston_names),
            "birth_time": ["" if name == "P0" else "0" for name in sulston_names],
            "division_time": ["" if name == terminal else "100" for name in sulston_names],
            "clade": sulston_names,
            "generation_within_clade": ["" if name == "P0" else "0" for name in sulston_names],
            "annotation_name": sulston_names,
            "dies": [False] * len(sulston_names),
            "n_children": [0] * len(sulston_names),
        }
    ).to_csv(ontology_dir / "sulston_cells.tsv", sep="\t", index=False)
    spread_rows = [
        {
            "cell": cell,
            "event": event,
            "s6_time": 0,
            "n_embryos": 1,
            "median_residual": 0.0,
            "max_abs_dev": 0.0,
            "spread": 1.0,
            "source": "fixture",
        }
        for cell in lineage_cells
        for event in ("birth", "division")
    ]
    # The terminal cell's rows come from the global fallback, with no residuals (real file).
    spread_rows.extend(
        {
            "cell": terminal,
            "event": event,
            "s6_time": 0,
            "n_embryos": 0,
            "median_residual": "",
            "max_abs_dev": "",
            "spread": 1.0,
            "source": "global",
        }
        for event in ("birth", "division")
    )
    pd.DataFrame(spread_rows).to_csv(timing_dir / "cshaper_spread.tsv", sep="\t", index=False)

    def open_phase(row: object, rule: str) -> bool:
        return row.label_set == "P0" or rule == "large_lifespan"

    def interval_rows(obs: pd.DataFrame, rule: str) -> pd.DataFrame:
        rows = []
        for row in obs.itertuples(index=False):
            rows.append(
                {
                    "dataset": row.dataset,
                    "obs_id": row.obs_id,
                    "embryo_id": row.embryo_id,
                    "batch": row.batch,
                    "stage_nominal": row.stage_nominal,
                    "large_time": row.large_time,
                    "cell": row.label_set,
                    "life_lo": 0.0,
                    "life_hi": 100.0,
                    "time_lo": 0.0,
                    "time_hi": 100.0,
                    "empty": False,
                    # Empty where the life interval is open, as in the real files.
                    "phase_lo": "" if open_phase(row, rule) else 0.0,
                    "phase_hi": "" if open_phase(row, rule) else 1.0,
                    "rule": rule,
                    "reason": "",
                }
            )
        return pd.DataFrame(rows)

    cole_intervals = interval_rows(cole_obs, "stage_window")
    large_intervals = interval_rows(large_obs, "large_lifespan")
    tintori_intervals = interval_rows(tintori_obs, "stage_window")
    cole_intervals.to_csv(timing_dir / "intervals_cole.tsv", sep="\t", index=False)
    large_intervals.to_csv(timing_dir / "intervals_large_a.tsv", sep="\t", index=False)
    large_intervals.assign(rule="large_band").to_csv(
        timing_dir / "intervals_large_b.tsv", sep="\t", index=False
    )
    tintori_intervals.to_csv(timing_dir / "intervals_tintori.tsv", sep="\t", index=False)

    cl_unitwin = []
    for cell in cl_cells:
        unit_id = cl_unit_ids[cell]
        complete = ";".join(cole_label[f"cl_{cell}_{index}"] for index in range(2))
        cl_unitwin.append(unitwin_row(unit_id, cell, "15", "", complete_a=complete))
    cl_unitwin.append(
        unitwin_row(
            cl_unit_ids["ABal|ABar"],
            "ABal|ABar",
            "28",
            "",
            complete_a=f"{cole_label['br_ABal_28_0']};{cole_label['br_ABar_28_0']}",
        )
    )
    pd.DataFrame(cl_unitwin).to_csv(census / "unitwin_cole_large.tsv", sep="\t", index=False)

    tc_unitwin_columns = [
        "unit_id",
        "cells",
        "n_cells",
        "labels_a",
        "labels_b",
        "n_obs_a",
        "n_obs_b",
        "p1_union_equal",
        "p1_reason",
        "p2_disjoint_a",
        "p2_disjoint_b",
        "p3_complete_embryos_a",
        "p3_complete_embryos_b",
        "p3_n_complete_a",
        "p3_n_complete_b",
        "has_cross_lineage",
        "n_batches_large",
        "large_time_min",
        "large_time_max",
        "stages_a",
        "stages_b",
        "c4_pass",
        "c4_reason",
        "member_weights_a",
        "member_weights_b",
        "status",
        "stage_a",
        "stage_b",
        "layer",
        "n_atomic_a",
        "n_atomic_b",
    ]

    def tc_unitwin_frame(rows: list[dict[str, object]]) -> pd.DataFrame:
        frame = pd.DataFrame(rows)
        frame["n_batches_large"] = -1
        frame["large_time_min"] = ""
        frame["large_time_max"] = ""
        frame["member_weights_a"] = "equal"
        frame["member_weights_b"] = "equal"
        return frame[tc_unitwin_columns]

    tc_unitwin = []
    for unit_id, cell, stage_a, stage_b in tc_units:
        complete_a = ";".join(f"tc_t_{cell}_{index}" for index in range(2))
        complete_b = ";".join(cole_label[f"tc_{cell}_{index}"] for index in range(2))
        tc_unitwin.append(
            unitwin_row(unit_id, cell, stage_a, stage_b, "primary", complete_a, complete_b)
        )
    tc_unitwin.extend(
        [
            unitwin_row(
                "U0073",
                "Ea",
                "16-cell",
                "15",
                "bracket",
                ";".join(f"br_t_Ea_{i}" for i in range(4)),
                ";".join(cole_label[f"ea_15_{i}"] for i in range(3)),
            ),
            unitwin_row(
                "U0073",
                "Ea",
                "16-cell",
                "28",
                "bracket",
                ";".join(f"br_t_Ea_{i}" for i in range(4)),
                ";".join(cole_label[f"ea_28_{i}"] for i in range(4)),
            ),
            unitwin_row(
                "U0008",
                "ABalx",
                "16-cell",
                "15",
                "bracket",
                ";".join(f"br_t_ABalx_{i}" for i in range(4)),
                "",
            ),
            unitwin_row(
                "U0028",
                "ABarx",
                "16-cell",
                "15",
                "bracket",
                ";".join(f"br_t_ABarx_{i}" for i in range(4)),
                "",
            ),
        ]
    )
    tc_unitwin_frame(tc_unitwin).to_csv(census / "unitwin_tintori_cole.tsv", sep="\t", index=False)

    bracket_rows = []
    for label, cell in (("ABalx", "ABal"), ("ABarx", "ABar")):
        for index in range(4):
            bracket_rows.append(
                {
                    "cell": f"{label}{index}",
                    "tintori_label": label,
                    "earlier": cell,
                    "later": cell,
                    "n_cover_cole15": 2,
                    "n_complete_cole15": 2,
                    "n_cover_cole28": 2,
                    "n_complete_cole28": 2,
                    "same_cell_all_three": False,
                    "interpolation_check_unit": False,
                }
            )
    bracket_rows.append(
        {
            "cell": "Ea",
            "tintori_label": "Ea",
            "earlier": "Ea",
            "later": "Ea",
            "n_cover_cole15": 3,
            "n_complete_cole15": 3,
            "n_cover_cole28": 4,
            "n_complete_cole28": 4,
            "same_cell_all_three": True,
            "interpolation_check_unit": True,
        }
    )
    pd.DataFrame(bracket_rows).to_csv(census / "tintori_bracket.tsv", sep="\t", index=False)

    def pseudobulk_table(
        adata: anndata.AnnData,
        obs: pd.DataFrame,
        rows: list[dict[str, object]],
        side: str,
        eligibility: pd.DataFrame | None = None,
        table_genes: list[str] = genes,
    ) -> pd.DataFrame:
        positions = adata.var_names.get_indexer(table_genes)
        records = []
        for row in rows:
            metadata, values = pseudobulk.replicate_pseudobulks(
                row, side, obs, adata, eligibility=eligibility
            )
            for index, meta in metadata.iterrows():
                record = {
                    "unit_id": row["unit_id"],
                    "stage_a": row["stage_a"],
                    "stage_b": row["stage_b"],
                    "replicate": str(meta["replicate"]).replace("|", "_"),
                }
                record.update(dict(zip(table_genes, values[index, positions], strict=True)))
                records.append(record)
        return pd.DataFrame(
            records, columns=["unit_id", "stage_a", "stage_b", "replicate", *table_genes]
        )

    cl_rows_for_pseudobulk = [row for row in cl_unitwin if str(row["stage_a"]) == "15"]
    cl_eligibility = pd.DataFrame(
        {
            "unit_id": large_obs["label_set"].map(cl_unit_ids).tolist(),
            "stage_a": ["15"] * (len(cl_cells) * 30),
            "obs_id": large_obs["obs_id"].tolist(),
            "eligible_b": [True] * len(large_obs),
        }
    )
    pseudobulk_table(cole_adata, cole_obs, cl_rows_for_pseudobulk, "a").to_csv(
        expr / "pseudobulk_cl_cole.tsv", sep="\t", index=False
    )
    pseudobulk_table(large_adata, large_obs, cl_rows_for_pseudobulk, "b", cl_eligibility).to_csv(
        expr / "pseudobulk_cl_large.tsv", sep="\t", index=False
    )
    # For the P36 hand calculation, make the cl source and target expression values
    # identical while retaining the target's b1/b2 replicate labels and all frozen
    # layout columns.  The LOBO refits still use the Large AnnData path above.
    key_types = {"replicate": str, "stage_a": str, "stage_b": str}
    cl_source = pd.read_csv(
        expr / "pseudobulk_cl_cole.tsv", sep="\t", keep_default_na=False, dtype=key_types
    )
    cl_target = pd.read_csv(
        expr / "pseudobulk_cl_large.tsv", sep="\t", keep_default_na=False, dtype=key_types
    )
    for unit_id in cl_source["unit_id"].astype(str).unique():
        source_rows = cl_source.loc[cl_source["unit_id"].astype(str).eq(unit_id), genes]
        target_mask = cl_target["unit_id"].astype(str).eq(unit_id)
        cl_target.loc[target_mask, genes] = source_rows.to_numpy()
    cl_target.to_csv(expr / "pseudobulk_cl_large.tsv", sep="\t", index=False)
    tc_rows_for_pseudobulk = [row for row in tc_unitwin if row["layer"] == "primary"]
    pseudobulk_table(
        tintori_adata, tintori_obs, tc_rows_for_pseudobulk, "a", table_genes=tc_expressed
    ).to_csv(expr / "pseudobulk_tc_tintori.tsv", sep="\t", index=False)
    pseudobulk_table(
        cole_adata, cole_obs, tc_rows_for_pseudobulk, "b", table_genes=tc_expressed
    ).to_csv(expr / "pseudobulk_tc_cole.tsv", sep="\t", index=False)

    r0_rows = []
    for method in ("B0", "B1", "B1g"):
        for segment, anchor_set in (("cl", "candidate"), ("tc", "primary")):
            schemes = (
                ("LOAO", "LOCO", "LOBO", "stage") if segment == "cl" else ("LOAO", "LOCO", "stage")
            )
            for scheme in schemes:
                for tau, kappa, ell0 in product((0.0, 1.0), (0.0, 1.0), (-1.0, 1.0)):
                    r0_rows.append(
                        {
                            "method": method,
                            "segment": segment,
                            "scheme": scheme,
                            "anchor_set": anchor_set,
                            "tau_sim": tau,
                            "kappa_sim": kappa,
                            "ell0": ell0,
                            # cl/LOBO uses R0 = 2 so that R̃ = R_raw / R0 is visible.
                            "r0": 2.0 if (segment, scheme) == ("cl", "LOBO") else 1.0,
                            "r0_se": 0.0,
                            "tau_hat_mean": 0.0,
                            "tau_hat_sd": 1.0,
                            "kappa_hat_mean": 0.0,
                            "kappa_hat_sd": 1.0,
                            "ell_hat_mean": 0.0,
                            "ell_hat_sd": 1.0,
                        }
                    )
    for tau, kappa, ell0 in product((0.0, 1.0), (0.0, 1.0), (-1.0, 1.0)):
        r0_rows.append(
            {
                **r0_rows[0],
                "method": "B1",
                "segment": "cl",
                "scheme": "LOAO",
                "anchor_set": "with_sensitivity",
                "tau_sim": tau,
                "kappa_sim": kappa,
                "ell0": ell0,
                "r0": 4.0,
            }
        )
    pd.DataFrame(r0_rows).to_csv(prereg / "r0.tsv", sep="\t", index=False)
    availability_rows = []
    for segment in ("cl", "tc"):
        for tau, kappa, ell0 in product((0.0, 1.0), (0.0, 1.0), (-1, 1)):
            availability_rows.append(
                {
                    "segment": segment,
                    "tau": tau,
                    "kappa": kappa,
                    "ell0": ell0,
                    "sufficient": segment == "cl",
                    "adverse_valid": True,
                    "power_lower": 1.0,
                    "validity_upper": 0.0 if segment == "cl" else 0.06,
                    "adverse_upper": 0.0,
                    "power_min": 0.8,
                    "validity_max": 0.05,
                    "d2_q99": 1.0,
                }
            )
    pd.DataFrame(availability_rows).to_csv(prereg / "availability.tsv", sep="\t", index=False)
    # E2-prime's null mean differs from every r0.tsv row, so a driver that normalizes
    # E2-prime by r0.tsv gives another R-tilde.
    pd.DataFrame({"segment": ["tc"], "r0": [4.0], "r0_se": [0.0]}).to_csv(
        prereg / "e2prime_r0.tsv", sep="\t", index=False
    )
    return root


def test_observed_segment_loads_cells_and_resolves_repeated_unit_ids_by_stage(
    tmp_path: Path,
) -> None:
    """FR5-1.2/F1: cells come from unit-windows and the full key disambiguates repeats."""
    root = _phase1_fixture_root(tmp_path)
    config = _observed_segment(root, "cl")
    anchors = config["design"]["anchors"].set_index("unit_id")
    assert anchors.loc["U0001", "cells"] == "ABala|ABalp|ABara|ABarp"
    assert anchors.loc["U0001", "clade"] == "ABal|ABar"
    assert anchors.loc["U0002", "cells"] == "ABal|ABar"
    assert anchors.loc["U0002", "clade"] == "ABal|ABar"

    tc = _observed_segment(root, "tc")["design"]["anchors"].set_index("unit_id")
    assert tc.loc["U0022", "cells"] == "ABal|ABar"
    assert tc.loc["U0022", "clade"] == "ABal|ABar"


def test_observed_segment_keys_pseudobulk_rows_on_the_full_window(tmp_path: Path) -> None:
    """S-V6: a primary unit repeated at a non-anchor stage contributes only its anchor rows.

    In the real tc tables U0073 and U0076 repeat across stage_b; neither is a primary
    anchor. Here primary unit U0071 (E, 8-cell/8) gets extra rows at 16-cell/15 with
    values of 100, and the loader must ignore them.
    """
    root = _phase1_fixture_root(tmp_path)
    before = _observed_segment(root, "tc")
    for name in ("pseudobulk_tc_tintori.tsv", "pseudobulk_tc_cole.tsv"):
        path = root / "expr0c2" / name
        table = pd.read_csv(path, sep="\t", keep_default_na=False, dtype=str)
        extra = table.loc[table["unit_id"].eq("U0071")].copy()
        extra["stage_a"] = "16-cell"
        extra["stage_b"] = "15"
        extra["replicate"] = extra["replicate"] + "_other"
        extra[["g1", "g2"]] = "100"
        pd.concat([table, extra], ignore_index=True).to_csv(path, sep="\t", index=False)
    after = _observed_segment(root, "tc")
    np.testing.assert_array_equal(after["draw"].source_means, before["draw"].source_means)
    np.testing.assert_array_equal(after["draw"].target_means, before["draw"].target_means)
    assert after["design"]["source_replicates"] == before["design"]["source_replicates"]
    assert after["design"]["target_replicates"] == before["design"]["target_replicates"]


def test_observed_segment_rejects_a_missing_unit_window_cells_row(tmp_path: Path) -> None:
    """FR5-1.2/F2: an anchor without a unit-window cell row is a contract error."""
    root = _phase1_fixture_root(tmp_path)
    path = root / "census0c1" / "unitwin_cole_large.tsv"
    frame = pd.read_csv(path, sep="\t", keep_default_na=False)
    frame = frame.loc[
        ~((frame["unit_id"].astype(str) == "U0001") & (frame["stage_a"].astype(str) == "15"))
    ]
    frame.to_csv(path, sep="\t", index=False)
    with pytest.raises(DataContractError, match="U0001"):
        _observed_segment(root, "cl")


def test_observed_segment_rejects_an_empty_evaluation_mask(tmp_path: Path) -> None:
    """FR5-1.2/F3: no held-out evaluation genes cannot use an all-gene fallback."""
    root = _phase1_fixture_root(tmp_path)
    path = root / "expr0c2" / "gene_groups.tsv"
    frame = pd.read_csv(path, sep="\t", keep_default_na=False)
    frame["eval_reason"] = ""
    frame.to_csv(path, sep="\t", index=False)
    with pytest.raises(DataContractError, match="evaluation"):
        _observed_segment(root, "cl")


def test_phase1_contrasts_receives_only_its_segment_availability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR5-1.3/D-2/P36(a): the contrast path gets one segment's availability rows."""
    anchors = pd.DataFrame(
        {
            "unit_id": ["u1", "u2", "u3"],
            "group": ["AB", "AB", "C"],
            "clade": ["ABal", "ABar", "C"],
            "stage": ["15", "28", "51"],
            "batch": ["b1", "b2", "b3"],
        }
    )
    draw = SimulationResult(
        [np.ones((1, 1))] * 3,
        [np.ones((1, 1))] * 3,
        np.ones((3, 1)),
        np.ones((3, 1)),
        np.ones((3, 1)),
        np.zeros(1),
        np.ones(1),
    )
    config = {
        "genes": ["g1"],
        "draw": draw,
        "design": {
            "anchors": anchors,
            "source_replicates": [["s1"], ["s2"], ["s3"]],
            "target_replicates": [["t1"], ["t2"], ["t3"]],
            "n_source": [1, 1, 1],
            "n_target": [1, 1, 1],
        },
        "source_arrays": [np.ones((1, 1))] * 3,
        "target_arrays": [np.ones((1, 1))] * 3,
        "sigma_source": np.ones(1),
        "sigma_target": np.ones(1),
        "estimation_mask": np.ones(1, dtype=bool),
        "evaluation_mask": np.ones(1, dtype=bool),
    }
    availability = pd.DataFrame(
        {
            "segment": ["cl", "tc"],
            "tau": [0.0, 0.0],
            "kappa": [0.0, 0.0],
            "ell0": [0.0, 0.0],
        }
    )
    seen: list[pd.DataFrame] = []

    def fake_run_dataset(*args: object, **kwargs: object) -> list[dict[str, object]]:
        seen.append(args[6])
        return [
            {"method": method, "scheme": kwargs["schemes"][0], "r_tilde": 1.0, "r0": 1.0}
            for method in ("B0", "B1", "B1g")
        ]

    monkeypatch.setattr("scripts.phase1_d7._run_dataset", fake_run_dataset)
    monkeypatch.setattr("scripts.phase1_d7._delete_replicate", lambda *args: draw)
    monkeypatch.setattr(
        "scripts.phase1_d7._score_method",
        lambda _draw, _design, _segment, _scheme, method, *_args: 2.0 if method == "B1g" else 1.0,
    )
    monkeypatch.setattr(
        "scripts.phase1_d7.jackknife",
        lambda *_args: SimpleNamespace(lo=0.0, hi=0.0, se=0.0),
    )
    monkeypatch.setattr(
        "scripts.phase1_d7.hierarchical_bootstrap",
        lambda *_args, **_kwargs: SimpleNamespace(
            lo=0.0, hi=0.0, discarded=0, n_boot=1, computed=True
        ),
    )
    index_table = pd.DataFrame(
        {"draw": [0], "source_indices": ["0|1|2"], "target_indices": ["0|1|2"]}
    )
    _phase1_contrasts(
        config,
        pd.DataFrame(),
        availability,
        "cl",
        index_table,
    )
    assert seen and all(set(frame["segment"]) == {"cl"} for frame in seen)


def _e2prime_hand_inputs(
    tintori_labels: tuple[str, ...] = ("e1", "e2", "e3"),
    cole15_labels: tuple[str, ...] = ("c1", "c2"),
    cole28_labels: tuple[str, ...] = ("d1", "d2", "d3"),
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Build one-gene Ea states and a two-window primary design for E2-prime.

    Primary windows: Tintori (source) s1, s2 | s1, s3 and Cole (target) t1, t2 | t1, t3.
    """
    states = {
        "cole15": np.array([[1.0], [3.0]]),
        "cole28": np.array([[2.0], [4.0], [6.0]]),
        "tintori": np.array([[0.0], [2.0], [4.0]]),
        "cole15_labels": np.array(cole15_labels),
        "cole28_labels": np.array(cole28_labels),
        "tintori_labels": np.array(tintori_labels),
    }
    source = [np.array([[0.0], [2.0]]), np.array([[4.0], [6.0]])]
    target = [np.array([[1.0], [3.0]]), np.array([[5.0], [7.0]])]
    draw = SimulationResult(
        source,
        target,
        np.asarray([value.mean(axis=0) for value in source]),
        np.asarray([value.mean(axis=0) for value in target]),
        np.asarray([value.mean(axis=0) for value in target]),
        np.zeros(1),
        np.ones(1),
    )
    config = {
        "genes": ["g1"],
        "draw": draw,
        "estimation_mask": np.array([True]),
        "evaluation_mask": np.array([True]),
        "sigma_source": np.ones(1),
        "sigma_target": np.ones(1),
        "design": {
            "n_source": [2, 2],
            "n_target": [2, 2],
            "source_replicates": [["s1", "s2"], ["s1", "s3"]],
            "target_replicates": [["t1", "t2"], ["t1", "t3"]],
        },
    }
    return states, config


def _offset_b1(monkeypatch: pytest.MonkeyPatch, fit_calls: list[float]) -> None:
    """Stub B1 as y = x + (mean target window mean - mean source window mean)."""

    def fake_fit(source_means, target_means, *args):
        offset = float(np.mean(target_means) - np.mean(source_means))
        fit_calls.append(offset)
        return SimpleNamespace(ell_star=np.zeros(1), offset=offset)

    monkeypatch.setattr("scripts.phase1_d7.fit_b1", fake_fit)
    monkeypatch.setattr(
        "scripts.phase1_d7.predict_b1", lambda fit, values: np.asarray(values) + fit.offset
    )


@pytest.mark.parametrize("lam", [11.0 / 30.0, 0.5])
def test_e2prime_hand_values_cover_ea_embryos_and_primary_replicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lam: float
) -> None:
    """P36(c): R-tilde, se_J, [L, U] and the §8.3 category by hand, from e2prime_r0.tsv.

    The second case sets LAMBDA_24 = 0.5, so the interpolation and V must both read it.
    """
    states, config = _e2prime_hand_inputs()
    monkeypatch.setattr("scripts.phase1_d7._e2prime_states", lambda _root, _genes: states)
    monkeypatch.setattr("scripts.phase1_d7.LAMBDA_24", lam)
    fit_calls: list[float] = []
    _offset_b1(monkeypatch, fit_calls)

    def r(c15: list[float], c28: list[float], tin: list[float], offset: float) -> float:
        """Write §8.3's one-gene statistic out by hand."""
        error = (1 - lam) * np.mean(c15) + lam * np.mean(c28) - (np.mean(tin) + offset)
        variance = (1 - lam) ** 2 / len(c15) + lam**2 / len(c28) + 1.0 / len(tin)
        return float(error**2 / variance)

    c15, c28, tin = [1.0, 3.0], [2.0, 4.0, 6.0], [0.0, 2.0, 4.0]
    # Full offset: target windows (2, 6) minus source windows (1, 5) = 1.
    value = r(c15, c28, tin, 1.0)
    tintori_deletions = [
        r(c15, c28, [2.0, 4.0], 1.0),  # Ea e1
        r(c15, c28, [0.0, 4.0], 1.0),  # Ea e2
        r(c15, c28, [0.0, 2.0], 1.0),  # Ea e3
        r(c15, c28, tin, 4.0 - 4.0),  # primary s1: source windows (2, 6)
        r(c15, c28, tin, 4.0 - 2.5),  # primary s2: source windows (0, 5)
        r(c15, c28, tin, 4.0 - 2.5),  # primary s3: source windows (1, 4)
    ]
    cole_deletions = [
        r([3.0], c28, tin, 1.0),  # Ea c1
        r([1.0], c28, tin, 1.0),  # Ea c2
        r(c15, [4.0, 6.0], tin, 1.0),  # Ea d1
        r(c15, [2.0, 6.0], tin, 1.0),  # Ea d2
        r(c15, [2.0, 4.0], tin, 1.0),  # Ea d3
        r(c15, c28, tin, 5.0 - 3.0),  # primary t1: target windows (3, 7)
        r(c15, c28, tin, 3.5 - 3.0),  # primary t2: target windows (1, 6)
        r(c15, c28, tin, 3.5 - 3.0),  # primary t3: target windows (2, 5)
    ]
    se2 = 0.0
    for group in (tintori_deletions, cole_deletions):
        n = len(group)
        se2 += (n - 1) / n * float(np.sum((np.asarray(group) - np.mean(group)) ** 2))
    r0 = 2.0
    se = np.sqrt(se2) / r0
    result = _e2prime_phase1(
        tmp_path,
        config,
        pd.DataFrame({"segment": ["cl", "tc"], "r0": [9.0, r0]}),
    )
    assert result["status"] == "computed"
    assert result["r0"] == pytest.approx(r0)
    assert result["r_e2prime"] == pytest.approx(value)
    assert result["r_tilde"] == pytest.approx(value / r0)
    assert result["jackknife_se"] == pytest.approx(se)
    assert result["jackknife_lo"] == pytest.approx(value / r0 - 1.6448536 * se)
    assert result["jackknife_hi"] == pytest.approx(value / r0 + 1.6448536 * se)
    lo, hi = value / r0 - 1.6448536 * se, value / r0 + 1.6448536 * se
    assert result["category"] == (
        "interpolation supported"
        if hi <= 1.25
        else "interpolation rejected"
        if lo > 1.25
        else "undetermined"
    )
    # One full fit, reused by the 8 Ea deletions, and one refit per primary replicate.
    assert fit_calls == pytest.approx([1.0, 0.0, 1.5, 1.5, 2.0, 0.5, 0.5])


@pytest.mark.parametrize(
    "overlap",
    [
        {"tintori_labels": ("e1", "s2", "e3")},
        {"cole15_labels": ("c1", "t3")},
        {"cole28_labels": ("d1", "t2", "d3")},
    ],
)
def test_e2prime_rejects_an_ea_embryo_that_is_a_primary_replicate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overlap: dict[str, tuple[str, ...]]
) -> None:
    """G6: separate Ea and primary deletions are valid only for disjoint embryos."""
    states, config = _e2prime_hand_inputs(**overlap)
    monkeypatch.setattr("scripts.phase1_d7._e2prime_states", lambda _root, _genes: states)
    _offset_b1(monkeypatch, [])
    with pytest.raises(DataContractError, match="also tc primary replicates"):
        _e2prime_phase1(tmp_path, config, pd.DataFrame({"segment": ["tc"], "r0": [1.0]}))


@pytest.mark.parametrize(
    "table",
    [
        pd.DataFrame({"segment": ["cl"], "r0": [1.0]}),
        pd.DataFrame({"segment": ["tc", "tc"], "r0": [1.0, 2.0]}),
        pd.DataFrame({"segment": ["tc"], "r0": [0.0]}),
        pd.DataFrame({"segment": ["tc"], "r0": [np.nan]}),
    ],
)
def test_e2prime_needs_one_finite_positive_tc_r0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, table: pd.DataFrame
) -> None:
    """G3: E2-prime reads exactly one finite, positive tc row of e2prime_r0.tsv."""
    states, config = _e2prime_hand_inputs()
    monkeypatch.setattr("scripts.phase1_d7._e2prime_states", lambda _root, _genes: states)
    _offset_b1(monkeypatch, [])
    with pytest.raises(DataContractError, match="e2prime_r0.tsv"):
        _e2prime_phase1(tmp_path, config, table)


@pytest.mark.parametrize(
    ("lo", "hi", "expected"),
    [
        (0.5, 1.25, "interpolation supported"),
        (0.5, 1.2500001, "undetermined"),
        (1.25, 2.0, "undetermined"),
        (1.2500001, 2.0, "interpolation rejected"),
    ],
)
def test_e2prime_category_boundaries(lo: float, hi: float, expected: str) -> None:
    """G5: §8.3's three strings, with U <= 1 + margin and L > 1 + margin."""
    assert e2prime_category(lo, hi) == expected


@pytest.mark.parametrize(("lo", "hi"), [(np.nan, 1.0), (2.0, 1.0)])
def test_e2prime_category_rejects_invalid_intervals(lo: float, hi: float) -> None:
    """G5: an invalid interval raises rather than getting a category."""
    with pytest.raises(DataContractError, match="E2-prime interval is invalid"):
        e2prime_category(lo, hi)


def _hand_config(
    genes: list[str],
    source: list[list[float]],
    target: list[list[float]],
    estimation: list[bool],
    evaluation: list[bool],
    sigma: float = 0.5,
) -> dict[str, object]:
    """Build a segment config whose windows each hold two identical replicates.

    ``source`` and ``target`` are window x gene means, so each window mean is the
    listed value and every window has n = 2 on both sides.
    """
    source_means = np.asarray(source, dtype=float)
    target_means = np.asarray(target, dtype=float)
    units = [f"u{index + 1}" for index in range(source_means.shape[0])]
    source_arrays = [np.vstack([row, row]) for row in source_means]
    target_arrays = [np.vstack([row, row]) for row in target_means]
    design = {
        "anchors": pd.DataFrame({"unit_id": units, "group": ["AB"] * len(units)}),
        "n_source": [2] * len(units),
        "n_target": [2] * len(units),
        "source_replicates": [[f"s_{unit}_0", f"s_{unit}_1"] for unit in units],
        "target_replicates": [[f"t_{unit}_0", f"t_{unit}_1"] for unit in units],
        "evaluation_mask": np.asarray(evaluation, dtype=bool),
    }
    draw = SimulationResult(
        source_arrays,
        target_arrays,
        source_means,
        target_means,
        target_means,
        np.zeros(len(genes)),
        np.ones(len(genes)),
    )
    return {
        "genes": genes,
        "design": design,
        "draw": draw,
        "estimation_mask": np.asarray(estimation, dtype=bool),
        "sigma_source": np.full(len(genes), sigma),
        "sigma_target": np.full(len(genes), sigma),
    }


def _cl_hand_config(levels: dict[str, float]) -> dict[str, object]:
    """Build a cl config whose two Cole windows both equal ``levels``.

    The Large side is the Cole side plus 7, so a prior taken from the cl fit
    would be 7 for every decile, not the B1_tc value.
    """
    genes = list(levels)
    row = [levels[gene] for gene in genes]
    return _hand_config(
        genes,
        [row, row],
        [[value + 7.0 for value in row]] * 2,
        [True] * len(genes),
        [True] * len(genes),
    )


def _late_gene_fixture() -> tuple[pd.DataFrame, dict[str, object], dict[str, object]]:
    """Return the gene groups, cl levels and B1_tc input of the late-gene tests."""
    groups = pd.DataFrame(
        {
            "wbgene": ["late", "borrowed", "outside", "anchored", "tc_only"]
            + ["a", "b", "c", "d", "e", "s"],
            "in_tc": [False, True, False, True, True] + [True] * 6,
            "late_tc": [True, False, False, True, False] + [False] * 5 + [True],
            "no_tc_primary_anchor": [True, True, True, False, True] + [False] * 5 + [True],
        }
    )
    cl_config = _cl_hand_config(
        {
            "a": 1.0,
            "b": 2.0,
            "c": 3.0,
            "e": 10.0,
            "late": 0.5,
            "borrowed": 9.5,
            "outside": 9.0,
            "anchored": 5.0,
            "s": 2.0,
        }
    )
    # B1_tc on three windows. Tintori x = 0, 1, 2 for every gene.
    # b: z = x + 2, d: z = x + 100, e: z = x + 50, s: z = x + 20, so l-hat = 0;
    # a: z = 2x + 1 and c: z = 2x + 3, so gamma-hat = 3 - 1 = 2 and 5 - 1 = 4, and
    # l-hat = log((2 + eps)/(1 + eps)) for both.
    x = [0.0, 1.0, 2.0]
    tc_config = _hand_config(
        ["a", "b", "c", "d", "e", "s"],
        [[value] * 6 for value in x],
        [
            [2 * value + 1, value + 2, 2 * value + 3, value + 100, value + 50, value + 20]
            for value in x
        ],
        estimation=[True, True, True, True, False, True],
        evaluation=[False, False, False, False, True, False],
    )
    return groups, cl_config, tc_config


def test_late_gene_rules_use_b1_tc_decile_priors() -> None:
    """P21/P25/P36(f): the three strata, with priors from B1_tc and cl Cole levels."""
    groups, cl_config, tc_config = _late_gene_fixture()
    result = _late_gene_rules(groups, cl_config, tc_config)
    assert result["wbgene"].tolist() == ["borrowed", "late", "outside", "s"]
    assert result["stratum"].tolist() == [
        "borrowed",
        "late_tc",
        "outside_tc_universe",
        "late_tc",
    ]
    assert result["flag"].tolist() == [
        "borrowed_offset",
        "bracket_offset",
        "no_tintori_values",
        "bracket_offset",
    ]
    assert result["excluded"].tolist() == [False, False, True, False]
    assert result["level"].tolist() == [9.5, 0.5, 9.0, 2.0]
    # Hand breakpoints: the linear quantiles of {1, 2, 3}, the levels of a, b and c,
    # the tc estimation genes that are cl-expressed and have a tc primary anchor
    # (d is not cl-expressed, e is not an estimation gene, and s is primary-silent,
    # r5.13): b_k = 1 + 0.2 k. So a -> 1, b -> 5 (1.8 < 2 <= 2.0), c -> 10, and the
    # late genes: borrowed 9.5 -> 10, late 0.5 -> 1, s 2.0 -> 5. Had s entered, the
    # breakpoints would be those of {1, 2, 2, 3}, which put s in decile 4
    # (1.9 < 2 <= 2.0), with b and s averaged there.
    # The outside gene has no Tintori values, so no decile and no prior (D6).
    assert result["decile"].isna().tolist() == [False, False, True, False]
    assert result["decile"].dropna().tolist() == [10, 1, 5]
    ell_c = np.log((2.0 + SCALE_EPS) / (1.0 + SCALE_EPS))
    np.testing.assert_allclose(result["gamma_bar"], [4.0, 2.0, np.nan, 2.0])
    np.testing.assert_allclose(result["ell_bar"], [ell_c, ell_c, np.nan, 0.0])


def test_late_gene_maps_attach_bracket_and_borrowed_parameters() -> None:
    """P36(f)/D6: the map parameters of each stratum, from the right genes and inputs."""
    groups, cl_config, tc_config = _late_gene_fixture()
    rules = _late_gene_rules(groups, cl_config, tc_config)
    # Bracket arrays over genes in an order unlike tc's; each gene has its own values.
    bracket_genes = ["late", "s", "a", "b", "c", "borrowed"]
    step = np.arange(len(bracket_genes), dtype=float)
    cole_states = {
        "15:E": (["e1", "e2"], np.vstack([step, step + 2.0])),
        "28:L": (["l1", "l2"], np.vstack([2.0 * step + 4.0, 2.0 * step + 8.0])),
    }
    tintori_units = {"U": (["t1", "t2"], np.vstack([step + 1.0, 3.0 * step + 1.0]))}
    rows = [("15:E", "28:L", "U")]
    m_s = {"borrowed": 0.25, "late": 0.75, "s": 1.5}
    result = _late_gene_maps(
        rules,
        groups,
        cl_config,
        tc_config,
        m_s,
        (rows, cole_states, tintori_units),
        bracket_genes,
    )
    # Hand inputs. The bracket estimation genes are a, b and c (cl-expressed, anchored
    # estimation genes; s is primary-silent). Their m_S is B1_tc's mean of x = 0, 1, 2.
    # Deciles: a 1, b 5, c 10, late 1, s 5 (see the test above); gamma_bar and ell_bar
    # are B1_tc's: decile 1 -> (2, ell_c), decile 5 -> (2, 0), decile 10 -> (4, ell_c).
    # The late gene's ell_bar is not 0, so its own m_S enters its bracket offset.
    ell_c = np.log((2.0 + SCALE_EPS) / (1.0 + SCALE_EPS))
    gamma_bar = np.full(10, np.nan)
    ell_bar = np.full(10, np.nan)
    gamma_bar[[0, 4, 9]] = [2.0, 2.0, 4.0]
    ell_bar[[0, 4, 9]] = [ell_c, 0.0, ell_c]
    order = [bracket_genes.index(gene) for gene in ["a", "b", "c", "late", "s"]]
    expected = bracket_offset(
        rows,
        {key: (ids, values[:, order]) for key, (ids, values) in cole_states.items()},
        {key: (ids, values[:, order]) for key, (ids, values) in tintori_units.items()},
        np.array([1.0, 1.0, 1.0, 0.75, 1.5]),
        ell_bar,
        np.array([1, 5, 10, 1, 5]),
        np.array([True, True, True, False, False]),
        gamma_bar=gamma_bar,
        lambda_24=11.0 / 30.0,
    )
    # Rows: borrowed, late, outside, s.
    np.testing.assert_allclose(result["m_s"], [0.25, 0.75, np.nan, 1.5])
    np.testing.assert_allclose(
        result["gamma_hat_br"], [np.nan, expected.gamma_hat[3], np.nan, expected.gamma_hat[4]]
    )
    np.testing.assert_allclose(
        result["v_br"], [np.nan, expected.variance[3], np.nan, expected.variance[4]]
    )
    np.testing.assert_allclose(
        result["tau2_br"], [np.nan, expected.tau2_br, np.nan, expected.tau2_br]
    )
    late_star = [expected.gamma_star[3], expected.gamma_star[4]]
    np.testing.assert_allclose(
        result["gamma_star_br"], [np.nan, late_star[0], np.nan, late_star[1]]
    )
    # The borrowed map's offset is gamma_bar of its decile (10); the outside row has none.
    np.testing.assert_allclose(result["offset"], [4.0, late_star[0], np.nan, late_star[1]])


def test_bracket_rows_list_every_row_and_find_each_unit() -> None:
    """§8.2: every row is listed; only rows with complete Cole embryos on both sides are used."""
    bracket = pd.DataFrame(
        {
            "cell": ["Ea", "Ep", "MSa", "Ca"],
            "tintori_label": ["Ea", "Ep", "MSx", "Cx"],
            "earlier": ["Ea", "Ep", "MSa", "Ca"],
            "later": ["Ea", "Ep", "MSa", "Ca"],
            "n_complete_cole15": [3, 0, 2, 0],
            "n_complete_cole28": [4, 2, 0, 0],
        }
    )
    # U1 has two unit-window rows (one per Cole stage), as U0073 has on the real root.
    unitwin = pd.DataFrame(
        {"unit_id": ["U1", "U1", "U2", "U3"], "labels_a": ["Ea", "Ea", "Ep", "MSx"]}
    )
    listing = _bracket_rows(bracket, unitwin)
    assert listing["cell"].tolist() == ["Ea", "Ep", "MSa", "Ca"]
    assert listing["used"].tolist() == [True, False, False, False]
    assert listing["unit_id"].tolist() == ["U1", "", "", ""]


@pytest.mark.parametrize("arx_units", [[], ["U2", "U3"]])
def test_bracket_rows_need_one_unit_per_used_label(arx_units: list[str]) -> None:
    """G11, no fallback: a used row whose label has no unit, or two, raises."""
    bracket = pd.DataFrame(
        {
            "cell": ["ABala", "ABara"],
            "tintori_label": ["ABalx", "ABarx"],
            "earlier": ["ABala", "ABara"],
            "later": ["ABalaa", "ABaraa"],
            "n_complete_cole15": [3, 3],
            "n_complete_cole28": [3, 3],
        }
    )
    # ABalx has unit U1; ABarx has none, or two.
    unitwin = pd.DataFrame(
        {"unit_id": ["U1", *arx_units], "labels_a": ["ABalx"] + ["ABarx"] * len(arx_units)}
    )
    with pytest.raises(DataContractError, match="Bracket label 'ABarx' has units"):
        _bracket_rows(bracket, unitwin)


def test_borrowing_check_gene_sets() -> None:
    """P31/M43: only tc primary genes that are cl-expressed enter; the rest are counted."""
    tc_config = _hand_config(
        ["a", "b", "c", "g", "h"],
        [[0.0] * 5, [1.0] * 5, [3.0] * 5],
        [[1.0] * 5, [2.0] * 5, [4.0] * 5],
        estimation=[True, True, True, False, False],
        evaluation=[False, False, False, True, True],
    )
    cl_config = _cl_hand_config({"a": 1.0, "b": 2.0, "c": 3.0, "g": 2.0})
    entered, excluded = _borrowing_genes(tc_config, cl_config)
    assert entered.tolist() == [False, False, False, True, False]
    assert excluded.tolist() == [False, False, False, False, True]


def _borrowing_fixture() -> tuple[pd.DataFrame, dict[str, object], dict[str, object]]:
    """Three tc windows; g is the one scored gene, h the one excluded gene.

    s is a primary-silent estimation gene at g's level, so it must not enter g's prior.
    """
    x = {"a": [0.0, 1.0, 3.0], "b": [0.0, 1.0, 3.0], "c": [0.0, 1.0, 3.0]}
    z = {"a": [1.0, 2.0, 4.0], "b": [2.0, 3.0, 7.0], "c": [3.0, 4.0, 6.0]}
    x["g"], z["g"] = [1.0, 2.0, 4.0], [3.0, 5.0, 6.0]
    x["h"], z["h"] = [0.0, 0.0, 1.0], [5.0, 5.0, 5.0]
    x["s"], z["s"] = [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]
    genes = ["a", "b", "c", "g", "h", "s"]
    tc_config = _hand_config(
        genes,
        [[x[gene][window] for gene in genes] for window in range(3)],
        [[z[gene][window] for gene in genes] for window in range(3)],
        estimation=[True, True, True, False, False, True],
        evaluation=[False, False, False, True, True, False],
    )
    groups = pd.DataFrame({"wbgene": genes, "no_tc_primary_anchor": [False] * 5 + [True]})
    # g's cl level 2.0 falls in decile 5 of {1, 2, 3}, whose only estimation gene
    # with a tc primary anchor is b (r5.13).
    cl_config = _cl_hand_config({"a": 1.0, "b": 2.0, "c": 3.0, "g": 2.0, "s": 2.0})
    return groups, tc_config, cl_config


def test_borrowing_check_uses_each_folds_training_priors(monkeypatch) -> None:
    """P36(f)/§7: per-fold decile priors, beta = exp(2 l-bar), and B1's tc LOAO R0."""
    groups, tc_config, cl_config = _borrowing_fixture()
    calls: list[tuple[object, ...]] = []

    def spy(table, method, segment, scheme, h, *, anchor_set):
        calls.append((method, segment, scheme, tuple(h), anchor_set))
        return (0.0, 0.0, 0.0), 2.0, False, 0.0

    monkeypatch.setattr("scripts.phase1_d7.r0_inverse", spy)
    result = _borrowing_check(groups, tc_config, cl_config, pd.DataFrame()).set_index("method")

    # Hand values. Each LOAO fold trains on two windows. g borrows b's estimates,
    # computed on the training windows only; sigma = 0.5 and n = 2 on both sides.
    x = {"b": [0.0, 1.0, 3.0], "g": [1.0, 2.0, 4.0]}
    z = {"b": [2.0, 3.0, 7.0], "g": [3.0, 5.0, 6.0]}
    sum_d2 = sum_v = 0.0
    for test in range(3):
        train = [window for window in range(3) if window != test]
        xb, zb = np.take(x["b"], train), np.take(z["b"], train)
        gamma = zb.mean() - xb.mean()
        ell = np.log((zb.std(ddof=1) + SCALE_EPS) / (xb.std(ddof=1) + SCALE_EPS))
        m_s = np.take(x["g"], train).mean()
        prediction = m_s + gamma + np.exp(ell) * (x["g"][test] - m_s)
        sum_d2 += (z["g"][test] - prediction) ** 2
        sum_v += 0.25 / 2 + np.exp(2 * ell) * 0.25 / 2
    borrowed = result.loc["borrowed"]
    assert borrowed["n_genes"] == 1
    assert borrowed["n_genes_excluded"] == 1
    assert borrowed["sum_d2"] == pytest.approx(sum_d2)
    assert borrowed["sum_v"] == pytest.approx(sum_v)
    assert borrowed["r_raw"] == pytest.approx(sum_d2 / sum_v)
    assert borrowed["r0"] == 2.0
    assert borrowed["r_tilde"] == pytest.approx(sum_d2 / sum_v / 2.0)
    assert result["out_of_range"].tolist() == [False, False]

    # The B1 row is B1's own tc LOAO score restricted to g.
    design = dict(tc_config["design"])
    design["evaluation_mask"] = np.array([False, False, False, True, False, False])
    _, b1_d2, b1_v = _score_method_terms(
        tc_config["draw"],
        design,
        "tc",
        "LOAO",
        "B1",
        tc_config["sigma_source"],
        tc_config["sigma_target"],
        tc_config["estimation_mask"],
        1.0,
    )
    assert result.loc["B1", "sum_d2"] == pytest.approx(b1_d2)
    assert result.loc["B1", "sum_v"] == pytest.approx(b1_v)
    assert result.loc["B1", "r_tilde"] == pytest.approx(b1_d2 / b1_v / 2.0)

    # One inverse call, for B1 on tc LOAO, keyed by the all-window B1_tc fit.
    full = fit_b1(
        tc_config["draw"].source_means,
        tc_config["draw"].target_means,
        tc_config["estimation_mask"],
        tc_config["sigma_source"],
        tc_config["sigma_target"],
        np.array([2, 2, 2]),
        np.array([2, 2, 2]),
    )
    assert calls == [("B1", "tc", "LOAO", (full.tau, full.kappa, full.ell_bar), "primary")]


def test_borrowing_check_without_a_lattice_point(monkeypatch) -> None:
    """§4.3/§7: with no p*, the check reports R_raw and no R-tilde."""
    groups, tc_config, cl_config = _borrowing_fixture()
    monkeypatch.setattr(
        "scripts.phase1_d7.r0_inverse",
        lambda *args, **kwargs: (None, float("nan"), True, float("inf")),
    )
    result = _borrowing_check(groups, tc_config, cl_config, pd.DataFrame())
    assert result["reason"].tolist() == ["no_lattice_point", "no_lattice_point"]
    assert result["r0"].isna().all()
    assert result["r_tilde"].isna().all()
    assert result["out_of_range"].tolist() == [True, True]
    assert np.isfinite(result["r_raw"]).all()


def test_progress_axes_use_widened_timing_midpoints(tmp_path: Path) -> None:
    """P22/P36(g): V6 uses the timing interval midpoint, not the stage number."""
    from scripts.phase1_d7 import _progress_axes

    timing_dir = tmp_path / "timing"
    timing_dir.mkdir()
    pd.DataFrame(
        {
            "stage_nominal": ["51", "51"],
            "cell": ["ABal", "ABal"],
            "time_lo": [70.0, 74.0],
            "time_hi": [80.0, 86.0],
        }
    ).to_csv(timing_dir / "intervals_cole.tsv", sep="\t", index=False)
    config = {"anchors": pd.DataFrame({"unit_id": ["u1"], "stage": ["51"], "cells": ["ABal"]})}
    assert _progress_axes(tmp_path, config, "cl")["u1"] == pytest.approx([77.5])


def _hab_hand_inputs() -> tuple[dict[str, object], pd.DataFrame, tuple, list[str]]:
    """Build H-AB inputs on genes g1, g2, an AB-label gene and an in_cl-false gene.

    Each unit has four rows over two earlier states that share Cole embryo c1, as on
    the real data. The AB-label gene ("ab") and the in_cl-false gene ("ncl") move from 0
    to 100 between Cole 15 and Cole 28, so either one in the fit pulls lambda-hat to 0.
    """
    genes = ["g1", "g2", "ab", "ncl"]

    def embryo(g1: float, g2: float, extra: float) -> list[float]:
        return [g1, g2, extra, extra]

    earlier = {
        "A": (["c1", "c2"], np.array([embryo(-1, 0, 0), embryo(1, 0, 0)])),
        "B": (["c1", "c3"], np.array([embryo(-1, 0, 0), embryo(1, 0, 0)])),
    }
    later = {
        "Aa": (["d1", "d2"], np.array([embryo(5, 1, 100), embryo(3, 1, 100)])),
        "Ap": (["d3", "d4"], np.array([embryo(1, 1, 100), embryo(-1, 1, 100)])),
        "Ba": (["d5", "d6"], np.array([embryo(5, 1, 100), embryo(3, 1, 100)])),
        "Bp": (["d7", "d8"], np.array([embryo(1, 1, 100), embryo(-1, 1, 100)])),
    }
    rows: list[tuple[str, str, str]] = []
    cole_states: dict[str, tuple[list[str], np.ndarray]] = {}
    tintori_units: dict[str, tuple[list[str], np.ndarray]] = {}
    for unit, prefix in (("U0008", "al"), ("U0028", "ar")):
        for first, second in (("A", "Aa"), ("A", "Ap"), ("B", "Ba"), ("B", "Bp")):
            rows.append((f"15:{prefix}{first}", f"28:{prefix}{second}", unit))
            cole_states[f"15:{prefix}{first}"] = earlier[first]
            cole_states[f"28:{prefix}{second}"] = later[second]
        tintori_units[unit] = (["u1", "u2"], np.array([embryo(-0.5, 0, 0), embryo(0.5, 0, 0)]))
    rows.append(("15:Ea", "28:Ea", "U0073"))
    source = [np.array([[0.0] * 4, [2.0] * 4]), np.array([[4.0] * 4, [6.0] * 4])]
    target = [np.array([[1.0] * 4, [3.0] * 4]), np.array([[5.0] * 4, [7.0] * 4])]
    config = {
        "genes": genes,
        "draw": SimulationResult(
            source,
            target,
            np.asarray([value.mean(axis=0) for value in source]),
            np.asarray([value.mean(axis=0) for value in target]),
            np.asarray([value.mean(axis=0) for value in target]),
            np.zeros(4),
            np.ones(4),
        ),
        "estimation_mask": np.ones(4, dtype=bool),
        "evaluation_mask": np.ones(4, dtype=bool),
        "sigma_source": np.ones(4),
        "sigma_target": np.ones(4),
        "design": {
            "n_source": [2, 2],
            "n_target": [2, 2],
            "source_replicates": [["s1", "s2"], ["s1", "s3"]],
            "target_replicates": [["t1", "t2"], ["t1", "t3"]],
        },
    }
    groups = pd.DataFrame(
        {
            "wbgene": ["g1", "g2", "ab", "ncl", "WB2", "WB3"],
            "public_name": ["", "", "hlh-27", "", "ref-1", "tbx-38"],
            "in_tc": ["true"] * 6,
            "in_cl": ["true", "true", "true", "false", "true", "true"],
            "late_tc": ["false"] * 5 + ["true"],
        }
    )
    # The bracket inputs carry one more gene column than the tc genes, as in run().
    padded = {
        key: (labels, np.column_stack([values, np.zeros(len(values))]))
        for key, (labels, values) in cole_states.items()
    }
    padded_units = {
        key: (labels, np.column_stack([values, np.zeros(len(values))]))
        for key, (labels, values) in tintori_units.items()
    }
    padded["15:Ea"] = padded["28:Ea"] = (["e1"], np.zeros((1, 5)))
    return config, groups, (rows, padded, padded_units), [*genes, "late"]


def test_hab_phase1_hand_values_with_a_shared_cole_embryo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P36(d), P31, D11: lambda-hat, se_J, the ranking and the lists by hand.

    Hand rule (§8.4), over g1 and g2 only: with pooled means b (Cole 15), l (Cole 28)
    and y (B1_tc of the Tintori mean), lambda-hat = clip(sum d (y - b) / sum d^2), d = l - b.
    Here g2 has b = 0 and d = 1 in every case, and B1_tc adds the primary offset.
    """
    config, groups, bracket, bracket_genes = _hab_hand_inputs()
    fit_calls: list[float] = []
    _offset_b1(monkeypatch, fit_calls)
    excluded: list[set[str]] = []

    def fake_lists(_root, _groups, ab_genes):
        excluded.append(set(ab_genes))
        return "m1|m2", "z1"

    monkeypatch.setattr("scripts.phase1_d7._hab_gene_lists", fake_lists)
    result = _hab_phase1(tmp_path, config, groups, bracket, bracket_genes)

    def lam(b1: float, l1: float, y1: float, y2: float) -> float:
        d1 = l1 - b1
        return float(np.clip((d1 * (y1 - b1) + 1.0 * y2) / (d1**2 + 1.0), 0.0, 1.0))

    # Full data: b1 = 0, l1 = (4 + 0 + 4 + 0) / 4 = 2, y = (0 + 1, 0 + 1).
    value = lam(0, 2, 1, 1)
    assert value == pytest.approx(0.6)
    tintori = [
        lam(0, 2, 1.5, 1),  # u1: Tintori mean g1 = 0.5
        lam(0, 2, 0.5, 1),  # u2: Tintori mean g1 = -0.5
        lam(0, 2, 0, 0),  # primary s1: offset 0
        lam(0, 2, 1.5, 1.5),  # primary s2: offset 1.5
        lam(0, 2, 1.5, 1.5),  # primary s3: offset 1.5
    ]
    cole = [
        # c1 is in both earlier states: deleting it leaves A = 1 (c2) and B = 1 (c3).
        lam(1, 2, 1, 1),
        lam(-0.5, 2, 1, 1),  # c2: A = -1, B = 0
        lam(-0.5, 2, 1, 1),  # c3: A = 0, B = -1
        *[lam(0, 2.25, 1, 1), lam(0, 1.75, 1, 1)] * 4,  # d1..d8: one later state moves
        lam(0, 2, 2, 2),  # primary t1: offset 2, clipped to 1
        lam(0, 2, 0.5, 0.5),  # primary t2: offset 0.5
        lam(0, 2, 0.5, 0.5),  # primary t3: offset 0.5
    ]
    se2 = 0.0
    for group in (tintori, cole):
        n = len(group)
        se2 += (n - 1) / n * float(np.sum((np.asarray(group) - np.mean(group)) ** 2))
    se = float(np.sqrt(se2))
    assert result["unit_id"].tolist() == ["U0008", "U0028"]
    for _, row in result.iterrows():
        assert row["lambda_hat"] == pytest.approx(value)
        assert row["jackknife_se"] == pytest.approx(se)
        assert row["jackknife_lo"] == pytest.approx(value - 1.6448536 * se)
        assert row["jackknife_hi"] == pytest.approx(value + 1.6448536 * se)
        assert row["nearer"] == "cole28"
        # Pooled residuals: g1 = 1 - 0.6 * 2 = -0.2, g2 = 1 - 0.6 = 0.4, so g2 ranks first.
        # The mean of per-row squares would rank g1 first (1.48 against 0.16).
        assert row["top_contributors"] == "g2|g1"
        assert (row["maternal_genes"], row["zygotic_genes"]) == ("m1|m2", "z1")
        assert row["status"] == "computed"
    # One list call, without the three AB-label genes; one full fit and 6 primary refits.
    assert excluded == [{"ab", "WB2", "WB3"}]
    assert fit_calls == pytest.approx([1.0, 0.0, 1.5, 1.5, 2.0, 0.5, 0.5])


@pytest.mark.parametrize("side", ["tintori", "cole"])
def test_hab_phase1_rejects_a_bracket_embryo_that_is_a_primary_replicate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    """D11: separate bracket and primary deletions are valid only for disjoint embryos."""
    config, groups, (rows, states, units), bracket_genes = _hab_hand_inputs()
    if side == "tintori":
        units["U0028"] = (["u1", "s2"], units["U0028"][1])
    else:
        states["15:arA"] = (["c1", "t2"], states["15:arA"][1])
    _offset_b1(monkeypatch, [])
    monkeypatch.setattr("scripts.phase1_d7._hab_gene_lists", lambda *_args: ("", ""))
    with pytest.raises(DataContractError, match="U0028 embryos are also tc primary"):
        _hab_phase1(tmp_path, config, groups, (rows, states, units), bracket_genes)


@pytest.mark.parametrize("names", [["hlh-27", "ref-1"], ["hlh-27", "ref-1", "tbx-38", "tbx-38"]])
def test_ab_label_genes_need_one_wbgene_per_name(names: list[str]) -> None:
    """§10, no fallback: each AB-label gene must resolve to exactly one WBGene ID."""
    groups = pd.DataFrame({"wbgene": [f"WB{i}" for i in range(len(names))], "public_name": names})
    with pytest.raises(DataContractError, match="AB-label gene"):
        _ab_label_wbgenes(groups)


def test_hab_gene_lists_span_in_tc_genes_minus_the_excluded_ones(tmp_path: Path) -> None:
    """R-1: the lists are built over in_tc genes, not over the tc-expressed table genes."""
    root = _phase1_fixture_root(tmp_path)
    groups = pd.read_csv(root / "expr0c2/gene_groups.tsv", sep="\t", keep_default_na=False)
    maternal, zygotic = _hab_gene_lists(root, groups, set())
    # "late" is late_tc but not tc-expressed, so the pseudobulk tables do not carry it.
    assert zygotic.split("|") == ["late"]
    # Every fixture P0 library has counts on g1, g2 and "late" only; "out" is not in_tc.
    assert maternal.split("|") == ["g1", "g2", "late"]
    maternal, zygotic = _hab_gene_lists(root, groups, {"g1", "late"})
    assert (maternal, zygotic) == ("g2", "")


def _v9_groups(rows: list[tuple[str, str, bool, bool, bool]]) -> pd.DataFrame:
    """gene_groups rows: (wbgene, eval_reason, expressed_tc, expressed_cl, no_tc_primary_anchor)."""
    return pd.DataFrame(
        [
            {
                "wbgene": gene,
                "eval_reason": reason,
                "expressed_tc": str(tc).lower(),
                "expressed_cl": str(cl).lower(),
                "no_tc_primary_anchor": str(no_anchor).lower(),
            }
            for gene, reason, tc, cl, no_anchor in rows
        ]
    )


def _v9_config(
    genes: list[str],
    source: list[np.ndarray],
    target: list[np.ndarray],
    source_labels: list[list[str]],
    target_labels: list[list[str]],
    estimation: list[bool],
    sigma_target: np.ndarray,
) -> dict[str, object]:
    """One segment's V9 inputs, in the driver's config layout."""
    source_means = np.asarray([value.mean(axis=0) for value in source])
    target_means = np.asarray([value.mean(axis=0) for value in target])
    return {
        "genes": genes,
        "draw": SimulationResult(
            source,
            target,
            source_means,
            target_means,
            target_means,
            np.zeros(len(genes)),
            np.ones(len(genes)),
        ),
        "source_arrays": source,
        "target_arrays": target,
        "sigma_source": np.ones(len(genes)),
        "sigma_target": np.asarray(sigma_target, dtype=float),
        "estimation_mask": np.asarray(estimation, dtype=bool),
        "design": {
            "n_source": [len(value) for value in source],
            "n_target": [len(value) for value in target],
            "source_replicates": source_labels,
            "target_replicates": target_labels,
        },
    }


def _v9_hand_inputs(
    cl_source_labels: list[list[str]] | None = None,
) -> tuple[dict[str, dict[str, object]], pd.DataFrame]:
    """Two-window tc and cl segments whose rows hold one value across all genes.

    tc genes a, b, z, x and cl genes a, b, z, y. Only a and b are V9 genes: z is
    no_tc_primary_anchor (counted as excluded) and has sigma_L = 100; x and y are
    estimation genes of one segment only.
    """

    def rows(values: list[float], width: int = 4) -> np.ndarray:
        return np.repeat(np.asarray(values, dtype=float)[:, None], width, axis=1)

    tc = _v9_config(
        ["a", "b", "z", "x"],
        [rows([0, 2]), rows([4, 6])],
        [rows([1, 3]), rows([5, 9])],
        [["s1", "s2"], ["s1", "s3"]],
        [["c1", "c2"], ["c1", "c3"]],
        [False, False, False, True],
        np.ones(4),
    )
    cl = _v9_config(
        ["a", "b", "z", "y"],
        [rows([1, 3]), rows([5, 7])],
        [rows([2, 4]), rows([6, 10])],
        cl_source_labels or [["d1", "d2"], ["d1", "d3"]],
        [["b1", "b2"], ["b1", "b2"]],
        [False, False, False, True],
        np.array([1.0, 1.0, 100.0, 1.0]),
    )
    groups = _v9_groups(
        [
            ("a", "held_out", True, True, False),
            ("b", "held_out", True, True, False),
            ("z", "held_out", True, True, True),
            ("x", "", True, False, False),
            ("y", "", False, True, False),
        ]
    )
    return {"cl": cl, "tc": tc}, groups


def test_v9_phase1_hand_values_from_leave_one_cole_embryo_refits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P36(e): each V9_e, V9, the median and the point rule by hand.

    B1 is stubbed as y = x + offset, the offset being mean(target means) - mean(source
    means). Deleting a Cole embryo moves one segment's offset by delta, so the chain
    moves by delta at every gene and window: Delta = |delta| and V9_e = |delta| / RMS of
    sigma_L over a and b (= 1). tc: offset 4.5 - 3 = 1.5; without c1, c2, c3 it is 3.0,
    1.0, 0.5. cl: offset 5.5 - 4 = 1.5; without d1, d2, d3 it is 0.5, 2.0, 2.0.
    """
    configs, groups = _v9_hand_inputs()
    fit_calls: list[float] = []
    _offset_b1(monkeypatch, fit_calls)
    result = _v9_phase1(configs, groups).set_index("embryo")
    expected = {"c1": 1.5, "c2": 0.5, "c3": 1.0, "d1": 1.0, "d2": 0.5, "d3": 0.5}
    assert result["v9_e"].to_dict() == pytest.approx(expected)
    assert result["segment"].to_dict() == {
        **dict.fromkeys(("c1", "c2", "c3"), "tc"),
        **dict.fromkeys(("d1", "d2", "d3"), "cl"),
    }
    assert result["v9"].eq(1.5).all()
    assert result["median"].to_numpy() == pytest.approx(0.75)
    assert not result["passes"].any()
    assert result["gene_count"].eq(2).all()
    assert result["genes_excluded"].eq(1).all()
    # The two full fits, then each tc deletion refits B1_tc and each cl deletion B1_cl.
    assert fit_calls == pytest.approx([1.5, 1.5, 3.0, 1.0, 0.5, 0.5, 2.0, 2.0])


def test_v9_phase1_rejects_a_cole_embryo_in_both_segments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """§6: the tc and cl Cole embryos are disjoint; a shared label would merge two V9_e."""
    configs, groups = _v9_hand_inputs(cl_source_labels=[["d1", "c2"], ["d1", "d3"]])
    _offset_b1(monkeypatch, [])
    with pytest.raises(DataContractError, match="in both segments"):
        _v9_phase1(configs, groups)


def _v9_real_fit_inputs() -> tuple[dict[str, dict[str, object]], pd.DataFrame]:
    """Four-window segments where each has estimation genes the other lacks.

    The V9 genes are a and b. s1-s3 are estimation genes of both segments; e1-e3 only of
    tc and f1-f3 only of cl, with large offsets, so B1's hyperparameters differ between
    a fit on all of a segment's genes and a fit on the genes the segments share.
    """
    rng = np.random.default_rng(20261127)

    def segment(
        extra: list[str], shift: float, source_prefix: str, target_prefix: str
    ) -> dict[str, object]:
        genes = ["a", "b", "s1", "s2", "s3", *extra]
        offsets = np.array([0.3, -0.2, 0.1, 0.0, -0.1, *([shift] * len(extra))])
        scales = np.array([0.1, -0.1, 0.0, 0.05, -0.05, *([0.4] * len(extra))])
        source, target, source_labels, target_labels = [], [], [], []
        for window in range(4):
            level = 1.0 + window + rng.normal(0.0, 0.3, len(genes))
            source_ids = [f"{source_prefix}{(window + r) % 5}" for r in range(3)]
            target_ids = [f"{target_prefix}{(window + r) % 5}" for r in range(2 + window % 2)]
            source.append(level + rng.normal(0.0, 0.2, (len(source_ids), len(genes))))
            target.append(
                offsets
                + np.exp(scales) * level
                + rng.normal(0.0, 0.2, (len(target_ids), len(genes)))
            )
            source_labels.append(source_ids)
            target_labels.append(target_ids)
        return _v9_config(
            genes,
            source,
            target,
            source_labels,
            target_labels,
            [gene not in ("a", "b") for gene in genes],
            np.full(len(genes), 0.5),
        )

    configs = {
        "tc": segment(["e1", "e2", "e3"], 2.0, "t", "c"),
        "cl": segment(["f1", "f2", "f3"], -2.0, "d", "L"),
    }
    groups = _v9_groups(
        [
            ("a", "held_out", True, True, False),
            ("b", "held_out", True, True, False),
            *[(f"s{i}", "", True, True, False) for i in (1, 2, 3)],
            *[(f"e{i}", "", True, False, False) for i in (1, 2, 3)],
            *[(f"f{i}", "", False, True, False) for i in (1, 2, 3)],
        ]
    )
    return configs, groups


def _v9_oracle(configs: dict[str, dict[str, object]], fit_genes: dict[str, list[str]]) -> dict:
    """§6 from fit_b1 and predict_b1 alone, each segment fitted on ``fit_genes``."""
    genes = ["a", "b"]

    def fit(config: dict[str, object], side: str | None, label: str | None, segment: str):
        keep_genes = [config["genes"].index(gene) for gene in fit_genes[segment]]
        means = {}
        counts = {}
        for name in ("source", "target"):
            rows = []
            n = []
            for values, ids in zip(
                config[f"{name}_arrays"], config["design"][f"{name}_replicates"], strict=True
            ):
                keep = [i for i, value in enumerate(ids) if name != side or value != label]
                rows.append(values[keep][:, keep_genes].mean(axis=0))
                n.append(len(keep))
            means[name] = np.asarray(rows)
            counts[name] = np.asarray(n)
        return fit_b1(
            means["source"],
            means["target"],
            config["estimation_mask"][keep_genes],
            config["sigma_source"][keep_genes],
            config["sigma_target"][keep_genes],
            counts["source"],
            counts["target"],
        ), keep_genes

    def chain(tc_fit, cl_fit) -> np.ndarray:
        (tc_map, tc_keep), (cl_map, cl_keep) = tc_fit, cl_fit
        tc_genes = [configs["tc"]["genes"][i] for i in tc_keep]
        cl_genes = [configs["cl"]["genes"][i] for i in cl_keep]
        x = configs["tc"]["draw"].source_means[:, tc_keep]
        cole = predict_b1(tc_map, x)[:, [tc_genes.index(gene) for gene in genes]]
        on_cl = np.zeros((cole.shape[0], len(cl_genes)))
        on_cl[:, [cl_genes.index(gene) for gene in genes]] = cole
        return predict_b1(cl_map, on_cl)[:, [cl_genes.index(gene) for gene in genes]]

    full = {segment: fit(configs[segment], None, None, segment) for segment in ("tc", "cl")}
    base = chain(full["tc"], full["cl"])
    sigma = configs["cl"]["sigma_target"][[configs["cl"]["genes"].index(g) for g in genes]]
    denominator = np.sqrt(np.mean(sigma**2))
    values = {}
    for segment, side in (("tc", "target"), ("cl", "source")):
        labels = dict.fromkeys(
            label for row in configs[segment]["design"][f"{side}_replicates"] for label in row
        )
        for label in labels:
            refit = fit(configs[segment], side, label, segment)
            changed = chain(refit, full["cl"]) if segment == "tc" else chain(full["tc"], refit)
            delta = np.sqrt(np.mean((changed - base) ** 2, axis=0))
            values[label] = float(np.sqrt(np.mean(delta**2)) / denominator)
    return values


def test_v9_phase1_fits_each_segment_on_all_its_genes() -> None:
    """C2 (synthesis R-1): V9's maps are the segments' own B1 fits, with the real fit_b1.

    The oracle refits each segment from fit_b1 and predict_b1 alone. The fixture must
    separate a fit on all of a segment's genes from one on the shared genes, or the
    test could not see C2.
    """
    configs, groups = _v9_real_fit_inputs()
    result = _v9_phase1(configs, groups).set_index("embryo")["v9_e"].to_dict()
    everything = {segment: configs[segment]["genes"] for segment in ("tc", "cl")}
    shared = [gene for gene in configs["tc"]["genes"] if gene in configs["cl"]["genes"]]
    expected = _v9_oracle(configs, everything)
    on_shared = _v9_oracle(configs, {"tc": shared, "cl": shared})
    assert result == pytest.approx(expected, rel=1e-9)
    assert max(abs(expected[label] - on_shared[label]) for label in expected) > 1e-3


@pytest.mark.parametrize("n_tintori", [4, 3])
def test_e2prime_states_build_from_u0073_h5ad_pseudobulks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n_tintori: int
) -> None:
    """P36(c): E2-prime states are built from the U0073 bracket windows.

    The Tintori count is checked against the frozen p3_n_complete_a (R-5), so a root
    with 3 complete Tintori embryos loads 3.
    """
    from types import SimpleNamespace

    for relative in ("unitwin_tintori_cole.tsv", "tintori_bracket.tsv"):
        (tmp_path / relative).write_text("placeholder\n", encoding="utf-8")
    (tmp_path / "h5ad").mkdir()
    (tmp_path / "h5ad/cole.h5ad").write_text("placeholder\n", encoding="utf-8")
    (tmp_path / "h5ad/tintori.h5ad").write_text("placeholder\n", encoding="utf-8")
    monkeypatch.setattr(
        "scripts.phase1_d7._read",
        lambda root, name: {
            "unitwin_tintori_cole.tsv": pd.DataFrame(
                [
                    {
                        "unit_id": "U0073",
                        "cells": "Ea",
                        "stage_a": "16-cell",
                        "stage_b": "15",
                        "p3_n_complete_a": n_tintori,
                        "p3_complete_embryos_a": "T16_r1;T16_r3;T16_r7;T16_r8",
                        "p3_complete_embryos_b": "C15_1;C15_2;C15_3",
                    },
                    {
                        "unit_id": "U0073",
                        "cells": "Ea",
                        "stage_a": "16-cell",
                        "stage_b": "28",
                        "p3_complete_embryos_a": "T16_r1;T16_r3;T16_r7;T16_r8",
                        "p3_complete_embryos_b": "C28_1;C28_2;C28_3;C28_4",
                    },
                ]
            ),
            "tintori_bracket.tsv": pd.DataFrame(
                [
                    {
                        "cell": "Ea",
                        "tintori_label": "Ea",
                        "earlier": "Ea",
                        "later": "Ea",
                        "n_complete_cole15": 3,
                        "n_complete_cole28": 4,
                        "interpolation_check_unit": "true",
                    }
                ]
            ),
        }[name],
    )
    obs = pd.DataFrame({"dataset": ["cole"], "obs_id": ["o1"]})

    class _Backed:
        n_vars = 2

        def __init__(self) -> None:
            self.obs = obs
            self.var_names = pd.Index(["g1", "g2"])
            self.file = SimpleNamespace(close=lambda: None)

    monkeypatch.setattr("scripts.phase1_d7.anndata.read_h5ad", lambda *args, **kwargs: _Backed())
    monkeypatch.setattr("scripts.phase1_d7.anchor_module.observations", lambda frame: frame.copy())
    calls = []

    def fake_pseudobulk(row, side, _obs, _adata, eligibility=None):
        calls.append((row["stage_b"], side))
        count = 3 if row["stage_b"] == "15" else 4
        if side == "a":
            count = n_tintori
        return pd.DataFrame({"replicate": [f"r{i}" for i in range(count)]}), np.ones((count, 2))

    monkeypatch.setattr("scripts.phase1_d7.pseudobulk.replicate_pseudobulks", fake_pseudobulk)
    states = _e2prime_states(tmp_path, ["g1", "g2"])
    assert {key: value.shape[0] for key, value in states.items()} == {
        "cole15": 3,
        "cole15_labels": 3,
        "cole28": 4,
        "cole28_labels": 4,
        "tintori": n_tintori,
        "tintori_labels": n_tintori,
    }
    assert states["tintori_labels"].tolist() == [f"r{i}" for i in range(n_tintori)]
    assert calls == [("15", "b"), ("28", "b"), ("15", "a")]


def _anchors() -> pd.DataFrame:
    """Build the small anchor topology used by endpoint tests."""
    return pd.DataFrame(
        {
            "unit_id": ["U1", "U0037", "U3", "U4", "U5"],
            "clade": ["ABal", "ABal|ABar", "ABar", "C", "MS"],
            "stage": ["15", "15", "15", "28", "51"],
            "batch": ["b1", "b1", "b2", "b3", "b4"],
        }
    )


def test_folds_encode_all_holdout_schemes() -> None:
    """Check P6's LOAO, LOCO, stage, and LOBO rules."""
    anchors = _anchors()
    loao = folds("LOAO", anchors)
    assert len(loao) == 5
    assert all(len(fold.test) == 1 for fold in loao)

    loco = folds("LOCO", anchors)
    abalfold = next(fold for fold in loco if fold.label == "ABal")
    abarfold = next(fold for fold in loco if fold.label == "ABar")
    assert "U0037" not in abalfold.train and "U0037" not in abarfold.train
    assert "U0037" in abalfold.test and "U0037" not in abarfold.test
    assert len(folds("stage", anchors)) == 3
    lobo = folds("LOBO", anchors)
    assert len(lobo) == 4 and all(fold.held_out_batch for fold in lobo)


def test_bracket_table_selects_complete_embryos_and_lists_exclusions() -> None:
    """P20: bracket selection uses complete, not merely covered, Cole embryos."""
    tintori = pd.DataFrame(
        [
            {
                "stage_nominal": "16-cell",
                "embryo_id": "t1",
                "label_set": "ABal",
                "label_raw": "ABal",
            },
            {
                "stage_nominal": "16-cell",
                "embryo_id": "t2",
                "label_set": "ABpl",
                "label_raw": "ABpl",
            },
        ]
    )
    cole = pd.DataFrame(
        [
            {
                "stage_nominal": "15",
                "embryo_id": "c15_complete",
                "label_set": "ABal",
                "cells_per_library": 1,
            },
            {
                "stage_nominal": "15",
                "embryo_id": "c15_covered_only",
                "label_set": "ABal",
                "cells_per_library": 2,
            },
            {
                "stage_nominal": "28",
                "embryo_id": "c28_complete",
                "label_set": "ABal",
                "cells_per_library": 1,
            },
            {
                "stage_nominal": "28",
                "embryo_id": "c28_covered_only",
                "label_set": "ABal",
                "cells_per_library": 2,
            },
        ]
    )
    times = pd.DataFrame({"parent": {"ABal": "AB", "ABpl": "ABp"}})

    result = bracket_table(tintori, cole, times).set_index("cell")

    assert result.loc["ABal", "n_cover_cole15"] == 2
    assert result.loc["ABal", "n_complete_cole15"] == 1
    assert result.loc["ABal", "n_cover_cole28"] == 2
    assert result.loc["ABal", "n_complete_cole28"] == 1
    selected = result.loc[(result["n_complete_cole15"] > 0) & (result["n_complete_cole28"] > 0)]
    assert selected.index.tolist() == ["ABal"]
    assert result.loc["ABpl", "n_complete_cole15"] == 0


def test_lobo_expands_frozen_batch_membership_sets() -> None:
    """FR6/P15: a window may belong to several frozen Large batches."""
    anchors = pd.DataFrame(
        {
            "unit_id": ["u1", "u2", "u3"],
            "clade": ["ABal", "ABar", "C"],
            "stage": ["15", "28", "51"],
            "batch": ["b1|b2", "b2", "b3"],
        }
    )
    result = folds("LOBO", anchors, segment="cl")
    assert [fold.held_out_batch for fold in result] == ["b1", "b2", "b3"]
    assert result[0].test == ("u1",)
    assert result[1].test == ("u1", "u2")


def test_lobo_refit_uses_refit_intervals_and_reports_test_train(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P13: the six-step chain passes the refitted Large intervals to eligibility."""
    calls: list[object] = []

    def fake_band(obs: pd.DataFrame, times: pd.DataFrame, *, exclude_batches: tuple[str, ...]):
        calls.append(("band", exclude_batches))
        return pd.DataFrame({"large_time": [1.0], "l": [0.0], "u": [2.0]})

    def fake_intervals(*args: object, **kwargs: object) -> pd.DataFrame:
        calls.append(("intervals", kwargs.get("rule"), kwargs.get("band")))
        return pd.DataFrame(
            {
                "dataset": ["large"],
                "rule": ["large_band"],
                "large_time": [1.0],
                "l": [0.0],
                "u": [2.0],
            }
        )

    def fake_eligibility(*args: object, **kwargs: object) -> pd.DataFrame:
        assert set(args[2]["dataset"].astype(str)) == {"cole"}
        assert set(args[3]["dataset"].astype(str)) == {"large"}
        assert {"large_lifespan", "large_band"}.issubset(
            set(args[3].get("rule", pd.Series(dtype=str)).astype(str))
        )
        calls.append(("eligibility", args[2], args[3], kwargs["rule"]))
        return pd.DataFrame([{"obs_id": "o1", "batch": "b1", "large_time": 1.0, "eligible": True}])

    monkeypatch.setattr("scripts.phase1_d7.timing.large_time_band", fake_band)
    monkeypatch.setattr("scripts.phase1_d7.timing.member_intervals", fake_intervals)
    monkeypatch.setattr("scripts.phase1_d7.census.large_eligibility", fake_eligibility)
    result = _lobo_refit(
        window="window",
        obs_large=pd.DataFrame(),
        times=pd.DataFrame(),
        spread=pd.DataFrame(),
        intervals_cole=pd.DataFrame({"dataset": ["cole"]}),
        intervals_large_a=pd.DataFrame({"dataset": ["large"], "rule": ["large_lifespan"]}),
        exclude_batches=("b1",),
    )
    assert result["test_obs_ids"] == ("o1",)
    assert result["train_obs_ids"] == ()
    assert calls[0] == ("band", ("b1",))
    assert calls[-1][2] is not None
    with pytest.raises(DataContractError, match="dataset"):
        _lobo_refit(
            window="window",
            obs_large=pd.DataFrame(),
            times=pd.DataFrame(),
            spread=pd.DataFrame(),
            intervals_cole=pd.DataFrame({"dataset": ["large"]}),
            intervals_large_a=pd.DataFrame({"dataset": ["cole"], "rule": ["large_lifespan"]}),
            exclude_batches=("b1",),
        )


def test_phase1_scores_a_lobo_fold_with_its_refitted_draw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P13(iv)/M66: the driver passes each refitted Large draw into LOBO scoring."""
    design = {
        "anchors": pd.DataFrame(
            {
                "unit_id": ["u1", "u2", "u3"],
                "batch": ["b1", "b2", "b1"],
            }
        )
    }
    config = {
        "design": design,
        "draw": object(),
        "sigma_source": np.ones(1),
        "sigma_target": np.ones(1),
        "estimation_mask": np.ones(1, dtype=bool),
    }
    refit_draw = object()
    calls: list[tuple[object, str | None, tuple[str, ...]]] = []
    monkeypatch.setattr(
        "scripts.phase1_d7._lobo_refit_draws",
        lambda _root, _config: {"b1": ({"design": "refit"}, refit_draw)},
    )

    def fake_run_dataset(*args: object, **kwargs: object) -> list[dict[str, object]]:
        calls.append((args[1], kwargs.get("fold_label"), tuple(kwargs["schemes"])))
        return []

    monkeypatch.setattr("scripts.phase1_d7._run_dataset", fake_run_dataset)
    monkeypatch.setattr("scripts.phase1_d7._fit_coordinates", lambda *args: (0.0, 0.0, 0.0))
    _score_segment(
        Path("/tmp/synthetic-phase1"),
        config,
        pd.DataFrame(),
        pd.DataFrame(),
        "cl",
    )
    assert (refit_draw, "b1", ("LOBO",)) in calls


def test_lobo_refit_draws_raise_on_missing_required_input(tmp_path: Path) -> None:
    """P13(iv)/R5.9-8: LOBO never falls back to the frozen draw."""
    config = {
        "genes": ["g1"],
        "design": {"anchors": pd.DataFrame({"unit_id": ["u1"], "batch": ["b1"]})},
    }
    with pytest.raises(DataContractError, match="observations_cole.tsv"):
        _lobo_refit_draws(tmp_path, config)


def test_phase1_lobo_pools_terms_and_keeps_all_anchor_coordinates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P36(b): LOBO uses one all-anchor h and pools numerator and denominator."""
    config = {
        "design": {
            "anchors": pd.DataFrame({"unit_id": ["u1", "u2", "u3"], "batch": ["b1", "b2", "b1"]})
        },
        "draw": object(),
        "sigma_source": np.ones(1),
        "sigma_target": np.ones(1),
        "estimation_mask": np.ones(1, dtype=bool),
    }
    monkeypatch.setattr(
        "scripts.phase1_d7._lobo_refit_draws",
        lambda _root, _config: {
            "b1": ({"design": "b1"}, object()),
            "b2": ({"design": "b2"}, object()),
        },
    )
    monkeypatch.setattr("scripts.phase1_d7._fit_coordinates", lambda *args: (0.0, 0.0, 0.0))
    calls: list[tuple[object, object]] = []

    def fake_run_dataset(*args: object, **kwargs: object) -> list[dict[str, object]]:
        calls.append((args[1], kwargs.get("coordinates")))
        if kwargs.get("fold_label") is None:
            return []
        value = 2.0 if kwargs["fold_label"] == "b1" else 4.0
        denominator = 1.0 if kwargs["fold_label"] == "b1" else 3.0
        return [
            {
                "method": "B1",
                "segment": "cl",
                "scheme": "LOBO",
                "fold": kwargs["fold_label"],
                "r_raw": value,
                "r_tilde": value / 2.0,
                "r0": 2.0,
                "sum_d2": value,
                "sum_v": denominator,
                "no_p": False,
                "category": "Insufficient evidence",
            }
        ]

    monkeypatch.setattr("scripts.phase1_d7._run_dataset", fake_run_dataset)
    records = _score_segment(
        Path("/tmp/synthetic-phase1"), config, pd.DataFrame(), pd.DataFrame(), "cl"
    )
    pooled = next(record for record in records if record.get("fold") == "pooled")
    assert pooled["r_tilde"] == pytest.approx(6.0 / 4.0 / 2.0)
    assert all(coordinates == (0.0, 0.0, 0.0) for _, coordinates in calls[1:])


def test_lobo_refit_draws_builds_refitted_labels_and_membership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P13(iv): execute the LOBO builder and score its refitted replicate labels."""
    anchors = pd.DataFrame(
        {
            "unit_id": ["u1", "u2"],
            "stage": ["15", "28"],
            "batch": ["b1", "b2"],
            "group": ["AB", "AB"],
        }
    )
    config = {
        "genes": ["g1"],
        "design": {
            "anchors": anchors,
            "source_replicates": [["s1"], ["s2"]],
            "target_replicates": [["f1"], ["f2"]],
            "n_source": [2, 3],
            "n_target": [1, 1],
        },
        "source_arrays": [
            np.array([[1.0], [1.1]]),
            np.array([[2.0], [2.1], [2.2]]),
        ],
    }
    for relative in (
        "anchors/observations_cole.tsv",
        "anchors/observations_large.tsv",
        "ontology/sulston_cells.tsv",
        "timing/cshaper_spread.tsv",
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("placeholder\n", encoding="utf-8")
    (tmp_path / "timing/intervals_cole.tsv").write_text("dataset\ncole\n", encoding="utf-8")
    (tmp_path / "timing/intervals_large_a.tsv").write_text("dataset\nlarge\n", encoding="utf-8")
    (tmp_path / "h5ad").mkdir()
    (tmp_path / "h5ad/large.h5ad").write_text("placeholder\n", encoding="utf-8")
    (tmp_path / "h5ad/cole.h5ad").write_text("placeholder\n", encoding="utf-8")
    (tmp_path / "h5ad/tintori.h5ad").write_text("placeholder\n", encoding="utf-8")

    obs = pd.DataFrame({"obs_id": ["o1", "o2"], "batch": ["b1", "b2"]})

    class _Backed:
        def __init__(self) -> None:
            self.obs = obs
            self.var_names = pd.Index(["g1"])
            self.file = SimpleNamespace(close=lambda: None)

    monkeypatch.setattr("scripts.phase1_d7.anndata.read_h5ad", lambda *args, **kwargs: _Backed())
    monkeypatch.setattr("scripts.phase1_d7.anchor_module.observations", lambda frame: frame.copy())
    monkeypatch.setattr("scripts.phase1_d7.anchor_module.build_units", lambda *args: ["unit"])
    windows = [
        SimpleNamespace(
            unit=SimpleNamespace(unit_id="u1", cells=("ABal",)), stage_a="15", stage_b="15"
        ),
        SimpleNamespace(
            unit=SimpleNamespace(unit_id="u2", cells=("ABar",)), stage_a="28", stage_b="28"
        ),
    ]
    monkeypatch.setattr("scripts.phase1_d7.census.unit_windows", lambda *args: windows)
    monkeypatch.setattr(
        "scripts.phase1_d7.timing.read_lineage_times",
        lambda *args: pd.DataFrame(),
    )
    monkeypatch.setattr(
        "scripts.phase1_d7.timing.large_time_band",
        lambda _obs, _times, exclude_batches=(): pd.DataFrame(
            {"large_time": [1.0], "l": [0.0], "u": [2.0], "excluded": ["b1" in exclude_batches]}
        ),
    )
    monkeypatch.setattr(
        "scripts.phase1_d7.timing.member_intervals",
        lambda _obs, _times, _spread, rule, band: pd.DataFrame(
            {"dataset": ["large"], "excluded": [bool(band.iloc[0]["excluded"])]}
        ),
    )
    monkeypatch.setattr(
        "scripts.phase1_d7.census.check_unit_window",
        lambda window, *args, **kwargs: {"unit_id": window.unit.unit_id, "stage_a": window.stage_a},
    )

    def fake_eligibility(window, _obs, _cole, intervals, rule):
        """Make b1 ineligible only in the b1-held-out refit."""
        del _cole, rule
        excluded = bool(intervals.iloc[-1].get("excluded", False))
        eligible_b1 = not (excluded and window.unit.unit_id == "u1")
        return pd.DataFrame(
            {
                "obs_id": ["o1", "o2"],
                "batch": ["b1", "b2"],
                "large_time": [1.0, 1.0],
                "label_set": ["ABal", "ABar"],
                "eligible": [eligible_b1, True],
                "reason": ["ok", "ok"],
                "failing_cells": ["", ""],
            }
        )

    monkeypatch.setattr("scripts.phase1_d7.census.large_eligibility", fake_eligibility)

    def fake_pseudobulk(window_row, side, _obs, _adata, *, eligibility):
        """Return the step-6 labels that survived the refit eligibility."""
        del side, _obs, _adata
        if window_row["unit_id"] == "u2":
            return pd.DataFrame(columns=["replicate"]), np.empty((0, 1))
        rows = eligibility.loc[eligibility["eligible_b"].astype(bool)]
        metadata = pd.DataFrame({"replicate": rows["batch"].tolist()})
        values = np.asarray([[2.0 if label == "b2" else 1.0] for label in metadata["replicate"]])
        return metadata, values

    monkeypatch.setattr("scripts.phase1_d7.pseudobulk.replicate_pseudobulks", fake_pseudobulk)
    result = _lobo_refit_draws(tmp_path, config)
    assert set(result) == {"b1", "b2"}
    b1_design, b1_draw = result["b1"]
    assert b1_design["target_replicates"] == [["b2"]]
    assert b1_design["source_replicates"] == [["s1"]]
    assert b1_design["n_source"] == [2]
    assert b1_design["anchors"]["unit_id"].tolist() == ["u1"]
    assert b1_design["anchors"]["batch"].tolist() == ["b2"]
    np.testing.assert_allclose(b1_draw.target_means[:, 0], [2.0])


def test_lobo_refit_closes_large_handle_when_gene_contract_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FR5-1.5/D-12: the backed Large handle closes on the early error path."""
    for relative in (
        "anchors/observations_cole.tsv",
        "anchors/observations_large.tsv",
        "ontology/sulston_cells.tsv",
        "timing/cshaper_spread.tsv",
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("placeholder\n", encoding="utf-8")
    (tmp_path / "timing/intervals_cole.tsv").write_text("dataset\ncole\n", encoding="utf-8")
    (tmp_path / "timing/intervals_large_a.tsv").write_text("dataset\nlarge\n", encoding="utf-8")
    (tmp_path / "h5ad").mkdir()
    (tmp_path / "h5ad/large.h5ad").write_text("placeholder\n", encoding="utf-8")
    (tmp_path / "h5ad/cole.h5ad").write_text("placeholder\n", encoding="utf-8")
    (tmp_path / "h5ad/tintori.h5ad").write_text("placeholder\n", encoding="utf-8")

    closed: list[bool] = []

    class _Backed:
        obs = pd.DataFrame()
        var_names = pd.Index(["g1"])

        def __init__(self) -> None:
            self.file = SimpleNamespace(close=lambda: closed.append(True))

    monkeypatch.setattr("scripts.phase1_d7.anndata.read_h5ad", lambda *args, **kwargs: _Backed())
    monkeypatch.setattr("scripts.phase1_d7.anchor_module.observations", lambda frame: frame.copy())
    monkeypatch.setattr("scripts.phase1_d7.timing.read_lineage_times", lambda _path: pd.DataFrame())
    monkeypatch.setattr("scripts.phase1_d7.anchor_module.build_units", lambda *_args: [])
    monkeypatch.setattr(
        "scripts.phase1_d7.timing.large_time_band",
        lambda *_args, **_kwargs: pd.DataFrame({"large_time": [], "l": [], "u": []}),
    )
    monkeypatch.setattr(
        "scripts.phase1_d7.timing.member_intervals",
        lambda *_args, **_kwargs: pd.DataFrame(),
    )
    config = {"genes": ["missing"], "design": {"anchors": pd.DataFrame()}}
    with pytest.raises(DataContractError, match="missing Phase 1 genes"):
        _lobo_refit_draws(tmp_path, config)
    assert len(closed) == 4


def test_clade_from_cells_uses_frozen_lineage_prefixes() -> None:
    """FR6: clades are derived from cell names, including mixed windows."""
    assert _clade_from_cells("ABalapa|ABalapp", segment="cl") == "ABal"
    assert _clade_from_cells("ABala|ABalp|ABara|ABarp", segment="cl") == "ABal|ABar"
    assert _clade_from_cells("C", segment="tc") == "C"
    assert _clade_from_cells("P0", segment="tc") == "pre"
    with pytest.raises(DataContractError, match="Cannot derive"):
        _clade_from_cells("unknown", segment="tc")


def test_v_weights_use_scale_and_single_target_rules() -> None:
    """Check P7b's source scale factor and LOBO one-replicate target term."""
    result = v_weights(
        np.array([2.0]), np.array([3.0]), np.array([2.0]), np.array([4.0]), np.array([2.0])
    )
    assert result == pytest.approx(np.array([4.0 / 2.0 + 2.0 * 9.0 / 4.0]))
    single = v_weights(
        np.array([2.0]), np.array([3.0]), np.array([2.0]), np.array([4.0]), 1.0, single_target=True
    )
    assert single == pytest.approx(np.array([4.0 + 9.0 / 4.0]))


def test_r_raw_is_a_ratio_of_sums_and_guards_zero_v() -> None:
    """Check P7 and P33's ratio aggregation and contract guard."""
    assert r_raw(np.array([0.0, 2.0]), np.array([1.0, 4.0])) == pytest.approx(0.8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(DataContractError, match="sum V"):
            r_raw(np.array([1.0]), np.array([0.0]))


def test_r0_inverse_interpolates_and_applies_the_envelopes() -> None:
    """Check P7c/P7d's fitted-coordinate inversion, tie, and all-infinite rules."""
    rows = []
    for tau in (0.0, 1.0):
        for kappa in (0.0, 1.0):
            for ell in (-1.0, 1.0):
                rows.append(
                    {
                        "method": "B1",
                        "segment": "cl",
                        "scheme": "LOAO",
                        "anchor_set": "candidate",
                        "tau_sim": tau,
                        "kappa_sim": kappa,
                        "ell0": ell,
                        "r0": 2.0 + tau + kappa + ell,
                        "tau_hat_mean": tau,
                        "kappa_hat_mean": kappa,
                        "ell_hat_mean": ell,
                        "tau_hat_sd": 0.1,
                        "kappa_hat_sd": 0.1,
                        "ell_hat_sd": 0.1,
                    }
                )
    table = pd.DataFrame(rows)
    p_star, r0, out, d2 = r0_inverse(
        table, "B1", "cl", "LOAO", (0.0, 0.0, 0.0), anchor_set="candidate"
    )
    assert p_star == (0.0, 0.0, 0.0)
    assert r0 == pytest.approx(2.0)
    assert not out and d2 == pytest.approx(0.0)
    lower_tau = r0_inverse(table, "B1", "cl", "LOAO", (-1.0, 0.0, 0.0), anchor_set="candidate")
    assert not lower_tau[2]
    upper_tau = r0_inverse(table, "B1", "cl", "LOAO", (2.0, 0.0, 0.0), anchor_set="candidate")
    assert upper_tau[2]
    envelope_table = table.copy()
    envelope_table.loc[envelope_table["tau_sim"] == 1.0, "tau_hat_sd"] = 10.0
    interior_range = r0_inverse(
        envelope_table, "B1", "cl", "LOAO", (2.0, 0.0, 0.0), anchor_set="candidate"
    )
    assert not interior_range[2]
    interior = r0_inverse(table, "B1", "cl", "LOAO", (0.5, 0.5, 0.0), anchor_set="candidate")
    assert interior[0] == (0.5, 0.5, 0.0)
    assert interior[1] == pytest.approx(3.0)

    deterministic = table.copy()
    deterministic[["tau_hat_sd", "kappa_hat_sd", "ell_hat_sd"]] = 0.0
    no_point = r0_inverse(
        deterministic, "B1", "cl", "LOAO", (0.5, 0.5, 0.25), anchor_set="candidate"
    )
    assert no_point[0] is None and np.isnan(no_point[1]) and no_point[2] and np.isinf(no_point[3])


def test_r0_inverse_uses_one_cached_vectorized_lattice() -> None:
    """P7c/FR2: cached lattice arrays equal the per-point interpolation definition."""
    rows = []
    for tau in (0.0, 1.0):
        for kappa in (0.0, 1.0):
            for ell in (-1.0, 1.0):
                rows.append(
                    {
                        "method": "B1",
                        "segment": "cl",
                        "scheme": "LOAO",
                        "anchor_set": "candidate",
                        "tau_sim": tau,
                        "kappa_sim": kappa,
                        "ell0": ell,
                        "r0": 2.0 + tau + kappa + ell,
                        "tau_hat_mean": tau + 0.1 * kappa,
                        "kappa_hat_mean": kappa + 0.1 * tau,
                        "ell_hat_mean": ell + 0.1 * tau,
                        "tau_hat_sd": 0.2,
                        "kappa_hat_sd": 0.3,
                        "ell_hat_sd": 0.4,
                    }
                )
    table = pd.DataFrame(rows)
    lattice = _r0_lattice(table, "B1", "cl", "LOAO", anchor_set="candidate")
    assert 0.3 in set(lattice["points"][:, 0])
    expected = np.asarray(
        [
            [
                _interp_reference(table, point, column)
                for column in ("tau_hat_mean", "kappa_hat_mean", "ell_hat_mean")
            ]
            for point in lattice["points"]
        ]
    )
    np.testing.assert_allclose(lattice["fitted"], expected)
    p_star, r0, out, d2 = r0_inverse(
        table, "B1", "cl", "LOAO", (0.0, 0.0, -1.0), anchor_set="candidate"
    )
    assert p_star == (0.0, 0.0, -1.0)
    assert r0 == pytest.approx(1.0)
    assert not out and d2 >= 0
    large_d2 = r0_inverse(table, "B1", "cl", "LOAO", (0.2, 0.2, -0.8), anchor_set="candidate")
    assert not large_d2[2] and large_d2[3] > 0
    inside_envelope = table.copy()
    inside_envelope[["tau_hat_mean", "kappa_hat_mean", "ell_hat_mean"]] = 0.0
    inside_envelope[["tau_hat_sd", "kappa_hat_sd", "ell_hat_sd"]] = 1.0
    large_misfit = r0_inverse(
        inside_envelope,
        "B1",
        "cl",
        "LOAO",
        (1.5, 1.5, 1.5),
        anchor_set="candidate",
    )
    # Each coordinate is inside its ±2 SD envelope, while d² = 3 × 1.5² = 6.75.
    assert not large_misfit[2] and large_misfit[3] == pytest.approx(6.75)


def test_r0_inverse_selects_the_requested_anchor_tier_and_rejects_duplicates() -> None:
    """P7e: the inverse must never mix candidate and sensitivity calibration rows."""
    rows = []
    for anchor_set, r0 in (("candidate", 2.0), ("with_sensitivity", 9.0)):
        for tau in (0.0, 1.0):
            for kappa in (0.0, 1.0):
                for ell in (-1.0, 1.0):
                    rows.append(
                        {
                            "method": "B1",
                            "segment": "cl",
                            "scheme": "LOAO",
                            "anchor_set": anchor_set,
                            "tau_sim": tau,
                            "kappa_sim": kappa,
                            "ell0": ell,
                            "r0": r0,
                            "tau_hat_mean": tau,
                            "kappa_hat_mean": kappa,
                            "ell_hat_mean": ell,
                            "tau_hat_sd": 0.1,
                            "kappa_hat_sd": 0.1,
                            "ell_hat_sd": 0.1,
                        }
                    )
    table = pd.DataFrame(rows)
    with pytest.raises(TypeError):
        r0_inverse(table, "B1", "cl", "LOAO", (0.0, 0.0, 0.0))
    candidate = r0_inverse(table, "B1", "cl", "LOAO", (0.0, 0.0, 0.0), anchor_set="candidate")
    sensitivity = r0_inverse(
        table, "B1", "cl", "LOAO", (0.0, 0.0, 0.0), anchor_set="with_sensitivity"
    )
    assert candidate[1] == pytest.approx(2.0)
    assert sensitivity[1] == pytest.approx(9.0)

    swapped = table.loc[table["anchor_set"].eq("candidate")].copy()
    swapped["r0"] = np.where(swapped["tau_sim"].eq(0.0), 2.0, 9.0)
    swapped["tau_hat_mean"] = 1.0 - swapped["tau_sim"]
    generating_coordinate = r0_inverse(
        swapped, "B1", "cl", "LOAO", (1.0, 0.0, 0.0), anchor_set="candidate"
    )
    # The fitted taû=1 row was generated at tau_sim=0, whose R0 is 2.
    assert generating_coordinate[1] == pytest.approx(2.0)

    duplicate = pd.concat([table, table.iloc[[0]]], ignore_index=True)
    with pytest.raises(DataContractError, match="duplicate"):
        r0_inverse(duplicate, "B1", "cl", "LOAO", (0.0, 0.0, 0.0), anchor_set="candidate")


def _interp_reference(table: pd.DataFrame, point: tuple[float, float, float], column: str) -> float:
    """Compute one multilinear value independently of the cached lattice."""
    axes = tuple(
        np.asarray(sorted(table[name].unique()), dtype=float)
        for name in ("tau_sim", "kappa_sim", "ell0")
    )
    values = {
        (float(row.tau_sim), float(row.kappa_sim), float(row.ell0)): float(getattr(row, column))
        for row in table.itertuples(index=False)
    }
    lower = []
    upper = []
    weights = []
    for axis, coordinate in zip(axes, point, strict=True):
        right = min(int(np.searchsorted(axis, coordinate, side="right")), len(axis) - 1)
        left = max(right - 1, 0)
        if np.isclose(coordinate, axis[left], atol=1e-12, rtol=0):
            right = left
        lower.append(left)
        upper.append(right)
        weights.append(
            0.0 if right == left else (coordinate - axis[left]) / (axis[right] - axis[left])
        )
    result = 0.0
    for bits in product((0, 1), repeat=3):
        corner = tuple(axis[upper[i] if bits[i] else lower[i]] for i, axis in enumerate(axes))
        weight = np.prod([weights[i] if bits[i] else 1.0 - weights[i] for i in range(3)])
        result += weight * values[tuple(map(float, corner))]
    return float(result)


def test_decision_cell_uses_lower_vertices_and_all_eight() -> None:
    """Check P7d's lower-cell face rule and local eight-vertex certification."""
    availability = pd.DataFrame(
        [
            {
                "tau": tau,
                "kappa": kappa,
                "ell0": ell,
                "sufficient": True,
                "adverse_valid": True,
            }
            for tau in (0.0, 1.0, 2.0)
            for kappa in (0.0, 1.0)
            for ell in (-1.0, 0.0, 1.0)
        ]
    )
    result = decision_cell((1.0, 0.0, 0.0), availability)
    assert result.sufficient and result.adverse_valid
    assert (1.0, 0.0, 0.0) in result.vertices
    upper_vertex = availability.copy()
    upper_vertex.loc[
        (upper_vertex["tau"] == 2.0)
        & (upper_vertex["kappa"] == 1.0)
        & (upper_vertex["ell0"] == 1.0),
        ["sufficient", "adverse_valid"],
    ] = False
    face = decision_cell((1.5, 0.5, 0.5), upper_vertex)
    assert not face.sufficient and not face.adverse_valid
    boundary = decision_cell((1.0, 0.0, 0.0), upper_vertex)
    assert boundary.sufficient and boundary.adverse_valid
    outside = decision_cell((2.5, 0.0, 0.0), availability)
    assert not outside.sufficient and not outside.adverse_valid


def test_decision_cell_rejects_multiple_segments_but_accepts_probe_lattice() -> None:
    """P36(a)/P7d: availability is one segment, or an unlabelled probe lattice."""
    rows = [
        {
            "segment": segment,
            "tau": tau,
            "kappa": kappa,
            "ell0": ell,
            "sufficient": segment == "cl",
            "adverse_valid": True,
        }
        for segment in ("cl", "tc")
        for tau in (0.0, 1.0)
        for kappa in (0.0, 1.0)
        for ell in (-1.0, 1.0)
    ]
    with pytest.raises(DataContractError, match="one segment"):
        decision_cell((0.5, 0.5, 0.0), pd.DataFrame(rows))

    probe = pd.DataFrame(rows[:8]).drop(columns="segment")
    result = decision_cell((0.5, 0.5, 0.0), probe)
    assert result.sufficient


def test_category_and_phase3_boundaries() -> None:
    """Check P8 and P30's equivalence and Bonferroni boundaries."""
    assert category(1.0, 1.25, True, 0.25) == "Plan A is sufficient"
    assert category(1.25, 1.5, True, 0.25) == "Insufficient evidence"
    assert category(1.2500001, 2.0, True, 0.25) == "Clearly insufficient"
    assert category(1.0, 1.25, False, 0.25) == "Insufficient evidence"
    with pytest.raises(DataContractError):
        category(np.nan, 1.0, True, 0.25)

    contrast = {"lo": -0.5, "hi": -0.01, "jackknife_hi": -0.01}
    bench = [
        {"name": "first", "lo": -0.1, "hi": -0.001, "adjusted_hi": -0.001},
        {"name": "second", "lo": -0.2, "hi": 0.1, "adjusted_hi": 0.1},
    ]
    choice = phase3_choice(contrast, bench, [0.4, 0.2], alpha=0.05)
    assert choice.primary == "B1g"
    assert choice.benchmark == "first"
    assert phase3_choice(contrast, [], [], alpha=0.05).primary == "B1g"
    assert (
        phase3_choice(
            {
                "lo": -0.5,
                "hi": -0.1,
                "jackknife_hi": -0.5,
                "bootstrap_computed": False,
            },
            [],
            [],
        ).primary
        == "B1"
    )

    twelve = [
        {"name": f"b{index}", "lo": -0.2, "hi": -0.01, "adjusted_hi": -0.01} for index in range(12)
    ]
    bonferroni = phase3_choice(contrast, twelve, [float(index) for index in range(12)])
    assert bonferroni.z_m == pytest.approx(norm.ppf(1.0 - 0.05 / 12))
    with pytest.raises(DataContractError, match="interval bound"):
        phase3_choice({"hi": -0.5, "jackknife_hi": -0.5}, [], [])
    with pytest.raises(DataContractError, match="interval bound"):
        phase3_choice(contrast, [{"name": "missing"}], [0.1])


def test_jackknife_applies_the_cluster_factor() -> None:
    """Check P9's delete-one cluster variance and interval."""
    result = jackknife(
        2.0,
        {"s1": 1.0, "s2": 2.0, "s3": 3.0, "t1": 1.5, "t2": 2.5},
        ["s1", "s2", "s3"],
        ["t1", "t2"],
    )
    assert result.se == pytest.approx(np.sqrt(2.0 / 3.0 * 2.0 + 1.0 / 2.0 * 0.5))
    assert result.lo == pytest.approx(2.0 - 1.6448536 * result.se)


def test_jackknife_is_not_computed_with_a_non_finite_value_or_deletion() -> None:
    """A NaN deletion or value gives a NaN SE and interval, never a zero-width one.

    Spec line 389: category() raises on a non-finite bound, so a NaN deletion in D7 stops
    the run instead of deciding on lo = hi = R-tilde.
    """
    clusters = (["s1", "s2"], ["t1", "t2"])
    finite = {"s1": 0.7, "s2": 0.9, "t1": 0.85, "t2": 0.75}
    for value, deletions in (
        (0.8, {**finite, "s2": float("nan")}),
        (0.8, {**finite, "t1": float("inf")}),
        (float("nan"), finite),
    ):
        result = jackknife(value, deletions, *clusters)
        assert np.isnan(result.se) and np.isnan(result.lo) and np.isnan(result.hi)
    # A deletion outside the required clusters does not matter. By hand: source
    # deviations +-0.1 and target +-0.05, each sum of squares times (2 - 1) / 2.
    result = jackknife(0.8, {**finite, "extra": float("nan")}, *clusters)
    assert result.se == pytest.approx(np.sqrt(0.5 * 0.02 + 0.5 * 0.005))
    nan_bounds = jackknife(0.8, {**finite, "s2": float("nan")}, *clusters)
    with pytest.raises(DataContractError, match="interval is invalid"):
        category(nan_bounds.lo, nan_bounds.hi, True, 0.1)


def _labelled_bootstrap_fixture() -> tuple[dict[str, dict[str, np.ndarray]], ...]:
    """Build three windows that share labelled source and target replicates."""
    source = {
        "u1": {"s1": np.array([[1.0]]), "s2": np.array([[3.0]])},
        "u2": {"s1": np.array([[10.0]]), "s3": np.array([[30.0]])},
        "u3": {"s2": np.array([[100.0]]), "s3": np.array([[300.0]])},
    }
    target = {
        "u1": {"t1": np.array([[2.0]]), "t2": np.array([[4.0]])},
        "u2": {"t1": np.array([[20.0]]), "t3": np.array([[40.0]])},
        "u3": {"t2": np.array([[200.0]]), "t3": np.array([[400.0]])},
    }
    return source, target


def test_hierarchical_bootstrap_resamples_shared_labels_and_discards_empty_windows() -> None:
    """Check P9b (i) and (ii) for shared-label resampling and empty-window discard."""
    source, target = _labelled_bootstrap_fixture()
    seen: list[tuple[list[str], list[str], list[str]]] = []

    def statistic(
        source_draw: dict[str, tuple[list[str], np.ndarray]],
        target_draw: dict[str, tuple[list[str], np.ndarray]],
    ) -> float:
        """Record the labels selected in each shared window."""
        seen.append(
            (
                source_draw["u1"][0],
                source_draw["u2"][0],
                source_draw["u3"][0],
            )
        )
        del target_draw
        return 1.0

    index_matrix = {"source": [[0, 0, 2]], "target": [[0, 0, 2]]}
    result = hierarchical_bootstrap(
        source,
        target,
        statistic,
        rng=np.random.default_rng(7),
        n_boot=1,
        index_matrix=index_matrix,
        min_train_windows=1,
    )
    assert result.computed
    assert seen == [(["s1", "s1"], ["s1", "s1", "s3"], ["s3"])]

    def missing_window(
        source_draw: dict[str, tuple[list[str], np.ndarray]],
        target_draw: dict[str, tuple[list[str], np.ndarray]],
    ) -> float:
        """Discard a resample that emptied the third window."""
        del target_draw
        if "u3" not in source_draw:
            raise BootstrapDiscard("u3 was emptied")
        return 1.0

    dropped = hierarchical_bootstrap(
        source,
        target,
        missing_window,
        rng=np.random.default_rng(7),
        n_boot=1,
        index_matrix={"source": [[0, 0, 0]], "target": [[0, 0, 0]]},
        min_train_windows=1,
    )
    assert dropped.discarded == 1


def test_hierarchical_bootstrap_rejects_unlabelled_windows() -> None:
    """P9b(vii)/M7: window-local arrays are not a hierarchical bootstrap input."""
    with pytest.raises(DataContractError, match="labelled"):
        hierarchical_bootstrap(
            {"u1": np.ones((2, 1))},
            {"u1": np.ones((2, 1))},
            lambda left, right: 1.0,
            rng=np.random.default_rng(4),
            n_boot=1,
        )


def test_hierarchical_bootstrap_reuses_one_index_matrix_for_two_statistics() -> None:
    """Check P9b (iv) and (v) for paired indices and deterministic intervals."""
    source, target = _labelled_bootstrap_fixture()
    index_matrix = {
        "source": [[0, 1, 2], [2, 1, 0]],
        "target": [[0, 1, 2], [2, 1, 0]],
    }

    def statistic(
        left: dict[str, tuple[list[str], np.ndarray]],
        right: dict[str, tuple[list[str], np.ndarray]],
    ) -> float:
        """Return a statistic from the labelled resampled values."""
        return float(sum(right[unit][1].mean() - left[unit][1].mean() for unit in left))

    first = hierarchical_bootstrap(
        source,
        target,
        statistic,
        rng=np.random.default_rng(8),
        n_boot=2,
        index_matrix=index_matrix,
        min_train_windows=1,
    )
    second = hierarchical_bootstrap(
        source,
        target,
        statistic,
        rng=np.random.default_rng(8),
        n_boot=2,
        index_matrix=index_matrix,
        min_train_windows=1,
    )
    np.testing.assert_array_equal(first.values, second.values)
    assert first.values.size == 2


def test_hierarchical_bootstrap_keeps_four_paired_windows_after_one_drop() -> None:
    """P9b(vi)/R5.10-1: an empty window is kept out, not counted as a discard."""
    source = {
        "u1": {"s0": np.array([[1.0]]), "s1": np.array([[2.0]])},
        "u2": {"s0": np.array([[1.0]]), "s1": np.array([[2.0]])},
        "u3": {"s0": np.array([[1.0]]), "s1": np.array([[2.0]])},
        "u4": {"s2": np.array([[3.0]])},
        "u5": {"s3": np.array([[4.0]])},
    }
    target = {
        "u1": {"t0": np.array([[1.0]]), "t1": np.array([[2.0]])},
        "u2": {"t0": np.array([[1.0]]), "t1": np.array([[2.0]])},
        "u3": {"t0": np.array([[1.0]]), "t1": np.array([[2.0]])},
        "u4": {"t2": np.array([[3.0]])},
        "u5": {"t3": np.array([[4.0]])},
    }
    seen: list[int] = []

    def statistic(left, right):
        seen.append(len(set(left) & set(right)))
        return 1.0

    result = hierarchical_bootstrap(
        source,
        target,
        statistic,
        rng=np.random.default_rng(4),
        n_boot=2,
        index_matrix={
            "source": [[0, 0, 1, 2], [0, 0, 0, 0]],
            "target": [[0, 0, 1, 2], [0, 0, 0, 0]],
        },
        min_train_windows=4,
    )
    assert seen == [4]
    assert result.discarded == 1
    assert result.values.size == 1


def test_bootstrap_resample_status_applies_scheme_training_rules() -> None:
    """D13: LOCO uses three training windows and LOAO keeps four paired windows."""
    three = pd.DataFrame(
        {
            "unit_id": ["u1", "u2", "u3"],
            "clade": ["ABal", "ABar", "C"],
        }
    )
    source = {unit: {"s": np.ones((1, 1))} for unit in three["unit_id"]}
    target = {unit: {"t": np.ones((1, 1))} for unit in three["unit_id"]}
    kept, discard = _bootstrap_resample_status("LOCO", three, source, target, segment="cl")
    assert kept == ["u1", "u2", "u3"]
    assert discard

    four = pd.DataFrame(
        {
            "unit_id": ["u1", "u2", "u3", "u4"],
            "clade": ["ABal", "ABar", "C", "MS"],
        }
    )
    source = {unit: {"s": np.ones((1, 1))} for unit in four["unit_id"]}
    target = {unit: {"t": np.ones((1, 1))} for unit in four["unit_id"]}
    kept, discard = _bootstrap_resample_status("LOCO", four, source, target, segment="cl")
    assert kept == ["u1", "u2", "u3", "u4"]
    assert not discard
    kept, discard = _bootstrap_resample_status("LOAO", three, source, target, segment="cl")
    assert kept == ["u1", "u2", "u3"]
    assert discard


def test_phase1_contrasts_uses_shared_discard_signal_for_short_loco_draw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D13: a LOCO draw whose folds train on two windows is explicitly discarded."""
    units = ["u1", "u2", "u3", "u4"]
    arrays = [np.ones((2, 1)) for _ in units]
    config = {
        "genes": ["g1"],
        "draw": SimulationResult(
            arrays,
            arrays,
            np.ones((4, 1)),
            np.ones((4, 1)),
            np.ones((4, 1)),
            np.zeros(1),
            np.ones(1),
        ),
        "source_arrays": arrays,
        "target_arrays": arrays,
        "sigma_source": np.ones(1),
        "sigma_target": np.ones(1),
        "estimation_mask": np.ones(1, dtype=bool),
        "evaluation_mask": np.ones(1, dtype=bool),
        "design": {
            "anchors": pd.DataFrame({"unit_id": units, "clade": ["ABal", "ABar", "C", "MS"]}),
            "source_replicates": [["s1", "s2"]] * 4,
            "target_replicates": [["t1", "t2"]] * 4,
            "n_source": [2] * 4,
            "n_target": [2] * 4,
        },
    }

    def fake_run_dataset(*args: object, **kwargs: object) -> list[dict[str, object]]:
        del args, kwargs
        return [{"method": method, "r_tilde": 1.0, "r0": 1.0} for method in ("B0", "B1", "B1g")]

    monkeypatch.setattr("scripts.phase1_d7._run_dataset", fake_run_dataset)
    monkeypatch.setattr("scripts.phase1_d7._score_method", lambda *args: 1.0)

    def fake_bootstrap(source, target, statistic, **kwargs):
        del source, target
        if kwargs["min_train_windows"] == 4:
            return SimpleNamespace(lo=0.0, hi=0.0, discarded=0, n_boot=1, computed=True)
        short = {unit: (["s1"], np.ones((1, 1))) for unit in units[:3]}
        with pytest.raises(BootstrapDiscard, match="training"):
            statistic(short, short)
        return SimpleNamespace(lo=0.0, hi=0.0, discarded=1, n_boot=1, computed=True)

    monkeypatch.setattr("scripts.phase1_d7.hierarchical_bootstrap", fake_bootstrap)
    result = _phase1_contrasts(
        config,
        pd.DataFrame(),
        pd.DataFrame(),
        "cl",
        pd.DataFrame({"draw": [], "source_indices": [], "target_indices": []}),
    )
    assert not result.empty


def test_bootstrap_no_test_term_is_discarded_but_contract_breach_propagates() -> None:
    """D14: NaN means no tested term; a nonpositive tested variance is a breach."""
    source = {f"u{i}": {f"s{i}": np.ones((1, 1))} for i in range(4)}
    target = {f"u{i}": {f"t{i}": np.ones((1, 1))} for i in range(4)}
    no_term = hierarchical_bootstrap(
        source,
        target,
        lambda left, right: float("nan"),
        rng=np.random.default_rng(8),
        n_boot=1,
        min_train_windows=1,
    )
    assert no_term.discarded == 1 and not no_term.computed

    def contract_breach(left, right):
        del left, right
        raise DataContractError("sum V is non-positive")

    with pytest.raises(DataContractError, match="sum V"):
        hierarchical_bootstrap(
            source,
            target,
            contract_breach,
            rng=np.random.default_rng(8),
            n_boot=1,
            min_train_windows=1,
        )

    def unrelated_failure(left, right):
        del left, right
        raise RuntimeError("unrelated failure")

    with pytest.raises(RuntimeError, match="unrelated"):
        hierarchical_bootstrap(
            source,
            target,
            unrelated_failure,
            rng=np.random.default_rng(8),
            n_boot=1,
            min_train_windows=1,
        )


def test_phase1_bootstrap_scores_four_paired_windows_after_one_drop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P36(k)/M79: Phase 1 keeps a draw after one window is emptied."""
    units = ["u1", "u2", "u3", "u4", "u5"]
    arrays = [np.array([[1.0], [2.0]]) for _ in units]
    labels = [["s0", "s1"], ["s0", "s1"], ["s0", "s1"], ["s2", "s3"], ["s3", "s4"]]
    target_labels = [["t0", "t1"], ["t0", "t1"], ["t0", "t1"], ["t2", "t3"], ["t3", "t4"]]
    draw = SimulationResult(
        arrays,
        arrays,
        np.ones((5, 1)),
        np.ones((5, 1)),
        np.ones((5, 1)),
        np.zeros(1),
        np.ones(1),
    )
    config = {
        "genes": ["g1"],
        "draw": draw,
        "source_arrays": arrays,
        "target_arrays": arrays,
        "sigma_source": np.ones(1),
        "sigma_target": np.ones(1),
        "estimation_mask": np.ones(1, dtype=bool),
        "design": {
            "anchors": pd.DataFrame({"unit_id": units}),
            "source_replicates": labels,
            "target_replicates": target_labels,
            "n_source": [2] * 5,
            "n_target": [2] * 5,
        },
    }
    monkeypatch.setattr(
        "scripts.phase1_d7._run_dataset",
        lambda *args, **kwargs: [{"method": "B1", "scheme": "LOAO", "r0": 1.0, "r_tilde": 1.0}],
    )
    monkeypatch.setattr("scripts.phase1_d7._score_method", lambda *args: 1.0)
    index_table = pd.DataFrame(
        {
            "draw": np.arange(2000),
            # The selected labels are s0, s0, s1, s2, s2 (and the analogous t labels):
            # u5 is empty, while u1--u4 remain paired.
            "source_indices": ["0|0|1|2|2"] * 2000,
            "target_indices": ["0|0|1|2|2"] * 2000,
        }
    )
    result = _bootstrap_summary(
        config, pd.DataFrame(), pd.DataFrame(), "cl", index_table=index_table
    )
    assert bool(result.loc[0, "computed"])
    assert int(result.loc[0, "discarded"]) == 0


def test_phase1_bootstrap_index_table_is_a_segment_level_matrix() -> None:
    """Check P9b that stream 101 stores one global draw per resample."""
    config = {
        "design": {
            "source_replicates": [["s1", "s2"], ["s1", "s3"]],
            "target_replicates": [["t1", "t2"], ["t1", "t3"]],
        }
    }
    table = _bootstrap_index_table(config, "cl")
    assert len(table) == 2000
    assert set(table.columns) == {"segment", "draw", "source_indices", "target_indices"}
    first = table.iloc[0]
    assert len(str(first["source_indices"]).split("|")) == 3
    assert len(str(first["target_indices"]).split("|")) == 3


def test_bootstrap_reports_not_computed_when_discard_share_is_too_large() -> None:
    """Check P28/P28b's discard threshold and per-statistic result."""
    source = {"u1": {"s1": np.array([[1.0]])}, "u2": {"s2": np.array([[2.0]])}}
    target = {"u1": {"t1": np.array([[1.0]])}, "u2": {"t2": np.array([[2.0]])}}
    result = hierarchical_bootstrap(
        source,
        target,
        lambda left, right: float(
            left[next(iter(left))][1].mean() - right[next(iter(right))][1].mean()
        ),
        rng=np.random.default_rng(3),
        n_boot=10,
        min_train_windows=3,
    )
    assert not result.computed and result.discarded == 10

    calls = 0

    def keep_one_then_discard(
        left: dict[str, tuple[list[str], np.ndarray]],
        right: dict[str, tuple[list[str], np.ndarray]],
    ) -> float:
        """Keep one draw and discard the remaining nine draws."""
        nonlocal calls
        calls += 1
        if calls > 1:
            raise BootstrapDiscard("deliberate discard")
        return float(left["u1"][1].mean() - right["u1"][1].mean())

    partial = hierarchical_bootstrap(
        {
            "u1": {"s1": np.array([[1.0]])},
            "u2": {"s2": np.array([[2.0]])},
            "u3": {"s3": np.array([[3.0]])},
        },
        {
            "u1": {"t1": np.array([[1.0]])},
            "u2": {"t2": np.array([[2.0]])},
            "u3": {"t3": np.array([[3.0]])},
        },
        keep_one_then_discard,
        rng=np.random.default_rng(3),
        n_boot=10,
        min_train_windows=1,
    )
    assert not partial.computed and partial.discarded == 9


def test_bootstrap_discard_is_scoped_to_scheme_and_statistic() -> None:
    """P28b: tc LOCO losses are scoped away from a valid leave-stage result."""
    units = ["U0022", "U0060", "U0071", "U0079", "U0100", "U0001", "U0097", "U0098"]
    tc_anchors = pd.DataFrame(
        {
            "unit_id": units,
            "clade": ["ABal|ABar", "C", "E", "MS", "P3", "pre", "pre", "pre"],
            "stage": ["1", "2", "4", "8", "8", "1", "2", "4"],
            "batch": ["b1"] * len(units),
        }
    )
    loco_folds = folds("LOCO", tc_anchors, segment="tc")
    assert [fold.test for fold in loco_folds] == [
        ("U0022",),
        ("U0060",),
        ("U0071",),
        ("U0079",),
        ("U0100",),
    ]
    source = {unit: {f"s{i}": np.asarray([[float(i)]]) for i in range(10)} for unit in units}
    target = {
        unit: {f"t{i}": np.asarray([[float(i)]]) for i in range(3 if unit == "U0022" else 10)}
        for unit in units
    }

    def loco_statistic(
        left: dict[str, tuple[list[str], np.ndarray]],
        right: dict[str, tuple[list[str], np.ndarray]],
    ) -> float:
        """Require all three Cole embryos used by the tc LOCO test window."""
        del left
        if "U0022" not in right:
            raise BootstrapDiscard("tc LOCO test window lost a Cole embryo")
        if set(right["U0022"][1][:, 0]) != {0.0, 1.0, 2.0}:
            raise BootstrapDiscard("tc LOCO test window lost a Cole embryo")
        return float(right["U0022"][1].mean())

    def stage_statistic(
        left: dict[str, tuple[list[str], np.ndarray]],
        right: dict[str, tuple[list[str], np.ndarray]],
    ) -> float:
        """Represent a valid leave-stage-out statistic on the same resample."""
        return float(np.mean([right[key][1].mean() - left[key][1].mean() for key in left]))

    loco = hierarchical_bootstrap(
        source,
        target,
        loco_statistic,
        rng=np.random.default_rng([11, 1, 0, 0, 20261115]),
        n_boot=10,
        min_train_windows=1,
    )
    stage = hierarchical_bootstrap(
        source,
        target,
        stage_statistic,
        rng=np.random.default_rng([11, 1, 0, 0, 20261115]),
        n_boot=10,
        min_train_windows=1,
    )
    assert loco.discarded > 0
    assert stage.computed and stage.discarded == 0
    two_window = hierarchical_bootstrap(
        {"u1": {"s1": np.array([[1.0]])}, "u2": {"s2": np.array([[2.0]])}},
        {"u1": {"t1": np.array([[1.0]])}, "u2": {"t2": np.array([[2.0]])}},
        lambda left, right: float(
            left[next(iter(left))][1].mean() - right[next(iter(right))][1].mean()
        ),
        rng=np.random.default_rng(4),
        n_boot=1,
        min_train_windows=1,
    )
    assert two_window.computed and two_window.discarded == 0


def test_interpolation_e2prime_and_hab_use_fixed_models() -> None:
    """Check P10, P26, and the H-AB least-squares position."""
    earlier = np.array([[0.0, 2.0]])
    later = np.array([[3.0, 5.0]])
    assert LAMBDA_24 == pytest.approx(11.0 / 30.0)
    expected = (1.0 - 11.0 / 30.0) * earlier + (11.0 / 30.0) * later
    np.testing.assert_allclose(interpolate_24(earlier, later), expected)
    assert e2prime(expected, expected, np.ones(2)) == pytest.approx(0.0)
    assert hab_position(
        np.array([[1.0, 2.0], [1.0, 2.0]]),
        np.repeat(earlier, 2, axis=0),
        np.repeat(later, 2, axis=0),
    ) == pytest.approx(1.0 / 6.0)


def test_hab_drops_non_cl_evaluation_genes() -> None:
    """Check P31/M52's H-AB evaluation mask."""
    predictions = np.array([[1.0, 100.0], [2.0, 100.0]])
    earlier = np.array([[0.0, 0.0], [0.0, 0.0]])
    later = np.array([[3.0, 300.0], [3.0, 300.0]])
    assert hab_position(
        predictions, earlier, later, evaluation_mask=np.array([True, False])
    ) == pytest.approx(0.5)


def test_hab_uses_only_the_supplied_evaluation_mask() -> None:
    """Check P31/M52's H-AB fit does not borrow a non-evaluation gene."""
    predictions = np.array([[1.0, 100.0], [2.0, 100.0]])
    earlier = np.zeros((2, 2))
    later = np.array([[3.0, 300.0], [3.0, 300.0]])
    assert hab_position(
        predictions, earlier, later, evaluation_mask=np.array([True, False])
    ) == pytest.approx(0.5)


def test_v9_and_v6_follow_the_point_and_distinct_position_rules() -> None:
    """Check P12 and P22's maximum drift and tied-peak alignment rules."""
    changes = pd.DataFrame(
        {
            "embryo": ["e1", "e1", "e2", "e2"],
            "gene": ["g1", "g2", "g1", "g2"],
            "delta": [1.0, 1.0, 0.5, 0.5],
        }
    )
    result = v9(changes, np.ones(2), threshold=0.75)
    assert result.value == pytest.approx(1.0)
    assert result.per_embryo["e1"] > result.per_embryo["e2"]
    assert not result.passes

    # §1/§6: V9_MAX is 0.25 and the point rule is V9 <= V9_MAX, so V9 = V9_MAX passes.
    assert V9_MAX == 0.25
    at_max = changes.assign(delta=changes["delta"] / 4.0)
    assert v9(at_max, np.ones(2)).value == 0.25
    assert v9(at_max, np.ones(2)).passes
    assert not v9(at_max.assign(delta=at_max["delta"] * 1.01), np.ones(2)).passes

    frame = pd.DataFrame(
        {
            "gene": ["g1", "g1", "g1", "g2", "g2", "g2", "g3", "g3", "g3", "g3", "g4", "g4", "g4"],
            "group": ["AB"] * 6 + ["C"] * 4 + ["AB"] * 3,
            "unit_id": ["u1", "u2", "u3", "u1", "u2", "u3", "u1", "u2", "u3", "u4", "z", "a", "b"],
            "axis": [1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 1.0, 2.0, 2.0, 1.0, 2.0, 3.0],
            "value_b0": [1.0, 3.0, 3.0, 1.0, 2.0, 1.0, 1.0, 2.0, 3.0, 4.0, 1.0, 1.0, 1.0],
            "value_b1": [2.0, 4.0, 4.0, 2.0, 3.0, 2.0, 2.0, 3.0, 4.0, 5.0, 2.0, 2.0, 2.0],
        }
    )
    positions = v6_positions(frame, "value_b0")
    assert positions["AB"]["g1"] == pytest.approx(2.0)
    assert positions["AB"]["g2"] == pytest.approx(2.0)
    assert positions["AB"]["g4"] == pytest.approx(1.0)
    assert "C" not in positions
    alignment = v6_alignment(positions, positions)
    assert alignment == pytest.approx(1.0)
    assert (
        v6_alignment(
            {"AB": {"g": 1.0}},
            {"AB": {"g": 3.0}},
            group_positions={"AB": (1.0, 2.0, 3.0)},
        )
        == 0.0
    )


def _v6_hand_inputs(
    axes: dict[str, list[float]] | None = None,
) -> tuple[dict[str, object], dict[str, np.ndarray], dict[str, list[float]], pd.DataFrame]:
    """One cl segment with AB windows w1-w3 (axis 1, 2, 3) and an MS window w4 (axis 3).

    Genes c1, n, c2. c1 and c2 are V6 candidates; n is not. u is a candidate not
    expressed in cl. The observed target peaks every gene at w1 within AB; w4 is the
    overall maximum, so a peak taken across groups would land on MS.
    """
    target = np.array([[5.0, 5.0, 5.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [9.0, 9.0, 9.0]])
    b0 = np.array([[0.0, 5.0, 0.0], [5.0, 0.0, 0.0], [0.0, 0.0, 5.0], [9.0, 9.0, 9.0]])
    config = {
        "genes": ["c1", "n", "c2"],
        "draw": SimpleNamespace(target_means=target),
        "design": {
            "anchors": pd.DataFrame(
                {"unit_id": ["w1", "w2", "w3", "w4"], "group": ["AB", "AB", "AB", "MS"]}
            )
        },
    }
    predictions = {"B0": b0, "B1": b0 + 1.0, "B1g": 2.0 * b0}
    groups = pd.DataFrame(
        {
            "wbgene": ["c1", "n", "c2", "u"],
            "eval_reason": ["v6_candidate", "held_out", "v6_candidate", "v6_candidate"],
            "expressed_tc": ["true"] * 4,
            "expressed_cl": ["true", "true", "true", "false"],
        }
    )
    default = {"w1": [1.0], "w2": [2.0], "w3": [3.0], "w4": [3.0]}
    return config, predictions, axes or default, groups


def test_v6_rows_align_each_method_with_the_observed_target_by_hand() -> None:
    """P36 (g), C6-C8: V6 genes, the target reference and the B-family note by hand.

    Within AB the target peaks at axis 1 for every gene. B0 peaks c1 at 2 (adjacent:
    aligned) and c2 at 3 (two steps away: not aligned), so the share is 1/2. The
    non-candidate n peaks at 1; counted, it would raise the share to 2/3. B1 and B1g are
    increasing maps of B0, so they repeat B0's peaks.
    """
    config, predictions, axes, groups = _v6_hand_inputs()
    rows = pd.DataFrame(_v6_rows("cl", config, predictions, axes, groups))
    assert set(rows["method"]) == {"B0", "B1", "B1g"}
    assert set(rows["group"]) == {"AB"}
    assert rows["status"].eq("computed").all()
    assert rows["gene_count"].eq(2).all() and rows["genes_excluded"].eq(1).all()
    for _, method_rows in rows.groupby("method"):
        by_gene = method_rows.set_index("gene")
        assert sorted(by_gene.index) == ["c1", "c2"]
        assert by_gene["peak_axis"].to_dict() == {"c1": 2.0, "c2": 3.0}
        assert by_gene["target_peak_axis"].eq(1.0).all()
        assert by_gene["aligned"].to_dict() == {"c1": True, "c2": False}
        assert by_gene["alignment"].to_numpy() == pytest.approx(0.5)
        assert by_gene["group_positions"].eq("1.0|2.0|3.0").all()
    assert rows["b_family_identical"].all()

    # A B1g that peaks c2 at axis 1 is aligned on both genes and breaks the B-family note.
    changed = dict(predictions)
    changed["B1g"] = predictions["B1g"].copy()
    changed["B1g"][0, 2] = 20.0
    rows = pd.DataFrame(_v6_rows("cl", config, changed, axes, groups))
    assert rows.loc[rows["method"].eq("B1g"), "alignment"].to_numpy() == pytest.approx(1.0)
    assert rows.loc[rows["method"].eq("B0"), "alignment"].to_numpy() == pytest.approx(0.5)
    assert not rows["b_family_identical"].any()


def test_v6_rows_are_not_computable_without_a_qualifying_group() -> None:
    """§9: a group needs 3 distinct finite axis positions; w3 without one leaves AB with 2."""
    config, predictions, _, groups = _v6_hand_inputs()
    axes = {"w1": [1.0], "w2": [2.0], "w3": [], "w4": [3.0]}
    rows = _v6_rows("cl", config, predictions, axes, groups)
    assert rows == [
        {"segment": "cl", "status": "not_computable", "gene_count": 2, "genes_excluded": 1}
    ]


def test_v6_rows_reject_an_expressed_candidate_the_segment_lacks() -> None:
    """No fallback: in tc, u is an expressed V6 candidate with no tc values."""
    config, predictions, axes, groups = _v6_hand_inputs()
    with pytest.raises(DataContractError, match="V6 genes have no tc values"):
        _v6_rows("tc", config, predictions, axes, groups)


def test_phase1_driver_does_not_fallback_when_lobo_inputs_are_missing(tmp_path: Path) -> None:
    """P13/R5.9-8: the Phase 1 driver names missing LOBO inputs instead of substituting."""
    _phase1_fixture_root(tmp_path)
    (tmp_path / "anchors/observations_large.tsv").unlink()
    from scripts.phase1_d7 import run

    with pytest.raises(DataContractError, match="LOBO refit input is missing"):
        run(tmp_path)


def test_lobo_eligibility_rebuild_names_missing_large_observations(tmp_path: Path) -> None:
    """FR5-1.7/R5.9-8: the eligibility step does not skip a missing input."""
    root = _phase1_fixture_root(tmp_path)
    (root / "anchors/observations_large.tsv").unlink()
    with pytest.raises(DataContractError, match="observations_large.tsv"):
        _rebuild_lobo_eligibility(root)


def test_phase1_driver_completes_on_the_known_answer_root(tmp_path: Path) -> None:
    """P36: run() writes every §12 table on one layout-faithful hand-sized root."""
    root = _phase1_fixture_root(tmp_path)
    output = run(root)
    phase1 = output.parent
    expected = {
        "d7_results.tsv",
        "d7_summary.tsv",
        "bootstrap_index_matrix.tsv",
        "bootstrap.tsv",
        "descriptives.tsv",
        "contrasts.tsv",
        "v9.tsv",
        "late_gene_rules.tsv",
        "bracket_rows.tsv",
        "borrowing_check.tsv",
        "lobo_eligibility.tsv",
        "e2prime.tsv",
        "h_ab.tsv",
        "v6.tsv",
        "phase3.tsv",
        "phase1_summary.tsv",
        "strata.tsv",
        "sensitivity_tier.tsv",
        "silent_share.tsv",
        "d7_conclusion.tsv",
    }
    assert expected == {path.name for path in phase1.glob("*.tsv")}
    schemas = {
        "d7_results.tsv": (
            27,
            [
                "method",
                "segment",
                "scheme",
                "r_raw",
                "r_tilde",
                "r0",
                "p_star",
                "out_of_range",
                "no_p",
                "d2",
                "sum_d2",
                "sum_v",
                "jackknife_lo",
                "jackknife_hi",
                "jackknife_se",
                "adverse_valid",
                "deciding",
                "sufficient",
                "clearly_insufficient",
                "category",
                "reason",
                "fold",
                "n_batches_not_computed",
                "d2_q99",
                "gene_count",
                "genes_excluded",
            ],
        ),
        "d7_summary.tsv": (
            21,
            [
                "segment",
                "method",
                "scheme",
                "n_rows",
                "mean_r_tilde",
                "n_no_p",
                "out_of_range",
                "category",
                "reason",
                "deciding",
            ],
        ),
        "bootstrap_index_matrix.tsv": (
            4000,
            ["segment", "draw", "source_indices", "target_indices"],
        ),
        "bootstrap.tsv": (
            2,
            [
                "segment",
                "statistic",
                "lo",
                "hi",
                "discarded",
                "n_boot",
                "computed",
                "status",
                "reason",
            ],
        ),
        "descriptives.tsv": (
            198,
            [
                "segment",
                "method",
                "scheme",
                "stratum",
                "statistic",
                "estimate",
                "jackknife_lo",
                "jackknife_hi",
                "jackknife_se",
                "bootstrap_lo",
                "bootstrap_hi",
                "bootstrap_discarded",
                "bootstrap_n",
                "bootstrap_computed",
                "n_terms",
                "gene_count",
                "genes_excluded",
            ],
        ),
        "contrasts.tsv": (
            8,
            [
                "segment",
                "scheme",
                "statistic",
                "estimate",
                "jackknife_lo",
                "jackknife_hi",
                "jackknife_se",
                "bootstrap_lo",
                "bootstrap_hi",
                "bootstrap_discarded",
                "bootstrap_n",
                "bootstrap_computed",
                "gene_count",
                "status",
                "reason",
                "genes_excluded",
            ],
        ),
        "strata.tsv": (
            78,
            [
                "segment",
                "method",
                "scheme",
                "stratum",
                "gene_count",
                "genes_excluded",
                "r0",
                "r_tilde",
                "jackknife_lo",
                "jackknife_hi",
                "jackknife_se",
                "status",
                "reason",
                "label",
            ],
        ),
        "silent_share.tsv": (
            # cl: 5 LOAO, 4 LOCO and 2 LOBO folds; tc: 5 LOAO, 4 LOCO and 4 stage folds.
            24,
            [
                "segment",
                "scheme",
                "fold",
                "n_windows",
                "n_pairs",
                "n_silent",
                "silent_share",
                "gene_count",
            ],
        ),
        "sensitivity_tier.tsv": (
            1,
            [
                "segment",
                "anchor_set",
                "method",
                "scheme",
                "n_windows",
                "n_source_labels",
                "n_target_labels",
                "gene_count",
                "genes_excluded",
                "p_star",
                "r0",
                "out_of_range",
                "d2",
                "r_tilde",
                "jackknife_lo",
                "jackknife_hi",
                "jackknife_se",
                "status",
                "reason",
            ],
        ),
        "v9.tsv": (
            20,
            [
                "segment",
                "embryo",
                "v9_e",
                "v9",
                "median",
                "passes",
                "gene_count",
                "genes_excluded",
            ],
        ),
        "late_gene_rules.tsv": (
            1,
            [
                "wbgene",
                "stratum",
                "flag",
                "excluded",
                "gene_count",
                "level",
                "decile",
                "gamma_bar",
                "ell_bar",
                "m_s",
                "gamma_hat_br",
                "v_br",
                "gamma_star_br",
                "tau2_br",
                "offset",
            ],
        ),
        "bracket_rows.tsv": (
            9,
            [
                "cell",
                "tintori_label",
                "earlier",
                "later",
                "n_complete_cole15",
                "n_complete_cole28",
                "used",
                "unit_id",
            ],
        ),
        "borrowing_check.tsv": (
            2,
            [
                "segment",
                "scheme",
                "method",
                "n_genes",
                "n_genes_excluded",
                "sum_d2",
                "sum_v",
                "r_raw",
                "r0",
                "r_tilde",
                "out_of_range",
                "status",
                "reason",
            ],
        ),
        "e2prime.tsv": (
            2,
            [
                "segment",
                "r_e2prime",
                "status",
                "r0",
                "r_tilde",
                "jackknife_se",
                "jackknife_lo",
                "jackknife_hi",
                "category",
            ],
        ),
        "h_ab.tsv": (
            3,
            [
                "segment",
                "lambda_hat",
                "status",
                "unit_id",
                "jackknife_lo",
                "jackknife_hi",
                "jackknife_se",
                "nearer",
                "top_contributors",
                "maternal_genes",
                "zygotic_genes",
            ],
        ),
        "v6.tsv": (
            2,
            [
                "segment",
                "method",
                "group",
                "gene",
                "peak_axis",
                "target_peak_axis",
                "aligned",
                "group_positions",
                "alignment",
                "b_family_identical",
                "status",
                "gene_count",
                "genes_excluded",
            ],
        ),
        "phase3.tsv": (
            1,
            [
                "primary",
                "benchmark",
                "z_m",
                "contrast_b1g_minus_b1",
                "cl_category",
                "cl_reason",
                "status",
                "reason",
            ],
        ),
        "d7_conclusion.tsv": (
            3,
            ["segment", "category", "reason", "deciding_method", "deciding_scheme"],
        ),
        "phase1_summary.tsv": (
            27,
            [
                "method",
                "segment",
                "scheme",
                "r_raw",
                "r_tilde",
                "r0",
                "p_star",
                "out_of_range",
                "no_p",
                "d2",
                "sum_d2",
                "sum_v",
                "jackknife_lo",
                "jackknife_hi",
                "jackknife_se",
                "adverse_valid",
                "deciding",
                "sufficient",
                "clearly_insufficient",
                "category",
                "reason",
                "fold",
                "n_batches_not_computed",
                "d2_q99",
                "gene_count",
                "genes_excluded",
            ],
        ),
        "lobo_eligibility.tsv": (
            300,
            [
                "unit_id",
                "stage_a",
                "obs_id",
                "batch",
                "large_time",
                "label_set",
                "eligible_a",
                "eligible_b",
                "reason_b",
                "failing_cells_b",
                "band_l",
                "band_u",
            ],
        ),
    }
    for name, (n_rows, columns) in schemas.items():
        frame = pd.read_csv(phase1 / name, sep="\t", keep_default_na=False)
        assert frame.shape == (n_rows, len(columns))
        assert frame.columns.tolist() == columns

    # §6 on this root: each Cole embryo is labelled by its own segment, and the V9
    # genes are g1 and g2; "late" is held out in cl but has no tc primary anchor.
    v9_rows = pd.read_csv(phase1 / "v9.tsv", sep="\t", dtype={"embryo": str})
    assert v9_rows["segment"].value_counts().to_dict() == {"tc": 10, "cl": 10}
    assert v9_rows["gene_count"].eq(2).all()
    # §9 on this root: no gene is a V6 candidate, so each segment has one
    # not_computable row and no B-family rows.
    v6_rows = pd.read_csv(phase1 / "v6.tsv", sep="\t", keep_default_na=False)
    assert v6_rows[["segment", "status", "gene_count"]].values.tolist() == [
        ["cl", "not_computable", 0],
        ["tc", "not_computable", 0],
    ]

    cl_decision = _decision_availability(
        pd.read_csv(root / "prereg0d1/availability.tsv", sep="\t"), "cl"
    )
    tc_decision = _decision_availability(
        pd.read_csv(root / "prereg0d1/availability.tsv", sep="\t"), "tc"
    )
    cl_cell = decision_cell((0.2, 0.2, -0.1), cl_decision)
    tc_cell = decision_cell((0.2, 0.2, -0.1), tc_decision)
    assert cl_cell.sufficient and not tc_cell.sufficient
    d7 = pd.read_csv(phase1 / "d7_results.tsv", sep="\t", keep_default_na=False)
    cl_b1_loao = d7.loc[
        (d7["method"] == "B1") & (d7["segment"] == "cl") & (d7["scheme"] == "LOAO")
    ].iloc[0]
    # The fixture makes cl source and target pseudobulks equal.  Thus B1's jackknife
    # interval is [0, 0], within 1 + 0.25, and the cl cell makes the hand category
    # Plan A is sufficient; reading tc's unavailable cell would give Insufficient evidence.
    assert cl_b1_loao["category"] == "Plan A is sufficient"

    # P36 (h) and M81: the D7 descriptives are written for LOAO only (J19), pooled over
    # the folds (C20): one row per segment, method, stratum (all and ten deciles) and
    # statistic. "all" holds the primary genes: cl 3 of 3 held-out genes, tc 2 of 3.
    descriptives = pd.read_csv(phase1 / "descriptives.tsv", sep="\t", keep_default_na=False)
    assert set(descriptives["scheme"]) == {"LOAO"}
    assert descriptives.groupby(["segment", "method"]).size().eq(33).all()
    pooled = descriptives.loc[descriptives["stratum"].eq("all")]
    counts = pooled.groupby("segment")[["gene_count", "genes_excluded"]].first()
    assert counts.loc["cl"].tolist() == [3, 0] and counts.loc["tc"].tolist() == [2, 1]
    assert pooled.loc[pooled["segment"].eq("tc"), "n_terms"].eq(5 * 2).all()
    # §4.6: B1 vs B0 is R~_B0 - R~_B1, from d7_results' own R~. In tc B1 beats B0.
    contrasts = pd.read_csv(phase1 / "contrasts.tsv", sep="\t", keep_default_na=False)
    r_tilde = pd.to_numeric(d7.set_index(["segment", "scheme", "method"])["r_tilde"])
    sanity = contrasts.loc[contrasts["statistic"].eq("B0_minus_B1")]
    assert len(sanity) == 4
    for row in sanity.itertuples(index=False):
        expected = (
            r_tilde[(row.segment, row.scheme, "B0")] - r_tilde[(row.segment, row.scheme, "B1")]
        )
        assert float(row.estimate) == pytest.approx(expected)
    tc_loao = sanity.loc[sanity["segment"].eq("tc") & sanity["scheme"].eq("LOAO"), "estimate"]
    # §4.6 strata (C16): each stratum keeps its method's LOAO R0 from d7_results. On
    # this root "late" is cl's one late_tc gene, and no gene is a negative control.
    strata = pd.read_csv(phase1 / "strata.tsv", sep="\t", keep_default_na=False)
    loao_r0 = d7.loc[d7["scheme"].eq("LOAO")].set_index(["segment", "method"])["r0"]
    for row in strata.itertuples(index=False):
        assert float(row.r0) == pytest.approx(float(loao_r0[(row.segment, row.method)]))
    late_rows = strata.loc[strata["stratum"].eq("late_tc")].set_index(["segment", "method"])
    assert late_rows.loc[("cl", "B1"), "gene_count"] == 1
    assert late_rows.loc[("tc", "B1"), "gene_count"] == 0
    assert strata.loc[strata["stratum"].eq("negative_control"), "status"].eq("empty").all()
    # Gene counts (C17, R5.17-1): D7's pool is the held-out genes. On this root cl
    # enters all 3; tc enters 2 and excludes "late", which is not tc-expressed.
    counts = d7.groupby("segment")[["gene_count", "genes_excluded"]].agg(set)
    assert counts.loc["cl"].tolist() == [{3}, {0}] and counts.loc["tc"].tolist() == [{2}, {1}]
    assert contrasts.groupby("segment")["genes_excluded"].agg(set).to_dict() == {
        "cl": {0},
        "tc": {1},
    }
    # §4.1's silent share (C19): one row per scored fold; the pairs are (held-out window,
    # primary gene). Every cl window here is at stage 15, so cl's stage scheme scores no
    # fold, as in D7.
    silent = pd.read_csv(phase1 / "silent_share.tsv", sep="\t", keep_default_na=False)
    assert set(silent.loc[silent["segment"].eq("cl"), "scheme"]) == {"LOAO", "LOCO", "LOBO"}
    assert set(silent.loc[silent["segment"].eq("tc"), "scheme"]) == {"LOAO", "LOCO", "stage"}
    assert (silent["n_pairs"] == silent["n_windows"] * silent["gene_count"]).all()
    # §4.6 tier (C15): cl's with_sensitivity tier, scored with its own R0 (4.0).
    tier = pd.read_csv(phase1 / "sensitivity_tier.tsv", sep="\t", keep_default_na=False)
    assert tier.iloc[0]["status"] == "computed"
    assert float(tier.iloc[0]["r0"]) == pytest.approx(4.0)
    assert float(tc_loao.iloc[0]) == pytest.approx(3.208633442 - 1.181621249)

    # P36(f), §7 on this root, from its own pseudobulk tables. In tc, g1 and g2 are
    # the estimation and the evaluation genes, both cl-expressed; "late" is late_tc.
    def window_means(name: str, segment: str, genes: list[str]) -> np.ndarray:
        anchors = pd.read_csv(root / "expr0c2/anchor_sets.tsv", sep="\t")
        units = anchors.loc[anchors["segment"].eq(segment), "unit_id"].astype(str)
        table = pd.read_csv(root / "expr0c2" / name, sep="\t", dtype={"replicate": str})
        return np.array(
            [table.loc[table["unit_id"].eq(unit), genes].to_numpy(float).mean(0) for unit in units]
        )

    x_tc = window_means("pseudobulk_tc_tintori.tsv", "tc", ["g1", "g2"])
    z_tc = window_means("pseudobulk_tc_cole.tsv", "tc", ["g1", "g2"])
    gamma_tc = z_tc.mean(0) - x_tc.mean(0)
    ell_tc = np.log((z_tc.std(0, ddof=1) + SCALE_EPS) / (x_tc.std(0, ddof=1) + SCALE_EPS))
    levels = window_means("pseudobulk_cl_cole.tsv", "cl", ["g1", "g2", "late"]).mean(0)
    # Two estimation levels: b_1..b_9 are the linear quantiles of {level g1, level g2}.
    low, high = sorted(levels[:2])
    breakpoints = [low + k / 10 * (high - low) for k in range(1, 10)]
    decile = 1 + sum(levels[2] > point for point in breakpoints)
    in_decile = [1 + sum(level > point for point in breakpoints) == decile for level in levels[:2]]
    late = pd.read_csv(phase1 / "late_gene_rules.tsv", sep="\t").iloc[0]
    assert late["wbgene"] == "late" and late["flag"] == "bracket_offset"
    assert late["level"] == pytest.approx(levels[2])
    assert late["decile"] == decile
    assert late["gamma_bar"] == pytest.approx(gamma_tc[in_decile].mean())
    assert late["ell_bar"] == pytest.approx(ell_tc[in_decile].mean())

    # The bracket map. Each fixture embryo is one single-cell library, so its value for
    # a state or unit is that observation's log1p CP10k. The library also holds the two
    # zero-count genes, which change no value; the map uses the first three genes.
    def per_embryo(dataset: str, obs_ids: list[str]) -> tuple[list[str], np.ndarray]:
        adata = anndata.read_h5ad(root / "h5ad" / f"{dataset}.h5ad")
        counts = np.asarray(adata.X, dtype=float)[adata.obs_names.get_indexer(obs_ids)]
        return obs_ids, np.log1p(1e4 * counts / counts.sum(axis=1, keepdims=True))[:, :3]

    cole_states = {
        f"{stage}:{cell}": per_embryo("cole", [f"br_{cell}_{stage}_{r}" for r in range(2)])
        for cell in ("ABal", "ABar")
        for stage in ("15", "28")
    }
    cole_states["15:Ea"] = per_embryo("cole", [f"ea_15_{r}" for r in range(3)])
    cole_states["28:Ea"] = per_embryo("cole", [f"ea_28_{r}" for r in range(4)])
    tintori_units = {
        unit: per_embryo("tintori", [f"br_t_{label}_{r}" for r in range(4)])
        for unit, label in (("U0008", "ABalx"), ("U0028", "ABarx"), ("U0073", "Ea"))
    }
    bracket_rows = (
        [("15:ABal", "28:ABal", "U0008")] * 4
        + [("15:ABar", "28:ABar", "U0028")] * 4
        + [("15:Ea", "28:Ea", "U0073")]
    )
    # m_S: B1_tc's own for g1 and g2; for "late", the mean over the tc primary windows of
    # each window's replicate mean. "late" is not tc-expressed, so, as in the real files,
    # the tc pseudobulk tables do not carry it, and its values come from the h5ad file.
    tc_cells = ["P0", "ABal|ABar", "C", "E", "MS"]
    m_late = float(
        np.mean(
            [
                per_embryo("tintori", [f"tc_t_{cell}_{r}" for r in range(2)])[1][:, 2].mean()
                for cell in tc_cells
            ]
        )
    )
    estimation_deciles = [1 + sum(level > point for point in breakpoints) for level in levels[:2]]
    gamma_bar = np.full(10, np.nan)
    ell_bar = np.full(10, np.nan)
    for index, gene_decile in enumerate(estimation_deciles):
        gamma_bar[gene_decile - 1] = gamma_tc[index]
        ell_bar[gene_decile - 1] = ell_tc[index]
    expected = bracket_offset(
        bracket_rows,
        cole_states,
        tintori_units,
        np.array([*x_tc.mean(0), m_late]),
        ell_bar,
        np.array([*estimation_deciles, decile]),
        np.array([True, True, False]),
        gamma_bar=gamma_bar,
        lambda_24=11.0 / 30.0,
    )
    assert late["m_s"] == pytest.approx(m_late)
    assert late["gamma_hat_br"] == pytest.approx(expected.gamma_hat[2])
    assert late["v_br"] == pytest.approx(expected.variance[2])
    assert late["tau2_br"] == pytest.approx(expected.tau2_br)
    assert late["gamma_star_br"] == pytest.approx(expected.gamma_star[2])
    assert late["offset"] == pytest.approx(expected.gamma_star[2])
    listing = pd.read_csv(phase1 / "bracket_rows.tsv", sep="\t")
    assert listing["used"].tolist() == [True] * 9
    assert listing["unit_id"].tolist() == ["U0008"] * 4 + ["U0028"] * 4 + ["U0073"]
    borrowing = pd.read_csv(phase1 / "borrowing_check.tsv", sep="\t").set_index("method")
    assert borrowing["n_genes"].tolist() == [2, 2]
    assert borrowing["n_genes_excluded"].tolist() == [0, 0]
    tc_b1_loao = d7.loc[
        (d7["method"] == "B1") & (d7["segment"] == "tc") & (d7["scheme"] == "LOAO")
    ].iloc[0]
    # Every tc evaluation gene is cl-expressed here, so the B1 row is B1's tc LOAO row.
    assert borrowing.loc["B1", "r_raw"] == pytest.approx(float(tc_b1_loao["r_raw"]))
    assert borrowing.loc["B1", "r0"] == pytest.approx(float(tc_b1_loao["r0"]))
    assert borrowing.loc["borrowed", "r0"] == pytest.approx(float(tc_b1_loao["r0"]))

    # P36(c), G3: E2-prime is normalized by e2prime_r0.tsv (4.0), not by r0.tsv (1.0).
    e2 = pd.read_csv(phase1 / "e2prime.tsv", sep="\t", keep_default_na=False)
    e2_tc = e2.loc[e2["segment"] == "tc"].iloc[0]
    assert e2_tc["status"] == "computed"
    assert float(e2_tc["r0"]) == 4.0
    assert float(e2_tc["r_tilde"]) == pytest.approx(float(e2_tc["r_e2prime"]) / 4.0)
    assert e2_tc["category"] == e2prime_category(
        float(e2_tc["jackknife_lo"]), float(e2_tc["jackknife_hi"])
    )
    assert e2.loc[e2["segment"] == "cl", "status"].tolist() == ["not_applicable"]

    lobo = d7.loc[(d7["method"] == "B1") & (d7["segment"] == "cl") & (d7["scheme"] == "LOBO")]
    assert set(lobo["fold"]) == {"b1", "b2", "pooled"}
    batch_rows = lobo.loc[lobo["fold"].isin(["b1", "b2"])].set_index("fold")
    pooled = lobo.loc[lobo["fold"] == "pooled"].iloc[0]
    all_anchor = d7.loc[
        (d7["method"] == "B1") & (d7["segment"] == "cl") & (d7["scheme"] == "LOAO")
    ].iloc[0]
    # Hand value 1, from the root's construction: r0.tsv sets R0 = 2.0 for cl/LOBO
    # at every lattice point, so R0_LOBO(p*) = 2.0 wherever p* falls.
    r0_lobo = 2.0
    for _, row in lobo.iterrows():
        # Every batch fold uses the all-anchor h, so its p* is the all-anchor p*.
        p_star = ast.literal_eval(str(row["p_star"]))
        assert p_star == ast.literal_eval(str(all_anchor["p_star"]))
        assert p_star == (0.0, 0.0, -1.0)
        assert float(row["r0"]) == r0_lobo
    # Hand value 2, the rule of spec line 281: each batch row is (ΣD² / ΣV) / R0_LOBO.
    for _, row in batch_rows.iterrows():
        assert float(row["r_tilde"]) == pytest.approx(
            float(row["sum_d2"]) / float(row["sum_v"]) / r0_lobo
        )
    # Hand value 3, pooling: numerators and denominators are summed over the
    # batches, then divided once, then divided by R0_LOBO.
    # The d7 table mixes empty strings into these columns, so cast before summing.
    pooled_d2 = float(batch_rows["sum_d2"].astype(float).sum())
    pooled_v = float(batch_rows["sum_v"].astype(float).sum())
    assert float(pooled["sum_d2"]) == pytest.approx(pooled_d2)
    assert float(pooled["sum_v"]) == pytest.approx(pooled_v)
    assert float(pooled["r_tilde"]) == pytest.approx(pooled_d2 / pooled_v / r0_lobo)
    # The two batches give different ratios, so a mean of ratios is another number.
    assert float(batch_rows["r_tilde"].astype(float).mean()) != pytest.approx(
        float(pooled["r_tilde"])
    )
    # Regression values, not hand values: the batch sums of the run at 8e53a3f on
    # this root. They only guard against unintended change.
    assert float(batch_rows.loc["b1", "sum_d2"]) == pytest.approx(0.01479230367)
    assert float(batch_rows.loc["b1", "sum_v"]) == pytest.approx(0.1397318384)
    assert float(batch_rows.loc["b2", "sum_d2"]) == pytest.approx(0.03299395239)
    assert float(batch_rows.loc["b2", "sum_v"]) == pytest.approx(0.1431882616)

    # Hand-built contrast intervals exercise both Phase 3 branches independently of
    # this root's zero B1g-minus-B1 contrast.
    assert (
        phase3_choice(
            {"lo": -0.4, "hi": -0.1, "jackknife_hi": -0.2, "bootstrap_computed": True}, [], []
        ).primary
        == "B1g"
    )
    assert (
        phase3_choice({"jackknife_hi": -0.2, "bootstrap_computed": False}, [], []).primary == "B1"
    )
    matrix = pd.read_csv(phase1 / "bootstrap_index_matrix.tsv", sep="\t", keep_default_na=False)
    assert matrix.groupby("segment").size().to_dict() == {"cl": 2000, "tc": 2000}
    for segment, design in (
        ("cl", _observed_segment(root, "cl")["design"]),
        ("tc", _observed_segment(root, "tc")["design"]),
    ):
        segment_matrix = matrix.loc[matrix["segment"] == segment].sort_values("draw")
        source_labels = list(
            dict.fromkeys(label for row in design["source_replicates"] for label in row)
        )
        target_labels = list(
            dict.fromkeys(label for row in design["target_replicates"] for label in row)
        )
        for row in segment_matrix.itertuples(index=False):
            source_indices = [int(value) for value in str(row.source_indices).split("|")]
            target_indices = [int(value) for value in str(row.target_indices).split("|")]
            assert len(source_indices) == len(source_labels)
            assert len(target_indices) == len(target_labels)
            assert all(0 <= value < len(source_labels) for value in source_indices)
            assert all(0 <= value < len(target_labels) for value in target_indices)
        # The stream table draws all source labels first, then all target labels.
        rng = np.random.default_rng([101, 0 if segment == "cl" else 1, 0, 0, PREREG_SEED])
        expected_source = rng.integers(0, len(source_labels), size=len(source_labels))
        expected_target = rng.integers(0, len(target_labels), size=len(target_labels))
        first = segment_matrix.iloc[0]
        assert str(first["source_indices"]) == "|".join(map(str, expected_source))
        assert str(first["target_indices"]) == "|".join(map(str, expected_target))

    config = _observed_segment(root, "cl")
    good_source = "0|1|2|3|4|5|6|7|0|1"
    good_target = "0|1"
    bad_source = "0|1|2|3|4|5|0|1|2|3"
    table_one = pd.DataFrame(
        {
            "draw": np.arange(2000),
            "source_indices": [good_source] * 1999 + [bad_source],
            "target_indices": [good_target] * 2000,
        }
    )
    first_bootstrap = _bootstrap_summary(
        config,
        pd.read_csv(root / "prereg0d1/r0.tsv", sep="\t"),
        pd.read_csv(root / "prereg0d1/availability.tsv", sep="\t"),
        "cl",
        index_table=table_one,
    ).iloc[0]
    # Table 1: 1999 draws keep four paired windows and one keeps three, so exactly
    # one draw is discarded. The value of the kept draws is tested, with a spy, in
    # test_phase1_bootstrap_scores_the_remaining_windows_with_full_data_r0.
    assert int(first_bootstrap["discarded"]) == 1
    assert bool(first_bootstrap["computed"])

    table_two = pd.DataFrame(
        {
            "draw": np.arange(2000),
            "source_indices": [good_source] * 999 + [bad_source] * 1001,
            "target_indices": [good_target] * 2000,
        }
    )
    second_bootstrap = _bootstrap_summary(
        config,
        pd.read_csv(root / "prereg0d1/r0.tsv", sep="\t"),
        pd.read_csv(root / "prereg0d1/availability.tsv", sep="\t"),
        "cl",
        index_table=table_two,
    ).iloc[0]
    assert int(second_bootstrap["discarded"]) == 1001
    assert not bool(second_bootstrap["computed"])


def test_phase1_availability_derives_sufficient_from_validity_on_frozen_rows() -> None:
    """P37: both frozen segment lattices are fully valid under the driver rule."""
    from lgi.paths import DERIVED_DIR
    from scripts.prereg0d1 import ELL0_DEC, KAPPA_DEC, TAU_DEC

    frozen = pd.read_csv(
        DERIVED_DIR / "prereg0d1" / "availability.tsv", sep="\t", keep_default_na=False
    )
    original = frozen.copy(deep=True)
    expected_points = set(product(TAU_DEC, KAPPA_DEC, ELL0_DEC))
    assert frozen.loc[frozen["segment"] == "cl", "sufficient"].sum() == 19
    assert frozen.loc[frozen["segment"] == "tc", "sufficient"].sum() == 10
    for segment in ("cl", "tc"):
        derived = _decision_availability(frozen, segment)
        points = set(derived[["tau", "kappa", "ell0"]].itertuples(index=False, name=None))
        assert derived.shape[0] == 36
        assert points == expected_points
        # The frozen row values certify every decision-lattice point under r5.11 D1.
        assert derived["sufficient"].tolist() == [True] * 36
    pd.testing.assert_frame_equal(frozen, original)


def test_phase1_availability_rejects_one_high_validity_vertex() -> None:
    """P37: only cells containing one invalid vertex are unavailable."""
    from scripts.prereg0d1 import ELL0_DEC, KAPPA_DEC, TAU_DEC

    bad_vertex = (1.0, 0.5, 0.0)
    availability = pd.DataFrame(
        [
            {
                "segment": "cl",
                "tau": tau,
                "kappa": kappa,
                "ell0": ell0,
                "validity_upper": 0.06 if (tau, kappa, ell0) == bad_vertex else 0.01,
                "validity_max": 0.05,
                "power_lower": 0.79,
                "sufficient": False,
                "adverse_valid": True,
            }
            for tau, kappa, ell0 in product(TAU_DEC, KAPPA_DEC, ELL0_DEC)
        ]
    )
    derived = _decision_availability(availability, "cl")
    unavailable_cells: set[tuple[int, int, int]] = set()
    expected_cells: set[tuple[int, int, int]] = set()
    for i, (tau_lo, tau_hi) in enumerate(pairwise(TAU_DEC)):
        for j, (kappa_lo, kappa_hi) in enumerate(pairwise(KAPPA_DEC)):
            for k, (ell_lo, ell_hi) in enumerate(pairwise(ELL0_DEC)):
                cell_vertices = {
                    (tau, kappa, ell0)
                    for tau in (tau_lo, tau_hi)
                    for kappa in (kappa_lo, kappa_hi)
                    for ell0 in (ell_lo, ell_hi)
                }
                # The invalid vertex (1, .5, 0) belongs to the 8 cells with its three
                # adjacent intervals: tau [0.5,1]/[1,2], kappa [0,.5]/[.5,1],
                # and ell0 [-1,0]/[0,1].
                if bad_vertex in cell_vertices:
                    expected_cells.add((i, j, k))
                point = (
                    (tau_lo + tau_hi) / 2.0,
                    (kappa_lo + kappa_hi) / 2.0,
                    (ell_lo + ell_hi) / 2.0,
                )
                result = decision_cell(point, derived)
                if not result.sufficient:
                    unavailable_cells.add((i, j, k))
    assert unavailable_cells == expected_cells
    assert len(unavailable_cells) == 8


def test_phase1_bootstrap_scores_the_remaining_windows_with_full_data_r0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P36(k)/M79: a one-window drop is scored on the four kept windows at full-data R0."""
    root = _phase1_fixture_root(tmp_path)
    config = _observed_segment(root, "cl")
    calls: list[tuple[tuple[str, ...], str, str, float]] = []

    def spy(draw, design, segment, scheme, method, sigma_s, sigma_t, mask, r0):
        del draw, sigma_s, sigma_t, mask
        units = tuple(sorted(design["anchors"]["unit_id"].astype(str)))
        calls.append((units, scheme, method, float(r0)))
        # A value that depends on both the window count and R0.
        return 10.0 * len(units) + float(r0)

    monkeypatch.setattr("scripts.phase1_d7._score_method", spy)
    # The cl design has 10 source labels (2 per window, in anchor order) and 2
    # target labels. "0|...|7|0|1" never draws labels 8 and 9, so the last window
    # (U0006, MS) is empty and four windows stay paired. "0|...|5|0|1|2|3" never
    # draws labels 6-9, so two windows are empty and three stay paired.
    good_source = "0|1|2|3|4|5|6|7|0|1"
    bad_source = "0|1|2|3|4|5|0|1|2|3"
    table = pd.DataFrame(
        {
            "draw": np.arange(2000),
            "source_indices": [good_source] * 1999 + [bad_source],
            "target_indices": ["0|1"] * 2000,
        }
    )
    result = _bootstrap_summary(
        config,
        pd.read_csv(root / "prereg0d1/r0.tsv", sep="\t"),
        pd.read_csv(root / "prereg0d1/availability.tsv", sep="\t"),
        "cl",
        index_table=table,
    ).iloc[0]
    # Hand values: 1999 kept draws, each scored once on the same four windows,
    # with the full-data B1 LOAO R0 of the root, which is 1.0 (r0.tsv is 1.0
    # for cl/LOAO at every lattice point). Each score is 10 * 4 + 1.0 = 41.0.
    assert len(calls) == 1999
    assert {units for units, _, _, _ in calls} == {("U0001", "U0002", "U0003", "U0004")}
    assert {(scheme, method) for _, scheme, method, _ in calls} == {("LOAO", "B1")}
    assert {r0 for _, _, _, r0 in calls} == {1.0}
    assert int(result["discarded"]) == 1
    assert bool(result["computed"])
    assert float(result["lo"]) == pytest.approx(41.0)
    assert float(result["hi"]) == pytest.approx(41.0)


def test_bootstrap_resample_status_scopes_each_rule_to_its_scheme() -> None:
    """P28b/M41: one resample is kept by LOCO and discarded by leave-stage-out."""
    anchors = pd.DataFrame(
        {
            "unit_id": ["U0022", "U0060", "U0071", "U0079", "U0100", "U0001", "U0097", "U0098"],
            "clade": ["ABal|ABar", "C", "E", "MS", "P3", "pre", "pre", "pre"],
            "stage": ["1", "2", "4", "8", "8", "1", "2", "4"],
            "batch": ["b1"] * 8,
        }
    )
    # The resample keeps four windows: U0022, U0060, U0071 and U0001.
    kept_units = ["U0022", "U0060", "U0071", "U0001"]
    draw = {unit: (["x"], np.ones((1, 1))) for unit in kept_units}
    # LOCO: the tc folds hold out one founder clade each; the three test windows
    # present here each leave 3 training windows, so no fold trains on fewer than 3.
    kept, loco_discard = _bootstrap_resample_status("LOCO", anchors, draw, draw, segment="tc")
    assert kept == kept_units
    assert not loco_discard
    # Leave-stage-out: stage "1" holds out U0022 and U0001, leaving 2 training
    # windows, which is fewer than 3, so this scheme discards the same resample.
    kept, stage_discard = _bootstrap_resample_status("stage", anchors, draw, draw, segment="tc")
    assert kept == kept_units
    assert stage_discard


# FR5-2c2: the rest of §4.6 and §4.1's silent share.


def _shifted_config(root: Path, segment: str) -> dict[str, object]:
    """Load a root segment and shift its target replicates, so no error term is zero.

    The fixture's cl target equals its source, which would make every B0 error zero.
    """
    config = _observed_segment(root, segment)
    draw = config["draw"]
    rng = np.random.default_rng(29)
    target = [
        np.asarray(values) + rng.normal(0.0, 0.3, size=np.asarray(values).shape)
        for values in draw.target_replicates
    ]
    means = np.asarray([values.mean(axis=0) for values in target])
    config["draw"] = SimulationResult(
        draw.source_replicates, target, draw.source_means, means, means, draw.offsets, draw.scales
    )
    config["target_arrays"] = target
    return config


def test_fold_terms_equal_powersim_on_full_data_and_every_deletion(tmp_path: Path) -> None:
    """R-7 (D19 = B): the driver's terms give powersim's R-tilde, sums and jackknife.

    For B0, B1 and B1g in every scheme the segment scores, the terms reproduce
    ``_score_method_terms`` bit for bit on the full data, after each replicate deletion,
    and on each LOBO refit; the B1 LOAO jackknife bounds equal ``_run_dataset``'s.
    """
    root = _phase1_fixture_root(tmp_path)
    r0 = pd.read_csv(root / "prereg0d1/r0.tsv", sep="\t")
    availability = pd.read_csv(root / "prereg0d1/availability.tsv", sep="\t")
    checked = 0
    for segment in ("cl", "tc"):
        config = _shifted_config(root, segment)
        args = (
            config["sigma_source"],
            config["sigma_target"],
            config["estimation_mask"],
        )
        mask = config["evaluation_mask"]
        draws = {"full": config["draw"]}
        design = config["design"]
        source_labels = sorted({str(v) for row in design["source_replicates"] for v in row})
        target_labels = sorted({str(v) for row in design["target_replicates"] for v in row})
        for side, labels in (("source", source_labels), ("target", target_labels)):
            for label in labels:
                draws[label] = _delete_replicate(config["draw"], config["design"], side, label)
        schemes = ("LOAO", "LOCO", "stage")
        for method in ("B0", "B1", "B1g"):
            for scheme in schemes:
                for draw in draws.values():
                    terms = _fold_terms(
                        draw, config["design"], segment, scheme, method, *args, mask
                    )
                    expected = _score_method_terms(
                        draw, config["design"], segment, scheme, method, *args, 2.0
                    )
                    got = _terms_r_tilde(terms, 2.0)
                    np.testing.assert_array_equal(got, expected)
                    checked += 1
        # The driver's own deletion loop (used by the strata and descriptives).
        loao = _loao_terms(config, segment, mask)
        assert set(loao) == {"full", *source_labels, *target_labels}
        for key, draw in draws.items():
            for method in ("B0", "B1", "B1g"):
                expected = _score_method(
                    draw, config["design"], segment, "LOAO", method, *args, 2.0
                )
                assert _terms_r_tilde(loao[key][method], 2.0)[0] == expected
        record = next(
            item
            for item in _run_dataset(
                config["design"],
                config["draw"],
                *args,
                r0,
                availability.loc[availability["segment"].eq(segment)],
                segment,
                schemes=("LOAO",),
                methods=("B1",),
                with_jackknife=True,
            )
        )
        r0_value = float(record["r0"])
        value = _terms_r_tilde(loao["full"]["B1"], r0_value)[0]
        deletions = {
            label: _terms_r_tilde(loao[label]["B1"], r0_value)[0]
            for label in [*source_labels, *target_labels]
        }
        result = jackknife(value, deletions, source_labels, target_labels)
        assert value == record["r_tilde"]
        assert (result.lo, result.hi) == (record["jackknife_lo"], record["jackknife_hi"])
        assert result.hi > result.lo
    # LOBO: each refit fold, as _score_segment scores it.
    config = _observed_segment(root, "cl")
    args = (config["sigma_source"], config["sigma_target"], config["estimation_mask"])
    for batch, (design, draw) in _lobo_refit_draws(root, config).items():
        for method in ("B0", "B1", "B1g"):
            terms = _fold_terms(
                draw,
                design,
                "cl",
                "LOBO",
                method,
                *args,
                config["evaluation_mask"],
                fold_label=batch,
            )
            expected = _score_method_terms(
                draw, design, "cl", "LOBO", method, *args, 2.0, fold_label=batch
            )
            np.testing.assert_array_equal(_terms_r_tilde(terms, 2.0), expected)
            checked += 1
    assert checked > 100


def test_fold_terms_keep_the_masked_genes_in_powersim_order() -> None:
    """A gene subset of the terms equals the terms over that subset, pooled fold by fold."""
    root_free = SimulationResult(
        [np.array([[1.0, 2.0, 3.0], [1.5, 2.5, 3.5]])] * 4,
        [np.array([[2.0, 1.0, 5.0], [2.5, 1.5, 6.0]])] * 4,
        np.ones((4, 3)),
        np.ones((4, 3)),
        np.ones((4, 3)),
        np.zeros(3),
        np.ones(3),
    )
    design = {
        "anchors": pd.DataFrame(
            {
                "unit_id": ["u1", "u2", "u3", "u4"],
                "group": ["AB", "AB", "C", "C"],
                "clade": ["ABal", "ABar", "C", "E"],
                "stage": ["15", "15", "15", "15"],
                "batch": ["b1", "b2", "b1", "b2"],
            }
        ),
        "n_source": [2] * 4,
        "n_target": [2] * 4,
        "source_replicates": [["s1", "s2"]] * 4,
        "target_replicates": [["t1", "t2"]] * 4,
    }
    sigma = np.ones(3)
    full = _fold_terms(
        root_free, design, "cl", "LOAO", "B0", sigma, sigma, np.ones(3, bool), np.ones(3, bool)
    )
    part = _fold_terms(
        root_free,
        design,
        "cl",
        "LOAO",
        "B0",
        sigma,
        sigma,
        np.ones(3, bool),
        np.array([True, False, True]),
    )
    assert [term.label for term in full] == ["u1", "u2", "u3", "u4"]
    for whole, subset in zip(full, part, strict=True):
        np.testing.assert_array_equal(whole.z[:, [0, 2]], subset.z)
        np.testing.assert_array_equal(whole.variance[:, [0, 2]], subset.variance)
    # B0 by hand: the window means are x = (1.25, 2.25, 3.25) and z = (2.25, 1.25, 5.5),
    # so z - x on genes 1 and 3 is (1, 2.25) in each of the four held-out windows, and
    # V = 1/2 + 1/2 = 1 per term.
    value, sum_d2, sum_v = _terms_r_tilde(part, 1.0)
    assert (sum_d2, sum_v) == (4 * (1.0 + 2.25**2), 8.0)
    assert value == 24.25 / 8.0


def test_fold_terms_score_two_window_folds_with_unequal_sigma_as_powersim() -> None:
    """D19 = B: a fold that trains on two windows is scored, and V keeps each side's sigma.

    Three windows, so every LOAO fold trains on two (powersim skips only below two).
    sigma_target = 2 sigma_source and B1's scale is not 1, so V changes if the two sigma
    are swapped. The terms must give ``_score_method_terms``' R-tilde and sums bit for bit.
    """
    source = [np.array([[1.0, 2.0, 3.0], [1.5, 2.5, 3.5]]) + shift for shift in (0.0, 1.0, 2.0)]
    target = [np.array([[2.0, 1.0, 5.0], [2.6, 1.4, 6.2]]) * scale for scale in (1.0, 1.3, 1.7)]
    draw = SimulationResult(
        source,
        target,
        np.asarray([values.mean(axis=0) for values in source]),
        np.asarray([values.mean(axis=0) for values in target]),
        np.asarray([values.mean(axis=0) for values in target]),
        np.zeros(3),
        np.ones(3),
    )
    design = {
        "anchors": pd.DataFrame(
            {
                "unit_id": ["u1", "u2", "u3"],
                "group": ["AB", "AB", "C"],
                "clade": ["ABal", "ABar", "C"],
                "stage": ["15", "15", "15"],
                "batch": ["b1", "b2", "b1"],
            }
        ),
        "n_source": [2] * 3,
        "n_target": [2] * 3,
        "source_replicates": [["s1", "s2"]] * 3,
        "target_replicates": [["t1", "t2"]] * 3,
    }
    sigma = np.array([0.5, 1.0, 1.5])
    every = np.ones(3, bool)
    for method in ("B0", "B1", "B1g"):
        terms = _fold_terms(draw, design, "cl", "LOAO", method, sigma, 2.0 * sigma, every, every)
        assert [term.label for term in terms] == ["u1", "u2", "u3"]
        expected = _score_method_terms(
            draw, design, "cl", "LOAO", method, sigma, 2.0 * sigma, every, 1.0
        )
        np.testing.assert_array_equal(_terms_r_tilde(terms, 1.0), expected)
        # LOBO, with target replicates labelled by batch: holding out b1 trains on one
        # window and b2 on two; powersim skips a LOBO fold below three training windows,
        # so neither is scored.
        batched = {**design, "target_replicates": [["b1", "b2"]] * 3}
        lobo_terms = _fold_terms(
            draw, batched, "cl", "LOBO", method, sigma, 2.0 * sigma, every, every
        )
        assert lobo_terms == []
        lobo = _score_method_terms(
            draw, batched, "cl", "LOBO", method, sigma, 2.0 * sigma, every, 1.0
        )
        assert np.isnan(lobo).all()


def test_hierarchical_bootstrap_vector_counts_discards_per_component() -> None:
    """D18 = A, R5.17-1: one resampling pass, a percentile interval per component.

    On P9b's three windows with a supplied index matrix: component 0 is the sum of
    target-minus-source window means; component 1 equals it except on draw 1, where it
    is NaN. Draw 2 empties window u3 and raises BootstrapDiscard, which counts against
    both components.
    """
    source, target = _labelled_bootstrap_fixture()

    def statistic(
        left: dict[str, tuple[list[str], np.ndarray]],
        right: dict[str, tuple[list[str], np.ndarray]],
    ) -> np.ndarray:
        if "u3" not in left:
            raise BootstrapDiscard("u3 was emptied")
        value = float(sum(right[unit][1].mean() - left[unit][1].mean() for unit in left))
        return np.array([value, np.nan if calls.append(0) or len(calls) == 2 else value])

    calls: list[int] = []
    index_matrix = {
        "source": [[0, 1, 2], [2, 1, 0], [0, 0, 0], [1, 1, 1]],
        "target": [[0, 1, 2], [2, 1, 0], [0, 0, 0], [1, 1, 1]],
    }
    results = hierarchical_bootstrap_vector(
        source,
        target,
        statistic,
        n_components=2,
        rng=np.random.default_rng(3),
        n_boot=4,
        index_matrix=index_matrix,
        min_train_windows=1,
        discard_max=0.5,
    )
    # Hand values. Draw 0 keeps every label once. The window mean differences are
    # u1 (2+4)/2 - (1+3)/2 = 1, u2 30 - 20 = 10 and u3 300 - 200 = 100, so 111. Draw 1 is
    # the same multiset. Draw 3 keeps s2 and t2 only: u1 4 - 3 = 1, u3 200 - 100 = 100,
    # and u2 holds neither label, so it is dropped: 101.
    np.testing.assert_array_equal(results[0].values, [111.0, 111.0, 101.0])
    np.testing.assert_array_equal(results[1].values, [111.0, 101.0])
    assert (results[0].discarded, results[1].discarded) == (1, 2)
    assert results[0].computed and results[1].computed
    # The percentile interval at D7_CI = 0.90, by linear interpolation of the kept values.
    assert results[0].lo == pytest.approx(101.0 + 0.1 * 10.0)
    assert results[1].hi == pytest.approx(101.0 + 0.95 * 10.0)
    # The scalar path on component 0 gives the same values and discards.
    scalar = hierarchical_bootstrap(
        source,
        target,
        lambda left, right: statistic(left, right)[0],
        rng=np.random.default_rng(3),
        n_boot=4,
        index_matrix=index_matrix,
        min_train_windows=1,
        discard_max=0.5,
    )
    np.testing.assert_array_equal(scalar.values, results[0].values)
    assert scalar.discarded == results[0].discarded
    # A structural discard counts against every component. With min_train_windows=3,
    # draw 2 (s1, t1) pairs u1 and u2 only and draw 3 (s2, t2) pairs u1 and u3 only, so
    # both are discarded before the statistic runs. Draws 0 and 1 give 111; component 1
    # is NaN on draw 1. Discards 2 and 3 of 4; 3/4 > 0.5 leaves component 1 not computed.
    calls.clear()
    structural = hierarchical_bootstrap_vector(
        source,
        target,
        statistic,
        n_components=2,
        rng=np.random.default_rng(3),
        n_boot=4,
        index_matrix=index_matrix,
        min_train_windows=3,
        discard_max=0.5,
    )
    np.testing.assert_array_equal(structural[0].values, [111.0, 111.0])
    np.testing.assert_array_equal(structural[1].values, [111.0])
    assert (structural[0].discarded, structural[1].discarded) == (2, 3)
    assert (structural[0].computed, structural[1].computed) == (True, False)
    with pytest.raises(DataContractError, match="expected 3"):
        hierarchical_bootstrap_vector(
            source,
            target,
            lambda left, right: np.zeros(2),
            n_components=3,
            rng=np.random.default_rng(3),
            n_boot=1,
            index_matrix=index_matrix,
            min_train_windows=1,
        )


def _stub_offset_fits(monkeypatch: pytest.MonkeyPatch, namespace: str) -> None:
    """Stub B1 as a per-gene offset and B1g as a per-group, per-gene offset.

    B1 predicts x + mean over the training windows of (z - x); B1g uses the training
    windows of the held-out window's founder group, and all of them if there are none.
    Both carry ell_star = 0, so V has scale 1.
    """

    def fit_b1(x_train, z_train, *args):
        offset = (np.asarray(z_train) - np.asarray(x_train)).mean(axis=0)
        zeros = np.zeros(np.asarray(x_train).shape[1])
        return SimpleNamespace(offset=offset, ell_star=zeros, tau=0.0, kappa=0.0, ell_bar=0.0)

    def fit_b1g(x_train, z_train, groups_train, *args):
        base = fit_b1(x_train, z_train)
        differences = np.asarray(z_train) - np.asarray(x_train)
        groups = np.asarray(groups_train, dtype=str)
        offsets = {group: differences[groups == group].mean(axis=0) for group in set(groups)}
        return SimpleNamespace(offsets=offsets, fallback=base.offset, b1=base)

    def predict_b1g(fit, x_test, groups_test):
        rows = [fit.offsets.get(str(group), fit.fallback) for group in groups_test]
        return np.asarray(x_test) + np.asarray(rows)

    monkeypatch.setattr(f"{namespace}.fit_b1", fit_b1)
    monkeypatch.setattr(f"{namespace}.predict_b1", lambda fit, x: np.asarray(x) + fit.offset)
    monkeypatch.setattr(f"{namespace}.fit_b1g", fit_b1g)
    monkeypatch.setattr(f"{namespace}.predict_b1g", predict_b1g)


def _hand_loao(
    source: list[np.ndarray], target: list[np.ndarray], groups: list[str], method: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return the LOAO z and prediction per (window, gene) under the offset stubs, by hand."""
    x = np.asarray([values.mean(axis=0) for values in source])
    z = np.asarray([values.mean(axis=0) for values in target])
    predictions = []
    for held in range(len(x)):
        train = [index for index in range(len(x)) if index != held]
        same = [index for index in train if groups[index] == groups[held]] or train
        chosen = {"B0": [], "B1": train, "B1g": same}[method]
        offset = (z[chosen] - x[chosen]).mean(axis=0) if chosen else 0.0
        predictions.append(x[held] + offset)
    return z, np.asarray(predictions)


def _descriptive_config() -> tuple[dict[str, object], pd.DataFrame]:
    """Four cl windows, two replicates per side, and four genes in the segment.

    g1 is the estimation gene; g2 and g3 are primary (held out and expressed); g4 is
    held out but not expressed, and g5 is held out outside the segment. The source
    levels put g1 < g2 < g3, so their deciles are 1, 4 and 7. Deleting s2 would put g1
    above g2: deciles recomputed after a deletion would move g2 out of decile 4 (R-4).
    """
    offsets = {"AB": np.array([0.5, 1.0, -0.5, 0.0]), "C": np.array([1.5, -0.5, 0.8, 0.0])}
    groups_by_window = ["AB", "AB", "C", "C"]
    source, target = [], []
    for window, group in enumerate(groups_by_window):
        shift = 0.2 * window
        s1 = np.array([3.5, 2.9, 6.0 + 0.3 * window, 0.1]) + shift
        s2 = np.array([2.3, 3.1, 6.4, 0.1]) + shift
        t1 = (s1 + s2) / 2 + offsets[group] + 0.15 * window * np.array([1.0, -1.0, 1.0, 0.0])
        t2 = t1 + np.array([0.1, 0.3, -0.2, 0.0])
        source.append(np.vstack([s1, s2]))
        target.append(np.vstack([t1, t2]))
    x = np.asarray([values.mean(axis=0) for values in source])
    z = np.asarray([values.mean(axis=0) for values in target])
    anchors = pd.DataFrame(
        {
            "unit_id": ["u1", "u2", "u3", "u4"],
            "group": groups_by_window,
            "clade": ["ABal", "ABar", "C", "E"],
            "stage": ["15"] * 4,
            "batch": ["b1", "b2", "b1", "b2"],
        }
    )
    config = {
        "segment": "cl",
        "genes": ["g1", "g2", "g3", "g4"],
        "draw": SimulationResult(source, target, x, z, z, np.zeros(4), np.ones(4)),
        "design": {
            "anchors": anchors,
            "n_source": [2] * 4,
            "n_target": [2] * 4,
            "source_replicates": [["s1", "s2"]] * 4,
            "target_replicates": [["t1", "t2"]] * 4,
            "evaluation_mask": np.array([False, True, True, False]),
        },
        "source_arrays": source,
        "target_arrays": target,
        "sigma_source": np.ones(4),
        "sigma_target": np.ones(4),
        "estimation_mask": np.array([True, False, False, False]),
        "evaluation_mask": np.array([False, True, True, False]),
    }
    groups = pd.DataFrame(
        {
            "wbgene": ["g1", "g2", "g3", "g4", "g5"],
            "eval_reason": ["", "held_out", "held_out", "held_out", "held_out"],
            "expressed_cl": [True, True, True, False, False],
            "in_cl": [True, True, True, True, False],
        }
    )
    return config, groups


def _hand_descriptives(z: np.ndarray, prediction: np.ndarray) -> list[float]:
    """rho, the OLS slope of z on the prediction (numpy polyfit), and the MAD of D."""
    errors = z - prediction
    return [
        float(np.corrcoef(prediction, z)[0, 1]),
        float(np.polyfit(prediction, z, 1)[0]),
        float(np.median(np.abs(errors - np.median(errors)))),
    ]


def test_descriptives_pool_the_loao_folds_by_decile_with_both_intervals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C12, C13, C20, R-4: §4.6's descriptives by hand, primary genes only.

    Each value pools the held-out (window, gene) terms over the four LOAO folds. The
    deciles stay those of the full data in every deletion and resample. The jackknife
    deletes s1, s2, t1 and t2; the bootstrap uses a supplied three-draw index matrix.
    """
    _stub_offset_fits(monkeypatch, "scripts.phase1_d7")
    config, groups = _descriptive_config()
    scored = config["evaluation_mask"]
    index_table = pd.DataFrame(
        {
            "draw": [0, 1, 2],
            "source_indices": ["0|1", "1|1", "0|0"],
            "target_indices": ["1|0", "0|0", "1|1"],
        }
    )
    rows = _descriptive_rows(
        config, "cl", groups, _loao_terms(config, "cl", scored), scored, index_table
    )
    assert len(rows) == 3 * 11 * 3
    assert set(rows["scheme"]) == {"LOAO"}
    table = rows.set_index(["method", "stratum", "statistic"])
    # Gene counts (R5.17-1): all = 2 primary of the 4 held-out genes (g4 not expressed,
    # g5 outside the segment); decile 1 holds g1, expressed but not primary.
    assert table.loc[("B1", "all", "rho"), ["gene_count", "genes_excluded"]].tolist() == [2, 2]
    assert table.loc[("B1", "decile_1", "rho"), ["gene_count", "genes_excluded"]].tolist() == [0, 1]
    assert table.loc[("B1", "decile_4", "rho"), ["gene_count", "genes_excluded"]].tolist() == [1, 0]
    assert table.loc[("B1", "decile_7", "rho"), "n_terms"] == 4
    assert np.isnan(table.loc[("B1", "decile_1", "rho"), "estimate"])
    # An empty decile's interval is not computed: NaN, not a zero-width interval (R-1).
    assert table.loc[("B1", "decile_1", "rho"), ["jackknife_se", "jackknife_lo"]].isna().all()

    def labelled(arrays: list[np.ndarray], keep: list[int]) -> list[np.ndarray]:
        return [values[keep] for values in arrays]

    source, target = config["source_arrays"], config["target_arrays"]
    windows = ["AB", "AB", "C", "C"]
    deletions = {
        "s1": (labelled(source, [1]), target),
        "s2": (labelled(source, [0]), target),
        "t1": (source, labelled(target, [1])),
        "t2": (source, labelled(target, [0])),
    }
    resamples = [
        (labelled(source, [0, 1]), labelled(target, [1, 0])),
        (labelled(source, [1, 1]), labelled(target, [0, 0])),
        (labelled(source, [0, 0]), labelled(target, [1, 1])),
    ]
    for method in ("B0", "B1", "B1g"):
        for stratum, genes in (("all", [1, 2]), ("decile_4", [1]), ("decile_7", [2])):

            def hand(
                pair: tuple[list[np.ndarray], list[np.ndarray]],
                method: str = method,
                genes: list[int] = genes,
            ) -> list[float]:
                z, prediction = _hand_loao(pair[0], pair[1], windows, method)
                return _hand_descriptives(z[:, genes].reshape(-1), prediction[:, genes].reshape(-1))

            full = hand((source, target))
            deleted = {label: hand(pair) for label, pair in deletions.items()}
            draws = [hand(pair) for pair in resamples]
            for position, statistic in enumerate(("rho", "slope", "mad_d")):
                row = table.loc[(method, stratum, statistic)]
                assert row["estimate"] == pytest.approx(full[position], abs=1e-12)
                values = {label: value[position] for label, value in deleted.items()}
                se = np.sqrt(
                    (values["s1"] - values["s2"]) ** 2 / 4 + (values["t1"] - values["t2"]) ** 2 / 4
                )
                assert row["jackknife_lo"] == pytest.approx(full[position] - 1.6448536 * se)
                assert row["jackknife_hi"] == pytest.approx(full[position] + 1.6448536 * se)
                kept = sorted(value[position] for value in draws)
                assert row["bootstrap_lo"] == pytest.approx(kept[0] + 0.1 * (kept[1] - kept[0]))
                assert row["bootstrap_hi"] == pytest.approx(kept[1] + 0.9 * (kept[2] - kept[1]))
                assert row["bootstrap_discarded"] == 0


def _hand_r0_and_availability(r0_by_method: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a cl R0 lattice with one constant R0 per method, and its availability rows."""
    lattice = list(product((0.0, 1.0), (0.0, 1.0), (-1.0, 1.0)))
    r0 = pd.DataFrame(
        [
            {
                "method": method,
                "segment": "cl",
                "scheme": scheme,
                "anchor_set": "candidate",
                "tau_sim": tau,
                "kappa_sim": kappa,
                "ell0": ell0,
                "r0": value,
                "r0_se": 0.0,
                "tau_hat_mean": 0.0,
                "tau_hat_sd": 1.0,
                "kappa_hat_mean": 0.0,
                "kappa_hat_sd": 1.0,
                "ell_hat_mean": 0.0,
                "ell_hat_sd": 1.0,
            }
            for method, value in r0_by_method.items()
            for scheme in ("LOAO", "LOCO")
            for tau, kappa, ell0 in lattice
        ]
    )
    availability = pd.DataFrame(
        [
            {
                "segment": "cl",
                "tau": tau,
                "kappa": kappa,
                "ell0": ell0,
                "sufficient": True,
                "adverse_valid": True,
                "power_lower": 1.0,
                "validity_upper": 0.0,
                "adverse_upper": 0.0,
                "power_min": 0.8,
                "validity_max": 0.05,
                "d2_q99": 1.0,
            }
            for tau, kappa, ell0 in lattice
        ]
    )
    return r0, availability


def test_phase1_contrast_b1g_minus_b1_hand_values_and_both_intervals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R-2, C18, P36(h): a non-zero LOAO B1g - B1 contrast with both intervals by hand.

    The founder groups carry different offsets, so B1g and B1 differ. R0 is 1 for B1
    and 2 for B1g, so a contrast that drops either method's R0 also fails. V per term
    is 1/n_t + 1/n_s (sigma = 1, scale 1).
    """
    _stub_offset_fits(monkeypatch, "lgi.powersim")
    config, _ = _descriptive_config()
    r0, availability = _hand_r0_and_availability({"B0": 1.0, "B1": 1.0, "B1g": 2.0})
    index_table = pd.DataFrame(
        {
            "draw": [0, 1, 2],
            "source_indices": ["0|1", "1|1", "0|0"],
            "target_indices": ["1|0", "0|0", "1|1"],
        }
    )
    result = _phase1_contrasts(config, r0, availability, "cl", index_table)
    row = result.loc[result["scheme"].eq("LOAO") & result["statistic"].eq("B1g_minus_B1")].iloc[0]
    windows = ["AB", "AB", "C", "C"]

    def r_tilde(source: list[np.ndarray], target: list[np.ndarray], method: str) -> float:
        z, prediction = _hand_loao(source, target, windows, method)
        errors = (z - prediction)[:, [1, 2]]
        variance = np.asarray(
            [
                [1.0 / len(t_rows) + 1.0 / len(s_rows)] * 2
                for s_rows, t_rows in zip(source, target, strict=True)
            ]
        )
        return float((errors**2).sum() / variance.sum()) / {"B1": 1.0, "B1g": 2.0}[method]

    def contrast(source: list[np.ndarray], target: list[np.ndarray]) -> float:
        return r_tilde(source, target, "B1g") - r_tilde(source, target, "B1")

    source, target = config["source_arrays"], config["target_arrays"]
    keep = lambda arrays, rows: [values[rows] for values in arrays]  # noqa: E731
    full = contrast(source, target)
    assert abs(full) > 0.05
    deleted = {
        "s1": contrast(keep(source, [1]), target),
        "s2": contrast(keep(source, [0]), target),
        "t1": contrast(source, keep(target, [1])),
        "t2": contrast(source, keep(target, [0])),
    }
    # Two labels per side: (n - 1) / n * sum of squared deviations = (a - b)^2 / 4 each.
    se = np.sqrt(
        (deleted["s1"] - deleted["s2"]) ** 2 / 4 + (deleted["t1"] - deleted["t2"]) ** 2 / 4
    )
    draws = sorted(
        [
            contrast(keep(source, [0, 1]), keep(target, [1, 0])),
            contrast(keep(source, [1, 1]), keep(target, [0, 0])),
            contrast(keep(source, [0, 0]), keep(target, [1, 1])),
        ]
    )
    assert row["estimate"] == pytest.approx(full)
    assert row["jackknife_lo"] == pytest.approx(full - 1.6448536 * se)
    assert row["jackknife_hi"] == pytest.approx(full + 1.6448536 * se)
    assert row["bootstrap_lo"] == pytest.approx(draws[0] + 0.1 * (draws[1] - draws[0]))
    assert row["bootstrap_hi"] == pytest.approx(draws[1] + 0.9 * (draws[2] - draws[1]))
    assert row["bootstrap_discarded"] == 0 and bool(row["bootstrap_computed"])


def _strata_config() -> tuple[dict[str, object], pd.DataFrame]:
    """Extend the descriptive fixture with a negative control and the late strata.

    g2 is primary and late, outside the tc universe (no Tintori values, excluded from the
    late strata); g3 is primary and late_tc; g4 is an expressed negative control that is
    not primary; g6 is a negative control outside the segment. The source levels put
    g4 < g1 < g2 < g3, so their deciles are 1, 3, 6 and 8.
    """
    config, _ = _descriptive_config()
    source = [values.copy() for values in config["source_arrays"]]
    target = [values.copy() for values in config["target_arrays"]]
    shifts, errors = (0.0, 0.3, 0.1, 0.4), (0.2, -0.1, 0.5, 0.0)
    for window, (shift, error) in enumerate(zip(shifts, errors, strict=True)):
        source[window][:, 3] = 0.1 + shift + np.array([0.0, 0.05])
        target[window][:, 3] = source[window][:, 3].mean() + error + np.array([0.0, 0.1])
    x = np.asarray([values.mean(axis=0) for values in source])
    z = np.asarray([values.mean(axis=0) for values in target])
    config["draw"] = SimulationResult(source, target, x, z, z, np.zeros(4), np.ones(4))
    config["source_arrays"], config["target_arrays"] = source, target
    groups = pd.DataFrame(
        {
            "wbgene": ["g1", "g2", "g3", "g4", "g5", "g6"],
            "eval_reason": [
                "",
                "held_out",
                "held_out",
                "negative_control",
                "held_out",
                "negative_control",
            ],
            "expressed_cl": [True, True, True, True, False, False],
            "in_cl": [True, True, True, True, False, False],
            "in_tc": [True, False, True, True, True, True],
            "no_tc_primary_anchor": [False, True, True, False, False, False],
            "late_tc": ["false", "", "true", "false", "false", "false"],
        }
    )
    return config, groups


def test_strata_r_tilde_by_hand_with_each_methods_r0(monkeypatch: pytest.MonkeyPatch) -> None:
    """C16, R-7, R-3: per-stratum R-tilde under LOAO, by hand, with the jackknife.

    Each stratum's R-tilde is sum D^2 / sum V over its genes' held-out terms, divided by
    the segment's R0 for that method (B0 1, B1 2, B1g 4). The negative control g4 is
    not a primary gene, so its terms come from the scored mask, not the evaluation mask.
    """
    _stub_offset_fits(monkeypatch, "scripts.phase1_d7")
    config, groups = _strata_config()
    scored = config["evaluation_mask"] | np.array([False, False, False, True])
    r0_by_method = {"B0": 1.0, "B1": 2.0, "B1g": 4.0}
    rows = _strata_rows(
        config,
        "cl",
        groups,
        _loao_terms(config, "cl", scored),
        scored,
        {method: {"r0": value} for method, value in r0_by_method.items()},
    )
    table = rows.set_index(["method", "stratum"])
    assert len(rows) == 3 * 13 and set(rows["label"]) == {"descriptive"}
    counts = table.loc["B1", ["gene_count", "genes_excluded", "status"]]
    assert counts.loc["negative_control"].tolist() == [1, 1, "computed"]
    assert counts.loc["late_tc"].tolist() == [1, 1, "computed"]
    assert counts.loc["borrowed"].tolist() == [0, 1, "empty"]
    assert counts.loc["decile_1"].tolist() == [0, 1, "empty"]
    assert counts.loc["decile_6"].tolist() == [1, 0, "computed"]
    windows = ["AB", "AB", "C", "C"]
    source, target = config["source_arrays"], config["target_arrays"]

    def keep(arrays: list[np.ndarray], rows_kept: list[int]) -> list[np.ndarray]:
        return [values[rows_kept] for values in arrays]

    pairs = {
        "full": (source, target),
        "s1": (keep(source, [1]), target),
        "s2": (keep(source, [0]), target),
        "t1": (source, keep(target, [1])),
        "t2": (source, keep(target, [0])),
    }
    for method, r0_value in r0_by_method.items():
        for stratum, gene in (("negative_control", 3), ("late_tc", 2), ("decile_6", 1)):
            values = {}
            for key, (left, right) in pairs.items():
                z, prediction = _hand_loao(left, right, windows, method)
                variance = 1.0 / len(right[0]) + 1.0 / len(left[0])
                values[key] = float(
                    np.sum((z[:, gene] - prediction[:, gene]) ** 2) / (4 * variance) / r0_value
                )
            se = np.sqrt(
                (values["s1"] - values["s2"]) ** 2 / 4 + (values["t1"] - values["t2"]) ** 2 / 4
            )
            row = table.loc[(method, stratum)]
            assert row["r0"] == r0_value
            assert row["r_tilde"] == pytest.approx(values["full"])
            assert row["jackknife_lo"] == pytest.approx(values["full"] - 1.6448536 * se)
            assert row["jackknife_hi"] == pytest.approx(values["full"] + 1.6448536 * se)
            assert row["r_tilde"] > 0


def _shift_cl_large(root: Path) -> None:
    """Shift the root's cl Large pseudobulks so cl's B1 errors are not zero."""
    path = root / "expr0c2/pseudobulk_cl_large.tsv"
    table = pd.read_csv(path, sep="\t", keep_default_na=False, dtype={"replicate": str})
    genes = ["g1", "g2", "late"]
    steps = np.arange(len(table), dtype=float)[:, None] * np.array([[0.05, -0.03, 0.04]])
    table[genes] = table[genes].to_numpy(float) + 0.2 + np.sin(steps * 7.0)
    table.to_csv(path, sep="\t", index=False)


def test_sensitivity_tier_reads_its_own_sigma_and_r0(tmp_path: Path) -> None:
    """C15: the tier's R-tilde uses the with_sensitivity sigma (0.2) and R0 (4.0).

    The expected values come from powersim's scorer on the tier's own design, with
    its jackknife over the tier's replicate deletions; candidate's sigma and R0 give a
    different R-tilde.
    """
    root = _phase1_fixture_root(tmp_path)
    _shift_cl_large(root)
    r0 = pd.read_csv(root / "prereg0d1/r0.tsv", sep="\t")
    groups = pd.read_csv(root / "expr0c2/gene_groups.tsv", sep="\t")
    tier = _observed_segment(root, "cl", anchor_set="with_sensitivity")
    candidate = _observed_segment(root, "cl")
    np.testing.assert_array_equal(tier["sigma_source"], 0.2)
    row = _sensitivity_tier_rows(tier, r0, groups).iloc[0]
    # The lattice interpolates R0 = 4 at the tier's fitted coordinates, to rounding.
    assert row["status"] == "computed" and row["r0"] == pytest.approx(4.0)
    r0_tier = float(row["r0"])
    args = (tier["sigma_source"], tier["sigma_target"], tier["estimation_mask"])
    expected = _score_method(tier["draw"], tier["design"], "cl", "LOAO", "B1", *args, r0_tier)
    assert row["r_tilde"] == expected
    source_labels = sorted({str(v) for r in tier["design"]["source_replicates"] for v in r})
    target_labels = sorted({str(v) for r in tier["design"]["target_replicates"] for v in r})
    deletions = {}
    for side, labels in (("source", source_labels), ("target", target_labels)):
        for label in labels:
            draw = _delete_replicate(tier["draw"], tier["design"], side, label)
            deletions[label] = _score_method(
                draw, tier["design"], "cl", "LOAO", "B1", *args, r0_tier
            )
    result = jackknife(expected, deletions, source_labels, target_labels)
    assert (row["jackknife_lo"], row["jackknife_hi"]) == (result.lo, result.hi)
    assert (row["n_windows"], row["n_source_labels"], row["n_target_labels"]) == (5, 10, 2)
    other = _score_method(
        candidate["draw"],
        candidate["design"],
        "cl",
        "LOAO",
        "B1",
        candidate["sigma_source"],
        candidate["sigma_target"],
        candidate["estimation_mask"],
        1.0,
    )
    assert row["r_tilde"] != pytest.approx(other)


def test_sensitivity_tier_flags_out_of_range_and_skips_no_lattice_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R5.17-1 reading 5: an out-of-range R0 is written with its flag; no point is not."""
    root = _phase1_fixture_root(tmp_path)
    _shift_cl_large(root)
    r0 = pd.read_csv(root / "prereg0d1/r0.tsv", sep="\t")
    groups = pd.read_csv(root / "expr0c2/gene_groups.tsv", sep="\t")
    tier = _observed_segment(root, "cl", anchor_set="with_sensitivity")
    monkeypatch.setattr(
        "scripts.phase1_d7.r0_inverse",
        lambda *args, **kwargs: ((1.0, 1.0, 1.0), 4.0, True, 9.0),
    )
    flagged = _sensitivity_tier_rows(tier, r0, groups).iloc[0]
    assert flagged["status"] == "out_of_range" and bool(flagged["out_of_range"])
    assert flagged["reason"] == "out_of_range" and np.isfinite(flagged["r_tilde"])
    monkeypatch.setattr(
        "scripts.phase1_d7.r0_inverse",
        lambda *args, **kwargs: (None, float("nan"), True, float("inf")),
    )
    missing = _sensitivity_tier_rows(tier, r0, groups).iloc[0]
    assert missing["status"] == "not_computed" and missing["reason"] == "no_lattice_point"
    assert np.isnan(missing["r_tilde"])
    with pytest.raises(DataContractError, match="with_sensitivity"):
        _sensitivity_tier_rows(_observed_segment(root, "cl"), r0, groups)


def test_silent_share_counts_primary_pairs_per_fold_and_reads_the_lobo_refit() -> None:
    """C19, R-5: the silent share by hand, LOBO from the refit (R5.8-1, R5.17-1).

    Primary genes g2 and g3. The frozen target means put u2's g2 (0.35) and u4's g3
    (0.4) below EXPR_MIN = 0.5; g4 is below it everywhere but is not primary. The LOBO
    refit holds out batch b1, whose only target row is u1's; it is silent in g2 there,
    and not in the frozen draw.
    """
    config, _ = _descriptive_config()
    target = [values.copy() for values in config["target_arrays"]]
    target[1][:, 1] = [0.3, 0.4]
    target[3][:, 2] = [0.2, 0.6]
    means = np.asarray([values.mean(axis=0) for values in target])
    draw = config["draw"]
    config["draw"] = SimulationResult(
        draw.source_replicates, target, draw.source_means, means, means, draw.offsets, draw.scales
    )
    refit_target = [values.copy() for values in target]
    refit_target[0][0, 1] = 0.2
    refit_means = np.asarray([values.mean(axis=0) for values in refit_target])
    refit_draw = SimulationResult(
        draw.source_replicates,
        refit_target,
        draw.source_means,
        refit_means,
        refit_means,
        draw.offsets,
        draw.scales,
    )
    refit_design = dict(config["design"])
    refit_design["anchors"] = config["design"]["anchors"].assign(
        batch=["b1|b2", "b2|b3", "b2|b3", "b2|b3"]
    )
    refit_design["target_replicates"] = [["b1", "b2"]] + [["b2", "b3"]] * 3
    rows = _silent_share_rows(config, "cl", {"b1": (refit_design, refit_draw)})
    loao = rows.loc[rows["scheme"].eq("LOAO")].set_index("fold")
    assert loao["n_pairs"].tolist() == [2, 2, 2, 2]
    assert loao["n_silent"].tolist() == [0, 1, 0, 1]
    assert loao["silent_share"].tolist() == [0.0, 0.5, 0.0, 0.5]
    lobo = rows.loc[rows["scheme"].eq("LOBO")]
    assert lobo[["fold", "n_windows", "n_pairs", "n_silent"]].values.tolist() == [["b1", 1, 2, 1]]
    assert (rows["n_pairs"] == 2 * rows["n_windows"]).all()
    assert set(rows["gene_count"]) == {2}


def test_phase1_bootstrap_draw_count_reads_n_boot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C21: the stream-101 index matrix and the B1 bootstrap use endpoint's N_BOOT."""
    monkeypatch.setattr("scripts.phase1_d7.N_BOOT", 7)
    config, _ = _descriptive_config()
    table = _bootstrap_index_table(config, "cl")
    assert len(table) == 7
    root = _phase1_fixture_root(tmp_path)
    monkeypatch.setattr("scripts.phase1_d7._score_method", lambda *args: 1.0)
    # Given a 2,000-draw table, the bootstrap still runs N_BOOT = 7 draws: the count is
    # neither a literal nor the table's length.
    monkeypatch.setattr("scripts.phase1_d7.N_BOOT", 2000)
    long_table = _bootstrap_index_table(_observed_segment(root, "cl"), "cl")
    assert len(long_table) == 2000
    monkeypatch.setattr("scripts.phase1_d7.N_BOOT", 7)
    longer = _bootstrap_summary(
        _observed_segment(root, "cl"),
        pd.read_csv(root / "prereg0d1/r0.tsv", sep="\t"),
        pd.read_csv(root / "prereg0d1/availability.tsv", sep="\t"),
        "cl",
        index_table=long_table,
    ).iloc[0]
    assert int(longer["n_boot"]) == 7
    # Given no table, it builds its own 7-draw table and runs 7 draws.
    result = _bootstrap_summary(
        _observed_segment(root, "cl"),
        pd.read_csv(root / "prereg0d1/r0.tsv", sep="\t"),
        pd.read_csv(root / "prereg0d1/availability.tsv", sep="\t"),
        "cl",
    ).iloc[0]
    assert int(result["n_boot"]) == 7


def test_prereg_loader_returns_no_replicate_arrays_on_a_synthetic_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FR6.2/F1, §14.4: ``_segment_inputs`` hands summaries only, never paired replicates.

    Run on a synthetic tree, so the unit gate checks it without the real data. The keys
    are listed in full: a key added later has to be added here on purpose.
    """
    from scripts import prereg0d1

    root = _phase1_fixture_root(tmp_path)
    monkeypatch.setattr(prereg0d1, "DERIVED_DIR", root)
    for segment, anchor_set in (("cl", "candidate"), ("tc", "primary")):
        inputs = prereg0d1._segment_inputs(segment, anchor_set=anchor_set)
        assert set(inputs) == {
            "design",
            "mu",
            "s2_source",
            "s2_target",
            "sigma_source",
            "sigma_target",
            "estimation_mask",
            "evaluation_mask",
            "genes",
            "anchors",
            "source_name",
            "target_name",
            "anchor_set",
        }
        windows, genes = len(inputs["anchors"]), len(inputs["genes"])
        # One row per window: means and variances over replicates, not the replicates.
        for key in ("mu", "s2_source", "s2_target"):
            assert inputs[key].shape == (windows, genes)
        assert max(inputs["design"]["n_source"]) > 1 and max(inputs["design"]["n_target"]) > 1


def _parity_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """D7 rows, a bootstrap row and contrast rows for one segment, all ordinary."""
    d7 = pd.DataFrame(
        [
            {
                "segment": "cl",
                "method": method,
                "scheme": scheme,
                "r_tilde": 1.0,
                "no_p": False,
                "out_of_range": False,
                "reason": "",
            }
            for method in ("B0", "B1", "B1g")
            for scheme in ("LOAO", "LOCO")
        ]
    )
    bootstrap = pd.DataFrame([{"segment": "cl", "status": "computed", "reason": ""}])
    contrasts = pd.DataFrame(
        [
            {
                "segment": "cl",
                "scheme": scheme,
                "statistic": statistic,
                "status": "computed",
                "reason": "",
            }
            for scheme in ("LOAO", "LOCO")
            for statistic in ("B1g_minus_B1", "B0_minus_B1")
        ]
    )
    return d7, bootstrap, contrasts


def test_status_parity_between_the_d7_records_and_the_rescored_tables() -> None:
    """D34: bootstrap.tsv and contrasts.tsv may not state a segment differently from D7."""
    from scripts.phase1_d7 import _require_status_parity

    d7, bootstrap, contrasts = _parity_frames()
    _require_status_parity(d7, bootstrap, contrasts)
    # The bootstrap's own discards are a state D7 does not have; allowed beside a value.
    discards = bootstrap.assign(status="not_computed", reason="bootstrap_discards")
    _require_status_parity(d7, discards, contrasts)

    # B1 LOAO out of range in D7: the bootstrap and every LOAO contrast must say so.
    b1_loao = d7["method"].eq("B1") & d7["scheme"].eq("LOAO")
    flagged = d7.copy()
    flagged.loc[b1_loao, ["out_of_range", "reason"]] = [True, "out_of_range"]
    with pytest.raises(DataContractError, match="bootstrap.tsv states cl"):
        _require_status_parity(flagged, bootstrap, contrasts)
    out_bootstrap = bootstrap.assign(status="out_of_range", reason="out_of_range")
    with pytest.raises(DataContractError, match="contrasts.tsv states cl LOAO"):
        _require_status_parity(flagged, out_bootstrap, contrasts)
    out_contrasts = contrasts.copy()
    out_contrasts.loc[out_contrasts["scheme"].eq("LOAO"), ["status", "reason"]] = [
        "out_of_range",
        "out_of_range",
    ]
    _require_status_parity(flagged, out_bootstrap, out_contrasts)

    # B1g LOCO with no lattice point: only the LOCO B1g-minus-B1 contrast is not computed,
    # with the method named; a discard is not an excuse where D7 has no value.
    held = d7.copy()
    held.loc[d7["method"].eq("B1g") & d7["scheme"].eq("LOCO"), ["no_p", "r_tilde"]] = [True, np.nan]
    with pytest.raises(DataContractError, match="contrasts.tsv states cl LOCO B1g_minus_B1"):
        _require_status_parity(held, bootstrap, contrasts)
    held_contrasts = contrasts.copy()
    held_contrasts.loc[
        held_contrasts["scheme"].eq("LOCO") & held_contrasts["statistic"].eq("B1g_minus_B1"),
        ["status", "reason"],
    ] = ["not_computed", "B1g:no_lattice_point"]
    _require_status_parity(held, bootstrap, held_contrasts)
    # The status alone is not enough: the reason must name the same method and cause.
    wrong_reason = held_contrasts.replace("B1g:no_lattice_point", "B1:no_lattice_point")
    with pytest.raises(DataContractError, match="contrasts.tsv states cl LOCO B1g_minus_B1"):
        _require_status_parity(held, bootstrap, wrong_reason)
    no_value = d7.copy()
    no_value.loc[b1_loao, ["no_p", "r_tilde"]] = [True, np.nan]
    with pytest.raises(DataContractError, match="bootstrap.tsv states cl"):
        _require_status_parity(no_value, discards, contrasts)


def test_r_raw_raises_on_a_non_finite_tested_term() -> None:
    """FR6.1(a)/F6, §4.3: a non-finite D or V among the tested terms is a contract breach."""
    cases = (
        ([1.0, 2.0], [1.0, np.nan]),
        ([1.0, 2.0], [1.0, np.inf]),
        ([1.0, np.nan], [1.0, 1.0]),
        ([1.0], [np.nan]),
    )
    for errors, variances in cases:
        with pytest.raises(DataContractError, match="non-finite"):
            r_raw(np.array(errors), np.array(variances))
    assert np.isnan(r_raw(np.array([]), np.array([])))


# --- FR6.3: the held flow, the conclusion, the run record and the driver's guards -------

_PHASE1_TABLES = {
    "d7_results.tsv",
    "d7_summary.tsv",
    "d7_conclusion.tsv",
    "bootstrap_index_matrix.tsv",
    "bootstrap.tsv",
    "descriptives.tsv",
    "contrasts.tsv",
    "v9.tsv",
    "late_gene_rules.tsv",
    "bracket_rows.tsv",
    "borrowing_check.tsv",
    "lobo_eligibility.tsv",
    "e2prime.tsv",
    "h_ab.tsv",
    "v6.tsv",
    "phase3.tsv",
    "phase1_summary.tsv",
    "strata.tsv",
    "sensitivity_tier.tsv",
    "silent_share.tsv",
}


def _held_fixture_root(root: Path, which: str) -> Path:
    """Build the known-answer root with one segment's R0 rows rewritten to be held.

    ``cl_out_of_range``: the cl candidate rows of B1 and B1g get a fitted log-scale mean
    of 1.0 with SD 0.1, so the lower envelope is 0.8 and the root's cl coordinate 0 lies
    below it while every lattice distance stays finite. ``tc_no_lattice_point``: the tc
    rows of B1 and B1g get zero SDs and means shifted by 5, so every lattice distance is
    infinite; cl and every B0 row are untouched, which puts held and ordinary rows in
    the same tables.
    """
    from lgi.tables import write_tsv
    from scripts import phase1_d7

    root = _phase1_fixture_root(root)
    path = phase1_d7._input(root, "r0.tsv")
    table = pd.read_csv(path, sep="\t", keep_default_na=False)
    parametric = table["method"].isin(["B1", "B1g"])
    if which == "cl_out_of_range":
        rows = parametric & table["segment"].eq("cl") & table["anchor_set"].eq("candidate")
        table.loc[rows, "ell_hat_mean"] = 1.0
        table.loc[rows, "ell_hat_sd"] = 0.1
    elif which in {"tc_no_lattice_point", "cl_no_lattice_point"}:
        rows = parametric & table["segment"].eq(which[:2])
        if which.startswith("cl"):
            rows &= table["anchor_set"].eq("candidate")
        for axis in ("tau", "kappa", "ell"):
            table.loc[rows, f"{axis}_hat_sd"] = 0.0
            table.loc[rows, f"{axis}_hat_mean"] = (
                pd.to_numeric(table.loc[rows, f"{axis}_hat_mean"]) + 5.0
            )
    else:
        raise AssertionError(which)
    assert rows.any()
    write_tsv(table, path)
    # The fixture must do its job before the driver is run on it.
    segment, tier = ("cl", "candidate") if which.startswith("cl") else ("tc", "primary")
    config = _observed_segment(root, segment)
    from lgi.powersim import _fit_coordinates

    h = _fit_coordinates(
        config["draw"],
        config["design"],
        config["sigma_source"],
        config["sigma_target"],
        config["estimation_mask"],
    )
    p_star, _, out, _ = r0_inverse(table, "B1", segment, "LOAO", h, anchor_set=tier)
    assert out and (p_star is not None) == (which == "cl_out_of_range")
    return root


def _read_phase1(directory: Path, name: str) -> pd.DataFrame:
    """Read one Phase 1 table as text, so an empty cell and ``True`` stay what was written."""
    return pd.read_csv(directory / name, sep="\t", keep_default_na=False, dtype=str)


def test_phase1_holds_an_out_of_range_cl_segment_and_flags_its_values(tmp_path: Path) -> None:
    """FR6.3/F2/D30 = A2: out of range is held; R0-based values are written, flagged."""
    phase1 = run(_held_fixture_root(tmp_path, "cl_out_of_range")).parent
    assert {path.name for path in phase1.glob("*.tsv")} == _PHASE1_TABLES
    d7 = _read_phase1(phase1, "d7_results.tsv")
    cl = d7.loc[d7["segment"].eq("cl")]
    deciding = cl.loc[cl["deciding"].eq("true")]
    assert len(deciding) == 1
    row = deciding.iloc[0]
    assert (row["method"], row["scheme"]) == ("B1", "LOAO")
    assert (row["category"], row["reason"]) == ("held_for_author", "out_of_range")
    # D30 = A2: the value and its jackknife exist and carry the flag.
    assert row["r_tilde"] != "" and row["jackknife_lo"] != "" and row["out_of_range"] == "true"
    assert row["sufficient"] == "false" and row["clearly_insufficient"] == "false"
    others = cl.loc[cl["deciding"].eq("false")]
    assert set(others["category"]) == {""}
    parametric = others.loc[others["method"].isin(["B1", "B1g"]) & ~others["scheme"].eq("stage")]
    assert set(parametric["reason"]) == {"out_of_range"}
    assert set(cl.loc[cl["method"].eq("B0") & ~cl["scheme"].eq("stage"), "reason"]) == {""}
    summary = _read_phase1(phase1, "d7_summary.tsv")
    held = summary.loc[summary["deciding"].eq("true") & summary["segment"].eq("cl")].iloc[0]
    assert (held["category"], held["reason"]) == ("held_for_author", "out_of_range")
    assert set(summary.loc[summary["deciding"].eq("false"), "category"]) == {""}
    # The summary carries the flag itself: a stage row's reason is no_test_term, and
    # without the column nothing on it would say the segment was out of range.
    flagged = summary["segment"].eq("cl") & summary["method"].isin(["B1", "B1g"])
    assert set(summary.loc[flagged, "out_of_range"]) == {"true"}
    assert set(summary.loc[~flagged, "out_of_range"]) == {"false"}
    stage = summary.loc[flagged & summary["scheme"].eq("stage")]
    assert len(stage) == 2 and set(stage["reason"]) == {"no_test_term"}

    conclusion = _read_phase1(phase1, "d7_conclusion.tsv").set_index("segment")
    assert conclusion.loc["cl", ["category", "reason"]].tolist() == [
        "held_for_author",
        "out_of_range",
    ]
    assert conclusion.loc["overall", ["category", "reason"]].tolist() == [
        "held_for_author",
        "cl:out_of_range",
    ]
    phase3 = _read_phase1(phase1, "phase3.tsv").iloc[0]
    assert (phase3["status"], phase3["reason"], phase3["primary"]) == (
        "held_for_author",
        "out_of_range",
        "",
    )
    assert phase3["cl_category"] == "held_for_author" and phase3["z_m"] == ""

    bootstrap = _read_phase1(phase1, "bootstrap.tsv").set_index("segment")
    assert bootstrap.loc["cl", ["status", "reason", "computed"]].tolist() == [
        "out_of_range",
        "out_of_range",
        "true",
    ]
    assert bootstrap.loc["cl", "lo"] != ""
    contrasts = _read_phase1(phase1, "contrasts.tsv")
    cl_contrasts = contrasts.loc[contrasts["segment"].eq("cl")]
    assert set(cl_contrasts["status"]) == {"out_of_range"} and set(cl_contrasts["estimate"]) != {""}
    assert set(contrasts.loc[contrasts["segment"].eq("tc"), "status"]) == {"computed"}
    strata = _read_phase1(phase1, "strata.tsv")
    cl_strata = strata.loc[strata["segment"].eq("cl") & ~strata["status"].eq("empty")]
    assert set(cl_strata.loc[cl_strata["method"].eq("B0"), "status"]) == {"computed"}
    flagged = cl_strata.loc[cl_strata["method"].isin(["B1", "B1g"])]
    assert set(flagged["status"]) == {"out_of_range"} and set(flagged["reason"]) == {"out_of_range"}
    assert "" not in set(flagged["r_tilde"])
    # R0-free tables are computed as on the ordinary root.
    assert len(_read_phase1(phase1, "descriptives.tsv")) == 198
    assert len(_read_phase1(phase1, "silent_share.tsv")) == 24
    assert len(_read_phase1(phase1, "v9.tsv")) == 20


def test_phase1_writes_every_table_when_tc_has_no_lattice_point(tmp_path: Path) -> None:
    """FR6.3/F3: no p* is not computed and held; every table is written beside cl's values."""
    phase1 = run(_held_fixture_root(tmp_path, "tc_no_lattice_point")).parent
    assert {path.name for path in phase1.glob("*.tsv")} == _PHASE1_TABLES
    d7 = _read_phase1(phase1, "d7_results.tsv")
    tc = d7.loc[d7["segment"].eq("tc")]
    row = tc.loc[tc["deciding"].eq("true")].iloc[0]
    assert (row["category"], row["reason"]) == ("held_for_author", "no_lattice_point")
    assert (row["r_tilde"], row["r0"], row["jackknife_lo"]) == ("", "", "")
    assert row["no_p"] == "true" and row["adverse_valid"] == "false"
    parametric = tc.loc[tc["method"].isin(["B1", "B1g"])]
    assert set(parametric["reason"]) == {"no_lattice_point"} and set(parametric["r_tilde"]) == {""}
    assert set(parametric.loc[parametric["deciding"].eq("false"), "category"]) == {""}
    b0 = tc.loc[tc["method"].eq("B0")]
    assert "" not in set(b0["r_tilde"]) and "" not in set(b0["jackknife_lo"])
    cl_deciding = d7.loc[d7["segment"].eq("cl") & d7["deciding"].eq("true")].iloc[0]
    assert cl_deciding["category"] == "Plan A is sufficient"

    conclusion = _read_phase1(phase1, "d7_conclusion.tsv").set_index("segment")
    assert conclusion.loc["tc", ["category", "reason"]].tolist() == [
        "held_for_author",
        "no_lattice_point",
    ]
    assert conclusion.loc["overall", ["category", "reason"]].tolist() == [
        "held_for_author",
        "tc:no_lattice_point",
    ]
    # Phase 3 is conditioned on cl, which is ordinary here.
    phase3 = _read_phase1(phase1, "phase3.tsv").iloc[0]
    assert (phase3["status"], phase3["primary"]) == ("computed", "B1")

    bootstrap = _read_phase1(phase1, "bootstrap.tsv").set_index("segment")
    assert bootstrap.loc["tc", ["lo", "hi", "computed", "status", "reason"]].tolist() == [
        "",
        "",
        "false",
        "not_computed",
        "no_lattice_point",
    ]
    assert bootstrap.loc["cl", "status"] == "computed"
    contrasts = _read_phase1(phase1, "contrasts.tsv")
    tc_contrasts = contrasts.loc[contrasts["segment"].eq("tc")]
    assert len(tc_contrasts) == 4 and set(tc_contrasts["status"]) == {"not_computed"}
    assert set(tc_contrasts["reason"]) == {"B1:no_lattice_point"}
    assert set(tc_contrasts["estimate"]) == {""}
    paired = tc_contrasts.loc[tc_contrasts["statistic"].eq("B1g_minus_B1")]
    assert set(paired["bootstrap_computed"]) == {"false"}
    assert set(contrasts.loc[contrasts["segment"].eq("cl"), "status"]) == {"computed"}
    strata = _read_phase1(phase1, "strata.tsv")
    tc_strata = strata.loc[strata["segment"].eq("tc") & ~strata["status"].eq("empty")]
    held = tc_strata.loc[tc_strata["method"].isin(["B1", "B1g"])]
    assert set(held["status"]) == {"not_computed"} and set(held["reason"]) == {"no_lattice_point"}
    assert set(held["r_tilde"]) == {""}
    assert set(tc_strata.loc[tc_strata["method"].eq("B0"), "status"]) == {"computed"}
    borrowing = _read_phase1(phase1, "borrowing_check.tsv")
    assert set(borrowing["status"]) == {"not_computed"}
    assert set(borrowing["reason"]) == {"no_lattice_point"}
    assert len(_read_phase1(phase1, "descriptives.tsv")) == 198
    assert (
        _read_phase1(phase1, "e2prime.tsv").set_index("segment").loc["tc", "status"] == "computed"
    )


def test_phase1_run_record_intervals_and_deciding_rows_on_the_known_answer_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FR6.3/F4/F5: B0 and B1g intervals, two deciding rows, the conclusion, the record."""
    import hashlib
    import json

    from lgi.paths import RUNS_DIR
    from lgi.powersim import _delete_replicate, _score_method
    from scripts import phase1_d7
    from scripts.phase1_d7 import INDEX_SCHEME

    def real_phase1_records() -> list[str]:
        """List Phase 1 records under the repository's own runs directory (P19's gate)."""
        if not RUNS_DIR.is_dir():
            return []
        return sorted(path.name for path in RUNS_DIR.glob("*") if "phase1" in path.name.lower())

    records_before = real_phase1_records()
    root = _phase1_fixture_root(tmp_path)
    # P25/M30: §7's decile levels come from cl's candidate windows, not the 28-window tier.
    late_configs: list[tuple[object, int]] = []
    real_late_rules = phase1_d7._late_gene_rules

    def late_rules_spy(groups: object, cl_config: dict, tc_config: dict) -> object:
        late_configs.append((cl_config["anchor_set"], len(cl_config["design"]["anchors"])))
        return real_late_rules(groups, cl_config, tc_config)

    monkeypatch.setattr(phase1_d7, "_late_gene_rules", late_rules_spy)
    # D34: the run compares bootstrap.tsv and contrasts.tsv with the D7 records.
    parity_calls: list[tuple[int, int, int]] = []
    real_parity = phase1_d7._require_status_parity

    def parity_spy(d7_results: pd.DataFrame, bootstrap: pd.DataFrame, contrasts: pd.DataFrame):
        parity_calls.append((len(d7_results), len(bootstrap), len(contrasts)))
        return real_parity(d7_results, bootstrap, contrasts)

    monkeypatch.setattr(phase1_d7, "_require_status_parity", parity_spy)
    phase1 = run(root).parent
    assert len(parity_calls) == 1
    assert parity_calls[0][1:] == (2, 8)
    # On this root the tier has as many windows as the candidate set, so the anchor set
    # the config was loaded with is what tells them apart.
    candidate_windows = len(_observed_segment(root, "cl")["design"]["anchors"])
    assert late_configs == [("candidate", candidate_windows)]
    d7 = _read_phase1(phase1, "d7_results.tsv")
    deciding = d7.loc[d7["deciding"].eq("true")]
    assert sorted(
        zip(deciding["segment"], deciding["method"], deciding["scheme"], strict=True)
    ) == [
        ("cl", "B1", "LOAO"),
        ("tc", "B1", "LOAO"),
    ]
    assert set(d7.loc[d7["deciding"].eq("false"), "category"]) == {""}
    summary = _read_phase1(phase1, "d7_summary.tsv")
    assert set(summary.loc[summary["deciding"].eq("false"), "category"]) == {""}

    # §4.4: every reported R-tilde but LOBO's has its jackknife. The B0 and B1g tc LOAO
    # intervals equal the delete-1 formula on the scorer's deletions (a consistency check
    # of the driver against the library; the formula's hand values are in test_powersim).
    config = _observed_segment(root, "tc")
    args = (config["sigma_source"], config["sigma_target"], config["estimation_mask"])
    source = sorted({str(v) for row in config["design"]["source_replicates"] for v in row})
    target = sorted({str(v) for row in config["design"]["target_replicates"] for v in row})
    for method in ("B0", "B1g"):
        row = d7.loc[d7["segment"].eq("tc") & d7["method"].eq(method) & d7["scheme"].eq("LOAO")]
        r0_value = float(row["r0"].iloc[0])
        full = _score_method(
            config["draw"], config["design"], "tc", "LOAO", method, *args, r0_value
        )
        deleted = {
            label: _score_method(
                _delete_replicate(config["draw"], config["design"], side, label),
                config["design"],
                "tc",
                "LOAO",
                method,
                *args,
                r0_value,
            )
            for side, labels in (("source", source), ("target", target))
            for label in labels
        }
        variance = sum(
            (len(labels) - 1)
            / len(labels)
            * sum((deleted[key] - np.mean([deleted[k] for k in labels])) ** 2 for key in labels)
            for labels in (source, target)
        )
        assert float(row["jackknife_se"].iloc[0]) == pytest.approx(variance**0.5)
        assert float(row["jackknife_lo"].iloc[0]) == pytest.approx(full - 1.6448536 * variance**0.5)
    non_lobo = d7.loc[~d7["scheme"].eq("LOBO") & ~d7["r_tilde"].eq("")]
    assert "" not in set(non_lobo["jackknife_lo"])
    assert set(d7.loc[d7["scheme"].eq("LOBO"), "jackknife_lo"]) == {""}

    conclusion = _read_phase1(phase1, "d7_conclusion.tsv").set_index("segment")
    assert conclusion["category"].to_dict() == {
        "cl": "Plan A is sufficient",
        "tc": "Insufficient evidence",
        "overall": "Insufficient evidence",
    }
    assert set(conclusion["reason"]) == {""}

    records = list((root / "runs").glob("*.json"))
    assert len(records) == 1 and records[0].name.endswith("_phase1_d7.json")
    record = json.loads(records[0].read_text())
    assert record["script"] == "phase1_d7"
    assert record["parameters"].get("index_scheme") == INDEX_SCHEME
    assert (
        record["parameters"]["PREREG_SEED"] == PREREG_SEED
        and record["parameters"]["N_BOOT"] == 2000
    )
    inputs = [item["path"] for item in record["inputs"]]
    assert len(inputs) == len(set(inputs))
    names = {Path(path).name for path in inputs}
    # Read through _input and through the direct LOBO reads alike.
    assert {
        "r0.tsv",
        "availability.tsv",
        "gene_groups.tsv",
        "e2prime_r0.tsv",
        "observations_cole.tsv",
        "observations_large.tsv",
        "sulston_cells.tsv",
        "cshaper_spread.tsv",
        "intervals_cole.tsv",
        "intervals_large_a.tsv",
        "intervals_tintori.tsv",
        "large.h5ad",
        "cole.h5ad",
        "tintori.h5ad",
    } <= names
    for item in record["inputs"]:
        assert item["sha256"] == hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest()
    assert {Path(item["path"]).name for item in record["outputs"]} == _PHASE1_TABLES
    assert real_phase1_records() == records_before


def test_d7_conclusion_takes_the_worse_segment_and_a_hold_outranks_every_category() -> None:
    """FR6.3/F5, §4.5: sufficient < insufficient evidence < clearly insufficient < held."""
    from scripts.phase1_d7 import _d7_conclusion

    def frame(cl: tuple[str, str], tc: tuple[str, str]) -> pd.DataFrame:
        rows = [
            {"segment": "cl", "method": "B1", "deciding": True, "category": cl[0], "reason": cl[1]},
            {"segment": "tc", "method": "B1", "deciding": True, "category": tc[0], "reason": tc[1]},
            {"segment": "cl", "method": "B0", "deciding": False, "category": "", "reason": ""},
        ]
        return pd.DataFrame(rows)

    def overall(cl: tuple[str, str], tc: tuple[str, str]) -> tuple[str, str]:
        row = _d7_conclusion(frame(cl, tc)).set_index("segment").loc["overall"]
        return str(row["category"]), str(row["reason"])

    sufficient, weak, clear = (
        "Plan A is sufficient",
        "Insufficient evidence",
        "Clearly insufficient",
    )
    assert overall((sufficient, ""), (sufficient, "")) == (sufficient, "")
    assert overall((sufficient, ""), (weak, "")) == (weak, "")
    assert overall((clear, ""), (weak, "")) == (clear, "")
    assert overall((clear, ""), ("held_for_author", "out_of_range")) == (
        "held_for_author",
        "tc:out_of_range",
    )
    assert overall(
        ("held_for_author", "no_lattice_point"), ("held_for_author", "out_of_range")
    ) == (
        "held_for_author",
        "cl:no_lattice_point;tc:out_of_range",
    )
    with pytest.raises(DataContractError, match="one deciding row"):
        _d7_conclusion(frame((sufficient, ""), (weak, "")).iloc[[0, 2]])
    with pytest.raises(DataContractError, match="unknown D7 category"):
        _d7_conclusion(frame(("", ""), (weak, "")))


def test_phase3_row_is_held_unless_cl_decides_and_its_contrast_is_computed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR6.3/F5, §11: no default counts as passing; a hold never calls ``phase3_choice``."""
    from scripts import phase1_d7

    calls: list[object] = []
    real_choice = phase1_d7.phase3_choice

    def spy(*args: object, **kwargs: object) -> object:
        calls.append(args)
        return real_choice(*args, **kwargs)

    monkeypatch.setattr(phase1_d7, "phase3_choice", spy)

    def d7(category_value: str, reason: str) -> pd.DataFrame:
        return pd.DataFrame(
            [{"segment": "cl", "deciding": True, "category": category_value, "reason": reason}]
        )

    def contrasts(status: str) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "segment": "cl",
                    "scheme": "LOAO",
                    "statistic": "B1g_minus_B1",
                    "estimate": -0.5 if status != "not_computed" else np.nan,
                    "jackknife_hi": -0.1 if status != "not_computed" else np.nan,
                    "bootstrap_lo": -0.9,
                    "bootstrap_hi": -0.2,
                    "bootstrap_computed": status != "not_computed",
                    "status": status,
                }
            ]
        )

    held = phase1_d7._phase3_row(d7("held_for_author", "out_of_range"), contrasts("computed"))
    assert (held["status"], held["reason"], held["primary"]) == (
        "held_for_author",
        "out_of_range",
        "",
    )
    missing = phase1_d7._phase3_row(d7("Insufficient evidence", ""), contrasts("not_computed"))
    assert (missing["status"], missing["reason"], missing["primary"]) == (
        "held_for_author",
        "contrast_not_computed",
        "",
    )
    flagged = phase1_d7._phase3_row(d7("Insufficient evidence", ""), contrasts("out_of_range"))
    assert (flagged["status"], flagged["reason"]) == ("held_for_author", "contrast_out_of_range")
    assert calls == []
    chosen = phase1_d7._phase3_row(d7("Insufficient evidence", ""), contrasts("computed"))
    assert (chosen["status"], chosen["primary"], chosen["cl_category"]) == (
        "computed",
        "B1g",
        "Insufficient evidence",
    )
    assert len(calls) == 1


def test_phase1_refuses_a_non_empty_output_directory_before_any_scoring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FR6.3/T4: a Phase 1 run never writes beside another run's tables."""
    from scripts import phase1_d7

    root = _phase1_fixture_root(tmp_path)
    (root / "phase1").mkdir()
    (root / "phase1" / "d7_results.tsv").write_text("stale\n")
    called: list[str] = []

    def scored(*args: object, **kwargs: object) -> None:
        called.append("scored")
        raise AssertionError("the driver scored a segment before checking its output directory")

    monkeypatch.setattr(phase1_d7, "_observed_segment", scored)
    with pytest.raises(DataContractError, match="not empty"):
        run(root)
    assert called == [] and not (root / "runs").exists()


@pytest.mark.parametrize("column", ["expressed_cl", "eval_reason"])
def test_phase1_gene_group_columns_are_required_with_no_substitute(
    tmp_path: Path, column: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FR6.3/C1, §12: a missing gene_groups.tsv column raises; in_* is never read instead."""
    from lgi.tables import write_tsv
    from scripts import phase1_d7
    from scripts.phase1_d7 import _decile_strata, _rtilde_strata

    root = _phase1_fixture_root(tmp_path)
    path = phase1_d7._input(root, "gene_groups.tsv")
    full = pd.read_csv(path, sep="\t", keep_default_na=False)
    assert {"in_cl", "expressed_cl", "eval_reason"} <= set(full.columns)
    config = _observed_segment(root, "cl")
    groups = full.drop(columns=[column])
    if column == "expressed_cl":
        with pytest.raises(DataContractError, match="expressed_cl"):
            _decile_strata(config, groups, "cl")
    # _rtilde_strata calls _decile_strata first; with that replaced, the raise must come
    # from _rtilde_strata's own read of the column.
    with monkeypatch.context() as patch:
        patch.setattr(phase1_d7, "_decile_strata", lambda *args, **kwargs: {})
        with pytest.raises(DataContractError, match=column):
            _rtilde_strata(config, groups, "cl")
    write_tsv(groups, path)
    with pytest.raises(DataContractError, match=column):
        _observed_segment(root, "cl")


def test_phase1_rejects_a_replicate_label_on_both_sides(tmp_path: Path) -> None:
    """FR6.3/F12: the jackknife's clusters must be distinguishable across the two sides."""
    root = _phase1_fixture_root(tmp_path)
    config = _observed_segment(root, "tc")
    design = dict(config["design"])
    clash = str(design["source_replicates"][0][0])
    design["target_replicates"] = [[clash, *labels[1:]] for labels in design["target_replicates"]]
    config = {**config, "design": design}
    with pytest.raises(DataContractError, match="on both sides"):
        _score_segment(root, config, pd.DataFrame(), pd.DataFrame(), "tc")
    with pytest.raises(DataContractError, match="on both sides"):
        _phase1_contrasts(config, pd.DataFrame(), pd.DataFrame(), "tc", pd.DataFrame())


def test_e2prime_with_a_non_finite_jackknife_is_not_computed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FR6.3/F12: a non-finite interval is written as not computed, never categorized."""
    from scripts import phase1_d7

    root = _phase1_fixture_root(tmp_path)
    config = _observed_segment(root, "tc")
    nan = float("nan")
    monkeypatch.setattr(
        phase1_d7, "jackknife", lambda *args, **kwargs: SimpleNamespace(lo=nan, hi=nan, se=nan)
    )
    row = phase1_d7._e2prime_phase1(root, config, phase1_d7._read(root, "e2prime_r0.tsv"))
    assert (row["status"], row["category"]) == ("not_computed", "")
    assert np.isnan(row["jackknife_lo"]) and np.isfinite(row["r_tilde"])


def test_r0_inverse_envelope_is_global_not_the_spread_at_the_nearest_point() -> None:
    """P7c/M37 (FR6.4): out of range is judged on the lattice-wide envelope, not Σ at p*.

    The four kappa = 1 grid rows have a wide tau SD (10), the kappa = 0 rows a narrow one
    (0.1), and the kappa SD is tiny (0.001), so no lookup point with kappa >= 0.05 can be
    nearest to h = (1.3, 0, 0): its kappa distance alone is (0.05 / 0.001)^2 = 2500. So
    p* = (1, 0, 0) at d^2 = (0.3 / 0.1)^2 = 9. The global tau envelope is 1 + 2 * 10 = 21,
    so h is in range; the spread at p* would give 1 + 2 * 0.1 = 1.2 < 1.3, out of range.
    """
    rows = [
        {
            "method": "B1",
            "segment": "cl",
            "scheme": "LOAO",
            "anchor_set": "candidate",
            "tau_sim": tau,
            "kappa_sim": kappa,
            "ell0": ell,
            "r0": 2.0 + tau + kappa + ell,
            "tau_hat_mean": tau,
            "kappa_hat_mean": kappa,
            "ell_hat_mean": ell,
            "tau_hat_sd": 10.0 if kappa == 1.0 else 0.1,
            "kappa_hat_sd": 0.001,
            "ell_hat_sd": 0.1,
        }
        for tau in (0.0, 1.0)
        for kappa in (0.0, 1.0)
        for ell in (-1.0, 1.0)
    ]
    p_star, r0, out, d2 = r0_inverse(
        pd.DataFrame(rows), "B1", "cl", "LOAO", (1.3, 0.0, 0.0), anchor_set="candidate"
    )
    assert p_star == (1.0, 0.0, 0.0)
    assert r0 == pytest.approx(3.0) and d2 == pytest.approx(9.0)
    assert not out


def test_phase1_holds_phase3_and_writes_the_pooled_lobo_row_when_cl_has_no_lattice_point(
    tmp_path: Path,
) -> None:
    """FR6.3/F3/F5: cl with no p* holds the conclusion and Phase 3; every LOBO row is written."""
    phase1 = run(_held_fixture_root(tmp_path, "cl_no_lattice_point")).parent
    assert {path.name for path in phase1.glob("*.tsv")} == _PHASE1_TABLES
    d7 = _read_phase1(phase1, "d7_results.tsv")
    cl = d7.loc[d7["segment"].eq("cl")]
    row = cl.loc[cl["deciding"].eq("true")].iloc[0]
    assert (row["category"], row["reason"], row["r_tilde"]) == (
        "held_for_author",
        "no_lattice_point",
        "",
    )
    lobo = cl.loc[cl["scheme"].eq("LOBO") & cl["method"].isin(["B1", "B1g"])]
    # Two batches and the pooled row for each method, none with an R-tilde.
    assert sorted(lobo.loc[lobo["method"].eq("B1"), "fold"]) == ["b1", "b2", "pooled"]
    assert set(lobo["r_tilde"]) == {""} and set(lobo["reason"]) == {"no_lattice_point"}
    assert set(lobo.loc[lobo["fold"].eq("pooled"), "n_batches_not_computed"]) == {"2"}
    b0_pooled = cl.loc[cl["scheme"].eq("LOBO") & cl["method"].eq("B0") & cl["fold"].eq("pooled")]
    assert len(b0_pooled) == 1 and b0_pooled["r_tilde"].iloc[0] != ""
    conclusion = _read_phase1(phase1, "d7_conclusion.tsv").set_index("segment")
    assert conclusion.loc["overall", ["category", "reason"]].tolist() == [
        "held_for_author",
        "cl:no_lattice_point",
    ]
    phase3 = _read_phase1(phase1, "phase3.tsv").iloc[0]
    assert (phase3["status"], phase3["reason"], phase3["primary"]) == (
        "held_for_author",
        "no_lattice_point",
        "",
    )
    contrasts = _read_phase1(phase1, "contrasts.tsv")
    assert set(contrasts.loc[contrasts["segment"].eq("cl"), "status"]) == {"not_computed"}
    tier = _read_phase1(phase1, "sensitivity_tier.tsv").iloc[0]
    # The tier reads its own rows of r0.tsv, which this root leaves untouched.
    assert tier["status"] == "computed"


def test_borrowing_check_flags_out_of_range_and_skips_no_lattice_point(monkeypatch) -> None:
    """FR6.3/R3: §7's borrowing check carries the tc inverse's state, as the tier does."""
    groups, tc_config, cl_config = _borrowing_fixture()
    point = (0.0, 0.0, 0.0)
    states = {
        "computed": (point, 2.0, False, 0.0),
        "out_of_range": (point, 2.0, True, 0.0),
        "not_computed": (None, float("nan"), True, float("inf")),
    }
    tables = {}
    for name, inverse in states.items():
        monkeypatch.setattr("scripts.phase1_d7.r0_inverse", lambda *a, _i=inverse, **k: _i)
        tables[name] = _borrowing_check(groups, tc_config, cl_config, pd.DataFrame())
    assert set(tables["computed"]["status"]) == {"computed"}
    assert set(tables["computed"]["reason"]) == {""}
    flagged = tables["out_of_range"]
    assert set(flagged["status"]) == {"out_of_range"} and set(flagged["reason"]) == {"out_of_range"}
    # D30 = A2: the flagged values equal the ordinary ones; only the flag differs.
    np.testing.assert_allclose(flagged["r_tilde"], tables["computed"]["r_tilde"])
    missing = tables["not_computed"]
    assert set(missing["status"]) == {"not_computed"}
    assert set(missing["reason"]) == {"no_lattice_point"}
    assert missing["r_tilde"].isna().all() and missing["r0"].isna().all()


def test_v6_table_mixes_a_not_computable_segment_with_computed_rows(tmp_path: Path) -> None:
    """FR6.5 dry-run finding: one segment without V6 rows beside one with them is writable.

    At real size cl has V6 rows and tc may have none (or the reverse). The row of the
    segment without any carries no ``aligned`` or ``b_family_identical`` value; the
    table must keep both columns boolean, with an empty cell there.
    """
    from lgi.tables import write_tsv
    from scripts.phase1_d7 import V6_COLUMNS, _v6_table

    computed = {
        "segment": "cl",
        "method": "B1",
        "group": "AB",
        "gene": "g1",
        "peak_axis": 1.0,
        "target_peak_axis": 1.0,
        "aligned": True,
        "group_positions": "1.0|2.0|3.0",
        "alignment": 1.0,
        "b_family_identical": False,
        "status": "computed",
        "gene_count": 1,
        "genes_excluded": 0,
    }
    absent = {"segment": "tc", "status": "not_computable", "gene_count": 0, "genes_excluded": 0}
    # The plain frame is what the driver wrote before, and it cannot be written.
    with pytest.raises(DataContractError, match="aligned"):
        write_tsv(pd.DataFrame([computed, absent], columns=V6_COLUMNS), tmp_path / "plain.tsv")
    write_tsv(_v6_table([computed, absent]), tmp_path / "v6.tsv")
    table = pd.read_csv(tmp_path / "v6.tsv", sep="\t", keep_default_na=False, dtype=str)
    assert table.columns.tolist() == V6_COLUMNS
    assert table["aligned"].tolist() == ["true", ""]
    assert table["b_family_identical"].tolist() == ["false", ""]
    assert table["status"].tolist() == ["computed", "not_computable"]
