"""Write calibration statistics used by the simulation-study pilot."""

from __future__ import annotations

import numpy as np
import pandas as pd

from lgi import simulate
from lgi.calibrate import (
    SNAPSHOT_DATASETS,
    calibrate_snapshot,
    counts_base,
    depth_summary,
    load_depth,
    load_snapshot,
    select_genes,
    snapshot_clusters,
)
from lgi.ontology import Ontology, read_table_s6
from lgi.paths import DERIVED_DIR, RAW_DIR
from lgi.provenance import start_run
from lgi.tables import write_tsv

SUMMARY_COLUMNS = (
    "dataset",
    "n_cells",
    "n_clusters",
    "n_clustered_cells",
    "n_excluded_cells",
    "df",
    "n_genes_total",
    "n_genes_kept",
    "depth_median",
    "depth_log_sd",
    "dispersion_median",
    "zero_fraction",
    "n_child_pairs",
    "child_median",
    "n_same_pairs",
    "same_median",
    "n_sister_pairs",
    "sister_median",
    "units_per_stage",
)


if __name__ == "__main__":
    run = start_run(
        "calibrate_sim",
        {"min_cluster_cells": 3, "min_mean_log": 0.5, "log_scale": 1e4},
    )
    h5ad_paths = {
        dataset: DERIVED_DIR / f"h5ad/{dataset}.h5ad" for dataset in ("tintori", "cole", "large")
    }
    packer_path = RAW_DIR / "packer2019/tables_s1_s6_s9_s12_s13_s15_s16.xlsx"
    ontology = Ontology.from_table_s6(read_table_s6(packer_path))
    snapshots = {
        dataset: load_snapshot(dataset, h5ad_paths[dataset]) for dataset in SNAPSHOT_DATASETS
    }
    results = [
        calibrate_snapshot(snapshots[dataset], ontology.parent) for dataset in SNAPSHOT_DATASETS
    ]
    cole = snapshots["cole"]
    cole_clusters, _ = snapshot_clusters(cole.obs)
    cole_selection = select_genes(simulate.log_normalize(cole.counts), cole_clusters)
    cole_base = counts_base(cole, cole_selection.keep)
    large_depth = load_depth(h5ad_paths["large"])
    large_median, large_log_sd = depth_summary(large_depth)
    large_summary = {column: "" for column in SUMMARY_COLUMNS}
    large_summary.update(
        {
            "dataset": "large",
            "n_cells": len(large_depth),
            "depth_median": large_median,
            "depth_log_sd": large_log_sd,
        }
    )

    output_dir = DERIVED_DIR / "sim"
    summary_path = output_dir / "calibration_summary.tsv"
    pairs_path = output_dir / "calibration_pairs.tsv"
    genes_path = output_dir / "calibration_genes.tsv"
    excluded_path = output_dir / "calibration_excluded.tsv"
    cole_base_path = output_dir / "cole_counts_base.tsv"
    cole_base_summary_path = output_dir / "cole_counts_base_summary.tsv"
    write_tsv(
        pd.DataFrame(
            [result.summary for result in results] + [large_summary], columns=SUMMARY_COLUMNS
        ),
        summary_path,
    )
    write_tsv(pd.concat([result.pairs for result in results], ignore_index=True), pairs_path)
    write_tsv(pd.concat([result.genes for result in results], ignore_index=True), genes_path)
    write_tsv(pd.concat([result.excluded for result in results], ignore_index=True), excluded_path)
    write_tsv(
        pd.DataFrame(
            {
                "gene": cole_base.genes,
                "total": cole_base.total,
                "base_log_expr": cole_base.base_log_expr,
            }
        ),
        cole_base_path,
    )
    write_tsv(
        pd.DataFrame(
            [
                {
                    "n_cells": len(cole.counts),
                    "n_genes": len(cole_base.genes),
                    "kept_fraction_median": float(np.median(cole_base.kept_fraction)),
                    "kept_fraction_pooled": float(
                        cole.counts[:, cole_selection.keep].sum() / cole.counts.sum()
                    ),
                }
            ]
        ),
        cole_base_summary_path,
    )

    for path in h5ad_paths.values():
        run.add_input(path)
    run.add_input(packer_path)
    for path in (
        summary_path,
        pairs_path,
        genes_path,
        excluded_path,
        cole_base_path,
        cole_base_summary_path,
    ):
        run.add_output(path)
    run.finish()
