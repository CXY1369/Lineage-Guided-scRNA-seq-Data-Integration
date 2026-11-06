"""Write phase 0a observation, unit, and preliminary anchor census tables."""

from __future__ import annotations

import anndata
import pandas as pd

from lgi.anchors import build_units, check_unit, observations, stage_sort_key
from lgi.paths import DERIVED_DIR
from lgi.provenance import start_run


def _census(rows: list[dict[str, object]]) -> pd.DataFrame:
    grouped: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(str(row["stages_a"]), []).append(row)
    output = []
    for stages_a, group in grouped.items():
        output.append(
            {
                "stages_a": stages_a,
                "n_units": len(group),
                "n_p1_pass": sum(bool(row["p1_union_equal"]) for row in group),
                "n_p2_pass": sum(
                    bool(row["p2_disjoint_a"] and row["p2_disjoint_b"]) for row in group
                ),
                "n_p3_a_ge2": sum(int(row["p3_n_complete_a"]) >= 2 for row in group),
                "n_p3_b_ge2": sum(int(row["p3_n_complete_b"]) >= 2 for row in group),
                "n_cross_lineage": sum(bool(row["has_cross_lineage"]) for row in group),
            }
        )
    output.sort(
        key=lambda row: (
            (1, "")
            if not row["stages_a"]
            else (0, stage_sort_key(str(row["stages_a"].split(";", 1)[0])), str(row["stages_a"]))
        )
    )
    return pd.DataFrame(
        output,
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


if __name__ == "__main__":
    run = start_run("anchor_census", {})
    adata = {
        dataset: anndata.read_h5ad(DERIVED_DIR / f"h5ad/{dataset}.h5ad")
        for dataset in ("tintori", "cole", "large")
    }
    obs = {dataset: observations(value.obs) for dataset, value in adata.items()}
    output_dir = DERIVED_DIR / "anchors"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = []
    for dataset, frame in obs.items():
        path = output_dir / f"observations_{dataset}.tsv"
        frame.to_csv(
            path, sep="\t", index=False, na_rep="", lineterminator="\n", float_format="%.10g"
        )
        output_paths.append(path)
    for side_a, side_b in (("tintori", "cole"), ("cole", "large")):
        units = build_units(obs[side_a], obs[side_b])
        rows = [check_unit(unit, obs[side_a], obs[side_b], side_a, side_b) for unit in units]
        unit_path = output_dir / f"units_{side_a}_{side_b}.tsv"
        unit_frame = pd.DataFrame(rows).sort_values("unit_id", ignore_index=True)
        unit_frame.to_csv(
            unit_path, sep="\t", index=False, na_rep="", lineterminator="\n", float_format="%.10g"
        )
        census_path = output_dir / f"census_prelim_{side_a}_{side_b}.tsv"
        _census(rows).to_csv(
            census_path, sep="\t", index=False, na_rep="", lineterminator="\n", float_format="%.10g"
        )
        output_paths.extend([unit_path, census_path])
    for dataset in adata:
        run.add_input(DERIVED_DIR / f"h5ad/{dataset}.h5ad")
    for path in output_paths:
        run.add_output(path)
    run.finish()
