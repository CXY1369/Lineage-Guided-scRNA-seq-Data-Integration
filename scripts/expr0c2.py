"""Run the phase 0c2 expression, ceiling, bias, V4, and flag pipeline."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

import anndata
import numpy as np
import pandas as pd

from lgi import ceiling, genegroups
from lgi.anchors import observations
from lgi.errors import DataContractError
from lgi.labels import parse_label_set, serialize_label_set
from lgi.paths import DERIVED_DIR
from lgi.provenance import start_run
from lgi.pseudobulk import log_cp10k, replicate_pseudobulks
from lgi.tables import write_tsv


def _read_tsv(path: Path) -> pd.DataFrame:
    """Read a project TSV without converting empty strings to missing values."""
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def _as_bool(value: object) -> bool:
    """Convert a project boolean spelling to bool."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).lower()
    if text not in {"true", "false"}:
        raise DataContractError(f"Expected true/false value, got {value!r}")
    return text == "true"


def _window_key(row: Mapping[str, object]) -> tuple[str, str, str]:
    """Return the stable key shared by 0c2 window tables."""
    return (str(row["unit_id"]), str(row["stage_a"]), str(row.get("stage_b", "")))


def _key_text(key: tuple[str, str, str]) -> str:
    """Serialize a window key for an internal DataFrame column."""
    return "/".join(key)


def _parse_list(value: object) -> list[str]:
    """Parse a semicolon-separated project list."""
    return [part for part in str(value).split(";") if part and part != "not_applicable"]


def _window_sets(row: Mapping[str, object], side: str) -> frozenset[frozenset[str]]:
    """Parse the 0c1 label-set list for one window side."""
    if "cells" in row and str(row.get("cells", "")):
        return frozenset({parse_label_set(str(row["cells"]))})
    value = str(row.get(f"labels_{side}", ""))
    result = frozenset(parse_label_set(item) for item in value.split(";") if item)
    if not result:
        raise DataContractError(f"Window {row.get('unit_id', '')!r} has no labels_{side}")
    return result


def _complete_ids(row: Mapping[str, object], side: str) -> frozenset[str]:
    """Parse complete embryo IDs from a 0c1 row."""
    return frozenset(_parse_list(row.get(f"p3_complete_embryos_{side}", "")))


def _read_observations(path: Path) -> tuple[anndata.AnnData, pd.DataFrame]:
    """Open one H5AD in backed read-only mode and build its anchor observations."""
    adata = anndata.read_h5ad(path, backed="r")
    return adata, observations(adata.obs)


def _gene_positions(adata: anndata.AnnData, genes: Sequence[str]) -> np.ndarray:
    """Return AnnData column positions for an ordered WBGene sequence."""
    positions = adata.var_names.get_indexer([str(gene) for gene in genes])
    if (positions < 0).any():
        missing = [str(genes[index]) for index in np.flatnonzero(positions < 0)]
        raise DataContractError(f"AnnData is missing requested WBGene columns: {missing}")
    return positions


def _rows_in_labels(
    frame: pd.DataFrame, label_sets: Collection[frozenset[str]], stage: str | None = None
) -> pd.DataFrame:
    """Select observations whose exact label set belongs to a window."""
    target_cells = frozenset().union(*label_sets)
    selected = frame.loc[
        frame["label_set"]
        .map(parse_label_set)
        .map(lambda value: value in label_sets or value.issubset(target_cells))
    ].copy()
    if stage is not None:
        selected = selected.loc[selected["stage_nominal"].astype(str).eq(stage)].copy()
    return selected


def _same_partition_for_window(
    row: Mapping[str, object],
    obs_cole: pd.DataFrame,
    eligibility: pd.DataFrame,
) -> bool:
    """Compute the CL partition comparison from complete Cole and eligible Large rows."""
    labels = _window_sets(row, "a")
    complete = _complete_ids(row, "a")
    cole = _rows_in_labels(obs_cole, labels, str(row["stage_a"]))
    cole = cole.loc[cole["embryo_id"].astype(str).isin(complete)]
    large = eligibility.loc[
        eligibility["unit_id"].astype(str).eq(str(row["unit_id"]))
        & eligibility["stage_a"].astype(str).eq(str(row["stage_a"]))
        & eligibility["eligible_b"].map(_as_bool)
    ]
    return ceiling.same_partition(cole["label_set"].tolist(), large["label_set"].tolist())


def _add_window_metadata(
    rows: pd.DataFrame,
    segment: str,
    eligibility: pd.DataFrame,
    obs_cole: pd.DataFrame,
) -> pd.DataFrame:
    """Add frozen gene-window memberships and final-status placeholders."""
    result = rows.copy()
    result["_row_order"] = np.arange(len(result), dtype=np.int64)
    if segment == "tc":
        result["in_gene_windows"] = result["status"].isin(["primary", "bracket"])
        result["in_tc_primary"] = result["status"].eq("primary")
        result["in_cl_candidate"] = False
        result["in_cl_with_sensitivity"] = False
        result["same_partition"] = pd.array([pd.NA] * len(result), dtype="boolean")
        result["status_0c2"] = result["status"]
    else:
        result["in_gene_windows"] = result["status_b"].isin(
            ["primary", "pending_bias_bound", "sensitivity_only"]
        )
        result["in_tc_primary"] = False
        result["in_cl_candidate"] = result["status_b"].isin(["primary", "pending_bias_bound"])
        result["in_cl_with_sensitivity"] = result["in_gene_windows"]
        result["same_partition"] = pd.array(
            [
                _same_partition_for_window(row, obs_cole, eligibility)
                for row in result.to_dict("records")
            ],
            dtype="boolean",
        )
        result["status_0c2"] = result["status_b"]
    return result


def _build_pseudobulks(
    segment: str,
    rows: pd.DataFrame,
    observations_by_dataset: Mapping[str, pd.DataFrame],
    adata_by_dataset: Mapping[str, anndata.AnnData],
    eligibility: pd.DataFrame,
) -> dict[
    tuple[str, str, tuple[str, str, str]], tuple[pd.DataFrame, np.ndarray, dict[str, object]]
]:
    """Build all requested window pseudobulks, retaining 0c1 row metadata."""
    if segment == "tc":
        datasets_and_sides = (("tintori", "a"), ("cole", "b"))
    else:
        datasets_and_sides = (("cole", "a"), ("large", "b"))
    result: dict[
        tuple[str, str, tuple[str, str, str]], tuple[pd.DataFrame, np.ndarray, dict[str, object]]
    ] = {}
    for row in rows.loc[rows["in_gene_windows"]].to_dict("records"):
        key = _window_key(row)
        for dataset, side in datasets_and_sides:
            frame, values = replicate_pseudobulks(
                row,
                side,
                observations_by_dataset[dataset],
                adata_by_dataset[dataset],
                eligibility if dataset == "large" else None,
            )
            if frame.empty:
                raise DataContractError(
                    f"Gene window {segment}/{dataset}/{key} has no replicate pseudobulk"
                )
            result[(segment, dataset, key)] = (frame, values, row)
    return result


def _mean_frame(
    store: Mapping[
        tuple[str, str, tuple[str, str, str]], tuple[pd.DataFrame, np.ndarray, dict[str, object]]
    ],
    segment: str,
    dataset: str,
    rows: pd.DataFrame,
    adata: anndata.AnnData,
    genes: Sequence[str],
) -> pd.DataFrame:
    """Build one dataset's window-mean matrix in WBGene row order."""
    positions = _gene_positions(adata, genes)
    result = pd.DataFrame(index=pd.Index([str(gene) for gene in genes], name="wbgene"))
    for row in rows.loc[rows["in_gene_windows"]].to_dict("records"):
        key = _window_key(row)
        frame, values, _ = store[(segment, dataset, key)]
        del frame
        result[_key_text(key)] = values.mean(axis=0)[positions]
    return result


def _max_means(
    means: Mapping[tuple[str, str], pd.DataFrame],
    tc_genes: Sequence[str],
    cl_genes: Sequence[str],
) -> pd.DataFrame:
    """Combine four dataset-specific maximum window means without cross-dataset averaging."""
    union = pd.Index(sorted(set(tc_genes) | set(cl_genes)), name="wbgene")
    result = pd.DataFrame(index=union)
    columns = (
        ("tc", "tintori", "max_mean_tintori_tc"),
        ("tc", "cole", "max_mean_cole_tc"),
        ("cl", "cole", "max_mean_cole_cl"),
        ("cl", "large", "max_mean_large_cl"),
    )
    for segment, dataset, name in columns:
        result[name] = means[(segment, dataset)].max(axis=1).reindex(union)
    return result


def _decile_series(mean_frame: pd.DataFrame, expressed: pd.Series) -> pd.Series:
    """Assign dataset-local deciles to expressed genes."""
    selected = mean_frame.index[expressed.reindex(mean_frame.index).fillna(False).astype(bool)]
    values = mean_frame.loc[selected].mean(axis=1).to_numpy(float)
    return pd.Series(genegroups.deciles(values, selected.tolist()), index=selected, dtype="Int64")


def _pseudobulk_table(
    segment: str,
    dataset: str,
    rows: pd.DataFrame,
    store: Mapping[
        tuple[str, str, tuple[str, str, str]], tuple[pd.DataFrame, np.ndarray, dict[str, object]]
    ],
    adata: anndata.AnnData,
    genes: Sequence[str],
) -> pd.DataFrame:
    """Render one pseudobulk output table with its prescribed columns and order."""
    positions = _gene_positions(adata, genes)
    output: list[dict[str, object]] = []
    for row in rows.loc[rows["in_gene_windows"]].to_dict("records"):
        key = _window_key(row)
        frame, values, _ = store[(segment, dataset, key)]
        for index, metadata in frame.iterrows():
            record: dict[str, object] = {
                "unit_id": row["unit_id"],
                "stage_a": row["stage_a"],
                "stage_b": row["stage_b"],
                "replicate": metadata["replicate"],
            }
            record.update(
                {
                    gene: round(float(value), 6)
                    for gene, value in zip(genes, values[index, positions], strict=True)
                }
            )
            output.append(record)
    return pd.DataFrame(output, columns=["unit_id", "stage_a", "stage_b", "replicate", *genes])


def _replicates_table(
    stores: Mapping[
        str,
        Mapping[
            tuple[str, str, tuple[str, str, str]],
            tuple[pd.DataFrame, np.ndarray, dict[str, object]],
        ],
    ],
    anchor_rows: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Render the replicate metadata table across both segments and datasets."""
    records: list[dict[str, object]] = []
    status_maps: dict[str, dict[tuple[str, str, str], dict[str, object]]] = {}
    for segment, rows in anchor_rows.items():
        status_maps[segment] = {_window_key(row): row for row in rows.to_dict("records")}
    for segment, store in stores.items():
        for (stored_segment, dataset, key), (frame, _values, _row) in store.items():
            del stored_segment
            row = status_maps[segment][key]
            for _, metadata in frame.iterrows():
                records.append(
                    {
                        "segment": segment,
                        "dataset": dataset,
                        "unit_id": row["unit_id"],
                        "stage_a": row["stage_a"],
                        "stage_b": row["stage_b"],
                        "status_0c2": row["status_0c2"],
                        "in_tc_primary": bool(row["in_tc_primary"]),
                        "in_cl_candidate": bool(row["in_cl_candidate"]),
                        "in_cl_with_sensitivity": bool(row["in_cl_with_sensitivity"]),
                        "same_partition": row["same_partition"],
                        "replicate": str(metadata["replicate"]),
                        "n_obs": int(metadata["n_obs"]),
                        "weight_sum": float(metadata["weight_sum"]),
                        "n_rescaled_labels": int(metadata["n_rescaled_labels"]),
                        "_row_order": int(row["_row_order"]),
                    }
                )
    result = pd.DataFrame(records)
    result = result.sort_values(
        ["segment", "dataset", "_row_order", "replicate"], ignore_index=True
    )
    result = result.drop(columns="_row_order")
    result["same_partition"] = pd.array(result["same_partition"], dtype="boolean")
    return result[
        [
            "segment",
            "dataset",
            "unit_id",
            "stage_a",
            "stage_b",
            "status_0c2",
            "in_tc_primary",
            "in_cl_candidate",
            "in_cl_with_sensitivity",
            "same_partition",
            "replicate",
            "n_obs",
            "weight_sum",
            "n_rescaled_labels",
        ]
    ]


def _anchor_sets_table(rows: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Render anchor-set memberships and final exclusive status in cl-first order."""
    records: list[dict[str, object]] = []
    for segment in ("cl", "tc"):
        for row in rows[segment].to_dict("records"):
            records.append(
                {
                    "segment": segment,
                    "unit_id": row["unit_id"],
                    "stage_a": row["stage_a"],
                    "stage_b": row["stage_b"],
                    "status_0c1": row["status_b"] if segment == "cl" else row["status"],
                    "status_0c2": row["status_0c2"],
                    "in_gene_windows": bool(row["in_gene_windows"]),
                    "in_tc_primary": bool(row["in_tc_primary"]),
                    "in_cl_candidate": bool(row["in_cl_candidate"]),
                    "in_cl_with_sensitivity": bool(row["in_cl_with_sensitivity"]),
                    "same_partition": row["same_partition"],
                    "_row_order": int(row["_row_order"]),
                }
            )
    result = pd.DataFrame(records).sort_values(["segment", "_row_order"], ignore_index=True)
    result["same_partition"] = pd.array(result["same_partition"], dtype="boolean")
    return result.drop(columns="_row_order")


def _array_windows(
    store: Mapping[
        tuple[str, str, tuple[str, str, str]], tuple[pd.DataFrame, np.ndarray, dict[str, object]]
    ],
    segment: str,
    dataset: str,
    rows: pd.DataFrame,
    adata: anndata.AnnData,
    genes: Sequence[str],
    predicate: pd.Series,
) -> tuple[list[np.ndarray], list[tuple[str, str, str]]]:
    """Extract ordered gene-subset replicate arrays for a frozen anchor set."""
    positions = _gene_positions(adata, genes)
    arrays: list[np.ndarray] = []
    keys: list[tuple[str, str, str]] = []
    for row in rows.loc[predicate].to_dict("records"):
        key = _window_key(row)
        _frame, values, _ = store[(segment, dataset, key)]
        arrays.append(values[:, positions])
        keys.append(key)
    return arrays, keys


def _noise_tables(
    stores: Mapping[
        str,
        Mapping[
            tuple[str, str, tuple[str, str, str]],
            tuple[pd.DataFrame, np.ndarray, dict[str, object]],
        ],
    ],
    rows_by_segment: Mapping[str, pd.DataFrame],
    means: Mapping[tuple[str, str], pd.DataFrame],
    groups: pd.DataFrame,
    deciles: Mapping[tuple[str, str], pd.Series],
    adata_by_dataset: Mapping[str, anndata.AnnData],
    genes_by_segment: Mapping[str, list[str]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[tuple[str, str, str], dict[str, object]]]:
    """Compute ceiling rows, summaries, window spreads, and reusable ceiling arrays."""
    noise_records: list[dict[str, object]] = []
    summary_records: list[dict[str, object]] = []
    window_records: list[dict[str, object]] = []
    cache: dict[tuple[str, str, str], dict[str, object]] = {}
    configs = (
        ("tc", "tintori", "primary", lambda row: bool(row["in_tc_primary"])),
        ("tc", "cole", "primary", lambda row: bool(row["in_tc_primary"])),
        ("cl", "cole", "candidate", lambda row: bool(row["in_cl_candidate"])),
        (
            "cl",
            "large",
            "candidate",
            lambda row: bool(row["in_cl_candidate"]),
        ),
        (
            "cl",
            "cole",
            "with_sensitivity",
            lambda row: bool(row["in_cl_with_sensitivity"]),
        ),
        (
            "cl",
            "large",
            "with_sensitivity",
            lambda row: bool(row["in_cl_with_sensitivity"]),
        ),
    )
    for segment, dataset, anchor_set, predicate_fn in configs:
        rows = rows_by_segment[segment]
        predicate = rows.apply(predicate_fn, axis=1)
        genes = genes_by_segment[segment]
        arrays, _keys = _array_windows(
            stores[segment], segment, dataset, rows, adata_by_dataset[dataset], genes, predicate
        )
        sigma, n_windows, n_reps, sigma_on, n_on, n_reps_on = ceiling.noise_ceiling(
            arrays, on_threshold=genegroups.EXPR_MIN
        )
        cache[(segment, dataset, anchor_set)] = {
            "genes": genes,
            "sigma": sigma,
            "n_windows": n_windows,
            "n_replicates": n_reps,
        }
        for index, gene in enumerate(genes):
            noise_records.append(
                {
                    "segment": segment,
                    "dataset": dataset,
                    "anchor_set": anchor_set,
                    "wbgene": gene,
                    "sigma": sigma[index],
                    "n_windows": n_windows,
                    "n_replicates": n_reps,
                    "sigma_on": sigma_on[index],
                    "n_windows_on": n_on[index],
                    "n_replicates_on": n_reps_on[index],
                }
            )
        group_column = "group_tc" if segment == "tc" else "group_cl"
        expression_column = "expressed_tc" if segment == "tc" else "expressed_cl"
        segment_groups = groups.set_index("wbgene").reindex(genes)
        for group_name in ("all", "estimation", "evaluation"):
            group_mask = segment_groups[expression_column].astype(bool)
            if group_name != "all":
                group_mask &= segment_groups[group_column].eq(group_name)
            decile_values = deciles[(segment, dataset)].reindex(genes)
            for decile in ["all", *range(1, genegroups.N_DECILES + 1)]:
                mask = group_mask.copy()
                if decile != "all":
                    mask &= decile_values.eq(decile)
                indices = np.flatnonzero(mask.to_numpy(dtype=bool))
                sigma_values = sigma[indices]
                on_values = sigma_on[indices]
                finite_on = np.isfinite(on_values)
                summary_records.append(
                    {
                        "segment": segment,
                        "dataset": dataset,
                        "anchor_set": anchor_set,
                        "gene_group": group_name,
                        "decile": decile,
                        "n_genes": len(indices),
                        "rms_sigma": (
                            float(np.sqrt(np.mean(sigma_values**2))) if len(indices) else np.nan
                        ),
                        "median_sigma": float(np.median(sigma_values)) if len(indices) else np.nan,
                        "n_genes_on": int(finite_on.sum()),
                        "rms_sigma_on": (
                            float(np.sqrt(np.mean(on_values[finite_on] ** 2)))
                            if finite_on.any()
                            else np.nan
                        ),
                        "median_sigma_on": (
                            float(np.median(on_values[finite_on])) if finite_on.any() else np.nan
                        ),
                    }
                )
    for segment in ("tc", "cl"):
        rows = rows_by_segment[segment]
        genes = genes_by_segment[segment]
        expression_column = "expressed_tc" if segment == "tc" else "expressed_cl"
        expressed = groups.set_index("wbgene").reindex(genes)[expression_column].astype(bool)
        for dataset in ("tintori", "cole") if segment == "tc" else ("cole", "large"):
            positions = _gene_positions(adata_by_dataset[dataset], genes)
            for row in rows.loc[rows["in_gene_windows"]].to_dict("records"):
                key = _window_key(row)
                frame, values, _ = stores[segment][(segment, dataset, key)]
                if len(frame) < 2:
                    continue
                standard_deviation = np.std(
                    values[:, positions][:, expressed.to_numpy()], axis=0, ddof=1
                )
                window_records.append(
                    {
                        "segment": segment,
                        "dataset": dataset,
                        "unit_id": row["unit_id"],
                        "stage_a": row["stage_a"],
                        "stage_b": row["stage_b"],
                        "status_0c2": row["status_0c2"],
                        "same_partition": row["same_partition"],
                        "n_replicates": len(frame),
                        "rms_replicate_sd": float(np.sqrt(np.mean(standard_deviation**2))),
                        "_row_order": row["_row_order"],
                    }
                )
    noise = pd.DataFrame(noise_records).sort_values(
        ["segment", "dataset", "anchor_set", "wbgene"], ignore_index=True
    )
    summary = pd.DataFrame(summary_records)
    summary["decile_order"] = summary["decile"].map(
        lambda value: 0 if value == "all" else int(value)
    )
    summary = summary.sort_values(
        ["segment", "dataset", "anchor_set", "gene_group", "decile_order"], ignore_index=True
    ).drop(columns="decile_order")
    windows = (
        pd.DataFrame(window_records)
        .sort_values(["segment", "dataset", "_row_order"], ignore_index=True)
        .drop(columns="_row_order")
    )
    windows["same_partition"] = pd.array(windows["same_partition"], dtype="boolean")
    return noise, summary, windows, cache


def _member_means(
    cole_obs: pd.DataFrame,
    adata: anndata.AnnData,
    members: Sequence[str],
    stage: str,
    genes: Sequence[str],
) -> tuple[np.ndarray, int, int]:
    """Estimate all member means from all Cole embryos at one separating stage."""
    positions = _gene_positions(adata, genes)
    rows: list[np.ndarray] = []
    obs_count = 0
    embryos: set[str] = set()
    for member in members:
        selected = cole_obs.loc[
            cole_obs["stage_nominal"].astype(str).eq(stage)
            & cole_obs["label_set"].map(parse_label_set).eq(frozenset({member}))
        ]
        if selected.empty:
            raise DataContractError(
                f"Cole has no one-member observations for {member!r} at {stage}"
            )
        embryo_values: list[np.ndarray] = []
        for embryo, group in selected.groupby("embryo_id", sort=True):
            values = log_cp10k(adata, group["obs_id"].astype(str).tolist())[:, positions]
            weights = pd.to_numeric(group["cells_per_library"], errors="raise").to_numpy(float)
            embryo_values.append(np.average(values, axis=0, weights=weights))
            embryos.add(str(embryo))
            obs_count += len(group)
        rows.append(np.mean(embryo_values, axis=0))
    return np.asarray(rows), obs_count, len(embryos)


def _apply_bound_rule(
    bound: np.ndarray, sigma: np.ndarray, estimation: np.ndarray
) -> dict[str, object]:
    """Apply the frozen bias ratio rule to a precomputed mixture bound."""
    zero = estimation & (sigma == 0)
    valid = estimation & np.isfinite(sigma) & (sigma > 0)
    if not valid.any():
        raise DataContractError("Bias bound has no estimation gene with positive sigma")
    ratio = np.full(len(sigma), np.nan, dtype=float)
    ratio[valid] = bound[valid] / sigma[valid]
    rms_bound = float(np.sqrt(np.mean(bound[valid] ** 2)))
    rms_ceiling = float(np.sqrt(np.mean(sigma[valid] ** 2)))
    rho = rms_bound / rms_ceiling
    return {
        "ratio": ratio,
        "rms_bound": rms_bound,
        "rms_ceiling": rms_ceiling,
        "rho": rho,
        "p90_gene_ratio": float(np.quantile(ratio[valid], 0.9)),
        "n_genes_excluded_zero_sigma": int(zero.sum()),
        "pass": bool(rho <= ceiling.BIAS_C),
    }


def _bias_tables(
    cl_rows: pd.DataFrame,
    eligibility: pd.DataFrame,
    cole_obs: pd.DataFrame,
    cole_adata: anndata.AnnData,
    genes: Sequence[str],
    groups: pd.DataFrame,
    candidate_sigma: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, str, str], str]]:
    """Compute pending-window bias bounds and final statuses."""
    gene_groups_frame = groups.set_index("wbgene").reindex(genes)
    estimation = gene_groups_frame["group_cl"].eq("estimation").to_numpy(bool)
    sigma = np.asarray(candidate_sigma, dtype=float)
    bias_rows: list[dict[str, object]] = []
    gene_rows: list[dict[str, object]] = []
    status_updates: dict[tuple[str, str, str], str] = {}
    pending = cl_rows.loc[cl_rows["status_b"].eq("pending_bias_bound")]
    for row in pending.to_dict("records"):
        key = _window_key(row)
        eligible = eligibility.loc[
            eligibility["unit_id"].astype(str).eq(str(row["unit_id"]))
            & eligibility["stage_a"].astype(str).eq(str(row["stage_a"]))
            & eligibility["eligible_b"].map(_as_bool)
        ]
        counts = eligible["label_set"].astype(str).value_counts().sort_index()
        total = int(counts.sum())
        label_sets = [parse_label_set(value) for value in counts.index]
        arrays: list[np.ndarray] = []
        all_members: list[np.ndarray] = []
        cole_obs_count = 0
        cole_embryos: set[str] = set()
        separating_stages: list[str] = []
        for label_set in label_sets:
            if len(label_set) == 1:
                arrays.append(np.zeros((1, len(genes)), dtype=float))
                continue
            members = sorted(label_set)
            stage = ceiling.separating_stage(set(members), cole_obs, str(row["stage_a"]))
            separating_stages.append(stage)
            member_values, n_obs, n_embryos = _member_means(
                cole_obs, cole_adata, members, stage, genes
            )
            arrays.append(member_values)
            all_members.append(member_values)
            cole_obs_count += n_obs
            del n_embryos
            selected = cole_obs.loc[
                cole_obs["stage_nominal"].astype(str).eq(stage)
                & cole_obs["label_set"]
                .map(parse_label_set)
                .isin([frozenset({member}) for member in members])
            ]
            cole_embryos.update(selected["embryo_id"].astype(str))
        shares = [int(count) / total for count in counts.tolist()]
        bound = ceiling.bias_bound_mixture(arrays, shares, ceiling.BIAS_W_HALF_WIDTH)
        rule = _apply_bound_rule(bound, sigma, estimation)
        valid = estimation & (sigma > 0)
        dmu = np.max(np.vstack(all_members), axis=0) - np.min(np.vstack(all_members), axis=0)
        dmu_ratio = np.full(len(genes), np.nan, dtype=float)
        dmu_ratio[valid] = dmu[valid] / sigma[valid]
        status = "primary" if bool(rule["pass"]) else "sensitivity_only"
        status_updates[key] = status
        bias_rows.append(
            {
                "unit_id": row["unit_id"],
                "stage_a": row["stage_a"],
                "members": ";".join(serialize_label_set(value) for value in label_sets),
                "k": max(len(value) for value in label_sets),
                "separating_stage": ";".join(sorted(set(separating_stages))),
                "n_cole_obs": cole_obs_count,
                "n_cole_embryos": len(cole_embryos),
                "rms_bound": rule["rms_bound"],
                "rms_ceiling": rule["rms_ceiling"],
                "rho": rule["rho"],
                "p90_gene_ratio": rule["p90_gene_ratio"],
                "dmu_q50": float(np.nanquantile(dmu_ratio, 0.5)),
                "dmu_q90": float(np.nanquantile(dmu_ratio, 0.9)),
                "dmu_q99": float(np.nanquantile(dmu_ratio, 0.99)),
                "n_genes_excluded_zero_sigma": rule["n_genes_excluded_zero_sigma"],
                "pass": rule["pass"],
                "status_0c2": status,
                "_row_order": row["_row_order"],
            }
        )
        for gene, bound_value, sigma_value, ratio_value in zip(
            genes, bound, sigma, rule["ratio"], strict=True
        ):
            if gene_groups_frame.loc[gene, "group_cl"] != "estimation":
                continue
            gene_rows.append(
                {
                    "unit_id": row["unit_id"],
                    "stage_a": row["stage_a"],
                    "wbgene": gene,
                    "bound": bound_value,
                    "sigma_large": sigma_value,
                    "ratio": ratio_value,
                    "_row_order": row["_row_order"],
                }
            )
    bias = (
        pd.DataFrame(bias_rows)
        .sort_values("_row_order", ignore_index=True)
        .drop(columns="_row_order")
    )
    bias_genes = (
        pd.DataFrame(gene_rows)
        .sort_values(["_row_order", "wbgene"], ignore_index=True)
        .drop(columns="_row_order")
    )
    return bias, bias_genes, status_updates


def _v4_tables(
    large_obs: pd.DataFrame,
    large_adata: anndata.AnnData,
    genes: Sequence[str],
    gene_deciles: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute V4 arrays, entering identity-batch pairs, and diagnostics."""
    lineage = large_obs.loc[
        large_obs["label_kind"].astype(str).eq("lineage")
        & large_obs["label_set"].map(parse_label_set).map(len).eq(1)
    ].copy()
    if lineage["batch"].astype(str).eq("Ce_wt_600_minutes").any():
        raise DataContractError("Ce_wt_600_minutes unexpectedly has a lineage observation")
    values: dict[str, dict[str, np.ndarray]] = {}
    positions = _gene_positions(large_adata, genes)
    for identity, identity_rows in lineage.groupby(
        lineage["label_set"].map(lambda value: serialize_label_set(parse_label_set(value))),
        sort=True,
    ):
        values[str(identity)] = {}
        for batch, batch_rows in identity_rows.groupby("batch", sort=True):
            if len(batch_rows) < ceiling.V4_MIN_CELLS:
                continue
            full = log_cp10k(large_adata, batch_rows["obs_id"].astype(str).tolist())
            values[str(identity)][str(batch)] = full[:, positions]
    result = ceiling.v4_statistic(values, gene_deciles=gene_deciles.reindex(genes).to_numpy(int))
    pair_records = [
        {"identity": identity, "batch": batch, "n_cells": len(array)}
        for identity, batches in sorted(values.items())
        for batch, array in sorted(batches.items())
        if len(batches) >= 2
    ]
    pairs = pd.DataFrame(pair_records, columns=["identity", "batch", "n_cells"])
    summary: list[dict[str, object]] = []
    for key in ("R", "pass", "n_identities", "n_pairs", "n_batches", "n_genes"):
        value = result[key]
        summary.append(
            {
                "scope": "overall",
                "key": key,
                "value": str(value).lower() if isinstance(value, bool) else value,
            }
        )
    summary.extend(
        {"scope": "batch", "key": key, "value": value}
        for key, value in result["R_by_batch"].items()
    )
    summary.extend(
        {"scope": "identity", "key": key, "value": value}
        for key, value in result["R_by_identity"].items()
    )
    summary.extend(
        {"scope": "decile", "key": str(key), "value": value}
        for key, value in result["R_by_decile"].items()
    )
    return pairs.sort_values(["identity", "batch"], ignore_index=True), pd.DataFrame(summary)


def _balance_table(
    groups: pd.DataFrame, deciles: Mapping[tuple[str, str], pd.Series]
) -> pd.DataFrame:
    """Render the held-out share per dataset-local expression decile."""
    records: list[dict[str, object]] = []
    for segment, expression_column in (("tc", "expressed_tc"), ("cl", "expressed_cl")):
        segment_groups = groups.set_index("wbgene")
        expressed = segment_groups[expression_column].astype(bool)
        for dataset in ("tintori", "cole") if segment == "tc" else ("cole", "large"):
            values = deciles[(segment, dataset)]
            for decile in range(1, genegroups.N_DECILES + 1):
                selected = values.index[
                    values.eq(decile) & expressed.reindex(values.index).astype(bool)
                ]
                held_out = selected.isin(
                    groups.loc[groups["hash_u"].astype(float) < genegroups.EVAL_FRACTION, "wbgene"]
                )
                records.append(
                    {
                        "segment": segment,
                        "dataset": dataset,
                        "decile": decile,
                        "n_genes": len(selected),
                        "n_held_out": int(held_out.sum()),
                        "share_held_out": float(held_out.mean()) if len(selected) else np.nan,
                    }
                )
    return pd.DataFrame(records).sort_values(["segment", "dataset", "decile"], ignore_index=True)


def _summary_table(
    groups: pd.DataFrame,
    means: Mapping[tuple[str, str], pd.DataFrame],
    tc_rows: pd.DataFrame,
    cl_rows: pd.DataFrame,
    rescaled: int,
    late: pd.Series,
    no_anchor: pd.Series,
    bias: pd.DataFrame,
) -> pd.DataFrame:
    """Render the frozen summary item order."""
    records: list[dict[str, object]] = []
    for segment, universe, datasets, expression_column, group_column in (
        (
            "tc",
            set(means[("tc", "tintori")].index),
            ("tintori", "cole"),
            "expressed_tc",
            "group_tc",
        ),
        ("cl", set(means[("cl", "cole")].index), ("cole", "large"), "expressed_cl", "group_cl"),
    ):
        segment_rows = groups.loc[groups["wbgene"].isin(universe)]
        records.append({"item": f"{segment}:n_universe", "value": len(universe)})
        for dataset in datasets:
            column = {
                ("tc", "tintori"): "max_mean_tintori_tc",
                ("tc", "cole"): "max_mean_cole_tc",
                ("cl", "cole"): "max_mean_cole_cl",
                ("cl", "large"): "max_mean_large_cl",
            }[(segment, dataset)]
            records.append(
                {
                    "item": f"{segment}:n_pass_{dataset}",
                    "value": int((segment_rows[column].astype(float) >= genegroups.EXPR_MIN).sum()),
                }
            )
        expressed = segment_rows[expression_column].astype(bool)
        records.extend(
            [
                {"item": f"{segment}:n_expressed", "value": int(expressed.sum())},
                {
                    "item": f"{segment}:n_evaluation",
                    "value": int((expressed & segment_rows[group_column].eq("evaluation")).sum()),
                },
                {
                    "item": f"{segment}:n_held_out",
                    "value": int((expressed & (segment_rows["hash_u"].astype(float) < 0.2)).sum()),
                },
                {
                    "item": f"{segment}:n_v6_candidate",
                    "value": int(
                        (expressed & segment_rows["eval_reason"].str.contains("v6_candidate")).sum()
                    ),
                },
                {
                    "item": f"{segment}:n_negative_control",
                    "value": int(
                        (
                            expressed & segment_rows["eval_reason"].str.contains("negative_control")
                        ).sum()
                    ),
                },
                {
                    "item": f"{segment}:n_estimation",
                    "value": int((expressed & segment_rows[group_column].eq("estimation")).sum()),
                },
            ]
        )
    indexed_groups = groups.set_index("wbgene")
    cl_expressed = indexed_groups["in_cl"] & indexed_groups["expressed_cl"]
    late_true = indexed_groups["late_tc"].fillna(False).astype(bool)
    no_true = indexed_groups["no_tc_primary_anchor"].fillna(False).astype(bool)
    records.extend(
        [
            {"item": "n_rescaled_label_groups", "value": rescaled},
            {"item": "n_late_tc", "value": int(late_true.sum())},
            {"item": "n_late_tc_cl_expressed", "value": int((late_true & cl_expressed).sum())},
            {
                "item": "n_no_tc_primary_anchor_cl_expressed",
                "value": int((no_true & cl_expressed).sum()),
            },
            {
                "item": "n_no_anchor_and_late",
                "value": int((no_true & late_true & cl_expressed).sum()),
            },
            {
                "item": "n_no_anchor_not_late",
                "value": int((no_true & ~late_true & cl_expressed).sum()),
            },
            {"item": "n_pending_pass", "value": int(bias["pass"].astype(bool).sum())},
            {"item": "n_pending_fail", "value": int((~bias["pass"].astype(bool)).sum())},
            {
                "item": "n_cl_primary_final",
                "value": int((cl_rows["status_0c2"] == "primary").sum()),
            },
            {"item": "n_tc_primary", "value": int((tc_rows["status_0c2"] == "primary").sum())},
        ]
    )
    return pd.DataFrame(records, columns=["item", "value"])


def _main() -> None:
    """Read 0c2 inputs, write every expression output, and finish the run record."""
    run = start_run("expr0c2", {})
    derived = DERIVED_DIR
    census_dir = derived / "census0c1"
    output_dir = derived / "expr0c2"
    h5ad_paths = {
        dataset: derived / f"h5ad/{dataset}.h5ad" for dataset in ("tintori", "cole", "large")
    }
    ws290_path = derived / "genes/ws290_genes.tsv"
    input_paths = [
        h5ad_paths["tintori"],
        h5ad_paths["cole"],
        h5ad_paths["large"],
        ws290_path,
        census_dir / "unitwin_tintori_cole.tsv",
        census_dir / "unitwin_cole_large.tsv",
        census_dir / "large_eligibility_cole_large.tsv",
        Path(__file__).resolve().parents[1] / "data/raw/cole2024/literature_markers.docx",
    ]
    for path in input_paths:
        run.add_input(path)
    adata_by_dataset: dict[str, anndata.AnnData] = {}
    try:
        observations_by_dataset: dict[str, pd.DataFrame] = {}
        for dataset, path in h5ad_paths.items():
            adata_by_dataset[dataset], observations_by_dataset[dataset] = _read_observations(path)
        ws290 = _read_tsv(ws290_path)
        unitwin_tc = _read_tsv(census_dir / "unitwin_tintori_cole.tsv")
        unitwin_cl = _read_tsv(census_dir / "unitwin_cole_large.tsv")
        eligibility = _read_tsv(census_dir / "large_eligibility_cole_large.tsv")
        tc_rows = _add_window_metadata(
            unitwin_tc,
            "tc",
            eligibility,
            observations_by_dataset["cole"],
        )
        cl_rows = _add_window_metadata(
            unitwin_cl,
            "cl",
            eligibility,
            observations_by_dataset["cole"],
        )
        rows_by_segment = {"tc": tc_rows, "cl": cl_rows}
        tc_genes = sorted(
            set(adata_by_dataset["tintori"].var_names) & set(adata_by_dataset["cole"].var_names)
        )
        cl_genes = sorted(
            set(adata_by_dataset["cole"].var_names) & set(adata_by_dataset["large"].var_names)
        )
        stores = {
            "tc": _build_pseudobulks(
                "tc", tc_rows, observations_by_dataset, adata_by_dataset, eligibility
            ),
            "cl": _build_pseudobulks(
                "cl", cl_rows, observations_by_dataset, adata_by_dataset, eligibility
            ),
        }
        means = {
            ("tc", "tintori"): _mean_frame(
                stores["tc"], "tc", "tintori", tc_rows, adata_by_dataset["tintori"], tc_genes
            ),
            ("tc", "cole"): _mean_frame(
                stores["tc"], "tc", "cole", tc_rows, adata_by_dataset["cole"], tc_genes
            ),
            ("cl", "cole"): _mean_frame(
                stores["cl"], "cl", "cole", cl_rows, adata_by_dataset["cole"], cl_genes
            ),
            ("cl", "large"): _mean_frame(
                stores["cl"], "cl", "large", cl_rows, adata_by_dataset["large"], cl_genes
            ),
        }
        primary_tc_rows = tc_rows.loc[tc_rows["in_tc_primary"]]
        bracket_tc_rows = tc_rows.loc[tc_rows["status"].eq("bracket")]
        primary_tintori = means[("tc", "tintori")].loc[
            :, [_key_text(_window_key(row)) for row in primary_tc_rows.to_dict("records")]
        ]
        primary_cole = means[("tc", "cole")].loc[
            :, [_key_text(_window_key(row)) for row in primary_tc_rows.to_dict("records")]
        ]
        bracket_tintori = means[("tc", "tintori")].loc[
            :, [_key_text(_window_key(row)) for row in bracket_tc_rows.to_dict("records")]
        ]
        bracket_cole = means[("tc", "cole")].loc[
            :, [_key_text(_window_key(row)) for row in bracket_tc_rows.to_dict("records")]
        ]
        tc_flags_index = pd.Index(sorted(set(tc_genes) | set(cl_genes)))
        no_anchor = ceiling.no_primary_anchor(primary_tintori, primary_cole, tc_genes).reindex(
            tc_flags_index
        )
        late = ceiling.late_genes(
            primary_tintori,
            primary_cole,
            bracket_tintori,
            bracket_cole,
            tc_genes,
        ).reindex(tc_flags_index)
        max_means = _max_means(means, tc_genes, cl_genes)
        marker_names = genegroups.read_literature_markers(input_paths[-1])
        marker_map = genegroups.map_names(sorted(set(marker_names)), ws290)
        negative_map = genegroups.map_names(genegroups.NEGATIVE_CONTROLS, ws290)
        groups = genegroups.gene_groups(
            ws290,
            max_means,
            tc_genes,
            cl_genes,
            marker_map.values(),
            negative_map.values(),
            no_anchor,
            late,
        )
        expressed_tc = groups.set_index("wbgene")["expressed_tc"]
        expressed_cl = groups.set_index("wbgene")["expressed_cl"]
        decile_map = {
            ("tc", "tintori"): _decile_series(means[("tc", "tintori")], expressed_tc),
            ("tc", "cole"): _decile_series(means[("tc", "cole")], expressed_tc),
            ("cl", "cole"): _decile_series(means[("cl", "cole")], expressed_cl),
            ("cl", "large"): _decile_series(means[("cl", "large")], expressed_cl),
        }
        noise, noise_summary, noise_windows, cache = _noise_tables(
            stores,
            rows_by_segment,
            means,
            groups,
            decile_map,
            adata_by_dataset,
            {"tc": tc_genes, "cl": cl_genes},
        )
        candidate_sigma = np.asarray(cache[("cl", "large", "candidate")]["sigma"], dtype=float)
        bias, bias_genes, status_updates = _bias_tables(
            cl_rows,
            eligibility,
            observations_by_dataset["cole"],
            adata_by_dataset["cole"],
            cl_genes,
            groups,
            candidate_sigma,
        )
        for key, status in status_updates.items():
            cl_rows.loc[
                cl_rows.apply(lambda row, current_key=key: _window_key(row) == current_key, axis=1),
                "status_0c2",
            ] = status
        noise_windows["status_0c2"] = noise_windows.apply(
            lambda row: (
                cl_rows.loc[
                    cl_rows.apply(lambda item: _window_key(item) == _window_key(row), axis=1),
                    "status_0c2",
                ].iloc[0]
                if row["segment"] == "cl"
                else row["status_0c2"]
            ),
            axis=1,
        )
        anchor_sets = _anchor_sets_table(rows_by_segment)
        replicates = _replicates_table(stores, rows_by_segment)
        pseudobulk_outputs = {
            "pseudobulk_tc_tintori.tsv": _pseudobulk_table(
                "tc",
                "tintori",
                tc_rows,
                stores["tc"],
                adata_by_dataset["tintori"],
                sorted(groups.loc[groups["expressed_tc"], "wbgene"]),
            ),
            "pseudobulk_tc_cole.tsv": _pseudobulk_table(
                "tc",
                "cole",
                tc_rows,
                stores["tc"],
                adata_by_dataset["cole"],
                sorted(groups.loc[groups["expressed_tc"], "wbgene"]),
            ),
            "pseudobulk_cl_cole.tsv": _pseudobulk_table(
                "cl",
                "cole",
                cl_rows,
                stores["cl"],
                adata_by_dataset["cole"],
                sorted(groups.loc[groups["expressed_cl"], "wbgene"]),
            ),
            "pseudobulk_cl_large.tsv": _pseudobulk_table(
                "cl",
                "large",
                cl_rows,
                stores["cl"],
                adata_by_dataset["large"],
                sorted(groups.loc[groups["expressed_cl"], "wbgene"]),
            ),
        }
        v4_genes = sorted(
            groups.loc[
                groups["in_cl"] & groups["expressed_cl"] & groups["group_cl"].eq("evaluation"),
                "wbgene",
            ]
        )
        v4_pairs, v4_summary = _v4_tables(
            observations_by_dataset["large"],
            adata_by_dataset["large"],
            v4_genes,
            decile_map[("cl", "large")],
        )
        decile_balance = _balance_table(groups, decile_map)
        summary = _summary_table(
            groups,
            means,
            tc_rows,
            cl_rows,
            int(replicates["n_rescaled_labels"].sum()),
            late,
            no_anchor,
            bias,
        )
        outputs: dict[str, pd.DataFrame] = {
            "gene_groups.tsv": groups,
            "anchor_sets.tsv": anchor_sets,
            "replicates.tsv": replicates,
            **pseudobulk_outputs,
            "noise_ceiling.tsv": noise,
            "noise_ceiling_summary.tsv": noise_summary,
            "noise_ceiling_windows.tsv": noise_windows,
            "decile_balance.tsv": decile_balance,
            "bias_bound.tsv": bias,
            "bias_bound_genes.tsv": bias_genes,
            "v4_pairs.tsv": v4_pairs,
            "v4_summary.tsv": v4_summary,
            "summary0c2.tsv": summary,
        }
        output_paths: list[Path] = []
        for name, frame in outputs.items():
            path = output_dir / name
            write_tsv(frame, path)
            output_paths.append(path)
        for path in output_paths:
            run.add_output(path)
        run.finish()
        print(f"wrote {len(output_paths)} tables under {output_dir}")
    finally:
        for adata in adata_by_dataset.values():
            adata.file.close()


if __name__ == "__main__":
    _main()
