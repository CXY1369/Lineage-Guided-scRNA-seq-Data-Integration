"""Pure statistics for the milestone 0b2b V gates."""

from __future__ import annotations

import numpy as np
import pandas as pd

Z975 = 1.959963984540054
PAIRING_RATES_COLUMNS = (
    "pair",
    "variant",
    "metric",
    "space",
    "n_near",
    "rate_near",
    "n_far",
    "rate_far",
    "n_bias",
    "bias_diff",
    "n_width_a",
    "median_width_a",
    "n_width_b",
    "median_width_b",
)
METRIC_DIFFERENCES_COLUMNS = (
    "scenario",
    "variant",
    "metric",
    "target",
    "n",
    "median_abs_diff",
    "q90_abs_diff",
)


def fisher_lower(rho: float, n: int) -> float:
    """Return the lower Fisher-z bound for a Spearman coefficient."""
    value = float(np.asarray(rho, dtype=np.float64))
    if (
        not np.isfinite(value)
        or not isinstance(n, (int, np.integer))
        or isinstance(n, bool)
        or n <= 3
        or not -1 < value < 1
    ):
        raise ValueError(
            f"rho must be finite and strictly between -1 and 1, n must be > 3: {rho}, {n}"
        )
    return float(np.tanh(np.arctanh(value) - Z975 * np.sqrt(1.06 / (n - 3))))


def pairing_table(pair_rows: pd.DataFrame) -> pd.DataFrame:
    """Join one A and one B s row for each paired analysis configuration."""
    rows = pair_rows.loc[pair_rows["target"] == "s"]
    if rows.empty:
        raise ValueError("pair_rows has no target='s' rows")
    if not rows["dataset"].isin(("A", "B")).all():
        raise ValueError("dataset must be 'A' or 'B'")
    key_columns = ["pair", "replicate", "variant", "metric", "space"]
    groups: dict[tuple[object, ...], list[pd.Series]] = {}
    for _, row in rows.iterrows():
        key = tuple(row[column] for column in key_columns)
        groups.setdefault(key, []).append(row)
    output: list[dict[str, object]] = []
    for key, group in groups.items():
        if len(group) != 2 or {str(row["dataset"]) for row in group} != {"A", "B"}:
            raise ValueError(f"expected exactly one A and one B row for key {key!r}")
        a = next(row for row in group if row["dataset"] == "A")
        b = next(row for row in group if row["dataset"] == "B")
        bounds = [a["post_lo"], a["post_hi"], b["post_lo"], b["post_hi"]]
        output.append(
            {
                **dict(zip(key_columns, key, strict=True)),
                "truth_pop_a": a["truth_pop"],
                "truth_pop_b": b["truth_pop"],
                "delta_truth": abs(a["truth_pop"] - b["truth_pop"]),
                "estimate_a": a["estimate"],
                "estimate_b": b["estimate"],
                "post_lo_a": a["post_lo"],
                "post_hi_a": a["post_hi"],
                "post_lo_b": b["post_lo"],
                "post_hi_b": b["post_hi"],
                "intersect": bool(
                    np.all(np.isfinite(np.asarray(bounds, dtype=np.float64)))
                    and max(a["post_lo"], b["post_lo"]) <= min(a["post_hi"], b["post_hi"])
                ),
            }
        )
    columns = (
        "pair",
        "replicate",
        "variant",
        "metric",
        "space",
        "truth_pop_a",
        "truth_pop_b",
        "delta_truth",
        "estimate_a",
        "estimate_b",
        "post_lo_a",
        "post_hi_a",
        "post_lo_b",
        "post_hi_b",
        "intersect",
    )
    return pd.DataFrame(output, columns=columns)


def _rate(intersects: np.ndarray, selected: np.ndarray) -> float:
    """Return an intersection share or NaN for an empty selection."""
    count = int(np.count_nonzero(selected))
    return float(np.count_nonzero(intersects[selected]) / count) if count else np.nan


def pairing_rates(table: pd.DataFrame, *, near: float, far: float) -> pd.DataFrame:
    """Summarize paired interval rates, bias differences, and widths."""
    near_value = float(np.asarray(near, dtype=np.float64))
    far_value = float(np.asarray(far, dtype=np.float64))
    if not np.isfinite(near_value) or not np.isfinite(far_value) or not 0 <= near_value < far_value:
        raise ValueError("near and far must be finite and satisfy 0 <= near < far")
    key_columns = ["pair", "variant", "metric", "space"]
    output: list[dict[str, object]] = []
    for key, group in table.groupby(key_columns, sort=False, dropna=False):
        delta = group["delta_truth"].to_numpy(dtype=np.float64)
        intersects = group["intersect"].to_numpy(dtype=bool)
        near_mask = np.isfinite(delta) & (delta <= near_value)
        far_mask = np.isfinite(delta) & (delta >= far_value)
        estimates_a = group["estimate_a"].to_numpy(dtype=np.float64)
        estimates_b = group["estimate_b"].to_numpy(dtype=np.float64)
        truth_a = group["truth_pop_a"].to_numpy(dtype=np.float64)
        truth_b = group["truth_pop_b"].to_numpy(dtype=np.float64)
        bias_mask = (
            np.isfinite(estimates_a)
            & np.isfinite(estimates_b)
            & np.isfinite(truth_a)
            & np.isfinite(truth_b)
        )
        lo_a = group["post_lo_a"].to_numpy(dtype=np.float64)
        hi_a = group["post_hi_a"].to_numpy(dtype=np.float64)
        lo_b = group["post_lo_b"].to_numpy(dtype=np.float64)
        hi_b = group["post_hi_b"].to_numpy(dtype=np.float64)
        width_a_mask = np.isfinite(lo_a) & np.isfinite(hi_a)
        width_b_mask = np.isfinite(lo_b) & np.isfinite(hi_b)
        output.append(
            {
                **dict(zip(key_columns, key, strict=True)),
                "n_near": int(np.count_nonzero(near_mask)),
                "rate_near": _rate(intersects, near_mask),
                "n_far": int(np.count_nonzero(far_mask)),
                "rate_far": _rate(intersects, far_mask),
                "n_bias": int(np.count_nonzero(bias_mask)),
                "bias_diff": (
                    float(np.median(estimates_b[bias_mask] - truth_b[bias_mask]))
                    - float(np.median(estimates_a[bias_mask] - truth_a[bias_mask]))
                    if np.any(bias_mask)
                    else np.nan
                ),
                "n_width_a": int(np.count_nonzero(width_a_mask)),
                "median_width_a": (
                    float(np.median(hi_a[width_a_mask] - lo_a[width_a_mask]))
                    if np.any(width_a_mask)
                    else np.nan
                ),
                "n_width_b": int(np.count_nonzero(width_b_mask)),
                "median_width_b": (
                    float(np.median(hi_b[width_b_mask] - lo_b[width_b_mask]))
                    if np.any(width_b_mask)
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(output, columns=PAIRING_RATES_COLUMNS)


def metric_differences(
    rows: pd.DataFrame, *, reference: str = "noise_shrink", space: str = "fixed4"
) -> pd.DataFrame:
    """Compare finite estimates with the reference metric in one analysis space."""
    filtered = rows.loc[rows["space"] == space].copy()
    if filtered.empty:
        raise ValueError("no rows remain for the requested space")
    key_columns = ["scenario", "replicate", "variant", "metric", "target"]
    if filtered.duplicated(key_columns).any():
        raise ValueError("metric rows must have unique keys")
    base_columns = ["scenario", "replicate", "variant", "target"]
    references: dict[tuple[object, ...], pd.Series] = {}
    for _, row in filtered.loc[filtered["metric"] == reference].iterrows():
        key = tuple(row[column] for column in base_columns)
        if key in references:
            raise ValueError(f"duplicate reference row for key {key!r}")
        references[key] = row
    groups: dict[tuple[object, ...], list[float]] = {}
    for _, row in filtered.loc[filtered["metric"] != reference].iterrows():
        base_key = tuple(row[column] for column in base_columns)
        if base_key not in references:
            raise ValueError(f"missing reference row for key {base_key!r}")
        key = (row["scenario"], row["variant"], row["metric"], row["target"])
        reference_value = references[base_key]["estimate"]
        estimate = row["estimate"]
        if np.isfinite(estimate) and np.isfinite(reference_value):
            groups.setdefault(key, []).append(abs(float(estimate) - float(reference_value)))
        else:
            groups.setdefault(key, [])
    output: list[dict[str, object]] = []
    for key, differences in groups.items():
        values = np.asarray(differences, dtype=np.float64)
        output.append(
            {
                "scenario": key[0],
                "variant": key[1],
                "metric": key[2],
                "target": key[3],
                "n": int(values.size),
                "median_abs_diff": float(np.median(values)) if values.size else np.nan,
                "q90_abs_diff": float(np.quantile(values, 0.9)) if values.size else np.nan,
            }
        )
    return pd.DataFrame(output, columns=METRIC_DIFFERENCES_COLUMNS)
