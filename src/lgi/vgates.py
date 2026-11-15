"""Pure statistics for the milestone 0b2b and 0b2c V gates."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from scipy.stats import binomtest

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
PAIR_OUTCOME_COLUMNS = (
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
    "tail",
    "post_finite",
    "prior_finite",
    "post_raw",
    "prior_raw",
    "post_scored",
    "prior_scored",
)
POOLED_PAIRING_STATS = (
    "n_rows",
    "n_delta_nonfinite",
    "n_near",
    "k_near",
    "rate_near",
    "near_cp_lo",
    "near_cp_hi",
    "n_far",
    "k_far_post",
    "rate_far",
    "far_cp_lo",
    "far_cp_hi",
    "k_far_prior",
    "rate_far_prior",
    "post_only",
    "prior_only",
    "mcnemar_p",
)
POOLED_PAIRING_COLUMNS = ("platform", "variant", "metric", "space", *POOLED_PAIRING_STATS)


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


def _validate_pair_tail(near: float, far: float) -> tuple[float, float]:
    """Validate and return the two pairing-tail cutoffs."""
    near_value = float(np.asarray(near, dtype=np.float64))
    far_value = float(np.asarray(far, dtype=np.float64))
    if not np.isfinite(near_value) or not np.isfinite(far_value) or not 0 <= near_value < far_value:
        raise ValueError("near and far must be finite and satisfy 0 <= near < far")
    return near_value, far_value


def _paired_rows(pair_rows: pd.DataFrame) -> list[tuple[tuple[object, ...], pd.Series, pd.Series]]:
    """Validate and join the A/B rows in their first-appearance key order."""
    rows = pair_rows.loc[pair_rows["target"] == "s"]
    if rows.empty:
        raise ValueError("pair_rows has no target='s' rows")
    if not rows["dataset"].isin(("A", "B")).all():
        raise ValueError("dataset must be 'A' or 'B'")
    key_columns = ("pair", "replicate", "variant", "metric", "space")
    groups: dict[tuple[object, ...], list[pd.Series]] = {}
    for _, row in rows.iterrows():
        key = tuple(row[column] for column in key_columns)
        groups.setdefault(key, []).append(row)
    paired = []
    for key, group in groups.items():
        if len(group) != 2 or {row["dataset"] for row in group} != {"A", "B"}:
            raise ValueError(f"expected exactly one A and one B row for key {key!r}")
        paired.append(
            (
                key,
                next(row for row in group if row["dataset"] == "A"),
                next(row for row in group if row["dataset"] == "B"),
            )
        )
    return paired


def _interval_flags(a: pd.Series, b: pd.Series, prefix: str) -> tuple[bool, bool]:
    """Return finite and raw intersection flags for one interval kind."""
    bounds = np.asarray(
        [a[f"{prefix}_lo"], a[f"{prefix}_hi"], b[f"{prefix}_lo"], b[f"{prefix}_hi"]],
        dtype=np.float64,
    )
    finite = bool(np.all(np.isfinite(bounds)))
    raw = finite and max(a[f"{prefix}_lo"], b[f"{prefix}_lo"]) <= min(
        a[f"{prefix}_hi"], b[f"{prefix}_hi"]
    )
    return finite, bool(raw)


def pair_outcomes(pair_rows: pd.DataFrame, *, near: float, far: float) -> pd.DataFrame:
    """Score paired posterior and prior interval intersections by truth-distance tail."""
    near_value, far_value = _validate_pair_tail(near, far)
    output: list[dict[str, object]] = []
    for key, a, b in _paired_rows(pair_rows):
        truth_a = float(a["truth_pop"])
        truth_b = float(b["truth_pop"])
        delta = abs(truth_a - truth_b)
        if not np.isfinite(delta):
            tail = "nonfinite"
        elif delta <= near_value:
            tail = "near"
        elif delta >= far_value:
            tail = "far"
        else:
            tail = "middle"
        post_finite, post_raw = _interval_flags(a, b, "post")
        prior_finite, prior_raw = _interval_flags(a, b, "prior")
        post_scored = post_raw
        prior_scored = prior_raw
        if tail == "near" and not post_finite:
            post_scored = False
        if tail == "far":
            if not post_finite:
                post_scored = True
            if not prior_finite:
                prior_scored = False
        output.append(
            {
                **dict(zip(("pair", "replicate", "variant", "metric", "space"), key, strict=True)),
                "truth_pop_a": truth_a,
                "truth_pop_b": truth_b,
                "delta_truth": delta,
                "estimate_a": a["estimate"],
                "estimate_b": b["estimate"],
                "tail": tail,
                "post_finite": post_finite,
                "prior_finite": prior_finite,
                "post_raw": post_raw,
                "prior_raw": prior_raw,
                "post_scored": bool(post_scored),
                "prior_scored": bool(prior_scored),
            }
        )
    return pd.DataFrame(output, columns=PAIR_OUTCOME_COLUMNS)


def clopper_pearson(k: int, n: int) -> tuple[float, float]:
    """Return the exact two-sided 95% Clopper–Pearson interval."""
    if (
        isinstance(k, bool)
        or isinstance(n, bool)
        or not isinstance(k, (int, np.integer))
        or not isinstance(n, (int, np.integer))
        or n < 1
        or k < 0
        or k > n
    ):
        raise ValueError(f"invalid binomial counts k={k!r}, n={n!r}")
    lower = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    upper = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    return lower, upper


def mcnemar_exact(b: int, c: int) -> float:
    """Return the exact two-sided McNemar p-value for discordant counts."""
    if (
        isinstance(b, bool)
        or isinstance(c, bool)
        or not isinstance(b, (int, np.integer))
        or not isinstance(c, (int, np.integer))
        or b < 0
        or c < 0
    ):
        raise ValueError(f"discordant counts must be non-negative integers: {b!r}, {c!r}")
    if b + c == 0:
        return np.nan
    return float(binomtest(int(b), int(b + c), 0.5).pvalue)


def pooled_pairing(outcomes: pd.DataFrame, *, by: Sequence[str]) -> pd.DataFrame:
    """Pool scored pairing outcomes by the requested first-appearance keys."""
    by_columns = tuple(by)
    output: list[dict[str, object]] = []
    for key, group in outcomes.groupby(list(by_columns), sort=False, dropna=False):
        if len(by_columns) == 1 and not isinstance(key, tuple):
            key = (key,)
        tail = group["tail"].astype(str).to_numpy()
        delta = group["delta_truth"].to_numpy(dtype=np.float64)
        near = tail == "near"
        far = tail == "far"
        n_near = int(np.count_nonzero(near))
        n_far = int(np.count_nonzero(far))
        k_near = int(np.count_nonzero(group.loc[near, "post_scored"].to_numpy(dtype=bool)))
        k_far_post = int(np.count_nonzero(group.loc[far, "post_scored"].to_numpy(dtype=bool)))
        k_far_prior = int(np.count_nonzero(group.loc[far, "prior_scored"].to_numpy(dtype=bool)))
        near_interval = clopper_pearson(k_near, n_near) if n_near else (np.nan, np.nan)
        far_interval = clopper_pearson(k_far_post, n_far) if n_far else (np.nan, np.nan)
        post_only = int(
            np.count_nonzero(
                group.loc[far, "post_scored"].to_numpy(dtype=bool)
                & ~group.loc[far, "prior_scored"].to_numpy(dtype=bool)
            )
        )
        prior_only = int(
            np.count_nonzero(
                ~group.loc[far, "post_scored"].to_numpy(dtype=bool)
                & group.loc[far, "prior_scored"].to_numpy(dtype=bool)
            )
        )
        output.append(
            {
                **dict(zip(by_columns, key, strict=True)),
                "n_rows": int(len(group)),
                "n_delta_nonfinite": int(np.count_nonzero(~np.isfinite(delta))),
                "n_near": n_near,
                "k_near": k_near,
                "rate_near": float(k_near / n_near) if n_near else np.nan,
                "near_cp_lo": near_interval[0],
                "near_cp_hi": near_interval[1],
                "n_far": n_far,
                "k_far_post": k_far_post,
                "rate_far": float(k_far_post / n_far) if n_far else np.nan,
                "far_cp_lo": far_interval[0],
                "far_cp_hi": far_interval[1],
                "k_far_prior": k_far_prior,
                "rate_far_prior": float(k_far_prior / n_far) if n_far else np.nan,
                "post_only": post_only,
                "prior_only": prior_only,
                "mcnemar_p": mcnemar_exact(post_only, prior_only),
            }
        )
    return pd.DataFrame(output, columns=[*by_columns, *POOLED_PAIRING_STATS])


def _bootstrap_count(n_draws: int) -> int:
    """Validate and return a bootstrap draw count."""
    if isinstance(n_draws, bool) or not isinstance(n_draws, (int, np.integer)) or n_draws < 1:
        raise ValueError(f"n_draws must be a positive integer, got {n_draws!r}")
    return int(n_draws)


def bias_difference_bootstrap(
    err_a: Sequence[np.ndarray],
    err_b: Sequence[np.ndarray],
    *,
    rng: np.random.Generator,
    n_draws: int = 2000,
) -> tuple[float, float, float]:
    """Bootstrap a stratified difference of medians with joint indices per stratum."""
    if len(err_a) != len(err_b) or not err_a:
        raise ValueError("err_a and err_b must have the same non-empty number of strata")
    arrays_a = [np.asarray(values, dtype=np.float64) for values in err_a]
    arrays_b = [np.asarray(values, dtype=np.float64) for values in err_b]
    for values_a, values_b in zip(arrays_a, arrays_b, strict=True):
        if (
            values_a.ndim != 1
            or values_b.ndim != 1
            or values_a.size == 0
            or values_a.size != values_b.size
            or not np.all(np.isfinite(values_a))
            or not np.all(np.isfinite(values_b))
        ):
            raise ValueError("bootstrap strata must be finite 1-D arrays of equal positive length")
    draws = []
    for _ in range(_bootstrap_count(n_draws)):
        sampled_a = []
        sampled_b = []
        for values_a, values_b in zip(arrays_a, arrays_b, strict=True):
            indices = rng.integers(0, values_a.size, size=values_a.size)
            sampled_a.append(values_a[indices])
            sampled_b.append(values_b[indices])
        draws.append(
            float(np.median(np.concatenate(sampled_b)) - np.median(np.concatenate(sampled_a)))
        )
    draw_values = np.asarray(draws, dtype=np.float64)
    quantiles = np.quantile(draw_values, [0.025, 0.975], method="linear")
    point = float(np.median(np.concatenate(arrays_b)) - np.median(np.concatenate(arrays_a)))
    return point, float(quantiles[0]), float(quantiles[1])


def median_bootstrap(
    values: np.ndarray, *, rng: np.random.Generator, n_draws: int = 2000
) -> tuple[float, float, float]:
    """Bootstrap a median with ordinary resampling of one finite vector."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError("values must be a finite 1-D array with positive length")
    draws = [
        float(np.median(array[rng.integers(0, array.size, size=array.size)]))
        for _ in range(_bootstrap_count(n_draws))
    ]
    quantiles = np.quantile(np.asarray(draws), [0.025, 0.975], method="linear")
    return float(np.median(array)), float(quantiles[0]), float(quantiles[1])
