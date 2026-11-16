"""Implement the Phase 1 power, validity, and calibration simulation primitives.

Inputs
------
One dataset's observed window means and replicate variances, simulation hyperparameters,
and caller-owned random generators.

Outputs
-------
Synthetic replicate windows, R0 summaries, scenario summaries, margin calibrations, and
E2-prime null draws.

Design references
-----------------
Phase 0d1 task spec §§5.1–5.3 and implementation charter §2.8.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_distribution

from lgi.errors import DataContractError

PREREG_SEED = 20261115
D7_MARGIN = 0.25
LAMBDA_24 = 11.0 / 30.0
CP_LEVEL = 0.95


@dataclass(frozen=True)
class SimulationResult:
    """Store one simulated source/target dataset."""

    source_replicates: list[np.ndarray]
    target_replicates: list[np.ndarray]
    source_means: np.ndarray
    target_means: np.ndarray
    target_truth: np.ndarray
    offsets: np.ndarray
    scales: np.ndarray


@dataclass(frozen=True)
class MarginCalibration:
    """Store a common-random-number margin bisection."""

    c_m: float
    steps: int
    evaluations: int
    c_values: np.ndarray
    mean_by_c: np.ndarray
    no_p_count: int


def _design_counts(design: Mapping[str, Any] | pd.DataFrame, key: str) -> np.ndarray:
    """Read one positive per-window count vector from a design object."""
    values = design[key] if isinstance(design, Mapping) else design[key].to_numpy()
    result = np.asarray(values, dtype=int)
    if result.ndim != 1 or result.size == 0 or (result < 1).any():
        raise DataContractError(f"design {key!r} must contain positive per-window counts")
    return result


def _replicate_labels(
    design: Mapping[str, Any] | pd.DataFrame,
    key: str,
    counts: np.ndarray,
) -> list[list[str]]:
    """Read or synthesize deterministic replicate labels per window."""
    if isinstance(design, Mapping) and key in design:
        labels = [[str(item) for item in row] for row in design[key]]
        if len(labels) != len(counts) or any(
            len(row) != count for row, count in zip(labels, counts, strict=True)
        ):
            raise DataContractError(f"design {key!r} is not aligned with its count vector")
        return labels
    return [
        [f"{key}_{index}_{replicate}" for replicate in range(count)]
        for index, count in enumerate(counts)
    ]


def _stages(design: Mapping[str, Any] | pd.DataFrame, n_windows: int) -> list[str]:
    """Read stage labels or use one independent stage per window."""
    if isinstance(design, Mapping) and "stages" in design:
        values = [str(value) for value in design["stages"]]
        if len(values) != n_windows:
            raise DataContractError("design stages are not aligned with windows")
        return values
    return [str(index) for index in range(n_windows)]


def _window_arrays(values: np.ndarray, counts: np.ndarray) -> list[np.ndarray]:
    """Split one window-by-gene array into count-specific replicate rows."""
    return [np.repeat(values[index][None, :], count, axis=0) for index, count in enumerate(counts)]


def simulate(
    design: Mapping[str, Any] | pd.DataFrame,
    mu: np.ndarray,
    s2_source: np.ndarray,
    s2_target: np.ndarray,
    tau: float,
    kappa: float,
    ell0: float,
    eta: np.ndarray | None,
    *,
    rng: np.random.Generator,
    shared_share: float = 0.0,
) -> SimulationResult:
    """Generate one synthetic source/target replicate dataset.

    Parameters
    ----------
    design : mapping or pandas.DataFrame
        Per-window ``n_source`` and ``n_target`` counts, and optionally replicate labels
        and stage labels.
    mu : numpy.ndarray
        Source dataset's observed window means, shape ``(K, G)``.
    s2_source, s2_target : numpy.ndarray
        Per-window, per-gene sample variances for the two datasets.
    tau, kappa, ell0 : float
        Simulated location SD, log-scale SD, and mean log scale.
    eta : numpy.ndarray or None
        Extra target error by window and gene; ``None`` means zero.
    rng : numpy.random.Generator, keyword-only
        Caller-owned generator.
    shared_share : float, keyword-only, default=0.0
        Stage-specific replicate-effect variance share.

    Returns
    -------
    SimulationResult
        Replicate arrays, their means, target truth, and the generated gene parameters.

    Raises
    ------
    DataContractError
        If shapes, variances, counts, or the shared-effect share are invalid.

    Notes
    -----
    Design ref: phase 0d1 §5.2 and P11/P11c. Truth uses one dataset's observed window
    means; noise uses each dataset's own window variance. The supplied ``rng`` is the only
    randomness source.
    """
    source_truth = np.asarray(mu, dtype=float)
    source_variance = np.asarray(s2_source, dtype=float)
    target_variance = np.asarray(s2_target, dtype=float)
    if (
        source_truth.ndim != 2
        or source_variance.shape != source_truth.shape
        or target_variance.shape != source_truth.shape
    ):
        raise DataContractError("mu and simulated variance arrays must have shape (K, G)")
    if (
        not np.isfinite(source_truth).all()
        or not np.isfinite(source_variance).all()
        or not np.isfinite(target_variance).all()
    ):
        raise DataContractError("simulation inputs must be finite")
    if (source_variance < 0).any() or (target_variance < 0).any():
        raise DataContractError("simulation variances must be non-negative")
    if not 0 <= shared_share <= 1:
        raise DataContractError("shared_share must be between zero and one")
    n_source = _design_counts(design, "n_source")
    n_target = _design_counts(design, "n_target")
    if len(n_source) != source_truth.shape[0] or len(n_target) != source_truth.shape[0]:
        raise DataContractError("design count vectors do not match mu windows")
    source_labels = _replicate_labels(design, "source_replicates", n_source)
    target_labels = _replicate_labels(design, "target_replicates", n_target)
    stages = _stages(design, source_truth.shape[0])
    eta_values = np.zeros_like(source_truth) if eta is None else np.asarray(eta, dtype=float)
    if eta_values.shape != source_truth.shape or not np.isfinite(eta_values).all():
        raise DataContractError("eta must be finite and aligned with mu")
    offsets = rng.normal(0.0, float(tau), size=source_truth.shape[1])
    log_scales = rng.normal(float(ell0), float(kappa), size=source_truth.shape[1])
    scales = np.exp(log_scales)
    mean_source = source_truth.mean(axis=0)
    target_truth = (
        source_truth + offsets + (scales - 1.0) * (source_truth - mean_source) + eta_values
    )

    def draw_side(
        truth: np.ndarray,
        variance: np.ndarray,
        labels: list[list[str]],
        prefix: str,
    ) -> list[np.ndarray]:
        """Draw one dataset's replicate arrays with optional shared effects."""
        shared: dict[tuple[str, str], np.ndarray] = {}
        if shared_share:
            for window, stage in enumerate(stages):
                for label in labels[window]:
                    key = (label, stage)
                    if key not in shared:
                        present = [
                            index
                            for index, row in enumerate(labels)
                            if label in row and stages[index] == stage
                        ]
                        mean_variance = np.mean(variance[present], axis=0)
                        shared[key] = rng.normal(0.0, np.sqrt(shared_share * mean_variance))
        result: list[np.ndarray] = []
        for window, row_labels in enumerate(labels):
            residual_variance = (1.0 - shared_share) * variance[window]
            rows = []
            for label in row_labels:
                effect = shared.get((label, stages[window]), np.zeros(variance.shape[1]))
                rows.append(truth[window] + effect + rng.normal(0.0, np.sqrt(residual_variance)))
            result.append(np.asarray(rows, dtype=float))
        del prefix
        return result

    source_replicates = draw_side(source_truth, source_variance, source_labels, "source")
    target_replicates = draw_side(target_truth, target_variance, target_labels, "target")
    source_means = np.asarray([window.mean(axis=0) for window in source_replicates])
    target_means = np.asarray([window.mean(axis=0) for window in target_replicates])
    return SimulationResult(
        source_replicates,
        target_replicates,
        source_means,
        target_means,
        target_truth,
        offsets,
        scales,
    )


def _cp_bounds(successes: int, total: int) -> tuple[float, float]:
    """Return one-sided Clopper–Pearson bounds at CP_LEVEL."""
    if total <= 0:
        return float("nan"), float("nan")
    lower = (
        0.0
        if successes == 0
        else float(beta_distribution.ppf(1.0 - CP_LEVEL, successes, total - successes + 1))
    )
    upper = (
        1.0
        if successes == total
        else float(beta_distribution.ppf(CP_LEVEL, successes + 1, total - successes))
    )
    return lower, upper


def run_scenario(
    records: Sequence[Mapping[str, Any]],
    *,
    scenario: str,
    segment: str,
) -> pd.DataFrame:
    """Aggregate per-dataset simulation records into one power table row.

    Parameters
    ----------
    records : sequence of mappings
        Records with category flags, optional finite ``r_tilde``, and ``d2``. A true
        ``no_p`` record is out of range and contributes no mean R-tilde.
    scenario, segment : str
        Frozen scenario and segment labels.

    Returns
    -------
    pandas.DataFrame
        One deterministic summary row with rates, CP bounds, R-tilde summaries, d2
        summaries, and no-p count.

    Raises
    ------
    DataContractError
        If no records are supplied.

    Notes
    -----
    Design ref: phase 0d1 §§5.1–5.3, P18, and P34. The d2 quantile is computed over the
    null records supplied to this call, never over at-margin records.
    """
    if not records:
        raise DataContractError("run_scenario needs at least one simulation record")
    frame = pd.DataFrame(records)
    total = len(frame)
    sufficient = frame.get("sufficient", pd.Series(False, index=frame.index)).astype(bool)
    clearly = frame.get("clearly_insufficient", pd.Series(False, index=frame.index)).astype(bool)
    insufficient = ~(sufficient | clearly)
    no_p = frame.get("no_p", frame.get("out_of_range", pd.Series(False, index=frame.index))).astype(
        bool
    )
    values = pd.to_numeric(
        frame.get("r_tilde", pd.Series(np.nan, index=frame.index)), errors="coerce"
    )
    d2 = pd.to_numeric(frame.get("d2", pd.Series(np.nan, index=frame.index)), errors="coerce")
    d2 = d2.loc[~no_p]
    valid_values = values.loc[~no_p & values.notna()]
    lower_sufficient, upper_sufficient = _cp_bounds(int(sufficient.sum()), total)
    lower_insufficient, upper_insufficient = _cp_bounds(int(insufficient.sum()), total)
    lower_clearly, upper_clearly = _cp_bounds(int(clearly.sum()), total)
    return pd.DataFrame(
        [
            {
                "segment": segment,
                "scenario": scenario,
                "n": total,
                "p_sufficient": float(sufficient.mean()),
                "p_sufficient_lower": lower_sufficient,
                "p_sufficient_upper": upper_sufficient,
                "p_insufficient_evidence": float(insufficient.mean()),
                "p_insufficient_lower": lower_insufficient,
                "p_insufficient_upper": upper_insufficient,
                "p_clearly_insufficient": float(clearly.mean()),
                "p_clearly_lower": lower_clearly,
                "p_clearly_upper": upper_clearly,
                "out_of_range_share": float(no_p.mean()),
                "mean_r_tilde": float(valid_values.mean()) if not valid_values.empty else np.nan,
                "se_r_tilde": float(valid_values.sem(ddof=0)) if len(valid_values) else np.nan,
                "n_no_p": int(no_p.sum()),
                "d2_median": float(d2.median()),
                "d2_q99": float(d2.quantile(0.99)),
            }
        ]
    )


def r0_grid(
    records: Sequence[Mapping[str, Any]],
    *,
    method: str,
    segment: str,
    scheme: str,
    tau_sim: float,
    kappa_sim: float,
    ell0: float,
) -> pd.DataFrame:
    """Summarize simulated R0 datasets at one generating grid point.

    Parameters
    ----------
    records : sequence of mappings
        Records containing ``r_raw``, ``tau_hat``, ``kappa_hat``, and ``ell_bar``.
    method, segment, scheme : str
        Frozen lookup labels.
    tau_sim, kappa_sim, ell0 : float
        Generating coordinates.

    Returns
    -------
    pandas.DataFrame
        One R0 row with Monte Carlo SE and fitted-triple means/SDs.

    Raises
    ------
    DataContractError
        If the records are empty or a required field is absent.

    Notes
    -----
    Design ref: phase 0d1 §5.2 and P17/P23.
    """
    if not records:
        raise DataContractError("r0_grid needs at least one record")
    frame = pd.DataFrame(records)
    required = {"r_raw", "tau_hat", "kappa_hat", "ell_bar"}
    if not required.issubset(frame.columns):
        raise DataContractError(
            f"r0_grid records are missing columns {sorted(required - set(frame.columns))}"
        )
    values = frame[list(required)].astype(float)
    return pd.DataFrame(
        [
            {
                "method": method,
                "segment": segment,
                "scheme": scheme,
                "tau_sim": tau_sim,
                "kappa_sim": kappa_sim,
                "ell0": ell0,
                "r0": float(values["r_raw"].mean()),
                "r0_se": float(values["r_raw"].sem(ddof=0)),
                "tau_hat_mean": float(values["tau_hat"].mean()),
                "tau_hat_sd": float(values["tau_hat"].std(ddof=1) if len(values) > 1 else 0.0),
                "kappa_hat_mean": float(values["kappa_hat"].mean()),
                "kappa_hat_sd": float(values["kappa_hat"].std(ddof=1) if len(values) > 1 else 0.0),
                "ell_hat_mean": float(values["ell_bar"].mean()),
                "ell_hat_sd": float(values["ell_bar"].std(ddof=1) if len(values) > 1 else 0.0),
            }
        ]
    )


def calibrate_margin(
    evaluate: Callable[[float, Any], float | tuple[float, int]],
    *,
    base_draws: Any,
    target: float = 1.0 + D7_MARGIN,
    tolerance: float = 0.005,
) -> MarginCalibration:
    """Bisect the extra-error scale using common random numbers.

    Parameters
    ----------
    evaluate : callable
        Function ``evaluate(c, base_draws)`` returning a mean R-tilde, or a
        ``(mean, no_p_count)`` pair.
    base_draws : object
        Fixed draws reused at every bisection value.
    target : float, keyword-only, default=1.25
        Desired mean R-tilde.
    tolerance : float, keyword-only, default=0.005
        Stopping tolerance in c.

    Returns
    -------
    MarginCalibration
        Calibrated c, bisection step count, all 11 evaluations, sorted c diagnostics,
        and the no-p count at the selected c.

    Raises
    ------
    DataContractError
        If c=0 and c=2 do not bracket the target.

    Notes
    -----
    Design ref: phase 0d1 §5.2 and P11b/P32. Endpoint evaluations are included in the
    fixed 11-call count; no generator is created here.
    """

    def call(value: float) -> tuple[float, int]:
        """Evaluate one fixed-draw point."""
        result = evaluate(value, base_draws)
        if isinstance(result, tuple):
            return float(result[0]), int(result[1])
        return float(result), 0

    values: dict[float, tuple[float, int]] = {}
    values[0.0] = call(0.0)
    values[2.0] = call(2.0)
    if not values[0.0][0] < target < values[2.0][0]:
        raise DataContractError("margin bisection endpoints do not bracket target")
    low, high = 0.0, 2.0
    steps = 0
    while steps < 9 and high - low > tolerance:
        midpoint = (low + high) / 2.0
        values[midpoint] = call(midpoint)
        if values[midpoint][0] < target:
            low = midpoint
        else:
            high = midpoint
        steps += 1
    c_m = (low + high) / 2.0
    nearest = min(values, key=lambda value: abs(value - c_m))
    ordered = sorted(values.items())
    return MarginCalibration(
        c_m,
        steps,
        len(values),
        np.asarray([item[0] for item in ordered], dtype=float),
        np.asarray([item[1][0] for item in ordered], dtype=float),
        values[nearest][1],
    )


def simulate_e2prime(
    design: Mapping[str, Any] | pd.DataFrame,
    mu15: np.ndarray,
    mu28: np.ndarray,
    s2_tintori: np.ndarray,
    *,
    rng: np.random.Generator,
    lambda_24: float = LAMBDA_24,
) -> np.ndarray:
    """Draw Tintori 24-cell replicates around the fixed Cole interpolation truth.

    Parameters
    ----------
    design : mapping or pandas.DataFrame
        Object containing ``n_target`` per bracket window.
    mu15, mu28 : numpy.ndarray
        Cole 15 and Cole 28 means, shape ``(K, G)``.
    s2_tintori : numpy.ndarray
        Tintori per-window, per-gene variances.
    rng : numpy.random.Generator, keyword-only
        Caller-owned generator.
    lambda_24 : float, keyword-only, default=11/30
        Frozen interpolation weight.

    Returns
    -------
    numpy.ndarray
        Concatenated Tintori replicate rows.

    Raises
    ------
    DataContractError
        If inputs are incompatible or variances are invalid.

    Notes
    -----
    Design ref: phase 0d1 §8.3 and §5.2. The test unit's truth is built from Cole state
    means only; no Tintori value is used to fit the primary map.
    """
    earlier = np.asarray(mu15, dtype=float)
    later = np.asarray(mu28, dtype=float)
    variance = np.asarray(s2_tintori, dtype=float)
    if earlier.ndim != 2 or later.shape != earlier.shape or variance.shape != earlier.shape:
        raise DataContractError("E2-prime arrays must have shape (K, G)")
    if (
        not np.isfinite(earlier).all()
        or not np.isfinite(later).all()
        or not np.isfinite(variance).all()
        or (variance < 0).any()
    ):
        raise DataContractError(
            "E2-prime inputs must be finite and non-negative where variances apply"
        )
    counts = _design_counts(design, "n_target")
    if len(counts) != earlier.shape[0]:
        raise DataContractError("E2-prime count vector does not match windows")
    truth = (1.0 - lambda_24) * earlier + lambda_24 * later
    return np.vstack(
        [
            truth[index] + rng.normal(0.0, np.sqrt(variance[index]), size=(count, truth.shape[1]))
            for index, count in enumerate(counts)
        ]
    )
