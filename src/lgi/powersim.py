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

from lgi.b1 import fit_b1, fit_b1g, predict_b0, predict_b1, predict_b1g
from lgi.endpoint import (
    category,
    decision_cell,
    folds,
    jackknife,
    r0_inverse,
    r_raw,
    v_weights,
)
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


def _replicate_means_and_counts(arrays: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return per-window means and replicate counts from a simulation draw."""
    if not arrays:
        raise DataContractError("simulation has no windows")
    if any(np.asarray(array).ndim != 2 for array in arrays):
        raise DataContractError("simulation windows must be two-dimensional")
    genes = np.asarray(arrays[0]).shape[1]
    if any(
        np.asarray(array).shape[1] != genes or np.asarray(array).shape[0] == 0 for array in arrays
    ):
        raise DataContractError("simulation windows have incompatible or empty shapes")
    return (
        np.asarray([np.asarray(array, dtype=float).mean(axis=0) for array in arrays]),
        np.asarray([np.asarray(array).shape[0] for array in arrays], dtype=float),
    )


def _fold_arrays(
    draw: SimulationResult,
    design: Mapping[str, Any],
    fold: Any,
    unit_ids: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Build training/test means and counts for one ordinary or LOBO fold."""
    source_arrays = draw.source_replicates
    target_arrays = draw.target_replicates
    _replicate_labels(design, "source_replicates", _design_counts(design, "n_source"))
    target_labels = _replicate_labels(
        design, "target_replicates", _design_counts(design, "n_target")
    )
    index = {unit: position for position, unit in enumerate(unit_ids)}
    train_indices = [index[unit] for unit in fold.train]
    test_indices = [index[unit] for unit in fold.test]
    held_batch = str(fold.held_out_batch) if fold.held_out_batch is not None else None

    def select(array: np.ndarray, labels: Sequence[str], keep: Callable[[str], bool]) -> np.ndarray:
        """Select replicate rows by a deterministic label predicate."""
        mask = np.asarray([keep(str(label)) for label in labels], dtype=bool)
        return np.asarray(array)[mask]

    if held_batch is None:
        train_source = [source_arrays[position] for position in train_indices]
        train_target = [target_arrays[position] for position in train_indices]
        test_source = [source_arrays[position] for position in test_indices]
        test_target = [target_arrays[position] for position in test_indices]
        single_target = False
    else:
        train_source = [source_arrays[position] for position in train_indices]
        train_target = [
            select(
                target_arrays[position], target_labels[position], lambda label: label != held_batch
            )
            for position in train_indices
        ]
        test_source = [source_arrays[position] for position in test_indices]
        test_target = [
            select(
                target_arrays[position], target_labels[position], lambda label: label == held_batch
            )
            for position in test_indices
        ]
        single_target = True
    if any(
        array.shape[0] == 0 for array in (*train_source, *train_target, *test_source, *test_target)
    ):
        raise DataContractError(f"Fold {fold.label!r} has an empty replicate window")
    train_source_mean, n_source = _replicate_means_and_counts(train_source)
    train_target_mean, n_target = _replicate_means_and_counts(train_target)
    test_source_mean, n_source_test = _replicate_means_and_counts(test_source)
    test_target_mean, n_target_test = _replicate_means_and_counts(test_target)
    return (
        train_source_mean,
        train_target_mean,
        test_source_mean,
        test_target_mean,
        np.concatenate([n_source[:, None], n_target[:, None]], axis=1),
        np.concatenate([n_source_test[:, None], n_target_test[:, None]], axis=1),
        single_target,
    )


def _score_method_terms(
    draw: SimulationResult,
    design: Mapping[str, Any],
    segment: str,
    scheme: str,
    method: str,
    sigma_source: np.ndarray,
    sigma_target: np.ndarray,
    estimation_mask: np.ndarray,
    r0_value: float,
    *,
    r0_out_of_range: bool = False,
    unit_ids: Sequence[str] | None = None,
    fold_label: str | None = None,
) -> tuple[float, float, float]:
    """Compute R-tilde and its numerator/denominator using the fold-level path."""
    anchors = design.get("anchors")
    frame = anchors if isinstance(anchors, pd.DataFrame) else pd.DataFrame(anchors)
    frame = frame.copy()
    frame["unit_id"] = frame["unit_id"].astype(str)
    ids = list(unit_ids or frame["unit_id"].astype(str))
    group_values = frame.get("group")
    if group_values is None:
        raise DataContractError("simulation anchors need founder groups")
    groups = group_values.astype(str).to_numpy()
    evaluation_mask = np.asarray(
        design.get("evaluation_mask", np.ones(sigma_source.size, dtype=bool)), dtype=bool
    )
    if evaluation_mask.shape != (sigma_source.size,) or not evaluation_mask.any():
        raise DataContractError("simulation evaluation_mask must select at least one gene")
    errors: list[np.ndarray] = []
    variances: list[np.ndarray] = []
    scheme_folds = folds(scheme, frame, segment=segment)
    if fold_label is not None:
        scheme_folds = [fold for fold in scheme_folds if fold.label == fold_label]
    for fold in scheme_folds:
        if scheme.lower().replace("_", "") in {"lobo", "batch", "batchout"} and len(fold.train) < 3:
            continue
        if len(fold.train) < 2:
            continue
        (
            x_train,
            z_train,
            x_test,
            z_test,
            train_counts,
            test_counts,
            single_target,
        ) = _fold_arrays(draw, design, fold, ids)
        train_indices = [ids.index(unit) for unit in fold.train]
        test_indices = [ids.index(unit) for unit in fold.test]
        groups_train = groups[train_indices]
        groups_test = groups[test_indices]
        if method == "B0":
            prediction = predict_b0(x_test)
            beta = np.ones(x_test.shape[1], dtype=float)
        elif method == "B1":
            fit = fit_b1(
                x_train,
                z_train,
                estimation_mask,
                sigma_source,
                sigma_target,
                train_counts[:, 0],
                train_counts[:, 1],
            )
            prediction = predict_b1(fit, x_test)
            beta = np.exp(2.0 * fit.ell_star)
        elif method == "B1g":
            fit = fit_b1g(
                x_train,
                z_train,
                groups_train,
                estimation_mask,
                sigma_source,
                sigma_target,
                train_counts[:, 0],
                train_counts[:, 1],
            )
            prediction = predict_b1g(fit, x_test, groups_test)
            beta = np.exp(2.0 * fit.b1.ell_star)
        else:
            raise DataContractError(f"Unknown simulation method {method!r}")
        errors.append((z_test[:, evaluation_mask] - prediction[:, evaluation_mask]).reshape(-1))
        variances.append(
            v_weights(
                sigma_target[evaluation_mask],
                sigma_source[evaluation_mask],
                test_counts[:, 1, None],
                test_counts[:, 0, None],
                beta[evaluation_mask],
                single_target=single_target,
            ).reshape(-1)
        )
    if not errors:
        return float("nan"), float("nan"), float("nan")
    error_values = np.concatenate(errors)
    variance_values = np.concatenate(variances)
    raw = r_raw(error_values, variance_values)
    if not np.isfinite(r0_value) or r0_value <= 0:
        raise DataContractError("R0 must be positive and finite")
    del r0_out_of_range
    return float(raw / r0_value), float(np.sum(error_values**2)), float(np.sum(variance_values))


def _score_method(
    draw: SimulationResult,
    design: Mapping[str, Any],
    segment: str,
    scheme: str,
    method: str,
    sigma_source: np.ndarray,
    sigma_target: np.ndarray,
    estimation_mask: np.ndarray,
    r0_value: float,
    *,
    r0_out_of_range: bool = False,
    unit_ids: Sequence[str] | None = None,
    fold_label: str | None = None,
) -> float:
    """Compute one method/scheme R-tilde using the fold-level prediction path."""
    return _score_method_terms(
        draw,
        design,
        segment,
        scheme,
        method,
        sigma_source,
        sigma_target,
        estimation_mask,
        r0_value,
        r0_out_of_range=r0_out_of_range,
        unit_ids=unit_ids,
        fold_label=fold_label,
    )[0]


def _fit_coordinates(
    draw: SimulationResult,
    design: Mapping[str, Any],
    sigma_source: np.ndarray,
    sigma_target: np.ndarray,
    estimation_mask: np.ndarray,
) -> tuple[float, float, float]:
    """Fit B1 on all simulated windows and return the R0 inverse coordinates."""
    source_means, source_counts = _replicate_means_and_counts(draw.source_replicates)
    target_means, target_counts = _replicate_means_and_counts(draw.target_replicates)
    fit = fit_b1(
        source_means,
        target_means,
        estimation_mask,
        sigma_source,
        sigma_target,
        source_counts,
        target_counts,
    )
    return fit.tau, fit.kappa, fit.ell_bar


def _delete_replicate(
    draw: SimulationResult, design: Mapping[str, Any], side: str, label: str
) -> SimulationResult:
    """Delete one source or target replicate from every simulated window."""
    arrays = draw.source_replicates if side == "source" else draw.target_replicates
    labels = _replicate_labels(design, f"{side}_replicates", _design_counts(design, f"n_{side}"))
    selected = [
        np.asarray(array)[np.asarray([str(value) != label for value in row], dtype=bool)]
        for array, row in zip(arrays, labels, strict=True)
    ]
    if any(array.shape[0] == 0 for array in selected):
        raise DataContractError(f"Deleting replicate {label!r} empties a simulation window")
    source = selected if side == "source" else draw.source_replicates
    target = selected if side == "target" else draw.target_replicates
    source_means, target_means = (
        _replicate_means_and_counts(source)[0],
        _replicate_means_and_counts(target)[0],
    )
    return SimulationResult(
        list(source),
        list(target),
        source_means,
        target_means,
        draw.target_truth,
        draw.offsets,
        draw.scales,
    )


def _run_dataset(
    design: Mapping[str, Any],
    draw: SimulationResult,
    sigma_source: np.ndarray,
    sigma_target: np.ndarray,
    estimation_mask: np.ndarray,
    r0_table: pd.DataFrame,
    availability: pd.DataFrame,
    segment: str,
    *,
    schemes: Sequence[str] = ("LOAO", "LOCO", "LOBO", "stage"),
    methods: Sequence[str] = ("B0", "B1", "B1g"),
    with_jackknife: bool = False,
    fold_label: str | None = None,
    coordinates: tuple[float, float, float] | None = None,
) -> list[dict[str, Any]]:
    """Run one simulated dataset through every requested B-family fold scheme.

    Notes
    -----
    Design ref: phase 0d1 §§4.2–5.2. This private helper is the per-dataset runner used
    by ``run_scenario`` callers and by ``scripts/prereg0d1.py``; it never creates a RNG.
    """
    anchors = design.get("anchors")
    frame = anchors if isinstance(anchors, pd.DataFrame) else pd.DataFrame(anchors)
    frame = frame.copy()
    frame["unit_id"] = frame["unit_id"].astype(str)
    unit_ids = frame["unit_id"].tolist()
    fitted_coordinates = (
        _fit_coordinates(draw, design, sigma_source, sigma_target, estimation_mask)
        if coordinates is None
        else tuple(float(value) for value in coordinates)
    )
    anchor_set = "candidate" if segment == "cl" else "primary"
    records: list[dict[str, Any]] = []
    for method in methods:
        for scheme in schemes:
            lookup_coordinates = (0.0, 0.0, 0.0) if method == "B0" else fitted_coordinates
            p_star, r0_value, out_of_range, d2 = r0_inverse(
                r0_table,
                method,
                segment,
                scheme,
                lookup_coordinates,
                anchor_set=anchor_set,
            )
            if p_star is None:
                record: dict[str, Any] = {
                    "method": method,
                    "segment": segment,
                    "scheme": scheme,
                    "r_raw": np.nan,
                    "r_tilde": np.nan,
                    "r0": np.nan,
                    "p_star": None,
                    "out_of_range": True,
                    "no_p": True,
                    "d2": np.inf,
                    "category": "held_for_author",
                    "reason": "no_lattice_point",
                    "sufficient": False,
                    "clearly_insufficient": False,
                }
                records.append(record)
                continue
            r_tilde = _score_method(
                draw,
                design,
                segment,
                scheme,
                method,
                np.asarray(sigma_source, dtype=float),
                np.asarray(sigma_target, dtype=float),
                np.asarray(estimation_mask, dtype=bool),
                r0_value,
                fold_label=fold_label,
                unit_ids=unit_ids,
            )
            if not np.isfinite(r_tilde):
                record = {
                    "method": method,
                    "segment": segment,
                    "scheme": scheme,
                    "r_raw": np.nan,
                    "r_tilde": np.nan,
                    "r0": r0_value,
                    "p_star": p_star,
                    "out_of_range": bool(out_of_range),
                    "no_p": False,
                    "d2": d2,
                    "category": "held_for_author",
                    "reason": "no_test_term",
                    "sufficient": False,
                    "clearly_insufficient": False,
                    "adverse_valid": False,
                }
                records.append(record)
                continue
            cell = decision_cell(p_star, availability)
            record = {
                "method": method,
                "segment": segment,
                "scheme": scheme,
                "r_raw": float(r_tilde * r0_value),
                "r_tilde": r_tilde,
                "r0": r0_value,
                "p_star": p_star,
                "out_of_range": bool(out_of_range),
                "no_p": False,
                "d2": d2,
                "category": "Insufficient evidence",
                "reason": "out_of_range" if out_of_range else "",
                "sufficient": False,
                "clearly_insufficient": False,
                "adverse_valid": bool(cell.adverse_valid),
            }
            if scheme.lower().replace("_", "") in {"lobo", "batch", "batchout"}:
                _, sum_d2, sum_v = _score_method_terms(
                    draw,
                    design,
                    segment,
                    scheme,
                    method,
                    np.asarray(sigma_source, dtype=float),
                    np.asarray(sigma_target, dtype=float),
                    np.asarray(estimation_mask, dtype=bool),
                    r0_value,
                    fold_label=fold_label,
                    unit_ids=unit_ids,
                )
                record.update({"sum_d2": sum_d2, "sum_v": sum_v})
            if with_jackknife and method == "B1" and scheme != "LOBO" and not out_of_range:
                deletion_values: dict[str, float] = {}
                source_labels = sorted(
                    {
                        str(value)
                        for row in _replicate_labels(
                            design, "source_replicates", _design_counts(design, "n_source")
                        )
                        for value in row
                    }
                )
                target_labels = sorted(
                    {
                        str(value)
                        for row in _replicate_labels(
                            design, "target_replicates", _design_counts(design, "n_target")
                        )
                        for value in row
                    }
                )
                for label in source_labels:
                    deleted = _delete_replicate(draw, design, "source", label)
                    deletion_values[label] = _score_method(
                        deleted,
                        design,
                        segment,
                        scheme,
                        method,
                        np.asarray(sigma_source, dtype=float),
                        np.asarray(sigma_target, dtype=float),
                        np.asarray(estimation_mask, dtype=bool),
                        r0_value,
                        fold_label=fold_label,
                        unit_ids=unit_ids,
                    )
                for label in target_labels:
                    deleted = _delete_replicate(draw, design, "target", label)
                    deletion_values[label] = _score_method(
                        deleted,
                        design,
                        segment,
                        scheme,
                        method,
                        np.asarray(sigma_source, dtype=float),
                        np.asarray(sigma_target, dtype=float),
                        np.asarray(estimation_mask, dtype=bool),
                        r0_value,
                        fold_label=fold_label,
                        unit_ids=unit_ids,
                    )
                result = jackknife(r_tilde, deletion_values, source_labels, target_labels)
                record.update(
                    {
                        "jackknife_lo": result.lo,
                        "jackknife_hi": result.hi,
                        "jackknife_se": result.se,
                        "category": category(
                            result.lo,
                            result.hi,
                            cell.sufficient and not out_of_range,
                        ),
                    }
                )
                if record["category"] == "Plan A is sufficient":
                    record["sufficient"] = True
                elif record["category"] == "Clearly insufficient" and cell.adverse_valid:
                    record["clearly_insufficient"] = True
                elif record["category"] == "Clearly insufficient":
                    record["category"] = "held_for_author"
                    record["reason"] = "adverse_valid_false"
            records.append(record)
    return records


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
    sufficient = (
        frame.get("sufficient", pd.Series(False, index=frame.index)).fillna(False).astype(bool)
    )
    clearly = (
        frame.get("clearly_insufficient", pd.Series(False, index=frame.index))
        .fillna(False)
        .astype(bool)
    )
    insufficient = ~(sufficient | clearly)
    no_p = frame.get("no_p", pd.Series(False, index=frame.index)).fillna(False).astype(bool)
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


def null_d2_quantile(records: Sequence[Mapping[str, Any]], *, segment: str) -> float:
    """Pool the 0.99 d² reference over one segment's null datasets.

    Parameters
    ----------
    records : sequence of mappings
        Per-dataset records containing ``segment``, ``scenario``, ``d2`` and optionally
        ``no_p``. Only null records with a finite p* contribute.
    segment : str, keyword-only
        Segment whose null reference is requested.

    Returns
    -------
    float
        The segment-specific 0.99 quantile, or NaN when no finite null d² exists.

    Raises
    ------
    DataContractError
        If records is empty.

    Notes
    -----
    Design ref: phase 0d1 §§4.3 and 5.3, P18 and P34. At-margin and other reported
    scenarios are never mixed into the availability reference.
    """
    if not records:
        raise DataContractError("null_d2_quantile needs at least one record")
    frame = pd.DataFrame(records)
    if "segment" not in frame.columns or "scenario" not in frame.columns:
        raise DataContractError("d2 records need segment and scenario columns")
    no_p = frame.get("no_p", pd.Series(False, index=frame.index)).fillna(False).astype(bool)
    values = pd.to_numeric(frame.get("d2", pd.Series(np.nan, index=frame.index)), errors="coerce")
    selected = values.loc[
        frame["segment"].astype(str).eq(str(segment))
        & frame["scenario"].astype(str).eq("null")
        & ~no_p
    ].dropna()
    return float(selected.quantile(0.99)) if not selected.empty else float("nan")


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
