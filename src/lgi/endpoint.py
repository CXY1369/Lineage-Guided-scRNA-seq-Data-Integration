"""Implement the Phase 1 D7 endpoint and its fixed auxiliary rules.

Inputs
------
Anchor metadata, held-out errors and variances, frozen R0 simulation tables, and small
timing or bracket arrays for the preregistered auxiliary endpoints.

Outputs
-------
Hold-out folds, normalized ratios, intervals, category decisions, and V9/E2/V6 summaries.

Design references
-----------------
O1b amendment §§2.5–2.8, design v0.5 D7, and phase 0d1 task spec §§4 and 6–11.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from lgi.errors import DataContractError

D7_MARGIN = 0.25
D7_CI = 0.90
Z_CI = 1.6448536
BOOT_DISCARD_MAX = 0.10
N_BOOT = 2000
LAMBDA_24 = 11.0 / 30.0
V9_MAX = 0.25
PHASE3_ALPHA = 0.05
LOOKUP_STEP = (0.1, 0.05, 0.1)
RANGE_SD = 2.0


class BootstrapDiscard(Exception):
    """A bootstrap draw is discarded for one of the two documented reasons."""


@dataclass(frozen=True)
class Fold:
    """Describe one deterministic training/test split."""

    label: str
    test: tuple[str, ...]
    train: tuple[str, ...]
    held_out_batch: str | None = None


@dataclass(frozen=True)
class DecisionCell:
    """Store the local power/validity certification of one fitted point."""

    sufficient: bool
    adverse_valid: bool
    vertices: tuple[tuple[float, float, float], ...]
    inside_box: bool

    def __iter__(self):
        """Yield the two boolean decisions for convenient tuple unpacking."""
        yield self.sufficient
        yield self.adverse_valid


@dataclass(frozen=True)
class JackknifeResult:
    """Store a scalar estimate, cluster-jackknife SE, and interval."""

    value: float
    se: float
    lo: float
    hi: float
    deletions: dict[str, float]


@dataclass(frozen=True)
class BootstrapResult:
    """Store a percentile bootstrap interval and discard accounting."""

    lo: float
    hi: float
    values: np.ndarray
    discarded: int
    n_boot: int
    computed: bool

    @property
    def discard_share(self) -> float:
        """Return the discarded share of requested resamples."""
        return float(self.discarded / self.n_boot) if self.n_boot else 1.0


@dataclass(frozen=True)
class V9Result:
    """Store per-embryo V9 drift and its max-based gate."""

    value: float
    median: float
    per_embryo: dict[str, float]
    passes: bool


@dataclass(frozen=True)
class Phase3Choice:
    """Store the parametric method and optional Bonferroni benchmark choice."""

    primary: str
    benchmark: str | None
    z_m: float | None
    qualifying: tuple[str, ...]


def _clade_from_cells(cells: str, *, segment: str) -> str:
    """Derive one frozen LOCO clade from the cells in a unit-window."""
    names = [name for name in str(cells).split("|") if name]
    if not names:
        raise DataContractError("LOCO window has no cells")
    clades: set[str] = set()
    for name in names:
        if name.startswith("ABal"):
            clades.add("ABal")
        elif name.startswith("ABar"):
            clades.add("ABar")
        elif name.startswith("ABpl"):
            clades.add("ABpl")
        elif name.startswith("ABpr"):
            clades.add("ABpr")
        elif name.startswith("MS"):
            clades.add("MS")
        elif name.startswith("E"):
            clades.add("E")
        elif name.startswith("C"):
            clades.add("C")
        elif name.startswith("P3"):
            clades.add("P3")
        elif name in {"AB", "ABa", "ABp", "P0", "P1", "P2", "EMS"}:
            clades.add("pre")
        else:
            raise DataContractError(f"Cannot derive LOCO clade from cell {name!r} in {segment!r}")
    order = {
        name: index
        for index, name in enumerate(("ABal", "ABar", "ABpl", "ABpr", "C", "E", "MS", "P3", "pre"))
    }
    return "|".join(sorted(clades, key=lambda name: order[name]))


def _anchor_frame(anchors: pd.DataFrame | Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Normalize anchor metadata to a string-valued frame."""
    frame = anchors.copy() if isinstance(anchors, pd.DataFrame) else pd.DataFrame(anchors)
    if "unit_id" not in frame.columns:
        raise DataContractError("anchors must contain unit_id")
    frame = frame.copy()
    frame["unit_id"] = frame["unit_id"].astype(str)
    return frame.reset_index(drop=True)


def folds(
    scheme: str,
    anchors: pd.DataFrame | Sequence[Mapping[str, Any]],
    *,
    segment: str | None = None,
) -> list[Fold]:
    """Build the frozen LOAO, LOCO, LOBO, or leave-stage-out folds.

    Parameters
    ----------
    scheme : str
        ``LOAO``, ``LOCO``, ``LOBO``, or ``stage`` (full names are also accepted).
    anchors : pandas.DataFrame or sequence of mappings
        Anchor rows with ``unit_id`` and, for grouped schemes, ``clade``, ``stage``, or
        ``batch`` columns.
    segment : str, optional
        Segment label used for the fixed LOCO group order.

    Returns
    -------
    list[Fold]
        Folds in the spec's deterministic order.

    Raises
    ------
    DataContractError
        If a required grouping column is absent or the scheme is unknown.

    Notes
    -----
    Design ref: phase 0d1 §4.2 and P6. U0037 is excluded from both ABal and ABar
    training sets, but is tested only in the first (ABal) fold.
    """
    frame = _anchor_frame(anchors)
    normalized = scheme.lower().replace("leave_one_", "").replace("_", "")
    ids = frame["unit_id"].tolist()
    if normalized in {"loao", "anchor", "anchorout"}:
        return [
            Fold(unit_id, (unit_id,), tuple(other for other in ids if other != unit_id))
            for unit_id in ids
        ]
    if normalized in {"loco", "clade", "cladeout"}:
        if "clade" not in frame.columns:
            raise DataContractError("LOCO anchors need a clade column")
        if segment == "tc":
            order = ["ABal|ABar", "C", "E", "MS", "P3"]
        else:
            order = ["ABal", "ABar", "C", "MS"]
        available: list[str] = []
        for group in order:
            clades = frame["clade"].astype(str)
            if group in clades.tolist() or clades.str.contains(group, regex=False).any():
                available.append(group)
        if not available:
            available = list(dict.fromkeys(frame["clade"].astype(str)))
        result: list[Fold] = []
        first = True
        for group in available:
            memberships = (
                frame["clade"]
                .astype(str)
                .map(
                    lambda value, current=group: (
                        value == current if "|" in current else current in value.split("|")
                    )
                )
            )
            test_ids = frame.loc[memberships, "unit_id"].tolist()
            if "U0037" in test_ids and not first:
                test_ids.remove("U0037")
            train_ids = [unit_id for unit_id in ids if unit_id not in set(test_ids)]
            if "U0037" in ids and group in {"ABal", "ABar"}:
                train_ids = [unit_id for unit_id in train_ids if unit_id != "U0037"]
            result.append(Fold(group, tuple(test_ids), tuple(train_ids)))
            first = False
        return result
    if normalized in {"lobo", "batch", "batchout"}:
        if "batch" not in frame.columns:
            raise DataContractError("LOBO anchors need a batch column")
        batches: list[str] = []
        for value in frame["batch"].astype(str):
            for batch in value.split("|"):
                if batch and batch not in batches:
                    batches.append(batch)
        result = []
        for batch in batches:
            memberships = (
                frame["batch"].astype(str).map(lambda value, held=batch: held in value.split("|"))
            )
            test_ids = tuple(frame.loc[memberships, "unit_id"])
            train_ids = tuple(
                unit_id
                for unit_id, value in zip(ids, frame["batch"].astype(str), strict=True)
                if any(part and part != batch for part in value.split("|"))
            )
            result.append(Fold(batch, test_ids, train_ids, batch))
        return result
    if normalized in {"stage", "stageout", "leaveonestageout"}:
        if "stage" not in frame.columns:
            raise DataContractError("leave-stage-out anchors need a stage column")
        result = []
        for stage in dict.fromkeys(frame["stage"].astype(str)):
            test_ids = tuple(frame.loc[frame["stage"].astype(str) == stage, "unit_id"])
            train_ids = tuple(unit_id for unit_id in ids if unit_id not in test_ids)
            result.append(Fold(stage, test_ids, train_ids))
        return result
    raise DataContractError(f"Unknown hold-out scheme: {scheme!r}")


def v_weights(
    sigma_t: np.ndarray,
    sigma_s: np.ndarray,
    n_t: np.ndarray | float,
    n_s: np.ndarray | float,
    beta: np.ndarray | float,
    *,
    single_target: bool = False,
) -> np.ndarray:
    """Compute the frozen per-gene prediction-error variance ``V``.

    Parameters
    ----------
    sigma_t, sigma_s : numpy.ndarray
        Frozen target and source noise ceilings.
    n_t, n_s : numpy.ndarray or float
        Target and source replicate counts.
    beta : numpy.ndarray or float
        ``exp(2 * ell_star)`` for B1/B1g, or one for B0.
    single_target : bool, keyword-only, default=False
        Use the target ceiling without division for LOBO's one-batch target.

    Returns
    -------
    numpy.ndarray
        The elementwise variance terms.

    Raises
    ------
    DataContractError
        If an input is non-finite or a replicate count is non-positive.

    Notes
    -----
    Design ref: phase 0d1 §4.3 and P7b. The source term carries the fitted scale factor.
    """
    target, source, count_t, count_s, scale = (
        np.asarray(value, dtype=float) for value in (sigma_t, sigma_s, n_t, n_s, beta)
    )
    if not all(np.isfinite(value).all() for value in (target, source, count_t, count_s, scale)):
        raise DataContractError("V inputs must be finite")
    if (count_s <= 0).any() or ((count_t <= 0).any() and not single_target):
        raise DataContractError("V replicate counts must be positive")
    target_term = target**2 if single_target else target**2 / count_t
    return target_term + scale * source**2 / count_s


def r_raw(D: np.ndarray, V: np.ndarray) -> float:
    """Return the ratio of summed squared errors to summed variances.

    Parameters
    ----------
    D, V : numpy.ndarray
        Aligned error and variance terms. Every supplied term is a tested term.

    Returns
    -------
    float
        ``sum(D**2) / sum(V)``.

    Raises
    ------
    DataContractError
        If a tested term is non-finite, or the tested terms' variance sum is not positive.

    Notes
    -----
    Design ref: phase 0d1 §4.3 and P7/P33. This is never a mean of per-term ratios.
    """
    errors = np.asarray(D, dtype=float)
    variances = np.asarray(V, dtype=float)
    if errors.shape != variances.shape:
        raise DataContractError("D and V have different shapes")
    if errors.size == 0:
        return float("nan")
    if not (np.isfinite(errors).all() and np.isfinite(variances).all()):
        raise DataContractError("a tested D or V term is non-finite")
    total_variance = float(np.sum(variances))
    if not np.isfinite(total_variance) or total_variance <= 0:
        raise DataContractError("sum V is non-positive or non-finite for tested terms")
    return float(np.sum(errors**2) / total_variance)


def _column(table: pd.DataFrame, names: Sequence[str], default: float | None = None) -> str | None:
    """Find the first present column name from a fixed alias list."""
    return next((name for name in names if name in table.columns), default)


def _r0_rows(
    table: pd.DataFrame,
    method: str,
    segment: str,
    scheme: str,
    *,
    anchor_set: str,
) -> pd.DataFrame:
    """Filter and validate one R0 method/segment/scheme table."""
    allowed = {"candidate", "with_sensitivity"} if segment == "cl" else {"primary"}
    if anchor_set not in allowed:
        raise DataContractError(f"anchor_set {anchor_set!r} is invalid for segment {segment!r}")
    result = table.copy()
    for column, value in (("method", method), ("segment", segment), ("scheme", scheme)):
        if column in result.columns:
            result = result.loc[result[column].astype(str) == value]
    if "anchor_set" not in result.columns:
        raise DataContractError("R0 table is missing anchor_set")
    result = result.loc[result["anchor_set"].astype(str) == anchor_set]
    required = {"tau_sim", "kappa_sim", "ell0", "r0"}
    if not required.issubset(result.columns) or result.empty:
        raise DataContractError("R0 table is missing the requested method/segment/scheme grid")
    coordinate_columns = ["tau_sim", "kappa_sim", "ell0"]
    if result.duplicated(coordinate_columns).any():
        raise DataContractError("R0 table has duplicate simulation coordinates")
    return result.reset_index(drop=True)


def _interp_regular(
    table: pd.DataFrame,
    axes: tuple[np.ndarray, np.ndarray, np.ndarray],
    point: tuple[float, float, float],
    column: str,
    lookup: dict[str, dict[tuple[float, float, float], float]] | None = None,
) -> float:
    """Trilinearly interpolate one regular-grid column."""
    lower: list[int] = []
    upper: list[int] = []
    weights: list[float] = []
    for values, coordinate in zip(axes, point, strict=True):
        if coordinate < values[0] - 1e-12 or coordinate > values[-1] + 1e-12:
            raise DataContractError(f"R0 lookup point {point} is outside the simulation grid")
        right = int(np.searchsorted(values, coordinate, side="right"))
        right = min(max(right, 1), len(values) - 1)
        left = right - 1
        if np.isclose(coordinate, values[left], rtol=0.0, atol=1e-12):
            right = left
        if right == left:
            weight = 0.0
        else:
            weight = float((coordinate - values[left]) / (values[right] - values[left]))
        lower.append(left)
        upper.append(right)
        weights.append(weight)
    if lookup is None:
        lookup = {
            column: {
                (float(row.tau_sim), float(row.kappa_sim), float(row.ell0)): float(
                    getattr(row, column)
                )
                for row in table.itertuples(index=False)
            }
        }
    values_by_point = lookup[column]
    result = 0.0
    for bits in product((0, 1), repeat=3):
        coordinate = tuple(
            float(values[(upper[index] if bits[index] else lower[index])])
            for index, values in enumerate(axes)
        )
        if coordinate not in values_by_point:
            raise DataContractError(f"R0 table grid is incomplete at {coordinate}")
        weight = 1.0
        for index, bit in enumerate(bits):
            weight *= weights[index] if bit else 1.0 - weights[index]
        result += weight * values_by_point[coordinate]
    return float(result)


_R0_LATTICE_CACHE: dict[
    tuple[int, str, str, str, str], tuple[pd.DataFrame, dict[str, np.ndarray]]
] = {}


def _r0_lattice(
    table: pd.DataFrame,
    method: str,
    segment: str,
    scheme: str,
    *,
    anchor_set: str,
) -> dict[str, np.ndarray]:
    """Build and cache the vectorized R0 inverse lattice for one lookup key."""
    key = (id(table), str(method), str(segment), str(scheme), str(anchor_set))
    cached = _R0_LATTICE_CACHE.get(key)
    if cached is not None and cached[0] is table:
        return cached[1]
    selected = _r0_rows(table, method, segment, scheme, anchor_set=anchor_set)
    axes = tuple(
        np.asarray(sorted(selected[column].astype(float).unique()), dtype=float)
        for column in ("tau_sim", "kappa_sim", "ell0")
    )
    mean_columns = (
        _column(selected, ("tau_hat_mean", "mean_tau_hat", "fitted_tau_mean")),
        _column(selected, ("kappa_hat_mean", "mean_kappa_hat", "fitted_kappa_mean")),
        _column(selected, ("ell_hat_mean", "mean_ell_hat", "fitted_ell_mean")),
    )
    sd_columns = (
        _column(selected, ("tau_hat_sd", "sd_tau_hat", "fitted_tau_sd")),
        _column(selected, ("kappa_hat_sd", "sd_kappa_hat", "fitted_kappa_sd")),
        _column(selected, ("ell_hat_sd", "sd_ell_hat", "fitted_ell_sd")),
    )
    if any(column is None for column in (*mean_columns, *sd_columns)):
        raise DataContractError("R0 table lacks fitted-triple mean or SD columns")
    means = tuple(str(column) for column in mean_columns)
    sds = tuple(str(column) for column in sd_columns)
    lower = np.array([values[0] for values in axes], dtype=float)
    upper = np.array([values[-1] for values in axes], dtype=float)
    lookup_axes = tuple(
        np.asarray(
            [
                round(float(lower[index] + i * LOOKUP_STEP[index]), 10)
                for i in range(int(round((upper[index] - lower[index]) / LOOKUP_STEP[index])) + 1)
            ],
            dtype=float,
        )
        for index in range(3)
    )
    lookup = {
        column: {
            (float(row.tau_sim), float(row.kappa_sim), float(row.ell0)): float(getattr(row, column))
            for row in selected.itertuples(index=False)
        }
        for column in {"r0", *means, *sds}
    }
    points = np.asarray(list(product(*lookup_axes)), dtype=float)
    fitted = np.asarray(
        [
            [_interp_regular(selected, axes, tuple(point), column, lookup) for column in means]
            for point in points
        ],
        dtype=float,
    )
    fitted_sd = np.asarray(
        [
            [_interp_regular(selected, axes, tuple(point), column, lookup) for column in sds]
            for point in points
        ],
        dtype=float,
    )
    r0_values = np.asarray(
        [_interp_regular(selected, axes, tuple(point), "r0", lookup) for point in points],
        dtype=float,
    )
    lattice = {
        "points": points,
        "fitted": fitted,
        "fitted_sd": fitted_sd,
        "r0": r0_values,
        "envelope_low": np.min(fitted - RANGE_SD * fitted_sd, axis=0),
        "envelope_high": np.max(fitted + RANGE_SD * fitted_sd, axis=0),
    }
    _R0_LATTICE_CACHE[key] = (table, lattice)
    return lattice


def r0_inverse(
    table: pd.DataFrame,
    method: str,
    segment: str,
    scheme: str,
    h: Sequence[float],
    *,
    anchor_set: str,
) -> tuple[tuple[float, float, float] | None, float, bool, float]:
    """Invert the frozen R0 calibration in fitted hyperparameter coordinates.

    Parameters
    ----------
    table : pandas.DataFrame
        R0 grid with simulation coordinates, R0, fitted-triple means, and SDs.
    method, segment, scheme : str
        Frozen lookup keys.
    h : sequence of float
        Observed fitted ``(tau_hat, kappa_hat, ell_bar)``.
    anchor_set : str, keyword-only
        Frozen R0 calibration tier, ``candidate`` or ``with_sensitivity`` for cl and
        ``primary`` for tc.

    Returns
    -------
    tuple
        ``(p_star, r0, out_of_range, d2)``; the all-infinite case is exactly
        ``(None, nan, True, inf)``.

    Raises
    ------
    DataContractError
        If the grid is incomplete, inputs are non-finite, or required columns are absent.

    Notes
    -----
    Design ref: phase 0d1 §§4.3 and 5.1, P7c/P7d, and M36–M60. Lookup coordinates are
    rounded lower-end-plus-index values; tau and kappa have upper-only envelopes.
    """
    observed = np.asarray(h, dtype=float)
    if observed.shape != (3,) or not np.isfinite(observed).all():
        raise DataContractError("R0 inverse h must be three finite fitted coordinates")
    lattice = _r0_lattice(table, method, segment, scheme, anchor_set=anchor_set)
    points = lattice["points"]
    fitted_array = lattice["fitted"]
    sd_array = lattice["fitted_sd"]
    r0_values = lattice["r0"]
    envelope_low = lattice["envelope_low"]
    envelope_high = lattice["envelope_high"]
    out = bool(
        observed[0] > envelope_high[0]
        or observed[1] > envelope_high[1]
        or observed[2] < envelope_low[2]
        or observed[2] > envelope_high[2]
    )
    distances = np.full(len(points), np.inf, dtype=float)
    finite_sd = sd_array > 0
    equal_zero = (~finite_sd) & np.isclose(fitted_array, observed[None, :], rtol=0.0, atol=1e-12)
    terms = np.zeros_like(fitted_array, dtype=float)
    np.divide(
        (fitted_array - observed[None, :]) ** 2,
        sd_array**2,
        out=terms,
        where=finite_sd,
    )
    terms[(~finite_sd) & ~equal_zero] = np.inf
    distances = np.sum(terms, axis=1)
    best = int(np.argmin(distances))
    if not np.isfinite(distances[best]):
        return None, float("nan"), True, float("inf")
    point = tuple(float(value) for value in points[best])
    return point, float(r0_values[best]), out, float(distances[best])


def decision_cell(
    p_star: Sequence[float] | None,
    availability: pd.DataFrame | Mapping[tuple[float, float, float], Mapping[str, Any]],
) -> DecisionCell:
    """Certify the decision-lattice cell containing an R0 inverse point.

    Parameters
    ----------
    p_star : sequence of float or None
        Fitted-coordinate inverse result.
    availability : pandas.DataFrame or mapping
        Rows keyed by ``tau``, ``kappa``, ``ell0`` with ``sufficient`` and
        ``adverse_valid`` fields.

    Returns
    -------
    DecisionCell
        Eight vertices and the all-vertices availability decisions.

    Raises
    ------
    DataContractError
        If the availability lattice is malformed.

    Notes
    -----
    Design ref: phase 0d1 §5.1 and P7d. Inner faces, edges, and vertices use the lower
    cell; points outside the decision box are never certified.
    """
    if isinstance(availability, pd.DataFrame):
        required = {"tau", "kappa", "ell0", "sufficient", "adverse_valid"}
        if not required.issubset(availability.columns):
            raise DataContractError("availability lacks decision lattice columns")
        if "segment" in availability.columns:
            segments = availability["segment"].astype(str).unique()
            if len(segments) > 1:
                raise DataContractError("availability must contain one segment")
        records = availability.to_dict("records")
        lookup = {
            (float(row["tau"]), float(row["kappa"]), float(row["ell0"])): row for row in records
        }
    else:
        lookup = {tuple(map(float, key)): dict(value) for key, value in availability.items()}
    if not lookup:
        raise DataContractError("availability lattice is empty")
    axes = tuple(
        np.asarray(sorted({key[index] for key in lookup}), dtype=float) for index in range(3)
    )
    if p_star is None:
        return DecisionCell(False, False, (), False)
    point = np.asarray(p_star, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        return DecisionCell(False, False, (), False)
    inside = bool(all(axes[index][0] <= point[index] <= axes[index][-1] for index in range(3)))
    if not inside:
        return DecisionCell(False, False, (), False)
    indices = []
    for index in range(3):
        axis = axes[index]
        cell = int(np.searchsorted(axis, point[index], side="left") - 1)
        indices.append(min(max(cell, 0), len(axis) - 2))
    vertices = tuple(
        (
            float(axes[0][indices[0] + i]),
            float(axes[1][indices[1] + j]),
            float(axes[2][indices[2] + k]),
        )
        for i, j, k in product((0, 1), repeat=3)
    )
    rows = [lookup.get(vertex) for vertex in vertices]
    if any(row is None for row in rows):
        raise DataContractError("availability lattice is missing a cell vertex")
    sufficient = all(bool(row["sufficient"]) for row in rows if row is not None)
    adverse = all(bool(row["adverse_valid"]) for row in rows if row is not None)
    return DecisionCell(sufficient, adverse, vertices, True)


def category(lo: float, hi: float, available: bool, margin: float = D7_MARGIN) -> str:
    """Apply the three D7 category rules to a jackknife interval.

    Parameters
    ----------
    lo, hi : float
        Lower and upper interval endpoints.
    available : bool
        Whether local power/validity certification is true.
    margin : float, default=0.25
        D7 equivalence margin.

    Returns
    -------
    str
        ``Plan A is sufficient``, ``Clearly insufficient``, or ``Insufficient evidence``.

    Raises
    ------
    DataContractError
        If the interval is non-finite or reversed.

    Notes
    -----
    Design ref: phase 0d1 §4.5 and P8. The caller holds an adverse conclusion when its
    separate ``adverse_valid`` certification is false.
    """
    if not np.isfinite([lo, hi]).all() or lo > hi:
        raise DataContractError(f"D7 interval is invalid: ({lo}, {hi})")
    threshold = 1.0 + float(margin)
    if available and hi <= threshold:
        return "Plan A is sufficient"
    if lo > threshold:
        return "Clearly insufficient"
    return "Insufficient evidence"


def e2prime_category(lo: float, hi: float, margin: float = D7_MARGIN) -> str:
    """Apply the E2-prime interpolation rule to a normalized jackknife interval.

    Parameters
    ----------
    lo, hi : float
        Lower and upper endpoints of the normalized E2-prime interval.
    margin : float, default=0.25
        D7 equivalence margin.

    Returns
    -------
    str
        ``interpolation supported``, ``interpolation rejected``, or ``undetermined``.

    Raises
    ------
    DataContractError
        If the interval is non-finite or reversed.

    Notes
    -----
    Design ref: phase 0d1 §8.3. The rule needs no availability certification, and it
    does not change the D7 category.
    """
    if not np.isfinite([lo, hi]).all() or lo > hi:
        raise DataContractError(f"E2-prime interval is invalid: ({lo}, {hi})")
    threshold = 1.0 + float(margin)
    if hi <= threshold:
        return "interpolation supported"
    if lo > threshold:
        return "interpolation rejected"
    return "undetermined"


def jackknife(
    value: float,
    deletion_values: Mapping[str, float],
    source_clusters: Iterable[str],
    target_clusters: Iterable[str],
    *,
    z: float = Z_CI,
) -> JackknifeResult:
    """Compute the delete-one cluster jackknife interval.

    Parameters
    ----------
    value : float
        Full-data statistic.
    deletion_values : mapping
        Statistic after deletion of each cluster.
    source_clusters, target_clusters : iterable of str
        Cluster labels belonging to the source and target datasets.
    z : float, keyword-only, default=1.6448536
        Fixed interval multiplier.

    Returns
    -------
    JackknifeResult
        Full value, cluster-jackknife SE, interval, and deletion values.

    Raises
    ------
    DataContractError
        If a required deletion is missing or the inputs are invalid.

    Notes
    -----
    Design ref: phase 0d1 §4.4 and P9. The source and target factors are applied
    separately as ``(n - 1) / n``. If the value or any required deletion is not finite,
    the SE and both bounds are NaN: the interval is not computed, never narrowed to zero
    (``max(0.0, nan)`` is 0.0; FR5-2c2 prototype review synthesis R-1).
    """
    source = list(source_clusters)
    target = list(target_clusters)
    missing = [cluster for cluster in source + target if cluster not in deletion_values]
    if missing or not source or not target:
        raise DataContractError(f"jackknife deletions are incomplete: {missing}")
    values = {str(key): float(item) for key, item in deletion_values.items()}
    if not np.isfinite(float(value)) or not all(
        np.isfinite(values[str(key)]) for key in source + target
    ):
        nan = float("nan")
        return JackknifeResult(float(value), nan, nan, nan, values)
    source_mean = float(np.mean([values[key] for key in source]))
    target_mean = float(np.mean([values[key] for key in target]))
    variance = (
        (len(source) - 1)
        / len(source)
        * float(np.sum((np.asarray([values[key] for key in source]) - source_mean) ** 2))
    )
    variance += (
        (len(target) - 1)
        / len(target)
        * float(np.sum((np.asarray([values[key] for key in target]) - target_mean) ** 2))
    )
    se = float(np.sqrt(max(0.0, variance)))
    return JackknifeResult(float(value), se, float(value - z * se), float(value + z * se), values)


def _labelled_bootstrap(
    source: Mapping[str, Mapping[str, np.ndarray]],
    target: Mapping[str, Mapping[str, np.ndarray]],
    statistic: Callable[
        [dict[str, tuple[list[str], np.ndarray]], dict[str, tuple[list[str], np.ndarray]]], float
    ],
    *,
    rng: np.random.Generator,
    n_boot: int,
    index_matrix: Mapping[str, Sequence[Sequence[int]]] | None,
    min_train_windows: int,
    discard_max: float,
    n_components: int | None = None,
) -> BootstrapResult | tuple[BootstrapResult, ...]:
    """Run replicate-labelled hierarchical resampling for one statistic or a vector.

    With ``n_components`` the statistic returns that many values. A resample discarded
    on §4.4's reasons counts against every component; a non-finite value counts against
    its own component only (R5.17-1). Without it, the statistic is one scalar.
    """
    source_windows = {
        str(window): {
            str(label): np.asarray(values, dtype=float) for label, values in labelled.items()
        }
        for window, labelled in source.items()
    }
    target_windows = {
        str(window): {
            str(label): np.asarray(values, dtype=float) for label, values in labelled.items()
        }
        for window, labelled in target.items()
    }
    for name, windows in (("source", source_windows), ("target", target_windows)):
        if not windows or any(not labelled for labelled in windows.values()):
            raise DataContractError(f"bootstrap {name} windows must have labelled replicates")
        for labelled in windows.values():
            for values in labelled.values():
                if values.ndim != 2 or values.shape[0] != 1:
                    raise DataContractError(
                        f"bootstrap {name} replicate values must have shape (1, genes)"
                    )
    labels_by_side = {
        "source": list(
            dict.fromkeys(label for window in source_windows.values() for label in window)
        ),
        "target": list(
            dict.fromkeys(label for window in target_windows.values() for label in window)
        ),
    }
    width = 1 if n_components is None else int(n_components)
    kept: list[list[float]] = [[] for _ in range(width)]
    discarded = np.zeros(width, dtype=int)
    for draw in range(n_boot):
        selected_positions: dict[str, np.ndarray] = {}
        for side, labels in labels_by_side.items():
            if index_matrix is None:
                positions = rng.integers(0, len(labels), size=len(labels))
            else:
                try:
                    positions = np.asarray(index_matrix[side][draw], dtype=int)
                except (KeyError, IndexError, TypeError) as error:
                    raise DataContractError("index_matrix is missing a bootstrap draw") from error
                if positions.shape != (len(labels),):
                    raise DataContractError(f"index_matrix {side} draw {draw} has the wrong length")
                if (positions < 0).any() or (positions >= len(labels)).any():
                    raise DataContractError(f"index_matrix {side} draw {draw} has an invalid label")
            selected_positions[side] = positions

        resampled: dict[str, dict[str, tuple[list[str], np.ndarray]]] = {
            "source": {},
            "target": {},
        }
        for side, windows in (("source", source_windows), ("target", target_windows)):
            labels = labels_by_side[side]
            for window, labelled in windows.items():
                selected_labels: list[str] = []
                selected_rows: list[np.ndarray] = []
                for position in selected_positions[side]:
                    label = labels[int(position)]
                    if label in labelled:
                        selected_labels.append(label)
                        selected_rows.append(labelled[label])
                if selected_rows:
                    resampled[side][window] = (
                        selected_labels,
                        np.concatenate(selected_rows, axis=0),
                    )
        paired = set(resampled["source"]) & set(resampled["target"])
        resampled["source"] = {window: resampled["source"][window] for window in sorted(paired)}
        resampled["target"] = {window: resampled["target"][window] for window in sorted(paired)}
        if len(paired) < min_train_windows:
            discarded += 1
            continue
        try:
            result = statistic(resampled["source"], resampled["target"])
        except BootstrapDiscard:
            discarded += 1
            continue
        components = np.asarray(result, dtype=float).reshape(-1)
        if components.shape != (width,):
            raise DataContractError(
                f"bootstrap statistic returned {components.size} values, expected {width}"
            )
        for component, value in enumerate(components):
            if np.isfinite(value):
                kept[component].append(float(value))
            else:
                discarded[component] += 1
    results = tuple(
        _percentile_result(kept[component], int(discarded[component]), n_boot, discard_max)
        for component in range(width)
    )
    return results[0] if n_components is None else results


def _percentile_result(
    kept: Sequence[float], discarded: int, n_boot: int, discard_max: float
) -> BootstrapResult:
    """Return one statistic's percentile interval, or not computed past the discard cap."""
    values = np.asarray(kept, dtype=float)
    computed = bool(discarded / n_boot <= discard_max and values.size > 0)
    if not computed:
        return BootstrapResult(float("nan"), float("nan"), values, discarded, n_boot, False)
    return BootstrapResult(
        float(np.quantile(values, (1.0 - D7_CI) / 2.0)),
        float(np.quantile(values, 1.0 - (1.0 - D7_CI) / 2.0)),
        values,
        discarded,
        n_boot,
        True,
    )


def _bootstrap_resample_status(
    scheme: str,
    anchors: pd.DataFrame | Sequence[Mapping[str, Any]],
    source_draw: Mapping[str, object],
    target_draw: Mapping[str, object],
    *,
    segment: str,
) -> tuple[list[str], bool]:
    """Return paired windows and whether a scheme must discard this resample."""
    frame = _anchor_frame(anchors)
    source_units = {str(unit) for unit in source_draw}
    target_units = {str(unit) for unit in target_draw}
    paired = [
        str(unit)
        for unit in frame["unit_id"]
        if str(unit) in source_units and str(unit) in target_units
    ]
    normalized = scheme.lower().replace("leave_one_", "").replace("_", "")
    if normalized in {"loao", "anchor", "anchorout"}:
        return paired, len(paired) < 4
    scheme_folds = folds(
        scheme,
        frame.loc[frame["unit_id"].isin(paired)].reset_index(drop=True),
        segment=segment,
    )
    return paired, any(len(fold.train) < 3 for fold in scheme_folds)


def _check_bootstrap_inputs(source: Mapping, target: Mapping, n_boot: int) -> None:
    """Reject an empty, unlabelled or mixed hierarchical-bootstrap input."""
    if n_boot <= 0 or not source or not target:
        raise DataContractError("hierarchical_bootstrap needs positive n_boot and nonempty data")
    source_is_labelled = all(isinstance(value, Mapping) for value in source.values())
    target_is_labelled = all(isinstance(value, Mapping) for value in target.values())
    if not source_is_labelled or not target_is_labelled:
        raise DataContractError("hierarchical_bootstrap requires labelled windows")
    if source_is_labelled != target_is_labelled:
        raise DataContractError("source and target bootstrap windows must use the same format")


def hierarchical_bootstrap_vector(
    source: Mapping[str, Mapping[str, np.ndarray]],
    target: Mapping[str, Mapping[str, np.ndarray]],
    statistic: Callable[..., np.ndarray],
    *,
    n_components: int,
    rng: np.random.Generator,
    n_boot: int,
    index_matrix: Mapping[str, Sequence[Sequence[int]]] | None = None,
    min_train_windows: int = 3,
    discard_max: float = BOOT_DISCARD_MAX,
) -> tuple[BootstrapResult, ...]:
    """Bootstrap several statistics from one resampling pass, one interval per component.

    Parameters
    ----------
    source, target : mapping
        Labelled windows, as for ``hierarchical_bootstrap``.
    statistic : callable
        Function receiving the two resampled mappings and returning ``n_components``
        values. It raises ``BootstrapDiscard`` for a resample §4.4 discards.
    n_components : int, keyword-only
        Number of values the statistic returns.
    rng, n_boot, index_matrix, min_train_windows, discard_max
        As for ``hierarchical_bootstrap``.

    Returns
    -------
    tuple of BootstrapResult
        One percentile interval and discard count per component.

    Raises
    ------
    DataContractError
        If the inputs are invalid or the statistic returns the wrong number of values.

    Notes
    -----
    Design ref: phase 0d1 §4.4 and R5.17-1 (D18 = A). A resample discarded on §4.4's
    reasons counts against every component; a non-finite component against itself only.
    """
    if n_components < 1:
        raise DataContractError("hierarchical_bootstrap_vector needs at least one component")
    _check_bootstrap_inputs(source, target, n_boot)
    return _labelled_bootstrap(  # type: ignore[return-value]
        source,
        target,
        statistic,  # type: ignore[arg-type]
        rng=rng,
        n_boot=n_boot,
        index_matrix=index_matrix,
        min_train_windows=min_train_windows,
        discard_max=discard_max,
        n_components=n_components,
    )


def hierarchical_bootstrap(
    source: Mapping[str, np.ndarray] | Mapping[str, Mapping[str, np.ndarray]],
    target: Mapping[str, np.ndarray] | Mapping[str, Mapping[str, np.ndarray]],
    statistic: Callable[..., float],
    *,
    rng: np.random.Generator,
    n_boot: int,
    index_matrix: Mapping[str, Sequence[Sequence[int]]] | None = None,
    min_train_windows: int = 3,
    discard_max: float = BOOT_DISCARD_MAX,
) -> BootstrapResult:
    """Resample source and target replicates independently and report a percentile interval.

    Parameters
    ----------
    source, target : mapping[str, numpy.ndarray]
        Window-to-replicate matrices. A resampled replicate keeps all windows in its
        mapping; windows with no selected replicate are dropped.
    statistic : callable
        Function receiving the two resampled mappings and returning one scalar.
    rng : numpy.random.Generator, keyword-only
        Generator supplied by the caller.
    n_boot : int, keyword-only
        Number of requested resamples.
    index_matrix : mapping, optional
        Pre-drawn per-window integer index sequences, reused verbatim if supplied.
    min_train_windows : int, keyword-only, default=3
        Minimum number of retained windows for a statistic.
    discard_max : float, keyword-only, default=0.10
        Maximum discard share for reporting an interval.

    Returns
    -------
    BootstrapResult
        Percentile interval, kept values, discard count, and computed flag.

    Raises
    ------
    DataContractError
        If the mappings are empty, windows are malformed, or ``n_boot`` is invalid.

    Notes
    -----
    Design ref: phase 0d1 §4.4 and P9b/P28/P28b. The function is deliberately pure with
    respect to randomness: it draws only from the supplied generator.
    """
    _check_bootstrap_inputs(source, target, n_boot)
    return _labelled_bootstrap(
        source,  # type: ignore[arg-type]
        target,  # type: ignore[arg-type]
        statistic,  # type: ignore[arg-type]
        rng=rng,
        n_boot=n_boot,
        index_matrix=index_matrix,
        min_train_windows=min_train_windows,
        discard_max=discard_max,
    )


def v9(
    changes: pd.DataFrame | Mapping[str, np.ndarray],
    sigma_large: np.ndarray,
    *,
    threshold: float = V9_MAX,
) -> V9Result:
    """Compute the max-over-embryos V9 drift statistic.

    Parameters
    ----------
    changes : DataFrame or mapping
        DataFrame columns ``embryo``, ``gene``, ``delta`` or an embryo-to-change-array
        mapping.
    sigma_large : numpy.ndarray
        Large-side frozen sigma values used as the RMS denominator.
    threshold : float, keyword-only, default=V9_MAX
        Point-gate threshold.

    Returns
    -------
    V9Result
        Per-embryo values, their median, the maximum, and the point-gate decision.

    Raises
    ------
    DataContractError
        If the changes or sigma are invalid.

    Notes
    -----
    Design ref: phase 0d1 §6 and P12. No bootstrap of the maximum is performed.
    """
    denominator = float(np.sqrt(np.mean(np.asarray(sigma_large, dtype=float) ** 2)))
    if not np.isfinite(denominator) or denominator <= 0:
        raise DataContractError("V9 sigma denominator must be positive and finite")
    if isinstance(changes, pd.DataFrame):
        required = {"embryo", "delta"}
        if not required.issubset(changes.columns):
            raise DataContractError("V9 changes need embryo and delta columns")
        per_embryo = {
            str(embryo): float(np.sqrt(np.mean(group["delta"].to_numpy(float) ** 2)) / denominator)
            for embryo, group in changes.groupby("embryo", sort=True)
        }
    else:
        per_embryo = {
            str(embryo): float(np.sqrt(np.mean(np.asarray(values, dtype=float) ** 2)) / denominator)
            for embryo, values in changes.items()
        }
    if not per_embryo:
        raise DataContractError("V9 changes are empty")
    value = max(per_embryo.values())
    return V9Result(
        value, float(np.median(list(per_embryo.values()))), per_embryo, value <= threshold
    )


def interpolate_24(
    cole15: np.ndarray, cole28: np.ndarray, *, lambda_24: float = LAMBDA_24
) -> np.ndarray:
    """Interpolate Cole 15 and Cole 28 values at the Tintori 24-cell midpoint.

    Parameters
    ----------
    cole15, cole28 : numpy.ndarray
        Earlier and later Cole means with equal shapes.
    lambda_24 : float, keyword-only, default=11/30
        Fixed midpoint interpolation weight.

    Returns
    -------
    numpy.ndarray
        ``(1-lambda_24) * cole15 + lambda_24 * cole28``.

    Raises
    ------
    DataContractError
        If the arrays differ in shape or the weight is outside [0, 1].

    Notes
    -----
    Design ref: phase 0d1 §8.2 and P10. The weight comes from the unwidened CShaper stage
    midpoints, not from expression-inferred time.
    """
    first = np.asarray(cole15, dtype=float)
    second = np.asarray(cole28, dtype=float)
    if first.shape != second.shape or not 0 <= lambda_24 <= 1:
        raise DataContractError("interpolation inputs or lambda are invalid")
    return (1.0 - lambda_24) * first + lambda_24 * second


def e2prime(interpolated: np.ndarray, observed: np.ndarray, variance: np.ndarray) -> float:
    """Compute the unnormalized E2-prime squared-error ratio.

    Parameters
    ----------
    interpolated, observed, variance : numpy.ndarray
        Aligned gene-level prediction, observed Tintori value, and variance terms.

    Returns
    -------
    float
        ``sum((interpolated-observed)**2) / sum(variance)``.

    Raises
    ------
    DataContractError
        If shapes differ or the tested variance sum is non-positive.

    Notes
    -----
    Design ref: phase 0d1 §8.3 and P26. Normalization by the frozen null R0 is performed
    by the caller.
    """
    errors = np.asarray(interpolated, dtype=float) - np.asarray(observed, dtype=float)
    variances = np.asarray(variance, dtype=float)
    try:
        variances = np.broadcast_to(variances, errors.shape)
    except ValueError as error:
        raise DataContractError("E2-prime variance is not broadcastable to the errors") from error
    return r_raw(errors, variances)


def hab_position(
    predictions: np.ndarray,
    cole15: np.ndarray,
    cole28: np.ndarray,
    *,
    evaluation_mask: np.ndarray | None = None,
) -> float:
    """Estimate H-AB's Cole-15-to-Cole-28 interpolation position.

    Parameters
    ----------
    predictions : numpy.ndarray
        B1 predictions for the bracket rows, shape ``(B, G)``.
    cole15, cole28 : numpy.ndarray
        Earlier and later state means for the same rows.
    evaluation_mask : numpy.ndarray, optional
        Gene mask; defaults to every gene.

    Returns
    -------
    float
        Least-squares ``lambda_hat`` clipped to [0, 1].

    Raises
    ------
    DataContractError
        If shapes differ or the denominator is zero.

    Notes
    -----
    Design ref: phase 0d1 §8.4 and P26/P31. Bracket rows are pooled with equal weight
    before the one-dimensional least-squares fit.
    """
    observed = np.asarray(predictions, dtype=float)
    first = np.asarray(cole15, dtype=float)
    last = np.asarray(cole28, dtype=float)
    if observed.shape != first.shape or observed.shape != last.shape or observed.ndim != 2:
        raise DataContractError("H-AB arrays must have matching shape (B, G)")
    mask = (
        np.ones(observed.shape[1], dtype=bool)
        if evaluation_mask is None
        else np.asarray(evaluation_mask, dtype=bool)
    )
    if mask.shape != (observed.shape[1],) or not mask.any():
        raise DataContractError("H-AB evaluation mask is invalid")
    y = observed[:, mask].mean(axis=0)
    base = first[:, mask].mean(axis=0)
    delta = (last[:, mask] - first[:, mask]).mean(axis=0)
    denominator = float(np.sum(delta**2))
    if denominator <= 0:
        raise DataContractError("H-AB Cole endpoints are identical")
    return float(np.clip(np.sum(delta * (y - base)) / denominator, 0.0, 1.0))


def v6_positions(frame: pd.DataFrame, value_column: str) -> dict[str, dict[str, float]]:
    """Find peak axis positions for qualifying V6 founder groups.

    Parameters
    ----------
    frame : pandas.DataFrame
        Rows with ``gene``, ``group``, ``unit_id``, ``axis``, and the selected value column.
    value_column : str
        Method output column to peak-align.

    Returns
    -------
    dict[str, dict[str, float]]
        Group-to-gene peak positions; groups with fewer than three distinct finite axes
        are omitted.

    Raises
    ------
    DataContractError
        If required columns are absent.

    Notes
    -----
    Design ref: phase 0d1 §9 and P22. Ties use the earliest finite position, then the
    first unit ID in sorted order.
    """
    required = {"gene", "group", "unit_id", "axis", value_column}
    if not required.issubset(frame.columns):
        raise DataContractError(
            f"V6 frame is missing columns {sorted(required - set(frame.columns))}"
        )
    result: dict[str, dict[str, float]] = {}
    for group, group_frame in frame.groupby("group", sort=True):
        finite = group_frame.loc[
            np.isfinite(pd.to_numeric(group_frame["axis"], errors="coerce"))
        ].copy()
        positions = sorted(set(finite["axis"].astype(float)))
        if len(positions) < 3:
            continue
        result[str(group)] = {}
        for gene, gene_frame in finite.groupby("gene", sort=True):
            ordered = gene_frame.sort_values(
                [value_column, "axis", "unit_id"], ascending=[False, True, True]
            )
            result[str(group)][str(gene)] = float(ordered.iloc[0]["axis"])
    return result


def v6_alignment(
    first: Mapping[str, Mapping[str, float]],
    second: Mapping[str, Mapping[str, float]],
    *,
    group_positions: Mapping[str, Sequence[float]] | None = None,
) -> float:
    """Return the share of V6 peaks equal or adjacent in each group's positions.

    Parameters
    ----------
    first, second : mappings
        Method peak positions keyed by group and gene.
    group_positions : mapping, optional
        All distinct finite progress-axis positions for each group. When omitted, the
        union of the two peak maps is used for compatibility with pre-axis callers.

    Returns
    -------
    float
        Aligned pair share, or NaN when no comparable pairs exist.

    Raises
    ------
    None

    Notes
    -----
    Design ref: phase 0d1 §9 and P22. Adjacency is defined on the sorted distinct
    positions observed in the union of the two methods within each group.
    """
    aligned = 0
    total = 0
    for group in sorted(set(first) & set(second)):
        genes = sorted(set(first[group]) & set(second[group]))
        axes = sorted(
            set(group_positions[group])
            if group_positions is not None and group in group_positions
            else set(first[group].values()) | set(second[group].values())
        )
        index = {axis: position for position, axis in enumerate(axes)}
        for gene in genes:
            total += 1
            aligned += abs(index[first[group][gene]] - index[second[group][gene]]) <= 1
    return float(aligned / total) if total else float("nan")


def phase3_choice(
    p_contrast: Mapping[str, Any] | None,
    bench_contrasts: Sequence[Mapping[str, Any]],
    bench_r: Sequence[float] | Mapping[str, float],
    *,
    alpha: float = PHASE3_ALPHA,
) -> Phase3Choice:
    """Apply the Phase 3 parametric and Bonferroni benchmark rule.

    Parameters
    ----------
    p_contrast : mapping or None
        B1g-minus-B1 interval information. It must contain a finite ``hi`` and, when
        present, a ``bootstrap_computed`` flag.
    bench_contrasts : sequence of mappings
        Benchmark-minus-P contrast rows with ``name`` and adjusted or paired interval
        information.
    bench_r : sequence or mapping
        E1 R-tilde values used only to choose among qualifying benchmarks.
    alpha : float, keyword-only, default=0.05
        One-sided familywise level.

    Returns
    -------
    Phase3Choice
        Primary method, selected benchmark, Bonferroni multiplier, and qualifiers.

    Raises
    ------
    DataContractError
        If a supplied interval is invalid.

    Notes
    -----
    Design ref: phase 0d1 §11 and P30/M42/M51/M59. With M = 0, P is retained and no
    division or normal quantile is evaluated.
    """
    primary = "B1"
    if p_contrast is not None:
        bootstrap_computed = bool(p_contrast.get("bootstrap_computed", True))
        for key in ("lo", "hi") if bootstrap_computed else ():
            if key not in p_contrast or not np.isfinite(float(p_contrast[key])):
                raise DataContractError(f"Phase 3 interval bound is missing: {key}")
        if "jackknife_hi" not in p_contrast or not np.isfinite(float(p_contrast["jackknife_hi"])):
            raise DataContractError("Phase 3 interval bound is missing: jackknife_hi")
        if (
            bootstrap_computed
            and float(p_contrast["hi"]) < 0
            and float(p_contrast["jackknife_hi"]) < 0
        ):
            primary = "B1g"
    count = len(bench_contrasts)
    if count == 0:
        return Phase3Choice(primary, None, None, ())
    z_m = float(norm.ppf(1.0 - alpha / count))
    qualifying: list[str] = []
    for row in bench_contrasts:
        name = str(row.get("name", ""))
        if "adjusted_hi" not in row or not np.isfinite(float(row["adjusted_hi"])):
            raise DataContractError(f"Phase 3 interval bound is missing for {name!r}")
        if float(row["adjusted_hi"]) < 0:
            qualifying.append(name)
    if isinstance(bench_r, Mapping):
        r_lookup = {str(key): float(value) for key, value in bench_r.items()}
    else:
        r_lookup = {
            str(row.get("name", "")): float(value)
            for row, value in zip(bench_contrasts, bench_r, strict=False)
        }
    best = (
        min(
            qualifying,
            key=lambda name: (
                r_lookup.get(name, np.inf),
                next(
                    index
                    for index, row in enumerate(bench_contrasts)
                    if str(row.get("name", "")) == name
                ),
            ),
        )
        if qualifying
        else None
    )
    return Phase3Choice(primary, best, z_m, tuple(qualifying))
