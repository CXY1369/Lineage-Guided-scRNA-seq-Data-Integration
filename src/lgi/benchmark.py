"""Score a benchmark method against the parametric method on the same target rows.

Inputs
------
Cell-level arrays of one segment (source libraries and target cells with their windows,
replicates, weights and log-normalised expression), a method callable, the parametric
method's window predictions, and the frozen target noise.

Outputs
-------
Eligible (window, target replicate) rows with their capped k, per-state scores, the paired
squared-error contrast, its jackknife bound, and the Phase 3 hold reason.

Design references
-----------------
Phase 0d2a design note r3 §1 (rules B1–B8); phase 0d1 task spec §4.4 and §11.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy.stats import norm

from lgi.endpoint import PHASE3_ALPHA, jackknife
from lgi.errors import DataContractError

K_MAX = {"cl": 5, "tc": 2}
K_FLOOR = {"cl": 2, "tc": 1}
KINDS = ("coordinates", "expression")


@dataclass(frozen=True)
class Cells:
    """Store one dataset's cells or libraries for one segment.

    ``expression`` holds log-normalised values on the scoring genes. ``features`` is the
    method's input. ``window`` is empty for a cell outside every scored window.
    """

    obs_id: np.ndarray
    window: np.ndarray
    replicate: np.ndarray
    labels: np.ndarray
    weight: np.ndarray
    expression: np.ndarray
    features: np.ndarray

    def __len__(self) -> int:
        """Return the number of cells."""
        return len(self.obs_id)

    def take(self, mask: np.ndarray) -> Cells:
        """Return the cells selected by a boolean mask."""
        return Cells(
            self.obs_id[mask],
            self.window[mask],
            self.replicate[mask],
            self.labels[mask],
            self.weight[mask],
            self.expression[mask],
            self.features[mask],
        )


@dataclass(frozen=True)
class MethodOutput:
    """Store a method's output: coordinates for both sides, or source predictions."""

    kind: str
    source: np.ndarray
    donors: np.ndarray | None = None


@dataclass(frozen=True)
class Row:
    """Store one eligible (window, target replicate) row and its capped k."""

    window: str
    replicate: str
    k: int


@dataclass(frozen=True)
class RowScore:
    """Store one row's prediction and its squared-error sums."""

    window: str
    replicate: str
    k: int
    m_eff: float
    prediction: np.ndarray
    d2_method: float
    d2_p: float


@dataclass(frozen=True)
class StateScore:
    """Store one state's score, or why it was not computed."""

    status: str
    reason: str
    r_method: float
    r_p: float
    contrast: float
    r_descriptive: float
    rows: tuple[RowScore, ...]
    transductive: bool


@dataclass(frozen=True)
class BenchmarkRow:
    """Store a benchmark's contrast with P and its Bonferroni-adjusted upper bound."""

    name: str
    status: str
    reason: str
    contrast: float
    se: float
    z_m: float
    adjusted_hi: float
    survival: tuple[tuple[str, int, int], ...] = ()


Method = Callable[..., MethodOutput]


def drop_replicate(cells: Cells, replicate: str) -> Cells:
    """Return the cells that are not in one replicate."""
    return cells.take(cells.replicate != replicate)


def eligible_rows(source: Cells, target: Cells, *, k_max: int, floor: int) -> tuple[Row, ...]:
    """List the eligible rows of a state with their capped k (rule B1).

    Parameters
    ----------
    source, target : Cells
        The state's source libraries and target cells.
    k_max : int
        Largest number of donors per source library.
    floor : int
        Smallest number of same-window cells in the other target replicates.

    Returns
    -------
    tuple of Row
        Rows sorted by window and replicate, each with ``k = min(k_max, c)``.

    Raises
    ------
    DataContractError
        If ``k_max`` or ``floor`` is below 1, or ``floor`` exceeds ``k_max``.

    Notes
    -----
    Design ref: 0d2a r3 B1. Eligibility reads counts only, so it is the same for every
    method and for the parametric method.
    """
    if k_max < 1 or floor < 1 or floor > k_max:
        raise DataContractError("eligibility needs 1 <= floor <= k_max")
    rows: list[Row] = []
    windows = sorted({str(name) for name in target.window if str(name)})
    for window in windows:
        in_window = target.window == window
        replicates = sorted({str(name) for name in target.replicate[in_window]})
        has_source = bool(np.any((source.window == window) & (source.weight > 0)))
        if not has_source:
            continue
        total = int(in_window.sum())
        for replicate in replicates:
            other = total - int((in_window & (target.replicate == replicate)).sum())
            # a window with one target replicate has other == 0 and so is never eligible
            if other >= floor:
                rows.append(Row(window, replicate, min(k_max, other)))
    return tuple(rows)


def transfer(
    query: np.ndarray,
    donors: np.ndarray,
    donor_expression: np.ndarray,
    donor_ids: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Average the expression of each query's k nearest donors (rule B3).

    Parameters
    ----------
    query, donors : numpy.ndarray
        Coordinates, one row per query library and per donor cell.
    donor_expression : numpy.ndarray
        Log-normalised expression of the donors on the scoring genes.
    donor_ids : numpy.ndarray
        Donor observation ids, used to break distance ties in ascending order.
    k : int
        Number of donors per query.

    Returns
    -------
    tuple of numpy.ndarray
        The predicted profiles, and the chosen donor indices per query.

    Raises
    ------
    DataContractError
        If there are fewer than k donors or the shapes disagree.

    Notes
    -----
    Design ref: 0d2a r3 B3. Distance is Euclidean; the mean is unweighted.
    """
    if query.ndim != 2 or donors.ndim != 2 or query.shape[1] != donors.shape[1]:
        raise DataContractError("transfer needs coordinates of one dimension")
    if not 1 <= k <= len(donors) or np.ndim(donor_expression) != 2:
        raise DataContractError("transfer needs at least k donors with expression")
    if len(donors) != len(donor_expression):
        raise DataContractError("transfer needs at least k donors with expression")
    if query.shape[1] < 1 or len(donor_ids) != len(donors):
        raise DataContractError("transfer needs coordinates and one id per donor")
    if len(set(np.asarray(donor_ids).astype(str).tolist())) != len(donors):
        raise DataContractError("donor observation ids are not unique")
    by_id = np.argsort(np.asarray(donor_ids).astype(str), kind="stable")
    chosen = np.empty((len(query), k), dtype=int)
    for index, point in enumerate(query):
        distance = np.sum((donors[by_id] - point) ** 2, axis=1)
        chosen[index] = by_id[np.argsort(distance, kind="stable")[:k]]
    return donor_expression[chosen].mean(axis=1), chosen


def _blank_labels(cells: Cells, window: str) -> Cells:
    labels = cells.labels.copy()
    labels[cells.window == window] = ""
    return replace(cells, labels=labels)


def _checked(output: object, kind_shape: Mapping[str, tuple[int, ...]]) -> MethodOutput:
    if not isinstance(output, MethodOutput) or output.kind not in KINDS:
        raise DataContractError("method output has no known kind")
    source = np.asarray(output.source, dtype=float)
    if output.kind == "expression":
        if source.shape != kind_shape["expression"] or not np.all(np.isfinite(source)):
            raise DataContractError("method expression output is malformed")
        return MethodOutput("expression", source)
    donors = np.asarray(output.donors, dtype=float) if output.donors is not None else None
    if (
        donors is None
        or source.ndim != 2
        or donors.ndim != 2
        or source.shape[0] != kind_shape["source"][0]
        or donors.shape[0] != kind_shape["donors"][0]
        or source.shape[1] != donors.shape[1]
        or source.shape[1] < 1
        or not np.all(np.isfinite(source))
        or not np.all(np.isfinite(donors))
    ):
        raise DataContractError("method coordinate output is malformed")
    return MethodOutput("coordinates", source, donors)


def _not_computed(reason: str, transductive: bool) -> StateScore:
    nan = float("nan")
    return StateScore("not_computed", reason, nan, nan, nan, nan, (), transductive)


def score_state(
    source: Cells,
    target: Cells,
    method: Method,
    p_prediction: Mapping[str, np.ndarray],
    sigma2_t: np.ndarray,
    *,
    k_max: int,
    floor: int,
    seed: int,
    transductive: bool = False,
) -> StateScore:
    """Score a method and the parametric method on one state's eligible rows.

    Parameters
    ----------
    source, target : Cells
        The state's source libraries and target cells.
    method : callable
        ``method(source, donors, seed=seed)`` returning a ``MethodOutput``. If it has a
        true ``uses_labels`` attribute it is called once per row with that row's window
        labels blanked.
    p_prediction : mapping
        The parametric method's target-scale prediction per window, on the scoring genes.
    sigma2_t : numpy.ndarray
        Frozen target noise variance per scoring gene.
    k_max, floor : int
        Eligibility parameters (rule B1).
    seed : int
        Seed handed to the method.
    transductive : bool, default=False
        Fit on all target cells. Such a score never enters a contrast.

    Returns
    -------
    StateScore
        The scores and rows, or ``not_computed`` with a reason.

    Raises
    ------
    DataContractError
        If the frame's own inputs are inconsistent.

    Notes
    -----
    Design ref: 0d2a r3 B2–B5. A method failure of any fit makes the whole state
    ``not_computed``; no partial row set is scored.
    """
    sigma2 = np.asarray(sigma2_t, dtype=float)
    if sigma2.ndim != 1 or sigma2.shape[0] != target.expression.shape[1]:
        raise DataContractError("sigma2_t must have one value per scoring gene")
    if not np.all(np.isfinite(sigma2)) or np.any(sigma2 < 0) or float(sigma2.sum()) <= 0:
        raise DataContractError("sigma2_t must be finite, non-negative, with a positive sum")
    for cells in (source, target):
        if len(set(cells.obs_id.astype(str).tolist())) != len(cells):
            raise DataContractError("observation ids are not unique")
        if not np.all(np.isfinite(cells.weight)) or np.any(cells.weight < 0):
            raise DataContractError("weights must be finite and non-negative")
    if not np.all(np.isfinite(target.expression)):
        raise DataContractError("target expression is not finite")
    rows = eligible_rows(source, target, k_max=k_max, floor=floor)
    if not rows:
        return _not_computed("no_eligible_row", transductive)
    missing = sorted({row.window for row in rows} - {str(key) for key in p_prediction})
    if missing:
        raise DataContractError(f"parametric prediction is missing for {missing}")
    for row in rows:
        if np.asarray(p_prediction[row.window]).shape != sigma2.shape:
            raise DataContractError(f"parametric prediction of {row.window} has a wrong shape")
    uses_labels = bool(getattr(method, "uses_labels", False))
    n_rows = {w: sum(row.window == w for row in rows) for w in {row.window for row in rows}}
    fits: dict[tuple[str, str], tuple[MethodOutput, Cells]] = {}
    scored: list[RowScore] = []
    numerator_m = numerator_p = denominator = denominator_desc = 0.0
    for row in rows:
        donors = drop_replicate(target, row.replicate)
        per_replicate = uses_labels or not transductive
        key = (row.replicate if per_replicate else "", row.window if uses_labels else "")
        if key not in fits:
            fit_source = _blank_labels(source, row.window) if uses_labels else source
            fit_target = target if transductive else donors
            fit_target = _blank_labels(fit_target, row.window) if uses_labels else fit_target
            shapes = {
                "expression": (len(source), target.expression.shape[1]),
                "source": (len(source),),
                "donors": (len(fit_target),),
            }
            try:
                output = _checked(method(fit_source, fit_target, seed=seed), shapes)
            except Exception as error:  # noqa: BLE001 - any method failure is a status
                return _not_computed(f"method_failed:{type(error).__name__}", transductive)
            fits[key] = (output, fit_target)
        output, fit_target = fits[key]
        in_window = (source.window == row.window) & (source.weight > 0)
        weights = source.weight[in_window] / source.weight[in_window].sum()
        m_eff = float("inf")  # an expression output borrows no donor: no donor-noise factor
        if output.kind == "expression":
            library = output.source[in_window]
        else:
            keep = fit_target.replicate != row.replicate
            library, chosen = transfer(
                output.source[in_window],
                output.donors[keep],
                fit_target.expression[keep],
                fit_target.obs_id[keep],
                row.k,
            )
            donor_replicate = fit_target.replicate[keep][chosen]
            share: dict[str, float] = {}
            for weight, names in zip(weights, donor_replicate, strict=True):
                for name in names:
                    share[str(name)] = share.get(str(name), 0.0) + float(weight) / row.k
            m_eff = 1.0 / sum(value**2 for value in share.values())
        prediction = weights @ library
        in_row = (target.window == row.window) & (target.replicate == row.replicate)
        z = (target.weight[in_row] / target.weight[in_row].sum()) @ target.expression[in_row]
        d2_m = float(np.sum((z - prediction) ** 2))
        d2_p = float(np.sum((z - np.asarray(p_prediction[row.window], dtype=float)) ** 2))
        w = 1.0 / n_rows[row.window]
        numerator_m += w * d2_m
        numerator_p += w * d2_p
        denominator += w * float(sigma2.sum())
        denominator_desc += w * float(sigma2.sum()) * (1.0 + 1.0 / m_eff)
        scored.append(RowScore(row.window, row.replicate, row.k, m_eff, prediction, d2_m, d2_p))
    if not np.isfinite(numerator_m) or not np.isfinite(numerator_p):
        raise DataContractError("a squared error is not finite")
    r_m, r_p = numerator_m / denominator, numerator_p / denominator
    return StateScore(
        "computed",
        "",
        r_m,
        r_p,
        r_m - r_p,
        numerator_m / denominator_desc,
        tuple(scored),
        transductive,
    )


def contrast_jackknife(
    name: str,
    full: StateScore,
    deletions: Mapping[str, StateScore],
    source_clusters: Sequence[str],
    target_clusters: Sequence[str],
    *,
    m_count: int,
    alpha: float = PHASE3_ALPHA,
) -> BenchmarkRow:
    """Return a benchmark's contrast with its Bonferroni-adjusted bound (rule B6).

    Parameters
    ----------
    name : str
        Benchmark name in the frozen list.
    full : StateScore
        The full-data state.
    deletions : mapping
        One state per deleted cluster.
    source_clusters, target_clusters : sequence of str
        The clusters of each dataset.
    m_count : int
        Length of the frozen benchmark list.
    alpha : float, default=PHASE3_ALPHA
        Familywise level.

    Returns
    -------
    BenchmarkRow
        The contrast, its jackknife SE, z_M and ``adjusted_hi``, or ``not_computed``.

    Raises
    ------
    DataContractError
        If a state is transductive, a deletion is missing or names no listed cluster, a
        cluster is listed twice, ``m_count`` is below 1, or ``alpha`` is not in (0, 1).

    Notes
    -----
    Design ref: 0d2a r3 B6; 0d1 §4.4 and §11. A ``not_computed`` state makes the
    benchmark ``not_computed``: the bound is never formed from fewer deletions. The row's
    ``survival`` lists (state, windows, rows) for the full data and every deletion.
    """
    if m_count < 1:
        raise DataContractError("the frozen benchmark list is empty")
    if not 0.0 < alpha < 1.0:
        raise DataContractError("alpha must lie strictly between 0 and 1")
    states = [full, *deletions.values()]
    if any(state.transductive for state in states):
        raise DataContractError("a transductive score cannot enter a contrast")
    z_m = float(norm.ppf(1.0 - alpha / m_count))
    nan = float("nan")
    clusters = [*source_clusters, *target_clusters]
    if len(set(clusters)) != len(clusters):
        raise DataContractError("a cluster is listed twice or on both sides")
    unknown = sorted(set(deletions) - set(clusters))
    if unknown:
        raise DataContractError(f"benchmark deletions name unknown clusters: {unknown}")
    absent = [cluster for cluster in clusters if cluster not in deletions]
    if absent:
        raise DataContractError(f"benchmark deletions are incomplete: {absent}")
    survival = tuple(
        (label, len({row.window for row in state.rows}), len(state.rows))
        for label, state in [("full", full), *((c, deletions[c]) for c in clusters)]
    )
    failed = [state.reason for state in states if state.status != "computed"]
    if failed:
        return BenchmarkRow(name, "not_computed", failed[0], nan, nan, z_m, nan, survival)
    result = jackknife(
        full.contrast,
        {cluster: deletions[cluster].contrast for cluster in clusters},
        source_clusters,
        target_clusters,
        z=z_m,
    )
    return BenchmarkRow(name, "computed", "", full.contrast, result.se, z_m, result.hi, survival)


def phase3_hold(rows: Sequence[BenchmarkRow]) -> str:
    """Return the Phase 3 hold reason, or an empty string (rule B7)."""
    for row in rows:
        if row.status != "computed" or not np.isfinite(row.adjusted_hi):
            return f"benchmark_not_computed:{row.name}"
    return ""


def window_predictions(state: StateScore) -> dict[str, np.ndarray]:
    """Average a state's predictions over each window's eligible rows (rule B8)."""
    if state.status != "computed":
        raise DataContractError("window predictions need a computed state")
    grouped: dict[str, list[np.ndarray]] = {}
    for row in state.rows:
        grouped.setdefault(row.window, []).append(row.prediction)
    return {window: np.mean(values, axis=0) for window, values in sorted(grouped.items())}
