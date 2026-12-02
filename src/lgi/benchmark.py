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
from dataclasses import dataclass, fields, replace

import numpy as np
from scipy.stats import norm

from lgi.endpoint import PHASE3_ALPHA, jackknife
from lgi.errors import DataContractError
from lgi.labels import parse_label_set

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

    def __post_init__(self) -> None:
        """Check one entry per observation in every array (0d2a.2 design r2, (c))."""
        n = len(self.obs_id) if np.ndim(self.obs_id) == 1 else -1
        for name in ("obs_id", "window", "replicate", "labels", "weight"):
            value = getattr(self, name)
            if np.ndim(value) != 1 or len(value) != n:
                raise DataContractError(
                    "cells need one value per observation in obs_id, window, replicate, "
                    "labels and weight"
                )
        for name in ("expression", "features"):
            value = getattr(self, name)
            if np.ndim(value) != 2 or len(value) != n:
                raise DataContractError(
                    "cells need two-dimensional expression and features with one row per "
                    "observation"
                )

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
    z: np.ndarray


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
    denominator: float = float("nan")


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


def _read_only(cells: Cells) -> Cells:
    """Return the cells as views a method cannot write (r2.10 FX66, GPT-Sol r2.9 ISO-1).

    A method that writes its input in place would change the next fit and the next
    benchmark. A view costs no copy; a method that needs to write copies first.
    """
    views = {}
    for field in fields(cells):
        view = getattr(cells, field.name).view()
        view.flags.writeable = False
        views[field.name] = view
    return Cells(**views)


def _blank_labels(cells: Cells, window: str, window_cells: frozenset[str]) -> Cells:
    """Blank the window's labels and every label that shares one of its cells (r2, (f))."""
    names, inverse = np.unique(cells.labels.astype(str), return_inverse=True)
    shares = np.array([bool(parse_label_set(name) & window_cells) for name in names], dtype=bool)
    labels = cells.labels.copy()
    labels[(cells.window == window) | shares[inverse.reshape(-1)]] = ""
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
    score_mask: np.ndarray | None = None,
    window_cells: Mapping[str, frozenset[str]] | None = None,
) -> StateScore:
    """Score a method and the parametric method on one state's eligible rows.

    Parameters
    ----------
    source, target : Cells
        The state's source libraries and target cells.
    method : callable
        ``method(source, donors, seed=seed)`` returning a ``MethodOutput``. If it has a
        true ``uses_labels`` attribute it is called once per row with that row's window
        labels blanked. Its inputs are read-only views; a method that writes one fails,
        and one that needs to write copies first (r2.10 FX66). ``np.asarray`` of a float
        input returns the same read-only array, so copy before an in-place step or before a
        library that writes its input, such as an AnnData preprocessing step that works in
        place (r2.12 FX82, claude-sub N8). Restoring writes (``setflags`` or ``.base``) is
        outside this contract: views guard against accidents, not against a method that
        unlocks them (r2.11 FX76, GPT-Sol r2.10 ISO-2, claude-sub N4, L1).
    p_prediction : mapping
        The parametric method's target-scale prediction per window, on the scoring genes.
    sigma2_t : numpy.ndarray
        Frozen target noise variance per scoring gene.
    k_max, floor : int
        Eligibility parameters (rule B1).
    seed : int
        Seed handed to the method; a method draws randomness only from it, never from the
        global random state (r2.11 FX76).
    transductive : bool, default=False
        Fit on all target cells. Such a score never enters a contrast.
    score_mask : numpy.ndarray, optional
        One boolean per expression column; the errors and the divisor use the true
        columns, and the predictions keep every column. ``None`` scores every column.
    window_cells : mapping, optional
        The Sulston cells of each window; required for a label-using method, whose fit
        loses every label that shares a cell with the scored window.

    Returns
    -------
    StateScore
        The scores and rows, or ``not_computed`` with a reason.

    Raises
    ------
    DataContractError
        If the frame's own inputs are inconsistent, overflow or are not finite.

    Notes
    -----
    Design ref: 0d2a r3 B2–B5; 0d2a.2 r2.1 D61. A method failure of any fit makes the
    whole state ``not_computed``; no partial row set is scored. So do fits whose outputs
    differ in kind (``method_failed:mixed_kinds``), a fit whose scoring or window mean
    overflows, or whose coordinates underflow in the donor distances
    (``method_failed:FloatingPointError``; r2.2 D62 = B, r2.3 D63 = B, r2.4 D64 = A), and a
    fit whose predictions, errors or scores are not finite (``method_failed:non_finite``;
    r2.3). The frame's side is scored before any fit; an overflow or a non-finite value
    there raises ``DataContractError`` (r2.3). The underflow trap refuses only a squared
    coordinate difference that is tiny and inexact, which needs a nonzero coordinate below
    2**-485 (an exact subnormal square such as (2**-512)**2 passes; float32 coordinates
    never trigger it), and also covers the mean of the chosen donors' expression, which
    can underflow even when every coordinate is 0: an extreme target value in a donor the
    method chooses is reported as the method's failure (r2.4, r2.5 FX46).
    """
    n_columns = target.expression.shape[1]
    mask = np.ones(n_columns, dtype=bool) if score_mask is None else np.asarray(score_mask)
    if mask.dtype != bool or mask.shape != (n_columns,) or not mask.any():
        raise DataContractError(
            "score_mask must hold one boolean per expression column, at least one true"
        )
    sigma2 = np.asarray(sigma2_t, dtype=float)
    if sigma2.ndim != 1 or sigma2.shape[0] != int(mask.sum()):
        raise DataContractError("sigma2_t must have one value per scoring gene")
    with np.errstate(over="ignore"):  # an overflowing sum is refused just below
        sigma2_sum = float(sigma2.sum())
    if not np.all(np.isfinite(sigma2)) or np.any(sigma2 < 0) or not 0 < sigma2_sum < np.inf:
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
        prediction = np.asarray(p_prediction[row.window], dtype=float)
        if prediction.shape != sigma2.shape:
            raise DataContractError(f"parametric prediction of {row.window} has a wrong shape")
        if not np.all(np.isfinite(prediction)):
            raise DataContractError(f"parametric prediction of {row.window} is not finite")
    frame, numerator_p, denominator = _frame(rows, source, target, mask, p_prediction, sigma2)
    uses_labels = bool(getattr(method, "uses_labels", False))
    if uses_labels:
        if window_cells is None:
            raise DataContractError("a label-using method needs the cells of every window")
        absent = sorted({row.window for row in rows} - {str(key) for key in window_cells})
        if absent:
            raise DataContractError(f"window cells are missing for {absent}")
    n_rows = {w: sum(row.window == w for row in rows) for w in {row.window for row in rows}}
    per_replicate = uses_labels or not transductive
    groups: dict[tuple[str, str], list[int]] = {}
    for index, row in enumerate(rows):
        key = (row.replicate if per_replicate else "", row.window if uses_labels else "")
        groups.setdefault(key, []).append(index)
    scored: list[RowScore | None] = [None] * len(rows)
    kind = None
    for indices in groups.values():
        first = rows[indices[0]]
        fit_target = target if transductive else drop_replicate(target, first.replicate)
        fit_source = source
        if uses_labels:
            cells_of_window = frozenset(window_cells[first.window])
            fit_source = _blank_labels(source, first.window, cells_of_window)
            fit_target = _blank_labels(fit_target, first.window, cells_of_window)
        shapes = {
            "expression": (len(source), n_columns),
            "source": (len(source),),
            "donors": (len(fit_target),),
        }
        try:
            output = _checked(
                method(_read_only(fit_source), _read_only(fit_target), seed=seed), shapes
            )
        except Exception as error:  # noqa: BLE001 - any method failure is a status
            return _not_computed(f"method_failed:{type(error).__name__}", transductive)
        if kind is not None and output.kind != kind:  # D61: one scoring rule per state
            return _not_computed("method_failed:mixed_kinds", transductive)
        kind = output.kind
        try:  # D62 = B: a fit whose scoring overflows is the method's failure (B5)
            with np.errstate(over="raise"):  # overflowing coordinates would tie the donors
                for index in indices:
                    scored[index] = _score_row(rows[index], frame[index], output, fit_target, mask)
        except FloatingPointError as error:
            return _not_computed(f"method_failed:{type(error).__name__}", transductive)
        for index in indices:  # r2.3 FX26: a matrix product or a float sum never raises
            score = scored[index]
            if not (np.all(np.isfinite(score.prediction)) and np.isfinite(score.d2_method)):
                return _not_computed("method_failed:non_finite", transductive)
        del output, fit_target, fit_source  # one fit in memory at a time (r2, (e))
    try:  # r2.4 D64 = A: a window mean that overflows fails the fit, as a row's mean does
        with np.errstate(over="raise"):
            _window_means(scored)
    except FloatingPointError as error:
        return _not_computed(f"method_failed:{type(error).__name__}", transductive)
    numerator_m = denominator_desc = 0.0
    for row_score in scored:
        w = 1.0 / n_rows[row_score.window]
        numerator_m += w * row_score.d2_method
        denominator_desc += w * float(sigma2.sum()) * (1.0 + 1.0 / row_score.m_eff)
    if not np.isfinite(denominator_desc):  # r2.5 FX41, D65 = B: unreachable after FX40
        raise DataContractError(f"the descriptive divisor {denominator_desc!r} is not finite")
    r_m, r_p = numerator_m / denominator, numerator_p / denominator
    r_descriptive = numerator_m / denominator_desc
    if not np.all(np.isfinite([r_m, r_m - r_p, r_descriptive])):  # r2.3 FX26
        return _not_computed("method_failed:non_finite", transductive)
    return StateScore(
        "computed",
        "",
        r_m,
        r_p,
        r_m - r_p,
        r_descriptive,
        tuple(scored),
        transductive,
        denominator,
    )


def _frame(
    rows: Sequence[Row],
    source: Cells,
    target: Cells,
    mask: np.ndarray,
    p_prediction: Mapping[str, np.ndarray],
    sigma2: np.ndarray,
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray, float]], float, float]:
    """Score the frame's side of every row before any fit (r2.3 FX25).

    Returns each row's source window, normalised source weights, masked target profile and
    the parametric squared error, with R_P's numerator and the divisor. These are our
    inputs, so an overflow or a non-finite value here is a contract error, never a method
    failure. A score is promised up to rounding, not exactly (r2.8 FX60, r2.9 FX64, r2.10
    FX72). For fixed rows and selected donors, rounding in each sum perturbs each summand
    relative to itself by at most about (n + c) * 2**-53 to first order, where n counts the
    terms of that sum (the cells of a window or row in a weight normalisation and in a
    weighted mean, the k donors of a mean, the genes in a squared error and in sum(sigma2),
    or the rows of a score) and c is a small constant for the term's own products and
    quotients; on top of that come absolute underflow losses. Within one score only the
    difference z - prediction can cancel; every later term is non-negative, so given those
    differences and absent significant intermediate underflow, R_method and R_P are each
    relatively accurate to about (2G + 2R + 4) * 2**-53 to first order (G scored genes, R
    rows), and R_descriptive, whose divisor rounds 1/m_eff, 1 + 1/m_eff and the product per
    term, to about (2G + 2R + 7) * 2**-53 given the computed m_eff, whose own rounding is not
    counted (r2.12 FX82, GPT-Sol r2.11 NUM-3, claude-sub N6/N7); the differences carry
    absolute, not relative, error. A square or
    weighted term that underflows loses absolutely, not relatively: a score of normal size
    can come out 0 when its squares are subnormal (r2.11 FX75, GPT-Sol r2.10 NUM-2,
    claude-sub N1). This
    bounds each sum and each score, not a contrast or rank of two scores that cancel or tie,
    and it is not one proved set of perturbed inputs for every published value. No relative
    accuracy is promised for a value that is itself near the underflow range: a V6 window
    mean of order 2**-1074 can round to 0 and change the peak (GPT-Sol r2.7 S4). Two floors
    keep that promise. Every positive
    weight's share of its window or row must be at least 2**-1022, the smallest normal
    float, so each share keeps all its bits; a subnormal share can lose the whole term
    before it meets a large value (r2.7 FX52, D67 = A). The divisor must be at least
    2**-970 and its double finite. Above that floor (the smallest normal float over machine
    epsilon) an underflow after the products, in a squared or weighted row error, costs at
    most 2**-105 of the score per operation, on an absolute scale; below it, rounding to
    zero can turn a positive score into a tie (r2.6 FX47, D66 = A). The descriptive divisor
    multiplies each term by 1 + 1/m_eff, at most 2 once m_eff >= 1 (r2.5 FX40). It adds the
    same rounded terms w * sum(sigma2), times that factor, in the same row order, so in
    floating point it is at most twice this divisor (r2.4 FX35; proof in the r2.4 review
    synthesis, V1).
    """
    n_rows = {w: sum(row.window == w for row in rows) for w in {row.window for row in rows}}
    frame = []
    numerator_p = denominator = 0.0
    try:  # inputs are finite; a silent inf from a matrix product is caught by R_P below
        with np.errstate(over="raise"):
            for row in rows:
                in_window = (source.window == row.window) & (source.weight > 0)
                weights = source.weight[in_window] / source.weight[in_window].sum()
                if not (weights >= 2.0**-1022).all():  # r2.7 FX52, D67 = A
                    raise DataContractError(
                        f"a positive source weight in window {row.window}"
                        " has a share below 2**-1022"
                    )
                in_row = (target.window == row.window) & (target.replicate == row.replicate)
                total = target.weight[in_row].sum()
                if not total > 0:
                    raise DataContractError(
                        f"target replicate {row.replicate} has zero weight in window {row.window}"
                    )
                share = target.weight[in_row] / total
                if not (share[target.weight[in_row] > 0] >= 2.0**-1022).all():  # r2.7 FX52
                    raise DataContractError(
                        f"a positive target weight in window {row.window}"
                        " has a share below 2**-1022"
                    )
                z = (share @ target.expression[in_row])[mask]
                d2_p = float(np.sum((z - np.asarray(p_prediction[row.window], dtype=float)) ** 2))
                frame.append((in_window, weights, z, d2_p))
    except FloatingPointError as error:
        raise DataContractError(f"the frame's inputs overflow: {error}") from error
    for row, (_, _, _, d2_p) in zip(rows, frame, strict=True):
        w = 1.0 / n_rows[row.window]
        numerator_p += w * d2_p
        denominator += w * float(sigma2.sum())
    if not (2.0**-970 <= denominator and np.isfinite(2.0 * denominator)):  # FX35, FX47
        raise DataContractError(
            f"the frame's divisor {denominator!r} must be at least 2**-970"
            " and at most half the largest float"
        )
    if not np.isfinite(numerator_p / denominator):
        raise DataContractError("the parametric score of the frame is not finite")
    return frame, numerator_p, denominator


def _score_row(
    row: Row,
    frame_row: tuple[np.ndarray, np.ndarray, np.ndarray, float],
    output: MethodOutput,
    fit_target: Cells,
    mask: np.ndarray,
) -> RowScore:
    """Predict one row from a fit and return its squared errors on the masked genes."""
    in_window, weights, z, d2_p = frame_row
    m_eff = float("inf")  # an expression output borrows no donor: no donor-noise factor
    if output.kind == "expression":
        library = output.source[in_window]
    else:
        keep = fit_target.replicate != row.replicate
        whole = bool(keep.all())  # an inductive fit has no cell of the row's replicate
        with np.errstate(under="raise"):  # D63 = B: tiny coordinates would tie the donors
            library, chosen = transfer(
                output.source[in_window],
                output.donors if whole else output.donors[keep],
                fit_target.expression if whole else fit_target.expression[keep],
                fit_target.obs_id if whole else fit_target.obs_id[keep],
                row.k,
            )
        donor_replicate = (fit_target.replicate if whole else fit_target.replicate[keep])[chosen]
        share: dict[str, float] = {}
        for weight, names in zip(weights, donor_replicate, strict=True):
            for name in names:
                share[str(name)] = share.get(str(name), 0.0) + float(weight) / row.k
        # r2.5 FX40: at least one donor batch; rounded shares may sum above 1 (V1)
        m_eff = max(1.0, 1.0 / sum(value**2 for value in share.values()))
    prediction = weights @ library
    d2_m = float(np.sum((z - prediction[mask]) ** 2))
    return RowScore(row.window, row.replicate, row.k, m_eff, prediction, d2_m, d2_p, z)


def parametric_score(
    state: StateScore, p_prediction: Mapping[str, np.ndarray]
) -> tuple[float, tuple[float, ...]]:
    """Score another parametric prediction on a state's rows with its divisor (r2, (b)).

    Parameters
    ----------
    state : StateScore
        A computed state; its rows carry the masked targets.
    p_prediction : mapping
        The other parametric method's prediction per window, on the scoring genes.

    Returns
    -------
    tuple
        The score R and the squared error of each row, in the state's row order.

    Raises
    ------
    DataContractError
        If the state is not computed, a prediction is missing, misshapen or not finite, or
        the score overflows or is not finite (r2.3 FX28).

    Notes
    -----
    Design ref: 0d2a.2 design r2 section 1 (b). The method is not refitted, so B1 and B1g
    are compared with a benchmark on exactly the same rows and divisor.
    """
    if state.status != "computed":
        raise DataContractError("a parametric score needs a computed state")
    n_rows: dict[str, int] = {}
    for row in state.rows:
        n_rows[row.window] = n_rows.get(row.window, 0) + 1
    numerator = 0.0
    d2: list[float] = []
    for row in state.rows:
        if row.window not in p_prediction:
            raise DataContractError(f"parametric prediction is missing for {row.window}")
        prediction = np.asarray(p_prediction[row.window], dtype=float)
        if prediction.shape != row.z.shape:
            raise DataContractError(f"parametric prediction of {row.window} has a wrong shape")
        if not np.all(np.isfinite(prediction)):
            raise DataContractError(f"parametric prediction of {row.window} is not finite")
        try:
            with np.errstate(over="raise"):
                value = float(np.sum((row.z - prediction) ** 2))
        except FloatingPointError as error:  # r2.3 FX28: B1 and B1g are frame methods
            raise DataContractError(f"parametric prediction of {row.window} overflows") from error
        d2.append(value)
        numerator += value / n_rows[row.window]
    score = numerator / state.denominator
    if not np.isfinite(score):
        raise DataContractError("the parametric score is not finite")
    return score, tuple(d2)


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


def _window_means(rows: Sequence[RowScore]) -> dict[str, np.ndarray]:
    """Average the predictions over each window's rows, in window order."""
    grouped: dict[str, list[np.ndarray]] = {}
    for row in rows:
        grouped.setdefault(row.window, []).append(row.prediction)
    return {window: np.mean(values, axis=0) for window, values in sorted(grouped.items())}


def window_predictions(state: StateScore) -> dict[str, np.ndarray]:
    """Average a state's predictions over each window's eligible rows (rule B8).

    ``score_state`` has computed these means under its overflow trap (r2.4 D64 = A), so a
    computed state's means are finite.
    """
    if state.status != "computed":
        raise DataContractError("window predictions need a computed state")
    return _window_means(state.rows)
