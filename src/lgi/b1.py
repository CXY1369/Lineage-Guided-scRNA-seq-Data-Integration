"""Implement the frozen B0, B1, and B1g Phase 1 estimators.

Inputs
------
Window-by-gene source and target means, frozen noise ceilings, replicate counts, and
founder-group labels.

Outputs
-------
Fitted affine maps, group residual corrections, decile priors, and bracket offsets.

Design references
-----------------
O1b amendment §§2.5–2.9, design v0.5 §3B, and phase 0d1 task spec §§3 and 7.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from lgi.errors import DataContractError

SCALE_EPS = 0.05


@dataclass(frozen=True)
class B1Fit:
    """Store all per-gene estimates and hyperparameters of one B1 fit."""

    m_s: np.ndarray
    m_t: np.ndarray
    s_s: np.ndarray
    s_t: np.ndarray
    gamma_hat: np.ndarray
    ell_hat: np.ndarray
    q_s: np.ndarray
    q_t: np.ndarray
    v: np.ndarray
    w: np.ndarray
    gamma_bar: float
    tau2: float
    ell_bar: float
    kappa2: float
    gamma_star: np.ndarray
    ell_star: np.ndarray
    estimation_mask: np.ndarray

    @property
    def tau(self) -> float:
        """Return the fitted location spread."""
        return float(np.sqrt(self.tau2))

    @property
    def kappa(self) -> float:
        """Return the fitted log-scale spread."""
        return float(np.sqrt(self.kappa2))


@dataclass(frozen=True)
class B1gFit:
    """Store a B1 fit and its founder-group location corrections."""

    b1: B1Fit
    groups: np.ndarray
    group_residual: dict[str, np.ndarray]
    group_v: dict[str, np.ndarray]
    group_star: dict[str, np.ndarray]
    tau2_grp: float


@dataclass(frozen=True)
class DecilePriors:
    """Store expression-decile breakpoints and estimation-gene priors."""

    levels: np.ndarray
    deciles: np.ndarray
    breakpoints: np.ndarray
    gamma_bar: np.ndarray
    ell_bar: np.ndarray


@dataclass(frozen=True)
class BracketOffset:
    """Store bracket offsets, embryo-jackknife variances, and shrunk offsets."""

    gamma_hat: np.ndarray
    variance: np.ndarray
    gamma_star: np.ndarray
    tau2_br: float


def _as_gene_vector(values: Any, n_genes: int, name: str) -> np.ndarray:
    """Validate and broadcast a per-gene vector."""
    result = np.asarray(values, dtype=float)
    if result.ndim == 0:
        result = np.full(n_genes, float(result), dtype=float)
    if result.shape != (n_genes,):
        raise DataContractError(f"{name} has shape {result.shape}, expected {(n_genes,)}")
    if not np.isfinite(result).all():
        raise DataContractError(f"{name} contains non-finite values")
    return result


def _harmonic_count(values: Any, n_windows: int, name: str) -> float:
    """Return the harmonic mean of positive replicate counts."""
    result = np.asarray(values, dtype=float)
    if result.ndim == 0:
        result = np.full(n_windows, float(result), dtype=float)
    if result.shape != (n_windows,):
        raise DataContractError(f"{name} has shape {result.shape}, expected {(n_windows,)}")
    if not np.isfinite(result).all() or (result <= 0).any():
        raise DataContractError(f"{name} must contain positive finite replicate counts")
    return float(n_windows / np.sum(1.0 / result))


def _log_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Compute a log ratio without evaluating log at zero."""
    result = np.zeros_like(numerator, dtype=float)
    both_positive = (numerator > 0) & (denominator > 0)
    np.divide(numerator, denominator, out=result, where=both_positive)
    result[both_positive] = np.log(result[both_positive])
    result[(numerator == 0) & (denominator > 0)] = -np.inf
    result[(numerator > 0) & (denominator == 0)] = np.inf
    return result


def _shrink(
    estimate: np.ndarray,
    sampling_variance: np.ndarray,
    prior: float | np.ndarray,
    prior_variance: float,
) -> np.ndarray:
    """Apply the masked empirical-Bayes shrinkage formula."""
    result = np.asarray(estimate, dtype=float).copy()
    denominator = prior_variance + sampling_variance
    valid = denominator > 0
    numerator = np.zeros_like(result)
    np.add(prior_variance * estimate, sampling_variance * prior, out=numerator, where=valid)
    np.divide(numerator, denominator, out=result, where=valid)
    return result


def scale_sampling_variance(
    s_s: np.ndarray,
    s_t: np.ndarray,
    q_s: np.ndarray,
    q_t: np.ndarray,
    k: int,
    *,
    scale_eps: float = SCALE_EPS,
) -> np.ndarray:
    """Compute the gene-specific delta-method variance of the log scale ratio.

    Parameters
    ----------
    s_s, s_t : numpy.ndarray
        Source and target sample standard deviations for each gene.
    q_s, q_t : numpy.ndarray
        Frozen-noise variances of one source and target window mean.
    k : int
        Number of training windows.
    scale_eps : float, default=0.05
        The additive SD stabilizer from the preregistration.

    Returns
    -------
    numpy.ndarray
        The per-gene variance ``w_g``.

    Raises
    ------
    ValueError
        If ``k < 2``, ``scale_eps < 0``, or a positive-noise side has zero stabilized SD.
    DataContractError
        If the vectors have different shapes or contain invalid values.

    Notes
    -----
    Design ref: phase 0d1 §§1 and 3.2, P1c/P1d. Terms with ``q_X == 0`` are masked
    before division, so the frozen zero-sigma genes do not create a warning or 0/0.
    """
    if k < 2:
        raise ValueError("k must be at least 2")
    if scale_eps < 0:
        raise ValueError("scale_eps must be non-negative")
    arrays = [np.asarray(value, dtype=float) for value in (s_s, s_t, q_s, q_t)]
    if any(array.shape != arrays[0].shape for array in arrays[1:]):
        raise DataContractError("scale variance vectors have different shapes")
    if any(not np.isfinite(array).all() or (array < 0).any() for array in arrays):
        raise DataContractError("scale variance vectors must be finite and non-negative")

    result = np.zeros(arrays[0].shape, dtype=float)
    for sd, q in ((arrays[0], arrays[2]), (arrays[1], arrays[3])):
        positive_noise = q > 0
        stabilized = sd + float(scale_eps)
        if np.any(positive_noise & (stabilized == 0)):
            raise ValueError("scale_eps leaves a positive-noise SD at zero")
        signal_variance = np.maximum(sd**2 - q, 0.0)
        variance_s2 = (4.0 * q * signal_variance + 2.0 * q**2) / float(k - 1)
        denominator = 4.0 * np.maximum(sd**2, q) * stabilized**2
        term = np.zeros_like(result)
        np.divide(variance_s2, denominator, out=term, where=positive_noise)
        result += term
    return result


def fit_b1(
    x: np.ndarray,
    z: np.ndarray,
    estimation_mask: np.ndarray,
    sigma_s: np.ndarray,
    sigma_t: np.ndarray,
    n_s: np.ndarray,
    n_t: np.ndarray,
    *,
    scale_eps: float = SCALE_EPS,
) -> B1Fit:
    """Fit the frozen ComBat-style location-and-scale identity-anchor map.

    Parameters
    ----------
    x, z : numpy.ndarray
        ``(K, G)`` source and target window means.
    estimation_mask : numpy.ndarray
        Boolean length-``G`` mask used only for hyperparameters.
    sigma_s, sigma_t : numpy.ndarray
        Frozen source and target ``sigma`` vectors.
    n_s, n_t : numpy.ndarray
        Replicate counts for the training windows on each side.
    scale_eps : float, keyword-only, default=0.05
        Additive SD stabilizer in the log-scale ratio.

    Returns
    -------
    B1Fit
        Per-gene estimates, sampling variances, hyperparameters, and shrunk parameters.

    Raises
    ------
    DataContractError
        If the arrays are incompatible, fewer than two windows are supplied, or no
        estimation genes are selected.
    ValueError
        If the scale-variance contract is violated.

    Notes
    -----
    Design ref: phase 0d1 §3.2 and anti-leakage §10. Hyperparameters use estimation genes
    only, while every gene receives its own training-anchor estimate.
    """
    source = np.asarray(x, dtype=float)
    target = np.asarray(z, dtype=float)
    if source.ndim != 2 or target.shape != source.shape:
        raise DataContractError("x and z must have the same two-dimensional shape")
    n_windows, n_genes = source.shape
    if n_windows < 2:
        raise DataContractError("B1 needs at least two training windows")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise DataContractError("B1 means must be finite")
    mask = np.asarray(estimation_mask, dtype=bool)
    if mask.shape != (n_genes,) or not mask.any():
        raise DataContractError("estimation_mask must select at least one gene")
    sigma_source = _as_gene_vector(sigma_s, n_genes, "sigma_s")
    sigma_target = _as_gene_vector(sigma_t, n_genes, "sigma_t")
    h_s = _harmonic_count(n_s, n_windows, "n_s")
    h_t = _harmonic_count(n_t, n_windows, "n_t")
    m_s = source.mean(axis=0)
    m_t = target.mean(axis=0)
    s_s = source.std(axis=0, ddof=1)
    s_t = target.std(axis=0, ddof=1)
    gamma_hat = m_t - m_s
    ell_hat = _log_ratio(s_t + scale_eps, s_s + scale_eps)
    q_s = sigma_source**2 / h_s
    q_t = sigma_target**2 / h_t
    v = (q_s + q_t) / float(n_windows)
    w = scale_sampling_variance(s_s, s_t, q_s, q_t, n_windows, scale_eps=scale_eps)
    gamma_bar = float(np.mean(gamma_hat[mask]))
    gamma_variance = 0.0 if int(mask.sum()) == 1 else float(np.var(gamma_hat[mask], ddof=1))
    tau2 = float(max(0.0, gamma_variance - np.mean(v[mask])))
    ell_bar = float(np.mean(ell_hat[mask]))
    ell_variance = 0.0 if int(mask.sum()) == 1 else float(np.var(ell_hat[mask], ddof=1))
    kappa2 = float(max(0.0, ell_variance - np.mean(w[mask])))
    gamma_star = _shrink(gamma_hat, v, gamma_bar, tau2)
    ell_star = _shrink(ell_hat, w, ell_bar, kappa2)
    return B1Fit(
        m_s,
        m_t,
        s_s,
        s_t,
        gamma_hat,
        ell_hat,
        q_s,
        q_t,
        v,
        w,
        gamma_bar,
        tau2,
        ell_bar,
        kappa2,
        gamma_star,
        ell_star,
        mask,
    )


def predict_b1(fit: B1Fit, x_new: np.ndarray) -> np.ndarray:
    """Predict target-scale values with a fitted B1 affine map.

    Parameters
    ----------
    fit : B1Fit
        Fitted B1 parameters.
    x_new : numpy.ndarray
        Source-scale values with a final dimension equal to the gene count.

    Returns
    -------
    numpy.ndarray
        Target-scale predictions with the shape of ``x_new``.

    Raises
    ------
    DataContractError
        If the gene dimension does not match the fit.

    Notes
    -----
    Design ref: phase 0d1 §3.2.
    """
    values = np.asarray(x_new, dtype=float)
    if values.ndim == 0 or values.shape[-1] != fit.m_s.size:
        raise DataContractError("x_new has a gene dimension incompatible with the B1 fit")
    return fit.m_s + fit.gamma_star + np.exp(fit.ell_star) * (values - fit.m_s)


def fit_b1g(
    x: np.ndarray,
    z: np.ndarray,
    groups: np.ndarray,
    estimation_mask: np.ndarray,
    sigma_s: np.ndarray,
    sigma_t: np.ndarray,
    n_s: np.ndarray,
    n_t: np.ndarray,
    *,
    scale_eps: float = SCALE_EPS,
) -> B1gFit:
    """Fit B1 and founder-group location residuals on top of it.

    Parameters
    ----------
    x, z, estimation_mask, sigma_s, sigma_t, n_s, n_t : see :func:`fit_b1`
    groups : numpy.ndarray
        Founder-group label for each training anchor.
    scale_eps : float, keyword-only, default=0.05
        Additive SD stabilizer passed to :func:`fit_b1`.

    Returns
    -------
    B1gFit
        The B1 fit, group residual estimates, sampling variances, and shrunk residuals.

    Raises
    ------
    DataContractError
        If ``groups`` is not aligned with the training windows.

    Notes
    -----
    Design ref: phase 0d1 §3.3 and P4b. Scale remains global; group effects are location
    corrections only. If no group has ``2 <= k < K``, the group prior is exactly zero.
    """
    source = np.asarray(x, dtype=float)
    labels = np.asarray(groups, dtype=str)
    if labels.shape != (source.shape[0],):
        raise DataContractError("groups must have one label per training window")
    b1 = fit_b1(
        source,
        z,
        estimation_mask,
        sigma_s,
        sigma_t,
        n_s,
        n_t,
        scale_eps=scale_eps,
    )
    k_total = source.shape[0]
    residual = np.asarray(z, dtype=float) - predict_b1(b1, source)
    counts = {group: int(np.sum(labels == group)) for group in np.unique(labels)}
    group_residual: dict[str, np.ndarray] = {}
    group_v: dict[str, np.ndarray] = {}
    pairs: list[np.ndarray] = []
    for group, count in counts.items():
        if not 2 <= count < k_total:
            continue
        selected = labels == group
        group_residual[group] = residual[selected].mean(axis=0)
        h_s = _harmonic_count(np.asarray(n_s, dtype=float)[selected], count, "n_s[group]")
        h_t = _harmonic_count(np.asarray(n_t, dtype=float)[selected], count, "n_t[group]")
        n_s_vec = np.asarray(sigma_s, dtype=float)
        n_t_vec = np.asarray(sigma_t, dtype=float)
        variance = (n_t_vec**2 / h_t + np.exp(2.0 * b1.ell_star) * n_s_vec**2 / h_s) * (
            1.0 / count - 1.0 / k_total
        )
        group_v[group] = variance
        if b1.estimation_mask.any():
            pairs.append(
                np.column_stack(
                    (group_residual[group][b1.estimation_mask], variance[b1.estimation_mask])
                )
            )
    if pairs:
        stacked = np.vstack(pairs)
        tau2_grp = float(max(0.0, np.mean(stacked[:, 0] ** 2) - np.mean(stacked[:, 1])))
    else:
        tau2_grp = 0.0
    group_star = {
        group: _shrink(group_residual[group], group_v[group], 0.0, tau2_grp)
        for group in group_residual
    }
    return B1gFit(b1, labels, group_residual, group_v, group_star, tau2_grp)


def predict_b1g(fit: B1gFit, x_new: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Predict with B1 plus the fitted founder-group location correction.

    Parameters
    ----------
    fit : B1gFit
        Fitted B1g parameters.
    x_new : numpy.ndarray
        Source-scale values with a final gene dimension.
    groups : numpy.ndarray
        Founder-group label for each row in ``x_new``.

    Returns
    -------
    numpy.ndarray
        B1g target-scale predictions.

    Raises
    ------
    DataContractError
        If the row count or gene dimension is incompatible.

    Notes
    -----
    Design ref: phase 0d1 §3.3. Unknown or non-estimable groups receive zero residual,
    including groups with ``k = 0`` or ``k = K``.
    """
    values = np.asarray(x_new, dtype=float)
    labels = np.asarray(groups, dtype=str)
    if values.ndim == 0 or values.shape[-1] != fit.b1.m_s.size:
        raise DataContractError("x_new has a gene dimension incompatible with the B1g fit")
    if values.ndim == 1:
        if labels.shape != (1,):
            raise DataContractError("groups must have one label for one-dimensional x_new")
        output = predict_b1(fit.b1, values).copy()
        if labels[0] in fit.group_star:
            output += fit.group_star[labels[0]]
        return output
    if labels.shape != (values.shape[0],):
        raise DataContractError("groups must have one label per prediction row")
    output = predict_b1(fit.b1, values).copy()
    for group, correction in fit.group_star.items():
        output[labels == group] += correction
    return output


def predict_b0(x_new: np.ndarray) -> np.ndarray:
    """Return the uncorrected B0 identity prediction.

    Parameters
    ----------
    x_new : numpy.ndarray
        Source-scale values.

    Returns
    -------
    numpy.ndarray
        A copy of ``x_new``.

    Raises
    ------
    None

    Notes
    -----
    Design ref: phase 0d1 §3.4.
    """
    return np.asarray(x_new, dtype=float).copy()


def founder_group(cell: str) -> str:
    """Map a Sulston cell to its frozen founder group.

    Parameters
    ----------
    cell : str
        Sulston cell or precursor name.

    Returns
    -------
    str
        One of ``AB``, ``MS``, ``E``, ``C``, ``D``, ``P4``, or ``pre``.

    Raises
    ------
    DataContractError
        If the cell has no frozen founder assignment.

    Notes
    -----
    Design ref: phase 0d1 §3.3 and P5. Z2 and Z3 are assigned to P4 despite being outside
    the primary windows; P0, P1, EMS, P2, and P3 form ``pre``.
    """
    text = str(cell)
    if text in {"P0", "P1", "EMS", "P2", "P3"}:
        return "pre"
    if text in {"Z2", "Z3"} or text.startswith("P4"):
        return "P4"
    for prefix in ("AB", "MS", "E", "C", "D"):
        if text.startswith(prefix):
            return prefix
    raise DataContractError(f"Cell has no frozen founder group: {cell!r}")


def decile_priors(
    levels: np.ndarray,
    gamma_hat: np.ndarray,
    ell_hat: np.ndarray,
    estimation_mask: np.ndarray,
    *,
    target_levels: np.ndarray | None = None,
) -> DecilePriors:
    """Compute ten expression-level priors from estimation genes only.

    Parameters
    ----------
    levels : numpy.ndarray
        Per-gene Cole level over the 11 candidate windows.
    gamma_hat, ell_hat : numpy.ndarray
        Per-gene B1 location and log-scale estimates.
    estimation_mask : numpy.ndarray
        Genes allowed to define breakpoints and priors.
    target_levels : numpy.ndarray, optional
        Levels to classify; defaults to ``levels``.

    Returns
    -------
    DecilePriors
        Linear-quantile breakpoints, target deciles, and per-decile priors.

    Raises
    ------
    DataContractError
        If the arrays are not aligned or no finite estimation level exists.

    Notes
    -----
    Design ref: phase 0d1 §7 and P21/P25. Breakpoints use numpy's linear empirical
    quantiles and the interval convention ``b[k-1] < level <= b[k]``.
    """
    level_values = np.asarray(levels, dtype=float)
    gamma = np.asarray(gamma_hat, dtype=float)
    ell = np.asarray(ell_hat, dtype=float)
    mask = np.asarray(estimation_mask, dtype=bool)
    if not (level_values.ndim == gamma.ndim == ell.ndim == 1 == mask.ndim):
        raise DataContractError("decile inputs must be one-dimensional")
    if not (len(level_values) == len(gamma) == len(ell) == len(mask)):
        raise DataContractError("decile inputs have different lengths")
    if not mask.any() or not np.isfinite(level_values[mask]).all():
        raise DataContractError("decile estimation levels must contain finite values")
    quantiles = np.quantile(level_values[mask], np.arange(0.1, 1.0, 0.1), method="linear")
    target = level_values if target_levels is None else np.asarray(target_levels, dtype=float)
    if target.ndim != 1 or not np.isfinite(target).all():
        raise DataContractError("target_levels must be a finite one-dimensional array")
    target_deciles = np.searchsorted(quantiles, target, side="left") + 1
    gamma_bar = np.full(10, np.nan, dtype=float)
    ell_bar = np.full(10, np.nan, dtype=float)
    source_deciles = np.searchsorted(quantiles, level_values, side="left") + 1
    for decile in range(1, 11):
        selected = mask & (source_deciles == decile)
        if selected.any():
            gamma_bar[decile - 1] = np.mean(gamma[selected])
            ell_bar[decile - 1] = np.mean(ell[selected])
    return DecilePriors(
        level_values, target_deciles.astype(np.int64), quantiles, gamma_bar, ell_bar
    )


def bracket_offset(
    rows: Sequence[tuple[str, str, str]],
    cole_states: Mapping[str, tuple[Sequence[str], np.ndarray]],
    tintori_units: Mapping[str, tuple[Sequence[str], np.ndarray]],
    m_s: np.ndarray,
    ell_bar: np.ndarray,
    deciles: np.ndarray,
    estimation_mask: np.ndarray,
    *,
    gamma_bar: np.ndarray,
    lambda_24: float,
) -> BracketOffset:
    """Estimate centered bracket offsets and their embryo-jackknife variances.

    Parameters
    ----------
    rows : sequence of tuple of str
        One ``(earlier state, later state, Tintori unit)`` key triple per bracket row.
    cole_states, tintori_units : mapping
        Per key, the complete embryos and their ``(n_embryos, G)`` pseudobulk values.
    m_s, ell_bar, gamma_bar : numpy.ndarray
        Full primary-window Tintori mean, and B1_tc's decile priors, per gene or per
        decile (ten entries).
    deciles : numpy.ndarray
        One-based expression-decile assignment per gene.
    estimation_mask : numpy.ndarray
        Genes used to estimate the pooled bracket prior variance.
    lambda_24 : float
        The interpolation weight of the Cole 28 state.

    Returns
    -------
    BracketOffset
        Raw offsets, embryo-jackknife variances, shrunk offsets, and ``tau2_br``.

    Raises
    ------
    DataContractError
        If the inputs are incompatible, a state or unit is named by no row, or a
        deletion would empty a state or unit.

    Notes
    -----
    Design ref: phase 0d1 §7 and §4.4. Each deletion removes one Cole or one Tintori
    embryo from every state or unit it is in and recomputes their means, with m_S and
    ell_bar held fixed. The variance sums §4.4's formula over the two datasets.
    """
    if not rows:
        raise DataContractError("bracket_offset needs at least one bracket row")
    source_mean = np.asarray(m_s, dtype=float)
    n_genes = source_mean.shape[0]
    decile_values = np.asarray(deciles, dtype=int)
    mask = np.asarray(estimation_mask, dtype=bool)
    if source_mean.ndim != 1 or decile_values.shape != source_mean.shape:
        raise DataContractError("bracket gene vectors are not aligned")
    if mask.shape != source_mean.shape:
        raise DataContractError("bracket estimation mask is not aligned")
    scales = np.asarray(ell_bar, dtype=float)
    if scales.shape == (10,):
        gene_scale = scales[decile_values - 1]
    elif scales.shape == source_mean.shape:
        gene_scale = scales
    else:
        raise DataContractError("ell_bar must have ten decile values or one value per gene")
    priors = np.asarray(gamma_bar, dtype=float)
    if priors.shape == (10,):
        gene_prior = priors[decile_values - 1]
    elif priors.shape == source_mean.shape:
        gene_prior = priors
    else:
        raise DataContractError("gamma_bar must have ten decile values or one value per gene")
    arrays: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for dataset, states in (("cole", cole_states), ("tintori", tintori_units)):
        arrays[dataset] = {}
        for key, (embryos, values) in states.items():
            ids = np.asarray([str(embryo) for embryo in embryos], dtype=str)
            matrix = np.asarray(values, dtype=float)
            if matrix.ndim != 2 or matrix.shape != (len(ids), n_genes) or len(ids) == 0:
                raise DataContractError(f"bracket {dataset} state {key!r} has the wrong shape")
            arrays[dataset][str(key)] = (ids, matrix)
    for earlier, later, unit in rows:
        if earlier not in arrays["cole"] or later not in arrays["cole"]:
            raise DataContractError(f"bracket row ({earlier!r}, {later!r}) has no Cole state")
        if unit not in arrays["tintori"]:
            raise DataContractError(f"bracket row unit {unit!r} has no Tintori values")
    named = {
        "cole": {state for earlier, later, _ in rows for state in (earlier, later)},
        "tintori": {unit for _, _, unit in rows},
    }
    for dataset, keys in named.items():
        unused = sorted(set(arrays[dataset]) - keys)
        if unused:
            # An unused state's embryos would add deletions that change nothing,
            # inflating the jackknife's n (T-3).
            raise DataContractError(f"bracket {dataset} states that no row names: {unused}")

    def state_means(dataset: str, dropped: str | None) -> dict[str, np.ndarray]:
        means: dict[str, np.ndarray] = {}
        for key, (ids, matrix) in arrays[dataset].items():
            keep = ids != dropped
            if not keep.any():
                raise DataContractError(f"deleting embryo {dropped!r} empties {key!r}")
            means[key] = matrix[keep].mean(axis=0)
        return means

    def offset(cole: dict[str, np.ndarray], tintori: dict[str, np.ndarray]) -> np.ndarray:
        interpolated = np.asarray(
            [
                (1.0 - lambda_24) * cole[earlier] + lambda_24 * cole[later]
                for earlier, later, _ in rows
            ]
        )
        tintori_24 = np.asarray([tintori[unit] for _, _, unit in rows])
        centered = source_mean + np.exp(gene_scale) * (tintori_24 - source_mean)
        return (interpolated - centered).mean(axis=0)

    full = {dataset: state_means(dataset, None) for dataset in arrays}
    raw = offset(full["cole"], full["tintori"])
    variance = np.zeros(n_genes, dtype=float)
    for dataset in ("cole", "tintori"):
        embryos = sorted({str(embryo) for ids, _ in arrays[dataset].values() for embryo in ids})
        deleted_values = []
        for embryo in embryos:
            means = dict(full)
            means[dataset] = state_means(dataset, embryo)
            deleted_values.append(offset(means["cole"], means["tintori"]))
        deleted = np.asarray(deleted_values)
        variance += (
            (len(deleted) - 1)
            / len(deleted)
            * np.sum((deleted - deleted.mean(axis=0)) ** 2, axis=0)
        )
    tau2_br = float(
        max(0.0, np.mean((raw[mask] - gene_prior[mask]) ** 2) - np.mean(variance[mask]))
    )
    gamma_star = _shrink(raw, variance, gene_prior, tau2_br)
    return BracketOffset(raw, variance, gamma_star, tau2_br)


def borrowed_map(
    x_new: np.ndarray,
    m_s: np.ndarray,
    gamma_bar: np.ndarray | float,
    ell_bar: np.ndarray | float,
) -> np.ndarray:
    """Apply the decile-prior borrowed affine map.

    Parameters
    ----------
    x_new : numpy.ndarray
        Source-scale values.
    m_s : numpy.ndarray
        Per-gene source means.
    gamma_bar, ell_bar : numpy.ndarray or float
        Borrowed location and log-scale priors, broadcastable over genes.

    Returns
    -------
    numpy.ndarray
        Borrowed target-scale values.

    Raises
    ------
    DataContractError
        If ``x_new`` and ``m_s`` have incompatible gene dimensions.

    Notes
    -----
    Design ref: phase 0d1 §7 and P25. No target/test anchor enters this map.
    """
    values = np.asarray(x_new, dtype=float)
    mean = np.asarray(m_s, dtype=float)
    if mean.ndim != 1 or values.ndim == 0 or values.shape[-1] != mean.size:
        raise DataContractError("borrowed_map gene dimensions do not match")
    return mean + np.asarray(gamma_bar) + np.exp(np.asarray(ell_bar)) * (values - mean)
