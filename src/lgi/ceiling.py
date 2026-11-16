"""Compute within-dataset noise ceilings, bias bounds, V4, and late-gene flags.

Inputs
------
One dataset's replicate arrays, label partitions, member means, batch cell arrays, and
segment-specific expression matrices.

Outputs
-------
Ceiling statistics, Large-mixture bias diagnostics, V4 residual statistics, and nullable
Tintori–Cole anchor flags.

Design references
-----------------
Design v0.5 §§3.4 and 3A.6, O1b amendment §§2.5–2.6, and phase 0c2 §§5–8 and T3–T6.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from lgi.errors import DataContractError
from lgi.labels import parse_label_set

BIAS_W_HALF_WIDTH = 0.5
BIAS_C = 0.25
V4_MIN_CELLS = 10
V4_R_MAX = 2.0
_STAGE_ORDER = ("1", "2", "4", "8", "15", "28", "51", "102")


def _window_arrays(
    replicates_by_window: Mapping[object, np.ndarray] | Sequence[np.ndarray],
) -> list[np.ndarray]:
    """Validate and return the input window arrays in deterministic order."""
    arrays = (
        list(replicates_by_window.values())
        if isinstance(replicates_by_window, Mapping)
        else list(replicates_by_window)
    )
    if not arrays:
        raise DataContractError("noise_ceiling needs at least one replicate window")
    result: list[np.ndarray] = []
    n_genes: int | None = None
    for array in arrays:
        values = np.asarray(array, dtype=float)
        if values.ndim != 2:
            raise DataContractError("Each replicate window must be a two-dimensional array")
        if n_genes is None:
            n_genes = values.shape[1]
        if values.shape[1] != n_genes:
            raise DataContractError("Replicate windows have different gene counts")
        if not np.isfinite(values).all():
            raise DataContractError("Replicate windows must contain finite values")
        result.append(values)
    return result


def _variance_terms(values: np.ndarray) -> np.ndarray:
    """Return the sum of unbiased window variance terms for one window."""
    n_replicates = values.shape[0]
    return n_replicates * np.var(values, axis=0, ddof=1)


def noise_ceiling(
    replicates_by_window: Mapping[object, np.ndarray] | Sequence[np.ndarray],
    on_threshold: float | None = None,
) -> tuple[np.ndarray, int, int, np.ndarray, np.ndarray, np.ndarray]:
    """Compute one dataset's replicate noise ceiling, optionally on expressed windows.

    Parameters
    ----------
    replicates_by_window : mapping or sequence of numpy.ndarray
        One ``n_replicates × n_genes`` array per window, all from one dataset.
    on_threshold : float, optional
        If supplied, compute the per-gene on mask from each window's own replicate mean
        and calculate ``sigma_on`` from windows meeting the threshold.

    Returns
    -------
    tuple
        ``(sigma, n_windows, n_replicates, sigma_on, n_windows_on, n_replicates_on)``;
        the first and fourth entries are per-gene arrays, and the count arrays are integer
        per-gene arrays.

    Raises
    ------
    DataContractError
        If no window has at least two replicates or the input arrays are incompatible.

    Notes
    -----
    Design ref: phase 0c2 §5, r2.1 §10, R6–R8, and E7/N14. One-replicate windows are
    skipped. The factor ``(n - 1) / n`` is implemented equivalently as ``n`` times the
    sample variance, and the on mask always comes from this dataset's own replicates.
    """
    arrays = _window_arrays(replicates_by_window)
    entering = [array for array in arrays if array.shape[0] >= 2]
    if not entering:
        raise DataContractError("noise_ceiling needs a window with at least two replicates")
    n_genes = entering[0].shape[1]
    total_terms = np.zeros(n_genes, dtype=float)
    n_replicates = 0
    for values in entering:
        total_terms += _variance_terms(values)
        n_replicates += values.shape[0]
    sigma = np.sqrt(total_terms / n_replicates)
    if on_threshold is None:
        return (
            sigma,
            len(entering),
            n_replicates,
            np.full(n_genes, np.nan, dtype=float),
            np.zeros(n_genes, dtype=np.int64),
            np.zeros(n_genes, dtype=np.int64),
        )
    on_terms = np.zeros(n_genes, dtype=float)
    n_windows_on = np.zeros(n_genes, dtype=np.int64)
    n_replicates_on = np.zeros(n_genes, dtype=np.int64)
    for values in entering:
        mask = values.mean(axis=0) >= float(on_threshold)
        if not mask.any():
            continue
        terms = _variance_terms(values)
        on_terms[mask] += terms[mask]
        n_windows_on[mask] += 1
        n_replicates_on[mask] += values.shape[0]
    sigma_on = np.full(n_genes, np.nan, dtype=float)
    valid = n_replicates_on > 0
    sigma_on[valid] = np.sqrt(on_terms[valid] / n_replicates_on[valid])
    return sigma, len(entering), n_replicates, sigma_on, n_windows_on, n_replicates_on


def _normalize_label_sets(values: Iterable[object] | object) -> frozenset[frozenset[str]]:
    """Normalize serialized or set-like label sets to a set of frozensets."""
    if isinstance(values, str):
        iterable: Iterable[object] = [values]
    else:
        iterable = values if isinstance(values, Iterable) else [values]
    normalized: set[frozenset[str]] = set()
    for value in iterable:
        if isinstance(value, frozenset):
            parsed = value
        elif isinstance(value, set):
            parsed = frozenset(str(item) for item in value)
        else:
            parsed = parse_label_set(str(value))
        if parsed:
            normalized.add(parsed)
    return frozenset(normalized)


def same_partition(
    cole_label_sets: Iterable[object] | object, large_label_sets: Iterable[object] | object
) -> bool:
    """Compare the distinct Cole and eligible Large label-set partitions.

    Parameters
    ----------
    cole_label_sets, large_label_sets : iterable or object
        Distinct or repeated serialized label sets, or set-like cell labels.

    Returns
    -------
    bool
        ``True`` when the two distinct partitions are exactly equal.

    Raises
    ------
    None

    Notes
    -----
    Design ref: phase 0c2 §4.1, R4, E20, and E25. The comparison is of label sets, not
    of their unions, and therefore detects different mixtures of the same cells.
    """
    return _normalize_label_sets(cole_label_sets) == _normalize_label_sets(large_label_sets)


def bias_bound(member_means: np.ndarray, h: float) -> np.ndarray:
    """Compute the exact box maximum of equal-weight mixture bias.

    Parameters
    ----------
    member_means : numpy.ndarray
        Array of shape ``(k, n_genes)`` containing one member mean per row.
    h : float
        Half-width of the relative member-weight box.

    Returns
    -------
    numpy.ndarray
        Per-gene maximum absolute bias against the equal-weight mean.

    Raises
    ------
    DataContractError
        If the array is not two-dimensional, has no members, or contains non-finite data.

    Notes
    -----
    Design ref: phase 0c2 §6 and E8. The largest floor(k/2) member means receive +h/k
    and the smallest receive -h/k; no pair-only special case is used.
    """
    values = np.asarray(member_means, dtype=float)
    if values.ndim != 2 or values.shape[0] == 0:
        raise DataContractError("member_means must have shape (k, n_genes) with k >= 1")
    if not np.isfinite(values).all():
        raise DataContractError("member_means must be finite")
    k = values.shape[0]
    half = k // 2
    if half == 0:
        return np.zeros(values.shape[1], dtype=float)
    ordered = np.sort(values, axis=0)
    return (float(h) / k) * (ordered[-half:].sum(axis=0) - ordered[:half].sum(axis=0))


def bias_bound_mixture(
    label_sets: Sequence[np.ndarray], shares: Sequence[float], h: float
) -> np.ndarray:
    """Compute a share-weighted sum of bias bounds for multiple label sets.

    Parameters
    ----------
    label_sets : sequence of numpy.ndarray
        One ``(k, n_genes)`` member-mean array per observed label set.
    shares : sequence of float
        Observation shares for the corresponding label sets; they must sum to one.
    h : float
        Relative member-weight half-width passed to :func:`bias_bound`.

    Returns
    -------
    numpy.ndarray
        Per-gene triangle-inequality upper bound for the mixture.

    Raises
    ------
    DataContractError
        If shares and arrays differ in length, shares are invalid, or gene counts differ.

    Notes
    -----
    Design ref: phase 0c2 §6 and E8/N19. Singleton label sets contribute zero, and
    several multi-member sets are summed by their observation shares.
    """
    if len(label_sets) != len(shares) or not label_sets:
        raise DataContractError("bias_bound_mixture needs matching non-empty label sets and shares")
    weights = np.asarray(shares, dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any() or not np.isclose(weights.sum(), 1.0):
        raise DataContractError("bias_bound_mixture shares must be non-negative and sum to one")
    result: np.ndarray | None = None
    for weight, values in zip(weights, label_sets, strict=True):
        bound = bias_bound(values, h)
        result = float(weight) * bound if result is None else result + float(weight) * bound
    assert result is not None
    return result


def separating_stage(
    members: Collection[str],
    cole_obs: pd.DataFrame,
    window_stage: str,
    candidate_stages: Collection[str],
) -> str:
    """Choose the nearest Cole stage that has a one-member label for every member.

    Parameters
    ----------
    members : collection of str
        Atomic members of one Large multi-member label set.
    cole_obs : pandas.DataFrame
        All QC-passing Cole observations, with ``label_set`` and ``stage_nominal``.
    window_stage : str
        Cole stage of the pending unit-window.
    candidate_stages : collection of str
        Cole stages permitted by the 0c1 window row.

    Returns
    -------
    str
        The qualifying stage nearest in the frozen stage order; ties choose earlier.

    Raises
    ------
    DataContractError
        If no stage has singleton labels for every member or the stage is invalid.

    Notes
    -----
    Design ref: phase 0c2 §6 and E9/E16. Multi-member labels never count as separators,
    and the lookup uses all Cole embryos at the permitted stages.
    """
    stage = str(window_stage)
    if stage not in _STAGE_ORDER:
        raise DataContractError(f"Unknown Cole stage for separating_stage: {window_stage!r}")
    required_members = {str(value) for value in members}
    if not required_members:
        raise DataContractError("separating_stage needs at least one member")
    permitted = {str(value) for value in candidate_stages}
    unknown = sorted(permitted - set(_STAGE_ORDER))
    if unknown:
        raise DataContractError(f"Unknown candidate Cole stages: {unknown}")
    qualified: list[str] = []
    for candidate in _STAGE_ORDER:
        if candidate not in permitted:
            continue
        selected = cole_obs.loc[cole_obs["stage_nominal"].astype(str).eq(candidate)]
        singletons = {
            next(iter(parse_label_set(str(value))))
            for value in selected["label_set"]
            if len(parse_label_set(str(value))) == 1
        }
        if required_members.issubset(singletons):
            qualified.append(candidate)
    if not qualified:
        raise DataContractError(
            f"Cole has no separating stage for members {sorted(required_members)}"
        )
    target = _STAGE_ORDER.index(stage)
    return min(
        qualified,
        key=lambda candidate: (
            abs(_STAGE_ORDER.index(candidate) - target),
            _STAGE_ORDER.index(candidate),
        ),
    )


def bias_rule(
    bound: np.ndarray,
    sigma_large: np.ndarray,
    estimation_mask: Sequence[bool],
    c: float = BIAS_C,
) -> dict[str, object]:
    """Apply the RMS bias-to-Large-ceiling rule on estimation genes only.

    Parameters
    ----------
    bound : numpy.ndarray
        Precomputed per-gene bias bound from the separating Cole member means.
    sigma_large : numpy.ndarray
        All-window Large candidate-ceiling sigma per gene.
    estimation_mask : sequence of bool
        Mask selecting estimation genes; evaluation genes are excluded.
    c : float, default=BIAS_C
        Inclusive RMS ratio threshold.

    Returns
    -------
    dict[str, object]
        Bound, ratio, RMS values, p90 ratio, zero-sigma exclusion count, and pass flag.

    Raises
    ------
    DataContractError
        If arrays are incompatible or no estimation gene has positive ceiling sigma.

    Notes
    -----
    Design ref: phase 0c2 §6 and E10. The candidate Large ceiling is supplied by the
    caller and is never recomputed after this verdict; ratios with sigma zero are NaN.
    """
    bound = np.asarray(bound, dtype=float)
    ceiling = np.asarray(sigma_large, dtype=float)
    mask = np.asarray(estimation_mask, dtype=bool)
    if (
        bound.ndim != 1
        or ceiling.ndim != 1
        or len(bound) != len(ceiling)
        or len(mask) != len(ceiling)
    ):
        raise DataContractError("bias_rule arrays have incompatible shapes")
    selected = mask.copy()
    excluded_zero = int(np.count_nonzero(selected & (ceiling == 0)))
    valid = selected & np.isfinite(ceiling) & (ceiling > 0)
    if not valid.any():
        raise DataContractError("bias_rule has no estimation gene with positive sigma")
    ratio = np.full(len(ceiling), np.nan, dtype=float)
    ratio[valid] = bound[valid] / ceiling[valid]
    rms_bound = float(np.sqrt(np.mean(bound[valid] ** 2)))
    rms_ceiling = float(np.sqrt(np.mean(ceiling[valid] ** 2)))
    rho = rms_bound / rms_ceiling
    return {
        "bound": bound,
        "ratio": ratio,
        "rms_bound": rms_bound,
        "rms_ceiling": rms_ceiling,
        "rho": rho,
        "p90_gene_ratio": float(np.quantile(ratio[valid], 0.9)),
        "n_genes_excluded_zero_sigma": excluded_zero,
        "pass": bool(rho <= c),
    }


def _r_value(numerator: float, denominator: float) -> float:
    """Return a diagnostic ratio or NaN for an empty diagnostic slice."""
    return float(numerator / denominator) if denominator > 0 else np.nan


def v4_statistic(
    values_by_identity: Mapping[str, Mapping[str, np.ndarray]],
    gene_deciles: Sequence[int] | None = None,
) -> dict[str, object]:
    """Compute V4's conditional batch residual statistic within Large.

    Parameters
    ----------
    values_by_identity : mapping
        ``identity -> batch -> (n_cells, n_genes)`` log1p CP10k arrays, all from Large.
    gene_deciles : sequence of int, optional
        Large ``cl`` deciles aligned to the gene columns for diagnostic R by decile.

    Returns
    -------
    dict[str, object]
        Overall ``R`` and pass flag, counts, and diagnostic ``R_by_batch``,
        ``R_by_identity``, and ``R_by_decile`` mappings.

    Raises
    ------
    DataContractError
        If arrays are incompatible or the overall expected-error denominator is zero.

    Notes
    -----
    Design ref: phase 0c2 §7 and E11. Only one-member lineage identities are supplied by
    the caller; batches with fewer than ``V4_MIN_CELLS`` cells for an identity are omitted,
    and the overall pass rule uses only the overall R.
    """
    if not values_by_identity:
        raise DataContractError("v4_statistic needs at least one identity")
    n_genes: int | None = None
    numerator = 0.0
    denominator = 0.0
    batch_totals: dict[str, list[float]] = {}
    identity_totals: dict[str, list[float]] = {}
    decile_totals: dict[int, list[float]] = {}
    identities = 0
    pairs: set[tuple[str, str]] = set()
    for identity, batches in sorted(values_by_identity.items()):
        entering = {
            str(batch): np.asarray(values, dtype=float)
            for batch, values in batches.items()
            if np.asarray(values).ndim == 2 and len(values) >= V4_MIN_CELLS
        }
        if len(entering) < 2:
            continue
        arrays = list(entering.values())
        current_genes = arrays[0].shape[1]
        if n_genes is None:
            n_genes = current_genes
        if current_genes != n_genes or any(array.shape[1] != n_genes for array in arrays):
            raise DataContractError("V4 identity arrays have different gene counts")
        if not all(np.isfinite(array).all() for array in arrays):
            raise DataContractError("V4 arrays must contain finite values")
        identities += 1
        n_batches = len(entering)
        means = {batch: array.mean(axis=0) for batch, array in entering.items()}
        variances = {
            batch: np.var(array, axis=0, ddof=1) / len(array) for batch, array in entering.items()
        }
        for batch, _array in entering.items():
            other = [name for name in entering if name != batch]
            residual = means[batch] - np.mean([means[name] for name in other], axis=0)
            expected = (
                variances[batch]
                + np.sum([variances[name] for name in other], axis=0) / (n_batches - 1) ** 2
            )
            observed_sum = float(np.sum(residual**2))
            expected_sum = float(np.sum(expected))
            numerator += observed_sum
            denominator += expected_sum
            batch_totals.setdefault(batch, [0.0, 0.0])
            batch_totals[batch][0] += observed_sum
            batch_totals[batch][1] += expected_sum
            identity_totals.setdefault(str(identity), [0.0, 0.0])
            identity_totals[str(identity)][0] += observed_sum
            identity_totals[str(identity)][1] += expected_sum
            pairs.add((str(identity), batch))
            if gene_deciles is not None:
                deciles = np.asarray(gene_deciles, dtype=int)
                if len(deciles) != n_genes:
                    raise DataContractError("V4 gene_deciles has the wrong length")
                for decile in sorted(set(deciles.tolist())):
                    selected = deciles == decile
                    decile_totals.setdefault(int(decile), [0.0, 0.0])
                    decile_totals[int(decile)][0] += float(np.sum(residual[selected] ** 2))
                    decile_totals[int(decile)][1] += float(np.sum(expected[selected]))
    if denominator <= 0:
        raise DataContractError("v4_statistic has zero total expected error E0")
    return {
        "R": numerator / denominator,
        "pass": bool(numerator / denominator <= V4_R_MAX),
        "n_identities": identities,
        "n_pairs": len(pairs),
        "n_batches": len({batch for _, batch in pairs}),
        "n_genes": int(n_genes or 0),
        "R_by_batch": {
            key: _r_value(values[0], values[1]) for key, values in sorted(batch_totals.items())
        },
        "R_by_identity": {
            key: _r_value(values[0], values[1]) for key, values in sorted(identity_totals.items())
        },
        "R_by_decile": {
            key: _r_value(values[0], values[1]) for key, values in sorted(decile_totals.items())
        },
    }


def _row_max(frame: pd.DataFrame, index: Sequence[str]) -> np.ndarray:
    """Return finite row maxima, using negative infinity for an empty window set."""
    if frame.empty:
        return np.full(len(index), -np.inf, dtype=float)
    values = frame.reindex(index).to_numpy(dtype=float)
    return np.where(np.isfinite(values).any(axis=1), np.nanmax(values, axis=1), -np.inf)


def no_primary_anchor(
    primary_tintori: pd.DataFrame,
    primary_cole: pd.DataFrame,
    tc_universe: Collection[str],
    threshold: float = 0.5,
) -> pd.Series:
    """Flag every gene without a Tintori–Cole primary expression anchor.

    Parameters
    ----------
    primary_tintori, primary_cole : pandas.DataFrame
        Primary-window means indexed by WBGene, one column per window.
    tc_universe : collection of str
        Tintori–Cole universe; genes outside it are always flagged.
    threshold : float, default=0.5
        Expression threshold used to define primary silence.

    Returns
    -------
    pandas.Series
        Nullable boolean series over the union of the input indexes.

    Raises
    ------
    DataContractError
        If either input has duplicate WBGene indexes.

    Notes
    -----
    Design ref: phase 0c2 §8, R12, E12, and E23. A gene is primary-silent only when both
    datasets' largest primary-window means are below the threshold.
    """
    index = sorted(set(primary_tintori.index.astype(str)) | set(primary_cole.index.astype(str)))
    duplicate_tintori = primary_tintori.index.astype(str).duplicated().any()
    duplicate_cole = primary_cole.index.astype(str).duplicated().any()
    if duplicate_tintori or duplicate_cole:
        raise DataContractError("Primary means have duplicate WBGene indexes")
    max_tintori = _row_max(primary_tintori, index)
    max_cole = _row_max(primary_cole, index)
    universe = {str(value) for value in tc_universe}
    values = [
        True if gene not in universe else bool(a < threshold and b < threshold)
        for gene, a, b in zip(index, max_tintori, max_cole, strict=True)
    ]
    return pd.Series(values, index=index, dtype="boolean")


def late_genes(
    primary_tintori: pd.DataFrame,
    primary_cole: pd.DataFrame,
    bracket_tintori: pd.DataFrame,
    bracket_cole: pd.DataFrame,
    tc_universe: Collection[str],
    threshold: float = 0.5,
) -> pd.Series:
    """Flag primary-silent genes expressed in a Tintori–Cole bracket window.

    Parameters
    ----------
    primary_tintori, primary_cole, bracket_tintori, bracket_cole : pandas.DataFrame
        Window-mean frames indexed by WBGene.
    tc_universe : collection of str
        Tintori–Cole universe; genes outside it receive an empty flag.
    threshold : float, default=0.5
        Expression threshold used for primary silence and bracket expression.

    Returns
    -------
    pandas.Series
        Nullable boolean series over the union of all input indexes.

    Raises
    ------
    DataContractError
        If any input has duplicate WBGene indexes.

    Notes
    -----
    Design ref: phase 0c2 §8, E12, and R12. Late is defined only inside the tc universe,
    and a primary-expressed gene is not late even if a bracket window is also on.
    """
    frames = (primary_tintori, primary_cole, bracket_tintori, bracket_cole)
    if any(frame.index.astype(str).duplicated().any() for frame in frames):
        raise DataContractError("Gene mean frames have duplicate WBGene indexes")
    index = sorted({str(value) for frame in frames for value in frame.index})
    primary_a = _row_max(primary_tintori, index)
    primary_b = _row_max(primary_cole, index)
    bracket_a = _row_max(bracket_tintori, index)
    bracket_b = _row_max(bracket_cole, index)
    universe = {str(value) for value in tc_universe}
    values: list[bool | pd._libs.missing.NAType] = []
    for gene, p_a, p_b, b_a, b_b in zip(
        index, primary_a, primary_b, bracket_a, bracket_b, strict=True
    ):
        if gene not in universe:
            values.append(pd.NA)
        else:
            values.append(
                bool(p_a < threshold and p_b < threshold and (b_a >= threshold or b_b >= threshold))
            )
    return pd.Series(values, index=index, dtype="boolean")
