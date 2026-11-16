"""Run the synthetic-testable Phase 1 B-family D7 driver.

Inputs
------
Frozen Phase 0d1-style TSV inputs rooted at the required ``--data-root`` argument.

Outputs
-------
``phase1/phase1_summary.tsv`` under the supplied data root.

Design references
-----------------
Phase 0d1 task spec §§4, 7–12 and implementation charter §§2.1, 2.7.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from lgi.b1 import fit_b1, fit_b1g, predict_b0, predict_b1, predict_b1g
from lgi.endpoint import category, decision_cell, folds, r0_inverse, r_raw, v_weights
from lgi.errors import DataContractError
from lgi.tables import write_tsv


def _input(root: Path, name: str) -> Path:
    """Find one synthetic input at the root or in its standard subdirectory."""
    candidates = (root / name, root / "expr0c2" / name, root / "prereg0d1" / name)
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Synthetic Phase 1 input is absent: {root / name}")


def _read(root: Path, name: str) -> pd.DataFrame:
    """Read one required TSV with literal empty strings."""
    return pd.read_csv(_input(root, name), sep="\t", keep_default_na=False)


def _flag(values: pd.Series) -> pd.Series:
    """Normalize serialized booleans from a TSV."""

    def normalize(value: object) -> bool:
        """Normalize one serialized boolean."""
        return value if isinstance(value, (bool, np.bool_)) else str(value).lower() == "true"

    if isinstance(values, pd.Series):
        return values.map(normalize)
    return normalize(values)


def _pseudobulk_means(
    frame: pd.DataFrame, units: Sequence[str], genes: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Average replicate pseudobulks within each requested unit."""
    required = {"unit_id", "replicate", *genes}
    if not required.issubset(frame.columns):
        raise DataContractError(
            f"Pseudobulk table is missing columns {sorted(required - set(frame.columns))}"
        )
    rows: list[np.ndarray] = []
    counts: list[int] = []
    for unit in units:
        selected = frame.loc[frame["unit_id"].astype(str).eq(str(unit))]
        if selected.empty:
            raise DataContractError(f"Pseudobulk table has no rows for anchor {unit!r}")
        rows.append(selected[list(genes)].to_numpy(float).mean(axis=0))
        counts.append(int(selected["replicate"].nunique()))
    return np.asarray(rows), np.asarray(counts, dtype=float)


def _fit_method(
    method: str,
    x_train: np.ndarray,
    z_train: np.ndarray,
    x_test: np.ndarray,
    groups_train: np.ndarray,
    groups_test: np.ndarray,
    estimation_mask: np.ndarray,
    sigma_s: np.ndarray,
    sigma_t: np.ndarray,
    n_s: np.ndarray,
    n_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one B-family method and predict its held-out rows."""
    if method == "B0":
        return predict_b0(x_test), np.ones(x_test.shape[1])
    if method == "B1":
        fit = fit_b1(x_train, z_train, estimation_mask, sigma_s, sigma_t, n_s, n_t)
        return predict_b1(fit, x_test), np.exp(2.0 * fit.ell_star)
    fit = fit_b1g(
        x_train,
        z_train,
        groups_train,
        estimation_mask,
        sigma_s,
        sigma_t,
        n_s,
        n_t,
    )
    return predict_b1g(fit, x_test, groups_test), np.exp(2.0 * fit.b1.ell_star)


def run(data_root: Path) -> Path:
    """Run the B0/B1/B1g LOAO path on one supplied synthetic data root.

    Parameters
    ----------
    data_root : pathlib.Path
        Required root of the synthetic frozen-input directory.

    Returns
    -------
    pathlib.Path
        Written Phase 1 summary table.

    Raises
    ------
    DataContractError
        If a required input is malformed or a fit cannot be formed.

    Notes
    -----
    Design ref: phase 0d1 §§4.2, 4.3, 4.5, 5.1, and 12. The driver has no default data
    root, so the 0d1 implementation cannot accidentally run on the real data.
    """
    anchors = _read(data_root, "anchor_sets.tsv")
    groups = _read(data_root, "gene_groups.tsv")
    ceiling = _read(data_root, "noise_ceiling.tsv")
    r0 = _read(data_root, "r0.tsv")
    availability = _read(data_root, "availability.tsv")
    output_rows: list[dict[str, object]] = []
    for segment, flag, source_name, target_name, anchor_set, source_dataset, target_dataset in (
        (
            "cl",
            "in_cl_candidate",
            "pseudobulk_cl_cole.tsv",
            "pseudobulk_cl_large.tsv",
            "candidate",
            "cole",
            "large",
        ),
        (
            "tc",
            "in_tc_primary",
            "pseudobulk_tc_tintori.tsv",
            "pseudobulk_tc_cole.tsv",
            "primary",
            "tintori",
            "cole",
        ),
    ):
        anchor_rows = anchors.loc[
            (anchors["segment"].astype(str) == segment) & _flag(anchors[flag])
        ].copy()
        if anchor_rows.empty:
            continue
        units = anchor_rows["unit_id"].astype(str).tolist()
        genes = [
            str(value)
            for value in groups.loc[groups[f"in_{segment}"].map(_flag), "wbgene"]
            if str(value) in _read(data_root, source_name).columns
            and str(value) in _read(data_root, target_name).columns
        ]
        if not genes:
            raise DataContractError(f"No common expressed genes for segment {segment!r}")
        source = _read(data_root, source_name)
        target = _read(data_root, target_name)
        x, n_s_all = _pseudobulk_means(source, units, genes)
        z, n_t_all = _pseudobulk_means(target, units, genes)
        sigma_s = (
            ceiling.loc[
                (ceiling["segment"].astype(str) == segment)
                & (ceiling["dataset"].astype(str) == source_dataset)
                & (ceiling["anchor_set"].astype(str) == anchor_set)
                & ceiling["wbgene"].astype(str).isin(genes)
            ]
            .set_index("wbgene")
            .reindex(genes)["sigma"]
            .to_numpy(float)
        )
        sigma_t = (
            ceiling.loc[
                (ceiling["segment"].astype(str) == segment)
                & (ceiling["dataset"].astype(str) == target_dataset)
                & (ceiling["anchor_set"].astype(str) == anchor_set)
                & ceiling["wbgene"].astype(str).isin(genes)
            ]
            .set_index("wbgene")
            .reindex(genes)["sigma"]
            .to_numpy(float)
        )
        if not np.isfinite(sigma_s).all() or not np.isfinite(sigma_t).all():
            raise DataContractError(f"Frozen sigma is incomplete for segment {segment!r}")
        estimation_mask = (
            groups.set_index("wbgene")
            .reindex(genes)[f"group_{segment}"]
            .astype(str)
            .eq("estimation")
            .to_numpy()
        )
        anchor_rows["clade"] = anchor_rows.get(
            "clade", pd.Series(["AB"] * len(anchor_rows))
        ).astype(str)
        anchor_rows["stage"] = anchor_rows["stage_a"].astype(str)
        anchor_rows["batch"] = "batch"
        for scheme in ("LOAO",):
            for fold in folds(scheme, anchor_rows, segment=segment):
                train_index = [units.index(unit) for unit in fold.train]
                test_index = [units.index(unit) for unit in fold.test]
                groups_train = np.array(["AB"] * len(train_index))
                groups_test = np.array(["AB"] * len(test_index))
                for method in ("B0", "B1", "B1g"):
                    prediction, beta = _fit_method(
                        method,
                        x[train_index],
                        z[train_index],
                        x[test_index],
                        groups_train,
                        groups_test,
                        estimation_mask,
                        sigma_s,
                        sigma_t,
                        n_s_all[train_index],
                        n_t_all[train_index],
                    )
                    errors = z[test_index] - prediction
                    variance = v_weights(
                        sigma_t,
                        sigma_s,
                        n_t_all[test_index][:, None],
                        n_s_all[test_index][:, None],
                        beta,
                    )
                    ratio = r_raw(errors, variance)
                    if method == "B0":
                        r_tilde = ratio
                        inverse_reason = ""
                        available = False
                    else:
                        full_fit = fit_b1(x, z, estimation_mask, sigma_s, sigma_t, n_s_all, n_t_all)
                        inverse = r0_inverse(
                            r0,
                            method,
                            segment,
                            scheme,
                            (full_fit.tau, full_fit.kappa, full_fit.ell_bar),
                        )
                        p_star, r0_value, out_of_range, _ = inverse
                        if p_star is None:
                            r_tilde = np.nan
                            inverse_reason = "no_lattice_point"
                            available = False
                        elif out_of_range:
                            r_tilde = np.nan
                            inverse_reason = "out_of_range"
                            available = False
                        else:
                            r_tilde = ratio / r0_value
                            cell = decision_cell(p_star, availability)
                            available = cell.sufficient
                            inverse_reason = ""
                    interval_lo = r_tilde
                    interval_hi = r_tilde
                    if np.isfinite(r_tilde):
                        result = category(interval_lo, interval_hi, available)
                    else:
                        result = "held_for_author"
                    output_rows.append(
                        {
                            "segment": segment,
                            "scheme": scheme,
                            "fold": fold.label,
                            "method": method,
                            "r_tilde": r_tilde,
                            "lo": interval_lo,
                            "hi": interval_hi,
                            "category": result,
                            "reason": inverse_reason,
                            "n_genes": len(genes),
                        }
                    )
    destination = data_root / "phase1" / "phase1_summary.tsv"
    write_tsv(pd.DataFrame(output_rows), destination)
    return destination


def main() -> int:
    """Parse the required synthetic data root and run the driver."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    args = parser.parse_args()
    run(args.data_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
