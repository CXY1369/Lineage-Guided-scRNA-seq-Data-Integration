"""Compute the r16 correction-independent marker screen."""

from __future__ import annotations

import json
import os
import re
import stat
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t

from lgi import endpoint
from lgi.anchors import stage_sort_key
from lgi.errors import ChecksumError, DataContractError
from lgi.labels import parse_label_set
from lgi.paths import DERIVED_DIR
from lgi.provenance import _record_path, sha256_file

DATASETS = {"cl": ("cole", "large"), "tc": ("tintori", "cole")}
PINS_PATH = f"{DERIVED_DIR.name}/marker0d_pins.tsv"
_EXPR_DIR = f"{DERIVED_DIR.name}/expr0c2"
_ANCHORS = f"{_EXPR_DIR}/anchor_sets.tsv"
_REPLICATES = f"{_EXPR_DIR}/replicates.tsv"
_GROUPS = f"{_EXPR_DIR}/gene_groups.tsv"
_NOISE = f"{_EXPR_DIR}/noise_ceiling.tsv"
_ONTOLOGY = f"{DERIVED_DIR.name}/ontology/sulston_cells.tsv"
_CENSUS = {
    "cl": f"{DERIVED_DIR.name}/census0c1/unitwin_cole_large.tsv",
    "tc": f"{DERIVED_DIR.name}/census0c1/unitwin_tintori_cole.tsv",
}
_PSEUDOBULKS = {
    (segment, dataset): f"{_EXPR_DIR}/pseudobulk_{segment}_{dataset}.tsv"
    for segment, datasets in DATASETS.items()
    for dataset in datasets
}
_PB_KEYS = ("unit_id", "stage_a", "stage_b", "replicate")
_SIGMA_KEYS = ("segment", "dataset", "anchor_set", "wbgene")
_VALUE_KEYS = dict.fromkeys(_PSEUDOBULKS.values(), _PB_KEYS) | {_NOISE: _SIGMA_KEYS}
_GENE_COLUMNS = ("wbgene", "public_name", "group_tc", "group_cl", "eval_reason")
_INPUT_KEY_COLUMNS = {
    _ANCHORS: None,
    _REPLICATES: None,
    _GROUPS: _GENE_COLUMNS,
    _ONTOLOGY: ("name", "parent"),
    _CENSUS["cl"]: ("unit_id", "cells"),
    _CENSUS["tc"]: ("unit_id", "cells"),
    **_VALUE_KEYS,
}
INPUT_FILES = tuple(_INPUT_KEY_COLUMNS)
_ANCHOR_SET_FLAG = {"cl": "in_cl_with_sensitivity", "tc": "in_tc_primary"}
_SIGMA_SET = {"cl": "with_sensitivity", "tc": "primary"}
_D90_CL = {
    "WBGene00000561": "cnd-1",
    "WBGene00000857": "cwn-1",
    "WBGene00007776": "dmd-4",
    "WBGene00012436": "flh-3",
    "WBGene00001974": "hmg-4",
    "WBGene00002990": "lin-1",
    "WBGene00004862": "sma-9",
    "WBGene00009743": "sptf-1",
    "WBGene00006543": "tbx-2",
    "WBGene00006775": "unc-39",
}
_D90_TC = {gene: _D90_CL[gene] for gene in ("WBGene00012436", "WBGene00001974", "WBGene00004862")}
_D90 = {"cl": _D90_CL, "tc": _D90_TC}


@dataclass(frozen=True)
class Stage:
    """An assessed stage with aligned replicate, gene, and lineage metadata."""

    segment: str
    stage_a: str
    windows: tuple[str, ...]
    metadata: dict[str, dict]
    sisters: dict[str, frozenset[str]]
    replicates: tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]
    values: tuple[dict[str, np.ndarray], dict[str, np.ndarray]]
    sigma: tuple[np.ndarray, np.ndarray]
    genes: tuple[str, ...]
    names: dict[str, str]


@dataclass(frozen=True)
class _Snapshot:
    path: Path
    payload: bytes
    digest: str
    columns: tuple[str, ...]


@dataclass(frozen=True)
class _ValueRead:
    keys: tuple[str, ...]
    columns: tuple[str, ...]
    expected: frozenset[tuple[str, ...]]
    skiprows: tuple[int, ...]


@dataclass(frozen=True)
class _StageKeys:
    metadata: dict[str, dict]
    sisters: dict[str, frozenset[str]]
    replicates: tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]


def _is_digest(digest):
    return isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest) is not None


def _check_digest(path, expected, actual):
    if actual != expected:
        raise ChecksumError(f"{path}: SHA-256 mismatch: expected {expected}, actual {actual}")


def _parse(path, payload, **kwargs):
    try:
        return pd.read_csv(
            BytesIO(payload),
            sep="\t",
            engine="c",
            skip_blank_lines=False,
            keep_default_na=False,
            **kwargs,
        )
    except ValueError as exc:
        raise DataContractError(f"{path}: {exc}") from exc


def _raw_header(path, payload):
    header = _parse(path, payload, dtype=str, header=None, nrows=1)
    columns = tuple(header.iloc[0])
    repeated = [name for name, count in Counter(columns).items() if count > 1]
    if repeated:
        raise DataContractError(f"{path}: duplicate header fields {repeated!r}")
    return columns


def _require_columns(path, columns, required):
    missing = sorted(set(required) - set(columns))
    if missing:
        raise DataContractError(f"{path}: missing columns {missing!r}")


def _unique_keys(path, rows):
    counts = Counter(rows)
    for key, count in counts.items():
        if count > 1:
            raise DataContractError(f"{path}: duplicate key {key!r}")
    return frozenset(counts)


def marker_genes(gene_groups, segment, *, path=_GROUPS):
    """Return the segment's estimation-gene IDs after the fixed D90 exclusion."""
    estimation = gene_groups.loc[gene_groups[f"group_{segment}"].eq("estimation")]
    ids = frozenset(estimation["wbgene"])
    excluded = frozenset(_D90[segment])
    missing = sorted(excluded - ids)
    if missing:
        raise DataContractError(f"{path}: D90 IDs missing from group_{segment}: {missing!r}")
    return tuple(sorted(ids - excluded))


def sister_sets(windows, parents):
    """Map same-stage windows to others sharing at least one nonempty parent."""
    parent_sets = {
        unit: {parents[cell] for cell in cells if parents[cell]} for unit, cells in windows.items()
    }
    return {
        unit: frozenset(
            other
            for other, other_parents in parent_sets.items()
            if other != unit and own_parents & other_parents
        )
        for unit, own_parents in parent_sets.items()
    }


def _assessed_anchors(frame, path):
    status_by_segment = {"cl": {"primary", "sensitivity_only"}, "tc": {"primary"}}
    required = (
        "segment",
        *_PB_KEYS[:3],
        "same_partition",
        "status_0c2",
        *_ANCHOR_SET_FLAG.values(),
    )
    _require_columns(path, frame.columns, required)
    windows = {}
    for segment, flag in _ANCHOR_SET_FLAG.items():
        chosen = frame.loc[
            frame["segment"].eq(segment)
            & frame[flag].eq("true")
            & frame["status_0c2"].isin(status_by_segment[segment])
        ]
        keys = _unique_keys(path, chosen[list(_PB_KEYS[:3])].itertuples(index=False, name=None))
        windows[segment] = keys
    return windows


def expected_keys(assessed, replicates, genes, *, path=_REPLICATES):
    """Build the unique pseudobulk and σ rosters from the assessed anchor metadata."""
    _require_columns(path, replicates.columns, ("segment", "dataset", *_PB_KEYS))
    selected = {relative: [] for relative in _PSEUDOBULKS.values()}
    for segment, dataset, unit, stage_a, stage_b, rep in replicates[
        ["segment", "dataset", *_PB_KEYS]
    ].itertuples(index=False, name=None):
        pair = (segment, dataset)
        key = (unit, stage_a, stage_b)
        if pair in _PSEUDOBULKS and key in assessed[segment]:
            selected[_PSEUDOBULKS[pair]].append((*key, rep))
    expected = {}
    for (segment, dataset), relative in _PSEUDOBULKS.items():
        keys = _unique_keys(path, selected[relative])
        count = Counter(key[:3] for key in keys)
        for key in sorted(assessed[segment]):
            if count[key] < 2:
                raise DataContractError(
                    f"{path}: {segment}/{dataset} {key!r} has {count[key]} replicates"
                )
        expected[relative] = keys
    expected[_NOISE] = frozenset(
        (segment, dataset, _SIGMA_SET[segment], gene)
        for segment, datasets in DATASETS.items()
        for dataset in datasets
        for gene in genes[segment]
    )
    return expected


def _stage_keys(frames, expected, assessed, data_root):
    ontology = frames[_ONTOLOGY]
    _unique_keys(data_root / _ONTOLOGY, ((name,) for name in ontology["name"]))
    parents = dict(zip(ontology["name"], ontology["parent"], strict=True))
    stages = {}
    for segment, datasets in DATASETS.items():
        census_path = _CENSUS[segment]
        cells_by_unit = {}
        for unit, cells in frames[census_path].itertuples(index=False, name=None):
            if unit in cells_by_unit and cells_by_unit[unit] != cells:
                raise DataContractError(
                    f"{data_root / census_path}: conflicting cells for unit_id {unit!r}"
                )
            cells_by_unit[unit] = cells
        rows_by_stage = {}
        for row in frames[_ANCHORS].loc[frames[_ANCHORS]["segment"].eq(segment)].to_dict("records"):
            unit, stage_a, stage_b = (row[col] for col in _PB_KEYS[:3])
            if (unit, stage_a, stage_b) not in assessed[segment]:
                continue
            window_rows = rows_by_stage.setdefault(stage_a, {})
            if unit in window_rows:
                raise DataContractError(
                    f"{data_root / _ANCHORS}: repeated unit_id {unit!r} at {stage_a!r}"
                )
            partition = row["same_partition"]
            if partition not in ("", "true", "false"):
                raise DataContractError(
                    f"{data_root / _ANCHORS}: invalid same_partition for {unit!r}"
                )
            row["same_partition"] = None if partition == "" else partition == "true"
            row["tier"] = row["status_0c2"]
            window_rows[unit] = row
        for stage_a, metadata in sorted(
            rows_by_stage.items(), key=lambda item: stage_sort_key(item[0])
        ):
            members = {}
            for unit in metadata:
                if not cells_by_unit.get(unit):
                    raise DataContractError(
                        f"{data_root / census_path}: missing cells for unit_id {unit!r}"
                    )
                cells = parse_label_set(cells_by_unit[unit])
                missing = sorted(cells - parents.keys())
                if missing:
                    raise DataContractError(
                        f"{data_root / _ONTOLOGY}: missing name {missing!r} for {unit!r}"
                    )
                members[unit] = cells
            replicates = []
            for dataset in datasets:
                keys = expected[_PSEUDOBULKS[segment, dataset]]
                stage_replicates = {unit: [] for unit in metadata}
                for unit, stage, stage_b, rep in sorted(keys):
                    if stage == stage_a and unit in metadata:
                        assert stage_b == metadata[unit]["stage_b"]
                        stage_replicates[unit].append(rep)
                replicates.append({unit: tuple(reps) for unit, reps in stage_replicates.items()})
            stages[segment, stage_a] = _StageKeys(
                metadata, sister_sets(members, parents), (replicates[0], replicates[1])
            )
    return stages


def _assert_roster(path, expected, actual):
    missing = expected - actual
    if missing:
        raise DataContractError(
            f"{path}: missing expected key {min(missing)!r} ({len(missing)} missing)"
        )


def _key_pass(data_root, approved_digests, on_snapshot=None):
    snapshots = {}
    frames = {}
    summary = {}
    value_passes = {}
    for relative, allowed in _INPUT_KEY_COLUMNS.items():
        path = data_root / relative
        payload = path.read_bytes()
        digest = sha256(payload).hexdigest()
        if on_snapshot is not None:
            on_snapshot(path, digest)
        if approved_digests is not None:
            _check_digest(path, approved_digests[relative], digest)
        header = _raw_header(path, payload)
        columns = list(header if allowed is None else allowed)
        frame = _parse(path, payload, usecols=columns, dtype=str)[columns]
        blank = frame.eq("").all(axis=1)
        frames[relative] = frame.loc[~blank]
        snapshots[relative] = _Snapshot(path, payload, digest, header)
        summary[relative] = {
            "records": len(frame),
            "blank_records": int(blank.sum()),
            "roster_ok": True,
            "sha256": digest,
        }
    gene_groups = frames[_GROUPS]
    _unique_keys(data_root / _GROUPS, ((gene,) for gene in gene_groups["wbgene"]))
    genes = {
        segment: marker_genes(gene_groups, segment, path=data_root / _GROUPS)
        for segment in DATASETS
    }
    assessed = _assessed_anchors(frames[_ANCHORS], data_root / _ANCHORS)
    expected = expected_keys(assessed, frames[_REPLICATES], genes, path=data_root / _REPLICATES)
    for (segment, _dataset), relative in _PSEUDOBULKS.items():
        value_passes[relative] = genes[segment]
    value_passes[_NOISE] = ("sigma",)
    plans = {}
    for relative, columns in value_passes.items():
        allowed = _VALUE_KEYS[relative]
        snapshot = snapshots[relative]
        _require_columns(snapshot.path, snapshot.columns, columns)
        nonblank = frames[relative]
        records = list(nonblank.itertuples(index=False, name=None))
        actual = _unique_keys(snapshot.path, records)
        _assert_roster(snapshot.path, expected[relative], actual)
        keep_records = {
            row + 1
            for row, key in zip(nonblank.index, records, strict=True)
            if key in expected[relative]
        }
        skiprows = tuple(
            record
            for record in range(1, summary[relative]["records"] + 1)
            if record not in keep_records
        )
        plans[relative] = _ValueRead(allowed, columns, expected[relative], skiprows)
    stages = _stage_keys(frames, expected, assessed, data_root)
    names = dict(zip(gene_groups["wbgene"], gene_groups["public_name"], strict=True))
    return snapshots, summary, plans, stages, genes, names


def dry_run(data_root):
    """Return record counts, roster checks, and hashes using only the §4 key pass."""
    _snapshots, summary, _plans, _stages, _genes, _names = _key_pass(data_root, None)
    return summary


def _first_unparseable(snapshot, plan):
    """Re-parse the value pass's own cells as strings; return the first non-float cell."""
    text = _parse(
        snapshot.path,
        snapshot.payload,
        usecols=[*plan.keys, *plan.columns],
        dtype=str,
        skiprows=plan.skiprows,
    )
    for row in range(len(text)):
        for column in plan.columns:
            token = text[column].iat[row]
            try:
                float(token)
            except ValueError:
                return column, tuple(text[list(plan.keys)].iloc[row]), token
    return None


def _read_values(snapshot, plan):
    dtype = dict.fromkeys(plan.keys, str) | dict.fromkeys(plan.columns, float)
    try:
        frame = _parse(
            snapshot.path,
            snapshot.payload,
            usecols=[*plan.keys, *plan.columns],
            dtype=dtype,
            skiprows=plan.skiprows,
        )
    except DataContractError as error:
        cell = _first_unparseable(snapshot, plan)
        if cell is None:
            raise
        column, key, token = cell
        raise DataContractError(
            f"{snapshot.path}: unparseable {column} for key {key!r}: {token!r}"
        ) from error
    keys = list(frame[list(plan.keys)].itertuples(index=False, name=None))
    actual = _unique_keys(snapshot.path, keys)
    _assert_roster(snapshot.path, plan.expected, actual)
    if extra := actual - plan.expected:
        raise DataContractError(f"{snapshot.path}: unexpected key in value pass {min(extra)!r}")
    values = frame[list(plan.columns)].to_numpy()
    if not np.isfinite(values).all():
        row, col = np.argwhere(~np.isfinite(values))[0]
        raise DataContractError(
            f"{snapshot.path}: non-finite {plan.columns[col]} for key {keys[row]!r}"
        )
    if plan.columns == ("sigma",) and (values < 0).any():
        row = np.flatnonzero(values[:, 0] < 0)[0]
        raise DataContractError(f"{snapshot.path}: negative sigma for key {keys[row]!r}")
    return frame.set_index(list(plan.keys))[list(plan.columns)]


def read_inputs(data_root, approved_digests, *, on_snapshot=None, before_values=None):
    """Verify every §4 pin and roster, then convert only approved records and columns."""
    for relative in INPUT_FILES:
        if not _is_digest(approved_digests.get(relative)):
            raise DataContractError(
                f"{data_root / PINS_PATH}: missing or invalid sha256 for {relative}"
            )
    snapshots, _summary, plans, stages, genes, names = _key_pass(
        data_root, approved_digests, on_snapshot
    )
    if before_values is not None:
        before_values()
    values = {relative: _read_values(snapshots[relative], plan) for relative, plan in plans.items()}
    results = []
    for (segment, stage_a), stage in stages.items():
        gene_ids = genes[segment]
        windows = tuple(sorted(stage.metadata))
        by_side = []
        sigma = []
        for side, dataset in enumerate(DATASETS[segment]):
            pseudobulk = values[_PSEUDOBULKS[segment, dataset]]
            by_side.append(
                {
                    unit: pseudobulk.loc[
                        [
                            (unit, stage_a, stage.metadata[unit]["stage_b"], rep)
                            for rep in stage.replicates[side][unit]
                        ]
                    ].to_numpy()
                    for unit in windows
                }
            )
            sigma.append(
                values[_NOISE]
                .loc[
                    [(segment, dataset, _SIGMA_SET[segment], gene) for gene in gene_ids],
                    "sigma",
                ]
                .to_numpy()
            )
        results.append(
            Stage(
                segment,
                stage_a,
                windows,
                stage.metadata,
                stage.sisters,
                stage.replicates,
                (by_side[0], by_side[1]),
                (sigma[0], sigma[1]),
                gene_ids,
                {gene: names[gene] for gene in gene_ids},
            )
        )
    return tuple(results)


NAN = float("nan")
GENE_FLOOR = 100
CONSTANT_TOL = 1e-12
Z_CALL = 3.0
CANONICAL_PAIR = ("U0001", "U0098")

WINDOW_COLUMNS = """
segment stage_a unit_id partner_id tier same_partition status_0c2 n_a n_b k_a k_b
q n_genes n_sigma0_a n_sigma0_b n_const sisters s_self se_jk lower best_b best_a
margin_a se_margin_a margin_b se_margin_b sister_beats identity_pass stability_num
stability_den stability n_cons_up n_cons_down n_discordant null_cons_median null_cons_max
partner_n_cons_up partner_n_cons_down partner_n_discordant partner_null_cons_median
partner_null_cons_max outcome reason author_list
""".split()

OUTPUT_SCHEMAS = {
    "marker_windows.tsv": (WINDOW_COLUMNS, 3),
    "marker_profiles.tsv": ("segment stage_a u_a v_b s is_self is_sister n_genes".split(), 4),
    "marker_pairs.tsv": (
        (
            "segment stage_a unit_u unit_v k_a k_b q n_genes p se_jk lower "
            "status reason author_list"
        ).split(),
        4,
    ),
    "marker_pair_y.tsv": ("segment stage_a unit_u unit_v dataset wbgene y kept".split(), 6),
    "marker_jackknife.tsv": (
        """row_kind segment stage_a unit_id unit_u unit_v dataset replicate s_self
        margin_a margin_b identity_defined identity_pass p""".split(),
        8,
    ),
    "marker_z.tsv": (
        """segment stage_a unit_id dataset wbgene y z sigma0_a sigma0_b
        stage_constant_a stage_constant_b kept drop_reason""".split(),
        5,
    ),
    "marker_genes.tsv": (
        "segment stage_a unit_id kind rank wbgene public_name z_a z_b stouffer".split(),
        5,
    ),
}
OUTPUT_FILES = tuple(OUTPUT_SCHEMAS)

_FLAG_COLUMNS = set(
    """
author_list identity_defined identity_pass is_self is_sister kept same_partition
sigma0_a sigma0_b sister_beats stage_constant_a stage_constant_b
""".split()
)
_COUNT_COLUMNS = set(
    """
k_a k_b n_a n_b n_const n_genes n_sigma0_a n_sigma0_b n_cons_up n_cons_down n_discordant
partner_n_cons_up partner_n_cons_down partner_n_discordant rank stability_num stability_den
""".split()
)
_STAT_COLUMNS = set(
    """
q s s_self se_jk lower margin_a margin_b se_margin_a se_margin_b p y z z_a z_b stouffer
stability null_cons_median null_cons_max partner_null_cons_median partner_null_cons_max
""".split()
)


@dataclass(frozen=True)
class GeneFlags:
    """Masks on G_seg, including per-dataset flags and first drop reason."""

    sigma0: tuple[np.ndarray, np.ndarray]
    constant: tuple[pd.arrays.BooleanArray, pd.arrays.BooleanArray]
    kept: np.ndarray
    reasons: np.ndarray


@dataclass(frozen=True)
class Effects:
    """Window-by-gene differences, rank vectors and descriptive scores."""

    delta: np.ndarray
    y: np.ndarray
    z: np.ndarray


@dataclass(frozen=True)
class Identity:
    """Namesake versus non-sister check and descriptive match fields."""

    margin_a: float
    margin_b: float
    passed: bool | None
    sister_beats: bool | None
    best_a: str | None
    best_b: str | None


def stage_gene_filter(
    means: tuple[np.ndarray, np.ndarray] | None,
    sigma: tuple[np.ndarray, np.ndarray],
) -> GeneFlags:
    """Apply the zero-noise filter and the normalized stage-range rule."""
    zero_a, zero_b = sigma[0] == 0, sigma[1] == 0
    has_reference = means is not None and len(means[0]) > 1
    constants = []
    for side, (s, zero) in enumerate(zip(sigma, (zero_a, zero_b), strict=True)):
        flag = pd.array([pd.NA] * len(s), dtype="boolean")
        if has_reference:
            m = means[side]
            flag[~zero] = np.ptp(m[:, ~zero], axis=0) / s[~zero] <= CONSTANT_TOL
        constants.append(flag)
    zero = zero_a | zero_b
    constant = constants[0].to_numpy(dtype=bool, na_value=False) | constants[1].to_numpy(
        dtype=bool, na_value=False
    )
    reasons = np.select([zero, constant], ["sigma0", "stage_constant"], default="")
    kept = (reasons == "") & has_reference
    return GeneFlags((zero_a, zero_b), (constants[0], constants[1]), kept, reasons)


def window_means(
    values: Mapping[str, np.ndarray],
    replicates: Mapping[str, tuple[str, ...]],
    units: tuple[str, ...],
    deleted: str | None = None,
    *,
    path: str = "pseudobulk",
) -> tuple[np.ndarray, np.ndarray]:
    """Average replicate pseudobulks after removing a whole shared cluster."""
    means, counts = [], []
    for unit in units:
        keep = np.array([replicate != deleted for replicate in replicates[unit]])
        count = int(keep.sum())
        if not count:
            raise DataContractError(
                f"pseudobulk: unit_id {unit!r} empty after deleting {deleted!r}"
            )
        means.append(values[unit][keep].mean(axis=0))
        counts.append(count)
    return np.array(means), np.array(counts)


def contrasts(means: np.ndarray, counts: np.ndarray, sigma: np.ndarray) -> Effects:
    """Compute stage contrasts, dividing only where a dataset has nonzero noise."""
    delta = np.full_like(means, NAN, dtype=float)
    y, z = delta.copy(), delta.copy()
    n = len(means)
    if n > 1:
        for i in range(n):
            comparison = np.arange(n) != i
            delta[i] = means[i] - means[comparison].mean(axis=0)
            rival_counts = counts[comparison]
            c = np.sqrt(1 / counts[i] + np.sum(1 / (len(rival_counts) ** 2 * rival_counts)))
            np.divide(delta[i], sigma, out=y[i], where=sigma != 0)
            np.divide(delta[i], sigma * c, out=z[i], where=sigma != 0)
    return Effects(delta, y, z)


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if np.all(a == a[0]) or np.all(b == b[0]):
        return NAN
    return float(spearmanr(a, b).statistic)


def profile_matrix(y_a: np.ndarray, y_b: np.ndarray) -> np.ndarray:
    """Compare every A window with every B window on the fixed stage genes."""
    return np.array([[_spearman(a, b) for b in y_b] for a in y_a])


def _stage_profiles(effects: tuple[Effects, Effects], mask: np.ndarray) -> np.ndarray:
    return profile_matrix(effects[0].y[:, mask], effects[1].y[:, mask])


def _best_match(scores: np.ndarray, units: tuple[str, ...]) -> str | None:
    eligible = [
        (unit, score) for unit, score in zip(units, scores, strict=True) if np.isfinite(score)
    ]
    return min(eligible, key=lambda item: (-item[1], item[0]))[0] if eligible else None


def _identity_at(
    scores: np.ndarray,
    units: tuple[str, ...],
    sisters: frozenset[str],
    index: int,
    *,
    compare_rivals: bool,
) -> Identity:
    own = scores[index, index]
    across_b, across_a = scores[index], scores[:, index]
    sister_mask = np.array([u in sisters for u in units])
    sister_scores = np.concatenate([across_a[sister_mask], across_b[sister_mask]])
    if not sisters:
        sister_beats = False
    elif np.isfinite(own) and np.any(sister_scores[np.isfinite(sister_scores)] > own):
        sister_beats = True
    elif np.isfinite(own) and np.isfinite(sister_scores).all():
        sister_beats = False
    else:
        sister_beats = None
    rival = ~sister_mask & (np.arange(len(units)) != index)
    margin_a, margin_b, passed = NAN, NAN, None
    if compare_rivals and rival.any() and np.isfinite(own):
        if np.isfinite(across_a[rival]).all():
            margin_a = own - np.max(across_a[rival])
        if np.isfinite(across_b[rival]).all():
            margin_b = own - np.max(across_b[rival])
        if np.isfinite([margin_a, margin_b]).all():
            passed = bool(margin_a > 0 and margin_b > 0)
    return Identity(
        margin_a,
        margin_b,
        passed,
        sister_beats,
        _best_match(across_a, units),
        _best_match(across_b, units),
    )


def identity_check(
    scores: np.ndarray,
    units: tuple[str, ...],
    sisters: Mapping[str, frozenset[str]],
) -> dict[str, Identity]:
    """Check the two directed margins and report finite matches."""
    return {
        unit: _identity_at(scores, units, sisters[unit], i, compare_rivals=True)
        for i, unit in enumerate(units)
    }


def _pair_vectors(
    means: tuple[np.ndarray, np.ndarray],
    sigma: tuple[np.ndarray, np.ndarray],
    u: int,
    v: int,
    stage_kept: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    a = (means[0][u, stage_kept] - means[0][v, stage_kept]) / sigma[0][stage_kept]
    b = (means[1][u, stage_kept] - means[1][v, stage_kept]) / sigma[1][stage_kept]
    return a, b


def pair_contrasts(
    means: tuple[np.ndarray, np.ndarray],
    sigma: tuple[np.ndarray, np.ndarray],
    u: int,
    v: int,
    stage_kept: np.ndarray,
) -> tuple[tuple[np.ndarray, np.ndarray], np.ndarray]:
    """Compute oriented pair vectors on K_s and the full-data K_uv mask."""
    a, b = _pair_vectors(means, sigma, u, v, stage_kept)
    kept = (np.abs(a) > CONSTANT_TOL) & (np.abs(b) > CONSTANT_TOL)
    return (a, b), kept


def stage_jackknife(
    value: float,
    deletion_values: Mapping[str, float],
    source_clusters: tuple[str, ...],
    target_clusters: tuple[str, ...],
) -> tuple[endpoint.JackknifeResult, float]:
    """Use the stage or active pair counts for the one-sided t multiplier."""
    q = float(t.ppf(0.95, min(len(source_clusters), len(target_clusters)) - 1))
    return endpoint.jackknife(value, deletion_values, source_clusters, target_clusters, z=q), q


def _call_masks(z_a: np.ndarray, z_b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    up_a, up_b = z_a >= Z_CALL, z_b >= Z_CALL
    down_a, down_b = z_a <= -Z_CALL, z_b <= -Z_CALL
    return up_a & up_b, down_a & down_b, (up_a & down_b) | (down_a & up_b)


def marker_lists(
    units: tuple[str, ...],
    z: tuple[np.ndarray, np.ndarray],
    genes: tuple[str, ...],
    names: Mapping[str, str],
) -> dict[str, tuple[dict, list[dict]]]:
    """Report uncapped counts and per-window marker lists with stable ranking."""
    result = {}
    for i, unit in enumerate(units):
        a, b = z[0][i], z[1][i]
        up, down, discordant = _call_masks(a, b)
        stouffer = (a + b) / np.sqrt(2)
        null = []
        for j, rival in enumerate(units):
            if rival != unit:
                null_up, null_down, _ = _call_masks(a, z[1][j])
                null.append(int((null_up | null_down).sum()))
        counts = {
            "n_cons_up": int(up.sum()),
            "n_cons_down": int(down.sum()),
            "n_discordant": int(discordant.sum()),
            "null_cons_median": float(np.median(null)) if null else NAN,
            "null_cons_max": max(null) if null else NAN,
        }
        conserved_order = sorted(
            np.flatnonzero(up | down), key=lambda g: (-abs(stouffer[g]), genes[g])
        )
        discordant_order = sorted(
            np.flatnonzero(discordant), key=lambda g: (-min(abs(a[g]), abs(b[g])), genes[g])
        )
        rows = [
            {
                "unit_id": unit,
                "kind": kind,
                "rank": rank,
                "wbgene": genes[g],
                "public_name": names[genes[g]],
                "z_a": a[g],
                "z_b": b[g],
                "stouffer": stouffer[g],
            }
            for kind, order in (
                ("conserved", conserved_order[:20]),
                ("discordant", discordant_order),
            )
            for rank, g in enumerate(order, 1)
        ]
        result[unit] = counts, rows
    return result


def outcome(
    has_reference: bool,
    n_genes: int,
    has_non_sister: bool,
    s_self: float,
    lower: float,
    identity_pass: bool | None,
) -> tuple[str, str]:
    """Apply the ordered structural, undefined and evaluable window outcomes."""
    if not has_reference:
        return "not assessable", "no_stage_reference"
    structural = []
    if n_genes < GENE_FLOOR:
        structural.append("few_genes")
    if not has_non_sister:
        structural.append("no_non_sister")
    if structural:
        return "not assessable", ";".join(structural)
    undefined = []
    if not np.isfinite(s_self):
        undefined.append("s_self_undefined")
    if identity_pass is None:
        undefined.append("identity_undefined")
    if not np.isfinite(lower):
        undefined.append("bound_undefined")
    if undefined:
        return "not assessable", ";".join(undefined)
    if s_self <= 0:
        return "not conserved", ""
    if identity_pass and lower > 0:
        return "conserved", ""
    reasons = []
    if not identity_pass:
        reasons.append("lost_to_non_sister")
    if lower <= 0:
        reasons.append("bound_not_positive")
    return "weak", ";".join(reasons)


def _pair_status(n_genes: int, value: float, lower: float) -> tuple[str, str]:
    if n_genes < GENE_FLOOR:
        return "not assessable", "few_genes"
    reasons = []
    if not np.isfinite(value):
        reasons.append("p_undefined")
    if not np.isfinite(lower):
        reasons.append("bound_undefined")
    if reasons:
        return "not assessable", ";".join(reasons)
    if lower > 0:
        return "consistent", ""
    if value > 0:
        return "weak", ""
    return "reversed", ""


def author_list(
    status: str,
    reason: str,
    tier: str,
    *,
    canonical_ab: bool = False,
    pair: bool = False,
) -> bool:
    """Select windows and pairs for the author's list without changing their status."""
    if pair:
        return status in {"reversed", "weak", "not assessable"}
    return (
        tier == "primary"
        and not canonical_ab
        and reason != "no_stage_reference"
        and status in {"weak", "not conserved", "not assessable"}
    )


def _output_frame(name: str, rows: list[dict]) -> pd.DataFrame:
    columns, sort_count = OUTPUT_SCHEMAS[name]
    frame = pd.DataFrame(rows, columns=columns)
    for column in columns:
        if column in _FLAG_COLUMNS:
            frame[column] = frame[column].astype("boolean")
        elif column in _COUNT_COLUMNS:
            frame[column] = frame[column].astype("Int64")
        elif column in _STAT_COLUMNS:
            frame[column] = frame[column].map(lambda x: "" if pd.isna(x) else repr(float(x)))
    return frame.sort_values(columns[:sort_count], ignore_index=True)


def _clusters(stage: Stage, units: tuple[str, ...]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    a, b = (
        tuple(sorted({replicate for unit in units for replicate in by_unit[unit]}))
        for by_unit in stage.replicates
    )
    return a, b


def _cluster_label(dataset: str, replicate: str) -> str:
    return f"{dataset}:{replicate}"


def _stability(deletions: Iterable[Identity]) -> tuple[int, int, float]:
    defined = [identity.passed for identity in deletions if identity.passed is not None]
    numerator, denominator = sum(defined), len(defined)
    return numerator, denominator, numerator / denominator if denominator else NAN


def _pair_rows(
    stage: Stage,
    means: tuple[np.ndarray, np.ndarray],
    stage_kept: np.ndarray,
    pair: tuple[str, str],
    deleted_means: Mapping[tuple[int, str], tuple[np.ndarray, np.ndarray]],
    rows: dict[str, list[dict]],
) -> dict:
    key = {"segment": stage.segment, "stage_a": stage.stage_a, "unit_u": pair[0], "unit_v": pair[1]}
    datasets = DATASETS[stage.segment]
    u, v = (stage.windows.index(unit) for unit in pair)
    y, mask = pair_contrasts(means, stage.sigma, u, v, stage_kept)
    genes = np.asarray(stage.genes)[stage_kept]
    for dataset, vector in zip(datasets, y, strict=True):
        rows["marker_pair_y.tsv"].extend(
            dict(key, dataset=dataset, wbgene=gene, y=value, kept=kept)
            for gene, value, kept in zip(genes, vector, mask, strict=True)
        )
    active = _clusters(stage, pair)
    pair_n = int(mask.sum())
    p, se, lower, q = NAN, NAN, NAN, NAN
    if len(genes) >= GENE_FLOOR and pair_n >= GENE_FLOOR:
        p = _spearman(y[0][mask], y[1][mask])
        labels = tuple(
            tuple(_cluster_label(dataset, replicate) for replicate in side)
            for dataset, side in zip(datasets, active, strict=True)
        )
        deletions = {}
        for side, cluster_set in enumerate(active):
            dataset = datasets[side]
            for replicate in cluster_set:
                resampled = _pair_vectors(
                    deleted_means[side, replicate],
                    stage.sigma,
                    u,
                    v,
                    stage_kept,
                )
                value = _spearman(resampled[0][mask], resampled[1][mask])
                deletions[_cluster_label(dataset, replicate)] = value
                rows["marker_jackknife.tsv"].append(
                    dict(key, row_kind="pair", dataset=dataset, replicate=replicate, p=value)
                )
        interval, q = stage_jackknife(p, deletions, *labels)
        se, lower = interval.se, interval.lo
    status, reason = _pair_status(pair_n, p, lower)
    row = dict(
        key,
        k_a=len(active[0]),
        k_b=len(active[1]),
        q=q,
        n_genes=pair_n,
        p=p,
        se_jk=se,
        lower=lower,
        status=status,
        reason=reason,
        author_list=author_list(status, reason, "", pair=True),
    )
    rows["marker_pairs.tsv"].append(row)
    return row


def _z_rows(stage: Stage, flags: GeneFlags, effects: tuple[Effects, Effects]) -> Iterable[dict]:
    for side, dataset in enumerate(DATASETS[stage.segment]):
        for i, unit in enumerate(stage.windows):
            for g, gene in enumerate(stage.genes):
                yield {
                    "segment": stage.segment,
                    "stage_a": stage.stage_a,
                    "unit_id": unit,
                    "dataset": dataset,
                    "wbgene": gene,
                    "y": effects[side].y[i, g],
                    "z": effects[side].z[i, g],
                    "sigma0_a": flags.sigma0[0][g],
                    "sigma0_b": flags.sigma0[1][g],
                    "stage_constant_a": flags.constant[0][g],
                    "stage_constant_b": flags.constant[1][g],
                    "kept": flags.kept[g],
                    "drop_reason": flags.reasons[g],
                }


def _profile_rows(stage: Stage, matrix: np.ndarray, n_genes: int) -> Iterable[dict]:
    for (i, u), (j, v) in product(enumerate(stage.windows), repeat=2):
        yield {
            "segment": stage.segment,
            "stage_a": stage.stage_a,
            "u_a": u,
            "v_b": v,
            "s": matrix[i, j],
            "is_self": u == v,
            "is_sister": v in stage.sisters[u],
            "n_genes": n_genes,
        }


def _window_base(
    stage: Stage,
    unit: str,
    i: int,
    counts: tuple[np.ndarray, np.ndarray],
    flags: GeneFlags,
) -> dict:
    metadata = stage.metadata[unit]
    return {
        "segment": stage.segment,
        "stage_a": stage.stage_a,
        "unit_id": unit,
        "tier": metadata["tier"],
        "status_0c2": metadata["status_0c2"],
        "same_partition": metadata["same_partition"],
        "n_a": counts[0][i],
        "n_b": counts[1][i],
        "n_sigma0_a": int(flags.sigma0[0].sum()),
        "n_sigma0_b": int(flags.sigma0[1].sum()),
        "sisters": ";".join(sorted(stage.sisters[unit])),
    }


def _delete_stage(
    stage: Stage,
    clusters: tuple[tuple[str, ...], tuple[str, ...]],
    full: tuple,
) -> dict:
    deletions = {}
    for side, cluster_set in enumerate(clusters):
        for replicate in cluster_set:
            resample = list(full)
            resample[side] = window_means(
                stage.values[side],
                stage.replicates[side],
                stage.windows,
                replicate,
                path=_PSEUDOBULKS[stage.segment, DATASETS[stage.segment][side]],
            )
            deletions[side, replicate] = tuple(resample)
    return deletions


def _window_statistics(
    stage: Stage,
    matrix: np.ndarray,
    deleted_matrices: dict,
    clusters: tuple[tuple[str, ...], tuple[str, ...]],
    rows: dict[str, list[dict]],
) -> dict[str, dict]:
    datasets = DATASETS[stage.segment]
    labels = tuple(
        tuple(_cluster_label(dataset, replicate) for replicate in cluster_set)
        for dataset, cluster_set in zip(datasets, clusters, strict=True)
    )
    full_checks = identity_check(matrix, stage.windows, stage.sisters)
    delete_checks = {
        key: identity_check(resampled, stage.windows, stage.sisters)
        for key, resampled in deleted_matrices.items()
    }
    summaries = {}
    for index, unit in enumerate(stage.windows):
        self_values, a_values, b_values = {}, {}, {}
        identities = []
        compare_rivals = len(stage.sisters[unit]) < len(stage.windows) - 1
        for (side, replicate), resampled in deleted_matrices.items():
            score = resampled[index, index]
            check = delete_checks[side, replicate][unit]
            dataset = datasets[side]
            label = _cluster_label(dataset, replicate)
            self_values[label] = score
            a_values[label], b_values[label] = check.margin_a, check.margin_b
            identities.append(check)
            rows["marker_jackknife.tsv"].append(
                {
                    "row_kind": "window",
                    "segment": stage.segment,
                    "stage_a": stage.stage_a,
                    "unit_id": unit,
                    "dataset": dataset,
                    "replicate": replicate,
                    "s_self": score,
                    "margin_a": check.margin_a,
                    "margin_b": check.margin_b,
                    "identity_defined": check.passed is not None if compare_rivals else None,
                    "identity_pass": check.passed,
                }
            )
        check = full_checks[unit]
        bounds, q = stage_jackknife(matrix[index, index], self_values, *labels)
        summary = dict(
            q=q,
            s_self=bounds.value,
            se_jk=bounds.se,
            lower=bounds.lo,
            best_a=check.best_a,
            best_b=check.best_b,
            sister_beats=check.sister_beats,
        )
        if compare_rivals:
            se_a, _ = stage_jackknife(check.margin_a, a_values, *labels)
            se_b, _ = stage_jackknife(check.margin_b, b_values, *labels)
            num, den, stability = _stability(identities)
            summary.update(
                margin_a=check.margin_a,
                margin_b=check.margin_b,
                se_margin_a=se_a.se,
                se_margin_b=se_b.se,
                identity_pass=check.passed,
                stability_num=num,
                stability_den=den,
                stability=stability,
            )
        summaries[unit] = summary
    return summaries


def _append_window(
    stage: Stage,
    index: int,
    base: dict,
    statistics: dict,
    rows: dict[str, list[dict]],
    *,
    canonical_ab: bool = False,
) -> None:
    unit = stage.windows[index]
    status, reason = outcome(
        len(stage.windows) > 1,
        statistics.get("n_genes", 0),
        len(stage.sisters[unit]) < len(stage.windows) - 1,
        statistics.get("s_self", NAN),
        statistics.get("lower", NAN),
        statistics.get("identity_pass"),
    )
    rows["marker_windows.tsv"].append(
        dict(
            base,
            **statistics,
            outcome=status,
            reason=reason,
            author_list=author_list(status, reason, base["tier"], canonical_ab=canonical_ab),
        )
    )


def _analyze_stage(
    stage: Stage,
    clusters: tuple[tuple[str, ...], tuple[str, ...]],
    rows: dict[str, list[dict]],
) -> None:
    units = stage.windows
    if len(units) == 1:
        unit = units[0]
        counts = tuple(np.array([len(replicates[unit])]) for replicates in stage.replicates)
        flags = stage_gene_filter(None, stage.sigma)
        missing = np.full((1, len(stage.genes)), NAN)
        empty = Effects(missing, missing, missing)
        rows["marker_z.tsv"].extend(_z_rows(stage, flags, (empty, empty)))
        _append_window(stage, 0, _window_base(stage, unit, 0, counts, flags), {}, rows)
        return

    full = tuple(
        window_means(values, replicates, units)
        for values, replicates in zip(stage.values, stage.replicates, strict=True)
    )
    means, counts = (full[0][0], full[1][0]), (full[0][1], full[1][1])
    flags = stage_gene_filter(means, stage.sigma)
    effects = tuple(contrasts(*full[side], stage.sigma[side]) for side in range(2))
    rows["marker_z.tsv"].extend(_z_rows(stage, flags, effects))
    bases = [_window_base(stage, unit, i, counts, flags) for i, unit in enumerate(units)]
    pairs = [pair for pair in combinations(sorted(units), 2) if pair[1] in stage.sisters[pair[0]]]
    canonical = (
        stage.segment == "tc"
        and tuple(sorted(units)) == CANONICAL_PAIR
        and pairs == [CANONICAL_PAIR]
    )
    n_genes = int(flags.kept.sum())
    support = n_genes >= GENE_FLOOR
    common = dict(
        n_genes=n_genes,
        k_a=len(clusters[0]),
        k_b=len(clusters[1]),
        n_const=int(np.count_nonzero(flags.reasons == "stage_constant")),
    )
    deleted = _delete_stage(stage, clusters, full) if support else {}
    deleted_means = {key: (sides[0][0], sides[1][0]) for key, sides in deleted.items()}
    pair_rows = {
        pair: _pair_rows(stage, means, flags.kept, pair, deleted_means, rows) for pair in pairs
    }
    statistics = {unit: common.copy() for unit in units}
    if support:
        genes = tuple(np.asarray(stage.genes)[flags.kept])
        calls = marker_lists(
            units, (effects[0].z[:, flags.kept], effects[1].z[:, flags.kept]), genes, stage.names
        )
        for unit, (counts_by_kind, markers) in calls.items():
            statistics[unit].update(counts_by_kind)
            rows["marker_genes.tsv"].extend(
                dict(segment=stage.segment, stage_a=stage.stage_a, **row) for row in markers
            )
        if canonical:
            ab, p1 = CANONICAL_PAIR
            pair = pair_rows[CANONICAL_PAIR]
            p = pair["p"]
            matrix = np.array([[p, -p], [-p, p]])
            check = _identity_at(
                matrix, units, stage.sisters[ab], units.index(ab), compare_rivals=False
            )
            statistics[ab].update(
                q=pair["q"],
                s_self=p,
                se_jk=pair["se_jk"],
                lower=pair["lower"],
                best_a=check.best_a,
                best_b=check.best_b,
                sister_beats=check.sister_beats,
            )
            statistics[ab].update(
                {f"partner_{name}": count for name, count in calls[p1][0].items()}
            )
        else:
            matrix = _stage_profiles(effects, flags.kept)
            resampled = {}
            for key, sides in deleted.items():
                delete_effects = tuple(contrasts(*sides[i], stage.sigma[i]) for i in range(2))
                resampled[key] = _stage_profiles(delete_effects, flags.kept)
            for unit, summary in _window_statistics(
                stage, matrix, resampled, clusters, rows
            ).items():
                statistics[unit].update(summary)
        rows["marker_profiles.tsv"].extend(_profile_rows(stage, matrix, n_genes))

    for i, unit in enumerate(units):
        if canonical and unit == CANONICAL_PAIR[1]:
            continue
        if canonical:
            bases[i]["partner_id"] = CANONICAL_PAIR[1]
        _append_window(stage, i, bases[i], statistics[unit], rows, canonical_ab=canonical)


def analyze(stages: Iterable[Stage]) -> dict[str, pd.DataFrame]:
    """Analyze the supplied stages and return the seven sorted output tables."""
    rows: dict[str, list[dict]] = {name: [] for name in OUTPUT_FILES}
    for stage in stages:
        _analyze_stage(stage, _clusters(stage, stage.windows), rows)
    return {name: _output_frame(name, table) for name, table in rows.items()}


_ACCEPT_RECORD_KEYS = {
    "script",
    "git_commit",
    "git_dirty",
    "started_utc",
    "finished_utc",
    "python_version",
    "packages",
    "parameters",
    "inputs",
    "outputs",
}


def _accept_record_readable(record: object) -> bool:
    if not isinstance(record, dict) or record.keys() != _ACCEPT_RECORD_KEYS:
        return False
    if record["script"] != "marker0d" or not isinstance(record["git_commit"], str):
        return False
    parameters = record["parameters"]
    if not (
        isinstance(parameters, dict)
        and isinstance(parameters.get("run_status"), str)
        and isinstance(parameters.get("pins_sha256"), str)
    ):
        return False
    for section in ("inputs", "outputs"):
        entries = record[section]
        if not isinstance(entries, list):
            return False
        for entry in entries:
            if not (
                isinstance(entry, dict)
                and isinstance(entry.get("path"), str)
                and isinstance(entry.get("sha256"), str)
                and re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
            ):
                return False
    return True


def accept_run(
    runs_dir: Path,
    out_dir: Path,
    data_root: Path,
    addendum: dict,
    prior_records: Sequence[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Check r16 run provenance and output integrity against the approved addendum.

    Return named failures and notices. Only the selected record and its declared
    regular outputs are opened. Expected input digests come from the addendum.
    """
    failures: list[str] = []
    notices: list[str] = []
    try:
        run_names = {path.name for path in runs_dir.iterdir()}
    except FileNotFoundError:
        run_names = set()
    except OSError:
        return ["runs directory unreadable"], []
    prior_names = set(prior_records or ())
    if prior_names - run_names:
        failures.append("prior_records missing")
    marker_records = {name for name in run_names if name.endswith("_marker0d.json")}
    selected = sorted(marker_records - prior_names)
    if not selected:
        return [*failures, "no marker0d record"], notices
    if len(selected) != 1:
        return [*failures, "multiple marker0d records"], notices
    record_path = runs_dir / selected[0]
    try:
        if not stat.S_ISREG(os.lstat(record_path).st_mode):
            return [*failures, "record unreadable"], notices
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return [*failures, "record unreadable"], notices
    if not _accept_record_readable(record):
        return [*failures, "record unreadable"], notices
    if type(record["git_dirty"]) is not bool:
        return [*failures, "record unreadable"], notices
    if record["git_dirty"] is not False:
        failures.append("git_dirty")
    parameters = record["parameters"]
    if parameters["run_status"] != "completed":
        failures.append("run_status")
    if record["git_commit"] != addendum["git_commit"]:
        failures.append("git_commit")
    if parameters["pins_sha256"] != addendum["pins_sha256"]:
        failures.append("pins_sha256")

    if addendum["inputs"].keys() != set(INPUT_FILES):
        return [*failures, "addendum inputs"], notices
    expected_inputs = {
        _record_path(data_root / name): addendum["inputs"][name] for name in INPUT_FILES
    }
    expected_inputs[_record_path(data_root / PINS_PATH)] = addendum["pins_sha256"]
    if len(record["inputs"]) != len(expected_inputs):
        failures.append("inputs record count")
    recorded_inputs = {entry["path"]: entry["sha256"] for entry in record["inputs"]}
    if recorded_inputs.keys() != expected_inputs.keys():
        failures.append("input paths")
    if any(
        recorded_inputs[path] != expected_inputs[path]
        for path in recorded_inputs.keys() & expected_inputs.keys()
    ):
        failures.append("input digest")

    try:
        output_names = {path.name for path in out_dir.iterdir()}
    except FileNotFoundError:
        output_names = set()
    except OSError:
        failures.append("output directory unreadable")
        output_names = set()
    expected_output_names = set(OUTPUT_FILES)
    if output_names != expected_output_names:
        failures.append("output directory entries")
    if len(record["outputs"]) != len(expected_output_names):
        failures.append("outputs record count")
    recorded_outputs = {entry["path"]: entry["sha256"] for entry in record["outputs"]}
    expected_output_paths = {_record_path(out_dir / name) for name in expected_output_names}
    if recorded_outputs.keys() != expected_output_paths:
        failures.append("output record paths")
    for name in sorted(output_names):
        path = out_dir / name
        try:
            # lstat checks the entry's type at inspection time, without following links.
            if not stat.S_ISREG(os.lstat(path).st_mode):
                failures.append("not regular")
                continue
            recorded_digest = (
                recorded_outputs.get(_record_path(path)) if name in expected_output_names else None
            )
            if recorded_digest is not None and sha256_file(path) != recorded_digest:
                failures.append("output digest")
        except OSError:
            failures.append("output unreadable")

    partial_dir = data_root / "derived/marker0d.partial"
    try:
        partial_entries = list(partial_dir.iterdir())
    except FileNotFoundError:
        pass
    except OSError:
        failures.append("marker0d.partial unreadable")
    else:
        if partial_entries:
            failures.append("marker0d.partial not empty")
        elif parameters["run_status"] == "completed":
            notices.append("marker0d.partial empty")
    return failures, notices
