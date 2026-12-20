"""Render the three atlas v1 step 2 figure families (spec r5 §6, errata r5.1 and r5.2)."""

from __future__ import annotations

import json
from pathlib import Path

import anndata
import h5py
import matplotlib
import numpy as np
import pandas as pd
from anndata.io import read_elem

from lgi import atlas2
from lgi.anchors import stage_sort_key
from lgi.errors import DataContractError
from lgi.paths import DERIVED_DIR, PROJECT_ROOT, RUNS_DIR
from lgi.provenance import sha256_file, start_run
from lgi.tables import write_tsv

if __package__:
    from scripts.atlas_v1_scaffold_figures import CAPTION as LARGE_CAPTION
    from scripts.atlas_v1_scaffold_figures import FOUNDER_COLORS, GENES, TIER_COLORS
    from scripts.atlas_v1_scaffold_figures import FOUNDERS as CLADES
    from scripts.atlas_v1_step2 import COLE_SOURCE, OUTPUT_FILES, SCRIPT
else:
    from atlas_v1_scaffold_figures import CAPTION as LARGE_CAPTION
    from atlas_v1_scaffold_figures import FOUNDER_COLORS, GENES, TIER_COLORS
    from atlas_v1_scaffold_figures import FOUNDERS as CLADES
    from atlas_v1_step2 import COLE_SOURCE, OUTPUT_FILES, SCRIPT

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

FIGURES_SCRIPT = "atlas_v1_step2_figures"
DPI = 200
DATASETS = ("cole", "tintori")
DATASET_NAMES = {"cole": "Cole", "tintori": "Tintori", "large": "Large"}
FILL_STAGES = {"cole": atlas2.CL_FILL_STAGES, "tintori": atlas2.TC_FILL_STAGES}
FITTED_COLUMN = {"cole": "cl_n_fitted_libraries", "tintori": "tc_n_fitted_libraries"}
ONE_CELL = {"cole": "1", "tintori": "1-cell"}
TWO_CELL = {"cole": "2", "tintori": "2-cell"}
ONE_CELL_LABEL = "1-cell (window open below)"
# Founders in lineage order: the five clades of step 1, then the cells above or outside them.
FOUNDERS = ("P0", "AB", "P1", "EMS", "MS", "E", "P2", "C", "P3", "D", "P4", "Z2/Z3")
COLORS = {
    **FOUNDER_COLORS,
    **dict.fromkeys(("P0", "P1", "EMS", "P2", "P3", "P4", "Z2/Z3"), "0.35"),
}
TIER_FILL = {**TIER_COLORS, "none": "#ffffff"}
RELATION_COLORS = dict(
    zip(
        atlas2.RELATION_TYPES,
        ("#1b4f72", "#2e86c1", "#85c1e9", "#a569bd", "#b9770e", "#f0b27a", "#566573", "#aab7b8"),
        strict=True,
    )
)
PAIRS = (("cole", "large"), ("tintori", "large"), ("tintori", "cole"))
PAIR_FLAGS = {
    ("cole", "large"): ("intermediate_large", "no_relation_large"),
    ("tintori", "large"): ("intermediate_large", "no_relation_large"),
    ("tintori", "cole"): ("intermediate_cole", "no_relation_cole"),
}
CORRECTED = {"cl": ("cole", "cole_on_large.h5ad"), "tc": ("tintori", "tintori_on_cole.h5ad")}
METHODS = (("b1", "o", 5.0), ("b1g", "s", 2.5))  # same x, each at its own y
ALPHA = 0.8
HEADROOM = 1.05  # figure 2: y top over the tallest stack
STUB = 0.10  # figure 3: the 1-cell open bar is at most this share of the panel's x span
LABEL_ROOM = 0.5  # figure 3: free share of the y axis kept for the 1-cell label
CAPTION = (
    "Data are from atlas v1 step 2: Cole and Tintori own nodes, with step 1's Large scaffold "
    "in figure 3(a).\n"
    "Each dataset keeps its own clock. Stage windows are on the S6 clock, widened by CShaper; "
    "no panel puts two clocks on one axis.\n"
)
SE_NOTE = "Bars on corrected values carry only the source SE, not the map's uncertainty.\n"
NO_MAP_NOTE = '"no map in `cl`" (or `tc`) means the gene has no column in that corrected file.\n'
DISPLAY_NOTE = (
    "This display was chosen before the run. It has no expected pattern and no pass or fail.\n"
)
FIGURE_3A = "five step-1 founder panels with persistence edges (spec r5.1 E1)"


# --- inputs and their provenance


def _resolve(text: str | Path) -> Path:
    path = Path(text)
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def _verify(path: Path, digest: str, what: str) -> None:
    if not path.is_file() or sha256_file(path) != digest:
        raise DataContractError(f"{what} hash mismatch: {path}")


def _load_record(path: Path) -> dict:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise DataContractError(f"run record does not parse: {path}") from error
    if not isinstance(record, dict):
        raise DataContractError(f"run record is not an object: {path}")
    return record


def _entries(record: dict, key: str, path: Path) -> list[dict]:
    """Return a record's input or output list; each entry must carry a path and a hash."""
    items = record.get(key)
    if not isinstance(items, list) or not all(
        isinstance(i, dict) and isinstance(i.get("path"), str) and isinstance(i.get("sha256"), str)
        for i in items
    ):
        raise DataContractError(f"run record has a malformed {key} list: {path}")
    return items


def _step2_record(output_dir: Path, runs_dir: Path) -> tuple[Path, dict, dict[str, Path]]:
    """Find the one step-2 run record whose outputs are this folder's, and check every hash."""
    names = {(output_dir / name).resolve(): name for name in OUTPUT_FILES}
    if len(names) != len(OUTPUT_FILES):
        raise DataContractError(f"two step-2 output names resolve to one file in {output_dir}")
    matches = []
    if runs_dir.is_dir():
        for path in sorted(runs_dir.glob(f"*_{SCRIPT}.json")):
            record = _load_record(path)
            if record.get("script") != SCRIPT:
                continue
            paths = [_resolve(item["path"]) for item in _entries(record, "outputs", path)]
            if len(paths) == len(OUTPUT_FILES) and set(paths) == set(names):
                matches.append((path, record))
    if not matches:
        raise DataContractError(f"no step-2 run record for {output_dir}")
    if len(matches) > 1:
        raise DataContractError(f"several step-2 run records for {output_dir}")
    path, record = matches[0]
    files = {}
    for item in record["outputs"]:
        resolved = _resolve(item["path"])
        _verify(resolved, item["sha256"], "output")
        files[names[resolved]] = resolved
    return path, record, files


def _one(items: list[dict], what: str) -> dict:
    if len(items) != 1:
        raise DataContractError(f"expected one {what}, found {len(items)}")
    return items[0]


def _scaffold(record: dict, path: Path) -> tuple[dict[str, tuple[Path, str]], str]:
    """Return the step-1 files the figures rest on, each with its checked hash (r5.1 E2, E3).

    Also returns the uns key under which step 2 wrote the step-1 record's hash. Step 2 names
    the key by the record's file name as listed, so the key is taken before paths are resolved.
    """
    inputs = _entries(record, "inputs", path)
    named = {
        "scaffold": _one(
            [i for i in inputs if Path(i["path"]).name == "large_scaffold.h5ad"],
            "large_scaffold.h5ad among the step-2 inputs",
        ),
        "nodes": _one(
            [i for i in inputs if Path(i["path"]).name == "nodes.tsv"],
            "step-1 nodes.tsv among the step-2 inputs",
        ),
        "step1": _one(
            [i for i in inputs if Path(i["path"]).name.endswith("_atlas_v1_scaffold.json")],
            "step-1 run record among the step-2 inputs",
        ),
    }
    record_field = f"sha256_{Path(named['step1']['path']).stem}"
    found = {key: (_resolve(item["path"]), item["sha256"]) for key, item in named.items()}
    for key, what in (("scaffold", "scaffold"), ("nodes", "step-1 nodes table"),
                      ("step1", "step-1 record")):  # fmt: skip
        _verify(*found[key], what)
    step1 = _load_record(found["step1"][0])
    if step1.get("script") != "atlas_v1_scaffold":
        raise DataContractError(f"not a step-1 scaffold run record: {found['step1'][0]}")
    outputs = _entries(step1, "outputs", found["step1"][0])
    for key in ("scaffold", "nodes"):
        path, digest = found[key]
        listed = [o for o in outputs if _resolve(o["path"]) == path]
        if len(listed) != 1 or listed[0]["sha256"] != digest:
            raise DataContractError(
                f"the step-1 run record does not name {path} with its hash among its outputs"
            )
    edges = _one(
        [o for o in outputs if Path(o["path"]).name == "persistence_edges.tsv"],
        "persistence_edges.tsv among the step-1 outputs",
    )
    found["edges"] = (_resolve(edges["path"]), edges["sha256"])
    _verify(*found["edges"], "persistence edges")
    return found, record_field


def _check_uns(
    files: dict[str, Path], step1: dict[str, tuple[Path, str]], record_field: str
) -> None:
    """Every step-2 h5ad must name the same scaffold, step-1 nodes table and step-1 record.

    Spec r5.1 E3 names the first two; the third ties the h5ad files to the step-1 record whose
    persistence edges the figures read.
    """
    for name in OUTPUT_FILES:
        if not name.endswith(".h5ad"):
            continue
        with h5py.File(files[name], "r") as handle:
            uns = read_elem(handle["uns"]).get("atlas", {})
        for key, field in (("scaffold", "sha256_large_scaffold"), ("nodes", "sha256_nodes"),
                           ("step1", record_field)):  # fmt: skip
            if uns.get(field) != step1[key][1]:
                raise DataContractError(f"{name}: uns {field} does not match the step-1 {key}")


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def _number(values: pd.Series) -> pd.Series:
    try:
        return pd.to_numeric(values.replace("", np.nan), errors="raise").astype(float)
    except (TypeError, ValueError) as error:
        raise DataContractError(f"not a number in column {values.name}") from error


def _save(folder: Path, stem: str, fig: Figure, data: pd.DataFrame, caption: str) -> list[Path]:
    png = folder / f"{stem}.png"
    table = folder / f"{stem}.data.tsv"
    note = folder / f"{stem}.caption.txt"
    try:
        fig.savefig(png, dpi=DPI)
    finally:
        plt.close(fig)
    write_tsv(data, table)
    note.write_text(CAPTION + caption, encoding="utf-8")
    return [png, note, table]


def _founder_rank(founders: pd.Series) -> pd.Series:
    unknown = sorted(set(founders) - set(FOUNDERS))
    if unknown:
        raise DataContractError(f"founder outside {FOUNDERS}: {unknown}")
    return founders.map(FOUNDERS.index)


# --- figure 1: support


def _support_data(nodes: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for dataset in DATASETS:
        group = nodes.loc[nodes["dataset"] == dataset].copy()
        group["founder_rank"] = _founder_rank(group["founder"])
        group["depth_value"] = group["depth"].astype(int)
        group = group.sort_values(["founder_rank", "depth_value", "label_set"], kind="stable")
        labels = group["label_set"].drop_duplicates().tolist()
        stages = sorted(group["stage"].unique(), key=stage_sort_key)
        parts.append(
            pd.DataFrame(
                {
                    "dataset": dataset,
                    "row": group["label_set"].map({x: i for i, x in enumerate(labels)}),
                    "column": group["stage"].map({x: i for i, x in enumerate(stages)}),
                    "founder": group["founder"],
                    "depth": group["depth_value"],
                    "label_set": group["label_set"],
                    "stage": group["stage"],
                    "node_id": group["node_id"],
                    "tier": group["tier"],
                    "n_exact_embryos": group["n_exact_embryos"].astype(int),
                    "in_fill_range": group["stage"].isin(FILL_STAGES[dataset]),
                    "fitted_libraries": _number(group[FITTED_COLUMN[dataset]]),
                }
            )
        )
    result = pd.concat(parts, ignore_index=True)
    return result.sort_values(["dataset", "row", "column"], ignore_index=True)


def _grid_axes(ax: plt.Axes, stages: pd.DataFrame, labels: pd.DataFrame, title: str) -> None:
    ax.set(
        xlim=(0, len(stages)),
        ylim=(len(labels), 0),
        xticks=np.arange(len(stages)) + 0.5,
        yticks=labels["row"] + 0.5,
        title=title,
        xlabel="Stage",
    )
    ax.set_xticklabels(stages["stage"], fontsize=6)


def _support_figure(data: pd.DataFrame) -> Figure:
    heights = [data.loc[data["dataset"] == d, "row"].max() + 3 for d in DATASETS]
    fig = plt.figure(figsize=(11, 1.5 + 0.13 * sum(heights)), layout="constrained")
    grid = fig.add_gridspec(len(DATASETS), 2, height_ratios=heights, width_ratios=[3, 2])
    for index, dataset in enumerate(DATASETS):
        group = data.loc[data["dataset"] == dataset]
        cells, side = fig.add_subplot(grid[index, 0]), fig.add_subplot(grid[index, 1])
        cells.set_gid(f"support_{dataset}")
        side.set_gid(f"fitted_{dataset}")
        stages = group.drop_duplicates("column").sort_values("column")
        labels = group.drop_duplicates("row").sort_values("row")
        for row in group.itertuples(index=False):
            cells.add_patch(
                Rectangle(
                    (row.column, row.row),
                    1,
                    1,
                    facecolor=TIER_FILL[row.tier],
                    edgecolor="0.8",
                    gid=f"node_{row.node_id}",
                )
            )
            cells.text(
                row.column + 0.5,
                row.row + 0.5,
                str(row.n_exact_embryos),
                ha="center",
                va="center",
                fontsize=5,
                color="white" if row.tier in ("A", "B") else "black",
                gid=f"embryos_{row.node_id}",
            )
            fitted = "" if np.isnan(row.fitted_libraries) else f"{row.fitted_libraries:g}"
            side.add_patch(
                Rectangle((row.column, row.row), 1, 1, facecolor="#f4f4f4", edgecolor="0.8")
            )
            side.text(
                row.column + 0.5,
                row.row + 0.5,
                fitted,
                ha="center",
                va="center",
                fontsize=5,
                gid=f"fitted_{row.node_id}",
            )
        for stage in stages.loc[stages["in_fill_range"]].itertuples(index=False):
            for ax in (cells, side):
                ax.add_patch(
                    Rectangle(
                        (stage.column, 0),
                        1,
                        len(labels),
                        fill=False,
                        edgecolor="#c0392b",
                        linewidth=1.2,
                        gid=f"fill_{stage.stage}",
                    )
                )
        _grid_axes(
            cells, stages, labels, f"{DATASET_NAMES[dataset]} own nodes: tier, exact embryos"
        )
        cells.set_yticklabels(labels["label_set"], fontsize=4)
        _grid_axes(side, stages, labels, FITTED_COLUMN[dataset])
        side.set_yticklabels([])
    fig.legend(
        handles=[
            *(Patch(facecolor=c, edgecolor="0.6", label=f"tier {t}") for t, c in TIER_FILL.items()),
            Patch(fill=False, edgecolor="#c0392b", label="stage inside the fill range"),
        ],
        loc="outside lower center",
        ncols=5,
        fontsize=7,
    )
    return fig


# --- figure 2: relations


def _relation_data(nodes: pd.DataFrame, relations: pd.DataFrame) -> pd.DataFrame:
    counts = relations.groupby(
        ["source_dataset", "source_label_set", "target_dataset", "relation"]
    ).size()
    rows = []
    for source, target in PAIRS:
        for node in nodes.loc[nodes["dataset"] == source].itertuples(index=False):
            for relation in atlas2.RELATION_TYPES:
                key = (source, node.label_set, target, relation)
                rows.append(
                    {
                        "pair": f"{source}_{target}",
                        "stage": node.stage,
                        "founder": node.founder,
                        "relation": relation,
                        "node_id": node.node_id,
                        "n_relations": int(counts.get(key, 0)),
                    }
                )
    per_node = pd.DataFrame(rows)
    result = (
        per_node.groupby(["pair", "stage", "founder", "relation"], sort=False)
        .agg(n_nodes=("node_id", "nunique"), n_relations=("n_relations", "sum"))
        .reset_index()
    )
    result["_stage"] = result["stage"].map(stage_sort_key)
    result["_founder"] = _founder_rank(result["founder"])
    result["_pair"] = result["pair"].map([f"{s}_{t}" for s, t in PAIRS].index)
    result["_relation"] = result["relation"].map(atlas2.RELATION_TYPES.index)
    return result.sort_values(["_pair", "_stage", "_founder", "_relation"], ignore_index=True)[
        ["pair", "stage", "founder", "relation", "n_nodes", "n_relations"]
    ]


def _flag_names(nodes: pd.DataFrame, source: str, flag: str) -> str:
    chosen = nodes.loc[(nodes["dataset"] == source) & (nodes[flag] == "true")]
    if chosen.empty:
        return "none"
    stages = chosen.groupby("label_set", sort=True)["stage"].agg(
        lambda s: ", ".join(sorted(s, key=stage_sort_key))
    )
    return "; ".join(f"{label} ({stage})" for label, stage in stages.items())


def _relation_figure(data: pd.DataFrame, nodes: pd.DataFrame) -> tuple[Figure, str]:
    fig, axes = plt.subplots(
        len(PAIRS), 1, figsize=(12, 3.2 * len(PAIRS)), layout="constrained", squeeze=False
    )
    caption = (
        "Bars: relation rows of each source node, summed per stage and founder; colour: "
        "relation type. A source label set at several stages counts once per node.\n"
        "Filters: none; every own node and every relation row. Table sorted by pair, stage, "
        "founder (lineage order), relation type.\n"
    )
    for ax, (source, target) in zip(axes[:, 0], PAIRS, strict=True):
        ax.set_gid(f"relations_{source}_{target}")
        pair = data.loc[data["pair"] == f"{source}_{target}"]
        groups = pair[["stage", "founder"]].drop_duplicates()
        names = [f"{s}|{f}" for s, f in groups.itertuples(index=False)]
        bottom = np.zeros(len(groups))
        for relation in atlas2.RELATION_TYPES:
            heights = (
                pair.loc[pair["relation"] == relation]
                .set_index(["stage", "founder"])["n_relations"]
                .reindex(pd.MultiIndex.from_frame(groups), fill_value=0)
                .to_numpy()
            )
            ax.bar(names, heights, bottom=bottom, color=RELATION_COLORS[relation], label=relation)
            bottom += heights
        if bottom.max(initial=0) > 0:
            ax.set_ylim(0, HEADROOM * bottom.max())
        ax.set(
            title=f"{DATASET_NAMES[source]} → {DATASET_NAMES[target]}",
            ylabel="relation rows",
        )
        ax.tick_params(axis="x", labelrotation=90, labelsize=6)
        intermediate, no_relation = PAIR_FLAGS[(source, target)]
        caption += (
            f"intermediate, {DATASET_NAMES[source]} → {DATASET_NAMES[target]}: "
            f"{_flag_names(nodes, source, intermediate)}\n"
            f"no_relation, {DATASET_NAMES[source]} → {DATASET_NAMES[target]}: "
            f"{_flag_names(nodes, source, no_relation)}\n"
        )
    fig.legend(
        handles=[Patch(color=RELATION_COLORS[r], label=r) for r in atlas2.RELATION_TYPES],
        loc="outside lower center",
        ncols=8,
        fontsize=7,
    )
    return fig, caption


# --- figure 3: selected genes


def _positions(nodes: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Return x, x_lo, x_hi and the position kind for a dataset's nodes on its own windows."""
    own = nodes.loc[nodes["dataset"] == dataset]
    lo, hi = _number(own["window_lo"]), _number(own["window_hi"])
    two = own["stage"] == TWO_CELL[dataset]
    if not two.any():
        raise DataContractError(f"{dataset} has no 2-cell node to place the 1-cell node by")
    if np.isnan(lo).any() or np.isnan(hi).any():
        raise DataContractError(f"{dataset}: a window bound is missing")
    two_lo, two_hi = lo[two].iloc[0], hi[two].iloc[0]
    one_cell = (own["stage"] == ONE_CELL[dataset]) & np.isneginf(lo)
    if (np.isinf(lo) & ~one_cell).any() or np.isinf(hi).any():
        raise DataContractError(f"{dataset}: an open window other than the 1-cell window")
    # The midpoint is taken only where both bounds are finite; the 1-cell x is categorical.
    x = pd.Series(two_lo - (two_hi - two_lo), index=own.index)
    x[~one_cell] = (lo[~one_cell] + hi[~one_cell]) / 2
    return pd.DataFrame(
        {
            "node_id": own["node_id"],
            "founder": own["founder"],
            "label_set": own["label_set"],
            "stage": own["stage"],
            "x": x,
            "x_lo": lo.where(~one_cell, np.nan),
            "x_hi": hi,
            "position": np.where(one_cell, "categorical_1cell", "window_midpoint"),
        }
    ).set_index("node_id")


def _wbgenes(var: pd.DataFrame) -> dict[str, str]:
    """Map each selected gene's short name to its one WBGene id in the scaffold."""
    short = var["large_elegans_gene_short_name"].astype(str).to_numpy()
    wbgenes = {}
    for name in GENES:
        matches = np.flatnonzero(short == name)
        if not len(matches):
            raise DataContractError(f"gene name not found: {name}")
        if len(matches) > 1:
            raise DataContractError(f"gene name not unique: {name}")
        wbgenes[name] = str(var.index[matches[0]])
    return wbgenes


def _gene_columns(data: anndata.AnnData, wbgene: str) -> int | None:
    matches = np.flatnonzero(data.var_names.to_numpy() == wbgene)
    if len(matches) > 1:
        raise DataContractError(f"gene repeated in var: {wbgene}")
    return int(matches[0]) if len(matches) else None


def _scaffold_points(scaffold: anndata.AnnData, column: int) -> pd.DataFrame:
    obs = scaffold.obs
    tier_c = obs["tier"].astype(str).to_numpy() == "C"
    return pd.DataFrame(
        {
            "node_id": obs.index.astype(str),
            "founder": obs["founder"].astype(str).to_numpy(),
            "label_set": obs["label_set"].astype(str).to_numpy(),
            "x": obs["time_median"].astype(float).to_numpy(),
            "value": np.asarray(scaffold.X[:, column]).ravel(),
            "se": np.where(tier_c, np.nan, np.asarray(scaffold.layers["se"][:, column]).ravel()),
            "hollow": tier_c,
        }
    )


def _check_scaffold(scaffold: anndata.AnnData, edges: pd.DataFrame) -> None:
    founders = scaffold.obs["founder"].astype(str)
    unknown = sorted(set(founders) - set(CLADES))
    if unknown:
        raise DataContractError(f"scaffold founder outside {CLADES}: {unknown}")
    ids = pd.Series(founders.to_numpy(), index=scaffold.obs_names.astype(str))
    ends = edges[["from_node", "to_node"]]
    if not ends.isin(ids.index).all().all():
        raise DataContractError("a persistence edge ends outside the scaffold")
    if (ids[ends["from_node"]].to_numpy() != ids[ends["to_node"]].to_numpy()).any():
        raise DataContractError("a persistence edge joins two founders")


def _draw_points(ax: plt.Axes, points: pd.DataFrame, marker: str, size: float, gid: str) -> None:
    for founder, group in points.groupby("founder", sort=False):
        color = COLORS[founder]
        for hollow, face in ((False, color), (True, "none")):
            part = group.loc[group["hollow"] == hollow]
            if part.empty:
                continue
            ax.errorbar(
                part["x"],
                part["value"],
                yerr=part["se"].where(np.isfinite(part["se"])),
                fmt=marker,
                color=color,
                markerfacecolor=face,
                markersize=size,
                linewidth=0.7,
                linestyle="none",
                alpha=ALPHA,
                label=f"{gid}|{founder}|{'hollow' if hollow else 'solid'}",
            )


def _span(points: pd.DataFrame) -> float:
    """Return the x span of drawn rows, from the leftmost node to the last window end."""
    return float(points["x_hi"].max() - points["x"].min()) if len(points) else 0.0


def _window_bars(ax: plt.Axes, points: pd.DataFrame, gid: str, span: float) -> None:
    for row in points.itertuples(index=False):
        color = COLORS[row.founder]
        if row.position == "categorical_1cell":
            # drawn only; the table keeps x
            stub = row.x - min((row.x_hi - row.x) / 2, STUB * span)
            ax.plot([stub, row.x_hi], [row.value] * 2, color=color, linewidth=0.6, alpha=0.6,
                    gid=f"{gid}|window|{row.node_id}")  # fmt: skip
            ax.plot(stub, row.value, marker="<", color=color, markersize=4, alpha=0.6,
                    gid=f"{gid}|open|{row.node_id}")  # fmt: skip
        else:
            ax.plot([row.x_lo, row.x_hi], [row.value] * 2, color=color, linewidth=0.6, alpha=0.6,
                    gid=f"{gid}|window|{row.node_id}")  # fmt: skip


def _one_cell_tick(ax: plt.Axes, points: pd.DataFrame) -> None:
    """Label the 1-cell column at the axis end farther from its drawn values."""
    one = points.loc[points["position"] == "categorical_1cell"]
    if one.empty:
        return
    low, high = ax.get_ylim()
    values = one["value"].to_numpy(dtype=float)
    share = (values - low) / (high - low)
    top = 1 - share.max() >= share.min()
    # If the chosen end is crowded, widen the axis on that side so the label has room.
    if top and 1 - share.max() < LABEL_ROOM:
        ax.set_ylim(low, (values.max() - LABEL_ROOM * low) / (1 - LABEL_ROOM))
    elif not top and share.min() < LABEL_ROOM:
        ax.set_ylim((values.min() - LABEL_ROOM * high) / (1 - LABEL_ROOM), high)
    ax.annotate(
        ONE_CELL_LABEL,
        (one["x"].iloc[0], 1 if top else 0),
        xycoords=("data", "axes fraction"),
        xytext=(0, -4 if top else 4),
        textcoords="offset points",
        fontsize=6,
        rotation=90,
        ha="center",
        va="top" if top else "bottom",
        gid="one_cell_label",
    )


def _no_map(ax: plt.Axes, text: str) -> None:
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes, gid="no_map")
    ax.set_xticks([])
    ax.set_yticks([])


def _panel_a(
    axes: list[plt.Axes], scaffold: anndata.AnnData, edges: pd.DataFrame, column: int
) -> tuple[pd.DataFrame, str]:
    """Draw step-1 figure 5 for one gene: one panel per founder (spec r5.1 E1)."""
    points = _scaffold_points(scaffold, column)
    obs = scaffold.obs.assign(founder=scaffold.obs["founder"].astype(str))
    by_id = points.set_index("node_id")
    e_nodes = obs.loc[obs["founder"] == "E"]
    if e_nodes.empty:
        caption = "E has no node. "
    else:
        caption = (
            f"E has {e_nodes['label_set'].astype(str).nunique()} label sets and no cell before "
            f"{e_nodes['time_min'].astype(float).min():g} minutes. "
        )
    caption += "Founder-wide panels dilute genes of sub-lineages.\n"
    for founder, ax in zip(CLADES, axes, strict=True):
        ax.set_gid(f"a|{founder}")
        group = points.loc[points["founder"] == founder]
        members = obs.loc[obs["founder"] == founder]
        own_edges = edges.loc[edges["from_node"].isin(group["node_id"])]
        caption += (
            f"nodes_{founder}: {len(group)}; cells_{founder}: "
            f"{members['n_cells'].astype(int).sum()}; edges_{founder}: {len(own_edges)}\n"
        )
        ax.set_title(f"(a) {founder}", fontsize=9)
        if group.empty:
            ax.text(0.5, 0.5, "no node", ha="center", va="center", transform=ax.transAxes)
            continue
        color = COLORS[founder]
        for edge in own_edges.itertuples(index=False):
            pair = by_id.loc[[edge.from_node, edge.to_node]]
            ax.plot(pair["x"], pair["value"], ":" if edge.bins_skipped else "-", color=color,
                    linewidth=0.65, alpha=0.45, gid=f"edge|{edge.edge_id}")  # fmt: skip
        _draw_points(ax, group, "o", 3.0, "a")
        first = members["bin_start"].astype(float).min()
        ax.axvline(first, color="0.55", linestyle="--", linewidth=0.75, gid=f"first_bin|{founder}")
        ax.set_xlabel("Large time, median (min)", fontsize=7)
    axes[0].set_ylabel("log1p CP10k")
    table = points.assign(panel="a", dataset="large", method="scaffold", drawn=True)
    return table, caption


def _gene(
    name: str,
    wbgene: str,
    scaffold: anndata.AnnData,
    edges: pd.DataFrame,
    nodes: pd.DataFrame,
    sources: dict[str, anndata.AnnData],
    corrected: dict[str, anndata.AnnData],
    positions: dict[str, pd.DataFrame],
) -> tuple[Figure, pd.DataFrame, str]:
    fig = plt.figure(figsize=(17, 8), layout="constrained")
    grid = fig.add_gridspec(2, 15)
    top = [fig.add_subplot(grid[0, 3 * i : 3 * i + 3]) for i in range(len(CLADES))]
    for ax in top[1:]:
        ax.sharex(top[0])
        ax.sharey(top[0])
    bottom = [fig.add_subplot(grid[1, 5 * i : 5 * i + 5]) for i in range(3)]
    fig.suptitle(f"{name} ({wbgene})")
    tables, notes = [], []

    table_a, caption_a = _panel_a(top, scaffold, edges, _gene_columns(scaffold, wbgene))
    tables.append(table_a)

    # (b) Cole source values on Cole's windows
    ax = bottom[0]
    ax.set_gid("b")
    column = _gene_columns(sources["cole"], wbgene)
    if column is None:
        _no_map(ax, "not in the Cole genes")
        notes.append("Cole has no column for this gene.")
    else:
        source = sources["cole"]
        points = positions["cole"].loc[source.obs_names].reset_index()
        points["value"] = np.asarray(source.X[:, column]).ravel()
        points["se"] = np.asarray(source.layers["se"][:, column]).ravel()
        points["hollow"] = False
        points["drawn"] = np.isfinite(points["value"])
        drawn = points.loc[points["drawn"]]
        _window_bars(ax, drawn, "b", _span(drawn))
        _draw_points(ax, drawn, "o", 3.5, "b")
        _one_cell_tick(ax, drawn)
        tables.append(points.assign(panel="b", dataset="cole", method="source"))
    ax.set(title="(b) Cole own nodes", xlabel="Stage window midpoint, S6 clock (min)",
           ylabel="Cole log1p CP10k")  # fmt: skip

    # (c) Cole on Large, (d) Tintori on Cole
    for ax, segment, label in ((bottom[1], "cl", "(c) Cole on Large"),
                               (bottom[2], "tc", "(d) Tintori on Cole")):  # fmt: skip
        panel = "c" if segment == "cl" else "d"
        ax.set_gid(panel)
        dataset, _ = CORRECTED[segment]
        data = corrected[segment]
        column = _gene_columns(data, wbgene)
        ax.set(title=label, xlabel="Stage window midpoint, S6 clock (min)")
        if column is None:
            _no_map(ax, f"no map in `{segment}`")
            notes.append(f"no map in `{segment}`.")
            continue
        base = positions[dataset].loc[data.obs_names].reset_index()
        filled = data.obs["fill_status"].astype(str).to_numpy() == "filled"
        distance = np.asarray(data.layers["d"][:, column]).ravel()
        se = np.asarray(data.layers["se_scaled"][:, column]).ravel()
        drawn_rows = {}
        for method, _, _ in METHODS:
            points = base.assign(
                value=np.asarray(data.layers[method][:, column]).ravel(),
                se=se,
                hollow=np.isfinite(distance) & (distance != 0),
                d=distance,
                filled=filled,
            )
            points["drawn"] = points["filled"] & np.isfinite(points["value"])
            drawn_rows[method] = points.loc[points["drawn"]]
            tables.append(points.assign(panel=panel, dataset=dataset, method=method))
        span = _span(pd.concat(drawn_rows.values()))
        for method, marker, size in METHODS:
            _window_bars(ax, drawn_rows[method], f"{panel}|{method}", span)
            _draw_points(ax, drawn_rows[method], marker, size, f"{panel}|{method}")
        _one_cell_tick(ax, pd.concat(drawn_rows.values()))
        ax.set_ylabel("Large scale" if segment == "cl" else "Cole scale")
    fig.legend(
        handles=[
            Line2D([], [], marker="o", color="0.4", linestyle="none",
                   label="B1, source or scaffold value"),
            Line2D([], [], marker="s", color="0.4", markersize=3, linestyle="none",
                   label="B1g (smaller square, same x as B1)"),
            Line2D([], [], marker="o", markerfacecolor="none", color="0.4", linestyle="none",
                   label="hollow: tier C in (a); d ≠ 0 in (c), (d)"),
            Line2D([], [], color="0.4", linestyle="-", label="persistence edge"),
            Line2D([], [], color="0.4", linestyle=":", label="persistence edge, bins skipped"),
            Line2D([], [], color="0.55", linestyle="--", label="first occupied bin"),
            *(Patch(color=FOUNDER_COLORS[f], label=f) for f in FOUNDER_COLORS),
            Patch(color=COLORS["P0"], label="P0–P4, EMS, Z2/Z3"),
        ],
        loc="outside lower center",
        ncols=6,
        fontsize=7,
    )  # fmt: skip
    caption = (
        "(a) Step 1's figure 5 for this gene: one panel per founder; tier A or B node values with "
        "SE bars, tier C hollow with no SE, against Large's smoothed time; nodes joined along "
        "persistence edges (dotted where bins are skipped); dashed line: the founder's first "
        "occupied bin.\n"
        + LARGE_CAPTION
        + caption_a
        + "(b) Cole own-node main values against the stage-window midpoint, with the window as a "
        "horizontal bar. (c), (d) corrected values at the same midpoints, with the same window "
        "bars: B1 large circles and B1g small squares, at the same x and each at its own value; "
        "hollow where d ≠ 0. Vertical bars: the source SE in (b), `se_scaled` in (c), (d).\n"
        f"The 1-cell node sits at a fixed position left of the 2-cell node, at the 2-cell "
        f'window\'s lower bound minus its width, with a bar open to the left: "{ONE_CELL_LABEL}". '
        "The label sits at the axis end farther from the 1-cell values; where that end is "
        "crowded, the y axis is widened on that side. Left of the 1-cell marker, the bar "
        "extends by the smaller of half the distance from the marker to the window's upper "
        "bound and a tenth of the panel's x span.\n"
        "Filters: (a) every scaffold node; (b) rows with a finite value; (c), (d) filled rows "
        "with a finite value. The table keeps every row; `drawn` marks the drawn ones. Table "
        "sorted by panel (a, b, c, d), then method (B1, B1g), then the row order of the file.\n"
        + SE_NOTE
        + NO_MAP_NOTE
        + f"Panels (b)–(d): {COLE_SOURCE}\n"
        + DISPLAY_NOTE
        + "".join(f"{note}\n" for note in notes)
    )
    columns = ["panel", "dataset", "method", "node_id", "founder", "label_set", "stage",
               "position", "x", "x_lo", "x_hi", "value", "se", "d", "filled", "hollow",
               "drawn"]  # fmt: skip
    table = pd.concat(tables, ignore_index=True).reindex(columns=columns)
    for flag in ("filled", "hollow", "drawn"):
        table[flag] = table[flag].astype("boolean")
    return fig, table, caption


def run_figures(output_dir: Path, runs_dir: Path, figures_dir: Path) -> Path:
    """Render the step-2 figures from hash-verified outputs.

    Parameters
    ----------
    output_dir, runs_dir, figures_dir : Path
        Step-2 output, run-record and figure directories.

    Returns
    -------
    Path
        Finished record of the figure run.

    Raises
    ------
    DataContractError
        If the figure folder exists, a record does not parse, a hash or link check fails, a
        founder is unknown, a persistence edge is malformed, or a selected gene is missing or
        repeated in the scaffold.
    OSError
        If file reads or writes fail.

    Notes
    -----
    Atlas v1 step 2 spec r5 §6 with errata r5.1 and r5.2 defines the figures, captions and tables.
    """
    output_dir, runs_dir, figures_dir = (
        Path(p).resolve() for p in (output_dir, runs_dir, figures_dir)
    )
    if figures_dir.exists():
        raise DataContractError(f"figures folder exists: {figures_dir}")
    record_path, record, files = _step2_record(output_dir, runs_dir)
    step1, record_field = _scaffold(record, record_path)
    _check_uns(files, step1, record_field)
    run = start_run(
        FIGURES_SCRIPT,
        {
            "matplotlib": matplotlib.__version__,
            "dpi": DPI,
            "genes": list(GENES),
            "one_cell_position": "2-cell window lower bound minus the 2-cell window width",
            "figure_3a": FIGURE_3A,
            "cole_source": COLE_SOURCE,
        },
    )
    for name in OUTPUT_FILES:
        run.add_input(files[name])
    run.add_input(record_path)
    for key in ("scaffold", "nodes", "step1", "edges"):
        run.add_input(*step1[key])

    nodes = _read(files["own_nodes.tsv"])
    relations = _read(files["relations.tsv"])
    scaffold = anndata.read_h5ad(step1["scaffold"][0])
    edges = _read(step1["edges"][0])
    edges["bins_skipped"] = edges["bins_skipped"].astype(int)
    _check_scaffold(scaffold, edges)
    wbgenes = _wbgenes(scaffold.var)
    _founder_rank(nodes["founder"])
    positions = {d: _positions(nodes, d) for d in DATASETS}  # checked before any file is written
    sources = {d: anndata.read_h5ad(files[f"{d}_nodes.h5ad"]) for d in DATASETS}
    corrected = {s: anndata.read_h5ad(files[name]) for s, (_, name) in CORRECTED.items()}

    figures_dir.mkdir(parents=True)
    support = _support_data(nodes)
    files_out = _save(
        figures_dir,
        "fig1_support",
        _support_figure(support),
        support,
        "Left grid, cell colour: tier (A, B, C, none); number: exact embryos. Right grid: "
        "fitted libraries per node (cl_n_fitted_libraries for Cole, tc_n_fitted_libraries for "
        "Tintori), same rows and stage columns. Red outline: stages inside the fill range "
        "(cl 15, 28, 51; tc 1- to 8-cell).\n"
        "Filters: none; every own node. Rows: label sets by founder (lineage order), depth, "
        "then text. Table sorted by dataset, row, column.\n",
    )
    relation = _relation_data(nodes, relations)
    fig, caption = _relation_figure(relation, nodes)
    files_out.extend(_save(figures_dir, "fig2_relations", fig, relation, caption))
    for name, wbgene in wbgenes.items():
        fig, table, caption = _gene(
            name, wbgene, scaffold, edges, nodes, sources, corrected, positions
        )
        files_out.extend(_save(figures_dir, f"fig3_{name}", fig, table, caption))
    for path in files_out:
        run.add_output(path)
    return run.finish(runs_dir)


if __name__ == "__main__":
    run_figures(
        DERIVED_DIR / "atlas_v1_step2",
        RUNS_DIR,
        PROJECT_ROOT / "docs/reviews/figures/atlas-v1-step2",
    )
