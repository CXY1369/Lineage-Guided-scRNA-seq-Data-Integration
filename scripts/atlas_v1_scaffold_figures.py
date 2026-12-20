"""Render the five atlas v1 step 1 figure families."""

from __future__ import annotations

import json
from pathlib import Path

import anndata
import matplotlib
import numpy as np
import pandas as pd

from lgi import atlas
from lgi.errors import DataContractError
from lgi.paths import DERIVED_DIR, PROJECT_ROOT, RUNS_DIR
from lgi.provenance import sha256_file, start_run
from lgi.tables import write_tsv

if __package__:
    from scripts.atlas_v1_scaffold import NODE_FILE, OUTPUT_FILES, _read_tables
else:
    from atlas_v1_scaffold import NODE_FILE, OUTPUT_FILES, _read_tables

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

FOUNDERS = ("AB", "MS", "C", "D", "E")
FOUNDER_COLORS = dict(
    zip(FOUNDERS, ("#276493", "#be5b39", "#27816d", "#7a5fa6", "#9c750c"), strict=True)
)
TIER_COLORS = {"A": "#225e96", "B": "#67a7c5", "C": "#d2dadd"}
PERSISTENCE_STYLES = {"-": "persistence", ":": "persistence, bins skipped"}
GRAPH_STYLES = {**PERSISTENCE_STYLES, "--": "division link (most-populated bins)"}
GENES = (
    "end-1",
    "end-3",
    "elt-2",
    "elt-7",
    "med-1",
    "med-2",
    "tbx-35",
    "ceh-51",
    "pal-1",
    "hlh-1",
    "pha-4",
    "elt-1",
    "lin-26",
    "nhr-25",
)
DPI = 200
CAPTION = (
    "Data are from Large 2025 embryonic single-cell RNA-seq.\n"
    "Cells are QC-passing lineage observations with finite smoothed time in (0, 400] minutes.\n"
    "Bin convention [start, start + 50), last bin closed.\n"
    "Large's smoothed time is compressed and shifted early and moves in 10-minute steps there. "
    "A bin is a label of that estimate, not a measured age.\n"
)
DIVISION_NOTE = "Division links are drawn between most-populated bins, not division times.\n"


def _scaffold_record(output_dir: Path, runs_dir: Path) -> tuple[Path, dict[Path, str]]:
    paths = [output_dir / name for name in OUTPUT_FILES]
    recorded = {
        str(path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path): path
        for path in paths
    }
    matches = []
    if runs_dir.is_dir():
        for path in sorted(runs_dir.glob("*_atlas_v1_scaffold.json")):
            outputs = json.loads(path.read_text(encoding="utf-8"))["outputs"]
            if {item["path"] for item in outputs} == set(recorded):
                matches.append((path, outputs))
    if not matches:
        raise DataContractError(f"no scaffold run record for {output_dir}")
    if len(matches) > 1:
        raise DataContractError(f"several scaffold run records for {output_dir}")
    path, outputs = matches[0]
    hashes = {recorded[item["path"]]: item["sha256"] for item in outputs}
    for file, digest in hashes.items():
        if not file.is_file() or sha256_file(file) != digest:
            raise DataContractError(f"output hash mismatch: {file}")
    return path, hashes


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


def _support_data(nodes: pd.DataFrame) -> pd.DataFrame:
    ordered = []
    for founder in FOUNDERS:
        group = nodes.loc[nodes["founder"] == founder].sort_values(["generation", "label_set"])
        labels = group["label_set"].drop_duplicates().tolist()
        ordered.append(
            group.assign(
                row=group["label_set"].map(dict(zip(labels, range(len(labels)), strict=True)))
            )
        )
    columns = [
        "founder",
        "row",
        "label_set",
        "generation",
        "bin_start",
        "node_id",
        "tier",
        "n_cells",
        "min_cells_per_batch",
    ]
    result = pd.concat(ordered, ignore_index=True)[columns]
    result["row"] = result["row"].astype("int64")
    return result.sort_values(
        ["founder", "row", "bin_start"],
        key=lambda s: s.map(FOUNDERS.index) if s.name == "founder" else s,
    )


def _empty_panel(axis: plt.Axes, founder: str) -> None:
    axis.set_title(founder)
    axis.text(0.5, 0.5, "no nodes", ha="center", va="center", transform=axis.transAxes)
    axis.set_axis_off()


def _line_key(styles: dict[str, str]) -> list[Line2D]:
    return [
        Line2D([], [], linestyle=style, color="0.45", label=name) for style, name in styles.items()
    ]


def _hollow_key(label: str) -> Line2D:
    return Line2D(
        [], [], marker="o", markerfacecolor="none", color="0.45", linestyle="none", label=label
    )


def _support_figure(data: pd.DataFrame) -> Figure:
    heights = [max(2, data.loc[data["founder"] == f, "row"].nunique()) for f in FOUNDERS]
    fig, grid = plt.subplots(
        len(FOUNDERS) + 1,
        2,
        layout="constrained",
        figsize=(12, max(8, 0.19 * (sum(heights) + 4))),
        gridspec_kw={"height_ratios": [1.2, *heights]},
    )
    tier_key_ax, depth_key_ax = grid[0]
    axes = grid[1:]
    bins = np.arange(0, atlas.ATLAS_T_MAX, atlas.ATLAS_BIN)
    depth_max = max(1, data["min_cells_per_batch"].max())
    tier_map = {tier: i for i, tier in enumerate(TIER_COLORS)}
    show_key = True
    for founder, (support_ax, depth_ax) in zip(FOUNDERS, axes, strict=True):
        group = data.loc[data["founder"] == founder]
        if group.empty:
            _empty_panel(support_ax, founder)
            _empty_panel(depth_ax, founder)
            continue
        labels = group["label_set"].drop_duplicates().tolist()
        tiers = np.full((len(labels), len(bins)), np.nan)
        floor = tiers.copy()
        for row in group.itertuples(index=False):
            col = int(row.bin_start / atlas.ATLAS_BIN)
            tiers[row.row, col] = tier_map[row.tier]
            floor[row.row, col] = row.min_cells_per_batch
            support_ax.text(
                col,
                row.row,
                str(row.n_cells),
                ha="center",
                va="center",
                fontsize=6,
                color="white" if row.tier == "A" else "black",
            )
        support_ax.imshow(
            tiers,
            aspect="auto",
            cmap=matplotlib.colors.ListedColormap(list(TIER_COLORS.values())),
            interpolation="nearest",
            vmin=0,
            vmax=3,
        )
        image = depth_ax.imshow(
            floor,
            aspect="auto",
            cmap="viridis",
            interpolation="nearest",
            vmin=1,
            vmax=max(2, depth_max),
        )
        support_ax.set_title(f"{founder} · Tier and cell count", loc="left")
        if show_key:
            tier_key_ax.axis("off")
            tier_key_ax.legend(
                handles=[Patch(facecolor=color, label=tier) for tier, color in TIER_COLORS.items()],
                loc="center",
                ncols=3,
                fontsize=8,
                title="Tier",
                title_fontsize=8,
            )
            colorbar = fig.colorbar(
                image,
                cax=depth_key_ax,
                orientation="horizontal",
                label="Minimum cells per batch (one scale for all panels)",
            )
            colorbar.locator = matplotlib.ticker.MaxNLocator(integer=True)
            colorbar.update_ticks()
            show_key = False
        depth_ax.set_title(f"{founder} · Batch floor")
        for ax in (support_ax, depth_ax):
            ax.set_xticks(np.arange(len(bins)), bins.astype(int))
            ax.set_yticks(np.arange(len(labels)), labels, fontsize=6)
    return fig


def _graph_data(support: pd.DataFrame, edges: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    position = {}
    rows = []
    offset = 0
    for founder in FOUNDERS:
        group = support.loc[support["founder"] == founder]
        for row in group.itertuples(index=False):
            position[row.node_id] = (row.bin_start, row.row + offset, founder)
            rows.append(
                (
                    "node",
                    row.node_id,
                    founder,
                    row.bin_start,
                    row.row + offset,
                    None,
                    None,
                    row.n_cells,
                    row.tier,
                    None,
                )
            )
        offset += group["row"].nunique()
    rows.sort(key=lambda row: row[1])
    for kind, frame, id_col, start, end in (
        ("persistence", edges, "edge_id", "from_node", "to_node"),
        ("division", links, "link_id", "modal_from_node", "modal_to_node"),
    ):
        for row in frame.sort_values(id_col).itertuples(index=False):
            x, y, founder = position[getattr(row, start)]
            x_to, y_to, _ = position[getattr(row, end)]
            rows.append(
                (
                    kind,
                    getattr(row, id_col),
                    founder,
                    x,
                    y,
                    x_to,
                    y_to,
                    None,
                    None,
                    getattr(row, "bins_skipped", None),
                )
            )
    data = pd.DataFrame(
        rows,
        columns=[
            "kind",
            "id",
            "founder",
            "x",
            "y",
            "x_to",
            "y_to",
            "n_cells",
            "tier",
            "bins_skipped",
        ],
    )
    return data.astype({"y_to": "Int64", "n_cells": "Int64", "bins_skipped": "Int64"})


def _graph_figure(
    data: pd.DataFrame, nodes: pd.DataFrame, links: pd.DataFrame
) -> tuple[Figure, str]:
    fig, ax = plt.subplots(figsize=(9, 10), layout="constrained")
    for row in data.loc[data["kind"] != "node"].itertuples(index=False):
        linestyle = "--" if row.kind == "division" else ":" if row.bins_skipped else "-"
        ax.plot(
            (row.x, row.x_to),
            (row.y, row.y_to),
            linestyle,
            color="0.45",
            alpha=0.45,
            linewidth=0.65,
        )
    points = data.loc[data["kind"] == "node"]
    for tier, group in points.groupby("tier"):
        ax.scatter(
            group["x"],
            group["y"],
            s=8 + 3 * np.sqrt(group["n_cells"].astype(float)),
            c=TIER_COLORS[tier],
        )
    marker = points.groupby("founder", sort=False)["y"].median()
    ax.set_yticks(marker, marker.index)
    ax.set(xlabel="Bin start (min)", ylabel="Founder and label-set order")
    ax.invert_yaxis()
    tiers = [
        Line2D([], [], marker="o", color=color, linestyle="none", label=tier)
        for tier, color in TIER_COLORS.items()
    ]
    fig.legend(handles=[*tiers, *_line_key(GRAPH_STYLES)], loc="outside lower center", ncols=3)
    caption = (
        "Marker colour: tier; marker size: cells. Solid lines: persistence edges; "
        "dotted: persistence edges that skip bins; dashed: division links.\n"
        + DIVISION_NOTE
        + "The picture is not a graph to walk along.\n"
    )
    for projection in ("modal", "design"):
        shift = links[f"{projection}_bin_shift"]
        for value, key in ((-1, "backward"), (0, "same_bin"), (1, "forward")):
            caption += f"{projection}_{key}: {(np.sign(shift) == value).sum()}\n"
    modal = (
        nodes.sort_values(["n_cells", "bin_start"], ascending=[False, True])
        .drop_duplicates("label_set")
        .set_index("label_set")["bin_start"]
    )
    caption += f"parent_not_seen: {(~links['parent_seen_by_child_first_bin']).sum()}\n"
    before = (nodes["bin_start"] < nodes["label_set"].map(modal)).sum()
    return fig, caption + f"nodes_before_modal_bin: {before}\n"


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.all(a == a[0]) or np.all(b == b[0]):
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def _components(
    nodes: pd.DataFrame,
    data: anndata.AnnData,
    edges: pd.DataFrame,
    links: pd.DataFrame,
) -> tuple[Figure, pd.DataFrame, str]:
    in_basis = nodes["tier"].isin(("A", "B")).to_numpy()
    if not in_basis.any():
        raise DataContractError("rank below k: no tier A or B nodes")
    fit_nodes = nodes.loc[in_basis]
    founders = fit_nodes["founder"].value_counts()
    row_weights = 1 / (len(founders) * fit_nodes["founder"].map(founders).to_numpy())
    panels, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    parts = []
    caption = (
        "Colour: founder. Filled markers: tier A or B (in the basis); hollow markers: tier C "
        "(projected, not in the basis). Solid lines: persistence edges; "
        "dotted: persistence edges that skip bins; dashed: division links.\n"
        + DIVISION_NOTE
        + "Distances and edges are not calibrated trajectories.\n"
    )
    paths = [
        (row.from_node, row.to_node, ":" if row.bins_skipped else "-")
        for row in edges.itertuples(index=False)
    ]
    paths.extend(
        (row.modal_from_node, row.modal_to_node, "--") for row in links.itertuples(index=False)
    )
    indices = dict(zip(nodes["node_id"], range(len(nodes)), strict=True))
    for row_axes, name, weights in zip(
        axes,
        ("weighted", "unweighted"),
        (row_weights, np.full(len(fit_nodes), 1 / len(fit_nodes))),
        strict=True,
    ):
        centre, basis, singular = atlas.weighted_basis(data.X[in_basis], weights, 4)
        scores = atlas.project(data.X, centre, basis)
        full_weights = np.zeros(len(nodes))
        full_weights[in_basis] = weights
        part = nodes[["node_id", "founder", "tier"]].assign(
            basis=name,
            in_basis=in_basis,
            weight=full_weights,
        )
        for i, coordinate in enumerate(scores.T, start=1):
            part[f"pc{i}"] = coordinate
            variance = singular[i - 1] ** 2 / np.sum(singular**2)
            caption += f"{name}_pc{i}_variance_share: {variance:.16g}\n"
            for column in ("bin_start", "median_counts"):
                r = _pearson(coordinate[in_basis], fit_nodes[column].to_numpy())
                caption += f"{name}_pc{i}_r_{column}: {r:.16g}\n"
        parts.append(part)
        for ax, (i, j) in zip(row_axes, ((0, 1), (2, 3)), strict=True):
            for a, b, style in paths:
                pair = scores[[indices[a], indices[b]]]
                ax.plot(pair[:, i], pair[:, j], style, linewidth=0.55, alpha=0.25, color="0.4")
            for founder in FOUNDERS:
                match = nodes["founder"].to_numpy() == founder
                if match.any():
                    solid, hollow = scores[match & in_basis], scores[match & ~in_basis]
                    color = FOUNDER_COLORS[founder]
                    ax.scatter(solid[:, i], solid[:, j], s=14, c=color, label=founder)
                    ax.scatter(
                        hollow[:, i], hollow[:, j], s=14, facecolors="none", edgecolors=color
                    )
            ax.set(title=name.capitalize(), xlabel=f"PC {i + 1}", ylabel=f"PC {j + 1}")
    founders = [
        Line2D([], [], marker="o", color=FOUNDER_COLORS[f], linestyle="none", label=f)
        for f in FOUNDERS
        if (nodes["founder"] == f).any()
    ]
    panels.legend(
        handles=[*founders, _hollow_key("tier C (not in the basis)"), *_line_key(GRAPH_STYLES)],
        loc="outside lower center",
        ncols=5,
        fontsize=8,
    )
    cols = ["basis", "node_id", "founder", "tier", "in_basis", "weight", "pc1", "pc2", "pc3", "pc4"]
    return panels, pd.concat(parts, ignore_index=True)[cols], caption


def _depth(nodes: pd.DataFrame, scale: pd.DataFrame) -> tuple[Figure, pd.DataFrame]:
    data = nodes.merge(
        scale[["node_id", "median_pooled_counts", "sf_median_diff", "cm_median_diff"]],
        on="node_id",
        validate="one_to_one",
    )
    floor = data["min_cells_per_batch"]
    data["batch_floor_group"] = np.select([floor == 1, floor <= 4], ["1", "2-4"], default="5+")
    data["one_cell"] = data["n_cells"] == 1
    cols = [
        "node_id",
        "tier",
        "n_cells",
        "min_cells_per_batch",
        "batch_floor_group",
        "one_cell",
        "time_median",
        "median_counts",
        "median_pooled_counts",
        "sf_median_diff",
        "cm_median_diff",
    ]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for tier, group in data.groupby("tier"):
        a.scatter(group["time_median"], group["median_counts"], color=TIER_COLORS[tier], label=tier)
    a.set(xlabel="Median time (min)", ylabel="Median counts", title="(a) Cell depth")
    a.legend(title="Tier")
    for label, group in data.loc[~data["one_cell"]].groupby("batch_floor_group"):
        b.scatter(group["median_pooled_counts"], group["sf_median_diff"], label=label)
    singles = data.loc[data["one_cell"]]
    b.scatter(
        singles["median_pooled_counts"],
        singles["sf_median_diff"],
        facecolors="none",
        edgecolors="black",
        label="One cell",
    )
    b.set(
        xlabel="Median pooled counts (thousands)",
        ylabel="Median sum-first − main",
        title="(b) Sum-first",
    )
    b.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}"))
    b.legend(title="Batch floor")
    c.scatter(data["n_cells"], data["cm_median_diff"], color="#276493")
    c.set(xlabel="Cells per node", ylabel="Median cell-mean − main", title="(c) Cell weighting")
    return fig, data[cols].sort_values("node_id")


def _gene(
    nodes: pd.DataFrame,
    data: anndata.AnnData,
    edges: pd.DataFrame,
    gene: str,
    index: int,
) -> tuple[Figure, pd.DataFrame, str]:
    values = nodes.assign(value=data.X[:, index], se=data.layers["se"][:, index])
    by_id = values.set_index("node_id")
    fig, axes = plt.subplots(
        1, len(FOUNDERS), figsize=(14, 3.8), sharex=True, sharey=True, layout="constrained"
    )
    fig.suptitle(gene)
    e_nodes = nodes.loc[nodes["founder"] == "E"]
    if e_nodes.empty:
        e_note = "E has no node."
    else:
        e_note = (
            f"E has {e_nodes['label_set'].nunique()} label sets and no cell before "
            f"{e_nodes['time_min'].min():g} minutes."
        )
    caption = (
        "Filled markers with bars: tier A or B node value and SE; hollow markers: tier C (no SE). "
        "Solid lines: persistence edges; dotted: persistence edges that skip bins; "
        "dashed vertical line: the founder's first occupied bin.\n"
        "These fourteen genes were chosen before the run. The display has no expected pattern "
        f"and no pass or fail. {e_note} Founder-wide panels dilute genes of sub-lineages.\n"
    )
    show_key = True
    for founder, ax in zip(FOUNDERS, axes, strict=True):
        group = values.loc[values["founder"] == founder]
        caption += f"nodes_{founder}: {len(group)}\ncells_{founder}: {group['n_cells'].sum()}\n"
        if group.empty:
            _empty_panel(ax, founder)
            continue
        color = FOUNDER_COLORS[founder]
        for row in edges.loc[edges["from_node"].isin(group["node_id"])].itertuples(index=False):
            pair = by_id.loc[[row.from_node, row.to_node]]
            ax.plot(
                pair["time_median"],
                pair["value"],
                ":" if row.bins_skipped else "-",
                color=color,
                linewidth=0.65,
                alpha=0.45,
            )
        solid, hollow = group.loc[group["tier"] != "C"], group.loc[group["tier"] == "C"]
        ax.errorbar(
            solid["time_median"],
            solid["value"],
            yerr=solid["se"],
            fmt="o",
            color=color,
            markersize=3,
            linewidth=0.75,
        )
        ax.scatter(
            hollow["time_median"], hollow["value"], s=12, facecolors="none", edgecolors=color
        )
        ax.axvline(group["bin_start"].min(), color="0.55", linestyle="--", linewidth=0.75)
        ax.set(title=founder, xlabel="Median time (min)")
        if show_key:
            fig.legend(
                handles=[
                    _hollow_key("tier C (no SE)"),
                    *_line_key({**PERSISTENCE_STYLES, "--": "first occupied bin"}),
                ],
                loc="outside lower center",
                ncols=4,
                fontsize=8,
            )
            show_key = False
    axes[0].set_ylabel("Node log1p CP10k")
    cols = ["node_id", "founder", "label_set", "tier", "time_median", "value", "se"]
    return fig, values[cols], caption


def run_figures(output_dir: Path, runs_dir: Path, figures_dir: Path) -> Path:
    """Render atlas figures from a hash-verified scaffold.

    Parameters
    ----------
    output_dir, runs_dir, figures_dir : Path
        Scaffold, run-record and figure directories.

    Returns
    -------
    Path
        Finished record of the figure run.

    Raises
    ------
    DataContractError
        If the figure destination exists, provenance fails, founders are unsupported,
        or required genes are missing or ambiguous.
    OSError
        If file reads or writes fail.

    Notes
    -----
    Atlas v1 step 1 spec §6 defines the figures, captions and plotted-number tables.
    """
    if figures_dir.exists():
        raise DataContractError(f"figures folder exists: {figures_dir}")
    scaffold, hashes = _scaffold_record(output_dir, runs_dir)
    run = start_run(
        "atlas_v1_scaffold_figures",
        {
            "matplotlib": matplotlib.__version__,
            "dpi": DPI,
            "genes": list(GENES),
        },
    )
    for path, digest in hashes.items():
        run.add_input(path, sha256=digest)
    run.add_input(scaffold)
    tables = _read_tables(output_dir)
    nodes, edges, links = (
        tables["nodes.tsv"],
        tables["persistence_edges.tsv"],
        tables["division_links.tsv"],
    )
    extra = sorted(set(nodes["founder"]) - set(FOUNDERS))
    if extra:
        raise DataContractError(f"founder outside {FOUNDERS}: {extra}")
    data = anndata.read_h5ad(output_dir / NODE_FILE)
    short_names = data.var["large_elegans_gene_short_name"].to_numpy()
    indices = {}
    for name in GENES:
        matches = np.flatnonzero(short_names == name)
        if not len(matches):
            raise DataContractError(f"gene name not found: {name}")
        if len(matches) > 1:
            raise DataContractError(f"gene name not unique: {name}")
        indices[name] = matches[0]

    figures_dir.mkdir(parents=True)
    support = _support_data(nodes)
    files = _save(
        figures_dir,
        "fig1_support",
        _support_figure(support),
        support,
        "Left grid colour: tier (A, B, C); right grid colour: minimum cells per batch; "
        "numbers: cells in the node.\n",
    )
    graph = _graph_data(support, edges, links)
    fig, caption = _graph_figure(graph, nodes, links)
    files.extend(_save(figures_dir, "fig2_graph", fig, graph, caption))
    fig, projected, caption = _components(nodes, data, edges, links)
    files.extend(_save(figures_dir, "fig3_components", fig, projected, caption))
    fig, depth = _depth(nodes, tables["scale_comparison.tsv"])
    files.extend(
        _save(
            figures_dir,
            "fig4_depth_scale",
            fig,
            depth,
            "These panels describe associations and make no causal claim about depth.\n",
        )
    )
    for name, index in indices.items():
        fig, points, caption = _gene(nodes, data, edges, name, index)
        files.extend(_save(figures_dir, f"fig5_{name}", fig, points, caption))
    for path in files:
        run.add_output(path)
    return run.finish(runs_dir)


if __name__ == "__main__":
    run_figures(
        DERIVED_DIR / "atlas_v1_w50",
        RUNS_DIR,
        PROJECT_ROOT / "docs/reviews/figures/atlas-v1-step1-w50",
    )
