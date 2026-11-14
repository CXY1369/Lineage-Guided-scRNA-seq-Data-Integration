"""Build the metadata-only phase 0c1 timing tables."""

from __future__ import annotations

from pathlib import Path

import anndata
import pandas as pd

from lgi.anchors import observations
from lgi.paths import DERIVED_DIR, RAW_DIR
from lgi.provenance import start_run
from lgi.tables import write_tsv
from lgi.timing import (
    COLE_STAGE_SIZES,
    TINTORI_STAGE_SIZES,
    cshaper_events,
    cshaper_fits,
    cshaper_spread,
    large_time_band,
    member_intervals,
    read_cshaper,
    read_lineage_times,
    stage_windows,
)


def _read_observations(path: Path) -> pd.DataFrame:
    """Read one AnnData file in backed mode and return its anchor observations."""
    adata = anndata.read_h5ad(path, backed="r")
    try:
        return observations(adata.obs)
    finally:
        adata.file.close()


if __name__ == "__main__":
    run = start_run("build_timing", {})
    ontology_path = DERIVED_DIR / "ontology/sulston_cells.tsv"
    times = read_lineage_times(ontology_path)
    cshaper_paths = [RAW_DIR / f"cshaper2020/CDSample{number:02d}.txt" for number in range(4, 21)]
    embryos = {path.stem.removeprefix("CDSample"): read_cshaper(path) for path in cshaper_paths}
    events, excluded = cshaper_events(embryos, times)
    fits = cshaper_fits(events)
    spread = cshaper_spread(events, fits, times)

    h5ad_paths = {
        dataset: DERIVED_DIR / f"h5ad/{dataset}.h5ad" for dataset in ("tintori", "cole", "large")
    }
    obs = {dataset: _read_observations(path) for dataset, path in h5ad_paths.items()}
    windows_tintori = stage_windows(obs["tintori"], times, spread, expected=TINTORI_STAGE_SIZES)
    windows_cole = stage_windows(obs["cole"], times, spread, expected=COLE_STAGE_SIZES)
    windows = pd.concat([windows_tintori, windows_cole], ignore_index=True)
    band = large_time_band(obs["large"], times)
    intervals_tintori = member_intervals(
        obs["tintori"], times, spread, rule="stage_window", windows=windows
    )
    intervals_cole = member_intervals(
        obs["cole"], times, spread, rule="stage_window", windows=windows
    )
    intervals_large_b = member_intervals(obs["large"], times, spread, rule="large_band", band=band)
    intervals_large_a = member_intervals(obs["large"], times, spread, rule="large_lifespan")

    output_dir = DERIVED_DIR / "timing"
    outputs = {
        "cshaper_events.tsv": events,
        "cshaper_excluded.tsv": excluded,
        "cshaper_fits.tsv": fits,
        "cshaper_spread.tsv": spread,
        "stage_windows.tsv": windows,
        "large_time_band.tsv": band,
        "intervals_tintori.tsv": intervals_tintori,
        "intervals_cole.tsv": intervals_cole,
        "intervals_large_b.tsv": intervals_large_b,
        "intervals_large_a.tsv": intervals_large_a,
    }
    output_paths = []
    for name, frame in outputs.items():
        path = output_dir / name
        write_tsv(frame, path)
        output_paths.append(path)

    run.add_input(ontology_path)
    for path in cshaper_paths:
        run.add_input(path)
    for path in h5ad_paths.values():
        run.add_input(path)
    for path in output_paths:
        run.add_output(path)
    run.finish()
    print(f"wrote {len(output_paths)} timing tables under {output_dir}")
