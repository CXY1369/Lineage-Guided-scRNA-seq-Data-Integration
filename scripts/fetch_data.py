"""Fetch and verify all phase 0a raw sources."""

from __future__ import annotations

from collections import Counter

from lgi.fetch import expand_tintori_sources, fetch_source, load_sources, write_raw_manifest
from lgi.paths import CONFIG_DIR, RAW_DIR
from lgi.provenance import start_run

if __name__ == "__main__":
    run = start_run("fetch_data", {})
    sources = load_sources(CONFIG_DIR / "sources.toml")
    results = [fetch_source(source, RAW_DIR) for source in sources]
    tintori_sources = expand_tintori_sources(RAW_DIR / "tintori2016/table_s1_samples.xls")
    results.extend(fetch_source(source, RAW_DIR) for source in tintori_sources)
    manifest = RAW_DIR / "MANIFEST.tsv"
    write_raw_manifest(results, manifest)
    for result in results:
        run.add_output(result.dest, result.sha256)
    run.add_output(manifest)
    run.finish()
    counts = Counter(result.action for result in results)
    sizes = Counter()
    for result in results:
        sizes[result.action] += result.n_bytes
    summary = ", ".join(
        f"{action}={counts[action]} files/{sizes[action]} bytes"
        for action in ("copied", "downloaded", "verified_existing")
        if counts[action]
    )
    print(summary)
