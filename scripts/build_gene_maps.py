"""Build WS290 gene metadata, dataset mappings, and summaries."""

from __future__ import annotations

import pandas as pd

from lgi.genes import (
    SUMMARY_COLUMNS,
    build_name_index,
    map_dataset_genes,
    read_dataset_gene_list,
    read_ws290_gene_ids,
    read_ws290_synonyms,
    summarize_mapping,
    write_gene_mapping,
)
from lgi.paths import DERIVED_DIR, RAW_DIR
from lgi.provenance import start_run

if __name__ == "__main__":
    run = start_run("build_gene_maps", {})
    gene_ids_path = RAW_DIR / "wormbase/c_elegans.PRJNA13758.WS290.geneIDs.txt.gz"
    synonyms_path = RAW_DIR / "wormbase/c_elegans.PRJNA13758.WS290.gene_product_info.gpi2.gz"
    tintori_path = sorted((RAW_DIR / "tintori2016/rpkm").glob("*_RPKM.txt.gz"))[0]
    cole_path = RAW_DIR / "cole2024/GSE83523_CE_blastomeres_rawcounts.txt.gz"
    large_path = RAW_DIR / "large2025/GSE292756_gene_annotations.csv.gz"
    ws290 = read_ws290_gene_ids(gene_ids_path)
    synonyms = read_ws290_synonyms(synonyms_path)
    index = build_name_index(ws290, synonyms)
    output_dir = DERIVED_DIR / "genes"
    output_dir.mkdir(parents=True, exist_ok=True)
    ws290.sort_values("wbgene").to_csv(
        output_dir / "ws290_genes.tsv",
        sep="\t",
        index=False,
        na_rep="",
        lineterminator="\n",
        float_format="%.10g",
    )
    mappings: dict[str, pd.DataFrame] = {}
    for dataset in ("tintori", "cole", "large"):
        identifiers = read_dataset_gene_list(dataset, RAW_DIR)
        mapping = map_dataset_genes(identifiers, index)
        mappings[dataset] = mapping
        write_gene_mapping(mapping, output_dir / f"mapping_{dataset}.tsv")
    summary = pd.DataFrame(
        [summarize_mapping(mappings[dataset], dataset) for dataset in ("tintori", "cole", "large")],
        columns=SUMMARY_COLUMNS,
    )
    summary.to_csv(
        output_dir / "mapping_summary.tsv",
        sep="\t",
        index=False,
        na_rep="",
        lineterminator="\n",
        float_format="%.10g",
    )
    large_annotations = pd.read_csv(large_path, dtype=str, keep_default_na=False)
    large_short_names = large_annotations.loc[
        large_annotations["elegans_id"] != "NA", "elegans_gene_short_name"
    ].tolist()
    large_mapping = mappings["large"]
    n_different = int(
        sum(
            ws290_name != short_name
            for ws290_name, short_name, keep in zip(
                large_mapping["ws290_name"], large_short_names, large_mapping["keep"], strict=True
            )
            if keep
        )
    )
    print(f"large_short_name_different={n_different}")
    for path in (gene_ids_path, synonyms_path, tintori_path, cole_path, large_path):
        run.add_input(path)
    for path in (
        output_dir / "ws290_genes.tsv",
        output_dir / "mapping_tintori.tsv",
        output_dir / "mapping_cole.tsv",
        output_dir / "mapping_large.tsv",
        output_dir / "mapping_summary.tsv",
    ):
        run.add_output(path)
    run.finish()
