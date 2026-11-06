"""Build and validate the three phase 0a AnnData files."""

from __future__ import annotations

import anndata

from lgi.genes import read_gene_mapping
from lgi.h5ad_schema import validate_adata
from lgi.io_cole import load_cole
from lgi.io_large import load_large
from lgi.io_tintori import load_tintori
from lgi.ontology import Ontology, read_table_s6
from lgi.paths import DERIVED_DIR, RAW_DIR
from lgi.provenance import start_run

if __name__ == "__main__":
    run = start_run("build_h5ad", {})
    packer_path = RAW_DIR / "packer2019/tables_s1_s6_s9_s12_s13_s15_s16.xlsx"
    ontology = Ontology.from_table_s6(read_table_s6(packer_path))
    mappings = {
        dataset: read_gene_mapping(DERIVED_DIR / f"genes/mapping_{dataset}.tsv")
        for dataset in ("tintori", "cole", "large")
    }
    loaders = {"tintori": load_tintori, "cole": load_cole, "large": load_large}
    output_dir = DERIVED_DIR / "h5ad"
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_inputs = {
        "tintori": [
            RAW_DIR / "tintori2016/table_s1_samples.xls",
            *sorted((RAW_DIR / "tintori2016/rpkm").glob("*_RPKM.txt.gz")),
        ],
        "cole": [
            RAW_DIR / "cole2024/table_s1_characteristics.docx",
            RAW_DIR / "cole2024/table_s4_inferred_states.docx",
            RAW_DIR / "cole2024/table_s5_state_assignments.xlsx",
            RAW_DIR / "cole2024/GSE83523_family.soft.gz",
            RAW_DIR / "cole2024/GSE83523_CE_blastomeres_rawcounts.txt.gz",
        ],
        "large": [
            RAW_DIR / "large2025/GSE292756_cell_annotations.csv.gz",
            RAW_DIR / "large2025/GSE292756_gene_annotations.csv.gz",
            RAW_DIR / "large2025/GSE292756_expression_matrix.mtx.gz",
        ],
    }
    for dataset in ("tintori", "cole", "large"):
        adata, exclusions = loaders[dataset](RAW_DIR, ontology, mappings[dataset])
        validate_adata(adata, dataset)
        h5ad_path = output_dir / f"{dataset}.h5ad"
        exclusion_path = output_dir / f"{dataset}_excluded.tsv"
        adata.write_h5ad(h5ad_path, compression="gzip")
        exclusions.to_csv(
            exclusion_path,
            sep="\t",
            index=False,
            na_rep="",
            lineterminator="\n",
            float_format="%.10g",
        )
        loaded = anndata.read_h5ad(h5ad_path)
        validate_adata(loaded, dataset)
        run.add_output(h5ad_path)
        run.add_output(exclusion_path)
        for path in raw_inputs[dataset]:
            run.add_input(path)
        run.add_input(DERIVED_DIR / f"genes/mapping_{dataset}.tsv")
    run.add_input(packer_path)
    run.finish()
