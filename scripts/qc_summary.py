"""Write phase 0a QC summary tables."""

from __future__ import annotations

import anndata

from lgi.paths import DERIVED_DIR
from lgi.provenance import start_run
from lgi.qc import library_size_quantiles, qc_counts, tintori_embryo_completeness

if __name__ == "__main__":
    run = start_run("qc_summary", {})
    input_paths = {
        dataset: DERIVED_DIR / f"h5ad/{dataset}.h5ad" for dataset in ("tintori", "cole", "large")
    }
    output_dir = DERIVED_DIR / "qc"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = []
    for dataset, input_path in input_paths.items():
        adata = anndata.read_h5ad(input_path)
        qc_path = output_dir / f"{dataset}_qc_counts.tsv"
        library_path = output_dir / f"{dataset}_library_sizes.tsv"
        qc_counts(adata).to_csv(
            qc_path, sep="\t", index=False, na_rep="", lineterminator="\n", float_format="%.10g"
        )
        library_size_quantiles(adata).to_csv(
            library_path,
            sep="\t",
            index=False,
            na_rep="",
            lineterminator="\n",
            float_format="%.10g",
        )
        output_paths.extend([qc_path, library_path])
        run.add_input(input_path)
    completeness_path = output_dir / "tintori_16cell_completeness.tsv"
    tintori_embryo_completeness(anndata.read_h5ad(input_paths["tintori"])).to_csv(
        completeness_path,
        sep="\t",
        index=False,
        na_rep="",
        lineterminator="\n",
        float_format="%.10g",
    )
    output_paths.append(completeness_path)
    for path in output_paths:
        run.add_output(path)
    run.finish()
