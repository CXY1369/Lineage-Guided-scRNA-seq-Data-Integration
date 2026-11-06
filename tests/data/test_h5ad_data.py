"""Check generated h5ad outputs when upstream mappings permit their construction."""

from __future__ import annotations

import anndata

from lgi.h5ad_schema import validate_adata


def test_generated_h5ad_files_validate(derived_file) -> None:
    """Check all three generated h5ad files and pinned counts when present (T5.6)."""
    for dataset in ("tintori", "cole", "large"):
        path = derived_file(f"h5ad/{dataset}.h5ad")
        validate_adata(anndata.read_h5ad(path), dataset)
