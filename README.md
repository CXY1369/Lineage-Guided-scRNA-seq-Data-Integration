# Lineage-Guided scRNA-seq Data Integration

This project builds reproducible data layers for lineage-guided single-cell RNA-seq integration.

Create the environment:

    /opt/homebrew/bin/python3 -m venv .venv
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -e ".[dev]"
    .venv/bin/python -m pip freeze --exclude-editable > requirements-lock.txt

Run checks:

    .venv/bin/python -m ruff check src tests scripts
    .venv/bin/python -m ruff format --check src tests scripts
    .venv/bin/python -m pytest -q

Run the phase 0a scripts in order:

    fetch_data.py, build_ontology.py, build_gene_maps.py, build_h5ad.py,
    qc_summary.py, anchor_census.py

Design documents live in `docs/` and are not tracked by git.
