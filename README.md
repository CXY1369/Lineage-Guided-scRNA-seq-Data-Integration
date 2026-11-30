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

Phase 0d1 (the preregistration core of Phase 1):

    scripts/prereg0d1.py    writes the calibration tables under data/derived/prereg0d1/
                            (hours of simulation; `--timing-probe` projects the run time first)
    scripts/phase1_d7.py    the Phase 1 driver; it reads those tables and is run once, on real
                            data, only after the preregistration is approved

The frozen tables are recorded in `provenance/prereg0d1-freeze.json`: the commit that produced
them, their sha256 values, the hashes of their inputs, and the run parameters. `data/` is not
tracked by git, so this file is what ties the tables to the code.

The full test suite of this phase is run as

    .venv/bin/python -m pytest -q --ignore=tests/data/test_diag0b3_data.py

Design documents live in `docs/` and are not tracked by git.
