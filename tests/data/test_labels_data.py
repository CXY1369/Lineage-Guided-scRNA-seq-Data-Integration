"""Check Large and Tintori label mappings against raw data."""

from __future__ import annotations

import pandas as pd
import pytest

from lgi.labels import (
    TINTORI_LABELS,
    fallback_agreement,
    resolve_large_label,
    resolve_tintori_label,
)
from lgi.ontology import Ontology, read_table_s6

pytestmark = pytest.mark.data


def test_large_fallback_agreement_and_backbone_labels(raw_file) -> None:
    """Check N3, all 417 backbone labels, and the pinned N8 set (T3.4)."""
    ontology = Ontology.from_table_s6(
        read_table_s6(raw_file("packer2019/tables_s1_s6_s9_s12_s13_s15_s16.xlsx"))
    )
    assert fallback_agreement(ontology) == (494, 495, ["Z2/Z3:pseudotime_bin_1"])

    annotations = pd.read_csv(
        raw_file("large2025/GSE292756_cell_annotations.csv.gz"),
        usecols=["species", "genotype", "filter", "lineage_complete"],
        keep_default_na=False,
        dtype={"species": str, "genotype": str, "filter": str, "lineage_complete": str},
    )
    backbone = annotations.query("species == 'C.elegans' and genotype == 'wt' and filter == 'none'")
    labels = sorted(backbone["lineage_complete"].unique())
    assert len(labels) == 417
    for label in labels:
        resolve_large_label(label, ontology)
    outside = sorted(set(labels) - ontology.annotation_names - {"unassigned"})
    assert outside == [
        "28_cell_or_earlier",
        "ABalaapppp/ABalapaapp",
        "ABalaax/ABalapxa",
        "ABalapaaa/ABalappap",
        "ABalapxpa",
        "ABalapxpap",
        "ABalapxppa",
        "ABalpax/ABaraax",
        "ABalppappp/ABarappppp",
        "ABarpaapxx",
        "ABplpappppp",
        "ABpxpaaapp",
        "Dxapx",
        "Dxxax",
        "MSxpppax",
        "MSxppppx",
        "Z2/Z3:pseudotime_bin_2",
    ]


def test_tintori_members_are_in_sulston_ontology(raw_file) -> None:
    """Check every TINTORI_LABELS member is a Table S6 cell (T3.4)."""
    ontology = Ontology.from_table_s6(
        read_table_s6(raw_file("packer2019/tables_s1_s6_s9_s12_s13_s15_s16.xlsx"))
    )
    for label in TINTORI_LABELS:
        resolve_tintori_label(label, ontology)
