"""Check Sulston ontology counts against the pinned Table S6 data."""

from __future__ import annotations

import pytest

from lgi.ontology import Ontology, read_table_s6

pytestmark = pytest.mark.data


def test_table_s6_pinned_counts(raw_file) -> None:
    """Check N1, N2, and pinned ontology relationships (T2.4)."""
    path = raw_file("packer2019/tables_s1_s6_s9_s12_s13_s15_s16.xlsx")
    ontology = Ontology.from_table_s6(read_table_s6(path))

    assert len(ontology.cells) == 1342
    assert len(ontology.annotation_names) == 495
    assert ontology.children("ABal") == ("ABala", "ABalp")
    assert ontology.get("ABala").generation_within_clade == 3
    assert ontology.get("ABalaa").generation_within_clade == 4
    assert ontology.children("P4") == ("Z2", "Z3")
    assert ontology.annotation_members("ABaxx") == {"ABala", "ABalp", "ABara", "ABarp"}
