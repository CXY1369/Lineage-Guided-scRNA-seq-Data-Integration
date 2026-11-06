"""Test label serialization and Large/Tintori label rules."""

from __future__ import annotations

import pandas as pd
import pytest

from lgi.errors import UnresolvableLabelError
from lgi.labels import (
    TINTORI_LABELS,
    LabelRecord,
    parse_label_set,
    resolve_large_label,
    serialize_label_set,
)
from lgi.ontology import Ontology


def test_label_set_serialization_is_reversible() -> None:
    """Check that serialized label sets round-trip exactly (T3.4)."""
    cells = frozenset({"ABp", "ABa"})

    assert serialize_label_set(cells) == "ABa|ABp"
    assert parse_label_set(serialize_label_set(cells)) == cells
    assert parse_label_set("") == frozenset()


@pytest.mark.parametrize(
    ("cells_per_library", "n_cells", "kind", "expected"),
    [
        (1, 1, "lineage", True),
        (2, 4, "lineage", False),
        (1, 2, "lineage", False),
        (1, 2, "special", False),
    ],
)
def test_label_exact_uses_kind_and_cardinality(
    cells_per_library: int, n_cells: int, kind: str, expected: bool
) -> None:
    """Check all four label_exact cardinality cases (T3.4)."""
    record = LabelRecord(
        "x", frozenset(f"c{i}" for i in range(n_cells)), kind, cells_per_library, "special"
    )

    assert record.label_exact is expected


def test_large_label_rules_cover_special_annotation_and_fallback() -> None:
    """Check the five ordered Large resolution rules on a small ontology (T3.4)."""
    ontology = Ontology.from_table_s6(
        pd.DataFrame(
            [
                ["P0", None, False, None, None, None, None],
                ["AB", 1.0, False, "AB", None, "P0", None],
                ["ABa", 2.0, False, "ABa", None, "AB", None],
                ["ABp", 2.1, False, "ABp", None, "AB", None],
                ["ABala", 3.0, False, "ABaxx", None, "ABa", None],
                ["ABalp", 3.1, False, "ABaxx", None, "ABa", None],
                ["Z2", 1.1, False, None, None, "P0", None],
                ["Z3", 2.1, False, None, None, "Z2", None],
            ],
            columns=[
                "cell",
                "birth_time",
                "dies",
                "annotation_name",
                "generation_within_clade",
                "parent_cell",
                "clade",
            ],
        )
    )

    assert resolve_large_label("unassigned", ontology).label_kind == "unassigned"
    assert resolve_large_label("28_cell_or_earlier", ontology).label_rule == "special"
    assert resolve_large_label("Z2/Z3:pseudotime_bin_2", ontology).label_set == {"Z2", "Z3"}
    assert resolve_large_label("ABaxx", ontology).label_rule == "s6_annotation"
    assert resolve_large_label("ABx", ontology).label_set == {"ABa", "ABp"}
    with pytest.raises(UnresolvableLabelError):
        resolve_large_label("not_a_cell", ontology)


def test_tintori_dictionary_has_pinned_size() -> None:
    """Check the closed Tintori dictionary contains exactly 27 labels (T3.4)."""
    assert len(TINTORI_LABELS) == 27
