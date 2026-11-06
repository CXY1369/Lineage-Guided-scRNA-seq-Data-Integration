"""Test Sulston ontology construction and queries."""

from __future__ import annotations

import pandas as pd
import pytest

from lgi.errors import DataContractError
from lgi.ontology import Ontology


def _small_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["P0", None, False, None, None, None, None],
            ["AB", 1.0, False, "AB", 0.0, "P0", None],
            ["P1", 1.0, False, None, None, "P0", None],
            ["ABa", 2.0, False, "ABa", 1.0, "AB", None],
            ["ABp", 2.5, False, "ABp", 1.0, "AB", None],
            ["ABal", 3.0, False, "ABal", 2.0, "ABa", None],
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


def test_ontology_queries_parent_tree() -> None:
    """Check children, ancestors, division times, and wildcard matching (T2.4)."""
    ontology = Ontology.from_table_s6(_small_table())

    assert ontology.children("AB") == ("ABa", "ABp")
    assert ontology.ancestors("ABal") == ("ABa", "AB", "P0")
    assert ontology.ancestors("P0") == ()
    assert ontology.get("AB").division_time == 2.0
    assert ontology.get("P1").division_time is None
    assert ontology.match_x_pattern("ABx") == {"ABa", "ABp"}


def test_ontology_rejects_multiple_roots() -> None:
    """Check that a second root raises DataContractError (T2.4)."""
    frame = _small_table()
    frame.loc[frame["cell"] == "P1", "parent_cell"] = None

    with pytest.raises(DataContractError, match="only P0"):
        Ontology.from_table_s6(frame)


def test_ontology_rejects_parent_cycle() -> None:
    """Check that a parent cycle raises DataContractError (T2.4)."""
    frame = _small_table()
    frame.loc[frame["cell"] == "AB", "parent_cell"] = "ABal"

    with pytest.raises(DataContractError):
        Ontology.from_table_s6(frame)


def test_ontology_rejects_missing_parent() -> None:
    """Check that malformed parent structures raise DataContractError (T2.4)."""
    frame = _small_table()
    frame.loc[frame["cell"] == "ABal", "parent_cell"] = "missing"

    with pytest.raises(DataContractError, match="missing parent"):
        Ontology.from_table_s6(frame)


def test_ontology_rejects_three_children_and_early_birth() -> None:
    """Check child-count and birth-order constraints (T2.4)."""
    frame = _small_table()
    frame.loc[len(frame)] = ["ABq", 3.5, False, None, None, "AB", None]
    frame.loc[len(frame)] = ["ABr", 3.6, False, None, None, "AB", None]
    with pytest.raises(DataContractError, match="more than two"):
        Ontology.from_table_s6(frame)

    frame = _small_table()
    frame.loc[frame["cell"] == "ABa", "birth_time"] = 0.5
    with pytest.raises(DataContractError, match="not later"):
        Ontology.from_table_s6(frame)
