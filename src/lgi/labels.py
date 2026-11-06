"""Resolve dataset labels into Sulston cell sets.

Inputs
------
Raw Large and Tintori labels plus a validated ``lgi.ontology.Ontology``.

Outputs
-------
``LabelRecord`` values with serialized-compatible Sulston cell sets.

Design references
-----------------
v0.5 §0, §2.3, §3.4 and task spec 0a T3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from lgi.errors import DataContractError, UnresolvableLabelError
from lgi.ontology import Ontology

LabelKind = Literal["lineage", "cross_lineage", "special", "unassigned"]


@dataclass(frozen=True)
class LabelRecord:
    """Describe a raw label and its candidate Sulston cells.

    ``label_set`` is the set of Sulston cells that may correspond to this library.
    ``cells_per_library`` is the number of physical cells in the library. When those
    numbers are equal, the identity is exact; otherwise the project preserves the
    unresolved equivalence rather than splitting it.
    """

    label_raw: str
    label_set: frozenset[str]
    label_kind: LabelKind
    cells_per_library: int
    label_rule: str

    @property
    def label_exact(self) -> bool:
        """Return whether the candidate set size equals the physical cell count.

        Returns
        -------
        bool
            ``True`` only for lineage or cross-lineage labels with exact cardinality.

        Raises
        ------
        None

        Notes
        -----
        Design ref: v0.5 §0 and task spec 0a T3.1.
        """
        return (
            self.label_kind in {"lineage", "cross_lineage"}
            and len(self.label_set) == self.cells_per_library
        )


def serialize_label_set(cells: frozenset[str]) -> str:
    """Serialize a Sulston cell set in deterministic string order.

    Parameters
    ----------
    cells : frozenset[str]
        Cell names to serialize.

    Returns
    -------
    str
        Pipe-separated sorted names, or an empty string for an empty set.

    Raises
    ------
    None

    Notes
    -----
    Design ref: implementation charter §7.2 and task spec 0a T3.1.
    """
    return "|".join(sorted(cells))


def parse_label_set(text: str) -> frozenset[str]:
    """Parse a serialized Sulston cell set.

    Parameters
    ----------
    text : str
        Empty or pipe-separated serialized cell names.

    Returns
    -------
    frozenset[str]
        Parsed cell names.

    Raises
    ------
    None

    Notes
    -----
    Design ref: implementation charter §7.2 and task spec 0a T3.1.
    """
    if text == "":
        return frozenset()
    return frozenset(text.split("|"))


def _resolve_fallback_set(label: str, ontology: Ontology) -> frozenset[str]:
    parts = label.split("/")
    cells: set[str] = set()
    for part in parts:
        if part in ontology.cells:
            matches = frozenset({part})
        else:
            matches = ontology.match_x_pattern(part)
        if not matches:
            raise UnresolvableLabelError(
                f"Large label segment {part!r} is not resolvable: {label!r}"
            )
        cells.update(matches)
    return frozenset(cells)


def resolve_large_label(label: str, ontology: Ontology) -> LabelRecord:
    """Resolve one Large lineage label using the fixed rule order.

    Parameters
    ----------
    label : str
        Raw ``lineage_complete`` label.
    ontology : Ontology
        Sulston ontology built from Table S6.

    Returns
    -------
    LabelRecord
        Resolved candidate cells, kind, and rule.

    Raises
    ------
    UnresolvableLabelError
        If a fallback label segment matches no Sulston cell.

    Notes
    -----
    Design ref: v0.5 §2.3 and task spec 0a T3.2. Rule order is fixed and does not use
    expression values.
    """
    if label == "unassigned":
        return LabelRecord(label, frozenset(), "unassigned", 1, "unassigned")
    if label == "28_cell_or_earlier":
        return LabelRecord(label, frozenset(), "special", 1, "special")
    if label.startswith("Z2/Z3"):
        return LabelRecord(label, frozenset({"Z2", "Z3"}), "special", 1, "special")
    if label in ontology.annotation_names:
        cells = ontology.annotation_members(label)
        kind: LabelKind = "cross_lineage" if "/" in label else "lineage"
        return LabelRecord(label, cells, kind, 1, "s6_annotation")
    cells = _resolve_fallback_set(label, ontology)
    kind = "cross_lineage" if "/" in label else "lineage"
    rule = "slash_parts" if "/" in label else "x_fallback"
    return LabelRecord(label, cells, kind, 1, rule)


def fallback_agreement(ontology: Ontology) -> tuple[int, int, list[str]]:
    """Compare fallback resolution with every Table S6 annotation.

    Parameters
    ----------
    ontology : Ontology
        Sulston ontology containing annotation memberships.

    Returns
    -------
    tuple[int, int, list[str]]
        Number agreeing, total annotations, and sorted disagreements.

    Raises
    ------
    None
        Unresolvable fallback labels are counted as disagreements.

    Notes
    -----
    Design ref: task spec 0a T3.2. This intentionally skips Large rules 1–4.
    """
    disagreements: list[str] = []
    for name in sorted(ontology.annotation_names):
        try:
            fallback = _resolve_fallback_set(name, ontology)
        except UnresolvableLabelError:
            disagreements.append(name)
            continue
        if fallback != ontology.annotation_members(name):
            disagreements.append(name)
    total = len(ontology.annotation_names)
    return total - len(disagreements), total, disagreements


def _cells(*names: str) -> frozenset[str]:
    return frozenset(names)


TINTORI_LABELS: dict[str, tuple[frozenset[str], int]] = {
    "P0": (_cells("P0"), 1),
    "AB": (_cells("AB"), 1),
    "P1": (_cells("P1"), 1),
    "ABa": (_cells("ABa"), 1),
    "ABp": (_cells("ABp"), 1),
    "EMS": (_cells("EMS"), 1),
    "P2": (_cells("P2"), 1),
    "ABal": (_cells("ABal"), 1),
    "ABar": (_cells("ABar"), 1),
    "ABpl": (_cells("ABpl"), 1),
    "ABpr": (_cells("ABpr"), 1),
    "MS": (_cells("MS"), 1),
    "E": (_cells("E"), 1),
    "C": (_cells("C"), 1),
    "P3": (_cells("P3"), 1),
    "ABalx": (_cells("ABalaa", "ABalap", "ABalpa", "ABalpp"), 2),
    "ABarx": (_cells("ABaraa", "ABarap", "ABarpa", "ABarpp"), 2),
    "ABplx": (_cells("ABplaa", "ABplap", "ABplpa", "ABplpp"), 2),
    "ABprx": (_cells("ABpraa", "ABprap", "ABprpa", "ABprpp"), 2),
    "MSx1": (_cells("MSa", "MSp"), 1),
    "MSx2": (_cells("MSa", "MSp"), 1),
    "Cx1": (_cells("Ca", "Cp"), 1),
    "Cx2": (_cells("Ca", "Cp"), 1),
    "Ea": (_cells("Ea"), 1),
    "Ep": (_cells("Ep"), 1),
    "D": (_cells("D"), 1),
    "P4": (_cells("P4"), 1),
}


def resolve_tintori_label(raw_label: str, ontology: Ontology) -> LabelRecord:
    """Resolve a Tintori label from the closed Table S1 label dictionary.

    Parameters
    ----------
    raw_label : str
        Label portion of a Tintori sample name.
    ontology : Ontology
        Sulston ontology used to validate every dictionary member.

    Returns
    -------
    LabelRecord
        Exact dictionary rule and candidate set.

    Raises
    ------
    UnresolvableLabelError
        If ``raw_label`` is absent from ``TINTORI_LABELS``.
    DataContractError
        If a dictionary member is absent from the ontology.

    Notes
    -----
    Design ref: v0.5 §2.3, §3.4 and task spec 0a T3.3. Equivalent pairs are never
    resolved with expression values.
    """
    try:
        label_set, cells_per_library = TINTORI_LABELS[raw_label]
    except KeyError as error:
        raise UnresolvableLabelError(f"Unknown Tintori label {raw_label!r}") from error
    missing = sorted(label_set - ontology.cells)
    if missing:
        raise DataContractError(f"Tintori label {raw_label!r} has unknown cells {missing}")
    return LabelRecord(raw_label, label_set, "lineage", cells_per_library, "tintori_table")
