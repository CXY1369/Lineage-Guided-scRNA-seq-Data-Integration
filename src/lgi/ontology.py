"""Build and query the Sulston cell ontology from Packer Table S6.

Inputs
------
The ``Table_S6`` sheet of the Packer supplemental workbook under ``data/raw/packer2019``.

Outputs
-------
Validated ``Ontology`` objects and their ``SulstonCell`` records.

Design references
-----------------
Task spec 0a T2.1–T2.3.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from lgi.errors import DataContractError

_REQUIRED_COLUMNS = {
    "cell",
    "birth_time",
    "dies",
    "annotation_name",
    "clade",
    "generation_within_clade",
    "parent_cell",
}


def read_table_s6(path: Path) -> pd.DataFrame:
    """Read and validate Packer Table S6.

    Parameters
    ----------
    path : Path
        Packer supplemental workbook.

    Returns
    -------
    pandas.DataFrame
        Table S6 with its source column names and row order.

    Raises
    ------
    DataContractError
        If required columns, row count, or cell uniqueness is invalid.

    Notes
    -----
    Design ref: task spec 0a T2.1. The header is read at zero-based row 24 exactly as
    specified.
    """
    frame = pd.read_excel(path, sheet_name="Table_S6", header=24)
    missing = sorted(_REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise DataContractError(f"Table S6 missing columns {missing}: {path}")
    if len(frame) != 1342:
        raise DataContractError(f"Table S6 has {len(frame)} rows, expected 1342: {path}")
    if frame["cell"].duplicated().any():
        raise DataContractError(f"Table S6 has duplicate cell names: {path}")
    return frame


@dataclass(frozen=True)
class SulstonCell:
    """Store one validated Sulston cell and its ontology metadata."""

    name: str
    parent: str | None
    birth_time: float | None
    division_time: float | None
    clade: str | None
    generation_within_clade: int | None
    annotation_name: str | None
    dies: bool


class Ontology:
    """Represent the validated parent-child Sulston cell tree."""

    def __init__(
        self, records: dict[str, SulstonCell], annotations: dict[str, frozenset[str]]
    ) -> None:
        self._records = records
        self._annotations = annotations

    @classmethod
    def from_table_s6(cls, df: pd.DataFrame) -> Ontology:
        """Build an ontology after validating the Table S6 tree.

        Parameters
        ----------
        df : pandas.DataFrame
            Table S6-like frame with the required columns.

        Returns
        -------
        Ontology
            Validated ontology containing all rows.

        Raises
        ------
        DataContractError
            If the parent graph, birth times, or row identity violates T2.2.

        Notes
        -----
        Design ref: task spec 0a T2.2. Parent-child structure uses only ``parent_cell``;
        grandparent columns are intentionally ignored.
        """
        missing = sorted(_REQUIRED_COLUMNS - set(df.columns))
        if missing:
            raise DataContractError(f"Table S6 missing columns {missing}")
        if df["cell"].duplicated().any():
            raise DataContractError("Table S6 contains duplicate cell names")
        names = [str(value) for value in df["cell"]]
        name_set = set(names)

        def optional(value: object) -> object | None:
            return None if pd.isna(value) else value

        parents: dict[str, str | None] = {}
        births: dict[str, float | None] = {}
        for row in df.itertuples(index=False):
            row_values = row._asdict()
            name = str(row_values["cell"])
            parent_value = optional(row_values["parent_cell"])
            parents[name] = None if parent_value is None else str(parent_value)
            birth_value = optional(row_values["birth_time"])
            births[name] = None if birth_value is None else float(birth_value)

        roots = [name for name, parent in parents.items() if parent is None]
        if roots != ["P0"]:
            raise DataContractError(f"Table S6 must have only P0 as root, found {roots}")
        for name, parent in parents.items():
            if parent is not None and parent not in name_set:
                raise DataContractError(f"Table S6 cell {name} has missing parent {parent}")
            if name != "P0" and births[name] is None:
                raise DataContractError(f"Table S6 cell {name} has missing birth_time")

        children: dict[str, list[str]] = {name: [] for name in names}
        for name, parent in parents.items():
            if parent is not None:
                children[parent].append(name)
        too_many = [name for name, values in children.items() if len(values) > 2]
        if too_many:
            raise DataContractError(f"Table S6 cells have more than two children: {too_many}")
        for name, child_names in children.items():
            if births[name] is not None:
                for child in child_names:
                    if births[child] is None or births[child] <= births[name]:
                        raise DataContractError(
                            f"Table S6 child {child} is not later than parent {name}"
                        )

        for name in names:
            seen: set[str] = set()
            current: str | None = name
            while current is not None:
                if current in seen:
                    raise DataContractError(f"Table S6 parent graph contains a cycle at {current}")
                seen.add(current)
                current = parents[current]
            if "P0" not in seen:
                raise DataContractError(f"Table S6 cell {name} does not reach P0")

        records: dict[str, SulstonCell] = {}
        annotations: dict[str, set[str]] = {}
        for row in df.itertuples(index=False):
            values = row._asdict()
            name = str(values["cell"])
            annotation_value = optional(values["annotation_name"])
            annotation = None if annotation_value is None else str(annotation_value)
            generation_value = optional(values["generation_within_clade"])
            generation = None if generation_value is None else int(generation_value)
            clade_value = optional(values["clade"])
            clade = None if clade_value is None else str(clade_value)
            dies_value = values["dies"]
            records[name] = SulstonCell(
                name=name,
                parent=parents[name],
                birth_time=births[name],
                division_time=min(
                    births[child] for child in children[name] if births[child] is not None
                )
                if children[name]
                else None,
                clade=clade,
                generation_within_clade=generation,
                annotation_name=annotation,
                dies=bool(dies_value),
            )
            if annotation is not None and annotation:
                annotations.setdefault(annotation, set()).add(name)
        return cls(records, {key: frozenset(value) for key, value in annotations.items()})

    @property
    def cells(self) -> frozenset[str]:
        """Return all Sulston cell names.

        Returns
        -------
        frozenset[str]
            All validated cell names.

        Raises
        ------
        None

        Notes
        -----
        Design ref: task spec 0a T2.2.
        """
        return frozenset(self._records)

    @property
    def annotation_names(self) -> frozenset[str]:
        """Return all non-empty Table S6 annotation names.

        Returns
        -------
        frozenset[str]
            Distinct annotation names.

        Raises
        ------
        None

        Notes
        -----
        Design ref: task spec 0a T2.2.
        """
        return frozenset(self._annotations)

    def get(self, name: str) -> SulstonCell:
        """Return one cell record.

        Parameters
        ----------
        name : str
            Sulston cell name.

        Returns
        -------
        SulstonCell
            Cell record.

        Raises
        ------
        KeyError
            If ``name`` is unknown.

        Notes
        -----
        Design ref: task spec 0a T2.2.
        """
        return self._records[name]

    def parent(self, name: str) -> str | None:
        """Return a cell's parent.

        Parameters
        ----------
        name : str
            Sulston cell name.

        Returns
        -------
        str | None
            Parent name, or ``None`` for P0.

        Raises
        ------
        KeyError
            If ``name`` is unknown.

        Notes
        -----
        Design ref: task spec 0a T2.2.
        """
        return self._records[name].parent

    def children(self, name: str) -> tuple[str, ...]:
        """Return a cell's direct children sorted by name.

        Parameters
        ----------
        name : str
            Sulston cell name.

        Returns
        -------
        tuple[str, ...]
            Sorted direct child names.

        Raises
        ------
        KeyError
            If ``name`` is unknown.

        Notes
        -----
        Design ref: task spec 0a T2.2.
        """
        self._records[name]
        return tuple(sorted(cell.name for cell in self._records.values() if cell.parent == name))

    def ancestors(self, name: str) -> tuple[str, ...]:
        """Return ancestors nearest first and ending at P0.

        Parameters
        ----------
        name : str
            Sulston cell name.

        Returns
        -------
        tuple[str, ...]
            Ancestors excluding ``name``.

        Raises
        ------
        KeyError
            If ``name`` is unknown.

        Notes
        -----
        Design ref: task spec 0a T2.2. ``ancestors("P0")`` is empty.
        """
        current = self._records[name].parent
        result: list[str] = []
        while current is not None:
            result.append(current)
            current = self._records[current].parent
        return tuple(result)

    def descendants(self, name: str) -> frozenset[str]:
        """Return all descendants at every level.

        Parameters
        ----------
        name : str
            Sulston cell name.

        Returns
        -------
        frozenset[str]
            Descendant names excluding ``name``.

        Raises
        ------
        KeyError
            If ``name`` is unknown.

        Notes
        -----
        Design ref: task spec 0a T2.2.
        """
        result: set[str] = set()
        pending = list(self.children(name))
        while pending:
            child = pending.pop()
            result.add(child)
            pending.extend(self.children(child))
        return frozenset(result)

    def annotation_members(self, annotation_name: str) -> frozenset[str]:
        """Return the cells assigned to one annotation.

        Parameters
        ----------
        annotation_name : str
            Exact Table S6 annotation name.

        Returns
        -------
        frozenset[str]
            Cell members of the annotation.

        Raises
        ------
        KeyError
            If the annotation name is unknown.

        Notes
        -----
        Design ref: task spec 0a T2.2.
        """
        return self._annotations[annotation_name]

    def match_x_pattern(self, pattern: str) -> frozenset[str]:
        """Match a cell-name pattern where x is a lineage wildcard.

        Parameters
        ----------
        pattern : str
            Pattern using literal characters and ``x`` wildcards.

        Returns
        -------
        frozenset[str]
            Matching cell names.

        Raises
        ------
        None

        Notes
        -----
        Design ref: task spec 0a T2.2. Wildcards match only ``a``, ``p``, ``l``, ``r``,
        ``d``, or ``v``.
        """
        allowed = frozenset("aplrdv")
        matches = []
        for name in self._records:
            if len(name) != len(pattern):
                continue
            if all(
                pattern_char == "x"
                and name_char in allowed
                or pattern_char != "x"
                and pattern_char == name_char
                for pattern_char, name_char in zip(pattern, name, strict=True)
            ):
                matches.append(name)
        return frozenset(matches)
