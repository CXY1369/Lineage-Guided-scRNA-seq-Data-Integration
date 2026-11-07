"""Define exceptions used by the lineage-guided integration data layer.

Inputs
------
None.

Outputs
-------
Typed exception classes for data and provenance failures.

Design references
-----------------
Implementation charter §6.8 and task spec 0a T0.4.
"""

from __future__ import annotations


class LgiError(Exception):
    """Base class for all project errors."""


class DataContractError(LgiError, ValueError):
    """Input data does not match the documented format or a pinned count."""


class UnresolvableLabelError(LgiError, ValueError):
    """A label cannot be mapped to any Sulston cell."""


class ChecksumError(LgiError):
    """A file's SHA-256 differs from the expected value."""


ESTIMATION_REASONS = (
    "too_few_cells",
    "too_few_df",
    "nonpositive_variance",
    "collinear_centroids",
    "degenerate_direction",
    "parallel_lines",
    "no_overlap",
    "no_convergence",
)


class EstimationError(LgiError, ValueError):
    """An estimate is undefined for the given data."""

    def __init__(self, reason: str, message: str) -> None:
        if reason not in ESTIMATION_REASONS:
            raise ValueError(f"unknown estimation reason: {reason!r}")
        super().__init__(message)
        self.reason = reason
