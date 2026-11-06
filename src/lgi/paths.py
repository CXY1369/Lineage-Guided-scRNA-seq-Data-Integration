"""Define project paths and validate required files.

Inputs
------
Filesystem paths supplied by callers.

Outputs
-------
Project-rooted ``pathlib.Path`` constants and validated paths.

Design references
-----------------
Task spec 0a T0.3.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DERIVED_DIR = DATA_DIR / "derived"
RUNS_DIR = DERIVED_DIR / "runs"


def require_file(path: Path) -> Path:
    """Return an existing file path.

    Parameters
    ----------
    path : Path
        Path that must identify an existing regular file.

    Returns
    -------
    Path
        The unchanged input path.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist as a regular file.

    Notes
    -----
    Design ref: task spec 0a T0.3.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Required file does not exist: {path}")
    return path
