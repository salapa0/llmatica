"""Settings from the environment: LLMATICA_<NAME>, or the 1.x name CLAUDEMATICA_<NAME> (still read, so an
existing Claude Desktop config keeps working after the rename)."""

from __future__ import annotations

import os
from pathlib import Path

PREFIXES = ("LLMATICA_", "CLAUDEMATICA_")
OLD_FOLDER, NEW_FOLDER = "claudematica", "llmatica"


def get(name: str, default: str | None = None) -> str | None:
    for prefix in PREFIXES:
        v = os.environ.get(prefix + name)
        if v:
            return v
    return default


def output_folder(schematics_dir: Path) -> Path:
    """<schematics>/llmatica, or <schematics>/claudematica when only that exists (a 1.x install's saves,
    rules and preferences stay where they are)."""
    new, old = Path(schematics_dir) / NEW_FOLDER, Path(schematics_dir) / OLD_FOLDER
    return old if old.is_dir() and not new.exists() else new
