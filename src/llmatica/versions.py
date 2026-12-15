"""Version stamps written into .litematic files.

Files must carry the stamps of the Minecraft and Litematica they are for: older stamps make Litematica on
26.3 treat a file as old and run data fixers on it.

Defaults are CONFIRMED from a schematic Litematica 0.29.2 saved on Minecraft 26.3
(2026-12-07): MinecraftDataVersion 5023, Version 7, SubVersion 1, and palettes in the legacy
{Name, Properties} shape. (Minecraft's own 26.3 chunks use {id, properties}, but Litematica does not.)
``calibrate_versions`` re-reads them from a real file and saves them to a small JSON file so they
survive restarts.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from . import env


@dataclass
class VersionStamps:
    minecraft_data_version: int = int(env.get("MC_DATA_VERSION", 5023))
    litematic_version: int = int(env.get("LITEMATIC_VERSION", 7))
    litematic_subversion: int = int(env.get("LITEMATIC_SUBVERSION", 1))
    # How block states are written in region palettes:
    #   "modern": {id, properties} (Minecraft 26.3 snapshot 7+, seen in the user's own 26.3 chunks)
    #   "legacy": {Name, Properties} (everything before)
    # Litematica 0.29.2 on 26.3 writes "legacy" (confirmed from the user's own file).
    palette_format: str = env.get("PALETTE_FORMAT", "legacy")
    source: str = "defaults (confirmed from a Litematica 0.29.2 / MC 26.3 file)"

    def as_dict(self) -> dict:
        return asdict(self)


CALIBRATION_FILE = ".llmatica_versions.json"
OLD_CALIBRATION_FILE = ".claudematica_versions.json"  # written by 1.x; still read


def save_calibration(folder: Path, stamps: VersionStamps) -> Path | None:
    try:
        folder.mkdir(parents=True, exist_ok=True)
        p = folder / CALIBRATION_FILE
        p.write_text(json.dumps(stamps.as_dict(), indent=1))
        return p
    except OSError:
        return None


def load_calibration(folder: Path | None) -> VersionStamps:
    for name in (CALIBRATION_FILE, OLD_CALIBRATION_FILE):
        if folder is None:
            break
        try:
            data = json.loads((folder / name).read_text())
            return VersionStamps(**{k: data[k] for k in VersionStamps.__dataclass_fields__ if k in data})
        except (OSError, ValueError, TypeError):
            continue
    return VersionStamps()


current = VersionStamps()
