"""Session state: named designs, undo history, snapshots, and file locations."""

from __future__ import annotations

import glob
import re
from pathlib import Path

from . import blocks, env
from .design import Design

UNDO_LIMIT = 30


def _env_path(var: str) -> Path | None:
    v = env.get(var)
    return Path(v).expanduser() if v else None


class Workspace:
    def __init__(self) -> None:
        self.designs: dict[str, Design] = {}
        self.history: dict[str, list[Design]] = {}
        self.snapshots: dict[str, dict[str, Design]] = {}
        # Where Litematica looks for schematics (read side). Usually <instance>/schematics.
        self.schematics_dir = _env_path("SCHEMATICS_DIR")
        # Where we write. Defaults to <schematics_dir>/llmatica so we never mix with the user's files.
        out = _env_path("OUTPUT_DIR")
        if out is None and self.schematics_dir is not None:
            out = env.output_folder(self.schematics_dir)
        self.output_dir = out or Path.cwd() / "llmatica_out"

    # ------------------------------------------------------------ designs
    def get(self, name: str) -> Design:
        if name not in self.designs:
            known = ", ".join(self.designs) or "none yet"
            raise ValueError(f"No design called {name!r}. Open designs: {known}")
        return self.designs[name]

    def add(self, d: Design, replace: bool = False) -> Design:
        if d.name in self.designs and not replace:
            raise ValueError(f"A design called {d.name!r} is already open. Pick another name or close it.")
        d.known = blocks.KNOWN  # from here on, new blocks must be real ones
        self.designs[d.name] = d
        self.history[d.name] = []
        self.snapshots.setdefault(d.name, {})
        return d

    def close(self, name: str) -> None:
        self.get(name)
        for store in (self.designs, self.history, self.snapshots):
            store.pop(name, None)

    def checkpoint(self, name: str) -> Design:
        """Call before an edit: stores an undo copy and returns the live design."""
        d = self.get(name)
        h = self.history[name]
        h.append(d.clone())
        del h[:-UNDO_LIMIT]
        return d

    def undo(self, name: str, steps: int = 1) -> int:
        self.get(name)
        h = self.history[name]
        done = 0
        while h and done < steps:
            self.designs[name] = h.pop()
            done += 1
        return done

    def snapshot(self, name: str, label: str) -> None:
        self.snapshots[name][label] = self.get(name).clone()

    def resolve(self, name: str, ref: str) -> Design:
        """'current', 'terrain' (the original site) or a snapshot label."""
        if ref == "current":
            return self.get(name)
        if ref == "terrain":
            d = self.get(name)
            if d.terrain is None:
                raise ValueError(f"{name!r} has no terrain (load a site with read_site)")
            return d.terrain_view()
        snaps = self.snapshots.get(name, {})
        if ref not in snaps:
            raise ValueError(f"No snapshot {ref!r} for {name!r}. Have: {', '.join(snaps) or 'none'}, or 'current'")
        return snaps[ref]

    # ------------------------------------------------------------ files
    def resolve_read_path(self, path: str) -> Path:
        p = Path(path).expanduser()
        if not p.is_absolute():
            for base in (self.output_dir, self.schematics_dir):
                if base is not None and (base / p).exists():
                    return base / p
            if self.schematics_dir is not None:
                p = self.schematics_dir / p
        if p.suffix.lower() != ".litematic":
            raise ValueError("Only .litematic files can be read")
        if not p.exists():
            raise FileNotFoundError(f"{p} does not exist")
        return p

    def next_output_path(self, stem: str) -> Path:
        """<output_dir>/<stem>_vN.litematic with the first free N. Never overwrites."""
        stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", stem).strip("_") or "design"
        stem = re.sub(r"_v\d+$", "", stem)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        n = 1
        # any file of that version (a note or state left after its .litematic was deleted) takes the number
        while any(self.output_dir.glob(f"{glob.escape(stem)}_v{n}.*")):
            n += 1
        return self.output_dir / f"{stem}_v{n}.litematic"

    def list_files(self) -> dict:
        out: dict[str, list[str]] = {}
        for label, base in (("output_dir", self.output_dir), ("schematics_dir", self.schematics_dir)):
            if base is not None and base.exists():
                out[label] = sorted(str(p.relative_to(base)) for p in base.rglob("*.litematic"))[:200]
        return out
