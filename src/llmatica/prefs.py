"""Player preferences: the taste knobs each player tunes for their own builds.

Read from `<output folder>/preferences.toml` (or the file named by LLMATICA_PREFERENCES). Every key is
optional; a missing key keeps the neutral default below. Example:

    site_bias = "into"          # into | on_top | none: which concept score_variants leans to
    extras = "only_asked"       # only_asked | free: may Claude add ground, plots, paths, landscaping unasked
    walkway_min = 3             # comfort lint: walkways narrower than this read as cramped
    ceiling_min = 3             # comfort lint: rooms lower than this read as cramped
    hall_ceiling = 4            # comfort lint: big rooms lower than this read as squat
    path_width = 3              # build_path's default width
    lint_off = ["pane_corner"]  # lint rules you don't want to hear about
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields, replace
from pathlib import Path

from . import env

FILE_NAME = "preferences.toml"
CHOICES = {"site_bias": ("into", "on_top", "none"), "extras": ("only_asked", "free")}
LIMITS = {"walkway_min": (1, 9), "ceiling_min": (2, 12), "hall_ceiling": (2, 24), "path_width": (1, 9)}


@dataclass(frozen=True)
class Prefs:
    site_bias: str = "none"
    extras: str = "only_asked"
    walkway_min: int = 3
    ceiling_min: int = 3
    hall_ceiling: int = 4
    path_width: int = 3
    lint_off: tuple[str, ...] = ()
    source: str = "defaults (no preferences.toml)"
    problem: str = ""

    def as_dict(self) -> dict:
        return {f.name: list(v) if isinstance(v := getattr(self, f.name), tuple) else v for f in fields(self)
                if f.name != "problem" or self.problem}


def _check(raw: dict) -> tuple[dict, list[str]]:
    good, bad = {}, []
    keys = {f.name for f in fields(Prefs)} - {"source", "problem"}
    for k, v in raw.items():
        if k not in keys:
            bad.append(f"unknown key {k!r} (keys: {', '.join(sorted(keys))})")
        elif k in CHOICES and v not in CHOICES[k]:
            bad.append(f"{k} must be one of {', '.join(CHOICES[k])} (got {v!r})")
        elif k in LIMITS and not (isinstance(v, int) and LIMITS[k][0] <= v <= LIMITS[k][1]):
            bad.append(f"{k} must be a whole number {LIMITS[k][0]}..{LIMITS[k][1]} (got {v!r})")
        elif k == "lint_off" and not (isinstance(v, list) and all(isinstance(s, str) for s in v)):
            bad.append(f"lint_off must be a list of rule names (got {v!r})")
        else:
            good[k] = tuple(v) if k == "lint_off" else v
    return good, bad


def path_for(folder: Path | None) -> Path | None:
    given = env.get("PREFERENCES")
    if given:
        return Path(given)
    return None if folder is None else Path(folder) / FILE_NAME


def load(folder: Path | None) -> Prefs:
    """The player's preferences, or the defaults. A broken file never stops the server: the good keys are
    used, the rest fall back, and `problem` says what was wrong."""
    p = path_for(folder)
    if p is None or not p.is_file():
        return Prefs()
    try:
        raw = tomllib.loads(p.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        return Prefs(source=str(p), problem=f"could not read {p.name}: {exc}; using the defaults")
    good, bad = _check(raw)
    return replace(Prefs(), **good, source=str(p), problem="; ".join(bad))


current = Prefs()
