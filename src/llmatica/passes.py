"""Registry of detail passes exposed to Claude through a few MCP tools (keeps the tool list short).

Every pass takes explicit blocks and parameters from the caller. Nothing here is a preset style.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable

from . import details, roofs, variation, walls
from .design import Box, Design

# name -> (function, needs a shell)
WALL_PASSES: dict[str, tuple[Callable, bool]] = {
    "frame": (details.frame, True),
    "windows": (details.windows, True),
    "door": (details.door, True),
    "band": (details.band, True),
    "floors": (details.floors, True),
    "flat_roof": (details.flat_roof, True),
    "relief": (walls.relief, True),
    "pilasters": (walls.pilasters, True),
    "ledge": (walls.ledge, True),
    "corbels": (walls.corbels, True),
    "beams": (walls.beams, True),
    "braces": (walls.braces, True),
    "eaves": (roofs.eaves, True),
}

ROOFS: dict[str, Callable] = {
    "gable": roofs.gable_roof,
    "hip": roofs.hip_roof,
    "shed": roofs.shed_roof,
    "dormer": roofs.dormer,
}

VARIATION: dict[str, Callable] = {
    "mix": variation.mix,
    "preview": variation.preview_mix_stats,
    "weather": variation.weather,
    "scatter": variation.scatter,
}

_SKIP = {"d", "s", "box"}


def _first_line(fn: Callable) -> str:
    para = (inspect.getdoc(fn) or "").strip().split("\n\n")[0]
    return " ".join(para.split())


def signature(fn: Callable) -> str:
    parts = []
    for p in inspect.signature(fn).parameters.values():
        if p.name in _SKIP or p.kind in (p.VAR_KEYWORD, p.VAR_POSITIONAL):
            continue
        parts.append(p.name if p.default is inspect.Parameter.empty else f"{p.name}={p.default!r}")
    return ", ".join(parts)


def catalogue(table: dict) -> str:
    lines = []
    for k, v in table.items():
        fn = v[0] if isinstance(v, tuple) else v
        lines.append(f"- {k}({signature(fn)}): {_first_line(fn)}")
    return "\n".join(lines)


def lookup(name: str) -> Callable:
    for table in (WALL_PASSES, ROOFS, VARIATION):
        if name in table:
            v = table[name]
            return v[0] if isinstance(v, tuple) else v
    raise ValueError(f"Unknown pass {name!r}. Options: {', '.join([*WALL_PASSES, *ROOFS, *VARIATION])}")


def help_for(name: str) -> dict:
    fn = lookup(name)
    return {"pass": name, "params": signature(fn), "doc": inspect.getdoc(fn) or ""}


def _check(fn: Callable, params: dict[str, Any]) -> None:
    sig = inspect.signature(fn).parameters
    if any(p.kind == p.VAR_KEYWORD for p in sig.values()):
        fn = variation.mix  # preview forwards everything to mix
    allowed = {p for p in inspect.signature(fn).parameters if p not in _SKIP}
    bad = sorted(set(params) - allowed)
    if bad:
        raise ValueError(f"Unknown params {bad}. Accepted: {signature(fn)}")


def _result(r: Any) -> dict:
    return r if isinstance(r, dict) else {"blocks": int(r)}


def run_wall_pass(d: Design, name: str, shell: dict[str, int], params: dict[str, Any]) -> dict:
    if name not in WALL_PASSES:
        raise ValueError(f"Unknown wall pass {name!r}. Options: {', '.join(WALL_PASSES)}")
    fn, _ = WALL_PASSES[name]
    _check(fn, params)
    try:
        s = details.Shell(**{k: int(shell[k]) for k in ("x", "y", "z", "width", "height", "length")})
    except KeyError as e:
        raise ValueError("shell needs x, y, z, width, height, length (the outer wall box; y = wall base)") from e
    return _result(fn(d, s, **params))


def run_roof(d: Design, kind: str, params: dict[str, Any]) -> dict:
    if kind not in ROOFS:
        raise ValueError(f"Unknown roof kind {kind!r}. Options: {', '.join(ROOFS)}")
    fn = ROOFS[kind]
    _check(fn, params)
    return _result(fn(d, **params))


def run_variation(d: Design, action: str, box: list[int] | None, params: dict[str, Any]) -> dict:
    if action not in VARIATION:
        raise ValueError(f"Unknown action {action!r}. Options: {', '.join(VARIATION)}")
    fn = VARIATION[action]
    _check(fn, params)
    b = None
    if box is not None:
        if len(box) != 6:
            raise ValueError("box is [x1, y1, z1, x2, y2, z2] or null for the whole design")
        b = Box(*map(int, box))
        d.check_box(b)
    return _result(fn(d, b, **params))
