"""User-defined materials: name your own block choices once, then refer to them as ``@name``.

There are no built-in styles. A design's materials start empty and are whatever the user picks, e.g.
``{"wall": "white_terracotta", "frame": "spruce_log", "roof": "dark_oak_stairs"}``. Then any tool that
takes a block accepts ``@wall`` or ``@roof[half=top]``. Changing a material later does not repaint blocks
already placed (use edit_region replace for that).
"""

from __future__ import annotations

import re

_NAME = re.compile(r"^[a-z0-9_]+$")


def resolve(block: str, materials: dict[str, str]) -> str:
    if not block.startswith("@"):
        return block
    name, _, props = block[1:].partition("[")
    if name not in materials:
        have = ", ".join(f"@{k}" for k in materials) or "none yet (use set_materials)"
        raise ValueError(f"Unknown material @{name}. Defined: {have}")
    base = materials[name]
    if props:
        if "[" in base:  # merge: explicit props win
            b, _, bp = base.partition("[")
            return f"{b}[{bp.rstrip(']')},{props}"
        return f"{base}[{props}"
    return base


def check_name(name: str) -> str:
    if not _NAME.match(name):
        raise ValueError(f"Material names use a-z, 0-9 and _ only: {name!r}")
    return name
