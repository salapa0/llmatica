"""Connection states for panes, iron bars, fences and walls.

The game only works these out when a player places the block. A schematic stores the state as written, so a
bare "glass_pane" is a lone post (all sides false) in Litematica's ghost and printer. Fill them in from the
neighbours before saving.
"""

from __future__ import annotations

import numpy as np

from . import blocks
from .design import Design

_SIDES = {"north": (0, -1), "south": (0, 1), "west": (-1, 0), "east": (1, 0)}
_NOT_FULL = ("glass_pane", "bars", "fence", "wall", "chain", "trapdoor", "slab", "stairs", "lantern", "door",
             "leaves", "torch", "sign", "banner", "carpet", "button", "lever", "rail", "flower", "sapling",
             "plate", "candle", "head", "skull", "pot", "ladder", "vine", "scaffolding")


def _kind(name: str) -> str | None:
    short = name.split(":")[-1]
    if short.endswith("glass_pane") or short == "iron_bars":
        return "pane"
    if short.endswith("_fence"):
        return "nether_fence" if "nether" in short else "fence"
    if short.endswith("_wall") and not any(k in short for k in ("torch", "sign", "banner", "head", "skull", "fan")):
        return "wall"
    return None


def _full(name: str) -> bool:
    short = name.split(":")[-1]
    if blocks.is_air(name) or short in ("water", "lava", "bubble_column"):
        return False
    if short.endswith("grass") or short in ("fern", "tall_grass", "dead_bush", "snow"):
        return False
    return not any(k in short for k in _NOT_FULL)


def _joins(kind: str, other: str | None, full: bool) -> bool:
    if full:
        return True
    if other is None:
        return False
    if kind == "pane":
        return other in ("pane", "wall")
    if kind in ("fence", "nether_fence"):
        return other == kind
    return other in ("wall", "pane", "fence", "nether_fence") if kind == "wall" else False


def connect(d: Design) -> int:
    """Set north/south/east/west (and a wall's up) on every pane, bar, fence and wall from its neighbours, in
    place. Returns how many blocks changed state."""
    info: list[tuple] = []

    def grow() -> None:  # d.set adds palette entries as states change
        for b in d.palette[len(info):]:
            name, props = blocks.parse(b)
            gate = name.endswith("fence_gate")
            info.append((None if gate else _kind(name), _full(name) and not gate, gate, name, props))

    grow()
    kinds = np.array([k is not None for k, *_ in info])
    if not kinds.any():
        return 0
    w, h, l = d.data.shape
    changed = 0
    for x, y, z in np.argwhere(kinds[d.data]):
        grow()
        kind, _, _, name, props = info[d.data[x, y, z]]
        new = dict(props)
        joined = {}
        for side, (dx, dz) in _SIDES.items():
            nx, nz = x + dx, z + dz
            if not (0 <= nx < w and 0 <= nz < l):
                joined[side] = False
                continue
            ok, full, gate, *_ = info[d.data[nx, y, nz]]
            joined[side] = _joins(kind, ok, full) or (gate and kind != "pane")
        if kind == "wall":
            for side, j in joined.items():
                new[side] = "low" if j else "none"
            straight = joined == {"north": True, "south": True, "west": False, "east": False} or \
                joined == {"north": False, "south": False, "west": True, "east": True}
            above = info[d.data[x, y + 1, z]] if y + 1 < h else None
            new["up"] = "false" if straight and not (above and above[0] == "wall") else "true"
        else:
            for side, j in joined.items():
                new[side] = "true" if j else "false"
        if new != props:
            d.set(int(x), int(y), int(z), blocks.fmt(name, new))
            changed += 1
    return changed
