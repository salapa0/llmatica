"""Handoff: what a player needs to build a saved design in survival.

A build order (dig first, then layers bottom to top, the fragile pieces last), the placement corner and the
shopping list, as a short note saved beside the schematic.
"""

from __future__ import annotations

import numpy as np

from . import blocks
from .design import Design

BAND = 4  # layers per step: about what a player places from one standing height
_LAST = ("_door", "glass_pane", "iron_bars", "lantern", "torch", "candle", "_sign", "banner", "flower_pot",
         "_button", "lever", "chain")


def build_order(d: Design) -> list[dict]:
    """Steps in build order. y ranges are world y when the design knows its origin, else design y."""
    ch = d.changed_mask()
    placed = ch & (d.data != 0)
    dug = ch & (d.data == 0)
    oy = d.world_origin[1] if d.world_origin is not None else 0
    names = [blocks.base_id(b).split(":")[-1] for b in d.palette]
    last_t = np.array([any(k in n for k in _LAST) for n in names])
    fragile = placed & last_t[d.data]
    solid = placed & ~fragile
    steps: list[dict] = []
    if dug.any():
        ys = np.nonzero(dug.any(axis=(0, 2)))[0]
        steps.append({"do": "dig out", "blocks": int(dug.sum()), "y": [int(ys[0]) + oy, int(ys[-1]) + oy]})
    ys = np.nonzero(solid.any(axis=(0, 2)))[0]
    if len(ys):
        for y0 in range(int(ys[0]), int(ys[-1]) + 1, BAND):
            band = solid[:, y0:y0 + BAND]
            if not band.any():
                continue
            have = np.nonzero(band.any(axis=(0, 2)))[0] + y0
            ids, counts = np.unique(d.data[:, y0:y0 + BAND][band], return_counts=True)
            main: dict[str, int] = {}
            for i, c in zip(ids, counts):
                main[names[int(i)]] = main.get(names[int(i)], 0) + int(c)
            steps.append({"do": "place layers", "blocks": int(band.sum()),
                          "y": [int(have[0]) + oy, int(have[-1]) + oy],
                          "main": sorted(main.items(), key=lambda t: -t[1])[:5]})
    if fragile.any():
        ids, counts = np.unique(d.data[fragile], return_counts=True)
        what: dict[str, int] = {}
        for i, c in zip(ids, counts):
            what[names[int(i)]] = what.get(names[int(i)], 0) + int(c)
        steps.append({"do": "last: doors, glass and lights", "blocks": int(fragile.sum()),
                      "main": sorted(what.items(), key=lambda t: -t[1])})
    for i, s in enumerate(steps, 1):
        s["step"] = i
    return steps


def markdown(d: Design, file_name: str, place_at: list[int] | None = None) -> str:
    """The note saved beside the schematic: where to place it, what to bring, what order to build in."""
    lines = [f"# Handoff: {file_name}", ""]
    if place_at is not None:
        lines.append(f"**Place at (world):** {', '.join(str(v) for v in place_at)} (the schematic's minimum "
                     "corner, set as the Litematica placement origin)")
    else:
        lines.append("**Place at:** the same corner as the site capture (no world origin recorded)")
    summary = d.build_summary()
    lines += ["", "## Shopping list", ""]
    lines += [f"- {b}: {n}" for b, n in summary["shopping_list"].items()] or ["- nothing to place"]
    lines += ["", "## Build order", ""]
    for s in build_order(d):
        where = f" (y {s['y'][0]}..{s['y'][1]})" if "y" in s else ""
        main = ", ".join(f"{n} {c}" for n, c in s.get("main", []))
        lines.append(f"{s['step']}. **{s['do']}**{where}: {s['blocks']} blocks" + (f" ({main})" if main else ""))
    return "\n".join(lines) + "\n"
