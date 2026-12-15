"""Detail passes over a building shell. Every block and size is a parameter: nothing is preset.

A *shell* is the outer wall box: x, y, z (min corner, y = floor level of the walls), width (x),
height (y), length (z). Walls are its four vertical faces: north (z = z), south (z = z+length-1),
west (x = x), east (x = x+width-1). "Outward" is away from the inside.

Blocks are oriented for you where it matters (stairs, slabs, trapdoors, doors, panes, logs); any
property you write yourself (e.g. ``oak_stairs[half=bottom]``) wins over the automatic one.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Union

from . import blocks
from .design import Box, Design

SIDES = ("north", "south", "west", "east")
OUT = {"north": (0, -1), "south": (0, 1), "west": (-1, 0), "east": (1, 0)}
OPP = {"north": "south", "south": "north", "west": "east", "east": "west"}
# Direction in which wall_cells() runs for each side ("along" the wall).
ALONG = {"north": "east", "south": "east", "west": "south", "east": "south"}
DIR = {"north": (0, -1), "south": (0, 1), "west": (-1, 0), "east": (1, 0)}
CCW = {"north": "west", "west": "south", "south": "east", "east": "north"}

# A block parameter: a block string (or @material), or a weighted mix {block: weight}.
BlockSpec = Union[str, dict]


def pick(d: Design, spec: BlockSpec, rng: random.Random) -> str:
    """Resolve a block spec to one block string. A dict {block: weight} is a weighted random mix drawn
    from `rng` (seeded by the caller so the result is deterministic)."""
    if isinstance(spec, dict):
        if not spec:
            raise ValueError("A block mix must name at least one block")
        names = list(spec)
        weights = [float(spec[k]) for k in names]
        if any(w < 0 for w in weights) or sum(weights) <= 0:
            raise ValueError("Block mix weights must be >= 0 and not all zero")
        return d.resolve(rng.choices(names, weights)[0])
    return d.resolve(spec)


def styled(d: Design, block: str, facing: str | None = None, half: str | None = None,
           shape: str = "straight", axis: str | None = None, open_: bool | None = None) -> str:
    """Give `block` the states that apply to its kind: stairs (facing/half/shape), slabs (type=half),
    trapdoors (facing/half/open), logs (axis). Properties written explicitly in `block` win."""
    bid, props = blocks.parse(d.resolve(block))
    name = bid.split(":", 1)[1]
    auto: dict[str, str] = {}
    if name.endswith("_stairs"):
        auto = {"facing": facing or "north", "half": half or "bottom", "shape": shape}
    elif name.endswith("_slab"):
        auto = {"type": half or "bottom"}
    elif name.endswith("_trapdoor"):
        auto = {"facing": facing or "north", "half": half or "bottom",
                "open": "true" if open_ else "false"}
    elif axis and (name.endswith(("_log", "_wood", "_stem", "_hyphae")) or name in ("basalt", "polished_basalt")):
        auto = {"axis": axis}
    auto.update(props)
    return blocks.fmt(bid, auto)


def corner_piece(d: Design, block: str, ns: str, ew: str, half: str) -> str:
    """Outer-corner piece of a ring of stairs that face the wall (sides `ns` and `ew` meet here):
    stairs get facing + the matching outer_left/outer_right shape, slabs get type=half."""
    fac = OPP[ns]
    return styled(d, block, facing=fac, half=half, shape=corner_stair_shape(fac, OPP[ew]))


def wall_axis(side: str) -> str:
    """Log axis that runs along the given wall."""
    return "x" if side in ("north", "south") else "z"


def corner_stair_shape(facing: str, neighbour_facing: str) -> str:
    """Shape of an outer-corner stair whose block in front of its back (`facing` direction) is a stair
    facing `neighbour_facing` (vanilla StairBlock rule)."""
    return "outer_left" if neighbour_facing == CCW[facing] else "outer_right"


@dataclass
class Shell:
    x: int
    y: int
    z: int
    width: int
    height: int
    length: int

    @property
    def x2(self) -> int:
        return self.x + self.width - 1

    @property
    def y2(self) -> int:
        return self.y + self.height - 1

    @property
    def z2(self) -> int:
        return self.z + self.length - 1

    def at(self, side: str, i: int, t: int = 0) -> tuple[int, int]:
        """(x, z) of column `i` along a wall (index into wall_cells), moved `t` blocks outward
        (negative t = inward)."""
        cx, cz = self.wall_cells(side)[i]
        ox, oz = OUT[side]
        return cx + ox * t, cz + oz * t

    def wall_cells(self, side: str) -> list[tuple[int, int]]:
        """(x, z) of each column along a wall, corners included, in west->east / north->south order."""
        if side == "north":
            return [(x, self.z) for x in range(self.x, self.x2 + 1)]
        if side == "south":
            return [(x, self.z2) for x in range(self.x, self.x2 + 1)]
        if side == "west":
            return [(self.x, z) for z in range(self.z, self.z2 + 1)]
        if side == "east":
            return [(self.x2, z) for z in range(self.z, self.z2 + 1)]
        raise ValueError(f"side must be one of {SIDES}")


def parse_sides(sides: str | list[str] | None) -> list[str]:
    if sides is None or sides == "all":
        return list(SIDES)
    if isinstance(sides, str):
        sides = [s.strip() for s in sides.split(",") if s.strip()]
    for s in sides:
        if s not in SIDES:
            raise ValueError(f"Unknown side {s!r}; use {', '.join(SIDES)} or 'all'")
    return list(sides)


def orient(d: Design, block: str, outward: str, role: str) -> str:
    """Add the obvious states for a block mounted on a wall facing `outward`.
    role: sill | cornice | base | step | door | opening | post | beam_x | beam_z."""
    bid, props = blocks.parse(d.resolve(block))
    name = bid.split(":", 1)[1]
    auto: dict[str, str] = {}
    inward = OPP.get(outward, "north")
    if name.endswith("_stairs"):
        auto = {"facing": inward, "half": "top" if role in ("sill", "cornice") else "bottom", "shape": "straight"}
    elif name.endswith("_slab"):
        auto = {"type": "top" if role in ("sill", "cornice") else "bottom"}
    elif name.endswith("_trapdoor"):
        auto = {"facing": outward, "half": "top", "open": "false"}
    elif name.endswith("_door"):
        auto = {"facing": inward, "hinge": "left", "open": "false", "powered": "false"}
    elif name.endswith("_pane") or name == "iron_bars":
        along = ("east", "west") if outward in ("north", "south") else ("north", "south")
        auto = {s: ("true" if s in along else "false") for s in SIDES}
        auto["waterlogged"] = "false"
    elif name.endswith(("_log", "_wood", "_stem", "_hyphae")) or name in ("basalt", "polished_basalt"):
        auto = {"axis": {"post": "y", "beam_x": "x", "beam_z": "z"}.get(role, "y")}
    auto.update(props)
    return blocks.fmt(bid, auto)


def _set(d: Design, x: int, y: int, z: int, block: str) -> int:
    if d.in_bounds(x, y, z):
        d.set(x, y, z, block)
        return 1
    return 0


# ---------------------------------------------------------------- passes

def frame(d: Design, s: Shell, block: str, spacing: int = 0, top_beam: bool = True,
          bottom_beam: bool = False, sides: str | list[str] | None = None) -> int:
    """Corner posts, extra posts every `spacing` blocks along walls (0 = corners only), optional beams."""
    n = 0
    for side in parse_sides(sides):
        cells = s.wall_cells(side)
        idx = {0, len(cells) - 1}
        if spacing > 0:
            idx |= set(range(0, len(cells), spacing))
        post = orient(d, block, side, "post")
        for i in sorted(idx):
            cx, cz = cells[i]
            for yy in range(s.y, s.y2 + 1):
                n += _set(d, cx, yy, cz, post)
        beam = orient(d, block, side, "beam_x" if side in ("north", "south") else "beam_z")
        for yy, on in ((s.y2, top_beam), (s.y, bottom_beam)):
            if on:
                for i, (cx, cz) in enumerate(cells):
                    if i not in idx:
                        n += _set(d, cx, yy, cz, beam)
    return n


def windows(d: Design, s: Shell, block: BlockSpec, width: int = 2, height: int = 2, y_offset: int = 1,
            spacing: int = 2, margin: int = 1, sides: str | list[str] | None = None, sill: str | None = None,
            lintel: str | None = None, keep_clear_center: int | dict[str, int] = 0, levels: list[int] | None = None, *,
            depth: int = 0, reveal: BlockSpec | None = None, shutters: str | None = None,
            frame_block: BlockSpec | None = None, frame_out: int = 0, head: str = "flat",
            arch_block: str | None = None, seed: int = 0) -> dict:
    """Cut evenly spaced windows into the walls and fill them.
    block: the glass/pane (or a weighted mix {block: weight}; panes get connected along the wall).
    y_offset: window bottom above s.y. levels: several y_offsets (one row of windows per floor).
    margin: solid blocks kept next to each corner. keep_clear_center: skip windows within this many blocks
    of a wall's centre (leave room for a door); a dict {side: n} clears only those sides. sill: placed
    outside, under each window. lintel: placed in the wall above each window, one wider on each side.
    depth: 0 = glass flush in the wall; k > 0 = glass set k blocks inward, the opening cells in front of it
    cleared to air. reveal: block lining the sides, top and bottom of that recess (at 1..k inward) so a thin
    wall stays closed. shutters: a trapdoor block hung open flat against the outside wall on both sides of
    each window. frame_block: a ring around each opening, `frame_out` blocks outward of the wall face
    (0 = replaces the wall blocks around the opening). head: "flat" or "arch" (arch: upside-down
    `arch_block` stairs in the two top corners of the opening, facing the jambs). seed: for block mixes."""
    if head not in ("flat", "arch"):
        raise ValueError("head must be 'flat' or 'arch'")
    if head == "arch" and not arch_block:
        raise ValueError("head='arch' needs arch_block (a stairs block)")
    if depth < 0:
        raise ValueError("depth must be >= 0")
    if isinstance(keep_clear_center, dict):
        bad = [k for k in keep_clear_center if k not in OUT]
        if bad:
            raise ValueError(f"keep_clear_center: unknown side {bad[0]!r}; use north, south, east or west")
        clear_by_side = {k: int(v) for k, v in keep_clear_center.items()}
    else:
        clear_by_side = {k: int(keep_clear_center) for k in OUT}
    rng = random.Random(seed)
    made = 0
    n = 0
    for side in parse_sides(sides):
        cells = s.wall_cells(side)
        inner = cells[1 + margin:len(cells) - 1 - margin]
        avail = len(inner)
        count = (avail + spacing) // (width + spacing) if avail >= width else 0
        if count <= 0:
            continue
        used = count * width + (count - 1) * spacing
        start = (avail - used) // 2
        centre = (len(cells) - 1) / 2
        ox, oz = OUT[side]
        beam = "beam_x" if side in ("north", "south") else "beam_z"
        back, fwd = OPP[ALONG[side]], ALONG[side]
        for lvl in (levels or [y_offset]):
            y0 = s.y + lvl
            y1 = y0 + height - 1
            for k in range(count):
                cols = inner[start + k * (width + spacing): start + k * (width + spacing) + width]
                idxs = [cells.index(c) for c in cols]
                clear = clear_by_side.get(side, 0)
                if clear and any(abs(i - centre) <= clear for i in idxs):
                    continue
                made += 1
                a, b = idxs[0], idxs[-1]
                if frame_block:
                    for i in range(a - 1, b + 2):
                        for yy in range(y0 - 1, y1 + 2):
                            if a <= i <= b and y0 <= yy <= y1:
                                continue
                            role = "post" if i in (a - 1, b + 1) else beam
                            fx, fz = s.at(side, i, frame_out) if 0 <= i < len(cells) else (None, None)
                            if fx is None:
                                ax, az = s.at(side, max(0, min(i, len(cells) - 1)), frame_out)
                                dx, dz = DIR[fwd if i > b else back]
                                fx, fz = ax + dx, az + dz
                            n += _set(d, fx, yy, fz, orient(d, pick(d, frame_block, rng), side, role))
                for i in idxs:
                    for yy in range(y0, y1 + 1):
                        for t in range(0, -depth, -1):
                            cx, cz = s.at(side, i, t)
                            n += _set(d, cx, yy, cz, blocks.AIR)
                        cx, cz = s.at(side, i, -depth)
                        n += _set(d, cx, yy, cz, orient(d, pick(d, block, rng), side, "opening"))
                    if sill:
                        cx, cz = s.at(side, i, 1)
                        n += _set(d, cx, y0 - 1, cz, orient(d, sill, side, "sill"))
                if reveal and depth > 0:
                    for t in range(1, depth + 1):
                        for yy in range(y0, y1 + 1):
                            for i in (a - 1, b + 1):
                                if 0 <= i < len(cells):
                                    cx, cz = s.at(side, i, -t)
                                    n += _set(d, cx, yy, cz, pick(d, reveal, rng))
                        for i in idxs:
                            for yy in (y0 - 1, y1 + 1):
                                cx, cz = s.at(side, i, -t)
                                n += _set(d, cx, yy, cz, pick(d, reveal, rng))
                if head == "arch" and width >= 2:
                    for i, fac in ((a, back), (b, fwd)):
                        cx, cz = s.at(side, i, 0)
                        n += _set(d, cx, y1, cz, styled(d, arch_block, facing=fac, half="top"))
                if lintel:
                    for i in range(max(0, a - 1), min(len(cells), b + 2)):
                        cx, cz = cells[i]
                        n += _set(d, cx, y1 + 1, cz, orient(d, lintel, side, beam))
                if shutters:
                    gap = 1 if frame_block and frame_out >= 1 else 0
                    for i in (a - 1 - gap, b + 1 + gap):
                        if 0 <= i < len(cells):
                            cx, cz = s.at(side, i, 1)
                        else:
                            ax, az = s.at(side, a if i < a else b, 1)
                            dx, dz = DIR[back if i < a else fwd]
                            off = (a - i) if i < a else (i - b)
                            cx, cz = ax + dx * off, az + dz * off
                        for yy in range(y0, y1 + 1):
                            n += _set(d, cx, yy, cz, styled(d, shutters, facing=side, half="bottom", open_=True))
    return {"windows": made, "blocks": n}


def band(d: Design, s: Shell, y: int, block: str, outward: bool = True, half: str = "top",
         sides: str | list[str] | None = None, corners: bool = True) -> int:
    """A horizontal ring at height y. outward=True puts it one block outside the walls (stairs become a
    cornice when half=top, a plinth when half=bottom); outward=False replaces the wall blocks themselves."""
    n = 0
    role = "cornice" if half == "top" else "base"
    for side in parse_sides(sides):
        ox, oz = OUT[side] if outward else (0, 0)
        b = orient(d, block, side, role)
        for cx, cz in s.wall_cells(side):
            n += _set(d, cx + ox, y, cz + oz, b)
    if outward and corners:
        hv = "top" if half == "top" else "bottom"
        for cx, cz, ns, ew in ((s.x - 1, s.z - 1, "north", "west"), (s.x2 + 1, s.z - 1, "north", "east"),
                               (s.x - 1, s.z2 + 1, "south", "west"), (s.x2 + 1, s.z2 + 1, "south", "east")):
            n += _set(d, cx, y, cz, corner_piece(d, block, ns, ew, hv))
    return n


def door(d: Design, s: Shell, side: str, block: str, offset: int | None = None, width: int = 1,
         light: str | None = None, step: str | None = None, frame_block: str | None = None,
         path: str | None = None, path_length: int = 0, *, depth: int = 0, reveal: BlockSpec | None = None,
         canopy: BlockSpec | None = None, canopy_depth: int = 1, canopy_overhang: int = 1,
         canopy_height: int = 2, seed: int = 0) -> dict:
    """Doorway in a wall: clears a 2-high opening (width 1 or 2) at `offset` along the wall
    (default: centre), places the door, and optionally lights beside it (in the wall, one above floor),
    a step outside one below the floor, a frame around the opening and a path leading out.
    depth: 0 = door in the wall plane; k > 0 = recessed doorway, door set k blocks inward with the cells in
    front cleared to air. reveal: block lining the sides and top of the recess (1..k inward).
    canopy: slab/stairs/block hood outside above the door at `canopy_height` above s.y, sticking out
    `canopy_depth` blocks and `canopy_overhang` blocks wider than the opening on each side (stairs slope
    down away from the wall, slabs are bottom slabs; explicit properties win). seed: for block mixes."""
    side = parse_sides(side)[0]
    cells = s.wall_cells(side)
    i0 = (len(cells) - width) // 2 if offset is None else offset
    if not 1 <= i0 <= len(cells) - 1 - width:
        raise ValueError(f"Door offset must keep it off the corners (1..{len(cells) - 1 - width})")
    if depth < 0:
        raise ValueError("depth must be >= 0")
    rng = random.Random(seed)
    ox, oz = OUT[side]
    n = 0
    for k in range(width):
        bid, props = blocks.parse(orient(d, block, side, "door"))
        if width == 2:
            props["hinge"] = "left" if k == 0 else "right"
        for t in range(0, -depth, -1):
            cx, cz = s.at(side, i0 + k, t)
            for yy in (s.y, s.y + 1):
                n += _set(d, cx, yy, cz, blocks.AIR)
        cx, cz = s.at(side, i0 + k, -depth)
        n += _set(d, cx, s.y, cz, blocks.fmt(bid, {**props, "half": "lower"}))
        n += _set(d, cx, s.y + 1, cz, blocks.fmt(bid, {**props, "half": "upper"}))
        cx, cz = cells[i0 + k]
        if step:
            n += _set(d, cx + ox, s.y - 1, cz + oz, orient(d, step, side, "step"))
        for p in range(path_length if path else 0):
            n += _set(d, cx + ox * (p + 1 + (1 if step else 0)), s.y - 1 - (1 if step else 0),
                      cz + oz * (p + 1 + (1 if step else 0)), d.resolve(path))
    if reveal and depth > 0:
        for t in range(1, depth + 1):
            for yy in (s.y, s.y + 1):
                for j in (i0 - 1, i0 + width):
                    cx, cz = s.at(side, j, -t)
                    n += _set(d, cx, yy, cz, pick(d, reveal, rng))
            for k in range(width):
                cx, cz = s.at(side, i0 + k, -t)
                n += _set(d, cx, s.y + 2, cz, pick(d, reveal, rng))
    if frame_block:
        fb_side = orient(d, frame_block, side, "post")
        for j in (i0 - 1, i0 + width):
            if 0 <= j < len(cells):
                cx, cz = cells[j]
                for yy in range(s.y, s.y + 3):
                    n += _set(d, cx, yy, cz, fb_side)
        for k in range(width):
            cx, cz = cells[i0 + k]
            n += _set(d, cx, s.y + 2, cz, orient(d, frame_block, side,
                                                 "beam_x" if side in ("north", "south") else "beam_z"))
    if light:
        for j in (i0 - 1 - (1 if frame_block else 0), i0 + width + (1 if frame_block else 0)):
            if 0 < j < len(cells) - 1:
                cx, cz = cells[j]
                n += _set(d, cx, s.y + 1, cz, d.resolve(light))
    if canopy:
        ax, az = cells[i0]
        fx, fz = DIR[ALONG[side]]
        for j in range(-canopy_overhang, width + canopy_overhang):
            for t in range(1, canopy_depth + 1):
                cx, cz = ax + fx * j + ox * t, az + fz * j + oz * t
                n += _set(d, cx, s.y + canopy_height, cz,
                          styled(d, pick(d, canopy, rng), facing=OPP[side], half="bottom"))
    dx, dz = s.at(side, i0, -depth)
    return {"door_at": [dx, s.y, dz], "blocks": n}


def floors(d: Design, s: Shell, block: str, every: int, include_ground: bool = True) -> int:
    """Interior floors inside the walls at s.y-1 (ground floor) and every `every` blocks up."""
    n = 0
    ys = ([s.y - 1] if include_ground else []) + list(range(s.y + every - 1, s.y2, every))
    for yy in ys:
        if 0 <= yy < d.size[1]:
            n += d.fill(Box(s.x + 1, yy, s.z + 1, s.x2 - 1, yy, s.z2 - 1), block)
    return n


def hip_roof(d: Design, x: int, y: int, z: int, width: int, length: int, stairs: str,
             top: str | None = None, overhang: int = 0, corner: str | None = None) -> int:
    """Four-sided roof: rings of stairs climbing inward. `top` fills the flat ridge/peak (defaults to the
    matching slab). `corner` replaces the four corner stairs of each ring (e.g. a full block)."""
    x0, z0, x1, z1 = x - overhang, z - overhang, x + width - 1 + overhang, z + length - 1 + overhang
    sid, sprops = blocks.parse(d.resolve(stairs))
    n = 0
    i = 0
    while x1 - x0 >= 2 and z1 - z0 >= 2:
        yy = y + i
        for side in SIDES:
            fac = OPP[side]  # climbing inward
            st = blocks.fmt(sid, {"facing": fac, "half": "bottom", "shape": "straight", **sprops})
            if side == "north":
                cells = [(xx, z0) for xx in range(x0, x1 + 1)]
            elif side == "south":
                cells = [(xx, z1) for xx in range(x0, x1 + 1)]
            elif side == "west":
                cells = [(x0, zz) for zz in range(z0 + 1, z1)]
            else:
                cells = [(x1, zz) for zz in range(z0 + 1, z1)]
            for cx, cz in cells:
                n += _set(d, cx, yy, cz, st)
        if corner:
            for cx, cz in ((x0, z0), (x1, z0), (x0, z1), (x1, z1)):
                n += _set(d, cx, yy, cz, d.resolve(corner))
        x0, z0, x1, z1 = x0 + 1, z0 + 1, x1 - 1, z1 - 1
        i += 1
    if x1 >= x0 and z1 >= z0:
        cap = d.resolve(top) if top else blocks.fmt(sid.replace("_stairs", "_slab"), {"type": "bottom"})
        for cx in range(x0, x1 + 1):
            for cz in range(z0, z1 + 1):
                n += _set(d, cx, y + i, cz, cap)
    return n


def flat_roof(d: Design, s: Shell, block: str, parapet: str | None = None, parapet_height: int = 1,
              overhang: int = 0) -> int:
    """Flat roof on top of the shell (at s.y2 + 1), with an optional parapet ring around its edge."""
    yy = s.y2 + 1
    n = 0
    b = d.resolve(block)
    for cx in range(s.x - overhang, s.x2 + overhang + 1):
        for cz in range(s.z - overhang, s.z2 + overhang + 1):
            n += _set(d, cx, yy, cz, b)
    if parapet:
        p = Shell(s.x - overhang, yy + 1, s.z - overhang, s.width + 2 * overhang, parapet_height,
                  s.length + 2 * overhang)
        for side in SIDES:
            pb = orient(d, parapet, side, "post")
            for cx, cz in p.wall_cells(side):
                for h in range(parapet_height):
                    n += _set(d, cx, p.y + h, cz, pb)
    return n
