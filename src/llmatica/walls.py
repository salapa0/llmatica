"""Wall depth and trim: relief panels and insets, pilasters, ledges, corbels, timber beams and braces.

Every block is chosen by the caller; nothing is preset. Any block parameter accepts a block string,
an ``@material``, or a weighted mix ``{"block_a": 3, "block_b": 1}`` drawn with the given ``seed``
(same seed -> same result). Stairs, slabs, logs and trapdoors get their states set for you; properties
you write yourself (``oak_stairs[half=bottom]``) win.

All functions work on a `details.Shell` (the outer wall box). Conventions:
- ``sides``: "all", "north,south" or a list. Walls run west->east (north/south) or north->south (west/east).
- ``along_start`` / ``along_end``: inclusive column indices along a wall, 0 = first corner column
  (west or north end), width-1 / length-1 = the other corner. None = whole wall.
- ``y_start`` / ``y_end``: inclusive absolute design y. None = the shell's wall range (s.y .. s.y2).
- "outward" = away from the building. Cells that fall outside the design are skipped silently.
"""

from __future__ import annotations

import random

from .design import Design
from .details import ALONG, OPP, OUT, BlockSpec, Shell, _set, corner_piece, parse_sides, pick, styled, wall_axis


def _corner_xz(s: Shell, ns: str, ew: str) -> tuple[int, int, int, int]:
    """(corner x, corner z, outward dx, outward dz) of the corner where walls ns and ew meet."""
    cx = s.x if ew == "west" else s.x2
    cz = s.z if ns == "north" else s.z2
    return cx, cz, OUT[ew][0], OUT[ns][1]


def _corners(sides: list[str]):
    for ns in ("north", "south"):
        for ew in ("west", "east"):
            if ns in sides and ew in sides:
                yield ns, ew


def _yrange(s: Shell, y_start: int | None, y_end: int | None) -> range:
    a = s.y if y_start is None else y_start
    b = s.y2 if y_end is None else y_end
    return range(min(a, b), max(a, b) + 1)


def _along(s: Shell, side: str, start: int | None, end: int | None, lo: int = 0) -> range:
    cells = s.wall_cells(side)
    a = lo if start is None else max(lo, start)
    b = len(cells) - 1 - lo if end is None else min(len(cells) - 1 - lo, end)
    return range(a, b + 1)


def relief(d: Design, s: Shell, block: BlockSpec, depth: int, sides: str | list[str] | None = "all",
           along_start: int | None = None, along_end: int | None = None, y_start: int | None = None,
           y_end: int | None = None, corners: bool = True, seed: int = 0) -> dict:
    """Give a wall area depth. depth > 0: an outset panel `depth` blocks thick built outward from the wall
    face over the chosen columns and y range (with `corners`, the square where two outset walls meet is
    filled when both run to that corner). depth < 0: an inset - the wall face moves |depth| blocks inward:
    the old wall cells and the cells in front of the new face are cleared to air, `block` becomes the new
    face, and the recess's sides/top/bottom (inside the wall range) are lined with `block` so the building
    stays closed. Insets never touch the corner columns. Returns {"blocks": n}."""
    rng = random.Random(seed)
    n = 0
    sides_l = parse_sides(sides)
    ys = _yrange(s, y_start, y_end)
    if depth == 0:
        return {"blocks": 0}
    if depth > 0:
        for side in sides_l:
            for i in _along(s, side, along_start, along_end):
                for t in range(1, depth + 1):
                    cx, cz = s.at(side, i, t)
                    for yy in ys:
                        n += _set(d, cx, yy, cz, pick(d, block, rng))
        if corners and along_start is None and along_end is None:
            for ns, ew in _corners(sides_l):
                cx, cz, dx, dz = _corner_xz(s, ns, ew)
                for a in range(1, depth + 1):
                    for b in range(1, depth + 1):
                        for yy in ys:
                            n += _set(d, cx + dx * a, yy, cz + dz * b, pick(d, block, rng))
        return {"blocks": n}
    k = -depth
    for side in sides_l:
        cols = _along(s, side, along_start, along_end, lo=1)
        if not cols:
            continue
        for i in cols:
            for yy in ys:
                for t in range(0, -k, -1):
                    cx, cz = s.at(side, i, t)
                    n += _set(d, cx, yy, cz, "minecraft:air")
                cx, cz = s.at(side, i, -k)
                n += _set(d, cx, yy, cz, pick(d, block, rng))
        for t in range(1, k + 1):
            for i in (cols[0] - 1, cols[-1] + 1):  # side jambs
                cx, cz = s.at(side, i, -t)
                for yy in ys:
                    n += _set(d, cx, yy, cz, pick(d, block, rng))
            for yy in (ys[0] - 1, ys[-1] + 1):  # head and sill of the recess
                if s.y <= yy <= s.y2:
                    for i in cols:
                        cx, cz = s.at(side, i, -t)
                        n += _set(d, cx, yy, cz, pick(d, block, rng))
    return {"blocks": n}


def pilasters(d: Design, s: Shell, block: BlockSpec, spacing: int, width: int = 1, depth: int = 1,
              sides: str | list[str] | None = "all", include_corners: bool = True, base: BlockSpec | None = None,
              capital: BlockSpec | None = None, y_start: int | None = None, y_end: int | None = None,
              offset: int = 0, seed: int = 0) -> dict:
    """Protruding flat columns on the wall face. A pilaster starts at column `offset` and every `spacing`
    columns after it along each wall, plus the last (corner) column; each is `width` columns wide and
    sticks out `depth` blocks, from y_start to y_end. include_corners=False skips the corner columns
    (with True, the outside corner square between two corner pilasters is filled too). Logs run axis=y.
    base: placed in front of each pilaster's foot (stairs: bottom half, tall back against the pilaster;
    slabs: bottom). capital: placed in front of its top (stairs: upside-down, tall back toward the wall,
    i.e. a corbel cap; slabs: top). Returns {"blocks": n, "pilasters": count}."""
    if spacing < 1 or width < 1 or depth < 1:
        raise ValueError("spacing, width and depth must be >= 1")
    rng = random.Random(seed)
    sides_l = parse_sides(sides)
    ys = _yrange(s, y_start, y_end)
    n = count = 0
    for side in sides_l:
        last = len(s.wall_cells(side)) - 1
        starts = set(range(offset, last + 1, spacing))
        if include_corners:
            starts |= {0, last - width + 1}
        cols: set[int] = set()
        for a in sorted(starts):
            span = [i for i in range(a, a + width) if 0 <= i <= last]
            if not include_corners:
                span = [i for i in span if 0 < i < last]
            if not span:
                continue
            count += 1
            cols |= set(span)
        inward = OPP[side]
        for i in sorted(cols):
            for t in range(1, depth + 1):
                cx, cz = s.at(side, i, t)
                for yy in ys:
                    n += _set(d, cx, yy, cz, styled(d, pick(d, block, rng), axis="y"))
            fx, fz = s.at(side, i, depth + 1)
            if base:
                n += _set(d, fx, ys[0], fz, styled(d, pick(d, base, rng), facing=inward, half="bottom"))
            if capital:
                n += _set(d, fx, ys[-1], fz, styled(d, pick(d, capital, rng), facing=inward, half="top"))
    if include_corners:
        for ns, ew in _corners(sides_l):
            cx, cz, dx, dz = _corner_xz(s, ns, ew)
            for a in range(1, depth + 1):
                for b in range(1, depth + 1):
                    for yy in ys:
                        n += _set(d, cx + dx * a, yy, cz + dz * b, styled(d, pick(d, block, rng), axis="y"))
    return {"blocks": n, "pilasters": count}


def ledge(d: Design, s: Shell, y: int, block: BlockSpec, depth: int = 1, sides: str | list[str] | None = "all",
          corners: bool = True, underside: BlockSpec | None = None, along_start: int | None = None,
          along_end: int | None = None, seed: int = 0) -> dict:
    """A protruding horizontal course (string course, cornice shelf, plinth) at absolute height y,
    `depth` blocks out from the wall face. corners fills the outside corner squares where two chosen
    sides meet. underside: placed one below the outer edge of the ledge, as upside-down stairs whose tall
    back faces the wall (outer corners get the proper outer_left/outer_right shape) or top slabs.
    Logs run along the wall. Returns {"blocks": n}."""
    if depth < 1:
        raise ValueError("depth must be >= 1")
    rng = random.Random(seed)
    sides_l = parse_sides(sides)
    n = 0
    for side in sides_l:
        for i in _along(s, side, along_start, along_end):
            for t in range(1, depth + 1):
                cx, cz = s.at(side, i, t)
                n += _set(d, cx, y, cz, styled(d, pick(d, block, rng), axis=wall_axis(side)))
            if underside:
                cx, cz = s.at(side, i, depth)
                n += _set(d, cx, y - 1, cz, styled(d, pick(d, underside, rng), facing=OPP[side], half="top"))
    if corners and along_start is None and along_end is None:
        for ns, ew in _corners(sides_l):
            cx, cz, dx, dz = _corner_xz(s, ns, ew)
            for a in range(1, depth + 1):
                for b in range(1, depth + 1):
                    n += _set(d, cx + dx * a, y, cz + dz * b, styled(d, pick(d, block, rng), axis="x"))
            if underside:
                # outer edges of the corner square, then the corner itself
                for a in range(1, depth):
                    n += _set(d, cx + dx * a, y - 1, cz + dz * depth,
                              styled(d, pick(d, underside, rng), facing=OPP[ns], half="top"))
                    n += _set(d, cx + dx * depth, y - 1, cz + dz * a,
                              styled(d, pick(d, underside, rng), facing=OPP[ew], half="top"))
                n += _set(d, cx + dx * depth, y - 1, cz + dz * depth,
                          corner_piece(d, pick(d, underside, rng), ns, ew, "top"))
    return {"blocks": n}


def corbels(d: Design, s: Shell, y: int, block: BlockSpec, spacing: int, sides: str | list[str] | None = "all",
            offset: int = 0, length: int = 1, fill: BlockSpec | None = None, seed: int = 0) -> dict:
    """Brackets under an overhang (jetty, balcony, eaves) at absolute height y: one every `spacing`
    columns along each wall starting at column `offset`. Each sticks out `length` blocks; its outer end
    is an upside-down stair whose tall back is against the wall side (facing = toward the wall). The
    inner cells (when length > 1) are `fill` if given, otherwise more of the same stairs.
    Returns {"blocks": n, "corbels": count}."""
    if spacing < 1 or length < 1:
        raise ValueError("spacing and length must be >= 1")
    rng = random.Random(seed)
    n = count = 0
    for side in parse_sides(sides):
        last = len(s.wall_cells(side)) - 1
        for i in range(offset, last + 1, spacing):
            count += 1
            for t in range(1, length + 1):
                cx, cz = s.at(side, i, t)
                spec = fill if (fill and t < length) else block
                b = styled(d, pick(d, spec, rng), facing=OPP[side], half="top",
                           axis="z" if side in ("north", "south") else "x")
                n += _set(d, cx, y, cz, b)
    return {"blocks": n, "corbels": count}


def beams(d: Design, s: Shell, block: BlockSpec, ys: list[int], sides: str | list[str] | None = "all",
          out: int = 0, along_start: int | None = None, along_end: int | None = None,
          corners: bool = True, seed: int = 0) -> dict:
    """Horizontal timber beams at each absolute height in `ys` (logs get axis along the wall: x on
    north/south walls, z on west/east). out: 0 = beam replaces the wall blocks, k > 0 = beam stands k
    blocks proud of the wall face (with `corners`, the outside corner cell where two beams meet is filled).
    Returns {"blocks": n}."""
    rng = random.Random(seed)
    sides_l = parse_sides(sides)
    n = 0
    for yy in ys:
        for side in sides_l:
            for i in _along(s, side, along_start, along_end):
                cx, cz = s.at(side, i, out)
                n += _set(d, cx, yy, cz, styled(d, pick(d, block, rng), axis=wall_axis(side)))
        if out > 0 and corners and along_start is None and along_end is None:
            for ns, ew in _corners(sides_l):
                cx, cz, dx, dz = _corner_xz(s, ns, ew)
                for a in range(1, out + 1):
                    for b in range(1, out + 1):
                        if a == out or b == out:
                            n += _set(d, cx + dx * a, yy, cz + dz * b,
                                      styled(d, pick(d, block, rng), axis=wall_axis(ns if b == out else ew)))
    return {"blocks": n}


def braces(d: Design, s: Shell, block: BlockSpec, spacing: int, sides: str | list[str] | None = "all",
           height: int = 2, y_start: int | None = None, kind: str = "knee", offset: int = 0, out: int = 0,
           both_ways: bool = True, seed: int = 0) -> dict:
    """Diagonal stair-braces in the wall plane (out=0) or `out` blocks proud of it, springing from posts
    at column `offset` and every `spacing` columns after it (the corner columns brace inward only).
    Each brace is `height` stairs on a 45-degree diagonal starting one column beside the post.
    kind="knee": rises away from the post up to y_start+height-1 (y_start default: the shell top s.y2
    minus height, i.e. just under a top beam), upside-down stairs facing the post.
    kind="foot": falls away from the post from y_start+height-1 down to y_start (default s.y), bottom-half
    stairs facing the post. both_ways=False braces only in the along-wall direction (east/south).
    Returns {"blocks": n, "braces": count}."""
    if kind not in ("knee", "foot"):
        raise ValueError("kind must be 'knee' or 'foot'")
    if spacing < 1 or height < 1:
        raise ValueError("spacing and height must be >= 1")
    rng = random.Random(seed)
    if y_start is None:
        y_start = s.y2 - height if kind == "knee" else s.y
    n = count = 0
    for side in parse_sides(sides):
        last = len(s.wall_cells(side)) - 1
        posts = sorted(set(range(offset, last + 1, spacing)))
        fwd = ALONG[side]
        for p in posts:
            for sign in ((1, -1) if both_ways else (1,)):
                cols = [p + sign * k for k in range(1, height + 1)]
                if any(not 0 < c < last for c in cols):
                    continue
                count += 1
                toward_post = OPP[fwd] if sign > 0 else fwd
                for k, c in enumerate(cols, start=1):
                    yy = y_start + k - 1 if kind == "knee" else y_start + height - k
                    cx, cz = s.at(side, c, out)
                    n += _set(d, cx, yy, cz, styled(d, pick(d, block, rng), facing=toward_post,
                                                    half="top" if kind == "knee" else "bottom"))
    return {"blocks": n, "braces": count}


__all__ = ["relief", "pilasters", "ledge", "corbels", "beams", "braces"]
