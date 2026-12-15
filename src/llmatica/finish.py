"""Finish lint: the details that read as unfinished once a build is walked in-game.

- pane_corner: a pane that bends into an L against a full block (pane-to-pane bends are fine).
- off_centre: the front around a door, or the first opening seen through it, is not mirrored about the
  door's centre line (lanterns and doors count on their own).
- uneven_overhang: going up a roof slope, a row reaches further out than the row below it.
- threshold_floor / bare_covered_floor: floors that stop short of the door or leave site ground under cover.
- terrain_on_roof / raw_seam: raw dirt or stone sitting on the roof, or meeting wood edge to edge.

Everything works on the build's bounding box (plus a margin), so a 1000-wide plot stays cheap.
"""

from __future__ import annotations

import numpy as np

from . import blocks, connect, site
from .paths import site_work_mask

MIRROR_DEPTH = 3     # blocks either side of the door plane that make up the front
MIRROR_SHARE = 0.08  # share of front blocks with no mirror twin before it reads as lopsided
SEAM_MIN = 6         # wooden blocks on a raw seam before it is worth a word
COVER_REACH = 8      # build within this many blocks overhead counts as cover
REPORT = 6
_ACCENTS = ("lantern", "torch", "_door", "banner", "_sign", "candle", "bell", "campfire")
_WOODS = ("oak", "spruce", "birch", "jungle", "acacia", "dark_oak", "mangrove", "cherry", "pale_oak", "bamboo",
          "crimson", "warped")
_RAW = {"dirt", "grass_block", "coarse_dirt", "rooted_dirt", "podzol", "mycelium", "stone", "andesite", "diorite",
        "granite", "deepslate", "tuff", "gravel", "sand", "red_sand", "clay", "calcite", "mud", "dirt_path"}
_DIRS = {"east": (0, 1), "west": (0, -1), "south": (2, 1), "north": (2, -1)}
_END = {0: ("west", "east"), 2: ("north", "south")}
_N26 = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]


def _shift(m: np.ndarray, axis: int, k: int) -> np.ndarray:
    """out[i] = m[i + k] along axis (False past the edge)."""
    out = np.zeros_like(m)
    n = m.shape[axis]
    if abs(k) >= n:
        return out
    src = [slice(None)] * m.ndim
    dst = [slice(None)] * m.ndim
    if k > 0:
        src[axis], dst[axis] = slice(k, None), slice(None, n - k)
    else:
        src[axis], dst[axis] = slice(None, n + k), slice(-k, None)
    out[tuple(dst)] = m[tuple(src)]
    return out


class _Box:
    """The build's bounding box plus a margin, with the arrays the checks share cut to it."""

    def __init__(self, c, margin: int):
        from .lint import _issue

        self.issue = _issue
        self.c = c
        self.d = d = c.d
        built = c.build & ~site_work_mask(d) if d.think.get("site_work") else c.build
        pts = np.argwhere(built)
        self.empty = not len(pts)
        if self.empty:
            return
        lo = np.maximum(pts.min(axis=0) - margin, 0)
        hi = np.minimum(pts.max(axis=0) + margin + 1, d.data.shape)
        self.lo = lo
        sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        self.data = d.data[sl]
        self.built = built[sl]
        changed = d.changed_mask()[sl]
        self.untouched = ~changed
        self.solid = c.solid[sl]
        self.passable = c.passable[sl]
        cov = c.cover[sl[0], :, sl[2]]  # sky needs the whole column, not just the box
        covered = np.flip(np.logical_or.accumulate(np.flip(cov, 1), axis=1), 1)
        sky = np.ones_like(cov)
        sky[:, :-1] = ~covered[:, 1:]
        self.sky = sky[:, sl[1], :]
        self.names = [blocks.base_id(b).split(":")[-1] for b in d.palette]
        ids = {n: i for i, n in enumerate(dict.fromkeys(self.names))}
        self.base = np.array([ids[n] for n in self.names])[self.data]

    def table(self, pred) -> np.ndarray:
        return np.array([bool(pred(n)) for n in self.names])

    def at(self, cell) -> list[int]:
        return [int(v) + int(o) for v, o in zip(cell, self.lo)]

    def say(self, rule: str, msg: str, cell, severity: str = "warn") -> dict:
        return self.issue(self.d, rule, msg, *self.at(cell), severity=severity)

    def name(self, cell) -> str:
        return self.names[int(self.data[tuple(cell)])]


# ---------------------------------------------------------------- panes

def _pane_corners(b: _Box) -> list[dict]:
    ids = [blocks.base_id(p) for p in b.d.palette]
    kinds = [connect._kind(n) for n in ids]
    pane_t = np.array([k == "pane" for k in kinds])
    join_t = np.array([connect._full(n) and not n.endswith("fence_gate") or k in ("pane", "wall")
                       for n, k in zip(ids, kinds)])
    panes = pane_t[b.data] & b.built
    if not panes.any():
        return []
    j = join_t[b.data]
    block = j & ~pane_t[b.data]  # a full block or wall, not another pane
    jx = _shift(j, 0, 1) | _shift(j, 0, -1)
    jz = _shift(j, 2, 1) | _shift(j, 2, -1)
    touches = _shift(block, 0, 1) | _shift(block, 0, -1) | _shift(block, 2, 1) | _shift(block, 2, -1)
    bends = np.argwhere(panes & jx & jz & touches)  # pane-to-pane bends are fine; against a block they are not
    columns: dict[tuple, list] = {}
    for p in bends:
        columns.setdefault((int(p[0]), int(p[2])), []).append(p)
    return [b.say("pane_corner", f"{len(ps)} {b.name(ps[0])} here join blocks on two sides at a right angle, so they "
                  "bend into an L against a block: where glass meets a pillar, frame or rock it must run straight into "
                  "it (pane-to-pane bends are fine); make that pane frame instead", ps[0])
            for ps in list(columns.values())[:REPORT]]


# ---------------------------------------------------------------- doors and symmetry

def _outward(b: _Box, cell, axis: int) -> int | None:
    """+1/-1: the side of a door that opens to the sky within a few steps while the other stays covered
    (a porch roof or steps in front do not hide it). None for inner doors and gates in the open."""
    opens = {}
    for sgn in (1, -1):
        n = list(cell)
        n[axis] += sgn
        if not (0 <= n[axis] < b.built.shape[axis]) or not b.passable[tuple(n)]:
            return None
        seen = False
        for _ in range(4):
            if not (0 <= n[axis] < b.built.shape[axis]):
                seen = True  # past the build's box: outside
                break
            if b.sky[tuple(n)]:
                seen = True
                break
            n[axis] += sgn
        opens[sgn] = seen
    if opens[1] == opens[-1]:
        return None
    return 1 if opens[1] else -1


def _door_groups(b: _Box) -> list[dict]:
    """Exterior doors (lower halves), twins merged: side, facing axis, sign, plane, feet y, across cells."""
    door_t = b.table(lambda n: n.endswith("_door"))
    lower = np.array(["upper" not in p for p in b.d.palette])
    doors = b.built & door_t[b.data] & lower[b.data]
    found: dict[tuple, list] = {}
    for cell in map(tuple, np.argwhere(doors)):
        for axis in (0, 2):
            if (sgn := _outward(b, cell, axis)) is not None:
                found.setdefault((axis, sgn, cell[axis], cell[1]), []).append(cell)
    groups = []
    for (axis, sgn, plane, y), cells in found.items():
        across = 2 if axis == 0 else 0
        cells.sort(key=lambda t: t[across])
        run = [cells[0]]
        for cell in cells[1:] + [None]:
            if cell is not None and cell[across] == run[-1][across] + 1:
                run.append(cell)
                continue
            side = next(s for s, v in _DIRS.items() if v == (axis, sgn))
            us = [r[across] for r in run]
            groups.append({"side": side, "axis": axis, "sgn": sgn, "across": across, "plane": plane, "y": y,
                           "m2": min(us) + max(us), "cells": run})
            run = [cell]
    return groups


def _mirror(b: _Box, g: dict) -> dict | None:
    axis, across, m2 = g["axis"], g["across"], g["m2"]
    zone = np.zeros(b.built.shape, bool)
    sl = [slice(None)] * 3
    sl[axis] = slice(max(g["plane"] - MIRROR_DEPTH, 0), g["plane"] + MIRROR_DEPTH + 1)
    sl[1] = slice(max(g["y"] - 1, 0), None)
    zone[tuple(sl)] = True
    cells = np.argwhere(b.built & zone)
    if not len(cells):
        return None
    mir = cells.copy()
    mir[:, across] = m2 - cells[:, across]
    valid = (mir[:, across] >= 0) & (mir[:, across] < b.built.shape[across])
    mv = mir[valid]
    skip = np.zeros(len(cells), bool)
    same = np.zeros(len(cells), bool)
    mi = tuple(mv.T)
    skip[valid] = b.untouched[mi] & b.solid[mi]  # the ground took that spot: nothing to mirror
    same[valid] = b.base[tuple(cells[valid].T)] == b.base[mi]
    bad = ~skip & ~same
    compared = int((~skip).sum())
    accent_t = b.table(lambda n: any(k in n for k in _ACCENTS))
    accents = bad & accent_t[b.data[tuple(cells.T)]]
    share = bad.sum() / max(compared, 1)
    if share <= MIRROR_SHARE and not accents.any():
        return None
    door = np.array(g["cells"][0])
    pick = cells[accents] if accents.any() else cells[bad]
    worst = pick[np.argmin(np.abs(pick - door).sum(axis=1))]
    centre = f"{m2 / 2 + b.lo[across]:g}"
    letter = "xyz"[across]
    if accents.any():
        what = f"the {b.name(worst)} sits off the door's centre line ({letter}={centre})"
    else:
        what = (f"{share:.0%} of the blocks within {MIRROR_DEPTH} of the door have no mirror twin across its centre "
                f"line ({letter}={centre}), e.g. this {b.name(worst)}")
    return b.say("off_centre", f"the {g['side']} front is not symmetric: {what}. Mirror doors, posts, windows, "
                 "lights and the roof edge about the entrance", worst)


def _inner_opening(b: _Box, g: dict) -> dict | None:
    """The first wall inside the door with an opening near the entrance axis: is that opening centred?"""
    axis, across, m2, y = g["axis"], g["across"], g["m2"], g["y"]
    if y + 1 >= b.built.shape[1]:
        return None
    pts = np.argwhere(b.built)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    q = g["plane"] - g["sgn"]
    while lo[axis] <= q <= hi[axis]:
        sl = [slice(None)] * 3
        sl[axis] = q
        row_feet = b.passable[tuple(sl)][:, y] if across == 0 else b.passable[tuple(sl)][y, :]
        row_head = b.passable[tuple(sl)][:, y + 1] if across == 0 else b.passable[tuple(sl)][y + 1, :]
        open_ = (row_feet & row_head)[lo[across]:hi[across] + 1]
        q -= g["sgn"]
        if (~open_).mean() < 0.5:
            continue  # a room, not a wall
        runs, start = [], None
        for i, o in enumerate(list(open_) + [False]):
            if o and start is None:
                start = i
            elif not o and start is not None:
                if start > 0 and i < len(open_):  # walled on both sides
                    runs.append((int(start + lo[across]), int(i - 1 + lo[across])))
                start = None
        near = [r for r in runs if abs(r[0] + r[1] - m2) <= 6]
        if not near:
            continue
        a, z = min(near, key=lambda r: abs(r[0] + r[1] - m2))
        if a + z == m2:
            continue  # centred: look on to the next wall
        cell = [0, y, 0]
        cell[axis] = q + g["sgn"]
        cell[across] = a
        o = int(b.lo[across])
        return b.say("off_centre", f"the opening into the next room ({'xyz'[across]}={a + o}..{z + o}, centre "
                     f"{(a + z) / 2 + o:g}) is off the entrance axis ({'xyz'[across]}={m2 / 2 + o:g}): "
                     "line it up with the door, an even-width door needs an even-width opening", cell)
    return None


def _symmetry(b: _Box, groups: list[dict]) -> list[dict]:
    out = []
    for g in groups:
        for check in (_mirror, _inner_opening):
            if (hit := check(b, g)) is not None:
                out.append(hit)
    return out


def _thresholds(b: _Box, groups: list[dict]) -> list[dict]:
    out = []
    for g in groups:
        if g["y"] < 1:
            continue
        for cell in g["cells"]:
            under = list(cell)
            under[1] -= 1
            inside = list(under)
            inside[g["axis"]] -= g["sgn"]
            if not (0 <= inside[g["axis"]] < b.built.shape[g["axis"]]) or not b.solid[tuple(inside)]:
                continue
            if b.base[tuple(under)] != b.base[tuple(inside)]:
                out.append(b.say("threshold_floor", f"the floor under the {g['side']} door is {b.name(under)} but the "
                                 f"room inside is floored with {b.name(inside)}: carry the floor through the threshold",
                                 under))
    return out


# ---------------------------------------------------------------- floors under cover

def _bare_cover(b: _Box) -> list[dict]:
    p, s = b.passable, b.solid
    stand = np.zeros_like(p)
    stand[:, 1:-1] = p[:, 1:-1] & p[:, 2:] & s[:, :-2]
    stand[:, -1] = p[:, -1] & s[:, -2]
    cover = np.zeros_like(p)
    for k in range(2, COVER_REACH + 1):
        cover |= _shift(b.built, 1, k)
    floor_raw = _shift(b.untouched & (b.data != 0), 1, -1)
    bare = stand & cover & floor_raw
    if not bare.any():
        return []
    cells = np.argwhere(bare)
    under = cells.copy()
    under[:, 1] -= 1
    ids, counts = np.unique(b.data[tuple(under.T)], return_counts=True)
    common = b.names[int(ids[np.argmax(counts)])]
    return [b.say("bare_covered_floor", f"{len(cells)} covered floor spot(s) stand on bare {common} (site ground): "
                  "floor them like the rooms, out to the posts and the threshold", under[0])]


# ---------------------------------------------------------------- roofs

def _roof_skin(b: _Box) -> np.ndarray:
    roof_t = b.table(lambda n: n.endswith("_stairs") or n.endswith("_slab"))
    skin = b.built & roof_t[b.data]
    return skin & ~_shift(b.built, 1, 1)


def _height(props: dict, name: str) -> float:
    if name.endswith("_slab") and props.get("type", "bottom") == "bottom":
        return 0.5
    return 1.0


def _overhang(b: _Box, skin: np.ndarray) -> list[dict]:
    if skin.sum() < 8:
        return []
    lab = site._label(skin, _N26)
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    roof = lab == ids[np.argmax(counts)]
    cells = np.argwhere(roof)
    facing = [blocks.parse(b.d.palette[int(b.data[tuple(c)])])[1].get("facing") for c in cells]
    along_x = sum(f in ("east", "west") for f in facing)
    along_z = sum(f in ("north", "south") for f in facing)
    if not along_x and not along_z:
        return []
    slope = 0 if along_x > along_z else 2
    ridge = 2 if slope == 0 else 0
    rows: dict[tuple, dict] = {}
    for c in cells:
        blk = b.d.palette[int(b.data[tuple(c)])]
        name, props = blocks.parse(blk)
        key = (int(c[1]), int(c[slope]))
        r = rows.setdefault(key, {"h": 0.0, "lo": c[ridge], "hi": c[ridge]})
        r["h"] = max(r["h"], c[1] + _height(props, name))
        r["lo"], r["hi"] = min(r["lo"], c[ridge]), max(r["hi"], c[ridge])
    by_p: dict[int, list] = {}
    for (y, p), r in rows.items():
        by_p.setdefault(p, []).append((y, r))

    def stops_on_ground(y, p, at):
        cell = [0, y, 0]
        cell[slope], cell[ridge] = p, at
        if not (0 <= at < b.built.shape[ridge]):
            return True
        return bool(b.untouched[tuple(cell)] and b.solid[tuple(cell)])

    out = []
    for (y, p), r in sorted(rows.items()):
        for qp, qy, q in [(qp, qy, q) for qp in (p - 1, p + 1) for qy, q in by_p.get(qp, [])]:
            if q["h"] >= r["h"]:
                continue
            for end, sign in (("lo", -1), ("hi", 1)):
                past = (r[end] - q[end]) * sign
                if past <= 0 or stops_on_ground(qy, qp, q[end] + sign):
                    continue
                cell = [0, y, 0]
                cell[slope], cell[ridge] = p, r[end]
                word = _END[ridge][0 if sign < 0 else 1]
                out.append(b.say("uneven_overhang", f"the roof edge steps out and back: the row at y={y + b.lo[1]} "
                                 f"reaches {past} block(s) further {word} than the row below it. Keep one overhang "
                                 "along the whole edge (or none)", cell))
    return out[:REPORT]


def _terrain_on_roof(b: _Box, skin: np.ndarray) -> list[dict]:
    raw_t = b.table(lambda n: n in _RAW)  # ground, not a tree leaning on it
    hit = skin & _shift(b.untouched & raw_t[b.data], 1, 1)
    if not hit.any():
        return []
    cells = np.argwhere(hit)
    above = cells[0].copy()
    above[1] += 1
    return [b.say("terrain_on_roof", f"{len(cells)} roof block(s) have raw {b.name(above)} sitting right on them: "
                  "finish the roof into the hill (a soil cap, stepped earth, moss or leaves along the seam)",
                  cells[0])]


# ---------------------------------------------------------------- seams

def _raw_seams(b: _Box) -> list[dict]:
    wood_t = b.table(lambda n: any(n.startswith(w + "_") for w in _WOODS) or n.startswith("stripped_"))
    raw_t = b.table(lambda n: n in _RAW)
    wood = b.built & wood_t[b.data]
    raw = b.untouched & raw_t[b.data]
    if not wood.any() or not raw.any():
        return []
    seam = np.zeros_like(wood)
    for axis, sgn in ((0, 1), (0, -1), (2, 1), (2, -1), (1, 1)):
        open_side = _shift(b.passable, axis, sgn)
        we, re = wood & open_side, raw & open_side
        for plane_axis in {0, 1, 2} - {axis}:
            seam |= we & (_shift(re, plane_axis, 1) | _shift(re, plane_axis, -1))
    n = int(seam.sum())
    if n < SEAM_MIN:
        return []
    return [b.say("raw_seam", f"{n} wooden block(s) meet raw ground (dirt, grass, stone) edge to edge with nothing "
                  "between: dress the seam with a stone or cobble base course, a soil cap, moss, leaves or stepped "
                  "earth so the house grows out of the hill", np.argwhere(seam)[0])]


def check(c) -> list[dict]:
    b = _Box(c, margin=MIRROR_DEPTH + 1)
    if b.empty:
        return []
    groups = _door_groups(b)
    skin = _roof_skin(b)
    return (_pane_corners(b) + _symmetry(b, groups) + _thresholds(b, groups) + _overhang(b, skin)
            + _bare_cover(b) + _terrain_on_roof(b, skin) + _raw_seams(b))
