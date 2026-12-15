"""Graded paths: a walkway from one stand spot to another that never needs a jump.

Each step rises at most one block, a stair sits on every rise (an optional slab softens a lone rise),
long climbs get flat landings, the ground is cut or filled up to EARTH blocks to make that possible, the
path walks on the build (pads, porches) but never through it, and lights can go beside it. Every block is
an explicit parameter.
"""

from __future__ import annotations

import heapq

import numpy as np

from . import terrain
from .design import Design

MAX_RUN = 4  # rises (or descents) in a row before a flat landing
GREED = 1.5  # weighted A*: a path at most 1.5x the cheapest, found far faster on big rolling sites
EARTH = 2  # how far the path floor may sit above or below the ground (fill / cut)
_N4 = ((1, 0), (-1, 0), (0, 1), (0, -1))
_FACING = {(1, 0): "east", (-1, 0): "west", (0, 1): "south", (0, -1): "north"}


def _built(d: Design) -> np.ndarray:
    """Blocks the build placed (not terrain, not air)."""
    return d.changed_mask() & (d.data != 0)


def _blocked(d: Design, hm: np.ndarray, m: dict) -> np.ndarray:
    """Columns the path may never use: water on top, no ground at all."""
    above = np.arange(d.size[1])[None, :, None] > hm[:, None, :]
    return (m["fluid"] & above).any(axis=1) | (hm < 0)


def _connected(block: np.ndarray, hm: np.ndarray, start, goal) -> bool:
    """Cheap necessary check: can the goal column be reached at all, given each step's floor stays within
    EARTH of its ground and rises at most 1? Saves a full search when the goal is walled off."""
    from collections import deque

    w, l = hm.shape
    reach = 2 * EARTH + 1
    free = {start, goal}  # their floors are fixed, not tied to the ground
    seen = np.zeros_like(block)
    seen[start] = True
    q = deque([start])
    while q:
        x, z = q.popleft()
        if (x, z) == goal:
            return True
        for dx, dz in _N4:
            nx, nz = x + dx, z + dz
            if 0 <= nx < w and 0 <= nz < l and not seen[nx, nz] and not block[nx, nz]:
                if (x, z) in free or (nx, nz) in free or abs(int(hm[nx, nz]) - int(hm[x, z])) <= reach:
                    seen[nx, nz] = True
                    q.append((nx, nz))
    return False


def plan(d: Design, start, goal) -> list[tuple[int, int, int]]:
    """Path floor blocks (x, floor_y, z) from the start feet spot to the goal feet spot, cheapest first by
    length, height change and earthwork (within GREED of the cheapest). [] when no graded path exists.
    The path may walk on the build (a pad, a porch) but never through it: feet and head stay clear of it."""
    hm, _ = terrain.heightmap(d)  # the site's own ground: cut and fill are measured from it
    _, m = terrain.heightmap(d, current=True)
    built = _built(d)
    w, h, l = d.size
    block = _blocked(d, hm, m)
    sx, sy, sz = (int(v) for v in start)
    gx, gy, gz = (int(v) for v in goal)
    block[sx, sz] = block[gx, gz] = False
    if not _connected(block, hm, (sx, sz), (gx, gz)):
        return []
    gfy = gy - 1
    # per floor y: is the build in the feet/head blocks above it, and how many other blocks to clear
    pad = np.zeros((w, 4, l), dtype=bool)
    b = np.concatenate([built, pad], axis=1)
    other = np.concatenate([(d.data != 0) & ~built, pad], axis=1)
    head = (b[:, 1:h + 1] | b[:, 2:h + 2]).tolist()
    clears = (other[:, 1:h + 1].astype(np.int8) + other[:, 2:h + 2] + other[:, 3:h + 3]).tolist()
    hml = hm.tolist()
    blk = block.tolist()

    def est(x: int, z: int, fy: int) -> float:  # never more than the true cost
        return abs(x - gx) + abs(z - gz) + 0.6 * abs(fy - gfy)

    s0: tuple[int, int, int, int] = (sx, sz, sy - 1, 0)  # x, z, floor y, rises or descents in a row
    best: dict[tuple[int, int, int, int], float] = {s0: 0.0}
    parent: dict = {s0: None}
    heap: list[tuple[float, float, tuple[int, int, int, int]]] = [(est(sx, sz, sy - 1), 0.0, s0)]
    while heap:
        _, neg, st = heapq.heappop(heap)
        cost = -neg
        if cost > best[st]:
            continue
        x, z, fy, run = st
        if x == gx and z == gz and fy == gfy:
            out = []
            while st is not None:
                out.append((st[0], st[2], st[1]))
                st = parent[st]
            return out[::-1]
        for dx, dz in _N4:
            nx, nz = x + dx, z + dz
            if not (0 <= nx < w and 0 <= nz < l) or blk[nx][nz]:
                continue
            g = hml[nx][nz]
            for dy in (-1, 0, 1):
                ny = fy + dy
                if ny < 0 or ny > h - 4:
                    continue
                if (nx, nz) == (gx, gz):
                    if ny != gfy:
                        continue
                elif abs(ny - g) > EARTH:
                    continue
                if head[nx][ny][nz]:
                    continue  # the build is where the player's feet or head would be
                nrun = run + 1 if dy else 0
                if nrun > MAX_RUN:
                    continue  # needs a landing first
                clear = clears[nx][ny][nz]
                c = cost + 1 + 0.6 * abs(dy) + 1.5 * abs(ny - g) + 0.3 * clear
                ns = (nx, nz, ny, nrun)
                if c < best.get(ns, 1e18):
                    best[ns] = c
                    parent[ns] = st
                    heapq.heappush(heap, (c + GREED * est(nx, nz, ny), -c, ns))  # ties: deepest first
    return []


def _sides(width: int) -> list[int]:
    """Offsets either side of the centre line for a path this wide (an even width leans right)."""
    return [k for k in range(-((width - 1) // 2), width // 2 + 1) if k]


def build_path(d: Design, start, goal, surface: str, stairs: str, fill: str, slab: str | None = None,
               light: str | None = None, light_every: int = 6, width: int = 1) -> dict:
    """Plan and build a graded path between two feet spots (x, y, z). surface: the walking block; stairs:
    a stair block for rises (faced uphill automatically); fill: what raised path sits on; slab: optional
    half step before a lone rise; light: optional block placed beside the path every light_every cells.
    width: lanes either side copy the centre line's level, stairs and slabs (they stop at the build)."""
    if not 1 <= width <= 9:
        raise ValueError(f"width {width}: use 1 to 9 (3 is comfortable, 5 is a grand approach)")
    cells = plan(d, start, goal)
    if not cells:
        raise ValueError(f"no graded path from {list(start)} to {list(goal)}: each step may rise only 1, the "
                         f"ground may be cut or filled at most {EARTH}, and the build and water are avoided")
    hm, _ = terrain.heightmap(d)  # cut and fill from the site's ground, never through the build
    built = _built(d)
    ys = [c[1] for c in cells]
    stair_at: dict[int, str] = {}
    slab_at: set[int] = set()
    for i in range(len(cells) - 1):
        dy = ys[i + 1] - ys[i]
        if not dy:
            continue
        lo, hi = (i, i + 1) if dy > 0 else (i + 1, i)
        lone = (slab and 0 < min(lo, hi) and max(lo, hi) < len(cells) - 1
                and ys[lo - (1 if lo < hi else -1)] == ys[lo] and ys[hi + (1 if hi > lo else -1)] == ys[hi])
        if lone:
            slab_at.add(lo)
        else:
            stair_at.setdefault(hi, _FACING[(cells[hi][0] - cells[lo][0], cells[hi][2] - cells[lo][2])])
    dug = filled = cleared = 0
    placed: list[tuple[int, int, int]] = []

    def lay(i: int, x: int, y: int, z: int) -> None:
        nonlocal dug, filled, cleared
        g = int(hm[x, z])
        for yy in range(g + 1, y):
            if not built[x, yy, z]:
                d.set(x, yy, z, fill)
                placed.append((x, yy, z))
        filled += max(0, y - g)  # levels the floor was raised above the site ground
        for yy in range(y + 1, g + 1):
            if d.data[x, yy, z] and not built[x, yy, z]:
                d.set(x, yy, z, "air")
                dug += 1
        for yy in range(max(y, g) + 1, min(y + 4, d.size[1])):
            if d.data[x, yy, z] and not built[x, yy, z]:
                d.set(x, yy, z, "air")
                cleared += 1
        d.set(x, y, z, f"{stairs}[facing={stair_at[i]},half=bottom]" if i in stair_at else surface)
        placed.append((x, y, z))
        if i in slab_at:
            d.set(x, y + 1, z, f"{slab}[type=bottom]")
            placed.append((x, y + 1, z))

    for i, (x, y, z) in enumerate(cells):
        lay(i, x, y, z)
    taken = {(x, z) for x, _, z in cells}
    wide: list[tuple[int, int, int]] = []
    for i, (x, y, z) in enumerate(cells):
        a, b = cells[max(0, i - 1)], cells[min(len(cells) - 1, i + 1)]
        tx, tz = int(np.sign(b[0] - a[0])), int(np.sign(b[2] - a[2]))
        px, pz = (-tz, tx) if (tx or tz) else (1, 0)
        for k in _sides(width):
            sx, sz = x + k * px, z + k * pz
            if not (0 <= sx < d.size[0] and 0 <= sz < d.size[2]) or (sx, sz) in taken:
                continue
            if built[sx, max(y - 1, 0):min(y + 3, d.size[1]), sz].any():
                continue  # the build: lanes stop at it, never pave or dig it
            taken.add((sx, sz))
            lay(i, sx, y, sz)
            wide.append((sx, y, sz))
    lights = []
    if light:
        hm2, _ = terrain.heightmap(d, current=True)
        cols = taken
        reach = {1: width // 2 + 1, -1: (width - 1) // 2 + 1}  # just past the edge on each side
        for i in range(light_every - 1, len(cells), light_every):
            a, b = cells[max(0, i - 1)], cells[min(len(cells) - 1, i + 1)]
            tx, tz = int(np.sign(b[0] - a[0])), int(np.sign(b[2] - a[2]))
            x, y, z = cells[i]
            for sgn in (1, -1):
                px, pz = ((-tz, tx) if (tx or tz) else (1, 0))
                sx, sz = x + sgn * reach[sgn] * px, z + sgn * reach[sgn] * pz
                if not (0 <= sx < d.size[0] and 0 <= sz < d.size[2]) or (sx, sz) in cols:
                    continue
                sy = int(hm2[sx, sz]) + 1
                if abs(sy - (y + 1)) > 1:
                    continue  # that's a roof or a wall top, not ground beside the path
                if 0 < sy < d.size[1] and not d.data[sx, sy, sz]:
                    d.set(sx, sy, sz, light)
                    lights.append((sx, sy, sz))
                    break
    mark_site_work(d, cells=placed + lights)
    runs, run = [0], 0
    for i in range(len(ys) - 1):
        run = run + 1 if ys[i + 1] != ys[i] else 0
        runs.append(run)
    return {"cells": cells, "rises": sum(ys[i + 1] != ys[i] for i in range(len(ys) - 1)), "max_run": max(runs),
            "max_step": max([abs(ys[i + 1] - ys[i]) for i in range(len(ys) - 1)] or [0]), "dug": dug,
            "filled": filled, "cleared": cleared, "lights": lights, "width": width, "lane_cells": wide}


def mark_site_work(d: Design, cells=(), boxes=()) -> None:
    """Remember blocks that work the site (paths, their lights, earth fills) so lints sizing the building
    leave them out."""
    w = d.think.setdefault("site_work", {"cells": [], "boxes": []})
    w["cells"] += [[int(v) for v in c] for c in cells]
    w["boxes"] += [[int(v) for v in b] for b in boxes]


def site_work_mask(d: Design) -> np.ndarray:
    m = np.zeros(d.data.shape, bool)
    w = d.think.get("site_work") or {}
    if w.get("cells"):
        c = np.array(w["cells"])
        m[c[:, 0], c[:, 1], c[:, 2]] = True
    for x0, y0, z0, x1, y1, z1 in w.get("boxes", []):
        m[x0:x1 + 1, y0:y1 + 1, z0:z1 + 1] = True
    return m


def door_goal(d: Design) -> tuple[int, int, int]:
    """The feet spot just outside the build's (first) door, level with its threshold. Outside = the open
    side of the door from which, with the door shut, a player can walk to the most of the plot (the room
    side reaches only the room, however big the porch roof is)."""
    from . import journey

    wm = journey.walk_map(d)
    _, door, _ = journey.build_floor(d, wm)
    for x, y, z in np.argwhere(door):
        sides = journey.door_sides(wm, int(x), int(y), int(z))
        if sides:
            return max(sides)[1]
    raise ValueError("no door with open ground beside it: give `to` as [x, y, z]")
