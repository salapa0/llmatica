"""Phase B: where a player can stand and walk.

A stand spot is a cell where a player's feet fit: the cell and the one above are passable and the block
below holds you up. Moves between neighbouring columns follow vanilla movement without sprint-jumping:
walk on the level, step up one block (a jump, or no jump onto stairs and slabs), or drop at most 3 blocks
(more hurts). Drops make some moves one-way, so reachability is directed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import blocks, lint
from .design import Design

MAX_DROP = 3
_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))
# Too tall (1.5 blocks) to step onto, and nothing you would call a floor.
_NO_FLOOR = ("fence", "_wall", "bars", "pane")


@dataclass
class WalkMap:
    stand: np.ndarray      # bool (x, y, z): feet can be here
    passable: np.ndarray   # bool (x, y, z): a body fits through
    half_step: np.ndarray  # bool (x, y, z): the floor under these feet is stairs or a slab (no jump needed)
    design: Design


def walk_map(d: Design) -> WalkMap:
    _, solid_t, pass_t, _, _ = lint._classify(d.palette)
    floor_t = solid_t.copy()
    half_t = np.zeros(len(d.palette), bool)
    for i, b in enumerate(d.palette):
        if blocks.is_air(b):
            continue
        name = blocks.base_id(b).split(":")[-1]
        if any(k in name for k in _NO_FLOOR) and not name.endswith(("_wall_sign", "_wall_torch", "_wall_banner")):
            floor_t[i] = False
        if name.endswith(("_stairs", "_slab")):
            half_t[i] = True
    passable = pass_t[d.data]
    floor = floor_t[d.data]
    stand = np.zeros_like(passable)
    stand[:, 1:-1, :] = passable[:, 1:-1, :] & passable[:, 2:, :] & floor[:, :-2, :]
    # top layer: head room above the capture counts as open air
    stand[:, -1, :] = passable[:, -1, :] & floor[:, -2, :]
    half = np.zeros_like(stand)
    half[:, 1:, :] = half_t[d.data[:, :-1, :]]
    return WalkMap(stand, passable, half & stand, d)


def _pas(wm: WalkMap, x: int, y: int, z: int) -> bool:
    w, h, l = wm.passable.shape
    if not (0 <= x < w and 0 <= z < l) or y < 0:
        return False
    return y >= h or bool(wm.passable[x, y, z])


def neighbours(wm: WalkMap, cell) -> list[tuple[tuple[int, int, int], str]]:
    """Where a player standing at cell can get in one move, with the kind of move:
    'walk', 'stairs' (up onto stairs/slab, no jump), 'jump' (up one full block) or 'drop' (down 1-3)."""
    x, y, z = (int(v) for v in cell)
    w, h, l = wm.stand.shape
    out = []
    for dx, dz in _DIRS:
        nx, nz = x + dx, z + dz
        if not (0 <= nx < w and 0 <= nz < l):
            continue
        if wm.stand[nx, y, nz]:
            out.append(((nx, y, nz), "walk"))
            continue
        if y + 1 < h and wm.stand[nx, y + 1, nz] and _pas(wm, x, y + 2, z):
            out.append(((nx, y + 1, nz), "stairs" if wm.half_step[nx, y + 1, nz] or wm.half_step[x, y, z]
                        else "jump"))
            continue
        if not (_pas(wm, nx, y, nz) and _pas(wm, nx, y + 1, nz)):
            continue
        for k in range(1, MAX_DROP + 1):
            if y - k < 0 or not wm.passable[nx, y - k, nz] and not wm.stand[nx, y - k, nz]:
                break
            if wm.stand[nx, y - k, nz]:
                out.append(((nx, y - k, nz), "drop"))
                break
    return out


def edge_entries(wm: WalkMap) -> list[tuple[int, int, int]]:
    """Stand spots on the outer ring of columns: where a player can walk in from outside the capture."""
    w, _, l = wm.stand.shape
    ring = np.zeros((w, l), bool)
    ring[0, :] = ring[-1, :] = ring[:, 0] = ring[:, -1] = True
    return [(int(x), int(y), int(z)) for x, y, z in np.argwhere(wm.stand & ring[:, None, :])]


def _graph(wm: WalkMap):
    """Every one-move edge between stand spots, built with numpy masks from the same rules as neighbours()
    (per direction: walk, else step up, else drop 1-3). Returns (stand flat ids sorted, CSR indptr, targets);
    each spot's edges are in _DIRS order. Cached on the walk map."""
    cached = getattr(wm, "_graph_cache", None)
    if cached is not None:
        return cached
    stand, pas = wm.stand, wm.passable
    w, h, l = stand.shape

    def hshift(a, dx, dz):  # out[x, y, z] = a[x + dx, y, z + dz], False off the plot
        out = np.zeros_like(a)
        xs, xd = (slice(dx, None), slice(None, w - dx)) if dx >= 0 else (slice(None, w + dx), slice(-dx, None))
        zs, zd = (slice(dz, None), slice(None, l - dz)) if dz >= 0 else (slice(None, l + dz), slice(-dz, None))
        out[xd, :, zd] = a[xs, :, zs]
        return out

    def yshift(a, k, fill):  # out[x, y, z] = a[x, y + k, z], `fill` beyond the top or bottom
        out = np.full_like(a, fill)
        if k >= 0:
            out[:, :h - k, :] = a[:, k:, :]
        else:
            out[:, -k:, :] = a[:, :h + k, :]
        return out

    head2 = yshift(pas, 2, True)  # room for the head when stepping up (open air above the capture)
    ones = np.ones((w, 1, l), bool)
    src, dst = [], []

    def add(mask, dx, dy, dz):
        f = np.flatnonzero(mask)
        src.append(f)
        dst.append(f + (dx * h + dy) * l + dz)

    for dx, dz in _DIRS:
        ns, npas = hshift(stand, dx, dz), hshift(pas, dx, dz)
        on_plot = hshift(ones, dx, dz)
        nsu = yshift(ns, 1, False)
        add(stand & ns, dx, 0, dz)
        up = stand & ~ns & nsu & head2
        add(up, dx, 1, dz)
        alive = stand & ~ns & ~up & npas & (yshift(npas, 1, True) & on_plot)
        for k in range(1, MAX_DROP + 1):
            alive &= yshift(npas, -k, False)
            nsk = yshift(ns, -k, False)
            add(alive & nsk, dx, -k, dz)
            alive &= ~nsk
    ids = np.flatnonzero(stand)
    s_all, d_all = np.concatenate(src), np.concatenate(dst)
    sc = np.searchsorted(ids, s_all)
    order = np.argsort(sc, kind="stable")  # stable: keeps _DIRS order within each spot
    indptr = np.zeros(len(ids) + 1, np.int64)
    np.cumsum(np.bincount(sc, minlength=len(ids)), out=indptr[1:])
    graph = (ids, indptr, np.searchsorted(ids, d_all)[order])
    wm._graph_cache = graph  # type: ignore[attr-defined]
    return graph


def _bfs(wm: WalkMap, entries, max_steps: int | None = None, goals=None):
    """Level-by-level BFS over _graph that visits spots in the same FIFO order as a deque BFS over
    neighbours(). Returns (ids, steps per stand spot, parent per stand spot or None, first goal reached)."""
    ids, indptr, adj = _graph(wm)
    dist = np.full(len(ids), -1, np.int32)
    parent = np.full(len(ids), -1, np.int64) if goals is not None else None
    is_goal = None
    if goals is not None:
        gf = [np.ravel_multi_index(g, wm.stand.shape) for g in goals if wm.stand[g]]
        is_goal = np.zeros(len(ids), bool)
        if gf:
            is_goal[np.searchsorted(ids, np.array(gf))] = True
    front = []
    for e in entries:
        e = tuple(int(v) for v in e)
        if wm.stand[e]:
            c = int(np.searchsorted(ids, np.ravel_multi_index(e, wm.stand.shape)))
            if dist[c] < 0:
                dist[c] = 0
                front.append(c)
    frontier = np.array(front, np.int64)
    level = 0
    while frontier.size:
        if is_goal is not None and is_goal[frontier].any():
            return ids, dist, parent, int(frontier[np.argmax(is_goal[frontier])])
        if max_steps is not None and level >= max_steps:
            break
        starts, counts = indptr[frontier], indptr[frontier + 1] - indptr[frontier]
        total = int(counts.sum())
        if not total:
            break
        offs = np.repeat(starts - np.cumsum(counts) + counts, counts) + np.arange(total)
        nb, sr = adj[offs], np.repeat(frontier, counts)
        new = dist[nb] < 0
        nb, sr = nb[new], sr[new]
        uniq, first = np.unique(nb, return_index=True)
        keep = np.argsort(first, kind="stable")  # discovery order, as a FIFO queue would have them
        frontier = uniq[keep]
        level += 1
        dist[frontier] = level
        if parent is not None:
            parent[frontier] = sr[first[keep]]
    return ids, dist, parent, None


def reachable(wm: WalkMap, entries, return_steps: bool = False, max_steps: int | None = None) -> np.ndarray:
    """Every stand spot a player can get to from any of the entries (directed: drops are one-way).
    return_steps: an int array of moves from the nearest entry instead (-1 = can't get there).
    max_steps: stop spreading after this many moves."""
    ids, dist, _, _ = _bfs(wm, entries, max_steps)
    steps = np.full(wm.stand.shape, -1, dtype=np.int32)
    steps.reshape(-1)[ids] = dist
    return steps if return_steps else steps >= 0


def summary(wm: WalkMap, reach: np.ndarray) -> dict:
    n = int(wm.stand.sum())
    cut = np.argwhere(wm.stand & ~reach)
    on_build = np.zeros_like(wm.stand)  # the floor under the feet is part of the build
    if wm.design.terrain is not None:
        on_build[:, 1:, :] = wm.design.changed_mask()[:, :-1, :] & (wm.design.data[:, :-1, :] != 0)
    return {
        "standable_spots": n,
        "reachable_spots": int(reach.sum()),
        "unreachable_spots": len(cut),
        "reachable_share": round(float(reach.sum()) / n, 3) if n else 0.0,
        "unreachable_example": cut[0].tolist() if len(cut) else None,
        "unreachable_on_build": int((wm.stand & ~reach & on_build).sum()),
    }


def resolve_entries(wm: WalkMap, entries) -> list[tuple[int, int, int]]:
    """Entries as [x, y, z] stand spots or [x, z] columns (then the highest stand spot in that column)."""
    out = []
    w, h, l = wm.stand.shape
    for e in entries:
        e = [int(v) for v in e]
        sizes = (w, l) if len(e) == 2 else (w, h, l)
        if len(e) in (2, 3) and not all(0 <= v < n for v, n in zip(e, sizes)):
            raise ValueError(f"{e} is outside the design ({w}x{h}x{l}); negative numbers do not wrap")
        if len(e) == 2:
            col = np.nonzero(wm.stand[e[0], :, e[1]])[0]
            if col.size == 0:
                raise ValueError(f"nowhere to stand in column x={e[0]} z={e[1]}")
            out.append((e[0], int(col[-1]), e[1]))
        elif len(e) == 3:
            if not wm.stand[tuple(e)]:
                raise ValueError(f"{e} is not a spot a player can stand on (feet need 2 air and a floor)")
            out.append((e[0], e[1], e[2]))
        else:
            raise ValueError("each entry is [x, z] or [x, y, z]")
    return out


def render_walk_png(wm: WalkMap, reach: np.ndarray, entries=(), scale: int | None = None) -> bytes:
    """Top view (north up): per column the highest spot a player can reach (green, brighter = higher),
    else a standable but cut-off spot (red); blue where the floor you reach is part of the build; white =
    entries; dark = nowhere to stand."""
    from .render import _caption, _grid_image, _scale_for, _to_png

    w, h, l = wm.stand.shape
    ys = np.arange(h)[None, :, None]
    top_reach = np.where(reach, ys, -1).max(axis=1)
    top_stand = np.where(wm.stand, ys, -1).max(axis=1)
    seen = top_stand >= 0
    lo, hi = (int(top_stand[seen].min()), int(top_stand[seen].max())) if seen.any() else (0, 1)
    t = np.clip((np.where(top_reach >= 0, top_reach, top_stand) - lo) / max(hi - lo, 1), 0, 1)
    rgb = np.zeros((w, l, 3), np.float32)
    rgb[:] = (70, 74, 80)
    green = np.stack([40 + 90 * t, 110 + 120 * t, 40 + 60 * t], axis=-1)
    red = np.stack([150 + 90 * t, 50 + 40 * t, 45 + 40 * t], axis=-1)
    rgb = np.where((top_reach >= 0)[..., None], green, np.where(seen[..., None], red, rgb))
    d = wm.design
    if d.terrain is not None:
        built = np.zeros_like(wm.stand)
        built[:, 1:, :] = d.changed_mask()[:, :-1, :] & (d.data[:, :-1, :] != 0)
        on_build = (reach & built).any(axis=1)
        rgb[on_build] = np.stack([60 + 60 * t, 110 + 60 * t, 200 + 40 * t], axis=-1)[on_build]
    for x, _, z in entries:
        rgb[x, z] = (245, 245, 245)
    img = _grid_image(rgb, np.ones((w, l), bool), _scale_for(w, l, scale))
    return _to_png(_caption(img, f"{d.name} walk map  N^ E>  green=reach red=cut off blue=build floor "
                                 f"white=entry  y{lo}..{hi}"))


def entries_for(d: Design, wm: WalkMap) -> list[tuple[int, int, int]]:
    """The design's own entries when set (only those a player can stand on), else the whole plot edge."""
    own = [tuple(int(v) for v in e) for e in d.entries]
    own = [e for e in own if all(0 <= v < m for v, m in zip(e, wm.stand.shape)) and wm.stand[e]]
    return own or edge_entries(wm)


_SIDES = {"n": lambda x, z, w, l: z == 0, "s": lambda x, z, w, l: z == l - 1,
          "w": lambda x, z, w, l: x == 0, "e": lambda x, z, w, l: x == w - 1}


def guess_entries(wm: WalkMap, top: int = 4) -> list[dict]:
    """Likely places a player walks in: edge stand spots grouped into runs along each side (neighbours at
    most 1 block apart in height). Ranked by: on an existing dirt path, share of the plot reachable from it,
    width. Each guess gives the middle spot of its run."""
    w, h, l = wm.stand.shape
    d = wm.design
    path_idx = np.array(["dirt_path" in b for b in d.palette])
    edge = edge_entries(wm)
    total = max(int(wm.stand.sum()), 1)
    runs: list[list[tuple[int, int, int]]] = []
    for side, on in _SIDES.items():
        spots = sorted((e for e in edge if on(e[0], e[2], w, l)), key=lambda e: (e[0] + e[2], e[1]))
        cur: list = []
        for e in spots:
            if cur and abs((e[0] + e[2]) - (cur[-1][0] + cur[-1][2])) <= 1 and abs(e[1] - cur[-1][1]) <= 1:
                cur.append(e)
            else:
                if cur:
                    runs.append([side, cur])
                cur = [e]
        if cur:
            runs.append([side, cur])
    out = []
    for side, run in sorted(runs, key=lambda r: -len(r[1]))[:40]:
        on_path = [e for e in run if e[1] > 0 and path_idx[d.data[e[0], e[1] - 1, e[2]]]]
        pick = (on_path or run)[len(on_path or run) // 2]
        share = round(float(reachable(wm, [pick]).sum()) / total, 3)
        out.append({"spot": list(pick), "side": side, "width": len(run), "on_path": bool(on_path),
                    "reaches_share": share})
    out.sort(key=lambda g: (not g["on_path"], -g["reaches_share"], -g["width"]))
    return out[:top]


def build_floor(d: Design, wm: WalkMap) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(built blocks, lower door halves, covered floor): stand spots with build somewhere above head
    height (on any floor, a hut on bare ground included), door cells excluded. The rooms of a design."""
    door = np.zeros_like(wm.stand)
    for i, b in enumerate(d.palette):
        name, props = blocks.parse(b)
        if name.endswith("_door") and props.get("half", "lower") == "lower":
            door |= d.data == i
    built = d.changed_mask() & (d.data != 0)
    solid_above = np.flip(np.logical_or.accumulate(np.flip(built, axis=1), axis=1), axis=1)
    covered = np.zeros_like(wm.stand)
    covered[:, :-2, :] = solid_above[:, 2:, :]
    return built, door, wm.stand & covered & ~door


def reach_issues(d: Design, limit: int = 5) -> list[dict]:
    """Lint: doors in the build nobody can walk to, and covered build floor (rooms) nobody can reach."""
    from .lint import _issue

    wm = walk_map(d)
    reach = reachable(wm, entries_for(d, wm))
    via = "the entries set on this design" if d.entries else "the plot edge"
    out = []
    built, door, floor = build_floor(d, wm)
    for x, y, z in np.argwhere(door & built & wm.stand & ~reach):
        out.append(_issue(d, "door_unreachable", f"nobody can walk to this door from {via}: add a path, "
                                                 "steps (rise 1 per block) or move the door", x, y, z, "error"))
    lost = floor & ~reach
    from .site import _components

    steps = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
             if (dx, dy, dz) != (0, 0, 0) and not (dx and dz)]
    rooms = sorted(_components(lost, steps), key=len, reverse=True)
    for room in rooms[:limit]:
        x, y, z = room[0]
        out.append(_issue(d, "room_unreachable", f"covered floor of {len(room)} spots nobody can walk into "
                                                 f"from {via}: it needs a door or opening a player can reach",
                          x, y, z, "error"))
    return out


def approach_direction(d: Design) -> str | None:
    """Compass point (n, ne, e, ...) from the build's centre toward the nearest stored entry: the side a
    player walks in from. None when no entries are set or nothing is built."""
    from .eyes import _COMPASS

    built = d.changed_mask() & (d.data != 0)
    if not d.entries or not built.any():
        return None
    xs, _, zs = np.nonzero(built)
    cx, cz = (xs.min() + xs.max()) / 2, (zs.min() + zs.max()) / 2
    ex, _, ez = min(d.entries, key=lambda e: (e[0] - cx) ** 2 + (e[2] - cz) ** 2)
    vx, vz = ex - cx, ez - cz
    if vx == 0 and vz == 0:
        return None
    return max(_COMPASS, key=lambda k: (_COMPASS[k][0] * vx + _COMPASS[k][1] * vz)
               / (abs(_COMPASS[k][0]) + abs(_COMPASS[k][1])) ** 0.5)


def route(wm: WalkMap, entries, goals) -> list[tuple[int, int, int]]:
    """The shortest walk (fewest moves) from any entry to any goal spot, as stand spots in order; [] when
    no goal can be reached."""
    goals = [tuple(int(v) for v in g) for g in goals]
    if not goals:
        return []
    ids, _, parent, hit = _bfs(wm, entries, goals=goals)
    if hit is None:
        return []
    path = [hit]
    while parent[path[-1]] >= 0:
        path.append(int(parent[path[-1]]))
    shape = wm.stand.shape
    return [tuple(int(v) for v in np.unravel_index(ids[c], shape)) for c in path[::-1]]


def route_via(wm: WalkMap, entries, goals, via) -> list[tuple[int, int, int]]:
    """The walk a player takes when there is a built path (via: its stand spots): to the nearest point of
    the path, along the path alone to its point nearest the goals, then on to a goal. Falls back to the
    shortest walk when there is no path or a leg cannot be walked."""
    import dataclasses

    via = [tuple(int(v) for v in c) for c in via if wm.stand[tuple(int(v) for v in c)]]
    plain = route(wm, entries, goals)
    if not via or not plain:
        return plain
    goals = [tuple(int(v) for v in g) for g in goals]
    leg1 = route(wm, entries, via)
    gx, gz = np.mean([g[0] for g in goals]), np.mean([g[2] for g in goals])
    end = min(via, key=lambda c: (c[0] - gx) ** 2 + (c[2] - gz) ** 2)
    on = np.zeros_like(wm.stand)
    on[tuple(np.array(via).T)] = True
    lane = dataclasses.replace(wm, stand=wm.stand & on)
    leg2 = route(lane, [leg1[-1]], [end]) if leg1 else []
    leg3 = route(wm, [end], goals) if leg2 else []
    if not (leg1 and leg2 and leg3):
        return plain
    return leg1 + leg2[1:] + leg3[1:]


def door_sides(wm, x: int, y: int, z: int) -> list[tuple[int, tuple[int, int, int]]]:
    """For a door's lower half at (x, y, z): each open side as (stand spots reachable from it with the door
    shut, that side's spot level with the threshold). The outside reaches the plot, the inside only the room,
    which tells them apart even when eaves roof the doorstep too."""
    import dataclasses

    w, h, l = wm.stand.shape
    shut = dataclasses.replace(wm, stand=wm.stand.copy(), passable=wm.passable.copy())
    shut.stand[x, y, z] = False
    shut.passable[x, y:y + 2, z] = False
    out = []
    for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nx, nz = x + dx, z + dz
        if not (0 <= nx < w and 0 <= nz < l and 0 < y and y + 1 < h):
            continue
        if not (wm.passable[nx, y, nz] and wm.passable[nx, y + 1, nz]):
            continue
        feet = (nx, y, nz) if wm.stand[nx, y, nz] else (nx, y - 1, nz)
        if shut.stand[feet]:
            out.append((int(reachable(shut, [feet]).sum()), (nx, y, nz)))
    return out
