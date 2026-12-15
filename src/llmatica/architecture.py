"""v3 architecture rulebook, as soft lints (roadmap: real principles rescaled for the block grid).

- single_box: one plain volume, no main + secondary hierarchy (a wing, porch, tower or lean-to).
- uneven_rhythm / even_bays: the piers along the main front are unevenly spaced, or split it into an even
  number of bays so there is no middle bay for the door.
- no_base_course: the walls are the same block from the ground to the eaves (no base of a tripartite wall).
- no_forecourt: on a site, the door opens onto too little open ground to stop, turn and look (the release
  after the approach).
- no_prospect: on a site, no sheltered spot inside has a long view out (prospect-refuge).
- flat_approach: on a site with entries, the walk to the door never pinches (a gap, gate, arch) and then
  opens up again before the door (compress then release).
"""

from __future__ import annotations

import numpy as np

from .finish import _DIRS, _Box, _door_groups

BOX_FILL = 0.9      # plan fills this much of its bounding rectangle: one box
MIN_BOX_SIDE = 5
FORECOURT = 5       # the square in front of the door, in blocks
MIN_FORECOURT = 15  # of its 25 spots a player can stand on under open sky
PROSPECT = 16       # blocks of clear view out from a sheltered spot
PINCH = 5           # the walk is this wide or less (or covered overhead): compressed
RELEASE = 9         # then at least this wide and open to the sky: released
MIN_APPROACH = 12   # shorter walks have no sequence to judge
ROOF_REACH = 12     # a built roof this far overhead still shelters (halls run tall in MC)
MAX_SPOTS = 400     # sheltered spots tried (spread over the build) so big builds stay quick


def _single_box(b: _Box) -> list[dict]:
    opaque = b.c.opaque[tuple(slice(int(lo), int(lo) + n) for lo, n in zip(b.lo, b.built.shape))]
    walls = b.built & opaque
    ys = np.nonzero(walls.any(axis=(0, 2)))[0]
    if not len(ys):
        return []
    lower = walls[:, ys[0]:ys[0] + max(1, (ys[-1] - ys[0] + 1) // 2)]
    plan = lower.any(axis=1)
    xs, zs = np.nonzero(plan)
    w, l = xs.max() - xs.min() + 1, zs.max() - zs.min() + 1
    if min(w, l) < MIN_BOX_SIDE:
        return []
    fill = plan.sum() / (w * l)
    if fill < BOX_FILL:
        return []
    cell = (int(xs.min()), int(ys[0]), int(zs.min()))
    return [b.say("single_box", f"the plan is one {w}x{l} rectangle: give it a main volume plus a secondary one "
                  "(a lower wing, porch, tower or lean-to about half to two thirds its size) so it reads as a "
                  "composition, not a box", cell, severity="info")]


def _front(b: _Box, groups: list[dict]) -> tuple[int, int, int, int | None] | None:
    """(facing axis, outward sign, height to read the front at, door across coord x2 or None)."""
    from .style import _faces

    if groups:
        g = max(groups, key=lambda g: len(g["cells"]))
        return g["axis"], g["sgn"], g["y"] + 1, g["m2"]
    air = b.data == 0
    best = None
    for axis, sgn in _DIRS.values():
        n = int(_faces(b.built, air, axis, sgn).sum())
        if best is None or n > best[0]:
            best = (n, axis, sgn)
    assert best is not None
    ys = np.nonzero(b.built.any(axis=(0, 2)))[0]
    return best[1], best[2], int(ys[0]) + 2, None


def _rhythm(b: _Box, groups: list[dict]) -> list[dict]:
    f = _front(b, groups)
    if f is None:
        return []
    axis, sgn, y, door2 = f
    across = 2 if axis == 0 else 0
    if not 0 <= y < b.built.shape[1]:
        return []
    opaque = b.c.opaque[tuple(slice(int(lo), int(lo) + n) for lo, n in zip(b.lo, b.built.shape))]
    sl: list = [slice(None)] * 3
    sl[1] = y
    layer = b.built[tuple(sl)]          # 2D: the two horizontal axes in order (x, z)
    op = (opaque & b.built)[tuple(sl)]
    if across == 2:                     # facing x: rows are x, columns z
        layer, op = layer.T, op.T       # make it (across, along)
    n_across = layer.shape[0]
    front = np.full(n_across, -1)
    where = np.zeros(n_across, int)
    for u in range(n_across):
        hit = np.nonzero(layer[u])[0]
        if len(hit):
            where[u] = hit[-1] if sgn > 0 else hit[0]
            front[u] = int(op[u, where[u]])
    cols = np.nonzero(front >= 0)[0]
    if len(cols) < 7:
        return []
    piers, start = [], None
    for u in range(int(cols[0]), int(cols[-1]) + 2):
        solid = u <= cols[-1] and front[u] == 1
        if solid and start is None:
            start = u
        elif not solid and start is not None:
            piers.append(start + u - 1)  # centre x2
            start = None
    if len(piers) < 3:
        return []
    out = []
    gaps = [(a, c) for a, c in zip(piers, piers[1:]) if door2 is None or not a < door2 < c]
    spans = [(c - a) / 2 for a, c in gaps]
    side = next(s for s, v in _DIRS.items() if v == (axis, sgn))
    if len(spans) >= 2 and max(spans) - min(spans) >= 1:
        cell = [0, y, 0]
        cell[across] = int(piers[0] // 2)
        cell[axis] = int(where[cell[across]])
        gaps_txt = ", ".join(f"{s:g}" for s in spans)
        out.append(b.say("uneven_rhythm", f"the {side} front's piers have uneven spacing ({gaps_txt} blocks between "
                         "centres): space posts and windows evenly, mirrored about the door",
                         cell, severity="info"))
    bays = len(piers) - 1
    if bays % 2 == 0:
        cell = [0, y, 0]
        cell[across] = int(piers[len(piers) // 2] // 2)
        cell[axis] = int(where[cell[across]])
        out.append(b.say("even_bays", f"the {side} front has {bays} bays: an even count leaves a pier, not a bay, in "
                         "the middle; use an odd number so the door or the main window sits on the centre line",
                         cell, severity="info"))
    return out


def _base_course(b: _Box) -> list[dict]:
    from .style import _faces

    opaque = b.c.opaque[tuple(slice(int(lo), int(lo) + n) for lo, n in zip(b.lo, b.built.shape))]
    walls = b.built & opaque
    air = b.data == 0
    faces = np.zeros_like(walls)
    for axis, sgn in _DIRS.values():
        faces |= _faces(walls, air, axis, sgn)
    ys = np.nonzero(faces.any(axis=(0, 2)))[0]
    if len(ys) < 4:
        return []
    bottom = faces[:, ys[0]]
    middle = faces[:, ys[len(ys) // 2]]

    def top_block(mask, y):
        ids, counts = np.unique(b.base[:, y][mask], return_counts=True)
        return ids[np.argmax(counts)] if len(ids) else None

    if top_block(bottom, ys[0]) != top_block(middle, ys[len(ys) // 2]):
        return []
    x, z = np.argwhere(bottom)[0]
    name = b.name((x, ys[0], z))
    return [b.say("no_base_course", f"the walls are {name} from the ground up: give them a base course (a row or "
                  "two of a heavier block, like stone under wood) so the wall reads base, middle, top",
                  (x, ys[0], z), severity="info")]


def _forecourt(b: _Box, groups: list[dict]) -> list[dict]:
    if b.d.terrain is None:
        return []
    out = []
    p, s = b.passable, b.solid
    for g in groups:
        axis, sgn, across, y = g["axis"], g["sgn"], g["across"], g["y"]
        mid = g["m2"] // 2
        count = 0
        for k in range(1, FORECOURT + 1):
            for j in range(-(FORECOURT // 2), FORECOURT // 2 + 1):
                c = [0, 0, 0]
                c[axis] = g["plane"] + sgn * k
                c[across] = mid + j
                if not (0 <= c[axis] < p.shape[axis] and 0 <= c[across] < p.shape[across]):
                    continue
                for fy in range(max(y - 2, 1), min(y + 2, p.shape[1] - 1)):
                    c[1] = fy
                    t = tuple(c)
                    if p[t] and p[c[0], fy + 1, c[2]] and s[c[0], fy - 1, c[2]] and b.sky[t]:
                        count += 1
                        break
        if count < MIN_FORECOURT:
            out.append(b.say("no_forecourt", f"the {g['side']} door opens onto {count} open spots: leave a "
                             f"{FORECOURT}x{FORECOURT} forecourt or landing so the approach can stop, turn and "
                             "take in the view before going in", g["cells"][0], severity="info"))
    return out


def _prospect(b: _Box) -> list[dict]:
    if b.d.terrain is None:
        return []
    d = b.d
    see_t = np.array([(not ("_door" in n or "gate" in n) and bool(b.c.pass_t[i])) or "glass" in n
                      for i, n in enumerate(b.names)])
    see = see_t[d.data]  # the whole design: the view runs past the box
    p, s = b.passable, b.solid
    stand = np.zeros_like(p)
    stand[:, 1:-1] = p[:, 1:-1] & p[:, 2:] & s[:, :-2]
    roof = np.zeros_like(p)
    from .finish import _shift

    for k in range(2, ROOF_REACH + 1):
        roof |= _shift(b.built, 1, k)
    inside = ~b.built & ~_shift(b.built, 1, 1)  # a doorway is not a seat: its view is the door's, not a room's
    spots = np.argwhere(stand & roof & ~b.sky & inside)
    if not len(spots):
        return []
    spots = spots[:: max(1, len(spots) // MAX_SPOTS)] + b.lo
    w, h, l = d.data.shape
    sky_t = None
    best = 0
    for x, y, z in spots:
        ey = y + 1
        if ey >= h:
            continue
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n, cx, cz, outside = 0, x, z, False
            while True:
                cx, cz = cx + dx, cz + dz
                if not (0 <= cx < w and 0 <= cz < l) or not see[cx, ey, cz]:
                    break
                n += 1
                if not outside:
                    if sky_t is None:
                        cover = b.c.cover
                        sky_t = ~np.flip(np.logical_or.accumulate(np.flip(cover, 1), axis=1), 1)
                    outside = bool(ey + 1 >= h or sky_t[cx, ey + 1, cz])
            if outside:
                best = max(best, n)
            if best >= PROSPECT:
                return []
    x, y, z = (int(v) for v in spots[len(spots) // 2] - b.lo)
    return [b.say("no_prospect", f"no sheltered spot inside has a view out longer than {best} blocks: give the main "
                  f"room a window or opening onto a long view ({PROSPECT}+ blocks) so it is a refuge with a prospect",
                  (x, y, z), severity="info")]


def _approach(b: _Box) -> list[dict]:
    from . import journey
    from .journey_map import _sightline

    d = b.d
    if d.terrain is None or not d.entries:
        return []
    wm = journey.walk_map(d)
    entries = [tuple(int(v) for v in e) for e in d.entries]  # the user's arrivals only, not the whole plot edge
    entries = [e for e in entries if all(0 <= v < m for v, m in zip(e, wm.stand.shape)) and wm.stand[e]]
    if not entries:
        return []
    _, door, _ = journey.build_floor(d, wm)
    goals = [tuple(int(v) for v in c) for c in np.argwhere(door & wm.stand)]
    if not goals:
        return []
    laid = (d.think.get("site_work") or {}).get("cells") or []
    via = [(x, y + 1, z) for x, y, z in laid if y + 1 < wm.stand.shape[1] and wm.stand[x, y + 1, z]]
    path = journey.route_via(wm, entries, goals, via)
    if len(path) < MIN_APPROACH:
        return []
    h = d.data.shape[1]
    width, covered = [], []
    for i, c in enumerate(path[:-1]):
        nxt = path[i + 1]
        dx, dz = int(np.sign(nxt[0] - c[0])), int(np.sign(nxt[2] - c[2]))
        px, pz = (dz, dx) if dx == 0 or dz == 0 else (dz, -dx)
        width.append(1 + min(_sightline(wm, c, px, pz), RELEASE) + min(_sightline(wm, c, -px, -pz), RELEASE))
        x, y, z = c
        covered.append(bool((d.data[x, y + 2:min(h, y + 7), z] != 0).any()))
    tight = [w <= PINCH or cv for w, cv in zip(width, covered)]
    open_ = [w >= RELEASE and not cv for w, cv in zip(width, covered)]
    walk = len(width) - 2  # the last steps are the door itself
    pinch = next((i for i in range(walk) if tight[i]), None)
    x, y, z = path[-1]
    if pinch is None:
        return [b.say("flat_approach", f"the {len(path)}-step walk from the entry to the door is open the whole way: "
                      "pinch it partway (a gap between walls or rocks, a gate, an arch or an overhang, "
                      f"{PINCH} wide or less) so the space at the door feels like a release",
                      (x - int(b.lo[0]), y - int(b.lo[1]), z - int(b.lo[2])), severity="info")]
    if not any(open_[pinch:]):
        px_, py_, pz_ = path[pinch]
        return [b.say("flat_approach", f"the walk pinches at {px_},{py_},{pz_} but never opens up again before "
                      f"the door: widen the last stretch to {RELEASE}+ blocks under open sky (a forecourt) so "
                      "the squeeze pays off", (x - int(b.lo[0]), y - int(b.lo[1]), z - int(b.lo[2])),
                      severity="info")]
    return []


def check(c) -> list[dict]:
    b = _Box(c, margin=FORECOURT + 1)
    if b.empty:
        return []
    groups = _door_groups(b)
    return (_single_box(b) + _rhythm(b, groups) + _base_course(b) + _forecourt(b, groups) + _prospect(b)
            + _approach(b))
