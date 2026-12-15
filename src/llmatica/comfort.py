"""Feel (UX): is the build comfortable to walk through, not just possible?

Minimums come from the player's preferences (defaults from docs/research/look-and-feel.md:
walkways 3 wide, rooms 3 high, big halls 4+). Only walkable build floor a player can reach counts; door
cells and their neighbours are doorways, not walkways.
"""

from __future__ import annotations

import numpy as np

from . import blocks, journey, prefs, site
from .design import Design

MIN_LENGTH = 3      # a narrow stretch this long is a walkway, shorter is a gap or doorway
HALL_AREA = 64      # floor blocks: from here a room reads as a hall
_N4 = ((1, 0), (-1, 0), (0, 1), (0, -1))
# standing on these is climbing on furniture, not a floor: their tops don't need room headroom
_FURNITURE = ("chest", "barrel", "crafting_table", "furnace", "smoker", "bookshelf", "_bed", "lectern", "anvil",
              "enchanting_table", "cauldron", "composter", "loom", "_table", "stonecutter", "grindstone",
              "brewing_stand", "jukebox", "note_block", "shulker_box", "beehive", "decorated_pot", "crafter")


def _on_furniture(data: np.ndarray, palette: list[str]) -> np.ndarray:
    """Cells whose block below is furniture."""
    furn = np.array([any(k in blocks.parse(b)[0] for k in _FURNITURE) for b in palette], bool)
    out = np.zeros(data.shape, bool)
    out[:, 1:, :] = furn[data[:, :-1, :]]
    return out


def _comfy(walkable: np.ndarray) -> np.ndarray:
    """Cells inside some k x k square of walkable columns (k = the walkway_min preference), counting columns
    walkable one block up or down as level, so a 3-wide flight of stairs is as wide as a 3-wide hall."""
    k = prefs.current.walkway_min
    near = walkable.copy()
    near[:, 1:, :] |= walkable[:, :-1, :]
    near[:, :-1, :] |= walkable[:, 1:, :]
    w, _, l = near.shape
    if w < k or l < k:
        return np.zeros_like(walkable)
    corner = np.ones((w - k + 1, near.shape[1], l - k + 1), bool)
    for i in range(k):
        for j in range(k):
            corner &= near[i:w - k + 1 + i, :, j:l - k + 1 + j]
    out = np.zeros_like(walkable)
    for i in range(k):
        for j in range(k):
            out[i:w - k + 1 + i, :, j:l - k + 1 + j] |= corner
    return out & walkable


def _entries(d: Design, wm: journey.WalkMap) -> list[tuple[int, int, int]]:
    """The design's entries, else the plot edge; a standalone build is entered at its lowest edge level,
    not from its roof."""
    if d.entries or d.terrain is not None:
        return journey.entries_for(d, wm)
    ring = journey.edge_entries(wm)
    if not ring:
        return []
    low = min(y for _, y, _ in ring)
    return [e for e in ring if e[1] <= low + 1]


def _components(mask: np.ndarray, vertical: bool) -> list[list[tuple[int, int, int]]]:
    """Connected groups: 4 neighbours in x/z, plus one step up or down when vertical (stairs). Run-based
    (site._components), so a 1000-wide floor is fast; stand spots never stack directly, so the runs'
    straight-up joins never fire."""
    steps = tuple((dx, dy, dz) for dx, dz in _N4 for dy in ((-1, 0, 1) if vertical else (0,)))
    return site._components(mask, steps)


def _span(line: np.ndarray, i: int) -> int:
    """Length of the run of True around index i in a 1-D mask."""
    if not line[i]:
        return 0
    a = i
    while a > 0 and line[a - 1]:
        a -= 1
    b = i
    while b + 1 < len(line) and line[b + 1]:
        b += 1
    return b - a + 1


def _headroom(passable: np.ndarray, cap: int = 6) -> np.ndarray:
    """Air above each cell (counting the cell), up to cap; above the top of the design counts as air."""
    w, h, l = passable.shape
    pad = np.concatenate([passable, np.ones((w, cap, l), bool)], axis=1)
    alive = np.ones(passable.shape, bool)
    hr = np.zeros(passable.shape, np.int16)
    for k in range(cap):
        alive &= pad[:, k:k + h, :]
        hr += alive
    return hr


def check(d: Design, limit: int = 5) -> list[dict]:
    from .lint import _issue

    built = d.changed_mask() & (d.data != 0)
    if not built.any():
        return []
    wm = journey.walk_map(d)
    reach = journey.reachable(wm, _entries(d, wm))
    _, door, covered = journey.build_floor(d, wm)
    on_build = np.zeros_like(built)
    on_build[:, 1:, :] = built[:, :-1, :]
    walk = wm.stand & reach & (on_build | covered | d.changed_mask())
    out = []

    # work in the build's box (plus a margin) so 1000-wide plots stay cheap
    pts = np.argwhere(built)
    walk_min, ceiling_min, hall_ceiling = (prefs.current.walkway_min, prefs.current.ceiling_min,
                                           prefs.current.hall_ceiling)
    lo = np.maximum(pts.min(axis=0) - walk_min - 1, 0)
    hi = pts.max(axis=0) + walk_min + 2
    box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    walkable, walk, door, covered = (wm.stand & reach)[box], walk[box], door[box], covered[box]
    reach, passable, furniture = reach[box], wm.passable[box], _on_furniture(d.data[box], d.palette)

    def at(c):
        return tuple(int(v) + int(o) for v, o in zip(c, lo))

    # walkways: build floor not inside any 3x3 walkable square, away from doors, long enough to matter
    near_door = door.copy()
    for dx, dz in _N4 + ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        near_door |= np.roll(np.roll(door, dx, axis=0), dz, axis=2)
    narrow = walk & ~_comfy(walkable) & ~near_door
    found = []
    for g in _components(narrow, vertical=True):
        xs, zs = [c[0] for c in g], [c[2] for c in g]
        if max(max(xs) - min(xs), max(zs) - min(zs)) + 1 >= MIN_LENGTH:
            found.append(g)
    for g in sorted(found, key=len, reverse=True)[:limit]:
        x0, y0, z0 = g[0]
        across = min(_span(walkable[:, y0, z0], x0),
                     _span(walkable[x0, y0, :], z0))
        out.append(_issue(d, "narrow_walkway", f"a walkway of {len(g)} spots is only {across} wide: players like "
                          f"{walk_min}+ wide to walk side by side without bumping", *at(g[0])))

    # ceilings: covered reachable floor
    rooms = covered & reach & ~furniture
    hr = _headroom(passable)
    low = np.argwhere(rooms & (hr < ceiling_min))
    if len(low):
        x, y, z = (int(v) for v in low[0])
        out.append(_issue(d, "low_ceiling", f"{len(low)} covered floor spot(s) have only {int(hr[x, y, z])} blocks "
                          f"of headroom: rooms feel cramped below {ceiling_min} (you can't even jump at 2)",
                          *at((x, y, z))))
    for g in _components(rooms, vertical=False):
        if len(g) < HALL_AREA:
            continue
        med = float(np.median(hr[tuple(np.array(g).T)]))
        if med < hall_ceiling:
            out.append(_issue(d, "hall_ceiling", f"a {len(g)}-block room has a {med:.0f}-block ceiling: halls this "
                              f"big read better at {hall_ceiling}+ (vary ceiling heights)", *at(g[0]),
                              severity="info"))
    return out
