"""Build checks a player would notice in seconds: things that look broken or play badly.

Each finding has a rule, a short message and the local cell (plus world coordinates when the design
knows its origin). The checks only look at the build (cells that differ from the site), but use the
terrain around it for context.
"""

from __future__ import annotations

import numpy as np

from . import blocks, prefs
from .design import Design

GRAVITY = ("sand", "red_sand", "gravel", "concrete_powder", "anvil", "suspicious_sand", "suspicious_gravel")
LIGHTS = {"torch": 14, "wall_torch": 14, "lantern": 15, "soul_lantern": 10, "soul_torch": 10, "glowstone": 15,
          "sea_lantern": 15, "shroomlight": 15, "campfire": 15, "jack_o_lantern": 15, "redstone_lamp": 15,
          "end_rod": 14, "beacon": 15, "froglight": 15, "candle": 3, "lava": 15, "magma_block": 3}
_FACING = {"north": (0, -1), "south": (0, 1), "east": (1, 0), "west": (-1, 0)}

CRITIQUE_CHECKLIST = [
    "Journey: from the reveal and approach views, is it obvious where to walk and where the door is?",
    "Massing: does the silhouette read as one clear shape with a dominant roof, not a box with a hat?",
    "Ratio: is the build in proportion to the cliffs/trees around it, with open space left in front?",
    "Depth: are walls layered (frame, wall, recessed windows) or flat for more than ~5 blocks?",
    "Ground: does the foundation blend into the terrain (gradient, rubble, plants) instead of a hard cut?",
    "Threshold: does the door have a landing, light, and something framing it?",
    "Inside: is the first room readable, lit, and does a window frame a good view out?",
    "Anything that looks broken: stairs to nowhere, odd trapdoors, floating bits, windows into dirt?",
    "Scale + feel: next to the red player, are walkways 3+ wide and rooms 3+ high? Is it the size asked for?",
    "Taste: does it use the techniques from the board, more than one block per surface, and match the "
    "reference's character? Check every one of the user's rules (your_rules).",
    "Symmetry: are the door, posts, windows, lights and the first inner opening mirrored about the entrance "
    "(an even-width door needs even-width openings and lights in pairs)?",
    "Finish: does glass run straight with no pane bending at a post, does every roof edge keep one overhang "
    "(or none), does the floor reach the threshold and porch, and are corners and terrain seams dressed?",
    "Architecture: is there a main volume plus a smaller one, an odd number of evenly spaced bays, a base "
    "course under the walls, and a forecourt where the approach opens up before the door?",
]


def _classify(palette: list[str]):
    n = len(palette)
    opaque = np.zeros(n, bool)
    solid = np.zeros(n, bool)       # something you can stand on
    passable = np.ones(n, bool)     # you can walk through it
    gravity = np.zeros(n, bool)
    light = np.zeros(n, np.int16)
    for i, b in enumerate(palette):
        if blocks.is_air(b):
            continue
        name, props = blocks.parse(b)
        short = name.split(":")[-1]
        thin = any(k in short for k in ("torch", "flower", "sapling", "grass", "fern", "bush", "vine", "button",
                                        "lever", "rail", "sign", "banner", "carpet", "pressure_plate",
                                        "seagrass", "kelp", "tulip", "poppy", "dandelion", "mushroom", "lichen"))
        if short.endswith("grass_block"):
            thin = False
        is_water = short in ("water", "lava", "bubble_column")
        door = short.endswith("_door") or "fence_gate" in short
        passable[i] = thin or is_water or door or (short.endswith("trapdoor") and props.get("open") == "true")
        solid[i] = not (thin or is_water or door)
        opaque[i] = solid[i] and not any(k in short for k in ("glass", "leaves", "fence", "bars", "chain",
                                                               "trapdoor", "slab", "stairs", "wall", "lantern"))
        gravity[i] = any(short == g or short.endswith("_" + g) or short.endswith(g) for g in GRAVITY)
        for k, v in LIGHTS.items():
            if short == k or short.endswith("_" + k) or (k == "candle" and short.endswith("candle")):
                if props.get("lit", "true") != "false":
                    light[i] = max(light[i], v)
    return opaque, solid, passable, gravity, light


class _Ctx:
    def __init__(self, d: Design):
        self.d = d
        self.opaque_t, self.solid_t, self.pass_t, self.grav_t, self.light_t = _classify(d.palette)
        self.data = d.data
        self.solid = self.solid_t[d.data]
        self.passable = self.pass_t[d.data]
        self.opaque = self.opaque_t[d.data]
        cover_t = self.solid_t & np.array(["glass" not in b and "leaves" not in b for b in d.palette])
        self.cover = cover_t[d.data]  # blocks sky light (stairs and slabs do, glass and leaves barely)
        self.build = d.changed_mask() & (d.data != 0)
        self.shape = d.data.shape

    def inside(self, x, y, z) -> bool:
        w, h, l = self.shape
        return 0 <= x < w and 0 <= y < h and 0 <= z < l

    def pas(self, x, y, z) -> bool:
        return not self.inside(x, y, z) or bool(self.passable[x, y, z])

    def sol(self, x, y, z) -> bool:
        return self.inside(x, y, z) and bool(self.solid[x, y, z])

    def standable(self, x, y, z) -> bool:
        """A player can stand with feet in (x, y, z)."""
        return self.pas(x, y, z) and self.pas(x, y + 1, z) and self.sol(x, y - 1, z)

    def open_sky(self, x, y, z) -> bool:
        if not self.inside(x, 0, z):
            return True
        return not self.cover[x, y + 1:, z].any()


def _where(d: Design, x, y, z) -> dict:
    out = {"local": [int(x), int(y), int(z)]}
    if d.world_origin is not None:
        ox, oy, oz = d.world_origin
        out["world"] = [int(x) + ox, int(y) + oy, int(z) + oz]
    return out


def _issue(d, rule, msg, x, y, z, severity="warn") -> dict:
    return {"rule": rule, "severity": severity, "message": msg, **_where(d, x, y, z)}


def _stair_links(c: _Ctx) -> tuple[np.ndarray, np.ndarray]:
    """Cell pairs joined along an edge by a stair's raised back: a bottom stair meets the block one up on
    its facing side (a top stair: one down). That is how stepped stair roofs hold together."""
    a, b = [], []
    for i, blk in enumerate(c.d.palette):
        name, props = blocks.parse(blk)
        if not name.endswith("_stairs") or props.get("facing") not in _FACING:
            continue
        fx, fz = _FACING[props["facing"]]
        dy = -1 if props.get("half") == "top" else 1
        for x, y, z in np.argwhere(c.data == i):
            n = (x + fx, y + dy, z + fz)
            if c.inside(*n) and c.data[n] != 0:
                a.append((x, y, z))
                b.append(n)
    return np.array(a, np.int64).reshape(-1, 3), np.array(b, np.int64).reshape(-1, 3)


def check_floating(c: _Ctx) -> list[dict]:
    """Build blocks not connected (through faces, or a stair's raised back edge) to the ground or the site."""
    occ = c.data != 0
    if not c.build.any():
        return []
    if c.d.terrain is not None:
        seed = occ & ~c.build
    else:
        seed = np.zeros_like(occ)
        seed[:, 0, :] = occ[:, 0, :]
        ys = np.nonzero(occ.any(axis=(0, 2)))[0]
        if ys.size:
            seed[:, ys[0], :] = occ[:, ys[0], :]
    reached = seed.copy()
    la, lb = _stair_links(c)
    ia, ib = tuple(la.T), tuple(lb.T)
    for _ in range(4096):
        grow = reached.copy()
        if len(la):
            grow[ib] |= reached[ia]
            grow[ia] |= reached[ib]
        grow[1:] |= reached[:-1]
        grow[:-1] |= reached[1:]
        grow[:, 1:] |= reached[:, :-1]
        grow[:, :-1] |= reached[:, 1:]
        grow[:, :, 1:] |= reached[:, :, :-1]
        grow[:, :, :-1] |= reached[:, :, 1:]
        grow &= occ
        if (grow == reached).all():
            break
        reached = grow
    loose = np.argwhere(c.build & ~reached)
    out = []
    if len(loose):
        x, y, z = loose[0]
        out.append(_issue(c.d, "floating", f"{len(loose)} build block(s) are not attached to anything "
                                           f"(first: {c.d.palette[c.data[x, y, z]]})", x, y, z, "error"))
    return out


def check_gravity(c: _Ctx) -> list[dict]:
    out = []
    pts = np.argwhere(c.build & c.grav_t[c.data])
    for x, y, z in pts:
        if y == 0 or c.data[x, y - 1, z] == 0 or c.passable[x, y - 1, z]:
            out.append(_issue(c.d, "unsupported_gravity", f"{c.d.palette[c.data[x, y, z]]} has nothing under it "
                                                          "and will fall", x, y, z, "error"))
    return out


def check_stairs(c: _Ctx) -> list[dict]:
    """Walkable stairs (bottom half, headroom above) that lead nowhere at both ends."""
    out = []
    for i, b in enumerate(c.d.palette):
        name, props = blocks.parse(b)
        if not name.endswith("_stairs") or props.get("half", "bottom") != "bottom":
            continue
        fx, fz = _FACING.get(props.get("facing", "north"), (0, -1))
        for x, y, z in np.argwhere((c.data == i) & c.build):
            if not (c.pas(x, y + 1, z) and c.pas(x, y + 2, z)):
                continue  # covered: part of a roof or a decorative row
            # top end: step onto the block in front (facing side) one level up
            tx, tz = x + fx, z + fz
            top_ok = (c.standable(tx, y + 1, tz) or c.standable(tx, y, tz)
                      or (c.inside(tx, y + 1, tz) and blocks.base_id(c.d.palette[c.data[tx, y + 1, tz]]).endswith(
                          "_stairs")))
            bx, bz = x - fx, z - fz
            bottom_ok = (c.standable(bx, y, bz) or c.standable(bx, y - 1, bz)
                         or (c.inside(bx, y - 1, bz) and blocks.base_id(c.d.palette[c.data[bx, y - 1, bz]]).endswith(
                             "_stairs")))
            if top_ok and bottom_ok:
                continue
            above_front = blocks.base_id(c.d.palette[c.data[tx, y + 1, tz]]) if c.inside(tx, y + 1, tz) else ""
            back = blocks.parse(c.d.palette[c.data[bx, y, bz]]) if c.inside(bx, y, bz) else ("", {})
            if above_front.endswith("_slab") or (
                    back[0].endswith("_slab") and back[1].get("type") == "bottom"):
                continue  # a roof course, half-pitch (stair, slab, stair...) too, even where it runs into a hill
            if c.sol(bx, y, bz) and c.sol(bx, y + 1, bz) and not (c.pas(bx, y, bz) or c.pas(bx, y + 1, bz)):
                out.append(_issue(c.d, "stairs_to_nowhere", f"{b} starts against a wall: there is no way onto "
                                                            "its bottom step", x, y, z))
                continue
            if c.inside(tx, y, tz):
                nb_name, nb_props = blocks.parse(c.d.palette[c.data[tx, y, tz]])
                if nb_name.endswith("_stairs") and _FACING.get(nb_props.get("facing", "")) == (-fx, -fz):
                    continue  # back-to-back pair: a roof ridge
            if not c.sol(x, y - 1, z) and c.inside(bx, y - 1, bz) and \
                    blocks.base_id(c.d.palette[c.data[bx, y - 1, bz]]).endswith("_stairs"):
                continue  # resting on air with the slope continuing below: a roof course, not a walkway
            above_front = blocks.base_id(c.d.palette[c.data[tx, y + 1, tz]]) if c.inside(tx, y + 1, tz) else ""
            if above_front.endswith(("_stairs", "_slab")):
                continue  # roof course or ridge cap continues above
            if props.get("shape", "straight") != "straight" and any(
                    c.inside(x + dx, y + 1, z + dz)
                    and blocks.base_id(c.d.palette[c.data[x + dx, y + 1, z + dz]]).endswith(("_stairs", "_slab"))
                    for dx in (-1, 0, 1) for dz in (-1, 0, 1) if dx or dz):
                continue  # corner of a roof course: the next course sits diagonally above it
            ridge_x, ridge_z = tx + fx, tz + fz
            if c.inside(ridge_x, y, ridge_z) and not c.sol(tx, y + 1, tz):
                rn, rp = blocks.parse(c.d.palette[c.data[ridge_x, y, ridge_z]])
                if rn.endswith("_stairs") and _FACING.get(rp.get("facing", "")) == (-fx, -fz):
                    continue  # ridge with a one-block gap
            end = "either end" if not (top_ok or bottom_ok) else ("the top" if not top_ok else "the bottom")
            out.append(_issue(c.d, "stairs_to_nowhere", f"{b} cannot be walked at {end}", x, y, z))
    return out


def check_doors(c: _Ctx) -> list[dict]:
    out = []
    for i, b in enumerate(c.d.palette):
        name, props = blocks.parse(b)
        if not name.endswith("_door") or props.get("half", "lower") != "lower":
            continue
        for x, y, z in np.argwhere((c.data == i) & c.build):
            sides = []
            for ax in (0, 2):
                a = [x, y, z]
                bb = [x, y, z]
                a[ax] -= 1
                bb[ax] += 1
                if c.pas(*a) and c.pas(a[0], y + 1, a[2]) and c.pas(*bb) and c.pas(bb[0], y + 1, bb[2]):
                    sides = [a, bb]
            if not sides:
                out.append(_issue(c.d, "door_blocked", f"{b} has no clear walk-through line (blocked on one side)",
                                  x, y, z, "error"))
                continue
            for sx, sy, sz in sides:
                if c.standable(sx, sy, sz):
                    continue
                drop = 0
                yy = sy - 1
                while yy >= 0 and c.inside(sx, yy, sz) and not c.sol(sx, yy, sz):
                    drop += 1
                    yy -= 1
                if c.inside(sx, sy, sz) and drop >= 1:
                    out.append(_issue(c.d, "door_no_landing", f"{b}: no floor in front of the door "
                                                              f"(drop of {drop}+ blocks); add a landing or steps",
                                      sx, sy, sz))
    return out


def check_trapdoors(c: _Ctx) -> list[dict]:
    """Trapdoor sills/shutters sitting at foot level outside: they read as clutter or a broken step."""
    out = []
    for i, b in enumerate(c.d.palette):
        name, props = blocks.parse(b)
        if not name.endswith("trapdoor"):
            continue
        for x, y, z in np.argwhere((c.data == i) & c.build):
            hugs_wall = any(c.inside(x + dx, y, z + dz) and c.build[x + dx, y, z + dz] and c.opaque[x + dx, y, z + dz]
                            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)))
            if not hugs_wall:
                continue
            below_solid = c.sol(x, y - 1, z) and not blocks.base_id(c.d.palette[c.data[x, y - 1, z]]).endswith(
                "trapdoor")
            if not below_solid:
                continue  # hangs over air: a real sill or shutter
            low_window = any(c.inside(x + dx, yy, z + dz) and "glass" in c.d.palette[c.data[x + dx, yy, z + dz]]
                             for yy in (y, y + 1) for dx, dz in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)))
            # standing on the ground, a sill is where you walk even when a window is above it
            msg = (f"{b} is a sill on the ground, at foot level: the window above it is too low. Raise the window "
                   "so the sill hangs over air, or drop the sill") if low_window else (
                   f"{b} hugs a wall at foot level with no window above it; sills belong under raised windows")
            out.append(_issue(c.d, "trapdoor_at_foot_level", msg, x, y, z))
    return out


def check_windows(c: _Ctx) -> list[dict]:
    """Glass that looks straight into dirt or rock."""
    out = []
    if c.d.terrain is None:
        return out
    terr_opaque = c.opaque & ~c.build
    for i, b in enumerate(c.d.palette):
        if "glass" not in b:
            continue
        for x, y, z in np.argwhere((c.data == i) & c.build):
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                if c.inside(x + dx, y, z + dz) and terr_opaque[x + dx, y, z + dz] \
                        and c.pas(x - dx, y, z - dz):
                    out.append(_issue(c.d, "window_into_ground", f"{b} looks straight into "
                                      f"{c.d.palette[c.data[x + dx, y, z + dz]]}", x, y, z))
                    break
    return out


def _block_light(c: _Ctx) -> np.ndarray:
    lvl = c.light_t[c.data].astype(np.int16)
    trans = ~c.opaque
    for _ in range(15):
        nb = lvl.copy()
        nb[1:] = np.maximum(nb[1:], lvl[:-1] - 1)
        nb[:-1] = np.maximum(nb[:-1], lvl[1:] - 1)
        nb[:, 1:] = np.maximum(nb[:, 1:], lvl[:, :-1] - 1)
        nb[:, :-1] = np.maximum(nb[:, :-1], lvl[:, 1:] - 1)
        nb[:, :, 1:] = np.maximum(nb[:, :, 1:], lvl[:, :, :-1] - 1)
        nb[:, :, :-1] = np.maximum(nb[:, :, :-1], lvl[:, :, 1:] - 1)
        nb = np.where(trans, nb, lvl)
        if (nb == lvl).all():
            break
        lvl = nb
    return lvl


def check_dark_spots(c: _Ctx) -> list[dict]:
    """Covered floor inside the build where block light is 0, so hostile mobs can spawn."""
    if not c.build.any():
        return []
    pts = np.argwhere(c.build)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    lvl = _block_light(c)
    dark = []
    for x in range(lo[0], hi[0] + 1):
        for z in range(lo[2], hi[2] + 1):
            for y in range(max(lo[1], 1), hi[1] + 1):
                if not c.opaque[x, y - 1, z] or not c.build[x, y + 1:, z].any():
                    continue  # needs a solid floor and part of the build overhead
                if not c.standable(x, y, z) or c.data[x, y, z] != 0 or c.open_sky(x, y, z):
                    continue
                if lvl[x, y, z] == 0 and not any(c.open_sky(x + dx, y, z + dz) for dx in (-1, 0, 1)
                                                  for dz in (-1, 0, 1) if c.inside(x + dx, y, z + dz)):
                    dark.append((x, y, z))  # skip eaves: only spots at least one block from open sky
    if not dark:
        return []
    x, y, z = dark[0]
    return [_issue(c.d, "dark_spawnable", f"{len(dark)} covered floor spot(s) inside the build have block light 0 "
                                          "(mobs can spawn); add lights", x, y, z)]


def check_scope(c: _Ctx) -> list[dict]:
    """The build against the request's scope: far smaller or bigger than asked, invented ground or site."""
    from .scope import check

    return check(c.d)


def check_comfort(c: _Ctx) -> list[dict]:
    """Feel: walkways under 3 wide, rooms under 3 high, big halls under 4 (soft warnings)."""
    from .comfort import check

    return check(c.d)


def check_style(c: _Ctx) -> list[dict]:
    """The styling checklist: flat walls, few depth planes, one-block façades, even width with one door."""
    from .style import check

    return check(c.d, c.opaque)


def check_finish(c: _Ctx) -> list[dict]:
    """Finish: pane bends, symmetry about the door, roof edges, floors to the threshold, raw terrain seams."""
    from .finish import check

    return check(c)


def check_architecture(c: _Ctx) -> list[dict]:
    """v3 rulebook: hierarchy, bay rhythm, base course, forecourt (soft, info)."""
    from .architecture import check

    return check(c)


def check_reach(c: _Ctx) -> list[dict]:
    """Doors and covered build floor nobody can walk to from the design's entries (plot edge by default)."""
    from .journey import reach_issues  # journey builds on this module

    return reach_issues(c.d)


CHECKS = {
    "floating": check_floating, "gravity": check_gravity, "stairs": check_stairs, "doors": check_doors,
    "trapdoors": check_trapdoors, "windows": check_windows, "dark": check_dark_spots,
    "reach": check_reach, "scope": check_scope,
    "comfort": check_comfort, "style": check_style, "finish": check_finish,
    "architecture": check_architecture,
}


def lint(d: Design, checks: list[str] | None = None, limit: int = 40) -> dict:
    c = _Ctx(d)
    issues: list[dict] = []
    for name in checks or list(CHECKS):
        if name not in CHECKS:
            raise ValueError(f"unknown check {name!r}; choose from {list(CHECKS)}")
        issues += CHECKS[name](c)
    off = set(prefs.current.lint_off)  # rules the player chose not to hear about
    issues = [i for i in issues if i["rule"] not in off]
    by_rule: dict[str, int] = {}
    for it in issues:
        by_rule[it["rule"]] = by_rule.get(it["rule"], 0) + 1
    return {"issue_count": len(issues), "by_rule": by_rule, "issues": issues[:limit],
            "truncated": max(0, len(issues) - limit)}
