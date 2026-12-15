"""Roofs: gable, hip, shed, eaves skirts and dormers. Every block and size is a caller parameter.

Conventions shared by every function here
-----------------------------------------
* Coordinates are design-local: x = east, y = up, z = south.
* ``x, z, width, length`` is the footprint of the WALLS the roof sits on (outer wall box). ``y`` is the
  height of the roof row directly above the wall line. Overhang rows step DOWN from there as they go
  outward, so the eave hangs below the wall top; rows inside the walls step up toward the ridge.
* Any block parameter accepts a block string (``"spruce_stairs"``, ``"@roof"``) or a weighted mix
  ``{"spruce_stairs": 3, "dark_oak_stairs": 1}``. Mixes are picked with ``random.Random(seed)``
  (seed None means 0), so the same call always gives the same result.
* Geometry states are computed: stairs get ``facing`` (the side of the tall back, i.e. the direction the
  slope rises toward), ``half`` and the ``shape`` Minecraft itself would give them (inner_/outer_ corners
  on hips and valleys, re-checked for neighbouring stairs too). Slabs get ``type``, logs/pillars get
  ``axis`` along the member. Other properties you write (waterlogged, trapdoor open=..., etc.) are kept.
* Overhangs: an int for every side, a two-item list for the two sides in the order the function names,
  or a dict per side, e.g. ``{"north": 2, "south": 1}``.
* ``pitch``: 1 = 45 degrees (one block up per block across); 2, 3 ... = steeper, with ``body`` full blocks
  stacked under each stair; 0.5 = half slope (one block up per two across) made of slabs alternating
  bottom/top (``half_pattern="slabs"``) or a stair then a top slab (``half_pattern="stair_slab"``).
* Everything is clipped silently to the design bounds.
"""

from __future__ import annotations

import random
from fractions import Fraction

from . import blocks
from .design import Design
from .details import OPP, SIDES, Shell, orient, parse_sides

Mix = str | dict[str, float] | None

STEP = {"north": (0, -1), "south": (0, 1), "west": (-1, 0), "east": (1, 0)}
CCW = {"north": "west", "west": "south", "south": "east", "east": "north"}
_AXIS = {"north": "z", "south": "z", "west": "x", "east": "x"}
# Which slope owns a hip-line cell where two adjacent slopes tie: a pinwheel, so every corner stair's
# front neighbour is the perpendicular row and Minecraft gives it an outer_* shape (also on 2x2 peaks).
_PIN = {frozenset(("north", "west")): "north", frozenset(("south", "west")): "west",
        frozenset(("south", "east")): "south", frozenset(("north", "east")): "east"}
_PILLAR_SUFFIX = ("_log", "_wood", "_stem", "_hyphae", "_pillar")
_PILLAR_NAMES = ("basalt", "polished_basalt", "hay_block", "bone_block", "deepslate", "muddy_mangrove_roots")


# ---------------------------------------------------------------- helpers

class _Pick:
    """A block or a weighted mix of blocks, resolved through the design's materials."""

    def __init__(self, d: Design, spec: Mix, rng: random.Random):
        self.rng = rng
        if isinstance(spec, dict):
            if not spec:
                raise ValueError("A block mix needs at least one block")
            self.keys = [d.resolve(k) for k in spec]
            self.weights = [float(w) for w in spec.values()]
            if any(w < 0 for w in self.weights) or sum(self.weights) <= 0:
                raise ValueError("Mix weights must be >= 0 and not all 0")
        else:
            self.keys = [d.resolve(spec)]
            self.weights = [1.0]

    def __call__(self) -> str:
        if len(self.keys) == 1:
            return self.keys[0]
        return self.rng.choices(self.keys, self.weights)[0]


def _picker(d: Design, spec: Mix, rng: random.Random) -> _Pick | None:
    return None if spec is None else _Pick(d, spec, rng)


def _state(block: str, facing: str | None = None, half: str = "bottom", axis: str | None = None,
           open_: bool | None = None) -> str:
    """Apply computed geometry states to an already resolved block string."""
    bid, props = blocks.parse(block)
    name = bid.split(":", 1)[1]
    if name.endswith("_stairs"):
        props.update(facing=facing or props.get("facing", "north"), half=half, shape="straight")
    elif name.endswith("_slab"):
        if props.get("type") != "double":
            props["type"] = half
    elif name.endswith("_trapdoor"):
        auto = {"facing": facing or "north", "half": half, "open": "true" if open_ else "false"}
        auto.update(props)
        props = auto
    elif axis and (name.endswith(_PILLAR_SUFFIX) or name in _PILLAR_NAMES):
        props["axis"] = axis
    return blocks.fmt(bid, props)


class _Placer:
    """Counts placements, clips to bounds and remembers touched cells for the stair-shape pass."""

    def __init__(self, d: Design):
        self.d = d
        self.n = 0
        self.touched: set[tuple[int, int, int]] = set()

    def put(self, x: int, y: int, z: int, block: str, only_air: bool = False) -> None:
        d = self.d
        if not d.in_bounds(x, y, z):
            return
        if only_air and not blocks.is_air(d.get(x, y, z)):
            return
        d.set(x, y, z, block)
        self.n += 1
        self.touched.add((x, y, z))

    def finish(self) -> int:
        fix_stair_shapes(self.d, self.touched)
        return self.n


def _stair_props(d: Design, x: int, y: int, z: int) -> dict | None:
    if not d.in_bounds(x, y, z):
        return None
    bid, props = blocks.parse(d.get(x, y, z))
    return props if bid.endswith("_stairs") else None


def _can_take(d: Design, x: int, y: int, z: int, me: dict, face: str) -> bool:
    dx, dz = STEP[face]
    o = _stair_props(d, x + dx, y, z + dz)
    return o is None or o.get("facing") != me.get("facing") or o.get("half") != me.get("half")


def stair_shape(d: Design, x: int, y: int, z: int) -> str | None:
    """The `shape` Minecraft gives the stairs at (x, y, z) from its neighbours (vanilla StairBlock rule:
    a stair in FRONT (facing side) turned 90 degrees makes an outer corner, one BEHIND makes an inner
    corner; left/right = whether that neighbour faces counter-clockwise of us). None if not stairs."""
    me = _stair_props(d, x, y, z)
    if me is None:
        return None
    f, h = me.get("facing", "north"), me.get("half", "bottom")
    dx, dz = STEP[f]
    front = _stair_props(d, x + dx, y, z + dz)
    if front is not None and front.get("half", "bottom") == h:
        ff = front.get("facing", "north")
        if _AXIS[ff] != _AXIS[f] and _can_take(d, x, y, z, me, OPP[ff]):
            return "outer_left" if ff == CCW[f] else "outer_right"
    back = _stair_props(d, x - dx, y, z - dz)
    if back is not None and back.get("half", "bottom") == h:
        bf = back.get("facing", "north")
        if _AXIS[bf] != _AXIS[f] and _can_take(d, x, y, z, me, bf):
            return "inner_left" if bf == CCW[f] else "inner_right"
    return "straight"


def fix_stair_shapes(d: Design, cells) -> int:
    """Recompute `shape` for stairs at the given cells and their four horizontal neighbours."""
    todo = set()
    for x, y, z in cells:
        todo.add((x, y, z))
        for dx, dz in STEP.values():
            todo.add((x + dx, y, z + dz))
    changed = 0
    for x, y, z in sorted(todo):
        shape = stair_shape(d, x, y, z)
        if shape is None:
            continue
        bid, props = blocks.parse(d.get(x, y, z))
        if props.get("shape") != shape:
            props["shape"] = shape
            d.set(x, y, z, blocks.fmt(bid, props))
            changed += 1
    return changed


def _overhangs(value, sides: tuple[str, ...]) -> dict[str, int]:
    out = dict.fromkeys(SIDES, 0)
    if value is None:
        return out
    if isinstance(value, dict):
        for k, v in value.items():
            if k not in sides:
                raise ValueError(f"Overhang side {k!r} not allowed here; use {', '.join(sides)}")
            out[k] = int(v)
    elif isinstance(value, (list, tuple)):
        if len(value) != len(sides):
            raise ValueError(f"Overhang list must have {len(sides)} items: {', '.join(sides)}")
        for k, v in zip(sides, value):
            out[k] = int(v)
    else:
        for k in sides:
            out[k] = int(value)
    if any(v < 0 for v in out.values()):
        raise ValueError("Overhangs must be >= 0")
    return out


def _pitch(p) -> Fraction:
    f = Fraction(str(p)) if not isinstance(p, Fraction) else p
    if f == Fraction(1, 2) or (f.denominator == 1 and f >= 1):
        return f
    raise ValueError("pitch must be 0.5 or a whole number >= 1")


# ---------------------------------------------------------------- core surface engine

def _surface(d: Design, pl: _Placer, rng: random.Random, x: int, y: int, z: int, width: int, length: int,
             slope_sides: tuple[str, ...], ov: dict[str, int], pitch, stairs: Mix, body: Mix, slab: Mix,
             half_pattern: str, ridge: Mix, ridge_axis: str, underside: Mix, fascia: Mix) -> dict:
    """Lay a roof surface whose height at each cell is set by its distance to the nearest sloping wall."""
    if width < 1 or length < 1:
        raise ValueError("width and length must be >= 1")
    p = _pitch(pitch)
    half_mode = p == Fraction(1, 2)
    if half_pattern not in ("slabs", "stair_slab"):
        raise ValueError("half_pattern must be 'slabs' or 'stair_slab'")
    st, bd, sl = _picker(d, stairs, rng), _picker(d, body, rng), _picker(d, slab, rng)
    rg, us, fa = _picker(d, ridge, rng), _picker(d, underside, rng), _picker(d, fascia, rng)
    if half_mode:
        if sl is None:
            raise ValueError("pitch 0.5 needs a `slab` block")
        if half_pattern == "stair_slab" and st is None:
            raise ValueError("half_pattern 'stair_slab' needs `stairs`")
    else:
        if st is None:
            raise ValueError("`stairs` is required")
        if p >= 2 and bd is None:
            raise ValueError("pitch >= 2 needs a `body` block (stacked under each stair)")
    ip = int(p) if not half_mode else 0
    x2, z2 = x + width - 1, z + length - 1
    ex0, ex1, ez0, ez1 = x - ov["west"], x2 + ov["east"], z - ov["north"], z2 + ov["south"]
    pairs = [(a, b) for a, b in (("north", "south"), ("west", "east")) if a in slope_sides and b in slope_sides]

    cells = []
    for cx in range(ex0, ex1 + 1):
        for cz in range(ez0, ez1 + 1):
            dist = {"north": cz - z, "south": z2 - cz, "west": cx - x, "east": x2 - cx}
            m = min(dist[s] for s in slope_sides)
            tied = [s for s in slope_sides if dist[s] == m]
            side = _PIN.get(frozenset(tied), tied[0])
            is_ridge = any(dist[a] == m and dist[b] == m for a, b in pairs)
            cells.append((cx, cz, m, side, is_ridge))
    if not half_mode and rg is None and any(c[4] for c in cells):
        raise ValueError("This span is odd, so the slopes meet on a centre line: pass `ridge` (e.g. a slab "
                         "or full block) for it, or make the span even")

    info: dict[tuple[int, int], dict] = {}
    for cx, cz, m, side, is_ridge in cells:
        face = OPP[side]
        elems: list[int] = []
        if half_mode:
            yy = y + m // 2
            kind_half = "bottom" if m % 2 == 0 else "top"
            if is_ridge and rg is not None:
                b = _state(rg(), face, kind_half, ridge_axis)
            elif half_pattern == "stair_slab" and m % 2 == 0:
                b = _state(st(), face, "bottom")
            else:
                b = _state(sl(), face, kind_half)
            pl.put(cx, yy, cz, b)
            elems.append(yy)
        else:
            top = y + ip * m
            if is_ridge:
                pl.put(cx, top, cz, _state(rg(), face, "bottom", ridge_axis))
                elems.append(top)
                if bd is not None:
                    for k in range(1, ip + 1):
                        pl.put(cx, top - k, cz, _state(bd(), face, "bottom", "y"))
                        elems.append(top - k)
            else:
                pl.put(cx, top, cz, _state(st(), face, "bottom"))
                elems.append(top)
                if ip >= 2 and m > -ov[side]:
                    for k in range(1, ip):
                        pl.put(cx, top - k, cz, _state(bd(), face, "bottom", "y"))
                        elems.append(top - k)
        info[(cx, cz)] = {"m": m, "side": side, "ridge": is_ridge, "top": max(elems), "bottom": min(elems)}

    has_ridge_line = any(v["ridge"] for v in info.values())
    if rg is not None and not has_ridge_line and pairs:
        mmax = max(v["m"] for v in info.values())
        for (cx, cz), v in sorted(info.items()):
            if v["m"] == mmax:
                pl.put(cx, v["top"] + 1, cz, _state(rg(), OPP[v["side"]], "bottom", ridge_axis))
                v["top"] += 1

    for (cx, cz), v in sorted(info.items()):
        if v["m"] >= 0:
            continue
        face = OPP[v["side"]]
        low = v["bottom"]
        if us is not None:
            low -= 1
            pl.put(cx, low, cz, _state(us(), face, "top"))
        if fa is not None and v["m"] == -ov[v["side"]]:
            pl.put(cx, low - 1, cz, _state(fa(), face, "top", "x" if v["side"] in ("north", "south") else "z", True))

    return {"info": info, "bounds": (ex0, ez0, ex1, ez1), "peak_y": max(v["top"] for v in info.values())}


def _rng(seed) -> random.Random:
    return random.Random(0 if seed is None else seed)


# ---------------------------------------------------------------- public roofs

def gable_roof(d: Design, x: int, y: int, z: int, width: int, length: int, stairs: Mix, axis: str = "x",
               pitch: float | int | str = 1, overhang_eave=0, overhang_gable=0, ridge: Mix = None,
               gable_fill: Mix = None, underside: Mix = None, barge: Mix = None, fascia: Mix = None,
               body: Mix = None, slab: Mix = None, half_pattern: str = "slabs", gable_ends="both",
               gable_inset: int = 0, seed: int | None = None) -> dict:
    """Two-sided gable roof over the wall footprint x..x+width-1, z..z+length-1.

    axis: direction the RIDGE runs. "x" -> slopes face north and south, gable ends on west/east walls;
      "z" -> slopes face west and east, gable ends on north/south walls.
    y: height of the stair row right above the eave walls; rows climb `pitch` per block toward the ridge.
    stairs: slope stairs (block or {block: weight} mix). Facing is set so the tall back points uphill.
    pitch: 1 (45 deg), 2/3/... (steeper; needs `body`, full blocks stacked under each stair), or 0.5
      (half slope; needs `slab`; half_pattern "slabs" = alternating bottom/top slabs, "stair_slab" =
      a stair then a top slab).
    overhang_eave: blocks the slopes run past the eave walls (int, [north/west side, south/east side] or
      {side: n}); each overhang row steps down by `pitch`.
    overhang_gable: blocks the roof runs past the gable-end walls (int, [start, end] or {side: n}).
    ridge: odd spans need it for the centre line (a slab/full block, placed at the peak, with `body`
      under it if given); on even spans it is an optional cap one block above the two top rows.
    gable_fill: fills the triangular gable wall(s) under the roof (only into air).
    gable_ends: which gable walls get `gable_fill`: "both" or side names ("west", "east,north", ...).
    gable_inset: move the gable fill planes this many blocks inward from the end walls.
    underside: soffit placed upside-down (half=top) under every overhanging eave row.
    barge: verge trim placed on top of the roof along both outer gable edges (stairs follow the slope).
    fascia: hung under the outermost eave row (trapdoors are opened flat against the outer face,
      slabs become top slabs, stairs upside-down).
    seed: seeds every weighted mix in this call.
    Returns {"blocks", "peak_y", "footprint": [x1, z1, x2, z2] including overhangs}.
    """
    if axis not in ("x", "z"):
        raise ValueError("axis must be 'x' or 'z' (the direction the ridge runs)")
    slope = ("north", "south") if axis == "x" else ("west", "east")
    ends = ("west", "east") if axis == "x" else ("north", "south")
    ov = _overhangs(overhang_eave, slope)
    ov.update({k: v for k, v in _overhangs(overhang_gable, ends).items() if k in ends})
    rng = _rng(seed)
    pl = _Placer(d)
    res = _surface(d, pl, rng, x, y, z, width, length, slope, ov, pitch, stairs, body, slab, half_pattern,
                   ridge, axis, underside, fascia)
    info = res["info"]
    ex0, ez0, ex1, ez1 = res["bounds"]
    span_axis = "z" if axis == "x" else "x"

    bb = _picker(d, barge, rng)
    if bb is not None:
        for (cx, cz), v in sorted(info.items()):
            edge = cx in (ex0, ex1) if axis == "x" else cz in (ez0, ez1)
            if edge:
                pl.put(cx, v["top"] + 1, cz, _state(bb(), OPP[v["side"]], "bottom", span_axis))

    gf = _picker(d, gable_fill, rng)
    if gf is not None:
        want = list(ends) if gable_ends in (None, "both", "all") else parse_sides(gable_ends)
        for e in want:
            if e not in ends:
                raise ValueError(f"gable_ends for axis {axis!r} are {ends[0]} and {ends[1]}")
        x2, z2 = x + width - 1, z + length - 1
        plane = {"west": x + gable_inset, "east": x2 - gable_inset,
                 "north": z + gable_inset, "south": z2 - gable_inset}
        for e in want:
            r = plane[e]
            for s in (range(z, z2 + 1) if axis == "x" else range(x, x2 + 1)):
                cx, cz = (r, s) if axis == "x" else (s, r)
                v = info.get((cx, cz))
                if v is None:
                    continue
                for yy in range(y, v["bottom"]):
                    pl.put(cx, yy, cz, _state(gf(), None, "bottom", "y"), only_air=True)

    return {"blocks": pl.finish(), "peak_y": res["peak_y"], "footprint": [ex0, ez0, ex1, ez1]}


def hip_roof(d: Design, x: int, y: int, z: int, width: int, length: int, stairs: Mix, overhang=0,
             pitch: float | int | str = 1, ridge: Mix = None, underside: Mix = None, fascia: Mix = None,
             body: Mix = None, slab: Mix = None, half_pattern: str = "slabs", seed: int | None = None) -> dict:
    """Four-sided hip roof over the wall footprint x..x+width-1, z..z+length-1: every side slopes up.

    y: height of the stair ring right above the walls. Each ring climbs `pitch` and steps one block in.
    stairs: slope stairs (block or weighted mix). Hip-line corners get the correct outer_left/outer_right
      shape automatically (and valleys inner_* if this roof meets other stairs).
    overhang: int, or {side: n} per side (north/south/west/east); overhang rings step down outward.
    pitch: 1, 2/3/... (needs `body`), or 0.5 (needs `slab`, see half_pattern: "slabs" | "stair_slab").
    ridge: needed when the shorter span is odd (it fills the centre ridge line); otherwise an optional
      cap one block above the topmost rows. Logs get axis along the long side.
    underside: upside-down soffit stairs under the overhang rings. fascia: hung under the outer ring.
    Returns {"blocks", "peak_y", "footprint"}.
    """
    rng = _rng(seed)
    pl = _Placer(d)
    ov = _overhangs(overhang, SIDES)
    res = _surface(d, pl, rng, x, y, z, width, length, ("north", "south", "west", "east"), ov, pitch, stairs,
                   body, slab, half_pattern, ridge, "x" if width >= length else "z", underside, fascia)
    return {"blocks": pl.finish(), "peak_y": res["peak_y"], "footprint": list(res["bounds"])}


def shed_roof(d: Design, x: int, y: int, z: int, width: int, length: int, stairs: Mix, rise_toward: str = "north",
              overhang=0, underside: Mix = None, pitch: float | int | str = 1, fascia: Mix = None,
              body: Mix = None, slab: Mix = None, half_pattern: str = "slabs", seed: int | None = None) -> dict:
    """Single-slope (lean-to) roof over the wall footprint, rising toward `rise_toward`.

    y: height of the lowest row, above the low wall (the wall opposite rise_toward). Rows climb `pitch`
      per block, so the high wall's row is at y + pitch*(span-1).
    stairs: block or weighted mix; facing = rise_toward.
    overhang: int or {side: n}. The low side's overhang steps down; side/high overhangs continue the slope.
    pitch: 1, 2/3/... (needs `body`) or 0.5 (needs `slab`). underside/fascia: as gable_roof (low eave).
    """
    if rise_toward not in SIDES:
        raise ValueError(f"rise_toward must be one of {', '.join(SIDES)}")
    rng = _rng(seed)
    pl = _Placer(d)
    ov = _overhangs(overhang, SIDES)
    res = _surface(d, pl, rng, x, y, z, width, length, (OPP[rise_toward],), ov, pitch, stairs, body, slab,
                   half_pattern, None, "x", underside, fascia)
    return {"blocks": pl.finish(), "peak_y": res["peak_y"], "footprint": list(res["bounds"])}


def eaves(d: Design, s: Shell, y: int, block: Mix, depth: int = 1, sides="all", corners: bool = True,
          underside: Mix = None, half: str = "bottom", seed: int | None = None) -> dict:
    """A skirt jutting `depth` blocks out from a shell's walls at height y (a pent roof / drip ledge).

    Row k (1 = against the wall) sits at y - (k - 1), so the skirt slopes down outward. Stairs face the
    wall (tall side inward); slabs get type = `half`. half="top" makes upside-down stairs instead.
    sides: "all", "north,east", or a list. corners: fill the outside corners where two chosen sides meet
    (stairs there get the outer_* shape). underside: upside-down stairs under every skirt row.
    """
    if depth < 1:
        raise ValueError("depth must be >= 1")
    if half not in ("bottom", "top"):
        raise ValueError("half must be 'bottom' or 'top'")
    rng = _rng(seed)
    pk, us = _Pick(d, block, rng), _picker(d, underside, rng)
    chosen = parse_sides(sides)
    pl = _Placer(d)
    cells: list[tuple[int, int, int, str]] = []
    for side in chosen:
        ox, oz = STEP[side]
        for cx, cz in s.wall_cells(side):
            for k in range(1, depth + 1):
                cells.append((cx + ox * k, cz + oz * k, k, side))
    if corners:
        for ns, we, sx, sz, ox, oz in (("north", "west", s.x, s.z, -1, -1), ("north", "east", s.x2, s.z, 1, -1),
                                       ("south", "west", s.x, s.z2, -1, 1), ("south", "east", s.x2, s.z2, 1, 1)):
            if ns in chosen and we in chosen:
                for a in range(1, depth + 1):
                    for b in range(1, depth + 1):
                        cells.append((sx + ox * a, sz + oz * b, max(a, b),
                                      ns if b > a else we if a > b else _PIN[frozenset((ns, we))]))
    for cx, cz, k, side in cells:
        yy = y - (k - 1)
        pl.put(cx, yy, cz, _state(pk(), OPP[side], half, "x" if side in ("north", "south") else "z"))
        if us is not None:
            pl.put(cx, yy - 1, cz, _state(us(), OPP[side], "top"))
    return {"blocks": pl.finish()}


def dormer(d: Design, x: int, y: int, z: int, side: str, width: int, height: int, wall: Mix, roof_stairs: Mix,
           window: str | None = None, depth: int | None = None, ridge: Mix = None, roof_overhang: int = 1,
           eave_overhang: int = 0, hollow: bool = True, window_width: int | None = None,
           window_height: int | None = None, window_y: int = 1, roof_underside: Mix = None,
           barge: Mix = None, seed: int | None = None) -> dict:
    """A small gabled dormer sticking out of a roof slope, facing `side` (the way its window looks).

    (x, y, z): the min corner of the dormer's FRONT wall (west end for north/south-facing dormers, north
      end for east/west-facing ones); y = bottom of the front wall. The dormer runs `depth` blocks back
      into the main roof (default height + width//2, enough to bury it in a 45 deg slope).
    width: front width including both cheek walls (odd widths need `ridge`). height: cheek/front wall height.
    wall: front wall, cheeks and front gable triangle (block or mix). roof_stairs: the dormer's own gable roof.
    window: fills an opening in the front wall (panes are connected automatically); window_width (default
      width-2, centred), window_height (default height-2, min 1), window_y (rows above y, default 1).
    hollow: clear the inside (cuts through the main roof so the dormer opens into the attic).
    roof_overhang: how far the dormer roof sticks out past its front wall. eave_overhang: past the cheeks.
    roof_underside / barge: passed to the dormer's gable_roof.
    """
    if side not in SIDES:
        raise ValueError(f"side must be one of {', '.join(SIDES)}")
    if width < 3 or height < 1:
        raise ValueError("width must be >= 3 and height >= 1")
    depth = depth if depth is not None else height + width // 2
    rng = _rng(seed)
    wp = _Pick(d, wall, rng)
    pl = _Placer(d)
    back = OPP[side]
    bx, bz = STEP[back]
    along = (1, 0) if side in ("north", "south") else (0, 1)

    def cell(i: int, k: int) -> tuple[int, int]:  # i along the front, k back into the roof
        return x + along[0] * i + bx * k, z + along[1] * i + bz * k

    roof_y = y + height
    if hollow:
        for k in range(1, depth):
            for i in range(1, width - 1):
                cx, cz = cell(i, k)
                top = roof_y + min(i, width - 1 - i)
                for yy in range(y, top):
                    if d.in_bounds(cx, yy, cz):
                        d.set(cx, yy, cz, blocks.AIR)
                        pl.touched.add((cx, yy, cz))
    for k in range(depth):
        for i in range(width):
            if k > 0 and 0 < i < width - 1:
                continue
            cx, cz = cell(i, k)
            for yy in range(y, roof_y):
                pl.put(cx, yy, cz, _state(wp(), None, "bottom", "y"))
    if window:
        ww = window_width if window_width is not None else width - 2
        wh = window_height if window_height is not None else max(1, height - 2)
        i0 = (width - ww) // 2
        wb = orient(d, window, side, "opening")
        for i in range(i0, i0 + ww):
            cx, cz = cell(i, 0)
            for yy in range(y + window_y, y + window_y + wh):
                pl.put(cx, yy, cz, wb)
    xs = [cell(i, k)[0] for i in (0, width - 1) for k in (0, depth - 1)]
    zs = [cell(i, k)[1] for i in (0, width - 1) for k in (0, depth - 1)]
    r = gable_roof(d, min(xs), roof_y, min(zs), max(xs) - min(xs) + 1, max(zs) - min(zs) + 1, roof_stairs,
                   axis=_AXIS[side], overhang_gable={side: roof_overhang}, overhang_eave=eave_overhang,
                   ridge=ridge, gable_fill=wall, gable_ends=side, underside=roof_underside, barge=barge,
                   seed=rng.randrange(1 << 30))
    n = pl.finish()
    return {"blocks": n + r["blocks"], "peak_y": r["peak_y"],
            "footprint": [min(xs), min(zs), max(xs), max(zs)]}
