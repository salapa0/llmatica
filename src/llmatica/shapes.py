"""Parametric generators. Each returns a short report and writes into a Design."""

from __future__ import annotations

import numpy as np

from . import blocks
from .design import Box, Design

KINDS = {
    "box": "Solid or hollow box. params: x,y,z,width,height,length,block, mode=solid|hollow|walls|outline",
    "cylinder": "Vertical cylinder/tower. params: x,z (centre), y (base), radius, height, block, hollow=false",
    "sphere": "Sphere or dome. params: x,y,z (centre), radius, block, hollow=false, dome=false (top half only)",
    "pyramid": "Stepped pyramid / hip roof. params: x,y,z (min corner), width, length, block, hollow=false",
    "gable_roof": "Stair gable roof along an axis. params: x,y,z (min corner of footprint), width, length, "
                  "stairs (e.g. minecraft:spruce_stairs), axis=x|z (ridge direction), fill_block (optional gable "
                  "infill), ridge_block (optional slab/full block for odd spans), overhang=0",
    "line": "Straight 3D line. params: x1,y1,z1,x2,y2,z2,block",
    "stairs": "Staircase going up. params: x,y,z (bottom step), steps, width=1, direction=north|south|east|west, "
              "stairs (stair block), support (optional block under each step)",
    "curved_stairs": "Stairs climbing round a circle. params: x,z (centre), y (bottom step), radius (inner edge), "
                     "start_deg (0 = east, 90 = south), sweep_deg (+ turns east->south, - the other way), rise "
                     "(steps up), width, stairs (stair block), landing (block for the flat landing after every 4 "
                     "rises), support (optional: fills the air under each tread down to the ground)",
    "arch": "Semicircular arch in a wall plane. params: x,y,z (bottom-left corner), span, thickness=1, axis=x|z, block",
}

_DIRS = {"north": (0, -1), "south": (0, 1), "east": (1, 0), "west": (-1, 0)}


def _req(p: dict, *keys: str) -> list:
    missing = [k for k in keys if k not in p]
    if missing:
        raise ValueError(f"missing params: {', '.join(missing)}")
    return [p[k] for k in keys]


def generate(d: Design, kind: str, p: dict) -> str:
    kind = kind.lower()
    if kind not in KINDS:
        raise ValueError(f"Unknown kind {kind!r}. Options: {', '.join(KINDS)}")
    return globals()[f"_gen_{kind}"](d, p)


def _gen_box(d: Design, p: dict) -> str:
    x, y, z, w, h, l, b = _req(p, "x", "y", "z", "width", "height", "length", "block")
    n = d.fill(Box(x, y, z, x + w - 1, y + h - 1, z + l - 1), b, p.get("mode", "solid"))
    return f"box: placed {n} blocks"


def _gen_cylinder(d: Design, p: dict) -> str:
    cx, cz, y, r, h, b = _req(p, "x", "z", "y", "radius", "height", "block")
    size = 2 * r + 1
    xs = np.arange(size)[:, None] - r
    zs = np.arange(size)[None, :] - r
    dist = np.sqrt(xs ** 2 + zs ** 2)
    disc = dist <= r + 0.5
    if p.get("hollow"):
        disc &= dist > r - 0.5
    mask = np.repeat(disc[:, None, :], h, axis=1)
    n = d.place_mask(mask, b, (cx - r, y, cz - r))
    return f"cylinder: placed {n} blocks"


def _gen_curved_stairs(d: Design, p: dict) -> str:
    from .paths import MAX_RUN

    cx, cz, y0, r, start, sweep, rise, width, stairs, landing = _req(
        p, "x", "z", "y", "radius", "start_deg", "sweep_deg", "rise", "width", "stairs", "landing")
    r, rise, width = int(r), int(rise), int(width)
    support = p.get("support")
    sign = 1.0 if sweep >= 0 else -1.0
    # treads in climbing order: a rise each, plus a flat landing before every MAX_RUN-th rise after the first
    ys, kinds = [], []
    for k in range(rise):
        if k and k % MAX_RUN == 0:
            ys.append(y0 + k - 1)
            kinds.append("landing")
        ys.append(y0 + k)
        kinds.append("stair")
    step = abs(float(sweep)) / len(ys)  # degrees per tread
    mean_r = r + width / 2
    if np.radians(step) * mean_r < 1.0:
        raise ValueError(f"sweep_deg {sweep} is too short for {len(ys)} treads at radius {r}: each tread would be "
                         f"under 1 block deep; give at least {np.degrees(len(ys) / mean_r):.0f} degrees")
    sid, _ = blocks.parse(d.resolve(stairs))

    def tread(dx: int, dz: int) -> int | None:
        """Tread index of a ring cell; -1 just before the start (the floor you climb from), None off the stairs."""
        if not (r - 0.5 <= float(np.hypot(dx, dz)) < r + width - 0.5):
            return None
        ang = (sign * (np.degrees(np.arctan2(dz, dx)) - start)) % 360.0
        if ang < abs(sweep):
            return min(int(ang // step), len(ys) - 1)
        if ang < abs(sweep) + step:
            return len(ys)  # just past the top: the floor you arrive on, level with the top tread
        return -1 if ang >= 360.0 - step else None

    def height(i: int) -> int:
        return y0 - 1 if i < 0 else ys[min(i, len(ys) - 1)]

    n = 0
    R = r + width
    for dx in range(-R, R + 1):
        for dz in range(-R, R + 1):
            i = tread(dx, dz)
            if i is None or not 0 <= i < len(ys):
                continue
            x, y, z = cx + dx, ys[i], cz + dz
            if not d.in_bounds(x, y, z):
                continue
            th = np.arctan2(dz, dx)
            tx, tz = -np.sin(th) * sign, np.cos(th) * sign  # the way the stairs climb here
            # a stair only on the riser edge: the tread one lower behind it, this tread or the next in front;
            # the rest of a deep wedge is a flat block, so no stair faces off the ring
            ups = [(-ox, -oz) for ox, oz in ((1, 0), (-1, 0), (0, 1), (0, -1))
                   if (j := tread(dx + ox, dz + oz)) is not None and height(j) == y - 1
                   and (k := tread(dx - ox, dz - oz)) is not None and k >= 0 and height(k) in (y, y + 1)]
            if kinds[i] == "stair" and ups:
                fx, fz = max(ups, key=lambda f: f[0] * tx + f[1] * tz)
                facing = {(1, 0): "east", (-1, 0): "west", (0, 1): "south", (0, -1): "north"}[(fx, fz)]
                d.set(x, y, z, blocks.fmt(sid, {"facing": facing, "half": "bottom", "shape": "straight"}))
            else:
                d.set(x, y, z, landing)
            n += 1
            if support:
                yy = y - 1
                while yy >= 0 and d.get(x, yy, z) == blocks.AIR:
                    d.set(x, yy, z, support)
                    n += 1
                    yy -= 1
    return f"curved_stairs: placed {n} blocks ({rise} rises, {kinds.count('landing')} landings)"


def _gen_sphere(d: Design, p: dict) -> str:
    cx, cy, cz, r, b = _req(p, "x", "y", "z", "radius", "block")
    size = 2 * r + 1
    g = np.arange(size) - r
    dist = np.sqrt(g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2)
    mask = dist <= r + 0.5
    if p.get("hollow"):
        mask &= dist > r - 0.5
    oy = cy - r
    if p.get("dome"):
        mask = mask[:, r:, :]
        oy = cy
    n = d.place_mask(mask, b, (cx - r, oy, cz - r))
    return f"sphere: placed {n} blocks"


def _gen_pyramid(d: Design, p: dict) -> str:
    x, y, z, w, l, b = _req(p, "x", "y", "z", "width", "length", "block")
    n = 0
    level = 0
    while w - 2 * level > 0 and l - 2 * level > 0:
        box = Box(x + level, y + level, z + level, x + w - 1 - level, y + level, z + l - 1 - level)
        if not d.in_bounds(box.x2, box.y2, box.z2):
            break
        n += d.fill(box, b, "walls" if p.get("hollow") else "solid")
        level += 1
    return f"pyramid: {level} levels, {n} blocks"


def _gen_gable_roof(d: Design, p: dict) -> str:
    x, y, z, w, l, stairs = _req(p, "x", "y", "z", "width", "length", "stairs")
    axis = p.get("axis", "x")
    over = int(p.get("overhang", 0))
    fill_block = p.get("fill_block")
    ridge = p.get("ridge_block")
    sid, _ = blocks.parse(d.resolve(stairs))
    # span = the direction the roof slopes across; run = ridge direction
    span = l if axis == "x" else w
    run_lo, run_hi = (x - over, x + w - 1 + over) if axis == "x" else (z - over, z + l - 1 + over)
    s0 = (z if axis == "x" else x) - over
    total = span + 2 * over
    half = total // 2
    n = 0
    for i in range(half):
        yy = y + i
        a, bb = s0 + i, s0 + total - 1 - i  # the two sloped columns
        if axis == "x":
            fa, fb = "south", "north"  # step rises toward the ridge
            for r in range(run_lo, run_hi + 1):
                for zz, f in ((a, fa), (bb, fb)):
                    if d.in_bounds(r, yy, zz):
                        d.set(r, yy, zz, blocks.fmt(sid, {"facing": f, "half": "bottom", "shape": "straight"}))
                        n += 1
        else:
            fa, fb = "east", "west"
            for r in range(run_lo, run_hi + 1):
                for xx, f in ((a, fa), (bb, fb)):
                    if d.in_bounds(xx, yy, r):
                        d.set(xx, yy, r, blocks.fmt(sid, {"facing": f, "half": "bottom", "shape": "straight"}))
                        n += 1
        if fill_block:
            # gable-end infill between the two slopes, on both end walls (not the overhang)
            ends = (x, x + w - 1) if axis == "x" else (z, z + l - 1)
            for e in ends:
                for s in range(a + 1, bb):
                    px, pz = (e, s) if axis == "x" else (s, e)
                    if d.in_bounds(px, yy, pz) and d.get(px, yy, pz) == blocks.AIR:
                        d.set(px, yy, pz, fill_block)
                        n += 1
    if total % 2 == 1:
        yy = y + half
        mid = s0 + half
        rb = ridge or _guess_slab(sid)
        for r in range(run_lo, run_hi + 1):
            px, pz = (r, mid) if axis == "x" else (mid, r)
            if d.in_bounds(px, yy, pz):
                d.set(px, yy, pz, rb)
                n += 1
    return f"gable_roof: {half} rows each side, {n} blocks (stairs face the ridge)"


def _guess_slab(stairs_id: str) -> str:
    """Matching slab for a stairs id (oak_stairs -> oak_slab, stone_brick_stairs -> stone_brick_slab)."""
    return blocks.fmt(stairs_id.replace("_stairs", "_slab"), {"type": "bottom"})


def _gen_line(d: Design, p: dict) -> str:
    x1, y1, z1, x2, y2, z2, b = _req(p, "x1", "y1", "z1", "x2", "y2", "z2", "block")
    steps = max(abs(x2 - x1), abs(y2 - y1), abs(z2 - z1))
    n = 0
    seen = set()
    for i in range(steps + 1):
        t = i / steps if steps else 0
        pt = (round(x1 + (x2 - x1) * t), round(y1 + (y2 - y1) * t), round(z1 + (z2 - z1) * t))
        if pt not in seen and d.in_bounds(*pt):
            seen.add(pt)
            d.set(*pt, b)
            n += 1
    return f"line: {n} blocks"


def _gen_stairs(d: Design, p: dict) -> str:
    x, y, z, steps, stairs = _req(p, "x", "y", "z", "steps", "stairs")
    width = int(p.get("width", 1))
    direction = p.get("direction", "north")
    if direction not in _DIRS:
        raise ValueError("direction must be north, south, east or west")
    dx, dz = _DIRS[direction]
    sid, _ = blocks.parse(d.resolve(stairs))
    support = p.get("support")
    n = 0
    for i in range(steps):
        for j in range(width):
            px = x + dx * i + (j if dz else 0)
            pz = z + dz * i + (j if dx else 0)
            py = y + i
            if d.in_bounds(px, py, pz):
                d.set(px, py, pz, blocks.fmt(sid, {"facing": direction, "half": "bottom", "shape": "straight"}))
                n += 1
            if support:
                for sy in range(y, py):
                    if d.in_bounds(px, sy, pz):
                        d.set(px, sy, pz, support)
                        n += 1
    return f"stairs: {steps} steps going {direction}, {n} blocks"


def _gen_arch(d: Design, p: dict) -> str:
    x, y, z, span, b = _req(p, "x", "y", "z", "span", "block")
    thick = int(p.get("thickness", 1))
    axis = p.get("axis", "x")
    r = span / 2
    n = 0
    for i in range(span):
        u = i + 0.5 - r
        top = int(round(np.sqrt(max(r * r - u * u, 0))))
        for t in range(thick):
            for h in range(top, int(np.ceil(r)) + 1):
                px, pz = (x + i, z + t) if axis == "x" else (x + t, z + i)
                if d.in_bounds(px, y + h, pz):
                    d.set(px, y + h, pz, b)
                    n += 1
    return f"arch: {n} blocks (opening below the curve is left as air)"
