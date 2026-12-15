"""Texture and weathering passes: repaint existing blocks with caller-chosen mixes.

Nothing here knows any style. Every call says which blocks to target, what to mix in and with what
weights; the same seed always gives the same result. All blocks go through ``Design.resolve`` /
``Design.index_of``, so ``@materials`` work for targets, palettes, ``on`` and ``near``.

Directions: x = east, y = up, z = south (so north = -z, west = -x, down = -y).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import blocks
from .design import Box, Design

SIDES: dict[str, tuple[int, int, int]] = {
    "east": (1, 0, 0), "west": (-1, 0, 0), "up": (0, 1, 0),
    "down": (0, -1, 0), "south": (0, 0, 1), "north": (0, 0, -1),
}
OPPOSITE = {"east": "west", "west": "east", "up": "down", "down": "up", "south": "north", "north": "south"}
MODES = ("random", "noise", "gradient", "edge")


# ---------------------------------------------------------------- helpers

def _box(d: Design, box: Box | None) -> Box:
    if box is None:
        w, h, l = d.size
        return Box(0, 0, 0, w - 1, h - 1, l - 1)
    d.check_box(box)
    return box


def _as_list(v: str | list[str] | None, what: str) -> list[str]:
    if v is None:
        raise ValueError(f"{what} is required (a block id/state or a list of them)")
    out = [v] if isinstance(v, str) else list(v)
    if not out:
        raise ValueError(f"{what} must not be empty")
    return out


def _match_indices(d: Design, specs: list[str]) -> list[int]:
    """Palette indices matching any spec. A spec without [props] matches every state (like replace)."""
    out: set[int] = set()
    for spec in specs:
        s = d.resolve(spec)
        exact = "[" in s
        for i, b in enumerate(d.palette):
            if (b == s) if exact else (blocks.base_id(b) == blocks.base_id(s)):
                out.add(i)
    return sorted(out)


def _palette(d: Design, palette: dict[str, float]) -> tuple[list[str], np.ndarray]:
    if not palette:
        raise ValueError("palette must map at least one block to a weight, e.g. {'mossy_cobblestone': 1}")
    names = [d.resolve(k) for k in palette]
    w = np.array([float(v) for v in palette.values()], dtype=np.float64)
    if (w < 0).any() or not np.isfinite(w).all() or w.sum() <= 0:
        raise ValueError("palette weights must be finite, >= 0 and not all zero")
    return names, w / w.sum()


def _air_lut(d: Design) -> np.ndarray:
    return np.array([blocks.is_air(b) for b in d.palette], dtype=bool)


def _padded(d: Design, box: Box, pad: int, values: np.ndarray, outside: bool) -> np.ndarray:
    """values (a per-palette-index bool LUT) mapped over the box grown by pad; cells outside the design
    get ``outside``."""
    sx, sy, sz = box.size
    out = np.full((sx + 2 * pad, sy + 2 * pad, sz + 2 * pad), outside, dtype=bool)
    w, h, l = d.size
    lo = (box.x1 - pad, box.y1 - pad, box.z1 - pad)
    a0 = [max(0, v) for v in lo]
    a1 = [min(n, v + s + 2 * pad) for n, v, s in zip((w, h, l), lo, (sx, sy, sz))]
    src = d.data[a0[0]:a1[0], a0[1]:a1[1], a0[2]:a1[2]]
    out[a0[0] - lo[0]:a1[0] - lo[0], a0[1] - lo[1]:a1[1] - lo[1], a0[2] - lo[2]:a1[2] - lo[2]] = values[src]
    return out


def _neighbour(arr: np.ndarray, side: str, pad: int = 1) -> np.ndarray:
    """From a pad-1+ array, the value of each inner cell's neighbour on ``side``."""
    dx, dy, dz = SIDES[side]
    sx, sy, sz = (n - 2 * pad for n in arr.shape)
    return arr[pad + dx:pad + dx + sx, pad + dy:pad + dy + sy, pad + dz:pad + dz + sz]


def _check_sides(sides: list[str] | str | None) -> list[str]:
    if sides is None:
        return list(SIDES)
    sides = [sides] if isinstance(sides, str) else list(sides)
    bad = [s for s in sides if s not in SIDES]
    if bad:
        raise ValueError(f"Unknown side(s) {bad}; use {list(SIDES)}")
    return sides


def _exposed(d: Design, box: Box, sides: list[str]) -> np.ndarray:
    air = _padded(d, box, 1, _air_lut(d), outside=True)
    m = np.zeros(box.size, dtype=bool)
    for s in sides:
        m |= _neighbour(air, s)
    return m


def _air_faces(d: Design, box: Box) -> np.ndarray:
    air = _padded(d, box, 1, _air_lut(d), outside=True)
    return sum(_neighbour(air, s).astype(np.int8) for s in SIDES)


def _distance(source: np.ndarray, steps: int, pad: int) -> np.ndarray:
    """6-connected step distance (0 on source, steps+1 if farther) cropped back by pad."""
    dist = np.where(source, 0, steps + 1).astype(np.int32)
    reached = source.copy()
    for k in range(1, steps + 1):
        grown = reached.copy()
        grown[1:] |= reached[:-1]
        grown[:-1] |= reached[1:]
        grown[:, 1:] |= reached[:, :-1]
        grown[:, :-1] |= reached[:, 1:]
        grown[:, :, 1:] |= reached[:, :, :-1]
        grown[:, :, :-1] |= reached[:, :, 1:]
        dist[grown & ~reached] = k
        reached = grown
    if pad:
        dist = dist[pad:-pad, pad:-pad, pad:-pad]
    return dist


def _hash01(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, seed: int) -> np.ndarray:
    with np.errstate(over="ignore"):
        h = (ix.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
             ^ iy.astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F)
             ^ iz.astype(np.uint64) * np.uint64(0x165667B19E3779F9)
             ^ np.uint64((seed * 0x27D4EB2F165667C5) & 0xFFFFFFFFFFFFFFFF))
        h ^= h >> np.uint64(33)
        h *= np.uint64(0xFF51AFD7ED558CCD)
        h ^= h >> np.uint64(33)
        h *= np.uint64(0xC4CEB9FE1A85EC53)
        h ^= h >> np.uint64(33)
    return (h >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def _value_noise(x: np.ndarray, y: np.ndarray, z: np.ndarray, scale: float, seed: int,
                 octaves: int = 3) -> np.ndarray:
    """Smooth 3D value noise (fractal), sampled at integer cell coordinates. Feature size ~ scale."""
    total = np.zeros(x.shape, dtype=np.float64)
    amp, freq = 1.0, 1.0 / max(float(scale), 1e-6)
    for o in range(octaves):
        px, py, pz = x * freq + 17.3 * o, y * freq + 5.1 * o, z * freq + 31.7 * o
        ix, iy, iz = np.floor(px), np.floor(py), np.floor(pz)
        fx, fy, fz = px - ix, py - iy, pz - iz
        ux, uy, uz = (f * f * (3 - 2 * f) for f in (fx, fy, fz))
        ix, iy, iz = (v.astype(np.int64) + (1 << 20) for v in (ix, iy, iz))
        acc = np.zeros(x.shape, dtype=np.float64)
        for cx in (0, 1):
            wx = ux if cx else 1 - ux
            for cy in (0, 1):
                wy = uy if cy else 1 - uy
                for cz in (0, 1):
                    wz = uz if cz else 1 - uz
                    acc += wx * wy * wz * _hash01(ix + cx, iy + cy, iz + cz, seed * 31 + o)
        total += amp * acc
        amp *= 0.5
        freq *= 2.0
    return total


def _to_uniform(v: np.ndarray) -> np.ndarray:
    """Rank-transform so the values are evenly spread in (0, 1) (keeps proportions exact)."""
    n = v.size
    if n == 0:
        return v
    r = np.empty(n, dtype=np.float64)
    r[np.argsort(v, kind="stable")] = (np.arange(n) + 0.5) / n
    return r


def _carry(target: str, entry: str, keep_states: bool | str) -> str | None:
    """What a target cell becomes for a palette entry; None = skip (shape would change)."""
    tid, tprops = blocks.parse(target)
    eid, eprops = blocks.parse(entry)
    if eprops or keep_states is False:
        return entry
    if eid == tid:
        return target  # listing the target itself keeps the cell as it is
    if not tprops:
        return entry
    if keep_states == "always":
        return blocks.fmt(eid, tprops)
    if tid.rsplit("_", 1)[-1] == eid.rsplit("_", 1)[-1]:
        return blocks.fmt(eid, tprops)
    return None


def _weighted_choice(u: np.ndarray, w: np.ndarray) -> np.ndarray:
    cum = np.cumsum(w)
    cum[-1] = 1.0 + 1e-12
    return np.searchsorted(cum, u, side="right").clip(0, len(w) - 1)


def _ramp_choice(t: np.ndarray, w: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Per-cell weights interpolated from entry 0 (t=0) to entry k-1 (t=1), scaled by w."""
    k = len(w)
    if k == 1:
        return np.zeros(t.shape, dtype=np.int64)
    pos = np.linspace(0.0, 1.0, k)
    tri = np.clip(1.0 - np.abs(t[:, None] - pos[None, :]) * (k - 1), 0.0, 1.0) * w[None, :]
    tri += 1e-12 * w[None, :]  # never a zero row
    cum = np.cumsum(tri, axis=1)
    cum /= cum[:, -1:]
    return (cum < u[:, None]).sum(axis=1).clip(0, k - 1)


def _mix(d: Design, box: Box | None, targets, palette, seed: int, mode: str, scale: float, axis: str,
         keep_states: bool | str, faces_only: bool, sides, chance: float = 1.0,
         prob: np.ndarray | None = None, salt: int = 0, dry_run: bool = False) -> dict:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if not 0.0 <= float(chance) <= 1.0:
        raise ValueError("chance must be between 0 and 1")
    box = _box(d, box)
    tgt = _match_indices(d, _as_list(targets, "targets"))
    names, w = _palette(d, palette)
    sub = d.data[box.slices]
    mask = np.isin(sub, tgt) if tgt else np.zeros(sub.shape, dtype=bool)
    if faces_only or sides is not None:
        mask &= _exposed(d, box, _check_sides(sides))
    xs, ys, zs = np.nonzero(mask)
    matched = int(xs.size)
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, salt])
    gx, gy, gz = xs + box.x1, ys + box.y1, zs + box.z1

    # which matched cells take part (chance, optionally scaled by a per-cell probability field)
    p = np.full(matched, float(chance))
    if prob is not None:
        p = p * prob[xs, ys, zs]
    if mode == "noise":
        u_sel = _to_uniform(_value_noise(gx, gy, gz, scale, seed * 7 + 1 + salt))
    else:
        u_sel = rng.random(matched)
    sel = u_sel < p
    xs, ys, zs, gx, gy, gz = (a[sel] for a in (xs, ys, zs, gx, gy, gz))
    n = int(xs.size)

    # pick a palette entry per cell
    if mode == "random":
        choice = _weighted_choice(rng.random(n), w)
    elif mode == "noise":
        choice = _weighted_choice(_to_uniform(_value_noise(gx, gy, gz, scale, seed)), w)
    elif mode == "gradient":
        ax = axis.lstrip("-+")
        if ax not in ("x", "y", "z"):
            raise ValueError("axis must be x, y or z (prefix '-' to reverse)")
        c = {"x": gx, "y": gy, "z": gz}[ax].astype(np.float64)
        t = (c - c.min()) / max(c.max() - c.min(), 1.0) if n else c
        if axis.startswith("-"):
            t = 1.0 - t
        choice = _ramp_choice(t, w, rng.random(n))
    else:  # edge
        faces = _air_faces(d, box)[xs, ys, zs].astype(np.float64)
        choice = _ramp_choice(np.minimum(faces, 3.0) / 3.0, w, rng.random(n))

    # resolve (old block, entry) -> new block string, vectorised through a small table
    old = sub[xs, ys, zs]
    uniq, inv = np.unique(old, return_inverse=True)
    results: list[str] = []
    rid: dict[str, int] = {}
    table = np.full((len(uniq), len(names)), -1, dtype=np.int64)
    for i, o in enumerate(uniq):
        for j, e in enumerate(names):
            r = _carry(d.palette[int(o)], e, keep_states)
            if r is not None:
                table[i, j] = rid.setdefault(r, len(rid))
                if table[i, j] == len(results):
                    results.append(r)
    new_local = table[inv.reshape(-1), choice] if n else np.zeros(0, dtype=np.int64)
    skipped = new_local < 0
    ok = ~skipped
    gidx = np.array([d.palette.index(r) if r in d.palette else -2 for r in results], dtype=np.int64)
    new_global = np.where(ok, gidx[np.maximum(new_local, 0)] if len(results) else -1, -1)
    changed = ok & (new_global != old.astype(np.int64))

    placed: dict[str, int] = {}
    if changed.any():
        ids, cnt = np.unique(new_local[changed], return_counts=True)
        placed = {results[int(i)]: int(c) for i, c in sorted(zip(ids, cnt), key=lambda kv: -kv[1])}
    picked = np.bincount(choice, minlength=len(names)) if n else np.zeros(len(names), dtype=np.int64)
    if not dry_run and changed.any():
        real = np.array([d.index_of(r) for r in results], dtype=np.uint32)
        sub[xs[changed], ys[changed], zs[changed]] = real[new_local[changed]]
    return {
        "matched": matched,
        "selected": n,
        "changed": int(changed.sum()),
        "kept": int((ok & ~changed).sum()),
        "skipped": int(skipped.sum()),
        "placed": placed,
        "fractions": {e: (round(float(c) / n, 4) if n else 0.0) for e, c in zip(names, picked)},
        "dry_run": dry_run,
    }


# ---------------------------------------------------------------- public API

def mix(d: Design, box: Box | None, targets: str | list[str], palette: dict[str, float], seed: int = 0,
        mode: str = "random", scale: float = 4.0, axis: str = "y", keep_states: bool | str = True,
        faces_only: bool = False, sides: list[str] | None = None, chance: float = 1.0,
        dry_run: bool = False) -> dict:
    """Repaint existing blocks with a weighted mix that you choose (texture, wear, colour variation).

    Nothing is built in: you pick which blocks to repaint, what goes in, the weights and the seed.
    The same seed always gives the same result; change the seed for a different arrangement.

    targets: block id(s)/state(s) to repaint. An id without [properties] matches every state of that
        block (``"stone_brick_stairs"`` hits all stairs facings); with properties it matches exactly.
        ``@materials`` work.
    palette: ``{block: weight}``. Weights are relative. Listing a target itself keeps some cells as they
        are, e.g. ``{"stone_bricks": 6, "mossy_stone_bricks": 2, "cracked_stone_bricks": 1}``.
    mode:
        random   - every cell picks independently by weight.
        noise    - smooth clustered patches; ``scale`` is the patch size in blocks. Proportions still
                   follow the weights (cells are ranked by a 3D noise field and binned).
        gradient - weights fade along ``axis`` (x|y|z, prefix '-' to reverse) from the FIRST palette
                   entry at the low end to the LAST at the high end (measured over the matched cells),
                   e.g. ``{"mossy_cobblestone": 1, "cobblestone": 1}`` = moss at the bottom.
        edge     - like gradient but driven by air exposure: interior/flat cells favour the first entry,
                   edges and corners (2-3 air faces) the last.
    keep_states: True carries properties (facing, half, shape, axis, type, waterlogged...) from the old
        block when the new block has the same shape suffix (``..._stairs`` -> ``..._stairs``,
        ``..._log`` -> ``..._log``). If the target has properties and the new block's suffix differs
        (e.g. stairs -> ``mossy_stone_bricks``) the cell is left alone and counted in "skipped", so full
        blocks never replace stairs/slabs. ``"always"`` carries properties regardless of suffix (e.g.
        ``oak_log`` -> ``oak_wood``); False places palette entries literally. A palette entry with its own
        [properties] is always placed exactly as written.
    faces_only / sides: only cells touching air; ``sides`` (north/south/east/west/up/down) limits
        which neighbouring air counts (giving sides implies faces_only).
    chance: fraction (0..1) of matched cells that take part at all; the rest stay untouched.
    dry_run: compute and report without changing the design.
    box: region to work in (None = whole design).

    Returns counts: matched, selected, changed, kept, skipped, placed {block: n}, fractions
    {palette entry: share of selected cells that picked it}.
    """
    return _mix(d, box, targets, palette, seed, mode, scale, axis, keep_states, faces_only, sides,
                chance=chance, dry_run=dry_run)


def preview_mix_stats(d: Design, box: Box | None, targets: str | list[str], palette: dict[str, float],
                      **kwargs: Any) -> dict:
    """Same arguments as ``mix`` but changes nothing: returns what fractions and counts would result."""
    kwargs["dry_run"] = True
    return mix(d, box, targets, palette, **kwargs)


_RULE_KEYS = {"targets", "palette", "mode", "chance", "near", "falloff", "scale", "axis", "keep_states",
              "faces_only", "sides", "seed"}


def _near_factor(d: Design, box: Box, near: str | list[str], falloff: int) -> np.ndarray:
    if falloff < 1:
        raise ValueError("falloff must be >= 1 (blocks)")
    sx, sy, sz = box.size
    if near in ("ground", "top"):
        y = np.arange(sy, dtype=np.float64)
        dist = (y + 1) if near == "ground" else (sy - y)
        f = np.clip((falloff + 1 - dist) / falloff, 0.0, 1.0)
        return np.broadcast_to(f[None, :, None], (sx, sy, sz))
    if near == "air":
        src = _padded(d, box, falloff, _air_lut(d), outside=True)
    else:
        idx = _match_indices(d, _as_list(near, "near"))
        lut = np.zeros(len(d.palette), dtype=bool)
        lut[idx] = True
        src = _padded(d, box, falloff, lut, outside=False)
    dist = _distance(src, falloff, falloff).astype(np.float64)
    return np.clip((falloff + 1 - dist) / falloff, 0.0, 1.0)


def weather(d: Design, box: Box | None, rules: list[dict[str, Any]], seed: int = 0) -> dict:
    """Apply several mix rules in order (each sees the result of the previous ones).

    There are no default rules; you describe every one. Each rule is a dict:
        targets, palette          - as in ``mix`` (required).
        mode                      - random | noise | gradient | edge (default random).
        chance                    - 0..1 fraction of matched cells affected (default 1).
        near, falloff             - optional proximity: the chance is scaled from full strength at the
                                    source down to 0 at ``falloff`` blocks away (default falloff 4).
                                    near = "ground" (bottom of the box), "top" (top of the box),
                                    "air" (any air, incl. outside the design), or any block id/state/
                                    @material or list of them (e.g. "water", ["water", "@pond"]).
        scale, axis, keep_states, faces_only, sides - as in ``mix``.
        seed                      - optional per-rule seed; otherwise derived from ``seed`` + rule index.
    Example: ``[{"targets": ["stone_bricks"], "palette": {"mossy_stone_bricks": 1}, "mode": "noise",
    "chance": 0.6, "near": "ground", "falloff": 3}, {"targets": ["stone_bricks"], "palette":
    {"cracked_stone_bricks": 1}, "chance": 0.1}]``

    Returns {"rules": [per-rule mix counts], "changed": total}.
    """
    if not isinstance(rules, list) or not rules:
        raise ValueError("rules must be a non-empty list of rule dicts")
    box = _box(d, box)
    out = []
    for i, rule in enumerate(rules):
        unknown = set(rule) - _RULE_KEYS
        if unknown:
            raise ValueError(f"Rule {i}: unknown key(s) {sorted(unknown)}; allowed {sorted(_RULE_KEYS)}")
        prob = None
        if rule.get("near") is not None:
            prob = _near_factor(d, box, rule["near"], int(rule.get("falloff", 4)))
        rseed = int(rule.get("seed", seed))
        r = _mix(d, box, rule.get("targets"), rule.get("palette"), rseed, rule.get("mode", "random"),
                 float(rule.get("scale", 4.0)), rule.get("axis", "y"), rule.get("keep_states", True),
                 bool(rule.get("faces_only", False)), rule.get("sides"), chance=float(rule.get("chance", 1.0)),
                 prob=prob, salt=0 if "seed" in rule else i + 1)
        out.append(r)
    return {"rules": out, "changed": int(sum(r["changed"] for r in out))}


_MULTIFACE = {"vine", "glow_lichen", "sculk_vein", "resin_clump"}


def _attach_props(block_id: str, side: str, attach: str) -> dict[str, str]:
    """Properties that make a block hang on its support. side = where it sits relative to the support."""
    name = block_id.split(":", 1)[1]
    horizontal = side in ("north", "south", "east", "west")
    if attach == "none":
        return {}
    if attach == "multiface" or (attach == "auto" and name in _MULTIFACE):
        return {OPPOSITE[side]: "true"}
    if attach == "hanging" or (attach == "auto" and name.endswith("lantern")):
        return {"hanging": "true" if side == "down" else "false"}
    if attach == "face" or (attach == "auto" and (name.endswith("_button") or name == "lever")):
        if side == "up":
            return {"face": "floor", "facing": "north"}
        if side == "down":
            return {"face": "ceiling", "facing": "north"}
        return {"face": "wall", "facing": side}
    if attach == "facing":
        return {"facing": side}
    if attach == "auto":
        if name in ("end_rod", "lightning_rod") or "amethyst_cluster" in name or name.endswith("amethyst_bud"):
            return {"facing": side}
        if horizontal and (name in ("ladder", "tripwire_hook") or "wall_" in name):
            return {"facing": side}
        return {}
    raise ValueError("attach must be auto, none, multiface, facing, face or hanging")


def scatter(d: Design, box: Box | None, block: str, on: str | list[str], chance: float, seed: int = 0,
            side: str = "up", attach: str = "auto") -> dict:
    """Place ``block`` into air cells next to ``on`` blocks (vines, moss carpet, buttons, lanterns...).

    block: what to place. If it has explicit [properties] it is placed exactly as written.
    on: block id(s)/state(s)/@materials it must touch (id without [props] matches all states).
    side: where the new block sits relative to its support: "up" = on top, "down" = underneath
        (hanging), north/south/east/west = against that face of the support.
    chance: 0..1 fraction of eligible air cells that get a block. Deterministic per seed.
    attach: how to orient it when ``block`` has no properties of its own:
        auto      - vine/glow_lichen/sculk_vein/resin_clump get <support side>=true; *_button/lever get
                    face+facing; *lantern gets hanging; ladder, wall_* blocks, end_rod, lightning_rod,
                    amethyst buds/clusters get facing=side; anything else gets no properties.
        multiface | facing | face | hanging - force that rule; none - add nothing.
    box: where new blocks may go (None = whole design); supports may be just outside it.

    Returns {"placed", "eligible", "block"}.
    """
    if side not in SIDES:
        raise ValueError(f"side must be one of {list(SIDES)}")
    if not 0.0 <= float(chance) <= 1.0:
        raise ValueError("chance must be between 0 and 1")
    box = _box(d, box)
    bid, props = blocks.parse(d.resolve(block))
    if not props:
        props = _attach_props(bid, side, attach)
    final = blocks.fmt(bid, props)
    lut = np.zeros(len(d.palette), dtype=bool)
    lut[_match_indices(d, _as_list(on, "on"))] = True
    support = _padded(d, box, 1, lut, outside=False)
    air = _air_lut(d)[d.data[box.slices]]
    eligible = air & _neighbour(support, OPPOSITE[side])
    xs, ys, zs = np.nonzero(eligible)
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 0x5CA7])
    pick = rng.random(xs.size) < float(chance)
    if pick.any():
        d.data[box.slices][xs[pick], ys[pick], zs[pick]] = d.index_of(final)
    return {"placed": int(pick.sum()), "eligible": int(xs.size), "block": final}
