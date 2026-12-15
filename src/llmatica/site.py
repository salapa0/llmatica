"""Read site features, not just height: pits, cliffs, overhangs, caves, water and flat shelves.

Works on the site layer only (the build never counts). Columns are (x, z); y is the top ground block.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from . import terrain
from .design import Design

PIT_DEPTH = 2  # a closed hollow at least this deep below its spill rim
CLIFF_DROP = 3  # a step to a 4-neighbour at least this high
FLAT_MIN = 9  # equal-height columns needed to count as a flat area
OVERHANG_DEPTH = 3  # covered air reaching at most this far in from open air; deeper is a cave
POCKET_MIN = 4  # ignore covered air pockets smaller than this
MAX_FLATS = 8

_N4 = ((1, 0), (-1, 0), (0, 1), (0, -1))
_N8 = _N4 + ((1, 1), (1, -1), (-1, 1), (-1, -1))
_DIR = {(1, 0): "e", (-1, 0): "w", (0, 1): "s", (0, -1): "n"}


def _runs(mask: np.ndarray, steps):
    """Runs of True along the last axis, joined by `steps` (symmetric offset sets) with union-find.
    Returns (lead coords per run, starts, ends, component root per run); runs are in raster order."""
    shape = mask.shape
    L = shape[-1]
    lead = shape[:-1]
    flat = np.zeros((int(np.prod(lead)), L + 2), np.int8)
    flat[:, 1:-1] = mask.reshape(-1, L)
    d = np.diff(flat, axis=1)
    line_s, start = np.nonzero(d == 1)
    _, end = np.nonzero(d == -1)  # both in (line, position) order, so they pair up
    tol: dict[tuple, int] = {}  # neighbour-line offset -> how far runs may be shifted and still touch
    for st in steps:
        o = tuple(st[:-1])
        if any(o):
            tol[o] = max(tol.get(o, 0), abs(st[-1]))
    parent = list(range(len(start)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    lines = np.array(np.unravel_index(line_s, lead)).T if len(start) else np.zeros((0, len(lead)), int)
    by_line: dict[int, list[int]] = {}
    for i, ln in enumerate(line_s.tolist()):
        by_line.setdefault(ln, []).append(i)
    starts, ends = start.tolist(), end.tolist()
    for o, t in tol.items():
        for ln, runs in by_line.items():
            pos = [int(v) + dv for v, dv in zip(lines[runs[0]], o)]
            if not all(0 <= v < m for v, m in zip(pos, lead)):
                continue
            other = by_line.get(int(np.ravel_multi_index(pos, lead)))
            if not other:
                continue
            j = 0
            for i in runs:  # both lists sorted by start: sweep for overlaps widened by t
                while j < len(other) and ends[other[j]] + t <= starts[i]:
                    j += 1
                k = j
                while k < len(other) and starts[other[k]] < ends[i] + t:
                    ri, rk = find(i), find(other[k])
                    if ri != rk:
                        parent[max(ri, rk)] = min(ri, rk)
                    k += 1
    roots = [find(i) for i in range(len(starts))]
    return lines, starts, ends, roots


def _components(mask: np.ndarray, steps) -> list[list[tuple]]:
    """Connected cells of a boolean array (2D or 3D), connectivity given as offset tuples (symmetric sets).
    Components come in raster order of their first cell, cells within one in raster order, so comp[0] is
    its first cell. Works on runs along the last axis, so a 1000x1000 plot is a few thousand runs."""
    lines, starts, ends, roots = _runs(mask, steps)
    groups: dict[int, list[int]] = {}
    for i, r in enumerate(roots):  # run index order == raster order
        groups.setdefault(r, []).append(i)
    out = []
    for runs in sorted(groups.values(), key=lambda g: g[0]):
        comp = []
        for i in runs:
            head = tuple(int(v) for v in lines[i])
            comp.extend(head + (z,) for z in range(starts[i], ends[i]))
        out.append(comp)
    return out


def _label(mask: np.ndarray, steps) -> np.ndarray:
    """Component id per cell (0 = not in mask; ids are run roots + 1, not consecutive)."""
    lines, starts, ends, roots = _runs(mask, steps)
    out = np.zeros(mask.shape, np.int64)
    flat = out.reshape(-1, mask.shape[-1])
    if not starts:
        return out
    row = np.ravel_multi_index(lines.T, mask.shape[:-1]) if mask.ndim > 1 else np.zeros(len(starts), int)
    lens = np.array(ends) - np.array(starts)
    rr = np.repeat(row, lens)
    cc = np.repeat(np.array(starts) - np.cumsum(lens) + lens, lens) + np.arange(int(lens.sum()))
    flat[rr, cc] = np.repeat(np.array(roots) + 1, lens)
    return out


def _spill_levels(hm: np.ndarray) -> np.ndarray:
    """The level water would fill each column to before spilling off the capture edge (what a
    priority-flood gives): the lowest height L at which the column joins an outlet through columns no
    higher than L. Outlets: the outer ring and columns without ground (-1). One labelling per distinct
    height instead of a heap push per column."""
    w, l = hm.shape
    outlet = hm < 0
    outlet[0, :] = outlet[-1, :] = outlet[:, 0] = outlet[:, -1] = True
    filled = np.full(hm.shape, -2, np.int64)  # -2: not reached yet
    for lvl in np.unique(hm):
        reach = hm <= lvl
        lab = _label(reach, _N4)
        wet_ids = np.unique(lab[reach & outlet])
        joined = np.isin(lab, wet_ids[wet_ids > 0]) & (filled == -2)
        filled[joined] = lvl
    filled[outlet] = hm[outlet]
    return filled


def _bbox(cells) -> list[int]:
    a = np.asarray(cells)
    return [int(a[:, 0].min()), int(a[:, -1].min()), int(a[:, 0].max()), int(a[:, -1].max())]


def _centre(cols) -> list[float]:
    a = np.asarray(cols, dtype=np.float64)
    return [round(float(a[:, 0].mean()), 1), round(float(a[:, 1].mean()), 1)]


def _any_at(mask2: np.ndarray, cells) -> bool:
    a = np.asarray(cells)
    return bool(mask2[a[:, 0], a[:, -1]].any())


def features(d: Design) -> dict:
    """Labelled site features with cells, bbox [x1, z1, x2, z2] and heights; "_cols" keys hold the exact
    columns for rendering (drop them before sending JSON, see public()). Pits come first, then
    cliffs, caves, overhangs, water and the largest flat areas."""
    s = terrain.site_of(d)
    hm, m = terrain.heightmap(d)
    w, h, l = s.size
    valid = hm >= 0
    above = np.arange(h)[None, :, None] > hm[:, None, :]
    wet = (m["fluid"] & above).any(axis=1)
    feats: list[dict] = []

    # pits: closed hollows that would hold water at least PIT_DEPTH deep
    spill = _spill_levels(hm)
    pit_mask = valid & (spill - hm >= PIT_DEPTH)
    pit_cells = np.zeros_like(pit_mask)
    for comp in _components(pit_mask, _N4):
        if pit_cells[comp[0]]:
            continue  # another deep spot of a basin already listed
        rim = int(spill[comp[0]])
        # the whole hollow below the rim (shallower edges included) is one pit
        basin = [c for c in _components(valid & (spill == rim) & (hm < rim), _N4) if comp[0] in c][0]
        for c in basin:
            pit_cells[c] = True
        floor = min(int(hm[c]) for c in basin)
        feats.append({"kind": "pit", "cells": len(basin), "bbox": _bbox(basin), "centre": _centre(basin),
                      "floor_y": floor, "rim_y": rim, "depth": rim - floor, "_cols": basin})

    # cliffs: steps of CLIFF_DROP+ down to a neighbour, marked on the top edge; a step into a pit that
    # tops out at the pit's rim is just the pit wall, one that rises above the rim is a cliff
    drop = np.zeros(hm.shape, np.int64)
    faces: dict[tuple, list[str]] = {}
    hm64 = hm.astype(np.int64)
    for (dx, dz), name in _DIR.items():  # per side, in _DIR order like the old per-column loop
        def nb(a, fill):  # nb(a)[x, z] = a[x + dx, z + dz]
            out = np.full_like(a, fill)
            out[max(-dx, 0):w - max(dx, 0), max(-dz, 0):l - max(dz, 0)] = \
                a[max(dx, 0):w - max(-dx, 0), max(dz, 0):l - max(-dz, 0)]
            return out
        step = hm64 - nb(hm64, 0)
        hit = valid & nb(valid, False) & ~(nb(pit_cells, False) & (hm64 <= nb(spill, 0))) & (step >= CLIFF_DROP)
        drop = np.where(hit, np.maximum(drop, step), drop)
        for x, z in zip(*np.nonzero(hit)):
            faces.setdefault((int(x), int(z)), []).append(name)
    cliff_top = drop > 0
    for comp in _components(cliff_top, _N8):
        dirs = [f for c in comp for f in faces[c]]
        counts = {k: dirs.count(k) for k in "nesw" if k in dirs}
        main = [k for k, v in sorted(counts.items(), key=lambda kv: -kv[1]) if v >= 0.25 * len(dirs)]
        feats.append({"kind": "cliff", "cells": len(comp), "bbox": _bbox(comp), "centre": _centre(comp),
                      "top_y": max(int(hm[c]) for c in comp), "height": max(int(drop[c]) for c in comp),
                      "faces": ",".join(main), "_cols": comp})

    # overhangs and caves: air under a column's top ground, measured inward from open air
    ground = m["ground"]
    ys = np.arange(h)[None, :, None]
    pocket = ~ground & ~m["fluid"] & (ys < hm[:, None, :])
    open_air = ~ground & ~m["fluid"] & (ys > hm[:, None, :])
    covered = {"cave": [], "overhang": []}
    for comp in _components(pocket, tuple(t for t in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
                                                       (0, 0, 1), (0, 0, -1)))):
        if len(comp) < POCKET_MIN:
            continue
        cset = set(comp)
        dist: dict[tuple, int] = {}
        q: deque = deque()
        for c in comp:
            for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1), (0, 1, 0)):
                n = (c[0] + dx, c[1] + dy, c[2] + dz)
                if 0 <= n[0] < w and 0 <= n[1] < h and 0 <= n[2] < l and open_air[n]:
                    dist[c] = 0
                    q.append(c)
                    break
        # 0-1 BFS: climbing inside the pocket is free, so depth = how far in from the opening, not how tall
        while q:
            c = q.popleft()
            for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                n = (c[0] + dx, c[1] + dy, c[2] + dz)
                nd = dist[c] + (dy == 0)
                if n in cset and nd < dist.get(n, 1 << 30):
                    dist[n] = nd
                    (q.appendleft if dy else q.append)(n)
        cols = sorted({(c[0], c[2]) for c in comp})
        depth = max(dist.values()) + 1 if dist else None
        kind = "overhang" if depth is not None and depth <= OVERHANG_DEPTH else "cave"
        f = {"kind": kind, "cells": len(comp), "bbox": _bbox(cols), "centre": _centre(cols),
             "y_range": [min(c[1] for c in comp), max(c[1] for c in comp)], "depth": depth, "_cols": cols}
        if depth is None:
            f["sealed"] = True  # no opening in the capture: dig in or ignore
        else:
            mouth = [c for c, v in dist.items() if v == 0]
            f["mouth"] = {"centre": _centre([(c[0], c[2]) for c in mouth]),
                          "y_range": [min(c[1] for c in mouth), max(c[1] for c in mouth)]}
        if any(c[0] in (0, w - 1) or c[2] in (0, l - 1) for c in comp):
            f["touches_edge"] = True  # carries on outside the capture
        covered[kind].append(f)
    feats += covered["cave"] + covered["overhang"]

    for comp in _components(wet, _N4):
        feats.append({"kind": "water", "cells": len(comp), "bbox": _bbox(comp), "centre": _centre(comp),
                      "_cols": comp})

    # flat areas: equal-height dry columns; shelves sit beside a cliff, courtyards inside a pit
    near_cliff = cliff_top.copy()
    for dx, dz in _N4:
        near_cliff |= np.roll(cliff_top, (dx, dz), axis=(0, 1)) & _inside_shift(hm.shape, dx, dz)
    flats = []
    dry = valid & ~wet
    for y in np.unique(hm[dry]):
        for comp in _components(dry & (hm == y), _N4):
            if len(comp) >= FLAT_MIN:
                flats.append({"kind": "flat", "cells": len(comp), "bbox": _bbox(comp), "centre": _centre(comp),
                              "y": int(y), "beside_cliff": _any_at(near_cliff, comp),
                              "in_pit": _any_at(pit_cells, comp)})
    flats.sort(key=lambda f: -f["cells"])
    feats += flats[:MAX_FLATS]

    for i, f in enumerate(feats):
        f["id"] = _letter(i)
    counts: dict[str, int] = {}
    for f in feats:
        counts[f["kind"]] = counts.get(f["kind"], 0) + 1
    out = {"features": feats, "counts": counts,
           "legend": "bbox = [x1, z1, x2, z2]; pit depth = rim_y - floor_y (rim = where water would spill); "
                     "cliff height = biggest step down, faces = side it drops toward; overhang/cave depth = blocks "
                     "in from open air, mouth = where it opens, touches_edge = continues past the capture; "
                     "flat y = ground top, beside_cliff = a shelf, in_pit = a sunken floor"}
    if len(flats) > MAX_FLATS:
        out["flats_not_listed"] = len(flats) - MAX_FLATS
    return out


def _inside_shift(shape, dx: int, dz: int) -> np.ndarray:
    """Mask that drops cells np.roll wrapped around the edge."""
    ok = np.ones(shape, bool)
    if dx > 0:
        ok[:dx, :] = False
    elif dx < 0:
        ok[dx:, :] = False
    if dz > 0:
        ok[:, :dz] = False
    elif dz < 0:
        ok[:, dz:] = False
    return ok


def _letter(i: int) -> str:
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


_TINT = {"pit": (150, 70, 210), "cliff": (240, 130, 30), "overhang": (240, 215, 60), "cave": (25, 25, 45)}


def render_features_png(d: Design, info: dict | None = None, scale: int | None = None) -> bytes:
    """Heightmap with features tinted and lettered: purple pits, orange cliff edges, yellow overhangs,
    dark caves, blue water; flat areas keep the heightmap colour and get a letter."""
    from PIL import ImageDraw

    from .render import _caption, _grid_image, _scale_for, _to_png

    info = info or features(d)
    hm, rgb, present, lo, hi = terrain.height_rgb(d)
    order = ("cave", "overhang", "pit", "cliff")  # cliff edges last so they stay readable on top
    for f in sorted(info["features"], key=lambda f: order.index(f["kind"]) if f["kind"] in order else -1):
        tint = _TINT.get(f["kind"])
        if tint is None or f.get("sealed"):
            continue  # sealed pockets are underground: letter only
        for c in f["_cols"]:
            rgb[c] = rgb[c] * 0.35 + np.array(tint) * 0.65
    sc = _scale_for(*hm.shape, scale)
    img = _grid_image(rgb, present, sc)
    dr = ImageDraw.Draw(img)
    placed: list[tuple[float, float]] = []
    for f in info["features"]:
        cx, cz = f["centre"]
        px, pz = (cx + 0.5) * sc, (cz + 0.5) * sc
        step = -12 if pz > img.height / 2 else 12  # nudge away from the nearer edge
        while any(abs(px - qx) < 14 and abs(pz - qz) < 12 for qx, qz in placed):
            pz += step
        placed.append((px, pz))
        for ox, oz in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            dr.text((px - 3 + ox, pz - 5 + oz), f["id"], fill=(0, 0, 0))
        dr.text((px - 3, pz - 5), f["id"], fill=(255, 255, 255))
    return _to_png(_caption(img, f"{d.name} site features y{lo}..{hi}  purple=pit orange=cliff edge "
                                 "yellow=overhang dark=cave (open) blue=water letters=features list"))



def public(info: dict) -> dict:
    """The features dict without the private per-column lists."""
    return {**info, "features": [{k: v for k, v in f.items() if not k.startswith("_")} for f in info["features"]]}
