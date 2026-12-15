"""Style lint: the styling checklist as soft warnings (docs/research/look-and-feel.md).

Only exterior faces count: a face of the build whose neighbour is air and that looks out past every other
built block along that axis, so interior walls and courtyards facing a wall are left alone.
"""

from __future__ import annotations

import numpy as np

from . import blocks
from .design import Design

FLAT_RUN = 6       # a run of more than 5 faces in one plane with no depth change
FLAT_ROWS = 3      # ... on at least this many rows
MIN_PLANES = 3     # frame, wall, recessed windows
MONOTONE = 0.85    # one block covering more than this share of a façade
MONOTONE_FACES = 60
_DIRS = {"east": (0, 1), "west": (0, -1), "south": (2, 1), "north": (2, -1)}


def _beyond(built: np.ndarray, axis: int, sgn: int) -> np.ndarray:
    """True where some built block lies strictly further along (axis, sgn)."""
    a = np.flip(built, axis) if sgn > 0 else built
    acc = np.logical_or.accumulate(a, axis=axis)
    acc = np.flip(acc, axis) if sgn > 0 else acc
    out = np.zeros_like(built)
    src = [slice(None)] * 3
    dst = [slice(None)] * 3
    if sgn > 0:
        src[axis], dst[axis] = slice(1, None), slice(None, -1)
    else:
        src[axis], dst[axis] = slice(None, -1), slice(1, None)
    out[tuple(dst)] = acc[tuple(src)]
    return out


def _faces(built: np.ndarray, air: np.ndarray, axis: int, sgn: int) -> np.ndarray:
    """Built cells whose neighbour along (axis, sgn) is air with nothing built beyond it."""
    shift = [slice(None)] * 3
    own = [slice(None)] * 3
    if sgn > 0:
        shift[axis], own[axis] = slice(1, None), slice(None, -1)
    else:
        shift[axis], own[axis] = slice(None, -1), slice(1, None)
    open_ = np.zeros_like(built)
    open_[tuple(own)] = air[tuple(shift)] & ~_beyond(built, axis, sgn)[tuple(shift)]
    edge = [slice(None)] * 3
    edge[axis] = slice(-1, None) if sgn > 0 else slice(0, 1)
    open_[tuple(edge)] = True  # the design's edge looks out
    return built & open_


def _max_runs(plane: np.ndarray) -> np.ndarray:
    """Longest run of True down axis 0, per column of a 2D mask (vectorised: façades can be 1000 long)."""
    c = np.cumsum(plane, axis=0, dtype=np.int32)
    last_gap = np.maximum.accumulate(np.where(plane, 0, c), axis=0)
    return (c - last_gap).max(axis=0) if len(plane) else np.zeros(plane.shape[1:], np.int32)


def check(d: Design, opaque: np.ndarray) -> list[dict]:
    from .lint import _issue

    built = d.changed_mask() & (d.data != 0)
    if not built.any():
        return []
    air = d.data == 0
    names = [blocks.base_id(b).split(":")[-1] for b in d.palette]
    clear_t = np.array([("glass" in n or "pane" in n) for n in names])
    wall = built & opaque
    shown = built & ~clear_t[d.data]
    out = []
    per_dir = {}
    for side, (axis, sgn) in _DIRS.items():
        f_wall = _faces(wall, air, axis, sgn)
        f_shown = _faces(shown, air, axis, sgn)
        per_dir[side] = f_wall
        along = 0 if axis == 2 else 2
        # flat walls, plane by plane
        for p in np.unique(np.argwhere(f_wall)[:, axis]):
            plane = np.take(f_wall, p, axis=axis)  # (x or z, y, other) -> 2D (along, y)
            plane2d = plane if along == 0 else plane.T  # rows: along, cols: y
            rows = int((_max_runs(plane2d) >= FLAT_RUN).sum())
            if rows >= FLAT_ROWS:
                cells = np.argwhere(np.take(f_wall, [p], axis=axis))
                mid = cells[len(cells) // 2].copy()
                mid[axis] = p
                out.append(_issue(d, "flat_wall", f"the {side} wall at {'xz'[axis // 2]}={p} has runs of more than "
                                  f"{FLAT_RUN - 1} blocks with no depth change on {rows} rows: add pillars, a "
                                  "frame, recessed windows or a ledge", *(int(v) for v in mid)))
        # one block covering the whole façade
        cells = np.argwhere(f_shown)
        if len(cells) >= MONOTONE_FACES:
            ids, counts = np.unique(d.data[f_shown], return_counts=True)
            top = int(np.argmax(counts))
            share = counts[top] / counts.sum()
            if share > MONOTONE:
                x, y, z = (int(v) for v in np.median(cells, axis=0))
                out.append(_issue(d, "monotone", f"{share:.0%} of the {side} façade is {names[int(ids[top])]}: mix in "
                                  "a base course, frame or trim block (similar colour, different texture)", x, y, z))
    # few depth planes on the main façade
    main = max(per_dir, key=lambda s: int(per_dir[s].sum()))
    f = per_dir[main]
    axis = _DIRS[main][0]
    coords = np.argwhere(f)[:, axis]
    if len(coords) >= 40:
        vals, counts = np.unique(coords, return_counts=True)
        planes = int((counts >= max(4, 0.05 * len(coords))).sum())
        if planes < MIN_PLANES:
            x, y, z = (int(v) for v in np.median(np.argwhere(f), axis=0))
            out.append(_issue(d, "few_planes", f"the {main} façade has {planes} depth plane(s): layer at least "
                              f"{MIN_PLANES} (frame, wall, recessed windows) so it throws shadows", x, y, z))
    out += _no_centre(d, built, air, names)
    return out


def _no_centre(d: Design, built: np.ndarray, air: np.ndarray, names: list[str]) -> list[dict]:
    from .lint import _issue

    door_t = np.array([n.endswith("_door") for n in names])
    doors = built & door_t[d.data]
    if not doors.any():
        return []
    pts = np.argwhere(built)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    # doors that look out past the whole build (not into a room), worked out once per direction
    out_doors = {side: _faces(built, air, axis, sgn) & doors for side, (axis, sgn) in _DIRS.items()}
    for x, y, z in np.argwhere(doors):
        if "upper" in d.palette[d.data[x, y, z]]:
            continue
        for side, (axis, sgn) in _DIRS.items():
            if not out_doors[side][x, y, z]:
                continue
            across = 0 if axis == 2 else 2
            width = int(hi[across] - lo[across] + 1)
            n = [x, y, z]
            twin = False
            for k in (-1, 1):
                m = list(n)
                m[across] += k
                if 0 <= m[across] < d.data.shape[across] and doors[tuple(m)]:
                    twin = True
            if width % 2 == 0 and not twin:
                return [_issue(d, "no_centre", f"the {side} façade is {width} wide (even) with a single door: an odd "
                               "width gives it a real centre line", int(x), int(y), int(z), severity="info")]
    return []
