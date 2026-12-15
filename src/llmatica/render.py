"""Flat-colour PNG renders Claude can look at: top, side elevations, isometric, slices, diffs."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import blocks
from .design import Design

BG = (24, 26, 31)
GRID = (48, 52, 60)
MAX_PX = 1024

VIEWS = ("iso", "top", "north", "south", "east", "west", "slice")


def _palette_rgb(d: Design) -> np.ndarray:
    override = getattr(d, "_rgb", None)
    if override is not None:
        return override
    return np.array([blocks.colour(b) for b in d.palette], dtype=np.float32)


def _see_through(d: Design) -> np.ndarray:
    override = getattr(d, "_see", None)
    if override is not None:
        return override
    return np.array([blocks.is_see_through(b) for b in d.palette])


def with_terrain_dimmed(d: Design, strength: float = 0.55) -> Design:
    """A render-only copy where untouched site blocks are greyed out so the build stands out."""
    if d.terrain is None:
        return d
    n = len(d.palette)
    base = _palette_rgb(d)
    grey = base.mean(axis=1, keepdims=True)
    dim = (base * (1 - strength) + grey * strength) * 0.75
    data = d.data.astype(np.uint32).copy()
    same = (~d.changed_mask()) & (data != 0)
    data[same] += n
    v = Design(name=d.name, data=data, palette=d.palette + d.palette)
    v._rgb = np.concatenate([base, dim])  # type: ignore[attr-defined]
    see = _see_through(d)
    v._see = np.concatenate([see, see])  # type: ignore[attr-defined]
    return v


def _to_png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _scale_for(cells_w: int, cells_h: int, scale: int | None) -> int:
    if scale:
        return max(1, int(scale))
    return max(2, min(24, MAX_PX // max(cells_w, cells_h, 1)))


def _grid_image(rgb: np.ndarray, present: np.ndarray, scale: int, grid: bool = True) -> Image.Image:
    """rgb: (cols, rows, 3) in image orientation; present: (cols, rows) bool."""
    cols, rows = present.shape
    arr = np.empty((rows, cols, 3), dtype=np.uint8)
    arr[:] = BG
    vis = np.transpose(present)
    arr[vis] = np.clip(np.transpose(rgb, (1, 0, 2))[vis], 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, "RGB").resize((cols * scale, rows * scale), Image.NEAREST)
    if grid and scale >= 6:
        dr = ImageDraw.Draw(img)
        for c in range(cols + 1):
            dr.line([(c * scale, 0), (c * scale, rows * scale)], fill=GRID)
        for r in range(rows + 1):
            dr.line([(0, r * scale), (cols * scale, r * scale)], fill=GRID)
    return img


def _caption(img: Image.Image, text: str) -> Image.Image:
    font = ImageFont.load_default()
    pad = 16
    out = Image.new("RGB", (max(img.width, 8 * len(text) + 8), img.height + pad), BG)
    out.paste(img, (0, pad))
    ImageDraw.Draw(out).text((4, 2), text, fill=(220, 220, 220), font=font)
    return out


def _project(d: Design, axis: int, reverse: bool) -> tuple[np.ndarray, np.ndarray]:
    """First non-air block seen along an axis. Returns (palette index, depth from viewer)."""
    data = d.data
    if reverse:
        data = np.flip(data, axis=axis)
    solid = data != 0
    present = solid.any(axis=axis)
    first = np.argmax(solid, axis=axis)
    idx = np.take_along_axis(data, np.expand_dims(first, axis), axis=axis).squeeze(axis)
    return np.where(present, idx, 0), np.where(present, first, -1)


def render_top(d: Design, scale: int | None = None) -> bytes:
    """Looking down. Image up = north (-z), right = east (+x). Higher blocks are brighter."""
    w, h, l = d.size
    idx, depth = _project(d, axis=1, reverse=True)  # (w, l)
    rgb = _palette_rgb(d)[idx]
    shade = 0.55 + 0.45 * (1 - depth / max(h - 1, 1))
    rgb = rgb * shade[..., None]
    img = _grid_image(rgb, depth >= 0, _scale_for(w, l, scale))
    return _to_png(_caption(img, f"{d.name} top  N^  E>  {w}x{l}"))


def render_side(d: Design, view: str, scale: int | None = None) -> bytes:
    """Elevation from a compass side, e.g. 'south' = standing south looking north."""
    w, h, l = d.size
    # (projection axis, look from the high side?, swap to (horizontal, y), reverse horizontal)
    setup = {
        "south": (2, True, False, False),   # looking -z; left->right = +x
        "north": (2, False, False, True),   # looking +z; left->right = -x
        "east": (0, True, True, True),      # looking -x; left->right = -z
        "west": (0, False, True, False),    # looking +x; left->right = +z
    }
    if view not in setup:
        raise ValueError(view)
    axis, from_high, swap, flip_cols = setup[view]
    cols, dep = _project(d, axis=axis, reverse=from_high)
    if swap:
        cols, dep = np.transpose(cols), np.transpose(dep)
    # cols/dep are (horizontal, y). Flip y so up is up in the image.
    if flip_cols:
        cols, dep = cols[::-1], dep[::-1]
    cols, dep = cols[:, ::-1], dep[:, ::-1]
    span = d.size[2] if view in ("south", "north") else d.size[0]
    rgb = _palette_rgb(d)[cols] * (0.55 + 0.45 * (1 - dep / max(span - 1, 1)))[..., None]
    img = _grid_image(rgb, dep >= 0, _scale_for(cols.shape[0], h, scale))
    return _to_png(_caption(img, f"{d.name} from {view}  {cols.shape[0]}x{h}"))


def render_slice(d: Design, y: int, scale: int | None = None) -> bytes:
    w, h, l = d.size
    if not 0 <= y < h:
        raise ValueError(f"y must be in 0..{h-1}")
    sl = d.data[:, y, :]
    below = d.data[:, y - 1, :] if y > 0 else np.zeros_like(sl)
    pal = _palette_rgb(d)
    rgb = np.where((sl != 0)[..., None], pal[sl], pal[below] * 0.3 + np.array(BG) * 0.7)
    present = (sl != 0) | (below != 0)
    img = _grid_image(rgb, present, _scale_for(w, l, scale))
    return _to_png(_caption(img, f"{d.name} layer y={y}  N^  E>  (dim = block below)"))


def render_iso(d: Design, scale: int | None = None, corner: str = "se") -> bytes:
    """Isometric voxel view from above a corner (se, sw, ne, nw)."""
    data = d.data
    # Rotate so the requested corner becomes the south-east viewpoint.
    rot = {"se": 0, "ne": 1, "nw": 2, "sw": 3}.get(corner)
    if rot is None:
        raise ValueError("corner must be se, sw, ne or nw")
    data = np.rot90(data, k=rot, axes=(0, 2))
    W, H, L = data.shape
    pal = _palette_rgb(d)
    see = _see_through(d)
    t = _scale_for(W + L, (W + L) // 2 + H, scale // 2 if scale else None)
    t = max(2, min(t, 16))
    hw, hh = t, t // 2  # half-width, half-height of a tile top

    occ = data != 0
    opaque = occ & ~see[data]

    def exposed(axis: int) -> np.ndarray:
        nb = np.zeros_like(opaque)
        sl_src = [slice(None)] * 3
        sl_dst = [slice(None)] * 3
        sl_src[axis] = slice(1, None)
        sl_dst[axis] = slice(None, -1)
        nb[tuple(sl_dst)] = opaque[tuple(sl_src)]
        return occ & ~nb

    top_e, east_e, south_e = exposed(1), exposed(0), exposed(2)
    vis = top_e | east_e | south_e
    pts = np.argwhere(vis)
    if len(pts) == 0:
        img = Image.new("RGB", (200, 60), BG)
        return _to_png(_caption(img, f"{d.name} iso ({corner}): empty"))
    order = np.argsort(pts[:, 0] + pts[:, 1] + pts[:, 2], kind="stable")
    pts = pts[order]
    width_px = (W + L) * hw + 4
    height_px = (W + L) * hh + H * t + 4
    ox = L * hw + 2
    oy = H * t + 2
    img = Image.new("RGB", (width_px, height_px), BG)
    dr = ImageDraw.Draw(img)
    for x, y, z in pts:
        x, y, z = int(x), int(y), int(z)
        base = pal[data[x, y, z]]
        cx = ox + (x - z) * hw
        cy = oy + (x + z) * hh - y * t
        top = [(cx, cy), (cx + hw, cy + hh), (cx, cy + 2 * hh), (cx - hw, cy + hh)]
        if top_e[x, y, z]:
            dr.polygon(top, fill=tuple(int(c) for c in base))
        if south_e[x, y, z]:
            left = [(cx - hw, cy + hh), (cx, cy + 2 * hh), (cx, cy + 2 * hh + t), (cx - hw, cy + hh + t)]
            dr.polygon(left, fill=tuple(int(c * 0.78) for c in base))
        if east_e[x, y, z]:
            right = [(cx, cy + 2 * hh), (cx + hw, cy + hh), (cx + hw, cy + hh + t), (cx, cy + 2 * hh + t)]
            dr.polygon(right, fill=tuple(int(c * 0.6) for c in base))
    return _to_png(_caption(img, f"{d.name} iso from {corner.upper()} corner  {d.size[0]}x{d.size[1]}x{d.size[2]}"))


def render_diff(before: Design, after: Design, masks: tuple, scale: int | None = None) -> bytes:
    """Top view of 'after' with changed columns tinted: green added, red removed, yellow swapped."""
    added, removed, swapped = masks
    w, h, l = added.shape
    base = Design(after.name, np.zeros((w, h, l), dtype=np.uint32), list(after.palette))
    base.data[: after.size[0], : after.size[1], : after.size[2]] = after.data
    idx, depth = _project(base, axis=1, reverse=True)
    rgb = _palette_rgb(base)[idx] * 0.5
    present = depth >= 0
    for m, col in ((swapped, (240, 200, 40)), (removed, (230, 60, 60)), (added, (60, 220, 90))):
        col_mask = m.any(axis=1)
        rgb[col_mask] = col
        present = present | col_mask
    img = _grid_image(rgb, present, _scale_for(w, l, scale))
    return _to_png(_caption(img, "diff top: green=added red=removed yellow=changed"))


def render(d: Design, view: str = "iso", y: int | None = None, scale: int | None = None, corner: str = "se",
           highlight_build: bool = True, cut_above: int | None = None, focus: bool | None = None,
           margin: int = 6) -> bytes:
    """highlight_build greys out untouched terrain. cut_above hides everything above that y (cutaway).
    focus crops to the build (plus margin, and some ground below it); default: on when there is a site
    and a build."""
    if focus is None:
        focus = d.terrain is not None and bool(d.changed_mask().any())
    if focus and view != "slice":
        nz = np.argwhere(d.changed_mask())
        if nz.size:
            lo = np.maximum(nz.min(axis=0) - [margin, margin + 4, margin], 0)
            hi = np.minimum(nz.max(axis=0) + [margin, 2, margin] + 1, d.size)
            sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
            c = Design(name=f"{d.name} (focus x{lo[0]}-{hi[0]-1} y{lo[1]}-{hi[1]-1} z{lo[2]}-{hi[2]-1})",
                       data=d.data[sl].copy(), palette=d.palette,
                       terrain=None if d.terrain is None else d.terrain[sl].copy())
            d = c
    if highlight_build:
        d = with_terrain_dimmed(d)
    if cut_above is not None:
        data = d.data.copy()
        data[:, cut_above + 1:, :] = 0
        v = Design(name=f"{d.name} (cut above y={cut_above})", data=data, palette=d.palette)
        for attr in ("_rgb", "_see"):
            if hasattr(d, attr):
                setattr(v, attr, getattr(d, attr))
        d = v
    if view == "iso":
        return render_iso(d, scale, corner)
    if view == "top":
        return render_top(d, scale)
    if view in ("north", "south", "east", "west"):
        return render_side(d, view, scale)
    if view == "slice":
        if y is None:
            raise ValueError("view='slice' needs y")
        return render_slice(d, y, scale)
    raise ValueError(f"view must be one of {VIEWS}")
