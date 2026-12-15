"""Site analysis: read the ground in a captured area so builds fit it.

Ground = solid natural or built blocks. Vegetation (leaves, logs, plants, snow layers) and fluids are not
ground; they are reported separately so Claude can avoid or clear them.
"""

from __future__ import annotations

import warnings

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import blocks
from .design import Box, Design

_VEG = ("leaves", "_log", "_wood", "_stem", "hyphae", "grass", "fern", "flower", "sapling", "bush", "vine",
        "tulip", "dandelion", "poppy", "orchid", "allium", "bluet", "daisy", "lily", "rose", "petals",
        "mushroom", "sugar_cane", "kelp", "seagrass", "bamboo", "cactus", "dripleaf", "azalea", "moss_carpet",
        "snow", "propagule", "roots", "torchflower", "pitcher", "eyeblossom", "leaf_litter")
_FLUID = ("water", "lava", "bubble_column")
_GROUND_OVERRIDE = ("grass_block", "snow_block", "moss_block", "rooted_dirt", "mushroom_stem")


def classify(block: str) -> str:
    """'air' | 'fluid' | 'vegetation' | 'ground'."""
    if blocks.is_air(block):
        return "air"
    name = blocks.base_id(block).split(":", 1)[1]
    if any(k == name for k in _GROUND_OVERRIDE):
        return "ground"
    if any(k in name for k in _FLUID):
        return "fluid"
    if any(k in name for k in _VEG):
        return "vegetation"
    return "ground"


def _masks(d: Design) -> dict[str, np.ndarray]:
    kinds = np.array([classify(b) for b in d.palette])
    return {k: (kinds == k)[d.data] for k in ("ground", "fluid", "vegetation")}


def site_of(d: Design) -> Design:
    """The site layer if the design has one, else the design itself."""
    return d.terrain_view() if d.terrain is not None else d


def heightmap(d: Design, current: bool = False) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Top ground y per (x, z) column, -1 where there is no ground. Also returns the class masks.
    Uses the original site when the design has one, unless current=True."""
    if not current:
        d = site_of(d)
    m = _masks(d)
    g = m["ground"]
    h = d.size[1]
    has = g.any(axis=1)
    top = h - 1 - np.argmax(g[:, ::-1, :], axis=1)
    return np.where(has, top, -1), m


def _ascii_heights(hm: np.ndarray, base: int, water: np.ndarray) -> str:
    chars = "0123456789abcdefghijklmnopqrstuvwxyz"
    w, l = hm.shape
    rows = ["    " + "".join(str(x % 10) for x in range(w))]
    for z in range(l):
        row = []
        for x in range(w):
            v = hm[x, z]
            if water[x, z]:
                row.append("~")
            elif v < 0:
                row.append(".")
            elif v - base < 0:
                row.append("_")
            elif v - base >= len(chars):
                row.append("^")
            else:
                row.append(chars[int(v - base)])
        rows.append(f"{z:>3} " + "".join(row))
    return "\n".join(rows)


def ground_under(d: Design, x: int, z: int, width: int = 1, length: int = 1) -> dict:
    """Ground heights under a footprint (clipped to the design)."""
    hm, _ = heightmap(d)
    W, L = hm.shape
    sub = hm[max(0, x):min(W, x + width), max(0, z):min(L, z + length)]
    v = sub[sub >= 0]
    if v.size == 0:
        raise ValueError("No ground under that footprint")
    return {"min": int(v.min()), "max": int(v.max()), "median": int(np.median(v)),
            "floor_y": int(np.median(v)) + 1}


def analyze(d: Design) -> dict:
    hm, m = heightmap(d)
    site = site_of(d)
    valid = hm >= 0
    if not valid.any():
        return {"ground": None, "note": "No ground blocks found in this design."}
    hv = hm[valid]
    # Slope: biggest step to a 4-neighbour, per column
    steps = np.zeros_like(hm)
    for axis in (0, 1):
        diff = np.abs(np.diff(hm, axis=axis))
        ok = np.logical_and(np.take(valid, range(1, hm.shape[axis]), axis=axis),
                            np.take(valid, range(0, hm.shape[axis] - 1), axis=axis))
        diff = np.where(ok, diff, 0)
        pad = [(0, 0), (0, 0)]
        pad[axis] = (0, 1)
        steps = np.maximum(steps, np.pad(diff, pad))
        pad[axis] = (1, 0)
        steps = np.maximum(steps, np.pad(diff, pad))
    top_any = site.data.any(axis=1)
    above_ground = np.arange(d.size[1])[None, :, None] > hm[:, None, :]
    fluid_cols = (m["fluid"] & above_ground).any(axis=1)
    veg_cols = (m["vegetation"] & above_ground).any(axis=1)
    surface = {}
    for x, z in zip(*np.nonzero(valid)):
        b = site.get(int(x), int(hm[x, z]), int(z))
        surface[b] = surface.get(b, 0) + 1
    base = int(hv.min())
    out = {
        "columns": int(valid.size),
        "ground_y": {"min": base, "max": int(hv.max()), "mean": round(float(hv.mean()), 1),
                     "median": int(np.median(hv))},
        "relief_blocks": int(hv.max() - base),
        "slope": {"mean_step": round(float(steps[valid].mean()), 2), "max_step": int(steps.max()),
                  "steep_columns_pct": round(100 * float((steps[valid] >= 2).mean()), 1)},
        "water_or_lava_columns_pct": round(100 * float(fluid_cols.mean()), 1),
        "vegetation_columns_pct": round(100 * float(veg_cols.mean()), 1),
        "no_ground_columns": int((~valid).sum()),
        "surface_blocks": dict(sorted(surface.items(), key=lambda kv: -kv[1])[:10]),
        "empty_columns": int((~top_any).sum()),
        "clipped_columns": int((hm >= d.size[1] - 1).sum()),
        "size": {"width_x": d.size[0], "height_y": d.size[1], "length_z": d.size[2]},
        "world_origin": d.world_origin,
    }
    if out["clipped_columns"]:
        out["warning"] = (f"{out['clipped_columns']} columns have ground right up to the top of the capture, so "
                          "the real surface there is higher. Ask the user to re-save the site taller.")
    if hm.shape[0] <= 96 and hm.shape[1] <= 96:
        dry = valid & ~fluid_cols
        ref = hm[dry] if dry.any() else hv
        lo = int(min(max(int(np.median(ref)) - 12, int(ref.min())), max(int(ref.max()) - 35, int(ref.min()))))
        out["heightmap_ascii"] = _ascii_heights(hm, lo, fluid_cols)
        out["heightmap_legend"] = (f"char = ground y minus {lo} (0-9, then a=10 ... z=35); '_' lower, '^' higher, "
                                   "'~' water/lava on top, '.' no ground in the capture; rows = z (north at top), "
                                   "columns = x (west at left)")
    return out


def find_spots(d: Design, width: int, length: int, top_n: int = 3, avoid_water: bool = True,
               avoid_trees: bool = False) -> list[dict]:
    """Rank footprints of width x length by earthwork (blocks to cut + fill to level at the median)."""
    hm, m = heightmap(d)
    W, L = hm.shape
    if width > W or length > L:
        raise ValueError(f"Footprint {width}x{length} is bigger than the site {W}x{L}")
    valid = (hm >= 0) & (hm < d.size[1] - 1)  # clipped columns count as unknown
    above = np.arange(d.size[1])[None, :, None] > hm[:, None, :]
    fluid = (m["fluid"] & above).any(axis=1)
    veg = (m["vegetation"] & above).any(axis=1)
    hmf = np.where(valid, hm, np.nan).astype(float)
    win = sliding_window_view(hmf, (width, length))  # (W-w+1, L-l+1, w, l)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        base = np.round(np.nanmedian(win, axis=(2, 3)))
    delta = win - base[..., None, None]
    cut = np.nansum(np.clip(delta, 0, None), axis=(2, 3))
    fill = np.nansum(np.clip(-delta, 0, None), axis=(2, 3))
    missing = (~sliding_window_view(valid, (width, length))).sum(axis=(2, 3))
    wet = sliding_window_view(fluid, (width, length)).sum(axis=(2, 3))
    trees = sliding_window_view(veg, (width, length)).sum(axis=(2, 3))
    score = cut + fill + missing * 50
    if avoid_water:
        score = score + wet * 25
    if avoid_trees:
        score = score + trees * 5
    score = np.where(np.isnan(base), np.inf, score)
    order = np.argsort(score, axis=None)
    picks: list[dict] = []
    taken: list[tuple[int, int]] = []
    for flat in order:
        x, z = np.unravel_index(flat, score.shape)
        if not np.isfinite(score[x, z]):
            break
        # spread the suggestions out: skip ones overlapping an earlier pick by more than half
        if any(abs(x - tx) < width / 2 and abs(z - tz) < length / 2 for tx, tz in taken):
            continue
        taken.append((int(x), int(z)))
        picks.append({
            "x": int(x), "z": int(z), "width": width, "length": length,
            "floor_y": int(base[x, z]) + 1, "ground_level_y": int(base[x, z]),
            "cut_blocks": int(cut[x, z]), "fill_blocks": int(fill[x, z]),
            "water_columns": int(wet[x, z]), "tree_columns": int(trees[x, z]),
        })
        if len(picks) >= top_n:
            break
    return picks


def prepare_foundation(d: Design, x: int, z: int, width: int, length: int, floor_y: int,
                       block: str, clear_height: int | None = None, skirt: int = 1) -> dict:
    """Level a pad: fill under floor_y with block down to the ground, clear everything above in the
    footprint (clear_height blocks, default to the top), and slope a skirt of terrain blocks around it."""
    W, H, L = d.size
    box = Box(x, 0, z, x + width - 1, H - 1, z + length - 1)
    d.check_box(box)
    if not 1 <= floor_y < H:
        raise ValueError(f"floor_y must be in 1..{H-1}")
    hm, _ = heightmap(d, current=True)
    top = H - 1 if clear_height is None else min(H - 1, floor_y + clear_height - 1)
    cleared = d.clear(Box(x, floor_y, z, x + width - 1, top, z + length - 1))
    fidx = d.index_of(block)
    filled = 0
    for xx in range(x, x + width):
        for zz in range(z, z + length):
            g = max(int(hm[xx, zz]), -1)
            lo = min(g + 1, floor_y - 1)
            col = d.data[xx, lo:floor_y, zz]
            filled += int(np.count_nonzero(col != fidx))
            col[...] = fidx
    skirt_blocks = 0
    # Build up low ground next to the pad, one step per ring, with each column's own surface block.
    for ring in range(1, max(0, skirt) + 1):
        target = floor_y - 1 - ring
        for xx in range(x - ring, x + width + ring):
            for zz in range(z - ring, z + length + ring):
                inner = x - ring < xx < x + width + ring - 1 and z - ring < zz < z + length + ring - 1
                if inner or not (0 <= xx < W and 0 <= zz < L):
                    continue
                g = int(hm[xx, zz])
                if 0 <= g < target:
                    d.data[xx, g + 1:target + 1, zz] = d.data[xx, g, zz]
                    skirt_blocks += target - g
    return {"cleared_blocks": cleared, "foundation_blocks": filled, "skirt_blocks": skirt_blocks,
            "floor_y": floor_y}


def paste(target: Design, source: Design, x: int, y: int, z: int, skip_air: bool = True) -> int:
    """Copy source into target with source (0,0,0) at (x,y,z). Clipped to target bounds."""
    remap = np.array([target.index_of(b) for b in source.palette], dtype=np.uint32)
    sw, sh, sl = source.size
    tw, th, tl = target.size
    x0, y0, z0 = max(0, x), max(0, y), max(0, z)
    x1, y1, z1 = min(tw, x + sw), min(th, y + sh), min(tl, z + sl)
    if x0 >= x1 or y0 >= y1 or z0 >= z1:
        return 0
    src = source.data[x0 - x:x1 - x, y0 - y:y1 - y, z0 - z:z1 - z]
    dst = target.data[x0:x1, y0:y1, z0:z1]
    mask = src != 0 if skip_air else np.ones_like(src, dtype=bool)
    dst[mask] = remap[src[mask]]
    return int(mask.sum())


def height_rgb(d: Design) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Heightmap colours per column (low = dark green, high = light tan, trees tinted, water blue).
    Returns heightmap, rgb (x, z, 3), columns to draw, lowest and highest dry ground y."""
    hm, m = heightmap(d)
    valid = hm >= 0
    above = np.arange(d.size[1])[None, :, None] > hm[:, None, :]
    fluid = (m["fluid"] & above).any(axis=1)
    veg = (m["vegetation"] & above).any(axis=1)
    dry = valid & ~fluid
    ref = hm[dry] if dry.any() else hm[valid] if valid.any() else np.array([0, 1])
    lo, hi = int(ref.min()), int(ref.max())
    t = np.clip((hm - lo) / max(hi - lo, 1), 0, 1)
    rgb = np.stack([60 + 170 * t, 110 + 100 * t, 50 + 120 * t], axis=-1)
    rgb[veg] = rgb[veg] * 0.6 + np.array([20, 90, 20]) * 0.4
    rgb[fluid] = (60, 110, 220)
    return hm, rgb, valid | fluid, lo, hi


def render_heightmap_png(d: Design, scale: int | None = None) -> bytes:
    from PIL import Image as PILImage

    from .render import _caption, _grid_image, _scale_for, _to_png

    hm, rgb, present, lo, hi = height_rgb(d)
    img: PILImage.Image = _grid_image(rgb, present, _scale_for(*hm.shape, scale))
    return _to_png(_caption(img, f"{d.name} heightmap y{lo}..{hi}  blue=water green tint=trees"))
