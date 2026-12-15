"""Eye-level perspective renders: what a player standing in the world would actually see.

A vectorized voxel ray-march (Amanatides & Woo DDA) over the design array, in pure numpy:
- per-face Minecraft-style shading plus a fixed sun, cast shadows and ambient occlusion in corners,
- see-through blocks (glass, water, plants, fences) are blended instead of hiding what is behind them,
- distance fog, a sky gradient, and a faint ground plane outside the captured site for scale,
- silhouette mode (build black, terrain grey, sky light) to judge massing and roofline from afar.

Stairs (straight, inner and outer corners), slabs, doors and trapdoors are drawn with their real shapes;
every other block is a full cube. It is a design aid, not a screenshot.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import blocks, textures
from .design import Design

EYE = 1.62
SKY_TOP = np.array([120, 167, 255], dtype=np.float32)
SKY_HORIZON = np.array([196, 218, 255], dtype=np.float32)
OUTSIDE_GROUND = np.array([118, 126, 104], dtype=np.float32)
SUN = np.array([0.45, 0.80, 0.40], dtype=np.float32)
SUN /= np.linalg.norm(SUN)
# Minecraft's own face brightness: top, bottom, north/south, east/west.
FACE_SHADE = {(1, 1): 1.0, (1, -1): 0.5, (2, 1): 0.8, (2, -1): 0.8, (0, 1): 0.6, (0, -1): 0.6}

_THIN = ("torch", "flower", "sapling", "short_grass", "tall_grass", "fern", "bush", "vine", "button", "lever",
         "rail", "chain", "bars", "sign", "banner", "lantern", "candle", "pressure_plate", "seagrass", "kelp",
         "tulip", "poppy", "dandelion", "orchid", "allium", "azure", "daisy", "cornflower", "lily_of", "rose",
         "dead_bush", "cobweb", "ladder", "scaffolding", "pointed_dripstone", "glow_lichen", "mushroom")


_DIRS = {"north": (0, -1), "south": (0, 1), "east": (1, 0), "west": (-1, 0)}
_CW = {"north": "east", "east": "south", "south": "west", "west": "north"}
_CCW = {v: k for k, v in _CW.items()}
_PANEL = 3 / 16
MAX_BOXES = 3


def _quarter(dirs: tuple[str, ...], y0: float, y1: float) -> tuple[float, ...]:
    """Box covering the half (one direction) or quarter (two directions) of a cell on those sides."""
    x0, x1, z0, z1 = 0.0, 1.0, 0.0, 1.0
    for dname in dirs:
        dx, dz = _DIRS[dname]
        if dx > 0:
            x0 = 0.5
        elif dx < 0:
            x1 = 0.5
        if dz > 0:
            z0 = 0.5
        elif dz < 0:
            z1 = 0.5
    return (x0, y0, z0, x1, y1, z1)


def _panel(side: str) -> tuple[float, ...]:
    """A 3/16 thick full-height panel against one side of the cell (Minecraft's door AABB names)."""
    t = _PANEL
    return {"north": (0, 0, 1 - t, 1, 1, 1), "south": (0, 0, 0, 1, 1, t),
            "west": (1 - t, 0, 0, 1, 1, 1), "east": (0, 0, 0, t, 1, 1)}[side]


def block_boxes(block: str) -> list[tuple[float, ...]] | None:
    """The block's shape as boxes (x0, y0, z0, x1, y1, z1) inside its cell, or None for a full cube."""
    name, props = blocks.parse(block)
    short = name.split(":")[-1]
    if short.endswith("_slab"):
        kind = props.get("type", "bottom")
        if kind == "double":
            return None
        return [(0, 0.5, 0, 1, 1, 1)] if kind == "top" else [(0, 0, 0, 1, 0.5, 1)]
    if short.endswith("_stairs"):
        facing = props.get("facing", "north")
        if facing not in _DIRS:
            return None
        top = props.get("half", "bottom") == "top"
        base = (0, 0.5, 0, 1, 1, 1) if top else (0, 0, 0, 1, 0.5, 1)
        y0, y1 = (0.0, 0.5) if top else (0.5, 1.0)
        shape = props.get("shape", "straight")
        opp = _CW[_CW[facing]]
        if shape == "outer_left":
            steps = [_quarter((facing, _CCW[facing]), y0, y1)]
        elif shape == "outer_right":
            steps = [_quarter((facing, _CW[facing]), y0, y1)]
        elif shape == "inner_left":
            steps = [_quarter((facing,), y0, y1), _quarter((opp, _CCW[facing]), y0, y1)]
        elif shape == "inner_right":
            steps = [_quarter((facing,), y0, y1), _quarter((opp, _CW[facing]), y0, y1)]
        else:
            steps = [_quarter((facing,), y0, y1)]
        return [base] + steps
    if short.endswith("_trapdoor"):
        facing = props.get("facing", "north")
        if props.get("open") == "true":
            return [_panel(facing)] if facing in _DIRS else None
        return [(0, 1 - _PANEL, 0, 1, 1, 1)] if props.get("half") == "top" else [(0, 0, 0, 1, _PANEL, 1)]
    if short.endswith("_door"):
        facing = props.get("facing", "north")
        if facing not in _DIRS:
            return None
        if props.get("open") == "true":
            right = props.get("hinge") == "right"
            facing = {"south": ("east", "west"), "west": ("south", "north"), "north": ("west", "east"),
                      "east": ("north", "south")}[facing][0 if right else 1]
        return [_panel(facing)]
    return None


def block_alpha(block: str) -> float:
    """How much of what is behind a block it hides (1 = fully)."""
    if blocks.is_air(block):
        return 0.0
    name = blocks.base_id(block).split(":")[-1]
    if "glass" in name:
        return 0.3
    if name in ("water", "bubble_column"):
        return 0.55
    if "leaves" in name:
        return 0.92
    if name.endswith("_door") or name.endswith("_trapdoor"):
        return 1.0  # drawn as a thin panel, so it no longer needs to be see-through
    if "fence" in name:
        return 0.7
    if name.endswith("_mushroom_block") or name == "mushroom_stem":
        return 1.0
    if any(k in name for k in _THIN):
        return 0.45
    return 1.0


@dataclass
class Camera:
    pos: tuple[float, float, float]
    target: tuple[float, float, float]
    fov: float = 70.0  # vertical, like the game's default
    width: int = 480
    height: int = 300
    ortho: float | None = None  # half the view height in blocks: parallel rays (iso overview) instead of perspective

    def origins(self) -> np.ndarray:
        """Ray start points: the eye for perspective, one per pixel on the image plane for ortho."""
        o = np.array(self.pos, dtype=np.float64)
        if self.ortho is None:
            return o
        f, right, up = self._basis()
        th = self.ortho
        tw = th * self.width / self.height
        u = (2 * (np.arange(self.width) + 0.5) / self.width - 1) * tw
        v = (1 - 2 * (np.arange(self.height) + 0.5) / self.height) * th
        uu, vv = np.meshgrid(u, v)
        return (o + uu[..., None] * right + vv[..., None] * up).reshape(-1, 3)

    def _basis(self):
        o = np.array(self.pos, dtype=np.float64)
        f = np.array(self.target, dtype=np.float64) - o
        n = np.linalg.norm(f)
        if n < 1e-9:
            raise ValueError("camera position and target are the same point")
        f /= n
        right = np.cross(f, [0.0, 1.0, 0.0])
        if np.linalg.norm(right) < 1e-6:  # looking straight up/down
            right = np.array([1.0, 0.0, 0.0])
        right /= np.linalg.norm(right)
        return f, right, np.cross(right, f)

    def rays(self) -> np.ndarray:
        if self.ortho is not None:
            f, _, _ = self._basis()
            return np.repeat(f[None], self.width * self.height, axis=0)
        o = np.array(self.pos, dtype=np.float64)
        f = np.array(self.target, dtype=np.float64) - o
        n = np.linalg.norm(f)
        if n < 1e-9:
            raise ValueError("camera position and target are the same point")
        f /= n
        right = np.cross(f, [0.0, 1.0, 0.0])
        if np.linalg.norm(right) < 1e-6:  # looking straight up/down
            right = np.array([1.0, 0.0, 0.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, f)
        th = math.tan(math.radians(self.fov) / 2)
        tw = th * self.width / self.height
        u = (2 * (np.arange(self.width) + 0.5) / self.width - 1) * tw
        v = (1 - 2 * (np.arange(self.height) + 0.5) / self.height) * th
        uu, vv = np.meshgrid(u, v)  # (H, W)
        d = f[None, None, :] + uu[..., None] * right + vv[..., None] * up
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        return d.reshape(-1, 3)


class _Scene:
    """Lookup tables for one design, shared by every render of it."""

    def __init__(self, d: Design, palette: textures.Palette | None = None, highlight_build: bool = False):
        pal = palette if palette is not None else textures.current
        self.data = d.data
        self.shape = np.array(d.data.shape)
        n = len(d.palette)
        top = np.zeros((n, 3), np.float32)
        side = np.zeros((n, 3), np.float32)
        alpha = np.zeros(n, np.float32)
        self.boxes = np.zeros((n, MAX_BOXES, 6), np.float64)
        self.nbox = np.zeros(n, np.int8)  # 0 = full cube
        stand_h = np.ones(n, np.float32)  # feet height on top of the block
        for i, b in enumerate(d.palette):
            t, s = pal.faces(b)
            top[i], side[i] = t, s
            alpha[i] = block_alpha(b)
            if i and not blocks.is_air(b):
                bx = block_boxes(b)
                if bx:
                    self.boxes[i, :len(bx)] = bx
                    self.nbox[i] = len(bx)
                    stand_h[i] = max(box[4] for box in bx)
        self.top, self.side, self.alpha = top, side, alpha
        self.blocker_tbl = alpha >= 0.9            # stops rays and casts shadows (shaped ones by their boxes)
        self.opaque_tbl = self.blocker_tbl & (self.nbox == 0)  # fills its whole cell: AO, camera placement
        self.opaque = self.opaque_tbl[self.data]
        stand_tbl = self.blocker_tbl.copy()
        for i, b in enumerate(d.palette):
            nm = blocks.base_id(b)
            if "leaves" in nm or nm.endswith("_door") or (nm.endswith("_trapdoor") and stand_h[i] > 0.5):
                stand_tbl[i] = False
            elif nm.endswith(":water"):
                stand_tbl[i] = True
        self.stand = stand_tbl[self.data]
        self.stand_h = stand_h
        self.build = d.changed_mask() & (self.data != 0)
        self.highlight = highlight_build and d.terrain is not None
        self._ao: np.ndarray | None = None
        # Ground plane outside the capture: the site's typical surface height.
        if d.terrain is not None:
            col = self.opaque.any(axis=1)
            tops = self.data.shape[1] - 1 - np.argmax(self.opaque[:, ::-1, :], axis=1)
            self.ground_y = float(np.median(tops[col]) + 1) if col.any() else 0.0
        else:
            self.ground_y = 0.0

    @property
    def ao(self) -> np.ndarray:
        if self._ao is None:
            p = np.pad(self.opaque, 1).astype(np.int8)
            w, h, l = self.opaque.shape
            acc = np.zeros((w, h, l), np.int8)
            for dx in range(3):
                for dy in range(3):
                    for dz in range(3):
                        acc += p[dx:dx + w, dy:dy + h, dz:dz + l]
            self._ao = acc
        return self._ao


def _setup(o: np.ndarray, d: np.ndarray, shape: np.ndarray):
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(d != 0, 1.0 / d, np.inf)
        t1 = (0 - o) * inv
        t2 = (shape - o) * inv
    t1 = np.nan_to_num(t1, nan=-np.inf)
    t2 = np.nan_to_num(t2, nan=np.inf)
    tn, tf = np.minimum(t1, t2), np.maximum(t1, t2)
    tnear, tfar = tn.max(axis=1), tf.min(axis=1)
    entry_axis = tn.argmax(axis=1)
    hit = tfar > np.maximum(tnear, 0)
    return tnear, tfar, entry_axis, hit, inv


def _box_hits(scene: _Scene, b: np.ndarray, cell: np.ndarray, o: np.ndarray, d: np.ndarray, t_in: np.ndarray,
              t_out: np.ndarray, entry_ax: np.ndarray):
    """Rays inside shaped cells against the block's boxes. Returns (hit, t, axis, sign of the normal)."""
    m = len(b)
    lo = o - cell  # ray origin in cell-local coordinates
    best_t = np.full(m, np.inf)
    best_ax = np.zeros(m, np.int64)
    boxes = scene.boxes[b]
    nb = scene.nbox[b]
    zero = d == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        for k in range(MAX_BOXES):
            bmin, bmax = boxes[:, k, :3], boxes[:, k, 3:]
            t1, t2 = (bmin - lo) / d, (bmax - lo) / d
            inside = (lo >= bmin) & (lo <= bmax)
            tlo = np.where(zero, np.where(inside, -np.inf, np.inf), np.minimum(t1, t2))
            thi = np.where(zero, np.where(inside, np.inf, -np.inf), np.maximum(t1, t2))
            tn, tf = tlo.max(axis=1), thi.min(axis=1)
            ax = tlo.argmax(axis=1)
            start = np.maximum(tn, t_in)
            ok = (k < nb) & (tf >= start) & (start <= t_out) & (tf > t_in)
            ax = np.where(tn < t_in, entry_ax, ax)  # ray entered the box through the cell's own face
            better = ok & (start < best_t)
            best_t = np.where(better, start, best_t)
            best_ax = np.where(better, ax, best_ax)
    hit = np.isfinite(best_t)
    sign = -np.sign(d[np.arange(m), best_ax]).astype(np.int64)
    return hit, best_t, best_ax, sign


def _march(scene: _Scene, o: np.ndarray, d: np.ndarray, any_opaque: bool = False, max_t: float = 1e9):
    """March rays through the volume.
    any_opaque=True: returns a bool per ray (hit an opaque block) - used for shadows.
    Otherwise returns (rgb premultiplied, alpha, first hit t, first hit is build, first hit cell, first normal)."""
    n = len(d)
    shape = scene.shape
    tnear, tfar, entry_axis, inbox, inv = _setup(o, d, shape)
    acc = np.zeros((n, 3), np.float32)
    acc_a = np.zeros(n, np.float32)
    first_t = np.full(n, np.inf, np.float32)
    first_build = np.zeros(n, bool)
    first_cell = np.full((n, 3), -1, np.int32)
    first_norm = np.zeros((n, 3), np.int8)
    blocked = np.zeros(n, bool)

    idx = np.nonzero(inbox)[0]
    if idx.size == 0:
        return blocked if any_opaque else (acc, acc_a, first_t, first_build, first_cell, first_norm)
    oo = o if o.ndim == 1 else o[idx]
    dd = d[idx]
    t0 = np.maximum(tnear[idx], 0.0)
    p = oo + dd * (t0[:, None] + 1e-6)
    cell = np.clip(np.floor(p).astype(np.int64), 0, shape - 1)
    step = np.where(dd > 0, 1, -1).astype(np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        tmax = np.where(dd != 0, (cell + (step > 0) - oo) / dd, np.inf)
    tdel = np.abs(inv[idx])
    last_ax = np.where(tnear[idx] > 0, entry_axis[idx], -1)
    tcur = t0.copy()
    if o.ndim == 1:
        oo = np.broadcast_to(oo, dd.shape)

    data, alpha_tbl = scene.data, scene.alpha
    for _ in range(int(shape.sum()) + 4):
        if idx.size == 0:
            break
        b = data[cell[:, 0], cell[:, 1], cell[:, 2]]
        a = alpha_tbl[b]
        t_out = tmax.min(axis=1)
        if any_opaque:
            hitm = scene.blocker_tbl[b] & (b != 0)
            shaped = hitm & (scene.nbox[b] > 0)
            if shaped.any():
                s = np.nonzero(shaped)[0]
                hs, _, _, _ = _box_hits(scene, b[s], cell[s], oo[s], dd[s], tcur[s], t_out[s],
                                        np.maximum(last_ax[s], 0))
                hitm[s[~hs]] = False
            if hitm.any():
                blocked[idx[hitm]] = True
            keep = ~hitm
        else:
            hitm = a > 0
            thit = tcur.copy()
            ax_all = last_ax.copy()
            sgn_all = np.where(last_ax >= 0, -step[np.arange(idx.size), np.maximum(last_ax, 0)], 1)
            shaped = hitm & (scene.nbox[b] > 0)
            if shaped.any():
                s = np.nonzero(shaped)[0]
                hs, ts, axs, sg = _box_hits(scene, b[s], cell[s], oo[s], dd[s], tcur[s], t_out[s],
                                            np.where(last_ax[s] >= 0, last_ax[s], 1))
                hitm[s[~hs]] = False
                g = s[hs]
                thit[g], ax_all[g], sgn_all[g] = ts[hs], axs[hs], sg[hs]
            if hitm.any():
                h = np.nonzero(hitm)[0]
                ax = ax_all[h]
                sgn = sgn_all[h]
                ax_eff = np.where(ax >= 0, ax, 1)
                norm = np.zeros((h.size, 3), np.int64)
                norm[np.arange(h.size), ax_eff] = sgn
                is_top = ax_eff == 1
                bb = b[h]
                base = np.where(is_top[:, None], scene.top[bb], scene.side[bb])
                shade = np.select([(ax_eff == 1) & (sgn > 0), ax_eff == 1, ax_eff == 2], [1.0, 0.5, 0.8], 0.6)
                lam = 0.75 + 0.25 * np.clip(norm @ SUN, 0, 1)
                hp = oo[h] + dd[h] * thit[h, None]
                front = np.floor(hp + norm * 0.01).astype(np.int64)
                ok = np.all((front >= 0) & (front < shape), axis=1)
                cnt = np.full(h.size, 9, np.int64)
                if ok.any():
                    f = front[ok]
                    cnt[ok] = scene.ao[f[:, 0], f[:, 1], f[:, 2]]
                ao = np.clip(1 - 0.06 * (cnt - 9), 0.55, 1.0)
                col = base * (shade * lam * ao)[:, None]
                cells_h = cell[h]
                is_build = scene.build[cells_h[:, 0], cells_h[:, 1], cells_h[:, 2]]
                if scene.highlight:
                    grey = col.mean(axis=1, keepdims=True)
                    col = np.where(is_build[:, None], col, (col * 0.45 + grey * 0.55) * 0.8)
                ah = a[h]
                gi = idx[h]
                rem = 1 - acc_a[gi]
                acc[gi] += (rem * ah)[:, None] * col
                acc_a[gi] += rem * ah
                newfirst = (first_t[gi] == np.inf) & (ah >= 0.5)
                if newfirst.any():
                    g = gi[newfirst]
                    first_t[g] = thit[h][newfirst]
                    first_build[g] = is_build[newfirst]
                    first_cell[g] = cells_h[newfirst]
                    first_norm[g] = norm[newfirst]
            keep = acc_a[idx] < 0.97
        # advance one cell
        ax = np.argmin(tmax, axis=1)
        r = np.arange(idx.size)
        tcur = tmax[r, ax]
        cell[r, ax] += step[r, ax]
        tmax[r, ax] += tdel[r, ax]
        last_ax = ax
        keep &= np.all((cell >= 0) & (cell < shape), axis=1) & (tcur < max_t)
        if not keep.all():
            idx, cell, tmax, tdel, step, last_ax, tcur, oo, dd = (
                idx[keep], cell[keep], tmax[keep], tdel[keep], step[keep], last_ax[keep], tcur[keep],
                oo[keep], dd[keep])
    return blocked if any_opaque else (acc, acc_a, first_t, first_build, first_cell, first_norm)


def _background(scene: _Scene, o: np.ndarray, d: np.ndarray) -> np.ndarray:
    up = np.clip(d[:, 1], 0, 1)[:, None]
    sky = SKY_HORIZON * (1 - up) + SKY_TOP * up
    out = sky
    down = d[:, 1] < -1e-4
    if down.any():
        od = np.broadcast_to(o, d.shape)[down]
        t = (scene.ground_y - od[:, 1]) / d[down, 1]
        okt = t > 0
        g = np.where(okt[:, None], OUTSIDE_GROUND, sky[down])
        if okt.any():
            px = od[:, 0] + d[down, 0] * t
            pz = od[:, 2] + d[down, 2] * t
            checker = ((np.floor(px) + np.floor(pz)) % 2)[:, None] * 6
            fog = np.clip(t / 220, 0, 0.85)[:, None]
            g = np.where(okt[:, None], (OUTSIDE_GROUND + checker) * (1 - fog) + SKY_HORIZON * fog, g)
        out = out.copy()
        out[down] = g
    return out.astype(np.float32)


@dataclass
class EyeResult:
    image: Image.Image
    build_fraction: float      # share of pixels whose first solid hit is the build
    build_cells_seen: int      # distinct build cells hit by a ray
    camera_inside: str | None = None  # the block the camera starts in, if any (the view is then mostly blocked)


def _camera_inside(sc: _Scene, d: Design, pos) -> str | None:
    c = np.floor(np.array(pos, dtype=np.float64)).astype(np.int64)
    if not np.all((c >= 0) & (c < sc.shape)):
        return None
    b = int(sc.data[c[0], c[1], c[2]])
    if b == 0 or not sc.blocker_tbl[b]:
        return None
    if sc.nbox[b]:
        local = np.array(pos, dtype=np.float64) - c
        bx = sc.boxes[b, :sc.nbox[b]]
        if not np.any(np.all((local >= bx[:, :3]) & (local <= bx[:, 3:]), axis=1)):
            return None
    return d.palette[b]


def render_eye(d: Design, cam: Camera, palette: textures.Palette | None = None, shadows: bool = True,
               fog: bool = True, silhouette: bool = False, highlight_build: bool = False,
               scene: _Scene | None = None) -> EyeResult:
    sc = scene or _Scene(d, palette, highlight_build)
    o = cam.origins()
    rays = cam.rays()
    acc, acc_a, first_t, first_build, first_cell, first_norm = _march(sc, o, rays)
    hitany = np.isfinite(first_t)
    if silhouette:
        bg = np.array([228, 232, 238], np.float32)
        rgb = np.where(hitany[:, None], np.where(first_build[:, None], 22.0, 128.0), bg).astype(np.float32)
    else:
        bg = _background(sc, o, rays)
        rgb = acc + (1 - acc_a)[:, None] * bg
        if shadows and hitany.any():
            h = np.nonzero(hitany)[0]
            p = np.broadcast_to(o, rays.shape)[h] + rays[h] * first_t[h, None] + first_norm[h] * 1e-3
            # step back into the air cell in front of the face so the shadow ray starts outside the block
            p = p + first_norm[h] * 0.01
            lit_side = (first_norm[h] @ SUN) > 0
            dirs = np.repeat(SUN[None].astype(np.float64), h.size, 0)
            blocked = _march(sc, p, dirs, any_opaque=True)
            dark = blocked | ~lit_side
            rgb[h] *= np.where(dark, 0.68, 1.0)[:, None]
        if fog:
            t = np.where(hitany, first_t, 0)
            f = np.clip((t - 32) / 200, 0, 0.6)[:, None]
            rgb = np.where(hitany[:, None], rgb * (1 - f) + SKY_HORIZON * f, rgb)
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8).reshape(cam.height, cam.width, 3), "RGB")
    seen = first_cell[first_build]
    n_seen = len(np.unique(seen[:, 0] * 1_000_003 + seen[:, 1] * 1009 + seen[:, 2])) if seen.size else 0
    inside = None if cam.ortho is not None else _camera_inside(sc, d, cam.pos)
    return EyeResult(img, float(first_build.mean()), int(n_seen), inside)


# ------------------------------------------------------------------ viewpoints and the contact sheet

_COMPASS = {"s": (0, 1), "se": (1, 1), "e": (1, 0), "ne": (1, -1), "n": (0, -1), "nw": (-1, -1), "w": (-1, 0),
            "sw": (-1, 1)}


def _foot_level(sc: _Scene, x: float, z: float, default: float) -> float:
    """Feet height of a player standing at (x, z): on top of the highest solid (or water) block. Beyond the
    capture the ground is assumed to carry on at the height of the nearest edge column."""
    w, h, l = sc.data.shape
    xi, zi = min(max(int(math.floor(x)), 0), w - 1), min(max(int(math.floor(z)), 0), l - 1)
    col = sc.stand[xi, :, zi]
    if not col.any():
        return default
    top = h - 1 - int(np.argmax(col[::-1]))
    return float(top + sc.stand_h[sc.data[xi, top, zi]])


def _stand(sc: _Scene, x: float, z: float, want_y: float, radius: int = 3) -> tuple[float, float, float]:
    """A standing spot near (x, z) whose feet are closest to want_y. Returns (x, foot_y, z)."""
    best = None
    for dx in range(-radius, radius + 1):
        for dz in range(-radius, radius + 1):
            cx, cz = x + dx, z + dz
            foot = _foot_level(sc, cx, cz, want_y)
            cost = abs(foot - want_y) + 0.3 * math.hypot(dx, dz)
            if best is None or cost < best[0]:
                best = (cost, cx, foot, cz)
    return best[1], best[2], best[3]


def _free_above(sc: _Scene, x: float, y: float, z: float) -> float:
    """Raise y until the camera is not inside an opaque block."""
    w, h, l = sc.data.shape
    xi, zi = int(math.floor(x)), int(math.floor(z))
    if not (0 <= xi < w and 0 <= zi < l):
        return y
    while 0 <= int(math.floor(y)) < h and sc.opaque[xi, int(math.floor(y)), zi]:
        y = math.floor(y) + 1 + EYE - 1
    return y


def _build_box(sc: _Scene) -> tuple[np.ndarray, np.ndarray]:
    m = sc.build if sc.build.any() else (sc.data != 0)
    pts = np.argwhere(m)
    if pts.size == 0:
        return np.zeros(3), np.array(sc.data.shape, float) - 1
    return pts.min(axis=0).astype(float), pts.max(axis=0).astype(float)


def _cam_from(sc: _Scene, lo, hi, direction: str, dist: float, lift: float = 0.0, min_eye: float | None = None,
              **kw) -> Camera:
    c = (lo + hi + 1) / 2
    dx, dz = _COMPASS[direction]
    norm = math.hypot(dx, dz)
    x, z = c[0] + dx / norm * dist, c[2] + dz / norm * dist
    x, foot, z = _stand(sc, x, z, lo[1])
    eye = max(foot + EYE + lift, min_eye if min_eye is not None else -1e9)
    eye = _free_above(sc, x, eye, z)
    ty = lo[1] + (hi[1] - lo[1] + 1) * 0.4
    return Camera((x, eye, z), (c[0], ty, c[2]), **kw)


def overview_camera(sc: _Scene, lo, hi, corner: str, width: int, height: int, margin: float = 3.0) -> Camera:
    """Orthographic iso camera from a corner (se, sw, ne, nw), framed on the build plus a margin."""
    dx, dz = _COMPASS[corner]
    f = np.array([-dx, -math.sqrt(2) * 0.82, -dz], float)  # about 30 degrees down, like a classic iso view
    f /= np.linalg.norm(f)
    c = (np.asarray(lo) + np.asarray(hi) + 1) / 2
    right = np.cross(f, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, f)
    pts = np.array([[x, y, z] for x in (lo[0] - margin, hi[0] + 1 + margin) for y in (lo[1] - 2, hi[1] + 1.5)
                    for z in (lo[2] - margin, hi[2] + 1 + margin)]) - c
    half_h = max(np.abs(pts @ up).max(), np.abs(pts @ right).max() * height / width)
    dist = float(np.linalg.norm(sc.shape)) + 10
    pos = c - f * dist
    return Camera(tuple(pos), tuple(c), width=width, height=height, ortho=float(half_h))


def find_doors(d: Design, sc: _Scene) -> list[dict]:
    """Lower halves of doors in the build, with which side is outside: the side a player can walk to the
    most of the plot from with the door shut, then open sky as the tie-break."""
    from . import journey

    out = []
    w, h, l = d.data.shape
    wm = None
    for i, b in enumerate(d.palette):
        name, props = blocks.parse(b)
        if not name.endswith("_door") or props.get("half", "lower") != "lower":
            continue
        for x, y, z in np.argwhere((d.data == i) & sc.build):
            wm = wm if wm is not None else journey.walk_map(d)
            reach = {(sx - x, sz - z): n for n, (sx, _, sz) in journey.door_sides(wm, int(x), int(y), int(z))}
            best = None
            for ax, sgn in ((0, 1), (0, -1), (2, 1), (2, -1)):
                n = [x, y, z]
                n[ax] += sgn
                if not (0 <= n[0] < w and 0 <= n[2] < l):
                    continue
                if sc.opaque[n[0], y, n[2]] or (y + 1 < h and sc.opaque[n[0], y + 1, n[2]]):
                    continue
                open_sky = not sc.opaque[n[0], y + 2:, n[2]].any()
                step = (sgn, 0) if ax == 0 else (0, sgn)
                score = (reach.get(step, 0), 2 if open_sky else 0)
                if best is None or score > best[0]:
                    best = (score, ax, sgn)
            if best is None:
                continue
            _, ax, sgn = best
            out_dir = [0, 0, 0]
            out_dir[ax] = sgn
            out.append({"pos": (int(x), int(y), int(z)), "outside": tuple(out_dir), "has_sky_side": best[0][1] > 0})
    return out


PLAYER_BLOCK = "minecraft:red_concrete"


def with_player(d: Design) -> tuple[Design, tuple[int, int, int] | None]:
    """A copy of the design with a 2-tall red column (a player, 1.8 blocks) beside the first door's outside
    step, for scale in the renders. The design itself is untouched; pos is None when there is no door or
    no free spot beside it."""
    doors = find_doors(d, _Scene(d))
    if not doors:
        return _player_by_the_approach(d)
    (x, y, z), (ox, _, oz) = doors[0]["pos"], doors[0]["outside"]
    w, h, l = d.size
    side = (1, 0) if ox == 0 else (0, 1)  # perpendicular to the way out
    for k in (1, -1, 2, -2):
        px, pz = x + ox + side[0] * k, z + oz + side[1] * k
        if not (0 <= px < w and 0 <= pz < l and 1 <= y and y + 1 < h):
            continue
        if d.data[px, y, pz] == 0 and d.data[px, y + 1, pz] == 0 and d.data[px, y - 1, pz] != 0:
            out = d.clone()
            out.set(px, y, pz, PLAYER_BLOCK)
            out.set(px, y + 1, pz, PLAYER_BLOCK)
            return out, (int(px), int(y), int(pz))
    return d, None


def _player_by_the_approach(d: Design) -> tuple[Design, tuple[int, int, int] | None]:
    """No door block (an open doorway, a gap): stand the player on reachable open ground right beside the
    build, at the spot nearest the entries."""
    from . import journey

    built = d.changed_mask() & (d.data != 0)
    if not built.any():
        return d, None
    wm = journey.walk_map(d)
    entries = journey.entries_for(d, wm)
    reach = journey.reachable(wm, entries)
    beside = np.zeros_like(built)
    for ax, k in ((0, 1), (0, -1), (2, 1), (2, -1)):
        beside |= np.roll(built, k, axis=ax)
    over = np.flip(np.logical_or.accumulate(np.flip(built, axis=1), axis=1), axis=1)
    spots = np.argwhere(wm.stand & reach & beside & ~over & ~built)
    spots = [p for p in spots if p[1] + 1 < d.size[1] and d.data[p[0], p[1] + 1, p[2]] == 0]
    if not spots:
        return d, None
    ex, _, ez = entries[0] if entries else (0, 0, 0)
    x, y, z = (int(v) for v in min(spots, key=lambda p: (p[0] - ex) ** 2 + (p[2] - ez) ** 2))
    out = d.clone()
    out.set(x, y, z, PLAYER_BLOCK)
    out.set(x, y + 1, z, PLAYER_BLOCK)
    return out, (x, y, z)


def _fmt_pos(d: Design, p) -> str:
    x, y, z = (float(v) for v in p)
    if d.world_origin is not None:
        ox, oy, oz = d.world_origin
        return f"world {x + ox:.0f} {y + oy:.0f} {z + oz:.0f}"
    return f"local {x:.0f} {y:.0f} {z:.0f}"


def _label(img: Image.Image, title: str, sub: str) -> Image.Image:
    font = ImageFont.load_default()
    out = Image.new("RGB", (img.width, img.height + 30), (24, 26, 31))
    out.paste(img, (0, 30))
    dr = ImageDraw.Draw(out)
    dr.text((6, 3), title, fill=(235, 235, 235), font=font)
    dr.text((6, 16), sub, fill=(160, 165, 175), font=font)
    return out


def contact_sheet(d: Design, palette: textures.Palette | None = None, tile: tuple[int, int] = (420, 262),
                  direction: str | None = None, iso_png: bytes | None = None) -> tuple[bytes, dict]:
    """Six views in one image: first reveal, approach, threshold, inside, far silhouette, overview.
    direction: compass point the player approaches FROM (s, se, e, ...). Default: the side the door opens
    to, unless terrain hides most of the build from there; then the side where the least of it is hidden."""
    d, marker = with_player(d)
    sc = _Scene(d, palette)
    tw, th = tile
    lo, hi = _build_box(sc)
    size = hi - lo + 1
    r = max(size[0], size[2]) / 2 + 1
    far = max(2.6 * r, 20.0)
    info: dict = {"views": []}
    info["player_marker"] = ({"pos": list(marker), "note": "the red 2-block column by the door or approach is a "
                                                          "player (1.8 blocks tall) for scale"} if marker else
                             {"pos": None, "note": "nowhere to stand beside the build, so no player marker"})
    doors = find_doors(d, sc)

    # 1. pick the approach direction by visibility: the share of the build that terrain does NOT hide,
    #    so a small build far away is not mistaken for a hidden one.
    alone = _Scene(Design(name=d.name, data=np.where(sc.build, d.data, 0), palette=d.palette), palette)
    scores, shares = {}, {}
    for k in _COMPASS:
        cam = _cam_from(sc, lo, hi, k, far, width=96, height=60)
        seen = render_eye(d, cam, shadows=False, fog=False, scene=sc).build_fraction
        unblocked = render_eye(d, cam, shadows=False, fog=False, scene=alone).build_fraction
        scores[k] = seen / unblocked if unblocked > 0 else 0.0
        shares[k] = seen
    door_side = None
    if doors:
        ox, _, oz = doors[0]["outside"]
        door_side = next(k for k, v in _COMPASS.items() if v == (ox, oz))
    if direction:
        direction = direction.lower()
        if direction not in _COMPASS:
            raise ValueError(f"direction must be one of {list(_COMPASS)}")
    elif door_side and scores[door_side] >= 0.25:
        direction = door_side
    else:
        direction = max(scores, key=lambda k: (round(scores[k], 2), shares[k]))
        if door_side:
            info.setdefault("warnings", []).append(
                f"the door opens to the {door_side.upper()} but terrain hides {1 - scores[door_side]:.0%} of the "
                f"build from there; approach views come from {direction.upper()}")
    info["approach_from"] = direction
    info["visibility_by_direction"] = {k: round(v, 3) for k, v in scores.items()}
    lift = 0.0
    if scores[direction] < 0.15:
        lift = 10.0
        info.setdefault("warnings", []).append(
            f"from eye level terrain hides most of the build from every side (best: {scores[direction]:.0%} "
            "visible); reveal/approach views are lifted 10 blocks")

    tiles = []

    def add(title: str, cam: Camera, **kw):
        res = render_eye(d, cam, scene=sc, **kw)
        sub = f"cam {_fmt_pos(d, cam.pos)}  fov {cam.fov:.0f}  build {res.build_fraction:.0%} of view"
        tiles.append(_label(res.image, title, sub))
        info["views"].append({"view": title, "camera": [round(v, 1) for v in cam.pos],
                              "target": [round(v, 1) for v in cam.target], "build_share": round(res.build_fraction, 3)})

    add(f"1 First reveal (from {direction.upper()}, {far:.0f} blocks)",
        _cam_from(sc, lo, hi, direction, far, lift, width=tw, height=th))
    near = max(1.3 * r, 9.0)
    add(f"2 Approach (from {direction.upper()}, {near:.0f} blocks)",
        _cam_from(sc, lo, hi, direction, near, lift, width=tw, height=th))

    info["doors"] = [{"pos": dr["pos"], "outside": dr["outside"]} for dr in doors]
    if doors:
        dr = doors[0]
        x, y, z = dr["pos"]
        ox, _, oz = dr["outside"]
        spot = None
        for k in (5, 4, 3, 2):
            cx, cz = x + 0.5 + ox * k, z + 0.5 + oz * k
            foot = _foot_level(sc, cx, cz, y)
            if abs(foot - y) <= 1:
                spot = (k, cx, foot, cz)
                break
        if spot is None:
            cx, cz = x + 0.5 + ox * 4, z + 0.5 + oz * 4
            drop = y - _foot_level(sc, cx, cz, y)
            info.setdefault("warnings", []).append(
                f"no ground to stand on in front of the door at {_fmt_pos(d, (x, y, z))}: the ground 4 blocks out "
                f"is {drop:+.0f} blocks from the door sill. Threshold view hovers at door height.")
            spot = (4, cx, float(y), cz)
        k, cx, foot, cz = spot
        add(f"3 Threshold ({k} blocks out from the door)",
            Camera((cx, foot + EYE, cz), (x + 0.5, y + 1.0, z + 0.5), width=tw, height=th))
        ix, iz = x + 0.5 - ox * 1.0, z + 0.5 - oz * 1.0
        add("4 Inside (just past the door)",
            Camera((ix, y + EYE, iz), (ix - ox * 8, y + 1.2, iz - oz * 8), fov=85, width=tw, height=th))
    else:
        info["note"] = "no door found in the build: threshold and inside views fall back to closer outside views"
        add("3 Close-up (no door found)",
            _cam_from(sc, lo, hi, direction, max(r * 0.9, 6.0), lift, width=tw, height=th))
        opp = {"n": "s", "s": "n", "e": "w", "w": "e", "ne": "sw", "sw": "ne", "nw": "se", "se": "nw"}[direction]
        add(f"4 Back side (from {opp.upper()})", _cam_from(sc, lo, hi, opp, near, lift, width=tw, height=th))

    sil_dist = max(4 * r, 32.0)
    add(f"5 Silhouette ({sil_dist:.0f} blocks, roof height, build black)",
        _cam_from(sc, lo, hi, direction, sil_dist, lift, min_eye=hi[1] + 3, width=tw, height=th), silhouette=True)

    if iso_png is not None:
        iso = Image.open(io.BytesIO(iso_png)).convert("RGB")
        iso.thumbnail((tw, th))
        canvas = Image.new("RGB", (tw, th), (24, 26, 31))
        canvas.paste(iso, ((tw - iso.width) // 2, (th - iso.height) // 2))
        tiles.append(_label(canvas, "6 Overview (iso, terrain greyed)", "flat colours, for layout"))
    else:
        corner = max(("se", "sw", "ne", "nw"), key=lambda k: (round(scores[k], 2), shares[k]))
        cam = overview_camera(sc, lo, hi, corner, tw, th)
        res = render_eye(d, cam, fog=False, scene=_Scene(d, palette, highlight_build=True))
        tiles.append(_label(res.image, f"6 Overview (iso from {corner.upper()}, terrain greyed)",
                            f"build x{lo[0]:.0f}-{hi[0]:.0f} y{lo[1]:.0f}-{hi[1]:.0f} z{lo[2]:.0f}-{hi[2]:.0f}"))
        info["views"].append({"view": f"6 Overview (iso from {corner.upper()})", "corner": corner,
                              "build_share": round(res.build_fraction, 3)})

    cols = 3
    rows = math.ceil(len(tiles) / cols)
    W, H = tiles[0].width, tiles[0].height
    sheet = Image.new("RGB", (cols * W + (cols - 1) * 4, rows * H + (rows - 1) * 4), (12, 13, 16))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * (W + 4), (i // cols) * (H + 4)))
    buf = io.BytesIO()
    sheet.save(buf, format="PNG", optimize=True)
    info["palette_source"] = (palette or textures.current).source or "approximate flat colours (no client jar found)"
    return buf.getvalue(), info


def to_png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()
