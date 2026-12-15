"""In-memory voxel design: a dense numpy array of palette indices.

Coordinates are design-local: x (east), y (up), z (south), all starting at 0.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from . import blocks, materials
from .versions import VersionStamps

MAX_SIDE = 1024  # blocks per axis
MAX_CELLS = 160_000_000  # ~320 MB of uint16 per array; a site keeps two (data + terrain)
DTYPE = np.uint16  # palette index per cell
MAX_PALETTE = int(np.iinfo(DTYPE).max) + 1


def check_dims(width: int, height: int, length: int) -> None:
    """Refuse sizes before anything is allocated."""
    for v in (width, height, length):
        if not 1 <= v <= MAX_SIDE:
            raise ValueError(f"Each dimension must be between 1 and {MAX_SIDE}")
    cells = width * height * length
    if cells > MAX_CELLS:
        raise ValueError(f"{width}x{height}x{length} is {cells:,} cells; the budget is {MAX_CELLS:,} cells. "
                         "Keep the full footprint and make the height only as tall as the build needs.")


@dataclass
class Box:
    x1: int
    y1: int
    z1: int
    x2: int
    y2: int
    z2: int

    def __post_init__(self) -> None:
        self.x1, self.x2 = sorted((self.x1, self.x2))
        self.y1, self.y2 = sorted((self.y1, self.y2))
        self.z1, self.z2 = sorted((self.z1, self.z2))

    @property
    def slices(self) -> tuple[slice, slice, slice]:
        return (slice(self.x1, self.x2 + 1), slice(self.y1, self.y2 + 1), slice(self.z1, self.z2 + 1))

    @property
    def size(self) -> tuple[int, int, int]:
        return (self.x2 - self.x1 + 1, self.y2 - self.y1 + 1, self.z2 - self.z1 + 1)


@dataclass
class Design:
    name: str
    data: np.ndarray  # shape (width, height, length), uint16 palette indices
    palette: list[str] = field(default_factory=lambda: [blocks.AIR])
    stamps: VersionStamps | None = None  # set when loaded from a file
    notes: list[str] = field(default_factory=list)
    materials: dict[str, str] = field(default_factory=dict)  # "@name" -> block (see materials.py)
    # The untouched site, same shape as data (indices into the same palette). None = no terrain.
    # The build is every cell where data != terrain (new blocks, and terrain dug out to air).
    terrain: np.ndarray | None = None
    # World coordinate of cell (0, 0, 0), when known (world reader, or given by the user).
    world_origin: tuple[int, int, int] | None = None
    # Where players arrive (design-local stand spots); empty = anywhere on the plot edge. See journey.py.
    entries: list[tuple[int, int, int]] = field(default_factory=list)
    # Think-before-build state: survey, brief, variant tag, picked massing. See think.py / massing.py.
    think: dict = field(default_factory=dict)
    # Block ids allowed in new palette entries (None = anything, e.g. a file loaded as it is).
    known: frozenset[str] | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.data.dtype != DTYPE:
            self.data = self.data.astype(DTYPE)
        if self.terrain is not None and self.terrain.dtype != DTYPE:
            self.terrain = self.terrain.astype(DTYPE)

    # ------------------------------------------------------------ basics
    @classmethod
    def empty(cls, name: str, width: int, height: int, length: int) -> "Design":
        check_dims(width, height, length)
        return cls(name=name, data=np.zeros((width, height, length), dtype=DTYPE))

    @property
    def size(self) -> tuple[int, int, int]:
        return tuple(int(v) for v in self.data.shape)  # type: ignore[return-value]

    def clone(self, name: str | None = None) -> "Design":
        d = Design(name=name or self.name, data=self.data.copy(), palette=list(self.palette),
                   stamps=copy.copy(self.stamps), notes=list(self.notes), materials=dict(self.materials),
                   terrain=None if self.terrain is None else self.terrain.copy(), world_origin=self.world_origin,
                   entries=list(self.entries), think=copy.deepcopy(self.think), known=self.known)
        return d

    # ------------------------------------------------------------ terrain layer
    def mark_as_terrain(self) -> None:
        """Treat everything currently in the design as the site. Later edits become the build."""
        self.terrain = self.data.copy()

    def changed_mask(self) -> np.ndarray:
        """True where the design differs from the site (or every non-air cell when there is no site)."""
        if self.terrain is None:
            return self.data != 0
        return self.data != self.terrain

    def terrain_view(self) -> "Design":
        """A read-only Design holding just the site (or an empty one)."""
        data = self.terrain if self.terrain is not None else np.zeros_like(self.data)
        return Design(name=f"{self.name}:terrain", data=data, palette=self.palette)

    def build_view(self) -> "Design":
        """Only the build: placed blocks, everything else air."""
        return Design(name=f"{self.name}:build", data=np.where(self.changed_mask(), self.data, 0).astype(DTYPE),
                      palette=self.palette)

    def build_summary(self) -> dict:
        ch = self.changed_mask()
        placed = ch & (self.data != 0)
        dug = ch & (self.data == 0)
        idx, n = np.unique(self.data[placed], return_counts=True)
        nz = np.argwhere(ch)
        shopping: dict[str, int] = {}
        for i, c in zip(idx, n):
            b = blocks.base_id(self.palette[int(i)])
            shopping[b] = shopping.get(b, 0) + int(c)
        return {
            "placed_blocks": int(placed.sum()),
            "shopping_list": {b: f"{c} ({c // 64} stacks + {c % 64})" if c >= 64 else str(c)
                              for b, c in sorted(shopping.items(), key=lambda t: -t[1])},
            "dug_out_blocks": int(dug.sum()),
            "build_bbox": None if nz.size == 0 else [*map(int, nz.min(axis=0)), *map(int, nz.max(axis=0))],
            "materials_needed": {self.palette[int(i)]: int(c) for i, c in
                                 sorted(zip(idx, n), key=lambda t: -t[1])},
        }

    def resolve(self, block: str) -> str:
        """Normalised block string, with '@name' resolved through the design's own materials."""
        return blocks.normalize(materials.resolve(block, self.materials))

    def index_of(self, block: str) -> int:
        block = self.resolve(block)
        if blocks.is_air(block):
            block = blocks.AIR
        try:
            return self.palette.index(block)
        except ValueError:
            if self.known is not None and blocks.base_id(block) not in self.known:
                raise ValueError(blocks.unknown_message(block, self.known)) from None
            if len(self.palette) >= MAX_PALETTE:
                raise ValueError(f"more than {MAX_PALETTE} different block states in one design") from None
            self.palette.append(block)
            return len(self.palette) - 1

    def in_bounds(self, x: int, y: int, z: int) -> bool:
        w, h, l = self.size
        return 0 <= x < w and 0 <= y < h and 0 <= z < l

    def check_box(self, box: Box) -> None:
        w, h, l = self.size
        if box.x1 < 0 or box.y1 < 0 or box.z1 < 0 or box.x2 >= w or box.y2 >= h or box.z2 >= l:
            raise ValueError(
                f"Box {box} is outside the design (size {w}x{h}x{l}, valid 0..{w-1}, 0..{h-1}, 0..{l-1}). "
                "Use resize_design to grow it first."
            )

    def get(self, x: int, y: int, z: int) -> str:
        return self.palette[int(self.data[x, y, z])]

    def set(self, x: int, y: int, z: int, block: str) -> None:
        if not self.in_bounds(x, y, z):
            raise ValueError(f"({x},{y},{z}) is outside the design {self.size}")
        self.data[x, y, z] = self.index_of(block)

    def compact(self) -> None:
        """Drop unused palette entries (air always stays at index 0)."""
        used = np.unique(self.data)
        if self.terrain is not None:
            used = np.union1d(used, np.unique(self.terrain))
        keep = [0] + [int(i) for i in used if i != 0]
        remap = np.zeros(len(self.palette), dtype=np.uint32)
        for new, old in enumerate(keep):
            remap[old] = new
        self.data = remap[self.data]
        if self.terrain is not None:
            self.terrain = remap[self.terrain]
        self.palette = [self.palette[i] for i in keep]

    def resize(self, width: int, height: int, length: int,
               shift_x: int = 0, shift_y: int = 0, shift_z: int = 0) -> None:
        """Change the size; existing blocks move by the shift (blocks pushed outside are lost)."""
        if self.terrain is not None:
            t = Design(self.name, self.terrain, self.palette)
            t.resize(width, height, length, shift_x, shift_y, shift_z)
            self.terrain = t.data
        if self.world_origin is not None:
            ox, oy, oz = self.world_origin
            self.world_origin = (ox - shift_x, oy - shift_y, oz - shift_z)
        moved = ((x + shift_x, y + shift_y, z + shift_z) for x, y, z in self.entries)
        self.entries = [e for e in moved if all(0 <= v < m for v, m in zip(e, (width, height, length)))]
        check_dims(width, height, length)
        new = np.zeros((width, height, length), dtype=DTYPE)
        w, h, l = self.size
        sx0, sy0, sz0 = max(0, -shift_x), max(0, -shift_y), max(0, -shift_z)
        dx0, dy0, dz0 = max(0, shift_x), max(0, shift_y), max(0, shift_z)
        cw = min(w - sx0, width - dx0)
        ch = min(h - sy0, height - dy0)
        cl = min(l - sz0, length - dz0)
        if cw > 0 and ch > 0 and cl > 0:
            new[dx0:dx0 + cw, dy0:dy0 + ch, dz0:dz0 + cl] = self.data[sx0:sx0 + cw, sy0:sy0 + ch, sz0:sz0 + cl]
        self.data = new

    # ------------------------------------------------------------ queries
    def counts(self, include_air: bool = False) -> dict[str, int]:
        idx, n = np.unique(self.data, return_counts=True)
        out = {self.palette[int(i)]: int(c) for i, c in zip(idx, n)}
        if not include_air:
            out.pop(blocks.AIR, None)
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def bbox(self) -> Box | None:
        nz = np.argwhere(self.data != 0)
        if nz.size == 0:
            return None
        lo, hi = nz.min(axis=0), nz.max(axis=0)
        return Box(int(lo[0]), int(lo[1]), int(lo[2]), int(hi[0]), int(hi[1]), int(hi[2]))

    def layer_counts(self) -> list[int]:
        return [int(np.count_nonzero(self.data[:, y, :])) for y in range(self.size[1])]

    def summary(self) -> dict:
        bb = self.bbox()
        counts = self.counts()
        return {
            "name": self.name,
            "size": {"width_x": self.size[0], "height_y": self.size[1], "length_z": self.size[2]},
            "non_air_blocks": int(sum(counts.values())),
            "occupied_bbox": None if bb is None else [bb.x1, bb.y1, bb.z1, bb.x2, bb.y2, bb.z2],
            "block_counts": counts,
            "blocks_per_layer_y": self.layer_counts(),
            "notes": self.notes,
            "materials": self.materials,
            "has_terrain": self.terrain is not None,
            "world_origin": self.world_origin,
            **({"build": self.build_summary()} if self.terrain is not None else {}),
        }

    def layer_ascii(self, y: int) -> dict:
        """One horizontal slice as text. Rows go north->south (z), columns west->east (x)."""
        w, h, l = self.size
        if not 0 <= y < h:
            raise ValueError(f"y must be in 0..{h-1}")
        sl = self.data[:, y, :]
        used = [int(i) for i in np.unique(sl) if i != 0]
        chars = "#=+*%@&$ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
        if len(used) > len(chars):
            raise ValueError("Too many block types in this layer for an ASCII view; use render_preview")
        legend = {chars[i]: self.palette[p] for i, p in enumerate(used)}
        lookup = {p: chars[i] for i, p in enumerate(used)}
        header = "    " + "".join(str(x % 10) for x in range(w))
        rows = [header]
        for z in range(l):
            rows.append(f"{z:>3} " + "".join(lookup.get(int(sl[x, z]), ".") for x in range(w)))
        return {
            "y": y,
            "orientation": "rows = z (north at top), columns = x (west at left), '.' = air",
            "grid": "\n".join(rows),
            "legend": legend,
        }

    # ------------------------------------------------------------ edits
    def fill(self, box: Box, block: str, mode: str = "solid") -> int:
        """mode: solid | hollow (shell) | walls (sides only, no floor/roof) | outline (edges only)."""
        self.check_box(box)
        idx = self.index_of(block)
        sub = self.data[box.slices]
        mask = _shape_mask(sub.shape, mode)
        sub[mask] = idx
        return int(mask.sum())

    def clear(self, box: Box) -> int:
        self.check_box(box)
        sub = self.data[box.slices]
        n = int(np.count_nonzero(sub))
        sub[...] = 0
        return n

    def replace(self, box: Box, old: str, new: str) -> int:
        """Replace blocks. ``old`` matches by id when it has no [properties], else exactly."""
        self.check_box(box)
        old_n = self.resolve(old)
        match_exact = "[" in old_n
        targets = [i for i, b in enumerate(self.palette)
                   if (b == old_n if match_exact else blocks.base_id(b) == blocks.base_id(old_n))]
        if not targets:
            return 0
        new_idx = self.index_of(new)
        sub = self.data[box.slices]
        mask = np.isin(sub, targets)
        sub[mask] = new_idx
        return int(mask.sum())

    def place_mask(self, mask: np.ndarray, block: str, origin: tuple[int, int, int] = (0, 0, 0),
                   only_air: bool = False) -> int:
        """Stamp a boolean mask at origin, clipped to the design."""
        idx = self.index_of(block)
        ox, oy, oz = origin
        w, h, l = self.size
        mx, my, mz = mask.shape
        x0, y0, z0 = max(0, ox), max(0, oy), max(0, oz)
        x1, y1, z1 = min(w, ox + mx), min(h, oy + my), min(l, oz + mz)
        if x0 >= x1 or y0 >= y1 or z0 >= z1:
            return 0
        m = mask[x0 - ox:x1 - ox, y0 - oy:y1 - oy, z0 - oz:z1 - oz]
        sub = self.data[x0:x1, y0:y1, z0:z1]
        if only_air:
            m = m & (sub == 0)
        sub[m] = idx
        return int(m.sum())


def _shape_mask(shape: tuple[int, ...], mode: str) -> np.ndarray:
    w, h, l = shape
    x = np.arange(w)[:, None, None]
    y = np.arange(h)[None, :, None]
    z = np.arange(l)[None, None, :]
    ex = (x == 0) | (x == w - 1)
    ey = (y == 0) | (y == h - 1)
    ez = (z == 0) | (z == l - 1)
    full = np.ones(shape, dtype=bool)
    if mode == "solid":
        return full
    if mode == "hollow":
        return full & (ex | ey | ez)
    if mode == "walls":
        return full & (ex | ez)
    if mode == "outline":
        return full & ((ex & ey) | (ex & ez) | (ey & ez))
    raise ValueError("mode must be solid, hollow, walls or outline")


def diff(a: Design, b: Design) -> dict:
    """What changed from a to b. Both are padded to a common size at the origin."""
    w = max(a.size[0], b.size[0])
    h = max(a.size[1], b.size[1])
    l = max(a.size[2], b.size[2])
    pal = sorted(set(a.palette) | set(b.palette))
    if blocks.AIR in pal:
        pal.remove(blocks.AIR)
    pal = [blocks.AIR] + pal
    pos = {p: i for i, p in enumerate(pal)}

    def remap(d: Design) -> np.ndarray:
        m = np.array([pos[p] for p in d.palette], dtype=np.uint32)
        out = np.zeros((w, h, l), dtype=DTYPE)
        out[: d.size[0], : d.size[1], : d.size[2]] = m[d.data]
        return out

    A, B = remap(a), remap(b)
    changed = A != B
    added = changed & (A == 0)
    removed = changed & (B == 0)
    swapped = changed & (A != 0) & (B != 0)
    delta: dict[str, int] = {}
    for arr, sign in ((A[changed], -1), (B[changed], +1)):
        idx, n = np.unique(arr, return_counts=True)
        for i, c in zip(idx, n):
            if i != 0:
                delta[pal[int(i)]] = delta.get(pal[int(i)], 0) + sign * int(c)
    delta = {k: v for k, v in sorted(delta.items(), key=lambda kv: -abs(kv[1])) if v}
    nz = np.argwhere(changed)
    bb = None if nz.size == 0 else [*map(int, nz.min(axis=0)), *map(int, nz.max(axis=0))]
    return {
        "size_before": a.size, "size_after": b.size,
        "changed": int(changed.sum()), "added": int(added.sum()),
        "removed": int(removed.sum()), "swapped": int(swapped.sum()),
        "changed_bbox": bb, "block_count_delta": delta,
        "_masks": (added, removed, swapped),
    }
