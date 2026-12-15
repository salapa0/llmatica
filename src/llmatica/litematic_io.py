"""Read and write .litematic files (gzipped NBT) with numpy and nbtlib, with our own version stamps."""

from __future__ import annotations

import gzip
import math
import time
from pathlib import Path

import nbtlib
import numpy as np
from nbtlib.tag import Compound, Int, IntArray, List, Long, LongArray, String

from . import blocks
from . import design as design_mod
from .design import Design
from .versions import VersionStamps

SOFTWARE = "LLMatica"


def _entry_to_str(e: Compound) -> str:
    """A legacy {Name, Properties} palette entry -> a block string."""
    return blocks.fmt(str(e["Name"]), {str(k): str(v) for k, v in (e.get("Properties") or {}).items()})


def _str_to_entry(s: str) -> Compound:
    bid, props = blocks.parse(s)
    out = Compound({"Name": String(bid)})
    if props:
        out["Properties"] = Compound({k: String(v) for k, v in props.items()})
    return out


# ---------------------------------------------------------------- palette encodings

def _entry_to_legacy(e) -> Compound:
    """Any block-state NBT shape -> {Name, Properties} (what load() reads)."""
    if isinstance(e, String) or isinstance(e, str):
        return Compound({"Name": String(str(e))})
    if "Name" in e:
        return e
    if "id" in e:
        out = Compound({"Name": String(str(e["id"]))})
        if "properties" in e and len(e["properties"]):
            out["Properties"] = Compound({k: String(str(v)) for k, v in e["properties"].items()})
        return out
    if "" in e:  # a string wrapped inside a mixed list
        return Compound({"Name": String(str(e[""]))})
    raise ValueError(f"Unrecognised block state entry in palette: {e!r}")


def _entry_to_modern(e: Compound) -> Compound:
    out = Compound({"id": String(str(e["Name"]))})
    if "Properties" in e and len(e["Properties"]):
        out["properties"] = Compound({k: String(str(v)) for k, v in e["Properties"].items()})
    return out


def detect_palette_format(root: Compound) -> str:
    for reg in root.get("Regions", {}).values():
        for e in reg.get("BlockStatePalette", []):
            if isinstance(e, String) or "id" in e or "" in e:
                return "modern"
            if "Name" in e:
                return "legacy"
    return "legacy"


def _convert_palettes(root: Compound, to: str) -> None:
    for reg in root.get("Regions", {}).values():
        pal = reg.get("BlockStatePalette")
        if pal is None:
            continue
        legacy = [_entry_to_legacy(e) for e in pal]
        reg["BlockStatePalette"] = List[Compound](legacy if to == "legacy" else [_entry_to_modern(e) for e in legacy])


MAX_SIDE = design_mod.MAX_SIDE  # same limit as a design


# ---------------------------------------------------------------- block state bit arrays
# Litematica packs palette indices tightly into 64-bit longs (an entry may span two longs), in index
# order (y * length + z) * width + x. Doing this one cell at a time in Python takes minutes on a
# 1000-wide plot; these do it with numpy.

def nbits_for(palette_len: int) -> int:
    return max(2, math.ceil(math.log2(max(palette_len, 1))))


CHUNK = 1 << 22  # entries per numpy pass: bounds the temporary arrays (~6 x 32 MB) on huge regions


def _bit_positions(i0: int, i1: int, nbits: int):
    start = np.arange(i0, i1, dtype=np.uint64) * np.uint64(nbits)
    return (start >> np.uint64(6)).astype(np.int64), start & np.uint64(63)


def pack_states(values: np.ndarray, nbits: int) -> np.ndarray:
    """Flat palette indices -> the signed 64-bit longs of a Litematica BlockStates array."""
    v = np.asarray(values).ravel()
    n_longs = (len(v) * nbits + 63) // 64
    out = np.zeros(n_longs + 1, dtype=np.uint64)  # +1: spill room for the last entry
    for i0 in range(0, len(v), CHUNK):
        i1 = min(len(v), i0 + CHUNK)
        val = v[i0:i1].astype(np.uint64)
        word, off = _bit_positions(i0, i1, nbits)
        np.bitwise_or.at(out, word, val << off)
        spill = off + np.uint64(nbits) > np.uint64(64)
        np.bitwise_or.at(out, word[spill] + 1, val[spill] >> (np.uint64(64) - off[spill]))
    return out[:n_longs].view(np.int64)


def unpack_states(longs, size: int, nbits: int) -> np.ndarray:
    """The inverse of pack_states: `size` palette indices as uint16."""
    if nbits > 16:
        raise ValueError(f"palette needs {nbits} bits per block; at most 16 are supported")
    a = np.zeros(len(longs) + 1, dtype=np.uint64)
    a[:len(longs)] = np.asarray(longs, dtype=np.int64).view(np.uint64)
    out = np.empty(size, dtype=np.uint16)
    mask = np.uint64((1 << nbits) - 1)
    for i0 in range(0, size, CHUNK):
        i1 = min(size, i0 + CHUNK)
        word, off = _bit_positions(i0, i1, nbits)
        val = a[word] >> off
        spill = off + np.uint64(nbits) > np.uint64(64)
        val[spill] |= a[word[spill] + 1] << (np.uint64(64) - off[spill])
        out[i0:i1] = val & mask
    return out


def _check_size(root: Compound) -> None:
    """Reject regions too big to hold, from the raw NBT, before their block arrays are allocated."""
    regions = root.get("Regions") or {}
    lo, hi = [None] * 3, [None] * 3
    total = 0
    for rname, r in regions.items():
        pos, size = r.get("Position") or {}, r.get("Size") or {}
        dims = [abs(int(size.get(k, 0))) for k in "xyz"]
        if all(1 <= v <= MAX_SIDE for v in dims):
            cells = dims[0] * dims[1] * dims[2]
            total += cells
            pal = r.get("BlockStatePalette")
            have = len(r["BlockStates"]) if "BlockStates" in r else 0
            want = (cells * nbits_for(len(pal) if pal is not None else 0) + 63) // 64
            if have != want:
                raise ValueError(f"Region {rname!r}: BlockStates holds {have} longs, its size and palette need "
                                 f"{want}; the file is damaged")
        for i, k in enumerate("xyz"):
            p, n = int(pos.get(k, 0)), int(size.get(k, 0))
            if not 1 <= abs(n) <= MAX_SIDE:
                raise ValueError(f"Region {rname!r} is {abs(n)} blocks along {k}; at most {MAX_SIDE} is supported")
            a, b = (p, p + n - 1) if n > 0 else (p + n + 1, p)
            lo[i] = a if lo[i] is None else min(lo[i], a)
            hi[i] = b if hi[i] is None else max(hi[i], b)
    for i, k in enumerate("xyz"):
        if lo[i] is not None and hi[i] - lo[i] + 1 > MAX_SIDE:
            raise ValueError(f"The regions together span {hi[i] - lo[i] + 1} blocks along {k}; at most {MAX_SIDE} "
                             "is supported")
    if lo[0] is not None:
        design_mod.check_dims(*(hi[i] - lo[i] + 1 for i in range(3)))
    if total > design_mod.MAX_CELLS:
        raise ValueError(f"The regions hold {total:,} cells in all; the budget is {design_mod.MAX_CELLS:,} cells")


class _Reg:
    """One region read straight from NBT, block array unpacked with numpy (the parts load() uses)."""

    def __init__(self, r: Compound):
        p, n = [int(r["Position"][k]) for k in "xyz"], [int(r["Size"][k]) for k in "xyz"]
        self._lo = [a if m > 0 else a + m + 1 for a, m in zip(p, n)]
        w, h, l = (abs(m) for m in n)
        self._hi = [lo + m - 1 for lo, m in zip(self._lo, (w, h, l))]
        self.palette = [_entry_to_str(e) for e in r["BlockStatePalette"]]
        self._dims, self._states = (w, h, l), r["BlockStates"]
        self.tile_entities = list(r.get("TileEntities", []))
        self.entities = list(r.get("Entities", []))

    @property
    def _Region__blocks(self) -> np.ndarray:
        """Unpacked on use, so load() holds one region's array at a time. (w, h, l), min corner first."""
        w, h, l = self._dims
        return unpack_states(self._states, w * h * l, nbits_for(len(self.palette))).reshape(h, l, w).transpose(2, 0, 1)

    def min_schem_x(self): return self._lo[0]  # noqa: E704
    def max_schem_x(self): return self._hi[0]  # noqa: E704
    def min_schem_y(self): return self._lo[1]  # noqa: E704
    def max_schem_y(self): return self._hi[1]  # noqa: E704
    def min_schem_z(self): return self._lo[2]  # noqa: E704
    def max_schem_z(self): return self._hi[2]  # noqa: E704


class _Schem:
    def __init__(self, root: Compound):
        meta = root.get("Metadata", {})
        self.name = str(meta.get("Name", ""))
        self.mc_version = int(root["MinecraftDataVersion"])
        self.lm_version = int(root["Version"])
        self.lm_subversion = int(root.get("SubVersion", 0))
        self.regions = {str(k): _Reg(v) for k, v in root["Regions"].items()}

    @classmethod
    def from_nbt(cls, root: Compound) -> "_Schem":
        return cls(root)


def _load_schematic(path: str | Path) -> tuple[_Schem, str]:
    root = nbtlib.load(str(path))
    _check_size(root)
    fmt = detect_palette_format(root)
    _convert_palettes(root, "legacy")
    return _Schem.from_nbt(root), fmt


def read_stamps(path: str | Path) -> VersionStamps:
    root = nbtlib.load(str(path))
    return VersionStamps(
        minecraft_data_version=int(root["MinecraftDataVersion"]),
        litematic_version=int(root["Version"]),
        litematic_subversion=int(root.get("SubVersion", 0)),
        palette_format=detect_palette_format(root),
        source=f"calibrated from {Path(path).name}",
    )


def load(path: str | Path, name: str | None = None, as_site: bool = False,
         world_origin: tuple[int, int, int] | None = None) -> Design:
    """Load every region of a schematic into one dense design (schematic-space coordinates)."""
    path = Path(path)
    schem, pal_fmt = _load_schematic(path)
    regions = list(schem.regions.items())
    if not regions:
        raise ValueError("Schematic has no regions")
    mins = [min(r.min_schem_x(), r.max_schem_x()) for _, r in regions], \
           [min(r.min_schem_y(), r.max_schem_y()) for _, r in regions], \
           [min(r.min_schem_z(), r.max_schem_z()) for _, r in regions]
    maxs = [max(r.min_schem_x(), r.max_schem_x()) for _, r in regions], \
           [max(r.min_schem_y(), r.max_schem_y()) for _, r in regions], \
           [max(r.min_schem_z(), r.max_schem_z()) for _, r in regions]
    lo = [min(m) for m in mins]
    hi = [max(m) for m in maxs]
    size = [hi[i] - lo[i] + 1 for i in range(3)]
    d = Design(name=name or schem.name or path.stem, data=np.zeros(size, dtype=design_mod.DTYPE))
    d.stamps = VersionStamps(int(schem.mc_version), int(schem.lm_version), int(schem.lm_subversion),
                             palette_format=pal_fmt, source=f"from {path.name}")
    dropped_te = dropped_ent = 0
    for rname, r in regions:
        pal = [d.index_of(bs) for bs in r.palette]
        remap = np.array(pal, dtype=np.uint32)
        arr = r._Region__blocks  # (|w|, |h|, |l|) in storage order, min corner first
        sx = min(r.min_schem_x(), r.max_schem_x()) - lo[0]
        sy = min(r.min_schem_y(), r.max_schem_y()) - lo[1]
        sz = min(r.min_schem_z(), r.max_schem_z()) - lo[2]
        sub = remap[np.asarray(arr)]
        target = d.data[sx:sx + sub.shape[0], sy:sy + sub.shape[1], sz:sz + sub.shape[2]]
        nonair = sub != 0
        target[nonair] = sub[nonair]
        dropped_te += len(r.tile_entities)
        dropped_ent += len(r.entities)
    d.compact()
    if as_site:
        d.mark_as_terrain()
    d.world_origin = world_origin
    if len(regions) > 1:
        d.notes.append(f"Merged {len(regions)} regions into one: {', '.join(n for n, _ in regions)}")
    if dropped_te or dropped_ent:
        d.notes.append(
            f"Ignored {dropped_te} block entities (chest contents, sign text...) and {dropped_ent} entities; "
            "re-saving this design will not keep them."
        )
    return d


def to_nbt(d: Design, stamps: VersionStamps, author: str = SOFTWARE, description: str = "") -> Compound:
    """The whole .litematic as NBT: one region named after the design, legacy {Name, Properties} palette
    (converted on save if the stamps ask for the modern one)."""
    w, h, l = d.size
    used = [int(i) for i in np.unique(d.data)]
    if 0 not in used:
        used = [0] + used
    remap = np.zeros(len(d.palette), dtype=np.uint32)
    for new, old in enumerate(used):
        remap[old] = new
    flat = remap[d.data].transpose(1, 2, 0).ravel()  # (y, z, x) order
    region = Compound({
        "Position": Compound({"x": Int(0), "y": Int(0), "z": Int(0)}),
        "Size": Compound({"x": Int(w), "y": Int(h), "z": Int(l)}),
        "BlockStatePalette": List[Compound]([_str_to_entry(d.palette[i]) for i in used]),
        "Entities": List[Compound]([]),
        "TileEntities": List[Compound]([]),
        "PendingBlockTicks": List[Compound]([]),
        "PendingFluidTicks": List[Compound]([]),
        "BlockStates": LongArray(pack_states(flat, nbits_for(len(used)))),
    })
    now = Long(int(time.time() * 1000))
    meta = Compound({
        "EnclosingSize": Compound({"x": Int(w), "y": Int(h), "z": Int(l)}),
        "Author": String(author), "Description": String(description), "Name": String(d.name),
        "Software": String(SOFTWARE), "RegionCount": Int(1), "TimeCreated": now, "TimeModified": now,
        "TotalBlocks": Int(int(np.count_nonzero(flat))), "TotalVolume": Int(w * h * l),
        "PreviewImageData": IntArray([]),
    })
    return Compound({"Version": Int(stamps.litematic_version), "SubVersion": Int(stamps.litematic_subversion),
                     "MinecraftDataVersion": Int(stamps.minecraft_data_version), "Metadata": meta,
                     "Regions": Compound({d.name: region})})


def export_view(d: Design, mode: str = "auto", crop: bool = False) -> tuple[Design, tuple[int, int, int], str]:
    """Pick what goes into the file. Returns (design to write, offset of its (0,0,0) in d, mode used).
    auto: 'merged' when the design has terrain, else 'all'.
    merged/all: everything (site + build). Cells dug out are air, so Litematica flags the real blocks
      there as extra blocks to remove, and untouched terrain simply matches the world.
    build: only placed blocks; everything else is air (smaller file, dug-out cells not marked)."""
    if mode == "auto":
        mode = "merged" if d.terrain is not None else "all"
    if mode in ("merged", "all"):
        view = d
    elif mode == "build":
        view = d.build_view()
        view.name = d.name
    else:
        raise ValueError("mode must be auto, merged, all or build")
    offset = (0, 0, 0)
    if crop:
        mask = d.changed_mask() if mode == "build" else view.data != 0
        nz = np.argwhere(mask)
        if nz.size:
            lo, hi = nz.min(axis=0), nz.max(axis=0) + 1
            view = Design(name=d.name, data=view.data[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].copy(),
                          palette=list(view.palette))
            offset = (int(lo[0]), int(lo[1]), int(lo[2]))
    return view, offset, mode


def save(d: Design, path: str | Path, stamps: VersionStamps, author: str = SOFTWARE,
         description: str = "") -> Path:
    path = Path(path)
    root = to_nbt(d, stamps, author, description)
    _convert_palettes(root, stamps.palette_format)
    with open(path, "xb") as raw, gzip.GzipFile(fileobj=raw, mode="wb") as f:  # "x": never overwrite
        nbtlib.File(root).write(f, byteorder="big")
    return path
