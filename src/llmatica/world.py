"""Read terrain straight from a Minecraft Java world save (Anvil .mca region files).

SAFETY: this module never writes to, renames, or locks anything in a save. Every region file it needs is
first copied (plain shared read) into a private temp folder and parsed from there, so it works while the
game is running. The copy is deleted afterwards.

Format notes (checked against the user's 26.3 world, DataVersion 5023):
- Regions live in ``<world>/dimensions/minecraft/<dim>/region/r.X.Z.mca`` (26.x layout). The older
  ``<world>/region``, ``DIM-1/region``, ``DIM1/region`` layout is used as a fallback.
- Region file: 4 KiB location table (3-byte sector offset + 1-byte sector count per chunk), 4 KiB
  timestamps, then chunks: 4-byte length, 1-byte compression (1 gzip, 2 zlib, 3 none, 4 LZ4; +128 means
  the chunk is in an external ``c.X.Z.mcc`` file), then NBT.
- Chunk NBT (1.18+): ``xPos``, ``zPos``, ``yPos``, ``Status``, ``sections[]`` with ``Y`` and
  ``block_states`` {``palette``, ``data``: LongArray}. In 26.3 a palette entry is a plain string
  (``"minecraft:stone"``, inside mixed lists wrapped as ``{"": "minecraft:stone"}``) or
  ``{"id", "properties"}``; older versions use ``{"Name", "Properties"}``. All are accepted.
  ``data`` is missing when the
  palette has one entry. Indices use max(4, bits for palette) bits, packed low-to-high, no spanning
  across longs, order y*256 + z*16 + x.
"""

from __future__ import annotations

import gzip
import io
import shutil
import struct
import tempfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import blocks, env
from .design import Design

MAX_COLUMNS = 256 * 256  # horizontal area cap per read
MAX_CELLS = 24_000_000  # ~96 MB of uint32
MAX_SIDE = 1024  # same limit as a design (design.MAX_SIDE); checked before anything is allocated
# Minecraft's own limits (min_y >= -2032, height <= 4064) in section units; anything outside is damage.
MIN_SECTION_Y, MAX_SECTION_Y = -127, 126

DIMENSIONS = {
    "overworld": ("dimensions/minecraft/overworld/region", "region"),
    "the_nether": ("dimensions/minecraft/the_nether/region", "DIM-1/region"),
    "the_end": ("dimensions/minecraft/the_end/region", "DIM1/region"),
}
_DIM_ALIASES = {"nether": "the_nether", "end": "the_end", "minecraft:overworld": "overworld",
                "minecraft:the_nether": "the_nether", "minecraft:the_end": "the_end"}


# ---------------------------------------------------------------- NBT (read-only, minimal)

class _Reader:
    __slots__ = ("b", "i")

    def __init__(self, b: bytes) -> None:
        self.b = b
        self.i = 0

    def take(self, n: int) -> bytes:
        j = self.i + n
        if j > len(self.b):
            raise ValueError("Truncated NBT")
        out = self.b[self.i:j]
        self.i = j
        return out

    def unpack(self, fmt: str):
        s = struct.calcsize(fmt)
        v = struct.unpack_from(fmt, self.b, self.i)
        self.i += s
        return v[0]

    def string(self) -> str:
        n = self.unpack(">H")
        return self.take(n).decode("utf-8", "replace")


def _payload(r: _Reader, tag: int):
    if tag == 1:
        return r.unpack(">b")
    if tag == 2:
        return r.unpack(">h")
    if tag == 3:
        return r.unpack(">i")
    if tag == 4:
        return r.unpack(">q")
    if tag == 5:
        return r.unpack(">f")
    if tag == 6:
        return r.unpack(">d")
    if tag == 7:
        n = r.unpack(">i")
        return r.take(n)
    if tag == 8:
        return r.string()
    if tag == 9:
        sub = r.unpack(">b")
        n = r.unpack(">i")
        return [_payload(r, sub) for _ in range(max(n, 0))]
    if tag == 10:
        out = {}
        while True:
            t = r.unpack(">b")
            if t == 0:
                return out
            name = r.string()
            out[name] = _payload(r, t)
    if tag == 11:
        n = r.unpack(">i")
        return np.frombuffer(r.take(4 * n), dtype=">i4")
    if tag == 12:
        n = r.unpack(">i")
        return np.frombuffer(r.take(8 * n), dtype=">i8")
    raise ValueError(f"Unknown NBT tag {tag}")


def parse_nbt(data: bytes) -> dict:
    """Parse an uncompressed NBT blob whose root is a compound. Returns the root's contents."""
    r = _Reader(data)
    tag = r.unpack(">b")
    if tag != 10:
        raise ValueError("NBT root is not a compound")
    r.string()  # root name (empty in chunks)
    return _payload(r, 10)


# ---------------------------------------------------------------- region files

def _decompress(kind: int, raw: bytes) -> bytes:
    if kind == 1:
        return gzip.decompress(raw)
    if kind == 2:
        return zlib.decompress(raw)
    if kind == 3:
        return raw
    if kind == 4:
        try:
            import lz4.block  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - depends on optional dep
            raise ValueError("This world uses LZ4 chunk compression; install the 'lz4' package") from exc
        return _lz4_java_block(raw, lz4.block)
    raise ValueError(f"Unsupported chunk compression type {kind}")


def _lz4_java_block(raw: bytes, lz4block) -> bytes:
    """Minecraft's LZ4 option uses the lz4-java block stream format ('LZ4Block' magic headers)."""
    out = io.BytesIO()
    i = 0
    while i < len(raw):
        if raw[i:i + 8] != b"LZ4Block":
            raise ValueError("Bad LZ4 block stream")
        token = raw[i + 8]
        comp_len, dec_len = struct.unpack_from("<ii", raw, i + 9)
        body = raw[i + 21:i + 21 + comp_len]
        i += 21 + comp_len
        method = token & 0xF0
        if dec_len == 0:
            break
        out.write(body if method == 0x10 else lz4block.decompress(body, uncompressed_size=dec_len))
    return out.getvalue()


@dataclass
class RegionFile:
    """A region file already copied somewhere safe. ``path`` must not be inside a save."""

    path: Path
    data: bytes = field(repr=False, default=b"")

    def __post_init__(self) -> None:
        if not self.data:
            self.data = self.path.read_bytes()

    def chunk_nbt(self, cx: int, cz: int) -> dict | None:
        """Chunk NBT for absolute chunk coords, or None if the chunk was never generated."""
        if len(self.data) < 8192:
            return None
        idx = (cx & 31) + (cz & 31) * 32
        loc = struct.unpack_from(">I", self.data, idx * 4)[0]
        offset, count = loc >> 8, loc & 0xFF
        if offset == 0 or count == 0:
            return None
        start = offset * 4096
        if start + 5 > len(self.data):
            raise ValueError(f"Chunk {cx},{cz} points past the end of {self.path.name}")
        length = struct.unpack_from(">I", self.data, start)[0]
        kind = self.data[start + 4]
        if kind & 0x80:
            ext = self.path.with_name(f"c.{cx}.{cz}.mcc")
            if not ext.exists():
                raise ValueError(f"Chunk {cx},{cz} is stored externally but {ext.name} is missing")
            raw = ext.read_bytes()
            kind &= 0x7F
        else:
            raw = self.data[start + 5:start + 4 + length]
        return parse_nbt(_decompress(kind, raw))


def unpack_states(longs: np.ndarray, palette_len: int) -> np.ndarray:
    """4096 palette indices (y*256 + z*16 + x order) from a block_states LongArray."""
    bits = max(4, int(palette_len - 1).bit_length())
    per = 64 // bits
    need = -(-4096 // per)
    u = np.asarray(longs).astype(">i8").view(">u8").astype(np.uint64)
    if len(u) != need:
        raise ValueError(f"block_states has {len(u)} longs, expected {need} for {palette_len} states")
    shifts = (np.arange(per, dtype=np.uint64) * np.uint64(bits))
    vals = (u[:, None] >> shifts[None, :]) & np.uint64((1 << bits) - 1)
    out = vals.reshape(-1)[:4096].astype(np.uint32)
    if palette_len and out.max() >= palette_len:
        raise ValueError("block_states index outside its palette")
    return out


def _state_string(entry) -> str:
    """Palette entry -> block string. Handles every shape seen so far:
    - 26.3: plain string ``"minecraft:stone"``, the same wrapped as ``{"": "minecraft:stone"}`` (NBT
      heterogeneous list), and ``{"id": ..., "properties": {...}}`` for blocks with states;
    - 1.18 to 1.21: ``{"Name": ..., "Properties": {...}}``."""
    if isinstance(entry, str):
        return blocks.fmt(entry)
    if "" in entry and len(entry) == 1:
        return _state_string(entry[""])
    name = entry.get("id") or entry.get("Name")
    if not name:
        raise ValueError(f"Unrecognised palette entry {entry!r}")
    props = entry.get("properties") or entry.get("Properties") or {}
    return blocks.fmt(str(name), {k: str(v) for k, v in props.items()})


# ---------------------------------------------------------------- locating worlds

def default_saves_dir(schematics_dir: Path | None) -> Path | None:
    given = env.get("SAVES_DIR")
    if given:
        return Path(given).expanduser()
    if schematics_dir is not None:
        return schematics_dir.parent / "saves"
    return None


def list_worlds(saves_dir: Path | None) -> list[dict]:
    if saves_dir is None or not saves_dir.is_dir():
        raise FileNotFoundError("No saves folder found. Set LLMATICA_SAVES_DIR to <instance>/saves.")
    out = []
    for p in sorted(saves_dir.iterdir()):
        if (p / "level.dat").is_file():
            dims = [d for d in DIMENSIONS if _region_dir(p, d) is not None]
            out.append({"world": p.name, "dimensions": dims})
    return out


def _world_path(world: str, saves_dir: Path | None) -> Path:
    p = Path(world).expanduser()
    if not p.is_absolute():
        if saves_dir is None:
            raise FileNotFoundError("Give an absolute world path or set LLMATICA_SAVES_DIR")
        p = saves_dir / world
    if not (p / "level.dat").is_file():
        raise FileNotFoundError(f"{p} is not a world folder (no level.dat)")
    return p


def _region_dir(world: Path, dim: str) -> Path | None:
    for rel in DIMENSIONS[dim]:
        d = world / rel
        if d.is_dir():
            return d
    return None


def _safe_copy(src: Path, dst: Path) -> None:
    """Read-only copy that tolerates the game having the file open. Never touches src's metadata."""
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        shutil.copyfileobj(fi, fo, 1 << 20)


# ---------------------------------------------------------------- the reader

@dataclass
class WorldBox:
    x1: int
    z1: int
    x2: int
    z2: int
    y1: int | None = None
    y2: int | None = None

    def __post_init__(self) -> None:
        self.x1, self.x2 = sorted((self.x1, self.x2))
        self.z1, self.z2 = sorted((self.z1, self.z2))
        if self.y1 is not None and self.y2 is not None:
            self.y1, self.y2 = sorted((self.y1, self.y2))


def read_region(world: str, box: WorldBox, name: str = "site", dimension: str = "overworld",
                saves_dir: Path | None = None, pad_below: int = 8, pad_above: int = 24) -> tuple[Design, dict]:
    """Read every block in ``box`` (world coordinates, inclusive) into a new Design.

    Design cell (0, 0, 0) is world (x1, y1, z1). When y1/y2 are not given, the height range is chosen from
    the terrain: ``pad_below`` blocks under the lowest surface up to ``pad_above`` blocks over the highest
    non-air block (capped to the world). Returns (design, report).
    """
    dim = _DIM_ALIASES.get(dimension, dimension)
    if dim not in DIMENSIONS:
        raise ValueError(f"dimension must be one of {', '.join(DIMENSIONS)}")
    wpath = _world_path(world, saves_dir)
    rdir = _region_dir(wpath, dim)
    if rdir is None:
        raise FileNotFoundError(f"No region folder for {dim} in {wpath.name}")
    W, L = box.x2 - box.x1 + 1, box.z2 - box.z1 + 1
    if W * L > MAX_COLUMNS:
        raise ValueError(f"Area {W}x{L} is too big; keep it within {MAX_COLUMNS} columns (e.g. 256x256)")
    if max(W, L) > MAX_SIDE:
        raise ValueError(f"Area {W}x{L}: each side must be at most {MAX_SIDE}")

    cx1, cx2, cz1, cz2 = box.x1 >> 4, box.x2 >> 4, box.z1 >> 4, box.z2 >> 4
    regions = {(cx >> 5, cz >> 5) for cx in range(cx1, cx2 + 1) for cz in range(cz1, cz2 + 1)}

    # Pass 1: load chunk sections (copy regions to temp, parse, drop the copies).
    chunks: dict[tuple[int, int], dict] = {}
    missing: list[list[int]] = []
    unreadable: list[list[int]] = []
    data_versions: set[int] = set()
    statuses: dict[str, int] = {}
    with tempfile.TemporaryDirectory(prefix="llmatica_world_") as tmp:
        tmpd = Path(tmp)
        for rx, rz in sorted(regions):
            src = rdir / f"r.{rx}.{rz}.mca"
            if not src.exists():
                continue
            dst = tmpd / src.name
            _safe_copy(src, dst)
            reg = RegionFile(dst)
            for cx in range(max(cx1, rx * 32), min(cx2, rx * 32 + 31) + 1):
                for cz in range(max(cz1, rz * 32), min(cz2, rz * 32 + 31) + 1):
                    try:
                        nbt = _read_chunk_retry(reg, src, dst, cx, cz)
                    except Exception:  # torn read while the game saves, or a damaged chunk
                        unreadable.append([cx, cz])
                        continue
                    if nbt is None:
                        continue
                    chunks[(cx, cz)] = nbt
                    if "DataVersion" in nbt:
                        data_versions.add(int(nbt["DataVersion"]))
                    st = str(nbt.get("Status", "?"))
                    statuses[st] = statuses.get(st, 0) + 1
    for cx in range(cx1, cx2 + 1):
        for cz in range(cz1, cz2 + 1):
            if (cx, cz) not in chunks and [cx, cz] not in unreadable:
                missing.append([cx, cz])

    # World vertical bounds from the chunks themselves.
    damaged_sections = 0
    for c in chunks.values():
        secs = c.get("sections", [])
        keep = [s for s in secs if MIN_SECTION_Y <= int(s.get("Y", 0)) <= MAX_SECTION_Y]
        damaged_sections += len(secs) - len(keep)
        c["sections"] = keep
    ys = [int(s["Y"]) for c in chunks.values() for s in c.get("sections", []) if "block_states" in s]
    if not ys:
        raise ValueError("No generated chunks in that area. Walk there in game first (and save), "
                         f"or check the coordinates. Missing chunks: {len(missing)}")
    world_min, world_max = min(ys) * 16, max(ys) * 16 + 15

    y1 = world_min if box.y1 is None else max(box.y1, world_min)
    y2 = world_max if box.y2 is None else min(box.y2, world_max)
    if y1 > y2:
        raise ValueError(f"y range is outside the world ({world_min}..{world_max})")
    H = y2 - y1 + 1
    if H > MAX_SIDE:
        raise ValueError(f"The world here is {H} blocks in height ({y1}..{y2}); give a y1/y2 range of at most "
                         f"{MAX_SIDE} blocks")

    design = Design(name=name, data=np.zeros((W, H, L), dtype=np.uint32))
    cache: dict[str, int] = {}

    def idx(state: str) -> int:
        i = cache.get(state)
        if i is None:
            i = cache[state] = design.index_of(state)
        return i

    for (cx, cz), nbt in chunks.items():
        # overlap of this chunk with the box, in world coords
        wx1, wx2 = max(box.x1, cx * 16), min(box.x2, cx * 16 + 15)
        wz1, wz2 = max(box.z1, cz * 16), min(box.z2, cz * 16 + 15)
        for sec in nbt.get("sections", []):
            bs = sec.get("block_states")
            if not bs:
                continue
            sy = int(sec["Y"]) * 16
            wy1, wy2 = max(y1, sy), min(y2, sy + 15)
            if wy1 > wy2:
                continue
            pal = bs.get("palette") or []
            if not pal:
                continue
            remap = np.array([idx(_state_string(e)) for e in pal], dtype=np.uint32)
            if len(pal) == 1 or "data" not in bs:
                if remap[0] == 0:
                    continue
                cube = np.full((16, 16, 16), remap[0], dtype=np.uint32)
            else:
                cube = remap[unpack_states(bs["data"], len(pal))].reshape(16, 16, 16).transpose(2, 0, 1)  # x,y,z
            design.data[wx1 - box.x1:wx2 - box.x1 + 1, wy1 - y1:wy2 - y1 + 1, wz1 - box.z1:wz2 - box.z1 + 1] = \
                cube[wx1 - cx * 16:wx2 - cx * 16 + 1, wy1 - sy:wy2 - sy + 1, wz1 - cz * 16:wz2 - cz * 16 + 1]

    # Auto height: crop to the interesting band.
    if box.y1 is None or box.y2 is None:
        lo, hi = _auto_band(design, pad_below, pad_above)
        if box.y1 is not None:
            lo = 0
        if box.y2 is not None:
            hi = H - 1
        design.data = design.data[:, lo:hi + 1, :].copy()
        y1, y2 = y1 + lo, y1 + hi
        H = y2 - y1 + 1
    if W * H * L > MAX_CELLS:
        raise ValueError(f"Region {W}x{H}x{L} is too big; give a smaller area or a y1/y2 range")
    if max(W, H, L) > 512:
        raise ValueError(f"Region {W}x{H}x{L}: each side must be at most 512; give a y1/y2 range")
    design.compact()

    _attach_world_info(design, (box.x1, y1, box.z1))
    report = {
        "world": wpath.name,
        "dimension": dim,
        "world_box": {"x1": box.x1, "y1": y1, "z1": box.z1, "x2": box.x2, "y2": y2, "z2": box.z2},
        "world_origin": [box.x1, y1, box.z1],
        "coordinate_note": f"design (x, y, z) = world ({box.x1} + x, {y1} + y, {box.z1} + z)",
        "chunks_read": len(chunks),
        "chunks_missing": missing[:50],
        "chunks_unreadable": unreadable[:50],
        "sections_damaged": damaged_sections,
        "data_versions": sorted(data_versions),
        "chunk_status": statuses,
    }
    notes = []
    if missing:
        notes.append(f"{len(missing)} chunk(s) not generated yet; they read as air.")
    if unreadable:
        notes.append(f"{len(unreadable)} chunk(s) could not be read (likely mid-save); retry after the "
                     "game autosaves or after pausing the game.")
    if damaged_sections:
        notes.append(f"Skipped {damaged_sections} damaged chunk section(s) with an impossible height.")
    if data_versions and max(data_versions) > 5023:
        notes.append("Chunks are newer than DataVersion 5023 (MC 26.3); format not verified for that version.")
    notes.append("Recent in-game edits only show after the game saves (pause menu or autosave).")
    report["notes"] = notes
    design.notes.append(f"Read from world {wpath.name} ({dim}), origin {report['world_origin']}")
    return design, report


def _read_chunk_retry(reg: RegionFile, src: Path, dst: Path, cx: int, cz: int) -> dict | None:
    try:
        return reg.chunk_nbt(cx, cz)
    except Exception:
        # The game may have been writing while we copied. Copy once more and retry.
        _safe_copy(src, dst)
        reg.data = dst.read_bytes()
        return reg.chunk_nbt(cx, cz)




def _auto_band(d: Design, pad_below: int, pad_above: int) -> tuple[int, int]:
    """y band from (lowest solid ground under any column - pad_below) to (highest non-air + pad_above).
    Water and lava don't count as ground, so lake and sea beds stay in the band."""
    from .terrain import classify

    W, H, L = d.size
    non_air = d.data != 0
    if not non_air.any():
        return 0, H - 1
    solid_ids = np.array([classify(b) in ("ground", "vegetation") for b in d.palette])
    solid = solid_ids[d.data]
    base = solid if solid.any() else non_air
    has = base.any(axis=1)
    ground_top = H - 1 - np.argmax(base[:, ::-1, :], axis=1)
    has_any = non_air.any(axis=1)
    top = H - 1 - np.argmax(non_air[:, ::-1, :], axis=1)
    lo = max(0, int(ground_top[has].min()) - pad_below)
    hi = min(H - 1, int(top[has_any].max()) + pad_above)
    return lo, hi


def _attach_world_info(d: Design, origin: tuple[int, int, int]) -> None:
    """Use the shared Design hooks when present (added by the integration thread)."""
    if hasattr(d, "world_origin"):
        d.world_origin = origin
    else:
        d.__dict__["world_origin"] = origin
    mark = getattr(d, "mark_as_terrain", None)
    if callable(mark):
        mark()
