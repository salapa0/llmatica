"""World-save reader tests on synthetic Anvil region files (no real save needed)."""

import gzip
import json
import os
import struct
import zlib

import numpy as np
import pytest

from llmatica import world
from llmatica.world import WorldBox, read_region, unpack_states

# ---------------------------------------------------------------- tiny NBT writer (test-only)


class L(list):
    """NBT list with an explicit element tag."""

    def __init__(self, tag, items):
        super().__init__(items)
        self.tag = tag


def _tag_of(v):
    if isinstance(v, bool):
        return 1
    if isinstance(v, L):
        return 9
    if isinstance(v, int):
        return 3
    if isinstance(v, str):
        return 8
    if isinstance(v, dict):
        return 10
    if isinstance(v, np.ndarray):
        return 12
    raise TypeError(v)


def _s(x):
    b = x.encode()
    return struct.pack(">H", len(b)) + b


def _payload(tag, v):
    if tag == 1:
        return struct.pack(">b", int(v))
    if tag == 3:
        return struct.pack(">i", v)
    if tag == 8:
        return _s(v)
    if tag == 9:
        return struct.pack(">bi", v.tag if v else 0, len(v)) + b"".join(_payload(v.tag, e) for e in v)
    if tag == 10:
        out = b""
        for k, e in v.items():
            t = _tag_of(e)
            out += struct.pack(">b", t) + _s(k) + _payload(t, e)
        return out + b"\x00"
    if tag == 12:
        return struct.pack(">i", len(v)) + v.astype(">i8").tobytes()
    raise TypeError(tag)


def nbt(root: dict) -> bytes:
    return b"\x0a" + _s("") + _payload(10, root)


def pack_states(indices: np.ndarray, palette_len: int) -> np.ndarray:
    bits = max(4, (palette_len - 1).bit_length())
    per = 64 // bits
    n = -(-4096 // per)
    out = np.zeros(n, dtype=np.uint64)
    for i, v in enumerate(indices.reshape(-1)):
        out[i // per] |= np.uint64(int(v)) << np.uint64((i % per) * bits)
    return out.view(np.int64)


def write_region(path, chunks: dict, compression: int = 2):
    """chunks: {(cx, cz): nbt_dict}. Writes a valid .mca."""
    header = bytearray(8192)
    body = bytearray()
    sector = 2
    for (cx, cz), root in chunks.items():
        raw = nbt(root)
        comp = {1: gzip.compress, 2: zlib.compress, 3: lambda b: b}[compression](raw)
        blob = struct.pack(">IB", len(comp) + 1, compression) + comp
        blob += b"\x00" * (-len(blob) % 4096)
        n = len(blob) // 4096
        struct.pack_into(">I", header, ((cx & 31) + (cz & 31) * 32) * 4, (sector << 8) | n)
        body += blob
        sector += n
    path.write_bytes(bytes(header) + bytes(body))


def make_chunk(cx, cz, ground_y=64, palette_style="26.3", top="minecraft:grass_block"):
    """Stone up to ground_y-1, `top` at ground_y, air above. Plus an oak_stairs at local (1, ground_y+1, 2)."""
    stairs = {"facing": "north", "half": "bottom", "shape": "straight", "waterlogged": "false"}
    styles = {
        "26.3": [{"": "minecraft:air"}, "minecraft:stone", top, {"id": "minecraft:oak_stairs", "properties": stairs}],
        "strings": ["minecraft:air", "minecraft:stone", top, "minecraft:oak_stairs"],
        "legacy": [{"Name": "minecraft:air"}, {"Name": "minecraft:stone"}, {"Name": top},
                   {"Name": "minecraft:oak_stairs", "Properties": stairs}],
    }
    pal = styles[palette_style]
    sections = []
    for sy in range(-4, 20):
        cube = np.zeros((16, 16, 16), dtype=np.uint32)  # y, z, x
        for ly in range(16):
            wy = sy * 16 + ly
            if wy < ground_y:
                cube[ly] = 1
            elif wy == ground_y:
                cube[ly] = 2
        if sy * 16 <= ground_y + 1 < sy * 16 + 16:
            cube[ground_y + 1 - sy * 16, 2, 1] = 3
        uniq = np.unique(cube)
        if len(uniq) == 1:
            bs = {"palette": L(10 if isinstance(pal[int(uniq[0])], dict) else 8, [pal[int(uniq[0])]])}
        else:
            # heterogeneous palette: wrap strings into {"": s} like Minecraft does for mixed lists
            entries = list(pal)
            if any(isinstance(e, dict) for e in entries):
                entries = [e if isinstance(e, dict) else {"": e} for e in entries]
                tag = 10
            else:
                tag = 8
            bs = {"palette": L(tag, entries), "data": pack_states(cube, len(entries))}
        sections.append({"Y": sy, "block_states": bs})
    return {"DataVersion": 5023, "xPos": cx, "zPos": cz, "yPos": -4, "Status": "minecraft:full",
            "sections": L(10, sections)}


@pytest.fixture()
def saves(tmp_path):
    w = tmp_path / "saves" / "Test World"
    rdir = w / "dimensions" / "minecraft" / "overworld" / "region"
    rdir.mkdir(parents=True)
    (w / "level.dat").write_bytes(gzip.compress(nbt({"Data": {"DataVersion": 5023}})))
    # chunks (0,0),(1,0) in r.0.0 ; chunk (-1,0) in r.-1.0 with higher ground
    write_region(rdir / "r.0.0.mca", {(0, 0): make_chunk(0, 0, 64), (1, 0): make_chunk(1, 0, 64, "legacy")})
    write_region(rdir / "r.-1.0.mca", {(-1, 0): make_chunk(-1, 0, 70, "strings", top="minecraft:sand")})
    return tmp_path / "saves"


# ---------------------------------------------------------------- tests

def test_unpack_roundtrip_various_bit_widths():
    rng = np.random.default_rng(1)
    for n in (2, 16, 17, 33, 300):
        idx = rng.integers(0, n, 4096).astype(np.uint32)
        assert np.array_equal(unpack_states(pack_states(idx, n), n), idx)


@pytest.mark.parametrize("entry,expected", [
    ("minecraft:bedrock", "minecraft:bedrock"),
    ({"": "minecraft:stone"}, "minecraft:stone"),
    ({"id": "minecraft:oak_log", "properties": {"axis": "y"}}, "minecraft:oak_log[axis=y]"),
    ({"Name": "minecraft:oak_log", "Properties": {"axis": "x"}}, "minecraft:oak_log[axis=x]"),
    ({"Name": "minecraft:dirt"}, "minecraft:dirt"),
])
def test_all_palette_shapes(entry, expected):
    assert world._state_string(entry) == expected


def test_reads_blocks_in_world_coords(saves):
    d, rep = read_region("Test World", WorldBox(0, 0, 31, 15, 60, 70), saves_dir=saves)
    assert d.size == (32, 11, 16)
    assert rep["world_origin"] == [0, 60, 0]
    assert rep["data_versions"] == [5023]
    oy = 60
    assert d.get(5, 63 - oy, 5) == "minecraft:stone"
    assert d.get(5, 64 - oy, 5) == "minecraft:grass_block"
    assert d.get(5, 65 - oy, 5) == "minecraft:air"
    # stairs at local (1, 65, 2) in both chunks, from 26.3 {id, properties} and legacy {Name, Properties}
    st = "minecraft:oak_stairs[facing=north,half=bottom,shape=straight,waterlogged=false]"
    assert d.get(1, 65 - oy, 2) == st
    assert d.get(17, 65 - oy, 2) == st
    assert getattr(d, "world_origin") == (0, 60, 0)


def test_negative_coords_and_plain_string_palette(saves):
    d, rep = read_region("Test World", WorldBox(-16, 0, -1, 15, 60, 75), saves_dir=saves)
    assert d.get(0, 70 - 60, 0) == "minecraft:sand"
    assert d.get(0, 69 - 60, 0) == "minecraft:stone"
    assert d.get(1, 71 - 60, 2).startswith("minecraft:oak_stairs")
    assert rep["chunks_read"] == 1


def test_box_spanning_regions_and_missing_chunks(saves):
    d, rep = read_region("Test World", WorldBox(-8, -8, 8, 8, 60, 72), saves_dir=saves)
    assert d.get(0, 70 - 60, 8) == "minecraft:sand"  # world x=-8 -> chunk -1 (ground 70)
    assert d.get(8, 64 - 60, 8) == "minecraft:grass_block"  # world x=0
    assert d.get(0, 64 - 60, 0) == "minecraft:air"  # world z=-8 -> chunk z=-1 never generated
    assert [-1, -1] in rep["chunks_missing"] and [0, -1] in rep["chunks_missing"]


def test_auto_height_band(saves):
    d, rep = read_region("Test World", WorldBox(0, 0, 15, 15), saves_dir=saves, pad_below=4, pad_above=3)
    wb = rep["world_box"]
    assert wb["y1"] == 64 - 4
    assert wb["y2"] == 65 + 3  # stairs are the highest block


def test_gzip_and_uncompressed_chunks(tmp_path):
    w = tmp_path / "W"
    rdir = w / "region"  # pre-26 layout fallback
    rdir.mkdir(parents=True)
    (w / "level.dat").write_bytes(b"")
    write_region(rdir / "r.0.0.mca", {(0, 0): make_chunk(0, 0, 10)}, compression=1)
    d, _ = read_region(str(w), WorldBox(0, 0, 3, 3, 9, 11), saves_dir=None)
    assert d.get(0, 1, 0) == "minecraft:grass_block"
    write_region(rdir / "r.0.0.mca", {(0, 0): make_chunk(0, 0, 10)}, compression=3)
    d, _ = read_region(str(w), WorldBox(0, 0, 3, 3, 9, 11), saves_dir=None)
    assert d.get(0, 1, 0) == "minecraft:grass_block"


def test_save_is_never_modified(saves):
    files = sorted(p for p in saves.rglob("*") if p.is_file())
    before = {p: (p.read_bytes(), os.stat(p).st_mtime_ns) for p in files}
    read_region("Test World", WorldBox(-20, -20, 40, 20), saves_dir=saves)
    after_files = sorted(p for p in saves.rglob("*") if p.is_file())
    assert after_files == files  # nothing created (no temp files, no locks)
    for p in files:
        assert (p.read_bytes(), os.stat(p).st_mtime_ns) == before[p]


def test_too_big_and_ungenerated(saves):
    with pytest.raises(ValueError, match="too big"):
        read_region("Test World", WorldBox(0, 0, 300, 300), saves_dir=saves)
    with pytest.raises(ValueError, match="No generated chunks"):
        read_region("Test World", WorldBox(5000, 5000, 5010, 5010), saves_dir=saves)


def test_list_worlds(saves):
    assert world.list_worlds(saves) == [{"world": "Test World", "dimensions": ["overworld"]}]


def test_server_tool(saves, tmp_path, monkeypatch):
    import asyncio
    import importlib

    monkeypatch.setenv("LLMATICA_SAVES_DIR", str(saves))
    monkeypatch.setenv("LLMATICA_SCHEMATICS_DIR", str(tmp_path / "schematics"))
    import llmatica.server as s
    import llmatica.workspace as wsm

    importlib.reload(wsm)
    s = importlib.reload(s)
    r = asyncio.run(s.mcp.call_tool("read_world_region", dict(world="Test World", x1=0, z1=0, x2=15, z2=15)))
    out = json.loads(r.content[0].text)
    assert out["world"]["world_origin"][0] == 0
    assert out["design"]["block_counts"]["minecraft:grass_block"] == 256
    assert out["site"]["ground_y"] is not None
    lw = json.loads(asyncio.run(s.mcp.call_tool("list_worlds", {})).content[0].text)
    assert lw["worlds"][0]["world"] == "Test World"


def test_corrupt_section_height_is_rejected_before_allocating(tmp_path):
    w = tmp_path / "W"
    rdir = w / "region"
    rdir.mkdir(parents=True)
    (w / "level.dat").write_bytes(b"")
    chunk = make_chunk(0, 0, 10)
    # a damaged section claims to sit 1.6 billion blocks up: the height range must not be allocated
    chunk["sections"].append({"Y": 100_000_000, "block_states": {"palette": L(8, ["minecraft:stone"])}})
    write_region(rdir / "r.0.0.mca", {(0, 0): chunk})
    d, rep = read_region(str(w), WorldBox(0, 0, 15, 15), saves_dir=None)  # skipped, not allocated
    assert rep["sections_damaged"] == 1 and max(d.size) <= 512
    assert rep["world_box"]["y2"] < 400


def test_too_tall_world_asks_for_a_y_range(tmp_path):
    w = tmp_path / "W"
    rdir = w / "region"
    rdir.mkdir(parents=True)
    (w / "level.dat").write_bytes(b"")
    chunk = make_chunk(0, 0, 10)
    chunk["sections"].append({"Y": 100, "block_states": {"palette": L(8, ["minecraft:stone"])}})  # y 1600
    write_region(rdir / "r.0.0.mca", {(0, 0): chunk})
    with pytest.raises(ValueError, match="y1/y2"):
        read_region(str(w), WorldBox(0, 0, 15, 15), saves_dir=None)
    d, _ = read_region(str(w), WorldBox(0, 0, 15, 15, 0, 40), saves_dir=None)
    assert d.size[1] == 41


def test_long_thin_area_is_rejected_before_reading(saves, monkeypatch):
    def no_read(*a, **k):
        raise AssertionError("region files were read before the size check")
    monkeypatch.setattr(world, "_safe_copy", no_read)
    with pytest.raises(ValueError, match="1024"):
        read_region("Test World", WorldBox(0, 0, 1099, 0), saves_dir=saves)
