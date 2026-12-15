"""1000-wide designs: limits, storage and fast file I/O (the stress-test groundwork)."""


import numpy as np
import pytest
from timing import best_time

from llmatica import blocks, litematic_io
from llmatica import design as design_mod
from llmatica.design import Box, Design
from llmatica.versions import VersionStamps

STAMPS = VersionStamps(5023, 7, 1, "legacy", "test")


@pytest.mark.parametrize("nbits", [2, 3, 5, 7, 12, 16])
def test_packing_matches_litemapy_bit_for_bit(nbits):
    storage = pytest.importorskip("litemapy.storage")  # GPL, dev-only cross-check; never a runtime dependency
    LitematicaBitArray = storage.LitematicaBitArray
    rng = np.random.default_rng(nbits)
    vals = rng.integers(0, 2**nbits, size=1001)
    ref = LitematicaBitArray(len(vals), nbits)
    for i, v in enumerate(vals):
        ref[i] = int(v)
    packed = litematic_io.pack_states(vals, nbits)
    assert packed.dtype == np.int64 and packed.tolist() == ref._to_long_list()
    assert litematic_io.unpack_states(packed, len(vals), nbits).tolist() == vals.tolist()


def test_a_256_wide_design_saves_and_loads_in_seconds(tmp_path):
    d = Design.empty("big", 256, 24, 256)
    d.fill(Box(0, 0, 0, 255, 3, 255), "stone")
    d.fill(Box(0, 4, 0, 255, 4, 255), "grass_block[snowy=false]")
    d.fill(Box(100, 5, 100, 140, 9, 140), "oak_planks", mode="hollow")
    def round_trip():
        for old in tmp_path.glob("*.litematic"):
            old.unlink()
        return litematic_io.load(litematic_io.save(d, tmp_path / "big.litematic", STAMPS))

    e, took = best_time(round_trip)
    assert took < 3.0
    assert e.size == d.size and e.get(100, 5, 100) == "minecraft:oak_planks"
    assert all(e.palette[i] == d.palette[j] for i, j in zip(e.data[::7, ::5, ::3].ravel(),
                                                            d.data[::7, ::5, ::3].ravel()))


def test_a_1000_wide_flat_design_fits_and_stores_compactly():
    d = Design.empty("plot", 1000, 40, 1000)
    assert d.size == (1000, 40, 1000) and d.data.dtype == np.uint16


def test_a_dense_1000_cube_is_refused_with_the_cell_budget():
    with pytest.raises(ValueError, match="cells") as e:
        Design.empty("cube", 1000, 1000, 1000)
    assert f"{design_mod.MAX_CELLS:,}" in str(e.value)


def test_sides_above_1024_are_refused():
    with pytest.raises(ValueError, match="1024"):
        Design.empty("wide", 1025, 4, 4)


def test_files_we_write_read_back_identically_with_litemapy(tmp_path):
    Schematic = pytest.importorskip("litemapy").Schematic  # dev-only cross-check

    d = Design.empty("mix", 37, 9, 23)  # odd sizes: entries straddle long boundaries
    rng = np.random.default_rng(1)
    names = ["stone", "glass", "oak_planks", "smooth_quartz", "polished_andesite", "lantern"]
    for x, y, z in rng.integers(0, [37, 9, 23], size=(400, 3)):
        d.set(int(x), int(y), int(z), names[int(x + y + z) % len(names)])
    p = litematic_io.save(d, tmp_path / "mix.litematic", STAMPS)
    reg = next(iter(Schematic.load(str(p)).regions.values()))
    def name(bs):
        return blocks.fmt(bs.id, dict(bs.properties()))

    assert all(name(reg[x, y, z]) == d.get(x, y, z) for x, y, z in np.ndindex(*d.size))


def _tampered(tmp_path, edit, size=(3, 2, 3)):
    import nbtlib

    d = Design.empty("t", *size)
    d.set(1, 0, 1, "stone")
    p = litematic_io.save(d, tmp_path / "t.litematic", STAMPS)
    root = nbtlib.load(str(p))
    edit(root)
    root.save()
    return p


def test_a_block_array_of_the_wrong_length_is_refused(tmp_path):
    import nbtlib

    def short(root):
        next(iter(root["Regions"].values()))["BlockStates"] = nbtlib.LongArray([0])
    with pytest.raises(ValueError, match="BlockStates"):
        litematic_io.load(_tampered(tmp_path, short, size=(40, 4, 40)))


def test_stacked_copies_of_one_region_count_against_the_cell_budget(tmp_path, monkeypatch):
    import copy

    def stack(root):
        regions = root["Regions"]
        name, r = next(iter(regions.items()))
        for i in range(4):  # same place, so the union stays small while the arrays add up
            regions[f"{name}_{i}"] = copy.deepcopy(r)
    p = _tampered(tmp_path, stack, size=(10, 10, 10))  # 1000 cells each, 5000 in all
    monkeypatch.setattr(design_mod, "MAX_CELLS", 3000)
    with pytest.raises(ValueError, match="cells"):
        litematic_io.load(p)


def test_packing_in_small_chunks_gives_the_same_longs(monkeypatch):
    rng = np.random.default_rng(7)
    vals = rng.integers(0, 2**5, size=5003)
    whole = litematic_io.pack_states(vals, 5)
    monkeypatch.setattr(litematic_io, "CHUNK", 64)
    assert litematic_io.pack_states(vals, 5).tolist() == whole.tolist()
    out = litematic_io.unpack_states(whole, len(vals), 5)
    assert out.dtype == np.uint16 and out.tolist() == vals.tolist()


def _litemapy_reference(d, stamps):
    """How litemapy (GPL, dev-only cross-check) builds the same file: the shape our own writer must match."""
    litemapy = pytest.importorskip("litemapy")
    w, h, l = d.size
    region = litemapy.Region(0, 0, 0, w, h, l)
    used = [int(i) for i in np.unique(d.data)]
    used = used if 0 in used else [0] + used
    remap = np.zeros(len(d.palette), dtype=np.uint32)
    for new, old in enumerate(used):
        remap[old] = new
    states = []
    for i in used:
        bid, props = blocks.parse(d.palette[i])
        states.append(litemapy.BlockState(bid, **props))
    region._Region__palette[:] = states
    region._Region__blocks[...] = remap[d.data]
    schem = region.as_schematic(name=d.name, author="A", description="D", mc_version=stamps.minecraft_data_version)
    schem.lm_version, schem.lm_subversion = stamps.litematic_version, stamps.litematic_subversion
    schem.update_metadata()
    return schem.to_nbt()


def test_our_writer_matches_litemapy_without_needing_it():
    from llmatica import versions

    d = Design.empty("demo", 5, 3, 4)
    d.fill(Box(0, 0, 0, 4, 0, 3), "stone")
    d.set(1, 1, 1, "oak_stairs[facing=north,half=bottom]")
    d.set(3, 2, 2, "glass_pane[east=true,west=true]")
    ours = litematic_io.to_nbt(d, versions.current, author="A", description="D")
    ref = _litemapy_reference(d, versions.current)
    for root in (ours, ref):
        for k in ("TimeCreated", "TimeModified", "Software"):
            root["Metadata"].pop(k)
    assert ours == ref
