import numpy as np
import pytest

from llmatica import blocks, litematic_io, render, shapes
from llmatica.design import Box, Design, diff
from llmatica.versions import VersionStamps


def test_normalize_adds_namespace_and_sorts_props():
    assert blocks.normalize("oak_stairs[half=bottom,facing=north]") == "minecraft:oak_stairs[facing=north,half=bottom]"
    assert blocks.normalize("minecraft:stone") == "minecraft:stone"
    with pytest.raises(ValueError):
        blocks.normalize("bad block!")


def test_fill_modes_counts():
    d = Design.empty("t", 5, 5, 5)
    assert d.fill(Box(0, 0, 0, 4, 4, 4), "stone", "solid") == 125
    d = Design.empty("t", 5, 5, 5)
    assert d.fill(Box(0, 0, 0, 4, 4, 4), "stone", "hollow") == 125 - 27
    d = Design.empty("t", 5, 5, 5)
    assert d.fill(Box(0, 0, 0, 4, 4, 4), "stone", "walls") == 5 * (25 - 9)
    d = Design.empty("t", 5, 5, 5)
    assert d.fill(Box(0, 0, 0, 4, 4, 4), "stone", "outline") == 12 * 5 - 16


def test_out_of_bounds_is_rejected():
    d = Design.empty("t", 3, 3, 3)
    with pytest.raises(ValueError, match="outside"):
        d.fill(Box(0, 0, 0, 3, 0, 0), "stone")


def test_replace_matches_any_state_without_props():
    d = Design.empty("t", 3, 1, 1)
    d.set(0, 0, 0, "oak_stairs[facing=north]")
    d.set(1, 0, 0, "oak_stairs[facing=south]")
    d.set(2, 0, 0, "stone")
    assert d.replace(Box(0, 0, 0, 2, 0, 0), "oak_stairs", "spruce_planks") == 2
    assert d.counts() == {"minecraft:spruce_planks": 2, "minecraft:stone": 1}


def test_resize_shift_keeps_blocks():
    d = Design.empty("t", 2, 2, 2)
    d.set(1, 1, 1, "stone")
    d.resize(4, 4, 4, 1, 0, 2)
    assert d.get(2, 1, 3) == "minecraft:stone"


def test_litematic_roundtrip_and_stamps(tmp_path):
    d = Design.empty("house", 9, 8, 7)
    shapes.generate(d, "box", dict(x=0, y=0, z=0, width=9, height=4, length=7, block="stone_bricks", mode="hollow"))
    shapes.generate(d, "gable_roof", dict(x=0, y=4, z=0, width=9, length=7, stairs="spruce_stairs", axis="x"))
    stamps = VersionStamps(5023, 7, 1, "modern", "test")
    p = litematic_io.save(d, tmp_path / "h.litematic", stamps)
    assert litematic_io.read_stamps(p).minecraft_data_version == 5023
    assert litematic_io.read_stamps(p).litematic_version == 7
    e = litematic_io.load(p)
    assert e.size == d.size
    assert all(d.get(*pt) == e.get(*pt) for pt in np.ndindex(*d.size))


def test_gable_roof_stairs_face_the_ridge():
    d = Design.empty("t", 3, 3, 4)
    shapes.generate(d, "gable_roof", dict(x=0, y=0, z=0, width=3, length=4, stairs="oak_stairs", axis="x"))
    assert "facing=south" in d.get(0, 0, 0)  # north slope climbs south
    assert "facing=north" in d.get(0, 0, 3)
    assert "facing=south" in d.get(0, 1, 1)


def test_stairs_climb_in_direction():
    d = Design.empty("t", 1, 4, 4)
    shapes.generate(d, "stairs", dict(x=0, y=0, z=3, steps=3, stairs="stone_brick_stairs", direction="north"))
    assert "facing=north" in d.get(0, 2, 1)


def test_sphere_and_cylinder_are_clipped_not_errors():
    d = Design.empty("t", 5, 5, 5)
    shapes.generate(d, "sphere", dict(x=0, y=0, z=0, radius=4, block="glass"))
    shapes.generate(d, "cylinder", dict(x=2, z=2, y=0, radius=10, height=2, block="stone"))
    assert d.counts()


def test_diff_counts():
    a = Design.empty("t", 3, 3, 3)
    a.set(0, 0, 0, "stone")
    a.set(1, 0, 0, "dirt")
    b = a.clone()
    b.set(0, 0, 0, "air")
    b.set(1, 0, 0, "stone")
    b.set(2, 2, 2, "glass")
    r = diff(a, b)
    assert (r["added"], r["removed"], r["swapped"]) == (1, 1, 1)
    assert r["block_count_delta"] == {"minecraft:dirt": -1, "minecraft:glass": 1}


@pytest.mark.parametrize("view", ["iso", "top", "north", "south", "east", "west"])
def test_renders_are_pngs(view):
    d = Design.empty("t", 6, 5, 4)
    d.fill(Box(0, 0, 0, 5, 0, 3), "grass_block")
    d.fill(Box(1, 1, 1, 3, 3, 2), "oak_planks", "walls")
    png = render.render(d, view)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_layer_ascii_legend():
    d = Design.empty("t", 3, 1, 2)
    d.set(2, 0, 1, "stone")
    out = d.layer_ascii(0)
    assert out["grid"].splitlines()[2].endswith("..#")
    assert out["legend"] == {"#": "minecraft:stone"}


@pytest.mark.parametrize("fmt", ["modern", "legacy"])
def test_palette_formats_roundtrip(tmp_path, fmt):
    import nbtlib

    d = Design.empty("p", 2, 1, 1)
    d.set(0, 0, 0, "oak_stairs[facing=east]")
    d.set(1, 0, 0, "stone")
    p = litematic_io.save(d, tmp_path / "p.litematic", VersionStamps(5023, 7, 1, fmt, "test"))
    root = nbtlib.load(str(p))
    pal = list(root["Regions"].values())[0]["BlockStatePalette"]
    key = "id" if fmt == "modern" else "Name"
    assert all(key in e for e in pal)
    assert litematic_io.read_stamps(p).palette_format == fmt
    e = litematic_io.load(p)
    assert e.get(0, 0, 0) == "minecraft:oak_stairs[facing=east]"


def test_reads_26_3_string_and_wrapped_palette_entries():
    from nbtlib.tag import Compound, String

    from llmatica.litematic_io import _entry_to_legacy

    assert _entry_to_legacy(String("minecraft:stone"))["Name"] == "minecraft:stone"
    assert _entry_to_legacy(Compound({"": String("minecraft:dirt")}))["Name"] == "minecraft:dirt"
    e = _entry_to_legacy(Compound({"id": String("minecraft:oak_log"), "properties": Compound({"axis": String("x")})}))
    assert e["Properties"]["axis"] == "x"


def test_calibration_persists(tmp_path):
    from llmatica import versions

    assert versions.VersionStamps().palette_format == "legacy"  # confirmed default for Litematica 0.29.2
    s = VersionStamps(5023, 7, 1, "modern", "calibrated from x")
    assert versions.save_calibration(tmp_path, s) is not None
    assert versions.load_calibration(tmp_path) == s
    assert versions.load_calibration(tmp_path / "missing").palette_format == "legacy"


def _tampered(tmp_path, edit):
    import nbtlib
    d = Design.empty("t", 3, 2, 3)
    d.set(1, 0, 1, "stone")
    p = litematic_io.save(d, tmp_path / "t.litematic", VersionStamps(5023, 7, 1, "legacy", "test"))
    root = nbtlib.load(str(p))
    edit(root)
    root.save()
    return p


def test_oversized_region_is_rejected_before_allocating(tmp_path):
    import nbtlib
    import pytest

    def huge(root):
        r = next(iter(root["Regions"].values()))
        r["Size"]["x"] = nbtlib.Int(100_000)
        r["Size"]["y"] = nbtlib.Int(100_000)
        r["Size"]["z"] = nbtlib.Int(100_000)
    with pytest.raises(ValueError, match="1024"):
        litematic_io.load(_tampered(tmp_path, huge))


def test_regions_far_apart_are_rejected(tmp_path):
    import copy

    import nbtlib
    import pytest

    def spread(root):
        regions = root["Regions"]
        name, r = next(iter(regions.items()))
        far = copy.deepcopy(r)
        far["Position"]["x"] = nbtlib.Int(10_000)
        regions[name + "_far"] = far
        root["Metadata"]["EnclosingSize"]["x"] = nbtlib.Int(10_003)  # keep the file self-consistent
        root["Metadata"]["RegionCount"] = nbtlib.Int(2)
    with pytest.raises(ValueError, match="1024"):
        litematic_io.load(_tampered(tmp_path, spread))


def _curved(**kw):
    d = Design.empty("s", 24, 14, 24)
    d.fill(Box(0, 0, 0, 23, 2, 23), "stone")
    p = dict(x=12, z=12, y=3, radius=6, start_deg=0, sweep_deg=90, rise=6, width=2,
             stairs="stone_stairs", landing="smooth_stone", support="stone")
    p.update(kw)
    shapes.generate(d, "curved_stairs", p)
    return d


def test_curved_stairs_climb_a_quarter_turn_with_landings_and_no_jumps():
    from llmatica import journey, paths

    d = _curved()
    stairs = [tuple(c) for c in np.argwhere(np.vectorize(lambda i: "stone_stairs" in d.palette[i])(d.data))]
    assert sorted({y for _, y, _ in stairs}) == [3, 4, 5, 6, 7, 8]  # one riser per level, 6 in all
    assert sum("smooth_stone" in d.palette[i] for i in np.unique(d.data)) == 1  # a landing after 4 rises
    wm = journey.walk_map(d)
    bottom = next((x, 4, z) for x, y, z in stairs if y == 3)
    top = next((x, 9, z) for x, y, z in stairs if y == 8)
    r = journey.route(wm, [bottom], [top])
    assert r, "the top step can be walked to from the bottom one"
    kinds = [dict(journey.neighbours(wm, a))[b] for a, b in zip(r, r[1:])]
    assert "jump" not in kinds and paths.MAX_RUN == 4


def test_curved_stair_facings_follow_the_climb():
    d = _curved()  # from +x (east) sweeping 90 degrees toward +z (south): climbs south, then west
    first = d.get(18, 3, 12)
    assert "facing=south" in first
    last = [d.palette[d.data[x, 8, z]] for x in range(24) for z in range(24) if "stairs" in d.palette[d.data[x, 8, z]]]
    assert last and all("facing=west" in b for b in last)


@pytest.mark.parametrize("kw", [{}, dict(radius=22, width=3, start_deg=-30, sweep_deg=60, rise=12, y=3)])
def test_curved_stairs_lint_clean_below_the_top_step(kw):
    from llmatica import lint

    if kw:
        d = Design.empty("s", 64, 20, 64)
        d.fill(Box(0, 0, 0, 63, 2, 63), "stone")
        p = dict(x=32, z=32, stairs="stone_stairs", landing="smooth_stone", support="stone", **kw)
        shapes.generate(d, "curved_stairs", p)
    else:
        d = _curved()
    top = max(y for y in range(d.size[1]) if (np.vectorize(lambda i: "stairs" in d.palette[i])(d.data[:, y, :])).any())
    bad = [i for i in lint.lint(d, ["stairs"])["issues"] if i["local"][1] < top]
    assert not bad, bad[:4]


def test_curved_stairs_refuse_a_sweep_too_short_for_the_steps():
    with pytest.raises(ValueError, match="sweep"):
        _curved(sweep_deg=20)
