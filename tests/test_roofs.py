import pytest

from llmatica import blocks, roofs
from llmatica.design import Design
from llmatica.details import Shell


def props(d, x, y, z):
    return blocks.parse(d.get(x, y, z))[1]


def bid(d, x, y, z):
    return blocks.parse(d.get(x, y, z))[0]


# ---------------------------------------------------------------- gable

@pytest.mark.parametrize("axis", ["x", "z"])
def test_gable_facings_both_axes(axis):
    d = Design.empty("t", 12, 12, 12)
    roofs.gable_roof(d, 2, 4, 2, 6, 6, "oak_stairs", axis=axis)
    if axis == "x":  # slopes on north/south, ridge runs along x
        assert props(d, 3, 4, 2) == {"facing": "south", "half": "bottom", "shape": "straight"}
        assert props(d, 3, 4, 7)["facing"] == "north"
        assert props(d, 3, 6, 4)["facing"] == "south" and props(d, 3, 6, 5)["facing"] == "north"
    else:  # slopes on west/east
        assert props(d, 2, 4, 3)["facing"] == "east"
        assert props(d, 7, 4, 3)["facing"] == "west"
        assert props(d, 4, 6, 3)["facing"] == "east" and props(d, 5, 6, 3)["facing"] == "west"
    assert d.get(4, 7, 4) == blocks.AIR


def test_gable_overhangs_and_soffit_and_fascia():
    d = Design.empty("t", 16, 12, 16)
    r = roofs.gable_roof(d, 4, 6, 4, 5, 6, "spruce_stairs", axis="x", overhang_eave=[2, 1], overhang_gable=1,
                         ridge="spruce_slab", underside="dark_oak_stairs", fascia="spruce_trapdoor")
    assert r["footprint"] == [3, 2, 9, 10]
    # wall row at y, overhang rows step down outward
    assert props(d, 4, 6, 4)["facing"] == "south"
    assert props(d, 4, 5, 3)["facing"] == "south" and props(d, 4, 4, 2)["facing"] == "south"
    assert props(d, 4, 5, 10)["facing"] == "north"
    assert d.get(4, 4, 11) == blocks.AIR
    # gable overhang extends the run
    assert props(d, 3, 6, 4)["facing"] == "south" and props(d, 9, 6, 4)["facing"] == "south"
    assert d.get(10, 6, 4) == blocks.AIR and d.get(2, 6, 4) == blocks.AIR
    # soffit: upside-down stairs under overhang rows, facing uphill
    assert props(d, 4, 3, 2) == {"facing": "south", "half": "top", "shape": "straight"}
    assert props(d, 4, 4, 3)["half"] == "top"
    assert bid(d, 4, 3, 2) == "minecraft:dark_oak_stairs"
    # fascia hung under the outermost (soffit) row, flat against the outer face
    assert props(d, 4, 2, 2) == {"facing": "south", "half": "top", "open": "true"}
    assert props(d, 4, 3, 10)["facing"] == "north"
    # ridge sits over the middle of the WALL span (even, 6): ridge slab caps the two top rows
    assert props(d, 5, 8, 6)["facing"] == "south" and props(d, 5, 8, 7)["facing"] == "north"
    assert d.get(5, 9, 6) == d.get(5, 9, 7) == "minecraft:spruce_slab[type=bottom]"


def test_gable_odd_span_without_ridge_errors():
    d = Design.empty("t", 10, 10, 10)
    with pytest.raises(ValueError, match="ridge"):
        roofs.gable_roof(d, 1, 3, 1, 5, 5, "oak_stairs")


def test_gable_pitch_2_height_and_body():
    d = Design.empty("t", 12, 16, 12)
    r = roofs.gable_roof(d, 2, 3, 2, 4, 6, "oak_stairs", axis="x", pitch=2, body="oak_planks")
    assert props(d, 2, 3, 2)["facing"] == "south" and d.get(2, 2, 2) == blocks.AIR  # no body on the eave row
    assert props(d, 2, 5, 3)["facing"] == "south" and d.get(2, 4, 3) == "minecraft:oak_planks"
    assert props(d, 2, 7, 4)["facing"] == "south" and props(d, 2, 7, 5)["facing"] == "north"
    assert r["peak_y"] == 7
    with pytest.raises(ValueError, match="body"):
        roofs.gable_roof(Design.empty("t", 9, 9, 9), 1, 1, 1, 4, 4, "oak_stairs", pitch=2)


def test_gable_half_pitch_slabs_and_stair_slab():
    d = Design.empty("t", 10, 10, 10)
    roofs.gable_roof(d, 1, 2, 1, 3, 8, None, axis="x", pitch="0.5", slab="oak_slab")
    col = [d.get(1, y, z) for z, y in ((1, 2), (2, 2), (3, 3), (4, 3))]
    assert col == ["minecraft:oak_slab[type=bottom]", "minecraft:oak_slab[type=top]"] * 2
    d = Design.empty("t", 10, 10, 10)
    roofs.gable_roof(d, 1, 2, 1, 3, 8, "oak_stairs", axis="x", pitch=0.5, slab="oak_slab",
                     half_pattern="stair_slab")
    assert props(d, 1, 2, 1)["facing"] == "south" and d.get(1, 2, 2) == "minecraft:oak_slab[type=top]"
    assert props(d, 1, 3, 3)["facing"] == "south"


def test_gable_fill_barge_and_ends():
    d = Design.empty("t", 12, 12, 12)
    roofs.gable_roof(d, 2, 4, 2, 5, 6, "oak_stairs", axis="x", overhang_gable=1, gable_fill="white_wool",
                     gable_ends="west", barge="spruce_log")
    assert d.get(2, 4, 3) == "minecraft:white_wool"  # under the second row, in the west wall plane
    assert d.get(2, 5, 4) == "minecraft:white_wool" and d.get(2, 4, 4) == "minecraft:white_wool"
    assert d.get(6, 4, 3) == blocks.AIR  # east end not filled
    assert d.get(1, 5, 2) == "minecraft:spruce_log[axis=z]"  # barge on top of the overhanging edge
    assert d.get(7, 7, 4) == "minecraft:spruce_log[axis=z]"


# ---------------------------------------------------------------- hip

def test_hip_corner_shapes_and_soffit():
    d = Design.empty("t", 12, 10, 12)
    roofs.hip_roof(d, 2, 3, 2, 6, 6, "oak_stairs", overhang=1, underside="oak_stairs")
    # outer ring (overhang) at y=2: pinwheel corners, all outer
    assert props(d, 1, 2, 1) == {"facing": "south", "half": "bottom", "shape": "outer_left"}
    assert props(d, 8, 2, 1) == {"facing": "west", "half": "bottom", "shape": "outer_left"}
    assert props(d, 8, 2, 8) == {"facing": "north", "half": "bottom", "shape": "outer_left"}
    assert props(d, 1, 2, 8) == {"facing": "east", "half": "bottom", "shape": "outer_left"}
    assert props(d, 4, 2, 1)["shape"] == "straight" and props(d, 1, 2, 4)["facing"] == "east"
    # 2x2 peak: four outer corners
    assert all(props(d, x, 5, z)["shape"].startswith("outer") for x in (4, 5) for z in (4, 5))
    # soffit ring under the overhang, half=top with corner shapes too
    assert props(d, 4, 1, 1) == {"facing": "south", "half": "top", "shape": "straight"}
    assert props(d, 1, 1, 1)["half"] == "top" and props(d, 1, 1, 1)["shape"] == "outer_left"
    assert d.get(4, 1, 4) == blocks.AIR


def test_hip_odd_ridge_and_per_side_overhang():
    d = Design.empty("t", 12, 10, 12)
    r = roofs.hip_roof(d, 2, 3, 2, 5, 7, "oak_stairs", overhang={"north": 2}, ridge="oak_slab")
    assert r["footprint"] == [2, 0, 6, 8]
    assert props(d, 3, 1, 0)["facing"] == "south" and props(d, 3, 3, 2)["facing"] == "south"
    assert [d.get(4, 5, z) for z in (4, 5, 6)] == ["minecraft:oak_slab[type=bottom]"] * 3
    assert props(d, 4, 4, 3)["facing"] == "south"  # hip end below the ridge


def test_inner_corner_rule():
    d = Design.empty("t", 4, 2, 4)
    d.set(1, 0, 1, "oak_stairs[facing=south,half=bottom]")
    d.set(1, 0, 0, "oak_stairs[facing=east,half=bottom]")
    assert roofs.stair_shape(d, 1, 0, 1) == "inner_left"
    d.set(1, 0, 0, "oak_stairs[facing=west,half=bottom]")
    assert roofs.stair_shape(d, 1, 0, 1) == "inner_right"
    d.set(1, 0, 0, "oak_stairs[facing=west,half=top]")  # different half: no corner
    assert roofs.stair_shape(d, 1, 0, 1) == "straight"


# ---------------------------------------------------------------- shed / eaves / dormer

@pytest.mark.parametrize("rise", ["north", "south", "east", "west"])
def test_shed_facing(rise):
    d = Design.empty("t", 10, 10, 10)
    r = roofs.shed_roof(d, 2, 2, 2, 4, 4, "oak_stairs", rise_toward=rise, overhang=1)
    states = {props(d, x, y, z)["facing"] for x in range(10) for y in range(10) for z in range(10)
              if "stairs" in d.get(x, y, z)}
    assert states == {rise}
    assert r["peak_y"] == 2 + 3 + 1  # rises past the high wall by the overhang


def test_eaves_ring():
    d = Design.empty("t", 12, 8, 12)
    s = Shell(3, 1, 3, 5, 4, 5)
    roofs.eaves(d, s, 5, "brick_stairs", depth=2, underside="brick_stairs")
    assert props(d, 4, 5, 2)["facing"] == "south" and props(d, 4, 4, 1)["facing"] == "south"
    assert props(d, 8, 5, 4)["facing"] == "west" and props(d, 4, 5, 8)["facing"] == "north"
    assert props(d, 2, 5, 2)["shape"].startswith("outer") and props(d, 1, 4, 1)["shape"].startswith("outer")
    assert props(d, 4, 4, 2)["half"] == "top"
    d2 = Design.empty("t", 12, 8, 12)
    roofs.eaves(d2, s, 5, "oak_slab", sides="north", corners=True)
    assert d2.get(4, 5, 2) == "minecraft:oak_slab[type=bottom]" and d2.get(2, 5, 2) == blocks.AIR


def test_dormer():
    d = Design.empty("t", 16, 14, 16)
    roofs.gable_roof(d, 0, 4, 0, 16, 14, "oak_stairs", axis="x")
    r = roofs.dormer(d, 6, 6, 11, "south", 5, 3, "spruce_planks", "dark_oak_stairs", window="glass_pane",
                     ridge="dark_oak_slab")
    assert d.get(6, 6, 11) == "minecraft:spruce_planks"
    assert bid(d, 8, 7, 11) == "minecraft:glass_pane" and props(d, 8, 7, 11)["east"] == "true"
    assert d.get(8, 7, 10) == blocks.AIR  # hollow
    assert props(d, 6, 9, 12)["facing"] == "east" and bid(d, 6, 9, 12) == "minecraft:dark_oak_stairs"
    assert r["peak_y"] == 11


# ---------------------------------------------------------------- mixes & materials

def test_seeded_mix_is_deterministic_and_materials_work():
    mix = {"oak_stairs": 1, "spruce_stairs": 1}
    a, b, c = (Design.empty("t", 14, 10, 14) for _ in range(3))
    for dd, seed in ((a, 7), (b, 7), (c, 8)):
        roofs.hip_roof(dd, 1, 2, 1, 10, 10, mix, overhang=1, seed=seed)
    assert (a.data == b.data).all() and a.palette == b.palette
    assert (a.data != c.data).any() or a.palette != c.palette
    ids = {blocks.base_id(p) for p in a.palette}
    assert {"minecraft:oak_stairs", "minecraft:spruce_stairs"} <= ids
    d = Design.empty("t", 10, 10, 10)
    d.materials = {"roof": "cherry_stairs", "cap": "cherry_slab"}
    roofs.gable_roof(d, 1, 2, 1, 5, 5, "@roof", ridge="@cap")
    assert props(d, 1, 2, 1)["facing"] == "south" and bid(d, 1, 2, 1) == "minecraft:cherry_stairs"
    assert d.get(1, 4, 3) == "minecraft:cherry_slab[type=bottom]"


def test_clips_to_bounds():
    d = Design.empty("t", 4, 4, 4)
    r = roofs.hip_roof(d, -2, 1, -2, 8, 8, "oak_stairs", overhang=2)
    assert r["blocks"] > 0
