import pytest

from llmatica import blocks, details, walls
from llmatica.design import Box, Design
from llmatica.details import Shell


def house():
    d = Design.empty("t", 14, 10, 14)
    s = Shell(3, 1, 3, 8, 5, 8)  # x 3..10, y 1..5, z 3..10
    d.fill(Box(s.x, s.y, s.z, s.x2, s.y2, s.z2), "stone", "walls")
    return d, s


def props(d, x, y, z):
    return blocks.parse(d.get(x, y, z))


def test_pick_mix_is_deterministic_and_uses_materials():
    d, s = house()
    d.materials["trim"] = "andesite"
    walls.relief(d, s, {"@trim": 1, "cobblestone": 1}, 1, sides="north", seed=7)
    a = d.data.copy()
    d2, _ = house()
    d2.materials["trim"] = "andesite"
    walls.relief(d2, s, {"@trim": 1, "cobblestone": 1}, 1, sides="north", seed=7)
    assert (a == d2.data).all()
    used = {d.get(x, y, s.z - 1) for x in range(s.x, s.x2 + 1) for y in range(s.y, s.y2 + 1)}
    assert used == {"minecraft:andesite", "minecraft:cobblestone"}


def test_window_depth_2_with_reveal_and_shutters():
    d, s = house()
    r = details.windows(d, s, "glass_pane", width=2, height=2, spacing=10, margin=1, sides="south",
                        depth=2, reveal="spruce_planks", shutters="spruce_trapdoor")
    assert r["windows"] == 1
    # inner cells of south wall: cells index 2..5 -> window at 3,4 (x = 6, 7)
    xs = [x for x in range(s.x, s.x2 + 1) if d.get(x, s.y + 1, s.z2 - 2).startswith("minecraft:glass_pane")]
    assert xs == [6, 7]
    for x in xs:
        assert d.get(x, s.y + 1, s.z2) == "minecraft:air"
        assert d.get(x, s.y + 1, s.z2 - 1) == "minecraft:air"
        _, p = props(d, x, s.y + 1, s.z2 - 2)
        assert p["east"] == "true" and p["west"] == "true" and p["north"] == "false"
    # reveal lines the recess sides and head
    assert d.get(5, s.y + 1, s.z2 - 1) == "minecraft:spruce_planks"
    assert d.get(8, s.y + 2, s.z2 - 2) == "minecraft:spruce_planks"
    assert d.get(6, s.y + 3, s.z2 - 1) == "minecraft:spruce_planks"
    # shutters outside, open, flat against the wall (facing outward)
    for x in (5, 8):
        bid, p = props(d, x, s.y + 1, s.z2 + 1)
        assert bid == "minecraft:spruce_trapdoor"
        assert p["open"] == "true" and p["facing"] == "south"


def test_window_arch_and_frame():
    d, s = house()
    details.windows(d, s, "glass", width=3, height=3, spacing=10, margin=1, sides="west",
                    head="arch", arch_block="stone_brick_stairs", frame_block="spruce_log", frame_out=1)
    zs = [z for z in range(s.z, s.z2 + 1) if d.get(s.x, s.y + 1, z) == "minecraft:glass"]
    assert len(zs) == 3
    top = s.y + 3
    assert props(d, s.x, top, zs[0])[1] == {"facing": "north", "half": "top", "shape": "straight"}
    assert props(d, s.x, top, zs[-1])[1] == {"facing": "south", "half": "top", "shape": "straight"}
    assert d.get(s.x, top, zs[1]) == "minecraft:glass"
    assert props(d, s.x - 1, s.y + 2, zs[0] - 1)[1]["axis"] == "y"  # jamb post
    assert props(d, s.x - 1, s.y, zs[1])[1]["axis"] == "z"  # bottom beam along the west wall


def test_windows_backward_compatible():
    d, s = house()
    r = details.windows(d, s, "glass", sill="oak_stairs", sides="north")
    assert r["windows"] >= 1


def test_door_recessed_with_canopy():
    d, s = house()
    r = details.door(d, s, "east", "oak_door", offset=3, depth=1, reveal="oak_planks", canopy="oak_stairs",
                     canopy_depth=1, canopy_overhang=1)
    assert r["door_at"] == [s.x2 - 1, s.y, s.z + 3]
    bid, p = props(d, s.x2 - 1, s.y, s.z + 3)
    assert bid == "minecraft:oak_door" and p["facing"] == "west" and p["half"] == "lower"
    assert d.get(s.x2, s.y, s.z + 3) == "minecraft:air"
    assert d.get(s.x2 - 1, s.y + 1, s.z + 2) == "minecraft:oak_planks"
    for z in (s.z + 2, s.z + 3, s.z + 4):
        assert props(d, s.x2 + 1, s.y + 2, z)[1] == {"facing": "west", "half": "bottom", "shape": "straight"}


def test_relief_inset_leaves_no_hole():
    d, s = house()
    walls.relief(d, s, "bricks", -2, sides="north", along_start=2, along_end=5, y_start=2, y_end=4)
    for x in range(5, 9):
        for y in range(2, 5):
            assert d.get(x, y, s.z) == "minecraft:air"
            assert d.get(x, y, s.z + 1) == "minecraft:air"
            assert d.get(x, y, s.z + 2) == "minecraft:bricks"
    # every recess cell is enclosed: sides, head and sill lined
    for t in (1, 2):
        for y in range(2, 5):
            assert d.get(4, y, s.z + t) == "minecraft:bricks"
            assert d.get(9, y, s.z + t) == "minecraft:bricks"
        for x in range(5, 9):
            assert d.get(x, 1, s.z + t) == "minecraft:bricks"
            assert d.get(x, 5, s.z + t) == "minecraft:bricks"


def test_relief_outset_with_corners():
    d, s = house()
    r = walls.relief(d, s, "stone_bricks", 1, sides="north,west", y_start=1, y_end=1)
    assert d.get(s.x - 1, 1, s.z - 1) == "minecraft:stone_bricks"
    assert r["blocks"] == 8 + 8 + 1


def test_pilasters_base_capital_states():
    d, s = house()
    r = walls.pilasters(d, s, "oak_log", spacing=7, sides="all", base="stone_brick_stairs",
                        capital="stone_brick_stairs")
    assert r["pilasters"] == 8
    assert props(d, s.x, 3, s.z - 1)[1]["axis"] == "y"
    assert d.get(s.x - 1, 3, s.z - 1).startswith("minecraft:oak_log")  # corner square filled
    for side, (x, z) in {"north": (s.x, s.z - 2), "south": (s.x, s.z2 + 2),
                         "west": (s.x - 2, s.z), "east": (s.x2 + 2, s.z)}.items():
        _, b = props(d, x, s.y, z)
        _, c = props(d, x, s.y2, z)
        assert b == {"facing": details.OPP[side], "half": "bottom", "shape": "straight"}
        assert c == {"facing": details.OPP[side], "half": "top", "shape": "straight"}


def test_ledge_underside_and_corner_shape():
    d, s = house()
    walls.ledge(d, s, 4, "smooth_stone_slab[type=double]", depth=1, underside="stone_brick_stairs")
    assert d.get(s.x - 1, 4, s.z - 1) == "minecraft:smooth_stone_slab[type=double]"
    assert props(d, 5, 3, s.z - 1)[1] == {"facing": "south", "half": "top", "shape": "straight"}
    assert props(d, s.x2 + 1, 3, 5)[1] == {"facing": "west", "half": "top", "shape": "straight"}
    # NW outer corner: facing south, neighbour (south of it) faces east = ccw(south) -> outer_left
    assert props(d, s.x - 1, 3, s.z - 1)[1] == {"facing": "south", "half": "top", "shape": "outer_left"}
    assert props(d, s.x2 + 1, 3, s.z - 1)[1] == {"facing": "south", "half": "top", "shape": "outer_right"}


def test_corbels_face_wall():
    d, s = house()
    r = walls.corbels(d, s, 5, "dark_oak_stairs", spacing=3, sides="east", length=2, fill="dark_oak_log")
    assert r["corbels"] == 3
    assert props(d, s.x2 + 2, 5, s.z)[1] == {"facing": "west", "half": "top", "shape": "straight"}
    assert props(d, s.x2 + 1, 5, s.z)[1] == {"axis": "x"}


def test_beams_axis_and_braces():
    d, s = house()
    walls.beams(d, s, "spruce_log", [s.y2], sides="all")
    assert props(d, 5, s.y2, s.z)[1] == {"axis": "x"}
    assert props(d, s.x, s.y2, 5)[1] == {"axis": "z"}
    r = walls.braces(d, s, "spruce_stairs", spacing=7, sides="north", height=2)
    assert r["braces"] == 2
    # post at index 0 (x=3) braces east: cells x=4 (y=3), x=5 (y=4), facing the post (west)
    assert props(d, 4, 3, s.z)[1] == {"facing": "west", "half": "top", "shape": "straight"}
    assert props(d, 5, 4, s.z)[1]["facing"] == "west"
    assert props(d, 9, 3, s.z)[1]["facing"] == "east"


def test_clip_out_of_bounds_silently():
    d = Design.empty("t", 6, 6, 6)
    s = Shell(0, 0, 0, 6, 6, 6)
    walls.ledge(d, s, 3, "stone", depth=2, underside="stone_stairs")
    walls.relief(d, s, "stone", 3)


def test_arch_requires_block():
    d, s = house()
    with pytest.raises(ValueError):
        details.windows(d, s, "glass", head="arch")


def test_keep_clear_center_per_side():
    d, s = house()
    both = details.windows(d, s, "glass", width=1, spacing=1, margin=0, sides=["north", "south"],
                           keep_clear_center=0)["windows"]
    d, s = house()
    one = details.windows(d, s, "glass", width=1, spacing=1, margin=0, sides=["north", "south"],
                          keep_clear_center={"south": 1})["windows"]
    assert 0 < one < both
    mid = (s.x + s.x2) // 2
    assert d.get(mid, s.y + 1, s.z) == "minecraft:glass" or d.get(mid + 1, s.y + 1, s.z) == "minecraft:glass"
    assert d.get(mid, s.y + 1, s.z2) == "minecraft:stone" and d.get(mid + 1, s.y + 1, s.z2) == "minecraft:stone"
    with pytest.raises(ValueError, match="side"):
        details.windows(d, s, "glass", keep_clear_center={"up": 1})
