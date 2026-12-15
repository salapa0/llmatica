"""Panes, bars, fences and walls are saved connected to their neighbours, not as lone posts."""

from llmatica import blocks, connect
from llmatica.design import Box, Design


def props(d, x, y, z):
    return blocks.parse(d.get(x, y, z))[1]


def test_a_row_of_panes_between_walls_connects_east_west():
    d = Design.empty("win", 6, 3, 3)
    d.set(0, 1, 1, "stone_bricks")
    d.fill(Box(1, 1, 1, 4, 1, 1), "glass_pane")
    d.set(5, 1, 1, "stone_bricks")
    assert connect.connect(d) == 4
    for x in range(1, 5):
        p = props(d, x, 1, 1)
        assert p["east"] == p["west"] == "true" and p["north"] == p["south"] == "false"


def test_panes_do_not_connect_to_slabs_stairs_or_air():
    d = Design.empty("win", 3, 3, 3)
    d.set(1, 1, 1, "glass_pane")
    d.set(0, 1, 1, "oak_slab[type=bottom]")
    d.set(1, 1, 0, "oak_stairs[facing=north]")
    connect.connect(d)
    assert set(props(d, 1, 1, 1).values()) <= {"false"}


def test_fences_join_fences_and_walls_go_low_with_a_post_at_corners():
    d = Design.empty("yard", 4, 3, 4)
    d.fill(Box(0, 1, 0, 2, 1, 0), "spruce_fence")
    d.fill(Box(0, 1, 2, 2, 1, 2), "cobblestone_wall")
    d.set(0, 1, 3, "cobblestone_wall")
    connect.connect(d)
    assert props(d, 1, 1, 0)["east"] == props(d, 1, 1, 0)["west"] == "true"
    mid, corner = props(d, 1, 1, 2), props(d, 0, 1, 2)
    assert mid["east"] == mid["west"] == "low" and mid["up"] == "false"
    assert corner["east"] == corner["south"] == "low" and corner["up"] == "true"
