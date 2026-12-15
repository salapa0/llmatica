"""Handoff: the build order and the note saved beside each schematic."""

from llmatica import handoff
from llmatica.design import Box, Design


def cut_and_build():
    d = Design.empty("site", 12, 14, 12)
    d.fill(Box(0, 0, 0, 11, 5, 11), "stone")
    d.mark_as_terrain()
    d.clear(Box(3, 4, 3, 8, 5, 8))  # dig a 6x2x6 pit (72 blocks)
    d.fill(Box(3, 3, 3, 8, 3, 8), "spruce_planks")  # floor (replaces stone, still placed)
    d.fill(Box(3, 4, 3, 8, 11, 8), "oak_planks", "walls")
    d.set(5, 4, 3, "oak_door[half=lower,facing=north]")
    d.set(5, 5, 3, "oak_door[half=upper,facing=north]")
    d.set(4, 6, 3, "glass_pane")
    d.set(5, 10, 5, "lantern[hanging=true]")
    return d


def test_build_order_digs_first_then_climbs_and_leaves_the_fragile_bits_last():
    steps = handoff.build_order(cut_and_build())
    assert steps[0]["do"] == "dig out" and steps[0]["blocks"] == 72 - 40 and steps[0]["y"] == [4, 5]
    layers = [s for s in steps if s["do"] == "place layers"]
    assert [s["y"] for s in layers] == [[3, 6], [7, 10], [11, 11]]
    assert layers[0]["main"][0][0] == "oak_planks"
    last = steps[-1]
    assert last["do"] == "last: doors, glass and lights" and last["blocks"] == 4
    placed = sum(s["blocks"] for s in steps if s["do"] != "dig out")
    assert placed == cut_and_build().build_summary()["placed_blocks"]
    assert [s["step"] for s in steps] == list(range(1, len(steps) + 1))


def test_build_order_uses_world_y_when_the_origin_is_known():
    d = cut_and_build()
    d.world_origin = (100, 60, -40)
    steps = handoff.build_order(d)
    assert steps[0]["y"] == [64, 65]


def test_the_handoff_note_has_placement_shopping_and_steps():
    d = cut_and_build()
    d.world_origin = (100, 60, -40)
    text = handoff.markdown(d, "site_v3.litematic", place_at=[100, 60, -40])
    assert "site_v3.litematic" in text and "100, 60, -40" in text
    assert "oak_planks" in text and "stacks" in text
    assert "1. **dig out**" in text and "doors, glass and lights" in text


def test_an_empty_design_has_no_steps():
    assert handoff.build_order(Design.empty("e", 4, 4, 4)) == []
