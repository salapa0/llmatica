"""Feel: walkways 3 wide and rooms 3 high (docs/research/look-and-feel.md)."""

from llmatica import eyes, lint
from llmatica.design import Box, Design


def corridor(inner: int, length: int = 12, height: int = 3) -> Design:
    """A roofed corridor `inner` blocks wide, open at both ends, on its own floor (no site)."""
    w = inner + 2
    d = Design.empty("hall", w, height + 3, length)
    d.fill(Box(0, 0, 0, w - 1, 0, length - 1), "stone_bricks")
    d.fill(Box(0, 1, 0, 0, height, length - 1), "stone_bricks")
    d.fill(Box(w - 1, 1, 0, w - 1, height, length - 1), "stone_bricks")
    d.fill(Box(0, height + 1, 0, w - 1, height + 1, length - 1), "stone_bricks")
    return d


def rules(d, kind=None):
    return [i for i in lint.lint(d, ["comfort"])["issues"] if kind is None or i["rule"] == kind]


def test_a_two_wide_corridor_is_too_narrow():
    found = rules(corridor(2), "narrow_walkway")
    assert len(found) == 1 and "2 wide" in found[0]["message"] and "3" in found[0]["message"]


def test_a_three_wide_corridor_is_comfortable():
    assert rules(corridor(3)) == []


def test_a_doorway_between_rooms_is_not_a_narrow_walkway():
    d = Design.empty("house", 9, 6, 15)
    d.fill(Box(0, 0, 0, 8, 0, 14), "stone_bricks")
    d.fill(Box(0, 1, 0, 8, 4, 14), "oak_planks", "walls")
    d.fill(Box(0, 5, 0, 8, 5, 14), "oak_planks")
    d.fill(Box(1, 1, 7, 7, 4, 7), "oak_planks")                 # inner wall
    d.set(4, 1, 7, "oak_door[half=lower,facing=south]")
    d.set(4, 2, 7, "oak_door[half=upper,facing=south]")
    d.fill(Box(3, 1, 0, 5, 3, 0), "air")                        # 3-wide way in
    assert rules(d, "narrow_walkway") == []


def test_a_two_high_room_has_a_low_ceiling():
    found = rules(corridor(4, height=2), "low_ceiling")
    assert len(found) == 1 and "2 blocks" in found[0]["message"]
    assert rules(corridor(4, height=3), "low_ceiling") == []


def test_furniture_in_a_three_high_room_is_not_a_low_ceiling():
    d = corridor(4, height=3)
    for x, b in ((1, "chest[facing=east]"), (2, "crafting_table"), (3, "barrel[facing=up]"), (4, "bookshelf")):
        d.set(x, 1, 5, b)
    assert rules(d, "low_ceiling") == []


def test_a_big_hall_wants_a_taller_ceiling():
    hall = rules(corridor(10, length=10, height=3), "hall_ceiling")
    assert len(hall) == 1 and hall[0]["severity"] == "info" and "4" in hall[0]["message"]
    assert rules(corridor(10, length=10, height=4), "hall_ceiling") == []


def test_unreachable_wall_tops_are_not_walkways():
    d = corridor(3)
    d.fill(Box(0, 5, 0, 0, 5, 11), "stone_bricks")  # a 1-wide parapet on the roof edge, nobody goes up there
    assert rules(d) == []


def test_contact_sheet_stands_a_player_by_the_door_for_scale():
    d = Design.empty("hut", 9, 7, 9)
    d.fill(Box(0, 0, 0, 8, 0, 8), "stone")
    d.mark_as_terrain()
    d.fill(Box(2, 1, 2, 6, 4, 6), "oak_planks", "hollow")
    d.set(4, 1, 6, "oak_door[half=lower,facing=south]")
    d.set(4, 2, 6, "oak_door[half=upper,facing=south]")
    marked, pos = eyes.with_player(d)
    assert pos is not None and pos[1] == 1 and pos[2] == 7 and abs(pos[0] - 4) == 1
    assert marked.get(*pos) == eyes.PLAYER_BLOCK and marked.get(pos[0], 2, pos[2]) == eyes.PLAYER_BLOCK
    assert d.get(*pos) == "minecraft:air"  # the design itself is untouched
    _, info = eyes.contact_sheet(d, tile=(96, 60))
    assert info["player_marker"]["pos"] == list(pos) and "1.8" in info["player_marker"]["note"]


def test_an_open_doorway_still_gets_a_player_near_the_approach():
    d = Design.empty("hut", 11, 7, 11)
    d.fill(Box(0, 0, 0, 10, 0, 10), "stone")
    d.mark_as_terrain()
    d.fill(Box(2, 1, 2, 8, 4, 8), "oak_planks", "hollow")
    d.fill(Box(4, 1, 8, 6, 3, 8), "air")  # a 3-wide doorway, no door block
    d.entries = [(5, 1, 10)]
    marked, pos = eyes.with_player(d)
    assert pos is not None and pos[1] == 1 and pos[2] == 9  # in front of the build, toward the entry
    assert marked.get(*pos) == eyes.PLAYER_BLOCK
