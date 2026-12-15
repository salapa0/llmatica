"""v3 architecture rulebook, slice 1: hierarchy, bay rhythm, base course, forecourt."""

from llmatica import lint
from llmatica.design import Box, Design


def found(d, rule):
    return [i for i in lint.lint(d, ["architecture"], limit=100)["issues"] if i["rule"] == rule]


def door(d, x, y, z):
    d.set(x, y, z, "oak_door[half=lower,facing=south]")
    d.set(x, y + 1, z, "oak_door[half=upper,facing=south]")


# ---------------------------------------------------------------- hierarchy

def test_one_plain_box_has_no_hierarchy():
    d = Design.empty("b", 20, 10, 16)
    d.fill(Box(1, 0, 1, 11, 5, 9), "oak_planks", "hollow")
    hits = found(d, "single_box")
    assert len(hits) == 1 and "secondary" in hits[0]["message"]


def test_a_main_volume_with_a_wing_has_hierarchy():
    d = Design.empty("b", 20, 10, 16)
    d.fill(Box(1, 0, 1, 11, 6, 9), "oak_planks", "hollow")
    d.fill(Box(12, 0, 3, 17, 4, 7), "oak_planks", "hollow")  # a lower wing off the east side
    assert not found(d, "single_box")


# ---------------------------------------------------------------- rhythm

def facade(piers, door_x=None):
    """A 15-wide front (x1..15) at z=8: glass between oak-log piers, optional door."""
    d = Design.empty("f", 18, 8, 12)
    d.fill(Box(1, 0, 1, 15, 5, 8), "oak_planks", "hollow")
    d.fill(Box(2, 1, 8, 14, 3, 8), "glass_pane")
    for x in piers:
        d.fill(Box(x, 1, 8, x, 3, 8), "oak_log")
    if door_x is not None:
        door(d, door_x, 1, 8)
    return d


def test_even_bays_either_side_of_the_door_keep_rhythm():
    assert not found(facade([4, 12], door_x=8), "uneven_rhythm")


def test_uneven_piers_break_the_rhythm():
    hits = found(facade([3, 12], door_x=8), "uneven_rhythm")
    assert hits and "spacing" in hits[0]["message"]


def test_an_even_number_of_bays_has_no_middle():
    hits = found(facade([4, 8, 12]), "even_bays")
    assert hits and "4 bays" in hits[0]["message"]
    assert not found(facade([5, 11]), "even_bays")  # 3 bays


# ---------------------------------------------------------------- base course

def test_walls_of_one_block_top_to_bottom_have_no_base():
    d = Design.empty("b", 16, 10, 16)
    d.fill(Box(1, 0, 1, 11, 6, 9), "oak_planks", "hollow")
    assert found(d, "no_base_course")


def test_a_stone_base_course_is_fine():
    d = Design.empty("b", 16, 10, 16)
    d.fill(Box(1, 0, 1, 11, 6, 9), "oak_planks", "hollow")
    d.fill(Box(1, 0, 1, 11, 1, 9), "cobblestone", "walls")
    assert not found(d, "no_base_course")


# ---------------------------------------------------------------- forecourt

def site_house(cliff_at=None):
    d = Design.empty("s", 20, 12, 22)
    d.fill(Box(0, 0, 0, 19, 2, 21), "grass_block")
    if cliff_at is not None:
        d.fill(Box(0, 3, cliff_at, 19, 9, 21), "stone")
    d.mark_as_terrain()
    d.fill(Box(4, 3, 2, 14, 8, 9), "oak_planks", "hollow")
    door(d, 9, 4, 9)
    return d


def test_a_door_onto_open_ground_has_a_forecourt():
    assert not found(site_house(), "no_forecourt")


def test_a_door_hard_against_a_cliff_has_no_forecourt():
    hits = found(site_house(cliff_at=12), "no_forecourt")
    assert hits and "forecourt" in hits[0]["message"]


def test_free_designs_skip_the_forecourt():
    d = Design.empty("b", 16, 10, 16)
    d.fill(Box(1, 0, 1, 11, 6, 9), "oak_planks", "hollow")
    door(d, 6, 1, 9)
    assert not found(d, "no_forecourt")


# ---------------------------------------------------------------- prospect-refuge

def lookout(cliff_at=None, window=True):
    d = Design.empty("s", 20, 12, 40)
    d.fill(Box(0, 0, 0, 19, 2, 39), "grass_block")
    if cliff_at is not None:
        d.fill(Box(0, 3, cliff_at, 19, 11, 39), "stone")
    d.mark_as_terrain()
    d.fill(Box(4, 3, 2, 14, 8, 9), "oak_planks", "hollow")
    door(d, 9, 4, 9)
    if window:
        d.fill(Box(5, 5, 9, 7, 6, 9), "glass_pane")
    return d


def test_a_window_onto_a_long_view_is_a_prospect():
    assert not found(lookout(), "no_prospect")


def test_windows_onto_a_close_cliff_give_no_prospect():
    hits = found(lookout(cliff_at=13), "no_prospect")
    assert hits and "view" in hits[0]["message"]


def test_a_room_with_no_window_has_no_prospect():
    assert found(lookout(window=False), "no_prospect")


def test_a_tall_hall_still_counts_as_shelter():
    d = Design.empty("s", 20, 16, 40)
    d.fill(Box(0, 0, 0, 19, 2, 39), "grass_block")
    d.mark_as_terrain()
    d.fill(Box(4, 3, 2, 14, 12, 9), "oak_planks", "hollow")  # 8 blocks of headroom
    door(d, 9, 4, 9)
    assert found(d, "no_prospect")


# ---------------------------------------------------------------- approach sequence

def approach(gap_z=None, gap_to_door=False):
    """A house at the north end (door at z=9 facing south), players arrive at the south edge z=39."""
    d = Design.empty("s", 24, 14, 40)
    d.fill(Box(0, 0, 0, 23, 2, 39), "grass_block")
    if gap_z is not None:  # garden walls across the plot leaving a 3-wide gap at x=10..12
        z2 = 10 if gap_to_door else gap_z + 3
        for x1, x2 in ((0, 9), (13, 23)):
            d.fill(Box(x1, 3, min(gap_z, z2), x2, 6, max(gap_z, z2)), "stone")
    d.mark_as_terrain()
    d.fill(Box(6, 3, 2, 16, 8, 9), "oak_planks", "hollow")
    door(d, 11, 4, 9)
    d.entries = [(11, 3, 39)]
    return d


def test_an_open_lawn_all_the_way_is_a_flat_approach():
    hits = found(approach(), "flat_approach")
    assert hits and "pinch" in hits[0]["message"]


def test_a_pinch_then_a_forecourt_is_compress_and_release():
    assert not found(approach(gap_z=20), "flat_approach")


def test_a_pinch_that_runs_to_the_door_never_releases():
    hits = found(approach(gap_z=20, gap_to_door=True), "flat_approach")
    assert hits and "open" in hits[0]["message"]


def test_no_entries_no_approach_check():
    d = approach()
    d.entries = []
    assert not found(d, "flat_approach")


def test_entries_nobody_can_stand_on_skip_the_approach_check():
    d = approach()
    d.entries = [(11, 0, 39)]  # inside the ground
    assert not found(d, "flat_approach")
