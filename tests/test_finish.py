"""Finish lint: the things that read as unfinished in-game (symmetry, pane bends, roof edges,
floors to the threshold, raw terrain seams)."""

from llmatica import lint
from llmatica.design import Box, Design


def found(d, rule):
    return [i for i in lint.lint(d, ["finish"], limit=200)["issues"] if i["rule"] == rule]


def door(d, x, y, z, facing="south"):
    d.set(x, y, z, f"oak_door[half=lower,facing={facing}]")
    d.set(x, y + 1, z, f"oak_door[half=upper,facing={facing}]")


# ---------------------------------------------------------------- panes

def test_panes_may_bend_where_pane_meets_pane():
    d = Design.empty("p", 10, 4, 10)
    for x in range(2, 6):
        d.set(x, 1, 2, "glass_pane")
    for z in range(3, 6):
        d.set(2, 1, z, "glass_pane")
    assert not found(d, "pane_corner")  # panes may bend pane-to-pane; only a pane meeting a block must run straight


def test_a_pane_bending_against_a_block_is_flagged():
    d = Design.empty("p", 10, 4, 10)
    for x in range(3, 6):
        d.set(x, 1, 2, "glass_pane")
    d.set(2, 1, 2, "glass_pane")
    d.set(2, 1, 3, "spruce_log")  # the corner pane turns into a pillar
    assert [h["local"] for h in found(d, "pane_corner")] == [[2, 1, 2]]


def test_a_pane_run_with_a_post_behind_it_bends():
    d = Design.empty("p", 10, 4, 10)
    d.set(1, 1, 2, "oak_planks")
    d.set(6, 1, 2, "oak_planks")
    for x in range(2, 6):
        d.set(x, 1, 2, "glass_pane")
    d.set(4, 1, 1, "spruce_log")  # a post right behind the glass: the pane there joins it too
    assert [h["local"] for h in found(d, "pane_corner")] == [[4, 1, 2]]


def test_a_straight_pane_run_between_full_blocks_is_fine():
    d = Design.empty("p", 10, 4, 10)
    d.set(1, 1, 2, "oak_planks")
    d.set(6, 1, 2, "oak_planks")
    for x in range(2, 6):
        d.set(x, 1, 2, "glass_pane")
    assert not found(d, "pane_corner")


# ---------------------------------------------------------------- symmetry

def house(width_hi=11, door_xs=(6,)):
    d = Design.empty("h", 16, 8, 12)
    d.fill(Box(1, 0, 1, width_hi, 5, 8), "oak_planks", "hollow")
    for x in door_xs:
        door(d, x, 1, 8)
    return d


def test_a_centred_door_is_symmetric():
    assert not found(house(), "off_centre")


def test_twin_doors_centred_on_an_even_front_are_symmetric():
    assert not found(house(width_hi=12, door_xs=(6, 7)), "off_centre")


def test_a_door_off_the_centre_line_is_flagged():
    hits = found(house(door_xs=(4,)), "off_centre")
    assert len(hits) == 1 and "south" in hits[0]["message"]


def test_a_lantern_off_the_door_axis_is_flagged():
    d = house()
    d.set(7, 4, 9, "lantern[hanging=true]")
    d.fill(Box(1, 5, 9, 11, 5, 9), "spruce_planks")  # a beam over the porch for it to hang from
    assert found(d, "off_centre")


def test_asymmetry_forced_by_the_terrain_is_fine():
    d = Design.empty("c", 16, 8, 12)
    d.fill(Box(11, 3, 9, 12, 5, 10), "stone")  # a rock spur in front of the east side
    d.mark_as_terrain()
    d.fill(Box(2, 0, 1, 10, 5, 8), "oak_planks", "hollow")  # centre x = 6
    door(d, 6, 1, 8)
    d.fill(Box(1, 5, 9, 10, 5, 9), "spruce_planks")  # the eave stops at the rock on the east (x=11)
    assert not found(d, "off_centre")


def test_an_inner_opening_off_the_entrance_axis_is_flagged():
    d = house()
    d.fill(Box(2, 1, 4, 10, 4, 4), "oak_planks")  # an inner wall facing the front door
    d.clear(Box(7, 1, 4, 9, 2, 4))  # 3-wide opening centred on x=8, door axis is x=6
    hits = found(d, "off_centre")
    assert hits and "opening" in hits[0]["message"]


def test_an_inner_opening_on_the_axis_is_fine():
    d = house()
    d.fill(Box(2, 1, 4, 10, 4, 4), "oak_planks")
    d.clear(Box(5, 1, 4, 7, 2, 4))  # centred on x=6
    assert not found(d, "off_centre")


# ---------------------------------------------------------------- roof edges

def gable(rows=3, x0=1, x1=9, widen=None):
    """Stair gable, ridge along x: front rows at z=1.. climbing north, back rows climbing south."""
    d = Design.empty("r", 12, 10, 10)
    for k in range(rows):
        a, b = (x0 - 1, x1 + 1) if widen == k else (x0, x1)
        for x in range(a, b + 1):
            d.set(x, 3 + k, 1 + k, "oak_stairs[facing=south,half=bottom]")
            d.set(x, 3 + k, 7 - k, "oak_stairs[facing=north,half=bottom]")
    for x in range(x0, x1 + 1):
        d.set(x, 3 + rows, 4, "oak_slab[type=bottom]")
    return d


def test_a_clean_gable_has_an_even_edge():
    assert not found(gable(), "uneven_overhang")


def test_an_upper_row_sticking_out_past_the_one_below_is_flagged():
    hits = found(gable(widen=1), "uneven_overhang")
    assert hits and "overhang" in hits[0]["message"]


def test_a_hip_roof_steps_in_and_is_fine():
    d = Design.empty("r", 12, 10, 10)
    for k in range(3):
        for x in range(1 + k, 10 - k):
            d.set(x, 3 + k, 1 + k, "oak_stairs[facing=south,half=bottom]")
            d.set(x, 3 + k, 7 - k, "oak_stairs[facing=north,half=bottom]")
    assert not found(d, "uneven_overhang")


def test_a_row_cut_short_by_the_hill_is_fine():
    d = Design.empty("r", 12, 10, 10)
    d.fill(Box(10, 0, 0, 11, 9, 9), "stone")  # the hill on the east
    d.set(9, 3, 1, "stone")
    d.set(9, 3, 7, "stone")
    d.mark_as_terrain()
    for k in range(3):
        for x in range(1, 10 if k else 9):  # the eave row stops at the rock at x=9
            d.set(x, 3 + k, 1 + k, "oak_stairs[facing=south,half=bottom]")
            d.set(x, 3 + k, 7 - k, "oak_stairs[facing=north,half=bottom]")
    assert not found(d, "uneven_overhang")


# ---------------------------------------------------------------- floors

def floored_house(threshold="spruce_planks"):
    d = house()
    d.fill(Box(2, 0, 2, 10, 0, 7), "spruce_planks")
    d.set(6, 0, 8, threshold)
    return d


def test_floor_under_the_door_matches_the_room():
    assert not found(floored_house(), "threshold_floor")


def test_a_different_block_under_the_door_is_flagged():
    hits = found(floored_house(threshold="cobblestone"), "threshold_floor")
    assert hits and hits[0]["local"] == [6, 0, 8]


def porch_site(floor_porch):
    d = Design.empty("s", 16, 8, 14)
    d.fill(Box(0, 0, 0, 15, 0, 13), "grass_block")
    d.mark_as_terrain()
    d.fill(Box(1, 1, 1, 11, 5, 8), "oak_planks", "hollow")
    d.fill(Box(2, 1, 2, 10, 1, 7), "spruce_planks")
    door(d, 6, 2, 8)
    d.fill(Box(1, 5, 9, 11, 5, 11), "spruce_planks")  # porch roof
    for x in (1, 11):
        d.fill(Box(x, 1, 11, x, 4, 11), "spruce_log")
    if floor_porch:
        d.fill(Box(1, 0, 9, 11, 0, 11), "spruce_planks")
    return d


def test_a_covered_porch_on_bare_ground_is_flagged():
    hits = found(porch_site(False), "bare_covered_floor")
    assert len(hits) == 1 and "grass_block" in hits[0]["message"]


def test_a_floored_porch_is_fine():
    assert not found(porch_site(True), "bare_covered_floor")


def test_ground_under_a_tree_is_not_a_porch():
    d = Design.empty("t", 12, 10, 12)
    d.fill(Box(0, 0, 0, 11, 0, 11), "grass_block")
    d.fill(Box(3, 5, 3, 7, 6, 7), "oak_leaves")
    d.mark_as_terrain()
    d.fill(Box(8, 1, 8, 10, 3, 10), "oak_planks")  # some build elsewhere
    assert not found(d, "bare_covered_floor")


# ---------------------------------------------------------------- terrain seams

def test_dirt_sitting_on_the_roof_is_flagged():
    d = gable()
    d.set(5, 5, 2, "dirt")  # terrain on top of the second front row
    d.terrain = d.data.copy()
    d.terrain[d.data != d.index_of("dirt")] = 0  # only the dirt is site; the roof is the build
    hits = found(d, "terrain_on_roof")
    assert hits and hits[0]["local"] == [5, 4, 2]


def seam_site(between=None):
    d = Design.empty("w", 14, 8, 14)
    d.fill(Box(0, 0, 0, 3, 5, 9), "dirt")  # a cliff whose south face is at z=9
    d.mark_as_terrain()
    if between:
        d.fill(Box(4, 0, 9, 4, 5, 9), between)
    d.fill(Box(5 if between else 4, 0, 9, 9, 5, 9), "oak_planks")  # a wall flush with the cliff face
    return d


def test_wood_flush_against_raw_dirt_is_a_seam():
    hits = found(seam_site(), "raw_seam")
    assert len(hits) == 1 and "6" in hits[0]["message"]


def test_a_stone_course_between_wood_and_dirt_is_fine():
    assert not found(seam_site(between="cobblestone"), "raw_seam")


def test_a_centred_opening_does_not_hide_an_off_centre_one_further_in():
    d = house()
    d.fill(Box(2, 1, 6, 10, 4, 6), "oak_planks")
    d.clear(Box(5, 1, 6, 7, 2, 6))  # centred on the door
    d.fill(Box(2, 1, 3, 10, 4, 3), "oak_planks")
    d.clear(Box(7, 1, 3, 9, 2, 3))  # the next wall's opening is off to the east
    hits = found(d, "off_centre")
    assert hits and "x=7..9" in hits[0]["message"]
