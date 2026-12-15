"""Phase B: graded paths — stairs on risers, landings, no jumps, lights along the way."""

import pytest
from test_journey import flat, hut
from timing import best_time

from llmatica import journey, paths
from llmatica.design import Box

BLOCKS = dict(surface="dirt_path", stairs="cobblestone_stairs", fill="cobblestone")


def moves_along(d, cells):
    """The move kinds a player makes walking the path's feet spots in order."""
    wm = journey.walk_map(d)
    feet = [(x, y + 1, z) for x, y, z in cells]
    kinds = []
    for a, b in zip(feet, feet[1:]):
        k = dict(journey.neighbours(wm, a)).get(b)
        assert k is not None, f"can't walk {a} -> {b}"
        kinds.append((k, b[1] - a[1]))
    return kinds


def test_flat_ground_gets_a_straight_surfaced_path():
    d = flat(w=12, l=12)
    r = paths.build_path(d, (1, 4, 1), (1, 4, 10), **BLOCKS)
    assert len(r["cells"]) == 10 and r["rises"] == 0 and r["dug"] == r["filled"] == 0
    assert all(d.get(x, y, z) == "minecraft:dirt_path" for x, y, z in r["cells"])


def test_a_slope_gets_stairs_facing_uphill_and_no_jumps():
    d = flat(w=12, l=14)
    for i in range(3):  # three 1-high terraces climbing south
        d.fill(Box(0, 4, 6 + 2 * i, 11, 4 + i, 13), "stone")
    d.mark_as_terrain()
    r = paths.build_path(d, (5, 4, 1), (5, 7, 12), **BLOCKS)
    assert r["rises"] == 3
    stairs = [c for c in r["cells"] if "cobblestone_stairs" in d.get(*c)]
    assert len(stairs) == 3 and all("facing=south" in d.get(*c) for c in stairs)
    assert {k for k, _ in moves_along(d, r["cells"])} <= {"walk", "stairs", "drop"}


def test_a_tall_climb_gets_landings():
    d = flat(w=8, l=24, h=16)
    for i in range(6):  # 6 terraces of 1, each 1 long: a straight climb of 6 with no room for landings
        d.fill(Box(0, 4, 6 + i, 7, 4 + i, 23), "stone")
    d.mark_as_terrain()
    r = paths.build_path(d, (3, 4, 1), (3, 10, 20), **BLOCKS)
    assert r["rises"] == 6 and r["max_run"] <= paths.MAX_RUN
    kinds = moves_along(d, r["cells"])
    assert all(k != "jump" for k, _ in kinds)


def test_a_two_block_step_is_cut_or_filled_into_single_steps():
    d = flat(w=6, l=16)
    d.fill(Box(0, 4, 8, 5, 5, 15), "stone")  # a 2-high wall-step across the whole plot
    d.mark_as_terrain()
    r = paths.build_path(d, (2, 4, 1), (2, 6, 14), **BLOCKS)
    assert r["dug"] + r["filled"] > 0 and r["max_step"] == 1
    assert all(k != "jump" and dy >= -1 for k, dy in moves_along(d, r["cells"]))


def test_the_path_goes_round_the_build():
    d = flat(w=16, l=16)
    hut(d, x=5, y=4, z=5)  # x5..9 z5..9
    r = paths.build_path(d, (7, 4, 1), (7, 4, 14), **BLOCKS)
    assert not any(5 <= x <= 9 and 5 <= z <= 9 for x, _, z in r["cells"])


def test_lights_sit_beside_the_path_every_few_blocks():
    d = flat(w=12, l=20)
    r = paths.build_path(d, (5, 4, 1), (5, 4, 18), light="lantern", light_every=6, **BLOCKS)
    assert len(r["lights"]) == 3
    path_cols = {(x, z) for x, _, z in r["cells"]}
    for x, y, z in r["lights"]:
        assert d.get(x, y, z) == "minecraft:lantern" and (x, z) not in path_cols and abs(x - 5) == 1


def test_a_slab_softens_a_single_rise():
    d = flat(w=8, l=12)
    d.fill(Box(0, 4, 6, 7, 4, 11), "stone")  # one 1-high step
    d.mark_as_terrain()
    r = paths.build_path(d, (3, 4, 1), (3, 5, 10), slab="cobblestone_slab", **BLOCKS)
    assert any("cobblestone_slab" in d.get(x, y + 1, z) for x, y, z in r["cells"])
    assert all(k in ("walk", "stairs") for k, _ in moves_along_feet(d, r))


def moves_along_feet(d, r):
    """Like moves_along, but a slab cell's feet sit on the slab (one higher)."""
    wm = journey.walk_map(d)
    feet = [(x, y + 2, z) if "slab" in d.get(x, y + 1, z) else (x, y + 1, z) for x, y, z in r["cells"]]
    return [(dict(journey.neighbours(wm, a)).get(b), b[1] - a[1]) for a, b in zip(feet, feet[1:])]


def test_unreachable_goal_explains_itself():
    d = flat(w=8, l=12)
    with pytest.raises(ValueError, match="no graded path"):
        paths.build_path(d, (1, 4, 1), (1, 11, 10), **BLOCKS)  # 7 up in the air over flat ground


def test_door_goal_is_outside_even_under_a_porch_roof():
    d = flat(w=16, l=16)
    hut(d, x=5, y=4, z=3)  # door (7, 4, 7) facing south
    assert paths.door_goal(d) == (7, 4, 8)
    d.fill(Box(5, 7, 8, 9, 7, 9), "oak_slab[type=bottom]")  # porch roof over the doorstep
    assert paths.door_goal(d) == (7, 4, 8)


def test_the_path_keeps_an_awning_over_the_doorstep():
    d = flat(w=16, l=16)
    hut(d, x=5, y=4, z=3)  # door (7, 4, 7), doorstep feet (7, 4, 8)
    d.fill(Box(6, 6, 8, 8, 6, 8), "oak_slab[type=bottom]")  # awning 2 above the doorstep
    r = paths.build_path(d, (7, 4, 14), paths.door_goal(d), **BLOCKS)
    assert all(d.get(x, 6, 8) == "minecraft:oak_slab[type=bottom]" for x in (6, 7, 8))
    assert r["dug"] == 0 and r["cleared"] == 0


def test_the_path_climbs_onto_a_built_pad_to_reach_the_door():
    d = flat(w=16, l=18)
    d.fill(Box(3, 4, 1, 11, 4, 9), "cobblestone")  # a raised pad, as prepare_foundation makes
    hut(d, x=5, y=5, z=3)  # door (7, 5, 7), doorstep feet (7, 5, 8) on the pad
    r = paths.build_path(d, (7, 4, 15), paths.door_goal(d), **BLOCKS)
    assert r["cells"][-1] == (7, 4, 8) and r["max_step"] == 1
    assert d.get(5, 8, 3) == "minecraft:oak_planks"  # the hut roof is untouched


def test_lights_never_land_on_the_build_beside_the_path():
    d = flat(w=12, l=16)
    hut(d, x=1, y=4, z=5)  # walls x1..5 z5..9, roof y7: the only side of an x=0 path
    r = paths.build_path(d, (0, 4, 1), (0, 4, 14), light="lantern", light_every=2, **BLOCKS)
    assert r["lights"] and all(y == 4 for _, y, _ in r["lights"])


def test_a_long_flat_path_plans_quickly_and_a_walled_off_goal_fails_quickly():

    d = flat(w=200, l=200, h=10)
    route, took = best_time(lambda: paths.plan(d, (0, 4, 0), (199, 4, 199)))
    assert len(route) == 399 and took < 2.0
    d.fill(Box(97, 4, 97, 103, 9, 103), "stone", mode="walls")
    d.fill(Box(98, 4, 98, 102, 9, 102), "air")
    d.mark_as_terrain()  # a 9-high ring of rock round the goal: no graded way in
    route, took = best_time(lambda: paths.plan(d, (0, 4, 0), (100, 4, 100)))
    assert route == [] and took < 2.0


def test_a_wide_path_lays_the_same_surface_either_side():
    d = flat(w=12, l=12)
    r = paths.build_path(d, (3, 4, 1), (3, 4, 10), width=3, **BLOCKS)
    for x, y, z in r["cells"]:
        assert all(d.get(x + k, y, z) == "minecraft:dirt_path" for k in (-1, 0, 1)), (x, z)
    assert d.get(1, r["cells"][3][1], 4) != "minecraft:dirt_path"  # only 3 wide
    five = flat(w=12, l=12)
    r5 = paths.build_path(five, (5, 4, 1), (5, 4, 10), width=5, **BLOCKS)
    x, y, z = r5["cells"][4]
    assert [five.get(x + k, y, z) == "minecraft:dirt_path" for k in range(-3, 4)] == [False] + [True] * 5 + [False]


def test_a_wide_path_climbs_with_stairs_across_its_whole_width():
    d = flat(w=12, l=14)
    for i in range(3):
        d.fill(Box(0, 4, 6 + 2 * i, 11, 4 + i, 13), "stone")
    d.mark_as_terrain()
    r = paths.build_path(d, (5, 4, 1), (5, 7, 12), width=3, **BLOCKS)
    stairs = [c for c in r["cells"] if "cobblestone_stairs" in d.get(*c)]
    for x, y, z in stairs:
        assert all("cobblestone_stairs[facing=south" in d.get(x + k, y, z) for k in (-1, 1))
    wm = journey.walk_map(d)
    reach = journey.reachable(wm, [(4, 4, 1)])  # feet on the left lane at the start
    assert reach[4, 7, 12]


def test_a_wide_path_steps_round_the_build_not_through_it():
    d = flat(w=12, l=12)
    d.mark_as_terrain()
    d.fill(Box(4, 4, 5, 8, 6, 6), "oak_planks")  # a wall beside the lane
    r = paths.build_path(d, (3, 4, 1), (3, 4, 10), width=3, **BLOCKS)
    assert d.get(4, 4, 5) == "minecraft:oak_planks"  # the side lane never paves the build
    assert r["cells"]
