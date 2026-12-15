"""Phase B: where a player can stand and walk (walkability graph, reachability from the plot edges)."""

import numpy as np
import pytest
from timing import best_time

from llmatica import journey
from llmatica.design import Box, Design


def flat(w=12, l=12, h=12, ground=3):
    d = Design.empty("site", w, h, l)
    d.fill(Box(0, 0, 0, w - 1, ground, l - 1), "stone")
    d.mark_as_terrain()
    return d


def reach(d, entries=None):
    wm = journey.walk_map(d)
    seeds = entries if entries is not None else journey.edge_entries(wm)
    return wm, journey.reachable(wm, seeds)


def test_flat_ground_everyone_can_walk_everywhere():
    wm, r = reach(flat())
    assert wm.stand[:, 4, :].all() and wm.stand.sum() == 144  # feet on y=4, one per column
    assert r[wm.stand].all()


def test_one_high_wall_is_jumped_two_high_is_not():
    d = flat()
    d.fill(Box(4, 4, 4, 8, 4, 8), "stone", mode="walls")  # 1 high ring: jump over
    wm, r = reach(d)
    assert r[6, 4, 6]
    d.fill(Box(4, 5, 4, 8, 5, 8), "stone", mode="walls")  # now 2 high: the inside is cut off
    wm, r = reach(d)
    assert wm.stand[6, 4, 6] and not r[6, 4, 6]


def test_drops_of_three_are_fine_four_is_not_and_pits_are_one_way():
    d = flat(ground=6)
    d.fill(Box(5, 4, 5, 6, 6, 6), "air")  # pit 3 deep: feet at y=4
    wm, r = reach(d)
    assert r[5, 4, 5]
    seeds_in_pit = [(5, 4, 5)]
    out = journey.reachable(wm, seeds_in_pit)
    assert not out[0, 7, 0]  # can't climb 3 blocks back out
    d.fill(Box(5, 3, 5, 6, 3, 6), "air")  # 4 deep
    wm, r = reach(d)
    assert wm.stand[5, 3, 5] and not r[5, 3, 5]


def test_stairs_climb_a_cliff_and_the_edge_says_so():
    d = flat(ground=3)
    d.fill(Box(6, 4, 0, 11, 6, 11), "stone")  # 3-high cliff on the east half, top at y=6
    for i, y in enumerate((4, 5, 6)):
        d.set(3 + i, y, 5, "oak_stairs[facing=east,half=bottom,shape=straight]")
        for yy in range(4, y):
            d.set(3 + i, yy, 5, "stone")  # stairs on a solid stepped base
    wm, r = reach(d, entries=[(0, 4, 5)])
    assert r[8, 7, 5]  # top of the cliff
    kinds = {k for _, k in journey.neighbours(wm, (2, 4, 5))}
    assert "stairs" in kinds


def test_doors_let_you_in_walls_do_not():
    d = flat()
    d.fill(Box(3, 4, 3, 9, 7, 9), "oak_planks", mode="walls")
    wm, r = reach(d)
    assert not r[6, 4, 6]
    d.set(6, 4, 3, "oak_door[facing=south,half=lower,hinge=left,open=false]")
    d.set(6, 5, 3, "oak_door[facing=south,half=upper,hinge=left,open=false]")
    wm, r = reach(d)
    assert r[6, 4, 6]


def test_one_high_tunnel_is_not_walkable_and_water_is_not_a_floor():
    d = flat(ground=6)
    d.fill(Box(0, 4, 5, 11, 4, 5), "air")  # 1-high tunnel at y=4 (blocks above stay)
    wm, _ = reach(d)
    assert not wm.stand[:, 4, 5].any()
    w = flat()
    w.fill(Box(4, 3, 4, 6, 3, 6), "water")
    wm, _ = reach(w)
    assert not wm.stand[5, 4, 5] and wm.stand[5, 3, 5]  # stand on the bottom, not on the water


def test_summary_counts():
    d = flat()
    d.fill(Box(3, 4, 3, 9, 7, 9), "oak_planks", mode="walls")
    wm = journey.walk_map(d)
    s = journey.summary(wm, journey.reachable(wm, journey.edge_entries(wm)))
    assert s["standable_spots"] == int(wm.stand.sum())
    assert s["unreachable_spots"] == 25 + 24  # the 5x5 room floor and the tops of its 2-high walls
    assert s["unreachable_on_build"] == 24  # wall tops: their floor is part of the build
    assert 0 < s["reachable_share"] < 1
    assert isinstance(np.asarray(s["unreachable_example"]).tolist(), list)


def test_walk_map_render_marks_reachable_and_cut_off():
    import io

    from PIL import Image

    d = flat()
    d.fill(Box(3, 4, 3, 9, 7, 9), "oak_planks", mode="walls")
    wm = journey.walk_map(d)
    r = journey.reachable(wm, journey.edge_entries(wm))
    img = Image.open(io.BytesIO(journey.render_walk_png(wm, r, journey.edge_entries(wm), scale=10))).convert("RGB")
    a = np.asarray(img)
    cap = 16  # caption strip on top
    centre = a[cap + 6 * 10 + 5, 6 * 10 + 5]  # inside the closed room: cut off
    outside = a[cap + 1 * 10 + 5, 1 * 10 + 5]  # reachable ground
    assert centre[0] > centre[1] and outside[1] > outside[0]  # red vs green


def test_entries_accept_columns():
    d = flat()
    wm = journey.walk_map(d)
    assert journey.resolve_entries(wm, [[2, 7], [5, 4, 5]]) == [(2, 4, 7), (5, 4, 5)]


def hut(d, x=3, y=4, z=3, door="oak_door"):
    """5x5 room, 3 high walls + roof, door in the south wall at (x+2, y, z+4)."""
    d.fill(Box(x, y, z, x + 4, y + 2, z + 4), "oak_planks", mode="walls")
    d.fill(Box(x, y + 3, z, x + 4, y + 3, z + 4), "oak_planks")
    d.set(x + 2, y, z + 4, f"{door}[facing=south,half=lower]")
    d.set(x + 2, y + 1, z + 4, f"{door}[facing=south,half=upper]")
    return d


def test_a_door_you_can_walk_to_is_fine():
    from llmatica import lint

    d = hut(flat(w=14, l=14))
    assert lint.lint(d, ["reach"])["issue_count"] == 0


def test_a_hut_on_a_pillar_has_an_unreachable_door_and_room():
    from llmatica import lint

    d = flat(w=14, l=14, h=16)
    d.fill(Box(2, 4, 2, 8, 8, 9), "stone")  # pillar 5 above the ground, no way up
    hut(d, y=9)
    res = lint.lint(d, ["reach"])
    assert res["by_rule"] == {"door_unreachable": 1, "room_unreachable": 1}
    room = [i for i in res["issues"] if i["rule"] == "room_unreachable"][0]
    assert "9 spots" in room["message"]  # the 3x3 inside


def test_entries_stored_on_the_design_are_used_and_survive_clone_and_resize():
    from llmatica import lint

    d = flat(w=14, l=14)
    d.fill(Box(0, 4, 7, 13, 5, 7), "stone")  # 2-high wall splits north from south
    hut(d, z=1)  # hut in the north half, door at (5, 4, 5)
    assert lint.lint(d, ["reach"])["issue_count"] == 0  # the north edge reaches it
    d.entries = [(6, 4, 12)]  # the player only comes from the south
    assert lint.lint(d, ["reach"])["by_rule"].get("door_unreachable") == 1
    assert d.clone().entries == [(6, 4, 12)]
    d.resize(16, 12, 16, shift_x=1, shift_z=2)
    assert d.entries == [(7, 4, 14)]
    d.resize(4, 12, 4)
    assert d.entries == []


def test_guessed_entries_prefer_paths_then_the_side_that_reaches_most():
    d = flat(w=16, l=16)
    d.fill(Box(0, 4, 0, 15, 6, 7), "stone")  # north half is a plateau 3 up: drop off it, can't climb it
    g = journey.guess_entries(journey.walk_map(d))
    assert g[0]["side"] == "n" and g[0]["reaches_share"] == 1.0
    assert all(e["reaches_share"] < 1.0 for e in g if e["spot"][1] == 4)
    d.fill(Box(15, 3, 11, 15, 3, 13), "dirt_path")  # a path coming in from the east, low side
    g = journey.guess_entries(journey.walk_map(d))
    assert g[0]["side"] == "e" and g[0]["on_path"] and g[0]["spot"] == [15, 4, 12]


def test_approach_direction_points_at_the_nearest_entry():
    d = hut(flat(w=14, l=14))  # hut x3..7 z3..7, centre (5, 5)
    assert journey.approach_direction(d) is None
    d.entries = [(5, 4, 13)]
    assert journey.approach_direction(d) == "s"
    d.entries = [(13, 4, 13), (0, 4, 6)]  # the west one is nearer
    assert journey.approach_direction(d) == "w"
    d.entries = [(13, 4, 0)]
    assert journey.approach_direction(d) == "ne"


def _slow_reach(wm, entries):
    """Reference: the per-cell BFS over journey.neighbours (the movement rules themselves)."""
    from collections import deque

    steps = np.full(wm.stand.shape, -1, np.int32)
    q = deque()
    for e in entries:
        if wm.stand[e] and steps[e] < 0:
            steps[e] = 0
            q.append(e)
    while q:
        c = q.popleft()
        for n, _ in journey.neighbours(wm, c):
            if steps[n] < 0:
                steps[n] = steps[c] + 1
                q.append(n)
    return steps


def rough(seed):
    rng = np.random.default_rng(seed)
    d = Design.empty("rough", 14, 12, 13)
    hm = rng.integers(1, 8, size=(14, 13))
    for x in range(14):
        for z in range(13):
            d.fill(Box(x, 0, z, x, int(hm[x, z]), z), "stone")
    for _ in range(25):  # stairs, slabs, fences, floating slabs and overhangs
        x, y, z = (int(v) for v in rng.integers(0, [14, 11, 13]))
        d.set(x, y, z, ["oak_stairs[facing=north,half=bottom]", "stone_slab[type=bottom]", "oak_fence",
                        "stone", "air"][int(rng.integers(0, 5))])
    d.mark_as_terrain()
    return d


@pytest.mark.parametrize("seed", range(12))
def test_fast_reach_and_route_match_the_movement_rules(seed):
    d = rough(seed)
    wm = journey.walk_map(d)
    entries = journey.edge_entries(wm)[:3]
    ref = _slow_reach(wm, entries)
    assert (journey.reachable(wm, entries, return_steps=True) == ref).all()
    for goal in [tuple(int(v) for v in g) for g in np.argwhere(ref > 4)[:5]]:
        r = journey.route(wm, entries, [goal])
        assert len(r) == ref[goal] + 1 and r[-1] == goal
        assert all(b in dict(journey.neighbours(wm, a)) for a, b in zip(r, r[1:]))


def test_reach_on_a_1000_wide_flat_plot_takes_seconds_not_minutes():

    d = Design.empty("big", 1000, 8, 1000)
    d.fill(Box(0, 0, 0, 999, 3, 999), "stone")
    d.mark_as_terrain()
    wm = journey.walk_map(d)
    r, took = best_time(lambda: journey.reachable(wm, [(0, 4, 0)]))
    assert r.sum() == 1_000_000 and took < 1.0


def test_entries_outside_the_design_are_refused_not_wrapped():
    wm = journey.walk_map(flat())
    for bad in ([-1, 4], [4, 12], [-1, 4, 4], [4, 4, 99]):
        with pytest.raises(ValueError, match="outside"):
            journey.resolve_entries(wm, [bad])


def test_the_route_follows_a_built_path_not_the_shortcut():
    wm = journey.walk_map(flat(w=16, l=16))
    start = journey.resolve_entries(wm, [[1, 1]])[0]
    goal = journey.resolve_entries(wm, [[1, 14]])[0]
    lane = [[x, 1] for x in range(1, 11)] + [[10, z] for z in range(2, 15)] + [[x, 14] for x in range(1, 10)]
    via = journey.resolve_entries(wm, lane)
    plain = journey.route(wm, [start], [goal])
    r = journey.route_via(wm, [start], [goal], via)
    assert r[0] == start and r[-1] == goal
    assert len(r) > len(plain) + 10  # it walked the U, not the straight line
    assert sum(c in set(via) for c in r) >= len(via) - 2


def test_route_via_without_a_path_is_the_shortest_walk():
    wm = journey.walk_map(flat(w=16, l=16))
    a, b = journey.resolve_entries(wm, [[1, 1], [1, 14]])
    assert journey.route_via(wm, [a], [b], []) == journey.route(wm, [a], [b])
