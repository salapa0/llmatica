"""Phase B: the journey map — the walk from the entry to the door, and five moments a player sees."""

import io

from PIL import Image
from test_journey import flat, hut

from llmatica import journey, journey_map
from llmatica.design import Box


def site_with_hut(l=24):
    d = flat(w=16, l=l, h=14)
    hut(d, x=5, y=4, z=3)  # 5x5 room x5..9 z3..7, door at (7, 4, 7) facing south
    d.entries = [(7, 4, l - 1)]
    return d


def test_route_walks_from_the_entry_to_the_door():
    d = site_with_hut()
    wm = journey.walk_map(d)
    r = journey.route(wm, d.entries, [(7, 4, 7)])
    assert r[0] == (7, 4, 23) and r[-1] == (7, 4, 7) and len(r) == 17
    assert all(b in [n for n, _ in journey.neighbours(wm, a)] for a, b in zip(r, r[1:]))
    assert journey.route(wm, d.entries, [(7, 4, 5)]) != []  # inside, through the door
    assert journey.route(wm, [(0, 4, 0)], []) == []


def test_five_moments_in_walking_order():
    d = site_with_hut()
    m = journey_map.moments(d)
    names = [x["name"] for x in m["moments"]]
    assert names == ["first reveal", "approach", "threshold", "inside", "outlook"]
    by = {x["name"]: x for x in m["moments"]}
    steps = [by[n]["route_index"] for n in ("first reveal", "approach", "threshold")]
    assert steps == sorted(steps)
    assert by["threshold"]["feet"] == [7, 4, 10]  # straight out from the door, THRESHOLD_BACK = 3
    x, y, z = by["inside"]["feet"]
    assert 6 <= x <= 8 and y == 4 and 4 <= z <= 6
    assert by["outlook"]["sightline"] >= 8 and by["first reveal"]["build_share"] >= journey_map.REVEAL_SHARE


def test_a_wall_delays_the_first_reveal():
    d = flat(w=16, l=30, h=14)
    d.fill(Box(0, 4, 15, 15, 11, 15), "stone")  # tall terrain wall across the route
    d.fill(Box(7, 4, 15, 7, 5, 15), "air")  # 1x2 gap to walk through
    d.mark_as_terrain()
    hut(d, x=5, y=4, z=3)
    d.entries = [(7, 4, 29)]
    by = {x["name"]: x for x in journey_map.moments(d)["moments"]}
    assert by["first reveal"]["route_index"] > 0 and by["first reveal"]["feet"][2] <= 17  # at the gap, not z29


def test_no_door_still_gives_a_route_and_says_so():
    d = flat(w=16, l=24, h=14)
    d.fill(Box(5, 4, 3, 9, 7, 7), "oak_planks")
    d.entries = [(7, 4, 23)]
    m = journey_map.moments(d)
    assert "no door" in m["note"] and m["route"][-1][2] == 8


def test_render_has_the_map_and_five_thumbnails():
    png, info = journey_map.render(site_with_hut())
    img = Image.open(io.BytesIO(png))
    assert img.width >= 900 and len(info["moments"]) == 5 and info["route_length"] == 17


def test_inside_is_beyond_the_door_not_under_the_porch_roof():
    d = site_with_hut()
    d.fill(Box(5, 7, 8, 9, 7, 9), "oak_slab[type=bottom]")  # porch roof over the doorstep, z8..9
    by = {x["name"]: x for x in journey_map.moments(d)["moments"]}
    assert by["inside"]["feet"][2] < 7  # past the door (z7), not the covered doorstep at z8


def _by(d):
    return {x["name"]: x for x in journey_map.moments(d)["moments"]}


def test_approach_keeps_its_distance_from_the_build():
    by = _by(site_with_hut())
    assert by["approach"]["feet"][2] - 7 >= journey_map.APPROACH_GAP  # hut ends at z7


def test_threshold_faces_the_door_even_when_the_route_comes_round_the_side():
    d = site_with_hut()
    d.entries = [(15, 4, 5)]  # arrive from the east, walk round to the south door
    t = _by(d)["threshold"]
    assert t["feet"][0] == 7 and t["feet"][2] == 10  # 3 straight out from the door at (7, 4, 7)


def test_outlook_is_taken_near_the_build_not_from_high_above_it():
    import numpy as np

    d = site_with_hut()
    d.set(7, 5, 11, "stone")  # blocks the low spot's view south
    wm = journey.walk_map(d)
    built = d.changed_mask() & (d.data != 0)
    reach = np.zeros_like(wm.stand)
    reach[7, 4, 9] = True  # doorstep, at the hut's floor level
    reach[2, 12, 9] = True  # a lookout 8 above the hut's floor: longer view
    n, spot, _ = journey_map._outlook(wm, reach, built, (7.5, 6.0, 5.5))
    assert spot == (7, 4, 9)


def test_outlook_stays_at_room_levels_not_on_the_roof():
    import numpy as np

    d = site_with_hut()
    d.set(7, 5, 11, "stone")
    wm = journey.walk_map(d)
    built = d.changed_mask() & (d.data != 0)
    reach = np.zeros_like(wm.stand)
    reach[7, 4, 9] = True
    reach[7, 8, 5] = True  # on the roof (top y7): inside the build's y range, longer view
    assert journey_map._outlook(wm, reach, built, (7.5, 6.0, 5.5), levels={4})[1] == (7, 4, 9)


def test_a_built_path_does_not_count_as_the_building():
    from llmatica import paths

    d = site_with_hut()
    paths.build_path(d, (7, 4, 23), paths.door_goal(d), surface="dirt_path", stairs="cobblestone_stairs",
                     fill="cobblestone", light="lantern", light_every=4)
    by = _by(d)
    assert by["approach"]["feet"][2] - 7 >= journey_map.APPROACH_GAP
    ox, _, oz = by["outlook"]["feet"]
    assert 2 <= ox <= 12 and 0 <= oz <= 10  # around the hut (x5..9, z3..7), not out by the entry


def test_map_paints_paths_apart_from_the_building():
    from llmatica import paths

    d = site_with_hut()
    paths.build_path(d, (7, 4, 23), paths.door_goal(d), surface="dirt_path", stairs="cobblestone_stairs",
                     fill="cobblestone")
    png, _ = journey_map.render(d)
    a = __import__("numpy").asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    sc = journey_map.map_scale(d)
    def px(x, z):
        return a[20 + int((z + 0.25) * sc), int((x + 0.25) * sc)]
    hut_px, path_px = px(6, 4), px(7, 20)
    assert int(hut_px[2]) > 180 and int(path_px[2]) < int(path_px[0]) - 30  # building white, path tan


def test_the_reveal_is_the_building_not_the_path_underfoot():
    from llmatica import paths

    d = flat(w=16, l=90, h=14)
    hut(d, x=5, y=4, z=3)
    d.entries = [(7, 4, 89)]
    paths.build_path(d, (7, 4, 89), paths.door_goal(d), surface="dirt_path", stairs="oak_stairs", fill="dirt")
    by = {x["name"]: x for x in journey_map.moments(d)["moments"]}
    assert by["first reveal"]["route_index"] > 0  # the path at your feet is not "the build came into view"


def test_journey_map_builds_the_scene_once_for_its_search(monkeypatch):
    from llmatica import eyes

    made = []
    real = eyes._Scene

    class Counting(real):
        def __init__(self, *a, **k):
            made.append(1)
            super().__init__(*a, **k)
    monkeypatch.setattr(eyes, "_Scene", Counting)
    journey_map.render(site_with_hut(l=60))
    assert len(made) <= 2  # one for the reveal search, one for the thumbnails


def test_the_share_bound_is_never_below_the_rendered_share():
    import numpy as np

    from llmatica import eyes

    d = site_with_hut(l=40)
    wm = journey.walk_map(d)
    built, _, _ = journey.build_floor(d, wm)
    body = journey_map._structure(d, built)
    xs, ys, zs = np.nonzero(body)
    lo, hi = np.array([xs.min(), ys.min(), zs.min()]), np.array([xs.max(), ys.max(), zs.max()]) + 1
    centre, radius = tuple((lo + hi) / 2), 0.5 * float(np.linalg.norm(hi - lo))
    scene = eyes._Scene(d)
    scene.build = body
    for feet in journey.route(wm, d.entries, [(7, 4, 7)])[:-3]:
        assert journey_map._share(d, feet, centre, scene) <= journey_map._share_bound(feet, centre, radius) + 1e-9


def test_the_journey_walks_the_built_path():
    from llmatica import paths

    d = site_with_hut()
    d.mark_as_terrain()
    # a garden walk that swings east before coming back to the door (floor y3, feet y4)
    lane = [(x, 3, 23) for x in range(7, 14)] + [(13, 3, z) for z in range(22, 9, -1)]
    lane += [(x, 3, 9) for x in range(13, 6, -1)] + [(7, 3, 8)]
    for c in lane:
        d.set(*c, "dirt_path")
    paths.mark_site_work(d, cells=lane)
    info = journey_map.moments(d)
    assert any(c[0] >= 12 for c in info["route"])  # it went the path's way, not straight up the middle
