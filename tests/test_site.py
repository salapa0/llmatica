import io

import numpy as np
from PIL import Image
from timing import best_time

from llmatica import site
from llmatica.design import Box, Design


def ground(w=20, h=16, l=20, top=5):
    d = Design.empty("s", w, h, l)
    d.fill(Box(0, 0, 0, w - 1, top, l - 1), "stone")
    return d


def kinds(info):
    return [f["kind"] for f in info["features"]]


def test_flat_ground_is_one_flat_area_and_nothing_else():
    info = site.features(ground())
    assert kinds(info) == ["flat"]
    assert info["features"][0]["cells"] == 400 and info["features"][0]["y"] == 5


def test_a_hole_in_the_middle_is_a_pit_with_depth_and_rim():
    d = ground()
    d.fill(Box(6, 2, 6, 11, 5, 11), "air")  # 6x6 hole, floor at y=1
    pits = [f for f in site.features(d)["features"] if f["kind"] == "pit"]
    assert len(pits) == 1
    p = pits[0]
    assert p["cells"] == 36 and p["floor_y"] == 1 and p["rim_y"] == 5 and p["depth"] == 4
    assert p["bbox"] == [6, 6, 11, 11]
    assert "cliff" not in kinds(site.features(d))  # pit walls belong to the pit


def test_a_shallow_dip_is_not_a_pit():
    d = ground()
    d.fill(Box(6, 5, 6, 8, 5, 8), "air")  # 1 deep
    assert "pit" not in kinds(site.features(d))


def test_a_raised_half_makes_a_cliff_facing_the_low_side():
    d = ground()
    d.fill(Box(0, 6, 0, 19, 10, 7), "stone")  # north part 5 higher
    cliffs = [f for f in site.features(d)["features"] if f["kind"] == "cliff"]
    assert len(cliffs) == 1
    c = cliffs[0]
    assert c["height"] == 5 and c["faces"] == "s" and c["cells"] == 20 and c["top_y"] == 10
    shelves = [f for f in site.features(d)["features"] if f["kind"] == "flat"]
    assert {f["y"] for f in shelves} == {5, 10} and all(f["beside_cliff"] for f in shelves)


def test_shallow_cut_under_a_ledge_is_an_overhang_deep_one_is_a_cave():
    d = ground(top=9)
    d.fill(Box(0, 6, 0, 19, 9, 1), "air")  # open ground strip along the north edge at y=5
    d.fill(Box(4, 6, 2, 6, 7, 3), "air")  # 2 deep, 2 high under the ledge: overhang
    d.fill(Box(12, 6, 2, 13, 7, 9), "air")  # 8 deep tunnel: cave
    f = site.features(d)["features"]
    over = [x for x in f if x["kind"] == "overhang"]
    cave = [x for x in f if x["kind"] == "cave"]
    assert len(over) == 1 and over[0]["bbox"] == [4, 2, 6, 3] and over[0]["depth"] == 2
    assert len(cave) == 1 and cave[0]["bbox"] == [12, 2, 13, 9] and cave[0]["depth"] == 8


def test_water_on_top_is_water_not_flat():
    d = ground()
    d.fill(Box(2, 5, 2, 5, 5, 5), "water")
    f = site.features(d)["features"]
    water = [x for x in f if x["kind"] == "water"]
    assert len(water) == 1 and water[0]["cells"] == 16


def test_the_build_does_not_count_as_site():
    d = ground()
    d.mark_as_terrain()
    d.fill(Box(6, 6, 6, 11, 12, 11), "oak_planks")
    assert kinds(site.features(d)) == ["flat"]


def test_labelled_render_has_a_letter_per_feature():
    d = ground()
    d.fill(Box(6, 2, 6, 11, 5, 11), "air")
    info = site.features(d)
    assert [(f["id"], f["kind"]) for f in info["features"]] == [("A", "pit"), ("B", "flat"), ("C", "flat")]
    assert info["features"][2]["in_pit"] and not info["features"][1]["in_pit"]
    img = Image.open(io.BytesIO(site.render_features_png(d, info, scale=12))).convert("RGB")
    a = np.asarray(img)
    pit_px = a[16 + 7 * 12 + 1, 7 * 12 + 1]
    flat_px = a[16 + 1 * 12 + 1, 1 * 12 + 1]
    assert pit_px[2] > pit_px[1] and not (flat_px[2] > flat_px[1])  # pits tinted purple


def test_a_cliff_towering_over_a_pit_is_still_a_cliff_and_the_pit_is_listed_once():
    d = ground()
    d.fill(Box(6, 2, 6, 11, 5, 11), "air")
    d.fill(Box(6, 2, 7, 11, 4, 8), "stone")  # a step 1 below the rim: two deep spots, one basin
    d.fill(Box(0, 6, 12, 19, 13, 19), "stone")  # south half rises 8 above the rim
    f = site.features(d)["features"]
    assert len([x for x in f if x["kind"] == "pit"]) == 1
    cliffs = [x for x in f if x["kind"] == "cliff"]
    assert len(cliffs) == 1 and cliffs[0]["faces"] == "n" and cliffs[0]["height"] == 12
    assert cliffs[0]["bbox"] == [0, 12, 19, 12]


def test_a_long_undercut_face_is_an_overhang_however_wide():
    d = ground(top=12)
    d.fill(Box(0, 6, 0, 19, 12, 5), "air")  # open strip north at y5
    d.fill(Box(0, 6, 6, 19, 9, 8), "air")  # 3 deep, 20 wide shelter under the face
    f = site.features(d)["features"]
    over = [x for x in f if x["kind"] == "overhang"]
    assert len(over) == 1 and over[0]["depth"] == 3 and over[0]["bbox"] == [0, 6, 19, 8]
    assert "cave" not in kinds(site.features(d))


def test_a_tall_shallow_shelter_is_an_overhang_not_a_cave():
    d = ground(top=14)
    d.fill(Box(0, 6, 0, 19, 14, 3), "air")  # open strip north at y5
    d.fill(Box(5, 6, 4, 8, 13, 5), "air")  # 2 deep but 8 tall
    over = [x for x in site.features(d)["features"] if x["kind"] == "overhang"]
    assert len(over) == 1 and over[0]["depth"] == 2


def test_caves_say_where_they_open_and_if_they_run_off_the_capture():
    d = ground(top=9)
    d.fill(Box(0, 6, 0, 19, 9, 1), "air")
    d.fill(Box(12, 6, 2, 13, 7, 9), "air")  # tunnel south from the open strip
    d.fill(Box(0, 1, 10, 3, 2, 12), "air")  # pocket cut by the west edge
    f = site.features(d)["features"]
    cave = [x for x in f if x["kind"] == "cave" and not x.get("sealed")][0]
    assert cave["mouth"]["centre"] == [12.5, 2.0] and cave["mouth"]["y_range"] == [6, 7]
    assert "touches_edge" not in cave
    sealed = [x for x in f if x.get("sealed")][0]
    assert sealed["touches_edge"] and "mouth" not in sealed


def test_components_keep_their_order_and_first_cell_and_are_fast():

    from llmatica.site import _N4, _N8, _components

    m = np.zeros((6, 5), bool)
    m[0, 1] = m[1, 1] = m[1, 2] = True  # A: first in raster order
    m[3, 0] = m[4, 1] = True  # diagonal pair: one piece with N8, two with N4
    assert _components(m, _N4) == [[(0, 1), (1, 1), (1, 2)], [(3, 0)], [(4, 1)]]
    assert [c[0] for c in _components(m, _N8)] == [(0, 1), (3, 0)] and len(_components(m, _N8)[1]) == 2
    big = np.ones((1000, 1000), bool)
    big[::50, :] = False  # 20 long strips
    comps, took = best_time(lambda: _components(big, _N4))
    assert len(comps) == 20 and took < 2.0


def _heap_spill(hm):
    """Reference priority-flood (the definition of a spill level)."""
    import heapq

    w, l = hm.shape
    filled = hm.astype(np.int64).copy()
    done = np.zeros(hm.shape, bool)
    heap = []
    for x in range(w):
        for z in range(l):
            if x in (0, w - 1) or z in (0, l - 1) or hm[x, z] < 0:
                done[x, z] = True
                heapq.heappush(heap, (int(filled[x, z]), x, z))
    while heap:
        lvl, x, z = heapq.heappop(heap)
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, nz = x + dx, z + dz
            if 0 <= nx < w and 0 <= nz < l and not done[nx, nz]:
                done[nx, nz] = True
                filled[nx, nz] = max(int(hm[nx, nz]), lvl)
                heapq.heappush(heap, (int(filled[nx, nz]), nx, nz))
    return filled


def test_spill_levels_match_the_priority_flood():
    rng = np.random.default_rng(3)
    for _ in range(40):
        hm = rng.integers(-1, 9, size=(int(rng.integers(3, 25)), int(rng.integers(3, 25))))
        assert (site._spill_levels(hm) == _heap_spill(hm)).all()


def test_features_of_a_1000_wide_flat_plot_take_seconds():

    d = Design.empty("big", 1000, 8, 1000)
    d.fill(Box(0, 0, 0, 999, 3, 999), "stone")
    d.fill(Box(400, 2, 400, 420, 3, 420), "air")  # a small pit
    d.mark_as_terrain()
    info, took = best_time(lambda: site.features(d))
    assert info["counts"].get("pit") == 1 and took < 3.0
