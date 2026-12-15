"""Massing variants: rough on/into block-outs, scored, one picked by the user."""

import pytest
from test_think import pit_site

from llmatica import massing, scope, taste, think
from llmatica.design import Box


def briefed_pit():
    d = pit_site()
    think.survey(d)
    scope.record(d, "bed hut", width=5, length=5, height=5)
    think.record_brief(d, purpose="bed", size={"width": 5, "length": 5, "storeys": 1}, arrival="north edge",
                       first_reveal="roof", outlook="pit", concepts=[{"opportunity": "O1", "why": "pit"},
                                                                     {"opportunity": "O3", "why": "compare"}])
    taste.skip(d, "test fixture")
    return d


def test_variant_is_a_tagged_clone_and_the_site_is_untouched():
    d = briefed_pit()
    before = d.data.copy()
    v = massing.make_variant(d, "court", "O1", "white_wool",
                             boxes=[dict(x=9, y=4, z=9, width=5, height=4, length=5)])
    assert v.name == "plot~court" and v.think["variant"]["opportunity"]["id"] == "O1"
    assert v.think["variant"]["label"] == "court"
    assert (d.data == before).all() and v.get(11, 5, 11) == "minecraft:white_wool"


def test_digs_happen_before_boxes():
    d = briefed_pit()
    v = massing.make_variant(d, "cut", "O3", "white_wool", boxes=[dict(x=1, y=8, z=1, width=1, height=1, length=1)],
                             digs=[dict(x=0, y=6, z=0, width=3, height=3, length=3)])
    assert v.get(1, 8, 1) == "minecraft:white_wool" and v.get(0, 6, 0) == "minecraft:air"


def test_massing_needs_a_brief():
    d = pit_site()
    think.survey(d)
    with pytest.raises(ValueError, match="record_brief"):
        massing.make_variant(d, "court", "O1", "white_wool", boxes=[])


def test_massing_only_for_concepts_in_the_brief_and_plain_labels():
    d = briefed_pit()
    with pytest.raises(ValueError, match="not in the brief"):
        massing.make_variant(d, "bridge", "O2", "white_wool", boxes=[])
    with pytest.raises(ValueError, match="label"):
        massing.make_variant(d, "a~b", "O1", "white_wool", boxes=[])


def test_pick_copies_the_variant_into_the_site():
    d = briefed_pit()
    v = massing.make_variant(d, "court", "O1", "white_wool", boxes=[dict(x=9, y=4, z=9, width=5, height=4, length=5)])
    massing.pick(d, v)
    assert d.get(11, 5, 11) == "minecraft:white_wool" and think.stage(d) == "picked" and d.think["picked"] == "court"
    assert d.changed_mask().sum() == 100  # the site layer is still the original terrain


def test_reachable_can_count_steps():
    from test_think import flat_site

    from llmatica import journey

    wm = journey.walk_map(flat_site())
    steps = journey.reachable(wm, [(0, 4, 0)], return_steps=True)
    assert steps[0, 4, 0] == 0 and steps[15, 4, 15] == 30 and steps[0, 3, 0] == -1


def scored():
    d = briefed_pit()
    into = massing.make_variant(d, "court", "O1", "white_wool",
                                boxes=[dict(x=8, y=4, z=8, width=5, height=4, length=5)])  # in the pit's NW corner
    on = massing.make_variant(d, "top", "O3", "white_wool", boxes=[dict(x=1, y=9, z=1, width=5, height=4, length=5)])
    return massing.score(into), massing.score(on)


def test_into_variant_uses_the_pit_and_hugs_terrain_more():
    i, o = scored()
    assert i["uses_features"] == ["A"] and o["uses_features"] == []
    assert i["integration_pct"] == 50.0 and o["integration_pct"] == round(100 * 25 / 130, 1)
    assert i["placed"] == o["placed"] == 100 and i["dug"] == 0


def test_dug_counts_site_blocks_removed():
    v = massing.make_variant(briefed_pit(), "cut", "O3", "white_wool", boxes=[],
                             digs=[dict(x=0, y=7, z=0, width=3, height=2, length=3)])
    s = massing.score(v)
    assert s["dug"] == 18 and s["placed"] == 0


def room(door=True):
    from llmatica.design import Box

    v = massing.make_variant(briefed_pit(), "room", "O3", "white_wool", boxes=[])
    v.fill(Box(1, 8, 1, 5, 11, 5), "oak_planks", mode="hollow")  # floor y8, inside y9-10, roof y11
    if door:
        v.set(3, 9, 5, "oak_door[facing=south,half=lower]")
        v.set(3, 10, 5, "oak_door[facing=south,half=upper]")
    return massing.score(v)


def test_a_hollow_room_with_a_door_has_floor_light_and_access():
    s = room()
    assert s["floor_area"] == 9 and s["access"]["door_unreachable"] == 0 and s["access"]["room_unreachable"] == 0
    assert isinstance(s["access"]["steps_from_entry"], int) and 0 < s["lit_floor_pct"] < 100


def test_a_closed_room_is_dark_and_unreachable():
    s = room(door=False)
    assert s["lit_floor_pct"] == 0.0 and s["access"]["room_unreachable"] == 1 and s["floor_area"] == 0
    assert s["access"]["steps_from_entry"] is None


def test_recommend_prefers_into_unless_it_cannot_be_reached(monkeypatch):
    from llmatica import prefs

    monkeypatch.setattr(prefs, "current", prefs.Prefs(site_bias="into"))  # a player who likes building into
    ok = {"door_unreachable": 0, "room_unreachable": 0, "steps_from_entry": 5}
    bad = {"door_unreachable": 1, "room_unreachable": 1, "steps_from_entry": None}
    into = {"uses_features": ["A"], "integration_pct": 40.0, "floor_area": 9, "access": ok}
    on = {"uses_features": [], "integration_pct": 60.0, "floor_area": 20, "access": ok}
    assert massing.recommend({"court": into, "top": on})["pick"] == "court"
    assert massing.recommend({"court": {**into, "access": bad}, "top": on})["pick"] == "top"
    r = massing.recommend({"court": {**into, "access": bad}})
    assert r["pick"] is None and "access" in r["why"]


# ---------------------------------------------------------------- into = merge (Phase C3)

def test_a_box_in_a_pit_does_not_merge_but_a_roofed_pit_does():
    d = briefed_pit()
    box = massing.make_variant(d, "box", "O1", "white_wool", boxes=[])
    box.fill(Box(9, 4, 9, 13, 7, 13), "white_wool", "hollow")  # a standalone hut sitting in the pit
    roofed = massing.make_variant(d, "roofed", "O1", "white_wool",
                                  boxes=[dict(x=8, y=8, z=8, width=8, height=1, length=8)])  # pit walls ARE the walls
    a, b = massing.score(box), massing.score(roofed)
    assert a["merge_pct"] == 0.0
    assert b["merge_pct"] >= 40.0
    assert "earthwork" in b


def test_a_room_carved_under_natural_rock_merges():
    d = briefed_pit()
    cave = massing.make_variant(d, "cave", "O1", "white_wool", boxes=[],
                                digs=[dict(x=16, y=4, z=10, width=4, height=3, length=3)])  # into the pit's east wall
    s = massing.score(cave)
    assert s["merge_pct"] >= 60.0
    assert "note" not in s  # a carved room is a room, not a solid block-out


def test_fills_reshape_the_terrain_with_their_own_block():
    d = briefed_pit()
    v = massing.make_variant(d, "raised", "O1", "white_wool", boxes=[],
                             fills=[dict(x=8, y=4, z=8, width=8, height=2, length=8, block="stone")])
    assert v.get(10, 5, 10) == "minecraft:stone"
    assert massing.score(v)["earthwork"]["filled"] == 128
    with pytest.raises(ValueError, match="block"):
        massing.make_variant(d, "bad", "O1", "white_wool", boxes=[], fills=[dict(x=8, y=4, z=8, width=1, height=1,
                                                                                 length=1)])


def test_recommend_prefers_merging_over_mere_contact():
    ok = {"door_unreachable": 0, "room_unreachable": 0, "steps_from_entry": 3}
    rows = {"hut_in_pit": dict(uses_features=["A"], integration_pct=60.0, merge_pct=0.0, floor_area=40, access=ok),
            "merged": dict(uses_features=["A"], integration_pct=35.0, merge_pct=55.0, floor_area=30, access=ok)}
    r = massing.recommend(rows)
    assert r["pick"] == "merged" and "55" in r["why"] and "merge" in r["why"]


def test_look_alike_names_are_not_variants():
    d = briefed_pit()
    v = massing.make_variant(d, "court", "O1", "white_wool", boxes=[dict(x=9, y=4, z=9, width=5, height=4, length=5)])
    copy = d.clone("plot~copy")  # e.g. copy_design named like a variant, with no variant tag
    stray = v.clone("plot~court~again")
    designs = {d.name: d, v.name: v, copy.name: copy, stray.name: stray}
    assert [x.name for x in massing.variants_of(designs, d.name)] == [v.name]


def test_pick_refuses_to_wipe_site_edits_made_after_the_sketch():
    d = briefed_pit()
    v = massing.make_variant(d, "court", "O1", "white_wool", boxes=[dict(x=9, y=4, z=9, width=5, height=4, length=5)])
    d.set(1, 9, 1, "lantern")  # an edit on the site after the variant was cloned
    with pytest.raises(ValueError, match="changed"):
        massing.pick(d, v)
    assert d.get(1, 9, 1) == "minecraft:lantern"


def test_changing_the_pick_is_fine():
    d = briefed_pit()
    a = massing.make_variant(d, "court", "O1", "white_wool", boxes=[dict(x=9, y=4, z=9, width=5, height=4, length=5)])
    b = massing.make_variant(d, "low", "O1", "white_wool", boxes=[dict(x=9, y=4, z=9, width=5, height=2, length=5)])
    massing.pick(d, a)
    massing.pick(d, b)
    assert d.think["picked"] == "low"


def test_recommend_passes_over_a_dark_merge_for_a_lit_one():
    ok = {"door_unreachable": 0, "room_unreachable": 0, "steps_from_entry": 3}
    rows = {"cave": dict(uses_features=["A"], integration_pct=80.0, merge_pct=90.0, floor_area=40,
                         lit_floor_pct=0.0, access=ok),
            "court": dict(uses_features=["A"], integration_pct=40.0, merge_pct=50.0, floor_area=30,
                          lit_floor_pct=60.0, access=ok)}
    r = massing.recommend(rows)
    assert r["pick"] == "court" and "cave" in r["why"] and "daylight" in r["why"]
    only_dark = massing.recommend({"cave": rows["cave"]})
    assert only_dark["pick"] == "cave" and "daylight" in only_dark["why"]  # still picked, but said


def test_a_door_gap_in_a_block_out_still_counts_steps():
    from llmatica.design import Box

    v = massing.make_variant(briefed_pit(), "room", "O3", "white_wool", boxes=[])
    v.fill(Box(1, 8, 1, 5, 11, 5), "oak_planks", mode="hollow")
    v.fill(Box(3, 9, 5, 3, 10, 5), "air")  # a doorway left open, no door block yet
    s = massing.score(v)
    assert isinstance(s["access"]["steps_from_entry"], int) and s["access"]["steps_from_entry"] > 0
