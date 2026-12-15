"""Read the request: the numbers are the building, nothing else gets invented."""

import pytest

from llmatica import lint, scope, think
from llmatica.design import Box, Design


def test_height_over_the_world_limit_is_capped_and_said():
    d = Design.empty("theatre", 8, 8, 8)
    s = scope.record(d, "glass theatre, 1000^3", width=1000, length=1000, height=1000)
    assert s["scope"]["size"] == {"width": 1000, "length": 1000, "height": 384}
    assert "capped" in s["markdown"] and "1000 x 384 x 1000" in s["markdown"]
    assert d.think["scope"]["size"]["height"] == 384


def test_no_site_excludes_ground_and_paths_unless_asked():
    d = Design.empty("hut", 8, 8, 8)
    s = scope.record(d, "a hut", width=7, length=7, height=6)["scope"]
    assert s["site"] == "none" and {"ground", "paths"} <= set(s["excludes"])
    s = scope.record(d, "a hut with a path", width=7, length=7, height=6, includes=["paths"])["scope"]
    assert "paths" not in s["excludes"] and "paths" in s["includes"]


def test_site_designs_know_they_have_a_site():
    d = Design.empty("plot", 8, 8, 8)
    d.fill(Box(0, 0, 0, 7, 2, 7), "stone")
    d.mark_as_terrain()
    assert scope.record(d, "x", width=5, length=5, height=5)["scope"]["site"] == "captured"


def test_bad_sizes_are_refused():
    with pytest.raises(ValueError, match="width"):
        scope.record(Design.empty("a", 4, 4, 4), "x", width=0, length=5, height=5)


def test_brief_on_a_site_needs_the_scope_first():
    d = Design.empty("plot", 24, 16, 24)
    d.fill(Box(0, 0, 0, 23, 8, 23), "stone")
    d.fill(Box(8, 4, 8, 15, 8, 15), "air")
    d.mark_as_terrain()
    think.survey(d)
    args = dict(purpose="bed", size={"width": 5, "length": 5, "storeys": 1}, arrival="n", first_reveal="r",
                outlook="o", concepts=[{"opportunity": "O1", "why": "pit"}], skip_variants_reason="t")
    with pytest.raises(ValueError, match="record_scope"):
        think.record_brief(d, **args)
    assert think.stage(d) == "surveyed"
    scope.record(d, "bed hut", width=5, length=5, height=5)
    assert think.stage(d) == "scoped"
    think.record_brief(d, **args)


# ---------------------------------------------------------------- lint "scope"

def rules(d):
    return {i["rule"] for i in lint.lint(d, ["scope"])["issues"]}


def test_building_far_smaller_than_asked_is_a_scale_mismatch():
    d = Design.empty("theatre", 100, 20, 100)
    d.fill(Box(10, 0, 10, 50, 12, 50), "white_concrete", "hollow")
    scope.record(d, "theatre 1000^3", width=1000, length=1000, height=1000)
    issues = lint.lint(d, ["scope"])["issues"]
    assert [i["rule"] for i in issues] == ["scale_mismatch"]
    assert "smaller than asked" in issues[0]["message"]


def test_rotated_building_of_the_asked_size_is_fine():
    d = Design.empty("hall", 30, 12, 30)
    d.fill(Box(0, 0, 0, 19, 9, 9), "stone_bricks", "hollow")  # 20 x 10 x 10
    scope.record(d, "hall", width=10, length=20, height=10)
    assert rules(d) == set()


def test_bigger_than_asked_hints_at_extras():
    d = Design.empty("hut", 60, 10, 10)
    d.fill(Box(0, 0, 0, 6, 5, 6), "oak_planks", "hollow")
    d.fill(Box(7, 0, 3, 59, 0, 3), "dirt_path")  # a long path nobody asked for
    scope.record(d, "hut", width=7, length=7, height=6)
    msg = lint.lint(d, ["scope"])["issues"][0]["message"]
    assert "bigger than asked" in msg and "path" in msg


def test_a_dirt_floor_under_a_standalone_building_is_invented_ground():
    d = Design.empty("hut", 20, 10, 20)
    d.fill(Box(0, 0, 0, 19, 0, 19), "grass_block")
    d.fill(Box(5, 1, 5, 11, 6, 11), "oak_planks", "hollow")
    scope.record(d, "hut", width=20, length=20, height=7)
    assert "invented_ground" in rules(d)


def test_a_site_layer_when_the_scope_says_none_is_invented():
    d = Design.empty("theatre", 30, 10, 30)
    scope.record(d, "theatre", width=10, length=10, height=6)
    d.fill(Box(0, 0, 0, 29, 1, 29), "stone")
    d.mark_as_terrain()
    d.fill(Box(10, 2, 10, 19, 7, 19), "glass", "hollow")
    assert "invented_site" in rules(d)


def test_no_scope_means_nothing_to_check():
    d = Design.empty("hut", 8, 8, 8)
    d.fill(Box(0, 0, 0, 6, 5, 6), "oak_planks", "hollow")
    assert rules(d) == set()


def _mismatch(d):
    return [i for i in scope.check(d) if i["rule"] == "scale_mismatch"]


def test_a_path_to_the_door_is_not_part_of_the_building_size():
    from llmatica import paths

    d = Design.empty("plot", 40, 12, 12)
    d.fill(Box(0, 0, 0, 39, 3, 11), "stone")
    d.mark_as_terrain()
    scope.record(d, "hut", width=5, length=5, height=5)
    d.fill(Box(30, 4, 3, 34, 8, 7), "oak_planks", "hollow")
    paths.build_path(d, (0, 4, 5), (29, 4, 5), surface="gravel", stairs="cobblestone_stairs", fill="dirt",
                     light="lantern", light_every=4)
    assert _mismatch(d) == []


def test_earth_fills_are_not_part_of_the_building_size():
    from test_massing import briefed_pit

    from llmatica import massing

    d = briefed_pit()  # scope 5 x 5 x 5, an 8 x 8 pit
    v = massing.make_variant(d, "raised", "O1", "white_wool", boxes=[dict(x=9, y=6, z=9, width=5, height=5, length=5)],
                             fills=[dict(x=8, y=4, z=8, width=8, height=2, length=8, block="stone")])
    massing.pick(d, v)
    assert _mismatch(d) == []


def test_a_green_roof_is_not_invented_ground():
    d = Design.empty("hut", 12, 10, 12)
    d.fill(Box(1, 0, 1, 10, 5, 10), "oak_planks", "hollow")
    d.fill(Box(1, 6, 1, 10, 6, 10), "grass_block")  # a sod roof over the whole building
    d.fill(Box(1, 7, 1, 10, 7, 10), "moss_carpet")
    scope.record(d, "hut", width=10, length=10, height=8)
    assert "invented_ground" not in rules(d)
