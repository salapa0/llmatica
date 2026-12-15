"""Think before building: survey the site into opportunities, then a brief."""

import pytest

from llmatica import scope, taste, think
from llmatica.design import Box, Design


def pit_site():
    """24x16x24, ground top y8, an 8x8 pit (x/z 8..15) with floor top y3: rim 8, depth 5."""
    d = Design.empty("plot", 24, 16, 24)
    d.fill(Box(0, 0, 0, 23, 8, 23), "stone")
    d.fill(Box(8, 4, 8, 15, 8, 15), "air")
    d.mark_as_terrain()
    return d


def flat_site():
    d = Design.empty("plot", 16, 12, 16)
    d.fill(Box(0, 0, 0, 15, 3, 15), "stone")
    d.mark_as_terrain()
    return d


def test_pit_site_offers_into_first_and_still_an_on_option():
    info = think.survey(pit_site())
    ops = info["opportunities"]
    assert ops[0]["kind"] == "into"
    assert ops[0]["idea"].startswith("merge into pit A: its walls become the building's walls")
    assert ops[0]["uses"] == ["A"] and ops[0]["y"] == 4 and ops[0]["bbox"] == [8, 8, 15, 15]
    assert any(o["idea"].startswith("bridge across pit A") for o in ops)
    assert any(o["kind"] == "on" for o in ops)
    assert [o["id"] for o in ops] == [f"O{i + 1}" for i in range(len(ops))]


def test_flat_site_offers_only_on():
    assert {o["kind"] for o in think.survey(flat_site())["opportunities"]} == {"on"}


def test_cliff_offers_terraces_facing_the_drop():
    d = flat_site()
    d.fill(Box(0, 4, 0, 15, 8, 7), "stone")  # north half 5 higher, drops south
    d.mark_as_terrain()
    into = [o for o in think.survey(d)["opportunities"] if o["kind"] == "into"]
    assert into[0]["idea"].startswith("merge into cliff A: carve rooms") and into[0]["idea"].endswith("facing s")
    assert into[0]["y"] == 4


def test_survey_asks_what_is_missing_and_is_remembered():
    d = pit_site()
    info = think.survey(d)
    assert len(info["questions"]) == 3 and think.stage(d) == "surveyed"
    assert d.clone().think["survey"]["opportunities"] == info["opportunities"]
    d.entries = [(1, 9, 1)]
    d.materials = {"@wall": "stone_bricks"}
    assert len(think.survey(d)["questions"]) == 1


def test_non_site_designs_are_free_and_fresh_sites_are_new():
    assert think.stage(Design.empty("part", 4, 4, 4)) == "free"
    assert think.stage(pit_site()) == "new"


def brief(d, **kw):
    args = dict(purpose="storage + bed", size={"width": 7, "length": 7, "storeys": 2},
                arrival="from the north edge path", first_reveal="the roof over the pit rim",
                outlook="back up the cliff", concepts=[{"opportunity": "O1", "why": "uses the pit"},
                                                       {"opportunity": "O3", "why": "comparison"}])
    args.update(kw)
    if "survey" in d.think and "scope" not in d.think:
        scope.record(d, "storage + bed hut", width=7, length=7, height=8)
    return think.record_brief(d, **args)


def test_brief_needs_survey_first():
    with pytest.raises(ValueError, match="survey_site"):
        brief(pit_site())


def test_brief_needs_an_into_concept_when_the_site_has_one():
    d = pit_site()
    ops = think.survey(d)["opportunities"]
    assert [o["kind"] for o in ops] == ["into", "into", "on"]
    with pytest.raises(ValueError, match="into"):
        brief(d, concepts=[{"opportunity": "O3", "why": "a"}, {"opportunity": "O3", "why": "b"}])
    with pytest.raises(ValueError, match="on top"):
        brief(d, concepts=[{"opportunity": "O1", "why": "a"}, {"opportunity": "O2", "why": "b"}])


def test_brief_rejects_unknown_opportunity_and_empty_answers():
    d = pit_site()
    think.survey(d)
    with pytest.raises(ValueError, match="unknown opportunity"):
        brief(d, concepts=[{"opportunity": "O99", "why": "a"}, {"opportunity": "O3", "why": "b"}])
    with pytest.raises(ValueError, match="empty"):
        brief(d, outlook="  ")


def test_brief_ok_moves_to_briefed_and_warns_about_entries_and_materials():
    d = pit_site()
    think.survey(d)
    r = brief(d)
    assert think.stage(d) == "briefed" and "storage + bed" in r["markdown"] and "**O1 (into)**" in r["markdown"]
    assert any("entry_points" in w for w in r["warnings"]) and any("@materials" in w for w in r["warnings"])
    assert d.think["brief"]["concepts"][0]["opportunity"]["idea"].startswith("merge into pit A")


def test_flat_site_one_concept_is_enough():
    d = flat_site()
    assert len(think.survey(d)["opportunities"]) == 1
    brief(d, concepts=[{"opportunity": "O1", "why": "only flat ground"}])
    assert think.stage(d) == "briefed"


def test_skip_reason_goes_straight_to_picked():
    d = pit_site()
    think.survey(d)
    brief(d, concepts=[{"opportunity": "O1", "why": "fix"}], skip_variants_reason="user: just fix the door")
    assert think.stage(d) == "picked" and d.think["picked"] == "skipped: user: just fix the door"


def test_require_names_the_next_step_for_each_stage():
    d = pit_site()
    with pytest.raises(ValueError, match="^Read the site first: call survey_site"):
        think.require(d, "massing")
    think.survey(d)
    with pytest.raises(ValueError, match="^Read the request first: call record_scope"):
        think.require(d, "massing")
    scope.record(d, "bed hut", width=7, length=7, height=8)
    with pytest.raises(ValueError, match="^Write the brief first: call record_brief"):
        think.require(d, "massing")
    brief(d)
    with pytest.raises(ValueError, match="^Bring taste first: call reference_board"):
        think.require(d, "massing")
    taste.skip(d, "test fixture")
    think.require(d, "massing")
    with pytest.raises(ValueError, match="^Pick a massing first"):
        think.require(d, "detail")
    d.think["picked"] = "court"
    think.require(d, "detail")
    think.require(Design.empty("part", 3, 3, 3), "detail")  # standalone parts are never gated


def test_slivers_are_not_opportunities():
    info = {"features": [
        {"id": "A", "kind": "cliff", "cells": 2, "bbox": [0, 0, 1, 0], "top_y": 9, "height": 9, "faces": "n"},
        {"id": "B", "kind": "cliff", "cells": 6, "bbox": [0, 5, 5, 5], "top_y": 9, "height": 5, "faces": "s"},
        {"id": "C", "kind": "cave", "cells": 19, "bbox": [4, 6, 6, 8], "y_range": [6, 8], "depth": 4},
        {"id": "D", "kind": "cave", "cells": 120, "bbox": [9, 9, 20, 20], "y_range": [5, 9], "depth": 9},
        {"id": "E", "kind": "overhang", "cells": 4, "bbox": [4, 0, 5, 0], "y_range": [5, 6], "depth": 2},
        {"id": "F", "kind": "overhang", "cells": 30, "bbox": [0, 9, 9, 11], "y_range": [5, 6], "depth": 3},
    ]}
    assert [o["uses"] for o in think.opportunities(info)] == [["B"], ["D"], ["F"]]


def test_solid_block_outs_say_floor_and_access_come_later():
    from test_massing import briefed_pit

    from llmatica import massing

    v = massing.make_variant(briefed_pit(), "court", "O1", "white_wool",
                             boxes=[dict(x=8, y=4, z=8, width=5, height=4, length=5)])
    s = massing.score(v)
    assert s["floor_area"] == 0 and "solid block-out" in s["note"]
    assert "reachable floor" not in massing.recommend({"court": s})["why"]


def ripple_site():
    """20x12x20 diagonal ripples, heights 4-6: no flat patch, pit or cliff, so no opportunities."""
    d = Design.empty("plot", 20, 12, 20)
    for x in range(20):
        for z in range(20):
            d.fill(Box(x, 0, z, x, 4 + (x + z) % 3, z), "stone")
    d.mark_as_terrain()
    return d


def test_a_site_with_no_opportunities_can_still_be_briefed():
    d = ripple_site()
    assert think.survey(d)["opportunities"] == []
    r = brief(d, concepts=[])
    assert think.stage(d) == "picked" and "no opportunities" in d.think["picked"]
    assert r["brief"]["concepts"] == []
    taste.skip(d, "test fixture")
    think.require(d, "detail")  # nothing to compare, so building is open once taste is in


def test_a_skip_on_an_empty_site_needs_no_concept():
    d = ripple_site()
    think.survey(d)
    brief(d, concepts=[], skip_variants_reason="user: just build it")
    assert think.stage(d) == "picked"


def two_terrace_site():
    d = Design.empty("plot", 24, 12, 12)
    d.fill(Box(0, 0, 0, 23, 3, 11), "stone")
    d.fill(Box(12, 4, 0, 23, 4, 11), "stone")  # a 1-high step: two flats, no cliff
    d.mark_as_terrain()
    return d


def test_one_concept_is_enough_when_the_site_offers_only_on_top_ideas():
    d = two_terrace_site()
    ops = think.survey(d)["opportunities"]
    assert {o["kind"] for o in ops} == {"on"} and len(ops) == 2
    brief(d, concepts=[{"opportunity": "O1", "why": "the bigger flat"}])
    assert think.stage(d) == "briefed"


def test_skipping_variants_does_not_skip_taste():
    from llmatica import taste

    d = pit_site()
    think.survey(d)
    brief(d, skip_variants_reason="user: 'just build it in the pit'")
    assert think.stage(d) == "picked"
    for level in ("massing", "detail"):
        with pytest.raises(ValueError, match="reference_board"):
            think.require(d, level)
    taste.skip(d, "user: 'no references needed'")
    think.require(d, "detail")


# ---------------------------------------------------------------- self-critique before saving

def built_site():
    d = flat_site()
    d.fill(Box(4, 4, 4, 8, 7, 8), "oak_planks", "hollow")
    return d


def answers(fail_at=None, n=None):
    from llmatica import lint

    out = [{"verdict": "pass", "note": "checked on the contact sheet"} for _ in lint.CRITIQUE_CHECKLIST]
    if fail_at is not None:
        out[fail_at] = {"verdict": "fail", "note": "lantern is one block off the axis"}
    return out[:n] if n is not None else out


def test_saving_a_site_build_needs_a_critique():
    with pytest.raises(ValueError, match="record_critique"):
        think.require_critique(built_site())


def test_free_designs_save_without_a_critique():
    d = Design.empty("free", 6, 6, 6)
    d.fill(Box(0, 0, 0, 5, 3, 5), "oak_planks", "hollow")
    assert think.require_critique(d) is None


def test_a_passing_critique_unlocks_the_save():
    d = built_site()
    r = think.record_critique(d, answers())
    assert r["fails"] == [] and think.require_critique(d) is None


def test_every_checklist_line_needs_an_answer():
    from llmatica import lint

    d = built_site()
    with pytest.raises(ValueError, match=str(len(lint.CRITIQUE_CHECKLIST))):
        think.record_critique(d, answers(n=3))
    with pytest.raises(ValueError, match="note"):
        think.record_critique(d, [{"verdict": "pass", "note": " "}] * len(lint.CRITIQUE_CHECKLIST))
    with pytest.raises(ValueError, match="verdict"):
        think.record_critique(d, [{"verdict": "meh", "note": "x"}] * len(lint.CRITIQUE_CHECKLIST))


def test_a_failed_line_blocks_the_save_until_it_is_fixed():
    from llmatica import lint

    d = built_site()
    r = think.record_critique(d, answers(fail_at=0))
    assert r["fails"][0]["line"] == lint.CRITIQUE_CHECKLIST[0]
    with pytest.raises(ValueError, match="lantern is one block off"):
        think.require_critique(d)


def test_editing_after_the_critique_needs_a_new_look():
    d = built_site()
    think.record_critique(d, answers())
    d.set(6, 8, 6, "lantern")
    with pytest.raises(ValueError, match="changed"):
        think.require_critique(d)


def test_the_user_can_wave_the_critique_through():
    d = built_site()
    r = think.require_critique(d, user_override="just save it, I'll fix it in game")
    assert "just save it" in r
    with pytest.raises(ValueError, match="quote"):
        think.require_critique(d, user_override="  ")


def test_the_checklist_covers_symmetry_and_finish():
    from llmatica import lint

    text_ = " ".join(lint.CRITIQUE_CHECKLIST).lower()
    assert "symmetr" in text_ and "pane" in text_ and "overhang" in text_ and "threshold" in text_


def test_every_gate_message_names_the_skip_route():
    with pytest.raises(ValueError, match="skip_variants_reason"):
        think.require(flat_site(), "massing")
    d = flat_site()
    think.survey(d)
    with pytest.raises(ValueError, match="skip_variants_reason"):
        think.require(d, "massing")
