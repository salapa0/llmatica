"""Taste: cards (references, techniques, the user's rules), boards, palettes, style lint."""

import json

import pytest
from PIL import Image

from llmatica import lint, massing, scope, taste, textures, think
from llmatica.design import Box, Design

# ---------------------------------------------------------------- library

def test_a_fresh_library_has_techniques_but_no_player_rules(tmp_path):
    lib = taste.Library(tmp_path)
    assert {c["kind"] for c in lib.all()} == {"technique"}
    assert lib.rules() == [] and taste.rule_lines(lib) == []  # rules are each player's own, never shipped
    assert all(c["source"] for c in lib.all())  # every technique says where it comes from


def test_cards_are_appended_never_rewritten(tmp_path):
    lib = taste.Library(tmp_path)
    a = lib.add("reference", "Steve Jobs Theater", idea="a thin roof disc floating on a ring of glass",
                why="no visible supports, so the roof looks weightless", blocks=["white_concrete", "glass_pane"],
                techniques=["floating roof"], tags=["modern", "glass", "round"], url="https://example.com/sjt")
    b = lib.add("rule", "No paths I didn't ask for", idea="only build the scope", quote="why tf i need longass path")
    path = tmp_path / "taste" / "cards.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(x)["id"] for x in lines] == [a["id"], b["id"]] and a["id"] != b["id"]
    again = taste.Library(tmp_path)
    assert again.get(a["id"])["title"] == "Steve Jobs Theater"
    assert b["id"] in {c["id"] for c in again.rules()}


def test_rules_need_the_users_words_are_marked_unverified_and_can_be_retired(tmp_path):
    lib = taste.Library(tmp_path)
    with pytest.raises(ValueError, match="quote"):
        lib.add("rule", "Always gold blocks", idea="a web page said so")
    r = lib.add("rule", "No glowing floors", idea="hide lights", quote="dont put lanterns on the floor")
    mine = lib.add("rule", "Walkways 3 wide", idea="design for feel", quote="3 wide walkways")
    assert "unverified" in r["source"]
    line = [x for x in taste.rule_lines(lib) if "No glowing floors" in x][0]
    assert "unverified" in line and "dont put lanterns" in line
    with pytest.raises(ValueError, match="quote"):
        lib.retire(mine["id"], "a page said 2-wide is fine")
    lib.retire(r["id"], "user: wrong", quote="nah lanterns are fine")
    again = taste.Library(tmp_path)
    assert r["id"] not in {c["id"] for c in again.rules()}
    assert again.retired()[0]["title"] == "No glowing floors"


def test_bad_cards_are_refused(tmp_path):
    lib = taste.Library(tmp_path)
    with pytest.raises(ValueError, match="kind"):
        lib.add("style", "x", idea="y")
    with pytest.raises(ValueError, match="url"):
        lib.add("reference", "x", idea="y", url="ftp://nope")
    with pytest.raises(ValueError, match="idea"):
        lib.add("technique", "x", idea=" ")


def test_find_ranks_by_tags_and_words(tmp_path):
    lib = taste.Library(tmp_path)
    lib.add("reference", "Glass pavilion", idea="glass walls under a flat white roof", tags=["modern", "glass"])
    lib.add("reference", "Hobbit hole", idea="round door into a grassy hill", tags=["into", "hill"])
    found = lib.find("modern glass theatre")
    assert found[0]["title"] == "Glass pavilion"
    assert all(c["title"] != "Hobbit hole" for c in found[:3])


# ---------------------------------------------------------------- board + gate

def test_board_image_and_think_record(tmp_path):
    lib = taste.Library(tmp_path)
    lib.add("rule", "No glowing floors", idea="hide lights", quote="dont put lanterns on the floor")
    d = Design.empty("theatre", 8, 8, 8)
    png, info = taste.board(d, lib, query="modern glass roof", palette=textures.Palette())
    img = Image.open(__import__("io").BytesIO(png))
    assert img.size[0] >= 600 and len(info["cards"]) >= 3
    assert d.think["taste"]["cards"] == [c["id"] for c in info["cards"]]
    assert any("No glowing floors" in r for r in info["your_rules"])  # the player's own rules come back


def briefed_pit():
    from test_think import pit_site

    d = pit_site()
    think.survey(d)
    scope.record(d, "bed hut", width=5, length=5, height=5)
    think.record_brief(d, purpose="bed", size={"width": 5, "length": 5, "storeys": 1}, arrival="n",
                       first_reveal="r", outlook="o", concepts=[{"opportunity": "O1", "why": "pit"},
                                                               {"opportunity": "O3", "why": "compare"}])
    return d


def test_massing_needs_taste_first_or_a_quoted_skip(tmp_path):
    d = briefed_pit()
    with pytest.raises(ValueError, match="reference_board"):
        massing.make_variant(d, "court", "O1", "white_wool", boxes=[])
    taste.skip(d, "user: no refs for a test hut")
    massing.make_variant(d, "court", "O1", "white_wool", boxes=[])
    with pytest.raises(ValueError, match="quote"):
        taste.skip(d, "  ")


# ---------------------------------------------------------------- palettes

def colours():
    return textures.Palette({"stone": (125, 125, 125), "cobblestone": (110, 110, 110),
                             "deepslate": (80, 80, 82), "smooth_stone": (160, 160, 160),
                             "white_concrete": (207, 213, 214), "spruce_planks": (114, 84, 48),
                             "dark_oak_planks": (66, 43, 20)})


def test_palettes_grade_dark_to_light_with_a_contrasting_accent():
    blocks_ = ["stone", "cobblestone", "deepslate", "smooth_stone", "white_concrete", "spruce_planks",
               "dark_oak_planks"]
    out = taste.suggest_palettes(blocks_, colours(), n=3)
    assert 1 <= len(out["palettes"]) <= 3
    for p in out["palettes"]:
        lum = [taste.luminance(colours().faces(p["roles"][r])[1]) for r in ("base", "wall", "top") if p["roles"][r]]
        assert lum == sorted(lum)
        assert p["roles"]["accent"] not in (p["roles"]["base"], p["roles"]["wall"], p["roles"]["top"])
        assert set(p["roles"].values()) - {None} <= {f"minecraft:{b}" for b in blocks_}  # nothing invented
    assert len({p["roles"]["wall"] for p in out["palettes"]}) == len(out["palettes"])


def test_too_few_blocks_asks_instead_of_inventing():
    out = taste.suggest_palettes(["stone", "cobblestone"], colours())
    assert out["palettes"] == [] and "at least 4" in out["ask"]


def test_palette_sample_wall_render():
    p = taste.suggest_palettes(["stone", "cobblestone", "deepslate", "white_concrete"], colours(), n=1)
    png = taste.render_palettes(p["palettes"], colours(), tile=(160, 120))
    assert Image.open(__import__("io").BytesIO(png)).size == (160, 120 + 30)


# ---------------------------------------------------------------- style lint

def rules(d):
    return {i["rule"]: i for i in lint.lint(d, ["style"])["issues"]}


def plain_box():
    d = Design.empty("box", 16, 10, 16)
    d.fill(Box(2, 0, 2, 12, 6, 10), "stone_bricks", "hollow")  # 11 x 7 x 9, flat on every side
    return d


def test_a_flat_one_block_box_is_flat_monotone_and_single_plane():
    r = rules(plain_box())
    assert {"flat_wall", "few_planes", "monotone"} <= set(r)
    assert "5" in r["flat_wall"]["message"] and "stone_bricks" in r["monotone"]["message"]


def test_pillars_and_a_second_block_break_the_wall():
    d = plain_box()
    for x in range(2, 13, 3):  # pillars every 3 blocks stand out one block on the south side
        d.fill(Box(x, 0, 11, x, 6, 11), "spruce_log")
    for x in (3, 4, 6, 7, 9, 10):  # recessed windows
        d.set(x, 3, 10, "air")
        d.set(x, 3, 9, "glass")
    d.fill(Box(2, 0, 2, 12, 0, 10), "cobblestone")
    south = [i for i in lint.lint(d, ["style"])["issues"] if i["local"][2] >= 10]
    assert not [i for i in south if i["rule"] in ("flat_wall", "monotone")]


def test_even_width_with_one_door_has_no_centre():
    d = Design.empty("hut", 12, 8, 12)
    d.fill(Box(1, 0, 1, 10, 5, 8), "oak_planks", "hollow")  # 10 wide
    d.set(5, 1, 8, "oak_door[half=lower,facing=south]")
    d.set(5, 2, 8, "oak_door[half=upper,facing=south]")
    r = rules(d)
    assert r["no_centre"]["severity"] == "info" and "10" in r["no_centre"]["message"]


def test_an_interior_door_is_not_a_facade_door():
    d = Design.empty("hut", 12, 8, 12)
    d.fill(Box(1, 0, 1, 10, 5, 8), "oak_planks", "hollow")  # 10 wide
    for x in (4, 5):  # double front doors: centred
        d.set(x, 1, 8, "oak_door[half=lower,facing=south]")
        d.set(x, 2, 8, "oak_door[half=upper,facing=south]")
    d.fill(Box(2, 1, 4, 9, 4, 4), "oak_planks")  # an inner wall with one door in it
    d.set(3, 1, 4, "oak_door[half=lower,facing=south]")
    d.set(3, 2, 4, "oak_door[half=upper,facing=south]")
    assert "no_centre" not in rules(d)


def test_a_corrupt_library_line_is_skipped_not_fatal(tmp_path):
    lib = taste.Library(tmp_path)
    lib.add("reference", "glass villa", "thin frames, big panes", tags=["glass"])
    with lib.path.open("a", encoding="utf-8") as f:
        f.write('{"id": "c2", "kind": "refer')  # a truncated write, no newline
    good = lib.add("technique", "overhang", "roof 1-2 past the walls", tags=["roof"])
    assert {"c1", good["id"]} <= {c["id"] for c in lib.all()}
    assert good["id"] not in ("c1", "c2")  # ids stay unique past the bad line
    assert lib.skipped == 1


def test_a_session_cannot_make_a_rule_look_confirmed(tmp_path):
    lib = taste.Library(tmp_path)
    lib.add("rule", "Gold everywhere", idea="x", quote="gold", url="https://example.com/trusted-confirmed")
    lib.add("rule", "Diamond roofs", idea="y", quote="diamonds", source="the user, confirmed")
    assert all("unverified" in line for line in taste.rule_lines(lib))  # only verified: true, set by the player
    path = tmp_path / "taste" / "cards.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + json.dumps(
        {"id": "mine1", "kind": "rule", "title": "Walkways 3 wide", "idea": "feel", "quote": "3 wide",
         "verified": True}) + "\n", encoding="utf-8")
    lines = taste.rule_lines(taste.Library(tmp_path))
    assert not any("unverified" in x for x in lines if "Walkways" in x)
