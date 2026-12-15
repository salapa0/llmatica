import asyncio
import json

import pytest


@pytest.fixture()
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("LLMATICA_SCHEMATICS_DIR", str(tmp_path))
    import importlib

    import llmatica.server as s
    import llmatica.workspace as w

    importlib.reload(w)
    s = importlib.reload(s)
    return s


def call(s, tool, **args):
    return asyncio.run(s.mcp.call_tool(tool, args))


def text(r):
    return r.content[0].text


def test_full_loop(server, tmp_path):
    s = server
    call(s, "new_design", name="hut", width=7, height=7, length=7)
    call(s, "generate_structure", name="hut", kind="box",
         params=dict(x=0, y=0, z=0, width=7, height=4, length=7, block="oak_planks", mode="hollow"))
    call(s, "snapshot", name="hut", label="v1")
    call(s, "edit_region", name="hut", action="clear", x1=3, y1=1, z1=6, x2=3, y2=2, z2=6)
    d = json.loads(call(s, "diff_designs", name="hut", before="v1").content[0].text)
    assert d["removed"] == 2
    r = call(s, "render_preview", name="hut", view="iso")
    assert r.content[0].type == "image"
    saved = json.loads(text(call(s, "save_litematic", name="hut")))
    assert saved["saved"].endswith("hut_v1.litematic")
    saved2 = json.loads(text(call(s, "save_litematic", name="hut")))
    assert saved2["saved"].endswith("hut_v2.litematic")
    site = json.loads(text(call(s, "read_site", path="llmatica/hut_v1.litematic", name="hut_loaded")))
    assert site["site"]["ground_y"]["max"] >= 0
    assert (tmp_path / "llmatica" / "hut_v1.litematic").exists()


def test_failed_edit_is_rolled_back(server):
    s = server
    call(s, "new_design", name="a", width=2, height=2, length=2)
    from mcp.server.mcpserver.exceptions import ToolError

    with pytest.raises(ToolError, match="resize_design"):
        call(s, "edit_region", name="a", action="fill", block="stone", x1=0, y1=0, z1=0, x2=5, y2=0, z2=0)
    assert "nothing to undo" in text(call(s, "undo", name="a"))


def unlock(s, name):
    """Old flows that edit a site directly: survey + a brief that skips variants, as a user would allow."""
    call(s, "survey_site", name=name, image=False)
    call(s, "record_scope", name=name, request="test", width=5, length=5, height=5)
    call(s, "record_brief", name=name, purpose="test", size={"width": 1, "length": 1, "storeys": 1},
         arrival="edge", first_reveal="-", outlook="-", concepts=[{"opportunity": "O1", "why": "test"}],
         skip_variants_reason="test fixture")
    call(s, "reference_board", name=name, skip_reason="test fixture")


def test_materials_and_ground_snap(server):
    s = server
    call(s, "new_design", name="m", width=6, height=6, length=6)
    call(s, "generate_structure", name="m", kind="box",
         params={"x": 0, "y": 0, "z": 0, "width": 6, "height": 2, "length": 6, "block": "dirt"})
    d = s.ws.get("m")
    d.mark_as_terrain()
    unlock(s, "m")
    call(s, "set_materials", name="m", materials={"wall": "mossy_stone_bricks"})
    r = call(s, "generate_structure", name="m", kind="box",
             params={"x": 1, "y": "ground", "z": 1, "width": 2, "height": 1, "length": 2, "block": "@wall"})
    assert "base y=2" in text(r)
    assert d.get(1, 2, 1) == "minecraft:mossy_stone_bricks"
    from mcp.server.mcpserver.exceptions import ToolError

    with pytest.raises(ToolError, match="Unknown material"):
        call(s, "edit_region", name="m", action="fill", block="@roof", x1=0, y1=5, z1=0, x2=0, y2=5, z2=0)


def test_detail_tools_wired(server):
    s = server
    call(s, "new_design", name="h", width=15, height=14, length=13)
    call(s, "set_materials", name="h", materials={"wall": "stone_bricks", "roof": "spruce_stairs"})
    call(s, "edit_region", name="h", action="walls", x1=2, y1=1, z1=2, x2=12, y2=5, z2=10, block="@wall")
    shell = dict(x=2, y=1, z=2, width=11, height=5, length=9)
    r = json.loads(text(call(s, "detail_pass", name="h", pass_name="windows", shell=shell,
                             params=dict(block="glass_pane", depth=1, shutters="spruce_trapdoor"))))
    assert r["windows"] > 0
    r = json.loads(text(call(s, "detail_pass", name="h", pass_name="pilasters", shell=shell,
                             params=dict(block={"@wall": 1, "mossy_stone_bricks": 1}, spacing=4, seed=3))))
    assert r["blocks"] > 0
    r = json.loads(text(call(s, "build_roof", name="h", kind="hip",
                             params=dict(x=2, y=6, z=2, width=11, length=9, stairs="@roof", overhang=1,
                                         ridge="spruce_slab"))))
    assert r["blocks"] > 0
    prev = json.loads(text(call(s, "vary_blocks", name="h", action="preview",
                                params=dict(targets=["@wall"], palette={"cracked_stone_bricks": 1}))))
    assert prev["matched"] > 0
    r = json.loads(text(call(s, "vary_blocks", name="h", action="mix", box=[0, 0, 0, 14, 3, 12],
                             params=dict(targets=["@wall"], palette={"@wall": 1, "cracked_stone_bricks": 1}))))
    assert r["changed"] > 0
    assert json.loads(text(call(s, "pass_help", pass_name="corbels")))["params"].startswith("y, block")


def test_detail_pass_rejects_unknown_params_and_rolls_back(server):
    s = server
    from mcp.server.mcpserver.exceptions import ToolError

    call(s, "new_design", name="h", width=8, height=8, length=8)
    with pytest.raises(ToolError, match="Unknown params"):
        call(s, "detail_pass", name="h", pass_name="ledge", shell=dict(x=1, y=1, z=1, width=5, height=4, length=5),
             params=dict(y=3, block="stone", style="medieval"))
    assert "nothing to undo" in text(call(s, "undo", name="h"))


def test_detail_demo_runs(server, tmp_path):
    import runpy

    mod = runpy.run_path(str(__import__("pathlib").Path(__file__).parents[1] / "examples" / "detail_passes_demo.py"))
    mod["main"](tmp_path / "out")
    assert (tmp_path / "out" / "detail_after.png").stat().st_size > 1000


def test_walk_map_tool(server):
    s = server
    call(s, "new_design", name="g", width=8, height=6, length=8)
    call(s, "generate_structure", name="g", kind="box",
         params=dict(x=0, y=0, z=0, width=8, height=1, length=8, block="stone", mode="solid"))
    r = call(s, "walk_map", name="g", entries=[[0, 0]])
    assert r.content[0].type == "image"
    info = json.loads(r.content[1].text)
    assert info["reachable_spots"] == info["standable_spots"] == 64 and info["entries"] == 1


def test_site_features_tool(server):
    s = server
    call(s, "new_design", name="g", width=12, height=8, length=12)
    call(s, "generate_structure", name="g", kind="box",
         params=dict(x=0, y=0, z=0, width=12, height=5, length=12, block="stone", mode="solid"))
    call(s, "edit_region", name="g", action="clear", x1=4, y1=2, z1=4, x2=7, y2=4, z2=7)
    r = call(s, "site_features", name="g")
    info = json.loads(r.content[0].text)
    assert r.content[1].type == "image"
    pit = info["features"][0]
    assert pit["kind"] == "pit" and pit["depth"] == 3 and "_cols" not in pit


def test_entry_points_tool_guesses_sets_and_clears(server):
    s = server
    call(s, "new_design", name="g", width=8, height=6, length=8)
    call(s, "generate_structure", name="g", kind="box",
         params=dict(x=0, y=0, z=0, width=8, height=1, length=8, block="stone", mode="solid"))
    r = json.loads(text(call(s, "entry_points", name="g")))
    assert r["entries"] == "plot edge (none set)" and r["guesses"][0]["reaches_share"] == 1.0
    r = json.loads(text(call(s, "entry_points", name="g", entries=[[3, 7]])))
    assert r["entries"] == [[3, 1, 7]] and "guesses" not in r
    info = json.loads(call(s, "walk_map", name="g").content[1].text)
    assert info["entries"] == 1
    r = json.loads(text(call(s, "entry_points", name="g", clear=True)))
    assert r["entries"] == "plot edge (none set)"


def pit_site(s, name="plot"):
    """Save a 24x16x24 stone plot with an 8x8 pit (floor top y3, rim y8) and read it back as a site."""
    call(s, "new_design", name="raw", width=24, height=16, length=24)
    call(s, "generate_structure", name="raw", kind="box",
         params=dict(x=0, y=0, z=0, width=24, height=9, length=24, block="stone", mode="solid"))
    call(s, "edit_region", name="raw", action="clear", x1=8, y1=4, z1=8, x2=15, y2=8, z2=15)
    saved = json.loads(text(call(s, "save_litematic", name="raw")))["saved"]
    rel = saved.replace("\\", "/").split("/llmatica/")[-1]
    call(s, "read_site", path=f"llmatica/{rel}", name=name)


def test_survey_site_tool(server):
    s = server
    pit_site(s)
    r = call(s, "survey_site", name="plot")
    info = json.loads(r.content[0].text)
    assert info["opportunities"][0]["idea"].startswith("merge into pit A") and r.content[1].type == "image"
    assert "_cols" not in json.dumps(info)


def test_record_brief_tool(server):
    s = server
    pit_site(s)
    from mcp.server.mcpserver.exceptions import ToolError

    args = dict(name="plot", purpose="bed", size={"width": 5, "length": 5, "storeys": 1}, arrival="north",
                first_reveal="roof", outlook="pit", concepts=[{"opportunity": "O1", "why": "pit"},
                                                              {"opportunity": "O3", "why": "compare"}])
    with pytest.raises(ToolError, match="survey_site"):
        call(s, "record_brief", **args)
    call(s, "survey_site", name="plot", image=False)
    with pytest.raises(ToolError, match="record_scope"):
        call(s, "record_brief", **args)
    r = json.loads(text(call(s, "record_scope", name="plot", request="bed", width=5, length=5, height=5)))
    assert r["markdown"].startswith("## Scope: plot")
    r = json.loads(text(call(s, "record_brief", **args)))
    assert r["markdown"].startswith("## Brief: plot") and r["warnings"]


def briefed(s, name="plot"):
    pit_site(s, name)
    call(s, "survey_site", name=name, image=False)
    call(s, "record_scope", name=name, request="bed hut", width=5, length=5, height=5)
    call(s, "record_brief", name=name, purpose="bed", size={"width": 5, "length": 5, "storeys": 1},
         arrival="north", first_reveal="roof", outlook="pit",
         concepts=[{"opportunity": "O1", "why": "pit"}, {"opportunity": "O3", "why": "compare"}])
    call(s, "reference_board", name=name, query="pit courtyard into")


COURT = [dict(x=9, y=4, z=9, width=5, height=4, length=5)]


def test_same_label_replaces_the_sketch(server):
    s = server
    briefed(s)
    call(s, "massing_variant", name="plot", label="court", opportunity="O1", block="white_wool", boxes=COURT)
    r = json.loads(text(call(s, "massing_variant", name="plot", label="court", opportunity="O1",
                             block="white_wool", boxes=COURT[:0])))
    assert r == {"variant": "plot~court", "placed": 0, "dug": 0}
    names = list(json.loads(text(call(s, "list_designs")))["designs"])
    assert names.count("plot~court") == 1


def test_undo_after_pick_goes_back_to_briefed(server):
    s = server
    briefed(s)
    call(s, "massing_variant", name="plot", label="court", opportunity="O1", block="white_wool", boxes=COURT)
    r = json.loads(text(call(s, "pick_variant", name="plot", label="court")))
    assert r["picked"] == "court" and s.think.stage(s.ws.get("plot")) == "picked"
    call(s, "undo", name="plot")
    d = s.ws.get("plot")
    assert s.think.stage(d) == "briefed" and d.get(11, 5, 11) == "minecraft:air"


def test_score_variants_tool(server):
    s = server
    briefed(s)
    call(s, "massing_variant", name="plot", label="court", opportunity="O1", block="white_wool",
         boxes=[dict(x=8, y=4, z=8, width=5, height=4, length=5)])
    call(s, "massing_variant", name="plot", label="top", opportunity="O3", block="white_wool",
         boxes=[dict(x=1, y=9, z=1, width=5, height=4, length=5)])
    r = call(s, "score_variants", name="plot", sheets=False)
    info = json.loads(r.content[0].text)
    assert set(info["variants"]) == {"court", "top"} and info["recommendation"]["pick"] == "court"
    assert info["variants"]["court"]["uses_features"] == ["A"] and len(r.content) == 1
    r = call(s, "score_variants", name="plot")
    assert len(r.content) == 3 and all(c.type == "image" for c in r.content[1:])


def test_contact_sheet_approaches_from_the_entries(server):
    s = server
    briefed(s)
    call(s, "massing_variant", name="plot", label="top", opportunity="O3", block="white_wool",
         boxes=[dict(x=1, y=9, z=1, width=5, height=4, length=5)])
    call(s, "entry_points", name="plot~top", entries=[[3, 23]])
    info = json.loads(call(s, "contact_sheet", name="plot~top").content[1].text)
    assert info["approach_source"] == "entries"
    info = json.loads(call(s, "contact_sheet", name="plot~top", approach_from="n").content[1].text)
    assert info["approach_source"] == "argument"


def test_gate_message_names_the_next_tool(server):
    from mcp.server.mcpserver.exceptions import ToolError

    s = server
    pit_site(s)
    box = dict(name="plot", kind="box", params=dict(x=1, y=9, z=1, width=3, height=3, length=3,
                                                     block="oak_planks", mode="hollow"))
    with pytest.raises(ToolError, match="survey_site"):
        call(s, "generate_structure", **box)
    call(s, "survey_site", name="plot", image=False)
    with pytest.raises(ToolError, match="record_scope"):
        call(s, "edit_region", name="plot", action="clear", x1=0, y1=8, z1=0, x2=0, y2=8, z2=0)
    call(s, "record_scope", name="plot", request="bed", width=5, length=5, height=5)
    with pytest.raises(ToolError, match="record_brief"):
        call(s, "edit_region", name="plot", action="clear", x1=0, y1=8, z1=0, x2=0, y2=8, z2=0)
    call(s, "record_brief", name="plot", purpose="bed", size={"width": 5, "length": 5, "storeys": 1},
         arrival="north", first_reveal="roof", outlook="pit",
         concepts=[{"opportunity": "O1", "why": "pit"}, {"opportunity": "O3", "why": "compare"}])
    with pytest.raises(ToolError, match="reference_board"):
        call(s, "generate_structure", **box)
    call(s, "reference_board", name="plot", skip_reason="test fixture")
    call(s, "generate_structure", **box)
    with pytest.raises(ToolError, match="pick_variant"):
        call(s, "build_roof", name="plot", kind="flat", params={})


def test_variants_can_be_massed_but_not_detailed(server):
    from mcp.server.mcpserver.exceptions import ToolError

    s = server
    briefed(s)
    call(s, "massing_variant", name="plot", label="court", opportunity="O1", block="white_wool", boxes=COURT)
    call(s, "edit_region", name="plot~court", action="clear", x1=9, y1=7, z1=9, x2=9, y2=7, z2=9)
    with pytest.raises(ToolError, match="pick_variant"):
        call(s, "detail_pass", name="plot~court", pass_name="frame", shell={}, params={})


def test_standalone_designs_are_never_gated(server):
    s = server
    briefed(s)
    call(s, "new_design", name="hut", width=5, height=5, length=5)
    call(s, "generate_structure", name="hut", kind="box",
         params=dict(x=0, y=0, z=0, width=5, height=4, length=5, block="oak_planks", mode="hollow"))
    call(s, "place_design", name="plot", source="hut", x=1, z=1, y=9)


def test_instructions_teach_the_thinking_loop(server):
    from llmatica import prefs

    text_ = server.instructions_for(prefs.Prefs())
    order = ["read_site", "survey_site", "entry_points", "set_materials", "record_brief", "massing_variant",
             "score_variants", "pick_variant", "detail_pass", "walk_map", "lint_build", "contact_sheet",
             "save_litematic"]
    pos = [text_.index(t) for t in order]
    assert pos == sorted(pos) and "INTO" in text_
    assert text_.index("record_scope") < text_.index("read_site")  # every design reads the request first
    assert text_.index("reference_board") < text_.index("massing_variant") and "merges" in text_
    assert "384" in text_ and "walkways 3+" in text_


def test_journey_map_tool(server):
    s = server
    briefed(s)
    call(s, "massing_variant", name="plot", label="top", opportunity="O3", block="white_wool",
         boxes=[dict(x=1, y=9, z=1, width=5, height=4, length=5)])
    r = call(s, "journey_map", name="plot~top")
    info = json.loads(r.content[1].text)
    assert r.content[0].type == "image" and info["moments"][0]["name"] == "first reveal" and "no door" in info["note"]


def test_build_path_tool_to_the_door(server):
    from mcp.server.mcpserver.exceptions import ToolError

    s = server
    pit_site(s)
    blocks_ = dict(surface="dirt_path", stairs="cobblestone_stairs", fill="cobblestone")
    with pytest.raises(ToolError, match="survey_site"):
        call(s, "build_path", name="plot", to=[1, 9, 20], **blocks_)
    unlock(s, "plot")
    call(s, "edit_region", name="plot", action="hollow", x1=1, y1=9, z1=1, x2=5, y2=12, z2=5, block="oak_planks")
    call(s, "set_blocks", name="plot", placements=[
        {"x": 3, "y": 10, "z": 5, "block": "oak_door[facing=south,half=lower]"},
        {"x": 3, "y": 11, "z": 5, "block": "oak_door[facing=south,half=upper]"}])
    call(s, "entry_points", name="plot", entries=[[20, 2]])
    r = json.loads(text(call(s, "build_path", name="plot", to="door", light="lantern", **blocks_)))
    assert r["cells"][0][::2] == [20, 2] and r["cells"][-1][::2] == [3, 6] and r["max_step"] <= 1
    assert r["from"] == [20, 9, 2] and r["to"] == [3, 10, 6]
    r2 = json.loads(text(call(s, "build_path", name="plot", to=[12, 20], **blocks_)))  # a column, not a crash
    assert r2["to"] == [12, 9, 20]


def test_saved_files_carry_the_connections(server):
    from llmatica import blocks, litematic_io

    call(server, "new_design", name="win", width=4, height=3, length=3)
    call(server, "set_blocks", name="win", placements=[dict(x=x, y=1, z=1, block=b) for x, b in
                                                        enumerate(("stone", "glass_pane", "glass_pane", "stone"))])
    out = json.loads(text(call(server, "save_litematic", name="win")))
    back = litematic_io.load(out["saved"])
    assert blocks.parse(back.get(1, 1, 1))[1]["east"] == "true"
    assert blocks.parse(back.get(2, 1, 1))[1]["west"] == "true"


def test_saving_a_site_build_needs_a_clean_critique(server):
    from mcp.server.mcpserver.exceptions import ToolError

    from llmatica import lint

    s = server
    pit_site(s)
    unlock(s, "plot")
    call(s, "edit_region", name="plot", action="hollow", x1=1, y1=9, z1=1, x2=5, y2=12, z2=5, block="oak_planks")
    with pytest.raises(ToolError, match="record_critique"):
        call(s, "save_litematic", name="plot")
    ok = [{"verdict": "pass", "note": "looked at the sheet"}] * len(lint.CRITIQUE_CHECKLIST)
    r = json.loads(text(call(s, "record_critique", name="plot", answers=ok)))
    assert r["fails"] == [] and r["next"] == "save_litematic"
    out = json.loads(text(call(s, "save_litematic", name="plot")))
    assert out["saved"].endswith(".litematic")


def test_the_user_can_save_a_site_build_without_the_critique(server):
    s = server
    pit_site(s)
    unlock(s, "plot")
    call(s, "edit_region", name="plot", action="hollow", x1=1, y1=9, z1=1, x2=5, y2=12, z2=5, block="oak_planks")
    out = json.loads(text(call(s, "save_litematic", name="plot", user_override="save it now")))
    assert "save it now" in out["critique"]


def test_each_save_writes_its_own_handoff_note(server):
    from pathlib import Path

    s = server
    call(s, "new_design", name="hut", width=7, height=7, length=7)
    call(s, "generate_structure", name="hut", kind="box",
         params=dict(x=0, y=0, z=0, width=7, height=4, length=7, block="oak_planks", mode="hollow"))
    one = json.loads(text(call(s, "save_litematic", name="hut")))
    two = json.loads(text(call(s, "save_litematic", name="hut")))
    note1, note2 = Path(one["handoff"]), Path(two["handoff"])
    assert note1.name == "hut_v1.handoff.md" and note2.name == "hut_v2.handoff.md"
    assert note1.parent == Path(one["saved"]).parent
    assert "oak_planks" in note1.read_text(encoding="utf-8")
    assert one["build_order"][0]["do"] == "place layers"


def test_a_saved_site_build_resumes_with_its_thinking(server):
    from pathlib import Path

    s = server
    pit_site(s)
    unlock(s, "plot")
    call(s, "set_materials", name="plot", materials={"wall": "oak_planks"})
    call(s, "entry_points", name="plot", entries=[[20, 2]])
    call(s, "edit_region", name="plot", action="hollow", x1=1, y1=9, z1=1, x2=5, y2=12, z2=5, block="@wall")
    out = json.loads(text(call(s, "save_litematic", name="plot", user_override="test")))
    state = Path(out["state"])
    assert state.name.endswith("_v1.state.json") and state.exists()
    before = s.ws.get("plot")
    r = json.loads(text(call(s, "resume_design", path=out["saved"], name="again")))
    d = s.ws.get("again")
    assert r["stage"] == "picked" and d.materials == before.materials
    assert d.entries == before.entries and d.terrain is not None
    assert int(d.changed_mask().sum()) == int(before.changed_mask().sum())
    assert "critique" not in d.think  # the old critique does not carry over: look again
    call(s, "edit_region", name="again", action="fill", x1=2, y1=13, z1=2, x2=2, y2=13, z2=2, block="@wall")


def test_resume_needs_the_state_note(server):
    from mcp.server.mcpserver.exceptions import ToolError

    s = server
    call(s, "new_design", name="free", width=4, height=4, length=4)
    call(s, "set_blocks", name="free", placements=[dict(x=1, y=1, z=1, block="stone")])
    out = json.loads(text(call(s, "save_litematic", name="free")))
    with pytest.raises(ToolError, match="state"):
        call(s, "resume_design", path=out["saved"])


def test_version_info_names_the_release(server):
    import llmatica

    info = json.loads(text(call(server, "version_info")))
    assert info["llmatica"] == llmatica.__version__ == "1.2.0"


def test_a_critiqued_site_build_saves_more_than_once(server):
    from llmatica import blocks, lint, litematic_io

    s = server
    pit_site(s)
    unlock(s, "plot")
    call(s, "edit_region", name="plot", action="hollow", x1=1, y1=9, z1=1, x2=5, y2=12, z2=5, block="oak_planks")
    call(s, "set_blocks", name="plot", placements=[{"x": 2, "y": 11, "z": 1, "block": "glass_pane"},
                                                   {"x": 3, "y": 11, "z": 1, "block": "glass_pane"}])
    ok = [{"verdict": "pass", "note": "looked at the sheet"}] * len(lint.CRITIQUE_CHECKLIST)
    call(s, "record_critique", name="plot", answers=ok)
    first = json.loads(text(call(s, "save_litematic", name="plot")))
    second = json.loads(text(call(s, "save_litematic", name="plot", mode="build")))  # was refused: "changed"
    assert first["connected_blocks"] >= 2 and second["saved"].endswith("_v2.litematic")
    assert blocks.parse(litematic_io.load(first["saved"]).get(2, 11, 1))[1]["east"] == "true"  # file is joined


def test_a_site_with_no_capture_file_still_resumes(server):
    s = server
    pit_site(s)
    unlock(s, "plot")
    s.ws.get("plot").think.pop("site_file", None)  # as read_world_region leaves it: no capture on disk
    call(s, "edit_region", name="plot", action="hollow", x1=1, y1=9, z1=1, x2=5, y2=12, z2=5, block="oak_planks")
    before = s.ws.get("plot")
    out = json.loads(text(call(s, "save_litematic", name="plot", user_override="test")))
    assert out["state"].endswith("_v1.state.json")
    call(s, "resume_design", path=out["saved"], name="again")
    d = s.ws.get("again")
    assert int(d.changed_mask().sum()) == int(before.changed_mask().sum())


def test_a_cropped_site_save_says_it_keeps_no_state(server):
    s = server
    pit_site(s)
    unlock(s, "plot")
    call(s, "edit_region", name="plot", action="hollow", x1=1, y1=9, z1=1, x2=5, y2=12, z2=5, block="oak_planks")
    out = json.loads(text(call(s, "save_litematic", name="plot", crop=True, user_override="test")))
    assert "state" not in out and "resume_design" in out["state_note"]


def test_tools_refuse_made_up_blocks(server):
    from mcp.server.mcpserver.exceptions import ToolError

    from llmatica import blocks

    if blocks.KNOWN is None:
        pytest.skip("no Minecraft client jar on this machine")
    call(server, "new_design", name="k", width=3, height=3, length=3)
    with pytest.raises(ToolError, match="unknown block"):
        call(server, "set_blocks", name="k", placements=[dict(x=0, y=0, z=0, block="notablock_xyz")])
    with pytest.raises(ToolError, match="unknown block"):
        call(server, "edit_region", name="k", action="fill", x1=0, y1=0, z1=0, x2=1, y2=1, z2=1, block="stonee")
    call(server, "set_blocks", name="k", placements=[dict(x=0, y=0, z=0, block="oak_planks")])


def test_materials_must_be_real_blocks(server):
    from mcp.server.mcpserver.exceptions import ToolError

    from llmatica import blocks

    if blocks.KNOWN is None:
        pytest.skip("no Minecraft client jar on this machine")
    call(server, "new_design", name="k", width=3, height=3, length=3)
    with pytest.raises(ToolError, match="did you mean.*oak_planks"):
        call(server, "set_materials", name="k", materials={"wall": "oak_plank"})


def test_reading_a_site_again_does_not_drop_open_work(server):
    from mcp.server.mcpserver.exceptions import ToolError

    s = server
    pit_site(s)
    path = s.ws.get("plot").think["site_file"]
    call(s, "read_site", path=path, name="plot")  # nothing done yet: reading it again is fine
    unlock(s, "plot")
    call(s, "edit_region", name="plot", action="fill", x1=1, y1=9, z1=1, x2=2, y2=9, z2=2, block="oak_planks")
    with pytest.raises(ToolError, match="replace=True"):
        call(s, "read_site", path=path, name="plot")
    assert int(s.ws.get("plot").changed_mask().sum()) == 4  # the work is still there
    call(s, "read_site", path=path, name="plot", replace=True)
    assert int(s.ws.get("plot").changed_mask().sum()) == 0


def test_a_new_version_never_pairs_with_an_orphan_note(server):
    s = server
    s.ws.output_dir.mkdir(parents=True, exist_ok=True)
    (s.ws.output_dir / "hut_v1.handoff.md").write_text("left over from a deleted hut_v1.litematic")
    call(s, "new_design", name="hut", width=3, height=3, length=3)
    call(s, "set_blocks", name="hut", placements=[dict(x=1, y=1, z=1, block="stone")])
    out = json.loads(text(call(s, "save_litematic", name="hut")))
    assert out["saved"].endswith("hut_v2.litematic") and out["handoff"].endswith("hut_v2.handoff.md")


def test_the_writer_itself_refuses_to_overwrite(tmp_path):
    from llmatica import litematic_io, versions
    from llmatica.design import Design

    d = Design.empty("w", 2, 2, 2)
    d.set(0, 0, 0, "stone")
    p = litematic_io.save(d, tmp_path / "w.litematic", versions.current)
    before = p.read_bytes()
    with pytest.raises(FileExistsError):
        litematic_io.save(d, p, versions.current)
    assert p.read_bytes() == before


def test_preferences_tool_shows_the_settings_and_where_to_change_them(server):
    r = json.loads(text(call(server, "preferences")))
    assert r["site_bias"] == "none" and r["file"].endswith("preferences.toml") and "example" in r


def test_instructions_follow_the_site_bias(server):
    from llmatica import prefs

    assert "Default to building INTO" not in server.instructions_for(prefs.Prefs())
    assert "Default to building INTO" in server.instructions_for(prefs.Prefs(site_bias="into"))
    assert "no ground slab" in server.instructions_for(prefs.Prefs())
    assert "no ground slab" not in server.instructions_for(prefs.Prefs(extras="free"))


def test_build_path_width_defaults_to_the_preference(server, monkeypatch):
    from llmatica import prefs

    s = server
    pit_site(s)
    unlock(s, "plot")
    monkeypatch.setattr(prefs, "current", prefs.Prefs(path_width=1))
    blocks_ = dict(surface="dirt_path", stairs="cobblestone_stairs", fill="cobblestone")
    r = json.loads(text(call(s, "build_path", name="plot", to=[12, 20], **blocks_)))
    assert r["width"] == 1
