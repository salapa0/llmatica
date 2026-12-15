import io
import json
import zipfile

import numpy as np
from PIL import Image

from llmatica import eyes, lint, shapes, textures
from llmatica.design import Box, Design


def site_with_hut(door=True):
    d = Design.empty("site", 40, 20, 40)
    d.fill(Box(0, 0, 0, 39, 4, 39), "dirt")
    d.fill(Box(0, 5, 0, 39, 5, 39), "grass_block[snowy=false]")
    d.mark_as_terrain()
    shapes.generate(d, "box", dict(x=15, y=6, z=15, width=9, height=4, length=7, block="stone_bricks",
                                   mode="walls"))
    shapes.generate(d, "gable_roof", dict(x=15, y=10, z=15, width=9, length=7, stairs="oak_stairs", axis="x",
                                          fill_block="oak_planks", overhang=1))
    if door:
        d.set(19, 6, 21, "oak_door[facing=north,half=lower,hinge=left,open=false]")
        d.set(19, 7, 21, "oak_door[facing=north,half=upper,hinge=left,open=false]")
        d.set(19, 6, 18, "lantern[hanging=false]")
    return d


def test_eye_render_sees_the_build():
    d = site_with_hut()
    cam = eyes.Camera((19.5, 7.62, 32.5), (19.5, 8, 18), width=120, height=80)
    res = eyes.render_eye(d, cam, palette=textures.Palette())
    assert res.image.size == (120, 80)
    assert 0.1 < res.build_fraction < 0.9
    # looking away from it: no build
    away = eyes.Camera((19.5, 7.62, 32.5), (19.5, 8, 60), width=60, height=40)
    assert eyes.render_eye(d, away, palette=textures.Palette()).build_fraction == 0


def test_silhouette_is_three_tone():
    d = site_with_hut()
    cam = eyes.Camera((19.5, 14, 45), (19.5, 8, 18), width=80, height=50)
    img = np.asarray(eyes.render_eye(d, cam, palette=textures.Palette(), silhouette=True).image)
    tones = {tuple(p) for p in img.reshape(-1, 3)}
    assert tones <= {(22, 22, 22), (128, 128, 128), (228, 232, 238)}
    assert (22, 22, 22) in tones


def test_contact_sheet_finds_door_and_views():
    d = site_with_hut()
    png, info = eyes.contact_sheet(d, palette=textures.Palette(), tile=(160, 100))
    img = Image.open(io.BytesIO(png))
    assert img.width > 400
    assert info["doors"] and info["doors"][0]["outside"] == (0, 0, 1)
    assert len(info["views"]) == 6  # no iso given: drone view
    json.dumps(info, default=str)


def test_contact_sheet_without_door_falls_back():
    d = site_with_hut(door=False)
    png, info = eyes.contact_sheet(d, palette=textures.Palette(), tile=(120, 80), direction="n")
    assert info["approach_from"] == "n" and "note" in info


def _png(rgb):
    buf = io.BytesIO()
    Image.new("RGBA", (16, 16), rgb + (255,)).save(buf, format="PNG")
    return buf.getvalue()


def test_texture_colours_from_jar(tmp_path):
    jar = tmp_path / "26.3.jar"
    with zipfile.ZipFile(jar, "w") as zf:
        zf.writestr("assets/minecraft/textures/block/oak_planks.png", _png((160, 130, 80)))
        zf.writestr("assets/minecraft/textures/block/oak_log.png", _png((100, 80, 50)))
        zf.writestr("assets/minecraft/textures/block/oak_log_top.png", _png((170, 140, 90)))
        zf.writestr("assets/minecraft/textures/block/short_grass.png", _png((200, 200, 200)))
        zf.writestr("assets/minecraft/textures/block/dirt.png", _png((130, 90, 60)))
        zf.writestr("assets/minecraft/textures/block/grass_block_top.png", _png((150, 150, 150)))
    pal = textures.Palette(textures.read_jar(jar), str(jar))
    assert pal.faces("oak_stairs[facing=north]") == ((160, 130, 80), (160, 130, 80))
    assert pal.faces("oak_log[axis=y]") == ((170, 140, 90), (100, 80, 50))
    top, side = pal.faces("grass_block")
    assert top[1] > top[2] and side == (130, 90, 60)  # tinted green top, dirt side
    assert pal.faces("short_grass")[0][1] > pal.faces("short_grass")[0][2]
    # cache round trip, jar found through the env var
    import os
    os.environ["LLMATICA_CLIENT_JAR"] = str(jar)
    try:
        p1 = textures.load(tmp_path / "out")
        assert p1.source == str(jar) and (tmp_path / "out" / textures.CACHE_NAME).is_file()
        p2 = textures.load(tmp_path / "out")
        assert p2.textures == p1.textures
    finally:
        del os.environ["LLMATICA_CLIENT_JAR"]


def test_find_jar_in_curseforge_layout(tmp_path, monkeypatch):
    monkeypatch.delenv("LLMATICA_CLIENT_JAR", raising=False)
    monkeypatch.delenv("CLAUDEMATICA_CLIENT_JAR", raising=False)
    inst = tmp_path / "minecraft" / "Instances" / "FO" / "schematics"
    inst.mkdir(parents=True)
    for v in ("26.2", "26.3", "fabric-loader-0.20.1-26.3"):
        (tmp_path / "minecraft" / "Install" / "versions" / v).mkdir(parents=True)
        (tmp_path / "minecraft" / "Install" / "versions" / v / f"{v}.jar").write_bytes(b"x")
    jar = textures.find_client_jar(inst, "26.3")
    assert jar is not None and jar.name == "26.3.jar"


# ------------------------------------------------------------------ lint

def rules(d):
    return lint.lint(d)["by_rule"]


def test_clean_hut_has_no_issues():
    taste_level = ("style", "finish", "architecture")  # soft checks; the hut has no floor
    broken = [c for c in lint.CHECKS if c not in taste_level]
    assert lint.lint(site_with_hut(), broken)["by_rule"] == {}


def test_plain_stone_brick_hut_is_flagged_as_plain():
    assert {"flat_wall", "few_planes"} <= set(lint.lint(site_with_hut(), ["style"])["by_rule"])


def test_lint_floating_and_gravity():
    d = site_with_hut()
    d.set(30, 12, 30, "stone")
    d.set(5, 7, 5, "sand")
    d.set(5, 6, 5, "stone")
    d.set(6, 7, 6, "gravel")  # on air
    r = rules(d)
    assert r.get("floating") == 1 and r.get("unsupported_gravity") == 1


def test_lint_stairs_to_nowhere_but_not_roofs():
    d = site_with_hut()
    d.set(30, 6, 30, "oak_stairs[facing=north,half=bottom]")
    d.set(30, 7, 29, "stone")
    d.set(30, 8, 29, "stone")  # wall where the top step should land
    r = rules(d)
    assert r.get("stairs_to_nowhere") == 1


def test_lint_door_without_landing():
    d = site_with_hut()
    d.fill(Box(17, 5, 22, 21, 5, 26), "air")  # dig the ground away in front of the door
    d.fill(Box(17, 4, 22, 21, 4, 26), "air")
    assert rules(d).get("door_no_landing") == 1


def test_lint_trapdoor_and_window_and_dark():
    d = site_with_hut()
    d.set(16, 6, 14, "spruce_trapdoor[facing=north,half=top,open=false]")
    assert rules(d).get("trapdoor_at_foot_level") == 1
    d2 = site_with_hut()
    d2.fill(Box(10, 6, 10, 30, 9, 14), "dirt")  # bury the north side in a hill
    d2.terrain[10:31, 6:10, 10:15] = d2.data[10:31, 6:10, 10:15]
    d2.set(19, 7, 15, "glass_pane")
    assert rules(d2).get("window_into_ground") == 1
    d3 = site_with_hut()
    d3.set(19, 6, 18, "air")  # remove the only light
    assert rules(d3).get("dark_spawnable") == 1


# ------------------------------------------------------------------ stairs, slabs, doors as real shapes

def _flat(block=None, at=(5, 3, 5)):
    d = Design.empty("t", 11, 8, 11)
    d.fill(Box(0, 0, 0, 10, 2, 10), "stone")
    d.mark_as_terrain()
    if block:
        d.set(*at, block)
    return d


def _ray(d, o, direction):
    """First-hit distance of one ray (inf on a miss)."""
    sc = eyes._Scene(d, textures.Palette())
    _, _, t, build, _, norm = eyes._march(sc, np.array(o, float), np.array([direction], float))
    return float(t[0]), bool(build[0]), tuple(int(v) for v in norm[0])


def test_bottom_slab_is_half_height():
    d = _flat("oak_slab[type=bottom]")
    t, build, _ = _ray(d, (5.5, 3.25, 9.5), (0, 0, -1))  # low ray from the south hits its side
    assert build and abs(t - 3.5) < 1e-3
    t, build, _ = _ray(d, (5.5, 3.75, 9.5), (0, 0, -1))  # over the top: misses
    assert not build
    t, build, norm = _ray(d, (5.5, 7.0, 5.5), (0, -1, 0))  # from above: lands on y=3.5
    assert build and abs(t - 3.5) < 1e-3 and norm == (0, 1, 0)
    top = _flat("oak_slab[type=top]")
    assert not _ray(top, (5.5, 3.25, 9.5), (0, 0, -1))[1]
    assert _ray(top, (5.5, 3.75, 9.5), (0, 0, -1))[1]


def test_stairs_are_stepped():
    d = _flat("oak_stairs[facing=north,half=bottom,shape=straight]")
    # upper half: the high back is on the north side, so a ray from the south travels half a block further
    t, build, norm = _ray(d, (5.5, 3.75, 9.5), (0, 0, -1))
    assert build and abs(t - 4.0) < 1e-3 and norm == (0, 0, 1)
    t, build, _ = _ray(d, (5.5, 3.75, 1.5), (0, 0, 1))  # from the north: hits the back face at z=5
    assert build and abs(t - 3.5) < 1e-3
    t, build, norm = _ray(d, (5.5, 7.0, 5.75), (0, -1, 0))  # from above on the front: the tread at y=3.5
    assert build and abs(t - 3.5) < 1e-3 and norm == (0, 1, 0)
    upside = _flat("oak_stairs[facing=north,half=top,shape=straight]")
    assert abs(_ray(upside, (5.5, 3.25, 9.5), (0, 0, -1))[0] - 4.0) < 1e-3


def test_stair_corners():
    outer = _flat("oak_stairs[facing=north,half=bottom,shape=outer_left]")  # high quarter: north-west
    assert _ray(outer, (5.25, 3.75, 9.5), (0, 0, -1))[1]
    assert not _ray(outer, (5.75, 3.75, 9.5), (0, 0, -1))[1]
    inner = _flat("oak_stairs[facing=north,half=bottom,shape=inner_left]")  # all but the south-east quarter
    t, _, _ = _ray(inner, (5.25, 3.75, 9.5), (0, 0, -1))
    assert abs(t - 3.5) < 1e-3  # west half is high all the way through
    t, _, _ = _ray(inner, (5.75, 3.75, 9.5), (0, 0, -1))
    assert abs(t - 4.0) < 1e-3


def test_doors_and_trapdoors_are_thin_panels():
    d = _flat("oak_door[facing=north,half=lower,hinge=left,open=false]")
    t, build, _ = _ray(d, (5.5, 3.5, 9.5), (0, 0, -1))
    assert build and abs(t - 3.5) < 1e-3  # panel is on the south edge of the cell (z 13/16..1)
    t, build, _ = _ray(d, (5.5, 3.5, 1.5), (0, 0, 1))  # from the north: passes 13/16 of the cell first
    assert build and abs(t - (5 + 13 / 16 - 1.5)) < 1e-3
    side = _ray(d, (0.5, 3.5, 5.3), (1, 0, 0))  # along the wall line, beside the panel: passes through
    assert not side[1]
    td = _flat("spruce_trapdoor[facing=north,half=top,open=false]")
    assert not _ray(td, (5.5, 3.5, 9.5), (0, 0, -1))[1]
    assert _ray(td, (5.5, 3.9, 9.5), (0, 0, -1))[1]


def test_slab_top_is_not_self_shadowed():
    d = _flat("oak_slab[type=bottom]")
    sc = eyes._Scene(d, textures.Palette())
    blocked = eyes._march(sc, np.array([[5.5, 3.501, 5.5]]), eyes.SUN[None].astype(float), any_opaque=True)
    assert not blocked[0]
    # the tread of a stair facing north is shaded by its own high back when the sun is behind it
    st = _flat("oak_stairs[facing=north,half=bottom,shape=straight]")
    sc = eyes._Scene(st, textures.Palette())
    towards_back = np.array([[0.0, 0.3, -1.0]]) / np.linalg.norm([0.0, 0.3, -1.0])
    assert eyes._march(sc, np.array([[5.5, 3.501, 5.9]]), towards_back, any_opaque=True)[0]


def _stair_pyramid_hut():
    """Walls with a stepped stair-pyramid roof: each ring one in and one up, touching the ring below only
    along an edge (the usual way players build these)."""
    d = Design.empty("site", 30, 20, 30)
    d.fill(Box(0, 0, 0, 29, 4, 29), "dirt")
    d.mark_as_terrain()
    d.fill(Box(10, 5, 10, 18, 9, 18), "oak_planks")  # walls up to the eave course
    d.fill(Box(11, 5, 11, 17, 9, 17), "air")
    for ring, y in enumerate(range(9, 14)):
        lo, hi = 9 + ring, 19 - ring
        for x in range(lo, hi + 1):
            for z in range(lo, hi + 1):
                if lo < x < hi and lo < z < hi:
                    continue
                facing = "south" if z == lo else "north" if z == hi else "east" if x == lo else "west"
                corner = (x in (lo, hi)) and (z in (lo, hi))
                if corner:
                    facing = {(lo, lo): "south", (hi, lo): "west", (hi, hi): "north", (lo, hi): "east"}[(x, z)]
                shape = "outer_left" if corner else "straight"
                d.set(x, y, z, f"oak_stairs[facing={facing},half=bottom,shape={shape}]")
    d.set(14, 14, 14, "oak_slab[type=bottom]")
    d.set(14, 5, 14, "lantern[hanging=false]")
    return d


def test_lint_stair_pyramid_roof_is_not_floating_or_stairs_to_nowhere():
    r = rules(_stair_pyramid_hut())
    assert "floating" not in r, r
    assert "stairs_to_nowhere" not in r, r


def test_lint_half_pitch_roof_into_a_hill_is_not_stairs_to_nowhere():
    d = Design.empty("hut", 12, 12, 16)
    d.fill(Box(1, 0, 2, 10, 4, 13), "oak_planks", "hollow")
    for k in range(6):  # stair, slab, stair, slab ...: 0.5 up per row, ridge along x
        y = 5 + (k + 1) // 2
        for z, face in ((1 + k, "south"), (14 - k, "north")):
            blk = f"dark_oak_stairs[facing={face},half=bottom]" if k % 2 == 0 else "dark_oak_slab[type=bottom]"
            d.fill(Box(0, y, z, 11, y, z), blk)
    d.fill(Box(0, 5, 15, 11, 7, 15), "stone")  # the hill the back slope runs into
    d.fill(Box(0, 7, 13, 3, 7, 14), "stone")
    assert "stairs_to_nowhere" not in rules(d), rules(d)


def test_lint_still_finds_a_really_floating_stair():
    d = _stair_pyramid_hut()
    d.set(25, 15, 25, "oak_stairs[facing=north,half=bottom,shape=straight]")
    assert rules(d).get("floating") == 1


def test_contact_sheet_small_build_is_not_called_hidden_and_door_side_wins():
    d = site_with_hut()
    _, info = eyes.contact_sheet(d, palette=textures.Palette(), tile=(120, 80))
    assert not any("hidden" in w for w in info.get("warnings", [])), info.get("warnings")
    assert info["approach_from"] == "s"  # the door faces south
    assert info["visibility_by_direction"]["s"] > 0.5  # share of the build not hidden by terrain


def test_contact_sheet_overview_is_rendered_with_shapes():
    d = site_with_hut()
    _, info = eyes.contact_sheet(d, palette=textures.Palette(), tile=(120, 80))
    assert info["views"][-1]["view"].startswith("6 Overview")


def test_eye_render_reports_camera_inside_a_block():
    d = site_with_hut()
    cam = eyes.Camera((19.5, 3.5, 19.5), (19.5, 3.5, 30), width=40, height=30)
    assert eyes.render_eye(d, cam, palette=textures.Palette()).camera_inside == "minecraft:dirt"
    cam = eyes.Camera((19.5, 7.62, 32.5), (19.5, 8, 18), width=40, height=30)
    assert eyes.render_eye(d, cam, palette=textures.Palette()).camera_inside is None


def test_grass_side_is_tinted_when_the_overlay_exists(tmp_path):
    def png(rgba):
        buf = io.BytesIO()
        Image.new("RGBA", (16, 16), rgba).save(buf, format="PNG")
        return buf.getvalue()
    jar = tmp_path / "26.3.jar"
    with zipfile.ZipFile(jar, "w") as zf:
        zf.writestr("assets/minecraft/textures/block/dirt.png", png((130, 90, 60, 255)))
        zf.writestr("assets/minecraft/textures/block/grass_block_top.png", png((150, 150, 150, 255)))
        zf.writestr("assets/minecraft/textures/block/grass_block_side.png", png((130, 90, 60, 255)))
        zf.writestr("assets/minecraft/textures/block/grass_block_side_overlay.png", png((150, 150, 150, 128)))
        zf.writestr("assets/minecraft/textures/block/snow.png", png((250, 250, 250, 255)))
        zf.writestr("assets/minecraft/textures/block/cut_copper.png", png((190, 100, 80, 255)))
    pal = textures.Palette(textures.read_jar(jar), str(jar))
    side = pal.faces("minecraft:grass_block[snowy=false]")[1]
    assert side[1] > 90 and side != (130, 90, 60)  # greener than bare dirt
    assert pal.faces("minecraft:grass_block[snowy=true]")[0] == (250, 250, 250)
    assert pal.faces("minecraft:waxed_cut_copper_stairs[facing=north]")[0] == (190, 100, 80)
    assert pal.faces("redstone_wire") is not None  # bare names do not crash the fallback


def test_old_colour_cache_is_reread(tmp_path, monkeypatch):
    jar = tmp_path / "26.3.jar"
    with zipfile.ZipFile(jar, "w") as zf:
        zf.writestr("assets/minecraft/textures/block/dirt.png", _png((130, 90, 60)))
    out = tmp_path / "out"
    out.mkdir()
    (out / textures.CACHE_NAME).write_text(json.dumps({"source": "old", "textures": {"dirt": [1, 2, 3]}}))
    monkeypatch.setenv("LLMATICA_CLIENT_JAR", str(jar))
    assert textures.load(out).faces("minecraft:dirt")[0] == (130, 90, 60)


def test_lint_steps_climbing_away_from_a_blank_wall():
    d = site_with_hut()
    # two steps climbing north away from the hut's north wall (z=15), which has no door
    d.set(19, 6, 14, "oak_stairs[facing=north,half=bottom,shape=straight]")
    d.set(19, 7, 13, "oak_stairs[facing=north,half=bottom,shape=straight]")
    d.set(19, 6, 13, "dirt")
    d.fill(Box(18, 6, 10, 20, 7, 12), "dirt")  # the top step lands on a bank
    issues = [i for i in lint.lint(d)["issues"] if i["rule"] == "stairs_to_nowhere"]
    assert [i["local"] for i in issues] == [[19, 6, 14]]


def test_lint_sill_at_ground_level_under_a_low_window():
    """The user's "unusable" trapdoor on the first test hut: a sill under a window, but the window is so low
    that the sill sits on the ground where you walk."""
    d = site_with_hut()
    d.set(15, 7, 18, "glass_pane")  # west wall, window only one above the ground (like the test hut)
    d.set(14, 6, 18, "spruce_trapdoor[facing=west,half=top,open=false]")  # sill outside, on the grass
    issues = [i for i in lint.lint(d)["issues"] if i["rule"] == "trapdoor_at_foot_level"]
    assert [i["local"] for i in issues] == [[14, 6, 18]]
    assert "window" in issues[0]["message"]


def test_lint_real_sill_under_a_raised_window_is_fine():
    d = site_with_hut()
    d.set(15, 8, 18, "glass_pane")  # window two above the floor
    d.set(14, 7, 18, "spruce_trapdoor[facing=west,half=top,open=false]")  # sill hangs over air
    assert "trapdoor_at_foot_level" not in rules(d)


def test_door_outside_is_the_walkable_side_when_eaves_cover_both_sides():
    d = site_with_hut(door=False)  # gable eaves overhang 1, so the doorstep is roofed like the room
    d.set(19, 6, 15, "oak_door[facing=south,half=lower,hinge=left,open=false]")  # north wall
    d.set(19, 7, 15, "oak_door[facing=south,half=upper,hinge=left,open=false]")
    _, info = eyes.contact_sheet(d, palette=textures.Palette(), tile=(80, 50))
    assert info["doors"][0]["outside"] == (0, 0, -1)
