import numpy as np

from llmatica import litematic_io, render, terrain
from llmatica.design import Box, Design
from llmatica.versions import VersionStamps


def hill_site() -> Design:
    """20x16x20 site: stone up to a slope (y 3..8 rising east), grass on top, a pond, one tree."""
    d = Design.empty("site", 20, 16, 20)
    for x in range(20):
        top = 3 + x // 4
        d.fill(Box(x, 0, 0, x, top - 1, 19), "stone")
        d.fill(Box(x, top, 0, x, top, 19), "grass_block")
    d.fill(Box(0, 3, 0, 3, 3, 3), "water")
    d.fill(Box(15, 8, 15, 15, 11, 15), "oak_log")
    d.fill(Box(14, 12, 14, 16, 12, 16), "oak_leaves")
    d.mark_as_terrain()
    return d


def test_heightmap_ignores_trees_and_reports_water():
    d = hill_site()
    hm, _ = terrain.heightmap(d)
    assert hm[15, 15] == 3 + 15 // 4  # grass under the tree, not the leaves
    a = terrain.analyze(d)
    assert a["water_or_lava_columns_pct"] > 0
    assert a["vegetation_columns_pct"] > 0
    assert "~" in a["heightmap_ascii"]
    assert a["clipped_columns"] == 0


def test_find_spot_prefers_flat_dry_ground():
    d = hill_site()
    best = terrain.find_spots(d, 4, 4, top_n=1)[0]
    # x 4..7 / 8..11 / 12..15 are flat steps; must avoid the pond in the corner
    assert best["cut_blocks"] + best["fill_blocks"] == 0
    assert not (best["x"] < 4 and best["z"] < 4)


def test_edits_are_tracked_against_terrain_and_export_modes(tmp_path):
    d = hill_site()
    spot = terrain.find_spots(d, 5, 5, top_n=1)[0]
    terrain.prepare_foundation(d, spot["x"], spot["z"], 5, 5, spot["floor_y"], "cobblestone")
    d.fill(Box(spot["x"], spot["floor_y"], spot["z"], spot["x"] + 4, spot["floor_y"] + 3, spot["z"] + 4),
           "oak_planks", "walls")
    b = d.build_summary()
    assert b["placed_blocks"] > 0
    assert "minecraft:oak_planks" in b["shopping_list"]
    view, offset, mode = litematic_io.export_view(d, "build", crop=True)
    assert mode == "build"
    assert view.size[0] <= 9 and offset[0] >= spot["x"] - 2
    assert set(view.counts()) <= set(b["materials_needed"])
    merged, _, m2 = litematic_io.export_view(d, "auto")
    assert m2 == "merged" and merged.counts()["minecraft:stone"] > 0
    p = litematic_io.save(view, tmp_path / "b.litematic", VersionStamps(5023, 7, 1, "modern", "t"))
    assert litematic_io.load(p).counts() == view.counts()


def test_prepare_foundation_digs_and_fills():
    d = hill_site()
    # footprint straddles a step (x 6..9 has tops 4 and 5): level at 6 -> fill under, dig above
    r = terrain.prepare_foundation(d, 6, 8, 4, 3, 6, "cobblestone", skirt=0)
    assert r["foundation_blocks"] > 0
    assert d.get(6, 5, 8) == "minecraft:cobblestone"
    assert d.get(9, 6, 8) == "minecraft:air"
    assert d.changed_mask().sum() > 0


def test_paste_and_ground_snap():
    d = hill_site()
    hut = Design.empty("hut", 3, 3, 3)
    hut.fill(Box(0, 0, 0, 2, 2, 2), "bricks", "hollow")
    g = terrain.ground_under(d, 8, 8, 3, 3)
    n = terrain.paste(d, hut, 8, g["floor_y"], 8)
    assert n == 26
    assert d.get(8, g["floor_y"], 8) == "minecraft:bricks"


def test_render_focus_crops_to_build():
    d = hill_site()
    d.set(10, 10, 10, "gold_block")
    full = render.render(d, "top", focus=False)
    focused = render.render(d, "top")
    assert len(focused) < len(full)
    assert np.any(d.changed_mask())
