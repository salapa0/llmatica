import numpy as np
import pytest

from llmatica import variation
from llmatica.design import Box, Design


def wall(n=40, h=20, block="stone_bricks"):
    d = Design.empty("t", n, h, n)
    d.fill(Box(0, 0, 0, n - 1, h - 1, n - 1), block)
    return d


def share(d, block):
    c = d.counts()
    return c.get(block, 0) / sum(c.values())


@pytest.mark.parametrize("mode", ["random", "noise"])
def test_proportions_match_weights(mode):
    d = wall()
    r = variation.mix(d, None, ["stone_bricks"], {"stone_bricks": 2, "mossy_stone_bricks": 1,
                                                   "cracked_stone_bricks": 1}, seed=3, mode=mode)
    assert r["matched"] == 40 * 20 * 40
    assert share(d, "minecraft:stone_bricks") == pytest.approx(0.5, abs=0.02)
    assert share(d, "minecraft:mossy_stone_bricks") == pytest.approx(0.25, abs=0.02)
    assert r["kept"] + r["changed"] == r["selected"]


def test_noise_is_clustered_vs_random():
    def same_neighbour_frac(mode):
        d = wall(32, 1)
        variation.mix(d, None, ["stone_bricks"], {"stone_bricks": 1, "andesite": 1}, seed=1, mode=mode,
                      scale=6)
        a = d.data[:, 0, :]
        return np.mean(a[1:, :] == a[:-1, :])
    assert same_neighbour_frac("noise") > same_neighbour_frac("random") + 0.2


@pytest.mark.parametrize("mode", ["random", "noise", "gradient", "edge"])
def test_deterministic_per_seed(mode):
    runs = []
    for seed in (5, 5, 6):
        d = wall(20, 10)
        variation.mix(d, None, "stone_bricks", {"stone_bricks": 1, "mossy_stone_bricks": 1}, seed=seed, mode=mode)
        runs.append(d.data.copy())
    assert np.array_equal(runs[0], runs[1])
    assert not np.array_equal(runs[0], runs[2])


def test_keep_states_carries_props_and_skips_shape_change():
    d = Design.empty("t", 10, 1, 1)
    for x in range(5):
        d.set(x, 0, 0, "stone_brick_stairs[facing=east,half=top]")
    for x in range(5, 10):
        d.set(x, 0, 0, "stone_brick_slab[type=bottom]")
    r = variation.mix(d, None, ["stone_brick_stairs", "stone_brick_slab"], {"mossy_stone_brick_stairs": 1})
    assert r["changed"] == 5 and r["skipped"] == 5
    assert d.get(0, 0, 0) == "minecraft:mossy_stone_brick_stairs[facing=east,half=top]"
    assert d.get(7, 0, 0) == "minecraft:stone_brick_slab[type=bottom]"
    # full block palette onto stairs -> skipped, never placed
    r = variation.mix(d, None, "mossy_stone_brick_stairs", {"mossy_stone_bricks": 1})
    assert r["skipped"] == 5 and r["changed"] == 0
    # "always" carries anyway; False places literally
    d.set(0, 0, 0, "oak_log[axis=x]")
    variation.mix(d, Box(0, 0, 0, 0, 0, 0), "oak_log", {"oak_wood": 1}, keep_states="always")
    assert d.get(0, 0, 0) == "minecraft:oak_wood[axis=x]"
    variation.mix(d, Box(0, 0, 0, 0, 0, 0), "oak_wood", {"stone": 1}, keep_states=False)
    assert d.get(0, 0, 0) == "minecraft:stone"


def test_explicit_palette_state_is_exact():
    d = Design.empty("t", 1, 1, 1)
    d.set(0, 0, 0, "oak_stairs[facing=east,half=top]")
    variation.mix(d, None, "oak_stairs", {"spruce_stairs[facing=west,half=bottom]": 1})
    assert d.get(0, 0, 0) == "minecraft:spruce_stairs[facing=west,half=bottom]"


def test_faces_only_and_sides():
    d = wall(6, 6)
    r = variation.mix(d, None, "stone_bricks", {"andesite": 1}, faces_only=True)
    assert r["changed"] == 6 ** 3 - 4 ** 3
    assert d.get(2, 2, 2) == "minecraft:stone_bricks"
    d = wall(6, 6)
    r = variation.mix(d, None, "stone_bricks", {"andesite": 1}, sides=["up"])
    assert r["changed"] == 36
    assert all(d.get(x, 5, z) == "minecraft:andesite" for x in range(6) for z in range(6))
    assert d.get(0, 4, 0) == "minecraft:stone_bricks"


def test_gradient_monotonic():
    d = wall(30, 10)
    variation.mix(d, None, "stone_bricks", {"mossy_stone_bricks": 1, "stone_bricks": 1}, mode="gradient", seed=2)
    moss = [np.mean(d.data[:, y, :] == d.index_of("mossy_stone_bricks")) for y in range(10)]
    assert moss[0] > 0.9 and moss[-1] < 0.1
    assert all(a >= b - 0.05 for a, b in zip(moss, moss[1:]))


def test_edge_favours_corners():
    d = wall(12, 12)
    variation.mix(d, None, "stone_bricks", {"stone_bricks": 1, "cobblestone": 1}, mode="edge", seed=4)
    cob = d.index_of("cobblestone")
    assert d.data[5, 5, 5] != cob  # interior: zero air faces -> first entry
    corners = [d.data[x, y, z] == cob for x in (0, 11) for y in (0, 11) for z in (0, 11)]
    assert all(corners)


def test_materials_and_chance_and_dry_run():
    d = wall(20, 5)
    d.materials = {"wall": "stone_bricks", "moss": "mossy_stone_bricks"}
    before = d.data.copy()
    stats = variation.preview_mix_stats(d, None, "@wall", {"@moss": 1}, chance=0.3, seed=1)
    assert np.array_equal(before, d.data)
    assert stats["selected"] / stats["matched"] == pytest.approx(0.3, abs=0.03)
    r = variation.mix(d, None, "@wall", {"@moss": 1}, chance=0.3, seed=1)
    assert r["changed"] == stats["changed"]


def test_weather_rules_near_ground_and_block():
    d = wall(20, 12)
    r = variation.weather(d, None, [
        {"targets": "stone_bricks", "palette": {"mossy_stone_bricks": 1}, "near": "ground", "falloff": 3},
        {"targets": "stone_bricks", "palette": {"cracked_stone_bricks": 1}, "chance": 0.1, "mode": "noise"},
    ], seed=9)
    moss = d.index_of("mossy_stone_bricks")
    assert np.all(d.data[:, 0, :] == moss)
    assert not np.any(d.data[:, 3:, :] == moss)
    assert r["rules"][1]["changed"] > 0 and r["changed"] == sum(x["changed"] for x in r["rules"])
    # near an arbitrary block
    d = wall(10, 1)
    d.set(0, 0, 0, "water")
    variation.weather(d, None, [{"targets": "stone_bricks", "palette": {"mud_bricks": 1}, "near": "water",
                                 "falloff": 2}])
    assert d.get(1, 0, 0) == "minecraft:mud_bricks" and d.get(5, 0, 5) == "minecraft:stone_bricks"
    with pytest.raises(ValueError, match="unknown key"):
        variation.weather(d, None, [{"targets": "x", "palette": {"y": 1}, "style": "old"}])


def test_scatter_vines_and_others():
    d = Design.empty("t", 5, 5, 5)
    d.fill(Box(2, 0, 2, 2, 4, 2), "stone")
    r = variation.scatter(d, None, "vine", "stone", 1.0, side="north")
    assert r["placed"] == 5 and r["block"] == "minecraft:vine[south=true]"
    assert d.get(2, 3, 1) == "minecraft:vine[south=true]"
    r = variation.scatter(d, None, "lantern", "stone", 1.0, side="down")
    assert r["placed"] == 0  # pillar sits on y=0, nothing below
    r = variation.scatter(d, None, "moss_carpet", "stone", 1.0, side="up")
    assert r["placed"] == 0  # top is at the design edge
    d2 = Design.empty("t", 3, 3, 3)
    d2.set(1, 2, 1, "oak_planks")
    assert variation.scatter(d2, None, "lantern", "oak_planks", 1.0, side="down")["block"] == \
        "minecraft:lantern[hanging=true]"
    assert variation.scatter(d2, None, "stone_button", "oak_planks", 1.0, side="east")["block"] == \
        "minecraft:stone_button[face=wall,facing=east]"
    assert variation.scatter(d2, None, "vine[west=true]", "oak_planks", 1.0, side="west")["block"] == \
        "minecraft:vine[west=true]"


def test_scatter_chance_deterministic():
    def run(seed):
        d = Design.empty("t", 30, 2, 30)
        d.fill(Box(0, 0, 0, 29, 0, 29), "grass_block")
        r = variation.scatter(d, None, "moss_carpet", "grass_block", 0.25, seed=seed)
        return r["placed"], d.data.copy()
    a, b, c = run(1), run(1), run(2)
    assert a[0] == pytest.approx(225, abs=40)
    assert np.array_equal(a[1], b[1]) and not np.array_equal(a[1], c[1])
