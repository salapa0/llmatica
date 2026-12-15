"""Real block colours, read once from the user's Minecraft client jar (read-only) and cached.

The jar is only ever opened for reading. Colours are the mean of each texture's visible pixels, with the
plains biome tint applied to grass, leaves, vines and water. Falls back to blocks.colour() when no jar is
found or a block has no matching texture.
"""

from __future__ import annotations

import io
import json
import os
import re
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from . import blocks, env

CACHE_NAME = ".llmatica_colours.json"
CACHE_FORMAT = 2  # bump when what read_jar computes changes, so old caches are re-read
_TEX = "assets/minecraft/textures/block/"

# Plains-ish biome tints (vanilla colormap values).
GRASS_TINT = (145, 189, 89)
FOLIAGE_TINT = (119, 171, 47)
DRY_FOLIAGE_TINT = (163, 117, 70)
WATER_TINT = (63, 118, 228)
_TINTED = {
    "grass_block_top": GRASS_TINT, "short_grass": GRASS_TINT, "tall_grass_top": GRASS_TINT,
    "tall_grass_bottom": GRASS_TINT, "fern": GRASS_TINT, "large_fern_top": GRASS_TINT,
    "large_fern_bottom": GRASS_TINT, "sugar_cane": GRASS_TINT, "bush": GRASS_TINT,
    "oak_leaves": FOLIAGE_TINT, "jungle_leaves": FOLIAGE_TINT, "acacia_leaves": FOLIAGE_TINT,
    "dark_oak_leaves": FOLIAGE_TINT, "mangrove_leaves": (146, 194, 72), "vine": FOLIAGE_TINT,
    "spruce_leaves": (97, 153, 97), "birch_leaves": (128, 167, 85), "lily_pad": (32, 128, 48),
    "water_still": WATER_TINT, "water_flow": WATER_TINT, "leaf_litter": DRY_FOLIAGE_TINT,
    "grass_block_side_overlay": GRASS_TINT, "attached_melon_stem": FOLIAGE_TINT,
}

# Block name -> texture name for blocks whose texture is named after another block.
_ALIASES = {
    "water": "water_still", "lava": "lava_still", "grass_block": "grass_block_top", "tall_grass": "tall_grass_top",
    "large_fern": "large_fern_top", "dirt_path": "dirt_path_top", "farmland": "farmland",
    "snow_block": "snow", "smooth_stone_slab": "smooth_stone", "quartz_block": "quartz_block_side",
    "smooth_quartz": "quartz_block_bottom", "smooth_sandstone": "sandstone_top",
    "smooth_red_sandstone": "red_sandstone_top", "petrified_oak": "oak_planks",
    "bamboo": "bamboo_stalk", "moss_carpet": "moss_block", "pale_moss_carpet": "pale_moss_block",
    "redstone_wire": "redstone_block", "water_cauldron": "cauldron", "lava_cauldron": "cauldron",
    "powder_snow_cauldron": "cauldron", "chest": "oak_planks", "trapped_chest": "oak_planks",
    "ender_chest": "obsidian", "bubble_column": "water_still", "cave_air": "air", "void_air": "air",
}

_SHAPE_SUFFIXES = ("_stairs", "_slab", "_wall", "_fence_gate", "_fence", "_pressure_plate", "_button")


class Palette:
    """name -> (top rgb, side rgb). Empty when no jar is known."""

    def __init__(self, textures: dict[str, tuple[int, int, int]] | None = None, source: str | None = None):
        self.textures = textures or {}
        self.source = source
        self._memo: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {}

    def __bool__(self) -> bool:
        return bool(self.textures)

    def _tex(self, *names: str) -> tuple[int, int, int] | None:
        for n in names:
            if n in self.textures:
                return self.textures[n]
        return None

    def faces(self, block: str) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        """(top colour, side colour) for a block string."""
        bid = blocks.base_id(block)
        key = bid + ("#snowy" if "snowy=true" in block else "")
        if key in self._memo:
            return self._memo[key]
        name = bid.split(":")[-1]
        res = self._lookup(name)
        if res is not None and name in ("grass_block", "podzol", "mycelium") and "snowy=true" in block:
            snow = self._tex("snow")
            if snow:
                res = (snow, self._tex("grass_block_snow") or res[1])
        if res is None:
            c = blocks.colour(block)
            res = (c, c)
        self._memo[key] = res
        return res

    def _lookup(self, name: str):
        if not self.textures:
            return None
        if name.startswith("waxed_"):
            name = name[6:]
        name = _ALIASES.get(name, name)
        for sign in ("_wall_hanging_sign", "_hanging_sign", "_wall_sign", "_sign"):
            if name.endswith(sign):  # signs have no block texture: use their wood's planks
                name = name[: -len(sign)] + "_planks"
                break
        cands = [name]
        for suf in _SHAPE_SUFFIXES:
            if name.endswith(suf):
                base = name[: -len(suf)]
                cands += [base, base + "s", base + "_planks", base + "_block", base.replace("brick", "bricks"),
                          base.replace("tile", "tiles")]
                break
        if name.endswith("_wood") or name.endswith("_hyphae"):
            cands.append(name.rsplit("_", 1)[0] + ("_log" if name.endswith("_wood") else "_stem"))
        if name.endswith("_carpet"):
            cands.append(name[:-7] + "_wool")
        if name.startswith("potted_"):
            cands.append(name[7:])
        if name.endswith("_wall_torch"):
            cands.append(name.replace("_wall_torch", "_torch"))
        if name == "wall_torch":
            cands.append("torch")
        for c in cands:
            side = self._tex(c + "_side", c, c + "_front", c + "_bottom", c + "_top")
            if side is None:
                continue
            top = self._tex(c + "_top", c, c + "_end") or side
            if c == "grass_block_top":
                side = self._tex("grass_block_side_tinted", "dirt") or side
            return top, side
        return None


def _mean_colour(png: bytes, tint: tuple[int, int, int] | None) -> tuple[int, int, int] | None:
    im = Image.open(io.BytesIO(png)).convert("RGBA")
    w, h = im.size
    if h > w:  # animated strip: first frame
        im = im.crop((0, 0, w, w))
    a = np.asarray(im, dtype=np.float32)
    vis = a[..., 3] > 16
    if not vis.any():
        return None
    rgb = a[..., :3][vis].mean(axis=0)
    if tint is not None:
        rgb = rgb / 255.0 * np.array(tint, dtype=np.float32)
    return tuple(int(round(v)) for v in rgb)  # type: ignore[return-value]


def read_jar(jar: Path) -> dict[str, tuple[int, int, int]]:
    """Mean colour of every block texture in a client jar. Opens the jar read-only."""
    out: dict[str, tuple[int, int, int]] = {}
    with zipfile.ZipFile(jar, "r") as zf:
        for info in zf.infolist():
            n = info.filename
            if not (n.startswith(_TEX) and n.endswith(".png")) or "/" in n[len(_TEX):]:
                continue
            key = n[len(_TEX):-4]
            col = _mean_colour(zf.read(info), _TINTED.get(key))
            if col is not None:
                out[key] = col
        side = _grass_side(zf)
        if side is not None:
            out["grass_block_side_tinted"] = side
    return out


def _grass_side(zf: zipfile.ZipFile) -> tuple[int, int, int] | None:
    """Grass block side as the game draws it: dirt side with the tinted grass overlay on top."""
    try:
        base = Image.open(io.BytesIO(zf.read(_TEX + "grass_block_side.png"))).convert("RGBA")
        over = Image.open(io.BytesIO(zf.read(_TEX + "grass_block_side_overlay.png"))).convert("RGBA")
    except KeyError:
        return None
    b = np.asarray(base, np.float32)[..., :3]
    o = np.asarray(over.resize(base.size), np.float32)
    a = (o[..., 3:] / 255.0)
    tinted = o[..., :3] / 255.0 * np.array(GRASS_TINT, np.float32)
    rgb = (b * (1 - a) + tinted * a).reshape(-1, 3).mean(axis=0)
    return tuple(int(round(v)) for v in rgb)  # type: ignore[return-value]


def _version_key(p: Path) -> tuple:
    return tuple(int(x) if x.isdigit() else 0 for x in re.split(r"[.\-]", p.parent.name))


def find_client_jar(schematics_dir: Path | None = None, mc_version: str | None = None) -> Path | None:
    """LLMATICA_CLIENT_JAR, else a vanilla jar next to a CurseForge instance, else the official launcher."""
    given = env.get("CLIENT_JAR")
    if given and Path(given).is_file():
        return Path(given)
    roots: list[Path] = []
    if schematics_dir is not None:
        inst = Path(schematics_dir).parent  # .../Instances/<name>/schematics -> instance
        roots.append(inst.parent.parent / "Install" / "versions")  # CurseForge: minecraft/Install/versions
    appdata = os.environ.get("APPDATA")
    if appdata:
        roots.append(Path(appdata) / ".minecraft" / "versions")
    roots.append(Path.home() / ".minecraft" / "versions")
    roots.append(Path.home() / "Library" / "Application Support" / "minecraft" / "versions")
    for root in roots:
        if not root.is_dir():
            continue
        jars = [j for j in root.glob("*/*.jar") if j.stem == j.parent.name and "fabric" not in j.stem.lower()
                and "forge" not in j.stem.lower()]
        if mc_version:
            exact = [j for j in jars if j.stem == mc_version]
            if exact:
                return exact[0]
        if jars:
            return sorted(jars, key=_version_key)[-1]
    return None


def load(cache_dir: Path | None, schematics_dir: Path | None = None, mc_version: str | None = "26.3",
         refresh: bool = False) -> Palette:
    """Load cached colours, or read them from the client jar and cache them. Never raises on a missing jar."""
    cache = Path(cache_dir) / CACHE_NAME if cache_dir else None
    if cache and cache.is_file() and not refresh:
        try:
            raw = json.loads(cache.read_text())
            if raw.get("format") == CACHE_FORMAT:
                return Palette({k: tuple(v) for k, v in raw["textures"].items()}, raw.get("source"))
        except (ValueError, KeyError):
            pass
    jar = find_client_jar(schematics_dir, mc_version)
    if jar is None:
        return Palette()
    tex = read_jar(jar)
    if cache:
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps({"format": CACHE_FORMAT, "source": str(jar), "textures": tex}))
        except OSError:
            pass
    return Palette(tex, str(jar))


current = Palette()
