"""Block-state strings, parsing and flat preview colours.

Block states are plain strings like ``minecraft:oak_stairs[facing=north,half=bottom]``.
They are normalised (namespace added, properties sorted) so the same block always
maps to the same palette entry.
"""

from __future__ import annotations

import hashlib
import re

AIR = "minecraft:air"
AIRS = {"minecraft:air", "minecraft:cave_air", "minecraft:void_air"}

_BLOCK_RE = re.compile(r"^\s*([a-z0-9_.\-]+:)?([a-z0-9_./\-]+)\s*(?:\[(.*)\])?\s*$")


def parse(block: str) -> tuple[str, dict[str, str]]:
    """Split a block string into (namespaced id, properties)."""
    m = _BLOCK_RE.match(block.lower())
    if not m:
        raise ValueError(f"Not a valid block state: {block!r}")
    ns, path, props = m.groups()
    block_id = (ns or "minecraft:") + path
    properties: dict[str, str] = {}
    if props:
        for part in props.split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise ValueError(f"Bad property {part!r} in {block!r}")
            k, v = part.split("=", 1)
            properties[k.strip()] = v.strip()
    return block_id, properties


def fmt(block_id: str, properties: dict[str, str] | None = None) -> str:
    if not properties:
        return block_id
    inner = ",".join(f"{k}={properties[k]}" for k in sorted(properties))
    return f"{block_id}[{inner}]"


def normalize(block: str) -> str:
    return fmt(*parse(block))


# Every vanilla block id (from the client jar's blockstates), or None when no jar was found: then nothing is
# checked. Set by load_known; designs opened through the server check new blocks against it.
KNOWN: frozenset[str] | None = None


def load_known(jar) -> frozenset[str] | None:
    """Read the block ids from a client jar's assets/minecraft/blockstates (read-only)."""
    import zipfile

    pre = "assets/minecraft/blockstates/"
    try:
        with zipfile.ZipFile(jar) as z:
            ids = {"minecraft:" + n[len(pre):-5] for n in z.namelist() if n.startswith(pre) and n.endswith(".json")}
    except (OSError, zipfile.BadZipFile):
        return None
    return frozenset(ids | AIRS) if ids else None


def unknown_message(block: str, known: frozenset[str]) -> str:
    import difflib

    bid = base_id(block)
    near = difflib.get_close_matches(bid, known, n=3, cutoff=0.75)
    hint = f" (did you mean {', '.join(n.split(':', 1)[1] for n in near)}?)" if near else ""
    return f"unknown block {bid!r}: not a block in this Minecraft version{hint}"


def base_id(block: str) -> str:
    return block.split("[", 1)[0]


def is_air(block: str) -> bool:
    return base_id(block) in AIRS


# ---------------------------------------------------------------- colours

_DYES = {
    "white": (233, 236, 236), "orange": (240, 118, 19), "magenta": (189, 68, 179),
    "light_blue": (58, 175, 217), "yellow": (248, 197, 39), "lime": (112, 185, 25),
    "pink": (237, 141, 172), "gray": (62, 68, 71), "light_gray": (142, 142, 134),
    "cyan": (21, 137, 145), "purple": (121, 42, 172), "blue": (53, 57, 157),
    "brown": (114, 71, 40), "green": (84, 109, 27), "red": (160, 39, 34),
    "black": (20, 21, 25),
}

_WOODS = {
    "oak": (162, 130, 78), "spruce": (114, 84, 48), "birch": (196, 179, 123),
    "jungle": (160, 115, 80), "acacia": (168, 90, 50), "dark_oak": (66, 43, 20),
    "mangrove": (117, 54, 48), "cherry": (226, 178, 172), "bamboo": (193, 173, 80),
    "crimson": (101, 48, 70), "warped": (43, 104, 99), "pale_oak": (228, 217, 213),
}

# Checked in order; first substring that matches wins.
_KEYWORDS: list[tuple[str, tuple[int, int, int]]] = [
    ("water", (63, 118, 228)), ("lava", (207, 92, 20)), ("glass", (175, 213, 219)),
    ("leaves", (60, 110, 40)), ("grass_block", (95, 159, 53)), ("grass", (98, 140, 50)),
    ("fern", (88, 128, 46)), ("vine", (70, 110, 36)), ("sapling", (80, 120, 40)), ("bush", (80, 115, 45)),
    ("lily_pad", (40, 110, 40)), ("kelp", (60, 120, 40)), ("seagrass", (60, 120, 40)), ("moss", (89, 109, 45)),
    ("dirt", (134, 96, 67)), ("mud_brick", (137, 104, 79)), ("mud", (60, 57, 60)),
    ("sandstone", (216, 203, 155)), ("red_sand", (190, 102, 33)), ("sand", (219, 207, 163)),
    ("gravel", (131, 127, 126)), ("deepslate", (80, 80, 82)), ("blackstone", (42, 36, 41)),
    ("basalt", (81, 81, 86)), ("andesite", (136, 136, 137)), ("diorite", (188, 188, 188)),
    ("granite", (149, 103, 85)), ("tuff", (108, 109, 102)), ("calcite", (223, 224, 220)),
    ("cobblestone", (122, 122, 122)), ("stone_brick", (122, 121, 122)),
    ("nether_brick", (44, 21, 26)), ("end_stone", (219, 222, 158)), ("purpur", (169, 125, 169)),
    ("prismarine", (99, 156, 151)), ("quartz", (235, 229, 222)), ("brick", (150, 97, 83)),
    ("terracotta", (152, 94, 67)), ("copper", (192, 107, 79)), ("iron", (220, 220, 220)),
    ("gold", (246, 208, 61)), ("diamond", (98, 237, 228)), ("emerald", (42, 203, 87)),
    ("obsidian", (15, 10, 24)), ("netherrack", (97, 38, 38)), ("snow", (249, 254, 254)),
    ("ice", (145, 183, 253)), ("hay", (166, 136, 38)), ("sea_lantern", (172, 199, 190)),
    ("lantern", (231, 180, 90)), ("torch", (255, 214, 107)), ("glowstone", (171, 131, 84)),
    ("bookshelf", (117, 94, 59)), ("stone", (125, 125, 125)),
]


_DYED = ("wool", "concrete", "terracotta", "carpet", "glass", "bed", "candle", "banner", "shulker")


def _hash_colour(key: str) -> tuple[int, int, int]:
    h = hashlib.md5(key.encode()).digest()
    return (60 + h[0] % 160, 60 + h[1] % 160, 60 + h[2] % 160)


def colour(block: str) -> tuple[int, int, int]:
    """A flat RGB colour for previews. Approximate, never exact textures."""
    bid = base_id(block)
    name = bid.split(":")[-1]
    for dye in sorted(_DYES, key=len, reverse=True):
        if name.startswith(dye + "_") and any(k in name for k in _DYED):
            r, g, b = _DYES[dye]
            if "terracotta" in name and "glazed" not in name:
                r, g, b = (int(r * 0.7 + 60), int(g * 0.6 + 40), int(b * 0.6 + 30))
            return (r, g, b)
    for wood in sorted(_WOODS, key=len, reverse=True):
        if name.startswith(wood + "_"):
            if name.endswith(("_log", "_wood", "_stem", "_hyphae")):
                r, g, b = _WOODS[wood]
                return (int(r * 0.6), int(g * 0.6), int(b * 0.6))
            if "leaves" in name:
                break
            return _WOODS[wood]
    for key, rgb in _KEYWORDS:
        if key in name:
            return rgb
    return _hash_colour(bid)


_SEE_THROUGH = ("glass", "leaves", "fence", "bars", "torch", "lantern", "chain", "flower", "sapling",
                "button", "lever", "rail", "carpet", "door", "trapdoor", "sign", "banner", "water",
                "stairs", "slab", "wall")


def is_see_through(block: str) -> bool:
    """Blocks that don't fully hide the block behind them (used for face culling)."""
    name = base_id(block)
    return is_air(block) or any(k in name for k in _SEE_THROUGH)
