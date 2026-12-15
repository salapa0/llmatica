"""Read the request before building: the numbers are the building, and nothing else gets invented.

record() turns "glass theatre, 1000^3" into a scope that is played back to the user: the building's own
bounding box (height capped to the world), whether there is a real site, what is in and what is out.
check() is the lint for it: a build far smaller or bigger than asked, ground or a site nobody gave.
"""

from __future__ import annotations

import numpy as np

from . import blocks, prefs
from .design import Design

WORLD_HEIGHT = 384  # overworld y -64..319
NO_SITE_EXCLUDES = ("ground", "terrain", "paths", "landscaping")
# Soil a player would call "the ground"; stone is left out because builds use it as a material.
GROUND = {"grass_block", "dirt", "coarse_dirt", "podzol", "rooted_dirt", "mud", "mycelium", "sand", "red_sand",
          "gravel", "clay", "farmland", "dirt_path", "moss_block", "snow_block"}
TOO_SMALL = 0.6   # built under 60% of the asked size on an axis
TOO_BIG = 1.15    # or over 115% (+2 blocks of slack for trim and overhangs)


def record(d: Design, request: str, width: int, length: int, height: int, includes: list[str] | None = None,
           excludes: list[str] | None = None, unsure: list[str] | None = None) -> dict:
    """Store the scope on the design and return it with the markdown to show the user."""
    for key, val in (("width", width), ("length", length), ("height", height)):
        if int(val) < 1:
            raise ValueError(f"{key} must be at least 1 block (got {val})")
    includes = [str(s).strip().lower() for s in includes or [] if str(s).strip()]
    site = "captured" if d.terrain is not None else "none"
    free = site == "captured" or prefs.current.extras == "free"  # the player's call: extras allowed unasked
    default_out = [] if free else [e for e in NO_SITE_EXCLUDES if e not in includes]
    excludes = list(dict.fromkeys(default_out + [str(s).strip().lower() for s in excludes or [] if str(s).strip()]))
    notes = []
    h = int(height)
    if h > WORLD_HEIGHT:
        notes.append(f"height capped at the world limit: asked {h}, the overworld is {WORLD_HEIGHT} tall (y -64..319)")
        h = WORLD_HEIGHT
    s = {"request": request, "size": {"width": int(width), "length": int(length), "height": h},
         "asked_height": int(height), "site": site, "includes": includes, "excludes": excludes,
         "unsure": [str(u) for u in unsure or []], "notes": notes}
    d.think["scope"] = s
    return {"scope": s, "markdown": markdown(d.name, s)}


def markdown(name: str, s: dict) -> str:
    z = s["size"]
    scale = f"{z['width']} x {z['height']} x {z['length']} (width x height x length) = the BUILDING's own size"
    if s["notes"]:
        scale += f"; asked {s['asked_height']} tall, capped at the world limit"
    site = "real capture: build onto/into it" if s["site"] == "captured" else "none given: the building only"
    lines = [f"## Scope: {name}", f"**Request:** {s['request']}", f"**Scale:** {scale}", f"**Site:** {site}",
             f"**Includes:** {', '.join(s['includes']) or 'the building (floor, walls, roof, inside)'}",
             f"**Excludes:** {', '.join(s['excludes']) or '-'}"]
    if s["unsure"]:
        lines.append("**Unsure (ask before massing):** " + "; ".join(s["unsure"]))
    return "\n".join(lines)


def check(d: Design) -> list[dict]:
    """Lint rules scale_mismatch, invented_ground and invented_site; nothing without a recorded scope."""
    from .lint import _issue  # lint imports this module lazily too

    s = d.think.get("scope")
    if not s:
        return []
    out = []
    from .paths import site_work_mask  # paths imports heavier modules; keep scope light to import

    built = d.changed_mask() & (d.data != 0)
    if d.think.get("site_work"):
        built &= ~site_work_mask(d)
    if s["site"] == "none" and d.terrain is not None and (d.terrain != 0).any():
        y = int(np.argwhere(d.terrain != 0)[:, 1].max())
        out.append(_issue(d, "invented_site", "the scope says no site was given, but this design has a terrain layer: "
                          "build the building alone and let the player fit it to their own ground", 0, y, 0))
    if not built.any():
        return out
    pts = np.argwhere(built)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    got = hi - lo + 1
    want = s["size"]
    pairs = [("height", int(got[1]), want["height"])]
    gh, wh = sorted([int(got[0]), int(got[2])]), sorted([want["width"], want["length"]])
    pairs += [("the short side", gh[0], wh[0]), ("the long side", gh[1], wh[1])]
    small = [f"{n} {g} vs {w}" for n, g, w in pairs if g < TOO_SMALL * w]
    big = [f"{n} {g} vs {w}" for n, g, w in pairs if g > TOO_BIG * w + 2]
    x, y, z = (int(v) for v in lo)
    if small:
        out.append(_issue(d, "scale_mismatch", "the build is much smaller than asked (" + ", ".join(small) +
                          "): the numbers in the request are the building's size, scale it up", x, y, z))
    if big:
        out.append(_issue(d, "scale_mismatch", "the build is bigger than asked (" + ", ".join(big) + "): something "
                          "outside the scope (a path, ground, landscaping?) or the massing overshoots", x, y, z))
    if "ground" in s["excludes"]:
        ground_t = np.array([blocks.base_id(b).split(":")[-1] in GROUND for b in d.palette])
        below = np.zeros_like(built)
        below[:, 1:] = np.logical_or.accumulate(built, axis=1)[:, :-1]
        ground = ground_t[d.data] & built & ~below  # only the bottom of each column: a sod roof is not ground
        area = int(got[0]) * int(got[2])
        for yy in range(int(lo[1]), int(hi[1]) + 1):
            n = int(ground[:, yy, :].sum())
            if area and n >= 0.5 * area:
                gx, gz = np.argwhere(ground[:, yy, :])[0]
                out.append(_issue(d, "invented_ground", f"{n} ground blocks (soil, sand, grass) form a layer under the "
                                  "build: the scope excludes ground, so leave the surface to the player",
                                  int(gx), yy, int(gz)))
                break
    return out
