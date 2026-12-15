"""Massing variants: rough block-outs of the brief's concepts, scored, then one picked by the user."""

from __future__ import annotations

import numpy as np

from . import journey, paths, prefs, site
from .design import Box, Design
from .think import fingerprint, stage


def variant_name(site: str, label: str) -> str:
    return f"{site}~{label}"


def _box(b: dict) -> Box:
    x, y, z = int(b["x"]), int(b["y"]), int(b["z"])
    return Box(x, y, z, x + int(b["width"]) - 1, y + int(b["height"]) - 1, z + int(b["length"]) - 1)


def make_variant(site: Design, label: str, opportunity: str, block: str, boxes: list[dict],
                 digs: list[dict] | None = None, fills: list[dict] | None = None) -> Design:
    """A clone of the site named site~label: dig boxes cleared to air first, then fills (terrain reshaped
    with each fill's own block, e.g. stone to raise a pit floor), then boxes filled solid with block (an
    explicit block or @material: no presets). Tagged with the brief concept it sketches."""
    if stage(site) not in ("briefed", "picked"):
        raise ValueError("Write the brief first: call record_brief, then sketch its concepts.")
    if stage(site) == "briefed" and "taste" not in site.think:
        raise ValueError("Bring taste first: call reference_board (cards for this brief) and suggest_palettes, "
                         "or reference_board with skip_reason quoting the user.")
    if not label or any(ch in label for ch in "~/\\"):
        raise ValueError(f"label {label!r}: use a short plain word like 'court' or 'terraces'")
    concepts = {c["opportunity"]["id"]: c["opportunity"] for c in site.think["brief"]["concepts"]}
    if opportunity not in concepts:
        raise ValueError(f"{opportunity!r} is not in the brief; its concepts are {list(concepts)}")
    v = site.clone(variant_name(site.name, label))
    v.think.pop("picked", None)
    v.think["variant"] = {"label": label, "opportunity": concepts[opportunity], "source_fp": fingerprint(site)}
    for b in fills or []:
        if not str(b.get("block", "")).strip():
            raise ValueError("each fill needs its own block (e.g. the site's stone), like {x, y, z, width, height, "
                             "length, block}")
    for b in digs or []:
        v.fill(_box(b), "air")
    for b in fills or []:
        bx = _box(b)
        v.fill(bx, b["block"])
        paths.mark_site_work(v, boxes=[(bx.x1, bx.y1, bx.z1, bx.x2, bx.y2, bx.z2)])
    for b in boxes:
        v.fill(_box(b), block)
    return v


def variants_of(designs: dict[str, Design], site: str) -> list[Design]:
    """Designs made by make_variant for this site: tagged, and named exactly site~label (copies that only
    look like variants would crash scoring)."""
    out = []
    for n in sorted(designs):
        tag = designs[n].think.get("variant")
        if tag and n == variant_name(site, tag.get("label", "")):
            out.append(designs[n])
    return out


def pick(site: Design, variant: Design) -> None:
    """The variant becomes the site's design (the caller checkpoints first so undo works). Refused when the
    site was edited after the variant was sketched, since copying it in would wipe those edits; switching
    from one picked variant to another is fine."""
    now = fingerprint(site)
    src = variant.think["variant"].get("source_fp")
    if src is not None and now not in (src, site.think.get("picked_fp")):
        raise ValueError(f"{site.name} changed since {variant.name} was sketched: picking it would wipe those "
                         "edits. Undo them, or sketch the variant again with massing_variant.")
    site.palette = list(variant.palette)
    site.data = variant.data.copy()
    site.terrain = None if variant.terrain is None else variant.terrain.copy()
    site.think["picked"] = variant.think["variant"]["label"]
    if "site_work" in variant.think:
        site.think["site_work"] = variant.think["site_work"]
    site.think["picked_fp"] = fingerprint(site)


_DIRS6 = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


def _shift(a: np.ndarray, d: tuple[int, int, int]) -> np.ndarray:
    """out[c] = a[c + d], False past the edge."""
    out = np.zeros_like(a)
    src = tuple(slice(max(k, 0), a.shape[i] + min(k, 0)) for i, k in enumerate(d))
    dst = tuple(slice(max(-k, 0), a.shape[i] + min(-k, 0)) for i, k in enumerate(d))
    out[dst] = a[src]
    return out


def score(v: Design) -> dict:
    """The spec's comparison for one variant: which site features it uses, how much of its outer surface
    touches terrain, blocks dug / placed, covered floor a player can reach, how much of that floor is near
    daylight, and whether the door and rooms can be walked to from the entries."""
    changed = v.changed_mask()
    built = changed & (v.data != 0)
    terrain = (v.data != 0) & ~changed
    outer = touching = 0
    for d in _DIRS6:
        face = built & ~_shift(built, d)
        outer += int(face.sum())
        touching += int((built & _shift(terrain, d)).sum())
    info = site.features(v)
    foot = built.any(axis=1)
    uses = v.think.get("variant", {}).get("opportunity", {}).get("uses", [])
    cols = {f["id"]: f["_cols"] for f in info["features"] if "_cols" in f}
    used = [fid for fid in uses if any(foot[c[0], c[-1]] for c in cols.get(fid, []))]

    wm = journey.walk_map(v)
    steps = journey.reachable(wm, journey.entries_for(v, wm), return_steps=True)
    reach = steps >= 0
    _, door, floor = journey.build_floor(v, wm)
    nonair = v.data != 0
    above = np.flip(np.logical_or.accumulate(np.flip(nonair, axis=1), axis=1), axis=1)
    # rooms dug out under the site's own rock are rooms too, not only floor under build blocks
    overhead = np.zeros_like(above)
    overhead[:, :-2, :] = above[:, 2:, :]
    floor = floor | (wm.stand & changed & ~nonair & overhead & ~door)
    sky = wm.stand & ~above
    near_sky = journey.reachable(wm, [tuple(c) for c in np.argwhere(sky)], max_steps=3)
    issues = journey.reach_issues(v)
    door_steps = steps[door & wm.stand]
    door_steps = door_steps[door_steps >= 0]
    if not door_steps.size:  # a block-out with a doorway but no door yet: steps to the first room spot
        door_steps = steps[floor & reach]
    n_floor = int(floor.sum())
    out = {
        "uses_features": used,
        "integration_pct": round(100 * touching / outer, 1) if outer else 0.0,
        "merge_pct": merge_pct(v, floor, terrain, nonair & ~wm.passable),
        "earthwork": earthwork(v, built),
        "dug": int((changed & (v.data == 0)).sum()),
        "placed": int(built.sum()),
        "floor_area": int((floor & reach).sum()),
        "lit_floor_pct": round(100 * int((floor & near_sky).sum()) / n_floor, 1) if n_floor else 0.0,
        "access": {"door_unreachable": sum(i["rule"] == "door_unreachable" for i in issues),
                   "room_unreachable": sum(i["rule"] == "room_unreachable" for i in issues),
                   "steps_from_entry": int(door_steps.min()) if door_steps.size else None},
    }
    if not n_floor:
        out["note"] = "solid block-out: floor, light and access count once it is hollowed out with a door"
    return out


_EARTH = {"stone", "deepslate", "cobblestone", "cobbled_deepslate", "andesite", "granite", "diorite", "tuff",
          "calcite", "dirt", "grass_block", "coarse_dirt", "gravel", "sand", "sandstone", "red_sand", "mud",
          "packed_mud", "clay", "podzol", "rooted_dirt"}


def earthwork(v: Design, built: np.ndarray) -> dict:
    """Terrain reshaped: cells dug out, and earth/stone placed (fills). Reported, not a cost: building INTO
    means reshaping the land freely."""
    earth_t = np.array([b.split("[")[0].split(":")[-1] in _EARTH for b in v.palette])
    return {"dug": int((v.changed_mask() & (v.data == 0)).sum()), "filled": int((built & earth_t[v.data]).sum())}


def merge_pct(v: Design, floor: np.ndarray, terrain: np.ndarray, solid: np.ndarray) -> float:
    """Share of the rooms' enclosure (walls beside a standing player, and the ceiling over them) that is the
    site's own terrain. A hut sitting in a pit scores 0; rooms carved into a cliff or roofed pits score high."""
    if not floor.any():
        return 0.0
    body = floor.copy()
    body[:, 1:, :] |= floor[:, :-1, :]
    walls = [(1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)]
    t = b = 0
    for d in walls:
        hit = body & _shift(solid, d)
        t += int((hit & _shift(terrain, d)).sum())
        b += int((hit & ~_shift(terrain, d)).sum())
    h = floor.shape[1]
    open_ = floor.copy()
    for k in range(2, min(h, 24)):
        up = np.zeros_like(floor)
        up[:, :-k, :] = solid[:, k:, :]
        tk = np.zeros_like(floor)
        tk[:, :-k, :] = terrain[:, k:, :]
        hit = open_ & up
        t += int((hit & tk).sum())
        b += int((hit & ~tk).sum())
        open_ &= ~up
    return round(100 * t / (t + b), 1) if t + b else 0.0


MIN_LIT = 20.0  # % of floor near daylight below which a variant reads as a cave, not a home


def recommend(rows: dict[str, dict]) -> dict:
    """Pick: drop variants a player can't get into, lean the way the player's site_bias preference says
    (into: ones using a site feature; on_top: ones that don't; none: no lean), then the most merged with
    the terrain (rooms enclosed by the site itself), then terrain contact, then the most floor."""
    ok = {k: r for k, r in rows.items() if not r["access"]["door_unreachable"] and not r["access"]["room_unreachable"]}
    if not ok:
        return {"pick": None, "why": "every variant has access problems: fix the door or path before choosing"}
    bias = prefs.current.site_bias
    if bias == "into":
        pool = {k: r for k, r in ok.items() if r["uses_features"]} or ok
    elif bias == "on_top":
        pool = {k: r for k, r in ok.items() if not r["uses_features"]} or ok
    else:
        pool = ok
    lit = {k: r for k, r in pool.items() if r.get("lit_floor_pct", 100.0) >= MIN_LIT}
    dark = sorted(set(pool) - set(lit))
    pool = lit or pool  # a merged cave nobody can see in loses to a lit one
    best = max(pool, key=lambda k: (pool[k].get("merge_pct", 0.0), pool[k]["integration_pct"], pool[k]["floor_area"]))
    r = pool[best]
    why = (f"uses {', '.join(r['uses_features'])}" if r["uses_features"] else "no variant uses a site feature") + (
        f"; merges most: {r.get('merge_pct', 0.0)}% of its rooms' walls and ceilings are the site itself"
        f"; {r['integration_pct']}% of its surface meets terrain")
    if r["floor_area"]:
        why += f"; {r['floor_area']} reachable floor spots"
    if dark and lit:
        why += (f"; passed over {', '.join(dark)}: under {MIN_LIT:g}% of its floor is near daylight "
                "(open it up with a light well, glass or a courtyard to bring it back)")
    elif dark:
        why += f"; but only {r.get('lit_floor_pct', 0.0)}% of its floor is near daylight: plan light wells or glass"
    return {"pick": best, "why": why}
