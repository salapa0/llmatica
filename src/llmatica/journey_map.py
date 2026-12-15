"""The journey map: the walk from where players arrive to the door, and the five moments they see on it
(first reveal, approach, threshold, inside, outlook), drawn as a top-view route plus eye-level thumbnails."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from . import eyes, journey, terrain, textures
from .design import Design

REVEAL_SHARE = 0.02  # the build fills at least this much of the view: the player has noticed it
SIGHT_MAX = 48
APPROACH_GAP = 5  # the approach view stands at least this far from the build, so it shows the whole front
THRESHOLD_BACK = 3  # the threshold view stands up to this far straight out from the door
STRUCTURE_RISE = 3  # a column whose build reaches this far above the ground is part of the building
_THUMB = (300, 188)
_DIRS8 = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))


def _eye(c) -> tuple[float, float, float]:
    return (c[0] + 0.5, c[1] + eyes.EYE, c[2] + 0.5)


_SHARE_VIEW = (64, 40)


def _share(d: Design, feet, target, scene, size=_SHARE_VIEW) -> float:
    """Share of the view the building fills (scene.build is the structure, so paths underfoot don't count)."""
    cam = eyes.Camera(_eye(feet), target, width=size[0], height=size[1])
    return float(eyes.render_eye(d, cam, shadows=False, scene=scene).build_fraction)


def _share_bound(feet, centre, radius: float, size=_SHARE_VIEW, fov: float = 70.0) -> float:
    """Most of the view a sphere of `radius` around the look-at point can fill from these feet: it is
    looked at dead centre, so its image is a disc. Lets the reveal search skip renders that can't reach."""
    dist = float(np.linalg.norm(np.array(_eye(feet)) - np.array(centre)))
    if dist <= radius:
        return 1.0
    rho = radius / np.sqrt(dist * dist - radius * radius) / np.tan(np.radians(fov) / 2) * size[1] / 2
    return float(np.pi * rho * rho / (size[0] * size[1]))


def _sightline(wm: journey.WalkMap, c, dx: int, dz: int) -> int:
    """Clear cells at head height from c going (dx, dz), up to SIGHT_MAX."""
    x, y, z = c
    w, h, l = wm.passable.shape
    n = 0
    while n < SIGHT_MAX:
        x, z = x + dx, z + dz
        if not (0 <= x < w and 0 <= z < l) or (y + 1 < h and not wm.passable[x, y + 1, z]):
            break
        n += 1
    return n


def _structure(d: Design, built: np.ndarray) -> np.ndarray:
    """The building itself: built cells in columns where the build rises STRUCTURE_RISE+ above the site
    ground. Paths, lanterns and earthwork stay low and are left out (unless nothing else is built)."""
    hm, _ = terrain.heightmap(d)
    ys = np.arange(d.size[1])[None, :, None]
    tall = (built & (ys >= hm[:, None, :] + STRUCTURE_RISE)).any(axis=1)
    body = built & tall[:, None, :]
    return body if body.any() else built


def _inb(wm: journey.WalkMap, c) -> bool:
    return all(0 <= v < m for v, m in zip(c, wm.stand.shape))


def _outlook(wm: journey.WalkMap, reach: np.ndarray, built: np.ndarray, centre,
             levels: set[int] | None = None) -> tuple | None:
    """(sightline, spot, (dx, dz)): the reachable spot around the build with the longest clear eye-level
    view outward, away from the build. levels: feet heights a player lives at (rooms, the door); default
    the build's height range. Not from a lookout high above it or the roof."""
    xs, ys, zs = np.nonzero(built)
    ok_y = {y + dy for y in levels for dy in (-1, 0, 1)} if levels else set(range(ys.min() - 1, ys.max() + 2))
    best = None
    for c in np.argwhere(reach):
        x, y, z = (int(v) for v in c)
        if not (xs.min() - 3 <= x <= xs.max() + 3 and zs.min() - 3 <= z <= zs.max() + 3
                and y in ok_y):
            continue
        for dx, dz in _DIRS8:
            if dx * (x + 0.5 - centre[0]) + dz * (z + 0.5 - centre[2]) < 0:
                continue  # looking back at the build, not out
            n = _sightline(wm, (x, y, z), dx, dz)
            if best is None or n > best[0]:
                best = (n, (x, y, z), (dx, dz))
    return best


def moments(d: Design, palette: textures.Palette | None = None) -> dict:
    """Route from the nearest entry to the door (or beside the build when there is no door) and the five
    moments along it, each with feet, look_at and what makes it that moment."""
    wm = journey.walk_map(d)
    entries = journey.entries_for(d, wm)
    built, door, floor = journey.build_floor(d, wm)
    if not built.any():
        raise ValueError("nothing is built yet: the journey map needs a build to walk to")
    body = _structure(d, built)
    doors = [tuple(int(v) for v in c) for c in np.argwhere(door & wm.stand)]
    note = ""
    goals = doors
    if not doors:
        beside = np.zeros_like(wm.stand)
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            near = np.zeros_like(built)
            src = built[max(dx, 0):built.shape[0] + min(dx, 0), :, max(dz, 0):built.shape[2] + min(dz, 0)]
            near[max(-dx, 0):built.shape[0] + min(-dx, 0), :, max(-dz, 0):built.shape[2] + min(-dz, 0)] = src
            beside |= near
        goals = [tuple(int(v) for v in c) for c in np.argwhere(wm.stand & beside & ~built)]
        note = "no door found: the route ends beside the build"
    laid = (d.think.get("site_work") or {}).get("cells") or []
    via = [(x, y + 1, z) for x, y, z in laid if 0 <= y + 1 < wm.stand.shape[1] and wm.stand[x, y + 1, z]]
    path = journey.route_via(wm, entries, goals, via)  # walk the built path when there is one
    if not path:
        raise ValueError("nobody can walk to the build from the entries: check walk_map and lint_build reach")
    xs, ys, zs = np.nonzero(body)
    centre = ((xs.min() + xs.max() + 1) / 2, (ys.min() + ys.max() + 1) / 2, (zs.min() + zs.max() + 1) / 2)

    scene = eyes._Scene(d, palette)
    scene.build = body  # the building is what a player notices, not the path at their feet
    radius = 0.5 * float(np.linalg.norm([xs.max() - xs.min() + 1, ys.max() - ys.min() + 1, zs.max() - zs.min() + 1]))
    t_idx = max(0, len(path) - 3) if doors else len(path) - 1
    reveal = t_idx
    for i in list(range(0, t_idx, 2)) + [t_idx]:
        if _share_bound(path[i], centre, radius) < REVEAL_SHARE:
            continue  # too far for the building to fill REVEAL_SHARE of the view, whatever it looks like
        if _share(d, path[i], centre, scene) >= REVEAL_SHARE:
            reveal = i
            break
    foot = body.any(axis=1)
    fx_, fz_ = np.nonzero(foot)

    def gap(c) -> int:  # horizontal blocks between c and the build's footprint
        return int(np.min(np.maximum(np.abs(fx_ - c[0]), np.abs(fz_ - c[2]))))

    far = [i for i in range(reveal, t_idx + 1) if gap(path[i]) >= APPROACH_GAP]
    a_idx = far[-1] if far else (reveal + t_idx) // 2
    t_feet, t_look = path[t_idx], centre
    reach = journey.reachable(wm, entries)
    if doors and len(path) > 1:
        door_c = path[-1]
        dx, dz = door_c[0] - path[-2][0], door_c[2] - path[-2][2]  # the route's last move is through the door
        for k in range(THRESHOLD_BACK, 0, -1):  # straight out from the door, as far back as there is ground
            hits = [(door_c[0] - k * dx, door_c[1] + dy, door_c[2] - k * dz) for dy in (0, -1, 1)]
            hit = next((c for c in hits if _inb(wm, c) and reach[c]), None)
            if hit:
                t_feet = hit
                break
        t_look = (door_c[0] + 0.5, door_c[1] + 1.0, door_c[2] + 0.5)
    out = [{"name": n, "feet": list(path[i]), "look_at": [round(v, 2) for v in centre], "route_index": i}
           for n, i in (("first reveal", reveal), ("approach", a_idx))]
    out.append({"name": "threshold", "feet": list(t_feet), "look_at": [round(v, 2) for v in t_look],
                "route_index": t_idx})

    if doors:
        prev = path[-2] if len(path) > 1 else path[-1]
        dx, dz = path[-1][0] - prev[0], path[-1][2] - prev[2]  # walking direction through the door
        beyond = [tuple(int(v) for v in c) for c in np.argwhere(floor & reach)
                  if (c[0] - path[-1][0]) * dx + (c[2] - path[-1][2]) * dz > 0 or not (dx or dz)]
        inside = journey.route(wm, [path[-1]], beyond)  # past the door, not the covered doorstep
        if inside:
            spot = inside[-1]
            fx, _, fz = np.nonzero(floor & reach)
            look = (float(fx.mean()) + 0.5, spot[1] + eyes.EYE, float(fz.mean()) + 0.5)
            if abs(look[0] - spot[0] - 0.5) + abs(look[2] - spot[2] - 0.5) < 1:  # tiny room: look away from door
                look = (2 * spot[0] - path[-1][0] + 0.5, spot[1] + eyes.EYE, 2 * spot[2] - path[-1][2] + 0.5)
            out.append({"name": "inside", "feet": list(spot), "look_at": [round(v, 2) for v in look]})
        else:
            note = "the door leads to no covered floor"

    levels = {int(y) for y in np.nonzero(floor & reach)[1]} | {c[1] for c in doors}
    best = _outlook(wm, reach, body, centre, levels or None)
    if best:
        n, c, (dx, dz) = best
        out.append({"name": "outlook", "feet": list(c), "sightline": n,
                    "look_at": [c[0] + 0.5 + 10 * dx, c[1] + eyes.EYE, c[2] + 0.5 + 10 * dz]})
    for m in out:
        m["build_share"] = round(_share(d, m["feet"], tuple(m["look_at"]), scene), 3)
    return {"route": [list(c) for c in path], "moments": out, "note": note, "entries": len(entries)}


def map_scale(d: Design) -> int:
    """Pixels per block on the journey map: two thumbnail rows tall."""
    return max(4, min(24, (2 * (_THUMB[1] + 30)) // max(d.size[0], d.size[2])))


def render(d: Design, palette: textures.Palette | None = None) -> tuple[bytes, dict]:
    """Top-view map with the route and numbered moments, beside an eye-level thumbnail of each moment."""
    info = moments(d, palette)
    tiles = []
    scene = eyes._Scene(d, palette)
    for i, m in enumerate(info["moments"], 1):
        cam = eyes.Camera(_eye(m["feet"]), tuple(m["look_at"]), width=_THUMB[0], height=_THUMB[1])
        res = eyes.render_eye(d, cam, palette=palette, scene=scene)
        sub = f"feet {m['feet']}  build {round(100 * m['build_share'])}% of view"
        if "sightline" in m:
            sub += f"  sightline {m['sightline']}"
        tiles.append(eyes._label(res.image, f"{i} {m['name']}", sub))

    hm, rgb, present, lo, hi = terrain.height_rgb(d)
    built3 = d.changed_mask() & (d.data != 0)
    built = built3.any(axis=1)
    body = _structure(d, built3).any(axis=1)
    rgb[built] = rgb[built] * 0.4 + np.array([196, 160, 110]) * 0.6  # paths, lights, earthwork: tan
    rgb[body] = rgb[body] * 0.3 + np.array([235, 235, 240]) * 0.7  # the building: white
    sc = map_scale(d)
    th = tiles[0].height
    from .render import _grid_image

    mp = _grid_image(rgb, present | built, sc)
    dr = ImageDraw.Draw(mp)
    pts = [((c[0] + 0.5) * sc, (c[2] + 0.5) * sc) for c in info["route"]]
    if len(pts) > 1:
        dr.line(pts, fill=(255, 210, 40), width=max(2, sc // 4))
    for i, m in enumerate(info["moments"], 1):
        px, pz = (m["feet"][0] + 0.5) * sc, (m["feet"][2] + 0.5) * sc
        r = max(5, sc // 2)
        dr.ellipse([px - r, pz - r, px + r, pz + r], fill=(20, 20, 20), outline=(255, 210, 40))
        dr.text((px - 3, pz - 5), str(i), fill=(255, 255, 255))
    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    W = mp.width + 8 + cols * _THUMB[0]
    H = max(mp.height + 20, rows * th)
    sheet = Image.new("RGB", (W, H), (24, 26, 31))
    sheet.paste(mp, (0, 20))
    ImageDraw.Draw(sheet).text((4, 4), f"{d.name} journey: entry to door, yellow route, N up  y{lo}..{hi}",
                               fill=(220, 220, 220))
    for i, t in enumerate(tiles):
        sheet.paste(t, (mp.width + 8 + (i % cols) * _THUMB[0], (i // cols) * th))
    info["route_length"] = len(info["route"])
    return eyes.to_png(sheet), info
