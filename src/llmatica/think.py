"""Think before building: read the site into build opportunities, then record a brief.

The state lives on Design.think: "survey" (opportunities), "brief", "variant" (on variant designs),
"picked" (the massing the user chose). The server gates building on a site by stage (see require).
"""

from __future__ import annotations

import zlib

import numpy as np

from . import journey, site
from .design import Design

# Enough room for a player to use the feature; smaller ones are slivers, not opportunities.
MIN_CLIFF_CELLS = 4
MIN_CAVE_CELLS = 27  # a 3x3x3 room of air
MIN_OVERHANG_CELLS = 12


def opportunities(info: dict) -> list[dict]:
    """Concrete ways to build on this site, "into" ideas first, then "on" top of the biggest flats."""
    into, on = [], []
    for f in info["features"]:
        k = f["kind"]
        if k == "pit" and f["depth"] >= 3:
            into.append({"kind": "into", "idea": f"merge into pit {f['id']}: its walls become the building's walls, "
                                                  "fill or level its floor, roof or terraces at the rim",
                         "uses": [f["id"]], "bbox": f["bbox"], "y": f["floor_y"] + 1})
        elif k == "cliff" and f["height"] >= 4 and f["cells"] >= MIN_CLIFF_CELLS:
            into.append({"kind": "into", "uses": [f["id"]], "bbox": f["bbox"], "y": f["top_y"] - f["height"] + 1,
                         "idea": f"merge into cliff {f['id']}: carve rooms into the face (it is the back wall), "
                                 f"terraces step down facing {f['faces']}"})
        elif k in ("cave", "overhang") and not f.get("sealed") and (f["depth"] or 0) >= 2 and f["cells"] >= (
                MIN_CAVE_CELLS if k == "cave" else MIN_OVERHANG_CELLS):
            into.append({"kind": "into", "idea": f"merge into {k} {f['id']}: rooms along it, its mouth is the entrance",
                         "uses": [f["id"]], "bbox": f["bbox"], "y": f["y_range"][0]})
    for f in info["features"]:  # bridges after the main into ideas
        x1, z1, x2, z2 = f["bbox"]
        if f["kind"] == "pit" and f["depth"] >= 3 and min(x2 - x1 + 1, z2 - z1 + 1) <= 15:
            into.append({"kind": "into", "idea": f"bridge across pit {f['id']} between its rims",
                         "uses": [f["id"]], "bbox": f["bbox"], "y": f["rim_y"] + 1})
    for f in [f for f in info["features"] if f["kind"] == "flat" and not f["in_pit"]][:2]:
        on.append({"kind": "on", "idea": f"on top: flat area {f['id']}", "uses": [], "bbox": f["bbox"],
                   "y": f["y"] + 1})
    out = into + on
    for i, o in enumerate(out):
        o["id"] = f"O{i + 1}"
    return [{"id": o.pop("id"), **o} for o in out]


def survey(d: Design) -> dict:
    """Features, entries (set or guessed), walkability and opportunities, plus what to ask the user."""
    info = site.features(d)
    wm = journey.walk_map(d)
    reach = journey.reachable(wm, journey.entries_for(d, wm))
    ops = opportunities(info)
    questions = ["What is the build for, and roughly how big (width x length x storeys)?"]
    if not d.entries:
        questions.append("Where do players arrive from? (confirm or correct the entry guesses)")
    if not d.materials:
        questions.append("Which blocks should I use? (they become @materials)")
    d.think["survey"] = {"opportunities": ops}
    return {"features": site.public(info),
            "entries": {"set": [list(e) for e in d.entries], "guesses": [] if d.entries else journey.guess_entries(wm)},
            "walk": journey.summary(wm, reach), "opportunities": ops, "questions": questions}


def stage(d: Design) -> str:
    """free (not a site) | new | surveyed | scoped | briefed | picked."""
    if d.terrain is None:
        return "free"
    for key, name in (("picked", "picked"), ("brief", "briefed")):
        if key in d.think:
            return name
    if "survey" in d.think:
        return "scoped" if "scope" in d.think else "surveyed"
    return "new"


def record_brief(d: Design, purpose: str, size: dict, arrival: str, concepts: list[dict], first_reveal: str,
                 outlook: str, skip_variants_reason: str | None = None) -> dict:
    """Write the thinking down before building: what it is for, where players arrive, what they see first,
    the view back out, and the concepts (opportunity ids from survey_site) with why. Needs one "into" and
    one "on top" concept when the site offers both, unless the user asked to skip variants."""
    ops = d.think.get("survey", {}).get("opportunities")
    if ops is None:
        raise ValueError("Read the site first: call survey_site, then record_brief with its opportunity ids.")
    if "scope" not in d.think:
        raise ValueError("Read the request first: call record_scope (the building's size, what is in and out) "
                         "and show the user its playback, then record_brief.")
    for key, val in (("purpose", purpose), ("arrival", arrival), ("first_reveal", first_reveal),
                     ("outlook", outlook)):
        if not str(val).strip():
            raise ValueError(f"{key} is empty: answer it in a sentence")
    by_id = {o["id"]: o for o in ops}
    chosen = []
    for c in concepts:
        o = by_id.get(str(c.get("opportunity")))
        if o is None:
            raise ValueError(f"unknown opportunity {c.get('opportunity')!r}; survey_site gave {list(by_id)}")
        chosen.append({"opportunity": o, "why": str(c.get("why", "")).strip()})
    if not chosen and ops:
        raise ValueError("give at least one concept")
    if not skip_variants_reason and ops:
        kinds = {c["opportunity"]["kind"] for c in chosen}
        if len(chosen) < 2 and {"into", "on"} <= {o["kind"] for o in ops}:
            raise ValueError("give at least two concepts (one into, one on top) so the user can compare")
        if any(o["kind"] == "into" for o in ops) and "into" not in kinds:
            raise ValueError("the site has into opportunities: include at least one into concept")
        if any(o["kind"] == "on" for o in ops) and "on" not in kinds:
            raise ValueError("include an on top concept for comparison")
    b = {"purpose": purpose, "size": size, "arrival": arrival, "first_reveal": first_reveal, "outlook": outlook,
         "concepts": chosen}
    d.think["brief"] = b
    d.think.pop("picked", None)
    if skip_variants_reason:
        b["skip_variants_reason"] = skip_variants_reason
        d.think["picked"] = f"skipped: {skip_variants_reason}"
    elif not ops:  # nothing to compare: build onto the site as it lies
        d.think["picked"] = "no opportunities on this site: building onto it as it lies"
    warnings = []
    if not d.entries:
        warnings.append("entries not confirmed: call entry_points with the user's answer")
    if not d.materials:
        warnings.append("no @materials yet: ask the user for blocks before massing")
    return {"brief": b, "markdown": _markdown(d.name, b), "warnings": warnings}


def _markdown(name: str, b: dict) -> str:
    s = b["size"]
    lines = [f"## Brief: {name}", f"**For:** {b['purpose']}",
             f"**Size:** {s.get('width', '?')} x {s.get('length', '?')}, {s.get('storeys', '?')} storeys",
             f"**Players arrive:** {b['arrival']}", f"**First reveal:** {b['first_reveal']}",
             f"**Outlook:** {b['outlook']}", "**Concepts:**"]
    lines += [f"- **{c['opportunity']['id']} ({c['opportunity']['kind']})** {c['opportunity']['idea']}: {c['why']}"
              for c in b["concepts"]]
    if b.get("skip_variants_reason"):
        lines.append(f"**Variants skipped:** {b['skip_variants_reason']}")
    return "\n".join(lines)


_NEXT = {
    "new": "Read the site first: call survey_site, then record_scope and record_brief (if the user asked to skip "
           "the variants, record_brief with skip_variants_reason quoting them).",
    "surveyed": "Read the request first: call record_scope, then record_brief (if the user asked to skip the "
                "variants, record_brief with skip_variants_reason quoting them).",
    "scoped": "Write the brief first: call record_brief (purpose, arrival, on + into concepts).",
    "briefed": "Pick a massing first: massing_variant for each concept, score_variants, show the user, then "
               "pick_variant. If the user asked to skip, record_brief with skip_variants_reason quoting them.",
}


def require(d: Design, level: str) -> None:
    """Gate building on a site: "massing" edits need a brief (or a variant), "detail" needs a picked
    massing. Standalone designs (no site layer) are never gated."""
    st = stage(d)
    if st == "free":
        return
    if st in ("briefed", "picked") and "taste" not in d.think:  # skipping variants must not skip taste too
        raise ValueError("Bring taste first: call reference_board (cards for this brief) and suggest_palettes, or "
                         f"reference_board with skip_reason quoting the user. ({d.name} has no taste board yet.)")
    if st == "picked":
        return
    if level == "massing" and (st == "briefed" or "variant" in d.think):
        return
    raise ValueError(_NEXT[st] + f" ({d.name} is at stage {st!r}; {level} edits need more.)")


# ---------------------------------------------------------------- self-critique before saving

def fingerprint(d: Design) -> int:
    """Changes whenever any block of the design changes (cheap: one crc pass over the array)."""
    crc = zlib.crc32(np.ascontiguousarray(d.data).tobytes())
    return zlib.crc32("|".join(d.palette).encode(), crc)


def record_critique(d: Design, answers: list[dict]) -> dict:
    """Answer every line of the critique checklist against the pictures: {"verdict": "pass" | "fail",
    "note": what you saw}. Saving a site build needs one, recorded after the last edit, with no fails."""
    from .lint import CRITIQUE_CHECKLIST

    if len(answers) != len(CRITIQUE_CHECKLIST):
        raise ValueError(f"answer all {len(CRITIQUE_CHECKLIST)} checklist lines in order (got {len(answers)})")
    rows = []
    for line, a in zip(CRITIQUE_CHECKLIST, answers):
        verdict = str(a.get("verdict", "")).strip().lower()
        note = str(a.get("note", "")).strip()
        if verdict not in ("pass", "fail"):
            raise ValueError(f"verdict must be pass or fail, got {a.get('verdict')!r} for: {line}")
        if not note:
            raise ValueError(f"give a note (what you saw in the pictures) for: {line}")
        rows.append({"line": line, "verdict": verdict, "note": note})
    d.think["critique"] = {"answers": rows, "fingerprint": fingerprint(d)}
    fails = [r for r in rows if r["verdict"] == "fail"]
    return {"recorded": len(rows), "fails": fails,
            "next": "fix every fail, look again and record_critique again" if fails else "save_litematic"}


def require_critique(d: Design, user_override: str | None = None) -> str | None:
    """Gate save_litematic on a site build: a critique of the current blocks with no fails. user_override
    (the user's words) saves anyway and comes back as a note. Standalone designs are never gated."""
    if user_override is not None:
        if not user_override.strip():
            raise ValueError("user_override must quote the user asking to save without the critique")
        return f"saved without a clean critique because the user said: {user_override.strip()}"
    if d.terrain is None:
        return None
    crit = d.think.get("critique")
    if crit is None:
        raise ValueError("Critique first: look at contact_sheet (and journey_map), answer every critique_checklist "
                         f"line with record_critique, fix what fails, then save. ({d.name} has no critique yet.)")
    if crit["fingerprint"] != fingerprint(d):
        raise ValueError("The build changed since record_critique: look again (contact_sheet) and record_critique "
                         "again before saving.")
    fails = [r for r in crit["answers"] if r["verdict"] == "fail"]
    if fails:
        raise ValueError("Fix these before saving (or pass user_override quoting the user): "
                         + "; ".join(f"{r['line'].split(':')[0]}: {r['note']}" for r in fails))
    return None
