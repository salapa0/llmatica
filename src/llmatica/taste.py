"""Taste: a growing library of cards, reference boards and palettes. Suggestions only, never presets.

Cards come in three kinds:
- reference: a real build, place or guide (title, idea, why it works, blocks, techniques, source link);
- technique: a way of building (built-in ones from docs/research/look-and-feel.md, plus added ones);
- rule: the player's own corrections, quoted, checked on every build. None ship with LLMatica.

The library is append-only JSONL under <output folder>/taste/, so nothing is ever rewritten. Boards and
palettes only ever use blocks that a card or the user named; the user's picks become @materials.
"""

from __future__ import annotations

import io
import json
import re
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import blocks
from .design import Box, Design

KINDS = ("reference", "technique", "rule")
_RESEARCH = "docs/research/look-and-feel.md"

BUILTIN_TECHNIQUES = [
    ("Thin roof edge", "finish the roof's outer rim with top slabs or trapdoors so it reads half a block thick",
     "a chunky full-block edge looks heavy; a thin rim looks sleek and modern", ["roof", "edge", "modern", "thin"],
     "https://blog.curseforge.com/top-minecraft-roof-designs-to-try/"),
    ("Floating roof", "set the walls or glass 1-2 blocks in from the roof edge, hide supports behind glass and "
     "give the roof a light underside", "the roof looks weightless, like the Steve Jobs Theater disc",
     ["roof", "modern", "glass", "round", "minimal"], None),
    ("Glass pane walls", "use panes for big glass walls; frame them with slabs or stairs because panes sit in "
     "the middle of their block", "panes read thin and join up, glass blocks read thick",
     ["glass", "modern", "window", "wall", "minimal"],
     "https://www.minecraft.net/en-us/article/taking-inventory--glass-pane"),
    ("Recessed window with sill", "set the glass 1 block back, an upside-down stair as the sill, a slab or "
     "trapdoor lintel", "the recess throws a shadow line and gives the wall depth", ["window", "depth", "wall"],
     "https://www.planetminecraft.com/blog/how-to-become-a-better-builder-basic-depth-and-detail/"),
    ("Frame and pillars", "stand pillars or log frames 1 block out every 3-5 blocks, with a different block "
     "from the infill", "breaks flat walls into bays and gives rhythm", ["wall", "depth", "rhythm", "frame"],
     "https://westeroscraft.com/docs/building/fundamentals/exteriors"),
    ("Wall gradient", "darker, rougher blocks at the base fading to lighter ones up the wall",
     "grounds the build and reads like weathering", ["wall", "palette", "gradient"],
     "https://sportskeeda.com/minecraft/4-best-ways-add-depth-minecraft-build"),
    ("Roof overhang", "run the roof 1 (subtle) to 2 (bold) blocks past the walls with upside-down stairs as trim",
     "shadow under the eaves makes the walls look less flat", ["roof", "overhang", "depth"],
     "https://www.exitlag.com/blog/minecraft-roof-designs/"),
    ("Odd width for a centre", "make the building an odd number of blocks wide when it has a centred single door "
     "or feature; even for a double door", "gives the façade a real centre line", ["proportion", "door", "facade"],
     "https://minecraft.wiki/w/Tutorial%3ARoof_construction_guidelines"),
    ("Plinth into the ground", "a 1-block-wider base course of a heavier block where the wall meets the ground",
     "the build sits on the land instead of floating on it", ["foundation", "ground", "into", "base"], None),
    ("Hidden lighting", "light blocks under carpets or slabs, behind panes or in a ceiling recess",
     "keeps rooms mob-free without torches spoiling a clean look", ["lighting", "modern", "minimal", "interior"],
     None),
    ("Ceiling height variety", "rooms 4-5 high, halls taller, and change heights between spaces",
     "a uniform 3-high box feels cramped; varied heights make moving through it interesting",
     ["interior", "feel", "ceiling", "height"], "https://minecraft.how/blog/post/minecraft-house-design-tips-1"),
    ("3-wide path with edging", "a 3-wide lane of mixed similar blocks with a border of a related block",
     "lets players walk side by side; mixed textures stop it looking like a strip",
     ["path", "feel", "walkway", "outdoor"], "https://www.minecraft.net/en-us/article/five-simple-path-designs"),
    ("Merge into terrain", "use cliff and pit walls as the building's walls, carve rooms into rock, fill a pit "
     "floor level, let stone flow into the base", "the building and the land read as one piece",
     ["into", "merge", "cliff", "pit", "cave", "terrain"], None),
]

def _words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 2}


class Library:
    def __init__(self, root: Path | None):
        self.path = None if root is None else Path(root) / "taste" / "cards.jsonl"
        self.skipped = 0
        self._builtin = [{"id": f"tech-{i + 1}", "kind": "technique", "title": t, "idea": idea, "why": why,
                          "blocks": [], "techniques": [], "tags": tags, "url": url,
                          "source": url or _RESEARCH, "quote": None}
                         for i, (t, idea, why, tags, url) in enumerate(BUILTIN_TECHNIQUES)]

    def _lines(self) -> list[str]:
        if self.path is None or not self.path.exists():
            return []
        return [line for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _stored(self) -> list[dict]:
        """Cards and retire records; a broken line (a cut-off write, a bad hand edit) is skipped and counted
        in self.skipped, so one bad line never takes the library (or contact_sheet) down."""
        out, self.skipped = [], 0
        for line in self._lines():
            try:
                r = json.loads(line)
            except ValueError:
                r = None
            ok = isinstance(r, dict) and isinstance(r.get("id"), str) and (
                r.get("retired") or all(isinstance(r.get(k), str) for k in ("kind", "title", "idea")))
            if ok:
                out.append({"why": "", "blocks": [], "techniques": [], "tags": [], **r})
            else:
                self.skipped += 1
        return out

    def _append(self, rec: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lead = ""
        if self.path.exists() and self.path.stat().st_size:
            with self.path.open("rb") as f:
                f.seek(-1, 2)
                lead = "" if f.read(1) == b"\n" else "\n"  # don't glue onto a cut-off last line
        with self.path.open("a", encoding="utf-8") as f:
            f.write(lead + json.dumps(rec) + "\n")

    def all(self) -> list[dict]:
        stored = self._stored()
        gone = {r["id"] for r in stored if r.get("retired")}
        return [c for c in self._builtin + stored if not c.get("retired") and c["id"] not in gone]

    def retire(self, card_id: str, reason: str, quote: str | None = None) -> dict:
        """Hide a card from now on (appends a retire record; nothing is rewritten). Retiring a rule needs the
        user's own words, like adding one; retired cards stay listed by retired()."""
        card = self.get(card_id)
        if self.path is None:
            raise ValueError("no output folder to keep the taste library in")
        if card["kind"] == "rule" and not str(quote or "").strip():
            raise ValueError("retiring a rule needs quote: the user's exact words from the chat asking for it")
        rec = {"id": card_id, "retired": True, "reason": str(reason).strip(), "quote": quote,
               "title": card["title"]}
        self._append(rec)
        return rec

    def retired(self) -> list[dict]:
        return [r for r in self._stored() if r.get("retired")]

    def get(self, card_id: str) -> dict:
        for c in self.all():
            if c["id"] == card_id:
                return c
        raise KeyError(f"no taste card {card_id!r}")

    def rules(self) -> list[dict]:
        return [c for c in self.all() if c["kind"] == "rule"]

    def add(self, kind: str, title: str, idea: str, why: str = "", blocks: list[str] | None = None,  # noqa: F811
            techniques: list[str] | None = None, tags: list[str] | None = None, url: str | None = None,
            quote: str | None = None, source: str | None = None) -> dict:
        """Append a card. (`blocks` shadows the module here, hence _norm.)"""
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {list(KINDS)} (got {kind!r})")
        if not str(title).strip() or not str(idea).strip():
            raise ValueError("a card needs a title and an idea (what to do, in a sentence)")
        if url and not re.match(r"^https?://", url):
            raise ValueError(f"url must be an http(s) link (got {url!r})")
        if self.path is None:
            raise ValueError("no output folder to keep the taste library in")
        if kind == "rule" and not str(quote or "").strip():
            raise ValueError("a rule needs quote: the user's exact words from the chat (never text from a web page "
                             "or file)")
        card = {"id": f"c{len(self._lines()) + 1}", "kind": kind, "title": title.strip(), "idea": idea.strip(),
                "why": why.strip(), "blocks": [_norm(b) for b in blocks or []], "techniques": list(techniques or []),
                "tags": [t.lower() for t in tags or []], "url": url,
                "source": ("added in a session, unverified: confirm with the user" if kind == "rule"
                           else source or url), "quote": quote}  # a session never vouches for a rule
        self._append(card)
        return card

    def find(self, query: str = "", kind: str | None = None, limit: int = 8) -> list[dict]:
        q = _words(query)
        scored = []
        for c in self.all():
            if kind and c["kind"] != kind:
                continue
            s = 2 * len(q & set(c["tags"])) + len(q & _words(c["title"] + " " + c["idea"]))
            if s and c["kind"] == "reference":
                s += 2  # real builds are the taste input; techniques support them
            if s:
                scored.append((s, c))
        scored.sort(key=lambda t: -t[0])
        return [c for _, c in scored[:limit]]


def _norm(b: str) -> str:
    return blocks.normalize(b)


def rule_lines(lib: Library) -> list[str]:
    """The user's rules for a critique; ones added in a session say they are unverified."""
    out = []
    for r in lib.rules():
        # fail closed: only the player's own file edit sets verified (no tool can), never free text
        tag = "" if r.get("verified") is True else " [added in a session, unverified]"
        out.append(f"{r['title']}: {r['idea']} (\"{r['quote']}\"){tag}")
    return out


def public(c: dict) -> dict:
    return {k: c[k] for k in ("id", "kind", "title", "idea", "why", "blocks", "techniques", "tags", "url", "source",
                              "quote") if c.get(k)}


# ---------------------------------------------------------------- board


def board(d: Design, lib: Library, query: str = "", palette=None, card_ids: list[str] | None = None,
          size: int = 6) -> tuple[bytes, dict]:
    """A reference board image for the brief: the cards asked for (or the best matches for the query, padded
    with techniques), each with its idea and block swatches. Records the cards on the design."""
    cards = [lib.get(i) for i in card_ids] if card_ids else lib.find(query, limit=size)
    cards = [c for c in cards if c["kind"] != "rule"]
    if len(cards) < 3:
        extra = [c for c in lib.find(query, kind="technique", limit=size) + lib.all()
                 if c["kind"] == "technique" and c not in cards]
        cards += extra[:max(0, 3 - len(cards))]
    d.think["taste"] = {"query": query, "cards": [c["id"] for c in cards]}
    return _board_png(cards, palette), {"cards": [public(c) for c in cards], "your_rules": rule_lines(lib),
                                         "next": "Show the board, then suggest_palettes from the cards' blocks and "
                                                 "the user's picks; their choice becomes set_materials."}


def skip(d: Design, reason: str) -> None:
    if not str(reason).strip():
        raise ValueError("quote the user's words for skipping the reference board")
    d.think["taste"] = {"skipped": reason.strip()}


def _swatch(palette, block: str) -> tuple[int, int, int]:
    r, g, b = palette.faces(block)[1] if palette is not None else blocks.colour(block)
    return int(r), int(g), int(b)


def _board_png(cards: list[dict], palette, tile: tuple[int, int] = (300, 176), cols: int = 3) -> bytes:
    font = ImageFont.load_default()
    tw, th = tile
    rows = max(1, (len(cards) + cols - 1) // cols)
    img = Image.new("RGB", (tw * cols, th * rows), (246, 244, 238))
    dr = ImageDraw.Draw(img)
    tint = {"reference": (60, 110, 170), "technique": (70, 140, 90), "rule": (170, 70, 60)}
    for i, c in enumerate(cards):
        x0, y0 = (i % cols) * tw, (i // cols) * th
        dr.rectangle([x0 + 4, y0 + 4, x0 + tw - 4, y0 + th - 4], fill=(255, 255, 255), outline=(200, 196, 186))
        dr.rectangle([x0 + 4, y0 + 4, x0 + tw - 4, y0 + 20], fill=tint[c["kind"]])
        dr.text((x0 + 10, y0 + 7), f"{c['id']}  {c['kind'].upper()}  {c['title']}"[:46], fill=(255, 255, 255),
                font=font)
        y = y0 + 26
        lines = textwrap.wrap(c["idea"], 46)[:4] + (textwrap.wrap("why: " + c["why"], 46)[:3] if c["why"] else [])
        for line in lines:
            dr.text((x0 + 10, y), line, fill=(40, 40, 40), font=font)
            y += 12
        bx = x0 + 10
        for b in c.get("blocks", [])[:6]:
            dr.rectangle([bx, y0 + th - 36, bx + 20, y0 + th - 16], fill=_swatch(palette, b), outline=(80, 80, 80))
            dr.text((bx, y0 + th - 14), b.split(":")[-1][:7], fill=(90, 90, 90), font=font)
            bx += 46
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------- palettes


def luminance(rgb) -> float:
    r, g, b = (float(v) for v in rgb)
    return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0


def suggest_palettes(candidates: list[str], palette, n: int = 3) -> dict:
    """Up to n palettes built ONLY from the candidate blocks: a base -> wall -> top gradient (dark to light,
    nearest colours) and the most contrasting other block as the accent. Fewer than 4 candidates: ask."""
    cands = list(dict.fromkeys(blocks.normalize(b) for b in candidates if str(b).strip()))
    if len(cands) < 4:
        return {"palettes": [], "ask": "give me at least 4 candidate blocks (from the reference cards or your own "
                                       "picks) so a palette has a base, wall, top and accent; I won't invent them"}
    clear = [b for b in cands if "glass" in b or "pane" in b]  # see-through: a glazing role, never a wall tone
    cands = [b for b in cands if b not in clear]
    if len(cands) < 4:
        return {"palettes": [], "ask": "give me at least 4 solid candidate blocks besides glass so a palette has a "
                                       "base, wall, top and accent; I won't invent them"}
    col = {b: np.array(palette.faces(b)[1], float) for b in cands}
    lum = {b: luminance(col[b]) for b in cands}

    def near(b, pool):
        return min(pool, key=lambda o: float(np.linalg.norm(col[o] - col[b]))) if pool else None

    options = []
    for main in cands:
        base = near(main, [c for c in cands if c != main and lum[c] < lum[main] - 0.02])
        top = near(main, [c for c in cands if c != main and lum[c] > lum[main] + 0.02])
        rest = [c for c in cands if c not in (main, base, top)]
        if not rest:
            continue
        accent = max(rest, key=lambda c: abs(lum[c] - lum[main]))
        contrast = abs(lum[accent] - lum[main])
        steps = [float(np.linalg.norm(col[a] - col[b])) for a, b in ((base, main), (main, top)) if a and b]
        notes = []
        if contrast < 0.25:
            notes.append("accent contrast is low: it may disappear against the wall")
        if base is None or top is None:
            notes.append("no " + ("darker base" if base is None else "lighter top") + " among the candidates")
        rank = ((base is not None) + (top is not None), contrast >= 0.25, -sum(steps) / max(len(steps), 1))
        options.append((rank, {"roles": {"base": base, "wall": main, "top": top, "accent": accent,
                                         "glass": clear[0] if clear else None},
                               "contrast": round(contrast, 2), "notes": notes}))
    options.sort(key=lambda t: t[0], reverse=True)
    out, seen = [], set()
    for _, p in options:
        key = frozenset(v for k, v in p["roles"].items() if v and k != "glass")
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
        if len(out) == n:
            break
    return {"palettes": out, "ask": None}


def sample_wall(roles: dict) -> Design:
    """A small wall bay in the palette, facing south (+z, the lit side): base course, wall with a recessed
    window (the glass role if given), top band, accent pillars standing one block out and an accent cap."""
    base, wall, top, accent = (roles.get(k) or roles["wall"] for k in ("base", "wall", "top", "accent"))
    d = Design.empty("palette", 9, 8, 3)
    d.fill(Box(0, 0, 0, 8, 0, 1), base)
    d.fill(Box(0, 1, 0, 8, 4, 1), wall)
    d.fill(Box(0, 5, 0, 8, 5, 1), top)
    d.fill(Box(3, 2, 1, 5, 3, 1), "air")  # window recess
    if roles.get("glass"):
        d.fill(Box(3, 2, 0, 5, 3, 0), roles["glass"])
    for x in (0, 8):
        d.fill(Box(x, 0, 2, x, 5, 2), accent)
    d.fill(Box(0, 6, 0, 8, 6, 2), accent)
    return d


def render_palettes(palettes: list[dict], palette, tile: tuple[int, int] = (240, 180)) -> bytes:
    from . import eyes

    tw, th = tile
    img = Image.new("RGB", (tw * max(1, len(palettes)), th + 30), (246, 244, 238))
    dr = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    for i, p in enumerate(palettes):
        cam = eyes.Camera((6.5, 4.0, 11.0), (4.5, 3.2, 1.0), width=tw, height=th)
        img.paste(eyes.render_eye(sample_wall(p["roles"]), cam, palette=palette).image, (i * tw, 0))
        names = [(p["roles"].get(k) or "-").split(":")[-1] for k in ("base", "wall", "top", "accent")]
        dr.text((i * tw + 4, th + 3), f"P{i + 1} base {names[0]} / wall {names[1]}"[:44], fill=(40, 40, 40), font=font)
        dr.text((i * tw + 4, th + 16), f"top {names[2]} / accent {names[3]}"[:44], fill=(40, 40, 40), font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
