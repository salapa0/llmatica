"""Stress benchmark: time + peak RAM of the main tools on flat synthetic sites of growing size.

    uv run python scripts/bench.py 128 256 512 [--mem] [--out bench.md]   (--mem: peak RAM, slower)

Not a tool and not a test: a yardstick for the 1000x1000 work. Each size gets a flat grass site, a
5x5 hut with a door in the middle, an entry on the north edge, then every tool runs once.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
import tracemalloc

os.environ.setdefault("LLMATICA_OUTPUT_DIR", tempfile.mkdtemp(prefix="cm_bench_"))

from llmatica import server as srv  # noqa: E402
from llmatica.design import Box, Design  # noqa: E402

HEIGHT = 24


def site(n: int) -> str:
    name = f"bench{n}"
    d = Design.empty(name, n, HEIGHT, n)
    d.fill(Box(0, 0, 0, n - 1, 3, n - 1), "dirt")
    d.fill(Box(0, 4, 0, n - 1, 4, n - 1), "grass_block[snowy=false]")
    d.mark_as_terrain()
    srv.ws.add(d, replace=True)
    return name


def hut(name: str, n: int) -> None:
    c = n // 2
    srv.survey_site(name, image=False)
    srv.record_brief(name, purpose="bench hut", size={"width": 5, "length": 5, "storeys": 1}, arrival="north",
                     concepts=[{"opportunity": o["id"], "why": "bench"}
                               for o in srv.ws.get(name).think["survey"]["opportunities"][:1]],
                     first_reveal="roof", outlook="north", skip_variants_reason="benchmark")
    srv.edit_region(name, "walls", c - 2, 5, c - 2, c + 2, 7, c + 2, block="oak_planks")
    srv.edit_region(name, "fill", c - 2, 8, c - 2, c + 2, 8, c + 2, block="oak_planks")
    srv.set_blocks(name, [{"x": c, "y": 5, "z": c - 2, "block": "oak_door[facing=north,half=lower]"},
                          {"x": c, "y": 6, "z": c - 2, "block": "oak_door[facing=north,half=upper]"},
                          {"x": c, "y": 7, "z": c, "block": "lantern[hanging=true]"}])
    srv.entry_points(name, entries=[[c, 0]])


MEM = "--mem" in sys.argv


def timed(fn):
    if MEM:
        tracemalloc.start()
    t = time.perf_counter()
    try:
        fn()
        err = ""
    except Exception as e:  # noqa: BLE001 - the table records what broke
        err = f"{type(e).__name__}: {str(e)[:60]}"
    dt = time.perf_counter() - t
    peak = tracemalloc.get_traced_memory()[1] / 2**20 if MEM else 0.0
    if MEM:
        tracemalloc.stop()
    return dt, peak, err


def run(n: int) -> list[tuple[str, float, float, str]]:
    rows = []
    t = timed(lambda: site(n))
    rows.append(("make site", *t))
    name = f"bench{n}"
    rows.append(("survey_site", *timed(lambda: srv.survey_site(name))))
    rows.append(("build hut", *timed(lambda: hut(name, n))))
    rows.append(("walk_map", *timed(lambda: srv.walk_map(name))))
    rows.append(("lint_build", *timed(lambda: srv.lint_build(name))))
    rows.append(("build_path", *timed(lambda: srv.build_path(name, surface="dirt_path", stairs="oak_stairs",
                                                             fill="dirt"))))
    rows.append(("journey_map", *timed(lambda: srv.journey_map(name))))
    rows.append(("contact_sheet", *timed(lambda: srv.contact_sheet(name))))
    rows.append(("render_preview iso", *timed(lambda: srv.render_preview(name, "iso"))))
    rows.append(("save_litematic", *timed(lambda: srv.save_litematic(name, file_stem=name))))
    srv.ws.designs.pop(name, None)
    srv.ws.snapshots.pop(name, None)
    return rows


def main(argv: list[str]) -> None:
    out = None
    if "--out" in argv:
        i = argv.index("--out")
        out = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    sizes = [int(a) for a in argv if a != "--mem"] or [128, 256, 512]
    lines = ["| tool | " + " | ".join(f"{n}² s / MB" for n in sizes) + " |",
             "|---|" + "---|" * len(sizes)]
    results = {}
    for n in sizes:
        results[n] = run(n)
        print(f"done {n}", flush=True)
    for i, (tool, *_) in enumerate(results[sizes[0]]):
        cells = []
        for n in sizes:
            _, dt, mb, err = results[n][i]
            cells.append(f"ERR {err}" if err else f"{dt:.2f} / {mb:.0f}")
        lines.append(f"| {tool} | " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    print(table)
    if out:
        with open(out, "w", encoding="utf-8") as f:
            f.write(table + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
