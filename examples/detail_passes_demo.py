"""Boxy house -> detailed house, using only the MCP tools (the same calls Claude makes).

Run:  python examples/detail_passes_demo.py [out_dir]
Writes before/after iso renders and a .litematic. Every block below is a choice made for this demo
through @materials, not a built-in style: swap any of them and rerun.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path


def main(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("LLMATICA_SCHEMATICS_DIR", tempfile.mkdtemp())
    from llmatica import server as s

    def call(tool: str, **args):
        r = asyncio.run(s.mcp.call_tool(tool, args))
        if getattr(r, "isError", False):
            raise RuntimeError(r.content[0].text)
        return r

    def png(r, path: Path) -> None:
        import base64

        path.write_bytes(base64.b64decode(r.content[0].data))

    name = "house"
    call("new_design", name=name, width=21, height=20, length=17)
    call("set_materials", name=name, materials={
        "wall": "white_terracotta", "timber": "dark_oak_log", "stone": "cobblestone",
        "roof": "dark_oak_stairs", "roofslab": "dark_oak_slab", "trim": "spruce_stairs",
        "glass": "white_stained_glass_pane", "shutter": "spruce_trapdoor", "door": "spruce_door",
    })
    # boxy start: plinth + hollow walls + floor
    shell = dict(x=3, y=1, z=3, width=15, height=8, length=11)
    call("edit_region", name=name, action="fill", x1=3, y1=0, z1=3, x2=17, y2=0, z2=13, block="@stone")
    call("edit_region", name=name, action="walls", x1=3, y1=1, z1=3, x2=17, y2=8, z2=13, block="@wall")
    call("snapshot", name=name, label="boxy")
    png(call("render_preview", name=name, view="iso"), out_dir / "detail_before.png")

    def p(pass_name: str, **params):
        return json.loads(call("detail_pass", name=name, pass_name=pass_name, shell=shell,
                               params=params).content[0].text)

    p("relief", block={"@stone": 3, "mossy_cobblestone": 1}, depth=1, y_start=1, y_end=2, seed=4)
    p("frame", block="@timber", spacing=4, top_beam=True)
    p("beams", block="@timber", ys=[3])
    p("braces", block="spruce_stairs", spacing=4, height=1, y_start=7, kind="knee", sides="north,south")
    p("windows", block="@glass", width=2, height=2, y_offset=3, spacing=2, margin=1, depth=1,
      shutters="@shutter", sill="@trim", sides="all")
    p("door", side="south", block="@door", step="@trim", canopy="@trim", depth=1)
    p("eaves", y=8, block="@trim", depth=1, underside="spruce_stairs")
    call("build_roof", name=name, kind="gable", params=dict(
        x=3, y=9, z=3, width=15, length=11, stairs="@roof", axis="x", overhang_eave=1, overhang_gable=1,
        ridge="@roofslab", gable_fill="@wall", underside="spruce_stairs", barge="@trim"))
    call("vary_blocks", name=name, action="mix", params=dict(
        targets=["@wall"], palette={"@wall": 6, "smooth_sandstone": 1}, mode="noise", scale=3, seed=7))
    call("vary_blocks", name=name, action="scatter", box=[0, 0, 0, 20, 4, 2], params=dict(
        block="vine", on=["@stone", "mossy_cobblestone"], chance=0.15, side="north", seed=2))

    png(call("render_preview", name=name, view="iso"), out_dir / "detail_after.png")
    png(call("render_preview", name=name, view="south"), out_dir / "detail_after_south.png")
    saved = json.loads(call("save_litematic", name=name, file_stem="detail_demo").content[0].text)
    diff = json.loads(call("diff_designs", name=name, before="boxy", image=False).content[0].text)
    print(json.dumps({"saved": saved["saved"], "changed_blocks": diff["changed"]}, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "docs"))
