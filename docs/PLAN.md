# LLMatica plan and design notes

Written 2026-12-07 for v0.1.

## How you use it

Local MCP server started by Claude Desktop on your PC (chosen over upload/download because it removes
the copy-paste step). One loop:

1. You describe the build ("medieval gatehouse, 15 wide, spruce and stone bricks, fits my 20x20 plot").
   Optionally save your plot with Litematica first so Claude can `read_site` it.
2. Claude builds with shapes and edits, then **looks** at it (iso, elevations, layer grids) and fixes what
   looks off before showing you.
3. Claude saves `gatehouse_v1.litematic` into `schematics/llmatica/`.
4. You load it in Litematica, walk around it, and say what to change. Claude snapshots, edits, shows a diff,
   saves `_v2`. Repeat until happy, then build (by hand or with the printer).

Fallback without the MCP: upload/download `.litematic` files in a normal chat.

## Terrain first (added 2026-12-07)

The user never builds on flat ground. A loaded site keeps its blocks as a separate terrain layer; every
edit after that is the build (`data != terrain`). That gives: renders with the terrain greyed out, a diff
against the original ground, a shopping list of only what to place, and two export modes (merged site +
build, or build only). Ground analysis ignores trees and plants and flags water and clipped captures.

26.3 changed how block states are stored (`{id, properties}` or a bare string instead of
`{Name, Properties}`). Found in the user's own region files. `.litematic` read handles every shape; write
uses the 26.3 shape by default and `calibrate_versions` detects what Litematica actually writes.

## Architecture

```
server.py        MCP tools (mcp SDK 2.x MCPServer, stdio)
workspace.py     open designs, undo stacks, snapshots, file locations, _vN naming
design.py        Design = numpy uint32 array (x, y, z) of palette indices + palette of block strings
shapes.py        parametric generators
render.py        Pillow renders: iso / top / elevations / slices / diff
litematic_io.py  .litematic read/write with nbtlib + numpy; multi-region files merged into one design
blocks.py        block-string parsing/normalising, approximate preview colours
versions.py      version stamps written into files
```

Why a dense numpy array: setting blocks one at a time in Python is slow on big plots. The file format
(gzipped NBT, palette + bit-packed block states) is read and written directly with nbtlib and numpy; litemapy
is only an optional cross-check in the tests.

## Version stamps (the risky part)

Files must carry the stamps of the Minecraft and Litematica they are for; older stamps make Litematica run
data fixers on them. We stamp:

- `MinecraftDataVersion` = **5023**, read from a 26.3 world's `level.dat`.
- `Version` = 7, `SubVersion` = 1, legacy `{Name, Properties}` palettes: confirmed from a file Litematica
  0.29.2 saved on 26.3. `calibrate_versions` re-reads them from a real file for other versions.

## Known limits in v0.1

- Block entities (chest contents, sign text, banners' patterns) and entities are dropped when a file is
  loaded and re-saved. Generated designs have none, so this only matters for `read_site` captures.
- Block names are not validated against 26.3's registry. A typo makes a block Litematica shows as missing.
- `render_preview`/`render_sheet` use flat colours by name and full cubes. The eye renders (`render_eye`,
  `contact_sheet`) use the client jar's texture colours and real stair/slab/door/trapdoor shapes; plants,
  panes, fences, walls and lanterns are still see-through full cubes there.
- Designs live in memory for the Claude Desktop session. Save to keep them; `read_site` to reopen.
- Max 512 per axis; renders are capped near 1024 px.

## Brainstorm / roadmap

Near term
- Confirm the format version with a real 26.3 file; add a test fixture from it.
- Block registry for 26.3 (from the game's data generator report) to validate names and properties and
  power autocomplete in `block_info`.
- Better stair handling: auto `shape` for corners, upside-down eaves, slab roofs.
- More generators: windows/doors cut-outs, spiral stairs, walls with crenellations, round towers with
  conical roofs, bridges, terrain-following foundations.
- Site analysis from a capture: heightmap, slope, water/trees, a "flatten needed" report.

Visualisation
- Textured renders using the vanilla texture atlas (needs the user's client jar; read-only).
- Cutaway iso (hide everything above y), per-material highlighting, block-count shopping list with
  stacks/shulkers.

Workflow
- Auto-save a PNG preview beside each `_vN.litematic` so the user can flip through versions.
- Placement origin helper: tell the user exact coords to place the schematic on the plot.
- Optional local web viewer (three.js) for rotating the model, later.
- Material budget mode: "use only what's in this chest list".
