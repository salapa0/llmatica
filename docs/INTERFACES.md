# Shared interfaces (for parallel work on PR 1's branch)

Keep these stable; extend rather than rename.

## Design (`design.py`)
- `Design.data`: numpy uint32 `(width_x, height_y, length_z)` of indices into `Design.palette` (list of
  normalised block strings, index 0 is always `minecraft:air`). Coordinates: x = east, y = up, z = south.
- `Design.index_of(block) -> int`, `Design.set(x, y, z, block)`, `Design.get(x, y, z) -> str`,
  `Design.fill(Box, block, mode)`, `Design.place_mask(mask, block, origin, only_air)`, `Design.in_bounds`.
- `Design.resolve(block) -> str`: normalises and expands `@name` user materials (`Design.materials`).
  **Always go through `resolve`/`index_of`/`set`** so `@materials` work everywhere.
- `Design.terrain`: optional uint32 array, same shape, the untouched site (same palette). The build =
  cells where `data != terrain` (`changed_mask()`, `build_view()`, `build_summary()`, `terrain_view()`).
  Anything that loads ground (world reader, read_site) returns a Design and calls `mark_as_terrain()`.
- `Design.world_origin`: optional `(x, y, z)` world coordinate of design cell (0, 0, 0). `resize()` keeps
  it and the terrain consistent.
- `Design.materials`: the user's own `{name: block}`; `@name` resolves in every block argument. No presets.
- `terrain.py`: `heightmap(d)` (site layer, ignores vegetation/fluids), `analyze`, `ground_under`,
  `find_spots`, `prepare_foundation`, `paste`. Generators accept `"y": "ground"` via the server.
- `litematic_io.export_view(d, mode, crop)`; palettes are read in any of the 26.3 / legacy shapes and
  written per `VersionStamps.palette_format` ("legacy" = {Name, Properties}, the default and what
  Litematica 0.29.2 on 26.3 writes; "modern" = {id, properties}). `save` opens the file exclusively and
  raises FileExistsError rather than overwrite.
- Designs opened through the server carry `known` (vanilla block ids from the client jar's blockstates);
  `index_of` refuses a new block id outside it. Files loaded as they are (`known=None`) are not checked.

## Details (owned by the detail-passes thread)
- `details.py`: `Shell(x, y, z, width, height, length)` = outer wall box; `orient(d, block, outward_side, role)`,
  `styled(...)`, `pick(d, spec, rng)` (block | @material | {block: weight}); passes `frame`, `windows`, `band`,
  `door`, `floors`, `flat_roof`. `details.hip_roof` is the old draft; use `roofs.hip_roof`.
- `walls.py`: `relief`, `pilasters`, `ledge`, `corbels`, `beams`, `braces` (all take `(d, shell, ...)`).
- `roofs.py`: `gable_roof`, `hip_roof`, `shed_roof`, `eaves`, `dormer`, plus `fix_stair_shapes(d, cells)`
  for vanilla stair corner shapes. `shapes.gable_roof` is unchanged.
- `variation.py`: `mix`, `weather`, `scatter`, `preview_mix_stats` (take `(d, Box | None, ...)`).
- `passes.py`: registry behind the MCP tools `detail_pass`, `build_roof`, `vary_blocks`, `pass_help`.
  New passes: add the function to a table there and it becomes callable and documented.

## World reading (owned by the world-reader thread)
Verified on the user's real save (read-only copy), 2026-12-07:
- 26.3 layout: `<world>/dimensions/minecraft/overworld/region/r.X.Z.mca` (NOT `<world>/region`).
- Chunk NBT: DataVersion 5023, Status `minecraft:full`, `yPos` -4, `sections[]` with `Y`, `block_states`
  {`palette`, `data`: LongArray}, `biomes`. Compression type 2 (zlib) seen.
- 26.3 palette entries: plain string `"minecraft:stone"`, the same wrapped as `{"": "minecraft:stone"}`
  inside mixed lists, or `{id, properties}` (lowercase). Legacy `{Name, Properties}` still accepted.
- Packed longs: same as 1.16+ (max(4, bits) per entry, no spanning, y*256+z*16+x). Verified: decoded
  column tops match the chunk's own `WORLD_SURFACE` heightmap on 22,528 real columns.
- API: `world.read_region(world, WorldBox(x1, z1, x2, z2, y1=None, y2=None), name, dimension)` returns
  `(Design, report)`; sets `design.world_origin` and calls `design.mark_as_terrain()` when it exists.
  MCP tools: `list_worlds`, `read_world_region`. Saves dir: `LLMATICA_SAVES_DIR` or
  `<schematics_dir>/../saves`.
