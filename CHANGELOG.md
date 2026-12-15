# Changelog

## 1.2.0 (2026-12-15)

**Claudematica is now LLMatica** (LLM + Litematica). It works with any MCP client, and "Claude" is
Anthropic's trademark.

### Changed
- Package and command `llmatica`; settings `LLMATICA_*`; new installs write to `<schematics>/llmatica/`.
- `.litematic` files are written by LLMatica itself (nbtlib + numpy), matched field for field against
  litemapy's output in a test. litemapy (GPL-3.0) is no longer a runtime dependency, so every runtime
  dependency is MIT or BSD. It stays only as an optional cross-check in the tests.
- `nbtlib` is now declared (it had only come in through litemapy).
- New README with a quick start, a walkthrough and the full tool reference, plus a project page (`docs/`).

### Kept working from 1.x
- The `claudematica` command (an alias), `CLAUDEMATICA_*` settings, an existing
  `<schematics>/claudematica/` folder (saves, rules, preferences) and its calibration file.

## 1.1.0 (2026-12-15)

Neutral by default: Claudematica no longer carries one player's taste. Clone it and tune it.

### Changed
- **No built-in player rules.** The six rules that shipped in 1.0 were one player's corrections. A fresh
  taste library has only the sourced technique cards; your rules come from your own `taste/cards.jsonl`.
- **No site lean by default.** score_variants used to prefer building INTO the site; now it recommends
  on the scores unless you set `site_bias`.
- The server instructions are filled in from your preferences instead of fixed taste.

### Added
- `preferences.toml` in the output folder: `site_bias`, `extras`, `walkway_min`, `ceiling_min`,
  `hall_ceiling`, `path_width`, `lint_off`. A broken file never stops the server.
- `preferences` tool: the settings in force, their file, and an example.
- MIT license.

## 1.0.0 (2026-12-15)

The first full release: Claude designs builds onto your real terrain, thinks the way a builder does before
it places anything, checks the result from a player's eyes, and hands over a schematic plus a build note.

### Read the site
- `read_site` (your `.litematic` capture) and `read_world_region` / `list_worlds` (straight from a save,
  read-only, copied to temp first). The terrain stays as its own layer under the build.
- `site_features` / `survey_site`: pits, cliffs, overhangs, caves, flats and water, lettered on a map and
  turned into build opportunities (into the pit, into the cliff, on top).
- `entry_points`, `walk_map`: where players arrive and where they can actually walk.
- Handles plots up to 1000 wide.

### Think before building
- A gate: on a site, rough edits are refused until the survey, scope, brief and taste board are done, and
  detail passes, roofs, variation and paths until a massing is picked. Unconfirmed entries are a warning.
  Every refusal names the next step, including the "just build it" skip route.
- `record_scope` and `record_brief`: the request played back, then purpose, arrival, first reveal,
  outlook and concepts.
- Taste library: `add_taste_card`, `find_taste_cards`, `retire_taste_card`, `reference_board`,
  `suggest_palettes`.
- `massing_variant`, `score_variants`, `pick_variant`: block-outs scored on how much they merge with the
  terrain, daylight, access and floor area. The recommendation passes over dark variants, and a pick is
  refused if the variant changed after it was sketched.
- No style presets anywhere: every block is your choice or an `@material`.

### Build
- `edit_region`, `set_blocks`, `generate_structure`, `prepare_foundation`, `place_design`.
- `detail_pass` (frame, windows, door, band, floors, flat roof, relief, pilasters, ledge, corbels, beams,
  braces, eaves), `build_roof` (gable, hip, shed, dormer), `vary_blocks` (mix, weather, scatter).
- Windows can keep the wall centre clear on chosen sides only.
- `build_path`: graded walkways 1–9 wide (3 by default), to the door, a column or a spot.

### Look and check
- Eye-level renders with the real 26.3 block colours and shapes, `contact_sheet` (six player views),
  `journey_map` (the walk and its five moments, following the built path).
- `lint_build`:
  - Broken things: floating blocks, falling blocks, stairs to nowhere, doors with no landing, windows into
    the ground, dark spots, unreachable doors and rooms.
  - Comfort: cramped walks and low ceilings.
  - Finish: panes that bend at a post, uneven overhangs, door symmetry, thresholds, bare covered floor,
    raw terrain seams.
  - The architecture rulebook: one plain box, bay rhythm, base course, forecourt, prospect-refuge,
    compress then release.
- `record_critique`: honest pass/fail answers to the critique checklist, tied to the exact blocks they
  judged.

### Hand over
- `save_litematic` writes `<name>_vN.litematic` (never overwrites) with the calibrated 26.3 stamps.
  Beside it go `<name>_vN.handoff.md` (where to place it, shopping list, build order) and, for whole
  (uncropped) site builds, `<name>_vN.state.json` (plus `<name>_vN.site.npz` for sites read from a world).
  The writer opens files exclusively, and a version number with any file left over is skipped.
- A site build saves only after a clean critique of its current blocks, or when you wave it through.
- `resume_design` picks a saved site build back up in a new chat.
- `version_info` reports the running release.

### Fixed in the 1.0 audit
- A site build could only be saved once: saving joined panes and fences in the live design, so the
  critique no longer matched. Joins now happen in the exported copy.
- Sites read from a world save had no state file, so they could not be resumed.
- Made-up block ids (`notablock`, `oak_plank`) were saved into files; they are now refused with a
  "did you mean" hint, checked against the client jar's block list.
- Reading a site (or resuming) under the name of an open design silently dropped its work; it now needs
  `replace=True`.

### Known limits
- Block *states* are not checked yet (`oak_stairs[facing=up]` is accepted), only block ids.
- No 1.0 file has been printed in-game yet.
- The architecture rules are info-level hints, not blockers.
- Furniture is not placed by any pass yet.

## 0.1.0 (2026-12-07)
- First MCP server: designs in memory, primitives, iso/top/elevation previews, versioned `.litematic`
  saves into Litematica's schematics folder.
