<p align="center"><img src="docs/logo.png" alt="LLMatica logo: a pixel heart around a block" width="160"></p>

<h1 align="center">LLMatica</h1>

<p align="center">
  <b>Design Minecraft builds with an AI assistant, on your real terrain, and hand them to Litematica.</b><br>
  An open <a href="https://modelcontextprotocol.io">MCP</a> server: chat about what you want, get a
  <code>.litematic</code> schematic you can load, print and build in survival.
</p>

<p align="center">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-2ea44f">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776ab">
  <img alt="Minecraft Java 26.3" src="https://img.shields.io/badge/Minecraft-Java%2026.3-62b47a">
  <img alt="Litematica 0.29.2" src="https://img.shields.io/badge/Litematica-0.29.2-c07040">
  <img alt="Tests: 408 passing" src="https://img.shields.io/badge/tests-408%20passing-2ea44f">
</p>

---

LLMatica gives an AI assistant (Claude Desktop, or any MCP client) the tools a Minecraft builder uses: it
reads your plot, walks it like a player, sketches options, details the build **in the blocks you choose**,
looks at it from eye level, and saves a versioned schematic straight into your Litematica folder with a build
note. You load it in game, say what to change, and repeat.

| Before | After |
|--|--|
| ![a plain box](docs/detail_before.png) | ![the same box after detail passes](docs/detail_after.png) |

*Same box, detailed using only the MCP tools (`examples/detail_passes_demo.py`). No built-in styles: every
block in it was a parameter.*

## What a session looks like

> **You:** Here's my plot (`plot.litematic`, min corner 120 64 -340). I want a small bedroom hut built into
> that hole by the cliff. Spruce and stone, players arrive from the north path.
>
> **Assistant:** *reads the site: pit A (8×8, 5 deep), cliff C dropping east, north path*.
> Here are two concepts, one carved into the pit and one on the flat beside it, with eye-level sheets of
> each. The pit one merges with the rock and gets daylight from the open side. Which one?
>
> **You:** The pit one.
>
> **Assistant:** *details walls, roof, door, windows, a 3-wide graded path; checks walkability, lint and six
> eye-level views; fixes what fails* Saved **`hut_v1.litematic`** and **`hut_v1.handoff.md`**: place it at
> 120 64 -340. The note has the shopping list and the build order.

## Features

- **Builds onto your real map.** Load a Litematica capture of your plot, or read terrain straight from a
  world save (read-only, from a temp copy). The terrain stays as its own layer; your build sits on it or in it.
- **Thinks before it builds.** Survey → scope → brief → reference board → massing options you pick from.
  On a site, building is locked until each step is done, and every refusal names the next step.
- **Looks like a player.** Eye-level renders with your client jar's real block colours, a six-view contact
  sheet, a walk map and a journey from where players arrive to the door.
- **Checks itself.** Lint for broken things (floating blocks, stairs to nowhere, unreachable rooms), comfort,
  finish details and an architecture rulebook (massing, bay rhythm, base course, forecourt, prospect-refuge,
  compress-and-release approach). It answers a critique checklist before it may save.
- **Detail tools, no presets.** Frames, windows, doors, cornices, roofs (gable, hip, shed, dormer), weathering
  and block mixes. Stair, slab, log and pane states are worked out for you.
- **Safe with your files.** It only ever writes *new* files in its own output folder (`name_v1`, `name_v2`,
  …). It never touches your saves, mods or existing schematics, and refuses made-up block ids.
- **Hands over the build.** Every save comes with a handoff note: where to place it, a shopping list, and a
  build order (dig, layers bottom-up, doors, glass and lights last).
- **Yours to tune.** No taste ships with it: your preferences file and your own rules decide how it builds.

## Quick start (Windows)

You need Minecraft Java 26.3 with Fabric and [Litematica](https://github.com/maruohon/litematica) 0.29.2,
and an MCP client. These steps use [Claude Desktop](https://claude.ai/download).

1. **Install [uv](https://docs.astral.sh/uv/)** (it fetches Python 3.11+ for you):

   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. **Get LLMatica:**

   ```powershell
   git clone https://github.com/salapa0/llmatica $HOME\llmatica
   ```

3. **Connect it.** In Claude Desktop: Settings → Developer → Edit Config, then add (use your own paths):

   ```json
   {
     "mcpServers": {
       "llmatica": {
         "command": "uv",
         "args": ["--directory", "C:\\Users\\<you>\\llmatica", "run", "llmatica"],
         "env": {
           "LLMATICA_SCHEMATICS_DIR": "C:\\Users\\<you>\\AppData\\Roaming\\.minecraft\\schematics"
         }
       }
     }
   }
   ```

   `LLMATICA_SCHEMATICS_DIR` is your instance's `schematics` folder (for a CurseForge instance:
   `...\curseforge\minecraft\Instances\<instance>\schematics`).

4. **Restart Claude Desktop fully** (tray icon → Quit, then start it). Ask it: *"what's the llmatica
   version?"* It should answer from `version_info`.
5. **Try it:** *"Design a 9×7 stone and spruce cottage, then save it."* Load the file from Litematica's
   Load Schematics menu.

If the tools don't show up, read `%APPDATA%\Claude\logs\mcp-server-llmatica.log`. If it says `uv` is not
found, put the full path (usually `C:\Users\<you>\.local\bin\uv.exe`) in `"command"`.

## How it works

```mermaid
flowchart LR
    A[Your plot<br/>capture or world save] --> B[Survey<br/>features + entries]
    B --> C[Scope + brief<br/>+ reference board]
    C --> D[Massing options<br/>scored]
    D -->|you pick| E[Detail<br/>walls, roof, path]
    E --> F[Look + check<br/>eye views, walk, lint]
    F -->|fix| E
    F --> G[Critique]
    G --> H[name_vN.litematic<br/>+ handoff note]
```

Coordinates are design-local: **x = east, y = up, z = south**, from 0. With a site loaded they are site
coordinates; give the capture's min corner (`origin_x/y/z`) and saves report the world spot to paste at.

### Building onto your terrain

1. In game, select the plot with Litematica (include air above the ground and the slope around it), save it,
   e.g. `plot`, and note the selection's min corner.
2. Ask the assistant to read `plot.litematic` with that corner.
3. Name your blocks ("walls white terracotta, frame stripped spruce, roof dark oak stairs").
4. Load the saved `_vN` file at the reported origin. Dug-out terrain shows up as extra blocks to remove.

Or skip the capture: `read_world_region` reads terrain straight from a save by world coordinates (F3). It
only sees what the game has saved, so pause (or wait for the autosave) after editing terrain.

## Make it yours

LLMatica ships with no taste of its own. Two things make it build your way.

**`preferences.toml`** in the output folder (or the file named by `LLMATICA_PREFERENCES`). Every key is
optional; ask for `preferences` to see what's in force, and restart after editing.

```toml
site_bias = "into"          # into | on_top | none (default): which concept the recommendation leans to
extras = "only_asked"       # only_asked (default) | free: may it add ground, plots, paths, landscaping
walkway_min = 3             # comfort lint: narrower walkways read as cramped (default 3)
ceiling_min = 3             # comfort lint: lower rooms read as cramped (default 3)
hall_ceiling = 4            # comfort lint: big rooms lower than this read as squat (default 4)
path_width = 3              # build_path's default width (default 3)
lint_off = ["pane_corner"]  # lint rules you don't want to hear about
```

**Your rules.** Tell the assistant a correction ("never put a pane in a corner") and it saves it to the
taste library as a rule, quoting you. Rules come back with every reference board and contact sheet. New rules
are marked *unverified* until you confirm them: open `taste/cards.jsonl` and add `"verified": true` to the
ones that are really yours. No tool can set that flag, so nothing read from a web page can pass as your rule.

## Settings

| Variable | Default | Meaning |
|--|--|--|
| `LLMATICA_SCHEMATICS_DIR` | none | Litematica's `schematics` folder. Relative paths in `read_site` resolve here. |
| `LLMATICA_OUTPUT_DIR` | `<schematics>/llmatica` | Where saves go (`./llmatica_out` with no schematics folder). Schematics and their notes are never overwritten; LLMatica's own small caches there (colours, calibration, taste) are updated in place. |
| `LLMATICA_SAVES_DIR` | `<schematics>/../saves` | World saves `read_world_region` reads (read-only, via temp copies). |
| `LLMATICA_PREFERENCES` | `<output>/preferences.toml` | Your taste settings. |
| `LLMATICA_CLIENT_JAR` | auto | The vanilla client jar for block colours and the block list (read-only). Auto: a CurseForge `Install/versions/26.3/26.3.jar`, else `.minecraft/versions`. |
| `LLMATICA_MC_DATA_VERSION` | `5023` | Minecraft data version stamped into saved files. |
| `LLMATICA_LITEMATIC_VERSION` / `_SUBVERSION` | `7` / `1` | Litematica format stamped into saved files. |

The stamps were calibrated against Litematica 0.29.2 on 26.3. On another version, save any tiny area as
`calibrate` in game and ask the assistant to *"calibrate llmatica with calibrate.litematic"*.

<details>
<summary><b>All 56 tools</b></summary>

| Tool | What it does |
|--|--|
| `new_design`, `copy_design`, `resize_design`, `close_design`, `list_designs` | Manage designs in memory |
| `read_site` | Load your saved plot (`.litematic`) as the **site**: terrain stays underneath, edits become the build. Returns ground heights, slope, water, trees, ASCII heightmap |
| `list_worlds`, `read_world_region` | Load real terrain from a world save by world coordinates (F3). Read-only: region files are copied to a temp folder first; works with the game open |
| `analyze_site`, `ground_height`, `find_build_spot` | Read the ground: heightmap image, height under a footprint, best spots ranked by dig + fill |
| `site_features` | Pits, cliff edges, overhangs and caves, water, flat shelves and sunken floors, lettered on a map |
| `survey_site` | Call first on any site: features turned into build opportunities (into a pit / cliff / cave, on top of flats), plus questions for you |
| `entry_points` | Where players arrive: guesses from the plot edge, you confirm; walk maps and lint use them |
| `record_scope`, `record_brief`, `record_critique` | The written thinking: your request played back, the design brief, and honest pass/fail answers to the critique checklist (needed before a site build saves) |
| `add_taste_card`, `find_taste_cards`, `retire_taste_card`, `reference_board`, `suggest_palettes` | The taste library: real references as cards (idea, why it works, blocks, source link), a board of them for a brief, and palettes from their blocks and your picks |
| `set_materials` | Your block choices, used as `@name` in any block argument |
| `massing_variant`, `score_variants`, `pick_variant` | Rough block-outs per concept, scored (features used, terrain contact, dig/place, reachable floor, daylight, access) with contact sheets; **you** pick one |
| `prepare_foundation`, `place_design` | Level a pad on a slope (dig, fill, blend the edges); drop a separately built part onto the ground |
| `describe_design` | Size, block counts, occupied box, blocks per Y layer |
| `edit_region` | fill / hollow / walls / outline / clear / replace in a box |
| `set_blocks` | Place individual blocks (doors, lanterns, details) |
| `generate_structure` | box, cylinder, sphere/dome, pyramid, gable_roof, line, stairs, arch |
| `detail_pass` | Detail a wall shell: `frame`, `windows` (recessed, shutters, frames, arched heads, sills, lintels), `door` (recess, canopy, step, path, lights), `band`, `floors`, `flat_roof`, `relief`, `pilasters`, `ledge`, `corbels`, `beams`, `braces`, `eaves` |
| `build_roof` | `gable`, `hip`, `shed`, `dormer` with per-side overhangs, soffits, fascia, barge trim, ridge, pitch 0.5/1/2/3 and correct stair corners |
| `vary_blocks` | `mix` (random / noise / gradient / edge wear), `weather` (rule lists), `scatter` (vines, buttons, lanterns with the right attach state), `preview` |
| `build_path` | A graded walkway from the entry to the door (or any spot): 1–9 wide, one block of rise per step, stairs faced uphill, landings, cut/fill, optional slab half-steps and lights |
| `pass_help` | Full parameter docs for any pass, roof kind or variation action |
| `undo`, `snapshot`, `diff_designs` | Undo the last edits (30 kept); remember states and see what changed |
| `view_layer` | ASCII grid of one Y layer with a legend |
| `render_preview`, `render_sheet` | PNG iso / top / elevations / slice (terrain greyed, cutaways); iso + top + south + east at once |
| `render_eye` | A player's-eye perspective view at any spot, with real block colours, sun shading, shadows and fog; `silhouette=True` for massing |
| `contact_sheet` | **The main way to look:** first reveal, approach, threshold, inside, far silhouette and overview, plus lint findings and the critique checklist |
| `walk_map`, `journey_map` | Where a player can actually walk; the walk from the entry to the door with five eye-level moments |
| `lint_build` | Broken things (floating, falling, stairs to nowhere, doors without a landing, windows into the ground, dark spawn spots, unreachable doors and rooms), comfort, finish and the architecture rulebook |
| `load_block_colours` | Reads real block colours from your client jar (read-only, cached); runs on the first eye render |
| `save_litematic` | Write `<name>_vN.litematic` (`merged` site + build, or `build` only, optionally cropped) with the shopping list, the world spot to place it and a `<name>_vN.handoff.md` build note |
| `resume_design` | Reopen a saved site build in a new chat with its site, materials, entries and thinking |
| `set_world_origin` | Tie design coordinates to world coordinates so saves report where to paste |
| `preferences` | Your taste settings in force, their file, and an example to copy |
| `calibrate_versions`, `version_info`, `block_info` | Version stamps (and the running LLMatica release) and block helpers |

</details>

## Upgrading from Claudematica 1.x

LLMatica is the same project, renamed in 1.2.0. Nothing you set up breaks: the `claudematica` command,
`CLAUDEMATICA_*` settings, your `schematics/claudematica/` folder (saves, rules, preferences) and your
calibration all keep working. To switch to the new names when you like:

1. Quit Claude Desktop from the tray, then in the repo folder run `git pull` and `uv sync`.
2. In the config, rename the `"claudematica"` entry to `"llmatica"`, the command argument to `llmatica`, and
   `CLAUDEMATICA_` to `LLMATICA_`.

## FAQ

**Does it only work with Claude?** No. It's a standard MCP server, so any MCP client can use it. It was
built and tested with Claude Desktop.

**Will it touch my worlds or mods?** No. World reads copy region files to a temp folder first. Writes only
ever create new files in the output folder, and the writer refuses to overwrite.

**Does it need the game running?** No. It needs your client jar on disk for block colours and the list of
real block ids. Without the jar it still works, with flat colours and no block-id check.

**Why was my save refused?** On a site, saving needs a critique of the current blocks first, so that the
assistant has actually looked at what it built. You can wave that through ("save it anyway").

## Development

```powershell
uv sync --extra dev      # plain `uv sync` leaves out pytest, ruff and the litemapy cross-check
uv run pytest
uv run ruff check src tests
```

Quit Claude Desktop before `uv sync` (the running server locks `.venv\Scripts\llmatica.exe`). The design and
known limits are in [docs/PLAN.md](docs/PLAN.md), the module contracts in
[docs/INTERFACES.md](docs/INTERFACES.md), and the history in [CHANGELOG.md](CHANGELOG.md).

![a demo cottage, iso preview](docs/cottage_iso.png)

`examples/cottage_demo.litematic` is that cottage, saved by the server.

## License

[MIT](LICENSE). The runtime dependencies are permissive too (mcp and nbtlib: MIT, numpy: BSD, pillow:
MIT-CMU). [litemapy](https://github.com/SmylerMC/litemapy) (GPL-3.0) is only an optional cross-check in the
test suite and is never installed for normal use. LLMatica reads block colours from your own Minecraft client
jar at runtime and ships no Mojang assets.

Not affiliated with Mojang, Microsoft, Anthropic or the Litematica project. Minecraft is a trademark of
Mojang. Litematica is by maruohon.
