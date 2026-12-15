# Look and feel: player-scale rules (research, 2026-12-08)

Rule of thumb: walkways 3 blocks wide, rooms 3 blocks high. Below is what community build guides say. It's hobby-blog consensus, not Mojang specs, so the numbers are soft defaults the lint warns on, not hard limits.

| Topic | What the guides say | LLMatica default |
|---|---|---|
| Room height | 2 high: you can't jump. 3 high is the common minimum but "feels cramped". 4–5 feels best for most rooms. Big halls go higher (living room 5–6, castle hall 10–12). One cottage guide wants 3, or even 2.5 with a slab ceiling, for a cramped medieval feel. | warn below **3** (user rule); suggest **4+** for rooms of 64+ floor blocks |
| Walkways / corridors / paths | 2 wide suits solo but feels claustrophobic. 3 wide is the usual decorative lane and lets groups pass. 4+ suits multiplayer flow. A real hallway's ideal is about 4 ft (1.2 m), and taller ceilings reduce the tunnel feel in long halls. | warn below **3** wide over a run of 3+ blocks (doorways don't count) |
| Wall depth | "A flat wall looks like a placeholder; a layered wall looks built." Push blocks in and out, add pillars, mix materials. Use stairs, slabs and fences for shadow lines. Big builds need more depth, since they're seen from farther away. Depth should follow structure (overhangs, buttresses, window reveals), not be random. | flag flat runs over 5 blocks wide and 3 rows tall; want 3+ façade planes |
| Block variety | Avoid long unbroken runs of one block. Mix blocks of similar colour and different texture. | flag a façade where one block covers over 85% of 60+ faces |
| Roof | Overhang at least 1 block (subtle) or 2 (bold); upside-down stairs as trim under it. Slabs or stairs make a slim modern edge. Modern builds use flat or butterfly roofs. | technique cards |
| Odd widths | Make the building an odd width when it has a centred single door or feature. With an even double door, use an even width. | info note |
| Stairs | Slabs and stairs at landings, no hops. | already in lint + `build_path` |
| Modern / minimal | Panes are thin and fit modern builds. Tinted panes give a hint of colour. Common palette: white concrete, quartz, panes, smooth stone, dark wood accents. Vanilla panes sit centred in their block, so frame them with slabs or stairs. | technique cards |

## Sources

- [minecraft.how: house design tips](https://minecraft.how/blog/post/minecraft-house-design-tips-1) (4–5 block rooms, vary ceilings)
- [minecraft.how: mansion guide](https://minecraft.how/blog/post/how-to-build-minecraft-mansion) (3-block ceilings feel cramped)
- [minecraft.how: cottage guide](https://minecraft.how/blog/post/build-cottage-minecraft) (3 or 2.5 for a cramped feel)
- [Minecraft Wiki: Tips for your house](https://minecraft.gamepedia.com/Tutorials/Tips_for_your_house)
- [Minecraft Wiki: Roof construction guidelines](https://minecraft.wiki/w/Tutorial%3ARoof_construction_guidelines) (odd/even widths, pitch)
- [Dummies: how to build a house](https://www.dummies.com/article/how-to-build-a-house-in-minecraft-210065)
- [minecraft.how: building mazes](https://minecraft.how/blog/post/building-minecraft-mazes) (2 / 3 / 4-wide corridors)
- [minecraft.net: five simple path designs](https://www.minecraft.net/en-us/article/five-simple-path-designs)
- [Sportskeeda: better paths](https://sportskeeda.com/minecraft/tips-build-better-paths-minecraft)
- [Ask the Builder: hallway ideas](https://www.askthebuilder.com/hallway-ideas/) (real-world hallway width and height)
- [Planet Minecraft: basic depth and detail](https://www.planetminecraft.com/blog/how-to-become-a-better-builder-basic-depth-and-detail/)
- [WesterosCraft: exteriors](https://westeroscraft.com/docs/building/fundamentals/exteriors)
- [Sportskeeda: 4 ways to add depth](https://sportskeeda.com/minecraft/4-best-ways-add-depth-minecraft-build)
- [Sportskeeda: modern build tips](https://sportskeeda.com/minecraft/helpful-tips-tricks-ideas-modern-minecraft-builds)
- [minecraft.net: Taking Inventory, glass pane](https://www.minecraft.net/en-us/article/taking-inventory--glass-pane)
- [CurseForge blog: roof designs](https://blog.curseforge.com/top-minecraft-roof-designs-to-try/)
- [ExitLag: roof designs](https://www.exitlag.com/blog/minecraft-roof-designs/) (1 vs 2 block overhang)
- World height: vanilla overworld y −64..319, 384 blocks ([Sportskeeda](https://www.sportskeeda.com/minecraft/how-increase-height-limit-minecraft)). The 26.1 Snapshot 9 line "The sky is no longer the limit!" was a crash fix for entities beyond the vertical limit, not a height change ([minecraft.net](https://minecraft.net/en-us/article/minecraft-26-1-snapshot-9)).
