# DST MCP client mod

Run `npm run install:mod` from the repository root. The installer owns `mods/dst_mcp` and enables it through the managed settings entry. See the root [setup instructions](../README.md) and [handoff](../docs/HANDOFF.md). A server mod and Workshop publication are unnecessary. The original live validation used Steam build 26474873.

Start the local HTTP bridge at `http://127.0.0.1:8766/exchange`. The mod sends JSON POST exchanges every 250 ms, with only one outstanding request, and expects `{ack_seq, command}`. Terminal command results are retained until that sequence is acknowledged. Lua errors are printed with `[DST MCP]` and included in `observation.last_error`.

The bridge starts from `AddGamePostInit` using `TheGlobalInstance:DoStaticPeriodicTask`, so it works before a player exists and while gameplay is paused. A simulation reset creates a new session. Join results initially mean the connection was requested: the bridge must wait for a new session reporting `character_select` or `in_game` before declaring the join complete.

The adapter supports localhost joining, Wilson selection, walking to waypoints within 64 world units, and bounded native survival actions. Character selection invokes the native lobby callback. Observations include nearby harvest/work targets, ordinary hostile creatures, equipped items and backpack contents, remaining item durability/fuel, player light state, the replicated world clock, and the installed game's survival recipes and current prototyping availability.

| Command | Native path and completion evidence |
| --- | --- |
| `harvest {target_id}` | Pick a sapling, grass tuft, carrot, or ordinary berry bush; collect loose food/resources and spider loot. Inventory gain confirms collection. |
| `work {target_id}` | Repeat the action picker's CHOP, MINE, or DIG on a supported tree, stump, or boulder using the equipped tool. A stump transition or depletion with new visible drops confirms work; gathering those drops is a separate harvest action. |
| `craft {recipe,x?,z?}` | Use the builder replica for torch, axe, pickaxe, researchlab, backpack, shovel, rope, armorwood, spear, or campfire. Inventory gain confirms an item. Structures first buffer ingredients, then place at a checked nearby point; a new matching visible structure confirms completion. Omitted coordinates choose a nearby legal placement. |
| `equip {item_id}` | Verify the native inventory action is EQUIP, invoke it, and wait for the same item's replicated equipped identity. |
| `eat {item_id}` | Verify native EAT, then require both inventory consumption and increased hunger or health. Full hunger and health reject wasteful eating. |
| `attack {target_id}` | Opt-in combat against one observed ordinary spider, using an axe, pickaxe, or spear. Requires at least 80 health and confirms a replicated death tag; disappearance alone does not confirm a kill. |
| `stop` | Cancel the active action and release native controls. |

The action picker and controller retain both prediction modes, ordinary click-release behavior, and authoritative server validation. Typed collection and work query native scene/equipped-tool actions and send clicks without physical keyboard modifiers, so a held force-inspect key cannot hide all harvest targets. `observation.controller` reports modifier, cursor, filter, and override context for diagnosis. Inventory actions still verify the first native action before use; a force-trade modifier cannot turn an equipment/eating request into a drop.

Work repeats only while idle; it does not restart walking every telemetry tick. Repeated work/combat stops in darkness, shortly before night, after a significant health loss, below the action's health floor, or after five seconds without an acknowledged bridge response. Visible hazards include native hostile tags, known aggressive wildlife such as tallbirds, and any creature whose replicated combat target is this survivor. These limits are interruption safeguards, not a guarantee of survival or a combat strategy. The connected local controller manages goal prerequisites, light, food, exploration, and collecting the drops between native commands.

Only nearby visible entities and already revealed nearby minimap tiles are inspected. Exploration hints sample short passable corridors; DST's native pathfinder still handles movement and collision. No world entities are spawned, no inventory is granted, and no game settings or rules are changed. Loose juicy berries can be collected; juicy berry bush harvesting is not exposed because that native action drops its fruit instead of placing it in inventory.

The original Mac/Windows validation proves only the earlier join/move/harvest milestone. Restricted Lua tests exercise new command state and completion evidence with controlled replicas; they do not prove live Steam gameplay. Run the new live acceptance sequence before claiming survival, crafting, or combat success.

On macOS, source files are linked: edit and restart the client. On Windows, files are copied: rerun `npm run install:mod` after editing, then restart. This reloads the frontend hooks. No hot-reload or remote Lua evaluation is exposed. Keep the game authenticated before issuing `join`. The bridge uses Klei's supported localhost exception and needs no unsafe I/O launch flag.
