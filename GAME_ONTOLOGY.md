# Wilson's Guardian rush

## Contract

Wrap the unmodified Steam game and dedicated Master/Caves through the local client.
Use Codex in campaign mode. Evaluate a fresh, previously unseen autumn world before
day 11 (4,800 simulated seconds from the start of day 1), with day 21 as the
winter comparison. The world itself has no time limit. Success requires living
Wilson with the expedition kit, a fresh observed living minotaur on a connected
approach, no Guardian attacks, stop, and two confirmed saved shards.
Grade the clock and kit separately. Record death, manual takeover, migration,
save/resume, timeout and rollback explicitly. A marker, maze entry, or command
acknowledgment cannot win. See scripts/guardian-arrival.mjs:9–55 and
docs/ANCIENT-GUARDIAN-EXPEDITION.md:3–12,114–128,218–230.

Local smoke costs $0. Only verified included credits are available for cloud work,
with no uncovered charges. No training launch until the skill's six local gates,
seed split, hardware comparison, and applicable independent review pass. Local
native action latency and trace analysis come first. No synthetic simulation
throughput counts as game steps. Installed game references below are paths inside
build 768736's scripts archive, read in memory.

## World and clock

| Evaluation group | Start | Consequence |
|---|---|---|
| Fresh paired Survival | Wilson at surface portal, ordinary kit, PvP off | Score elapsed world days, supplies and approach |
| Caves | Same migrating survivor at a paired stair, separate map | Time, wear, hunger and damage continue |
| Resumed pair | Same owned snapshots | Record gap, verify survivor and both shards |
| Restored pair | Archived failure and copied checkpoint | Retry only, group by original world |
| Controlled surface | Scripted fixtures, ordinary combat damage | Combat evidence only |

See config/cluster.ini:1–10, config/Caves/worldgenoverride.lua:1–4,
gamemodes.lua:15–27 and components/playerspawner.lua:81–103,155–157,238–267.
Each day has sixteen 30-second segments. Normal Wilson runs 6 units/s,
has 150 HP, 150 hunger and 200 sanity. Hunger drains 75/day. Before day 11
the gross budget is 750 hunger, including the initial belly. A lit cave costs
about 40 sanity per day before auras. Nightmare phases are independent. After the
initial 360 s calm, budget 360–450 s calm, 90–180 s warn, 150–240 s wild,
60–150 s dawn. Waiting through wild and dawn alone costs 33–61 hunger.
See tuning.lua:19–41,118–122,504,1686,1724–1737,2238,2782–2789,
components/sanity.lua:532–540, components/nightmareclock.lua:11–17,199–202,237–270.

## Human decisions and constraints

- Strategic actions select an observed waypoint or frontier, cross entrances,
  harvest, work, pick up drops, craft, place, cache, equip, eat, cook, hunt,
  disengage and manage light. Each can consume time or supplies. Reacquire
  a live target within 35 units. Ground clicks are limited to 64. Use actual
  inventory deltas, confirmed kills, and new shard arrivals.
- Automatic bookkeeping includes reading replicas, acknowledging a receipt once,
  remembering walked terrain, counting stock and refreshing stale IDs.
  Native defense has priority even across transport loss. Manual stop disarms.
- Exclude chat, quit, settings changes, hidden world data, spawn, invulnerability,
  reset and server controls from the actor. Never import evaluator state.
  See src/tools.mjs:86–116,135–256, src/tasks.mjs:54–59,91–98,194–206,
  src/play.mjs:204–265, src/bridge.mjs:324–363,413–422.

## Economy and route

Two intact pig houses can yield four boards, four cut stone and four skins.
Collect skins first. The [rush opening](config/guardian-opening.json) plus a
lantern requires all four boards, four cut stone and two skins.
For the pick, axe, shovel, hammer, torch and replacement materials, pack,
spear, science, alchemy, helmet, ham bat and lantern, also budget 23 twigs,
26 grass, 6 flint, 7 rocks, 4 logs, 5 gold, 2 meat and 2 bulbs before wear.
Both gold tools add 8 twigs and 4 gold.
Add a skin and 3 grass per extra helmet. Budget further for spares, food and
healing. Place near eligible turf, outside the sinkhole exclusion.
See recipes.lua:382–401,425–433,457–462,478–480,497–515,582,
components/lootdropper.lua:134–156, tuning.lua:155, src/base-site.mjs:3–12.

A full dry lamp lasts 468 s, each bulb adds up to 90 s. Full hunger plus 150
usable packed buys at most four days without replenishment. Cooked meat saves
10 sanity per 25 hunger compared with raw. Reserve two meats except in extremis.
Lichen trades 5 sanity for 12.5 hunger, perishes in two days. Blue caps trade
15 sanity for 20 HP. Cooked green caps give 15 sanity for 1 HP.
See prefabs/mininglantern.lua:272–278, prefabs/lightbulb.lua:57–72,
prefabs/meats.lua:354–357,394–398, prefabs/cutlichen.lua:39–45,
prefabs/mushrooms.lua:465–485, tuning.lua:2031–2075,2203–2205.

Follow revealed fungal or rocky exits into Mud, scan bulb/stalagmite seams for
lichen, then explore beyond residential or jungle into military or sacred
branches. Try alternate forks before retracing. No mandatory compass heading,
monkey encounter or altar. A BRICK strip in bulb-rich Mud is a lead. Confirm
webbed crossings and connected footing. Check grave clusters beyond the maze.
Web radius is 5. A carried medallion from Ancient II costs 2 thulecite and
2 nightmare fuel and gives a bearing only. Approach at outer sight range,
outside the Guardian's 25-unit target range where possible.
See map/storygen.lua:312–367,394–406,443–484, map/tasks/ruins.lua:9–135,
map/forest_map.lua:560–567,655–701, map/rooms/cave/ruins.lua:445–541,
prefabs/dropperweb.lua:13–21,92–103, recipes.lua:798, prefabs/minotaur.lua:136–159,498–502,552–554.
Compare [community route observations](https://www.reddit.com/r/dontstarvetogether/comments/1kelss8/)
and a [different character's fast route](https://www.youtube.com/watch?v=I3Jf9tVXFMg).
Neither guarantees a given layout or a Wilson time.

## Fairness and evidence

No AFK replacement bot found in inspected Lua. Compiled behavior is unproven.
Keep native NPCs intact. Loading protection extends 1.5 s and can mask a meal.
Conditional join protection after day 3 differs from loading. Craft or attack
can break it. Ghost outcomes may trigger world reset after 120 s or 180 s
while loading. Save promptly. See components/worldreset.lua:160–181,287–293,
prefabs/player_common.lua:1122–1149, components/hunger.lua:128–160,
prefabs/spawnprotectionbuff.lua:30–106, components/playerspawner.lua:272–299,
networking.lua:185–191,951–953, scripts/server-caves.mjs:44–45.

The private bridge event stream and OBS recordings support local imitation of
verified segments. They contain operator and managed actions, failed excursions,
and repeated starts. Separate issuance from delivery and terminal results,
hidden setup from actor inputs, and the 4 Hz observation cadence from rendering.
World 11 day 19 was a rollback sighting. World 18 retry 19 reached the Labyrinth
only. Use historical runs for development, keep all copies of a world together,
and reserve untouched worlds for validation and locked test. No elite uninterrupted
pre-day-11 demonstration or fair full-horizon random comparison has been verified.
See src/bridge.mjs:193–201,301–312,536, docs/ANCIENT-GUARDIAN-JOURNAL.md:215–225
and the [current handoff](docs/HANDOFF.md#four-attempts-on-world-7).
