# Wilson's rush trials

See [the contract](GAME_ONTOLOGY.md), [expedition](docs/ANCIENT-GUARDIAN-EXPEDITION.md)
and [replay commands](README.md#guardian-rush-and-local-replay).
The objective is a living, provisioned Wilson at the connected Guardian
approach before day 11. Stop before combat and save both shards. Keep the
arrival clock, kit, and continuity separate. All times below are UTC.

## Historical review

| Window | Result |
|---|---|
| World 11, 2026-11-26 19:13:26–19:13:32 | Rollback. Day 19 connected sighting at 19:13:30.421 with 44 HP, 0 hunger, 38 sanity, 0 usable packed hunger. Last observed HP 43. Save pair 58. |
| World 18, 2026-12-02 06:23:30–06:49:37 and Retry 07 09:40:55–10:53:19 | Surface segments. 1,993.434 s of 5,667.581 observed seconds in clear idle. |
| World 18, Retry 07 10:53:29–11:17:15 | Caves. 788.365 clear idle seconds out of 1,420.306 observed. |
| World 18, Retry 19 14:33:26–14:40:24 | Day 20 Labyrinth. Ended this window at 136 HP, 6 hunger and 47 sanity. No Guardian sighting here. |

The two surface windows had 109 clear pauses over five seconds. A sweep of
five possible goals found at least one independently supported action in
73 windows. Ten passes took 1.284 seconds of local planner time for 5,450
decisions on 545 distinct frame and goal pairs. Parsing and navigation setup
are excluded. A suggested craft or pickup establishes neither game acceptance
nor the amount of time it could save.

## Rush 01, development world

**Part 1, 2026-12-19 08:14:50–08:50:20.** Real Windows Steam build 768736,
adapter 0.19.12, bridge and launcher at `5aa704e954dba0a929eb2aae31c62f6ed5179324`.
No local runtime edits at launch. The operator used MCP to redirect objectives,
travel, and supervise crafting. Prediction remained off. Zero observed native
manual revocations. This is supervised development, with one 2.984 s trace gap.

| Day | Confirmed | Last HP / hunger / sanity |
|---|---|---|
| 1 | Pick, torch, axe, hammer, open sinkhole | 150 / 140 / 181 |
| 2 | Pack, shovel, log suit, four pigskin and house salvage | 107 / 138 / 179 |
| 3 | One transistor, returned through wormhole | 119 / 143 / 157 |
| 4 | Two tallbirds, recovered pack, buffered engine | 56 / 143 / 132 |
| 5 | Engine placed, full helmet, fresh 59.5 damage ham bat | 66 / 141 / 162 |

Both shards saved pair 8 and stopped. OBS finalized a 35:24.683 recording.
7,316 living samples, 135.067 clear idle seconds out of 2,084.762, no hunger
below 40. Excluding stops, 546 successes, 121 failures, 117 cancellations.
The windows above differ in world, gear, supervision and task mix. They do
not measure a controlled speedup.

| Witnessed cost | Local change and check before resuming |
|---|---|
| 17 work interruptions near a passive spider den, then 60 HP lost to three bites at dusk during a separate stall | Stop cancelling clear daytime work for a passive den. Reject optional loot that would draw Wilson toward a roaming den. Replay of the stalled hunt chose an exit. |
| Six conversions in 8.5 s turned two fresh meat into two morsels | Close the reciprocal ingredient search. Retain the explicit spoilage refresh. Three sampled second-bird frames now prepare an axe. |
| Second tallbird took 67.91 s with a hammer and cost 30 HP | Prefer a funded axe before long hunts when the only alternative is a utility tool. |
| Vanished seed pickup pending for 26.775 s | Fail the disappeared pickup only after continuous local idle evidence. In 114 loose pickup intervals this flagged one stalled action 24.386 s before cancellation, sparing all 109 successful receipts. |
| 100 butterfly attacks rejected outside eight units | Walk to one safe landing, reacquire and respect native range. Zero out-of-range attacks on those frames in independent replay. |

The revised planner also preserves scarce sightings when trees fill map
memory, defers speculative lumber on a house trip, budgets sanity across
packed servings, and ranks brick near mud and bulbs in cave search.
Two historical cave maps were used to develop the route ranking with
supplies and threats held constant. These are development checks only.

## rush-01, second leg, day 5 to day 7

Resumed pair 8 without a rollback. Windows Steam 768736, Lag Compensation
off, adapter 0.19.12, runtime at `60112a5b341af1a10441953b593e09e41d2cb2ef`.
The route and maze work below was not running on this leg. OBS recorded
12:56 including the round trip for two light bulbs. Across 2,585 samples
and 721.4 observed seconds, 54.019 clear idle seconds, zero trace gaps,
ghosts or manual revocations. Of 294 non-stop actions, 257 succeeded,
35 were cancelled and two harvests failed. Four attacks succeeded. Three
confirmed wing meals took HP from 86 to 94 to 102 to 110.

Both shards saved pair 12 at the surface entrance. HP 110, hunger 133,
sanity 156, about 206 packed hunger plus a blue cap, two helmets, a 55
damage ham bat, one spare skin, an 85% lantern and a backup torch.
This speed trial defers gold tools, living logs and replacement meat.
The bulb trip proved both passages. Replenish bulbs while advancing.

### Checks on recorded decisions

* Replayed 32 decisions on a blue cap trip. With consecutive straight
  walked segments combined, 13 first waypoints extended toward the same
  destination. Median proposed leg rose from 5.18 to 11.52 units. The
  number at most six units fell from 24 to 11. No live timing inference.
* On the revealed World 11 maze, eight-unit cells with four-unit tiles
  kept 17/17 correct branches and pruned 16/18 false arms. Restricting
  observations to the partial walk retained 9/9 correct branches, pruned
  6/10 false arms and ranked the onward arm first at 6/9 forks. This is
  a retrospective check. At a lost boundary, inspect the new location
  before retrying. All 20 such historical attempts moved 3.0–6.2 units.

## rush-01, third leg, day 7 to day 9

Resumed pair 12, no rollback. Windows Steam 768736, Lag Compensation off,
adapter 0.19.12, runtime at `72c51a93b167fa32f57364367ab577c1554ca465`.
Supervised MCP travel with selected bearings, foraging, and cave scouting.
3,948 living samples across 1,054.043 observed seconds, including 220.859
in clear idle. Zero ghosts, trace gaps or native manual revocations.
173 non-stop actions succeeded, 15 failed and 46 were cancelled.

* Day 7. Same stair pair at OBS 00:52.133. Blue cap healed 20 HP.
  Five green caps gathered, cooked and eaten at a campfire. Sanity went
  from 111 to 185 after passive loss. The meals cost 5 HP.
* Day 8. Reached Mud, lichen, 22 spare bulbs and two dry glow berries.
  Took the longer rocky passage around a gap. The southwestern lichen
  shelf ended at a chasm. Redirected east.
* Day 9. A worm hit cost 15 HP. Wilson saw Splumonkeys, rubble, a pod,
  a web and a Ruins wall from rocky ground. No brick footing yet. Backed
  off the village in warning phase. Last observation before pair 16
  saved on both shards was 130 HP, 135 hunger and 99 sanity, with 17
  bulbs and helmets at 81% and 100%.

### Decisions reviewed after pair 16

The old planner reproduced 37/37 scout move coordinates in replay. The
lichen scout kept a frontier over 450 units away after a different outing.
The village scout clicked 14 lichen landings in 16 decisions. Reranking
stale forks and requiring a gap before pursuing a lichen landing from Mud
increased fresh-frontier choices from 4 to 13 of 21 and 2 to 16 of 16
respectively. Scoring before routing produced the same 37 new proposals
as eager routing, taking 107 vs 3,233 ms in one local replay.

Two of 12 failed walks were refused before dispatch during light recovery.
After the first, Wilson spent 30.334 s stationary between Slurper evasions.
Allow one retry of this specific refusal, leaving native defense armed and
retaining the original failed receipt. The other ten still fail normally.
These are offline proposals. Verify timing and outcomes in play.

### Labyrinth replay before part 4

On World 11, 118 of 146 historical directional passes succeeded. Of the
28 refusals, 23 lost the boundary, three needed staging, and two asked for
a destination outside the allowed range. A click into the center of a
webbed lane is unsafe. The path planner now separates eight-unit passages
from four-unit tiles and uses fresh landings to choose the next step.

The old rounded position key mixed terrain types in 718 of 1,630 sampled
buckets. Flooring at tile boundaries mixed none in 1,509. Among witnessed
brick tiles, a den within five units of a tile center identified 144 of
146 webbed tiles with zero matches on 464 dry tiles. The same screen
found nine of nine on World 18 and zero of 76 dry ones. A predicted web
can veto a path but cannot establish that Wilson witnessed a crossing.

Matched 382 archived movement starts to the preceding observation within
1.5 seconds and 1.4 units. For 310, a later position in the next five
starts identified a nearby destination on currently revealed brick.
Future positions only supplied that goal. Of 310 first-step decisions,
201 proposed guarded walks, 86 proposed directional passes and 23 refused
to move. Allowing short detours around branch openings added 18 proposals.
244 would shorten straight-line distance by over one unit. Offline sampling
found no known web conflict on the clicks or failed footing checks using
the pooled historical terrain. This screen cannot verify native movement,
actual lighting, pursuit, safe turns, or the choice of branch.

## rush-01, fourth leg, day 9 to day 10

Resumed pair 16, no rollback. Windows Steam 768736, Lag Compensation off,
adapter 0.19.12, runtime at `157155ab6dc4f219c60ee07e10176f29a3c750ab`.
2026-12-19 10:08:41–10:20:52. Supervised MCP waypoints and native defense.
2,606 living samples, 696.178 observed seconds, 71.492 in clear idle and
307.806 in defense. Zero trace gaps, ghosts or native manual revocations.
68 non-stop actions succeeded, two failed and six were cancelled.

* Confirmed one shadow monkey death. When the next one pursued, equipping
  the work torch lost sight for 2.1 seconds. It reappeared targeting Wilson.
  Disengagement lasted over three minutes, with 19 incoming commitments,
  zero counterattacks and a drop from 127 to 115 HP.
* Crossed the southern village in calm. Took the western branch off Rocky.
  First brick at 10:16:59.356, about 08:18 in the recording. HP 121, hunger
  139, sanity 42, packed hunger 140.625 and 20 bulbs. Reached Military and
  the western barracks. No Labyrinth or Guardian yet.
* A Crawling Horror pursued while a 12% torch and the lantern alternated.
  No strike landed. Saved and stopped both shards at pair 19, day 10.88.
  HP 123, hunger 129, sanity 23, packed hunger 115.625, 18 bulbs, 65%
  lantern, helmets at 61% and 100%, ham bat at 44.145 damage, one skin.
  No replacement meat, gold tools or living logs.

### Checks before the fifth leg

Three stale lichen bites cost 15 sanity with ten carrots still packed.
Replaying those decisions with the next ration budgeted when nearly full
now selects one bulb harvest and two walks. Torch selection now accounts for
the emergency light threshold and switch time. A brief lost sight during a
light change requires fresh proof of solo pursuit before reengagement.

On 139,025 terrain samples near Military the old origin caused 19,655
conflicting observations. Using the observed tile center removed those
conflicts. World 11 had a different origin. The historical 310-step check
still produced 287 proposals with no known conflicts. Neither replay
establishes live success.

## rush-01, fifth leg, death on day 11

Resumed pair 19. Windows Steam 768736, Lag Compensation off, adapter
0.19.13, `dfbb57f254a26763e890d2c9ff8e349c8b5ea16d`. The original
run ended here. Supervised MCP, 2026-12-19 10:35:49–10:38:12. First
zero HP sample 10:37:58.946, hunger 126, sanity 0. Confirmed ghost,
stopped and archived pair 21. 366 living samples, 97.503 s observed,
1.345 s clear idle. Five non-stop successes, two failures and two
cancellations, zero trace gaps or manual revocations. Three agent stops
during pursuit. The final stop revoked defense at 14 HP, about 0.8 s
before zero. Preserve defense under pursuit on future saves.

* The north Military spur ended at two broken altars. A bishop cost 36 HP
  as the escape alternated 11 destinations between the same two landings.
  Preserve the turn when a long escape leg skirts a cliff.
* A new work torch was crafted and landed. A second Terrorbeak and a
  Crawling Nightmare joined the first. The old policy allowed a prepared
  pair and missed the wild crawler. Eleven target switches, no confirmed
  kills. It redirected a dodge toward the torch. Five hits cost 44 HP in
  2.07 s with the replacement helmet equipped.
* Replayed 135 independent first decisions from client sightings between
  10:37:23 and 10:37:59, holding readiness, light and clearance available
  in the Lua fixture, with no travel goal. For all 65 trios and both
  double-beak frames, group escape changed from false to true. For the
  remaining 68 it stayed false. This checks dispatch, not damage or escape
  success. Additional fixtures cover temporary visibility loss, two cliff
  turns, lantern travel and a committed strike during light recovery.

Retry 1 starts from a copy of pair 12, day 7, before the second descent.
The paired saves were verified file by file. Route knowledge from this
world is allowed in this development retry. Exclude it from fresh times.

## rush-01, retry 1, first leg

Restored pair 12 with 110 HP, 133 hunger, 156 sanity, two intact helmets,
82% lantern and ham bat. Windows Steam 768736, adapter 0.19.14, runtime
`2f795e1ddb674efa825d3f532d56a066f8011a75`. Supervised MCP from
10:47:43–11:02:56 on 2026-12-19, prediction off. 3,259 living samples,
869.789 s observed, 140.714 s clear idle. 185 non-stop commands succeeded,
six failed and 13 cancelled. One cave crossing. No trace gaps, manual
revocations or deaths. Agent stops included a prolonged wait after a lost
shadow and redirecting two cornered clockwork escapes.

* Skipped the northern carrot trip, cooked seven green caps, bypassed the
  west lichen dead end and crossed the southern village during calm.
  On the same world the first brick advanced from day 10.398 to 8.463
  (10:58:51.874 UTC, around 11:08 into the recording). HP 137, hunger 149,
  sanity 146, packed 253.125, 18 bulbs and a 51.34 damage ham bat. The
  advantage includes prior knowledge. No unseen-world speed claim.
* The pursuers on Mud cost zero HP. A brief torch switch and five repeated
  separations showed the controller kept cancelling ordinary avoidance.
  Three shadows disappeared in the phase change. No player kill credit.
* The other Military arm led to two more broken altars. A knight cornered
  Wilson, then a rook. He lost 51 HP in all. A Rocky connection continues
  south from beside the western altar. Saved both shards at pair 15, day
  8.95, alive with 93 HP, 146 hunger, 141 sanity and two helmets (35%, 100%).
  The speed kit still lacks replacement meat, living logs and gold tools.

### Checks after retry 1, first leg

Replayed two stuck positions with replicated attacker locations, the
initial escape bearing, prior observed solid tiles, carried light and
the mod's clearance calculation. Short turns available on 54/54 knight
frames and 39/39 rook frames versus zero for both previously. The two
incidents include repeated frames. This approximation omits props and
native pathfinding. Verify actual turns in play.

For mushrooms, the cave lighting phase remained night. The replicated
cave phase governs opening (installed prefabs/mushrooms.lua, lines 77
and 255–259). Replayed the seven-cap task from 10:51:53 to 10:52:20.9
with dusk inferred from the observed green PICK actions. The proposed
sixth pick now returns toward a previously seen cap instead of exploring.
Fresh live affordances still govern harvesting.

## rush-01, retry 1, second leg

Windows Steam 768736 with Lag Compensation off, adapter 0.19.15 at
`8447db7a6d87ac292a6bdf978917062e9889ca38`. Supervised MCP, 2026-12-19
11:10:24–11:25:51 UTC. OBS `DST-2026-12-19-04-10-24.mp4`.
Pair 15 resumed in the Barracks. 3,343 living observations over 891.639 s,
149.407 s clear idle, no ghost, revoked controls, attacks or trace gaps.
104 non-stop commands succeeded, 14 failed and five were cancelled.

* The escape passed the earlier corner under active pursuit, continued
  through the Barracks for several minutes, and emerged at a rocky bridge.
  The southwestern arm had a complete Ancient Pseudoscience Station.
  Returning through clockworks, Wilson passed his next waypoint in an
  escape and began to backtrack. The operator route was redirected by MCP.
* A narrow northern shelf led back to the village. The southern bulb
  inlet had fake ground. A separate Mud branch led through a second
  spiral room and a long two-tile Underrock and Rocky connector. Two
  damaged rooks and a bishop cost 12 HP. A narrow brick path led out of
  the lower armoury across Mud, lichen and light flowers.
* First dropper web at 11:23:48.139, around 13:24 in the recording,
  day 10.65. Two guarded tasks stopped on a mixed entrance cell. A direct
  click later touched creep at 11:24:37.276 and drew two droppers.
  Wilson escaped with no damage. Several westbound clicks stopped at
  the next web. At paired save 18 he had 84 HP, 121 hunger, 47 sanity,
  helmets at 15% and 100%, 12 bulbs and a working lantern. The five
  lichen had spoiled, with just a seed counted as packed hunger.
* Independent behavior review accepted retry Labyrinth evidence only.
  No Guardian seen. No fresh time or training claim. Keep the initial
  losses and the missing gold tools, living logs and spare bat meat visible.

### Entrance replay

At 11:23:42 and 11:23:53 the eight-unit lane model incorrectly rejected
a four-unit brick connector beside an observed void. With the preceding
observed terrain, the new connector walk proposes guarded clicks back
onto the narrow bridge and then into the regular maze. A test covers
the shifted grid, passable overhang, web, void and missing middle tile.
Verify those steps on the client. The second web reaches the very edge
of the bricks and calls for a directional crossing.

## rush-01, retry 1, third leg

Windows Steam 768736, adapter 0.19.15, runtime
`970a3ba830115f4ca7b7c5ffa6dcb3dca7344c3a`. Lag Compensation off, no
local runtime changes. Resume of pair 18. Supervised MCP 2026-12-19
11:32:06–11:33:59 UTC, OBS `DST-2026-12-19-04-32-06.mp4`.
286 living observations, 76.146 s observed, 1.55 s clear idle.
Six non-stop commands succeeded, one failed, one cancelled. No gaps,
manual revocations, deaths or Guardian sightings.

* The first full live web pass used a guarded staging click, directional
  walk from (-181.96, -577.62) to (-187.58, -577.50), and a guarded click
  to solid brick at (-191.98, -583.89). The slide ended with `arrived`
  at 11:32:45.691, the solid landing at 11:32:47.715. No web, spider
  pursuit or HP loss observed through that landing. See about 00:37–00:41.
* A damaged rook targeted at 11:32:48.037. The escape entered web at
  11:32:48.590 with two spiders targeting. First loss at 11:32:50.691.
  The spare helmet took over automatically. Repeated escapes returned
  to the same dead end. Protective shutdown under native defense.
  Last living sample 63 HP, 114 hunger, 38 sanity and no counted rations.
  Saved and archived pair 20. The time and kit targets were missed.
* Use the earlier stocked pair 12 for a separate route trial. Avoid
  the western detour after the first spiral and the boxed passage at
  the second maze web. Both are known here. No unseen-world claim.

### Branch selection before retry 2

With both coordinates omitted, the Labyrinth task now ranks connected
unwalked frontiers, including those reached through earlier corridors.
Open sides and a bearing from visible graves, a medallion or the Guardian
help order the search. The installed room definitions place mounds and
gravestones in the muddy final room (`map/rooms/cave/ruins.lua`, 491–506).
A marker cannot complete the task.

On the revealed map from 11:25:35, the proposed next step returns east
toward unexplored branches, avoiding the boxed web to the west. With only
the observations after rejoining at 11:32:44 the proposed step is also
east. These are replay choices. The directional crossing above was the
result of an explicit western goal. Retry 2 starts from separate verified
copies of both day-7 saves in pair 12.

### Rush 01, second known-map retry, part 1

* Clean `d0de57bec9a37ed8112e0b321756e37a3004787a`, Windows 0.19.15,
  UTC 11:41:20–11:57:04. Resumed from a verified copy of the paired day 7
  snapshot 12. Withdrew six carrots and cooked seven green caps after
  repositioning by the fire. Collected ten lichen and up to twenty bulbs.
  Day 8 at 11:53:48.362, first BRICK underfoot at 132 HP, 148 hunger,
  129 sanity, 240.625 packed, 16 bulbs. Two cooked caps brought sanity to
  159. The eastern spiral reached the military junction at 11:54:27.
* At 11:54:34.174 a completed move was followed by the next bridge command
  five milliseconds later. The local encounter trace shows a damaged rook
  winding up 3.42 units away (frame 1). The controller entered full
  avoidance at the handoff. It circled the west pocket twice and crossed
  the eastern room. The last living sample on day 9 had 94 HP, 131 hunger
  and 138 sanity. Both shards saved and exited cleanly. Archived pair 16.
  No maze or Guardian in this segment. Of 109 walks, 95 succeeded, five
  failed and nine were cancelled. Observed clear idle was 187.483 s out of
  904.667 s. No ghost, prediction, manual takeover or report gap.
* The 0.19.16 test reproduces the interrupted handoff and checks that a
  committed charge still prompts a sidestep. A separate two-rook case
  tests the open lane, transverse charge, resumption and station buffer.
  Live checks pending. The absent replacement bat stock, gold tools and
  living logs remain expedition kit shortfalls.

### Rush 01, second known-map retry, part 2

* Clean `c687a717e34a808a9b3c1978b22f0b8265460d78`, Windows 0.19.16,
  UTC 12:03:34–12:06:08. Day 9 pair 16 restored at 94 HP, 131 hunger,
  138 sanity. A top-up at 58% lamp fuel under rook pursuit led to a
  retreat and a cancelled refuel action. The fuel increase was visible.
* The new movement controller crossed the eastern military room under
  pursuit at 96 HP. At 12:04:46.726 Wilson started west from the fifth
  waypoint. At 12:04:46.951 the planner cancelled that move for perishing
  lichen with 141 hunger, two rooks and a bishop targeting him. The local
  retreat entered clearance at 12:05:07.476, then a rook resumed pursuit
  before the required two seconds elapsed. Two more hits in wild.
  Saved both shards in pair 18, last sample 75 HP, 130 hunger, 118 sanity.
  No ghost, gap or takeover. No Guardian.
* The upcoming planner preserves movement through mob pursuit while food
  and lamp fuel have ample margin. On the three observations at 12:04:10.273,
  12:04:46.952 and 12:04:47.190, the revised policy picked the supplied walk
  with no interruption. This replay says nothing about the next game tick.
  Retry 3 uses a hash-verified copy of retry 2 pair 16 to test the crossing.

### Rush 01, third known-map retry

* Clean `a5b508efb60ed5cffb439985962d0f5cefadb53f`, Windows 0.19.16,
  UTC 12:10:49–12:13:17. Restored retry 2 pair 16 at 94/131/138 on day 9.
  A refill before aggro succeeded. Five consecutive waypoints crossed
  the east field. An earlier rook joined on the next leg. There was no
  meal cancellation, but pursuit differed from the previous trial.
* At 12:11:58.735 a completed sidestep was followed by an escape from
  the skidding rook. At 12:12:45.137 a bishop interrupted the handoff.
  Wilson crossed the connecting BRICK without taking the south turn.
  Three walks failed during emergency-light restoration despite 60%+
  carried lamp fuel. Last sample 67 HP, 139 hunger, 113 sanity, spare
  helmet automatically equipped. Saved and verified pair 18. No arrival.
* For 0.19.17, test return to normal travel during a recovery from
  clockworks alone. A waiting walk gets no early receipt. Explicit
  combat, mixed pursuit, blaster warnings, stations, manual control,
  orphaned ownership, web-edge clicks and lack of a lit lantern retain the guard.
  Retry 4 starts on its own verified copy of retry 2 pair 16.

### Rush 01, fourth known-map retry

* Clean `78bd7811a9b3a2f93e67b70d95e8badb7f980a1f`, Windows 0.19.17,
  UTC 12:19:28–12:21:59. Day 9 pair 16 of retry 2. First three
  waypoints completed. The first recovery handed back to passage. No
  damage on either military approach. On the second crossing, at
  12:21:02.721 a rook sidestep began. An ordinary bishop joined.
  The trace records a ham bat equip, failed action and darkness retreat.
  Wilson returned north to the first spiral. Saved pair 18, last sample
  98 HP, 134 hunger, 119 sanity. No arrival.
* A bishop joining an in-progress rook dodge reproduced the missing
  group separation in the fixture. Version 0.19.18 routes an ignored
  joining clockwork through local protection and movement instead of a
  weapon change. Test from another copy of retry 2 pair 16.

### Rush 01, fifth known-map retry

* Clean `1ef34fd47556bf7289e175fea717ea55a78322ee`, Windows 0.19.18,
  UTC 12:25:06–12:27:32. Day 9 pair 16 of retry 2. Aiming through
  military kept the second leg west along the same corridor. Four
  armored hits (97 to 61 HP) during two detours. Local passage resumed
  during the second recovery at 12:26:21.346. Eating lichen interrupted
  travel. One busy receipt and a retry before the south turn. No
  prolonged trip back north. Wilson reached the connector at 12:27:01,
  ate eight petals, then saved pair 18 with 71 HP, 145 hunger and
  114 sanity on day 9.35. See OBS 05-25-06 at 00:02:04.816.
  This crossing used observed waypoints on a known map. No arrival.

* Part 2, clean `3f50cadb21ee1f4c28978d11859ba15ade3685be`, same
  adapter. UTC 12:30:38–12:33:30, OBS 05-30-38. Pair 18 restored at
  71/145/114. The automatic search followed the connector and picked
  south. Once two dens came into view it reversed toward the western
  dead end at 12:31:40. Explicit lanes resumed south. Edge moves
  oscillated by a convex corner, then a supervised slide cleared it.
  A checked ground click from a lip to clear brick bent into the web
  at 12:32:42.244. Two droppers acquired Wilson, four in the ensuing
  retreat. Saved pair 20 alive, last sample 32/133/90. No arrival.
  Full 0.19.18 suite passed 603 with two Windows symlink skips.

* Next hypothesis from local decision replay. Price revisited lanes,
  check a turn using the actual landing on the near face of the tip,
  and require edge steering when crossing beside webbed brick on the
  overhang. In 12:31:40.470 the new choice advances south. In
  12:32:09.610 it turns east. In 12:32:41.904 it keeps steering along
  the web. Test on a separate copy of retry 5 pair 18.

### Rush 01, sixth known-map retry · day 9 encounter

* Clean `9c16f553016eb727a972def804ebb410ab59ea04`, Windows Steam
  768736, 0.19.18, Lag Compensation off. UTC 12:38:21–12:41:20.
  Used retry 5 pair 18, itself through retry 2 pair 16 and the original
  pair 12. This is a supervised route result on the development world.
  The fresh attempt died. No completion credit toward the fresh target.
* The autonomous maze task recovered from a movement stall, cleared the
  first webbed bend, and took the eastern fork. Supervised lanes then
  checked a dead end, returned to the fork and continued along the other
  side. Three short guarded ground clicks followed the irregular brick
  connector around mud. All seven directional passes succeeded. No
  sampled web contact, damage, Wilson attacks, ghost, manual revocation or
  observation gaps in this segment. 51.592 clear idle seconds in
  141.795 observed, of which 50.206 were outside tasks.
* At 12:41:11.272, day 9 + 0.73531, a living Guardian was on connected
  ground. Wilson had 72 HP, 132 hunger, 97 sanity, 161.46 usable packed
  hunger, two full helmets, a 48 damage bat, a lit 64% lantern, 14 bulbs
  and a 74% torch. No spare skins, meat, gold tools, living logs or
  dedicated healing. The Guardian had already acquired Wilson. Its
  attack animation triggered avoidance just before the stop. The
  launcher recorded a pending stop. The matching native receipt returned
  stopped at 12:41:11.817 in the trace. Closing distance fell from 16.28
  to 6.61. Movement still reported at shutdown. Treat this as a live
  encounter on resume. Both shards saved snapshot 20 and exited cleanly.
* Recording offsets from the local OBS clocks, 2026-12-19. Retry 2
  04-41-20 at 00:45.483 cave entry, 07:15.115 lichen, 12:27.672 brick.
  Retry 5 05-25-06 at 01:54.789 maze connector. Retry 6 05-38-21 at
  00:29.017 brick, 00:34.976 first web, 02:49.174 verified Guardian.
  Confirmed video and nonzero audio locally. At 02:50.510 the Guardian
  is visible beside the column. The clips span checkpoint restores.
* Independent BehaviorChecker passed the limited sighting, paired
  save, no Wilson attacks and improved food. It blocked any claim of
  no hostile attack, safe stationary handoff, complete kit, fresh
  autonomous success or training readiness.

## Rush 02, fresh development world

Before joining, try the same native rules with a stronger departure kit.
The original surface trace saw a wormhole at 08:15:30. Wilson used it
at 08:40:06 on day 4 after returning through another pair. The search
also had 52 twigs in hand on day 3. Trial changes for this opening:

* Meat uses the savanna and rocky search preferences. Previously the
  general food category took priority and penalized rocky terrain.
* After three searched sectors and no reachable objective, try an
  earlier unpaired wormhole in daylight when fed, lit and sane. Cost
  one witnessed shortcut and reacquire a live entrance for each jump.
* Leave stack space above 32 twigs and 36 grass when foraging plants on
  unlimited orders. Loose items and explicit demand retain priority.
* Preserve the full first attempt as one world group regardless of the
  outcome. Evaluate stock and time at science, descent and the Guardian.
  The survival, navigation, play, runner, arrival and maze tests passed
  349/349 before the opening.

### Rush 02 · fresh outcome

* Clean `d96b8b35050c6b51074ad8c68bc9dd0cd671a782`, Windows Steam
  768736, adapter 0.19.18, Lag Compensation off. UTC 12:54:22–14:00:15
  on 2026-12-19, recording 05-54-22. One supervised fresh attempt.
  14,388 living samples, 517.094 seconds clear idle in 3,876.738
  observed seconds, one gap. 879 succeeded, 20 failed and 116 cancelled
  commands excluding stops. Steering included MCP waypoints, work
  orders, stops and native item actions. Zero manual input revocations.
* The opening still spent the first flint on an axe. Four pig heads
  funded eight skins. Day 1 backpack. Two tallbird kills on day 3 gave
  four confirmed meat at a cost of 60 HP and 76% of the log suit.
  Placed the engine by day 4.12. First dip day 4.27 at 26:02.216,
  returned for the lantern by 4.39. Extra exploration for living logs
  found none. Day 6.14 fresh ham bat. Day 6.215 descent at 41:32.533
  with 145 health, 137 hunger, 189 sanity, two full helmets, five spare
  skins, a spare spear, gold axe and pick, four blue caps and two big
  meat in the beard. Added four more caps underground.
* First mud day 6.4. A southern detour reached red mushrooms.
  At 13:49:30 a passive chained Daywalker kept the controller circling
  a target inside its avoidance distance until a supervised reroute.
  Followed light flowers north to lichen by day 8.10. First monkey hut
  8.24. A Slurper displaced a helmet and Wilson made a replacement.
  Lost 30 HP to worms. Two wings restored 16. The next rocky bridge
  led to another monkey village, walls and brick on day 8.68.
* The first rook and bishop cost 12 HP. The western rock arm and
  southern spur ended at chasms. At 13:59:09 the eastbound route
  encountered a bishop beside a Nightmare Light. Repeated flanks
  competed with the pathfinder. An explicit stop and a new waypoint
  at 13:59:33 also failed. The cycle went wild at 13:59:39.190.
  Last living sample at 13:59:57.081 had 4 HP, 138 hunger and 60 sanity.
  Death at 13:59:57.417, then ghost. No Guardian. Both shards saved
  pair 12 and exited 0. Both save directories archived and hash checked.
  The BehaviorChecker blocked acceptance. Prioritize projected attacks
  over spawn sites when trapped and bound repeated unproductive flanks.

## Rush 01 · entrance replays

Both trials used the clean Windows revision
`64e19d347c95ebc0c2c11f2484995e7ad07d7772`, adapter 0.19.19 and
Lag Compensation off on build 768736. Each loaded a hash-checked copy
of retry 5 pair 18. Both shards saved and exited 0 on pair 20 in
separate directories. Each archive verified. No Guardian in either.

* Retry 7, UTC 14:12:25–14:15:38 on 2026-12-19, recording 07-12-25.
  Retained bridge map history. A single maze order took the western arm
  past a bishop and webs. It ran out of checked steps on a lip near a web
  at 14:15:19. 579 living samples. 18.828 clear idle seconds in 154.818
  observed. 16/17 directional passes and 53/54 walks succeeded. Saved
  alive with 73 HP, 143 hunger and 96 sanity.
* Retry 8, UTC 14:17:52–14:22:16, recording 07-17-52. Isolated bridge
  map memory. The first order blocked on sparse observations. The
  second went west and stalled on the inside of a bend. One directed
  edge pass and two lane orders returned to the fork. Resumed search
  went east, checked a dead end and turned back. At 14:20:37.035 two
  droppers targeted Wilson next to a web while the observed tile was
  still clear. The planned diagonal passed within 0.06 of the corner.
  Escape reversed through the same lanes repeatedly, attracting more
  spiders. Last living HP 5, hunger 137 and sanity 86. Ghost at
  14:21:34.182. 725 living samples. 37.130 clear idle seconds in
  192.996 observed. Restored the original map with a hash check.

### Retry 9 · one order from the Labyrinth entrance

* Clean `b99389bf3a02e0ed8d791a6fc7a74fdda416d42b`, adapter
  0.19.19, Windows Steam build 768736, Lag Compensation off. UTC
  2026-12-19 14:30:16–14:32:09. Recording 07-30-16. Native cave
  checkpoint from retry 5, snapshot 18. Digests agree on both worlds
  and Wilson. Health, hunger, sanity and inventory matched on load.
  The game clock advanced about 40 simulated seconds across the restore.
  Isolated bridge map history, then restored and hash checked it after
  shutdown. Map visibility and earlier development on this world remain.
* Wait for the local survey. Use a walked narrow neck and the mud behind
  it to favor depth at early forks. Leave a margin at web corners,
  recognize the measured inside lip and try another checked branch when
  the best one has no clear route. 314 targeted tests passed.
* A single Labyrinth task at 14:30:47.197 crossed the first fork inward,
  backed out of a dead end and used the other edge of the web that
  triggered spiders on retry 8. The final connector followed observed
  brick along the mud. No steering during the search. One failed walk
  into chess junk at the entrance recovered automatically. All 14 edge
  walks succeeded. 296 living samples, 78.83 observed seconds, zero
  clear idle seconds and no gaps. First connected sighting 14:32:03.456
  at 01:46.829 in the video, 76.259 seconds from the order. Verified
  the picture, sound and synchronized playback at 01:47.830.
* Day 9 + 0.60795. 72 HP, 142 hunger, 103 sanity, 169.8 packed hunger,
  two full helmets, 48.46 damage bat, 14 bulbs, 77% lantern stowed while
  lit and 74% torch. Missing healing, spare meat, skins, gold tools and
  living logs. No observed Wilson attacks or damage. Guardian targeting
  on first sight at 14.94, closing to 6.06 units. The task ended blocked
  on purpose. The stop succeeded at 14:32:03.989. Last HUD still said
  moving. Both shards saved snapshot 20, exited 0 and were archived.
  Treat the save as an immediate encounter. Independent BehaviorChecker
  passed only the restored entrance, one order, living sighting, no
  observed attack by Wilson or damage and paired save.

## Rush 02 · day 9 replay

* Clean `bfc26cbdf8beccb20885e03e9a1b7f4ceec252a0`, adapter
  0.19.19, Windows Steam 768736, Lag Compensation off. UTC 14:39:35
  to 14:43:10 on 2026-12-19, recording 07-39-35. Supervised retry 1,
  both shards from archived pair 10. Day 9.091, 127 HP, 142 hunger,
  70 sanity and eight blue caps. Exact position and stock checked.
* The upper approach to the eastern station arm was passable, though
  a knight engaged at the turn. Sighted a chasm across the eastern tip.
  Autonomous flight drew a bishop, another knight and two nightmares.
  Reached the return bridge at 14:41:14 with no damage. No controlled
  comparison with the earlier fatal bishop route.
* A second route toward southern mud was overtaken by native escape.
  Up to 14 shadow monkeys targeted Wilson in wild. After one turn at the
  rim he retained 91 HP. At the next turn he was pinned on the overhang.
  No safe stop for healing. HP 7, hunger 115 and sanity 55 at 14:42:57.350.
  Zero HP at 14:42:57.576, then ghost. No Guardian. 648 living samples,
  21.297 clear idle seconds in 172.548 observed. Both shards saved
  snapshot 12 and exited 0. Archive digests verified.
* 409 targeted tests passed after limiting the incidental axe change to
  an explicit pickaxe order. Replaying the opening observation at
  12:57:16.570 with the recorded shopping list now proposes searching
  for loose flint. The opening, earlier meat and bait pickup, and healing
  changes remain pending live verification.

## Rush 02 · northern village

* Retry 2 on clean `3f6ae0e2ac1d59ca219f9c512c54541759cfa107`,
  adapter 0.19.20, Steam 768736, Windows, Lag Compensation off.
  2026-12-19 14:50:30–15:04:09, OBS 07-50-30. Verified pre-join
  snapshot 9 on both shards, including hashes against the fresh run's
  archive. Day 8.085, 150 HP, 141 hunger and 115 sanity. Supervised
  waypoints from earlier sightings with a stop and replan after dodging.
* Northern branch traversed in calm, banquet reached by day 8.87 with
  150 HP. A broken altar, chasm, armory and brick across a second
  chasm. No verified entrance. Two partial torches, 14 bulbs,
  eight blue caps, nine cut lichen and two meat still carried after
  the last carrot. Only 14 usable packed hunger at the sanity floor.
* In wild, one worm led to a long retreat around mud. During the
  return two nightmarebeaks drove Wilson back south through the hall
  into the village at dawn. Broke out of the first shadow monkey pin
  at 46 HP. Nine pursued into the hall. Pinned next to a chair.
  At 15:03:43.234, 2 HP, 124 hunger, 36 sanity. Zero HP at
  15:03:43.468, day 9.671, then ghost. No Guardian or safe healing stop.
  Both shards saved pair 12 and exited 0, archive digests verified.
  2,855 living samples, 68.087 clear idle seconds in 761.595 observed.
  These samples cannot attribute delivery of the short escape to the
  modified branch alone.

## Rush 02 · western crossing

* Retry 3, clean `67a9123fec11316b534526d43804bb2e96e44846`,
  adapter 0.19.21, Steam 768736, Windows, Lag Compensation off.
  2026-12-19 15:18:13–15:28:30 UTC, OBS 08-18-13. Restored pair 9
  with both survivor and shard hashes verified, day 8.099, 150 HP,
  141 hunger, 115 sanity. Supervised MCP using prior sightings.
  Crafted a new ham bat with both meat, dropped the older one.
  Long waypoint sequences reached the village by day 8.39. A flight
  through the previous banquet pinch cost 9 HP. Food restored it.
* West of the hall past multiple clockworks, the last directed leg
  gave way to native flight from a bishop. A 71.182 s clear idle
  during supervision left Wilson in place into wild. From 15:27:15
  native flight carried Wilson through mud, across brick at 15:27:25.869
  and past webs, spiders and two nightmarebeaks. No maze command
  accepted during flight. No attribution to the maze planner or to
  one particular change to the escape code.
* First connected living Guardian at 15:28:19.524, day 9.297,
  22.91 units, targeting, just outside the camera. 150 HP, 119 hunger,
  62 sanity, 39.06 usable packed hunger. Two helmets (89% and full),
  ham bat 56.14 damage, lit lantern 42%, 17 bulbs, 8 blue caps, both
  gold tools and 4 skins. No living logs or meat left. No attack
  observed by Wilson or the Guardian. Stop issued 11 ms later,
  confirmed at 15:28:20.093. Movement flag still set. Nearest beak
  within 5 units, two droppers also targeting. Expect immediate danger
  on resume. Paired snapshot 12 saved, exit 0, archive hashes checked.
* Fresh-context checker passed the restored living approach only.
  2,160 living samples, 110.972 clear idle seconds in 575.902 observed.
  81/88 successful non-stop receipts, 3 failed, 4 cancelled.
  Local Chrome replay at 10:06.007, 150/119/62, audio RMS 0.0279
  in the preceding chase. Checked all five linked clips and 4× speed.
  Full suite 620 passed, two platform skips. Training gate blocked.

## Rush 03 · first surface session

* Fresh supervised Wilson, Windows Steam 768736, Lag Compensation off.
  Clean `c4338f1f7eecd4b9a2d1f0c0ffb5765383c92d4a`, adapter
  0.19.22, 2026-12-19 15:35:37–15:56:29 UTC, OBS 08-35-37.
  Character select, fresh day 1 surface, empty kit, 150/150/200.
  Started with the Rush 02 shopping list. Later adjusted gold, skins
  and hunt order, used directed waypoints past a stalled coast,
  directed a pig head detour, and supervised the Tallbird approach.
* Pickaxe before torch at day 1.23. Wilson made gold from nitre.
  Killed a mole, picked up the morsel and recovered his bait.
  First night pack, shovel and spear. From the first suit rope to the
  finished suit, about 359 units walked in 85.914 seconds. Visible
  grass just outside the kit search radius vanished in darkness.
  Day 2, three pig houses and a Touch Stone site yielded 14 skins.
  A third morsel funded one meat. Seven gold in the backpack.
* On the hunt, saw a bird before crossing the nest on a long click,
  but did not equip in time. Two retreats. 150 to 100 HP at 15:53:03,
  then recovered 16 with wings. Normal planner put on the suit at
  15:53:21 and equipped the spear. Three more hits cost 30 HP and 38%
  of the suit. Kill confirmed at 15:54:01.611, 24 observed swings in
  25 attempts. Meat 1 to 3 by 15:54:03.271 before returning for the bag.
  No second nest in this fight. The two-nest change remains untested live.
* Backpack landed 0.599974 units from a berry bush with clearance 0.6.
  Repeated approaches and a supervised pickup failed even from the near
  side. Saved latest pair 6, archived and checked both file sets. Last
  living day 3.622 at 87/134/175 in the log suit, backpack still on the
  ground. No rollback. 4,471 living samples, 38.051 clear idle seconds
  of 1,214.167 observed. Non-stop receipts 482 successful, 8 failed,
  58 cancelled. All eight attack commands succeeded. 620 tests passed,
  two platform skips. Training gate blocked.
* Before this run an offline controller comparison used the 48 poses
  around 24 hit recovery steps in Rush 02. Assuming clear terrain, all
  18 poses preceding the second bird's approach increased projected
  clearance of its nest at the next bait, median 2.15 units. All six
  two-bird poses preserved the original choice. This measures geometry.
  Aggro and damage effects need a separate live result.

## Rush 03 · second session

* Windows Steam 768736, Lag Compensation off, adapter 0.19.23, clean
  `420f3f49c0f83919b404667c570d5f6f8f7be03e`. 2026-12-19
  16:05:57–16:52:45 UTC, OBS 09-05-57. Resumed latest pair 6,
  no rollback. Day 3, 87/134/175. Supervised MCP shopping, hunt
  and travel, with explicit route changes during escapes.
* Retrieved the same dropped backpack by the bush at 16:06:39, gained
  one, equipped with seven gold and 14 rocks inside. Day 4.21 alchemy,
  both gold tools, fresh bat and helmet. First descent day 5.26. Seven
  bulbs, back to surface for lantern, down again day 5.50 at 143/145/193
  with 12 carrots, 4 blue caps, 2 helmets and 5 spare bulbs.
* 29 grass interrupts in the first cave patch without a harvest.
  Repeated stops on the green mushroom bank. Directed the scout north,
  then east across the mud, past Daywalker. Saw lichen day 6.77,
  harvested ten. Barrel by 6.92. Village webs on mud, then military.
  Waited through wild. Northern crossing, western broken altar,
  eastern intact altar around day 8.3. Eastern rocky loop returned to
  the same hall. On the way south, repeated flight between rooks.
  From 149 HP to 50, one helmet broken. Replaced the helmet, ate a
  blue cap and killed one horror. Nine lichen spoiled.
* Retargeted north past rooks, then west toward the village. During
  wild, flight led around the military hall, then into a northeast
  corner with two fast shadows and a horror. Final retarget to the
  west lost to flight. Attempted stop and heal. Ghost at day 9.47
  before the eat resolved. Last living sample 2/93/14. Pair 14
  saved and archived, both hashes verified. No Guardian.
* 10,092 living samples, 551.386 clear idle seconds in 2,736.111,
  including the deliberate wait. 486 successful non-stop receipts,
  19 failed, 106 cancelled. 624 tests passed and two platform skips.
  Training gate blocked. Before this run, the cave routing change
  agreed with the following four seconds of observed travel on
  168/219 moving samples versus 51/219 in nine earlier windows
  (cosine at least 0.7, displacement over nine). Strongly backward
  choices fell from 113 to 15. Three regressions. This comparison
  measures heading agreement only.

## Rush 03 · retry 1

* Windows Steam 768736, Lag Compensation off, 0.19.24, clean
  `c62d89e02b3f7d9db94d63594f1c3e3a7c839917`. 2026-12-19
  17:08:28–17:32:59 UTC, OBS 10-08-28. Separate copy of pair 9,
  both shard files verified. Supervised route with the earlier
  observed map. Armed provisions before reconnecting. Restored at
  144/139/173 on day 6 with both helmets, 11 carrots, four blue caps.
* The scout backed away from a stalled crossing, then headed west.
  Redirected it north to the mud. Lichen day 6.53, previously 6.77.
  A slurper knocked off a helmet, the player made a replacement.
  The southern village ended over rock lobster terrain. On the way
  back a waypoint turned out to be inside an algae pillar. A worm,
  slurper and then shadows chased Wilson through the lichen field.
  Crossing the map in wild cost four HP. Dawn still had monkeys
  targeting Wilson in 424 of 430 observed frames. After the last
  targeting slurper disappeared, an old shadow position delayed
  release by about 15 seconds beyond the two-second clearance check.
* Directed the player back through the northern village. Released a
  stalled route near a slurper. The rocky causeway beyond the pods
  led to mud and two FAKE_GROUND tiles, consistent with the Atrium.
  The middle passage and northwest lichen field ended at chasms.
  Gathered six lichen, ate two. Stopped alive south of the field.
  Last observation day 9.09, 150/129/37, two helmets, 21 spare bulbs,
  four blue caps and four lichen. Low sanity. No Guardian.
* Saved and archived both shards at pair 14. 5,359 living samples,
  156.476 clear idle seconds in 1,431.406, 213 successful non-stop
  receipts, 15 failed walks and 16 cancellations. 627 tests passed,
  two platform skips. Training gate blocked.

## Rush 03 · retry 2

* Windows Steam 768736, Lag Compensation off, 0.19.25, clean
  `6edf3a6e4d5a90885aefdb747ccd31e164efa287`. 2026-12-19
  17:43:36–17:50:55 UTC, OBS 10-43-36. Supervised copy of original
  pair 10, both shards verified. Earlier observed atlas retained.
  Provisions armed before joining. Day 7.107 with 150/140/131,
  247 packed hunger, two full helmets and 19 spare bulbs.
* From the northern village, a thin eastward mud path by a pod
  connected to rock, then the Sacred Banquet on day 7.18. Followed
  bricks on mud into the maze by 7.25. The narrow connector stopped
  the automatic search. Crossed under supervision along the western
  edge of a den. The maze command then ran for 47 seconds before
  oscillating in a closed arm. Moved to the opposite bank, followed
  the edge and restarted search. Still 150/141/104, full helmet
  and 172 packed just before the last bend.
* At 17:49:36 the native walk curved onto a web. Two droppers,
  then four after another curved retreat across the same web.
  Redirected south, seven pinned Wilson at the dead end. One helmet
  destroyed, spare equipped, attempted heal cancelled. Last living
  2/131/36. Ghost day 7.91. No Guardian. Saved and archived both
  shards at pair 12, hashes verified. 1,441 living samples, 151.448
  clear idle seconds in 384.015, 84 successful non-stop receipts,
  10 failures and four cancellations. Training gate blocked.
* Prior offline review of 2,459 walks flagged one failed hole and
  one cancelled pillar approach as enclosed, zero of 1,924 successful
  walks. Replay projected earlier release after the old shadow in
  retry 1. Neither particular change has a matched live comparison.

## Rush 03 · retry 3

* Windows Steam 768736, Lag Compensation off, 0.19.26, clean
  `c2db9dc967671b659cf2df1e830c98b21f4b552f`. 2026-12-19
  18:05:59–18:18:42 UTC, OBS 11-05-59. Separate copy of original
  pair 10, both shards verified. Earlier client map retained.
  Provisions armed, reconnect to day 7.10 with 150/140/131 and 247
  packed. Directed the Sacred route to the first brick bend by 7.18.
* Search took three steps then stalled. Supplied two waypoints to
  the staging tile. From there the new planner aligned, skirted the
  entrance web and crossed the two bends on its own. First arrival
  at the dry lane about 37 seconds after the initial bend, previously
  over 130 seconds. Explored the east and west arms, then directed
  the northbound route. Passed the former boxed spur. One outside
  corner oscillated until a 0.3-unit change to the target. The
  alternate northern branch ended beyond the earlier dead end.
* Returned south. A bishop hit Wilson for 12, then twice more after
  eating wings and attracting droppers. Rerouted through the junction
  to the upper eastbound passage. Restarted the search at a vase.
  The chair and vase both left a walking flag after successful arrival.
  Spotted a thin connector to mud off the middle of three northern
  branches. Directed Wilson back and supplied the final four clicks.
* First sight at 18:18:19.137, Guardian targeting at 19.13. The
  Guardian chased Wilson out of the room. Connected at 18:18:29.877,
  day 8.59066 at 9.91. Stop cancelled a bulb harvest. Receipt after
  512 ms, stable last three positions despite movement tag. Enemy
  attack animations, no Wilson attack or damage from the Guardian.
  Day 8.59 snapshot 122/136/71, 17.19 packed, 4.69 neutral, four blue
  caps, 14 bulbs, 75% lantern, 54% and full helmets, 11 skins,
  backpack, both gold tools, 47.02 damage bat and three torches.
  Low reserves. Both shards saved pair 13 and archived with verified
  hashes. Six local replay links checked including the OBS frame
  at 12:30.782 and nonzero decoded audio.
* 2,678 living samples, 79.971 clear idle in 717.284 seconds, 306
  successful non-stop receipts, six failures and eight cancellations.
  Independent review passed for the supervised retry only. Blocked
  for no engagement by either side, a fresh world, generalization
  and training. The first committed-attack trace was later than the
  first visible attack animation. Full suite 631 passed, two platform
  skips, then one more entrance negative test passed separately.

## Rush 03 · retry 4

* Windows Steam 768736, Lag Compensation off, 0.19.26, clean
  `e64f3cef728cf48d9f22f2f1bb2d42f6baaeec15`. 2026-12-19
  18:29:39–18:34:12 UTC, OBS 11-29-39. Separate verified copy of
  original pair 10, Survival. Supervised with the previous route in
  mind. Archived the planner's navigation file before launch and
  restored it after exit. New observations only in the planner.
* Rejoined day 7.095 with 150/140/131 and 247 packed. Directed the
  Sacred route. Sparse terrain survey stalled the first bend. Moved
  to the next bank and gave an edge target. The planner handled the
  two bends. About 56 seconds to the dry lane. Redirected the first
  fork, then one maze order around 18:32:12 traversed the webbed
  banks, turned east through the clipped corner and reached the room.
* Connected at 18:32:48.375, day 7.42710, 19.02 units. Guardian
  targeting, no attack by Wilson. 150/141/118, 209.375 packed,
  75 neutral, four blue caps, 10 lichen, 20 bulbs, 79% lantern,
  two full helmets, both gold tools, 50.38 damage bat, 11 skins.
  Stop succeeded, both shards saved, verified archive of pair 12.
  Local replay at 03:08.653 checked for picture, sound and alignment.
  All seven linked replays passed in Chrome.
* 600 living samples, 47.601 clear idle seconds in 160.059 observed,
  61 successful non-stop receipts, one failure and three cancellations.
  Independent audit passed for the supervised retry. No Guardian
  attack in 1.39 seconds of observations. Targeting persisted.
  Full suite 636 passed, two Windows symlink skips. Training blocked.
  Rush 04 is reserved for a fresh supervised
  validation of this build, with no restart or earlier route knowledge
  counted towards that result.

## Rush 04 · fresh validation

* Windows Steam 768736, 0.19.26, clean
  `5260b932b3850fa9bffa59cbe68764eb3dde072b`. Survival, Lag
  Compensation off. 2026-12-19 18:37:29–18:49:03 UTC, OBS 11-37-29.
  Supervised from character selection, day 1, 150/150/200, no kit.
  The same opening list as Rush 03. No rollback or save resume.
* Two twigs, two flint and three reachable twiggy trees by day 1.16.
  Walked off to seek more loose twigs. Lost 30 HP to merms on a meat
  detour. Redirected toward the grassland. The travel task used the
  two twigs for a torch. Passed through savanna, found a large gold
  field, reached the north coast. Directed the return to forest.
  Four loose twigs collected at night, cleared a merm. Saw a sinkhole.
* Day 2 pickaxe, axe, hammer. Recovered to 131 HP after a butterfly.
  Returning to the known gold field, a merm forced a retreat toward
  another. 30 damage then stranded on the shore near passable grass.
  No outward leg. Lost another 90 HP. Sent stop and an inland move
  too late. Last living 11/135/180. Ghost day 2.43. Both shards
  saved pair 5 and archives checked. No Guardian. 2,397 living
  samples, clear idle 34.111 in 645.130 observed seconds. 189 successful
  non-stop receipts, five failures and 27 cancellations. Training blocked.
* Retired to development after scoring. In a fresh, isolated pickaxe
  plan at each of 1,663 recorded observations, 47 walks changed to
  axe crafts and 27 walks or grass pickups changed to collecting twigs.
  Also four walks toward twigs and one berry choice instead of grass.
  Repeated samples, no measured time savings yet. Pre-fix tests
  reproduced both the axe detour and the failure to turn inland.
  Reserve Rush 05 for the next supervised validation.

## Rush 05 · fresh validation

* Windows Steam 768736, Lag Compensation off, 0.19.27, clean
  `ac6a7652d5e67267b341c59220f0b5fa5ec7f80e`, 18:55:24–19:42:36 UTC
  on 2026-12-19, OBS 11-55-24. Fresh Wilson, supervised through MCP.
  First pick on day 1. Used a wormhole to mine, dismantled the field
  lab and returned to the village. Seven skins by day 3.48. Built the
  Alchemy Engine and both gold tools by 3.93. Day 4.46 bulb dip.
* The material search doubled back past old grass sightings. Directed
  it toward new terrain. Day 5.49 lantern. No big meat found. Used
  three spears instead. Day 5.79 descent with 150/145/176 and 247
  packed. Up to 17 carrots in a cave patch. Reached 21 light bulbs.
* Day 6.00 automatic snapshot 7 at a flower. A passive Slurtle Mound
  cancelled the same pickup 25 times. The new check let it proceed on
  all 98 isolated nearby observations. Keep screening active creatures.
  In the next mud fork, directed Wilson west past a briefly witnessed
  cave banana tree. The narrow southern mud leads toward the tree.
  The scout alone chose closer positions on 9/9 eligible observations
  before and after weighting unvisited trees. One choice advanced 24
  units instead of 4. This comparison held bulbs and busy state fixed.
* Wrong turn into the western tall stalagmites. At 19:41:58 a Hound
  Batilisk knocked off one helmet, replaced from inventory. Cornered
  at a cliff, the second attachment landed at 19:42:08.309 without
  another spare. 132 to 122 HP then repeated 5s and bat strikes. Sent
  stop then eat too late. Last living frame 2/128/112. Ghost at 6.88.
  No Guardian. Both shards saved pair 9. Verified 55 archived files.
  OBS checked with audio and aligned HUD at 46:42.900 and 46:43.860.
* 10,215 living observations, 375.248 clear idle seconds in 2758.815
  observed, including long supervised pauses on the surface. 729
  successful non-stop receipts, 40 failed, 149 cancelled. Training
  blocked. Retired to development. Reserve Rush 06 for fresh validation.
* On 0.19.28 the client detaches an equipped Hound Batilisk without a
  spare and retries after 350 ms if the replica still shows it.
  Returned unequip on 18 non-busy observations of the attachment,
  first 225 ms after the second bite, and waited on 20 busy frames.
  Native Lua gameplay fixture passed with 1,230 packets. The next
  live retry from snapshot 7 exercises the bulb stop and mud fork.
  No live bite credit until the bite itself is seen and cleared.

## Rush 05 retry 1, 2026-12-19

* Supervised retry on Steam 768736, 0.19.28, clean
  `64bbd30f66f946187efc6d1059503cd4ea4e857b`, 19:56:16–20:35:05 UTC.
  OBS 12-56-16. Lag compensation off. Copied the original pair 7
  from archived pair 9, verified file digests at copy and both native
  pre-join receipts. Isolated route memory. Known early route. Pair 7
  rotated out of the new saves by shutdown. Original archive intact,
  both retry shards retain 8 through 13. Observed the restored Wilson
  at day 6.089 with 150/143/168 and 334 packed.
* The flower by the Slurtle Mound gave a bulb. Directed the mud turn
  after the scout headed east. Lichen day 6.20, monkey pods 6.40,
  statues 6.92, full station 7.14. Lost ground to a dead end and
  several Crawling Nightmares. Tried the military sector and both
  villages. No Labyrinth. No second Hound Batilisk attachment to
  verify the new emergency unequip.
* Directed Wilson toward the pods during wild on day 9.27. From
  20:22:12.077 to 20:26:11.852 the chase covered about 1,420 units
  of sampled travel. Up to ten simultaneous pursuers. Health held
  at 91, hunger 139 to 102, sanity 41 to 20, lantern 77% to 26%.
  Continued running beside ordinary monkeys after calm. Stopped by
  hand. OBS with audio and aligned HUD at 29:54.060 and 29:55.020.
  Avoid entering occupied villages during wild, especially at a rim.
* Eight lichen receipts at 109–140 hunger and at most 41 sanity.
  The serving at 20:32:50 left 3 sanity. Later killed two shadows
  together and recovered 30 sanity. Saved day 10.85 with 77/144/24.
  No Guardian. Both shards saved pair 13. 53 archived files. 8,594
  living observations over 2,292.022 s, 322.898 clear idle seconds
  including long supervised pauses. 347 successful non-stop receipts,
  41 failed and 22 cancelled. Training gate blocked.
* For 0.19.29 check the sanity cost of every lichen serving and limit
  discretionary gathering at low sanity. Replayed 939 observations
  with lichen, hunger above 75 and no busy or active combat state.
  Fixed destination, varying the meal flag. Batch eat choices fell
  from 15 to 0 with a fresh meal and from 234 to 0 mid-meal. Repeated
  observations, no live outcome inferred. Let the client disengage
  from ordinary monkey followers once calm is observed. Tested missing
  sightings, renewed pursuit, an attacking monkey and Slurper strikes.
  Both changes await the corresponding conditions in Steam.

## World 6 · fresh validation, now development

* Windows Steam 768736, clean `d3c465b591edb190baa4ad315e1711b7455f247c`
  with installed 0.19.29, prediction off. Supervised 20:51:37–21:38:20 UTC
  Dec 19. Day 1.31 first play. Four pig heads gave eight skins, first
  bulb dip day 3.38, lantern and helmet day 3.82. Two beefalo separated
  and killed for meat. No hits on Wilson in the first hunt, one in the
  second. Bat made day 4.25. Descent 5.07, blue mushrooms, lichen 5.62,
  barrels 5.86, first statue 6.17. Two helmets, six stored meat and
  twenty bulbs. A long north detour and stalled waypoint near active
  fissures cost most of the quiet phase.
* Wilson and the pack entered the Labyrinth in wild. At 21:37:46 he
  had a dry landing ahead, but on detecting the web underfoot he
  stopped and doubled back. The next dry 12-unit turn ended in a spur.
  Ghost day 7.06. Last living sample 1/122/69. No Guardian. Archived
  55 files at paired save 10. Pair 7 opens day 6 and 8 the chase.
  10,208 living samples over 2,734.307 s, 280.959 clear idle seconds.
  687 successful non-stop receipts, 23 failed, 84 cancelled. Gate blocked.
* 0.19.30 keeps an existing movement order off the same occupied web
  only with a dropper encounter, a visible dry finish of at least two
  units and continued footing, light and opponent clearance. The prior
  code failed the occupied-web fixture. Other cases cover dry origin,
  another patch, unseen ground, short landing, unsafe leg and no droppers.
  Live test pending. World 7 reserved for fresh validation.

## World 6 · retry 1 from the chase

* Same installation, clean `894030dc85d056344cedb5731d5c9d2248fe4bd0`
  with installed 0.19.30. Original pair 8 restored on both owned shards.
  Empty navigation, prior route knowledge. Dec 19 21:46:14–22:01:19 UTC.
  Living Wilson resumed on day 7 at 115/126/83. The chase diverged.
  Reached mud at 69 health, used a blue cap. The long thin west bridge
  ended at a table. Entered at the webbed fork. Manually advanced around
  the inside corner where three adjacent destinations failed together.
* A single maze task from 21:50:28 to 22:00:31 crossed the site of the
  original loss without damage. Three Crawling Horror fights. A bishop
  chased Wilson off the safe route. Replaced the stale waypoint during
  pursuit. The client logged seven web exit checks on three legs.
  At 22:00:36 the client kept going across an occupied web to within
  0.9 units of its dry target with no loss on that part of the leg.
  Other exits were interrupted. Seven droppers in the western maze.
  One emergency cap consumed, then ghost day 8.87, last living 4/61/10.
  No Guardian. Pair 11 saved, check against original 8 passed. 3,199
  living samples over 853.693 s. 83.091 clear idle seconds. 301 successful
  non-stop receipts, ten failures and six cancelled. Training gate blocked.
* Review of the first 202 maze movement plans from 21:50:28–21:57:20
  suggested reducing credit per open side from two links to half a link.
  Frozen frames at the 21:51:48, 21:53:47 and 21:56:25 junctions now
  choose nearer branches. Existing excursions delayed those checks by
  67, 52 and 50 seconds including combat. Savings unmeasured. Count
  distinct reachable subgoals for the three local attempts. The old
  planner failed both new tests. All three historical entrance blocks
  yielded checked steps on replay. Live verification pending.

## rush-06, second checkpoint retry, 2026-12-19 22:10:46–22:16:59

* Clean `68987bdb62d546c89e4d78d07d0cb4fa6c1070a8`, Steam 768736,
  adapter 0.19.30, lag compensation off, map and camera on. Restored
  archived pair 7 under a separate root. Verified both world and player
  copies and the living survivor. Empty route memory, supervisor knew the
  world. Original pair 10 retained. No server observations for decisions.
* A single maze order after steering onto the entry lip crossed both
  previously blocked junctions without damage. The planner had retreated
  toward the entry mud and later missed a narrow western exit. Supervised
  both crossings. First connected sighting 22:16:51.491, day 6.78893,
  335.009 s from first living frame. Wilson 130 HP, 136 hunger, 96 sanity,
  129.69 packed hunger of which 54.69 neutral. Two full helmets,
  75.8% fresh ham bat, spear, lantern at 58%, 18 bulbs, ten blue caps,
  four carrots, four skins, six beard meats, 17 grass and 17 twigs.
  No living logs.
* Stop dispatched 40 ms after the sighting, receipt at 22:16:51.925.
  Zero Wilson attack attempts. The Guardian closed from 16.43 to 7.63
  units. No observed hit. Both shards saved pair 9, 49 files verified.
  Independent audit passed a supervised checkpoint arrival and blocked
  any claim of no hostile windup, safe resume, fresh completion or
  training readiness. 1,262 living observations over 336.322 s, 55.948
  clear idle seconds. 112 successful non-stop receipts, four failed,
  five cancelled.
* Active encounter history showed a Guardian windup on first sight,
  443 ms before the completed history. Check both sources in the runner.
  Regenerated derived playback data. Local Chrome verified all 12 video
  jumps, 4× playback and the attack cue at 06:04.958. Lift shadows
  makes the Guardian visible against the darkness at 06:06.020. The
  original OBS video and game lighting remain untouched.

## rush-06, third checkpoint retry, 2026-12-19 22:31:44–22:36:22

* Clean `9e63d5c73c901d55d72f8fda74429bee04d66c7b`, Steam 768736,
  adapter 0.19.30, prediction off, map and camera on. Fresh copy of
  pair 7, verified worlds and survivor. Blank navigation, known route.
  Full tests 646 passed, two Windows skips. The slurper took the first
  helmet. Automatic removal, re-equip and replacement. 23 supervised
  travel waypoints to the entrance. No bishop hits.
* From 22:34:05 the maze scout lined up beside the entrance web,
  crossed first try and reached the far fork without a correction.
  One directed lane back to the western bank after the search turned
  east. The second scout automatically staged and followed the web all
  the way to the mud approach. Across these three tasks, 75 of 76 actions
  succeeded including 23 of 24 edges. One cancelled when redirected.
* Connected Guardian day 6.58602 at 22:36:14.785. 239.456 s after the
  first living frame. 129 HP, 139 hunger, 104 sanity. 167.19 packed
  hunger, 67.19 neutral. Two full helmets, 80% lantern, 18 bulbs, 77.4%
  ham bat, six beard meats, ten blue caps, four skins, no living logs.
  The Guardian was targeting at 15.23 units. Stop requested +94 ms,
  first hostile windup +319 ms, stop receipt +538 ms. No Wilson attacks
  or observed contact. Last frame targeting at 11.77. Treat as dangerous.
  Pair 9 saved, 49 files checked. Independent review passed the supervised
  checkpoint approach only. Training remains blocked.
* 904 living frames, 240.854 s with 7.257 clear idle. 105 successful
  non-stop receipts, one failed, four cancelled. Chrome verified 13
  recording jumps including 04:30.461, synchronized HUD and nonzero audio.
* The dark crossing was already on the visible map by 22:35:32, but
  the den was out of sight. Approach the dry bank using the shape alone.
  Require witnessed web and both voids for edge travel. Exclude shortcuts
  within the same known graph. Replaying 659 distinct stopped samples
  changed 11 choices here and 13 by the same exit in retry 1. Only one
  other change on rush-03 retry 3, down from 11 before excluding shortcuts.
  No reduction in available steps. 37 maze tests passed.

## rush-06, fourth checkpoint retry, 2026-12-19 22:43:02–22:47:07

* Clean `ce0078262913547f54e11c8c70355a2be494d1c0`, Steam 768736,
  adapter 0.19.30, prediction off, map and camera enabled. Restored
  pair 7 with verified matching survivor and shards. Blank navigation.
  Two travel tasks with 16 and seven waypoints from prior experience.
  Immediate movement after joining avoided a slurper and helmet loss.
* At the webbed brick entrance, one destination-free maze search
  ran 105.286 s from 22:45:11.939 until connected living sight. All
  22 edge walks landed off web. 40 other moves, one refuel and one
  carrot succeeded. Arrival cancelled the final move. No directions
  inside the maze, no damage. First sight 22:46:57.225 day 6.50954,
  206.67 s after first living observation. 781 samples over 208.086 s,
  0.223 clear idle seconds. 92 successful non-stop receipts, zero
  failed, four cancelled.
* Wilson 135/144/107. 167.19 packed hunger, 67.19 neutral. Ten blue
  caps, six beard meats, five pigskins, 17 twigs, 20 grass. Zero
  living logs. Full spare helmet, equipped helmet 69%, lantern 68%
  and 19 bulbs, ham bat 79% fresh, two full gold tools and spear 79%.
  Zero Wilson attacks. Guardian targeting with windup visible on
  first sight, separation 13.31 to 10.84. No observed contact.
  Stop requested +15 ms and receipt +549 ms. Both shards saved pair 9,
  49 files checked. Independent review passed one search and supervised
  checkpoint arrival. No claim of a safe resume, complete shopping list,
  fresh completion or training readiness.
* Verified game audio and the 03:54.974 arrival in Chrome. Added
  route orders, matched stop receipts and clickable arrival events
  to playback. Verified 14 linked recordings. Third retry shows the
  corrective lane, fourth jumps directly to the single maze command
  at 02:09.688. All video and full traces remain local.

## World 7 opening stopped by the operator

Windows Steam `29161d45808f65e8b2c892129399a4f2699968c9`, installed 0.19.30, clean main. Fresh supervised start. At 22:57:29 UTC the machine placement was about six units from water. The pack left two grass. From 22:58:32 to 22:59:28 the observed path went from (438, −155) via a single rope craft near (327, −93) back to (431, −155). About 276 units walked for seven units of displacement. This interval includes incidental pickups and eating. Only 1.283 s clear idle across 452.818 s of living observations, so idle time alone misses this cost.

Native stop day 2.025, Wilson 150/142/193. Both owned shards saved at 5 and archived. No death or arrival. Restore the pre-selection pair 2 into separate storage for the requested same-map replay. Use the actual house boards and wait for a productive inland site with the engine funded. Reserve a different map for fresh validation. Live verification of the new opening pending.

## World 7, same-map opening retry

Windows Steam `bd271e22a001f12f02df3f55c2a0b57c4029e2cc`, installed 0.19.30, clean at launch. Only the default-order test changed during play. Reused the archived paired pre-selection snapshot 2 in separate storage. Verified both preboot hashes, day one, zero players and both shard identities. New Wilson, empty, first controls about 45 world seconds in. Supervised, map knowledge retained.

* Four logs for the buffered machine. Hammered two houses and collected all twelve drops by identity and inventory change, both pigskins first each time. No crafted boards or log suit. Forest with 15 trees and four saplings within 12 units. Nearest sampled shore 14.64 units including demolition. Winter's Feast run, ordinary pig houses enabled.
* Day 3.256. Machine at (−364.11, 192.33), engine 2.11 units away. From placement command to observed helmet 16.413 s, 2.77 units of sampled movement. Ten task-owned crafts including both ropes. Equipped backpack and helmet with 26 grass, 16 twigs and three skins remaining. Independent opening review passed. The opening used a different route, so this does not establish an overall time gain.
* Beefalo kills with spear and ham bat. Scouted stairs, returned for lantern and descended again on day 5.42. Six meats, two helmets, seven skins, no living logs. Two exposed meat chases, cave cooking and several dead ends. Lichen day 8.04, brick 8.58, webs 9.13. After three successful shadow defenses the maze search passed a single-width brick fork. At 00:26:35 UTC a fourth defense began on a dry overhang. Four seconds later a direct approach to a crawler entered webbing and triggered droppers.
* Stopped under pursuit. Both shards saved at 13 and 53 files verified. Last living day 10.146, 50/111/0, helmet 57%, lantern 31%, 16 bulbs, three blue caps, two lichen and a stale steak. No Guardian or ghost. 15,955 living samples over 4,324.419 seconds, 842.835 clear idle, 943 successes, 31 failures and 127 cancellations. Supervised stops and order changes, prediction off. Full replay preserved locally.
* The next revision tests the narrow passage on four rotations of the actual visible survey and checks the approach to shadow melee, buffered strikes and bait for webs. Live coverage pending.

## World 7, paired day 9 retry

Windows Steam `77c913adbaef512294374d256314e9f47eeb63d5`, installed 0.19.31, clean. Restored snapshot 10 from the first retry's archive. Verified both digests and zero players on both day 9 shards. Client and server confirmed living Wilson at (−400.1, 283.9) with 150/146/35, helmet and lantern 80%, spare helmet and three cooked meats. Supervised known route. One crawler killed, full health, lantern refueled. Entered the maze with 20 bulbs. One destination-free search took a different western branch before reaching the intended test fork.

At 00:50:30 UTC a crawler 10.5 units away interrupted a checked edge crossing. No strike cue. A blocked approach triggered 12 dodge requests between weapon readiness and entering webbing in less than a second. Droppers trapped Wilson at a dead end. Voluntary save during pursuit, day 9.695, last living 74/127/16 with replacement helmet 85%. No Guardian or ghost. Archived pair 12, 47 files verified. 1,066 living observations, 284.153 s, 5.546 clear idle, 99 successful non-stop commands, two failures and three cancellations. No manual input flag or movement prediction. Training gate blocked.

All 654 runnable tests passed, including installed-game Lua. Two Windows symlink skips. Chrome verified 16 linked replays including all 17 opening buttons across the two World 7 recordings. Added regression cases for a distant crawler interrupting an edge leg and for blocked approaches causing fictitious dodges. Live coverage pending.

## World 7 closeout, 2026-12-20

Stopped at the operator's request after four attempts, three of them retries. The first retry restarted from day 1. The next two restored that run's day 9 snapshot. World 8 was never created. All original saves and failed attempts remain separate.

**Retry 3 reached the living Guardian on day 9.73941.** Windows Steam 768736, clean main `a53481695df52272d49a479a0c477eb61112ef1f`, installed 0.19.32. Both archived snapshot 10 hashes matched, with zero players on both day 9 shards. Same Wilson, 150/146/35. Movement prediction off, no native manual revocation. This was supervised play on a known map.

* Two travel orders, three lichen and one guarded step to the entrance. Two crawler kills without health loss. Each defense recorded eight swings and three dodges. The new wait on clear ground ran three times, including on a dry lip. Zero sampled web contact. A native movement guard rejected a path toward webbing.
* The first two searches stopped after repeated landings. Two directed lanes got Wilson through that junction. The last undirected search took 25.446 s to first sight, following the single-width passage into the arena. The arrival watch cancelled the final move and closed the task with a failure status. Arrival evidence comes from the observed Guardian and the successful stop and saves.
* First connected sight at 01:01:14.589 UTC, 313.136 s after the first living sample. Separation 20.65 to 18.16 units. No targeting, windup or attack from either side observed. Stop requested +18 ms, completed +535 ms, logged +543 ms. Both shards saved at 12 and 47 files verified. Six sightings do not guarantee a safe resume.
* Independent review passed the supervised checkpoint approach and paired save. All 31 edge receipts landed off-web. One observation reported darkness after the first crawler fight. Both fights ended with recovered light. Full kit, fresh success and training remain unverified.
* Wilson at 150/148/36 with helmet 80%, full spare, lantern 79%, 18 bulbs, 36 grass, 19 twigs, seven skins, two gold tools, ham bat 39% fresh, spear 80%, torch 23%. One stale steak, three raw blue caps, three lichen and no living logs. Only 16.675 packed hunger credited. The clock and approach passed. Provisioning is incomplete.
* 1,180 living samples over 314.445 s, 39.987 clear idle seconds. 126 successful non-stop commands, one failed and one cancelled. Chrome verified all 18 local recordings, including the final 05:44.999 arrival and game audio. Full tests at the live revision passed 654 with two Windows symlink skips. All four installed-game Lua harnesses ran. Closed the local client, paired servers, recorder session and bridge. No new trial armed.

Future work, if requested, is to recognize alternating edge landings before exhausting the three-return limit, avoid mineral bait waits, and measure a complete uninterrupted fresh run. The campaign ledger keeps the fresh metric at zero.

## Training decision

Local native control and offline replay cost no cloud credits. Independent
review blocked training. A partial supervised trajectory cannot verify
full-horizon takeover, fair opponents, a random baseline, reward and mask
semantics, or train/eval equivalence. A native save is not an RL rollout.
Keep retries grouped by world. Keep raw traces, OBS files, and private world
identifiers under local control. [Campaign state](RESEARCH_STATE.json)
records the evaluation split and remaining checks.

## Ancient Guardian combat campaign pause (Attempts 1–200, 2026-12-21–2026-12-22)

Paused at operator request after live Attempt 200. All attempts ran on Windows
Steam build 768736 with **Lag Compensation OFF**, client-only mod, zero server
cheats, and restored from the immutable Day 9.74 World 7 arrival checkpoint
(`.local/guardian-fight-checkpoint/dst-dev`, copied from `.local/rush-07-retry-3`).
Dirty working tree on `main` above `3866d14e626fb1129d143fa99cf9f10fe54523e5`,
installed adapter **`0.19.61`** (`mod/modmain.lua` SHA-256 prefix `33a83c52494d7e1b`,
`mod/scripts/dst_mcp/combat.lua` SHA-256 prefix `4237edc3692ef85c`).

* **Overall ledger:** 200 live attempts (`166` traced in `.local/guardian-fight-01/*-trace.json`,
  recent runs recorded locally via OBS). **0 live kills yet** (`outcome = wilson_died`).
* **Best & milestone runs:**
  * **#192** (`0.19.53`, `DST-2026-12-22-14-37-16.mp4`): `645.8s` (`10m46s`), `453` swings, 2 big hits (`>=18`), sanity rebounded `0 -> 44`.
  * **#194** (`0.19.55`, `DST-2026-12-22-15-12-59.mp4`): `371.6s`, `299` swings, **100% hitless Phase 1 (`88` P1 `stun_hit`s, `150/150 HP` at 2m36s)** and 0 charge gores.
  * **#195** (`0.19.56`, `DST-2026-12-22-15-25-21.mp4`): `443.6s`, `378` swings, **`166` `stun_hit`s (`80` P1 + `86` P2, ~8,000+ / 10,000 HP)**, exact `61.6s` glowberry spacing, `71 HP` at `7m07s`.
  * **#197** (`0.19.58`, `DST-2026-12-22-15-44-55.mp4`): `367.5s`, `276` swings, **0 Ancient Guardian hits for the first 6m10s**.
  * **#198** (`0.19.59`, `DST-2026-12-22-15-55-01.mp4`): `449.6s`, `313` swings, `130` `stun_hit`s (`89` P1 + `41` P2), entered Phase 2 at `149/150 HP`.
  * **#199** (`0.19.60`, `DST-2026-12-22-16-17-27.mp4`): `286.2s`, `179` swings, `82` P1 `stun_hit`s, `0/357` dark samples, `150/150 HP` through 3m08s; died in a 15s SE-corner 2-Terrorbeak trap.
  * **#200** (`0.19.61`, `DST-2026-12-22-16-28-06.mp4`): `503.9s` (`8m24s`), `365` swings, `144` `stun_hit`s (`81` P1 + `63` P2), `29` column stuns, `10/14` leap stuns, `68` `clear_shadow` engagements, `2/621` dark samples, sanity rebounded `0 -> 28` via Phase 2 shadow kills, 3rd helmet crafted (`x3`). Exposed `0.19.61` `hold_behind_pillar` charge-ray false-release (`perp > 2.35` after `1.5u` broke cover 5× `0.07–0.50s` before AG slammed the pillar) and a late `4.0u` diagonal-under-arc leap graze (`21 -> 1 HP`).
* **Verification & shutdown:** Dedicated server saved and exited cleanly (`code=0`,
  snapshot 15 on both shards); Steam DST, OBS, and MCP bridge stopped.
  Following the pause, adapter **`0.19.62`** (`mod/modmain.lua` SHA-256 prefix
  `b1793e13e165310c`, `mod/scripts/dst_mcp/combat.lua` SHA-256 prefix
  `53f0e02f5675beea`) was installed locally with:
  1. The `hold_behind_pillar` charge-ray false-release fix (`clen >= 3.0`,
     `along < -1.0 or perp > 3.85/3.25`), covered in `test/guardian-combat.test.mjs`.
  2. A passive 20 Hz human-play demo recorder (`dst_demo_record`, loopback
     `POST /demo` + `GET /demo/status`, `scripts/play-arena.mjs`) writing
     arena snapshots + passthrough `SendRPCToServer` human RPCs to
     `.local/human-demos/<run_id>.jsonl` without interfering with manual play.
  3. Full `npm test` verification across **all 31 / 31 test files: 727 passed,
     0 failed, 2 expected Windows symlink skips (`323.1s`)**, confirming
     `test/mod.test.mjs` was never deadlocked (`mod-gameplay.lua` takes ~5m17s
     in pure-JS Fengari on both `HEAD` and this branch). Live verification of
     `0.19.62` is pending the operator's first recorded arena session. See
     [HANDOFF.md](docs/HANDOFF.md) for full lessons learned and next steps.

## Live RL Policy Bridge, `rev 7` Sim Fix & RTX 3070 `GRU-256` Trials (2026-12-23)

Transitioned from macOS `9d22a8b` to native Windows PC (RTX 3070 + Steam build
768736, **Lag Compensation OFF**, `mod/scripts/dst_mcp/combat.lua` completely
untouched at SHA-256 `53f0e02f5675beea...`).

* **Live RL Bridge (`mod 0.19.63 -> 0.19.65`, `dst_rl_policy`, `live_policy.py`, `run-rl-arena.mjs`):**
  * Runs trained `MLP-256` / `GRU-256` checkpoints directly on real Steam DST via
    client-visible 196-float `FrameObsTracker` observations and native
    `SendRPCToServer` calls while passively recording 20 Hz `source="bot"` traces
    into `.local/human-demos/`.
  * Six live Steam DST trials from the immutable Day 9.74 World 7 checkpoint
    (`rl-r5mps-trial-01..04.jsonl`, `rl-gru256-trial-01..02.jsonl`, all on
    `0.19.63–0.19.64`, **0 live kills yet**):
    * Trial #4 (`b768v6_r5_mps`, `349.5s`, `0.19.64`): `135` swings (`18` P1
      stuns, `~3.5–3.8k` est. dmg), `3` Crawler kills, `2` Glow Berries, `0`
      Charlie hits, `ReturnActiveItem` cursor-overflow recovery `8×`. Surfaced a
      verified sim gap: Wilson lost `27` unarmored HP standing `<3.0u` from a
      torch-ignited AG.
    * Trial #5 (`gru256_v7_dagger_r2`, `215.3s`, `0.19.64`): `0` AG hits for the
      first `181.9s`, `14` P1 stuns, `2` shadow kills (`crawlinghorror` +
      `terrorbeak`), `2` hats crafted + auto-equipped, `1` live `TOSS_TORCH`,
      only `1 HP` fire proximity damage.
    * Trial #6 (`gru256_v7_polish`, `420.6s`, `0.19.64`): longest live neural
      run (`7m01s`, `6,310` frames, `1,700` RPCs), `22` P1 stuns, `~3,938`
      direct dmg (1 swing shy of Phase 2), `192.2s` straight with `0` AG hits,
      `3` Crawler kills, `0` Charlie hits, survived `72.3s` at `1 HP`.
* **Simulator `rev 7` (`0x740b_494f_2ede_c74d`):** Added verified Klei
  `MakeLargePropagator` / `DoFireDamage` burning-AG proximity fire damage
  (`3.0u`, `3.875` unarmored HP/s after `1.0s` warmup with elapsed clock running
  during `<1.5s` retreats, `1.5s` reset decay) + `truth_gate_21`.
* **`GRU-256` Distillation & RTX 3070 CUDA PPO:**
  * On-policy DAgger KL distillation (`sim/train/distill_gru.py`, `96.5s` on RTX
    3070) matched the `MLP-256` teacher (`mv_acc=96.7%`, `vb_acc=98.6%`, `21.9%`
    stochastic Win) vs `6.2%` for offline BC.
  * Best `rev 7` `GRU-256` checkpoint (`gru256_v7_dagger_r2/best.pt`, `41.9M`
    steps @ `65k–91k SPS` on RTX 3070): **`23.0% Win / 26.0% Kill / 99.0% P2`**
    (`30.0% Win / 36.0% Kill` Spiders=OFF, beating `MLP-256`'s `26%/30%`,
    `16%/16%` Spiders=ON).
* **Verification & Review:** Passed multi-round Codex code review (`0.19.65`
  modmain SHA-256 `040ea525c4c819c1...`, installed locally; live verification of
  `0.19.65` safety updates pending next live run). Full test suites pass:
  **21/21 Rust**, **32/32 Python+CUDA**, and **732 passed / 0 failed / 2 Windows
  symlink skips** in `npm test` (`372.3s`). All local DST/server/bridge/policy
  processes stopped cleanly.

## Trial #7 Autopsy, `rev 8` Swing-Cancel Parity & Adapter `0.19.66` (2026-12-24)

* **Live Trial #7 (`rl-gru256-h2-trial-01.jsonl`, `gru256_v7_horizon_r2/best.pt`, adapter `0.19.65`, Lag Comp OFF, `combat.lua` untouched):** `375.6s`, `5,635` frames, `1,793` RPCs, `24` P1 stuns, `156` swings (`117` hambat, `38` torch, `1` bare), outcome `wilson_died` (**0 live RL kills yet** across Trials #1–#7). Surfaced that **`42/156` (`26.9%`) swings aborted `<0.27s` (pre-Frame-8)** via `rev 7`'s mid-swing hand-swap exploit.
* **Simulator `rev 8` (`0xbc80_eef1_c133_a49e`) + Adapter `0.19.66` (`mod/modmain.lua` SHA-256 `9b0b083feb832bc3...`, `combat.lua` untouched):** Enforced Klei `SGwilson` mid-swing cancellation + 6-tick `doshortaction` for `DropLantern`/`PickupLantern`, child `lanternlight` radius reading & `>= 1.5%` ground-refuel burn margin (`GroundLantern.lit`), monotonic request-ID stale-HTTP filtering, and matching `dataset.py`/`viewer` updates (`truth_gate_22`). Live verification of `0.19.66` pending next live run.
* **Honest `rev 8` `GRU-256` baseline (`gru256_v8_dagger_ppo_r2/best.pt`, `160.2M` steps on RTX 3070, `n=100` Val @ 200ms RTT):** `2.0%` AG Kill (`4.0%` Spiders=OFF) / `94.0%` Phase 2 (`98.0%` Spiders=ON) / `6,092` mean AG dmg (`max = 10,001`) / `2.03` AG hits / `0.12` Charlie hits / `0.00%` takeover.
* **Verification:** Rust release **22/22**, Python+CUDA **34/34**, Node+Lua `npm test` **732 passed, 0 failed, 2 Windows symlink skips**.

## RTX 3070 PPO Speedup (`8c7a2d0`), Live Trial #8 (`0.19.66` Verified) & `rev 9` Fire Parity (2026-12-24)

* **RTX 3070 PPO Speedup (`8c7a2d0`):** Cut ~2,000 per-update PCIe syncs in `sim/train/ppo.py` (packed `(m_act, v_act)` D2H, CPU-staged `b_rew`/`b_done`/`b_prev_done`, on-device minibatch scalar accumulation) -> **`167k–212k SPS` pure FP32** at `N=2048, T=256, ppo_epochs=2, mb=8` (`3.39 GB` VRAM). Empirically rejected `bf16` AMP (11% slower + PyTorch silently downgraded `nn.GRU` to unscaled `fp16` on `fp32` `LayerNorm`).
* **`rev 8` Best `GRU-256` (`gru256_v8_horizon_r4/best.pt`, `n=100` Val @ 200ms RTT):** `4.0%` Win / `4.0%` Kill (`4%` Spiders=ON + `4%` Spiders=OFF) / `97.0%` P2 / `6,522` dmg / `3.37` AG hits / `0.08` Charlie / `4.0` sh_kills / **18/18 active verbs**.
* **Live Trial #8 (`rl-gru256-v8-trial-01.jsonl`, `gru256_v8_horizon_r4/best.pt`, adapter `0.19.66`, Lag Comp OFF, `combat.lua` untouched):** `338.4s`, `5,077` frames, `1,517` RPCs, `24` P1 stuns, `0` Charlie hits, outcome `wilson_died` (**0 live RL kills yet** across Trials #1–#8). Live-verified `0.19.66`: aborted swings `<0.27s` halved `26.9% -> 13.5%` (`21/156`), child `lanternlight` `r=4.87`, clean `DROP_LANTERN -> EQUIP_HAMBAT -> PICKUP_LANTERN`. Surfaced that `63.5%` Torch swings ignited AG and burned all `10` arena `flower_cave` lights (`10 -> 3 @ 60s -> 0 @ 200s`) plus `4` overflow ground torches.
* **Simulator `rev 9` (`0xc093_da0b_6745_e156`) + Non-Farmable PPO Discipline Shaping:** Modeled Klei `PROPAGATOR_DT = 0.5s` fire pulses (`0.5..1.17s` initial delay), cold-flower `flashpoint=100` initial cap -> `outCubic` heat cap, `2.0s`-ticked `7.5s` clustered-heat smolder (`burnable.lua:SmolderUpdate`), `20s` burn preserving the flower's own light cycle alongside a separate `4.0u` FXLevel-3 flame (`fire.lua:22`, included in replays) until permanent `Burnt` ashes, `<2.0u` burning-flower / `<3.0u` burning-AG pulsed unarmored fire damage with exact Klei `FIRE_TIMEOUT = 0.5s`, vanilla empty-hand `CraftTorch` auto-equip (`truth_gate_21`, `truth_gate_23`), and opt-in non-farmable `--torch-ag-pen` / `--light-in-light-pen` / `--overcraft-pen` flags in `sim/train/ppo.py`. Live verification of `rev 9` checkpoints pending Trial #9.
* **Verification:** Rust release **23/23**, Python+CUDA **36/36**, Codex review clean; JS/Lua unchanged since `0de65e1` (`npm test` 732 passed, 0 failed, 2 Windows symlink skips).

## `rev 9` `GRU-256` Training Push, Live Trial #9 & Mid-Craft Mask Fix (2026-12-24)

* **`rev 9` (`0xc093_da0b_6745_e156`) RTX 3070 CUDA PPO (`gru256_v9_ppo_r2` + `r3`, `320M` steps total @ `100–130k SPS`):**
  * Evaluating `rev 8` `horizon_r4` on `rev 9` reproduced Trial #8's flower burnout & hoarding (`1.0% Win / 87% P2 / 5,732 dmg`, `torches = 6.11`, `hats = 3.24`).
  * `gru256_v9_ppo_r2/best.pt` (`upd 300`, `n=100` Val): `84.0% P2` (`94%` Spiders=ON) / `5,251` dmg (`max 9,704`), `173/173` (`100%`) Ham Bat on `seed10000`, all `10` flowers preserved through `8.5m`, `TOSS_TORCH` active (`21.6s`).
  * `gru256_v9_ppo_r3/best.pt` (`upd 90`, `n=100` Val): **first clean `rev 9` `ChestOpened` win (`1.0% Win / 1.0% Kill`, `2%` Spiders=ON, `max 10,000`)**, `78% P2`, `5,113` dmg, `ag = 4.12`, active `DROP_LANTERN` (`17.8s`) + `TOSS_TORCH` (`30.8s`), `hats = 2.07`, `torches = 0.40`. (`r3/latest.pt` `upd 306`: `91.0% P2` (`96%` OFF), `5,381` dmg, `ag = 3.68`, `CRAFT_TORCH = 0.0%`.)
* **Live Trial #9 (`rl-gru256-v9-trial-01.jsonl`, clean commit `df0442f`, zero local changes, `gru256_v9_ppo_r3/best.pt`, adapter `0.19.66`, Lag Comp OFF, `combat.lua` untouched):** `290.7s`, `4,362` frames, `1,248` RPCs, `0` Charlie hits, outcome `wilson_died` (**0 live RL kills yet** across Trials #1–#9). Verified `rev 9` discipline live: **`0/144` Torch swings (`ag_burn_frames = 0`)**, **`137/144` (`95.1%`) Ham Bat swings (`85/85 = 100%` of completed swings near AG, `~3,870` est. direct dmg)**, **all `10` `flower_cave` lights preserved** (`fl_lit = 10` at `t=285s`), `0` `CRAFT_TORCH` (`max_torches = 1`), `4` live Shadow kills, `6×` `DROP_LANTERN` (`r=5.00`) / `5×` `PICKUP_LANTERN`, and aborted swings `<0.27s` down to `12.5%` (`18/144`).
* **Mid-craft mask bug surfaced in Trial #9 -> fixed in `sim/train/dataset.py`:** DST clears `player:HasTag("busy")` after Frame 6 of `dolongaction` (`build_pre`/`build_loop`), which unmasked `REFUEL_LANTERN`/`ATTACK_AG` mid-craft and cancelled `3` `footballhat` crafts (one `0.08s` before completion; Wilson lost his last helmet at `249.7s` at `24 HP`, had a third craft cancelled at `278.9s`, and died bare-headed at `289.1s`). Fixed `FrameObsTracker` to keep `p_busy` true across live-emitted `build_pre`/`build_loop` and bumped `_demos_fingerprint` to `v10` (`test_live_policy.py` regression added; live verification pending Trial #10).

## General DST RL Combat Module (`combat_v1`, `rev 4 -> rev 7`, Adapters `0.20.1 -> 0.20.5`, 2026-12-25–2026-12-26)

Built and iteratively live-verified a general 40-species, 67-scenario RL combat module (`OBS_DIM = 840`, `MOVE_ACTIONS = 17`, `VERB_ACTIONS = 40` with pointer `ATTACK(slot_k)` at `24..39`, Entity-Attention + `GRU-384`) on Windows Steam DST Build `768999` with **Lag Compensation OFF** and `mod/scripts/dst_mcp/combat.lua` **100% untouched** (`SHA-256 = 53f0e02f5675beea7ac773aaa0f0bcbed9520fa81f3dd93dc06783b3ed5f8d55`).

* **Commits & Locks (`main`, local-only — NOT pushed):** `2d91749` (`rev 4`) -> `66ffb3a` (`rev 5`) -> `f08d029` (`rev 6` + `0.20.1`) -> `7243492` (`0.20.2` Codex-verified live harness) -> `c133f73` (client-visible `HwmMilestoneTracker` + 2-phase KL + `cosine_lr`) -> `92519fd` (`0.20.3`) -> `61d3db4` (`SIM_SEMANTICS_REV = 7` + `0.20.4`) -> `e9a8cc9` (`P0-2` live `EvadeAndEscape` parity) -> `218380c` (`0.20.5`: `inflight_count = 4`, `HTTP/1.1 keep-alive + TCP_NODELAY`, `ObservedBeefaloPair` post-split `GUID` rebind). Locked hashes: `OBS_SCHEMA_HASH = 0x979c26400f3bd3f6`, `ENGINE_FINGERPRINT = 0x9b3ec38f75bd4c85`, installed `0.20.5` `mod/modmain.lua` SHA-256 `c04fcc5d36f62358a5692864086bd8dfbecbf32573e8d16bf771834436b3524f`.
* **Simulator Convergence & One-Shot Locked `test.bin` Proof (`1,394`-ep Balanced 6-Tier, `185ms` RTT, `det=True`, `max_steps=None`, `0.00%` takeover, `100.00%` legal actions):**
  * `rev 6` peak Val: `mac_rev6_r2_converge/best.pt` **`90.75%`** (`1,265/1,394 @ 3.39h`); RTX 3070 `stage3_rev6_d384_r6_split/best.pt` `87.88% @ 4.00h` (`55.1%` herds, `17/18` active verbs).
  * `rev 7` RTX 3070 pure RL (`win_rev7_d384_r1/snap_u0480.pt`, `kl=0`): `84.36% @ 3.95h` Val (`99.2%` singles, `92.4%` groups, `94.4%` waves, `8/8` core standoff PASS).
  * `rev 7` Val Champion (`mac_rev7_d384_r1/best.pt`, `u=320`): **`87.52%` Val (`1,220/1,394 @ 4.04h`)** -> **One-Shot Locked `test.bin` `87.23%` (`1,216/1,394 @ 4.10h`, `-0.29 pp` gap!)** (`singles 98.1%`, `groups 94.4%`, `herds 54.5%`, `waves 90.6%`, `ruins 92.9%`, `escape 60.9%`).
  * `rev 7` Live-Deployed Standoff-Safe `kl=0` Champion (`mac_rev7_d384_r2_converge/snap_u0360.pt`): **`85.15%` Val (`3.65h`, `95.6%` waves, `4/4` `engage_target` / `28/32` 4-dir standoff PASS)** -> **One-Shot Locked `test.bin` `84.22%` (`1,174/1,394 @ 3.70h`, `-0.93 pp` gap!)** (`groups 95.1%@3.78h`, `s2_clockwork_trio_2axe 66.7%`, `s3_depthworm_wave_2 93.8%@1.53h`, `ruins 92.9%`).
* **Real Windows Steam Controlled A/B Trials (Rounds 1–3, Clean `86u` `.local/combat-trials/rl-ab-02`, 47 local OBS clips recorded):**
  * `0.20.5` live hardware telemetry locked **`9.997 Hz`** (`0%` dropped ticks vs `8.914 Hz` in `0.20.4`) and reduced `QueryServer` `response_ms` `p50` `137.2 -> 121.8 ms`, `p90` `221.9 -> 205.5 ms`, `max` `272.2 -> 239.9 ms`.
  * Major live wins across Rounds 2–3: `worm_wave` (`3x` simultaneous, 1 Axe + 1 Log Suit) `0/2` death -> **`2/2` full `3/3` clears (`5h`/`4h`)**; `hound_wave` (`4x` elemental, Axe) `0/2` fire death -> **`2/2` full `4/4` clears (`0.0` fire dmg)**; `shadow_pair` (Axe) `0/2` death -> **`2/2` full wins**; `frankenpig_house` `0/2` -> **`2/2` kills (`21s`, beating legacy `0/2`)**; `spiders` **`2/2` `low_damage_win` (`1h`/`0h`)**; `worm` **`2/2` `low_damage_win` (`0h`/`1h`, ~2× faster)**; `bishop` **`2/2` `0`-hit `low_damage_win` (`28–31s`)**; `beefalo` **`2/2` kills (`27–29s`)**; `tallbird` **`2/2` kills**; `beefalo_pair` **`2/2` full `2/2` kills via `0.20.5` post-split `GUID` rebind**; `evade_ruins` R2 **`+30.3u` `low_damage_win` (2 Rook-FF)**.
* **Honest Status & `rev 8` Next Steps:** `combat.lua` stays intact until `rev 8` closes live `clockwork_pair` wins (`0/2` vs legacy `2/2`), lowers live single/pair hit counts (`tallbird`/`beefalo`/`beefalo_pair`/`spider_warrior`), widens Stage-1 spawn range (`5.5..17u`, `50%` `pre_aggro=false`) and train RTT (`[150, 290]ms`), adds `targets_out_of_range` for fleeing `bunnyman_pair`, and unburies the 6 rare survival verbs. Verification clean: Rust `20/20`, Python `23/23`, Node+Lua `753/755` (`0` fail, `2` macOS skips); all runtime processes cleanly stopped. See [HANDOFF.md](docs/HANDOFF.md).

## `combat_v2` (`rev 8 -> rev 11`), Pure-Lua `15 Hz` `int8 RK` Runtime (`0.22.2`), FastStack `3.2×` PPO & `v2_rl_15hz` (2026-12-26)

Upgraded general RL combat to **`combat_v2`** (`OBS_DIM = 948`, `MOVE_ACTIONS = 17`, `VERB_ACTIONS = 44`, `75` active scenarios excl. `sid 24 = s1_monkey_normal`), built a `~2.05 ms` pure-Lua 5.1.4 `int8 RK` in-game backend (`combat_backend = "lua"` at `15 Hz` / `0 ms` HTTP IPC), accelerated RTX 3070 PPO `3.0–3.2×`, and pivoted training 100% to the native-Lua `15 Hz` (`ticks_per_step = 2`, `55±30 ms` train / `50±20 ms` eval RTT) regime on local Windows RTX 3070 (Mac hardware off the table). `mod/scripts/dst_mcp/combat.lua` remains **100% untouched** (`SHA-256 = 53f0e02f5675beea7ac773aaa0f0bcbed9520fa81f3dd93dc06783b3ed5f8d55`).

* **Commits (`main`, local-only — NOT pushed):**
  * `e0e0f69` -> `f7769b4` -> `1477af1` -> `4ed30fc`: `combat_v2` (`SIM_SEMANTICS_REV = 8 -> 11`, Adapters `0.21.0 -> 0.21.3`) — abstract continuous weapon/armor features (14 weapons incl. `pickaxe`, 7 armors), `loot[8×12]` + 2nd pointer head `PICKUP_LOOT(0..7)`, real DST mob drops + loot thieves, density-aware convex hit rewards, `50%` `5.5..17.5u` `pre_aggro=false` spawns, 8 new `v2` scenarios (`68..75`), Codex audit `GO` (`obs=0xe083e85c872fc41c`, `fp=0x6cb3fee76282b657`).
  * `037de63` -> `f2ea51a` -> `8775b14`: **Adapter `0.22.0 -> 0.22.2`** (`mod/modmain.lua` SHA-256 `0916a76813f58bdb...`, `combat_lua_runtime.lua` SHA-256 `0dd609b151876a45...`, installed locally) — pure-Lua 5.1.4 `int8 RK` inference runtime (`DeepSets d64/h128 + GRU`, `146,455` params, `166.3 KB` zipped, **`2.05 ms` med `N=5` / `3.21 ms` `N=19`**, `0.0000 KB`/step GC, `100/100` argmax parity vs PyTorch QAT inside installed DST Build `768999` Lua 5.1.4 VM), 4 new live trial fixtures (`low_armor_craft`, `low_dur_weapon`, `beefalo_meat_hunt`, `long_wave_gauntlet`), and MCP/survival wiring.
  * `bf62072`: **FastStack PPO (`sim/combat_train/{ppo,test_combat_train}.py`)** — zero-sync GPU update loop, single-pass cached frozen `ref_model` (`5× -> 1×`), vectorized `[T, N]` batch shaping + pinned zero-copy rollout (`rollout_s` `4.060s -> 0.418s`; RTX 3070 `d128/h384` **`3,526 -> 10,542–11,436 SPS`** = `3.0–3.2×`, `88.4%` of tensor-core floor, `~38 min` per `25M` steps; `28/28` math-equivalence PASS to `2.16e-7`).
  * `8b4cf49`: Native-Lua **`15 Hz` (`ticks_per_step = 2`)** support across Rust + Python (hashes unchanged; `24/24` Rust Truth Gate @ `395.7k` 16t env-steps/s, `35/35` Python/Lua tests PASS).
* **Reward-Scale Diagnosis (`v2_rl_r1`/`v2_rl_r3` -> `v2_rl_r4`/`v2_rl_15hz`):** High `rust_reward_weight=0.60` + `timeout_pen=-60` created a `173`-pt return span (`vf_loss 8.4–12.8`) and reverse-suicide inversion (`-16.75` fast unarmored death vs `-58.08` armored death vs `-89.02` timeout). Rebalancing to `rust_reward_weight=0.12`, `win=22`, `escape=20`, `low_hit=14`, `death=-14`, `timeout=-24`, `vf_coef=0.15` shrank return span to `~65` pts (`vf_loss 1.1–2.3`) and eliminated the BC->RL dip.
* **Native-Lua `15 Hz` Simulator Milestone (`val.bin` ONLY, `50±20 ms` RTT, `det=True`, `0` illegal, `0%` takeover; `test.bin` locked; live Steam `combat_v2` trials pending):**
  * `v2_bc_15hz/bc.pt` (`1,768` train eps / `1.24M` steps): `68.17%` Overall (`n=1,043`), **Singles `94.9% @ 1.37h`** (cut in more than half vs `3.05h` at `10 Hz / 200 ms`!), `waves 76.6%`, `ruins 76.1%`, `32/32` Standoff PASS.
  * **`v2_rl_15hz/best.pt` (`u=90`, `n=1,511` `--singles-repeats 16`):** **`80.48%` Overall (`3.21h`, `7.08%` death, `12.4%` TO; `73.15%` eq-`sr4`)**, **Singles `96.8% @ 1.23h` (`0.3%` death, `36/39` species `>= 90%`)**, **Waves `90.1%` (`4.69h`)**, **Groups `85.5%` (`3.57h`; `90.3%` at `u=382`)**, **Ruins `83.5%` (`85.2%` at `u=270`)**, **`v2_new 68..75`**: `68: 100% (0.11h)`, `69: 100% (0.11h)`, `70: 100% (0.22h)`, `71: 56%`, `72: 100% (0.78h)`, `73: 100% (2.56h)`, `74: 95% (1.32h)`, **`75 long_gauntlet: 72% (23/32)`**, **`32/32` `15 Hz` Standoff PASS**, **`18/19` active util verbs**, `957` `PICKUP_LOOT` dispatches, `25` `15 Hz` Val JSON replays saved in `.local/combat_train/v2_rl_15hz/val_replays/`.
  * Remaining teacher upside before/alongside `15 Hz` Lua `int8 RK` student distillation + RL polish: `herds (26.9%)`, `escape (46.8%, 0% death / 53% TO)`, and `ruinsnightmare (31%)`.
* **Verification & Shutdown:** Rust `24/24`, Python/Lua `35/35`, Node+Lua `757/759` (`0` fail, `2` macOS skips); zero background processes running. See [HANDOFF.md](docs/HANDOFF.md).

## Adapter `0.23.0` (`combat.lua` Retired), Pure-Lua `MobileUNet-64` & Proper-Kit `15 Hz` Ancient Guardian (2026-12-26–2026-12-27)

Completed all three pure-Lua 5.1.4 `int8 RK` neural tracks across local Windows RTX 3070, Colab Ultra GPU (`24.5` CUs spent total, `0` active assignments), and Mac 36G M5 Max, and **permanently deleted `mod/scripts/dst_mcp/combat.lua` (`6,074` lines; `-13,652` legacy lines removed in `91c6b52`)** with Lag Compensation OFF and zero external HTTP policy server.

* **Track 1 — `combat_v2` Pure-Lua `15 Hz` Cutover (`8096cb5..91c6b52`, Adapter `0.23.0`):**
  * Live forensic calibration (`#334`/`#352`, `n=453` unambiguous `G.walltime()` pairs) measured exact localhost Lag-Comp-OFF closed-loop RPC RTT at `p50=86.0 ms` (`mean=80.9±19.5 ms`, `p95=104.6 ms`) -> calibrated all `15 Hz` training to `105±35 ms` train / `100±25 ms` eval RTT; caught & fixed live `strict.lua` global lookup (`0.22.3`), OOD ambient `LOOT_SUPPLY` clutter (`0.22.4`), `clear_hostiles` `36u / 1.5s` scan & `control.lua` extraction (`0.22.5`–`0.22.6`).
  * Upgraded pure-Lua student to **`self_attn_gru`** (`843e732`, `d64`, `1L` 4h Full Active-Entity Self-Attention `FFN=128`, dense `GRU-192`, `271,135` params, `293 KB` zip, `0.000000 KB/step` GC, `100/100` DST 5.1.4 parity). Champion **`lua_attn_15hz_r4/u382`** (`weights_sha256=b89b0857f3a5...`) passed **One-Shot Locked `test.bin` (`n=1,511`): `75.98% @ 3.97h` (`-0.53 pp` Val->Test gap, `94.4%` singles, `87.9%` groups, `100%` across all 6 `v2` craft/loot scenarios, `0` illegal, `0%` takeover)**.
  * **Real Windows Steam Live Proof (`63 / 63` cumulative `15 Hz` pure-Lua fights = `0` deaths, `0` mod errors, exact `14.9986 Hz`, `p50=5.49 ms`, `0 / 53,043` `>100 ms` hitches):** Gate 2 (`25`-fight OBS matrix) scored **`0`-hit live clears** on `tallbird`, `worm_wave` (`3/3` worms), `low_armor_craft` (live `armorwood`/`rope`/`footballhat`), `long_wave_gauntlet #2` (`5/5` + live crafts), `spider`, and `evade_ruins #2`, plus `2/2` `clockwork_pair`, `2/2` `knight` (`0°` & `-z`), and `4/4` `beefalo_meat_hunt` meat. Post-cutover smoke on Adapter `0.23.0` (`combat.lua` deleted, default `lua` backend, `policy_port=null`) went **`3/3` victories** (`tallbird`, **`clockwork_pair` `low_damage_win` `2h / 0 bishop hits`**, `beefalo_meat_hunt` `4/4` meat).
  * Honest remaining gaps logged for post-cutover `r5` expansion: `beefalo_pair` (`r4` passive post-split), `bishop` `±z` standoff, `houndfire` step-out, underground Depth Worm `mass=1000` body-blocking, 2-hit Tallbird, Frankenpig shoulder sidestep, and Volt Goats + nighttime.
* **Track 2 — MapUNet Pure-Lua 5.1.4 (`MobileUNet-64`, `3db75cb`):** Distilled `surface` (`103.7k`) & `caves` (`103.4k`, **`0.145` fog mIoU beating 9.76M teacher's `0.142`**) on Mac M5 Max -> `248.67 KB` combined zipped, `22.0 MB` RAM, `1.69–1.73 ms/frame` coroutine-sliced in DST 5.1.4 (`46/46` POI argmax parity), matching/beating 9.76M teachers on 50-map held-out travel (`pighouse 50/50`, `gold_rock 49/50`, `oasis 28/50`, `pigking 28/50`, `ancient_altar 27/50`, `glowberry 36/50`, `lightbulb 50/50`).
* **Track 3 — Ancient Guardian `rev 13` Proper Kit + Pure-Lua `15 Hz` (`28c56ee`):** Added Proper Kit (`fresh hambat` `59.5` dmg + `10` Blue Caps), `15 Hz`, and `idle -> taunt` spawn wake-up (`27/27` Rust, `48/48` Python PASS). Distilled `AGLuaStudent` (`e128_h192_r48`, `120.8k` params, `136.9 KB` zip, **`1.32–1.44 ms/step`**, `0 KB` GC, `100/100` DST 5.1.4 parity) -> **`60.0%` Val (`70%` ON, `64%` Kill, `100%` P2, `0.00` Charlie)** / **`50.0%` One-Shot Locked Test `n=200` (`53%` Kill, `99%` P2, `8,900` Dmg, `12.5×` baseline)**.
* **Verification & Shutdown:** Node `705/707` (`0` fail, `2` Darwin skips), Rust combat `24/24`, Python combat `37/37`, Python map `17/17`, Rust AG `27/27`, Python AG `48/48`; Steam `mods/dst_mcp` installed on `0.23.0` (`combat.lua` absent); `0` Colab sessions, `0` background/DST/OBS processes. See [HANDOFF.md](docs/HANDOFF.md).

## Adapters `0.24.1`–`0.24.2`, `Constant Mind` Workshop Bundle, AG `rev 14` Dense `HardGRU-256` & `20/20` Human Combat Demos (2026-12-27)

* **Adapter `0.24.1` (`74efc6c`) — `r5_v4b` 42-Species Combat, Workshop Polish & Live Guards:**
  * Promoted `r5_v4b` (`SIM_SEMANTICS_REV = 12`, `NUM_SPECIES = 42` adding normal/charged Volt Goats, `obs = 0x7630ce8f70c097ca`, `fp = 0x6763d811e259bbfe`, `weights_sha256 = 9af9e2099a81...`, `271,167` params; **Locked Test `ALL81 = 76.33%` / `CORE78 = 79.68%`**).
  * Landed `Constant Mind` Map Oracle UX polish (`2c0a306`, `741b2ac`), zero-dep pure-Node KTEX v1 mod icon compiler (`c5f3aa9`, `scripts/build-modicon.mjs` -> `mod/modicon.{tex,xml}`), `live_glowberry_guard` (`0a18515`), and `live_craft_guard` + expanded mid/endgame weapons & armors (`74efc6c`).
* **Adapter `0.24.2` (`167396b`) — AG `rev 14` Dense `HardGRU-256` (`e160_h256_r0`):**
  * Built `sim/dst-ag-sim` `rev 14` (`536683f`, `WalledGarden` + Diverse Ruins-Rush Loadouts + Greater `wormlight` `240s` + `perogies` parity, `obs = 0x14506574103c945d`, `fp = 0xc3d98e4764b013f8`, `28/28` Rust PASS, `51/51` Python/VM PASS).
  * Trained `teacher_rev14_gru256` (`76.0%` Val Win / `81.0%` Kill on Colab L4; `6.47` CUs spent, `2,468.89` CUs left, `0` active assignments) and distilled Dense `HardGRU-256` (`fake_int8=True`, `387,939` params, `weights_sha256 = 825e6be2f665...`, `401.6 KB` zip).
  * **One-Shot Locked `test` (`n=200`, `RuinsRush 15 Hz @ 75±25 ms`, `diverse_loadouts=True`, `det=True`):** **`70.0%` Win (`69%` ON / `71%` Lag Comp OFF)**, **`75.0%` AG Kill**, **`99.5%` P2**, **`9,364` Dmg**, `2.83` AGh, `0.01` Charlie (`+30.0 pp` over legacy `r48` `40.0%`; `ThuleciteFull` Val `96.0%`, `DarkSword` `82.0%`, `GlassCutter` `78.0%`, `FreshHambat` `56.0%`, `StaleHambat` `12.0%`; `91.5%–97.1%` real pillar-stun punish verified by Behavior Checker).
  * Verified live inside DST Build `768999` Lua 5.1.4 VM: **`100/100` argmax parity**, **`0.000000 KB/step` GC**, `4.27–4.94 ms` med. Promoted to `mod/` + `perogies` client parity (`167396b`) and installed into Steam `mods/dst_mcp`; **live in-game Ruins/AG verification of `0.24.2` is pending.**
* **`20/20` Human Combat Demo Dataset (`.local/human-demos/`, ignored in `.local/`):**
  * Built `scripts/interactive-trial.mjs`, `rev 12` interactive fixtures (`werepig` `SetWere(300)`, `tallbird_night`, `lightninggoat_charged_night`, `worm_wave` light kit, instant `trial_interactive_reset`), and `combat_v2` `dst_demo_record` (`cdd35fb`, `933e51f`), plus cleaned up `frankenpig_house` explicit `--weapon` spawning.
  * Recorded **`20/20` kept human demos** across 10 Axe (`13,099` frames) + 10 Ham Bat (`6,889` frames) scenarios = **`19,988` native `15 Hz` frames** (`36` total runs, `6/10` zero-hit on Ham Bat incl. `0`-hit `worm_wave` `91.1s` & `0`-hit `hound_wave` `37.7s`).
* **Standalone Workshop Bundle & Tests:** `node scripts/build-workshop.mjs` **PASS** (`17` files, `1,529.0 KB` zipped, `hasCompiledIcon=true`, `0` forbidden strings); `npm test` **718+ PASS / 0 FAIL / 2 SKIP**.
* **`r6` (`SIM_SEMANTICS_REV = 13`) & Post-v1 Backlog:** Add `secs_since_last_attack` + `is_insulated` (`eyebrellahat`/`raincoat`) + full-armor negative-craft, train Glass-Cannon 0-Hit Duelist Teacher with 10–15% human demo auxiliary KL/CE anchor, and plan the post-v1 Character-Agnostic + Skill-Tree-aware Universal Base. See [HANDOFF.md](docs/HANDOFF.md).

## Adapter `0.25.0`: `rev 14` Dual-Shard Surface/Caves Combat, Marotter, `orangestaff`/`yellowamulet` & `#558` Lantern Guard (2026-12-28)

* **Dual-Shard `rev 14` Cutover (`58f2651..ccd3b2e` + Adapter `0.25.0`):**
  * Replaced the single general combat weight file (`combat_lua_weights.lua`, permanently deleted from repo and Steam `mods/dst_mcp`) with dedicated pure-Lua 5.1.4 `int8 RK` shard brains loaded automatically from `TheWorld:HasTag("cave")` (with clean global + `package.loaded` clearing and eager unload on shard switch / `OnNetworkDisconnect`):
    * `combat_surface_weights.lua` (`weights_sha256 = 4507a1c1fcc3...`, `file_sha256 = 1da5b5b48390...`, `271,311` params, `obs = 0xa80246017155474f`, `fp = 0x9ae4917ec3eddedf`): **One-Shot Locked `test.bin` (`n=1,060`, `15 Hz @ 100±25 ms`, `fake_int8=True`, `det=True`) `ALL56 = 72.08% (5.32h)` / `CORE53 = 77.31% (4.99h)`** (`+0.87 pp` / `+0.92 pp` vs Val, `32/32` Standoff, `100%` on `s1_firehound` `0.12h / 0 burns`, `s1_marotter` `1.12h`, `s2_killerbee_swarm`, `s2_lightninggoat_charged_night_insulated`, `s3_hound_wave_4`).
    * `combat_caves_weights.lua` (`weights_sha256 = 222373e7129a...`, `file_sha256 = aa4177347595...`, `271,311` params): **One-Shot Locked `test.bin` (`n=864`) `ALL42 = 85.53% (739/864, 4.78h, val_gap=-0.83 pp)`** (`95.83%` singles, `99.21%` groups `0.0% D`, `84.62%` herds, `84.09%` ruins, `32/32` Standoff, `100%` `s1_worm` `0.31h`, `93.8%` `s1_snurtle` `0.00h`).
  * Verified live inside installed DST Build `768999` Lua 5.1.4 VM (real Klei `strict.lua`): **`100/100` move + `100/100` verb exact argmax parity** on BOTH shards, **`0.000000 KB/step` GC**, `3.92–4.77 ms` med (`N=3..5`) / `11.84–12.07 ms` (`N=19`), `617.0 KB` combined zipped.
  * Upgraded `combat_lua_runtime.lua` & `modmain.lua` (`0.25.0`, `0` new top-level locals) with `OBS_DIM = 965`, `NUM_SPECIES = 43` (Marotter `otter = 42` + anims + neutral force), `is_insulated` (`eyebrellahat`/`raincoat`), rising-edge `secs_since_last_attack`, passive-equip-only `orangestaff` (never telepoof), `yellowamulet`, and `#558` Lantern Guard (`>= 1.0s` drop/pickup cooldown + block `DROP_LANTERN` with `0` visible mobs while keeping post-fight `PICKUP_LANTERN`). Added `marotter` (`+2× meat`) and `killerbee_swarm` interactive trial fixtures.
* **Bundle, Install & Verification (`56178d0`):** `node scripts/build-workshop.mjs` **PASS** (`18` files, `3,256.4 KB` raw / **`1,829.4 KB` zipped**, `21` stripped MCP blocks, `0` forbidden strings); `npm run install:mod` installed `0.25.0` into Steam `mods/dst_mcp` (verified byte-for-byte SHA-256 parity and `combat_lua_weights.lua` absent); `npm test` **719 PASS / 0 FAIL / 2 SKIP**; `test_lua_student.py` **11/11 PASS**.
* **Live Windows Steam Surface Verification (`56178d0`, Adapter `0.25.0`, Steam Build `768999`, Lag Compensation OFF, zero external Python servers, `combat_surface_weights.lua` `load_ms=601.64`, `0` `client_log.txt` errors, `server exit=0, baseline_restored=true`):** **`4 / 4` victories (`6 / 6` kills, `0` deaths, `0` `>100 ms` in-game hitches across `2,407` frames)**:
  * `marotter` (`hambat` + `armorwood` + `2× meat`): **WIN (`0`-hit!)** — `HP=150/150`, `armor=100%`, `kills=1/1`, `hits=0`, `dmg=0`, `t=8.6s`, `steps=95`, `loot=[meat]`, `p50=4.14 ms / max=9.65 ms`.
  * `killerbee_swarm` (`hambat` + `armorwood`, `3×` pre-aggroed): **WIN** — `HP=146/150`, `armor=95%`, `kills=3/3`, `hits=2`, `dmg=4`, `t=7.5s`, `steps=77`, `p50=4.82 ms / max=10.40 ms`.
  * `lightninggoat_charged_night` (`hambat` + `armorwood` + `eyebrellahat` + `lantern` + `torch`, `night`): **WIN** — `HP=140/150`, `armor=87%`, `eyebrellahat=100%` (`is_insulated=true` `210/211f`, `0` electrocutions), `kills=1/1`, `hits=2`, `dmg=10`, `t=15.3s`, `steps=196`, `loot=[meat, meat]`, `1× DROP_LANTERN` + `1× PICKUP_LANTERN` (`dropped_light=[]`), `p50=5.29 ms / max=13.26 ms`.
  * `werepig` (`hambat` + `armorwood`): **WIN** — `HP=134/150`, `armor=80%`, `kills=1/1`, `hits=2`, `dmg=16`, `t=16.9s`, `steps=221`, `loot=[meat, meat, pigskin]`, `p50=4.83 ms / max=10.65 ms`.
  * **Still pending live verification:** Live Caves shard (`combat_caves_weights.lua`) cutover & combat trials and live Ruins/AG `rev 14` Dense `HardGRU-256` runs. See [HANDOFF.md](docs/HANDOFF.md).

## Adapter `0.26.0` (`a3afdc6`): `r7` Dual-Shard Convergence Promotion, `11/13` Live Surface Re-Test Wins & First Live AG `rev 14` Deep-P2 Run (2026-12-28)

* **`r7` Policy-Level Shaping & Dual-Shard Locked `test.bin` Proof (`02449df` -> `a3afdc6`, `SIM_SEMANTICS_REV = 14`, `obs=0xa80246017155474f`, `fp=0x9ae4917ec3eddedf`):**
  * **`combat_surface_r7_v2` (`weights_sha256 = d06005cedf31...`, `file_sha256 = 757f8a1858d6...`, `n=1,060` Locked Test):** **`ALL56 = 78.40% (+6.32 pp, 4.74h)` / `CORE53 = 83.57% (+6.26 pp, 4.48h)`**, **`herds = 44.23% (+30.77 pp)`**, `waves = 91.41%`, `ruins = 100.0%`, `singles = 96.50%` (`firehound/tallbird/marotter/werepig/frankenpig` all `16/16 = 100%`), `groups = 84.34%` (`clockwork_pair/killerbee_swarm/insulated_goat` all `9/9 = 100%`), `Standoff = 32/32`, `DROP_L = 4`, `EQUIP_TORCH = 138 (-9.3×)`.
  * **`combat_caves_r7` (`weights_sha256 = 0dde694c496f...`, `file_sha256 = cd47ba618db9...`, `n=864` Locked Test):** **`ALL42 = 86.81% (+1.27 pp, 4.51h, val_gap = -0.32 pp)`**, `singles = 97.92%`, `groups = 99.21%`, `ruins = 88.07% (+3.98 pp)`, `escape = 74.36% (+3.85 pp)`, `Standoff = 32/32`, **`DROP_L/PICK_L/EQ_L = 908/155/101 (-3.5× / -15.7× / -7.4×)`**.
  * Both bundles verified **`100/100` move & verb exact argmax + `0.000000 KB/step` GC** inside live DST Build `768999` Lua 5.1.4 VM (`strict.lua`); Workshop bundle **PASS** (`18` files, `3,256.3 KB` raw / `1,829.5 KB` zipped, `0` forbidden strings); `npm test` **720 PASS / 0 FAIL / 2 SKIP**; Steam `mods/dst_mcp` installed (`9/9` SHA-256 parity match).
* **Live Windows Steam Build `768999` Benchmarks (Lag Comp OFF, zero external Python servers, `0` `client_log.txt` errors):**
  * **Adapter `0.25.0` Showcase + Caves/AG Proof:** `10/11` Surface showcase wins (`14/15` cumulative Surface wins incl. `0`-hit `tallbird[hambat]`, `0`-hit `4/4` `hound_wave`, `1`-hit `clockwork_pair`, 1-pass `beefalo_pair[hambat]`; sole death `beefalo_pair[axe]`), **Caves dual-shard auto-load verified** (`combat_caves_weights.lua` loaded cleanly on `world_shard="caves"`), and **first live AG `rev 14` Dense `HardGRU-256` run (`ag-rev14-live-0250-try1`, `p50=4.59 ms`)**: lasted **`489.6s` (`8m10s`)**, **`0` AG hits for `355.2s` (`5m55s`)**, **Phase 2 at `319.0s` (`110/150 HP`)**, `36` stuns, `137` `stun_hit`s (`79` P1 + `58` P2, `~7.1k–8.0k` est. dmg), `10/10` flowers preserved, `5/5` lantern drop/pickup, `wilson_died` to 5 Phase-2 `stun_pst` exit hits.
  * **Adapter `0.26.0` (`a3afdc6`) 13-Trial Surface Re-Test (`rl-ab-02`, `server exit=0, baseline_restored=true`, `1 / 24,000` `>100 ms` hitches):** **`11 / 13` wins (`11 / 11` on all non-`beefalo_pair[axe]` trials!)** — **`0`-hit `marotter[axe]` (`13.7s`)**, **`0`-hit `marotter[hambat]` (`19.8s`)**, **`0`-hit `killerbee_swarm` (`9.5s`)**, **`1`-hit `lightninggoat_charged_night` (`15.8s`, `219/219f` insulated, `0` electrocutions)**, faster `tallbird[hambat]` (`41.9s`, `2h`), `tallbird_night` (`23.8s`, `2h`, `dropped_light=1`), `tallbird[axe]` (`77.0s`, `4h`), `werepig[axe]` (`43.3s`, `5h`), faster `clockwork_pair` (`46.9s`, `3h`), `hound_wave` (`24.7s`, `4/4`), `beefalo_pair[hambat]` (`124.4s`, `2/2`, `11h`). Both `beefalo_pair[axe]` tries died (`0/2`, `15h`, `165.7s`/`152.3s`) after pulling `252–260u` with `0` solo frames — surfacing a sim-vs-live Beefalo `KeepTarget` chase-drop gap (`7.0 u/s > 6.0 u/s` shared-home Beefalo never drop pursuit asynchronously in `rl-ab-02`). Live multi-mob Caves shard combat trials and AG `rev 14` follow-up remain pending. See [HANDOFF.md](docs/HANDOFF.md).

## Adapter `0.27.0` (`2bc07c4`): `rev 15` (`r8`) Dual-Shard Parity Promotion, `93%` Caves Lantern Recovery & `9/11` Live Surface Re-Test Wins (2026-12-28)

* **`SIM_SEMANTICS_REV = 15` (`194cca4`, `5ea60df`, `obs=0xa80246017155474f`, `fp=0xefc7d59bdea84cfa`) & `r8` One-Shot Locked `test.bin` Proof (`15 Hz @ 100±25 ms`, `fake_int8=True`, `det=True`):**
  * Calibrated `43/44` Beefalo pairs to real `6.0 u/s` base speed + `SGBeefalo` `graze`/`bellow` idle-locks, gated `Won` on recovering `ground_lantern` (`<= 24u`, `!in_fire_danger`, `inv_free_slots > 0`), added `V_PICKUP_LANTERN` `inv_free_slots > 0` mask gate, and set `80 s2_tallbird_night` to canonical carried lantern.
  * **`combat_surface_r8` (`champion_r8_soup.pt`, `weights_sha256 = f783c7be6b8a...`, `file_sha256 = 77e82e78ba5a...`, `n=1,060`):** **`CORE53 = 83.78% (+0.21 pp vs r7 rev 14, 4.25h [-0.23h])`**, `ALL56 = 78.40% (4.55h, D=10.1%)`, **`herds = 50.00% (+5.77 pp)`** with **`78/104 (75.0%)`** unseen real `6.0 u/s` Beefalo pairs (`day=73.08% [+15.39 pp, 89.8 HP]`, `dusk_night=76.92%`), `escape = 50.00% (+5.13 pp)`, `Standoff = 32/32`, `buried_bias = []`.
  * **`combat_caves_r8` (`champion.pt`, `weights_sha256 = 7781c8a59083...`, `file_sha256 = b49f719ecdcd...`, `n=864`):** **`ALL42 = 85.07% (4.38h [-0.13h], D=8.9% [-0.7 pp], val_gap=-2.05 pp)`** under strict `rev 15` lantern-recovery gate (where `caves_r7` fell to `71.97%` Val), **`DROP_L = 682 (-25%) / PICK_L = 637 (93% pickup-to-drop recovery vs r7's 17%!)`**, `herds = 86.54% (+13.5 pp)`, `groups = 98.41% (0% D)`, `singles = 94.94%`, `escape = 76.92% (+2.6 pp, 0% D)`, `Standoff = 32/32`.
  * Both bundles verified **`100/100` move & verb exact argmax + `0.000000 KB/step` GC** + `V_PICKUP_LANTERN` free-slot gate PASS inside live DST Build `768999` Lua 5.1.4 VM (`strict.lua`). Promoted in **`2bc07c4`** with `modmain.lua` post-clear `dropped_lantern_id` `loot_hold`, rebuilt Workshop bundle (`18` files, `3,258.2 KB` raw / `1,829.8 KB` zipped, audit PASS), `17/17` Steam `mods/dst_mcp` SHA-256 parity, and **`721 PASS / 0 FAIL / 2 SKIP`** in `npm test`.
* **Live Windows Steam Build `768999` 11-Trial Surface Re-Test (`2bc07c4`, Adapter `0.27.0`, Lag Comp OFF, zero external Python servers, `load_ms=485.66`, `0` `client_log.txt` errors, `server exit=0, baseline_restored=true`, `0` in-game `>100 ms` hitches):**
  * **`9 / 11` wins (`9 / 9 = 100%` non-`beefalo_pair[axe]`!):** THREE `0`-hit wins — **`tallbird[hambat]` (`150 HP, 41.5s`)**, **`killerbee_swarm[hambat]` (`150 HP, 3/3, 8.1s`)**, and **`lightninggoat_charged_night[hambat]` (`150 HP, 0 electrocutions, 19.4s`) with live `0.27.0` post-clear `loot_hold` + `PICKUP_LANTERN` -> `dropped_light=[]`**! Huge **`beefalo_pair[hambat]`** improvement (`123 HP, 2/2, 4h, 80.8s` vs `0.26.0`'s `76 HP / 11h / 124.4s`), cleaner **`werepig[axe]`** (`126 HP, 3h, 37.6s` vs `110 HP / 5h`), `marotter[axe]` (`143 HP, 1h, 14.1s`), `clockwork_pair[hambat]` (`122 HP, 2/2, 3h, 68.6s`), `hound_wave[hambat]` (`110 HP, 4/4, 5h, 34.7s`), and `tallbird_night[hambat]` (`130 HP, 2h, 27.2s`, lantern left at `13.37u` — `1.37u` past `modmain.lua`'s `12.0u` `loot_hold` radius vs Rust `24.0u`, flagged for `0.27.1`).
  * **`beefalo_pair[axe]` (#1 & #2):** Try #1 achieved the **first-ever live `beefalo_pair[axe]` clean split & solo kill (`1,007` solo frames, `140/150 HP`, `1h`, `4/4` meat, `84.9s`)**, exiting `targets_lost` `186.1u` from Beefalo #2 (exceeding the harness's 25s/`150u` walk-back window -> logged honestly as `INCOMPLETE 1/2`); Try #2 died (`0/2`, `13h`, `152.1s`, `266.2u` pull, `0` solo frames). Live multi-mob Caves shard combat trials and AG `rev 14` Phase 2 kill follow-up remain pending. See [HANDOFF.md](docs/HANDOFF.md).
