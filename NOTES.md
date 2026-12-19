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

## Training decision

Local native control and offline replay cost no cloud credits. Independent
review blocked training. A partial supervised trajectory cannot verify
full-horizon takeover, fair opponents, a random baseline, reward and mask
semantics, or train/eval equivalence. A native save is not an RL rollout.
Keep retries grouped by world. Keep raw traces, OBS files, and private world
identifiers under local control. [Campaign state](RESEARCH_STATE.json)
records the evaluation split and remaining checks.
