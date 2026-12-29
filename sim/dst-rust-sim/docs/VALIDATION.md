# Measurement and validation plan

**Status — baseline live measurements captured; automated parity gates implemented.** Live macOS build-`768999` server reference measurements and traces have been captured (summarized in [docs/research/LIVE_DST_MEASUREMENTS.md](research/LIVE_DST_MEASUREMENTS.md) and [the unified handoff](../../../docs/HANDOFF.md), with raw saves/traces kept privately under `.local/`), and automated parity gates (`G1`–`G5`, `dst-rl` Gate T6, and `dst_replay::diff_replays`) run in `crates/dst-sim` and `crates/dst-rl`. The methodology and experimental matrices below govern ongoing validation and regression testing. Read [the evidence](FINDINGS.md) before converting an observation into an assertion.

## How to compare

Use an owned controlled world. Start small enough to explain one disagreement. Preserve a private manifest with game build, platform, client and server revisions, mod set, scenario, initial state, seed or random inputs, actor commands, sampling method and exact simulator revision. Repeat the real scenario to estimate its own variability before setting numerical tolerances.

- Capture at authoritative simulation ticks where observable. Include a monotonic sequence within each tick, event source, entity identity, state and state time, animation frame and completion, position, requested motor velocity, actual velocity, tags, query results, damage and action receipts as relevant.
- Distinguish a directly observed callback from a phase inferred between two observations. Record unavailable fields as unknown. Do not invent substeps. Compare with a separate client recording to quantify sampling and replication effects.
- Match entities by scenario identity and spawn history across runs. Check ordered event streams and state transitions before aggregate success. Report the first mismatch, competing explanations and smallest reproduction. Add tests on independent layouts before calling a behavior supported.
- Regressions must preserve failures and interventions. Summarize results without raw data. A test passing against a sibling simulator measures agreement with that model only.

## First experiments

| Question | Controlled intervention | Discriminating observation |
| --- | --- | --- |
| When does an entity become discoverable? | Create, add transform, tag, move, hide, parent, put in inventory, drop and remove within and across ticks | Ordered query membership and validity after every change |
| What runs offscreen? | Move the last player away and return after a known interval | Sleep/wake callbacks, brain updates, component ticks, timers, spoilage and catch-up |
| Which clock drives callbacks? | Schedule immediate, next-frame and periodic work, interrupt a state, then repeat across sleep and pause | Ordering of deadlines, state changes, game time and static time |
| Which position does a query see? | Compare transform changes, teleport, parent motion and motor motion before and after a tick | First query observing each move and the corresponding physics position |

Use one inert object and one active creature first. Expand only when a specific ambiguity remains. Verify that observation itself does not wake dormant objects or change ordering.

## Spatial query matrix

- At radius 10 probe origins at 9.999, 10 and 10.001 units. Repeat on diagonals, negative coordinates and with large bodies overlapping an otherwise excluded boundary. Vary height with X/Z fixed. Repeat without a physics body.
- Shuffle creation order, place entities at equal distances, move them away and back, then recreate or reload. Compare raw order and the first target actually selected. Check registered and ordinary searches on the same tick.
- Exercise required, forbidden and any-of tags, empty lists, duplicates, conflicts, no filter and immediate mutation. Test hidden, dead, sleeping, parented, carried, ghost and pending-removal states independently.
- Hold a returned array while moving or removing results and issuing another search. Check list stability separately from entity validity. Compare server and client populations over increasing radii.
- For optimization, compare every ordered result against the exhaustive reference over randomized arrangements. Profile calls per tick, candidates examined, sorting, allocations and Lua crossing costs.

## Animation and collision matrix

| Scenario | What to vary | What to record |
| --- | --- | --- |
| Clip clock | Single clip, queue, interrupted clip, loop, seek, speed, sleep | First and last frame, completion flag, event order and drift |
| Wilson chop | Release or move before and after work and recovery | Work receipt, buffered action, tags and earliest next input |
| Free motion | Rest, reversal, stop, override, knockback | Position deltas, motor and actual velocity. At 6 units/s, 0.2 units per 1/30 s is a prediction to test |
| Obstacles | Head-on, glancing, tight gap, diagonal edge, road, coast, cave void | First touch, normal, sliding, resting clearance and penetration |
| Moving bodies | Different masses, stopped and active motors, collision mask changes | Push response and contact lifetime |
| Pillar charge | Permanent and fallen pillars, velocity either side of squared speed 42 | Incoming, callback and resolved velocity, both contacts, delayed event, stun and destruction |
| Airborne items | Launch speed, height, gravity and surface | Flight path, bounce, settling and first query visibility |
| Simultaneous hits | Vary spawn order and attack start tick | Which action commits, interrupts or changes target first |

## Guardian leap

The initial discrepancy is 15 nominal airborne animation frames versus 16 ticks in the sibling model. Do not tune the duration to force an outcome.

1. Record state entry, target lock, destination, animation length reported by the host, motor command, collision mask and successive positions.
2. Mark the frame-14 ground-pound request, both scheduled ring executions, actual damage, animation completion, landing search, stun or recovery and radius restoration separately.
3. Repeat with an empty landing area, Wilson near the boundary, a destructible object, and a character overlapping the landing point. Compare with the client timeline for the same events.
4. Determine whether the extra tick comes from clip duration, final-frame hold, deferred events, physics integration, sample timing or how the interval was counted. Preserve an unresolved result if instrumentation cannot distinguish them.

## Progression criteria

Prove a repeatable short interaction first. Then exercise Wilson's hunger, damage and eating, travel and pickup, crafting and chopping, light through night, spider combat and the Guardian encounter. Verify resulting state such as item count, work remaining, HP and death. Animation or command acceptance alone is insufficient. Evaluate full expeditions only after individual discrepancies and known unsupported cases are documented.
