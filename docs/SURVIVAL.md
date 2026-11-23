# Local survival controller

The MCP agent chooses the objective, talks to the player, and handles decisions
that need judgment. The local Node controller handles recipe dependencies,
resource selection, tool changes, and food/light checks. The client mod executes
bounded native actions and reports replicated outcomes. The ordinary DST server
remains authoritative.

The historical native Windows experiment uses the separate
`.local/iteration-01` storage root. Its living Wilson has completed the crafting
milestones, first night, butterfly healing, and an armored axe kill of an ordinary
spider. After retreat repairs and recovery from 7 to 119 health, the final save
is day 8 daytime: 119 health, 80 hunger, 84 sanity, backpack equipped, restored
armor/tools, and an equipped torch with 51% fuel. The server saved and exited 0;
DST and the bridge are stopped. The historical ghost world remains preserved
separately. See `docs/HANDOFF.md` for failures and evidence distinctions.

## Using the tools

`dst_play_start` owns an entire autumn run. Arm it from the authenticated main
menu with the isolated server ready, or resume an existing living Wilson. It
joins, selects Wilson only at fresh character selection, and starts the opening
goal on fresh enabled controls without waiting for another agent call.
`dst_play_status` reports startup timing, milestone attempts, task outcomes, and
the current objective. The sequence is science/backpack, shovel, log suit,
spear, hammer, alchemy engine, two pigskin, football helmet, two big meat, ham bat,
golden pickaxe, golden axe and three living logs. The [autumn run plan](DAY8-SURVIVAL-PLAN.md)
lists the pickup ceilings, source permissions and MCP arguments for replacing the
shopping list or ordering other resources.
Outputs must be observed before a milestone counts. Food and light management
continue between tasks. A blocked milestone records its reason, runs survival
maintenance, and can retry after relevant evidence changes or the next dawn.

Optional `until_day` ends play only after every milestone and that daylight are
reached. Without it, survival continues after the equipment sequence. `dst_stop`
disarms the session before cancelling its child task and native action. Ghosts,
unexpected session changes, disconnected gameplay, observation failures, or five
seconds without telemetry also disarm it. Reconnection never resumes an old
session. Only the session's own initial join may cross a client-session reset.
Standalone tasks retain their bounded scope; use play for management between
goals. Neither stop nor play termination pauses the game or saves the server.

The Mac productive-survival layer separates carrying supplies from consuming
them. Ordinary gathering/crafting goals collect nearby shopping-list items on
short detours, while preserving an immediately usable light reserve. The list
includes observed recipe dependencies and needed tools; it stops accumulating
items after the bounded desired totals. Once immediate light is secured,
optional reserves only take priority for pickups within eight units; distant
grass/twig returns yield to exploration needed by the current goal.
When exploration would otherwise be next, nearby required chopping/mining can
run first if the tool is owned or immediately craftable from carried supplies.
Optional work does not search for its own setup materials. At night it needs
existing covering light or an owned tool and an immediately usable worksite-light
method; tool/light setup, work, loot and owned-torch recovery retain their order.
Proactive safe-food collection targets
75 hunger of carried food, using visible freshness and ordinary food values.
Eating remains driven by hunger, with soon-to-spoil safe food used first.
Explicit travel, retreat, scouting, and recovery retain their own objectives.

Torches stay in inventory throughout day and dusk. Native torch crafting stows
an automatically equipped result before reporting success, and delegated work
stows any held torch at dawn before continuing or completing its goal. Dusk can
prepare two usable torches without burning their fuel. Torch equipment and
stationary-light setup begin only when the observed phase is actually night.

At night, tool work and crafting require a currently observed stationary
light covering the workspace and a usable emergency torch. Wilson's Torch Toss
is used only when its active skill is observed and another torch remains
available. The controller establishes a work light only after the tool,
ingredients, and prototyper prerequisites for the next work or craft action
are ready. Searching for missing materials does not place a torch before travel.
Isolated-tree ignition requires the entire clearance neighborhood to
be currently visible; an ordinary torch alone generally cannot establish that
at night. No remembered survey substitutes for current visibility. The burning
tree's damaging inner radius and approaches crossing it are excluded from usable light.
A campfire provides another ordinary worksite option. If no safe stationary
worksite is affordable, the controller keeps carried light rather than claiming
productive work. Light coverage is rechecked during actions, not inferred from
an old sighting or the action's acceptance.

After productive work and its nearby loot are complete, the task recovers its
placed torch before leaving the workspace or completing its goal. Recovery
requires a successful native toss reporting a lit source and the same currently
visible pickup target ID within eight units. It also runs before a harvest whose
native approach would leave the workspace, and before moving beyond the local
pickup bound even if the light reaches farther. At night the spare torch is
equipped first; during day or dusk a nearby owned torch can be recovered directly.
The controller does not chase distant torches or claim unrelated ground torches.
Full inventory or a failed pickup stops with an explicit reason.

Successful science-machine construction can precede its replicated crafting
availability by an observation. For a recipe requiring science level one, the
task waits up to three seconds from verified construction while that exact
machine remains currently visible within three units. A fresh ready recipe
resumes crafting immediately; an unavailable recipe at the deadline fails
explicitly. Existing machines and higher technology requirements do not receive
this startup grace period.

`dst_work` holds the normal native chop, mine, dig, or hammer control for one
target. Depletion, ghost state, light loss, timeouts, stop, and lost bridge
telemetry release the control. Mere mob proximity and positive-health damage
no longer cancel ordinary work. A local watchdog runs independently of the HTTP observation loop;
MCP polling does not schedule individual swings. This is normal sustained work,
not animation cancelling.

Native walking and moving harvest/work approaches fail after four seconds
without 0.25 units of displacement, releasing controls so the planner can replan.
Busy harvest/work/attack animations suspend this check. Arrival still requires
the original one-unit distance; a collision close to the goal is not success.

`dst_observe` now reports active skills, effective food values/freshness,
stationary light extents, visible mob motion/attack tags, recipe technology
requirements, and revealed terrain/road samples. `dst_map` exposes bounded
session-local walked-route and sighting memory. It does not expose hidden
biomes/topology or authorize work against old target IDs. The expanded recipe
catalog marks executable entries with `supported`; alchemy, hammer, refined
ingredients, football helmet, and hambat now execute through native builder APIs.
Pig heads/houses supply pigskin through ordinary hammering and verified pickups.

See the handoff for live verification of these additions; the earlier Windows
results below do not establish acceptance of the Mac layer. The November 15 Mac
run is saved alive on day 5 at 150 health after food/material reserves, sustained
work, science/backpack/shovel/log-suit crafting, and nighttime rope crafting with
exact thrown-torch recovery at dawn. Day-8 survival and advanced crafting/combat
are not yet Mac acceptance results. A standalone failed or stopped task ends its
food/light management. Automatic play continues only through classified ordinary
blockers; fatal failures still require inspection or saving the server.

Start with `dst_observe`, then preview a goal with `dst_plan`:

```json
{"goal":{"type":"science_and_backpack"}}
```

Delegate it with `dst_task_start`:

```json
{"goal":{"type":"science_and_backpack"}}
```

`timeout_seconds` is optional. Omit it to continue while the goal makes progress;
an explicit value still sets a deadline. Memory remains bounded, and stale
telemetry and failed native actions still interrupt unsafe execution. New
emergency-retreat handling can move away from an observed threat before resuming
the goal; without an observed exit it fails explicitly.
There is no fixed exploration-count or action-count limit.

Poll `dst_task_status` using the returned `id` and `wait_ms: 30000`. Progress
includes the current reason, next action, recent action evidence, and an optional
deadline. A task that cannot proceed fails with a reason; it does not report
the objective complete. `dst_stop` cancels the task and releases native controls.
Then use individual actions or start a new goal.

Other goals:

```json
{"goal":{"type":"gather","product":"cutgrass","count":12}}
{"goal":{"type":"craft","recipe":"shovel"}}
{"goal":{"type":"craft","recipe":"armorwood"}}
{"goal":{"type":"craft","recipe":"researchlab2"}}
{"goal":{"type":"gather","product":"pigskin","count":2}}
{"goal":{"type":"hunt","product":"meat","count":2}}
{"goal":{"type":"survive"},"timeout_seconds":900}
{"goal":{"type":"travel","waypoints":[{"x":12,"z":0},{"x":20,"z":8}]},"timeout_seconds":300}
{"goal":{"type":"scout","prefab":"spider"}}
{"goal":{"type":"retreat"}}
{"goal":{"type":"recover","target_health":100}}
```

Gather counts are desired inventory totals, including equipment and backpack
contents. `survive` defaults to the next dawn. `researchlab` is DST's science
machine recipe; `armorwood` is the log suit. Recipe ingredients and technology
availability come from the running client's recipe/builder APIs.

Use `travel` for routes that should retain food, light, threat, and damage checks.
Supply up to sixteen short waypoints on previously observed terrain; each next
waypoint must be within the native 64-unit movement limit. The controller prepares
light before departure, can interrupt a walk to eat/equip light, and advances only
after arrival. A blocked waypoint fails the route rather than being skipped.
Coordinates above are examples, not a route for the saved world.

`scout` explores for a currently visible, attackable ordinary spider. The scout
objective does not initiate a resource hunt, although ordinary encounter defense
remains active. After success, direct combat can use `dst_attack` with an equipped
weapon. Spider dens are visible landmarks, not attack targets.
The scout stops 12 units from a current den and waits for spider emergence;
the den's spawn hazard still blocks ordinary routes that pass too close.

`retreat` explicitly moves away from visible threats using currently observed
passable routes until no threat is observed within the 35-unit observation range. Unlike
ordinary gathering, proximity or low positive health alone does not stop an
available escape route. It still requires a living player, lighting, fresh
telemetry, and an observed path away from threats. It cannot
guarantee escape from a faster pursuer or a blocked route; inspect its outcome.
Guarded retreat has passed a live native Windows test. Ordinary objectives now
prefer detours or purposeful combat against supported attackers and route
blockers, then resume their original work. Unrelated neutral mobs remain alone.
Positive low health does not force an abort. Explicit retreat remains available,
and unsupported hazards retain route screening. The historical wider retreat
fix passed live; loss of visibility still does not prove a pursuer abandoned
the chase.

`recover` targets observed health, defaulting to 100 with a maximum of 150. It
first consumes suitable native edible inventory; it can then collect healing
loot or hunt a current visible butterfly, preferably with an axe, and pick up
and eat its wings or rare butter. Butterfly hunting and recovery require a living
player with positive health; low health alone does not block harmless prey. Food,
light, threat, and interruption handling remain active. Recovery completion
requires an actual observation at or above the requested health. This flow
passed live: four butterfly kills, one butter and three wing pickups/meals
raised health from 63 to 127 and completed `target_health: 120` on day 6.
The later recovery reached 119 from 7 through ten butterfly kills. Eight eat
commands succeeded; two were cancelled after observed health gains. The
100-health goal subsequently completed at observed health 119.

For direct control use `dst_harvest`, `dst_work`, `dst_craft`, `dst_equip`,
`dst_eat`, `dst_attack`, and `dst_move_to`. Each returns an action ID;
`dst_action_status` reports the result. Work leaves drops to be collected by
harvest. Native attacks support butterflies, ordinary/warrior spiders, hounds
(including fire/ice variants), frogs, pigs, tallbirds, and beefalo. All require
a living player, fresh observation, and a supported equipped weapon. The planner
uses common-mob combat for useful encounters and isolated tallbird/beefalo hunts
for needed meat. Nearby butterflies are bounded opportunities for useful wings.
Success requires replicated death; disappearance or nearby loot is insufficient.

Adapter 0.5.1 moves encounter control to the native update loop. It observes
visible animation transitions, frames, targeting, and attack/movement tags.
The phases cover approach, bait, enemy commitment, evade, and punish windows.
Tallbirds allow up to two ordinary swings and beefalo up to six in a window;
incoming attacks shorten it. A lone spider can be stunlocked. Dodge segments
and endpoints account for visible attackers, passable terrain, and light.
There is no animation cancelling. Rejected attacks and interrupted dodges stay
inside the encounter for local recovery instead of returning idle to the planner.

`local_control` reports ownership, manual revocation, suspension, and active
encounter state. Its bounded sequenced trace includes phase changes, visible
animation cues, attack requests, observed swings, and player damage. Counters
are diagnostics; observed swings are not verified landed hits. Temporary HTTP
loss retains local combat. Explicit stop, physical gameplay input, or an actual
world change revoke control. A new bridge observes an unknown encounter until
it clears or an explicit stop is issued; it cannot adopt the old objective.

The first Mac tallbird trial on adapter 0.4.1 ended in a saved ghost on world
day 7. An interrupted dodge timed out, and the planner then blacklisted the
engaged target and stopped on a blocked food route. The native correction has
regression coverage; it is not proof of successful live tallbird kiting.
That Node retry/blacklist path has been removed. The local controller owns
encounter recovery and may suspend gathering/travel for defense, then resume
the useful action after clearance. A briefly missing target is not a confirmed
kill. The new behavior still needs live calibration; see the separate
[combat trial criteria](COMBAT_TRIALS.md).

Butterfly hunting uses native walking to close the gap before a swing. A short
lead comes from observed target motion and is restricted to revealed passable
ground; the attack still names only the chosen butterfly. This fixed a live
chase/miss loop where maximum-range swings let fleeing prey move beyond hit
range during windup. The local helper does not walk while the native attack tag
is active, preserves its existing action deadline, and reports
`player.moving` and `player.attacking` for diagnosis. The server still determines
attack eligibility and damage.

Wait for `dst_join` or `dst_select_character` to finish, then confirm fresh
`player.controls_enabled` and `player.busy === false` before manual inventory
actions. A player entity can appear during loading before controls are usable;
transition success now waits for enabled controls. Equipping a log suit can drop
the backpack on the ground. Recover the visible backpack with `dst_harvest`;
success requires an inventory/equipment increase, not merely a pickup animation.
Crafting a backpack with the body slot occupied can also put the new output on
the ground. Native craft reports `crafted_ground: true, collected: false` only
for a new nearby visible ID, excluding preexisting visible and owned backpacks.
The planner prioritizes a current visible backpack pickup before recrafting.
The final live restoration picked up an existing dropped backpack; the new
ground-output verifier has harness coverage, not live acceptance yet.
Juicy bushes similarly require native picking followed by pickup of newly
observed fruit; their ground drops alone do not count as harvest completion.

Sanity shadows use native client hostility rules: crawling horrors and
terrorbeaks can carry a hostile tag while harmless. Their `HostileToPlayerTest`
predicate now controls this classification, with replicated targeting-player
evidence still retained. Dens and other hazards are unchanged; this does not
add shadow combat to the supported attack targets.

Raw `dst_move_to` has no survival controller. Do not chain raw moves across dusk
and assume a completed or cancelled survival task still protects the player. In
the historical ghost-world test, one delegated night succeeded, but later manual
navigation outside that task ended without light and Wilson died. The new living
survivor's successful delegated night does not extend protection beyond task
completion. Guarded routes and retreat retain safety checks only while active.

## Division of intelligence

| Responsibility | Location | Reason |
| --- | --- | --- |
| Movement, native action picker, replica reads, action verification | Client mod | Uses the same controls and information available to the real player. |
| Recipe prerequisites, resource selection, retries, task memory | Local Node code | Deterministic, inexpensive to run every observation, and testable without a model call. |
| Food, light and danger checks | Local controller plus native action guards | Must react while the MCP agent is composing a response. |
| Choosing a base, taking a combat risk, negotiating manual control, narration | MCP agent | Depends on player intent and broader context. |
| Aim, combat timing, visual hazard recognition (future) | Optional local learned policy | Useful only where fixed logic and native client signals are inadequate. |

Current exploration selects short routes on revealed, client-visible ground.
Session-local memory retains up to 512 resource sightings, 32 structures, 1024
walked positions, and 512 observed unexplored directions. Return routes follow
edges witnessed between nearby player positions; gaps and position jumps do not
prove an edge. Missing nearby resources expire; revisiting a sighting's observer
location without reacquiring it also abandons that hint to prevent return loops.
Remembered locations only guide
travel: work and collection require a fresh observed target. When local routes
are exhausted, the planner can return to a remembered unexplored direction and
recheck it against fresh client observations. Food, light, threat, and damage
guards remain active during return travel. Session replacement clears memory.
At low hunger, the planner tries a reachable remembered safe-food source before
exploring new terrain. A failed return edge is excluded from subsequent routes.
Food returns and resulting hunger increases have passed live verification.
Selected frontier destinations now remain fixed while traversing intermediate
return steps, and spider scouting can return to a remembered den before looking
for it again. These fixes were loaded during the successful scout run; that
alone does not establish that each remembered-route branch was exercised.
Gold-specific remembered returns and distant science-machine returns remain
unit-tested only. Live gold gathering and crafting do not establish those routes.
The controller does not query server map topology, hidden resources, or
authoritative enemy state. Tool execution keeps normal server
validation; there is no arbitrary Lua evaluation endpoint.

A task owns the single command slot. Manual actions require stopping it first.
Repeated command delivery cannot restart an action. Tasks terminate on session
replacement, missing telemetry, an explicit deadline, or an unrecoverable
blocker. Native stop delivery is retained for a reconnect in the same session.
Stopping a task does **not** pause DST or stop the dedicated server. Save and
shut down the isolated server when leaving a survivor unattended.
Standalone task completion and failure also end food/light management. Check the actual
lifecycle before another command; ghost replica health is not evidence of a
living survivor. Do not reset or replace a dead survivor to manufacture a passing
acceptance result.

## Next layers to evaluate

1. Record sanitized task transitions and outcome evidence from real gameplay.
   Expand regression scenarios from actual failures before adding policy complexity.
2. Validate the implemented session-local memory and witnessed-route graph over
   longer live journeys: stale resource sightings, blocked return edges, food
   detours, interrupted travel, and returning to science-machine access. Improve
   route choice from observed outcomes while preserving fresh target acquisition
   and native arrival evidence.
3. Calibrate combat in authorized isolated trial worlds with axe/log suit,
   controlled creatures, and checkpoint resets. Preserve every failed attempt;
   record independent received hits/deaths separately from client decisions.
   Then test the proven controller in ordinary survival progression. Beefalo
   groups remain deferred. See [combat trials](COMBAT_TRIALS.md).
4. Add optional image perception for things client replicas do not convey well.
   Associate visual detections with observed entities; treat uncertain detections
   as uncertain. Do not replace reliable recipe or inventory APIs with vision.
5. Only then evaluate local imitation learning or reinforcement learning for
   bounded skills such as dodging and kiting. Collect consented gameplay examples,
   compare a learned policy with deterministic baselines, and keep action limits,
   interruption, and outcome checks outside the learned policy.

This separation permits new controllers without making the conversational agent
issue every movement or swing, and without giving a learned model unrestricted
game or machine access.

## Live acceptance

The operator now authorizes new experimental worlds, restarts, mod reinstalls,
and continued iteration. Preserve the historical stopped ghost save and use the
separate authorized experiment root. Current `iteration-01` has a living saved
survivor with all requested early-survival milestones complete. Native computer
use works on this Windows checkout, and `npm ci` has completed.

Keep Lag Compensation OFF. Reinstall the mod with DST closed after Lua edits,
restart the bridge after JavaScript edits with active work stopped, and use the
real MCP SDK client. Record game/mod versions and initial state. Verify lifecycle
and enabled controls before treating a rejoin as ready for gameplay.

Current live acceptance has established natural gathering; axe/pickaxe craft,
equipment and work; wood/stone/gold pickup; science-machine placement; equipped
backpack; shovel craft/digging; log-suit craft; food/light management; a complete
first night with unchanged health; and explicit guarded retreat. Returning to
remembered food and hunger increases have passed live acceptance. The repaired
butterfly hunt and recovery goal healed 63 to 127 through four observed kills
and verified pickup/eating. Scout found a den and waited at 12 units, followed
by a separate explicit armored axe attack that killed an ordinary spider while
health changed from 127 to 119. The initial unarmored fight and later tallbird
damage remain separate earlier failures.

After the accepted spider kill, encirclement left Wilson saved at 95 health.
Gap escape then reduced health to 83, and premature completion at 20 units led
to armor loss and a later save at 7. The repaired 35-unit retreat, unchanged
health through night 6, recovery from 7 to 119, restored armor/tools, and pickup
of the dropped backpack all passed live. The final saved day-8 survivor is alive
at 119 health. The latest full suite passed **107 tests with 0 failures and
2 platform/symlink skips**, including both installed-game Lua harnesses.
The specific frontier/remembered-den return branches still need trace evidence
distinct from overall scout success; new-ground backpack craft verification
also remains harness-only.

Verify natural grass/twig/flint collection; axe and pickaxe crafting/equipping;
tree chopping and boulder mining; inventory gains from resulting drops; safe-food
consumption with hunger change; torch crafting/equipping and survival through a
real night; science-machine placement; nearby backpack crafting and equipment.
Exercise `dst_stop` during delegated work and check that it does not resume.
Shovel/log-suit and a spider kill each require their own outcome evidence; do not
infer a kill from an attack request or a disappeared target.

Record unit tests, installed-game Lua harness results, and live outcomes
separately. A mocked builder or MCP request is not proof that a live science
machine was placed. Save/shut down and verify clean server exit after testing.
