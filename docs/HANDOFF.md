# Fresh-context handoff: DST MCP

## Objective and current state

Build a local MCP interface that lets a connected agent play the Steam edition of Don't Starve Together through a real game client. The first goal is complete on macOS: join an isolated server, select Wilson, and collect twigs, carrots, and grass through ordinary gameplay.

The Windows gameplay flow also passed on November 14, 2026 (America/Denver), through the native Steam client and dedicated server. Wilson collected loose twigs, grass, and a wild carrot; explicit movement and stop completed. The operator reported smooth movement with Lag Compensation OFF. See `validation.windows.json`. A controlled same-route manual/MCP movement comparison remains outstanding; the Mac movement cause remains unproven.

Read root `AGENTS.md` before changing anything. The survival expansion below is authorized. There is no active request to redesign movement, enable lag compensation, publish a Workshop item, or expose MCP publicly.

## Current native Windows iteration: early-survival goal complete; saved alive

**Subsequent authorization:** The operator now explicitly authorizes new worlds,
client/server restarts, mod reinstalls, and unattended engineering iteration toward
axe, pickaxe, science machine, shovel, backpack, log suit, and an ordinary spider
battle. The historical ghost save remains preserved. Current experiments use a
separate ignored `.local/iteration-01` storage root; the old instruction to leave
all gameplay stopped is superseded for these new experiments. Normal gameplay,
client-visible information, and Lag Compensation OFF remain required. Save and
stop any active server when leaving live supervision.

**Final saved checkpoint:** `iteration-01` Wilson is alive on **day 8, daytime**,
with **119 health, 80 hunger, and 84 sanity**. The backpack is equipped; a 100%
log suit and the axe, pickaxe, and shovel are in inventory. The equipped torch
has 51% fuel; two older torches have 17% each. The server saved and exited 0;
no DST processes or listener on port 8766 remained after shutdown. The requested
crafting, survival, and spider-battle milestones are complete. The historical
ghost survivor remains untouched.

The final backpack task rediscovered and picked up the already crafted dropped
backpack, confirming equipment and inventory gain. It did not craft another
backpack. The new ground-output craft verifier is harness-tested only; do not
claim that branch passed live merely because the final backpack goal succeeded.

Verified through the native Steam client and actual MCP calls in this iteration:

- Natural resource gathering, axe and pickaxe crafting/equipping, chopping,
  mining, and collection of resulting logs, stone, flint, and gold.
- Science-machine placement, backpack crafting/equipment, shovel crafting and
  digging, and log-suit crafting. Craft/build success was backed by replicated
  inventory, equipment, or new-structure observations.
- The complete first night passed with unchanged health, under delegated light
  management. Food consumption and replacement-light preparation run locally.
- Returning to remembered food and consuming it produced live hunger increases.
- Explicit guarded retreat passed live. An observed tallbird initially blocked
  every ordinary direction because the clearance test included the origin;
  outward-only routing and a separate retreat goal now permit guarded escape.
- Four ordinary butterfly kills, drop pickups, and eating passed after the
  native close-approach repair. One rare butter and three wings raised health
  from 63 to 127; `recover` with `target_health: 120` completed on observed health.
  The first hit also reduced axe durability from 43% to 42%. Each kill required
  the observed dead state, each pickup an inventory gain, and each meal a
  consumption/vitals change.
- Spider scouting found a visible den and waited at the 12-unit stand-off.
  A separate explicit axe attack with log suit equipped killed an ordinary
  spider with health changing from 127 to 119. Subsequent encirclement and
  failed retreat are a separate safety failure, not a second combat success.
- Gap escape and the wider 35-unit retreat have run live. The earlier 20-unit
  stopping rule resumed gathering too early: after escaping at 83 health from
  the 95-health checkpoint, a warrior pursued Wilson, broke his armor, and left
  him saved at 7 health. The repaired retreat and night-6 light management
  preserved that health. Ten butterfly kills then supported recovery from 7
  to 119: eight eat commands succeeded, and two were cancelled after observed
  health gains. The 100-health recovery goal subsequently completed at 119;
  armor/tools and backpack equipment were restored normally.
- An initial unarmored axe battle dispatched correctly but drew three spiders.
  Native damage protection stopped it after health fell from 150 to 110.
  A subsequent tallbird hit after task termination reduced saved health to 60.
  These earlier failures remain relevant evidence despite the later recovery
  and accepted armored spider kill.

Native computer use now works for inspection, menu interaction, and client
restarts. `npm ci` completed. The latest full suite is **107 passed, 0 failed,
2 platform/symlink skips**, including both installed-game JSON Lua harnesses.
The installed/source Lua SHA-256 matched
`f16d5260690f7dceaceecf43f09e5c6326227899a07fa8481d5f7044a75d805b`
for the final run. Future edits still require mod installation/client restart
or a bridge restart as appropriate; tests alone do not establish live outcomes.

The controller now has bounded session-local resource, structure, walked-route,
and exploration-frontier memory. It reacquires current targets before work,
abandons sightings that cannot be reacquired at their observer location, and
returns to remembered food before searching new terrain when hungry. Return
routes preserve light, food, threat, and damage checks. Optional task deadlines
remain available; fixed exploration/action-count termination was removed.
Frontier returns now retain their selected destination across intermediate
steps, and scouting can return to a remembered den before reacquiring it. These
fixes were loaded during the successful scout run; separate trace evidence is
still needed to claim each specific remembered-route branch was exercised.
Gold-specific remembered returns and distant returns to the science machine
remain unit-tested only, despite live gold gathering and science construction.

New task-level emergency retreat addresses the tallbird failure: nearby threats
or damage with a visible pursuer can interrupt the current action, use a freshly
observed outward escape route, and resume the original goal after clearance.
Without a safe observed exit the task still fails explicitly. When surrounding
threats block every outward route, a fallback selects an observed gap with
bounded clearance from the already identified group; new threats remain
screened. The gap route passed live, but its first run exposed premature
completion at 20 units. Retreat now continues until no threat is observed within
the 35-unit observation range. This also passed live; it is not a guarantee that
an unseen creature has abandoned pursuit.

The new `recover` goal defaults to `target_health: 100` (maximum 150). It uses
ordinary edible inventory and can hunt visible butterflies for wings or rare
butter, collect the drops, and eat them. Butterflies are nonhazard targets; native
attacks now support only ordinary spiders and butterflies. Butterfly hunting
requires positive health, an equipped axe/pickaxe/spear, and normal server target
validation; spider combat retains its 80-health prerequisite. Native kill success
requires observed death, pickup requires inventory gain, eating requires
consumption plus a vitals increase, and recovery completion requires observed
target health. Disappearance, ground loot, or a submitted command alone is not
proof. The complete recovery flow has now passed live acceptance, including
four kills, one butter and three wing pickups/meals, and a 120-health goal.
The later low-health recovery separately reached 119 from 7 and completed its
100-health goal. Cancelled eat commands with observed health gains remain
distinguished from terminal action successes in the evidence.
Butterfly hunting first walks close using a short lead from observed motion on
revealed passable ground, then issues an exact-target native attack. This avoids
the observed maximum-range chase/miss loop without changing server attack rules
or increasing the action timeout. Native attack tags prevent walking from
interrupting a swing; `player.moving` and `player.attacking` expose this state.

Join now waits for enabled controls when resuming into gameplay; fresh character
selection likewise waits for controls before reporting success. Merely seeing
`in_game` during loading is insufficient readiness for an inventory action.
Spider scouting approaches a visible den to a 12-unit stand-off and waits for a
current attackable spider; it does not attack automatically. Dens remain spawn
hazards for ordinary route screening. Juicy bush harvesting uses native PICK then
PICKUP of a newly observed fruit, with inventory gain required for success.

Crawling horrors and terrorbeaks now use their native client
`HostileToPlayerTest` predicate instead of the generic hostile tag alone. This
preserves active threats while harmless sanity hallucinations no longer force
detours. The fix was loaded during successful restoration; the attack whitelist
still permits only ordinary spiders and butterflies.

Crafting a backpack while body armor is equipped can leave the new backpack on
the ground because it cannot enter ordinary inventory. The adapter now reports
`crafted_ground: true, collected: false` only for a new nearby visible ID,
excluding preexisting visible/owned backpacks. The planner picks up a current
visible backpack before crafting another; pickup still requires independent
inventory/equipment evidence. Pickup-first restoration passed live; new-ground
craft recognition remains harness-only.

## Historical survival expansion (November 14, 2026): preserved ghost world

The operator authorized basic survival, eating, collection, crafting, and combat
helpers toward a science machine/backpack. Read `docs/SURVIVAL.md` for the local
controller and tool interface. At that checkpoint, sixteen MCP tools exposed
native actions and bounded local gathering/crafting/survival goals; guarded
waypoint travel had been added after the run and was not yet live-verified.

**Historical game state:** Wilson died on night 3 during the root agent's manual
navigation sequence, after leaving the delegated survival task. The agent failed
to prepare light before that route. The server was saved with `c_shutdown(true)`
and exited 0; the same survivor is now a ghost. Do not describe Wilson as alive,
reset him, replace him, restore a save, or silently create a fresh world. The
operator chose to leave this specific world stopped; it remains untouched by the
new iteration. Preserve that save and use the separate experiment storage root.
This historical cluster uses
survival mode; do not let an all-ghost world run unattended and auto-regenerate.

Verified in that corrected native Windows run:

- Resumed existing Wilson; normal grass PICK, loose-twig PICKUP, berrybush PICK
  all produced inventory gains.
- Native eating consumed food and increased hunger; delegated food management
  ate berries automatically at low hunger.
- A delegated `survive` task gathered reserves, crafted/automatically equipped a
  torch, stayed lit through the complete night from day 2 to day 3, and completed
  at actual dawn. Health remained 100 across that night.
- Science/backpack work gathered grass/twig reserves but exhausted local
  exploration while looking for gold. Longer routing needed high-level help.
- During later manual routing, a shortcut timed out and a waypoint beyond the
  64-unit limit was rejected. Retried known waypoints completed, but the final
  route arrived near night without a torch or active survival task. Observations
  then showed unlit night, health 0, and ghost lifecycle. Exact damage attribution
  is unproven; evidence is consistent with nighttime darkness damage.

Historical final checks: native Windows tests **63 passed, 0 failed, 2 platform/symlink skips**.
Both installed-JSON Lua tests ran and passed. WSL `npm test` with explicit
`DST_GAME_DIR` passed all eight test files; `git diff --check` passed.

The mod installed for that historical run matched source SHA
`6e55538b9198fd48709b854a93cda9964bf7eebf346a5b25080062adb16a9d9e`.
`validation.survival.windows.json` preserves separate initial/corrected run
histories, the successful delegated night, and the later death. It is partial
validation: that artifact does not establish axe/pickaxe, resource work, science
machine/backpack, or combat acceptance. The current iteration's results above
must be recorded separately. Never treat mocked tests as gameplay outcomes.

The initial helper run lost PICK/PICKUP observations and explored without gathering;
physical mouse context was suspected but not proven. Native scene/equipped-item
queries with zero click modifiers corrected the observed symptom in the next run.
It also lost 50 health during daylight with no reported threat; cause unproven.
Current code reports visible aggressive species/replicated attackers, screens
candidate approaches near threats, and stops delegated play on sudden damage.

`src/survival.mjs` plans from client observations and native recipe ingredients;
`src/tasks.mjs` runs plans only on fresh exchanges. Stop cancels tasks and releases
native controls. Disconnected stops are retained for the same session. A task
cannot resume after telemetry loss or session replacement. Guards end when a task
ends: use guarded travel for routes, not an unattended sequence of raw moves.

The previous WSL workspace could not initialize computer use (`sandboxCwd is not
a local file URI`). Native Windows has resolved that blocker. Windows Lua
changes require reinstall/restart. JavaScript planner changes require a bridge
restart after stopping active work. Keep saves/tokens/raw traces under ignored
`.local/`. The original validation files remain historical evidence for the
original movement/collection implementation.

For any change of checkout, identify and stop the prior MCP bridge
before binding port 8766, run `npm ci`, and reinstall the mod from that checkout
with DST closed. A Git clone does not transfer `.local/` or resume this saved
world. The historical cluster remains preserved; current experiments use the
separate authorized storage root documented above.

## Operator preferences and movement evidence

### Initial native Windows checkout verification (before authorized iteration)

- Clean `main` checkout verified at `bd13273d4209b5489b9dddafbed135a4b588ee89` before edits.
- Native desktop control now works: captured the authenticated DST main menu,
  opened Options, and returned to the main menu without changing settings or
  entering a world. The WSL desktop-control limitation above is historical.
- Installed mod SHA matches the committed source. No reinstall or client restart
  was performed. The client displayed release `762172`, 64-bit.
- `npm ci` succeeded using the desktop's bundled native Node/Corepack runtime;
  Node/npm were not on the shell's default PATH. Native tests again passed:
  **63 passed, 0 failed, 2 platform/symlink skips**, including both installed-game
  JSON Lua harness tests.
- The existing loopback bridge on port 8766 returned fresh `frontend` observations
  through the real MCP SDK client, with no active action or task. An initial
  sandbox port query failed to expose that listener; absence from that query is
  not proof the port is free. A second bridge attempt exited with `EADDRINUSE`.
  The existing listener was left running.
- This checkout had no cluster token or saved world. Only an empty, Git-ignored
  `.local/dst-dev/AgentDev/cluster_token.txt` and its parent directories were
  prepared for operator token entry. No cluster configuration or replacement
  world was created; no dedicated server was started.

The resource-memory/guarded-return work identified in this initial checkout
inspection is now implemented. Next validation priorities are repeatable escape
from multiple threats, live new-ground backpack craft verification, and wider
coverage of remembered return routes and stale sightings. Preserve the distinction between last-seen
hints and current visibility; no remembered ID alone authorizes native work.

- Lag Compensation should remain **OFF** for manual play. The operator does not want it enabled unless necessary.
- During the first MCP test, Wilson walked partway and then appeared to jump a short distance: walking interspersed with “zorping,” not deliberate tile-to-tile teleportation.
- The operator subsequently tested a normal/manual Mac game and saw the same severe behavior with lag compensation off.
- Turning lag compensation on removed the visible symptom. This is an observation, not a proven explanation or approved permanent fix.
- The installed Steam client and dedicated server were both Mach-O `x86_64` on an ARM64 Mac. Rosetta was absent initially and the native server failed with error `-86`; installing Rosetta resolved launch. This proves the tested build uses translation, not that Rosetta causes the movement problem or that no native build has ever existed.

For the PC comparison, keep lag compensation off. Use the same short clear route for a manual ground click and one MCP move, with identical window focus and no simultaneous manual input. Compare rendering, walking animation, and position corrections. If both move smoothly, the Mac-specific issue remains separate. If only MCP movement jumps, inspect integration with native prediction/control state. If both jump, examine baseline client/server performance and active mods first.

## Verified Windows evidence

- Date: November 14, 2026, America/Denver; native Windows x64 client/server and Node.js, with this checkout hosted in WSL.
- Steam build `26474873`; game/server build `762172`; unchanged Lua SHA matches the Mac validation.
- Native Windows test suite: 20 passed, 0 failed, 2 platform/symlink skips. The installed-game Lua integration test ran and passed.
- Real MCP SDK discovery exposed all seven tools. Fresh observations reached the authenticated main menu, then `dst_join` completed at native `LobbyScreen`.
- Fresh Wilson selection succeeded. Naturally present loose twigs: `PICKUP`, inventory 0 → 1. Grass tuft: `PICK`, cut grass 0 → 1. Wild `carrot_planted`: `PICK`, carrot 0 → 1.
- One roughly 23-unit exploration walk and one roughly 4-unit walk completed; `dst_stop` succeeded. The operator reported “Smooth; Lag Compensation OFF.” No independent video or controlled manual comparison was captured.
- An initial five-minute test safeguard saved/stopped after the twig pickup. A grass command against the disconnect popup failed. After the operator dismissed the popup, the saved Wilson and twig resumed normally; remaining actions succeeded. Local supervision was adjusted to count inactivity rather than total server uptime.
- Final `c_shutdown(true)` completed; both player and world snapshot `0000000006` exist, and the server exited 0. Final health was 150, with one of each required resource. The server is stopped.
- Token, raw traces, test supervision helpers, and saves remain under ignored `.local/`. The token was entered locally in Notepad, never through chat. No cheats, resource spawns, inventory grants, survivor replacement, or movement changes were used.

## Verified Mac evidence

- Date: November 14, 2026, America/Denver.
- Steam build `26474873`; game/server build `762172`.
- Server: online Klei authentication, one surface shard, loopback UDP `127.0.0.1:10999`, no server mods.
- MCP: official SDK client connected to Streamable HTTP at `http://127.0.0.1:8766/mcp`.
- Join reached native `LobbyScreen`; Wilson was available and selected through its callback.
- Naturally present `carrot_planted`: `PICK`, carrot inventory 0 → 1.
- Naturally present loose `twigs`: `PICKUP`, twigs inventory 0 → 1. **Sapling picking was not exercised**, although the action path supports it.
- `grass` tuft: `PICK`, cut grass inventory 0 → 1.
- Short `move_to` and `stop` commands completed.
- No teleport, inventory grant, resource spawn, god mode, time skip, or server-side companion was used.
- `c_shutdown(true)` saved player/world snapshot `0000000005`; server exited 0 and client returned to frontend.

`validation.json` contains sanitized tool outcomes and inventory evidence. The original test verified task completion; **it did not establish smooth rendered movement**. Its mod SHA identifies the validated Lua implementation. Packaging changes did not alter movement code.

The original Mac token, logs, and save remain at this local-only historical workspace location:

```text
/Users/user/Documents/Codex/2026-11-14/inv/work/dst-dev/AgentDev
```

Original bridge traces were under sibling `work/dst-bridge/`. Neither directory is in Git. Do not recreate these absolute paths on Windows. New clones use `.local/`. Transfer a save only if explicitly requested; never put tokens or personal saves in the repository.

## Architecture

```text
Agent / MCP client
  -> Streamable HTTP /mcp (Node, loopback:8766)
  -> one queued typed command
  <- Lua mod POST /exchange (same Node process, separate protocol)
  -> native client controller/lobby API
  -> normal DST networking
  -> unmodified authoritative dedicated server
```

The Lua mod is client-only (`api_version=10`, `client_only_mod=true`, `all_clients_require_mod=false`). It loads in frontend and gameplay through `modmain.lua`; no third-party `modclientmain.lua` loader is needed.

`AddGamePostInit` starts a static task on `TheGlobalInstance`. It reports before `ThePlayer` exists and while simulation timers are paused. About every 250 ms, it posts compliant JSON observations and pending terminal results. Responses acknowledge the sequence and carry one command or none.

The polling cadence is telemetry/command delivery, **not a movement tick**. DST handles locomotion and prediction continuously. Lua deduplicates command IDs, so repeated delivery does not restart walking. A read-only comparison found no obvious native RPC force-flag mismatch. The mod contains no position-setting or teleport call.

Joining uses native `c_connect`/`TheNet:StartClient` after Steam/Klei authentication. Its `connection_started` acknowledgement precedes the Lua session reset; the bridge reports completion at character selection or gameplay with enabled controls. Selection uses the native lobby callback and normal server validation, and completes after the expected survivor has usable controls. Existing survivors resume and are not replaced.

Movement/collection uses action-picker results, `BufferedAction`, normal player-controller RPC/prediction callbacks, and normal control release. Nearby resources and inventory/vitals come from client replicas. Harvest completion requires an inventory increase. Native movement requests have a 64-unit bound; observations/harvest targets are bounded to 35 units.

## Previous failures and fixes to retain

1. **Rosetta prerequisite:** Intel server failed before Rosetta installation. Steam/OS interaction was handed to the operator.
2. **App bundle permissions:** even elevated Codex installs returned EPERM. Operator ran the narrow installer from Terminal successfully. Do not attempt broad security-disable workarounds.
3. **Lua sandbox crash:** unqualified `pcall` was nil. Standard globals now use explicit `GLOBAL` aliases. The regression test injects only `GLOBAL` and `AddGamePostInit` into the mod environment.
4. **JSON incompatibility:** Klei's `json.encode` has game-specific escapes. Use `json.encode_compliant` for Node-facing payloads. Tests include apostrophes, quotes, newlines, and Unicode. Empty results encode as an array.
5. **False join success:** already being in-game could be mistaken for completion. Joining is now accepted only from frontend and completes after the acknowledged connection transition.
6. **MCP stream probes:** stateless GET/DELETE `/mcp` return 405 instead of 404, matching SDK expectations.
7. **Save semantics:** current `c_reset()` has no save-first argument. `c_save()` and confirmed save completion precede reset if needed. `c_regenerateworld()` destroys a world; it is not code reload.
8. **Harvest animation:** inventory gain can precede the end of pickup animation. Wait for `player.busy=false` before the next action.

The original client also had ActionQueue RB2, Instantly Insights, Craft Pot, Geometric Placement, Combined Status, and Minimap HUD enabled. Their involvement in the movement symptom is unproven. Do not delete/disable the operator's mods without approval; propose a controlled comparison if needed.

## PC acceptance sequence (functional flow completed; manual comparison pending)

1. Follow Windows setup in `README.md`. Set `DST_GAME_DIR` for a nondefault Steam library. Obtain a Klei token locally and initialize the isolated cluster.
2. Run `npm test` with DST installed so the Lua test runs rather than skips. Fix real failures; do not mask them.
3. Install the mod, restart DST, reach the authenticated main menu, and confirm fresh `dst_observe` data.
4. Start the dedicated server and wait for actual world/listener readiness. Connect a real MCP client, discover tools, call `dst_join`, and wait for the result.
5. On a fresh world/player, select Wilson and confirm `player.prefab === "wilson"`. If resuming, report that difference rather than resetting the survivor.
6. Observe and collect each resource normally. Record inventory deltas and target/action types. Distinguish loose twigs from sapling picking.
7. Compare manual and MCP movement over the same clear route with lag compensation **off**. Record rendered motion as well as command completion; sparse positions alone do not prove smoothness.
8. Test a small move and stop, then save/shut down before leaving the player unattended. Preserve a sanitized new acceptance artifact with Windows/game build details.

Only then claim live Windows validation. Additional survival actions, characters, navigation, and visual smoothing should follow the operator's next instruction.

## Owning sources

- Installed game: `data/databundles/scripts.zip` under the resolved content directory. Read in memory or extract to ignored local scratch; never commit it.
- Key scripts: `mods.lua`, `modutil.lua`, `mainfunctions.lua`, `consolecommands.lua`, `components/playercontroller.lua`, `components/playeractionpicker.lua`, replica modules, `widgets/widget.lua`, `json.lua`, and the carrot/grass/sapling prefabs.
- [Klei localhost HTTP allowance](https://kleiforums.com/game-updates/dst/653007-r2465/): client/server `TheSim:QueryServer` may access localhost. No sandbox-escape flag needed.
- [Klei server CLI documentation](https://support.klei.com/hc/en-us/articles/360029556192-Dedicated-Server-Command-Line-Options-Guide).
- [Klei prediction/performance explanation](https://support.klei.com/hc/en-us/articles/360029555272-Network-and-Performance-Troubleshooting-Guide).
- [Official MCP SDK server documentation](https://ts.sdk.modelcontextprotocol.io/server).
