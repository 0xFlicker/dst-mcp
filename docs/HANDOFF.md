# Fresh-context handoff: DST MCP

## Objective and current state

Build a local MCP interface that lets a connected agent play the Steam edition of Don't Starve Together through a real game client. The first goal is complete on macOS: join an isolated server, select Wilson, and collect twigs, carrots, and grass through ordinary gameplay.

The Windows gameplay flow also passed on November 14, 2026 (America/Denver), through the native Steam client and dedicated server. Wilson collected loose twigs, grass, and a wild carrot; explicit movement and stop completed. The operator reported smooth movement with Lag Compensation OFF. See `validation.windows.json`. A controlled same-route manual/MCP movement comparison remains outstanding; the Mac movement cause remains unproven.

Read root `AGENTS.md` before changing anything. The survival expansion below is authorized. There is no active request to redesign movement, enable lag compensation, publish a Workshop item, or expose MCP publicly.

## Survival expansion (November 14, 2026): saved survivor is a ghost

The operator authorized basic survival, eating, collection, crafting, and combat
helpers toward a science machine/backpack. Read `docs/SURVIVAL.md` for the local
controller and tool interface. Sixteen MCP tools expose native actions and bounded
local gathering/crafting/survival goals; guarded waypoint travel was added after
this live run and still needs live verification.

**Current game state:** Wilson died on night 3 during the root agent's manual
navigation sequence, after leaving the delegated survival task. The agent failed
to prepare light before that route. The server was saved with `c_shutdown(true)`
and exited 0; the same survivor is now a ghost. Do not describe Wilson as alive,
reset him, replace him, restore a save, or silently create a fresh world. The
operator explicitly chose to leave this world stopped. Do not restart it or
attempt recovery unless the operator requests further gameplay. This cluster uses
survival mode; do not let an all-ghost world run unattended and auto-regenerate.

Verified in the corrected native Windows run:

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

Final checks: native Windows tests **63 passed, 0 failed, 2 platform/symlink skips**.
Both installed-JSON Lua tests ran and passed. WSL `npm test` with explicit
`DST_GAME_DIR` passed all eight test files; `git diff --check` passed.

The installed mod matches source SHA
`6e55538b9198fd48709b854a93cda9964bf7eebf346a5b25080062adb16a9d9e`.
`validation.survival.windows.json` preserves separate initial/corrected run
histories, the successful delegated night, and the later death. It is partial
validation: axe/pickaxe, resource work, science machine/backpack, and combat have
not passed live acceptance. Never treat mocked Lua/planner tests as those results.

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

The computer-use tool cannot initialize in this WSL workspace (`sandboxCwd is not
a local file URI`), so client restarts currently need operator assistance. Windows
Lua changes require reinstall/restart. JavaScript planner changes require a bridge
restart after stopping active work. Keep saves/tokens/raw traces under ignored
`.local/`. The original validation files remain historical evidence for the
original movement/collection implementation.

For the operator's move to a native Windows checkout, stop the prior MCP bridge
before binding port 8766, run `npm ci`, and reinstall the mod from that checkout
with DST closed. A Git clone does not transfer `.local/` or resume this saved
world. Starting its game server would create a separate world; the existing
cluster must remain stopped unless the operator requests further gameplay.

## Operator preferences and movement evidence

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

Joining uses native `c_connect`/`TheNet:StartClient` after Steam/Klei authentication. Its `connection_started` acknowledgement precedes the Lua session reset; the bridge reports completion only once the lifecycle reaches character selection or gameplay. Selection uses the native lobby callback and normal server validation. Existing survivors resume and are not replaced.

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
