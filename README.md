# DST MCP

Control a real Don't Starve Together **Steam client** through MCP. Join a local dedicated server, select Wilson, and delegate gathering, crafting, food, and night-light management through normal game actions. The local controller handles repeated actions and recipe prerequisites; the MCP agent chooses goals and can take over.

**December 20, 2026.** The [latest Guardian attempt](docs/HANDOFF.md#four-attempts-on-world-7) reached the living Guardian on day 9.74 with Wilson at 150 health, 148 hunger and 36 sanity. This was a supervised checkpoint retry. Both shards saved before combat. The campaign is stopped. A fully provisioned arrival on a fresh world remains open.

On November 14, 2026, the gameplay flow passed on both macOS and Windows: Wilson collected one wild carrot, one naturally present loose twig, and one cut grass. Movement and stop commands also completed. See [Mac evidence](validation.json) and [Windows evidence](validation.windows.json). The Windows operator reported smooth MCP walking with Lag Compensation OFF; a controlled comparison with manual walking remains outstanding.

The early-survival goal passed in a separate authorized Windows world: axe, pickaxe, shovel, log suit, gold/stone mining, logging, a science machine, an equipped backpack, night survival, and an armored axe kill of an ordinary spider. Retreat failures led to further fixes and normal butterfly healing from 7 to 119 health. Wilson is now saved alive on day 8 with 119 health, 80 hunger, 84 sanity, backpack equipped, and restored armor/tools. The server saved and exited cleanly; DST and the bridge are stopped. The historical ghost world remains preserved. See [early survival evidence](validation.early-survival.windows.json) and the [handoff](docs/HANDOFF.md); mocked tests remain separate from live evidence.

The November 15 Mac iteration adds automatic startup, continuous survival between milestones, opportunistic gathering, and purposeful combat. Startup reached its first action in 215 ms after controls became ready. Resumed survival reached day 6 at full health; a later natural tallbird trial on world day 7 ended in a preserved ghost after a dodge failure. The later mapping run reached day nine with the same saved Wilson across client restarts, as recorded below. See [continuous-play evidence](validation.continuous-play.mac.json).

For a fresh coding-agent context, start with [AGENTS.md](AGENTS.md) and [docs/HANDOFF.md](docs/HANDOFF.md). The handoff includes the movement issue, operator preferences, and next acceptance sequence.

For the current [Guardian rush](#guardian-rush-and-local-replay), use the [opening orders](config/guardian-opening.json). The [day eight plan](docs/DAY8-SURVIVAL-PLAN.md) describes the earlier Mac experiment. For manual Ancient Guardian arena play and 20 Hz demo recording, see [docs/PLAY_ARENA.md](docs/PLAY_ARENA.md). For the next-stage clean-room Rust simulator and local training plan, see [docs/RUST_SIM_PLAN.md](docs/RUST_SIM_PLAN.md). For 1:1 tile fog-of-war biome & POI prediction (`dst_predict_map`, `dst_watch_pois`, `find_poi`), see [docs/MAP_UNET.md](docs/MAP_UNET.md).

## Windows quick start

Install Steam and DST, Node.js 22 or newer, and Git. Sign into Steam and launch DST once to complete any Klei setup. Clone the repository, then open PowerShell in the clone.

When switching checkouts, identify the previous MCP bridge before stopping it. Only one bridge can use port 8766. Run `npm ci` and reinstall the mod from the chosen checkout with DST closed. Git does not transfer `.local/` tokens, saves, or traces. Preserve the historical worlds and use a new isolated `DST_STORAGE_ROOT` for a fresh experiment. Starting a server from a fresh clone does not resume a saved survivor.

```powershell
npm ci
```

The default game location is `C:\Program Files (x86)\Steam\steamapps\common\Don't Starve Together`. For a different Steam library, set the installation directory in each terminal that uses the scripts:

```powershell
$env:DST_GAME_DIR = "D:\SteamLibrary\steamapps\common\Don't Starve Together"
```

Initialize the isolated cluster and put a Klei server token in the generated file:

```powershell
npm run setup:game-server
notepad .\.local\dst-dev\AgentDev\cluster_token.txt
```

Paste the token as one line without quotes. It stays on this computer and is ignored by Git. Generate/retrieve it through [Klei Game Servers](https://accounts.klei.com/account/game/servers?game=DontStarveTogether); do not paste it into a chat, commit, or issue. The Mac's token and saves are not included in this repository.

Quit DST, install the client mod, then reopen DST through Steam:

```powershell
npm run install:mod
```

The Windows installer copies files and preserves other mods/settings. Rerun it after editing the Lua source, then restart DST. It does not require symbolic links or Windows Developer Mode. If installation fails in a protected directory, have the operator run the same narrow installer with the required filesystem permission.

Start the bridge and game server in two terminals:

```powershell
# Terminal A
npm start
```

```powershell
# Terminal B (also set DST_GAME_DIR here if needed)
npm run start:game-server
```

Wait for the server-ready message. Open DST to its authenticated main menu, accepting the standard local-mod warning if shown. Keep **Lag Compensation OFF** for the first PC comparison; this is the operator's preferred setting.

### A fresh world with caves

On Mac, choose an unused storage directory for the paired world. Use the same
terminal for setup and startup, and provision the generated cluster token as above.

```sh
export DST_STORAGE_ROOT="$PWD/.local/my-cave-world"
npm run setup:game-server -- --caves
npm run start:game-server
```

Wait for both shards to connect, then join the surface on port 10999.
Use a craft task for a pickaxe and a reserve torch. A scout task with
`{"type":"scout","prefab":"cave_entrance"}` finds a plugged sinkhole.
Equip the pickaxe and call `dst_work` with its observed target and `MINE`.
The work receipt identifies the open mouth and fresh drops. Use `dst_harvest`
on the loose items and verify the inventory gains before descending.

`dst_cave_travel` takes the current target ID of an open sinkhole or cave
stairs. On arrival, `dst_map` records the two witnessed endpoints. After
returning to the surface, `dst_map {"shard":"caves"}` reads the retained cave
map. Use the game-server terminal's `{"op":"shutdown"}` to save both shards.

For lantern supplies, start a task while Wilson is beside a marked staircase.
The radius is measured in world units. The task picks bulbs from visible
light flowers and returns to the same stairs before reporting its inventory.

```json
{"goal":{"type":"forage_near_stairs","product":"lightbulb","count":2,"radius":48}}
```

Two bulbs, three twigs and two ropes make a lantern at an alchemy engine.
Use `dst_drop_light` to leave the torch at base. Wilson can carry the lit
lantern while traveling and set it on the ground to free his hand for an axe.

For a longer cave expedition, start `dst_task_start` underground with the
following goal. Wilson searches revealed ground for a rooted lichen plant.
Mud, chained pillars, light flowers and stalagmites influence his route.
Only a current sighting of lichen completes the search. The task can pick
bulbs, refuel the lantern and gather food as it explores.

```json
{"goal":{"type":"scout","prefab":"lichen"}}
```

## Connect an MCP client

Use Streamable HTTP at:

```text
http://127.0.0.1:8766/mcp
```

Both endpoints are loopback-only. `/mcp` is for the agent; `/exchange` is the separate JSON endpoint polled by the Lua mod. No public deployment, tunnel, or Workshop publication is required.

The bundled CLI is a real MCP SDK client:

```sh
npm run call -- list
npm run call -- dst_observe
npm run call -- dst_join
```

Commands return an action ID. Call `dst_action_status` with `id` and optional `wait_ms` up to 30000 before the next command. When observation reports `character_select`, call `dst_select_character` (defaults to Wilson). A saved survivor resumes directly and cannot be replaced by this tool.

Choose a current `target_id` from `dst_observe` and call `dst_harvest`. Success requires an observed inventory increase. The game keeps running while the agent thinks. A delegated survival task handles basic food and light checks between actions and interrupts gathering for urgent safety needs. This is bounded automation, not a guarantee of unattended survival.

| Tool | Purpose |
| --- | --- |
| `dst_observe` | Connection, observation age, lifecycle, player vitals/inventory, nearby resources, watched POIs, active command |
| `dst_map` | World-bound witnessed routes, revealed terrain/roads, resource hints, fog edges and search destinations |
| `dst_predict_map` | Predict unrevealed biomes and POIs from Wilson's client-revealed fog-of-war map via the loopback 1:1 MapUNet server (`127.0.0.1:8768`), returning fog peaks and travel-time-ranked frontiers. See [docs/MAP_UNET.md](docs/MAP_UNET.md). |
| `dst_watch_pois` | Inspect or dynamically update the client mod's `poi_watch` prefab list (cap 64) at runtime (`get`/`add`/`remove`/`replace`/`reset`) without editing Lua. Reported in `dst_observe.observation.watched_pois` and matched by `find_poi` for observed sightings; prefabs in the trained taxonomy also feed `dst_predict_map` as `witnessed_pois` (learned fog prediction remains limited to the model taxonomy). |
| `dst_viewer_map` | Set `enabled` to show or hide occasional four-second views of the revealed map during peaceful travel. Defaults on. |
| `dst_viewer_camera` | Set `enabled` to follow Wilson's walking direction with native 45° camera turns. Defaults on. |
| `dst_demo_record` | Toggle passive 20 Hz arena state + native client RPC recording to `.local/human-demos/<run_id>.jsonl` without interfering with manual controls. See [docs/PLAY_ARENA.md](docs/PLAY_ARENA.md). |
| `dst_join` | Join `127.0.0.1:10999` from the authenticated main menu |
| `dst_select_character` | Choose Wilson in the native character lobby |
| `dst_move_to` | Walk to `x,z`, at most 64 world units from the player |
| `dst_harvest` | Collect one observed natural resource or loose item within 35 units |
| `dst_wormhole_travel` | Enter a visible wormhole and record the pair after Wilson arrives beside a different mouth on the same shard |
| `dst_open_tumbleweed` | Open a visible tumbleweed and report its observed drops for separate pickup |
| `dst_work` | Hold native chop, mine, dig, or hammer control on a visible target; verify depletion/drops |
| `dst_craft` | Build by native recipe ID, including Wilson's unlocked transmutations. A receipt requires observed output or placement. |
| `dst_precraft` | Pay for a native placeable recipe and confirm the builder holds it for later placement |
| `dst_equip` / `dst_unequip` / `dst_eat` | Equip, stow, or eat observed items and verify the resulting change |
| `dst_play_pan_flute` | Play a carried Pan Flute near an awake ordinary Splumonkey or bishop. Check the verified charge and newly sleeping targets. |
| `dst_beard_transfer` | Use Wilson's open beard storage to hide a carried stack or withdraw it by item ID. Inspect hidden stacks under `inventory.beard`. |
| `dst_attack` | Fight a visible supported mob using native attacks and local kiting |
| `dst_toss_torch` | Use Wilson's active Torch Toss skill to establish observed stationary light |
| `dst_ignite` | Light a currently observed isolated tree after native clearance checks |
| `dst_drop_light` | Set down an owned torch or lantern by item ID. The lantern receipt confirms light at the drop site. |
| `dst_refuel_lantern` | Use a carried light bulb on a carried lantern. Verify that the bulb stack decreases and the same lantern gains fuel. |
| `dst_cook_meatballs` | Load a visible crock pot with one raw monster meat and three suitable fillers, then cook and harvest. Use `dst_eat` on the resulting inventory item. |
| `dst_cook_green_cap` | Cook one carried green cap at a nearby lit fire. Verify that the raw count drops and the cooked count rises before using `dst_eat`. |
| `dst_cook_blue_cap` | Cook one carried blue cap at a nearby lit fire. Verify the cooked cap before choosing it for sanity recovery. |
| `dst_recipes` | Search the survivor's native crafting library by ID or product. Read costs, technology, prototype requirements and current availability. |
| `dst_plan` | Preview a survival goal and its next action or blocker |
| `dst_task_start` | Delegate gathering, crafting, science/backpack, survival, guarded travel, scouting, cave foraging, targeted `find_poi` search, retreat, or health recovery |
| `dst_task_status` | Inspect goal progress and recent action evidence |
| `dst_play_start` / `dst_play_status` | Arm startup, continuous survival, and autumn milestone progression; inspect outcomes |
| `dst_stop` | Disarm automatic play, cancel its task/action, and stop controls |
| `dst_action_status` | Read or wait for the command's result |

## Biome & POI Prediction (MapUNet)

Two 1:1 native-tile Residual UNets (`surface`: 43 biome/POI targets; `caves`: 38 biome/POI targets, trained on ~10,000 offline DST worlds) predict hidden biomes and landmarks strictly from Wilson's revealed minimap and witnessed POIs, then rank reachable fog frontiers using 1:1 geodesic Dijkstra + peak-sharpened expected travel cost.

Each comparison below runs on an **unseen held-out test map**, synchronized by real tiles walked (`Baseline` nearest-frontier search on the left vs. live `MapUNet` fog heatmap + travel-time-guided search on the right):

![Overworld Pig King — Baseline vs MapUNet](docs/media/map-unet-pigking.gif)

![Caves Ancient Pseudoscience Station — Baseline vs MapUNet](docs/media/map-unet-ancient-altar.gif)

On 50 held-out test maps per shard (`map-unet-v2`, strict revealed-only fog-of-war, 120-step budget; percentages report reduced mean road-adjusted travel distance on paired episodes where both policies succeeded):
- **Overworld (`ep 69`):** Pig King discovery **`76%` vs `14%`** (`5.4×`), Oasis **`60%` vs `16%`** (`3.8×`, **`-61.9%`** paired travel distance), Pig Houses **`98%` vs `80%`** (**`-38.8%`** paired travel distance), Gold Rocks **`100%` vs `96%`** (**`-35.5%`** paired travel distance).
- **Caves (`ep 70`):** Ancient Pseudoscience Station **`58%` vs `0%`**, Ancient Guardian **`8%` vs `0%`**, Glowberries **`72%` vs `58%`** (**`-73.7%`** paired travel distance), Light Bulbs **`100%`** (**`-92.3%`** paired travel distance).

Download the pretrained checkpoints from [Hugging Face (`0xflicker/dst-mcp-models`)](https://huggingface.co/0xflicker/dst-mcp-models) into `.local/map_model/` and start the bridge:

```sh
npm run map:download
npm start
```

With both checkpoints installed and the [Python environment](docs/MAP_UNET.md) ready, the bridge starts or reuses the local model server on port 8768. Open the map and press N if the overlay is hidden. **HD** means the selected overlay came from the full model. The client model remains available offline. Repeatable targets can show up to five separated pins in unexplored terrain. Living Tree uses Evergreen habitat as a lead. A **Tree** pin marks a sighting, while **Forest** marks an area to search.

> Upgrading an existing `map-unet-v1` checkout? Existing checkpoints with differing digests are preserved by default — back up any locally trained checkpoints first, then run `npm run map:download -- --force` to replace them in `.local/map_model/`, or download side-by-side with `npm run map:download -- --out-dir <path>` and start the server with `npm run map:serve -- --model-dir <path>`.

The 10,000-map Overworld & Caves training/evaluation dataset is also hosted publicly on [Hugging Face (`0xflicker/dst-mcp-map-dataset`, tag `map-dataset-v1`)](https://huggingface.co/datasets/0xflicker/dst-mcp-map-dataset). See [docs/MAP_UNET.md](docs/MAP_UNET.md) for verified dataset download instructions, offline generation (`npm run map:generate`), training (`npm run map:train`), evaluation (`npm run map:eval`), `dst_predict_map` / `dst_watch_pois` / `find_poi` usage, and Windows PC setup.

## Ancient Guardian Combat RL (`GRU-256`)

A recurrent `GRU-256` Actor-Critic policy (`combat_rl/ancient_guardian/gru256_v12_r11.pt`, `3.97 MiB` weights-only) trained via vectorized CTDE PPO against the clean-room 30 Hz Rust Ancient Guardian arena simulator (`sim/dst-ag-sim`, `SIM_SEMANTICS_REV = 12`) under Lag Compensation OFF latency (`150–250ms` RTT), using strictly client-visible 196-float ego-centric observations (`obs_schema_hash = 0x14506574103c945d`, `engine_fingerprint = 0x1d5214706eb6f0bc`).

Rendered directly from the HTML5 replay verifier (`sim/viewer/index.html`) on held-out `Spiders=ON` `seed 10015` (`200ms` RTT, `397.0s`, `74/150` HP remaining, `1` AG hit, `4` shadow kills, `ChestOpened`):

![Ancient Guardian Solo Win — GRU-256 RL (r11, seed 10015)](docs/media/ag-rl-r11-win.gif)

- **Held-out simulator benchmarks (`gru256_v12_r11.pt`, deterministic argmax, Day 9.74 World 7 kit):** Locked Test (`n=200`, `200ms` RTT) **`42.5%` ChestOpened / `46.0%` AG Kill** (**`47.0%` Spiders=ON Win / `50.0%` ON Kill**, `8,679` mean dmg, `Ret = +0.58`; `ScriptedBaseline` scores `0.0%`); local `80ms` RTT (`n=64`, Spiders=ON) **`46.9%` AG Kill / `100%` Phase 2 / `8,762` mean dmg**.
- **Live Steam DST status (Windows build 768736, Lag Comp OFF, `combat.lua` disarmed):** Reliably reaches live Phase 2 with pillar-baited stuns, dark-window lantern drop/pickup cycles, 2-step helmet crafting, and zero Charlie deaths (up to `594s` / `~7,863` est. dmg on `r11`, `~9,373` est. dmg on sibling `r10`; **0 live RL Ancient Guardian kills yet**).

Download from [Hugging Face (`0xflicker/dst-mcp-models`)](https://huggingface.co/0xflicker/dst-mcp-models):

```sh
hf download 0xflicker/dst-mcp-models combat_rl/ancient_guardian/gru256_v12_r11.pt --local-dir .local/hf_models
python -m sim.train.eval --agent .local/hf_models/combat_rl/ancient_guardian/gru256_v12_r11.pt --split test --max-seeds 100
```

Crafting works with the menu closed. Call `dst_recipes` with
`{"query":"transmute"}` to see Wilson's eligible conversions, or with
`{"exact":"transmute_rocks"}` to check the flint cost and availability.
Pass the recipe ID to `dst_craft` and check its action receipt for the rocks
gained. To browse the whole library, omit the query and use each returned
`next_offset` as the next request's `offset` until it is null. A lookup can
run while Wilson walks or works.

An `explore` shopping goal takes a `regions` count. Each region is a 48-by-48
area Wilson has physically visited on this shard. Wilson seeks new ground,
uses untried wormholes, and records both mouths after verified travel.
`dst_map` returns the visited regions and witnessed wormhole pairs.

For a Guardian run, explicitly gather starting twigs and flint. Two flint
pay for the pickaxe and one pays for the axe. Craft each as soon as funded,
keep a torch for night, and collect four spare twigs before leaving the
starting biome. Include both tools before science and long exploration in
the shopping list. A standing order alone can pass visible flint.

Continuous play uses the ordered `shopping_list` to plan station visits. When
two unlearned elective recipes need the same station, Wilson can gather their
combined ingredients before returning. For the first golden pickaxe and
golden axe, that means four nuggets and eight spendable twigs. The ordinary
torch reserve adds two twigs and two grass. Existing items and intermediate
ingredients count toward the bill. Standing pickup orders still apply along
the way. An urgent first tool or armor can justify an earlier visit. If an
earlier gather or hunt has run out of observed sources, Wilson can use a
witnessed route to make a fully funded pair, then resume that search.

One native action runs at a time. A delegated task owns that slot and waits for animations automatically. Use `dst_stop` to take over. Joining/selection must finish with enabled player controls; manual callers also wait for `observation.player.busy` to be false. Exploration and bounded memory use observed ground and witnessed return routes. A play session continues survival management between its tasks; standalone task completion ends management. Raw movement has no survival management.

The Mac iteration adds nearby shopping-list pickups, proactive food reserves,
native held work, and productive nights under observed stationary light.
Observations include active skills, rendered light coverage, food freshness and
estimated hunger value, visible mob state, and revealed road/terrain samples.
Wilson aims for 90% hunger when a serving fits. He eats food near spoilage
sooner and leaves room for a large perishing meal. The viewer map closes
six units before arrival. Nearby resources and threats stay observable while
it is open. For playthroughs, keep both the travel camera and viewer map on.
Each takes `{"enabled":true}` or `{"enabled":false}` at any time, including
during a walk. The camera follows Wilson around bends and on long approaches
to resources. It holds steady during combat and while a map is open.
If you press Q or E, your view takes priority for the rest of that walk.
`dst_observe` reports both settings and the client's camera heading and turn count.
The map tool retains witnessed knowledge for the same save and shard across
client and bridge restarts. Old sightings must be reacquired before acting.
Recipe dependencies drive advanced crafting and normal
hammering supplies pigskin. See the handoff for the separate unit-test and live
acceptance state.

Adapter 0.6.0 distinguishes actual fog boundaries from revealed ground. Search
choices consider current resource needs, public terrain labels, roads, and
bounded prior searches; they retain a destination through temporary detours.
Terrain labels are hints rather than hidden world-generation topology. Map
memory is bounded and stored locally in ignored `.local/bridge/navigation.json`;
it carries no authority to act on an old entity ID.

For a loaded destination within 64 units, supply its ground coordinates to
`dst_move_to`. DST routes the click around coastal inlets, rocks and cave
chasms. The gatherer can use a revealed landing beside a visible resource,
wait for arrival, then harvest it. Only observed displacement and inventory
changes count as results. Labyrinth travel also checks for spiderwebs along
the bridge edge.

Adapter 0.6.3 exposes Wilson's active nitre-to-gold skill recipe through ordinary
crafting: three nitre produce one gold nugget with no science machine. Direct
gold pickups/mining retain priority. This path produced a verified gold nugget,
followed by a science machine, backpack, shovel and log suit in the Mac run.
On 0.6.4, the same Mac Wilson reached day 8 at 150 health with Lag Compensation
off. He gathered near the pig guards without returning to their guarded site
and avoided a passive frog. His return route to the science machine was blocked.
The spear, alchemy engine, helmet and hambat remain pending.
[Mapping evidence](validation.mapping.mac.json)

Adapter 0.6.5 compares a safe route to a known station with the cost of building
a field science machine. It searches paths Wilson has walked and corridors the
client has checked on revealed land, then scouts toward the station if needed.
Automatic play can pack an explicitly temporary machine before a long trip.
Use `dst_precraft` to buffer a station and `dst_craft` to place it.
Pass `temporary: true` when placing a field science machine and
`pack_station: true` to `dst_work` on its current observed ID to dismantle it.
On the Mac, the saved day-eight Wilson chose to scout back to his old machine.
He completed his first 12-unit leg and survived to day nine with 147 health,
37 hunger and 89 sanity. The machine remained out of reach when the server
saved and stopped. The spear, alchemy engine, helmet and hambat are still open.

Adapter 0.6.6 recognizes the transformed werepig on the client, briefly
remembers mobile hazards during station scouting and can interrupt travel to
collect nearby loose meat. On 0.6.5 Wilson passed reachable meat within 0.85
units without picking it up. A separate fresh opening reached day five at 150 health across two gameplay
legs. Wilson built a science machine, backpack, shovel and log suit on day two,
returned for a spear and placed an alchemy engine on day three, and crafted a
hammer on day four. He reacquired the recorded pig house and demolished it on
day six. The house dropped two pigskin. Its resident killed Wilson before he
could collect them. The original challenge ended without a helmet or hambat.
The terminal save is archived for a native rollback retry. [Handoff](docs/HANDOFF.md)

With the isolated server ready and the authenticated client at its main menu,
arm play before spawning:

```sh
npm run call -- dst_play_start '{"until_day":8}'
```

Play joins the server, selects Wilson only in a fresh character lobby, and starts
work as soon as controls are ready. For an opening with an Alchemy Engine,
play defaults to four logs and pig house salvage. Explicit orders take priority.
Gather enough for the Science Machine, backpack, hammer, shovel, spear,
engine and helmet together. Place the machine inland near useful supplies.
Follow the helmet with pigskin, big meat, ham bat, gold tools and living logs.
`until_day` finishes only after both the equipment milestones and that
day's daylight are reached; omit it to continue survival afterward. A saved
living Wilson resumes normally. Ghosts, actual game/world changes, and manual
takeover disarm play. A temporary HTTP gap preserves an owned local encounter;
the same bridge reconciles fresh client state before resuming its objective.
A restarted bridge cannot adopt an unknown encounter.

Example goal:

```sh
npm run call -- dst_task_start '{"goal":{"type":"science_and_backpack"}}'
```

An optional task `timeout_seconds` sets an explicit deadline. Ordinary mobs do not cancel work merely by being nearby: the planner goes around them or fights an attacker/blocker, then resumes. Butterfly hunting is opportunistic; the big-meat goal hunts an observed isolated tallbird or beefalo. Preserve death and failed-attempt evidence before any authorized checkpoint reset or progression rollback. See [survival tools and controller design](docs/SURVIVAL.md) for formats, evidence, limitations, and next improvements.

The current combat iteration uses separate controlled trial worlds with axe and
log suit. See [combat trial criteria](docs/COMBAT_TRIALS.md). Client-side combat
and independent server scoring are separate; the actor never receives hidden
server state. Adapters 0.5.1 and 0.5.4 each passed five zero-hit single-spider
trials. Tallbird, beefalo, and group combat are still undergoing Mac calibration.
Adapter 0.5.5 passed three zero-hit three-spider trials. Adapter 0.5.9 passed
three mixed spider/warrior fights, five tallbirds plus an engaged opener, and
five single beefalo fights within the recorded damage limits. Two-hit tallbird
cycles are repeatable; stable nest circling and long warrior leaps still need
work. See the
[combat evidence](validation.combat.mac.json) for build-specific results and
recorded failures.

Adapter 0.5.11 restores spider first-strike initiative and quick target handoffs,
with native queued pressure and registered-impact movement cancellation.
Three ordinary groups were zero-hit wins; three mixed groups took one hit each.
Final traces verified eight- and six-hit warrior windows. Tallbird and beefalo
timing retains its previously verified path.

Run the Hallowed Nights pig-house encounter with
`npm run combat:trial -- run --storage <prepared-trial-directory> --scenario frankenpig_house --attempts 5`.
Wilson hammers an occupied house on the Mac client with Lag Compensation OFF,
then fights its Frankenswine with a spear and log suit. A passing series
requires five consecutive wins on the same build, each with at most one hit,
zero healing and verified drops from both the house and its resident.

## macOS setup and iteration

The same npm commands apply. The default game directory is the standard Steam `steamapps/common/Don't Starve Together` folder under the user's Library. `DST_GAME_DIR` selects another installation. The tested client and dedicated server are Intel `x86_64` binaries and required Rosetta on Apple Silicon.

On macOS, the installer creates normal mod directories with source-file links back to this checkout. Edit source and restart DST; copying is unnecessary. Keep the checkout in place or rerun installation after moving it. macOS App Management blocked installation from Codex in the original session; the operator successfully ran it in Terminal. Do not disable security protections to work around this.

The installer owns only `mods/dst_mcp` and one marked `ForceEnableMod("dst_mcp")` entry in `modsettings.lua`. It leaves other mods and ordinary warnings intact. Steam updates may require reinstalling the enablement entry.

## Local data and shutdown

```text
.local/
  bridge/trace.jsonl
  dst-dev/AgentDev/
    cluster.ini
    cluster_token.txt
    Master/
      server.ini
      launcher.log
      server_log.txt
      save/
```

`.local/` is ignored. Cluster setup copies nonsecret templates without overwriting existing configurations, tokens, or saves. `DST_STORAGE_ROOT` optionally changes the directory containing `dst-dev/AgentDev`; use the same value for setup and launch. Bridge traces remain under the checkout's `.local/bridge`.

Ctrl-C in the game-server terminal invokes `c_shutdown(true)` to save both player and world. Preserve the successful state before leaving an unattended survivor. Rejoining resumes Wilson; a fresh-character acceptance run requires a separate new development cluster, never deletion of an existing save without approval.

The old Mac save remains on that machine outside this repository. The PC starts its own isolated world. The handoff records the historical location if an explicit save transfer is later requested.

## Test

```sh
npm test
```

Tests cover command state, stale sessions, setup safety, Windows/macOS installation layouts, and restricted Lua startup/JSON serialization. The Lua integration test reads `scripts/json.lua` directly from the installed game's `scripts.zip` in memory; no game source is distributed. Without DST installed, that test explicitly skips. Set `DST_GAME_DIR` to ensure it runs locally. Python is not required.

CI exercises script fixtures on Windows and macOS. Those checks do not launch Steam or validate movement smoothness.

## Scope and movement issue

Wilson supports surface survival, autumn crafting and combat, and paired cave entrance and exit travel through one local Steam client. The original Mac and Windows artifacts cover movement and collection. Survival, combat, and shard travel have separate verification records.

The operator observed walking interrupted by small position jumps on the Mac. The same happened in manual play; enabling lag compensation removed the visible symptom. The preference remains **OFF**. Windows MCP walking was reported smooth with that setting off, using the same Lua implementation. Client/server prediction, frame timing, Rosetta, and other active mods have not been isolated as the Mac cause. A controlled same-route manual/MCP comparison remains outstanding. See [docs/HANDOFF.md](docs/HANDOFF.md).

## Recording gameplay on the Windows PC

Use `dst_record_start`, `dst_record_status`, and `dst_record_stop` to control recording. Stop returns `outputPath`. This PC's portable OBS instance saves game video and DST process audio to `F:/dst-videos`. The recorder runs independently of Wilson and continues across MCP connections.

The DST MCP marker at the lower-left edge shows whether the client has a recent bridge acknowledgment. If the bridge goes away, the client shows that it is waiting and retries with a bounded delay. An encounter already in native defense keeps its local owner until it clears or the player takes over. After the bridge restarts, confirm a fresh `dst_observe` and reconcile the current owner before starting another objective.

During an active recording, call `dst_capture_incident` with a short `note` describing what happened. It returns the path to an incident manifest under `.local/incidents/`, along with the OBS frame, a rendered map of witnessed terrain around Wilson, the map data, and up to 20 recent native action receipts from that session. The manifest records the estimated recording offset in milliseconds and the before/after OBS readings that bound it. Share the manifest path with the reviewing agent and add the finalized video path from `dst_record_stop` when available. Capturing leaves recording and gameplay control in place.

Set `native_map: true` while Wilson is stationary, lit, and clear of threats or active work. The client briefly shows DST's map in the HUD and returns its projection for an aligned OBS frame. The overlay shades sampled land and blocked cells, hatches mixed cells, and draws only witnessed walking edges. The manifest includes the native map's separate recording offset. If the map view is interrupted, the ordinary incident still saves with the reason.

During active recordings, the bridge automatically saves a gameplay frame when it first sees Wilson in-game and about once a minute afterward. It captures the native overlay at the next safe pause, with its own timestamp. Use `dst_snapshot_latest` or open `.local/snapshots/latest.json` to find the latest frame and map. The map can be older than the frame and the latest check-in stays available after recording stops. Set `dst_viewer_map` to false to suppress automatic map views while keeping periodic gameplay frames. Explicit incident captures stay in their separate directory.

If the recorder is closed, start the configured portable copy from the repository root:

```powershell
$bin = (Resolve-Path .local/obs-portable/bin/64bit).Path
Start-Process -FilePath (Join-Path $bin 'obs64.exe') -WorkingDirectory $bin -ArgumentList '--portable','--multi','--profile','DST','--collection','DST','--minimize-to-tray' -WindowStyle Hidden
```

The MCP bridge reads the portable installation's private WebSocket configuration from the ignored `.local` directory and connects over loopback. Both the profile and scene collection must be named `DST`.

## Record a human expedition with OBS

Use the development mod (0.28.1 or later) and keep Lag Compensation OFF. Start the bridge with `npm.cmd start` in Windows PowerShell. In a second terminal run the following before entering the world.

```powershell
npm.cmd run record
```

1. Start your own OBS recording with game capture and microphone audio. In the recorder terminal, say “sync” as you press Enter. The terminal prints the run ID and elapsed milliseconds. You can repeat this at the end to check clock drift.
2. Play normally. Check for **LIVE** and rising frame and sample counts once in the world. Waiting for frames is expected in menus and during loading. Leave both terminals running through cave travel. The recorder neither starts a world nor issues gameplay commands.
3. Optionally type a short label and press Enter in the recorder terminal to mark a decision. Spoken commentary alone is fine. Useful examples include why you passed up a resource, chose an entrance, or decided to commit.
4. Type `stop` and press Enter in the recorder terminal while the game and bridge are running. Wait for the frame count, then stop OBS. Name the video after the printed run ID. Use a new recording for each world.

Human expeditions block combat toggles while keeping the map available. The terminal reports measured Hz, missing sequence numbers, possible rollbacks and the map backend. Missing counts can decrease when a late batch arrives. The client attempts a final flush during travel. Abrupt disconnects can still lose frames.

Keep both JSONL files in ignored `.local/human-demos/` and keep the video private. OBS runs independently. Recording continues across client sessions until stopped. If the terminal closes unexpectedly, stop recording with `node scripts/call.mjs dst_demo_record '{"active":false}'` in PowerShell 7. Check `http://127.0.0.1:8766/demo/status` for errors. A bridge restart ends the recording.

- `<run_id>.jsonl` contains player and Guardian state, nearby actors and native inputs with inventory slot details at a requested 20 Hz. Actual cadence depends on client scheduling. Generic RPC arguments are omitted for expeditions.
- `<run_id>.timeline.jsonl` contains lifecycle and shard transitions, inventory snapshots on change, newly sampled or changed terrain, map selections and predictions, markers, possible same-shard clock rewinds, and roughly two nearby-world samples per second. These include vitals, skills, nearby targets, structures, mobs and fog frontiers. The terrain samples represent what the adapter surveyed. They do not include the entire world map.
- Join streams by run ID, client session and frame sequence. Use the client clocks for frame timing. The bridge stamps high-rate batches on arrival. Timeline markers use bridge time relative to arming. Align the spoken cue in OBS with its marker. Session changes can reset the frame sequence. Check for gaps across loads, since the last in-flight batch may be lost.

## Guardian rush and local replay

For quicker feedback on movement and combat, the optional Python runner
executes the existing fixtures in native Lua 5.3. With Python 3.12 in a
local virtual environment, run the following from the project root.

```sh
python -m pip install lupa==2.9
python scripts/lua-trials.py ruins-combat
python scripts/lua-trials.py all
```

The runner reads installed definitions into memory and checks the Lua
assertions and emitted JSON. Packet counts include the initial sandbox.
Use `npm test` for the full suite including JavaScript assertions. These
fixtures cannot establish live movement speed or survival in a new world.

Use [the expedition guide](docs/ANCIENT-GUARDIAN-EXPEDITION.md) for the owned
paired world, recording and pre-fight save. [The opening](config/guardian-opening.json)
reproduces the effective `dst_play_start` settings from World 7 retry 1.
It reserves four logs for Science, uses pig houses for boards and puts the
helmet before hunting. Later goals include a ham bat, gold tools, three
living logs and 165 packed hunger. It does not enter the caves.
Check healing, light, replacement supplies and the route before descending.
With the game installed, record the binary, Lua, MCP and bridge fingerprints
before each trial. Compare the bridge hash with `dst_observe.runtime_build.sha256`.

```sh
node scripts/research-build.mjs
node scripts/behavior-runner.mjs --from 2026-12-02T14:33:26Z --to 2026-12-02T14:40:24Z --tier historical --report .local/attempt.json --replay .local/frames.json
node scripts/decision-replay.mjs --from 2026-12-02T06:41:00Z --to 2026-12-02T06:43:00Z --passes 10
```

Replace the UTC bounds with one attempt, starting before joining. The end
is exclusive. The report and replay require unused filenames. The runner
reads the ignored bridge trace by byte range and reports action outcomes,
resource changes, milestone observations and per-day results. Action success
excludes stops and counts cancellations against the total. Resolved success
excludes cancellations too. Inventory changes include equipment transfers.
Inspect the receipts before inferring consumption. Check the separate launcher
receipt for a paired save and verify the kit on the sighting frame.
The stock report includes both `packed_hunger`, which prices meals against
current sanity, and `neutral_hunger`, the subset with no sanity cost after
retaining healing items, emergency glow berries and replacement bat meat.

Open [replay.html](scripts/replay.html) locally in a browser. Drop in the OBS
video, exported frames and either `expedition-observations.jsonl` or a periodic
`incident.json` from that recording. An incident estimates the origin within
its capture window. Without a clock file, enter the recording's UTC start.
Use **Jump to a milestone** for the first observed kit, cave, web and
Guardian events on each leg. On a resumed recording, the first observed
item may have been acquired earlier. **Risks** includes damage, low
resources, defense, Guardian targeting and the first recorded hostile
attack cue. The first cue includes a windup in an active encounter even
if the attack tag is absent. It does not establish a hit.
Use **Route** to find travel orders, maze searches, directed lanes and
stop requests with matching receipts. Use **Crafts and salvage** to check
house drops, verified pickups and crafting receipts. The opening buttons
below the graph jump to the machine, each rope and the helmet.
The approach strip below the health graph
links the first connected approach to those orders and the final sight
of the Guardian. The Guardian can still be pursuing Wilson after a
successful stop receipt. **Lift shadows**
or the L key makes the cave footage brighter in the viewer. The recording
is unchanged. Step through observations with the arrow keys.
Shift and an arrow skip five seconds. Speed
ranges from 0.25× to 10×. Files stay on the machine.

The [offline video editor](scripts/reel/README.md) finds combat highlights
in the bridge trace and renders chaptered OBS cuts with movement trails,
combat cues, inventory gains and split-screen comparisons. Store the edits,
sources and rendered footage locally.

Decision replay tries alternative goals at the first client frame of each
clear pause longer than five seconds. It times independent planner calls.
Repeated passes add no new evidence, and proposals do not advance DST.
See [the research contract](GAME_ONTOLOGY.md) and [trial notes](NOTES.md).

For a Labyrinth junction, capture both responses on the same cave shard.

```powershell
node scripts/call.mjs dst_observe | Set-Content .local/view.json
node scripts/call.mjs dst_map | Set-Content .local/cave-map.json
node scripts/maze.mjs .local/view.json .local/cave-map.json
```

The read-only report traces revealed brick corridors from Wilson and
sets aside boxed branches. Check `unseen` sides and `verify_gap` steps in
the game. At irregular connectors the report switches to four-unit tiles.
The bearings cannot establish a clear path through webs. Inspect the local
light, terrain and threats before moving.

On a lit, clear brick lane, preview the next step with `dst_plan`, then pass
the same goal to `dst_task_start`. To let Wilson scout from the first web,
omit both coordinates.

```json
{"goal":{"type":"labyrinth"},"mob_policy":{"prefabs":{"minotaur":"safe"}}}
```

After each landing Wilson checks for connected passages with unexplored
sides. He can return along a walked corridor to reach an open branch, and
ignores dead ends even if he has never walked to the far wall. Gravestones
and a current medallion marker can influence direction. Neither establishes
arrival. If the local map runs out of usable branches, inspect the earlier
forks and the four-unit tiles around mixed rooms.

To request a specific brick lane, supply both coordinates. The following
example selects the lane centered on (12, 4).

```json
{"goal":{"type":"labyrinth","x":12,"z":4},"mob_policy":{"prefabs":{"minotaur":"safe"}}}
```

The task plans short web-checked clicks and directional passes along the
edge. It checks the actual landing before each step. Inspect the next
junction after success or a refusal. A living Guardian on the connected
approach interrupts the task. Run the paired server with `--guardian-arrival`
to stop and save both shards at that point.
