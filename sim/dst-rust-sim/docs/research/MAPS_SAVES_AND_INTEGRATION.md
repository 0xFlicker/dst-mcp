# DST Maps, Saves, RL Integration, Replay Format & HTML5 Viewer Specification

**Owner:** `world-save-researcher`  
**Target Repository:** `dst-rust-sim`  
**Date:** 2026-12-29  
**Aligned Crates:** `dst-world`, `dst-rl`, `dst-replay`, `dst-viewer` (per workspace architecture in board `#6`)

---

## 0. Provenance, Evidence Discipline & Scope

Every factual statement below is tagged with its verification provenance per `AGENTS.md`:

- **`[Live]`** — Empirically measured on live headless macOS DST dedicated server build **`768999`** (`APP_BUILD_DATE = "731"`, `APP_BUILD_TIME = "18:02:47"`, `x86_64` nullrenderer; see [`LIVE_DST_MEASUREMENTS.md`](./LIVE_DST_MEASUREMENTS.md) and board `#17`).
- **`[Lua]`** — Verified by reading locally installed DST build **`768999`** `scripts.zip` (`57,967,512` bytes, `4,133` entries; 0 size/CRC diffs between Steam install and sibling `<dst-mcp>/.local/scripts.zip`).
- **`[Binary]`** — Verified from string/symbol metadata in locally installed macOS `dontstarve_dedicated_server_nullrenderer` (`6,737,968` bytes) or binary header inspection of locally installed Steam `data/` KTEX/XML files.
- **`[Dataset]`** — Verified by inspecting locally generated artifacts in read-only sibling `<dst-mcp>/.local/{map_dataset,combat_arenas,guardian-fight-01,human-demos}`.
- **`[Sibling]`** — Verified by read-only inspection of sibling `dst-mcp` client mod Lua runtimes, `sim/dst-combat-sim`, `sim/dst-ag-sim`, `map_model/`, and HTML5 viewers.
- **`[Design]`** — Architecture, Rust data structures, binary layouts, and HTTP/Canvas contracts proposed for `dst-rust-sim`.

**Data Boundary Compliance:** Zero Klei source code, textures, saves, worldgen outputs, private host paths, credentials, or raw recordings are included in this document or tracked in Git. All formats are documented in original prose and sanitized schemas.

---

## 1. Real DST Maps, Saves & Arena Import (`dst-world`)

`dst-world` must support **four** world input sources behind one unified `WorldSource` loader so the exact same Rust+Lua simulation engine can run full survival worlds, MapUNet exploration trials, Combat RL arenas, and Ancient Guardian fights:

1. **Real DST Dedicated Server Saves** — Overworld (`Master/`, `prefab = "forest"`) first, then Caves (`Caves/`, `prefab = "cave"`), plus per-user shard saves (`SerializeUserSession`).
2. **Pre-generated MapUNet `.npz` Worlds** — 1:1 native tile grids from `<dst-mcp>/.local/map_dataset/` (`TAXONOMY_HASH = "3ad1b680272899b5"`).
3. **`DSTCA001` Binary Combat Arena Banks** — 4,552 real/procedural `64x64u` arenas from `<dst-mcp>/.local/combat_arenas/{train,val,test}.bin`.
4. **Synthetic Arena JSON Specs** — Minimal deterministic arenas for differential physics/animation/combat/AG validation.

### 1.1 DST Cluster Save Directory Layout & Envelope Encoding

On a real DST dedicated server shard (`Master/` or `Caves/`), persistent state is organized as `[Lua: shardindex.lua, saveindex.lua, mainfunctions.lua; Live: #17 §8.1]`:

```text
<cluster_dir>/
  cluster.ini
  Master/                       # Overworld shard (worldprefab = "forest")
    server.ini
    leveldataoverride.lua
    save/
      boot_modindex             # ~15 B
      modindex                  # KLEI     1D + base64 + 16B Klei zlib hdr + zlib (or plain Lua)
      profile                   # ~319 B
      shardindex                # Shard metadata & current session_identifier (~1.9 KB)
      shardindex_time           # Monotonic save timestamp marker (~58 B)
      server_temp/server_save   # Stripped server temp map (~281 KB)
      session/
        <session_id>/           # 16-hex-char session identifier from meta.session_identifier
          0000000001            # Snapshot N: world Lua table (~3.85 MB Overworld / ~3.08 MB Caves)
          0000000001.meta       # DataDumper({clock=..., seasons=...}) (~505 B)
          0000000002            # Latest snapshot (default worldgen output is 0000000002)
          0000000002.meta
          <encoded_userid>/     # Per-player shard session (11-char encoded user ID)
            0000000001          # 3B RakNet header + Lua player record + appended MapExplorer tail
            0000000001.meta     # DataDumper({character="wilson"}) (~28 B)
  Caves/                        # Secondary shard (worldprefab = "cave"), identical save/ tree
```

#### Compression, `ENCODE_SAVES`, & 16-Byte Klei Zlib Envelope `[Lua, Binary, Live: #17 §8.2]`

- `TheSim:SetPersistentString(name, data, encode)` wraps encoded persistent files (`modindex`, etc.) with an 11-byte `"KLEI%6d%c"` prefix (e.g. `KLEI     1D`) followed by base64 of a **16-byte Klei zlib header** + raw zlib stream (`0x78 0x9C` or `0x78 0xDA`):
  - **16-byte Klei zlib header (little-endian):** `ver: u32 = 1`, `hdr_sz: u32 = 16`, `raw_len: u32`, `comp_len: u32` (`01000000 10000000 <raw:u32> <comp:u32>`).
  - The exact same 16-byte Klei zlib header + zlib stream is also used inside `map.persistdata.<comp>.str` (for `oceanicemanager`, `undertile`, `dockmanager`, `farming_manager`, `vinebridgemanager`) and inside the `MapExplorer` player-save binary tail `[Live: #17 §8.2–8.3]`.
- World snapshot session files (`save/session/<SID>/000000000N`) are written as plain UTF-8 Lua (`local savedata = {} ...`) on live build `768999` (`~3.85 MB` Overworld, `~3.08 MB` Caves) `[Live: #17 §8.1]`.
- **Loader rule `[Design]`:** `dst-world::envelope` implements two small helpers:
  1. `decode_klei_zlib(raw)` — validates `ver == 1 && hdr_sz == 16`, checks `comp_len`, inflates the zlib stream (`flate2`/`miniz_oxide`), and asserts decompressed length `== raw_len`.
  2. `decode_persistent_file(bytes)` — if prefixed with `b"KLEI"`, strips the 11-byte `KLEI%6d%c` prefix, base64-decodes, and runs `decode_klei_zlib`; otherwise returns raw bytes (note: pass `&[u8]` to Lua without assuming valid UTF-8, matching `#12`'s Latin-1 rule).

#### Chunked `tablefunctions` World Snapshot Wrapper `[Lua, Binary, Sibling]`

Because a populated DST world can exceed Lua 5.1's per-function constant (`2^18`) and local (`200`) limits, `TheNet:SerializeWorldSession` splits `SaveGame`'s `data` table into per-key and per-prefab closure definitions `[Lua: mainfunctions.lua L1240-1303; Binary: "tablefunctions["; Sibling: map_model/parse_save.py]`:

```lua
local savedata = {}
local tablefunctions = {}
tablefunctions["map_fn"] = function() return { ... } end
savedata["map"] = tablefunctions["map_fn"]()
tablefunctions["ents_evergreen_fn"] = function() return { {x=..., z=..., data=...}, ... } end
savedata["ents"] = {}
savedata["ents"]["evergreen"] = tablefunctions["ents_evergreen_fn"]()
-- ... world_network, shard_network, meta, mods, snapshot, super ...
return savedata
```

**Important for `dst-world` `[Design]`:** A real DST save file is valid Lua 5.1 code (`DataDumper` output with optional `tablefunctions` chunking and `s(...)` cycle-fixup assignments when `fastmode == false`, or compact `{...}` tables when `fastmode == true`). Two loading paths are complementary:
1. **Full-Fidelity Lua Sandbox Path (default for `dst-sim`):** Execute the decoded save file in a sandboxed Lua 5.1 chunk (`RunInSandboxSafe` semantics — empty env, zero globals/IO/OS) inside `dst-lua` to materialize the exact `savedata` Lua table without losing arbitrary mod/component `persistdata` fields.
2. **Fast Native Rust Scanner (for indexing, preview, and replay terrain extraction):** Parse `map_fn`, `meta_fn`, `world_network_fn`, and targeted `ents_<prefab>_fn` blocks directly in Rust without spinning up a full Lua VM (mirroring `map_model/parse_save.py`, which parses a full 425x425 save in milliseconds).

---

### 1.2 World Snapshot Schema & Exact Binary Grid Encodings

`SaveGame` (`scripts/mainfunctions.lua L1098-1304`) produces the following top-level table, loaded by `DoInitGame` and `PopulateWorld` (`scripts/gamelogic.lua L431-1020`) `[Lua]`:

| Top-Level Key | Required | Producer | Purpose |
|---|---|---|---|
| `map` | Yes | `TheWorld`, `TheWorld.Map`, `Roads` | Tile grids, nav/nodeid maps, road splines, Voronoi topology, world component persistdata |
| `ents` | Yes | `Ents` (`persists == true`, `Transform ~= nil`, `GetParent() == nil`) | Map `prefab -> Array<EntitySaveRecord>` |
| `world_network` | Yes (runtime) | `TheWorld.net` (`forest_network` or `cave_network`) | `persistdata`: `clock`, `seasons`, `worldtemperature`, weather/nightmareclock |
| `shard_network` | Optional | `TheWorld.shard` | `persistdata`: cross-shard clock/season/sinkhole/boss sync |
| `snapshot` | Autosave only | `AllPlayers` when `not isshutdown` | `{ players = { "<userid>", ... } }` triggering `RestoreSnapshotUserSession` |
| `meta` | Yes | `TheWorld.meta` | `build_version`, `seed`, `level_id`, `session_identifier`, `generated_on_saveversion`, `saveversion` |
| `mods` | Yes | `ModManager:GetModRecords()` | Active mod metadata records |
| `super` | Optional | `WasSuUsed()` | Boolean console-cheat marker |

#### A. Coordinate System & Tile Grid Math `[Lua, Sibling]`

Verified across `scripts/constants.lua`, `scripts/map/forest_map.lua L903-904, L1040-1041`, `map_model/taxonomy.py`, and `mod/scripts/dst_mcp/map_unet_client.lua`:

- **`TILE_SCALE = 4.0`** world units per tile (`Map:GetSize()` returns `(W, H)` in tiles; typical default survival worlds are `425x425` up to `~477x477`, occasionally `454x454` or `512x512`).
- **Tile Center to World `(x, z)`:**
  $$\text{cx}(t_x) = \left(t_x - \frac{W}{2}\right) \times 4.0, \qquad \text{cz}(t_y) = \left(t_y - \frac{H}{2}\right) \times 4.0$$
- **World `(x, z)` to Tile `(tx, ty)` (`GetTileXYAtPoint` / `GetTileCoordsAtPoint`):**
  $$t_x = \left\lfloor \frac{x}{4.0} + 0.5 + \frac{W}{2} \right\rfloor, \qquad t_y = \left\lfloor \frac{z}{4.0} + 0.5 + \frac{H}{2} \right\rfloor$$
- **Grid Parity Detection:** For odd `W` (e.g. `425`), tile centers fall on `±2, ±6, ±10, ...` (`|round(cx)| % 4 == 2`); for even `W` (e.g. `454`, `512`), tile centers fall on `0, ±4, ±8, ...` (`|round(cx)| % 4 == 0`). Both formulas above handle odd and even grids uniformly.
- **Boundary Tile Physics & Coastline Overhang `[Lua: prefabs/world.lua L368-385; Live: #17 §5.5]`:** `CreateTilePhysics()` registers two collision edge sets via `Map:AddTileCollisionSet` with `0.25` tile offset (`0.25 * 4.0 = 1.0 u`):
  1. `COLLISION.LAND_OCEAN_LIMITS` between `LandTiles` (`false`) and `LandTiles` (`true`), edge inset `0.25`, height `64`.
  2. `COLLISION.GROUND` (when `CanFlyingCrossBarriers()`) or `COLLISION.LAND_OCEAN_LIMITS` between `ImpassableTiles` (`true`) and `ImpassableTiles` (`false`), edge inset `0.25`, height `128`.
  - **Live verified coastline math (`#17` §5.5):** Across a land (`cx = 72`) to ocean (`cx = 76`) edge at `x = 74.0`, `IsVisualGroundAtPoint` and `IsPassableAtPoint` extend exact **`+1.0 u`** into the adjacent ocean/void tile (`x ∈ [74.0, 75.0]`), and a walking character (`r = 0.5`) stops at exact **`edge + 1.0 - r = 74.500 u`**.
- **Pathfinder Wall Grid Resolution `[Live: #17 §5.5]`:** Confirmed **`1.0 u` per cell** (`4 × 4` pathfinder cells per `4 × 4` terrain tile; e.g. on `426 × 426`, `(0,0) -> (854, 854)`, `(1,0) -> (855, 854)`, `(4,0) -> (858, 854)`).

#### B. Encoded Binary Map Buffers (`map.tiles`, `map.tiledata`, `map.nav`, `map.nodeidtilemap`) `[Lua, Binary, Live: #17 §8.2]`

All four map buffers are base64-encoded binary blobs stored inside `savedata.map`. Live inspection on generated Overworld (`426 × 426`) and Caves (`425 × 425`) saves proved that **all four buffers share the exact same 9-byte `VRSN` header + `W * H` × `u16 LE` body** (`9 + 2 * W * H` decoded bytes):

```text
Offset  Size      Field
0..5    5 bytes   Magic: b"VRSN\x00"  (56 52 53 4E 00)
5..9    4 bytes   version: u32 LE = 1 (01 00 00 00)
9..     2*W*H     data: [u16 LE; H * W] row-major (index = ty * W + tx)
```

| Field | Overworld (`426×426`) | Caves (`425×425`) | Verified Header & Leading Payload (Hex) | Semantics & Sentinel Values |
|---|---|---|---|---|
| `map.tiles` | `362,961 B` | `361,259 B` | `5652534e 00 01000000 0100 0100 ...` | `WORLD_TILES` IDs (`1 = IMPASSABLE`); legacy saves without `tiledata` use `SetFromStringLegacy` |
| `map.tiledata` | `362,961 B` | `361,259 B` | `5652534e 00 01000000 ff88 ff8f ...` | Per-tile variation/noise/metadata `u16` (`SetMapDataFromString`) |
| `map.nav` | `362,961 B` | `361,259 B` | `5652534e 00 01000000 ff7f ff7f ...` | Tile navigation connectivity (`SetNavSize` + `SetNavFromString`; `0x7FFF` = unnavigable) |
| `map.nodeidtilemap` | `362,961 B` | `361,259 B` | `5652534e 00 01000000 0000 0000 ...` | 1-based `topology.nodes` index (`SetNodeIdTileMapFromString`; `0` = no topology node) |

Additional verified load rules:
- **Dynamic Tile Remapping (`map.world_tile_map` + `TileManager`) `[Lua: gamelogic.lua L490-509, tilemanager.lua, tiledefs.lua]`:**
  - `GetWorldTileMap()` maps uppercase tile names (e.g. `"GRASS"`, `"MONKEY_DOCK"`, `"OCEAN_COASTAL"`) to numeric `u16` IDs.
  - `TileManager` defines four dynamic ranges beyond legacy `GROUND` static IDs (`0..255`):
    - Legacy static IDs (`GROUND.*`): `1..47` land, `120..128` noise/underground, `151..163` legacy walls, `200` `FAKE_GROUND`, `201..247` ocean, `65535` `INVALID`.
    - Dynamic `LAND`: `256..8448` (`COTL_BRICK`, `MONKEY_GROUND`, `MONKEY_DOCK`, `OCEAN_ICE`, `VENT`, `VAULT`, `ROPE_BRIDGE`, `RIFT_MOON`, etc.); `NOISE`: `8449..10497`; `OCEAN`: `10498..14594`; `IMPASSABLE`: `14595..18691`. There are **77** vanilla `TileManager.AddTile` registrations.
  - On load, `gamelogic.lua` builds `tile_id_conversion_map[old_id] = new_id` from `savedata.map.world_tile_map` and calls `Map:DoDynamicTileConversion(conversion_map)`. **`dst-world` MUST run this pass** so saves across DST updates or mods never misclassify tiles.
- **`LOOP_BLANK_SUB` Topology Strip & `RepopulateNodeIdTileMap` `[Lua: gamelogic.lua L848-862, L935-941]`:** Whenever `DoInitGame` removes any `"LOOP_BLANK_SUB"` entry from `map.topology`, DST calls `Map:RepopulateNodeIdTileMap(i, node.x, node.y, node.poly)` for every surviving `i = 1..#nodes`, rasterizing polygons onto the `u16` node-ID grid. `dst-world` must implement this identically.
- **`map.nav` omission tolerance `[Lua: gamelogic.lua L536]`:** If `map.nav` is omitted (e.g. `.npz` or synthetic worlds), `dst-world` reconstructs tile island IDs directly from `tiles` + `TileGroups` passability.

#### C. Roads (`map.roads` & `RoadManager`) `[Lua: gamelogic.lua L864-912, forest_map.lua L1029-1062]`

- `savedata.map.roads` is a 1-indexed array of road polylines:
  `{ weight, {x1, z1}, {x2, z2}, ..., {xk, zk} }`
  where control point coordinates are in world `(x, z)` space (rounded to `0.1u` during worldgen).
- `weight == 3` denotes a **cobblestone road** (`ROAD_PARAMETERS.MIN_WIDTH .. MAX_WIDTH` with jitter and `is_cobblestone = true`); other weights (`1`, `2`) denote **dirt trails** (`width = 0`, edge width `4 * EDGE_WIDTH`, `false`).
- On load, DST calls `RoadManager:BeginRoad()`, `AddControlPoint(x, z)`, `GenerateVB(...)`, and finally `RoadManager:GenerateQuadTree()`.
- Runtime query `RoadManager:IsOnRoad(x, 0, z)` (used by `locomotor` for the `+30%` road movement speed multiplier and by `combat_host.lua` / `MapUNet`) tests whether `(x, z)` lies inside any generated road ribbon quadtree.
- **`dst-world` implementation `[Design]`:** Subdivide each polyline with Catmull-Rom / cubic interpolation (`NUM_SUBDIVISIONS_PER_SEGMENT`) into ribbon segments of width matching `ROAD_PARAMETERS`, index segments in a 2D spatial grid / quadtree, AND mark `WORLD_TILES.ROAD` (`id == 2`) tiles as road for fast $O(1)$ `IsOnRoad(x, 0, z)`.

#### D. Topology (`map.topology`) `[Lua: gamelogic.lua L542-577, L824-862, components/areaaware.lua]`

| Field | Type | Description |
|---|---|---|
| `ids` | `Vec<String>` | 1-indexed node names in `"TaskName:RoomIdx:RoomName"` (or `"START"`) format; prefix before `:` identifies task/biome. |
| `nodes` | `Vec<TopologyNode>` | `{ x, y, poly: [[wx, wz], ...], cent: [cx, cz], c: colour_idx, area: f32, type: NODE_TYPE, tags: [String] }` |
| `edges` | `Vec<TopologyEdge>` | `{ n1: u32, n2: u32, c: colour_idx }` |
| `colours` | `Vec<RGBA>` | Debug graph colors (unused headless). |
| `level_type` | `String` | e.g. `"SURVIVAL"`, `"CAVE"`. |
| `overrides` | `Map<String, String>` | Worldgen & world settings overrides (applied via `WorldSettings_Overrides.Post`). |

Node `tags` drive critical gameplay mechanics `[Lua: components/map.lua, components/areaaware.lua]`: e.g. `"Mist"`, `"lunacyarea"` (Enlightenment/Lunacy swap), `"Nightmare"` / `"Atrium"` (Ruins nightmare cycle & ancient fuelweaver), `"Canopy"`, `"RoadPoison"`, `"nocavein"`, `"acidrain"`. `dst-world` exposes `GetNodeIdAtPoint`, `FindNodeAtPoint`, `FindVisualNodeAtPoint`, `NodeAtPointHasTag`, and `GetTopologyIDAtPoint`.

#### E. World Persistdata (`map.persistdata`), `GroundCreep`, `world_network` & `shard_network`

- **`map.persistdata`** (`TheWorld:GetPersistData()`): saves world-level components (`world.lua`, `forest.lua`, `cave.lua`), including:
  - **`groundcreep`**: `GroundCreep:GetAsString()` -> restored via `GroundCreep:SetFromString(data)` `[Lua: components/groundcreep.lua; Binary: "GroundCreep::DecodeString: refused %u byte payload, expected %u"; Live: #17 §8.2]`. **Verified exact binary layout:** base64 of raw **`2 * W * H` bytes with NO `VRSN` header** (`362,952 B` for `426×426`, `361,250 B` for `425×425`; `u16` per tile encoding creep coverage). `OnCreep(x, 0, z)` slows non-spiderwalkers to `0.6x` and triggers spider den emergence.
  - **`undertile`**, **`farming_manager`**, **`dockmanager`**, **`vinebridgemanager`**, **`oceanicemanager`**: Persist compact binary `.str` blobs wrapped in the **16-byte Klei zlib header** (`ver=1, hdr_sz=16, raw_len, comp_len`) + zlib stream of `return {...}` Lua data `[Live: #17 §8.2]`.
  - **`playerspawner`**: `{ _players_spawned = { [userid] = true } }`.
  - **`worldsettings`**, **`timer`**, **`worldsettingstimer`**, **`klaussackloot`**, **`nightlightmanager`**.
  - **Overworld (`forest.lua`) spawners/managers (selected):** `hounded`, `birdspawner`, `butterflyspawner`, `deerclopsspawner`, `beargerspawner`, `moosespawner`, `klaussackspawner`, `shadowcreaturespawner`, `wildfires`, `forestresourcespawner`, `regrowthmanager`, `sandstorms`, `worldmeteorshower`, `moonstormmanager`, `riftspawner`.
  - **Caves (`cave.lua`) spawners/managers (selected):** `caveins`, `toadstoolspawner`, `grottowarmanager`, `acidbatwavemanager`, `shadowcreaturespawner`, `shadowparasitemanager`, `daywalkerspawner`, `hounded` (depth worms), `ropebridgemanager`, `archivemanager`, `miasmamanager`, `ruinsshadelingspawner`.
- **`world_network.persistdata`** (`TheWorld.net:GetPersistData()`) `[Lua: prefabs/world_network.lua, forest_network.lua, cave_network.lua]`:
  - Shared: `clock` (`segs`, `cycles`, `phase`, `mooomphasecycle`, `totaltimeinphase`, `remainingtimeinphase`), `seasons` (`mode`, `premode`, `israndom`, `segs`, `season`, `totaldaysinseason`, `elapseddaysinseason`, `remainingdaysinseason`, `lengths`), `worldtemperature`, `autosaver`, `worldreset`, `worldvoter`.
  - Overworld (`forest_network`): `weather`, `moonstorms`, `sharkboimanagerhelper`, `wagpunk_floor_helper`.
  - Caves (`cave_network`): `caveweather`, `quaker`, `nightmareclock` (`phase`: `calm`/`warn`/`wild`/`dawn`, `remainingtimeinphase`, `totaltimeinphase`), `fumarolelocaltemperature`.
- **`shard_network.persistdata`** (optional): `shard_clock`, `shard_seasons`, `shard_sinkholes`, `shard_players`, `shard_daywalkerspawner`, etc.

#### F. Entities (`ents`) & Exact 7-Step Restore Sequence `[Lua: mainfunctions.lua L450-510, L1117-1217; gamelogic.lua L613-645]`

Each entry under `savedata.ents[prefab]` is an `EntitySaveRecord`:
```text
{
  x, y, z,                -- world coordinates (omitted if 0 or platform-relative)
  puid?, rx?, ry?, rz?,   -- optional walkableplatform UID + local-space offset (resolved via platform.entity:LocalToWorldSpace)
  id?,                    -- original GUID, ONLY emitted when referenced by another entity's `refs` list!
  age?,                   -- entity age in seconds
  data?,                  -- component persistdata map { [comp_name] = comp:OnSave(), ... } + prefab OnSave fields
  scenario?,              -- scenariorunner script name (e.g. chest traps, setpieces)
  skinname?, skin_id?, alt_skin_ids?,
}
```

**Exact Load Order (must be preserved by `dst-world` + `dst-lua` to avoid broken cross-entity links):**
1. **`Map` setup & retrofitting:** `SetSize` -> `SetFromString` (+ `SetMapDataFromString`) -> `DoDynamicTileConversion` -> `SetNodeIdTileMapFromString` -> `retrofit_savedata.DoRetrofitting` -> `AddWorldEntities` -> `CreateTilePhysics` -> `Map:Finalize()` -> `SetNavSize` / `SetNavFromString`.
2. **World & Network persistdata:** `world:SetPersistData(savedata.map.persistdata)` -> spawn `<prefab>_network` & `shard_network` -> `world.net:SetPersistData(...)` & `world.shard:SetPersistData(...)` -> apply `WorldSettings_Overrides.Post`.
3. **Entity instantiation (`SpawnSaveRecord`):** For every `(prefab, list)` in `savedata.ents`, resolve position (`ResolveSaveRecordPosition`), `SpawnPrefab(prefab)`, record `newents[saved.id] = { entity = inst, data = saved.data }` if `saved.id ~= nil`, then call `inst:SetPersistData(saved.data, newents)` which runs `inst.OnPreLoad`, each component's `OnLoad(comp_data, newents)`, and `inst.OnLoad`.
4. **Platform update:** `walkableplatformmanager:PostUpdate(0)` so boat/platform transforms are valid.
5. **Cross-reference pass (`LoadPostPass`):** For every entry in `newents`, call `v.entity:LoadPostPass(newents, v.data)` (reconnects `childspawner.childrenoutside`, `spawner.childid`, `herdmember`, `follower`, `teleporter`, etc.), then `world:LoadPostPass(newents, savedata.map.persistdata)` (which places static layouts).
6. **Scenarios & Topology:** Run `ent.components.scenariorunner:Run()`, call `ReconstructTopology(world.topology)`, and if `LOOP_BLANK_SUB` was stripped, call `Map:RepopulateNodeIdTileMap`.
7. **PostInit & Snapshot Players:** Call `TheWorld:PostInit()` (`net:PostInit()`, `LongUpdate(0)`, component `OnPostInit`), then if `savedata.snapshot.players` is non-empty, call `RestoreSnapshotUserSession` for each active player, despawn/re-serialize them cleanly into user session files, and invoke `TheNet:DoneLoadingMap()`.

---

### 1.3 Player Shard Save & `MapExplorer` Fog-of-War

Per-player state is persisted separately in `save/session/<session_id>/<encoded_userid>/000000000N` via `SerializeUserSession(player)` and restored on login by `ParseUserSessionData` + `ResumeExistingUserSession` (or `RestoreSnapshotUserSession` on crash-autosave recovery) `[Lua: mainfunctions.lua L2108-2182, prefabs/player_common.lua L1213-1325; Live: #17 §8.3]`.

#### Exact Binary Wire Format of Player Shard Save Files `[Live: #17 §8.3]`

Unlike world snapshots (which are plain UTF-8 Lua), a real `SerializeUserSession` player file is a **3-part binary container**:

1. **3-byte RakNet BitStream prefix:**
   - Byte `0`: `0x03` (`u8` format version `= 3`).
   - Bytes `1..2`: `1-bit is_compressed` (MSB of byte 1, `0` for uncompressed Lua) + `15-bit lua_len` bit-packed across bytes 1 and 2:
     `low_byte = ((b1 << 1) | (b2 >> 7)) & 0xFF`, `high_byte = b2 & 0x7F`, `lua_len = (high_byte << 8) | low_byte` (verified on `lua_len = 650 -> 0x45, 0x02` and `lua_len = 713 -> 0x64, 0x82`).
2. **Lua player record (`lua_len` bytes, plain UTF-8):** `return { x=..., z=..., age=..., prefab="wilson", data={...} }`.
3. **Appended `MapExplorer` binary tail:**
   - **No revealed tiles:** single trailing byte `0x01`.
   - **With revealed tiles (`MapExplorer:RecordAllMaps()`):**
     - `01 00` (`2 B` header / record count)
     - `sid_len: u8` (`0x10 = 16`) + ASCII `<session_id>` (`16 B`)
     - `payload_len: u32 BE` (exact raw byte length of `MapExplorer:RecordMap()`)
     - 16-byte Klei zlib header `(ver=1, hdr_sz=16, raw_len, comp_len)` + `zlib` stream (`0x78 0x9C`) decompressing to an RLE/chunked explored-tile grid (`03 02 ff 00 ...`).

| Section (`playerdata`) | Key Fields Saved / Restored |
|---|---|
| Top-level | `prefab` (`"wilson"`), `x`, `y`, `z`, `puid`/`rx`/`ry`/`rz`, `age`, `data` |
| `data` (prefab-level) | `is_ghost`, `death_pos{x,y,z}`, `death_shardid`, `migration` (`{worldid, portalid, sessionid, dest_x/y/z}`), `wormlight` (recursive save record), `sleepinghandsitem`, `sleepingactiveitem` |
| `data.health` | `health`, `penalty` (`> 0`), `maxhealth` (optional) |
| `data.hunger` | `hunger` (omitted when full) |
| `data.sanity` | `current`, `sane` (bool), `mode` (`0` sanity / `1` lunacy) |
| `data.inventory` | `items[slot]` (recursive `GetSaveRecord()` per slot 1..15), `equip[eslot]` (`"hands"`, `"head"`, `"body"` — including recursive backpack container contents!), `activeitem` |
| `data.builder` | `recipes` (known prototype list), `buffered_builds` (map), `hungrytime`, `hungrypt`, `tempbonuses`, `temptechbonus_count` |
| `data.temperature` | `current`, `bellytemperaturedelta`, `bellytime` |
| `data.moisture`, `eater`, `timer`, `age`, `beard`, `skinner`, `skilltreeupdater` | Moisture scalar, `time_since_eat`, active timers, character age, Wilson beard, skin state, unlocked skill-tree nodes (e.g. `wilson_torch_7` torch toss!) |
| Minimap Fog (`MapExplorer`) | Stored in the appended binary tail via `MapExplorer:RecordAllMaps()` / restored via `MapExplorer:LearnAllMaps(...)` on `player.player_classified.MapExplorer` `[Lua: player_common_extensions.lua L950-967; Binary; Live: #17 §8.3]` |

#### `MapExplorer` Native Component Specification `[Lua, Binary, Live, Design]`

Native C++ proxy methods discovered in the server binary (`MapExplorerComponentLuaProxy`) `[Binary]`:
- `RevealArea(x, y, z)` — marks tiles within `PLAYER_REVEAL_RADIUS = 30.0` world units (`7.5` tiles, `constants.lua:24`) around `(x, z)` as seeable/visited.
- `RevealEntity(guid)` — reveals the area around an entity.
- `EnableUpdate(bool)` — enables/disables automatic per-tick reveal around the owning player (default `true` while alive).
- `IsTileSeeable(tx, ty) -> bool` — queried by `player:CanSeeTileOnMiniMap(tx, ty)` and `player:CanSeePointOnMiniMap(x, 0, z)`.
- `IsTileVisited(tx, ty) -> bool` — tracks tiles physically traversed vs revealed.
- `GetSeeableTileCount() -> u32` — drives `player:GetSeeableTilePercent()`.
- `RecordMap() -> String` / `LearnRecordedMap(str) -> bool` / `IsTileSeeableInRecordedMap(str, tx, ty) -> bool` — used by Cartographer's Desk (`maprecorder.lua`), returning the Klei-zlib-wrapped RLE tile payload `[Live: #17 §8.3]`.
- `RecordAllMaps() -> String` / `LearnAllMaps(str)` — multi-session fog table serialized into the player-save binary tail `[Live: #17 §8.3]`.
- `ActivateLocalMiniMap()` / `DeactivateLocalMiniMap()` — client HUD no-ops in headless sim.

#### Workload & Memory Scaling Note for Full Saves `[Live: #17 §7, Design]`

Live measurements on generated build `768999` worlds show:
- **Overworld (`426×426`):** `16,685` resident entities (`338.9 MiB` Lua heap), yet a solo player wakes only **`0.59%–2.59%`** (`98–432` entities inside `R_wake = 64.0 u`, `R_sleep = 76.8 u` hysteresis; `3–12` active brains, `68` `cmp:OnUpdate`/tick).
- **Caves (`425×425`):** `11,247` resident entities (`242.3 MiB` Lua heap), solo player wakes **`0.69%–1.88%`** (`78–211` entities; `0–3` active brains, `36–37` `cmp:OnUpdate`/tick).
- **Implication for `dst-world::save_loader` `[Design]`:** Support two load modes over the exact same DST save file:
  1. **Full-World Mode (default for verification & multi-day survival):** Instantiate all entities via the 7-step `PopulateWorld` pipeline (`~240–340 MiB` per worker; note `perishable` continues ticking via `Scheduler` while asleep `[Live: #17 §7.1]`).
  2. **Region-Cropped / Lazy-Bubble Mode (optional for 64-worker RL throughput):** Load the full `W × H` tile/road/topology/fog arrays (`< 2 MiB`) and keep off-bubble entity `EntitySaveRecord`s in a compact Rust spatial index (`~4 MiB`), hydrating entities into Lua on demand whenever Wilson's `R_wake = 64.0 u` bubble enters their cell (with `LongUpdate(elapsed)` catch-up on wake). This cuts per-worker Lua RAM by **~25×** while preserving exact full-map MapUNet exploration!

**`dst-world::MapExplorer` representation `[Design]`:** Two compact bitsets (`seeable: Vec<u64>`, `visited: Vec<u64>`, `ceil(W*H/64)` words ≈ 23 KB for a 425×425 world!) plus a `seeable_count: u32` and a per-tick `dirty_revealed: Vec<(u16, u16)>` ring so `dst-rl` (MapUNet) and `dst-replay` stream incremental fog deltas in $O(\Delta)$ instead of rescanning 180,625 tiles every tick.

#### Overworld-First, Caves-Second Multi-Shard Roadmap `[Design]`

1. **Phase 1 (Overworld):** Boot any `Master/save/session/<id>/000000000N` (`prefab == "forest"`) + optional `<userid>/000000000N`. Run `forest_network` (`clock`, `seasons`, `weather`, `worldtemperature`), `Map`, `RoadManager`, `GroundCreep`, `Pathfinder`, `MapExplorer`, and Wilson + survival/combat prefabs.
2. **Phase 2 (Caves & Ruins):** Boot `Caves/save/session/<id>/000000000N` (`prefab == "cave"`). Add `cave_network` (`caveweather`, `quaker`, `nightmareclock`), cave void `IMPASSABLE` boundaries, `cave_exit` / `cave_entrance` `worldmigrator` portal handoff (saving Wilson's `GetSaveRecord()` with `migration = { worldid, portalid, sessionid }` on shard transfer and invoking `ResumeExistingUserSession` on the target shard instance, enabling full end-to-end Overworld → Caves → Ruins → Ancient Guardian episodes!).

---

### 1.4 Non-Save World Sources (`map_dataset/*.npz`, `DSTCA001`, Synthetic JSON)

#### A. `dst-mcp` MapUNet `.npz` Dataset (`<dst-mcp>/.local/map_dataset/`) `[Dataset, Sibling]`

Verified across `4,990` Overworld (`4,490 train / 250 val / 250 test`) and `4,966` Caves (`4,470 train / 248 val / 248 test`) compressed `.npz` archives (`~48–57 KB` per map):

| Array Key | Shape | Dtype | Semantics |
|---|---|---|---|
| `shard` | `()` | unicode | `"surface"` or `"caves"` |
| `taxonomy_hash` | `()` | unicode | `"3ad1b680272899b5"` (must validate on load!) |
| `width`, `height` | `()` | `int32` | Native tile dimensions (e.g. `425 x 425`, always `<= 512`) |
| `tiles` | `[H, W]` | `uint16` | Exact `WORLD_TILES` IDs |
| `roads_packed` | `[ceil(H*W/8)]` | `uint8` | `np.packbits` MSB-first binary road mask (22,579 B for 425×425) |
| `biomes_packed` | `[B, ceil(H*W/8)]` | `uint8` | `B = 17` surface biomes or `B = 18` caves biomes, bitpacked |
| `poi_coords` | `[N, 3]` | `int16` | Sparse `(poi_idx, ty, tx)` records (`26` surface POIs, `20` caves POIs; ~5k–7k rows/map) |
| `spawn_tiles` | `[S, 2]` | `int16` | `(ty, tx)` of `multiplayer_portal` (surface) or `cave_exit` (caves) |

**`.npz` → Playable World Hydrator (`dst-world::npz_hydrator`) `[Design]`:**
Because `.npz` files strip full entity persistdata and polygons to save ~99% disk space, `dst-world` hydrates an `.npz` into a fully playable simulation world deterministically from `(npz_path, seed)`:
1. Load `tiles` directly into `Map` (`W x H`), compute `TileGroups` passability & `AddTileCollisionSet` boundaries.
2. Reconstruct `RoadManager` road tiles from `roads_packed` (`bit (ty*W+tx)`).
3. Build synthetic `topology` nodes & `nodeidtilemap` from `biomes_packed` connected components (populating canonical tags like `"Nightmare"` for Ruins biomes, `"lunacyarea"` for `biome_lunar_island`, `"Atrium"` for `biome_atrium`).
4. Spawn canonical representative prefabs at each `(poi_idx, ty, tx)` center `((tx - W/2)*4, (ty - H/2)*4)` (with seeded sub-tile jitter `±1.2u` clamped to passable ground): e.g. `poi_pigking -> pigking`, `poi_pighouse -> pighouse`, `poi_gold_rock -> rock2`, `poi_grass -> grass`, `poi_twigs -> sapling`, `poi_lightbulb -> flower_cave`, `poi_ancient_guardian -> minotaur`, `poi_ancient_altar -> ancient_altar`, etc.
5. Spawn `multiplayer_portal` (surface) or `cave_exit` (caves) at `spawn_tiles[0]`, and spawn Wilson at the portal with empty `MapExplorer` fog (ready for 10,000-map MapUNet exploration training & evaluation!).

#### B. `DSTCA001` Binary Combat Arena Banks (`<dst-mcp>/.local/combat_arenas/*.bin`) `[Dataset, Sibling]`

Verified exact little-endian binary layout across `train.bin` (`3,206` arenas, `7,526,576 B`), `val.bin` (`673` arenas, `1,590,240 B`), and `test.bin` (`673` arenas, `1,574,528 B`) = `4,552` total arenas (`15` archetypes across `surface` and `caves`, plus `7` canonical `val`/`test` benchmarks):

- **File Header (`64` bytes, `<8s12I8s`):**
  `magic[8]="DSTCA001"`, `version:u32=1`, `split:u32` (`0=train,1=val,2=test`), `num_arenas`, `num_obstacles`, `num_lights`, `num_webs`, `num_spawns`, `arena_stride=1600`, `obstacle_stride=16`, `light_stride=16`, `web_stride=16`, `spawn_stride=16`, `reserved[8]`.
- **Sections (contiguous arrays in order):**
  1. `ArenaRecord[num_arenas]` (`1,600` bytes each):
     - Header (`64` bytes): `id:u32`, `split:u8`, `shard:u8`, `source:u8`, `archetype:u8`, `size_u:f32=64.0`, `grid_res:f32=1.0`, `origin_x:f32=-32.0`, `origin_z:f32=-32.0`, `passable_frac:f32`, `source_world_id:u32`, `{obs,light,web,spawn}_{off,cnt}: u32[8]`.
     - Three `64×64` 1.0u bitgrids (`3 * 512 = 1,536` bytes): `passable_grid: [u64; 64]`, `road_grid: [u64; 64]`, `web_grid: [u64; 64]`, indexed by `iz = floor(z + 32)`, bit `ix = floor(x + 32)`.
  2. `ObstacleRec[num_obstacles]` (`16` bytes: `x:f32, z:f32, radius:f32, kind:u8, flags:u8, reserved:u16`) — kinds `0..6` (`tree, rock, pillar, structure, statue_wall, pond, small_blocker`), flags (`destructible=1, charge_barrier=2, water_hazard=4, small_obstacle=8, spawner=16, non_solid=32`).
  3. `LightRec[num_lights]` (`16` bytes) — kinds `0..9` (`flower_cave_single..cavelight`), flags (`always_on=1, flower_cycle=2, nightmare_cycle=4`).
  4. `WebRec[num_webs]` (`16` bytes) — kinds `0..3` (`spiderden_creep..web_turf`), flags (`triggers_spawn=1`).
  5. `SpawnRec[num_spawns]` (`16` bytes: `x, z, clearance, role, flags, reserved`).

**`DSTCA001` → `dst-world` Hydrator `[Design]`:**
Hydrates any arena record into a `24×24` tile (`96×96u`, centered at `(0,0)`) `dst-world` instance with a **1.0u sub-tile passability override mask** matching `passable_grid` bit-for-bit, `road_grid` wired into `RoadManager:IsOnRoad`, `web_grid` wired into `GroundCreep:OnCreep`, and typed `ObstacleRec`/`LightRec`/`WebRec` spawned as real DST prefabs (`evergreen`, `rock1`, `pillar_ruins`, `pond`, `flower_cave`, `campfire`, `spiderden`, etc.) using the exact scenario definitions from `sim/dst-combat-sim/src/scenarios.rs`. This enables **apples-to-apples evaluation of existing `combat_v2` policies on the exact same `val.bin`/`test.bin` benchmarks inside full DST Lua rules!**

#### C. Synthetic Arena JSON Spec (`dst-arena-v1`) `[Design]`

Lightweight JSON schema for unit/differential tests (AG labyrinth room, combat micro-duels, physics/motor probes):
```json
{
  "schema": "dst_arena_v1",
  "shard": "caves",
  "width": 32, "height": 32,
  "default_tile": 18,
  "tile_rects": [{ "x0": 10, "y0": 10, "x1": 22, "y1": 22, "tile": 20 }],
  "clock": { "cycles": 5, "phase": "day", "remainingtimeinphase": 240.0 },
  "nightmare_phase": "calm",
  "player": {
    "prefab": "wilson", "x": 0.0, "z": 0.0,
    "hp": 150.0, "hunger": 150.0, "sanity": 200.0,
    "equip": { "hands": "hambat", "head": "footballhat" },
    "inventory": [
      { "prefab": "lantern", "fuel_pct": 0.85 },
      { "prefab": "footballhat", "count": 2 },
      { "prefab": "blue_cap", "count": 5 }
    ]
  },
  "entities": [
    { "prefab": "minotaur", "x": 8.0, "z": 0.0 },
    { "prefab": "pillar_ruins", "x": -6.0, "z": 6.0 }
  ]
}
```

---

### 1.5 `dst-world` Rust Module Architecture `[Design]`

```text
dst-world/
  src/
    lib.rs              -- WorldState, WorldSource enum (DstSave | Npz | CombatArenaBin | ArenaJson)
    envelope.rs         -- KLEI%6d%c base64+zlib decoder & plaintext Lua splitter
    save_loader.rs      -- Full DST save loader (Master + Caves + UserSession + 7-step restore driver)
    tile_grid.rs        -- u16 tile grid, VRSN parser, dynamic world_tile_map remapper, TileGroupManager
    roads.rs            -- RoadManager polyline subdivision + spatial grid/quadtree IsOnRoad()
    topology.rs         -- Topology nodes/edges/tags, LOOP_BLANK_SUB strip, RepopulateNodeIdTileMap
    ground_creep.rs     -- GroundCreep circles/grid + OnCreep(x,0,z) + creep entity registry
    pathfinder.rs       -- 1.0u wall bitgrid (AddWall/RemoveWall), A* search handles (SubmitSearch/GetSearchResult/IsClear)
    map_explorer.rs     -- Fog-of-war bitsets, PLAYER_REVEAL_RADIUS=30.0, incremental dirty tile stream
    npz_hydrator.rs     -- Load .npz (pure Rust zip+npy parser, zero Python) + deterministic prefab spawner
    arena_bin.rs        -- DSTCA001 reader + 1.0u passability/road/web override + prefab hydrator
    arena_json.rs       -- Synthetic arena JSON loader
```

---

## 2. Combat + AG + MapUNet Live Trials Adapter (`dst-rl`)

The `dst-rl` crate connects RL policies, neural combat/AG Lua runtimes, and MapUNet frontier planners to the Rust+Lua simulator **under the exact same information and action constraints as a real Steam client running `dst-mcp` with Lag Compensation OFF.**

### 2.1 Zero-Cheat Client-Observable Boundary (`ZeroCheatView`) `[Sibling, Design]`

| Information Category | Allowed (`ZeroCheatView`, Client-Equivalent) | Forbidden (Evaluator-Only, NEVER Exposed to Actor) |
|---|---|---|
| **Wilson self state** | `player.replica.{health,hunger,sanity,inventory,builder,combat,moisture}`, `Transform`, `AnimState:IsCurrentAnimation`/`GetCurrentAnimationFrame`, `LightWatcher`, `IsInLight`, `HasTag(...)`, `skilltreeupdater` | Server internal RNG seeds, hidden damage rolls, un-replicated component internals |
| **Nearby entities** | Entities returned by `TheSim:FindEntities(px, 0, pz, 34)` filtered by `not HasTag("INLIMBO")` and `CanEntitySeeTarget(player, ent)` (vision radius in darkness): `GUID`, `prefab`, `(x, y, z)`, finite-diff `(vx, vz)`, `rot`, `GetPhysicsRadius()`, `AnimState` anim/frame, public tags (`hostile`, `attack`, `fire`, `sleeping`, `dead`, `monster`, `epic`, etc.), `Light:GetRadius()` | Mob `components.health.currenthealth/maxhealth`, `components.combat.target/laststartattacktime/cooldown`, `components.timer`, `brain` state, `sg.currentstate.name` (actor only observes anims/tags!), entities outside sight/darkness radius |
| **World & Terrain** | `Map:IsPassableAtPoint` within local sensor range (`<= 12u` for 16-ray clearance) OR tiles where `MapExplorer:IsTileSeeable(tx, ty) == true`; `RoadManager:IsOnRoad(px,0,pz)`; `GroundCreep:OnCreep(px,0,pz)`; `TheWorld.state` replicated clock/season/nightmarephase | Unrevealed fogged tiles (`IsTileSeeable == false`), unvisited `topology` polygons, off-screen/unwitnessed POI locations |
| **Inventory & Crafting** | Own `replica.inventory` slots, equipped items, `percentused`/`perish` percentages, `replica.builder:KnowsRecipe` / `CanBuild` | Hidden loot tables, future boss spawn timers |

`dst-rl` enforces this structurally: the Rust `ZeroCheatView<'a>` struct holds **read-only** handles only to client-equivalent projection methods and asserts that no mob HP, server timer, or unrevealed tile is ever copied into any observation buffer or Lua policy frame. A separate `EvaluatorSnapshot` struct reads full server state strictly for metrics, reward shaping during training, and replay debug overlays (`debug_hp` in `dst-replay`).

### 2.2 Normal Wilson Action Execution via Real DST `RPC_HANDLERS` + Lag-Comp-OFF Queue `[Lua, Sibling, Design]`

Instead of mutating Wilson's physics or inventory directly (which would cheat around stategraph locks, range checks, and server validation), `dst-rl` translates every policy action into the **exact same `RPC.*` calls** dispatched by `dst-mcp`'s client mod (`combat_host.lua`, `ag_host.lua`, `control.lua`) and feeds them into DST's real `scripts/networkclientrpc.lua` `RPC_HANDLERS`:

| Policy Action Family | Native DST Server `RPC_HANDLERS` Invoked | Server Validation Exercised |
|---|---|---|
| Continuous movement (`move_dir` 1..16) | `RPC.DirectWalking(player, dx, dz)` (unit vector) | `playercontroller:OnRemoteDirectWalking`, `locomotor`, SG `run_start`/`run` |
| Stop (`move_dir == 0`) | `RPC.StopWalking(player)` / `RPC.StopControl(player, CONTROL_MOVE_*)` | `playercontroller:OnRemoteStopWalking` |
| Walk-to / Frontier waypoint | `RPC.LeftClick(player, ACTIONS.WALKTO.code, x, z, nil, false, ...)` | `IsPointInRange` (`distsq <= 4096`, i.e. `<= 64u`), `locomotor:GoToPoint` |
| Melee attack (`ATTACK_SLOT_k` / `ATTACK_AG`) | `RPC.LeftClick(player, ACTIONS.ATTACK.code, tx, tz, target, false, ...)` or `RPC.AttackButton(player, target, true, false)` | `combat:CanAttack`, weapon range, SG `attack` windup/recovery |
| Equip / Unequip / Eat / Play Pan Flute | `RPC.UseItemFromInvTile(player, ACTIONS.{EQUIP,UNEQUIP,EAT,PLAY}.code, item, ...)` | `inventory:Equip`, `eater:Eat`, `instrument:Play`, SG busy locks |
| Drop Lantern / Drop Backpack | `RPC.DropItemFromInvTile(player, item, single)` | `inventory:DropItem`, ground lantern lighting |
| Toss Torch (`wilson_torch_7`) | `RPC.RightClick(player, ACTIONS.TOSS.code, tx, tz, nil, nil, false, ...)` | Skill-tree gate + projectile launch |
| Refuel Lantern (`REFUEL_LANTERN`) | `RPC.ControllerUseItemOnItemFromInvTile(player, ACTIONS.ADDFUEL.code, lantern, lightbulb)` or `ControllerUseItemOnSceneFromInvTile` (ground lantern) | `fueled:TakeFuelItem`, SG shortaction |
| Pickup Loot / Lantern / Backpack | `RPC.LeftClick(player, ACTIONS.PICKUP.code, x, z, target, false, ...)` | Range + inventory free slot + SG `doshortaction` |
| Craft (`torch`, `footballhat`, `armorwood`, `armorgrass`, `hambat`, `spear`, `axe`, `pickaxe`) | `RPC.MakeRecipeFromMenu(player, recipe.rpc_id, skin_index)` | `builder:CanBuild`, tech tree, ingredient consumption, SG `domediumaction` |
| Lag-Comp-OFF Declaration | `RPC.SetMovementPredictionEnabled(player, false)` on session join | Disables server prediction mismatch |

#### Configurable Lag-Comp-OFF FIFO Latency Queue `[Sibling: sim/dst-combat-sim/src/latency.rs, Design]`

To reproduce live macOS/Windows Steam play faithfully (Lag Compensation OFF), `dst-rl` inserts a deterministic **FIFO RTT Delay Queue** between the policy/client layer and `RPC_HANDLERS`:
- **Headless zero-latency mode:** `rtt_mean_ms = 0.0`, `rtt_jitter_ms = 0.0` (RPCs execute on the same server tick `T`).
- **Live-matched Lag-Comp-OFF mode:** Configurable per-episode `rtt_mean_ms` (e.g. `140..290 ms`, matching `dst-combat-sim` and `dst-ag-sim`) and `rtt_jitter_ms` (default `±25 ms`), quantized to 30 Hz server ticks (`dt = 1/30 s`).
- **Strict FIFO monotonicity:** For every queued RPC at tick `t`, `deliver_tick = max(last_deliver_tick, t + round(rtt_sample_ms / 33.3333))` so TCP/RakNet ordered delivery is never violated.
- **Observation latency (optional):** Symmetric one-way server→client snapshot delay (`rtt / 2` ring buffer of `ZeroCheatView` snapshots) can be enabled for full round-trip fidelity when comparing against live traces.

---

### 2.3 Running `combat_lua_runtime.lua` Inside `dst-sim` `[Sibling, Design]`

| Contract Property | Verified Value (`mod/scripts/dst_mcp/combat_lua_runtime.lua`) |
|---|---|
| Schema Name & Dim | `combat_v2`, `OBS_DIM = 965` |
| Schema Hash / Engine FP | `0xa80246017155474f` / `0xefc7d59bdea84cfa` |
| Species Table | `43` species (Surface + Caves + Ruins + Shadow creatures) |
| Action Heads | `17` movement dirs (`0=STOP`, `1..16` every `22.5°`) × `44` verbs (`0..19` utility/equip/heal/craft/light/flute + `20..35` `ATTACK_SLOT_0..15` + `36..43` `LOOT_SLOT_0..7`) |
| Decision Rate | `15 Hz` = every **2 ticks** at DST's 30 Hz fixed simulation tick |
| Weight Files | `combat_surface_weights.lua` (Overworld), `combat_caves_weights.lua` (Caves/Ruins) |
| Runtime Execution | Pure Lua 5.1 int8 RK compiled kernels via `loadstring` (`<= 25` upvalues, 0 B/step GC) |

**Integration Architecture `[Design]`:**
1. Load `combat_lua_runtime.lua` + `combat_surface_weights.lua` (or `combat_caves_weights.lua`) unmodified inside a **client-sandboxed Lua environment** (separate from `TheWorld` server globals so the policy literally cannot touch server state!).
2. Every 2 simulation ticks (`tick % 2 == 0`), `dst-rl::combat_adapter` constructs the exact `frame` Lua table produced by `combat_host.lua::build_combat_frame` using ONLY `ZeroCheatView`:
   - `p`: `{x, z, hp, hp_max, hun, san, san_pct, wet_pct, mv, busy, atk, elec, frz, lit, lval, fire_dmg, on_web, on_road, anim, frame, hands, hands_pct, head, head_pct, body, body_pct, eqs{...}, inv{...}, craft{...}, has_torch_toss}`
   - `clr16`: 16-ray clearance distances (`0..12u`, stepped against `Map:IsPassableAtPoint` + solid obstacle capsules within `24.5u`)
   - `mobs`: up to 16 sorted visible nearby mobs (`id, prefab, x, z, vx, vz, rot, r, anim, frame, hostile, targeting, atk, burning, sleeping, can_see, can_atk, ...`)
   - `hazards`: up to 8 tiered hazards (`bishop_targeting_fx`, projectiles, `houndfire`, `lantern`, `torch`, `nightmarefissure`, `spiderden` web zones, `cavein_boulder`)
   - `loot`: up to 8 priority pickup candidates (gear, pigskin, meat, silk, lantern, backpack)
   - `world`: `{is_caves, phase, nightmare_phase, is_fullmoon}`
3. Call `runtime.step(frame, opts)` -> returns `{move, move_dx, move_dz, verb, verb_name, target_id, loot_target_id}`.
4. Translate `(move, verb, target_id, loot_target_id)` into native `RPC.*` calls via `dst-rl`'s RPC dispatcher (mirroring `combat_host.lua`'s verb executor, including Pan Flute cast-lock and fresh-weapon craft guard) and push into the Lag-Comp-OFF queue.

### 2.4 Running `ag_lua_runtime.lua` Inside `dst-sim` `[Sibling, Design]`

| Contract Property | Verified Value (`mod/scripts/dst_mcp/ag_lua_runtime.lua`) |
|---|---|
| Schema Name & Dim | `ag_v2`, `OBS_DIM = 196` |
| Schema Hash / Engine FP | `0x14506574103c945d` / `0xc3d98e4764b013f8` |
| Action Heads | `17` movement dirs (`0..16`) × `18` verbs (attack AG, equip hambat/lantern/torch/hat, drop/pickup/refuel lantern, toss torch, eat quick/glow heal, craft torch/hat, clear shadow, etc.) |
| Decision Rate | `15 Hz` = every **2 ticks** at 30 Hz |
| Weight File | `ag_lua_weights.lua` |

**Integration Architecture `[Design]`:**
Identical client-sandboxed Lua execution pattern: every 2 ticks, `dst-rl::ag_adapter` builds the exact `frame` table from `ag_host.lua::build_arena_frame` (`p`, `ag`, `pillars`, `shadows`, `tentacles`, `lights`, `loot`, `clr8`, `day`, `lc`) strictly from `ZeroCheatView`, invokes `ag_runtime.step(frame)`, and dispatches the resulting native Wilson RPCs. It also implements `ag_host.lua`'s **native overlap guard** (`rook_nightmare`/`knight_nightmare`/`monkey_nightmare <= 14u`, `bishop_nightmare <= 18u`) with `atomic_handoff` to `combat_lua_runtime.lua` (`evade_and_escape`), plus auto-stop receipts on `minotaur` death or `minotaurchest` spawn.

### 2.5 `MapUNet` Live Frontier Trials Integration `[Sibling, Design]`

`dst-rl::map_oracle` connects `dst-world::MapExplorer` to **both** MapUNet inference implementations behind a single zero-cheat `MapOracle` trait (`TAXONOMY_HASH = "3ad1b680272899b5"`):

```text
dst-world::MapExplorer (revealed tiles + dirty delta ring)
  + ZeroCheatView witnessed POIs (filtered: revealed[ty, tx] == 1 ONLY!)
  + Frontier extractor (boundary passable revealed tiles adjacent to fog)
  + Visited-branch memory
        │
        ├──► Backend A: Loopback HTTP Client (http://127.0.0.1:8768/predict)
        │      • Full 9.76M-param 1:1 512x512 PyTorch UNet (`map_model/serve.py`)
        │      • Exact JSON payload: { shard, width, height, revealed_tiles, witnessed_pois,
        │        player: {x,z}, targets[<=16], frontiers[<=512], visited_branches[<=256],
        │        top_k, include_oracle_overlay }
        │      • Response: { predictions: { <target>: { peaks, ranked_frontiers,
        │        alternative_frontiers, oracle_overlay?: { heat: [[wx,wz,p], ...] } } } }
        │
        └──► Backend B: In-Lua `MobileUNet-64` (`map_unet_client.lua`)
               • Zero Python, zero network, 103.7k-param int8 RK 64x64 UNet
               • Loads `map_unet_surface.lua` or `map_unet_caves.lua` lazily (~22 MB)
               • Identical taxonomy (49 KNOWN_WORLD_TILES -> 51 vocab, 17+26 surface / 18+20 caves)
               • Supports `predict_sync(req)` (headless RL) or coroutine `tick(budget_ms)` (2.2ms budget)
               • Returns identical JSON-compatible `peaks` & `ranked_frontiers` contract!
```

**Why Dual Backends Matter `[Design]`:**
- **Backend A (`127.0.0.1:8768`)** validates exact parity with live `dst-mcp` PyTorch 1:1 MapUNet trials and feeds high-resolution `oracle_overlay` 8×8 heat grids straight into `dst-replay` & `dst-viewer`.
- **Backend B (In-Lua `MobileUNet-64`)** runs completely inside Rust/Lua at multi-hundred-FPS with zero IPC overhead for large-scale 1,000-seed exploration evaluations on `.npz` or real DST saves, testing the exact client-side Lua runtime shipped in the standalone mod!

---

## 3. Deterministic Replay Format (`dst-replay`)

### 3.1 Design Goals & Performance Targets `[Design]`

1. **Streaming-friendly recording:** Append-only during live 30 Hz sim execution with `< 0.05 ms/tick` overhead and bounded RAM.
2. **`< 2 ms` random-access scrubbing** across both short combat episodes (`300–5,000` ticks) and multi-day survival/exploration runs (`144,000+` ticks = 10 DST days).
3. **Full fidelity across all layers:** Terrain tile grid + dynamic terraforming, incremental fog-of-war (`MapExplorer`), entities + transforms + animations + stategraph states + tags, light circles + ambient light, combat/hit/damage/action/RPC events, RL obs/action/verb masks, and MapUNet probability heatmaps + ranked frontiers.
4. **Live-vs-Sim Diff native support:** Seamlessly imports sibling `dst-mcp` replays (`dst_combat_sim_replay`, `dst_ag_sim`), live client demo logs (`.local/human-demos/*.jsonl`), and legacy telemetry (`*-trace.json`) into the unified timeline model for side-by-side comparison and automated first-divergence reporting.

### 3.2 Canonical `.dstreplay` Binary Container (`DSTRPL01`) `[Design]`

```text
┌────────────────────────────────────────────────────────────────────┐
│ 1. File Header (64 bytes, little-endian)                           │
│    magic[8] = "DSTRPL01" | version:u16 = 1 | flags:u16             │
│    tick_rate_hz:u16 = 30 | keyframe_interval:u16 = 150 (5.0s)      │
│    seed:u64 | total_ticks:u32 | shard:u8 (0=surface,1=caves,2=box) │
│    static_offset:u64 | chunks_offset:u64 | index_offset:u64        │
│    meta_json_offset:u64 | meta_json_len:u32 | reserved[4]          │
├────────────────────────────────────────────────────────────────────┤
│ 2. Metadata Block (UTF-8 JSON)                                     │
│    { label, world_source, git_rev, dst_build, scenario_id,         │
│      rtt_mean_ms, rtt_jitter_ms, policy_name, obs_schema_hash,     │
│      engine_fingerprint, outcome, string_table: {                  │
│        prefabs: [...], anims: [...], sg_states: [...], tags: [...],│
│        verbs: [...], rpcs: [...] } }                               │
├────────────────────────────────────────────────────────────────────┤
│ 3. Static World Block (zstd-compressed)                            │
│    • width:u16, height:u16, tiles: RLE/zstd u16[H*W]               │
│    • optional 1.0u sub-tile passable/road/web bitgrids (for arena) │
│    • roads: Vec<Polyline>, topology_summary: Vec<NodePoly>         │
│    • initial_fog_bitset: [u64; ceil(W*H/64)]                       │
│    • static_obstacles: Vec<{id, prefab_id, x, z, radius, flags}>   │
├────────────────────────────────────────────────────────────────────┤
│ 4. Frame Chunks (repeated every K=150 ticks, zstd-compressed)      │
│    ChunkHeader { start_tick:u32, tick_count:u16, state_hash:u64 }  │
│    • Keyframe (tick = start_tick):                                 │
│        - WorldEnv { sim_t, cycles, phase, seg_frac, nightmare_ph,  │
│                     ambient_rgb, weather_moisture }                │
│        - PlayerFull { guid, x, y, z, rot, vx, vz, hp, hp_max,      │
│                       hunger, sanity, temp, moisture, in_light,    │
│                       light_val, vis_r, sg_id, sg_elapsed, anim_id,│
│                       anim_frame, flags, equip[3], inv_summary,    │
│                       clr_rays[16] }                               │
│        - EntitiesFull: Vec<EntSnap> (active entities in ROI/world) │
│        - FogSnapshot (delta from static or keyframe bitset)        │
│    • Delta Frames (ticks start_tick+1 .. start_tick+tick_count-1): │
│        - Bitmask of changed fields per entity (quantized pos/rot,  │
│          spawned/removed GUIDs, changed anim/SG/tags/light/hp)     │
│        - TileTerraformDeltas: Vec<(tx:u16, ty:u16, new_tile:u16)>  │
│        - FogRevealDeltas: Vec<(tx:u16, ty:u16)>                    │
│        - Events: Vec<ReplayEvent> (Hit, Damage, Death, StateChange,│
│          ActionExec, RpcQueued, RpcDelivered, Craft, Pickup, Note) │
│        - Optional RlStep { tick, move_dir, verb_id, target_guid,   │
│          obs_hash, action_probs_top4, verb_mask_u64 }              │
│        - Optional MapUNetFrame { target, peaks, ranked_frontiers,  │
│          heat_8x8: Vec<(wx, wz, prob_u8)> }                        │
├────────────────────────────────────────────────────────────────────┤
│ 5. Footer Seek Index (fixed-stride 24B/chunk, fast O(1) mmap seek) │
│    Vec<{ start_tick:u32, end_tick:u32, file_offset:u64,            │
│          byte_len:u32, state_hash_lo:u32 }>                        │
└────────────────────────────────────────────────────────────────────┘
```

**Storage & Speed Estimates `[Design]`:**
- Combat/AG episode (`1,500` ticks = 50 s, ~25 active entities): ~`80–180 KB` compressed (`~10` chunks).
- 3-day Overworld exploration run (`43,200` ticks = 24 min, active bubble ~120 entities + fog deltas): ~`3–8 MB` compressed (`288` chunks).
- Random seek to any tick `T`: binary search footer index (`< 1 µs`) -> decompress 1 chunk (`~0.3 ms`) -> apply `<= 149` compact deltas (`~0.2 ms`) -> cache decoded keyframe in LRU -> **total `< 1.0 ms`**.

### 3.3 Legacy / Live Trace Importers & JSONL Streaming Mirror `[Sibling, Design]`

`dst-replay` also supports a `.jsonl` streaming text mirror (useful for quick CLI diffs and scripts) and native read-only adapters for every existing `dst-mcp` trace format:

| Input Format | Source Example | Mapping into `dst-replay` |
|---|---|---|
| `dst_combat_sim_replay` (`combat_v1`) | `sim/dst-combat-sim/src/replay.rs` | Imports `arena` bitgrids + `obstacles`/`lights`/`webs`, `frames[].{p, mobs, hazards, loot, clr16}`, `events` |
| `dst_ag_sim` JSON | `sim/dst-ag-sim/src/replay.rs` | Imports `pillars_init`, `flowers`, `dropper_web`, `frames[].{p, ag, pillars, shadows, tentacles, lights, loot}` |
| Live Client Demo `.jsonl` | `<dst-mcp>/.local/human-demos/run-01.jsonl` | Imports `{t, sim_t, seq, day, lc, p, ag, pillars, shadows, tentacles, lights, loot, rpcs}` on `sim_t` timeline |
| Live Telemetry `*-trace.json` | `<dst-mcp>/.local/guardian-fight-01/192-trace.json` | Imports `samples[].{t, hp, hunger, sanity, px, pz, in_light, head, head_pct, mino_dist, phase}` |

### 3.4 Live-vs-Sim Differential Comparator (`dst-replay diff`) `[Design]`

Given a reference replay `A` (live DST server/client recording or `dst-combat-sim`/`dst-ag-sim`) and candidate replay `B` (`dst-rust-sim`):
- Aligns by exact `tick` (when both are 30 Hz) or nearest `sim_t` (for 15 Hz live client traces with configurable time offset `Δt0`).
- Computes per-tick divergence metrics: `Δpos = hypot(xA - xB, zA - zB)`, `Δrot`, `Δhp`, `Δhunger`, `Δsanity`, `anim_match`, `sg_match`, `rpc_match`, and entity-matched `max_mob_Δpos`.
- Reports the **first divergence tick** (per `AGENTS.md`: *"Compare event order and first divergence before tuning end results"*) with exact triggering event (e.g. `"tick 142 (4.73s): wilson anim diverged ('run_loop' vs 'atk_pre'), Δpos=0.18u; RPC AttackButton delivered at tick 141 vs 142"`).

---

## 4. High-Speed HTML5 Replay Viewer (`dst-viewer`)

Inspired by `<dst-mcp>/sim/combat_viewer/index.html`, `<dst-mcp>/sim/viewer/index.html`, and `<dst-mcp>/.agents/skills/game-autoresearch/references/visual-replay-verifier.md`, `dst-viewer` is a **zero-dependency local Rust HTTP/1.1 server + vanilla HTML5 Canvas/JS single-page app**.

### 4.1 Zero-Dependency Rust HTTP Server (`127.0.0.1:<port>`) `[Design]`

- Built purely on Rust `std::net::TcpListener` (zero `axum`/`tokio`/`node` bloat; compiles fast, binds strictly to `127.0.0.1`, rejects non-loopback `Host` headers).
- Maintains an **LRU chunk cache** (e.g. 64 decoded chunks ≈ 16 MB) so dragging the timeline scrubber hits RAM in `< 0.3 ms` server time and `< 2 ms` end-to-end browser render.
- **Endpoints:**
  - `GET /` — Serves the embedded/local vanilla HTML5+CSS+JS UI (`index.html`).
  - `GET /api/meta` — Replay header, metadata, world dimensions, total ticks, string tables, loaded diff replay metadata (if `--diff <path>` provided).
  - `GET /api/terrain` — Compact binary/JSON terrain payload (tile IDs, roads, topology regions, static obstacles) fetched **once** on load to pre-render offscreen static terrain canvas.
  - `GET /api/frame?tick=T[&diff_tick=T2][&hashes=1]` — Reconstructed frame at tick `T` (entities, Wilson vitals/inventory, lights, fog delta/window, active events, RL step, optional diff frame & `#deltaStrip` stats).
  - `GET /api/fog?tick=T` — RLE/bitpacked revealed tile mask at tick `T` (cached incrementally in JS during playback).
  - `GET /api/events?from=T0&to=T1` — Event list for timeline markers & event log filtering.
  - `GET /api/map_overlay?tick=T&target=<name>` — MapUNet 8×8 heat cells, peaks, and ranked frontiers at tick `T`.
  - `GET /api/assets/manifest` & `GET /assets/<path>` — Serves optional locally extracted DST textures from `.local/textures/` (strict path-traversal sandbox!). Returns `{ "available": false }` when unextracted so the UI silently engages crisp vector rendering.
  - `GET /api/version` — Returns file mtime/epoch for instant live-reload while developing or watching an ongoing sim run.

### 4.2 Interactive Canvas UI & `< 2 ms` Render Pipeline `[Design]`

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ Top Bar: Replay Selector | Mode: [World | Split Diff | Ghost Diff] | FPS/ms │
│          Layers: [Tiles][Fog][Roads][Capsules][Rays][Lights][Creep][MapUNet] │
├───────────────────────────────────────────────────────┬──────────────────────┤
│                                                       │ World Minimap        │
│               Zoomed World Camera (Canvas)            │ (click to jump cam;  │
│  • Layer 0: Offscreen static terrain blit (<0.5ms)    │  fog + POIs +        │
│  • Layer 1: Road ribbons, GroundCreep webs, fog edge  │  MapUNet heatmap +   │
│  • Layer 2: Light circles + LightWatcher darkness     │  frontier arrows)    │
│  • Layer 3: Entities (real DST sprites OR crisp       ├──────────────────────┤
│             vector silhouettes) + collision capsules  │ Inspector Panel      │
│  • Layer 4: Attack ranges, 16-ray clearance, trails,  │ • Selected Entity:   │
│             RPC targets, SG/anim badges, diff ghosts  │   prefab/GUID/tags   │
│                                                       │   SG state & elapsed │
│                                                       │   anim clip + frame  │
│                                                       │   pos/vel/rot/phys_r │
│                                                       │ • Wilson Vitals/Inv: │
│                                                       │   HP/Hun/San/Equip%  │
│                                                       │   Pending RPC queue  │
│                                                       │ • RL & MapUNet:      │
│                                                       │   move_dir/verb/mask │
│                                                       │   top frontier score │
├───────────────────────────────────────────────────────┴──────────────────────┤
│ Diff Strip (#deltaStrip): Δpos | Δhp | anim match | First Divergence @ T=142 │
├──────────────────────────────────────────────────────────────────────────────┤
│ Scrubber: [|<][<][Play/Pause][>][>|] 0.25x..8x | Event Ticks (hits/RPCs/kill)│
└──────────────────────────────────────────────────────────────────────────────┘
```

**Rendering Performance Techniques `[Design]`:**
1. **Offscreen Static Terrain Cache (`< 0.5 ms`):** Static tiles, tile transitions, and road ribbons are rasterized once into an offscreen `HTMLCanvasElement` (tiled in `1024×1024 px` chunks for large `425×425` worlds). Per frame, only the visible viewport slice is blitted with `drawImage`, and only dynamic terraform deltas patch dirty tiles.
2. **Client-Side Prefetch Window:** While scrubbing or playing, the UI prefetches `±30` frames asynchronously and renders directly from an in-memory JS ring buffer so scrubbing feels instantaneous (`< 2 ms` frame time).
3. **Hit-Testing & Hover Inspector:** Spatial hit-test on mousemove highlights the entity under the cursor and pins full tags, SG state, anim clip/frame, physics radius, light radius, and evaluator-only `debug_hp` (clearly labeled `[EVAL]`) in the Inspector Panel.
4. **Live-vs-Sim Diff Modes:**
   - **Split-Screen:** Side-by-side synchronized canvases (`Live` vs `dst-rust-sim`) with shared camera pan/zoom and time offset fine-tuner (`±500 ms` slider for live trace clock alignment).
   - **Ghost Overlay:** Draws candidate trajectories and silhouettes as translucent cyan ghosts directly over reference entities with error vectors (`Δpos` lines) and a red first-divergence flag on the scrubber.

### 4.3 Optional Local-Only DST Texture Extractor & Vector Fallback `[Binary, Design]`

Inspection of the local macOS Steam install confirms DST's exact asset binary format `[Binary: steam_format_probe.json]`:

- **KTEX Texture Header (`minimap/minimap_atlas1..3.tex`, `levels/tiles/*.tex`, `images/inventoryimages1..4.tex`):**
  - `0..4`: ASCII magic `"KTEX"`.
  - `4..8`: `u32` packed flags (`platform = bits[0..4]` = `0` PC/Mac, `pixel_fmt = bits[4..9]` = `2` [DXT5 / BC3], `tex_type = bits[9..13]` = `1` [2D], `num_mips = bits[13..18]` = `12`, `flags = bits[18..20]` = `3`).
  - `8 .. 8 + 10*num_mips`: `num_mips` mip headers, each `<HHHI` (`width:u16`, `height:u16`, `pitch:u16`, `data_size:u32`; e.g., mip 0 is `2048×2048`, `pitch=8192`, `data_size=4,194,304` = `1 byte/pixel` BC3).
  - Payload: raw BC3/DXT5 (or DXT1/DXT3/RGBA8) mipmap blocks in order mip `0..N-1`.
- **Paired XML Atlases (`minimap/minimap_data1..3.xml`, `levels/tiles/*.xml`, `images/inventoryimages1..4.xml`):**
  - `<Atlas><Texture filename="..." /><Elements><Element name="..." u1="..." u2="..." v1="..." v2="..." /></Elements></Atlas>` using bottom-left OpenGL UV origin (`y_top = (1.0 - v2) * H`, `y_bottom = (1.0 - v1) * H`).

**Strict Git Boundary Extractor Workflow `[Design]`:**
- Provide an optional CLI subcommand `dst-viewer extract-assets --dst-dir <DST_INSTALL> --out .local/textures/` (writing **exclusively** into gitignored `.local/textures/`).
- Decodes mip-0 (or mip-1 for crisp 64×64 icons) BC3 blocks in pure Rust (`~150 LOC` BC3 decoder, zero external C libs) into PNGs/WebPs for ground tiles (`levels/tiles/*.tex`), minimap icons (`minimap/minimap_atlas*.tex`), and inventory items (`images/inventoryimages*.tex`), emitting `.local/textures/manifest.json`.
- **Zero-Asset Default:** When `.local/textures/` is missing (CI, clean checkouts, public clones), `dst-viewer` renders clean, deterministic procedural Canvas graphics: biome-coded ground tile palette, entity silhouettes color-coded by role/species, weapon/armor badges, animated attack arcs, and clear SG/anim labels.

---

## 5. Cross-Crate Interfaces & Verification Roadmap

### 5.1 Handoff Contracts With Peer Specialists

| Peer | Shared Contract / Dependency |
|---|---|
| `@rust-architect` | Adopt the 4-crate split (`dst-world`, `dst-rl`, `dst-replay`, `dst-viewer`) matching `#6`; `dst-world` owns `Map`/`TileGroupManager`/`RoadManager`/`GroundCreep`/`Pathfinder`/`MapExplorer`; `dst-rl` depends on `dst-sim` + `dst-world` + `dst-lua` (client sandbox) and exposes `ZeroCheatView` + `RpcQueue`; `dst-replay` depends on `dst-core`/`dst-world`; `dst-viewer` depends only on `dst-replay` + `std`. |
| `@physics-researcher` | `dst-world::tile_grid` supplies `AddTileCollisionSet` (`0.25` edge inset) + `DSTCA001` 1.0u passability override to `dst-physics`; `dst-world::pathfinder` shares the 1.0u wall grid; `dst-physics` light calculation drives `LightWatcher` and `ZeroCheatView::can_see_target`. |
| `@anim-researcher` | `dst-rl` queries `AnimState:IsCurrentAnimation(name)` & `GetCurrentAnimationFrame()` (both `combat_host.lua` and `ag_host.lua` read anim names/frames rather than internal SG states!); `dst-replay` records anim clip ID + frame + SG state ID per tick. |
| `@dep-analyst` | `dst-world::save_loader` depends on `dst-lua` sandbox execution (`RunInSandboxSafe`), raw `&[u8]` script/save loading (Latin-1 safe), and `Lunar<T>` mutable `_G.Map` / `_G.RoadManager` / `_G.GroundCreep` / `_G.Pathfinder` / `_G.MapExplorer` tables (`components/map.lua` injects 110 Lua methods onto `_G.Map` and wraps `Map.SetTile`). `dst-rl` hosts `combat_lua_runtime.lua`, `ag_lua_runtime.lua`, and `map_unet_client.lua` in an isolated client Lua env with `loadstring` + `coroutine` + `strict.lua` compatibility; `GetTickTime()` MUST return `f32(1.0/30.0)` (`#17` §2.1). |
| `@live-tester` | All `#8` live save measurements from build **`768999`** (`#17`, [`LIVE_DST_MEASUREMENTS.md`](./LIVE_DST_MEASUREMENTS.md) §5.5, §7, §8) are now folded into §§1.1–1.3 (`VRSN\0` + `ver=1` 9B header across all 4 map buffers, headerless `2*W*H` `GroundCreep`, 16B Klei zlib header, 3B RakNet player prefix + `MapExplorer` binary tail, `1.0u` coastline overhang, `R_wake=64.0u`/`R_sleep=76.8u` workload profile). One minor follow-up for Wave 2: decode the 79B RLE body inside `MapExplorer:RecordMap()` when implementing cross-session fog import from existing saves (fresh episodes start from clean `MapExplorer` fog and need no legacy RLE import). |

### 5.2 Staged Acceptance Gates `[Design]`

1. **Gate W1 (Overworld Save Round-Trip):** Load a live isolated `Master/save/session/<id>/000000000N` + Wilson user save into `dst-world` + `dst-lua`; verify tile grid parity (`GetTileAtPoint` across 1,000 random points), `RoadManager:IsOnRoad`, `GroundCreep:OnCreep`, `AreaAware` node IDs/tags, `world_network` clock/season, and `MapExplorer` reveal radius (`30.0u`).
2. **Gate W2 (Synthetic & `DSTCA001` Arena Parity):** Hydrate `val.bin` canonical benchmarks (`bench_open_field`, `bench_ruins_pillar_room`, `bench_labyrinth_web_bridge`) and run `combat_lua_runtime.lua` (`combat_surface_weights.lua`) at 15 Hz through `dst-rl` RPC handlers + Lag-Comp-OFF queue; verify zero Lua errors, zero cheat reads, and record `.dstreplay`.
3. **Gate W3 (Viewer & Diff Verification):** Open `.dstreplay` alongside a live `.jsonl` / `dst-combat-sim` replay in `dst-viewer`; confirm `< 2 ms` scrubber seek, accurate inspector tags/SG/anim/vitals, vector fallback without `.local/textures/`, and optional real KTEX sprite rendering with `.local/textures/`.
4. **Gate W4 (MapUNet Frontier Trials):** Hydrate 100 `.npz` Overworld maps (`map_dataset/surface/val`), run frontier exploration with BOTH `127.0.0.1:8768/predict` and in-Lua `MobileUNet-64`, and verify identical fog-gated input tensors (`TAXONOMY_HASH = 3ad1b680272899b5`) and heatmap rendering in `dst-viewer`.
5. **Gate W5 (Caves, Ruins & Ancient Guardian):** Boot a live `Caves` shard save + `cave_network` (`nightmareclock`, `quaker`) and run `ag_lua_runtime.lua` + `combat_caves_weights.lua` with overlap handoff; diff against `.local/human-demos/run-01.jsonl` in `dst-viewer`.
