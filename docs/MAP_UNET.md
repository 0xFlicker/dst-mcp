# 1:1 Tile MapUNet v3: Biome & POI Prediction

Predicts unrevealed biomes, landmarks, forest sub-types, passable Labyrinth approaches, and resource locations for both **Overworld (`surface`)** and **Caves (`caves`)** strictly from Wilson's client-revealed fog-of-war minimap and witnessed POIs, then ranks reachable fog frontiers to minimize expected travel time.

No hidden server state is ever exposed to the client or model.

## Architecture & Taxonomy (Pure MapUNet v3)

- **Two shard-specific 1:1 tile UNets** ([`map_model/unet.py`](../map_model/unet.py), [`map_model/v3/taxonomy.py`](../map_model/v3/taxonomy.py)): 9.76M-parameter 5-stage Residual UNet (`[32, 64, 128, 192, 256]`, `GroupNorm` + `SiLU`, learned tile vocabulary embedding, 2-layer 2D Transformer global-attention bottleneck, dual biome and POI heads).
- **Exact native tile alignment (`FORMAT_VERSION = 3`, `PAD_SIZE = 512`, `TAXONOMY_HASH_V3 = f45853067b132027`):** Uses DST's native `GetTileCoordsAtPoint` transform (`floor(x/4 + 0.5 + W/2)`) with zero resampling or cropping across odd (`425`..`511`) and even (`454`..`512`) map grids. `map_model/serve.py` enforces pure v3 checkpoints (`format_version == 3`, `taxonomy_hash == f45853067b132027`, `pad_size == 512`) and rejects legacy v2 checkpoints.
- **Overworld (`surface`) — 56 targets (22 biomes + 34 POIs, `cont_channels = 40`):**
  - **Biomes (22):** Splits evergreen forests cleanly into `biome_moonstone_forest` (*Forest hunters*), `biome_mandrake_forest` (*For a nice walk*), `biome_pig_village` (*Befriend the pigs* w/ mini-swamp), `biome_triple_mactusk` (*The hunters*), `biome_forest_all`, and room-level `biome_deep_forest` (`DeepForest`/`CrappyDeepForest`/`SpiderForest`), plus `biome_pig_king`, `biome_deciduous_other`, `biome_rocky_gold`, `biome_savanna`, `biome_swamp`, `biome_dragonfly_desert`, `biome_oasis_desert`, `biome_bees`, `biome_spider_quarry`, `biome_mosaic_meadow`, `biome_lunar_island`, `biome_ocean_waterlogged` (tile `208`), `biome_ocean_coastal`, `biome_ocean_deep`, and `biome_land_passable`.
  - **POIs (34):** Dedicated `poi_livingtree`, `poi_mandrake`, `poi_junkyard` (`junk_pile_big` / Scrappy Werepig), `poi_terrarium` (`terrariumchest`), exploratory ocean POIs (`poi_crabking`, `poi_pearl`, `poi_moon_quay`, `poi_mangroves`), plus `poi_pigking`, `poi_pighouse`, `poi_pigtorch`, `poi_grass`, `poi_gold_rock` (`rock2` only), `poi_boulder_rock`, `poi_twigs` (incl. `twiggytree`), `poi_berrybush`, `poi_reeds`, `poi_trees_evergreen`, `poi_trees_deciduous`, `poi_beefalo`, `poi_spiderden`, `poi_tallbirdnest`, `poi_beehive`, `poi_walrus_camp`, `poi_cave_entrance`, `poi_wormhole`, `poi_clockworks`, `poi_moonbase`, `poi_glommer`, `poi_dragonfly`, `poi_oasis`, `poi_cactus`, `poi_gravestone`, and `poi_resurrectionstone`.
- **Caves (`caves`) — 42 targets (21 biomes + 21 POIs, `cont_channels = 27`):**
  - **Biomes (21):** Adds passable-connectivity `biome_labyrinth_approach` (captures both 4-column `LabyrinthEntrance` and non-standard passable bridges while excluding impassable chasm rims) and splits `biome_toadstool_mud` (`ToadStoolTask1/3`) and `biome_toadstool_cave` (`ToadStoolTask2`) cleanly out of `biome_cave_swamp_bunny`, alongside `biome_mud`, `biome_ruins_all`, `biome_ruins_wilds`, `biome_ruins_village`, `biome_ruins_military`, `biome_ruins_sacred`, `biome_labyrinth`, `biome_atrium`, `biome_blue_mushtree`, `biome_green_mushtree`, `biome_red_mushtree`, `biome_lunar_grotto`, `biome_archive`, `biome_bat_cave`, `biome_rocky_spillagmite`, `biome_sinkhole_forest`, and `biome_land_passable`.
  - **POIs (21):** Adds `poi_labyrinth_gateway` (passable gateway centroid into `TheLabyrinth`; listed in `DERIVED_ONLY_POIS` so it is supervised on output ONLY and strictly zeroed on input to prevent train-to-live leakage), alongside `poi_lightbulb`, `poi_glowberry`, `poi_ancient_altar`, `poi_ancient_guardian`, `poi_lichen`, `poi_cave_banana`, `poi_cave_exit`, `poi_tentacle_pillar`, `poi_monkeybarrel`, `poi_dropperweb`, `poi_rabbithouse`, `poi_spiderhole`, `poi_slurtlehole`, `poi_stalagmite`, `poi_mushtree`, `poi_ruins_clockworks`, `poi_nightmarelight`, `poi_toadstool`, `poi_archive_poi`, and `poi_cave_resources`.
- **Expected-travel-time frontier optimizer** ([`map_model/frontier_planner.py`](../map_model/frontier_planner.py)): Exact 1:1 8-connected geodesic Dijkstra over revealed passable tiles (no corner-cutting, `1.3×` road speed bonus), median fog-floor subtraction, mean+max 4×4 pooling, peak sharpening, and inverse squared total travel cost (`walk + 1.8·d_fog + 12`).

## Setup & Running (Windows PC and macOS)

Trained checkpoints and generated maps stay in ignored `.local/`. `npm run map:*` uses `scripts/map-python.mjs` to auto-select `.local/venv/Scripts/python.exe` (Windows) or `.local/venv/bin/python` (macOS/Linux), or `DST_MAP_PYTHON` if set.

### 1. Python Environment & Client Mod

Both serving (`npm run map:serve`) and training require Python 3.10+ with `torch` and `numpy` in `.local/venv` (or `DST_MAP_PYTHON`). Reinstall the client mod (`Adapter 0.29.0+` includes the full v3 HUD Map Oracle catalog in `mod/scripts/dst_mcp/ui_map_oracle.lua`) with DST closed:

```powershell
npm ci
npm run install:mod
```

### 2. Provision MapUNet v3 Checkpoints (`.local/map_model/v3/`)

`map_model/serve.py` and `src/oracle.mjs` default to:
- `.local/map_model/v3/surface_unet_v3.pt` (`39,087,121` B, SHA-256 `65246a7be87653c4c664299b96c3add85577f86acdfee874aeb52f683f9d433d`)
- `.local/map_model/v3/caves_unet_v3.pt` (`39,067,715` B, SHA-256 `bb74be580d6b1d4770d70dd59f039dcc15ec9d06032b05513bc0000af8df5c2d`)

> **Hugging Face note:** `npm run map:download` (`scripts/map-download.mjs`) currently still references the published v2 release (`map-unet-v2`) until v3 weights are uploaded to Hugging Face. Until then, provision `.local/map_model/v3/{surface,caves}_unet_v3.pt` locally or train them via `map_model/v3/` below.

#### Generating & Training v3 From Scratch Locally

```powershell
# Generate 5,000 Overworld + 5,000 Caves v3 maps offline (saves seeds.jsonl; set DST_GAME_DIR if needed)
.\.local\venv\Scripts\python.exe -m map_model.v3.generate --shard both --count 5000 --workers 12 --out-dir .local/map_dataset_v3

# Train both 1:1 tile v3 UNets (30 epochs each; auto-selects CUDA/MPS/CPU)
.\.local\venv\Scripts\python.exe -m map_model.v3.train --shard surface --data-dir .local/map_dataset_v3 --out-dir .local/map_model/v3 --epochs 30
.\.local\venv\Scripts\python.exe -m map_model.v3.train --shard caves --data-dir .local/map_dataset_v3 --out-dir .local/map_model/v3 --epochs 30

# Evaluate held-out 50-map travel-time benchmarks & verify taxonomy/leakage invariants
.\.local\venv\Scripts\python.exe -m map_model.v3.eval_travel --shard surface --data-dir .local/map_dataset_v3 --ckpt .local/map_model/v3/surface_unet_v3.pt --maps 50
.\.local\venv\Scripts\python.exe -m map_model.v3.eval_travel --shard caves --data-dir .local/map_dataset_v3 --ckpt .local/map_model/v3/caves_unet_v3.pt --maps 50
.\.local\venv\Scripts\python.exe -m map_model.v3.verify_v3
```

### 3. Start the Bridge & MapUNet Server

With both default v3 checkpoints in `.local/map_model/v3/`, `npm start` launches `map_model.serve` (`127.0.0.1:8768`) automatically and reuses an existing healthy instance. Start Terminal A first only for manual service management or a custom `--model-dir`:

```powershell
# Terminal A — Pure MapUNet v3 loopback server (127.0.0.1:8768)
npm run map:serve

# Terminal B — DST MCP bridge (127.0.0.1:8766)
npm start

# Terminal C — Isolated dedicated server
npm run start:game-server
```

Verify readiness at `http://127.0.0.1:8768/health` (confirms `format_version: 3`, `taxonomy_hash: "f45853067b132027"`, `loaded_shards: ["caves", "surface"]`, and device). In-game, press **N** on the map screen to toggle the HUD Map Oracle; **HD** indicates full v3 predictions (including direct `poi_livingtree`, forest subtypes, `poi_labyrinth_gateway`, and Toadstool splits rather than the retired v2 forest proxy). HUD overlay polls (`oracleOverlay: true`) never overwrite `dst_observe`'s `map_guidance`. Standalone Steam Workshop builds fall back cleanly to the client-side model on channels supported offline.

## Using the MCP Tools in a Live Game Run

### `dst_predict_map`

Queries the loopback MapUNet v3 server using Wilson's uncapped client-revealed tile map (`RevealedTileMap`) and witnessed POIs (`structures`, `targets`, and `watched_pois`). Supports natural aliases across all **56 Overworld** and **42 Caves** v3 channels, linked opposite shards (after witnessing a sinkhole/stair crossing), and optional diagnostic PNG heatmaps (`.local/map_model/previews/`).

```json
{
  "targets": ["pig king", "pig houses", "gold rocks", "living tree", "junkyard", "terrarium"],
  "top_k": 3,
  "render_png": false
}
```

Caves example:

```json
{
  "targets": ["light bulbs", "glowberries", "labyrinth gateway", "ancient altar", "ancient guardian", "toadstool"],
  "top_k": 3
}
```

Returns per-target `max_fog_prob`, top-K NMS `peaks` in unrevealed fog (`x`, `z`, `probability`), and `ranked_frontiers` ordered by descending probability-weighted inverse-square travel score (`x`, `z`, `score`, `walk_dist_world`, `est_total_dist_world`, `target_peak_world`).

### `dst_watch_pois` & `find_poi`

- `dst_watch_pois` inspects or dynamically updates the client mod's `poi_watch` list (cap 64 prefabs) at runtime (`get`/`add`/`remove`/`replace`/`reset`). Default watch sets cover key v3 Surface landmarks (`livingtree`, `mandrake_planted`, `junk_pile_big`, `terrariumchest`, `statueglommer`, `moonbase`, `oasislake`, `dragonfly_spawner`, `walrus_camp`, ocean landmarks, etc.) and Caves landmarks (`toadstool_cap`, `tentacle_pillar`, `archive_*`, `ruins_statue_*`, `rabbithouse`, `spiderhole`, `slurtlehole`, `mushtree_moon`).
- `find_poi` goals (`dst_plan` / `dst_task_start`) support all client-observable v3 targets (e.g., `pig_king`, `living_tree`, `mandrake`, `junkyard`, `terrarium`, `pighouse`, `gold_rocks`, `labyrinth_gateway`, `ancient_altar`, `ancient_guardian`, `toadstool`, `glowberries`, `light_bulbs`) plus any custom watched prefab. Ordinary `gather`, `scout`, and `hunt` goals also receive non-blocking MapUNet frontier bonuses inside `src/survival.mjs`.

## Held-Out Benchmark Summary (`map-unet-v3`, 30-Epoch Checkpoints)

Trained on `5,000` Overworld + `5,000` Caves v3 worlds (`format_version = 3`, `taxonomy_hash = f45853067b132027`, best validation checkpoints at Overworld `ep 29` `val_loss = 0.5133` and Caves `ep 30` `val_loss = 0.5701`). Evaluated on **50 unseen held-out test maps per shard** under strict revealed-only fog-of-war:

| Shard | Target POI | 50-Map Find Rate (Baseline → UNet v3) | Paired Travel Saved |
| :--- | :--- | :---: | :---: |
| Overworld | `poi_pigking` | `12/50` (24%) → **`36/50` (72%, 3.0×)** | **`+5.9%`** (`581.0t → 546.7t`) |
| Overworld | `poi_gold_rock` | `48/50` (96%) → **`50/50` (100%)** | **`+19.7%`** (`273.3t → 219.5t`) |
| Overworld | `poi_pighouse` | `41/50` (82%) → **`49/50` (98%)** | **`+22.9%`** (`229.0t → 176.7t`) |
| Overworld | `poi_livingtree` | `17/44` (39%) → **`38/44` (86%, 2.2×)** | `-1.5%` on 16 easy paired maps |
| Overworld | `poi_junkyard` | `14/50` (28%) → **`41/50` (82%, 2.9×)** | `+0.6%` on 13 easy paired maps |
| Overworld | `poi_terrarium` | `12/50` (24%) → **`37/50` (74%, 3.1×)** | — (baseline only found 12 nearby spawns) |
| Overworld | `poi_mandrake` | `15/50` (30%) → **`39/50` (78%, 2.6×)** | — (baseline only found 15 nearby spawns) |
| Caves | `poi_labyrinth_gateway` | `2/49` (4%) → **`21/49` (43%, 10.5×)** | — (derived passable gateway, 0 input leakage) |
| Caves | `poi_ancient_guardian` | `1/50` (2%) → **`10/50` (20%, 10.0×)** | — (baseline `1/50`) |
| Caves | `poi_ancient_altar` | `2/50` (4%) → **`31/50` (62%, 15.5×)** | **`+51.5%`** (`1042.3t → 505.7t`) |
| Caves | `poi_toadstool` | `18/50` (36%) → **`37/50` (74%, 2.1×)** | **`+21.0%`** (`529.8t → 418.5t`) |
| Caves | `poi_glowberry` | `31/50` (62%) → **`41/50` (82%)** | **`+65.4%`** (`519.3t → 179.6t`) |
| Caves | `poi_lightbulb` | `50/50` (100%) → **`50/50` (100%)** | `0.0t → 0.0t` |
