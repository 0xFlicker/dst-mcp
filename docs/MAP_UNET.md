# 1:1 Tile MapUNet: Biome & POI Prediction

Predicts unrevealed biomes, landmarks, and resource locations for both **Overworld (`surface`)** and **Caves (`caves`)** strictly from Wilson's client-revealed fog-of-war minimap and witnessed POIs, then ranks reachable fog frontiers to minimize expected travel time.

No hidden server state is ever exposed to the client or model.

## Architecture & Taxonomy

- **Two shard-specific 1:1 tile UNets** ([`map_model/unet.py`](../map_model/unet.py)): 9.76M-parameter 5-stage Residual UNet (`GroupNorm` + `SiLU`, learned tile vocabulary embedding, 2-layer 2D Transformer global-attention bottleneck, dual biome and POI heads).
- **Exact native tile alignment (`PAD_SIZE = 512`, `TAXONOMY_HASH = 3ad1b680272899b5`):** Uses DST's native `GetTileCoordsAtPoint` transform (`floor(x/4 + 0.5 + W/2)`) with zero resampling or cropping across odd (`425`..`511`) and even (`454`..`512`) map grids.
- **Overworld (`surface`) — 43 targets (17 biomes + 26 POIs):** Includes `biome_pig_king`, `poi_pigking`, `poi_pighouse`, `poi_pigtorch`, `poi_grass`, `poi_gold_rock` (`rock2` only), `poi_boulder_rock`, `poi_twigs` (incl. `twiggytree`), `poi_berrybush`, `poi_reeds`, `poi_beefalo`, `poi_spiderden`, `poi_tallbirdnest`, `poi_beehive`, `poi_walrus_camp`, `poi_cave_entrance`, `poi_wormhole`, `poi_clockworks`, `poi_moonbase`, `poi_glommer`, `poi_dragonfly`, `poi_oasis`, `poi_cactus`, `poi_gravestone`, `poi_resurrectionstone`, and all major biomes.
- **Caves (`caves`) — 38 targets (18 biomes + 20 POIs):** Includes `poi_lightbulb`, `biome_mud`, `poi_glowberry`, `biome_ruins_all`, `biome_labyrinth`, `poi_ancient_altar`, `poi_ancient_guardian`, `poi_lichen`, `poi_cave_banana`, `poi_cave_exit`, `poi_tentacle_pillar`, `poi_monkeybarrel`, `poi_dropperweb`, `poi_rabbithouse`, `poi_spiderhole`, `poi_slurtlehole`, `poi_stalagmite`, `poi_mushtree`, `poi_ruins_clockworks`, `poi_nightmarelight`, `poi_toadstool`, `poi_archive_poi`, and `poi_cave_resources`.
- **Expected-travel-time frontier optimizer** ([`map_model/frontier_planner.py`](../map_model/frontier_planner.py)): Exact 1:1 8-connected geodesic Dijkstra over revealed passable tiles (no corner-cutting, `1.3×` road speed bonus), median fog-floor subtraction (keeping sparse boundary fog blocks eligible), mean+max 4×4 pooling, peak sharpening, and inverse squared total travel cost (`walk + 1.8·d_fog + 12`).

## Setup & Running (Windows PC and macOS)

Trained checkpoints and generated maps stay in ignored `.local/`. `npm run map:*` uses `scripts/map-python.mjs` to auto-select `.local/venv/Scripts/python.exe` (Windows) or `.local/venv/bin/python` (macOS/Linux), or `DST_MAP_PYTHON` if set.

### 1. Python Environment & Dependencies (required for both inference and training)

Both serving pre-trained checkpoints (`npm run map:serve`) and training locally require Python 3.10+ with `torch` and `numpy` installed in `.local/venv` (or an interpreter selected via `DST_MAP_PYTHON`). On Windows PC with an NVIDIA GPU, reuse the existing `.local/venv` configured for CUDA PyTorch or install `torch` + `numpy` into `.local/venv`.

### 2. Reinstall Client Mod `0.19.68` (required for `poi_watch`)

Quit DST, then run:

```powershell
npm ci
npm run install:mod
```

Adapter `0.19.68` adds the `"poi_watch"` capability and dynamic `observation.watched_pois` / `observation.poi_watch` bridge sync without touching `combat.lua`.

### 3. Provision Checkpoints (`.local/map_model/`)

**Recommended — download the pretrained checkpoints from Hugging Face (`0xflicker/dst-mcp-models`, tag `map-unet-v2`):**

```powershell
# Downloads surface_unet.pt + caves_unet.pt (~37 MB each) into .local/map_model/
# with SHA-256 integrity verification (Node >= 22 only, no Hugging Face CLI needed)
npm run map:download
```

**Upgrading from `map-unet-v1` (optional):** Existing checkpoints with differing digests are preserved by default. Back up any locally trained checkpoints first, then choose either an in-place replacement or a separate output directory:

```powershell
# Option A: replace existing checkpoints in .local/map_model/ with map-unet-v2
npm run map:download -- --force
```

```powershell
# Option B (non-destructive): download map-unet-v2 alongside existing checkpoints
npm run map:download -- --out-dir .local/map_model_v2
```

If you choose Option B, start the inference server from that directory instead of plain `npm run map:serve` (which defaults to `.local/map_model`):

```powershell
# Startup command for Option B
npm run map:serve -- --model-dir .local/map_model_v2
```

Options: `--shard surface|caves|both`, `--out-dir <path>`, `--repo <owner/name>`, `--revision <ref>`, `--force`. Existing checkpoints matching the expected SHA-256 are skipped; differing existing files (such as earlier releases like `map-unet-v1` or locally trained models) are preserved unless `--force` is passed. Checkpoints are hosted publicly at [huggingface.co/0xflicker/dst-mcp-models](https://huggingface.co/0xflicker/dst-mcp-models).

Alternatively, **copy** `.local/map_model/surface_unet.pt` and `.local/map_model/caves_unet.pt` manually, or **train / evaluate locally** (CUDA on Windows PC or MPS on Apple Silicon).

#### Provisioning the 10,000-Map Dataset (`.local/map_dataset/`)

For training (`npm run map:train`) or held-out evaluation (`npm run map:eval`), you can either download the published 10,000-map dataset from Hugging Face ([`0xflicker/dst-mcp-map-dataset`](https://huggingface.co/datasets/0xflicker/dst-mcp-map-dataset), tag `map-dataset-v1`, `taxonomy_hash = 3ad1b680272899b5`) or regenerate it locally with `npm run map:generate`. Each `.npz` file stores purely numeric worldgen tensors (`tiles`, bitpacked `roads_packed`/`biomes_packed`, `poi_coords`, `spawn_tiles`) — no Klei source, credentials, or personal saves.

**Download & verify in Windows PowerShell (built-in `curl.exe` + `tar.exe`, no Hugging Face CLI required):**

```powershell
$dest = ".local\map_dataset"
New-Item -ItemType Directory -Force -Path $dest | Out-Null

$base = "https://huggingface.co/datasets/0xflicker/dst-mcp-map-dataset/resolve/map-dataset-v1"
foreach ($f in @("splits.json", "surface.tar", "caves.tar")) {
  curl.exe -fL "$base/$f" -o (Join-Path $dest $f)
  if ($LASTEXITCODE -ne 0) { throw "Download failed for $f" }
}

@{
  "splits.json" = "20167f9815ac9b9d209c77ae1a0c017b7b2de44d7d1d098882c7fb3800ed1765"
  "surface.tar" = "68125f84440118a1c839bf5803ee25621be1a7d5787a521733a97b15d2b590ca"
  "caves.tar"   = "a5f11721c640b67c5266e17e023c4c4036771aefe4267fec7eac1639b14f0efd"
}.GetEnumerator() | ForEach-Object {
  $actual = (Get-FileHash (Join-Path $dest $_.Key) -Algorithm SHA256).Hash.ToLowerInvariant()
  if ($actual -ne $_.Value) { throw "SHA-256 mismatch for $($_.Key): got $actual" }
}

tar -xf "$dest\surface.tar" -C $dest; if ($LASTEXITCODE -ne 0) { throw "Extract failed for surface.tar" }
tar -xf "$dest\caves.tar"   -C $dest; if ($LASTEXITCODE -ne 0) { throw "Extract failed for caves.tar" }
Remove-Item "$dest\surface.tar", "$dest\caves.tar"
```

**Or with the Hugging Face CLI (`hf`, macOS/Linux/Windows):**

```sh
hf download 0xflicker/dst-mcp-map-dataset --repo-type dataset --revision map-dataset-v1 --include "*.tar" --include "splits.json" --local-dir .local/map_dataset
tar -xf .local/map_dataset/surface.tar -C .local/map_dataset
tar -xf .local/map_dataset/caves.tar -C .local/map_dataset
rm .local/map_dataset/surface.tar .local/map_dataset/caves.tar
```

**Or generate from scratch locally and train / evaluate:**

```powershell
# Skip this step if you downloaded .local/map_dataset/ above
# Generate 5,000 Overworld + 5,000 Caves maps offline (set DST_GAME_DIR if Steam is on another drive)
npm run map:generate -- --shard both --count 5000 --workers 12

# Train both 1:1 tile UNets (30 epochs each; auto-selects CUDA/MPS/CPU and BF16 when supported)
npm run map:train -- --shard surface --epochs 30 --batch-size 8 --workers 4
npm run map:train -- --shard caves --epochs 30 --batch-size 8 --workers 4

# Optional: benchmark on 50 held-out test maps
npm run map:eval -- --shard surface --maps 50
npm run map:eval -- --shard caves --maps 50
```

### 4. Start the bridge

With both default checkpoints installed, `npm start` launches the Python service automatically. The bridge reuses an existing service and leaves it running on exit. Start Terminal A first only for manual service management or custom weights.

The development mod sends its selected target to the bridge. Check `http://127.0.0.1:8766/oracle/status` for the acknowledged backend, pending request and errors. HD overlays use the existing full-resolution model on revealed tiles. The HUD displays a reduced heat grid and up to five pins. Biome peaks are separated by 40 tiles, POIs by 18. Multiple peaks can belong to the same forest. Living Tree reuses the forest channel until a tree is observed and keeps showing forest leads. There is no trained tree or forest subtype classifier.

```powershell
# Terminal A — MapUNet loopback server (127.0.0.1:8768, warms up & syncs GPU kernels on boot)
npm run map:serve

# Terminal B — DST MCP bridge (127.0.0.1:8766)
npm start

# Terminal C — Isolated dedicated server
npm run start:game-server
```

Verify readiness at `http://127.0.0.1:8768/health` (confirms `loaded_shards: ["caves", "surface"]`, device, and `taxonomy_hash`). If you downloaded checkpoints to a separate folder (such as `.local/map_model_v2` via Option B above), start Terminal A with `npm run map:serve -- --model-dir .local/map_model_v2` instead of plain `npm run map:serve`. If `map:serve` is stopped or offline, `dst-mcp` falls back cleanly to heuristic exploration without failing tasks.

## Using the MCP Tools in a Live Game Run

### `dst_predict_map`

Queries the loopback UNet server using Wilson's uncapped client-revealed tile map (`RevealedTileMap`) and witnessed POIs (`structures`, `targets`, and `watched_pois`). Supports natural aliases, linked opposite shards (after witnessing a sinkhole/stair crossing), and optional diagnostic PNG heatmaps (`.local/map_model/previews/`).

```json
{
  "targets": ["pig king biome", "pig houses", "gold rocks", "glommer"],
  "top_k": 3,
  "render_png": false
}
```

Caves example:

```json
{
  "targets": ["light bulbs", "mud biome", "glowberries", "the ruins", "ancient pseudo science station", "the ancient guardian"],
  "top_k": 3
}
```

Returns per-target `max_fog_prob`, top-K NMS `peaks` in unrevealed fog (`x`, `z`, `probability`), and `ranked_frontiers` ordered by descending probability-weighted inverse-square travel score (`x`, `z`, `score`, `walk_dist_world`, `est_total_dist_world`, `target_peak_world`, where `score` weighs fog probability mass against travel cost and is distinct from raw `est_total_dist_world`).

### `dst_watch_pois`

Inspects or updates the client mod's dynamic `poi_watch` list (cap 64 prefabs) at runtime without editing or reinstalling Lua. Watched entities are emitted separately under `dst_observe.observation.watched_pois` (never mixed into combat `threats` or resource `targets`), matched for observed-sighting completion by `find_poi`, and fed into `dst_predict_map` as `witnessed_pois` when the prefab belongs to the trained MapUNet taxonomy. Adding an arbitrary custom prefab outside the trained 43 Overworld / 38 Caves taxonomy enables observed sighting matching in `dst_observe` and `find_poi`, not learned fog prediction for that custom prefab.

- **Default Overworld watch set:** `statueglommer`, `moonbase`, `oasislake`, `dragonfly_spawner`, `lava_pond`, `walrus_camp`, `beequeenhive`, `chester_eyebone`, `terrariumchest`, `pigtorch`, `beehive`, `wasphive`, `mermhouse`, `houndmound`, `catcoonden`, `reeds`, `sapling_moon`, `sculpture_rook`, `sculpture_bishop`, `sculpture_knight`.
- **Default Caves watch set:** `tentacle_pillar`, `tentacle_pillar_atrium`, `toadstool_cap`, `archive_orchestrina_main`, `archive_moon_statue`, `archive_switch`, `ruins_statue_head`, `ruins_statue_mage`, `rabbithouse`, `spiderhole`, `slurtlehole`, `mushtree_moon`, `reeds`.

```json
{"mode": "get"}
{"mode": "add", "prefabs": ["mandrake_planted", "stagehand"]}
{"mode": "remove", "prefabs": ["reeds"]}
{"mode": "reset"}
```

### `find_poi` Goal & Automatic Exploration Steering

Delegate a targeted search via `dst_plan` or `dst_task_start`:

```json
{"goal": {"type": "find_poi", "target": "pig_king"}}
{"goal": {"type": "find_poi", "target": "glommer"}}
{"goal": {"type": "find_poi", "target": "ancient_altar"}}
{"goal": {"type": "find_poi", "target": "chester_eyebone"}}
```

- Supports the client-observable biome/POI target subset defined in `FIND_POI_SPECS` (`src/map-predictor.mjs` — e.g. `pig_king`, `pig_king_biome`, `glommer`, `moonbase`, `oasis`, `dragonfly`, `pighouse`, `gold_rocks`, `swamp`, `light_bulbs`, `mud_biome`, `glowberries`, `the_ruins`, `labyrinth`, `ancient_altar`, `ancient_guardian`) **plus** any explicitly watched custom prefab added via `dst_watch_pois` (wait-synchronized with Lua's echoed `observation.poi_watch`; custom prefabs outside the trained taxonomy use observed sighting matching without learned fog predictions). In contrast, `dst_predict_map` supports learned predictions across the full 43 Overworld / 38 Caves model taxonomy (including non-`find_poi` channels such as `biome_lunar_island` and `biome_atrium`).
- Active `find_poi` prefabs are prioritized at the front of the 64-entry watch list so they are never truncated.
- Ordinary `gather`, `scout`, and `hunt` goals also receive non-blocking need-scoped MapUNet frontier bonuses inside `src/survival.mjs` (`explore()`), while urgent food/light/combat safety detours remain unaffected by unrelated predictions.

## Held-Out Benchmark Summary (`map-unet-v2`, 69/70-Epoch MPS Checkpoints)

Trained on `4,490` Overworld + `4,470` Caves maps (`4,990` / `4,966` valid `<=512` maps after filtering 44 worldgen outliers): initial 30-epoch runs selected best checkpoints at Overworld `epoch 29` and Caves `epoch 30`, followed by 40 warm-cosine-restart polishing epochs each (`batch_size=2 × grad_accum=4`, `lr=6e-4 → 3e-5`, best checkpoints at Overworld `ep 69` and Caves `ep 70`). Evaluated strictly on unseen held-out test maps (`100` maps for fog localization, `50` maps per shard for strict revealed-only 120-step travel-time benchmark):

| Shard | Target POI | Test Peak Dist (`top-1` / `top-3`) | 50-Map Find Rate (Baseline → UNet v2) | Paired Travel Saved |
| :--- | :--- | :---: | :---: | :---: |
| Overworld | `poi_pigking` | `114.6t` / `88.5t` | `7/50` (14%) → **`38/50` (76%, 5.4×)** | — (`+12 pp` vs `v1` 64%; baseline only found 7 nearby spawns) |
| Overworld | `poi_oasis` | `103.0t` / `76.3t` | `8/50` (16%) → **`30/50` (60%, 3.8×)** | **`+61.9%`** (`832.1t → 316.7t`, up from `+50.7%` in `v1`) |
| Overworld | `poi_pighouse` | `23.1t` / `10.0t` | `40/50` (80%) → **`49/50` (98%)** | **`+38.8%`** (`303.9t → 185.9t`) |
| Overworld | `poi_gold_rock` | `18.4t` / `8.4t` | `48/50` (96%) → **`50/50` (100%)** | **`+35.5%`** (`292.3t → 188.4t`, up from `+30.1%` in `v1`) |
| Caves | `poi_ancient_altar` | `51.0t` / `32.1t` | `0/50` (0%) → **`29/50` (58%)** | — (`+12 pp` vs `v1` 46%; baseline `0/50`) |
| Caves | `poi_ancient_guardian` | `126.6t` / `102.2t` | `0/50` (0%) → **`4/50` (8%, 2× vs `v1`)** | — (baseline `0/50` in 120 steps) |
| Caves | `poi_glowberry` | `18.5t` / `7.5t` | `29/50` (58%) → **`36/50` (72%)** | **`+73.7%`** (`636.7t → 167.4t`, up from `+72.3%` in `v1`) |
| Caves | `poi_lightbulb` | `5.1t` / `1.7t` | `50/50` (100%) → **`50/50` (100%)** | **`+92.3%`** (`0.8t → 0.1t`) |
