<div align="center">
  <img src="assets/workshop/preview.jpg" alt="DST MCP Emblem" width="152" />
  <h1>DST MCP</h1>
  <p>
    <strong>An AI stack that plays the real Don't Starve Together Steam client through native RPCs</strong> — with a 1:1 fog-of-war neural map oracle, a headless Rust engine running unmodified game Lua, and unified <code>dst_native_v1.2</code> RL combat policies.
  </p>
  <p>
    <img src="https://img.shields.io/badge/DST_Build-768999-2b2b2b?style=flat-square" alt="DST Build 768999" />
    <img src="https://img.shields.io/badge/Adapter-0.30.0-4338ca?style=flat-square" alt="Adapter 0.30.0" />
    <img src="https://img.shields.io/badge/Lag_Compensation-OFF-b45309?style=flat-square" alt="Lag Compensation OFF" />
    <img src="https://img.shields.io/badge/Policy_Contract-Zero--Cheat_Client--Only-15803d?style=flat-square" alt="Zero-Cheat Client-Only" />
    <a href="https://huggingface.co/0xflicker/dst-mcp-models"><img src="https://img.shields.io/badge/Hugging_Face-Models-eab308?style=flat-square" alt="Hugging Face Models" /></a>
  </p>
  <p>
    <a href="#architecture">Architecture</a> ·
    <a href="#native-rl-combat-research-preview">Native RL Combat</a> ·
    <a href="#mapunet-v3--fog-of-war-oracle">MapUNet v3</a> ·
    <a href="#headless-rust-engine--replays">Rust Engine &amp; Replays</a> ·
    <a href="#quick-start">Quick Start</a> ·
    <a href="#mcp-tools">MCP Tools</a> ·
    <a href="#repository-layout">Docs</a>
  </p>
</div>

---

Wilson runs inside an ordinary **Steam client** talking to an isolated local dedicated server. No server mods, no hidden mob HP, no peeking behind fog of war, and **Lag Compensation stays OFF**. Any keyboard or mouse gameplay input immediately takes control back from the AI.

> **Current status:** `MapUNet v3` and the MCP bridge are solid for live exploration and survival automation. The unified **`dst_native_v1.2` combat models are an early research preview — not ready for unattended survival play yet.** In particular, the distilled pure-Lua `int8` Transformer runs synchronously on DST's PUC-Rio Lua 5.1.4 main thread and causes noticeable frame hitches on crowded Overworld screens (`~50–105 ms` per 10 Hz tick), and the Ancient Guardian specialist is an early shadow-aware checkpoint that rarely finishes a full kill. Use the local CUDA policy server (`npm run rl:serve`) when experimenting.

## Architecture

```mermaid
flowchart LR
    subgraph Live ["Live Steam Stack (Lag Comp OFF)"]
        Agent["MCP Agent / CLI"] <-->|"HTTP :8766/mcp"| Bridge["Node.js Bridge · 54 Tools"]
        Bridge <-->|"JSON :8766/exchange"| Mod["Lua Mod · Adapter 0.30.0"]
        Mod <-->|"Native RPCs"| DST["Steam DST Client"]
        DST <-->|"127.0.0.1:10999"| Server["Local Dedicated Server"]
        Bridge <-->|"Fog + POIs :8768"| MapUNet["MapUNet v3 · 1:1 UNet"]
        Mod <-->|"Full CUDA :8771 (or pure-Lua int8)"| PolicySrv["serve.py · dst_native_v1.2"]
    end

    subgraph Sim ["Offline Simulator & Telemetry"]
        RustSim["dst-rust-sim · Build 768999 Lua"] -->|"Zero-copy SHM · 24.7k sps"| RL["PyTorch PPO · dst_native_v1.2"]
        RustSim -->|"DSTRPL01 + KTEX"| Viewer["dst-viewer 2D/2.5D & train_monitor"]
    end

    RL -.->|"CUDA .pt + distilled Lua int8"| Mod
```

---

## Native RL Combat (Research Preview)

All legacy combat stacks (`combat_v2`, `sim/dst-combat-sim`, `sim/dst-ag-sim`) have been retired. Overworld, Caves, and Ancient Guardian now share one client-only contract (`dst_native_v1.2`, `obs[2347]`, 9 GUID-addressed native verbs, 5 planner directives) trained directly against unmodified Build `768999` Lua inside `dst-rust-sim` with shuffled `T0–T5` cluttered survival inventories.

<table>
  <tr>
    <td align="center" width="33%">
      <img src="docs/media/native-rl-overworld.gif" alt="2.5D WebGL2 replay of Wilson dodging a charging Clockwork Rook" width="100%" /><br />
      <strong>Overworld</strong> — Clockwork Rook charge dodge
    </td>
    <td align="center" width="33%">
      <img src="docs/media/native-rl-caves.gif" alt="2.5D WebGL2 replay of Wilson dropping a lantern and fighting Damaged Clockworks in the Ruins" width="100%" /><br />
      <strong>Caves Ruins</strong> — Lantern drop + Damaged Clockworks
    </td>
    <td align="center" width="33%">
      <img src="docs/media/native-rl-ag.gif" alt="2.5D WebGL2 replay of Wilson baiting Ancient Guardian into a Ruins pillar stun and countering with a Ham Bat" width="100%" /><br />
      <strong>Ancient Guardian</strong> — Pillar-crash stun &amp; counter
    </td>
  </tr>
</table>

### One-Shot Locked Test Benchmarks

Evaluated once on held-out test banks (`seed = 1500000`, `15 Hz`, `50±20 ms` RTT, shuffled `T0–T5` inventories). Full CUDA models have `2.19M` actor params (`d_model=192`, 3 layers, 6 heads, `GRU-256`); distilled pure-Lua models use `186.9k` `int8`-quantized params (`d_model=64`, 1 layer, 4 heads, `GRU-96`, `~315 KB` `.lua` bundle, `0 KB/step` GC):

| Specialist | Locked Test Split | Full CUDA (`.pt`) | Distilled Pure-Lua (`int8`) | Honest Assessment |
| :--- | :--- | :---: | :---: | :--- |
| **Overworld** | `test.bin` (`29` scenarios, `116` eps) | **`86/116` (`74.1%`)** safe wins · `15.5%` clean · `0` Charlie · `38.6` dmg | **`85/116` (`73.3%`)** safe wins · `16.4%` clean · `0` Charlie · `37.4` dmg | `14–15/29` scenarios at `100%`; still loses `clockwork_trio_hambat` & `spider_den_t3` |
| **Caves** | `test.bin` (`22` scenarios, `88` eps) | **`68/88` (`77.3%`)** safe wins (`78.4%` raw) · `27.3%` clean · `32.7` dmg | **`69/88` (`78.4%`)** safe wins (`79.5%` raw) · `28.4%` clean · `30.0` dmg | `10–11/22` scenarios at `100%`, `32/32` standoff, `0` scenarios at `0%` |
| **Ancient Guardian** | `garden_v6` `sealed/val.json` (`250` eps sampled from `250`-room bank) | `1/250` (`0.4%`) kill · `32.8%` mean boss depletion · `8` Charlie | `0/250` (`0.0%`) · `5.5%` mean depletion · `49` Charlie | Early shadow-aware preview (`crawlinghorror`/`terrorbeak` on insanity); far from reliable kills |

### Live Steam DST Trials (Adapter `0.30.0`, Lag Compensation OFF)

Verified directly in a live Steam client against an isolated dedicated server on both backends:
- **Overworld:** Clean `0`-hit wins against `spider` on both CUDA (`8.1s`) and pure-Lua (`5.2s`); pure-Lua cleared `spider_warrior` (`2` spiders + `1` warrior) in `18.0s` taking `12` dmg (`3` hits, `37.4` DPS); both backends died to `tallbird` (`10` hits, `150` dmg).
- **Ancient Guardian (Day 9.74 Ruins checkpoint):** Both CUDA (`392` steps, `21` hits, `132` dmg) and pure-Lua (`1,172` steps, `24` hits, `112` dmg) survived the full `120s` live trial window, without finishing a kill.
- **Why pure-Lua lags in-game:** Running a full `O(n_tok^2)` Transformer + `33×33` spatial bias MLP synchronously inside DST's PUC-Rio Lua 5.1.4 main loop takes `~49–105 ms` per 10 Hz tick on cluttered Overworld screens (`~35 ms` in sparser Ruins rooms). Replacing the pure-Lua student with a lightweight fixed-width pooled/recurrent architecture is next on the roadmap.

```sh
# Pull verified dst_native_v1.2 CUDA checkpoints from Hugging Face (0xflicker/dst-mcp-models@native-rl-v1.2)
npm run rl:download

# Serve full-size models locally on 127.0.0.1:8771 (CUDA / MPS / CPU)
npm run rl:serve
```

---

## MapUNet v3 — Fog-of-War Oracle

Two `9.76M`-parameter 1:1 native-tile Residual UNets (`surface`: **56** targets — 22 biomes + 34 POIs; `caves`: **42** targets — 21 biomes + 21 POIs), trained on 10,000 offline DST worlds, predict unrevealed biomes and landmarks strictly from Wilson's revealed minimap and witnessed POIs, then rank reachable fog frontiers by geodesic Dijkstra expected travel time (`1.3×` road speed).

Each side-by-side clip runs on an unseen held-out test map, synchronized by real tiles walked (`Baseline` nearest-frontier search on the left vs. live `MapUNet` fog heatmap + travel-time-guided search on the right):

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/media/map-unet-pigking.gif" alt="Overworld Pig King — Baseline vs MapUNet" width="100%" /><br />
      <strong>Overworld · Pig King</strong> — <code>24% → 72%</code> find rate (<code>3.0×</code>)
    </td>
    <td align="center" width="50%">
      <img src="docs/media/map-unet-ancient-altar.gif" alt="Caves Ancient Pseudoscience Station — Baseline vs MapUNet" width="100%" /><br />
      <strong>Caves · Ancient Altar</strong> — <code>4% → 62%</code> find rate (<code>15.5×</code>, <code>-51.5%</code> travel)
    </td>
  </tr>
</table>

Held-out **50-map benchmarks** per shard (`map-unet-v3`, strict revealed-only fog of war):

| Shard | Target | Find Rate (Baseline → UNet v3) | Paired Travel Δ |
| :--- | :--- | :---: | :---: |
| Overworld | `poi_pigking` | `24%` → **`72%`** (`3.0×`) | **`-5.9%`** |
| Overworld | `poi_gold_rock` / `poi_pighouse` | `96%` → **`100%`** / `82%` → **`98%`** | **`-19.7%`** / **`-22.9%`** |
| Overworld | `poi_livingtree` / `poi_junkyard` / `poi_terrarium` | `39%` → **`86%`** / `28%` → **`82%`** / `24%` → **`74%`** | `2.2×` / `2.9×` / `3.1×` |
| Overworld | `poi_mandrake` | `30%` → **`78%`** (`2.6×`) | — |
| Caves | `poi_ancient_altar` / `poi_labyrinth_gateway` | `4%` → **`62%`** (`15.5×`) / `4%` → **`43%`** (`10.5×`) | **`-51.5%`** / `0` leakage |
| Caves | `poi_ancient_guardian` | `2%` → **`20%`** (`10.0×`) | — |
| Caves | `poi_toadstool` / `poi_glowberry` | `36%` → **`74%`** / `62%` → **`82%`** | **`-21.0%`** / **`-65.4%`** |

Press **N** on the in-game map screen to toggle the HUD overlay (**HD** = full local v3 server on `:8768`; standalone Workshop builds fall back to the bundled pure-Lua `MobileUNet-64`). Full taxonomy and training commands: [docs/MAP_UNET.md](docs/MAP_UNET.md).

---

## Headless Rust Engine & Replays

### Full-Game Headless Simulator (`sim/dst-rust-sim/`, Build `768999`)

A 10-crate offline Rust workspace (plus vendored patched LuaJIT 2.1 `LJ_MAX_UPVAL=120`, PUC Lua 5.1.5, and optional C++ Bullet3) that runs **unmodified gameplay Lua** from your local `scripts.zip` at 30 Hz with tick-exact parity against live dedicated-server recordings:

- **Live Parity (`G1–G5`):** Overworld survival, Spider combat, arbitrary live Overworld/Caves saves (full 2-pass `POPULATING` hydration + `world.net` multi-day clock/seasons/weather/nightmareclock), Ancient Guardian leap/pillar stun (`FastDst` and `Bullet3`), authentic insanity-only Ruins shadows (`crawlinghorror`/`terrorbeak`), and Caves arenas.
- **Zero-Copy Throughput:** **`24,757 sps`** multi-process `MpSimPool` SHM (`48` envs / `12` workers, Apple Silicon); **`1,059–1,444 sps`** end-to-end CUDA-Graph PPO.
- **Strict Zero-Cheat Isolation:** Privileged critic tensors (`priv_obs[528]`) are structurally separated from the policy and checked by an adversarial `$0` truth gate (`actor_max_delta == 0.0`).

### 2D Tactical & 2.5D WebGL2 Replay Viewer (`dst-viewer`)

Zero-dependency Rust + HTML5 viewer reading compact `DSTRPL01` v2 streams and paired `.rl.jsonl.zst` telemetry (`35 µs` seek; converts live Steam `.jsonl` traces at `63×–79×` compression via `dst-viewer convert`). Supports crisp vector fallback or real local Steam KTEX textures (`npm run viewer:extract-assets`) and headless MP4/GIF export (`scripts/export-cinematic.mjs`).

<div align="center">
  <img src="docs/media/dst-viewer-cinema.png" alt="dst-viewer 2.5D WebGL2 cinematic replay with RL Policy Intent and Risk Advisor HUD" width="100%" /><br />
  <sub>2.5D WebGL2 cinematic view with real local Steam textures, extruded terrain/pillars, live <code>RL POLICY INTENT</code> vector/verb overlay, and Actor-Side Risk Advisor cards.</sub>
</div>

### Multi-Host Training Hub (`sim/train_monitor`)

MLflow 3.x + SQLite WAL + FastAPI hub (`:8780` UI / `:8781` token-authenticated ingest) with `uPlot` multi-run learning curves, 55-scenario tier scorecards, checkpoint-vs-checkpoint diffs, and embedded `dst-viewer` replay recording.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/media/train-monitor-dashboard.png" alt="dst-mcp Training Monitor — fleet cards, learning curves, PPO losses, and split timers" width="100%" /><br />
      <strong>Fleet &amp; Curves</strong> — Multi-host runs, validation curves, PPO losses, and step timers
    </td>
    <td align="center" width="50%">
      <img src="docs/media/train-monitor-scorecard.png" alt="dst-mcp Training Monitor — 55-Scenario Scorecard with verb census and standoff audit" width="100%" /><br />
      <strong>55-Scenario Scorecard</strong> — Verb census, standoff audit, PFSP weights, and replay links
    </td>
  </tr>
</table>

---

## Quick Start

### 1. Live Steam Client + MCP Bridge

Requires **Steam + Don't Starve Together**, **Node.js 22+**, and a free [Klei server token](https://accounts.klei.com/account/game/servers?game=DontStarveTogether) stored locally in gitignored `.local/`.

```sh
# 1. Install dependencies and scaffold an isolated local server cluster
npm ci
npm run setup:game-server           # add -- --caves for Surface + Caves
# Paste your single-line Klei token into:
#   .local/dst-dev/AgentDev/cluster_token.txt

# 2. With DST closed, install only the owned dst_mcp client mod
npm run install:mod                 # set DST_GAME_DIR if Steam is in a custom library

# 3. Optional: pull verified MapUNet v3 and dst_native_v1.2 CUDA checkpoints
npm run map:download
npm run rl:download

# 4. Optional prerequisites for local Python/CUDA servers (map:serve / rl:serve):
#    Install Python 3.10+ with PyTorch & NumPy in .local/venv (or set DST_MAP_PYTHON),
#    and for rl:serve build the native C-ABI encoder library:
#      cargo build --manifest-path sim/dst-rust-sim/Cargo.toml --release -p dst-rl --offline

# 5. Start the MCP bridge, local RL policy server (optional), and isolated server
npm start                           # MCP :8766 (auto-starts MapUNet v3 :8768 if weights exist)
npm run rl:serve                    # Local CUDA/MPS/CPU dst_native_v1.2 policy server :8771
npm run start:game-server           # Ctrl-C saves cleanly via c_shutdown(true)
```

Launch DST through Steam to the main menu (keep **Lag Compensation OFF**), then drive Wilson with any MCP client or the bundled CLI:

```sh
npm run call -- list
npm run call -- dst_observe
npm run call -- dst_join
npm run call -- dst_play_start '{"until_day":8}'
```

<details>
<summary><strong>Platform notes (Windows, macOS, Workshop build, OBS recording)</strong></summary>

- **Custom Steam library:** Set `DST_GAME_DIR` in every terminal running setup/server/install scripts (`$env:DST_GAME_DIR = "D:\SteamLibrary\steamapps\common\Don't Starve Together"` on PowerShell).
- **Separate experiment worlds:** Set `DST_STORAGE_ROOT` to an unused path under `.local/` for `setup:game-server` and `start:game-server` so existing saves stay untouched.
- **Windows vs. macOS mod install:** Windows copies files (rerun `npm run install:mod` after editing Lua, then restart DST); macOS links source files back to the checkout.
- **Standalone Steam Workshop build:** Run `npm run build:workshop` to produce a zero-network bundle under `.local/workshop/constant_mind/` (automatically audited for `0 QueryServer`, `0 127.0.0.1`, `0 http://`).
- **Human expedition recording:** Run `npm run record` alongside `npm start` and OBS, type `sync` + Enter when recording starts, and `stop` when finished.

</details>

### 2. Headless Rust Simulator, PPO Trainer & Replay Viewer

```sh
# Node.js + Lua bridge test suite (reads scripts/json.lua in-memory from local DST install)
npm test

# Headless Rust simulator (offline workspace tests + $0 adversarial zero-cheat truth gate)
cd sim/dst-rust-sim
cargo test --workspace --offline
cargo build --release -p dst-viewer -p dst-rl -p dst-sim --offline
./target/release/dst-sim-cli truth-gate

# Train a dst_native_v1.2 policy (CUDA / MPS / CPU)
cd ../..
.local/venv/bin/python -m sim.native_train.ppo \
  --shard caves --stage full --total-steps 4000000 \
  --num-envs 48 --num-workers 12 --compile --grad-accum-steps 2 \
  --out-dir .local/native_train/cv_run

# Launch the MLflow + uPlot training monitor (:8780 UI / :8781 ingest)
.local/venv/bin/python -m sim.train_monitor.server --port 8780

# Open the 2D/2.5D HTML5 replay viewer (:8770; run npm run viewer:extract-assets first for local textures)
sim/dst-rust-sim/target/release/dst-viewer serve --dir .local/native_train/operator_replays --assets-dir .local/textures --port 8770
```

---

## MCP Tools

The bridge exposes **54 loopback tools** at `http://127.0.0.1:8766/mcp`. One native action executes at a time and returns an ID polled via `dst_action_status` (up to `30s` wait with early-wake triggers). Harvests, crafts, kills, and fuel transfers require verified client-side receipts — an animation alone never counts as completion.

<details>
<summary><strong>Expand tool summary (54 tools across 6 categories)</strong></summary>

| Category | Tools |
| :--- | :--- |
| **Observe & Map** | `dst_observe`, `dst_map`, `dst_predict_map`, `dst_watch_pois`, `dst_set_interests`, `dst_recipes`, `dst_mob_catalog`, `dst_viewer_map`, `dst_viewer_camera` |
| **Session & Autonomy** | `dst_join`, `dst_select_character`, `dst_plan`, `dst_task_start`, `dst_task_status`, `dst_play_start`, `dst_play_status`, `dst_stop`, `dst_action_status` |
| **Movement & Travel** | `dst_move_to`, `dst_cave_travel`, `dst_wormhole_travel`, `dst_follow_cave_edge` |
| **Gather, Craft & Items** | `dst_harvest`, `dst_work`, `dst_open_tumbleweed`, `dst_loot_container`, `dst_craft`, `dst_precraft`, `dst_equip`, `dst_unequip`, `dst_drop_item`, `dst_beard_transfer`, `dst_eat` |
| **Light, Cooking & Combat** | `dst_drop_light`, `dst_refuel_lantern`, `dst_toss_torch`, `dst_ignite`, `dst_cook_meatballs`, `dst_cook_meat`, `dst_cook_green_cap`, `dst_cook_blue_cap`, `dst_attack`, `dst_native_rl_mode`, `dst_set_mob_policy`, `dst_play_pan_flute`, `dst_feed_beefalo` |
| **Recording & Telemetry** | `dst_demo_record`, `dst_expedition_mark`, `dst_log_decision`, `dst_record_start`, `dst_record_status`, `dst_record_stop`, `dst_capture_incident`, `dst_snapshot_latest` |

</details>

---

## Repository Layout

| Path | What lives there |
| :--- | :--- |
| [src/](src/) | Loopback MCP server (`server.mjs`), bridge state machine (`bridge.mjs`), 54 tools (`tools.mjs`), survival & labyrinth planners |
| [mod/](mod/) | Client-only Lua mod (Adapter `0.30.0`), native RPCs, Map Oracle HUD, unified `dst_native_v1.2` combat host & pure-Lua runtime ([mod/README.md](mod/README.md)) |
| [map_model/](map_model/) | Offline worldgen dataset generator, 1:1 tile MapUNet v3, Dijkstra frontier ranker, `:8768` inference server ([docs/MAP_UNET.md](docs/MAP_UNET.md)) |
| [sim/dst-rust-sim/](sim/dst-rust-sim/) | 10-crate headless Rust Build `768999` simulator, `libdst_rl` C-ABI `MpSimPool`, `dst-viewer` ([sim/dst-rust-sim/README.md](sim/dst-rust-sim/README.md)) |
| [sim/native_train/](sim/native_train/) & [sim/train_monitor/](sim/train_monitor/) | `dst_native_v1.2` PPO trainer, Lua distillation exporter, loopback CUDA server (`serve.py`), Behavior Runner, and MLflow/uPlot training hub |
| [docs/HANDOFF.md](docs/HANDOFF.md) | Engineering status, locked test & live trial evidence, and next-stage priorities |
| [sim/dst-rust-sim/docs/RL_NATIVE_V1_SPEC.md](sim/dst-rust-sim/docs/RL_NATIVE_V1_SPEC.md) | Locked `dst_native_v1.2` observation, hash, mask, and 9-verb RPC contract |
| [docs/TRAINING_CURRICULUM_AND_POLICY_SPEC.md](docs/TRAINING_CURRICULUM_AND_POLICY_SPEC.md) | 55-scenario Overworld & Caves curriculum, directives, and Risk Advisor spec |
| [docs/TRAINING_INVENTORIES.md](docs/TRAINING_INVENTORIES.md) | Tier 0–5 shuffled cluttered survival inventory spec (`config/training-inventories.json`) |
| [docs/SURVIVAL.md](docs/SURVIVAL.md) · [docs/PLAY_ARENA.md](docs/PLAY_ARENA.md) · [docs/ANCIENT-GUARDIAN-EXPEDITION.md](docs/ANCIENT-GUARDIAN-EXPEDITION.md) | Live survival controller, manual 20 Hz arena demos, and Ruins expedition workflow |
| [GAME_ONTOLOGY.md](GAME_ONTOLOGY.md) · [AGENTS.md](AGENTS.md) | Research contract, contributor rules, and sanitized live evidence (`validation.*.json`) |

---

## Ground Rules

- **Zero hidden state:** Policies and planners read only client-replicated observations and revealed fog-of-war tiles. Training-only privileged critics are structurally isolated and verified by an adversarial `$0` truth gate (`actor_max_delta == 0.0`).
- **Clean repository:** No Klei game source, `scripts.zip`, textures, saves, recordings, or tokens are committed. Runtime artifacts live strictly in gitignored `.local/`.
- **Independent research:** Not affiliated with or endorsed by Klei Entertainment.
