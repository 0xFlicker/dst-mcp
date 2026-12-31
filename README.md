<div align="center">
  <img src="assets/workshop/preview.jpg" alt="DST MCP Emblem" width="152" />
  <h1>DST MCP</h1>
  <p>
    <strong>An AI stack that plays the real Don't Starve Together Steam client through native RPCs</strong>—paired with a 1:1 fog-of-war neural map oracle and a headless Rust runtime executing unmodified game Lua for RL.
  </p>
  <p>
    <img src="https://img.shields.io/badge/DST_Build-768999-2b2b2b?style=flat-square" alt="DST Build 768999" />
    <img src="https://img.shields.io/badge/Lag_Compensation-OFF-b45309?style=flat-square" alt="Lag Compensation OFF" />
    <img src="https://img.shields.io/badge/Policy_Contract-Zero--Cheat_Client--Only-15803d?style=flat-square" alt="Zero-Cheat Client-Only" />
    <img src="https://img.shields.io/badge/Stack-Node_22%2B_%7C_Rust_%7C_PyTorch_%7C_Lua-1d4ed8?style=flat-square" alt="Stack: Node 22+, Rust, PyTorch, Lua" />
    <a href="https://huggingface.co/0xflicker/dst-mcp-models"><img src="https://img.shields.io/badge/Hugging_Face-Models-eab308?style=flat-square" alt="Hugging Face Models" /></a>
  </p>
  <p>
    <a href="#architecture">Architecture</a> ·
    <a href="#mapunet-v3--fog-of-war-oracle">MapUNet v3</a> ·
    <a href="#headless-rust-simulator--native-rl">Rust Sim &amp; RL</a> ·
    <a href="#replay-engine--training-monitor">Replay &amp; Monitor</a> ·
    <a href="#quick-start">Quick Start</a> ·
    <a href="#mcp-tools">MCP Tools</a> ·
    <a href="#repository--docs">Docs</a>
  </p>
</div>

---

Wilson runs inside an ordinary **Steam client** talking to an isolated local dedicated server. No server cheats, no spawned items, no hidden mob HP, no peeking behind fog of war, and **Lag Compensation stays OFF**. Manual keyboard or mouse input revokes AI control immediately.

## Architecture

```mermaid
flowchart LR
    subgraph Live ["Live Steam Stack (Lag Comp OFF)"]
        Agent["MCP Agent / CLI"] <-->|"HTTP :8766/mcp"| Bridge["Node.js Bridge · 55 Tools"]
        Bridge <-->|"JSON :8766/exchange"| Mod["Lua Mod · Adapter 0.29.0"]
        Mod <-->|"Native RPCs"| DST["Steam DST Client"]
        DST <-->|"127.0.0.1:10999"| Server["Local Dedicated Server"]
        Bridge <-->|"Fog + POIs :8768"| MapUNet["MapUNet v3 · 1:1 UNet"]
    end

    subgraph Sim ["Headless Training & Telemetry"]
        RustSim["dst-rust-sim · Build 768999 Lua"] -->|"Zero-copy SHM · 24.7k sps"| RL["PyTorch PPO · dst_native_v1.2"]
        RustSim -->|"DSTRPL01 + KTEX"| Viewer["dst-viewer & train_monitor"]
    end

    RL -.->|"Zero-cheat client weights"| Mod
```

---

## MapUNet v3 — Fog-of-War Oracle

Two 9.76M-parameter 1:1 native-tile Residual UNets (`surface`: **56** targets — 22 biomes + 34 POIs; `caves`: **42** targets — 21 biomes + 21 POIs), trained on 10,000 offline DST worlds, infer hidden biomes and landmarks strictly from Wilson's revealed minimap and witnessed POIs, then rank reachable fog frontiers by geodesic Dijkstra expected travel time (`1.3×` road speed).

Each side-by-side clip runs on an **unseen held-out test map**, synchronized by real tiles walked (`Baseline` nearest-frontier search on the left vs. live `MapUNet` fog heatmap + travel-time-guided search on the right):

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
| Caves | `poi_ancient_altar` / `poi_labyrinth_gateway` | `4%` → **`62%`** (`15.5×`) / `4%` → **`43%`** (`10.5×`) | **`-51.5%`** / `0` input leakage |
| Caves | `poi_toadstool` / `poi_glowberry` | `36%` → **`74%`** / `62%` → **`82%`** | **`-21.0%`** / **`-65.4%`** |

Press **N** on the in-game map screen to toggle the HUD overlay (**HD** = full local v3 server on `:8768`; standalone Workshop builds fall back cleanly to the in-client model). Full taxonomy, training commands, and checkpoint hashes: [docs/MAP_UNET.md](docs/MAP_UNET.md).

---

## Headless Rust Simulator & Native RL

### Full-Game Headless Engine (`sim/dst-rust-sim/`, Build `768999`)

A 10-crate offline Rust workspace (+ vendored patched LuaJIT 2.1 `LJ_MAX_UPVAL=120` & PUC Lua 5.1.5 + optional C++ Bullet3) that runs **unmodified gameplay Lua** directly from the operator's local `scripts.zip` at 30 Hz with tick-exact parity against live dedicated-server recordings.

| Component | Verified Specification & Measurements |
| :--- | :--- |
| **Live Parity (`G1–G5`)** | Tick-exact match vs. Build `768999` dedicated server: Overworld survival, Spider combat, Live saves (`13.6k` / `10.3k` ents), Ancient Guardian leap/pillar stun (`FastDst` & `Bullet3`), and Caves arenas. `122` hydrated prefabs + `12` child FX; hot-spawned mobs matching live server uptime. |
| **Throughput** | **`24,757 sps`** real-Lua multi-process zero-copy SHM (`48` envs / `12` workers, Apple M5 Max); **`1,059–1,444 sps`** end-to-end CUDA-Graph PPO on WSL2 RTX 3070 + i9-9900K (`19.4s` 56-lane `val.bin` eval). |
| **Native RL (`dst_native_v1.2`)** | `9` GUID-addressed native verbs (`NONE`, `WORLD_PRIMARY/SECONDARY`, `INV_EQUIP/USE/DROP`, `INV_APPLY_INV/WORLD`, `CRAFT`), `34u` zero-cheat `ZeroCheatView` (incl. `spore_moon` hazard radius & arming cues), `5` planner directives (`FightClear`, `TargetMobs`, `StandGround`, `EvadeEscape`, `ForageSurvive`), Actor-Side Risk Advisor, asymmetric privileged `HL-Gauss` critic, Wilson Torch Toss (`wilson_torch_7`), portable-light recovery gate. |
| **Curriculum & Progress** | `55` scenarios (`29` Overworld + `22` Caves + `4` base; `T0_BARE`–`T4_RUINS` randomized kits, `train/val/test` arena banks). Held-out `val.bin` Stage A on RTX 3070: **`100.0%`** Caves (`cv_v1_2_stage_a`, `1.73` hits, `7/11` tiers) and **`83.9%`** Overworld (`ow_v1_2_stage_a`, `5/14` tiers); Caves Full (`cv_v1_2_full`) active. Live pure-Lua `combat_v2 r8`: **`83.8%`** Surface `CORE53`, **`85.1%`** Caves `ALL42`, **`9/11`** live Steam Surface wins. |

### Ancient Guardian Combat RL (`GRU-256`)

A `3.97 MiB` recurrent `GRU-256` Actor-Critic policy (`combat_rl/ancient_guardian/gru256_v12_r11.pt`) trained via CTDE PPO against the 30 Hz Rust Ancient Guardian simulator (`sim/dst-ag-sim`) under `150–250ms` Lag Comp OFF latency from strictly client-visible 196-float observations.

<div align="center">
  <img src="docs/media/ag-rl-r11-win.gif" alt="Ancient Guardian Solo Win — GRU-256 RL (r11, seed 10015)" width="480" /><br />
  <sub>HTML5 replay verifier on held-out <code>Spiders=ON</code> seed <code>10015</code> (<code>200ms</code> RTT, <code>397.0s</code>, <code>74/150</code> HP left, <code>1</code> AG hit, <code>4</code> shadow kills, <code>ChestOpened</code>).</sub>
</div>

- **Held-out simulator (`n=200`, `200ms` RTT, Day 9.74 kit):** **`42.5%` ChestOpened / `46.0%` AG Kill** (**`47.0%` Spiders=ON Win / `50.0%` ON Kill**, `8,679` mean dmg; `ScriptedBaseline` scores **`0.0%`**).
- **Live Steam DST (Windows, Lag Comp OFF):** Consistently reaches Phase 2 with pillar-baited stuns, dark-window lantern drop/pickup cycles, 2-step helmet crafting, and zero Charlie deaths (up to `~7.9k–9.4k` est. dmg; **0 live RL kills yet**).

```sh
hf download 0xflicker/dst-mcp-models combat_rl/ancient_guardian/gru256_v12_r11.pt --local-dir .local/hf_models
python -m sim.train.eval --agent .local/hf_models/combat_rl/ancient_guardian/gru256_v12_r11.pt --split test --max-seeds 100
```

---

## Replay Engine & Training Monitor

### HTML5 Tactical Replay & Diff Engine (`dst-viewer`)

Zero-dependency Rust + HTML5 Canvas replay viewer reading binary `DSTRPL01` v2 streams and paired `.rl.jsonl` telemetry (`35µs` random-access tick seek). Runs standalone with crisp tactical vector fallback or real local Steam KTEX textures (`npm run viewer:extract-assets`).

<div align="center">
  <img src="docs/media/dst-viewer-replay.png" alt="dst-viewer HTML5 replay of Wilson dodging Damaged Rook, Bishop, and Knight around a dropped lantern in the Caves Ruins" width="100%" /><br />
  <sub><code>cv_ruins_clockwork_chasm</code> (Caves Ruins): Wilson dodging a charging Damaged Rook hitbox around a dropped lantern, with 8-ray clearance/light/web sensors, 9-verb policy compass, vitals/inventory HUD, and reward/value/entropy sparklines.</sub>
</div>

### Multi-Host Training Hub & 55-Scenario Scorecard (`sim/train_monitor`)

Cross-host RL telemetry hub (Mac / WSL2 / Colab via token-authenticated Tailscale Funnel ingest on `:8781`, UI on `:8780`) backed by **MLflow 3.x** + SQLite WAL, `uPlot` multi-run learning curves, per-scenario PFSP tier scorecards, checkpoint-vs-checkpoint split diffs, and embedded `dst-viewer` on-demand recording.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/media/train-monitor-dashboard.png" alt="dst-mcp Training Monitor — multi-run fleet cards, validation curves to 100%, PPO losses, KL/entropy, and throughput timers" width="100%" /><br />
      <strong>Fleet &amp; Curves</strong> — <code>cv_v1_2_stage_a</code> hitting <code>100.0%</code> held-out <code>val.bin</code> win rate alongside PPO losses, KL/entropy, and split timers
    </td>
    <td align="center" width="50%">
      <img src="docs/media/train-monitor-scorecard.png" alt="dst-mcp Training Monitor — 55-Scenario Scorecard with verb census, standoff check, and per-scenario tier pass/fail matrix" width="100%" /><br />
      <strong>55-Scenario Scorecard</strong> — Verb census, standoff audit, PFSP weights, tier gates, and one-click replay recording
    </td>
  </tr>
</table>

- **OBS Expedition Recording:** `npm run record` captures passive 20 Hz human/AI state + spoken sync markers to `.local/human-demos/`; drop recordings into [scripts/replay.html](scripts/replay.html) or render chaptered highlight cuts with [scripts/reel/README.md](scripts/reel/README.md).

---

## Quick Start

### 1. Live Steam Client + MCP Bridge

Requires **Steam + Don't Starve Together**, **Node.js 22+**, and a free [Klei server token](https://accounts.klei.com/account/game/servers?game=DontStarveTogether) (kept locally in gitignored `.local/`).

```sh
# 1. Install dependencies and scaffold an isolated local server cluster
npm ci
npm run setup:game-server           # add -- --caves for Surface + Caves
# Paste your single-line Klei token into:
#   .local/dst-dev/AgentDev/cluster_token.txt

# 2. With DST closed, install only the owned dst_mcp client mod
npm run install:mod                 # set DST_GAME_DIR if Steam is in a custom library

# 3. Start the MCP bridge and isolated dedicated server (two terminals)
npm start                           # MCP: http://127.0.0.1:8766/mcp  (auto-starts MapUNet :8768 if v3 weights exist)
npm run start:game-server           # Ctrl-C saves cleanly via c_shutdown(true)
```

Launch DST through Steam to the main menu (keep **Lag Compensation OFF**), then drive Wilson with any MCP client or the bundled SDK CLI:

```sh
npm run call -- list
npm run call -- dst_observe
npm run call -- dst_join
npm run call -- dst_play_start '{"until_day":8}'
```

<details>
<summary><strong>Platform notes (Windows PowerShell, macOS Apple Silicon, custom worlds)</strong></summary>

- **Custom Steam library:** Set `DST_GAME_DIR` in every terminal that runs setup/server/install scripts (`$env:DST_GAME_DIR = "D:\SteamLibrary\steamapps\common\Don't Starve Together"` on PowerShell).
- **Separate experiment worlds:** Set `DST_STORAGE_ROOT` to an unused path under `.local/` for both `setup:game-server` and `start:game-server` so existing saves stay untouched.
- **Windows vs. macOS mod install:** Windows copies files (rerun `npm run install:mod` after editing Lua, then restart DST); macOS links source files back to the checkout (DST runs under Rosetta on Apple Silicon).
- **Human expedition recording:** Run `npm run record` alongside `npm start` and OBS, type `sync` + Enter when recording starts, and `stop` when finished.

</details>

### 2. Headless Rust Simulator, PPO Trainer, Monitor & Replay Viewer

```sh
# Node.js + Lua bridge test suite (reads scripts/json.lua in-memory from local DST install)
npm test

# Headless Rust simulator (offline workspace tests + $0 adversarial zero-cheat truth gate)
cd sim/dst-rust-sim
cargo test --workspace --offline
cargo build --release -p dst-viewer -p dst-rl -p dst-sim --offline
./target/release/dst-sim-cli truth-gate

# Train a dst_native_v1.2 policy (CUDA / MPS / CPU; pairs with pueue for multi-run queues)
cd ../..
.local/venv/bin/python -m sim.native_train.ppo \
  --shard caves --stage stage_a --total-steps 4000000 \
  --num-envs 48 --num-workers 12 --compile --grad-accum-steps 2 \
  --out-dir .local/native_train/cv_v1_2_stage_a

# Launch the MLflow + uPlot training monitor (:8780 UI / :8781 ingest)
.local/venv/bin/python -m sim.train_monitor.server --port 8780

# Open the HTML5 replay & diff viewer (:8770; add --assets-dir .local/textures after viewer:extract-assets)
sim/dst-rust-sim/target/release/dst-viewer serve --dir .local/native_train/operator_replays --port 8770
```

---

## MCP Tools

The bridge exposes **55 loopback tools** at `http://127.0.0.1:8766/mcp`. One native action executes at a time; actions return an ID polled via `dst_action_status` (up to `30s` wait with early-wake triggers). Harvests, crafts, kills, and fuel transfers require verified client-side receipts—an animation alone never counts as success.

<details>
<summary><strong>Expand tool summary (55 tools across 6 categories)</strong></summary>

| Category | Tools |
| :--- | :--- |
| **Observe & Map** | `dst_observe`, `dst_map`, `dst_predict_map`, `dst_watch_pois`, `dst_set_interests`, `dst_recipes`, `dst_mob_catalog`, `dst_viewer_map`, `dst_viewer_camera` |
| **Session & Autonomy** | `dst_join`, `dst_select_character`, `dst_plan`, `dst_task_start`, `dst_task_status`, `dst_play_start`, `dst_play_status`, `dst_stop`, `dst_action_status` |
| **Movement & Travel** | `dst_move_to`, `dst_cave_travel`, `dst_wormhole_travel`, `dst_follow_cave_edge` |
| **Gather, Craft & Items** | `dst_harvest`, `dst_work`, `dst_open_tumbleweed`, `dst_loot_container`, `dst_craft`, `dst_precraft`, `dst_equip`, `dst_unequip`, `dst_drop_item`, `dst_beard_transfer`, `dst_eat` |
| **Light, Cooking & Combat** | `dst_drop_light`, `dst_refuel_lantern`, `dst_toss_torch`, `dst_ignite`, `dst_cook_meatballs`, `dst_cook_meat`, `dst_cook_green_cap`, `dst_cook_blue_cap`, `dst_attack`, `dst_combat_mode`, `dst_rl_policy`, `dst_set_mob_policy`, `dst_play_pan_flute`, `dst_feed_beefalo` |
| **Recording & Telemetry** | `dst_demo_record`, `dst_expedition_mark`, `dst_log_decision`, `dst_record_start`, `dst_record_status`, `dst_record_stop`, `dst_capture_incident`, `dst_snapshot_latest` |

</details>

---

## Repository & Docs

| Path | What lives there |
| :--- | :--- |
| [src/](src/) | Loopback MCP server (`server.mjs`), bridge state machine (`bridge.mjs`), 55 tools (`tools.mjs`), survival & labyrinth planners |
| [mod/](mod/) | Client-only Lua mod (Adapter `0.29.0`), native RPCs, in-client HUD Map Oracle & pure-Lua combat runtime ([mod/README.md](mod/README.md)) |
| [map_model/](map_model/) | Offline worldgen dataset generator, 1:1 tile MapUNet v3, Dijkstra frontier ranker, `:8768` inference server ([docs/MAP_UNET.md](docs/MAP_UNET.md)) |
| [sim/dst-rust-sim/](sim/dst-rust-sim/) | 10-crate headless Rust Build `768999` simulator, `libdst_rl` C-ABI `MpSimPool`, `dst-viewer` ([sim/dst-rust-sim/README.md](sim/dst-rust-sim/README.md)) |
| [sim/native_train/](sim/native_train/) & [sim/train_monitor/](sim/train_monitor/) | `dst_native_v1.2` PyTorch PPO trainer, Behavior Runner, and MLflow/uPlot/FastAPI training hub |
| [docs/HANDOFF.md](docs/HANDOFF.md) | Authoritative engineering status, benchmarks, parity gates, and active training roadmap |
| [sim/dst-rust-sim/docs/RL_NATIVE_V1_SPEC.md](sim/dst-rust-sim/docs/RL_NATIVE_V1_SPEC.md) | Locked `dst_native_v1.2` observation, hash, mask, and 9-verb RPC contract |
| [docs/TRAINING_CURRICULUM_AND_POLICY_SPEC.md](docs/TRAINING_CURRICULUM_AND_POLICY_SPEC.md) | 55-scenario Overworld & Caves curriculum, external directives, and Actor-Side Risk Advisor spec |
| [docs/SURVIVAL.md](docs/SURVIVAL.md) · [docs/PLAY_ARENA.md](docs/PLAY_ARENA.md) · [docs/ANCIENT-GUARDIAN-EXPEDITION.md](docs/ANCIENT-GUARDIAN-EXPEDITION.md) | Live survival controller, manual 20 Hz arena demos, and Guardian expedition workflow (`config/guardian-opening.json`) |
| [GAME_ONTOLOGY.md](GAME_ONTOLOGY.md) · [AGENTS.md](AGENTS.md) | Research contract, contributor rules, and sanitized live evidence (`validation.*.json`) |

---

## Ground Rules

- **Zero hidden state:** Policies and planners read only client-replicated observations and revealed fog-of-war tiles. Training-only privileged critics are structurally isolated and verified by an adversarial `$0` truth gate (`actor_max_delta == 0.0`).
- **Clean repository:** No Klei game source, `scripts.zip`, textures, saves, recordings, or tokens are committed. Runtime artifacts live strictly in gitignored `.local/`.
- **Independent research:** Not affiliated with or endorsed by Klei Entertainment.
