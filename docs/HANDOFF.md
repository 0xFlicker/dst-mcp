# Unified Handoff & Roadmap: DST MCP + `dst-rust-sim` (`dst_native_v1.2`)

> **Authoritative engineering handoff & next-wave priorities.**
> **Last updated:** January 1, 2027 (Phases 1–5 complete; DST Build `768999` sim / live client `770015`; Adapter `0.30.0`).

---

## 1. Current Verified State

**Active Stack:** Real Steam DST client (`mod/`, Adapter `0.30.0`, Lag Compensation OFF) + Loopback MCP Bridge (`src/`, `54` tools on `:8766`) + Pure MapUNet v3 fog-of-war oracle (`map_model/`, `:8768`) + Headless 30 Hz Rust Build `768999` simulator (`sim/dst-rust-sim/`, `dst_native_v1.2`, `schema_version = 3`, `obs[2347]`) + PyTorch PPO trainer, Lua `int8` distiller, and loopback policy server (`sim/native_train/`, `:8771`) + MLflow/FastAPI training hub (`sim/train_monitor/`, `:8780`) + 2D/2.5D WebGL2 replay viewer (`dst-viewer`).

### Phases 1–5 Completed Summary
1. **Phase 1 (Reward Redesign, Shuffled `T0–T5` Inventories & Authentic AG Shadows):** Implemented relentless Fight-stance timeout parity, kill-tempo DPS scaling, and validated `config/training-inventories.json` slot-shuffled survival clutter in `dst-rl`. Fixed AG Ruins shadow realism (`garden_v6`): removed bogus non-crazy nightmare fissures from the AG room and wired authentic insanity-only `crawlinghorror`/`terrorbeak` spawns with native sanity restore (`+15/+33`) and native quake-pillar teleportation. Triple-gated `allow_locked_test_eval` in `c_abi.rs`/`real_lua_env.rs` and banned it in `ppo.py`.
2. **Phase 2 (GPU Training, Lua Distillation, Live Steam Trials & Locked Test Evals):** Trained and distilled all three `dst_native_v1.2` specialists (`overworld.pt`, `caves.pt`, `ag.pt` + pure-Lua `native_rl_{overworld,caves,ag}_weights.lua`), ran live Windows Steam trials for **Overworld** and **Ancient Guardian** on both CUDA HTTP and pure-Lua backends (Lag Comp OFF; live general **Caves** arena trials remain pending), and ran one-shot locked test evaluations on `test.bin` and 250 episodes sampled with replacement from the 250-room held-out `garden_v6` AG bank.
3. **Phase 3 (Full Live Integration & Standalone Workshop Bundle):** Wired `survival.mjs`, `expedition.mjs`, `labyrinth.mjs`, and `modmain.lua` directly onto `dst_native_rl_mode` + Actor-Side Risk Advisor. Audited zero-network standalone Workshop build (`npm run build:workshop`: `0 QueryServer`, `0 127.0.0.1`, `0 localhost`, `0 http://`).
4. **Phase 4 (Multi-Day Survival Drivers & 2-Pass Save Persistence):** Added dynamic `world.net` drivers (`clock`, `seasons`, `nightmareclock`, `weather`, `caveweather`) and 2-pass `POPULATING` save hydration (`SpawnSaveRecord` → `SetPersistData` → `LoadPostPass` + sandboxed `restore_user_session_lua`) in `dst-sim`.
5. **Phase 5 (Complete Legacy Removal, 2.5D Media & Hugging Face / GitHub Release):** Deleted all retired combat simulators, trainers, viewers, Lua hosts/weights, and legacy HF `combat_rl/*` files + `combat-rl-v2` tag. Published `map-unet-v3` and `native-rl-v1.2` to `0xflicker/dst-mcp-models`, added `scripts/rl-download.mjs`, and rendered 25 fps 2.5D WebGL2 media (`docs/media/native-rl-{overworld,caves,ag}.gif`, `docs/media/dst-viewer-cinema.png`).

---

## 2. Shipped `dst_native_v1.2` Models (Research Preview — Not Survival-Ready)

> **Honest status:** Shipped cleanly as a research preview with full end-to-end local CUDA and pure-Lua execution, **not ready for unattended survival play yet.**

### One-Shot Locked Test Results (`seed = 1500000`, `15 Hz`, `50±20 ms` RTT, Shuffled `T0–T5` Clutter)

| Specialist | Hugging Face (`@native-rl-v1.2`) | Locked Test Bank | Full CUDA (`2.19M` params) | Distilled Pure-Lua `int8` (`186.9k` params) |
| :--- | :--- | :--- | :--- | :--- |
| **Overworld** | `native_rl/overworld.pt` (`5f95656680ad`) + `native_rl_overworld_weights.lua` (`weights_sha256: 89b511b66995`) | `test.bin` (`29` scenarios, `116` eps) | **`86/116` (`74.1%`)** safe wins · `15.5%` clean · `0` Charlie · `38.61` dmg · `14/29` at `100%` | **`85/116` (`73.3%`)** safe wins · `16.4%` clean · `0` Charlie · `37.35` dmg · `15/29` at `100%` · `32/32` standoff |
| **Caves** | `native_rl/caves.pt` (`5c1b4ac03773`) + `native_rl_caves_weights.lua` (`weights_sha256: 8a53dbaf4a55`) | `test.bin` (`22` scenarios, `88` eps) | **`68/88` (`77.3%`)** safe wins (`78.4%` raw) · `27.3%` clean · `9` Charlie · `32.73` dmg · `32/32` standoff | **`69/88` (`78.4%`)** safe wins (`79.5%` raw) · `28.4%` clean · `6` Charlie · `29.98` dmg · `32/32` standoff |
| **Ancient Guardian** | `native_rl/ag.pt` (`5aa537957586`) + `native_rl_ag_weights.lua` (`weights_sha256: 8d070c85b38f`) | `garden_v6` `sealed/val.json` (`250` eps sampled from `250`-room bank) | `1/250` (`0.4%`) safe kill · `32.8%` mean boss depletion · `8` Charlie · `106.23` dmg | `0/250` (`0.0%`) · `5.5%` mean depletion · `49` Charlie · `105.84` dmg |

### Live Steam DST Verification (Adapter `0.30.0`, Lag Compensation OFF)

- **Exact code exercised:** Base commit `9f41153` plus the `native_rl_host.lua` stale-heartbeat & passive-wildlife `ATTACK` fixes and the final distilled `native_rl_{overworld,caves,ag}_weights.lua` bundles (same code committed in the Phase 5 release commit).
- **Overworld (`overworld.pt` + `native_rl_overworld_weights.lua`) — Live-verified:**
  - `spider`: **`0`-hit victory** on both CUDA HTTP (`8.1s`, `195 ms` WSL2 RTT) and pure-Lua (`5.2s`, `61 ms` tick).
  - `spider_warrior` (`2` spiders + `1` warrior): pure-Lua **victory** in `18.0s` (`3` hits, `12` dmg, `625.6` dealt, `37.4` DPS); CUDA HTTP timed out at `121s` (`0` hits taken).
  - `tallbird`: both CUDA HTTP (`326.4` dealt, `31.0s`) and pure-Lua (`571.2` dealt, `28.6s`) died (`10` hits, `150` dmg).
  - Two live-caught bugs fixed and unit-tested in `native_rl_host.lua`: (1) stale bridge heartbeats no longer re-arm an already-completed `activation_id` (even across interleaved local encounters); (2) passive ambient wildlife (`grassgekko`, `crow`, `butterfly`, `rabbit`, `buzzard`) no longer exposes `ATTACK` unless hostile, aggroed, or designated (matched in simulator `sim_bridge.rs`).
- **Ancient Guardian (`ag.pt` + `native_rl_ag_weights.lua`, Day 9.74 Ruins checkpoint) — Live-verified:**
  - CUDA HTTP: survived full `121s` (`392` steps, `21` hits, `132` dmg, `214.5 ms` WSL2 RTT).
  - Pure-Lua: survived full `125.9s` (`1,172` steps, `24` hits, `112` dmg, `35.4 ms` tick).
- **Caves general combat (`caves.pt` + `native_rl_caves_weights.lua`) — Live Steam verification pending:** Verified on locked `test.bin` (`88` eps) and unit/parity tests; live multi-mob Caves shard trials have not yet been executed (the Ruins Labyrinth trial exercised the `ag` specialist, not the general `caves` specialist).
- **Live trace replay conversion verified:** `dst-viewer convert` compressed live Overworld (`63.1×`) and live AG (`79.3×`) `.jsonl` traces into canonical `DSTRPL01` v2 `.dstreplay` + `.rl.jsonl.zst` telemetry.

### Published MapUNet v3 (`0xflicker/dst-mcp-models@map-unet-v3`)
- `surface_unet_v3.pt` (`sha256: 65246a7be87653c4c664299b96c3add85577f86acdfee874aeb52f683f9d433d`, `39,087,121` B, `56` targets, `val_loss = 0.5133`).
- `caves_unet_v3.pt` (`sha256: bb74be580d6b1d4770d70dd59f039dcc15ec9d06032b05513bc0000af8df5c2d`, `39,067,715` B, `42` targets, `val_loss = 0.5701`).
- Provisioned automatically via `npm run map:download` (`scripts/map-download.mjs`).

---

## 3. Next-Wave Priorities (Post-Preview Iteration)

1. **Replace pure-Lua `O(n_tok^2)` Transformer with a fast fixed-width student (`<5 ms/tick`):** Live Steam Overworld trials revealed that running self-attention + `33×33` pairwise spatial bias MLP over `70–89` active tokens synchronously on DST's PUC-Rio Lua 5.1.4 main thread causes `49–105 ms` ticks and visible frame hitches. Distill the `dst_native_v1.2` actor into a fixed-width pooled MLP/GRU student (or top-K pruned entity set `<= 12` tokens) for pure-Lua while keeping the full Transformer on local CUDA.
2. **Eliminate HTTP per-step TCP setup overhead in `serve.py`:** `serve.py` currently closes connections (`Connection: close`), causing `~154–274 ms` RTT across the Windows→WSL2 relay (`~3.5 Hz`). Run `serve.py` natively on Windows CUDA (avoiding the WSL2 relay) and/or enable HTTP keep-alive where `TheSim:QueryServer` supports it.
3. **Train Ancient Guardian to reliable shadow-aware kills:** The `garden_v6` shadow fix restored authentic insanity-only `crawlinghorror`/`terrorbeak` fights, but 96 PPO updates only reached `32.8%` mean boss depletion (`1/250` kill) with `INV_USE`/`INV_DROP`/`INV_APPLY_WORLD` still buried. Next wave should combine multi-stage curriculum (clean boss mastery → shadow-interrupted boss mastery → cluttered Ruins rush kits) with explicit heal/lantern-drop exploration bonuses and longer GPU budgets.
4. **Close remaining Overworld multi-mob weak spots:** `ow_s2_clockwork_trio_hambat` (`0%`), `ow_s2_spider_den_t3` (`0%`), `ow_s2_clockwork_pair` (`25%`), `ow_s2_stand_ground` (`25%`), and live `tallbird` kiting cadence (tuning kite-vs-swing timing under real client RTT).

---

## 4. Operator Invariants & Acceptance Checklist

- **Lag Compensation OFF** always for manual and autonomous play; never enable automatically.
- **Zero-cheat separation:** Actor policies observe strictly client-replicated state (`ZeroCheatView`); training-only privileged critics and evaluator metrics remain structurally isolated (`actor_max_delta == 0.0`).
- **No tactical combat software gates:** Learn combat behavior natively in RL rather than stacking Lua overrides (ambient passive-wildlife `ATTACK` gating mirrors DST's own hostile/aggro targeting rules).
- **Public repository hygiene:** Never commit or push `.local/`, Klei server tokens, game source/assets, personal saves, private human demos, raw logs, or personal hostnames/paths.
- **Client-only Lua invariants:** `api_version = 10`, `client_only_mod = true`, `strict.lua`, `200` top-level local limit per chunk, `json.encode_compliant`, bank-scoped `GetBankHash()` + `IsCurrentAnimation` (no `GetCurrentAnimationName`), standalone Workshop builds must pass zero-HTTP audit (`0 QueryServer`, `0 127.0.0.1`).

### Acceptance Verification Commands
```sh
npm ci && npm test
npm run build:workshop
DST_SCRIPTS_ZIP="$(pwd)/.local/scripts.zip" cargo test --manifest-path sim/dst-rust-sim/Cargo.toml --workspace --offline
.local/venv/bin/python -m unittest discover -s sim/native_train -t . -p "test_*.py"
.local/venv/bin/python -m unittest discover -s sim/train_monitor -t . -p "test_*.py"
```

---

## 5. Key Reference Documents

- [sim/dst-rust-sim/docs/RL_NATIVE_V1_SPEC.md](../sim/dst-rust-sim/docs/RL_NATIVE_V1_SPEC.md) — Locked `dst_native_v1.2` tensor, hash, mask, 9-verb RPC, and C-ABI contract.
- [docs/TRAINING_INVENTORIES.md](TRAINING_INVENTORIES.md) — Tier 0–5 shuffled survival inventory & clutter spec (`config/training-inventories.json`).
- [docs/TRAINING_CURRICULUM_AND_POLICY_SPEC.md](TRAINING_CURRICULUM_AND_POLICY_SPEC.md) — 55-scenario Overworld & Caves curriculum, directives, Risk Advisor, and DPS/damage-taken reward spec.
- [docs/MAP_UNET.md](MAP_UNET.md) — MapUNet v3 architecture, taxonomy, benchmarks, and inference server.
- [sim/dst-rust-sim/docs/research/ARCHITECTURE_SPEC.md](../sim/dst-rust-sim/docs/research/ARCHITECTURE_SPEC.md) & [LIVE_DST_MEASUREMENTS.md](../sim/dst-rust-sim/docs/research/LIVE_DST_MEASUREMENTS.md) — Crate interfaces and Build `768999` server measurements.
