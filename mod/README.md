# DST MCP Client Mod (`Constant Mind`)

This directory contains the client-only Lua mod (`api_version = 10`, `client_only_mod = true`, Adapter `0.30.0`). It runs inside a standard Don't Starve Together Steam client with **Lag Compensation OFF** and needs no server mod.

You can run it in two ways:
1. **Dev / MCP mode (`npm run install:mod`):** Installs into your local DST `mods/dst_mcp/` folder, polls the local MCP bridge at `http://127.0.0.1:8766/exchange`, and can automatically use local full-size CUDA/PyTorch inference servers (`MapUNet v3` on `:8768`, `dst_native_v1.2` RL on `:8771`).
2. **Standalone Workshop bundle (`npm run build:workshop`):** Strips every MCP and localhost HTTP hook and emits a self-contained zero-network bundle (verified by an automated audit: `0 QueryServer`, `0 127.0.0.1`, `0 localhost`, `0 http://`) with the in-client pure-Lua `MobileUNet-64` map oracle and distilled pure-Lua `dst_native_v1.2` combat policies.

> **Research preview note:** The `dst_native_v1.2` combat models are an early research preview and are **not ready for unattended survival play**. In particular, the distilled pure-Lua `int8` runtime runs a Transformer over the active entity/inventory/recipe token set synchronously on DST's PUC-Rio Lua 5.1.4 main thread — which causes noticeable frame hitches on crowded Overworld screens (~50–105 ms per 10 Hz tick; ~35 ms in sparser Caves/Ruins rooms). Use the local CUDA server (`npm run rl:serve`) for the best quality and responsiveness; a lighter fixed-width pooled/recurrent student architecture is planned for the next iteration.

## What's Inside `mod/scripts/dst_mcp/`

| Module | Role |
| --- | --- |
| `native_rl_host.lua` | Unified `dst_native_v1.2` combat runtime (dual-backend: local CUDA HTTP `:8771` or zero-GC pure-Lua `int8`), 9-verb native RPC dispatcher, passive ambush guard, mob-policy enforcement, dropped-light tracking, and zero-cheat visibility gates. |
| `native_rl_lua_runtime.lua` | Zero-GC PUC-Rio Lua 5.1.4 `int8` inference engine (`0.0000 KB/step` hot loop) running the 3 distilled specialists directly inside the game client. |
| `native_rl_{overworld,caves,ag}_weights.lua` | Distilled pure-Lua `int8` weight tables for Overworld, Caves, and Ancient Guardian. |
| `boss_router.lua` | Client-visible boss & specialist router (selects `ag` around Ancient Guardian, otherwise shard-appropriate `overworld` / `caves`). |
| `ui_combat_hud.lua` | Optional in-game Combat HUD, Quick Settings panel (`O`), and hotkeys (`R` fight/boss, `V` clear hostiles, `X` evade, `K` passive guard). |
| `ui_map_oracle.lua` | Map screen overlay (`N`), top-POI pins, frontier compass arrow, and corner minimap. |
| `map_unet_client.lua`, `map_unet_{surface,caves}.lua` | Sliced pure-Lua `MobileUNet-64` fog-of-war predictor used offline and in Workshop builds. |
| `control.lua` | Manual takeover hook (any keyboard/mouse gameplay input immediately revokes AI control), owner revocation, and mob disposition policy storage. |
| `cooking.lua`, `ruins_actions.lua` | Native crock-pot, campfire/lantern lighting, and Ruins helper actions. |
| `recorder.lua`, `catalog_data.lua` | Passive 20 Hz demo recorder (`dst_demo_record`) and static zero-cheat Build `768999` item metadata fallback. |

## How the Bridge Exchange Works (Dev Mode)

`modmain.lua` starts from `AddGamePostInit` via `TheGlobalInstance:DoStaticPeriodicTask`, so it works from the main menu, through character selection, and while paused. Every `250 ms` it sends one JSON POST to `http://127.0.0.1:8766/exchange` (at most one request in flight) and reads `{ack_seq, command, control}`.

- **Strict client-only observations:** Only client-replicated state, visible entities (`CanEntitySeePoint`), and already-revealed minimap tiles are read. No server internals, hidden HP, or unrevealed tiles are accessed.
- **Confirmed receipts only:** Harvests, crafts, equips, stows, eats, and kills only succeed after client-side confirmation (inventory gain, equipped identity, or replicated death tag). Animations alone never count as completion.
- **Instant manual takeover:** Physical WASD, clicks, Space, F, or hotbar keys immediately revoke active bridge and RL ownership before the native handler runs.
- **Resilient local encounters:** Active combat runs on DST's `updatelooper` / periodic task loop rather than waiting on the `250 ms` bridge poll, and survives temporary MCP transport drops without abandoning Wilson mid-fight.

## Installing & Reloading

```sh
# With DST closed:
npm run install:mod
```

- **macOS:** The installer symlinks source files back to this checkout (restart DST after editing Lua).
- **Windows:** The installer copies files into `mods/dst_mcp/` (re-run `npm run install:mod` and restart DST after editing Lua).
- **Steam Workshop build:** Run `npm run build:workshop` to produce a clean zero-network bundle under `.local/workshop/constant_mind/`.

See the root [README.md](../README.md) and [docs/HANDOFF.md](../docs/HANDOFF.md) for full setup, local CUDA serving (`npm run rl:serve`), and testing commands.
