# Playing & Recording the Ancient Guardian Arena

This guide explains how to launch the isolated Day 9.74 Ancient Guardian checkpoint
for **100% manual human play** while passively recording high-rate (20 Hz) arena
state and native client RPCs for offline simulator parity and imitation/RL research.

## Prerequisites

1. Install dependencies and the local `dst_mcp` client mod (`0.19.62`+):
   ```powershell
   npm ci
   npm run install:mod
   ```
2. Keep **Lag Compensation OFF** in DST client settings.
3. Ensure the immutable checkpoint exists locally at
   `.local/guardian-fight-checkpoint/dst-dev` (never committed; stays in `.local/`).
4. Make sure no other DST dedicated server or MCP bridge is running on port `8766`.

## Launch a Recorded Session

From the repository root:

```powershell
node scripts/play-arena.mjs --label run-01
```

### Options

| Flag | Default | Purpose |
| --- | --- | --- |
| `--label <name>` | `human-<UTC timestamp>` | Run ID; output writes to `.local/human-demos/<label>.jsonl`. |
| `--hz <5..30>` | `20` | Passive arena snapshot rate (Hz). |
| `--no-obs` | off | Skip automatic OBS start/stop. |
| `--manual-join` | off | Skip auto-joining `127.0.0.1:10999` (join manually from the DST menu). |
| `--no-restore` | off | Skip copying `.local/guardian-fight-checkpoint/dst-dev` into `.local/guardian-fight-01/dst-dev`. |

### Session Lifecycle

1. Copies `.local/guardian-fight-checkpoint/dst-dev` cleanly to
   `.local/guardian-fight-01/dst-dev` (leaving the checkpoint untouched).
2. Starts the local MCP bridge (`127.0.0.1:8766`) and the isolated Master + Caves
   dedicated server.
3. Launches Steam DST if not already connected (if DST is still open at the main
   menu from a prior run, it skips relaunching and reconnects immediately).
4. Arms passive recording via `dst_demo_record` with combat automation **disarmed**
   (`100%` manual control).
5. Optionally starts OBS recording and auto-joins `127.0.0.1:10999`.
6. Prints live 5-second HP / Sanity / AG distance / recorded frame & RPC counters.
7. Press **`Ctrl+C`** in the terminal when finished (win or death) to flush any
   buffered frames, stop OBS, and cleanly save and shut down both shards.

## Camera Rotation & Controls

**You can rotate the camera freely (`Q`/`E`) while playing — it does not affect the
recorded data.**

- DST's `PlayerController` converts WASD directional movement plus the active camera
  heading into **world-space `(x, z)` direction vectors** before calling
  `SendRPCToServer(RPC.DirectWalking, x, z)`.
- Mouse clicks (`LeftClick`, `RightClick`, `DragWalking`) also carry **world-space
  `(x, z)` coordinates** and target entity GUIDs/prefabs.
- Every entity recorded in the 20 Hz frame (`p`, `ag`, `pillars`, `shadows`,
  `tentacles`, `lights`, `loot`) is recorded in the same world-space `(x, z)` frame.

Because both observations and actions are world-space and camera-invariant, a
structured-state simulator/policy does not need camera rotation as a control output.

## Recorded NDJSON Schema

Traces are written locally to `.local/human-demos/<run_id>.jsonl` (mode `0600`,
ignored by Git). Each line is one JSON frame:

- **Frame header**: `recorded_at`, `run_id`, `source` (`"human"` or `"bot"`),
  `session`, `t` (walltime), `sim_t` (DST static clock), `seq`, `lc` (`"in_game"`
  or `"ghost"`), `day`.
- **`p` (player)**: `x`, `z`, `rot`, `hp`, `hun`, `san`, `mv`, `busy`, `atk`,
  `lit`, `lval`, `anim`, `frame`, `hands`, `hands_pct`, `head`, `head_pct`, `body`,
  `hats`, `hambat_pct`, `lantern_pct`, `torch_cnt`, `glow_cnt`, `blue_cnt`,
  `bulb_cnt`, `grass_cnt`, `twigs_cnt`, `skin_cnt`, `phase`.
- **`ag` (Ancient Guardian, when visible within 48u)**: `id`, `x`, `z`, `rot`,
  `anim`, `frame`, `p2` (`shadow_aligned` tag), `atk`, `dead`, `dist`.
- **`pillars`**: array of `pillar_ruins` and `ruins_cavein_obstacle`
  (`id`, `prefab`, `x`, `y`, `z`, `anim`, `barrier`).
- **`shadows`**: array of visible living shadow/nightmare mobs
  (`id`, `prefab`, `x`, `z`, `rot`, `anim`, `frame`, `atk`, `can_hit`).
- **`tentacles`**: array of visible `bigshadowtentacle` / `shadowtentacle` /
  `minotaur_blood_big` (`id`, `prefab`, `x`, `z`, `anim`, `frame`, `atk`).
- **`lights`**: array of ground lanterns, torches, and light flowers
  (`id`, `prefab`, `x`, `z`, `r`).
- **`loot`**: array of Guardian drops and chest (`minotaurchest`, `minotaurhorn`,
  `atrium_key`, thulecite, gems, ruins gear).
- **`rpcs`**: ordered list of native client `SendRPCToServer` calls issued since
  the previous frame (`DirectWalking`, `DragWalking`, `StopWalking`, `LeftClick`,
  `RightClick`, `AttackButton`, `ActionButton`, `MakeRecipeFromMenu`,
  `UseItemFromInvTile`, `DropItemFromInvTile`, `EquipActionItem`, etc.), captured
  through a strictly read-only passthrough hook that re-attaches automatically across
  shard loads.

## Manual MCP Control (Optional)

You can also toggle recording directly on a running bridge without `play-arena.mjs`:

```powershell
node scripts/call.mjs dst_demo_record '{"active":true,"run_id":"my-run","source":"human","hz":20}'
# Inspect live frame/RPC counters:
Invoke-RestMethod http://127.0.0.1:8766/demo/status
# Flush and stop:
node scripts/call.mjs dst_demo_record '{"active":false}'
```
