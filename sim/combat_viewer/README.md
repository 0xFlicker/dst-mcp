# DST General RL Combat — Visual Replay & Parity Verifier (`sim/combat_viewer`)

Zero-dependency local HTML5 2D Canvas replay & parity viewer built strictly against the frozen `combat_v1` contract in [COMBAT_ONTOLOGY.md](../../docs/COMBAT_ONTOLOGY.md).

## Quick Start

Open `sim/combat_viewer/index.html` directly in any modern browser (`file://` or a local static server — zero CDN links, zero build steps):

- **Instant Demo:** Opens directly into an embedded **Sim vs Live** side-by-side Ruins encounter (`bishop_nightmare`, `rook_nightmare` obstacle shatter, `ruinsnightmare` horn pincers, `firehound` `houndfire`, `spider_spitter`, `spider_hider` shell, `slurper` head-attach + `0t` `DETACH_HEAD`, `monkey_nightmare` Pan Flute sleep vs `frankenpig` Pan Flute immunity, `worm` burrow).
- **40-Species Gallery:** Click **40-Species Gallery** in the top bar to inspect all 40 species (`0..39`), all 18 hazard kinds (`0..17`), all 7 obstacle kinds (`0..6`), and all animation state badges on one `64×64` map.
- **Load Replays:** Drag-and-drop or click **Open** on either pane (Left / Right) to load:
  1. Rust simulator `.json` exports (`format: "dst_combat_sim_replay"`) from `sim/dst-combat-sim`.
  2. Live `combat_rl` / `demo_rec` `.jsonl` traces (paired `{ req, resp, rpcs }` or flat live frame snapshots).

## Controls & Overlays

- **Layout:** `Side-by-Side`, `Single (Left)`, `Single (Right)`.
- **Playback & Scrubbing (`< 2 ms`):** `Space` play/pause, `←`/`→` step 1 frame, `Shift+←`/`→` step 10 frames, `0.25×–8×` speed, clickable event markers + **Jump** buttons (`Hit`, `Kill`, `Verb`), `Wheel` zoom, `Drag` pan, `F` fit camera.
- **Toggles:** `Sync time`, `Link cam`, `16-Ray clr16`, `Lights/Dark`, `Move/Targets`, `Trails`, `Slots`, `Sim HP (Hidden)` (explicitly stamped **`SIM GROUND TRUTH HP — HIDDEN FROM ACTOR`** when present in sim exports; strictly absent in live frames), and **Legend** drawer.
- **Hover Inspector:** Hover any mob, hazard, or obstacle to inspect slot index, species/kind ID, coordinates, distance to Wilson, unified anim state + elapsed timer, flags, and (sim-only) debug HP.

---

## Expected Simulator Replay JSON Schema (`dst_combat_sim_replay`)

Aligned with `docs/COMBAT_ONTOLOGY.md` (`combat_v1`) and `DSTCA001` v1 arena grids so `sim/dst-combat-sim/src/replay.rs` can serialize directly with `fmt::Write`:

```json
{
  "format": "dst_combat_sim_replay",
  "schema_version": "combat_v1",
  "label": "scenario_seed_42",
  "scenario": "caves_ruins_mix",
  "scenario_id": 12,
  "seed": 42,
  "rtt_mean_ms": 185.0,
  "outcome": "won",
  "engine_fingerprint": "0x...",
  "obs_schema_hash": "0x...",
  "arena": {
    "id": 3858,
    "split": "val",
    "shard": "caves",
    "source": "worldgen_save",
    "archetype": "caves_ruins_room",
    "size_u": 64.0,
    "grid_res": 1.0,
    "origin_x": -32.0,
    "origin_z": -32.0,
    "passable_grid": ["0x... (64 hex u64 rows; iz=floor(z-origin_z), bit ix=floor(x-origin_x))"],
    "road_grid": ["0x... (64 hex u64 rows)"],
    "web_grid": ["0x... (64 hex u64 rows)"],
    "obstacles": [{ "id": "0", "x": -11.0, "z": -7.0, "r": 2.35, "kind": 2, "flags": 2, "prefab": "pillar_ruins" }],
    "lights": [{ "x": -13.0, "z": 0.0, "r": 4.4, "kind": 0, "flags": 1 }],
    "webs": [{ "x": 10.0, "z": 8.0, "r": 4.5, "kind": 2, "flags": 1 }]
  },
  "frames": [
    {
      "sim_t": 0.1,
      "tick": 3,
      "step": 1,
      "lc": "in_game",
      "world": { "shard": "caves", "phase": "night", "full_moon": false, "nightmare_phase": "wild" },
      "goal": {
        "mode": 0, "target_ids": ["201"],
        "flee_dx": 0.0, "flee_dz": 0.0, "has_flee_bearing": false,
        "heal_allowed": true, "allow_panflute": true, "allow_incombat_craft": true,
        "preserve_backpack": true, "time_budget_rem": 59.9
      },
      "p": {
        "x": -2.0, "z": -1.5, "vx": 4.2, "vz": 1.0, "rot_rad": 0.23,
        "hp": 150.0, "max_hp": 150.0, "hun": 142.0, "san": 165.0,
        "wetness": 0.0, "coldness": 0.0, "in_cold_chill": false,
        "electrocuted": false, "frozen": false, "taking_fire_dmg": false,
        "mv": true, "busy": false, "atk": false, "flinching": false, "crafting": false,
        "on_road": false, "on_web": false,
        "lit": true, "lval": 0.85, "vis_r": 5.5, "glow_rem": 0.0, "needs_light": true, "dark_elapsed": 0.0,
        "anim": "run_loop", "frame": 3,
        "hands": "hambat", "hands_pct": 0.88,
        "head": "footballhat", "head_pct": 1.0,
        "body": "armorwood", "body_pct": 1.0,
        "slurper_head": false, "wearing_backpack": false,
        "inv": { "panflute_uses": 10, "quick_heal_cnt": 2, "slow_heal_cnt": 2, "torch_cnt": 1, "has_lantern": true, "lantern_pct": 0.8, "carrying_meat": true },
        "rays16": [[1.0, 1.0, 1.0, 0.0]]
      },
      "action": { "move": 1, "move_dx": 1.0, "move_dz": 0.0, "verb": 24, "verb_name": "ATTACK_SLOT_0", "target_slot": 0, "target_id": "201" },
      "reward": 0.18,
      "cum_reward": 0.18,
      "hit_receipts": [{ "kind": "mob_hit", "target_id": "201", "dmg": 58.0, "killed": false }],
      "destroyed_obstacles": [],
      "mobs": [
        {
          "slot": 0, "id": "201", "species_id": 29, "prefab": "bishop_nightmare",
          "x": 5.0, "z": 0.5, "vx": 0.0, "vz": 0.0, "rot_rad": 3.05, "phys_r": 0.5,
          "anim": "atk2_loop", "anim_state": 2, "state_elapsed": 0.65, "frame": 19,
          "is_goal_target": true, "targeting": true, "hostile": true,
          "can_attack": true, "can_see": true, "atk": true,
          "burning": false, "sleeping": false, "variant": false, "fleeing": false,
          "debug_hp": 900.0, "debug_max_hp": 900.0
        }
      ],
      "hazards": [
        {
          "id": "h1", "kind": 3, "prefab": "bishop_targeting_fx",
          "x": -1.8, "z": -1.3, "vx": 0.0, "vz": 0.0, "r": 2.5,
          "damaging": true, "light": false, "interactable": false,
          "active": true, "age": 0.55, "can_see": true
        }
      ],
      "rpcs": []
    }
  ],
  "events": [
    { "sim_t": 0.1, "kind": "mob_hit", "detail": "Hit bishop_nightmare (-58)" }
  ]
}
```

### Schema Flexibility & Live `.jsonl` Conventions
- **Bitgrids (`passable_grid`, `road_grid`, `web_grid`):** Accepts 64 hex strings (`"0x..."`), 64 decimal strings, 64-char `"0"/"1"` bitstrings, or 64×64 numeric arrays.
- **Rotations:** Sim JSON uses world `rot_rad` (`+cos, +sin`) or world degrees `rot`; Live `.jsonl` frames automatically negate native DST `Transform:GetRotation()` degrees (`rot_rad = -rot * π/180`).
- **Live `.jsonl` (`combat_rl` / `demo_rec`):** Accepts line-delimited `{ req, resp, rpcs }`, `{ frame, action, rpcs }`, or flat `POST /act` snapshots (with optional `{ "type": "arena", "arena": ... }` header line). Missing `species_id`, `anim_state`, `kind_id`, and client-derived `ROOK_CHARGE_LANE` are inferred automatically from `prefab` + client-visible tags. Hidden mob HP is never read or displayed on live traces.
- **Event kinds:** `wilson_hit`, `mob_hit`, `kill`, `verb`, `hazard`, `done` (missing event markers are automatically synthesized from frame deltas and `hit_receipts`).
