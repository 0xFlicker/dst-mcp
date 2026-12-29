# DST Animation Binary Format, Timing Tables & `dst-anim` Design

**Author:** `anim-researcher`  
**Target game build:** Don't Starve Together build **768999** (`data/databundles/hashes.txt` revision `0000373638393939`, macOS Steam installation; verified 100% file-for-file CRC-identical across all 4,133 entries against the workspace reference `scripts.zip`).  
**Evidence discipline:** Binary layouts, archive counts, frame counts, frame rates, and hash verification come from in-memory parsing of 100% of installed game archives on macOS ARM64. Lua call sites, stategraph timelines, and scheduling math come from static inspection of `scripts.zip` build 768999. C++ method exposure comes from read-only string inspection of `dontstarve_dedicated_server_nullrenderer` and live metatable enumeration. All runtime playback, event-delivery, facing, geometry, and Guardian leap semantics are **empirically verified on the live macOS build 768999 dedicated server** (see `docs/research/LIVE_DST_MEASUREMENTS.md`, board `#17`). Sibling `dst-ag-sim` durations are labeled as empirical client/simulation baselines for comparison.

---

## 1. Installed Animation Archive Inventory & Parser Verification

### 1.1 Directory Layout

Under `<DST_APP>/Contents/data/`, animation binary payloads reside in two archive locations:

1. **`data/anim/*.zip`** — 3,619 zip archives containing all core gameplay animation banks (`anim.bin`) and builds (`build.bin`) plus texture atlases (`atlas-*.tex`).
2. **`data/databundles/anim_dynamic.zip`** — 1 bundle archive containing 3,502 nested `.zip` archives (`anim/dynamic/*.zip`) for dynamic/event/skin builds and emote/idle animation extensions.
3. **`data/anim/dynamic/*.dyn`** — 3,690 obfuscated/encrypted cosmetic skin bundles (uniform 8-byte prefix `93 94 92 c5 85 dd 8c 94`, not standard zip headers). Not required for headless gameplay simulation because all core gameplay banks live in `data/anim/*.zip` and `anim_dynamic.zip`.

No other directories under `data/` (`fx/`, `images/`, `bigportraits/`, `minimap/`, `sound/`, etc.) contain `anim.bin` or `build.bin` entries.

### 1.2 Full-Game Parser Verification Results

A clean-room Python verifier (`.local/probes/anim/verify_format.py`) parsed every archive in `data/anim/*.zip` and every nested archive inside `data/databundles/anim_dynamic.zip` strictly in memory, checking magic headers, version numbers, cumulative element/frame/event counts, SDBM hash table integrity, and exact end-of-file byte consumption (`offset == len(data)`).

| Metric | Observed Result |
| --- | ---: |
| `data/anim/*.zip` archives scanned | **3,619** |
| `anim_dynamic.zip` nested `.zip` archives scanned | **3,502** |
| Total `.zip` archives verified | **7,121** |
| Archive content pattern: both `anim.bin` + `build.bin` | 2,356 |
| Archive content pattern: `anim.bin` only | 539 |
| Archive content pattern: `build.bin` only | 4,226 |
| `anim.bin` files parsed / failed | **2,895 / 0** (100.0%) |
| `build.bin` files parsed / failed | **6,582 / 0** (100.0%) |
| Observed `anim.bin` versions | **Version 4 only** (2,895/2,895) |
| Observed `build.bin` versions | **Version 6 only** (6,582/6,582) |
| Trailing unconsumed bytes across all 9,477 binary files | **0 bytes** |
| Header vs. parsed count mismatches (`anim.bin` & `build.bin`) | **0** |
| SDBM hash table mismatches across all `anim.bin` & `build.bin` | **0** |
| Total animation clip records (`anim.bin` entries) | **24,617** (24,314 static + 303 dynamic) |
| Total frames across all clips | **551,034** (0 zero-frame clips) |
| Total visual symbol elements across all frames | **12,216,593** |
| Total binary embedded frame events (`total_events`) | **0** (unused across entire game) |
| Distinct animation banks / distinct builds indexed | **2,358 banks / 6,554 builds** |
| Uncompressed size of all `anim.bin` in `data/anim/*.zip` | **476.80 MiB** (largest: `wagboss_robot.zip`, 5.41 MiB) |
| Full scan wall time (unoptimized Python, single-threaded) | **1.43 s** |

### 1.3 Multi-Zip Bank Splitting & Duplicate Clip Collisions

A single animation bank hash frequently spans multiple `.zip` archives (140 banks span 2+ zips):

- `wilson`: **203** zips (`player_basic.zip`, `player_actions.zip`, `player_actions_axe.zip`, etc.)
- `wilsonbeefalo`: **63** zips
- `pigman`: **18** zips (`ds_pig_basic.zip`, `ds_pig_actions.zip`, `ds_pig_attacks.zip`, etc.)
- `beefalo`: **8** zips; `manrabbit`: **8** zips; `spider`: **6** zips; `rook`: **3** zips (`rook.zip`, `rook_attacks.zip`, `sculpture_rook.zip`).

Across the entire game, 253 `(bank, anim_name, facing_mask)` tuples appear in more than one zip; of those, **29** have different frame counts across zips. Nearly all 29 are Flash authoring placeholders (`xxx`, `xx`, `ta`, `ref_idle`, `MISC`, `wilson`, `stalker`) or separate seasonal/event variants (`abigail_attack_fx`, `dst_menu.loop`), with only **three** named gameplay-adjacent collisions: `leif.shock_pst` (8f in `leif_actions.zip` vs 9f in `leif_attacks.zip`), `spider.corpse` (1f in `ds_spider_basic.zip` vs 2f in `ds_spider_cannon.zip`), and `warning_shadow.idle` (18f in `meteor_shadow.zip` vs 60f in `warning_shadow.zip`). In DST, prefab `assets` tables load specific zips into the global bank map; loading `data/anim/*.zip` in deterministic order (and respecting prefab asset lists when resolving the 3 ambiguous clips) avoids collisions.

---

## 2. Exact Binary Format Specifications

All multi-byte integers and IEEE-754 single-precision floats are **little-endian**. Strings are **length-prefixed** (`u32 byte_len` followed by `byte_len` UTF-8/ASCII bytes, **not** null-terminated).

### 2.1 Klei String Hash (`SDBM`, Lowercase)

Every bank hash, symbol hash, layer hash, and event hash in both `anim.bin` and `build.bin` is computed by a 32-bit unsigned **SDBM hash over ASCII-lowercased bytes**:

```rust
pub fn klei_hash(s: &str) -> u32 {
    let mut h: u32 = 0;
    for &b in s.as_bytes() {
        let c = b.to_ascii_lowercase() as u32;
        h = c
            .wrapping_add(h.wrapping_shl(6))
            .wrapping_add(h.wrapping_shl(16))
            .wrapping_sub(h);
    }
    h
}
```

Verified with **0 mismatches** against every hash-table entry across all 2,895 `anim.bin` and 6,582 `build.bin` files (e.g., `"rook"` -> `0xef20c9b9`, `"wilson"` -> `0x04844ef8`, `"leg"` -> `0x3593a3ae`, `"head"` -> `0x18e203c0`).

### 2.2 `anim.bin` Version 4 Binary Layout

#### File Header (24 bytes)

| Offset | Type | Field | Description |
| ---: | --- | --- | --- |
| 0 | `[u8; 4]` | `magic` | ASCII `"ANIM"` (`41 4e 49 4d`) |
| 4 | `u32` | `version` | Always `4` across all 2,895 files |
| 8 | `u32` | `total_elements` | Exact sum of `num_elements` across all frames in file |
| 12 | `u32` | `total_frames` | Exact sum of `num_frames` across all clips in file |
| 16 | `u32` | `total_events` | Exact sum of `num_events` across all frames (`0` in all 2,895 files) |
| 20 | `u32` | `num_anims` | Number of animation clip records following the header |

#### Animation Clip Record (repeated `num_anims` times)

| Type | Field | Description |
| --- | --- | --- |
| `u32` | `name_len` | Byte length of animation clip name |
| `[u8; name_len]` | `name` | Clip name string (e.g., `"jump_atk_loop"`, `"walk_pre"`) |
| `u8` | `facing_mask` | 8-bit facing validity bitmask (see §2.3) |
| `u32` | `bank_hash` | `klei_hash(bank_name)` (resolved via trailing hash table) |
| `f32` | `frame_rate` | Playback frames per second (usually `30.0`, see §2.4) |
| `u32` | `num_frames` | Number of frame records (`>= 1` in all 24,617 clips) |
| `Frame[num_frames]` | `frames` | Frame sequence for this `(bank, name, facing_mask)` clip |

#### Frame Record (variable length; `24 + 4*num_events + 40*num_elements` bytes)

| Type | Field | Description |
| --- | --- | --- |
| `f32` | `bb_x` | Frame visual bounding box center X (Flash/art pixels) |
| `f32` | `bb_y` | Frame visual bounding box center Y (Flash/art pixels, Y-down negative up) |
| `f32` | `bb_w` | Frame visual bounding box width (art pixels) |
| `f32` | `bb_h` | Frame visual bounding box height (art pixels) |
| `u32` | `num_events` | Number of `u32` event name hashes on this frame (`0` everywhere in build 768999) |
| `[u32; num_events]` | `event_hashes` | SDBM hashes of frame events (skipped when `num_events == 0`) |
| `u32` | `num_elements` | Number of symbol element transforms on this frame |
| `Element[num_elements]` | `elements` | Visual symbol placement array (40 bytes each) |

#### Element Record (fixed 40 bytes)

| Offset | Type | Field | Description |
| ---: | --- | --- | --- |
| 0 | `u32` | `symbol_hash` | SDBM hash of symbol drawn from active/override build |
| 4 | `u32` | `symbol_frame` | Frame index within that symbol in `build.bin` |
| 8 | `u32` | `layer_hash` | SDBM hash of Flash layer name (targeted by `Hide`/`Show`; often distinct from `symbol_hash`, e.g., `swap_hat` on layer `HAT`, `face` on `Layer 151`) |
| 12 | `f32` | `m_a` | 2×3 affine transform matrix entry `(0,0)` |
| 16 | `f32` | `m_b` | 2×3 affine transform matrix entry `(0,1)` |
| 20 | `f32` | `m_c` | 2×3 affine transform matrix entry `(1,0)` |
| 24 | `f32` | `m_d` | 2×3 affine transform matrix entry `(1,1)` |
| 28 | `f32` | `m_tx` | Translation X in art pixels (origin relative to entity root) |
| 32 | `f32` | `m_ty` | Translation Y in art pixels (negative is upward in world Y) |
| 36 | `f32` | `z_index` | Render depth sort key (monotonically spaced from `-5.0` upward across elements in a frame) |

#### Trailing Hash Table (at exact EOF)

| Type | Field | Description |
| --- | --- | --- |
| `u32` | `num_hashes` | Number of `(hash, string)` reverse-lookup entries |
| Repeated `num_hashes` times | `hash: u32`, `len: u32`, `bytes: [u8; len]` | Resolves `bank_hash`, `symbol_hash`, `layer_hash` back to original names |

> **Fast metadata-only skip:** Because each frame's `Element` array is fixed at `40 * num_elements` bytes, a headless loader that only needs clip timing and optional frame bounding boxes can advance the byte cursor by `40 * num_elements` in O(1) without decoding 12.2 million elements!

### 2.3 Facing Bitmask Encoding (Empirically Verified)

In `scripts/constants.lua`, DST defines 8 directional facings (`0..7`) plus `FACING_NONE = 8`. Each bit `1 << facing_id` in `anim.bin`'s `u8 facing_mask` marks whether a clip applies to that facing:

| Bit | Hex | Constant (`constants.lua`) | Empirical Verification (`player_basic.zip`) |
| ---: | --- | --- | --- |
| `1 << 0` | `0x01` | `FACING_RIGHT` (`0`) | Combined with `0x04` -> `0x05` (side profile, mirrored horizontally for left) |
| `1 << 1` | `0x02` | `FACING_UP` (`1`) | `player_basic` `run_loop` `0x02` omits `face` symbol (back of Wilson's head) |
| `1 << 2` | `0x04` | `FACING_LEFT` (`2`) | Combined with `0x01` -> `0x05` (side) |
| `1 << 3` | `0x08` | `FACING_DOWN` (`3`) | `player_basic` `run_loop` `0x08` includes `face` frame 0 (front-facing Wilson) |
| `1 << 4` | `0x10` | `FACING_UPRIGHT` (`4`) | Combined with `0x20` -> `0x30` (6-faced upper diagonal) |
| `1 << 5` | `0x20` | `FACING_UPLEFT` (`5`) | Combined with `0x10` -> `0x30` |
| `1 << 6` | `0x40` | `FACING_DOWNRIGHT` (`6`) | Combined with `0x80` -> `0xc0` (6-faced lower diagonal) |
| `1 << 7` | `0x80` | `FACING_DOWNLEFT` (`7`) | Combined with `0x40` -> `0xc0` |

**Common masks across all 24,617 clips:** `0xff` omni/non-directional (15,758), `0x05` side (2,338), `0x02` up (1,795), `0x08` down (1,782), `0x30` 6-faced up-diag (1,037), `0xc0` 6-faced down-diag (976), `0x0f` 4-cardinal (83), `0xf0` 4-diagonal (90), `0xcf` 6-faced non-up fallback (68, e.g., `beefalo.idle_loop`), plus individual 8-faced single bits (`0x01`, `0x04`, `0x10`, `0x20`, `0x40`, `0x80`) and asymmetric fallback masks (`0xf5`, `0xf8`, `0xfd`, etc., used when one direction has a dedicated clip and the remaining directions share a fallback clip).

### 2.4 Non-30 FPS Clips (Critical Catch!)

While **24,529** of 24,617 clips run at **30.0 fps**, **88 clips across 21 bank groups** author a different `frame_rate` in `anim.bin`:

| `frame_rate` | Clip Count | Notable Banks / Prefabs |
| ---: | ---: | --- |
| **30.0 fps** | 24,529 | Standard Overworld & Caves/Ruins characters, mobs, props |
| **25.0 fps** | 24 | **`alterguardian_phase2`** (Celestial Champion Phase 2: `idle` 64f = 2.56s, `walk_pre` 12f = 0.48s, `walk_loop` 48f = 1.92s, `attk_chop` 60f = 2.40s) |
| **27.0 fps** | 17 | **`alterguardian_spawn_death`** (`fall_pre` 10f, `fall_bounce` 28f, etc.) |
| **24.0 fps** | 10 | `wanda_time_fx`, `wanda_time_fx_mount`, `barnacle`, `scrap_monoclehat`, `cookbook_newrecipe` |
| **12.0 fps** | 37 | UI meters (`wet_meter`, `spoiled_meter`, `temperature_meter`, `vig`, `skin_progressbar`), `skeleton`, `gridplacer`, `dock_damage`, `oceanice_damage`, `x_marks_spot` |

No clip ever varies `frame_rate` across facings (`0` cross-facing FPS discrepancies). A virtual `AnimState` MUST compute clip length from `num_frames / frame_rate`, never hardcoded `num_frames / 30.0`.

### 2.5 Cross-Facing Frame-Count Differences (Critical Catch!)

Across the game, **53 animations within the same zip** have **different `num_frames` depending on the entity's facing direction**! Gameplay-relevant cases include:

| Bank | Clip | Frame Count by Facing Mask | Duration Difference |
| --- | --- | --- | --- |
| `beefalo` | `walk_pre` | `0x30` (up-diag): **7f** (0.233s) vs `0x05`/`0xc0` (side/down): **12f** (0.400s) | **5 frames (167 ms)** |
| `beefalo` | `run2_pst` | `0x30`: **20f**, `0x05`: **21f**, `0xc0`: **22f** | 2 frames (67 ms) |
| `tallbird` | `teenatk` | `0x05` (side): **11f**, `0x02` (up): **12f**, `0x08` (down): **14f** | **3 frames (100 ms)** |
| `lightning_goat` | `walk` | `0x05` (side): **17f** vs `0x02`/`0x08` (up/down): **18f** | 1 frame (33 ms) |
| `lightning_goat` | `walk_pst` | `0x02`/`0x05`: **14f** vs `0x08` (down): **15f** | 1 frame (33 ms) |
| `dragonfly` | `atk` | `0xc0`: **29f**, `0x05`: **31f**, `0x30`: **40f** | **11 frames (367 ms)** |
| `walrus` | `atk` / `atk_dart` | `0x02`: **34f**, `0x08`: **36f/37f**, `0x05`: **43f** | **9 frames (300 ms)** |
| `leif` | `walk_pst` | `0x02`/`0x08`: **20f** vs `0x05`: **24f** | 4 frames (133 ms) |
| `shadow_knight` | `atk_plus` | `0x02`/`0x30`: **20f**, `0x08`/`0xc0`: **21f**, `0x05`: **22f** | 2 frames (67 ms) |
| `wilson` | `sand_walk_pst` | `0x08`: **6f**, `0x05`: **8f**, `0x02`: **12f** | **6 frames (200 ms)** |
| `wilson` | `heavy_walk_fast_pre` | `0x08`/`0x05`: **4f**, `0x02`: **5f** | 1 frame (33 ms) |
| `koalefant` / `grass_gator` | `walk_pre` | `0x30`: **6f** vs `0x05`/`0xc0`: **12f** | **6 frames (200 ms)** |
| `support_pillar` | `place` | `0x0f`: **17f** vs `0xf0`: **23f** | 6 frames (200 ms) |

Therefore `dst-anim` MUST resolve clips by `(bank_hash, anim_hash, current_facing_bit)` rather than flattening facings.

### 2.6 `build.bin` Version 6 Binary Layout

Needed only for `BuildHasSymbol` (2 gameplay call sites: `prefabs/hats.lua`, `prefabs/wx78_backupbody.lua`), optional build-name validation, and symbol bounding-box math if ever required by `GetVisualBB`.

| Section | Layout (Little-Endian) |
| --- | --- |
| **Header** | `magic: [u8; 4]` (`"BILD"`), `version: u32` (`6`), `num_symbols: u32`, `num_frames: u32`, `name_len: u32`, `build_name: [u8; name_len]` |
| **Atlases** | `num_atlases: u32`, repeated: `atlas_len: u32`, `atlas_name: [u8; atlas_len]` |
| **Symbols** (× `num_symbols`) | `symbol_hash: u32`, `sym_num_frames: u32`, repeated `sym_num_frames` times (32 bytes each): `frame_num: u32`, `duration: u32`, `bb_x: f32`, `bb_y: f32`, `bb_w: f32`, `bb_h: f32`, `vb_start: u32`, `num_verts: u32` |
| **Vertex Buffer** | `total_verts: u32`, followed by `total_verts × 24` bytes (`x, y, z, u, v, w: f32`) |
| **Hash Table** | `num_hashes: u32`, repeated: `hash: u32`, `len: u32`, `name: [u8; len]` |

Because symbol tables appear **before** the vertex buffer, a headless build index can read just the symbol hashes and skip the entire `24 * total_verts` vertex blob (saving >95% of `build.bin` memory).

---

## 3. Complete `AnimState` API Catalog (`scripts.zip` + Server Binary)

Scanning all 4,119 Lua files in `scripts.zip` (build 768999) found **93 distinct `AnimState` methods** called in Lua, plus **2 native events** (`animover`: 2,884 references; `animqueueover`: 421 references). Inspecting `AnimStateComponent.cpp` strings in `dontstarve_dedicated_server_nullrenderer` revealed **18 additional C++ methods** registered on the component with zero direct Lua call sites in `scripts.zip` — totaling **111 methods**, which matches `@live-tester`'s live `getmetatable(ent.AnimState).__index` enumeration (**111 methods**, `#17`) **exactly**.

### 3.1 Tier 1 — Playback, Queue & Clock Control (Gameplay-Critical, Live-Verified)

| Method | Calls (Files) | Signature & Return | Live-Verified Gameplay Semantics |
| --- | ---: | --- | --- |
| `PlayAnimation` | 9,504 (1,756) | `(anim: str, loop?: bool = false) -> nil` | Clears clip queue, starts `anim` at `t = 0, f = 0, anim_done = false`, sets `loop`, resumes playback. Advances 1st step in `AnimManager` at end of tick `T+0` (after `Update`, before `PostUpdate`). |
| `PushAnimation` | 2,585 (703) | `(anim: str, loop?: bool) -> nil` | Appends clip to queue. Transitions with **zero lost ticks** on clip completion. When pushed onto an active looping clip: waits for loop #1 to finish if `anim_done == false`, or **transitions immediately on the next tick** if the looping clip already completed loop #1 (because loop wrap #1 latches `anim_done = true`!). |
| `SetBank` | 2,523 (1,511) | `(bank: str \| u32) -> nil` | Sets active bank by name **or** numeric `bank_hash` (`componentutil.lua:1577` passes `GetBankHash()`). |
| `SetBankAndPlayAnimation` | 56 (23) | `(bank: str \| u32, anim: str) -> nil` | Atomic `SetBank(bank)` + `PlayAnimation(anim, false)`. |
| `SetFrame` | 371 (189) | `(frame: i32) -> nil` | Seeks playhead to 0-indexed `frame` (`t = frame / fps`, playback continues). Live verified: `SetFrame(5)` on 15f clip fires `DIR:animover` at `+9` / `SG` at `+10` (`5 + 10 = 15`). |
| `SetTime` | 135 (74) | `(seconds: f64) -> nil` | Seeks playhead to `seconds`. Live verified: `SetTime(0.2)` on 15f clip fires `DIR:animover` at `+8` / `SG` at `+9` (`0.2 + 9 * dt32 = 0.500`). |
| `SetPercent` | 69 (33) | `(anim: str, pct: f64) -> nil` | **Live-verified quirk:** Switches clip to `anim`, **freezes playback permanently** (`paused = true`, `anim_done = true`, **never fires `animover`** even at `pct = 1.0`), sets `frame = floor(pct * (num_frames - 1))` (`0.5 -> 7`, `1.0 -> 14` on 15f clip), and **`GetCurrentAnimationTime()` returns `pct` directly** (`0.5` / `1.0`), NOT `pct * length`! |
| `SetDeltaTimeMultiplier` | 52 (29) | `(mult: f64) -> nil` | Scales animation clock speed (`dt_anim = dt32 * mult`). **Live verified:** Does **not** change `GetCurrentAnimationLength()` (`0.48s` at both `1x` and `2x` on 25fps `alterguardian_phase2` `walk_pre`); halves completion ticks (`+14/+15` -> `+7/+8`). |
| `Pause` | 26 (15) | `() -> nil` | Freezes playhead advancement cleanly (`t` and `f` stop advancing). Called by `EntityScript:RemoveFromScene()` (limbo) and `floater`, `SGhound`. Note: native **`OnEntitySleep` also pauses `AnimState` automatically**. |
| `Resume` | 19 (10) | `() -> nil` | Resumes playhead advancement. Called by `EntityScript:ReturnToScene()`. |
| `FastForward` | 6 (5) | `(seconds: f64) -> nil` | Advances playhead immediately by `seconds`. Live verified: `FastForward(0.2)` on 15f clip matches `SetTime(0.2)` (`DIR +8 / SG +9`). |
| `AnimateWhilePaused` | 124 (51) | `(enabled: bool) -> nil` | Controls whether animation ticks when server is paused (`TheNet:IsServerPaused()`). |
| `MakeFacingDirty` | 35 (24) | `() -> nil` | Forces immediate facing recomputation from `Transform` rotation & facing model. |

### 3.2 Tier 2 — State, Timing & Facing Queries (Gameplay-Critical, Exact Return Types Required)

| Method | Calls (Files) | Signature & Return | Gameplay Usage |
| --- | ---: | --- | --- |
| `AnimDone` | 1,420 (157) | `() -> bool` | Guard inside nearly every `SGwilson`, `SGrook`, `SGminotaur`, `SGbishop`, `SGknight` `animover` / `animqueueover` handler (`if inst.AnimState:AnimDone() then ...`). True when active non-looping clip (and queue?) has reached its end. |
| `IsCurrentAnimation` | 1,233 (355) | `(anim: str) -> bool` | Compares active clip name hash against `klei_hash(anim)`. Used in `SGwilson` (`run`, `idle`, `attack`), `SGminotaur` (`run`, `stun_loop`), `componentactions.lua` (rowing fail frame), brains. |
| `GetCurrentAnimationLength` | 376 (201) | `() -> f64` | Returns clip duration in seconds (`num_frames / frame_rate`). Directly drives **`SGminotaur` leap velocity (`vel = dist / time`)**, `SGwilson`/`CommonStates` `run`/`walk` `SetTimeout`, `evergreens` petrify task, `burnable` FX removal! |
| `GetCurrentAnimationTime` | 116 (76) | `() -> f64` | Returns current playhead elapsed seconds. Used in `stategraph.lua:446`, `acidinfusible.lua`, `alterguardian_lunar_fissures.lua`. |
| `GetCurrentAnimationFrame` | 84 (53) | `() -> i32` | Returns 0-indexed current frame `floor(time * fps)` clamped to `[0, num_frames - 1]`. Used in `componentactions.lua:37` (rowing), `SGwilson` (`woodie_chop_loop <= 7`, `gooseframe`), `bishop.lua:102` (`frame < 5`), `autojiggle`. |
| `GetCurrentAnimationNumFrames` | 61 (38) | `() -> i32` | Returns `num_frames` of active facing-resolved clip. Used in **`SGwilson` `hit` stun calculation (`math.min(GetCurrentAnimationNumFrames(), 6)`)**, `autojiggle`, random frame picks (`math.random(num) - 1`). |
| `GetCurrentFacing` | 23 (13) | `() -> i32` | Returns `FACING_*` enum `0..8` (`constants.lua`). Used in `frostybreather`, `carnivalgame_golf_shape`. |
| `GetBankHash` | 3 (3) | `() -> u32` | Returns active `bank_hash` (`componentutil.lua:1577`, `corpses.lua`, `waxed_plant_common.lua`). |
| `GetCurrentAnimationHash` | 2 (1) | `() -> u32` | Returns `klei_hash(current_anim_name)` (`vault_pillar_guard.lua`). |
| `GetCurrentBankName` | 1 (1) | `() -> str` | Returns active bank name string (`debugcommands.lua`). |
| `GetHistoryData` | 1 (1) | `() -> (str, str)` | Returns `(bank_name, anim_name)` (`debugcommands.lua`). |

### 3.3 Tier 3 — Build, Symbol Override & Geometry Queries (State-Tracking + Lazy Geometry)

| Method | Calls (Files) | Return | Headless Implementation |
| --- | ---: | --- | --- |
| `SetBuild` / `GetBuild` | 2,726 / 46 | `nil` / `str` | Store build string; `GetBuild()` is read by `actions.lua`, `trophyscale.lua`, `hideandseekhidingspot.lua`, `mutatedbuzzardcircler.lua`. |
| `SetSkin` / `GetSkinBuild` / `IsSkinBuild` | 112 / 27 / 1 | `nil` / `str` / `bool` | Store skin build string (`container.lua` reads `GetSkinBuild()`). |
| `AddOverrideBuild` / `ClearOverrideBuild` | 180 / 57 | `nil` | Track ordered list of override build names (needed for `BuildHasSymbol` / `CompareSymbolBuilds`). |
| `OverrideSymbol` / `OverrideSkinSymbol` / `OverrideItemSkinSymbol` / `ClearOverrideSymbol` / `ClearAllOverrideSymbols` | 988 / 37 / 267 / 432 / 17 | `nil` | Track `HashMap<u32, (String, String)>` (`sym_hash -> (override_build, override_sym)`). |
| `GetSymbolOverride` | 6 (5) | `(str?, str?)` | Returns `(override_build, override_sym)` or `nil` (`balloon_held_child.lua`, `play_commonfn.lua`, `player_common_extensions.lua`). |
| `BuildHasSymbol` | 3 (2) | `bool` | Checks active build (+ overrides) symbol hash set from `build.bin` (`hats.lua:8196`, `wx78_backupbody.lua:1107`). |
| `CompareSymbolBuilds` | 2 (2) | `bool` | Compares symbol's effective build name against arg (`wickerbottom.lua`, `wormwood.lua`). |
| `GetSymbolPosition` | 19 (13) | `(f64, f64, f64, bool)` | **Confirmed live on headless `nullrenderer` (`#17`)!** Used in `prefabs/bishop.lua:104` (`"shot_marker"`), `crabking_cannontower`, `daywalker_pillar`, `wagboss_missile`, `slingshotammo_debuffs`, `wolfgang`, `woodie`. Converts art-pixel element `(m_tx, -m_ty)` at exact **`1 / 150.0` world units/pixel** through the billboard basis (server default `heading = 45°`, `pitch = 42.857°`, verified against `bishop` `atk2_pst` `shot_marker` at `rot = 0°` and `90°` to **`<= 0.0003 u`** error!). |
| `GetVisualBB` | 5 (4) | `(f64, f64, f64, f64)` | **Confirmed live on headless `nullrenderer` (`#17`)!** Used by `lunarthrall_plant.lua:141`, `penguin_ice.lua:122`, `uianim.lua`. Returns `(x1, y1, x2, y2) = ((bb_x - bb_w/2)/150, (bb_y - bb_h/2)/150, (bb_x + bb_w/2)/150, (bb_y + bb_h/2)/150)` in exact `1 / 150.0` world-unit scale (verified on `bishop` `atk2_pst` `0x08`: `(-1.5487, -3.1400, 1.6378, 0.2221)` matches `anim.bin` `(6.7, -218.8, 478.0, 504.3) / 150.0`!). |
| `SetLayer` / `GetLayer` | 399 / 2 | `nil` / `i32` | Store `u8` layer (`deck_of_cards.lua` checks `GetLayer() == LAYER_BACKGROUND`). |
| `SetMultColour` / `GetMultColour` / `OverrideMultColour` | 472 / 19 / 88 | `nil` / `(f,f,f,f)` | Store RGBA `[f32; 4]` (`colourtweener.lua`, `evergreens.lua`, `beef_bell.lua` read `GetMultColour()`). |
| `SetAddColour` / `GetAddColour` | 221 / 7 | `nil` / `(f,f,f,f)` | Store RGBA `[f32; 4]` (`golfclub_reticule.lua`, `mermhouse.lua` read `GetAddColour()`). |
| `SetSymbolMultColour` / `GetSymbolMultColour` | 76 / 1 | `nil` / `(f,f,f,f)` | Store optional per-symbol RGBA (`containers.lua:716` reads `GetSymbolMultColour("coral")`). |

### 3.4 Tier 4 — Purely Visual / Cosmetic Methods (Safe No-Op or Lightweight Field Store)

All remaining **45 Lua-called methods** and **18 unused C++ methods** are rendering/shader/UI-only and have zero simulation side effects:
- Visibility & layer/symbol masks: `Hide` (1,179), `Show` (648), `HideSymbol` (72), `ShowSymbol` (48).
- Shaders, lighting overrides, colors & effects: `SetSymbolLightOverride` (459), `SetFinalOffset` (400), `SetLightOverride` (386), `SetSortOrder` (362), `SetOrientation` (299), `SetBloomEffectHandle` (243), `SetScale` (214 — *note: store `(sx, sy, sz)` for `GetSymbolPosition`/`GetVisualBB` scaling!*), `SetSymbolBloom` (98), `SetRayTestOnBB` (63), `ClearBloomEffectHandle` (45), `UsePointFiltering` (39), `ClearSymbolBloom` (38), `SetOceanBlendParams` (36), `SetErosionParams` (32), `SetHighlightColour` (30), `SetSortWorldOffset` (14), `SetClientsideBuildOverride` (10), `SetSaturation` (9), `SetSymbolAddColour` (8), `SetSymbolSaturation` (8), `SetSymbolHue` (7), `AssignItemSkins` (7), `SetBrightness` (6), `SetHue` (6), `SetSymbolBrightness` (4), `SetInheritsSortKey` (4), `SetHaunted` (3), `OverrideShade` (3), `SetForceSinglePass` (2), `SetFloatParams` (2), `UseHeadHatExchange` (2), `UseColourCube` (1), `SetUILightParams` (1), `SetWorldSpaceAmbientLightPos` (1), `SetClientSideBuildOverrideFlag` (1), `SetErosionParallax` (1), `SetHatOffset` (1), `OverrideBrightness` (1), `SetDefaultEffectHandle` (1).
- Additional `AnimStateComponent.cpp` C++ bindings with 0 direct calls in `scripts.zip` (bind as no-op/getters for mod/safety completeness): `SetDepthTestEnabled`, `SetDepthWriteEnabled`, `SetDepthBias`, `GetSortOrder`, `GetInheritsSortKey`, `SetManualBB`, `GetHue`, `GetSaturation`, `GetBrightness`, `OverrideHue`, `OverrideSaturation`, `GetSymbolAddColour`, `GetSymbolHSB`, `ClearDefaultEffectHandle`, `SetSymbolExchange`, `SetMultiSymbolExchange`, `ClearSymbolExchanges`, `IsSymbolOverridden`.

---

## 4. Core Gameplay Animation Timings & Stategraph Timelines

All frame counts below are parsed directly from build 768999 `anim.bin` files (all at **30.0 fps** unless explicitly noted; `1 frame = 1/30 s = 33.333 ms`). Stategraph timeline markers (`FrameEvent(k)` / `TimeEvent(k*FRAMES)`) fire at **exact tick `T0 + k`** on the real server because `GetTickTime() = f32(1/30) > FRAMES = f64(1/30)` (see §5.1).

### 4.1 Wilson (`SGwilson.lua`, bank `wilson`, `SetFourFaced`)

| State / Action | Clip Sequence (`Play` -> `Push`) | Clip Frames (Nominal s) | Key Stategraph Timeline & Exit Logic |
| --- | --- | --- | --- |
| `idle` | `idle_loop` (loop) | 66f (2.200s) | Timeout `2 + 4*rand()` -> `funnyidle` |
| `run_start` | `run_pre` | 4f (0.133s) | F4 footstep; `animover` -> `run` |
| `run` | `run_loop` (loop) | 16f (0.533s) | F7, F15 footsteps; `SetTimeout(GetCurrentAnimationLength())` -> loops `run` |
| `run_stop` | `run_pst` | 8f (0.267s) | `animover` -> `idle` |
| `attack` (weapon) | `atk_pre` -> `atk` | 6f + 19f = 25f (0.833s) | **F8** `PerformBufferedAction()` + remove `abouttoattack`; Timeout `max(min_attack_period, 13f)` removes `attack` & adds `idle` (earliest chain/cancel); `animqueueover` -> `idle` |
| `attack` (unarmed) | `punch` | 31f (1.033s) | **F8** `PerformBufferedAction()`; Timeout `max(min_attack_period, 24f)` |
| `attack` (whip/book/watch) | `whip_pre`+`whip` / `attack_book` / `pocketwatch_atk_pre`+`atk` | 6+18=24f / 28f / 8+23=31f | **F10** `PerformBufferedAction()`; Timeouts 17f / 19f / 15f |
| `chop_start` -> `chop` | `chop_pre` -> `chop_loop` | 14f (0.467s) -> 26f (0.867s) | `chop_start` `animover` -> `chop`. In `chop`: **F2** `PerformBufferedAction()`, **F9** remove `prechop`, **F14** held-control repeat check, **F16** remove `chopping`; `animover` -> `idle` (no `chop_pst`) |
| `mine_start` -> `mine` | `pickaxe_pre` -> `pickaxe_loop` (-> `pickaxe_pst`) | 9f (0.300s) -> 19f (0.633s) -> 18f | `mine_start` `animover` -> `mine`. In `mine`: **F7** `PerformBufferedAction()`, **F9** remove `premine`, **F14** repeat check; `animover` plays `pickaxe_pst` + `idle(push=true)` |
| `hammer_start` -> `hammer` | `pickaxe_pre` -> `pickaxe_loop` (-> `pickaxe_pst`) | 9f -> 19f -> 18f | Identical timings to `mine`: **F7** work, **F9** remove `prehammer`, **F14** repeat check |
| `dig_start` -> `dig` | `shovel_pre` -> `shovel_loop` (-> `shovel_pst`) | 11f (0.367s) -> 36f (1.200s) -> 12f | In `dig`: **F15** remove `predig` + `PerformBufferedAction()`, **F35** repeat check; `animover` plays `shovel_pst` + `idle(push=true)` |
| `doshortaction` (PICKUP, DROP, quick PICK, ADDFUEL) | `pickup` -> `pickup_pst` | 5f + 10f = 15f (0.500s) | **F6** remove `busy` + `PerformBufferedAction()`, F8 pocket rummage; **Timeout `10*FRAMES`** -> `idle(push=true)` |
| `domediumaction` / `dolongaction` (BUILD, normal PICK) | `build_pre` -> `build_loop` (loop), on timeout `build_pst` | 7f + 16f loop; `build_pst` = 4f (0.133s) | **F4** remove `busy`; **Timeout `0.5s` (medium) / `1.0s` (long)** plays `build_pst` + `PerformBufferedAction()`; `animqueueover` -> `idle` |
| `give` | `give` -> `give_pst` | 13f + 9f = 22f (0.733s) | **F13** `PerformBufferedAction()`; `animqueueover` -> `idle` |
| `eat` | `eat_pre` -> `eat` | 8f + 98f = 106f (3.533s) | **F28** eat/apply stats, **F30** remove `busy` (earliest movement cancel!); `animqueueover` -> `idle` |
| `quickeat` | `quick_eat_pre` -> `quick_eat` | 12f + 12f = 24f (0.800s) | **F12** eat/apply stats + remove `busy` (earliest cancel); `animqueueover` -> `idle` |
| `throw_keep_equip` (torch toss) | `throw_pre` -> `throw` | 7f + 19f = 26f (0.867s) | **F7** `PerformBufferedAction()` (releases torch), **F14** -> `idle(push=true)` |
| `hit` | `hit` | 21f (0.700s) | **Timeout `min(GetCurrentAnimationNumFrames(), frozen and 10 or 6) * FRAMES`** (6f = 0.200s normal!) -> `idle(push=true)` |
| `death` | `death` (or `death2`) | 55f (1.833s) | Drops items on enter; `animover` -> `makeplayerghost` / `playerdied` |

### 4.2 Overworld Mobs

| Mob (SG, Bank, Facing) | Locomotion (`pre / loop / pst`) | Attack Clip(s) & Hit Frame | Other Key States (`hit / death / taunt / special`) |
| --- | --- | --- | --- |
| **Spider** (`SGspider`, `spider`, 4-faced) | `walk_pre` 6f / `walk_loop` 17f / `walk_pst` 7f | `atk` **43f** (1.433s), `DoAttack` @ **F25**, `animover` -> `idle` | `hit` 16f, `death` 27f, `taunt` 31f, `eat` 12f, `dropper_enter` (`enter`) 79f |
| **Spider Warrior / Dropper** (`SGspider`, `spider`, 4-faced) | Same as Spider | `warrior_atk` **29f** (0.967s): **F8** `SetMotorVelOverride(20,0,0)`, **F19** `DoAttack`, **F20** stop; `animover` -> `taunt` (**31f**) | Cave variants: `spider_hider` (`hide` 18f, `hide_loop` 1f, `unhide` 18f, `death` 36f); `spider_spitter` (`spit` 33f, F21 projectile, `death` 36f) |
| **Tallbird** (`SGtallbird`, `tallbird`, 4-faced) | `walk_pre` 5f / `walk_loop` 24f / `walk_pst` 7f | `atk_pre` 10f + `atk` 21f = **31f** (1.033s): **F12** `DoAttack`, **F14** remove `attack`+`busy`, `animqueueover` -> `idle` | `hit` 16f, `death` 30f, `taunt` 64f. Teenbird `peck`: `teenatk_pre` 11f + `teenatk` **11f/12f/14f by facing** (F13 `DoAttack`) |
| **Beefalo** (`SGBeefalo`, `beefalo`, 6-faced) | `walk_pre` **7f (`0x30`) / 12f (`0x05`/`0xc0`)** / `walk_loop` 56f / `walk_pst` 9f; `run_pre` 3f / `run_loop` 12f / `run_pst` 21f (`run2_pst` 20f/21f/22f by facing) | `atk_pre` 5f + `atk` 21f = **26f** (0.867s): **F15** `DoAttack`, `animqueueover` -> `idle` | `hit` 15f, `death` 34f, `bellow` 51f, `shake` 24f, `graze_loop` 28f |
| **Hound** (`SGhound`, `hound`, 4-faced) | `run_pre` 3f / `run_loop` 8f / `run_pst` 8f | `atk_pre` 14f + `atk` 9f = **23f** (0.767s): **F16** `DoAttack`, `animqueueover` -> 33.3% `taunt` / 66.7% `idle` | `hit` 13f, `death` 25f, `taunt` 39f, `howl` 23f (`hound_water`: `atk` 10f, `hit` 14f, `death` 38f) |
| **Pig** (`SGpig`, `pigman`, 4-faced) | `walk` 6f / 20f / 5f; `run` 6f / 16f / 6f | `atk` **32f** (1.067s): **F13** `DoAttack`, `animover` -> `idle` | `hit` 14f, `death` 31f, `eat` 47f (F10), `pig_pickup` 25f (F10), `transform_were_pig` 45f |
| **Werepig** (`SGwerepig`, `pigman`, 4-faced) | `were_walk` 6f / 20f / 6f; `were_run` 6f / 16f / 7f | `were_atk_pre` 15f + `were_atk` 7f + `were_atk_pst` 10f = **32f** (1.067s): lunge vel F15=8, **F16** `DoAttack`, decay F17..21, F26 `caninterrupt`, `animqueueover` -> `idle`/`howl` | `hit` 14f, `death` 31f, `howl` 82f, `transform_pig_were` 116f |
| **Butterfly** (`SGbutterfly`, `butterfly`, 2-faced) | `flight_cycle` 30f (loop); `idle_flight_loop` 44f | None | `land` 16f, `idle` (landed) 66f, `take_off` 16f, `death` 21f (F10 loot) |
| **Bee / Killer Bee** (`SGbee`, `bee`, 4-faced) | `walk_pre` 6f / `walk_loop` 30f / `walk_pst` 7f | `atk` **27f** (0.900s): **F10** `DoAttack`, **F15** sound, `animover` -> `idle` | `hit` 24f, `death` 26f (F12 land), `land` 31f, `take_off` 24f, `idle` 3f |
| **Frog** (`SGfrog`, `frog`, 4-faced) | Hop queue: `jump_pre` 4f + `jump` 17f + `jump_pst` 6f = **27f** (F5 move, F20 stop) | `atk_pre` 17f + `atk` 28f = **45f** (1.500s): **F20** `DoAttack`, **F25** sound, `animqueueover` -> `idle` | `hit` 11f, `death` 27f, `idle` 89f / `idle2` 90f |
| **Clockwork Rook** (`SGrook`, `rook`, 4-faced) | Stutter-walk `walk_pre` 4f / `walk_loop` 20f (F7 walk, F19 stop) / `walk_pst` 9f; charge `atk_pre` 7f + `paw_loop` 19f (Timeout 1.0s) -> `atk` 7f loop | `runningattack` (`atk_collide`) **18f** (F12); `run_stop` (`atk_skid`) **18f** | `hit` 11f, `death` 18f, `taunt` 40f, `stun_pre` 15f, `stun_loop` 28f, `stun_hit` 11f, `stun_pst` 74f (seeks `SetFrame(35)`!) |
| **Clockwork Bishop** (`SGbishop`, `bishop`, 4-faced) | Stutter-walk `walk_pre` 4f / `walk_loop` 20f (F7 walk, F19 stop) / `walk_pst` 9f | `attack`: `atk2_pre` 9f + `atk2_loop` 16f (Timeout 1.0s) -> `attack_shoot`: `atk2_pst` **19f** (**F1** spawn charge + `GetSymbolPosition("shot_marker")` during frames 0..4; F12 `caninterrupt`, F14 remove `busy`) | `hit` 17f, `death` 43f, `taunt` 42f, `stun_pre` 14f, `stun_loop` 28f, `stun_hit` 11f, `stun_pst` 38f |
| **Clockwork Knight** (`SGknight`, `knight`, 4-faced; 8-faced in joust) | Stutter-walk `walk_pre` 4f / `walk_loop` 20f (F7 walk, F19 stop) / `walk_pst` 9f | Melee `atk` **30f** (**F14** `DoAttack`, F28 remove `busy`). Joust: `joust_pre` **22f** (F18 launch) -> `joust_loop` **18f** (up to 3 loops, `GetCurrentAnimationLength()` timeout) -> `joust_pst1` **36f** / `joust_pst2` **52f** | `hit` 17f, `death` 27f, `taunt` 54f, `stun_pre` 14f, `stun_loop` 28f, `stun_pst` 38f |
| **Lightning Goat** (`SGlightninggoat`, `lightning_goat`, 4-faced) | `walk_pre` 7f / `walk` **17f (`0x05`) / 18f (`0x02`/`0x08`)** / `walk_pst` **14f (`0x02`/`0x05`) / 15f (`0x08`)** | `atk` **30f** (1.000s): **F12** `DoAttack` (electric if charged), **F15** remove `attack` | `hit` 17f, `death` 43f (F34 light off), `taunt_pre` 12f + `taunt` 78f + `taunt_pst` 12f = 102f, `trans` 44f |
| **Marotter** (`SGotter`, `otter_basics` / `otter_basics_water`, 6-faced) | `run_pre` 13f / `run_loop` 18f / `run_pst` 17f | `bite` **24f** (0.800s): **F15** `DoAttack`. `toss_fish` / `steal`: `attack` **17f** (F6) | `idle` 19f, `hit` 11f, `death` 42f, `taunt` 31f, `pickup` 27f, `drop` 57f, `eat_pre` 13f -> `eat_pst` 35f |

### 4.3 Caves & Ruins Mobs + Boss

#### Ancient Guardian (`SGminotaur.lua`, bank `rook` from `rook.zip` + `rook_attacks.zip`, `SetFourFaced`)

| State | Clip(s) | `anim.bin` Frames @ 30 fps | Nominal Seconds | Sibling `dst-ag-sim` Ticks (Empirical) | Key Stategraph Timeline & Transition |
| --- | --- | ---: | ---: | ---: | --- |
| `idle` | `idle` (loop) | 68 | 2.2667s | — | `animover` -> `idle` |
| `walk_start` / `walk` / `walk_stop` | `walk_pre` / `walk_loop` / `walk_pst` | 4 / 20 / 9 | 0.133 / 0.667 / 0.300s | 26t cycle | Stutter-walk: F0 stop, **F7** `WalkForward`, **F20** stop; `walk` timeout = `GetCurrentAnimationLength()` |
| `run_start` | `atk_pre` -> `paw_loop` | 7 + 19 | 0.233 + 0.633s | 45t | **Timeout 1.5s** -> `run` (`attackstart`) |
| `run` | `atk` (loop) | 7 | 0.2333s | — | `SetTimeout(GetCurrentAnimationLength())` -> loops `run`; accumulates `chargecount += dt` |
| `run_stop` | `gore` | 18 | 0.6000s | 18t | **F5** `DoAttack()`; `animover` -> `idle` |
| `runningattack` | `gore` | 18 | 0.6000s | 18t | **F1** `DoAttack()`; `animover` -> `idle` |
| `attack` / `bite` | `bite` | **31** | 1.0333s | **32t** (`p50=1.06s`) | **F16** `DoAttack()`; `animover` -> `idle` |
| `hit` | `hit` | 11 | 0.3667s | 12t (`0.40s`) | `animover` -> `idle` |
| `taunt` | `taunt` | 40 | 1.3333s | 40t | `animover` -> `idle` |
| `leap_attack_pre` | `jump_atk_pre` | **44** | 1.4667s | 45t | `DoTaskInTime(1.0)` locks `targetpos`; **Timeout 1.5s** -> `leap_attack` |
| `leap_attack` | `jump_atk_loop` | **15** | **0.5000s** | **16t** (`p50=0.53s`) | `vel = dist / GetCurrentAnimationLength()`, **F3** `noelectrocute`, **F14** `GroundPound()` + `BounceStuff()`, `animover` -> `jumpland()` -> `leap_attack_pst` or `stun(land_stun=true)` |
| `leap_attack_pst` | `jump_atk_pst` | 22 | 0.7333s | 22t | `animover` -> `taunt` |
| `stun` (pillar slam) | `stun_pre` | **15** | 0.5000s | **16t** (`p50=0.54s`) | Starts `endstun` timer `max(1.5, 6 * chargecount)`; `animover` -> `stun_loop` |
| `stun` (leap miss) | `stun_jump_pre` | 14 | 0.4667s | 14t | `chargecount = 0.6` -> `endstun = 3.6s`; `animover` -> `stun_loop` |
| `stun_loop` | `stun_loop` (loop) | 28 | 0.9333s | — | `SetTimeout(GetCurrentAnimationLength())` -> loops `stun_loop` until `endstun` event |
| `stun_hit` | `stun_hit` | 11 | 0.3667s | — | `animover` -> `stun_loop` |
| `stun_pst` | `stun_pst` | 74 | 2.4667s | 74t | `animover` -> `idle` |
| `stomp` | `jump_atk_pre` -> `jump_atk_loop` -> `jump_atk_pst` | 44 + 15 + 22 = 81 | 2.7000s | — | F47 `noelectrocute`, **F58** `GroundPound()`, F59 clear tag; `animqueueover` -> `idle` |
| `death` | `death` | 18 | 0.6000s | — | Spawns `minotaurchestspawner` on enter (`DoTaskInTime(3, dospawnchest)`), F60 `ErodeAway` |

*(Also note `minotaur_blood_big` uses bank `rook_rhino_blood_big_fx`, clip `blood_drop` = **65f** / 2.167s, with `DoTaskInTime(21*FRAMES)` spawning `bigshadowtentacle`.)*

#### Caves & Ruins Mobs

| Mob (SG, Bank, Facing) | Locomotion (`pre / loop / pst`) | Attack Clip(s) & Hit Frame | Other Key States |
| --- | --- | --- | --- |
| **Crawling Horror** (`SGshadowcreature`, `shadowcreature1`, 4-faced) | `walk_pre` 12f / `walk_loop` 20f / `walk_pst` 9f | `atk_pre` 9f + `atk` 17f = **26f** (0.867s): **F16** `DoAttack`, F17 reflect check, `animqueueover` -> `idle`/`taunt` | `idle_loop` 47f, `appear` 12f, `disappear` (hit/death) 13f, `taunt` 59f |
| **Terrorbeak** (`SGshadowcreature`, `shadowcreature2`, 4-faced) | `walk_pre` 6f / `walk_loop` 25f / `walk_pst` 9f | `atk_pre` 6f + `atk` 16f = **22f** (0.733s): **F16** `DoAttack`, `animqueueover` -> `idle`/`taunt` | `idle_loop` 42f, `appear` 15f, `disappear` (hit/death) 13f, `taunt` 40f |
| **Ruins Nightmare** (`SGruinsnightmare`, `shadowcreature3`, 4-faced; 8-faced while walking) | `walk_pre` 20f / `walk_loop` 44f / `walk_pst` 17f | **Stationary:** `atk_pre` 6f + `atk` 16f = **22f** (**F16** `DoAttack`, planar dash F9..22). **From moving:** `atk_walk_pre` 10f + `atk` 16f = **26f** (**F20** `DoAttack`, planar dash F13..26). `animqueueover` -> `idle`/`taunt` | `idle_loop` 43f, `appear` 15f, `disappear` 14f, `taunt` 46f |
| **Big Shadow Tentacle** (`SGbigshadowtentacle`, `tentacle_arm`, no-faced) | Immobile | `attack_pre` (`atk_pre`) **30f** (1.000s) -> `attack` (`atk_loop` 37f + `atk_idle` 82f = **119f** / 3.967s): **F7** & **F17** `DoAttack`, **F18** remove `attack` tag; `animqueueover` loops if target else `attack_post` (`atk_pst` **66f** / 2.200s -> `Remove()`) | `arrive` (`breach_pre`) 18f (0.600s), `idle` (`breach_loop`) 21f, `leave` (`breach_pst`) 37f (1.233s -> `Remove()`) |
| **Splumonkey** (`SGmonkey`, `kiki`, 6-faced) | `walk_pre` 4f / `walk_loop` 12f / `walk_pst` 4f | Melee `atk` **34f** (1.133s, **F17** `DoAttack`). Ranged `throw` **29f** (0.967s, **F14** launch poop) | `idle_loop` 18f, `hit` 12f, `death` 32f, `taunt` 41f, `eat` 43f (F8), `interact` 32f (F25) |
| **Bunnyman** (`SGbunnyman`, `manrabbit`, 4-faced) | Hopping walk `walk` 4f / 15f (F4 move, F12 stop) / 4f; hop run `run` 3f / 10f (F4 move, F8 stop) / 3f | `atk` **34f** (1.133s): **F13** `DoAttack`, `animover` -> `idle` | `hit` 10f, `death` 31f, `eat` 48f (F20), `pig_pickup` 26f (F10) |
| **Depths Worm** (`SGworm`, `worm`, 4-faced) | Underground `walk_pre` 7f / `walk_loop` 27f / `walk_pst` 7f | `attack_pre` (`atk_pre`) **25f** (0.833s) -> `attack` (`atk`) **64f** (2.133s): **F25** `DoAttack`, F35 `noelectrocute`, F36 extinguish; `animover` -> `idle` | `mound` 36f, `mound_idle` 3f, `mound_out` 39f, `lure_enter` 34f, `lure_exit` 16f, `hit` 43f, `death` 48f, `taunt` 62f |
| **Slurtle & Snurtle** (`SGslurtle`, `slurtle` bank; Snurtle overrides `shell` with `slurtle_snaily`, 4-faced) | Slide-walk `walk_pre` 1f / `walk_loop` 21f (F0 stop, F13 move, F21 stop) / `walk_pst` 5f | `atk` **25f** (0.833s): **F9** `DoAttack` (or F11 in `steal`) | `hide` 10f -> `hide_loop` 6f, `emerge` 23f, `hit_out` 12f, `hit_shield` 10f, `death` 33f (`death_2` 21f), `taunt` 47f |

### 4.4 World Prefabs with Animation-Driven Gameplay Logic

Across `scripts/prefabs/`, **416 prefabs** listen for `animover` / `animqueueover` or query `GetCurrentAnimationLength()`. Key Overworld & Ruins prefabs:

| Prefab (`bank`) | Triggered Clip(s) | Frames (s) | Gameplay Side Effect on Completion / Length Query |
| --- | --- | ---: | --- |
| **Evergreen** (`evergreen_short`) | `chop_burnt_*` | 33f (1.100s) | `ListenForEvent("animover", inst.Remove)` — deletes chopped burnt tree |
| **Evergreen** (`evergreen_short`) | `petrify_short/normal/tall/old` | 16f (0.533s) | `DoTaskInTime(GetCurrentAnimationLength(), dopetrify)` — replaces tree with petrified boulder |
| **Evergreen** (`evergreen_short`) | `fallleft_*` / `fallright_*` | 37f (1.233s) | Plays fall -> pushes `stump`; loot spawns immediately on chop completion |
| **Deciduous Tree** (`tree_leaf`) | `grow_short_to_normal`, `grow_normal_to_tall`, `grow_tall_to_short`, `growleaves`, `dropleaves` | 26f (0.867s) | `ListenForEvent("animover", ChangeSizeFn / GrowLeavesFn)` — completes growth stage & canopy swap |
| **Deciduous Tree** (`tree_leaf`) | `chop_burnt_*` | 30f (1.000s) | `ListenForEvent("animover", inst.Remove)` |
| **Berry Bush** (`berrybush`) | `picked` | 13f (0.433s) | `ListenForEvent("animover", setberries)` — updates visible berry layers on pick finish |
| **Grass / Part FX** (`grass`) | `grass_part` | 38f (1.267s) | `ListenForEvent("animover", inst.Remove)` (FX cleanup); `picking` 19f -> `picked` 2f |
| **Ruins Cave-In Obstacle** (`rock_ruins`) | `break_big` / `break_small` | 24f (0.800s) | `ListenForEvent("animover", ErodeAway / inst.Remove)` — clears shattered obstacle after Guardian slam |
| **Ruins Pillar** (`pillar_ruins`) | `hit` -> `idle` | 40f / 3f | Visual shake on Guardian slam; gameplay cooldown uses 20s `timer` (`ram_quake`) |
| **Spider Den** (`spider_cocoon`) | `cocoon_enter` | 17f (0.567s) | `startsleepsound(inst, GetCurrentAnimationLength())`; Queen burst uses `cocoon_large_burst` 35f + `pst` 14f |
| **Treasure Chest / Pig House / Pig Head** | `chest`: `open` 6f, `close` 11f, `hit` 13f; `pig_house`: `hit` 11f, `place` 24f; `pig_head`: `hit` 7f | 6–24f | Mostly visual/state transitions; `treasurechest` container open/close logic fires immediately on interaction |

---

## 5. Deep Dive: The Ancient Guardian Leap 15-Frame vs. 16-Tick Discrepancy — **SOLVED**

In `rook_attacks.zip`, `jump_atk_loop` has **exactly 15 frames at 30.0 fps (`0.5000 s`)**, yet sibling `dst-ag-sim` empirically measured **16 airborne ticks** (`p50 = 0.53 s`, `p90 = 0.54 s`, `n = 39`), **32 ticks** for `bite` (31 frames in `anim.bin`), and **16 ticks** for `stun_pre` (15 frames in `anim.bin`), alongside client captures showing airborne frame `14` repeating on two consecutive samples.

Combining our static analysis of `stategraph.lua` / `entityscript.lua` / `scheduler.lua` / `SGminotaur.lua` / `groundpounder.lua` with `@live-tester`'s authoritative macOS build 768999 dedicated-server traces (`docs/research/LIVE_DST_MEASUREMENTS.md` §§2, 3, 6) **conclusively solves the entire discrepancy**:

### 5.1 Critical Clock Invariant: Why `FrameEvent(k)` Fires at Exact `T + k` (Not `T + k + 1`)

In `scripts/stategraph.lua`, `StateGraphWrangler:Sleep(inst, time_to_wait)` computes `target_tick = math.floor(GetTick() + time_to_wait / GetTickTime()) + 1`. Under pure `f64` arithmetic (`GetTickTime() == FRAMES == f64(1/30)`), exact integer frame sleeps would overshoot by `+1` tick (`FrameEvent(14)` at `T + 15`, `SetTimeout(1.5)` at `T + 46`).

Live server instrumentation proved why that does **not** happen in DST:
- **`GetTickTime()` returns `f32(1.0 / 30.0) = 0.033333335071802139`** (promoted to `f64`).
- **`FRAMES` in Lua is `f64(1.0 / 30.0) = 0.033333333333333333`**.
- Because `FRAMES < GetTickTime()` by `1.738e-9 s`, `(k * FRAMES) / GetTickTime() = k - ε`, so `math.floor(tick + k - ε) + 1 == tick + k` **exactly**!
- **Result on `SGminotaur`:** `leap_attack_pre` `SetTimeout(1.5)` fires at exact **`+45` ticks**, and `leap_attack` `FrameEvent(14)` fires at exact **`T + 14`**, scheduling `GroundPound()` **Ring 1 (`DoTaskInTime(0)`) for `T + 15`** and **Ring 2 (`DoTaskInTime(0.2)`) for `T + 20`**.
- **Parity rule for `dst-lua` / `dst-core`:** `TheSim:GetTickTime()` **MUST** return `(1.0_f32 / 30.0_f32) as f64`, and `GetTime()` **MUST** return `(tick as f64) * ((1.0_f32 / 30.0_f32) as f64)`. Returning `f64(1.0/30.0)` would break every `FrameEvent(k)` in DST by `+1` tick!

### 5.2 Exact Within-Tick Engine Order & Authoritative Guardian Leap Timeline

Live server tracing proved that native **`AnimManager` runs AFTER Lua `Update(dt)` and BEFORE `PostUpdate(dt)`**:

1. `WallUpdate` -> Bullet `1/60 s` physics substeps (`OnPhysicsCollision` fires before `Update`) -> `PostPhysicsWallUpdate`
2. `Update(dt32)`: `RunScheduler` -> `StaticComponentUpdates` -> `UpdatingEnts` -> `SGManager:Update` (timeline/timeout/onupdate, then **`SGManager:UpdateEvents`**) -> `BrainManager:Update`
3. **Native `AnimManager` step** (advances active, non-paused, awake `AnimState` by `+dt32 * mult` and calls synchronous `Entity:PushEvent("animover" / "animqueueover")`):
   - Direct `ListenForEvent("animover")` callbacks execute **immediately on tick `T`**.
   - `StateGraphInstance:PushEvent("animover")` **buffers** the event into `SGManager.haveEvents`, so **`SG EventHandler("animover")` cannot execute until tick `T + 1`'s `SGManager:UpdateEvents()`**!
4. `PostUpdate` -> `OnEntityWake`/`OnEntitySleep`

This produces the exact live-verified Guardian leap timeline (`T = launch tick`):

| Tick | Engine Phase | `SG` State | `AnimFrame` | `AnimTime` | `AnimDone` | Authoritative Event |
| ---: | --- | --- | ---: | ---: | --- | --- |
| **`T + 0`** | `Update` (`SG`) | `leap_attack_pre -> leap_attack` | `0 / 15` | `0.0000` | `false` | `ontimeout` at exact `+45t`; `PlayAnimation("jump_atk_loop")`, `vel = dist / 0.5`, `mask = WORLD` |
| `T + 0` | `AnimManager` (POST) | `leap_attack` | **`1 / 15`** | `0.0333` | `false` | 1st of 15 native animation steps runs at end of launch tick |
| `T+1..13` | `Update` / `POST` | `leap_attack` | `1..13 -> 2..14` | `0.033..0.467` | `false` | Airborne motor override advances each tick |
| **`T + 14`** | `Update` (`SG`) | `leap_attack` | **`14 / 15`** | `0.4667` | `false` | **`FrameEvent(14)` fires!** `GroundPound()` schedules **Ring 1 (`T+15`)** & **Ring 2 (`T+20`)** |
| **`T + 14`** | `AnimManager` (POST) | `leap_attack` | **`14 / 15`** | **`0.5000`** | **`true`** | 15th step completes clip -> **`DIR:animover` + `DIR:animqueueover` fire**; `SG:PushEvent` buffers to `T + 15` |
| **`T + 15`** | `Physics` | `leap_attack` | `14 / 15` | `0.5000` | `true` | Completes 15th `1/30 s` physics travel interval (`15 * vel / 30 = dist`) |
| **`T + 15`** | `RunScheduler` | `leap_attack` | **`14 / 15`** | `0.5000` | `true` | **`GroundPound` Ring 1 executes** (`100` dmg) — **before** `jumpland()`! |
| **`T + 15`** | `SGManager:UpdateEvents` | `leap_attack -> pst / stun` | `14 -> 0` | `0.5000 -> 0` | `true` | **`SG:animover` executes** -> `jumpland()` -> transitions to `leap_attack_pst` or `stun`; clears motor & restores obstacle physics |
| **`T + 20`** | `RunScheduler` | `leap_attack_pst / stun` | `5` | `0.1667` | `false` | **`GroundPound` Ring 2 executes** (`T + 14 + 6 = T + 20`) |

**Conclusive Verdict:**
- `jump_atk_loop` is genuinely **15 frames (`0.500 s`)**, taking **15 native `AnimManager` steps** (`T+0 POST` through `T+14 POST`) and **15 physics travel intervals** (`15 * vel / 30 = dist`).
- Because `AnimManager` runs after `Update()` and `SG:PushEvent` buffers `"animover"` into `SGManager.haveEvents` for the next tick, the state spans **16 inclusive server ticks (`T+0 .. T+15`)**, holds **frame `14` on two consecutive server ticks** (`T+14` with `AnimDone=false`, `T+15` with `AnimDone=true` — directly explaining the repeated frame 14 observed in human client logs), and executes **Ring 1 damage immediately before `jumpland()` on landing tick `T+15`**!
- Every `N`-frame 30 fps clip started during `Update()` (regardless of whether called from `RunScheduler`, `SG:ontimeout`, or `SG:animover`) follows the exact universal law: **`DIR:animover` at `T + N - 1`**, **`SG:animover` at `T + N`** (e.g., `jump_atk_loop` 15f -> `DIR +14 / SG +15`, `atk_pre` 7f -> `DIR +6 / SG +7`, `stun_pre` 15f -> `SG +15`, `bite` 31f -> `SG +31` = 32 inclusive ticks `T+0..T+31`).

### 5.3 Complete Live `AnimState` Verification Summary (`#17`)

Every behavioral edge case queued in `#10` is now empirically settled on `dontstarve_dedicated_server_nullrenderer`:

| Edge Case | Live-Verified Rule |
| --- | --- |
| **Call-phase independence** | `PlayAnimation` called in `RunScheduler`, `SG:ontimeout`, or `SG:animover` produces identical offsets: `DIR` at `T + N - 1`, `SG` at `T + N`. |
| **Single non-looping clip events** | Fires **both** `animover` **and** `animqueueover` at clip end. |
| **Multi-clip queue (`Play(A)` + `Push(B)`)** | At end of `A` (`T + N_A - 1`): **switches immediately to `B` (`f=0, t=0, done=false`) BEFORE firing `animover`** (no `animqueueover`); **zero lost transition ticks** (`N_A + N_B` total). At end of `B` (`T + N_A + N_B - 1`): clamps to last frame, sets `done=true`, fires `animover` + `animqueueover`. |
| **Looping clip & softstop (`PushAnimation`)** | Loop wrap #1 fires `animover`, resets `t = 0`, and **latches `anim_done = true` permanently** for subsequent iterations. A `PushAnimation` queued onto a looping clip transitions at the end of loop #1 (if `anim_done == false`) or **immediately on the next `AnimManager` step** (if `anim_done == true`, i.e., after loop #1 has already wrapped). |
| **Non-30 fps & `SetDeltaTimeMultiplier`** | `GetCurrentAnimationLength()` always returns unscaled `num_frames / frame_rate` (`0.48s` for 12f @ 25fps at both `1x` and `2x`). Completion occurs on the first step where `t >= length` (`1x -> DIR +14 / SG +15`, `2x -> DIR +7 / SG +8`). |
| **`SetPercent(clip, p)`** | Freezes clip permanently (`paused = true`, `anim_done = true`), **never fires `animover`** (even at `p = 1.0`), `frame = floor(p * (num_frames - 1))`, and **`GetCurrentAnimationTime()` returns `p` directly**. |
| **`SetFrame` / `SetTime` / `FastForward` / `Pause` / Sleep** | `SetFrame(5)` -> `DIR +9 / SG +10` on 15f clip; `SetTime(0.2)` & `FastForward(0.2)` -> `DIR +8 / SG +9`; `Pause()`/`Resume()` and `OnEntitySleep` (`IsAsleep() == true`) freeze `AnimState` completely. |
| **Facing-dependent clips & geometry on `nullrenderer`** | Dedicated server actively tracks facing relative to default `45°` camera heading (`beefalo` `walk_pre` switches between 12f and 7f live) and computes live `GetSymbolPosition` and `GetVisualBB` using exact `1 / 150.0` art-pixel-to-world scaling. |

---

## 6. Clean-Room Rust `dst-anim` Crate Design

Designed for `@rust-architect` to integrate into the multi-crate workspace (`crates/dst-anim`). Zero Klei source, zero texture decoding, zero rendering dependencies, deterministic, and cheap to clone/snapshot across parallel RL workers.

### 6.1 Architecture & Memory Budget

Split immutable loaded game metadata (`Arc<AnimCatalog>`, shared read-only across all worlds/workers) from lightweight per-entity playback state (`AnimStateComponent`, ~128 bytes per entity):

| Data Tier | Contents | Memory Footprint (Full Game) | Load Strategy |
| --- | --- | ---: | --- |
| **Core Timing Catalog** (always loaded) | 2,358 banks, 24,617 clips: `(bank_hash, anim_hash, facing_mask, num_frames, frame_rate)` | **~0.8 MiB** | Parallel `rayon` scan of `data/anim/*.zip` + `anim_dynamic.zip`, skipping `40 * num_elements` bytes per frame (~50–100 ms cold load) |
| **Frame Visual BBs** (optional flag, default on) | 551,034 `[f32; 4]` bboxes for `GetVisualBB` | **~8.8 MiB** | Read inline during core scan (zero extra I/O) |
| **Build Symbol Sets** (always loaded) | 6,554 builds -> `Vec<u32>` sorted symbol hashes for `BuildHasSymbol` | **~0.6 MiB** | Read symbol header of `build.bin` and skip vertex buffer |
| **Symbol Element Transforms** (lazy per-bank) | Per-frame `(symbol_hash, m_tx, m_ty, m_a..m_d)` for `GetSymbolPosition` | **~0.1 MiB** for ~5 active banks | Indexed by `bank_hash -> ZipSource`; parsed lazily on first `GetSymbolPosition` call for that bank |

### 6.2 Core Rust Types & Public API (`crates/dst-anim/src/`)

```rust
// --- hash.rs ---
/// Klei 32-bit lowercase SDBM hash (matches 100% of anim.bin & build.bin hash tables).
pub fn klei_hash(s: &str) -> u32;

// --- facing.rs ---
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Facing {
    Right = 0,     // bit 0x01
    Up = 1,        // bit 0x02
    Left = 2,      // bit 0x04
    Down = 3,      // bit 0x08
    UpRight = 4,   // bit 0x10
    UpLeft = 5,    // bit 0x20
    DownRight = 6, // bit 0x40
    DownLeft = 7,  // bit 0x80
    None = 8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FacingModel { NoFaced, TwoFaced, FourFaced, SixFaced, EightFaced }

impl Facing {
    #[inline] pub const fn bit(self) -> u8 { if (self as u8) < 8 { 1u8 << (self as u8) } else { 0xff } }
    /// Quantizes world rotation relative to camera heading (default `45.0°` on dedicated server).
    pub fn from_rotation_deg(rot_deg: f32, camera_heading_deg: f32, model: FacingModel) -> Self;
}

// --- catalog.rs ---
#[derive(Clone, Copy, Debug)]
pub struct ClipMeta {
    pub facing_mask: u8,
    pub num_frames: u32,
    pub frame_rate: f32,
    pub bb_offset: u32, // slice start in AnimCatalog::frame_bbs
}

impl ClipMeta {
    #[inline] pub fn length_secs(&self) -> f32 { (self.num_frames as f32) / self.frame_rate }
}

pub struct AnimCatalog {
    /// (bank_hash, anim_hash) -> SmallVec of facing variants (typically 1..3 entries).
    clips: HashMap<(u32, u32), SmallVec<[ClipMeta; 3]>>,
    bank_names: HashMap<u32, String>,
    anim_names: HashMap<u32, String>,
    frame_bbs: Vec<[f32; 4]>,
    build_symbols: HashMap<u32, Vec<u32>>, // build_hash -> sorted symbol_hashes
    /// Lazy lookup for GetSymbolPosition: bank_hash -> list of archive paths.
    bank_sources: HashMap<u32, Vec<ArchiveRef>>,
    symbol_cache: RwLock<HashMap<u32, Arc<BankSymbolFrames>>>,
}

impl AnimCatalog {
    /// Load all anim.bin + build.bin metadata from installed DST `data/` directory.
    pub fn load_from_dst_data_dir(data_dir: &Path, load_frame_bbs: bool) -> Result<Self, AnimError>;
    /// Load from raw bytes (for deterministic unit tests without Steam installed).
    pub fn insert_anim_bin(&mut self, bytes: &[u8]) -> Result<(), AnimError>;
    pub fn insert_build_bin(&mut self, bytes: &[u8]) -> Result<(), AnimError>;
    /// Exact facing-aware clip lookup: matches `(clip.facing_mask & facing.bit()) != 0`,
    /// falling back to `0xff` or first variant if facing is `Facing::None`.
    pub fn resolve_clip(&self, bank_hash: u32, anim_hash: u32, facing: Facing) -> Option<&ClipMeta>;
    pub fn build_has_symbol(&self, build_hash: u32, symbol_hash: u32) -> bool;
    pub fn symbol_transform(&self, bank_hash: u32, anim_hash: u32, facing: Facing, frame: u32, symbol_hash: u32)
        -> Option<SymbolTransform>;
}

// --- player.rs ---
#[derive(Clone, Debug)]
pub struct QueuedClip {
    pub anim_hash: u32,
    pub looping: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnimEventKind {
    AnimOver,
    AnimQueueOver,
}

#[derive(Clone, Debug)]
pub struct AnimState {
    pub bank_hash: u32,
    pub build_hash: u32,
    pub skin_build_hash: u32,
    pub current_anim_hash: u32,
    pub current_looping: bool,
    pub queue: SmallVec<[QueuedClip; 3]>,
    /// Elapsed clip playhead in seconds (or raw `pct` when `percent_mode == true`).
    pub time_secs: f32,
    pub percent_mode: bool,
    pub delta_time_mult: f32,
    pub paused: bool,
    pub anim_done: bool,
    pub animate_while_paused: bool,
    pub facing: Facing,
    pub layer: u8,
    pub scale: [f32; 3],
    pub mult_colour: [f32; 4],
    pub add_colour: [f32; 4],
    pub override_builds: SmallVec<[u32; 2]>,
    pub symbol_overrides: HashMap<u32, (u32, u32)>, // sym -> (build_hash, override_sym_hash)
    pub symbol_mult_colours: HashMap<u32, [f32; 4]>,
}
```

### 6.3 Live-Calibrated Virtual Playback State Machine & Tick Contract

1. **Advancement (`step(&mut self, catalog: &AnimCatalog, dt32: f32, entity_asleep: bool, out_events: &mut Vec<AnimEventKind>)`):**
   - Runs in **Engine Phase 5: AFTER Lua `Update(dt32)` and BEFORE `PostUpdate(dt32)`** (`#17`).
   - If `self.paused`, `entity_asleep`, or `self.current_anim_hash == 0`, return immediately (no advance, no events).
   - **Softstop check on latched looping clip:** If `self.current_looping && self.anim_done && !self.queue.is_empty()`:
     - Pop next `QueuedClip` immediately (`time_secs = 0.0`, `anim_done = false`, `percent_mode = false`) — matches live `PushAnimation("gore", false)` onto a looping clip after wrap #1 (`#17`).
   - Resolve `ClipMeta` via `catalog.resolve_clip(self.bank_hash, self.current_anim_hash, self.facing)`.
   - Advance `self.time_secs += dt32 * self.delta_time_mult`.
   - When `self.time_secs >= clip.length_secs()` (with `f32` epsilon tolerance `1e-5` so 44f/74f `f32` sums don't underflow):
     - **If `!self.queue.is_empty()`:**
       - Pop next `QueuedClip`, switch `current_anim_hash` / `current_looping`, reset `time_secs = 0.0`, `anim_done = false` **BEFORE** emitting `AnimEventKind::AnimOver` (no `AnimQueueOver`) — guarantees zero lost transition ticks and matches live `DIR:animover` observing the new clip with `AnimDone() == false`!
     - **Else if `self.current_looping`:**
       - Wrap `self.time_secs = 0.0` (modulo wrap), latch **`self.anim_done = true`**, emit `AnimEventKind::AnimOver`.
     - **Else (non-looping, queue empty):**
       - If `!self.anim_done`: set `self.anim_done = true`, clamp `time_secs = clip.length_secs()` (`GetCurrentAnimationFrame()` returns `num_frames - 1`), emit **`AnimEventKind::AnimOver` AND `AnimEventKind::AnimQueueOver`**!
2. **Exact Query & Geometry Rules (Live-Calibrated):**
   - `GetCurrentAnimationLength()` -> `clip.length_secs()` (**unscaled** by `delta_time_mult`).
   - `GetCurrentAnimationTime()` -> `self.time_secs` (returns raw `pct` directly after `SetPercent(clip, pct)`).
   - `GetCurrentAnimationFrame()` -> if `percent_mode` then `(time_secs * (num_frames - 1) as f32).floor() as i32`, else `((time_secs * clip.frame_rate).floor() as i32).clamp(0, num_frames as i32 - 1)`.
   - `SetPercent(clip, pct)` -> clears queue, switches `current_anim_hash`, sets `percent_mode = true`, `time_secs = pct`, `paused = true`, `anim_done = true`, emits **no** events.
   - `GetVisualBB()` -> `((bb_x - bb_w * 0.5) / 150.0, (bb_y - bb_h * 0.5) / 150.0, (bb_x + bb_w * 0.5) / 150.0, (bb_y + bb_h * 0.5) / 150.0)` scaled by `self.scale`.
   - `GetSymbolPosition(sym, ox, oy, oz)` -> transforms lazy-loaded frame element `(m_tx / 150.0, -m_ty / 150.0)` through billboard basis (`heading = 45°`, `pitch = 42.857°`, `1/150.0` world units/pixel) + entity world `Transform` position.
3. **Tick Ordering & `Lunar<T>` Lua Binding (`dst-lua` / `dst-sim`):**
   - `dst-sim` runs `AnimManager::step_all` **after `Update(dt32)` and before `PostUpdate(dt32)`** (`#17` Step 5), dispatching emitted `AnimEventKind` via `EntityScript:PushEvent("animover" / "animqueueover")` — which naturally runs direct listeners on tick `T` and buffers SG handlers into `SGManager.haveEvents` for tick `T + 1`!
   - Per Klei's `Lunar<T>` binding pattern (`#12`), `dst-lua` exposes all 111 `AnimState` methods on a mutable `_G.AnimState` table referenced by userdata `__index`, placing Tier-4 visual no-ops directly as Lua functions so LuaJIT eliminates them at zero FFI cost.
4. **Zero-Cost Determinism & Snapshotability:**
   - `AnimState` holds only plain values + tiny `SmallVec`/maps (~136 bytes per entity, zero pointers/GPU handles), so `Clone` snapshots the entire world's animation state in microseconds for counterfactual branching.
   - `AnimCatalog` is immutable `Arc<AnimCatalog>` shared across all parallel simulation threads.

### 6.4 Suggested Crate Dependencies & Module Boundaries

- `crates/dst-anim` depends ONLY on `zip` (or minimal inflate reader), `smallvec`, optional `rayon` (feature-gated for parallel cold load), and `dst-core` (for `EntityId` / math types if desired, or completely standalone!).
- Disjoint ownership for Wave 2 parallel builder: owns `crates/dst-anim/**` exclusively; exposes `AnimCatalog`, `AnimState`, `Facing`, `FacingModel`, `AnimEventKind`, and `klei_hash` to `crates/dst-lua` (which binds the Lua userdata methods) and `crates/dst-sim` (which steps active `AnimState` components each tick).
