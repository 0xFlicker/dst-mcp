# Clean-Room Rust Ancient Guardian Arena Simulator & Local Training Plan

This plan lays out the next-stage architecture to move beyond hand-tuned Lua
heuristics (`mod/scripts/dst_mcp/combat.lua`, 200 live attempts, `0` live kills,
peak ~80–85% boss HP) to a **high-speed clean-room Rust Boss Arena simulator**
(`dst-ag-sim`), a **side-by-side HTML5 visual parity verifier**, **local $0
Behavior Cloning + Reinforcement Learning**, and a **clean live DST MCP policy
plugin** — all while preserving Lag Compensation OFF and strict client-only
observability.

This document is intentionally portable so any workstation (macOS Apple Silicon,
Linux, or Windows) can clone this repository, read [GAME_ONTOLOGY.md](../GAME_ONTOLOGY.md)
and [docs/HANDOFF.md](HANDOFF.md), and build/verify the simulator independently.

> **Public-repo rule:** Never commit Klei game source (`scripts.zip`), `.local/`
> traces/demos/saves, OBS recordings, credentials, or private network/host info.
> Verify game mechanics against the operator's locally installed DST `scripts.zip`
> read in memory only.

---

## 0. Why a Clean-Room Rust Boss Arena Simulator?

1. **Speed gap:** Real-time Steam DST runs at `1x` (~6–10 minutes per episode =
   ~6–10 episodes/hour). A zero-allocation Rust 30 Hz arena simulator runs at
   `100,000–500,000+` env steps/sec per CPU core (millions of steps/minute across
   multi-core Apple Silicon or desktop CPUs), turning a 200-attempt weekend into
   100,000+ simulated fights in minutes at `$0` cloud cost.
2. **Scoped surface:** We do **not** need to simulate all of Don't Starve Together.
   The Ancient Guardian arena is a bounded ~`40×40` unit brick island with a fixed
   set of entities and well-understood stategraphs:
   - Wilson (movement, melee attack cadence, hit-flinch, eating, crafting, equip/drop/pickup, sanity/health/hunger/light).
   - Ancient Guardian (`minotaur`: Phase 1 & Phase 2 stategraph, melee bite/gore, `paw_loop` + straight-line charge + pillar stun, Phase 2 `jump_atk_pre` leap + 2-ring GroundPound + `bigshadowtentacle` spawns).
   - Pillars (`pillar_ruins` permanent columns + falling/fallen `ruins_cavein_obstacle` charge barriers + falling ceiling damage).
   - Sanity & nightmare shadows (`crawlinghorror`, `terrorbeak`, `ruinsnightmare` — attack windup, `animqueueover` hit-teleport window, sanity restore on kill).
   - Light sources (carried lantern/torch fuel drain, dropped stationary lantern, `wormlight_lesser` 60s linear radius shrink + `CanEntitySeeTarget` blindness threshold, ambient `flower_cave` lights, Charlie darkness damage).
   - **Realistic Lag-Compensation-OFF RTT queue:** Configurable `150–250ms` command
     delay + jitter ring buffer between policy action emission and server-tick execution
     (the single biggest sim-to-real failure mode discovered in live Attempts 1–200).

---

## 1. Proposed Workspace Layout (Next Commit)

Keep the simulator cleanly isolated from the live MCP bridge and Lua mod:

```text
sim/
├── dst-ag-sim/               # Rust crate (pure simulation + PyO3/C-ABI + CLI)
│   ├── Cargo.toml
│   ├── src/
│   │   ├── lib.rs            # Public Env API (reset, step, observe, action_mask)
│   │   ├── config.rs         # Exact DST tuning constants & domain randomization
│   │   ├── arena.rs          # Arena geometry (passable polygon, permanent pillars, flowers)
│   │   ├── guardian.rs       # Ancient Guardian P1/P2 stategraph, charge, leap, GroundPound
│   │   ├── shadows.rs        # Crawling Horror, Terrorbeak, Ruins Nightmare, Tentacles
│   │   ├── player.rs         # Wilson physics, Frame 8 hit / Frame 13 chainattack, armor, light, craft
│   │   ├── latency.rs        # 150–250ms Lag-Comp-OFF RPC delay queue
│   │   ├── obs.rs            # Camera-invariant ego-centric feature builder
│   │   ├── replay.rs         # Load .jsonl human demos & bot traces for parity checks
│   │   └── bin/
│   │       ├── parity.rs     # Snippet parity benchmark against recorded live traces
│   │       └── bench.rs      # Throughput benchmark (steps/sec, 1 vs N threads)
│   └── tests/                # Deterministic mechanics & adversarial truth-gate tests
├── viewer/
│   └── index.html            # Zero-dependency HTML5 2D Canvas replay & live-vs-sim comparator
└── train/
    ├── dataset.py            # Parse .local/human-demos/*.jsonl -> (obs, action) transitions
    ├── bc.py                 # Behavior Cloning kickstart (PyTorch MPS / CUDA / CPU)
    ├── ppo.py                # Vectorized PPO over Rust env (domain-randomized, outcome reward)
    └── eval.py               # Held-out seed + RTT + checkpoint evaluation & JSON replay export
```

---

## 2. Clean-Room Mechanics Specification (Must Match Installed DST Build 768736)

Verify every constant below against the locally installed DST `scripts.zip` in
memory (never copy Klei code into the repo) and cross-check against our live
Attempt 1–200 findings in [docs/HANDOFF.md](HANDOFF.md):

### 2.1 Arena & Starting Kit (Day 9.74 World 7 Checkpoint + Domain Randomization)
- **Nominal arena:** Extract the exact passable brick island boundary, 6 permanent
  `pillar_ruins` positions, and nearby `flower_cave` positions from one recorded
  live trace (`.local/human-demos/*.jsonl` or `.local/guardian-fight-01/*-trace.json`)
  as the **evaluation reference layout**, plus randomized pillar/flower/island
  perturbations during training to prevent coordinate memorization.
- **Nominal Day 9.74 starting kit:** Wilson `150 HP`, `148 hunger`, `36 sanity`,
  `38.7%` fresh Ham Bat (`~41.2 dmg` decaying over fight), `2` Football Helmets
  (`80%` absorption, `315` durability each) + `7` pigskins + grass/twigs (rope/hat/torch
  crafting), `79%` Lantern + `18` lightbulbs, `23%` Torch, `2` Lesser Glow Berries,
  `3` raw Blue Caps (`+20 HP / -15 San`), `1` stale Meat.
- **Training randomization:** Perturb starting HP (`90–150`), sanity (`0–80`),
  hambat freshness (`0.25–0.90`), helmet durability, lantern fuel, AG spawn angle,
  and pillar offsets so the policy generalizes beyond one frozen snapshot.

### 2.2 Wilson Combat, Light & Timing
- **Tick rate:** `30 Hz` (`dt = 1/30 s`).
- **Move speed:** `6.0 u/s` normal.
- **Melee swing:** Weapon damage (`hambat`: `59.5 * (0.5 + 0.5 * freshness)`,
  `spear`: `34.0`), hit lands at **Frame 8** (`~0.267s`), server-side chained
  `AttackButton` (`chainattack_cb`) opens at **Frame 13** (`~0.433s`); movement
  cancel available after Frame 8.
- **Hit flinch:** Taking damage interrupts current movement/crafting for the DST
  hit-state window (`~0.20–0.27s`).
- **Light & Charlie:**
  - Carried lit lantern (`r ~ 5.5u`, `468s` full; each bulb `+90s`), dropped lantern
    remains stationary on ground and illuminates area while freeing hands for Ham Bat.
  - `wormlight_lesser` glows for `60s` with linearly shrinking radius; `IsInLight`
    holds until `60s`, while effective targeting visibility (`CanEntitySeeTarget`)
    degrades sharply in the final ~`35–39s`.
  - Complete darkness triggers Charlie's strike timer (`-100 HP` raw -> `-20 HP`
    through helmet, `-20 sanity`).
- **Crafting:** Requires standing still (`not moving`) and holding the build window
  (`~1.0–1.2s`); hit-flinch or movement cancels the craft.

### 2.3 Ancient Guardian (`minotaur`)
- **Health:** `10,000 HP`; transitions to **Phase 2** (`shadow_aligned`) at `<= 60%`
  (`6,000 HP`).
- **Attacks & States:**
  - **Melee (`atk` / `bite` / `gore`)**: close-range swipe when target is within
    melee reach (`~4.5u`), `100` raw damage (`20 HP` through Football Helmet).
  - **Charge (`paw_loop` -> `atk` charge)**: paws ground (`~1.3–1.5s`), locks
    charge heading, charges at high speed (`~17 u/s`) with `~2.2u` collision capsule.
    Hitting Wilson deals `100` raw damage (`20 HP` armored) + knockback.
  - **Pillar Slam (`stun_pre` -> `stun_loop` -> `stun_pst`)**: colliding with a
    permanent `pillar_ruins` (`r ~ 1.8u`) or fallen `ruins_cavein_obstacle`
    (`charge_barrier`, `r ~ 1.2u`) stuns AG for the full stun window (`~7–9s`
    effective punish window, shortened/shaken on pillar drop) and spawns falling
    ceiling debris (`fall1..4`, `-40 HP` armored if Wilson stands under `r ~ 3.0u`)
    creating new `ruins_cavein_obstacle` barriers `0.5s` after landing.
  - **Phase 2 Leap (`jump_atk_pre` -> `jump_atk_loop` -> `jump_atk_pst` / `stun_jump_pre`)**:
    `jump_atk_pre` tracks Wilson and **locks landing target at exact `1.00s`**,
    leaps, and triggers a 2-ring **GroundPound** (Ring 1 `4.0u` + overshoot, Ring 2
    `5.35u`, `100` raw / `20 HP` armored, Ring 2 persisting `0.20–0.40s` into
    `stun_jump_pre -> stun_loop`). Missing Wilson stuns AG (leap stun); hitting
    Wilson or landing spawns `bigshadowtentacle` hazards nearby.

### 2.4 Sanity Shadows & Tentacles
- **Sanity aura & spawning:** Standing near AG / in caves drains sanity; below
  `15%` sanity (`<= 30/200`), `crawlinghorror` (`300 HP`, `20` raw -> `4 HP`
  armored, `3.0 u/s`, `+15` sanity on kill) and `terrorbeak` (`400 HP`, `50` raw
  -> `10 HP` armored, `7.0 u/s`, `+33` sanity on kill) spawn and aggro Wilson.
- **`SGshadowcreature` teleport window (critical for parity!):** Taking a hit
  teleports the shadow away **except** while inside `State "attack"` (`StateTag("attack")`
  held until `animqueueover` ~`1.10s`). Pre-hitting a Crawling Horror (`<= 4.3u`
  vs its `3.0u` trigger) or post-hitting after `0.84s` (before Terrorbeak's `1.50s`
  cooldown reset) matches real DST kiting.
- **`bigshadowtentacle`:** Stationary Phase 2 arena hazard with `atk_pre` -> `atk`
  swipe; must be hard-avoided by movement.

### 2.5 Lag-Compensation-OFF Latency Model
- Maintain a FIFO command queue with configurable per-episode RTT mean
  (`150–230ms`) and per-command jitter (`±30ms`).
- Every action emitted at tick `t` takes effect on the server state at
  `t + delay_ticks`, while observations returned to the policy reflect the
  latest client-visible state. This forces the learned policy to anticipate
  windups and move decisively rather than relying on impossible `0ms` reactions.

---

## 3. Observation & Action Space (Camera-Invariant)

### 3.1 Observation Space (Fixed-Size Float Vector, Ego-Centric World-Space)
All positions and velocities are represented relative to Wilson in world-space
`(dx, dz)` — **100% invariant to camera rotation (`Q`/`E`)** and strictly limited
to client-visible information (no hidden AG HP bar, no hidden server RNG seeds;
note: optional auxiliary head during *training only* may predict AG HP from
damage dealt, but the actor never reads hidden server HP):
- **Wilson (`~28` floats):** `hp/150`, `hun/150`, `san/200`, `vel_x`, `vel_z`,
  `moving`, `busy`, `attacking`, `in_light`, `light_val`, `glow_rem/60`,
  `hands_onehot` (`hambat/lantern/torch/other`), `hambat_pct`, `lantern_pct`,
  `head_pct`, `hat_cnt/4`, `torch_cnt/3`, `glow_cnt/3`, `blue_cnt/5`,
  `bulb_cnt/20`, `grass_cnt/40`, `twigs_cnt/40`, `skin_cnt/10`, `swing_cd`,
  `flinch_rem`, `craft_rem`, `island_clearance_8dir[8]`.
- **Ancient Guardian (`~20` floats):** `visible`, `rel_x/25`, `rel_z/25`, `dist/25`,
  `facing_cos`, `facing_sin`, `vel_x/18`, `vel_z/18`, `p2_flag`,
  `anim_onehot` (`idle/walk/paw/charge/melee/stun_pre/stun_loop/stun_pst/jump_pre/jump_loop/dead`),
  `anim_elapsed`, `locked_leap_rel_x/25`, `locked_leap_rel_z/25`.
- **Nearest `K=6` Pillars (`6 × 6 = 36` floats):** `exists`, `rel_x/25`, `rel_z/25`,
  `is_permanent`, `is_falling`, `is_barrier`.
- **Nearest `K=4` Shadows (`4 × 9 = 36` floats):** `exists`, `rel_x/25`, `rel_z/25`,
  `is_terrorbeak`, `is_ruinsnightmare`, `attacking`, `atk_elapsed`, `can_hit`, `dist/25`.
- **Nearest `K=4` Tentacles (`4 × 4 = 16` floats):** `exists`, `rel_x/25`, `rel_z/25`, `attacking`.
- **Dropped Light & Nearest Flowers (`~12` floats):** dropped lantern `(exists, rel_x, rel_z, dist)`,
  nearest 2 lit `flower_cave` `(rel_x, rel_z, radius)`.
- **Total:** `~156` compact floats — trivially small for a fast `256×256` MLP or
  `256`-unit GRU (`<0.5ms` forward pass on CPU/MPS/CUDA).

### 3.2 Action Space (Factored Discrete — No Camera Control Needed)
Decide at **10 Hz** (every 3 simulation ticks; mirrors human reaction/RPC cadence
and fits easily inside live loopback HTTP RTT):
- **Movement head (`17` choices):** `0 = STOP/HOLD`, `1..16 = 16-compass world-space directions`
  (maps cleanly to `RPC.DirectWalking(cos θ, sin θ)` / `RPC.StopWalking`).
- **Action head (`14` choices):**
  0. `NONE` (just move/hold)
  1. `ATTACK_AG`
  2. `ATTACK_NEAREST_BEAK`
  3. `ATTACK_NEAREST_CRAWLER`
  4. `EQUIP_HAMBAT`
  5. `EQUIP_LANTERN`
  6. `EQUIP_TORCH`
  7. `DROP_LANTERN`
  8. `PICKUP_LANTERN`
  9. `EAT_GLOWBERRY`
  10. `EAT_BLUECAP`
  11. `CRAFT_FOOTBALLHAT`
  12. `CRAFT_TORCH`
  13. `REFUEL_LANTERN`

*(Camera rotation is intentionally excluded: both human `DirectWalking`/`LeftClick`
RPCs and simulator observations are world-space, so camera heading has zero effect
on combat mechanics.)*

---

## 4. Phased Execution Plan & Acceptance Gates

### Phase 1 — Rust Core + HTML5 Visual Verifier + `$0` Adversarial Truth Gate
**Deliverables:**
- `sim/dst-ag-sim` crate passing `cargo test` with deterministic seeded resets.
- `sim/viewer/index.html` rendering arena polygon, pillars, falling rocks, AG
  charge cone / leap rings, tentacles, light circles, shadows, Wilson vitals,
  and an interactive timeline scrubber for BOTH `.local/human-demos/*.jsonl`
  and simulator rollout `.json` exports.
- `cargo run --release --bin parity` replaying real recorded snippets from
  human demos (`.local/human-demos/*.jsonl`) and heuristic attempts (`#194`,
  `#195`, `#199`, `#200`) to measure physics/stategraph drift.

**Mandatory `$0` Truth Gate (must ALL pass before training):**
1. **Reachability:** Either a replayed human winning run OR a clean scripted
   baseline kills AG (`10,000 -> 0 HP`) inside `dst-ag-sim` under `180ms` RTT.
2. **Zero-takeover:** Actor receives only the 156-float client-visible obs vector;
   zero hidden AG HP, RNG, or server shortcuts.
3. **Opponent fairness:** AG damage, speed, charge radius, leap lock (`1.00s`),
   GroundPound rings (`4.0u`/`5.35u`), and shadow teleport timing match build
   `768736` constants (verified in `tests/`).
4. **Random floor:** Uniform random policy achieves `0%` kills across 200 seeds
   and dies quickly (`<60s` median).
5. **Terminal-once & alive mask:** Done flag fires strictly once on kill/death/timeout;
   no phantom post-death rewards or double-resets.
6. **Train/eval lock:** Exact same `obs.rs` feature builder and latency queue run
   in training, offline eval, and the live bridge adapter.

### Phase 2 — Behavior Cloning (BC) Kickstart from Human Demos (+ Top Bot Segments)
**Deliverables:**
- `sim/train/dataset.py` mapping `.local/human-demos/*.jsonl` frames + `rpcs`
  onto `(obs_156, move_17, action_14)` targets (human runs weighted highest;
  optional high-quality Phase 1 / Phase 2 segments from `#194`/`#195`/`#200`
  where Wilson took 0 damage).
- `sim/train/bc.py` training a compact PyTorch MLP/GRU policy locally (MPS on
  Apple Silicon or CUDA on desktop GPU; minutes per run, `$0` cloud spend).
- Export BC rollout videos/traces to `sim/viewer/index.html` and inspect behavior
  visually before starting RL (checks for pillar hiding, lantern discipline,
  shadow dismissal, and leap dodging).

### Phase 3 — Untethered Outcome RL (Vectorized PPO, `$0` Local Compute)
**Deliverables:**
- PyO3 / shared-library vectorized wrapper exposing `N = 64..512` parallel Rust
  arenas to Python (`sim/train/ppo.py`), targeting `>200k` steps/sec locally.
- **Reward design (outcome-dominant, anti-reward-hacking):**
  - Terminal: `+10.0` on AG kill, `-10.0` on Wilson death or timeout (`900s`).
  - Dense minimal progress: `+5.0 * (ag_damage_dealt / 10000)` (strictly capped
    to `+5.0` total so farming damage without surviving can never beat winning),
    `-0.0005` per step time pressure (prevents infinite running/stalling), and
    tiny sanity/shadow kill completion bonus (`+0.05` on shadow kill) ONLY if
    needed during early exploration — annealed to `0` in final fine-tuning.
- **Curriculum + Domain Randomization:**
  1. Stage A: BC-warm-started PPO on full arena with `100–220ms` RTT randomization.
  2. Stage B: Widen RTT (`120–260ms`), pillar positions, starting HP/sanity, and
     lantern fuel; evaluate on held-out Day 9.74 exact checkpoint (`200` eval seeds).
- **Promotion bar:** `>= 80%` win rate on the exact Day 9.74 checkpoint at `200ms`
  RTT with `0` sim exploits verified visually in `sim/viewer/index.html`.

### Phase 4 — Live Steam DST Deployment & Verification
**Deliverables:**
- Add a single thin, opt-in live policy actuator to `mod/modmain.lua` + `src/bridge.mjs`
  (`dst_policy_step` / 10 Hz loopback endpoint) that takes the model's exact
  `(move_17, action_14)` output and issues native `SendRPCToServer` calls
  (`DirectWalking`, `StopWalking`, `AttackButton`, `UseItemFromInvTile`,
  `DropItemFromInvTile`, `MakeRecipeFromMenu`) using the exact same `obs` fields
  recorded by `demo_rec`. Keep `combat.lua` untouched as a separate fallback/baseline.
- **Shadow-mode check:** Run the trained model passively against live recorded
  frames and verify action latency (`<5ms` inference) and sensible decisions.
- **Live acceptance run (Lag Compensation OFF, real Steam DST, immutable Day 9.74 checkpoint):**
  - Record live attempts via OBS + `dst_demo_record` (`source: "bot"`).
  - Verify genuine live Ancient Guardian death (`ag.dead == true`, `minotaurhorn` /
    `atrium_key` / `minotaurchest` observed in `dst_observe`), save both shards,
    and update `docs/HANDOFF.md`, `NOTES.md`, and `RESEARCH_STATE.json` honestly.

---

## 5. Multi-Machine Workflow (Playing on Windows PC, Building Sim on Mac)

The repository is split cleanly so live Steam play and simulator development
proceed in parallel without stepping on each other:

1. **Git carries all code & plans:** `mod/`, `src/`, `scripts/`, `docs/`, `sim/`
   (zero `.local/` data, zero Klei source).
2. **`.local/` stays strictly local and syncs out-of-band:**
   - Windows PC generates `.local/human-demos/<run_id>.jsonl` via
     `node scripts/play-arena.mjs` and holds historical bot traces in
     `.local/guardian-fight-01/*-trace.json`.
   - The simulator workstation (e.g., Apple Silicon Mac) pulls code from Git and
     copies only the needed `.jsonl` / `-trace.json` files into its own local
     ignored `.local/` folder over private LAN/SSH (`rsync`/`scp`) to run
     `parity.rs`, `viewer/index.html`, and `bc.py`.
   - Trained policy weights (`.pt` / `.onnx`, kept in `.local/models/`) copy back
     to the Windows PC for Phase 4 live Steam DST verification.
