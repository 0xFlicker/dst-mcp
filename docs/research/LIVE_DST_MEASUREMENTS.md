# Live macOS DST Server Ground-Truth Measurements

**Target build:** Don't Starve Together **768999** (`APP_BUILD_DATE = "731"`, `APP_BUILD_TIME = "18:02:47"`, `OSX`, `x86_64` Mach-O dedicated server `dontstarve_dedicated_server_nullrenderer` executing under Rosetta 2 on Apple M5 Max, 18 cores, 36 GiB RAM).  
**Evidence classification:** Every table below distinguishes **(a) Live Server** (authoritative headless dedicated-server ticks measured directly on build 768999), **(b) Binary Cross-Check** (read-only inspection of the installed Mach-O executable), and **(c) Save Artifact Inspection** (real generated Overworld and Caves saves inside gitignored `.local/live_harness/`). Zero Klei source, personal saves, credentials, or private host paths are included.

---

## 1. Isolated Reproducible Headless Server Harness

A self-contained, zero-mutation headless harness lives in gitignored `.local/live_harness/` (`run_probe.mjs`, `probes/*.lua`, `storage/`, `clean_env/`, `logs/`, `out/`):

- **Zero Steam mutation & zero mods:** Because the macOS server binary resolves `../mods` relative to its data directory after entering `data/`, `.local/live_harness/clean_env/` creates a real `data/` directory containing symlinks to the installed `data/*` children, an empty `mods/modsettings.lua`, and symlinks to the binary and `Library`/`Resources`. Dedicated-server startup logs `No mods registered` without modifying the Steam installation.
- **Offline mode (zero token, zero network):** Launching with `-offline -console -skip_update_server_mods -bind_ip 127.0.0.1 -port 11009` (`11010` for Caves) and `offline_cluster = true`, `lan_only_cluster = true`, `pause_when_empty = false` in `cluster.ini` boots both Overworld (`default`) and Caves (`preset = "DST_CAVE"`) cleanly with no `cluster_token.txt` and no Steam login. Note: LAN-only mode enforces `server_port ∈ [10998, 11018]`.
- **Direct probe injection:** Piping `dofile("<harness>/probes/<probe>.lua")` over stdin executes directly in the server's global Lua environment (`type(dofile) == "function"`, `type(loadfile) == "function"`, `type(io) == "table"`). Structured JSONL results are emitted with `< 2 KB` lines because DST's `print()` truncates lines at **4,073 payload bytes** (`4096` byte line buffer minus timestamp/prefix).
- **Clean teardown:** Every probe completes with `c_shutdown(false)` (or `c_shutdown(true)` when capturing saves) and exits with code `0`; `pgrep -fl dontstarve` confirmed zero leftover processes.

---

## 2. Build, Clock Precision, and Native Lua Limits (`#12`)

### 2.1 Clock & Tick Precision (Live Server)

| Expression | Exact Observed Value | Notes |
| --- | --- | --- |
| `_VERSION` | `"Lua 5.1"` | Custom Klei Lua 5.1.4 build |
| `GetTickTime()` | `0.033333335071802139` | **`f32(1.0 / 30.0)` promoted to `f64`** |
| `FRAMES` | `0.033333333333333333` | `f64(1.0 / 30.0)` defined in Lua |
| `GetTickTime() == FRAMES` | **`false`** | **`FRAMES < GetTickTime()`** by `+1.738e-9 s` |
| `GetTime() == GetTick() * GetTickTime()` | **`true`** | Exact product (`tick 14 -> 0.46666669100522995`) |

> **Critical parity invariant:** Because `FRAMES` (`f64`) is strictly less than `GetTickTime()` (`f32`), `SGManager:Sleep`'s `math.floor(GetTick() + (k * FRAMES) / GetTickTime()) + 1` evaluates `k * FRAMES / GetTickTime() = k - ε`, so `math.floor(...) + 1 == k` exactly (e.g., `14 * FRAMES -> +14` ticks, `1.5 s -> +45` ticks). A Rust host that mistakenly returns `f64(1.0 / 30.0)` from `GetTickTime()` would shift **every** `FrameEvent(k)` and exact-tick `SetTimeout` in the game late by **+1 tick**!

### 2.2 Native Lua Compiler Limits (Live Server `loadstring` Sweep)

| Limit | Measured Max Passing | First Failing Value | Exact Error Message |
| --- | ---: | ---: | --- |
| `LUAI_MAXUPVALUES` | **160** | **161** | `function at line 162 has more than 160 upvalues` |
| `LUAI_MAXVARS` | **200** | **201** | `function at line 1 has more than 200 local variables` |

Matches `@dep-analyst`'s Mach-O disassembly (`LUAI_MAXUPVALUES = 0xA0 = 160`, `LUAI_MAXVARS = 200`).

### 2.3 Native Builtin Reference Vectors (Live Server)

- **`os` keys (4):** `clock`, `date`, `difftime`, `time` (restricted sandbox subset).
- **`bit` keys (6, unsigned 32-bit):** `band`, `bnot`, `bor`, `bxor`, `lshift`, `rshift` (no `arshift`).
  - `bit.bnot(0) = 4294967295`, `bit.lshift(1, 31) = 2147483648`, `bit.rshift(-1, 1) = 2147483647`, `bit.band(-1, 0xff) = 255`.
- **`hash(s)` & `smallhash(s)` (identical 32-bit case-insensitive SDBM lowercase):**
  - `"" -> 0`, `"a" -> 97`, `"axe" -> 809237966`, `"abc" / "ABC" -> 807794786`, `"wilson" / "WILSON" / "Wilson" -> 75779832`, `"minotaur" / "MINOTAUR" -> 2248347495`, `"rook" -> 4011903417`, `"attack" -> 1932096648`, `"jump_atk_loop" -> 1877756252`.
- **`toarray(...)` & `toarrayornil(...)`:**
  - `toarray()` -> `{}` (`#t = 0`, `t.n = nil`); `toarray(1, nil, 3)` -> `{[1]=1, [3]=3}` (`#t = 3`, `t.n = nil`).
  - `toarrayornil()` -> `nil`; `toarrayornil(nil)` -> `nil`; `toarrayornil(nil, nil)` -> `nil`; `toarrayornil(false)` -> `{[1]=false}` (`#t = 1`); `toarrayornil(1, nil, 3)` -> `{[1]=1, [3]=3}` (`#t = 3`); `toarrayornil(nil, 20)` -> `{[2]=20}` (`#t = 2`).
- **`anglediff(a, b)` (single-precision `f32`, signed `a - b` wrapped to `(-180, 180]`):**
  - `(0, 90) -> -90.000007629395`, `(90, 0) -> 90`, `(350, 10) -> -20.000022888184`, `(10, 350) -> 20.000022888184`, `(0, 180) -> 180`.
- **`perlin(x, y, z)`:** `(0, 0, 0) -> 0.5000000000`, `(0.1, 0.2, 0.3) -> 0.6756146244`, `(1.5, 2.5, 3.5) -> 0.5625000000`.
- **Global C functions (`_G`, 51 sorted):** `VisitURL`, `anglediff`, `assert`, `collectgarbage`, `createTable`, `dofile`, `error`, `gcinfo`, `getfenv`, `getmetatable`, `hash`, `ipairs`, `kleifileexists`, `kleiloadlua`, `kleiregistermods`, `load`, `loadstring`, `module`, `newproxy`, `next`, `pairs`, `pcall`, `perlin`, `rawequal`, `rawget`, `rawset`, `require`, `requireeventfile`, `select`, `setfenv`, `setmetatable`, `smallhash`, `string_search_subwords`, `stringidsorter`, `toarray`, `toarrayornil`, `tonumber`, `tostring`, `tracked_assert`, `type`, `unpack`, `utf8char`, `utf8strlen`, `utf8strtolower`, `utf8strtoupper`, `utf8substr`, `walltime`, `xpcall`.
- **Metatable method counts (live `getmetatable(ud).__index`):** `AnimState` = **111** methods, `Physics` = **46** methods (confirming `Physics:GetSpeed` does not exist).

---

## 3. Exact Within-Tick Engine Callback Pipeline (Live Server)

Instrumenting `UpdateLooper` (`WallUpdate`, `OnUpdate`, `PostUpdate`), `RunScheduler`, custom component `OnUpdate`, `SGManager:Update` + `UpdateEvents`, `BrainManager:Update`, `OnPhysicsCollision`, `OnEntityWake`, `OnRemoveEntity`, and direct vs SG `animover`/`animqueueover` listeners across 30 ticks proved the exact execution order:

```text
[Wall Frame (~22–24 ms wall_dt; 1–2 wall frames per 30 Hz sim tick)]
  1. WallUpdate(wall_dt)                      -- UpdateLooper:OnWallUpdate, RPC queue, active area
  2. Native Bullet Physics Step               -- stepSimulation(wall_dt, maxSubSteps, 1/60)
     └─> OnPhysicsCollision(g1, g2, ...)      -- Fires BEFORE Update()! Multiple substeps possible
  3. PostPhysicsWallUpdate(wall_dt)
  [When sim accumulator advances GetTick() by +1 (30 Hz):]
  4. Update(dt = GetTickTime() = f32(1/30))
     4a. RunScheduler(tick)                   -- DoTaskInTime(0) & DoTaskInTime(1*FRAMES) both run at T+1
     4b. StaticComponentUpdates(dt)
     4c. UpdatingEnts -> cmp:OnUpdate(dt)     -- includes UpdateLooper:OnUpdate
     4d. SGManager:Update()
         - timeline TimeEvent / FrameEvent & ontimeout & state onupdate
         - SGManager:UpdateEvents()           -- drains events buffered BEFORE this tick!
     4e. BrainManager:Update(tick)            -- BT:Update()
  5. Native AnimManager Step                  -- AFTER Update(), BEFORE PostUpdate()!
     └─> Advances AnimState by +dt32
     └─> Fires synchronous Entity:PushEvent("animover" / "animqueueover")
         • Direct ListenForEvent callbacks run IMMEDIATELY on tick T
         • StateGraphInstance:PushEvent BUFFERS them into SGManager.haveEvents -> runs at tick T+1!
  6. PostUpdate(dt)                           -- EmitterManager, UpdateLooper_PostUpdate
  7. Native Activation / Deferred Teardown    -- OnEntityWake / OnEntitySleep / native OnRemoveEntity
```

Additional verified details:
- C++ caches the Lua `Update`/`PostUpdate`/`StaticUpdate`/`WallUpdate` closures at startup; mutating `_G.Update` after boot does not intercept engine calls.
- Calling `ent:Remove()` inside `RunScheduler` triggers `OnRemoveEntity(guid)` **synchronously** during `Remove()` and again during post-`PostUpdate` native cleanup.
- Newly created entities stay un-woken until step 7 (`OnEntityWake`) of their spawn tick, so `AnimState` begins advancing on the tick after spawn unless already awake.

---

## 4. Spatial Query Matrix (`TheSim:FindEntities`, `CountEntities`, `FindEntities_Registered`) (`#9`)

All tests executed on live server with tagged isolated test entities (`r = 10.0`):

| Dimension | Measured Behavior (Live Server) |
| --- | --- |
| **Distance metric** | **3D Euclidean** (`dx² + dy² + dz² ≤ r²`), **NOT** 2D X/Z! `(0, 10.0, 0)` matched; `(0, 10.001, 0)` and `(0, 20, 0)` missed; `(8, 6.0, 0)` (`d=10.0`) matched; `(8, 6.1, 0)` (`d=10.06`) missed. |
| **Exact boundary** | **Inclusive (`≤ r`)**: `9.999`, `9.9999`, `10.0` matched (`FindEntities = 1`, `CountEntities = 1`); `10.0001`, `10.001` missed on +X axis, 45° diagonal, and negative coordinates. |
| **Physics radius** | **Strictly origin-based** (ignores capsule radius): `r = 2.35` obstacle matched at `dx = 9.999, 10.0` and missed at `dx = 10.001, 10.5, 11.0, 12.0`. |
| **Ordering & tie-break** | Strictly ascending distance sort (`{5,1,4,2,3} -> {1,2,3,4,5}`). On exact distance ties (6 entities at `(ox+5, 0, oz)`), order follows **spatial-bucket insertion/move recency**, NOT GUID: initial `[1,2,3,4,5,6]`; moving `#2` away and back -> **`[1,3,4,5,6,2]`**; removing `#3` and spawning `#7` -> **`[1,4,5,6,2,7]`**. `FindEntities_Registered` returns identical order. |
| **Tag filters** | Case-insensitive (`"PROBE_TAG_M"` and `"Probe_Tag_M"` match `"probe_tag_m"`). **`mustoneof = {}` (empty table) matches ALL** (equivalent to `nil`, NOT empty set!). Duplicate tags are harmless; conflicts (`must` ∩ `cant` or `cant` ∩ `mustoneof`) return `0` (exclusion wins). `CountEntities` matches `#FindEntities` on every case. |
| **Same-tick mutations** | `AddTag`, `RemoveTag`, `Transform:SetPosition`, `Physics:Teleport`, and `Remove()` are **immediately** visible to same-tick `FindEntities` (`1 -> 0` or `0 -> 1`). |
| **Entity states** | `Hide()`, `IsAsleep()`, and `RemoveFromScene()` are **all returned by default**. `RemoveFromScene()` adds the `"INLIMBO"` tag (`IsInLimbo() == true`), so `cant = {"INLIMBO"}` excludes it. Entities without `Transform` are never returned. |
| **Parenting** | Indexed and queried by **world position** (`parent + local`): child at local `(20, 0, 0)` under parent at `(ox+2, 0, oz)` is found at `(ox+22, 0, oz)`, not `(ox, 0, oz)`. |
| **Held result table** | After `es:Remove()`, a previously returned Lua table keeps length `1` and still references `es`, while `held[1]:IsValid()` returns `false`. |

---

## 5. Physics, Motor, Damping, Gravity, Collisions, Map & Light (`#9`)

### 5.1 Bullet Stepping & Motor Velocity Composition (Live Server)

- **Fixed substep & wall interpolation:** Bullet runs **`fixedTimeStep = 1/60 s`** via `stepSimulation(wall_dt, maxSubSteps, 1/60)` driven by the dedicated server's wall loop (~43 Hz, `wall_dt ≈ 22.3–24.1 ms`). Each 30 Hz sim tick executes 1–3 discrete Bullet substeps (averaging 2 = `1/30 s`), while `Transform:GetWorldPosition()` reads Bullet's continuous `btMotionState` interpolation (`dx / 6.0 == previous wall_dt` to 6 decimal places) and `Physics:GetVelocity()` returns discrete `1/60 s` substep velocity.
- **Coordinate convention (`SetMotorVel(6, 0, 0)`):**
  - `rot = 0°` -> `v = (+6.0000, 0, 0)`
  - `rot = 90°` -> `v = (0, 0, -6.0000)`
  - `rot = 45°` -> `v = (+4.2426, 0, -4.2426)`
  - Confirms `vx_world = lx cos(θ) + lz sin(θ)`, `vz_world = -lx sin(θ) + lz cos(θ)`.
- **Instantaneous response & composition:** Zero acceleration ramp (`0 -> 6`, `6 -> -6`, `8 -> 12` apply on the immediate tick).
  - `SetMotorVel(3,0,0)` + `SetMotorVelOverride(8,0,0)` -> `vx = 8.0`, `GetMotorVel() = 8.0` (override replaces base).
  - `SetMotorVel(6,0,0)` + `SetMotorVelExternal(4,0,0)` -> `vx = 10.0`, `GetMotorVel() = 6.0` (external adds to base; `GetMotorVel` omits external).
  - `SetMotorVelOverride(8,0,0)` + `SetMotorVelExternal(4,0,0)` -> **`vx = 12.0`**, `GetMotorVel() = 8.0` (external **also** adds on top of override!).

### 5.2 Exact Damping & Stopping Curve (Solves `damping = 5`!)

Measuring `SetVel(6, 0, 0)` (no motor) across `damping ∈ {0, 0.9, 1, 2, 5, 10}` and `SetVel(17, 0, 0)` at `damping = 5` proved DST uses **unmodified upstream Bullet `btRigidBody::applyDamping` clamping `[0, 1]`**:

$$v_{n+1} = v_n \cdot \left(1 - \operatorname{clamp}(\text{damping}, 0, 1)\right)^{1/60}$$

| Test | Observed Per-Tick `vx` Sequence | Exact Explanation |
| --- | --- | --- |
| `SetVel(6,0,0)`, `damping = 0` | `6.000 -> 6.000 -> 6.000 ...` (`ratio = 1.000000`) | Zero decay |
| `SetVel(6,0,0)`, `damping = 0.9` | `6.000 -> 5.347505 -> 5.146175 -> 4.765969 -> 4.413853 ...` | Exact ratios `0.1^(k/60)`: `k=1: 0.962351`, `k=2: 0.926119`, `k=3: 0.891251` |
| `SetVel(6,0,0)` / `(17,0,0)`, **`damping ∈ {1, 2, 5, 10}`** | `6.000 (17.000) -> 0.000000` on next tick, **`Δx = 0.00000`** | Clamped to `1.0` -> `0^(1/60) = 0.0` on the **first** `1/60 s` substep! |
| `SetMotorVel(6) -> SetMotorVel(0)` (`damping = 5`) | `tick 21: vx=6.0, mvx=0.0`; `tick 22: vx=0.0, Δx=+0.01902` | Motor clears; small wall-interpolation step before first `1/60 s` damping zero |
| `SetMotorVel(6) -> Physics:Stop()` (`damping = 5`) | `tick 21: vx=0.0, mvx=0.0`; `tick 22: vx=0.0, Δx=0.00000` | Synchronous immediate zero of both motor and body velocity |

### 5.3 Gravity, Bounce Restitution & Ground Friction (Live Server)

- **Dropped item (`MakeInventoryPhysics(e, 1, 0.5)`: `friction=0.1, damping=0, restitution=0.5`, `SetVel(5, 10, 0)` from `y=1.0`) & falling rocks from `y=35` (`damping=0` vs `0.9`):**
  - **Exact gravity: `g = -40.0 u/s²`!** Every observed free-fall `Δvy` is an exact integer multiple of `-40 / 60 = -0.666667 u/s` (`-0.6667`, `-1.3333`, `-2.0000`).
  - **Falling rock terminal velocity with `damping = 0.9`:** `vy` approaches `-16.92 u/s` (`g / (-ln(0.1)) = -40 / 2.302585 = -17.37` continuous; exact discrete `60 Hz` recursion `vy' = (vy - 40/60) * 0.1^(1/60)` matches all 22 measured ticks to `< 1e-4`!).
  - **Ground plane (`y = 0`) material:**
    - `restitution = 0.5` -> combined with item `0.5` gives `e = 0.25` (first bounce: `vy = -12.0 -> +3.0000`).
    - `friction = 1.0` -> combined with item `0.1` gives sliding deceleration `μg = 4.0 u/s²` (`-0.066667 u/s` per `1/60 s` substep; observed ticks 44–52: `vx = 2.3333, 2.2667, 2.0667, 2.0000, 1.8667, 1.6667, 1.6000, 1.4667, 1.3333`).

### 5.4 Capsule Separation, Glancing Slide, Pushing & Pillar Charge Callback

- **3D `btCapsuleShape` vertical geometry effect (critical finding!):**
  - Character (`r=0.5, h=1`) head-on into static `MakeObstaclePhysics(obs, 2.35)` (`h=2`) rests at **`dist = 2.74–2.75 u`** (`0.10 u` **less** than `0.5 + 2.35 = 2.85 u`)! Why: `MakeObstaclePhysics` creates a 3D `btCapsuleShape` whose lower hemisphere center sits at `y = 2.35`, while the short character's upper hemisphere center sits at `y = 1.50` (`Δy = 0.85`), giving horizontal sphere-sphere contact at $\sqrt{2.85^2 - 0.85^2} = 2.7203$ plus Bullet's `~0.03–0.04` margin (`≈ 2.75`).
  - Glancing (`+1.5 u` Z offset, `6.0 u/s` +X): slides smoothly around the obstacle maintaining `dist = 2.738–2.744 u` with tangential speed rising `3.29 -> 4.42 u/s` as the normal rotates away from +X.
  - Tall Ancient Guardian (`r=1.75, h=4`) vs `pillar_ruins` (`r=2.35, h=2`) contacts along the cylindrical waist (`y = 2.75–3.75`), settling at **`dist = 4.0999 u`** (`1.75 + 2.35 = 4.1000` exact; dynamic impact contacts occur at `4.14–4.27 u` with Bullet's `0.04` collision margin, matching `dst-ag-sim`'s 92 empirical pillar observations of `4.15`).
- **Character-vs-character pushing (`r=0.5` vs `r=0.5`):**
  - `mass 75` pushing stopped `mass 75`: momentum transfers smoothly (`avx/bvx = 2.25/3.75 -> 5.04/4.71 -> 5.99/5.99`), steady contact `dist = 1.0001 u`.
  - `mass 75` pushing `SetTempMass0(true)`: target stays stationary (`Δx = 0`), pusher rebounds to `-1.50` (`-0.25 * 6`) and rests at `dist = 1.0250 u`.
- **Live Ancient Guardian Pillar Charge (`minotaur` vs `pillar_ruins`, `speed² >= 42`):**
  - `pillar_ruins`: `Physics:GetRadius() = 2.35`, tags `charge_barrier = true`, `quake_on_charge = true`.
  - `tick 17`: `GoToState("run")` (`mvx = 17.0 u/s`).
  - `tick 32`: `OnPhysicsCollision` fires **`life = 1` at `dist = 4.2753`** with **pre-impact motor velocity `vel = (17.0, 0)`, `v² = 289.0 >= 42`**, `normal_b = (-1, 0, 0)` (pointing from B toward A), `pos_b = (-38.35, 3.75, 72)` (exact pillar surface `-36.0 - 2.35`). `oncollide` passes `v² >= 42` and schedules `onothercollide` via `DoTaskInTime(2 * FRAMES)`. Subsequent substeps on the same tick (`life = 2, 3`) already see post-rebound velocity `vel = (-4.6498, 0)` (`v² = 21.62 < 42`).
  - `tick 34` (**exact `+2` ticks**): `onothercollide` runs -> pushes `collision_stun` -> `GoToState("stun")`.
  - `tick 35..49`: Guardian settles to **`dist = 4.0999 u`**; enters `stun_loop` at `tick 49` (`+15` ticks, matching `stun_pre`'s 14 frames + 1 tick SG buffer!) and `stun_pst` at `tick 226`.

### 5.5 Map, Pathfinder & Coastline Boundary (`#9` #3)

- **Map dimensions:** Overworld = `426 × 426` (even), Caves = `425 × 425` (odd), `TILE_SCALE = 4.0`.
- **Exact coordinate mapping (`426 × 426`):**
  - `GetTileCoordsAtPoint(x, 0, z)` and `GetTileXYAtPoint(x, 0, z)` return identical integer `(tx, ty)` with `(0, 0) -> (213, 213)`:
    - `x ∈ [-2.0, +2.0)` -> `tx = 213`, `GetTileCenterPoint = (0, 0, 0)` (`-2.0 -> 213`, `-2.01 -> 212`, `+1.99 -> 213`, `+2.0 -> 214`!).
    - Both 3-arg `GetTileCenterPoint(x, y, z)` and 2-arg `GetTileCenterPoint(tx, ty)` work: `(213, 213) -> (0, 0, 0)`, `(214, 213) -> (4, 0, 0)`.
- **Pathfinder wall-grid resolution = `1.0 u` (4×4 cells per 4×4 tile):**
  - `(0, 0) -> (854, 854)`, `(0.5, 0) -> (854, 854)`, `(1.0, 0) -> (855, 854)`, `(2.0, 0) -> (856, 854)`, `(4.0, 0) -> (858, 854)`, `(-0.01, 0) -> (853, 854)`, `(0, 1) -> (854, 855)`.
- **Coastline overhang & collision wall (`gx=231` land `cx=72` -> `gx=232` ocean `cx=76`, tile edge `x = 74.0`):**
  - `x <= 73.9`: `tile = 42` (land), `IsAboveGround = true`, `IsVisualGround = true`, `IsPassable = true`.
  - **`x ∈ [74.0, 75.0]`**: `tile = 202` (ocean), `IsAboveGround = false`, **`IsVisualGround = true`, `IsPassable = true`** (**exact `+1.0 u = 0.25 * TILE_SCALE` visual/passable overhang**!).
  - `x >= 75.1`: `IsVisualGround = false`, `IsPassable = false`.
  - Character (`r = 0.5`) walking +X stops at **`x = 74.500099`** = `edge_x (74.0) + overhang (1.0) - r (0.5) = 74.50`!

### 5.6 Exact Light & LightWatcher Attenuation Formula (`#9` #4)

With `ambientlighting` paused and `TheSim:SetAmbientColour(0, 0, 0)` (after waking light entities on tick 2+), **all 56 measured `(d, R, I, F, rgb)` points match the following exact `f32` formula to `max_err ≤ 7.55e-8`**:

$$p = \frac{-F}{\ln I}, \qquad R_{\text{calc}} = R \cdot \left(\frac{\ln 0.01}{\ln I}\right)^{1/p}$$

$$L_{\text{point}}(d) = \begin{cases} 0 & \text{if } d > R_{\text{calc}} \\ (0.2126\,r + 0.7152\,g + 0.0722\,b) \cdot I^{\,(d/R)^{\,p}} & \text{if } d \le R_{\text{calc}} \end{cases}$$

| Light `(R, I, F, rgb)` | `p = -F/ln(I)` | `GetCalculatedRadius()` | `L(R_calc)` | `L(0)` | `L(R)` | Max Error (14 pts) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `(2, 0.75, 0.5, white)` | `1.7380297` | `9.8618860` | `0.01000000` | `1.0000000` | `0.7500000` | `1.59e-8` |
| `(5, 0.80, 0.33, white)` | `1.4788686` | `38.7198944` | `0.01000001` | `1.0000000` | `0.8000000` | `6.02e-8` |
| `(5, 0.60, 0.90, white)` | `1.7618537` | `17.4179649` | `0.01000000` | `1.0000000` | `0.6000000` | `2.72e-8` |
| `(5, 0.80, 0.33, 180/255, 195/255, 150/255)` | `1.4788686` | `38.7198944` | `0.01000001` | `0.7394589` | `0.5915671` | `7.55e-8` |

- **Ambient term:** `TheSim:SetAmbientColour(r, g, b)` quantizes each channel to 8-bit `uint8` (`round(c * 255) / 255`), and contributes its **Euclidean norm** $\sqrt{a_r^2 + a_g^2 + a_b^2}$: `(1,0,0) -> 1.0`, `(0,1,0) -> 1.0`, `(0,0,1) -> 1.0`, `(1,1,1) -> 1.7320508 = √3`, `(0.5, 0.4, 0.3) -> (128, 102, 77)/255 -> 0.70932710`.
- **Combination:** Ambient + point lights sum **additively** (`amb 0.7093271 + d2 0.9440699 = 1.6533971`; two lights at `d=2`: `0.9440699 * 2 = 1.8881398`; note two co-located lights at exact `d = 0` returned `1.0`, indicating an exact-center `d == 0` early-out).
- **LightWatcher:** `GetLightValue()` equals `TheSim:GetLightAtPoint()`; `GetLightAngle()` returns degrees pointing **from watcher toward light** (`atan2(-Δz, Δx)`): `(+2,0) -> 180°`, `(-2,0) -> 0°`, `(0,+2) -> -90°`, `(0,-2) -> +90°`.

---

## 6. AnimState Ground-Truth Matrix & Guardian Leap Verdict (`#10`)

### 6.1 Conclusive Verdict on the Guardian Leap Mystery (15 Frames vs 16 Ticks)

Live `minotaur` traces for **Scenario A (empty landing -> `stun`)** and **Scenario B (target at `+10 u` -> Ring 1 hit + `leap_attack_pst`)** resolve the discrepancy conclusively with zero ambiguity:

| Rel Tick | Phase | `sg.state` | `sg:GetTimeInState` | `AnimFrame` | `AnimTime` | `AnimDone` | `x` (Scen. B) | `vx` | Authoritative Event |
| ---: | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `T - 45` | `UPD` | `leap_attack_pre` | `0.0000` | `0 / 44` | `0.0000` | `false` | `-46.0000` | `0` | `PlayAnimation("jump_atk_pre")`, `SetTimeout(1.5)` |
| `T - 2` | `POST` | `leap_attack_pre` | `1.4333` | `43 / 44` | `1.4667` | `true` | `-46.0000` | `0` | `DIR:animover` (`jump_atk_pre` holds frame 43 for 2 ticks) |
| **`T + 0`** | `UPD` | `leap_attack_pre -> leap_attack` | `1.5000 -> 0.0000` | `0 / 15` | `0.0000` | `false` | `-46.0000` | `24.0` | `ontimeout` fires at **exact `+45` ticks**! `PlayAnimation("jump_atk_loop")`, `vel = 12 / 0.5 = 24.0`, `mask = WORLD (224)` |
| `T + 0` | `POST` | `leap_attack` | `0.0000` | **`1 / 15`** | `0.0333` | `false` | `-46.0000` | `24.0` | Native `AnimManager` advances 1st step after `Update()` |
| `T+1..13` | `UPD` | `leap_attack` | `0.033..0.433` | `1..13` | `0.033..0.433` | `false` | `-45.5..-35.6` | `24.0` | Normal airborne flight (`POST` sees `f = 2..14`) |
| **`T + 14`** | `UPD` | `leap_attack` | `0.4667` | **`14 / 15`** | `0.4667` | `false` | `-34.8839` | `24.0` | **`FrameEvent(14)` fires at exact `T+14`!** `GroundPound()` schedules **Ring 1 (`delay=0 -> T+15`)** & **Ring 2 (`delay=0.2 -> T+20`)** |
| **`T + 14`** | `POST` | `leap_attack` | `0.4667` | **`14 / 15`** | **`0.5000`** | **`true`** | `-34.8839` | `24.0` | Native `AnimManager` finishes 15th step -> **`DIR:animover` fires**; `SG:PushEvent` **buffers** it for `T + 15`! |
| **`T + 15`** | `PHYS` | `leap_attack` | — | `14` | `0.5000` | `true` | `-33.8452` | `24.0` | Physics integrates final `1/30 s` interval (`15 * 24 / 30 = 12.0 u` nominal; `12.15 u` w/ wall-frame phase) |
| **`T + 15`** | `SCHED` | `leap_attack` | `0.5000` | **`14 / 15`** | `0.5000` | `true` | `-33.8452` | `24.0` | **`GroundPound:ExecRing1` executes!** Deals `100.0` dmg to target |
| **`T + 15`** | `SG_EV` | `leap_attack -> leap_attack_pst` | `0.5000 -> 0.0000` | `14 -> 0` | `0.5000 -> 0` | `true` | `-33.8452` | `0.0` | **`SG:animover` executes!** Calls `jumpland()` -> transitions to `leap_attack_pst` (B) or `stun` (A); `onexit` clears motor & restores obstacle physics |
| **`T + 20`** | `SCHED` | `leap_attack_pst` / `stun` | `0.1667` | `5` | `0.1667` | `false` | `-33.8062` | `0.0` | **`GroundPound:ExecRing2` executes** (`T+14 + 6 = T+20`, 5 ticks after landing) |

**Why 15 frames produced 16 ticks and repeated frame 14 in client captures:**
1. `jump_atk_loop` is genuinely **15 frames** (`0.500000 s`), completing after **15 native anim steps** (`T+0 POST` through `T+14 POST`, `DIR:animover` at `T+14`).
2. Because native `AnimManager` runs **after `Update()`**, `SG:PushEvent("animover")` cannot run until **`T + 15`'s `SGManager:UpdateEvents()`**.
3. Consequently, `leap_attack` spans **16 inclusive tick indices (`T+0 .. T+15`)**, holds **frame `14` on two consecutive server ticks (`T+14` with `done=false`, `T+15` with `done=true`)**, moves for **15 full `1/30 s` physics intervals** (`15 * vel / 30 = dist`), and executes **Ring 1 damage (`RunScheduler`) immediately before `jumpland()` (`SGManager:UpdateEvents`) on the exact same landing tick `T + 15`**!
4. Note an additional live detail in Scenario A (empty landing): `jumpland()` itself pushes `"collision_stun"`, which transitions `minotaur` into `"stun"` synchronously, and then `EventHandler("animover")` calls `GoToState("stun", {land_stun = true})` a second time on tick `T + 15`.

### 6.2 Full `AnimState` Verification Matrix (`#10` Probes 1–5)

| Test Case | Measured Result (Live Server) |
| --- | --- |
| **Single clip (`jump_atk_loop`, 15f @ 30fps)** | Starts at `T+0` (`UPD: f=0, t=0`, `POST: f=1, t=0.033333`). Both **`DIR:animover` AND `DIR:animqueueover`** fire at **`+14`** (`f=14, t=0.5, done=true`); both **`SG:animover` AND `SG:animqueueover`** fire at **`+15`**. |
| **Call-phase discriminator (`PlayAnimation` called from `RunScheduler`, `SG:ontimeout`, `SG:animover`)** | **Identical across all phases**: `+14` for `DIR:animover`/`DIR:animqueueover`, `+15` for `SG:animover`/`SG:animqueueover`. |
| **Queue (`Play("atk_pre", false)` 7f + `Push("atk", false)` 7f)** | Clip 1 ends at **`+6`** (`DIR:animover` sees ALREADY switched `atk f=0, t=0, done=false`; NO `animqueueover`); `SG:animover` at `+7`. Clip 2 ends at **`+13`** (`DIR:animover` + `DIR:animqueueover`, `f=6, t=0.233333, done=true`); `SG` at **`+14`**. Zero lost transition ticks (`7 + 7 = 14`). |
| **Loop + Softstop (`Play("atk", true)` 7f -> `Push("gore", false)` 18f at `+11`)** | First loop wrap at **`+6`** fires `DIR:animover`, wraps `t` back to `0.000000`, and **latches `AnimDone() = true` permanently** for subsequent loop iterations! When `PushAnimation("gore", false)` is called at `+11` (`f=4`, `done=true`), it transitions **immediately on the next tick (`+12`, `gore f=0`)** without waiting for loop #2 to finish! `gore` then finishes at `+29` (`DIR`) / `+30` (`SG`). |
| **Non-30fps (`alterguardian_phase2` `walk_pre`, 12f @ 25fps = `0.48 s`) & `SetDeltaTimeMultiplier(2.0)`** | `GetCurrentAnimationLength()` returns **`0.48`** at **both** `1x` and `2x` (does NOT divide by multiplier). `DIR:animover` fires at **`+14`** (`1x`: `ceil(0.48 / (1/30)) - 1 = 14`) and **`+7`** (`2x`: `ceil(0.48 / (2/30)) - 1 = 7`); `SG` at `+15` and `+8`. |
| **Seek & Playback Controls (`jump_atk_loop`, 15f)** | `SetFrame(5)` -> `DIR +9 / SG +10`. `SetTime(0.2)` -> `DIR +8 / SG +9`. `FastForward(0.2)` -> `DIR +8 / SG +9`. **`SetPercent(clip, p)` (`p = 0.5` and `1.0`)**: freezes playback permanently (`done = true`, **never fires `animover`** even at `p = 1.0`), `f = 7` (`0.5`) / `14` (`1.0`), and **`GetCurrentAnimationTime()` returns `p` directly (`0.5` / `1.0`)**! `Pause()` / `Resume()` freeze/resume `t` and `f` cleanly. |
| **Entity sleep (`IsAsleep() == true`)** | **Completely pauses `AnimState`** (`f = 0, t = 0, done = false` across 20 ticks, zero `animover`). |
| **Six-faced directional clip lengths on `nullrenderer` (`beefalo` `walk_pre`)** | `rot 0° -> facing 7 (12f, 0.40 s)`; `45° -> facing 2 (12f, 0.40 s)`; `-90° -> facing 6 (12f, 0.40 s)`; **`90° -> facing 5 (7f, 0.2333 s)`; `135° / 180° -> facing 4 (7f, 0.2333 s)`**. Confirms server tracks facing-specific clips. |
| **Symbols & Visual BB on `nullrenderer` (`bishop` `atk2_pst`)** | **Confirmed live on dedicated server!** At `pos = (-36, 0, 50)`: `GetSymbolPosition("shot_marker")` returns `(-36.6662, 1.0183, 49.3300)` at `(f=0, rot=0°)`, `(-36.5897, 0.8589, 49.4627)` at `(f=3, rot=0°)`, and `(-36.7115, 1.0813, 49.2927)` at `(f=0, rot=90°)`; `GetVisualBB()` returns `(-1.5487, -3.1400, 1.6378, 0.2221)`. |

---

## 7. Real Server Workload Profile (`RUNTIME_PLAN.md` §3)

### 7.1 Native Entity Sleep/Wake Activation Radius (Binary Cross-Check + Live Confirmation)

- **Dedicated server wake sources:** Plain `SpawnPrefab("wilson")`, `TheFocalPoint`, `TheSim:SetActiveAreaCenterpoint`, and `PhysicsWaker` do **not** wake world entities on a dedicated server with 0 connected clients — the server's sleep/wake updater iterates connected `ClientObject` player entities (`0x100309c00`).
- **Exact C++ sleep/wake hysteresis (`0x1001c6392`, 2D X/Z distance after walking parent/classified chain to root):**
  - **Wake threshold (`asleep -> awake`):** `dx² + dz² ≤ 4096.0` -> **`R_wake = 64.0 u`**.
  - **Sleep threshold (`awake -> asleep`):** `dx² + dz² > 5898.24` -> **`R_sleep = 76.8 u`** (`1.2 × 64.0`, a `12.8 u` hysteresis band).
- **Offscreen `perishable` lifecycle (Live Server):** A truly sleeping `berries` entity (`IsAsleep() == true`) dropped from `perishremainingtime = 2880.0` at `t = 0.633 s` to **`2877.2541`** at `t = 6.133 s` while remaining asleep (`has_task = true`), proving `perishable` ticks **continuously via `Scheduler`** offscreen rather than catching up only on wake.

### 7.2 Shard Population & Active-to-Resident Ratios (Live Generated Worlds)

| Metric | Overworld (`426 × 426`, 0 players) | Caves (`425 × 425`, 0 players) |
| --- | ---: | ---: |
| Resident `Ents` | **16,685** | **11,247** |
| Awake / Asleep (`0 players`) | **47** (`0.28%`) / 16,638 | **76** (`0.68%`) / 11,171 |
| `INLIMBO` | 120 | 122 |
| `Transform` / `Network` | 16,652 / 16,254 | 11,214 / 10,847 |
| `Physics` (Active) | 11,083 (11,047) | 5,881 (5,746) |
| `AnimState` | 14,422 | 10,302 |
| `Light` (Enabled) / `LightWatcher` | 517 (399) / 1 | 2,897 (1,917) / 721 |
| `SGManager` total (`hib` / `wait` / `run`) | 1,347 (1,313 / 34 / 0) | 183 (183 / 0 / 0) |
| `BrainManager` total | 0 (created on wake) | 0 (created on wake) |
| `UpdatingEnts` / `cmp:OnUpdate` | 56 / 68–114 | 30 / 36–37 |
| Lua Heap (`collectgarbage("count")`) | **338.9 MiB** | **242.3 MiB** |

### 7.3 Single-Player Active Zone Density (`R = 64.0 u` / `76.8 u`) & Per-Tick Callback Volume

Waking all entities inside `R = 64.0 u` via `OnEntityWake(guid)` and measuring 30-tick callback averages across real POIs:

| Shard & POI | `R = 64.0 u` Ents (% World) | `R = 76.8 u` Ents (% World) | `R=64` Phys / Anim / SG / Brain-Capable | Active Brains/tick | `cmp:OnUpdate`/tick | Unique Actors/tick |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| **Overworld** `walrus_camp` | 98 (`0.59%`) | 159 (`0.95%`) | 46 / 98 / 16 / 9 | — | — | — |
| **Overworld** `tallbirdnest` | 117 (`0.70%`) | 172 (`1.03%`) | 104 / 116 / 2 / 2 | — | — | — |
| **Overworld** `pigking` | 145 (`0.87%`) | 208 (`1.25%`) | 106 / 144 / 67 / 12 | — | — | — |
| **Overworld** `multiplayer_portal` | **177 (`1.06%`)** | 271 (`1.62%`) | 130 / 176 / 28 / 12 | **12.0** | **68.0** | **56.0** |
| **Overworld** `evergreen` (forest) | **281 (`1.68%`)** | 386 (`2.31%`) | 232 / 276 / 4 / 3 | **3.0** | **68.0** | **56.0** |
| **Overworld** `beefalo` (savanna) | **352 (`2.11%`)** | 532 (`3.19%`) | 325 / 350 / 10 / 10 | **10.0** | **67.7** | **56.0** |
| **Overworld** `spiderden` | **363 (`2.18%`)** | 484 (`2.90%`) | 337 / 361 / 7 / 7 | **7.0** | **68.0** | **56.0** |
| **Overworld** `pighouse` (village) | 432 (`2.59%`) | 586 (`3.51%`) | 398 / 430 / 5 / 5 | — | — | — |
| **Caves** `minotaur` (Ruins) | **78 (`0.69%`)** | 83 (`0.74%`) | 15 / 69 / 1 / 1 | **1.0** | **36.0** | **30.0** |
| **Caves** `monkeybarrel` | **141 (`1.25%`)** | 160 (`1.42%`) | 70 / 136 / 3 / 3 | **3.0** | **36.0** | **30.0** |
| **Caves** `rabbithouse` | 145 (`1.29%`) | 215 (`1.91%`) | 46 / 145 / 1 / 0 | — | — | — |
| **Caves** `spiderhole` | **153 (`1.36%`)** | 209 (`1.86%`) | 123 / 153 / 0 / 0 | **0.0** | **36.0** | **30.0** |
| **Caves** `cave_exit` | **187 (`1.66%`)** | 253 (`2.25%`) | 76 / 186 / 0 / 0 | **0.0** | **37.0** | **30.0** |
| **Caves** `mushtree_tall` | 211 (`1.88%`) | 311 (`2.76%`) | 95 / 207 / 0 / 0 | — | — | — |

**Key takeaway for `dst-sim` scaling:** Even in a full 16.7k-entity Overworld or 11.2k-entity Caves shard, a solo player wakes only **0.6%–2.6%** of entities (`78–432` objects), driving just **1–12 active brains** and **36–68 component updates** per tick. Resident Lua heap (`242–339 MiB`) is therefore the primary memory constraint for multi-world concurrency unless worlds are region-cropped or lazy-instantiated.

---

## 8. Real Generated Save Binary Formats (`#8` for `@world-save-researcher`)

### 8.1 Directory Tree under `<shard>/save/`

```text
save/
├── boot_modindex                 (15 B)
├── modindex                      (KLEI     1D + b64 + 16B hdr + zlib, or plain Lua)
├── profile                       (319 B)
├── shardindex                    (1,873 B)
├── shardindex_time               (58 B)
├── server_temp/server_save       (~281 KB)
└── session/<16-hex-SID>/
    ├── 000000000N                (~3.85 MB Overworld / ~3.08 MB Caves; plain Lua `local savedata = {}`)
    ├── 000000000N.meta           (~505 B; plain Lua `return {clock=..., seasons=...}`)
    └── <encoded_userid>/         (created by SerializeUserSession, e.g. 11-char encoded ID)
        ├── 000000000M            (binary header + Lua player record + optional MapExplorer tail)
        └── 000000000M.meta       (28 B; `return {character="wilson"}`)
```

### 8.2 Exact Binary Headers of World Map & Creep Blobs (Overworld `426×426` & Caves `425×425`)

| Field | Overworld Decoded Length | Caves Decoded Length | Exact Leading Bytes (Hex) | Parsed Layout |
| --- | ---: | ---: | --- | --- |
| `map.tiles` | `362,961` (`9 + 2·426²`) | `361,259` (`9 + 2·425²`) | `5652534e 00 01000000 0100 0100 ...` | `b"VRSN\x00"` (5 B) + `u32 LE version=1` (4 B) + `W*H` × `u16 LE` (`WORLD_TILES`, `1 = IMPASSABLE`) |
| `map.tiledata` | `362,961` (`9 + 2·426²`) | `361,259` (`9 + 2·425²`) | `5652534e 00 01000000 ff88 ff8f ...` | Same 9 B `VRSN\0` + `ver=1` + `W*H` × `u16 LE` (tile variation/noise) |
| `map.nav` | `362,961` (`9 + 2·426²`) | `361,259` (`9 + 2·425²`) | `5652534e 00 01000000 ff7f ff7f ...` | Same 9 B `VRSN\0` + `ver=1` + `W*H` × `u16 LE` (`0x7FFF` = unnavigable) |
| `map.nodeidtilemap` | `362,961` (`9 + 2·426²`) | `361,259` (`9 + 2·425²`) | `5652534e 00 01000000 0000 0000 ...` | Same 9 B `VRSN\0` + `ver=1` + `W*H` × `u16 LE` (`0` = no topology node) |
| `GroundCreep:GetAsString()` | `362,952` (`2·426²`) | `361,250` (`2·425²`) | `0000 0000 ...` (`AAAA...` base64) | **No `VRSN` header!** Raw `W*H` × `u16` per tile |
| `map.persistdata.*.str` (`oceanicemanager`, `undertile`, `dockmanager`, `farming_manager`, `vinebridgemanager`) | varies | varies | `01000000 10000000 <raw:u32> <comp:u32> 78da...` | 16 B Klei zlib header `(ver=1, hdr_sz=16, raw_len, comp_len)` + `zlib` stream of Lua `return {...}` |

### 8.3 Sanitized Player Session File (`SerializeUserSession` + `MapExplorer`)

Tested with two live `wilson` saves (with and without `MapExplorer:RevealArea`):

1. **3-byte RakNet BitStream prefix:**
   - Byte `0`: `0x03` (`u8` format version = `3`).
   - Bytes `1..2`: `1-bit is_compressed (MSB of byte 1 = 0)` + `15-bit little-endian lua_len` spanning bytes `1..2` (verified on both `lua_len = 650 -> 0x45, 0x02` and `lua_len = 713 -> 0x64, 0x82`: `low_byte = ((b1 << 1) | (b2 >> 7)) & 0xFF`, `high_byte = b2 & 0x7F`).
2. **Lua player record (`lua_len` bytes, plain UTF-8):**
   `return {x=<num>, z=<num>, age=<num>, prefab="wilson", data={age=..., beard=..., builder={buffered_builds=..., recipes=..., tempbonuses=...}, experiencecollector=..., health={health=...}, hunger={hunger=...}, inventory={items=..., equip={hands=..., body=..., head=...}}, sanity={current=..., mode=..., sane=...}, skinner=..., temperature={current=...}, wintertreegiftable=...}}`
3. **Appended `MapExplorer` binary tail:**
   - Without revealed tiles (`A7J5MO5JG04`): single trailing byte `0x01` (`tail_len = 1`).
   - With revealed tiles (`A7J5MO5JG02`, `tail_len = 127 B`):
     - `01 00` (2 B header / record count)
     - `10` (`u8` session-ID length = 16) + 16-byte ASCII `<SID>` (e.g. `0790DA0FE5A8ADAD`)
     - `00 00 00 68` (`u32 BE` payload length = `104` B, exact raw binary of `MapExplorer:RecordMap()`)
     - 16-byte Klei zlib header `(ver=1, hdr_sz=16, raw_len=79, comp_len=88)` (`01000000 10000000 4f000000 58000000`)
     - 88-byte `78 9c ...` zlib stream decompressing to a 79-byte RLE/chunked explored-tile payload starting `03 02 ff 00 ...`.
