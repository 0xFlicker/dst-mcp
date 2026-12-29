# DST Physics, Bullet Engine, Spatial Queries, Map, Pathfinder & Lighting Analysis

**Status — Wave 1 Technical Research Report (Physics & Spatial Specialist).**
**Scope — Read-only analysis of local macOS DST dedicated server binary metadata, installed `scripts.zip` Lua call sites, and clean-room ARM64 microbenchmarks.**

## Evidence Key & Provenance

Per repository evidence rules, every claim below is tagged by source tier:

| Evidence Tier | Source Inspected | What It Establishes |
| --- | --- | --- |
| **Binary metadata** | macOS `dontstarve_dedicated_server_nullrenderer` (Mach-O 64-bit `x86_64`, 6,737,968 bytes; read-only `nm -C`, `otool -L`, ASCII string scan) | Exact native C++ `LuaProxy` method tables, compiled Bullet classes/structs, threading hooks, and absence of unexported methods |
| **Lua call-site audit** | All 4,118 text Lua scripts inside workspace `.local/scripts.zip` (57,967,512 bytes; build **768999** — 0 entry size/CRC diffs against macOS Steam `scripts.zip` per `@dep-analyst` board `#12`, archive SHA-256 differs only in container metadata) | Exact argument patterns, call counts, presets, coordinate conventions, and Lua-vs-native method split |
| **Microbenchmark** | Clean-room Rust binaries compiled with `rustc 1.100.1 -O` on Apple Silicon ARM64 (`arm64-apple-darwin`), cross-checked with `@rust-architect`'s 3-way Bullet3 / Rapier3D / Pure-Rust benchmark (board `#13`) | Measured per-tick throughput, snapshot clone latency, and spatial query latency |
| **Sibling baseline** | Read-only review of sibling `dst-mcp` (`sim/dst-ag-sim`, `sim/dst-combat-sim`) | Empirical live-trace observations (e.g., permanent/fallen pillar contact distances) used strictly as cross-checks, not ground truth |
| **Live server (`#17`)** | Authoritative headless macOS dedicated server (`build 768999`, `docs/research/LIVE_DST_MEASUREMENTS.md`) | Ground-truth Bullet substep (`1/60 s`), gravity (`-40.0 u/s²`), damping (`[0,1]` clamp), 3D capsule geometry, pre-impact callback velocity, 3D `FindEntities`, `1.0 u` coast overhang, and exact `Light` formula (`max_err ≤ 7.55e-8`) |

No Klei source code, archives, binary dumps, or private host paths are included in this document.

---

## 1. Executive Summary

1. **Bullet Physics Confirmed (Bullet 2.8x Lineage, Single-Precision `f32`)**: Binary symbol inspection confirms DST's dedicated server statically links Bullet Physics (`btRigidBodyFloatData`, `btDynamicsWorldFloatData`, `btCapsuleShapeData`, `btCylinderShapeData`, `btSphereShape`, `btStaticPlaneShapeData`, `btBvhTriangleMeshShape`, `btCompoundShapeData`, `btConvexHullShapeData`, `btPoint2PointConstraintFloatData`, `btConeTwistConstraintData`, `btGeneric6DofSpringConstraintData`) wrapped inside Klei's `cPhysicsComponent` (`PhysicsLuaProxy`, **46 native methods**) and `cPhysicsWakerComponent` (`PhysicsWakerLuaProxy`, **4 native methods**), driven by a physics job thread (`physicsjobthread.h` / `PhysicsUpdateThread`) followed by `PostPhysicsWallUpdate`.
2. **Exact Native API Surface Clarified**:
   - `Physics:GetSpeed()` and `TheSim:UnregisterFindTags()` **do not exist** in the server binary; scripts use `Physics:GetMotorSpeed()` / `Physics:GetVelocity()` and permanent integer handles from `TheSim:RegisterFindTags()`.
   - **108 of 160 `Map:*` methods** (including `IsPassableAtPoint`, `IsAboveGroundAtPoint`, `IsOceanAtPoint`, `GetPlatformAtPoint`, `CanDeployAtPoint`, `IsPointNearHole`, `IsGroundTargetBlocked`, `IsInMapBounds`) are already implemented in Lua (`scripts/components/map.lua`) and run unmodified inside our Lua VM. Only ~25 gameplay-relevant native `MapLuaProxy` methods (tile grid, coast overhang, node-ID map, tile collision walls, virtual room sets) require Rust bindings.
3. **Recommended Physics Architecture — Dual-Backend `PhysicsBackend` Trait (Now Fully Calibrated to Live Build 768999)**:
   - **Live Calibration Verified (`#17`)**: Bullet steps at `fixedTimeStep = 1/60 s` (2 substeps per 30 Hz sim tick) with **`g = -40.0 u/s²`**, ground `restitution = 0.5`, ground `friction = 1.0`, unmodified upstream Bullet damping `v *= (1 - clamp(d, 0, 1))^(1/60)` (explaining `SetDamping(5)` -> instant zero in 1 substep!), **3D vertical `btCapsuleShape` hemisphere tucking** (short `r=0.5,h=1` vs `r=2.35,h=2` rests at `2.74–2.75 u` rather than `2.85 u`), and pre-impact velocity reported on `life = 1` of `OnPhysicsCollision` (`BEFORE Update()`).
   - **Default backend (`FastDstPhysics`)**: Pure-Rust, DST-calibrated upright-body **3D-vertical capsule/cylinder/sphere** + `1/60 s` substep + `g = -40.0` + tile-edge wall (`+1.0 u` overhang) + 2D mesh-wall solver behind a clean `PhysicsBackend` trait. Measured on Apple Silicon ARM64 at **13.97 µs/tick** (2,387× real-time at 30 Hz for 100 capsules even with an unoptimized $O(N^2)$ loop; `@rust-architect` `#13`: `0.36 / 12.9 / 33.6 µs/tick` for `14 / 100 / 300` capsules) and **0.10–0.47 µs full snapshot-clone reset**.
   - **Optional parity backend (`Bullet3Backend`, `--features bullet3`)**: Thin `extern "C"` C-ABI wrapper around a vendored minimal Bullet3 core subset (`LinearMath` + `BulletCollision` + `BulletDynamics`, 3 unity `.cpp` files compiled via `cc` in 9 s — explicitly **not** PyBullet-based `rubullet`/`rsbullet`). Implements the identical `PhysicsBackend` trait for 1:1 differential parity against live DST and exact exotic 3D triangle-mesh/constraint verification (`boat`, `abysspillar`, `centipedebody`).
   - **Why not `rapier3d`**: Pareto-dominated — slower than native Bullet3 C++ at every scale (`9.66 / 109.0 / 322.0 µs` vs `4.33 / 72.4 / 274.9 µs`) while lacking Bullet's exact contact/manifold behavior and `FastDstPhysics`'s sub-microsecond resets.
4. **Spatial Queries (`SpatialIndex`) & Exact Lighting**:
   - Live server proved `TheSim:FindEntities` is **3D Euclidean** (`dx² + dy² + dz² ≤ r²`, origin-only, inclusive, case-insensitive tags, `mustoneof={}` matches all, bucket-recency tie-break). A uniform grid (16-unit cells) + `u128` hot-tag bitset + stable distance sort achieves **0.11 / 0.39 / 0.88 µs/query** (N=500 / 5k / 15k) on ARM64 with 100% parity vs exhaustive scan.
   - Live server pinned the exact `f32` Light formula (`max_err ≤ 7.55e-8` across 56 points): $L(d) = (0.2126 r + 0.7152 g + 0.0722 b)\cdot I^{(d/R)^p}$ with $p = -F/\ln I$, cutoff $R_{\text{calc}}$ at $L = 0.01$, additive across emitters + 8-bit quantized ambient Euclidean norm.

---

## 2. DST Physics Subsystem Audit

### 2.1 Binary Metadata & Bullet Engine Lineage

Read-only inspection of macOS `dontstarve_dedicated_server_nullrenderer` (Mach-O `x86_64`, dynamically linked only against standard macOS frameworks, `libc++`, `libcurl`, `libiconv`, `libfmod*`, and `libsteam_api`) confirms Bullet is compiled statically into the executable:

- **Precision & Version Lineage**:
  - Serialization struct strings include `btRigidBodyFloatData`, `btDynamicsWorldFloatData`, `btCollisionObjectFloatData`, `btPoint2PointConstraintFloatData`, `btQuantizedBvhFloatData`, and `btVector3FloatData` (plus `btVector3DoubleData`), confirming single-precision (`float` / `f32`) Bullet scalars.
  - `btDynamicsWorldFloatData` was introduced in Bullet 2.80+, while the compiled diagnostic string referencing `bugs@continuousphysics.com` belongs to the pre-GitHub Bullet 2.8x lineage (2.81–2.83 era).
- **Compiled Bullet Shapes & Constraints**:
  - Primitives: `CapsuleShape` (`CapsuleX`, `CapsuleZ`, default Y-axis), `CylinderY` (`CylinderX`, `CylinderZ`), `SPHERE`, `STATICPLANE`.
  - Meshes & Compounds: `BVHTRIANGLEMESH` / `TRIANGLEMESH` (`btTriangleMeshShapeData`, `btOptimizedBvhNodeData`, `btQuantizedBvhNodeData`, `btBvhSubtreeInfoData`, `btMeshPartData`, `btStridingMeshInterfaceData`), `Compound` (`btCompoundShapeData`), `Convex` / `Convex2dShape` (`btConvexHullShapeData`).
  - Constraints: `btPoint2PointConstraintFloatData` (used by `P2PConstrainTo`), `btGeneric6DofConstraintData` / `btGeneric6DofSpringConstraintData`, `btConeTwistConstraintData` (supporting `ConstrainTo` rigid/relative locks such as boat child collision meshes).
- **Threading & Tick Integration Clues**:
  - Binary strings reveal `physicsjobthread.h`, `PhysicsUpdateThread`, `EntityManagerPostPhysicsWallUpdate`, and `Simulation::luaPostPhysicsWallUpdate`.
  - Native callbacks invoked into Lua globals: `OnPhysicsCollision` (`PhysicsCollisionCallbacks` in `scripts/physics.lua`), `OnPhysicsWake` (`scripts/mainfunctions.lua`), and `OnPhysicsSleep` (`scripts/mainfunctions.lua`).
  - Native Lua binding template is `Lunar<T>` (`ComponentLuaProxy<cPhysicsComponent, PhysicsLuaProxy>::Add` and `ComponentLuaProxy<cPhysicsWakerComponent, PhysicsWakerLuaProxy>::Add`).

### 2.2 Complete Native `PhysicsLuaProxy` (46 Methods) & `PhysicsWakerLuaProxy` (4 Methods) Catalog

Every method below was verified verbatim via `nm -C` on `dontstarve_dedicated_server_nullrenderer` and cross-referenced against all 4,118 text Lua files in `scripts.zip`. Note: **`Physics:GetSpeed()` does not exist**; callers use `GetMotorSpeed()` or `Vector3(GetVelocity()):Length()`.

#### Category A — Motor, Velocity & Stopping

| Method | Script Calls (strict+alias) | Files | Space | Signature & Observed Semantics |
| --- | ---: | ---: | --- | --- |
| `Stop()` | 1,070 | 190 | Both | Clears active motor velocity and zeroes linear velocity (exact decay vs instant zero verified in Probe 1b). |
| `SetMotorVelOverride(vx, vy, vz)` | 411 | 79 | **Local** | Forces motor velocity (local +X forward, +Y up, +Z right), overriding `SetMotorVel` until `ClearMotorVelOverride()`. Used for dashes, leaps (`SGminotaur`), knockback, dodges. |
| `SetMotorVel(vx, vy, vz)` | 299 | 65 | **Local** | Sets normal locomotion motor velocity in entity-local space. Ignored while an override is active (verify restoration in Probe 1c). |
| `ClearMotorVelOverride()` | 265 | 74 | Local | Releases motor override so normal `SetMotorVel` / damping resumes. |
| `SetVel(vx, vy, vz)` | 99 | 80 | **World** | Directly sets world-space rigid-body linear velocity (`Launch`, `DoDropPhysics`, knockback, thrown items). |
| `GetVelocity()` | 49 | 35 | **World** | Returns `(vx, vy, vz)` actual world-space rigid-body velocity (checked in `minotaur`/`rook` `oncollide` for `LengthSq() >= 42` and `inventoryitem:OnUpdate`). |
| `GetMotorVel()` | 16 | 12 | **Local** | Returns `(mvx, mvy, mvz)` current local-space motor velocity. |
| `GetMotorSpeed()` | 9 | 6 | Scalar | Returns scalar motor speed magnitude (used in `locomotor.lua` hopping & strafing, `slipperyfeet.lua`). |
| `SetMotorVelExternal(vx, vy, vz)` | 3 | 2 | **World** | Additive external world-space velocity vector (managed exclusively by `components/physicsmodifiedexternally.lua` & `player_classified.lua`, e.g., wind/current/whirlpool). |

#### Category B — Shapes & Dimensions

| Method | Script Calls | Files | Signature & Observed Semantics |
| --- | ---: | ---: | --- |
| `SetCapsule(radius, height)` | 125 | 61 | Sets vertical Y-axis `btCapsuleShape(radius, height)`. Standard characters use `height=1`; static obstacles default `height=2`; Guardian uses `(1.75, 4)`. |
| `GetRadius()` | 37 | 24 | Returns current shape radius `f32`. Note: `EntityScript:GetPhysicsRadius(default)` prefers `inst.physicsradiusoverride` over `Physics:GetRadius()`. |
| `SetSphere(radius)` | 28 | 18 | Sets `btSphereShape(radius)`. Used for inventory items, projectiles, golf balls, wormhole triggers. (One legacy call passes a harmless 2nd arg `SetSphere(rad, 1)`.) |
| `SetCylinder(radius, height)` | 18 | 12 | Sets vertical Y-axis `btCylinderShape` (`boat`, `tentacle`, `bigshadowtentacle`, `pigking`, `archive_pillar`, `atrium_pillar`). |
| `SetTriangleMesh(flat_xyz_table)` | 16 | 7 | Builds a `btBvhTriangleMeshShape` from a flat 1-indexed Lua array of `9*N` floats `[x0,y0,z0, x1,y1,z1, x2,y2,z2, ...]`. Used by boat rings, `cave_hole`, `abysspillar`, `wagpunk_arena_collision`, `vaultcollision`, `fence_electric_field`. |
| `GetHeight()` | 0 | 0 | Exported in binary; zero Lua call sites in current `scripts.zip`. Returns capsule/cylinder height `f32`. |

#### Category C — Mass & Material Parameters

| Method | Script Calls | Files | Signature & Observed Semantics |
| --- | ---: | ---: | --- |
| `SetMass(mass)` | 198 | 92 | `mass == 0` makes the body static (`inv_mass = 0`, matching Bullet convention explicitly noted in `standardcomponents.lua`). Dynamic examples: items `1`, rook `50`, Wilson `75`, minotaur `1000` (then `100` after leap), boat `TUNING.BOAT.MASS`. |
| `SetDamping(damping)` | 107 | 53 | Sets linear damping parameter. Characters/giants/boats pass **`5`**, `quaker` debris passes **`0.9`**, flotsam **`0.16`**, inventory/projectiles **`0`**. See Section 2.4 regarding upstream Bullet `[0,1]` clamping! |
| `SetFriction(friction)` | 93 | 44 | Characters/boats pass `0`; inventory items `0.1`; firecrackers `0.2`; corpses `0.3–0.5`; golf balls `0.06`. |
| `SetRestitution(restitution)` | 24 | 12 | Bounce elasticity: inventory items `0.5`, golf balls `0.9`, balloons/abysspillar item bounce `1.0`, boats/catapults `0`. |
| `GetMass()` | 14 | 6 | Returns configured mass `f32` (used by `RemovePhysicsColliders`, `walkableplatform`, `SGwilson` charge mass check). |
| `SetTempMass0(enable)` | 2 | 1 | Used exclusively by `components/rooted.lua`. Temporarily immobilizes a dynamic body as infinite-mass (`inv_mass = 0`) without overwriting its saved `GetMass()` value. |

#### Category D — Collision Filtering & Masks

| Method | Script Calls | Files | Signature & Observed Semantics |
| --- | ---: | ---: | --- |
| `SetCollisionMask(...)` | 226 | 109 | Accepts 1 or more integer bitmask arguments and **bitwise-ORs** all provided arguments to replace the body's base collision mask! (Crucial binding detail: `standardcomponents.lua` passes 3–5 separate args, e.g., `SetCollisionMask(COLLISION.WORLD, COLLISION.OBSTACLES, ...)`.) |
| `SetCollisionGroup(group)` | 148 | 81 | Sets the body's single (or bitfield) collision group bit(s). |
| `CollidesWith(bits)` | 57 | 38 | Bitwise-ORs `bits` into the active collision mask. |
| `SetCollides(enable)` | 47 | 23 | Enables/disables collision response (toggled around placement/walls/boats). |
| `ClearCollidesWith(bits)` | 37 | 28 | Clears `bits` (`mask &= ~bits`) from the collision mask. |
| `GetCollisionMask()` | 25 | 19 | Returns current integer collision mask. |
| `ClearCollisionMask()` | 14 | 11 | Sets collision mask to `0`. |
| `SetLocalCollisionMask(bits)` | 6 | 5 | Applies a temporary override mask (used during hopping/jumping with `COLLISION.GROUND` so base mask stays preserved). |
| `ClearLocalCollisionMask()` | 6 | 5 | Clears the temporary local mask override, restoring base mask. |
| `GetCollisionGroup()` | 4 | 4 | Returns current integer collision group. |

#### Category E — Teleport, Lifecycle, Callbacks, Constraints & Probes

| Method | Script Calls | Files | Signature & Observed Semantics |
| --- | ---: | ---: | --- |
| `Teleport(x, y, z)` | 375 | 238 | Moves rigid body immediately to `(x, y, z)`, waking it and syncing `Transform` position. Does **not** necessarily zero velocity unless `Stop()` is called. |
| `SetActive(enable)` | 185 | 65 | Adds (`true`) or removes (`false`) rigid body from the active dynamics world (e.g., `RemoveFromScene()` / `ReturnToScene()`, wall toggle, loading protection). |
| `IsActive()` | 40 | 34 | Returns `bool` indicating whether body is currently active in the physics world. |
| `SetDontRemoveOnSleep(enable)` | 34 | 21 | Prevents entity-sleep from removing the body from Bullet (critical for walls, fences, boats, support pillars, constrained objects). |
| `SetCollisionCallback(fn_or_nil)` | 31 | 27 | Registers/clears `PhysicsCollisionCallbacks[guid] = fn` and enables native contact reporting for this body into global `OnPhysicsCollision(...)`. |
| `ConstrainTo(entity_or_nil)` | 6 | 2 | Rigidly locks a child collision body (`boat_player_collision`, `boat_item_collision`) to a parent physics entity (`boat.entity`). Binary asserts both entities have collision shapes. |
| `CheckGridOffset(dx, dz)` | 4 | 1 | Used only by `behaviours/avoidlight.lua` with cardinal offsets `(±1, 0)` / `(0, ±1)` to check if the neighboring tile is passable for this body's collision mask. |
| `P2PConstrainTo(entity_or_nil)` | 2 | 1 | Creates/removes a Bullet `btPoint2PointConstraint` linking segmented creatures (`components/centipedebody.lua`). |
| `SetP2PConstrainPivots(ax,ay,az, bx,by,bz)` | 2 | 1 | Updates local pivot offsets `(pivotInA, pivotInB)` on the active P2P constraint. |
| `TeleportOffset(dx, dy, dz)` | 2 | 1 | Relative teleport `(x+dx, y+dy, z+dz)`. |
| `TeleportRespectingInterpolation(x, y, z)` | 1 | 1 | Used in `components/embarker.lua`; teleports while preserving client transform interpolation history (identical to `Teleport` on headless authoritative server). |
| `TEMPHACK_DisableSleepDeactivation()` | 1 | 1 | Sets Bullet `DISABLE_DEACTIVATION` activation state (`gnarwail.lua`). |
| `ClearTransformationHistory()` | 0 | 0 | Exported on `PhysicsLuaProxy` (also on `Transform`, where 5 Lua sites call it); client interpolation reset (no-op headless). |
| `IsPassable()` / `GeoProbe()` | 0 | 0 | Exported in binary; zero Lua call sites in current `scripts.zip`. |

#### `PhysicsWakerLuaProxy` (4 Native Methods — Server-Only Boat Wake Support)

- `PhysicsWaker.SetMaxPhysicsRadius(radius)` (static call in `scripts/main.lua`, passed `MAX_PHYSICS_RADIUS = 4`)
- `SetTimeBetweenWakeTests(seconds)`, `StartWakeTests()`, `StopWakeTests()` (attached to boats via `AddPhysicsWaker()` so drifting boats wake sleeping physics obstacles ahead of them).

---

### 2.3 Collision Bitmasks (`COLLISION.*`) & Presets

From `scripts/constants.lua`:

| Constant | Bit Value | Hex | Meaning / Primary Role |
| --- | ---: | --- | --- |
| `COLLISION.GROUND` | 32 | `0x0020` | Ground plane (`Y = 0`) and (on Forest) impassable tile borders |
| `COLLISION.BOAT_LIMITS` | 64 | `0x0040` | Boat perimeter collision rings (`boat_player_collision`, `boat_item_collision`, `abysspillar`) |
| `COLLISION.LAND_OCEAN_LIMITS` | 128 | `0x0080` | Tile-edge physics wall between land & ocean (Forest) or land & void (Caves) |
| `COLLISION.LIMITS` | 192 | `0x00C0` | `BOAT_LIMITS \| LAND_OCEAN_LIMITS` |
| `COLLISION.WORLD` | 224 | `0x00E0` | `GROUND \| BOAT_LIMITS \| LAND_OCEAN_LIMITS` |
| `COLLISION.ITEMS` | 256 | `0x0100` | Inventory items, dropped loot, projectiles, golf balls |
| `COLLISION.OBSTACLES` | 512 | `0x0200` | Static blockers (trees, rocks, walls, pillars, ponds, boats) |
| `COLLISION.CHARACTERS` | 1024 | `0x0400` | Players, standard mobs (spiders, beefalo, tallbirds, rooks, ghosts) |
| `COLLISION.FLYERS` | 2048 | `0x0800` | Flying creatures (butterflies, bees, birds, mosquitoes) |
| `COLLISION.SANITY` | 4096 | `0x1000` | Nightmare/shadow creatures & sanity-plane collisions |
| `COLLISION.SMALLOBSTACLES` | 8192 | `0x2000` | Small blockers that stop characters & items, but **not** giants (`COLLISION.GIANTS`) |
| `COLLISION.GIANTS` | 16384 | `0x4000` | Bosses / epics (`minotaur`, `deerclops`, `bearger`) |

**Symmetric Bullet Filtering Rule**: Two bodies $A$ and $B$ collide **if and only if**:
$$(\text{group}_A \mathbin{\&} \text{mask}_B) \neq 0 \quad \land \quad (\text{group}_B \mathbin{\&} \text{mask}_A) \neq 0$$
Notice how `MakeGiantCharacterPhysics` puts bosses in `GIANTS` with mask `WORLD | OBSTACLES | CHARACTERS | GIANTS` (omitting `SMALLOBSTACLES`), and `MakeSmallObstaclePhysics` sets mask `ITEMS | CHARACTERS` (omitting `GIANTS`) — both sides agree symmetrically. Standard presets from `scripts/standardcomponents.lua`:

| Preset | Mass | Shape | Friction / Damp / Rest | Group | Default Mask |
| --- | ---: | --- | --- | --- | --- |
| `MakeCharacterPhysics` | `m` (Wilson 75, Rook 50) | Capsule `(r, 1)` | `0 / 5 / 0` | `CHARACTERS` | `WORLD \| OBSTACLES \| SMALLOBSTACLES \| CHARACTERS \| GIANTS` |
| `MakeGiantCharacterPhysics` | `m` (Minotaur 1000) | Capsule `(r, 1)` | `0 / 5 / 0` | `GIANTS` | `WORLD \| OBSTACLES \| CHARACTERS \| GIANTS` |
| `MakeFlyingCharacterPhysics` | `m` | Capsule `(r, 1)` | `0 / 5 / 0` | `FLYERS` | `(GROUND or WORLD) \| FLYERS` |
| `MakeGhostPhysics` | `m` | Capsule `(r, 1)` | `0 / 5 / 0` | `CHARACTERS` | `(GROUND or WORLD) \| CHARACTERS \| GIANTS` |
| `MakeObstaclePhysics` | `0` | Capsule `(r, h=2)` | default | `OBSTACLES` | `ITEMS \| CHARACTERS \| GIANTS` |
| `MakeSmallObstaclePhysics` | `0` | Capsule `(r, h=2)` | default | `SMALLOBSTACLES` | `ITEMS \| CHARACTERS` |
| `MakeInventoryPhysics` | `1` | Sphere `(r=0.5)` | `0.1 / 0 / 0.5` | `ITEMS` | `WORLD \| OBSTACLES \| SMALLOBSTACLES` |
| `MakeProjectilePhysics` | `1` | Sphere `(r=0.5)` | `0.1 / 0 / 0.5` | `ITEMS` | `GROUND` |

---

### 2.4 Klei Motor Controller, Coordinate Math & the `SetDamping(5)` Discrepancy

#### Exact Coordinate & Velocity Frame Convention (Verified from `locomotor.lua`)

DST uses a right-handed Y-up world (`+X` East, `+Y` Up, `+Z` South). Entity heading $\theta = \text{Transform:GetRotation()} \times \frac{\pi}{180}$ rotates counter-clockwise around `+Y` so the forward axis is $(\cos\theta, 0, -\sin\theta)$ and the local `+Z` (lateral/right) axis is $(\sin\theta, 0, \cos\theta)$. From `WorldToLocalVelXZ` in `components/locomotor.lua`, the exact inverse and forward velocity transforms are:

$$\begin{aligned}
v_{\text{world},x} &= v_{\text{local},x}\cos\theta + v_{\text{local},z}\sin\theta \\
v_{\text{world},y} &= v_{\text{local},y} \\
v_{\text{world},z} &= -v_{\text{local},x}\sin\theta + v_{\text{local},z}\cos\theta
\end{aligned}$$

- **Local-space motor calls**: `SetMotorVel`, `SetMotorVelOverride`, `GetMotorVel`.
- **World-space calls**: `SetVel`, `GetVelocity`, `SetMotorVelExternal`.
- **Motor composition (Live Verified, `#17`)**:
  - Zero acceleration ramp (`0 -> 6`, `6 -> -6`, `8 -> 12` apply immediately).
  - `SetMotorVelOverride` replaces `SetMotorVel` (`GetMotorVel` returns override while active).
  - **`SetMotorVelExternal` adds on top of BOTH `SetMotorVel` AND `SetMotorVelOverride`** (`override(8) + external(4) -> vx = 12.0`), while `GetMotorVel()` reports only the local motor/override component (`8.0`).
  - Bullet steps at **`fixedTimeStep = 1/60 s`** (2 discrete substeps per 30 Hz deterministic sim tick; on live server `Transform:GetWorldPosition()` also exposes `btMotionState` wall-frame interpolation while `Physics:GetVelocity()` returns discrete `1/60 s` velocity).
- **Angular locking**: Characters, obstacles, and triangle-mesh collision walls do not pitch/roll/yaw under physics impulses (`btRigidBody::setAngularFactor(0, 0, 0)`), consistent with the developer note in `prefabs/vault_decon_door.lua` that physics shapes do not rotate with entity yaw.

#### The `SetDamping(5)` Discrepancy — **SOLVED (Live Verified, `#17`)**

Live measurements across `damping ∈ {0, 0.9, 1, 2, 5, 10}` proved DST uses **unmodified upstream Bullet `btRigidBody::applyDamping` clamping `[0, 1]`** at `60 Hz` (`dt_sub = 1/60 s`):

$$v_{n+1} = v_n \cdot \left(1 - \operatorname{clamp}(d, 0, 1)\right)^{1/60}$$

- **`damping = 0`**: exact ratio `1.000000` (zero decay; used by launched inventory items & freely falling rocks).
- **`damping = 0.9`**: exact ratio $0.1^{1/60} \approx 0.9623506$ per `1/60 s` substep (`0.1^(k/60)` over $k$ substeps; matches `quaker` falling debris terminal velocity `-16.92 u/s` under `g = -40.0` to `< 1e-4`!).
- **`damping >= 1` (`1, 2, 5, 10`)**: clamped to `1.0`, so $(1 - 1)^{1/60} = 0.0$ zeroes free `SetVel` velocity on the **very first `1/60 s` substep (`Δx = 0`)**! Klei passes `SetDamping(5)` on characters/giants/boats specifically to guarantee zero coasting inertia whenever motor velocity stops.
- **`Physics:Stop()` vs `SetMotorVel(0,0,0)`**: `Stop()` synchronously zeros both motor and body velocity (`Δx = 0` immediately); `SetMotorVel(0,0,0)` clears the motor so body velocity drops to `0` on the next `1/60 s` substep.

#### Native Gravity & Ground Material — **SOLVED (Live Verified, `#17`)**

- **Gravity**: **`g = -40.0 u/s²`** (`-0.666667 u/s` per `1/60 s` substep — NOT `-9.81`!).
- **Ground Plane (`Y = 0`)**: **`restitution = 0.5`** (combined with `MakeInventoryPhysics`'s `0.5` yields $e = 0.25$: `vy = -12.0 -> +3.0`) and **`friction = 1.0`** (combined with item `0.1` yields sliding deceleration $\mu g = 4.0\text{ u/s}^2$, `-0.066667 u/s` per substep).

---

### 2.5 Ground, Coast, Void, Water & Triangle-Mesh Collision Boundaries

DST separates **horizontal terrain boundaries** from **Lua passability checks**:

1. **Ground Plane (`COLLISION.GROUND = 32`)**: Infinite horizontal `btStaticPlaneShape` at $Y = 0$ with normal $(0, 1, 0)$. Keeps characters at $Y = 0$ and bounces airborne spheres/debris.
2. **Tile-Edge Physics Walls (`Map:AddTileCollisionSet`)**:
   Called during world initialization (`world.lua`, `forest.lua`, `cave.lua`):
   ```text
   Map:AddTileCollisionSet(collision_group, tile_group_a, match_a, tile_group_b, match_b, wall_offset, wall_height)
   ```
   - **Overworld (`prefabs/forest.lua`)**:
     - `COLLISION.LAND_OCEAN_LIMITS`: border between `LandTiles == false` and `LandTiles == true`, `wall_offset = 0.25`, `wall_height = 64`.
     - `COLLISION.GROUND`: border between `ImpassableTiles == true` and `ImpassableTiles == false`, `wall_offset = 0.25`, `wall_height = 128`.
   - **Caves (`prefabs/cave.lua`)**:
     - `COLLISION.LAND_OCEAN_LIMITS`: border between `ImpassableTiles == true` and `ImpassableTiles == false`, `wall_offset = 0.25`, `wall_height = 64`.
   - **Mechanism (Live Verified, `#17`)**: Critically, the `0.25` parameter is in **tile units (`0.25 × TILE_SCALE = 1.00 u` world units)**, NOT `0.25` world units! On a live Overworld land/ocean edge at `x = 74.0`, both `IsVisualGroundAtPoint` and `IsPassableAtPoint` extend exact **`+1.0 u`** to `x = 75.0`, and a `r = 0.5` character walking into the coast stops at **`x = 74.5001`** (`74.0 + 1.0 - 0.5`). For each matching adjacent tile edge, native `Map` builds vertical wall quads offset `+1.0 u` into the non-land/impassable side inside a `btBvhTriangleMeshShape` static body tagged with **`TheWorld.GUID`** (confirmed by `boatphysics.lua:8` checking `other == TheWorld` in `OnCollide`). Terraforming or virtual-room edits trigger a rebuild unless deferred via `Map:SetInstantPhysicsRebuild(false)`.
3. **Custom Triangle-Mesh Colliders (`SetTriangleMesh`)**:
   - Boats spawn two child non-networked entities (`boat_player_collision`, `boat_item_collision`) with `COLLISION.BOAT_LIMITS`, cylindrical-ring wall triangle meshes (`radius + 0.1` and `radius + 0.2`, height `3`), locked to the boat via `ConstrainTo(boat.entity)`.
   - `cave_hole`, `icefishing_hole`, `abysspillar`, `wagpunk_arena_collision`, `vaultcollision`, `fence_electric_field`, and `vault_decon_door` supply vertical wall or conical meshes. Notably, `abysspillar` uses a sloped cone (`y0=0` to `y1=0.5` apex) with `restitution=1` to bounce items off the pillar into the void.

---

### 2.6 Critical Gameplay Mechanics Case Studies

#### A. Ancient Guardian (`minotaur`) & Clockwork Rook

- **Shape vs Override Radius & 3D Capsule Vertical Tucking (Live Verified, `#17`)**: `prefabs/minotaur.lua` calls `MakeGiantCharacterPhysics(inst, 1000, 2.2)` and immediately overrides the capsule with **`SetCapsule(1.75, 4)`** plus `SetPhysicsRadiusOverride(2.2)`. Thus:
  - Physical collision radius = **`1.75`**, while `inst:GetPhysicsRadius(0)` = **`2.2`** (combat/arrival).
  - **Crucial 3D `btCapsuleShape` vertical geometry discovery**: Upright ground-aligned capsules occupy vertical hemisphere-center intervals $[y + r,\, y + r + h]$. For two capsules with vertical gap $\Delta y = \max(0,\, \max(y_{1,\text{lo}}, y_{2,\text{lo}}) - \min(y_{1,\text{hi}}, y_{2,\text{hi}}))$, the true horizontal contact separation is:
    $$d_{\text{horiz}} = \sqrt{(r_1 + r_2)^2 - \Delta y^2}$$
    - **Short character vs tall pillar**: Wilson `(r=0.5, h=1)` occupies `[0.5, 1.5]` vs `pillar_ruins` `(r=2.35, h=2)` `[2.35, 4.35]` -> $\Delta y = 0.85 \implies d_{\text{horiz}} = \sqrt{2.85^2 - 0.85^2} = 2.7203$ (+ `~0.03` Bullet margin = **`2.74–2.75 u`** live verified, `0.10 u` closer than 2D `2.85 u`!).
    - **Tall Guardian vs pillar**: Minotaur `(r=1.75, h=4)` `[1.75, 5.75]` overlaps `pillar_ruins` `[2.35, 4.35]` ($\Delta y = 0$) -> rests at exact **`4.0999 u`** ($1.75 + 2.35 = 4.1000$; dynamic impact contacts fire at `4.14–4.27 u`, matching sibling `dst-ag-sim`'s 92 empirical observations of `4.15 u`!).
    - Against settled `ruins_cavein_obstacle` (`r=1.0, h=2` -> `[1.0, 3.0]`): $\Delta y = 0 \implies d_{\text{horiz}} = 2.75\text{ u}$ (matching sibling `dst-ag-sim`'s `2.80 u`).
- **Leap Attack (`stategraphs/SGminotaur.lua`) — 15f vs 16t SOLVED (`#17`)**:
  - `leap_attack_pre` `SetTimeout(1.5)` fires at exact `T + 0` (`+45` ticks, because `GetTickTime() = f32(1/30) > FRAMES = f64(1/30)`).
  - `leap_attack` sets `vel = dist / 0.5`, `SetMotorVelOverride(vel, 0, 0)`, `SetCollisionMask(COLLISION.WORLD)`. `FrameEvent(14)` fires at exact `T + 14` (`GroundPound()` schedules Ring 1 for `T + 15`, Ring 2 for `T + 20`). At `T + 14` post-`Update`, native `AnimManager` completes step 15 (`t=0.500, f=14, done=true`) and fires `DIR:animover`; `SG:PushEvent` buffers it to `T + 15`. On **`T + 15`** (16th inclusive tick, after 15 physics intervals = `dist`), `RunScheduler` deals Ring 1 damage (`100`) and then `SGManager:UpdateEvents` executes `SG:animover` -> `jumpland()` -> `leap_attack_pst`/`stun` -> `onexit` restores obstacle physics.
- **Progressive Radius Restoration (`OnChangeToObstacle`)**:
  - Drops mass from `1000` to **`100`**, sets collision mask without `COLLISION.CHARACTERS`, sets `ischaracterpassthrough = true`, and runs `OnUpdateObstacleSize` immediately + every `0.5 s`.
  - Scans `FindEntities(x, y, z, 2, {"character", "locomotor"}, {"INLIMBO", "NOCLICK", "flying", "ghost"})`, computes minimum clearance `dist - v.Physics:GetRadius()`, clamps to `[0, 1.75]`. Once `radius > 0`, calls `SetCapsule(radius, 4)` + `CollidesWith(COLLISION.CHARACTERS)` + `Teleport(x, y, z)`, cancelling the periodic task once `radius >= 1.75`.
- **Pillar Charge Collision Callback (`minotaur.lua` & `rook.lua`) — Pre-Impact Velocity SOLVED (`#17`)**:
  - Native `OnPhysicsCollision` fires **before `Update()`** during Bullet's `1/60 s` substeps and dispatches to both entities' `PhysicsCollisionCallbacks` (flipping `posA <-> posB` and `-normalB` for `guid2`).
  - **Live Verified (`#17`)**: On `pillar_ruins` charge at `17 u/s`, the first contact callback (`life = 1` at `dist = 4.2753`) sees **pre-impact velocity `vel = (17.0, 0)` (`v² = 289.0 >= 42`)**, `normal_b = (-1, 0, 0)` (pointing from B toward A), and `pos_b = (-38.35, 3.75, 72)`. Subsequent substeps on the same tick (`life = 2, 3`) see post-rebound velocity `vel = (-4.6498, 0)` (`v² = 21.62 < 42`). `oncollide` passes on `life = 1`, schedules `onothercollide` via `DoTaskInTime(2 * FRAMES)`, and triggers `collision_stun` exact `+2` ticks later!

#### B. Airborne Launched Items, Falling Debris & Projectiles

DST uses **three distinct airborne flight paths**:

| Category | Lua Owners | Motion Driver | Gravity | Landing Detection |
| --- | --- | --- | --- | --- |
| **Dropped / Launched Items** | `physics.lua` (`Launch*`), `inventoryitem.lua` (`DoDropPhysics`) | Native Bullet `SetVel(vx, vy, vz)` on `Sphere(0.5)`, `m=1`, `f=0.1`, `d=0`, `e=0.5` | Native Bullet **`g = -40.0 u/s²`**, ground `e=0.5` (`e_comb=0.25`), ground `f=1.0` (`μg=4.0 u/s²`) | `InventoryItem:OnUpdate`: `y + vy*dt*1.5 < 0.01 && vy <= 0` or `v == (0,0,0)` |
| **Ceiling Quake Debris** | `quaker.lua`, `ruins_cavein_obstacle.lua` | `Teleport(x, 35, z)`, `SetMass(1)`, `SetDamping(0)` (or `0.9`), `COLLISION.WORLD` | Native **`g = -40.0 u/s²`**; `damping=0.9` terminal `vy ≈ -16.92 u/s` | `DoPeriodicTask(FRAMES)`: `y <= 0.2` (calls `SetDamping(0.9)`, `SetMotorVel(0,0,0)` when `y < 2`) |
| **ComplexProjectiles** (Tossed Torch, Bombs) | `components/complexprojectile.lua` | **Lua-integrated** `vel.y += gravity * dt` pushed via `Physics:SetMotorVel(vx, vy, vz)` | Lua field (`-9.81` default; `-35` for tossed torch) | `vel.y < 0 && y <= 0.05` |
| **Standard Projectiles** (Darts, Bishop, Boomerang) | `components/projectile.lua` | `ClearCollidesWith(LIMITS)`, `SetMotorVel(speed, 0, 0)` | None (`vy = 0`) | Lua 3D `distsq < (target:GetPhysicsRadius(0) + hitdist)^2` |

---

## 3. Physics Backend Trade Study & Architecture (`dst-physics`)

### 3.1 Options Evaluated

#### Option A — Native Bullet3 Core C++ Subset via `cc` + Thin `extern "C"` C-ABI

- **Important Ecosystem Finding**: Existing Rust crates (`rubullet`, `rsbullet`) wrap the **PyBullet client-server robotics C API** (`Examples/SharedMemory`, URDF/SDF importers, ~500+ C++ files). That layer adds massive bloat and does *not* cleanly expose DST's exact 16-bit group/mask filtering, `btManifoldPoint::m_lifeTime`, `btRigidBody::setAngularFactor(0,0,0)`, or custom per-body Klei motor/damping actions.
- **Right Way to Bind Bullet3**: Vendor ONLY Bullet3's 3 core C++ libraries — `src/LinearMath`, `src/BulletCollision`, and `src/BulletDynamics` (no `Bullet3*`, `BulletSoftBody`, `Examples`, `OpenCL`, or `SharedMemory` — ~120 core `.cpp` files, Apache/zlib license) — compiled statically via the `cc` crate with a ~350-line `extern "C"` bridge (`dst_bullet_shim.cpp`).
- **Determinism Requirements**: Upstream Bullet is **not** deterministic by default. Exact determinism requires:
  1. Fixed timestep `stepSimulation(dt, 0)` (zero internal variable substep accumulation),
  2. Clearing `SOLVER_RANDOMIZE_ORDER` and `SOLVER_USE_WARMSTARTING` in `btContactSolverInfo::m_solverMode`,
  3. Heap-isolated `btDiscreteDynamicsWorld` per worker (one world per sim worker, zero shared globals, deterministic GUID-ordered body insertion).
- **Klei Customizations Required (Now Minimal!)**: Because live Probe 1b (`#17`) proved DST uses **unmodified upstream Bullet `applyDamping` `[0, 1]` clamping** and `g = -40.0`, `Bullet3Backend` needs ONLY a tiny `btActionInterface` / pre-tick hook for Klei's motor velocity (`SetMotorVel` / `SetMotorVelOverride` + additive `SetMotorVelExternal`) plus capturing pre-impact velocity before `life = 1` contact callbacks!
- **Tradeoffs**: Exact Bullet GJK/EPA/BVH/manifold/constraint parity (`SetTriangleMesh`, `P2PConstrainTo`, 3D slopes), portable across macOS ARM64 (`Apple clang 21`) and Linux (`gcc`/`clang`), and compiles cleanly via 3 unity `.cpp` files through `cc` in **9 s** with zero CMake (`@rust-architect` board `#13`). However, per-tick FFI + broadphase + full 3D solver is ~5.6–12× slower than a specialized solver (**4.33 / 72.4 / 274.9 µs/tick** for 14 / 100 / 300 capsules), and counterfactual state snapshotting/resetting requires rebuilding/re-syncing C++ heap objects (**85.6 µs** vs **0.1–0.47 µs** for Rust struct clone).

#### Option B — Rust-Native `rapier3d` (`0.22+` with `enhanced-determinism`)

- **Strengths**: Pure Rust, IEEE-754 cross-platform determinism (`enhanced-determinism`, incompatible with `simd8`), native `serde` serialization, analytic capsules/cylinders/spheres/trimeshes, dynamic BVH.
- **Why It Is Dominated Here**:
  1. **No parity shortcut**: Rapier's contact solver (TGS/PGS), margin handling, contact manifold persistence, and friction/restitution differ subtly from Bullet 2.8x — AND it still requires writing Klei's custom motor/damping layer on top.
  2. **No speed shortcut**: Carries full 3D rigid-body/quaternion/BVH/island machinery and heavy dependency compile weight (`nalgebra`, `parry3d`). In `@rust-architect`'s 3-way ARM64 benchmark (board `#13`), `rapier3d` was **strictly slower than native Bullet3 C++ at every scale** (`9.66 / 109.0 / 322.0 µs/tick` vs Bullet3's `4.33 / 72.4 / 274.9 µs/tick` for 14 / 100 / 300 capsules) and **8–27× slower than pure-Rust DST physics**.
  3. Thus Option B is strictly Pareto-dominated: it loses to Option A on both Bullet fidelity *and* tick speed, and loses to Option C by an order of magnitude on RL throughput and snapshot speed.

#### Option C — Custom DST-Calibrated Pure-Rust Solver (`FastDstPhysics`) + Optional `Bullet3Backend` Feature

- **Observation**: Because DST locks angular velocity (`angularFactor = (0,0,0)`), 99% of gameplay physics reduces to:
  - Upright vertical capsules/cylinders/spheres stepped at `2 × (1/60 s)` substeps per 30 Hz tick with exact live-verified Bullet damping `v *= (1 - clamp(d, 0, 1))^(1/60)` and Klei motor (`override ?? motor + external`),
  - Exact symmetric 16-bit `COLLISION` bitmask filtering,
  - Analytical **3D-vertical capsule/cylinder/sphere separation** ($\Delta y$ segment gap -> $d_{\text{horiz}} = \sqrt{(r_1+r_2)^2 - \Delta y^2}$, reproducing both `2.74–2.75 u` Wilson-vs-pillar tucking and `4.10 u` AG-vs-pillar contact!) with inverse-mass weighting, tangential velocity projection, pre-impact velocity capture on `life = 1`, and persistent `(guid_a, guid_b)` contact lifetime counter matching `btManifoldPoint::m_lifeTime`,
  - Exact 1D vertical gravity (`g = -40.0 u/s²`) + ground plane $Y = 0$ restitution (`0.5 * e`) and friction (`1.0 * μ`) bounce/slide for launched items and falling debris,
  - Analytical XZ circle-vs-segment collision against `Map:AddTileCollisionSet` wall segments (offset by `0.25 × TILE_SCALE = 1.0 u`) and 2D vertical-wall projections of `SetTriangleMesh` shapes (boats, holes, arenas, electric fences).
- **Measured ARM64 Microbenchmark** (clean-room `.local/probes/physics/rust_physics_bench.rs`, `rustc 1.100.1 -O`, Apple Silicon ARM64):
  - Workload: **100 capsules** (60 dynamic moving/colliding + 40 static obstacles, 2 solver iterations, contact lifetime tracking & event emission, 128×128 tile grid):
    - **10,000 ticks in 139.67 ms = 13.97 µs/tick (2,387× real-time at 30 Hz)** — even using a naive $O(N^2)$ pair scan with zero broadphase!
    - Adding uniform-grid broadphase reduces pair checks by ~10× -> projected **3–5 µs/tick (>6,000× real-time)** and linear $O(N_{\text{active}})$ scaling for populated worlds.
    - **Snapshot clone reset**: **0.47 µs/reset** (pure `Clone` of dense Rust `Vec<Body>` + `Arc<TileWalls>`).

### 3.2 Side-by-Side Comparison Matrix

Numbers for 14 / 100 / 300 capsules come from `@rust-architect`'s 3-way Apple Silicon ARM64 benchmark (5,000 ticks @ 30 Hz with contact extraction, board `#13`), corroborated by our standalone `FastDstPhysics` benchmark (`13.97 µs/tick` unoptimized $O(N^2)$ / `0.47 µs` full-grid clone reset).

| Criterion | Option A: Bullet3 Core C-ABI | Option B: `rapier3d` | Option C + A: **Dual-Backend (`FastDstPhysics` + optional `Bullet3Backend`)** |
| --- | --- | --- | --- |
| **DST Narrowphase/Trimesh Parity** | Highest (same Bullet 2.8x algorithms) | Medium (different solver/manifolds) | **Highest** (Bullet3 parity oracle + calibrated fast solver) |
| **Klei Motor & `damping=5` Parity** | Requires custom C++ action | Requires custom Rust controller | Calibrated identically on **both** backends from live Probe 1 |
| **14-Capsule Tick (Boss/Combat)** | 4.33 µs/tick | 9.66 µs/tick | **0.36 µs/tick** (12× faster than Bullet3, 27× vs Rapier) |
| **100-Capsule Tick (Populated)** | 72.4 µs/tick | 109.0 µs/tick | **12.9–13.97 µs/tick** (5.6× faster than Bullet3; ~3–5 µs with grid) |
| **300-Capsule Tick (Dense World)** | 274.9 µs/tick | 322.0 µs/tick | **33.6 µs/tick** (8.2× faster than Bullet3, 9.6× vs Rapier) |
| **Snapshot / Counterfactual Reset** | 85.6 µs (C++ rebuild/sync) | 4.7 µs | **0.10–0.47 µs** (`FastDstPhysics` Rust `Clone`) |
| **Determinism & Multi-World Isolation** | High (with solver flags cleared) | Bit-exact (`enhanced-determinism`) | **Bit-exact** in `FastDstPhysics`; deterministic per-world in `Bullet3Backend` |
| **Exotic 3D (`abysspillar` cone, `P2PConstrainTo`)** | Native | Native | Native via `--features bullet3`; 2D/P2P spring approx in `FastDstPhysics` |
| **Build Complexity (macOS ARM64 + Linux)** | 3 unity `.cpp` via `cc` (9 s clean, zero CMake) | Pure Rust (large crate graph) | **Zero C++ by default**; `--features bullet3` opts in cleanly in 9 s |

### 3.3 Concrete Recommendation

Adopt **Dual-Backend behind a single `PhysicsBackend` Rust trait** in `crates/dst-physics`:
1. **Default (`FastDstPhysics`)**: Zero-C++, deterministic, sub-microsecond-resetting pure-Rust solver calibrated tick-for-tick against `@live-tester` Probe 1. Used for all standard Overworld, Caves, Combat, AG, and RL workloads.
2. **Parity & Full-3D Backend (`Bullet3Backend`, behind Cargo feature `bullet3`)**: Vendored minimal Bullet3 core (`LinearMath` + `BulletCollision` + `BulletDynamics`, compiled via `cc` with a thin `extern "C"` shim) implementing the **exact same `PhysicsBackend` trait**. Used in CI differential parity tests (`FastDstPhysics` vs `Bullet3Backend` vs live DST traces) and any scenario requiring full 3D non-vertical triangle meshes (`abysspillar`, boat constraints).

### 3.4 Frozen `PhysicsBackend` Trait & C-ABI Design (for `@rust-architect`)

```rust
pub type EntityGuid = u32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BodyHandle(pub u32);

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CollisionShape {
    None,
    Capsule { radius: f32, height: f32 },
    Cylinder { radius: f32, height: f32 },
    Sphere { radius: f32 },
    /// Flat triangle vertices [x0,y0,z0, x1,y1,z1, x2,y2,z2, ...] (len % 9 == 0).
    TriangleMesh { mesh_id: u32 },
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactEvent {
    pub guid_a: EntityGuid,
    pub guid_b: EntityGuid,
    pub world_pos_on_a: Vec3,
    pub world_pos_on_b: Vec3,
    pub world_normal_on_b: Vec3,
    pub lifetime_in_frames: i32,
    /// Pre-resolution world velocities captured for collision-speed threshold checks (Probe 1f).
    pub pre_vel_a: Vec3,
    pub pre_vel_b: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileWallSegment {
    pub ax: f32,
    pub az: f32,
    pub bx: f32,
    pub bz: f32,
    pub height: f32,
}

/// Live-verified DST build 768999 Bullet calibration constants (board #17).
#[derive(Clone, Copy, Debug)]
pub struct PhysicsCalibration {
    pub gravity_y: f32,              // -40.0 u/s^2 (live verified!)
    pub fixed_substep_secs: f32,     // 1.0 / 60.0 s (2 substeps per 30 Hz sim tick)
    pub ground_restitution: f32,     // 0.5 (combined with item 0.5 -> 0.25)
    pub ground_friction: f32,        // 1.0 (combined with item 0.1 -> mu*g = 4.0 u/s^2)
    pub capsule_margin: f32,         // 0.03..0.04 u (Bullet default convex margin)
    pub callback_uses_pre_vel: bool, // true on life==1 (live verified!)
}

impl Default for PhysicsCalibration {
    fn default() -> Self {
        Self {
            gravity_y: -40.0,
            fixed_substep_secs: 1.0 / 60.0,
            ground_restitution: 0.5,
            ground_friction: 1.0,
            capsule_margin: 0.03,
            callback_uses_pre_vel: true,
        }
    }
}

pub trait PhysicsBackend: Send {
    fn create_body(&mut self, guid: EntityGuid) -> BodyHandle;
    fn remove_body(&mut self, handle: BodyHandle);

    // Shape & material
    fn set_capsule(&mut self, h: BodyHandle, radius: f32, height: f32);
    fn set_cylinder(&mut self, h: BodyHandle, radius: f32, height: f32);
    fn set_sphere(&mut self, h: BodyHandle, radius: f32);
    fn set_triangle_mesh(&mut self, h: BodyHandle, flat_xyz: &[f32]);
    fn get_radius(&self, h: BodyHandle) -> f32;
    fn get_height(&self, h: BodyHandle) -> f32;

    fn set_mass(&mut self, h: BodyHandle, mass: f32);
    fn get_mass(&self, h: BodyHandle) -> f32;
    fn set_temp_mass0(&mut self, h: BodyHandle, temp_zero: bool);
    fn set_friction(&mut self, h: BodyHandle, friction: f32);
    fn set_damping(&mut self, h: BodyHandle, damping: f32);
    fn set_restitution(&mut self, h: BodyHandle, restitution: f32);

    // Filtering & lifecycle
    fn set_collision_group(&mut self, h: BodyHandle, group: u32);
    fn get_collision_group(&self, h: BodyHandle) -> u32;
    fn set_collision_mask(&mut self, h: BodyHandle, mask: u32);
    fn get_collision_mask(&self, h: BodyHandle) -> u32;
    fn set_local_collision_mask(&mut self, h: BodyHandle, mask: Option<u32>);
    fn set_collides(&mut self, h: BodyHandle, collides: bool);
    fn set_active(&mut self, h: BodyHandle, active: bool);
    fn is_active(&self, h: BodyHandle) -> bool;
    fn set_dont_remove_on_sleep(&mut self, h: BodyHandle, keep: bool);
    fn set_has_collision_callback(&mut self, h: BodyHandle, enabled: bool);
    fn disable_sleep_deactivation(&mut self, h: BodyHandle);

    // Transform, motor & velocity (rotation synced from Transform in radians)
    fn set_rotation_rad(&mut self, h: BodyHandle, yaw_rad: f32);
    fn teleport(&mut self, h: BodyHandle, pos: Vec3);
    fn get_position(&self, h: BodyHandle) -> Vec3;

    fn set_motor_vel(&mut self, h: BodyHandle, local_vel: Vec3);
    fn get_motor_vel(&self, h: BodyHandle) -> Vec3;
    fn get_motor_speed(&self, h: BodyHandle) -> f32;
    fn set_motor_vel_override(&mut self, h: BodyHandle, local_vel: Vec3);
    fn clear_motor_vel_override(&mut self, h: BodyHandle);
    fn set_motor_vel_external(&mut self, h: BodyHandle, world_vel: Vec3);
    fn set_vel(&mut self, h: BodyHandle, world_vel: Vec3);
    fn get_velocity(&self, h: BodyHandle) -> Vec3;
    fn stop(&mut self, h: BodyHandle);

    // Constraints
    fn constrain_to(&mut self, h: BodyHandle, target: Option<BodyHandle>);
    fn p2p_constrain_to(&mut self, h: BodyHandle, target: Option<BodyHandle>);
    fn set_p2p_pivots(&mut self, h: BodyHandle, pivot_a: Vec3, pivot_b: Vec3);

    // Static world tile-edge walls (owned by world_guid so other == TheWorld)
    fn set_world_tile_walls(
        &mut self,
        world_guid: EntityGuid,
        collision_group: u32,
        segments: &[TileWallSegment],
    );

    /// Advance physics by fixed dt (1/30 s) and populate deterministic contact events.
    fn step(&mut self, dt: f32, out_contacts: &mut Vec<ContactEvent>);
}
```

**Minimal `extern "C"` Shim for `Bullet3Backend` (`--features bullet3`)**:
Opaque `DstBtWorld*` pointer with ~28 flat C functions mirroring the trait (`dst_bt_world_new(const DstBtConfig*)`, `dst_bt_world_free`, `dst_bt_body_create`, `dst_bt_body_set_capsule`, ..., `dst_bt_world_set_tile_walls`, `dst_bt_world_step(world, dt, out_contacts, max_contacts)`). Keeping all Bullet C++ types completely opaque behind a single C header avoids `bindgen` fragility and ensures fast incremental Rust rebuilds.

---

## 4. Spatial Queries Contract (`TheSim:FindEntities*` & `SpatialIndex`)

### 4.1 Native Spatial API Inventory (Binary + Lua Verified)

| Native Method | Script Calls | Files | Contract |
| --- | ---: | ---: | --- |
| `TheSim:FindEntities(x, y, z, radius, [must], [cant], [oneof])` | 937 | 510 | Returns 1-indexed Lua array of matching `EntityScript`s sorted ascending by distance. |
| `TheSim:CountEntities(x, y, z, radius, [must], [cant], [oneof])` | 78 | 46 | Same predicate/radius check; returns integer count only (avoids sorting & Lua table allocation!). |
| `TheSim:FindEntities_Registered(x, y, z, radius, handle)` | 29 | 20 | Same as `FindEntities` using a pre-registered tag filter handle (avoids per-call Lua tag-table traversal). |
| `TheSim:RegisterFindTags([must], [cant], [oneof])` | 26 | 18 | Interns a `(must, cant, oneof)` filter into a permanent integer handle. **Confirmed absent in binary: `UnregisterFindTags` does not exist.** |
| `TheSim:FindFirstEntityWithTag(tag)` | 15+ | 10+ | World-wide lookup returning the first valid entity possessing `tag` (used for singletons like `chester`, `hutch`, `glommer`, `monkeyqueen`). |
| `TheSim:WorldPointInPoly(x, z, poly)` | 9 | 7 | 2D point-in-polygon ray-casting test against a topology node polygon `{{x1, z1}, {x2, z2}, ...}` (`y` omitted). |

### 4.2 Exact Query Semantics & Edge Cases (100% Live Verified, `#17`)

1. **Tag Predicate Semantics**:
   - **Case-insensitive** (`"PROBE_TAG_M"` matches `"probe_tag_m"`; `TagInterner` must lowercase before interning!).
   - `must`: Entity must have **all** listed tags (`nil` or `{}` = always true).
   - `cant`: Entity must have **none** of the listed tags (`nil` or `{}` = always true).
   - `oneof`: **`nil` OR `{}` (empty table) matches ALL** (live verified!). Only when non-empty must the entity match at least one tag.
   - Conflicting `must` ∩ `cant` or `cant` ∩ `oneof` -> `0` results (exclusion wins).
2. **Distance Metric & Boundary (CRITICAL Live Finding!)**:
   - **3D Euclidean (`dx² + dy² + dz² ≤ r²`), NOT 2D X/Z!** Live verified: `(0, 10.0, 0)` matched `r=10`, `(0, 10.001, 0)` and `(0, 20, 0)` missed; `(8, 6.0, 0)` matched and `(8, 6.1, 0)` missed!
   - **Inclusive (`≤ r`)** across axes, diagonals, and negative coordinates.
   - **Strictly origin-based** (ignores capsule radius: `r = 2.35` obstacle missed at `dx = 10.001`).
   - Parented entities are indexed & queried by **world position** (`parent + local`).
3. **Distance Sorting & Tie-Break Order**:
   - Strictly ascending by 3D distance (`FindEntities` and `FindEntities_Registered` match identically).
   - **Exact-distance ties follow spatial-bucket insertion/move recency, NOT GUID!** Moving entity `#2` away and back places it at the tail (`[1,3,4,5,6,2]`). Using a per-cell `Vec<Slot>` with push-to-back on insert/cell-move plus Rust's **stable sort** (`sort_by`) on `dist_sq` reproduces this natively!
4. **Same-Tick Mutations, Entity States & Result Table Lifetime**:
   - `AddTag`, `RemoveTag`, `Transform:SetPosition`, `Physics:Teleport`, and `Remove()` are **immediately visible** to same-tick `FindEntities`.
   - Hidden, sleeping, and `INLIMBO` entities **are returned by default** unless excluded by `cant` tags (`RemoveFromScene()` adds `"INLIMBO"`). Entities without `Transform` are never indexed.
   - A previously returned Lua array retains its entity reference after `ent:Remove()` (`#held == 1`, `held[1]:IsValid() == false`).

### 4.3 `SpatialIndex` Design & ARM64 Benchmark

- **Structure**: Uniform 2D XZ spatial hash grid (`cell_size = 16.0` world units; each entity stores `(x, y, z)` for exact 3D `dx² + dy² + dz² ≤ r²` filtering inside candidate cells!) with push-to-back bucket recency and a lowercase `TagInterner` mapping hot tags (`0..127`) into an inline `u128` bitmask per entity (overflow tags `>= 128` in `SmallVec<[u32; 2]>`). `RegisterFindTags` compiles tag lists once into `(must_bits, cant_bits, oneof_bits)` + overflow arrays. Using `Vec::sort_by` on `d2.total_cmp` preserves bucket insertion/move recency on exact ties!
- **Measured ARM64 Benchmark** (`.local/probes/physics/spatial_bench.rs`, `rustc 1.100.1 -O`, random queries over a 1600×1600 Overworld with a dense 80×80 player neighborhood, verified 100% identical ordered output vs exhaustive scan across 200 random queries):

| World Population (`N`) | Exhaustive Reference | `SpatialGrid(16u)` | Speedup | Parity vs Exhaustive |
| ---: | ---: | ---: | ---: | --- |
| 500 entities (Arena / Ruins) | 0.26 µs / query | **0.11 µs / query** | 2.4× | 100% exact |
| 5,000 entities (Mid-size Shard) | 2.53 µs / query | **0.39 µs / query** | 6.5× | 100% exact |
| 15,000 entities (Full Overworld) | 6.81 µs / query | **0.88 µs / query** | 7.7× | 100% exact |

*Note*: `CountEntities` skips both the result `Vec` sort and Lua table construction, running even faster (~0.05–0.4 µs). Keep an exhaustive reference query behind a `#[cfg(test)]` parity fuzz test.

---

## 5. Map, Terrain, TileGroupManager, RoadManager & GroundCreep (`dst-world`)

### 5.1 Critical Split: 108 Lua `Map` Methods vs Native `MapLuaProxy`

Static audit of `scripts/components/map.lua` against `nm -C` shows that **108 of the 160 `Map:*` methods called across DST are implemented in Lua**, NOT C++. In particular, `IsPassableAtPoint`, `IsPassableAtPointWithPlatformRadiusBias`, `IsAboveGroundAtPoint`, `IsLandTileAtPoint`, `IsOceanTileAtPoint`, `IsOceanAtPoint`, `IsImpassableTileAtPoint`, `IsInvalidTileAtPoint`, `IsInMapBounds`, `GetPlatformAtPoint`, `GetNearestPlatformInDirection`, `CanDeployAtPoint`, `IsDeployPointClear`, `IsDeployPointClear2`, `IsPointNearHole`, `IsGroundTargetBlocked`, `GetTopologyIDAtPoint`, `FindNodeAtPoint`, `NodeAtPointHasTag`, and `CanTerraformAtPoint` all run unchanged in Lua once the native `MapLuaProxy` primitives below exist!

#### Gameplay-Required Native `MapLuaProxy` Methods

| Group | Native Methods | Notes & Subtle Contracts |
| --- | --- | --- |
| **Grid & Tile I/O** | `SetSize(w, h)`, `GetSize() -> (w, h)`, `GetWorldSize() -> (w, h)` (or max dim), `GetTile(tx, ty) -> u16`, `SetTile(tx, ty, tile)` (wrapped by Lua `map.lua` to push `"onterraform"`), `GetTileAtPoint(x, y, z) -> u16`, `Fill`, `Replace` | `TILE_SCALE = 4`, `HALF_TILE_SCALE = 2`. Out-of-range tiles return `WORLD_TILES.INVALID` (or `IMPASSABLE`). |
| **Coordinate Transforms** | `GetTileCoordsAtPoint(x, y, z) -> (tx, ty)`, `GetTileXYAtPoint(x, y, z) -> (tx, ty)`, `GetTileCenterPoint(tx, ty) -> (cx, 0, cz)` **AND** `GetTileCenterPoint(x, y, z) -> (cx, 0, cz)` | **Live Verified (`#17`)**: `GetTileCoordsAtPoint` and `GetTileXYAtPoint` return identical 0-based integer `(tx, ty)` with `(0, 0) -> (W/2, H/2)` (e.g., `426×426`: `x ∈ [-2.0, +2.0) -> tx = 213`, center `(0, 0, 0)`). `GetTileCenterPoint` accepts BOTH 2-arg `(tx, ty)` and 3-arg `(x, y, z)` overloads. |
| **Visual Coast Overhang** | `IsVisualGroundAtPoint(x, y, z) -> bool`, `IsNotValidGroundAtPoint(x, y, z) -> bool` | Binary strings (`LINE_W/E/S/N`, `CORNER_SW/NW/SE/NE in/out/diag`) + **Live Verified (`#17`)**: coast overhang extends exact **`+1.0 u = 0.25 × TILE_SCALE`** past the land tile border into adjacent ocean/void tiles (used by `IsPassableAtPoint`, `IsOceanAtPoint`, `drownable.lua`, `locomotor.lua`). |
| **Tile Collision Walls** | `AddTileCollisionSet(group, tgA, matchA, tgB, matchB, offset, height)`, `SetPhysicsWallDistance(d)`, `SetInstantPhysicsRebuild(bool)`, `GetInstantPhysicsRebuild() -> bool` | Generates horizontal boundary wall segments into `PhysicsBackend::set_world_tile_walls` offset by **`offset × TILE_SCALE` (`0.25 × 4 = 1.0 u`)** into the blocked tile side (`r=0.5` character stops at `edge + 0.50 u`). |
| **Serialization & Nav** | `SetFromString`, `SetFromStringLegacy`, `SetMapDataFromString`, `GetStringEncode`, `GetDataStringEncode`, `SetNavSize`, `SetNavFromString`, `GetNavStringEncode`, `RetrofitNavGrid`, `Finalize`, `DoDynamicTileConversion` | Exact save-header parsing coordinated with `@world-save-researcher`. |
| **Topology & Tile Queries** | `GetNodeIdAtPoint(x, y, z)`, `GetTileNodeId(tx, ty)`, `SetTileNodeId(tx, ty, id)`, `SetNodeIdTileMapFromString`, `GetNodeIdTileMapStringEncode`, `RepopulateNodeIdTileMap`, `GetEntitiesOnTileAtPoint(x, y, z)`, `GetRandomPointsForSite`, `GetIslandAtPoint`, `CalcPercentOceanTilesAtPoint`, `CalcPercentLandTilesAtPoint`, `CalcTotalSeeableTiles` | `GetEntitiesOnTileAtPoint` queries `SpatialIndex` for entities whose tile coords equal `(tx, ty)` of `(x, z)`. |
| **Virtual Room Sets** | `DeclareVirtualRoomSet`, `DeleteVirtualRoomSet`, `GetVirtualRoomSetHashes`, `Set/GetVirtualRoomSetOriginInTiles`, `Set/GetVirtualRoomSetBoundingBox`, `SetVirtualRoomSetBoundingBoxMask`, `Set/IsVirtualRoomSetInLobby`, `Set/IsVirtualRoomSetTeleportingInLobbyProhibited`, `Set/IsVirtualRoomSetTeleportingOutProhibited`, `GetVirtualRoomSetHashAtPoint`, `IsPointInVirtualRoomSet`, `IsTileInVirtualRoomSet` | Required by Caves Atrium/Vault (`IsPointInCharlieBossArena`, `IsPointInVaultRoom`). |
| **Render / Shader No-Ops** | `AddRenderLayer`, `AddFalloffTexture`, `RebuildLayer`, `SetOverlay*`, `SetClearColor`, `SetUnderground*`, `SetOcean*`, `SetWaterfall*`, `SetMinimapOcean*`, `DoOceanRender`, `AlwaysDrawWaves`, `SetTransparentOcean`, `GenerateBlendedMap`, `VisitTile`, `ResetVisited`, `TileVisited` | Safe headless no-ops (except `VisitTile`/`ResetVisited`/`TileVisited` if minimap exploration uses them). |

### 5.2 `TileGroupManager`, `RoadManager` & `GroundCreep`

- **`TileGroupManager`** (17 native methods in binary): Manages bitsets/sets of tile IDs (`AddTileGroup([parent]) -> group_id`, `SetValidTileRange`, `AddValidTile`, `RemoveValidTile`, `AddInvalidTile`, `RemoveInvalidTile`, `SetIsLandTileGroup`, `SetIsOceanTileGroup`, `SetIsTransparentOceanTileGroup`, `SetIsImpassableTileGroup`, `SetIsInvalidTileGroup`, `SetIsNoiseTileGroup`, `SetInvalidTile`, `SetDefaultImpassableTile`, `SetFakeGroundTile`, `SetNoGroundOverlays`, `SetInvisibleTile`). Note that `IsLandTile`, `IsOceanTile`, `IsImpassableTile`, `IsInvalidTile`, `IsNoiseTile`, `IsTemporaryTile`, `IsShallowOceanTile` are Lua helpers injected onto the metatable in `scripts/tilegroups.lua`.
- **`RoadManager`** (10 native methods in binary): Loaded in `scripts/gamelogic.lua` from `savedata.map.roads` via `BeginRoad()`, `AddControlPoint(x, z)`, `GenerateVB(subdivs, minW, maxW, minEdgeW, maxEdgeW, jitter, is_cobble)`, and `GenerateQuadTree()`. Gameplay queries **`RoadManager:IsOnRoad(x, y, z) -> bool`** in `locomotor.lua:647` to apply the 1.3× road speed bonus (`fastmultiplier`). In Rust `dst-world`, store the subdivided Catmull-Rom / polyline capsule segments with half-width in a 2D spatial grid or quadtree for sub-microsecond `IsOnRoad` point-to-segment distance checks!
- **`GroundCreep`** (9 native methods) & **`GroundCreepEntity`** (`SetRadius(r)`): Used by spider dens (`spiderden.lua`) and `locomotor.lua:622,627` (`OnCreep(x, y, z) -> bool` slows non-spider entities; `GetTriggeredCreepSpawners(x, y, z) -> {spawner_ents}` wakes spiders with `"creepactivate"`). In Rust, model as a small list/grid of active circular creep zones (static tile creep + dynamic `GroundCreepEntity` circles).

---

## 6. Pathfinder Contract (`PathfinderLuaProxy`)

### 6.1 Complete Native API (All 12 Methods Verified via `nm -C`)

| Method | Signature & Contract |
| --- | --- |
| `AddWall(x, y, z)` / `RemoveWall(x, y, z)` / `HasWall(x, y, z) -> bool` | Mutates/queries blocked wall cells on the **1-unit navigation subgrid** (4×4 pathfinder cells per 4×4 world tile! Confirmed by `walls.lua` snapping to `floor(x)+0.5`, `atrium_gate.lua` calling `AddWall(x±0.5, 0, z±0.5)`, `support_pillar.lua` registering a `4×4` wall grid, and `nightmarerock.lua` registering integer offsets; double-checked in Probe 3a). Reference-counted or per-cell count recommended for overlapping walls. |
| `AddStaticHoppablePlatform(x,y,z)` / `RemoveStaticHoppablePlatform(x,y,z)` / `HasStaticHoppablePlatform(x,y,z)` | Registers/queries static hoppable platforms (`abysspillar.lua`, checked in `locomotor.lua:1809`). |
| `GetPathTileIndexFromPoint(x, y, z) -> (px, py)` | Maps world `(x, z)` to integer pathfinder cell coordinates (used by `locomotor.lua` to skip redundant searches when target stays in same cell). |
| `IsClear(x0, y0, z0, x1, y1, z1, [pathcaps]) -> bool` | Synchronous grid line-of-sight check (supercover DDA/Bresenham over 1-unit cells) verifying every traversed cell is passable under `pathcaps`. Used by `locomotor:FindPath()`, `FindWalkableOffset`, `FindSwimmableOffset`, `penguinspawner`, `minionspawner`, `beargeroffscreen`. |
| `SubmitSearch(x0, y0, z0, x1, y1, z1, [pathcaps]) -> handle` | Starts an A* path search; returns integer `handle` (or `nil` on immediate failure). |
| `GetSearchStatus(handle) -> int` | Returns `0` (`STATUS_CALCULATING`), `1` (`STATUS_FOUNDPATH`), or `2` (`STATUS_NOPATH`). |
| `GetSearchResult(handle) -> { steps = { {x=..., y=..., z=...}, ... } } \| nil` | Returns table containing 1-indexed `steps` waypoints in world coordinates (`locomotor.lua` starts steering toward `steps[2]` when `#steps > 2`). |
| `KillSearch(handle)` | Frees search handle and cached result. |

### 6.2 Exhaustive `pathcaps` Flags (Extracted Across All 4,118 Scripts)

| Flag | Default | Effect on Cell Traversability / Cost |
| --- | --- | --- |
| `ignorewalls` | `false` | When `true`, ignores `AddWall` cells (e.g., flying / shadow / minion spawn checks). |
| `ignorecreep` | `false` | When `false`, spider webbing (`GroundCreep`) adds traversal cost or avoids creep; `true` ignores creep penalty (set by players and spiders). |
| `allowocean` | `false` | Allows traversing ocean tiles (`OceanTiles`). |
| `ignoreLand` | `false` | Disallows land tiles (`LandTiles`) — combined with `allowocean = true` for aquatic mobs. |
| `ignorebridges` | `false` | Treats dock / temporary bridge tiles as impassable. |
| `player` | `false` | Player pathfinding flag (set by `player_common`). |
| `allowplatformhopping` | `false` | Automatically synced from `locomotor.allow_platform_hopping`; permits paths across narrow water gaps via hoppable platforms. |

### 6.3 Headless Rust Pathfinder Implementation (`dst-world`)

- Use a flat 1-unit cell grid backed by `Map` tile passability (sampled at cell center) + `walls: Vec<u16>` refcount + `static_platforms: HashSet<(i32, i32)>` + `GroundCreep` query.
- Run deterministic 8-connected octile-heuristic A* (diagonal moves prohibited from cutting wall corners!) with tie-breaking on `(f_cost, h_cost, cell_idx)` and optional string-pulling / `IsClear` smoothing.
- Execute synchronously inside `SubmitSearch` and store the result in `Slab<SearchResult>` — with a configurable `completion_delay_ticks: u32` (default `0` or `1` tick, matching live `locomotor` polling latency) so `GetSearchStatus` returns `STATUS_CALCULATING` if configured for 1-tick async parity, or `STATUS_FOUNDPATH` immediately!

---

## 7. Light & LightWatcher Gameplay Contract (`dst-world`)

Lighting is **core gameplay**, not rendering: it controls Charlie (`components/grue.lua`), night/cave sanity drain (`components/sanity.lua`), action/combat target visibility (`CanEntitySeeTarget` / `CanEntitySeePoint`), shadow hand spawning (`DARK_SPAWNCUTOFF = 0.1`), pig/hermit panic toward light, crop growth, and spider/monster light avoidance (`behaviours/avoidlight.lua`).

### 7.1 Complete Native Lighting API Inventory

- **`cLightEmitterComponentLuaProxy` (`inst.Light`, 14 methods)**:
  `Enable(bool)`, `IsEnabled() -> bool`, `SetRadius(r)`, `GetRadius() -> r`, `GetCalculatedRadius() -> r`, `SetFalloff(f)`, `GetFalloff() -> f`, `SetIntensity(i)`, `GetIntensity() -> i`, `SetColour(r, g, b)`, `GetColour() -> (r, g, b)`, `SetDisableOnSceneRemoval(bool)`, `GetDisableOnSceneRemoval() -> bool`, `EnableClientModulation(bool)` (visual flicker no-op headless).
- **`cLightWatcherComponentLuaProxy` (`inst.LightWatcher`, 8 methods)**:
  `IsInLight() -> bool`, `GetTimeInLight() -> sec`, `GetTimeInDark() -> sec`, `SetLightThresh(v)`, `SetDarkThresh(v)`, `SetMinLightThresh(v)`, `GetLightValue() -> float`, `GetLightAngle() -> deg_or_nil`.
- **`TheSim` Lighting Functions (4 methods)**:
  `SetAmbientColour(r, g, b)`, `GetAmbientColour() -> (r, g, b)`, `SetVisualAmbientColour(r, g, b)` (client/nightvision only), `GetLightAtPoint(x, y, z, [lightThresh]) -> float`.

### 7.2 Gameplay Consumers & Thresholds

| System | Lua Source | Exact Thresholds & Mechanism |
| --- | --- | --- |
| **Ambient Lighting** | `components/ambientlighting.lua` | Pushes real gameplay ambient RGB via `TheSim:SetAmbientColour(...)`: Day `(1.0, 0.902, 0.620)`, Dusk `(0.588, 0.588, 0.588)`, Night `(0, 0, 0)`, Full Moon `(0.329, 0.478, 0.612)`, Caves `(0, 0, 0)` (multiplied by weather `lightpercent`). Note `SetVisualAmbientColour` (Moggles/NightVision) does **not** alter `GetLightAtPoint`. |
| **Player `LightWatcher`** | `prefabs/player_common.lua` | `SetLightThresh(0.075)`, `SetDarkThresh(0.05)`, `SetMinLightThresh(0.61)` (comment: `--for sanity`). Native `cLightWatcherComponent::Update` tracks hysteresis state, accumulates `time_in_light` / `time_in_dark`, and pushes **`"enterdark"`** / **`"enterlight"`** events directly to the entity! |
| **Charlie (Grue)** | `components/grue.lua` | Listens for `"enterdark"` (removes `"light"` immunity, starts 5–10 s hit timer) and `"enterlight"` (adds `"light"` immunity, stops timer). |
| **Sanity Light Drain** | `components/sanity.lua` | Outside surface day: compares `LightWatcher:GetLightValue()` against `TUNING.SANITY_HIGH_LIGHT = 0.6` (`NIGHT_LIGHT`) and `TUNING.SANITY_LOW_LIGHT = 0.1` (`NIGHT_DARK`, else `NIGHT_DIM`). |
| **Target Visibility** | `simutil.lua` (`CanEntitySeePoint`, `CanEntitySeeTarget`) | Checks `TheSim:GetLightAtPoint(x, y, z) > TUNING.DARK_CUTOFF` (`0.0`) OR `CanEntitySeeInDark(inst)` (Moggles/nightvision). |
| **Fallback `IsInLight`** | `entityscript.lua:2103-2129` | Entities without `LightWatcher` call `TheSim:GetLightAtPoint(x, y, z, lightThresh)` with default hysteresis `lightThresh = 0.1`, `darkThresh = 0.05`. |
| **Shadow Spawners** | `shadowhandspawner.lua`, `hallucinations.lua` | Spawns where `TheSim:GetLightAtPoint(x, 0, z) <= TUNING.DARK_SPAWNCUTOFF` (`0.1`). |
| **Light Avoidance** | `behaviours/avoidlight.lua` | Reads `LightWatcher:GetLightAngle()` (angle toward brightest light source, or `nil` if in darkness/ambient-only) and walks in `angle + 180° ± 30°`. |

### 7.3 Exact Live-Verified Attenuation, Ambient & Angle Equations (`#17`, `max_err ≤ 7.55e-8`)

Typical gameplay light emitters:
- **Torch** (`torchfire_common.lua` + `tuning.lua`): `intensity = 0.75`, `colour = (180/255, 195/255, 150/255)`, `radius = {2, 3, 4, 5}`, `falloff = {0.5, 0.6, 0.75, 0.9}` (by Wilson skill tier).
- **Lantern** (`mininglantern.lua`): `intensity = Lerp(0.4, 0.6, fuel)`, `radius = Lerp(3, 5, fuel)`, `falloff = 0.9`.
- **Campfire / Firepit** (`campfirefire.lua`): `intensity = 0.8`, `radius = {2, 3, 4, 5}`, `falloff = 0.33`.
- **Cave Sinkhole Light** (`cavelight.lua`): day `(R=5, I=0.85, F=0.3)`, dusk `(R=5, I=0.6, F=0.6)`, night `(R=0, I=0, F=1.0)`.

**Exact `f32` formula (verified across all 56 live server sample points to `max_err ≤ 7.55e-8`)**:

$$p = \frac{-F}{\ln I}, \qquad R_{\text{calc}} = R \cdot \left(\frac{\ln 0.01}{\ln I}\right)^{1/p}$$

$$L_{\text{point}}(d) = \begin{cases} 0 & \text{if } d > R_{\text{calc}} \\ (0.2126\,r + 0.7152\,g + 0.0722\,b) \cdot I^{\,(d/R)^{\,p}} & \text{if } d \le R_{\text{calc}} \end{cases}$$

- **Ambient term**: `TheSim:SetAmbientColour(r, g, b)` quantizes each channel to 8-bit `a_c = round(c * 255) / 255` and contributes its **Euclidean norm** $\sqrt{a_r^2 + a_g^2 + a_b^2}$ (`(1,1,1) -> √3 = 1.7320508`).
- **Combination**: Ambient + all enabled point lights sum **additively** (note: exact `d == 0` co-located point lights early-out at `1.0` when luminance is white; guard `d == 0` cleanly).
- **`LightWatcher:GetLightAngle()`**: Returns degrees pointing **from watcher toward brightest light** via `atan2(-Δz, Δx)` (`(+2, 0) -> 180°`, `(-2, 0) -> 0°`, `(0, +2) -> -90°`, `(0, -2) -> +90°`), returning `nil` when no point light dominates.
- **Performance Note**: Live Overworld has `399` enabled lights across the entire map (`1,917` in Caves), of which only `~5–60` fall within `R_calc` of active watchers. Indexing enabled `Light` emitters in a coarse 32-unit spatial grid keeps `GetLightAtPoint` and `cLightWatcherComponent::Update` under **<0.2 µs**.

---

## 8. Live Verification Verdict Matrix (All Probes Complete, Board `#17`)

Every live probe requested in board `#9` has been executed on headless macOS DST build `768999` (`docs/research/LIVE_DST_MEASUREMENTS.md`) with zero unresolved physics/spatial/light unknowns:

| Probe | Target Subsystem | Live Empirical Verdict (Build 768999) | Frozen Constant / Rule in `dst-physics` & `dst-world` |
| --- | --- | --- | --- |
| **Probe 1a–1c** | Motor & Damping | `fixedTimeStep = 1/60 s`; instant motor response; `external` adds on top of BOTH `motor` & `override`; unmodified Bullet damping `v *= (1 - clamp(d,0,1))^(1/60)` (`d >= 1` zeroes `SetVel` in 1 substep) | `fixed_substep_secs = 1/60`, exact Bullet clamped damping, `v_target = (override ?? motor)_world + external` |
| **Probe 1d** | Gravity & Bounce | `g = -40.0 u/s²`; `damping = 0.9` terminal `vy ≈ -16.92 u/s`; ground `restitution = 0.5` (`e_comb = 0.25`), ground `friction = 1.0` (`μg = 4.0 u/s²`) | `gravity_y = -40.0`, `ground_restitution = 0.5`, `ground_friction = 1.0` |
| **Probe 1e–1f** | Capsule Separation & Callbacks | Short `r=0.5,h=1` vs `r=2.35,h=2` rests at `2.74–2.75 u` (3D hemisphere tucking); tall `minotaur` vs `pillar_ruins` rests at `4.0999 u`; `OnPhysicsCollision` fires **before `Update()`** with **pre-impact `vel = (17, 0)`** on `life = 1` | 3D vertical capsule-interval $\Delta y$ formula in `FastDstPhysics`; `life = 1` callback reads pre-resolution velocity; physics runs before `Update()` |
| **Probe 2** | `TheSim:FindEntities` | **3D Euclidean** (`dx²+dy²+dz² ≤ r²`), strictly origin-based, inclusive, case-insensitive tags, `mustoneof = {}` matches ALL, **spatial-bucket recency tie-break** (not GUID), immediate same-tick mutations, returns hidden/asleep/`INLIMBO` | `SpatialIndex` stores `(x,y,z)`, lowercases tags, uses push-to-back cell buckets + stable sort on 3D `dist_sq` |
| **Probe 3** | `Map` & `Pathfinder` | `GetTileCoordsAtPoint == GetTileXYAtPoint` (`(0,0) -> (W/2,H/2)`); `GetTileCenterPoint` supports 2- & 3-arg; pathfinder cell = **`1.0 u`**; coast overhang = **`+1.0 u` (`0.25 × TILE_SCALE`)** (`r=0.5` stops at `edge + 0.50 u`) | 1-unit pathfinder grid; `wall_offset_world = wall_offset_tiles * 4.0` |
| **Probe 4** | `Light` & `LightWatcher` | Exact closed-form `L(d) = (0.2126r+0.7152g+0.0722b) * I^((d/R)^(-F/ln I))` (`max_err ≤ 7.55e-8`), `R_calc` cutoff at `0.01`, additive + 8-bit quantized ambient L2 norm, `GetLightAngle = atan2(-Δz, Δx)` | Frozen exact `f32` lighting kernel in `dst-world` |
