# Evidence from the investigation

**Historical baseline + live runtime updates.** The sections below preserve the original pre-implementation inspection of Windows DST build **768999** (`scripts.zip` relative paths, sibling `dst-mcp` baseline `c6b461bd1e808eccbcfb603c1ea47600b299838f`). Subsequent **live macOS dedicated-server build `768999` measurements** and implemented Rust runtime verifications are documented in [docs/research/LIVE_DST_MEASUREMENTS.md](research/LIVE_DST_MEASUREMENTS.md), [docs/research/ARCHITECTURE_SPEC.md](research/ARCHITECTURE_SPEC.md), and [the unified handoff](../../../docs/HANDOFF.md).

**Evidence key.** Lua establishes what scripts request. Metadata suggests nominal values. Client observations include sampling and replication effects. Sibling Rust constants are modeling choices. Authoritative server measurements (now captured in `docs/research/LIVE_DST_MEASUREMENTS.md`) resolve the native ordering, Guardian leap 15f/16t timing, Bullet collision velocity lifetime, light falloff, and 2D XZ sleep/wake hysteresis questions listed below.

## Lua and host boundary

The installed archive had 4,133 entries, including 1,637 prefab, 836 component, 265 stategraph and 200 brain Lua files. These counts describe the potential dependency surface. They do not establish how many scripts can boot unchanged.

| Lua inspected | Responsibility visible in Lua | Services expected from the host |
| --- | --- | --- |
| `update.lua`, `scheduler.lua`, `stategraph.lua` | Dispatch scheduled work, brain and stategraph updates, timelines and events | Clock sources, native update phases, activation and callbacks |
| `entityscript.lua`, `standardcomponents.lua` | Entity behavior and component composition | Entity identity, transforms, tags, parenting, validity and sleep |
| `components/locomotor.lua` | Steering, motor requests, route handling | Physics, terrain checks, roads and asynchronous path searches |
| `components/combat.lua`, `components/groundpounder.lua` | Target selection, range, hit rules and delayed damage | Time, positions, spatial queries and events |
| `components/builder.lua`, `components/inventory.lua` | Crafting and item ownership | Spawn, attachment, placement, replicas and server state |
| `map/forest_map.lua` | World creation orchestration | WorldSim geometry, roads, topology, connectivity and maze operations |

Pregenerated inputs remove the need to replicate the WorldSim generation pipeline. Runtime passability, terrain edges, pathfinding and entity initialization are still required. Verify what the existing map dataset retains before assuming it is a playable save.

## Animation without rendering

`constants.lua` defines FRAMES as 1/30 second. A frame scheduled by a Lua stategraph refers to elapsed state time. The native animation clock has a distinct playhead, rate and completion semantics. Neither establishes the physics substep count. `stategraph.lua` advances state time, checks timeouts and walks due timeline entries. The ordering of native callbacks around that work is still open.

For Wilson's normal chop loop in `stategraphs/SGwilson.lua`, the buffered work action runs at state frame 2, the pre-chop restriction clears at 9, held input is checked for continuation at 14 and the chopping tag changes at 16. Frame 2 is relative to loop entry, not the initial player input. Interrupting after work but before recovery is a useful test.

The Guardian uses the rook bank. Local inspection of `anim.bin` inside `data/anim/rook.zip` and `rook_attacks.zip` suggests these nominal durations. This was a targeted metadata check, not validation of a general decoder. No texture rendering was needed.

| Clip | Apparent frames at 30 fps | Seconds | Sibling Rust ticks |
| --- | ---: | ---: | ---: |
| jump_atk_loop | 15 | 0.500 | 16 |
| jump_atk_pst | 22 | 0.733 | 22 |
| stun_pst | 74 | 2.467 | 74 |
| stun_hit | 11 | 0.367 | Uncompared |
| taunt | 40 | 1.333 | 40 |

### The Guardian leap

In `stategraphs/SGminotaur.lua`, leap preparation uses a 1.5 second timeout. The airborne state aims two units beyond the target along the facing direction. It divides travel distance by the native clip length, overrides motor velocity and switches to the WORLD collision mask. At state frame 14 it requests a ground pound. Animation completion triggers the landing check. Exiting the state clears the override and restores obstacle behavior.

`components/groundpounder.lua` schedules rings with an initial delay of zero and a default interval of 0.2 seconds. The prefab requests two damage rings. A zero-delay task, animation completion, landing search and damage receipt are separate events. In `prefabs/minotaur.lua` the landing search uses radius 4 and evaluates qualifying entities. Its result can decide recovery versus stun.

The sibling `sim/dst-ag-sim/src/config.rs` uses 16 airborne ticks from empirical observations. Its `src/guardian.rs` ties first-ring damage to simulated landing. Client samples in human expeditions 2 and 3 showed airborne frames through 14, sometimes repeating 14, at roughly 15 Hz. That is consistent with a 15-frame clip. It cannot tell us which server tick delivered completion. Preserve the 16-tick baseline until the [leap experiment](VALIDATION.md#guardian-leap) explains the difference.

Other open issues include clip queues, interruption, looping, playback speed, frame seeking, sleep, completion events and directional variants. A virtual player must answer time and frame queries as well as deliver events.

## Physics and collision

**Strong evidence for Bullet integration.** Both installed Windows client and dedicated server executables contain the names btRigidBody, btCollisionObject and btCapsuleShape. The native callback consumed in `physics.lua` supplies two entity IDs, world contacts on A and B, a normal on B and contact lifetime in frames. Those closely match [Bullet contact fields](https://github.com/bulletphysics/bullet3/blob/master/src/BulletCollision/NarrowPhaseCollision/btManifoldPoint.h). This does not establish the exact version, active solver, customizations or update order.

| Lua configuration | Mass argument | Radius | Capsule height argument |
| --- | ---: | ---: | ---: |
| Standard player in `prefabs/player_common.lua` | 75 | 0.5 | 1 |
| `prefabs/rook.lua` | 50 | 1.5 | 1 |
| Guardian obstacle restoration in `prefabs/minotaur.lua` | 100 | 1.75 maximum | 4 |

`standardcomponents.lua` requests zero friction, damping 5 and a character mask including world, obstacles, small obstacles, characters and giants. [Upstream Bullet](https://github.com/bulletphysics/bullet3/blob/master/src/BulletDynamics/Dynamics/btRigidBody.cpp) clamps ordinary rigid-body damping to 0–1. Measure stopping behavior before assuming a direct mapping. Treat capsule parameters as arguments until effective dimensions are measured.

- Ordinary motor requests, forced overrides, velocity, stop and teleport may behave differently. Test each separately. The X/Z plane is a useful starting hypothesis for walking. Vertical motion still matters for launches and platforms.
- The Guardian restores solid behavior progressively. It initially permits character passthrough, checks eligible nearby characters within two units, accounts for their radii and rechecks every half second until full size is restored.
- Its obstacle callback skips players, invalid or recently processed objects and squared speed below 42. It schedules handling two Lua frames later. Barrier and quake tags influence stun and obstacle consequences. Whether the callback sees incoming or resolved velocity matters.
- Keep physical touch, combat range, entity discovery and damage separate. Nominal maximum Wilson plus Guardian body radii total 2.25 units. The sibling simulator models charge attack reach at 4.10 and speed at 17 units/s. Its permanent and fallen pillar thresholds of 4.15 and 2.80 came from 92 and 151 observations respectively. They are calibration references, not native shape definitions.

## Spatial queries

A textual sweep of the installed scripts found 938 references to `FindEntities` in 511 files, 29 to `FindEntities_Registered` in 20 files and 26 to `RegisterFindTags` in 18 files. Counts can include comments and say nothing about runtime frequency.

- Call sites supply X/Y/Z, radius, required tags, excluded tags and an optional any-of list. The expected ordinary case is all required, no excluded and at least one of the supplied alternatives. Measure nil, empty and conflicting lists. Registered calls appear to reuse tag filters through a handle.
- A developer comment in `simutil.lua` explicitly says native results are distance-sorted. The singular FindEntity helper iterates in order, skipping self, checking visibility and applying a predicate. Combat assistance stops after enough eligible helpers agree. Tie order can therefore change a fight.
- `entityscript.lua` computes point distance in X/Z. `components/playercontroller.lua` expands searches and then adjusts target distance by physical radius. Ground-pound logic expands some platform queries. These suggest origin-based lookup. They do not prove the native query ignores height or extent.
- Callers often check visibility, death or validity and explicitly exclude INLIMBO. Test default inclusion independently for each state. Client queries see a different population from server queries. Never equate a server query result with agent knowledge.
- Unknowns include tie order, exact radius boundary, parent transforms, tag mutation, sleep, pending removal, same-tick visibility and whether existing result arrays retain removed references. A separate spatial index is plausible. No particular native data structure has been established.

## Entity lifecycle and scheduling

Inspection of build 768999 after bootstrap found several independent kinds of sleep. No active-world percentage or dedicated-server activation radius has been measured.

- `mainfunctions.lua` registers a native entity by GUID in Ents. `entityscript.lua` defers brain startup until the engine supplies the initial sleep state. Removal unregisters managers and cancels work. Test the lifetime of surviving Lua references separately.
- Engine entity sleep invokes prefab and component callbacks, disables the brain and hibernates the stategraph. A factory-backed brain can be discarded and recreated on wake outside limbo. Physics sleep has separate callbacks. Gameplay sleep is another state entirely.
- Combat cancels periodic retargeting and locomotion stops on sleep. Eligible spiders can return home. Evergreens shed some components. Growable can defer growth and catch up on wake unless configured for offscreen growth. A global long update is a separate mechanism. Verify actual shard behavior.
- Hunger normally schedules one-second updates. Perishable schedules roughly 10–10.27 seconds apart with a randomized initial delay. Entity sleep alone does not establish which scheduled tasks run.
- In `update.lua` the ordinary scheduler catches up outstanding ticks, then registered component updates and deferred changes run, then stategraphs and brains run for each outstanding tick. Managers can wait for deadlines or hibernate. Native animation, activation and physics ordering remains open.
- In `scheduler.lua` a newly scheduled ordinary task has a minimum deadline of the next scheduler tick, even for zero delay. Check the Guardian's first ring against that deadline before attributing a one-tick offset to animation.

## Offline Lua probes

These one-off in-memory probes used Windows build 768999 and LuaJIT 2.1.1736781742 via a local Python process. They ran outside this repository. No harness, game files or raw captures are checked in. Both game executables contained Lua 5.1.4 version strings. Klei's exact runtime configuration remains unknown.

| Probe | Observed result | Limits |
| --- | --- | --- |
| Load each Lua entry separately | 4,117 of 4,119 accepted from 4,133 archive entries, about 49.2 MiB uncompressed Lua input | No gameplay execution in this pass |
| Failures | `nis/xbnyn.lua` contained incompatible bytecode. `components/weather.lua` exceeded the tested compiler's 60-upvalue limit | Weather is referenced by `prefabs/forest_network.lua`. Check reachability separately for each scenario |
| Normal startup | After basic time support, `main.lua` stopped at a missing TheSim. EntityScript separately needed Entity | Neither path reached a running world |
| Selected definitions | 24 modules initialized with JIT off. Approximate collected Lua heap grew from 29.5 KiB to 620.5 KiB | Excludes native memory and complete entity instances |
| Hunger | Original component and scheduler produced 100, 99, 98, 97 at seconds 0–3 | Default component on a mock entity. No player prefab or server parity test |

The 24 modules loaded in order were `class`, `vector3`, `vecutil`, `vec3util`, `mathutil`, `math2d`, `scheduler`, `stategraph`, `behaviourtree`, `brain`, `physics`, `util/sourcemodifierlist`, `components/hunger`, `components/health`, `components/timer`, `components/perishable`, `components/spdamageutil`, `util/tickrate`, `equipslotutil`, `techtree`, `components/combat`, `components/locomotor`, `components/inventory` and `components/builder`. The loader supplied selected modules in memory and cleared preload entries before the retained heap reading.

The probe supplied a 30 Hz clock, argument packing, profiler callbacks, mock replica setters and event handling. Its mock periodic-task method delegated to the original scheduler. After three seconds it added 1,000 mock hunger entities to the original one. Three consecutive 900-tick windows in each mode left the first added entity at 70, 40 and 10 hunger.

| LuaJIT mode | Added Lua heap for 1,000 mocks | Wall milliseconds per 900 ticks |
| --- | ---: | --- |
| Interpreter | 1,782.2 KiB | 65.94, 68.04, 74.86 |
| JIT enabled | 1,812.5 KiB | 13.80, 11.66, 17.28 |

These timings cover a homogeneous scheduler workload. The interpreter was LuaJIT with compilation disabled. The three windows shared state within each mode. Neither mode exercised real Rust bindings, full brains, spatial queries, physics or populated worlds. The [runtime plan](RUNTIME_PLAN.md) defines the comparisons needed before selecting a runtime.
