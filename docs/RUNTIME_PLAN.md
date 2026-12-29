# Lua runtime feasibility plan

**Decision to make** — Can a small Rust host execute the installed gameplay Lua accurately enough for expedition research, and what limits the number of simultaneous worlds? The next deliverable is a measured inventory of host dependencies for one entity. Runtime selection comes later.

[Prior observations](FINDINGS.md#offline-lua-probes) include a working hunger timer with mock services. No simulator or reproducible harness exists in this repository yet. Keep source archives, raw inventories and traces local under the [data rules](../AGENTS.md#data-boundaries).

## 1. Inventory native dependencies first

Start with build 768999 if available. Record any build change. Use two roots for comparison, the normal dedicated-server startup path through `main.lua` and a minimal scenario that creates an entity, schedules hunger, advances time and removes the entity.

1. Read the installed archive in memory. Index module imports, top-level initialization, globals read and defined, method calls and callback registrations. Preserve the difference between what runs on load and what runs only when a method is called. Record conditional branches for master simulation, client and dedicated server.
2. Resolve Lua definitions, aliases, inherited methods and module returns before classifying native candidates. Track receiver type as well as method name. For example, a Lua method that wraps an existing native method can require a binding at load time. Keep computed calls and uncertain receivers in a separate unresolved list.
3. Group requirements by scenario and service. Include host-to-Lua callbacks, fields, constructors, return arity, identity, mutations, event delivery and timing. Count distinct contracts, static call sites and observed invocations separately.
4. Cross-check with a restricted loader in a fresh state per scenario. Capture the first unresolved dependency, loading chain, phase and receiver. After resolving one dependency, rerun from a clean state. Count unvisited branches as untested. A catch-all no-op would hide the very interface we need to discover.

**Deliverable** — A private dependency graph and a sanitized table like the one below. Rank work by the next scenario it unlocks. Record high-frequency calls separately for later profiling.

| Candidate | Earliest observed need | How to resolve it |
| --- | --- | --- |
| `TheSim` | Normal startup queries debugger configuration | Isolate bootstrap-only services and compare registration effects |
| `Entity.AddNetwork` | EntityScript captures an existing method while loading | Trace native class setup and the replica fields consumers read |
| `toarrayornil` | First scheduled hunger task | Verify nil and multiple-argument semantics against the reference |
| `Asset` | Spider prefab registration | Identify metadata used later before treating visual work as optional |

**Exit** — For each root, report reachable modules, likely native contracts by subsystem, unresolved dynamic sites and the first blocker. Give a bounded estimate for the first entity and list excluded systems. Do not extrapolate whole-engine effort from an archive-wide method count.

## 2. Reproduce the runtime baseline

- Compare a Lua 5.1 reference build with LuaJIT in interpreter and JIT modes. Pin exact builds, runtime options and host architecture. A version string is insufficient to establish compatibility.
- Test syntax or bytecode loading, module initialization, construction and actual ticking separately. Reproduce the [two failures](FINDINGS.md#offline-lua-probes). Determine whether each is reachable in the target scenario. Resolve the weather compiler issue before claiming surface-world support. Record any deviation from unmodified script behavior.
- Recreate the hunger test with the module set, load order, clock, scheduler, mock boundaries and input counts documented. Assert values, callback ticks and cancellation after removal. Capture errors for deliberately missing bindings.
- Compare minimal startup with the normal path for required globals, registry contents, prefab registration and event handlers. Keep frontend and platform work outside the minimal path where equivalent behavior has been demonstrated.

**Exit** — A fresh process reproduces the component result and reports every substitute. Select a candidate runtime on behavior first. Defer the Rust binding library decision until the required dialect and API surface are understood.

## 3. Measure the real workload

Before building world-scale benchmarks, use an authorized isolated server and a matching client. Follow [the comparison protocol](VALIDATION.md#how-to-compare).

- Count resident entities, awake entities, limbo objects, registered updates, actual component calls, active or waiting brains, stategraph updates and tasks executed. Record physics activity only where observable. These sets overlap. Report both unique actors receiving work and callback volume per tick.
- Compare idle spawn, travel, forest, spider den, Ruins and combat. Record distribution over time, entity mix, elapsed time and observer overhead. Repeat with the surface empty during cave travel. Keep entity sleep, game pause and shard suspension separate.
- Move across the activation boundary in both directions. Trace an inert resource, spider, perishable and carried item through sleep, wake and removal. Check whether observation wakes them. Distinguish continuous work from catch-up on wake.

**Exit** — Publish sanitized workload ranges and a timeline of one lifecycle. Use the measured active-to-resident ratios to size the next experiments. Leave unobservable native phases explicitly unknown.

## 4. Prove one interaction at a time

| Stage | Add only what the scenario requires | Evidence to advance |
| --- | --- | --- |
| Entity | GUID, registry, tags, transform, events, scheduler | Same-tick query and removal behavior, no stale callbacks or identity reuse |
| Resource | One original simple prefab, ownership and sleep | Spawn, pick up, drop and remove with matching counts and eligibility |
| Wilson | Original player and relevant replica contracts | Hunger, eating, damage and inventory receipts agree with the server |
| Spider | Brain, stategraph, query, virtual animation and motion | Target choice, hit timing, sleep and wake agree in repeated trials |
| Guardian | Collision, delayed rings and landing search | Explain the [15-frame versus 16-tick discrepancy](VALIDATION.md#guardian-leap) before changing timing |
| Region and world | Pregenerated terrain, entity relationships, timers and lighting | Repeatable route with the same decisions and outcomes on a second layout |

Record first divergence and repeatability at every stage. Keep unsupported mechanics visible. If a stage requires broad unsupported services, retain the last validated scenario as a useful standalone test and reassess scope. World generation stays external.

## 5. Decide whether Lua is the bottleneck

Measure each stage above with the same commands, initial conditions and outcome checks. Separate startup, warm-up, timed execution and teardown. Start with one worker. Use repeated paired runs and report the spread, hardware and profiling overhead.

| Question | Measurement |
| --- | --- |
| What does a world cost? | Cold and warm startup, reset time, Lua heap before and after collection, process private memory, peak resident memory and native allocations |
| What scales with population? | Vary resident count at fixed active count, then active count at fixed population. Report marginal cost by prefab and sleep state |
| Is time spent crossing the host boundary? | Measure call counts and time for scalar getters, entity references, queries returning arrays, event callbacks and nested calls |
| Is garbage collection limiting throughput? | Allocation rate, collection frequency, pause distribution, retained heap after repeated spawn, removal and reset cycles |
| Does JIT help real gameplay? | Compare interpreter and warmed JIT on identical mixed workloads. Check event agreement, CPU samples, trace exits and tail tick latency |
| How many worlds fit? | Increase independent workers until throughput flattens or memory pressure appears. Measure aggregate simulated seconds per wall second and incremental private memory |

Attribute time to Lua execution, garbage collection, conversions, host work, physics and policy inference without double counting nested calls. Use full collections for footprint snapshots outside timed windows. Report inference separately and end to end. A faster isolated kernel matters only if it improves representative throughput with equivalent outcomes.

**Decision** — If Lua execution dominates, test JIT or one measured hotspot. If crossings dominate, reduce conversions while preserving identity and event order. If memory dominates, measure shared immutable inputs before considering lazy entities. If native work dominates, optimize the measured service first. Keep a narrow reference harness if full-world fidelity costs more than the experiments justify.
