# Runtime architecture

**Status — implemented across 10 Cargo workspace member crates + 2 excluded `[patch.crates-io]` vendored Lua source crates.** The hypotheses originally framed below were evaluated against live build-`768999` server measurements and frozen into the implemented workspace specification in [docs/research/ARCHITECTURE_SPEC.md](research/ARCHITECTURE_SPEC.md). See [the unified handoff](../../../docs/HANDOFF.md) for current verification verdicts, crate inventory, and remaining gaps. The design principles below remain the governing architectural invariants.

## Boundaries

| Layer | Proposed responsibility | First uncertainty |
| --- | --- | --- |
| Scenario input | Load selected pregenerated terrain, entity state and initial conditions | Which identifiers, relationships, timers and components survive export? |
| Rust host | Own simulation time, entity handles, native services and deterministic input delivery | Where do native updates interleave with Lua? |
| Embedded Lua | Load installed, version-matched scripts in memory and reuse their gameplay rules | Which dialect, globals and startup dependencies are essential? |
| Observation adapter | Expose client-equivalent observations and accept normal player actions | Which data would actually be visible, replicated and actionable? |
| Evaluator | Record authoritative events, compare traces and score outcomes | Which divergence first changes an action or outcome? |

The reference path is a controlled DST server with its matching Steam client. Server internals are available only to the evaluator. Keep commands, receipts and observable outcomes comparable to `dst-mcp`. Model network latency later where it changes decisions. Do not give a simulated policy perfect access to the server just because the transport is absent.

## Initial design choices to test

1. **Start small.** Try a bounded scenario loading only the Lua modules needed for a single interaction. Compare that with the dependency surface of normal server startup. Inventory implicit globals, registration order, engine-created objects, replica/net variable behavior and missing calls. Evaluate [mlua](https://docs.rs/mlua/) after confirming dialect compatibility. Do not assume LuaJIT or a particular Lua version is interchangeable.
2. **One logical world per isolated worker.** Keep clocks, random streams, identities and pending events independent. Record update phase and sequence within a tick. Establish deterministic replay in a single world before parallel execution. Time skipping must respect scheduled work, active movement and offscreen updates.
3. **Preserve entity identity.** Lua may keep references after movement, parenting or removal. Distinguish logical validity from storage reuse. Cover tags, prefab initialization, transform propagation, sleep, limbo and removal before optimizing entity storage.
4. **Use a virtual animation clock.** Track bank, clip, duration, rate, elapsed time, pause, looping and queued clips. Return frame and completion state as Lua expects. Test native event delivery independently of stategraph deadlines. Avoid visual assets unless a gameplay query demonstrably needs attachment metadata.
5. **Keep query behavior separate from physical contacts.** Begin with an exhaustive reference scan. Compare a uniform grid against it later, including static and moving bodies. Benchmark candidate counts, dense piles, sort costs and Lua table allocation. Intern tags and reuse filter handles only after behavior is pinned down. Preserve entity references and result lifetime.
6. **Select a physics backend by measured agreement.** Compare a narrow Bullet wrapper, Rust-native Rapier or simple ground-plane geometry on the same captured paths. Bullet is a credible reference candidate. The Klei motor, filters, terrain representation and callback order still require measurement with any backend.
7. **Use pregenerated inputs.** Audit an owned surface and cave snapshot for passability, tile scale, roads, topology, blocking objects, entrances, shard links, existing entities and saved relationships. A terrain raster alone cannot restore a working world. Begin with hand-specified test arrangements, then add imports. Leave map generation to DST.
8. **Support replay before branching.** Verify that a fixed initial scenario plus logged actions reproduces the same events. Later investigate snapshots that cover Lua closures, scheduled callbacks, random state, physics contacts and identities. A serialized position list is insufficient for faithful counterfactuals.

## Scope and tradeoffs

Defer rendering, audible output, storefronts, lobbies, cosmetics and full multiplayer. Lighting, darkness, targeting, sleep, terrain, cooldowns, inventory and action completion are gameplay even without graphics. Stub each peripheral API only after observing its callers.

Keep the sibling pure Rust combat simulators for high-throughput specialized training. Use a compatible host to test interactions such as a rook interrupting the Guardian encounter. Validate promising policies in the real client. If Lua startup or native compatibility dominates the work, a narrow mechanics test harness is still useful. Reassess after the first cross-system scenario.

The [isolated hunger timings](FINDINGS.md#offline-lua-probes) do not establish world simulation speed. Follow the [runtime plan](RUNTIME_PLAN.md) before selecting a backend. Benchmark simulated seconds per wall second, tail tick latency, memory per world, reset cost and divergence on identical scenarios. Separate stripped-down microbenchmarks, active combat, sparse exploration and populated worlds. Report hardware, worker count, policy inference cost and game build.
