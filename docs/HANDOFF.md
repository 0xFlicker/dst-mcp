# Session handoff

**Current state** — The operator created an empty sibling folder and requested Git initialization and documentation only. This is the first research baseline. No implementation, native instrumentation, dependency setup or benchmark has begun. No follow-up experiment is running.

## Next discussion

Investigate **entity lifecycle, sleeping and simulation scheduling**. How much of a populated world actually runs each tick? The answer affects compatibility and throughput more than an empty-world benchmark.

1. Inspect the local Lua update loop, scheduler, stategraph and brain managers, entity sleep/wake hooks, periodic tasks and long-update behavior. Identify where control crosses into the engine. Record which ordering is visible in Lua and which requires measurement.
2. Trace the same lifecycle for an inert resource, a spider, a dropped perishable and an inventory item. Ask what happens when the last player leaves, simulation pauses, the world saves or the shard unloads. Keep these conditions separate.
3. Design the smallest controlled server observation from [the first experiments](VALIDATION.md#first-experiments). Establish what can be observed without changing the result. Discuss instrumentation scope before implementation.
4. When implementation is requested, choose a narrow feasibility test. Confirm Lua dialect, minimal initialization dependencies and missing binding diagnostics before committing to a full engine or a physics library.

## Decisions already made

- Use pregenerated worlds. World generation is low priority. Start with small arrangements, then establish which runtime data must supplement the existing map exports.
- Preserve Lua gameplay rules where practical. Rendering and audible output are unnecessary. Virtual animation and gameplay light are required.
- Treat Bullet as a candidate based on local evidence. Avoid assuming that exposed damping and velocity commands map directly to upstream functions.
- Keep three evidence levels separate. The real game is the reference, the proposed compatible runtime is experimental, and the sibling optimized Rust simulations provide useful baselines.
- No numerical fidelity target or throughput claim has been established. Measure decisions and outcomes before expanding scope.

## Reference points

Read [findings](FINDINGS.md), [design](ARCHITECTURE.md) and [validation](VALIDATION.md). In the sibling `dst-mcp` repository, consult `docs/HANDOFF.md` for operator preferences and trials, `docs/RUST_SIM_PLAN.md` for the earlier specialized design, `sim/dst-ag-sim` and `sim/dst-combat-sim` for comparison and `docs/MAP_UNET.md` for the world pipeline.

Three private human Wilson expeditions are indexed in the sibling project's handoff by chronology. Run 1 includes rook interference and a retry. Run 2 is a day-six uninterrupted Moggles run. Run 3 includes unconventional Ruins connectivity, two retries, pan flute use, Magiluminescence and a cluster of shadow tentacle hits. These are useful downstream scenarios. Client observations cannot establish authoritative callback order. Keep raw recordings and file inventories private.

The wider goal is to evaluate decisions from LLM-directed MCP expeditions, explore alternatives from matched conditions and eventually train smaller policies. Continue real-game trials independently. Never feed privileged world information or future events into a policy.
