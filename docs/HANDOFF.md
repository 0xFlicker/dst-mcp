# Session handoff

**Current state** — Documentation only. Subsequent inspection and one-off LuaJIT probes are summarized in [findings](FINDINGS.md#offline-lua-probes). The original scheduler and hunger component ran with mock services. No Rust host, in-repo probe, populated world benchmark or live instrumentation exists.

## Next task

Start with [the native dependency inventory](RUNTIME_PLAN.md#1-inventory-native-dependencies-first). Compare dedicated startup with the smallest route to creating, ticking and removing one entity. Record Lua dependencies, native candidates and unresolved dynamic calls separately. The first decision is what the host must supply before EntityScript can initialize.

Then reproduce the isolated probes and profile [entity lifecycle and scheduling](FINDINGS.md#entity-lifecycle-and-scheduling) on an authorized controlled server. Measure actual work per tick before projecting throughput or per-world memory. The [runtime feasibility plan](RUNTIME_PLAN.md) gives the milestone sequence and decision criteria.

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
