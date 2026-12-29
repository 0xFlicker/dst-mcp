# dst-rust-sim

Can we run a Wilson expedition faster than real time while preserving the decisions that matter in Don't Starve Together?

This is an exploratory project for a headless Rust runtime. The working idea is to run gameplay Lua from an operator's installed copy of DST, supply the native services it expects, and start from pregenerated worlds. The first test of that idea is whether we can reproduce a short interaction tick by tick.

**Status — documentation only.** There is no Cargo project, executable, build step, dependency selection or benchmark harness here. Early offline Lua probes are documented in the findings. No game files are included. This is an independent research project with no affiliation with Klei.

## Start here

| Document | What it answers |
| --- | --- |
| [Session handoff](docs/HANDOFF.md) | Where did we leave off and what should we investigate next? |
| [Lua runtime feasibility plan](docs/RUNTIME_PLAN.md) | Which native bindings do we need, and how will we measure speed and memory? |
| [Research findings](docs/FINDINGS.md) | What did the installed Lua, animation metadata and existing trials tell us? |
| [Runtime design](docs/ARCHITECTURE.md) | What belongs in Lua, Rust and the evaluation harness? |
| [Measurement plan](docs/VALIDATION.md) | How will we distinguish competing explanations and detect drift? |
| [Agent instructions](AGENTS.md) | How should contributors handle evidence, local files and changes? |

## Why this project exists

The sibling project `dst-mcp` already has fast Rust simulators for the Ancient Guardian and general combat. Each specialized simulator encodes selected mechanics independently. This project asks whether a shared runtime could cover many more interactions, particularly ones that cross systems.

Consider a Guardian leap. Lua picks the destination, uses animation length to set speed, schedules a ground pound and checks nearby entities on landing. Timing, movement or query membership can each change whether Wilson gets a damage window. [That leap](docs/FINDINGS.md#the-guardian-leap) is our first end-to-end diagnostic.

The eventual use cases are replaying decisions, comparing alternative routes from the same starting state, and training small policies on many expeditions. Real Steam gameplay remains the acceptance test. Keep the existing fast simulators and the live expedition work moving independently.

## Scope

- Begin with single-player Wilson under authoritative server rules. Use existing world generation and import selected scenarios. Reimplementing world generation is low priority.
- Prioritize time, lifecycle, spatial queries, movement, collisions and virtual animations. Avoid rendering, audio output, Steam services and multiplayer transport in the first experiments.
- Report coverage by scenario, outcome and source build. A percentage of scripts loaded is a poor measure of gameplay fidelity.
- Keep local installations, assets, saves, recordings and raw results outside Git. See [data boundaries](AGENTS.md#data-boundaries).
