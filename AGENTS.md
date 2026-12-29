# Working on DST MCP

## Read first

1. Read `docs/HANDOFF.md` for the verified state, operator preferences, unresolved movement issue, and PC acceptance plan.
2. Read `README.md` for setup and commands.
3. Read `mod/AGENTS.md` before touching Lua. Consult `scripts/AGENTS.md` for installation or game-server lifecycle work and `src/AGENTS.md` for the MCP bridge.

This repository is **intentionally public**. The project controls a real Don't Starve Together **Steam client** through MCP. On macOS and Windows, the client joined a dedicated server and selected Wilson. He collected a wild carrot, natural loose twigs and grass, then moved and stopped. Windows live evidence is in `validation.windows.json`. The operator reported smooth MCP walking with Lag Compensation OFF. A controlled same-route manual/MCP comparison remains outstanding.

## Operator intent and boundaries

- Autonomous iterative development and full computer use are authorized for the
  AI-plays-DST project: inspect and edit the implementation, run checks, install
  the owned mod, operate Steam/DST and ordinary setup dialogs, restart the local
  bridge/client/server, create separate experiment worlds, and test normal
  gameplay toward the operator's stated goals. Carry each working layer through
  live verification without asking again for routine implementation or lifecycle
  steps. Use the available computer-use tools for native UI interaction.
- Ordinary progression uses native client actions and server validation. The
  operator explicitly authorizes separate controlled combat worlds with scripted
  equipment/mob setup and native checkpoint resets. Keep trial setup and evaluator
  data separate from the client combat policy; do not feed hidden server state to
  the actor or label controlled trials as ordinary survival acceptance.
- The operator prefers **lag compensation OFF** for manual play. Do not change that setting automatically or present enabling it as the permanent fix. Manual Mac play also exhibited walking interspersed with position jumps; enabling prediction removed the visible symptom. Root cause is unproven.
- Carry one torch and keep two cut grass and two twigs for its replacement.
  Keep the torch stowed during day and dusk to conserve fuel. Prefer crafting
  a ready pickaxe first so that making the torch leaves it in inventory. Use
  existing partial torches before crafting another. Urgent night light takes
  priority. Toss a torch only for ready work that needs free hands and recover
  it before leaving the worksite.
- Pick up reachable loose twigs, cut grass, pigskin and big meat along the
  route whenever there is room to carry or stack them. Keep collecting these
  supplies after the current recipe is covered.
- After hammering a pig house or pig head, collect each reachable pigskin from
  the work receipt before boards, cut stone or twigs. Confirm the inventory
  gain and refresh the visible drops after each pickup.
- Implement behavior changes that advance the operator's explicitly requested
  gameplay strategy. Ask only for materially new product decisions outside that
  scope or actions that require user interaction/approval; ordinary fixes and
  implementation choices do not require another confirmation.
- Automatic startup, continuous survival management, and milestone progression
  are authorized. Arm the opening objective before joining; preserve explicit
  stop/manual takeover and disarm after game disconnects or world changes.
  Temporary MCP transport loss must not abandon an active client-owned encounter;
  reconcile its ownership before resuming higher-level work.
- Ordinary overworld mobs are gameplay encounters, not blanket reasons to abort.
  Detour or clear a blocking/attacking mob and resume the useful objective. Hunt
  for needed resources, including big meat from tallbirds or beefalo; nearby
  butterflies are useful opportunities. Do not attack unrelated mobs for its
  own sake. Natural death/ghost outcomes during combat learning are accepted and
  must be recorded honestly before any authorized retry or rollback.
- Give rooks room while Wilson is fighting another enemy. If both engage him,
  back off until he can face one at a time. Use this rule for surface rooks
  and damaged rooks in the Ruins.
- Combat iteration uses axe and log suit, normal damage and durability, and
  repeatable low-damage wins against spiders, tallbirds and single beefalo.
  Spider/warrior groups and pairs of beefalo are included. If a second beefalo
  joins, lead both away. When one visibly drops pursuit, turn back to bait
  the remaining beefalo so it keeps chasing. Once its herdmate is outside
  social aggro range, counter in the current recovery or after one bait.
  At night, carry light during the pull and fight under stationary light.
  Keep Lag Compensation OFF.
- Agent-directed native rollback for progression is authorized after retaining
  failure evidence and archiving the affected owned saves. Verify the selected
  checkpoint and restored survivor; distinguish retries from uninterrupted runs.
- Ping the operator when Steam login/Steam Guard, Klei agreements, OS installation permissions, or similar user interaction is required. Complete independent work while waiting.
- One Steam account/client is the supported scope. This is not a headless-player or server-spawned-companion implementation.
- Preserve unrelated personal and historical experiment saves. Bind trial/reset
  and progression rollback operations to an explicitly owned world. Never erase
  evidence of failed attempts or manufacture an uninterrupted success claim.
- Keep the repository public unless the operator explicitly requests a visibility change.
  Keep credentials, raw account logs, raw gameplay traces, recordings, personal saves
  and licensed game source out of commits and remote artifacts. Publish only
  sanitized gameplay evidence.

## Engineering rules

- Develop, test, and commit on `main` by default. Honor exact revisions
  requested for trials. Use a separate branch or worktree when the operator
  explicitly requests one.
- This is a single-maintainer project. Work directly and use subagents only
  when the operator explicitly requests delegation.
- Choose the simplest implementation that completely meets the current requirement. Keep concerns modular; avoid speculative configuration, abstractions, and indirection.
- Grow from working end-to-end behavior. Preserve a runnable product at each step.
- Do not preserve obsolete interfaces with compatibility layers or fallbacks. Remove obsolete paths; do not add migrations for this prototype.
- Prefer maintained libraries and existing dependencies for common functionality. Check documentation and types before assuming a library lacks a capability.
- Fail fast with understandable errors. Do not swallow exceptions or turn a broken prerequisite into apparent success.
- Deployment is the feature gate. Do not add feature flags or disabled-but-visible behavior without a request.
- If an existing checkout is dirty with the operator's active work, inspect it and ask **“Commit first or continue in place?”** Preserve the operator's edits.

## Repository map

- `mod/`: client-only Lua adapter. Polls localhost and uses DST's native lobby, replicas, action picker, locomotor, and RPCs.
- `map_model/`: offline DST worldgen dataset generator, 1:1 tile Overworld & Caves MapUNets, geodesic expected-travel-time frontier ranker, and loopback PyTorch inference server (`127.0.0.1:8768`). See `docs/MAP_UNET.md`.
- `sim/dst-rust-sim/`: self-contained Cargo workspace for the full-game headless Rust DST simulator (`dst-sim`, `dst-rl` / `libdst_rl` C-ABI `SimPool`, `dst-replay`, `dst-viewer`, Build `768999` LuaJIT/Lua 5.1.5 + optional Bullet3) and authoritative DST Native RL v1.0 spec (`sim/dst-rust-sim/docs/RL_NATIVE_V1_SPEC.md`; unified session handoff in `docs/HANDOFF.md`).
- `src/bridge.mjs`: one active command, lifecycle/session tracking, stale-session rejection, completion and timeout state.
- `src/server.mjs`: Streamable HTTP MCP endpoint and game exchange endpoint, both loopback-only on port 8766.
- `scripts/call.mjs`: real MCP SDK client for inspection and command calls.
- `scripts/paths.mjs`: Steam install layouts and repository-local data paths.
- `scripts/server-setup.mjs`: initialize an isolated development cluster from committed nonsecret templates.
- `scripts/server-start.mjs`: launch the native dedicated server and save/shut it down.
- `scripts/install-mod.mjs`: install only the owned `dst_mcp` mod and its marked enablement entry.
- `config/`: nonsecret cluster templates. Do not put a real token here.
- `test/`: bridge tests, platform/installation fixtures, and a restricted Lua runtime test using the locally installed game's JSON implementation.
- `validation.json`: sanitized evidence from the original Mac gameplay test, not proof of Windows behavior.
- `.local/`: ignored tokens, logs, traces, game saves, and runtime data. Never stage it.

## Verification

Run `npm ci` and `npm test`. Without DST installed, the Lua integration test may explicitly skip; report that skip. With DST installed or `DST_GAME_DIR` set, it must run. Do not copy the game's `scripts.zip` or extracted source into the repository.

For gameplay changes, verify through an actual MCP client and the real Steam game. An accepted command or an animation is not completion. Harvest success requires an inventory increase. Joining succeeds only after the actual lifecycle reaches character selection or gameplay. Fresh character selection must not silently replace an existing survivor.

Use the live acceptance sequence in `docs/HANDOFF.md`. Save and stop the isolated server after unattended testing so the survivor does not die while work continues. Distinguish unit tests, local gameplay, Windows fixtures, and Windows live evidence in reports.

Record the exact commit, installed adapter version, and any local changes
used for each live result. Mark live verification as pending until the
intended scenario exercises the change.

Before committing, inspect the staged file list and diff. Before pushing, review
all outgoing commits for credentials, `.local` files, raw logs, personal saves,
hardcoded host paths and copied Klei source. Never publish the server token.
