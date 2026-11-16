# Working on DST MCP

## Read first

1. Read `docs/HANDOFF.md` for the verified state, operator preferences, unresolved movement issue, and PC acceptance plan.
2. Read `README.md` for setup and commands.
3. Read `mod/AGENTS.md` before touching Lua. Consult `scripts/AGENTS.md` for installation or game-server lifecycle work and `src/AGENTS.md` for the MCP bridge.

This is a private repository for controlling a real Don't Starve Together **Steam client** through MCP. The first milestone worked on macOS and Windows: join a dedicated server, choose Wilson, collect a wild carrot, natural loose twigs, and grass, then move and stop. Windows live evidence is in `validation.windows.json`; the operator reported smooth MCP walking with Lag Compensation OFF. A controlled same-route manual/MCP comparison remains outstanding.

## Operator intent and boundaries

- Autonomous iterative development and full computer use are authorized for the
  AI-plays-DST project: inspect and edit the implementation, run checks, install
  the owned mod, operate Steam/DST and ordinary setup dialogs, restart the local
  bridge/client/server, create separate experiment worlds, and test normal
  gameplay toward the operator's stated goals. Carry each working layer through
  live verification without asking again for routine implementation or lifecycle
  steps. Use the available computer-use tools for native UI interaction.
- Preserve normal gameplay. Use native client actions and server validation. Do not teleport, grant inventory, spawn resources, kill/reset a survivor, or reveal authoritative hidden world state to make an acceptance test pass.
- The operator prefers **lag compensation OFF** for manual play. Do not change that setting automatically or present enabling it as the permanent fix. Manual Mac play also exhibited walking interspersed with position jumps; enabling prediction removed the visible symptom. Root cause is unproven.
- Keep torches in inventory during day and dusk; equipping them burns fuel.
  Prefer crafting a ready pickaxe first, or keeping an owned tool equipped while
  making reserve torches. Urgent night light takes priority. Toss a torch only
  for ready work that needs free hands, and recover a nearby thrown torch before
  leaving the finished workspace. Do not toss lights along a travel route.
- Implement behavior changes that advance the operator's explicitly requested
  gameplay strategy. Ask only for materially new product decisions outside that
  scope or actions that require user interaction/approval; ordinary fixes and
  implementation choices do not require another confirmation.
- Automatic startup, continuous survival management, and milestone progression
  are authorized. Arm the opening objective before joining; preserve explicit
  stop/manual takeover and disarm after unexpected disconnects or world changes.
- Ordinary overworld mobs are gameplay encounters, not blanket reasons to abort.
  Detour or clear a blocking/attacking mob and resume the useful objective. Hunt
  for needed resources, including big meat from tallbirds or beefalo; nearby
  butterflies are useful opportunities. Do not attack unrelated mobs for its
  own sake. Natural death/ghost outcomes during combat learning are accepted and
  must be recorded honestly, without resetting saves to erase failed trials.
- Repeatable combat trials may use observed natural mobs, ordinary equipment and
  terrain. A spawned arena, granted loadout, or save rollback is not implied by
  the request to consider combat practice. Mac stutter investigation is now
  deprioritized; keep Lag Compensation OFF and focus on gameplay progress.
- Ping the operator when Steam login/Steam Guard, Klei agreements, OS installation permissions, or similar user interaction is required. Complete independent work while waiting.
- One Steam account/client is the supported scope. This is not a headless-player or server-spawned-companion implementation.
- Preserve existing personal and historical experiment saves. New isolated
  experiment worlds are authorized; deleting, replacing, or rolling back an
  existing survivor to manufacture a successful test is not.
- Private repository access is authorized. Keep the repository private and keep credentials, raw account logs, personal saves, and licensed game source out of commits and remote artifacts.

## Engineering rules

- Choose the simplest implementation that completely meets the current requirement. Keep concerns modular; avoid speculative configuration, abstractions, and indirection.
- Grow from working end-to-end behavior. Preserve a runnable product at each step.
- Do not preserve obsolete interfaces with compatibility layers or fallbacks. Remove obsolete paths; do not add migrations for this prototype.
- Prefer maintained libraries and existing dependencies for common functionality. Check documentation and types before assuming a library lacks a capability.
- Fail fast with understandable errors. Do not swallow exceptions or turn a broken prerequisite into apparent success.
- Deployment is the feature gate. Do not add feature flags or disabled-but-visible behavior without a request.
- If an existing checkout is dirty with the operator's active work, inspect it and ask **“Commit first or continue in place?”** Do not automatically create a worktree; use one only if explicitly chosen.
- Do not revert other agents' edits. Assign separate file ownership when delegating.

## Repository map

- `mod/`: client-only Lua adapter. Polls localhost and uses DST's native lobby, replicas, action picker, locomotor, and RPCs.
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

Before pushing, inspect the staged file list and diff for credentials, `.local`, raw logs, personal saves, hardcoded host paths, and copied Klei source. A private repository is not a place to store the server token.
