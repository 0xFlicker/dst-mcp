# Client mod instructions

These instructions supplement the repository's root `AGENTS.md`.

## Scope and authority

- Keep this a client-only mod controlling a real authenticated Steam client. The local dedicated server remains authoritative; the initial milestone needs no server mod.
- The operator authorizes iterative expansion of native actions, observations,
  and local survival behavior toward the stated gameplay goals. Add narrow
  typed verbs and verify their real outcomes; routine implementation within
  that scope does not require another approval.
- The client actor uses normal gameplay actions and client-visible state. The
  operator permits scripted equipment/mob setup and checkpoint resets in the
  separate combat trial harness. Do not expose server setup/evaluator state to
  the actor or bypass character ownership. Combat decisions remain client-side.
- Keep **Lag Compensation OFF** for the authorized Mac tests; checking and
  setting it OFF through the normal UI is authorized. Do not enable prediction
  as a movement fix or change unrelated client mods/settings without a reason
  within the operator's requested scope.

## Lua environment and transport

- DST's mod environment is not Lua's full global environment. The first live version crashed because unqualified `pcall` was nil; `error` and `tonumber` are also absent from `CreateEnvironment`. Bind standard functions from `GLOBAL`, as `modmain.lua` does. Avoid adding a permissive global fallback.
- Use `GLOBAL.json.encode_compliant` for outgoing HTTP. DST's ordinary `json.encode` uses game-specific escapes that can break standard JSON parsers, including apostrophes in names or errors.
- An empty table is encoded as `[]` by the currently installed game's compliant encoder. Keep the sandbox regression checking that `results` is an array and that a real JavaScript `JSON.parse` accepts names containing apostrophes, quotes, newlines, and Unicode.
- The mod initiates HTTP POST requests to `127.0.0.1:8766/exchange` through `TheSim:QueryServer`. Do not add LuaSocket, an in-game HTTP listener, or unsafe filesystem flags for this connection.
- Preserve sequence acknowledgments, result retention until acknowledgment, command-ID duplicate suppression, and a fresh session after simulation resets. Duplicate bridge responses must not restart locomotion.
- Report errors through `[DST MCP]` logs and observation state. An observation error must not silently stop the heartbeat.

## Lifecycle and actions

- Start polling from `AddGamePostInit` using `TheGlobalInstance:DoStaticPeriodicTask`. A player does not exist at the frontend, and simulation-clock tasks can pause. The 250 ms interval samples state; it must not become a movement or rendering clock.
- Joining uses the normal authenticated connection path. A `connection_started` result is provisional; the bridge waits for `character_select` or `in_game` to confirm joining across a session reset.
- Select Wilson through the active native lobby callback after checking ownership. That callback preserves the game's ordinary spawn/skin/skill flow.
- Read replicated player state and nearby valid targets. Use `PlayerActionPicker`, `BufferedAction`, and the native controller/RPC pathways for movement and harvesting. Preserve both prediction and nonprediction branches, preview callbacks, force flags, and click release behavior.
- `DoAction` alone does not send a complete remote action. The current adapter follows `PlayerController:OnLeftClick`, `DoAction`, and `OnLeftUp`; recheck these against the installed game's `scripts.zip` before changing it.
- Keep destinations within the native 64-unit click limit and harvesting within the observed 35-unit radius. Confirm harvesting through inventory changes, not command dispatch. A new action may need to wait for `observation.player.busy` to clear after the previous inventory update.

## Evidence and iteration

- macOS Steam build 26474873 / game build 762172 passed real MCP joining, Wilson selection, carrot picking, loose-twig pickup, grass picking, walking, and stopping. Sapling picking uses a supported source path but was not exercised in that run. This is not evidence of Windows runtime success.
- The operator observed walking interspersed with position jumps. Manual macOS walking also showed jumps with Lag Compensation OFF; enabling it removed the observed jumps in that diagnostic. The exact cause is unproven, and OFF remains the operator's preference. Do not describe the 4 Hz observation trace as evidence of rendered smoothness.
- For movement investigation, compare one manual click with one MCP move over the same open route, with identical focus/settings and no simultaneous input. Distinguish rendering stalls and server corrections from command retries before changing the adapter.
- Run `npm test` from the repository root. The restricted Lua test reads the installed game's JSON module in memory via a Node ZIP library and uses the shared `DST_GAME_DIR` path resolver. It does not distribute Klei's source or require Python.
- The Lua harness catches startup/serialization regressions; it does not replace a live Steam client/server test. Restart the client after mod edits so frontend hooks reload. Follow the root setup instructions and installer for the current OS.
- Inspect installed game scripts without committing or copying licensed game source into the repository. Keep Steam/Klei credentials and cluster tokens out of source, tests, and logs. Use full computer control for ordinary installation, mod enablement, and menu steps; ask the operator only when authentication, agreements, OS permissions, or another unavoidable interaction requires them.
