# Installation and server lifecycle

Read the root `AGENTS.md` and `docs/HANDOFF.md` first.

- `DST_GAME_DIR` names the Steam game installation directory. Support macOS and Windows layouts explicitly; fail clearly on invalid paths. Nondefault Steam libraries use this override.
- Runtime defaults belong inside ignored repository `.local/`; do not recreate the original Codex workspace path on another machine.
- Setup must never overwrite an existing token, cluster configuration, or saved game. Templates contain no credentials.
- The Klei token is `cluster_token.txt` at the cluster root, not under `Master`. Check presence without printing its contents. Do not pass it on the process command line or expose it in logs.
- Modify only `mods/dst_mcp` and the owned marked block in `modsettings.lua`. Preserve all other mods, settings, and game files. Reject unsafe destination types rather than following arbitrary directory links.
- macOS development uses source file links inside a normal mod directory. Windows uses copies to avoid requiring symlink privileges. Rerun the Windows installer after edits.
- Routine installation, mod enablement, and client/server restarts are authorized,
  including full computer use through the normal native UI or Terminal. Do not
  add blanket warning suppression or weaken OS security. If App Management
  blocks the narrow installer, use the normal authorized installation path;
  request operator help only when a permission or authentication step actually
  requires them. The original Mac required operator-run Terminal installation.
- Surface worlds and combat trials use one loopback shard. For a new cave world,
  use a fresh ignored `DST_STORAGE_ROOT` and `npm run setup:game-server -- --caves`.
  Provision the owned token at the cluster root. `npm run start:game-server`
  reads this configuration and owns the native Master (10999) and Caves (11000)
  processes under one lease. Wait for the cluster-ready line before joining.
  Use the launcher's typed shutdown or SIGINT to save both shards and verify
  both emitted world snapshots. Read-only status/snapshots return both shard
  results. Single-shard checkpoint, rollback and combat operations require a
  surface-only world.
- Ordinary graceful stop invokes `c_shutdown(true)` so player and world are
  saved. The Mac engine also wrote saves after `c_shutdown(false)` in a live
  test; do not treat that flag as proof of no writes. Manifested combat trials
  preserve an immutable prepared save, archive terminal saves after process
  exit, and restore only their owned trial save subtrees. Verify outcomes;
  never describe a force-killed process as a clean save.
- The operator authorizes fixed typed trial setup/reset operations and
  agent-directed progression rollback. Scope commands to the launcher-owned
  world, archive affected progression saves and retain failure evidence before
  rollback, and verify the actual restored survivor. No arbitrary Lua MCP tool
  or public server-control endpoint is authorized.
- Never claim Windows live support is validated solely because platform-path and installer fixture tests pass on macOS.

Use disposable fixture directories for script tests. Do not run installer tests against the operator's real Steam installation.
