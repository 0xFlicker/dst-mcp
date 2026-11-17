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
- Start only the isolated surface shard, bound to loopback. Use the native executable's required working directory. No caves or server mod are needed for this milestone.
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
