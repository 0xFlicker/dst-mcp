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
- Graceful stop must invoke `c_shutdown(true)` so both player and world are saved. Verify exit/save outcomes; do not describe a force-killed process as a clean save.
- Never claim Windows live support is validated solely because platform-path and installer fixture tests pass on macOS.

Use disposable fixture directories for script tests. Do not run installer tests against the operator's real Steam installation.
