# DST MCP client mod

Run `npm run install:mod` from the repository root. The installer owns `mods/dst_mcp` and enables it through the managed settings entry. See the root [setup instructions](../README.md) and [handoff](../docs/HANDOFF.md). A server mod and Workshop publication are unnecessary. The original live validation used Steam build 26474873.

Start the local HTTP bridge at `http://127.0.0.1:8766/exchange`. The mod sends JSON POST exchanges every 250 ms, with only one outstanding request, and expects `{ack_seq, command}`. Terminal command results are retained until that sequence is acknowledged. Lua errors are printed with `[DST MCP]` and included in `observation.last_error`.

The bridge starts from `AddGamePostInit` using `TheGlobalInstance:DoStaticPeriodicTask`, so it works before a player exists and while gameplay is paused. A simulation reset creates a new session. Join results initially mean the connection was requested: the bridge must wait for a new session reporting `character_select` or `in_game` before declaring the join complete.

The initial scope is localhost joining, Wilson selection, walking to waypoints within 64 world units, and harvesting/picking up twigs, cut grass, and carrots. Character selection invokes the native lobby callback. Harvesting uses normal player action picking, movement prediction, and `RPC.LeftClick`; inventory changes confirm completion. No items are spawned and no game rules are changed.

On macOS, source files are linked: edit and restart the client. On Windows, files are copied: rerun `npm run install:mod` after editing, then restart. This reloads the frontend hooks. No hot-reload or remote Lua evaluation is exposed. Keep the game authenticated before issuing `join`. The bridge uses Klei's supported localhost exception and needs no unsafe I/O launch flag.
