# MCP bridge constraints

Read the root `AGENTS.md` and `docs/HANDOFF.md` first.

- `/mcp` is Streamable HTTP using the official SDK. `/exchange` is the separate JSON protocol used by the game mod. Do not confuse their clients or URLs.
- Keep both endpoints on `127.0.0.1:8766`. Preserve Host validation and rejection of browser Origin requests. Remote/public hosting is outside current scope.
- Game requests carry `session`, monotonic `seq`, `lifecycle`, `observation`, and repeated terminal `results`. Responses carry `ack_seq` and at most one `command`.
- The mod retains terminal results until acknowledged and deduplicates command IDs. Repeated HTTP delivery must not restart an action.
- One command may be active. `stop` cancels it. Report queued/running/connecting versus terminal states accurately.
- `join` is a lifecycle transition: `connection_started` alone is not success. It can cross a Lua session reset. Other commands must not survive replacement of their world session.
- Old sequence numbers must not overwrite fresh observations; retired sessions must not regain control.
- Observations are client-visible state. Their polling cadence is not the simulation or render tick rate. Do not try to fix visual movement by blindly increasing MCP polling.
- Never expose an arbitrary Lua/shell evaluation tool. Add narrow typed game verbs as requirements justify them.
- Redact passwords in traces and never read the Klei server token here. Trace files live under ignored `.local/bridge/`.
- Return tool failures with `isError`; preserve the distinction between delivery and gameplay completion.
- Stateless MCP GET/DELETE endpoints return 405, as expected by SDK clients that probe optional streams/session termination.

Test session transitions, timeouts, duplicate delivery, and actual MCP discovery/tool calls when changing the protocol.
