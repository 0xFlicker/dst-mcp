# Working on dst-rust-sim

Read [README.md](README.md), [the unified handoff](../../docs/HANDOFF.md), [findings](docs/FINDINGS.md), [design](docs/ARCHITECTURE.md) and [validation plan](docs/VALIDATION.md) before starting. Follow the operator's current request. This bootstrap is documentation only. The proposed experiments do not authorize game changes or a runtime build on their own.

## Repository discipline

- Co-located under `dst-mcp/sim/dst-rust-sim/` as a self-contained Cargo workspace on `main`. Inspect status first and preserve operator edits. Work directly unless the operator requests delegation.
- Keep `dst-mcp`'s legacy combat simulators (`sim/dst-ag-sim`, `sim/dst-combat-sim`), `mod/`, and live client lifecycles isolated unless the operator explicitly requests changes across them.
- Restrict changes to the requested phase. Avoid premature Cargo scaffolding, speculative interfaces and new dependencies. When implementation begins, prefer a small reproducible experiment with a reference observation and a falsifiable prediction.
- Review the staged file list and diff, run checks appropriate to the change, and report skipped or unavailable validation. Keep commits local unless sharing is requested.

## Data boundaries

- Keep the repository safe to publish. Never commit or upload Klei source, archives, extracted scripts, assets, executables, generated worlds, private paths, accounts, tokens, personal saves, raw logs, telemetry or video. Use `.local/` for private working data and inspect staged content even when ignore rules exist.
- Inspect the operator's installed files in place and read archives in memory. Document interface behavior and measurements in original prose. Do not transcribe game source or ship an asset catalog. Review applicable terms before running original scripts in a replacement host or distributing one. No license decision is implied here.
- Keep evaluator state separate from agent observations. Full world snapshots, hidden entities, internal timers and future events are evaluator-only. An actor gets only information available through the intended game client.
- For future authorized measurements use isolated owned worlds. Protect unrelated saves. Keep Lag Compensation OFF for live comparisons. Preserve deaths, retries, seed identities and intervention history privately. Stop test servers safely after work.

## Evidence discipline

- Distinguish local Lua observations, binary metadata interpretations, live measurements, sibling simulator assumptions and proposals. Record the build and relevant revision for each result.
- Never silently fake a gameplay-affecting API. Fail with the missing call and scenario. Treat a cosmetic stub as provisional until its return values, chaining and event effects have been checked.
- Compare event order and first divergence before tuning end results. Keep native timing, Lua state time, animation frames and client sampling distinct. A client frame count alone cannot establish server timing.
- Keep the root `docs/HANDOFF.md` current with decisions, open questions, next experiments and verification status. Make the next session reproducible without relying on chat history.
