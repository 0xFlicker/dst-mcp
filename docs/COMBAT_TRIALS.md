# Combat trials

The November 15 iteration uses a separate Mac experiment world, Wilson, an axe,
and a log suit with Lag Compensation OFF. Controlled setup may grant that
loadout and spawn the specified creatures. The fight itself uses ordinary
client actions, damage, movement, and equipment wear. Animation cancelling and
beefalo herd combat are outside this layer.

For spider warriors, staying close can elicit the shorter melee lunge instead
of the leap; an angled dodge can also leave the committed jump path. Both need
precise spacing and timing. The operator considers an occasional warrior hit
nominal: preserve useful attack openings and encounter ownership instead of
abandoning the fight or endlessly retreating to avoid every hit.

## Acceptance

| Scenario | Required repeated result |
| --- | --- |
| One spider | Five consecutive wins, at most one received hit per fight |
| Three ordinary spiders | Three consecutive wins, at most two received hits per fight |
| Two spiders and one warrior | Three consecutive wins, at most two received hits per fight |
| Tallbird with its nest and egg | Five consecutive wins, at most one received hit per fight |
| One beefalo | Five consecutive wins, at most one received hit per fight |

Vary approach bearings and distance. For tallbird and beefalo, first establish
three clean bait-and-evade cycles, then run the kill series. Tallbird coverage
must include approaching a neutral bird through its hostility warmup and an
already engaged opener. No healing or broken armor is allowed in a passing
attempt. A swing animation is not a confirmed hit; a completed command is not
by itself a scored victory.

Keep every attempt, including deaths, timeouts, manual interventions, setup
failures, and interrupted runs. A changed controller starts a new acceptance
series. Count consecutive results on the same build instead of selecting wins
from different tuning iterations. Each fight has a 180-second budget beginning
with controlled approach; a failed budget must not leave Wilson idle beside an
active attacker.

Single-spider behavior has passed repeated zero-hit series. Skip routine live
repeats while tuning other scenarios; repeat it after a major combat refactor.
Restart the Mac client between scenario batches. The operator observed smooth
early matches and stutter partway through a tallbird fight after tabbing away;
this is an observation about focus/session history, not an established cause.
The later operator report is more specific: Cmd-Tab away immediately starts
stutter that persists until client restart. Keep scored sessions freshly
launched and focused, and retain that confound on affected earlier trials.

Use tallbird hostility warmup as an attack opening, then dodge its committed
strike. Favor movement around the witnessed nest/engagement area so repeated
dodges do not drag the bird out of its territory. In spider groups, attack the
nearest approaching ordinary spider while it can be stunlocked, then evade
when another participant threatens a hit. Do not wait for the entire group to
attack before beginning useful offense.

Next tallbird calibration should retry two axe swings per recovery window in a
freshly restarted, continuously focused client. The operator suspects stutter
may explain earlier failures; test that hypothesis without discarding prior
outcomes. Actual circling remains unimplemented in observed behavior: the
operator saw none, and the fight again reached the nest's pursuit limit.
Verify the bait-and-dodge path and nest distance alongside attack timing.

## Control and evidence

Combat timing belongs to the client update loop. Approach, bait, committed
enemy attack, dodge, recovery, and re-engagement use visible animation and
replicated state. The HTTP bridge supplies intent and receives evidence; its
polling interval is not a combat clock. A rejected attack or interrupted walk
is a local recovery event, not a reason to blacklist a live opponent.

The trial evaluator independently records received hits and creature deaths on
the server. Its health, cooldown, stategraph, fixture coordinates, and other
authoritative data must never enter the actor's decisions. Actor targets are
reacquired from current client observations after every reset.

Raw logs, traces, manifests, checkpoints, and tokens remain in ignored `.local/`
storage. Record attempt evidence before resetting the trial checkpoint. The
Mac engine writes saves even after `c_shutdown(false)`, so a prepared trial
baseline must be copied and verified independently. After confirmed process
exit, archive the terminal trial saves, then restore only that manifested
trial's save subtrees from its immutable baseline. Ordinary progression shutdown
still saves. Progression rollback is a separate typed operation and requires
retaining failure evidence and archiving the affected owned saves first.

## Status

Implementation and live calibration are in progress. Adapters 0.5.1 and 0.5.4
each completed five consecutive single-spider trials with zero hits and intact
armor. Adapter 0.5.5 passed three consecutive three-spider trials with zero hits.
Tallbird, single-beefalo and mixed spider/warrior acceptance remain incomplete;
all wins, failures and interruptions are retained in
[sanitized evidence](../validation.combat.mac.json). Adapter 0.5.5 adds aggressive
spider stunlock, tallbird taunt openings and a nest-aware dodge preference;
the latter did not produce actual circling in the observed trial.
A mixed group also produced one zero-hit win, but repeated acceptance
remains pending. The tallbird was killed with two received hits; a beefalo
approach stalled before attacking. All 256 tests pass, including both
installed-game Lua harnesses. Testing was stopped at the operator's request;
the client, server and bridge are closed and the trial baseline is verified.
Unit tests and controlled combat results do not establish day-8 survival or
successful advanced crafting progression.

## Running a series

Install the mod with DST closed, start the MCP bridge, and open the authenticated
client at its main menu. Use separate trial storage; never point these commands
at an ordinary survivor's world.

```sh
npm run combat:trial -- create --token-from .local/mac-iteration-02 --run-id mac-combat-01
npm run combat:trial -- run --storage .local/combat-trials/mac-combat-01 --scenario spiders --attempts 3
```

`create` copies the token locally from the specified existing development
storage without printing it. Run it once per new trial world. The runner starts
its own loopback server, joins through MCP, prepares the checkpoint, executes
the series, records results, and restores the prepared baseline after shutdown.
The default stops the series after the first failed attempt. Scenarios are
`spider`, `spiders`, `spider_warrior`, `tallbird`, `tallbird_engaged`, and `beefalo`.
Manual takeover, replacement control, world/session loss, or shutdown stops
the batch before live reset, even with `--continue-after-failure`. Unavailable
server evaluation produces unknown metrics, never synthetic zero-hit results.

Freeze runtime source during each attempt. Restart the bridge after JavaScript
changes. Bump the native adapter version and restart DST after Lua changes;
the runner compares the loaded version, but cannot hash Lua already loaded in
the game. Hashes bind the source files and bridge startup to the evidence;
explicit native restart discipline remains part of live verification.
