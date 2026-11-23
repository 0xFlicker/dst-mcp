# Combat trials

## Preparing for a ruins expedition

Run the sanity-shadow and clockwork encounters in the owned surface arena with
Wilson, an axe, a log suit, normal damage and Lag Compensation OFF. Test each
species alone before judging its behavior in groups. The mixed shadow pair is
one crawling horror and one terrorbeak. The mixed trio adds a second horror.
The mixed clockwork pair is a bishop and a knight. The trio adds a rook.
Three-clockwork fixtures give Wilson one spare ordinary axe in inventory alongside
his equipped axe and single log suit. Each 900-health clockwork needs 34 normal
27.2-damage hits. An axe lasts 100 hits and the trio needs 102. Wilson must equip
the spare through the client. The evaluator records its starting uses, first
equip time and confirmed hits. Compare trio clear streaks within the same loadout.
Singles and pairs use the original single-axe loadout.
Each species also has a same-species pair and trio fixture.

* **Shadows.** Zero sanity is a setup action. Sanity gain from kills continues.
  Try one axe hit when an approaching shadow first comes into reach. Use axe
  durability to confirm the hit, then dodge the incoming strike and counter
  after the miss. If another shadow is about to connect first, take the dodge.
  After a teleport, reacquire the closest reachable, targetable shadow. Count
  kills from observed deaths and record any that stop fighting as sanity rises.
* **Bishops.** Focus the bishop first. During the windup, the ground marker
  tracks Wilson before it locks in place. Choose a route that clears the
  marker by the instant the blast appears. Circle behind the bishop when
  that route clears in time. Once the blast is fixed, resume swinging as
  soon as Wilson and his approach path are outside it.
* **Knights.** Walk well inside striking range. Aim for two hits before a
  dodge. Use the harmless hostility display to keep swinging, and close the
  gap again when the knight backs away.
* **Rooks.** In an expedition, give a rook room while Wilson is fighting
  another enemy. If they both engage, back off until they separate. For a
  lone rook trial, stand beside it and hold attack in armor. Record who dealt
  each hit, Wilson's health loss, armor wear, and any collateral.

In an expedition, keep rook charge lanes away from a pseudoscience station.
Prepare food on the surface and use visible bulbs and food to replenish
underground. The next navigation objective ends on a current sighting of a
rooted lichen plant. Seek mud, use a chained werepig's pillars as a landmark,
and test both directions along the boundary between a concentration of light
flowers and a concentration of stalagmites. These are clues from the player’s
observations. A clue alone cannot complete the objective. The earlier
near-stairs bulb outing keeps its short round-trip behavior.

The November 15 iteration uses a separate Mac experiment world, Wilson, an axe,
and a log suit with Lag Compensation OFF. Controlled setup may grant that
loadout and spawn the specified creatures. The fight itself uses ordinary
client actions, damage, movement, and equipment wear. The next spider layer
includes native attack chaining and post-impact movement cancellation where
useful. The two-beefalo trials below exercise the later herd-splitting layer.

For spider warriors, staying close can elicit the shorter melee lunge instead
of the leap; an angled dodge can also leave the committed jump path. Both need
precise spacing and timing. The operator considers an occasional warrior hit
nominal: preserve useful attack openings and encounter ownership instead of
abandoning the fight or endlessly retreating to avoid every hit.
The operator reported that the 0.5.9 warrior hits were unexpected lunges and
acceptable. Preserve aggression rather than tightening defense from those
outcomes alone. The new targets are immediate next-spider handoff and sustained
warrior pressure, with at least six registered hits when the window permits.
Holding attack, canceling recovery, and confirming a registered weapon use
are separate observations; record the behavior actually exercised.

## Acceptance

| Scenario | Required repeated result |
| --- | --- |
| One spider | Five consecutive wins, at most one received hit per fight |
| Three ordinary spiders | Three consecutive wins, at most two received hits per fight |
| Two spiders and one warrior | Three consecutive wins, at most two received hits per fight |
| Tallbird with its nest and egg | Five consecutive wins, at most one received hit per fight |
| One beefalo | Five consecutive wins, at most one received hit per fight |
| Two beefalo, daylight | Both initially pursue, Wilson splits them and kills both, at most two hits received |
| Two beefalo, dusk into night | Same requirements, with shared pursuit at dusk and the first return strike at night |

Vary approach bearings and distance. For tallbird and beefalo, first establish
three clean bait-and-evade cycles, then run the kill series. Tallbird coverage
must include approaching a neutral bird through its hostility warmup and an
already engaged opener. No healing or broken armor is allowed in a passing
attempt. A swing animation is not a confirmed hit; a completed command is not
by itself a scored victory.

Keep every attempt, including deaths, timeouts, manual interventions, setup
failures, and interrupted runs. A changed controller starts a new acceptance
series. Count consecutive results on the same build instead of selecting wins
from different tuning iterations. The time budget from the controlled approach
is 180 seconds for a single encounter and 300 seconds for a two-beefalo round,
which includes finding the second animal.

### Two-beefalo setup and scoring

Use `npm run combat:trial -- run --storage <owned-trial-directory> --scenario beefalo_pair --attempts 3`.
Use `beefalo_pair_dusk` to repeat across nightfall. The fixture places two
ordinary beefalo in the same herd. In the dusk variant it sets the clock once,
nine seconds before night, and supplies a campfire, a torch and materials for
one replacement. Wilson uses his axe and log suit. The clock and both animals
then run under normal game rules.

The client tracks which animal is still targeting Wilson. When the other
visibly drops pursuit, Wilson can turn back and bait the remaining beefalo.
Its missed attack renews its six-second chase timer and lets its herdmate
move farther away. Wilson can land the next axe hit once the animals are
outside the 30-unit social aggro radius. An observed recovery opens an
immediate counter. Otherwise he baits one attack and counters. After the first kill,
the arena runner can follow Wilson’s own path back to the remaining animal.
The server independently records pursuit, hit phases, damage and kill credit.
An extra hit on the herd while both are still pursuing fails the round.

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

For a newly initiated tallbird or single-beefalo engagement, make one opening
hit and dodge the response before starting the regular hit-and-dodge cycle.
The opening is distinct from later two-hit tallbird and longer beefalo recovery
windows. Warrior recovery can permit repeated swings, up to six when the
observed window allows; a fresh enemy commitment takes priority over that cap.

The requested two-swing retry now has repeated live evidence on a freshly
restarted, focused client. Smooth gameplay during a failed earlier iteration
also showed that stutter alone did not explain the combat bugs. Continue to
record nest distance alongside attack timing; damage acceptance and a stable
path around the nest are separate observations.

The resumed trials confirmed a smooth-client geometry failure in 0.5.6, followed
by actual two-hit kills in 0.5.7/0.5.8 that still took excessive damage. Ground
scratching was incorrectly treated as a new hostility opener. In 0.5.9 that
cue applies only while the encounter is opening; regular recovery windows keep
their two-swing limit and timing. Close retreats are radial and normal turns
are limited to 45 degrees. A safer off-axis fallback is explicitly traced if
ordinary outward routes are blocked. Outward nest drift remains a limitation;
do not infer sustained circling from the presence of a nest preference.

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

Adapter **0.7.9** passed consecutive 90-degree and 180-degree dusk
two-beefalo trials on Mac with Lag Compensation OFF. Both animals initially
targeted Wilson. After one dropped pursuit he turned back at night, baited
the other, and swung 2.10 and 1.77 seconds after safe separation. The server
credited him with both kills in each round. He took one hit per round.
The same build passed daylight trials at 0 and 90 degrees without taking
damage. Wilson swung 0.27 and 0.07 seconds after separation respectively,
using the open recovery window both times. He landed zero strikes on a
pursuing pair across all four rounds. [Mac herd trial results](../validation.herd.mac.json)

Adapter **0.5.11** passed three ordinary-spider group fights with zero hits and
three mixed spider/warrior fights with one hit each. Complete traces confirm
first-strike initiative: the first spider died before any enemy attack committed
in all three ordinary trials, and a pending first attack survived a primary
windup. Eligible handoffs took 0.17–0.20 seconds. Final mixed traces verified
warrior windows of eight and six registered axe uses. One other mixed trace
used the conservative ambiguous-receipt fallback; observed swings there are not
individual registered-hit claims. A pending follow-up was canceled before a
safe dodge with no late weapon use; an animation-speed improvement is unmeasured.
The operator approved the aggressive behavior despite the nominal hits.
All 256 tests pass with zero skips. Runtime is stopped and the prepared trial
baseline is restored and hash-verified.

Adapters 0.5.1 and 0.5.4 each passed five consecutive single-spider trials with
zero hits. Adapter 0.5.5 passed three consecutive three-spider trials with zero
hits. Adapter **0.5.9** passed three mixed spider/warrior encounters (0, 1, 1
hits) and five neutral tallbirds (0, 0, 1, 0, 1 hits), plus an already-engaged
tallbird with zero hits. Repeated two-hit tallbird cycles and four-hit warrior
combos were observed. Long warrior leap avoidance remains unverified by these
traces. Single beefalo also passed five consecutive encounters (0, 1, 0, 0, 0
hits) on the same 0.5.9 build, with the one-hit opener and five-hit recovery
combos observed. The client, server and bridge are stopped; terminal saves are
archived and the prepared baseline is hash-verified.
All wins, failures and interruptions remain in
[sanitized evidence](../validation.combat.mac.json). All 256 tests pass,
including both installed-game Lua harnesses.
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
The default stops the series after the first failed attempt. For ruins training,
choose `crawlinghorror`, `terrorbeak`, `knight`, `bishop` or `rook` for a solo
round. Append `_pair` or `_trio` for multiples of one species. Use
`shadow_pair`, `shadow_trio`, `clockwork_pair` or `clockwork_trio` for the
mixed groups described above.
Manual takeover, replacement control, world/session loss, or shutdown stops
the batch before live reset, even with `--continue-after-failure`. Unavailable
server evaluation produces unknown metrics, never synthetic zero-hit results.

Freeze runtime source during each attempt. Restart the bridge after JavaScript
changes. Bump the native adapter version and restart DST after Lua changes;
the runner compares the loaded version, but cannot hash Lua already loaded in
the game. Hashes bind the source files and bridge startup to the evidence;
explicit native restart discipline remains part of live verification.

For these Mac comparisons, restart DST between individual encounters and
keep the game focused. Record the viewer's smoothness observation when
available. The adapter's scheduler timing cannot measure rendered frames.
Compare the same spawn variant and equipment. New arena receipts include
Wilson's server-confirmed axe hits and resolved damage per target. DPS uses
the time from fixture spawn to the terminal combat event and includes
killing-blow overkill. The private trial log stores each distinct observed
game update once and refers to it from subsequent polls.
