# Local survival controller

The MCP agent chooses the objective, talks to the player, and handles decisions
that need judgment. The local Node controller handles recipe dependencies,
resource selection, tool changes, and food/light checks. The client mod executes
bounded native actions and reports replicated outcomes. The ordinary DST server
remains authoritative.

## Using the tools

Start with `dst_observe`, then preview a goal with `dst_plan`:

```json
{"goal":{"type":"science_and_backpack"}}
```

Delegate it with `dst_task_start`:

```json
{"goal":{"type":"science_and_backpack"},"timeout_seconds":900}
```

Poll `dst_task_status` using the returned `id` and `wait_ms: 30000`. Progress
includes the current reason, next action, recent action evidence, and remaining
time budget. A task that cannot proceed fails with a reason; it does not report
the objective complete. `dst_stop` cancels the task and releases native controls.
Then use individual actions or start a new goal.

Other goals:

```json
{"goal":{"type":"gather","product":"cutgrass","count":12}}
{"goal":{"type":"craft","recipe":"shovel"}}
{"goal":{"type":"craft","recipe":"armorwood"}}
{"goal":{"type":"survive"},"timeout_seconds":900}
{"goal":{"type":"travel","waypoints":[{"x":12,"z":0},{"x":20,"z":8}]},"timeout_seconds":300}
```

Gather counts are desired inventory totals, including equipment and backpack
contents. `survive` defaults to the next dawn. `researchlab` is DST's science
machine recipe; `armorwood` is the log suit. Recipe ingredients and technology
availability come from the running client's recipe/builder APIs.

Use `travel` for routes that should retain food, light, threat, and damage checks.
Supply up to sixteen short waypoints on previously observed terrain; each next
waypoint must be within the native 64-unit movement limit. The controller prepares
light before departure, can interrupt a walk to eat/equip light, and advances only
after arrival. A blocked waypoint fails the route rather than being skipped.
Coordinates above are examples, not a route for the saved world.

For direct control use `dst_harvest`, `dst_work`, `dst_craft`, `dst_equip`,
`dst_eat`, `dst_attack`, and `dst_move_to`. Each returns an action ID;
`dst_action_status` reports the result. Work leaves drops to be collected by
harvest. Combat is an explicit bounded request against a visible spider. The
survival planner does not initiate fights.

Raw `dst_move_to` has no survival controller. Do not chain raw moves across dusk
and assume a completed or cancelled survival task still protects the player. In
the live test, one delegated night succeeded, but later manual navigation outside
that task ended without light and Wilson died. Guarded travel is covered by
regression tests but has not yet been live-validated.

## Division of intelligence

| Responsibility | Location | Reason |
| --- | --- | --- |
| Movement, native action picker, replica reads, action verification | Client mod | Uses the same controls and information available to the real player. |
| Recipe prerequisites, resource selection, retries, task memory | Local Node code | Deterministic, inexpensive to run every observation, and testable without a model call. |
| Food, light and danger checks | Local controller plus native action guards | Must react while the MCP agent is composing a response. |
| Choosing a base, taking a combat risk, negotiating manual control, narration | MCP agent | Depends on player intent and broader context. |
| Aim, combat timing, visual hazard recognition (future) | Optional local learned policy | Useful only where fixed logic and native client signals are inadequate. |

Current exploration selects short routes on revealed, client-visible ground.
It has a bounded search budget and does not query server map topology, hidden
resources, or authoritative enemy state. Tool execution keeps normal server
validation; there is no arbitrary Lua evaluation endpoint.

A task owns the single command slot. Manual actions require stopping it first.
Repeated command delivery cannot restart an action. Tasks terminate on session
replacement, missing telemetry, time/action budget exhaustion, or an unrecoverable
blocker. Native stop delivery is retained for a reconnect in the same session.
Stopping a task does **not** pause DST or stop the dedicated server. Save and
shut down the isolated server when leaving a survivor unattended.
Task completion and failure also end food/light management. Check the actual
lifecycle before another command; ghost replica health is not evidence of a
living survivor. Do not reset or replace a dead survivor to manufacture a passing
acceptance result.

## Next layers to evaluate

1. Record sanitized task transitions and outcome evidence from real gameplay.
   Expand regression scenarios from actual failures before adding policy complexity.
2. Add a session-local spatial memory of previously observed resources, bases,
   obstacles, and danger. Separate last-seen information from current visibility.
   Use native pathfinding for short segments and an explored-area graph for longer
   routes. Require arrival and resource evidence at each step.
3. Improve combat as a separate controller: equipped weapon/armor checks, target
   attack-state observation, spacing, retreat, and loot collection. Evaluate death,
   damage taken, and kill evidence independently. Keep risky hunts explicit.
4. Add optional image perception for things client replicas do not convey well.
   Associate visual detections with observed entities; treat uncertain detections
   as uncertain. Do not replace reliable recipe or inventory APIs with vision.
5. Only then evaluate local imitation learning or reinforcement learning for
   bounded skills such as dodging and kiting. Collect consented gameplay examples,
   compare a learned policy with deterministic baselines, and keep action limits,
   interruption, and outcome checks outside the learned policy.

This separation permits new controllers without making the conversational agent
issue every movement or swing, and without giving a learned model unrestricted
game or machine access.

## Live acceptance

The operator chose to leave the existing world stopped with Wilson saved as a
ghost. This procedure is for a future gameplay session authorized by the operator;
it is not permission to restart or recover that world. See `docs/HANDOFF.md` for
the current state. Do not reset or replace the survivor.

When further gameplay is authorized, keep Lag Compensation OFF. Reinstall the
mod, restart DST, and use the real MCP SDK client. Record game/mod versions and
initial state; a ghost must recover through normal gameplay before these living
survivor checks can run.

Verify natural grass/twig/flint collection; axe and pickaxe crafting/equipping;
tree chopping and boulder mining; inventory gains from resulting drops; safe-food
consumption with hunger change; torch crafting/equipping and survival through a
real night; science-machine placement; nearby backpack crafting and equipment.
Exercise `dst_stop` during delegated work and check that it does not resume.
Bonus shovel/log-suit and a spider kill each require their own outcome evidence.

Record unit tests, installed-game Lua harness results, and live outcomes
separately. A mocked builder or MCP request is not proof that a live science
machine was placed. Save/shut down and verify clean server exit after testing.
