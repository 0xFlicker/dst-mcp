# Wilson’s Ancient Guardian expedition

**Mission complete when** the client sees the living Ancient Guardian, Wilson stops before the fight with his kit ready, and the owned Master and Caves servers both confirm a saved snapshot. A medallion marker is a bearing. Continue to a safe sighting distance to finish the mission.

**Latest result, December 20, 2026.** World 7 closed after the third retry. The restored day 9 Wilson reached the Guardian on day 9.74 at 150 health, 148 hunger and 36 sanity. Neither side attacked. Both shards saved pair 12. Rations, ham bat freshness and living logs fell short. See the [handoff](HANDOFF.md#four-attempts-on-world-7) for the separate saves and [opening order](../config/guardian-opening.json) for the verified day 1 setup. Leave this campaign stopped until the operator requests another run.

**Fastest supervised checkpoint arrival, day 6.51.** On the fourth rush-06 retry Wilson reached the connected brick approach with 135 health, 144 hunger and 107 sanity. After two travel orders, one maze search reached the Guardian in 105 seconds. Both shards saved pair 9. Wilson never attacked. The Guardian had begun a windup, so treat the save as dangerous. The day 7.43 rush-03 retry had no observed windup. See the [trial records](../NOTES.md) for the route, kit and interventions.

**Original World 11 arrival, day 19.** Wilson reached the living Guardian after rollback from pair 56. Both shards saved pair 58 at 43 health and zero hunger. See the original recording `DST-2026-11-26-11-48-46.mp4` in the local video archive.

See the [expedition journal](ANCIENT-GUARDIAN-JOURNAL.md) for the run history and the [TODO journal](ANCIENT-GUARDIAN-TODO.md) for local verification and the Sol ultrafast trial queue.

## 1. Arm the fresh run

- **Start recording before joining.** Use the isolated `DST` OBS profile and scene, which capture the game window and game audio only. Call `dst_record_status`, start the expedition recording with `dst_record_start`, and confirm `outputActive: true`. If OBS is closed, follow the [portable recorder startup instructions](../README.md#recording-gameplay-on-the-windows-pc).
- Launch the isolated, cave-enabled world with `npm run start:game-server -- --guardian-arrival` after starting the MCP bridge. The owned launcher arms the automatic stop and paired save. Record its storage root so shutdown and recovery target the right pair of shards. Arm the opening shopping list before joining, select Wilson on fresh character selection, and verify the surface HUD and inventory. Keep lag compensation off. Enable `dst_viewer_map` and `dst_viewer_camera`.
- Aim to reach the Guardian on a fresh world before day 11 without rollback. Check the day at cave entry, the lichen field, and first sight of a Ruins entrance. If a late approach also lacks food or healing, save the survivor and reassess the world before committing to the maze.
- Set these collection options on `dst_play_start` and retain them when rearming. **Big meat and pigskin have no stock ceiling.** Set mushroom digging explicitly because the default is picking. Add a `blue_cap` gather goal for the night outing so Wilson actually searches.

```json
{
  "standing_orders": { "log": 4, "meat": "unlimited", "pigskin": "unlimited", "livinglog": 3, "pumpkin": "unlimited", "carrot": 20 },
  "sources": { "pighead": true, "pighouse": true, "blue_mushroom": "dig" }
}
```

### Directing Wilson through encounters

Use `dst_mob_catalog` with a prefab substring, `offset` and `limit`. Continue with the returned `next_offset`. Catalog rows identify the routine and default or overridden disposition. Each visible instance has its own ID, effective disposition, reason and current attack affordance. An underground mole can be visible before it can be attacked.

Supply `mob_policy` to `dst_play_start` or `dst_task_start`. Ordinary mobs default to `ignore`. Wilson keeps a clear route past them and gives an intersecting strike room. `safe` asks for clearance, including around Dragonfly and the Guardian. Butterflies, moleworms (`mole`) and catcoons default to short `hostile` hunts. For other fights, set a prefab or observed target to `hostile`. A target rule takes priority over its prefab. To change the current policy, copy the current owner and session from `dst_observe` into `dst_set_mob_policy` as `owner_id` and `expected_session`, then send the whole replacement policy. An empty object restores defaults. Guardian arrival ends the expedition before combat.

For example, these additional start arguments prioritize reachable flint and allow an ordinary pig to pass. An explicit shopping list sets the milestones for that session. Include the rest of the expedition milestones when arming the run.

```json
{
  "shopping_list": [
    { "type": "gather", "product": "flint", "count": 4, "x": 12, "z": 2 },
    { "type": "gather", "product": "rocks", "count": 6, "x": 8, "z": 1 }
  ],
  "mob_policy": { "prefabs": { "pigman": "ignore", "dragonfly": "safe" } }
}
```

Preview those rows with `dst_plan` and a travel goal. `shopping_choice` shows the winner, estimated extra distance and score. For an eligible target within radius `x`, the score is `z / (1 + extra_distance / x)`. The estimate adds the walk via the source and subtracts the direct walk to the waypoint. Equal scores follow list order. Budget eight extra world units for elective work. Urgent light, food, prerequisites and carry capacity still govern dispatch.

During a short hunt, allow useful work to continue beside loose flint or rocks. When no bait is available, the planner can place one spare unit from a carried stack. Read the drop receipt for the ground ID and watch for a surfaced, attackable mole. Wilson can punch a surfaced mole with empty hands or strike while holding a lit lantern. Take the strike once it is targetable. A fleeing mole may show no hit reaction. Check the native kill receipt, the separate morsel pickup and inventory gain, and whether Wilson recovered the original bait. A consumed or missing piece yields no recovery credit. Live mole capture and Moggles are later work.

Read `local_control.passage` in a fresh `dst_observe`, or `passage` and `observation_age_ms` in task status. `waypoint` retains the route target, `maneuver` describes the current move, and `limiting` names the obstruction when known. Let a flank finish while `defense_owns_movement` is true. Once the current leg has a receipt and defense releases movement, send the next dry leg even if the knight still targets Wilson. Native pathfinding may initially take Wilson away from the waypoint. Use `dst_stop` for manual takeover.

With a fueled lantern in hand, `safe` and `ignore` permit a defensive strike on one targetable nightmare already in melee reach when Wilson is standing or its position obstructs the route. Watch for `lantern_strike` in passage state. Wilson keeps the lantern equipped and checks whether the same creature relocated. An attack animation or disappearance alone gives no kill credit. A group, a committed strike or a clear route can make movement the better option.

For ordinary melee, look for `hit_recovery_cancel` in the encounter trace. Wilson uses a fresh hit reaction on the selected target or a registered axe use to release the backswing. The trace records whether he took a short step in reach or held position and when the next attack is due. Native cooldown and mob-specific dodge windows still govern the follow-up. Compare hit intervals and damage on the same target in Steam before crediting a DPS gain.

Read a finished or interrupted `dst_follow_cave_edge` receipt for `from`, `landing` and `end_reason`. Start the next turn from that landing. `dst_map` with `route_detail: true` exposes recent edge landings and stalled bearings in the selected shard. Use walked connections to certify crossings. A visible far bank is a scouting lead.

DST finds the route to a clicked, revealed land destination within 64 units and validates each action. The client handles light and combat reactions. The supervising agent chooses destinations, compares inventory before and after work, and makes the go-or-return decisions below. When taking over from a managed task, issue `dst_stop`, confirm release of control, perform the native actions, and rearm the remaining goals. Do this in a lit, safe spot. After a short scout finishes or loses its route, check for an active owner and resume survival control immediately. At dusk, verify torch fuel and a replacement before taking over. Save and stop the servers before suspending supervision.

Use native actions for gameplay. If an action is missing, reach a safe stop and implement it before proceeding. Reserve computer use for launching DST and opening presents. While play is active, the adapter opens available presents during a clear stop by a Science Machine or Alchemy Engine and dismisses the reveal with Use Later.

The [handoff](HANDOFF.md#evidence-and-remaining-work) records the Windows checks at the final live revision, including the four installed-game Lua harnesses. The [trial queue](ANCIENT-GUARDIAN-TODO.md) records the Steam checks for passage, combat timing, provisioning and rendered performance.

### Observations for the next expedition

Collect these when they occur during useful travel. Keep Lag Compensation OFF and record encounter times against the expedition video.

| Watch for | Evidence to retain |
|---|---|
| Idle frog, lone Slurper or damaged knight | Record the original waypoint, movement inputs and actual landing. At a knight passage try the next dry leg when defense releases movement. If the adjacent shore stalls Wilson, record the changed bearing, footing and web contact. |
| Ruins hazards and clockworks | Record the witnessed fissure or Nightmare Light, cycle, Ruins variant and usable footing. For a bishop and knight together, check the landing against both strikes. If a rook joins, capture separation. |
| Catcoons and butterflies | With food already packed, observe a short hunt, the drop collected and the interrupted work resuming. Record all attacked IDs when neutral neighbors are near a catcoon. |
| Newly visible pickups and routine provisions | When a source appears mid-walk, record the waypoint, shopping choice and estimated extra distance, actual inventory change and where Wilson goes next. Watch freshness, meal choices and the replacement ham-bat reserve over ordinary travel. |
| Windows performance and Guardian arrival | Collect timings in the background during trials or travel. Record unnecessary stops, input count, time to forward progress, damage and available rendered frame times. At the living Guardian retain the sighting, zero attack attempts, confirmed Master and Caves saves and recording. |

## 2. Explore and fund the first science visit

Gather twigs in the starting patch and collect reachable loose flint as you walk. Put the first two flint toward a pickaxe so Wilson can mine for more flint and gold. Spend the next flint on the axe for logs. Use loose twigs before chopping twiggy trees. If first light is urgent, keep its materials ready and make the torch before taking a longer flint detour. Retain two grass and two twigs for a replacement. Use partial tools first. Take reachable grass, saplings, loose supplies and food, including pumpkins, while moving toward new ground. Walk near grass geckos for shed grass, open tumbleweeds, and use untried wormholes. Mark where Wilson actually emerges and explore outward.

Look for red-floor birchnut woods after the first tools and torch. Pig King is a useful bearing. Gather carrots and any seasonal pumpkins along the way. Check freshness and actual packed hunger before descending. Use cooking when the available food calls for it, especially after returning toward winter.

Keep four logs for the Science Machine. Skip the log suit. Build the hammer on the road and collect four boards from pig houses. Count each actual cut stone toward the four needed for the Alchemy Engine and its two electrical doodads. Allow five gold in total, including one for science. With the tools, hammer and torch already in hand, budget 12 grass and 10 twigs for the backpack, shovel, spear, helmet and a replacement torch. Credit each carried rope once. Check actual recipe requirements and inventory after each action.

Keep the machine buffered if space is tight. Place it once the whole visit is funded, on inland ground with useful supplies remaining, away from graves and the Mosaic. Prototype the backpack, shovel, spear, engine and helmet together. Equip the helmet before deliberately hunting tallbirds or beefalo. Make a fresh ham bat and funded gold tools. Keep one usable spear as a backup when the ham bat loses damage. Keep exploring for a Totally Normal Tree. Chop it, collect the logs, dig the stump, and verify **three living logs** in inventory.

When the stations sit next to each other, stand on the Alchemy Engine side and recheck the native recipe before spending time gathering more ingredients.

If a goal is across water, give DST the destination and allow it to walk around. If displacement stalls or the same bank keeps coming back, choose a different landing, an unexplored shore, or a wormhole. Leave a wormhole for another route if its mouth is covered in webs. During travel, keep checking threats and nearby pickups. Show the map occasionally and close it before arrival or urgent action.

Scout desert gold from a clear edge in daylight. Turn back if hounds start to converge. If Wilson is already being chased, keep native defense active so it can equip carried armor and dodge or strike. Once the pursuit ends, recover the exact backpack before resuming. If hounds block the approach, look for gold-bearing rocks elsewhere or collect nitre for Wilson’s unlocked Gold Transmutation.

When a known hunting route leads back through a pocket that already forced a retreat, choose the next hunt by sighting and reach it with native waypoints. An earlier Alchemy Engine visit can fund a lantern and football helmet first when the bulb scout and pigskin salvage are already done. Return with meat for the Ham Bat.

Give idle frogs about five units of clearance. Watch for a frog hopping into the next stretch of the route and take a local flank while keeping the destination. If a frog pursues or hits Wilson, run until the group clears. Check for dropped inventory only after the escape, and return for useful items from a clear approach.

## 3. Collect the whole drop and feed Wilson

| Opportunity | Agent action before walking away |
| --- | --- |
| Pig head | Record pigskin and twig counts. Hammer the head, reobserve the ground, and pick up **every** dropped pigskin and the twigs. Collect skins first if a creature is nearby. Even a head hammered for twigs gets the same sweep. If full, make a slot by setting down an expendable item. Verify inventory gains and scan once more for remaining skins. |
| Pig house | Record pigskin, board and cut-stone counts. During Winter's Feast, hammer ordinary houses directly on a clear approach. React to observed guards, hostile transformations and attacks. Collect all reachable pigskins first. Verify each inventory gain and refresh the ground targets before taking boards and cut stone. |
| Regular big meat | Hunt catcoons on clear approaches. Open on one chosen target and sustain the native attack while the other catcoons stay neutral. Find isolated tallbirds or beefalo before engaging. Use `dst_feed_beefalo` with a nearby living Beefalo's ID and a carried cut grass stack. Verify one grass was consumed, then observe that same animal following. Walk a little farther after it slows and confirm the other Beefalo are out of range before equipping the weapon and starting the hunt. Pick up every reachable piece or stack, including after a defensive kill. If surviving attackers force Wilson away, remember the position and return as soon as clear. Reacquire the live pickup IDs and verify meat in inventory. |
| Mealtime | Keep Wilson nearly full. Choose the earliest-spoiling useful serving that fits. **Raw regular big meat is food.** Reserve two pieces for a replacement ham bat when supplies allow, eat surplus raw meat, and keep collecting beyond two. Spend the reserve if Wilson needs it to survive, then replenish it. Fresh regular meat has a modest sanity cost when eaten raw. Cook it at a fire when there is a safe stop and Wilson needs healing. Use fresh regular meat for a fresh Ham Bat. Keep monster meat separate. |
| Packed-food check | Count edible servings at their current freshness. Count only meat available to eat after setting aside the bat ingredients. The planner includes surplus regular meat, morsels and accessible beard stacks, using observed food values. At 15 hunger or below it releases the two-meat reserve. A beard meal first requires a verified whole-stack withdrawal and a fresh carried item ID. At a working fire, `dst_cook_meat` takes a carried raw `item_id` and the fire’s `target_id`. Check one raw meat consumed and one `cookedmeat` gained. |

When a seasonal Frankenpig closes during a surface retreat, use the committed windup to step sideways across its fixed lunge heading on clear ground, then continue leaving. Watch for the next windup even if the separation briefly grows. Avoid taking the chase past tallbird nests or other active threats. Capture the native encounter trace if the controller stays on a straight leg through repeated windups.

**Wilson’s Meat Transmutation.** With the skill unlocked, the native recipes turn one regular meat into two morsels and three morsels into one fresh regular meat. Two regular meats can therefore become one fresh regular meat and leave one morsel. Refresh near-spoiling meat during safe stops with enough hunger in reserve. The planner checks the actual recipe, stack freshness and inventory space before crafting. Keep harvesting meat to replace the yield lost over repeated cycles.

### Every surface night with a shovel

1. At dusk, check health, healing stock, torch fuel and replacement materials. Look up previously seen blue mushroom patches. Choose a route away from active spider dens. If no patch has a safe approach, explore fresh ground by torch and look for open blue mushrooms at night.
2. Approach a mushroom first. With Wilson’s Torch Toss available, use `dst_toss_torch` on nearby ground. A fueled lantern can supply steady light through `dst_drop_light`. Verify stationary light covers Wilson **and** the dig site before switching hands. If a fire or other obstacle blocks the way, move to the clear side before choosing the shovel. Keep the shovel equipped through the digs while the site remains lit.
3. Equip the shovel. Use `dst_work` on the live mushroom ID with `action` set to `DIG`. Pick up the drops and verify **two raw blue caps per dug mushroom**. If the count is short, check the ground before leaving. Work other mushrooms within the same pool of light.
4. Recover the same lantern or torch while the site is lit and equip it before leaving into darkness. Repeat at useful patches. Keep raw caps for healing, watch the sanity cost when eating them, and inspect freshness. During daylight, supplement this stock with fresh butterfly wings. Keep the backpack equipped for butterfly hunts. Move on if a butterfly keeps circling. If a threat requires the log suit, mark where the backpack lands and recover it as soon as the area is safe.
5. If sanity is falling before more travel, gather green caps and use `dst_cook_green_cap` with the observed raw cap and nearby lit fire. Give native defense control if a shadow targets Wilson or closes on the fire, then regain clearance before handling items. Verify that each raw cap becomes a `green_cap_cooked` in inventory. Use that cooked item's ID with `dst_eat` and confirm the rise in sanity. Recheck fresh torch fuel before moving away from the fire.
6. On a clear surface route, use the `petals` gather goal to pick ordinary flowers when sanity needs recovery before descent. Verify the sanity increase alongside the petals receipt. Keep usable healing and packed hunger provisions separate.

During a lit night trip for flint or another resource, keep the torch in hand and leave wood for daylight unless the current plan needs a chop. If switching hands fails to advance a work action, recover Wilson’s exact placed light and continue the trip under carried light.

## 4. Make the departure decision at the open sinkhole

Inspect Wilson at the mouth. Resolve shortfalls on the surface.

| Check | Departure decision |
| --- | --- |
| Weapon and armor | Fresh ham bat, serviceable football helmet, and ingredients for another bat. After crafting a replacement, verify the fresh item in inventory and drop the stale ham bat. Bring a stronger spare helmet. Equip the weakest usable helmet during a clear moment and use it until it breaks. The native client equips the next usable spare as soon as the head slot clears. Aim for at least four spare pigskin, preferably six or more. Keep every additional skin and big meat Wilson can carry. |
| Supplies | Three living logs, gold axe, gold pickaxe, a working light and replacements. Working targets are 24+ twigs and 30+ grass. Record torch fuel. |
| Food and health | Aim for 150 hunger points of **packed** rations plus a separate usable healing stock. Record actual raw cap, wing or prepared healing-food counts and freshness. Pack cooked green caps when possible, especially if healing will rely on raw blue caps. Heal substantial injuries before committing. Recheck supplies after the last reliable forage and before the Labyrinth. Budget edible food through the next leg and the return. If Wilson cannot cover both, resupply through verified stairs or restore a stocked checkpoint. Use the separate fight-prep reserve if a future run will attempt the fight. |
| Cache and beard | Leave flint axe, flint pickaxe, shovel, hammer and other non-gold tools at the entrance. Leave the log suit if relying on helmet and backpack. The built-in `prepare_cave_entry` handles only the shovel and conditional suit drop. Use `dst_drop_item` for the rest and verify the cache and retained inventory. Put meat into Wilson’s beard and confirm the transfer. If any is exposed, plan a route past bunnymen before advancing. |

Use `dst_cave_travel` and verify living Wilson on the cave shard beside the arrival stairs. Record the paired exit for a supply trip.

If Wilson finds a nearer open staircase while rations are low, verify the paired surface entrance and resupply through it. Return through the same pair to preserve the ground already covered underground.

Keep the torch stowed when full-moon light covers Wilson on the surface. Recheck actual lighting on cave arrival. Keep a fueled torch ready after cave combat. For healing, crafting or cooking, work beside stationary light that covers Wilson throughout the action. If a bulb patch flickers, equip a torch before the next action and move to a steady light source. When recovering from low sanity at a cave junction, establish a campfire on a clear branch and restore sanity there before scouting near a bishop or rook.

If a clear route from the stairs reaches light flowers, gather at least two bulbs and use the paired exit to reach an Alchemy Engine for a lantern. Confirm the lantern in inventory and keep extra bulbs for refueling. If the stair scout stalls, approach the observed patch by a route Wilson has already walked. Carry the torch as a fallback when moving or setting the lantern down for stationary light.

Keep the recording running through the shard transfer. At the cave stairs and again at the labyrinth entrance, check `dst_record_status` and note its `outputTimecode` for the handoff. If recording has stopped unexpectedly, resume at a safe moment and note the gap.

**Beard storage through MCP.** Read `dst_observe` and inspect `observation.inventory.beard` for the open beard container’s slots, counts, and item IDs. Call `dst_beard_transfer` with a carried stack’s `item_id` and `direction: "store"`. To withdraw, read the current ID from `beard.items` and use `direction: "withdraw"`. The command moves a whole stack. Check the receipt and whether any meat remains exposed. An absent beard record means the open storage prerequisite is missing.

## 5. Navigate by observed landmarks

| Next sighting | How to choose a route |
| --- | --- |
| Mud | Use the blue mushtree biome and the rough circle of surface entrances as bearings. The Ruins generally lie on the other side of the cave map. Follow a mushtree biome toward its stone land bridge into mud. Click a visible landing and let DST route. If there is no connected approach, follow the edge to a bridge. |
| Lichen | On the Nightmare Werepig landmass, use the dividing line between the lightbulb field and the stalagmite field as a bearing toward the Ruins. Run the `lichen` scout and verify rooted lichen. Enter the lichen field with a fueled lantern and at least 20 spare bulbs when the observed flower field can supply them. Pick reachable triple plants first even when the lantern is stowed. Re-equip light before leaving stationary coverage. |
| Monkey village | From lichen, scout for `monkeybarrel`. A pod can be isolated. Confirm pods together with ancient turf on the revealed map before marking the village. Prefer crossing in `calm`, with nearby Splumonkeys uncorrupted and none pursuing Wilson. During `warn`, use only a short crossing with a verified retreat. Forage or shelter in light during `wild` and `dawn`. Reassess health, sanity, light and food while the return route is known. |
| Labyrinth branch | Check both branches near ancient terrain. They can touch or have a gap between them. An empty stone bridge is a Ruins bearing. Follow its connected landings and explore the neighboring mud edges before writing off the approach. Mark a shelf that ends at a chasm as tried, then return to the nearest fork with an unexplored edge. An actual ancient statue confirms a Ruins entrance. Confirm the Labyrinth branch with brick ground, cobblestone, and connected webbed bridges before committing. The other branch leads to the full Ancient Pseudoscience Station. Mine accessible ancient statues for gems and thulecite. If stocked and near a station, including a broken one, inspect the crafting library for the Thulecite Medallion, craft it when available, and use its Guardian reveal to choose the branch. |
| Guardian | At maze junctions, record the incoming leg and tried exits. Use `dst_move_to` with `avoid_webs` where the outer side of a web has a fully clear approach. Where web reaches the cave void, stage next to the landmass edge and use `dst_follow_cave_edge` with a nearby forward waypoint and an adjacent void point. Backtrack at dead ends. Inspect after each leg, close the viewer map on approach, and stop at the first live Guardian sighting. |

**Crossing webs at the landmass edge.** In the Labyrinth, the village, and the blue mushtree forest, first look for ground outside the web. Where that path disappears into the cave boundary, hug the outermost walkable strip even when a web overlaps it. Hold movement into the void and add sideways input so the native controls slide Wilson along the collision edge. A ground click can cut inward across the web. Keep a working light in hand and make short directional passes around corners. Verify Wilson's position and whether spiders acquired him before marking a pass as clear. Stop and reassess if he loses the boundary or spiders engage.

**Stocking the route.** Gather enough lichen for a batch of 10–20 when it is available. Eat it promptly in a lit clearing before it goes stale. Aim for a full belly before crossing a hazardous branch. Near the village and fissures, finish the meal before the nightmare phase or wait for `calm`. Use native eat actions and check each receipt. Finish filling his belly if sanity reaches zero, then deal with attacking shadows under verified light and recover their Nightmare Fuel. Use still-edible stale lichen if short on food. Eat cave bananas along the route when available for hunger without a sanity cost. Pick dry glow berries from reachable `wormlight_plant` or loose `wormlight_lesser`. Reserve them for their temporary light and account for the sanity cost when eaten. Leave wet mysterious fruit alone.

On continuous revealed ground, use longer native movement legs under carried light. Shorten the steps at chasms, webs and uncertain corners. Keep the waypoint when a Depth Worm pursues. Sidestep a committed bite if the current walk would still be in reach, then resume that waypoint. When Depth Worms and shadows pursue together, keep the carried light and create distance from the worms before arming for the shadow fight. During `wild`, keep moving through new ground if fissure shadows are already close and choose shelter away from pods before waiting out the phase.

The cave travel and scout planner orders supply stops and meals. Direct movement commands do not make those detours. When using direct controls, check the packed bulb count before leaving a flower field and schedule the typed harvest and eat actions at safe stops.

In World 11, the muddy westward crossing led from the bulb field to rocky ground and rooted lichen. Short moves through `(-112, -132)`, `(-123, -128)`, and `(-133, -124)` crossed the gap. Wilson harvested and ate lichen near `(-138, -110)`. A direct move from the east side to the lichen took a long detour, so follow the observed crossings and keep a bulb in reserve.

Keep route notes across rollbacks in each world's own file. World 11 uses `.local/guardian-route-memory.json` and World 12 uses `.local/guardian-route-memory-world12.json`. Record the last point Wilson actually reached, sighted ground beyond a gap, dead ends, and the conditions that triggered pursuit. Keep current inventory, creatures, and nightmare phase tied to the restored checkpoint and fresh observations. Use the chart to rule out completed legs and pick an untried exit. Keep sighted ground across a gap separate from verified crossings. The village and northeast perimeter routes remain recorded for reference.

### World 11 route card

These are landmarks from the [recorded World 11 route](ANCIENT-GUARDIAN-JOURNAL.md#archived-world-11-progress). Check fresh footing and threats before replaying each leg.

| Landmark | Verified onward route |
| --- | --- |
| Lichen and the mud crossing | Use the connected westward landings near `(-112, -132)` and `(-133, -124)`. Refill near the lichen before committing. |
| Southern bridge and bishop | Follow the west rim north near `x = -431.5`, then cross east near `z = -655.2` when the lane is clear. The far western shelf near `(-488, -654)` ends at a chasm. |
| Southern Labyrinth and knight | The east rim near `x = -383.5` connects to the western shoulder near `z = -720.5`. The southern lip near `(-451, -784)` is a dead end. Turn north through `(-440.44, -752.78)`, then east across the knight crossing when native defense is ready. |
| Final approach | From the eastern room, use the rim around `(-405.27, -743.50)` and the bottom turn near `(-392.49, -759.81)`. From `(-384.48, -761.96)`, the witnessed southern lane leads to a live sighting on brick near `(-388.94, -772.53)`. |

**Backpack in retreat.** Keep the backpack on when native defense chooses to run. Use head armor when present. Begin an escape from a spider immediately if it interrupts the route. If an earlier fight put the backpack on the ground, recover the exact bag in a short, clear pickup window before leaving or once pursuit clears. Confirm that the bag is equipped and its supplies are available before resuming the task.

**Spider avoidance.** Take open ground around spiders and give dens and web margins room. When a spider is already chasing and the route ahead is clear, continue past it with the backpack and carried light. If it interrupts the route, take a clear escape before attempting a swing. Use the outer edge of the web or follow the mainland edge when a web crossing is necessary. Reserve deliberate spider fights for separate practice or a specific need.

At a cave scout sighting, stop the navigation leg and keep native defense armed through the handoff. Use a staging point with room to move clear of the web and pods before choosing the next leg. If a web or pod comes into view during wild or dawn, leave the immediate danger on observed land and wait for calm.

**Bishop passage.** When a bishop guards the route, check for dry lateral footing, then move decisively around it while that lane is clear. If a single bishop blocks the only passage, clear it from lit, dry ground with sound armor. When a rook or a shadow joins, regain separation before committing. Break off before an exposed retreat would lead across several webs.

**Pan Flute.** On future runs through the Pig King birchnut biome, look beside Glommer’s Statue and pick up the Pan Flute. Keep it accessible for an urgent retreat from ordinary Splumonkeys or bishops. Shadow Splumonkeys stay dangerous. In a clear cast window, `dst_play_pan_flute` takes the carried flute's item ID and returns the verified charge and newly sleeping targets. Use the opening to leave or reach shelter before the sleepers wake. Keep the 10% flute for a later Deconstruction Staff when possible. Recover the mandrake and remake the flute at a suitable Magic station. Pass `use_last_charge: true` if the final charge is needed to survive.

**Future Guardian fight.** Aim to arrive with at least one full day of hunger reserve. The operator estimates that is enough to finish a clean fight and reports a substantial food drop after the kill. The current expedition ends at verified arrival.

**Bunnymen and bats.** Give an occupied warren or dusk sinkhole enough room to leave by a known path. Cache exposed meat before crossing a warren. The client confirmed two meat in the beard during a bunnyman pursuit, so also budget a clear escape when using beard storage. Once either mob pursues Wilson, run outward under carried light. Use a short inland turn if terrain blocks the long leg, then continue until pursuit clears.

**Encounters along the way.** Keep moving toward the objective past bees, merms and ordinary spiders. Bait a blocking lunge as needed. If Wilson stalls or loses his route with a creature still pursuing, keep native defense in control while he finds an escape or fights under safe light. At a narrow shoreline, look for a short turn toward open land before making another long escape leg. Confirm the pursuer is clear before leaving Wilson idle, stopping for loot, or taking manual control. Give surface clockworks room and back off from a rook while engaged with another enemy. Continue travelling past a pursuing Slurper. Sidestep a committed roll or leap, then resume the route. A Slurper in the head slot drains hunger and displaces the helmet. Knock it off with native unequip as soon as the inventory allows. Immediately equip a carried helmet and collect the exact displaced helmet as soon as the local approach clears. Keep one spare football helmet whenever the recipe, supplies, and light allow. During the first safe stop, craft rope if needed and build a spare or replacement with native inventory actions while keeping carried light. Equip a verified new helmet immediately when the head slot is empty. A repeatedly blocking Slurper is a valid typed attack target. Keep swinging between its lunges and sidestep the committed attack. Leave wet mysterious fruit alone unless prepared for a depthworm.

**Cave nightmare cycle.** Forage or wait in a lit staging area through both `wild` and `dawn`, then cross the village in `calm`. Use the music, ancient turf and statues, fissures, the Thulecite Medallion, or Splumonkey transformations as phase cues. Shadows spawned by fissures are separate from sanity shadows. A fissure can release one during `warn` and another during `wild`, including the Ruins nightmare. Once a fissure shadow takes up the chase, expect it to persist until killed or until `dawn` ends. Fight for Nightmare Fuel when there is safe light and room to dodge. Closely packed Nightmarebeaks can push the lead attacker into reach faster. For one or two targetable sanity nightmares, use verified light, a weapon, armor and room. Prioritize the Terrorbeak during an opening while keeping the slower horror clear. Separate three engaged sanity nightmares and give paired Ruins Nightmarebeaks room. Wait out `wild` and `dawn` only in a lit staging area away from the observed fissure field, with no active pursuit and enough food and fuel. Use a different exit if the known route would run back into the fissures.

**Damaged rooks.** When a single rook blocks a cave route, keep carried light and hold enough lateral room to step clear of its charge. Move past during its recovery, then continue toward the waypoint. Stay out of any charge line that would hit an Ancient Pseudoscience Station. A charge into a statue can leave thulecite or gems. Verify the rook is clear before collecting them. Use the usual separation rule if another enemy joins.

**Cave-ins.** Watch the ground for impact warnings and move beyond the marked footprints immediately under carried light. Regular cave-in rocks deal 20 damage. The larger columns in the Ancient Guardian fight deal 40 before mitigation. Give them extra clearance. Pause mining, inventory work, and melee when a warning overlaps Wilson or the next step of his route. Resume after the landing and check health against the earlier sample. Keep the Guardian’s arena fight for a separate run.

Keep moving through the early Slurper windup. Start the roll sidestep at frame 14 and aim to clear the projected contact point. Keep the jump sidestep at frame 16 to avoid attachment. During travel, favor a safe sidestep that still makes progress toward the current waypoint. Take a continuous escape leg with carried light when two Slurpers are pursuing. Continue away under carried light when a monkey is nearby. Save Slurper fights for an isolated encounter with stationary light. Take meals and phase waits outside the vicinity of the pods.

After a shadow fight, pick up every reachable Nightmare Fuel stack as soon as the area is clear. Check for fuel again after returning to travel, including after a direct move through the fight area. Verify the inventory increase before leaving. Keep the drop location from the last sighting if pursuit or an unsafe approach prevents pickup, and return when the route clears. Keep native defense armed between travel and scout commands so Wilson can respond on the first visible hostile approach or windup.

For a shadow fight underground, use verified stationary light before drawing the weapon. If Torch Toss is active, switch from the lantern to a working spare torch and toss that torch in a clear attack window. Keep the lantern in the pack and recover the exact torch after combat. Before setting down a lantern, verify a working spare is already in the pack. Clear the area of other Splumonkeys if fighting a single shadow monkey. Splumonkeys pick up loose gear and Nightmare Fuel, so collect visible drops promptly once safe.

Near a ledge, use the native toss range to place the torch onto revealed, passable ground toward the center of the work area. For a fueled work torch, native defense can shift the landing up to 1.25 units when that lights more usable floor and keeps the torch away from the opponent. Verify that the landed torch lights the intended work and retreat path and can be reached for pickup. Keep the light in hand if the throw would leave Wilson exposed or put the torch beyond safe recovery.

Spoiled petals and rot have no value as expedition rations. Near ordinary Splumonkeys, a safe native drop of spoiled petals may distract them. Verify a pickup and that the monkeys have turned away before using the opening. Keep the lantern, torch, backpack, and useful drops out of reach. During a shadow-monkey pursuit, keep moving under carried light.

For a close pursuing bee, land one hit, verify the impact, cancel the rest of the swing with a run outside its strike range, then return from the edge of melee reach when the native attack is ready. A wider retreat gives Wilson time to avoid the bee’s windup. Compare confirmed hit intervals and damage taken against sustained attack under comparable conditions. Keep moving past bees when Wilson already has a clear route.

On a nightmare creature’s approach, leave the Ham Bat swing enough time to reach the native melee release frame if the dodge window allows it. The Ham Bat has freshness and no per-hit durability receipt. Count an actual visible hit reaction or death as evidence. After the fight clears, recover the exact torch or lantern placed during combat. Verify safe light, then collect reachable Nightmare Fuel before resuming travel or other work.

When a materializing shadow is already in melee reach and the client accepts it as a target, take the opening swing before it teleports. Give a committed incoming strike priority. A teleport by itself is insufficient evidence of damage.

Bring spare big meat for one or two fresh Ham Bats and move quickly enough to use it. Ham Bat damage falls with freshness. If a spear now deals more damage and has enough durability for the encounter, equip it in a clear window and verify the hands slot before dropping the old bat. A separate Guardian fight should start with fresh weapons and enough durability for the whole fight, including several spare spears if using them as the primary weapon.

During `wild`, keep clear of two or more shadow Splumonkeys. Use a separate combat trial for group practice. An engaged shadow monkey can keep chasing. For an isolated one, establish a stationary light, bait the swing, dodge, and counter. Set down the lit lantern if needed during a clear attack window and stay within its light. Keep attacking while its recovery or hit stun leaves Wilson an opening. Recover the exact lantern immediately. If a second monkey joins, disengage. If boxed in, stop after two swings at most, then bait and dodge again until an exit opens. Collect reachable Nightmare Fuel and bananas after an isolated kill, along with a morsel if it drops. Wilson grows his own beard hair. This Wilson has the `wilson_alchemy_4` skill. The installed native `transmute_meat` recipe converts three morsels to one meat, which can supply a replacement Ham Bat.

Prefer reachable triple light flowers, then doubles and singles. Keep the spare stack separate from the fuel already in the lantern. The stock lantern accepts light bulbs. Dry glow berries provide food and temporary light when eaten.

Top up the lantern before entering the village. During a native retreat, the defense loop can use a carried bulb when the held lantern falls to 27% or less, Wilson has idle hands, and the nearest pursuer is more than 16 units away with no incoming attack. A refuel counts once the same lantern gains fuel and the bulb count falls by one.

**Medallion through MCP.** Beside the station, call `dst_recipes` with `{"exact":"nightmare_timepiece"}`. Inspect the live ingredients, technology and buildability. When available, call `dst_craft` with `{"recipe":"nightmare_timepiece"}` and confirm the medallion in inventory. The crafting menu is unnecessary. Read `dst_map.medallion_markers` on the active cave shard for the currently revealed icon coordinates. Dropping the medallion clears the markers. Use them as bearings and confirm the living Guardian from a separate local sighting. If the array is empty, continue using road, pod and web sightings.

## 6. Stop, save, and hand over

Arm the launcher watch before entering the Labyrinth. A fresh client observation of a living Guardian with a continuous revealed land approach triggers a native stop and immediate paired shutdown. The launcher writes arrival evidence in its storage root. If the watch is unavailable, issue `dst_stop` and immediately send the following line to the **owned two-shard server launcher**. Collect handoff details after shutdown. An open map or stopped play task leaves the dedicated server clock running.

```json
{"op":"shutdown","id":"guardian-arrival"}
```

Wait for both `Master` and `Caves` to report `saved: true`, their snapshot identifiers, and clean exits. Give the operator both identifiers and Wilson’s arrival condition. If the sighting or either save is unconfirmed, report exactly what was observed and what remains. Leave the fight for the operator.

After shutdown, call `dst_record_stop` and use its returned `outputPath` to locate the video under `F:/dst-videos`. Check playback for game audio and the final sighting. Link the video alongside the snapshot identifiers and give timestamps for cave entry, labyrinth entry and the Guardian. If the run ends early, finalize and link the partial recording with the last verified milestone.

After death or a major setback, preserve the observed outcome, finalize that attempt's video, and save and archive both shards. Consider a rollback when a suitable paired checkpoint exists. Use a separate owned copy and verify both restored snapshots and the same living Wilson before resuming. If a fresh world is the better option, use a new storage root. Start a new recording for each retry.
