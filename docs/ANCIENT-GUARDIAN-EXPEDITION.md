# Wilson’s Ancient Guardian expedition

**Mission complete when** the client sees the living Ancient Guardian, Wilson stops before the fight with his kit ready, and the owned Master and Caves servers both confirm a saved snapshot. A medallion marker is a bearing. Continue to a safe sighting distance to finish the mission.

## 1. Arm the fresh run

- **Start recording before joining.** Use the isolated `DST` OBS profile and scene, which capture the game window and game audio only. Call `dst_record_status`, start the expedition recording with `dst_record_start`, and confirm `outputActive: true`. If OBS is closed, follow the [portable recorder startup instructions](../README.md#recording-gameplay-on-the-windows-pc).
- Start an isolated, cave-enabled world. Record its storage root so shutdown and recovery target the right pair of shards. Arm the opening shopping list before joining, select Wilson on fresh character selection, and verify the surface HUD and inventory. Keep lag compensation off. Enable `dst_viewer_map` and `dst_viewer_camera`.
- Set these collection options on `dst_play_start` and retain them when rearming. **Big meat and pigskin have no stock ceiling.** Set mushroom digging explicitly because the default is picking. Add a `blue_cap` gather goal for the night outing so Wilson actually searches.

```json
{
  "standing_orders": { "meat": "unlimited", "pigskin": "unlimited", "livinglog": 3 },
  "sources": { "pighead": true, "blue_mushroom": "dig" }
}
```

DST finds the route to a clicked, revealed land destination within 64 units and validates each action. The client handles light and combat reactions. The supervising agent chooses destinations, compares inventory before and after work, and makes the go-or-return decisions below. When taking over from a managed task, issue `dst_stop`, confirm release of control, perform the native actions, and rearm the remaining goals. Do this in a lit, safe spot. Save and stop the servers before suspending supervision.

## 2. Explore and fund the first science visit

Gather twigs in the starting patch. Collect three flint for the pickaxe and axe, make a torch, and retain two grass and two twigs for its replacement. Use partial tools first. Take reachable grass, saplings, loose supplies and food while moving toward new ground. Walk near grass geckos for shed grass, open tumbleweeds, and use untried wormholes. Mark where Wilson actually emerges and explore outward.

Mine gold and rocks, chop logs, and budget grass and twigs for the **whole** science visit, including rope, backpack, shovel, hammer and planned armor. Place the science machine when Wilson can use it. Prototype useful recipes together, then progress to alchemy, gold axe and pickaxe, helmet and ham bat. A spear prototype is fine. Drop the spare spear once Wilson has the bat. Keep exploring for a Totally Normal Tree. Chop it, collect the logs, dig the stump, and verify **three living logs** in inventory.

If a goal is across water, give DST the destination and allow it to walk around. If displacement stalls or the same bank keeps coming back, choose a different landing, an unexplored shore, or a wormhole. During travel, keep checking threats and nearby pickups. Show the map occasionally and close it before arrival or urgent action.

## 3. Collect the whole drop and feed Wilson

| Opportunity | Agent action before walking away |
| --- | --- |
| Pig head | Record pigskin and twig counts. Hammer the head, reobserve the ground, and pick up **every** dropped pigskin and the twigs. Collect skins first if a creature is nearby. Even a head hammered for twigs gets the same sweep. If full, make a slot by setting down an expendable item. Verify inventory gains and scan once more for remaining skins. |
| Regular big meat | Pick up every reachable piece or stack, including after a defensive kill. If surviving attackers force Wilson away, remember the position and return as soon as clear. Reacquire the live pickup IDs. A combat or hammer receipt alone proves nothing about loot. |
| Mealtime | Keep Wilson nearly full. Choose the earliest-spoiling useful serving that fits. **Raw regular big meat is food.** Reserve two pieces for a replacement ham bat when supplies allow, eat surplus raw meat, and keep collecting beyond two. Spend the reserve if Wilson needs it to survive, then replenish it. Check sanity as well as hunger. Monster meat is a different item. |
| Packed-food check | Count edible servings at their current freshness. Count only meat available to eat after setting aside the bat ingredients. The current planner excludes raw `meat` from both automatic meals and packed hunger. Inspect stacks yourself, withdraw from beard storage in a safe spot if needed, and use `dst_eat` with the observed item ID. Verify consumption and the resulting hunger. If the ration value is unclear, credit only a value supported by observation. |

### Every surface night with a shovel

1. At dusk, check health, healing stock, torch fuel and replacement materials. Look up previously seen blue mushroom patches. Give that night a destination. If none is known, explore fresh ground by torch and look for open blue mushrooms at night.
2. Approach a mushroom first. With Wilson’s Torch Toss available, equip the torch and use `dst_toss_torch` on nearby ground. Verify stationary light covers Wilson **and** the dig site before switching hands. If light or a safe approach is missing, keep the torch equipped and reposition.
3. Equip the shovel. Use `dst_work` on the live mushroom ID with `action` set to `DIG`. Pick up the drops and verify **two raw blue caps per dug mushroom**. If the count is short, check the ground before leaving. Work other mushrooms within the same pool of light.
4. Recover the same torch while the site is lit and equip it before leaving into darkness. Repeat at useful patches. Keep raw caps for healing, watch the sanity cost when eating them, and inspect freshness. During daylight, supplement this stock with fresh butterfly wings. Move on if a butterfly keeps circling.

## 4. Make the departure decision at the open sinkhole

Inspect Wilson at the mouth. Resolve shortfalls on the surface.

| Check | Departure decision |
| --- | --- |
| Weapon and armor | Fresh ham bat, serviceable football helmet, and ingredients for another bat. Bring a spare helmet if the worn one is low. Aim for at least four spare pigskin, preferably six or more. Keep every additional skin and big meat Wilson can carry. |
| Supplies | Three living logs, gold axe, gold pickaxe, a working light and replacements. Working targets are 24+ twigs and 30+ grass. Record torch fuel. |
| Food and health | Aim for 150 hunger points of **packed** rations plus a separate usable healing stock. Record actual raw cap, wing or prepared healing-food counts and freshness. Heal substantial injuries before committing. Recheck supplies at lichen and before the maze so one to two fight days remain on arrival. |
| Cache and beard | Leave flint axe, flint pickaxe, shovel, hammer and other non-gold tools at the entrance. Leave the log suit if relying on helmet and backpack. The built-in `prepare_cave_entry` handles only the shovel and conditional suit drop. Use `dst_drop_item` for the rest and verify the cache and retained inventory. Put meat into Wilson’s beard and confirm the transfer. If any is exposed, plan a route past bunnymen before advancing. |

Use `dst_cave_travel` and verify living Wilson on the cave shard beside the arrival stairs. Record the paired exit for a supply trip.

Keep the recording running through the shard transfer. At the cave stairs and again at the labyrinth entrance, check `dst_record_status` and note its `outputTimecode` for the handoff. If recording has stopped unexpectedly, resume at a safe moment and note the gap.

**Beard storage through MCP.** Read `dst_observe` and inspect `observation.inventory.beard` for the open beard container’s slots, counts, and item IDs. Call `dst_beard_transfer` with a carried stack’s `item_id` and `direction: "store"`. To withdraw, read the current ID from `beard.items` and use `direction: "withdraw"`. The command moves a whole stack. Check the receipt and whether any meat remains exposed. An absent beard record means the open storage prerequisite is missing.

## 5. Navigate by observed landmarks

| Next sighting | How to choose a route |
| --- | --- |
| Mud | Use the blue mushtree biome and the rough circle of surface entrances as bearings. The Ruins generally lie on the other side of the cave map. Follow a mushtree biome toward its stone land bridge into mud. Click a visible landing and let DST route. If there is no connected approach, follow the edge to a bridge. |
| Lichen | On the Nightmare Werepig landmass, use the dividing line between the lightbulb field and the stalagmite field as a bearing toward the Ruins. Run the `lichen` scout and verify rooted lichen. Stow the torch where bulbs actually light Wilson. Check his light as he leaves each patch. Collect bulbs when using bulb-powered light. |
| Monkey village | From lichen, scout for `monkeybarrel` and confirm a Splumonkey Pod. Mark the approach and continue past the village. Reassess health, sanity, light and food while the return route is known. |
| Labyrinth branch | Look for the mud area with the cobblestone road beyond the village. Scout for `dropperweb` and use the road, branch layout and webbed bridges together. The other branch leads to the full Ancient Pseudoscience Station. Mine accessible ancient statues for gems and thulecite. If stocked and near a station, including a broken one, inspect the crafting library for the Thulecite Medallion, craft it when available, and use its Guardian reveal to choose the branch. |
| Guardian | At maze junctions, record the incoming leg and tried exits. Use short, lit `dst_move_to` steps with `avoid_webs` on the outer edges of spider bridges. Backtrack at dead ends. Inspect after each leg, close the viewer map on approach, and stop at the first live Guardian sighting. The scout can identify a web. The agent handles the maze and the final sighting. |

**Encounters along the way.** Keep moving toward the objective past bees, merms and ordinary spiders. Bait a blocking lunge as needed. Avoid ground webs and surface clockworks. Back off from a rook while engaged with another enemy. If a slurper takes the head slot, unequip it and restore the helmet. Leave wet mysterious fruit alone unless prepared for a depthworm. If an unfamiliar aggressive encounter needs the operator’s help, get clear, preserve the run, and ask. The latest tallbird bait and butterfly pursuit changes still need live verification.

**Medallion through MCP.** Beside the station, call `dst_recipes` with `{"query":"nightmare_timepiece","exact":true}`. Inspect the live ingredients, technology and buildability. When available, call `dst_craft` with `{"recipe":"nightmare_timepiece"}` and confirm the medallion in inventory. The crafting menu is unnecessary. Read `dst_map.medallion_markers` on the active cave shard for the currently revealed icon coordinates. Dropping the medallion clears the markers. Use them as bearings and confirm the living Guardian from a separate local sighting. If the array is empty, continue using road, pod and web sightings.

## 6. Stop, save, and hand over

On seeing the living Guardian, issue `dst_stop` immediately. Confirm the client released movement and combat. Record the sighting, Wilson’s position, vitals, equipped gear, light and remaining provisions. Send the following line to the **owned two-shard server launcher** promptly. An open map or a stopped play task leaves the dedicated server clock running.

```json
{"op":"shutdown","id":"guardian-arrival"}
```

Wait for both `Master` and `Caves` to report `saved: true`, their snapshot identifiers, and clean exits. Give the operator both identifiers and Wilson’s arrival condition. If the sighting or either save is unconfirmed, report exactly what was observed and what remains. Leave the fight for the operator.

After shutdown, call `dst_record_stop` and use its returned `outputPath` to locate the video under `F:/dst-videos`. Check playback for game audio and the final sighting. Link the video alongside the snapshot identifiers and give timestamps for cave entry, labyrinth entry and the Guardian. If the run ends early, finalize and link the partial recording with the last verified milestone.
