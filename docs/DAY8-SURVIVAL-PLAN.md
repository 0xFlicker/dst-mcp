# Fresh autumn run on Mac

Get Wilson to day eight alive with a ham bat, football helmet, three living logs, a luxury axe and an opulent pickaxe. Place an alchemy engine. Record the first time Wilson holds both combat items and the first time he holds the entire cave kit. The previous successful retry made the helmet at day-seven dusk and the ham bat that night. Its original fresh attempt ended on day six. An earlier finish on a new random world is the speed target.

## Give the engine its orders

Start from the authenticated menu with a new, unseeded default surface world. Arm `dst_play_start` before joining. The following arguments select the autumn shopping list, permit house salvage on this run and make living logs worth picking up on the way to other objectives.

```json
{
  "until_day": 8,
  "standing_orders": { "livinglog": 3 },
  "sources": {
    "pighead": true,
    "pighouse": true,
    "green_mushroom": "pick",
    "blue_mushroom": "pick"
  }
}
```

The standing stock targets are 24 twigs, 33 cut grass, 20 flint, 20 logs and 20 rocks. Loose regular meat, pigskin and gold have no stock ceiling. These are pickup opportunities along useful routes. A shopping goal can send Wilson looking for something he still needs. An explicit `shopping_list` replaces the autumn list. For example, `[{"type":"craft","recipe":"goldenaxe","count":1},{"type":"gather","product":"livinglog","count":3}]` requests just those two outcomes alongside continuous survival. A zero standing order disables that incidental pickup. Green and blue mushrooms can independently be set to `pick`, `dig` or `off`. Picking preserves the patch. Digging an open patch yields two caps and digging a closed patch yields one.

## Route and timing

| Window | Aim | Decisions on the ground |
| --- | --- | --- |
| Days 1–2 | Pickaxe, axe, food in reserve, one torch, science and backpack | Collect useful items as encountered. Carry light in inventory by day and dusk. Look for accessible gold and a useful station site while building a supply of food. |
| Days 2–4 | Shovel, armor, weapon and alchemy materials | Remember roads, reachable fog edges, pig structures and Totally Normal Trees. Chop a spotted tree when tools and light permit, collect its two living logs, then dig the stump and pick up the third. The Halloween tree counts too. |
| Days 3–5 | Hammer, pigskin and a placed engine | Hammer reachable pig heads or authorized houses when the materials help. A house can supply two boards and two cut stone. Full engine cost from raw stock is 16 logs, 12 rocks and four gold. With those salvaged components it drops to eight logs, six rocks and four gold. Wait for the complete balance before starting refinements or making a special science trip. |
| Days 4–6 | Helmet, two regular meat, ham bat | Prefer loose meat and pigskin. If hunting is necessary use practiced, armored encounters. A house can produce an event werepig. Keep the second skin for the ham bat. At alchemy, the helmet takes one skin and one rope. The bat takes one skin, two meat and two twigs. |
| Days 5–7 | Both golden tools, three living logs and both combat items | Gather four nuggets and eight spendable twigs for the two prototypes. With one usable torch, carry at least ten twigs and two grass before making the trip. Craft both tools in the same alchemy visit and verify both in inventory. When a rare tree is still missing, search a new reachable frontier and collect food en route. |
| Day 8 | Verify the kit and survival | Count held and equipped items and record the placed engine separately. If goals remain, continue through day eight and report what is missing at day-nine dawn or at death. |

Lag compensation stays off. Keep the game focused on Mac. The operator records native inventory increases and structure observations, world day and phase, vitals and any interruption. A failed objective or death stays in the record. A fresh run uses its own server storage and map identity. The earlier survivor stays available.

For the crafting-trip test, keep the normal autumn milestones. Record the
stock immediately outside alchemy range, Wilson's position relative to the
same engine throughout both crafts, and the observed inventory after each one.
The visit succeeds when Wilson holds the two newly crafted tools by the end
of day eight with his replacement torch supplies intact. Earlier station
visits for the helmet or ham bat are part of ordinary progression.


## Observed results

On November 19, Wilson returned across dusk and night with both gold tools
funded. He gained both prototypes on one visit at dawn on day five.
The world was saved after verifying the pair. [Crafting-trip receipts](../validation.crafting-trips.mac.json)

The earlier Mac run held the helmet and ham bat together at day-six dusk and collected the three living logs opportunistically on day three. The golden pickaxe followed on day-seven dusk. Wilson finished day eight alive and reached day-nine dawn at full health with four of the five requested inventory items. The remaining luxury axe needed two more nuggets. Two clean saves allowed planner corrections on the same Wilson. [Handoff](HANDOFF.md) · [Native receipts and final inventory](../validation.cave-prep.mac.json)
