-- Commands run against mutable client replicas. Dispatch never mutates those
-- replicas, so a successful result must wait for independent game evidence.
local C = TEST_CONTEXT
local G, exchange = C.G, C.exchange
local player = G.ThePlayer
local controller = player.components.playercontroller
local inv = player.replica.inventory
local items, equips, overflow, nearby = {}, {}, {}, {}
local busy, hunger, health = false, 40, 150
local force_inspect = false
local can_target, filter_attack = true, false
local dispatched, used, built, placed, buffered = {}, {}, {}, {}, {}

local function entity(id, prefab, x, z)
    local item = {GUID = id, prefab = prefab, replica = {}, tags = {}, valid = true, visible = true, x = x or 0, z = z or 0}
    item.IsValid = function(self) return self.valid end
    item.HasTag = function(self, tag) return self.tags[tag] == true end
    item.entity = {IsVisible = function() return item.visible end}
    item.Transform = {GetWorldPosition = function() return item.x, 0, item.z end}
    item.GetPosition = function() return {x = item.x, y = 0, z = item.z} end
    item.count = 1
    item.replica.stackable = {StackSize = function() return item.count end}
    G.Ents[id] = item
    return item
end

G.ACTIONS = {}
for index, name in ipairs({"PICK", "PICKUP", "CHOP", "MINE", "DIG", "ATTACK", "EQUIP", "EAT", "WALKTO", "BUILD", "LOOKAT"}) do
    G.ACTIONS[name] = {id = name, code = index}
end
G.ACTIONS.ATTACK.canforce = true
G.EQUIPSLOTS = {HANDS = "hands", BODY = "body", HEAD = "head"}
G.CONTROL_PRIMARY = 1
G.RPC = {LeftClick = 1}
G.Vector3 = function(x, y, z) return {x = x, y = y, z = z} end
G.BufferedAction = function(doer, target, action, item, point)
    return {doer = doer, target = target, action = action, invobject = item, pos = point}
end
G.CanEntitySeeTarget = function(_, target) return target.visible end
G.IsEntityDead = function(target) return target.tags.dead == true end
G.SendRPCToServer = function() end
G.TheSim.FindEntities = function() return nearby end
player.GetDistanceSqToInst = function(_, target) return target.x ^ 2 + target.z ^ 2 end
player.GetPosition = function() return G.Vector3(0, 0, 0) end
player.LightWatcher = {IsInLight = function() return true end, GetLightValue = function() return 1 end}
player.replica.hunger = {GetCurrent = function() return hunger end, GetPercent = function() return hunger / 150 end}
player.replica.health = {GetCurrent = function() return health end, GetPercent = function() return health / 150 end}
player.replica.combat = {CanTarget = function() return can_target end}
controller.IsBusy = function() return busy end
controller.ismastersim = true
controller.ClearActionHold = function() end
controller.DoAction = function(_, action) dispatched[#dispatched + 1] = action end
controller.OnLeftUp = function() end
controller.RemoteStopAllControls = function() end
controller.RemoteStopWalking = function() end
controller.remote_controls = {}
inv.GetItems = function() return items end
inv.GetEquips = function() return equips end
inv.GetEquippedItem = function(_, slot) return equips[slot] end
inv.GetOverflowContainer = function() return {GetItems = function() return overflow end} end
inv.UseItemFromInvTile = function(_, item) used[#used + 1] = item end
player.components.playeractionpicker = {
    GetInventoryActions = function(_, item)
        local edible = item.prefab == "carrot" or item.prefab == "butterflywings" or item.prefab == "butter"
        return {{action = edible and G.ACTIONS.EAT or G.ACTIONS.EQUIP}}
    end,
    GetLeftClickActions = function(_, _, target)
        if force_inspect then return {{action = G.ACTIONS.LOOKAT, target = target}} end
        return target.action and {{action = G.ACTIONS[target.action], target = target}} or {}
    end,
    GetRightClickActions = function(_, _, target)
        return target.right_action and {{action = G.ACTIONS[target.right_action], target = target}} or {}
    end,
    GetSceneActions = function(_, target, right)
        local name = right and target.right_action or target.action
        return name and {{action = G.ACTIONS[name], target = target}} or {}
    end,
    GetEquippedItemActions = function(_, target, _, right)
        local name = right and target.right_action or target.action
        if name == "ATTACK" then return {} end -- Combat is not an equipped-tool action.
        return name and {{action = G.ACTIONS[name], target = target}} or {}
    end,
    SortActionList = function(_, actions, target)
        if filter_attack then return {} end
        return {{action = actions[1], target = target}}
    end,
}

G.AllRecipes = {
    torch = {name = "torch", product = "torch", ingredients = {{type = "cutgrass", amount = 2}, {type = "twigs", amount = 2}}, level = {}},
    researchlab = {name = "researchlab", product = "researchlab", placer = "researchlab_placer", ingredients = {}, level = {}},
}
G.CanPrototypeRecipe = function() return true end
G.RoundBiasedUp = function(value) return math.floor(value + 0.5) end
local builder = {
    KnowsRecipe = function() return true end,
    HasIngredients = function() return true end,
    CanLearn = function() return true end,
    GetTechTrees = function() return {} end,
    IngredientMod = function() return 1 end,
    IsBusy = function() return false end,
    IsBuildBuffered = function(_, name) return buffered[name] == true end,
    CanBuildAtPoint = function() return true end,
    BufferBuild = function(_, name) built[#built + 1] = "buffer:" .. name end,
    MakeRecipeFromMenu = function(_, recipe) built[#built + 1] = recipe.name end,
    MakeRecipeAtPoint = function(_, recipe, point) placed[#placed + 1] = {recipe = recipe.name, point = point} end,
}
player.replica.builder = builder

local function result(packet, id)
    for _, entry in ipairs(packet.results) do
        if entry.id == id then return entry end
    end
end

local function pending(id)
    local packet = exchange(nil)
    assert(not result(packet, id), id .. " completed without independent replica evidence")
    assert(not packet.observation.observation_failed, packet.observation.last_error)
    return packet
end

local torch = entity(2001, "torch")
torch.replica.equippable = {EquipSlot = function() return "hands" end}
local carrot = entity(2002, "carrot")
carrot.count = 2
items[1], items[2] = torch, carrot

-- Replayed commands must never trigger a second inventory action. Merely
-- reaching the game inventory API must not count as equipment confirmation.
local equip = {id = "equip-proof", verb = "equip", args = {item_id = "2001"}}
exchange(equip)
pending(equip.id)
exchange(equip)
assert(#used == 1, "Duplicate equipment command dispatched twice")
items[1], equips.hands = nil, torch
local packet = exchange(nil)
assert(result(packet, equip.id).status == "succeeded", "Equipped replica identity must complete the command")

-- Stack consumption alone is insufficient: an unrelated drop or inventory
-- move must not report an eating success without the hunger change.
local eat = {id = "eat-proof", verb = "eat", args = {item_id = "2002"}}
exchange(eat)
assert(#used == 2)
pending(eat.id)
carrot.count = 1
pending(eat.id)
hunger = 52.5
packet = exchange(nil)
assert(result(packet, eat.id).status == "succeeded")

-- A craft request is not completion; there must be a newly replicated output.
local craft = {id = "craft-proof", verb = "craft", args = {recipe = "torch"}}
exchange(craft)
assert(built[#built] == "torch", "Craft did not use the native builder")
pending(craft.id)
exchange(craft)
assert(#built == 1, "Duplicate craft command spent ingredients twice")
items[3] = entity(2003, "torch")
packet = exchange(nil)
assert(result(packet, craft.id).status == "succeeded")

-- Contents of an equipped backpack and equipped tools contribute to totals.
local grass = entity(2004, "cutgrass")
grass.count = 7
overflow[1] = grass
packet = exchange(nil)
assert(packet.observation.inventory.counts.cutgrass == 7)
assert(packet.observation.inventory.counts.torch == 2)

-- Work runs through the native action picker, waits through busy animation,
-- and completes only when the client's workable tag changes.
local axe = entity(2005, "axe")
axe.replica.equippable = {EquipSlot = function() return "hands" end}
items[1], equips.hands = torch, axe
local tree = entity(2006, "evergreen", 3, 0)
tree.action, tree.tags.CHOP_workable = "CHOP", true
nearby = {tree}
exchange({id = "work-proof", verb = "work", args = {target_id = "2006"}})
assert(#dispatched == 1, "Work did not dispatch the picked native action")
busy = true
for _ = 1, 8 do pending("work-proof") end
assert(#dispatched == 1, "Work repeated during its busy animation")
busy = false
C.advance(2)
pending("work-proof")
assert(#dispatched == 2, "Work did not continue after the first stroke")
tree.tags.CHOP_workable, tree.tags.stump, tree.tags.DIG_workable = nil, true, true
tree.action, tree.right_action = nil, "DIG"
packet = exchange(nil)
assert(result(packet, "work-proof").status == "succeeded")

-- Placement waits for the native buffered recipe and a NEW structure, so an
-- existing lab beside the intended site cannot manufacture false success.
local previous_lab = entity(2007, "researchlab", 5, 0)
nearby = {previous_lab}
exchange({id = "structure-proof", verb = "craft", args = {recipe = "researchlab", x = 4, z = 0}})
assert(built[#built] == "buffer:researchlab")
pending("structure-proof")
assert(#placed == 0, "Placement ran before the native recipe was buffered")
buffered.researchlab = true
pending("structure-proof")
assert(#placed == 1)
pending("structure-proof")
nearby[#nearby + 1] = entity(2008, "researchlab", 4, 0)
packet = exchange(nil)
assert(result(packet, "structure-proof").status == "succeeded")

-- Unsupported attacks fail before any native action is dispatched.
local pig = entity(2010, "pigman", 2, 2)
pig.action = "ATTACK"
nearby = {pig}
local before = #dispatched
exchange({id = "unsafe-target", verb = "attack", args = {target_id = "2010"}})
packet = exchange(nil)
assert(result(packet, "unsafe-target").status == "failed")
assert(#dispatched == before, "Unsupported combat target reached native action dispatch")

-- Neither a missing boulder nor a vanished spider proves a successful outcome.
local rock = entity(2011, "rock2", 3, 0)
rock.action, rock.tags.MINE_workable = "MINE", true
nearby = {rock}
exchange({id = "unconfirmed-work", verb = "work", args = {target_id = "2011"}})
rock.valid = false
nearby = {}
pending("unconfirmed-work")
exchange({id = "cancel-unconfirmed", verb = "stop", args = {}})
exchange(nil)
local spider = entity(2012, "spider", 3, 0)
spider.replica.combat = {}
spider.action, spider.tags.hostile = "ATTACK", true
nearby = {spider}
exchange({id = "unconfirmed-kill", verb = "attack", args = {target_id = "2012"}})
pending("unconfirmed-kill")
spider.valid = false
nearby = {}
packet = exchange(nil)
assert(result(packet, "unconfirmed-kill").status == "failed")
spider = entity(2013, "spider", 3, 0)
spider.replica.combat = {}
spider.action, spider.tags.hostile = "ATTACK", true
nearby = {spider}
exchange({id = "kill-proof", verb = "attack", args = {target_id = "2013"}})
pending("kill-proof")
spider.tags.isdead = true
packet = exchange(nil)
assert(result(packet, "kill-proof").status == "succeeded")

-- The real native picker constructs ATTACK separately from equipped-tool
-- actions. Respect both combat replica eligibility and picker action filters.
local guarded_spider = entity(2015, "spider", 3, 0)
guarded_spider.action, guarded_spider.tags.hostile = "ATTACK", true
guarded_spider.replica.combat = {}
nearby = {guarded_spider}
before, can_target = #dispatched, false
exchange({id = "ineligible-spider", verb = "attack", args = {target_id = "2015"}})
packet = exchange(nil)
assert(result(packet, "ineligible-spider").status == "failed")
assert(#dispatched == before, "Combat replica rejected target but attack was dispatched")
can_target, filter_attack = true, true
exchange({id = "filtered-spider", verb = "attack", args = {target_id = "2015"}})
packet = exchange(nil)
assert(result(packet, "filtered-spider").status == "failed")
assert(#dispatched == before, "Native action filter rejected attack but it was dispatched")
filter_attack, force_inspect = false, true
packet = exchange(nil)
assert(packet.observation.threats[1].attackable, "Axe-equipped ordinary spider attack was not observable")
exchange({id = "axe-spider-native", verb = "attack", args = {target_id = "2015"}})
pending("axe-spider-native")
assert(#dispatched == before + 1 and dispatched[#dispatched].action == G.ACTIONS.ATTACK)
guarded_spider.tags.isdead = true
packet = exchange(nil)
assert(result(packet, "axe-spider-native").status == "succeeded")
force_inspect = false

-- A falling-health interruption prevents another repeat stroke even when the
-- current target remains valid and the native action would still be available.
local hazardous_tree = entity(2014, "evergreen", 3, 0)
hazardous_tree.action, hazardous_tree.tags.CHOP_workable = "CHOP", true
nearby = {hazardous_tree}
exchange({id = "health-interruption", verb = "work", args = {target_id = "2014"}})
before = #dispatched
health = 100
C.advance(1)
packet = exchange(nil)
assert(result(packet, "health-interruption").status == "failed")
assert(#dispatched == before, "Work repeated after significant health loss")
health = 150

-- An acknowledged but unfulfilled craft must time out, and stop must cancel
-- pending work even when no new observation satisfies its completion rule.
exchange({id = "craft-timeout", verb = "craft", args = {recipe = "torch"}})
pending("craft-timeout")
C.advance(46)
packet = exchange(nil)
assert(result(packet, "craft-timeout").status == "failed")
exchange({id = "craft-cancel", verb = "craft", args = {recipe = "torch"}})
exchange({id = "cancel-proof", verb = "stop", args = {}})
packet = exchange(nil)
assert(result(packet, "craft-cancel").status == "cancelled")
assert(result(packet, "cancel-proof").status == "succeeded")

-- A physical force-inspect key can make the mouse wrapper offer LOOKAT. Typed
-- harvesting must still use the native scene action and clear input modifiers
-- in the actual non-predicted client RPC, without changing game settings.
local tuft = entity(2020, "grass", 2, 0)
tuft.action = "PICK"
nearby, force_inspect = {tuft}, true
assert(player.components.playeractionpicker:GetLeftClickActions(nil, tuft)[1].action == G.ACTIONS.LOOKAT)
packet = exchange(nil)
assert(#packet.observation.targets == 1, "Physical force-inspect hid the typed harvest target")
assert(packet.observation.targets[1].action == "PICK")
local rpcs = {}
G.SendRPCToServer = function(...) rpcs[#rpcs + 1] = {...} end
controller.ismastersim = false
controller.GetPlatformRelativePosition = function(_, x, z) return nil, x, z end
controller.EncodeControlMods = function() return 16 end -- Physical force-inspect bit.
controller.DoAction = function(_, action)
    dispatched[#dispatched + 1] = action
    if action.non_preview_cb then action.non_preview_cb() end
end
exchange({id = "inspect-independent-harvest", verb = "harvest", args = {target_id = "2020"}})
assert(dispatched[#dispatched].action == G.ACTIONS.PICK, "Typed harvest dispatched inspection")
assert(#rpcs == 1 and rpcs[1][1] == G.RPC.LeftClick)
assert(rpcs[1][2] == G.ACTIONS.PICK.code)
assert(rpcs[1][7] == 0, "Physical keyboard modifiers leaked into the typed action RPC")
pending("inspect-independent-harvest")
grass.count = grass.count + 1
packet = exchange(nil)
assert(result(packet, "inspect-independent-harvest").status == "succeeded")
controller.ismastersim, force_inspect = true, false

-- Aggressive birds and a neutral creature currently targeting this survivor
-- must appear as threats even when they do not carry the generic hostile tag.
local tallbird = entity(2021, "tallbird", 5, 0)
local angry_pig = entity(2022, "pigman", 6, 0)
angry_pig.replica.combat = {GetTarget = function() return player end}
local peaceful_pig = entity(2023, "pigman", 7, 0)
peaceful_pig.replica.combat = {GetTarget = function() return nil end}
nearby = {tallbird, angry_pig, peaceful_pig}
packet = exchange(nil)
local threats = {}
for _, threat in ipairs(packet.observation.threats) do threats[threat.target_id] = true end
assert(threats["2021"], "Tallbird was not exposed as a nearby threat")
assert(threats["2022"], "Enemy currently targeting the survivor was not exposed as a threat")
assert(not threats["2023"], "Neutral non-attacking creature was treated as hostile")

-- A visible den is a hunt landmark, not an automatic combat target or hidden
-- map query. Distant and occluded dens must not appear in observations.
local den = entity(2030, "spiderden", 12, 0)
local hidden_den = entity(2031, "spiderden", 10, 0)
hidden_den.visible = false
local distant_den = entity(2032, "spiderden", 36, 0)
nearby = {den, hidden_den, distant_den}
packet = exchange(nil)
assert(#packet.observation.structures == 1)
assert(packet.observation.structures[1].target_id == "2030")
assert(packet.observation.structures[1].prefab == "spiderden")
assert(#packet.observation.targets == 0, "Den was exposed as an actionable harvest/work target")
before = #dispatched
exchange({id = "reject-den-attack", verb = "attack", args = {target_id = "2030"}})
packet = exchange(nil)
assert(result(packet, "reject-den-attack").status == "failed")
assert(#dispatched == before, "Den landmark became an automatic combat target")

-- Juicy bushes drop fruit instead of putting it in inventory. PICK and the
-- arrival of new ground drops cannot complete harvest. Ignore older fruit,
-- wait through animation, issue one native PICKUP, and confirm inventory gain.
local juicy_bush = entity(2040, "berrybush_juicy", 2, 0)
juicy_bush.action = "PICK"
local old_fruit = entity(2041, "berries_juicy", 2, 0)
old_fruit.action = "PICKUP"
nearby = {juicy_bush, old_fruit}
packet = exchange(nil)
assert(packet.observation.targets[1].product == "berries_juicy")
local juicy_command = {id = "juicy-harvest", verb = "harvest", args = {target_id = "2040"}}
before = #dispatched
exchange(juicy_command)
assert(#dispatched == before + 1 and dispatched[#dispatched].action == G.ACTIONS.PICK)
pending(juicy_command.id)
juicy_bush.action = nil
pending(juicy_command.id)
assert(#dispatched == before + 1, "Old fruit was mistaken for the bush's new drops")
local new_fruit = entity(2042, "berries_juicy", 2, 0)
new_fruit.action = "PICKUP"
nearby[#nearby + 1] = new_fruit
busy = true
pending(juicy_command.id)
assert(#dispatched == before + 1, "Fruit pickup interrupted the bush animation")
busy = false
pending(juicy_command.id)
assert(#dispatched == before + 2 and dispatched[#dispatched].action == G.ACTIONS.PICKUP)
assert(dispatched[#dispatched].target == new_fruit, "Pickup did not target the newly observed fruit")
exchange(juicy_command)
pending(juicy_command.id)
assert(#dispatched == before + 2, "Duplicate delivery repeated the fruit pickup")
items[4] = new_fruit
new_fruit.tags.INLIMBO = true
packet = exchange(nil)
assert(result(packet, juicy_command.id).status == "succeeded")
assert(result(packet, juicy_command.id).result.gained == 1)

-- Stop between the two phases prevents any later automatic fruit pickup.
juicy_bush.action = "PICK"
nearby = {juicy_bush}
exchange({id = "juicy-cancel", verb = "harvest", args = {target_id = "2040"}})
exchange({id = "stop-juicy", verb = "stop", args = {}})
before = #dispatched
juicy_bush.action = nil
local cancelled_fruit = entity(2043, "berries_juicy", 2, 0)
cancelled_fruit.action = "PICKUP"
nearby[#nearby + 1] = cancelled_fruit
packet = exchange(nil)
assert(result(packet, "juicy-cancel").status == "cancelled")
assert(#dispatched == before, "Cancelled harvest resumed to pick up fruit")

-- Health loss stops the intermediate waiting phase before another action.
juicy_bush.action = "PICK"
nearby = {juicy_bush}
exchange({id = "juicy-unsafe", verb = "harvest", args = {target_id = "2040"}})
before = #dispatched
health = 100
packet = exchange(nil)
assert(result(packet, "juicy-unsafe").status == "failed")
assert(#dispatched == before, "Juicy harvest continued after serious damage")
health = 150

-- Equipping body armor may leave a backpack on the ground. Recover it through
-- native PICKUP and accept the replicated equipped slot as inventory evidence.
local dropped_pack = entity(2050, "backpack", 2, 0)
dropped_pack.action = "PICKUP"
dropped_pack.replica.equippable = {EquipSlot = function() return "body" end}
nearby = {dropped_pack}
packet = exchange(nil)
assert(#packet.observation.targets == 1 and packet.observation.targets[1].product == "backpack")
before = #dispatched
exchange({id = "recover-backpack", verb = "harvest", args = {target_id = "2050"}})
assert(#dispatched == before + 1 and dispatched[#dispatched].action == G.ACTIONS.PICKUP)
pending("recover-backpack")
equips.body = dropped_pack
dropped_pack.tags.INLIMBO = true
packet = exchange(nil)
assert(result(packet, "recover-backpack").status == "succeeded")
assert(result(packet, "recover-backpack").result.gained == 1)
assert(packet.observation.inventory.equipped.body.item_id == "2050")
assert(packet.observation.inventory.counts.backpack == 1)

-- A butterfly is a visible hunting target, never a danger merely because it
-- can be attacked. Explicit neutral-target attacks use only FORCE_ATTACK in
-- the native mouse RPC; physical inspection modifiers remain excluded.
local butterfly = entity(2060, "butterfly", 0.5, 0)
butterfly.replica.combat = {}
butterfly.action = "ATTACK"
nearby = {butterfly}
packet = exchange(nil)
assert(#packet.observation.threats == 0)
assert(packet.observation.targets[1].prefab == "butterfly" and packet.observation.targets[1].attackable)
health, controller.ismastersim, force_inspect = 7, false, true
local rpc_before = #rpcs
exchange({id = "butterfly-kill", verb = "attack", args = {target_id = "2060"}})
pending("butterfly-kill")
assert(#rpcs == rpc_before + 1 and rpcs[#rpcs][2] == G.ACTIONS.ATTACK.code)
assert(rpcs[#rpcs][7] == 2, "Neutral butterfly requires native explicit force-attack, without inspect modifiers")
assert(rpcs[#rpcs][8] == true, "Non-predicted attack must retain the native noforce argument")
butterfly.tags.isdead = true
packet = exchange(nil)
assert(result(packet, "butterfly-kill").status == "succeeded")
assert(result(packet, "butterfly-kill").result.prefab == "butterfly")
controller.ismastersim, force_inspect = true, false

-- Disappearance or wings alone cannot substitute for observed target death.
local escaping_butterfly = entity(2061, "butterfly", 0.5, 0)
escaping_butterfly.replica.combat = {}
escaping_butterfly.action = "ATTACK"
nearby = {escaping_butterfly}
exchange({id = "butterfly-unconfirmed", verb = "attack", args = {target_id = "2061"}})
escaping_butterfly.valid = false
local wings = entity(2062, "butterflywings", 3, 0)
wings.action = "PICKUP"
nearby = {wings}
packet = exchange(nil)
assert(result(packet, "butterfly-unconfirmed").status == "failed")
assert(packet.observation.targets[1].product == "butterflywings")
exchange({id = "wings-pickup", verb = "harvest", args = {target_id = "2062"}})
pending("wings-pickup")
items[5], wings.tags.INLIMBO = wings, true
packet = exchange(nil)
assert(result(packet, "wings-pickup").status == "succeeded")
local edible_wings = false
for _, item in ipairs(packet.observation.inventory.items) do
    if item.prefab == "butterflywings" then edible_wings = item.can_eat end
end
assert(edible_wings, "Wings did not expose their native eating action")
hunger = 150
exchange({id = "wings-healing", verb = "eat", args = {item_id = "2062"}})
pending("wings-healing")
items[5] = nil
pending("wings-healing")
health = 15
packet = exchange(nil)
assert(result(packet, "wings-healing").status == "succeeded")
assert(result(packet, "wings-healing").result.health_before == 7)
assert(result(packet, "wings-healing").result.health_after == 15)

-- Harmless butterfly recovery remains available at low positive health, but
-- never after death and never lowers the separate spider combat precondition.
-- A rare butter drop remains native edible loot.
local live_butterfly = entity(2063, "butterfly", 3, 0)
live_butterfly.replica.combat = {}
live_butterfly.action = "ATTACK"
nearby = {live_butterfly}
health, before = 0, #dispatched
exchange({id = "butterfly-low-health", verb = "attack", args = {target_id = "2063"}})
packet = exchange(nil)
assert(result(packet, "butterfly-low-health").status == "failed" and #dispatched == before)
health = 60
guarded_spider.tags.isdead = nil
nearby = {guarded_spider}
exchange({id = "spider-still-needs-health", verb = "attack", args = {target_id = "2015"}})
packet = exchange(nil)
assert(result(packet, "spider-still-needs-health").status == "failed" and #dispatched == before)
health = 80
exchange({id = "spider-retains-low-health-stop", verb = "attack", args = {target_id = "2015"}})
before, health = #dispatched, 60
packet = exchange(nil)
assert(result(packet, "spider-retains-low-health-stop").status == "failed" and #dispatched == before)
local butter = entity(2064, "butter", 3, 0)
butter.action = "PICKUP"
nearby = {butter}
packet = exchange(nil)
assert(packet.observation.targets[1].product == "butter")
items[6] = butter
butter.tags.INLIMBO = true
packet = exchange(nil)
local edible_butter = false
for _, item in ipairs(packet.observation.inventory.items) do
    if item.prefab == "butter" then edible_butter = item.can_eat end
end
assert(edible_butter)
health = 150

-- A moving butterfly escapes a maximum-range axe swing during native windup.
-- Approach observed passable ground before attacking the exact target. The
-- dispatch mock never changes positions or health: those remain fresh inputs.
local hunting_target = entity(2070, "butterfly", 3, 0)
hunting_target.replica.combat, hunting_target.action = {}, "ATTACK"
local player_tags = {}
player.HasTag = function(_, tag) return player_tags[tag] == true end
local passable, revealed = true, true
G.TheWorld = {Map = {IsPassableAtPoint = function() return passable end}}
player.CanSeePointOnMiniMap = function() return revealed end
nearby, controller.ismastersim, health = {hunting_target}, false, 7
before = #dispatched
exchange({id = "butterfly-close-approach", verb = "attack", args = {target_id = "2070"}})
assert(#dispatched == before + 1 and dispatched[#dispatched].action == G.ACTIONS.WALKTO)
assert(dispatched[#dispatched].target == nil, "Approach must be an ordinary ground walk, not an attack")
assert(rpcs[#rpcs][5] == nil and rpcs[#rpcs][7] == 0)
player_tags.moving = true
hunting_target.x = 4.25
pending("butterfly-close-approach")
hunting_target.x = 5.5
pending("butterfly-close-approach")
assert(dispatched[#dispatched].action == G.ACTIONS.WALKTO)
assert(dispatched[#dispatched].pos.x > hunting_target.x, "Walking did not lead the observed prey motion")
assert(dispatched[#dispatched].pos.x <= hunting_target.x + 3.6)
hunting_target.x = 0.5
pending("butterfly-close-approach")
assert(dispatched[#dispatched].action == G.ACTIONS.ATTACK and dispatched[#dispatched].target == hunting_target)
before, player_tags.attack, player_tags.moving = #dispatched, true, false
hunting_target.x = 3
for _ = 1, 5 do packet = pending("butterfly-close-approach") end
assert(#dispatched == before, "Native attack windup was interrupted because it was not busy")
assert(packet.observation.player.attacking and not packet.observation.player.busy)
hunting_target.tags.isdead = true
packet = exchange(nil)
assert(result(packet, "butterfly-close-approach").status == "succeeded")
player_tags.attack, hunting_target.tags.isdead = false, nil

-- Close pursuit cannot cross unknown or impassable terrain, and cancelling
-- the command must release its walking phase without another attack.
passable, before = false, #dispatched
exchange({id = "butterfly-blocked-ground", verb = "attack", args = {target_id = "2070"}})
packet = exchange(nil)
assert(result(packet, "butterfly-blocked-ground").status == "failed" and #dispatched == before)
passable, revealed = true, false
exchange({id = "butterfly-unknown-ground", verb = "attack", args = {target_id = "2070"}})
packet = exchange(nil)
assert(result(packet, "butterfly-unknown-ground").status == "failed" and #dispatched == before)
revealed = true
exchange({id = "butterfly-approach-cancel", verb = "attack", args = {target_id = "2070"}})
exchange({id = "cancel-butterfly-approach", verb = "stop", args = {}})
before = #dispatched
hunting_target.x = 0.5
packet = exchange(nil)
assert(result(packet, "butterfly-approach-cancel").status == "cancelled" and #dispatched == before)
hunting_target.x, health = 3, 60
exchange({id = "butterfly-approach-health", verb = "attack", args = {target_id = "2070"}})
before, health = #dispatched, 0
packet = exchange(nil)
assert(result(packet, "butterfly-approach-health").status == "failed" and #dispatched == before)
health = 60
exchange({id = "butterfly-approach-darkness", verb = "attack", args = {target_id = "2070"}})
before = #dispatched
player.IsInLight = function() return false end
packet = exchange(nil)
assert(result(packet, "butterfly-approach-darkness").status == "failed" and #dispatched == before)
player.IsInLight = nil
controller.ismastersim = true

-- Crawling horrors and terrorbeaks keep their hostile tag even when they are
-- harmless to this player. Use the prefab's client-native hostility predicate,
-- not numeric sanity thresholds, CanTarget, or the spider-only attack whitelist.
local shadow_hostile, shadow_target, shadow_queries = false, nil, 0
local crawling_horror = entity(2080, "crawlinghorror", 4, 0)
local terrorbeak = entity(2081, "terrorbeak", 5, 0)
for _, shadow in ipairs({crawling_horror, terrorbeak}) do
    shadow.tags.hostile, shadow.tags.shadowcreature = true, true
    shadow.replica.combat = {GetTarget = function() return shadow_target end}
    shadow.HostileToPlayerTest = function(_, observer)
        assert(observer == player, "Shadow hostility must be relative to the current player")
        shadow_queries = shadow_queries + 1
        return shadow_hostile
    end
end
local shadow_den = entity(2082, "spiderden", 6, 0)
shadow_den.tags.hostile = true
shadow_den.HostileToPlayerTest = function() error("Shadow exception must not change den hazards") end
nearby, can_target = {crawling_horror, terrorbeak, shadow_den, tallbird}, true
packet = exchange(nil)
assert(#packet.observation.threats == 2 and shadow_queries == 2,
    "Benign sanity shadows must not force retreat; dens and tallbirds must remain hazards")
assert(packet.observation.structures[1].prefab == "spiderden")
shadow_hostile = true -- Native predicate reports an aggressive sanity state.
packet = exchange(nil)
assert(#packet.observation.threats == 4, "Aggressive sanity shadows were hidden")
for _, threat in ipairs(packet.observation.threats) do
    if threat.prefab == "crawlinghorror" or threat.prefab == "terrorbeak" then
        assert(threat.attackable == false, "Shadow filtering broadened supported combat")
    end
end
shadow_hostile, shadow_target = false, player
packet = exchange(nil)
assert(#packet.observation.threats == 4, "Replicated targeting-player evidence must remain a threat")
shadow_target = nil
crawling_horror.tags.isdead, terrorbeak.tags.isdead, shadow_hostile = true, true, true
packet = exchange(nil)
assert(#packet.observation.threats == 2, "Dead shadows must not remain danger signals")
crawling_horror.tags.isdead = nil
before = #dispatched
exchange({id = "shadow-attack-still-unsupported", verb = "attack", args = {target_id = "2080"}})
packet = exchange(nil)
assert(result(packet, "shadow-attack-still-unsupported").status == "failed" and #dispatched == before)

-- Native backpack crafting with an occupied body slot produces a ground item.
-- Existing visible or owned backpacks cannot masquerade as this new output.
G.AllRecipes.backpack = {name = "backpack", product = "backpack", ingredients = {
    {type = "cutgrass", amount = 4}, {type = "twigs", amount = 4}}, level = {}}
local worn_armor = entity(2090, "armorwood")
worn_armor.replica.equippable = {EquipSlot = function() return "body" end}
equips.body = worn_armor
local old_ground_pack = entity(2091, "backpack", 2, 0)
old_ground_pack.action = "PICKUP"
local old_distant_pack = entity(2092, "backpack", 20, 0)
old_distant_pack.action = "PICKUP"
nearby = {old_ground_pack, old_distant_pack}
local ground_craft = {id = "backpack-ground-craft", verb = "craft", args = {recipe = "backpack"}}
local builds_before = #built
exchange(ground_craft)
assert(#built == builds_before + 1 and built[#built] == "backpack")
pending(ground_craft.id)
old_distant_pack.x = 1
pending(ground_craft.id)
exchange(ground_craft)
assert(#built == builds_before + 1, "Repeated ground-output craft spent materials twice")
local crafted_pack = entity(2093, "backpack", 2, 0)
crafted_pack.action, crafted_pack.visible = "PICKUP", false
crafted_pack.replica.equippable = {EquipSlot = function() return "body" end}
nearby[#nearby + 1] = crafted_pack
pending(ground_craft.id)
crafted_pack.visible, crafted_pack.x = true, 9
pending(ground_craft.id)
crafted_pack.x = 2
packet = exchange(nil)
local crafted_result = result(packet, ground_craft.id)
assert(crafted_result.status == "succeeded" and crafted_result.result.crafted_ground == true)
assert(crafted_result.result.target_id == "2093" and crafted_result.result.collected == false)
assert(crafted_result.result.gained == nil and packet.observation.inventory.counts.backpack == nil,
    "Ground crafting falsely reported an inventory gain")
assert(packet.observation.inventory.equipped.body.prefab == "armorwood")
exchange({id = "crafted-backpack-pickup", verb = "harvest", args = {target_id = "2093"}})
pending("crafted-backpack-pickup")
items[7], equips.body, crafted_pack.tags.INLIMBO = worn_armor, crafted_pack, true
packet = exchange(nil)
assert(result(packet, "crafted-backpack-pickup").status == "succeeded")
assert(result(packet, "crafted-backpack-pickup").result.gained == 1)
assert(packet.observation.inventory.equipped.body.item_id == "2093")

TEST_GAMEPLAY_PASSED = true
