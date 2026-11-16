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
    item.GetPhysicsRadius = function() return 0.5 end
    item.count = 1
    item.replica.stackable = {StackSize = function() return item.count end}
    G.Ents[id] = item
    return item
end

G.ACTIONS = {}
for index, name in ipairs({"PICK", "PICKUP", "CHOP", "MINE", "DIG", "HAMMER", "ATTACK", "EQUIP", "EAT", "WALKTO", "BUILD", "LOOKAT", "TOSS", "LIGHT", "UNEQUIP"}) do
    G.ACTIONS[name] = {id = name, code = index}
end
G.ACTIONS.ATTACK.canforce = true
G.EQUIPSLOTS = {HANDS = "hands", BODY = "body", HEAD = "head"}
G.CONTROL_PRIMARY = 1
G.CONTROL_SECONDARY = 2
G.RPC = {LeftClick = 1, RightClick = 2}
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
player.replica.combat = {CanTarget = function() return can_target end,
    GetAttackRangeWithWeapon = function() return 3 end, MinAttackPeriod = function() return 0.4 end,
    InCooldown = function() return false end}
controller.IsBusy = function() return busy end
controller.ismastersim = true
controller.ClearActionHold = function() end
controller.DoAction = function(_, action) dispatched[#dispatched + 1] = action end
controller.OnLeftUp = function() end
controller.OnRightClick = function() end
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
        for _, equipped in pairs(equips) do
            if equipped == item then return {{action = G.ACTIONS.UNEQUIP}} end
        end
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

-- Work dispatches once and lets the native held-action stategraph chain
-- strokes. The bridge heartbeat must not inject repeated work clicks.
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
assert(#dispatched == 1, "Work injected another click instead of retaining native held work")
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
local pig = entity(2010, "deerclops", 2, 2)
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

-- Positive low/falling health and nearby ordinary spiders no longer cancel
-- native work. The continuously supervised planner chooses whether to fight.
local hazardous_tree = entity(2014, "evergreen", 3, 0)
hazardous_tree.action, hazardous_tree.tags.CHOP_workable = "CHOP", true
nearby = {hazardous_tree}
exchange({id = "health-interruption", verb = "work", args = {target_id = "2014"}})
before = #dispatched
health = 20
C.advance(1)
packet = exchange(nil)
assert(not result(packet, "health-interruption"))
assert(#dispatched == before, "Work injected repeated clicks")
exchange({id = "stop-health-work", verb = "stop", args = {}})
exchange(nil)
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

-- Death stops the intermediate waiting phase before another action.
juicy_bush.action = "PICK"
nearby = {juicy_bush}
exchange({id = "juicy-unsafe", verb = "harvest", args = {target_id = "2040"}})
before = #dispatched
health = 0
packet = exchange(nil)
assert(result(packet, "juicy-unsafe").status == "failed")
assert(#dispatched == before, "Juicy harvest continued after death")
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
-- never after death. Ordinary combat also accepts a living low-health player.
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
exchange({id = "spider-positive-health", verb = "attack", args = {target_id = "2015"}})
packet = exchange(nil)
assert(not result(packet, "spider-positive-health") and #dispatched == before + 1)
before, health = #dispatched, 1
packet = exchange(nil)
assert(not result(packet, "spider-positive-health") and #dispatched == before)
exchange({id = "stop-low-health-combat", verb = "stop", args = {}})
exchange(nil)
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

-- Sustained work sends one native held control in either prediction branch.
-- A watchdog releases it without requiring another successful HTTP exchange.
do
    local stops = 0
    controller.ismastersim = false
    controller.RemoteStopAllControls = function()
        stops = stops + 1
        controller.remote_controls = {}
    end
    controller.DoAction = function(_, action)
        dispatched[#dispatched + 1] = action
        if action.non_preview_cb then action.non_preview_cb()
        elseif action.preview_cb then action.preview_cb() end
    end
    controller.CanLocomote = function() return true end
    local held_tree = entity(2100, "evergreen", 3, 0)
    held_tree.action, held_tree.tags.CHOP_workable = "CHOP", true
    nearby, equips.hands, health = {held_tree}, axe, 150
    before = #dispatched
    exchange({id = "native-held-work", verb = "work", args = {target_id = "2100"}})
    assert(rpcs[#rpcs][6] == false, "Work RPC released the button instead of chaining native strokes")
    assert(controller.remote_controls[G.CONTROL_PRIMARY] == 0)
    for _ = 1, 12 do pending("native-held-work") end
    assert(#dispatched == before + 1, "Heartbeat injected extra work actions")
    local before_stops = stops
    C.advance(6)
    C.watchdog()
    assert(stops > before_stops and controller.remote_controls[G.CONTROL_PRIMARY] == nil,
        "Unacknowledged work retained native controls outside the HTTP loop")
    packet = exchange(nil)
    assert(result(packet, "native-held-work").status == "failed")

    controller.locomotor = {Clear = function() end, Stop = function() end}
    exchange({id = "predicted-held-work", verb = "work", args = {target_id = "2100"}})
    assert(rpcs[#rpcs][6] == false and controller.remote_controls[G.CONTROL_PRIMARY] == 0,
        "Prediction preview callback did not preserve held control")
    exchange({id = "stop-held-work", verb = "stop", args = {}})
    packet = exchange(nil)
    assert(result(packet, "predicted-held-work").status == "cancelled")
    assert(controller.remote_controls[G.CONTROL_PRIMARY] == nil)
    before = #dispatched
    C.watchdog()
    assert(#dispatched == before, "Stopped work resumed in the watchdog")
    controller.locomotor = nil
end

-- A light's rendered radius is read from its replicated child, not fuel or
-- hidden server state. Carried/airborne torches never certify a workplace.
do
    local player_x, player_z = 0, 0
    player.Transform.GetWorldPosition = function() return player_x, 0, player_z end
    player.GetDistanceSqToInst = function(_, target) return (target.x - player_x)^2 + (target.z - player_z)^2 end
    player.IsInLight = function() return true end
    local night_survey_visible = false
    G.CanEntitySeePoint = function() return G.TheWorld.state.phase ~= "night" or night_survey_visible end
    player.player_classified = {}
    G.TheWorld.state = {cycles = 1, phase = "day", season = "autumn", time = 0.5}
    local active_skills = {}
    player.components.skilltreeupdater = {
        GetActivatedSkills = function() return active_skills end,
        IsActivated = function(_, skill) return active_skills[skill] == true end,
    }
    player.components.playeractionpicker.GetPointSpecialActions = function(_, point, item, right)
        assert(item == torch and right)
        return {{action = G.ACTIONS.TOSS, invobject = item, pos = point}}
    end
    local enabled, rendered_radius = true, 8
    local source = entity(2110, "campfire", 0, 0)
    local fx = entity(2111, "firefx_light", 0, 0)
    fx.Light = {IsEnabled = function() return enabled end, GetCalculatedRadius = function() return rendered_radius end}
    fx.entity.GetParent = function() return source end
    nearby = {source, fx}
    packet = exchange(nil)
    assert(packet.observation.lights[1].target_id == "2110")
    assert(packet.observation.lights[1].radius == 5.5 and packet.observation.lights[1].min_radius == 0)
    source.visible = false
    packet = exchange(nil)
    assert(#packet.observation.lights == 0, "Hidden light owner leaked into observations")
    source.visible = true

    local night_tree = entity(2112, "evergreen", 3, 0)
    night_tree.action, night_tree.tags.CHOP_workable = "CHOP", true
    nearby, equips.hands = {source, fx, night_tree}, axe
    G.TheWorld.state.phase = "night"
    exchange({id = "lit-night-work", verb = "work", args = {target_id = "2112"}})
    pending("lit-night-work")
    -- Losing the conservative light fringe interrupts before actual darkness;
    -- the local watchdog equips a carried spare without planner latency.
    torch.replica.inventoryitem = {classified = {percentused = {value = function() return 80 end}}}
    items[1] = torch
    rendered_radius = 2
    C.watchdog()
    C.watchdog()
    assert(used[#used] == torch, "Night work light loss did not equip emergency light locally")
    equips.hands, items[1] = torch, nil
    C.watchdog()
    packet = exchange(nil)
    assert(result(packet, "lit-night-work").status == "failed" and not packet.observation.player.restoring_light)
    rendered_radius = 8
    G.TheWorld.state.phase = "day"

    -- Ground-light success needs the same thrown torch, landed and lit.
    source, nearby = torch, {torch, fx}
    torch.tags.INLIMBO = true
    before = #dispatched
    exchange({id = "toss-no-skill", verb = "toss_torch", args = {x = 1, z = 0}})
    packet = exchange(nil)
    assert(result(packet, "toss-no-skill").status == "failed" and #dispatched == before)
    active_skills.wilson_torch_7 = true
    exchange({id = "toss-lit-proof", verb = "toss_torch", args = {x = 1, z = 0}})
    assert(dispatched[#dispatched].action == G.ACTIONS.TOSS)
    pending("toss-lit-proof")
    torch.tags.INLIMBO, torch.tags.activeprojectile, torch.tags.FX = nil, true, true
    torch.action, equips.hands, torch.x = "PICKUP", nil, 1
    packet = pending("toss-lit-proof")
    assert(#packet.observation.lights == 0, "Airborne torch certified stationary work light")
    torch.tags.activeprojectile, torch.tags.FX = nil, nil
    packet = exchange(nil)
    assert(result(packet, "toss-lit-proof").status == "succeeded")
    assert(packet.observation.targets[1].product == "torch", "Tossed torch cannot be recovered through ordinary pickup")
    assert(packet.observation.player.skills[1] == "wilson_torch_7")
    assert(packet.observation.adapter.version == "0.4.2" and packet.observation.player.movement_prediction == false)

    -- Ignition rejects flammable neighbours, hidden survey and nighttime,
    -- and returns out of the fire's damage zone before declaring success.
    local isolated = entity(2120, "evergreen", 5, 0)
    isolated.action, isolated.right_action = "CHOP", "LIGHT"
    isolated.tags.CHOP_workable, isolated.tags.canlight = true, true
    local neighbour = entity(2121, "grass", 9, 0)
    neighbour.tags.canlight = true
    equips.hands, torch.tags.INLIMBO = torch, true
    nearby = {isolated, neighbour}
    exchange({id = "ignite-dense", verb = "ignite", args = {target_id = "2120"}})
    packet = exchange(nil)
    assert(result(packet, "ignite-dense").status == "failed")
    nearby, revealed = {isolated}, false
    exchange({id = "ignite-unrevealed", verb = "ignite", args = {target_id = "2120"}})
    packet = exchange(nil)
    assert(result(packet, "ignite-unrevealed").status == "failed")
    revealed, G.TheWorld.state.phase = true, "night"
    exchange({id = "ignite-dark-survey", verb = "ignite", args = {target_id = "2120"}})
    packet = exchange(nil)
    assert(result(packet, "ignite-dark-survey").status == "failed")
    -- A fully currently illuminated night survey is valid without cached or
    -- hidden clearance. The equipped torch must still have usable fuel.
    night_survey_visible = true
    packet = exchange(nil)
    assert(packet.observation.targets[1].ignitable, "Fully visible night survey was rejected solely because it is night")
    night_survey_visible = false
    G.TheWorld.state.phase = "dusk"
    exchange({id = "isolated-light-proof", verb = "ignite", args = {target_id = "2120"}})
    assert(dispatched[#dispatched].action == G.ACTIONS.LIGHT)
    pending("isolated-light-proof")
    source, nearby, player_x = isolated, {isolated, fx}, 4
    isolated.tags.fire = true
    C.watchdog()
    assert(dispatched[#dispatched].action == G.ACTIONS.WALKTO and dispatched[#dispatched].pos.x == 0,
        "Ignition did not return along its witnessed approach before completion")
    pending("isolated-light-proof")
    player_x = 0
    packet = exchange(nil)
    assert(result(packet, "isolated-light-proof").status == "succeeded")
    assert(result(packet, "isolated-light-proof").result.retreated)
    assert(packet.observation.lights[1].min_radius == 3.5, "Burning tree omitted damaging inner clearance")
end

-- Stowing is a native UNEQUIP action, verified by retention in inventory.
-- Losing the equipment replica alone could be a drop and is insufficient.
do
    nearby = {}
    G.TheWorld.state.phase = "day"
    local reserve = entity(2200, "torch")
    reserve.replica.inventoryitem = {classified = {percentused = {value = function() return 100 end}}}
    equips.hands = reserve
    local before_used = #used
    exchange({id = "stow-proof", verb = "unequip", args = {item_id = "2200"}})
    assert(#used == before_used + 1 and used[#used] == reserve)
    pending("stow-proof")
    exchange({id = "stow-proof", verb = "unequip", args = {item_id = "2200"}})
    assert(#used == before_used + 1, "Duplicate UNEQUIP command dispatched twice")
    equips.hands = nil
    pending("stow-proof")
    items[10] = reserve
    packet = exchange(nil)
    assert(result(packet, "stow-proof").status == "succeeded" and result(packet, "stow-proof").result.retained)

    -- No caller can silently turn inventory stowing into dropping an item.
    items[10], equips.hands = nil, reserve
    inv.IsFull = function() return true end
    before_used = #used
    exchange({id = "stow-full", verb = "unequip", args = {item_id = "2200"}})
    packet = exchange(nil)
    assert(result(packet, "stow-full").status == "failed" and #used == before_used)
    inv.IsFull = function() return false end
    equips.hands, items[10] = nil, reserve

    -- Vanilla may autoequip a freshly crafted torch. Day/dusk reserve craft
    -- must stow it and wait for replica evidence before reporting success.
    exchange({id = "daylight-torch-craft", verb = "craft", args = {recipe = "torch"}})
    pending("daylight-torch-craft")
    local crafted = entity(2201, "torch")
    equips.hands = crafted
    local inventory_busy = true
    inv.classified = {IsBusy = function() return inventory_busy end}
    before_used = #used
    pending("daylight-torch-craft")
    assert(#used == before_used, "Post-craft stow dispatched while native inventory remained busy")
    inventory_busy = false
    packet = pending("daylight-torch-craft")
    assert(used[#used] == crafted, "Daylight crafting left its autoequipped torch burning")
    before_used = #used
    pending("daylight-torch-craft")
    assert(#used == before_used, "Stow retry ignored its bounded interval")
    C.advance(1)
    pending("daylight-torch-craft")
    assert(#used == before_used + 1 and used[#used] == crafted,
        "Ignored post-craft UNEQUIP was never retried against the same still-held torch")
    equips.hands, items[11] = nil, crafted
    packet = exchange(nil)
    assert(result(packet, "daylight-torch-craft").status == "succeeded")
    assert(result(packet, "daylight-torch-craft").result.stowed)
    inv.classified = nil

    G.TheWorld.state.phase = "dusk"
    exchange({id = "dusk-torch-craft", verb = "craft", args = {recipe = "torch"}})
    local dusk_torch = entity(2202, "torch")
    equips.hands = dusk_torch
    pending("dusk-torch-craft")
    assert(used[#used] == dusk_torch)
    equips.hands, items[12] = nil, dusk_torch
    packet = exchange(nil)
    assert(result(packet, "dusk-torch-craft").status == "succeeded" and result(packet, "dusk-torch-craft").result.stowed)

    local craft_calls = #built
    exchange({id = "stow-retry-limit", verb = "craft", args = {recipe = "torch"}})
    local stuck_torch = entity(2204, "torch")
    equips.hands = stuck_torch
    before_used = #used
    pending("stow-retry-limit")
    C.advance(1)
    pending("stow-retry-limit")
    C.advance(1)
    pending("stow-retry-limit")
    C.advance(1)
    packet = exchange(nil)
    assert(result(packet, "stow-retry-limit").status == "failed", "Ignored native stow retried indefinitely")
    assert(#used == before_used + 3 and #built == craft_calls + 1,
        "Stow retries either exceeded the bound or crafted another torch")
    equips.hands, items[13] = nil, stuck_torch

    -- With a useful tool already equipped, vanilla sends the new torch into
    -- inventory. Do not unequip or swap that tool merely to prepare a reserve.
    local retained_pickaxe = entity(2205, "pickaxe")
    equips.hands = retained_pickaxe
    before_used = #used
    exchange({id = "torch-behind-pickaxe", verb = "craft", args = {recipe = "torch"}})
    pending("torch-behind-pickaxe")
    items[14] = entity(2206, "torch")
    packet = exchange(nil)
    assert(result(packet, "torch-behind-pickaxe").status == "succeeded")
    assert(#used == before_used and equips.hands == retained_pickaxe,
        "Inventory torch crafting unequipped or swapped the existing pickaxe")
    assert(result(packet, "torch-behind-pickaxe").result.stowed == false)

    -- An ignored dusk stow must not deadlock when actual night arrives:
    -- retaining the now-needed light is legitimate craft completion.
    equips.hands = nil
    exchange({id = "torch-stow-crosses-night", verb = "craft", args = {recipe = "torch"}})
    local boundary_torch = entity(2207, "torch")
    equips.hands = boundary_torch
    pending("torch-stow-crosses-night")
    before_used = #used
    G.TheWorld.state.phase = "night"
    packet = exchange(nil)
    assert(result(packet, "torch-stow-crosses-night").status == "succeeded"
        and result(packet, "torch-stow-crosses-night").result.stowed == false)
    assert(#used == before_used and equips.hands == boundary_torch)
    equips.hands, items[15], G.TheWorld.state.phase = nil, boundary_torch, "dusk"

    exchange({id = "torch-stow-identity", verb = "craft", args = {recipe = "torch"}})
    local original_stow = entity(2208, "torch")
    equips.hands = original_stow
    pending("torch-stow-identity")
    before_used = #used
    equips.hands = entity(2209, "torch")
    items[16] = original_stow
    C.advance(1)
    packet = exchange(nil)
    assert(result(packet, "torch-stow-identity").status == "failed" and #used == before_used,
        "Stow retry operated on a different newly equipped torch")

    -- Imminent night alone neither blocks dusk work nor equips a torch.
    G.TheWorld.net = {components = {clock = {GetTimeUntilPhase = function() return 2 end}}}
    local dusk_tree = entity(2203, "evergreen", 3, 0)
    dusk_tree.action, dusk_tree.tags.CHOP_workable = "CHOP", true
    nearby, equips.hands = {dusk_tree}, axe
    exchange({id = "late-dusk-work", verb = "work", args = {target_id = "2203"}})
    pending("late-dusk-work")
    before_used, health = #used, 0
    C.watchdog()
    C.watchdog()
    packet = exchange(nil)
    assert(result(packet, "late-dusk-work").status == "failed")
    assert(#used == before_used, "Dusk interruption unnecessarily equipped a torch")
    health = 150
end

-- New combat runs on the local watchdog, counts observed swings rather than
-- invented hits, and dodges after two/six attempts or an intervening attacker.
do
    local px, pz = 0, 0
    player.Transform.GetWorldPosition = function() return px, 0, pz end
    player.GetDistanceSqToInst = function(_, e) return (e.x-px)^2 + (e.z-pz)^2 end
    player.IsInLight = function() return true end
    G.TheWorld.state.phase, equips.hands, health = "day", axe, 12
    passable, revealed = true, true
    local function enemy(id, prefab)
        local mob = entity(id, prefab, 2, 0)
        mob.action, mob.replica.combat = "ATTACK", {}
        return mob
    end
    local function finish_swing()
        player_tags.attack = true
        C.advance(0.1); C.watchdog()
        player_tags.attack = false
        C.advance(0.5); C.watchdog()
    end
    local bird = enemy(2300, "tallbird")
    nearby = {bird}
    exchange({id="kite-tallbird", verb="attack", args={target_id="2300"}})
    finish_swing()
    finish_swing()
    assert(dispatched[#dispatched].action == G.ACTIONS.WALKTO, "Tallbird did not dodge after two swings")
    packet = pending("kite-tallbird")
    local combat = packet.observation.active_command.combat
    assert(combat.attempts == 2 and combat.observed_swings == 2 and combat.dodges == 1 and combat.phase == "dodge")
    local dodge = dispatched[#dispatched].pos
    assert(dodge.x < px, "Dodge moved toward the enemy")
    px, pz = dodge.x, dodge.z
    C.watchdog()
    packet = pending("kite-tallbird")
    assert(packet.observation.active_command.combat.phase == "recover" or packet.observation.active_command.combat.phase == "approach")
    exchange({id="stop-bird",verb="stop",args={}})
    before = #dispatched
    C.watchdog()
    packet = exchange(nil)
    assert(result(packet,"kite-tallbird").status == "cancelled" and #dispatched == before)

    px, pz = 0, 0
    local beef = enemy(2301, "beefalo")
    nearby = {beef}
    exchange({id="kite-beefalo",verb="attack",args={target_id="2301"}})
    assert(rpcs[#rpcs][7] == 2, "Neutral beefalo did not use the native force-attack modifier")
    for _=1,6 do finish_swing() end
    packet = pending("kite-beefalo")
    combat = packet.observation.active_command.combat
    assert(combat.attempts == 6 and combat.observed_swings == 6 and combat.dodges == 1)
    assert(dispatched[#dispatched].action == G.ACTIONS.WALKTO)
    beef.tags.isdead = true
    packet = exchange(nil)
    assert(result(packet,"kite-beefalo").result.killed and result(packet,"kite-beefalo").result.prefab == "beefalo")

    local first, second = enemy(2302,"spider"), enemy(2303,"spider")
    second.x = -4
    nearby = {first,second}
    exchange({id="kite-spider-group",verb="attack",args={target_id="2302"}})
    finish_swing()
    packet = pending("kite-spider-group")
    assert(packet.observation.active_command.combat.attempts == 1 and packet.observation.active_command.combat.dodges == 1)
    local route = dispatched[#dispatched].pos
    local function segment_gap(mob, endpoint)
        local length2 = endpoint.x^2 + endpoint.z^2
        local along = math.max(0,math.min(1,(mob.x*endpoint.x + mob.z*endpoint.z)/length2))
        return math.sqrt((along*endpoint.x-mob.x)^2+(along*endpoint.z-mob.z)^2)
    end
    assert(segment_gap(first,route) >= 1.99 and segment_gap(second,route) >= 2.99,
        "Group dodge crossed an attacker while moving away from only its primary target")
    assert(math.sqrt((route.x-second.x)^2+(route.z-second.z)^2) >= 3,
        "Dodge ended beside the spider behind the player")
    exchange({id="stop-spiders",verb="stop",args={}}); exchange(nil)

    -- Encirclement has no route that improves every creature's clearance.
    -- Choose an observed gap with a better endpoint instead of cancelling.
    local west, north, south = enemy(2360,"hound"),enemy(2361,"spider_warrior"),enemy(2362,"firehound")
    west.x,north.x,north.z,south.x,south.z = -2,0,2,0,-2
    nearby = {first,west,north,south}
    exchange({id="combat-gap",verb="attack",args={target_id="2302"}})
    finish_swing()
    packet = pending("combat-gap")
    assert(packet.observation.active_command.combat.phase == "dodge")
    route = dispatched[#dispatched].pos
    for _,mob in ipairs(nearby) do
        assert(math.sqrt((route.x-mob.x)^2+(route.z-mob.z)^2) > 2.1,
            "Encirclement escape did not improve final group clearance")
    end
    exchange({id="stop-gap",verb="stop",args={}}); exchange(nil)

    for i,prefab in ipairs({"spider_warrior","hound","firehound","icehound","frog","pigman"}) do
        local mob = enemy(2370+i,prefab)
        nearby = {mob}
        local id = "ordinary-"..prefab
        exchange({id=id,verb="attack",args={target_id=tostring(mob.GUID)}})
        if prefab == "frog" or prefab == "pigman" then
            assert(rpcs[#rpcs][7] == 2, "Explicit neutral target requires native force-attack")
        end
        finish_swing()
        packet = pending(id)
        assert(packet.observation.active_command.combat.attempts == 1 and packet.observation.active_command.combat.dodges == 1)
        assert(packet.observation.mobs[1].attackable, "Supported defensive mob is not observable as attackable")
        mob.tags.isdead = true
        packet = exchange(nil)
        assert(result(packet,id).result.killed and result(packet,id).result.prefab == prefab)
    end

    nearby = {bird}
    bird.tags.attack = true
    exchange({id="dodge-visible-windup",verb="attack",args={target_id="2300"}})
    packet = pending("dodge-visible-windup")
    assert(packet.observation.active_command.combat.attempts == 0 and packet.observation.active_command.combat.dodges == 1)
    exchange({id="stop-windup",verb="stop",args={}}); exchange(nil)
    bird.tags.attack = nil
    exchange({id="combat-ghost",verb="attack",args={target_id="2300"}})
    player_tags.playerghost = true
    C.watchdog()
    packet = exchange(nil)
    assert(result(packet,"combat-ghost").status == "failed" and packet.lifecycle == "ghost")
    player_tags.playerghost = nil
    exchange({id="combat-telemetry",verb="attack",args={target_id="2300"}})
    C.advance(6); C.watchdog()
    packet = exchange(nil)
    assert(result(packet,"combat-telemetry").status == "failed" and result(packet,"combat-telemetry").error:find("acknowledging"))

    -- A native click without a replicated swing is never silently counted as
    -- damage or repeated forever. A vanished target is already covered above.
    exchange({id="combat-unaccepted",verb="attack",args={target_id="2300"}})
    C.advance(2.1); C.watchdog()
    packet = exchange(nil)
    assert(result(packet,"combat-unaccepted").status == "failed" and result(packet,"combat-unaccepted").result.observed_swings == 0)

    -- Night approach/dodge remains inside observed stationary light.
    G.TheWorld.state.phase = "night"
    local camp = entity(2304,"campfire",0,0)
    local light = entity(2305,"firefx_light",0,0)
    local enabled = true
    light.Light = {IsEnabled=function() return enabled end,GetCalculatedRadius=function() return 16 end}
    light.entity.GetParent = function() return camp end
    nearby = {camp,light,bird}
    exchange({id="night-combat-light",verb="attack",args={target_id="2300"}})
    pending("night-combat-light")
    enabled = false
    C.watchdog()
    packet = exchange(nil)
    assert(result(packet,"night-combat-light").status == "failed" and result(packet,"night-combat-light").error:find("light"))
    exchange({id="stop-light-restore",verb="stop",args={}}); exchange(nil)
    G.TheWorld.state.phase, health = "day", 150
end

-- Hammer repeats the native alternate control. Destruction and collection
-- remain separate evidence, with pigskin available to subsequent recipes.
do
    local hammer = entity(2310,"hammer")
    equips.hands = hammer
    local head = entity(2311,"pighead",2,0)
    head.action,head.tags.HAMMER_workable = "HAMMER",true
    nearby = {head}
    packet = exchange(nil)
    assert(packet.observation.targets[1].required_tool == "hammer")
    exchange({id="hammer-pighead",verb="work",args={target_id="2311"}})
    assert(rpcs[#rpcs][1] == G.RPC.RightClick and rpcs[#rpcs][7] == false)
    assert(controller.remote_controls[G.CONTROL_SECONDARY] == 0)
    head.valid = false
    local skin = entity(2312,"pigskin",2,0)
    skin.action = "PICKUP"
    nearby = {skin}
    packet = exchange(nil)
    assert(result(packet,"hammer-pighead").result.action == "HAMMER" and result(packet,"hammer-pighead").result.collected == false)
    exchange({id="collect-pigskin",verb="harvest",args={target_id="2312"}})
    pending("collect-pigskin")
    items[25],skin.tags.INLIMBO = skin,true
    packet = exchange(nil)
    assert(result(packet,"collect-pigskin").result.gained == 1)
    local meat = entity(2313,"meat",2,0)
    meat.action = "PICKUP"
    nearby = {meat}
    exchange({id="collect-meat",verb="harvest",args={target_id="2313"}})
    pending("collect-meat")
    items[26],meat.tags.INLIMBO = meat,true
    packet = exchange(nil)
    assert(result(packet,"collect-meat").result.gained == 1)
end

-- Each new inventory recipe uses the real builder contract, waits for output,
-- and still respects native ingredient/prototype availability.
do
    nearby = {}
    for i,name in ipairs({"hammer","boards","cutstone","transistor","hambat","footballhat"}) do
        G.AllRecipes[name] = {name=name,product=name,numtogive=1,ingredients={},level={SCIENCE=2}}
        local id = "craft-next-"..name
        exchange({id=id,verb="craft",args={recipe=name}})
        assert(built[#built] == name)
        pending(id)
        items[30+i] = entity(2330+i,name)
        packet = exchange(nil)
        assert(result(packet,id).status == "succeeded")
        assert(packet.observation.recipes[name].supported and packet.observation.recipes[name].amount == 1)
    end
    G.AllRecipes.researchlab2 = {name="researchlab2",product="researchlab2",placer="researchlab2_placer",ingredients={},level={SCIENCE=1}}
    exchange({id="alchemy-engine",verb="craft",args={recipe="researchlab2",x=4,z=0}})
    assert(built[#built] == "buffer:researchlab2")
    pending("alchemy-engine")
    buffered.researchlab2 = true
    pending("alchemy-engine")
    assert(placed[#placed].recipe == "researchlab2")
    nearby = {entity(2350,"researchlab2",4,0)}
    packet = exchange(nil)
    assert(result(packet,"alchemy-engine").status == "succeeded")
end

-- Recorded Mac tallbird failure: the third dodge moved ~0.775 units, a
-- hit stopped locomotion, and busy=false/moving=false then persisted until
-- timeout. Resume the same validated WALKTO after the hit animation clears.
do
    local px,pz = -109.97666168213,563.96606445312
    player.Transform.GetWorldPosition = function() return px,0,pz end
    player.GetDistanceSqToInst = function(_, e) return (e.x-px)^2+(e.z-pz)^2 end
    G.TheWorld.state.phase, equips.hands, health = "day",axe,120
    local bird = entity(2450,"tallbird",-109.99084472656,562.9365234375)
    bird.replica.combat,bird.action = {},"ATTACK"
    nearby = {bird}
    player_tags.moving,player_tags.attack = false,false
    exchange({id="resume-hit-dodge",verb="attack",args={target_id="2450"}})
    for _=1,2 do
        player_tags.attack = true
        C.advance(0.1); C.watchdog()
        player_tags.attack = false
        C.advance(0.5); C.watchdog()
    end
    local destination = dispatched[#dispatched].pos
    assert(dispatched[#dispatched].action == G.ACTIONS.WALKTO)
    before = #dispatched
    px,pz = -109.96598052979,564.74072265625
    busy,health,player_tags.moving = true,110,false
    C.advance(0.315); C.watchdog()
    assert(#dispatched == before, "Dodge resumed during the native hit animation")
    busy = false
    C.advance(0.212); C.watchdog()
    assert(#dispatched == before+1 and dispatched[#dispatched].action == G.ACTIONS.WALKTO,
        "Interrupted dodge waited for a buffered action erased by the hit state")
    assert(dispatched[#dispatched].pos.x == destination.x and dispatched[#dispatched].pos.z == destination.z,
        "Dodge resume changed the validated destination without replanning")
    before,player_tags.moving = #dispatched,true
    C.advance(0.6); C.watchdog()
    assert(#dispatched == before, "Dodge was resent while normal movement continued")
    px,pz = destination.x,destination.z
    C.watchdog()
    packet = pending("resume-hit-dodge")
    assert(packet.observation.active_command.combat.dodge_resumes == 1)
    assert(packet.observation.active_command.combat.phase ~= "dodge", "Actual arrival did not end the resumed dodge")
    exchange({id="stop-resumed-dodge",verb="stop",args={}})
    packet = exchange(nil)
    assert(result(packet,"resume-hit-dodge").status == "cancelled" and result(packet,"resume-hit-dodge").result.dodge_resumes == 1)

    -- A truly blocked route remains bounded: at most two resume attempts,
    -- original three-second dodge deadline, and no false arrival or kill.
    px,pz = -109.97666168213,563.96606445312
    player_tags.moving,bird.tags.attack = false,true
    exchange({id="bounded-dodge-resume",verb="attack",args={target_id="2450"}})
    before = #dispatched
    C.advance(0.6); C.watchdog()
    C.advance(0.6); C.watchdog()
    C.advance(0.6); C.watchdog()
    assert(#dispatched == before+2, "Dodge resume attempts were not bounded")
    C.advance(1.3); C.watchdog()
    packet = exchange(nil)
    assert(result(packet,"bounded-dodge-resume").status == "failed"
        and result(packet,"bounded-dodge-resume").result.dodge_resumes == 2
        and not result(packet,"bounded-dodge-resume").result.killed)

    exchange({id="cancel-interrupted-dodge",verb="attack",args={target_id="2450"}})
    busy = true
    C.advance(0.6); C.watchdog()
    exchange({id="manual-stop-dodge",verb="stop",args={}})
    before,busy = #dispatched,false
    C.advance(0.6); C.watchdog()
    packet = exchange(nil)
    assert(result(packet,"cancel-interrupted-dodge").status == "cancelled" and #dispatched == before)
    bird.tags.attack,health = nil,150
end

-- Moving intent alone cannot hide a collision stall. Keep the original
-- arrival radius and only watch resource approach, never native work swings.
do
    local px, pz = 0, 0
    player.Transform.GetWorldPosition = function() return px, 0, pz end
    player.GetDistanceSqToInst = function(_, target) return (target.x-px)^2+(target.z-pz)^2 end
    G.TheWorld.state.phase, nearby, equips.hands = "day", {}, axe
    local released = 0
    controller.RemoteStopAllControls = function() released = released + 1; controller.remote_controls = {} end
    player_tags.moving = true
    exchange({id="blocked-boulder-move",verb="move_to",args={x=10,z=0}})
    px = 8.834
    pending("blocked-boulder-move")
    local before_release = released
    for i=1,12 do
        px = 8.834 + (i % 2 == 0 and 0.02 or -0.02)
        pending("blocked-boulder-move")
    end
    C.advance(1.1)
    packet = exchange(nil)
    assert(result(packet,"blocked-boulder-move").status == "failed"
        and result(packet,"blocked-boulder-move").error:find("Movement stalled"))
    assert(released > before_release, "Obstructed movement retained native controls")
    assert(math.abs(10-px) > 1, "Regression fixture accidentally entered the arrival radius")

    -- A legitimate detour can move away from the destination. Displacement,
    -- rather than monotonically decreasing target distance, demonstrates progress.
    px,pz = 0,0
    exchange({id="detour-progress",verb="move_to",args={x=10,z=0}})
    for i=1,20 do
        px,pz = -i*0.3,i*0.3
        pending("detour-progress")
    end
    px,pz = 9.1,0
    packet = exchange(nil)
    assert(result(packet,"detour-progress").status == "succeeded")

    px,pz = 0,0
    local blocked_grass = entity(2400,"grass",4,0)
    blocked_grass.action = "PICK"
    nearby = {blocked_grass}
    exchange({id="blocked-harvest-approach",verb="harvest",args={target_id="2400"}})
    pending("blocked-harvest-approach")
    C.advance(4.1)
    packet = exchange(nil)
    assert(result(packet,"blocked-harvest-approach").status == "failed"
        and result(packet,"blocked-harvest-approach").error:find("Movement stalled"))

    local blocked_tree = entity(2401,"evergreen",4,0)
    blocked_tree.action,blocked_tree.tags.CHOP_workable = "CHOP",true
    nearby = {blocked_tree}
    exchange({id="blocked-work-approach",verb="work",args={target_id="2401"}})
    pending("blocked-work-approach")
    C.advance(4.1)
    packet = exchange(nil)
    assert(result(packet,"blocked-work-approach").status == "failed"
        and result(packet,"blocked-work-approach").error:find("Movement stalled"))

    exchange({id="stationary-work-not-stalled",verb="work",args={target_id="2401"}})
    player_tags.working = true
    for _=1,20 do pending("stationary-work-not-stalled") end
    exchange({id="stop-stationary-work",verb="stop",args={}})
    packet = exchange(nil)
    assert(result(packet,"stationary-work-not-stalled").status == "cancelled")
    player_tags.working = nil
    exchange({id="busy-harvest-not-stalled",verb="harvest",args={target_id="2400"}})
    busy = true
    for _=1,20 do pending("busy-harvest-not-stalled") end
    busy = false
    exchange({id="stop-busy-harvest",verb="stop",args={}})
    packet = exchange(nil)
    assert(result(packet,"busy-harvest-not-stalled").status == "cancelled")
    player_tags.moving = false
end

-- Native disconnect can retain a player behind its modal. It must terminate
-- work and suppress gameplay observations until the simulation resets.
do
    nearby, equips.hands = {guarded_spider},axe
    exchange({id="disconnect-combat",verb="attack",args={target_id="2015"}})
    assert(G.OnNetworkDisconnect("E_CONNECTION_LOST",true,false) == "native-disconnect")
    assert(C.disconnect_args()[1] == "E_CONNECTION_LOST" and C.disconnect_args()[2] == true and C.disconnect_args()[3] == false)
    C.watchdog()
    packet = exchange(nil)
    assert(packet.lifecycle == "disconnected" and packet.observation.player == nil)
    assert(result(packet,"disconnect-combat").status == "failed")
end

TEST_GAMEPLAY_PASSED = true
