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
        return {{action = item.prefab == "carrot" and G.ACTIONS.EAT or G.ACTIONS.EQUIP}}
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
        return name and {{action = G.ACTIONS[name], target = target}} or {}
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
spider.action, spider.tags.hostile = "ATTACK", true
nearby = {spider}
exchange({id = "unconfirmed-kill", verb = "attack", args = {target_id = "2012"}})
pending("unconfirmed-kill")
spider.valid = false
nearby = {}
packet = exchange(nil)
assert(result(packet, "unconfirmed-kill").status == "failed")
spider = entity(2013, "spider", 3, 0)
spider.action, spider.tags.hostile = "ATTACK", true
nearby = {spider}
exchange({id = "kill-proof", verb = "attack", args = {target_id = "2013"}})
pending("kill-proof")
spider.tags.isdead = true
packet = exchange(nil)
assert(result(packet, "kill-proof").status == "succeeded")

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

TEST_GAMEPLAY_PASSED = true
