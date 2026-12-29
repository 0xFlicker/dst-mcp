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
    item.animation, item.frame = "idle_loop", 0
    item.AnimState = {IsCurrentAnimation = function(_,name) return name == item.animation end,
        GetCurrentAnimationFrame = function() return item.frame end}
    item.IsValid = function(self) return self.valid end
    item.HasTag = function(self, tag) return self.tags[tag] == true end
    item.entity = {IsVisible = function() return item.visible end}
    item.Transform = {GetWorldPosition = function() return item.x, 0, item.z end,
        GetRotation = function() return item.rotation or 0 end}
    item.GetPosition = function() return {x = item.x, y = 0, z = item.z} end
    item.GetPhysicsRadius = function() return 0.5 end
    item.count = 1
    item.replica.stackable = {StackSize = function() return item.count end}
    G.Ents[id] = item
    return item
end

G.ACTIONS = {}
for index, name in ipairs({"PICK", "PICKUP", "CHOP", "MINE", "DIG", "HAMMER", "ATTACK", "EQUIP", "EAT", "WALKTO", "BUILD", "LOOKAT", "TOSS", "LIGHT", "UNEQUIP", "MIGRATE", "JUMPIN", "PLAY"}) do
    G.ACTIONS[name] = {id = name, code = index}
end
G.ACTIONS.ATTACK.canforce = true
G.EQUIPSLOTS = {HANDS = "hands", BODY = "body", HEAD = "head"}
G.CONTROL_PRIMARY = 1
G.CONTROL_SECONDARY = 2
G.RPC = {LeftClick = 1, RightClick = 2, AttackButton = 3}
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
player.replica.hunger = {GetCurrent = function() return hunger end, GetPercent = function() return hunger / 150 end,
    Max = function() return 150 end}
player.replica.health = {GetCurrent = function() return health end, GetPercent = function() return health / 150 end}
player.replica.combat = {CanTarget = function() return can_target end,
    GetAttackRangeWithWeapon = function() return 3 end, MinAttackPeriod = function() return 0.4 end,
    InCooldown = function() return false end}
G.TheWorld = {Map = {
    IsPassableAtPoint = function() return true end,
    IsOceanAtPoint = function() return false end,
}}
player.CanSeePointOnMiniMap = function() return true end
player.player_classified = {}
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
        if item.prefab == "panflute" then return {{action = G.ACTIONS.PLAY}} end
        for _, equipped in pairs(equips) do
            if equipped == item then return {{action = G.ACTIONS.UNEQUIP}} end
        end
        local edible = item.prefab == "carrot" or item.prefab == "butterflywings" or item.prefab == "butter"
            or item.prefab == "green_cap_cooked"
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
builder.classified = {bufferedbuilds = {
    researchlab = {value = function() return buffered.researchlab == true end},
    researchlab2 = {value = function() return buffered.researchlab2 == true end},
}}
player.replica.builder = builder

local function result(packet, id)
    for _, entry in ipairs(packet.results) do
        if entry.id == id then return entry end
    end
end

local function pending(id)
    local packet = exchange(nil)
    local completed = result(packet, id)
    assert(not completed, id .. " completed without independent replica evidence: " .. tostring(completed and completed.error))
    assert(not packet.observation.observation_failed, packet.observation.last_error)
    return packet
end

local torch = entity(2001, "torch")
torch.replica.equippable = {EquipSlot = function() return "hands" end}
local carrot = entity(2002, "carrot")
carrot.count = 2
items[1], items[2] = torch, carrot

do
    local tuning, veggies = G.TUNING, G.VEGGIES
    G.TUNING = {TOTAL_DAY_TIME = 480, STALE_FOOD_HUNGER = 2 / 3, STALE_FOOD_HEALTH = 1 / 3}
    G.VEGGIES = {carrot = {hunger = 12, health = 3, sanity = 0, perishtime = 4800,
        cooked_hunger = 12, cooked_health = 6, cooked_sanity = 0, cooked_perishtime = 2400}}
    carrot.replica.inventoryitem = {classified = {perish = {value = function() return 31 end}}}
    carrot.tags.stale = true
    local function inspect_food()
        local observed = exchange(nil).observation
        assert(observed.player.hunger.max == 150)
        for _, item in ipairs(observed.inventory.items) do
            if item.item_id == tostring(carrot.GUID) then return item end
        end
    end
    local raw = inspect_food()
    assert(raw.perish_percent == 0.5 and raw.perish_days == 5 and raw.hunger_value == 8)
    carrot.prefab = "carrot_cooked"
    assert(inspect_food().perish_days == 2.5)
    carrot.prefab, carrot.tags.stale, carrot.replica.inventoryitem = "carrot", nil, nil
    G.TUNING, G.VEGGIES = tuning, veggies
end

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

do
    local tuning = G.TUNING
    G.TUNING = {PANFLUTE_SLEEPRANGE = 15}
    local charge = 20
    local flute = entity(2083, "panflute")
    flute.replica.inventoryitem = {classified = {percentused = {value = function() return charge end}}}
    local bishop, shadow_monkey = entity(2084, "bishop_nightmare", 10, 0), entity(2085, "monkey", 8, 0)
    shadow_monkey.tags.nightmare = true
    items[3], nearby = flute, {bishop, shadow_monkey}
    local play = {id = "flute-proof", verb = "play_pan_flute", args = {item_id = "2083"}}
    exchange(play)
    pending(play.id)
    assert(used[#used] == flute, "The native inventory action must play the exact Pan Flute")
    bishop.animation, shadow_monkey.animation, charge = "sleep_loop", "sleep_loop", 10
    local receipt = result(exchange(nil), play.id)
    assert(receipt.status == "succeeded" and receipt.result.percent_after == 0.1)
    assert(#receipt.result.slept_target_ids == 2 and receipt.result.slept_target_ids[1] == "2084" and receipt.result.slept_target_ids[2] == "2085")
    local reserve = {id = "flute-reserve", verb = "play_pan_flute", args = {item_id = "2083"}}
    exchange(reserve)
    assert(result(exchange(nil), reserve.id).status == "failed")
    table.remove(used)
    items[3], nearby, G.TUNING = nil, {}, tuning
end

-- Stack consumption alone is insufficient: an unrelated drop or inventory
-- move must not report an eating success without the hunger change.
local eat = {id = "eat-proof", verb = "eat", args = {item_id = "2002"}}
do
    local has_tag = player.HasTag
    player.HasTag = function(self, tag) return tag == "spawnprotection" or has_tag(self, tag) end
    exchange({id="protected-meal", verb="eat", args=eat.args})
    local protected = exchange(nil)
    assert(protected.observation.player.spawn_protected and result(protected, "protected-meal").status == "failed")
    assert(#used == 1 and carrot.count == 2)
    player.HasTag = has_tag
end
exchange(eat)
assert(#used == 2)
pending(eat.id)
carrot.count = 1
pending(eat.id)
hunger = 52.5
packet = exchange(nil)
assert(result(packet, eat.id).status == "succeeded")

do
    local cap = entity(990001, "green_cap_cooked")
    local previous_sanity, sanity = player.replica.sanity, 50
    player.replica.sanity = {GetCurrent = function() return sanity end, GetPercent = function() return sanity / 200 end}
    items[9] = cap
    local recover = {id = "eat-sanity-proof", verb = "eat", args = {item_id = tostring(cap.GUID)}}
    exchange(recover)
    items[9] = nil
    pending(recover.id)
    sanity, health = 65, 149
    local receipt = result(exchange(nil), recover.id)
    assert(receipt.status == "succeeded" and receipt.result.consumed == 1
        and receipt.result.sanity_before == 50 and receipt.result.sanity_after == 65)
    player.replica.sanity, health = previous_sanity, 150
end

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

-- The same patch can offer a renewable pick and destructive shovel work.
-- The native scene picker withdraws PICK when it closes or is exhausted.
do
    local shovel = entity(4000, "shovel")
    equips.hands = shovel
    for i, color in ipairs({"green", "blue"}) do
        local patch = entity(4000 + i, color .. "_mushroom", 2, 0)
        local cap = entity(4010 + i, color .. "_cap", 2, 0)
        patch.tags.DIG_workable, patch.action, patch.right_action = true, "PICK", "DIG"
        cap.action, nearby = "PICKUP", {patch}
        local id = tostring(patch.GUID)
        local description = exchange(nil).observation.targets[1]
        assert(description.action == "PICK" and description.product == cap.prefab and description.work_actions[1] == "DIG")
        local before = #dispatched
        exchange({id = "implicit-dig-" .. id, verb = "work", args = {target_id = id}})
        assert(result(exchange(nil), "implicit-dig-" .. id).status == "failed" and #dispatched == before)
        exchange({id = "pick-" .. id, verb = "harvest", args = {target_id = id}})
        assert(dispatched[#dispatched].action == G.ACTIONS.PICK)
        patch.action = nil
        pending("pick-" .. id)
        items[7] = cap
        local picked = result(exchange(nil), "pick-" .. id).result
        assert(picked.source_retained and picked.gained == 1 and picked.count == 1)
        items[7] = nil
        description = exchange(nil).observation.targets[1]
        assert(description.action == "DIG" and description.required_tool == "shovel" and description.products[1] == cap.prefab)
        if i == 2 then patch.action = "PICK" end -- the open blue patch must still accept explicit DIG
        exchange({id = "dig-" .. id, verb = "work", args = {target_id = id, action = "DIG"}})
        assert(dispatched[#dispatched].action == G.ACTIONS.DIG)
        cap.count = i
        nearby = {patch, cap}
        patch.tags.DIG_workable = nil
        pending("dig-" .. id)
        patch.valid = false
        local dig = result(exchange(nil), "dig-" .. id).result
        assert(dig.source_removed and dig.drops[1].prefab == cap.prefab and dig.collected == false)
        assert(exchange(nil).observation.targets[1].count == i)
    end
    equips.hands = axe
end

do
    for index, species in ipairs({"flower_cave", "flower_cave_double", "flower_cave_triple"}) do
        local plant = entity(6300 + index, species, 2, 0)
        plant.action, nearby = "PICK", {plant}
        local target = exchange(nil).observation.targets[1]
        assert(target.product == "lightbulb" and target.action == "PICK" and target.count == index)
        local id = "pick-bulbs-" .. index
        exchange({id = id, verb = "harvest", args = {target_id = tostring(plant.GUID)}})
        plant.action = nil
        pending(id)
        local bulbs = entity(6310 + index, "lightbulb")
        bulbs.count, items[8] = index, bulbs
        local picked = result(exchange(nil), id).result
        assert(picked.gained == index and picked.source_retained and plant.valid)
        items[8] = nil
    end
    local burnt = entity(6330, "evergreen_burnt", 3, 0)
    burnt.action, burnt.tags.burnt, burnt.tags.CHOP_workable, nearby, equips.hands = "CHOP", true, true, {burnt}, axe
    local target = exchange(nil).observation.targets[1]
    assert(target.action == "CHOP" and target.products[1] == "charcoal" and not target.ignitable)
    exchange({id = "burnt-chop", verb = "work", args = {target_id = "6330", action = "CHOP"}})
    burnt.valid = false
    pending("burnt-chop")
    local coal = entity(6331, "charcoal", 3, 0)
    coal.action, nearby = "PICKUP", {coal}
    local cut = result(exchange(nil), "burnt-chop").result
    assert(cut.drops[1].prefab == "charcoal" and cut.collected == false)
end

do
    local gold = entity(4020, "goldenaxe")
    equips.hands = gold
    for _, name in ipairs({"goldenaxe", "goldenpickaxe"}) do
        G.AllRecipes[name] = {name = name, product = name, ingredients = {{type = "goldnugget", amount = 4}}, level = {}}
        assert(exchange(nil).observation.recipes[name].supported)
        G.AllRecipes[name] = nil
    end
    local living = entity(4021, "livingtree_halloween", 2, 0)
    living.action, living.tags.CHOP_workable = "CHOP", true
    nearby = {living}
    local observed = exchange(nil).observation
    assert(observed.targets[1].products[1] == "livinglog" and observed.structures[1].prefab == living.prefab)
    exchange({id = "living-chop", verb = "work", args = {target_id = "4021", action = "CHOP"}})
    living.action, living.tags.CHOP_workable, living.tags.stump, living.tags.DIG_workable = nil, nil, true, true
    pending("living-chop")
    local logs = entity(4022, "livinglog", 2, 0)
    logs.action, logs.count, nearby = "PICKUP", 2, {living, logs}
    local chopped = result(exchange(nil), "living-chop").result
    assert(chopped.stump and chopped.collected == false and chopped.drops[1].prefab == "livinglog")
    exchange({id = "living-pickup", verb = "harvest", args = {target_id = "4022"}})
    items[7], logs.visible = logs, false
    assert(result(exchange(nil), "living-pickup").result.count == 2)
    -- Reacquire the stump from its current client ID, including after a rejoin.
    living.valid = false
    local stump = entity(4023, "livingtree", 2, 0)
    stump.tags.stump, stump.tags.DIG_workable, stump.right_action = true, true, "DIG"
    nearby, equips.hands = {stump}, entity(4024, "shovel")
    local stump_record = exchange(nil).observation.targets[1]
    assert(stump_record.action == "DIG" and stump_record.products[1] == "livinglog")
    exchange({id = "living-dig", verb = "work", args = {target_id = stump_record.target_id, action = "DIG"}})
    stump.valid = false
    pending("living-dig")
    local final = entity(4025, "livinglog", 2, 0)
    final.action, nearby = "PICKUP", {final}
    assert(result(exchange(nil), "living-dig").result.source_removed)
    exchange({id = "living-final", verb = "harvest", args = {target_id = "4025"}})
    logs.count = 3
    assert(result(exchange(nil), "living-final").result.count == 3)
    items[7], equips.hands = nil, axe
end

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
pending("structure-proof") -- Seeing a building alone does not prove our buffer was spent.
buffered.researchlab = false
packet = exchange(nil)
assert(result(packet, "structure-proof").status == "succeeded")

-- A field station can be carried as a paid recipe before choosing a site.
-- Only the actual, intentionally temporary placement can then be packed.
do
    local can_place, has_ingredients = builder.CanBuildAtPoint, builder.HasIngredients
    local is_buffered = builder.IsBuildBuffered
    controller.ismastersim = false
    builder.CanBuildAtPoint = function() return false end
    local count_before, placed_before = #built, #placed
    local buffer_command = {id="precraft-science",verb="precraft",args={recipe="researchlab"}}
    exchange(buffer_command)
    pending(buffer_command.id)
    builder.IsBuildBuffered = function(_, name) return name == "researchlab" or is_buffered(builder,name) end
    packet = pending(buffer_command.id)
    assert(not packet.observation.recipes.researchlab.buffered, "Local build preview was counted as a paid recipe")
    exchange(buffer_command)
    assert(#built == count_before + 1 and #placed == placed_before)
    buffered.researchlab = true
    packet = exchange(nil)
    assert(result(packet, buffer_command.id).result.buffered and not result(packet, buffer_command.id).result.built)
    builder.IsBuildBuffered, controller.ismastersim = is_buffered, true
    builder.HasIngredients = function() return false end
    exchange({id="existing-buffer",verb="precraft",args={recipe="researchlab"}})
    assert(result(exchange(nil),"existing-buffer").result.buffered and #built == count_before + 1)
    exchange({id="precraft-inventory",verb="precraft",args={recipe="torch"}})
    assert(result(exchange(nil),"precraft-inventory").status == "failed")
    exchange({id="blocked-placement",verb="craft",args={recipe="researchlab",temporary=true}})
    assert(result(exchange(nil),"blocked-placement").status == "failed" and buffered.researchlab)
    builder.CanBuildAtPoint = can_place
    exchange({id="field-placement",verb="craft",args={recipe="researchlab",x=3,z=0,temporary=true}})
    pending("field-placement"); pending("field-placement")
    assert(#placed == placed_before + 1 and #built == count_before + 1, "Placing a buffer spent materials twice")
    local field = entity(2500,"researchlab",3,0)
    local hammer = entity(2501,"hammer")
    local old_gold = entity(2502,"goldnugget",3,1)
    field.tags.HAMMER_workable, field.right_action = true,"HAMMER"
    previous_lab.tags.HAMMER_workable, previous_lab.right_action = true,"HAMMER"
    nearby, buffered.researchlab = {previous_lab,field,old_gold},false
    packet = exchange(nil)
    assert(result(packet,"field-placement").result.temporary)
    assert(packet.observation.structures[2].packable and packet.observation.structures[2].approach.reachable)
    assert(not packet.observation.structures[1].packable)
    for _,target in ipairs(packet.observation.targets) do assert(target.prefab ~= "researchlab") end
    builder.HasIngredients = has_ingredients
    local saved_hands = equips.hands
    local before = #dispatched
    equips.hands = hammer
    exchange({id="generic-lab-work",verb="work",args={target_id="2500"}})
    assert(result(exchange(nil),"generic-lab-work").status == "failed")
    exchange({id="pack-foreign",verb="work",args={target_id="2007",pack_station=true}})
    assert(result(exchange(nil),"pack-foreign").status == "failed" and #dispatched == before)
    exchange({id="pack-field",verb="work",args={target_id="2500",pack_station=true}})
    assert(dispatched[#dispatched].target == field and dispatched[#dispatched].action == G.ACTIONS.HAMMER)
    field.tags.HAMMER_workable = false
    local log,rocks = entity(2503,"log",3,1),entity(2504,"rocks",3,1)
    nearby = {field,log,rocks,old_gold}
    pending("pack-field")
    field.valid,nearby = false,{log,rocks,old_gold}
    equips.hands = nil -- A last-use hammer may break before all drops replicate.
    pending("pack-field")
    nearby[#nearby+1] = entity(2505,"goldnugget",3,1)
    packet = exchange(nil)
    local packed = result(packet,"pack-field").result
    assert(packed.packed_station and packed.product == "researchlab" and packed.target_id == "2500")
    assert(#packed.drops == 3 and packed.depleted and packed.collected == false and packed.x == 3)
    equips.hands = saved_hands
end

-- Unsupported attacks fail before any native action is dispatched.
local pig = entity(2010, "deerclops", 2, 2)
pig.action = "ATTACK"
nearby = {pig}
local before = #dispatched
exchange({id = "unsafe-target", verb = "attack", args = {target_id = "2010"}})
packet = exchange(nil)
assert(result(packet, "unsafe-target").status == "failed")
assert(#dispatched == before, "Unsupported combat target reached native action dispatch")

-- Neither a missing boulder nor a vanished resource proves a successful outcome.
local rock = entity(2011, "rock2", 3, 0)
rock.action, rock.tags.MINE_workable = "MINE", true
nearby = {rock}
exchange({id = "unconfirmed-work", verb = "work", args = {target_id = "2011"}})
rock.valid = false
nearby = {}
pending("unconfirmed-work")
exchange({id = "cancel-unconfirmed", verb = "stop", args = {}})
exchange(nil)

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

do
    local guard = entity(2024, "pigguard", 8, 0)
    guard.replica.combat = {GetTarget = function() return nil end}
    nearby = {peaceful_pig, guard}
    peaceful_pig.tags.werepig, guard.tags.werepig = true, true
    packet = exchange(nil)
    assert(#packet.observation.threats == 2 and #packet.observation.mobs == 2)
    for _, group in ipairs({packet.observation.threats, packet.observation.mobs}) do
        for _, pig in ipairs(group) do
            assert(pig.werepig and not pig.targeting_player)
            assert((pig.prefab == "pigman" and pig.target_id == "2023")
                or (pig.prefab == "pigguard" and pig.target_id == "2024"))
        end
    end
    assert(packet.observation.targets[1].werepig, "Attackable target lost its transformed form")
    peaceful_pig.tags.werepig, guard.tags.werepig = false, false
    packet = exchange(nil)
    assert(#packet.observation.threats == 0 and not packet.observation.targets[1].werepig)
    for _, pig in ipairs(packet.observation.mobs) do assert(not pig.werepig) end
end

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

-- Native picking opens a tumbleweed. Only fresh drops confirm the opening.
do
    local weed = entity(9301, "tumbleweed", 2, 0)
    weed.action = "PICK"
    local old = entity(9302, "cutgrass", 2, 0)
    old.action, old.replica.inventoryitem = "PICKUP", {}
    nearby = {weed, old}
    local cmd = {id="open-rolling-weed", verb="open_tumbleweed", args={target_id="9301"}}
    local n = #dispatched
    exchange(cmd)
    assert(#dispatched == n+1 and dispatched[#dispatched].action == G.ACTIONS.PICK)
    weed.valid = false
    nearby = {old}
    pending(cmd.id)
    local twig = entity(9303, "twigs", 2, 0)
    twig.action, twig.replica.inventoryitem = "PICKUP", {}
    nearby = {old, twig}
    local receipt = result(exchange(nil), cmd.id)
    assert(receipt.status == "succeeded" and receipt.result.opened and not receipt.result.collected)
    assert(#receipt.result.drops == 1 and receipt.result.drops[1].target_id == "9303")
end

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
G.TheWorld.Map = {IsPassableAtPoint = function() return passable end, IsOceanAtPoint = function() return false end}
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
hunting_target.x = 1.15
C.advance(0.6)
pending("butterfly-close-approach")
assert(dispatched[#dispatched].action == G.ACTIONS.WALKTO, "Do not swing early at fleeing prey")
local intercept = dispatched[#dispatched].pos.x
assert(intercept < hunting_target.x and intercept >= 0,
    "Close pursuit must turn with the butterfly without projecting a long walk past Wilson")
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
    shadow.action = "ATTACK"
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
        assert(threat.attackable == true, "A hostile, natively targetable shadow should be fightable")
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
shadow_hostile = false
before = #dispatched
exchange({id = "shadow-attack-harmless", verb = "attack", args = {target_id = "2080"}})
packet = exchange(nil)
assert(result(packet, "shadow-attack-harmless").status == "failed" and #dispatched == before)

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
    local modinfo = {}
    assert(load(DST_MOD_INFO, "@modinfo", "t", modinfo))()
    assert(type(modinfo.version) == "string" and packet.observation.adapter.version == modinfo.version,
        "The adapter must report its installed mod version")
    assert(packet.observation.player.movement_prediction == false)
    G.TheWorld.state.phase = "night"
    local pickup_start = #dispatched
    exchange({id = "recover-only-lit-torch", verb = "harvest", args = {target_id = tostring(torch.GUID)}})
    pending("recover-only-lit-torch")
    assert(#dispatched == pickup_start + 1 and dispatched[#dispatched].action == G.ACTIONS.PICKUP
        and dispatched[#dispatched].target == torch, "Recovery must pick up the same torch that landed")
    items[1], nearby, torch.tags.INLIMBO = torch, {}, true
    local recovery_uses = #used
    local transfer_busy = true
    inv.classified = {IsBusy = function() return transfer_busy end}
    assert(not controller:IsBusy())
    pending("recover-only-lit-torch")
    C.advance(0.6)
    pending("recover-only-lit-torch")
    assert(#used == recovery_uses and #dispatched == pickup_start + 1,
        "A busy replicated inventory must keep recovery pending without equipping or picking twice")
    transfer_busy = false
    pending("recover-only-lit-torch")
    assert(used[#used] == torch and #used == recovery_uses + 1, "Pickup must relight the actual recovered torch immediately")
    pending("recover-only-lit-torch")
    assert(#used == recovery_uses + 1, "Duplicate torch equip while waiting for the hand replica")
    equips.hands, items[1] = torch, nil
    local recovered = result(exchange(nil), "recover-only-lit-torch")
    assert(recovered.status == "succeeded" and recovered.result.gained == 1 and #dispatched == pickup_start + 1)
    inv.classified = nil
    G.TheWorld.state.phase = "day"

    do
        local lantern = entity(2114, "lantern", 0, 0)
        lantern.replica.inventoryitem = {classified = {percentused = {value = function() return 90 end}}}
        local dropped = {}
        inv.DropItemFromInvTile = function(_, item, single)
            assert(single == false)
            dropped[#dropped + 1] = item
        end
        nearby, source, equips.hands = {lantern, fx}, lantern, lantern
        lantern.tags.INLIMBO = true
        exchange({id = "place-lantern", verb = "drop_light", args = {item_id = "2114"}})
        assert(#dropped == 1 and dropped[1] == lantern)
        pending("place-lantern")
        enabled, equips.hands, lantern.tags.INLIMBO, lantern.action = false, nil, false, "PICKUP"
        pending("place-lantern")
        enabled = true
        local placed = result(exchange(nil), "place-lantern").result
        assert(placed.target_id == "2114" and placed.lit and placed.radius == 5.5)
        G.TheWorld.state.phase = "night"
        exchange({id = "recover-lantern", verb = "harvest", args = {target_id = "2114"}})
        lantern.tags.INLIMBO, items[5], nearby = true, lantern, {}
        pending("recover-lantern")
        assert(used[#used] == lantern)
        equips.hands, items[5] = lantern, nil
        local recovered = result(exchange(nil), "recover-lantern").result
        assert(recovered.product == "lantern" and recovered.gained == 1)
        local bulb = entity(7114, "lightbulb")
        local remaining, transfers = 40, 0
        lantern.replica.inventoryitem.classified.percentused.value = function() return remaining end
        G.ACTIONS.ADDFUEL = {id = "ADDFUEL"}
        controller.GetItemUseAction = function(_, fuel, target)
            assert(fuel == bulb and target == lantern)
            return {action = G.ACTIONS.ADDFUEL}
        end
        inv.ControllerUseItemOnItemFromInvTile = function(_, target, fuel)
            assert(fuel == bulb and target == lantern)
            transfers = transfers + 1
        end
        items[5] = bulb
        exchange({id = "refuel-lit-lantern", verb = "refuel_lantern", args = {item_id = "2114", fuel_id = "7114"}})
        assert(transfers == 1)
        items[5] = nil
        pending("refuel-lit-lantern")
        remaining = 59
        local refueled = result(exchange(nil), "refuel-lit-lantern").result
        assert(refueled.consumed == 1 and refueled.fuel_before == 0.4 and refueled.fuel_after == 0.59 and transfers == 1)
        G.TheWorld.state.phase = "day"
        items[5], equips.hands = torch, lantern
        torch.tags.INLIMBO, torch.action = true, nil
        exchange({id = "store-torch", verb = "drop_light", args = {item_id = tostring(torch.GUID)}})
        pending("store-torch")
        assert(dropped[2] == torch)
        items[5], torch.tags.INLIMBO, torch.action, nearby = nil, nil, "PICKUP", {torch}
        local stored = result(exchange(nil), "store-torch").result
        assert(stored.prefab == "torch" and stored.dropped and not stored.lit)
        local spear = entity(7115, "spear", 0, 0)
        items[5], nearby, spear.tags.INLIMBO = spear, {spear}, true
        exchange({id = "leave-spear", verb = "drop_item", args = {item_id = "7115"}})
        assert(dropped[#dropped] == spear)
        pending("leave-spear")
        items[5] = nil
        pending("leave-spear")
        spear.tags.INLIMBO, spear.action = false, "PICKUP"
        local left = result(exchange(nil), "leave-spear").result
        assert(left.prefab == "spear" and left.target_id == "7115" and left.dropped)
        local stack = entity(7116,"rocks",0,0)
        local bait = entity(7117,"rocks",1,0)
        stack.count, stack.tags.INLIMBO, items[5], nearby = 4,true,stack,{}
        inv.DropItemFromInvTile=function(_, item, single) assert(item==stack and single==true) end
        exchange({id="split-bait",verb="drop_item",args={item_id="7116"}})
        pending("split-bait")
        stack.count=3
        pending("split-bait")
        bait.action, nearby="PICKUP",{bait}
        local split=result(exchange(nil),"split-bait")
        assert(split.status=="succeeded" and split.result.target_id=="7117" and stack.count==3)
        items[5]=nil
        local boards = entity(7118, "boards", 0, 0)
        boards.count, boards.tags.INLIMBO, items[5], nearby = 6, true, boards, {}
        inv.DropItemFromInvTile = function(_, item, single)
            assert(item == boards and single == false)
        end
        exchange({id = "leave-boards", verb = "drop_item", args = {item_id = "7118"}})
        items[5], nearby, boards.tags.INLIMBO, boards.action = nil, {boards}, false, "PICKUP"
        boards.count = 1
        pending("leave-boards")
        boards.count = 6
        local cached = result(exchange(nil), "leave-boards")
        assert(cached.status == "succeeded" and cached.result.count == 6 and cached.result.target_id == "7118")
        nearby = {torch}
        source = torch
    end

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

G.TheWorld.state.phase, equips.hands, health, items[10] = "day", axe, 150, nil
passable, revealed = true, true
player_tags.moving, player_tags.attack = false, false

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
    nearby, buffered.researchlab2 = {entity(2350,"researchlab2",4,0)},false
    packet = exchange(nil)
    assert(result(packet,"alchemy-engine").status == "succeeded")
end

-- Wilson's transmutations are ordinary skill-gated native
-- crafting. Ingredient consumption alone cannot prove the gold was received.
do
    local saved_can_learn, saved_ingredients = builder.CanLearn, builder.HasIngredients
    local saved_skills = player.components.skilltreeupdater
    local skill_active = false
    player.components.skilltreeupdater = {
        IsActivated = function(_, skill) return skill == "wilson_alchemy_7" and skill_active end,
    }
    local nitre, gold = entity(2360, "nitre"), entity(2361, "goldnugget")
    nitre.count, gold.count, items[37], items[38] = 2, 1, nitre, gold
    G.AllRecipes.transmute_goldnugget = {name = "transmute_goldnugget", product = "goldnugget",
        builder_skill = "wilson_alchemy_7", ingredients = {{type = "nitre", amount = 3}}, level = {}}
    builder.CanLearn = function(self, name)
        local recipe = G.AllRecipes[name]
        return recipe.builder_skill and player.components.skilltreeupdater:IsActivated(recipe.builder_skill)
            or not recipe.builder_skill and saved_can_learn(self, name)
    end
    builder.HasIngredients = function(self, recipe)
        return recipe.name == "transmute_goldnugget" and nitre.count >= 3
            or recipe.name ~= "transmute_goldnugget" and saved_ingredients(self, recipe)
    end
    packet = exchange(nil)
    assert(packet.observation.recipes.transmute_goldnugget == nil, "Inactive skill recipe became a prototype dependency")
    local builds_before = #built
    exchange({id = "inactive-gold-skill", verb = "craft", args = {recipe = "transmute_goldnugget"}})
    packet = exchange(nil)
    assert(result(packet, "inactive-gold-skill").status == "failed" and #built == builds_before)
    skill_active = true
    packet = exchange(nil)
    local recipe = packet.observation.recipes.transmute_goldnugget
    assert(recipe.supported and recipe.product == "goldnugget" and recipe.amount == 1
        and not recipe.can_build and not recipe.needs_prototyper and recipe.technology.SCIENCE == nil)
    assert(recipe.ingredients[1].prefab == "nitre" and recipe.ingredients[1].amount == 3)
    nitre.count = 3
    exchange({id = "skill-gold-proof", verb = "craft", args = {recipe = "transmute_goldnugget"}})
    assert(built[#built] == "transmute_goldnugget")
    pending("skill-gold-proof")
    nitre.count, items[37] = 0, nil
    pending("skill-gold-proof")
    gold.count = 2
    packet = exchange(nil)
    local receipt = result(packet, "skill-gold-proof")
    assert(receipt.status == "succeeded" and receipt.result.product == "goldnugget" and receipt.result.gained == 1)
    builder.CanLearn, builder.HasIngredients = saved_can_learn, saved_ingredients
    player.components.skilltreeupdater = saved_skills
    G.AllRecipes.transmute_goldnugget = nil
end

-- Resolve native entries outside the compact heartbeat. Search accepts the
-- product as well as the recipe ID, and excludes ineligible skill recipes.
do
    local previous_can_learn = builder.CanLearn
    for _, name in ipairs({"trap", "trap_teeth", "trap_locked"}) do
        G.AllRecipes[name] = {name = name, product = "trap", ingredients = {{type = "cutgrass", amount = 6}}, level = {}}
    end
    builder.CanLearn = function(self, name) return name ~= "trap_locked" and previous_can_learn(self, name) end
    exchange(nil, {recipe_query = {id = "first-page", query = "TRAP", limit = 1}})
    local first = exchange(nil, {recipe_query = {id = "next-page", query = "trap", offset = 1, limit = 1}})
    assert(first.observation.recipes.trap == nil)
    local page = first.observation.recipe_page
    assert(page.id == "first-page" and page.total == 2 and page.next_offset == 1)
    assert(page.recipes.trap.can_build and page.recipes.trap.ingredients[1].amount == 6)
    local second = exchange(nil, {recipe_watch = {"trap_teeth"}}).observation.recipe_page
    assert(second.recipes.trap_teeth.product == "trap" and not second.next_offset)
    exchange(nil,{recipe_query={id="guardian-catalog",catalog="mobs",query="minotaur",limit=1}})
    local catalog = exchange(nil,{recipe_watch={"trap_teeth"}}).observation.recipe_page
    assert(catalog and catalog.mobs and catalog.mobs[1].prefab=="minotaur" and catalog.mobs[1].disposition=="safe",
        catalog and catalog.error or "Installed Scrapbook must identify the Guardian")
    local watched = exchange({id = "native-trap", verb = "craft", args = {recipe = "trap"}})
    assert(watched.observation.recipes.trap_teeth and built[#built] == "trap")
    pending("native-trap")
    items[39] = entity(2365, "trap")
    local receipt = result(exchange(nil), "native-trap")
    assert(receipt.status == "succeeded" and receipt.result.gained == 1)
    items[39], builder.CanLearn = nil, previous_can_learn
    G.AllRecipes.trap, G.AllRecipes.trap_teeth, G.AllRecipes.trap_locked = nil, nil, nil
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

    -- Early recovery needs an observed, active collider actually touching this leg.
    px,pz = 0,0
    local pond = entity(9101, "pond", 2, 0)
    pond.tags.blocker = true
    pond.Physics = {GetMass = function() return 0 end, GetRadius = function() return 1.9 end,
        GetCollisionMask = function() return 1024 end}
    G.bit = {band = function(mask, flag) return mask == flag and flag or 0 end}
    G.COLLISION = {CHARACTERS = 1024}
    player.GetPhysicsRadius = function() return 0.5 end
    nearby = {pond}
    exchange({id="visible-pond-contact",verb="move_to",args={x=10,z=0}})
    pending("visible-pond-contact")
    C.advance(1.3)
    packet = exchange(nil)
    assert(result(packet,"visible-pond-contact").error:find("Movement stalled against visible pond"))
    assert(packet.observation.obstacles[1].clearance == 2.4)
    do
        local pillar = entity(9121, "pillar_algae", 10.11, 0.47)
        pillar.tags.blocker = true
        pillar.Physics = {GetMass = function() return 0 end, GetRadius = function() return 2.35 end,
            GetCollisionMask = function() return 1024 end}
        nearby = {}
        exchange({id="new-pillar", verb="move_to", args={x=10,z=0,native_route=true}})
        px = 2
        pending("new-pillar")
        px,nearby,before_release = 4,{pillar},released
        local failed = result(exchange(nil),"new-pillar")
        assert(failed and failed.status=="failed" and failed.error:find("inside visible pillar_algae"))
        assert(released>before_release, "Release the impossible click even during displacement")
        -- Part of the arrival disk remains outside the obstacle.
        pillar.x,pillar.z=12.3,0
        exchange({id="near-pillar", verb="move_to", args={x=10,z=0}})
        pending("near-pillar")
        px=9.25
        assert(result(exchange(nil),"near-pillar").status=="succeeded")
        px=0
    end
    local wood = entity(9102, "livingtree", 8, 0)
    wood.Physics = {GetMass = function() return 0 end, GetRadius = function() return 1 end,
        GetCollisionMask = function() return 1024 end}
    wood.action, wood.tags.CHOP_workable, wood.tags.blocker = "CHOP", true, true
    local skin = entity(9103, "pigskin", 6, 0)
    skin.action, nearby = "PICKUP", {pond, wood, skin}
    packet = exchange(nil)
    for _, record in ipairs(packet.observation.targets) do
        assert(record.approach.reason == "collider" and record.approach.blocked_by == "9101")
    end
    exchange({id="pond-blocks-chop", verb="work", args={target_id="9102"}})
    assert(result(exchange(nil),"pond-blocks-chop").error:find("blocked by pond"))
    exchange({id="pond-blocks-pickup", verb="harvest", args={target_id="9103"}})
    assert(result(exchange(nil),"pond-blocks-pickup").error:find("blocked by pond"))
    do
        local bush = entity(9104, "berrybush", 2, 0)
        bush.tags.blocker = true
        bush.Physics = {GetMass = function() return 0 end, GetRadius = function() return 0.1 end,
            GetCollisionMask = function() return 1024 end}
        local pack = entity(9105, "backpack", 1.400026, 0)
        pack.action, nearby = "PICKUP", {bush,pack}
        local function pack_approach()
            for _,v in ipairs(exchange(nil).observation.targets) do
                if v.prefab=="backpack" then return v.approach end
            end
            error("No ground backpack")
        end
        px = 3
        assert(pack_approach().reason=="collider","A pickup through the bush was offered")
        px,pack.x = 0,1.42
        assert(pack_approach().reason=="collider","A pickup inside the bush was offered")
        exchange({id="bush-blocks-pickup",verb="harvest",args={target_id="9105"}})
        assert(result(exchange(nil),"bush-blocks-pickup").error:find("blocked by berrybush"))
        pack.x = 1.400026
        assert(pack_approach().reachable,"A pack touching the near edge of a bush was stranded")
        local count = #dispatched
        exchange({id="pack-on-bush-edge",verb="harvest",args={target_id="9105"}})
        assert(#dispatched==count+1 and dispatched[#dispatched].action==G.ACTIONS.PICKUP)
        pending("pack-on-bush-edge")
        exchange({id="stop-pack-on-bush-edge",verb="stop",args={}}); exchange(nil)
        nearby = {pond, wood, skin}
    end
    -- From the pond's far side, neither backing out of contact nor the work
    -- target's own collider is an obstruction.
    px = 3
    packet = exchange(nil)
    for _, record in ipairs(packet.observation.targets) do assert(record.approach.reachable) end
    px, nearby = 0, {pond}
    pond.Physics.GetCollisionMask = function() return 0 end
    assert(not exchange(nil).observation.obstacles[1], "A removed collider must release the route")
    nearby = {}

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

-- Only revealed public ground may inform exploration. Fog edges retain a
-- witnessed local approach prefix; known coastlines never masquerade as fog.
do
    local saved_map, saved_has_tag = G.TheWorld.Map, G.TheWorld.HasTag
    local saved_position, saved_revealed = player.Transform.GetWorldPosition, player.CanSeePointOnMiniMap
    local saved_roads, saved_names, saved_tiles = G.RoadManager, G.GROUND_NAMES, G.INVERTED_WORLD_TILES
    local px, pz, revealed_radius, coast_radius = 0, 0, 42.1, 100
    local cave, map_reads, road_reads = false, 0, 0
    local function radius(x, z) return math.sqrt((x - px)^2 + (z - pz)^2) end
    local function assert_revealed(x, z)
        assert(radius(x, z) <= revealed_radius, "Unrevealed map data was read")
    end
    nearby, passable, revealed = {}, true, true
    player.player_classified = {}
    player.Transform.GetWorldPosition = function() return px, 0, pz end
    player.CanSeePointOnMiniMap = function(_, x, _, z) return radius(x, z) <= revealed_radius end
    G.TheWorld.HasTag = function(_, tag) return tag == "cave" and cave end
    G.TheWorld.Map = {
        GetTileAtPoint = function(_, x, _, z)
            assert_revealed(x, z)
            map_reads = map_reads + 1
            return 42
        end,
        IsPassableAtPoint = function(_, x, _, z)
            assert_revealed(x, z)
            return radius(x, z) <= coast_radius
        end,
        IsOceanAtPoint = function(_, x, _, z)
            assert_revealed(x, z)
            return false
        end,
    }
    G.INVERTED_WORLD_TILES, G.GROUND_NAMES = {[42] = "ROCKY"}, {[42] = "Wrong fallback"}
    G.RoadManager = {IsOnRoad = function(_, x, _, z)
        assert_revealed(x, z)
        road_reads = road_reads + 1
        return math.abs(z) < 0.01
    end}
    C.world_id("test-world-save-a")
    packet = exchange(nil)
    local first = packet.observation
    assert(first.world.id == "test-world-save-a" and first.world.shard == "surface")
    assert(first.terrain.terrain_type == "ROCKY" and first.terrain.terrain_class == "rocky" and first.terrain.road)
    assert(#first.exploration_points == 8 and #first.fog_frontiers == 16)
    assert(#first.map_samples <= 200, "Map survey emitted an unbounded sample set")
    assert(#first.map_corridors == 4)
    for _, leg in ipairs(first.map_corridors) do
        assert(leg.x == 0 and leg.z == 0 and (leg.to_x == 0 or leg.to_z == 0))
        assert(math.abs(leg.to_x) + math.abs(leg.to_z) == 24)
    end
    for _, point in ipairs(first.map_samples) do
        assert_revealed(point.x, point.z)
        assert(point.passable and point.tile == 42 and point.terrain_type == "ROCKY" and point.terrain_class == "rocky")
    end
    for _, frontier in ipairs(first.fog_frontiers) do
        assert(math.abs(radius(frontier.x, frontier.z) - 42) < 0.001)
        assert(math.abs(radius(frontier.approach_x, frontier.approach_z) - 28) < 0.001)
        assert(radius(frontier.unknown_x, frontier.unknown_z) > revealed_radius)
        assert(math.abs(frontier.heading_x^2 + frontier.heading_z^2 - 1) < 0.001)
    end

    -- Only the immediate terrain and eight short movement points are read on
    -- a cached observation. A movement of four units refreshes the survey.
    local before_map, before_road, adapter_session = map_reads, road_reads, packet.session
    packet = exchange(nil)
    assert(map_reads - before_map == 9 and road_reads - before_road == 9,
        "Stationary map sampling bypassed the one-second cache")
    assert(packet.observation.world.id == first.world.id and packet.session == adapter_session)
    before_map, px = map_reads, 4.5
    packet = exchange(nil)
    assert(map_reads - before_map > 100, "Four-unit movement retained a stale map survey")
    local connector = packet.observation.map_corridors[1]
    assert(#packet.observation.map_corridors == 5 and connector.x == 4.5 and connector.to_x == 4)
    px = 4
    packet = exchange(nil)
    assert(#packet.observation.map_corridors == 4, "Cached survey reported a stale actor-to-grid connector")
    before_map = map_reads
    C.advance(1.1)
    packet = exchange(nil)
    assert(map_reads - before_map > 100, "Map survey did not refresh after one second")

    -- A fully revealed rocky neighbourhood has known movement points but no
    -- local fog boundary. This does not claim the entire biome is exhausted.
    revealed_radius = 100
    C.advance(1.1)
    packet = exchange(nil)
    assert(#packet.observation.fog_frontiers == 0 and #packet.observation.map_samples == 193)
    assert(#packet.observation.exploration_points == 8)

    -- Known water/blocked ground stops a ray before distant fog. Blocked
    -- samples remain explicit so the planner cannot mistake them for routes.
    revealed_radius, coast_radius = 16.1, 8.1
    C.advance(1.1)
    packet = exchange(nil)
    assert(#packet.observation.fog_frontiers == 0 and #packet.observation.exploration_points == 0)
    local blocked = 0
    for _, point in ipairs(packet.observation.map_samples) do if not point.passable then blocked = blocked + 1 end end
    assert(blocked == 16, "Known coast was omitted from sampled ground")

    -- Native save identity is independent of the adapter transport session;
    -- public fallback labels and the visible cave tag remain observable.
    G.INVERTED_WORLD_TILES, G.GROUND_NAMES = {}, {[42] = "SAVANNA"}
    cave, coast_radius = true, 100
    C.world_id("test-world-save-b")
    packet = exchange(nil)
    assert(packet.observation.world.id == "test-world-save-b" and packet.session == adapter_session)
    assert(packet.observation.world.shard == "caves")
    assert(packet.observation.terrain.terrain_type == "SAVANNA" and packet.observation.terrain.terrain_class == "savanna")
    assert(#packet.observation.fog_frontiers == 16)
    for _, frontier in ipairs(packet.observation.fog_frontiers) do
        assert(frontier.approach_x == frontier.x and frontier.approach_z == frontier.z,
            "Short frontier invented a distant approach prefix")
    end

    -- An ocean tile can hold the engine's walkable visual shoreline. Preserve
    -- a landward escape from that footpoint, while refusing a boat/open-water
    -- gap to a resource that is visible on the opposite bank.
    px, pz, revealed_radius = 0, 0, 100
    local close_gap = false
    G.INVERTED_WORLD_TILES = {[42] = "GRASS", [202] = "OCEAN_COASTAL_SHORE"}
    G.TheWorld.Map = {
        GetTileCenterPoint = function(_, x, _, z)
            assert_revealed(x, z)
            return math.floor(x / 4) * 4 + 2, 0, math.floor(z / 4) * 4 + 2
        end,
        GetTileAtPoint = function(_, x, _, z)
            assert_revealed(x, z)
            return x >= 0 and x < 4 and 202 or 42
        end,
        IsPassableAtPoint = function(_, x, _, z, allow_water, exclude_boats)
            assert_revealed(x, z)
            assert(allow_water == false and exclude_boats == true, "Land routes accepted water or boat walkability")
            return close_gap or x <= 1 or x >= 4, x >= 0 and x <= 1
        end,
        IsOceanAtPoint = function(_, x, _, z, allow_boats)
            assert_revealed(x, z)
            assert(allow_boats == true)
            return not close_gap and x > 1 and x < 4
        end,
    }
    local across_grass = entity(2420, "grass", 6, 0)
    local landward_grass = entity(2421, "grass", -6, 0)
    local across_tree = entity(2422, "evergreen", 6, 2)
    across_grass.action, landward_grass.action = "PICK", "PICK"
    across_tree.action, across_tree.tags.CHOP_workable = "CHOP", true
    local across_lab = entity(2506, "researchlab", 8, 0)
    nearby = {across_grass, landward_grass, across_tree, across_lab}
    packet = exchange(nil)
    local routes = {}
    for _, target in ipairs(packet.observation.targets) do routes[target.target_id] = target.approach end
    assert(packet.observation.terrain.passable and packet.observation.terrain.overhang
        and packet.observation.terrain.terrain_class == "shore")
    assert(packet.observation.terrain.tile_center.x == 2 and packet.observation.terrain.tile_center.z == 2)
    assert(routes["2420"].reachable == false and routes["2420"].reason == "water" and routes["2420"].x <= 1)
    assert(routes["2422"].reachable == false and routes["2422"].reason == "water")
    assert(routes["2421"].reachable and routes["2421"].reason == "clear")
    assert(not packet.observation.structures[1].approach.reachable)
    for _, leg in ipairs(packet.observation.map_corridors) do
        assert(leg.to_x <= 1, "Reported a grid edge across the water gap")
    end
    local escaped_landward, sampled_water = false, false
    for _, point in ipairs(packet.observation.exploration_points) do
        if point.x < -10 then escaped_landward = true end
        assert(point.x <= 1, "Short movement candidate crossed the water gap")
    end
    for _, point in ipairs(packet.observation.map_samples) do
        if not point.passable and point.terrain_class == "water" then sampled_water = true end
    end
    assert(escaped_landward and sampled_water, "Shoreline origin lost safe escape or known water evidence")

    for _, target in ipairs(packet.observation.targets) do
        if not target.approach.reachable then assert(target.route_landing and target.route_landing.x >= 4) end
    end
    assert(packet.observation.structures[1].route_landing.x >= 4)
    local clicks_before = #dispatched
    exchange({id = "click-across-gap", verb = "move_to", args = {x=6,z=0}})
    assert(pending("click-across-gap").observation.native_route_id == "click-across-gap")
    px, pz = -3, 5
    exchange(nil)
    pending("click-across-gap")
    px, pz = 6, 0
    assert(result(exchange(nil), "click-across-gap").status == "succeeded")
    assert(#dispatched == clicks_before + 1 and dispatched[#dispatched].action == G.ACTIONS.WALKTO)
    px, pz = 0, 0
    exchange({id = "click-on-water", verb = "move_to", args = {x=2,z=0}})
    assert(result(exchange(nil), "click-on-water").status == "failed")

    exchange({id = "water-gap-harvest", verb = "harvest", args = {target_id = "2420"}})
    pending("water-gap-harvest")
    assert(dispatched[#dispatched].target == across_grass)
    exchange({id = "stop-gap-harvest", verb = "stop", args = {}})
    equips.hands = axe
    exchange({id = "water-gap-work", verb = "work", args = {target_id = "2422"}})
    assert(result(exchange(nil), "water-gap-work").error:find("Night work requires stationary light"),
        "Routing across a cave gap must still require a lit worksite")
    local dispatches_before = #dispatched

    -- A visible resource can lie beyond minimap knowledge. Stop the corridor
    -- at the first unknown sample, without reading any of its map fields.
    revealed_radius = 4.1
    local unseen_grass = entity(2423, "grass", 0, -8)
    unseen_grass.action = "PICK"
    nearby = {unseen_grass}
    packet = exchange(nil)
    assert(packet.observation.targets[1].approach.reachable == false
        and packet.observation.targets[1].approach.reason == "unrevealed")
    exchange({id = "unrevealed-gap-harvest", verb = "harvest", args = {target_id = "2423"}})
    packet = exchange(nil)
    assert(result(packet, "unrevealed-gap-harvest").status == "failed" and #dispatched == dispatches_before)

    -- This metadata is fresh rather than a blacklist. The same sighting can
    -- become directly reachable after the actor moves or the route changes.
    revealed_radius, close_gap, nearby = 100, true, {across_grass}
    packet = exchange(nil)
    assert(packet.observation.targets[1].approach.reachable)
    exchange({id = "restored-land-harvest", verb = "harvest", args = {target_id = "2420"}})
    assert(#dispatched == dispatches_before + 1 and dispatched[#dispatched].target == across_grass)
    exchange({id = "stop-restored-land-harvest", verb = "stop", args = {}})
    exchange(nil)

    -- Meat-animal lookouts need the same verified approach as gathered
    -- resources, including their shared threat record. Losing sight never
    -- turns a prior snapshot into authority to attack a stale native GUID.
    local prey_bird = entity(2424, "tallbird", -12, 0)
    local prey_beefalo = entity(2425, "beefalo", -16, 0)
    for _, prey in ipairs({prey_bird, prey_beefalo}) do
        prey.action, prey.replica.combat, prey.tags.hostile = "ATTACK", {}, true
    end
    nearby = {prey_bird, prey_beefalo}
    packet = exchange(nil)
    local prey_snapshot = packet.observation.targets
    for _, target in ipairs(prey_snapshot) do
        assert(target.action == "ATTACK" and target.approach.reachable and target.approach.reason == "clear")
    end
    for _, threat in ipairs(packet.observation.threats) do assert(threat.approach.reachable) end
    close_gap, prey_bird.x, nearby = false, 6, {prey_bird}
    packet = exchange(nil)
    assert(packet.observation.targets[1].approach.reachable == false
        and packet.observation.targets[1].approach.reason == "water")
    assert(prey_snapshot[1].approach.reachable and prey_snapshot[2].approach.reachable,
        "New prey observation mutated an earlier lookout snapshot")
    nearby = {}
    packet = exchange(nil)
    assert(#packet.observation.targets == 0)
    local fresh_bird = entity(2426, "tallbird", -12, 0)
    local fresh_beefalo = entity(2427, "beefalo", -16, 0)
    for _, prey in ipairs({fresh_bird, fresh_beefalo}) do
        prey.action, prey.replica.combat = "ATTACK", {}
    end
    nearby = {fresh_bird, fresh_beefalo}
    packet = exchange(nil)
    assert(#packet.observation.targets == 2)
    for _, target in ipairs(packet.observation.targets) do
        assert((target.target_id == "2426" or target.target_id == "2427") and target.approach.reachable)
    end
    revealed_radius = 4.1
    packet = exchange(nil)
    for _, target in ipairs(packet.observation.targets) do
        assert(target.approach.reachable == false and target.approach.reason == "unrevealed")
    end
    revealed_radius = 100
    C.world_id("test-world-save-a")
    do
        local scorch = entity(7430, "burntground", 1, 0)
        local vein, boulder = entity(7431, "rock2", 4, 0), entity(7432, "rock1", 6, 0)
        vein.tags.MINE_workable, boulder.tags.MINE_workable = true, true
        px, pz = 0, 0
        G.TheWorld.Map.GetTileAtPoint = function(_, x, _, z) assert_revealed(x,z); return 42 end
        G.INVERTED_WORLD_TILES = {[42] = "DIRT"}
        nearby = {scorch, vein}
        assert(#exchange(nil).observation.structures == 0, "One boulder beside scorched dirt is ambiguous")
        nearby = {scorch, vein, boulder, entity(7433, "wormhole", 10, 0), entity(7434, "multiplayer_portal", 12, 0),
            entity(7435, "cave_entrance_open", 15, 0), entity(7436, "rock_moon", 14, 1)}
        local landmarks = {}
        for _, sighting in ipairs(exchange(nil).observation.structures) do landmarks[sighting.prefab] = true end
        assert(landmarks.burntground and landmarks.wormhole and landmarks.multiplayer_portal and landmarks.cave_entrance_open and landmarks.rock_moon)
        G.INVERTED_WORLD_TILES = {[42] = "GRASS"}
        for _, sighting in ipairs(exchange(nil).observation.structures) do assert(sighting.prefab ~= "burntground") end
        nearby = {}
    end
    do
        local saved_creep, saved_vision = G.TheWorld.GroundCreep, G.CanEntitySeePoint
        px, pz, cave, coast_radius, revealed_radius = 0, 0, true, 32, 24
        G.CanEntitySeePoint = function(_, x, _, z) return radius(x, z) <= 8 end
        G.TheWorld.GroundCreep = {OnCreep = function(_, x, _, z)
            assert_revealed(x, z)
            assert(radius(x, z) <= 8, "Sampled webbing beyond visible light")
            return z > 2 and math.abs(x) < 1
        end}
        exchange({id="webbed-center", verb="move_to", args={x=0,z=6,avoid_webs=true}})
        local rejected = result(exchange(nil), "webbed-center")
        assert(rejected.status == "failed" and rejected.error:find("webbed ground"), rejected.error)
        exchange({id="clear-web-edge", verb="move_to", args={x=-6,z=0,avoid_webs=true}})
        pending("clear-web-edge")
        px = -6
        assert(result(exchange(nil), "clear-web-edge").status == "succeeded")
        -- The original and remaining chords are dry but native movement
        -- has veered toward creep. Interrupt while the player is still clear.
        px, pz = -2, 0
        exchange({id="curved-lip", verb="move_to", args={x=-2,z=6,avoid_webs=true}})
        pending("curved-lip")
        px, pz = -1.4, 1
        local curved = result(exchange(nil), "curved-lip")
        assert(curved.status == "failed" and curved.error:find("reaches visible webbed ground"), curved.error)
        for _, shard in ipairs({false,true}) do
            cave, px, pz = shard, -2, 0
            local id = shard and "cave-web-on-route" or "surface-web-on-route"
            exchange({id=id, verb="move_to", args={x=5,z=6,native_route=true}})
            pending(id)
            px, pz = -1.4, 1
            local interrupted = result(exchange(nil), id)
            assert(interrupted.status == "failed" and interrupted.error:find("webbed ground"), interrupted.error)
        end
        local saved_passable, saved_hand, saved_light = G.TheWorld.Map.IsPassableAtPoint, equips.hands, player.IsInLight
        local saved_stop, saved_master = controller.RemoteStopWalking, controller.ismastersim
        local walk, released
        controller.ismastersim = false
        controller.RemoteDirectWalking = function(_, x, z) walk = {x=x, z=z}; released = false end
        controller.RemoteStopWalking = function() released = true end
        player.IsInLight = function() return true end
        equips.hands = entity(7437, "lantern")
        equips.hands.replica.inventoryitem = {classified = {percentused = {value = function() return 75 end}}}
        G.TheWorld.Map.IsPassableAtPoint = function(_, x) return x < 0.5 end
        px, pz = 0, 2.25
        local clicks = #dispatched
        exchange({id="boundary-web-walk", verb="follow_cave_edge", args={x=0.4,z=6,void_x=1,void_z=2.25}})
        pending("boundary-web-walk")
        assert(walk and walk.x > 0 and walk.z > 0 and #dispatched == clicks,
            "Push outward and sideways using held directional input")
        px, pz = 0.4, 5.8
        local arrived = result(exchange(nil), "boundary-web-walk")
        assert(arrived.status == "succeeded" and arrived.result.directional and arrived.result.on_web and released)
        assert(arrived.result.landing.x==px and arrived.result.landing.web and arrived.result.end_reason=="arrived")
        exchange({id="edge-interrupted", verb="follow_cave_edge", args={x=0.4,z=7.5,void_x=1,void_z=5.8}})
        pending("edge-interrupted")
        px,pz=0.35,6.3
        exchange({id="interrupt-edge", owner_id="owner:edge-interrupted", verb="stop",args={action_id="edge-interrupted"}})
        local partial=result(exchange(nil),"edge-interrupted")
        assert(partial.status=="cancelled" and partial.result.end_reason=="interrupted" and partial.result.landing.z==pz)
        controller.RemoteDirectWalking, controller.RemoteStopWalking, controller.ismastersim = nil, saved_stop, saved_master
        G.TheWorld.Map.IsPassableAtPoint, equips.hands, player.IsInLight = saved_passable, saved_hand, saved_light
        G.TheWorld.GroundCreep, G.CanEntitySeePoint = saved_creep, saved_vision
    end
    G.TheWorld.Map, G.TheWorld.HasTag = saved_map, saved_has_tag
    player.Transform.GetWorldPosition, player.CanSeePointOnMiniMap = saved_position, saved_revealed
    G.RoadManager, G.GROUND_NAMES, G.INVERTED_WORLD_TILES = saved_roads, saved_names, saved_tiles
end

-- Both ends of a natural cave passage are native scene actions. The work
-- receipt binds a newly opened mouth and its drops to the original plug.
do
    local saved_nearby, saved_hand, saved_state = nearby, equips.hands, G.TheWorld.state
    local saved_tags, saved_name = G.TheWorld.HasTag, G.TheNet.GetServerName
    local cave = false
    G.TheWorld.HasTag = function(_, tag) return cave and tag == "cave" end
    G.TheNet.GetServerName = function() return "private-cave-fixture" end
    G.TheWorld.state = {cycles = 0, phase = "day", season = "autumn", time = 0.1}
    local plug = entity(8200, "cave_entrance", 3, 0)
    plug.action, plug.tags.MINE_workable = "MINE", true
    equips.hands, nearby = entity(8201, "pickaxe"), {plug}
    packet = exchange({id = "mine-sinkhole", verb = "work", args = {target_id = "8200", action = "MINE"}})
    assert(packet.observation.targets[1].action == "MINE" and packet.observation.targets[1].required_tool == "pickaxe")
    assert(dispatched[#dispatched].target == plug)
    plug.valid = false
    local rock, flint = entity(8202, "rocks", 3, 0), entity(8203, "flint", 3, 0)
    rock.action, flint.action, nearby = "PICKUP", "PICKUP", {rock, flint}
    pending("mine-sinkhole")
    local mouth = entity(8204, "cave_entrance_open", 3, 0)
    nearby = {mouth, rock, flint}
    packet = exchange(nil)
    local work = result(packet, "mine-sinkhole")
    assert(work and work.result.opened_target_id == "8204" and #work.result.drops == 2)
    assert(packet.observation.structures[1].travel_available == false)
    exchange({id = "disconnected-passage", verb = "cave_travel", args = {target_id = "8204"}})
    assert(result(exchange(nil), "disconnected-passage").status == "failed")
    local stairs = entity(8205, "cave_exit", 3, 0)
    mouth.action, stairs.action = "MIGRATE", "MIGRATE"
    for _, passage in ipairs({mouth, stairs}) do
        nearby = {passage}
        local id = "travel-" .. passage.prefab
        local target_id = tostring(passage.GUID)
        local command = {id = id, verb = "cave_travel", args = {target_id = target_id}}
        packet = exchange(command)
        assert(packet.observation.world.server_name == "private-cave-fixture")
        local mark = packet.observation.structures[1]
        assert(mark.target_id == target_id and mark.travel_available and mark.map_visible and mark.x == 3 and mark.z == 0)
        assert(dispatched[#dispatched].action == G.ACTIONS.MIGRATE and dispatched[#dispatched].target == passage)
        local count = #dispatched
        local receipt = result(exchange(command), id)
        assert(receipt.status == "succeeded" and receipt.result.travel_started and receipt.result.target_id == target_id)
        assert(receipt.result.to_shard == (cave and "surface" or "caves") and #dispatched == count)
        cave = true
    end
    -- The surface clock can say afternoon in total cave darkness.
    equips.hands, nearby = nil, {}
    exchange({id = "underground-day-torch", verb = "craft", args = {recipe = "torch"}})
    equips.hands = entity(8206, "torch")
    local uses = #used
    local crafted = result(exchange(nil), "underground-day-torch")
    assert(crafted.status == "succeeded" and not crafted.result.stowed and #used == uses)
    G.TheWorld.HasTag, G.TheNet.GetServerName, G.TheWorld.state = saved_tags, saved_name, saved_state
    nearby, equips.hands = saved_nearby, saved_hand
end

-- Each head parasite must actually detach, including with a full pack.
for index, prefab in ipairs({"slurper", "bat_boss", "bat_boss_shadow"}) do
    local previous_head, previous_drop, previous_full = equips.head, inv.DropItemFromInvTile, inv.IsFull
    local creature = entity(12000 + index, prefab, 2, 0)
    local id = "detach-" .. prefab
    local dropped
    equips.head = creature
    inv.IsFull = function() return true end
    inv.DropItemFromInvTile = function(_, item) dropped = item end
    exchange({id = id, verb = "unequip", args = {item_id = tostring(creature.GUID)}})
    assert(dropped == creature)
    pending(id)
    equips.head, creature.visible = nil, false
    pending(id)
    creature.visible = true
    local receipt = result(exchange(nil), id)
    assert(receipt.status == "succeeded" and receipt.result.prefab == prefab
        and receipt.result.detached and not receipt.result.retained)
    equips.head, inv.DropItemFromInvTile, inv.IsFull = previous_head, previous_drop, previous_full
end

-- Hidden meat stays outside the builder's inventory totals. Both halves of
-- a native transfer must replicate even when game stacks merge or split.
do
    local old_slot, old_get, old_move = G.EQUIPSLOTS.BEARD, inv.GetItemInSlot, inv.MoveItemFromAllOfSlot
    local calls, stored = {}, {}
    G.EQUIPSLOTS.BEARD = "beard"
    local sack = entity(8220, "beard_sack_1")
    local meat = entity(8221, "meat")
    meat.count, items[47] = 2, meat
    local function move(_, slot, dest) calls[#calls + 1] = {slot = slot, dest = dest} end
    local container = {IsOpenedBy = function(_, who) return who == player end, IsBusy = function() return false end,
        GetNumSlots = function() return 1 end, GetItems = function() return stored end,
        GetItemInSlot = function(_, slot) return stored[slot] end, MoveItemFromAllOfSlot = move}
    sack.replica.container = container
    inv.GetItemInSlot, inv.MoveItemFromAllOfSlot = function(_, slot) return items[slot] end, move
    exchange({id = "no-beard", verb = "beard_transfer", args = {item_id = "8221", direction = "store"}})
    assert(result(exchange(nil), "no-beard").status == "failed" and #calls == 0)
    equips.beard = sack
    packet = exchange({id = "hide-meat", verb = "beard_transfer", args = {item_id = "8221", direction = "store"}})
    local carried = packet.observation.inventory.counts.meat
    assert(calls[1].slot == 47 and calls[1].dest == sack)
    items[47] = nil
    pending("hide-meat")
    stored[1] = meat
    packet = exchange(nil)
    local hidden = result(packet, "hide-meat")
    assert(hidden.status == "succeeded" and hidden.result.hidden == 2 and hidden.result.carried == carried - 2)
    assert(packet.observation.inventory.beard.items[1].item_id == "8221")
    exchange({id = "recover-meat", verb = "beard_transfer", args = {item_id = "8221", direction = "withdraw"}})
    assert(calls[2].slot == 1 and calls[2].dest == player)
    stored[1] = nil
    pending("recover-meat")
    items[47] = meat
    local recovered = result(exchange(nil), "recover-meat")
    assert(recovered.status == "succeeded" and recovered.result.hidden == 0 and recovered.result.carried == carried)
    equips.beard, items[47] = nil, nil
    G.EQUIPSLOTS.BEARD, inv.GetItemInSlot, inv.MoveItemFromAllOfSlot = old_slot, old_get, old_move
end

-- Movement or a jump animation alone cannot prove the destination.
do
    local saved_nearby, saved_position, saved_distance = nearby, player.Transform.GetWorldPosition, player.GetDistanceSqToInst
    local entry, exit = entity(8210, "wormhole", 3, 0), entity(8211, "wormhole", 121, 0)
    local px = 0
    player.Transform.GetWorldPosition = function() return px, 0, 0 end
    player.GetDistanceSqToInst = function(_, target) return (target.x - px)^2 + target.z^2 end
    entry.action, exit.action, nearby = "JUMPIN", "JUMPIN", {entry}
    packet = exchange({id = "wormhole", verb = "wormhole_travel", args = {target_id = "8210"}})
    assert(packet.observation.structures[1].travel_available and dispatched[#dispatched].target == entry)
    pending("wormhole")
    px, nearby = 120, {}
    pending("wormhole")
    nearby = {exit}
    local receipt = result(exchange(nil), "wormhole")
    assert(receipt.status == "succeeded" and receipt.result.from.x == 3 and receipt.result.to.x == 121)
    assert(receipt.result.target_id == "8210" and receipt.result.arrival_id == "8211")
    nearby, player.Transform.GetWorldPosition, player.GetDistanceSqToInst = saved_nearby, saved_position, saved_distance
end

for _, prefab in ipairs({"green_cap", "blue_cap", "meat"}) do
    local raw = entity(8230, prefab)
    local roasted = entity(8231, prefab == "meat" and "cookedmeat" or prefab .. "_cooked")
    local id = "cook-cap-proof-" .. prefab
    local fire = entity(8232, "campfire", 2, 0)
    local old_nearby, old_master = nearby, controller.ismastersim
    local picker = player.components.playeractionpicker
    local sent = 0
    G.ACTIONS.COOK = {id = "COOK"}
    raw.count, items[47], nearby = 2, raw, {fire}
    controller.ismastersim = false
    picker.GetUseItemActions = function(_, target, useitem, right)
        assert(target == fire and useitem == raw and right == false)
        return {{action = G.ACTIONS.COOK, target = target, invobject = raw}}
    end
    controller.RemoteControllerUseItemOnSceneFromInvTile = function(_, action, item)
        assert(action.action == G.ACTIONS.COOK and action.target == fire and item == raw)
        sent = sent + 1
    end
    exchange({id = id, verb = "cook_" .. prefab, args = {item_id = "8230", target_id = "8232"}})
    pending(id)
    raw.count = 1
    pending(id)
    items[48] = roasted
    local receipt = result(exchange(nil), id)
    assert(sent == 1 and receipt.status == "succeeded" and receipt.result.product == roasted.prefab)
    controller.ismastersim, controller.RemoteControllerUseItemOnSceneFromInvTile = old_master, nil
    picker.GetUseItemActions, items[47], items[48], nearby = nil, nil, nil, old_nearby
end

for _, fuel in ipairs({100,12}) do
    local held, old_light, old_nearby, old_shard = equips.hands, player.IsInLight, nearby, G.TheWorld.HasTag
    local backup = entity(8240, fuel == 100 and "torch" or "lantern")
    backup.replica.equippable = {EquipSlot = function() return "hands" end}
    backup.replica.inventoryitem = {classified = {percentused = {value = function() return fuel end}}}
    G.TheWorld.HasTag = function(_, tag) return tag == "cave" end
    player.IsInLight = function() return false end
    items[47], nearby, equips.hands = backup, {}, nil
    C.control({bridge_id = "guard-light-test", owner_id = "cave-guard", intent = "run"})
    exchange(nil)
    local calls, crafts = #used, #built
    C.watchdog()
    assert(#used == calls + 1 and used[#used] == backup and #built == crafts,
        "An armed cave survivor needs any usable light before starting a craft in darkness")
    C.watchdog()
    assert(#used == calls + 1, "Wait for the equipped replica before issuing another light action")
    equips.hands, items[47] = backup, nil
    C.watchdog()
    equips.hands, nearby, player.IsInLight, G.TheWorld.HasTag = held, old_nearby, old_light, old_shard
    C.control({bridge_id = "guard-light-test", intent = "release"})
    exchange(nil)
end

do
    local old_head, old_hands, old_shard, old_nearby = equips.head, equips.hands, G.TheWorld.HasTag, nearby
    local function helmet(id, percent)
        local item = entity(id, "footballhat")
        item.action = "EQUIP"
        item.replica.equippable = {EquipSlot = function() return "head" end}
        item.replica.inventoryitem = {classified = {percentused = {value = function() return percent end}}}
        return item
    end
    local worn, spare = helmet(8241, 12), helmet(8242, 82)
    local lamp = entity(8243, "lantern")
    lamp.replica.inventoryitem = {classified = {percentused = {value = function() return 85 end}}}
    G.TheWorld.HasTag = function(_, tag) return tag == "cave" end
    equips.head, equips.hands, items[47], nearby = spare, lamp, worn, {}
    C.control({bridge_id = "armor-rotation", owner_id = "cave-armor", intent = "run", keep_defense = true})
    exchange(nil)
    C.frame()
    local calls = #used
    C.watchdog()
    assert(#used == calls + 1 and used[#used] == worn, "Use the weakest football helmet during clearance")
    C.advance(0.3)
    C.watchdog()
    assert(#used == calls + 1, "Wait for native equipment replication")
    equips.head, items[47] = worn, spare
    C.advance(0.3)
    C.watchdog()
    assert(#used == calls + 1, "Do not switch away from the usable worn helmet")
    equips.head = nil
    C.advance(0.3)
    C.watchdog()
    assert(#used == calls + 2 and used[#used] == spare, "Use the stronger spare after the worn helmet breaks")
    equips.head, items[47] = spare, worn
    C.advance(0.3)
    C.watchdog()
    local slurper = entity(8247, "slurper")
    slurper.replica.equippable = {EquipSlot = function() return "head" end}
    equips.head = slurper
    local before_slurp = #used
    C.advance(0.3)
    C.watchdog()
    assert(#used == before_slurp + 1 and used[#used] == slurper, "Knock off the attached Slurper before equipping a helmet")
    equips.head = nil
    C.advance(0.2)
    C.watchdog()
    assert(#used == before_slurp + 2 and used[#used] == worn, "Immediately request a carried helmet after the Slurper comes off")
    local drop, drops = inv.DropItemFromInvTile, {}
    inv.DropItemFromInvTile = function(_, item, single)
        assert(single == false)
        drops[#drops+1] = item
    end
    local bat = entity(8248, "bat_boss")
    equips.head, items[47] = bat, nil
    C.advance(0.4)
    C.watchdog()
    C.watchdog()
    assert(#drops == 1 and drops[1] == bat, "A second bite must detach with no spare helmet without spamming the native action")
    C.advance(0.4)
    C.watchdog()
    assert(#drops == 2 and drops[2] == bat, "Retry while the parasite is still attached, within the stun window")
    equips.head, items[47] = nil, spare
    C.advance(0.1)
    C.watchdog()
    assert(#drops == 2 and used[#used] == spare, "Replace the helmet as soon as the bat detaches")
    inv.DropItemFromInvTile = drop
    equips.head, equips.hands, items[47], nearby, G.TheWorld.HasTag = old_head, old_hands, nil, old_nearby, old_shard
    C.control({bridge_id = "armor-rotation", owner_id = "cave-armor", intent = "run"})
    exchange({id = "halt-armor-rotation", verb = "stop", args = {}})
end

do
    local old_items, old_equips, old_overflow, old_nearby = items, equips, overflow, nearby
    local old_shard, old_has_tag = G.TheWorld.HasTag, player.HasTag
    local old_rope, old_hat = G.AllRecipes.rope, G.AllRecipes.footballhat
    local lamp, pigskin = entity(8250, "lantern"), entity(8251, "pigskin")
    lamp.replica.inventoryitem = {classified = {percentused = {value = function() return 85 end}}}
    G.AllRecipes.rope = {name = "rope", product = "rope", ingredients = {{type = "cutgrass", amount = 3}}, level = {}}
    G.AllRecipes.footballhat = {name = "footballhat", product = "footballhat",
        ingredients = {{type = "rope", amount = 1}, {type = "pigskin", amount = 1}}, level = {}}
    G.TheWorld.HasTag = function(_, tag) return tag == "cave" end
    player.HasTag = function(self, tag) return tag ~= "moving" and old_has_tag(self, tag) end
    local grass = entity(8254, "cutgrass")
    grass.count = 3
    items, equips, overflow, nearby = {[45] = grass, [46] = pigskin}, {hands = lamp}, {}, {}
    C.advance(1)
    C.watchdog()
    C.control({bridge_id = "armor-provision", owner_id = "cave-armor", intent = "run", keep_defense = true})
    exchange(nil)
    C.frame()
    local builds, uses = #built, #used
    C.advance(0.3); C.watchdog()
    assert(#built == builds + 1 and built[#built] == "rope", "Start the replacement with carried light")
    C.advance(0.3); C.watchdog()
    assert(#built == builds + 1 and exchange(nil).observation.player.busy, "Wait for replicated rope")
    items[45], items[47] = nil, entity(8252, "rope")
    C.advance(0.3); C.watchdog()
    assert(#built == builds + 2 and built[#built] == "footballhat", "Craft the helmet once the rope exists")
    local replacement = entity(8253, "footballhat")
    replacement.action = "EQUIP"
    replacement.replica.equippable = {EquipSlot = function() return "head" end}
    replacement.replica.inventoryitem = {classified = {percentused = {value = function() return 100 end}}}
    items[46], items[47] = nil, replacement
    C.advance(0.3); C.watchdog()
    assert(#used == uses + 1 and used[#used] == replacement, "Equip the confirmed replacement immediately")
    items, equips, overflow, nearby = old_items, old_equips, old_overflow, old_nearby
    G.TheWorld.HasTag, player.HasTag = old_shard, old_has_tag
    G.AllRecipes.rope, G.AllRecipes.footballhat = old_rope, old_hat
    exchange({id = "halt-armor-provision", verb = "stop", args = {}})
end

-- Native disconnect can retain a player behind its modal. It must terminate
-- work and suppress gameplay observations until the simulation resets.
do
    local x, _, z = player.Transform:GetWorldPosition()
    local tree = entity(8260, "evergreen", x + 3, z)
    tree.action, tree.tags.CHOP_workable = "CHOP", true
    G.TheWorld.state.phase, nearby, equips.hands = "day", {tree}, axe
    exchange({id="disconnect-work",verb="work",args={target_id="8260"}})
    assert(G.OnNetworkDisconnect("E_CONNECTION_LOST",true,false) == "native-disconnect")
    assert(C.disconnect_args()[1] == "E_CONNECTION_LOST" and C.disconnect_args()[2] == true and C.disconnect_args()[3] == false)
    C.watchdog()
    packet = exchange(nil)
    assert(packet.lifecycle == "disconnected" and packet.observation.player == nil)
    assert(result(packet,"disconnect-work").status == "failed")
end

TEST_GAMEPLAY_PASSED = true
