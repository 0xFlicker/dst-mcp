-- The pot exposes its slots to its opener. Move a single item at a time
-- through the same replicas as the inventory HUD, then use its Cook button.
local G = GLOBAL
local error, ipairs, pairs = G.error, G.ipairs, G.pairs
local fillers = {
    berries = true, berries_cooked = true, berries_juicy = true, berries_juicy_cooked = true,
    carrot = true, carrot_cooked = true, ice = true,
    green_cap = true, green_cap_cooked = true, blue_cap = true, blue_cap_cooked = true,
    red_cap = true, red_cap_cooked = true,
}

local function contents(container)
    local counts, size, meat = {}, 0, 0
    if container:GetNumSlots() ~= 4 then error("Expected a four-slot crock pot") end
    for slot = 1, 4 do
        local item = container:GetItemInSlot(slot)
        if item then
            local name = item.prefab
            if name == "monstermeat" then meat = meat + 1
            elseif not fillers[name] then error("The crock pot already contains an unsuitable ingredient: " .. name) end
            if item.replica.stackable and item.replica.stackable:StackSize() ~= 1 then
                error("A crock pot slot must contain exactly one ingredient")
            end
            counts[name] = (counts[name] or 0) + 1
            size = size + 1
        end
    end
    if meat > 1 or size - meat > 3 then error("Meatballs need one monster meat and three fillers") end
    return counts, size
end

local function same_counts(a, b)
    for k, v in pairs(a) do if b[k] ~= v then return false end end
    for k, v in pairs(b) do if a[k] ~= v then return false end end
    return true
end

-- Plan the complete remaining recipe before depositing anything. Re-read the
-- source slot for every transfer because a stack can split or leave the pack.
local function next_item(inventory, in_pot, size)
    local meat, filler_count, first_filler = nil, 0, nil
    for _, item in ipairs(inventory.items) do
        if item.location == "inventory" or item.location == "backpack" then
            if item.prefab == "monstermeat" then meat = item
            elseif fillers[item.prefab] then
                first_filler = first_filler or item
                filler_count = filler_count + item.count
            end
        end
    end
    local need_meat = not in_pot.monstermeat
    if (need_meat and not meat) or filler_count < 4 - size - (need_meat and 1 or 0) then
        error("Need one raw monster meat and three supported berry, carrot, mushroom, or ice fillers across Wilson's inventory and the pot")
    end
    return need_meat and meat or first_filler
end

DST_MCP_Cooking = function(api)
    -- When a command stops after Cook, the same pot can finish its witnessed
    -- batch. A pre-existing unobserved dish is never attributed to this recipe.
    local batches = {}
    local function act(pot, verb)
        local action, right = api.action_for(pot, verb)
        if not action then error("The crock pot has no native " .. verb .. " action") end
        local x, _, z = pot.Transform:GetWorldPosition()
        api.require_resource_approach(G.ThePlayer, x, z, pot)
        api.perform(action, pot, x, z, right)
    end

    local function start(command)
        local pot = G.Ents[G.tonumber(command.args.target_id)]
        if not pot or pot.prefab ~= "cookpot" or not api.visible(pot) or pot:HasTag("burnt")
            or not pot.replica.container then error("Choose a visible intact crock pot") end
        local job = {id = command.id, verb = command.verb, owner_id = command.owner_id,
            target_id = pot.GUID, deadline = api.now() + 75, phase = "loading"}
        if batches[pot.GUID] then
            job.phase = "cooking"
        elseif pot:HasTag("donecooking") or not pot.replica.container:CanBeOpened() then
            error("The crock pot already has an unverified batch; leave it intact")
        elseif not pot.replica.container:IsOpenedBy(G.ThePlayer) then
            act(pot, "RUMMAGE")
            job.phase = "opening"
        end
        return job
    end

    local function update(job)
        local pot = G.Ents[job.target_id]
        if not pot or not api.visible(pot) or pot:HasTag("burnt") then error("Lost sight of the intact cooking pot") end
        local player, container = G.ThePlayer, pot.replica.container
        local inv = player.replica.inventory
        if inv:GetActiveItem() then error("Put away the active cursor item before preparing meatballs") end
        if job.phase == "cooking" then
            local batch = batches[pot.GUID]
            if batch.harvested then
                local gained = (api.inventory().counts.meatballs or 0) - batch.before
                if gained == 1 and not pot:HasTag("donecooking") then
                    batches[pot.GUID] = nil
                    return {target_id = G.tostring(pot.GUID), product = "meatballs", count = 1,
                        gained = gained, ingredients = batch.ingredients, harvested = true}
                end
            elseif pot:HasTag("donecooking") then
                batch.before = api.inventory().counts.meatballs or 0
                act(pot, "HARVEST")
                batch.harvested = true
            elseif container:IsOpenedBy(player) and api.now() - batch.started > 5 and not container:IsBusy() then
                batches[pot.GUID] = nil
                error("The Cook button did not start the batch; inspect the pot before retrying")
            end
            return
        end

        if not container:IsOpenedBy(player) then
            if job.phase == "opening" then return end
            error("The crock pot closed while loading; its ingredients remain in their slots")
        end
        job.phase = "loading"
        if container:IsBusy() or inv.classified and inv.classified:IsBusy() then return end
        local inventory = api.inventory()
        local ingredients, size = contents(container)
        if job.transfer then
            local pending = job.transfer
            if not same_counts(ingredients, pending.expected)
                or (inventory.counts[pending.prefab] or 0) ~= pending.before - 1 then
                if api.now() > pending.until_time then error("A single ingredient transfer was not confirmed by both inventory and pot slots") end
                return
            end
            job.transfer = nil
        end
        if size < 4 then
            local item = next_item(inventory, ingredients, size)
            local source = inv
            if item.location == "backpack" then source = inv:GetOverflowContainer() end
            local entity = source and source:GetItemInSlot(item.slot)
            if not entity or G.tostring(entity.GUID) ~= item.item_id then error("The ingredient source slot changed") end
            if source ~= inv and source:IsBusy() then return end
            ingredients[item.prefab] = (ingredients[item.prefab] or 0) + 1
            job.transfer = {prefab = item.prefab, before = inventory.counts[item.prefab], expected = ingredients,
                until_time = api.now() + 6}
            source:MoveItemFromCountOfSlot(item.slot, pot, 1)
            return
        end

        if inventory.full then
            local can_stack = false
            for _, item in ipairs(inventory.items) do
                if item.prefab == "meatballs" and item.max_stack and item.count < item.max_stack then can_stack = true; break end
            end
            if not can_stack then error("Make room to collect the cooked meatballs") end
        end
        local button = container:GetWidget().buttoninfo
        if not button or not button.validfn or not button.validfn(pot) then error("The crock pot's native Cook button is unavailable") end
        button.fn(pot, player)
        batches[pot.GUID] = {ingredients = ingredients, started = api.now()}
        job.phase = "cooking"
    end
    return {start = start, update = update}
end
