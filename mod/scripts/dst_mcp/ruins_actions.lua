-- Ruins & Expedition Action Helpers (`DST_MCP_RuinsActions`):
--   1. Priority `loot_container` (with default minotaurchest priority & `remaining_items` peek).
--   2. Expanded MCP `play_pan_flute` (bishops, ordinary + nightmare monkeys, nightmare rook/knight).
--   3. Wilson `beard_sack_1/2/3` container visibility for `inventory()` and `recorder.lua`.
--   4. `combat_rl` Pan Flute 15 Hz cast-lock, confirmed-vs-interrupted telemetry, last-charge reserve,
--      and fresh-weapon floor check for `live_craft_guard`.
-- 100% DST Client Mod Sandbox & `strict.lua` safe (zero HTTP/MCP references).

local G = GLOBAL
local _type = G.type

local M = {}

M.DEFAULT_MINOTAURCHEST_PRIORITY = {
    "yellowstaff",
    "ruinshat",
    "armorruins",
    "yellowamulet",
    "ruins_bat",
    "minotaurhorn",
    "orangestaff",
    "greenstaff",
    "greengem",
    "yellowgem",
    "orangegem",
    "thulecite",
    "thulecite_pieces",
}

local BEARD_SACK_PREFABS = {
    beard_sack_1 = true,
    beard_sack_2 = true,
    beard_sack_3 = true,
}

local function r2(math_lib, v)
    if _type(v) ~= "number" or v ~= v or v == math_lib.huge or v == -math_lib.huge then return nil end
    return math_lib.floor(v * 100 + 0.5) / 100
end

local function read_item_pct(ent)
    local cl = ent and ent.replica and ent.replica.inventoryitem and ent.replica.inventoryitem.classified
    if not cl then return nil, nil end
    local pct = cl.percentused and cl.percentused.value and cl.percentused:value()
    local per = cl.perish and cl.perish.value and cl.perish:value()
    local p_used = (pct ~= nil and pct ~= 255) and (pct / 100) or nil
    local p_per = (per ~= nil and per ~= 63) and (per / 62) or nil
    return p_used, p_per
end

-- Inspect Wilson's equipped beard sack (`beard_sack_1/2/3`).
-- When `allow_closed == true`, read replicated container items even if `IsOpenedBy(player)` is false.
function M.beard_container(G, player, allow_closed)
    local inv = player and player.replica and player.replica.inventory
    if not inv then return nil, nil end
    local slot = G.EQUIPSLOTS and G.EQUIPSLOTS.BEARD
    local sack = slot and inv.GetEquippedItem and inv:GetEquippedItem(slot) or nil
    if not sack and inv.GetEquips then
        for _, eq in G.pairs(inv:GetEquips() or {}) do
            if eq and eq:IsValid() and BEARD_SACK_PREFABS[eq.prefab] then
                sack = eq
                break
            end
        end
    end
    local container = sack and sack.replica and sack.replica.container
    if not container then return nil, nil end
    if allow_closed == true then
        if container.GetItems then return sack, container end
        return nil, nil
    end
    if container.IsOpenedBy and container:IsOpenedBy(player) then
        return sack, container
    end
    return nil, nil
end

-- Compact beard sack summary for passive recorder frames & observations.
function M.summarize_beard(G, player)
    local sack, container = M.beard_container(G, player, true)
    if not (sack and container and container.GetItems) then return nil end
    local counts, items = {}, {}
    local raw_items = container:GetItems() or {}
    local num_slots = (container.GetNumSlots and container:GetNumSlots()) or 0
    for slot, ent in G.pairs(raw_items) do
        if ent and ent:IsValid() then
            local stk = ent.replica and ent.replica.stackable
            local cnt = (stk and stk.StackSize and stk:StackSize()) or 1
            local p_used, p_per = read_item_pct(ent)
            local rec = {
                item_id = G.tostring(ent.GUID),
                slot = slot,
                prefab = ent.prefab,
                count = cnt,
            }
            if p_used ~= nil then rec.percent = r2(G.math, p_used) end
            if p_per ~= nil then rec.perish_percent = r2(G.math, p_per) end
            items[#items + 1] = rec
            counts[ent.prefab] = (counts[ent.prefab] or 0) + cnt
        end
    end
    G.table.sort(items, function(a, b)
        local sa = G.tonumber(a.slot) or 0
        local sb = G.tonumber(b.slot) or 0
        if sa ~= sb then return sa < sb end
        return (a.item_id or "") < (b.item_id or "")
    end)
    return {
        sack_id = G.tostring(sack.GUID),
        sack_prefab = sack.prefab,
        slots = num_slots,
        counts = counts,
        items = items,
    }
end

-- Expanded Pan Flute sleep/target helpers.
function M.pan_flute_sleeping(mob)
    if not mob or not mob:IsValid() then return false end
    if mob:HasTag("sleeping") then return true end
    local anim = mob.AnimState
    return anim and anim.IsCurrentAnimation
        and (anim:IsCurrentAnimation("sleep_pre") or anim:IsCurrentAnimation("sleep_loop") or anim:IsCurrentAnimation("sleep_pst"))
        or false
end

function M.is_pan_flute_target(mob)
    if not mob or not mob:IsValid() then return false end
    local pr = mob.prefab
    if pr == "bishop" or pr == "bishop_nightmare"
        or pr == "monkey" or pr == "monkey_nightmare"
        or pr == "rook_nightmare" or pr == "knight_nightmare" then
        return true
    end
    return false
end

function M.start_play_pan_flute(ctx, command)
    local G = ctx.G
    local args = command.args or {}
    local player = ctx.require_player()
    local item, record = ctx.owned_item(args.item_id)
    if item.prefab ~= "panflute" or not record.percent or record.percent <= 0 then
        G.error("Choose a carried Pan Flute with a verified charge")
    end
    if record.percent <= 0.1 and args.use_last_charge ~= true then
        G.error("The last Pan Flute charge is reserved")
    end
    local x, _, z = player.Transform:GetWorldPosition()
    local radius = G.TUNING and G.TUNING.PANFLUTE_SLEEPRANGE or 15
    local waking_targets = {}
    for _, mob in G.ipairs(G.TheSim:FindEntities(x, 0, z, radius, {"sleeper"})) do
        if M.is_pan_flute_target(mob)
            and ctx.visible(mob, radius) and not mob:HasTag("isdead") and not M.pan_flute_sleeping(mob) then
            waking_targets[#waking_targets + 1] = mob.GUID
        end
    end
    if #waking_targets == 0 then
        G.error("No awake bishop, Splumonkey, or Ruins clockwork is visible within flute range")
    end
    ctx.native_item_action(item, "PLAY")
    return {
        id = command.id,
        verb = command.verb,
        item_id = record.item_id,
        before = record.percent,
        waking_targets = waking_targets,
        deadline = ctx.now() + 7,
    }
end

function M.update_play_pan_flute(ctx, job)
    local G = ctx.G
    local remaining = job.before <= 0.1 and 0 or nil
    for _, item in G.ipairs(ctx.inventory().items) do
        if item.item_id == job.item_id then remaining = item.percent; break end
    end
    if remaining and G.math.abs(job.before - remaining - 0.1) < 0.02 then
        local asleep = {}
        for _, id in G.ipairs(job.waking_targets) do
            local mob = G.Ents[id]
            if ctx.visible(mob) and M.pan_flute_sleeping(mob) then
                asleep[#asleep + 1] = G.tostring(id)
            end
        end
        ctx.finish(job.id, "succeeded", {
            item_id = job.item_id,
            percent_before = job.before,
            percent_after = remaining,
            slept_target_ids = asleep,
        })
    end
end

-- Priority `loot_container` implementation.
local function build_priority_rank(G, prefab, raw_priority)
    local list = nil
    if G.type(raw_priority) == "table" and #raw_priority > 0 then
        list = raw_priority
    elseif prefab == "minotaurchest" then
        list = M.DEFAULT_MINOTAURCHEST_PRIORITY
    end
    local rank = {}
    if list then
        for i, pr in G.ipairs(list) do
            if G.type(pr) == "string" and #pr > 0 and rank[pr] == nil then
                rank[pr] = i
            end
        end
    end
    return rank
end

local function build_remaining_summaries(G, container, items)
    local rem, rem_items = {}, {}
    local n_slots = container:GetNumSlots()
    for slot = 1, n_slots do
        local ent = items[slot]
        if ent and ent:IsValid() then
            local st = ent.replica and ent.replica.stackable
            local cnt = (st and st.StackSize and st:StackSize()) or 1
            local p_used, p_per = read_item_pct(ent)
            rem[#rem + 1] = {prefab = ent.prefab, count = cnt}
            local peek = {slot = slot, prefab = ent.prefab, count = cnt}
            if p_used ~= nil then peek.percent = r2(G.math, p_used) end
            if p_per ~= nil then peek.perish_percent = r2(G.math, p_per) end
            rem_items[#rem_items + 1] = peek
        end
    end
    return rem, rem_items
end

function M.start_loot_container(ctx, command)
    local G = ctx.G
    local args = command.args or {}
    local player = ctx.require_player()
    local target = G.Ents[G.tonumber(args.target_id)]
    if not target or not target:IsValid() then G.error("Container is no longer present") end
    if not ctx.visible(target) then G.error("Container is outside the observed area") end
    if not (target.replica and target.replica.container) then G.error("Target has no container") end
    local action = ctx.action_for(target, "RUMMAGE")
    if not action and not target.replica.container:IsOpenedBy(player) then
        G.error("Native RUMMAGE action unavailable on container")
    end
    local priority_rank = build_priority_rank(G, target.prefab, args.priority)
    local job = {
        id = command.id,
        verb = "loot_container",
        target_id = target.GUID,
        prefab = target.prefab,
        priority_rank = priority_rank,
        looted = {},
        next_open = 0,
        next_move = 0,
        deadline = ctx.now() + 30,
    }
    if not target.replica.container:IsOpenedBy(player) then
        local tx, _, tz = target.Transform:GetWorldPosition()
        ctx.perform(action, target, tx, tz)
        job.next_open = ctx.now() + 1.5
    end
    return job
end

function M.update_loot_container(ctx, job)
    local G = ctx.G
    local player = G.ThePlayer
    local target = G.Ents[job.target_id]
    if not target or not target:IsValid() then G.error("Target container disappeared") end
    local container = target.replica and target.replica.container
    if not container then G.error("Target has no container") end
    local t = ctx.now()
    if not container:IsOpenedBy(player) then
        if t >= (job.next_open or 0) and not player.components.playercontroller:IsBusy() and not player:HasTag("moving") then
            local action = ctx.action_for(target, "RUMMAGE")
            if not action then G.error("Native RUMMAGE action unavailable on container") end
            local tx, _, tz = target.Transform:GetWorldPosition()
            ctx.perform(action, target, tx, tz)
            job.next_open = t + 1.5
        end
        return
    end
    if ctx.inventory_busy(player) or container:IsBusy() then return end
    local items = container:GetItems()
    local rank = job.priority_rank or {}
    local candidates = {}
    local n_slots = container:GetNumSlots()
    for slot = 1, n_slots do
        local ent = items[slot]
        if ent and ent:IsValid() then
            candidates[#candidates + 1] = {slot = slot, ent = ent, prio = rank[ent.prefab] or 1000000}
        end
    end
    if #candidates == 0 then
        ctx.finish(job.id, "succeeded", {
            target_id = G.tostring(job.target_id),
            prefab = target.prefab,
            looted = job.looted,
            remaining = {},
            remaining_items = {},
        })
        return
    end
    G.table.sort(candidates, function(a, b)
        if a.prio ~= b.prio then return a.prio < b.prio end
        return a.slot < b.slot
    end)

    local data = ctx.inventory()
    local chosen = nil
    if not data.full then
        chosen = candidates[1]
    else
        for _, cand in G.ipairs(candidates) do
            local stackable = cand.ent.replica and cand.ent.replica.stackable
            if stackable then
                for _, carried in G.ipairs(data.items) do
                    if carried.prefab == cand.ent.prefab and carried.max_stack and carried.count < carried.max_stack then
                        chosen = cand
                        break
                    end
                end
            end
            if chosen then break end
        end
    end

    if not chosen then
        local rem, rem_items = build_remaining_summaries(G, container, items)
        ctx.finish(job.id, "succeeded", {
            target_id = G.tostring(job.target_id),
            prefab = target.prefab,
            looted = job.looted,
            remaining = rem,
            remaining_items = rem_items,
            inventory_full = true,
        })
        return
    end

    if t < (job.next_move or 0) then return end
    local st = chosen.ent.replica and chosen.ent.replica.stackable
    local cnt = (st and st.StackSize and st:StackSize()) or 1
    job.looted[#job.looted + 1] = {prefab = chosen.ent.prefab, count = cnt}
    container:MoveItemFromAllOfSlot(chosen.slot, player)
    job.next_move = t + 0.35
end

-- Combat RL Pan Flute last-charge reserve & 15 Hz cast-lock helpers.
function M.panflute_min_pct(combat_rl)
    return (combat_rl and combat_rl.use_last_panflute == true) and 0.05 or 0.15
end

function M.start_panflute_cast(G, combat_rl, item, pct_before, t)
    combat_rl.pending_panflute = {
        item = item,
        item_id = G.tostring(item.GUID),
        pct_before = pct_before or 0,
        started_at = t,
        start_deadline = t + 0.60,
        deadline = t + 1.80,
        saw_busy = false,
        busy_ended_at = nil,
    }
end

-- Reconcile an in-flight combat_rl PLAY_PANFLUTE cast.
-- Returns `true` while the cast-lock is active (blocking movement/other verbs so 15 Hz
-- DirectWalking ticks cannot self-cancel PLAY before the server drops 0.1 charge).
function M.reconcile_panflute_cast(G, combat_rl, t, busy, panim, is_electrocuted, is_frozen, item_pct_fn)
    local pf = combat_rl.pending_panflute
    if not pf then return false end

    local item = pf.item
    local pct_now = 0.0
    if item and item:IsValid() then
        pct_now = item_pct_fn(item) or 0.0
    end

    local function record(status, reason)
        combat_rl.panflute_casts = combat_rl.panflute_casts or {}
        combat_rl.panflute_casts[#combat_rl.panflute_casts + 1] = {
            status = status,
            reason = reason,
            item_id = pf.item_id,
            pct_before = r2(G.math, pf.pct_before),
            pct_after = r2(G.math, pct_now),
            t = r2(G.math, t - (combat_rl.started_at or t)),
        }
        if status == "confirmed" then
            combat_rl.panflute_confirmed = (combat_rl.panflute_confirmed or 0) + 1
        else
            combat_rl.panflute_interrupted = (combat_rl.panflute_interrupted or 0) + 1
        end
        combat_rl.pending_panflute = nil
    end

    -- Exact 0.1 charge drop (tolerance 0.02 -> >= 0.08) confirms successful cast!
    if (pf.pct_before - pct_now) >= 0.08 then
        record("confirmed", "charge_dropped")
        return false
    end

    -- Hitstun / electrocution / freeze cancels the cast immediately so Wilson can dodge!
    if panim == "hit" or panim == "hit_darkness" or is_electrocuted or is_frozen then
        record("interrupted", "hitstun")
        return false
    end

    local playing = busy or panim == "flute"
    if playing then
        pf.saw_busy = true
        pf.busy_ended_at = nil
    elseif pf.saw_busy then
        if not pf.busy_ended_at then pf.busy_ended_at = t end
        if (t - pf.busy_ended_at) >= 0.15 then
            record("interrupted", "interrupted")
            return false
        end
    elseif t >= pf.start_deadline then
        record("interrupted", "timeout_no_start")
        return false
    end

    if t >= pf.deadline then
        record("interrupted", "timeout")
        return false
    end

    return true
end

-- Reconcile an in-flight combat_rl CRAFT (torch / armor / weapon) cast.
-- Returns `true` while the craft-lock is active so 15 Hz DirectWalking ticks
-- cannot self-cancel MakeRecipeFromMenu during build_pre / build_loop.
function M.reconcile_pending_craft(G, combat_rl, t, busy, panim, is_electrocuted, is_frozen, cur_count)
    local pc = combat_rl.pending_craft
    if not pc then return false end

    if (cur_count or 0) > (pc.prev_count or 0) then
        combat_rl.crafts_performed = combat_rl.crafts_performed or {}
        combat_rl.crafts_performed[#combat_rl.crafts_performed + 1] = {
            recipe = pc.recipe,
            step = combat_rl.step or pc.step or 0,
            t = r2(G.math, t - (combat_rl.started_at or t)),
        }
        combat_rl.pending_craft = nil
        return false
    end

    if panim == "hit" or panim == "hit_darkness" or is_electrocuted or is_frozen then
        combat_rl.pending_craft = nil
        return false
    end

    local building = busy or panim == "build_pre" or panim == "build_loop"
    if building then
        pc.saw_busy = true
        pc.busy_ended_at = nil
    elseif pc.saw_busy then
        if not pc.busy_ended_at then pc.busy_ended_at = t end
        if (t - pc.busy_ended_at) >= 0.15 then
            combat_rl.pending_craft = nil
            return false
        end
    elseif pc.start_deadline and t >= pc.start_deadline then
        combat_rl.pending_craft = nil
        return false
    end

    if pc.deadline and t >= pc.deadline then
        combat_rl.pending_craft = nil
        return false
    end

    return true
end

-- Fresh weapon floor check for combat_rl `live_craft_guard`:
-- A stale/spoiled Ham Bat (< 50% freshness or < 44 dmg) must NOT block CRAFT_WEAPON!
function M.is_weapon_good_for_craft_guard(prefab, pct, dmg, hits, is_light, is_speed_tool)
    if is_light or is_speed_tool then return false end
    if prefab == "hambat" then
        return (pct or 0) >= 0.50 and (dmg or 0) >= 44.0
    end
    return (dmg or 0) >= 27.0 and (hits or 0) > 15
end

DST_MCP_RuinsActions = M
return M
