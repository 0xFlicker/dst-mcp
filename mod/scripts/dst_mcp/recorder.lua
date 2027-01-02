-- Passive recorder, loaded only by the development adapter on first use.
local G = GLOBAL
local pcall, pairs, ipairs, type, tostring, tonumber, math, table, json = G.pcall, G.pairs, G.ipairs, G.type, G.tostring, G.tonumber, G.math, G.table, G.json

local PLAYER_ANIMS = {
    "run_loop", "run_pre", "run_pst", "idle_loop", "atk", "atk_pre", "hit",
    "quick_eat", "eat", "pickup", "build_pre", "build_loop", "build_pst", "death", "ghost_idle",
}
local AG_ANIMS = {
    "idle", "walk_loop", "taunt", "atk_pre", "paw_loop", "atk", "bite", "gore", "hit",
    "stun_pre", "stun_jump_pre", "stun_loop", "stun_hit", "stun_pst",
    "jump_atk_pre", "jump_atk_loop", "jump_atk_pst", "death",
}
local MOB_ANIMS = {
    "atk_walk_pre", "atk_pre", "atk", "atk_loop", "atk_pst", "warrior_atk",
    "breach_pre", "breach_loop", "breach_pst", "disappear", "appear", "walk_loop", "idle_loop",
}
local PILLAR_ANIMS = {
    "fall1", "fall2", "fall3", "fall4", "break_big", "break_small", "idle1", "idle2", "idle3", "idle4",
}
local SHADOW_PREFABS = {
    crawlinghorror = true, crawlingnightmare = true, terrorbeak = true, nightmarebeak = true,
    ruinsnightmare = true, ruinsnightmare_horn_attack = true,
    spider_dropper = true, spider_warrior = true, spider = true,
}
local TENTACLE_PREFABS = {
    bigshadowtentacle = true, shadowtentacle = true, minotaur_blood_big = true,
}
local LOOT_PREFABS = {
    minotaurchest = true, minotaurhorn = true, atrium_key = true, thulecite = true, thulecite_pieces = true,
    armorruins = true, ruinshat = true, ruins_bat = true, orangestaff = true, yellowstaff = true,
    orangeamulet = true, yellowamulet = true,
    redgem = true, bluegem = true, purplegem = true, yellowgem = true, orangegem = true, greengem = true,
    support_pillar_scaffold_blueprint = true, chesspiece_minotaur_sketch = true,
}
local MELEE_RANK = {
    pocketwatch_weapon = 15, sword_lunarplant = 14, nightsword = 13, glasscutter = 12,
    ruins_bat = 11, spear_wathgrithr_lightning_charged = 10, hambat = 9, tentaclespike = 8,
    trident = 7, spear_wathgrithr_lightning = 6, shieldofterror = 6, spear_wathgrithr = 5,
    batbat = 5, multitool_axe_pickaxe = 4, spear = 4, moonglassaxe = 3, whip = 3,
    goldenaxe = 2, axe = 2, goldenpickaxe = 1, pickaxe = 1,
}
local HEAD_ARMOR = {
    ruinshat = 9, dreadstonehat = 9, slurtlehat = 8, wathgrithr_improvedhat = 7,
    footballhat = 6, wathgrithrhat = 6, beehat = 5, voidclothhat = 6, lunarplanthat = 6,
    eyemaskhat = 6, hivehat = 4, cookiecutterhat = 4, skeletonhat = 4,
}
local BODY_ARMOR = {
    armorskeleton = true, armormarble = true, armor_sanity = true, armorruins = true,
    armordreadstone = true, armorwood = true, armor_voidcloth = true, armor_lunarplant = true,
    armor_bramble = true, armordragonfly = true, armorgrass = true, armorsnurtleshell = true,
}

function DST_MCP_Recorder(demo_rec, session, now, lifecycle, inventory, get_combat, catalog, report_error, summarize_beard, native_rl)
    local demo_endpoint = "http://127.0.0.1:8766/demo"
    local BEARD_SACKS = {beard_sack_1 = true, beard_sack_2 = true, beard_sack_3 = true}
    local combat_species = (catalog and catalog.combat_species) or {}

    local function r2(v)
        if type(v) ~= "number" or v ~= v or v == math.huge or v == -math.huge then return nil end
        return math.floor(v * 100 + 0.5) / 100
    end

    local function detect_anim(ent, list)
        local anim = ent and ent.AnimState
        if not anim or not anim.IsCurrentAnimation then return nil, nil end
        for _, name in ipairs(list) do
            if anim:IsCurrentAnimation(name) then
                return name, anim.GetCurrentAnimationFrame and anim:GetCurrentAnimationFrame() or nil
            end
        end
        return nil, anim.GetCurrentAnimationFrame and anim:GetCurrentAnimationFrame() or nil
    end

    local function refresh_maps()
        demo_rec.rpc_names = {}
        if type(G.RPC) == "table" then
            for k, v in pairs(G.RPC) do if type(v) == "number" then demo_rec.rpc_names[v] = k end end
        end
        demo_rec.action_names = {}
        if type(G.ACTIONS) == "table" then
            for k, v in pairs(G.ACTIONS) do
                if type(v) == "table" and type(v.code) == "number" then demo_rec.action_names[v.code] = k end
            end
        end
        demo_rec.recipe_names = {}
        if type(G.AllRecipes) == "table" then
            for k, v in pairs(G.AllRecipes) do
                if type(v) == "table" and type(v.rpc_id) == "number" then demo_rec.recipe_names[v.rpc_id] = k end
            end
        end
    end

    local function clean_arg(v)
        local tv = type(v)
        if tv == "number" then return r2(v)
        elseif tv == "boolean" or tv == "string" then return v
        elseif tv == "table" then
            if v.GUID ~= nil then
                return {id = tostring(v.GUID), prefab = type(v.prefab) == "string" and v.prefab or nil}
            elseif type(v.x) == "number" and type(v.z) == "number" then
                return {x = r2(v.x), z = r2(v.z)}
            end
        end
        return nil
    end

    local function guid(obj)
        if type(obj) == "table" and obj.GUID then return tostring(obj.GUID) end
    end
    function demo_rec.annotate(ev, slot, second, third)
        if type(slot) ~= "number" or not ev.rpc:find("Slot", 1, true) then return end
        ev.slot = slot
        if ev.rpc:find("MoveInvItem", 1, true) then
            ev.destination_id = guid(second)
        else
            ev.container_id = guid(second)
            ev.destination_id = guid(third)
        end
        if ev.rpc:find("CountOfSlot", 1, true) then
            ev.count = type(second) == "number" and second or third
        end
    end

    local function on_rpc(code, a1, a2, a3, a4, a5, a6)
        if not demo_rec.active then return end
        local name = (demo_rec.rpc_names and demo_rec.rpc_names[code]) or tostring(code)
        if name == "SetMovementPredictionEnabled" or name == "DoWidgetButtonAction" then return end
        local ev = {t = G.walltime(), sim_t = r2(now()), rpc = name}
        if name == "DirectWalking" or name == "DragWalking" or name == "PredictWalking" or name == "PredictOverrideLocomote" then
            ev.x, ev.z = r2(a1), r2(a2)
        elseif name == "LeftClick" then
            ev.action = (demo_rec.action_names and demo_rec.action_names[a1]) or a1
            ev.x, ev.z = r2(a2), r2(a3)
            local tgt = clean_arg(a4)
            if tgt then ev.target = tgt end
            if a5 ~= nil then ev.released = a5 == true end
        elseif name == "RightClick" then
            ev.action = (demo_rec.action_names and demo_rec.action_names[a1]) or a1
            ev.x, ev.z = r2(a2), r2(a3)
            local tgt = clean_arg(a4)
            if tgt then ev.target = tgt end
            if type(a5) == "number" then ev.rot = r2(a5) end
            if a6 ~= nil then ev.released = a6 == true end
        elseif name == "AttackButton" then
            if type(a1) == "boolean" then ev.released = a1 else
                local tgt = clean_arg(a1)
                if tgt then ev.target = tgt end
            end
            if a2 ~= nil then ev.force = a2 == true end
            if a3 ~= nil then ev.noforce = a3 == true end
            if a4 ~= nil then ev.leftmouse = a4 == true end
            if a5 ~= nil then ev.released = a5 == true end
        elseif name == "ControllerAttackButton" then
            if type(a1) == "boolean" then ev.released = a1 else
                local tgt = clean_arg(a1)
                if tgt then ev.target = tgt end
            end
            if a2 ~= nil then ev.released = a2 == true end
            if a3 ~= nil then ev.noforce = a3 == true end
        elseif name == "ActionButton" or name == "ControllerActionButton" then
            ev.action = (demo_rec.action_names and demo_rec.action_names[a1]) or a1
            local tgt = clean_arg(a2)
            if tgt then ev.target = tgt end
            if a3 ~= nil then ev.released = a3 == true end
            if a4 ~= nil then ev.noforce = a4 == true end
        elseif name == "MakeRecipeFromMenu" or name == "MakeRecipeAtPoint" or name == "BufferBuild" then
            ev.recipe = (type(a1) == "number" and demo_rec.recipe_names and demo_rec.recipe_names[a1]) or tostring(a1)
            if type(a2) == "number" then ev.x = r2(a2) end
            if type(a3) == "number" then ev.z = r2(a3) end
        elseif name == "UseItemFromInvTile" then
            ev.action = (type(a1) == "number" and demo_rec.action_names and demo_rec.action_names[a1]) or a1
            local it = clean_arg(a2)
            if it then ev.item = it end
        elseif name == "DropItemFromInvTile" then
            local it = clean_arg(a1)
            if it then ev.item = it end
            if a2 ~= nil then ev.single = a2 == true end
        elseif name == "EquipActionItem" then
            local it = clean_arg(a1)
            if it then ev.item = it end
        else
            local raw_args = {a1, a2, a3, a4, a5, a6}
            local cleaned, max_i = {}, 0
            for i = 1, 6 do
                local ca = clean_arg(raw_args[i])
                if ca ~= nil then cleaned[i] = ca; max_i = i end
            end
            if max_i > 0 then
                local out = {}
                for i = 1, max_i do out[i] = cleaned[i] ~= nil and cleaned[i] or json.null end
                ev.args = out
            end
            if (name == "ControllerUseItemOnSelfFromInvTile"
                or name == "ControllerUseItemOnSceneFromInvTile" or name == "ControllerUseItemOnItemFromInvTile")
                and type(a1) == "number" and demo_rec.action_names and demo_rec.action_names[a1] then
                ev.action = demo_rec.action_names[a1]
            end
        end
        if demo_rec.active and #demo_rec.rpcs < 64 then
            if demo_rec.schema == "expedition" and demo_rec.annotate then demo_rec.annotate(ev, a1, a2, a3) end
            demo_rec.rpcs[#demo_rec.rpcs + 1] = ev
        end
    end

    local function install_rpc_hook()
        if demo_rec.wrapped_fn and G.SendRPCToServer == demo_rec.wrapped_fn then return end
        local orig = G.SendRPCToServer
        if type(orig) ~= "function" then return end
        refresh_maps()
        local function wrapped(code, ...)
            if demo_rec.active then pcall(on_rpc, code, ...) end
            return orig(code, ...)
        end
        demo_rec.wrapped_fn = wrapped
        G.SendRPCToServer = wrapped
    end

    local function is_closer_ent(d2, ent, best_d2, best_ent)
        if best_ent == nil then return true end
        if math.abs(d2 - best_d2) > 1e-6 then return d2 < best_d2 end
        return (tonumber(ent.GUID) or 0) < (tonumber(best_ent.GUID) or 0)
    end

    local function read_light_radius(l)
        if not l then return 0 end
        if l.IsEnabled and not l:IsEnabled() then return 0 end
        if l.GetRadius then return l:GetRadius() or 0 end
        if l.GetCalculatedRadius then return l:GetCalculatedRadius() or 0 end
        return 0
    end

    local function lantern_light_radius(gl, ents)
        if not gl or not gl:IsValid() then return 0 end
        local best = read_light_radius(gl.Light)
        local list = ents
        if not list and gl.Transform then
            local gx, _, gz = gl.Transform:GetWorldPosition()
            list = G.TheSim:FindEntities(gx, 0, gz, 1.5)
        end
        for _, e in ipairs(list or {}) do
            if e and e:IsValid() and e.prefab == "lanternlight" and e.Light then
                local par = e.entity and e.entity.GetParent and e.entity:GetParent()
                if par == gl then
                    local r = read_light_radius(e.Light)
                    if r > best then best = r end
                end
            end
        end
        return best
    end

    local function compute_clr8(px, pz, solid_obs)
        local map = G.TheWorld and G.TheWorld.Map
        local can_map = map and map.IsPassableAtPoint
        local out = {}
        local pi4 = math.pi * 0.25
        for i = 0, 7 do
            local ang = i * pi4
            local ux, uz = math.cos(ang), math.sin(ang)
            local best = 20.0
            if can_map then
                for step = 1, 40 do
                    local d = step * 0.5
                    local passable = map:IsPassableAtPoint(px + ux * d, 0, pz + uz * d, false, true)
                    if not passable then
                        local lo, hi = d - 0.5, d
                        for _ = 1, 2 do
                            local mid = (lo + hi) * 0.5
                            if map:IsPassableAtPoint(px + ux * mid, 0, pz + uz * mid, false, true) then
                                lo = mid
                            else
                                hi = mid
                            end
                        end
                        best = lo
                        break
                    end
                end
            end
            for _, ob in ipairs(solid_obs) do
                local rx, rz, r = ob[1] - px, ob[2] - pz, ob[3]
                local proj = rx * ux + rz * uz
                if proj > 0 and proj - r < best then
                    local perp2 = (rx * rx + rz * rz) - proj * proj
                    if perp2 < r * r then
                        local half = math.sqrt(r * r - perp2)
                        local hit = proj - half
                        if hit < 0 then hit = 0 end
                        if hit < best then best = hit end
                    end
                end
            end
            if best < 0 then best = 0 elseif best > 20 then best = 20 end
            out[i + 1] = math.floor((best / 20.0) * 1000 + 0.5) / 1000
        end
        return out
    end

    local function read_beard_summary(player)
        if not (player and player:IsValid()) then return nil end
        if type(summarize_beard) == "function" then
            local ok_b, res_b = pcall(summarize_beard, G, player)
            if ok_b then return res_b end
        end
        local inv = player.replica and player.replica.inventory
        if not inv then return nil end
        local slot = G.EQUIPSLOTS and G.EQUIPSLOTS.BEARD
        local sack = slot and inv.GetEquippedItem and inv:GetEquippedItem(slot) or nil
        if not sack and inv.GetEquips then
            for _, eq in pairs(inv:GetEquips() or {}) do
                if eq and eq:IsValid() and BEARD_SACKS[eq.prefab] then sack = eq; break end
            end
        end
        local container = sack and sack.replica and sack.replica.container
        if not (container and container.GetItems) then return nil end
        local counts, items = {}, {}
        for s, ent in pairs(container:GetItems() or {}) do
            if ent and ent:IsValid() then
                local stk = ent.replica and ent.replica.stackable
                local cnt = (stk and stk.StackSize and stk:StackSize()) or 1
                items[#items + 1] = {item_id = tostring(ent.GUID), slot = s, prefab = ent.prefab, count = cnt}
                counts[ent.prefab] = (counts[ent.prefab] or 0) + cnt
            end
        end
        table.sort(items, function(a, b) return (tonumber(a.slot) or 0) < (tonumber(b.slot) or 0) end)
        return {
            sack_id = tostring(sack.GUID),
            sack_prefab = sack.prefab,
            slots = (container.GetNumSlots and container:GetNumSlots()) or 0,
            counts = counts,
            items = items,
        }
    end
    local function failed(reason)
        if not demo_rec.failure then report_error("Recording incomplete: " .. reason) end
        demo_rec.failure = reason
    end
    local animations = {"atk_pre", "atk", "atk_skid", "atk_collide", "atk_pst", "paw_loop", "bite", "gore", "jump_atk_pre", "jump_atk_loop", "jump_atk_pst", "warrior_atk", "attack", "stun_pre", "stun_loop", "stun_pst", "taunt", "hit", "death", "run_loop", "walk_loop", "idle_loop", "idle"}
    function demo_rec.add_actor(out, player, ent, px, pz, det_anim)
        local x, _, z = ent.Transform:GetWorldPosition()
        if (x-px)^2 + (z-pz)^2 > 32*32 or ent:HasTag("player") or ent:HasTag("FX")
            or (G.CanEntitySeeTarget and not G.CanEntitySeeTarget(player, ent)) then return end
        local replica = ent.replica and ent.replica.combat
        local anim, frame = det_anim(ent, animations)
        local targeting = replica and replica.GetTarget and replica:GetTarget() == player or false
        local row = {id = tostring(ent.GUID), prefab = ent.prefab, x = r2(x), z = r2(z),
            rot = ent.Transform.GetRotation and r2(ent.Transform:GetRotation()), anim = anim, frame = frame,
            targeting_player = targeting, attacking = ent:HasTag("attack"), dead = ent:HasTag("isdead")}
        if #out < 32 then out[#out+1] = row
        elseif targeting then
            for i = 1, #out do
                if not out[i].targeting_player then out[i] = row; break end
            end
        end
    end

    local function build_arena_frame(lc, rpcs, frame_seq)
        local player = G.ThePlayer
        if not player or not player:IsValid() or not player.Transform then return nil end
        local px, _, pz = player.Transform:GetWorldPosition()
        local inv_ok, inv_data = pcall(inventory)
        inv_data = (inv_ok and type(inv_data) == "table") and inv_data or {}
        local counts = inv_data.counts or {}
        local hands = inv_data.equipped and inv_data.equipped[G.EQUIPSLOTS.HANDS]
        local head = inv_data.equipped and inv_data.equipped[G.EQUIPSLOTS.HEAD]
        local body = inv_data.equipped and inv_data.equipped[G.EQUIPSLOTS.BODY]
        local hambat_pct, melee_pct, lantern_pct, carried_lantern_id, hat_cnt, armor_cnt = nil, nil, nil, nil, 0, 0
        local has_melee = false
        if hands and MELEE_RANK[hands.prefab] then
            has_melee = true
            local mp = hands.perish_percent or hands.percent or 1.0
            if not melee_pct or mp > melee_pct then melee_pct = mp end
        end
        if head and HEAD_ARMOR[head.prefab] then armor_cnt = armor_cnt + 1 end
        if body and BODY_ARMOR[body.prefab] then armor_cnt = armor_cnt + 1 end
        for _, item in ipairs(inv_data.items or {}) do
            local ic = item.count or 1
            if item.prefab == "footballhat" then hat_cnt = hat_cnt + ic end
            if HEAD_ARMOR[item.prefab] or BODY_ARMOR[item.prefab] then armor_cnt = armor_cnt + ic end
            if MELEE_RANK[item.prefab] then
                has_melee = true
                local mp = item.perish_percent or item.percent or 1.0
                if not melee_pct or mp > melee_pct then melee_pct = mp end
            end
            if item.prefab == "hambat" then
                local hpct = item.perish_percent or item.percent
                if hpct and (not hambat_pct or hpct > hambat_pct) then hambat_pct = hpct end
            elseif item.prefab == "lantern" and (not lantern_pct or (item.percent or 0) > lantern_pct) then
                lantern_pct = item.percent
                carried_lantern_id = item.item_id
            end
        end
        local panim, pframe = detect_anim(player, PLAYER_ANIMS)
        local ctrl = player.components and player.components.playercontroller
        local combat = type(get_combat) == "function" and get_combat() or nil
        local p_rec = {
            x = r2(px), z = r2(pz), rot = r2(player.Transform:GetRotation()),
            hp = player.replica.health and r2(player.replica.health:GetCurrent()) or nil,
            hun = player.replica.hunger and r2(player.replica.hunger:GetCurrent()) or nil,
            san = player.replica.sanity and r2(player.replica.sanity:GetCurrent()) or nil,
            mv = player:HasTag("moving") == true,
            busy = ctrl and ctrl.IsBusy and ctrl:IsBusy() == true or false,
            atk = player:HasTag("attack") == true,
            lit = (not player.IsInLight) or player:IsInLight() == true,
            lval = player.LightWatcher and player.LightWatcher.GetLightValue and r2(player.LightWatcher:GetLightValue()) or nil,
            anim = panim, frame = pframe,
            hands = hands and hands.prefab or nil, hands_pct = hands and r2(hands.perish_percent or hands.percent) or nil,
            head = head and head.prefab or nil, head_pct = head and r2(head.percent) or nil,
            body = body and body.prefab or nil, body_pct = body and r2(body.percent) or nil,
            hats = hat_cnt, armor_cnt = armor_cnt,
            has_melee = has_melee, melee_pct = melee_pct and r2(melee_pct) or nil,
            hambat_pct = r2(hambat_pct), lantern_pct = r2(lantern_pct),
            has_lantern = (carried_lantern_id ~= nil) or (hands and hands.prefab == "lantern") == true,
            torch_cnt = counts.torch or 0, glow_cnt = (counts.wormlight or 0) + (counts.wormlight_lesser or 0),
            blue_cnt = (counts.blue_cap or 0) + (counts.perogies or 0), bulb_cnt = counts.lightbulb or 0,
            grass_cnt = counts.cutgrass or 0, rope_cnt = counts.rope or 0,
            twigs_cnt = counts.twigs or 0, skin_cnt = counts.pigskin or 0,
            beard = read_beard_summary(player),
            phase = combat and combat.encounter and combat.encounter.phase or nil,
        }
        local ag_rec, pillars, shadows, tentacles, lights, loot, dropperwebs, solid_obs = nil, {}, {}, {}, {}, {}, {}, {}
        local combat_rep = player.replica and player.replica.combat
        local vis_lan_ent, vis_lan_r, vis_lan_d2 = nil, nil, math.huge
        local any_lan_ent, any_lan_r, any_lan_d2 = nil, nil, math.huge
        local actors = demo_rec.active and demo_rec.schema == "expedition" and {} or nil
        local nearby_ents = G.TheSim:FindEntities(px, 0, pz, 48)
        for _, ent in ipairs(nearby_ents) do
            if ent and ent:IsValid() and ent ~= player and not ent:HasTag("INLIMBO") and ent.Transform then
                local pr = ent.prefab
                if actors and pr ~= "minotaur" and (combat_species[pr] or (ent.replica and ent.replica.combat)) then
                    demo_rec.add_actor(actors, player, ent, px, pz, detect_anim)
                end
                if pr == "minotaur" then
                    local gx, _, gz = ent.Transform:GetWorldPosition()
                    local an, af = detect_anim(ent, AG_ANIMS)
                    ag_rec = {
                        id = tostring(ent.GUID), x = r2(gx), z = r2(gz), rot = r2(ent.Transform:GetRotation()),
                        anim = an, frame = af, p2 = ent:HasTag("shadow_aligned") == true,
                        atk = ent:HasTag("attack") == true, dead = ent:HasTag("isdead") == true,
                        burning = ent:HasTag("fire") == true,
                        can_see = (not G.CanEntitySeeTarget or G.CanEntitySeeTarget(player, ent) == true),
                        dist = r2(math.sqrt((gx - px)^2 + (gz - pz)^2)),
                    }
                elseif pr == "pillar_ruins" or pr == "ruins_cavein_obstacle" then
                    local ex, ey, ez = ent.Transform:GetWorldPosition()
                    local an = detect_anim(ent, PILLAR_ANIMS)
                    pillars[#pillars + 1] = {
                        id = tostring(ent.GUID), prefab = pr, x = r2(ex), y = r2(ey), z = r2(ez),
                        anim = an, barrier = ent:HasTag("charge_barrier") == true,
                    }
                    if (ex - px)^2 + (ez - pz)^2 <= 576 then
                        if pr == "pillar_ruins" then
                            local rad = ent.GetPhysicsRadius and ent:GetPhysicsRadius(2.35) or 2.35
                            solid_obs[#solid_obs + 1] = {ex, ez, rad + 0.5}
                        elseif not (ey and ey > 0.3) and an ~= "break_big" and (not an or an:sub(1, 4) ~= "fall") then
                            local rad = ent.GetPhysicsRadius and ent:GetPhysicsRadius(1.0) or 1.0
                            if rad > 0.05 then solid_obs[#solid_obs + 1] = {ex, ez, rad + 0.5} end
                        end
                    end
                elseif SHADOW_PREFABS[pr] and not ent:HasTag("isdead") then
                    local ex, _, ez = ent.Transform:GetWorldPosition()
                    local an, af = detect_anim(ent, MOB_ANIMS)
                    shadows[#shadows + 1] = {
                        id = tostring(ent.GUID), prefab = pr, x = r2(ex), z = r2(ez), rot = r2(ent.Transform:GetRotation()),
                        anim = an, frame = af, atk = ent:HasTag("attack") == true,
                        can_hit = combat_rep and combat_rep.CanTarget and combat_rep:CanTarget(ent) == true or false,
                        can_see = (not G.CanEntitySeeTarget or G.CanEntitySeeTarget(player, ent) == true),
                    }
                elseif TENTACLE_PREFABS[pr] then
                    local ex, _, ez = ent.Transform:GetWorldPosition()
                    local an, af = detect_anim(ent, MOB_ANIMS)
                    tentacles[#tentacles + 1] = {
                        id = tostring(ent.GUID), prefab = pr, x = r2(ex), z = r2(ez),
                        anim = an, frame = af, atk = ent:HasTag("attack") == true,
                    }
                elseif pr == "lantern" or pr == "torch" or pr == "flower_cave" or pr == "flower_cave_double" or pr == "flower_cave_triple" then
                    local ex, _, ez = ent.Transform:GetWorldPosition()
                    local lr
                    if pr == "lantern" then
                        local raw_lr = lantern_light_radius(ent, nearby_ents)
                        lr = r2(raw_lr)
                        local ld2 = (ex - px)^2 + (ez - pz)^2
                        local seen = not G.CanEntitySeeTarget or G.CanEntitySeeTarget(player, ent) == true
                        if seen and is_closer_ent(ld2, ent, vis_lan_d2, vis_lan_ent) then
                            vis_lan_d2, vis_lan_ent, vis_lan_r = ld2, ent, raw_lr
                        end
                        if is_closer_ent(ld2, ent, any_lan_d2, any_lan_ent) then
                            any_lan_d2, any_lan_ent, any_lan_r = ld2, ent, raw_lr
                        end
                    else
                        lr = ent.Light and ent.Light.GetCalculatedRadius and r2(ent.Light:GetCalculatedRadius()) or nil
                    end
                    if pr == "lantern" or (pr == "torch" and (ent:HasTag("fire") or (lr and lr > 0.5))) or (lr and lr > 0.5) then
                        local rec = {id = tostring(ent.GUID), prefab = pr, x = r2(ex), z = r2(ez), r = lr}
                        if pr == "lantern" then rec.vis = (not G.CanEntitySeeTarget or G.CanEntitySeeTarget(player, ent) == true) end
                        if pr == "torch" then rec.landed = not ent:HasTag("FX") end
                        lights[#lights + 1] = rec
                    end
                elseif pr == "dropperweb" then
                    local ex, _, ez = ent.Transform:GetWorldPosition()
                    dropperwebs[#dropperwebs + 1] = {id = tostring(ent.GUID), x = r2(ex), z = r2(ez)}
                elseif LOOT_PREFABS[pr] then
                    local ex, _, ez = ent.Transform:GetWorldPosition()
                    loot[#loot + 1] = {id = tostring(ent.GUID), prefab = pr, x = r2(ex), z = r2(ez)}
                elseif not ent:HasTag("player") and not ent:HasTag("FX") and not ent:HasTag("shadowcreature")
                    and not ent:HasTag("monster") and not ent:HasTag("character") and not ent:HasTag("inventoryitem")
                    and (ent:HasTag("wall") or ent:HasTag("blocker") or ent:HasTag("statue") or ent:HasTag("boulder")
                        or ent:HasTag("gravestone") or pr == "wall_ruins" or pr == "wall_ruins_2" or pr == "gravestone"
                        or pr == "sacred_chest" or (pr and (pr:sub(1, 13) == "ruins_statue_" or pr:sub(1, 13) == "ruins_rubble_" or pr:sub(1, 13) == "ancient_altar"))) then
                    local ex, _, ez = ent.Transform:GetWorldPosition()
                    if (ex - px)^2 + (ez - pz)^2 <= 576 then
                        local rad = ent.GetPhysicsRadius and ent:GetPhysicsRadius(0) or 0
                        if rad <= 0.05 then
                            if ent:HasTag("wall") or pr == "wall_ruins" or pr == "wall_ruins_2" or pr == "gravestone" then
                                rad = 0.5
                            elseif ent:HasTag("statue") or ent:HasTag("boulder") or (pr and (pr:sub(1, 13) == "ruins_statue_" or pr:sub(1, 13) == "ruins_rubble_" or pr:sub(1, 13) == "ancient_altar")) then
                                rad = 0.75
                            end
                        end
                        if rad > 0.05 and rad <= 4.0 then
                            solid_obs[#solid_obs + 1] = {ex, ez, rad + 0.5}
                        end
                    end
                end
            end
        end
        local ground_lantern_r = vis_lan_ent ~= nil and vis_lan_r or any_lan_r
        local ground_lantern_id = vis_lan_ent ~= nil and tostring(vis_lan_ent.GUID) or (any_lan_ent ~= nil and tostring(any_lan_ent.GUID) or nil)
        if p_rec.lantern_pct ~= nil then
            demo_rec.last_lantern_id = carried_lantern_id
            demo_rec.last_lantern_pct = p_rec.lantern_pct
            demo_rec.last_lantern_t = now()
        elseif ground_lantern_r ~= nil then
            local est = nil
            if ground_lantern_r > 0.5 then
                local rad_est = math.max(0.01, math.min(1, (ground_lantern_r - 3) / 2))
                if demo_rec.last_lantern_id == ground_lantern_id and demo_rec.last_lantern_pct and demo_rec.last_lantern_t then
                    local decayed = math.max(0.01, demo_rec.last_lantern_pct - math.max(0, now() - demo_rec.last_lantern_t) / 468)
                    if rad_est > decayed + 0.05 or (rad_est >= 0.995 and decayed < 0.995) then
                        demo_rec.last_lantern_pct = rad_est
                        demo_rec.last_lantern_t = now()
                        est = rad_est
                    else
                        est = decayed
                    end
                else
                    demo_rec.last_lantern_id = ground_lantern_id
                    demo_rec.last_lantern_pct = rad_est
                    demo_rec.last_lantern_t = now()
                    est = rad_est
                end
            else
                est = 0
                demo_rec.last_lantern_id = ground_lantern_id
                demo_rec.last_lantern_pct = 0
                demo_rec.last_lantern_t = now()
            end
            p_rec.lantern_pct = r2(est)
        end
        if ground_lantern_id ~= nil then
            p_rec.lantern_id = ground_lantern_id
        end
        p_rec.clr8 = compute_clr8(px, pz, solid_obs)
        local world = G.TheWorld
        local day = world and world.state and world.state.cycles and r2(world.state.cycles + 1 + (world.state.time or 0)) or nil
        return {
            session = session, t = G.walltime(), sim_t = r2(now()), seq = frame_seq, lc = lc, day = day,
            p = p_rec, ag = ag_rec, pillars = pillars, shadows = shadows, tentacles = tentacles,
            lights = lights, loot = loot, dropperwebs = dropperwebs, actors = actors, rpcs = rpcs,
        }
    end

    function demo_rec.flush(force)
        if #demo_rec.buffer == 0 then return end
        if not demo_rec.run_id then return end
        if demo_rec.flushing and not force and demo_rec.flushed_at and now() - demo_rec.flushed_at < 5 then return end
        local frames = demo_rec.buffer
        demo_rec.buffer = {}
        local ok, payload = pcall(json.encode_compliant, {
            run_id = demo_rec.run_id,
            source = demo_rec.source or "human",
            session = session,
            frames = frames,
        })
        if not ok or not payload then failed("encoding batch: " .. tostring(payload)); return end
        demo_rec.flushing = true
        demo_rec.flushed_at = now()
        G.TheSim:QueryServer(demo_endpoint, function(_, success, code)
            demo_rec.flushing = false
            if not success or code ~= 200 then failed("upload HTTP " .. tostring(code)) end
        end, "POST", payload)
    end
    local function is_tile_explored_or_visible(player, map, px, pz, wx, wz, max_sight_r)
        local has_minimap_api = false
        if type(player.CanSeePointOnMiniMap) == "function" then
            has_minimap_api = true
            local ok, seen = pcall(player.CanSeePointOnMiniMap, player, wx, 0, wz)
            if ok and seen == true then return true end
        end
        local pc = player.player_classified
        local me = pc and pc.MapExplorer
        if me and type(me.IsTileSeeable) == "function" and type(map.GetTileCoordsAtPoint) == "function" then
            has_minimap_api = true
            local ok_c, tx, ty = pcall(map.GetTileCoordsAtPoint, map, wx, 0, wz)
            if ok_c and type(tx) == "number" and type(ty) == "number" then
                local ok_s, seeable = pcall(me.IsTileSeeable, me, tx, ty)
                if ok_s and seeable == true then return true end
            end
        end
        local dx, dz = wx - px, wz - pz
        local r = math.min(max_sight_r or 24, 34)
        if dx * dx + dz * dz <= r * r and type(G.CanEntitySeePoint) == "function" then
            local ok_v, vis = pcall(G.CanEntitySeePoint, player, wx, 0, wz)
            if ok_v and vis == true then return true end
        end
        if has_minimap_api then return false end
        return false
    end

    local function read_static_world_frame(player)
        if not (player and player:IsValid() and player.Transform) then return nil end
        local world = G.TheWorld
        local map = world and world.Map
        if not (map and type(map.GetTileAtPoint) == "function") then return nil end
        local shard = "surface"
        if world.HasTag then
            local ok_c, is_cave = pcall(world.HasTag, world, "cave")
            if ok_c and is_cave then shard = "caves" end
        end
        local world_id = nil
        if G.TheNet and type(G.TheNet.GetSessionIdentifier) == "function" then
            local ok_id, sid = pcall(G.TheNet.GetSessionIdentifier, G.TheNet)
            if ok_id and type(sid) == "string" and #sid > 0 then world_id = sid end
        end
        if demo_rec.static_world_shard == shard and demo_rec.static_world_world == world_id then
            return nil
        end
        local ok_pos, px, _, pz = pcall(player.Transform.GetWorldPosition, player.Transform)
        if not (ok_pos and type(px) == "number" and type(pz) == "number") then return nil end
        local max_sight_r = 24
        local pv = player.components and player.components.playervision
        if pv and type(pv.HasNightVision) == "function" then
            local ok_nv, nv = pcall(pv.HasNightVision, pv)
            if ok_nv and nv then max_sight_r = 34 end
        end
        local w, h, ts = 48, 48, 4
        local cx = math.floor(px / ts + 0.5) * ts
        local cz = math.floor(pz / ts + 0.5) * ts
        local origin_x = cx - (w / 2) * ts
        local origin_z = cz - (h / 2) * ts
        local tiles = {}
        for ty = 0, h - 1 do
            local wz = origin_z + (ty + 0.5) * ts
            for tx = 0, w - 1 do
                local wx = origin_x + (tx + 0.5) * ts
                if is_tile_explored_or_visible(player, map, px, pz, wx, wz, max_sight_r) then
                    local ok_t, tid = pcall(map.GetTileAtPoint, map, wx, 0, wz)
                    tiles[#tiles + 1] = (ok_t and type(tid) == "number") and math.floor(tid) or 1
                else
                    tiles[#tiles + 1] = 0
                end
            end
        end
        demo_rec.static_world_shard = shard
        demo_rec.static_world_world = world_id
        local dst_build = G.APP_VERSION ~= nil and tostring(G.APP_VERSION) or nil
        return {
            type = "static_world",
            width = w,
            height = h,
            tile_scale = ts,
            origin_x = r2(origin_x),
            origin_z = r2(origin_z),
            tiles = tiles,
            shard = shard,
            dst_build = dst_build,
            world_id = world_id,
            sim_t = r2(now()),
        }
    end

    local function enrich_player_vitals(player, p)
        if not (player and player:IsValid() and type(p) == "table") then return end
        if p.rot_deg == nil then
            if p.rot ~= nil then
                p.rot_deg = p.rot
            elseif player.Transform and type(player.Transform.GetRotation) == "function" then
                local ok_r, rot = pcall(player.Transform.GetRotation, player.Transform)
                if ok_r and type(rot) == "number" then p.rot_deg = r2(rot) end
            end
        end
        if p.temp == nil and type(player.GetTemperature) == "function" then
            local ok_t, temp = pcall(player.GetTemperature, player)
            if ok_t and type(temp) == "number" then p.temp = r2(temp) end
        end
        if p.moisture == nil then
            local wet = nil
            if type(player.GetMoisture) == "function" and type(player.GetMaxMoisture) == "function" then
                local ok_m, cur = pcall(player.GetMoisture, player)
                local ok_mx, mx = pcall(player.GetMaxMoisture, player)
                if ok_m and ok_mx and type(cur) == "number" and type(mx) == "number" and mx > 0 then
                    wet = cur / mx
                end
            elseif player.replica and player.replica.moisture then
                local mr = player.replica.moisture
                if type(mr.GetMoisturePercent) == "function" then
                    local ok_mp, mp = pcall(mr.GetMoisturePercent, mr)
                    if ok_mp and type(mp) == "number" then wet = mp end
                elseif type(mr.GetMoisture) == "function" and type(mr.GetMaxMoisture) == "function" then
                    local ok_m, cur = pcall(mr.GetMoisture, mr)
                    local ok_mx, mx = pcall(mr.GetMaxMoisture, mr)
                    if ok_m and ok_mx and type(cur) == "number" and type(mx) == "number" and mx > 0 then
                        wet = cur / mx
                    end
                end
            end
            if type(wet) == "number" then
                if wet < 0 then wet = 0 elseif wet > 1 then wet = 1 end
                p.moisture = r2(wet)
            end
        end
        if p.in_light == nil and p.lit ~= nil then
            p.in_light = p.lit == true
        end
        if p.vis_radius == nil then
            if type(p.vis_r) == "number" then
                p.vis_radius = p.vis_r
            else
                local pv = player.components and player.components.playervision
                local has_nv = false
                if pv and type(pv.HasNightVision) == "function" then
                    local ok_nv, nv = pcall(pv.HasNightVision, pv)
                    if ok_nv and nv then has_nv = true end
                end
                if has_nv then
                    p.vis_radius = 34
                elseif p.in_light ~= nil then
                    p.vis_radius = p.in_light and 18 or 12
                end
            end
        end
        if p.equip == nil and (p.hands ~= nil or p.head ~= nil or p.body ~= nil) then
            p.equip = {
                hands = p.hands ~= nil and {prefab = p.hands, pct = p.hands_pct} or nil,
                head = p.head ~= nil and {prefab = p.head, pct = p.head_pct} or nil,
                body = p.body ~= nil and {prefab = p.body, pct = p.body_pct} or nil,
            }
        end
    end

    local function capture_frame()
        if not demo_rec.active then return end
        local lc = lifecycle()
        if lc ~= "in_game" and lc ~= "ghost" then demo_rec.flush(true); return end
        if demo_rec.schema == "expedition" and G.ThePlayer and G.ThePlayer ~= demo_rec.listen_player then
            demo_rec.listen_player = G.ThePlayer
            if G.ThePlayer.ListenForEvent then
                G.ThePlayer:ListenForEvent("onremove", function() demo_rec.flush(true) end)
            end
        end
        if lc == "in_game" and G.SendRPCToServer ~= demo_rec.wrapped_fn then install_rpc_hook() end
        if lc == "ghost" then
            if demo_rec.ghost_frames >= 2 then return end
            demo_rec.ghost_frames = demo_rec.ghost_frames + 1
        else
            demo_rec.ghost_frames = 0
        end
        local rpcs = demo_rec.rpcs
        demo_rec.rpcs = {}
        demo_rec.seq = demo_rec.seq + 1
        local frame = build_arena_frame(lc, rpcs, demo_rec.seq)
        if not frame then return end
        local sw_frame = read_static_world_frame(G.ThePlayer)
        if sw_frame ~= nil then
            demo_rec.buffer[#demo_rec.buffer + 1] = sw_frame
        end
        if type(frame.p) == "table" then
            enrich_player_vitals(G.ThePlayer, frame.p)
        end
        local beard_data = read_beard_summary(G.ThePlayer)
        if beard_data ~= nil then
            frame.beard = beard_data
            if type(frame.p) == "table" and frame.p.beard == nil then
                frame.p.beard = beard_data
            end
        end
        if native_rl and native_rl.active and type(native_rl.last_telemetry) == "table" then
            local nt = native_rl.last_telemetry
            if nt.action ~= nil then frame.action = nt.action end
            if nt.policy ~= nil then frame.policy = nt.policy end
            if nt.rays ~= nil then frame.rays = nt.rays end
            if nt.vision ~= nil then frame.vision = nt.vision end
            if nt.task ~= nil then frame.task = nt.task end
            if nt.masks ~= nil then frame.masks = nt.masks end
            if nt.recipes ~= nil then frame.recipes = nt.recipes end
            if nt.entities_obs ~= nil then frame.entities_obs = nt.entities_obs end
            if nt.rl_policy ~= nil then frame.rl_policy = nt.rl_policy end
        end
        local expedition = demo_rec.schema == "expedition"
        if expedition then
            frame.schema = "expedition"
            frame.control = (native_rl and native_rl.active and "native_rl") or demo_rec.source
        end
        demo_rec.buffer[#demo_rec.buffer + 1] = frame
        if #demo_rec.buffer >= (expedition and 3 or 10) or lc == "ghost" or (frame.ag and frame.ag.dead) then
            demo_rec.flush(lc == "ghost" or (frame.ag and frame.ag.dead))
        end
    end
    function demo_rec.sync(cfg)
        if type(cfg) ~= "table" then return end
        local want_active = cfg.active == true and type(cfg.run_id) == "string" and #cfg.run_id > 0
        local want_hz = math.min(30, math.max(5, tonumber(cfg.hz) or 20))
        local want_schema = cfg.schema or "arena"
        if not want_active then
            if demo_rec.active then
                demo_rec.active = false
                demo_rec.flush(true)
            end
            if demo_rec.task then demo_rec.task:Cancel(); demo_rec.task = nil end
            demo_rec.run_id = nil
            demo_rec.schema = "arena"
            demo_rec.rpcs = {}
            demo_rec.static_world_shard = nil
            demo_rec.static_world_world = nil
            return
        end
        local changed = (not demo_rec.active) or (demo_rec.run_id ~= cfg.run_id) or (demo_rec.hz ~= want_hz) or (demo_rec.schema ~= want_schema)
        if changed then
            if demo_rec.active and demo_rec.run_id ~= cfg.run_id then demo_rec.flush(true) end
            demo_rec.active = true
            demo_rec.run_id = cfg.run_id
            demo_rec.source = cfg.source or "human"
            demo_rec.hz = want_hz
            demo_rec.schema = want_schema
            demo_rec.seq = 0
            demo_rec.failure = nil
            demo_rec.ghost_frames = 0
            demo_rec.buffer = {}
            demo_rec.rpcs = {}
            demo_rec.static_world_shard = nil
            demo_rec.static_world_world = nil
            install_rpc_hook()
            if demo_rec.task then demo_rec.task:Cancel(); demo_rec.task = nil end
            if G.TheGlobalInstance and G.TheGlobalInstance.DoStaticPeriodicTask then
                demo_rec.task = G.TheGlobalInstance:DoStaticPeriodicTask(1 / want_hz, function()
                    local ok, err = pcall(capture_frame)
                    if not ok then failed(tostring(err)) end
                end)
            end
        end
    end
end
