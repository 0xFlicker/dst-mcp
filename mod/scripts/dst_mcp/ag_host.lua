-- Ancient Guardian RL Host & Arena Frame Builder (`DST_MCP_AgHost`):
--   1. `build_arena_frame` + `install_rpc_hook` + shared light/animation/entity helpers.
--   2. `rl_policy` 15 Hz pure-Lua (and optional injected dev-MCP) host with:
--      - `atomic_handoff = true`: same-tick disarm of general combat / ambush defense.
--      - Structured `rl_policy.last_receipt` (`guardian_killed`, `chest_spawned`,
--        `overlap_threat`, `player_died`, `manual_takeover`, `stopped`).
--      - Native auto-stop on `minotaur` death or `minotaurchest` spawn.
--      - Native overlap guard (`rook_nightmare`, `knight_nightmare`, `monkey_nightmare` <= 14u;
--        `bishop_nightmare` <= 18u) handing off directly to `combat_rl` (`evade_and_escape`).
-- 100% DST Client Mod Sandbox & `strict.lua` legal (zero HTTP/port references).

local M = {}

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
local OVERLAP_RANGES = {
    rook_nightmare = 14.0,
    rook = 14.0,
    knight_nightmare = 14.0,
    knight = 14.0,
    monkey_nightmare = 14.0,
    bishop_nightmare = 18.0,
    bishop = 18.0,
}

function M.bind(ctx)
    local G = ctx.G
    local pcall, type, tostring, tonumber = G.pcall, G.type, G.tostring, G.tonumber
    local pairs, ipairs, math, table, json = G.pairs, G.ipairs, G.math, G.table, G.json
    local modimport = ctx.modimport
    local session = ctx.session
    local now = ctx.now
    local lifecycle = ctx.lifecycle
    local inventory = ctx.inventory
    local report_error = ctx.report_error
    local is_mcp = ctx.is_mcp_bridge == true
    local demo_rec = ctx.demo_rec
    local rl_policy = ctx.rl_policy
    local combat_rl = ctx.combat_rl
    local cm = ctx.cm
    local catalog = ctx.catalog
    local ruins = ctx.ruins
    local combat_species = catalog.combat_species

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

    local function on_rpc(code, a1, a2, a3, a4, a5, a6)
        if not demo_rec.active and not rl_policy.active and not combat_rl.active then return end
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
        if is_mcp and demo_rec.active and #demo_rec.rpcs < 64 then
            if demo_rec.schema == "expedition" and demo_rec.annotate then demo_rec.annotate(ev, a1, a2, a3) end
            demo_rec.rpcs[#demo_rec.rpcs + 1] = ev
        end
        if rl_policy.active and #rl_policy.rpcs < 64 then rl_policy.rpcs[#rl_policy.rpcs + 1] = ev end
        if combat_rl.active and #combat_rl.rpcs < 64 then combat_rl.rpcs[#combat_rl.rpcs + 1] = ev end
    end

    local function install_rpc_hook()
        if demo_rec.wrapped_fn and G.SendRPCToServer == demo_rec.wrapped_fn then return end
        local orig = G.SendRPCToServer
        if type(orig) ~= "function" then return end
        refresh_maps()
        local function wrapped(code, ...)
            if (is_mcp and demo_rec.active) or rl_policy.active or combat_rl.active then pcall(on_rpc, code, ...) end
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

    rl_policy.melee_rank = {
        pocketwatch_weapon = 15, sword_lunarplant = 14, nightsword = 13, glasscutter = 12,
        ruins_bat = 11, spear_wathgrithr_lightning_charged = 10, hambat = 9, tentaclespike = 8,
        trident = 7, spear_wathgrithr_lightning = 6, shieldofterror = 6, spear_wathgrithr = 5,
        batbat = 5, multitool_axe_pickaxe = 4, spear = 4, moonglassaxe = 3, whip = 3,
        goldenaxe = 2, axe = 2, goldenpickaxe = 1, pickaxe = 1,
    }
    rl_policy.head_armor = {
        ruinshat = 9, dreadstonehat = 9, slurtlehat = 8, wathgrithr_improvedhat = 7,
        footballhat = 6, wathgrithrhat = 6, beehat = 5, voidclothhat = 6, lunarplanthat = 6,
        eyemaskhat = 6, hivehat = 4, cookiecutterhat = 4, skeletonhat = 4,
    }
    rl_policy.body_armor = {
        armorskeleton = true, armormarble = true, armor_sanity = true, armorruins = true,
        armordreadstone = true, armorwood = true, armor_voidcloth = true, armor_lunarplant = true,
        armor_bramble = true, armordragonfly = true, armorgrass = true, armorsnurtleshell = true,
    }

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
        if hands and rl_policy.melee_rank[hands.prefab] then
            has_melee = true
            local mp = hands.perish_percent or hands.percent or 1.0
            if not melee_pct or mp > melee_pct then melee_pct = mp end
        end
        if head and rl_policy.head_armor[head.prefab] then armor_cnt = armor_cnt + 1 end
        if body and rl_policy.body_armor[body.prefab] then armor_cnt = armor_cnt + 1 end
        for _, item in ipairs(inv_data.items or {}) do
            local ic = item.count or 1
            if item.prefab == "footballhat" then hat_cnt = hat_cnt + ic end
            if rl_policy.head_armor[item.prefab] or rl_policy.body_armor[item.prefab] then
                armor_cnt = armor_cnt + ic
            end
            if rl_policy.melee_rank[item.prefab] then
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
        local combat = ctx.get_combat()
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
            beard = ruins and ruins.summarize_beard and ruins.summarize_beard(G, player) or nil,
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
                    if demo_rec.add_actor then demo_rec.add_actor(actors, player, ent, px, pz, detect_anim) end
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
            actors = actors, p = p_rec, ag = ag_rec, pillars = pillars, shadows = shadows, tentacles = tentacles,
            lights = lights, loot = loot, dropperwebs = dropperwebs, rpcs = rpcs,
        }
    end

    local function rl_find_inv_item(player, prefab, allow_equipped, need_fuel)
        local inv = player.replica and player.replica.inventory
        if not inv then return nil end
        local best, best_pct = nil, -1
        local function consider(item)
            if not item or not item:IsValid() or item.prefab ~= prefab then return end
            local cl = item.replica and item.replica.inventoryitem and item.replica.inventoryitem.classified
            local pct = cl and cl.percentused and cl.percentused:value()
            local pval = (pct and pct ~= 255) and (pct / 100) or 1
            if need_fuel and pval <= 0 then return end
            if pval > best_pct then best, best_pct = item, pval end
        end
        if inv.GetItems then for _, it in pairs(inv:GetItems() or {}) do consider(it) end end
        local ov = inv.GetOverflowContainer and inv:GetOverflowContainer()
        if ov and ov.GetItems then for _, it in pairs(ov:GetItems() or {}) do consider(it) end end
        if allow_equipped and inv.GetEquips then for _, it in pairs(inv:GetEquips() or {}) do consider(it) end end
        return best
    end

    function rl_policy.find_best_ranked(player, rank_tbl)
        local inv = player.replica and player.replica.inventory
        if not inv then return nil end
        local best, best_rank, best_pct = nil, -1, -1
        local function consider(item)
            if not item or not item:IsValid() then return end
            local rk = rank_tbl[item.prefab]
            if not rk then return end
            local cl = item.replica and item.replica.inventoryitem and item.replica.inventoryitem.classified
            local pct = cl and cl.percentused and cl.percentused:value()
            local per = cl and cl.perish and cl.perish:value()
            local pval = 1.0
            if per and per ~= 63 then pval = per / 62
            elseif pct and pct ~= 255 then pval = pct / 100 end
            if pval <= 0 then return end
            if rk > best_rank or (rk == best_rank and pval > best_pct) then
                best, best_rank, best_pct = item, rk, pval
            end
        end
        if inv.GetItems then for _, it in pairs(inv:GetItems() or {}) do consider(it) end end
        local ov = inv.GetOverflowContainer and inv:GetOverflowContainer()
        if ov and ov.GetItems then for _, it in pairs(ov:GetItems() or {}) do consider(it) end end
        return best
    end

    local function rl_mark_refuel_superseded(t)
        local pr = rl_policy.pending_refuel
        if pr and not pr.superseded then
            pr.superseded = true
            pr.deadline = math.min(pr.deadline or (t + 0.6), t + 0.6)
        end
    end

    local function rl_clear_pursuit(keep_flag)
        if rl_policy.pursuing_verb == 13 then
            rl_mark_refuel_superseded(now())
        end
        if not keep_flag then rl_policy.pursuing = false end
        rl_policy.pursuing_id = nil
        rl_policy.pursuing_verb = nil
        rl_policy.pursuing_target = nil
        rl_policy.pursuing_deadline = nil
    end

    local function rl_find_nearest(px, pz, max_r, pred)
        local best, best_d2 = nil, max_r * max_r
        for _, ent in ipairs(G.TheSim:FindEntities(px, 0, pz, max_r)) do
            if ent and ent:IsValid() and not ent:HasTag("INLIMBO") and ent.Transform and pred(ent) then
                local ex, _, ez = ent.Transform:GetWorldPosition()
                local d2 = (ex - px)^2 + (ez - pz)^2
                if d2 <= max_r * max_r and is_closer_ent(d2, ent, best_d2, best) then
                    best, best_d2 = ent, d2
                end
            end
        end
        return best
    end

    local function rl_release_attack()
        if rl_policy.pursuing and G.RPC and G.RPC.StopControl and G.CONTROL_ATTACK then
            G.SendRPCToServer(G.RPC.StopControl, G.CONTROL_ATTACK)
        end
    end

    local function rl_release_movement(clear_restore)
        local had_motion = rl_policy.last_move ~= 0 or rl_policy.pursuing or rl_policy.pending_toss ~= nil
        local was_pursuing = rl_policy.pursuing
        if had_motion and lifecycle() == "in_game" and G.SendRPCToServer and G.RPC then
            pcall(rl_release_attack)
            pcall(G.SendRPCToServer, G.RPC.StopWalking)
            local player = G.ThePlayer
            if was_pursuing and player and player:IsValid() and player.Transform and G.ACTIONS and G.ACTIONS.WALKTO then
                local px, _, pz = player.Transform:GetWorldPosition()
                pcall(G.SendRPCToServer, G.RPC.LeftClick, G.ACTIONS.WALKTO.code, px, pz, nil, true, 0, nil, nil, nil, false)
            end
        end
        if not clear_restore and rl_policy.pending_toss then
            local prev_h = rl_policy.pending_toss.prev_hands
            if prev_h == "lantern" or (prev_h and rl_policy.melee_rank[prev_h]) then
                local t = now()
                rl_policy.restore_hands = {prefab = prev_h, after = t, toss_confirm_by = t, attempts = 0}
            end
        end
        rl_policy.last_move = 0
        rl_clear_pursuit()
        rl_policy.pending_toss = nil
        if clear_restore then rl_policy.restore_hands = nil end
    end

    local function rl_apply_move(player, px, pz, move, dx, dz, req_id)
        if req_id and rl_policy.move_hold_req_id and req_id <= rl_policy.move_hold_req_id then return end
        if move and move > 0 then rl_policy.action_hold_until = 0 end
        rl_release_attack()
        rl_clear_pursuit(true)
        if move and move > 0 and type(dx) == "number" and type(dz) == "number" then
            if rl_policy.last_move ~= move or rl_policy.pursuing or not player:HasTag("moving") then
                G.SendRPCToServer(G.RPC.DirectWalking, dx, dz)
            end
            rl_policy.last_move = move
            rl_policy.pursuing = false
        else
            if rl_policy.last_move ~= 0 or rl_policy.pursuing or player:HasTag("moving") then
                G.SendRPCToServer(G.RPC.StopWalking)
                if rl_policy.pursuing and G.ACTIONS and G.ACTIONS.WALKTO then
                    G.SendRPCToServer(G.RPC.LeftClick, G.ACTIONS.WALKTO.code, px, pz, nil, true, 0, nil, nil, nil, false)
                end
            end
            rl_policy.last_move = 0
            rl_policy.pursuing = false
        end
    end

    local function rl_verb_ready(verb, cd)
        local t = now()
        if t < (rl_policy.verb_cd[verb] or 0) then return false end
        rl_policy.verb_cd[verb] = t + cd
        return true
    end

    local function rl_build_receipt(outcome, reason, extra)
        rl_policy.receipt_seq = (rl_policy.receipt_seq or 0) + 1
        local player = G.ThePlayer
        local hp_after = player and player:IsValid() and player.replica and player.replica.health
            and player.replica.health.GetCurrent and player.replica.health:GetCurrent() or nil
        local elapsed = rl_policy.started_at and math.max(0, now() - rl_policy.started_at) or 0
        return {
            receipt_seq = rl_policy.receipt_seq,
            activation_id = rl_policy.activation_id,
            outcome = outcome,
            reason = reason,
            elapsed_s = r2(elapsed),
            steps = rl_policy.step or 0,
            hits_taken = rl_policy.hits_taken or 0,
            damage_taken = r2(rl_policy.damage_taken or 0),
            health_before = r2(rl_policy.health_before),
            health_after = r2(hp_after),
            guardian_id = (extra and extra.guardian_id) or rl_policy.guardian_id,
            chest_id = extra and extra.chest_id or nil,
            overlap_prefab = extra and extra.overlap_prefab or nil,
            overlap_target_id = extra and extra.overlap_target_id or nil,
            handoff_mode = extra and extra.handoff_mode or nil,
            backend = rl_policy.backend,
        }
    end

    local function rl_finish(outcome, reason, extra)
        rl_policy.last_receipt = rl_build_receipt(outcome, reason, extra)
        rl_policy.revoked_activation_id = rl_policy.activation_id or ("local:" .. tostring(rl_policy.gen or 0))
        rl_policy.revoked_reason = reason
        rl_policy.stop(reason, true)
    end

    local function rl_track_damage(frame)
        local p = frame and frame.p
        if not p then return end
        local hit = false
        if p.hp ~= nil then
            if rl_policy.health_before == nil then rl_policy.health_before = p.hp end
            if rl_policy.last_hp ~= nil and p.hp < rl_policy.last_hp - 1e-4 then
                rl_policy.damage_taken = (rl_policy.damage_taken or 0) + (rl_policy.last_hp - p.hp)
                hit = true
            end
            rl_policy.last_hp = p.hp
        end
        if p.head ~= nil and p.head_pct ~= nil and rl_policy.last_head_prefab == p.head
            and rl_policy.last_head_pct ~= nil and p.head_pct < rl_policy.last_head_pct - 1e-4 then
            hit = true
        end
        if p.body ~= nil and p.body_pct ~= nil and rl_policy.last_body_prefab == p.body
            and rl_policy.last_body_pct ~= nil and p.body_pct < rl_policy.last_body_pct - 1e-4 then
            hit = true
        end
        rl_policy.last_head_prefab, rl_policy.last_head_pct = p.head, p.head_pct
        rl_policy.last_body_prefab, rl_policy.last_body_pct = p.body, p.body_pct
        if hit then rl_policy.hits_taken = (rl_policy.hits_taken or 0) + 1 end
    end

    local function rl_check_completion(frame)
        if not frame then return false end
        local chest_rec = nil
        local new_chest_rec = nil
        local init_chests = rl_policy.initial_chest_ids or {}
        for _, item in ipairs(frame.loot or {}) do
            if item.prefab == "minotaurchest" then
                if not chest_rec then chest_rec = item end
                if not init_chests[item.id] and not new_chest_rec then new_chest_rec = item end
            end
        end
        if frame.ag then
            rl_policy.guardian_id = frame.ag.id
            if frame.ag.dead == true or frame.ag.anim == "death" then
                rl_finish("guardian_killed", "guardian_killed", {
                    guardian_id = frame.ag.id,
                    chest_id = (new_chest_rec or chest_rec) and (new_chest_rec or chest_rec).id or nil,
                })
                return true
            end
            rl_policy.saw_living_ag = true
        end
        local trigger_chest = new_chest_rec or ((not frame.ag) and chest_rec or nil)
        if trigger_chest then
            rl_finish("chest_spawned", "chest_spawned", {
                guardian_id = rl_policy.guardian_id,
                chest_id = trigger_chest.id,
            })
            return true
        end
        return false
    end

    local function rl_check_overlap(player, frame)
        if rl_policy.allow_overlap_guard == false then return false end
        if not (player and player:IsValid() and player.Transform and G.TheSim and G.TheSim.FindEntities) then return false end
        local px, _, pz = player.Transform:GetWorldPosition()
        local best_ent, best_pr, best_d2, best_x, best_z = nil, nil, math.huge, nil, nil
        for _, ent in ipairs(G.TheSim:FindEntities(px, 0, pz, 20)) do
            if ent and ent:IsValid() and ent ~= player and ent.Transform
                and not ent:HasTag("INLIMBO") and not ent:HasTag("isdead")
                and not ent:HasTag("sleeping") and not ent:HasTag("noattack") and not ent:HasTag("invisible") then
                local pr = ent.prefab
                local range = OVERLAP_RANGES[pr]
                local norm_pr = pr
                if not range and pr == "monkey" and ent:HasTag("nightmare") then
                    range = 14.0
                    norm_pr = "monkey_nightmare"
                end
                if range then
                    local seen = not G.CanEntitySeeTarget or G.CanEntitySeeTarget(player, ent) == true
                    if seen then
                        local ex, _, ez = ent.Transform:GetWorldPosition()
                        local d2 = (ex - px)^2 + (ez - pz)^2
                        if d2 <= range * range then
                            local mc = ent.replica and ent.replica.combat
                            local targeting = (mc and mc.GetTarget and mc:GetTarget() == player) == true
                            if targeting and is_closer_ent(d2, ent, best_d2, best_ent) then
                                best_ent, best_pr, best_d2, best_x, best_z = ent, norm_pr, d2, ex, ez
                            end
                        end
                    end
                end
            end
        end
        if not best_ent then return false end

        local fx, fz = px - best_x, pz - best_z
        local fm = math.sqrt(fx * fx + fz * fz)
        if fm > 1e-4 then fx, fz = fx / fm, fz / fm else fx, fz = 1.0, 0.0 end
        if frame and frame.ag and frame.ag.x and frame.ag.z then
            local ax, az = px - frame.ag.x, pz - frame.ag.z
            local am = math.sqrt(ax * ax + az * az)
            if am > 1e-4 then
                local bx, bz = fx + 0.5 * (ax / am), fz + 0.5 * (az / am)
                local bm = math.sqrt(bx * bx + bz * bz)
                if bm > 1e-4 then fx, fz = bx / bm, bz / bm end
            end
        end

        local handoff_mode = "evade_and_escape"
        rl_finish("overlap_handoff", "overlap_threat", {
            guardian_id = rl_policy.guardian_id,
            overlap_prefab = best_pr,
            overlap_target_id = tostring(best_ent.GUID),
            handoff_mode = handoff_mode,
        })
        if ctx.handoff_to_combat_rl then
            pcall(ctx.handoff_to_combat_rl, {
                mode = handoff_mode,
                flee_dx = fx,
                flee_dz = fz,
                has_flee_bearing = true,
                loot_mode = "none",
                timeout_seconds = 30,
                activation_id = "ag-overlap:" .. tostring(rl_policy.receipt_seq or 0),
            })
        end
        return true
    end

    local function rl_execute(resp, req_id)
        local combat = ctx.get_combat()
        if not rl_policy.active or type(resp) ~= "table" or resp.ok ~= true or resp.active ~= true then return end
        if lifecycle() ~= "in_game" or ctx.get_active() or (combat and combat.encounter) then return end
        local player = G.ThePlayer
        if not player or not player:IsValid() or not player.Transform then return end
        local ctrl = player.components and player.components.playercontroller
        if ctrl and ctrl.IsEnabled and not ctrl:IsEnabled() then return end
        local inv = player.replica and player.replica.inventory
        if not inv or not G.SendRPCToServer or not G.RPC or not G.ACTIONS then return end
        local t = now()
        local px, _, pz = player.Transform:GetWorldPosition()
        local busy = ctrl and ctrl.IsBusy and ctrl:IsBusy() == true or false
        local hands = inv.GetEquippedItem and inv:GetEquippedItem(G.EQUIPSLOTS.HANDS)
        local head = inv.GetEquippedItem and inv:GetEquippedItem(G.EQUIPSLOTS.HEAD)
        local active_item = inv.GetActiveItem and inv:GetActiveItem()

        if rl_policy.pending_refuel then
            local pr = rl_policy.pending_refuel
            local verified, gone, extinguished = false, false, false
            local ptgt = pr.target
            if pr.kind == "carried" then
                if not ptgt or not ptgt:IsValid() then gone = true
                else
                    local cl = ptgt.replica and ptgt.replica.inventoryitem and ptgt.replica.inventoryitem.classified
                    local pct = cl and cl.percentused and cl.percentused:value()
                    local cur_pct = (pct ~= nil and pct ~= 255) and (pct / 100) or nil
                    verified = cur_pct ~= nil and pr.pct0 ~= nil and cur_pct > pr.pct0 + 0.005
                end
            else
                if not ptgt or not ptgt:IsValid() or ptgt:HasTag("INLIMBO") then gone = true
                else
                    local cur_r = lantern_light_radius(ptgt)
                    if cur_r <= 0.5 then extinguished = true
                    else verified = cur_r > (pr.r0 or 0) + 0.01 end
                end
            end
            local expired = pr.deadline and t >= pr.deadline and not busy
            if ((verified or gone or extinguished) and not busy) or expired then
                if verified and not busy then
                    rl_policy.refuel_completed_req_id = rl_policy.req_id
                    rl_policy.verb_cd[13] = math.max(rl_policy.verb_cd[13] or 0, t + 0.15)
                elseif (extinguished or expired) and not pr.superseded and pr.kind == "ground" and rl_policy.pursuing and rl_policy.pursuing_verb == 13 then
                    if not extinguished then
                        rl_policy.verb_cd[13] = math.max(rl_policy.verb_cd[13] or 0, t + 1.0)
                    end
                    G.SendRPCToServer(G.RPC.StopWalking)
                    if G.ACTIONS and G.ACTIONS.WALKTO then
                        G.SendRPCToServer(G.RPC.LeftClick, G.ACTIONS.WALKTO.code, px, pz, nil, true, 0, nil, nil, nil, false)
                    end
                end
                rl_policy.pending_refuel = nil
                if rl_policy.pursuing and rl_policy.pursuing_verb == 13 then rl_clear_pursuit() end
            end
        end

        if active_item then
            if t >= (rl_policy.active_clear_cd or 0) then
                if not head and rl_policy.head_armor[active_item.prefab] and G.RPC.EquipActiveItem then
                    G.SendRPCToServer(G.RPC.EquipActiveItem)
                elseif G.RPC.ReturnActiveItem then
                    G.SendRPCToServer(G.RPC.ReturnActiveItem)
                end
                rl_policy.active_clear_cd = t + 0.30
            end
            rl_apply_move(player, px, pz, tonumber(resp.move) or 0, tonumber(resp.move_dx) or 0, tonumber(resp.move_dz) or 0, req_id)
            return
        end

        if not head and not rl_policy.pending_toss and not busy and not active_item and t >= (rl_policy.hat_cd or 0) then
            local spare_hat = rl_policy.find_best_ranked(player, rl_policy.head_armor)
            if spare_hat and G.ACTIONS.EQUIP then
                G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EQUIP.code, spare_hat)
                rl_policy.hat_cd = t + 0.5
            end
        end

        if rl_policy.pending_toss then
            local pt = rl_policy.pending_toss
            if t > pt.expire then
                if (pt.prev_hands == "lantern" or (pt.prev_hands and rl_policy.melee_rank[pt.prev_hands]))
                    and (not hands or hands.prefab == "torch") then
                    rl_policy.restore_hands = {prefab = pt.prev_hands, after = t, toss_confirm_by = t, attempts = 0}
                end
                rl_policy.pending_toss = nil
            elseif hands and hands.prefab == "torch" and not busy and G.ACTIONS.TOSS then
                if rl_policy.last_move ~= 0 then G.SendRPCToServer(G.RPC.StopWalking); rl_policy.last_move = 0 end
                G.SendRPCToServer(G.RPC.RightClick, G.ACTIONS.TOSS.code, pt.x, pt.z, nil, nil, true, 0, nil, nil, nil, false)
                if pt.prev_hands == "lantern" or (pt.prev_hands and rl_policy.melee_rank[pt.prev_hands]) then
                    rl_policy.restore_hands = {prefab = pt.prev_hands, after = t + 0.25, toss_confirm_by = t + 0.55, attempts = 0}
                end
                rl_policy.pending_toss = nil
                rl_clear_pursuit()
                return
            else
                return
            end
        end

        local move = tonumber(resp.move) or 0
        local dx = tonumber(resp.move_dx) or 0
        local dz = tonumber(resp.move_dz) or 0
        local verb = tonumber(resp.verb) or 0
        rl_policy.last_verb = verb

        local function rl_verb_dispatches_hand_change()
            if busy or active_item then return nil end
            if t < (rl_policy.verb_cd[verb] or 0) then return nil end
            if verb == 4 then
                local best_m = (not (hands and rl_policy.melee_rank[hands.prefab])) and rl_policy.find_best_ranked(player, rl_policy.melee_rank) or nil
                if best_m ~= nil then
                    return (rl_policy.restore_hands and rl_policy.restore_hands.prefab == best_m.prefab) and "same" or "cancel"
                end
            elseif verb == 5 then
                if (not hands or hands.prefab ~= "lantern") and rl_find_inv_item(player, "lantern", false, true) ~= nil then
                    return (rl_policy.restore_hands and rl_policy.restore_hands.prefab == "lantern") and "same" or "cancel"
                end
            elseif verb == 6 then
                if (not hands or hands.prefab ~= "torch") and rl_find_inv_item(player, "torch", false, false) ~= nil then return "cancel" end
            elseif verb == 7 then
                if rl_find_inv_item(player, "lantern", true, false) ~= nil then
                    return (rl_policy.restore_hands and rl_policy.restore_hands.prefab == "lantern") and "cancel" or "defer"
                end
            elseif verb == 14 then
                if (hands and hands.prefab == "torch") or rl_find_inv_item(player, "torch", false, false) ~= nil then return "defer" end
            end
            return nil
        end

        if rl_policy.pursuing and (rl_policy.pursuing_verb == 8 or rl_policy.pursuing_verb == 15 or rl_policy.pursuing_verb == 17) then
            local ptgt = rl_policy.pursuing_target
            local pverb = rl_policy.pursuing_verb
            local completed = false
            if pverb == 8 or pverb == 15 then
                completed = (not ptgt or not ptgt:IsValid() or ptgt:HasTag("INLIMBO"))
            else
                completed = (not ptgt or not ptgt:IsValid())
                    or (ptgt.AnimState and ptgt.AnimState.IsCurrentAnimation and ptgt.AnimState:IsCurrentAnimation("open") == true)
            end
            local stalled = rl_policy.pursuing_deadline and t >= rl_policy.pursuing_deadline and not busy
            if (completed and not busy) or stalled then
                if stalled and not completed then
                    if pverb then rl_policy.verb_cd[pverb] = math.max(rl_policy.verb_cd[pverb] or 0, t + 1.0) end
                    G.SendRPCToServer(G.RPC.StopWalking)
                    if G.ACTIONS and G.ACTIONS.WALKTO then
                        G.SendRPCToServer(G.RPC.LeftClick, G.ACTIONS.WALKTO.code, px, pz, nil, true, 0, nil, nil, nil, false)
                    end
                end
                rl_clear_pursuit()
            end
        end

        local function rl_try_restore_hands(gate_attacks)
            if not rl_policy.restore_hands then return false end
            local rh = rl_policy.restore_hands
            local override_mode = rl_verb_dispatches_hand_change()
            local is_attack_verb = gate_attacks and (verb == 1 or verb == 2 or verb == 3 or verb == 16)
            local ground_pursuit = rl_policy.pursuing
                and (rl_policy.pursuing_verb == 8 or rl_policy.pursuing_verb == 13 or rl_policy.pursuing_verb == 15 or rl_policy.pursuing_verb == 17)
            local holding_action = (rl_policy.action_hold_until and t < rl_policy.action_hold_until)
            local awaiting_restore = (not hands) or (hands.prefab == "torch")
            local it = awaiting_restore and rl_find_inv_item(player, rh.prefab, false, rh.prefab == "lantern") or nil
            local exhausted = (rh.attempts or 0) >= 4 and t >= (rh.retry_at or 0)
            if exhausted or (not awaiting_restore) or override_mode == "cancel" or (awaiting_restore and not it) then
                rl_policy.restore_hands = nil
                return false
            elseif override_mode == "same" then
                return false
            elseif override_mode == "defer" or holding_action or player:HasTag("attack") then
                rh.after = math.max(rh.after, t + 0.15)
                return is_attack_verb and awaiting_restore
            elseif ground_pursuit then
                return is_attack_verb and awaiting_restore
            else
                local ready_for_equip = (not hands and t >= rh.after)
                    or (hands and hands.prefab == "torch" and t >= math.max(rh.after, rh.toss_confirm_by or 0))
                if ready_for_equip and not busy and not active_item and it and G.ACTIONS.EQUIP then
                    if t >= (rh.retry_at or 0) then
                        G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EQUIP.code, it)
                        rh.attempts = (rh.attempts or 0) + 1
                        rh.retry_at = t + 0.25
                    end
                end
                return is_attack_verb and awaiting_restore
            end
        end

        if req_id and rl_policy.move_hold_req_id and req_id <= rl_policy.move_hold_req_id then return end
        if verb <= 6 or verb == 16 then
            if rl_try_restore_hands(true) then return end
        end

        if verb == 0 then
            if move == 0 and rl_policy.pursuing and rl_policy.pursuing_verb == 13 then return end
            rl_apply_move(player, px, pz, move, dx, dz, req_id)
            return
        end

        if verb == 4 or verb == 5 or verb == 6 then
            rl_apply_move(player, px, pz, move, dx, dz, req_id)
            if active_item or busy then return end
            if verb == 4 and not (hands and rl_policy.melee_rank[hands.prefab]) and rl_verb_ready(4, 0.25) then
                local it = rl_policy.find_best_ranked(player, rl_policy.melee_rank)
                if it and G.ACTIONS.EQUIP then
                    if rl_policy.restore_hands and rl_policy.restore_hands.prefab == it.prefab then
                        rl_policy.restore_hands.attempts = (rl_policy.restore_hands.attempts or 0) + 1
                        rl_policy.restore_hands.retry_at = t + 0.25
                    else
                        rl_policy.restore_hands = nil
                    end
                    G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EQUIP.code, it)
                end
            elseif verb == 5 and (not hands or hands.prefab ~= "lantern") and rl_verb_ready(5, 0.25) then
                local it = rl_find_inv_item(player, "lantern", false, true)
                if it and G.ACTIONS.EQUIP then
                    if rl_policy.restore_hands and rl_policy.restore_hands.prefab == "lantern" then
                        rl_policy.restore_hands.attempts = (rl_policy.restore_hands.attempts or 0) + 1
                        rl_policy.restore_hands.retry_at = t + 0.25
                    else
                        rl_policy.restore_hands = nil
                    end
                    G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EQUIP.code, it)
                end
            elseif verb == 6 and (not hands or hands.prefab ~= "torch") and rl_verb_ready(6, 0.25) then
                local it = rl_find_inv_item(player, "torch", false, false)
                if it and G.ACTIONS.EQUIP then rl_policy.restore_hands = nil; G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EQUIP.code, it) end
            end
            return
        end

        local function can_see(e) return not G.CanEntitySeeTarget or G.CanEntitySeeTarget(player, e) == true end

        if verb == 1 or verb == 2 or verb == 3 or verb == 16 then
            local combat_rep = player.replica and player.replica.combat
            local target = nil
            if verb == 1 then
                target = rl_find_nearest(px, pz, 48, function(e) return e.prefab == "minotaur" and not e:HasTag("isdead") and can_see(e) end)
            elseif verb == 2 then
                target = rl_find_nearest(px, pz, 30, function(e)
                    return (e.prefab == "terrorbeak" or e.prefab == "ruinsnightmare") and not e:HasTag("isdead") and can_see(e)
                        and (not combat_rep or not combat_rep.CanTarget or combat_rep:CanTarget(e))
                end)
            elseif verb == 3 then
                target = rl_find_nearest(px, pz, 30, function(e)
                    return e.prefab == "crawlinghorror" and not e:HasTag("isdead") and can_see(e)
                        and (not combat_rep or not combat_rep.CanTarget or combat_rep:CanTarget(e))
                end)
            else
                target = rl_find_nearest(px, pz, 30, function(e)
                    return e.prefab == "spider_dropper" and not e:HasTag("isdead") and can_see(e)
                        and (not combat_rep or not combat_rep.CanTarget or combat_rep:CanTarget(e))
                end)
            end
            if target then
                local tx, _, tz = target.Transform:GetWorldPosition()
                local dist2 = (tx - px)^2 + (tz - pz)^2
                local melee_r = (verb == 1) and 5.5 or 4.5
                local can_chain = player:HasTag("attack") and dist2 <= melee_r * melee_r
                if busy and not can_chain then return end
                if rl_policy.last_move ~= 0 then G.SendRPCToServer(G.RPC.StopWalking); rl_policy.last_move = 0 end
                if can_chain then
                    G.SendRPCToServer(G.RPC.AttackButton, target, false, nil, false, true)
                elseif rl_policy.pursuing_id ~= target.GUID or not player:HasTag("moving") or t >= (rl_policy.atk_retry or 0) then
                    G.SendRPCToServer(G.RPC.LeftClick, G.ACTIONS.ATTACK.code, tx, tz, target, true, 0, true, nil, nil, false)
                    rl_policy.atk_retry = t + 0.35
                end
                rl_clear_pursuit()
                rl_policy.pursuing = true
                rl_policy.pursuing_id = target.GUID
                rl_policy.pursuing_verb = verb
                rl_policy.pursuing_target = target
            else
                rl_apply_move(player, px, pz, move, dx, dz, req_id)
            end
            return
        end

        if verb == 13 and rl_policy.pending_refuel then return end
        if (verb == 8 or verb == 15 or verb == 17) and rl_policy.pursuing and rl_policy.pursuing_verb == verb
            and t < (rl_policy.verb_cd[verb] or 0) then return end

        local dispatched_non_loco = false
        local function rl_commit_non_loco(keep_walk)
            dispatched_non_loco = true
            rl_release_attack()
            if rl_policy.last_move ~= 0 then G.SendRPCToServer(G.RPC.StopWalking); rl_policy.last_move = 0 end
            if not keep_walk and rl_policy.pursuing and G.ACTIONS and G.ACTIONS.WALKTO then
                G.SendRPCToServer(G.RPC.LeftClick, G.ACTIONS.WALKTO.code, px, pz, nil, true, 0, nil, nil, nil, false)
            end
            rl_clear_pursuit()
        end

        if verb == 7 and not busy and not active_item and t >= (rl_policy.verb_cd[7] or 0) then
            local it = rl_find_inv_item(player, "lantern", true, false)
            if it then
                rl_verb_ready(7, 0.35)
                rl_commit_non_loco(false)
                if rl_policy.restore_hands then
                    if rl_policy.restore_hands.prefab == "lantern" then rl_policy.restore_hands = nil
                    else rl_policy.restore_hands.after = math.max(rl_policy.restore_hands.after, t + 0.25) end
                end
                rl_policy.move_hold_req_id = rl_policy.req_id
                G.SendRPCToServer(G.RPC.DropItemFromInvTile, it, false)
            end
        elseif verb == 8 and not busy and t >= (rl_policy.verb_cd[8] or 0) then
            local gl = rl_find_nearest(px, pz, 3.5, function(e) return e.prefab == "lantern" and can_see(e) end)
            if gl and G.ACTIONS.PICKUP then
                local same_retry = rl_policy.pursuing and rl_policy.pursuing_verb == 8 and rl_policy.pursuing_id == gl.GUID
                local prev_deadline = same_retry and rl_policy.pursuing_deadline or nil
                rl_verb_ready(8, 0.35)
                rl_commit_non_loco(same_retry)
                local ex, _, ez = gl.Transform:GetWorldPosition()
                G.SendRPCToServer(G.RPC.LeftClick, G.ACTIONS.PICKUP.code, ex, ez, gl, true, 0, nil, nil, nil, false)
                rl_policy.pursuing, rl_policy.pursuing_id, rl_policy.pursuing_verb, rl_policy.pursuing_target = true, gl.GUID, 8, gl
                rl_policy.pursuing_deadline = prev_deadline or (t + 2.5)
                rl_policy.move_hold_req_id = rl_policy.req_id
            end
        elseif verb == 15 and not busy and t >= (rl_policy.verb_cd[15] or 0) then
            local gt = rl_find_nearest(px, pz, 3.5, function(e) return e.prefab == "torch" and not e:HasTag("FX") and can_see(e) end)
            if gt and G.ACTIONS.PICKUP then
                local same_retry = rl_policy.pursuing and rl_policy.pursuing_verb == 15 and rl_policy.pursuing_id == gt.GUID
                local prev_deadline = same_retry and rl_policy.pursuing_deadline or nil
                rl_verb_ready(15, 0.35)
                rl_commit_non_loco(same_retry)
                local ex, _, ez = gt.Transform:GetWorldPosition()
                G.SendRPCToServer(G.RPC.LeftClick, G.ACTIONS.PICKUP.code, ex, ez, gt, true, 0, nil, nil, nil, false)
                rl_policy.pursuing, rl_policy.pursuing_id, rl_policy.pursuing_verb, rl_policy.pursuing_target = true, gt.GUID, 15, gt
                rl_policy.pursuing_deadline = prev_deadline or (t + 2.5)
                rl_policy.move_hold_req_id = rl_policy.req_id
            end
        elseif verb == 17 and not busy and t >= (rl_policy.verb_cd[17] or 0) then
            local ch = rl_find_nearest(px, pz, 3.5, function(e) return e.prefab == "minotaurchest" and can_see(e) end)
            if ch and G.ACTIONS.RUMMAGE then
                local same_retry = rl_policy.pursuing and rl_policy.pursuing_verb == 17 and rl_policy.pursuing_id == ch.GUID
                local prev_deadline = same_retry and rl_policy.pursuing_deadline or nil
                rl_verb_ready(17, 0.45)
                rl_commit_non_loco(same_retry)
                local ex, _, ez = ch.Transform:GetWorldPosition()
                G.SendRPCToServer(G.RPC.LeftClick, G.ACTIONS.RUMMAGE.code, ex, ez, ch, true, 0, nil, nil, nil, false)
                rl_policy.pursuing, rl_policy.pursuing_id, rl_policy.pursuing_verb, rl_policy.pursuing_target = true, ch.GUID, 17, ch
                rl_policy.pursuing_deadline = prev_deadline or (t + 2.5)
                rl_policy.move_hold_req_id = rl_policy.req_id
            end
        elseif verb == 9 and not busy and not player:HasTag("attack") and not active_item and t >= (rl_policy.verb_cd[9] or 0) then
            local glow_rem_now = 0.0
            local function check_wl(e)
                if not (e and e:IsValid() and e.prefab) then return end
                local dur, max_r
                if e.prefab == "wormlight_light_lesser" then dur, max_r = 60.0, 3.0
                elseif e.prefab == "wormlight_light" then dur, max_r = 240.0, 3.0
                elseif e.prefab == "wormlight_light_greater" then dur, max_r = 480.0, 4.5
                else return end
                local par = e.entity and e.entity.GetParent and e.entity:GetParent() or nil
                if par ~= nil and par ~= player then return end
                local lr = read_light_radius(e.Light)
                if lr > 0.05 then
                    local rem = dur * math.min(1.0, lr / max_r)
                    if rem > glow_rem_now then glow_rem_now = rem end
                end
            end
            if player.wormlight then check_wl(player.wormlight) end
            if player.children then for ch in pairs(player.children) do check_wl(ch) end end
            for _, e in ipairs(G.TheSim and G.TheSim:FindEntities(px, 0, pz, 4) or {}) do check_wl(e) end
            local in_light_now = (player.IsInLight and player:IsInLight() == true)
                or (player.LightWatcher and player.LightWatcher.IsInLight and player.LightWatcher:IsInLight() == true)
            local hands_pf = hands and hands.prefab or nil
            local hands_free_lit = in_light_now and hands_pf ~= "lantern" and hands_pf ~= "torch"
            local it = (glow_rem_now <= 22.0 and not hands_free_lit)
                and (rl_find_inv_item(player, "wormlight", false, false) or rl_find_inv_item(player, "wormlight_lesser", false, false)) or nil
            if it and G.ACTIONS.EAT then
                rl_verb_ready(9, 2.0)
                rl_commit_non_loco(false)
                G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EAT.code, it)
                rl_policy.move_hold_req_id = rl_policy.req_id
                rl_policy.action_hold_until = t + 0.30
            end
        elseif verb == 10 and not busy and not player:HasTag("attack") and not active_item and t >= (rl_policy.verb_cd[10] or 0) then
            local it = rl_find_inv_item(player, "perogies", false, false) or rl_find_inv_item(player, "blue_cap", false, false)
            if it and G.ACTIONS.EAT then
                rl_verb_ready(10, 0.45)
                rl_commit_non_loco(false)
                G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EAT.code, it)
                rl_policy.move_hold_req_id = rl_policy.req_id
                rl_policy.action_hold_until = t + 0.30
            end
        elseif verb == 11 and not busy and not player:HasTag("attack") and t >= (rl_policy.verb_cd[11] or 0) then
            local builder = player.replica and player.replica.builder
            if builder and not (builder.IsBusy and builder:IsBusy()) and G.AllRecipes then
                local inv_ok, inv_data = pcall(inventory)
                local counts = (inv_ok and inv_data and inv_data.counts) or {}
                if (counts.rope or 0) >= 1 and (counts.pigskin or 0) >= 1 and G.AllRecipes.footballhat then
                    rl_verb_ready(11, 0.60)
                    rl_commit_non_loco(false)
                    G.SendRPCToServer(G.RPC.MakeRecipeFromMenu, G.AllRecipes.footballhat.rpc_id)
                    rl_policy.move_hold_req_id = rl_policy.req_id
                    rl_policy.action_hold_until = t + 0.35
                elseif (counts.cutgrass or 0) >= 3 and (counts.pigskin or 0) >= 1 and G.AllRecipes.rope then
                    rl_verb_ready(11, 0.60)
                    rl_commit_non_loco(false)
                    G.SendRPCToServer(G.RPC.MakeRecipeFromMenu, G.AllRecipes.rope.rpc_id)
                    rl_policy.move_hold_req_id = rl_policy.req_id
                    rl_policy.action_hold_until = t + 0.35
                end
            end
        elseif verb == 12 and not busy and not player:HasTag("attack") and t >= (rl_policy.verb_cd[12] or 0) then
            local builder = player.replica and player.replica.builder
            if builder and not (builder.IsBusy and builder:IsBusy()) and G.AllRecipes and G.AllRecipes.torch then
                local inv_ok, inv_data = pcall(inventory)
                local counts = (inv_ok and inv_data and inv_data.counts) or {}
                if (counts.cutgrass or 0) >= 2 and (counts.twigs or 0) >= 2 then
                    rl_verb_ready(12, 0.60)
                    rl_commit_non_loco(false)
                    G.SendRPCToServer(G.RPC.MakeRecipeFromMenu, G.AllRecipes.torch.rpc_id)
                    rl_policy.move_hold_req_id = rl_policy.req_id
                    rl_policy.action_hold_until = t + 0.35
                end
            end
        elseif verb == 13 and not busy and not player:HasTag("attack") and not active_item and t >= (rl_policy.verb_cd[13] or 0) then
            local stale_refuel = req_id and rl_policy.refuel_completed_req_id and req_id <= rl_policy.refuel_completed_req_id
            local bulb = (not stale_refuel) and rl_find_inv_item(player, "lightbulb", false, false) or nil
            local bulb_wet = bulb and (
                (bulb.GetIsWet and bulb:GetIsWet() == true)
                or (bulb.HasTag and bulb:HasTag("wet") == true)
            ) or false
            local refuel_act = (bulb_wet and G.ACTIONS.ADDWETFUEL) or G.ACTIONS.ADDFUEL
            if bulb and refuel_act then
                local lamp = rl_find_inv_item(player, "lantern", true, false)
                local lamp_pct0 = nil
                local can_refuel_carried = false
                if lamp and G.RPC.ControllerUseItemOnItemFromInvTile then
                    local cl = lamp.replica and lamp.replica.inventoryitem and lamp.replica.inventoryitem.classified
                    local pct = cl and cl.percentused and cl.percentused:value()
                    lamp_pct0 = (pct ~= nil and pct ~= 255) and (pct / 100) or nil
                    can_refuel_carried = (lamp_pct0 == nil or lamp_pct0 < 0.995)
                end
                if can_refuel_carried then
                    rl_verb_ready(13, 0.25)
                    rl_commit_non_loco(false)
                    rl_policy.pending_refuel = {kind = "carried", target = lamp, pct0 = lamp_pct0, deadline = t + 1.0}
                    G.SendRPCToServer(G.RPC.ControllerUseItemOnItemFromInvTile, refuel_act.code, lamp, bulb)
                    rl_policy.move_hold_req_id = rl_policy.req_id
                    rl_policy.action_hold_until = t + 0.30
                else
                    local gl = rl_find_nearest(px, pz, 3.5, function(e) return e.prefab == "lantern" and can_see(e) end)
                    if gl and G.RPC.ControllerUseItemOnSceneFromInvTile then
                        local gl_r = lantern_light_radius(gl)
                        local gl_pct = (gl_r - 3) / 2
                        local can_refuel_gl = gl_r > 0.5 and gl_pct >= 0.015 and gl_pct < 0.995
                        if can_refuel_gl then
                            rl_verb_ready(13, 0.25)
                            rl_commit_non_loco(false)
                            G.SendRPCToServer(G.RPC.ControllerUseItemOnSceneFromInvTile, refuel_act.code, bulb, gl)
                            rl_policy.pending_refuel = {kind = "ground", target = gl, r0 = gl_r, deadline = t + 2.5}
                            rl_policy.pursuing, rl_policy.pursuing_id, rl_policy.pursuing_verb, rl_policy.pursuing_target = true, gl.GUID, 13, gl
                            rl_policy.pursuing_deadline = t + 2.5
                            rl_policy.move_hold_req_id = rl_policy.req_id
                        end
                    end
                end
            end
        elseif verb == 14 and not busy and not active_item and t >= (rl_policy.verb_cd[14] or 0) then
            local ux, uz, dist = dx, dz, 4.0
            if move <= 0 or (ux * ux + uz * uz) < 0.01 then
                local rot_rad = -math.rad(player.Transform:GetRotation() or 0)
                ux, uz, dist = math.cos(rot_rad), math.sin(rot_rad), 1.5
            end
            local map = G.TheWorld and G.TheWorld.Map
            local tx, tz = px + ux * dist, pz + uz * dist
            if map and map.IsPassableAtPoint then
                for _, scale in ipairs({1.0, 0.75, 0.5, 0.25, 0.0}) do
                    local cx, cz = px + ux * dist * scale, pz + uz * dist * scale
                    if map:IsPassableAtPoint(cx, 0, cz) then tx, tz = cx, cz; break end
                end
            end
            if hands and hands.prefab == "torch" and G.ACTIONS.TOSS then
                rl_verb_ready(14, 0.50)
                rl_commit_non_loco()
                G.SendRPCToServer(G.RPC.RightClick, G.ACTIONS.TOSS.code, tx, tz, nil, nil, true, 0, nil, nil, nil, false)
                if rl_policy.restore_hands then
                    rl_policy.restore_hands.after = math.max(rl_policy.restore_hands.after, t + 0.25)
                end
            else
                local torch_item = rl_find_inv_item(player, "torch", false, false)
                if torch_item and G.ACTIONS.EQUIP then
                    local prev_prefab = (hands and hands.prefab) or (rl_policy.restore_hands and rl_policy.restore_hands.prefab) or nil
                    rl_verb_ready(14, 0.50)
                    rl_commit_non_loco()
                    rl_policy.restore_hands = nil
                    G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EQUIP.code, torch_item)
                    rl_policy.pending_toss = {x = tx, z = tz, expire = t + 0.9, prev_hands = prev_prefab}
                end
            end
        end
        if dispatched_non_loco then
            if rl_policy.restore_hands and verb ~= 7 and verb ~= 14 then
                rl_policy.restore_hands.after = math.max(rl_policy.restore_hands.after, t + 0.15)
            end
        else
            rl_try_restore_hands(false)
        end
    end

    local function rl_record_rtt(ms)
        if type(ms) ~= "number" or ms ~= ms or ms < 0 then return end
        local rounded = r2(ms)
        if not rounded then return end
        local arr = rl_policy.rtt_samples
        local cap = 200
        local idx = (rl_policy.rtt_head or 0) % cap + 1
        arr[idx] = rounded
        rl_policy.rtt_head = idx
        rl_policy.rtt_count = (rl_policy.rtt_count or 0) + 1
        rl_policy.rtt_last_ms = rounded
        if rl_policy.rtt_max_ms == nil or rounded > rl_policy.rtt_max_ms then
            rl_policy.rtt_max_ms = rounded
        end
    end

    local function rl_rtt_summary()
        local arr = rl_policy.rtt_samples or {}
        local n = #arr
        if n == 0 then return {samples = 0, last_ms = nil, p50_ms = nil, max_ms = nil} end
        local sorted = {}
        for i = 1, n do sorted[i] = arr[i] end
        table.sort(sorted)
        local p50 = (n % 2 == 1) and sorted[(n + 1) / 2] or r2((sorted[n / 2] + sorted[n / 2 + 1]) * 0.5)
        return {samples = rl_policy.rtt_count or n, last_ms = rl_policy.rtt_last_ms, p50_ms = p50, max_ms = rl_policy.rtt_max_ms}
    end

    local function rl_lookup_global(name, getter)
        if G.rawget then
            local gv = G.rawget(G, name)
            if gv ~= nil then return gv end
        end
        local ok_v, v = pcall(getter)
        if ok_v and v ~= nil then return v end
        return nil
    end

    local function rl_ensure_lua_engine()
        if rl_policy.lua_engine then return rl_policy.lua_engine, nil end
        if not rl_policy.lua_mod then
            local cand = rl_lookup_global("DST_MCP_AgLua", function() return DST_MCP_AgLua end)
            if type(cand) ~= "table" or type(cand.create_engine) ~= "function" then cand = nil end
            local last_err = nil
            if not cand and modimport then
                local ok_m, res_m = pcall(modimport, "scripts/dst_mcp/ag_lua_runtime.lua")
                if ok_m then
                    if type(res_m) == "table" and type(res_m.create_engine) == "function" then
                        cand = res_m
                    else
                        local g_c = rl_lookup_global("DST_MCP_AgLua", function() return DST_MCP_AgLua end)
                        if type(g_c) == "table" and type(g_c.create_engine) == "function" then cand = g_c end
                    end
                else
                    last_err = tostring(res_m)
                end
            end
            if not cand and G.require then
                local ok_r, res_r = pcall(G.require, "dst_mcp/ag_lua_runtime")
                if ok_r and type(res_r) == "table" and type(res_r.create_engine) == "function" then
                    cand = res_r
                elseif not ok_r and not last_err then
                    last_err = tostring(res_r)
                end
            end
            if not cand then
                rl_policy.lua_error = "ag_lua_runtime.lua unavailable" .. (last_err and (": " .. last_err) or "")
                return nil, rl_policy.lua_error
            end
            rl_policy.lua_mod = cand
        end
        local spec = rl_lookup_global("DST_MCP_AgLuaWeights", function() return DST_MCP_AgLuaWeights end)
        if type(spec) ~= "table" or type(spec.obs_schema_version) ~= "string" then spec = nil end
        local w_err = nil
        if not spec and modimport then
            local ok_wm, res_wm = pcall(modimport, "scripts/dst_mcp/ag_lua_weights.lua")
            if ok_wm then
                if type(res_wm) == "table" and type(res_wm.obs_schema_version) == "string" then
                    spec = res_wm
                else
                    local g_w = rl_lookup_global("DST_MCP_AgLuaWeights", function() return DST_MCP_AgLuaWeights end)
                    if type(g_w) == "table" and type(g_w.obs_schema_version) == "string" then spec = g_w end
                end
            else
                w_err = tostring(res_wm)
            end
        end
        if not spec and G.require then
            local ok_wr, res_wr = pcall(G.require, "dst_mcp/ag_lua_weights")
            if ok_wr and type(res_wr) == "table" and type(res_wr.obs_schema_version) == "string" then
                spec = res_wr
            elseif not ok_wr and not w_err then
                w_err = tostring(res_wr)
            end
        end
        if not spec then
            rl_policy.lua_error = "ag_lua_weights.lua unavailable" .. (w_err and (": " .. w_err) or "")
            return nil, rl_policy.lua_error
        end
        local ok_e, eng_or_err = pcall(rl_policy.lua_mod.create_engine, spec, G)
        if not ok_e or type(eng_or_err) ~= "table" or type(eng_or_err.step_frame) ~= "function" then
            rl_policy.lua_error = "ag_lua create_engine failed: " .. tostring(eng_or_err)
            return nil, rl_policy.lua_error
        end
        rl_policy.lua_engine = eng_or_err
        rl_policy.lua_info = eng_or_err.info
        rl_policy.lua_error = nil
        return eng_or_err, nil
    end

    function rl_policy.snapshot()
        local li = rl_policy.lua_info
        return {
            active = rl_policy.active == true,
            backend = rl_policy.backend,
            hz = rl_policy.hz,
            step = rl_policy.step or 0,
            last_move = rl_policy.last_move or 0,
            last_verb = rl_policy.last_verb or 0,
            activation_id = rl_policy.activation_id,
            revoked_activation_id = rl_policy.revoked_activation_id,
            revoked_reason = rl_policy.revoked_reason,
            hits_taken = rl_policy.hits_taken or 0,
            damage_taken = r2(rl_policy.damage_taken or 0),
            receipt_seq = rl_policy.receipt_seq or 0,
            last_receipt = rl_policy.last_receipt,
            rtt = rl_rtt_summary(),
            lua = {
                ready = rl_policy.lua_engine ~= nil,
                load_ms = li and li.load_ms and r2(li.load_ms) or nil,
                error = rl_policy.lua_error,
                obs_schema_version = li and li.obs_schema_version or nil,
                obs_schema_hash = li and li.obs_schema_hash or nil,
                engine_fingerprint = li and li.engine_fingerprint or nil,
                policy_hz = li and li.policy_hz or nil,
                weights_sha256 = li and li.weights_sha256 or nil,
                arch_variant = li and li.arch_variant or nil,
                actor_params = li and li.actor_params or nil,
            },
        }
    end

    local function rl_tick()
        if not rl_policy.active then return end
        if (rl_policy.world and G.TheWorld ~= rl_policy.world) or (rl_policy.player and G.ThePlayer ~= rl_policy.player) then
            rl_policy.revoke("world_or_player_changed")
            return
        end
        local lc = lifecycle()
        if lc ~= "in_game" then
            rl_policy.revoke(lc == "ghost" and "player_died" or "left_world")
            return
        end
        local combat = ctx.get_combat()
        local combat_api = ctx.get_combat_api()
        if (combat and combat.paused) or (combat_api and combat_api.paused and combat_api.paused()) then
            if rl_policy.last_move ~= 0 or rl_policy.pursuing then
                rl_release_movement(false)
            end
            return
        end
        if ctx.get_active() or (combat and combat.encounter) then return end
        if G.SendRPCToServer ~= demo_rec.wrapped_fn then install_rpc_hook() end
        local t = now()
        if (rl_policy.last_move ~= 0 or rl_policy.pursuing or rl_policy.pending_toss ~= nil)
            and rl_policy.last_ok_at and (t - rl_policy.last_ok_at) >= 1.0 then
            rl_release_movement()
        end
        if rl_policy.backend ~= "lua" then
            if rl_policy.inflight_count >= 2 and rl_policy.inflight_at and (t - rl_policy.inflight_at) < 1.5 then return end
            if rl_policy.inflight_at and (t - rl_policy.inflight_at) >= 1.5 then rl_policy.inflight_count = 0 end
        end
        local rpcs = rl_policy.rpcs
        rl_policy.rpcs = {}
        rl_policy.step = rl_policy.step + 1
        local frame = build_arena_frame(lc, rpcs, rl_policy.step)
        if not frame then return end
        rl_track_damage(frame)
        if rl_check_completion(frame) then return end
        if rl_check_overlap(G.ThePlayer, frame) then return end

        if rl_policy.backend == "lua" then
            local eng, lerr = rl_ensure_lua_engine()
            if not eng then
                rl_policy.revoke("ag_lua_unavailable: " .. tostring(lerr))
                return
            end
            rl_policy.req_id = rl_policy.req_id + 1
            local my_id = rl_policy.req_id
            local t0 = G.walltime and G.walltime() or t
            local ok_step, resp = pcall(eng.step_frame, frame)
            local t1 = G.walltime and G.walltime() or now()
            if not ok_step or type(resp) ~= "table" or resp.ok ~= true then
                local step_err = "ag_lua_step_failed: "
                    .. tostring((not ok_step and resp) or (type(resp) == "table" and resp.error) or "invalid_response")
                report_error(step_err)
                rl_policy.revoke(step_err)
                return
            end
            local lat_ms = (type(resp.latency_ms) == "number" and resp.latency_ms > 0)
                and resp.latency_ms or math.max(0, (t1 - t0) * 1000.0)
            rl_record_rtt(lat_ms)
            if resp.active == true then
                rl_policy.fail_streak = 0
                rl_policy.last_ok_at = now()
            end
            rl_policy.last_applied = my_id
            local ok_ex, ex_err = pcall(rl_execute, resp, my_id)
            if not ok_ex then
                local exec_msg = "ag_lua_execute_failed: " .. tostring(ex_err)
                report_error(exec_msg)
                rl_policy.revoke(exec_msg)
            end
            return
        end

        if is_mcp and ctx.http_post_act then
            local ok, payload = pcall(json.encode_compliant, frame)
            if not ok or not payload then return end
            rl_policy.req_id = rl_policy.req_id + 1
            local my_id = rl_policy.req_id
            local my_gen = rl_policy.gen
            local sent_at = t
            rl_policy.inflight_count = rl_policy.inflight_count + 1
            rl_policy.inflight_at = t
            ctx.http_post_act(rl_policy.url, payload, function(body, success, status)
                if my_gen ~= rl_policy.gen then return end
                rl_policy.inflight_count = math.max(0, rl_policy.inflight_count - 1)
                local reply_t = now()
                if success and status == 200 then
                    rl_record_rtt((reply_t - sent_at) * 1000.0)
                end
                if not rl_policy.active or my_id <= rl_policy.last_applied then return end
                if (reply_t - sent_at) >= 1.0 then
                    rl_policy.fail_streak = (rl_policy.fail_streak or 0) + 1
                    rl_release_movement()
                    return
                end
                if not success or status ~= 200 then
                    rl_policy.fail_streak = (rl_policy.fail_streak or 0) + 1
                    if rl_policy.fail_streak >= 2 or (rl_policy.last_ok_at and (reply_t - rl_policy.last_ok_at) >= 0.75) then
                        rl_release_movement()
                    end
                    return
                end
                local dok, resp = pcall(json.decode, body)
                if not dok or type(resp) ~= "table" then
                    rl_policy.fail_streak = (rl_policy.fail_streak or 0) + 1
                    if rl_policy.fail_streak >= 2 or (rl_policy.last_ok_at and (reply_t - rl_policy.last_ok_at) >= 0.75) then
                        rl_release_movement()
                    end
                    return
                end
                if resp.ok == true and resp.active == true then
                    rl_policy.fail_streak = 0
                    rl_policy.last_ok_at = reply_t
                end
                rl_policy.last_applied = my_id
                local ok_ex, ex_err = pcall(rl_execute, resp, my_id)
                if not ok_ex then
                    local exec_msg = "rl_policy_execute_failed: " .. tostring(ex_err)
                    report_error(exec_msg)
                    rl_policy.revoke(exec_msg)
                end
            end)
        end
    end

    function rl_policy.unload_lua_engine()
        rl_policy.lua_engine = nil
        rl_policy.lua_mod = nil
        rl_policy.lua_info = nil
    end

    function rl_policy.stop(reason, keep_receipt)
        if rl_policy.task then rl_policy.task:Cancel(); rl_policy.task = nil end
        local was_active = rl_policy.active
        if was_active and not keep_receipt and reason ~= "disconnected" then
            local stop_reason = (reason == "disabled" or reason == nil) and "stopped" or reason
            local outcome = (stop_reason == "manual_takeover") and "manual_takeover" or "stopped"
            rl_policy.last_receipt = rl_build_receipt(outcome, stop_reason)
        end
        rl_policy.gen = (rl_policy.gen or 0) + 1
        rl_policy.active = false
        rl_policy.activation_id = nil
        rl_policy.world = nil
        rl_policy.player = nil
        rl_policy.inflight_count = 0
        rl_policy.fail_streak = 0
        rl_policy.refuel_completed_req_id = nil
        rl_policy.move_hold_req_id = nil
        rl_policy.action_hold_until = 0
        rl_policy.pending_refuel = nil
        rl_policy.rpcs = {}
        if was_active and reason ~= "disconnected" then
            pcall(rl_release_movement, true)
        else
            rl_policy.last_move = 0
            rl_clear_pursuit()
            rl_policy.pending_toss = nil
            rl_policy.restore_hands = nil
        end
        if was_active and cm.on_boss_stop then pcall(cm.on_boss_stop, reason) end
        if cm.hud and cm.hud.refresh_hud then pcall(cm.hud.refresh_hud) end
    end

    function rl_policy.revoke(reason)
        if not rl_policy.active then return end
        local receipt_reason = (reason == nil or reason == "Manual gameplay input took control") and "manual_takeover" or reason
        local outcome = (receipt_reason == "player_died" and "player_died")
            or (receipt_reason == "manual_takeover" and "manual_takeover")
            or "stopped"
        rl_policy.last_receipt = rl_build_receipt(outcome, receipt_reason)
        rl_policy.revoked_activation_id = rl_policy.activation_id or ("local:" .. tostring(rl_policy.gen))
        rl_policy.revoked_reason = reason or "Manual gameplay input took control"
        rl_policy.stop(receipt_reason == "manual_takeover" and "manual_takeover" or receipt_reason, true)
    end

    function rl_policy.sync(cfg)
        if type(cfg) ~= "table" then return end
        local want_backend = (is_mcp and cfg.backend == "rl") and "rl" or "lua"
        local url_ok = is_mcp and ctx.http_url_valid and ctx.http_url_valid(cfg.url) == true or false
        local want_active = cfg.active == true and (want_backend == "lua" or url_ok)
        local default_hz = (want_backend == "lua") and 15 or 10
        local want_hz = math.min(20, math.max(5, tonumber(cfg.hz) or default_hz))
        local want_act_id = type(cfg.activation_id) == "string" and #cfg.activation_id > 0 and cfg.activation_id or nil
        if is_mcp and want_backend == "lua" and not rl_policy.lua_engine and rl_policy.lua_error == nil then
            rl_ensure_lua_engine()
        end
        if not want_active then
            if rl_policy.active or rl_policy.task then rl_policy.stop("disabled") end
            rl_policy.backend = want_backend
            rl_policy.hz = want_hz
            if url_ok then rl_policy.url = cfg.url end
            rl_policy.revoked_activation_id = nil
            rl_policy.revoked_reason = nil
            return
        end
        if rl_policy.revoked_activation_id ~= nil then
            if want_act_id == nil or want_act_id == rl_policy.revoked_activation_id then return end
        end
        if want_act_id ~= nil and rl_policy.last_receipt and rl_policy.last_receipt.activation_id == want_act_id then
            return
        end
        local target_url = url_ok and cfg.url or rl_policy.url
        local changed = (not rl_policy.active) or (rl_policy.backend ~= want_backend) or (rl_policy.url ~= target_url)
            or (rl_policy.hz ~= want_hz) or (rl_policy.activation_id ~= want_act_id)
        if changed then
            if rl_policy.active then rl_release_movement(true) end
            if want_backend == "lua" then
                local eng, lerr = rl_ensure_lua_engine()
                if not eng then
                    report_error("ag_lua start failed: " .. tostring(lerr))
                    rl_policy.revoked_activation_id = want_act_id or ("local:" .. tostring((rl_policy.gen or 0) + 1))
                    rl_policy.revoked_reason = "ag_lua_unavailable: " .. tostring(lerr)
                    return
                end
                eng.reset()
            end
            -- Atomic handoff: disarm general combat_rl / ambush defense on the exact same Lua tick.
            if cfg.atomic_handoff == true and ctx.on_atomic_disarm_combat then
                pcall(ctx.on_atomic_disarm_combat)
            end
            rl_policy.gen = (rl_policy.gen or 0) + 1
            rl_policy.active = true
            rl_policy.backend = want_backend
            rl_policy.url = target_url
            rl_policy.hz = want_hz
            rl_policy.activation_id = want_act_id
            rl_policy.world = G.TheWorld
            rl_policy.player = G.ThePlayer
            rl_policy.revoked_activation_id = nil
            rl_policy.revoked_reason = nil
            rl_policy.inflight_count = 0
            rl_policy.req_id = 0
            rl_policy.last_applied = 0
            rl_policy.started_at = now()
            rl_policy.last_ok_at = rl_policy.started_at
            rl_policy.fail_streak = 0
            rl_policy.step = 0
            rl_policy.last_move = 0
            rl_policy.last_verb = 0
            rl_policy.hits_taken = 0
            rl_policy.damage_taken = 0
            rl_policy.last_head_pct = nil
            rl_policy.last_head_prefab = nil
            rl_policy.last_body_pct = nil
            rl_policy.last_body_prefab = nil
            rl_policy.guardian_id = nil
            rl_policy.saw_living_ag = false
            rl_policy.allow_overlap_guard = (cfg.overlap_guard ~= false)
            local player = G.ThePlayer
            local hp0 = player and player:IsValid() and player.replica and player.replica.health
                and player.replica.health.GetCurrent and player.replica.health:GetCurrent() or nil
            rl_policy.health_before = hp0
            rl_policy.last_hp = hp0
            local init_chests = {}
            if player and player:IsValid() and player.Transform and G.TheSim and G.TheSim.FindEntities then
                local px0, _, pz0 = player.Transform:GetWorldPosition()
                for _, ent in ipairs(G.TheSim:FindEntities(px0, 0, pz0, 48) or {}) do
                    if ent and ent:IsValid() and ent.prefab == "minotaurchest" and not ent:HasTag("INLIMBO") then
                        init_chests[tostring(ent.GUID)] = true
                    elseif ent and ent:IsValid() and ent.prefab == "minotaur" and not ent:HasTag("isdead") then
                        rl_policy.guardian_id = tostring(ent.GUID)
                        rl_policy.saw_living_ag = true
                    end
                end
            end
            rl_policy.initial_chest_ids = init_chests
            rl_policy.rtt_samples = {}
            rl_policy.rtt_head = 0
            rl_policy.rtt_count = 0
            rl_policy.rtt_last_ms = nil
            rl_policy.rtt_max_ms = nil
            rl_policy.pursuing = false
            rl_policy.pursuing_id = nil
            rl_policy.pursuing_verb = nil
            rl_policy.pursuing_target = nil
            rl_policy.pursuing_deadline = nil
            rl_policy.pending_refuel = nil
            rl_policy.refuel_completed_req_id = nil
            rl_policy.move_hold_req_id = nil
            rl_policy.pending_toss = nil
            rl_policy.restore_hands = nil
            rl_policy.action_hold_until = 0
            rl_policy.active_clear_cd = 0
            rl_policy.verb_cd = {}
            rl_policy.rpcs = {}
            install_rpc_hook()
            if rl_policy.task then rl_policy.task:Cancel(); rl_policy.task = nil end
            if G.TheGlobalInstance and G.TheGlobalInstance.DoStaticPeriodicTask then
                local frames = G.FRAMES or (1 / 30)
                local tick_period
                if want_hz == 15 then tick_period = 1.85 * frames
                elseif want_hz == 10 then tick_period = 2.85 * frames
                else tick_period = math.max(frames, (1 / want_hz) - 0.005) end
                rl_policy.task = G.TheGlobalInstance:DoStaticPeriodicTask(tick_period, function()
                    local ok_t, err_t = pcall(rl_tick)
                    if not ok_t then
                        local msg = "rl_policy_tick_failed: " .. tostring(err_t)
                        report_error(msg)
                        rl_policy.revoke(msg)
                    end
                end)
            end
        elseif cfg.atomic_handoff == true and ctx.on_atomic_disarm_combat then
            pcall(ctx.on_atomic_disarm_combat)
        end
    end

    return {
        r2 = r2,
        detect_anim = detect_anim,
        install_rpc_hook = install_rpc_hook,
        is_closer_ent = is_closer_ent,
        read_light_radius = read_light_radius,
        lantern_light_radius = lantern_light_radius,
        build_arena_frame = build_arena_frame,
        find_inv_item = rl_find_inv_item,
        find_nearest = rl_find_nearest,
    }
end

DST_MCP_AgHost = M
return M
