-- Passive recorder, loaded only by the development adapter on first use.
local G = GLOBAL
local pcall, pairs, type, tostring, tonumber, math, table, json = G.pcall, G.pairs, G.type, G.tostring, G.tonumber, G.math, G.table, G.json
function DST_MCP_Recorder(demo_rec, combat_rl, session, now, r2, lifecycle, install_rpc_hook, build_arena_frame, report_error, rl_policy, summarize_beard, native_rl)
    local demo_endpoint = "http://127.0.0.1:8766/demo"
    local BEARD_SACKS = {beard_sack_1 = true, beard_sack_2 = true, beard_sack_3 = true}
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
    function demo_rec.add_actor(out, player, ent, px, pz, detect_anim)
        local x, _, z = ent.Transform:GetWorldPosition()
        if (x-px)^2 + (z-pz)^2 > 32*32 or ent:HasTag("player") or ent:HasTag("FX")
            or (G.CanEntitySeeTarget and not G.CanEntitySeeTarget(player, ent)) then return end
        local replica = ent.replica and ent.replica.combat
        local anim, frame = detect_anim(ent, animations)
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
        -- Strictly range-gate CanEntitySeePoint so distant illuminated tiles under fog
        -- are never disclosed beyond direct client sight range (and never override
        -- an authoritative minimap/MapExplorer false beyond direct sight).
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
        local frame
        if demo_rec.schema == "combat" and combat_rl.build_frame then
            if combat_rl.active and combat_rl.last_frame then
                local src = combat_rl.last_frame
                frame = {
                    schema_version = src.schema_version, session = src.session, combat_gen = src.combat_gen,
                    t = G.walltime(), sim_t = r2(now()), seq = demo_rec.seq, lc = lc,
                    world = src.world, goal = src.goal, p = src.p, mobs = src.mobs,
                    hazards = src.hazards, loot = src.loot, rpcs = rpcs,
                }
            else
                frame = combat_rl.build_frame(lc, rpcs, demo_rec.seq)
            end
        else
            frame = build_arena_frame(lc, rpcs, demo_rec.seq)
        end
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
            frame.control = (native_rl and native_rl.active and "native_rl")
                or (combat_rl.active and "combat")
                or (rl_policy.active and "guardian")
                or demo_rec.source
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
