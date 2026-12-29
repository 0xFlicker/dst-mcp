-- Passive recorder, loaded only by the development adapter on first use.
local G = GLOBAL
local pcall, pairs, type, tostring, tonumber, math, table, json = G.pcall, G.pairs, G.type, G.tostring, G.tonumber, G.math, G.table, G.json
function DST_MCP_Recorder(demo_rec, combat_rl, session, now, r2, lifecycle, install_rpc_hook, build_arena_frame, report_error, rl_policy, summarize_beard)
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
    local animations = {"atk_pre", "atk", "atk_skid", "atk_collide", "atk_pst", "attack", "hit", "run_loop", "walk_loop", "idle_loop", "idle"}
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
        local beard_data = read_beard_summary(G.ThePlayer)
        if beard_data ~= nil then
            frame.beard = beard_data
            if type(frame.p) == "table" and frame.p.beard == nil then
                frame.p.beard = beard_data
            end
        end
        local expedition = demo_rec.schema == "expedition"
        if expedition then
            frame.schema = "expedition"
            frame.control = combat_rl.active and "combat" or rl_policy.active and "guardian" or demo_rec.source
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
