-- Non-combat client infrastructure extracted from legacy combat.lua:
-- session/autonomy ownership, manual takeover revocation, UI pause/resume,
-- disconnect/world-change/death disarm, observation.local_control snapshot,
-- and cave-in falling-debris sidestep (floor_escape).
-- 100% DST Client Mod Sandbox Legal (all stdlib bound from GLOBAL).
local G = GLOBAL
local math, table, pairs, ipairs = G.math, G.table, G.pairs, G.ipairs
local pcall, tostring = G.pcall, G.tostring

local function distance(x, z, xx, zz)
    return math.sqrt((x - xx)^2 + (z - zz)^2)
end

local function record_event(ctrl, api, kind, values)
    ctrl.trace_seq = (ctrl.trace_seq or 0) + 1
    local row = values or {}
    row.seq, row.at, row.event = ctrl.trace_seq, api.now(), kind
    ctrl.trace = ctrl.trace or {}
    ctrl.trace[#ctrl.trace + 1] = row
    if #ctrl.trace > 96 then table.remove(ctrl.trace, 1) end
end

local function evade_falling_debris(ctrl, api, px, pz, t)
    if not api.falling_hazards then return false end
    if not ctrl.floor_sample or t >= ctrl.floor_sample.until_time then
        ctrl.floor_sample = {hazards = api.falling_hazards(px, pz), until_time = t + 0.1}
    end
    local escape, exposed, pending = ctrl.floor_escape, false, false
    local hazards = ctrl.floor_sample.hazards
    for _, hazard in ipairs(hazards) do
        if distance(px, pz, hazard.x, hazard.z) < hazard.radius + 0.45 then
            if not escape then
                escape = {started = t, next_try = t, warnings = {}}
                ctrl.floor_escape = escape
                api.stop()
                record_event(ctrl, api, "debris_warning", {prefab = hazard.prefab, x = hazard.x, z = hazard.z})
            end
            escape.warnings[hazard.id] = true
            exposed = true
        end
        if escape and escape.warnings[hazard.id] then pending = true end
    end
    if not escape then return false end
    if not pending or (not exposed and ctrl.encounter and ctrl.encounter.prefab == "minotaur") then
        ctrl.floor_escape = nil
        if not pending then api.stop() end
        local elapsed = t - escape.started
        if ctrl.encounter and ctrl.encounter.deadline then
            ctrl.encounter.deadline = ctrl.encounter.deadline + elapsed
            ctrl.encounter.dodge_x, ctrl.encounter.dodge_z = nil, nil
        end
        if api.extend then api.extend(elapsed) end
        record_event(ctrl, api, "debris_clear")
        return false
    end
    if not exposed or t < escape.next_try then return true end
    escape.next_try = t + 0.35
    local lights = api.lights and api.lights() or {}
    local best = nil
    local mino_ax = ctrl.encounter and ctrl.encounter.prefab == "minotaur" and ctrl.encounter.arena_x or nil
    local mino_az = mino_ax and ctrl.encounter.arena_z or nil
    for turn = 0, 11 do
        local angle = turn * math.pi / 6
        local x, z = px + 5 * math.cos(angle), pz + 5 * math.sin(angle)
        local clearance = math.huge
        for _, hazard in ipairs(hazards) do
            clearance = math.min(clearance, distance(x, z, hazard.x, hazard.z) - hazard.radius)
        end
        local arena_ok = not mino_ax or distance(x, z, mino_ax, mino_az) <= 19.5
        local score = clearance - (mino_ax and distance(x, z, mino_ax, mino_az) * 0.25 or 0)
        if arena_ok and clearance >= 0.75 and (not best or score > best.score)
            and (not api.ground or api.ground(px, pz, x, z, lights, true)) then
            best = {x = x, z = z, clearance = clearance, score = score}
        end
    end
    if best then
        local ok = api.move and pcall(api.move, best.x, best.z, true)
        if ok then record_event(ctrl, api, "debris_dodge", {x = best.x, z = best.z}) end
    elseif api.light then
        pcall(api.light)
    end
    return true
end

local function update_non_combat(ctrl, api, opts)
    if not ctrl.owner_id and not ctrl.armed and not ctrl.encounter and not (api.rl_active and api.rl_active() == true) then return false end
    if api.lifecycle() ~= "in_game" then
        ctrl:cancel("Player left the active world", "failed")
        return true
    end
    local player, t = G.ThePlayer, api.now()
    if not player or not player:IsValid() or not player.Transform then
        ctrl:cancel("Player left the active world", "failed")
        return true
    end
    if ctrl.player and ctrl.player ~= player or ctrl.world and ctrl.world ~= G.TheWorld then
        ctrl:cancel("Player or world changed", "failed")
        return true
    end
    ctrl.player, ctrl.world = player, G.TheWorld
    ctrl.armed = ctrl.armed or (ctrl.owner_id ~= nil and ctrl.keep_defense == true and not ctrl.orphaned)
    local ui = api.paused and api.paused() or false
    if ui then
        if not ctrl.paused then
            ctrl.paused_at = t
            ctrl.paused = true
            api.stop()
            record_event(ctrl, api, "ui_paused")
        end
        return true
    elseif ctrl.paused then
        local elapsed = t - (ctrl.paused_at or t)
        ctrl.paused = false
        ctrl.paused_at = nil
        if ctrl.encounter and ctrl.encounter.deadline then
            ctrl.encounter.deadline = ctrl.encounter.deadline + elapsed
        end
        if api.extend then api.extend(elapsed) end
        record_event(ctrl, api, "ui_resumed")
    end
    local health = player.replica and player.replica.health
    if health and health.GetCurrent and health:GetCurrent() <= 0 then
        ctrl:cancel("Player has no health", "failed")
        return true
    end
    local skip_debris = (opts and opts.skip_debris == true)
        or (ctrl.encounter and ctrl.encounter.prefab == "minotaur")
    if not skip_debris then
        local px, _, pz = player.Transform:GetWorldPosition()
        if evade_falling_debris(ctrl, api, px, pz, t) then return true end
    end
    return false
end

local function create_control(api)
    local self = {
        owner_id = nil,
        armed = false,
        bridge_id = nil,
        revoked_owner_id = nil,
        revoked_status = nil,
        revoked_reason = nil,
        orphaned = false,
        encounter = nil,
        floor_escape = nil,
        floor_sample = nil,
        policy = nil,
        route = nil,
        keep_defense = false,
        release_requested = nil,
        player = nil,
        world = nil,
        trace = {},
        trace_seq = 0,
        paused = false,
        paused_at = nil,
    }

    function self:routine(prefab)
        if prefab == "butterfly" then return "butterfly" end
        return "generic"
    end

    function self:allows(owner)
        return owner ~= nil and owner == self.owner_id and owner ~= self.revoked_owner_id and not self.orphaned
    end

    function self:cancel(reason, status, revoke)
        local e = self.encounter
        if revoke ~= false then
            self.revoked_owner_id = self.owner_id or self.revoked_owner_id
            self.revoked_status, self.revoked_reason = status or "cancelled", reason
        end
        self.owner_id, self.encounter, self.orphaned, self.paused, self.paused_at = nil, nil, false, false, nil
        self.armed, self.floor_escape, self.floor_sample, self.policy, self.route = false, nil, nil, nil, nil
        self.keep_defense, self.release_requested = false, nil
        self.player, self.world = nil, nil
        api.stop()
        if api.cancel then api.cancel(reason, status or "cancelled", e) end
        record_event(self, api, "revoked", {reason = reason})
        if api.sync then api.sync() end
    end

    function self:control(control)
        if not control or not control.bridge_id then return end
        local null_val = G.json and G.json.null or nil
        local owner = (control.owner_id ~= null_val) and control.owner_id or nil
        local active_enc = self.encounter ~= nil or (api.rl_active and api.rl_active() == true)
        if self.bridge_id and self.bridge_id ~= control.bridge_id then
            self.armed = false
            if active_enc then
                self.orphaned, self.release_requested = true, true
                record_event(self, api, "bridge_changed", {orphaned = true})
            elseif self.owner_id then
                self:cancel("Bridge restarted; old objective released")
            end
        end
        self.bridge_id = control.bridge_id
        if self.orphaned then
            if active_enc then return end
            self.orphaned, self.owner_id, self.release_requested = false, nil, nil
            self.policy, self.route, self.keep_defense = nil, nil, false
            self.paused, self.paused_at = false, nil
        end
        if control.intent == "run" and owner and owner ~= self.revoked_owner_id then
            if self.owner_id and self.owner_id ~= owner and active_enc then return end
            self.owner_id, self.release_requested = owner, nil
            self.policy = control.mob_policy or {}
            self.keep_defense = control.keep_defense == true
        elseif control.intent == "disengage" then
            self.release_requested = true
            if self.encounter then
                self.encounter.disengaging = true
            elseif not (api.rl_active and api.rl_active() == true) then
                self:cancel("Owner requested disengagement")
            end
        elseif control.intent == "release" then
            if active_enc then
                if self.owner_id then self.release_requested = true end
            else
                self.owner_id, self.policy, self.route = nil, nil, nil
                self.keep_defense = false
                if not self.armed then self.paused, self.paused_at = false, nil end
            end
        end
        if api.sync then api.sync() end
    end

    function self:snapshot()
        local e, route = self.encounter, self.route
        return {
            passage = {
                maneuver = e and e.phase or route and route.maneuver or "idle",
                waypoint = route and route.waypoint,
                limiting = e and e.prefab or route and route.limiter,
                defense_owns_movement = e ~= nil or self.floor_escape ~= nil or self.paused == true
                    or (route ~= nil and (route.leg ~= nil or route.maneuver == "blocked")),
                changed_at = route and route.changed_at,
            },
            owner_id = self.owner_id,
            armed = self.armed,
            revoked_owner_id = self.revoked_owner_id,
            revoked_status = self.revoked_status,
            revoked_reason = self.revoked_reason,
            orphaned = self.orphaned,
            paused = self.paused,
            encounter = nil,
            avoiding_falling_debris = self.floor_escape ~= nil,
            suspended_command_id = nil,
            trace = self.trace,
        }
    end

    function self:update(opts)
        return update_non_combat(self, api, opts)
    end

    return self
end

local WEB_HAZARD_R = {
    dropperweb = 5.5,
    spiderden = 5.5,
    spiderden_2 = 9.0,
    spiderden_3 = 9.0,
    spiderhole = 5.5,
}

local function seg_point_dist2(ax, az, bx, bz, cx, cz)
    local vx, vz = bx - ax, bz - az
    local len2 = vx * vx + vz * vz
    local t = 0
    if len2 > 1e-6 then
        t = ((cx - ax) * vx + (cz - az) * vz) / len2
        if t < 0 then t = 0 elseif t > 1 then t = 1 end
    end
    local px, pz = ax + vx * t, az + vz * t
    return (cx - px) * (cx - px) + (cz - pz) * (cz - pz)
end

local function segment_hits_web(hazards, ax, az, bx, bz)
    if G.type(hazards) ~= "table" then return false end
    for _, wh in ipairs(hazards) do
        local wr = wh and WEB_HAZARD_R[wh.prefab]
        if wr then
            local pad = wr + 1.0
            if seg_point_dist2(ax, az, bx, bz, wh.x or 0, wh.z or 0) <= pad * pad then
                return true
            end
        end
    end
    return false
end

local function near_web_hazard(hazards, x, z, radius)
    if G.type(hazards) ~= "table" then return false end
    local r2 = radius * radius
    for _, wh in ipairs(hazards) do
        if wh and WEB_HAZARD_R[wh.prefab] then
            local dx, dz = (wh.x or 0) - x, (wh.z or 0) - z
            if dx * dx + dz * dz <= r2 then return true end
        end
    end
    return false
end

local function should_block_web_chase(hazards, px, pz, tx, tz, on_web_now)
    if on_web_now == true or G.type(hazards) ~= "table" then return false end
    for _, wh in ipairs(hazards) do
        if wh and wh.prefab == "dropperweb" then
            local pad = (WEB_HAZARD_R.dropperweb or 5.5) + 1.0
            if seg_point_dist2(px, pz, tx, tz, wh.x or 0, wh.z or 0) <= pad * pad then
                return true
            end
        end
    end
    return false
end

local function steer_around_dropperweb(hazards, px, pz, dx, dz, on_web_now)
    if on_web_now == true or G.type(hazards) ~= "table" then return dx, dz, false end
    local mag = math.sqrt(dx * dx + dz * dz)
    if mag < 1e-6 then return dx, dz, false end
    local ux, uz = dx / mag, dz / mag
    local guard_r = (WEB_HAZARD_R.dropperweb or 5.5) + 0.8
    local step_d = 2.4
    local best_w, best_d2 = nil, math.huge
    for _, wh in ipairs(hazards) do
        if wh and wh.prefab == "dropperweb" then
            local wx, wz = wh.x or 0, wh.z or 0
            local cur_dx, cur_dz = wx - px, wz - pz
            local cur_d2 = cur_dx * cur_dx + cur_dz * cur_dz
            local nx, nz = px + ux * step_d, pz + uz * step_d
            local next_d2 = (wx - nx) * (wx - nx) + (wz - nz) * (wz - nz)
            -- Only deflect if moving closer to the web and entering/inside its trigger margin.
            if next_d2 < cur_d2 - 1e-4 and next_d2 <= guard_r * guard_r and cur_d2 < best_d2 then
                best_w, best_d2 = wh, cur_d2
            end
        end
    end
    if not best_w then return dx, dz, false end
    local ax, az = px - (best_w.x or 0), pz - (best_w.z or 0)
    local alen = math.sqrt(ax * ax + az * az)
    if alen < 1e-4 then return dx, dz, false end
    ax, az = ax / alen, az / alen
    -- Choose the tangent side aligned with intended direction and blend slightly outward.
    local t1x, t1z = -az, ax
    local t2x, t2z = az, -ax
    local tx, tz = t1x, t1z
    if (t2x * ux + t2z * uz) > (t1x * ux + t1z * uz) then tx, tz = t2x, t2z end
    local sx, sz = tx * 0.85 + ax * 0.55, tz * 0.85 + az * 0.55
    local slen = math.sqrt(sx * sx + sz * sz)
    if slen < 1e-4 then return ax, az, true end
    return sx / slen, sz / slen, true
end

local MIDFIGHT_DANGER_PREFABS = {
    merm = true, tallbird = true, beefalo = true, pigguard = true, werepig = true,
    knight = true, bishop = true, rook = true, knight_nightmare = true,
    bishop_nightmare = true, rook_nightmare = true, spider_warrior = true,
    spider_dropper = true, spider_spitter = true, slurper = true, worm = true,
    hound = true, firehound = true, icehound = true,
}
local MIDFIGHT_TENTACLE_PREFABS = {
    tentacle = true, tentacle_pillar_arm = true,
    bigshadowtentacle = true, shadowtentacle = true,
}
local MIDFIGHT_SHADOW_PREFABS = {
    crawlinghorror = true, terrorbeak = true,
}
local SHADOW_CREATURE_PREFABS = {
    crawlinghorror = true, terrorbeak = true,
    crawlingnightmare = true, nightmarebeak = true, ruinsnightmare = true,
}

local function point_has_active_light(hazards, x, z)
    if G.type(hazards) ~= "table" then return false end
    for _, h in ipairs(hazards) do
        if h and h.is_light_source == true and h.is_active_or_landed ~= false then
            local r = h.r or 0
            if r > 0.5 then
                local safe_r = math.max(1.0, r - 0.5)
                local dx = (h.x or 0) - x
                local dz = (h.z or 0) - z
                if (dx * dx + dz * dz) <= safe_r * safe_r then
                    return true
                end
            end
        end
    end
    return false
end

local function eval_shadow_retarget(frame, mode, verb, slot_guids)
    if verb ~= 0 or mode == "evade_and_escape" then return nil end
    if G.type(frame) ~= "table" or G.type(frame.p) ~= "table" then return nil end
    local p = frame.p
    local px, pz = p.x or 0, p.z or 0
    local mobs = frame.mobs or {}
    local hazards = frame.hazards
    local w = frame.world
    local dark_shard = (G.type(w) == "table") and (w.shard == "caves" or (w.phase == "night" and not w.full_moon))
    local has_mobile_light = (p.hands == "lantern" and (p.hands_pct == nil or p.hands_pct > 0.01))
        or (p.hands == "torch" and (p.hands_pct == nil or p.hands_pct > 0.01))
        or (p.head == "molehat" and (p.head_pct == nil or p.head_pct > 0.01))
        or (p.body == "yellowamulet" and (p.body_pct == nil or p.body_pct > 0.01))
        or ((p.glow_rem or 0) > 5.0)
    local on_web = p.on_web == true

    local best_m, best_d, best_idx = nil, math.huge, nil
    for idx, m in ipairs(mobs) do
        if m and not m.dead and not m.sleeping then
            local pr = m.prefab
            local is_shadow = SHADOW_CREATURE_PREFABS[pr] == true
            local is_active = (m.hostile == true or m.targeting == true or m.atk == true)
            if is_active and not (pr == "monkey" and m.nightmare ~= true) then
                local mx, mz = m.x or px, m.z or pz
                local d = math.sqrt((mx - px) * (mx - px) + (mz - pz) * (mz - pz))
                local is_attacking = (m.atk == true or m.anim == "atk_pre" or m.anim == "atk")
                if not is_shadow then
                    -- Never tunnel-vision a distant shadow if another active mob is close or swinging.
                    if d <= 7.0 or (is_attacking and d <= 9.0) then return nil end
                else
                    -- Yield immediately once ANY hostile shadow winds up (atk_pre/atk) so the neural
                    -- policy dodges the swing and counter-strikes cleanly; before windup (including
                    -- right after a nearby teleport/appear), attack straight through for the free hit!
                    if is_attacking then return nil end
                    if m.can_hit == true and m.can_see == true and not m.noattack and not m.invisible
                        and d <= 22.0 and d < best_d
                        and not should_block_web_chase(hazards, px, pz, mx, mz, on_web) then
                        local light_ok = (not dark_shard) or has_mobile_light
                        if not light_ok then
                            local melee_stop = 2.2
                            if d <= melee_stop then
                                light_ok = p.in_light == true or point_has_active_light(hazards, px, pz)
                            else
                                local step = d - melee_stop
                                local ax = px + (mx - px) * (step / d)
                                local az = pz + (mz - pz) * (step / d)
                                local midx = (px + ax) * 0.5
                                local midz = (pz + az) * 0.5
                                light_ok = point_has_active_light(hazards, ax, az)
                                    and point_has_active_light(hazards, midx, midz)
                            end
                        end
                        if light_ok then
                            best_m, best_d, best_idx = m, d, idx
                        end
                    end
                end
            end
        end
    end

    if not best_m then return nil end
    local tid = G.tostring(best_m.id)
    local slot_idx = nil
    if G.type(slot_guids) == "table" then
        for i = 1, 16 do
            if slot_guids[i] ~= nil and G.tostring(slot_guids[i]) == tid then
                slot_idx = i
                break
            end
        end
    end
    slot_idx = slot_idx or math.min(16, best_idx or 1)
    return 19 + slot_idx, tid
end

local function eval_midfight_flee(frame)
    if G.type(frame) ~= "table" or G.type(frame.p) ~= "table" then return false end
    local p = frame.p
    local px, pz = p.x or 0, p.z or 0
    local hp = p.hp
    local has_armor = ((p.head_absorb or 0) > 0 and (p.head_dur_pct or 0) > 0.01)
        or ((p.body_absorb or 0) > 0 and (p.body_dur_pct or 0) > 0.01)
    local near_tentacle, danger_hostile, targeting_rook = false, false, false
    local targeting_non_bat, targeting_non_shadow, targeting_shadows, total_targeting, nearby_bats = 0, 0, 0, 0, 0
    local targeting_nightmare_monkeys, targeting_slurpers = 0, 0
    local tx_sum, tz_sum, t_n = 0, 0, 0
    for _, m in ipairs(frame.mobs or {}) do
        if m and not m.dead and not m.sleeping then
            local pr = m.prefab
            local mx, mz = m.x or 0, m.z or 0
            local d2 = (mx - px) * (mx - px) + (mz - pz) * (mz - pz)
            if MIDFIGHT_TENTACLE_PREFABS[pr] and d2 <= 72.25 then
                near_tentacle = true
                tx_sum, tz_sum, t_n = tx_sum + mx, tz_sum + mz, t_n + 1
            elseif m.targeting == true and d2 <= 144.0 and not (pr == "monkey" and m.nightmare ~= true) then
                total_targeting = total_targeting + 1
                tx_sum, tz_sum, t_n = tx_sum + mx, tz_sum + mz, t_n + 1
                if MIDFIGHT_DANGER_PREFABS[pr] then danger_hostile = true end
                if pr == "bat" then
                    nearby_bats = nearby_bats + 1
                else
                    targeting_non_bat = targeting_non_bat + 1
                    if MIDFIGHT_SHADOW_PREFABS[pr] then
                        targeting_shadows = targeting_shadows + 1
                    else
                        targeting_non_shadow = targeting_non_shadow + 1
                    end
                end
                if pr == "slurper" then targeting_slurpers = targeting_slurpers + 1 end
                if pr == "monkey" and m.nightmare == true then
                    targeting_nightmare_monkeys = targeting_nightmare_monkeys + 1
                end
                if pr == "rook" or pr == "rook_nightmare" then targeting_rook = true end
            elseif pr == "bat" and d2 <= 100.0 then
                -- Bats flicker GetTarget() off between dive-attacks while swarming within 10u.
                nearby_bats = nearby_bats + 1
                tx_sum, tz_sum, t_n = tx_sum + mx, tz_sum + mz, t_n + 1
            end
        end
    end
    for _, h in ipairs(frame.hazards or {}) do
        if h and MIDFIGHT_TENTACLE_PREFABS[h.prefab] then
            local hx, hz = h.x or 0, h.z or 0
            local d2 = (hx - px) * (hx - px) + (hz - pz) * (hz - pz)
            if d2 <= 72.25 then
                near_tentacle = true
                tx_sum, tz_sum, t_n = tx_sum + hx, tz_sum + hz, t_n + 1
            end
        end
    end
    if t_n == 0 then return false end
    -- Sanity shadows (crawlinghorror/terrorbeak) never drop aggro when fleeing while insane;
    -- running away drags Wilson off his dropped light and traps him in an infinite flee loop.
    -- While armored against 1-3 pure sanity shadows (at least 1 shadow, zero bats/tentacles/other threats),
    -- fight under light with mid-fight quick-heals to kill them and restore sanity.
    if (not near_tentacle) and has_armor and targeting_shadows >= 1 and targeting_non_shadow == 0 and nearby_bats == 0 and total_targeting <= 3 then
        return false
    end
    local should_flee = near_tentacle
        or ((not has_armor) and (danger_hostile or targeting_non_bat >= 2))
        or (targeting_slurpers >= 2)
        or (targeting_nightmare_monkeys >= 2)
        or (targeting_rook and targeting_non_bat >= 2)
        or (targeting_non_bat >= 4)
        or (nearby_bats >= 6)
        or (hp ~= nil and hp <= 55 and nearby_bats >= 4)
        or (hp ~= nil and hp <= 55 and targeting_non_bat >= 2 and total_targeting >= 4)
        or (hp ~= nil and hp <= 45 and (targeting_non_bat >= 2 or (targeting_non_bat >= 1 and (total_targeting >= 3 or nearby_bats >= 3))))
        or (hp ~= nil and hp <= 30 and (total_targeting >= 2 or nearby_bats >= 2))
    if not should_flee then return false end
    local w = frame.world
    local dark_shard = (G.type(w) == "table") and (w.shard == "caves" or (w.phase == "night" and not w.full_moon))
    if dark_shard and G.type(p.inv) == "table" then
        local inv = p.inv
        local has_portable_light = (p.hands == "lantern" or p.hands == "torch"
            or p.head == "molehat" or p.body == "yellowamulet"
            or (p.glow_rem or 0) > 5.0
            or (inv.has_lantern == true and (inv.lantern_pct == nil or inv.lantern_pct > 0))
            or (inv.torch_cnt or 0) > 0
            or inv.can_craft_torch == true)
        if not has_portable_light then return false end
    end
    return true, tx_sum, tz_sum, t_n
end

local EMERGENCY_PANFLUTE_PREFABS = {
    slurper = true, bishop = true, bishop_nightmare = true,
    rook = true, rook_nightmare = true, knight = true, knight_nightmare = true,
    spider_dropper = true, spider_warrior = true, spider_spitter = true,
    worm = true, bunnyman = true, pigguard = true, werepig = true,
    merm = true, tallbird = true, beefalo = true,
    hound = true, firehound = true, icehound = true,
}

local PANFLUTE_IMMUNE_PREFABS = {
    crawlinghorror = true, terrorbeak = true,
    crawlingnightmare = true, nightmarebeak = true, ruinsnightmare = true,
    shadowtentacle = true, bigshadowtentacle = true,
    tentacle = true, tentacle_pillar_arm = true, tentacle_pillar = true,
}

local function has_sleepable_panflute_target(frame, max_dist)
    if G.type(frame) ~= "table" or G.type(frame.p) ~= "table" then return false end
    local px, pz = frame.p.x or 0, frame.p.z or 0
    local r2 = (max_dist or 14.5) * (max_dist or 14.5)
    local bat_cnt = 0
    for _, m in ipairs(frame.mobs or {}) do
        if m and not m.dead and not m.sleeping and not m.noattack then
            local pr = m.prefab
            if pr and not PANFLUTE_IMMUNE_PREFABS[pr] and not (pr == "monkey" and m.nightmare ~= true) then
                local mx, mz = m.x or 0, m.z or 0
                local d2 = (mx - px) * (mx - px) + (mz - pz) * (mz - pz)
                if d2 <= r2 then
                    if pr == "bat" then
                        bat_cnt = bat_cnt + 1
                        if bat_cnt >= 4 then return true end
                    else
                        return true
                    end
                end
            end
        end
    end
    return false
end

local function eval_dark_escape_light(frame, mode, allow_craft, dark_dur)
    if G.type(frame) ~= "table" or G.type(frame.p) ~= "table" or G.type(frame.world) ~= "table" then return nil end
    local w = frame.world
    local dark_shard = (w.shard == "caves") or (w.phase == "night" and not w.full_moon)
    if not dark_shard then return nil end
    local p = frame.p
    local inv = G.type(p.inv) == "table" and p.inv or {}
    local has_usable_lantern = inv.has_lantern == true and (inv.lantern_pct == nil or inv.lantern_pct > 0.01)
    -- Proactively craft a backup torch while the last burning torch still has <= 3% fuel (~2-4s)
    -- so Wilson finishes crafting in torchlight and swaps on the run with zero Charlie darkness.
    local no_usable_spare = (inv.usable_torch_cnt ~= nil and inv.usable_torch_cnt == 0)
        or (inv.usable_torch_cnt == nil and (inv.torch_cnt or 0) <= 1)
    if p.hands == "torch" and p.hands_pct ~= nil and p.hands_pct <= 0.03
        and not has_usable_lantern
        and no_usable_spare
        and allow_craft ~= false and inv.can_craft_torch == true then
        return 17
    end
    local held_light = ((p.hands == "lantern" or p.hands == "torch") and (p.hands_pct == nil or p.hands_pct > 0.01))
        or p.head == "molehat" or p.body == "yellowamulet" or (p.glow_rem or 0) > 5.0
    if held_light then return nil end
    local in_darkness = (p.in_light == false)
    local dim_flee = (mode == "evade_and_escape") and (in_darkness or (p.light_val ~= nil and p.light_val <= 0.25))
    -- In fight modes (defend_only / clear_hostiles / engage_target), require >= 2.2s continuous darkness
    -- before overriding weapon hands with a torch so we never ping-pong hambat<->torch every 130ms.
    local sustained_dark = in_darkness and (dark_dur == nil or dark_dur >= 2.2)
    if mode == "evade_and_escape" or sustained_dark then
        if has_usable_lantern then return 6 end
        if (inv.torch_cnt or 0) > 0 then return 7 end
        if allow_craft ~= false and inv.can_craft_torch == true and (sustained_dark or dim_flee) then return 17 end
    end
    return nil
end

local function can_toss_torch(frame, mode)
    if mode == "evade_and_escape" then return false end
    if G.type(frame) ~= "table" or G.type(frame.p) ~= "table" then return true end
    local inv = G.type(frame.p.inv) == "table" and frame.p.inv or nil
    if not inv then return true end
    local has_usable_lantern = inv.has_lantern == true and (inv.lantern_pct == nil or inv.lantern_pct > 0.01)
    local usable_torches = inv.usable_torch_cnt
    if usable_torches == nil then usable_torches = inv.torch_cnt or 0 end
    local has_spare_torch = usable_torches >= 2
    local can_craft = inv.can_craft_torch == true
    -- Never throw away Wilson's only remaining usable portable light source (dying <15% stubs do not count).
    if not has_usable_lantern and not has_spare_torch and not can_craft then
        return false
    end
    return true
end

local function pick_passable_flee_bearing(px, pz, away_x, away_z, passable_fn, web_fn, web_pts, mobs, prev_dx, prev_dz)
    if G.type(passable_fn) ~= "function" then
        return away_x, away_z, true
    end
    local best_score = -1e9
    local best_dx, best_dz = away_x, away_z
    local has_prev = G.type(prev_dx) == "number" and G.type(prev_dz) == "number" and (prev_dx * prev_dx + prev_dz * prev_dz) > 0.25
    for k = 0, 15 do
        local ang = k * (math.pi / 8.0)
        local rdx, rdz = math.cos(ang), math.sin(ang)
        local depth = 0
        local web_hit = false
        for _, probe in ipairs({ 3, 6, 10, 14, 18, 22 }) do
            local cx, cz = px + rdx * probe, pz + rdz * probe
            if passable_fn(cx, cz) then
                depth = probe
                if not web_hit and G.type(web_fn) == "function" and web_fn(cx, cz) then
                    web_hit = true
                end
                if not web_hit and G.type(web_pts) == "table" then
                    for _, wp in ipairs(web_pts) do
                        if ((cx - wp[1])^2 + (cz - wp[2])^2) <= 42.25 then web_hit = true; break end
                    end
                end
            else
                break
            end
        end
        local mob_pen = 0
        if G.type(mobs) == "table" then
            for _, m in ipairs(mobs) do
                if m and not m.dead and not m.sleeping and (m.targeting == true or m.hostile == true)
                    and not (m.prefab == "monkey" and m.nightmare ~= true) then
                    local mdx, mdz = (m.x or px) - px, (m.z or pz) - pz
                    local md = math.sqrt(mdx * mdx + mdz * mdz)
                    if md > 0.1 and md <= 14.0 then
                        local mdot = (mdx / md) * rdx + (mdz / md) * rdz
                        if mdot > 0.45 then
                            mob_pen = mob_pen + (mdot - 0.45) * (1.0 - md / 15.0) * 5.0
                        end
                    end
                end
            end
        end
        local dot = rdx * away_x + rdz * away_z
        local cliff_pen = (depth < 6 and 12.0) or (depth < 10 and 6.0) or (depth < 14 and 2.0) or 0.0
        local cont = (has_prev and depth >= 12 and mob_pen < 1.5) and (0.8 * (rdx * prev_dx + rdz * prev_dz)) or 0.0
        local score = dot * 2.0 + (depth / 22.0) * 3.5 + cont - cliff_pen - (web_hit and 6.0 or 0.0) - mob_pen
        if score > best_score then
            best_score = score
            best_dx, best_dz = rdx, rdz
        end
    end
    return best_dx, best_dz, true
end

local function can_safe_quick_heal(frame, hp_now)
    if G.type(frame) ~= "table" or G.type(frame.p) ~= "table" then return false end
    local hp = hp_now or frame.p.hp
    if hp == nil or hp <= 0 or hp > 55 then return false end
    local px, pz = frame.p.x or 0, frame.p.z or 0
    for _, m in ipairs(frame.mobs or {}) do
        if m and not m.dead and not m.sleeping and (m.targeting == true or m.hostile == true)
            and not (m.prefab == "monkey" and m.nightmare ~= true) then
            local mx, mz = m.x or px, m.z or pz
            local d2 = (mx - px) * (mx - px) + (mz - pz) * (mz - pz)
            local attacking = (m.anim == "atk" or m.anim == "atk_pre" or m.attacking == true)
            local danger_r = attacking and 6.5 or 5.2
            if d2 <= danger_r * danger_r then
                return false
            end
        end
    end
    return true
end

local function eval_emergency_panflute(frame, hp_now)
    if G.type(frame) ~= "table" or G.type(frame.p) ~= "table" then return false end
    local px, pz = frame.p.x or 0, frame.p.z or 0
    local hp = hp_now or frame.p.hp
    local sleepable_close = 0
    for _, m in ipairs(frame.mobs or {}) do
        if m and not m.dead and not m.sleeping and m.targeting == true then
            local pr = m.prefab
            local is_sleepable = EMERGENCY_PANFLUTE_PREFABS[pr] or (pr == "monkey" and m.nightmare == true)
            if is_sleepable then
                local mx, mz = m.x or 0, m.z or 0
                local d2 = (mx - px) * (mx - px) + (mz - pz) * (mz - pz)
                if d2 <= 121.0 then
                    sleepable_close = sleepable_close + 1
                end
            end
        end
    end
    if sleepable_close >= 4 then return true end
    if hp ~= nil and hp > 0 and hp <= 65 and sleepable_close >= 3 then return true end
    if hp ~= nil and hp > 0 and hp <= 45 and sleepable_close >= 2 then return true end
    return false
end

local function hold_recovery(combat_rl, frame, px, pz, t, mode, cleared)
    local type = G.type
    -- combat_v2: hold handoff while reachable urgent/wanted loot or dropped gear remains.
    -- Non-restartable 6.0s loot_hold_since latch: never resets on range/mob flicker;
    -- only refreshes on an actual new kill or confirmed loot pickup (hard capped at 15.0s total).
    local kills_n = #(combat_rl.kills_observed or {})
    local loot_n = #(combat_rl.loot_collected or {})
    if combat_rl.loot_hold_since ~= nil then
        if kills_n > (combat_rl.loot_hold_kills_n or 0) or loot_n > (combat_rl.loot_hold_loot_n or 0) then
            combat_rl.loot_hold_kills_n = kills_n
            combat_rl.loot_hold_loot_n = loot_n
            if not combat_rl.loot_hold_first_at or (t - combat_rl.loot_hold_first_at) < 15.0 then
                combat_rl.loot_hold_since = nil
            end
        end
    end
    if cleared and mode ~= "evade_and_escape" then
        local recovery_id
        local has_pending_loot = false
        local free_s = (frame.p and frame.p.inv and frame.p.inv.free_slots) or 0
        local hp_cur = frame.p and frame.p.hp
        local critical_hp = (hp_cur ~= nil and hp_cur <= 25)
        local lmode = combat_rl.loot_mode or "urgent_only"
        if type(frame.loot) == "table" and #frame.loot > 0 then
            for _, it in ipairs(frame.loot) do
                local high_prio = (it.dropped_gear == true)
                    or (not critical_hp and lmode ~= "none" and it.urgent == true)
                    or (not critical_hp and (lmode == "wanted" or lmode == "all_drops") and it.wanted == true)
                if high_prio and it.can_see == true and not it.in_fire_danger
                    and not segment_hits_web(frame.hazards, px, pz, it.x or px, it.z or pz) then
                    local ld2 = ((it.x or 0) - px)^2 + ((it.z or 0) - pz)^2
                    if it.can_pickup_now == true or (ld2 <= 144.0 and free_s > 0) then
                        has_pending_loot = true; break
                    end
                end
            end
        end
        -- rev 15 (#613/#649): hold handoff post-clear while Wilson's recoverable dropped lantern stays on the ground,
        -- UNLESS the direct recovery line crosses a visible web hazard (or critical HP near a web) — let survival
        -- route around webs and heal safely instead of walking straight onto dropperwebs.
        local carrying_lantern = (frame.p and frame.p.inv and frame.p.inv.has_lantern == true) or false
        local wanted_lantern_id = combat_rl.dropped_lantern_id or ((not carrying_lantern) and combat_rl.ground_lantern_id or nil)
        if not has_pending_loot and free_s > 0 and wanted_lantern_id ~= nil and type(frame.hazards) == "table" then
            local gl_h = nil
            for _, h in ipairs(frame.hazards) do
                if h.prefab == "lantern" and h.id == wanted_lantern_id then
                    gl_h = h; break
                end
            end
            if gl_h and gl_h.can_see == true then
                local gx, gz = gl_h.x or 0, gl_h.z or 0
                local ld2 = (gx - px)^2 + (gz - pz)^2
                -- Simulator recovery radius differs from the ordinary loot radius.
                if ld2 <= 24 * 24 then
                    local gl_in_fire = false
                    for _, fh in ipairs(frame.hazards) do
                        if fh.prefab == "houndfire" or fh.prefab == "fire" then
                            if (((fh.x or 0) - gx)^2 + ((fh.z or 0) - gz)^2) <= 12.25 then
                                gl_in_fire = true; break
                            end
                        end
                    end
                    local gl_in_web = segment_hits_web(frame.hazards, px, pz, gx, gz)
                        or (critical_hp and near_web_hazard(frame.hazards, gx, gz, 14.0))
                    if not gl_in_fire and not gl_in_web then
                        has_pending_loot = true
                        -- Only direct native pickup for the lantern Wilson dropped himself.
                        if not carrying_lantern and gl_h.id == combat_rl.dropped_lantern_id then
                            recovery_id = gl_h.id
                        end
                    end
                end
            end
        end
        if has_pending_loot then
            if not combat_rl.loot_hold_since then
                combat_rl.loot_hold_since = t
                combat_rl.loot_hold_first_at = combat_rl.loot_hold_first_at or t
                combat_rl.loot_hold_kills_n = kills_n
                combat_rl.loot_hold_loot_n = loot_n
            end
            local total_ok = (t - (combat_rl.loot_hold_first_at or t)) < 15.0
            if (t - combat_rl.loot_hold_since) < 6.0 and total_ok then
                combat_rl.clear_since = nil
                return true, recovery_id
            end
        end
    end

    return false
end

DST_MCP_Control = {
    hold_recovery = hold_recovery,
    near_web_hazard = near_web_hazard,
    should_block_web_chase = should_block_web_chase,
    steer_around_dropperweb = steer_around_dropperweb,
    eval_midfight_flee = eval_midfight_flee,
    can_safe_quick_heal = can_safe_quick_heal,
    eval_emergency_panflute = eval_emergency_panflute,
    has_sleepable_panflute_target = has_sleepable_panflute_target,
    eval_dark_escape_light = eval_dark_escape_light,
    eval_shadow_retarget = eval_shadow_retarget,
    can_toss_torch = can_toss_torch,
    pick_passable_flee_bearing = pick_passable_flee_bearing,
    new = create_control,
    update_non_combat = update_non_combat,
    evade_falling_debris = evade_falling_debris,
}
return DST_MCP_Control
