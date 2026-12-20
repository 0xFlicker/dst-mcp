-- Client-visible encounter controller. No mob components, stategraphs, or health
-- are read here. Native actions still go through the ordinary server validation.
local G = GLOBAL
local math, table, pairs, ipairs = G.math, G.table, G.pairs, G.ipairs
local pcall, tostring = G.pcall, G.tostring

DST_MCP_Combat = function(api)
    local self = {owner_id = nil, armed = false, bridge_id = nil, revoked_owner_id = nil, orphaned = false,
        encounter = nil, attempted_hunts = {}, trace = {}, trace_seq = 0, paused = false}
    local animations = {"atk_pre", "atk", "warrior_atk", "taunt", "hit", "death", "idle", "idle_loop", "walk_loop", "run_loop"}
    local slow_shadow = {shadow=true, shadow_period=2.5, speed=3, hits=1, dodge=2, strike=16/30, safe_range=3.9, bait_range=3.2, punish=1.3}
    local fast_shadow = {shadow=true, shadow_period=1.5, speed=7, hits=1, dodge=2, strike=16/30, safe_range=3.9, bait_range=3.2, punish=1.1}
    local knight = {knight=true, hits=2, dodge=2.2, safe_range=3.7, bait_range=2.8, strike=14/30, period=2, swing_budget=0.45}
    local bishop = {bishop=true, hits=3, dodge=4, punish=1.4, period=4, swing_budget=0.5}
    local rook = {rook=true, dodge=4.5}
    local bee = {bee=true, hits=1, dodge=4.5, punish=0.8, strike=15/30, safe_range=3.6}
    local melee_release_delay = 8/30 -- Earliest ordinary melee release. This is never proof of damage.
    local nightmare_monkey = {monkey=true, hits=2, dodge=2.5, punish=1.65, strike=17/30,
        safe_range=3.8, bait_range=3.1, swing_budget=0.28}
    local cave_animations = {
        shadow={"disappear", "appear"}, bishop={"atk2_pre","atk2_loop","atk2_pst"},
        rook={"paw_loop","atk_skid","atk_collide"}, slurper={"headslurp","headslurpmiss"},
    }
    local profiles = {
        crawlinghorror=slow_shadow, crawlingnightmare=slow_shadow, terrorbeak=fast_shadow, nightmarebeak=fast_shadow,
        knight=knight, knight_nightmare=knight, bishop=bishop, bishop_nightmare=bishop, rook=rook, rook_nightmare=rook,
        bee=bee, killerbee=bee, slurper={slurper=true,hits=1,dodge=3.4,strike=1,lunge_strike=24/30,bait_range=2.8,punish=0.9},
        worm={worm=true,dodge=3.6,strike=25/30},
        tallbird = {hits = 2, dodge = 3.2, punish = 1.2, strike = 0.4, period = 2,
            swing_budget = 1.0, bait_range = 4.2, safe_range = 3.8},
        beefalo = {hits = 6, dodge = 4, punish = 3.5, strike = 0.5, period = 4,
            swing_budget = 0.65, bait_range = 4.2, safe_range = 3.8},
        spider = {hits = 1, dodge = 3, punish = 0.8, strike = 25/30, period = 3, swing_budget = 0.65},
        spider_warrior = {hits = 6, dodge = 4.5, punish = 0.7, strike = 25/30, lunge_strike = 19/30,
            period = 4, swing_budget = 0.65, safe_range = 3.8},
    }
    local frankenpig_profile = {hits = 2, dodge = 3.5, punish = 1.3, strike = 12/30, period = 2, swing_budget = 0.4}
    local avoidance_species = {frog = true, pigguard = true, bunnyman = true, bat = true, ruinsnightmare = true}
    local passage_pursuers = {"worm", "slurper"}
    local spiders_to_pass = {spider = true, spider_warrior = true, spider_dropper = true,
        spider_hider = true, spider_spitter = true}
    local hounds = {hound = true, firehound = true, icehound = true}
    local default_profile = {hits = 1, dodge = 3.5, punish = 0.8}
    local function profile_for(record)
        return record.frankenpig and frankenpig_profile or record.nightmare_monkey and nightmare_monkey
            or profiles[record.prefab] or default_profile
    end
    function self:routine(prefab)
        if prefab == "butterfly" then return "butterfly" end
        if profiles[prefab] then return "specialized" end
        return "generic"
    end
    local function can_fight(mob)
        if self.encounter and self.encounter.job and self.encounter.job.target_id == mob.GUID then return true end
        if self.encounter and self.encounter.policy_hunt and self.encounter.target_id==mob.GUID then return true end
        return api.supported(mob.prefab) and (mob.prefab ~= "monkey" or mob:HasTag("nightmare"))
    end
    local function distance(x, z, xx, zz) return math.sqrt((x - xx)^2 + (z - zz)^2) end
    local function prefer_route(candidate, current)
        if not current then return true end
        if candidate.webbed ~= current.webbed then return not candidate.webbed end
        return (candidate.travel_score or candidate.score) > (current.travel_score or current.score)
    end
    local function fissure_penalty(points, px, pz, x, z)
        local dx, dz = x-px, z-pz
        local length_sq = math.max(0.01, dx*dx + dz*dz)
        local score = 0
        for _, point in ipairs(points) do
            local fraction = math.max(0, math.min(1, ((point.x-px)*dx+(point.z-pz)*dz)/length_sq))
            local nearest = distance(px+dx*fraction, pz+dz*fraction, point.x, point.z)
            local initial = distance(px, pz, point.x, point.z)
            local ending = distance(x, z, point.x, point.z)
            score = score + math.max(0, math.min(initial, 8)-nearest)*7
                + math.max(0, math.min(initial, 12)-ending)*10
        end
        return score
    end
    local function cue(entity, frankenpig)
        local name, anim = nil, entity.AnimState
        local profile = profiles[entity.prefab]
        if anim and profile then
            local names = profile.shadow and cave_animations.shadow or profile.bishop and cave_animations.bishop
                or profile.rook and cave_animations.rook or profile.slurper and cave_animations.slurper
            for _, candidate in ipairs(names or {}) do
                if anim:IsCurrentAnimation(candidate) then return candidate, anim:GetCurrentAnimationFrame() end
            end
        end
        if frankenpig and anim then
            for _, candidate in ipairs({"were_atk_pre", "were_atk", "halloween_atk_pst"}) do
                if anim:IsCurrentAnimation(candidate) then return candidate, anim:GetCurrentAnimationFrame() end
            end
        end
        if anim then
            for _, candidate in ipairs(animations) do
                if anim:IsCurrentAnimation(candidate) then name = candidate; break end
            end
        end
        return name, anim and anim:GetCurrentAnimationFrame() or nil
    end
    local function event(kind, values)
        self.trace_seq = self.trace_seq + 1
        local row = values or {}
        row.seq, row.at, row.event = self.trace_seq, api.now(), kind
        self.trace[#self.trace + 1] = row
        if #self.trace > 96 then table.remove(self.trace, 1) end
    end
    local function phase(e, name, reason)
        if e.phase ~= name then
            event("phase", {from = e.phase, phase = name, reason = reason, target_id = tostring(e.target_id)})
            e.phase, e.phase_at = name, api.now()
        end
    end
    local function axe_decrement(e,target_id,before)
        local after=api.axe_state()
        if not before or not after or before.id~=after.id or before.percent-after.percent~=1 then return false end
        e.registered_axe_uses=(e.registered_axe_uses or 0)+1
        event("axe_use_registered",{target_id=tostring(target_id),weapon_id=tostring(after.id),
            before=before.percent,after=after.percent,uses=e.registered_axe_uses})
        return true
    end
    local function register_axe_use(e)
        if e.swing_seen and not e.swing_registered and not e.receipt_uncertain then
            e.swing_registered=axe_decrement(e,e.swing_target_id,e.swing_axe)
        end
    end
    local function uncertain_axe_receipt(e)
        if e.receipt_uncertain then return end
        e.receipt_uncertain=true
        event("axe_receipt_uncertain",{target_id=e.swing_target_id and tostring(e.swing_target_id),
            reason="Unsettled axe-use receipt; retain ordinary pressure without impact cancellation"})
    end
    local function clear_swing(e,reason)
        api.stop() -- Normal WALKTO exits the attack state and discards queued chains.
        event("attack_cancel_requested",{target_id=e.swing_target_id and tostring(e.swing_target_id),reason=reason})
        e.swing_at,e.swing_seen,e.swing_target_id,e.swing_opening=nil,nil,nil,nil
        e.swing_queued,e.queue_after_registered,e.swing_axe,e.swing_registered=nil,nil,nil,nil
        e.next_attack=0
    end
    local function remember(e, mob)
        local id = mob.GUID
        local record = e.opponents[id]
        if not record then record = {id = id, prefab = mob.prefab}; e.opponents[id] = record end
        record.entity = mob
        record.frankenpig = record.frankenpig or (mob.prefab == "pigman" and mob:HasTag("monster")) or nil
        record.nightmare_monkey = mob.prefab == "monkey" and mob:HasTag("nightmare")
        record.x, _, record.z = mob.Transform:GetWorldPosition()
        record.last_seen = api.now()
        record.escaped_sighting = nil
        if mob:HasTag("isdead") and not record.dead then
            record.dead = true
            if profile_for(record).shadow or record.nightmare_monkey then e.shadow_kill = true end
            event("death_observed", {target_id = tostring(id), prefab = mob.prefab, frankenpig = record.frankenpig})
        end
        return record
    end
    local function targeting(mob, player)
        local replica = mob.replica and mob.replica.combat
        return replica and replica.GetTarget and replica:GetTarget() == player
    end
    local function ground(px, pz, x, z, lights, escaping, pinned)
        local group = self.encounter and self.encounter.monkey_group
        local dx, dz = x-px, z-pz
        local length_sq = dx*dx + dz*dz
        if group and #group > 1 and length_sq > 0 then
            for _, monkey in ipairs(group) do
                local mx, _, mz = monkey.Transform:GetWorldPosition()
                local along = math.max(0, math.min(1, ((mx-px)*dx + (mz-pz)*dz) / length_sq))
                local start = (mx-px)^2 + (mz-pz)^2
                local gap = (mx-px-along*dx)^2 + (mz-pz-along*dz)^2
                local buffer = pinned and targeting(monkey,G.ThePlayer) and 4 or 8
                if gap + 0.25 < math.min(buffer^2, start) then return false end
            end
        end
        return api.ground(px,pz,x,z,lights,escaping)
    end
    local function slurper_strike_window(animation, frame)
        -- The roll starts moving at frame 20 and resolves at 30. The jump
        -- attempts to attach at 24. Reserve movement time before the roll.
        return frame ~= nil and (animation=="atk" and frame>=14 or animation=="headslurp" and frame>=16)
    end
    local function worm_needs_sidestep(mob, player, animation, frame)
        if animation~="atk" or not frame or frame>=25 or not targeting(mob,player) then return false end
        local x,_,z=player.Transform:GetWorldPosition()
        local wx,_,wz=mob.Transform:GetWorldPosition()
        local gx,gz
        if not self.encounter and api.travel_goal then gx,gz=api.travel_goal() end
        if gx then
            local length=distance(x,z,gx,gz)
            if length>0.01 then
                local run=math.min(length,6*math.max(0,(25-frame)/30-0.15))/length
                x,z=x+(gx-x)*run,z+(gz-z)*run
            end
        end
        return distance(x,z,wx,wz)<3.5
    end
    local function worm_pressures_idle_player(mob, player)
        return not api.travelling() and not (api.travel_goal and api.travel_goal())
            and player:GetDistanceSqToInst(mob)<=10^2 and targeting(mob,player)
    end
    local function available_shadow(r,player,entry)
        if not r or not profile_for(r).shadow or not r.visible or r.dead or r.attacking or r.animation=="disappear"
            or not (r.targeting or r.entity:HostileToPlayerTest(player)) or not player.replica.combat:CanTarget(r.entity) then return false end
        if r.animation=="appear" then
            local reach=math.max(0.6,player.replica.combat:GetAttackRangeWithWeapon()+r.entity:GetPhysicsRadius(0)-0.35)
            return entry and player:GetDistanceSqToInst(r.entity)<=reach^2
        end
        return true
    end
    local function closest_shadow(e,current,player,px,pz)
        local best,gap,lights
        for _,r in pairs(e.opponents) do
            if available_shadow(r,player,true) then
                local d=distance(px,pz,r.x,r.z)
                local rank=d-(r==current and 0.2 or 0)-(r.prefab=="terrorbeak" and 50 or 0)
                if not gap or rank<gap then
                    local reach=math.max(0.6,player.replica.combat:GetAttackRangeWithWeapon()+r.entity:GetPhysicsRadius(0)-0.5)
                    local leg=math.max(0,d-reach)/math.max(0.01,d)
                    if leg>0 and not lights then lights=api.lights() end
                    local x,z=px+(r.x-px)*leg,pz+(r.z-pz)*leg
                    if leg==0 or ground(px,pz,x,z,lights) and not api.escape_webbed(x,z) then best,gap=r,rank end
                end
            end
        end
        return best
    end
    local function cave_bat_travel(mob)
        return mob.prefab=="bat" and G.TheWorld.HasTag and G.TheWorld:HasTag("cave")
            and api.travel_goal and api.travel_goal()~=nil
    end
    local function cave_rook_travel(mob)
        return mob.prefab=="rook_nightmare" and G.TheWorld.HasTag and G.TheWorld:HasTag("cave")
            and (api.travel_goal and api.travel_goal()~=nil or api.recent_walk and api.recent_walk())
            and api.rook_passage_allowed and api.rook_passage_allowed(mob)
    end
    local function cave_knight_travel(mob)
        if mob.prefab~="knight_nightmare" or not G.TheWorld.HasTag or not G.TheWorld:HasTag("cave") or not api.travel_goal then return false end
        local gx,gz=api.travel_goal()
        if not gx then return api.recent_walk and api.recent_walk() end
        local x,_,z=mob.Transform:GetWorldPosition()
        return distance(x,z,gx,gz)>=knight.safe_range
    end
    local function passage_opponent(e, mob, profile)
        return profile.slurper or profile.worm or e.passage_only
            and (e.bat_passage and mob.prefab=="bat" or e.rook_passage and profile.rook or e.knight_passage and profile.knight)
    end
    local function threat(mob, player)
        if mob == player or not api.visible(mob) or mob:HasTag("isdead") then return false end
        if mob.prefab=="slurper" then
            return player:GetDistanceSqToInst(mob)<8^2 and targeting(mob,player) and slurper_strike_window(cue(mob))
        end
        if mob.prefab=="worm" then
            return not self.encounter and worm_pressures_idle_player(mob,player)
                or worm_needs_sidestep(mob,player,cue(mob))
        end
        if mob.prefab=="bat" and (self.encounter and self.encounter.passage_only and self.encounter.bat_passage
            or not self.encounter and cave_bat_travel(mob)) then
            return player:GetDistanceSqToInst(mob)<6^2 and targeting(mob,player)
                and (mob:HasTag("attack") or cue(mob)=="atk")
        end
        if not self.encounter and cave_rook_travel(mob) then
            local animation = cue(mob)
            return (animation=="paw_loop" or animation=="atk") and targeting(mob,player)
                and player:GetDistanceSqToInst(mob)<13^2
        end
        if not self.encounter and cave_knight_travel(mob) then
            local animation,frame=cue(mob)
            return (animation=="atk_pre" or animation=="atk" and (not frame or frame<=14))
                and targeting(mob,player) and player:GetDistanceSqToInst(mob)<5^2
        end
        if not self.encounter and mob.prefab=="bishop_nightmare" and G.TheWorld.HasTag and G.TheWorld:HasTag("cave")
            and api.recent_walk and api.recent_walk() and not mob:HasTag("attack") then
            return false
        end
        if (mob.prefab=="killerbee" or mob.prefab=="merm" or spiders_to_pass[mob.prefab] and not self.encounter) and api.travelling() then return false end
        local profile = profiles[mob.prefab]
        -- Finish a checked web-avoidance leg while a distant shadow is
        -- closing. Recheck each scan and yield to a close or attacking one.
        if profile and profile.shadow and not self.encounter and G.TheWorld.HasTag and G.TheWorld:HasTag("cave")
            and api.travel_goal() and not api.ordinary_walk() and player:GetDistanceSqToInst(mob)>7^2
            and not mob:HasTag("attack") then return false end
        if targeting(mob, player) then return true end
        if profile and profile.shadow then
            return player:GetDistanceSqToInst(mob) < 7^2 and mob:HostileToPlayerTest(player)
                and player.replica.combat:CanTarget(mob)
        end
        -- Proximity alone does not start an unsolicited fight. An observed
        -- committed hostile strike close to Wilson is enough to defend.
        return mob:HasTag("hostile") and mob:HasTag("attack") and player:GetDistanceSqToInst(mob) < 7^2
    end
    local function begin(target, job)
        local player = G.ThePlayer
        local x, _, z = player.Transform:GetWorldPosition()
        local e = {id = (job and job.id or "defense") .. ":" .. tostring(self.trace_seq + 1),
            job = job, target_id = target.GUID, prefab = target.prefab, phase = "approach", phase_at = api.now(),
            opponents = {}, attempts = 0, observed_swings = 0, dodges = 0, dodge_resumes = 0,
            health_before = player.replica.health:GetCurrent(), health = player.replica.health:GetCurrent(),
            started_at = api.now(), deadline = job and job.deadline or api.now() + 120,
            origin_x = x, origin_z = z, cycle_swings = 0, opening = not (profiles[target.prefab] or {}).shadow, avoidance_prefabs = {}}
        e.trial_recovery = job and job.trial_recovery
        self.encounter = e
        local initial_profile = profiles[target.prefab] or {}
        e.bat_passage = not job and cave_bat_travel(target)
        e.rook_passage = not job and cave_rook_travel(target)
        e.knight_passage = not job and cave_knight_travel(target)
        e.clockwork_order = job ~= nil and (initial_profile.knight or initial_profile.bishop or initial_profile.rook)
        e.spider_escape = not job and spiders_to_pass[target.prefab] == true
        e.avoidance = e.spider_escape or (avoidance_species[target.prefab] == true and not e.bat_passage)
            or target.prefab == "killerbee" and not job and player:GetDistanceSqToInst(target) > 7^2
            or initial_profile.worm and not job and worm_pressures_idle_player(target,player)
        if e.avoidance then e.avoidance_prefabs[target.prefab] = true end
        e.passage_only = not job and (initial_profile.slurper or initial_profile.worm or e.bat_passage or e.rook_passage or e.knight_passage)
        e.disengaging = e.avoidance or not e.passage_only and not can_fight(target)
        if api.disposition then
            local flag, reason=api.disposition(target)
            if flag=="safe" or flag=="ignore" and not e.passage_only and (not job or reason=="target override" or reason=="prefab override") then
                e.avoidance,e.disengaging,e.avoidance_prefabs[target.prefab]=true,true,true
            elseif flag=="hostile" and (reason=="target override" or reason=="prefab override") then
                self.attempted_hunts[target.GUID]=true
                e.policy_hunt=true; e.avoidance,e.disengaging=false,false; e.avoidance_prefabs={}
                if target.prefab~="mole" then e.deadline=api.now()+5 end
            end
        end
        local first=remember(e, target)
        e.frankenpig = first.frankenpig
        if first.nightmare_monkey then e.opening = false end
        if target.prefab=="tallbird" then
            e.anchor_x,e.anchor_z,e.anchor_source=first.x,first.z,"observed_encounter_start"
        end
        e.suspended_at = api.now()
        api.stop()
        event("encounter_start", {id = e.id, target_id = tostring(target.GUID), prefab = target.prefab, defensive = job == nil})
        api.sync()
        return e
    end
    function self:begin(job, target) return begin(target, job) end
    function self:allows(owner)
        return owner ~= nil and owner == self.owner_id and owner ~= self.revoked_owner_id and not self.orphaned
    end
    function self:cancel(reason, status, revoke)
        local e = self.encounter
        if revoke ~= false then
            self.revoked_owner_id = self.owner_id or self.revoked_owner_id
            self.revoked_status, self.revoked_reason = status or "cancelled", reason
        end
        self.owner_id, self.encounter, self.orphaned, self.paused = nil, nil, false, false
        self.armed, self.floor_escape, self.floor_sample, self.policy, self.route = false, nil, nil, nil, nil
        self.lantern_hit,self.last_lantern_target,self.cleared_shadow=nil,nil,nil
        self.release_requested = nil
        api.stop()
        api.cancel(reason, status or "cancelled", e)
        event("revoked", {reason = reason})
        api.sync()
    end
    function self:control(control)
        if not control or not control.bridge_id then return end
        local owner = control.owner_id ~= G.json.null and control.owner_id or nil
        if self.bridge_id and self.bridge_id ~= control.bridge_id then
            self.armed = false
            if self.encounter then
                self.orphaned, self.release_requested = true, true
                event("bridge_changed", {orphaned = true})
            elseif self.owner_id then self:cancel("Bridge restarted; old objective released") end
        end
        self.bridge_id = control.bridge_id
        if self.orphaned then return end
        if control.intent == "run" and owner and owner ~= self.revoked_owner_id then
            if self.owner_id and self.owner_id ~= owner and self.encounter then return end
            if self.owner_id ~= owner then self.attempted_hunts={}; self.lantern_hit,self.last_lantern_target,self.cleared_shadow=nil,nil,nil end
            self.owner_id, self.release_requested = owner, nil
            self.policy = control.mob_policy or {}
            self.keep_defense = control.keep_defense == true
        elseif control.intent == "disengage" then
            self.release_requested = true
            if self.encounter then self.encounter.disengaging = true else self:cancel("Owner requested disengagement") end
        elseif control.intent == "release" then
            if self.encounter then
                if self.owner_id then self.release_requested = true end
            else
                self.owner_id, self.policy, self.route = nil, nil, nil
                self.lantern_hit,self.last_lantern_target,self.cleared_shadow=nil,nil,nil
                if not self.armed then self.paused, self.paused_at = false, nil end
            end
        end
        api.sync()
    end
    function self:snapshot()
        local e, encounter = self.encounter, nil
        if e then
            local opponents, avoided = {}, {}
            for prefab in pairs(e.avoidance_prefabs) do avoided[#avoided + 1] = prefab end
            table.sort(avoided)
            for _, record in pairs(e.opponents) do
                opponents[#opponents + 1] = {target_id = tostring(record.id), prefab = record.prefab, dead = record.dead == true,
                    x = record.x, z = record.z, frankenpig = record.frankenpig, last_seen = record.last_seen, animation = record.animation, frame = record.frame}
            end
            encounter = {active = true, id = e.id, target_id = tostring(e.target_id), prefab = e.prefab,
                phase = e.phase, frankenpig = e.frankenpig, attempts = e.attempts, observed_swings = e.observed_swings,
                dodges = e.dodges, dodge_resumes = e.dodge_resumes, opponents = opponents,
                distance = e.distance, animation = e.animation, frame = e.frame, started_at = e.started_at,
                health_before = e.health_before, health = e.health,
                disengaging = e.disengaging == true or e.herd_retreat == true or e.beefalo_light_escape == true or e.safety ~= nil,
                herd = e.herd_stats,
                last_error = e.last_error, reason = e.avoidance and "avoidance_escape" or nil, avoidance_prefabs = e.avoidance and avoided or nil,
                anchor_x=e.anchor_x, anchor_z=e.anchor_z, anchor_source=e.anchor_source, trace = self.trace}
            encounter.registered_axe_uses=e.registered_axe_uses or 0
            encounter.axe_receipts_trusted=not e.receipt_uncertain and not e.pending_shadow_use
        end
        local route=self.route
        return {passage={maneuver=self.lantern_hit and "lantern_strike" or e and e.phase or route and route.maneuver or "idle",
                waypoint=route and route.waypoint, limiting=self.lantern_hit and self.lantern_hit.prefab or e and e.prefab or route and route.limiter,
                defense_owns_movement=self.lantern_hit~=nil or e~=nil or self.floor_escape~=nil or self.paused==true or route~=nil and (route.leg~=nil or route.maneuver=="blocked"),
                changed_at=route and route.changed_at}, owner_id = self.owner_id, armed = self.armed, revoked_owner_id = self.revoked_owner_id, revoked_status = self.revoked_status,
            revoked_reason = self.revoked_reason, orphaned = self.orphaned,
            paused = self.paused, encounter = encounter, avoiding_falling_debris = self.floor_escape ~= nil,
            suspended_command_id = e and not e.job and api.active_id() or nil, trace = not e and self.trace or nil}
    end
    local function dispatch(e, fn, ...)
        local ok, reason = pcall(fn, ...)
        if not ok then
            e.last_error, e.retry_at = tostring(reason), api.now() + 0.25
            event("action_retry", {reason = e.last_error, phase = e.phase})
        end
        return ok, reason
    end
    local function move(e, x, z, force, interrupt_swing)
        local t, player = api.now(), G.ThePlayer
        if t < (e.move_retry or 0) then return false end
        if not force and player:HasTag("moving") and e.move_x and distance(x,z,e.move_x,e.move_z) < 1 then return false end
        if dispatch(e, api.move, x, z, interrupt_swing) then
            e.move_x, e.move_z, e.move_retry, e.bait_stopped = x, z, t + 0.35, false
            event("walk_requested",{x=x,z=z,phase=e.phase,distance=e.distance})
            return true
        end
        return false
    end
    local function recovery_step(e, mobs, struck, target, px, pz, vicinity)
        local dx,dz=px-struck.x,pz-struck.z
        local gap=distance(0,0,dx,dz)
        if gap<=0.1 then return false end
        local lights=api.lights()
        local angle=math.min(0.4,0.65/gap)
        if e.trial_recovery=="step" and target.prefab=="beefalo" and e.phase=="punish" then
            local combat=G.ThePlayer.replica.combat
            local reach=combat:GetAttackRangeWithWeapon()+target.entity:GetPhysicsRadius(0)
            local ratio=math.max(gap,math.min(gap+0.55,reach-0.25))/gap
            dx,dz=dx*ratio,dz*ratio
        end
        local others={}
        for _,other in ipairs(mobs) do
            if other~=struck.entity then others[#others+1]=other end
        end
        local c,sine,first=math.cos(angle),math.sin(angle),1
        if target.prefab=="tallbird" and e.anchor_source=="visible_nest" and #others==0 then
            -- At melee range the next bait is radial. Rank the two short
            -- recovery steps by how far that retreat stays from other nests.
            local scale=profiles.tallbird.bait_range/gap
            local cx,cz=struck.x+dx*c*scale,struck.z+dz*c*scale
            local tx,tz=-dz*sine*scale,dx*sine*scale
            local left,right=math.huge,math.huge
            for _,nest in ipairs(vicinity) do
                if nest.prefab=="tallbirdnest" and api.visible(nest) then
                    local x,_,z=nest.Transform:GetWorldPosition()
                    if x~=e.anchor_x or z~=e.anchor_z then
                        left=math.min(left,distance(cx+tx,cz+tz,x,z))
                        right=math.min(right,distance(cx-tx,cz-tz,x,z))
                    end
                end
            end
            if right>left then first=-1 end
        end
        for _,side in ipairs({first,-first}) do
            local s=side*sine
            local x,z=struck.x+dx*c-dz*s,struck.z+dx*s+dz*c
            if ground(px,pz,x,z,lights,target.prefab=="mole")
                and not api.escape_webbed(x,z) and api.clearance(others,px,pz,x,z)
                and move(e,x,z,true,true) then return true end
        end
        return false
    end
    local function circle_bait(e, mobs, target)
        local player,t=G.ThePlayer,api.now()
        local px,_,pz=player.Transform:GetWorldPosition()
        local closing=e.bait_x and e.distance<3 and e.bait_turn~=0
        if e.bait_x and (closing
            or not ground(px,pz,e.bait_x,e.bait_z,api.lights())
            or not api.clearance(mobs,px,pz,e.bait_x,e.bait_z)) then
            event("bait_route_invalidated",{reason="Observed route clearance changed"})
            e.bait_x,e.bait_z,e.bait_turn=nil,nil,nil
            api.stop()
            -- A pursuing bird can close a full unit during the remaining
            -- throttle. The stopped arc must not delay a fresh radial leg.
            if closing then e.move_retry=nil end
        end
        if e.bait_x then
            if distance(px,pz,e.bait_x,e.bait_z)>0.4 then
                if distance(px,pz,e.bait_progress_x,e.bait_progress_z)>0.25 then
                    e.bait_progress_x,e.bait_progress_z,e.bait_progress_at=px,pz,t
                end
                if t-e.bait_progress_at<=1.2 then
                    -- A throttled first request can leave Wilson moving on
                    -- the previous leg. Retry until this bait leg was sent.
                    if e.move_x~=e.bait_x or e.move_z~=e.bait_z or not player:HasTag("moving") then
                        move(e,e.bait_x,e.bait_z,true)
                    end
                    return
                end
                event("bait_route_blocked",{x=e.bait_x,z=e.bait_z})
            end
            e.bait_x,e.bait_z=nil,nil
        end
        local wanted=profiles.tallbird.bait_range
        if e.distance>=wanted-0.15 and (targeting(target.entity,player) or e.distance<=wanted+0.3) then
            if player:HasTag("moving") and not e.bait_stopped then api.stop(); e.bait_stopped=true end
            return
        end
        local dx,dz=(px-target.x)/math.max(0.1,e.distance),(pz-target.z)/math.max(0.1,e.distance)
        local best,lights=nil,api.lights()
        local step=wanted-e.distance
        step=step>=0 and math.max(1.2,step) or math.max(-6,step)
        local turns=(e.distance<3 or step<0) and {0} or {0,1,-1,2,-2}
        for _,turn in ipairs(turns) do
            local angle=turn*math.pi/8
            local x=px+(dx*math.cos(angle)-dz*math.sin(angle))*step
            local z=pz+(dx*math.sin(angle)+dz*math.cos(angle))*step
            local travel=distance(px,pz,x,z)
            if travel>=(step<0 and 0.1 or 1.2) and travel<=6 and ground(px,pz,x,z,lights) then
                local safe=api.clearance(mobs,px,pz,x,z)
                if safe then
                    local nest_gap=e.anchor_x and distance(x,z,e.anchor_x,e.anchor_z) or travel
                    local candidate={x=x,z=z,turn=turn,score=-nest_gap*3-travel*0.2}
                    if not best or candidate.score>best.score then best=candidate end
                end
            end
        end
        if not best then
            e.last_error="No observed passable lit bait route"
            event("bait_route_blocked",{distance=e.distance})
            return
        end
        e.bait_x,e.bait_z,e.bait_turn=best.x,best.z,best.turn
        e.bait_progress_x,e.bait_progress_z,e.bait_progress_at=px,pz,t
        event("bait_route",{x=best.x,z=best.z,arc=best.turn~=0,rotation_degrees=math.abs(best.turn)*22.5,distance=e.distance,
            nest_before=e.anchor_x and distance(px,pz,e.anchor_x,e.anchor_z) or nil,
            nest_after=e.anchor_x and distance(best.x,best.z,e.anchor_x,e.anchor_z) or nil})
        move(e,best.x,best.z,true)
    end
    local function sharing_radius()
        local state=G.TheWorld and G.TheWorld.state
        return state and state.season=="spring" and 30*G.TUNING.SPRING_COMBAT_MOD or 30
    end
    local function herd_edge_cost(e,x,z)
        local partner=e.herd_stats and e.herd_stats.split and e.opponents[e.herd_partner]
        if not partner or partner.dead or e.herd_retreat then return 0 end
        return math.max(0,sharing_radius()+8-distance(x,z,partner.x,partner.z))*2
    end
    local function light_margin(lights,x,z)
        local margin=0
        for _,source in ipairs(lights) do
            local range=distance(x,z,source.x,source.z)
            if range>=source.min_radius then margin=math.max(margin,source.radius-range) end
        end
        return margin
    end
    local function lit_beefalo_bait(e,mobs,target,px,pz,lights)
        local t=api.now()
        if e.bait_x and e.bait_mob_x and distance(px,pz,e.bait_x,e.bait_z)>0.6
            and distance(target.x,target.z,e.bait_mob_x,e.bait_mob_z)<1
            and ground(px,pz,e.bait_x,e.bait_z,lights) and api.clearance(mobs,px,pz,e.bait_x,e.bait_z) then
            if distance(px,pz,e.bait_progress_x,e.bait_progress_z)>0.25 then
                e.bait_progress_x,e.bait_progress_z,e.bait_progress_at=px,pz,t
            end
            if t-e.bait_progress_at<1 then
                if not G.ThePlayer:HasTag("moving") then move(e,e.bait_x,e.bait_z,true) end
                return
            end
        end
        e.bait_x,e.bait_z=nil,nil
        local range=math.max(0.01,e.distance)
        local dx,dz=(px-target.x)/range,(pz-target.z)/range
        local wanted=profiles.beefalo.bait_range+0.2
        local best
        -- Search on Wilson's side of the animal. Even a tangent increases
        -- their separation, and can turn the fight back into the torchlight.
        for _,turn in ipairs({0,1,-1,2,-2,3,-3,4,-4}) do
            local a=turn*math.pi/8
            local c,s=math.cos(a),math.sin(a)
            local travel=math.max(1.2,-range*c+math.sqrt(math.max(0,wanted*wanted-range*range*s*s)))
            for _,step in ipairs({travel,travel*0.65}) do
                local x,z=px+(dx*c-dz*s)*step,pz+(dz*c+dx*s)*step
                local gap=distance(x,z,target.x,target.z)
                if gap>range+0.2 and ground(px,pz,x,z,lights) and api.clearance(mobs,px,pz,x,z) then
                    local margin=light_margin(lights,x,z)
                    local score=math.min(wanted,gap)*6+math.min(3,margin)*1.5-step-herd_edge_cost(e,x,z)
                    if not best or score>best.score then best={x=x,z=z,score=score,turn=turn,gap=gap,margin=margin} end
                end
            end
        end
        if best and move(e,best.x,best.z,false) then
            e.bait_x,e.bait_z,e.bait_mob_x,e.bait_mob_z=best.x,best.z,target.x,target.z
            e.bait_progress_x,e.bait_progress_z,e.bait_progress_at=px,pz,t
            event("lit_bait_route",{x=best.x,z=best.z,rotation_degrees=math.abs(best.turn)*22.5,
                ending_gap=best.gap,light_margin=best.margin})
        end
    end
    local function close_pig_shoulder(e,target,px,pz)
        -- In the Mac house trial, every hit followed a stationary bait
        -- around 2.3 units. Use the end of the combo to enter a close
        -- shoulder arc while the pig is still recovering.
        local radius = math.max(0.1,e.distance)
        local dx,dz = (px-target.x)/radius,(pz-target.z)/radius
        local side = e.pig_side or 1
        for _,sign in ipairs({side,-side}) do
            local x = target.x + 0.6*dx - sign*1.0*dz
            local z = target.z + 0.6*dz + sign*1.0*dx
            if ground(px,pz,x,z,api.lights()) then
                if move(e,x,z,false) then
                    e.pig_side = sign
                    event("pig_shoulder_bait",{side=sign,distance=e.distance,x=x,z=z})
                end
                return
            end
        end
    end
    -- Continue around the same shoulder as the pre-windup movement. The pig moves
    -- forward during the swing and checks only the front half of its reach.
    -- Its rotation at the first visible windup stays fixed for this strike.
    local function rear_route(e, mobs, target, px, pz, lights)
        local hx, hz = target.lunge_dx, target.lunge_dz
        local side_x, side_z = -hz, hx
        local offset = (px-target.x)*side_x + (pz-target.z)*side_z
        -- Reversing the bait on a transient lateral offset caused all four
        -- mid-fight hits in the previous Mac series: it cut through the pig.
        local side = e.pig_side or (offset<0 and -1 or 1)
        local others = {}
        for _, mob in ipairs(mobs) do
            if mob.GUID ~= target.id then others[#others+1] = mob end
        end
        for _, sign in ipairs({side, -side}) do
            local x = target.x - hx*0.7 + sign*side_x*1.5
            local z = target.z - hz*0.7 + sign*side_z*1.5
            if ground(px,pz,x,z,lights) and api.clearance(others,px,pz,x,z) then
                e.pig_side = sign
                return {x=x,z=z,rear=true}
            end
        end
    end
    local function inland_shoulder(mobs,target,px,pz,lights)
        local others={}
        for _,mob in ipairs(mobs) do if mob.GUID~=target.id then others[#others+1]=mob end end
        local initial=distance(px,pz,target.x,target.z)
        local best
        -- At a narrow shore the animal can occupy the only inland exit.
        -- Permit a glancing path around its shoulder, never through its centre.
        for i=0,15 do
            local angle=i*math.pi/8
            local dx,dz=math.cos(angle),math.sin(angle)
            for _,step in ipairs({3.8,2.3,1.3}) do
                local x,z=px+dx*step,pz+dz*step
                if ground(px,pz,x,z,lights,true) and api.clearance(others,px,pz,x,z) then
                    local along=math.max(0,math.min(step,(target.x-px)*dx+(target.z-pz)*dz))
                    local gap=distance(px+dx*along,pz+dz*along,target.x,target.z)
                    local ending=distance(x,z,target.x,target.z)
                    if gap>=math.min(1,initial)*0.55 and ending>=math.min(2.5,initial+0.25) then
                        local room=api.room(x,z)
                        local score=room*3+math.min(4,ending)+math.min(1.5,gap)*2
                        if not best or score>best.score then
                            best={x=x,z=z,score=score,room=room,shoulder=true}
                        end
                    end
                end
            end
        end
        return best
    end
    local function clears_point(px,pz,ux,uz,length,x,z,room)
        local along=math.max(0,math.min(length,(x-px)*ux+(z-pz)*uz))
        return distance(px+along*ux,pz+along*uz,x,z)>=math.min(room,distance(px,pz,x,z))-0.01
    end
    local function leaving_dropper_web(e)
        if not e.avoidance_prefabs.spider_dropper or not G.ThePlayer:HasTag("moving") then return false end
        local px, _, pz = G.ThePlayer.Transform:GetWorldPosition()
        if not api.web_at(px, pz) then return false end
        -- Reversing on an occupied web runs straight back into the pack.
        -- Require a continuous visible crossing ending on two dry units.
        local x, z = e.dodge_x, e.dodge_z
        local length = distance(px, pz, x, z)
        local steps = math.max(1, math.ceil(length * 2))
        local dry = 0
        for i = 1, steps do
            local web = api.web_at(px + (x-px)*i/steps, pz + (z-pz)*i/steps)
            if web == nil or web and dry > 0 then return false end
            if not web then dry = dry + 1 end
        end
        return (dry-1)*length/steps >= 2 and ground(px,pz,x,z,api.lights(),true)
    end
    local function web_crossing_revealed(e, t)
        if not e.dodge_x or e.route_uses_web or not api.escape_webbed or t < (e.web_check_at or 0) then return false end
        e.web_check_at = t + 0.25
        if not api.escape_webbed(e.dodge_x, e.dodge_z) then return false end
        if leaving_dropper_web(e) then
            event("web_exit", {x=e.dodge_x, z=e.dodge_z})
            return false
        end
        api.stop()
        event("route_replan", {reason = "Newly visible web on the escape leg"})
        return true
    end
    local function dodge(e, mobs, target, escape, pig_sidestep)
        local player, t = G.ThePlayer, api.now()
        local px, _, pz = player.Transform:GetWorldPosition()
        local tx, tz = target.x, target.z
        local dx, dz = px - tx, pz - tz
        local length = math.sqrt(dx*dx+dz*dz)
        if length < 0.01 then dx,dz,length = 1,0,1 end
        dx,dz = dx/length,dz/length
        local profile = profile_for(target)
        local best, anchored_best, alternate, fallback, lights = nil, nil, nil, nil, api.lights()
        local fissures = escape and api.active_fissures and api.active_fissures(px, pz) or {}
        local goal_x, goal_z
        local passage = passage_opponent(e,target,profile)
        if api.travel_goal and (passage and e.passage_only or escape and profile.shadow) then
            goal_x, goal_z = api.travel_goal()
        end
        -- A tallbird already baited at 3.4 units needs only enough retreat to
        -- clear its strike. A fixed 3.2-unit displacement wastes its punish window.
        e.bait_x,e.bait_z=nil,nil
        if pig_sidestep then
            local hx, hz = target.lunge_dx, target.lunge_dz
            local offset = (px-target.x)*(-hz) + (pz-target.z)*hx
            local side = offset < 0 and -1 or 1
            for _, sign in ipairs({side, -side}) do
                local x, z = px-hz*sign*3.5, pz+hx*sign*3.5
                if ground(px,pz,x,z,lights,true) and api.clearance(mobs,px,pz,x,z) then
                    best = {x=x,z=z}
                    break
                end
            end
            if not best then return end
        elseif not escape and target.frankenpig and target.attacking and target.lunge_dx then
            best = rear_route(e, mobs, target, px, pz, lights)
        end
        local close_warrior=e.prefab=="spider_warrior" and target.animation~="warrior_atk"
        local retreat = not escape and (e.prefab=="tallbird" or e.prefab=="beefalo" or close_warrior or profile.shadow or profile.knight)
            and math.max(0.6,4-length) or profile.dodge
        local lit_beef=not escape and target.prefab=="beefalo" and #lights>0
        if lit_beef then retreat=math.max(1.5,4.65-length) end
        local radii = escape and {8, 12, 4, 2} or {retreat, retreat + 2}
        for _, radius in ipairs(best and {} or radii) do
            if escape and radius < 8 and best and not best.webbed then break end
            for i = 0, 15 do
                local angle = (i + (e.route_rotation or 0)) * math.pi / 8
                local x,z = px + (dx*math.cos(angle)-dz*math.sin(angle))*radius,
                    pz + (dx*math.sin(angle)+dz*math.cos(angle))*radius
                -- An unseen pursuer no longer participates in live collider
                -- checks. Keep escape legs moving away from its last sighting.
                local outward = not escape or target.visible or (x-px)*dx + (z-pz)*dz >= -0.01
                if outward and ground(px,pz,x,z,lights,escape or passage) then
                    local safe,gap,ending = api.clearance(mobs,px,pz,x,z)
                    local lunge_gap,strike_gap,roll_gap,lateral=nil,nil,nil,true
                    if profile.slurper and target.lunge_dx and not escape then
                        lateral=math.abs((x-px)*target.lunge_dz-(z-pz)*target.lunge_dx)/radius>=0.75
                        safe=safe and lateral
                        if target.animation=="atk" and target.frame<30 then
                            local remaining=(30-target.frame)/30
                            local travel=math.min(radius,6*math.max(0,remaining-0.15))
                            local roll=20*(30-math.max(20,target.frame))/30
                            roll_gap=distance(px+(x-px)*travel/radius,pz+(z-pz)*travel/radius,
                                tx+target.lunge_dx*roll,tz+target.lunge_dz*roll)
                            safe=safe and roll_gap>=2.2
                        end
                    end
                    local mixed_gap
                    local beef_impact
                    if lit_beef and target.attacking and target.commit_at then
                        local remaining=target.commit_at+profile.strike-t
                        local travel=math.min(math.max(0,radius-0.35),6*math.max(0,remaining-0.15))
                        beef_impact=distance(px+(x-px)*travel/radius,pz+(z-pz)*travel/radius,target.x,target.z)
                        safe=safe and beef_impact>=4.2
                    end
                    for _,opponent in pairs(e.opponents) do
                        local other=profile_for(opponent)
                        if (other.shadow or other.knight) and opponent.visible and opponent.attacking and not opponent.dead then
                            local gap_now=distance(px,pz,opponent.x,opponent.z)
                            local remaining=opponent.commit_at+other.strike-t
                            if remaining>=-0.12 and gap_now<8 then
                                local travel=math.min(radius,6*math.max(0,remaining-0.12))
                                local fx,fz=px+(x-px)*travel/radius,pz+(z-pz)*travel/radius
                                local projected=distance(fx,fz,opponent.x,opponent.z)
                                mixed_gap=mixed_gap and math.min(mixed_gap,projected) or projected
                            end
                        end
                        if opponent.prefab=="tallbird" and opponent.attacking and opponent.commit_at and not opponent.dead then
                            -- A safe endpoint reached after the strike is too
                            -- late. Use the observed commitment clock and the
                            -- same 150ms input allowance as the leap projection.
                            local remaining=opponent.commit_at+profiles.tallbird.strike-t
                            local travel=math.min(radius,6*math.max(0,remaining-0.15))
                            local future_x,future_z=px+(x-px)*travel/radius,pz+(z-pz)*travel/radius
                            local separation=distance(future_x,future_z,opponent.x,opponent.z)
                            strike_gap=strike_gap and math.min(strike_gap,separation) or separation
                        end
                        if opponent.animation=="warrior_atk" and opponent.lunge_dx and not opponent.dead
                            and (opponent.frame or 0)<19 then
                            -- Visible facing is fixed for the leap. Project its
                            -- impact position, not just its current centre. The
                            -- 150ms allowance is a conservative Mac trial prior.
                            local frame=opponent.frame or 0
                            local remaining=(19-frame)/30
                            local enemy_travel=20*math.max(0,(19-math.max(frame,8))/30)
                            local impact_x=opponent.x+opponent.lunge_dx*enemy_travel
                            local impact_z=opponent.z+opponent.lunge_dz*enemy_travel
                            local travel=math.min(radius,6*math.max(0,remaining-0.15))
                            local future_x,future_z=px+(x-px)*travel/radius,pz+(z-pz)*travel/radius
                            local separation=distance(future_x,future_z,impact_x,impact_z)
                            -- Cross the jump direction rather than meeting its
                            -- moving body head-on, even if its final point is far.
                            lateral=lateral and math.abs((x-px)/radius*opponent.lunge_dz-(z-pz)/radius*opponent.lunge_dx)>=0.5
                            lunge_gap=lunge_gap and math.min(lunge_gap,separation) or separation
                        end
                    end
                    if e.prefab=="tallbird" and not escape then safe=safe and ending>=profile.safe_range end
                    if profile.bee and not escape then safe=safe and ending>=profile.safe_range end
                    if profile.worm then safe=safe and ending>=3.5 end
                    if not escape and e.rook_passage and profile.rook and target.lunge_dx then
                        local before=(px-target.x)*target.lunge_dz-(pz-target.z)*target.lunge_dx
                        local after=(x-target.x)*target.lunge_dz-(z-target.z)*target.lunge_dx
                        safe=safe and math.abs(after)>=3.2 and (math.abs(before)<1 or before*after>0)
                    end
                    if strike_gap then safe=safe and strike_gap>=profiles.tallbird.safe_range end
                    local anchor_cost=safe and not escape and e.prefab=="tallbird" and e.anchor_x
                        and math.max(0,distance(x,z,e.anchor_x,e.anchor_z)-distance(px,pz,e.anchor_x,e.anchor_z))*4 or 0
                    local rotation=math.acos(math.max(-1,math.min(1,math.cos(angle))))
                    local preferred=escape or e.prefab~="tallbird" or rotation<=(length<3 and 0.001 or math.pi/4+0.001)
                    local light_cost=0
                    if lit_beef then
                        -- Leave room for native movement to settle before the
                        -- light fringe. Clear the current strike first.
                        local margin=light_margin(lights,x,z)
                        light_cost=math.max(0,2-margin)*2
                        safe=safe and ending>=math.min(profile.safe_range,length+radius)
                    end
                    local herd_room=escape and e.herd_retreat and api.room(x,z) or nil
                    local progress=goal_x and distance(px,pz,goal_x,goal_z)-distance(x,z,goal_x,goal_z) or 0
                    local webbed=(escape or passage or profile.shadow) and safe and api.escape_webbed and api.escape_webbed(x,z) or false
                    local candidate = {x=x,z=z,room=herd_room,lunge_gap=lunge_gap,strike_gap=strike_gap,beef_impact=beef_impact,
                        roll_gap=roll_gap,rotation=rotation*180/math.pi,webbed=webbed,
                        score=math.min(8,gap)*4+math.min(escape and 20 or 4,ending)-radius*0.4
                            +(mixed_gap and math.min(4,mixed_gap)*24 or 0)
                            +(lunge_gap and math.min(8,lunge_gap)*8 or 0)
                            +(strike_gap and math.min(8,strike_gap)*8 or 0)
                            +(roll_gap and math.min(3,roll_gap)*12 or 0)
                            +(beef_impact and math.min(4.5,beef_impact)*32 or 0)+(herd_room and math.min(7,herd_room)*3 or 0)
                            -anchor_cost-light_cost-herd_edge_cost(e,x,z)-fissure_penalty(fissures,px,pz,x,z)}
                    if safe and (not lunge_gap or lunge_gap>=3.8 and lateral) then
                        if goal_x then
                            -- Choose a safe sidestep toward the walk's destination.
                            -- Retain the ordinary clearance score for emergency fallback.
                            candidate.travel_score=candidate.score+progress*(e.rook_passage and 4 or 2)
                        end
                        if preferred and prefer_route(candidate,best) then best=candidate end
                        if not preferred and (not alternate or candidate.score>alternate.score) then alternate=candidate end
                        if preferred and not escape and e.prefab=="tallbird" and e.anchor_x
                            and distance(x,z,e.anchor_x,e.anchor_z)<=distance(px,pz,e.anchor_x,e.anchor_z)+0.01
                            and (not anchored_best or candidate.score>anchored_best.score) then anchored_best=candidate end
                    end
                    if (escape or not (e.rook_passage and profile.rook)) and (not fallback or candidate.score > fallback.score) then fallback=candidate end
                end
            end
        end
        best=anchored_best or best
        if not best and alternate then
            best=alternate
            event("route_angle_fallback",{reason="No safe outward route",rotation_degrees=best.rotation})
        end
        if not best and fallback then event("route_fallback",{reason="No candidate clears every observed threat",predicted_strike_gap=fallback.strike_gap}) end
        best = best or fallback
        if escape and e.herd_retreat and (not best or (best.room or 0)<4) then
            local inland=inland_shoulder(mobs,target,px,pz,lights)
            if inland and (not best or inland.room>best.room) then best=inland end
        end
        if not best and not escape and e.rook_passage and profile.rook then return dodge(e, mobs, target, true) end
        if not best then
            e.last_error, e.retry_at = "No observed passable lit escape route; retain encounter and retry", t + 0.3
            event("route_blocked", {phase=e.phase})
            return
        end
        e.dodge_x,e.dodge_z,e.dodge_at = best.x,best.z,t
        e.route_uses_web = escape and api.escape_webbed and api.escape_webbed(best.x,best.z) or false
        e.web_check_at = t + 0.25
        e.progress_x,e.progress_z,e.progress_at = px,pz,t
        e.dodges,e.move_retry,e.route_commit_serial = e.dodges+1,0,e.commit_serial
        event("dodge_route",{rotation_degrees=best.rotation,distance=e.distance,
            stride=distance(px,pz,best.x,best.z),rear=best.rear,shoulder=best.shoulder})
        if pig_sidestep then event("pig_escape_sidestep",{target_id=tostring(target.id), x=best.x,z=best.z,
            heading_x=target.lunge_dx,heading_z=target.lunge_dz,frame=target.frame}) end
        if best.rear then event("pig_shoulder_route",{x=best.x,z=best.z,side=e.pig_side,
            heading_x=target.lunge_dx,heading_z=target.lunge_dz,frame=target.frame}) end
        if best.lunge_gap then event("lunge_route",{x=best.x,z=best.z,predicted_gap=best.lunge_gap}) end
        if best.strike_gap then event("strike_route",{x=best.x,z=best.z,predicted_gap=best.strike_gap}) end
        if best.roll_gap then event("slurper_roll_route",{x=best.x,z=best.z,predicted_gap=best.roll_gap,frame=target.frame}) end
        if best.beef_impact then event("strike_route",{x=best.x,z=best.z,predicted_gap=best.beef_impact}) end
        phase(e,escape and "disengage" or "evade","observed attack commitment")
        move(e,best.x,best.z,true,profile.shadow or profile.knight or profile.bee or profile.monkey or passage)
    end
    -- A secondary disappears from the visible replica list in darkness or behind
    -- cover. Only its observed loss of target and actual separation give a split.
    local function isolated_pursuer(e,t)
        local sole, separated, sharing_gap = nil,nil,math.huge
        local physical,needs_sighting=false,false
        for _, record in pairs(e.opponents) do
            if not record.dead and record.visible and (record.targeting and not record.herd_stationary or record.attacking) then
                if sole or record.prefab ~= "beefalo" then return nil end
                sole = record
            end
        end
        if not sole then return nil end
        for _, record in pairs(e.opponents) do
            if record ~= sole and not record.dead then
                if record.prefab ~= "beefalo" or record.attacking then return nil end
                if record.targeting==false and (record.visible or record.herd_clear_sighting) then
                    record.herd_clear_sighting=true
                elseif record.herd_stationary then
                    -- A positively targeted replica still in view forbids a
                    -- counter. Recheck it from the edge of the observed area.
                    physical=true
                    needs_sighting=needs_sighting or record.visible or t-record.still_since<7
                else return nil end
                -- A strike shares aggro with nearby beefalo within 30 units of
                -- the animal hit. Clear that radius before the next punish.
                local gap=distance(sole.x,sole.z,record.x,record.z)
                if gap<sharing_gap then sharing_gap,separated=gap,record.id end
            end
        end
        if physical and (not sole.followed_at or t-sole.followed_at>2) then return nil end
        return sole, separated, sharing_gap, physical, needs_sighting
    end
    local function resume_beefalo(e, sole, t)
        -- An actual strike can clear while equipping/tossing or during the
        -- last escape leg. Use only the part of the observed window still open.
        local profile=profiles.beefalo
        local window=sole.strike_cleared_at and sole.commit_at and sole.commit_at+profile.period-0.15
        local recovery=window and t+profile.swing_budget < window
        e.swing_at,e.swing_seen,e.opening_wait,e.swing_opening=nil,nil,nil,nil
        e.bait_x,e.bait_z,e.bait_check_at=nil,nil,nil
        e.dodge_x,e.dodge_z,e.move_retry,e.retry_at=nil,nil,0,0
        e.saw_commit,e.cycle_swings=sole.attacking==true,0
        e.punish_until=recovery and window or nil
        if e.herd_return_trigger then e.herd_return_trigger=recovery and "observed_recovery" or "bait" end
        api.stop()
        phase(e,e.opening and "approach" or recovery and "punish" or "bait","isolated beefalo ready for engagement")
    end
    -- Only Wilson's counter-hit shares aggro. A missed beefalo attack
    -- renews pursuit while its former partner keeps walking away.
    local function observe_beefalo_motion(r,px,pz,t)
        if not r.still_x or distance(r.x,r.z,r.still_x,r.still_z)>0.45 or r.attack_animation then
            if r.still_x and r.targeting and distance(px,pz,r.still_x,r.still_z)-distance(px,pz,r.x,r.z)>0.25 then
                r.followed_at=t
            end
            r.still_x,r.still_z,r.still_since=r.x,r.z,t
            r.still_gap=distance(px,pz,r.x,r.z)
            r.herd_stationary=nil
        elseif r.targeting and t-r.still_since>=1.6
            and distance(px,pz,r.x,r.z)>=math.max(16,r.still_gap+6) then
            r.herd_stationary=true
        end
    end
    local function pace_herd(e,px,pz,t)
        local lead,rear,lead_gap,rear_gap=nil,nil,math.huge,math.huge
        for _,r in pairs(e.opponents) do
            if r.prefab=="beefalo" and not r.dead and not r.herd_separated then
                local gap=distance(px,pz,r.x,r.z)
                if r.visible and (r.targeting or r.attacking) and gap<lead_gap then
                    if lead then rear,rear_gap=lead,lead_gap end
                    lead,lead_gap=r,gap
                elseif gap<rear_gap then rear,rear_gap=r,gap end
            end
        end
        if not lead or not rear or lead.attacking then return false end
        local lost=not rear.visible
        local clock=lead.commit_at or e.herd_stats.joined.at
        local witness=lost and rear_gap>28 and t-rear.last_seen>0.6
        if not witness and (t-clock<2.2 or rear_gap<4.8 or rear_gap-lead_gap<1.4) then return false end
        if not e.herd_pacing then
            api.stop(); e.dodge_x,e.dodge_z,e.move_retry=nil,nil,0
            e.herd_pacing=true
            phase(e,"herd_pace","keep the nearer beefalo in bait range while the rear follows")
            event("herd_pace",{target_id=tostring(lead.id),rear_id=tostring(rear.id),
                distance=lead_gap,rear_distance=rear_gap,searching=witness})
        end
        if t<(e.move_retry or 0) then return true end
        local x,z
        if witness and rear_gap>31 then
            -- Walk back toward our last sighting instead of pulling the lead
            -- beyond the sensor forever. Its next actual attack still preempts.
            local step=math.min(4,rear_gap-28)
            x,z=px+(rear.x-px)*step/rear_gap,pz+(rear.z-pz)*step/rear_gap
        else
            local remaining=math.max(0,clock+profiles.beefalo.period-t-0.35)
            local wanted=2.9+math.min(1.2,remaining)*2.2
            if lead_gap>wanted+0.25 or lead_gap<wanted-0.5 then
                local ratio=(lead_gap-wanted)/math.max(0.01,lead_gap)
                x,z=px+(lead.x-px)*ratio,pz+(lead.z-pz)*ratio
            end
        end
        if x and ground(px,pz,x,z,api.lights(),true) then move(e,x,z,false)
        elseif G.ThePlayer:HasTag("moving") then api.stop(); e.move_retry=t+0.15 end
        return true
    end
    local function pull_single_beefalo(e,sole,mobs,px,pz,t)
        local partner=e.opponents[e.herd_partner]
        if e.shore_x then
            if t<e.shore_until and distance(px,pz,e.shore_x,e.shore_z)>0.7
                and ground(px,pz,e.shore_x,e.shore_z,api.lights(),true) then
                if not G.ThePlayer:HasTag("moving") then move(e,e.shore_x,e.shore_z,true) end
                return
            end
            e.shore_x,e.shore_z=nil,nil
        end
        local gap=distance(px,pz,sole.x,sole.z)
        local remaining=sole.commit_at and sole.commit_at+profiles.beefalo.period-t or 0
        local search=e.herd_needs_sighting and partner and distance(px,pz,partner.x,partner.z)>30
        local intent="hold"
        if sole.attacking then intent="dodge"
        elseif search then intent="look"
        elseif remaining>1.1 and gap<5.5 then intent="pull"
        elseif gap<3.35 then intent="space"
        elseif gap>4.05 then intent="bait" end
        if e.herd_pull_intent~=intent then
            e.herd_pull_intent,e.move_retry=intent,0
            if intent=="hold" then api.stop() end
        end
        if intent=="hold" or t<(e.move_retry or 0) then return end
        local dx,dz,step=px-sole.x,pz-sole.z,4.5
        if intent=="look" then
            dx,dz=partner.x-px,partner.z-pz
            step=math.min(3,distance(px,pz,partner.x,partner.z)-28)
        elseif intent=="bait" then
            dx,dz=sole.x-px,sole.z-pz
            step=math.max(0.7,gap-3.7)
        elseif intent=="pull" and partner then dx,dz=sole.x-partner.x,sole.z-partner.z
        elseif intent=="space" then step=math.max(1.5,4.55-gap) end
        local length=math.max(0.01,math.sqrt(dx*dx+dz*dz))
        dx,dz=dx/length,dz/length
        local lights=api.lights()
        local best
        for _,turn in ipairs({0,1,-1,2,-2,3,-3,4,-4}) do
            local angle=turn*math.pi/8
            local vx,vz=dx*math.cos(angle)-dz*math.sin(angle),dz*math.cos(angle)+dx*math.sin(angle)
            for _,travel in ipairs({step,step*0.65}) do
                local x,z=px+vx*travel,pz+vz*travel
                local ending=distance(x,z,sole.x,sole.z)
                if ground(px,pz,x,z,lights,true)
                    and api.clearance(mobs,px,pz,x,z) and (intent~="bait" or ending>=3) then
                    local room=api.room(x,z)
                    local score=travel*(vx*dx+vz*dz)+math.min(7,room)*3
                    if intent=="dodge" or intent=="space" then
                        local before_hit=math.min(travel,6*math.max(0,(sole.commit_at or t)+profiles.beefalo.strike-t-0.15))
                        score=score+8*distance(px+vx*before_hit,pz+vz*before_hit,sole.x,sole.z)+math.min(4.6,ending)*3
                    end
                    if not best or score>best.score then best={x=x,z=z,score=score,full=travel==step,room=room} end
                    if turn==0 and travel==step then break end
                end
            end
            if turn==0 and best and best.full and best.room>=7 then break end
        end
        if not best or best.room<4 then
            local inland=inland_shoulder(mobs,sole,px,pz,lights)
            if inland and (not best or inland.room>best.room) then best=inland end
        end
        if best then
            if best.shoulder then
                e.shore_x,e.shore_z,e.shore_until=best.x,best.z,t+0.85
                event("herd_shore_exit",{x=best.x,z=best.z,room=best.room})
            end
            if move(e,best.x,best.z,false) and intent=="bait" then e.move_retry=t+0.15 end
        else e.move_retry=t+0.15 end
    end
    local function herd_phase(e, px, pz, t, count)
        if count > 1 and not e.herd_retreat then
            local joined = {target_id=tostring(e.target_id), beefalo=count, world_phase=api.world_phase(), at=t}
            local original=e.opponents[e.target_id]
            for _, record in pairs(e.opponents) do
                if record.prefab=="beefalo" and record.id~=e.target_id and not record.dead and not record.herd_separated then
                    joined.second_id=tostring(record.id)
                    joined.both_targeting=original.visible and original.targeting==true
                        and record.visible and record.targeting==true or false
                    break
                end
            end
            e.herd_stats=e.herd_stats or {}
            e.herd_stats.joined=joined
            e.herd_retreat,e.herd_return_trigger=true,nil
            event("herd_disengage",joined)
        end
        if not e.herd_retreat or e.disengaging or self.orphaned or self.release_requested or t>=e.deadline then return end
        local sole, separated, sharing_gap, physical, needs_sighting=isolated_pursuer(e,t)
        e.herd_needs_sighting=needs_sighting
        if not sole then
            if e.herd_sole then
                api.stop()
                e.herd_pull_intent,e.dodge_x,e.dodge_z,e.move_retry=nil,nil,nil,0
                e.herd_sole,e.herd_clear_since=nil,nil
                phase(e,"herd_search","check the previous pursuer before another escape leg")
            end
            local original=e.opponents[e.job and e.job.target_id or e.target_id]
            local all_passive=original and original.visible and not original.dead
            local nearest_partner=math.huge
            for _,r in pairs(e.opponents) do
                if not r.dead and (not r.visible or r.targeting~=false or r.attacking) then all_passive=false end
                if not r.dead and r~=original and original then
                    nearest_partner=math.min(nearest_partner,distance(r.x,r.z,original.x,original.z))
                end
            end
            if all_passive then
                if not e.herd_quiet_since then api.stop(); e.herd_quiet_since=t end
                -- With both targets visibly lost, recover the original hunt
                -- locally. A neutral re-opener honestly begins a new pull.
                if t-e.herd_quiet_since>=1 and (nearest_partner>sharing_radius() or e.job and not e.herd_restarted) then
                    e.herd_retreat,e.herd_quiet_since,e.herd_restarted=nil,nil,true
                    e.target_id,e.prefab,e.opening=original.id,original.prefab,true
                    for _,r in pairs(e.opponents) do if r~=original then r.herd_separated=true end end
                    resume_beefalo(e,original,t)
                    event("herd_reacquire",{target_id=tostring(original.id),already_isolated=nearest_partner>sharing_radius()})
                elseif t-e.herd_quiet_since>3 then e.herd_quiet_done=true end
            else e.herd_quiet_since=nil end
            return
        end
        e.herd_quiet_since=nil
        if e.herd_sole~=sole.id then
            e.herd_sole,e.herd_partner,e.herd_clear_since=sole.id,separated,t
            e.target_id,e.prefab=sole.id,sole.prefab
            e.dodge_x,e.dodge_z,e.move_retry,e.herd_pull_intent=nil,nil,0,nil
            api.stop()
            e.herd_stats.bait={target_id=tostring(sole.id),separated_id=separated and tostring(separated),
                distance=distance(px,pz,sole.x,sole.z),herd_distance=separated and sharing_gap,
                evidence=physical and "observed_stationary_nonpursuit" or "observed_deaggro",world_phase=api.world_phase()}
            event("herd_bait",e.herd_stats.bait)
            phase(e,"herd_bait","one pursuer; bait now while the partner departs")
        end
        local alert=sharing_radius()
        local partner=e.opponents[separated]
        local player_gap=partner and distance(px,pz,partner.x,partner.z) or math.huge
        -- Leave space for the entire night fighting area before dropping the
        -- only mobile torch: a ~9u light radius plus a 4u bait/dodge lane.
        local worksite=api.world_phase()~="day" and partner
        if needs_sighting or sharing_gap<=alert+(physical and 3 or 2)
            or worksite and (player_gap<=alert+13 or sharing_gap<=alert+8) then return end
        for _,record in pairs(e.opponents) do
            if record~=sole and record.prefab=="beefalo" then record.herd_separated=true end
        end
        -- Preserve the observed strike clock. An already recovering chaser may
        -- be punished now; a ready chaser gets one bait, never a blind opener.
        e.herd_retreat,e.herd_clear_since,e.herd_sole=nil,nil,nil
        e.target_id,e.prefab=sole.id,sole.prefab
        e.opening,e.herd_return_trigger=false,"bait"
        e.herd_stats.split={target_id=tostring(sole.id),separated_id=separated and tostring(separated),
            herd_distance=partner and sharing_gap,player_to_partner=partner and player_gap,
            evidence=physical and "observed_stationary_nonpursuit_and_separation" or separated and "observed_deaggro_and_separation" or "other_opponents_dead",world_phase=api.world_phase(),at=t}
        event("herd_split",e.herd_stats.split)
        resume_beefalo(e,sole,t)
    end
    -- Stay on one side through a bishop cast and resume attacking when clear.
    -- A charging rook constrains the stride; an idle rook leaves melee open.
    local function clockwork_flank(e,target,rook_record,knight,casting,vicinity,px,pz,t)
        if e.bishop_cast_at~=target.commit_at then
            e.bishop_cast_at,e.cast_side,e.cast_goal,e.aim_point=target.commit_at,nil,nil,nil
            e.bishop_initial_x,e.bishop_initial_z=px,pz
        end
        local reach=math.max(1,G.ThePlayer.replica.combat:GetAttackRangeWithWeapon()+target.entity:GetPhysicsRadius(0)-0.5)
        local fx,markers={},{}
        local post=target.animation=="atk2_pst" and (target.frame or 0)<19
        local splash=2+G.ThePlayer:GetPhysicsRadius(0)+0.25
        -- Account for Wilson's next approach into melee as well as where he
        -- stands. Once the shot locks, the damaging area stays at a fixed point.
        local close=math.min(3,math.max(0,e.distance-reach))
        local dx,dz=(target.x-px)/math.max(0.01,e.distance),(target.z-pz)/math.max(0.01,e.distance)
        local function in_blast(x,z)
            local along=math.max(0,math.min(close,(x-px)*dx+(z-pz)*dz))
            return distance(px+along*dx,pz+along*dz,x,z)<splash
        end
        for _,entity in ipairs(vicinity) do
            if (entity.prefab=="bishop_targeting_fx" or entity.prefab=="bishop_charge2_fx") and api.visible(entity) then
                local x,_,z=entity.Transform:GetWorldPosition()
                local marker=entity.prefab=="bishop_targeting_fx"
                if marker and not entity.AnimState:IsCurrentAnimation("reticule_pst") then
                    fx[#fx+1]={x=x,z=z,source="tracking_reticle"}
                    markers[#markers+1]=fx[#fx]
                    if in_blast(x,z) then casting=true end
                elseif not marker and entity.AnimState:GetCurrentAnimationFrame()<18 then
                    fx[#fx+1]={x=x,z=z,source="fixed_blast",remaining=(18-entity.AnimState:GetCurrentAnimationFrame())/30}
                    if in_blast(x,z) then casting=true end
                end
            end
        end
        if target.attacking and #markers>0 then e.aim_point=#markers==1 and markers[1] or nil end
        if post and #fx==0 then
            if e.aim_point then
                fx[1]={x=e.aim_point.x,z=e.aim_point.z,source="last_reticle",remaining=(19-target.frame)/30}
                casting=in_blast(e.aim_point.x,e.aim_point.z)
            else
                casting=true -- The cast was already underway on first sight.
            end
        end
        if casting and #fx==0 then fx[1]={x=e.bishop_initial_x or px,z=e.bishop_initial_z or pz,source="cast_origin"} end
        -- Estimate closest approach during the next short stride from each
        -- visible rook's charging heading. An idle rook has no cutting lane.
        local function lane_room(ux,uz)
            local room=math.huge
            for _,r in pairs(e.opponents) do
                if r.visible and not r.dead and profile_for(r).rook and r.animation=="atk" then
                    local dir=r.entity.Transform:GetRotation()*math.pi/180
                    local dx,dz=px-r.x,pz-r.z
                    local vx,vz=ux*6-math.cos(dir)*16,uz*6+math.sin(dir)*16
                    local look=math.max(0,math.min(0.65,-(dx*vx+dz*vz)/math.max(1,vx*vx+vz*vz)))
                    room=math.min(room,math.sqrt((dx+vx*look)^2+(dz+vz*look)^2))
                end
            end
            return room
        end
        local crossing=rook_record and lane_room(0,0)<3
        local avoiding=casting or crossing or knight~=nil
        if avoiding then
            api.release_attack()
            e.swing_at,e.swing_seen=nil,nil
            if knight and e.knight_dodge_at~=knight.commit_at then
                e.knight_dodge_at,e.move_retry=knight.commit_at,0
                phase(e,"evade","clear the knight's strike while staying on the bishop")
            end
        elseif not rook_record or e.distance<=reach+0.15 then
            e.cast_goal=nil
            return false
        end
        local angle=target.entity.Transform:GetRotation()*math.pi/180
        local dx,dz=-math.cos(angle),math.sin(angle)
        if rook_record then
            -- The nearest melee edge is sufficient when the rook is idle.
            local radial=math.max(0.01,e.distance)
            dx,dz=(px-target.x)/radial,(pz-target.z)/radial
        end
        local gx,gz=target.x+dx*reach,target.z+dz*reach
        local gap=distance(px,pz,gx,gz)
        local function blast_room(x,z)
            local room=math.huge
            for _,point in ipairs(fx) do room=math.min(room,distance(x,z,point.x,point.z)) end
            return room
        end
        if not avoiding and gap<0.9 then return false end
        -- The burst starts damaging immediately on release. A destination
        -- outside the ring is useful only if the native walk gets there in time.
        local until_release=math.max(0,(target.commit_at or t)+1-t)
        local until_strike=knight and math.max(0,knight.commit_at+profiles.knight.strike-t-0.12)
        local function impact_room(ux,uz,length,turn_delay)
            local blast,melee=math.huge,math.huge
            for _,point in ipairs(fx) do
                local stride=math.min(length,6*math.max(0,until_release-turn_delay))
                if point.remaining then
                    stride=math.max(0,math.min(length,6*point.remaining,(point.x-px)*ux+(point.z-pz)*uz))
                end
                blast=math.min(blast,distance(px+ux*stride,pz+uz*stride,point.x,point.z))
            end
            if knight then
                local stride=math.min(length,6*until_strike)
                melee=distance(px+ux*stride,pz+uz*stride,knight.x,knight.z)
            end
            return blast,melee
        end
        if t<(e.move_retry or 0) then return true end
        if avoiding and e.cast_goal and G.ThePlayer:HasTag("moving") and not crossing then
            local length=distance(px,pz,e.cast_goal.x,e.cast_goal.z)
            if length>1 and blast_room(e.cast_goal.x,e.cast_goal.z)>=3.4 then
                local blast,melee=impact_room((e.cast_goal.x-px)/length,(e.cast_goal.z-pz)/length,length,0)
                if blast>=splash and melee>=profiles.knight.safe_range then return true end
            end
        end
        local best,lights=nil,api.lights()
        local step=avoiding and 4.5 or math.min(3,gap)
        local radial=math.max(0.1,e.distance)
        local rx,rz=(px-target.x)/radial,(pz-target.z)/radial
        local function stride_clear(ux,uz)
            for _,r in pairs(e.opponents) do
                if r~=target and r.visible and not r.dead and (profile_for(r).knight or profile_for(r).rook)
                    and not clears_point(px,pz,ux,uz,step,r.x,r.z,2) then return false end
            end
            for _,point in ipairs(fx) do
                if point.remaining and not clears_point(px,pz,ux,uz,math.min(step,6*point.remaining),point.x,point.z,splash) then return false end
            end
            return true
        end
        local forward_x,forward_z=1,0
        if rook_record and not casting and not crossing and gap>0 then forward_x,forward_z=(gx-px)/gap,(gz-pz)/gap end
        for i=0,15 do
            local a=i*math.pi/8
            local ux,uz=forward_x*math.cos(a)-forward_z*math.sin(a),forward_z*math.cos(a)+forward_x*math.sin(a)
            local x,z=px+ux*step,pz+uz*step
            local along=math.max(0,math.min(step,(target.x-px)*ux+(target.z-pz)*uz))
            if distance(px+ux*along,pz+uz*along,target.x,target.z)>=math.min(distance(px,pz,target.x,target.z),target.entity:GetPhysicsRadius(0)+0.45)-0.05
                and stride_clear(ux,uz) and ground(px,pz,x,z,lights) then
                local room=blast_room(x,z)
                local tangent=rx*uz-rz*ux
                local side=tangent>=0 and 1 or -1
                -- Follow one side through this cast. The reticle tracks Wilson
                -- before locking, so reversing a dodge can walk into the blast.
                if not casting or not e.cast_side or side==e.cast_side or knight or crossing then
                    local blast,melee=impact_room(ux,uz,step,0.10)
                    local margin=math.min(0,blast-splash,melee-profiles.knight.safe_range)
                    local score=margin*64+math.min(4.4,melee)*5+math.min(4.5,room)*8+math.min(3.5,lane_room(ux,uz))*8-distance(x,z,gx,gz)
                        +(casting and (math.abs(tangent)*4-math.abs(distance(x,z,target.x,target.z)-reach)) or 0)
                        +(casting and side==e.cast_side and 2 or 0)
                    if not best or score>best.score then best={x=x,z=z,score=score,side=side} end
                end
            end
        end
        if not best then return avoiding end
        if not avoiding and distance(best.x,best.z,gx,gz)>=gap-0.15 then return false end
        if not avoiding then api.release_attack() end
        if move(e,best.x,best.z,true,avoiding) then
            event(casting and "bishop_dodge" or crossing and "rook_screen" or knight and "knight_dodge" or "clockwork_approach",{x=best.x,z=best.z,target_id=tostring(target.id),
                side=casting and best.side or nil,warning_source=fx[1] and fx[1].source,warning_x=fx[1] and fx[1].x,warning_z=fx[1] and fx[1].z,
                origin_x=px,origin_z=pz,rook_lane=crossing or nil,knight_id=knight and tostring(knight.id)})
            if avoiding then
                e.cast_side,e.cast_goal=casting and best.side or nil,best
                e.dodges=e.dodges+1
            end
        end
        return true
    end
    local function complete(e)
        if api.recover_backpack then
            local ok, pending = dispatch(e, api.recover_backpack, 7)
            if ok and pending then return end
        end
        for _, light_id in ipairs({e.work_lantern_id or false, e.herd_torch or false}) do
            if light_id and not (e.light_recovered and e.light_recovered[light_id]) then
                local t=api.now()
                e.recover_light_deadline=e.recover_light_deadline or t+10
                if not api.recover_light(e,light_id) then
                    if t<e.recover_light_deadline then return end
                    event("combat_light_left",{target_id=tostring(light_id)})
                else
                    event("combat_light_recovered",{target_id=tostring(light_id)})
                end
                e.light_recovered=e.light_recovered or {}
                e.light_recovered[light_id]=true
                e.recover_light_deadline,e.light_pickup_at=nil,nil
            end
        end
        if e.shadow_kill and api.recover_fuel then
            local before = e.fuel_picked or 0
            local finished = api.recover_fuel(e)
            if (e.fuel_picked or 0)>before then event("nightmarefuel_picked",{gained=e.fuel_picked-before}) end
            if not finished then return end
        end
        local killed = e.opponents[e.job and e.job.target_id or e.target_id]
        local outcome = killed and killed.dead and not e.disengaging and "killed" or "disengaged"
        event("encounter_clear", {outcome=outcome})
        self.encounter = nil
        api.stop()
        local released = self.orphaned or self.release_requested
        api.complete(e, outcome, released)
        if released then self.owner_id, self.orphaned, self.release_requested = nil,false,nil end
        api.sync()
    end
    local function bishop_warning(mob)
        return mob.prefab=="bishop_targeting_fx" and not mob.AnimState:IsCurrentAnimation("reticule_pst")
            or mob.prefab=="bishop_charge2_fx" and mob.AnimState:GetCurrentAnimationFrame()<18
    end
    local function abandon_passage(e, bishop_id)
        local x,z=api.travel_goal()
        e.clockwork_escape,e.lost_passage=true,true
        event("clockwork_passage_abandoned",{x=x,z=z,target_id=tostring(bishop_id)})
    end
    -- A short dodge between clicks can leave the next walk waiting on the
    -- bridge. Return to guarded travel in the recovery window, without
    -- claiming deaggro or accepting the queued command as completed.
    local function rejoin_passage(e, vicinity, player, t)
        if not e.clockwork_escape or e.job or e.policy_hunt or e.lost_passage or e.dodges==0
            or not self.owner_id or self.orphaned or self.release_requested
            or e.escape_refuel_pending or e.work_lantern_id or e.herd_torch or e.shadow_kill
            or not G.TheWorld.HasTag or not G.TheWorld:HasTag("cave")
            or not api.disposition
            or not api.lantern_ready() or player:HasTag("busy") or player.components.playercontroller:IsBusy() then return false end
        local waiting=e.waiting_walk
        if not api.ordinary_walk() and (not waiting or waiting.expires<=t) then return false end
        local gx,gz=api.travel_goal()
        if not gx then gx,gz=waiting.x,waiting.z end
        local px,_,pz=player.Transform:GetWorldPosition()
        if distance(px,pz,gx,gz)>64 then return false end
        local clearance=self.route and (self.route.flank_count or 0)>=6 and 12 or 4
        for _, r in pairs(e.opponents) do
            if r.prefab~="rook_nightmare" and r.prefab~="bishop_nightmare" and r.prefab~="knight_nightmare" then return false end
            if r.visible and not r.dead then
                local flag, reason=api.disposition(r.entity)
                if r.prefab=="bishop_nightmare" and r.targeting and api.ordinary_walk()
                    and player.replica.health:GetCurrent()<e.health_before and player:GetDistanceSqToInst(r.entity)<18^2 then
                    abandon_passage(e,r.id)
                    return false
                end
                if r.attack_animation or player:GetDistanceSqToInst(r.entity)<clearance^2
                    or flag~="ignore" or reason~="ordinary passage"
                    or r.prefab=="rook_nightmare" and not api.rook_passage_allowed(r.entity) then return false end
            end
        end
        for _, mob in ipairs(vicinity) do
            if bishop_warning(mob) and api.visible(mob) and player:GetDistanceSqToInst(mob)<7^2 then return false end
        end
        event("clockwork_passage_resumed",{target_id=tostring(e.target_id)})
        self.encounter=nil
        local route=self.route
        if route then
            -- Discard the pre-dodge heading, not the record of how far
            -- this same command has actually advanced.
            route.leg,route.dx,route.dz,route.maneuver,route.limiter=nil,nil,nil,"continue",nil
            local x,_,z=player.Transform:GetWorldPosition()
            route.px,route.pz=x,z
        end
        api.complete(e,"passage",false)
        api.sync()
        return true
    end
    local function dropper_pack(e)
        if not e.spider_escape or not G.TheWorld.HasTag or not G.TheWorld:HasTag("cave") then return false end
        local count = 0
        for _, record in pairs(e.opponents) do
            if not record.dead and not record.escaped_sighting then
                if record.prefab ~= "spider_dropper" then return false end
                if record.visible and record.targeting then count = count + 1 end
            end
        end
        return count >= 2
    end
    local function escape_avoidance(e, mobs, vicinity)
        local player, t = G.ThePlayer, api.now()
        local px, _, pz = player.Transform:GetWorldPosition()
        if not e.escape_dx then
            local x, z, count = 0, 0, 0
            for _, record in pairs(e.opponents) do
                if e.avoidance_prefabs[record.prefab] and not record.dead and not record.escaped_sighting then
                    x, z, count = x + record.x, z + record.z, count + 1
                end
            end
            local dx, dz = px - x / math.max(1, count), pz - z / math.max(1, count)
            local length = math.sqrt(dx * dx + dz * dz)
            if length < 0.01 then dx, dz, length = 1, 0, 1 end
            e.escape_dx, e.escape_dz = dx / length, dz / length
            e.dodge_x, e.dodge_z, e.move_retry = nil, nil, 0
            api.stop()
            event("avoidance_escape", {reason = "Run outward until observed deaggro and clearance"})
        end
        e.disengaging = true
        local clear, nearest = true, nil
        local calm = G.TheWorld.state and G.TheWorld.state.nightmarephase == "calm"
        for _, record in pairs(e.opponents) do
            if not record.dead and not record.escaped_sighting then
                local range = distance(px, pz, record.x, record.z)
                if calm and record.prefab == "monkey" and (not record.visible
                    or not record.nightmare_monkey and record.targeting == false and not record.attacking) then
                    -- Ordinary followers can stay close indefinitely. A new
                    -- sighting refreshes the record before the next check.
                    record.escaped_sighting = true
                elseif not record.visible and range >= 35 then
                    -- Looping back during a different pursuit is not a new sighting.
                    -- Keep the record so the next visible update can rearm it.
                    record.escaped_sighting = true
                else
                    nearest = nearest and math.min(nearest, range) or range
                    if not record.visible or record.targeting ~= false or record.attacking
                        or range < (e.clockwork_escape and 22 or 12) then clear = false end
                end
            end
        end
        e.distance = nearest
        if clear then
            if not e.clear_since then e.clear_since = t; phase(e, "clearance", "observed deaggro or distant last sighting") end
            if t - e.clear_since >= 2 then complete(e); return end
        else
            e.clear_since = nil
            phase(e, "disengage", "avoidance_escape")
        end
        local health = player.replica.health:GetCurrent()
        if health < e.health then event("damage", {health_before=e.health, health=health, phase=e.phase}) end
        e.health = health
        if t >= (e.light_retry or 0) then dispatch(e, api.light); e.light_retry = t + 0.5 end
        if player.components.playercontroller:IsBusy() or player:HasTag("busy") then return end
        if e.dodge_x then
            local ahead = (e.dodge_x - px) * e.escape_dx + (e.dodge_z - pz) * e.escape_dz
            local safe, gap, ending, initial = api.clearance(mobs, px, pz, e.dodge_x, e.dodge_z)
            local flank_clear = e.escape_flank and gap >= math.min(0.65, initial) and ending >= 1.5
            if distance(px, pz, e.dodge_x, e.dodge_z) < 0.8 or ahead < -0.1
                or not (safe or flank_clear)
                or web_crossing_revealed(e, t)
                or e.monkey_group and #e.monkey_group > 1 and not ground(px,pz,e.dodge_x,e.dodge_z,api.lights(),true,e.pinned) then
                e.dodge_x, e.dodge_z = nil, nil
            elseif distance(px, pz, e.progress_x, e.progress_z) > 0.25 then
                e.progress_x, e.progress_z, e.progress_at = px, pz, t
            elseif t - e.progress_at > 1.2 then
                local dx, dz = e.dodge_x-px, e.dodge_z-pz
                local length = distance(px, pz, e.dodge_x, e.dodge_z)
                local stalls = e.avoidance_stalls or {}
                stalls[#stalls+1] = {x=px, z=pz, dx=dx/length, dz=dz/length}
                if #stalls > 8 then table.remove(stalls, 1) end
                e.avoidance_stalls = stalls
                e.dodge_x, e.dodge_z = nil, nil
                event("route_replan", {reason = "Avoidance escape stopped making progress"})
            end
        end
        if not e.dodge_x then
            if t < (e.escape_route_retry or 0) then return end
            local best, lights = nil, api.lights()
            local group_escape = e.avoidance_prefabs.monkey or e.avoidance_prefabs.merm or e.beak_escape or e.clockwork_escape or e.spider_escape
                or e.avoidance_prefabs.crawlingnightmare or e.avoidance_prefabs.nightmarebeak or e.avoidance_prefabs.ruinsnightmare
            local fissures = api.active_fissures(px, pz, vicinity)
            local obstructed = api.escape_obstruction(px, pz, vicinity)
            local gx, gz
            if not e.lost_passage and self.owner_id and not self.orphaned and not self.release_requested then
                if api.travel_goal then gx,gz=api.travel_goal() end
                -- A command still waiting for defense can guide the ranking of
                -- safe local legs. It is never issued by the encounter loop.
                local waiting=e.waiting_walk
                if not gx and waiting and waiting.expires>t then gx,gz=waiting.x,waiting.z end
            end
            local function stalled_heading(dx, dz)
                for _, stall in ipairs(e.avoidance_stalls or {}) do
                    if distance(px, pz, stall.x, stall.z) < 4 and dx*stall.dx+dz*stall.dz > math.cos(math.pi/8)+0.001 then
                        return true
                    end
                end
                return false
            end
            local function route_bias(x, z)
                local progress = gx and (distance(px,pz,gx,gz)-distance(x,z,gx,gz))*1.2 or 0
                return progress-fissure_penalty(fissures,px,pz,x,z)
            end
            for _, radius in ipairs({8, 12}) do
                for _, turn in ipairs({0, 1, -1, 2, -2, 3, -3, 4, -4}) do
                    local angle = turn * math.pi / 8
                    local dx = e.escape_dx * math.cos(angle) - e.escape_dz * math.sin(angle)
                    local dz = e.escape_dx * math.sin(angle) + e.escape_dz * math.cos(angle)
                    local x, z = px + dx * radius, pz + dz * radius
                    if not stalled_heading(dx, dz) and not obstructed(x, z) and ground(px, pz, x, z, lights, true) then
                        local safe, gap, ending = api.clearance(mobs, px, pz, x, z)
                        if safe then
                            -- Leave room to turn before a pursuing group can close off the shore.
                            local room = group_escape and api.room(x, z) or 0
                            local webbed = api.escape_webbed and api.escape_webbed(x, z) or false
                            local score = math.cos(angle) * radius * 2 + math.min(20, ending) + math.min(8, gap) + room * 3
                                + route_bias(x,z)
                            local option = {x=x, z=z, score=score, webbed=webbed, heading_x=dx, heading_z=dz}
                            if prefer_route(option,best) then best = option end
                        end
                    end
                end
            end
            if not best or best.webbed then
                -- A shore pocket may have its only exit behind the initial
                -- heading. Find a short revealed leg with room to turn inland.
                local flank, rim
                local function search_turns(radii, dry_flank_only)
                    for turn = 0, 15 do
                        local angle = turn * math.pi / 8
                        local dx, dz = math.cos(angle), math.sin(angle)
                        for _, radius in ipairs(radii) do
                            local x, z = px + dx * radius, pz + dz * radius
                            local stalled = stalled_heading(dx, dz) or obstructed(x, z)
                            local strict = not stalled and ground(px,pz,x,z,lights,true)
                            if strict or radius==4 and not stalled and not best and not flank and e.monkey_group and #e.monkey_group > 1
                                and ground(px,pz,x,z,lights,true,true) then
                                local safe, gap, ending, initial = api.clearance(mobs, px, pz, x, z)
                                local room = api.room(x, z)
                                local webbed = api.escape_webbed and api.escape_webbed(x, z, dry_flank_only) or false
                                local score = room * 3 + math.min(8, ending) + math.min(3, gap) + route_bias(x,z)
                                local option = {x=x, z=z, score=score, dx=dx, dz=dz, webbed=webbed}
                                if strict then
                                    if not dry_flank_only and safe and prefer_route(option,best) then best = option end
                                    if (not dry_flank_only or not webbed) and room >= 3
                                        and gap >= math.min(0.65, initial) and ending >= math.max(1.5, initial + 0.25)
                                        and prefer_route(option,flank) then flank = option end
                                elseif safe and not webbed and room >= 3 and ending >= math.max(1.5,initial + 0.25)
                                    and prefer_route(option,rim) then
                                    -- Only a short dry leg away from the nearest threat.
                                    -- Distant pursuers can close a little as Wilson turns.
                                    rim = option
                                end
                            end
                        end
                    end
                end
                search_turns({4, 2}, false)
                -- On a narrow lip both short landings can end beside a dropper.
                -- Check for a dry exit beyond the pack before it closes the gap.
                if not best and not flank and not rim and api.escape_webbed and dropper_pack(e) then
                    search_turns({8}, true)
                end
                if not best and flank then best = flank; best.flank = true end
                if not best and rim then best = rim; best.pinned = true end
                if best and best.dx then
                    e.escape_dx, e.escape_dz = best.dx, best.dz
                    event(e.spider_escape and "spider_escape_turn" or e.avoidance_prefabs.monkey and "shadow_monkey_escape_turn"
                        or e.avoidance_prefabs.slurper and "slurper_escape_turn"
                        or e.avoidance_prefabs.worm and "worm_escape_turn"
                        or e.avoidance_prefabs.bunnyman and "bunnyman_escape_turn"
                        or e.avoidance_prefabs.bat and "bat_escape_turn"
                        or e.beak_escape and "beak_escape_turn"
                        or e.clockwork_escape and "clockwork_escape_turn"
                        or e.avoidance_prefabs.killerbee and "bee_escape_turn"
                        or "avoidance_escape_turn", {x=best.x, z=best.z, flank=best.flank})
                end
            end
            if not best then
                e.last_error = "No revealed safe outward escape route; retain avoidance and retry"
                e.escape_route_retry = t + 0.3
                return
            end
            -- Preserve the turn around a cliff. With the original heading
            -- both opposite tangents would remain equally eligible forever.
            if group_escape and best.heading_x then
                e.escape_dx, e.escape_dz = best.heading_x, best.heading_z
            end
            e.last_error = nil
            e.dodge_x, e.dodge_z, e.progress_x, e.progress_z, e.progress_at = best.x, best.z, px, pz, t
            e.route_uses_web, e.web_check_at = best.webbed, t + 0.25
            e.escape_flank = best.flank
            e.pinned = best.pinned
            e.dodges, e.move_retry = e.dodges + 1, 0
            event("avoidance_route", {x=best.x, z=best.z, webbed=best.webbed, pinned=best.pinned})
        end
        if not player:HasTag("moving") then
            if move(e, e.dodge_x, e.dodge_z, true) then e.dodge_resumes = e.dodge_resumes + 1 end
        elseif e.move_x ~= e.dodge_x or e.move_z ~= e.dodge_z then move(e, e.dodge_x, e.dodge_z, true) end
    end
    local function resume_after_separation(e, reason)
        for _ in pairs(e.avoidance_prefabs) do return false end
        api.stop()
        e.avoidance, e.disengaging = false, false
        e.escape_dx, e.escape_dz, e.dodge_x, e.dodge_z = nil, nil, nil, nil
        phase(e,"bait",reason)
        return true
    end
    local function evade_falling_debris(px, pz, t)
        if not api.falling_hazards then return false end
        if not self.floor_sample or t >= self.floor_sample.until_time then
            self.floor_sample = {hazards=api.falling_hazards(px, pz), until_time=t + 0.1}
        end
        local escape, exposed, pending = self.floor_escape, false, false
        local hazards = self.floor_sample.hazards
        for _, hazard in ipairs(hazards) do
            if distance(px, pz, hazard.x, hazard.z) < hazard.radius + 0.45 then
                if not escape then
                    escape = {started=t, next_try=t, warnings={}}
                    self.floor_escape = escape
                    api.stop()
                    event("debris_warning", {prefab=hazard.prefab, x=hazard.x, z=hazard.z})
                end
                escape.warnings[hazard.id] = true
                exposed = true
            end
            if escape and escape.warnings[hazard.id] then pending = true end
        end
        if not escape then return false end
        if not pending then
            self.floor_escape = nil
            api.stop()
            local elapsed = t - escape.started
            if self.encounter then
                self.encounter.deadline = self.encounter.deadline + elapsed
                self.encounter.dodge_x, self.encounter.dodge_z = nil, nil
            end
            api.extend(elapsed)
            event("debris_clear")
            return false
        end
        if not exposed or t < escape.next_try then return true end
        escape.next_try = t + 0.35
        local lights, best = api.lights(), nil
        for turn = 0, 11 do
            local angle = turn * math.pi / 6
            local x, z = px + 5 * math.cos(angle), pz + 5 * math.sin(angle)
            local clearance = math.huge
            for _, hazard in ipairs(hazards) do
                clearance = math.min(clearance, distance(x, z, hazard.x, hazard.z) - hazard.radius)
            end
            if clearance >= 0.75 and (not best or clearance > best.clearance)
                and ground(px, pz, x, z, lights, true) then best = {x=x, z=z, clearance=clearance} end
        end
        if best then
            local ok = pcall(api.move, best.x, best.z, true)
            if ok then event("debris_dodge", {x=best.x, z=best.z}) end
        else
            pcall(api.light)
        end
        return true
    end
    -- A held lantern can clear a single shadow already in reach. Don't pursue the
    -- target or count its disappearance as a kill. Observe before resuming travel.
    local function lantern_strike(vicinity, player, limiter, t)
        if not api.lantern_ready or not api.lantern_ready() or player:HasTag("attack")
            or player.components.playercontroller:IsBusy() or player.replica.combat:InCooldown() or api.safety() then return false end
        local candidate
        for _,mob in ipairs(vicinity) do
            if mob~=player and api.visible(mob) and not mob:HasTag("isdead") then
                local flag,reason=api.disposition(mob)
                local locked=targeting(mob,player)
                local profile=profiles[mob.prefab]
                local gap=player:GetDistanceSqToInst(mob)
                if profile and profile.shadow and gap<=12^2 and player.replica.combat:CanTarget(mob)
                    and (locked or mob:HostileToPlayerTest(player)) then
                    if candidate or mob:HasTag("attack") or limiter and mob.GUID~=limiter.id then return false end
                    local anim=cue(mob)
                    local reach=player.replica.combat:GetAttackRangeWithWeapon()+mob:GetPhysicsRadius(0)-0.25
                    if gap>reach^2 or anim=="appear" or anim=="disappear" or anim=="atk_pre" or anim=="atk" then return false end
                    if flag=="hostile" and (reason~="targetable sanity nightmare" or api.ready_shadows(api.weapon(true))) then return false end
                    candidate=mob
                elseif gap<=12^2 and (locked or mob:HasTag("attack") or flag=="safe"
                    or mob.prefab=="bishop_targeting_fx" or mob.prefab=="bishop_charge2_fx") then return false end
            end
        end
        if not candidate or candidate.GUID==self.last_lantern_target then return false end
        local x,_,z=candidate.Transform:GetWorldPosition()
        api.attack(candidate)
        self.last_lantern_target=candidate.GUID
        self.lantern_hit={id=candidate.GUID,prefab=candidate.prefab,x=x,z=z,until_time=t+1.0}
        event("lantern_clearance_requested",{target_id=tostring(candidate.GUID)})
        return true
    end

    -- Compare the click already in flight and its possible replacements against
    -- the same observed group. Only the winning change reaches the controller.
    local function shadow_pack(count, beaks, cave)
        return count>=3 or cave and beaks>=2
    end
    local function stage_walk(vicinity, player, px, pz, t)
        local gx, gz = api.travel_goal()
        if not gx then self.route=nil; return false end
        local id = api.active_id()
        local route = self.route
        if not route or route.id ~= id then
            route = {id=id, waypoint={x=gx,z=gz}, px=px,pz=pz, rejected={}, maneuver="continue"}
            self.route=route
        end
        -- A native hit reaction can lock input between a blocked leg and its
        -- replacement. Retain the current goal until we can actually issue it.
        if player.components.playercontroller:IsBusy() or player:HasTag("busy") then
            if route.maneuver=="continue" and not route.leg then route.resume_after_busy=true end
            return true
        end
        local resume_after_busy=route.resume_after_busy and not player:HasTag("moving")
        route.resume_after_busy=nil
        local dx,dz = px-route.px,pz-route.pz
        local step = distance(0,0,dx,dz)
        if step>0.05 and step<4 and not route.leg then route.dx,route.dz=dx/step,dz/step end
        route.px,route.pz=px,pz
        local length = distance(px,pz,gx,gz)
        -- Productive successive flanks can follow a long group or the edge of a shore.
        -- Bound only the legs that fail to improve on the closest witnessed landing.
        if not route.closest or length+0.5<route.closest then
            route.closest,route.flank_count,route.progress_at=length,0,t
            route.health=player.replica.health:GetCurrent()
        end
        if length<0.65 then route.leg=nil; route.maneuver="continue"; return true end
        local hx,hz = route.dx or (gx-px)/length, route.dz or (gz-pz)/length
        local hazards, sane, hard, foes = {},0,false,{}
        local shadows, beaks, bishop_pursuer=0,0,nil
        for _, mob in ipairs(vicinity) do
            if mob~=player and api.visible(mob) and not mob:HasTag("isdead") then
                local profile=profiles[mob.prefab] or {}
                local flag,reason=api.disposition(mob)
                if bishop_warning(mob) then
                    local x,_,z=mob.Transform:GetWorldPosition()
                    hazards[#hazards+1]={x=x,z=z,radius=4,id=mob.GUID,prefab=mob.prefab}
                end
                local locked=targeting(mob,player)
                local attacking=mob:HasTag("attack") or locked and threat(mob,player)
                    and (profile.knight or profile.rook or profile.worm or profile.slurper) and cue(mob)~="idle"
                local gap=math.sqrt(player:GetDistanceSqToInst(mob))
                if locked and mob.prefab=="bishop_nightmare" and gap<18 and reason=="ordinary passage"
                    and flag=="ignore" and (not bishop_pursuer or mob.GUID<bishop_pursuer.GUID) then
                    bishop_pursuer=mob
                end
                local anim,frame
                if locked and (profile.rook or profile.slurper or mob.prefab=="pigman") then
                    anim,frame=cue(mob,mob.prefab=="pigman" and mob:HasTag("monster"))
                end
                local passing_rook = locked and flag=="ignore" and profile.rook and cave_rook_travel(mob)
                local charge = (profile.rook and anim=="paw_loop" or passing_rook and anim=="atk"
                    or profile.slurper and slurper_strike_window(anim,frame)
                    or anim=="were_atk_pre" or anim=="were_atk")
                if locked and charge and gap<14 and gap>0.01 then
                    -- Stage the committed path toward Wilson as well as the attacker's current footprint.
                    local x,_,z=mob.Transform:GetWorldPosition()
                    local angle=mob.Transform:GetRotation()*math.pi/180
                    local vx,vz=math.cos(angle),-math.sin(angle)
                    for offset=2,10,2 do
                        hazards[#hazards+1]={x=x+offset*vx,z=z+offset*vz,radius=passing_rook and 3 or 2.5,
                            id=mob.GUID,prefab=mob.prefab,passing_rook=passing_rook}
                    end
                end
                if mob.prefab=="ruinsnightmare" and locked and gap<=18 then
                    shadows=shadows+1
                elseif profile.shadow and gap<=18 then
                    local hostile=flag=="hostile" and (locked or mob:HostileToPlayerTest(player)) and player.replica.combat:CanTarget(mob)
                    if hostile then sane=sane+1 end
                    if hostile or locked then shadows=shadows+1 end
                    if locked and profile==fast_shadow then beaks=beaks+1 end
                end
                if flag=="safe" or locked or attacking then
                    local x,_,z=mob.Transform:GetWorldPosition()
                    local radius = passing_rook and 4.5 or flag=="safe" and 12 or attacking and (profile.rook and 13 or profile.bishop and 12 or 4.5) or 1.5
                    hazards[#hazards+1]={x=x,z=z,radius=radius,id=mob.GUID,prefab=mob.prefab,passing_rook=passing_rook}
                    if locked then foes[#foes+1]=mob end
                end
                if reason=="prefab override" or reason=="target override" then
                    if flag=="hostile" and not self.attempted_hunts[mob.GUID] and gap<=8 and mob.prefab~="minotaur" and not mob:HasTag("noattack")
                        and api.ready_attack(mob) then hard=true end
                end
            end
        end
        local cave=G.TheWorld.HasTag and G.TheWorld:HasTag("cave")
        local pack=shadow_pack(cave and shadows or sane,beaks,cave)
        if not pack and sane>0 and api.ready_shadows(api.weapon(true)) then
            hard=true
        elseif pack or sane>0 then
            for _, h in ipairs(hazards) do if (profiles[h.prefab] or {}).shadow or h.prefab=="ruinsnightmare" then h.radius=12 end end
        end
        if #foes>=2 then
            for _,h in ipairs(hazards) do
                -- In transit use a rook's body and projected charge lane. Inflating
                -- every point on that lane to aggro range can close both exits.
                if (profiles[h.prefab] or {}).rook and not h.passing_rook or h.prefab=="monkey"
                    or #foes>=4 and spiders_to_pass[h.prefab] then h.radius=12 end
            end
        end
        local under_fire=cave and bishop_pursuer and not hard and api.ordinary_walk() and api.lantern_ready()
        local sites=api.active_fissures(px,pz,vicinity)
        if under_fire then
            -- At a chasm the only path out of range can cross the buffer
            -- around a spawn site. Keep actual creatures and blast markers
            -- as hard constraints. Do not resume a losing click after a dodge.
            if route.flank_count>=6 or t-route.progress_at>=1.5 and player.replica.health:GetCurrent()<route.health then
                local e=begin(bishop_pursuer,nil)
                abandon_passage(e,bishop_pursuer.GUID)
                return true
            end
        else
            for _,f in ipairs(sites) do
                hazards[#hazards+1]={x=f.x,z=f.z,radius=10,id=0,prefab="active nightmare site"}
            end
        end
        local function limiting(x,z)
            local vx,vz=x-px,z-pz
            local d2=math.max(0.001,vx*vx+vz*vz)
            local worst,deficit
            for _,h in ipairs(hazards) do
                local along=math.max(0,math.min(1,((h.x-px)*vx+(h.z-pz)*vz)/d2))
                local start=distance(px,pz,h.x,h.z)
                local gap=distance(px+along*vx,pz+along*vz,h.x,h.z)
                local loss=math.min(start,h.radius)-gap
                if start<h.radius and distance(x,z,h.x,h.z)<=start+0.05 then loss=math.max(loss,0.1) end
                if loss>0.025 and (not deficit or loss>deficit or loss==deficit and h.id<worst.id) then worst,deficit=h,loss end
            end
            return worst
        end
        local horizon=math.min(length,5)
        local ahead=limiting(px+hx*horizon,pz+hz*horizon)
        local leg=route.leg
        if leg then
            if distance(px,pz,leg.x,leg.z)+0.2 < distance(leg.px,leg.pz,leg.x,leg.z) then
                leg.px,leg.pz,leg.progress=px,pz,t
            end
            if t-leg.progress>1.2 then
                route.rejected[#route.rejected+1]={x=px,z=pz,dx=leg.dx,dz=leg.dz}
                if #route.rejected>8 then table.remove(route.rejected,1) end
            elseif distance(px,pz,leg.x,leg.z)>0.6 and not limiting(leg.x,leg.z)
                and ground(px,pz,leg.x,leg.z,api.lights(),true) and not api.escape_webbed(leg.x,leg.z) then return true end
            route.leg=nil
            hx,hz=(gx-px)/length,(gz-pz)/length
            route.dx,route.dz=nil,nil
            ahead=limiting(px+hx*horizon,pz+hz*horizon)
        end
        if not ahead then
            if not hard and (leg or resume_after_busy or route.maneuver=="blocked" or route.maneuver=="lantern_strike") then
                api.resume_walk()
                route.changed_at=t
                if resume_after_busy then event("passage_resumed_after_busy",{x=gx,z=gz}) end
            end
            route.maneuver,route.limiter="continue",nil
            return not hard
        end
        if not leg and lantern_strike(vicinity,player,ahead,t) then
            route.maneuver,route.limiter="lantern_strike",ahead.prefab
            return true
        end
        local lights=api.lights()
        local best,score
        for _,turn in ipairs({1,-1,2,-2,3,-3,4}) do
            local a=turn*math.pi/4
            local vx,vz=hx*math.cos(a)-hz*math.sin(a),hx*math.sin(a)+hz*math.cos(a)
            local x,z=px+vx*4,pz+vz*4
            local allowed=true
            for _,old in ipairs(route.rejected) do
                if distance(px,pz,old.x,old.z)<3 and vx*old.dx+vz*old.dz>0.91 then allowed=false end
            end
            if allowed and not limiting(x,z) and ground(px,pz,x,z,lights,true)
                and not api.escape_webbed(x,z) then
                local rank=length-distance(x,z,gx,gz)
                if under_fire then rank=rank-math.min(1.5,0.05*fissure_penalty(sites,px,pz,x,z)) end
                if not score or rank>score then score=rank; best={x=x,z=z,px=px,pz=pz,dx=vx,dz=vz,progress=t} end
            end
        end
        route.limiter=ahead.prefab
        if best and (not route.flank_count or route.flank_count<6) then
            route.flank_count=(route.flank_count or 0)+1
            route.leg,route.maneuver,route.changed_at=best,"flank",t
            api.move(best.x,best.z)
        elseif #foes>0 then
            route.maneuver="separate"
            local nearest
            for _,mob in ipairs(foes) do
                if not nearest or player:GetDistanceSqToInst(mob)<player:GetDistanceSqToInst(nearest)
                    or player:GetDistanceSqToInst(mob)==player:GetDistanceSqToInst(nearest) and mob.GUID<nearest.GUID then nearest=mob end
            end
            local e=begin(nearest,nil)
            -- A passive passing rook normally releases its dodge immediately.
            -- After six fruitless flanks that would repeat the blocked walk.
            if route.flank_count>=6 and (e.rook_passage or e.knight_passage) then
                e.avoidance,e.disengaging,e.clockwork_escape=true,true,true
                e.avoidance_prefabs[nearest.prefab]=true
            end
            return true
        else
            route.stalled=#foes==0 and route.flank_count>=6
            if route.maneuver~="blocked" then api.blocked_walk(ahead.prefab); route.changed_at=t end
            route.maneuver="blocked"
        end
        return true
    end

    function self:update()
        if not self.owner_id and not self.armed and not self.encounter then return end
        if api.lifecycle() ~= "in_game" then self:cancel("Player left the active world", "failed"); return end
        local player, t = G.ThePlayer, api.now()
        if self.player and self.player ~= player or self.world and self.world ~= G.TheWorld then
            self:cancel("Player or world changed", "failed"); return
        end
        self.player,self.world = player,G.TheWorld
        self.armed = self.armed or self.owner_id ~= nil and self.keep_defense and not self.orphaned
        local ui = api.paused()
        if ui then
            if not self.paused then self.paused_at=t; self.paused=true; api.stop(); event("ui_paused") end
            return
        elseif self.paused then
            local elapsed=t-self.paused_at
            self.paused=false
            if self.encounter then self.encounter.deadline=self.encounter.deadline+elapsed end
            api.extend(elapsed)
            event("ui_resumed")
        end
        if player.replica.health:GetCurrent() <= 0 then self:cancel("Player has no health", "failed"); return end
        local px,_,pz = player.Transform:GetWorldPosition()
        local trial = self.encounter
        if trial and trial.trial_recovery then
            local cooldown = player.replica.combat:InCooldown()
            if trial.trial_cooldown and not cooldown then
                event("native_cooldown_released", {swing_id=trial.attempts, hand=api.trial_weapon(), guard_until=trial.next_attack,
                    attacking=player:HasTag("attack")})
            end
            trial.trial_cooldown = cooldown
            if trial.trial_swap_id then
                local hand=api.trial_weapon()
                if hand and hand.id==trial.trial_swap_id then
                    event("recovery_swap_observed", {swing_id=trial.trial_swap_swing, hand=hand})
                    trial.trial_swap_id=nil
                end
            end
            local step=trial.trial_step
            if step then
                local displacement=distance(px,pz,step.x,step.z)
                if displacement>=0.1 or t-step.at>=0.35 then
                    event("recovery_step_observed", {swing_id=step.swing_id, x=px, z=pz, displacement=displacement,
                        moving=player:HasTag("moving")})
                    trial.trial_step=nil
                end
            end
        end
        if evade_falling_debris(px, pz, t) then return end
        local previous=self.last_lantern_target and G.Ents[self.last_lantern_target]
        if previous and api.visible(previous) and player:GetDistanceSqToInst(previous)>5^2 then
            self.cleared_shadow,self.last_lantern_target=previous.GUID,nil
        end
        local hit=self.lantern_hit
        if hit then
            local target=G.Ents[hit.id]
            local visible=target and target:IsValid() and api.visible(target)
            local relocated=false
            if visible then
                local x,_,z=target.Transform:GetWorldPosition()
                relocated=distance(x,z,hit.x,hit.z)>2
            end
            if not relocated and visible and not target:HasTag("isdead") and not target:HasTag("attack")
                and api.lantern_ready() and not api.safety() and t<hit.until_time then return end
            self.lantern_hit=nil
            event("lantern_clearance_observed",{target_id=tostring(hit.id),relocated=relocated,visible=not not visible})
        end
        local e, vicinity = self.encounter, nil
        if not e then
            if t < (self.scan_at or 0) then return end
            self.scan_at = t + 0.1
            vicinity=api.nearby()
            for id in pairs(self.attempted_hunts) do
                local mob=G.Ents[id]
                if not mob or not api.visible(mob) or mob:HasTag("isdead") or not api.disposition or api.disposition(mob)~="hostile" then
                    self.attempted_hunts[id]=nil
                end
            end
            if api.disposition and stage_walk(vicinity,player,px,pz,t) then return end
            if api.lantern_ready and not self.route and not api.active_id() and not player:HasTag("moving") and lantern_strike(vicinity,player,nil,t) then return end
            local chosen, best_rank, best_gap
            for _,mob in ipairs(vicinity) do
                if mob~=player and api.visible(mob) and not mob:HasTag("isdead") then
                    local flag,reason
                    if api.disposition then flag,reason=api.disposition(mob) end
                    local gap=player:GetDistanceSqToInst(mob)
                    local requested=flag=="hostile" and (reason=="target override" or reason=="prefab override")
                        and not self.attempted_hunts[mob.GUID] and gap<=8^2 and mob.prefab~="minotaur" and api.ready_attack(mob)
                    -- A displaced shadow can still target Wilson. Allow the next
                    -- waypoint while it is out of reach, then reassess its approach.
                    local clear = self.cleared_shadow==mob.GUID and flag~="hostile" and gap>5^2 and not mob:HasTag("attack")
                    if not clear and (requested or threat(mob,player) or flag=="safe" and gap<12^2) then
                        local rank=mob:HasTag("attack") and 0 or flag=="safe" and 1 or mob.prefab=="terrorbeak" and 2 or 3
                        if not chosen or rank<best_rank or rank==best_rank and (gap<best_gap or gap==best_gap and mob.GUID<chosen.GUID) then
                            chosen,best_rank,best_gap=mob,rank,gap
                        end
                    end
                end
            end
            if chosen then e=begin(chosen,nil) end
            if not e then return end
        end
        local primary = G.Ents[e.target_id]
        local short_hunt = e.policy_hunt or e.job and e.job.short_hunt
        local obscured = short_hunt and (not primary or not api.visible(primary) or primary:HasTag("noattack"))
        if short_hunt and e.prefab=="mole" and obscured and not e.disengaging and t<e.deadline then
            e.mole_burrow_since=e.mole_burrow_since or t
            local last=e.opponents[e.target_id]
            if last and not last.dead and not (primary and primary:HasTag("isdead"))
                and t-e.mole_burrow_since<5 and distance(px,pz,last.x,last.z)<=8 and not api.safety() then
                vicinity=vicinity or api.nearby()
                local unsafe=false
                for _,mob in ipairs(vicinity) do
                    if mob~=player and mob~=primary and api.visible(mob) and player:GetDistanceSqToInst(mob)<10^2
                        and threat(mob,player) then unsafe=true; break end
                end
                if not unsafe then
                    if e.phase~="reacquire" then
                        api.stop()
                        e.swing_at,e.swing_seen,e.swing_target_id=nil,false,nil
                        phase(e,"reacquire","wait for the same mole to surface inside the short hunt")
                    end
                    return
                end
            end
        elseif short_hunt and e.prefab=="mole" and e.phase=="reacquire" and not obscured then
            e.mole_burrow_since=nil
            phase(e,"approach","the same mole surfaced again")
        end
        if short_hunt and (t>=e.deadline or obscured or player:GetDistanceSqToInst(primary)>8^2) then
            e.disengaging=true
            if not primary or not api.visible(primary) or not targeting(primary,player) then complete(e); return end
        end
        if primary and api.disposition then
            local flag,reason=api.disposition(primary)
            if (reason=="target override" or reason=="prefab override") and flag~="hostile" then
                e.avoidance,e.disengaging,e.avoidance_prefabs[primary.prefab]=true,true,true
            end
        end
        local mobs, unresolved, visible_alive, incoming, beefalo_count = {},0,0,false,0
        -- Keep every participant until observed dead or safely beyond its last
        -- observed position. Vanishing from the replica set never proves death.
        vicinity = vicinity or api.nearby()
        e.monkey_group = nil
        local cave = G.TheWorld.HasTag and G.TheWorld:HasTag("cave")
        if cave then
            local pursuing_monkeys, monkey_nearby, pursuing_slurpers = 0, false, {}
            for _, mob in ipairs(vicinity) do
                if mob.prefab=="monkey" and not mob:HasTag("isdead") and api.visible(mob) then
                    local range_sq = player:GetDistanceSqToInst(mob)
                    monkey_nearby = monkey_nearby or range_sq<=18^2
                    if mob:HasTag("nightmare") then
                        e.monkey_group = e.monkey_group or {}
                        e.monkey_group[#e.monkey_group+1] = mob
                        if range_sq<=16^2 and targeting(mob,player) then pursuing_monkeys=pursuing_monkeys+1 end
                    end
                elseif mob.prefab=="slurper" and not mob:HasTag("isdead")
                    and player:GetDistanceSqToInst(mob)<=12^2 and targeting(mob,player) and api.visible(mob) then
                    pursuing_slurpers[#pursuing_slurpers+1] = mob
                end
            end
            if monkey_nearby and (#pursuing_slurpers>0 or e.prefab=="slurper") then
                e.disengaging = true
                if e.prefab=="slurper" then e.passage_only = true end
            end
            if pursuing_monkeys>=2 then
                e.avoidance, e.disengaging, e.avoidance_prefabs.monkey = true, true, true
            end
            if #pursuing_slurpers>=2 then
                e.avoidance, e.disengaging, e.avoidance_prefabs.slurper = true, true, true
                for _, mob in ipairs(pursuing_slurpers) do remember(e,mob) end
            end
        end
        local spiders, spider_pursuit, hound_pursuit = 0, false, false
        local shadow_pursuit = false
        local close_worms, close_clockworks = {}, {}
        local shadows, pursuing_beaks, sanity_count, ruins_beaks = 0, 0, 0, 0
        for _,mob in ipairs(vicinity) do
            if e.prefab=="tallbird" and mob.prefab=="tallbirdnest" and api.visible(mob) then
                local x,_,z=mob.Transform:GetWorldPosition()
                local primary=e.opponents[e.target_id]
                local gap=distance(x,z,primary.x,primary.z)
                if e.anchor_source~="visible_nest" or gap<(e.anchor_nest_gap or math.huge) then
                    e.anchor_x,e.anchor_z,e.anchor_source,e.anchor_nest_gap=x,z,"visible_nest",gap
                end
            end
            if mob.prefab=="worm" and not mob:HasTag("isdead") and player:GetDistanceSqToInst(mob)<14^2
                and targeting(mob,player) and api.visible(mob) then close_worms[#close_worms+1]=mob end
            local flag = api.disposition and api.disposition(mob)
            local selected = e.policy_hunt and mob.GUID==e.target_id
            local hostile = threat(mob,player) or flag=="safe" and api.visible(mob) and not mob:HasTag("isdead") and player:GetDistanceSqToInst(mob)<12^2
            if hostile and flag=="safe" then
                e.avoidance,e.disengaging,e.avoidance_prefabs[mob.prefab]=true,true,true
            end
            if (mob.prefab=="spider" or mob.prefab=="spider_warrior") and api.visible(mob)
                and not mob:HasTag("isdead") and player:GetDistanceSqToInst(mob)<=16^2 then
                spiders = spiders + 1
                spider_pursuit = spider_pursuit or hostile
            end
            if hostile and (mob.prefab=="crawlinghorror" or mob.prefab=="terrorbeak") and player:GetDistanceSqToInst(mob)<=18^2 and player.replica.combat:CanTarget(mob) then sanity_count=sanity_count+1 end
            if hostile and mob.prefab=="nightmarebeak" then ruins_beaks=ruins_beaks+1 end
            if hostile then
                remember(e,mob)
                hound_pursuit = hound_pursuit or hounds[mob.prefab] == true
                local profile = profiles[mob.prefab] or {}
                local passage = passage_opponent(e,mob,profile)
                local clockwork = profile.bishop or profile.knight or profile.rook
                if e.passage_only and not passage then
                    -- A second clockwork can join between the sidestep and
                    -- the next click. Keep the light and separate the group.
                    if cave and clockwork and flag=="ignore" and not e.job then
                        e.clockwork_escape=true
                    end
                    e.passage_only=nil
                    e.target_id,e.prefab,e.opening=mob.GUID,mob.prefab,not profile.shadow
                end
                shadow_pursuit = shadow_pursuit or profile.shadow == true or mob.prefab=="ruinsnightmare"
                if (profile.shadow or mob.prefab=="ruinsnightmare" and targeting(mob,player)) and player:GetDistanceSqToInst(mob)<=18^2 then
                    shadows=shadows+1
                    if profile==fast_shadow and targeting(mob,player) then pursuing_beaks=pursuing_beaks+1 end
                end
                if clockwork and not selected and not e.clockwork_order then
                    -- A passage interrupted at a waypoint can already be
                    -- avoiding a clockwork without a shadow in the group.
                    if not cave or e.avoidance then
                        e.clockwork_escape = true
                    elseif player:GetDistanceSqToInst(mob)<=18^2 then
                        close_clockworks[#close_clockworks+1] = mob
                    end
                end
                if spiders_to_pass[mob.prefab] and not selected and not (e.job and spiders_to_pass[e.prefab]) then
                    e.spider_escape, e.avoidance, e.disengaging, e.avoidance_prefabs[mob.prefab] = true, true, true, true
                end
                if not selected and (avoidance_species[mob.prefab] and not passage or clockwork and e.clockwork_escape) then
                    e.avoidance, e.disengaging, e.avoidance_prefabs[mob.prefab] = true, true, true
                end
                if not passage and not can_fight(mob) then e.disengaging=true end
            end
        end
        if shadow_pursuit and #close_worms>0 then
            if not e.avoidance_prefabs.worm then event("worm_shadow_separation") end
            e.avoidance, e.disengaging, e.avoidance_prefabs.worm = true, true, true
            for _,mob in ipairs(close_worms) do remember(e,mob) end
        end
        if shadow_pursuit and #close_clockworks>0 then
            if not e.clockwork_escape then event("clockwork_shadow_separation") end
            e.clockwork_escape, e.avoidance, e.disengaging = true, true, true
            for _, mob in ipairs(close_clockworks) do e.avoidance_prefabs[mob.prefab] = true end
        end
        -- Ruins and sanity shadows can pursue together. A second fast
        -- attacker can also cut off the return to a stationary cave light.
        local function separate_shadows(count, beaks)
            if shadow_pack(cave and count or sanity_count,beaks,cave) then return true end
            if sanity_count==0 and beaks<2 then return false end
            local ready=api.ready_shadows and api.ready_shadows(api.weapon(true))
            return sanity_count>0 and api.ready_shadows and not ready
                or beaks>=2 and (ruins_beaks>0 or not ready)
        end
        local crowded = separate_shadows(shadows, pursuing_beaks)
        if crowded then
            if not e.beak_escape then
                event("beak_pack_escape",{count=pursuing_beaks,shadows=shadows})
                -- Separation only releases the reasons introduced by this
                -- group. Keep earlier passage decisions and explicit orders.
                for _,prefab in ipairs({"crawlinghorror","crawlingnightmare","terrorbeak","nightmarebeak"}) do
                    e.avoidance_prefabs[prefab]=e.avoidance_prefabs[prefab] or "pack"
                end
            end
            e.beak_escape, e.avoidance, e.disengaging = true, true, true
        end
        if spiders >= 4 and spider_pursuit then
            e.spider_escape, e.avoidance, e.disengaging = true, true, true
            e.avoidance_prefabs.spider, e.avoidance_prefabs.spider_warrior = true, true
        end
        local nearest, nearest_distance, nearest_spider, spider_distance, imminent, impact, passage_strike, escape_strike
        for id,record in pairs(e.opponents) do
            local mob=G.Ents[id]
            record.visible = false
            if mob and mob:IsValid() and api.visible(mob) then
                remember(e,mob)
                record.visible, record.targeting = true, targeting(mob, player)
                if mob.prefab == "monkey" and not record.nightmare_monkey and id == e.target_id then
                    e.disengaging = true
                end
                local name,frame=cue(mob,record.frankenpig)
                if name=="appear" and record.animation~="appear" and profile_for(record).shadow then
                    record.shadow_entry_spent=false
                end
                if name ~= record.animation then
                    event("animation",{target_id=tostring(id),animation=name,frame=frame,distance=distance(px,pz,record.x,record.z)})
                    if name=="hit" then record.hit_at=t end
                end
                if name=="taunt" and record.animation~="taunt" then record.taunt_at=t-(frame or 0)/30 end
                local attack_animation=name=="atk_pre" or name=="atk" or name=="warrior_atk" or mob:HasTag("attack")
                if record.frankenpig then
                    attack_animation = name=="were_atk_pre" or name=="were_atk"
                        or (name~="halloween_atk_pst" and mob:HasTag("attack"))
                end
                local profile=profile_for(record)
                if profile.bishop then
                    -- The release animation shows a fixed ground blast, then recovery.
                    -- Its visible hit area is checked independently of the caster.
                    attack_animation=name=="atk2_pre" or name=="atk2_loop"
                elseif profile.rook then
                    attack_animation=name=="atk_pre" or name=="paw_loop" or name=="atk"
                elseif profile.slurper then
                    attack_animation=record.targeting and slurper_strike_window(name,frame)
                elseif profile.worm then
                    attack_animation=record.targeting and name=="atk" and frame and frame<25
                        and (record.attack_animation or worm_needs_sidestep(mob,player,name,frame))
                end
                if attack_animation and (not record.attack_animation or name=="atk_pre" and record.animation~="atk_pre"
                    or e.rook_passage and profile.rook and name=="atk" and name~=record.animation
                    or profile.slurper and name~=record.animation) then
                    local single_animation=(record.prefab=="spider" or record.prefab=="spider_warrior" or profile.knight or profile.bee or profile.monkey)
                        and (name=="atk" or name=="warrior_atk")
                    local elapsed=(name=="atk_pre" or single_animation or profile.slurper or profile.worm) and (frame or 0)/30 or 0
                    if record.frankenpig then
                        if name=="were_atk_pre" then elapsed=math.max(0,(frame or 4)-4)/30
                        elseif name=="were_atk" then elapsed=(11+(frame or 0))/30 end
                    end
                    record.commit_at=t-elapsed
                    record.strike_cleared_at=nil
                    record.strike_duration=(name=="warrior_atk" or name=="headslurp") and profile.lunge_strike or profile.strike
                    if name=="warrior_atk" or record.frankenpig or profile.slurper then
                        local angle=mob.Transform:GetRotation()*math.pi/180
                        record.lunge_dx,record.lunge_dz=math.cos(angle),-math.sin(angle)
                    else record.lunge_dx,record.lunge_dz=nil,nil end
                    e.commit_serial=(e.commit_serial or 0)+1
                    if e.herd_return_trigger and id==e.target_id then e.herd_return_trigger="bait" end
                    event("attack_commit",{target_id=tostring(id),animation=name,frame=frame,started_at=record.commit_at,
                        distance=distance(px,pz,record.x,record.z)})
                    if id==e.target_id and profile.period then e.opening=false end
                end
                if record.strike_duration and record.commit_at and not record.strike_cleared_at
                    and (not attack_animation or not profile.shadow and t>=record.commit_at+record.strike_duration+0.15) then
                    record.strike_cleared_at=t
                    local forward=record.frankenpig and record.lunge_dx
                        and ((px-record.x)*record.lunge_dx+(pz-record.z)*record.lunge_dz) or nil
                    event("strike_clear",{target_id=tostring(id),frame=frame,elapsed=t-record.commit_at,forward=forward})
                end
                record.animation,record.frame,record.attack_animation=name,frame,attack_animation
                if e.rook_passage and profile.rook and attack_animation then
                    local angle=mob.Transform:GetRotation()*math.pi/180
                    record.lunge_dx,record.lunge_dz=math.cos(angle),-math.sin(angle)
                end
                if record.prefab=="beefalo" then
                    observe_beefalo_motion(record,px,pz,t)
                    if (record.targeting and not record.herd_stationary) or attack_animation then
                        record.herd_clear_sighting,record.herd_separated=nil,nil
                    end
                end
                local ordered = e.job and id == e.job.target_id and not e.passage_only
                local passage = passage_opponent(e,record,profile)
                if not record.dead and not record.herd_separated
                    and (not passage or ordered or attack_animation or e.avoidance_prefabs[record.prefab]) then
                    visible_alive=visible_alive+1; mobs[#mobs+1]=mob
                    local range=distance(px,pz,record.x,record.z)
                    local attacking=attack_animation and (not profile.strike or not record.strike_cleared_at)
                    record.attacking=attacking
                    if attacking and record.targeting and (record.frankenpig and record.lunge_dx or record.prefab=="tallbird") and range<8
                        and record.escape_dodge_at~=record.commit_at
                        and (not escape_strike or record.commit_at<escape_strike.commit_at) then
                        escape_strike=record
                    end
                    if passage and attacking and range<(e.rook_passage and profile.rook and 13 or 8) then passage_strike=record end
                    if attacking and (profile.shadow or profile.knight or profile.monkey or profile.bee) and range<8 then
                        local strike=record.commit_at+profile.strike
                        if strike>=t-0.12 and (not impact or strike<impact) then imminent,impact=record,strike end
                    end
                    if attacking and not profile.rook and range < (profile.bishop and 16 or record.prefab=="spider" and 4 or 9) then incoming=true; e.saw_commit=true end
                    if record.prefab=="spider" and not attacking and (not nearest_spider or range<spider_distance) then
                        nearest_spider,spider_distance=record,range
                    end
                    if not nearest or range < nearest_distance then nearest,nearest_distance=record,range end
                end
            end
            local clear_range = e.disengaging and e.clear_since and not record.visible and 34 or 35
            if not record.dead and not record.herd_separated
                and (not passage_opponent(e,record,profile_for(record)) or e.job and id == e.job.target_id and not e.passage_only
                    or record.visible and record.attack_animation)
                and distance(px,pz,record.x,record.z) < clear_range then
                unresolved=unresolved+1
                if record.prefab=="beefalo" then beefalo_count=beefalo_count+1 end
            end
        end
        if e.passage_only and not e.avoidance then
            local health=player.replica.health:GetCurrent()
            if health<e.health then event("damage",{health_before=e.health,health=health,phase=e.phase}) end
            e.health=health
        end
        if passage_strike and not e.avoidance then
            if e.passage_dodged_at~=passage_strike.commit_at or e.passage_dodged_id~=passage_strike.id then
                local prior=e.dodges
                dodge(e,mobs,passage_strike,false)
                if e.dodges>prior then
                    e.passage_dodged_at,e.passage_dodged_id=passage_strike.commit_at,passage_strike.id
                    event(passage_strike.prefab.."_sidestep",
                        {target_id=tostring(passage_strike.id),animation=passage_strike.animation})
                end
            end
            return
        end
        if e.passage_only and not e.avoidance then
            if unresolved==0 then complete(e) end
            return
        end
        local pending=e.pending_shadow_use
        if pending and axe_decrement(e,pending.target_id,pending.axe) then
            event("shadow_opening_settled",{target_id=tostring(pending.target_id)})
            e.pending_shadow_use=nil
        end
        local escaping_for_gear = e.disengaging or e.herd_retreat or e.beefalo_light_escape
            or t >= e.deadline or e.prefab == "beefalo" and beefalo_count > 1 or api.safety()
        if escaping_for_gear and not incoming and (not nearest_distance or nearest_distance > 7)
            and api.recover_backpack then
            local ok, pending = dispatch(e, api.recover_backpack, 2.5)
            if ok and pending then return end
        end
        if (e.clockwork_escape or spider_pursuit or e.spider_escape or hound_pursuit or shadow_pursuit
                or nearest and profile_for(nearest).bee and nearest.targeting and not e.avoidance
                or nearest and (nearest.targeting or nearest.attacking) and nearest.prefab ~= "butterfly"
                    and G.TheWorld.HasTag and G.TheWorld:HasTag("cave"))
            and nearest_distance and nearest_distance <= 16 and t >= (e.armor_retry or 0) then
            e.armor_retry = t + 0.15
            dispatch(e, api.protect, escaping_for_gear)
        end
        local refuel_clear = e.disengaging and not incoming and (not nearest_distance or nearest_distance > 16)
        if api.escape_refuel and (refuel_clear or e.escape_refuel_pending) then
            local ok, refuel = dispatch(e, api.escape_refuel, e, t, refuel_clear)
            if ok and refuel then
                event(refuel.status == "confirmed" and "escape_lantern_refueled" or "escape_lantern_refuel_requested", refuel)
            end
        end
        if e.disengaging and api.emergency_meal and (not nearest_distance or nearest_distance > 12) then
            local eaten, requested = dispatch(e, api.emergency_meal, e, t)
            if eaten and requested then
                event("emergency_meal_requested", {phase=e.phase})
                return
            end
        end
        if e.phase=="reacquire" and e.prefab=="monkey" and visible_alive>0 and not e.disengaging then
            -- Check pursuit and ownership again after a visibility gap.
            e.avoidance,e.avoidance_prefabs.monkey=true,true
        end
        if e.avoidance then
            if rejoin_passage(e,vicinity,player,t) then return end
            if e.beak_escape then
                local trailing, beaks=0,0
                for _,record in pairs(e.opponents) do
                    local profile=profile_for(record)
                    if (profile.shadow or record.prefab=="ruinsnightmare") and not record.dead
                        and (record.visible and record.targeting or not record.visible and t-record.last_seen<2)
                        and distance(px,pz,record.x,record.z)<=24 then
                        trailing=trailing+1
                        if profile==fast_shadow then beaks=beaks+1 end
                    end
                end
                e.beak_clear_since = not crowded and not separate_shadows(trailing, beaks)
                    and (e.beak_clear_since or t) or nil
                if e.beak_clear_since and t-e.beak_clear_since>=1.2 then
                    e.beak_escape, e.beak_clear_since = nil, nil
                    for prefab,reason in pairs(e.avoidance_prefabs) do
                        if reason=="pack" then e.avoidance_prefabs[prefab]=nil end
                    end
                    if resume_after_separation(e,"The fast shadow pack has separated") then return end
                end
            end
            for _,prefab in ipairs(passage_pursuers) do
                if e.avoidance_prefabs[prefab] then
                    local clear = true
                    for _,record in pairs(e.opponents) do
                        if record.prefab==prefab and not record.dead and not record.escaped_sighting
                            and distance(px,pz,record.x,record.z)<(record.visible and not record.targeting and 10 or 14) then
                            clear = false
                            break
                        end
                    end
                    local clear_since = prefab.."_clear_since"
                    e[clear_since] = clear and (e[clear_since] or t) or nil
                    if e[clear_since] and t-e[clear_since]>=0.6 then
                        e.avoidance_prefabs[prefab], e[clear_since] = nil, nil
                        local reason = prefab=="worm" and "Depth Worms are clear of the shadow fight"
                            or "Slurpers are clear of the remaining encounter"
                        if resume_after_separation(e,reason) then return end
                    end
                end
            end
            local isolated = nearest and nearest.nightmare_monkey and nearest.targeting
                and e.monkey_group and #e.monkey_group == 1 and visible_alive == 1 and t < e.deadline
                and e.avoidance_prefabs.monkey and not self.orphaned and not self.release_requested
            if isolated and api.disposition then
                local flag, reason = api.disposition(nearest.entity)
                if flag == "safe" or flag == "ignore" and (reason == "target override" or reason == "prefab override") then
                    isolated = false
                end
            end
            for prefab in pairs(e.avoidance_prefabs) do
                if prefab ~= "monkey" then isolated = false; break end
            end
            if not isolated then escape_avoidance(e, mobs, vicinity); return end
            api.stop()
            e.avoidance, e.disengaging, e.avoidance_prefabs = false, false, {}
            e.escape_dx, e.escape_dz, e.dodge_x, e.dodge_z = nil, nil, nil, nil
            e.target_id, e.prefab, e.opening = nearest.id, nearest.prefab, false
            phase(e, "bait", "one pursuing shadow monkey remains after separation")
        end
        if e.prefab=="beefalo" and (beefalo_count>1 or e.herd_retreat) then
            herd_phase(e,px,pz,t,beefalo_count)
            if e.herd_quiet_done then complete(e); return end
        end
        if unresolved==0 then
            if not e.clear_since then
                if e.disengaging then api.stop(); e.dodge_x,e.dodge_z=nil,nil end
                if e.prefab=="spider" or e.prefab=="spider_warrior" then clear_swing(e,"No observed encounter target remains") end
                e.clear_since=t; phase(e,"clearance","all opponents dead or beyond last sighting")
            end
            if t-e.clear_since>=2 then complete(e) end
            return
        end
        e.clear_since=nil
        local previous_target_id=e.target_id
        local target=e.opponents[e.target_id]
        if target and profile_for(target).shadow and not e.disengaging and t<e.deadline then
            if e.shadow_opening and e.swing_at then
                if player:HasTag("attack") and not e.swing_seen then
                    e.swing_seen=true; e.observed_swings=e.observed_swings+1; e.cycle_swings=e.cycle_swings+1
                    e.shadow_swing_seen_at=t
                    event("swing_observed",{target_id=tostring(e.swing_target_id),cycle_swings=e.cycle_swings})
                end
                register_axe_use(e)
                local struck=e.opponents[e.swing_target_id]
                local impact_seen=e.swing_registered or e.swing_seen and struck
                    and (struck.dead or struck.hit_at and struck.hit_at>=e.shadow_swing_seen_at)
                if impact_seen then
                    api.stop()
                    event("shadow_opening_registered",{target_id=tostring(e.swing_target_id),uses=e.registered_axe_uses,
                        source=e.swing_registered and "axe_use" or struck.dead and "death" or "hit_animation"})
                    e.shadow_opening,e.swing_at,e.swing_axe,e.swing_seen=nil,nil,nil,false
                    e.saw_commit=false
                    if imminent and not api.safety() then dodge(e,mobs,imminent,false); return end
                elseif imminent then
                    -- Give an already swinging axe the remaining safe frames
                    -- to register. Leave before the incoming strike can land.
                    local margin=0.16+math.max(0,3.9-distance(px,pz,imminent.x,imminent.z))/6
                    local start_delay=e.swing_seen and 0 or math.max(0.08,0.27-(t-e.swing_at))
                    if visible_alive>1 and e.swing_seen then
                        -- A hit can already have landed when the first swing frame
                        -- arrives. Budget the observed axe debit delay before waiting
                        -- for confirmation; the pending receipt can settle in motion.
                        start_delay=math.max(0,0.33-(t-e.shadow_swing_seen_at))
                    end
                    local can_verify_use=e.swing_axe and not e.receipt_uncertain
                    local release_elapsed=not can_verify_use and e.swing_seen and t-e.shadow_swing_seen_at>=melee_release_delay
                    local must_leave=impact-t<=margin+(can_verify_use and start_delay
                        or not e.swing_seen and start_delay+melee_release_delay or 0)
                    if must_leave or release_elapsed then
                        event(release_elapsed and "shadow_opening_window_elapsed" or "shadow_opening_preempted",
                            {target_id=tostring(e.swing_target_id),attacker_id=tostring(imminent.id),
                            seconds_to_impact=impact-t,swing_seen=e.swing_seen})
                        if e.swing_seen and e.swing_axe and not e.receipt_uncertain then
                            e.pending_shadow_use={target_id=e.swing_target_id,axe=e.swing_axe}
                        end
                        api.stop(); e.shadow_opening,e.swing_at,e.swing_axe=nil,nil,nil
                        if not api.safety() then dodge(e,mobs,imminent,false); return end
                    elseif not api.safety() then return end
                elseif struck and struck.animation=="disappear" and e.swing_seen and t-e.shadow_swing_seen_at>=melee_release_delay then
                    e.shadow_opening=nil
                    clear_swing(e,"Target blinked after the melee release window")
                    return
                elseif (not target.visible or target.animation=="disappear" or target.dead) and not player:HasTag("attack") then
                    -- A vanishing model can make a buffered native approach
                    -- stale. It is neither a hit receipt nor a kill.
                    api.stop(); e.shadow_opening,e.swing_at,e.swing_axe=nil,nil,nil
                elseif t-e.swing_at>1.2 then
                    if e.swing_seen and e.swing_axe then uncertain_axe_receipt(e) end
                    e.shadow_opening=nil
                end
            end
            -- A handoff stops the old native action. Finish the current
            -- packet of incoming strikes before replacing a live dodge.
            if not incoming and (visible_alive>1 or visible_alive==1 and not available_shadow(target,player))
                and (not e.swing_seen or not e.swing_at or not target.visible or target.dead or target.animation=="disappear") then
                local next_target=closest_shadow(e,target,player,px,pz)
                if next_target and next_target~=target and not player:HasTag("attack") and (not e.swing_at or not available_shadow(target,player)
                    or distance(px,pz,next_target.x,next_target.z)+0.8<distance(px,pz,target.x,target.z)) then
                    api.stop()
                    target=next_target; e.target_id,e.prefab=target.id,target.prefab
                    e.opening,e.swing_at,e.shadow_opening,e.opening_wait,e.cycle_swings=false,nil,nil,nil,0
                    phase(e,"approach","nearest reachable shadow")
                    event("shadow_handoff",{target_id=tostring(target.id),distance=distance(px,pz,target.x,target.z)})
                end
            end
        end
        if not target or target.dead or not target.entity or not target.entity:IsValid() or not api.visible(target.entity) then
            if nearest then
                if target and target.dead and e.swing_target_id==target.id
                    and (target.prefab=="spider" or target.prefab=="spider_warrior") then
                    register_axe_use(e)
                    if e.swing_seen and not e.swing_registered then uncertain_axe_receipt(e) end
                    clear_swing(e,"Observed target death; hand off")
                end
                target=nearest; e.target_id,e.prefab=target.id,target.prefab; e.opening=true; e.cycle_swings=0; e.opening_wait=nil
                if target.nightmare_monkey or target.prefab=="tallbird" and target.targeting then
                    e.opening=false
                end
                phase(e,"approach","next encounter participant")
            elseif cave and target and target.nightmare_monkey and target.targeting and not target.dead
                and not e.job and not e.disengaging and t<e.deadline then
                -- A lantern-to-torch swap can briefly put a distant pursuer
                -- outside visible light. Never pursue a last-seen position.
                if not target.attacking and distance(px,pz,target.x,target.z)>=6
                    and t-target.last_seen<3 and not api.safety() then
                    if e.phase~="reacquire" then api.stop(); phase(e,"reacquire","check for the same shadow monkey in torchlight") end
                    return
                end
                -- Use the same separation rule as a group. Resume only
                -- after one live, targeting monkey is visible on its own.
                e.avoidance,e.avoidance_prefabs.monkey=true,true
                escape_avoidance(e,mobs,vicinity)
                return
            elseif target and profile_for(target).shadow and t<e.deadline and not e.disengaging then
                if e.phase~="reacquire" then api.stop(); phase(e,"reacquire","wait for the shadow to reappear") end
                e.opening,e.swing_at,e.saw_commit=false,nil,false
                return
            elseif not e.herd_retreat and not (e.prefab=="beefalo" and api.world_phase()=="night") then
                e.disengaging=true
            end
        end
        if not target then return end
        local primary=profile_for(target)
        if not e.job and self.owner_id and not self.orphaned and not self.release_requested
            and t>=e.deadline and target.id~=previous_target_id and visible_alive==1
            and primary.shadow and available_shadow(target,player) then
            -- An isolated new attacker needs its own defense window.
            e.deadline,e.disengaging=t+120,false
            e.dodge_x,e.dodge_z,e.move_retry=nil,nil,0
            event("shadow_defense_renewed",{target_id=tostring(target.id)})
        end
        if primary.bishop or primary.knight or primary.rook then
            local best,priority,gap=target,0,math.huge
            for _,r in pairs(e.opponents) do
                if r.visible and not r.dead then
                    local p=profile_for(r)
                    local rank=p.bishop and 3 or p.knight and 2 or p.rook and 1 or 0
                    local d=distance(px,pz,r.x,r.z)
                    if rank>priority or rank==priority and d<gap then best,priority,gap=r,rank,d end
                end
            end
            if best~=target then
                api.release_attack()
                target=best; e.target_id,e.prefab=best.id,best.prefab
                e.opening,e.swing_at,e.cycle_swings,e.opening_wait=true,nil,0,nil
                phase(e,"approach","focus the attacking clockwork bishop, then knight")
            end
        end
        if visible_alive>1 and (e.prefab=="spider" or e.prefab=="spider_warrior") and nearest_spider
            and not player:HasTag("attack") and not player.components.playercontroller:IsBusy() and not e.swing_at
            and (e.prefab~="spider" or target.attacking or distance(px,pz,target.x,target.z)>spider_distance+0.75) then
            target=nearest_spider
            e.target_id,e.prefab,e.cycle_swings=target.id,target.prefab,0
            e.opening=true
            phase(e,"approach","nearest approaching spider")
        end
        e.frankenpig=target.frankenpig
        e.animation,e.frame,e.distance=target.animation,target.frame,distance(px,pz,target.x,target.z)
        local pressure=(e.prefab=="spider" or e.prefab=="spider_warrior") and api.axe_state()~=nil
        local own_range=player.replica.combat:GetAttackRangeWithWeapon()+(target.visible and target.entity:GetPhysicsRadius(0) or 0)-0.5
        local pending_primary=e.swing_at and e.swing_target_id==target.id and not e.swing_queued and t-e.swing_at<0.6
        if pressure and target.prefab=="spider" and target.commit_at
            and e.phase~="evade" and e.phase~="disengage"
            and target.commit_at+(target.strike_duration or 0)-t>0.4+math.max(0,e.distance-own_range)/6
            and (pending_primary or e.swing_at and e.swing_seen
                or not player.replica.combat:InCooldown() and t>=(e.next_attack or 0))
            and e.distance<=4 then
            incoming=false -- Stunlock this ordinary spider; other strikes still win.
            for id,opponent in pairs(e.opponents) do
                if id~=target.id and opponent.attacking and not opponent.dead
                    and distance(px,pz,opponent.x,opponent.z)<(opponent.prefab=="spider" and 4 or 9) then incoming=true end
            end
        end
        if e.opening_wait and target.commit_at~=e.opening_wait.commit_at then
            e.opening_wait=nil
            event("opening_wait_end",{reason="Observed counterattack commitment"})
        end
        local health=player.replica.health:GetCurrent()
        if health < e.health then event("damage",{health_before=e.health,health=health,phase=e.phase,distance=e.distance}); e.hit_recovery=true end
        e.health=health
        if t>=e.deadline then e.disengaging=true end
        local escaping=e.disengaging or e.herd_retreat
        local safety=api.safety()
        local cave_nightmare = (primary.shadow or primary.monkey) and G.TheWorld.HasTag and G.TheWorld:HasTag("cave")
        if (e.prefab=="beefalo" or cave_nightmare) and api.world_phase()=="night" and (not safety or safety=="darkness") then
            local ready,reason,light=api.herd_light_ready(escaping==true,target.visible and target.entity or nil)
            if not ready then
                if cave_nightmare and imminent and reason~="no_work_light" then
                    if not e.dodge_x or e.route_commit_serial~=e.commit_serial then dodge(e,mobs,imminent,true) end
                    return
                end
                if reason=="recenter" and light then
                    if not e.beefalo_recenter then
                        event("work_light_recenter",{target_id=tostring(target.id),light_id=light.target_id})
                    end
                    e.beefalo_recenter,e.beefalo_light_escape=true,true
                    move(e,light.x,light.z,false)
                    return
                end
                if reason~="no_work_light" then return end
                e.beefalo_light_escape,escaping=true,true
                e.last_error="Seeking usable combat light"
                if not api.herd_light_ready(true,target.entity) then return end
            elseif not escaping and e.beefalo_light_escape then
                e.beefalo_light_escape,e.beefalo_recenter,e.last_error=nil,nil,nil
                if not cave_nightmare then resume_beefalo(e,target,t) end
            end
            if safety=="darkness" then safety=nil end
        elseif not e.job and (e.prefab=="spider" or e.prefab=="spider_warrior") and api.world_phase()=="night"
            and not ground(px,pz,px,pz,api.lights()) then
            safety = safety or "portable light required for escape"
        elseif e.beefalo_light_escape and not escaping and not safety then
            e.beefalo_light_escape,e.beefalo_recenter,e.last_error=nil,nil,nil
            resume_beefalo(e,target,t)
        end
        if safety then
            if not e.safety then event("safety_disengage",{reason=safety}) end
            e.safety,escaping=safety,true
        elseif e.safety then
            event("safety_restored")
            e.safety,e.dodge_x,e.dodge_z=nil,nil,nil
        end
        if e.herd_retreat and not e.disengaging then
            if e.herd_quiet_since then return end
            if e.herd_sole and target.visible and not safety then
                pull_single_beefalo(e,target,mobs,px,pz,t)
                return
            end
            if not safety and pace_herd(e,px,pz,t) then return end
            if e.herd_pacing then e.herd_pacing,e.dodge_x,e.dodge_z,e.move_retry=nil,nil,nil,0 end
        end
        if e.prefab=="beefalo" and not target.visible and not escaping then return end
        if escaping and escape_strike then
            -- Replan once per windup while the existing escape is still moving.
            -- A Frankenpig needs its lateral leg. Tallbirds use projected peck clearance.
            escape_strike.escape_dodge_at=escape_strike.commit_at
            local prior=e.dodges
            dodge(e,mobs,escape_strike,true,escape_strike.frankenpig)
            if e.dodges>prior then return end
        end
        if target.frankenpig and incoming and e.route_commit_serial~=e.commit_serial and not escaping then
            -- A new windup can interrupt hammering or our second swing. Send
            -- the ordinary WALKTO immediately, including during recovery.
            e.swing_at,e.swing_seen=nil,nil
            dodge(e,mobs,target,false)
            return
        end
        if target.frankenpig and e.opening and target.targeting and not target.commit_at
            and e.distance<=5 and not escaping then
            -- A house resident that is already pursuing can lunge before
            -- Wilson has even put away the hammer. Enter the shoulder arc now.
            close_pig_shoulder(e,target,px,pz)
            return
        end
        local profile=profile_for(target)
        local lone_knight=profile.knight and unresolved==1 and target.visible and not escaping
        local recovery=lone_knight and target.commit_at and (target.strike_cleared_at
            or target.animation=="atk" and (target.frame or 0)>14)
        local knight_window=recovery and target.commit_at+profile.period+profile.strike
        if e.knight_swing and (not lone_knight or target.commit_at~=e.knight_swing) then
            clear_swing(e,"An observed threat ended the knight combo")
            e.knight_swing=nil
        end
        if recovery and e.knight_window~=target.commit_at then
            e.knight_window,e.knight_requests=target.commit_at,0
            e.cycle_swings,e.saw_commit,e.punish_until=0,false,knight_window
            phase(e,"punish","close after the knight's frame-14 strike")
        end
        if recovery then incoming,imminent=false,nil end
        -- Earliest possible next impact includes its own windup. Reserve
        -- travel into range, an axe swing, then enough time to exit melee.
        local knight_can_land=false
        if knight_window and e.distance<=5 then
            local reach=math.min(own_range,e.distance)
            local close=math.max(0,e.distance-reach)/6
            local leave=math.max(0,profile.safe_range-reach)/6
            local cooldown=e.knight_swing and math.max(0,(e.knight_swing_started or t)
                +player.replica.combat:MinAttackPeriod()-t) or 0
            knight_can_land=t+close+cooldown+profile.swing_budget+leave+0.12<knight_window
        end
        if not escaping then
            if profile.shadow and e.phase=="evade" and not incoming and e.distance<=5 and target.strike_cleared_at
                and target.shadow_counter_spent~=target.strike_cleared_at and t<target.strike_cleared_at+profile.punish then
                phase(e,"punish","close directly for the shadow's witnessed recovery")
            end
            if profile.shadow and not available_shadow(target,player,true) and not incoming then
                if e.phase~="reacquire" then api.stop(); phase(e,"reacquire","wait for a targetable shadow after the blink") end
                e.opening,e.swing_at,e.saw_commit=false,nil,false
                return
            end
            if profile.bishop or profile.knight then
                local blocker
                for _,r in pairs(e.opponents) do
                    if r.visible and not r.dead and profile_for(r).rook then blocker=r; break end
                end
                local casting=profile.bishop and target.attacking
                if profile.bishop or not incoming and blocker then
                    if clockwork_flank(e,target,blocker,profile.bishop and imminent and profile_for(imminent).knight and imminent or nil,casting,vicinity,px,pz,t) then return end
                end
            end
            if profile.bishop and e.phase=="evade" and not incoming then
                phase(e,"punish","nearby swing cleared; resume pressure on bishop")
            end
            if (profile.shadow or profile.knight or profile.bishop) and imminent and e.route_commit_serial~=e.commit_serial then
                e.swing_at,e.swing_seen=nil,nil
                dodge(e,mobs,imminent,false)
                return
            end
        end
        if e.knight_swing and e.swing_queued and not player:HasTag("attack") then
            -- A visible idle gap also separates two native swings.
            e.swing_last_frame=math.huge
        end
        if player:HasTag("attack") then
            if (pressure or e.knight_swing) and e.swing_queued then
                local name,frame=cue(player)
                local restarted=name=="atk_pre" and e.swing_last_animation~="atk_pre"
                    or frame and e.swing_last_frame and frame<e.swing_last_frame
                e.swing_last_animation,e.swing_last_frame=name,frame
                if not restarted then
                    if incoming or escaping then
                        clear_swing(e,"Discard pending followup; prior axe use registered")
                        dodge(e,mobs,target,escaping==true)
                    end
                    return
                end
                e.swing_queued,e.queue_after_registered=nil,nil
                if e.knight_swing then api.release_attack() end
            end
            if e.swing_at and not e.swing_seen then
                e.swing_seen_at=t
                e.swing_seen=true; e.observed_swings=e.observed_swings+1
                if e.knight_swing then e.knight_swing_started=t end
                if e.trial_recovery then e.trial_spear_hand=api.trial_weapon() end
                if not e.swing_target_id or e.swing_target_id==e.target_id then e.cycle_swings=e.cycle_swings+1 end
                event("swing_observed",{target_id=tostring(e.swing_target_id or e.target_id),cycle_swings=e.cycle_swings})
            end
            if profile.bee and e.swing_seen and e.swing_at and not escaping then
                register_axe_use(e)
                local struck = e.opponents[e.swing_target_id]
                if struck and (struck.dead or struck.hit_at and struck.hit_at >= e.swing_at or e.swing_registered) then
                    event("bee_hit_confirmed",{target_id=tostring(struck.id),source=struck.dead and "death"
                        or e.swing_registered and "axe_use" or "hit_animation"})
                    clear_swing(e,"Leave after the observed bee hit")
                    e.opening=false
                    dodge(e,mobs,target,false)
                elseif imminent and impact-t<=0.15+math.max(0,bee.safe_range-distance(px,pz,imminent.x,imminent.z))/6 then
                    clear_swing(e,"Leave before the bee strike when our hit is still unconfirmed")
                    dodge(e,mobs,imminent,false)
                end
                return
            end
            -- Release the backswing only after the same target shows a new hit or
            -- Wilson's same axe reports a use. Preserve the native attack deadline.
            if e.swing_seen and e.swing_at and not e.recovery_cancelled and not escaping
                and not e.knight_swing and (e.trial_recovery or not (pressure and e.swing_axe)) and not e.shadow_opening then
                register_axe_use(e)
                local struck=e.opponents[e.swing_target_id]
                local hit=struck and struck.hit_at and struck.hit_at>e.swing_at and struck.hit_at>=(e.swing_seen_at or e.shadow_swing_seen_at or math.huge)
                if hit and not e.swing_registered then
                    for _,other in ipairs(vicinity) do
                        if other~=player and other~=struck.entity and api.visible(other)
                            and (targeting(other,struck.entity) or other:HasTag("attack")) then hit=false; break end
                    end
                end
                local spear_wear=false
                local before=e.trial_spear_hand
                if e.trial_recovery and before and before.prefab=="spear" then
                    local hand=api.trial_weapon()
                    e.trial_spear_hand=hand
                    -- Sample successive replica values. A change before the
                    -- earliest plausible impact is not evidence for this swing.
                    spear_wear=hand and hand.id==before.id and before.wear and hand.wear
                        and before.wear-hand.wear==1 and t-(e.swing_seen_at or t)>=melee_release_delay-1/30
                end
                if struck and (e.swing_registered or hit or spear_wear) then
                    e.recovery_cancelled=true
                    if e.trial_recovery then
                        if e.trial_recovery=="step" and e.prefab=="beefalo" and e.phase=="punish"
                            and e.cycle_swings==profiles.beefalo.hits and struck==target and not incoming then
                            e.beefalo_sixth_confirmed_window=e.punish_until
                        end
                        local hand=api.trial_weapon()
                        local source=e.swing_registered and "axe_use" or spear_wear and "spear_wear" or "target_hit"
                        event("recovery_hit_confirmed", {swing_id=e.attempts, target_id=tostring(e.swing_target_id), source=source,
                            hand=hand, x=px, z=pz, distance=e.distance})
                        local maneuver, swapped = "natural", nil
                        local final_tallbird_swing=e.prefab=="tallbird" and e.phase=="punish"
                            and e.cycle_swings>=profiles.tallbird.hits
                        if incoming or struck.dead or not struck.visible or struck~=target then
                            maneuver=incoming and "passed_for_dodge" or "passed_for_target"
                        elseif final_tallbird_swing and e.trial_recovery~="natural" then
                            maneuver="natural_before_bait"
                        elseif e.trial_recovery=="step" then
                            maneuver=recovery_step(e,mobs,struck,target,px,pz,vicinity) and "step" or "step_unavailable"
                            if maneuver=="step" then e.trial_step={x=px,z=pz,at=t,swing_id=e.attempts} end
                        elseif e.trial_recovery=="swap" then
                            local ok, requested = dispatch(e,api.trial_swap)
                            swapped = ok and requested or nil
                            maneuver = swapped and "swap_requested" or "swap_unavailable"
                            if swapped then e.trial_swap_id,e.trial_swap_swing=swapped,e.attempts end
                        end
                        event("recovery_experiment", {swing_id=e.attempts, target_id=tostring(e.swing_target_id), maneuver=maneuver,
                            hand=hand, requested_item_id=swapped, x=px, z=pz, distance=e.distance, guard_until=e.next_attack})
                        if maneuver=="step" or swapped then return end
                    else
                        local recovery="hold_position"
                        -- Take a short step around the target without giving up melee
                        -- reach. A WALKTO at Wilson's feet also releases the swing.
                        if not incoming and recovery_step(e,mobs,struck,target,px,pz,vicinity) then recovery="step" else api.stop() end
                        event("hit_recovery_cancel",{target_id=tostring(e.swing_target_id),maneuver=recovery,
                            evidence=e.swing_registered and "axe_use" or "target_hit",ready_at=e.next_attack})
                        return
                    end
                end
            end
            if pressure or e.knight_swing then
                register_axe_use(e)
                if e.knight_swing and e.swing_registered and (e.knight_requests>=2 or not knight_can_land) then
                    clear_swing(e,"Knight combo complete; make room for the next strike")
                    e.knight_requests,e.knight_swing=2,nil
                    return
                end
                if incoming or escaping then
                    api.release_attack()
                    if e.swing_registered then
                        clear_swing(e,"Registered axe use before required dodge")
                        dodge(e,mobs,target,escaping==true)
                    end
                elseif e.swing_registered then
                    local axe=api.axe_state()
                    if dispatch(e,api.attack_held,target.entity) then
                        if e.knight_swing then e.knight_requests=e.knight_requests+1 end
                        e.attempts=e.attempts+1
                        e.swing_at,e.swing_seen,e.swing_target_id=t,false,target.id
                        e.swing_axe,e.swing_registered=axe,false
                        e.swing_queued,e.queue_after_registered=true,true
                        e.swing_last_animation,e.swing_last_frame=cue(player)
                        if e.trial_recovery then e.recovery_cancelled=false end
                        event("attack_requested",{target_id=tostring(target.id),queued=true,phase=e.phase,distance=e.distance,
                            swing_id=e.trial_recovery and e.attempts or nil, hand=e.trial_recovery and api.trial_weapon() or nil,
                            x=e.trial_recovery and px or nil, z=e.trial_recovery and pz or nil})
                    end
                end
            end
            return -- Wait for an impact or the natural end of the swing.
        end
        local controller=player.components.playercontroller
        if controller:IsBusy() or player:HasTag("busy") then return end
        if e.hit_recovery then
            -- Damage interrupted an old action. Once the native hit/busy state
            -- ends, consume that fact before computing the next safe window.
            e.hit_recovery=nil
            event("hit_recovered",{phase=e.phase})
        end
        if (e.safety or escaping and G.TheWorld.HasTag and G.TheWorld:HasTag("cave")) and t>=(e.light_retry or 0) then
            dispatch(e,api.light)
            e.light_retry=t+0.5
        end
        if escaping then
            if web_crossing_revealed(e, t) then e.dodge_x, e.dodge_z = nil, nil end
            if e.phase~="disengage" or not e.dodge_x or distance(px,pz,e.dodge_x,e.dodge_z)<0.8 then
                if t<(e.retry_at or 0) then return end
                dodge(e,mobs,target,true)
                if not e.dodge_x then return end
            end
        end
        if t < (e.retry_at or 0) then return end
        if e.swing_at then
            if pressure or e.knight_swing then register_axe_use(e) end
            if not e.swing_seen and incoming then
                -- An issued click is not an attack animation. Do not wait for
                -- its acknowledgement while a visible enemy strike commits.
                event("unobserved_attack_preempted",{target_id=tostring(e.target_id)})
                e.swing_at=nil
                if not escaping then dodge(e,mobs,target,false) end
                return
            end
            if not e.swing_seen and t-e.swing_at<1.2 then return end
            if not e.swing_seen then event("attack_unconfirmed",{target_id=tostring(e.target_id)}); e.last_error="Native swing was not observed; retrying encounter" end
            if pressure and e.swing_axe and not e.swing_registered then uncertain_axe_receipt(e) end
            if e.knight_swing then
                if not e.swing_registered then e.knight_requests=2 end
                api.release_attack()
                e.knight_swing,e.swing_queued=nil,nil
            end
            e.swing_at=nil
            local opening_finished=e.swing_opening and e.swing_seen
            e.swing_opening=nil
            if opening_finished then
                e.opening=false
                if not escaping and target.commit_at==e.swing_commit_at then
                    e.opening_wait={commit_at=target.commit_at,started_at=t}
                    e.saw_commit=false
                    event("opening_wait",{reason="Wait for the opening counterattack"})
                end
                dodge(e,mobs,target,escaping==true)
                return -- Large prey gets one opening hit, then a full dodge.
            elseif e.opening and e.swing_seen and e.swing_target_id==e.target_id then
                e.opening=false; phase(e,"bait","opening swing finished")
            elseif not e.swing_seen then
                e.next_attack=t+0.2
            end
        end
        if e.phase=="evade" and not incoming and e.prefab=="spider" and not target.attacking
            and e.distance<=player.replica.combat:GetAttackRangeWithWeapon()+target.entity:GetPhysicsRadius(0)-0.5 then
            phase(e,"punish","nearby spider can be stunlocked")
        end
        if e.phase=="evade" and incoming and (not e.dodge_x or e.route_commit_serial~=e.commit_serial) then
            dodge(e,mobs,primary.monkey and imminent or target,false)
            return -- A new attacker invalidates a completed or older escape.
        end
        if (e.phase=="evade" or e.phase=="disengage") and not e.dodge_x then
            phase(e,"bait","Recheck the encounter after releasing its previous movement")
        end
        if e.phase=="evade" or e.phase=="disengage" then
            local profile=profile_for(target)
            local strike_passed=not escaping and not incoming and target.strike_cleared_at
                and (target.frankenpig or profile.safe_range and e.distance>=profile.safe_range)
            if distance(px,pz,e.dodge_x,e.dodge_z)>0.8 and not strike_passed then
                if distance(px,pz,e.progress_x,e.progress_z)>0.25 then e.progress_x,e.progress_z,e.progress_at=px,pz,t end
                if t-e.progress_at>1.2 then
                    e.route_rotation=(e.route_rotation or 0)+1
                    event("route_replan",{reason="no displacement"}); dodge(e,mobs,target,escaping)
                elseif not player:HasTag("moving") and t>=(e.move_retry or 0) then
                    if move(e,e.dodge_x,e.dodge_z,true) then e.dodge_resumes=e.dodge_resumes+1 end
                end
                return
            end
            if escaping then dodge(e,mobs,target,true); return end
            if incoming then return end
            if pressure and target.attacking then return end
            if e.opening_wait then
                if not targeting(target.entity,player) and t-e.opening_wait.started_at>=2 then
                    e.opening_wait=nil; e.opening=true
                    phase(e,"approach","No observed counterattack; reacquire opener")
                    event("opening_wait_end",{reason="Target did not remain engaged"})
                    return
                else
                    if player:HasTag("moving") and not e.bait_stopped then api.stop(); e.bait_stopped=true end
                    return
                end
            end
            if e.saw_commit then
                e.saw_commit=false; e.cycle_swings=0
                local profile=profile_for(target)
                if profile.monkey then e.monkey_baited = target.id end
                e.punish_until=profile.period and target.commit_at and target.commit_at+profile.period-0.15 or t+profile.punish
                if visible_alive>1 then
                    for _,opponent in pairs(e.opponents) do
                        local other_profile=profiles[opponent.prefab]
                        if not opponent.dead and not opponent.herd_separated and opponent.commit_at and other_profile and other_profile.period then
                            e.punish_until=math.min(e.punish_until,opponent.commit_at+other_profile.period-0.15)
                        end
                    end
                end
                phase(e,"punish","observed strike window ended")
                event("punish_window",{until_at=e.punish_until,remaining=e.punish_until-t,distance=e.distance})
            else phase(e,"bait","wait for pursuit and commitment") end
        end
        if incoming then dodge(e,mobs,primary.monkey and imminent or target,false); return end
        local weapon, equipped = api.weapon(e.job == nil, target.prefab)
        if not equipped and not weapon then
            e.last_error, e.disengaging = "No usable owned combat weapon remains", true
            return
        end
        if not equipped then
            if e.weapon_target ~= weapon.GUID then
                e.weapon_target, e.weapon_attempts, e.weapon_retry = weapon.GUID, 0, t
            end
            if t >= e.weapon_retry then
                e.weapon_retry = t + 0.5
                if e.weapon_attempts >= 4 then
                    e.last_error, e.disengaging = "Native weapon equip was not confirmed; disengaging", true
                else
                    e.weapon_attempts = e.weapon_attempts + 1
                    if dispatch(e, api.equip_weapon, weapon) then
                        event("weapon_equip_requested", {prefab=weapon.prefab, item_id=tostring(weapon.GUID)})
                    end
                end
            end
            return
        elseif e.weapon_target and weapon then
            e.weapon_target = nil
            event("weapon_ready", {prefab=weapon.prefab, item_id=tostring(weapon.GUID)})
        end
        -- A normal spider's own cooldown cannot forbid a hit that stunlocks it.
        -- Other close, actual strike commitments still preempt above; hypothetical
        -- expired cooldowns are not a reason to retreat forever without attacking.
        local spider_lock=e.prefab=="spider" and not target.attacking
        local profile=profile_for(target)
        local taunt_opening=e.opening and e.prefab=="tallbird" and target.animation=="taunt"
            and target.taunt_at~=e.taunt_used and e.distance<=5
        local repeat_swing=e.prefab=="tallbird" and e.cycle_swings>0
            and e.distance<=player.replica.combat:GetAttackRangeWithWeapon()+target.entity:GetPhysicsRadius(0)+0.15
        local budget=(repeat_swing and 0.4 or profile.swing_budget or 0)
            +(e.prefab=="tallbird" and math.max(0,e.distance-4)/6 or 0)
        -- A split beefalo can finish its first strike while Wilson is tossing
        -- his torch or equipping the axe. Recover this observed window even
        -- when the native busy state prevented entry into the dodge phase.
        if e.herd_return_trigger and e.phase=="bait" and target.strike_cleared_at
            and target.commit_at>=e.herd_stats.split.at then
            local window=target.commit_at+profile.period-0.15
            local approach=math.max(0,e.distance-own_range)/6
            if t+approach+budget<window then
                e.saw_commit,e.punish_until=false,window
                phase(e,"punish","first post-split strike already cleared")
                event("punish_window",{until_at=window,remaining=window-t,distance=e.distance})
            end
        end
        local extra_beefalo_swing=false
        if e.trial_recovery=="step" and e.prefab=="beefalo" and not e.herd_stats and e.phase=="punish"
            and e.cycle_swings==profile.hits and e.punish_until and e.beefalo_sixth_confirmed_window==e.punish_until
            and e.distance>=1.7 and e.distance<=player.replica.combat:GetAttackRangeWithWeapon()+target.entity:GetPhysicsRadius(0) then
            -- Allow the extra hit only when there is time to reach the bait distance
            -- before the projected impact of the next observed attack cycle.
            local retreat=profile.bait_range-e.distance
            local earliest=math.max(t,e.next_attack or t)
            if earliest+melee_release_delay+retreat/6+0.1<e.punish_until+profile.strike then
                local dx,dz=px-target.x,pz-target.z
                local scale=retreat/e.distance
                extra_beefalo_swing=ground(px,pz,px+dx*scale,pz+dz*scale,api.lights(),true)
            end
        end
        local can_swing=extra_beefalo_swing or target.prefab=="mole" and not target.entity:HasTag("noattack") or profile.rook or profile.bishop or profile.knight and target.animation=="taunt"
            or pressure or e.opening or spider_lock or taunt_opening or e.phase=="punish" and e.cycle_swings<profile.hits
            and t+budget<(e.punish_until or 0)
        local shadow_opening=profile.shadow and not e.pending_shadow_use and not target.shadow_entry_spent
            and available_shadow(target,player,true) and (weapon.prefab~="axe" or api.axe_state()~=nil)
        local shadow_counter=profile.shadow and target.strike_cleared_at and target.shadow_counter_spent~=target.strike_cleared_at
            and t<target.strike_cleared_at+profile.punish and available_shadow(target,player)
        if profile.shadow then can_swing=shadow_opening or shadow_counter end
        if profile.bee then can_swing=target.visible and not target.attacking end
        if profile.monkey then
            local after_bait = e.monkey_baited == target.id and not target.attacking
            local group_window = e.phase == "punish" and e.cycle_swings < profile.hits
                and t + budget + math.max(0,e.distance-own_range)/6 < (e.punish_until or 0)
            can_swing = after_bait and (unresolved == 1 or group_window)
        end
        if can_swing and profile.shadow and not shadow_opening and visible_alive>1 then
            -- A counter includes the time to close and register it. Bait an
            -- armed second shadow before swinging into its next commitment.
            local window=0.35+math.max(0,e.distance-own_range)/6
            for _,r in pairs(e.opponents) do
                local other=profile_for(r)
                if r~=target and other.shadow and r.visible and not r.dead and r.animation~="appear" and r.animation~="disappear"
                    and distance(px,pz,r.x,r.z)<3.6+window*other.speed
                    and (not r.commit_at or r.commit_at+other.shadow_period<t+window) then
                    can_swing=false; break
                end
            end
        end
        if knight_window then can_swing=knight_can_land and e.knight_requests<2 end
        if profile.knight and target.animation=="taunt" then
            -- Hits can interrupt the taunt from frame 30. Leave time to reach
            -- the edge of melee and land one swing before that opening closes.
            local close=math.max(0,e.distance-own_range)/6
            can_swing=(target.frame or 30)/30+close+profile.swing_budget<1
        end
        -- Wait for a shadow to cross the web, void or edge of torchlight.
        -- A blocked approach is not a strike. Issuing a dodge every frame
        -- can push Wilson onto creep. Incoming strikes are handled above.
        local function wait_for_shadow(x,z)
            if not profile.shadow or ground(px,pz,x,z,api.lights()) and not api.escape_webbed(x,z) then return false end
            if player:HasTag("moving") and not e.bait_stopped then api.stop(); e.bait_stopped=true end
            if e.phase~="bait" then phase(e,"bait","wait on clear ground for the shadow") end
            return true
        end
        if not can_swing then
            phase(e,"bait","wait in range for a committed attack")
            if e.prefab=="tallbird" then circle_bait(e,mobs,target); return end
            if target.frankenpig then
                close_pig_shoulder(e,target,px,pz)
                return
            end
            -- A bounded retreat makes room for the next windup, then stops so
            -- the pursuing bird can commit. Do not meet it at collision range.
            if profile.bait_range then
                local wanted=profile.bait_range
                if e.prefab=="beefalo" and e.distance<wanted-0.15 and api.world_phase()=="night" then
                    if t<(e.bait_check_at or 0) or t<(e.move_retry or 0) then return end
                    e.bait_check_at=t+0.25
                    local lights=api.lights()
                    if #lights>0 then lit_beefalo_bait(e,mobs,target,px,pz,lights); return end
                end
                if e.distance<wanted-0.15 or (e.herd_return_trigger or not targeting(target.entity,player))
                    and e.distance>wanted+0.3 then
                    local step=e.distance-wanted
                    if step<0 then step=-math.max(1.2,-step) end
                    local ratio=step/math.max(0.1,e.distance)
                    local x,z=px+(target.x-px)*ratio,pz+(target.z-pz)*ratio
                    if wait_for_shadow(x,z) then return end
                    if e.prefab~="beefalo" and not profile.monkey or ground(px,pz,x,z,api.lights()) then move(e,x,z,false)
                    elseif player:HasTag("moving") then api.stop() end
                elseif player:HasTag("moving") and not e.bait_stopped then api.stop(); e.bait_stopped=true end
                return
            end
            if e.distance>2.6 then
                local ratio=(e.distance-2.3)/e.distance
                move(e,px+(target.x-px)*ratio,pz+(target.z-pz)*ratio,false)
            elseif player:HasTag("moving") and not e.bait_stopped then api.stop(); e.bait_stopped=true end
            return
        end
        local mob=target.entity
        local large=e.prefab=="tallbird" or e.prefab=="beefalo"
        local mobile_light = target.prefab=="mole" and api.lantern_ready and api.lantern_ready()
        local range=math.max(0.6,player.replica.combat:GetAttackRangeWithWeapon()+mob:GetPhysicsRadius(0)-(large and 0 or 0.5))
        local arrival_attack=e.distance<=range+0.15
        local buffered_approach=arrival_attack and not profile.knight or pressure and target.prefab=="spider" and e.distance<=4
            or profile.shadow and (shadow_opening or shadow_counter) and e.distance<=5
            or profile.bee and e.distance<=4.8
            or knight_window and knight_can_land and target.animation=="atk" and e.distance<=4.8
            or (e.prefab=="tallbird" or target.frankenpig) and (e.phase=="punish" or taunt_opening) and e.distance<=5
        if e.distance>range and buffered_approach then
            local ratio=(e.distance-range)/e.distance
            local x,z=px+(target.x-px)*ratio,pz+(target.z-pz)*ratio
            if wait_for_shadow(x,z) then return end
            if not profile.shadow and not ground(px,pz,x,z,api.lights(),mobile_light) then
                e.last_error="Buffered attack approach blocked; repositioning"
                dodge(e,mobs,target,false)
                return
            end
        end
        if e.distance>range and not buffered_approach then
            -- A moving knight may stop to taunt. Aim just inside melee range
            -- so a successful approach leaves room for the frame-14 dodge.
            local wanted=profile.knight and range-0.15 or range
            if e.opening and e.prefab=="tallbird" and target.animation~="taunt" then wanted=4.2 end
            if e.distance<=wanted+0.15 then
                if player:HasTag("moving") and not e.bait_stopped then api.stop(); e.bait_stopped=true end
                return
            end
            local ratio=(e.distance-wanted)/e.distance
            local stop_at_range=large or profile.knight or profile.bee or profile.shadow
            local x,z=stop_at_range and px+(target.x-px)*ratio or target.x,
                stop_at_range and pz+(target.z-pz)*ratio or target.z
            if wait_for_shadow(x,z) then return end
            if profile.shadow or ground(px,pz,x,z,api.lights(),mobile_light) then move(e,x,z,false)
            else e.last_error="Approach route blocked; repositioning"; dodge(e,mobs,target,false) end
            return
        end
        if t<(e.next_attack or 0) or player.replica.combat:InCooldown() then return end
        if e.herd_stats and e.herd_stats.split and not e.opening then
            for _,other in pairs(e.opponents) do
                if other.herd_separated and not other.dead and distance(other.x,other.z,target.x,target.z)<=sharing_radius()+2 then
                    -- The idle partner may wander back between split and
                    -- first impact. Re-open the non-damaging pull immediately.
                    e.herd_retreat,e.herd_sole,e.herd_return_trigger=true,nil,nil
                    return
                end
            end
        end
        if api.disposition then
            local flag,reason=api.disposition(mob)
            if mob.prefab=="minotaur" or flag=="safe" or flag=="ignore"
                and (reason=="target override" or reason=="prefab override" or e.policy_hunt and mob.GUID~=e.target_id) then
                e.avoidance,e.disengaging,e.avoidance_prefabs[mob.prefab]=true,true,true
                return
            end
        end
        local hold=pressure or profile.rook or profile.bishop and e.distance<=range
        if dispatch(e,hold and api.attack_held or api.attack,mob,pressure and e.distance>range+0.15) then
            if e.herd_return_trigger then
                e.herd_stats.returned={target_id=tostring(mob.GUID),trigger=e.herd_return_trigger,
                    elapsed=t-e.herd_stats.split.at,world_phase=api.world_phase(),at=t}
                event("herd_return",e.herd_stats.returned)
                e.herd_return_trigger=nil
            end
            e.bait_x,e.bait_z=nil,nil
            e.swing_opening=large and (e.opening or taunt_opening)
            e.swing_commit_at=target.commit_at
            if taunt_opening then
                e.taunt_used=target.taunt_at
                phase(e,"opening","visible tallbird hostility windup")
            end
            e.attempts=e.attempts+1; e.swing_at,e.swing_seen=t,false
            -- A later strike makes any outstanding debit ambiguous.
            if e.pending_shadow_use then uncertain_axe_receipt(e); e.pending_shadow_use=nil end
            if profile.shadow then
                target.shadow_entry_spent=true
                target.shadow_counter_spent=target.strike_cleared_at
                e.shadow_opening=shadow_opening and not shadow_counter
                event(e.shadow_opening and "shadow_opening_requested" or "shadow_counter_requested",
                    {target_id=tostring(target.id),distance=e.distance,
                        unattributed=e.shadow_opening and (weapon.prefab~="axe" or e.receipt_uncertain) or nil})
            end
            if knight_window and target.animation~="taunt" then
                e.knight_requests=e.knight_requests+1
                e.knight_swing=api.axe_state()~=nil and not e.receipt_uncertain and target.commit_at or nil
                e.knight_swing_started=nil
            end
            e.swing_target_id,e.recovery_cancelled=target.id,false
            e.swing_axe,e.swing_registered=api.axe_state(),false
            e.next_attack=t+math.max(0.4,player.replica.combat:MinAttackPeriod())
            event("attack_requested",{target_id=tostring(mob.GUID),distance=e.distance,phase=e.phase,
                window_remaining=e.punish_until and e.punish_until-t or nil,swing_allowance=budget,
                swing_id=e.trial_recovery and e.attempts or nil, hand=e.trial_recovery and api.trial_weapon() or nil,
                x=e.trial_recovery and px or nil, z=e.trial_recovery and pz or nil,
                repeat_swing=repeat_swing,extra_beefalo_swing=extra_beefalo_swing or nil,
                buffered_approach=buffered_approach,taunt_opening=taunt_opening})
        end
    end
    return self
end
