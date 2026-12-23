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
        minotaur = {minotaur = true, dodge = 7.5},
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
        if not pending or (not exposed and self.encounter and self.encounter.prefab == "minotaur") then
            self.floor_escape = nil
            if not pending then api.stop() end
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
        local mino_ax = self.encounter and self.encounter.prefab == "minotaur" and self.encounter.arena_x or nil
        local mino_az = mino_ax and self.encounter.arena_z or nil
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
                and ground(px, pz, x, z, lights, true) then best = {x=x, z=z, clearance=clearance, score=score} end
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

    local guardian_anims = {
        "stun_pre", "stun_jump_pre", "stun_loop", "stun_hit", "stun_pst",
        "jump_atk_pre", "jump_atk_loop", "jump_atk_pst",
        "atk_pre", "paw_loop", "atk", "gore", "bite", "taunt", "hit", "walk_loop", "idle",
    }
    local function guardian_anim(mob)
        local anim = mob and mob.AnimState
        if not anim then return nil, nil end
        for _, name in ipairs(guardian_anims) do
            if anim:IsCurrentAnimation(name) then
                return name, anim:GetCurrentAnimationFrame()
            end
        end
        return nil, anim:GetCurrentAnimationFrame()
    end
    local function guardian_passable(x, z, tight)
        local map = G.TheWorld and G.TheWorld.Map
        if not map or not map:IsPassableAtPoint(x, 0, z) then return false end
        local m = tight and 0.70 or 1.5
        for _, off in ipairs({{m, 0}, {-m, 0}, {0, m}, {0, -m}}) do
            if not map:IsPassableAtPoint(x + off[1], 0, z + off[2]) then return false end
        end
        if api.escape_webbed and api.escape_webbed(x, z) then return false end
        return true
    end
    local function guardian_min_dist(x, z, list)
        local best = math.huge
        for _, item in ipairs(list) do
            local d = distance(x, z, item.x, item.z)
            if d < best then best = d end
        end
        return best
    end
    local function guardian_tentacle_danger(x, z, tentacles)
        for _, tent in ipairs(tentacles) do
            local r = tent.danger_r or 5.2
            if distance(x, z, tent.x, tent.z) < r then return true, tent end
        end
        return false, nil
    end
    local function guardian_tentacle_blocks(px, pz, tx, tz, tentacles)
        local dx, dz = tx - px, tz - pz
        local len = math.sqrt(dx * dx + dz * dz)
        if len < 0.8 then return nil end
        local ux, uz = dx / len, dz / len
        local hit_t, best_proj = nil, math.huge
        for _, tent in ipairs(tentacles) do
            local rx, rz = tent.x - px, tent.z - pz
            local proj = rx * ux + rz * uz
            if proj > 0.2 and proj < len - 0.2 then
                local perp = math.abs(rx * (-uz) + rz * ux)
                local block_r = (tent.danger_r or 5.2) - 0.4
                if perp < block_r and proj < best_proj then
                    hit_t, best_proj = tent, proj
                end
            end
        end
        return hit_t
    end
    local function guardian_pillar_clear(x, z, pillars, perm_r, rock_r)
        local pr = perm_r or 2.95
        local rr = rock_r or 1.85
        for _, p in ipairs(pillars) do
            if distance(x, z, p.x, p.z) < (p.permanent and pr or rr) then return false end
        end
        return true
    end
    local function guardian_safe_pt(x, z, tentacles, pillars, lx, lz, max_light_dist, ax, az, max_arena_dist, tight)
        if not guardian_passable(x, z, tight) then return false end
        if guardian_tentacle_danger(x, z, tentacles) then return false end
        if not guardian_pillar_clear(x, z, pillars, 2.95, 1.85) then return false end
        if lx and max_light_dist and distance(x, z, lx, lz) > max_light_dist then return false end
        if ax and max_arena_dist then
            -- Never step onto the West labyrinth bridge (x < ax - 15.0 near z = az), while allowing the real navigable rim behind corner pillars!
            if x < ax - 15.0 and math.abs(z - az) < 4.5 then return false end
            local box = math.min(tight and 16.3 or 15.5, max_arena_dist)
            if math.abs(x - ax) > box or math.abs(z - az) > box then return false end
        end
        return true
    end
    local function guardian_pillar_blocks(gx, gz, px, pz, pillars, width)
        local dx, dz = px - gx, pz - gz
        local len = math.sqrt(dx * dx + dz * dz)
        if len < 0.5 then return nil end
        local ux, uz = dx / len, dz / len
        local min_proj = width and 0.3 or 1.5
        for _, p in ipairs(pillars) do
            if width or p.barrier then
                local rx, rz = p.x - gx, p.z - gz
                local proj = rx * ux + rz * uz
                if proj > min_proj and proj < len - 0.3 then
                    local perp = math.abs(rx * (-uz) + rz * ux)
                    -- pillar_ruins has MakeObstaclePhysics(2.35) (+ AG 2.2 = 4.55u); ruins_cavein_obstacle has maxradius=1.0 (+ AG 2.2 = 3.20u).
                    -- For charge-blocking (width == nil): use tight 2.20u (pillar_ruins) / 1.65u (fallen column) so hold_behind_pillar ONLY holds when genuinely dead-center (Attempt 196 230.9s edge gore!)
                    -- For movement-blocking (width ~= nil): 2.90u / 1.95u seals impassable <4.35u pillar+boulder gaps so Wilson routes around the open side!
                    local pw = width and (p.permanent and math.max(width, 2.90) or math.max(width, 1.95)) or (p.permanent and 2.20 or 1.65)
                    if perp < pw then return p end
                end
            end
        end
        return nil
    end
    local function guardian_segment_clears(px, pz, tx, tz, gx, gz, min_clear)
        local dx, dz = tx - px, tz - pz
        local len_sq = dx * dx + dz * dz
        if len_sq < 0.01 then return distance(px, pz, gx, gz) >= min_clear end
        local t = math.max(0, math.min(1, ((gx - px) * dx + (gz - pz) * dz) / len_sq))
        local cx, cz = px + dx * t, pz + dz * t
        return distance(cx, cz, gx, gz) >= min_clear
    end
    local function guardian_pillar_hide(p, gx, gz, tentacles, pillars, ax, az)
        local dx, dz = p.x - gx, p.z - gz
        local len = math.sqrt(dx * dx + dz * dz)
        if len < 0.5 then return nil, nil end
        local ux, uz = dx / len, dz / len
        local offsets = p.permanent and {3.35, 3.6, 3.15} or {2.25, 2.0, 2.55}
        -- Try dead-center behind pillar first; if a cliff edge cuts off 0 deg, try +/-15 deg shoulders that STILL physically block AG's charge!
        local angs = {0, 0.26, -0.26}
        for _, da in ipairs(angs) do
            local ca, sa = math.cos(da), math.sin(da)
            local rux, ruz = ux * ca - uz * sa, ux * sa + uz * ca
            for _, offset in ipairs(offsets) do
                local hx, hz = p.x + rux * offset, p.z + ruz * offset
                local pinched, near_boulders = false, 0
                for _, p2 in ipairs(pillars) do
                    if p2 ~= p then
                        local dp2 = distance(hx, hz, p2.x, p2.z)
                        -- Reject genuinely pinched cracks while NOT falsely discarding valid columns near loose fallen boulders
                        -- (boulder radius=1.0 + player=0.5 = 1.5u; pillar=2.35 + 0.5 = 2.85u; esc_open >= 1 still enforces open lateral exit!).
                        local min_p2 = p.permanent and (p2.permanent and 4.6 or 2.6) or (p2.permanent and 3.2 or 2.2)
                        if dp2 < min_p2 then pinched = true; break end
                        if not p2.permanent and (dp2 < 6.8 or distance(p.x, p.z, p2.x, p2.z) < 6.2) then near_boulders = near_boulders + 1 end
                    end
                end
                local esc_open = (p.permanent and near_boulders == 0) and 1 or 0
                if not pinched and esc_open == 0 then
                    local esc_step = p.permanent and 3.6 or 3.2
                    -- Check both pure 90 deg lateral exit AND 55 deg inward-rim exit (pure 90 deg at a corner pillar steps off the cliff even when South/East rim is wide open!)
                    for _, sgn in ipairs({1, -1}) do
                        for _, ep in ipairs({{1.0, 0.0}, {0.82, -0.57}}) do
                            local ex = hx + ((-ruz) * sgn * ep[1] + rux * ep[2]) * esc_step
                            local ez = hz + (rux * sgn * ep[1] + ruz * ep[2]) * esc_step
                            if guardian_passable(ex, ez, true) and guardian_pillar_clear(ex, ez, pillars, 2.95, 1.85)
                                and not guardian_pillar_blocks(hx, hz, ex, ez, pillars, 1.75) then
                                esc_open = esc_open + 1; break
                            end
                        end
                    end
                end
                if not pinched and esc_open >= 1
                    and (da == 0 or guardian_pillar_blocks(gx, gz, hx, hz, pillars) == p)
                    and guardian_safe_pt(hx, hz, tentacles, pillars, nil, nil, nil, ax, az, ax and 19.5 or nil, true) then
                    return hx, hz
                end
            end
        end
        return nil, nil
    end
    local function guardian_steer_around_pillar(px, pz, tx, tz, pillars, tentacles, ax, az, no_short, gx, gz)
        local dx, dz = tx - px, tz - pz
        local len = math.sqrt(dx * dx + dz * dz)
        if len < 0.8 then return tx, tz end
        local ux, uz = dx / len, dz / len
        local hit_p, best_proj = nil, math.huge
        for _, p in ipairs(pillars) do
            local rx, rz = p.x - px, p.z - pz
            local proj = rx * ux + rz * uz
            if proj > 0.2 and proj < len - 0.3 then
                local perp = math.abs(rx * (-uz) + rz * ux)
                local hit_r = p.permanent and 2.85 or 1.95
                if perp < hit_r and proj < best_proj then
                    hit_p, best_proj = p, proj
                end
            end
        end
        if not hit_p then
            -- Also steer wide around any Phase 2 bigshadowtentacle / minotaur_blood_big blocking the direct path,
            -- EXCEPT during active charge dodges (no_short == true), which already score tentacles in guardian_perp_dodge
            -- (otherwise a 6.1u tentacle overwrites a clean perpendicular dodge into AG's 17 u/s charge ray — Attempt 191 473.7s!)
            local hit_t = (not no_short) and tentacles and guardian_tentacle_blocks(px, pz, tx, tz, tentacles)
            if hit_t then
                local best_x, best_z, best_sc = nil, nil, -math.huge
                local clear_r = (hit_t.danger_r or 5.2) + 0.9
                for _, sign in ipairs({1, -1}) do
                    for _, off in ipairs({clear_r, clear_r + 1.2, clear_r - 0.6}) do
                        local wx = hit_t.x + (-uz) * sign * off + ux * 1.2
                        local wz = hit_t.z + ux * sign * off + uz * 1.2
                        if guardian_passable(wx, wz, true) and not guardian_tentacle_danger(wx, wz, tentacles)
                            and guardian_pillar_clear(wx, wz, pillars, 2.65, 1.65) then
                            local sc = -distance(px, pz, wx, wz) - distance(wx, wz, tx, tz) * 0.5
                            if ax and (math.abs(wx - ax) > 14.5 or math.abs(wz - az) > 14.5) then sc = sc - 14 end
                            if sc > best_sc then best_x, best_z, best_sc = wx, wz, sc end
                        end
                    end
                end
                if best_x then return best_x, best_z end
            end
            return tx, tz
        end
        -- Pick wide tangent waypoint around pillar_ruins (radius 2.35 + player 0.5 = 2.85u) or cave-in boulder (1.0 + 0.5 = 1.50u),
        -- verifying the straight chord from (px, pz) -> (wx, wz) clears hit_p so Wilson NEVER clips the pillar edge!
        -- Include negative fwd_offs (-1.6..-3.3) as Pass-2 fallback (skipped on charge dodges so sprints never truncate short!).
        local best_x, best_z, best_sc = nil, nil, -math.huge
        local hit_clear = hit_p.permanent and 2.86 or 1.75
        local dp_now = distance(px, pz, hit_p.x, hit_p.z)
        local seg_clear = math.min(hit_clear, math.max(1.5, dp_now - 0.05))
        local side_dot = (-uz) * (px - hit_p.x) + ux * (pz - hit_p.z)
        local offs = hit_p.permanent and {3.2, 4.0, 5.0} or {2.2, 3.2, 4.5, 5.8}
        local fwd_primary = {1.5, 0.7, 0.0, -0.7}
        local fwd_fallback = {-1.6, -2.5, -3.3}
        local function eval_wp(wx, wz, rock_r, sign)
            if guardian_passable(wx, wz, true) and not guardian_tentacle_danger(wx, wz, tentacles)
                and guardian_pillar_clear(wx, wz, pillars, 2.95, rock_r)
                and guardian_segment_clears(px, pz, wx, wz, hit_p.x, hit_p.z, seg_clear) then
                -- During a charge dodge (no_short + gx), NEVER steer around a corner pillar straight onto AG's 17 u/s charge line!
                local ag_pen = 0
                if no_short and gx and gz then
                    local wd = distance(px, pz, wx, wz)
                    local gd = distance(px, pz, gx, gz)
                    if wd > 0.2 and gd > 0.2 then
                        local dot_ag = ((wx - px) * (gx - px) + (wz - pz) * (gz - pz)) / (wd * gd)
                        if dot_ag > 0.30 then ag_pen = -120 end
                    end
                end
                local blk_pen = guardian_pillar_blocks(px, pz, wx, wz, pillars, 1.75) and -40 or 0
                local side_b = (sign and math.abs(side_dot) > 0.35 and ((side_dot > 0 and sign == 1) or (side_dot < 0 and sign == -1))) and 4.0 or 0.0
                local sc = -distance(px, pz, wx, wz) * 0.7 - distance(wx, wz, tx, tz) * 1.1 + blk_pen + side_b + ag_pen
                if ax and (math.abs(wx - ax) > 15.6 or math.abs(wz - az) > 15.6) then sc = sc - 12 end
                if sc > best_sc then best_x, best_z, best_sc = wx, wz, sc end
            end
        end
        for _, rock_r in ipairs({1.85, 1.55}) do
            for _, sign in ipairs({1, -1}) do
                for _, off in ipairs(offs) do
                    for _, fwd in ipairs(fwd_primary) do
                        eval_wp(hit_p.x + (-uz) * sign * off + ux * fwd, hit_p.z + ux * sign * off + uz * fwd, rock_r, sign)
                    end
                end
            end
            if not best_x and not no_short and dp_now <= 4.3 then
                for _, sign in ipairs({1, -1}) do
                    for _, off in ipairs(offs) do
                        for _, fwd in ipairs(fwd_fallback) do
                            eval_wp(hit_p.x + (-uz) * sign * off + ux * fwd, hit_p.z + ux * sign * off + uz * fwd, rock_r, sign)
                        end
                    end
                end
            end
            if not best_x and not no_short and dp_now > 0.1 and dp_now <= 4.3 then
                local rux, ruz = (px - hit_p.x) / dp_now, (pz - hit_p.z) / dp_now
                -- Include pure-tangent (0.15, 0.99) and slight-inward (-0.12, 0.99) rim escapes so hiding at a cliff edge behind an outer pillar
                -- NEVER pushes all waypoints over the void cliff (fixing Attempt 161 Stun #8 4s pillar freeze)!
                for _, ang_pair in ipairs({{0.65, 0.76}, {0.20, 0.98}, {-0.10, 0.995}}) do
                    local c_out, c_tan = ang_pair[1], ang_pair[2]
                    for _, sign in ipairs({1, -1}) do
                        for _, off in ipairs({3.4, 4.0, 4.6}) do
                            eval_wp(hit_p.x + (rux * c_out - ruz * sign * c_tan) * off, hit_p.z + (ruz * c_out + rux * sign * c_tan) * off, rock_r, sign)
                        end
                    end
                    if best_x then break end
                end
            end
            if best_x then break end
        end
        if best_x then return best_x, best_z end
        return tx, tz
    end
    local function guardian_commit_move(e, px, pz, tx, tz, t, hold_sec, force, pillars, tentacles, ax, az, kind, gx, gz)
        if not tx then return end
        local is_charge_dodge = kind == "charge_perp" or kind == "charge_open"
        if pillars then tx, tz = guardian_steer_around_pillar(px, pz, tx, tz, pillars, tentacles or {}, ax, az, is_charge_dodge, gx, gz) end
        -- Urgent dodges MUST bypass move()'s 0.35s throttle (otherwise move() silently drops the dodge while Wilson keeps walking into a shadow/AG!)
        if force then e.move_retry = 0 end
        if move(e, tx, tz, force, true) then
            e.dodge_tx, e.dodge_tz, e.dodge_until = tx, tz, t + (hold_sec or 0.85)
            e.dodge_kind = kind
            e.dodge_set_at = t
            e.dodge_prog_x, e.dodge_prog_z, e.dodge_prog_at = px, pz, t
        end
    end
    local function guardian_continue_dodge(e, px, pz, t)
        local stop_r = (e.dodge_kind == "shadow") and 0.65 or 1.2
        if e.dodge_tx and t < (e.dodge_until or 0) and distance(px, pz, e.dodge_tx, e.dodge_tz) > stop_r then
            -- Never blacklist a tentacle escape direction on 1-tick lag, but detect boulder/pillar wedges fast (0.32s = 1.92u open sprint; <0.65u means physically blocked!).
            local is_tent = e.dodge_kind == "tentacle"
            local stuck_sec = is_tent and 0.32 or 0.35
            local min_prog = is_tent and 0.65 or 0.5
            if e.dodge_prog_at and t - e.dodge_prog_at >= stuck_sec then
                if distance(px, pz, e.dodge_prog_x, e.dodge_prog_z) < min_prog then
                    -- Pinned against Guardian/pillar! Blacklist this blocked direction for 2.0s (remembering up to 6 angles so we never ping-pong!)
                    local bdx, bdz = e.dodge_tx - px, e.dodge_tz - pz
                    local bl = math.max(0.1, math.sqrt(bdx * bdx + bdz * bdz))
                    e.blocked_dx, e.blocked_dz, e.blocked_until = bdx / bl, bdz / bl, t + 2.0
                    e.blocked_dirs = e.blocked_dirs or {}
                    e.blocked_dirs[#e.blocked_dirs + 1] = {dx = bdx / bl, dz = bdz / bl, until_t = t + 2.0}
                    if #e.blocked_dirs > 6 then table.remove(e.blocked_dirs, 1) end
                    e.dodge_tx, e.dodge_tz, e.dodge_until = nil, nil, nil
                    return false
                end
                e.dodge_prog_x, e.dodge_prog_z, e.dodge_prog_at = px, pz, t
            end
            if not G.ThePlayer:HasTag("moving") then
                -- If a shadow/tentacle hit-flinch cancelled server locomotion mid-dodge, bypass move()'s 0.35s throttle after initial RPC replication grace!
                local flinch_grace = (e.dodge_kind == "charge_perp" or e.dodge_kind == "charge_open" or e.dodge_kind == "bite_escape") and 0.08 or 0.12
                if (e.dodge_kind == "charge_perp" or e.dodge_kind == "charge_open" or e.dodge_kind == "tentacle"
                    or e.dodge_kind == "shadow" or e.dodge_kind == "bite_escape" or e.dodge_kind == "melee")
                    and (t - (e.dodge_set_at or 0)) >= flinch_grace and t >= (e.dodge_resume_at or 0) then
                    e.move_retry = 0
                    e.dodge_resume_at = t + 0.15
                end
                move(e, e.dodge_tx, e.dodge_tz, true, true)
            end
            return true
        end
        e.dodge_tx, e.dodge_tz, e.dodge_until = nil, nil, nil
        return false
    end
    local function guardian_perp_dodge(px, pz, gx, gz, tentacles, pillars, lx, lz, ax, az, step_len, prefer_sign, shadows, diag_away, lock_side)
        local dx, dz = px - gx, pz - gz
        local len = math.max(0.1, math.sqrt(dx * dx + dz * dz))
        local ux, uz = dx / len, dz / len
        local rad = step_len or 12.0
        -- Analytical optimum against 17 u/s charge at 6 u/s walk speed: cos(theta*) = 6/17 = 0.353, sin(theta*) = 0.936!
        -- Pick the perpendicular side (s = +1 or -1) with the longest safe runway inside the arena box (never reversing mid-charge).
        local s = prefer_sign or 1
        local dirs
        if diag_away then
            -- Stage 1 of open-ground paw_loop: run STRAIGHT AWAY to maximize D_launch without telegraphing our sideways escape to AG's rotation;
            -- include pure perpendicular 90 deg fallbacks so Wilson curves cleanly inside the arena instead of backing nose-first into a cliff wall!
            dirs = {
                {ux, uz, s},
                {-uz * s * 0.35 + ux * 0.94, ux * s * 0.35 + uz * 0.94, s},
                {uz * s * 0.35 + ux * 0.94, -ux * s * 0.35 + uz * 0.94, -s},
                {-uz * s * 0.70 + ux * 0.71, ux * s * 0.70 + uz * 0.71, s},
                {uz * s * 0.70 + ux * 0.71, -ux * s * 0.70 + uz * 0.71, -s},
                {-uz * s * 0.936 + ux * 0.353, ux * s * 0.936 + uz * 0.353, s},
                {uz * s * 0.936 + ux * 0.353, -ux * s * 0.936 + uz * 0.353, -s},
                {-uz * s, ux * s, s},
                {uz * s, -ux * s, -s},
            }
            if len >= 13.0 then
                -- When pinned in a corner at dist>=13u by cliff + pillar + tentacles (Attempt 197 368s NW corner!), allow 105 deg inward escape into tentacle-free center!
                dirs[#dirs + 1] = {-uz * s * 0.966 - ux * 0.259, ux * s * 0.966 - uz * 0.259, s}
                dirs[#dirs + 1] = {uz * s * 0.966 - ux * 0.259, -ux * s * 0.966 - uz * 0.259, -s}
            end
        else
            -- NEVER include straight-away {ux, uz} in charge_perp/sidestep_charge! You CANNOT outrun a 17 u/s bull at 6 u/s in a straight line!
            -- Analytical optimum against 17 u/s charge at 6 u/s: d_min/D = 6*sin(th)/sqrt(325 - 204*cos(th)):
            -- 69.3 deg = 0.3529 (global max), 53.1 deg = 0.3401, 90 deg = 0.3328, 105 deg = 0.2981 (edge-escape fallback only).
            dirs = {
                {-uz * s * 0.936 + ux * 0.353, ux * s * 0.936 + uz * 0.353, s},
                {uz * s * 0.936 + ux * 0.353, -ux * s * 0.936 + uz * 0.353, -s},
                {-uz * s, ux * s, s},
                {uz * s, -ux * s, -s},
                {-uz * s * 0.80 + ux * 0.60, ux * s * 0.80 + uz * 0.60, s},
                {uz * s * 0.80 + ux * 0.60, -ux * s * 0.80 + uz * 0.60, -s},
                {-uz * s * 0.966 - ux * 0.259, ux * s * 0.966 - uz * 0.259, s},
                {uz * s * 0.966 - ux * 0.259, -ux * s * 0.966 - uz * 0.259, -s},
            }
        end
        local function clears_shadows(sx, sz, d_vec, r)
            if not shadows then return true end
            local step_f = math.min(3.2, r)
            local fx, fz = px + d_vec[1] * step_f, pz + d_vec[2] * step_f
            for _, sh in ipairs(shadows) do
                local sh_d0 = distance(px, pz, sh.x, sh.z)
                local cr = sh.attacking and (sh.is_ruins and 4.35 or 3.75) or ((sh.is_beak or sh.is_ruins) and 3.2 or 2.4)
                local seg_r = math.min(cr, math.max(0.5, sh_d0 - 0.10))
                if not guardian_segment_clears(px, pz, sx, sz, sh.x, sh.z, seg_r) then return false end
                if diag_away and sh.attacking and distance(fx, fz, sh.x, sh.z) < math.min(cr, sh_d0 + math.min(2.4, r * 0.7)) then return false end
                if distance(sx, sz, sh.x, sh.z) < cr then return false end
            end
            return true
        end
        local function shadow_dodge_pen(sx, sz, d_vec, r)
            if not shadows then return 0 end
            local step_f = math.min(3.2, r)
            local fx, fz = px + d_vec[1] * step_f, pz + d_vec[2] * step_f
            local pen = 0
            for _, sh in ipairs(shadows) do
                local sh_d0 = distance(px, pz, sh.x, sh.z)
                local atk_r = sh.is_ruins and 4.4 or 3.9
                local seg_r = math.min(sh.attacking and atk_r or 2.6, math.max(0.5, sh_d0 - 0.10))
                if sh.attacking then
                    local mid_d = distance(fx, fz, sh.x, sh.z)
                    if not guardian_segment_clears(px, pz, sx, sz, sh.x, sh.z, seg_r) then pen = pen - (diag_away and 100 or 45) end
                    if mid_d < atk_r then pen = pen - (atk_r - mid_d) * (diag_away and 35 or 28) end
                    if distance(sx, sz, sh.x, sh.z) < atk_r then pen = pen - (diag_away and 35 or 20) end
                elseif not guardian_segment_clears(px, pz, sx, sz, sh.x, sh.z, math.min(2.6, math.max(0.5, sh_d0 - 0.10))) then
                    pen = pen - (diag_away and 28 or 10)
                end
            end
            return pen
        end
        -- Pass 1: clears shadows AND tentacles (>=6.5u, NEVER inward idx 7/8); Pass 2: clears tentacles (>=6.5u);
        -- Pass 3: short tentacle-free escape (>=4.5u, STILL avoids whipping tentacles! Attempt 197 369s NW corner tentacle-suicide fix!);
        -- Pass 4: ignoring tentacles (>=6.5u); Pass 5: short cliff-edge perpendicular (>=3.5u); Pass 6: absolute last-resort inward idx 7/8!
        local radii = {rad, 12.5, 10.5, 8.5, 6.5, 5.2, 4.5, 3.5}
        for _, pass in ipairs({1, 2, 3, 4, 5, 6}) do
            local bx, bz, bsign, bsc = nil, nil, s, -math.huge
            local min_r = (pass == 3) and 4.5 or (pass <= 4 and 6.5 or 3.5)
            local strict_tent = pass <= 3
            for idx, d in ipairs(dirs) do
                if (not lock_side or d[3] == lock_side) and (diag_away or idx <= 6 or pass == 6) then
                    for _, r in ipairs(radii) do
                        if r >= min_r then
                            local sx, sz = px + d[1] * r, pz + d[2] * r
                            local pt_ok = (strict_tent and guardian_safe_pt(sx, sz, tentacles, pillars, lx, lz, nil, ax, az, ax and 19.5 or nil))
                                or ((not strict_tent) and guardian_passable(sx, sz, true) and guardian_pillar_clear(sx, sz, pillars, 2.95, 1.65)
                                    and (not ax or (math.abs(sx - ax) <= 15.0 and math.abs(sz - az) <= 15.0)))
                            if pt_ok
                                and (pass == 6 or guardian_passable((px + sx) * 0.5, (pz + sz) * 0.5, true))
                                and (pass == 6 or not guardian_pillar_blocks(px, pz, sx, sz, pillars, 1.75))
                                and ((not strict_tent) or not guardian_tentacle_blocks(px, pz, sx, sz, tentacles))
                                and (pass >= 2 or clears_shadows(sx, sz, d, r)) then
                                local center_bonus = ax and (-distance(sx, sz, ax, az) * 0.25) or 0
                                local pref_bonus = (d[3] == s) and 1.2 or 0
                                local sh_pen = (pass >= 2) and shadow_dodge_pen(sx, sz, d, r) or 0
                                local tent_pen = ((not strict_tent) and (guardian_tentacle_blocks(px, pz, sx, sz, tentacles) or guardian_tentacle_danger(sx, sz, tentacles))) and -140 or 0
                                local sc
                                if diag_away then
                                    -- Stage 1 (charge_open): MAXIMIZE distance from AG at launch while curving smoothly inside the arena (never backing nose-first into a cliff wall or corner pillar!).
                                    local step8 = math.min(r, 8.0)
                                    local d8 = distance(px + d[1] * step8, pz + d[2] * step8, gx, gz)
                                    local ex = ax and math.abs(sx - ax) > 12.2
                                    local ez = ax and math.abs(sz - az) > 12.2
                                    local close_open = len < 10.5
                                    local edge_pen = (ex and ez) and (close_open and -36 or -76) or ((ex or ez) and (close_open and -14 or -38) or 0)
                                    -- If already near a cliff edge (>10.5u), penalize backing FURTHER outward into a corner trap (Attempt 189 325s SE corner gore!)
                                    if not close_open and ax and ((math.abs(px - ax) > 10.5 and math.abs(sx - ax) > math.abs(px - ax) + 0.5)
                                        or (math.abs(pz - az) > 10.5 and math.abs(sz - az) > math.abs(pz - az) + 0.5)) then
                                        edge_pen = edge_pen - 32
                                    end
                                    -- Bonus if our getaway run naturally pulls a ready fallen column between AG and Wilson (ONLY when d8 >= 12.5 so we never sacrifice launch distance!)
                                    local blk_col = d8 >= 12.5 and guardian_pillar_blocks(gx, gz, sx, sz, pillars) or nil
                                    local col_bait_b = (blk_col and blk_col.barrier and not blk_col.permanent) and 10 or 0
                                    sc = d8 * 4.5 + math.min(14.0, r) * 1.4 - (idx - 1) * 0.4 + pref_bonus + edge_pen + col_bait_b + sh_pen + tent_pen
                                else
                                    local cos_th = d[1] * ux + d[2] * uz
                                    local sin_th = math.abs(d[1] * (-uz) + d[2] * ux)
                                    local dmin_ratio = (6.0 * sin_th) / math.sqrt(325.0 - 204.0 * cos_th)
                                    local inward_pen = (idx >= 7) and -30.0 or 0.0
                                    local ex = ax and math.abs(sx - ax) > 13.4
                                    local ez = ax and math.abs(sz - az) > 13.4
                                    local edge_pen = (ex and ez) and -28.0 or ((ex or ez) and -12.0 or 0.0)
                                    sc = dmin_ratio * 60.0 + math.min(12.5, r) * 1.6 - (idx - 1) * 0.4 + pref_bonus + center_bonus + inward_pen + edge_pen + sh_pen + tent_pen
                                end
                                if sc > bsc then bx, bz, bsign, bsc = sx, sz, d[3], sc end
                                break
                            end
                        end
                    end
                end
            end
            if bx then return bx, bz, bsign end
        end
        return nil, nil, s
    end
    local function guardian_retreat(px, pz, gx, gz, tentacles, pillars, want_dist, avoid_pillar_line, lx, lz, ax, az, e, t, shadows)
        local cur_d = distance(px, pz, gx, gz)
        local bdx, bdz = nil, nil
        if e and e.blocked_until and t and t < e.blocked_until then bdx, bdz = e.blocked_dx, e.blocked_dz end
        local function not_blocked_dir(x, z)
            if not e or not e.blocked_dirs or not t then return true end
            local vx, vz = x - px, z - pz
            local vl = math.max(0.1, math.sqrt(vx * vx + vz * vz))
            local ux, uz = vx / vl, vz / vl
            for _, b in ipairs(e.blocked_dirs) do
                if t < b.until_t and (ux * b.dx + uz * b.dz) >= 0.70 then return false end
            end
            return true
        end
        local function shadow_bonus(x, z)
            if not shadows or #shadows == 0 then return 0 end
            local min_d, path_pen = math.huge, 0
            for _, sh in ipairs(shadows) do
                local d = distance(x, z, sh.x, sh.z)
                if d < min_d then min_d = d end
                local cr = sh.attacking and (sh.is_ruins and 4.9 or 4.4) or (sh.is_ruins and 3.4 or 2.8)
                if not guardian_segment_clears(px, pz, x, z, sh.x, sh.z, cr) then
                    path_pen = path_pen - (sh.attacking and 60 or 18)
                end
            end
            return math.min(7, min_d) * 2.2 + path_pen
        end
        local best_x, best_z, best_score = nil, nil, -math.huge
        local min_gain = cur_d < 5.5 and 0.45 or 1.0
        local near_edge = ax ~= nil and (math.abs(px - ax) > 13.8 or math.abs(pz - az) > 13.8)
        local ag_seg_r = math.min(5.2, math.max(0.5, cur_d - 0.15))
        for _, max_ld in ipairs({10.5, 14.0, nil}) do
            for _, rad in ipairs({6.5, 4.5, 8.5}) do
                for i = 0, 15 do
                    local ang = i * (math.pi / 8)
                    local x, z = px + math.cos(ang) * rad, pz + math.sin(ang) * rad
                    local dg = distance(x, z, gx, gz)
                    if not_blocked_dir(x, z) and dg > cur_d + min_gain and guardian_safe_pt(x, z, tentacles, pillars, lx, lz, max_ld, ax, az, ax and 19.5 or nil, near_edge)
                        and not guardian_pillar_blocks(px, pz, x, z, pillars, 1.75)
                        and guardian_segment_clears(px, pz, x, z, gx, gz, ag_seg_r) then
                        local tent_pen = guardian_tentacle_blocks(px, pz, x, z, tentacles) and -28 or 0
                        local boulder_pen = 0
                        for _, p in ipairs(pillars) do
                            if not p.permanent and distance(x, z, p.x, p.z) < 2.6 then boulder_pen = boulder_pen - 18 end
                        end
                        local step_x, step_z = px + math.cos(ang) * math.min(2.5, rad), pz + math.sin(ang) * math.min(2.5, rad)
                        local step_away_pen = distance(step_x, step_z, gx, gz) < cur_d + 0.25 and -40 or 0
                        local score = -math.abs(dg - want_dist) * 2.5 + math.min(10, guardian_min_dist(x, z, tentacles)) * 1.5 + shadow_bonus(x, z) + tent_pen + boulder_pen + step_away_pen
                        if lx then score = score - distance(x, z, lx, lz) * 0.6 end
                        if ax then
                            -- Escape toward the wide-open arena interior instead of backing deeper into a dead-end corner cliff behind a pillar!
                            score = score - distance(x, z, ax, az) * 1.15
                            local wx = math.abs(x - ax) > 12.2
                            local wz = math.abs(z - az) > 12.2
                            if wx and wz then score = score - 44 elseif wx or wz then score = score - 22 end
                        end
                        if avoid_pillar_line and guardian_pillar_blocks(gx, gz, x, z, pillars) then score = score - 10 end
                        if score > best_score then best_x, best_z, best_score = x, z, score end
                    end
                end
                if best_x then return best_x, best_z end
            end
        end
        -- Emergency fallback 1: any tight-passable point inside the arena box (allow inward/parallel moves if already on the >16u outer rim!)
        local box_x = ax and math.max(16.0, math.abs(px - ax)) or 16.0
        local box_z = ax and math.max(16.0, math.abs(pz - az)) or 16.0
        for _, rad in ipairs({5.5, 4.0, 2.8}) do
            for i = 0, 15 do
                local ang = i * (math.pi / 8)
                local x, z = px + math.cos(ang) * rad, pz + math.sin(ang) * rad
                local dg = distance(x, z, gx, gz)
                local in_box = not ax or (math.abs(x - ax) <= box_x and math.abs(z - az) <= box_z)
                if not_blocked_dir(x, z) and in_box and dg > (cur_d < 4.5 and (cur_d - 0.1) or (cur_d + 0.4)) and guardian_passable(x, z, true)
                    and guardian_pillar_clear(x, z, pillars, 2.95, 1.55)
                    and not guardian_pillar_blocks(px, pz, x, z, pillars, 1.55)
                    and guardian_segment_clears(px, pz, x, z, gx, gz, math.min(2.3, math.max(1.3, cur_d - 0.05))) then
                    local c_pen = 0
                    if ax then
                        local wx, wz = math.abs(x - ax) > 13.2, math.abs(z - az) > 13.2
                        c_pen = (wx and wz) and -28 or ((math.abs(x - ax) > 13.8 or math.abs(z - az) > 13.8) and -14 or 0)
                    end
                    local ag_clr_b = guardian_segment_clears(px, pz, x, z, gx, gz, ag_seg_r) and 35 or 0
                    local step_x, step_z = px + math.cos(ang) * math.min(2.5, rad), pz + math.sin(ang) * math.min(2.5, rad)
                    local step_away_b = distance(step_x, step_z, gx, gz) >= cur_d + 0.2 and 20 or 0
                    local sc = dg * 2.0 - (ax and distance(x, z, ax, az) * 0.8 or 0) + c_pen + ag_clr_b + step_away_b
                    if sc > best_score then best_x, best_z, best_score = x, z, sc end
                end
            end
            if best_x then return best_x, best_z end
        end
        -- Emergency fallback 2 (corner-pin escape): use tight 0.5u cliff margin (the 14.9..16.0u rim behind a corner pillar!)
        -- so Wilson ALWAYS escapes around AG's shoulder instead of falling through to (ax, az) straight into AG's chest!
        local map = G.TheWorld and G.TheWorld.Map
        local function rim_passable(x, z)
            if not map or not map:IsPassableAtPoint(x, 0, z) then return false end
            for _, off in ipairs({{0.5, 0}, {-0.5, 0}, {0, 0.5}, {0, -0.5}}) do
                if not map:IsPassableAtPoint(x + off[1], 0, z + off[2]) then return false end
            end
            return true
        end
        local ax_g, az_g = px - gx, pz - gz
        local d_g = math.max(0.1, cur_d)
        for _, dot_floor in ipairs({-0.55, -1.01}) do
            for _, rad in ipairs({4.5, 3.0, 2.0}) do
                for i = 0, 15 do
                    local ang = i * (math.pi / 8)
                    local x, z = px + math.cos(ang) * rad, pz + math.sin(ang) * rad
                    local in_box = not ax or (math.abs(x - ax) <= math.max(16.1, box_x) and math.abs(z - az) <= math.max(16.1, box_z))
                    local away_dot = (x - px) * ax_g + (z - pz) * az_g
                    if not_blocked_dir(x, z) and in_box and away_dot >= dot_floor * rad * d_g
                        and distance(x, z, gx, gz) >= 2.2
                        and (dot_floor < -0.9 or guardian_segment_clears(px, pz, x, z, gx, gz, math.min(2.1, math.max(1.2, cur_d - 0.1))))
                        and rim_passable(x, z) and guardian_pillar_clear(x, z, pillars, 2.88, 1.55) then
                        local sc = distance(x, z, gx, gz) * 2.5 - (ax and distance(x, z, ax, az) * 0.6 or 0)
                        if sc > best_score then best_x, best_z, best_score = x, z, sc end
                    end
                end
                if best_x then return best_x, best_z end
            end
        end
        -- Final tangent fallback: step perpendicular to AG instead of walking straight into AG toward (ax, az)!
        local ux, uz = ax_g / d_g, az_g / d_g
        for _, step in ipairs({3.5, 2.2}) do
            for _, sign in ipairs({1, -1}) do
                local tx, tz = px + (-uz) * sign * step + ux * 0.8, pz + ux * sign * step + uz * 0.8
                if rim_passable(tx, tz) then return tx, tz end
            end
        end
        if ax and distance(ax, az, gx, gz) >= cur_d - 0.5 and guardian_segment_clears(px, pz, ax, az, gx, gz, math.min(5.0, math.max(1.5, cur_d - 0.2))) then return ax, az end
        return px + ux * 2.5, pz + uz * 2.5
    end
    local function guardian_radial(cx, cz, radius, gx, gz, tentacles, pillars, prefer_dist, avoid_pillar_line, lx, lz, ax, az)
        local best_x, best_z, best_score = nil, nil, -math.huge
        for _, max_ld in ipairs({9.0, 12.5, nil}) do
            for i = 0, 15 do
                local ang = i * (math.pi / 8)
                local x, z = cx + math.cos(ang) * radius, cz + math.sin(ang) * radius
                if guardian_safe_pt(x, z, tentacles, pillars, lx, lz, max_ld, ax, az, ax and 19.5 or nil) then
                    local dg = distance(x, z, gx, gz)
                    local score = -math.abs(dg - prefer_dist) * 2.5
                    local td = math.min(10, guardian_min_dist(x, z, tentacles))
                    score = score + td * 1.5
                    if lx then score = score - distance(x, z, lx, lz) * 0.8 end
                    if ax then score = score - distance(x, z, ax, az) * 0.5 end
                    if avoid_pillar_line and guardian_pillar_blocks(gx, gz, x, z, pillars) then score = score - 12 end
                    if score > best_score then best_x, best_z, best_score = x, z, score end
                end
            end
            if best_x then return best_x, best_z end
        end
        return best_x, best_z
    end
    local function guardian_step(e, mob, player, px, pz, t)
        if not mob or not mob:IsValid() or mob:HasTag("isdead") then
            local rec = e.opponents[e.target_id]
            if rec then rec.dead = true end
            event("death_observed", {target_id = tostring(e.target_id), prefab = "minotaur"})
            complete(e)
            return
        end
        if t >= e.deadline then
            e.last_error = "Ancient Guardian encounter timed out"
            complete(e)
            return
        end
        e.health = player.replica.health and player.replica.health:GetCurrent() or e.health
        local gx, _, gz = mob.Transform:GetWorldPosition()
        local dist = distance(px, pz, gx, gz)
        e.distance = dist
        local rec = remember(e, mob)
        local anim_name, anim_frame = guardian_anim(mob)
        local phase2 = e.phase2_seen or mob:HasTag("shadow_aligned") or anim_name == "jump_atk_pre"
            or anim_name == "jump_atk_loop" or anim_name == "jump_atk_pst" or anim_name == "stun_jump_pre"
        if phase2 then e.phase2_seen = true end
        local base_stunned = anim_name == "stun_pre" or anim_name == "stun_jump_pre"
            or anim_name == "stun_loop" or anim_name == "stun_hit"
        if anim_name ~= e.guardian_last_anim then
            local prev_anim = e.guardian_last_anim
            e.guardian_last_anim = anim_name
            event("guardian_anim", {anim = anim_name or "unknown", frame = anim_frame, dist = dist, phase2 = phase2, hp = e.health})
            if anim_name == "atk" then
                -- Guardian's charge direction just LOCKED! Record charge start time & position for exact stun prediction and charge-ray tracking.
                -- Keep a freshly-snapped pre-launch charge_perp (<=0.30s old, aligned with launch vector); refresh any stale dodge!
                e.atk_started_at = t
                e.atk_start_gx, e.atk_start_gz = gx, gz
                e.atk_sidestepping = false
                if e.dodge_kind ~= "charge_perp" or not e.dodge_set_at or (t - e.dodge_set_at) > 0.30 then
                    e.dodge_tx, e.dodge_tz, e.dodge_until, e.dodge_kind = nil, nil, nil, nil
                end
            elseif anim_name == "atk_pre" or (anim_name == "paw_loop" and prev_anim ~= "atk_pre") then
                e.paw_at = t
            elseif anim_name == "jump_atk_pre" then
                -- Always track jump_atk_pre start BEFORE evade_tentacle/evade_shadow can return early, so ag_urgent ALWAYS fires at 0.95s!
                -- When prev_anim ~= nil, we observed the exact transition tick (ignore stale AnimState frame from the previous animation!).
                e.leap_pre_at = t
                e.leap_pre_fresh = (prev_anim ~= nil)
                e.leap_dodge_x, e.leap_dodge_z, e.leap_dodge_sent_at = nil, nil, nil
            elseif anim_name == "stun_pre" then
                local charge_sec = e.atk_started_at and math.max(0.3, t - e.atk_started_at) or 0.5
                local stun_dur = math.max(1.5, math.min(6.0, charge_sec * 6.0))
                e.stun_end_at = t + stun_dur
                -- minotaur.lua: quake_on_charge (pillar_ruins) gets 20s recentlycharged; fallen columns get 3s (and shatter on collision!).
                e.pillar_cd = e.pillar_cd or {}
                for _, p in ipairs(G.TheSim:FindEntities(gx, 0, gz, 5.8, {"charge_barrier"})) do
                    if p and p:IsValid() then e.pillar_cd[p.GUID] = t + (p.prefab == "pillar_ruins" and 20.5 or 3.5) end
                end
            elseif anim_name == "stun_jump_pre" then
                e.stun_end_at = t + 3.6
                -- minotaur.lua + groundpounder.lua: Ring 2 (radius 3.0 + ringWidth 1.65 + player 0.5 = ~5.35u!) fires ~0.20-0.40s after jump_atk_loop lands (often right after stun_jump_pre -> stun_loop!).
                e.groundpound_ring2_until = t + 0.55
                e.ring2_escaped_at = nil
            elseif anim_name == "hit" and prev_anim == "atk" then
                e.pillar_cd = e.pillar_cd or {}
                for _, p in ipairs(G.TheSim:FindEntities(gx, 0, gz, 5.8, {"charge_barrier"})) do
                    if p and p:IsValid() then e.pillar_cd[p.GUID] = t + (p.prefab == "pillar_ruins" and 20.5 or 3.5) end
                end
            elseif not base_stunned and anim_name ~= "stun_pst" then
                e.stun_end_at = nil
                e.stun_no_redrop = nil
            end
        end
        -- Stay on punish_stun for the FULL stun_loop until stun_pst starts (don't peel off 1-1.5s early!)
        -- Track post-bite 2.0s attack cooldown window for free melee counter-hits (kite-and-punish!)
        if anim_name == "bite" and (anim_frame or 0) >= 16 then
            if not e.bite_done_at or t - e.bite_done_at > 1.2 then
                e.bite_done_at = t
                e.bite_punish_until = t + 0.95
            end
        end
        if anim_name == "atk_pre" or anim_name == "paw_loop" or anim_name == "atk"
            or anim_name == "jump_atk_pre" or anim_name == "jump_atk_loop" or anim_name == "gore" then
            e.bite_punish_until = nil
        end
        -- Scan arena pillars & landed fallen columns (ruins_cavein_obstacle), tentacles, horn projectiles, and secondary threats FIRST!
        -- minotaur.lua + ruins_cavein_obstacle.lua: landed fallen columns have tag "charge_barrier" (full 6-8s collision_stun!)
        -- and NO "quake_on_charge" (ZERO falling ceiling rocks!) and shatter cleanly on impact!
        local pillars, tentacles, other_threats, horns, falling_pillars = {}, {}, {}, {}, {}
        local arena_x, arena_z, perm_count = 0, 0, 0
        e.obstacle_seen_at = e.obstacle_seen_at or {}
        for _, p in ipairs(G.TheSim:FindEntities(px, 0, pz, 46, {"charge_barrier"})) do
            if p and p:IsValid() then
                local p_anim = p.AnimState
                local x, py_obs, z = p.Transform:GetWorldPosition()
                local is_fallen = p.prefab == "ruins_cavein_obstacle"
                local breaking = is_fallen and p_anim
                    and (p_anim:IsCurrentAnimation("break_big") or p_anim:IsCurrentAnimation("break_small"))
                local falling = is_fallen and ((py_obs or 0) > 0.3
                    or (p_anim and (p_anim:IsCurrentAnimation("fall1") or p_anim:IsCurrentAnimation("fall2")
                        or p_anim:IsCurrentAnimation("fall3") or p_anim:IsCurrentAnimation("fall4"))))
                if falling and not breaking then
                    -- ruins_cavein_obstacle.lua: lands with 3.0u hit radius for 200 base (40 HP through helmet!) damage!
                    -- Track falling columns ONLY (still ignoring minor pebble cave-ins!) so Wilson steps 3.85u clear before impact.
                    falling_pillars[#falling_pillars + 1] = {entity = p, x = x, z = z, y = py_obs or 35, danger_r = 3.85}
                elseif not breaking and not falling then
                    local permanent = p.prefab == "pillar_ruins"
                    local barrier = permanent
                    if is_fallen then
                        if not e.obstacle_seen_at[p.GUID] then e.obstacle_seen_at[p.GUID] = t end
                        -- OnChangeToObstacle fires 0.5s after _endfall; require 0.65s settled on ground before baiting AG into it!
                        barrier = (t - e.obstacle_seen_at[p.GUID]) >= 0.65
                    end
                    pillars[#pillars + 1] = {entity = p, x = x, z = z, permanent = permanent, barrier = barrier, d_player = distance(px, pz, x, z), d_guardian = distance(gx, gz, x, z)}
                    if permanent then
                        arena_x, arena_z, perm_count = arena_x + x, arena_z + z, perm_count + 1
                    end
                end
            end
        end
        if perm_count > 0 then arena_x, arena_z = arena_x / perm_count, arena_z / perm_count else arena_x, arena_z = gx, gz end
        -- Lock true arena center ONLY once all 4 permanent pillar_ruins are seen (3-pillar average shifts 4u off-center onto the West bridge!);
        -- keep upgrading e.arena_x/z whenever more permanent pillars become visible (3 -> 4)!
        if perm_count >= 3 and perm_count > (e.arena_perm_count or 0) then
            e.arena_x, e.arena_z, e.arena_perm_count = arena_x, arena_z, perm_count
        end
        local ax, az = e.arena_x or (perm_count >= 2 and arena_x or nil), e.arena_z or (perm_count >= 2 and arena_z or nil)
        local any_close_shadow, any_attacking_shadow, any_heal_blocking_shadow, any_urgent_heal_block = false, false, false, false
        local ground_lantern_x, ground_lantern_z = nil, nil
        for _, ent in ipairs(G.TheSim:FindEntities(px, 0, pz, 22)) do
            if ent and ent:IsValid() and ent ~= player and ent ~= mob then
                if ent.prefab == "lantern" and not ent:HasTag("INLIMBO") then
                    local lx, _, lz = ent.Transform:GetWorldPosition()
                    ground_lantern_x, ground_lantern_z = lx, lz
                elseif ent.prefab == "ruinsnightmare_horn_attack" and not ent:HasTag("FX") then
                    local x, _, z = ent.Transform:GetWorldPosition()
                    horns[#horns + 1] = {entity = ent, x = x, z = z, rot = ent.Transform:GetRotation() or 0}
                elseif ent.prefab == "bigshadowtentacle" or ent.prefab == "shadowtentacle" or ent.prefab == "minotaur_blood_big" then
                    local t_anim = ent.AnimState
                    -- SGbigshadowtentacle.lua: atk_pst and breach_pst are despawning (0 damage, immediately removed on animover)!
                    local leaving = ent.prefab ~= "minotaur_blood_big" and t_anim
                        and (t_anim:IsCurrentAnimation("atk_pst") or t_anim:IsCurrentAnimation("breach_pst"))
                    if not leaving then
                        local x, _, z = ent.Transform:GetWorldPosition()
                        local is_emerging = ent.prefab == "minotaur_blood_big"
                            or (t_anim and t_anim:IsCurrentAnimation("breach_pre"))
                        local t_atk = (not is_emerging) and (ent:HasTag("attack")
                            or (t_anim and (t_anim:IsCurrentAnimation("atk_pre") or t_anim:IsCurrentAnimation("atk_loop"))))
                        -- Exact engine reach (bigshadowtentacle.lua): CalcHitRangeSq(wilson) = 4.50u; idle retarget = 4.00u; blood_drop takes ~2.25s before whipping!
                        -- During AG stuns: only ignore early minotaur_blood_big puddles (NOT breach_pre, which whips within ~0.7s!) and keep 4.85/5.45u margins!
                        if not (base_stunned and ent.prefab == "minotaur_blood_big") then
                            local danger_r
                            if base_stunned then
                                danger_r = t_atk and 5.45 or 4.85
                            else
                                danger_r = t_atk and 6.2 or (ent.prefab == "minotaur_blood_big" and 4.4 or 5.2)
                            end
                            tentacles[#tentacles + 1] = {entity = ent, x = x, z = z, attacking = t_atk, danger_r = danger_r, is_blood = ent.prefab == "minotaur_blood_big"}
                        end
                    end
                    e.phase2_seen = true
                    phase2 = true
                elseif not ent:HasTag("isdead") and not ent:HasTag("noattack") and player:GetDistanceSqToInst(ent) <= 14^2 then
                    local is_ruins = ent.prefab == "ruinsnightmare"
                    local is_beak = ent.prefab == "terrorbeak" or ent.prefab == "nightmarebeak" or is_ruins
                    local is_crawl = ent.prefab == "crawlinghorror" or ent.prefab == "crawlingnightmare"
                    local is_spider = ent.prefab == "spider_dropper" or ent.prefab == "spider_warrior"
                        or ent.prefab == "spider" or ent.prefab == "spider_hider" or ent.prefab == "spider_spitter"
                    local sh_anim = ent.AnimState
                    local disappearing = sh_anim and (sh_anim:IsCurrentAnimation("disappear") or sh_anim:IsCurrentAnimation("appear"))
                    local is_walk_atk = sh_anim and sh_anim:IsCurrentAnimation("atk_walk_pre")
                    local is_spider_leap = is_spider and sh_anim and sh_anim:IsCurrentAnimation("warrior_atk")
                    local sh_atk = ent:HasTag("attack") or is_walk_atk or is_spider_leap
                        or (sh_anim and (sh_anim:IsCurrentAnimation("atk_pre") or sh_anim:IsCurrentAnimation("atk")))
                    local hostile_shadow = (is_beak or is_crawl or is_spider) and not disappearing
                        and not ent:HasTag("INLIMBO") and not ent:HasTag("invisible") and not ent:HasTag("notarget")
                        and (targeting(ent, player)
                            or (not is_spider and ent.HostileToPlayerTest and ent:HostileToPlayerTest(player))
                            or (is_spider and ent:HasTag("hostile") and player:GetDistanceSqToInst(ent) <= 8.5^2))
                    if hostile_shadow or (targeting(ent, player) and sh_atk) then
                        local x, _, z = ent.Transform:GetWorldPosition()
                        local sd = distance(px, pz, x, z)
                        local can_hit = player.replica.combat and player.replica.combat:CanTarget(ent) or false
                        if sd <= 3.8 then any_close_shadow = true end
                        if sh_atk and sd <= (is_ruins and 6.5 or 5.0) then any_attacking_shadow = true end
                        -- Eating takes ~0.85s (Wilson is busy/frozen): NEVER eat when a Terrorbeak/Ruinsnightmare is within 9.5u or Crawler/Spider within 6.5u!
                        if (is_beak and sd <= 9.5) or ((is_crawl or is_spider) and sd <= 6.5) or (sh_atk and sd <= 6.5) then
                            any_heal_blocking_shadow = true
                        end
                        if (is_beak and sd <= 7.2) or sd <= 5.2 or (sh_atk and sd <= 6.5) then
                            any_urgent_heal_block = true
                        end
                        other_threats[#other_threats + 1] = {entity = ent, x = x, z = z, rot = ent.Transform:GetRotation() or 0, prefab = ent.prefab, attacking = sh_atk, can_hit = can_hit, is_crawl = is_crawl, is_beak = is_beak, is_ruins = is_ruins, is_spider = is_spider, is_spider_leap = is_spider_leap, is_walk_atk = is_walk_atk}
                    end
                end
            end
        end
        -- Include falling ruins_cavein_obstacle columns (dist < 3.0u -> 40 HP!) as temporary spatial hazards right alongside tentacles!
        for _, fp in ipairs(falling_pillars) do
            tentacles[#tentacles + 1] = {entity = fp.entity, x = fp.x, z = fp.z, attacking = true, danger_r = fp.danger_r, is_falling_pillar = true}
        end
        local charging = anim_name == "atk" or anim_name == "atk_pre" or anim_name == "paw_loop" or anim_name == "jump_atk_loop"
        -- SGminotaur.lua: stun_pst is tags={"busy"} through Frame 38 (~1.35s completely immobile!).
        -- When safe (no close/attacking shadow or tentacle), keep swinging through Frame 24 (0.80s, +2 extra hits!) when lit,
        -- or Frame 14 (0.47s, +1 extra hit!) when our dropped lantern sits right at Wilson's feet (<=3.5u), then scoop & peel cleanly!
        local lx_chk = ground_lantern_x or e.lantern_x
        local lz_chk = ground_lantern_z or e.lantern_z
        local lantern_near_feet = lx_chk and distance(px, pz, lx_chk, lz_chk) <= 3.5
        local stun_pst_safe = (not any_close_shadow) and (not any_attacking_shadow)
            and not guardian_tentacle_danger(px, pz, tentacles)
            and not (e.stun_picked_lantern_at and t - e.stun_picked_lantern_at < 2.0)
        local stun_pst_max_f = (not lx_chk) and 22 or -1
        local stunned = base_stunned or (anim_name == "stun_pst" and stun_pst_safe and (anim_frame or 0) <= stun_pst_max_f)
        local blocker_now = guardian_pillar_blocks(gx, gz, px, pz, pillars)
        local behind_pillar = blocker_now ~= nil and blocker_now.barrier
        local behind_ready_pillar = behind_pillar
            and ((t + (blocker_now.d_guardian / 17.0)) >= (e.pillar_cd and e.pillar_cd[blocker_now.entity.GUID] or 0))
        local safe_window = (stunned and not any_close_shadow)
            or (behind_pillar and dist >= 6.5 and not charging and not any_close_shadow)
            or (dist >= 13.0 and not charging and anim_name ~= "jump_atk_pre" and not any_close_shadow)
        -- Compute shadow clearance for safe crafting (reused by both helmet crafting and backup torch crafting!)
        local craft_shadow_clear = (not any_attacking_shadow) and (not any_close_shadow)
        if craft_shadow_clear then
            for _, sh in ipairs(other_threats) do
                local sd = distance(px, pz, sh.x, sh.z)
                local guid = sh.entity.GUID
                local on_cd = e.beak_punish_until and (e.beak_punish_until[guid] or 0) > (t + 0.40)
                if (sh.is_beak or sh.is_ruins) and sd <= (on_cd and 5.5 or 9.2) then
                    craft_shadow_clear = false; break
                elseif (sh.is_crawl or sh.is_spider) and sd <= 6.0 then
                    craft_shadow_clear = false; break
                end
            end
        end
        -- Auto-armor maintenance: ZERO-DELAY helmet swap every tick if missing/<=22%.
        -- "Do or do not" crafting: only START crafting when genuinely safe (no shadows close enough to interrupt the ~0.9s craft, behind pillar >=8u or far >=12u, not low HP),
        -- and once started, COMMIT until finished unless real immediate danger fires!
        if api.guardian_armor then
            local no_craft_threats = #other_threats == 0
            local need_emerg = api.guardian_armor("need_emergency") == true
            local emerg_craft_ok = need_emerg and craft_shadow_clear
            local hp_worth_craft = (e.health or 150) > 55 or need_emerg
            local safe_craft = (no_craft_threats or emerg_craft_ok) and hp_worth_craft
                and not guardian_tentacle_danger(px, pz, tentacles) and (
                (behind_pillar and dist >= 8.0 and not charging and anim_name ~= "jump_atk_pre" and anim_name ~= "jump_atk_loop")
                or ((phase2 or need_emerg) and dist >= (need_emerg and 11.5 or 12.0) and not charging and anim_name ~= "jump_atk_pre" and anim_name ~= "jump_atk_loop")
                or (base_stunned and need_emerg))
            if e.armor_crafting_until and t < e.armor_crafting_until then
                local craft_abort = anim_name == "atk" or anim_name == "jump_atk_loop" or anim_name == "gore"
                    or (anim_name == "bite" and (anim_frame or 0) < 16 and dist < 6.5)
                    or ((anim_name == "atk_pre" or anim_name == "paw_loop") and not behind_ready_pillar and dist < 12.0)
                    or (anim_name == "jump_atk_pre" and e.leap_pre_at and (t - e.leap_pre_at) >= 0.85)
                    or any_attacking_shadow or any_close_shadow or guardian_tentacle_danger(px, pz, tentacles)
                if not craft_abort and api.guardian_armor(true) == "crafting" then return end
                e.armor_crafting_until = nil
            end
            if t >= (e.armor_check_at or 0) then
                e.armor_check_at = t + 0.35
                local res = api.guardian_armor(safe_craft)
                if res == "crafting" then
                    e.armor_crafting_until = t + 1.1
                    return
                end
            else
                -- Instant swap check (no crafting) so Wilson is NEVER bare-headed for even 1 tick!
                api.guardian_armor(false)
            end
        end
        local hands = player.replica.inventory and player.replica.inventory:GetEquippedItem(G.EQUIPSLOTS.HANDS)
        local in_light = not player.IsInLight or player:IsInLight()
        -- As soon as a tossed torch leaves Wilson's hand (even if interrupted out of punish_stun!), immediately register the 65s lit ground torch!
        if e.toss_pending_until and (not hands or hands.prefab ~= "torch") then
            e.tossed_lights = e.tossed_lights or {}
            e.tossed_lights[#e.tossed_lights + 1] = {x = e.toss_x or px, z = e.toss_z or pz, expires = t + 65}
            event("guardian_torch_tossed", {x = e.toss_x or px, z = e.toss_z or pz})
            e.toss_pending_until = nil
        end
        -- Always sync e.lantern_x/z from the REAL ground lantern entity (never fake-set before server replicates!)
        if ground_lantern_x then
            e.lantern_x, e.lantern_z = ground_lantern_x, ground_lantern_z
            e.lantern_drop_wait = nil
        elseif hands and hands.prefab == "lantern" then
            e.lantern_x, e.lantern_z = nil, nil
        end
        -- Cache permanent arena light flowers once per tick (the Labyrinth arena has ~10 permanent flower_cave lights!)
        local arena_lights = api.lights and api.lights() or {}
        local function pt_ambient_lit(x, z)
            for _, l in ipairs(arena_lights) do
                if l and l.x and l.z and l.radius and l.radius >= 2.2 and distance(x, z, l.x, l.z) <= math.max(1.5, l.radius - 1.4) then
                    return true
                end
            end
            return false
        end
        -- Save wormlight_lesser (-10 sanity each!) ONLY for Phase 2 or emergency darkness/San <= 3!
        -- wormlight.lua: wormlight_lesser lasts 60s and shrinks linearly from 3.0u -> 0.0u!
        -- During t=34..62s, player:IsInLight() STILL returns true even at 0.5u tunnel vision (blinding CanEntitySeeTarget for shadows/AG!).
        -- Never trust player:IsInLight() alone as ambient_lit while a glowberry is fading!
        local ambient_lit = (e.glow_until ~= nil and t < e.glow_until)
        if not ambient_lit and not (e.force_drop_lantern_until and t < e.force_drop_lantern_until) then
            if pt_ambient_lit(px, pz) then ambient_lit = true end
            -- NEVER trust bare player:IsInLight() as ambient_lit on the dim outer rim of a flower_cave (Terrorbeaks 2.5u away go invisible to CanTarget!).
            -- Require deep pt_ambient_lit (radius - 1.4u), active glowberry (<21s), or lit ground lantern (<=4.2u real 50% fuel radius!) / tossed torch!
            if not ambient_lit and in_light and e.lantern_x and distance(px, pz, e.lantern_x, e.lantern_z) <= 4.2 then
                ambient_lit = true
            end
            if not ambient_lit and e.tossed_lights then
                for _, tl in ipairs(e.tossed_lights) do
                    if t < tl.expires and distance(px, pz, tl.x, tl.z) <= 5.8 then ambient_lit = true; break end
                end
            end
        end
        -- Verify whether an interrupted/queued glowberry eat actually consumed the wormlight_lesser (prevents double-eating 4s later OR false-glow!)
        if e.glow_verify_at and t >= e.glow_verify_at then
            e.glow_verify_at = nil
            if e.glow_pre_count and api.guardian_item_count and api.guardian_item_count("wormlight_lesser") >= e.glow_pre_count then
                e.glow_until, e.glow_fading_until = nil, nil
                e.glow_retry = t + 0.5
            end
            e.glow_pre_count = nil
        end
        -- If a glowberry eat was just queued, don't let neutral movement cancel it before the ~0.75s eat finishes;
        -- if an urgent dodge breaks it early, verify actual item consumption 0.55s later instead of blindly wiping glow_until (quickeat often finishes on Frame 12!).
        if e.glow_eating_until then
            if t >= e.glow_eating_until then
                e.glow_eating_until = nil
                if e.glow_pre_count and api.guardian_item_count and api.guardian_item_count("wormlight_lesser") >= e.glow_pre_count then
                    e.glow_until, e.glow_fading_until = nil, nil
                    e.glow_retry = t + 0.5
                end
                e.glow_pre_count = nil
            elseif not (anim_name == "atk" or anim_name == "bite" or anim_name == "gore"
                or anim_name == "jump_atk_loop" or any_attacking_shadow or guardian_tentacle_danger(px, pz, tentacles)
                or ((anim_name == "atk_pre" or anim_name == "paw_loop") and not behind_ready_pillar and dist < 13.0)) then
                return
            else
                if e.glow_pre_count and api.guardian_item_count then
                    e.glow_verify_at = t + 0.55
                elseif t < e.glow_eating_until - 0.35 then
                    e.glow_until, e.glow_fading_until = nil, nil
                    e.glow_retry = t + 0.8
                end
                e.glow_eating_until = nil
            end
        end
        -- Save BOTH wormlight_lesser (hands-free Ham Bat light + 40-dmg shadow kills!) strictly for Phase 2!
        -- Wait until the previous glowberry actually finishes (~52s via glow_fading_until - 10, NOT glow_until at 21s!) before eating the 2nd glowberry!
        if phase2 and (not e.glow_until or t >= e.glow_until) and (not e.glow_fading_until or t >= e.glow_fading_until - 10) and not any_urgent_heal_block
            and not stunned
            and anim_name ~= "jump_atk_pre" and anim_name ~= "jump_atk_loop" and anim_name ~= "bite" and not charging
            and (safe_window or dist >= 7.5)
            and not guardian_tentacle_danger(px, pz, tentacles)
            and t >= (e.glow_retry or 0) and api.guardian_eat then
            local pre_glow = api.guardian_item_count and api.guardian_item_count("wormlight_lesser") or nil
            local ate_glow = api.guardian_eat("wormlight_lesser")
            if ate_glow == "wait" then return end
            if ate_glow == true then
                -- wormlight_lesser shrinks linearly from 3.0u -> 0.0u over 60s; at +21.6s radius drops <1.9u and shadows at 3.5u vanish from CanEntitySeeTarget!
                -- Treat glow as full combat light ONLY for 20s, then equip lantern (5.0u radius!) while glow_fading_until (62s) prevents IsInLight() from lying!
                e.glow_until = t + 21
                e.glow_fading_until = t + 62
                e.glow_eating_until = t + 0.75
                e.glow_pre_count = pre_glow
                e.glow_verify_at = nil
                e.glow_retry = t + 5.0
                event("guardian_glowberry_eaten", {x = px, z = pz})
                return
            else
                e.glow_retry = t + 10.0
            end
        end
        -- Auto-refuel lantern with lightbulbs when fuel <= 55% and safe (Wilson carries 18 lightbulbs!)
        if api.guardian_refuel_lantern and (safe_window or (not stunned and not charging and anim_name ~= "jump_atk_pre" and dist >= 10.5 and not any_attacking_shadow))
            and t >= (e.refuel_at or 0) then
            e.refuel_at = t + 2.0
            if api.guardian_refuel_lantern() then
                event("guardian_lantern_refueled", {x = px, z = pz})
                return
            end
        end
        -- Opportunistic & early-stun lantern recovery: NEVER abandon the dropped lantern and run into darkness!
        -- Account for walk time + time to dismiss shadows around the lantern to pick it up EARLY before stun_pst,
        -- and when time is up (stun_pst or late stun) or in open ground, PICK UP THE LANTERN even if it means accepting a shadow hit!
        local tent_blocks_lantern = guardian_tentacle_danger(px, pz, tentacles)
            or (e.lantern_x and guardian_tentacle_danger(e.lantern_x, e.lantern_z, tentacles))
        local ring2_blocks_lantern = e.groundpound_ring2_until ~= nil and t < e.groundpound_ring2_until and dist < 5.95
        local dl_lantern = e.lantern_x and distance(px, pz, e.lantern_x, e.lantern_z) or 99
        local lantern_walk_t = math.max(0, dl_lantern - 0.8) / 6.0
        local sh_near_lantern, beak_near_lantern = 0, false
        local can_quick_dismiss_at_lantern = false
        if e.lantern_x then
            for _, sh in ipairs(other_threats) do
                local sd_l = distance(e.lantern_x, e.lantern_z, sh.x, sh.z)
                local sd_p = distance(px, pz, sh.x, sh.z)
                if sd_l <= 7.2 or sd_p <= 6.0 then
                    sh_near_lantern = sh_near_lantern + 1
                    if sh.is_beak or sh.is_ruins then beak_near_lantern = true end
                    if sh.can_hit and not sh.is_ruins and sd_p <= 4.3 then
                        local guid = sh.entity.GUID
                        local atk_el = sh.attacking and (t - (e.shadow_atk_start and e.shadow_atk_start[guid] or t)) or 99
                        local pun_ok = e.beak_punish_until and (e.beak_punish_until[guid] or 0) > (t + 0.35)
                        if (sh.is_crawl and not sh.attacking)
                            or (pun_ok and ((not sh.attacking) or atk_el >= 0.80)) then
                            can_quick_dismiss_at_lantern = true
                        end
                    end
                end
            end
        end
        local stun_left = e.stun_end_at and (e.stun_end_at - t) or 99
        local lantern_near_ag = e.lantern_x and (distance(e.lantern_x, e.lantern_z, gx, gz) <= 8.0 or not behind_pillar)
        local early_grab_budget = 0
        if base_stunned and lantern_near_ag then
            if sh_near_lantern >= 1 then
                early_grab_budget = math.min(2.6, 1.35 + lantern_walk_t + (beak_near_lantern and 0.55 or 0.0) + (sh_near_lantern >= 2 and 0.45 or 0.0))
            elseif dl_lantern > 2.2 then
                early_grab_budget = 0.55 + lantern_walk_t
            end
        end
        local early_stun_lantern = base_stunned and lantern_near_ag and early_grab_budget > 0 and stun_left <= early_grab_budget
        local let_dismiss_first = early_stun_lantern and stun_left >= (0.95 + lantern_walk_t)
            and (can_quick_dismiss_at_lantern or (e.shadow_swing_until and t < e.shadow_swing_until))
        local fighting_shadows_at_lantern = behind_pillar and (#other_threats > 0)
            and e.lantern_x and dl_lantern <= 7.5
            and distance(e.lantern_x, e.lantern_z, gx, gz) >= 8.0
            and not charging and anim_name ~= "jump_atk_pre" and anim_name ~= "jump_atk_loop" and anim_name ~= "stun_pst"
        local leap_el_now = e.leap_pre_at and (e.leap_pre_fresh and (t - e.leap_pre_at) or math.max(t - e.leap_pre_at, (anim_frame or 0) / 30)) or 0
        local paw_el_now = e.paw_at and (t - e.paw_at) or 99
        local active_bite_now = (anim_name == "bite" and (anim_frame or 0) < 16) or anim_name == "gore"
        local grabbing_lantern = e.lantern_x and not tent_blocks_lantern and not ring2_blocks_lantern and dl_lantern <= 7.5
            and (
                -- 1) stun_pst: ALWAYS grab the lantern immediately (accept a -4/-10 HP shadow scratch rather than abandoning lantern into darkness!)
                (anim_name == "stun_pst" and not stunned and (anim_frame or 0) <= 34)
                -- 2) Early stun-end grab: dismiss quick shadows if >=0.95s+walk left, otherwise scoop the lantern BEFORE stun_pst!
                or (early_stun_lantern and not let_dismiss_first)
                -- 3) Early jump_atk_pre (<0.55s before 1.00s lock) or early atk_pre/paw_loop (<0.40s, dist>=10.5): scoop underfoot lantern before dodging away!
                or (anim_name == "jump_atk_pre" and leap_el_now < 0.55 and dl_lantern <= 4.0)
                or ((anim_name == "atk_pre" or (anim_name == "paw_loop" and paw_el_now < 0.40)) and dist >= 10.5 and dl_lantern <= 3.2)
                -- 4) Holding torch near dropped lantern: grab it back cleanly!
                or (hands and hands.prefab == "torch" and (stunned or (not charging and not active_bite_now and anim_name ~= "jump_atk_pre" and anim_name ~= "jump_atk_loop" and dist >= 6.0)))
                -- 5) Neutral / open-ground recovery (when NOT intentionally fighting shadows behind safe pillar cover): ALWAYS grab lantern (accept shadow hit over darkness!)
                or (not stunned and not fighting_shadows_at_lantern and not charging and not active_bite_now
                    and anim_name ~= "jump_atk_pre" and anim_name ~= "jump_atk_loop"
                    and ((safe_window and distance(e.lantern_x, e.lantern_z, gx, gz) >= 5.8) or dist >= 6.0))
            )
        if grabbing_lantern and api.guardian_pickup_lantern then
            -- If hit-flinched mid-pickup (stopped moving before reaching lantern), re-send PICKUP immediately!
            if e.lantern_pickup_retry and t < e.lantern_pickup_retry and e.lantern_pickup_sent_at
                and (t - e.lantern_pickup_sent_at) >= 0.16 and not player:HasTag("moving") then
                e.lantern_pickup_retry = 0
            end
            if t >= (e.lantern_pickup_retry or 0) then
                local pr = api.guardian_pickup_lantern(not (e.glow_until ~= nil and t < e.glow_until))
                if pr == "have" then
                    e.lantern_x, e.lantern_z = nil, nil
                    if stunned or anim_name == "stun_pst" then
                        e.stun_picked_lantern_at = t
                        e.stun_no_redrop = true
                    end
                elseif pr == "picking" then
                    local pick_wait = math.min(1.05, 0.35 + math.max(0, dl_lantern - 0.8) / 6.0)
                    e.lantern_pickup_retry = t + pick_wait
                    e.lantern_pickup_sent_at = t
                    if stunned or anim_name == "stun_pst" then e.stun_picked_lantern_at = t end
                    return
                elseif pr == "busy" then
                    -- Finishing last ~0.15s of a Ham Bat swing: wait 1-2 ticks to scoop the lantern instead of bolting via evade_melee!
                    return
                end
            else
                -- Wait for the native PICKUP walk/action to complete so evade_melee/evade_shadow doesn't cancel it!
                return
            end
        elseif early_stun_lantern and not let_dismiss_first and not tent_blocks_lantern and not ring2_blocks_lantern and dl_lantern > 7.5 then
            -- Drifted >7.5u from our dropped lantern late in stun: walk straight back to it so we scoop it before AG wakes!
            phase(e, "recover_lantern", "return to dropped lantern early before stun ends")
            local sx, sz = guardian_steer_around_pillar(px, pz, e.lantern_x, e.lantern_z, pillars, tentacles, ax, az)
            move(e, sx, sz, true, true)
            return
        end
        -- Track continuous darkness duration (Charlie growls at 5-10s and hits at 10-15s):
        -- NEVER let return_to_light abort a 0.8s sidestep_charge or dodge_leap during the first 4.0s of darkness!
        if not in_light then
            e.dark_since = e.dark_since or t
        else
            e.dark_since = nil
        end
        local dark_dur = e.dark_since and (t - e.dark_since) or 0
        local leap_el = e.leap_pre_at and (e.leap_pre_fresh and (t - e.leap_pre_at) or math.max(t - e.leap_pre_at, (anim_frame or 0) / 30)) or 0
        local urgent_ag_avoid = anim_name == "atk" or anim_name == "jump_atk_loop"
            or ((anim_name == "atk_pre" or anim_name == "paw_loop") and not behind_ready_pillar and dist < 13.0)
            or (anim_name == "jump_atk_pre" and e.leap_pre_at and leap_el >= 0.90)
            or (((anim_name == "bite" and (anim_frame or 0) < 16) or anim_name == "gore") and dist < 6.5)
        -- Hold an in-flight backup torch craft (~0.85s) so return_to_light/move() NEVER cancels it on Frame 0!
        -- Compare actual torch inventory count against pre-craft count so crafting backup torch #2 while holding torch #1 isn't cancelled on Frame 1!
        if e.torch_crafting_until then
            local cur_tc = api.guardian_item_count and api.guardian_item_count("torch") or 0
            local craft_done = (e.torch_craft_pre_cnt ~= nil and cur_tc > e.torch_craft_pre_cnt)
                or (e.torch_craft_pre_cnt == nil and hands and (hands.prefab == "torch" or hands.prefab == "lantern"))
            if t >= e.torch_crafting_until or craft_done then
                e.torch_crafting_until = nil
                e.torch_craft_pre_cnt = nil
            elseif not urgent_ag_avoid and not any_attacking_shadow and not guardian_tentacle_danger(px, pz, tentacles) then
                return
            else
                e.torch_crafting_until = nil
                e.torch_craft_pre_cnt = nil
            end
        end
        -- Backup torch crafting ONLY when completely safe (lit + lantern dropped across arena + <2 torches left + no closing shadows + dist>=11.5u or behind pillar!)
        -- "Do or do not": stop moving first, then hold full 1.25s so live RTT never cancels the craft mid-animation!
        if in_light and e.lantern_x and (not hands or hands.prefab ~= "lantern")
            and not stunned and not charging and anim_name ~= "jump_atk_pre" and anim_name ~= "jump_atk_loop"
            and (behind_pillar or dist >= 11.5)
            and craft_shadow_clear and not guardian_tentacle_danger(px, pz, tentacles)
            and api.guardian_craft_torch and t >= (e.torch_craft_at or 0) then
            local pre_tc = api.guardian_item_count and api.guardian_item_count("torch") or 0
            local tc_res = api.guardian_craft_torch(2)
            if tc_res == "stopping" then return end
            if tc_res then
                e.torch_craft_at = t + 2.5
                e.torch_crafting_until = t + 1.25
                e.torch_craft_pre_cnt = pre_tc
                return
            end
            e.torch_craft_at = t + 2.0
        end
        local in_tentacle, closest_tent = guardian_tentacle_danger(px, pz, tentacles)
        local in_immediate_tentacle = false
        if in_tentacle then
            for _, tn in ipairs(tentacles) do
                if not tn.is_blood and distance(px, pz, tn.x, tn.z) <= (tn.danger_r or 5.5) then
                    in_immediate_tentacle = true; break
                end
            end
        end
        if not in_light then
            e.glow_until = nil
            if stunned then e.force_drop_lantern_until = t + 3.0 end
            -- Equipping lantern or torch is a ZERO-STOP inventory RPC: NEVER return early and freeze Wilson motionless during an active charge/dodge!
            local equipped_now = false
            if api.guardian_equip_lantern and t >= (e.weapon_retry or 0) and api.guardian_equip_lantern() then
                e.weapon_retry = t + 0.35
                equipped_now = true
            elseif (not hands or (hands.prefab ~= "lantern" and hands.prefab ~= "torch")) and t >= (e.light_retry or 0) and api.light then
                e.light_retry = t + 0.5
                local ok, lit = pcall(api.light)
                if ok and lit then
                    e.weapon_retry = t + 0.35
                    equipped_now = true
                end
            end
            local has_hand_light = equipped_now or (hands and (hands.prefab == "lantern" or hands.prefab == "torch"))
                or (e.weapon_retry and t < e.weapon_retry)
            if not has_hand_light then
                -- Eat glow berry BEFORE crafting/walking through darkness to an abandoned lantern (prevents Charlie 1-shots!)
                if not urgent_ag_avoid and not in_immediate_tentacle and not any_attacking_shadow and t >= (e.glow_retry or 0) and api.guardian_eat then
                    local ate_glow = api.guardian_eat("wormlight_lesser")
                    if ate_glow == "wait" then return end
                    if ate_glow == true then
                        e.glow_until = t + 21
                        e.glow_fading_until = t + 62
                        e.glow_retry = t + 5.0
                        event("guardian_glowberry_eaten", {x = px, z = pz})
                        return
                    end
                end
                -- Craft replacement backup torch ONLY if no urgent AG/shadow/tentacle threat, and hold 1.25s so return_to_light/move() NEVER cancels it!
                if not urgent_ag_avoid and not any_attacking_shadow and not guardian_tentacle_danger(px, pz, tentacles)
                    and api.guardian_craft_torch and t >= (e.torch_craft_at or 0) then
                    local pre_tc = api.guardian_item_count and api.guardian_item_count("torch") or 0
                    local tc_res = api.guardian_craft_torch()
                    if tc_res == "stopping" then return end
                    if tc_res then
                        e.torch_craft_at = t + 2.5
                        e.torch_crafting_until = t + 1.25
                        e.torch_craft_pre_cnt = pre_tc
                        return
                    end
                    e.torch_craft_at = t + 2.0
                end
                -- If dropped lantern is right nearby (<=7.5u) and no urgent AG/tentacle hazard, GRAB IT immediately even if a shadow is swinging (never stay in darkness!)
                if not urgent_ag_avoid and not in_immediate_tentacle and e.lantern_x and not tent_blocks_lantern
                    and distance(px, pz, e.lantern_x, e.lantern_z) <= 7.5
                    and api.guardian_pickup_lantern and t >= (e.lantern_pickup_retry or 0) then
                    local pr = api.guardian_pickup_lantern(true)
                    if pr == "have" then
                        e.lantern_x, e.lantern_z = nil, nil
                    elseif pr == "picking" or pr == "busy" then
                        if pr == "picking" then
                            e.lantern_pickup_retry = t + math.min(1.05, 0.35 + math.max(0, distance(px, pz, e.lantern_x, e.lantern_z) - 0.8) / 6.0)
                            e.lantern_pickup_sent_at = t
                        end
                        return
                    end
                end
                -- Do NOT abort an active AG dodge, tentacle escape, or shadow dodge during the first 4.0s of darkness (Charlie takes 10-15s to strike; Attempt 194 374.6s lethal freeze!)
                if not ((urgent_ag_avoid or in_immediate_tentacle or any_attacking_shadow) and dark_dur < 4.0) then
                    -- Head to the CLOSEST unobstructed REAL light source (require flower_cave radius >= 2.2 AND >2.2u away so dim/underfoot flowers never freeze return_to_light!)
                    local tx, tz, best_ld = nil, nil, math.huge
                    if e.lantern_x and distance(px, pz, e.lantern_x, e.lantern_z) > 2.2
                        and guardian_segment_clears(px, pz, e.lantern_x, e.lantern_z, gx, gz, 5.2)
                        and not guardian_tentacle_danger(e.lantern_x, e.lantern_z, tentacles) then
                        tx, tz, best_ld = e.lantern_x, e.lantern_z, distance(px, pz, e.lantern_x, e.lantern_z)
                    end
                    for _, l in ipairs(arena_lights) do
                        if l and l.x and l.z and l.radius and l.radius >= 2.2
                            and guardian_segment_clears(px, pz, l.x, l.z, gx, gz, 5.2)
                            and not guardian_tentacle_danger(l.x, l.z, tentacles) then
                            local dl = distance(px, pz, l.x, l.z)
                            if dl > 2.2 and dl < best_ld then tx, tz, best_ld = l.x, l.z, dl end
                        end
                    end
                    if not tx and e.lantern_x and distance(px, pz, e.lantern_x, e.lantern_z) > 2.2 then
                        local rx, rz = guardian_retreat(px, pz, gx, gz, tentacles, pillars, 7.0, false, nil, nil, ax, az, e, t, other_threats)
                        if rx then tx, tz = rx, rz else tx, tz = e.lantern_x, e.lantern_z end
                    end
                    if tx then
                        phase(e, "return_to_light", "return to lit dropped lantern")
                        local sx, sz = guardian_steer_around_pillar(px, pz, tx, tz, pillars, tentacles, ax, az)
                        move(e, sx, sz, not player:HasTag("moving"), true)
                        return
                    end
                end
            end
        end
        -- Carry lit lantern (or backup torch if lantern is dropped on the arena floor!) whenever outside permanent flower_cave / fresh glow (<21s) / ground light!
        -- Crucial: during fading glowberry (t=21..60s), player:IsInLight() still lies true at a 0.4u pinhole — falling back to api.light() prevents total-darkness blindness!
        if not stunned and not ambient_lit and not (e.shadow_swing_until and t < e.shadow_swing_until)
            and (not hands or hands.prefab ~= "lantern") and t >= (e.weapon_retry or 0) then
            if api.guardian_equip_lantern and api.guardian_equip_lantern() then
                e.weapon_retry = t + 0.4
            elseif (not hands or hands.prefab ~= "torch") and api.light and t >= (e.light_retry or 0) then
                e.light_retry = t + 0.45
                local ok, lit = pcall(api.light)
                if ok and lit then
                    e.weapon_retry = t + 0.4
                elseif not urgent_ag_avoid and not any_attacking_shadow and not any_close_shadow
                    and not guardian_tentacle_danger(px, pz, tentacles)
                    and api.guardian_craft_torch and t >= (e.torch_craft_at or 0) then
                    local pre_tc = api.guardian_item_count and api.guardian_item_count("torch") or 0
                    local tc_res = api.guardian_craft_torch()
                    if tc_res == "stopping" then return end
                    if tc_res then
                        e.torch_craft_at = t + 2.5
                        e.torch_crafting_until = t + 1.25
                        e.torch_craft_pre_cnt = pre_tc
                        return
                    end
                    e.torch_craft_at = t + 2.0
                end
            end
        end
        local anchor_x, anchor_z = e.lantern_x or arena_x, e.lantern_z or arena_z
        -- Safe healing: require no shadow within 9.5u normally, and ALWAYS require no shadow within 5.2u (any_urgent_heal_block) even at low HP!
        -- Stale blue_cap only heals +7 HP while freezing Wilson for 0.85s — eating inside 5.2u of a Terrorbeak (-10 HP in 0.53s!) is a guaranteed net HP loss!
        local heal_hp = e.health or 150
        local low_hp_heal = heal_hp <= 55 or (e.slamming_caps and heal_hp <= 85)
        local heal_sh_ok = ((heal_hp <= 75 or (e.slamming_caps and heal_hp <= 95)) and not any_urgent_heal_block)
            or (not any_heal_blocking_shadow)
        local dangerous_bite = anim_name == "bite" and dist < 8.5
        local heal_stun_ok = (not stunned) or (heal_hp <= 40 and anim_name ~= "stun_pst" and not any_urgent_heal_block)
        if t >= (e.heal_retry or 0) and heal_sh_ok
            and heal_stun_ok
            and anim_name ~= "jump_atk_pre" and anim_name ~= "jump_atk_loop" and not dangerous_bite and not charging
            and (safe_window or (low_hp_heal and stunned and anim_name ~= "stun_pst") or dist >= (low_hp_heal and 8.0 or 11.5))
            and not in_tentacle then
            local hp = e.health or 150
            local san = player.replica.sanity and player.replica.sanity:GetCurrent() or 100
            local ate = false
            if hp <= 135 and dist >= 12.5 and #other_threats == 0 and api.guardian_eat then ate = api.guardian_eat("cookedmeat") end
            if not ate and hp <= 115 and (hp <= 55 or (san <= 5 and hp <= 112) or e.slamming_caps) and api.guardian_eat then
                ate = api.guardian_eat("blue_cap")
                if ate == true or ate == "wait" then e.slamming_caps = true end
            end
            if ate == "wait" then return end
            if ate == true then
                e.heal_retry = t + (e.slamming_caps and 0.45 or 1.2)
                event("guardian_heal", {hp = hp})
                return
            end
        end
        -- Priority 0.5: GroundPound Ring 2 (5.35u, -20 HP!) fires ~0.20-0.40s after leap landing (persists across stun_jump_pre -> stun_loop!) — NEVER step or stall inside 5.95u!
        -- Never stop dead on top of a tentacle at 5.95..6.2u (Attempt 189 425.1s death!): let evade_tentacle immediately bolt clear!
        if e.groundpound_ring2_until and t < e.groundpound_ring2_until and (dist < 5.95 or (dist < 6.2 and not in_tentacle)) then
            phase(e, "dodge_leap_air", "stay outside leap groundpound Ring 2")
            if dist < 5.95 then
                local rx, rz = guardian_retreat(px, pz, gx, gz, tentacles, pillars, 7.2, false, nil, nil, ax, az, e, t, other_threats)
                if rx then
                    -- Bypass move()'s 0.35s throttle on Tick 1 of stun_jump_pre (or after hit-flinch!) so Ring 2 escape fires IMMEDIATELY!
                    if not e.ring2_escaped_at or (not player:HasTag("moving") and t >= e.ring2_escaped_at + 0.14) then
                        e.move_retry = 0
                        e.ring2_escaped_at = t
                    end
                    move(e, rx, rz, true, true)
                end
            elseif player:HasTag("moving") then
                api.stop()
            end
            return
        end
        -- Per SGshadowcreature.lua & SGruinsnightmare.lua: StartAttack() runs on Frame 0 (Terrorbeak/Ruinsnightmare period=1.5s, Crawler=2.5s),
        -- DoAttack hits Frame 16 (0.533s) for atk_pre or Frame 20 (0.667s) for ruinsnightmare atk_walk_pre!
        e.shadow_was_atk = e.shadow_was_atk or {}
        e.shadow_atk_start = e.shadow_atk_start or {}
        e.shadow_was_walk_atk = e.shadow_was_walk_atk or {}
        e.beak_punish_until = e.beak_punish_until or {}
        local close_shadow, clearable_shadow, baitable_shadow = nil, nil, nil
        local new_sh_atk = false
        local atk_shadows = {}
        local best_dodge_d, best_clear_d, best_bait_d = math.huge, math.huge, math.huge
        -- NEVER let evade_shadow walk Wilson OUT from behind a pillar during an active 17 u/s charge (atk) or final 0.25s launch lock (Attempt 196 223.8s/230.9s/234.9s gores!)
        -- During the first 1.22s of atk_pre/paw_loop behind cover, ag_urgent stays false so Wilson can still dodge/swat shadows cleanly behind the pillar!
        local ag_urgent = (anim_name == "atk" and dist < 20.0)
            or (((anim_name == "bite" and (anim_frame or 0) < 16) or anim_name == "gore") and dist < 6.2)
            or (not stunned and not behind_pillar and dist < 4.8)
            or ((anim_name == "atk_pre" or anim_name == "paw_loop") and not behind_pillar and (dist < 7.0 or (dist < 11.2 and (t - (e.paw_at or t)) >= 0.25)))
            or ((anim_name == "paw_loop") and e.paw_at and ((not behind_pillar and dist < 11.5 and (t - e.paw_at) >= 0.85) or (t - e.paw_at) >= 1.22))
            or anim_name == "jump_atk_loop"
            or (anim_name == "jump_atk_pre" and e.leap_pre_at and leap_el >= (dist < 5.2 and 0.70 or 0.95))
        -- Dodge ruinsnightmare double pincer horn projectiles (50 dmg AOE along Transform:GetRotation()!) strictly perpendicular!
        if #horns > 0 and not ag_urgent then
            for _, h in ipairs(horns) do
                local theta = h.rot * (math.pi / 180)
                local vx, vz = math.cos(theta), -math.sin(theta)
                local rx, rz = px - h.x, pz - h.z
                local along = rx * vx + rz * vz
                local perp = rx * (-vz) + rz * vx
                if along >= -1.5 and along <= 12.5 and math.abs(perp) < 3.0 then
                    phase(e, "evade_shadow", "sidestep ruinsnightmare double horn projectile")
                    if e.dodge_kind ~= "horn" or not guardian_continue_dodge(e, px, pz, t) then
                        local sign = perp >= 0 and 1 or -1
                        local tx, tz = nil, nil
                        for _, sgn in ipairs({sign, -sign}) do
                            for _, step in ipairs({4.8, 3.6}) do
                                local cx, cz = px + (-vz) * sgn * step, pz + vx * sgn * step
                                if guardian_safe_pt(cx, cz, tentacles, pillars, nil, nil, nil, ax, az, ax and 19.5 or nil)
                                    and (stunned or distance(cx, cz, gx, gz) >= 4.2) then
                                    tx, tz = cx, cz; break
                                end
                            end
                            if tx then break end
                        end
                        if tx then guardian_commit_move(e, px, pz, tx, tz, t, 0.55, true, pillars, tentacles, ax, az, "horn") end
                    end
                    return
                end
            end
        end
        -- Allow swinging at shadows while SAFE behind a pillar during AG charge windup/charge (no stepping out: capped <=3.8u below!)
        local safe_cover_charge = behind_pillar and dist >= 7.0 and anim_name ~= "jump_atk_loop"
        local can_clear_shadow = (stunned and anim_name ~= "stun_pst")
            or ((not ag_urgent) and ((safe_cover_charge and anim_name ~= "jump_atk_pre")
                or (dist >= 8.5 and not charging and anim_name ~= "jump_atk_pre")))
        local can_dismiss_shadow = (not ag_urgent) and (not charging or safe_cover_charge) and anim_name ~= "jump_atk_pre" and (anim_name ~= "bite" or (anim_frame or 0) >= 16)
            and ((stunned and anim_name ~= "stun_pst") or dist >= 8.5 or behind_pillar)
        local near_ground_light_now = ambient_lit
        local fast_shadow_count, beak_count, crawl_count, near_beak_count, near_shadow_total = 0, 0, 0, 0, 0
        for _, sh in ipairs(other_threats) do
            local sh_d = distance(px, pz, sh.x, sh.z)
            if sh.is_beak or sh.is_ruins then fast_shadow_count = fast_shadow_count + 1 end
            if sh.is_beak and not sh.is_ruins then
                beak_count = beak_count + 1
                if sh_d <= 9.5 then near_beak_count = near_beak_count + 1 end
            elseif sh.is_crawl then
                crawl_count = crawl_count + 1
            end
            if (sh.is_beak or sh.is_crawl) and sh_d <= 8.0 then near_shadow_total = near_shadow_total + 1 end
        end
        -- Exact strategy: 1 Crawling Horror alone -> ignore (only pre-hit/swat if right in the way);
        -- ANY Terrorbeak/Nightmarebeak (stay committed across its 10-15u hit-teleports when arena light exists so we FINISH killing it!)
        -- OR 2+ nightmare creatures of ANY kind -> get to safety first (behind pillar / far lit interior) and clear them (+33/+15 sanity)!
        local has_arena_light = near_ground_light_now or (#arena_lights > 0) or (e.lantern_x ~= nil)
        local focus_clear_shadows = (has_arena_light and beak_count >= 1) or (near_beak_count >= 1) or (near_shadow_total >= 2)
        -- ALWAYS update shadow attack/cooldown state every tick (even during ag_urgent!) so punish windows are never missed!
        for _, sh in ipairs(other_threats) do
            local guid = sh.entity.GUID
            local sd = distance(px, pz, sh.x, sh.z)
            local was_atk = e.shadow_was_atk[guid]
            if sh.attacking and not was_atk then
                e.shadow_atk_start[guid] = t
                e.shadow_was_walk_atk[guid] = (sh.is_walk_atk == true) or (sh.is_spider_leap == true)
                -- StartAttack() fires on Frame 0 (Terrorbeak/Nightmarebeak period=1.50s, Crawler=2.50s, Spider=2.0s+).
                -- Cap beak punish window at 1.24s (NOT 1.32s!) so counter-swings finish cleanly before the 1.50s cooldown resets!
                e.beak_punish_until[guid] = t + (sh.is_ruins and 1.24 or (sh.is_beak and 1.24 or 2.10))
            end
            e.shadow_was_atk[guid] = sh.attacking
            local atk_el = sh.attacking and (t - (e.shadow_atk_start[guid] or t)) or 99
            -- SGshadowcreature Frame 16 (0.533s) + 150ms lag = 0.72s; SGruinsnightmare atk_walk_pre Frame 20 (0.667s) + 150ms lag = 0.86s!
            local danger_dur = sh.is_spider and (e.shadow_was_walk_atk[guid] and 0.75 or 0.92)
                or (e.shadow_was_walk_atk[guid] and 0.86 or 0.72)
            local sh_dangerous = sh.attacking and atk_el < danger_dur
            local cover_atk_swat = ag_urgent and anim_name == "atk" and behind_pillar and dist >= 6.5 and sd <= 3.3
            if (not ag_urgent) or cover_atk_swat then
                local punish_window = (not sh_dangerous) and t < (e.beak_punish_until[guid] or 0)
                if not ag_urgent then
                    -- When caught in open ground < 13.0u during AG charge windup, NEVER let a -4 HP Crawler/Spider stall charge_open into a -20 HP AG gore!
                    -- Use behind_pillar (NOT behind_ready_pillar!) so standing behind a cooldown pillar NEVER suppresses dodging an attacking Crawler!
                    local skip_crawl_for_open = (sh.is_crawl or sh.is_spider) and not behind_pillar and dist < 13.0
                        and (anim_name == "atk_pre" or anim_name == "paw_loop")
                    -- SGruinsnightmare.lua: real engine hitrange = 3.5 + Wilson 0.5 = 4.0u (6.5u if planar); terrorbeak/crawler = 3.0 + 0.5 = 3.5u!
                    local sh_atk_r = sh.is_ruins and (sh.entity:HasTag("planar") and 6.5 or 4.9)
                        or (sh.is_spider and (e.shadow_was_walk_atk[guid] and 6.2 or 3.8) or 4.3)
                    -- NEVER flee from a non-attacking Crawling Horror at 2.2u (let Wilson pre-hit/teleport it OR dodge only once it actually starts atk_pre!).
                    local must_dodge = (not skip_crawl_for_open) and ((sh_dangerous and sd <= sh_atk_r)
                        or (not stunned and (sh.is_beak or sh.is_spider) and not sh_dangerous and not punish_window and sd <= (sh.is_ruins and 2.8 or 2.2))
                        or (stunned and (sh.is_beak or sh.is_ruins) and not sh_dangerous and t >= ((e.beak_punish_until[guid] or 0) - 0.15) and sd <= 1.75))
                    if sh_dangerous and sd <= sh_atk_r + 1.0 then
                        atk_shadows[#atk_shadows + 1] = sh
                    end
                    if must_dodge then
                        -- ANY newly-attacking shadow within reach MUST break a stale dodge immediately (even if a slower Crawler was closer!)
                        if sh_dangerous and not was_atk then new_sh_atk = true end
                        local eff_d = sd - ((sh_dangerous and (sh.is_beak or sh.is_ruins)) and 1.2 or 0)
                        if eff_d < best_dodge_d then
                            close_shadow, best_dodge_d = sh, eff_d
                        end
                    end
                end
                local safe_from_second = true
                local pinned_or_lantern_tap = sh.is_beak and punish_window and sd <= 3.3
                    and (behind_pillar
                        or (ax and (math.abs(px - ax) > 11.5 and math.abs(pz - az) > 11.5))
                        or (hands and (hands.prefab == "lantern" or hands.prefab == "torch")))
                if #other_threats >= 2 then
                    for _, osh in ipairs(other_threats) do
                        if osh ~= sh then
                            local oguid = osh.entity.GUID
                            local o_el = osh.attacking and (t - (e.shadow_atk_start[oguid] or t)) or 99
                            local o_dd = osh.is_spider and (e.shadow_was_walk_atk[oguid] and 0.78 or 0.94)
                                or (e.shadow_was_walk_atk[oguid] and 0.90 or 0.76)
                            local o_dangerous = osh.attacking and o_el < o_dd
                            local o_d = distance(px, pz, osh.x, osh.z)
                            -- Require NOT currently in strike windup AND >=0.45s remaining attack cooldown (0.55s for ruinsnightmare!) so Shadow #2 cannot hit mid-swing!
                            -- Use real cooldown end (atk_start + 1.45s for Beaks / 2.35s for Crawlers) rather than capped punish_until (1.24s), which expired 0.21s too early!
                            local cd_end = e.shadow_atk_start[oguid] and (e.shadow_atk_start[oguid] + (osh.is_beak and 1.45 or (osh.is_crawl and 2.35 or 1.95))) or (e.beak_punish_until[oguid] or 0)
                            local o_on_cd = (not o_dangerous) and cd_end > (t + (osh.is_ruins and 0.55 or 0.45))
                            -- Block clear_shadow when a 2nd shadow is attacking within 6.8-7.2u, OR an unbaited 7 u/s Beak/Ruinsnightmare is within 7.2u
                            -- (relaxed to 3.8u for instant zero-walk <=3.3u teleport taps when pinned behind cover/corner or holding lantern so 2 Terrorbeaks can't trap Wilson forever!),
                            -- OR an unbaited slow Crawler/Spider is literally touching Wilson (<2.4u behind pillar / <3.1u open) or directly blocking the walk path!
                            local beak_unbaited_r = (pinned_or_lantern_tap and not osh.is_ruins) and 3.8 or 7.2
                            local block_path_r = (o_dangerous or osh.is_beak or osh.is_ruins) and 2.8 or 1.8
                            if (o_dangerous and o_d <= (osh.is_ruins and 7.2 or (osh.is_spider and 5.0 or (osh.is_crawl and 5.2 or 6.8))))
                                or ((osh.is_beak or osh.is_ruins) and not o_on_cd and o_d <= beak_unbaited_r)
                                or ((osh.is_crawl or osh.is_spider) and not o_on_cd and o_d <= (behind_pillar and 2.4 or 3.1))
                                or (sd > 3.6 and not guardian_segment_clears(px, pz, sh.x, sh.z, osh.x, osh.z, block_path_r)) then
                                safe_from_second = false; break
                            end
                        end
                    end
                end
                local far_enough_from_ag = stunned
                    or (behind_pillar and distance(sh.x, sh.z, gx, gz) >= 4.2)
                    or (distance(sh.x, sh.z, gx, gz) >= 6.0
                        and guardian_segment_clears(px, pz, sh.x, sh.z, gx, gz, math.min(5.2, math.max(1.5, dist - 0.1))))
                -- For 1.50s-period Terrorbeak/Nightmarebeak:
                --   * Terrorbeak (7 u/s, 3.5u reach == Wilson's 3.5u reach) triggers atk_pre before Frame 8 under 150ms Lag Comp OFF latency if unbaited;
                --     always bait its swing cleanly (behind cover or safe lit spot) -> evade_shadow -> instant hitless post-dodge counter-hit!
                --   * On post-dodge counter-hits (punish_window): verify Frame 8 lands BEFORE t_0 + 1.48s (never trade with Attack #2!).
                local swap_t = (near_ground_light_now and hands and (hands.prefab == "torch" or hands.prefab == "lantern")) and 0.25 or 0.0
                local walk_t = math.max(0, (sd - 3.3) / 10.0)
                local beak_time_ok = (not sh.is_beak) or (t + 0.38 + walk_t + swap_t <= (e.shadow_atk_start[guid] or 0) + 1.48)
                -- SGruinsnightmare.lua:14: hitting an 850 HP ruinsnightmare triggers a 75%-chance double 50-dmg horn_attack counter-pincer!
                -- NEVER provoke ruinsnightmare in clear_shadow (just dodge its slow 5 u/s melee strike cleanly); counter-swing ONLY terrorbeak/nightmarebeak/crawlers/spiders!
                if sh.can_hit and not sh.is_ruins and (sh.is_crawl or sh.is_beak or sh.is_spider) and not sh_dangerous and safe_from_second and beak_time_ok then
                    local rt = e.shadow_was_walk_atk[guid] and 0.96 or 0.84
                    local ready_now = (not sh.attacking) or ((sh.is_beak or sh.is_crawl) and atk_el >= rt)
                    local eff_clear_d = sd - ((sh.is_beak and punish_window) and 2.5 or 0)
                    local max_cover_d = (charging and safe_cover_charge) and 3.8 or 99
                    local instant_beak_ok = sh.is_beak and punish_window and (not ag_urgent) and (not charging)
                        and anim_name ~= "jump_atk_pre" and (anim_name ~= "bite" or (anim_frame or 0) >= 16)
                        and dist >= 5.8 and sd <= 3.6
                    if stunned then
                        -- During AG stuns (not stun_pst!): AG is completely immobilized — safely pre-hit an isolated approaching Crawler (<=3.6u)
                        -- or dismiss a recovering Terrorbeak (<=5.4u, prioritized over Crawlers!) / Crawler (<=4.6u).
                        -- Only restrict fast_shadow_count <= 1 when ALREADY in melee range (dist <= 5.0) smashing AG; when farther away (dist > 5.0),
                        -- safe_from_second ALREADY guarantees hitless teleports against 2 Terrorbeaks (fixes Attempt 198 27s 2-Terrorbeak no-swing loop!).
                        local stun_light_ok = near_ground_light_now or (hands and (hands.prefab == "torch" or hands.prefab == "lantern"))
                        local stun_swarm_ok = fast_shadow_count <= 1 or dist > 5.0
                        local spider_swat = sh.is_spider and punish_window and sd <= 3.4
                        local crawl_prehit_stun = sh.is_crawl and stun_swarm_ok and stun_light_ok and (not sh.attacking) and sd <= 3.6
                        local stun_clear_ok = stun_swarm_ok and ((sh.is_beak and stun_light_ok and sd <= 5.4)
                            or (sh.is_crawl and stun_light_ok and sd <= 4.6))
                        if anim_name ~= "stun_pst" and (spider_swat or crawl_prehit_stun or (punish_window and ready_now and stun_clear_ok)) and eff_clear_d < best_clear_d then
                            clearable_shadow, best_clear_d = sh, eff_clear_d
                        end
                    elseif sh.is_spider and punish_window and can_clear_shadow and far_enough_from_ag and sd <= math.min(4.2, max_cover_d) and eff_clear_d < best_clear_d then
                        -- Punish recovering spider_dropper AFTER baiting its leap (never facetank unbaited depth dwellers!)
                        clearable_shadow, best_clear_d = sh, eff_clear_d
                    elseif sh.is_crawl and (not sh.attacking) and can_dismiss_shadow and far_enough_from_ag and (behind_pillar or dist >= 7.0) and (fast_shadow_count == 0 or sd >= 2.8) and sd <= math.min(4.3, max_cover_d) and eff_clear_d < best_clear_d then
                        -- SGshadowcreature.lua:16: Wilson's 3.5u melee range out-reaches slow 3 u/s Crawling Horror's 3.0u attack trigger!
                        -- Pre-hitting from <=4.3u (or <=3.8u behind cover during charge) either teleports it instantly OR deals pre-hit -> cancel-dodge -> post-hit!
                        clearable_shadow, best_clear_d = sh, eff_clear_d
                    elseif cover_atk_swat and punish_window and ready_now and eff_clear_d < best_clear_d then
                        -- Zero-step in-place swat behind cover during active AG charge (teleports close shadow 15u away without leaving pillar!)
                        clearable_shadow, best_clear_d = sh, eff_clear_d
                    elseif (punish_window and (can_dismiss_shadow or instant_beak_ok)) and far_enough_from_ag and sd <= math.min(5.5, max_cover_d) and eff_clear_d < best_clear_d then
                        -- Instant hitless punish/dismissal right after Frame 16/20 (server walks final step into melee range!)
                        clearable_shadow, best_clear_d = sh, eff_clear_d
                    elseif can_clear_shadow and far_enough_from_ag and punish_window and sd <= math.min(6.2, max_cover_d) and eff_clear_d < best_clear_d then
                        clearable_shadow, best_clear_d = sh, eff_clear_d
                    end
                    -- Active baiting during Terrorbeak / 2+ nightmare focus: hold ground in lit open interior when safely far from AG (>=10.5u or behind pillar)!
                    if focus_clear_shadows and near_ground_light_now and not stunned and not charging
                        and anim_name ~= "jump_atk_pre" and anim_name ~= "jump_atk_loop" and (anim_name ~= "bite" or (anim_frame or 0) >= 16)
                        and (dist >= 10.5 or (behind_pillar and dist >= 7.5)) and not in_tentacle
                        and (#tentacles == 0 or guardian_min_dist(px, pz, tentacles) >= 6.4)
                        and not sh.attacking and not punish_window
                        and sh.is_beak
                        and (behind_pillar or not ax or (math.abs(px - ax) <= 12.2 and math.abs(pz - az) <= 12.2))
                        and sd <= 4.8 then
                        local eff_b = sd - 1.5
                        if eff_b < best_bait_d then
                            baitable_shadow, best_bait_d = sh, eff_b
                        end
                    end
                end
            end
        end
        -- Hold an in-progress shadow swing until Frame 8 finishes (~0.40s) so move()/evade_melee/punish_stun NEVER cancel Wilson's swing!
        -- Crucial pre-hit fix: if our target enters Frame 0 of atk_pre MID-SWING (atk_el <= 0.16s, still 0.37s before Frame 16 hits!) and no 2nd shadow is attacking,
        -- LET FRAME 8 CONNECT FIRST (t - shadow_swing_at <= 0.30s) before animation-cancel dodging out of Frame 16!
        local prehit_finish_ok = false
        if close_shadow and #atk_shadows <= 1 and e.shadow_swing_target and e.shadow_swing_at then
            local cs_guid = close_shadow.entity.GUID
            local cs_el = close_shadow.attacking and (t - (e.shadow_atk_start[cs_guid] or t)) or 0
            local sw_el = t - e.shadow_swing_at
            local el_lim = (e.shadow_swing_target == close_shadow.entity) and 0.16 or 0.14
            if close_shadow.is_crawl and close_shadow.attacking and cs_el <= el_lim and sw_el >= 0.05 and sw_el <= 0.30 then
                prehit_finish_ok = true
            end
        end
        if e.shadow_swing_until and t < e.shadow_swing_until and ((not ag_urgent) or (behind_pillar and anim_name == "atk" and dist >= 6.5)) and (not close_shadow or prehit_finish_ok)
            and not in_immediate_tentacle and ((stunned and anim_name ~= "stun_pst") or dist >= 4.8)
            and not ((anim_name == "atk_pre" or anim_name == "paw_loop") and not behind_pillar and dist < 12.0) then
            local st_ent = e.shadow_swing_target
            local swing_started_ok = (t - (e.shadow_swing_at or t) < 0.32) or player:HasTag("attack") or player:HasTag("moving")
            if swing_started_ok and st_ent and st_ent:IsValid() and not st_ent:HasTag("isdead") then
                local stx, _, stz = st_ent.Transform:GetWorldPosition()
                if distance(px, pz, stx, stz) <= 5.5 then
                    phase(e, "clear_shadow", "finishing committed swing on nightmare creature")
                    return
                end
            end
            e.shadow_swing_until, e.shadow_swing_target = nil, nil
        end
        -- Counter-smack / pre-hit shadow (100% hitless teleport + kill for +15/+33 sanity!).
        -- When holding lantern or torch in the dark (including behind a pillar!), still smack shadows within 5.8u (teleports them 15u away!) — NEVER drop lantern in open dark!
        local clear_sh_d = clearable_shadow and distance(px, pz, clearable_shadow.x, clearable_shadow.z) or 99
        local can_swing_shadow = near_ground_light_now
            or (hands and (hands.prefab == "lantern" or hands.prefab == "torch") and clear_sh_d <= 5.8)
        if clearable_shadow and can_swing_shadow and not close_shadow and not in_immediate_tentacle then
            phase(e, "clear_shadow", "punish recovering nightmare creature (+15/+33 sanity)")
            -- Break any active evade_shadow/evade_melee walk immediately so Wilson stops running AWAY from the recovering shadow!
            if e.dodge_tx then
                e.dodge_tx, e.dodge_tz, e.dodge_until, e.dodge_kind = nil, nil, nil, nil
                e.move_retry = 0
            end
            if near_ground_light_now then
                local weapon, equipped = api.weapon(false, "minotaur")
                if weapon and (not equipped or (hands and (hands.prefab == "torch" or hands.prefab == "lantern"))) then
                    if t >= (e.weapon_retry or 0) then
                        e.weapon_retry = t + 0.25
                        dispatch(e, api.equip_weapon, weapon)
                    end
                    return
                end
            end
            -- SGshadowcreature.lua: State "attack" keeps StateTag("attack") until animqueueover (~1.10s), suppressing EventHandler("attacked") -> GoToState("hit") teleport!
            -- Step back into melee range during [0.58s..0.88s], then swing ONLY once (not sh.attacking) or (beak and atk_el >= 0.88s) so Frame 8 lands at server ~1.20-1.32s:
            -- AFTER State "attack" ends (guaranteed teleport!) and BEFORE Terrorbeak's 1.50s next attack!
            local sh_guid = clearable_shadow.entity.GUID
            local sh_atk_el = clearable_shadow.attacking and (t - (e.shadow_atk_start[sh_guid] or t)) or 99
            local ready_t = e.shadow_was_walk_atk[sh_guid] and 0.96 or 0.84
            local ready_to_teleport_hit = clearable_shadow.is_spider or (not clearable_shadow.attacking) or ((clearable_shadow.is_beak or clearable_shadow.is_crawl) and sh_atk_el >= ready_t)
            local pillar_in_way = guardian_pillar_blocks(px, pz, clearable_shadow.x, clearable_shadow.z, pillars, 2.2) ~= nil
            local tent_in_way = guardian_tentacle_blocks(px, pz, clearable_shadow.x, clearable_shadow.z, tentacles) ~= nil
            if not ready_to_teleport_hit then
                -- Close smoothly to 3.4u while waiting for animqueueover so the teleport-swing fires with 0 walk delay!
                if clear_sh_d > 3.5 or pillar_in_way or tent_in_way then
                    local sx, sz = guardian_steer_around_pillar(px, pz, clearable_shadow.x, clearable_shadow.z, pillars, tentacles, ax, az)
                    move(e, sx, sz, true, true)
                end
                return
            end
            -- Send native RPC.LeftClick(ACTIONS.ATTACK, noforce=true) directly from <= 4.8u (server walks final <=1.3u and swings on Frame 1 of 3.5u!)
            if clear_sh_d > 4.8 or pillar_in_way or tent_in_way then
                local sx, sz = guardian_steer_around_pillar(px, pz, clearable_shadow.x, clearable_shadow.z, pillars, tentacles, ax, az)
                move(e, sx, sz, true, true)
                return
            end
            -- NEVER call api.stop() here! Native RPC.LeftClick(ACTIONS.ATTACK) walks the final step and swings cleanly on the server;
            -- calling api.stop() on subsequent ticks cancels the buffered ATTACK action before Frame 8!
            if t >= (e.shadow_hit_at or 0) and not player.replica.combat:InCooldown() then
                e.shadow_hit_at = t + 0.50
                local sent = false
                if api.guardian_attack_shadow then
                    sent = api.guardian_attack_shadow(clearable_shadow.entity)
                else
                    sent = dispatch(e, api.attack_held, clearable_shadow.entity, true)
                end
                if sent then
                    local walk_t = math.min(0.22, math.max(0, (clear_sh_d - 3.4) / 6.0))
                    e.shadow_swing_at = t
                    e.shadow_swing_until = t + 0.40 + walk_t
                    e.shadow_swing_target = clearable_shadow.entity
                    if stunned then e.stun_shadow_swiped_at = t end
                end
            end
            return
        end
        -- Never let tentacle/blood-drop avoidance hijack an active 17 u/s AG charge, open-ground charge windup (<15.0u or >=0.65s -> charge_open avoids tentacles while opening distance!), or Phase 2 leap dodge!
        local tent_ag_urgent = ag_urgent
            or ((anim_name == "atk_pre" or anim_name == "paw_loop") and not behind_pillar and dist < 15.0)
            or ((anim_name == "paw_loop") and e.paw_at and not behind_pillar and (t - e.paw_at) >= 0.65)
        if (in_tentacle and not tent_ag_urgent) or close_shadow then
            -- Immediate tentacle / falling-column danger takes priority, EXCEPT emerging minotaur_blood_big puddles (~2.25s before whipping)
            -- MUST NEVER hijack evade_shadow away from an actively attacking nightmare creature (0.53s to -10 HP)!
            local tent_priority = in_tentacle and not tent_ag_urgent
                and (in_immediate_tentacle or not (close_shadow and close_shadow.attacking))
            phase(e, tent_priority and "evade_tentacle" or "evade_shadow", tent_priority and "bolt clear of shadow tentacle cluster" or "sidestep committed shadow strike")
            -- Break stale non-matching dodges immediately!
            -- Crucially: break charge_perp/melee dodges when entering a tentacle, AND never let evade_shadow break a valid tentacle escape!
            if tent_priority then
                -- Break non-tentacle dodges immediately; only break our own tentacle dodge if >0.35s old (prevents 33ms self-wipe on Pass-3 fallback!)
                if e.dodge_tx and (e.dodge_kind ~= "tentacle" or (t - (e.dodge_set_at or 0) >= 0.35 and guardian_tentacle_danger(e.dodge_tx, e.dodge_tz, tentacles))) then
                    e.dodge_tx, e.dodge_tz, e.dodge_until, e.dodge_kind = nil, nil, nil, nil
                end
            elseif close_shadow and e.dodge_tx and e.dodge_kind ~= "shadow" then
                e.dodge_tx, e.dodge_tz, e.dodge_until, e.dodge_kind = nil, nil, nil, nil
            elseif new_sh_atk and e.dodge_tx and e.dodge_kind == "shadow" then
                -- Only hold an active ATTACK-triggered shadow sprint if our current target clears ALL attacking shadows (never hold a pre-step dodge!).
                local still_safe = e.dodge_was_atk == true
                if still_safe then
                    for _, ash in ipairs(atk_shadows) do
                        local req = ash.is_ruins and 4.65 or 4.20
                        local d_now_a = distance(px, pz, ash.x, ash.z)
                        if distance(e.dodge_tx, e.dodge_tz, ash.x, ash.z) < req
                            or not guardian_segment_clears(px, pz, e.dodge_tx, e.dodge_tz, ash.x, ash.z, math.min(req - 0.5, math.max(1.8, d_now_a - 0.1))) then
                            still_safe = false; break
                        end
                    end
                end
                if not still_safe then
                    e.dodge_tx, e.dodge_tz, e.dodge_until, e.dodge_kind, e.dodge_was_atk = nil, nil, nil, nil, nil
                end
            end
            if not guardian_continue_dodge(e, px, pz, t) then
                local sx, sz = close_shadow and close_shadow.x or gx, close_shadow and close_shadow.z or gz
                local sd_now = distance(px, pz, sx, sz)
                local cur_td = guardian_min_dist(px, pz, tentacles)
                local tx, tz, best_sc = nil, nil, -math.huge
                -- Tentacle escape bolts 6.0-7.5u completely out of the 4.5-6.0u whip cluster in ONE decisive sprint;
                -- shadow sidestep uses a compact radius landing cleanly at ~5.0-5.4u (well outside 3.5u claws, right inside instant counter-smack range!).
                local truly_stunned = stunned and anim_name ~= "stun_pst"
                local ring2_active = e.groundpound_ring2_until ~= nil and t < e.groundpound_ring2_until
                local compact_r = close_shadow and math.max(3.0, (close_shadow.is_ruins and 5.8 or 5.3) - sd_now) or 4.2
                local rads = tent_priority and ((truly_stunned and not ring2_active) and {4.0, 5.5, 7.0} or {6.5, 5.2, 8.0})
                    or (truly_stunned and {math.min(4.2, compact_r), 4.2, 5.4} or {compact_r, 4.2, 5.4, 6.6})
                local paw_winding = (anim_name == "atk_pre" or anim_name == "paw_loop") and not behind_pillar
                local min_ag = ring2_active and 6.2 or (truly_stunned and 0 or (tent_priority and math.max(paw_winding and (dist - 0.5) or 5.5, math.min(7.5, dist + 0.5)) or (dist < 4.5 and (dist + 0.8) or 5.0)))
                for _, pass in ipairs({1, 2, 3}) do
                    local ag_floor = ring2_active and 6.0 or (pass == 1 and min_ag or (truly_stunned and 0 or (anim_name == "stun_pst" and 3.6 or (tent_priority and math.max(paw_winding and (dist - 1.0) or 5.2, math.min(6.0, dist + 0.2)) or math.max(4.8, math.min(5.4, dist + 0.3))))))
                    for _, rad in ipairs(rads) do
                        for i = 0, 15 do
                            local ang = i * (math.pi / 8)
                            local x, z = px + math.cos(ang) * rad, pz + math.sin(ang) * rad
                            local not_blk = true
                            if pass < 3 and e.blocked_dirs then
                                local cx, cz = math.cos(ang), math.sin(ang)
                                for _, b in ipairs(e.blocked_dirs) do
                                    if t < b.until_t and (cx * b.dx + cz * b.dz) >= 0.70 then not_blk = false; break end
                                end
                            end
                            local ds = distance(x, z, sx, sz)
                            local dg = distance(x, z, gx, gz)
                            local td = guardian_min_dist(x, z, tentacles)
                            local fx, fz = px + math.cos(ang) * math.min(2.25, rad), pz + math.sin(ang) * math.min(2.25, rad)
                            local impact_d = distance(fx, fz, sx, sz)
                            local min_all_sh = impact_d
                            local clears_other_sh = true
                            for _, sh in ipairs(other_threats) do
                                local d_sh = distance(fx, fz, sh.x, sh.z)
                                if d_sh < min_all_sh then min_all_sh = d_sh end
                                if sh ~= close_shadow then
                                    local sh_d0 = distance(px, pz, sh.x, sh.z)
                                    local body_r = math.min(2.6, math.max(1.3, sh_d0 - 0.15))
                                    if not guardian_segment_clears(px, pz, x, z, sh.x, sh.z, body_r) or distance(x, z, sh.x, sh.z) < 2.6 then
                                        clears_other_sh = false
                                    end
                                end
                            end
                            -- Real engine hit ranges: ruinsnightmare = 3.5 + 0.5 = 4.0u, terrorbeak/crawler = 3.0 + 0.5 = 3.5u!
                            -- Require BOTH mid-step (fx, fz) AND destination (ds) clear of strike reach, AND Pass 1 must NEVER run straight through another shadow's body!
                            local min_impact = (close_shadow and close_shadow.is_ruins) and 4.65 or 4.20
                            local clears_all_atk = impact_d >= min_impact and ds >= (min_impact + 0.40)
                            local min_atk_impact = impact_d
                            if #atk_shadows >= 2 then
                                for _, ash in ipairs(atk_shadows) do
                                    local ad = distance(fx, fz, ash.x, ash.z)
                                    local ad_end = distance(x, z, ash.x, ash.z)
                                    local req = ash.is_ruins and 4.65 or 4.20
                                    if ad < min_atk_impact then min_atk_impact = ad end
                                    if ad < req or ad_end < req + 0.30 then clears_all_atk = false end
                                end
                            end
                            local away_dot = (x - px) * (px - sx) + (z - pz) * (pz - sz)
                            local not_thru_sh = (not close_shadow) or sd_now < 0.35 or away_dot >= -0.15 * rad * sd_now
                            local clears_sh = (not close_shadow) or (pass == 1 and clears_all_atk and clears_other_sh and not_thru_sh) or (pass == 2 and not_thru_sh and ds > sd_now + 1.8 and (#atk_shadows < 2 or min_atk_impact >= 3.85)) or (pass == 3)
                            -- Even while stunned, AG's physics capsule (2.2u) + Wilson (0.5u) = 2.70u SOLID WALL — NEVER pick an orbit chord crossing < 2.85u (stalls Wilson nose-first into AG for -10 HP)!
                            -- NEVER drop ag_floor when AG is AWAKE (walking into AG's 5.1u bite reach triggers -20 HP x2 bites!); only allow brushing past while stunned or waking in stun_pst!
                            local ag_body_only = (truly_stunned and not ring2_active) or (tent_priority and anim_name == "stun_pst" and not ring2_active)
                            local clears_ag = (ag_body_only and dg >= 3.05 and guardian_segment_clears(px, pz, x, z, gx, gz, math.min(2.85, math.max(2.0, dist - 0.10))))
                                or (not ag_body_only and dg >= ag_floor and guardian_segment_clears(px, pz, x, z, gx, gz, math.min(3.6, math.max(2.2, dist - 0.3))))
                            -- Pass 1 & 2 require fully clear of ALL tentacles + passable midpoint; Pass 3 (multi-tentacle surround) bolts to the point maximizing min tentacle distance!
                            local tent_ok = (pass < 3 and guardian_safe_pt(x, z, tentacles, pillars, nil, nil, nil, ax, az, ax and 20.0 or nil)
                                and guardian_passable((px + x) * 0.5, (pz + z) * 0.5, true)
                                and not guardian_tentacle_blocks(px, pz, x, z, tentacles))
                                or (pass == 3 and guardian_passable(x, z, true) and guardian_pillar_clear(x, z, pillars, 2.95, 1.65)
                                    and (not ax or (math.abs(x - ax) <= 15.2 and math.abs(z - az) <= 15.2))
                                    and (not tent_priority or td > cur_td + 0.35))
                            if not_blk and clears_sh and clears_ag and tent_ok
                                and (pass == 3 or not guardian_pillar_blocks(px, pz, x, z, pillars, 1.75)) then
                                -- NEVER trap Wilson inside a dead-end exterior corner pocket with 2+ shadows while AG is NOT charging (Attempt 199 SE corner death!)
                                local corner_swarmed = ax and (math.abs(px - ax) > 11.5 and math.abs(pz - az) > 11.5) and #other_threats >= 2 and not charging
                                local stays_behind_col = (not truly_stunned) and (not corner_swarmed) and behind_pillar and guardian_pillar_blocks(gx, gz, x, z, pillars) ~= nil
                                local dl_cand = e.lantern_x and distance(x, z, e.lantern_x, e.lantern_z) or 99
                                local near_dropped_lantern = e.lantern_x and distance(px, pz, e.lantern_x, e.lantern_z) <= 10.5
                                    and not guardian_tentacle_danger(e.lantern_x, e.lantern_z, tentacles)
                                local wx_out = ax and math.abs(x - ax) > 12.6
                                local wz_out = ax and math.abs(z - az) > 12.6
                                -- Never let exterior-corner wall_pen (-34) eject Wilson OUT from behind a safe exterior column or AWAY from his dropped lantern!
                                local wall_pen = (stays_behind_col or (near_dropped_lantern and dl_cand <= 4.5)) and 0 or ((wx_out and wz_out) and -34 or ((wx_out or wz_out) and -16 or 0))
                                local atk_sh_pen = (close_shadow and close_shadow.attacking and not clears_all_atk) and -90 or 0
                                local other_sh_pen = (clears_other_sh and 0 or -48) + (not_thru_sh and 0 or -60) + atk_sh_pen
                                local sc
                                if tent_priority then
                                    -- Maximize immediate exit velocity away from closest tentacle + stay clear of AG & shadows!
                                    local exit_step = closest_tent and (distance(fx, fz, closest_tent.x, closest_tent.z) - distance(px, pz, closest_tent.x, closest_tent.z)) or 0
                                    if truly_stunned and not ring2_active then
                                        sc = math.min(9, td) * 3.5 + exit_step * 4.0 - math.abs(dg - 3.8) * 2.0 + math.min(6, min_all_sh) + wall_pen + other_sh_pen
                                    else
                                        sc = math.min(10, td) * 4.0 + exit_step * 4.5 + math.min(12, dg) * 1.3 + math.min(6, min_all_sh) * 1.5 - (ax and distance(x, z, ax, az) * 0.25 or 0) + wall_pen + other_sh_pen
                                    end
                                else
                                    -- During AG stuns, orbit tangentially around AG's 3.8u melee ring in Pass 1 while strictly clearing AG's 2.7u capsule AND shadows >=4.2-4.65u!
                                    local stun_stay_w = (pass == 1) and 2.2 or 1.2
                                    local stun_stay = truly_stunned
                                        and (-math.abs(dg - 3.75) * stun_stay_w)
                                        or (math.min(12, dg) * 1.2)
                                    -- Stand ground ON our dropped lantern (BOTH during stuns AND outside stuns!): dodge AROUND the lantern within <=4.2u
                                    -- so Wilson stays lit, dismisses shadows from the lantern, and can scoop the lantern immediately instead of dodging away into darkness!
                                    local lantern_tether = 0
                                    if near_dropped_lantern then
                                        if dl_cand <= 4.2 then
                                            lantern_tether = 40.0 - dl_cand * 2.5
                                        else
                                            lantern_tether = -12.0 * (dl_cand - 4.2)
                                        end
                                    end
                                    -- SGruinsnightmare lunges straight forward at 20 u/s for ~5.5u! Reward perpendicular sidestep off its dash line instead of running straight away!
                                    local dash_perp_b = 0
                                    if close_shadow and close_shadow.is_ruins and close_shadow.attacking then
                                        local rdx, rdz = px - sx, pz - sz
                                        local rl = math.max(0.1, math.sqrt(rdx * rdx + rdz * rdz))
                                        local rux, ruz = rdx / rl, rdz / rl
                                        local mvx, mvz = math.cos(ang), math.sin(ang)
                                        local sin_perp = math.abs(mvx * (-ruz) + mvz * rux)
                                        dash_perp_b = sin_perp * 18.0
                                    end
                                    local lit_b = (close_shadow and not close_shadow.is_ruins and pt_ambient_lit(x, z)) and 6.0 or 0
                                    -- When fighting shadows behind a column, stay tightly inside cover instead of bolting out into the open!
                                    local cover_stay_b = lantern_tether
                                    if not truly_stunned and stays_behind_col then
                                        local cover_w = (anim_name == "atk_pre" or anim_name == "paw_loop") and 42.0 or 16.0
                                        cover_stay_b = cover_stay_b + cover_w
                                    end
                                    -- Hard-avoid active tentacles even on evade_shadow Pass 3 (Attempt 192 648.2s lethal 11->0 HP tentacle whip!)
                                    local sh_tent_pen = (pass == 3 and (guardian_tentacle_danger(x, z, tentacles) or guardian_tentacle_blocks(px, pz, x, z, tentacles))) and -110 or (math.min(8, td) * 1.8)
                                    local ds_term = (close_shadow and not close_shadow.is_ruins and #atk_shadows <= 1 and rad == compact_r)
                                        and (-math.abs(ds - 5.2) * 1.2) or (ds * 0.6)
                                    sc = min_all_sh * 4.0 + min_atk_impact * 3.5 + impact_d * 2.0 + ds_term + dash_perp_b + lit_b + cover_stay_b + sh_tent_pen + stun_stay - (ax and distance(x, z, ax, az) * 0.25 or 0) + wall_pen + other_sh_pen
                                end
                                if sc > best_sc then tx, tz, best_sc = x, z, sc end
                            end
                        end
                        if tx then break end
                    end
                    if tx then break end
                end
                if not tx then
                    tx, tz = guardian_retreat(px, pz, gx, gz, tentacles, pillars, stunned and 4.5 or 10.0, phase2, nil, nil, ax, az, e, t, other_threats)
                end
                local hold_t = tent_priority and 0.70 or 0.64
                guardian_commit_move(e, px, pz, tx, tz, t, hold_t, true, pillars, tentacles, ax, az, tent_priority and "tentacle" or "shadow")
                e.dodge_was_atk = tent_priority or (close_shadow and close_shadow.attacking == true) or false
            end
            return
        end
        -- Passive safe bait: NEVER walk TOWARD a 7 u/s Terrorbeak! If a ready shadow is already closing inside 4.8u when safe & lit,
        -- simply hold ground with Ham Bat equipped so it swings at 3.5u -> step out cleanly -> instant counter-smack!
        if baitable_shadow and not close_shadow and not in_tentacle then
            phase(e, "hunt_shadow", "hold ground to bait approaching shadow swing cleanly")
            local weapon, equipped = api.weapon(false, "minotaur")
            if weapon and (not equipped or (hands and (hands.prefab == "torch" or hands.prefab == "lantern"))) then
                if t >= (e.weapon_retry or 0) then
                    e.weapon_retry = t + 0.25
                    dispatch(e, api.equip_weapon, weapon)
                end
                return
            end
            if player:HasTag("moving") then api.stop() end
            return
        end
        -- Priority 2: STUNNED — 100% of stun_loop goes to Ham Bat DPS, EXCEPT NEVER walk through / dance in the middle of 2+ unbaited shadows
        -- (Attempt 189 191s, 209s, 252s, 388s: -68 HP from dancing inside 2 Crawlers / Beak+Crawler on AG's stun ring!).
        -- While AG is stunned & harmless, peel cleanly to 6.5..9.5u to separate & dismiss/kill crowded shadows, then smash AG safely!
        local stun_crowd_cnt, stun_crowd_very_close = 0, 0
        for _, sh in ipairs(other_threats) do
            if sh.is_beak or sh.is_crawl then
                local guid = sh.entity.GUID
                local on_cd = (not sh.attacking) and (e.beak_punish_until[guid] or 0) > (t + 0.45)
                local sd_p = distance(px, pz, sh.x, sh.z)
                local sd_g = distance(gx, gz, sh.x, sh.z)
                if not on_cd and (sd_p <= 4.4 or sd_g <= 4.8) then
                    stun_crowd_cnt = stun_crowd_cnt + 1
                    if sd_p <= 3.3 then stun_crowd_very_close = stun_crowd_very_close + 1 end
                end
            end
        end
        local stun_ring_swarmed = (stun_crowd_very_close >= 2) or (stun_crowd_cnt >= 2 and dist > 5.0)
        local dark_combo_blocks_stun = (not near_ground_light_now) and (hands and hands.prefab == "lantern")
            and dist > 5.0 and near_beak_count >= 1 and near_shadow_total >= 2
            and (function()
                for _, sh in ipairs(other_threats) do
                    if sh.is_beak and not sh.is_ruins and distance(px, pz, sh.x, sh.z) <= 4.2 then return true end
                end
                return false
            end)()
        -- IGNORE stunned AG and FINISH live Terrorbeaks first when:
        --   (a) Wilson already dropped his lantern nearby (<=7.5u) and AG stunned in the dark (>5.5u from lantern), OR
        --   (b) Phase 2 AG stunned far away (dist > 7.5u) with any live Terrorbeak while Wilson is lit, OR
        --   (c) 2+ Terrorbeaks are swarming while AG stunned > 5.0u away!
        -- Prevents breaking off Terrorbeak pursuit during stuns or sprinting 20u through 2 Terrorbeaks (Attempt 198 421-448s!).
        local stay_at_lantern_beak = (beak_count >= 1 or (near_shadow_total >= 2 and phase2))
            and e.lantern_x and distance(px, pz, e.lantern_x, e.lantern_z) <= 7.5
            and distance(gx, gz, e.lantern_x, e.lantern_z) > 5.5
            and not pt_ambient_lit(gx, gz)
            and not guardian_tentacle_danger(e.lantern_x, e.lantern_z, tentacles)
        local stun_beak_lit = near_ground_light_now or (beak_count >= 2 and hands and (hands.prefab == "lantern" or hands.prefab == "torch"))
        local finish_beaks_during_stun = beak_count >= 1 and stun_beak_lit
            and ((phase2 and dist > 7.5) or (beak_count >= 2 and dist > 5.0))
        if stunned and (stay_at_lantern_beak or finish_beaks_during_stun) and anim_name ~= "stun_pst" then
            phase(e, "hunt_shadow", stay_at_lantern_beak and "stay at dropped lantern during AG stun to finish Terrorbeak" or "finish live Terrorbeak(s) while AG is harmlessly stunned")
            local weapon, equipped = api.weapon(false, "minotaur")
            if weapon and (not equipped or (hands and (hands.prefab == "torch" or hands.prefab == "lantern"))) then
                if t >= (e.weapon_retry or 0) then
                    e.weapon_retry = t + 0.25
                    dispatch(e, api.equip_weapon, weapon)
                end
                return
            end
            if stay_at_lantern_beak and distance(px, pz, e.lantern_x, e.lantern_z) > 3.6 then
                local sx, sz = guardian_steer_around_pillar(px, pz, e.lantern_x, e.lantern_z, pillars, tentacles, ax, az)
                move(e, sx, sz, not player:HasTag("moving"), true)
            elseif player:HasTag("moving") then
                api.stop()
            end
            return
        end
        if stunned and (dark_combo_blocks_stun or (anim_name ~= "stun_pst" and stun_ring_swarmed)) then
            -- If our dropped lantern is right nearby (<=8.5u) and clear of tentacles, NEVER peel away to a distant flower_cave and abandon the lantern!
            -- Stand ground ON the lantern, fight/dismiss shadows around it, and scoop it before stun ends!
            if e.lantern_x and distance(px, pz, e.lantern_x, e.lantern_z) <= 8.5 and not guardian_tentacle_danger(e.lantern_x, e.lantern_z, tentacles) then
                phase(e, "hunt_shadow", "stand ground on dropped lantern during stun to fight shadows and keep lantern")
                local weapon, equipped = api.weapon(false, "minotaur")
                if weapon and (not equipped or (hands and (hands.prefab == "torch" or hands.prefab == "lantern"))) then
                    if t >= (e.weapon_retry or 0) then
                        e.weapon_retry = t + 0.25
                        dispatch(e, api.equip_weapon, weapon)
                    end
                    return
                end
                if distance(px, pz, e.lantern_x, e.lantern_z) > 3.0 then
                    local sx, sz = guardian_steer_around_pillar(px, pz, e.lantern_x, e.lantern_z, pillars, tentacles, ax, az)
                    move(e, sx, sz, not player:HasTag("moving"), true)
                elseif player:HasTag("moving") then
                    api.stop()
                end
                return
            end
            -- Peel cleanly out of the 2-shadow stun mosh pit into a lit open spot (6.5..10u) while AG is stunned to separate & dismiss shadows!
            phase(e, "hunt_shadow", "peel out of crowded shadows during stun to clear them safely")
            if e.dodge_kind ~= "dark_combo" or not guardian_continue_dodge(e, px, pz, t) then
                local bx, bz, bsc = nil, nil, -math.huge
                for _, l in ipairs(arena_lights) do
                    if l and l.x and l.z and l.radius and l.radius >= 2.2 then
                        local dl = distance(px, pz, l.x, l.z)
                        local dg_l = distance(l.x, l.z, gx, gz)
                        if dl >= 2.5 and dl <= 14.0 and dg_l >= 5.5
                            and guardian_safe_pt(l.x, l.z, tentacles, pillars, nil, nil, nil, ax, az, ax and 13.5 or nil)
                            and not guardian_tentacle_blocks(px, pz, l.x, l.z, tentacles) then
                            local sh_pen = 0
                            for _, sh in ipairs(other_threats) do
                                local sh_d0 = distance(px, pz, sh.x, sh.z)
                                if not guardian_segment_clears(px, pz, l.x, l.z, sh.x, sh.z, math.min(2.8, math.max(0.5, sh_d0 - 0.1))) then sh_pen = sh_pen - 55 end
                                if distance(l.x, l.z, sh.x, sh.z) < 4.2 then sh_pen = sh_pen - 35 end
                            end
                            local sc = 25 - dl + sh_pen
                            if sc > bsc then bx, bz, bsc = l.x, l.z, sc end
                        end
                    end
                end
                if not bx then
                    bx, bz = guardian_retreat(px, pz, gx, gz, tentacles, pillars, 8.5, false, nil, nil, ax, az, e, t, other_threats)
                end
                if bx then guardian_commit_move(e, px, pz, bx, bz, t, 0.55, true, pillars, tentacles, ax, az, "dark_combo") end
            end
            return
        elseif stunned then
            e.leap_pre_at, e.leap_dodge_x, e.leap_dodge_z = nil, nil, nil
            e.dodge_tx, e.dodge_tz, e.dodge_until = nil, nil, nil
            phase(e, "punish_stun", "Ancient Guardian is stunned")
            -- Stay outside GroundPound Ring 2 (5.35u!) for full 0.55s after jump_atk_loop lands (across stun_jump_pre -> stun_loop!)
            if e.groundpound_ring2_until and t < e.groundpound_ring2_until and dist < 6.2 then
                if dist < 5.95 then
                    local rx, rz = guardian_retreat(px, pz, gx, gz, tentacles, pillars, 7.2, false, nil, nil, ax, az, e, t, other_threats)
                    if rx then
                        if not e.ring2_escaped_at or (not player:HasTag("moving") and t >= e.ring2_escaped_at + 0.14) then
                            e.move_retry = 0
                            e.ring2_escaped_at = t
                        end
                        move(e, rx, rz, true, true)
                    end
                elseif player:HasTag("moving") then
                    api.stop()
                end
                return
            end
            local attack_reach = player.replica.combat:GetAttackRangeWithWeapon() + mob:GetPhysicsRadius(0)
            local own_range = math.max(1.5, attack_reach - 0.15)
            local function stun_melee_ring_pt(ring_r)
                local r = math.max(2.5, ring_r)
                local mx = gx + (px - gx) / math.max(0.1, dist) * r
                local mz = gz + (pz - gz) / math.max(0.1, dist) * r
                local direct_sh_blk = false
                for _, sh in ipairs(other_threats) do
                    local sh_d0 = distance(px, pz, sh.x, sh.z)
                    if not guardian_segment_clears(px, pz, mx, mz, sh.x, sh.z, math.min(2.5, math.max(1.2, sh_d0 - 0.1)))
                        or distance(mx, mz, sh.x, sh.z) < 2.2 then
                        direct_sh_blk = true; break
                    end
                end
                if direct_sh_blk or not guardian_pillar_clear(mx, mz, pillars, 2.95, 1.85) or guardian_pillar_blocks(px, pz, mx, mz, pillars, 1.75)
                    or guardian_tentacle_danger(mx, mz, tentacles) or guardian_tentacle_blocks(px, pz, mx, mz, tentacles) then
                    local bmx, bmz, bsc = nil, nil, -math.huge
                    for i = 0, 15 do
                        local ang = i * (math.pi / 8)
                        local cx, cz = gx + math.cos(ang) * r, gz + math.sin(ang) * r
                        if guardian_safe_pt(cx, cz, tentacles, pillars, nil, nil, nil, ax, az, ax and 21.5 or nil, true)
                            and not guardian_tentacle_danger(cx, cz, tentacles) then
                            local blk = guardian_pillar_blocks(px, pz, cx, cz, pillars, 1.75) and -8.0 or 0.0
                            local tblk = guardian_tentacle_blocks(px, pz, cx, cz, tentacles) and -12.0 or 0.0
                            local sh_blk = 0.0
                            for _, sh in ipairs(other_threats) do
                                local sh_d0 = distance(px, pz, sh.x, sh.z)
                                if not guardian_segment_clears(px, pz, cx, cz, sh.x, sh.z, math.min(2.5, math.max(1.2, sh_d0 - 0.1))) then sh_blk = sh_blk - 18.0 end
                                if distance(cx, cz, sh.x, sh.z) < 2.5 then sh_blk = sh_blk - 12.0 end
                            end
                            local hyst = (e.stun_ring_x and distance(cx, cz, e.stun_ring_x, e.stun_ring_z) < 2.4) and 2.5 or 0.0
                            local sc = -distance(px, pz, cx, cz) + blk + tblk + sh_blk + hyst
                            if sc > bsc then bmx, bmz, bsc = cx, cz, sc end
                        end
                    end
                    if bmx then mx, mz = bmx, bmz end
                end
                e.stun_ring_x, e.stun_ring_z = mx, mz
                return mx, mz
            end
            -- Wait briefly for an in-flight lantern drop to replicate before equipping Ham Bat!
            if e.lantern_drop_wait and t < e.lantern_drop_wait then return end
            -- CanEntitySeeTarget checks light at AG's center (gx, gz)! If Wilson is on a flower_cave rim while AG stunned in pitch darkness,
            -- server GetAttackTarget returns nil -> empty-air swings! Drop lantern so BOTH Wilson AND AG are brightly lit!
            local mob_lit = (not mob.IsInLight or mob:IsInLight())
                and (not G.CanEntitySeeTarget or G.CanEntitySeeTarget(player, mob))
            local stun_lit = near_ground_light_now and mob_lit
            -- Drop lantern straight from hands OR inventory right at Wilson's feet inside melee reach — ONLY if >= 0.85s of stun remains and we haven't already picked it up on this stun!
            local drop_r = math.max(4.6, own_range + 0.75)
            local enough_stun_for_drop = (not e.stun_no_redrop) and ((not e.stun_end_at) or ((e.stun_end_at - t) >= 0.85))
            if anim_name ~= "stun_pst" and enough_stun_for_drop and not stun_lit and not ground_lantern_x and dist <= drop_r
                and api.guardian_drop_lantern and t >= (e.lantern_drop_retry or 0) then
                if api.guardian_drop_lantern() then
                    e.lantern_drop_wait = t + 0.35
                    e.lantern_drop_retry = t + 0.6
                    event("guardian_light_dropped", {x = px, z = pz})
                    return
                end
            end
            if anim_name ~= "stun_pst" and enough_stun_for_drop and not mob_lit and dist <= drop_r
                and (not hands or (hands.prefab ~= "lantern" and hands.prefab ~= "torch"))
                and not any_close_shadow and api.light and t >= (e.light_retry or 0) then
                local torch_cnt = api.guardian_item_count and api.guardian_item_count("torch") or 0
                local can_craft_torch = api.guardian_item_count
                    and (api.guardian_item_count("cutgrass") >= 2 and api.guardian_item_count("twigs") >= 2)
                if (not e.lantern_x and can_craft_torch) or (torch_cnt >= 2) then
                    e.light_retry = t + 0.5
                    local ok, lit = pcall(api.light)
                    if ok and lit then return end
                end
            end
            if hands and hands.prefab == "lantern" then
                if stun_lit then
                    -- Both Wilson and AG are in stationary/ambient light — skip dropping lantern and swap straight to Ham Bat!
                elseif anim_name ~= "stun_pst" and enough_stun_for_drop and not ground_lantern_x and dist <= drop_r then
                    return
                elseif dist <= drop_r then
                    -- Too little stun left (<0.85s) to drop+recover lantern safely in darkness: peel early toward next pillar instead of freezing motionless!
                    local rx, rz = guardian_retreat(px, pz, gx, gz, tentacles, pillars, 9.5, phase2, nil, nil, ax, az, e, t, other_threats)
                    if rx then move(e, rx, rz, true, true) end
                    return
                else
                    -- Walk cleanly around any blocking pillar_ruins directly to AG's melee ring while holding the lit lantern!
                    local mx, mz = stun_melee_ring_pt(own_range - 0.25)
                    local sx, sz = guardian_steer_around_pillar(px, pz, mx, mz, pillars, tentacles, ax, az)
                    move(e, sx, sz, true, true)
                    return
                end
            elseif hands and hands.prefab == "torch" then
                if e.toss_pending_until then
                    if t < e.toss_pending_until then
                        -- Let the 0.55s native TOSS action finish without cancelling it via equip_weapon!
                        return
                    end
                    e.toss_pending_until = nil
                end
                local torch_cnt = api.guardian_item_count and api.guardian_item_count("torch") or 0
                local can_craft_torch = api.guardian_item_count
                    and (api.guardian_item_count("cutgrass") >= 2 and api.guardian_item_count("twigs") >= 2)
                local can_toss_torch = (not e.lantern_x and can_craft_torch) or (torch_cnt >= 2)
                if stun_lit then
                    -- Both Wilson and AG are in stationary/ambient light (flower_cave, glowberry, nearby lantern, or tossed torch) — swap straight to Ham Bat!
                elseif anim_name == "stun_pst" or not enough_stun_for_drop then
                    if dist <= drop_r then
                        local rx, rz = guardian_retreat(px, pz, gx, gz, tentacles, pillars, 9.5, phase2, nil, nil, ax, az, e, t, other_threats)
                        if rx then move(e, rx, rz, true, true) end
                    end
                    return
                elseif not can_toss_torch and not pt_ambient_lit(gx, gz) then
                    -- Down to LAST torch with lantern dropped and AG in darkness: NEVER ping-pong across dist=drop_r!
                    -- Walk straight to recover dropped lantern from ANY dist; only craft/retreat if lantern is tentacle-blocked or absent!
                    if e.lantern_x and not guardian_tentacle_danger(e.lantern_x, e.lantern_z, tentacles) then
                        local sx, sz = guardian_steer_around_pillar(px, pz, e.lantern_x, e.lantern_z, pillars, tentacles, ax, az)
                        move(e, sx, sz, true, true)
                    elseif can_craft_torch and not any_attacking_shadow and not any_close_shadow and not in_tentacle
                        and api.guardian_craft_torch and t >= (e.torch_craft_at or 0) then
                        e.torch_craft_at = t + 2.0
                        local pre_tc = api.guardian_item_count and api.guardian_item_count("torch") or 0
                        if api.guardian_craft_torch(2) then
                            e.torch_crafting_until = t + 0.85
                            e.torch_craft_pre_cnt = pre_tc
                            return
                        end
                    elseif dist <= drop_r + 1.5 then
                        local rx, rz = guardian_retreat(px, pz, gx, gz, tentacles, pillars, 9.5, phase2, nil, nil, ax, az, e, t, other_threats)
                        if rx then move(e, rx, rz, true, true) end
                    end
                    return
                elseif dist > drop_r then
                    -- Approach stunned AG's melee ring FIRST (either we can toss torch on arrival OR AG is in flower_cave light!)
                    local mx, mz = stun_melee_ring_pt(own_range - 0.25)
                    local sx, sz = guardian_steer_around_pillar(px, pz, mx, mz, pillars, tentacles, ax, az)
                    move(e, sx, sz, true, true)
                    return
                else
                    -- Inside melee reach of stunned AG in darkness while holding torch with >=2 torches (or no dropped lantern + grass/twigs):
                    if can_toss_torch and not any_close_shadow and api.guardian_toss_torch and t >= (e.toss_retry or 0) then
                        if api.guardian_toss_torch() then
                            e.toss_retry = t + 1.5
                            e.toss_pending_until = t + 0.70
                            e.toss_x, e.toss_z = px, pz
                            return
                        else
                            e.toss_retry = t + 0.25
                        end
                    end
                    -- Still holding torch outside stationary light (toss on cooldown or shadow nearby): don't swap to hambat into darkness!
                    return
                end
            end
            local weapon, equipped = api.weapon(false, "minotaur")
            if weapon and (not equipped or (hands and (hands.prefab == "torch" or hands.prefab == "lantern"))) then
                if t >= (e.weapon_retry or 0) then
                    e.weapon_retry = t + 0.25
                    dispatch(e, api.equip_weapon, weapon)
                end
                -- NEVER waste swings hitting AG with a 10-dmg lantern or torch! Wait 1 tick for Ham Bat to equip.
                return
            end
            attack_reach = player.replica.combat:GetAttackRangeWithWeapon() + mob:GetPhysicsRadius(0)
            own_range = math.max(1.5, attack_reach - 0.05)
            local approaching = dist > own_range
            if approaching then
                -- In Phase 2 with active tentacles: NEVER stall in move() when already at/within server melee reach (4.20u)!
                -- Only search the safe melee ring when > attack_reach + 0.05 AND the direct approach actually hits a tentacle!
                if #tentacles > 0 and dist > attack_reach + 0.05 then
                    local direct_ux, direct_uz = (px - gx) / math.max(0.1, dist), (pz - gz) / math.max(0.1, dist)
                    local direct_mx, direct_mz = gx + direct_ux * (attack_reach - 0.25), gz + direct_uz * (attack_reach - 0.25)
                    local direct_clear = not guardian_tentacle_blocks(px, pz, direct_mx, direct_mz, tentacles)
                        and not guardian_tentacle_danger(direct_mx, direct_mz, tentacles)
                    if not direct_clear then
                        local best_x, best_z, best_d = nil, nil, math.huge
                        for _, pass_ag in ipairs({true, false}) do
                            for _, r_off in ipairs({0.20, 0.40}) do
                                for i = 0, 23 do
                                    local ang = i * (math.pi / 12)
                                    local cx, cz = gx + math.cos(ang) * (attack_reach - r_off), gz + math.sin(ang) * (attack_reach - r_off)
                                    if guardian_safe_pt(cx, cz, tentacles, pillars, nil, nil, nil, ax, az, ax and 21.5 or nil)
                                        and not guardian_tentacle_danger(cx, cz, tentacles)
                                        and (not pass_ag or guardian_segment_clears(px, pz, cx, cz, gx, gz, 2.0)) then
                                        local dp = distance(px, pz, cx, cz)
                                        if dp < best_d then best_x, best_z, best_d = cx, cz, dp end
                                    end
                                end
                                if best_x then break end
                            end
                            if best_x then break end
                        end
                        if best_x and best_d >= 0.45 then
                            local sx, sz = guardian_steer_around_pillar(px, pz, best_x, best_z, pillars, tentacles, ax, az)
                            move(e, sx, sz, true, true)
                            return
                        elseif not best_x then
                            local rx, rz = guardian_retreat(px, pz, gx, gz, tentacles, pillars, 8.5, phase2, nil, nil, ax, az, e, t, other_threats)
                            if rx then move(e, rx, rz, true, true) end
                            return
                        end
                    end
                end
                -- Pick the closest pillar-clear point on stunned Guardian's 3.85u melee ring so Wilson arcs directly into solid hit range!
                local mx, mz = stun_melee_ring_pt(own_range - 0.30)
                local sx, sz = guardian_steer_around_pillar(px, pz, mx, mz, pillars, tentacles, ax, az)
                if distance(sx, sz, mx, mz) > 0.5 then
                    move(e, sx, sz, true, true)
                    return
                elseif dist > own_range + 0.65 then
                    move(e, mx, mz, true, true)
                    return
                end
            end
            -- Native DST server-side attack chaining (`PlayerController:OnRemoteAttackButton` -> `chainattack_cb`!):
            -- Sending RPC.AttackButton ONCE while `attack` tag is active arms `chainattack_cb` on the server so the next swing
            -- fires on exact Frame 13 (0.433s = 2.31 swings/s) with ZERO client roundtrip delay or walk-cancel penalty!
            local in_atk = player:HasTag("attack")
            local can_send = approaching and (t >= (e.next_attack or 0))
                or (not approaching and not in_atk and t >= (e.next_attack or 0) and not player.replica.combat:InCooldown())
                or (not approaching and in_atk and t >= (e.chain_arm_at or 0))
            if can_send then
                if dispatch(e, api.attack_held, mob, approaching) then
                    e.attempts = (e.attempts or 0) + 1
                    if e.phase2_seen then e.p2_swings = (e.p2_swings or 0) + 1 end
                    if in_atk and not approaching then
                        e.chain_arm_at = t + 0.36
                    else
                        e.next_attack = t + (approaching and 0.30 or 0.25)
                        e.chain_arm_at = t + 0.14
                    end
                end
            end
            return
        end
        e.stun_ring_x, e.stun_ring_z = nil, nil
        -- Priority 3: LEAP ATTACK (Phase 2) — sidestep right after 1.00s target lock to force 3.6s self-stun!
        if anim_name == "jump_atk_pre" then
            if not e.leap_pre_at then
                e.leap_pre_at = t
                e.leap_dodge_x, e.leap_dodge_z, e.leap_dodge_sent_at = nil, nil, nil
            end
            local elapsed = e.leap_pre_fresh and (t - e.leap_pre_at) or math.max(t - e.leap_pre_at, (anim_frame or 0) / 30)
            -- SGminotaur.lua: leap_attack_pre locks targetpos at EXACTLY t=1.00s, leaps at 1.50s, GroundPounds at 1.97s (+2u overshoot, 4.0u radius).
            -- Hold until t=1.02s (RIGHT AFTER lock!), then sprint 6.0u strictly perpendicular -> 100% miss + 3.6s land_stun!
            if elapsed < 1.02 then
                phase(e, "bait_leap", "hold medium range until 1.00s leap target lock")
                local near_leap_shadow = false
                for _, sh in ipairs(other_threats) do
                    if distance(px, pz, sh.x, sh.z) <= 8.5 then near_leap_shadow = true; break end
                end
                if near_leap_shadow then
                    -- NEVER freeze with api.stop() during 0..1.00s jump_atk_pre when shadows are closing (causes -10x2 Terrorbeak/Nightmarebeak burst!)
                    if e.dodge_kind ~= "leap_kite" or not guardian_continue_dodge(e, px, pz, t) then
                        local tx, tz = guardian_retreat(px, pz, gx, gz, tentacles, pillars, math.max(9.5, math.min(12.5, dist)), false, nil, nil, ax, az, e, t, other_threats)
                        if tx then guardian_commit_move(e, px, pz, tx, tz, t, 0.35, true, pillars, tentacles, ax, az, "leap_kite") end
                    end
                elseif dist < 6.2 then
                    -- Never use guardian_radial inside 6.2u (can pick a point on the opposite side of AG and walk straight into AG's chest!)
                    local tx, tz = guardian_retreat(px, pz, gx, gz, tentacles, pillars, 8.5, false, nil, nil, ax, az, e, t, other_threats)
                    if tx then move(e, tx, tz, true, true) end
                elseif dist > 11.5 then
                    local tx, tz = guardian_radial(gx, gz, 8.5, gx, gz, tentacles, pillars, 8.5, true, anchor_x, anchor_z, ax, az)
                    if tx then move(e, tx, tz, false) end
                elseif player:HasTag("moving") then
                    api.stop()
                end
            else
                phase(e, "dodge_leap", "sprint perpendicular after 1.00s lock to trigger 3.6s land_stun")
                local fresh_dodge = false
                -- Compute the leap escape ONCE right after 1.00s lock — NEVER re-roll a 2nd dodge on arrival (which boomerangs 180 deg back into AG's landing!)
                if not e.leap_dodge_x then
                    local dx, dz = px - gx, pz - gz
                    local len = math.max(0.1, math.sqrt(dx * dx + dz * dz))
                    local ux, uz = dx / len, dz / len
                    -- Perpendicular + diagonal-under-arc (NEVER +ux when dist>=7.2 — AG leaps +2.0u PAST lock pos so +ux walks straight into landing!)
                    -- Keep compact 6.0-8.2u candidates so pillars/walls never reject all candidates; strongly prefer open interior over arena cliff walls!
                    local cands, cands_fallback
                    if dist < 7.2 then
                        cands = {
                            {px - uz * 6.8 + ux * 3.0, pz + ux * 6.8 + uz * 3.0},
                            {px + uz * 6.8 + ux * 3.0, pz - ux * 6.8 + uz * 3.0},
                            {px - uz * 7.5, pz + ux * 7.5},
                            {px + uz * 7.5, pz - ux * 7.5},
                            {px - uz * 5.0 + ux * 5.0, pz + ux * 5.0 + uz * 5.0},
                            {px + uz * 5.0 + ux * 5.0, pz - ux * 5.0 + uz * 5.0},
                            {px + ux * 7.0, pz + uz * 7.0},
                        }
                        local under_arc = {
                            {px - uz * 6.8 - ux * 3.0, pz + ux * 6.8 - uz * 3.0},
                            {px + uz * 6.8 - ux * 3.0, pz - ux * 6.8 - uz * 3.0},
                            {px - uz * 5.2 - ux * 4.5, pz + ux * 5.2 - uz * 4.5},
                            {px + uz * 5.2 - ux * 4.5, pz - ux * 5.2 - uz * 4.5},
                        }
                        cands_fallback = under_arc
                    else
                        cands = {
                            {px - uz * 7.5 - ux * 3.2, pz + ux * 7.5 - uz * 3.2},
                            {px + uz * 7.5 - ux * 3.2, pz - ux * 7.5 - uz * 3.2},
                            {px - uz * 6.8 - ux * 3.0, pz + ux * 6.8 - uz * 3.0},
                            {px + uz * 6.8 - ux * 3.0, pz - ux * 6.8 - uz * 3.0},
                            {px - uz * 7.5, pz + ux * 7.5},
                            {px + uz * 7.5, pz - ux * 7.5},
                            {px - uz * 5.2 - ux * 4.5, pz + ux * 5.2 - uz * 4.5},
                            {px + uz * 5.2 - ux * 4.5, pz - ux * 5.2 - uz * 4.5},
                            {px - uz * 6.0, pz + ux * 6.0},
                            {px + uz * 6.0, pz - ux * 6.0},
                        }
                    end
                    local lx_gp, lz_gp = px + ux * 2.0, pz + uz * 2.0
                    local bx, bz, bscore = nil, nil, -math.huge
                    -- Pass 1: dodge clear of BOTH leap GroundPound AND tentacles; Pass 2: ignore tentacles (dodging 100-dmg leap > 5.2u blood drop!)
                    -- For close-range (<7.2u) leaps: only fall back to under-arc (-ux) interior escape if every away/perp candidate is blocked OR forced onto a cliff wall (>13.8u)!
                    local cand_sets = cands_fallback and {cands, cands_fallback} or {cands}
                    for set_idx, cset in ipairs(cand_sets) do
                        local prev_corner = bx and ax and (math.abs(bx - ax) > 13.8 or math.abs(bz - az) > 13.8)
                        if set_idx == 2 and bx and not prev_corner then break end
                        for _, check_tent in ipairs({true, false}) do
                            for _, c in ipairs(cset) do
                                local ok_pt = check_tent
                                    and (guardian_safe_pt(c[1], c[2], tentacles, pillars, nil, nil, nil, ax, az, ax and 19.5 or nil)
                                        and not guardian_tentacle_blocks(px, pz, c[1], c[2], tentacles))
                                    or (guardian_passable(c[1], c[2], true) and guardian_pillar_clear(c[1], c[2], pillars, 2.95, 1.65)
                                        and (not ax or (math.abs(c[1] - ax) <= 15.6 and math.abs(c[2] - az) <= 15.6)))
                                local in_interior = (not ax) or (math.abs(c[1] - ax) <= 13.8 and math.abs(c[2] - az) <= 13.8)
                                if ok_pt and (set_idx == 1 or in_interior) and not guardian_pillar_blocks(px, pz, c[1], c[2], pillars, 1.75)
                                    and guardian_segment_clears(px, pz, c[1], c[2], gx, gz, math.min(2.3, math.max(1.5, dist - 0.1))) then
                                    -- Strongly prefer sprinting into the open arena interior over pinning against a cliff wall or corner!
                                    local ex = ax and math.abs(c[1] - ax) > 12.6
                                    local ez = ax and math.abs(c[2] - az) > 12.6
                                    local cpen = (ex and ez) and -44 or ((ex or ez) and -22 or 0)
                                    local tent_pen = (not check_tent and (guardian_tentacle_blocks(px, pz, c[1], c[2], tentacles) or guardian_tentacle_danger(c[1], c[2], tentacles))) and -90 or 0
                                    local sh_pen = 0
                                    for _, sh in ipairs(other_threats) do
                                        if not guardian_segment_clears(px, pz, c[1], c[2], sh.x, sh.z, 3.2) then sh_pen = sh_pen - 28 end
                                        if distance(c[1], c[2], sh.x, sh.z) < 3.5 then sh_pen = sh_pen - 12 end
                                    end
                                    local gp_sep = distance(c[1], c[2], lx_gp, lz_gp)
                                    local sc = gp_sep * 2.2 - distance(c[1], c[2], anchor_x, anchor_z) * 0.25 + math.min(10, guardian_min_dist(c[1], c[2], tentacles)) + cpen + tent_pen + sh_pen
                                    if sc > bscore then bx, bz, bscore = c[1], c[2], sc end
                                end
                            end
                            if bx and (set_idx == 2 or not (ax and (math.abs(bx - ax) > 13.8 or math.abs(bz - az) > 13.8))) then break end
                        end
                    end
                    if not bx then bx, bz = guardian_radial(px, pz, 7.5, lx_gp, lz_gp, {}, pillars, 8.5, false, anchor_x, anchor_z, ax, az) end
                    if bx then bx, bz = guardian_steer_around_pillar(px, pz, bx, bz, pillars, tentacles, ax, az, true) end
                    e.leap_dodge_x, e.leap_dodge_z = bx, bz
                    e.leap_prog_x, e.leap_prog_z, e.leap_prog_at = px, pz, t
                    fresh_dodge = true
                end
                if e.leap_dodge_x and distance(px, pz, e.leap_dodge_x, e.leap_dodge_z) > 0.8 then
                    -- Detect genuine solid-obstacle wedge during dodge_leap (>=0.45s & <0.25u while mv=true — NEVER false-trigger on 180-250ms live RTT like Attempt 194!)
                    local leap_stuck = false
                    if not fresh_dodge and player:HasTag("moving") and e.leap_prog_at and (t - e.leap_prog_at) >= 0.45 then
                        if distance(px, pz, e.leap_prog_x, e.leap_prog_z) < 0.25 then
                            local bdx, bdz = e.leap_dodge_x - px, e.leap_dodge_z - pz
                            local bl = math.max(0.1, math.sqrt(bdx * bdx + bdz * bdz))
                            local bux, buz = bdx / bl, bdz / bl
                            local rbx, rbz, rbsc = nil, nil, -math.huge
                            for _, sgn in ipairs({1, -1}) do
                                for _, step in ipairs({6.5, 5.0}) do
                                    local rx = px + (-buz) * sgn * step + bux * 1.2
                                    local rz = pz + bux * sgn * step + buz * 1.2
                                    if guardian_passable(rx, rz, true) and guardian_pillar_clear(rx, rz, pillars, 2.85, 1.65)
                                        and not guardian_pillar_blocks(px, pz, rx, rz, pillars, 1.65)
                                        and (not ax or (math.abs(rx - ax) <= 15.5 and math.abs(rz - az) <= 15.5)) then
                                        local sc = distance(rx, rz, gx, gz) * 1.2 - (ax and distance(rx, rz, ax, az) * 0.5 or 0)
                                        if sc > rbsc then rbx, rbz, rbsc = rx, rz, sc end
                                    end
                                end
                            end
                            if rbx then
                                e.leap_dodge_x, e.leap_dodge_z = rbx, rbz
                                leap_stuck = true
                            end
                        end
                        e.leap_prog_x, e.leap_prog_z, e.leap_prog_at = px, pz, t
                    end
                    if fresh_dodge or leap_stuck or (t >= (e.leap_dodge_sent_at or 0) + 0.10 and not player:HasTag("moving")) then
                        e.move_retry = 0
                        local sx, sz = guardian_steer_around_pillar(px, pz, e.leap_dodge_x, e.leap_dodge_z, pillars, tentacles, ax, az, true)
                        if move(e, sx, sz, true, true) then
                            e.leap_dodge_sent_at = t
                        end
                    end
                elseif e.leap_dodge_x and player:HasTag("moving") then
                    api.stop()
                end
            end
            return
        end
        e.leap_pre_at = nil
        if anim_name == "jump_atk_loop" then
            phase(e, "dodge_leap_air", "stay clear of leap groundpound")
            if e.leap_dodge_x and distance(px, pz, e.leap_dodge_x, e.leap_dodge_z) > 0.8 then
                local air_stuck = false
                if player:HasTag("moving") and e.leap_prog_at and (t - e.leap_prog_at) >= 0.45 then
                    if distance(px, pz, e.leap_prog_x, e.leap_prog_z) < 0.25 then
                        local bdx, bdz = e.leap_dodge_x - px, e.leap_dodge_z - pz
                        local bl = math.max(0.1, math.sqrt(bdx * bdx + bdz * bdz))
                        local bux, buz = bdx / bl, bdz / bl
                        local rbx, rbz, rbsc = nil, nil, -math.huge
                        for _, sgn in ipairs({1, -1}) do
                            for _, step in ipairs({6.0, 4.5}) do
                                local rx = px + (-buz) * sgn * step + bux * 1.0
                                local rz = pz + bux * sgn * step + buz * 1.0
                                if guardian_passable(rx, rz, true) and guardian_pillar_clear(rx, rz, pillars, 2.85, 1.65)
                                    and not guardian_pillar_blocks(px, pz, rx, rz, pillars, 1.65)
                                    and (not ax or (math.abs(rx - ax) <= 15.5 and math.abs(rz - az) <= 15.5)) then
                                    local sc = distance(rx, rz, gx, gz) * 1.2 - (ax and distance(rx, rz, ax, az) * 0.5 or 0)
                                    if sc > rbsc then rbx, rbz, rbsc = rx, rz, sc end
                                end
                            end
                        end
                        if rbx then e.leap_dodge_x, e.leap_dodge_z = rbx, rbz; air_stuck = true end
                    end
                    e.leap_prog_x, e.leap_prog_z, e.leap_prog_at = px, pz, t
                end
                if air_stuck or (t >= (e.leap_dodge_sent_at or 0) + 0.10 and not player:HasTag("moving")) then
                    e.move_retry = 0
                    local sx, sz = guardian_steer_around_pillar(px, pz, e.leap_dodge_x, e.leap_dodge_z, pillars, tentacles, ax, az, true)
                    if move(e, sx, sz, true, true) then e.leap_dodge_sent_at = t end
                end
            elseif not e.leap_dodge_x then
                e.leap_dodge_x, e.leap_dodge_z = guardian_radial(px, pz, 7.0, gx, gz, tentacles, pillars, 8.5, false, anchor_x, anchor_z, ax, az)
                if e.leap_dodge_x then
                    e.leap_prog_x, e.leap_prog_z, e.leap_prog_at = px, pz, t
                    e.move_retry = 0
                    local sx, sz = guardian_steer_around_pillar(px, pz, e.leap_dodge_x, e.leap_dodge_z, pillars, tentacles, ax, az, true)
                    if move(e, sx, sz, true, true) then e.leap_dodge_sent_at = t end
                end
            end
            return
        end
        e.leap_dodge_x, e.leap_dodge_z, e.leap_dodge_sent_at, e.leap_prog_at = nil, nil, nil, nil
        -- Priority 4: CHARGE WINDUP & CHARGE — hide behind a READY long-runway (>=6.5u) pillar for full stun;
        -- otherwise commit a clean 1.5s perpendicular sprint (9u!) so Guardian whiffs past and resets runway!
        e.pillar_cd = e.pillar_cd or {}
        if anim_name == "atk_pre" or anim_name == "paw_loop" then
            phase(e, "bait_pillar_charge", "position behind pillar during charge windup")
            if not e.paw_at then e.paw_at = t end
            local paw_left = math.max(0.0, 1.45 - (t - e.paw_at))
            local best_hx, best_hz, best_score, best_p_guid = nil, nil, -math.huge, nil
            for _, p in ipairs(pillars) do
                if p.barrier and p.d_guardian >= 3.5 then
                    local time_to_pillar = paw_left + (p.d_guardian / 17.0)
                    -- minotaur.lua: pillar_ruins has 20s recentlycharged, BUT STILL 100% PHYSICALLY STOPS AG'S CHARGE WITH ZERO DAMAGE!
                    -- NEVER abandon a column we are ALREADY behind, hugging, or standing directly in front of (Attempt 191 245.4s: 4.5u in front of NW column -> wrap behind it instead of dodging sideways into AG!)
                    local already_p = guardian_pillar_blocks(gx, gz, px, pz, pillars) == p
                    local hugging_p = p.d_player <= 4.6 and p.d_guardian >= 3.8
                    -- Wrap around a column directly behind Wilson when caught at the start of paw_loop (paw_left >= 1.15s);
                    -- once committed (prev_dive_p), NEVER drop commitment as dist grows past p.d_guardian while rounding the pillar shoulder!
                    local prev_dive_p = (e.dive_pillar_guid == p.entity.GUID)
                    local in_front_col = p.d_player <= 4.8 and p.d_guardian > dist + 1.5 and paw_left >= 1.15
                    local wrap_p = in_front_col or (prev_dive_p and p.d_player <= 5.5 and paw_left >= 0.20)
                    local ready_at_impact = (t + time_to_pillar) >= (e.pillar_cd[p.entity.GUID] or 0)
                    local hx, hz = nil, nil
                    if ready_at_impact or already_p or hugging_p or wrap_p then hx, hz = guardian_pillar_hide(p, gx, gz, tentacles, pillars, ax, az) end
                    local d_hide = hx and distance(px, pz, hx, hz) or 999
                    local committed_p = prev_dive_p and d_hide <= (wrap_p and 8.2 or 4.6)
                    -- AG locks its charge heading at t=launch (paw_left=0), NOT at impact! Wilson MUST reach cover BEFORE launch!
                    local dive_lag = (player:HasTag("moving") or committed_p or hugging_p or wrap_p) and 0.16 or 0.28
                    local dive_cap = p.permanent and (dist < 10.5 and 5.0 or 6.6) or (dist < 10.5 and 5.6 or 7.2)
                    local detour = (hx and guardian_pillar_blocks(px, pz, hx, hz, pillars, 1.75)) and (wrap_p and 0.6 or (p.permanent and 2.2 or 1.1)) or 0.0
                    local max_dive = already_p and 12.5
                        or (wrap_p and math.min(8.6, paw_left * 5.8 + (prev_dive_p and 1.15 or 0.45))
                        or (hugging_p and math.max(6.4, dive_cap)
                        or math.min(dive_cap, math.max(0, (paw_left - dive_lag) * 5.6) + (committed_p and 0.30 or 0.25))))
                    local tent_blocks_dive = hx and (not already_p) and guardian_tentacle_blocks(px, pz, hx, hz, tentacles) ~= nil
                    local sh_atk_blocks_dive = false
                    if hx and not already_p then
                        for _, sh in ipairs(other_threats) do
                            if sh.attacking and not guardian_segment_clears(px, pz, hx, hz, sh.x, sh.z, 3.6) then
                                sh_atk_blocks_dive = true; break
                            end
                        end
                    end
                    local ag_dive_clr = p.permanent and 4.8 or math.min(4.4, math.max(3.4, dist - 0.5))
                    if hx and not tent_blocks_dive and not sh_atk_blocks_dive and (d_hide + detour) <= max_dive and (already_p or guardian_segment_clears(px, pz, hx, hz, gx, gz, ag_dive_clr)) then
                        local ready = t >= (e.pillar_cd[p.entity.GUID] or 0)
                        -- SGminotaur stun_dur = clamp(charge_sec * 6.0, 1.5, 6.0); STRONGLY prefer ready stun columns, while STILL holding cover on cd columns we're already behind!
                        local runway = math.min(28, p.d_guardian * 1.5)
                        local fallen_b = (not p.permanent) and 24 or 0
                        local light_b = pt_ambient_lit(hx, hz) and 10 or 0
                        local corner_pen = (ax and (math.abs(hx - ax) > 13.5 or math.abs(hz - az) > 13.5)) and -10 or 0
                        local sh_pen = 0
                        for _, sh in ipairs(other_threats) do
                            if not guardian_segment_clears(px, pz, hx, hz, sh.x, sh.z, 3.0) then sh_pen = sh_pen - 6 end
                        end
                        local tent_pen = guardian_tentacle_blocks(px, pz, hx, hz, tentacles) and -24 or 0
                        local commit_b = (committed_p or already_p or hugging_p or in_front_col) and 18 or 0
                        local cd_b = ready_at_impact and (ready and 55 or 35) or -15
                        local sc = cd_b + runway + fallen_b + light_b + corner_pen + sh_pen + tent_pen + commit_b - d_hide * 1.1
                        if sc > best_score then best_hx, best_hz, best_score, best_p_guid = hx, hz, sc, p.entity.GUID end
                    end
                end
            end
            if best_hx then
                e.dive_pillar_guid = best_p_guid
                e.dodge_tx, e.dodge_tz, e.dodge_until, e.dodge_kind = nil, nil, nil, nil
                if distance(px, pz, best_hx, best_hz) > 0.8 then
                    local sx, sz = guardian_steer_around_pillar(px, pz, best_hx, best_hz, pillars, tentacles, ax, az)
                    move(e, sx, sz, true, true)
                elseif player:HasTag("moving") then api.stop() end
            else
                e.dive_pillar_guid = nil
                -- Stage 1 (paw_elapsed < 1.30s): maximize launch distance away from AG without telegraphing our sideways turn to AG's canrotate!
                -- Stage 2 (paw_elapsed >= 1.30s — 0.16..0.20s before launch): snap sharply onto theta*=69.3 deg right as ram_angle locks!
                local paw_elapsed = t - e.paw_at
                local near_paw_shadow = false
                for _, sh in ipairs(other_threats) do
                    local thr = (sh.is_beak or sh.is_ruins) and 13.0 or 10.0
                    if distance(px, pz, sh.x, sh.z) <= thr then near_paw_shadow = true; break end
                end
                local near_wall_open = ax and (math.abs(px - ax) > 11.5 or math.abs(pz - az) > 11.5)
                if paw_elapsed < 1.30 and dist >= 18.0 and not near_wall_open then
                    if near_paw_shadow then
                        -- NEVER stand still with api.stop() when a 7 u/s Terrorbeak is closing! Kite shadows smoothly at dist >= 15.0u until 1.30s launch snap!
                        if e.dodge_kind ~= "charge_hold" or not guardian_continue_dodge(e, px, pz, t) then
                            local bx, bz = guardian_retreat(px, pz, gx, gz, tentacles, pillars, math.max(18.0, dist), false, nil, nil, ax, az, e, t, other_threats)
                            if bx then guardian_commit_move(e, px, pz, bx, bz, t, 0.40, true, pillars, tentacles, ax, az, "charge_hold") end
                        end
                    elseif player:HasTag("moving") then
                        e.dodge_tx, e.dodge_tz, e.dodge_until, e.dodge_kind = nil, nil, nil, nil
                        api.stop()
                    end
                else
                    local want_kind = (paw_elapsed < 1.30) and "charge_open" or "charge_perp"
                    if e.dodge_kind ~= want_kind or not guardian_continue_dodge(e, px, pz, t) then
                        local bx, bz, sign = guardian_perp_dodge(px, pz, gx, gz, tentacles, pillars, nil, nil, ax, az, 15.0, e.orbit_sign or 1, other_threats, want_kind == "charge_open")
                        e.orbit_sign = sign
                        if not bx then bx, bz = guardian_retreat(px, pz, gx, gz, tentacles, pillars, 15.5, false, nil, nil, ax, az, e, t, other_threats) end
                        guardian_commit_move(e, px, pz, bx, bz, t, want_kind == "charge_open" and 1.25 or 2.4, true, pillars, tentacles, ax, az, want_kind, gx, gz)
                    end
                end
            end
            return
        end
        e.paw_at = nil
        e.dive_pillar_guid = nil
        if anim_name == "atk" then
            -- AG locks his charge ray permanently at launch! NEVER abort an active sidestep_charge to hold_behind_pillar mid-charge,
            -- AND ALWAYS hold behind ANY physical barrier pillar blocking an active charge — EXCEPT release immediately if AG's actual locked charge
            -- trajectory already missed or passed the pillar (prevents freezing motionless in a corner with shadows; Attempt 199 +284s death!).
            local blocker = (not e.atk_sidestepping) and guardian_pillar_blocks(gx, gz, px, pz, pillars) or nil
            if blocker and e.atk_start_gx then
                local cdx, cdz = gx - e.atk_start_gx, gz - e.atk_start_gz
                local clen = math.sqrt(cdx * cdx + cdz * cdz)
                if clen >= 3.0 then
                    local cvx, cvz = cdx / clen, cdz / clen
                    local along = (blocker.x - gx) * cvx + (blocker.z - gz) * cvz
                    local perp = math.abs((blocker.x - gx) * (-cvz) + (blocker.z - gz) * cvx)
                    if along < -1.0 or perp > (blocker.permanent and 3.85 or 3.25) then
                        blocker = nil
                        e.hold_pillar_until = nil
                    end
                end
            end
            if blocker and blocker.barrier then
                e.dodge_tx, e.dodge_tz, e.dodge_until, e.dodge_kind = nil, nil, nil, nil
                e.hold_pillar_until = t + 0.35
                phase(e, "hold_behind_pillar", "pillar physically blocks active charge")
                local hx, hz = guardian_pillar_hide(blocker, gx, gz, tentacles, pillars, ax, az)
                if hx and distance(px, pz, hx, hz) > 0.5 then move(e, hx, hz, true, true)
                elseif player:HasTag("moving") then api.stop() end
            elseif not e.atk_sidestepping and e.hold_pillar_until and t < e.hold_pillar_until and dist >= 5.0 then
                -- Brief hysteresis so Wilson doesn't step out from behind a pillar mid-charge
                if player:HasTag("moving") then api.stop() end
            else
                e.atk_sidestepping = true
                phase(e, "sidestep_charge", "committed perpendicular sidestep of unblocked charge")
                -- NEVER ride a stale "shadow" or "charge_open" dodge into an active 17 u/s charge, AND NEVER keep running into AG's nose
                -- if AG has already charged past/near our dodge destination (Attempt 189 403.9s -20 HP bite at dist=3.9u)!
                local dodge_runs_into_ag = false
                if e.dodge_tx and dist < 7.0 then
                    local dd = distance(px, pz, e.dodge_tx, e.dodge_tz)
                    if dd > 0.3 then
                        local dot_ag = ((e.dodge_tx - px) * (gx - px) + (e.dodge_tz - pz) * (gz - pz)) / (dd * math.max(0.1, dist))
                        if dot_ag > 0.45 or distance(e.dodge_tx, e.dodge_tz, gx, gz) < math.min(5.2, dist - 0.3) then
                            dodge_runs_into_ag = true
                        end
                    end
                end
                if e.dodge_kind ~= "charge_perp" or dodge_runs_into_ag then
                    e.dodge_tx, e.dodge_tz, e.dodge_until, e.dodge_kind = nil, nil, nil, nil
                end
                if not guardian_continue_dodge(e, px, pz, t) then
                    -- Lock perpendicular escape side for the entire active charge so hitting a cliff edge NEVER reverses 180 deg back across AG's charge line (Attempt 190 346.8s -20 HP gore)!
                    local bx, bz, sign = guardian_perp_dodge(px, pz, gx, gz, tentacles, pillars, nil, nil, ax, az, 11.0, e.atk_dodge_side or e.orbit_sign or 1, other_threats, false, e.atk_dodge_side)
                    if bx then
                        e.atk_dodge_side = e.atk_dodge_side or sign
                        e.orbit_sign = sign
                        guardian_commit_move(e, px, pz, bx, bz, t, 0.95, true, pillars, tentacles, ax, az, "charge_perp", gx, gz)
                    elseif e.atk_dodge_side then
                        -- Already on our committed side near the cliff edge: run straight away/parallel along the cliff OR hold safely clear — NEVER reverse back into AG!
                        local dx_a, dz_a = px - gx, pz - gz
                        local dl_a = math.max(0.1, math.sqrt(dx_a * dx_a + dz_a * dz_a))
                        local ux_a, uz_a = dx_a / dl_a, dz_a / dl_a
                        local sx_c, sz_c = px + ux_a * 4.5, pz + uz_a * 4.5
                        if guardian_passable(sx_c, sz_c, true) and guardian_pillar_clear(sx_c, sz_c, pillars, 2.95, 1.65) then
                            guardian_commit_move(e, px, pz, sx_c, sz_c, t, 0.60, true, pillars, tentacles, ax, az, "charge_perp", gx, gz)
                        elseif player:HasTag("moving") then
                            api.stop()
                        end
                    else
                        bx, bz = guardian_retreat(px, pz, gx, gz, tentacles, pillars, 11.0, false, nil, nil, ax, az, e, t, other_threats)
                        guardian_commit_move(e, px, pz, bx, bz, t, 0.95, true, pillars, tentacles, ax, az, "charge_perp", gx, gz)
                    end
                end
            end
            return
        end
        e.atk_dodge_side = nil
        -- Carry lit lantern ONLY when outside permanent flower_cave / glow / ground light; when safely lit, keep Ham Bat in hand!
        if not stunned and not ambient_lit and (not hands or hands.prefab ~= "lantern") and api.guardian_equip_lantern and t >= (e.weapon_retry or 0) then
            if api.guardian_equip_lantern() then
                e.weapon_retry = t + 0.4
            end
        elseif not stunned and ambient_lit and hands and hands.prefab == "lantern" and t >= (e.weapon_retry or 0) then
            local weapon = api.weapon(false, "minotaur")
            if weapon then
                e.weapon_retry = t + 0.4
                dispatch(e, api.equip_weapon, weapon)
            end
        end
        -- Priority 5: Bite / Gore / Stun Recovery / Too Close — NEVER cancel an active retreat at dist=6.8!
        -- Hold retreat until dist >= 9.5 (or behind a READY pillar) so Guardian ALWAYS gets a long charge runway!
        local already_blocked = guardian_pillar_blocks(gx, gz, px, pz, pillars) ~= nil
        local retreat_stop = phase2 and 8.5 or 10.0
        local retreat_start = phase2 and 6.4 or 7.2
        local active_bite = (anim_name == "bite" and (anim_frame or 0) < 16) or anim_name == "gore"
        local retreating = e.dodge_tx and t < (e.dodge_until or 0) and dist < retreat_stop and not already_blocked
        if retreating or (active_bite and dist < 6.8)
            or anim_name == "stun_pst" or anim_name == "jump_atk_pst"
            or dist < 5.4 or (dist < retreat_start and not already_blocked) then
            phase(e, "evade_melee", "escape Guardian melee range")
            -- On an active bite/gore inside 6.5u, IMMEDIATELY break any stale/wall-hugging dodge and sprint straight out of 5.5u bite reach!
            if active_bite and dist < 6.5 and (e.dodge_kind ~= "bite_escape" or (e.dodge_tx and distance(e.dodge_tx, e.dodge_tz, gx, gz) < 7.5)) then
                e.dodge_tx, e.dodge_tz, e.dodge_until, e.dodge_kind = nil, nil, nil, nil
            end
            if dist < retreat_stop and not guardian_continue_dodge(e, px, pz, t) then
                local tx, tz = nil, nil
                if dist >= 5.6 and not (active_bite and dist < 6.5) and not (dist < 5.5 and #other_threats > 0) then
                    local best_sc = -math.huge
                    for _, p in ipairs(pillars) do
                        local ready = t >= (e.pillar_cd[p.entity.GUID] or 0)
                        if p.barrier and ready and p.d_guardian >= (p.permanent and 7.5 or 3.8) then
                            local hx, hz = guardian_pillar_hide(p, gx, gz, tentacles, pillars, ax, az)
                            local min_hx_ag = p.permanent and math.max(7.5, dist + 0.5) or math.max(6.8, dist + 0.5)
                            if hx and not guardian_tentacle_blocks(px, pz, hx, hz, tentacles)
                                and guardian_segment_clears(px, pz, hx, hz, gx, gz, 5.2)
                                and distance(hx, hz, gx, gz) >= min_hx_ag then
                                local sh_pen = 0
                                for _, sh in ipairs(other_threats) do
                                    if not guardian_segment_clears(px, pz, hx, hz, sh.x, sh.z, 3.0) then sh_pen = sh_pen - 15 end
                                end
                                local tent_pen = guardian_tentacle_blocks(px, pz, hx, hz, tentacles) and -24 or 0
                                local fallen_b = (not p.permanent) and 22 or 0
                                local sc = math.min(22, p.d_guardian * 1.15) + fallen_b - distance(px, pz, hx, hz) * 0.85 + sh_pen + tent_pen
                                if sc > best_sc then tx, tz, best_sc = hx, hz, sc end
                            end
                        end
                    end
                end
                if not tx then tx, tz = guardian_retreat(px, pz, gx, gz, tentacles, pillars, 10.5, phase2, e.lantern_x, e.lantern_z, ax, az, e, t, other_threats) end
                guardian_commit_move(e, px, pz, tx, tz, t, active_bite and 0.65 or 0.95, true, pillars, tentacles, ax, az, active_bite and "bite_escape" or "melee")
            end
            return
        end
        e.dodge_tx, e.dodge_tz, e.dodge_until = nil, nil, nil
        -- Priority 6: Neutral positioning (ALWAYS fight back to recover any safely AG-clear dropped lantern — never leave it behind for shadows!)
        if e.lantern_x and not in_tentacle
            and distance(e.lantern_x, e.lantern_z, gx, gz) >= 5.8
            and not guardian_tentacle_danger(e.lantern_x, e.lantern_z, tentacles)
            and guardian_segment_clears(px, pz, e.lantern_x, e.lantern_z, gx, gz, 5.2) then
            local dl = distance(px, pz, e.lantern_x, e.lantern_z)
            if dl > 2.5 and dl <= 32.0 then
                phase(e, "recover_lantern", "fight back to dropped lantern and retrieve it")
                local sx, sz = guardian_steer_around_pillar(px, pz, e.lantern_x, e.lantern_z, pillars, tentacles, ax, az)
                move(e, sx, sz, not player:HasTag("moving"), true)
                return
            end
        end
        if dist > 23.0 then
            phase(e, "reengage", "close distance back into Guardian arena")
            local sx, sz = guardian_steer_around_pillar(px, pz, gx, gz, pillars, tentacles, ax, az)
            move(e, sx, sz, false)
            return
        end
        -- Priority 5.8: Terrorbeak OR 2+ Nightmare Creatures Clearing Focus!
        -- 1 Crawling Horror alone -> ignore (falls through to position_pillar_bait);
        -- ANY Terrorbeak/Nightmarebeak OR 2+ nightmare creatures of ANY kind -> clear them in lit open interior while maintaining safe >=13.0u distance from AG (or pillar cover)!
        if focus_clear_shadows and dist >= 7.5 then
            local focus_sh, focus_d = nil, math.huge
            for _, sh in ipairs(other_threats) do
                if sh.can_hit and not sh.is_ruins and (sh.is_beak or (near_shadow_total >= 2 and sh.is_crawl)) then
                    local sd = distance(px, pz, sh.x, sh.z) - (sh.is_beak and 3.0 or 0)
                    if sd < focus_d then focus_sh, focus_d = sh, sd end
                end
            end
            if focus_sh then
                local fsd = distance(px, pz, focus_sh.x, focus_sh.z)
                local in_interior = (not ax) or (math.abs(px - ax) <= 11.8 and math.abs(pz - az) <= 11.8)
                -- Just finished dodging an active shadow strike to 4.4..6.0u: hold ready 0.2s for Frame 16 to pass so clear_shadow fires immediately!
                if focus_sh.attacking and fsd >= 4.4 and fsd <= 6.2 and (dist >= 11.5 or behind_pillar) and not in_tentacle then
                    phase(e, "hunt_shadow", "hold at 4.5-6u for shadow swing to whiff before counter-attack")
                    if player:HasTag("moving") then api.stop() end
                    return
                end
                -- Check whether a 2nd shadow is currently too close to safely stand & bait focus_sh
                local second_crowding = false
                for _, osh in ipairs(other_threats) do
                    if osh ~= focus_sh then
                        local oguid = osh.entity.GUID
                        local o_on_cd = (not osh.attacking) and (e.beak_punish_until[oguid] or 0) > (t + 0.45)
                        local od = distance(px, pz, osh.x, osh.z)
                        if osh.attacking or ((osh.is_beak or osh.is_ruins) and not o_on_cd and od <= 6.8) or (not o_on_cd and od <= 3.6) then
                            second_crowding = true; break
                        end
                    end
                end
                -- Safe behind a column (>=7.5u from AG) in the dark: DROP LANTERN behind cover (or eat glowberry if lantern dropped far away)
                -- so Wilson equips Ham Bat and kills the shadows right here from safety instead of dancing in the dark middle of the arena!
                if behind_pillar and dist >= 7.5 and not near_ground_light_now
                    and not any_attacking_shadow and not in_tentacle
                    and (#tentacles == 0 or guardian_min_dist(px, pz, tentacles) >= 6.4) then
                    if not ground_lantern_x and api.guardian_drop_lantern and t >= (e.lantern_drop_retry or 0) then
                        if api.guardian_drop_lantern() then
                            phase(e, "hunt_shadow", "drop lantern behind safe column to fight shadows with Ham Bat")
                            e.lantern_drop_wait = t + 0.35
                            e.lantern_drop_retry = t + 0.8
                            event("guardian_light_dropped", {x = px, z = pz})
                            return
                        end
                    elseif ground_lantern_x and distance(px, pz, ground_lantern_x, ground_lantern_z) > 6.5
                        and (api.guardian_item_count and api.guardian_item_count("wormlight_lesser") or 0) > 0
                        and api.guardian_eat and t >= (e.glow_retry or 0) then
                        local pre_gc = api.guardian_item_count("wormlight_lesser")
                        local ate = api.guardian_eat("wormlight_lesser")
                        if ate == true or ate == "wait" then
                            phase(e, "hunt_shadow", "eat glowberry behind safe column to fight shadows with Ham Bat")
                            e.glow_retry = t + 1.2
                            e.glow_eating_until = t + 1.0
                            e.glow_pre_cnt = pre_gc
                            return
                        end
                    end
                end
                if near_ground_light_now and ((in_interior and dist >= 12.5) or (behind_pillar and dist >= 7.5))
                    and (#tentacles == 0 or guardian_min_dist(px, pz, tentacles) >= 6.4) and not second_crowding then
                    -- Safely behind a lit column OR in a lit interior far from AG: hold cover with Ham Bat ready -> bait -> dodge -> SMACK until DEAD!
                    -- Do NOT leave column cover to chase Crawlers into the middle of the arena — let them walk into our lit safe spot!
                    phase(e, "hunt_shadow", behind_pillar and "hold lit column cover to bait and clear nightmare creatures" or "hold safe lit spot to bait and clear nightmare creatures")
                    local weapon, equipped = api.weapon(false, "minotaur")
                    if weapon and (not equipped or (hands and (hands.prefab == "torch" or hands.prefab == "lantern"))) then
                        if t >= (e.weapon_retry or 0) then
                            e.weapon_retry = t + 0.25
                            dispatch(e, api.equip_weapon, weapon)
                        end
                        return
                    end
                    if player:HasTag("moving") then api.stop() end
                    return
                end
                -- Get to SAFETY FIRST: behind a column (>=8.5u from AG, strongly preferring off-cooldown & lit columns!) OR a genuinely LIT flower_cave (>=13.5u from AG)!
                -- NEVER send Wilson into unlit middle-of-arena circles to dance in the dark!
                local cand_pts = {}
                for _, p in ipairs(pillars) do
                    if p.barrier and p.d_guardian >= 5.5 then
                        local hx, hz = guardian_pillar_hide(p, gx, gz, tentacles, pillars, ax, az)
                        if hx and distance(hx, hz, gx, gz) >= 8.5 then
                            local p_ready = t >= (e.pillar_cd and e.pillar_cd[p.entity.GUID] or 0)
                            cand_pts[#cand_pts + 1] = {hx, hz, true, p_ready}
                        end
                    end
                end
                for _, l in ipairs(arena_lights) do
                    if l and l.x and l.z and l.radius and l.radius >= 2.2 then
                        cand_pts[#cand_pts + 1] = {l.x, l.z, false, false}
                    end
                end
                if e.lantern_x then cand_pts[#cand_pts + 1] = {e.lantern_x, e.lantern_z, false, false} end
                local bx, bz, bsc = nil, nil, -math.huge
                for _, c in ipairs(cand_pts) do
                    local x, z, is_pillar_spot, p_ready = c[1], c[2], c[3], c[4]
                    local dg = distance(x, z, gx, gz)
                    local min_dg = is_pillar_spot and 8.5 or 13.5
                    local box_lim = is_pillar_spot and 16.6 or 12.2
                    if dg >= min_dg and distance(px, pz, x, z) >= 1.5
                        and guardian_safe_pt(x, z, tentacles, pillars, nil, nil, nil, ax, az, ax and box_lim or nil, is_pillar_spot)
                        and not guardian_tentacle_blocks(px, pz, x, z, tentacles)
                        and guardian_segment_clears(px, pz, x, z, gx, gz, 6.2) then
                        local sh_pen = 0
                        for _, sh in ipairs(other_threats) do
                            local sh_d0 = distance(px, pz, sh.x, sh.z)
                            if not guardian_segment_clears(px, pz, x, z, sh.x, sh.z, math.min(2.8, math.max(1.3, sh_d0 - 0.1))) then sh_pen = sh_pen - 45 end
                            if distance(x, z, sh.x, sh.z) < 3.5 then sh_pen = sh_pen - 20 end
                        end
                        local lit_b = pt_ambient_lit(x, z) and 30 or 0
                        local pil_b = is_pillar_spot and (p_ready and 48 or 24) or 0
                        local dist_pen = distance(px, pz, x, z) * 0.75
                        local ag_b = math.min(18, dg) * 1.2
                        local sc = lit_b + pil_b + ag_b - dist_pen + sh_pen
                        if sc > bsc then bx, bz, bsc = x, z, sc end
                    end
                end
                if bx then
                    phase(e, "hunt_shadow", "get behind safe column or lit spot to clear nightmare creatures")
                    local sx, sz = guardian_steer_around_pillar(px, pz, bx, bz, pillars, tentacles, ax, az)
                    move(e, sx, sz, not player:HasTag("moving"), true)
                    return
                end
            end
        end
        do
            -- Unified single-pass column baiting: NEVER hard-exclude nearby fallen columns (>= 3.5u from AG)!
            -- Smoothly prefer longer runways (longer stun up to 6s) AND strongly favor landed fallen columns (zero falling rocks, interior lit, clears arena clutter!),
            -- while keeping safe permanent-pillar clearance (5.2u) so bulky room pillars never cause early corner gores!
            local best_hx, best_hz, best_score = nil, nil, -math.huge
            local ideal_runway = phase2 and 14.0 or 14.5
            local perm_runs = phase2 and {9.5, 6.5} or {9.0, 6.0}
            -- minotaur.lua: chargecount < 0.30s bounces with zero-stun light_stun ("hit")! Reject nose-to-column (<5.2u) on Pass 1 so AG gets a real stun runway!
            for pass_i, perm_min in ipairs(perm_runs) do
                for _, p in ipairs(pillars) do
                    local ready = t >= (e.pillar_cd[p.entity.GUID] or 0)
                    local min_d = p.permanent and perm_min or (pass_i == 1 and 5.2 or 3.8)
                    if p.barrier and ready and p.d_guardian >= min_d then
                        local hx, hz = guardian_pillar_hide(p, gx, gz, tentacles, pillars, ax, az)
                        -- AG walks at 5.0 u/s toward Wilson! Static 5.2u clearance collapses into a 3.8u face-bite (Attempt 191 142.0s)!
                        -- Require wide 7.4u/6.4u clearance around awake AG AND never walk straight toward AG within 10u!
                        local ag_clr = p.permanent and math.min(7.4, math.max(5.2, dist - 0.3)) or math.min(6.4, math.max(4.5, dist - 0.3))
                        local walks_toward_ag = false
                        if hx and dist < 10.5 then
                            local dh = distance(px, pz, hx, hz)
                            if dh > 1.0 then
                                local dot_ag = ((hx - px) * (gx - px) + (hz - pz) * (gz - pz)) / (dh * math.max(0.1, dist))
                                if dot_ag > 0.45 then walks_toward_ag = true end
                            end
                        end
                        if hx and not walks_toward_ag and not guardian_tentacle_blocks(px, pz, hx, hz, tentacles) and guardian_segment_clears(px, pz, hx, hz, gx, gz, ag_clr) then
                            -- Smoothly reward longer runways without hard-excluding nearby fallen columns!
                            local runway = p.permanent and (22 - math.abs(p.d_guardian - ideal_runway) * 1.0)
                                or math.min(24.0, p.d_guardian * 1.6)
                            local fallen_b = (not p.permanent) and 24 or 0
                            local light_bias = (pt_ambient_lit(hx, hz) and 14 or 0) + (e.lantern_x and -distance(hx, hz, e.lantern_x, e.lantern_z) * 1.1 or 0)
                            local corner_pen = (ax and (math.abs(hx - ax) > 13.5 or math.abs(hz - az) > 13.5)) and -10 or 0
                            local sh_pen = 0
                            for _, sh in ipairs(other_threats) do
                                if not guardian_segment_clears(px, pz, hx, hz, sh.x, sh.z, 3.0) then sh_pen = sh_pen - 28 end
                            end
                            local tent_pen = guardian_tentacle_blocks(px, pz, hx, hz, tentacles) and -24 or 0
                            local sc = runway + fallen_b + light_bias + corner_pen + sh_pen + tent_pen - distance(px, pz, hx, hz) * 0.85
                            if sc > best_score then best_hx, best_hz, best_score = hx, hz, sc end
                        end
                    end
                end
                if best_hx then break end
            end
            if best_hx then
                phase(e, "position_pillar_bait", "rotate to next off-cooldown pillar for Phase 1 stun")
                if distance(px, pz, best_hx, best_hz) > 1.0 then
                    local sx, sz = guardian_steer_around_pillar(px, pz, best_hx, best_hz, pillars, tentacles, ax, az)
                    move(e, sx, sz, not player:HasTag("moving"), true)
                elseif player:HasTag("moving") then api.stop() end
            else
                phase(e, "evade_melee", "all pillars on cooldown; maintain safe spacing")
                if dist < 8.5 then
                    local tx, tz = guardian_retreat(px, pz, gx, gz, tentacles, pillars, 10.0, false, nil, nil, ax, az, e, t, other_threats)
                    if tx then move(e, tx, tz, dist < 7.0 or not player:HasTag("moving"), true) end
                elseif player:HasTag("moving") then
                    api.stop()
                end
            end
        end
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
        -- Ignore minor earthquake rock cave-ins during the Ancient Guardian fight so they never interrupt positioning or stuns!
        if not (self.encounter and self.encounter.prefab == "minotaur") and evade_falling_debris(px, pz, t) then return end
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
        if e.prefab == "minotaur" and e.job and e.job.target_id == e.target_id then
            guardian_step(e, primary, player, px, pz, t)
            return
        end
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
