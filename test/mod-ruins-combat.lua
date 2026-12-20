-- Exercise the client encounter loop with independently driven animation,
-- position, targetability, and death updates. Actions never move the fixtures.
local G = TEST_CONTEXT.G
local env = {GLOBAL=G}
assert(load(DST_COMBAT_SOURCE, "@combat", "t", env))()
local function fixture(staged)
    local f={time=0, moves={}, strikes={}, nearby={}}
    local function unit(id,prefab,x,z)
        local m={GUID=id,prefab=prefab,x=x,z=z,shown=true,tags={},anim="idle",frame=0,replica={}}
        m.Transform={GetWorldPosition=function() return m.x,0,m.z end,GetRotation=function() return 0 end}
        m.AnimState={IsCurrentAnimation=function(_,name) return m.anim==name end,GetCurrentAnimationFrame=function() return m.frame end}
        m.IsValid=function() return true end
        m.HasTag=function(_,tag) return m.tags[tag] end
        m.GetPhysicsRadius=function() return 0.6 end
        m.HostileToPlayerTest=function() return m.hostile~=false end
        m.replica.combat={GetTarget=function() return m.target end}
        G.Ents[id]=m
        return m
    end
    G.Ents={}
    local p=unit(10,"wilson",0,0)
    p.GetDistanceSqToInst=function(_,other) return (other.x-p.x)^2+(other.z-p.z)^2 end
    p.replica.health={GetCurrent=function() return 150 end}
    p.replica.combat={GetAttackRangeWithWeapon=function() return 2 end, MinAttackPeriod=function() return 0.4 end,
        InCooldown=function() return f.cooldown or false end, CanTarget=function(_,m) return m.targetable~=false end}
    p.components={playercontroller={IsBusy=function() return f.busy or false end}}
    G.ThePlayer,G.TheWorld=p,{}
    local function noop() end
    local actor=env.DST_MCP_Combat({
        now=function() return f.time end, lifecycle=function() return "in_game" end, paused=function() return false end,
        world_phase=function() return f.night and "night" or "day" end, nearby=function() return f.nearby end,
        herd_light_ready=function(escaping)
            if escaping then return true end
            f.light_checks=(f.light_checks or 0)+1
            if f.recenter then return false,"recenter",f.recenter end
            if f.lighting then return false,"light_pending" end
            return true
        end,
        falling_hazards=function() return f.hazards or {} end,
        active_fissures=function() return f.fissures or {} end,
        escape_obstruction=function(_,_,nearby)
            assert(nearby==f.nearby)
            return f.obstructed or noop
        end,
        extend=function(seconds) f.extended=seconds end,
        visible=function(m) return m.shown end, stop=function() f.stops=(f.stops or 0)+1 end, sync=noop,
        safety=function() return f.safety end, release_attack=function() f.releases=(f.releases or 0)+1 end,
        supported=function() return true end, ground=function(_,_,x,z) return not f.blocked or not f.blocked(x,z) end, lights=function() return {} end,
        room=function(x,z) return f.room and f.room(x,z) or 8 end,
        escape_webbed=function(x,z,require_lit) return f.webbed and f.webbed(x,z,require_lit) or false end,
        web_at=function(x,z) if f.web_at then return f.web_at(x,z) end end,
        clearance=function(mobs,px,pz,x,z)
            if f.clearance then return f.clearance(mobs,px,pz,x,z) end
            local gap,initial=math.huge,math.huge
            for _,m in ipairs(mobs) do
                gap=math.min(gap,math.sqrt((x-m.x)^2+(z-m.z)^2))
                initial=math.min(initial,math.sqrt((px-m.x)^2+(pz-m.z)^2))
            end
            return true,gap,gap,initial
        end,
        move=function(x,z) f.moves[#f.moves+1]={x=x,z=z} end,
        active_id=function() return f.goal and "walk" end,
        lantern_ready=function() return f.lantern end,
        disposition=staged and function(m)
            if m.flag then return m.flag,"target override" end
            if m.prefab=="terrorbeak" or m.prefab=="crawlinghorror" then return "hostile","targetable sanity nightmare" end
            return m.flag or "ignore","ordinary passage"
        end,
        ready_shadows=staged and function() return true end,
        ready_attack=staged and function() return true end,
        resume_walk=function() f.resumed={x=p.x,z=p.z}; f.resume_count=(f.resume_count or 0)+1 end,
        blocked_walk=function(limiter) f.limiter=limiter end,
        travel_goal=function() if f.goal then return f.goal.x,f.goal.z end end,
        ordinary_walk=function() return f.goal and not f.goal.avoid_webs end,
        recent_walk=function() return f.recent_walk end,
        travelling=function() return f.passing end,
        rook_passage_allowed=function() return not f.protected_station end,
        weapon=function() if f.unarmed then return nil,true end; return {GUID=42,prefab=f.weapon or "axe"},true end,
        protect=function() f.protected=(f.protected or 0)+1 end,
        light=function() f.light_requested=true end,
        axe_state=function() return f.axe_percent and {id=42,percent=f.axe_percent} end,
        trial_weapon=function() return {id=f.hand or "42",prefab=f.weapon or "axe",wear=f.wear} end,
        trial_swap=function() f.swaps=(f.swaps or 0)+1; return "43" end,
        attack=function(m) f.strikes[#f.strikes+1]={id=m.GUID} end,
        attack_held=function(m) f.strikes[#f.strikes+1]={id=m.GUID,held=true} end,
        recover_light=function(_,id) f.light_to_recover=id; return id==f.recovered_light end,
        recover_fuel=function() f.fuel_recovery_started=true; return not f.expect_fuel or f.fuel_recovered end,
        recover_backpack=function(radius) f.pack_range=radius; return radius==f.pending_pack_range end,
        escape_refuel=function(e,t,clear)
            if f.escape_refuel then return f.escape_refuel(e,t,clear) end
        end,
        complete=function(_,outcome) f.outcome=outcome end, cancel=noop,
    })
    f.add=function(prefab,x,z)
        local m=unit(100+#f.nearby,prefab,x,z or 0)
        m.target=p
        f.nearby[#f.nearby+1]=m
        return m
    end
    f.start=function(m)
        actor:control({bridge_id="fixture",owner_id="trial",intent="run"})
        actor:begin({id="trial",target_id=m.GUID,deadline=f.deadline or 180,short_hunt=f.short_hunt,trial_recovery=f.trial_recovery},m)
    end
    f.tick=function(seconds) f.time=f.time+(seconds or 0.1); actor:update() end
    f.player,f.actor=p,actor
    return f
end

-- A route click can carry Wilson past ordinary mobs, even when the pathfinder
-- initially takes him away from the destination. Only an intersecting strike changes input.
local first_flank
for _,reverse in ipairs({false,true}) do
    local f=fixture(true)
    f.goal,f.passing={x=12,z=0},true
    f.actor:control({bridge_id="fixture",owner_id="travel",intent="run"})
    local frog=f.add("frog",2,0)
    frog.target=nil
    local knight=f.add("knight_nightmare",0,5)
    f.add("slurper",1,-5)
    if reverse then f.nearby[1],f.nearby[3]=f.nearby[3],f.nearby[1] end
    f.tick()
    f.player.x=-0.5
    f.tick(0.2)
    assert(#f.moves==0 and not f.actor.encounter, "Preserve the existing click through a clear passage")
    f.player.x=0
    knight.x,knight.z,knight.anim,knight.tags.attack=3,0,"atk_pre",true
    f.tick(0.2)
    local flank=f.moves[1]
    assert(flank and f.actor:snapshot().passage.maneuver=="flank")
    if first_flank then assert(first_flank.x==flank.x and first_flank.z==flank.z,"Enumeration order changed the maneuver") end
    first_flank=flank
    f.tick(0.2)
    assert(#f.moves==1,"Unchanged strike and footing must not duplicate a flank")
    f.tick(1.3)
    local alternate=f.moves[2]
    assert(alternate and (alternate.x~=flank.x or alternate.z~=flank.z),"Stalled bearing must change")
    f.player.x,f.player.z=alternate.x,alternate.z
    knight.x,knight.z,knight.anim,knight.tags.attack=0,8,"idle",false
    f.tick(0.2)
    local passage=f.actor:snapshot().passage
    assert(f.resumed.x==alternate.x and f.resumed.z==alternate.z and passage.waypoint.x==12 and not passage.defense_owns_movement)
end

do
    local f=fixture(true)
    f.goal,f.passing={x=12,z=0},true
    f.actor:control({bridge_id="fixture",owner_id="travel",intent="run"})
    local frog=f.add("frog",2)
    frog.anim,frog.tags.attack="atk_pre",true
    f.busy=true
    f.tick()
    assert(#f.moves==0 and not f.resumed,"Defer a passage replacement while a hit locks native input")
    f.busy=false
    f.tick()
    assert(#f.moves==1 and f.actor:snapshot().passage.maneuver=="flank")
    assert(f.actor:snapshot().passage.waypoint.x==12,"Retain the original waypoint through the hit reaction")
end

-- The bank forces native pathfinding to go closer to the light before the
-- eastern bridge. The light predicts spawns. A bishop's blast is immediate.
for _,mode in ipairs({"unopposed","pursuit","blast","ordered","injured","advancing"}) do
    local f=fixture(true)
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    f.actor:control({bridge_id="fixture",owner_id="travel",intent="run"})
    f.goal,f.passing,f.lantern={x=10,z=14},true,true
    f.fissures={{x=5,z=10}}
    local bishop=f.add("bishop_nightmare",-2,-6)
    if mode=="unopposed" then bishop.target=nil end
    if mode=="ordered" then bishop.flag="safe" end
    if mode=="blast" then f.add("bishop_charge2_fx",2,3).target=nil end
    f.tick()
    local passage=f.actor:snapshot().passage
    if mode=="unopposed" or mode=="ordered" then
        assert(passage.defense_owns_movement, "Keep ordinary nightmare site clearance without a pursuing bishop")
    elseif mode=="blast" then
        assert(passage.defense_owns_movement and passage.limiting=="bishop_charge2_fx",
            "Do not cross a marked blast to escape a ranged pursuer")
    else
        assert(not f.actor.encounter and #f.moves==0 and passage.maneuver=="continue",
            "Preserve the walk through a spawn site's buffer while under fire")
        if mode~="pursuit" then f.player.replica.health.GetCurrent=function() return 138 end end
        if mode=="advancing" then f.player.z=6 end
        f.tick(2)
        if mode=="injured" then
            local e=f.actor.encounter
            assert(e and e.lost_passage and e.avoidance and #f.strikes==0,
                "Escape a pinned passage after damage, without starting a weapon fight")
            f.tick()
            f.tick()
            assert(f.actor.encounter==e and not f.outcome and #f.moves>0,
                "A single dodge cannot hand a trapped survivor back to the failed click")
            bishop.target,bishop.x=nil,-28
            f.tick()
            f.tick(2.1)
            assert(not f.actor.encounter and f.outcome=="disengaged","Release escape after sustained clearance")
        else
            assert(not f.actor.encounter, "A travelling survivor still gaining ground can finish the crossing")
        end
    end
end

do
    local f=fixture(true)
    f.goal,f.passing={x=11,z=0},true
    f.actor:control({bridge_id="fixture",owner_id="travel",intent="run"})
    local boss=f.add("daywalker",14,0)
    boss.target,boss.flag=nil,"safe"
    for i=1,6 do
        f.tick(0.2)
        assert(#f.moves==i)
        -- A clear tick between detours used to reset the progress budget.
        boss.shown=false
        f.blocked=function() return true end
        f.tick(0.2)
        f.blocked=nil
        boss.shown=true
    end
    f.tick(0.2)
    assert(#f.moves==6 and f.limiter=="daywalker" and f.actor.route.stalled and not f.actor.encounter,
        "Report a protected obstruction instead of circling for the entire walk deadline")
end

for _,moving in ipairs({false,true}) do
    local f=fixture(true)
    f.goal,f.passing={x=12,z=0},true
    f.actor:control({bridge_id="fixture",owner_id="travel",intent="run"})
    f.player.x=2
    f.tick()
    f.busy=true
    f.tick()
    f.tick()
    assert(not f.resume_count,"Do not dispatch a replacement while native input is busy")
    f.busy,f.player.tags.moving=false,moving
    f.tick()
    f.tick()
    assert((f.resume_count or 0)==(moving and 0 or 1),"Reissue the same interrupted passage once only if the native walk stopped")
    assert(f.actor:snapshot().passage.waypoint.x==12)
end

for _,flag in ipairs({"safe","ignore"}) do
    local f=fixture(true)
    f.lantern=true
    f.actor:control({bridge_id="fixture",owner_id="walk",intent="run"})
    local shadow=f.add("terrorbeak",1.5)
    shadow.flag=flag
    f.tick()
    assert(#f.strikes==1 and f.actor:snapshot().passage.maneuver=="lantern_strike")
    shadow.anim="disappear"
    f.tick(0.2)
    assert(#f.strikes==1 and #f.moves==0 and not f.outcome, "Disappearance alone is neither a kill nor a reason to chase")
    shadow.x,shadow.anim=9,"appear"
    f.tick(0.25)
    assert(#f.strikes==1 and not f.actor.lantern_hit and shadow.GUID==100)
    assert(not f.actor:snapshot().passage.defense_owns_movement,"The next leg can proceed under the displaced shadow's pursuit")
end

do
    local f=fixture(true)
    f.lantern=true
    f.actor:control({bridge_id="fixture",owner_id="guard",intent="run"})
    f.add("terrorbeak",1).flag="safe"
    f.add("crawlinghorror",3).flag="safe"
    f.tick()
    assert(not f.actor.lantern_hit and #f.strikes==0,"Additional close pressure takes priority over a lantern strike")
end

for _,unarmed in ipairs({true,false}) do
    local f=fixture(true)
    f.unarmed,f.weapon=unarmed,"lantern"
    local mole=f.add("mole",1)
    mole.target=nil
    f.start(mole); f.tick()
    assert(#f.strikes==1,"Native mole hunt can open with the current hands")
    f.player.tags.attack=true
    f.tick(0.1)
    local before=#f.moves
    f.tick(0.1)
    assert(#f.moves==before,"A swing without an impact must continue")
    assert(not f.actor.encounter.recovery_cancelled,"A fleeing mole need not show a hit reaction")
    f.player.tags.attack,f.cooldown=false,true
    f.tick(0.45)
    assert(#f.strikes==1,"Wait for actual attack cooldown")
    f.cooldown=false
    f.tick()
    assert(#f.strikes==2)
end

do
    local f=fixture()
    f.unarmed,f.short_hunt,f.deadline=true,true,5
    local mole=f.add("mole",1)
    mole.target=nil
    f.start(mole); f.tick()
    assert(#f.strikes==1)
    f.player.tags.attack,f.cooldown=true,true
    f.tick(0.15)
    f.player.tags.attack,mole.tags.noattack=false,true
    f.tick(0.5)
    assert(f.actor.encounter.phase=="reacquire" and #f.strikes==1)
    mole.tags.noattack=false
    f.tick(0.3)
    assert(#f.strikes==1,"A surfacing mole does not release the attack cooldown")
    f.cooldown=false
    f.tick()
    assert(#f.strikes==2 and f.strikes[2].id==mole.GUID,"Follow up on the same target after it surfaces")
    mole.tags.noattack=true
    f.tick(5)
    assert(f.outcome=="disengaged" and #f.strikes==2,"A hidden mole does not extend the short-hunt timeout")
end

do
    local f=fixture()
    f.unarmed,f.short_hunt=true,true
    local mole=f.add("mole",1)
    mole.target=nil
    f.start(mole); f.tick()
    f.tick(3)
    mole.tags.noattack=true
    f.tick(0.2)
    f.tick(2.5)
    mole.tags.noattack=false
    f.cooldown=true
    f.tick(0.1)
    assert(f.time>5 and #f.strikes==1)
    f.cooldown=false
    f.tick(0.7)
    assert(#f.strikes==2,"Keep attacking after the former cutoff when the same mole resurfaces")
    mole.tags.noattack=true
    f.tick(0.2)
    f.tick(4.9)
    assert(f.actor.encounter.phase=="reacquire" and #f.strikes==2)
    f.tick(0.2)
    assert(f.outcome=="disengaged" and #f.strikes==2,"Give up when underground contact stays lost")
end

for _,weapon in ipairs({"spear","hambat"}) do
    local f=fixture()
    f.weapon=weapon
    local spider=f.add("spider",1)
    f.start(spider); f.tick()
    f.player.tags.attack=true
    f.tick(0.1)
    local before=#f.moves
    spider.anim="hit"
    f.tick(0.1)
    assert(#f.moves==before+1 and #f.strikes==1,"One recovery step on the target's fresh hit reaction")
    f.tick(0.05)
    assert(#f.moves==before+1,"No second recovery input for the same impact")
    f.player.tags.attack,f.cooldown=false,true
    f.tick(0.5)
    assert(#f.strikes==1,"A completed movement cannot shorten the server attack cooldown")
    f.cooldown=false
    f.tick()
    assert(#f.strikes==2)
end

for _,mode in ipairs({"natural","step","swap"}) do
    local f=fixture()
    f.weapon, f.trial_recovery="spear", mode
    local spider=f.add("spider",1)
    f.start(spider); f.tick()
    f.player.tags.attack,f.cooldown=true,true
    f.tick(0.1)
    local before=#f.moves
    assert(not f.swaps and #f.strikes==1,"Recovery comparison must wait for a fresh hit")
    spider.anim="hit"
    f.tick(0.1)
    assert(#f.moves==before+(mode=="step" and 1 or 0))
    assert((f.swaps or 0)==(mode=="swap" and 1 or 0))
    if mode=="swap" then f.hand="43" end
    if mode=="step" then f.player.z=0.25 end
    f.tick(0.05)
    assert(#f.moves==before+(mode=="step" and 1 or 0) and (f.swaps or 0)==(mode=="swap" and 1 or 0),
        "One recovery input at most per hit")
    f.player.tags.attack=false
    f.tick(0.5)
    assert(#f.strikes==1,"Comparison modes preserve the replica cooldown gate")
    f.cooldown=false
    f.tick()
    assert(#f.strikes==2)
    local events={}
    for _,event in ipairs(f.actor.trace) do events[event.event]=event end
    assert(events.recovery_hit_confirmed.swing_id==1)
    assert(events.native_cooldown_released.swing_id==1)
    if mode=="swap" then assert(events.recovery_swap_observed.hand.id=="43") end
    if mode=="step" then assert(events.recovery_step_observed.displacement==0.25) end
end


for _,mode in ipairs({"step","swap"}) do
    for prior_swings=0,1 do
        local f=fixture()
        f.weapon,f.trial_recovery="spear",mode
        local bird=f.add("tallbird",1)
        f.start(bird)
        local encounter=f.actor.encounter
        encounter.opening,encounter.phase,encounter.cycle_swings=false,"punish",prior_swings
        encounter.punish_until=2
        f.tick()
        assert(#f.strikes==1)
        f.player.tags.attack=true
        f.tick(0.1)
        bird.anim="hit"
        local before=#f.moves
        f.tick(0.1)
        local recovery
        for _,entry in ipairs(f.actor.trace) do
            if entry.event=="recovery_experiment" then recovery=entry end
        end
        local cancel=prior_swings==0
        assert(recovery and recovery.maneuver==(cancel and (mode=="step" and "step" or "swap_requested") or "natural_before_bait"))
        assert(#f.moves==before+(cancel and mode=="step" and 1 or 0))
        assert((f.swaps or 0)==(cancel and mode=="swap" and 1 or 0))
        if not cancel then
            f.player.tags.attack=false
            f.tick(0.3)
            assert(encounter.phase=="bait" and #f.strikes==1)
            assert(f.moves[#f.moves].x<-2.5 and math.abs(f.moves[#f.moves].z)<0.01)
        end
    end
end

for _,distance in ipairs({1.0,2.2}) do
    local f=fixture()
    f.weapon,f.trial_recovery="spear","step"
    local beefalo=f.add("beefalo",distance)
    f.start(beefalo)
    local encounter=f.actor.encounter
    encounter.opening,encounter.phase,encounter.punish_until=false,"punish",3
    f.tick()
    assert(#f.strikes==1)
    f.player.tags.attack=true
    f.tick(0.1)
    beefalo.anim="hit"
    f.tick(0.1)
    local step=f.moves[1]
    assert(step and #f.moves==1)
    local gap=math.sqrt((step.x-beefalo.x)^2+(step.z-beefalo.z)^2)
    assert(math.abs(gap-math.min(distance+0.55,2.35))<0.001,
        "Move outward while retaining weapon reach after a confirmed beefalo hit")
end

for _,case in ipairs({
    {distance=2.1, deadline=1.45, confirmed=true, accepted=true},
    {distance=2.1, deadline=0.65, confirmed=true},
    {distance=1.05, deadline=1.45, confirmed=true},
    {distance=2.1, deadline=1.45, confirmed=false},
}) do
    local f=fixture()
    f.weapon,f.trial_recovery="spear","step"
    local beefalo=f.add("beefalo",case.distance)
    f.start(beefalo)
    local e=f.actor.encounter
    e.opening,e.phase,e.cycle_swings=false,"punish",5
    e.punish_until=case.deadline
    f.tick()
    assert(#f.strikes==1 or case.deadline==0.65)
    if #f.strikes==0 then
        -- Exercise an already-started sixth swing close to the deadline.
        e.phase,e.cycle_swings="punish",5
        e.swing_at,e.swing_target_id=f.time,beefalo.GUID
    end
    f.player.tags.attack=true
    f.tick(0.1)
    if case.confirmed then beefalo.anim="hit" end
    f.tick(0.1)
    assert((e.beefalo_sixth_confirmed_window==e.punish_until)==case.confirmed)
    f.player.tags.attack=false
    f.tick(0.3)
    local extra=false
    for _,row in ipairs(f.actor.trace) do
        if row.extra_beefalo_swing then extra=true end
    end
    assert(extra==not not case.accepted,"Only take the seventh swing after confirmed hit six with reach and time to exit")
end

for _,case in ipairs({
    {weapon="spear", accepted=true},
    {weapon="spear", early=true},
    {weapon="spear", different_hand=true},
    {weapon="spear", unchanged=true},
    {weapon="hambat"},
}) do
    local f=fixture()
    f.weapon,f.trial_recovery,f.wear=case.weapon,"step",90
    local target=f.add("beefalo",1.0)
    f.start(target); f.tick()
    f.player.tags.attack=true
    f.tick(0.1)
    if case.early then
        f.wear=89
        f.tick(0.1)
    end
    if case.different_hand then f.hand="43" end
    if not case.unchanged then f.wear=89 end
    f.tick(0.3)
    local recognized
    for _,row in ipairs(f.actor.trace) do
        if row.event=="recovery_hit_confirmed" then recognized=row.source end
    end
    if case.accepted then
        assert(recognized=="spear_wear" and #f.moves==1)
        f.tick(0.1)
        assert(#f.moves==1,"Only one recovery input per proven use")
    else
        assert(not recognized and #f.moves==0,"An early, unrelated or absent wear change cannot confirm this swing")
    end
end

for count=1,3 do
    local f=fixture(true)
    f.actor:control({bridge_id="fixture",owner_id="shadows",intent="run"})
    f.add(count==1 and "crawlinghorror" or "terrorbeak",4,1)
    f.add("terrorbeak",5,-2)
    if count==3 then f.add("crawlinghorror",6,4) end
    f.tick()
    local e=f.actor.encounter
    assert(e and e.prefab=="terrorbeak","Select a fast, targetable nightmare first")
    assert((e.disengaging==true)==(count==3),"Separate three engaged shadows and allow a prepared pair")
end

do
    local f=fixture()
    local pig=f.add("pigman",0,0)
    pig.tags.monster=true
    f.player.x=2.8
    f.start(pig)
    f.actor.encounter.deadline=0
    f.tick()
    local opening=f.moves[#f.moves]
    assert(opening and opening.x>f.player.x and math.abs(opening.z)<0.001, "Begin by leaving the pursuing Frankenpig")
    f.blocked=function(_,z) return z>0 end
    pig.anim,pig.frame="were_atk_pre",4
    f.tick()
    local sidestep=f.moves[#f.moves]
    assert(sidestep~=opening and math.abs(sidestep.x-f.player.x)<0.001 and sidestep.z<=-3,
        "Replace a straight retreat with a lateral leg on the clear side of the committed lunge")
    assert(f.actor.encounter.phase=="disengage" and #f.strikes==0, "Retain retreat ownership without counterattacking")
    local dodges=f.actor.encounter.dodges
    pig.anim,pig.frame="were_atk",1
    f.tick(0.1)
    assert(f.actor.encounter.dodges==dodges, "Do not issue a second sidestep for the same lunge")
    f.player.x,f.player.z=sidestep.x,sidestep.z
    pig.anim,pig.frame="halloween_atk_pst",0
    f.tick(0.3)
    assert(f.moves[#f.moves]~=sidestep and f.actor.encounter.phase=="disengage" and #f.strikes==0,
        "Keep running after the lateral leg")
end

do
    local f=fixture()
    local bird=f.add("tallbird",0,0)
    f.player.x=-3
    f.start(bird)
    f.actor.encounter.deadline=0
    f.tick()
    local leg=f.moves[#f.moves]
    local dodges=f.actor.encounter.dodges
    bird.anim,bird.frame="atk_pre",0
    f.tick()
    assert(f.moves[#f.moves]~=leg and f.actor.encounter.dodges==dodges+1,
        "A committed tallbird strike replans an already-moving retreat")
    local trace=f.actor:snapshot().encounter.trace
    local projected=false
    for _, row in ipairs(trace) do if row.event=="strike_route" then projected=true end end
    assert(projected and f.actor.encounter.phase=="disengage" and #f.strikes==0,
        "Use projected peck clearance while leaving without counterattacking")
end

do
    local f=fixture()
    f.actor:control({bridge_id="fixture",owner_id="travel",intent="run"})
    f.hazards={{id=9,x=0,z=0,radius=3,prefab="warningshadow"}}
    f.blocked=function(x) return x > -4 end
    f.tick()
    local step=f.moves[1]
    assert(step and step.x <= -4 and f.actor:snapshot().avoiding_falling_debris,
        "An observed falling column interrupts travel and takes a revealed clear path")
    f.player.x,f.player.z=step.x,step.z
    f.tick(0.2)
    assert(#f.moves==1 and not f.extended,"Hold away from the impact until the observed warning clears")
    f.hazards={}
    f.tick(0.2)
    assert(f.extended > 0 and not f.actor:snapshot().avoiding_falling_debris,
        "Native work can resume after the warning disappears")
end

do
    local f=fixture()
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    local rook=f.add("rook_nightmare",-7,0)
    f.goal={x=-20,z=0}
    f.actor:control({bridge_id="fixture",owner_id="travel",intent="run"})
    rook.anim="walk_loop"
    f.tick()
    assert(not f.actor.encounter and #f.moves==0,"A walking cave rook leaves an open travel leg moving")
    rook.anim="paw_loop"
    f.tick(0.2)
    local step=f.moves[#f.moves]
    assert(step and math.abs(step.z)>=3.2 and #f.strikes==0,"Sidestep the observed charge lane without attacking the rook")
    f.player.x,f.player.z=step.x,step.z
    rook.anim="atk_skid"
    f.tick(0.2)
    assert(not f.actor.encounter and f.outcome=="disengaged","Resume the useful walk when the charge clears")
end

for _,station in ipairs({false,true}) do
    local f=fixture(true)
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    f.actor:control({bridge_id="fixture",owner_id="travel",intent="run"})
    f.goal,f.passing,f.protected_station={x=14,z=0},true,station
    local left=f.add("rook_nightmare",5,6)
    local right=f.add("rook_nightmare",5,-6)
    left.anim,right.anim="walk_loop","walk_loop"
    f.tick()
    if station then
        assert(#f.moves>0 or f.actor.encounter,"Keep the full buffer by an ancient station")
    else
        assert(#f.moves==0 and not f.actor.encounter,
            "Two approaching rooks must leave an open twelve-unit passage traversable")
        left.anim="paw_loop"
        left.Transform.GetRotation=function() return 90 end
        f.tick(0.2)
        assert(#f.moves==1 and f.moves[1].x<2 and #f.strikes==0,
            "A projected charge crossing the path must still interrupt the click")
        left.anim,left.z,right.z="atk_skid",-12,-10
        f.player.x,f.player.z=f.moves[1].x,f.moves[1].z
        f.tick(0.2)
        assert(f.resumed and not f.actor.encounter and #f.strikes==0,
            "Resume the same walk as soon as the lane reopens")
    end
end

-- At a military corner the horned nightmare led a beak and a horror.
-- A long outward leg is impossible but there is a short dry exit.
do
    local f=fixture(true)
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    f.lantern=true
    f.actor:control({bridge_id="fixture",owner_id="travel",intent="run"})
    f.add("ruinsnightmare",-2.9,1.7).tags.attack=true
    f.add("nightmarebeak",-2.3,-1.7)
    f.add("crawlinghorror",-9,-6)
    f.blocked=function(x,z) return x>3.8 or z>1 or x*x+z*z>16.01 end
    f.tick()
    local step=f.moves[1]
    assert(step and step.x>0 and step.z<=1 and #f.strikes==0,
        "Seek a short exit even when the horned nightmare started the escape")
    assert(f.actor.encounter.beak_escape, "Count the targeting horned nightmare in the group")
end

-- A seventh flank with no gain must not park the survivor under fire.
do
    local f=fixture(true)
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    f.actor:control({bridge_id="fixture",owner_id="travel",intent="run"})
    f.goal,f.passing,f.lantern={x=14,z=0},true,true
    local left=f.add("rook_nightmare",4,1)
    local right=f.add("rook_nightmare",5,-1)
    left.anim,right.anim="walk_loop","walk_loop"
    f.tick()
    assert(f.actor.route.leg)
    f.actor.route.leg=nil
    f.actor.route.flank_count=6
    f.tick()
    assert(f.actor.encounter and f.actor.route.maneuver=="separate" and not f.limiter)
    f.tick()
    assert(#f.moves>=2 and f.moves[#f.moves].x<0 and #f.strikes==0,
        "Run clear of the rook pair when flanking fails to advance")
    f.tick()
    assert(f.actor.encounter, "A single dodge tick cannot reopen the same blocked passage")
    f.player.x=-10
    f.tick()
    assert(f.outcome=="passage" and not f.actor.encounter)
end

-- An in-range queued click can move out of range before the charge clears.
do
    local f=fixture(true)
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    f.actor:control({bridge_id="fixture",owner_id="travel",intent="run"})
    f.lantern=true
    local rook=f.add("rook_nightmare",-7,0)
    rook.anim="atk"
    f.tick()
    local e=f.actor.encounter
    e.waiting_walk={x=0,z=58,expires=f.time+0.4}
    f.player.z,rook.z,rook.anim=-25,-25,"atk_skid"
    e.dodge_x,e.dodge_z=nil,nil -- Evaluate a fresh local leg at this position.
    f.tick()
    assert(f.actor.encounter==e and not f.outcome,"Do not hand back a walk 83 units away")
    local step=f.moves[#f.moves]
    assert(step.z>f.player.z and step.z<0, "Bend a short safe leg toward the pending goal")
    f.player.z,rook.z=-2,-2
    f.tick()
    assert(f.outcome=="passage" and not f.actor.encounter and #f.strikes==0,
        "Allow the pending walk again at 60 units without claiming arrival")
end

-- A pending walk stays on the bridge until native defense can put the
-- ordinary travel controller back in charge. A skid is not another attack.
for _,mode in ipairs({"pending","suspended","guarded","mixed","orphaned","dark","station","expired","ordered","blast"}) do
    local f=fixture(true)
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    f.actor:control({bridge_id="fixture",owner_id="travel",intent="run"})
    f.lantern=mode~="dark"
    local rook=f.add("rook_nightmare",-7,0)
    rook.anim="atk"
    f.tick()
    local e=f.actor.encounter
    assert(e and e.clockwork_escape and e.avoidance)
    if mode=="suspended" or mode=="guarded" then
        f.goal={x=12,z=0,avoid_webs=mode=="guarded"}
    else
        e.waiting_walk={x=12,z=0,expires=f.time+0.4}
    end
    f.tick()
    assert(f.actor.encounter==e, "Keep the active dodge until the charge clears")
    rook.anim="atk_skid"
    if mode=="orphaned" then f.actor:control({bridge_id="restarted",intent="release"}) end
    if mode=="mixed" then f.add("nightmarebeak",-4,2) end
    if mode=="station" then f.protected_station=true end
    if mode=="ordered" then rook.flag="safe" end
    if mode=="blast" then f.add("bishop_charge2_fx",1,0).target=nil end
    f.tick(mode=="expired" and 1 or 0.1)
    if mode=="pending" or mode=="suspended" then
        assert(not f.actor.encounter and f.outcome=="passage" and #f.strikes==0,
            "Hand the route back to native passage on a clear recovery")
    else
        assert(f.actor.encounter==e and not f.outcome, "Unsafe clockwork handoff: "..mode)
    end
end

-- A blast can also land while escape owns movement, before travel resumes.
do
    local f=fixture(true)
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    f.actor:control({bridge_id="fixture",owner_id="travel",intent="run"})
    f.lantern=true
    local bishop=f.add("bishop_nightmare",-8,3)
    bishop.anim="atk2_loop"
    f.tick()
    local e=f.actor.encounter
    assert(e and e.clockwork_escape and e.avoidance)
    f.goal={x=16,z=10}
    f.player.replica.health.GetCurrent=function() return 138 end
    bishop.anim="walk_loop"
    f.tick()
    f.tick()
    assert(f.actor.encounter==e and e.lost_passage and not f.outcome,
        "Do not return a wounded survivor to an interrupted walk under bishop fire")
end

-- A bishop joining a rook sidestep used to promote the passage to a
-- weapon fight, replacing the lantern and forcing an accidental dark retreat.
do
    local f=fixture(true)
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    f.actor:control({bridge_id="fixture",owner_id="travel",intent="run"})
    f.recent_walk,f.lantern=true,true
    local rook=f.add("rook_nightmare",-6,0)
    rook.anim="paw_loop"
    f.tick()
    assert(f.actor.encounter.rook_passage and not f.actor.encounter.avoidance)
    local bishop=f.add("bishop_nightmare",-7,4)
    bishop.anim="atk2_loop"
    f.actor.encounter.waiting_walk={x=12,z=0,expires=f.time+0.4}
    f.tick()
    local e=f.actor.encounter
    assert(e and e.clockwork_escape and e.avoidance_prefabs.bishop_nightmare and #f.strikes==0,
        "An ordinary passing bishop must not turn a rook dodge into a weapon fight")
    bishop.anim,rook.anim="walk_loop","atk_skid"
    f.tick()
    assert(f.outcome=="passage" and not f.actor.encounter and #f.strikes==0)
end

-- A 0.1s client scan can fall between the previous receipt and the next click.
-- A charge that commits during that gap still needs its own sidestep.
do
    local f=fixture(true)
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    f.actor:control({bridge_id="fixture",owner_id="travel",intent="run"})
    local rook=f.add("rook_nightmare",-3.4,0)
    rook.anim,rook.frame="atk_pre",1
    f.recent_walk=true
    f.tick()
    assert(not f.actor.encounter and #f.moves==0,
        "A rook winding up during the waypoint handoff must not start an open-ended flight")
    rook.anim="paw_loop"
    f.tick(0.12)
    local step=f.moves[1]
    assert(step and math.abs(step.z)>3 and #f.strikes==0 and f.actor.encounter.rook_passage,
        "The charge must still trigger a cross-lane sidestep before the next click")
    f.player.x,f.player.z=step.x,step.z
    rook.anim="atk_skid"
    f.tick(0.12)
    assert(not f.actor.encounter and f.outcome=="disengaged")
end

do
    local f=fixture(true)
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    f.actor:control({bridge_id="fixture",owner_id="travel",intent="run"})
    f.recent_walk=true
    local bishop=f.add("bishop_nightmare",-8,2)
    bishop.anim="walk_loop"
    f.tick()
    assert(not f.actor.encounter and #f.moves==0,
        "A trailing bishop cannot interrupt an otherwise clear waypoint handoff")
    f.recent_walk=false
    f.tick(0.2)
    assert(f.actor.encounter.clockwork_escape and #f.moves==1,
        "With no more clicks, the idle survivor must disengage")
end

do
    local f=fixture()
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    local knight=f.add("knight_nightmare",2.7,0)
    f.goal={x=10,z=3}
    f.actor:control({bridge_id="fixture",owner_id="travel",intent="run"})
    knight.anim="walk_loop"
    f.tick()
    assert(not f.actor.encounter and #f.moves==0,"A pursuing damaged knight leaves the open travel leg moving")
    f.goal,f.recent_walk=nil,true
    f.tick()
    assert(not f.actor.encounter,"Finishing a leg does not turn a passing knight into a fight between travel commands")
    f.goal,f.recent_walk={x=10,z=3},false
    knight.anim="atk"
    f.tick()
    local step=f.moves[#f.moves]
    assert(step and #f.strikes==0,"Sidestep the committed melee attack while passing the knight")
    f.player.x,f.player.z=step.x,step.z
    knight.anim="walk_loop"
    f.tick()
    assert(not f.actor.encounter and f.outcome=="disengaged","Resume the walk after the knight's swing clears")
end

do
    local f=fixture()
    local shadow=f.add("terrorbeak",4)
    local requests, confirmations=0,0
    f.escape_refuel=function(e,_,clear)
        if e.escape_refuel_pending then
            assert(not clear, "Receipt polling remains available during renewed pursuit")
            confirmations=confirmations+1
            e.escape_refuel_pending=nil
            return {status="confirmed"}
        end
        assert(clear, "Wait for a clear gap before requesting fuel")
        requests=requests+1
        e.escape_refuel_pending=true
        return {status="requested"}
    end
    f.start(shadow)
    f.actor.encounter.disengaging=true
    f.tick()
    assert(requests==0, "Do not refuel with a pursuer at striking distance")
    shadow.x=19
    f.tick()
    assert(requests==1, "Refuel before the lantern expires once the pursuer falls behind")
    shadow.x=4
    f.tick()
    assert(confirmations==1, "Verify an in-flight refuel after the pursuer catches up")
end

do
    local f=fixture()
    local slurper=f.add("slurper",-3)
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run"})
    f.passing=true
    f.goal={x=0,z=-8}
    f.tick()
    assert(not f.actor.encounter and #f.moves==0, "Let travel continue during slurper pursuit")
    slurper.anim,slurper.frame="headslurp",8
    f.tick()
    assert(not f.actor.encounter and #f.moves==0, "Keep travelling through the first part of the leap")
    slurper.frame=16
    f.tick()
    local side=f.moves[#f.moves]
    assert(side and -side.z>math.abs(side.x) and #f.strikes==0,
        "Sidestep the committed leap toward safe travel while keeping the weapon stowed")
    slurper.anim="headslurpmiss"
    f.tick()
    assert(not f.actor.encounter and #f.strikes==0, "Release travel as soon as the leap is over")
end

do
    local f=fixture()
    local slurper=f.add("slurper",-6.5)
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run"})
    f.passing=true
    slurper.anim,slurper.frame="atk",13
    f.tick()
    assert(not f.actor.encounter and #f.moves==0, "Continue during the early roll windup")
    slurper.frame=14
    f.tick()
    local side=f.moves[#f.moves]
    local projection
    for _, event in ipairs(f.actor.trace) do
        if event.event=="slurper_roll_route" then projection=event end
    end
    assert(side and math.abs(side.z)>math.abs(side.x) and projection and projection.predicted_gap>=2.2,
        "Start the roll dodge before the Slurper moves and clear its projected contact")
end

do
    local f=fixture()
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    local first=f.add("slurper",-3)
    f.add("slurper",-6)
    f.add("crawlinghorror",-7)
    first.anim,first.frame="headslurp",16
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run"})
    f.passing=true
    f.tick()
    assert(f.actor.encounter.avoidance_prefabs.slurper and #f.moves==1 and f.moves[1].x>0,
        "Escape two pursuing Slurpers on a continuous outward leg")
    assert(f.light_requested and #f.strikes==0, "Take carried light out of the mixed encounter")
end

do
    local f=fixture()
    local worm=f.add("worm",-2)
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run"})
    f.passing=true
    f.goal={x=12,z=0}
    f.tick()
    assert(not f.actor.encounter, "Run past a pursuing Depth Worm")
    worm.anim,worm.frame="atk",5
    f.tick()
    assert(not f.actor.encounter and #f.moves==0, "Keep a walk that will clear the bite by contact")
    worm.x,worm.frame=3,11
    f.tick()
    local side=f.moves[#f.moves]
    assert(f.actor.encounter and f.actor.encounter.passage_only and side
        and math.abs(side.z)>1 and #f.strikes==0, "Sidestep only when the bite threatens the current walk")
    worm.frame=25
    f.tick()
    assert(not f.actor.encounter and f.outcome=="disengaged", "Release the waypoint after the committed bite")
end

do
    local f=fixture()
    f.add("worm",-6)
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run",keep_defense=true})
    f.tick()
    assert(f.actor.encounter.avoidance_prefabs.worm and f.light_requested and f.moves[1].x>0,
        "An armed, stationary survivor immediately moves outside a nearby Depth Worm's reach")
end

do
    local f=fixture()
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    local first,second=f.add("worm",-3),f.add("worm",-5)
    local shadow=f.add("crawlinghorror",-7)
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run"})
    f.passing=true
    f.tick()
    assert(f.actor.encounter.avoidance_prefabs.worm and f.light_requested and #f.strikes==0,
        "Keep moving under carried light when pursuing Depth Worms overlap a shadow")
    assert(f.moves[1] and f.moves[1].x>0, "Create space from the pursuing Depth Worms")
    first.x,second.x,shadow.x=-24,-32,-4
    f.tick()
    assert(f.actor.encounter.avoidance_prefabs.worm, "Confirm clearance before standing to fight")
    f.tick(0.7)
    assert(f.actor.encounter and not f.actor.encounter.avoidance and f.actor.encounter.phase=="bait",
        "Resume the shadow encounter after creating room from the Depth Worms")
end

do
    local f=fixture()
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    f.add("terrorbeak",-4)
    local trailing=f.add("nightmarebeak",-6)
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run",keep_defense=true})
    f.tick()
    assert(f.actor.encounter.beak_escape and f.light_requested and #f.strikes==0
        and f.moves[1].x>0, "Run with carried light when two fast shadows pursue together")
    trailing.x=-20
    f.tick(1.3)
    assert(f.actor.encounter.beak_escape, "A nearby trailing beak can still rejoin the pack")
    trailing.x=-35
    f.tick()
    f.tick(1.3)
    assert(f.actor.encounter and not f.actor.encounter.avoidance and f.actor.encounter.phase=="bait",
        "Resume the remaining encounter after sustained separation")
end

do
    local f=fixture()
    local slurper=f.add("slurper",2)
    f.start(slurper)
    f.tick()
    assert(f.actor.encounter.job and #f.strikes==1 and f.strikes[1].id==slurper.GUID,
        "A typed order can swing at a blocking Slurper between its attacks")
end

do
    local f=fixture()
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    local slurper, monkey=f.add("slurper",2),f.add("monkey",10)
    monkey.target=nil
    f.start(slurper)
    f.tick()
    assert(#f.strikes==0 and f.outcome=="disengaged", "Leave a Slurper alone when a monkey is near the fight")
end

do
    local f=fixture()
    local spider=f.add("spider",3)
    f.start(spider)
    f.safety="darkness"
    f.tick()
    assert(f.actor.encounter.phase=="disengage" and f.actor.encounter.dodge_x)
    f.safety=nil
    f.tick()
    assert(f.actor.encounter and f.actor.encounter.phase~="disengage",
        "Keep defending when restored light clears the stale disengagement coordinates")
end

do
    local f=fixture()
    f.weapon="hambat"
    local shadow=f.add("terrorbeak",3.4)
    shadow.target,shadow.hostile=nil,false
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run"})
    f.tick()
    assert(not f.actor.encounter and #f.strikes==0, "Ignore a harmless shadow")
    shadow.hostile=true
    f.tick()
    assert(f.actor.encounter and #f.strikes==1 and f.strikes[1].id==shadow.GUID,
        "Take the opening with a ham bat before the hostile shadow acquires Wilson")
    shadow.anim="atk_pre"
    f.tick()
    assert(f.actor.encounter.phase=="evade" and #f.moves>0,
        "Start the dodge on windup when the weapon has no axe receipt")
end

do
    local f=fixture()
    f.weapon="hambat"
    local shadow=f.add("terrorbeak",3.9)
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run"})
    f.tick()
    f.player.tags.attack=true
    f.tick(0.04)
    shadow.anim="atk_pre"
    f.tick(0.04); f.tick(0.12)
    assert(#f.moves==0 and #f.strikes==1,"A safe Ham Bat windup survives the first frames of the shadow commitment")
    f.tick(0.14)
    assert(#f.moves>0 and f.actor.encounter.phase=="evade","Leave after the native melee release window")
end

do
    local f=fixture()
    f.weapon="hambat"
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run",keep_defense=true})
    f.tick()
    f.actor:control({bridge_id="fixture",intent="release"})
    assert(f.actor.armed and not f.actor.owner_id)
    local shadow=f.add("terrorbeak",3.4)
    shadow.target=nil
    f.tick()
    assert(f.actor.encounter and #f.strikes==1, "Defend the moment a hostile shadow approaches between commands")
    f.actor:cancel("Manual stop")
    f.tick()
    assert(not f.actor.armed and not f.actor.encounter, "Explicit stop gives defense control back to the player")
end

do
    local f=fixture()
    local bird=f.add("tallbird",2)
    f.start(bird)
    f.actor.encounter.disengaging=true
    bird.shown=false
    f.player.x=-33.1
    f.tick()
    local moves=#f.moves
    assert(f.actor.encounter.phase=="clearance" and not f.outcome)
    f.player.x=-32.8
    f.tick(); f.tick(2.1)
    assert(f.outcome=="disengaged" and #f.moves==moves and #f.strikes==0,
        "Small position corrections must not turn a completed escape back toward a lost tallbird")
end

do
    local f=fixture()
    f.add("killerbee",3)
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run"})
    f.passing=true
    f.add("merm",2).tags.attack=true
    f.tick()
    assert(not f.actor.encounter and #f.strikes==0 and #f.moves==0, "Keep walking past a pursuing killer bee")
    table.remove(f.nearby)
    f.passing=false
    f.tick(0.2)
    assert(f.actor.encounter and not f.actor.encounter.avoidance, "Defend against a pursuing bee already within reach")
end

do
    local f=fixture()
    f.weapon="hambat"
    local bee=f.add("killerbee",1.4)
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run"})
    f.tick()
    assert(#f.strikes==1 and #f.moves==0)
    f.player.tags.attack=true
    f.tick(0.05)
    assert(#f.moves==0, "The start of the swing is too early to cancel")
    bee.anim="hit"
    f.tick(0.2)
    local retreat=f.moves[1]
    assert(retreat and retreat.x<0 and #f.strikes==1, "The witnessed hit immediately triggers a native retreat")
    f.player.tags.attack=false
    f.player.x,f.player.z=retreat.x,retreat.z
    bee.x,bee.z,bee.anim=retreat.x+1.4,retreat.z,"walk_loop"
    f.tick(0.45)
    assert(#f.strikes==2 and f.strikes[2].id==bee.GUID, "Repeat after the retreat and native cooldown")
end

-- Two merms close on the only landward turn after the long escape leg
-- reaches a peninsula. Grass is visible four units south of the shore.
for _,mode in ipairs({"clear","frog","blocked","unsafe","unrevealed"}) do
    local f=fixture(true)
    f.actor:control({bridge_id="fixture",owner_id="travel",intent="run"})
    local species=mode=="frog" and "frog" or "merm"
    f.add(species,-4,1)
    f.add(species,-8,0)
    f.blocked=function(x,z) return mode=="unrevealed" or math.abs(x)>0.3 or z>0 or z< -4.1 end
    f.obstructed=function() return mode=="blocked" end
    f.clearance=function()
        if mode=="unsafe" then return false,0,1,4 end
        return true,4,5,4
    end
    f.tick()
    assert(f.actor.encounter and f.actor.encounter.avoidance and #f.strikes==0)
    if mode=="clear" or mode=="frog" then
        local turn=f.moves[1]
        assert(turn and turn.z<=-2 and math.abs(turn.x)<0.3, "Turn inland before pursuers pin Wilson at the shoreline")
        f.player.x,f.player.z=turn.x,turn.z
        f.blocked=function(x,z) return z>=f.player.z end
        f.tick(0.5)
        assert(f.moves[2] and f.moves[2].z<turn.z, "Keep the inland heading after leaving the shore")
    else
        assert(#f.moves==0, "An inland turn still needs visible clear ground and mob clearance")
    end
end

-- Reproduce a pursuer vanishing while changing from a lantern to a torch.
for _,scenario in ipairs({"return","late","cleared","pair","safe","ignore","orphan","release","expired","stop","calm"}) do
    local f=fixture(true)
    G.TheWorld.HasTag=function(_, tag) return tag=="cave" end
    f.night,f.lighting,f.weapon=true,true,"hambat"
    local m=f.add("monkey",17.2)
    m.tags.nightmare=true
    f.actor:control({bridge_id="fixture",owner_id="travel",intent="run",keep_defense=true})
    f.tick()
    assert(f.light_checks==1 and #f.strikes==0)
    m.shown=false
    f.tick(0.04)
    assert(f.actor.encounter.phase=="reacquire" and #f.moves==0)
    if scenario=="late" then
        f.tick(3.05)
        assert(f.actor.encounter.avoidance and #f.moves>0)
    elseif scenario=="cleared" then m.target=nil
    elseif scenario=="pair" then f.add("monkey",5).tags.nightmare=true
    elseif scenario=="safe" or scenario=="ignore" then m.flag=scenario
    elseif scenario=="orphan" then f.actor:control({bridge_id="replacement",intent="release"})
    elseif scenario=="release" then f.actor:control({bridge_id="fixture",intent="release"})
    elseif scenario=="expired" then f.actor.encounter.deadline=f.time
    elseif scenario=="stop" then f.actor:control({bridge_id="fixture",owner_id="travel",intent="disengage"})
    elseif scenario=="calm" then m.tags.nightmare=false end
    m.shown,m.x=true,11.3
    f.tick(2.1)
    assert(#f.strikes==0 and not f.outcome)
    if scenario=="return" or scenario=="late" then
        assert(f.light_checks==2 and not f.actor.encounter.disengaging)
        f.lighting,m.x=false,3
        f.tick()
        m.anim="atk"
        f.tick()
        assert(f.actor.encounter.phase=="evade" and #f.moves>0)
        local retreat=f.moves[#f.moves]
        f.player.x,f.player.z=retreat.x,retreat.z
        f.tick(0.75)
        m.anim,m.x,m.z="idle",retreat.x+1.4,retreat.z
        f.tick()
        assert(#f.strikes==1 and f.strikes[1].id==m.GUID, "Bait and counter the returning single pursuer")
    else
        assert(f.light_checks==1, "Do not start combat lighting after "..scenario)
    end
end

do
    local f=fixture(true)
    G.TheWorld.HasTag=function(_, tag) return tag=="cave" end
    f.night,f.lighting=true,true
    local m=f.add("crawlinghorror",3)
    f.actor:control({bridge_id="fixture",owner_id="travel",intent="run"})
    f.tick()
    m.anim="atk"
    for _=1,9 do f.tick(1/30) end
    assert(#f.moves==1, "One committed shadow strike needs one escape route during light setup")
end

do
    local f=fixture(true)
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    f.night,f.lantern=true,true
    f.recenter={x=7,z=0,target_id="torch"}
    local m=f.add("crawlinghorror",3)
    m.anim="atk"
    f.actor:control({bridge_id="fixture",owner_id="travel",intent="run"})
    for _=1,8 do f.tick(1/30) end
    assert(#f.moves==1 and f.moves[1].x<0 and not f.actor.encounter.beefalo_recenter,
        "Never reverse a dodge into a committed strike to reach the dropped torch")
end

do
    local f=fixture(true)
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    f.night,f.lantern=true,true
    f.actor:control({bridge_id="fixture",owner_id="travel",intent="run"})
    f.add("crawlingnightmare",-4)
    f.tick()
    local second=f.add("crawlingnightmare",-6)
    local third=f.add("crawlingnightmare",-9)
    f.tick()
    assert(f.actor.encounter.beak_escape)
    second.x,third.x=-32,-33
    f.tick()
    f.tick(1.3)
    local e=f.actor.encounter
    assert(not e.beak_escape and e.avoidance and e.avoidance_prefabs.crawlingnightmare and not f.light_checks,
        "Keep the original passage under carried light after the wild group separates")
    assert(not e.avoidance_prefabs.terrorbeak and not e.avoidance_prefabs.crawlinghorror)
    for _,mob in ipairs(f.nearby) do mob.shown=false end
    f.player.x=40
    f.tick()
    f.tick(2.1)
    assert(f.outcome=="disengaged" and #f.strikes==0,"Walk clear instead of waiting for a departed shadow")
end

-- In a long chase Wilson may loop past a shadow's old position while
-- escaping a different pursuer. Only a new sighting can revive that risk.
for _,returns in ipairs({false,true}) do
    local f=fixture(true)
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    f.night,f.lantern=true,true
    f.actor:control({bridge_id="fixture",owner_id="travel",intent="run"})
    local lost=f.add("crawlingnightmare",-4)
    local other=f.add("crawlingnightmare",-7)
    f.tick()
    lost.shown=false
    f.player.x,other.x,other.target=30,16,nil
    f.tick(6)
    assert(f.actor.encounter.phase=="disengage","Keep an unseen threat inside the 35-unit boundary")
    other.target=f.player
    f.player.x,other.x=40,35
    f.tick(2)
    assert(f.actor.encounter.phase=="disengage","A second pursuer still owns movement")
    f.player.x,other.x,other.target=0,15,nil
    f.tick(8)
    local e=f.actor.encounter
    assert(e.phase=="clearance" and e.distance==15 and not e.opponents[lost.GUID].dead,
        "Walking past an old sighting must not resurrect a separated threat or count a kill")
    f.tick(1.8)
    assert(f.actor.encounter,"Do not skip the two-second guard")
    if returns then
        lost.shown=true
        f.tick(0.3)
        assert(e.phase=="disengage" and not e.clear_since and e.distance==4,
            "Renewed targeting cancels clearance")
        lost.shown=false
        f.tick(2.1)
        assert(e.phase=="disengage","A fresh nearby disappearance is protected again")
        f.player.x,other.x=40,25
        f.tick()
    end
    f.tick(2.1)
    assert(f.outcome=="disengaged" and #f.strikes==0)
end

for _,fast_pair in ipairs({false,true}) do
    local f=fixture(true)
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    f.night,f.lantern,f.goal=true,true,{x=24,z=0}
    f.add("terrorbeak",-6)
    local second=f.add(fast_pair and "terrorbeak" or "crawlinghorror",-9,2)
    local third=not fast_pair and f.add("crawlingnightmare",-12,-1)
    f.actor:control({bridge_id="fixture",owner_id="travel",intent="run"})
    f.tick()
    assert(not f.actor.encounter and #f.strikes==0, "Continue a clear walk away from a pursuing cave group")
    f.goal=nil
    f.tick(0.2)
    assert(f.actor.encounter.beak_escape and f.light_requested and f.moves[1].x>0 and #f.strikes==0,
        "Prepared armor and a weapon do not make a cave pack safe at the end of a walk")
    local trailer=third or second
    trailer.shown=false
    f.tick(1.5)
    assert(f.actor.encounter.beak_escape and #f.strikes==0, "A visibility gap cannot prove separation")
    trailer.shown,trailer.x=true,-21
    f.tick(1.4)
    assert(f.actor.encounter.beak_escape, "Do not lose a trailing wild shadow from the group count")
    trailer.x=-30
    f.tick()
    f.tick(1.3)
    assert(not f.actor.encounter.avoidance and f.actor.encounter.phase=="bait",
        "Confirm separation before returning to combat")
end

do
    local f=fixture()
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    f.add("bishop_nightmare",0,-9)
    f.add("crawlingnightmare",0,-14)
    -- A northbound escape must turn west at the cliff. At the next
    -- decision the eastward return would score higher on distance alone.
    f.blocked=function(x,z) return z>0.01 or x>0.01 or z< -0.01 and x> -23.99 end
    f.actor:control({bridge_id="fixture",owner_id="travel",intent="run"})
    f.tick()
    assert(f.moves[1].x< -11)
    f.player.x,f.player.z=f.moves[1].x,f.moves[1].z
    for _,mob in ipairs(f.nearby) do mob.x=-17 end
    f.tick(2)
    assert(f.moves[2].x< -23, "Keep the cliff turn instead of alternating between the same two landings")
    f.player.x,f.player.z=f.moves[2].x,f.moves[2].z
    f.blocked=function(x,z) return x< -24.01 or z>0.01 or z< -0.01 and x> -23.99 end
    f.tick(2)
    assert(f.moves[3].z< -7, "Turn a second corner when the original outward half-plane is blocked")
end

do
    local f=fixture()
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    f.add("spider_dropper",-6,-1)
    f.add("spider_dropper",-6,1)
    f.blocked=function(x,z) return math.abs(x)>.25 or z<0 end
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run"})
    f.tick()
    assert(f.moves[1] and f.moves[1].z>8)
    f.player.tags.moving=true
    f.player.x=.2
    f.tick(1/30)
    assert(#f.moves==1,"Keep the tangent after turning past a dropper web")
    f.player.x,f.player.z=0,f.moves[1].z
    f.goal={x=0,z=0}
    f.tick()
    assert(f.moves[#f.moves].z>f.player.z,"Avoid reversing into the droppers for the earlier waypoint")
end

-- World 6. A new pair dropped to the left after Wilson stepped onto
-- the edge of a web. The brick lane ahead was dry and the pack behind
-- closed in when the client stopped to turn around.
for _,mode in ipairs({"exit","dry_origin","more_web","unseen","short","blocked","no_dropper"}) do
    local f=fixture()
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    f.player.x,f.player.z=-321.5,724.49
    f.add("ruinsnightmare",-321.5,717.53)
    if mode~="no_dropper" then f.add("spider_dropper",-321.5,716.52) end
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run"})
    f.tick()
    local step=f.moves[1]
    assert(step and step.z>735)
    f.player.tags.moving=true
    f.player.x,f.player.z=-323.01,726.52
    if mode~="no_dropper" then
        f.add("spider_dropper",-326.92,729.73)
        f.add("spider_dropper",-328.45,730.32)
    end
    f.web_at=function(_,z)
        if mode=="unseen" and z>734 then return nil end
        if mode=="dry_origin" and z<727 then return false end
        return z<729 or mode=="more_web" and z>732 and z<734 or mode=="short" and z<736
    end
    f.webbed=function(_,z) return z>727 end
    f.clearance=function(_,_,_,_,z) return mode~="blocked" or z<730,4.2,7,5 end
    local stops=f.stops
    f.tick(0.4)
    if mode=="exit" then
        assert(f.stops==stops and #f.moves==1,"Keep running off the triggered web toward visible dry brick")
    else
        assert(f.stops~=stops or #f.moves>1,"No safe dry exit on the old leg: "..mode)
    end
end

-- Seven droppers at the end of a brick lane, relative to Wilson. The only
-- dry exit runs south. The short steps end alongside the second dropper.
for _,mode in ipairs({"dry","short","web","unseen","gap","ending","room","blocked","dark","mixed","single","surface"}) do
    local f=fixture()
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" and mode~="surface" end
    f.night,f.lantern,f.goal=true,mode~="dark",{x=0.36,z=-37}
    local positions={{2.78,0.56},{1.86,-3.23},{2.92,-2.97},{4.27,-1.66},{5.26,0.09},{6.03,1.16},{5.04,-5.16}}
    for i,pos in ipairs(positions) do
        if mode~="single" or i==2 then
            local m=f.add("spider_dropper",pos[1],pos[2])
            if mode=="short" and i==2 then m.z=-1 end
            if mode=="gap" and i==2 then m.x=0.4 end
        end
    end
    if mode=="ending" then f.add("spider_dropper",1,-8) end
    if mode=="mixed" then f.add("spider_hider",6,-3) end
    f.blocked=function(x,z) return not f.lantern or math.abs(x)>0.35 or z>=0 end
    f.obstructed=function(_,z) return mode=="blocked" and z< -5 end
    f.webbed=function(_,z,require_lit)
        return z< -5 and (mode=="web" or mode=="unseen" and require_lit)
    end
    f.room=function() return mode=="room" and 2 or 4 end
    -- On the straight strip the closest point is the spider's z clamped
    -- to the walked segment. Test the whole segment, including its origin.
    f.clearance=function(mobs,px,pz,x,z)
        assert(math.abs(x)<0.001 and z<pz)
        local safe,gap,ending,initial=true,math.huge,math.huge,math.huge
        for _,m in ipairs(mobs) do
            local start=math.sqrt(m.x^2+(m.z-pz)^2)
            local nearest=math.sqrt(m.x^2+(m.z-math.max(z,math.min(pz,m.z)))^2)
            if nearest+0.01<math.min(3,start) then safe=false end
            gap,initial=math.min(gap,nearest),math.min(initial,start)
            ending=math.min(ending,math.sqrt(m.x^2+(m.z-z)^2))
        end
        return safe,gap,ending,initial
    end
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run"})
    f.tick()
    assert(#f.strikes==0 and f.actor.encounter and f.actor.encounter.spider_escape)
    if mode=="dry" then
        assert(#f.moves==1 and f.moves[1].z== -8 and f.actor.encounter.escape_flank,
            "Take the dry dropper flank before the pack closes the lane")
        f.player.tags.moving=true
        f.tick(1/30)
        assert(#f.moves==1 and f.actor.encounter.dodge_z== -8)
        f.webbed=function(_,z) return z< -5 end
        f.tick(0.3)
        assert(not f.actor.encounter.dodge_z and #f.moves==1,"Recheck newly revealed creep during the flank")
    elseif mode=="short" then
        assert(#f.moves==1 and f.moves[1].z== -4,"Keep the shorter flank when it already clears the pack")
    else
        assert(#f.moves==0,"Unsafe extended dropper flank: "..mode)
    end
end

-- At a rim, nearest clearance grows on the only exit. A more distant
-- pursuer briefly gets closer. The same move must not engage another group.
for _,scenario in ipairs({"pursuing","near","bystander","web","gap","chair"}) do
    local f=fixture()
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    f.add("monkey",-1.5,-2.8).tags.nightmare=true
    f.add("monkey",1,scenario=="near" and -3.5 or -6.9).tags.nightmare=true
    if scenario=="bystander" then
        local third=f.add("monkey",1,-7.5)
        third.tags.nightmare,third.target=true,nil
    end
    f.blocked=function(x,z) return z>0.01 or scenario=="gap" and x>0 end
    f.obstructed=function(x) return scenario=="chair" and x>0 end
    f.webbed=function(x) return scenario=="web" and x>0 end
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run"})
    f.tick()
    assert(#f.strikes==0)
    if scenario=="pursuing" then
        assert(#f.moves==1 and f.moves[1].x==4 and f.moves[1].z==0,"Slide along the revealed rim away from the nearest pursuer")
        f.player.tags.moving=true
        f.player.x=.1
        f.tick(1/30)
        assert(#f.moves==1 and f.actor.encounter.dodge_x==4,"Keep checking the short leg under the same clearance rule")
    else
        assert(#f.moves==0,"Unsafe rim shortcut: "..scenario)
    end
end

for _,group in ipairs({false,true}) do
    local f=fixture()
    f.weapon="hambat"
    local monkey=f.add("monkey",3)
    monkey.tags.nightmare=true
    local partner=group and f.add("monkey",7)
    if partner then partner.tags.nightmare=true end
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run",keep_defense=true})
    f.tick()
    assert(#f.strikes==0 and f.actor.encounter.phase=="bait", "Bait the first shadow monkey swing")
    monkey.anim="atk"
    f.tick()
    assert(f.actor.encounter.phase=="evade" and #f.moves>0 and #f.strikes==0)
    local retreat=f.moves[#f.moves]
    f.player.x,f.player.z=retreat.x,retreat.z
    f.tick(0.75)
    monkey.anim,monkey.x,monkey.z="idle",retreat.x+1.4,retreat.z
    f.tick()
    assert(#f.strikes==1, "Counter after the dodge")
    for _=1,2 do
        f.player.tags.attack,monkey.anim=true,"hit"
        f.tick(0.12)
        f.player.tags.attack=false
        f.tick(0.32)
    end
    if group then
        assert(#f.strikes==2 and f.actor.encounter.phase=="bait", "Cap group pressure at two swings")
        partner.x,partner.z,partner.anim=f.player.x+3,f.player.z,"atk"
        f.tick()
        assert(f.actor.encounter.phase=="evade", "Dodge the partner's next commitment")
    else
        assert(#f.strikes==3, "Keep attacking the isolated shadow monkey after it enters hit stun")
    end
end

do
    local f=fixture()
    G.TheWorld.HasTag=function(_, tag) return tag=="cave" end
    local first, second=f.add("monkey",3,2),f.add("monkey",3,-2)
    first.tags.nightmare,second.tags.nightmare=true,true
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run"})
    f.tick()
    assert(f.actor.encounter.avoidance_prefabs.monkey and #f.strikes==0 and f.moves[1].x<0,
        "Move away from two pursuing cave shadow monkeys without taking a swing")
    second.shown=false
    f.tick()
    assert(not f.actor.encounter.avoidance and f.actor.encounter.target_id==first.GUID and #f.strikes==0,
        "Return to baiting once just one shadow monkey comes through the separation")
end

-- A crowd can follow Wilson as ordinary monkeys after dawn. Near followers
-- and old sightings inside the visibility radius used to sustain a retreat.
for _, mode in ipairs({"followers","missing","still_attacking","slurper_attack","new_threat"}) do
    local f=fixture()
    G.TheWorld.HasTag=function(_, tag) return tag=="cave" end
    G.TheWorld.state={nightmarephase="dawn"}
    local first, second=f.add("monkey",6,2),f.add("monkey",7,-2)
    first.tags.nightmare,second.tags.nightmare=true,true
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run"})
    f.tick()
    assert(f.actor.encounter.avoidance_prefabs.monkey)
    first.target,second.target=nil,nil
    first.tags.nightmare,second.tags.nightmare=false,false
    if mode=="missing" then
        second.shown=false
        f.tick()
        f.tick(2.1)
        assert(not f.outcome, "Keep distance until the calm phase is actually observed")
    end
    G.TheWorld.state.nightmarephase="calm"
    if mode=="still_attacking" then first.anim="atk";first.target=f.player end
    if mode=="slurper_attack" then
        local slurper=f.add("slurper",3)
        slurper.anim,slurper.frame="headslurp",16
    elseif mode=="new_threat" then
        f.add("crawlinghorror",3)
    end
    f.tick()
    f.tick(2.1)
    if mode=="still_attacking" or mode=="new_threat" or mode=="slurper_attack" then
        assert(not f.outcome,"A visible attack or another pursuer still owns the escape: "..mode)
    else
        assert(f.outcome=="disengaged" and #f.strikes==0,
            "Resume the expedition after the calm followers stop attacking: "..mode)
    end
end

do
    local f=fixture()
    G.TheWorld.HasTag=function(_, tag) return tag=="cave" end
    for _, z in ipairs({-2, 2}) do
        f.add("monkey",3,z).tags.nightmare=true
    end
    f.add("nightmarebeak",5,0)
    f.room=function(_,z) return z > 6 and 8 or 1 end
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run"})
    f.tick()
    local move=f.moves[1]
    assert(move and move.x < 0 and move.z > 6 and #f.strikes==0,
        "Take the open flank early while fleeing a shadow group beside a chasm")
end

do
    local f=fixture()
    G.TheWorld.HasTag=function(_, tag) return tag=="cave" end
    f.add("monkey",3,2).tags.nightmare=true
    f.add("monkey",3,-2).tags.nightmare=true
    f.fissures={{x=-8,z=0}}
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run"})
    f.tick()
    local move=f.moves[1]
    assert(move and move.x<0 and math.abs(move.z)>5,
        "Prefer a clear flank over running at an observed active fissure")
end

do
    local f=fixture()
    G.TheWorld.HasTag=function(_, tag) return tag=="cave" end
    f.add("monkey",3,2).tags.nightmare=true
    f.add("monkey",3,-2).tags.nightmare=true
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run"})
    f.tick()
    local initial=f.moves[#f.moves]
    assert(initial and initial.x^2+initial.z^2>25)
    f.webbed=function(x,z) return x^2+z^2>25 end
    f.tick(0.4)
    local step=f.moves[#f.moves]
    assert(step and step~=initial and not f.webbed(step.x,step.z),
        "Replan a newly webbed escape and take a short clear turn before entering it")
end

do
    local f=fixture()
    local original=f.add("crawlinghorror",3,0)
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run"})
    f.tick()
    f.actor.encounter.deadline=0.1
    f.tick()
    assert(f.actor.encounter.disengaging, "The original defense reached its time limit")
    original.shown=false
    local replacement=f.add("terrorbeak",4,0)
    f.tick()
    assert(f.actor.encounter.target_id==replacement.GUID and not f.actor.encounter.disengaging
        and f.actor.encounter.deadline>f.time, "An isolated new shadow has its own defense window")
end

do
    local f=fixture()
    local shadow=f.add("crawlinghorror",3,0)
    f.goal={x=-3,z=5}
    f.webbed=function(x,z) return math.abs(x)>5 or math.abs(z)>5 end
    f.start(shadow)
    f.actor.encounter.deadline=0.1
    f.tick()
    local step=f.moves[#f.moves]
    assert(step and step.x<0 and step.z>0 and not f.webbed(step.x,step.z),
        "Take the short dry escape toward the owned walk when longer routes cross visible webs")
end

do
    local f=fixture()
    local shadow=f.add("crawlinghorror",2)
    f.start(shadow)
    f.expect_fuel=true
    f.actor.encounter.work_lantern_id=418
    f.actor.encounter.herd_torch=419
    shadow.tags.isdead=true
    f.tick(); f.tick(2.5); f.tick(0.3)
    assert(f.light_to_recover==418 and not f.outcome and not f.fuel_recovery_started)
    f.recovered_light=418
    f.tick()
    assert(f.light_to_recover==419 and not f.outcome, "Keep control until the exact tossed torch is back in inventory")
    f.recovered_light=419
    f.tick()
    assert(f.fuel_recovery_started and not f.outcome,"Prioritize the fuel before releasing the shadow encounter")
    f.fuel_recovered=true
    f.tick(); assert(f.outcome=="killed")
end

for _,species in ipairs({"bunnyman","bat","spider_dropper","spider_hider","spider_spitter"}) do
    local f=fixture()
    local pursuer=f.add(species,3)
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run"})
    f.tick()
    local first=f.moves[1]
    assert(f.actor.encounter.avoidance and first and first.x<=-8 and f.light_requested and #f.strikes==0,
        "Run outward immediately without trying a weapon or waiting for the next strike")
    f.player.x=first.x
    f.tick()
    assert(f.moves[#f.moves].x<first.x and #f.strikes==0,"Keep running while the pursuer still targets Wilson")
    pursuer.target=nil
    f.player.x=-24
    f.tick(); f.tick(2.2)
    assert(f.outcome=="disengaged")
end

do
    local f=fixture()
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    local shadow=f.add("terrorbeak",4)
    f.add("slurper",-2)
    f.add("slurper",-4)
    f.start(shadow)
    f.tick()
    assert(f.actor.encounter.avoidance_prefabs.slurper, "Separate the pursuing Slurpers before fighting the shadow")
    f.player.x,shadow.x=24,28
    f.tick()
    assert(f.actor.encounter.avoidance_prefabs.slurper, "Confirm the Slurpers are still clear before resuming")
    f.tick(0.7)
    assert(not f.actor.encounter.avoidance and not f.actor.encounter.disengaging,
        "Two outdistanced Slurpers do not keep Wilson running from the remaining shadow")
end

do
    local f=fixture()
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    local bat=f.add("bat",-3)
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run"})
    f.goal={x=0,z=-8}
    f.tick()
    assert(not f.actor.encounter and #f.moves==0, "A pursuing cave bat leaves the active waypoint intact before movement replicates")
    bat.anim,bat.tags.attack="atk",true
    f.tick()
    local sidestep=f.moves[#f.moves]
    assert(f.actor.encounter.passage_only and not f.actor.encounter.avoidance and sidestep and sidestep.z<0
        and #f.strikes==0, "Dodge a cave bat's committed attack in the travel direction")
    bat.anim,bat.tags.attack="idle",nil
    f.tick()
    assert(f.outcome=="disengaged" and not f.actor.encounter, "Resume travel after the strike stops")
end

for _,species in ipairs({"bishop","knight","rook"}) do
    local f=fixture()
    local clockwork=f.add(species,9)
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run"})
    f.tick()
    assert(f.actor.encounter.avoidance and f.protected==1 and #f.strikes==0)
    assert(#f.moves>0 and f.moves[1].x<0, "Flee the actual pursuer before counterattacking")
    f.player.x=-18; clockwork.target=nil; f.tick(); f.tick(2.2)
    assert(f.outcome=="disengaged" and #f.strikes==0)
end

do
    local f=fixture()
    local frog=f.add("frog",10)
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run"})
    f.tick()
    local blocked=f.moves[#f.moves]
    assert(blocked and blocked.x<0 and math.abs(blocked.z)<0.001, "Start with the open-looking outward leg")
    f.tick(1.3)
    local escape=f.moves[#f.moves]
    assert(escape~=blocked and math.abs(escape.z)>1,
        "No observed movement forces a different escape bearing from the same spot")
    assert(f.actor.encounter.phase=="disengage" and #f.strikes==0)
    f.player.x,f.player.z=escape.x,escape.z
    frog.target=nil
    f.tick()
    f.tick(2.1)
    assert(f.outcome=="disengaged", "Release the escape after the actual chase clears")
end

do
    local f=fixture(true)
    local hound=f.add("hound",7)
    hound.flag="ignore"
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run"})
    f.tick()
    local leg=f.moves[1]
    assert(leg and leg.x<0)
    f.player.x,f.player.z=leg.x,leg.z
    hound.x,hound.z=leg.x+3,leg.z-3
    f.blocked=function(x,z)
        return x<leg.x+1 or z<leg.z+1 or (x-leg.x)^2+(z-leg.z)^2>17
    end
    f.tick()
    local exit=f.moves[2]
    assert(exit and exit.x>leg.x and exit.z>leg.z and #f.strikes==0,
        "After a completed leg exhausts outward headings, try a clear short turn")
end

do
    local f=fixture()
    local frog=f.add("frog",10)
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run"})
    f.pending_pack_range=2.5
    f.tick()
    assert(f.pack_range==2.5 and #f.moves==0,"A short clear backpack pickup starts before the escape leg")
    f.pending_pack_range=nil
    f.tick()
    assert(#f.moves>0,"Resume the escape when the backpack pickup settles")
    f.player.x=-6; frog.target=nil; f.tick()
    f.pending_pack_range=7
    f.tick(2.2)
    assert(f.pack_range==7 and not f.outcome,"Give the exact pack a short recovery window at encounter clearance")
    f.pending_pack_range=nil
    f.tick()
    assert(f.outcome=="disengaged")
end

do
    local f=fixture()
    local shadow=f.add("crawlinghorror",-3)
    f.blocked=function(x,z) return x<0 or x*x+z*z>17 end
    f.start(shadow)
    f.actor.encounter.disengaging=true
    f.tick()
    local step=f.moves[1]
    assert(step and step.x>0 and step.x*step.x+step.z*step.z<=17 and #f.strikes==0,
        "When pillars block long escape legs, take a short outward step")
end

do
    local f=fixture()
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    local first=f.add("slurper",-3)
    f.add("slurper",-6)
    first.anim,first.frame="headslurp",16
    f.webbed=function(x,z) return x>5 and math.abs(z)<5 end
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run"})
    f.tick()
    local step=f.moves[1]
    assert(step and step.x>0 and not f.webbed(step.x,step.z),
        "When separating Slurpers, favor a clear outward lane over the web ahead")
end

do
    local f=fixture()
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    f.add("crawlinghorror",-3)
    f.add("bishop_nightmare",-8)
    f.blocked=function(x,z) return x<0 or x*x+z*z>17 end
    f.actor:control({bridge_id="fixture",owner_id="expedition",intent="run"})
    f.tick()
    local e,step=f.actor.encounter,f.moves[1]
    assert(e.clockwork_escape and e.avoidance_prefabs.bishop_nightmare and #f.strikes==0,
        "The cave defender separates an engaged bishop and shadow before attacking")
    assert(step and step.x>0 and step.x*step.x+step.z*step.z<=17,
        "Use the short outward turn when the mixed encounter is beside a pillar")
end

for _,species in ipairs({"bishop_nightmare","knight_nightmare","rook_nightmare"}) do
    local f=fixture(true)
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    f.add(species,-7,4)
    f.blocked=function(x,z) return x>=0 or math.abs(z)>0.01 or x< -4.1 end
    f.actor:control({bridge_id="fixture",owner_id="travel",intent="run"})
    f.tick()
    assert(f.actor.encounter.clockwork_escape and #f.strikes==0 and f.moves[1] and f.moves[1].x< -1.9
        and not f.blocked(f.moves[1].x,f.moves[1].z),
        "An ignored clockwork at a cliff needs a short sideways exit even without shadows")
end

do
    local f=fixture(true)
    G.TheWorld.HasTag=function(_,tag) return tag=="cave" end
    f.goal,f.passing={x=2.8,z=0,avoid_webs=true},true
    f.actor:control({bridge_id="fixture",owner_id="maze",intent="run"})
    local shadow=f.add("crawlinghorror",10.5)
    f.tick()
    assert(not f.actor.encounter and #f.moves==0,"Finish the short checked leg with a distant pursuing crawler")
    shadow.x=6.8
    f.tick(0.2)
    assert(f.actor.encounter,"Take over defense as the shadow closes")
end
for _,gap in ipairs({10.5,4.5}) do
    local f=fixture()
    f.weapon="hambat"
    f.blocked=function(x) return x>0.25 end
    local shadow=f.add("crawlinghorror",gap)
    f.start(shadow)
    for tick=1,30 do f.tick(1/30) end
    assert(#f.moves==0 and #f.strikes==0 and f.actor.encounter.phase=="bait",
        "A blocked shadow approach must not request a dodge each tick")
    shadow.x=2
    f.tick(0.1)
    assert(#f.strikes==1 and #f.moves==0,"Strike when the shadow comes into the light")
end
for _,gap in ipairs({7.58,4.5}) do
    local f=fixture()
    f.weapon="hambat"
    local shadow=f.add("crawlinghorror",gap)
    f.webbed=function(x) return x>0.5 end
    f.start(shadow); f.tick()
    assert(#f.moves==0 and #f.strikes==0 and f.actor.encounter.phase=="bait",
        "Neither a long walk nor a buffered swing should pull Wilson across creep")
    shadow.x=2
    f.tick(0.1)
    assert(#f.strikes==1 and #f.moves==0,"Strike when the shadow comes within reach")
end
do
    local f=fixture()
    f.weapon="hambat"
    local shadow=f.add("crawlinghorror",7.58)
    f.webbed=function(x) return x>5.6 end
    f.start(shadow); f.tick()
    assert(#f.moves==1 and f.moves[1].x>5 and f.moves[1].x<5.6,
        "Walk only to dry melee range when the shadow stands on the web")
end
do
    local f=fixture()
    local shadow=f.add("terrorbeak",2.4)
    f.webbed=function(x) return x<0 end
    f.start(shadow); f.tick()
    assert(#f.moves==0 and #f.strikes==0,"Avoid backing onto a web during bait")
    shadow.anim="atk_pre"; f.tick(0.2)
    assert(#f.moves>0 and f.moves[1].x>=0,"Keep a dry dodge available when it commits")
end
for _,species in ipairs({"crawlinghorror","terrorbeak","crawlingnightmare","nightmarebeak"}) do
    local f=fixture()
    local m=f.add(species,3.2)
    f.start(m); f.tick()
    assert(#f.strikes==0, "Without a readable axe, bait before swinging")
    m.anim="atk_pre"; f.tick()
    assert(#f.moves>0 and #f.strikes==0)
    local dodge=f.moves[#f.moves]; f.player.x,f.player.z=dodge.x,dodge.z
    m.anim="atk"; f.tick(0.4)
    assert(#f.strikes==0)
    m.anim="idle"; f.tick(0.3)
    f.player.x,f.player.z=m.x-1.8,m.z
    f.tick(0.1)
    assert(#f.strikes==1 and f.strikes[1].id==m.GUID,"One counter after a visible miss")
    m.anim="disappear"; f.tick()
    m.shown=false; f.tick(0.5)
    local walks=#f.moves
    f.tick(0.5)
    assert(#f.moves==walks and #f.strikes==1 and not f.outcome,"Never chase the old position or claim a kill")
    m.x,m.shown,m.anim=9,true,"appear"; f.tick()
    m.anim="idle"; f.tick()
    assert(#f.strikes==1 and f.actor.encounter.target_id==m.GUID)
    m.tags.isdead=true; f.tick(); f.tick(2.1)
    assert(f.outcome=="killed")
end
do
    local f=fixture()
    f.weapon="hambat"
    local shadow=f.add("crawlinghorror",2)
    shadow.anim="appear"; shadow.targetable=false
    f.start(shadow); f.tick()
    assert(#f.strikes==0,"A materializing model must first become a valid native target")
    shadow.targetable=true
    f.tick(0.2)
    assert(#f.strikes==1 and f.strikes[1].id==shadow.GUID and #f.moves==0,
        "Take the in-reach native opener during materialization before repositioning: strikes="..
            #f.strikes.." moves="..#f.moves.." phase="..f.actor.encounter.phase)
end

for _,species in ipairs({"crawlinghorror","terrorbeak"}) do
    local f=fixture()
    f.axe_percent=100
    local old=f.add(species,6)
    local close=f.add(species,3.9)
    close.target=nil
    f.start(old); f.tick()
    assert(#f.strikes==1 and f.strikes[1].id==close.GUID,"Pre-attack the nearer approaching shadow through native targeting")
    assert(f.actor.encounter.observed_swings==0 and not f.outcome)
    local stops=f.stops
    f.player.tags.attack=true
    close.anim="atk_pre"; f.tick(0.06)
    assert(#f.moves==0 and f.stops==stops,"Do not cancel a just-started viable swing before the impact receipt")
    f.axe_percent=99; f.tick(0.04)
    assert(#f.moves==1 and f.stops>stops and f.actor.encounter.registered_axe_uses==1,"Dodge once the observed swing registers")
    f.player.tags.attack=nil
    close.anim,close.x="disappear",1.0
    old.x=2.7; f.tick(0.7)
    assert(f.actor.encounter.target_id==old.GUID and not f.outcome,"Hand off while the nearer silhouette blinks")
    assert(f.strikes[#f.strikes].id==old.GUID,"Hit the live alternate instead of chasing the blink")
end
do
    local f=fixture()
    f.axe_percent=90
    local blocked=f.add("terrorbeak",0,3)
    f.blocked=function(x,z) return z>0.2 end
    local harmless=f.add("crawlinghorror",1)
    harmless.target,harmless.hostile=nil,false
    f.add("crawlinghorror",2).targetable=false
    local clear=f.add("crawlinghorror",-4)
    f.start(blocked); f.tick()
    assert(#f.strikes==1 and f.strikes[1].id==clear.GUID,"Select an attackable hostile on a reachable route")
end
do
    local f=fixture()
    f.axe_percent=100
    local beak=f.add("terrorbeak",4.8)
    f.add("crawlinghorror",6)
    f.start(beak); f.tick()
    assert(#f.strikes==1 and f.strikes[1].id==beak.GUID)
    beak.x,beak.anim=3.05,"atk_pre"
    f.player.tags.attack=true; f.tick(0.17)
    assert(#f.moves==1 and not f.actor.encounter.registered_axe_uses,
        "Leave on coincident swing and close-range windup when the axe debit can arrive too late to dodge")
    f.player.tags.attack=nil
    f.axe_percent=99; f.tick(0.3)
    assert(f.actor.encounter.registered_axe_uses==1,"Confirm the opening hit during the ongoing dodge")
end
do
    local f=fixture()
    f.axe_percent=90
    local one=f.add("terrorbeak",3.6)
    f.start(one); f.tick()
    f.player.tags.attack=true; one.anim="atk_pre"; one.frame=14
    f.tick(0.1)
    assert(#f.moves>0 and not f.actor.encounter.registered_axe_uses,"An imminent strike wins when the axe use is unconfirmed")
    local alternate=f.add("crawlinghorror",2)
    local stops=f.stops
    f.player.tags.attack=nil
    f.axe_percent=89; f.tick(0.03)
    assert(f.actor.encounter.registered_axe_uses==1 and f.actor:snapshot().encounter.axe_receipts_trusted,
        "An observed debit before another attack identifies the interrupted opener")
    assert(f.stops==stops and f.actor.encounter.target_id==one.GUID,
        "A closer shadow cannot stop the active dodge before the strike clears")
    one.anim,one.x="disappear",8; f.tick(0.5)
    assert(f.strikes[#f.strikes].id==alternate.GUID and f.actor.encounter.shadow_opening,
        "Return immediately to a closer target once the strike clears and its predecessor's receipt has settled")
end
do
    local f=fixture()
    f.axe_percent=90
    local one=f.add("terrorbeak",3.6)
    f.start(one); f.tick()
    f.player.tags.attack=true; one.anim="atk_pre"; one.frame=14; f.tick(0.1)
    f.player.tags.attack=nil; one.anim="idle"; f.tick(0.6)
    assert(#f.strikes==2 and not f.actor:snapshot().encounter.axe_receipts_trusted)
    f.axe_percent=89; f.tick(0.1)
    assert(not f.actor.encounter.registered_axe_uses,"Never credit a late debit across two possible swings")
    f.player.tags.attack=true; f.tick(0.1)
    f.player.tags.attack=nil; one.anim="disappear"; f.tick(0.1)
    one.shown=false
    local alternate=f.add("crawlinghorror",4.5); f.tick(0.5)
    assert(#f.strikes==3 and f.strikes[3].id==alternate.GUID and f.actor.encounter.shadow_opening,
        "An ambiguous debit still permits a native opener on the next reachable shadow")
    local moves=#f.moves
    f.player.tags.attack=true; alternate.anim="atk_pre"; f.tick(0.03)
    assert(#f.moves==moves, "An uncredited opener waits when the remaining strike window is safe")
    f.tick(0.28)
    assert(#f.moves==moves+1 and not f.actor.encounter.pending_shadow_use,
        "The move after the release window does not create a durability receipt")
    f.axe_percent=88; f.tick(0.1)
    assert(not f.actor.encounter.registered_axe_uses and not f.actor:snapshot().encounter.axe_receipts_trusted,
        "Later axe changes cannot create a receipt for an ambiguous opener")
end
do
    local f=fixture()
    local r=f.add("rook_nightmare",1.6)
    f.start(r); r.anim="atk"; f.tick()
    assert(#f.strikes==1 and f.strikes[1].held and #f.moves==0,"Fight a lone rook beside it")
end
do
    local f=fixture()
    local r=f.add("rook",-6)
    local k=f.add("knight",-3)
    local b=f.add("bishop",1.5)
    f.start(k); f.tick()
    assert(f.actor.encounter.target_id==b.GUID,"The bishop is first in an engaged clockwork pack")
    assert(#f.moves==0 and #f.strikes==1 and f.strikes[1].id==b.GUID,"Spend an in-range opening attacking the bishop")
    local marker=f.add("bishop_targeting_fx",0); marker.target=nil
    b.anim="atk2_pre"; f.tick(0.5)
    local step=f.moves[#f.moves]
    assert(#f.moves==1 and math.sqrt(step.x^2+step.z^2)>3.4 and #f.strikes==1,"Leave the actual aimed area")
    local side=f.actor.encounter.cast_side
    f.player.x,f.player.z=step.x*0.6,step.z*0.6
    marker.x,marker.z=f.player.x,f.player.z
    b.anim="atk2_loop"; f.tick(0.4)
    assert(f.actor.encounter.cast_side==side and #f.moves==2,"A tracking reticle must not reverse the chosen orbit")
end
do
    local f=fixture()
    f.add("rook",-7)
    local b=f.add("bishop",4)
    f.start(b); f.tick()
    local step=f.moves[1]
    assert(#f.moves==1 and math.abs(step.x-1.9)<0.02 and math.abs(step.z)<0.02 and #f.strikes==0,
        "An idle rook leaves the near melee edge open")
    f.player.x=step.x+0.02; f.tick(0.45)
    assert(#f.strikes==1 and f.strikes[1].id==b.GUID,"Attack immediately upon reaching the bishop on the near side")
end
do
    local f=fixture()
    local b=f.add("bishop",1.8)
    local k=f.add("knight",0,3)
    f.start(b); f.tick()
    k.anim="atk"; f.tick(0.1)
    local step=f.moves[#f.moves]
    assert(step.z<0 and #f.strikes==1,"Dodge away from the striking knight while focusing the bishop")
end
do
    local f=fixture()
    local one=f.add("crawlinghorror",3,0)
    local two=f.add("terrorbeak",-3,0)
    f.start(one); f.tick()
    two.anim="atk_pre"; f.tick()
    local step=f.moves[#f.moves]
    assert(step.x>0 and #f.strikes==0,"The non-target shadow's swing sets the escape direction")
end
do
    local f=fixture()
    local b=f.add("bishop",1.8)
    local k=f.add("knight",4.2)
    f.start(b); f.tick()
    f.player.tags.attack=true; f.tick(0.1); f.player.tags.attack=nil
    b.tags.isdead=true
    k.anim="taunt"; k.frame=0; f.tick(0.6)
    local approach=f.moves[#f.moves]
    assert(approach and approach.x>0 and k.x-approach.x>1.8,"After the bishop falls, stop at the knight's melee edge")
    f.player.x,f.player.z=approach.x,approach.z
    k.frame=11; f.tick(0.4)
    assert(f.strikes[#f.strikes].id==k.GUID,"Land the early taunt opening from melee range")
    f.player.tags.attack=true; f.tick(0.1); f.player.tags.attack=nil
    local swings=#f.strikes
    k.frame=40; f.tick(0.5)
    assert(#f.strikes==swings and f.moves[#f.moves].x<f.player.x,"Widen for the possible counter during the interruptible taunt")
end

-- The last knight is stationary through frame 14 and recovers until at least
-- frame 28. Re-enter as soon as its visible strike is past, then obtain an
-- independent durability debit for each swing before returning to bait.
do
    local f=fixture(); f.axe_percent=100
    local k=f.add("knight_nightmare",3.4); k.anim="atk"
    f.start(k); f.tick()
    assert(#f.moves==1 and #f.strikes==0)
    f.player.x=-0.64; k.frame=14; f.tick(14/30)
    assert(#f.strikes==0,"Do not counter into the knight's damage frame")
    k.frame=15; f.tick(1/30)
    assert(#f.strikes==1 and f.strikes[1].id==k.GUID,"Target the recovering knight directly from the dodge endpoint")
    f.player.x=k.x-1.85; f.player.tags.attack=true
    f.player.anim,f.player.frame="atk",2; k.frame=21; f.tick(0.2)
    assert(#f.strikes==1,"An axe animation cannot establish the first hit")
    f.axe_percent=99; f.player.frame=8; k.anim="hit"; f.tick(0.2)
    assert(#f.strikes==2 and f.strikes[2].held and f.strikes[2].id==k.GUID,
        "Chain exactly one native attack against the same knight after the first axe use")
    f.tick(0.1)
    assert(f.actor.encounter.observed_swings==1 and f.actor.encounter.registered_axe_uses==1)
    f.player.tags.attack=nil; f.tick(0.05)
    local releases=f.releases or 0
    f.player.tags.attack=true; f.player.frame=9; k.anim="idle"; f.tick(0.15)
    assert(f.releases>releases,"Release the attack key at the visible start of the second swing")
    f.axe_percent=98; f.player.frame=8; f.tick(0.2)
    f.player.tags.attack=nil; f.tick()
    assert(f.actor.encounter.registered_axe_uses==2 and #f.strikes==2,"Two independent debits finish this counter cycle")
end
do
    local f=fixture(); f.axe_percent=90
    local k=f.add("knight",2); k.anim="atk"
    f.start(k); f.tick()
    k.anim="idle"; f.tick(1.38)
    assert(#f.strikes==1,"A late recovery can still fit one short-range swing")
    f.player.tags.attack=true; f.player.anim="atk"; f.tick(0.1)
    f.axe_percent=89; f.tick(0.25)
    assert(f.actor.encounter.registered_axe_uses==1 and #f.strikes==1,
        "Decline the followup if its recovery and exit no longer fit before the next frame-14 strike")
end
do
    local f=fixture(); f.axe_percent=100
    local k=f.add("knight",3.8); k.anim="atk"
    f.add("knight",6)
    f.start(k); f.tick()
    k.frame=15; f.tick(15/30)
    assert(#f.strikes==0 and not f.actor.encounter.knight_swing,
        "An unresolved second opponent keeps the ordinary mixed encounter rules")
end

do
    local f=fixture()
    local k=f.add("knight_nightmare",3.5)
    f.start(k); f.tick()
    assert(#f.moves==1 and #f.strikes==0,"Close inside range before swinging at a retreating knight")
    k.x,k.anim=1.7,"taunt"; f.tick(0.5)
    assert(#f.strikes==1,"A real taunt is a free swing")
    k.anim="atk"; f.tick(0.1)
    assert(#f.moves==2 and #f.strikes==1,"Dodge the actual knight windup")
end
do
    -- Once the bishop releases its shot, Wilson can attack on the opposite
    -- shoulder while the blast is still active. Knight/rook threats supersede it.
    local f=fixture()
    local b=f.add("bishop",1.7)
    local marker=f.add("bishop_targeting_fx",-0.5); marker.target=nil
    b.anim="atk2_pre"; f.start(b); f.tick()
    assert(#f.strikes==0 and #f.moves>0,"Move while the bishop is aiming")
    marker.anim="reticule_pst"
    local blast=f.add("bishop_charge2_fx",-0.5); blast.target=nil
    b.anim,b.frame,blast.frame="atk2_pst",5,4
    f.tick(0.4)
    assert(#f.strikes==0,"A fixed blast covering Wilson still prevents an attack")
    f.player.x=3.5
    f.tick(0.5)
    assert(#f.strikes==1 and f.strikes[1].held and f.strikes[1].id==b.GUID,
        "Make an actual held melee attack during the safe side of the release animation")
    local k=f.add("knight",3.5,2.1)
    k.anim="atk"; f.tick(0.1)
    assert(#f.strikes==1 and f.moves[#f.moves].z<0,"A secondary knight's windup takes priority during bishop recovery")
end
do
    local f=fixture()
    local b=f.add("bishop",1.65)
    local r=f.add("rook",-4)
    local fx=f.add("bishop_charge2_fx",0); fx.target=nil; fx.frame=21
    b.anim,b.frame="atk2_pst",23
    f.start(b); f.tick()
    assert(#f.strikes==1 and f.strikes[1].held,"An expired damaging effect is already a melee opening")
    r.anim="atk"; f.tick(0.5)
    assert(#f.strikes==1 and #f.moves>0,"A real charge lane overrides a safe bishop opening")
end

do
    local f=fixture()
    local b=f.add("bishop",1.7)
    local k=f.add("knight",0,2.8)
    local fx=f.add("bishop_charge2_fx",-3.25,-1.35); fx.target=nil
    b.anim,b.frame,fx.frame="atk2_pst",3,2
    f.start(b); f.tick()
    assert(#f.strikes==1,"Take the safe opening before a knight commits")
    k.anim="atk"; f.tick(0.05)
    local step=f.moves[#f.moves]
    assert(step,"A new knight windup interrupts the held attack")
    local length=math.sqrt(step.x^2+step.z^2)
    local ux,uz=step.x/length,step.z/length
    local impact=6*(14/30-0.12)
    local knight_gap=math.sqrt((ux*impact-k.x)^2+(uz*impact-k.z)^2)
    local nearest=math.max(0,math.min(6*(18-fx.frame)/30,fx.x*ux+fx.z*uz))
    local blast_gap=math.sqrt((ux*nearest-fx.x)^2+(uz*nearest-fx.z)^2)
    assert(knight_gap>=3.7 and blast_gap>=2.85,
        "The same stride clears the knight at impact and never crosses the active fixed blast")
    k.anim,b.anim,fx.frame="idle","idle",22
    f.tick(0.5)
    assert(#f.strikes==2,"Resume actual axe swings when the two commitments expire")
end
do
    local f=fixture()
    local b=f.add("bishop",1.6)
    local k=f.add("knight",0,3)
    local marker=f.add("bishop_targeting_fx",0); marker.target=nil
    b.anim="atk2_loop"; f.start(b); f.tick()
    local first=f.moves[1]
    assert(first and #f.strikes==0,"An aiming bishop already requested a walk")
    local dist=math.sqrt(first.x^2+first.z^2)
    k.x,k.z,k.anim=first.x/dist*3,first.z/dist*3,"atk"
    f.player.tags.moving=true
    f.tick(0.03)
    local next_step=f.moves[2]
    assert(next_step and next_step.x*k.x+next_step.z*k.z<0,
        "A new knight windup can redirect a live cast dodge before its usual walk retry")
end

do
    local f=fixture()
    local b=f.add("bishop",1.7)
    local r=f.add("rook",-5)
    local k=f.add("knight",0,2.15)
    local blast=f.add("bishop_charge2_fx",-2.8,-2.8); blast.target=nil; blast.frame=1
    f.start(b); f.tick()
    assert(#f.moves==0 and #f.strikes==1,"A passive rook in the apparent line does not displace a melee attack")
    r.anim="atk"; f.tick(.04)
    local step=f.moves[1]
    assert(step and not f.moves[2] and step.z<0,"A crossing rook sends Wilson to the unoccupied side")
    local function path_gap(m,stride)
        local length=math.sqrt(step.x^2+step.z^2)
        local ux,uz=step.x/length,step.z/length
        local along=math.max(0,math.min(stride or length,m.x*ux+m.z*uz))
        return math.sqrt((ux*along-m.x)^2+(uz*along-m.z)^2)
    end
    assert(path_gap(k)>=2 and path_gap(r)>=2 and path_gap(blast,6*(18-blast.frame)/30)>=2.85,
        "The whole crossing stride clears the knight's body, the rook and the active blast")
    local trace=f.actor.trace[#f.actor.trace]
    assert(trace.event=="rook_screen" and trace.rook_lane,"Record the actual incoming charge")
end
do
    -- Relative positions from the third bishop hit in the Windows pair.
    -- Turning straight away from the knight here runs into the aiming marker.
    local f=fixture()
    local b=f.add("bishop",-1.4,-1)
    local k=f.add("knight",-1.61,-3.04)
    local marker=f.add("bishop_targeting_fx",0.42,1.38); marker.target=nil
    b.anim="atk2_pre"; f.start(b); f.tick()
    b.anim,k.anim="atk2_loop","atk"
    f.tick(0.51)
    local step=f.moves[#f.moves]
    local length=math.sqrt(step.x^2+step.z^2)
    local function gap(m,stride)
        return math.sqrt((step.x*stride/length-m.x)^2+(step.z*stride/length-m.z)^2)
    end
    assert(gap(k,6*(14/30-0.12))>=3.7 and gap(marker,6*(1-0.51-0.10))>=2.85,
        "Clear both the tracking marker at release and the knight at its earlier impact")
    assert(#f.strikes==0,"Keep the native dodge active through overlapping windups")
end
do
    local f=fixture()
    local b=f.add("bishop",7)
    local k=f.add("knight",3.2)
    f.add("rook",-6)
    f.start(b); f.tick()
    local step=f.moves[1]
    assert(step and math.abs(step.z)>1 and step.x>0,"Approach the near melee side around a blocking knight")
end

do
    -- Preserve a valid native walk across updates within the same cast. A
    -- tracking reticle that reaches the destination invalidates that walk.
    local f=fixture()
    local b=f.add("bishop",1.7)
    local marker=f.add("bishop_targeting_fx",0); marker.target=nil
    b.anim="atk2_pre"; f.start(b); f.tick()
    local first=f.moves[1]
    assert(first and #f.strikes==0)
    f.player.x,f.player.z=first.x*0.1,first.z*0.1
    marker.x,marker.z=f.player.x,f.player.z
    b.anim="atk2_loop"; f.player.tags.moving=true; f.tick(0.45)
    assert(#f.moves==1 and #f.strikes==0,
        "Keep walking to a clear destination without restarting a safe dodge")
    marker.x,marker.z=first.x,first.z
    f.tick(0.45)
    assert(#f.moves==2 and #f.strikes==0,"Redirect when the actual reticle reaches the planned destination")
end
do
    local f=fixture()
    local b=f.add("bishop",1.7)
    local marker=f.add("bishop_targeting_fx",4); marker.target=nil
    b.anim="atk2_loop"; f.start(b); f.tick()
    marker.anim="reticule_pst"; b.anim,b.frame="atk2_pst",2; f.tick(0.5)
    assert(#f.strikes==1 and f.strikes[1].held,"A distant last marker leaves a clear native melee attack")
    local fx=f.add("bishop_charge2_fx",0.4); fx.target=nil; fx.frame=1
    f.tick(0.5)
    assert(#f.strikes==1 and #f.moves>=2,"A visible fixed burst near Wilson changes the safe action")
    f.player.x=3.5; b.frame,fx.frame=22,21; f.tick(0.5)
    assert(#f.strikes==2 and f.strikes[2].held,"Press the selected bishop once the burst has expired")
end
