-- Exercise the client encounter loop with independently driven animation,
-- position, targetability, and death updates. Actions never move the fixtures.
local G = TEST_CONTEXT.G
local env = {GLOBAL=G}
assert(load(DST_COMBAT_SOURCE, "@combat", "t", env))()
local function fixture()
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
        InCooldown=function() return false end, CanTarget=function(_,m) return m.targetable~=false end}
    p.components={playercontroller={IsBusy=function() return false end}}
    G.ThePlayer,G.TheWorld=p,{}
    local function noop() end
    local actor=env.DST_MCP_Combat({
        now=function() return f.time end, lifecycle=function() return "in_game" end, paused=function() return false end,
        world_phase=function() return "day" end, nearby=function() return f.nearby end,
        visible=function(m) return m.shown end, stop=function() f.stops=(f.stops or 0)+1 end, sync=noop, safety=noop, release_attack=function() f.releases=(f.releases or 0)+1 end,
        supported=function() return true end, ground=function(_,_,x,z) return not f.blocked or not f.blocked(x,z) end, lights=function() return {} end,
        obstacle_clearance=function(_,entity) return entity.clearance end,
        clearance=function(mobs,px,pz,x,z)
            local gap=math.huge
            for _,m in ipairs(mobs) do gap=math.min(gap,math.sqrt((x-m.x)^2+(z-m.z)^2)) end
            return true,gap,gap
        end,
        move=function(x,z) f.moves[#f.moves+1]={x=x,z=z} end,
        weapon=function() return {GUID=42,prefab="axe"},true end,
        axe_state=function() return f.axe_percent and {id=42,percent=f.axe_percent} end,
        attack=function(m) f.strikes[#f.strikes+1]={id=m.GUID} end,
        attack_held=function(m) f.strikes[#f.strikes+1]={id=m.GUID,held=true} end,
        complete=function(_,outcome) f.outcome=outcome end,
    })
    f.add=function(prefab,x,z)
        local m=unit(100+#f.nearby,prefab,x,z or 0)
        m.target=p
        f.nearby[#f.nearby+1]=m
        return m
    end
    f.start=function(m)
        actor:control({bridge_id="fixture",owner_id="trial",intent="run"})
        actor:begin({id="trial",target_id=m.GUID,deadline=180},m)
    end
    f.tick=function(seconds) f.time=f.time+(seconds or 0.1); actor:update() end
    f.player,f.actor=p,actor
    return f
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
    assert(#f.moves==moves+1 and not f.actor.encounter.pending_shadow_use,
        "An uncredited opener dodges at the first windup even with a full windup remaining")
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
    local melee,burst=gap(k,6*(14/30-0.12)),gap(marker,6*(1-0.51-0.10))
    assert(melee>=3.7 and burst>=2.85,string.format(
        "Clear both the tracking marker at release and the knight at its earlier impact (%.2f melee, %.2f burst)",melee,burst))
    assert(#f.strikes==0,"Keep the native dodge active through overlapping windups")
end
do
    local f=fixture()
    local b=f.add("bishop",1.6)
    local r=f.add("rook",-5.2,4.5)
    f.start(b); f.tick()
    r.anim="atk_pre"; f.tick(0.05)
    r.anim="paw_loop"; f.tick(0.5)
    assert(#f.moves==0,"Continue attacking when the visible charge will pass wide")
    r.z=0; f.tick(0.03)
    local step=f.moves[1]
    assert(step and math.abs(step.z)>3 and r.anim=="paw_loop",
        "Use the rook's settled pawing direction to clear a five-unit charge before it starts running")
end
do
    local f=fixture()
    local b=f.add("bishop",1.6)
    local marker=f.add("bishop_targeting_fx",0); marker.target=nil
    local shadow=f.add("terrorbeak",0,3)
    b.anim="atk2_pre"; f.start(b); f.tick()
    local first=f.moves[#f.moves]
    local length=math.sqrt(first.x^2+first.z^2)
    shadow.x,shadow.z=3*first.x/length,3*first.z/length
    shadow.anim="atk_pre"; f.tick(0.06)
    local next=f.moves[#f.moves]
    assert(next.x*shadow.x+next.z*shadow.z<0,
        "A shadow's visible windup can still redirect a bishop dodge, using its own strike clock")
end
do
    local f=fixture()
    local b=f.add("bishop",0.78,-0.94)
    f.add("knight",3.54,1.29)
    b.anim="atk2_pre"; f.start(b); f.tick()
    local first=f.moves[1]
    local size=math.sqrt(first.x^2+first.z^2)
    local tree=f.add("twiggytree",1.04*first.x/size,1.04*first.z/size)
    tree.target,tree.tags.blocker,tree.clearance=nil,true,0.75
    f.player.tags.moving=true
    f.tick(0.40)
    local step=f.moves[2]
    assert(step,"A moving animation cannot certify a dodge through a visible trunk")
    local length=math.sqrt(step.x^2+step.z^2)
    local ux,uz=step.x/length,step.z/length
    local along=math.max(0,math.min(length,tree.x*ux+tree.z*uz))
    assert(math.sqrt((ux*along-tree.x)^2+(uz*along-tree.z)^2)>=0.89,
        "The replacement dodge clears the trunk along the entire native walk")
end
do
    local f=fixture()
    local b=f.add("bishop",1.45)
    b.anim="atk2_pre"; f.start(b); f.tick()
    local warning=f.actor.trace[#f.actor.trace]
    assert(warning.event=="bishop_dodge" and warning.warning_source=="cast_origin"
        and math.abs(warning.warning_x+1.55)<0.01 and math.abs(warning.warning_z)<0.01,
        "At melee range, start the dodge from the bishop's three-unit aiming ring before the marker renders")
end
do
    local f=fixture()
    local b=f.add("bishop",1.15,0.62)
    local k=f.add("knight",1.65,3.92)
    k.anim="walk_loop"; b.anim="atk2_pre"
    f.start(b); f.tick()
    local step=f.moves[1]
    local length=math.sqrt(step.x^2+step.z^2)
    -- The returning knight reached this relative position before its strike
    -- in the 20-unit trial. A late reversal cost a knight hit and a blast.
    local dx,dz=step.x/length*2.8-1.12,step.z/length*2.8-2.74
    assert(math.sqrt(dx^2+dz^2)>=3.9,"The first cast stride must leave room for the approaching knight")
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
