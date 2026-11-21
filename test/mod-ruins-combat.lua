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
        m.HostileToPlayerTest=function() return true end
        m.replica.combat={GetTarget=function() return m.target end}
        G.Ents[id]=m
        return m
    end
    G.Ents={}
    local p=unit(10,"wilson",0,0)
    p.GetDistanceSqToInst=function(_,other) return (other.x-p.x)^2+(other.z-p.z)^2 end
    p.replica.health={GetCurrent=function() return 150 end}
    p.replica.combat={GetAttackRangeWithWeapon=function() return 2 end, MinAttackPeriod=function() return 0.4 end, InCooldown=function() return false end}
    p.components={playercontroller={IsBusy=function() return false end}}
    G.ThePlayer,G.TheWorld=p,{}
    local function noop() end
    local actor=env.DST_MCP_Combat({
        now=function() return f.time end, lifecycle=function() return "in_game" end, paused=function() return false end,
        world_phase=function() return "day" end, nearby=function() return f.nearby end,
        visible=function(m) return m.shown end, stop=noop, sync=noop, safety=noop, release_attack=noop,
        supported=function() return true end, ground=function() return true end, lights=function() return {} end,
        clearance=function(mobs,px,pz,x,z)
            local gap=math.huge
            for _,m in ipairs(mobs) do gap=math.min(gap,math.sqrt((x-m.x)^2+(z-m.z)^2)) end
            return true,gap,gap
        end,
        move=function(x,z) f.moves[#f.moves+1]={x=x,z=z} end,
        weapon=function() return {GUID=42,prefab="axe"},true end, axe_state=noop,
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
    assert(#f.strikes==0, "Shadow opener must bait")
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
    assert(#f.moves==1 and f.moves[1].x>0 and #f.strikes==0,"An out-of-range approach screens the rook behind the bishop")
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
    local k=f.add("knight_nightmare",3.5)
    f.start(k); f.tick()
    assert(#f.moves==1 and #f.strikes==0,"Close inside range before swinging at a retreating knight")
    k.x,k.anim=1.7,"taunt"; f.tick(0.5)
    assert(#f.strikes==1,"A real taunt is a free swing")
    k.anim="atk"; f.tick(0.1)
    assert(#f.moves==2 and #f.strikes==1,"Dodge the actual knight windup")
end
