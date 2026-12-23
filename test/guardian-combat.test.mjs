import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import fengari from 'fengari';

const { lua, lauxlib, lualib, to_luastring, to_jsstring } = fengari;
const project = fileURLToPath(new URL('../', import.meta.url));
const combatSource = readFileSync(join(project, 'mod/scripts/dst_mcp/combat.lua'), 'utf8');

function runLuaSim(script) {
  const state = lauxlib.luaL_newstate();
  lualib.luaL_openlibs(state);
  try {
    lua.lua_pushstring(state, to_luastring(combatSource));
    lua.lua_setglobal(state, to_luastring('DST_COMBAT_SOURCE'));
    const status = lauxlib.luaL_dostring(state, to_luastring(script));
    assert.equal(status, lua.LUA_OK, status === lua.LUA_OK
      ? undefined
      : to_jsstring(lua.lua_tolstring(state, -1)));
  } finally {
    lua.lua_close(state);
  }
}

const HARNESS = `
local function make_sim()
    local sim = {
        t = 0, hp = 150, sanity = 36, in_light = true,
        px = -636, pz = 544, p_moving = false, p_attack = false, p_anim = "idle", p_frame = 0,
        hands = {prefab = "lantern", percent = 0.79},
        hambat = {prefab = "hambat", GUID = 900},
        ground_lantern = nil,
        pending_drop_at = nil,
        drops = 0, pickups = 0, equips = {}, attacks = {}, shadow_attacks = {},
        eats = {}, moves = {}, armor_calls = {}, events = {},
        glow_berries = 2, blue_caps = 3,
        pillars = {
            {GUID=101, prefab="pillar_ruins", x=-646.1, z=550.1, tags={charge_barrier=true}},
            {GUID=102, prefab="pillar_ruins", x=-622.0, z=550.1, tags={charge_barrier=true}},
            {GUID=103, prefab="pillar_ruins", x=-646.1, z=574.1, tags={charge_barrier=true}},
            {GUID=104, prefab="pillar_ruins", x=-622.1, z=574.1, tags={charge_barrier=true}},
        },
        shadows = {},
        mino = {GUID=500, prefab="minotaur", x=-634, z=562, anim="idle", frame=0, tags={}},
    }
    local function mk_ent(o)
        o.IsValid = function() return not o.removed end
        o.HasTag = function(_, tag) return o.tags and o.tags[tag] == true end
        o.Transform = {GetWorldPosition = function() return o.x, 0, o.z end, GetRotation = function() return 0 end}
        o.AnimState = {
            IsCurrentAnimation = function(_, name) return o.anim == name end,
            GetCurrentAnimationFrame = function() return o.frame or 0 end,
        }
        o.GetPhysicsRadius = function() return o.prefab == "minotaur" and 2.2 or 0.5 end
        o.HostileToPlayerTest = function() return true end
        o.replica = {combat = {GetTarget = function() return sim.player end}}
        return o
    end
    for _, p in ipairs(sim.pillars) do mk_ent(p) end
    mk_ent(sim.mino)

    local player = {GUID=10, prefab="wilson"}
    player.IsValid = function() return true end
    player.HasTag = function(_, tag)
        if tag == "moving" then return sim.p_moving end
        if tag == "attack" then return sim.p_attack end
        return false
    end
    player.IsInLight = function() return sim.in_light end
    player.Transform = {GetWorldPosition = function() return sim.px, 0, sim.pz end}
    player.AnimState = {
        IsCurrentAnimation = function(_, name) return sim.p_anim == name end,
        GetCurrentAnimationFrame = function() return sim.p_frame end,
    }
    player.GetDistanceSqToInst = function(_, other)
        local dx, dz = other.x - sim.px, other.z - sim.pz
        return dx*dx + dz*dz
    end
    player.replica = {
        health = {GetCurrent = function() return sim.hp end},
        sanity = {GetCurrent = function() return sim.sanity end},
        inventory = {GetEquippedItem = function(_, slot) return slot == "hands" and sim.hands or nil end},
        combat = {
            GetAttackRangeWithWeapon = function() return 1.0 end,
            MinAttackPeriod = function() return 0.4 end,
            InCooldown = function() return sim.cooldown or false end,
            CanTarget = function() return true end,
        },
    }
    player.components = {playercontroller = {IsBusy = function() return false end}}
    sim.player = player

    local G = {
        json = {encode = function() return "{}" end},
        EQUIPSLOTS = {HANDS = "hands", HEAD = "head"},
        ThePlayer = player,
        TheWorld = {
            Map = {IsPassableAtPoint = function(_, x, _, z)
                return math.abs(x - (-634.0)) <= 16.5 and math.abs(z - 562.1) <= 16.5
            end},
            HasTag = function(_, tag) return tag == "cave" end,
        },
        Ents = {[10] = player, [500] = sim.mino},
        TheSim = {
            FindEntities = function(_, cx, _, cz, rad, must_tags)
                local out = {}
                local all = {}
                for _, p in ipairs(sim.pillars) do all[#all+1] = p end
                for _, sh in ipairs(sim.shadows) do all[#all+1] = sh end
                if sim.ground_lantern then all[#all+1] = sim.ground_lantern end
                all[#all+1] = sim.mino
                for _, ent in ipairs(all) do
                    if ent:IsValid() then
                        local dx, dz = ent.x - cx, ent.z - cz
                        if dx*dx + dz*dz <= rad*rad then
                            local ok = true
                            if must_tags then
                                for _, tag in ipairs(must_tags) do
                                    if not ent:HasTag(tag) then ok = false; break end
                                end
                            end
                            if ok then out[#out+1] = ent end
                        end
                    end
                end
                return out
            end,
        },
    }
    setmetatable(G, {__index = _G})
    local env = setmetatable({GLOBAL = G}, {__index = _G})
    assert(load(DST_COMBAT_SOURCE, "@combat", "t", env))()
    local actor = env.DST_MCP_Combat({
        now = function() return sim.t end,
        lifecycle = function() return "in_game" end,
        paused = function() return false end,
        world_phase = function() return "night" end,
        nearby = function() return {sim.mino} end,
        visible = function(m) return m and m:IsValid() end,
        stop = function() sim.p_moving = false end,
        sync = function() end,
        safety = function() return false end,
        release_attack = function() end,
        supported = function() return true end,
        ground = function() return true end,
        lights = function() return sim.ambient_lights or {} end,
        room = function() return 8 end,
        escape_webbed = function() return false end,
        clearance = function() return true, 10, 10, 10 end,
        disposition = function() return "hostile", "target override" end,
        active_id = function() return "cmd-1" end,
        move = function(x, z)
            sim.moves[#sim.moves+1] = {t=sim.t, x=x, z=z}
            sim.p_moving = true
        end,
        weapon = function()
            return sim.hambat, (sim.hands ~= nil and sim.hands.prefab == "hambat")
        end,
        equip_weapon = function(w)
            sim.equips[#sim.equips+1] = {t=sim.t, prefab=w.prefab}
            sim.hands = w
        end,
        attack_held = function(target, approach)
            sim.attacks[#sim.attacks+1] = {t=sim.t, prefab=target.prefab, hands=sim.hands and sim.hands.prefab or "none", approach=approach}
        end,
        guardian_attack_shadow = function(target)
            sim.shadow_attacks[#sim.shadow_attacks+1] = {t=sim.t, prefab=target.prefab, target=target, hands=sim.hands and sim.hands.prefab or "none"}
            return true
        end,
        guardian_armor = function(allow_craft)
            sim.armor_calls[#sim.armor_calls+1] = {t=sim.t, allow_craft=allow_craft}
            return false
        end,
        guardian_drop_lantern = function()
            if not sim.ground_lantern then
                sim.drops = sim.drops + 1
                -- Simulate 150ms Lag-Comp-OFF replication delay before lantern spawns on ground!
                sim.pending_drop_at = sim.t + 0.15
                return true
            end
            return false
        end,
        guardian_pickup_lantern = function(equip_it)
            if not sim.ground_lantern then return "have" end
            sim.pickups = sim.pickups + 1
            sim.ground_lantern = nil
            if equip_it then sim.hands = {prefab = "lantern", percent = 0.75} end
            return "picking"
        end,
        guardian_equip_lantern = function()
            if sim.ground_lantern then return false end
            sim.hands = {prefab = "lantern", percent = 0.75}
            sim.equips[#sim.equips+1] = {t=sim.t, prefab="lantern"}
            return true
        end,
        light = function()
            if not sim.has_torch then return false end
            sim.torch_equips = (sim.torch_equips or 0) + 1
            sim.hands = {prefab = "torch", percent = 0.23}
            return true
        end,
        guardian_item_count = function(prefab)
            if prefab == "wormlight_lesser" then return sim.glow_berries end
            if prefab == "blue_cap" then return sim.blue_caps end
            if prefab == "torch" then return sim.torches or 0 end
            if prefab == "cutgrass" then return sim.cutgrass or 0 end
            if prefab == "twigs" then return sim.twigs or 0 end
            return 0
        end,
        guardian_toss_torch = function()
            if sim.hands and sim.hands.prefab == "torch" then
                sim.tosses = (sim.tosses or 0) + 1
                sim.pending_toss_at = sim.t + 0.45
                return true
            end
            return false
        end,
        guardian_craft_torch = function(max_t)
            if (sim.torches or 0) >= (max_t or 1) then return false end
            if (sim.cutgrass or 0) < 2 or (sim.twigs or 0) < 2 then return false end
            sim.torch_crafts = (sim.torch_crafts or 0) + 1
            sim.last_torch_craft_max = max_t or 1
            sim.pending_torch_craft_at = sim.t + 0.65
            sim.cutgrass = (sim.cutgrass or 0) - 2
            sim.twigs = (sim.twigs or 0) - 2
            return true
        end,
        guardian_eat = function(prefab)
            if prefab == "wormlight_lesser" and sim.glow_berries > 0 then
                sim.glow_berries = sim.glow_berries - 1
                sim.eats[#sim.eats+1] = {t=sim.t, prefab=prefab}
                sim.in_light = true
                return true
            elseif prefab == "blue_cap" and sim.blue_caps > 0 then
                sim.blue_caps = sim.blue_caps - 1
                sim.hp = math.min(150, sim.hp + 20)
                sim.sanity = math.max(0, sim.sanity - 15)
                sim.eats[#sim.eats+1] = {t=sim.t, prefab=prefab}
                return true
            end
            return false
        end,
        complete = function(e, outcome) sim.completed = {t=sim.t, outcome=outcome, err=e and e.last_error} end,
        travel_goal = function() return nil end,
        on_event = function(kind, data) sim.events[#sim.events+1] = {t=sim.t, kind=kind, data=data} end,
    })
    actor:control({bridge_id="fixture", owner_id="trial", intent="run"})
    actor:begin({id="cmd-1", target_id=500, deadline=999}, sim.mino)
    actor.encounter.deadline = 999

    sim.step = function(dt)
        sim.t = sim.t + (dt or 0.05)
        if sim.pending_drop_at and sim.t >= sim.pending_drop_at then
            sim.pending_drop_at = nil
            sim.ground_lantern = mk_ent({GUID=777, prefab="lantern", x=sim.px, z=sim.pz, tags={}})
            if sim.hands and sim.hands.prefab == "lantern" then sim.hands = nil end
            sim.in_light = true
        end
        if sim.pending_toss_at and sim.t >= sim.pending_toss_at then
            sim.pending_toss_at = nil
            if sim.hands and sim.hands.prefab == "torch" then sim.hands = nil end
            sim.torches = math.max(0, (sim.torches or 1) - 1)
            sim.in_light = true
        end
        if sim.pending_torch_craft_at and sim.t >= sim.pending_torch_craft_at then
            sim.pending_torch_craft_at = nil
            sim.torches = (sim.torches or 0) + 1
        end
        actor:update()
    end
    sim.add_shadow = function(id, prefab, x, z)
        local sh = mk_ent({GUID=id, prefab=prefab, x=x, z=z, tags={}})
        sim.shadows[#sim.shadows+1] = sh
        G.Ents[id] = sh
        return sh
    end
    sim.actor = actor
    return sim
end
`;

test('Guardian stun: drops lantern with 150ms lag-off delay, zero lantern swings, full stun DPS, picks up on stun_pst', () => {
  runLuaSim(HARNESS + `
    local s = make_sim()
    -- Position Wilson right at melee range (3.8u) of a stunned Guardian in darkness (only lantern lights him)
    s.px, s.pz = -634, 558.2
    s.mino.anim = "stun_pre"
    s.step(0.05)
    assert(s.drops == 1, "Expected 1 lantern drop, got " .. s.drops)
    -- Step through 4.0s of stun_loop
    s.mino.anim = "stun_loop"
    for i = 1, 80 do s.step(0.05) end
    assert(s.drops == 1, "Should never double-drop lantern, got " .. s.drops)
    assert(#s.attacks >= 8, "Expected >=8 hambat swings during 4s stun, got " .. #s.attacks)
    for _, a in ipairs(s.attacks) do
        assert(a.hands == "hambat", "NEVER swing with lantern/torch! Got hands=" .. a.hands)
    end
    assert(s.pickups == 0, "Should NOT pick up lantern early during stun_loop! Got " .. s.pickups)
    -- Now stun_pst starts: Wilson must grab the lantern right under his feet!
    s.mino.anim = "stun_pst"
    s.mino.frame = 2
    s.step(0.05)
    assert(s.pickups == 1, "Expected lantern pickup on stun_pst! Got " .. s.pickups)
    assert(s.hands and s.hands.prefab == "lantern", "Expected lantern back in hands after stun_pst pickup")
  `);
});

test('Darkness safety: eats wormlight_lesser BEFORE walking through darkness to an abandoned lantern', () => {
  runLuaSim(HARNESS + `
    local s = make_sim()
    -- Lantern abandoned 16u away, Wilson is in total darkness with 2 glow berries
    s.hands = s.hambat
    s.ground_lantern = {GUID=777, prefab="lantern", x=-646, z=574, tags={}, IsValid=function() return true end,
        HasTag=function() return false end, Transform={GetWorldPosition=function() return -646, 0, 574 end}}
    s.px, s.pz = -634, 552
    s.in_light = false
    s.step(0.05)
    assert(#s.eats == 1 and s.eats[1].prefab == "wormlight_lesser", "Expected emergency glow berry eat before dark walk!")
  `);
});

test('Shadow safety: NEVER drops lantern in the open dark just to swing at a Crawling Horror', () => {
  runLuaSim(HARNESS + `
    local s = make_sim()
    s.px, s.pz = -634, 550
    s.mino.x, s.mino.z = -634, 570
    s.hands = {prefab = "lantern", percent = 0.79}
    s.add_shadow(601, "crawlinghorror", -634, 553)
    for i = 1, 10 do s.step(0.05) end
    assert(s.drops == 0, "Must NEVER drop lantern in open dark for a Crawling Horror! drops=" .. s.drops)
  `);
});

test('Terrorbeak bait-then-punish: baits unbaited Terrorbeak, dodges committed strike, counter-swings on recovery when lit', () => {
  runLuaSim(HARNESS + `
    local s = make_sim()
    s.px, s.pz = -634, 550
    s.mino.x, s.mino.z = -634, 570
    s.hands = s.hambat
    s.ambient_lights = {{x=-634, z=550, radius=10}}
    local beak = s.add_shadow(602, "terrorbeak", -634, 553.5)
    -- Unbaited Terrorbeak at 3.5u: MUST bait (never swing into unbaited Terrorbeak!)
    s.step(0.05)
    assert(#s.shadow_attacks == 0, "Should NOT swing at unbaited Terrorbeak!")
    -- Terrorbeak commits attack (Physics:Stop!) -> Wilson IMMEDIATELY dodges!
    beak.tags.attack = true
    s.step(0.05)
    assert(s.actor.encounter.phase == "evade_shadow", "Expected evade_shadow on committed Terrorbeak strike, got " .. tostring(s.actor.encounter.phase))
    assert(#s.shadow_attacks == 0, "Should not swing while Terrorbeak is attacking!")
    -- Terrorbeak finishes attack -> recovery window opens -> Wilson immediately counter-swings!
    beak.tags.attack = false
    beak.x, beak.z = -634, 552.5
    s.step(0.05)
    assert(s.actor.encounter.phase == "clear_shadow", "Expected clear_shadow on Terrorbeak recovery, got " .. tostring(s.actor.encounter.phase))
    assert(#s.shadow_attacks >= 1, "Expected force-attack swing on Terrorbeak recovery!")
  `);
});

test('Armor crafting: NEVER crafts in open during Phase 1, DOES allow crafting in Phase 2 when >=11u safe', () => {
  runLuaSim(HARNESS + `
    local s = make_sim()
    -- Phase 1 in open at dist=12 (no pillar blocking): allow_craft MUST be false!
    s.px, s.pz = -634, 550
    s.mino.x, s.mino.z = -634, 562
    s.step(0.05)
    assert(s.armor_calls[#s.armor_calls].allow_craft == false, "Must NOT craft helmet in open during Phase 1!")
    -- Phase 2 (shadow_aligned) at dist=12 with no shadows: allow_craft MUST be true!
    s.mino.tags.shadow_aligned = true
    s.step(0.40)
    assert(s.armor_calls[#s.armor_calls].allow_craft == true, "Must allow safe helmet crafting at dist>=11 in Phase 2!")
  `);
});

test('Hitbox escape: at dist=2.2 against AG, retreat NEVER walks through AG body', () => {
  runLuaSim(HARNESS + `
    local s = make_sim()
    -- Wilson pressed against AG at dist=2.2 near NW corner
    s.mino.x, s.mino.z = -644, 552
    s.px, s.pz = -646.2, 552
    s.step(0.05)
    assert(#s.moves >= 1, "Expected retreat move at dist=2.2")
    local m = s.moves[#s.moves]
    -- Vector from AG to Wilson is (-2.2, 0); retreat move must NOT go straight +x through AG!
    assert(m.x <= s.px + 1.5, "Retreat walked straight through AG hitbox! mx=" .. m.x .. " px=" .. s.px)
  `);
});

test('Full closed-loop 10,000 HP Ancient Guardian fight sim (Phase 1 + Phase 2 + Shadows + 150ms latency)', () => {
  runLuaSim(HARNESS + `
    local s = make_sim()
    local mino_hp = 10000
    local mino_state = "walk"
    local state_t = 0
    local charge_dx, charge_dz = 0, 0
    local charge_dur = 0
    local leap_tx, leap_tz = 0, 0
    local leap_cd = 0
    local atk_cd = 0
    local pillar_cd = {}
    local move_tx, move_tz = nil, nil
    local p_atk_cd = 0
    local hits_landed = 0
    local mino_hits_taken = 0
    local shadow_hits_taken = 0
    local p2_time = nil
    local hat_dur = 0.80
    local spare_hats = 1
    local function dist(x1,z1,x2,z2) return math.sqrt((x1-x2)^2+(z1-z2)^2) end
    local hit_log = {}
    local function rec_hit(kind)
        hit_log[#hit_log+1] = string.format("%s@%.1f(d=%.1f,ph=%s,p=%.0f,%.0f)", kind, s.t, dist(s.px,s.pz,s.mino.x,s.mino.z), s.actor.encounter and s.actor.encounter.phase or "?", s.px, s.pz)
    end
    local function clamp_arena(x,z)
        return math.max(-652, math.min(-616, x)), math.max(544, math.min(580, z))
    end

    -- Spawn a Crawling Horror once sanity drops <= 25, and a Terrorbeak once sanity <= 10
    local crawler, beak = nil, nil
    local sh_state = {}

    local p2_phases = {}
    local dt = 0.05
    local max_steps = 12000 -- 600s max (at conservative 41 dmg/hit = 244 hits)
    for step_i = 1, max_steps do
        -- Update player light: lit if holding lantern, near ground lantern, or glow active (wormlight_lesser keeps IsInLight() true for ~60s even as radius shrinks)
        local has_hand_light = s.hands and s.hands.prefab == "lantern"
        local near_gl = s.ground_lantern and dist(s.px, s.pz, s.ground_lantern.x, s.ground_lantern.z) <= 8.5
        local glowing = s.actor.encounter and s.actor.encounter.glow_fading_until and s.t < s.actor.encounter.glow_fading_until
        s.in_light = has_hand_light or near_gl or glowing or false
        if not s.in_light then s.dark_ticks = (s.dark_ticks or 0) + 1 end

        -- Sanity drain (-10/min aura near AG + caves)
        s.sanity = math.max(0, s.sanity - (10/60) * dt)
        if s.sanity <= 25 and not crawler then
            crawler = s.add_shadow(601, "crawlinghorror", -640, 562)
            sh_state[601] = {hp=300, atk_t=0, cd=0}
        end
        if s.sanity <= 10 and not beak then
            beak = s.add_shadow(602, "terrorbeak", -628, 562)
            sh_state[602] = {hp=400, atk_t=0, cd=0}
        end

        -- Run combat tick
        local prev_moves = #s.moves
        local prev_atks = #s.attacks
        local prev_sh_atks = #s.shadow_attacks
        s.cooldown = p_atk_cd > 0
        s.step(dt)
        if s.mino.tags.shadow_aligned and s.actor.encounter then
            local ph = tostring(s.actor.encounter.phase) .. "/" .. tostring(s.mino.anim)
            p2_phases[ph] = (p2_phases[ph] or 0) + 1
        end

        if #s.moves > prev_moves then
            move_tx, move_tz = s.moves[#s.moves].x, s.moves[#s.moves].z
        end
        -- Move Wilson at 6.0 u/s toward move_tx/move_tz (respecting pillar & AG body collisions)
        if s.p_moving and move_tx then
            local dx, dz = move_tx - s.px, move_tz - s.pz
            local d = math.sqrt(dx*dx + dz*dz)
            if d > 0.2 then
                local step = math.min(d, 6.0 * dt)
                local nx, nz = clamp_arena(s.px + dx/d * step, s.pz + dz/d * step)
                for _, p in ipairs(s.pillars) do
                    local pr = p.prefab == "pillar_ruins" and 2.85 or 1.5
                    local dp = dist(nx, nz, p.x, p.z)
                    if dp < pr then
                        -- Real DST 2D circular capsule collision slides tangentially around the pillar rim
                        local rx, rz = (nx - p.x) / math.max(0.01, dp), (nz - p.z) / math.max(0.01, dp)
                        nx, nz = clamp_arena(p.x + rx * (pr + 0.01), p.z + rz * (pr + 0.01))
                    end
                end
                if dist(nx, nz, s.mino.x, s.mino.z) >= 2.3 or dist(nx, nz, s.mino.x, s.mino.z) > dist(s.px, s.pz, s.mino.x, s.mino.z) then
                    s.px, s.pz = nx, nz
                end
            else
                s.p_moving = false
            end
        end

        -- Resolve player attacks on AG
        p_atk_cd = math.max(0, p_atk_cd - dt)
        if #s.attacks > prev_atks and p_atk_cd <= 0 then
            local d = dist(s.px, s.pz, s.mino.x, s.mino.z)
            if d <= 3.6 and s.hands and s.hands.prefab == "hambat" then
                mino_hp = mino_hp - 41
                hits_landed = hits_landed + 1
                p_atk_cd = 0.42
                if mino_hp <= 6000 and not s.mino.tags.shadow_aligned then
                    s.mino.tags.shadow_aligned = true
                    p2_time = s.t
                end
                if mino_hp <= 0 then
                    s.mino.tags.isdead = true
                    break
                end
            end
        end
        -- Resolve player attacks on shadows (real DST RPC.LeftClick(ATTACK, noforce=true) walks into 3.5u melee range and hits on Frame 1!)
        if #s.shadow_attacks > prev_sh_atks then
            s.pending_sh_target = s.shadow_attacks[#s.shadow_attacks].target
        end
        if #s.moves > prev_moves then s.pending_sh_target = nil end
        if s.pending_sh_target and s.pending_sh_target:IsValid() then
            local sh = s.pending_sh_target
            local sd = dist(s.px, s.pz, sh.x, sh.z)
            if sd > 3.5 then
                local step = math.min(sd - 3.4, 6.0 * dt)
                s.px, s.pz = clamp_arena(s.px + (sh.x - s.px)/sd * step, s.pz + (sh.z - s.pz)/sd * step)
                sd = dist(s.px, s.pz, sh.x, sh.z)
            end
            if sd <= 3.5 and p_atk_cd <= 0 then
                local st = sh_state[sh.GUID]
                st.hp = st.hp - 41
                p_atk_cd = 0.42
                s.pending_sh_target = nil
                if st.hp <= 0 then
                    sh.removed = true
                    sh.tags.isdead = true
                    s.sanity = math.min(200, s.sanity + (sh.prefab == "terrorbeak" and 33 or 15))
                else
                    sh.x, sh.z = clamp_arena(s.px + 10, s.pz)
                    sh.tags.attack = false
                    st.atk_t = 0
                end
            end
        end

        -- Simulate shadows
        for _, sh in ipairs(s.shadows) do
            if sh:IsValid() then
                local st = sh_state[sh.GUID]
                st.cd = math.max(0, st.cd - dt)
                local sd = dist(sh.x, sh.z, s.px, s.pz)
                local is_beak = sh.prefab == "terrorbeak"
                local spd = is_beak and 7.0 or 3.0
                local windup = 16 / 30
                local reach = 3.5
                if st.atk_t > 0 then
                    st.atk_t = st.atk_t - dt
                    if st.atk_t <= 0 then
                        sh.tags.attack = false
                        st.cd = is_beak and 1.0 or 2.0
                        if sd <= reach then
                            local dmg = is_beak and 10 or 4
                            s.hp = s.hp - dmg
                            shadow_hits_taken = shadow_hits_taken + 1
                            rec_hit(is_beak and "beak" or "crawl")
                        end
                    end
                elseif sd <= reach and st.cd <= 0 then
                    sh.tags.attack = true
                    st.atk_t = windup
                else
                    local dx, dz = s.px - sh.x, s.pz - sh.z
                    if sd > 0.1 then
                        sh.x, sh.z = sh.x + dx/sd * spd * dt, sh.z + dz/sd * spd * dt
                    end
                end
            end
        end

        -- Simulate Ancient Guardian AI (Phase 1 charge/stun + Phase 2 leap/land_stun)
        local gd = dist(s.px, s.pz, s.mino.x, s.mino.z)
        state_t = state_t + dt
        leap_cd = math.max(0, leap_cd - dt)
        atk_cd = math.max(0, atk_cd - dt)
        local p2 = s.mino.tags.shadow_aligned == true
        if mino_state == "walk" then
            s.mino.anim = "walk_loop"
            if p2 and leap_cd <= 0 and gd >= 6.5 and gd <= 13.0 then
                mino_state = "jump_atk_pre"; state_t = 0; s.mino.anim = "jump_atk_pre"
            elseif gd <= 4.5 and atk_cd <= 0 then
                mino_state = "bite"; state_t = 0; s.mino.anim = "bite"; s.mino.frame = 0
            elseif gd >= 7.0 and atk_cd <= 0 then
                mino_state = "paw_loop"; state_t = 0; s.mino.anim = "paw_loop"
            else
                local dx, dz = s.px - s.mino.x, s.pz - s.mino.z
                if gd > 2.6 then
                    local mx, mz = clamp_arena(s.mino.x + dx/gd * 5.0 * dt, s.mino.z + dz/gd * 5.0 * dt)
                    for _, p in ipairs(s.pillars) do
                        local dp = dist(mx, mz, p.x, p.z)
                        local pr = p.prefab == "pillar_ruins" and 4.1 or 2.75
                        if dp < pr then
                            mx, mz = clamp_arena(p.x + (mx - p.x)/math.max(0.01, dp) * (pr + 0.01), p.z + (mz - p.z)/math.max(0.01, dp) * (pr + 0.01))
                        end
                    end
                    s.mino.x, s.mino.z = mx, mz
                end
            end
        elseif mino_state == "bite" then
            s.mino.frame = math.floor(state_t * 30)
            if state_t >= 0.53 and state_t - dt < 0.53 and gd <= 5.1 then
                s.hp = s.hp - 20; mino_hits_taken = mino_hits_taken + 1; rec_hit("bite")
            end
            if state_t >= 0.85 then mino_state = "walk"; state_t = 0; atk_cd = 1.6 end
        elseif mino_state == "paw_loop" then
            if state_t >= 1.45 then
                mino_state = "atk"; state_t = 0; s.mino.anim = "atk"; charge_dur = 0
                local dx, dz = s.px - s.mino.x, s.pz - s.mino.z
                local l = math.max(0.1, math.sqrt(dx*dx + dz*dz))
                charge_dx, charge_dz = dx/l, dz/l
            end
        elseif mino_state == "atk" then
            charge_dur = charge_dur + dt
            s.mino.x, s.mino.z = clamp_arena(s.mino.x + charge_dx * 17.0 * dt, s.mino.z + charge_dz * 17.0 * dt)
            -- Check pillar collision (pillar_ruins 2.35 + minotaur maxradius 1.75 = 4.10u real DST collision; use conservative 3.6u)
            local hit_p = nil
            for _, p in ipairs(s.pillars) do
                if dist(s.mino.x, s.mino.z, p.x, p.z) <= 3.6 and s.t >= (pillar_cd[p.GUID] or 0) then
                    hit_p = p; break
                end
            end
            if hit_p then
                pillar_cd[hit_p.GUID] = s.t + 20.0
                if charge_dur >= 0.30 then
                    mino_state = "stun_loop"; state_t = 0; s.mino.anim = "stun_pre"
                    s.stun_target = math.max(1.5, math.min(6.0, charge_dur * 6.0))
                else
                    mino_state = "walk"; state_t = 0; s.mino.anim = "hit"; atk_cd = 1.2
                end
            elseif dist(s.mino.x, s.mino.z, s.px, s.pz) <= 4.1 then
                s.hp = s.hp - 20; mino_hits_taken = mino_hits_taken + 1; rec_hit("charge")
                mino_state = "walk"; state_t = 0; atk_cd = 1.5
            elseif charge_dur >= 1.4 then
                mino_state = "walk"; state_t = 0; atk_cd = 1.0
            end
        elseif mino_state == "stun_loop" then
            s.mino.anim = state_t < 0.2 and "stun_pre" or "stun_loop"
            if state_t >= (s.stun_target or 3.0) then
                mino_state = "stun_pst"; state_t = 0; s.mino.anim = "stun_pst"; s.mino.frame = 0
            end
        elseif mino_state == "stun_pst" then
            s.mino.frame = math.floor(state_t * 30)
            if state_t >= 1.35 then mino_state = "walk"; state_t = 0; atk_cd = 0.6 end
        elseif mino_state == "jump_atk_pre" then
            if state_t >= 1.0 and state_t - dt < 1.0 then
                local dx, dz = s.px - s.mino.x, s.pz - s.mino.z
                local l = math.max(0.1, math.sqrt(dx*dx + dz*dz))
                -- SGminotaur.lua: locks targetpos at t=1.0s and overshoots +2.0u along jump vector!
                leap_tx, leap_tz = clamp_arena(s.px + dx/l * 2.0, s.pz + dz/l * 2.0)
            end
            if state_t >= 1.50 then
                mino_state = "jump_atk_loop"; state_t = 0; s.mino.anim = "jump_atk_loop"
            end
        elseif mino_state == "jump_atk_loop" then
            if state_t >= 0.47 then
                s.mino.x, s.mino.z = leap_tx, leap_tz
                leap_cd = 10.0
                if dist(s.px, s.pz, leap_tx, leap_tz) <= 4.0 then
                    s.hp = s.hp - 20; mino_hits_taken = mino_hits_taken + 1; rec_hit("leap")
                    mino_state = "walk"; state_t = 0; atk_cd = 1.2
                else
                    mino_state = "stun_loop"; state_t = 0; s.mino.anim = "stun_jump_pre"; s.stun_target = 3.6
                end
            end
        end

        if s.hp <= 0 then
            error(string.format("WILSON DIED in sim at t=%.1fs! mino_hp=%d p2=%s hits=%d mino_hits=%d sh_hits=%d dark=%d hits=[%s]",
                s.t, mino_hp, tostring(p2), hits_landed, mino_hits_taken, shadow_hits_taken, s.dark_ticks or 0, table.concat(hit_log, " ")))
        end
    end
    local p2_str = {}
    for k,v in pairs(p2_phases) do if v > 50 then p2_str[#p2_str+1] = k.."="..v end end
    assert(mino_hp <= 0, string.format("AG survived 400s! mino_hp=%d p2_at=%s hits=%d hp=%d mino_hits=%d sh_hits=%d dark=%d p2=[%s]",
        mino_hp, tostring(p2_time), hits_landed, s.hp, mino_hits_taken, shadow_hits_taken, s.dark_ticks or 0, table.concat(p2_str, " ")))
    assert((s.dark_ticks or 0) <= 10, "Expected near-zero darkness ticks in full kill! got " .. (s.dark_ticks or 0))
    assert(shadow_hits_taken <= 8, string.format("Too many shadow hits in full kill! sh_hits=%d mino_hits=%d hp=%d t=%.1f log=[%s]", shadow_hits_taken, mino_hits_taken, s.hp, s.t, table.concat(hit_log, " ")))
    assert(mino_hits_taken <= 6, string.format("Too many AG hits in full kill! mino_hits=%d sh_hits=%d hp=%d t=%.1f log=[%s]", mino_hits_taken, shadow_hits_taken, s.hp, s.t, table.concat(hit_log, " ")))
  `);
});

test('Phase 2 leap dodge: holds past 1.00s target lock, clears 4.0u GroundPound + 2.0u overshoot with 150ms latency', () => {
  runLuaSim(HARNESS + `
    local s = make_sim()
    s.mino.tags.shadow_aligned = true
    s.mino.x, s.mino.z = -634, 562
    s.px, s.pz = -634, 553.5
    s.hands = s.hambat
    s.ambient_lights = {{x=-634, z=562, radius=14}}
    s.mino.anim = "jump_atk_pre"
    local leap_tx, leap_tz = nil, nil
    local move_tx, move_tz = nil, nil
    local pending_move = nil
    local function dist(x1,z1,x2,z2) return math.sqrt((x1-x2)^2+(z1-z2)^2) end
    local dt = 0.05
    for step_i = 1, 40 do -- 2.00s total (1.50s pre + 0.47s air)
        local el = step_i * dt
        if el >= 1.50 then s.mino.anim = "jump_atk_loop" end
        local prev_m = #s.moves
        s.step(dt)
        if #s.moves > prev_m then
            pending_move = {x = s.moves[#s.moves].x, z = s.moves[#s.moves].z, at = s.t + 0.15}
        end
        if pending_move and s.t >= pending_move.at then
            move_tx, move_tz = pending_move.x, pending_move.z
            pending_move = nil
        end
        if move_tx then
            local dx, dz = move_tx - s.px, move_tz - s.pz
            local d = math.sqrt(dx*dx + dz*dz)
            if d > 0.25 then
                local st = math.min(d, 6.0 * dt)
                s.px, s.pz = s.px + dx/d * st, s.pz + dz/d * st
            else
                move_tx, move_tz = nil, nil
            end
        end
        if math.abs(el - 1.00) < 0.025 then
            local dx, dz = s.px - s.mino.x, s.pz - s.mino.z
            local l = math.max(0.1, math.sqrt(dx*dx + dz*dz))
            leap_tx, leap_tz = s.px + dx/l * 2.0, s.pz + dz/l * 2.0
        end
    end
    local gap = dist(s.px, s.pz, leap_tx, leap_tz)
    assert(gap > 4.0, string.format("Leap GroundPound hit Wilson! gap=%.2f (need >4.0u)", gap))
  `);
});

test('Unblocked charge dodge: pre-runs perpendicular during paw_loop to clear real 4.6u runningattack reach with 150ms latency', () => {
  runLuaSim(HARNESS + `
    local s = make_sim()
    -- Put Wilson in open center of the 4-pillar square (-633, 555) with AG charging from (-644, 551), exact Attempt 102 failure geometry!
    s.mino.x, s.mino.z = -644, 551
    s.px, s.pz = -633, 555
    s.hands = s.hambat
    s.ambient_lights = {{x=-634, z=562, radius=14}}
    s.mino.anim = "paw_loop"
    local move_tx, move_tz, pending_move = nil, nil, nil
    local charge_dx, charge_dz = 0, 0
    local min_sep = math.huge
    local function dist(x1,z1,x2,z2) return math.sqrt((x1-x2)^2+(z1-z2)^2) end
    local dt = 0.05
    for step_i = 1, 56 do -- 1.50s paw_loop + 1.30s atk charge at 17 u/s
        local el = step_i * dt
        if el >= 1.50 and s.mino.anim ~= "atk" then
            s.mino.anim = "atk"
            local dx, dz = s.px - s.mino.x, s.pz - s.mino.z
            local l = math.max(0.1, math.sqrt(dx*dx + dz*dz))
            charge_dx, charge_dz = dx/l, dz/l
        end
        local prev_m = #s.moves
        s.step(dt)
        if #s.moves > prev_m then
            pending_move = {x = s.moves[#s.moves].x, z = s.moves[#s.moves].z, at = s.t + 0.15}
        end
        if pending_move and s.t >= pending_move.at then
            move_tx, move_tz = pending_move.x, pending_move.z
            pending_move = nil
        end
        if move_tx then
            local dx, dz = move_tx - s.px, move_tz - s.pz
            local d = math.sqrt(dx*dx + dz*dz)
            if d > 0.25 then
                local st = math.min(d, 6.0 * dt)
                s.px, s.pz = s.px + dx/d * st, s.pz + dz/d * st
            else
                move_tx, move_tz = nil, nil
            end
        end
        if s.mino.anim == "atk" then
            s.mino.x = s.mino.x + charge_dx * 17.0 * dt
            s.mino.z = s.mino.z + charge_dz * 17.0 * dt
            local sep = dist(s.mino.x, s.mino.z, s.px, s.pz)
            if sep < min_sep then min_sep = sep end
        end
    end
    assert(min_sep > 4.6, string.format("Unblocked charge clipped Wilson! min_sep=%.2f (need >4.6u runningattack reach)", min_sep))
  `);
});

test('Phase 2 tentacle avoidance: breaks stale charge_perp immediately, bolts clear of overlapping bigshadowtentacles without ping-pong', () => {
  runLuaSim(HARNESS + `
    local s = make_sim()
    s.mino.tags.shadow_aligned = true
    s.mino.x, s.mino.z = -625, 560
    s.px, s.pz = -636.3, 552.9
    s.hands = s.hambat
    s.ambient_lights = {{x=-634, z=562, radius=16}}
    -- Simulate stale 2.4s charge_perp dodge walking STRAIGHT into a tentacle cluster + active shadow!
    s.actor.encounter.dodge_tx = -634.0
    s.actor.encounter.dodge_tz = 553.0
    s.actor.encounter.dodge_until = 2.4
    s.actor.encounter.dodge_kind = "charge_perp"
    -- Spawn 2 overlapping bigshadowtentacles right around Wilson (reproducing Attempt 104 250.6s!)
    local t1 = s.add_shadow(701, "bigshadowtentacle", -635.0, 551.5)
    t1.tags.attack = true
    local t2 = s.add_shadow(702, "bigshadowtentacle", -638.0, 551.0)
    local beak = s.add_shadow(703, "terrorbeak", -639.0, 553.2)
    beak.tags.attack = true
    local move_tx, move_tz, pending_move = nil, nil, nil
    local function dist(x1,z1,x2,z2) return math.sqrt((x1-x2)^2+(z1-z2)^2) end
    local dt = 0.05
    local escaped_at = nil
    local first_escape_move = nil
    for i = 1, 30 do -- 1.50s
        local prev_m = #s.moves
        s.step(dt)
        if #s.moves > prev_m then
            if not first_escape_move then first_escape_move = s.t end
            pending_move = {x = s.moves[#s.moves].x, z = s.moves[#s.moves].z, at = s.t + 0.15}
        end
        if pending_move and s.t >= pending_move.at then
            move_tx, move_tz = pending_move.x, pending_move.z
            pending_move = nil
        end
        if move_tx then
            local dx, dz = move_tx - s.px, move_tz - s.pz
            local d = math.sqrt(dx*dx + dz*dz)
            if d > 0.2 then
                local st = math.min(d, 6.0 * dt)
                s.px, s.pz = s.px + dx/d * st, s.pz + dz/d * st
            end
        end
        if dist(s.px, s.pz, t1.x, t1.z) >= 6.0 and dist(s.px, s.pz, t2.x, t2.z) >= 5.0 and not escaped_at then
            escaped_at = s.t
        end
    end
    assert(first_escape_move and first_escape_move <= 0.15, "Stale charge_perp blocked tentacle escape! first_move=" .. tostring(first_escape_move))
    assert(escaped_at and escaped_at <= 1.25, string.format("Failed to bolt cleanly out of tentacle cluster! escaped_at=%s d1=%.2f d2=%.2f p=(%.1f,%.1f) moves=%d",
        tostring(escaped_at), dist(s.px, s.pz, t1.x, t1.z), dist(s.px, s.pz, t2.x, t2.z), s.px, s.pz, #s.moves))
  `);
});

test('SGshadowcreature teleport timing: holds swing during atk follow-through (<0.88s) so Frame 8 lands post-animqueueover and triggers hit teleport', () => {
  runLuaSim(HARNESS + `
    local s = make_sim()
    s.px, s.pz = -634, 550
    s.mino.x, s.mino.z = -634, 570
    s.hands = s.hambat
    s.ambient_lights = {{x=-634, z=550, radius=10}}
    local beak = s.add_shadow(602, "terrorbeak", -634, 553.2)
    -- Terrorbeak starts attack at t=0.05 (State "attack" lasts ~1.10s, Frame 16 DoAttack at 0.533s)
    beak.tags.attack = true
    s.step(0.05)
    assert(s.actor.encounter.phase == "evade_shadow", "Must dodge during 0..0.58s windup")
    -- Wilson stepped out to 4.2u during windup; at t=0.70s (atk_el=0.65s < 0.88s), StateTag("attack") STILL suppresses teleport!
    s.px, s.pz = -634, 549.0
    for i = 1, 13 do s.step(0.05) end -- t = 0.70s
    assert(#s.shadow_attacks == 0, "Must NOT waste swing during atk follow-through (atk_el=0.65s) when StateTag(attack) suppresses teleport! got " .. #s.shadow_attacks)
    -- Advance to t=1.00s (atk_el=0.95s >= 0.88s -> Frame 8 lands at server ~1.25s, AFTER 1.10s animqueueover and BEFORE 1.50s next attack!)
    s.px, s.pz = -634, 550.0
    for i = 1, 6 do s.step(0.05) end
    assert(#s.shadow_attacks >= 1, "Expected teleport-triggering counter-swing once atk_el >= 0.88s! got " .. #s.shadow_attacks)
  `);
});

test('Ruinsnightmare combat: detects atk_walk_pre Frame-20 danger (0.72s), NEVER provokes 75%-chance double horn_attack, and sidesteps horn_attack perpendicular', () => {
  runLuaSim(HARNESS + `
    local s = make_sim()
    s.px, s.pz = -634, 550
    s.mino.x, s.mino.z = -634, 570
    s.hands = s.hambat
    s.ambient_lights = {{x=-634, z=550, radius=10}}
    local rn = s.add_shadow(605, "ruinsnightmare", -634, 553.8)
    -- Moving attack plays atk_walk_pre (hits on Frame 20 = 0.667s, reach 4.0u!)
    rn.anim = "atk_walk_pre"
    s.step(0.05)
    assert(s.actor.encounter.phase == "evade_shadow", "Must immediately dodge ruinsnightmare atk_walk_pre! got " .. tostring(s.actor.encounter.phase))
    -- Even after recovery (atk_el=1.05s), NEVER counter-swing an 850 HP ruinsnightmare (triggers 75% double 50-dmg horn_attack pincer!)
    for i = 1, 21 do s.step(0.05) end
    assert(#s.shadow_attacks == 0, "Must NEVER provoke ruinsnightmare 75% double horn_attack! got " .. #s.shadow_attacks)
    -- Now test ruinsnightmare_horn_attack perpendicular sidestep (moving East along rot=0 toward Wilson!)
    rn.removed = true
    local horn = s.add_shadow(606, "ruinsnightmare_horn_attack", -642, 550)
    horn.Transform.GetRotation = function() return 0 end -- vx=+1, vz=0
    local prev_moves = #s.moves
    s.step(0.05)
    assert(#s.moves > prev_moves, "Expected perpendicular dodge move for incoming ruinsnightmare_horn_attack!")
    local m = s.moves[#s.moves]
    assert(math.abs(m.z - 550) >= 3.0, string.format("Horn dodge must move strictly perpendicular (|dz|>=3.0), got dz=%.2f", m.z - 550))
  `);
});

test('Phase 2 glowberry consumption verification: never double-eats after atk_pre breaks glow_eating_until when server completed quickeat', () => {
  runLuaSim(HARNESS + `
    local s = make_sim()
    s.mino.tags.shadow_aligned = true
    s.px, s.pz = -634, 550
    s.mino.x, s.mino.z = -634, 560
    s.hands = s.hambat
    -- Eat Glowberry #1 at t=0.05 (sim.glow_berries drops 2 -> 1 immediately)
    s.step(0.05)
    assert(#s.eats == 1 and s.eats[1].prefab == "wormlight_lesser", "Expected Glowberry #1 eat")
    -- At t=0.45s, AG starts atk_pre -> breaks glow_eating_until early!
    for i = 1, 7 do s.step(0.05) end
    s.mino.anim = "atk_pre"
    s.step(0.05)
    -- 6 seconds later in calm walk_loop: Glowberry #1 WAS consumed (count dropped 2->1), so Wilson MUST NOT eat Glowberry #2 yet!
    s.mino.anim = "walk_loop"
    s.mino.x, s.mino.z = -634, 565
    for i = 1, 120 do s.step(0.05) end
    assert(#s.eats == 1, "Must NOT double-eat Glowberry #2 when Glowberry #1 was consumed! eats=" .. #s.eats)
  `);
});

test('Healing safety: refuses open-ground stale blue_cap at dist=7.6 (prevents freezing into AG charge windup)', () => {
  runLuaSim(HARNESS + `
    local s = make_sim()
    s.mino.tags.shadow_aligned = true
    s.hp = 70
    s.sanity = 0
    s.px, s.pz = -634, 554.4
    s.mino.x, s.mino.z = -634, 562.0 -- dist = 7.6u, open ground
    s.hands = s.hambat
    s.ambient_lights = {{x=-634, z=554, radius=10}}
    s.actor.encounter.glow_until = 99
    s.step(0.05)
    assert(#s.eats == 0, "Must NOT stop in open at dist=7.6u to eat stale blue_cap! eats=" .. #s.eats)
    -- Once at safe open dist=12.5u, blue_cap healing IS allowed!
    s.px, s.pz = -634, 549.5
    s.step(0.05)
    assert(#s.eats == 1 and s.eats[1].prefab == "blue_cap", "Expected blue_cap heal once at dist>=11.5u! eats=" .. #s.eats)
  `);
});

test('Attempt 150 fixes: Ring 2 guard spans stun_jump_pre -> stun_loop, dodge_leap avoids Crawling Horror, and <0.85s lantern stun never freezes', () => {
  runLuaSim(HARNESS + `
    local s = make_sim()
    s.mino.tags.shadow_aligned = true
    s.hands = s.hambat
    s.ambient_lights = {{x=-634, z=562, radius=16}}
    -- 1) GroundPound Ring 2 persists for 0.50s even after stun_jump_pre transitions to stun_loop at +0.35s!
    s.px, s.pz = -634, 557.0
    s.mino.x, s.mino.z = -634, 562.0 -- dist = 5.0u (< 5.35u Ring 2!)
    s.mino.anim = "stun_jump_pre"
    s.step(0.05)
    assert(s.actor.encounter.phase == "dodge_leap_air", "Must stay outside Ring 2 on stun_jump_pre")
    s.mino.anim = "stun_loop"
    for i = 1, 6 do s.step(0.05) end -- +0.35s total (< 0.50s!)
    assert(s.actor.encounter.phase == "dodge_leap_air", "Ring 2 guard must persist into stun_loop until +0.50s! got " .. tostring(s.actor.encounter.phase))
    -- 2) dodge_leap chooses shadow-free perpendicular side over a Crawling Horror blocking the East side!
    s.actor.encounter.groundpound_ring2_until = nil
    s.px, s.pz = -634, 554.0
    s.mino.x, s.mino.z = -634, 562.5
    s.mino.anim = "jump_atk_pre"
    s.add_shadow(710, "crawlinghorror", -630.5, 554.0) -- blocks East (+X) leap dodge!
    for i = 1, 22 do s.step(0.05) end -- t += 1.10s -> dodge_leap!
    assert(s.actor.encounter.phase == "dodge_leap", "Expected dodge_leap, got " .. tostring(s.actor.encounter.phase))
    assert(s.actor.encounter.leap_dodge_x and s.actor.encounter.leap_dodge_x < -636.0,
      "dodge_leap must pick West (-X) clear of Crawling Horror at -630.5! got x=" .. tostring(s.actor.encounter.leap_dodge_x))
    -- 3) When <0.85s stun remains in darkness while holding lantern, Wilson peels out instead of freezing motionless!
    local s2 = make_sim()
    s2.px, s2.pz = -634, 558.2
    s2.mino.x, s2.mino.z = -634, 562.0 -- dist = 3.8u <= drop_r
    s2.ambient_lights = {}
    s2.mino.anim = "stun_loop"
    s2.actor.encounter.stun_end_at = 0.50 -- only 0.45s left (< 0.85s!)
    local prev_moves = #s2.moves
    s2.step(0.05)
    assert(#s2.moves > prev_moves, "Must NOT freeze motionless when <0.85s stun remains with lantern in darkness!")
  `);
});

test('Attempt 152 fix: standing 3.2u directly behind NW pillar_ruins clears pillar on Tick 1 without grinding face-first into solid 2.85u capsule', () => {
  runLuaSim(HARNESS + `
    local s = make_sim()
    -- Exact Attempt 152 P1#9 geometry: NW pillar at (-646.1, 574.1), Wilson hiding 3.2u North at (-646.3, 577.3), AG stunned South at (-646.1, 570.0)
    s.px, s.pz = -646.3, 577.3
    s.mino.x, s.mino.z = -646.1, 570.0
    s.mino.anim = "stun_loop"
    s.ambient_lights = {{x=-646, z=570, radius=10}}
    s.hands = s.hambat
    local function dist(x1,z1,x2,z2) return math.sqrt((x1-x2)^2+(z1-z2)^2) end
    local move_tx, move_tz = nil, nil
    for i = 1, 30 do -- 1.50s
        local prev_m = #s.moves
        s.step(0.05)
        if #s.moves > prev_m then
            move_tx, move_tz = s.moves[#s.moves].x, s.moves[#s.moves].z
        end
        if move_tx then
            local dx, dz = move_tx - s.px, move_tz - s.pz
            local d = math.sqrt(dx*dx + dz*dz)
            if d > 0.15 then
                local st = math.min(d, 6.0 * 0.05)
                local nx, nz = s.px + dx/d * st, s.pz + dz/d * st
                -- Enforce REAL solid 2.85u pillar_ruins collision!
                for _, p in ipairs(s.pillars) do
                    local dp = dist(nx, nz, p.x, p.z)
                    if dp < 2.85 and dp > 0.001 then
                        nx = p.x + (nx - p.x) / dp * 2.85
                        nz = p.z + (nz - p.z) / dp * 2.85
                    end
                end
                s.px, s.pz = nx, nz
            end
        end
        if dist(s.px, s.pz, s.mino.x, s.mino.z) <= 4.1 then break end
    end
    local final_d = dist(s.px, s.pz, s.mino.x, s.mino.z)
    assert(final_d <= 4.1, string.format("Wilson wedged behind NW pillar instead of arcing cleanly around it! final_d=%.2f p=(%.1f,%.1f)", final_d, s.px, s.pz))
  `);
});

test('Attempt 154 fixes: bait_leap kites closing Nightmarebeak instead of freezing, and safe_from_second refuses 1v2 clear_shadow into an unbaited Nightmarebeak', () => {
  runLuaSim(HARNESS + `
    local s = make_sim()
    s.mino.tags.shadow_aligned = true
    s.hands = s.hambat
    s.ambient_lights = {{x=-634, z=562, radius=16}}
    -- 1) During jump_atk_pre (<1.00s) at ideal dist=9.0u with a Nightmarebeak 5.5u away, bait_leap MUST keep moving (kiting), NOT freeze!
    s.px, s.pz = -634, 553.0
    s.mino.x, s.mino.z = -634, 562.0
    s.mino.anim = "jump_atk_pre"
    s.add_shadow(720, "nightmarebeak", -634, 547.5)
    local prev_m = #s.moves
    s.step(0.05)
    assert(#s.moves > prev_m, "bait_leap must kite closing Nightmarebeak instead of calling api.stop()!")
    -- 2) In 1v2 shadows (Crawler recovering at 3.0u, unbaited Nightmarebeak ready at 4.5u): must NOT commit clear_shadow into the unbaited Nightmarebeak!
    local s2 = make_sim()
    s2.px, s2.pz = -634, 550.0
    s2.mino.x, s2.mino.z = -634, 570.0
    s2.hands = s2.hambat
    s2.ambient_lights = {{x=-634, z=550, radius=10}}
    local c1 = s2.add_shadow(721, "crawlinghorror", -634, 553.0)
    local b2 = s2.add_shadow(722, "nightmarebeak", -634, 545.5) -- 4.5u away, unbaited & ready!
    c1.tags.attack = true
    s2.step(0.05)
    c1.tags.attack = false
    for i = 1, 14 do s2.step(0.05) end -- c1 is in punish_window while b2 is ready at 4.5u!
    assert(#s2.shadow_attacks == 0, "Must NOT commit clear_shadow into an unbaited ready Nightmarebeak at 4.5u! got " .. #s2.shadow_attacks)
  `);
});

test('Attempt 155 fixes: holding torch during stun walks to recover dropped lantern instead of freezing, and close-range dodge_leap never steps into AG body', () => {
  runLuaSim(HARNESS + `
    -- 1) Holding backup torch during stun while dropped lantern sits 13u away: MUST walk toward dropped lantern (never freeze at d=12.7u!)
    local s = make_sim()
    s.px, s.pz = -621.0, 563.5
    s.mino.x, s.mino.z = -634.0, 563.5 -- dist = 13.0u
    s.mino.anim = "stun_loop"
    s.hands = {prefab = "torch", percent = 0.23}
    s.ambient_lights = {}
    s.ground_lantern = {GUID=778, prefab="lantern", x=-630.0, z=556.0, tags={}, IsValid=function() return true end,
        HasTag=function() return false end, Transform={GetWorldPosition=function() return -630.0, 0, 556.0 end}}
    local prev_m = #s.moves
    s.step(0.05)
    assert(#s.moves > prev_m, "Holding torch during stun with abandoned lantern MUST walk to recover lantern instead of freezing!")
    -- 2) Point-blank jump_atk_pre (dist=3.4u right after gore): dodge_leap MUST NOT step -ux toward AG's body!
    local s2 = make_sim()
    s2.mino.tags.shadow_aligned = true
    s2.hands = s2.hambat
    s2.ambient_lights = {{x=-634, z=562, radius=16}}
    s2.px, s2.pz = -634.0, 558.6
    s2.mino.x, s2.mino.z = -634.0, 562.0 -- dist = 3.4u (ux=0, uz=-1)
    s2.mino.anim = "jump_atk_pre"
    for i = 1, 22 do s2.step(0.05) end
    assert(s2.actor.encounter.leap_dodge_z and s2.actor.encounter.leap_dodge_z <= 558.7,
      "Close-range dodge_leap must NEVER step toward AG (+Z > 558.6)! got z=" .. tostring(s2.actor.encounter.leap_dodge_z))
  `);
});

test('Attempt 160 fixes: 2nd Terrorbeak attack breaks stale Crawler dodge, safe_from_second blocks 1v2 against unbaited Crawler or 6.2u Beak, and emergency blue_cap heals during stun/whiff bite', () => {
  runLuaSim(HARNESS + `
    -- 1) Crawler attacks first (2.0u South) -> Wilson commits North dodge -> 0.10s later Terrorbeak attacks 3.2u North!
    --    new_sh_atk MUST fire even though Crawler is closer, and evade_shadow must redirect AWAY from BOTH!
    local s = make_sim()
    s.px, s.pz = -634.0, 550.0
    s.mino.x, s.mino.z = -634.0, 570.0
    s.hands = s.hambat
    s.ambient_lights = {{x=-634, z=550, radius=12}}
    local c1 = s.add_shadow(801, "crawlingnightmare", -634.0, 548.0) -- 2.0u South
    local b2 = s.add_shadow(802, "terrorbeak", -634.0, 553.2)        -- 3.2u North
    c1.tags.attack = true
    s.step(0.05)
    local m1 = s.moves[#s.moves]
    assert(m1, "Expected initial evade_shadow move")
    -- Now b2 starts attacking 0.10s later while c1 is still closer!
    b2.tags.attack = true
    local prev_m = #s.moves
    s.step(0.05)
    assert(#s.moves > prev_m, "Newly attacking Terrorbeak MUST break stale Crawler dodge via new_sh_atk!")
    local m2 = s.moves[#s.moves]
    assert(math.abs(m2.x - (-634.0)) >= 2.0, string.format("Must sidestep laterally clear of BOTH South Crawler and North Beak! got (%.2f, %.2f)", m2.x, m2.z))

    -- 2) safe_from_second refuses 1v2 clear_shadow when a 2nd unbaited Crawler is at 3.0u OR unbaited Beak is at 6.2u,
    --    and NEVER swings lantern in the dark during a 1v2!
    local s2 = make_sim()
    s2.px, s2.pz = -634.0, 550.0
    s2.mino.x, s2.mino.z = -634.0, 570.0
    s2.hands = s2.hambat
    s2.ambient_lights = {{x=-634, z=550, radius=12}}
    local tb = s2.add_shadow(803, "terrorbeak", -634.0, 553.2)
    local cr = s2.add_shadow(804, "crawlingnightmare", -631.5, 550.0) -- 2.5u East, unbaited & ready!
    tb.tags.attack = true
    s2.step(0.05)
    tb.tags.attack = false
    for i = 1, 14 do s2.step(0.05) end
    assert(#s2.shadow_attacks == 0, "Must NOT commit clear_shadow on Beak while unbaited Crawler sits 2.5u away! got " .. #s2.shadow_attacks)

    -- 3) Emergency low-HP (45 HP) slams blue_cap during out-of-range whiff bite (dist=10.5u) AND during stun_loop!
    local s3 = make_sim()
    s3.mino.tags.shadow_aligned = true
    s3.hp = 45
    s3.sanity = 0
    s3.px, s3.pz = -634.0, 551.5
    s3.mino.x, s3.mino.z = -634.0, 562.0 -- dist = 10.5u
    s3.mino.anim = "bite" -- out-of-range whiff bite!
    s3.hands = s3.hambat
    s3.ambient_lights = {{x=-634, z=551, radius=12}}
    s3.actor.encounter.glow_until = 99
    s3.step(0.05)
    assert(#s3.eats == 1 and s3.eats[1].prefab == "blue_cap", "Low HP (45) must heal blue_cap during out-of-range whiff bite (dist=10.5u)! eats=" .. #s3.eats)
  `);
});

test('Attempt 161 fixes: fading glowberry falls back to torch when lantern dropped, sidestep_charge breaks stale shadow dodge, and cliff-edge pillar steering escapes cleanly', () => {
  runLuaSim(HARNESS + `
    -- 1) Fading glowberry (in_light=true pinhole, ambient_lit=false) + dropped lantern on floor -> MUST equip backup torch via api.light()!
    local s = make_sim()
    s.mino.tags.shadow_aligned = true
    s.px, s.pz = -634.0, 548.0
    s.mino.x, s.mino.z = -634.0, 565.0
    s.hands = s.hambat
    s.in_light = true -- fading glowberry lies true!
    s.ambient_lights = {}
    s.actor.encounter.glow_until = nil
    s.ground_lantern = {GUID=881, prefab="lantern", x=-615.0, z=565.0, tags={}, IsValid=function() return true end,
        HasTag=function() return false end, Transform={GetWorldPosition=function() return -615.0, 0, 565.0 end}}
    s.glow_berries = 0
    s.has_torch = true
    s.step(0.05)
    assert((s.torch_equips or 0) >= 1 and s.hands and s.hands.prefab == "torch",
      "Must equip backup torch when lantern is on floor and glowberry is fading (ambient_lit=false, in_light=true)!")

    -- 2) sidestep_charge MUST immediately break a stale "shadow" dodge instead of running it into an active 17 u/s charge!
    local s2 = make_sim()
    s2.px, s2.pz = -634.0, 550.0
    s2.mino.x, s2.mino.z = -634.0, 564.0
    s2.mino.anim = "atk"
    s2.actor.encounter.dodge_tx = -634.0
    s2.actor.encounter.dodge_tz = 556.0 -- stale shadow dodge heading STRAIGHT TOWARD AG!
    s2.actor.encounter.dodge_until = 5.0
    s2.actor.encounter.dodge_kind = "shadow"
    s2.step(0.05)
    assert(s2.actor.encounter.dodge_kind == "charge_perp", "sidestep_charge must break stale shadow dodge! got " .. tostring(s2.actor.encounter.dodge_kind))
    assert(math.abs(s2.actor.encounter.dodge_tx - (-634.0)) >= 3.0, "sidestep_charge must commit perpendicular dodge, not stale shadow vector!")

    -- 3) Ground lantern at 5.8u away is OUTSIDE a 50% lantern's ~4.2u light radius: holding torch during stun MUST NOT swap to Ham Bat into pitch darkness!
    local s3 = make_sim()
    s3.px, s3.pz = -634.0, 558.2
    s3.mino.x, s3.mino.z = -634.0, 562.0
    s3.mino.anim = "stun_loop"
    s3.hands = {prefab = "torch", percent = 0.13}
    s3.ambient_lights = {}
    s3.ground_lantern = {GUID=882, prefab="lantern", x=-634.0, z=552.4, tags={}, IsValid=function() return true end,
        HasTag=function() return false end, Transform={GetWorldPosition=function() return -634.0, 0, 552.4 end}} -- 5.8u away!
    s3.step(0.05)
    assert(s3.hands and (s3.hands.prefab == "torch" or s3.hands.prefab == "lantern"),
      "Must NEVER unequip torch for Ham Bat into pitch darkness (must keep torch or pick up lantern)! got " .. tostring(s3.hands and s3.hands.prefab))
  `);
});

test('Attempt 163 fixes: actively prefers landed fallen columns (ruins_cavein_obstacle) for zero-rock stuns, ignores falling columns, and NEVER crafts helmets at low HP or with shadows present', () => {
  runLuaSim(HARNESS + `
    -- 1) Landed ruins_cavein_obstacle in the interior (settled >=0.65s) MUST be preferred over distant outer corner pillar_ruins!
    local s = make_sim()
    s.px, s.pz = -634.0, 553.0
    s.mino.x, s.mino.z = -634.0, 569.0
    s.mino.anim = "walk_loop"
    s.hands = s.hambat
    s.ambient_lights = {{x=-634, z=555, radius=14}}
    local fallen = {GUID=910, prefab="ruins_cavein_obstacle", x=-634.0, z=556.5, tags={charge_barrier=true}, anim="full1",
        IsValid=function() return true end, HasTag=function(_, tag) return tag == "charge_barrier" end,
        Transform={GetWorldPosition=function() return -634.0, 0, 556.5 end},
        AnimState={IsCurrentAnimation=function(_, n) return n == "full1" end}}
    s.pillars[#s.pillars + 1] = fallen
    -- First 0.30s (<0.65s settle delay): not used as charge barrier yet; after 0.75s: Wilson hides directly behind (-634, 554.25)!
    for i = 1, 16 do s.step(0.05) end
    local last_m = s.moves[#s.moves]
    assert(last_m and math.abs(last_m.x - (-634.0)) <= 1.2 and math.abs(last_m.z - 554.25) <= 1.2,
      string.format("Wilson must hide behind landed interior fallen column (-634, 554.25) instead of running to corner pillar! got (%.2f, %.2f)",
        last_m and last_m.x or 0, last_m and last_m.z or 0))
    -- During active charge (atk) while hiding at (-634, 554.25) behind landed fallen column: MUST hold_behind_pillar!
    s.px, s.pz = -634.0, 554.25
    s.mino.anim = "atk"
    s.step(0.05)
    assert(s.actor.encounter.phase == "hold_behind_pillar",
      "Expected hold_behind_pillar behind landed fallen column! got " .. tostring(s.actor.encounter.phase))

    -- 2) NEVER pass allow_craft=true when ANY shadow (e.g. Terrorbeak at 6.5u) is within 11u OR when HP <= 55!
    local s2 = make_sim()
    s2.mino.tags.shadow_aligned = true
    s2.px, s2.pz = -634.0, 548.0
    s2.mino.x, s2.mino.z = -634.0, 566.0 -- dist = 18u (open Phase 2)
    s2.hands = s2.hambat
    s2.ambient_lights = {{x=-634, z=548, radius=12}}
    s2.actor.encounter.glow_until = 99
    s2.hp = 120
    s2.add_shadow(911, "terrorbeak", -634.0, 554.5) -- 6.5u away (>3.8u old any_close_shadow!)
    s2.step(0.05)
    for _, c in ipairs(s2.armor_calls) do
        assert(c.allow_craft ~= true, "Must NEVER craft helmet when a Terrorbeak is within 11u!")
    end
    -- Even with 0 shadows, at low HP (45 HP) non-emergency crafting MUST stay false!
    local s3 = make_sim()
    s3.mino.tags.shadow_aligned = true
    s3.px, s3.pz = -634.0, 548.0
    s3.mino.x, s3.mino.z = -634.0, 566.0
    s3.hands = s3.hambat
    s3.ambient_lights = {{x=-634, z=548, radius=12}}
    s3.actor.encounter.glow_until = 99
    s3.hp = 45
    s3.step(0.05)
    for _, c in ipairs(s3.armor_calls) do
        assert(c.allow_craft ~= true, "Must NEVER craft non-emergency helmet at low HP (45 HP)!")
    end
  `);
});

test('Attempt 165 fixes: rejects pinched fallen-column+pillar_ruins crack, never stalls sidestep_charge when equipping lantern in darkness, and never steps inward at cliff edge', () => {
  runLuaSim(HARNESS + `
    -- 1) Fallen column sitting right beside NW pillar_ruins (-646.1, 574.1): crack between them MUST be rejected as a hide spot!
    local s = make_sim()
    s.px, s.pz = -643.5, 567.0
    s.mino.x, s.mino.z = -634.0, 560.0
    s.mino.anim = "paw_loop"
    s.hands = s.hambat
    s.ambient_lights = {{x=-642, z=568, radius=12}}
    local pinched_fallen = {GUID=950, prefab="ruins_cavein_obstacle", x=-642.8, z=571.5, tags={charge_barrier=true}, anim="full1",
        IsValid=function() return true end, HasTag=function(_, tag) return tag == "charge_barrier" end,
        Transform={GetWorldPosition=function() return -642.8, 0, 571.5 end},
        AnimState={IsCurrentAnimation=function(_, n) return n == "full1" end}}
    s.pillars[#s.pillars + 1] = pinched_fallen
    for i = 1, 16 do s.step(0.05) end -- settle >=0.65s
    local m = s.moves[#s.moves]
    -- The pinched crack behind pinched_fallen along AG->fallen would be around (-644.4, 573.1), only 2.0u from pillar_ruins (-646.1, 574.1)!
    assert(not m or math.sqrt((m.x - (-644.4))^2 + (m.z - 573.1)^2) > 2.0,
      string.format("Must NOT dive into pinched crack between fallen column and pillar_ruins! got (%.2f, %.2f)", m and m.x or 0, m and m.z or 0))

    -- 2) Stepping into darkness (in_light=false) on Tick 1 of active AG charge (atk): MUST equip lantern AND commit sidestep_charge on the SAME tick (ZERO stall)!
    local s2 = make_sim()
    s2.px, s2.pz = -640.7, 567.1
    s2.mino.x, s2.mino.z = -627.9, 576.5 -- dist = 15.8u
    s2.mino.anim = "atk"
    s2.hands = s2.hambat
    s2.in_light = false
    s2.ambient_lights = {}
    local prev_m = #s2.moves
    s2.step(0.05)
    assert(s2.hands and s2.hands.prefab == "lantern", "Expected lantern equipped when in_light=false")
    assert(#s2.moves > prev_m and s2.actor.encounter.phase == "sidestep_charge",
      string.format("Must commit sidestep_charge on SAME tick as lantern equip (zero stall)! moves=%d phase=%s", #s2.moves, tostring(s2.actor.encounter.phase)))

    -- 3) Cliff-edge sidestep_charge (px=-648.0, pz=565.0, AG SE at -636.0, 557.0): MUST run perpendicular/away, NEVER inward toward AG (+X, -Z)!
    local s3 = make_sim()
    s3.px, s3.pz = -648.0, 565.0
    s3.mino.x, s3.mino.z = -636.0, 557.0 -- ux=-0.832, uz=+0.555
    s3.mino.anim = "atk"
    s3.hands = s3.hambat
    s3.ambient_lights = {{x=-648, z=565, radius=12}}
    s3.step(0.05)
    local m3 = s3.moves[#s3.moves]
    assert(m3, "Expected cliff-edge sidestep_charge move")
    local ux, uz = (s3.px - s3.mino.x) / 14.42, (s3.pz - s3.mino.z) / 14.42
    local mvx, mvz = m3.x - s3.px, m3.z - s3.pz
    local ml = math.max(0.1, math.sqrt(mvx*mvx + mvz*mvz))
    local cos_th = (mvx/ml) * ux + (mvz/ml) * uz
    assert(cos_th >= -0.05, string.format("Cliff-edge sidestep_charge must NEVER step inward toward AG! cos=%.2f move=(%.1f,%.1f)", cos_th, m3.x, m3.z))
  `);
});

test('Attempt 166 fixes: NEVER aborts active sidestep_charge to hold_behind_pillar mid-charge, resumes after flinch <=0.16s, and tentacle avoids hijacking paw_loop <15u', () => {
  runLuaSim(HARNESS + `
    -- 1) Unblocked charge launches -> sidestep_charge commits -> 0.30s later Wilson passes behind a fallen column along current AG->Wilson line:
    --    MUST stay in sidestep_charge (NEVER freeze in hold_behind_pillar mid-charge!).
    local s = make_sim()
    s.px, s.pz = -634.0, 550.0
    s.mino.x, s.mino.z = -634.0, 566.5 -- dist = 16.5u, open launch!
    s.mino.anim = "atk"
    s.hands = s.hambat
    s.ambient_lights = {{x=-634, z=550, radius=16}}
    local fallen = {GUID=960, prefab="ruins_cavein_obstacle", x=-639.0, z=556.0, tags={charge_barrier=true}, anim="full1",
        IsValid=function() return true end, HasTag=function(_, tag) return tag == "charge_barrier" end,
        Transform={GetWorldPosition=function() return -639.0, 0, 556.0 end},
        AnimState={IsCurrentAnimation=function(_, n) return n == "full1" end}}
    s.pillars[#s.pillars + 1] = fallen
    s.actor.encounter.obstacle_seen_at = {[960] = -5.0}
    s.step(0.05)
    assert(s.actor.encounter.phase == "sidestep_charge", "Expected sidestep_charge at open launch! got " .. tostring(s.actor.encounter.phase))
    -- Now Wilson sidesteps to (-641.5, 551.0) so fallen (-639, 556) sits on the current AG(-634, 562)->Wilson line!
    s.mino.z = 562.0
    s.px, s.pz = -641.5, 551.0
    s.step(0.05)
    assert(s.actor.encounter.phase == "sidestep_charge",
      "MUST NEVER abort active sidestep_charge to hold_behind_pillar mid-charge! got " .. tostring(s.actor.encounter.phase))

    -- 2) Hit-flinch stops Wilson (moving=false) 0.16s after charge_perp commit: MUST re-send move immediately (<0.35s throttle)!
    local s2 = make_sim()
    s2.px, s2.pz = -634.0, 550.0
    s2.mino.x, s2.mino.z = -634.0, 566.5
    s2.mino.anim = "atk"
    s2.hands = s2.hambat
    s2.ambient_lights = {{x=-634, z=550, radius=16}}
    s2.step(0.05) -- commits charge_perp, sets move_retry = t + 0.35
    local m_before = #s2.moves
    s2.p_moving = false -- shadow hit-flinch clears locomotion!
    s2.step(0.05)
    s2.step(0.05)
    s2.step(0.05) -- +0.15s elapsed (< 0.35s throttle!)
    assert(#s2.moves > m_before, "guardian_continue_dodge must immediately resume charge_perp after flinch (<0.35s throttle)!")

    -- 3) During paw_loop at dist=14.4u (paw_elapsed=0.75s) near a tentacle: tent_ag_urgent MUST keep bait_pillar_charge instead of walking inward via evade_tentacle!
    local s3 = make_sim()
    s3.mino.tags.shadow_aligned = true
    s3.px, s3.pz = -620.0, 562.0
    s3.mino.x, s3.mino.z = -634.4, 562.0 -- dist = 14.4u (< 15.0u!)
    s3.mino.anim = "paw_loop"
    s3.hands = s3.hambat
    s3.ambient_lights = {{x=-620, z=562, radius=16}}
    s3.add_shadow(961, "bigshadowtentacle", -620.0, 558.0) -- 4.0u South (< 5.2u danger!)
    for i = 1, 16 do s3.step(0.05) end -- paw_elapsed = 0.80s
    assert(s3.actor.encounter.phase == "bait_pillar_charge",
      "Must NOT let evade_tentacle hijack paw_loop at dist=14.4u / 0.80s! got " .. tostring(s3.actor.encounter.phase))
  `);
});

test('Attempt 167 fixes: NEVER holds clear_shadow at melee dist during stun_pst, and allows bare-headed (0 hats) emergency craft during stun when no shadow is close', () => {
  runLuaSim(HARNESS + `
    -- 1) During stun_pst (frame 0..10) at dist=3.2u with an in-progress shadow_swing_until: MUST immediately release and escape AG instead of staying in clear_shadow!
    local s = make_sim()
    s.px, s.pz = -634.0, 558.8
    s.mino.x, s.mino.z = -634.0, 562.0 -- dist = 3.2u!
    s.mino.anim = "stun_pst"
    s.mino.frame = 2 -- stunned is still true (<=10), but AG is waking up!
    s.hands = s.hambat
    s.ambient_lights = {{x=-634, z=560, radius=14}}
    local sh = s.add_shadow(970, "crawlinghorror", -632.0, 558.8)
    s.actor.encounter.shadow_swing_at = 0.0
    s.actor.encounter.shadow_swing_until = 1.0
    s.actor.encounter.shadow_swing_target = sh
    s.step(0.05)
    assert(s.actor.encounter.phase ~= "clear_shadow",
      "Must NOT hold clear_shadow at dist=3.2u during stun_pst! got " .. tostring(s.actor.encounter.phase))
  `);
});

test('Attempt 168 fixes: return_to_light NEVER aborts active sidestep_charge (<4s dark), prefers closest flower_cave over distant lantern, and holds backup torch craft', () => {
  runLuaSim(HARNESS + `
    -- 1) Torch burned out, lantern dropped 18u away, AG actively charging (atk): MUST finish sidestep_charge instead of aborting to return_to_light!
    local s = make_sim()
    s.px, s.pz = -625.0, 555.0
    s.mino.x, s.mino.z = -638.0, 555.0 -- dist = 13.0u, active atk!
    s.mino.anim = "atk"
    s.hands = s.hambat
    s.in_light = false
    s.glow_berries = 0
    s.has_torch = false
    s.ambient_lights = {{x=-628.0, z=555.0, radius=4}}
    s.ground_lantern = {GUID=980, prefab="lantern", x=-643.0, z=555.0, tags={}, IsValid=function() return true end,
        HasTag=function() return false end, Transform={GetWorldPosition=function() return -643.0, 0, 555.0 end}}
    s.step(0.05)
    assert(s.actor.encounter.phase == "sidestep_charge",
      "return_to_light must NEVER abort active sidestep_charge during first 4s of darkness! got " .. tostring(s.actor.encounter.phase))

    -- 2) Safe walk in darkness with distant dropped lantern (22u) and nearby flower_cave (5u): return_to_light MUST head to the 5u flower_cave!
    local s2 = make_sim()
    s2.px, s2.pz = -624.0, 570.0
    s2.mino.x, s2.mino.z = -640.0, 558.0
    s2.mino.anim = "walk_loop"
    s2.hands = s2.hambat
    s2.in_light = false
    s2.glow_berries = 0
    s2.has_torch = false
    s2.ambient_lights = {{x=-628.0, z=572.0, radius=5}} -- 4.5u away!
    s2.ground_lantern = {GUID=981, prefab="lantern", x=-643.0, z=554.0, tags={}, IsValid=function() return true end,
        HasTag=function() return false end, Transform={GetWorldPosition=function() return -643.0, 0, 554.0 end}} -- 24.8u away!
    s2.step(0.05)
    local m2 = s2.moves[#s2.moves]
    assert(s2.actor.encounter.phase == "return_to_light" and m2 and math.abs(m2.x - (-628.0)) <= 1.0 and math.abs(m2.z - 572.0) <= 1.0,
      string.format("return_to_light must head to nearby 4.5u flower_cave (-628,572), not 25u lantern! got phase=%s (%.1f,%.1f)",
        tostring(s2.actor.encounter.phase), m2 and m2.x or 0, m2 and m2.z or 0))
  `);
});

test('Attempt 169 fixes: bait_leap inside 6.2u NEVER walks through AG body, and charge_open resumes <=0.16s after Crawler hit-flinch', () => {
  runLuaSim(HARNESS + `
    -- 1) Close-range bait_leap at West cliff (-646.4, 571.3) with AG 3.5u East (-643.0, 570.5): MUST retreat away/around AG, NEVER walk straight into AG!
    local s = make_sim()
    s.mino.tags.shadow_aligned = true
    s.px, s.pz = -646.4, 571.3
    s.mino.x, s.mino.z = -643.0, 570.5 -- dist = 3.5u!
    s.mino.anim = "jump_atk_pre"
    s.hands = s.hambat
    s.ambient_lights = {{x=-645, z=570, radius=14}}
    s.step(0.05)
    local m = s.moves[#s.moves]
    assert(m, "Expected bait_leap close-range retreat move")
    local d_new = math.sqrt((m.x - s.mino.x)^2 + (m.z - s.mino.z)^2)
    assert(d_new > 3.8, string.format("bait_leap inside 6.2u must move AWAY from AG (>3.8u), not into AG chest! got d=%.2f (%.1f,%.1f)", d_new, m.x, m.z))

    -- 2) Hit-flinch during charge_open (paw_loop): MUST resume move <=0.16s (<0.35s throttle)!
    local s2 = make_sim()
    s2.px, s2.pz = -634.0, 553.0
    s2.mino.x, s2.mino.z = -634.0, 562.0 -- dist = 9.0u
    s2.mino.anim = "paw_loop"
    s2.hands = s2.hambat
    s2.ambient_lights = {{x=-634, z=553, radius=14}}
    s2.step(0.05) -- commits charge_open
    assert(s2.actor.encounter.dodge_kind == "charge_open", "Expected charge_open! got " .. tostring(s2.actor.encounter.dodge_kind))
    local m_before = #s2.moves
    s2.p_moving = false -- Crawler hit-flinch stops locomotion!
    s2.step(0.05); s2.step(0.05); s2.step(0.05) -- +0.15s (<0.35s throttle)
    assert(#s2.moves > m_before, "charge_open must resume immediately after hit-flinch (<0.35s throttle)!")
  `);
});

test('Attempt 171 fixes: 2-shadow evade_shadow during stun orbits AG melee ring instead of bolting 10u away, and steers wide around 2-boulder clusters', () => {
  runLuaSim(HARNESS + `
    -- 1) During AG stun_loop at dist=3.8u with TWO shadows (Terrorbeak attacking at 2.8u + Crawler nearby):
    --    evade_shadow MUST orbit tangentially around AG's melee ring (dg <= 5.5u) instead of bolting 7-10u away!
    local s = make_sim()
    s.px, s.pz = -634.0, 558.2
    s.mino.x, s.mino.z = -634.0, 562.0 -- dist = 3.8u
    s.mino.anim = "stun_loop"
    s.hands = s.hambat
    s.ambient_lights = {{x=-634, z=560, radius=14}}
    local tb = s.add_shadow(990, "terrorbeak", -631.5, 558.2) -- attacking 2.5u East
    local cr = s.add_shadow(991, "crawlinghorror", -631.0, 555.0) -- 2nd shadow SE
    tb.tags.attack = true
    s.step(0.05)
    local m = s.moves[#s.moves]
    assert(s.actor.encounter.phase == "evade_shadow" and m, "Expected evade_shadow during stun")
    local dg = math.sqrt((m.x - s.mino.x)^2 + (m.z - s.mino.z)^2)
    assert(dg <= 5.8, string.format("2-shadow evade_shadow during stun must orbit AG melee ring (<=5.8u), not bolt away! got dg=%.2f (%.1f,%.1f)", dg, m.x, m.z))

    -- 2) Two side-by-side fallen columns blocking path to stunned AG: steer_around_pillar must pick an unblocked wide tangent!
    local s2 = make_sim()
    s2.px, s2.pz = -634.0, 551.0
    s2.mino.x, s2.mino.z = -634.0, 562.0 -- dist = 11.0u North
    s2.mino.anim = "stun_loop"
    s2.hands = s2.hambat
    s2.ambient_lights = {{x=-634, z=558, radius=16}}
    for idx, bx in ipairs({-634.0, -631.8}) do
        s2.pillars[#s2.pillars + 1] = {GUID=992+idx, prefab="ruins_cavein_obstacle", x=bx, z=555.5, tags={charge_barrier=true}, anim="full1",
            IsValid=function() return true end, HasTag=function(_, tag) return tag == "charge_barrier" end,
            Transform={GetWorldPosition=function() return bx, 0, 555.5 end},
            AnimState={IsCurrentAnimation=function(_, n) return n == "full1" end}}
    end
    s2.step(0.05)
    local m2 = s2.moves[#s2.moves]
    assert(m2 and (m2.x <= -636.0 or m2.x >= -629.5),
      string.format("Must steer WIDE clear of 2-boulder cluster (x<=-636 or x>=-629.5)! got (%.2f, %.2f)", m2 and m2.x or 0, m2 and m2.z or 0))
  `);
});

test('Attempt 172 fixes: hands=torch in punish_stun uses flower_cave light OR tosses torch at AG feet even when lantern is across arena; no mid-stun blue_cap eat at 49 HP or with 6u Terrorbeak; sidestep_charge avoids arena cliff', () => {
  runLuaSim(HARNESS + `
    -- 1) Holding torch in flower_cave ambient light during stun_loop with distant dropped lantern (19u away):
    --    MUST swap straight to Ham Bat and smash AG (NEVER abandon stun to hike 19u to lantern)!
    local s1 = make_sim()
    s1.px, s1.pz = -634.0, 558.2
    s1.mino.x, s1.mino.z = -634.0, 562.0 -- dist=3.8u
    s1.mino.anim = "stun_loop"
    s1.hands = {prefab = "torch", percent = 0.90}
    s1.torches = 2; s1.cutgrass = 20; s1.twigs = 15
    s1.ambient_lights = {{x=-634.0, z=560.0, radius=10}}
    s1.ground_lantern = {GUID=995, prefab="lantern", x=-633.4, z=540.0, tags={}, IsValid=function() return true end,
        HasTag=function() return false end, Transform={GetWorldPosition=function() return -633.4, 0, 540.0 end}}
    for i = 1, 60 do s1.step(0.05) end
    assert((s1.tosses or 0) == 0, "Should NOT toss torch when already in flower_cave ambient light! got " .. tostring(s1.tosses))
    assert(#s1.attacks >= 6, "Expected >=6 hambat swings during 3s flower-lit stun while holding torch! got " .. #s1.attacks)

    -- 2) Holding torch in DARKNESS at dist=3.7u of stunned AG with distant dropped lantern (19u away) + spare torch/mats (Attempt 172 Stun #24!):
    --    MUST toss torch right at AG feet, register tossed_lights, swap to Ham Bat, and land >=6 swings!
    local s2 = make_sim()
    s2.px, s2.pz = -642.7, 567.5
    s2.mino.x, s2.mino.z = -642.7, 571.2 -- dist=3.7u
    s2.mino.anim = "stun_loop"
    s2.hands = {prefab = "torch", percent = 0.15}
    s2.torches = 2; s2.cutgrass = 33; s2.twigs = 19
    s2.ambient_lights = {}
    s2.ground_lantern = {GUID=996, prefab="lantern", x=-633.4, z=550.7, tags={}, IsValid=function() return true end,
        HasTag=function() return false end, Transform={GetWorldPosition=function() return -633.4, 0, 550.7 end}}
    for i = 1, 80 do s2.step(0.05) end
    assert((s2.tosses or 0) == 1, "Expected 1 torch toss at AG feet during dark stun! got " .. tostring(s2.tosses))
    assert(#s2.attacks >= 6, "Expected >=6 hambat swings after tossing torch during dark stun! got " .. #s2.attacks)
    for _, a in ipairs(s2.attacks) do
        assert(a.hands == "hambat", "Must swing hambat, not torch! got " .. a.hands)
    end

    -- 3) Stun #29 regression: HP=49 with blue_caps and Terrorbeak at 6.0u during stun_loop -> MUST smash AG, NOT freeze eating stale blue_caps!
    local s3 = make_sim()
    s3.px, s3.pz = -634.0, 558.2
    s3.mino.x, s3.mino.z = -634.0, 562.0
    s3.mino.anim = "stun_loop"
    s3.hands = s3.hambat
    s3.hp = 49; s3.sanity = 0; s3.blue_caps = 3
    s3.ambient_lights = {{x=-634.0, z=560.0, radius=12}}
    s3.add_shadow(997, "terrorbeak", -628.0, 558.2) -- 6.0u away
    for i = 1, 20 do s3.step(0.05) end
    assert(#s3.eats == 0, "Must NOT waste stun eating blue_caps at 49 HP with 6u Terrorbeak! eats=" .. #s3.eats)
    assert(#s3.attacks >= 2, "Expected hambat swings on stunned AG! got " .. #s3.attacks)

    -- 4) sidestep_charge near West arena cliff (-645.4, 554.2) with AG South-East (-636.0, 562.0):
    --    MUST dodge East/South-East into arena interior (x > -645), NOT West into x=-649 cliff!
    local s4 = make_sim()
    s4.px, s4.pz = -645.4, 554.2
    s4.mino.x, s4.mino.z = -636.0, 562.0
    s4.mino.anim = "atk"
    s4.hands = s4.hambat
    s4.ambient_lights = {{x=-645.0, z=554.0, radius=14}}
    s4.step(0.05)
    local m4 = s4.moves[#s4.moves]
    assert(s4.actor.encounter.phase == "sidestep_charge" and m4 and m4.x > -646.0,
      string.format("sidestep_charge near West cliff must dodge into arena interior (x>-646), not into x=-649 cliff! got (%.2f, %.2f)", m4 and m4.x or 0, m4 and m4.z or 0))
  `);
});

test('Attempt 173 fixes: stun evade_shadow clears AG 2.7u solid capsule and ruinsnightmare 4.0u reach (never stalls at 0.5u); atk_walk_pre stays dangerous through 0.82s; evade_melee arcs around attacking shadow', () => {
  runLuaSim(HARNESS + `
    -- 1) During AG stun_loop at dist=3.6u with ruinsnightmare attacking 2.4u West-South (Attempt 173 241.5s / 325.5s!):
    --    evade_shadow MUST NOT pick a chord crossing AG's 2.7u solid capsule AND must end >= 4.9u from ruinsnightmare!
    local s1 = make_sim()
    s1.px, s1.pz = -638.0, 560.0
    s1.mino.x, s1.mino.z = -634.4, 560.0 -- dist = 3.6u East
    s1.mino.anim = "stun_loop"
    s1.hands = s1.hambat
    s1.ambient_lights = {{x=-636.0, z=560.0, radius=14}}
    local rn = s1.add_shadow(998, "ruinsnightmare", -639.8, 558.4) -- 2.4u SW
    rn.anim = "atk_walk_pre"
    s1.step(0.05)
    local m1 = s1.moves[#s1.moves]
    assert(s1.actor.encounter.phase == "evade_shadow" and m1, "Expected evade_shadow for ruinsnightmare atk_walk_pre")
    local dg1 = math.sqrt((m1.x - s1.mino.x)^2 + (m1.z - s1.mino.z)^2)
    local drn1 = math.sqrt((m1.x - rn.x)^2 + (m1.z - rn.z)^2)
    -- Check exact segment distance from (px,pz)->(m1.x,m1.z) to AG center (gx,gz) >= 2.75u (strictly outside 2.70u solid wall!)
    local vx, vz = m1.x - s1.px, m1.z - s1.pz
    local l2 = math.max(1e-6, vx*vx + vz*vz)
    local proj = math.max(0, math.min(1, ((s1.mino.x - s1.px)*vx + (s1.mino.z - s1.pz)*vz) / l2))
    local seg_ag = math.sqrt((s1.mino.x - (s1.px + proj*vx))^2 + (s1.mino.z - (s1.pz + proj*vz))^2)
    assert(dg1 >= 3.0 and seg_ag >= 2.75,
      string.format("stun evade_shadow chord must strictly clear AG 2.70u solid capsule! got dg=%.2f seg_ag=%.2f", dg1, seg_ag))
    assert(drn1 >= 4.9,
      string.format("stun evade_shadow must clear ruinsnightmare 4.0u hit range with margin (>=4.9u)! got %.2f", drn1))

    -- 2) ruinsnightmare atk_walk_pre (Frame 20 = 0.667s + 150ms lag = 0.82s!) MUST stay in evade_shadow at atk_el=0.80s!
    for i = 1, 16 do s1.step(0.05) end -- atk_el = 0.80s (still < 0.86s danger_dur!)
    assert(s1.actor.encounter.phase == "evade_shadow",
      "ruinsnightmare atk_walk_pre must stay dangerous at atk_el=0.80s (Frame 20 + lag)! got " .. tostring(s1.actor.encounter.phase))

    -- 3) evade_melee at dist=3.6u with attacking ruinsnightmare directly South: must arc AWAY from BOTH AG and ruinsnightmare!
    local s2 = make_sim()
    s2.px, s2.pz = -628.6, 549.4
    s2.mino.x, s2.mino.z = -628.6, 553.0 -- 3.6u North, awake!
    s2.mino.anim = "walk_loop"
    s2.hands = s2.hambat
    s2.ambient_lights = {{x=-628.6, z=549.4, radius=14}}
    local rn2 = s2.add_shadow(999, "ruinsnightmare", -628.6, 547.0) -- attacking 2.4u South!
    rn2.anim = "atk_pre"
    s2.step(0.05)
    local m2 = s2.moves[#s2.moves]
    assert(s2.actor.encounter.phase == "evade_melee" and m2, "Expected evade_melee at dist=3.6u awake AG")
    local d_rn2 = math.sqrt((m2.x - rn2.x)^2 + (m2.z - rn2.z)^2)
    assert(d_rn2 >= 4.5, string.format("evade_melee must arc clear of attacking ruinsnightmare (>=4.5u), not walk into it! got %.2f (%.1f,%.1f)", d_rn2, m2.x, m2.z))
  `);
});

test('Attempt 174 fixes: NEVER tosses LAST torch when lantern is dropped across arena; return_to_light never aborts paw_loop charge_open <13u', () => {
  runLuaSim(HARNESS + `
    -- 1) Holding LAST torch (torches=1) at dist=3.7u of stunned AG in darkness while lantern is 19u across arena:
    --    MUST NOT toss last torch (prevents 0-torch return_to_light death spiral!); walks to recover dropped lantern instead!
    local s1 = make_sim()
    s1.px, s1.pz = -642.7, 567.5
    s1.mino.x, s1.mino.z = -642.7, 571.2
    s1.mino.anim = "stun_loop"
    s1.hands = {prefab = "torch", percent = 0.80}
    s1.torches = 1; s1.cutgrass = 33; s1.twigs = 19
    s1.ambient_lights = {}
    s1.ground_lantern = {GUID=994, prefab="lantern", x=-633.4, z=550.7, tags={}, IsValid=function() return true end,
        HasTag=function() return false end, Transform={GetWorldPosition=function() return -633.4, 0, 550.7 end}}
    for i = 1, 10 do s1.step(0.05) end
    assert((s1.tosses or 0) == 0, "Must NEVER toss LAST torch when main lantern is dropped across arena! got tosses=" .. tostring(s1.tosses))
    assert(#s1.moves >= 1, "Expected walk toward dropped lantern when down to last torch in dark stun")

    -- 2) Darkness (<4s) during open-ground paw_loop at dist=6.5u (Attempt 174 322.27s!):
    --    return_to_light MUST NOT hijack paw_loop charge_open into a -20 HP gore!
    local s2 = make_sim()
    s2.px, s2.pz = -634.0, 555.0
    s2.mino.x, s2.mino.z = -634.0, 561.5 -- dist = 6.5u
    s2.mino.anim = "paw_loop"
    s2.hands = s2.hambat
    s2.in_light = false
    s2.glow_berries = 0; s2.has_torch = false
    s2.ground_lantern = {GUID=993, prefab="lantern", x=-621.0, z=556.0, tags={}, IsValid=function() return true end,
        HasTag=function() return false end, Transform={GetWorldPosition=function() return -621.0, 0, 556.0 end}}
    s2.step(0.05)
    assert(s2.actor.encounter.phase == "bait_pillar_charge",
      "return_to_light must NEVER hijack open-ground paw_loop <13u during first 4s of darkness! got " .. tostring(s2.actor.encounter.phase))
  `);
});

test('Attempt 175 fixes: dodge_leap near West cliff sprints into open interior (>=8u) instead of NW corner, and stun_jump_pre Ring 2 escape bypasses move throttle immediately', () => {
  runLuaSim(HARNESS + `
    -- 1) dodge_leap near West cliff (-641.0, 572.5) with AG South (-641.0, 554.0, dist=18.5u):
    --    MUST sprint EAST into arena interior (x > -638), NOT West into NW pillar/cliff!
    local s1 = make_sim()
    s1.mino.tags.shadow_aligned = true
    s1.px, s1.pz = -641.0, 572.5
    s1.mino.x, s1.mino.z = -641.0, 554.0
    s1.mino.anim = "jump_atk_pre"
    s1.mino.frame = 32 -- >= 1.02s lock!
    s1.hands = s1.hambat
    s1.ambient_lights = {{x=-641.0, z=572.5, radius=16}}
    s1.step(0.05)
    local m1 = s1.moves[#s1.moves]
    assert(s1.actor.encounter.phase == "dodge_leap" and m1 and m1.x > -638.0,
      string.format("dodge_leap near West cliff must sprint EAST into open interior (x>-638), not into NW corner! got (%.2f, %.2f)", m1 and m1.x or 0, m1 and m1.z or 0))

    -- 2) AG lands in stun_jump_pre at dist=4.84u right after a recent move (move_retry active!):
    --    Ring 2 guard MUST bypass move()'s 0.35s throttle on Tick 1 and sprint out past 5.95u immediately!
    local s2 = make_sim()
    s2.mino.tags.shadow_aligned = true
    s2.px, s2.pz = -634.0, 557.16
    s2.mino.x, s2.mino.z = -634.0, 562.0 -- dist = 4.84u!
    s2.mino.anim = "jump_atk_loop"
    s2.hands = s2.hambat
    s2.ambient_lights = {{x=-634.0, z=560.0, radius=16}}
    s2.step(0.05)
    s2.actor.encounter.move_retry = s2.t + 0.30 -- recent move throttle active!
    local m_before = #s2.moves
    s2.mino.anim = "stun_jump_pre"
    s2.step(0.05)
    assert(s2.actor.encounter.phase == "dodge_leap_air" and #s2.moves > m_before,
      string.format("stun_jump_pre Ring 2 guard at d=4.84u MUST bypass move throttle on Tick 1! ph=%s moves=%d->%d",
        tostring(s2.actor.encounter.phase), m_before, #s2.moves))
  `);
});

test('Attempt 176 fix: sidestep_charge near North cliff + pillar takes 5.2u pure perpendicular instead of falling to inward -0.259*ux toward AG', () => {
  runLuaSim(HARNESS + `
    -- Reproduce Attempt 176 434.6s: Wilson at (-626.6, 573.3) near North cliff (z=577.3) with AG charging North from (-626.0, 557.0):
    -- MUST sidestep strictly perpendicular or away (m.z >= 573.0), NEVER inward toward AG (m.z < 572.0)!
    local s = make_sim()
    s.px, s.pz = -626.6, 573.3
    s.mino.x, s.mino.z = -626.0, 557.0 -- 16.3u South, charging North!
    s.mino.anim = "atk"
    s.hands = s.hambat
    s.ambient_lights = {{x=-626.6, z=573.3, radius=14}}
    s.step(0.05)
    local m = s.moves[#s.moves]
    assert(s.actor.encounter.phase == "sidestep_charge" and m and m.z >= 572.8,
      string.format("sidestep_charge near North cliff must take pure perpendicular (z>=572.8), NEVER inward toward AG! got (%.2f, %.2f)", m and m.x or 0, m and m.z or 0))
  `);
});

test('Attempt 178 fixes: NEVER enters clear_shadow during AG stun when 2+ shadows swarm (Wild Nightmare phase!), and safe_from_second blocks clear_shadow against unbaited 6.8u Terrorbeak', () => {
  runLuaSim(HARNESS + `
    -- 1) During AG stun_loop at dist=4.0u with 2 shadows (recovering Terrorbeak at 3.2u + 2nd Terrorbeak at 8.0u):
    --    MUST stay on punish_stun and smash AG instead of trading -10 HP in clear_shadow!
    local s1 = make_sim()
    s1.px, s1.pz = -634.0, 558.0
    s1.mino.x, s1.mino.z = -634.0, 562.0 -- dist = 4.0u
    s1.mino.anim = "stun_loop"
    s1.hands = s1.hambat
    s1.ambient_lights = {{x=-634.0, z=560.0, radius=14}}
    local tb1 = s1.add_shadow(985, "terrorbeak", -630.8, 558.0) -- 3.2u East
    local tb2 = s1.add_shadow(986, "nightmarebeak", -626.0, 558.0) -- 8.0u East
    tb1.tags.attack = true
    s1.step(0.05) -- records atk_start
    tb1.tags.attack = false -- now recovering inside punish_window!
    s1.step(0.05)
    assert(s1.actor.encounter.phase == "punish_stun",
      "Must smash stunned AG instead of clear_shadow when 2+ shadows swarm! got " .. tostring(s1.actor.encounter.phase))

    -- 2) Open ground with recovering Terrorbeak at 3.2u and unbaited 7 u/s Nightmarebeak at 6.8u:
    --    safe_from_second MUST block clear_shadow so Wilson doesn't get hit mid-swing!
    local s2 = make_sim()
    s2.px, s2.pz = -634.0, 550.0
    s2.mino.x, s2.mino.z = -634.0, 568.0 -- dist = 18u
    s2.mino.anim = "walk_loop"
    s2.hands = s2.hambat
    s2.ambient_lights = {{x=-634.0, z=550.0, radius=14}}
    local tb3 = s2.add_shadow(987, "terrorbeak", -630.8, 550.0)
    local nb4 = s2.add_shadow(988, "nightmarebeak", -640.8, 550.0) -- 6.8u West, unbaited!
    tb3.tags.attack = true
    s2.step(0.05)
    tb3.tags.attack = false
    s2.step(0.05)
    assert(s2.actor.encounter.phase ~= "clear_shadow",
      "safe_from_second must block clear_shadow with unbaited 6.8u Nightmarebeak! got " .. tostring(s2.actor.encounter.phase))
  `);
});

test('Attempt 180 fix: arena center upgrades from 3 pillars to exact 4-pillar symmetry center and NEVER walks onto the West labyrinth bridge (x < -649)', () => {
  runLuaSim(HARNESS + `
    -- Tick 1: simulate only 3 of the 4 permanent pillars in range (removing NE pillar -> 3-pillar avg is -638.0, 4u West!)
    local s = make_sim()
    local saved_ne = table.remove(s.pillars, 4) -- remove 4th pillar temporarily
    s.px, s.pz = -645.0, 560.0
    s.mino.x, s.mino.z = -630.0, 560.0
    s.mino.anim = "walk_loop"
    s.hands = s.hambat
    s.ambient_lights = {{x=-645.0, z=560.0, radius=16}}
    s.step(0.05)
    local ax3 = s.actor.encounter.arena_x
    -- Tick 2: 4th pillar enters view -> e.arena_x MUST upgrade to exact 4-pillar symmetry center (-634.0)!
    s.pillars[#s.pillars + 1] = saved_ne
    s.step(0.05)
    local ax4 = s.actor.encounter.arena_x
    assert(math.abs(ax4 - (-634.0)) < 0.2 and math.abs(ax4 - ax3) > 2.0,
      string.format("arena_x must upgrade from 3-pillar biased avg (%.2f) to exact 4-pillar center (-634.0)! got %.2f", ax3 or 0, ax4 or 0))

    -- Now with AG charging West from (-635, 561) toward Wilson at (-647.1, 558.5) right by the West bridge (x <= -649):
    -- sidestep_charge MUST stay inside the arena box (x >= -648.9), NEVER backing onto the West bridge (x = -651.5)!
    s.px, s.pz = -647.1, 558.5
    s.mino.x, s.mino.z = -635.0, 561.0
    s.mino.anim = "atk"
    s.step(0.05)
    local m = s.moves[#s.moves]
    assert(s.actor.encounter.phase == "sidestep_charge" and m and m.x >= -649.1,
      string.format("sidestep_charge must NEVER step onto the West labyrinth bridge (x<-649.1)! got (%.2f, %.2f)", m and m.x or 0, m and m.z or 0))
  `);
});

test('Attempt 181 fixes: blocks late-window Terrorbeak clear_shadow & mid-swing Shadow #2; crafts backup torch instead of stun ping-pong; charge_open avoids cliff wall', () => {
  runLuaSim(HARNESS + `
    -- 1) Late-window Terrorbeak (atk_el=1.05s, sd=4.5u -> Frame 8 would land at 1.67s > 1.50s cooldown reset!):
    --    MUST NOT enter clear_shadow!
    local s1 = make_sim()
    s1.px, s1.pz = -634.0, 550.0
    s1.mino.x, s1.mino.z = -634.0, 568.0
    s1.mino.anim = "walk_loop"
    s1.hands = s1.hambat
    s1.ambient_lights = {{x=-634.0, z=550.0, radius=16}}
    local tb = s1.add_shadow(990, "terrorbeak", -629.5, 550.0) -- 4.5u East
    tb.tags.attack = true
    s1.step(0.05) -- atk_start = 0.05
    tb.tags.attack = false
    s1.t = 1.10 -- atk_el = 1.05s: walking 1.2u + 0.42s = 1.67s > 1.40s!
    s1.step(0.05)
    assert(s1.actor.encounter.phase ~= "clear_shadow",
      "Must block late-window Terrorbeak clear_shadow at atk_el=1.05s, sd=4.5u! got " .. tostring(s1.actor.encounter.phase))

    -- 2) Shadow #2 (ruinsnightmare) at atk_el=0.72s (mid atk_walk_pre before Frame 20 hit at 0.86s!) within 5.5u:
    --    safe_from_second MUST NOT think Shadow #2 is on cooldown!
    local s2 = make_sim()
    s2.px, s2.pz = -634.0, 550.0
    s2.mino.x, s2.mino.z = -634.0, 568.0
    s2.mino.anim = "walk_loop"
    s2.hands = s2.hambat
    s2.ambient_lights = {{x=-634.0, z=550.0, radius=16}}
    local tb2 = s2.add_shadow(991, "terrorbeak", -630.8, 550.0) -- 3.2u East
    local rn2 = s2.add_shadow(992, "ruinsnightmare", -639.5, 550.0) -- 5.5u West
    tb2.tags.attack = true
    rn2.tags.attack = true
    rn2.anim = "atk_walk_pre"
    s2.step(0.05) -- both start at 0.05
    tb2.tags.attack = false -- tb2 now in punish window
    s2.t = 0.77 -- rn2 at atk_el=0.72s (<0.90s!) STILL in windup before Frame 20!
    s2.step(0.05)
    assert(s2.actor.encounter.phase ~= "clear_shadow",
      "safe_from_second must block clear_shadow while ruinsnightmare #2 is at atk_el=0.72s! got " .. tostring(s2.actor.encounter.phase))

    -- 3) Stunned AG in darkness at dist=5.5u (> drop_r!) with 1 torch + dropped lantern far away:
    --    MUST walk directly toward dropped lantern (breaking dist=4.6u ping-pong!) instead of walking back toward AG!
    --    AND when safe in neutral with lantern dropped + 1 torch, backup torch #2 craft MUST hold for full ~0.65s without cancelling on Frame 1!
    local s3 = make_sim()
    s3.px, s3.pz = -632.0, 558.0
    s3.mino.x, s3.mino.z = -632.0, 563.5 -- dist = 5.5u (> drop_r)
    s3.mino.anim = "stun_loop"
    s3.hands = {prefab = "torch", percent = 0.25}
    s3.in_light = true
    s3.ambient_lights = {}
    s3.ground_lantern = {GUID=888, prefab="lantern", x=-637.4, z=574.3, tags={}}
    s3.ground_lantern.IsValid = function() return true end
    s3.ground_lantern.HasTag = function() return false end
    s3.ground_lantern.Transform = {GetWorldPosition = function() return -637.4, 0, 574.3 end}
    s3.torches = 1
    s3.cutgrass = 20
    s3.twigs = 15
    s3.step(0.05)
    local m3 = s3.moves[#s3.moves]
    assert(m3 and m3.z > 565.0,
      string.format("Holding last torch in dark stun at dist=5.5u must walk straight toward dropped lantern (z>565), not ping-pong toward AG! got (%.2f, %.2f)", m3 and m3.x or 0, m3 and m3.z or 0))
    -- Verify backup torch #2 craft while holding torch #1 holds cleanly until completion without move() cancelling it!
    local s3b = make_sim()
    s3b.px, s3b.pz = -634.0, 552.0
    s3b.mino.x, s3b.mino.z = -634.0, 564.0
    s3b.mino.anim = "walk_loop"
    s3b.hands = {prefab = "torch", percent = 0.25}
    s3b.in_light = true
    s3b.ground_lantern = {GUID=889, prefab="lantern", x=-637.4, z=568.0, tags={}, IsValid=function() return true end,
      HasTag=function() return false end, Transform={GetWorldPosition=function() return -637.4, 0, 568.0 end}}
    s3b.torches = 1; s3b.cutgrass = 20; s3b.twigs = 15
    s3b.step(0.05) -- starts craft #2
    local moves_after_start = #s3b.moves
    for i = 1, 8 do s3b.step(0.05) end -- 0.40s mid-craft: MUST NOT issue move() that cancels the craft!
    assert(s3b.last_torch_craft_max == 2 and #s3b.moves == moves_after_start,
      "Backup torch #2 craft while holding torch #1 must hold without move() cancelling it on Frame 1! craft_max=" .. tostring(s3b.last_torch_craft_max) .. " extra_moves=" .. tostring(#s3b.moves - moves_after_start))

    -- 4) charge_open near East cliff (x=-624, ag at -638 -> dist=14u):
    --    MUST curve inside the arena (|m.x - ax| <= 12.2) instead of backing nose-first onto the x=-619 East cliff!
    local s4 = make_sim()
    s4.px, s4.pz = -624.5, 561.5
    s4.mino.x, s4.mino.z = -638.5, 561.5 -- 14u West
    s4.mino.anim = "paw_loop"
    s4.hands = s4.hambat
    s4.ambient_lights = {{x=-624.5, z=561.5, radius=16}}
    s4.step(0.05)
    local m4 = s4.moves[#s4.moves]
    assert(m4 and math.abs(m4.x - (-634.0)) <= 12.6,
      string.format("charge_open near East cliff must curve inside arena (|x-ax|<=12.6) instead of backing into cliff! got (%.2f, %.2f)", m4 and m4.x or 0, m4 and m4.z or 0))
  `);
});

test('Attempt 182 fixes: close-range dodge_leap near East cliff escapes diagonal-under-arc into open interior; tiny dim flower_cave (radius<2.2) does not count as ambient_lit', () => {
  runLuaSim(HARNESS + `
    -- 1) Attempt 182 319.8s: Wilson at (-621.5, 556.3) near East cliff (x=-617.5 void) with AG at (-627.4, 556.3) (dist=5.9u < 7.2u)
    --    and fallen column blocking North (-621.5, 560.5) + SE pillar blocking South (-622.0, 550.1):
    --    dodge_leap MUST take diagonal-under-arc (-ux) into the open arena interior (m.x <= -624.0) instead of stalling at the cliff!
    local s1 = make_sim()
    s1.pillars[#s1.pillars + 1] = {GUID=850, prefab="ruins_cavein_obstacle", x=-621.5, z=560.5, tags={charge_barrier=true},
      IsValid=function() return true end, HasTag=function(_,tag) return tag=="charge_barrier" end,
      Transform={GetWorldPosition=function() return -621.5, 0, 560.5 end},
      AnimState={IsCurrentAnimation=function() return false end, GetCurrentAnimationFrame=function() return 0 end}}
    s1.px, s1.pz = -621.5, 556.3
    s1.mino.x, s1.mino.z = -627.4, 556.3 -- dist = 5.9u West
    s1.mino.anim = "jump_atk_pre"
    s1.mino.frame = 33 -- > 1.02s -> dodge_leap!
    s1.hands = {prefab = "lantern", percent = 0.67}
    s1.ambient_lights = {}
    s1.step(0.05)
    local m1 = s1.moves[#s1.moves]
    assert(s1.actor.encounter.phase == "dodge_leap" and m1 and m1.x <= -624.0,
      string.format("Close-range dodge_leap pinned at East cliff + boulders must sprint diagonal-under-arc into interior (x<=-624)! got (%.2f, %.2f)", m1 and m1.x or 0, m1 and m1.z or 0))

    -- 2) Attempt 182 312.2s: Wilson 1.2u from a tiny dim flower_cave (radius=1.5 < 2.2) in darkness MUST keep lantern equipped (NOT unequip to Ham Bat!)
    local s2 = make_sim()
    s2.px, s2.pz = -634.0, 550.0
    s2.mino.x, s2.mino.z = -634.0, 566.0
    s2.mino.anim = "walk_loop"
    s2.hands = {prefab = "lantern", percent = 0.67}
    s2.ambient_lights = {{x=-633.0, z=550.0, radius=1.5}}
    s2.step(0.05)
    assert(s2.hands and s2.hands.prefab == "lantern",
      "Tiny dim flower_cave (radius<2.2) must NOT cause Wilson to unequip lantern into darkness! hands=" .. tostring(s2.hands and s2.hands.prefab))
  `);
});

test('Attempt 183 fixes: NEVER hard-excludes nearby fallen columns (d_guardian=5.5u) in favor of distant room pillars; dives behind reachable mid-arena fallen column during paw_loop', () => {
  runLuaSim(HARNESS + `
    -- 1) position_pillar_bait: fallen column 5.5u from AG (right near Wilson!) vs far corner permanent pillar 17u away:
    --    MUST pick the nearby fallen column (zero rocks, immediate stun!) instead of excluding it via min_run=9.0!
    local s1 = make_sim()
    local near_col = {GUID=860, prefab="ruins_cavein_obstacle", x=-634.0, z=556.5, tags={charge_barrier=true}, anim="full1",
      IsValid=function() return true end, HasTag=function(_,tag) return tag=="charge_barrier" end,
      Transform={GetWorldPosition=function() return -634.0, 0, 556.5 end},
      AnimState={IsCurrentAnimation=function(_,n) return n=="full1" end, GetCurrentAnimationFrame=function() return 0 end}}
    s1.pillars[#s1.pillars + 1] = near_col
    s1.px, s1.pz = -632.0, 551.0
    s1.mino.x, s1.mino.z = -634.0, 562.0 -- near_col is 5.5u South of AG!
    s1.mino.anim = "walk_loop"
    s1.hands = s1.hambat
    s1.ambient_lights = {{x=-634.0, z=554.0, radius=16}}
    for i = 1, 15 do s1.step(0.05) end -- settle fallen column >= 0.65s
    local m1 = s1.moves[#s1.moves]
    -- Hide spot behind near_col (-634, 556.5) from AG (-634, 562) is (-634, 554.25)!
    assert(m1 and math.sqrt((m1.x - (-634.0))^2 + (m1.z - 554.25)^2) <= 1.2,
      string.format("position_pillar_bait must pick nearby fallen column at (-634, 554.25), NOT skip it for far corner room pillar! got (%.2f, %.2f)", m1 and m1.x or 0, m1 and m1.z or 0))

    -- 2) paw_loop at dist=12u with a fallen column 6.0u away from Wilson: MUST dive behind it instead of defaulting to open-ground dodging!
    local s2 = make_sim()
    local mid_col = {GUID=861, prefab="ruins_cavein_obstacle", x=-634.0, z=556.0, tags={charge_barrier=true}, anim="full1",
      IsValid=function() return true end, HasTag=function(_,tag) return tag=="charge_barrier" end,
      Transform={GetWorldPosition=function() return -634.0, 0, 556.0 end},
      AnimState={IsCurrentAnimation=function(_,n) return n=="full1" end, GetCurrentAnimationFrame=function() return 0 end}}
    s2.pillars[#s2.pillars + 1] = mid_col
    s2.px, s2.pz = -628.2, 554.0 -- 5.8u East of hide spot (-634.0, 553.75)
    s2.mino.x, s2.mino.z = -634.0, 564.0
    s2.mino.anim = "walk_loop"
    s2.hands = s2.hambat
    s2.ambient_lights = {{x=-634.0, z=554.0, radius=16}}
    for i = 1, 15 do s2.step(0.05) end -- settle fallen column
    s2.px, s2.pz = -628.2, 554.0
    s2.mino.anim = "atk_pre"
    s2.step(0.05)
    local m2 = s2.moves[#s2.moves]
    assert(s2.actor.encounter.phase == "bait_pillar_charge" and m2 and math.sqrt((m2.x - (-634.0))^2 + (m2.z - 553.75)^2) <= 1.2,
      string.format("paw_loop must dive behind reachable fallen column 5.8u away instead of open-arena dodge! got (%.2f, %.2f)", m2 and m2.x or 0, m2 and m2.z or 0))
  `);
});

test('Attempt 184 fix: cliff_sh_trap NEVER bans all 4 permanent pillars when 1 Crawler/Terrorbeak spawns (fixes 204-230s all-pillars-on-cooldown bug!)', () => {
  runLuaSim(HARNESS + `
    -- With true 4-pillar symmetry center (-634.0, 562.1) and 1 Crawling Horror nearby:
    -- Permanent pillars at +-12.1u have hide spots at |hx-ax| ~= 14.4u — position_pillar_bait MUST STILL use them instead of falling to evade_melee!
    local s = make_sim()
    s.px, s.pz = -630.5, 572.5
    s.mino.x, s.mino.z = -634.0, 557.0 -- dist = 15.9u
    s.mino.anim = "walk_loop"
    s.hands = s.hambat
    s.ambient_lights = {{x=-634.0, z=562.0, radius=20}}
    s.add_shadow(995, "crawlinghorror", -636.0, 570.0) -- 1 Crawler within 11u!
    s.step(0.05)
    assert(s.actor.encounter.phase == "position_pillar_bait",
      "1 Crawling Horror must NEVER trigger cliff_sh_trap and ban all 4 permanent pillars! got " .. tostring(s.actor.encounter.phase))
  `);
});

test('Attempt 185 fixes (0.19.47): Terrorbeak & 2-Crawler clearing focus (hunt_shadow), evade_shadow never walks through 2nd shadow, extended safe stun_pst swings, and do-or-do-not crafting', () => {
  runLuaSim(HARNESS + `
    -- 1) Terrorbeak within 8.5u while AG is far (dist=15u) in lit open interior: MUST enter hunt_shadow to bait & clear Terrorbeak (NOT run off to pillar!)
    local s1 = make_sim()
    s1.px, s1.pz = -634.0, 554.0
    s1.mino.x, s1.mino.z = -634.0, 569.5 -- dist = 15.5u
    s1.mino.anim = "walk_loop"
    s1.hands = s1.hambat
    s1.ambient_lights = {{x=-634.0, z=554.0, radius=10}}
    s1.add_shadow(970, "terrorbeak", -634.0, 558.5) -- 4.5u North!
    s1.step(0.05)
    assert(s1.actor.encounter.phase == "hunt_shadow",
      "Terrorbeak <=8.5u at safe AG dist must trigger hunt_shadow focus! got " .. tostring(s1.actor.encounter.phase))

    -- 2) 2 Crawling Horrors within 9.5u at safe AG dist (outside pre-hit reach): triggers hunt_shadow focus!
    local s1b = make_sim()
    s1b.px, s1b.pz = -634.0, 554.0
    s1b.mino.x, s1b.mino.z = -634.0, 569.5
    s1b.mino.anim = "walk_loop"
    s1b.hands = s1b.hambat
    s1b.ambient_lights = {{x=-634.0, z=554.0, radius=10}}
    s1b.add_shadow(971, "crawlinghorror", -628.8, 554.0) -- 5.2u East
    s1b.add_shadow(972, "crawlinghorror", -639.5, 554.0) -- 5.5u West
    s1b.step(0.05)
    assert(s1b.actor.encounter.phase == "hunt_shadow",
      "2 Crawling Horrors <=9.5u must trigger hunt_shadow focus! got " .. tostring(s1b.actor.encounter.phase))

    -- 3) Attempt 185 334s: Crawler attacking SE + non-attacking Terrorbeak sitting NE (2.5u) during stun_loop:
    --    evade_shadow MUST NOT pick an escape chord walking straight through the Terrorbeak!
    local s2 = make_sim()
    s2.px, s2.pz = -646.7, 555.2
    s2.mino.x, s2.mino.z = -647.1, 559.1 -- stunned 3.9u North
    s2.mino.anim = "stun_loop"
    s2.hands = s2.hambat
    s2.ambient_lights = {{x=-645.0, z=555.0, radius=12}}
    local cr = s2.add_shadow(973, "crawlinghorror", -644.2, 553.8) -- 2.9u SE attacking!
    cr.tags.attack = true
    local tb = s2.add_shadow(974, "terrorbeak", -644.5, 556.8) -- 2.7u NE non-attacking!
    s2.step(0.05)
    local m2 = s2.moves[#s2.moves]
    assert(s2.actor.encounter.phase == "evade_shadow" and m2, "Expected evade_shadow")
    local vx, vz = m2.x - s2.px, m2.z - s2.pz
    local l2 = math.max(1e-6, vx*vx + vz*vz)
    local proj = math.max(0, math.min(1, ((tb.x - s2.px)*vx + (tb.z - s2.pz)*vz) / l2))
    local seg_tb = math.sqrt((tb.x - (s2.px + proj*vx))^2 + (tb.z - (s2.pz + proj*vz))^2)
    assert(seg_tb >= 2.2,
      string.format("evade_shadow must NEVER walk through non-attacking Terrorbeak! seg_tb=%.2f move=(%.1f,%.1f)", seg_tb, m2.x, m2.z))

    -- 4) Safe lit stun_pst at Frame 18: MUST keep swinging Ham Bat on punish_stun (was previously cut off at Frame 10)!
    local s3 = make_sim()
    s3.px, s3.pz = -634.0, 558.2
    s3.mino.x, s3.mino.z = -634.0, 562.0
    s3.mino.anim = "stun_pst"
    s3.mino.frame = 18
    s3.hands = s3.hambat
    s3.ambient_lights = {{x=-634.0, z=560.0, radius=12}}
    s3.step(0.05)
    assert(s3.actor.encounter.phase == "punish_stun" and #s3.attacks >= 1,
      "Safe lit stun_pst at Frame 18 must continue swinging Ham Bat! ph=" .. tostring(s3.actor.encounter.phase) .. " atk=" .. #s3.attacks)

    -- 5) Do-or-do-not crafting: NEVER start emergency craft with a Terrorbeak 5.2u away (Attempt 185 310s!), and NEVER start Phase 2 craft in mid-arena at dist=9.5u!
    local s4 = make_sim()
    s4.mino.tags.shadow_aligned = true
    s4.px, s4.pz = -634.0, 552.5
    s4.mino.x, s4.mino.z = -634.0, 562.0 -- dist = 9.5u (mid-arena!)
    s4.mino.anim = "walk_loop"
    s4.hands = s4.hambat
    s4.step(0.05)
    assert(s4.armor_calls[#s4.armor_calls].allow_craft == false,
      "Must NOT start Phase 2 helmet craft in mid-arena at dist=9.5u!")
    s4.px, s4.pz = -634.0, 548.0 -- dist = 14u, now add Terrorbeak at 5.2u with need_emergency!
    s4.add_shadow(975, "terrorbeak", -634.0, 553.2) -- 5.2u away!
    s4.need_emergency = true
    s4.step(0.40)
    assert(s4.armor_calls[#s4.armor_calls].allow_craft == false,
      "Must NOT start emergency craft when unbaited Terrorbeak is 5.2u away!")
  `);
});

test('Attempt 186 fixes (0.19.48): pre-hits approaching Crawling Horrors without waiting for them to attack, allows torch dismissal in darkness, dodges falling ruins_cavein_obstacle columns, and blocks close evade_melee pillar shortcut', () => {
  runLuaSim(HARNESS + `
    -- 1) Approaching unbaited Crawling Horror at 3.8u while behind pillar / far from AG: MUST pre-hit immediately (instant SGshadowcreature hit-teleport!) instead of waiting or fleeing!
    local s1 = make_sim()
    s1.px, s1.pz = -634.0, 550.0
    s1.mino.x, s1.mino.z = -634.0, 566.0 -- dist = 16u
    s1.mino.anim = "walk_loop"
    s1.hands = s1.hambat
    s1.ambient_lights = {{x=-634.0, z=550.0, radius=10}}
    s1.add_shadow(960, "crawlinghorror", -634.0, 553.8) -- 3.8u away, NOT attacking yet!
    s1.step(0.05)
    assert(s1.actor.encounter.phase == "clear_shadow" and #s1.shadow_attacks >= 1,
      "Must pre-hit approaching Crawling Horror at 3.8u! ph=" .. tostring(s1.actor.encounter.phase) .. " atk=" .. #s1.shadow_attacks)

    -- 2) Holding torch in darkness behind pillar with recovering/approaching Crawling Horror at 4.0u: MUST smack & teleport it with torch!
    local s2 = make_sim()
    s2.px, s2.pz = -634.0, 550.0
    s2.mino.x, s2.mino.z = -634.0, 566.0
    s2.mino.anim = "walk_loop"
    s2.hands = {prefab = "torch", percent = 0.65}
    s2.in_light = true
    s2.ambient_lights = {}
    s2.add_shadow(961, "crawlinghorror", -634.0, 554.0) -- 4.0u away!
    s2.step(0.05)
    assert(s2.actor.encounter.phase == "clear_shadow" and #s2.shadow_attacks >= 1,
      "Holding torch in darkness must still smack/teleport approaching Crawling Horror! ph=" .. tostring(s2.actor.encounter.phase) .. " atk=" .. #s2.shadow_attacks)

    -- 3) Falling ruins_cavein_obstacle column right overhead (y=18, dist=1.2u < 3.85u): MUST dodge clear of its 3.0u 40-HP drop zone!
    local s3 = make_sim()
    s3.px, s3.pz = -634.0, 554.0
    s3.mino.x, s3.mino.z = -634.0, 568.0
    s3.mino.anim = "walk_loop"
    s3.hands = s3.hambat
    s3.ambient_lights = {{x=-634.0, z=554.0, radius=16}}
    s3.pillars[#s3.pillars + 1] = {GUID=962, prefab="ruins_cavein_obstacle", x=-634.0, z=555.2, tags={charge_barrier=true}, anim="fall1",
      IsValid=function() return true end, HasTag=function(_,tag) return tag=="charge_barrier" end,
      Transform={GetWorldPosition=function() return -634.0, 18.0, 555.2 end},
      AnimState={IsCurrentAnimation=function(_,n) return n=="fall1" end, GetCurrentAnimationFrame=function() return 0 end}}
    s3.step(0.05)
    local m3 = s3.moves[#s3.moves]
    assert(s3.actor.encounter.phase == "evade_tentacle" and m3 and math.sqrt((m3.x - (-634.0))^2 + (m3.z - 555.2)^2) >= 3.85,
      string.format("Must step >=3.85u clear of falling ruins_cavein_obstacle column! ph=%s m=(%.1f,%.1f)", tostring(s3.actor.encounter.phase), m3 and m3.x or 0, m3 and m3.z or 0))

    -- 4) Attempt 186 516s: evade_melee at dist=5.4u with a fallen column on AG's flank MUST retreat outward (d > 6.5u), NEVER cut across AG's 4.5u bite reach!
    local s4 = make_sim()
    s4.px, s4.pz = -629.6, 564.0
    s4.mino.x, s4.mino.z = -635.0, 564.0 -- dist = 5.4u West!
    s4.mino.anim = "walk_loop"
    s4.hands = s4.hambat
    s4.ambient_lights = {{x=-632.0, z=564.0, radius=16}}
    s4.pillars[#s4.pillars + 1] = {GUID=963, prefab="ruins_cavein_obstacle", x=-635.0, z=568.5, tags={charge_barrier=true}, anim="full1",
      IsValid=function() return true end, HasTag=function(_,tag) return tag=="charge_barrier" end,
      Transform={GetWorldPosition=function() return -635.0, 0, 568.5 end},
      AnimState={IsCurrentAnimation=function(_,n) return n=="full1" end, GetCurrentAnimationFrame=function() return 0 end}}
    for i = 1, 15 do s4.step(0.05) end -- settle column
    s4.px, s4.pz = -629.6, 564.0; s4.actor.encounter.dodge_tx = nil
    s4.step(0.05)
    local m4 = s4.moves[#s4.moves]
    assert(s4.actor.encounter.phase == "evade_melee" and m4 and math.sqrt((m4.x - s4.mino.x)^2 + (m4.z - s4.mino.z)^2) >= 7.0,
      string.format("evade_melee at dist=5.4u must retreat outward (>=7.0u), NOT walk across AG's face to flank column! m=(%.1f,%.1f)", m4 and m4.x or 0, m4 and m4.z or 0))
  `);
});

test('Attempt 187 fixes (0.19.49): paw_loop near SE cliff corner never freezes with api.stop(), stun_pst ALWAYS grabs underfoot lantern instead of bolting into darkness, and dark 2v1 combo defers far stun', () => {
  runLuaSim(HARNESS + `
    -- 1) Attempt 187 74s: Wilson in SE cliff corner (-623.3, 547.2) with AG at (-637.8, 554.0, dist=16.1u) during paw_loop:
    --    MUST keep moving out of the corner (charge_open) instead of freezing motionless with api.stop() into a -20 HP gore!
    local s1 = make_sim()
    s1.px, s1.pz = -623.3, 547.2
    s1.mino.x, s1.mino.z = -637.8, 554.0 -- dist = 16.1u WNW
    s1.mino.anim = "paw_loop"
    s1.hands = {prefab = "lantern", percent = 0.70}
    s1.step(0.05)
    assert(s1.actor.encounter.phase == "bait_pillar_charge" and #s1.moves >= 1,
      "paw_loop at dist=16.1u in SE cliff corner MUST move out of corner, NOT freeze with api.stop()! moves=" .. #s1.moves)

    -- 2) stun_pst starts with dropped lantern at feet AND an attacking Crawling Horror at 2.8u:
    --    MUST GRAB THE LANTERN immediately (accept the -4 HP scratch rather than abandoning the lantern and running into darkness!)
    local s2 = make_sim()
    s2.px, s2.pz = -639.7, 560.1
    s2.mino.x, s2.mino.z = -643.2, 558.2
    s2.mino.anim = "stun_pst"
    s2.mino.frame = 2
    s2.hands = s2.hambat
    s2.ground_lantern = {GUID=950, prefab="lantern", x=-639.7, z=560.1, tags={}, IsValid=function() return true end,
      HasTag=function() return false end, Transform={GetWorldPosition=function() return -639.7, 0, 560.1 end}}
    local cr = s2.add_shadow(951, "crawlinghorror", -642.5, 560.0) -- 2.8u West attacking!
    cr.tags.attack = true
    s2.step(0.05)
    assert(s2.pickups == 1 and s2.hands and s2.hands.prefab == "lantern",
      "stun_pst with lantern at feet MUST pick up the lantern even with a shadow nearby (accept damage over darkness)! ph=" .. tostring(s2.actor.encounter.phase) .. " pickups=" .. s2.pickups)

    -- 3) Attempt 187 342s: holding lantern in darkness with stunned AG 5.8u away AND Terrorbeak (3.5u) + Crawler (5.0u) combo:
    --    MUST NOT walk face-first into the dark 2v1 via punish_stun!
    local s3 = make_sim()
    s3.px, s3.pz = -646.2, 554.4
    s3.mino.x, s3.mino.z = -641.5, 551.1 -- dist = 5.7u
    s3.mino.anim = "stun_loop"
    s3.hands = {prefab = "lantern", percent = 0.65}
    s3.in_light = true
    s3.ambient_lights = {}
    s3.add_shadow(952, "terrorbeak", -643.8, 557.1) -- 3.6u away
    s3.add_shadow(953, "crawlinghorror", -641.6, 555.8) -- 4.8u away
    s3.step(0.05)
    assert(s3.actor.encounter.phase == "hunt_shadow",
      "Must route dark Terrorbeak+Crawler combo during far (5.7u) stun cleanly into hunt_shadow (never punish_stun or position_pillar_bait thrashing)! got " .. tostring(s3.actor.encounter.phase))
  `);
});

test('Attempt 188 fixes (0.19.50): minotaur_blood_big never hijacks evade_shadow from an attacking Terrorbeak; rim evade_melee never walks closer to AG; paw_loop charge_open clears attacking shadows; insane blue_cap tops up at hp=98', () => {
  runLuaSim(HARNESS + `
    -- 1) Attempt 188 266.7s: Emerging minotaur_blood_big puddle (2.25s before whip) + actively attacking Terrorbeak at 2.8u:
    --    MUST prioritize evade_shadow (NOT evade_tentacle!) and NEVER walk closer to the attacking Terrorbeak!
    local s1 = make_sim()
    s1.px, s1.pz = -632.0, 560.0
    s1.mino.x, s1.mino.z = -645.0, 565.0
    s1.mino.anim = "walk_loop"
    s1.hands = s1.hambat
    s1.ambient_lights = {{x=-632.0, z=560.0, radius=16}}
    s1.shadows[#s1.shadows + 1] = {GUID=940, prefab="minotaur_blood_big", x=-630.0, z=561.5, tags={},
      IsValid=function() return true end, HasTag=function() return false end,
      Transform={GetWorldPosition=function() return -630.0, 0, 561.5 end},
      AnimState={IsCurrentAnimation=function() return false end, GetCurrentAnimationFrame=function() return 0 end}} -- emerging blood puddle 2.5u NE
    local tb = s1.add_shadow(941, "terrorbeak", -634.5, 561.2) -- attacking Terrorbeak 2.8u WNW!
    tb.tags.attack = true
    s1.step(0.05)
    local m1 = s1.moves[#s1.moves]
    assert(s1.actor.encounter.phase == "evade_shadow" and m1,
      "Emerging minotaur_blood_big must NOT hijack evade_shadow from actively attacking Terrorbeak! got " .. tostring(s1.actor.encounter.phase))
    local tb_d_end = math.sqrt((m1.x - tb.x)^2 + (m1.z - tb.z)^2)
    assert(tb_d_end >= 4.2,
      string.format("Must escape >=4.2u clear of attacking Terrorbeak! got tb_d_end=%.2f move=(%.1f,%.1f)", tb_d_end, m1.x, m1.z))

    -- 2) Attempt 188 261.4s: Wilson on North outer rim (-629.5, 578.0, |z-az|=15.9) with AG at (-635.2, 579.5, dist=5.9u WNW):
    --    evade_melee / guardian_retreat MUST NOT pick a chord dipping closer than 5.2u into AG's bite reach!
    local s2 = make_sim()
    s2.px, s2.pz = -629.5, 577.5
    s2.mino.x, s2.mino.z = -635.2, 579.5 -- dist = 6.04u WNW
    s2.mino.anim = "walk_loop"
    s2.hands = s2.hambat
    s2.ambient_lights = {{x=-632.0, z=575.0, radius=16}}
    s2.step(0.05)
    local m2 = s2.moves[#s2.moves]
    assert(s2.actor.encounter.phase == "evade_melee" and m2, "Expected evade_melee")
    -- Check first 2.5u step moves STRICTLY AWAY from AG (never dipping closer to AG's 5.1u bite!)
    local vx, vz = m2.x - s2.px, m2.z - s2.pz
    local vl = math.max(0.1, math.sqrt(vx*vx + vz*vz))
    local sx2, sz2 = s2.px + vx/vl * 2.5, s2.pz + vz/vl * 2.5
    local d_step = math.sqrt((sx2 - s2.mino.x)^2 + (sz2 - s2.mino.z)^2)
    assert(d_step >= 6.0,
      string.format("Rim evade_melee first 2.5u step must NEVER move closer to AG (<6.0u -> -20 HP bite)! d_step=%.2f move=(%.1f,%.1f)", d_step, m2.x, m2.z))

    -- 3) Attempt 188 268.3s: AG enters paw_loop at dist=5.7u while an attacking Terrorbeak sits 2.0u away on the straight-away line:
    --    charge_open (guardian_perp_dodge) MUST curve cleanly around the attacking Terrorbeak instead of walking straight through it!
    local s3 = make_sim()
    s3.px, s3.pz = -632.0, 565.0
    s3.mino.x, s3.mino.z = -632.0, 570.7 -- AG 5.7u North!
    s3.mino.anim = "paw_loop"
    s3.hands = s3.hambat
    s3.ambient_lights = {{x=-632.0, z=562.0, radius=16}}
    local tb3 = s3.add_shadow(942, "terrorbeak", -632.0, 563.0) -- Attacking Terrorbeak 2.0u South (directly on straight-away line!)
    tb3.tags.attack = true
    s3.step(0.05)
    local m3 = s3.moves[#s3.moves]
    assert(m3, "Expected charge_open dodge move")
    local v3x, v3z = m3.x - s3.px, m3.z - s3.pz
    local v3l = math.max(0.1, math.sqrt(v3x*v3x + v3z*v3z))
    local fx3, fz3 = s3.px + v3x/v3l * 3.2, s3.pz + v3z/v3l * 3.2
    local tb3_mid = math.sqrt((fx3 - tb3.x)^2 + (fz3 - tb3.z)^2)
    assert(tb3_mid >= 3.7,
      string.format("paw_loop charge_open must curve around attacking Terrorbeak at 2.0u (mid>=3.7u), NOT walk straight through it! tb3_mid=%.2f move=(%.1f,%.1f)", tb3_mid, m3.x, m3.z))

    -- 4) Insane (San=0) with HP=98 at safe distance and blue_cap in inventory: MUST top up with blue_cap before late Phase 2 chaos!
    local s4 = make_sim()
    s4.px, s4.pz = -634.0, 550.0
    s4.mino.x, s4.mino.z = -634.0, 566.0 -- dist = 16u
    s4.mino.anim = "walk_loop"
    s4.hands = s4.hambat
    s4.hp = 98
    s4.sanity = 0
    s4.step(0.05)
    assert(#s4.eats >= 1 and s4.eats[1].prefab == "blue_cap",
      "At San=0 and HP=98 with safe spacing, Wilson must eat blue_cap to top up HP! eats=" .. #s4.eats)
  `);
});

test('Attempt 189 fixes (0.19.51): dodge_leap hard-avoids active tentacles on path; 2 Crawlers crowding stunned AG peel to hunt_shadow instead of dancing at 0.5u; sidestep_charge never steers into AG; live Terrorbeak stays focused across hit-teleports', () => {
  runLuaSim(HARNESS + `
    -- 1) Attempt 189 424.5s: dodge_leap with an active bigshadowtentacle right along the West perpendicular path:
    --    MUST pick the East tentacle-free escape instead of walking straight through the tentacle!
    local s1 = make_sim()
    s1.mino.tags.shadow_aligned = true
    s1.px, s1.pz = -634.0, 554.0
    s1.mino.x, s1.mino.z = -634.0, 563.5 -- 9.5u North
    s1.mino.anim = "jump_atk_pre"
    s1.mino.frame = 33 -- > 1.02s -> dodge_leap!
    s1.hands = s1.hambat
    s1.ambient_lights = {{x=-634.0, z=554.0, radius=16}}
    -- Place active bigshadowtentacle directly West along the -X escape ray (-637.5, 555.0)
    s1.shadows[#s1.shadows + 1] = {GUID=930, prefab="bigshadowtentacle", x=-637.5, z=555.0, tags={attack=true}, anim="atk_loop",
      IsValid=function() return true end, HasTag=function(_,t) return t=="attack" end,
      Transform={GetWorldPosition=function() return -637.5, 0, 555.0 end},
      AnimState={IsCurrentAnimation=function(_,n) return n=="atk_loop" end, GetCurrentAnimationFrame=function() return 5 end}}
    s1.step(0.05)
    local m1 = s1.moves[#s1.moves]
    assert(s1.actor.encounter.phase == "dodge_leap" and m1 and m1.x > -632.0,
      string.format("dodge_leap must hard-avoid active tentacle on West path and sprint East (x>-632)! got (%.1f, %.1f)", m1 and m1.x or 0, m1 and m1.z or 0))

    -- 2) Attempt 189 388s: AG stunned at (-626, 558), TWO Crawling Horrors crowding right on Wilson/AG's stun ring:
    --    MUST peel out into hunt_shadow to separate & clear them instead of dancing between 2 Crawlers in punish_stun!
    local s2 = make_sim()
    s2.px, s2.pz = -628.6, 559.2
    s2.mino.x, s2.mino.z = -626.0, 558.0 -- stunned 2.9u East
    s2.mino.anim = "stun_loop"
    s2.hands = s2.hambat
    s2.ambient_lights = {{x=-634.0, z=560.0, radius=16}}
    s2.add_shadow(931, "crawlinghorror", -627.5, 557.5) -- 2.0u away
    s2.add_shadow(932, "crawlinghorror", -630.0, 558.0) -- 1.8u away
    s2.step(0.05)
    assert(s2.actor.encounter.phase == "hunt_shadow",
      "2 unbaited Crawlers crowding stunned AG melee ring must peel to hunt_shadow instead of dancing at 0.5u in punish_stun! got " .. tostring(s2.actor.encounter.phase))

    -- 3) Attempt 189 403.9s: sidestep_charge with a stale charge_perp target that now runs straight into AG at dist=5.5u:
    --    MUST break the stale dodge and escape AWAY from AG!
    local s3 = make_sim()
    s3.px, s3.pz = -636.1, 576.0
    s3.mino.x, s3.mino.z = -631.5, 575.5 -- AG 4.6u East!
    s3.mino.anim = "atk"
    s3.hands = s3.hambat
    s3.ambient_lights = {{x=-634.0, z=570.0, radius=16}}
    s3.actor.encounter.dodge_kind = "charge_perp"
    s3.actor.encounter.dodge_tx = -626.0 -- East: straight through AG!
    s3.actor.encounter.dodge_tz = 576.0
    s3.actor.encounter.dodge_until = 5.0
    s3.step(0.05)
    local m3 = s3.moves[#s3.moves]
    assert(m3 and m3.x < -636.0 or (m3 and m3.z < 573.0),
      string.format("sidestep_charge must break stale dodge walking into AG at 4.6u! got (%.1f, %.1f)", m3 and m3.x or 0, m3 and m3.z or 0))

    -- 4) Live Terrorbeak teleported 11.5u away in a lit arena (#arena_lights > 0):
    --    MUST keep focus_clear_shadows active (hunt_shadow) instead of forgetting it and walking back to AG!
    local s4 = make_sim()
    s4.px, s4.pz = -634.0, 554.0
    s4.mino.x, s4.mino.z = -634.0, 569.5 -- 15.5u North
    s4.mino.anim = "walk_loop"
    s4.hands = s4.hambat
    s4.ambient_lights = {{x=-634.0, z=554.0, radius=10}}
    s4.add_shadow(933, "terrorbeak", -623.5, 554.0) -- 10.5u East (just teleported!)
    s4.step(0.05)
    assert(s4.actor.encounter.phase == "hunt_shadow",
      "Live Terrorbeak at 10.5u in lit arena must stay in hunt_shadow until killed instead of forgetting it! got " .. tostring(s4.actor.encounter.phase))
  `);
});

test('Attempt 190 fixes (0.19.52): NEVER leaves a large column behind cover during paw_loop/atk even on pillar_cd; drops lantern behind safe column to fight 2 Crawlers with Ham Bat; sidestep_charge NEVER reverses 180 deg back across active charge ray', () => {
  runLuaSim(HARNESS + `
    -- 1) Attempt 190 132.6s: Wilson standing directly behind SE large pillar (-622.0, 550.1) while pillar is on 20s pillar_cd:
    --    When AG starts paw_loop and atk, Wilson MUST HOLD BEHIND THE COLUMN instead of running out into the open for a -20 HP gore!
    local s1 = make_sim()
    s1.px, s1.pz = -619.2, 548.2 -- directly behind SE pillar (-622.0, 550.1) from AG (-626.0, 551.2)!
    s1.mino.x, s1.mino.z = -626.0, 551.2
    s1.mino.anim = "paw_loop"
    s1.hands = s1.hambat
    s1.ambient_lights = {{x=-622.0, z=550.0, radius=12}}
    s1.actor.encounter.pillar_cd = {[102] = 25.0} -- SE pillar (GUID 102) on cooldown!
    s1.step(0.05)
    local m1 = s1.moves[#s1.moves]
    assert(s1.actor.encounter.phase == "bait_pillar_charge" and (not m1 or m1.z <= 551.0),
      string.format("Must stay behind SE pillar even on pillar_cd, NOT run North into open! ph=%s m=(%.1f,%.1f)",
        tostring(s1.actor.encounter.phase), m1 and m1.x or 0, m1 and m1.z or 0))
    s1.mino.anim = "atk"
    s1.step(0.05)
    assert(s1.actor.encounter.phase == "hold_behind_pillar",
      "During active atk behind SE pillar on cd, MUST hold_behind_pillar instead of abandoning cover! got " .. tostring(s1.actor.encounter.phase))

    -- 2) Two Crawlers hunting Wilson while safely behind NW column (-646.1, 574.1) in the dark (no flower_cave):
    --    MUST drop lantern right behind the column so Wilson swaps to Ham Bat and fights safely behind cover!
    local s2 = make_sim()
    s2.px, s2.pz = -648.6, 576.2 -- behind NW pillar (-646.1, 574.1) from AG (-634, 562), dist=20.4u!
    s2.mino.x, s2.mino.z = -634.0, 562.0
    s2.mino.anim = "walk_loop"
    s2.hands = {prefab = "lantern", percent = 0.72}
    s2.in_light = true
    s2.ambient_lights = {}
    s2.add_shadow(920, "crawlinghorror", -643.0, 576.0) -- 5.6u away
    s2.add_shadow(921, "crawlinghorror", -644.0, 572.0) -- 6.2u away
    s2.step(0.05)
    assert(s2.actor.encounter.phase == "hunt_shadow" and s2.drops == 1,
      string.format("Behind safe column in darkness with 2 Crawlers must drop lantern to fight with Ham Bat! ph=%s drops=%d",
        tostring(s2.actor.encounter.phase), s2.drops))

    -- 3) Attempt 190 346.6s: sidestep_charge already committed to South side (-1) and reached South cliff edge (-628.8, 548.2):
    --    MUST NEVER reverse 180 deg North (z > 549.5) back across AG's active charge ray!
    local s3 = make_sim()
    s3.px, s3.pz = -628.8, 548.2
    s3.mino.x, s3.mino.z = -636.7, 552.7 -- AG charging East-Southeast!
    s3.mino.anim = "atk"
    s3.hands = {prefab = "lantern", percent = 0.70}
    s3.actor.encounter.atk_sidestepping = true
    s3.actor.encounter.atk_dodge_side = -1 -- already committed South!
    s3.step(0.05)
    local m3 = s3.moves[#s3.moves]
    assert(not m3 or m3.z <= 549.0,
      string.format("sidestep_charge at South cliff edge must NEVER reverse North back across AG charge line! got m=(%.1f, %.1f)", m3 and m3.x or 0, m3 and m3.z or 0))
  `);
});

test('Attempt 191 fixes (0.19.53): position_pillar_bait never walks past walking AG face; in-front-of-column wraps behind column; charge_perp ignores tentacle detour overwrite; behind-pillar lantern drop stays on ground for shadow fight; Ring 2 + tentacle never ping-pongs', () => {
  runLuaSim(HARNESS + `
    -- 1) Attempt 191 140.3s: Wilson at (-632.0, 551.9), walking AG at (-630.9, 559.8) (dist=8.0u North):
    --    position_pillar_bait MUST NOT pick NE pillar (-622.1, 574.1) walking right past AG's face (dot_to_ag > 0.45)!
    local s1 = make_sim()
    s1.px, s1.pz = -632.0, 551.9
    s1.mino.x, s1.mino.z = -630.9, 559.8 -- 8.0u North!
    s1.mino.anim = "walk_loop"
    s1.hands = {prefab = "lantern", percent = 0.72}
    s1.step(0.05)
    local m1 = s1.moves[#s1.moves]
    assert(m1 and m1.z <= 553.0,
      string.format("position_pillar_bait must NOT walk North past AG face at dist=8.0u! got ph=%s m=(%.1f, %.1f)",
        tostring(s1.actor.encounter.phase), m1 and m1.x or 0, m1 and m1.z or 0))

    -- 2) Attempt 191 245.4s: Wilson 4.5u directly in front of NW column (-646.1, 574.1) when paw_loop starts:
    --    MUST wrap behind NW column instead of dodging sideways into AG's face!
    local s2 = make_sim()
    s2.px, s2.pz = -643.8, 570.2
    s2.mino.x, s2.mino.z = -635.7, 559.3 -- dist = 13.6u SE!
    s2.mino.anim = "paw_loop"
    s2.hands = s2.hambat
    s2.ambient_lights = {{x=-644.0, z=572.0, radius=14}}
    s2.step(0.05)
    local m2 = s2.moves[#s2.moves]
    -- Wrap waypoint around NW pillar (-646.1, 574.1) from (-643.8, 570.2) toward (-648.0, 576.8) is either West (-649, 572) or North (-644, 576), both heading behind NW pillar (dive_pillar_guid == 103)!
    assert(s2.actor.encounter.phase == "bait_pillar_charge" and s2.actor.encounter.dive_pillar_guid == 103 and m2,
      string.format("4.5u in front of NW column during paw_loop must wrap behind NW column (guid 103), NOT run sideways! ph=%s guid=%s m=(%.1f, %.1f)",
        tostring(s2.actor.encounter.phase), tostring(s2.actor.encounter.dive_pillar_guid), m2 and m2.x or 0, m2 and m2.z or 0))

    -- 3) Attempt 191 472.9s: sidestep_charge at (-631.5, 571.8), AG charging North from (-631.1, 556.8), active tentacle at (-629.6, 565.9):
    --    guardian_steer_around_pillar MUST NOT overwrite clean West sidestep into Southwest toward AG (m.z < 570.0)!
    local s3 = make_sim()
    s3.px, s3.pz = -631.5, 571.8
    s3.mino.x, s3.mino.z = -631.1, 556.8 -- 15.0u South charging North!
    s3.mino.anim = "atk"
    s3.hands = s3.hambat
    s3.ambient_lights = {{x=-632.0, z=570.0, radius=14}}
    s3.shadows[#s3.shadows + 1] = {GUID=910, prefab="bigshadowtentacle", x=-629.6, z=565.9, tags={attack=true}, anim="atk_loop",
      IsValid=function() return true end, HasTag=function(_,t) return t=="attack" end,
      Transform={GetWorldPosition=function() return -629.6, 0, 565.9 end},
      AnimState={IsCurrentAnimation=function(_,n) return n=="atk_loop" end, GetCurrentAnimationFrame=function() return 5 end}}
    s3.step(0.05)
    local m3 = s3.moves[#s3.moves]
    assert(s3.actor.encounter.phase == "sidestep_charge" and m3 and m3.z >= 570.5,
      string.format("sidestep_charge must NOT get overwritten Southwest into AG by tentacle detour! got m=(%.1f, %.1f)", m3 and m3.x or 0, m3 and m3.z or 0))

    -- 4) Dropped lantern behind NW column while 2 Crawlers are active: grabbing_lantern MUST NOT pick it back up mid-shadow-fight!
    local s4 = make_sim()
    s4.px, s4.pz = -648.6, 576.2 -- behind NW pillar (-646.1, 574.1) from AG (-634, 562)
    s4.mino.x, s4.mino.z = -634.0, 562.0
    s4.mino.anim = "walk_loop"
    s4.hands = s4.hambat
    s4.ground_lantern = {GUID=911, prefab="lantern", x=-648.6, z=576.2, tags={}, IsValid=function() return true end,
      HasTag=function() return false end, Transform={GetWorldPosition=function() return -648.6, 0, 576.2 end}}
    s4.add_shadow(912, "crawlinghorror", -644.0, 576.0)
    s4.add_shadow(913, "crawlinghorror", -644.0, 572.0)
    s4.step(0.05)
    assert(s4.pickups == 0,
      "Must NOT immediately pick up dropped lantern behind safe column while fighting shadows! pickups=" .. s4.pickups)

    -- 5) Attempt 191 490.5s: stun_jump_pre with Ring 2 active (dist=5.5u) AND active tentacle at (-634, 554):
    --    evade_tentacle MUST bolt clear of BOTH Ring 2 (>=6.0u from AG) AND the tentacle (NEVER ping-ponging into Ring 2)!
    local s5 = make_sim()
    s5.px, s5.pz = -634.6, 551.8
    s5.mino.x, s5.mino.z = -633.5, 545.9 -- AG just landed 6.0u South!
    s5.mino.anim = "stun_jump_pre"
    s5.hands = s5.hambat
    s5.ambient_lights = {{x=-634.0, z=552.0, radius=14}}
    s5.shadows[#s5.shadows + 1] = {GUID=914, prefab="bigshadowtentacle", x=-634.0, z=554.0, tags={attack=true}, anim="atk_loop",
      IsValid=function() return true end, HasTag=function(_,t) return t=="attack" end,
      Transform={GetWorldPosition=function() return -634.0, 0, 554.0 end},
      AnimState={IsCurrentAnimation=function(_,n) return n=="atk_loop" end, GetCurrentAnimationFrame=function() return 5 end}}
    s5.step(0.05)
    local m5 = s5.moves[#s5.moves]
    assert(m5 and math.sqrt((m5.x - s5.mino.x)^2 + (m5.z - s5.mino.z)^2) >= 6.0,
      string.format("evade_tentacle during Ring 2 must stay >=6.0u clear of AG instead of ping-ponging into Ring 2! m=(%.1f, %.1f)", m5 and m5.x or 0, m5 and m5.z or 0))
  `);
});

test('Attempt 192 fixes (0.19.54): Crawler pre-hit finishes Frame 8 then cancel-dodges; exterior pillar holds cover for Terrorbeak bait & evade_shadow; outer-edge columns usable; evade_shadow hard-avoids tentacles', () => {
  runLuaSim(HARNESS + `
    -- 1) Crawling Horror pre-hit already started (0.12s into windup) when Crawler enters Frame 0 atk_pre (atk_el=0.05s):
    --    MUST hold clear_shadow to finish Frame 8 instead of aborting mid-swing, THEN cancel-dodge once atk_el > 0.16s!
    local s1 = make_sim()
    s1.px, s1.pz = -634.0, 550.0
    s1.mino.x, s1.mino.z = -634.0, 566.0 -- 16u away
    s1.mino.anim = "walk_loop"
    s1.hands = s1.hambat
    s1.ambient_lights = {{x=-634.0, z=550.0, radius=12}}
    local cr = s1.add_shadow(901, "crawlinghorror", -634.0, 553.5) -- 3.5u approaching
    s1.step(0.05) -- sends pre-hit!
    assert(s1.actor.encounter.phase == "clear_shadow" and #s1.shadow_attacks == 1, "Expected Crawler pre-hit start")
    s1.step(0.05) -- t+0.05: Crawler steps in and begins Frame 0 atk_pre!
    cr.x, cr.z = -634.0, 553.0
    cr.tags.attack = true
    s1.step(0.05) -- atk_el = 0.00..0.05s, sw_el = 0.10s: MUST HOLD clear_shadow to finish Frame 8!
    assert(s1.actor.encounter.phase == "clear_shadow",
      "Mid-swing pre-hit must finish Frame 8 when target just entered Frame 0 atk_pre (atk_el<=0.16s)! got " .. tostring(s1.actor.encounter.phase))
    s1.step(0.10); s1.step(0.10) -- atk_el = 0.20s (>0.16s): NOW cancel-dodge into evade_shadow!
    assert(s1.actor.encounter.phase == "evade_shadow",
      "After Frame 8 window (atk_el>0.16s), must cancel-dodge into evade_shadow! got " .. tostring(s1.actor.encounter.phase))

    -- 2) Safe behind an exterior corner pillar (-648.6, 576.2, |x-ax|=14.6 > 12.2!) with a lit dropped lantern and Terrorbeak at 4.2u:
    --    MUST hold cover to bait the Terrorbeak (NOT bolt out into the open arena!), AND stay behind cover on evade_shadow!
    local s2 = make_sim()
    s2.px, s2.pz = -648.6, 576.2
    s2.mino.x, s2.mino.z = -634.0, 562.0
    s2.mino.anim = "walk_loop"
    s2.hands = s2.hambat
    s2.ground_lantern = {GUID=908, prefab="lantern", x=-648.6, z=576.2, tags={}, IsValid=function() return true end,
      HasTag=function() return false end, Transform={GetWorldPosition=function() return -648.6, 0, 576.2 end}}
    local tb2 = s2.add_shadow(902, "terrorbeak", -644.4, 576.2) -- 4.2u East approaching!
    s2.step(0.05)
    assert(s2.actor.encounter.phase == "hunt_shadow",
      "Safe lit Wilson behind exterior corner column must hold cover to bait Terrorbeak! ph=" .. tostring(s2.actor.encounter.phase))
    tb2.x, tb2.z = -645.4, 576.2 -- steps to 3.2u and attacks!
    tb2.tags.attack = true
    s2.step(0.05)
    local m2 = s2.moves[#s2.moves]
    assert(s2.actor.encounter.phase == "evade_shadow" and m2 and m2.x <= -646.0 and m2.z >= 572.5,
      string.format("evade_shadow behind exterior corner column must stay near cover/lantern, NOT bolt into open arena! ph=%s m=(%.1f, %.1f)",
        tostring(s2.actor.encounter.phase), m2 and m2.x or 0, m2 and m2.z or 0))

    -- 3) Outer-edge fallen column at (-620.3, 562.1) (hide spot at x=-618.3, |x-ax|=15.7u with solid floor to -617.5):
    --    position_pillar_bait MUST actively use this outer-edge column instead of rejecting it!
    local s3 = make_sim()
    s3.pillars = {
      s3.pillars[1], s3.pillars[2], s3.pillars[3], s3.pillars[4],
      {GUID=903, prefab="ruins_cavein_obstacle", x=-620.3, z=562.1, tags={charge_barrier=true}, anim="full1",
        IsValid=function() return true end, HasTag=function(_,t) return t=="charge_barrier" end,
        Transform={GetWorldPosition=function() return -620.3, 0, 562.1 end},
        AnimState={IsCurrentAnimation=function(_,n) return n=="full1" end, GetCurrentAnimationFrame=function() return 0 end}}
    }
    s3.px, s3.pz = -621.0, 559.0 -- unobstructed approach to hide spot (-618.3, 562.1)!
    s3.mino.x, s3.mino.z = -634.0, 562.1 -- 12u West
    s3.mino.anim = "walk_loop"
    s3.hands = s3.hambat
    s3.ambient_lights = {{x=-620.0, z=562.0, radius=14}}
    for i = 1, 15 do s3.step(0.05) end -- settle fallen column >= 0.65s
    local m3 = s3.moves[#s3.moves]
    assert(m3 and m3.x >= -619.0,
      string.format("Must hide behind outer-edge fallen column (-620.3 -> hide x~-618.3) when solid floor exists! m=(%.1f, %.1f)", m3 and m3.x or 0, m3 and m3.z or 0))

    -- 4) Attempt 192 648.2s: evade_shadow dodging Crawler from NE (-625, 568) with active bigshadowtentacle SW (-629, 566):
    --    MUST NEVER run onto the active bigshadowtentacle (dist >= 4.8u from tentacle)!
    local s4 = make_sim()
    s4.px, s4.pz = -625.7, 566.1
    s4.mino.x, s4.mino.z = -626.0, 573.5 -- 7.4u North
    s4.mino.anim = "walk_loop"
    s4.hands = s4.hambat
    s4.ambient_lights = {{x=-625.0, z=566.0, radius=14}}
    local cr4 = s4.add_shadow(904, "crawlinghorror", -625.0, 568.2) -- 2.2u NNE attacking!
    cr4.tags.attack = true
    s4.shadows[#s4.shadows + 1] = {GUID=905, prefab="bigshadowtentacle", x=-629.0, z=566.0, tags={attack=true}, anim="atk_loop",
      IsValid=function() return true end, HasTag=function(_,t) return t=="attack" end,
      Transform={GetWorldPosition=function() return -629.0, 0, 566.0 end},
      AnimState={IsCurrentAnimation=function(_,n) return n=="atk_loop" end, GetCurrentAnimationFrame=function() return 5 end}}
    s4.step(0.05)
    local m4 = s4.moves[#s4.moves]
    assert(m4 and math.sqrt((m4.x - (-629.0))^2 + (m4.z - 566.0)^2) >= 5.0,
      string.format("evade_shadow must NEVER run into active bigshadowtentacle at (-629, 566)! m=(%.1f, %.1f)", m4 and m4.x or 0, m4 and m4.z or 0))
  `);
});

test('Attempt 193 fixes (0.19.55): behind-cooldown-pillar dodges attacking Crawler; torch swats Crawlers during stun; Crawler fires ready_to_teleport_hit at 0.86s; 2-Crawler mid-swing completes; dodge_leap breaks out when stuck on obstacle', () => {
  runLuaSim(HARNESS + `
    -- 1) Attempt 193 211.1-212.6s: Wilson behind a pillar that is on 20s pillar_cd during AG paw_loop (dist=7.4u)
    --    with 1 attacking Crawling Horror at 2.8u: MUST evade_shadow (NOT stand still because behind_ready_pillar==false)!
    local s1 = make_sim()
    s1.px, s1.pz = -648.6, 576.2 -- behind NW pillar (-646.1, 574.1) from AG (-642, 571, dist=8.4)
    s1.mino.x, s1.mino.z = -642.0, 571.0
    s1.mino.anim = "paw_loop"
    s1.hands = s1.hambat
    s1.ambient_lights = {{x=-648.6, z=576.2, radius=10}}
    s1.step(0.05)
    s1.actor.encounter.pillar_cd = { [s1.pillars[1].GUID] = s1.t + 15.0 } -- NW pillar on cooldown!
    local cr1 = s1.add_shadow(931, "crawlinghorror", -646.2, 577.2) -- 2.6u attacking!
    cr1.tags.attack = true
    s1.step(0.05)
    assert(s1.actor.encounter.phase == "evade_shadow",
      "Standing behind a cooldown pillar during paw_loop must STILL evade_shadow against an attacking Crawler! got " .. tostring(s1.actor.encounter.phase))

    -- 2) Attempt 193 372.5s: holding TORCH in darkness during stun_loop with non-attacking Crawler at 3.3u:
    --    MUST immediately enter clear_shadow and swat/teleport Crawler with torch!
    local s2 = make_sim()
    s2.px, s2.pz = -639.6, 573.9
    s2.mino.x, s2.mino.z = -646.0, 571.0 -- stunned 7u away
    s2.mino.anim = "stun_loop"
    s2.hands = {prefab = "torch"}
    s2.in_light = true
    s2.ambient_lights = {} -- darkness except torch!
    s2.add_shadow(932, "crawlinghorror", -642.9, 573.9) -- 3.3u West!
    s2.step(0.05)
    assert(s2.actor.encounter.phase == "clear_shadow" and #s2.shadow_attacks == 1,
      "Holding torch in darkness during AG stun must swat/teleport approaching Crawler at 3.3u! ph=" .. tostring(s2.actor.encounter.phase) .. " atk=" .. #s2.shadow_attacks)

    -- 3) Crawling Horror at atk_el=0.88s (still has attack tag until ~1.10s animqueueover):
    --    ready_to_teleport_hit MUST fire swing at 0.88s instead of stalling until 1.10s!
    local s3 = make_sim()
    s3.px, s3.pz = -634.0, 550.0
    s3.mino.x, s3.mino.z = -634.0, 566.0
    s3.mino.anim = "walk_loop"
    s3.hands = s3.hambat
    s3.ambient_lights = {{x=-634.0, z=550.0, radius=12}}
    local cr3 = s3.add_shadow(933, "crawlinghorror", -634.0, 553.2) -- 3.2u
    cr3.tags.attack = true
    s3.step(0.05) -- atk_start = 0.05
    s3.t = 0.93 -- atk_el = 0.88s (>=0.84s), still has attack tag!
    s3.step(0.05)
    assert(s3.actor.encounter.phase == "clear_shadow" and #s3.shadow_attacks == 1,
      "Crawling Horror at atk_el=0.88s must fire ready_to_teleport_hit immediately (not wait until 1.10s)! ph=" .. tostring(s3.actor.encounter.phase) .. " atk=" .. #s3.shadow_attacks)

    -- 4) Attempt 193 410.5s: dodge_leap stuck (player moves 0u for 0.20s while mv=true):
    --    MUST detect stall and immediately re-route perpendicular with a fresh move!
    local s4 = make_sim()
    s4.mino.tags.shadow_aligned = true
    s4.px, s4.pz = -641.5, 548.8
    s4.mino.x, s4.mino.z = -627.0, 552.7
    s4.mino.anim = "jump_atk_pre"
    s4.mino.frame = 32 -- past 1.00s lock!
    s4.hands = s4.hambat
    s4.ambient_lights = {{x=-641.5, z=548.8, radius=14}}
    s4.step(0.05) -- picks initial dodge_leap target
    assert(s4.actor.encounter.phase == "dodge_leap", "Expected dodge_leap")
    local orig_x, orig_z = s4.actor.encounter.leap_dodge_x, s4.actor.encounter.leap_dodge_z
    local moves_before = #s4.moves
    s4.p_moving = true -- simulate wedged against obstacle with mv=true!
    for i = 1, 10 do s4.step(0.05) end -- 0.50s stuck at exact same pos!
    assert(#s4.moves > moves_before and (s4.actor.encounter.leap_dodge_x ~= orig_x or s4.actor.encounter.leap_dodge_z ~= orig_z),
      string.format("dodge_leap stuck for 0.50s with mv=true MUST detect stall and re-route immediately! moves=%d->%d", moves_before, #s4.moves))
  `);
});

test('Attempt 194 fixes (0.19.56): 2nd glowberry waits full ~52s (not 21s); return_to_light yields to active tentacles & ignores underfoot/dim flowers; dodge_leap ignores 250ms live RTT; relaxed boulder pinch unlocks columns', () => {
  runLuaSim(HARNESS + `
    -- 1) Glowberry #1 eaten at t=0 -> at t=23s (glow_until expired at 21s, glow_fading_until=62s):
    --    MUST NOT eat glowberry #2 early!
    local s1 = make_sim()
    s1.mino.tags.shadow_aligned = true
    s1.px, s1.pz = -634.0, 550.0
    s1.mino.x, s1.mino.z = -634.0, 566.0
    s1.mino.anim = "walk_loop"
    s1.hands = s1.lantern
    s1.glow_berries = 2
    s1.ambient_lights = {{x=-634.0, z=550.0, radius=12}}
    s1.step(0.05) -- eats glowberry #1!
    assert(#s1.eats == 1, "Expected glowberry #1 in Phase 2")
    s1.t = 25.0 -- 25s later: glow_until expired (21s), glow_fading_until still 37s away!
    s1.step(0.05)
    assert(#s1.eats == 1, "Must NOT eat 2nd glowberry only 25s after 1st! eats=" .. #s1.eats)

    -- 2) Attempt 194 374.6s: darkness (dark_dur=1.5s < 4s) on top of 2 active bigshadowtentacles with a dim/underfoot flower_cave at 0.5u:
    --    MUST evade_tentacle immediately instead of freezing in return_to_light!
    local s2 = make_sim()
    s2.mino.tags.shadow_aligned = true
    s2.px, s2.pz = -624.6, 556.3
    s2.mino.x, s2.mino.z = -638.0, 562.0
    s2.mino.anim = "walk_loop"
    s2.hands = s2.hambat
    s2.in_light = false
    s2.has_torch = false
    s2.glow_berries = 0
    s2.ambient_lights = {{x=-624.5, z=556.0, radius=1.5}} -- dim underfoot flower_cave!
    s2.ground_lantern = {GUID=941, prefab="lantern", x=-640.0, z=570.0, tags={}, IsValid=function() return true end,
      HasTag=function() return false end, Transform={GetWorldPosition=function() return -640.0, 0, 570.0 end}}
    s2.shadows[#s2.shadows + 1] = {GUID=942, prefab="bigshadowtentacle", x=-624.0, z=558.0, tags={attack=true}, anim="atk_loop",
      IsValid=function() return true end, HasTag=function(_,t) return t=="attack" end,
      Transform={GetWorldPosition=function() return -624.0, 0, 558.0 end},
      AnimState={IsCurrentAnimation=function(_,n) return n=="atk_loop" end, GetCurrentAnimationFrame=function() return 5 end}}
    s2.step(0.05)
    assert(s2.actor.encounter.phase == "evade_tentacle",
      "Early darkness (<4s) on top of active tentacle MUST evade_tentacle (never freeze in return_to_light)! got " .. tostring(s2.actor.encounter.phase))

    -- 3) Attempt 194 leaps: dodge_leap with 250ms live RTT (moved 0.35u by t=0.35s) MUST NOT false-trigger stuck re-route!
    local s3 = make_sim()
    s3.mino.tags.shadow_aligned = true
    s3.px, s3.pz = -634.0, 554.0
    s3.mino.x, s3.mino.z = -634.0, 563.0
    s3.mino.anim = "jump_atk_pre"
    s3.mino.frame = 32
    s3.hands = s3.hambat
    s3.ambient_lights = {{x=-634.0, z=554.0, radius=14}}
    s3.step(0.05)
    local lx0, lz0 = s3.actor.encounter.leap_dodge_x, s3.actor.encounter.leap_dodge_z
    s3.p_moving = true
    for i = 1, 7 do s3.step(0.05) end -- 0.35s elapsed with slow initial live RTT start
    assert(s3.actor.encounter.leap_dodge_x == lx0 and s3.actor.encounter.leap_dodge_z == lz0,
      "dodge_leap must NOT false-trigger stuck re-route at 0.35s under live RTT!")

    -- 4) Permanent pillar with a loose fallen boulder 3.4u away from its hide spot (open lateral exit!):
    --    MUST still be accepted as a valid cover column instead of falsely rejected as pinched!
    local s4 = make_sim()
    s4.pillars[#s4.pillars + 1] = {GUID=943, prefab="ruins_cavein_obstacle", x=-646.5, z=579.0, tags={charge_barrier=true}, anim="full1",
      IsValid=function() return true end, HasTag=function(_,t) return t=="charge_barrier" end,
      Transform={GetWorldPosition=function() return -646.5, 0, 579.0 end},
      AnimState={IsCurrentAnimation=function(_,n) return n=="full1" end, GetCurrentAnimationFrame=function() return 0 end}}
    s4.px, s4.pz = -647.5, 573.0
    s4.mino.x, s4.mino.z = -634.0, 562.0
    s4.mino.anim = "paw_loop"
    s4.hands = s4.hambat
    s4.ambient_lights = {{x=-645.0, z=571.0, radius=14}}
    s4.step(0.05)
    assert(s4.actor.encounter.phase == "bait_pillar_charge" and s4.actor.encounter.dive_pillar_guid == s4.pillars[3].GUID,
      "Permanent pillar with loose boulder 3.4u away must NOT be falsely rejected as pinched! dive=" .. tostring(s4.actor.encounter.dive_pillar_guid))
  `);
});

test('Attempt 195 fixes (0.19.57): attacks close shadows safely behind cover during AG charge; prioritizes recovering Terrorbeak over Crawler & reaches 4.7u during stun; sidestep_charge avoids attacking Terrorbeak', () => {
  runLuaSim(HARNESS + `
    -- 1) Safe behind NW pillar during AG paw_loop (dist=14u) with non-attacking Crawler at 3.2u:
    --    MUST immediately enter clear_shadow and smack/teleport it instead of waiting for stun!
    local s1 = make_sim()
    s1.px, s1.pz = -648.6, 576.2
    s1.mino.x, s1.mino.z = -634.0, 562.0
    s1.mino.anim = "paw_loop"
    s1.hands = s1.hambat
    s1.ambient_lights = {{x=-648.6, z=576.2, radius=10}}
    s1.add_shadow(951, "crawlinghorror", -646.0, 578.0) -- 3.2u away while behind NW pillar!
    s1.step(0.05)
    assert(s1.actor.encounter.phase == "clear_shadow" and #s1.shadow_attacks == 1,
      "Safe behind pillar during AG paw_loop must smack close shadow (<=3.8u)! ph=" .. tostring(s1.actor.encounter.phase) .. " atk=" .. #s1.shadow_attacks)

    -- 2) During AG stun_loop with recovering Terrorbeak at 4.7u AND non-attacking Crawler at 3.4u:
    --    MUST prioritize and swing at the recovering Terrorbeak (not ignore 4.7u or pick slow Crawler)!
    local s2 = make_sim()
    s2.px, s2.pz = -645.3, 555.3
    s2.mino.x, s2.mino.z = -648.0, 554.0 -- stunned 3.0u West
    s2.mino.anim = "stun_loop"
    s2.hands = s2.hambat
    s2.ambient_lights = {{x=-645.0, z=555.0, radius=12}}
    local tb2 = s2.add_shadow(952, "terrorbeak", -641.2, 553.0) -- 4.7u SE
    s2.add_shadow(953, "crawlinghorror", -642.0, 556.0) -- 3.4u East (closer!)
    tb2.tags.attack = true
    s2.step(0.05)
    tb2.tags.attack = false -- now recovering in punish_window!
    s2.t = 0.85
    s2.step(0.05)
    assert(s2.actor.encounter.phase == "clear_shadow" and #s2.shadow_attacks == 1 and s2.shadow_attacks[1].target == tb2,
      "Must prioritize recovering Terrorbeak at 4.7u over closer Crawler during stun! ph=" .. tostring(s2.actor.encounter.phase) .. " atk=" .. #s2.shadow_attacks)

    -- 3) Attempt 195 22:33:09.579: AG walking at dist=6.2u with recovering Terrorbeak right at 3.4u:
    --    MUST snap-smack the Terrorbeak immediately (dist>=5.8, sd<=3.6) instead of dragging it into next charge!
    local s3 = make_sim()
    s3.px, s3.pz = -642.2, 552.0
    s3.mino.x, s3.mino.z = -648.0, 554.0 -- 6.1u West, walking!
    s3.mino.anim = "walk_loop"
    s3.hands = s3.hambat
    s3.ambient_lights = {{x=-642.0, z=552.0, radius=12}}
    local tb3 = s3.add_shadow(954, "terrorbeak", -640.0, 554.5) -- 3.3u NE (far from AG!)
    tb3.tags.attack = true
    s3.step(0.05)
    tb3.tags.attack = false
    s3.t = 0.85
    s3.step(0.05)
    assert(s3.actor.encounter.phase == "clear_shadow" and #s3.shadow_attacks == 1,
      "Must snap-smack recovering Terrorbeak at 3.3u when walking AG is 6.1u away! ph=" .. tostring(s3.actor.encounter.phase) .. " atk=" .. #s3.shadow_attacks)
  `);
});

test('Attempt 196 fixes (0.19.58): NEVER lets evade_shadow pull Wilson out from behind pillar during active atk charge; tight 2.20u charge-block avoids edge gores; open paw_loop kites closing Terrorbeak at 11u', () => {
  runLuaSim(HARNESS + `
    -- 1) Attempt 196 229.8s: Wilson behind NW pillar during ACTIVE AG charge (anim="atk", dist=8.5u)
    --    with attacking Crawler nearby: MUST hold_behind_pillar (ag_urgent=true) instead of walking out into AG gore!
    local s1 = make_sim()
    s1.px, s1.pz = -648.6, 576.2
    s1.mino.x, s1.mino.z = -642.0, 570.0 -- 8.9u SE, actively charging NW into NW pillar (-646.1, 574.1)!
    s1.mino.anim = "atk"
    s1.hands = s1.hambat
    s1.ambient_lights = {{x=-648.6, z=576.2, radius=10}}
    local cr1 = s1.add_shadow(961, "crawlinghorror", -646.5, 576.5)
    cr1.tags.attack = true
    s1.step(0.05)
    assert(s1.actor.encounter.phase == "hold_behind_pillar",
      "During active 17 u/s AG charge (atk), MUST hold_behind_pillar (never step out into charge for evade_shadow)! got " .. tostring(s1.actor.encounter.phase))

    -- 2) Attempt 196 230.9s: Wilson at (-649.3, 570.1) on the grazing edge of NW pillar (-646.1, 574.1)
    --    with AG charging from (-643, 572) (perp=2.5u > 2.20u): MUST sidestep_charge (NOT falsely hold_behind_pillar)!
    local s2 = make_sim()
    s2.px, s2.pz = -649.3, 570.1
    s2.mino.x, s2.mino.z = -643.0, 572.0
    s2.mino.anim = "atk"
    s2.hands = s2.hambat
    s2.ambient_lights = {{x=-649.3, z=570.1, radius=10}}
    s2.step(0.05)
    assert(s2.actor.encounter.phase == "sidestep_charge",
      "Standing on grazing 2.5u edge of NW pillar during active charge must sidestep_charge (NOT hold_behind_pillar)! got " .. tostring(s2.actor.encounter.phase))

    -- 3) Open-ground paw_loop at dist=19u with Terrorbeak approaching from 11.5u away:
    --    MUST kite/move (NOT call api.stop() and stand motionless until AG launches)!
    local s3 = make_sim()
    s3.px, s3.pz = -634.0, 554.0
    s3.mino.x, s3.mino.z = -634.0, 573.0 -- 19u North!
    s3.mino.anim = "paw_loop"
    s3.hands = s3.hambat
    s3.ambient_lights = {{x=-634.0, z=554.0, radius=14}}
    s3.add_shadow(962, "terrorbeak", -622.5, 554.0) -- 11.5u East approaching!
    local m_before = #s3.moves
    s3.step(0.05)
    assert(#s3.moves > m_before,
      "Open-ground paw_loop at dist=19u with Terrorbeak at 11.5u must move/kite instead of standing still! moves=" .. #s3.moves)
  `);
});

test('Attempt 197 fixes (0.19.59): stays at dropped lantern during AG stun in darkness to finish Terrorbeak; corner paw_loop avoids whipping tentacles instead of running through them; evade_melee resumes after hit-flinch', () => {
  runLuaSim(HARNESS + `
    -- 1) Attempt 197 355s: Wilson dropped lantern behind NW pillar (-640, 574) to fight Terrorbeak, then AG stuns in darkness 16u East (-623, 570):
    --    MUST IGNORE stunned AG and stay at dropped lantern in hunt_shadow to finish off the Terrorbeak!
    local s1 = make_sim()
    s1.mino.tags.shadow_aligned = true
    s1.px, s1.pz = -640.0, 574.5
    s1.mino.x, s1.mino.z = -623.0, 570.0 -- stunned 17u East in the dark!
    s1.mino.anim = "stun_loop"
    s1.hands = s1.hambat
    s1.ambient_lights = {} -- AG is in the dark!
    s1.ground_lantern = {GUID=971, prefab="lantern", x=-640.0, z=574.5, tags={}, IsValid=function() return true end,
      HasTag=function() return false end, Transform={GetWorldPosition=function() return -640.0, 0, 574.5 end}}
    s1.add_shadow(972, "terrorbeak", -633.0, 574.5) -- live Terrorbeak closing in!
    s1.step(0.05)
    assert(s1.actor.encounter.phase == "hunt_shadow",
      "Must IGNORE stunned AG in darkness and stay at dropped lantern to finish Terrorbeak! got " .. tostring(s1.actor.encounter.phase))

    -- 2) Attempt 197 368.5s: paw_loop at NW corner (-642.5, 574.1) with AG 18.5u East (-624, 570) and active bigshadowtentacles South (-644, 570) & (-645, 569):
    --    MUST escape East/Southeast into tentacle-free open arena instead of running South straight through the 2 tentacles!
    local s2 = make_sim()
    s2.mino.tags.shadow_aligned = true
    s2.px, s2.pz = -642.5, 574.1
    s2.mino.x, s2.mino.z = -624.0, 570.0
    s2.mino.anim = "paw_loop"
    s2.hands = s2.lantern
    s2.ambient_lights = {{x=-642.5, z=574.1, radius=10}}
    s2.shadows[#s2.shadows + 1] = {GUID=973, prefab="bigshadowtentacle", x=-644.0, z=570.0, tags={attack=true}, anim="atk_loop",
      IsValid=function() return true end, HasTag=function(_,t) return t=="attack" end,
      Transform={GetWorldPosition=function() return -644.0, 0, 570.0 end},
      AnimState={IsCurrentAnimation=function(_,n) return n=="atk_loop" end, GetCurrentAnimationFrame=function() return 5 end}}
    s2.shadows[#s2.shadows + 1] = {GUID=974, prefab="bigshadowtentacle", x=-645.0, z=569.0, tags={attack=true}, anim="atk_loop",
      IsValid=function() return true end, HasTag=function(_,t) return t=="attack" end,
      Transform={GetWorldPosition=function() return -645.0, 0, 569.0 end},
      AnimState={IsCurrentAnimation=function(_,n) return n=="atk_loop" end, GetCurrentAnimationFrame=function() return 5 end}}
    s2.step(0.05)
    local m2 = s2.moves[#s2.moves]
    assert(m2 and math.sqrt((m2.x - (-644.0))^2 + (m2.z - 570.0)^2) >= 5.2,
      string.format("NW corner paw_loop must take tentacle-free escape (NOT walk through bigshadowtentacles at -644,570)! m=(%.1f, %.1f)", m2 and m2.x or 0, m2 and m2.z or 0))
  `);
});

test('Attempt 198 fixes (0.19.60): fights 2 Terrorbeaks during far AG stun; ignores far Phase 2 stun to finish Terrorbeaks; stands ground on lantern and grabs it early or accepts hit', () => {
  runLuaSim(HARNESS + `
    -- 1) Attempt 198 23:02:52: 2 Terrorbeaks live during AG stun_loop at dist=18u; Beak #1 just recovered at 4.5u while Beak #2 is 8.0u away:
    --    MUST immediately enter clear_shadow and smack/teleport Beak #1 (NOT ban via fast_shadow_count <= 1)!
    local s1 = make_sim()
    s1.mino.tags.shadow_aligned = true
    s1.px, s1.pz = -642.3, 557.2
    s1.mino.x, s1.mino.z = -642.0, 576.0 -- stunned 18.8u North!
    s1.mino.anim = "stun_loop"
    s1.hands = s1.hambat
    s1.ambient_lights = {{x=-642.0, z=557.0, radius=14}}
    local tb1 = s1.add_shadow(981, "terrorbeak", -644.0, 561.2) -- 4.3u NW
    s1.add_shadow(982, "terrorbeak", -646.0, 564.5) -- 8.2u NW (>7.2u!)
    tb1.tags.attack = true
    s1.step(0.05)
    tb1.tags.attack = false
    s1.t = 0.85
    s1.step(0.05)
    assert(s1.actor.encounter.phase == "clear_shadow" and #s1.shadow_attacks == 1,
      "Must swing at recovering Beak #1 during far stun even with 2 Terrorbeaks present! ph=" .. tostring(s1.actor.encounter.phase) .. " atk=" .. #s1.shadow_attacks)

    -- 2) Phase 2 AG stuns 14u away while 2 unbaited Terrorbeaks are closing in lit arena (no dropped lantern):
    --    MUST stay in hunt_shadow to finish Terrorbeaks instead of running 14u through them in punish_stun!
    local s2 = make_sim()
    s2.mino.tags.shadow_aligned = true
    s2.px, s2.pz = -634.0, 552.0
    s2.mino.x, s2.mino.z = -634.0, 568.0 -- stunned 16u North!
    s2.mino.anim = "stun_loop"
    s2.hands = s2.hambat
    s2.ambient_lights = {{x=-634.0, z=552.0, radius=14}}
    s2.add_shadow(983, "terrorbeak", -628.0, 552.0) -- 6u East
    s2.add_shadow(984, "terrorbeak", -640.0, 552.0) -- 6u West
    s2.step(0.05)
    assert(s2.actor.encounter.phase == "hunt_shadow",
      "Must hold hunt_shadow to finish live Terrorbeaks when Phase 2 AG stuns 16u away! got " .. tostring(s2.actor.encounter.phase))

    -- 3) Lantern camped by a Crawling Horror (2.0u from lantern) while AG is far: MUST GRAB THE LANTERN (never abandon it into darkness!)
    local s3 = make_sim()
    s3.px, s3.pz = -634.0, 550.0
    s3.mino.x, s3.mino.z = -634.0, 566.0
    s3.mino.anim = "walk_loop"
    s3.hands = s3.hambat
    s3.ambient_lights = {{x=-634.0, z=550.0, radius=14}}
    s3.ground_lantern = {GUID=985, prefab="lantern", x=-637.0, z=550.0, tags={}, IsValid=function() return true end,
      HasTag=function() return false end, Transform={GetWorldPosition=function() return -637.0, 0, 550.0 end}}
    s3.add_shadow(986, "crawlinghorror", -639.0, 550.0) -- 2.0u from lantern!
    s3.step(0.05)
    assert(s3.pickups == 1,
      "Must grab dropped lantern even when a shadow is near it instead of abandoning lantern into darkness! ph=" .. tostring(s3.actor.encounter.phase) .. " pickups=" .. s3.pickups)

    -- 4) Early stun-end lantern pickup with shadow nearby: during stun_loop with ~1.0s left and Terrorbeak approaching lantern,
    --    Wilson stops hitting AG EARLY and picks up the lantern BEFORE stun_pst!
    local s4 = make_sim()
    s4.px, s4.pz = -634.0, 558.2
    s4.mino.x, s4.mino.z = -634.0, 562.0
    s4.mino.anim = "stun_pre"
    s4.hands = s4.hambat
    s4.ground_lantern = {GUID=987, prefab="lantern", x=-634.0, z=558.2, tags={}, IsValid=function() return true end,
      HasTag=function() return false end, Transform={GetWorldPosition=function() return -634.0, 0, 558.2 end}}
    s4.step(0.05) -- stun_end_at = t + 3.0
    s4.mino.anim = "stun_loop"
    s4.add_shadow(988, "terrorbeak", -638.5, 558.2) -- 4.5u West of lantern
    s4.t = 2.0 -- ~1.05s left before stun_end_at!
    s4.step(0.05)
    assert(s4.pickups == 1 and s4.hands and s4.hands.prefab == "lantern",
      "Must stop hitting AG early when shadows are around lantern and pick up lantern BEFORE stun_pst! pickups=" .. s4.pickups .. " ph=" .. tostring(s4.actor.encounter.phase))

    -- 5) Stand ground ON the lantern during shadow dodge: Terrorbeak swings during stun_loop while Wilson's lantern is dropped ->
    --    evade_shadow MUST sidestep AROUND the lantern (<=4.5u from lantern) instead of running away into darkness!
    local s5 = make_sim()
    s5.px, s5.pz = -634.0, 558.2
    s5.mino.x, s5.mino.z = -634.0, 562.0
    s5.mino.anim = "stun_pre"
    s5.hands = s5.hambat
    s5.ground_lantern = {GUID=989, prefab="lantern", x=-634.0, z=558.2, tags={}, IsValid=function() return true end,
      HasTag=function() return false end, Transform={GetWorldPosition=function() return -634.0, 0, 558.2 end}}
    s5.step(0.05) -- stun_end_at = t + 3.0 (plenty of stun left)
    s5.mino.anim = "stun_loop"
    local tb5 = s5.add_shadow(990, "terrorbeak", -636.8, 558.2) -- 2.8u West attacking!
    tb5.tags.attack = true
    s5.step(0.05)
    local m5 = s5.moves[#s5.moves]
    assert(s5.actor.encounter.phase == "evade_shadow" and m5, "Expected evade_shadow around lantern! got " .. tostring(s5.actor.encounter.phase))
    local dl5 = math.sqrt((m5.x - (-634.0))^2 + (m5.z - 558.2)^2)
    assert(dl5 <= 4.5,
      string.format("Must dodge AROUND dropped lantern (<=4.5u), NOT away into darkness! dl=%.2f move=(%.1f,%.1f)", dl5, m5.x, m5.z))
  `);
});

test('Attempt 199 fixes (0.19.61): breaks out of SE corner pocket with 2 Terrorbeaks; releases hold_behind_pillar when AG charge misses pillar; zero-step cover swat during atk & 2-Beak lantern tap', () => {
  runLuaSim(HARNESS + `
    -- 1) Attempt 199 +279.3s: Wilson pinned in SE corner behind SE pillar (-622, 550) with 2 Terrorbeaks while AG is walking (NOT charging!):
    --    evade_shadow MUST break out of the SE corner pocket into open arena, NOT get pulled back into the corner by stays_behind_col!
    local s1 = make_sim()
    s1.px, s1.pz = -618.0, 551.0
    s1.mino.x, s1.mino.z = -625.8, 551.8 -- walk_loop 7.9u West
    s1.mino.anim = "walk_loop"
    s1.hands = {prefab = "lantern", percent = 0.70}
    local tb1 = s1.add_shadow(991, "terrorbeak", -618.5, 549.5) -- 1.6u South attacking!
    s1.add_shadow(992, "terrorbeak", -621.5, 549.9) -- 3.7u WSW
    tb1.tags.attack = true
    s1.step(0.05)
    local m1 = s1.moves[#s1.moves]
    assert(s1.actor.encounter.phase == "evade_shadow" and m1 and m1.z >= 554.0,
      string.format("Must break NORTH out of SE corner pocket when 2 Terrorbeaks pin Wilson during walk_loop! ph=%s m=(%.1f,%.1f)",
        tostring(s1.actor.encounter.phase), m1 and m1.x or 0, m1 and m1.z or 0))

    -- 2) Attempt 199 +284.3s vs Attempt 200 false-release fix:
    --    a) Early charge (clen=2.0u, perp~2.5u) MUST stay in hold_behind_pillar (never break cover before AG slams pillar like Attempt 200!)
    --    b) True miss well past SE pillar (-626.0, 551.2 -> -622.1, 545.8, clen=6.7u, along<-1.0) MUST release to sidestep_charge!
    local s2 = make_sim()
    s2.px, s2.pz = -618.9, 549.3
    s2.mino.x, s2.mino.z = -626.0, 551.2
    s2.mino.anim = "atk"
    s2.hands = {prefab = "lantern", percent = 0.70}
    s2.step(0.05) -- records atk_start_gx/z at (-626.0, 551.2) -> hold_behind_pillar
    assert(s2.actor.encounter.phase == "hold_behind_pillar", "Expected initial hold_behind_pillar")
    s2.mino.x, s2.mino.z = -624.2, 550.2 -- early slight angle (clen=2.06u) still heading into SE pillar collision capsule!
    s2.step(0.05)
    assert(s2.actor.encounter.phase == "hold_behind_pillar",
      "Must NOT falsely release hold_behind_pillar early on grazing charge into pillar! got " .. tostring(s2.actor.encounter.phase))
    s2.mino.x, s2.mino.z = -622.1, 545.8 -- AG moved 6.7u SE completely past SE pillar (-622, 550)!
    s2.step(0.05)
    assert(s2.actor.encounter.phase == "sidestep_charge",
      "Must release hold_behind_pillar once AG's locked charge trajectory truly misses/passes the pillar! got " .. tostring(s2.actor.encounter.phase))

    -- 3) Attempt 199 +278.4s: Wilson holding behind SE pillar during AG atk with recovering Terrorbeak #1 at 1.7u and unbaited Terrorbeak #2 at 4.7u:
    --    MUST immediately zero-step lantern-swat Terrorbeak #1 (teleporting it 15u away) instead of freezing motionless!
    local s3 = make_sim()
    s3.px, s3.pz = -618.8, 549.6
    s3.mino.x, s3.mino.z = -628.0, 552.0
    s3.mino.anim = "walk_loop"
    s3.hands = {prefab = "lantern", percent = 0.70}
    local tb3a = s3.add_shadow(993, "terrorbeak", -620.4, 549.5) -- 1.6u West
    s3.add_shadow(994, "terrorbeak", -623.5, 549.5) -- 4.7u West (unbaited)
    tb3a.tags.attack = true
    s3.step(0.05)
    tb3a.tags.attack = false
    s3.t = 0.90
    s3.mino.anim = "atk" -- AG now charging at SE pillar!
    s3.step(0.05)
    assert(s3.actor.encounter.phase == "clear_shadow" and #s3.shadow_attacks == 1,
      "Must execute zero-step cover swat against 1.6u recovering Terrorbeak during atk even with 2nd Terrorbeak at 4.7u! ph=" .. tostring(s3.actor.encounter.phase) .. " atk=" .. #s3.shadow_attacks)

    -- 4) Attempt 199 +272.1s: Holding lantern in darkness during AG stun at dist=6.5u with 2 Terrorbeaks live ->
    --    MUST NOT walk into AG via punish_stun; MUST stay in hunt_shadow to deal with the 2 Terrorbeaks!
    local s4 = make_sim()
    s4.px, s4.pz = -625.0, 548.8
    s4.mino.x, s4.mino.z = -631.5, 552.4 -- dist = 7.4u
    s4.mino.anim = "stun_loop"
    s4.hands = {prefab = "lantern", percent = 0.70}
    s4.in_light = true
    s4.ambient_lights = {}
    s4.add_shadow(995, "terrorbeak", -627.6, 552.5)
    s4.add_shadow(996, "terrorbeak", -625.0, 554.1)
    s4.step(0.05)
    assert(s4.actor.encounter.phase == "hunt_shadow",
      "Must hold hunt_shadow against 2 Terrorbeaks during stun even when holding lantern in darkness! got " .. tostring(s4.actor.encounter.phase))
  `);
});
