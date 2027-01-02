//! Training-only state. The actor is encoded from a separate ZeroCheatView.
//! Entity rows follow delivered client GUIDs, including under observation delay.
//! A missing component or a retired GUID contributes zeros.

use crate::zero_cheat::NATIVE_V1_MAX_ENT_SLOTS;
use crate::{RlError, RpcDelayQueue, ZeroCheatView};
use mlua::{Function, Lua, Table};

pub const PRIV_GLOBAL_DIM: usize = 16;
pub const PRIV_ENT_DIM: usize = 16;
pub const PRIV_DIM: usize = PRIV_GLOBAL_DIM + NATIVE_V1_MAX_ENT_SLOTS * PRIV_ENT_DIM;

/// Clamp only normalized fields. A missing denominator (e.g. scenery with no HP) is zero.
pub(crate) fn fraction(value: f32, max: f32) -> f32 {
    if max > 0.0 {
        (value / max).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Raw seconds for timers, world units for distances. Only the last conversion
/// into the C buffer normalizes them, identically on both backends.
#[derive(Default, Debug)]
pub(crate) struct PrivGlobal {
    pub charlie_elapsed: f32,
    pub charlie_target: f32,
    pub hp_frac: f32,
    pub hunger_frac: f32,
    pub sanity_frac: f32,
    pub rtt_ms: f32,
    pub pending: usize,
    pub remaining_frac: f32,
    pub attack_cd: f32,
    pub impact: f32,
    pub pending_mobs: usize,
    pub hostile_hp_frac: f32,
    pub offscreen_count: usize,
    pub offscreen_nearest: f32,
    pub urgent_loot: usize,
    pub archetype: u8,
}

impl PrivGlobal {
    pub fn write(&self, dst: &mut [f32]) {
        dst.fill(0.0);
        dst[..PRIV_GLOBAL_DIM].copy_from_slice(&[
            fraction(self.charlie_elapsed, self.charlie_target),
            self.charlie_target / 10.0,
            self.hp_frac,
            self.hunger_frac,
            self.sanity_frac,
            self.rtt_ms / 300.0,
            self.pending as f32 / 16.0,
            self.remaining_frac,
            self.attack_cd / 0.4,
            self.impact / (8.0 / 30.0),
            self.pending_mobs as f32 / 8.0,
            self.hostile_hp_frac,
            self.offscreen_count as f32 / 32.0,
            self.offscreen_nearest / 64.0,
            self.urgent_loot as f32 / 16.0,
            self.archetype as f32 / 15.0,
        ]);
    }
}

#[derive(Default, Debug)]
pub(crate) struct PrivEntity {
    pub hp: f32,
    pub max_hp: f32,
    pub attack_cd: f32,
    pub windup: f32,
    pub recovery: f32,
    pub chase: f32,
    pub leash_frac: f32,
    pub burn: f32,
    pub sleep: f32,
    pub armor_dr: f32,
    pub fuel: f32,
    pub targets_player: bool,
    pub panflute_immune: bool,
    pub brain_state: f32,
    pub eta: f32,
    pub goal: bool,
}

impl PrivEntity {
    pub fn write(&self, dst: &mut [f32], slot: usize) {
        let start = PRIV_GLOBAL_DIM + slot * PRIV_ENT_DIM;
        dst[start..start + PRIV_ENT_DIM].copy_from_slice(&[
            fraction(self.hp, self.max_hp),
            self.max_hp.max(0.0).ln_1p() / 10.0,
            self.attack_cd / 6.0,
            self.windup / 2.0,
            self.recovery / 2.0,
            self.chase / 20.0,
            self.leash_frac,
            self.burn / 10.0,
            self.sleep / 20.0,
            self.armor_dr,
            self.fuel,
            u8::from(self.targets_player) as f32,
            u8::from(self.panflute_immune) as f32,
            self.brain_state,
            self.eta / 3.0,
            u8::from(self.goal) as f32,
        ]);
    }
}

/// Unlike the client extractor this function can read authoritative Lua
/// components. It is never compiled on actor-only runs. Timers come from the
/// active SG, combat, chase node, scheduled tasks and projectile components.
const PRIV_LUA: &str = r#"
local function task_time(task)
    return task and task.nexttick and math.max(0, task.nexttick-GetTick()) * GetTickTime() or 0
end
local function chase_time(node)
    if not node then return 0 end
    if node.startruntime and node.max_chase_time and node.status == RUNNING then
        return math.max(0, node.startruntime + node.max_chase_time - GetTime())
    end
    if node.children then
        for _,child in ipairs(node.children) do
            local remaining = chase_time(child)
            if remaining > 0 then return remaining end
        end
    end
    return 0
end
local impact_frame = {
    spider=25, spider_hider=25, spider_dropper=25, spider_warrior=25, spider_spitter=25,
    tallbird=12, beefalo=12, hound=16, firehound=16, icehound=16, pigman=13,
    merm=13, otter=15, catcoon=16, killerbee=15, bee=15, lightninggoat=12,
    knight=14, knight_nightmare=14, bishop=24, bishop_nightmare=24,
    crawlinghorror=16, terrorbeak=16, crawlingnightmare=16, nightmarebeak=16, ruinsnightmare=16,
    worm=25, bat=10, frog=25, slurper=30, minotaur=16, bunnyman=13, tentacle=7,
    monkey=17, slurtle=9, snurtle=9, mushgnome=23, molebat=10,
}
local function state_times(e)
    local sg = e.sg
    if not sg or not sg.currentstate then return 0,0,0 end
    local name = sg.currentstate.name
    local t = sg:GetTimeInState()
    local hit, eta = nil, 0
    if name == "attack" then
        hit = impact_frame[e.prefab]
        if e.prefab == "tentacle" and t > 7/30 then hit = 17 end
    elseif name == "warrior_attack" then hit = 19
    elseif name == "spitter_attack" then hit = 21
    elseif name == "throw" then hit = 14
    elseif name == "leap_attack_pre" then eta = math.max(0, sg.timeout or 0) + 15/30
    elseif name == "leap_attack" then eta = math.max(0, 15/30-t) end
    local recovery = 0
    if sg:HasStateTag("hit") or name == "hit" or name == "stun_hit" then
        recovery = sg.timeout or (e.AnimState:GetCurrentAnimationLength() - e.AnimState:GetCurrentAnimationTime())
    end
    return hit and math.max(0, hit/30-t) or eta, math.max(0,recovery), eta
end
local rows, visible = {}, {}
return function(s, ids, n)
    local p, g = s.player, s.player.components
    local hp, maxhp, goal_hp, goal_maxhp, hidden, nearest, urgent = 0,0,0,0,0,0,0
    for k in pairs(visible) do visible[k] = nil end
    for i = 1, n do visible[ids[i]] = true end
    for _,m in ipairs(s.mobs) do
        local e = m.ent
        maxhp = maxhp + m.maxhp
        if m.goal then
            goal_maxhp = goal_maxhp + m.maxhp
        end
        if not m.dead and e:IsValid() and e.components.health then
            local cur_hp = e.components.health.currenthealth
            hp = hp + cur_hp
            if m.goal then
                goal_hp = goal_hp + cur_hp
            end
            if not visible[e.GUID] then
                local dist = math.sqrt(e:GetDistanceSqToInst(p))
                if hidden == 0 or dist < nearest then nearest = dist end
                hidden = hidden+1
            end
        end
    end
    for _,item in pairs(s.loot) do
        if item:IsValid() and s.urgent[item.prefab] then urgent = urgent+1 end
    end
    local grue = g.grue
    local left = grue and grue.level and grue.nextHitTime or 0
    if left > (s.last_grue or 0) or left <= 0 then s.charlie_target = math.max(0,left) end
    s.last_grue = left
    local impact = p.sg and p.sg.currentstate and p.sg.currentstate.name == "attack"
        and math.max(0, 8/30 - p.sg:GetTimeInState()) or 0
    local tracked_hp_frac = goal_maxhp > 0 and (goal_hp / goal_maxhp) or (maxhp > 0 and (hp / maxhp) or 0)
    local globals = {
        math.max(0, s.charlie_target-left), s.charlie_target,
        g.health.currenthealth/g.health.maxhealth,
        g.hunger.current/g.hunger.max, g.sanity.current/g.sanity.max,
        g.combat:GetCooldown(), impact, s.pending, tracked_hp_frac, hidden, nearest, urgent
    }
    for i = 1,n do
        local id = ids[i]
        local e = Ents[id]
        if e and e:IsValid() then
            local row = rows[i] or {}
            rows[i] = row
            local c = e.components
            local health, combat, brain = c.health, c.combat, e.brain
            local windup, recovery, eta = state_times(e)
            local project = c.projectile
            if project and project.target and project.target:IsValid() and (project.speed or 0) > 0 then
                eta = math.sqrt(e:GetDistanceSqToInst(project.target))/project.speed
            end
            local root = brain and brain.bt and brain.bt.root
            local chase = chase_time(root)
            local home = c.homeseeker and c.homeseeker.home
            local leash = home and home:IsValid() and math.min(1,math.sqrt(e:GetDistanceSqToInst(home))/32) or 0
            local sleeper = c.sleeper
            local targeting = combat ~= nil and combat.target == p
            local sleeping = sleeper and sleeper:IsAsleep()
            local activity = not brain and 0 or (sleeping and .125 or recovery>0 and .25
                or windup>0 and 1 or chase>0 and .875 or targeting and .75 or .5)
            row[1] = health and health.currenthealth or 0
            row[2] = health and health.maxhealth or 0
            row[3] = combat and combat:GetCooldown() or 0
            row[4], row[5], row[6], row[7] = windup, recovery, chase, leash
            row[8] = c.burnable and c.burnable.burning and task_time(c.burnable.task) or 0
            row[9] = sleeping and task_time(sleeper.wearofftask) or 0
            row[10] = c.armor and c.armor.absorb_percent or health and health.absorb or 0
            row[11] = c.fueled and c.fueled.maxfuel > 0 and c.fueled.currentfuel/c.fueled.maxfuel or 0
            row[12] = targeting
            row[13] = combat ~= nil and not sleeper and not c.grogginess
            row[14], row[15] = activity, eta
            row[16] = (s.loot[id] ~= nil and s.urgent[e.prefab] == true)
                or (s.plan.aggressive and s.by_id[id] ~= nil and s.by_id[id].goal)
        else
            rows[i] = nil
        end
    end
    return globals,rows
end
"#;

pub(crate) struct PrivReader {
    read: Function,
    ids: Table,
}

impl PrivReader {
    pub fn new(lua: &Lua) -> Result<Self, RlError> {
        Ok(Self {
            read: lua.load(PRIV_LUA).set_name("@critic").eval()?,
            ids: lua.create_table_with_capacity(NATIVE_V1_MAX_ENT_SLOTS, 0)?,
        })
    }

    pub fn write(
        &self,
        state: &Table,
        view: &ZeroCheatView,
        rpc: &RpcDelayQueue,
        archetype: u8,
        remaining_frac: f32,
        dst: &mut [f32],
    ) -> Result<(), RlError> {
        if dst.len() != PRIV_DIM {
            return Err(RlError::Pool("wrong privileged buffer length".into()));
        }
        for (i, entity) in view.entities.iter().enumerate() {
            self.ids.raw_set(i + 1, entity.guid.0)?;
        }
        let (g, rows): (Table, Table) = self.read.call((state, &self.ids, view.entities.len()))?;
        PrivGlobal {
            charlie_elapsed: g.raw_get(1)?,
            charlie_target: g.raw_get(2)?,
            hp_frac: g.raw_get(3)?,
            hunger_frac: g.raw_get(4)?,
            sanity_frac: g.raw_get(5)?,
            rtt_ms: rpc.config().rtt_mean_ms,
            pending: rpc.pending_len(),
            remaining_frac,
            attack_cd: g.raw_get(6)?,
            impact: g.raw_get(7)?,
            pending_mobs: g.raw_get(8)?,
            hostile_hp_frac: g.raw_get(9)?,
            offscreen_count: g.raw_get(10)?,
            offscreen_nearest: g.raw_get(11)?,
            urgent_loot: g.raw_get(12)?,
            archetype,
        }
        .write(dst);
        for slot in 0..view.entities.len() {
            if let Some(row) = rows.raw_get::<Option<Table>>(slot + 1)? {
                PrivEntity {
                    hp: row.raw_get(1)?,
                    max_hp: row.raw_get(2)?,
                    attack_cd: row.raw_get(3)?,
                    windup: row.raw_get(4)?,
                    recovery: row.raw_get(5)?,
                    chase: row.raw_get(6)?,
                    leash_frac: row.raw_get(7)?,
                    burn: row.raw_get(8)?,
                    sleep: row.raw_get(9)?,
                    armor_dr: row.raw_get(10)?,
                    fuel: row.raw_get(11)?,
                    targets_player: row.raw_get(12)?,
                    panflute_immune: row.raw_get(13)?,
                    brain_state: row.raw_get(14)?,
                    eta: row.raw_get(15)?,
                    goal: row.raw_get(16)?,
                }
                .write(dst, slot);
            }
        }
        if !dst.iter().all(|x| x.is_finite()) {
            return Err(RlError::Sim("non-finite privileged observation".into()));
        }
        Ok(())
    }
}
