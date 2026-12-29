//! Strict client-observable anti-cheat projection (`ZeroCheatView`) + `combat_v2` (965D / 44v)
//! and `ag_v2` (196D / 18v) encoders and Lua frame builders.
//!
//! **Structural Anti-Cheat Guarantee (`AGENTS.md`, `ARCHITECTURE_SPEC.md` §5.9):**
//! - [`ClientEntitySnap`] intentionally omits `hp`, `max_hp`, `combat_cooldown`, `brain_state`,
//!   and internal `sg_state` fields: it is compile-time impossible for an actor or policy consuming
//!   [`ZeroCheatView`] to read hidden server mob health, timers, or unrevealed tiles.
//! - All nearby entities are filtered through `CanEntitySeeTarget` (light-gated visibility radius).
//! - All map tiles and witnessed POIs are strictly gated by `MapExplorer::is_tile_seeable`.

use crate::latency::combat_verb;
use dst_core::{Guid, Vec3};
use dst_world::{GroundCreep, LightWorld, MapExplorer, RoadManager, ShardKind, WorldMap};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

// Exact `dst-mcp` neural policy contracts (verified from `combat_lua_runtime.lua` & `ag_lua_runtime.lua`).
pub const COMBAT_V2_SCHEMA_VERSION: &str = "combat_v2";
pub const COMBAT_V2_SCHEMA_HASH: u64 = 0xa802_4601_7155_474f;
pub const COMBAT_V2_ENGINE_FP: u64 = 0xefc7_d59b_dea8_4cfa;
pub const COMBAT_V2_OBS_DIM: usize = 965;
pub const COMBAT_V2_MOVE_ACTIONS: usize = 17;
pub const COMBAT_V2_VERB_ACTIONS: usize = 44;
pub const COMBAT_V2_NUM_SPECIES: usize = 43;
pub const COMBAT_V2_ATTACK_SLOT_OFFSET: usize = 20;
pub const COMBAT_V2_LOOT_SLOT_OFFSET: usize = 36;

pub const AG_V2_SCHEMA_VERSION: &str = "ag_v2";
pub const AG_V2_SCHEMA_HASH: u64 = 0x1450_6574_103c_945d;
pub const AG_V2_ENGINE_FP: u64 = 0xc3d9_8e47_64b0_13f8;
pub const AG_V2_OBS_DIM: usize = 196;
pub const AG_V2_MOVE_ACTIONS: usize = 17;
pub const AG_V2_VERB_ACTIONS: usize = 18;

pub const DEFAULT_ENTITY_OBS_RANGE: f32 = 34.0;
pub const CLEARANCE_MAX_DIST: f32 = 12.0;

/// One client-visible item entry in Wilson's own replicated inventory.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ClientInvItem {
    pub guid: Option<u32>,
    pub prefab: String,
    pub count: u32,
    pub pct: f32,
}

/// Client-replicated inventory summary (`player.replica.inventory`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ClientInventorySnap {
    pub items: Vec<ClientInvItem>,
    pub free_slots: u32,
    pub hambat_cnt: u32,
    pub hambat_pct: f32,
    pub spear_cnt: u32,
    pub axe_cnt: u32,
    pub pickaxe_cnt: u32,
    pub hat_cnt: u32,
    pub armorwood_cnt: u32,
    pub has_lantern_carried: bool,
    pub lantern_pct: f32,
    pub torch_cnt: u32,
    pub glow_cnt: u32,
    pub bulb_cnt: u32,
    pub quick_heal_cnt: u32,
    pub meat_heal_cnt: u32,
    pub panflute_uses: u32,
    pub twigs_cnt: u32,
    pub grass_cnt: u32,
    pub skin_cnt: u32,
    pub log_cnt: u32,
    pub flint_cnt: u32,
    pub meat_cnt: u32,
}

/// Client-replicated recipe craftability flags (`player.replica.builder`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ClientCraftSnap {
    pub torch: bool,
    pub hat: bool,
    pub armorwood: bool,
    pub armorgrass: bool,
    pub hambat: bool,
    pub spear: bool,
    pub axe: bool,
    pub pickaxe: bool,
}

/// Strictly client-observable Wilson self snapshot (`player.replica.*`, `Transform`, `AnimState`, `LightWatcher`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClientPlayerSnap {
    pub guid: Guid,
    pub x: f32,
    pub z: f32,
    pub vx: f32,
    pub vz: f32,
    pub rot_deg: f32,
    pub hp: f32,
    pub hp_max: f32,
    pub hunger: f32,
    pub sanity: f32,
    pub sanity_max: f32,
    pub wet_pct: f32,
    pub moving: bool,
    pub busy: bool,
    pub attacking: bool,
    pub electrocuted: bool,
    pub frozen: bool,
    pub in_light: bool,
    pub light_val: f32,
    pub vis_radius: f32,
    pub fire_dmg: bool,
    pub on_web: bool,
    pub on_road: bool,
    pub anim: String,
    pub anim_frame: i32,
    pub hands: Option<String>,
    pub hands_pct: f32,
    pub head: Option<String>,
    pub head_pct: f32,
    pub body: Option<String>,
    pub body_pct: f32,
    pub glow_rem: f32,
    pub has_torch_toss: bool,
    pub alive: bool,
    pub is_ghost: bool,
    pub inv: ClientInventorySnap,
    pub craft: ClientCraftSnap,
}

impl Default for ClientPlayerSnap {
    fn default() -> Self {
        Self {
            guid: Guid(1),
            x: 0.0,
            z: 0.0,
            vx: 0.0,
            vz: 0.0,
            rot_deg: 0.0,
            hp: 150.0,
            hp_max: 150.0,
            hunger: 150.0,
            sanity: 200.0,
            sanity_max: 200.0,
            wet_pct: 0.0,
            moving: false,
            busy: false,
            attacking: false,
            electrocuted: false,
            frozen: false,
            in_light: true,
            light_val: 1.0,
            vis_radius: 30.0,
            fire_dmg: false,
            on_web: false,
            on_road: false,
            anim: "idle_loop".to_string(),
            anim_frame: 0,
            hands: None,
            hands_pct: 1.0,
            head: None,
            head_pct: 0.0,
            body: None,
            body_pct: 0.0,
            glow_rem: 0.0,
            has_torch_toss: false,
            alive: true,
            is_ghost: false,
            inv: ClientInventorySnap {
                free_slots: 15,
                ..Default::default()
            },
            craft: ClientCraftSnap::default(),
        }
    }
}

/// Strictly client-observable nearby entity snapshot.
///
/// **ANTI-CHEAT INVARIANT:** Contains ONLY client-replicated transform, animation clip/frame,
/// public tags, physics radius, and light radius. NEVER holds mob HP, combat cooldowns, or SG internals!
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClientEntitySnap {
    pub guid: Guid,
    pub prefab: String,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub vx: f32,
    pub vz: f32,
    pub rot_rad: f32,
    pub phys_radius: f32,
    pub anim: String,
    pub anim_frame: i32,
    pub tags: Vec<String>,
    pub light_radius: f32,
    pub is_hostile: bool,
    pub is_targeting_player: bool,
    pub is_attacking: bool,
    pub is_burning: bool,
    pub is_sleeping: bool,
    pub is_dead: bool,
    pub can_see: bool,
    pub can_attack: bool,
}

/// Strictly client-observable hazard/light/web snapshot (`combat_host.lua::raw_hazards`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClientHazardSnap {
    pub guid: Guid,
    pub prefab: String,
    pub x: f32,
    pub z: f32,
    pub vx: f32,
    pub vz: f32,
    pub radius: f32,
    pub is_damaging: bool,
    pub is_light_source: bool,
    pub is_active_or_landed: bool,
    pub is_interactable: bool,
    pub is_destructible: bool,
    pub can_see: bool,
}

/// Strictly client-observable dropped item / loot snapshot.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClientLootSnap {
    pub guid: Guid,
    pub prefab: String,
    pub x: f32,
    pub z: f32,
    pub stack_size: u32,
    pub can_see: bool,
}

/// Client-observable revealed minimap tile (`MapExplorer::is_tile_seeable == true` ONLY).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClientRevealedTile {
    pub tx: u16,
    pub ty: u16,
    pub tile: u16,
    pub passable: bool,
    pub road: bool,
}

/// Client-observable witnessed POI strictly inside a revealed minimap tile.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClientWitnessedPoi {
    pub tx: u16,
    pub ty: u16,
    pub prefab: String,
}

/// Replicated world clock/shard state (`TheWorld.state`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClientWorldEnv {
    pub shard: String,
    pub is_caves: bool,
    pub phase: String,
    pub nightmare_phase: String,
    pub is_fullmoon: bool,
    pub day: f32,
    pub sim_t: f32,
    pub tick: u64,
}

impl Default for ClientWorldEnv {
    fn default() -> Self {
        Self {
            shard: "surface".to_string(),
            is_caves: false,
            phase: "day".to_string(),
            nightmare_phase: "calm".to_string(),
            is_fullmoon: false,
            day: 1.0,
            sim_t: 0.0,
            tick: 0,
        }
    }
}

/// Solid obstacle capsule `(x, z, inflated_radius)` used strictly for local 16-ray/8-ray clearance.
#[derive(Clone, Copy, Debug)]
pub struct LocalObstacle {
    pub x: f32,
    pub z: f32,
    pub radius: f32,
}

/// Complete client-equivalent observation frame with zero hidden server state.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ZeroCheatView {
    pub world: ClientWorldEnv,
    pub player: ClientPlayerSnap,
    pub mobs: Vec<ClientEntitySnap>,
    pub hazards: Vec<ClientHazardSnap>,
    pub loot: Vec<ClientLootSnap>,
    pub pillars: Vec<ClientEntitySnap>,
    pub tentacles: Vec<ClientEntitySnap>,
    pub shadows: Vec<ClientEntitySnap>,
    pub clr16: [f32; 16],
    pub clr8: [f32; 8],
    pub revealed_tiles: Vec<ClientRevealedTile>,
    pub witnessed_pois: Vec<ClientWitnessedPoi>,
}

impl ZeroCheatView {
    /// Computes client-equivalent `CanEntitySeeTarget` visibility radius for a point `(tx, tz)`.
    ///
    /// Mirrors DST's `CanEntitySeePoint`: visible if ambient + light at target exceeds `0.0`,
    /// or within Wilson's own short darkness sight radius (`~2.0u`) or player's light radius.
    pub fn can_see_point(lights: &LightWorld, player_pos: Vec3, target_pos: Vec3) -> bool {
        if lights.get_light_at_point(target_pos) > 0.01 {
            return true;
        }
        let dx = target_pos.x - player_pos.x;
        let dz = target_pos.z - player_pos.z;
        dx * dx + dz * dz <= 4.0
    }

    /// Computes exact 16-ray clearance distances (`0..=12.0u`, stepped every `0.5u`) matching
    /// `combat_host.lua::compute_clr16` against `WorldMap::is_passable_at_point` + visible obstacles.
    pub fn compute_clr16(
        map: &WorldMap,
        px: f32,
        pz: f32,
        obstacles: &[LocalObstacle],
    ) -> [f32; 16] {
        let mut out = [CLEARANCE_MAX_DIST; 16];
        let step_ang = std::f32::consts::TAU / 16.0;
        for (i, slot) in out.iter_mut().enumerate() {
            let ang = (i as f32) * step_ang;
            let ux = ang.cos();
            let uz = ang.sin();
            let mut dist = CLEARANCE_MAX_DIST;
            for step in 1..=24 {
                let d = (step as f32) * 0.5;
                let sx = px + ux * d;
                let sz = pz + uz * d;
                if !map.is_passable_at_point(sx, 0.0, sz, false) {
                    dist = (d - 0.5).max(0.0);
                    break;
                }
                let mut blocked = false;
                for o in obstacles {
                    let dx = sx - o.x;
                    let dz = sz - o.z;
                    if dx * dx + dz * dz < o.radius * o.radius {
                        blocked = true;
                        break;
                    }
                }
                if blocked {
                    dist = (d - 0.5).max(0.0);
                    break;
                }
            }
            *slot = dist;
        }
        out
    }

    /// Derives 8-ray clearance (`0°, 45°, ..., 315°`) from `clr16`.
    pub fn clr8_from_clr16(clr16: &[f32; 16]) -> [f32; 8] {
        let mut out = [0.0f32; 8];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = clr16[i * 2];
        }
        out
    }

    /// Extracts strictly fog-gated revealed tiles and witnessed POIs from `MapExplorer`.
    ///
    /// Guarantees **zero fog leakage**: any tile with `is_tile_seeable == false` is omitted, and
    /// any POI standing on an unrevealed tile is silently dropped.
    pub fn collect_fog_gated_map_state(
        map: &WorldMap,
        roads: &RoadManager,
        explorer: &MapExplorer,
        all_world_pois: &[(Vec3, &str)],
    ) -> (Vec<ClientRevealedTile>, Vec<ClientWitnessedPoi>) {
        let mut revealed = Vec::with_capacity(explorer.get_seeable_tile_count() as usize);
        for ty in 0..map.height as i32 {
            for tx in 0..map.width as i32 {
                if !explorer.is_tile_seeable(tx, ty) {
                    continue;
                }
                let tile = map.get_tile(tx, ty);
                let c = map.tile_center(tx, ty);
                let passable = map.tile_groups.is_land_tile(tile);
                let road = roads.is_on_road(map, c.x, c.z);
                revealed.push(ClientRevealedTile {
                    tx: tx as u16,
                    ty: ty as u16,
                    tile,
                    passable,
                    road,
                });
            }
        }

        let mut witnessed = Vec::new();
        for &(pos, prefab) in all_world_pois {
            let (tx, ty) = map.point_to_tile_xy(pos.x, pos.z);
            if explorer.is_tile_seeable(tx, ty) {
                witnessed.push(ClientWitnessedPoi {
                    tx: tx as u16,
                    ty: ty as u16,
                    prefab: prefab.to_string(),
                });
            }
        }
        (revealed, witnessed)
    }

    /// Returns a strict actor-visible projection removing every invisible (`can_see == false`)
    /// mob, hazard, loot, pillar, shadow, and tentacle (`F-006`).
    pub fn visible_projection(&self) -> Self {
        let mut proj = self.clone();
        proj.mobs.retain(|m| m.can_see);
        proj.hazards.retain(|h| h.can_see);
        proj.loot.retain(|l| l.can_see);
        proj.pillars.retain(|pl| pl.can_see);
        proj.shadows.retain(|s| s.can_see);
        proj.tentacles.retain(|t| t.can_see);
        proj
    }

    /// Populates `on_web`, `on_road`, `light_val`, `in_light`, `clr16`, `clr8`, and filters
    /// `mobs`/`hazards`/`loot`/`pillars`/`shadows`/`tentacles` strictly through `CanEntitySeeTarget`
    /// and `DEFAULT_ENTITY_OBS_RANGE`, excluding every invisible entity (`F-006`).
    pub fn refresh_world_sensors(
        &mut self,
        shard: ShardKind,
        map: &WorldMap,
        roads: &RoadManager,
        creep: &GroundCreep,
        lights: &LightWorld,
        obstacles: &[LocalObstacle],
    ) {
        let ppos = Vec3::new(self.player.x, 0.0, self.player.z);
        self.world.is_caves = shard == ShardKind::Caves;
        self.world.shard = match shard {
            ShardKind::Caves => "caves".to_string(),
            ShardKind::Surface | ShardKind::Arena => "surface".to_string(),
        };
        self.player.on_web = creep.on_creep(map, ppos.x, ppos.z);
        self.player.on_road = roads.is_on_road(map, ppos.x, ppos.z);
        let lv = lights.get_light_at_point(ppos);
        self.player.light_val = lv;
        self.player.in_light = lv > 0.05;
        self.clr16 = Self::compute_clr16(map, ppos.x, ppos.z, obstacles);
        self.clr8 = Self::clr8_from_clr16(&self.clr16);

        let r2 = DEFAULT_ENTITY_OBS_RANGE * DEFAULT_ENTITY_OBS_RANGE;
        let filter_ent = |m: &mut ClientEntitySnap| -> bool {
            let tpos = Vec3::new(m.x, m.y, m.z);
            let d2 = (m.x - ppos.x).powi(2) + (m.z - ppos.z).powi(2);
            if d2 > r2 {
                return false;
            }
            m.can_see = Self::can_see_point(lights, ppos, tpos) || m.light_radius > 0.5;
            m.can_attack = m.can_see && !m.is_dead;
            m.can_see
        };
        self.mobs.retain_mut(filter_ent);
        self.pillars.retain_mut(filter_ent);
        self.shadows.retain_mut(filter_ent);
        self.tentacles.retain_mut(filter_ent);
        self.hazards.retain_mut(|h| {
            let d2 = (h.x - ppos.x).powi(2) + (h.z - ppos.z).powi(2);
            if d2 > r2 {
                return false;
            }
            let self_lit = h.is_light_source && h.radius > 0.5;
            h.can_see = Self::can_see_point(lights, ppos, Vec3::new(h.x, 0.0, h.z)) || self_lit;
            h.can_see
        });
        self.loot.retain_mut(|l| {
            let d2 = (l.x - ppos.x).powi(2) + (l.z - ppos.z).powi(2);
            if d2 > r2 {
                return false;
            }
            l.can_see = Self::can_see_point(lights, ppos, Vec3::new(l.x, 0.0, l.z));
            l.can_see
        });
    }

    /// Returns canonical `combat_v2` sorted visible mob GUIDs (up to 16 slots), matching
    /// `combat_lua_runtime.lua` priority: `(targeting || attacking, hostile, dist, guid)`.
    pub fn combat_v2_mob_slots(&self) -> Vec<Guid> {
        self.sorted_combat_v2_mobs()
            .into_iter()
            .map(|(m, _)| m.guid)
            .collect()
    }

    /// Returns canonical `combat_v2` sorted visible loot GUIDs (up to 8 slots), matching
    /// `combat_lua_runtime.lua` priority: `(kind_id, dist, guid)`.
    pub fn combat_v2_loot_slots(&self) -> Vec<Guid> {
        self.sorted_combat_v2_loot()
            .into_iter()
            .map(|(l, _, _)| l.guid)
            .collect()
    }

    fn sorted_combat_v2_mobs(&self) -> Vec<(&ClientEntitySnap, f32)> {
        let p = &self.player;
        let mut recs: Vec<(&ClientEntitySnap, f32)> = self
            .mobs
            .iter()
            .filter(|m| m.can_see && !m.is_dead)
            .filter_map(|m| {
                let d = (m.x - p.x).hypot(m.z - p.z);
                (d <= 32.0).then_some((m, d))
            })
            .collect();
        recs.sort_by(|(a, da), (b, db)| {
            let at = !(a.is_targeting_player || a.is_attacking);
            let bt = !(b.is_targeting_player || b.is_attacking);
            let ah = !a.is_hostile;
            let bh = !b.is_hostile;
            let rda = (da * 1e6).round() as i64;
            let rdb = (db * 1e6).round() as i64;
            at.cmp(&bt)
                .then_with(|| ah.cmp(&bh))
                .then_with(|| rda.cmp(&rdb))
                .then_with(|| a.guid.0.cmp(&b.guid.0))
        });
        recs.truncate(16);
        recs
    }

    fn sorted_combat_v2_loot(&self) -> Vec<(&ClientLootSnap, u8, f32)> {
        let p = &self.player;
        let mut recs: Vec<(&ClientLootSnap, u8, f32)> = self
            .loot
            .iter()
            .filter(|l| l.can_see && l.prefab != "lantern" && l.prefab != "torch")
            .filter_map(|l| {
                let d = (l.x - p.x).hypot(l.z - p.z);
                if d > 32.0 {
                    return None;
                }
                let kind = classify_combat_loot_kind(&l.prefab);
                Some((l, kind, d))
            })
            .collect();
        recs.sort_by(|(a, ka, da), (b, kb, db)| {
            let rda = (da * 1e6).round() as i64;
            let rdb = (db * 1e6).round() as i64;
            ka.cmp(kb)
                .then_with(|| rda.cmp(&rdb))
                .then_with(|| a.guid.0.cmp(&b.guid.0))
        });
        recs.truncate(8);
        recs
    }

    /// Serializes this strictly client-observable snapshot into the exact Lua `frame` table shape
    /// expected by unmodified `dst-mcp/mod/scripts/dst_mcp/combat_lua_runtime.lua::step_frame`.
    pub fn to_combat_frame_json(&self, rpcs: &[Value]) -> Value {
        let p = &self.player;
        let inv_items: Vec<Value> = p
            .inv
            .items
            .iter()
            .map(|it| {
                json!({
                    "prefab": it.prefab,
                    "count": it.count,
                    "pct": it.pct,
                })
            })
            .collect();

        // F-006: Exclude invisible (`can_see == false`) entities before serialization.
        let mobs: Vec<Value> = self
            .mobs
            .iter()
            .filter(|m| m.can_see)
            .map(|m| {
                json!({
                    "id": m.guid.0.to_string(),
                    "prefab": m.prefab,
                    "x": m.x,
                    "z": m.z,
                    "vx": m.vx,
                    "vz": m.vz,
                    "rot": m.rot_rad.to_degrees(),
                    "phys_r": m.phys_radius,
                    "anim": m.anim,
                    "frame": m.anim_frame,
                    "tags": m.tags,
                    "hostile": m.is_hostile,
                    "targeting": m.is_targeting_player,
                    "atk": m.is_attacking,
                    "burning": m.is_burning,
                    "sleeping": m.is_sleeping,
                    "dead": m.is_dead,
                    "can_see": m.can_see,
                    "can_attack": m.can_attack,
                })
            })
            .collect();

        let hazards: Vec<Value> = self
            .hazards
            .iter()
            .filter(|h| h.can_see)
            .map(|h| {
                json!({
                    "id": h.guid.0.to_string(),
                    "prefab": h.prefab,
                    "x": h.x,
                    "z": h.z,
                    "vx": h.vx,
                    "vz": h.vz,
                    "r": h.radius,
                    "is_damaging": h.is_damaging,
                    "is_light_source": h.is_light_source,
                    "is_active_or_landed": h.is_active_or_landed,
                    "is_interactable": h.is_interactable,
                    "is_destructible": h.is_destructible,
                    "can_see": h.can_see,
                })
            })
            .collect();

        let loot: Vec<Value> = self
            .loot
            .iter()
            .filter(|l| l.can_see)
            .map(|l| {
                json!({
                    "id": l.guid.0.to_string(),
                    "prefab": l.prefab,
                    "x": l.x,
                    "z": l.z,
                    "count": l.stack_size,
                    "can_see": l.can_see,
                })
            })
            .collect();

        let clr16_norm: [f32; 16] = std::array::from_fn(|i| (self.clr16[i] / 20.0).clamp(0.0, 1.0));

        let world_val = json!({
            "shard": self.world.shard,
            "is_caves": self.world.is_caves,
            "phase": self.world.phase,
            "nightmare_phase": self.world.nightmare_phase,
            "full_moon": self.world.is_fullmoon,
            "needs_light": self.world.is_caves || (self.world.phase == "night" && !self.world.is_fullmoon),
        });
        let inv_val = json!({
            "items": inv_items,
            "free_slots": p.inv.free_slots,
            "hambat_cnt": p.inv.hambat_cnt,
            "hambat_pct": p.inv.hambat_pct,
            "spear_cnt": p.inv.spear_cnt,
            "axe_cnt": p.inv.axe_cnt,
            "pickaxe_cnt": p.inv.pickaxe_cnt,
            "hat_cnt": p.inv.hat_cnt,
            "armorwood_cnt": p.inv.armorwood_cnt,
            "has_lantern_carried": p.inv.has_lantern_carried,
            "lantern_pct": p.inv.lantern_pct,
            "torch_cnt": p.inv.torch_cnt,
            "glow_cnt": p.inv.glow_cnt,
            "bulb_cnt": p.inv.bulb_cnt,
            "quick_heal_cnt": p.inv.quick_heal_cnt,
            "slow_heal_cnt": p.inv.meat_heal_cnt,
            "panflute_uses": p.inv.panflute_uses,
            "torch_skill": p.has_torch_toss,
        });
        let craft_val = json!({
            "can_craft_torch": p.craft.torch,
            "can_craft_hat": p.craft.hat,
            "can_craft_armorwood": p.craft.armorwood,
            "can_craft_armorgrass": p.craft.armorgrass,
            "can_craft_hambat": p.craft.hambat,
            "can_craft_spear": p.craft.spear,
            "can_craft_axe": p.craft.axe,
            "can_craft_pickaxe": p.craft.pickaxe,
        });
        let p_val = json!({
            "x": p.x,
            "z": p.z,
            "vx": p.vx,
            "vz": p.vz,
            "rot": p.rot_deg,
            "hp": p.hp,
            "hp_max": p.hp_max,
            "hun": p.hunger,
            "san": p.sanity,
            "wetness_pct": p.wet_pct,
            "mv": p.moving,
            "busy": p.busy,
            "atk": p.attacking,
            "electrocuted": p.electrocuted,
            "frozen": p.frozen,
            "lit": p.in_light,
            "lval": p.light_val,
            "vis_r": p.vis_radius,
            "fire_dmg": p.fire_dmg,
            "on_web": p.on_web,
            "on_road": p.on_road,
            "anim": p.anim,
            "frame": p.anim_frame,
            "hands": p.hands,
            "hands_pct": p.hands_pct,
            "head": p.head,
            "head_pct": p.head_pct,
            "body": p.body,
            "body_pct": p.body_pct,
            "glow_rem": p.glow_rem,
            "has_torch_toss": p.has_torch_toss,
            "clr16": clr16_norm,
            "inv": inv_val,
            "craft": craft_val,
        });

        json!({
            "sim_t": self.world.sim_t,
            "tick": self.world.tick,
            "lc": if p.alive && !p.is_ghost { "in_game" } else { "ghost" },
            "day": self.world.day,
            "world": world_val,
            "p": p_val,
            "mobs": mobs,
            "hazards": hazards,
            "loot": loot,
            "rpcs": rpcs,
        })
    }

    /// Serializes this strictly client-observable snapshot into the exact Lua `frame` table shape
    /// expected by unmodified `dst-mcp/mod/scripts/dst_mcp/ag_lua_runtime.lua::step_frame`.
    pub fn to_ag_frame_json(&self, session_id: &str, rpcs: &[Value]) -> Value {
        let p = &self.player;
        // F-006: Exclude invisible (`can_see == false`) entities before serialization.
        let ag_val = self
            .mobs
            .iter()
            .find(|m| m.prefab == "minotaur" && m.can_see)
            .map(|m| {
                json!({
                    "id": m.guid.0.to_string(),
                    "x": m.x,
                    "z": m.z,
                    "rot": m.rot_rad.to_degrees(),
                    "anim": m.anim,
                    "frame": m.anim_frame,
                    "atk": m.is_attacking,
                    "burning": m.is_burning,
                    "dead": m.is_dead,
                    "can_see": m.can_see,
                    "p2": m.tags.iter().any(|t| t == "phase2" || t == "p2"),
                })
            })
            .unwrap_or(Value::Null);

        let pillars: Vec<Value> = self
            .pillars
            .iter()
            .filter(|pl| pl.can_see)
            .map(|pl| {
                json!({
                    "id": pl.guid.0.to_string(),
                    "prefab": pl.prefab,
                    "x": pl.x,
                    "y": pl.y,
                    "z": pl.z,
                    "anim": pl.anim,
                })
            })
            .collect();

        let shadows: Vec<Value> = self
            .shadows
            .iter()
            .filter(|s| s.can_see)
            .map(|s| {
                json!({
                    "id": s.guid.0.to_string(),
                    "prefab": s.prefab,
                    "x": s.x,
                    "z": s.z,
                    "rot": s.rot_rad.to_degrees(),
                    "anim": s.anim,
                    "frame": s.anim_frame,
                    "atk": s.is_attacking,
                    "can_see": s.can_see,
                    "can_hit": s.can_attack,
                })
            })
            .collect();

        let tentacles: Vec<Value> = self
            .tentacles
            .iter()
            .filter(|t| t.can_see)
            .map(|t| {
                json!({
                    "id": t.guid.0.to_string(),
                    "prefab": t.prefab,
                    "x": t.x,
                    "z": t.z,
                    "anim": t.anim,
                    "frame": t.anim_frame,
                    "atk": t.is_attacking,
                })
            })
            .collect();

        let lights: Vec<Value> = self
            .hazards
            .iter()
            .filter(|h| {
                h.can_see
                    && (h.is_light_source
                        || h.prefab == "lantern"
                        || h.prefab == "torch"
                        || h.prefab.starts_with("flower_cave"))
            })
            .map(|h| {
                json!({
                    "id": h.guid.0.to_string(),
                    "prefab": h.prefab,
                    "x": h.x,
                    "z": h.z,
                    "r": h.radius,
                    "vis": h.can_see,
                    "landed": h.is_active_or_landed,
                })
            })
            .collect();

        let loot: Vec<Value> = self
            .loot
            .iter()
            .filter(|l| l.can_see)
            .map(|l| {
                json!({
                    "id": l.guid.0.to_string(),
                    "prefab": l.prefab,
                    "x": l.x,
                    "z": l.z,
                })
            })
            .collect();

        let clr8_norm: [f32; 8] = std::array::from_fn(|i| (self.clr8[i] / 20.0).clamp(0.0, 1.0));
        let is_holding_melee = p.hands.as_deref().is_some_and(is_ag_melee_prefab);
        let has_melee = is_holding_melee
            || p.inv.hambat_cnt > 0
            || p.inv.spear_cnt > 0
            || p.inv.axe_cnt > 0;
        let melee_pct = if is_holding_melee {
            p.hands_pct
        } else if p.inv.hambat_cnt > 0 {
            p.inv.hambat_pct
        } else {
            1.0
        };

        let p_val = json!({
            "x": p.x,
            "z": p.z,
            "hp": p.hp,
            "hun": p.hunger,
            "san": p.sanity,
            "mv": p.moving,
            "busy": p.busy,
            "atk": p.attacking,
            "lit": p.in_light,
            "lval": p.light_val,
            "vis_r": p.vis_radius,
            "glow_rem": p.glow_rem,
            "anim": p.anim,
            "frame": p.anim_frame,
            "hands": p.hands,
            "hands_pct": p.hands_pct,
            "has_melee": has_melee,
            "melee_pct": melee_pct,
            "hambat_pct": p.inv.hambat_pct,
            "has_lantern": p.inv.has_lantern_carried,
            "lantern_pct": p.inv.lantern_pct,
            "head": p.head,
            "head_pct": p.head_pct,
            "body": p.body,
            "body_pct": p.body_pct,
            "hats": p.inv.hat_cnt + u32::from(p.head.as_deref() == Some("footballhat")),
            "torch_cnt": p.inv.torch_cnt,
            "glow_cnt": p.inv.glow_cnt,
            "blue_cnt": p.inv.quick_heal_cnt,
            "bulb_cnt": p.inv.bulb_cnt,
            "grass_cnt": p.inv.grass_cnt,
            "twigs_cnt": p.inv.twigs_cnt,
            "skin_cnt": p.inv.skin_cnt,
            "clr8": clr8_norm,
        });

        json!({
            "session": session_id,
            "sim_t": self.world.sim_t,
            "day": self.world.day,
            "lc": if p.alive && !p.is_ghost { "in_game" } else { "ghost" },
            "p": p_val,
            "ag": ag_val,
            "pillars": pillars,
            "shadows": shadows,
            "tentacles": tentacles,
            "lights": lights,
            "loot": loot,
            "rpcs": rpcs,
        })
    }

    /// Canonical zero-Lua `combat_v2` (965-float + 17 move + 44 verb mask) encoder matching
    /// sibling `dst-mcp/mod/scripts/dst_mcp/combat_lua_runtime.lua` (`0xa80246017155474f`) 1:1
    /// (`F-006`, `F-011`, `F-013`).
    ///
    /// Exact block layout:
    /// - `0..69`: `self_state[69]`
    /// - `69..85`: `goal_cond[16]`
    /// - `85..613`: `mob_tokens[16, 33]` (stride 33; visible non-dead mobs only, ZERO mob HP)
    /// - `613..805`: `hazard_tokens[12, 16]` (stride 16; visible hazards only)
    /// - `805..901`: `loot_tokens[8, 12]` (stride 12; visible loot only)
    /// - `901..965`: `rays_16[16, 4]` (stride 4)
    pub fn encode_combat_v2(
        &self,
        out_obs: &mut [f32; COMBAT_V2_OBS_DIM],
        out_move_mask: &mut [u8; COMBAT_V2_MOVE_ACTIONS],
        out_verb_mask: &mut [u8; COMBAT_V2_VERB_ACTIONS],
    ) {
        out_obs.fill(0.0);
        out_move_mask.fill(0);
        out_verb_mask.fill(0);

        let p = &self.player;
        let alive = p.alive && !p.is_ghost;
        if !alive {
            return;
        }
        out_move_mask.fill(1);
        out_verb_mask[combat_verb::NONE as usize] = 1;

        let hands = p.hands.as_deref().unwrap_or("");
        let head = p.head.as_deref().unwrap_or("");
        let body = p.body.as_deref().unwrap_or("");

        let (eq_dmg, eq_upct, eq_hits, w_spd, eq_ign, eq_san_d, w_role, eq_range) =
            combat_weapon_stats(hands, p.hands_pct);
        let head_abs = if p.head_pct > 0.0 {
            combat_head_armor_absorb(head)
        } else {
            0.0
        };
        let (body_abs_raw, body_spd) = combat_body_armor_stats(body);
        let body_abs = if p.body_pct > 0.0 { body_abs_raw } else { 0.0 };
        let head_dur_pct = if head_abs > 0.0 {
            p.head_pct.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let body_dur_pct = if body_abs > 0.0 {
            p.body_pct.clamp(0.0, 1.0)
        } else {
            0.0
        };

        let slurper_on_head = head == "slurper";
        let wearing_backpack = matches!(
            body,
            "backpack" | "piggyback" | "krampus_sack" | "icepack" | "seedpouch" | "spicepack"
        );
        let head_insulated = head == "eyebrellahat";
        let body_insulated = body == "raincoat";
        let is_insulated = head_insulated || body_insulated;
        let wearing_yellowamulet = body == "yellowamulet";

        // Stowed weapons, speed items, and spare armor from client inventory snapshot.
        let mut best_inv_dmg = 0.0f32;
        let mut best_inv_hits = 0u32;
        let mut backup_melee_cnt = 0u32;
        let mut inv_best_speed_mult = 1.0f32;
        let mut spare_head_cnt = 0u32;
        let mut best_spare_head_abs = 0.0f32;
        let mut best_spare_head_pct = 0.0f32;
        let mut spare_body_cnt = 0u32;
        let mut best_spare_body_abs = 0.0f32;
        let mut best_spare_body_pct = 0.0f32;

        for it in &p.inv.items {
            let cnt = it.count.max(1);
            let (idmg, _, ihits, ispd, _, _, irole, _) = combat_weapon_stats(&it.prefab, it.pct);
            if irole == 1 && ihits > 0 {
                backup_melee_cnt = backup_melee_cnt.saturating_add(cnt);
                if idmg > best_inv_dmg {
                    best_inv_dmg = idmg;
                    best_inv_hits = ihits;
                } else if (idmg - best_inv_dmg).abs() < 0.1 && ihits > best_inv_hits {
                    best_inv_hits = ihits;
                }
            }
            if ispd > 1.01 && ihits > 0 && ispd > inv_best_speed_mult {
                inv_best_speed_mult = ispd;
            }
            let ha = combat_head_armor_absorb(&it.prefab);
            if ha > 0.0 && it.pct > 0.0 {
                spare_head_cnt = spare_head_cnt.saturating_add(cnt);
                if ha * 100.0 + it.pct > best_spare_head_abs * 100.0 + best_spare_head_pct {
                    best_spare_head_abs = ha;
                    best_spare_head_pct = it.pct.clamp(0.0, 1.0);
                }
            }
            let (ba, _) = combat_body_armor_stats(&it.prefab);
            if ba > 0.0 && it.pct > 0.0 {
                spare_body_cnt = spare_body_cnt.saturating_add(cnt);
                if ba * 100.0 + it.pct > best_spare_body_abs * 100.0 + best_spare_body_pct {
                    best_spare_body_abs = ba;
                    best_spare_body_pct = it.pct.clamp(0.0, 1.0);
                }
            }
        }
        if backup_melee_cnt == 0 {
            if p.inv.hambat_cnt > 0 && hands != "hambat" {
                let (hdmg, _, _, _, _, _, _, _) =
                    combat_weapon_stats("hambat", p.inv.hambat_pct.max(0.01));
                best_inv_dmg = best_inv_dmg.max(hdmg);
                best_inv_hits = 999;
                backup_melee_cnt += p.inv.hambat_cnt;
            }
            if p.inv.spear_cnt > 0 && hands != "spear" {
                if 34.0 > best_inv_dmg {
                    best_inv_dmg = 34.0;
                    best_inv_hits = 150;
                }
                backup_melee_cnt += p.inv.spear_cnt;
            }
            if p.inv.axe_cnt > 0 && hands != "axe" {
                if 27.2 > best_inv_dmg {
                    best_inv_dmg = 27.2;
                    best_inv_hits = 100;
                }
                backup_melee_cnt += p.inv.axe_cnt;
            }
            if p.inv.pickaxe_cnt > 0 && hands != "pickaxe" {
                if 27.2 > best_inv_dmg {
                    best_inv_dmg = 27.2;
                    best_inv_hits = 33;
                }
                backup_melee_cnt += p.inv.pickaxe_cnt;
            }
        }
        if spare_head_cnt == 0 && p.inv.hat_cnt > 0 {
            spare_head_cnt = p.inv.hat_cnt;
            best_spare_head_abs = 0.80;
            best_spare_head_pct = 1.0;
        }
        if spare_body_cnt == 0 && p.inv.armorwood_cnt > 0 {
            spare_body_cnt = p.inv.armorwood_cnt;
            best_spare_body_abs = 0.80;
            best_spare_body_pct = 1.0;
        }

        let has_speed_item = inv_best_speed_mult > 1.01 || w_spd > 1.01;
        let speed_item_bonus = (inv_best_speed_mult.max(w_spd) - 1.0).max(0.0);
        let eff_body_spd = if wearing_yellowamulet {
            1.20
        } else if wearing_backpack || body_insulated {
            1.0
        } else {
            body_spd
        };
        let mut move_speed_mult = w_spd * eff_body_spd;
        if p.on_web {
            move_speed_mult *= 0.60;
        } else if p.on_road {
            move_speed_mult *= 1.30;
        }

        let needs_light =
            self.world.is_caves || (self.world.phase == "night" && !self.world.is_fullmoon);
        let p_crafting = p.anim == "build_pre" || p.anim == "build_loop";
        let p_busy = p.busy || p_crafting;
        let p_flinching =
            p.anim == "hit" || p.anim == "hit_darkness" || p.electrocuted || p.frozen;
        let p_rot_rad = -p.rot_deg.to_radians();
        let can_craft_weapon =
            p.craft.hambat || p.craft.spear || p.craft.axe || p.craft.pickaxe;
        let best_craft_weapon_dmg = if p.craft.hambat {
            59.5
        } else if p.craft.spear {
            34.0
        } else if p.craft.axe || p.craft.pickaxe {
            27.2
        } else {
            0.0
        };
        let (quick_heal_cnt, slow_heal_cnt, carrying_meat) = if !p.inv.items.is_empty() {
            let mut qh = 0u32;
            let mut sh = 0u32;
            let mut meat = false;
            for it in &p.inv.items {
                let c = it.count.max(1);
                if matches!(
                    it.prefab.as_str(),
                    "trailmix" | "butterflymuffin" | "blue_cap" | "butterflywings"
                ) {
                    qh += c;
                } else if matches!(
                    it.prefab.as_str(),
                    "perogies" | "meat_dried" | "smallmeat_dried"
                ) {
                    sh += c;
                }
                if is_meat_aggro_prefab(&it.prefab) {
                    meat = true;
                }
            }
            (qh, sh, meat)
        } else {
            (
                p.inv.quick_heal_cnt,
                p.inv.meat_heal_cnt,
                p.inv.meat_cnt > 0 || p.inv.meat_heal_cnt > 0,
            )
        };

        // Block 1: self_state[69] (0..69)
        out_obs[0] = (p.hp / 150.0).clamp(0.0, 1.0);
        out_obs[1] = (p.hunger / 150.0).clamp(0.0, 1.0);
        out_obs[2] = (p.sanity / 200.0).clamp(0.0, 1.0);
        out_obs[3] = (p.vx / 8.0).clamp(-1.0, 1.0);
        out_obs[4] = (p.vz / 8.0).clamp(-1.0, 1.0);
        out_obs[5] = p_rot_rad.cos();
        out_obs[6] = p_rot_rad.sin();
        out_obs[7] = move_speed_mult.clamp(0.0, 2.0);
        out_obs[8] = f32::from(p.moving);
        out_obs[9] = f32::from(p_busy);
        out_obs[10] = f32::from(p.attacking);
        out_obs[11] = 0.0; // swing_elapsed (stateless)
        out_obs[12] = f32::from(p_flinching);
        out_obs[13] = f32::from(p_crafting);
        out_obs[14] = f32::from(p.on_road);
        out_obs[15] = f32::from(p.on_web);
        out_obs[16] = f32::from(p.in_light);
        out_obs[17] = p.light_val.clamp(0.0, 1.0);
        out_obs[18] = (p.glow_rem / 60.0).clamp(0.0, 4.0);
        out_obs[19] = f32::from(needs_light);
        out_obs[20] = 0.0; // dark_elapsed (stateless)
        out_obs[21] = f32::from(p.fire_dmg);
        out_obs[22] = p.wet_pct.clamp(0.0, 1.0);
        out_obs[23] = f32::from(p.electrocuted || p.frozen);
        out_obs[24] = f32::from(carrying_meat);
        out_obs[25] = f32::from(p.frozen);
        out_obs[26 + (w_role.min(3) as usize)] = 1.0;
        out_obs[30] = (eq_dmg / 60.0).clamp(0.0, 2.0);
        out_obs[31] = eq_upct.clamp(0.0, 1.0);
        out_obs[32] = (eq_hits.min(50) as f32 / 50.0).clamp(0.0, 1.0);
        out_obs[33] = ((eq_range - 2.0) / 2.0).clamp(-1.0, 2.0);
        out_obs[34] = f32::from(eq_ign);
        out_obs[35] = (eq_san_d / 60.0).clamp(0.0, 2.0);
        out_obs[36] = (best_inv_dmg / 60.0).clamp(0.0, 2.0);
        out_obs[37] = (best_inv_hits.min(50) as f32 / 50.0).clamp(0.0, 1.0);
        out_obs[38] = ((best_inv_dmg - eq_dmg) / 60.0).clamp(-1.0, 1.0);
        out_obs[39] = (backup_melee_cnt as f32 / 4.0).clamp(0.0, 2.0);
        out_obs[40] = f32::from(has_speed_item);
        out_obs[41] = speed_item_bonus.clamp(0.0, 1.0);
        out_obs[42] = head_abs.clamp(0.0, 1.0);
        out_obs[43] = head_dur_pct;
        out_obs[44] = body_abs.clamp(0.0, 1.0);
        out_obs[45] = body_dur_pct;
        out_obs[46] = (if head_dur_pct > 0.0 { head_abs } else { 0.0 })
            .max(if body_dur_pct > 0.0 { body_abs } else { 0.0 });
        out_obs[47] = (spare_head_cnt as f32 / 4.0).clamp(0.0, 2.0);
        out_obs[48] = best_spare_head_abs.clamp(0.0, 1.0);
        out_obs[49] = (spare_body_cnt as f32 / 4.0).clamp(0.0, 2.0);
        out_obs[50] = best_spare_body_abs.clamp(0.0, 1.0);
        out_obs[51] = f32::from(slurper_on_head);
        out_obs[52] = f32::from(wearing_backpack);
        out_obs[53] = f32::from(p.inv.has_lantern_carried || hands == "lantern");
        out_obs[54] = p.inv.lantern_pct.clamp(0.0, 1.0);
        out_obs[55] = (p.inv.torch_cnt as f32 / 4.0).clamp(0.0, 2.0);
        out_obs[56] = f32::from(p.has_torch_toss);
        out_obs[57] = (p.inv.panflute_uses as f32 / 10.0).clamp(0.0, 1.0);
        out_obs[58] = (quick_heal_cnt as f32 / 10.0).clamp(0.0, 2.0);
        out_obs[59] = (slow_heal_cnt as f32 / 10.0).clamp(0.0, 2.0);
        out_obs[60] = (p.inv.glow_cnt as f32 / 4.0).clamp(0.0, 2.0);
        out_obs[61] = (p.inv.bulb_cnt as f32 / 20.0).clamp(0.0, 2.0);
        out_obs[62] = f32::from(p.craft.torch);
        out_obs[63] = f32::from(p.craft.hat);
        out_obs[64] = f32::from(p.craft.armorwood || p.craft.armorgrass);
        out_obs[65] = f32::from(can_craft_weapon);
        out_obs[66] = (p.inv.free_slots as f32 / 15.0).clamp(0.0, 1.0);
        out_obs[67] = (best_craft_weapon_dmg / 60.0f32).clamp(0.0, 2.0);
        out_obs[68] = f32::from(is_insulated);

        // Block 3: mob_tokens[16, 33] (85..613) — visible non-dead mobs only, ZERO mob HP!
        let sorted_mobs = self.sorted_combat_v2_mobs();
        let mut any_panflute_target = false;
        for (slot, &(m, dist)) in sorted_mobs.iter().enumerate() {
            let b = 85 + slot * 33;
            let sp_id = combat_species_id(&m.prefab, &m.tags, p.sanity);
            let u_anim = combat_unified_anim(&m.anim, &m.tags);
            let m_rot = -m.rot_rad;
            let (fcos, fsin) = (m_rot.cos(), m_rot.sin());
            let fdot = if dist > 1e-4 {
                (((p.x - m.x) * fcos + (p.z - m.z) * fsin) / dist).clamp(-1.0, 1.0)
            } else {
                1.0
            };
            let in_melee = dist <= (eq_range + m.phys_radius + 0.1);
            let in_obs_atk = m.is_attacking || u_anim == 2 || u_anim == 3;
            if !m.is_sleeping && dist <= 15.0 && !is_panflute_immune(sp_id) {
                any_panflute_target = true;
            }

            out_obs[b] = 1.0;
            out_obs[b + 1] = sp_id as f32;
            out_obs[b + 2] = (m.x - p.x) / 25.0;
            out_obs[b + 3] = (m.z - p.z) / 25.0;
            out_obs[b + 4] = dist / 25.0;
            out_obs[b + 5] = (m.vx / 18.0).clamp(-1.0, 1.0);
            out_obs[b + 6] = (m.vz / 18.0).clamp(-1.0, 1.0);
            out_obs[b + 7] = fcos;
            out_obs[b + 8] = fsin;
            out_obs[b + 9] = fdot;
            out_obs[b + 10] = m.phys_radius / 2.5;
            out_obs[b + 11] = 0.0; // is_goal_target
            out_obs[b + 12] = f32::from(m.is_targeting_player);
            out_obs[b + 13] = f32::from(m.is_hostile);
            out_obs[b + 14] = f32::from(m.can_attack);
            out_obs[b + 15] = 1.0; // can_see (pre-filtered!)
            out_obs[b + 16 + (u_anim.min(9) as usize)] = 1.0;
            out_obs[b + 26] = 0.0; // state_elapsed (stateless)
            out_obs[b + 27] = f32::from(m.is_attacking);
            out_obs[b + 28] = f32::from(m.is_burning);
            out_obs[b + 29] = f32::from(m.is_sleeping);
            out_obs[b + 30] = f32::from(matches!(sp_id, 8 | 20 | 27 | 29 | 31 | 41));
            out_obs[b + 31] = f32::from(in_melee);
            out_obs[b + 32] = if in_obs_atk { 0.0 } else { 2.0 };
            if !p_busy && m.can_attack {
                out_verb_mask[COMBAT_V2_ATTACK_SLOT_OFFSET + slot] = 1;
            }
        }

        // Block 4: hazard_tokens[12, 16] (613..805) — visible hazards only!
        let mut haz_recs: Vec<(&ClientHazardSnap, u8, u8, f32)> = self
            .hazards
            .iter()
            .filter(|h| h.can_see)
            .filter_map(|h| {
                let d = (h.x - p.x).hypot(h.z - p.z);
                if d > 32.0 {
                    return None;
                }
                let (kid, tier) = classify_combat_hazard(&h.prefab, h.is_damaging, h.is_light_source);
                Some((h, kid, tier, d))
            })
            .collect();
        haz_recs.sort_by(|(a, _, ta, da), (b, _, tb, db)| {
            let rda = (da * 1e6).round() as i64;
            let rdb = (db * 1e6).round() as i64;
            ta.cmp(tb)
                .then_with(|| rda.cmp(&rdb))
                .then_with(|| a.guid.0.cmp(&b.guid.0))
        });
        haz_recs.truncate(12);

        let mut has_ground_lantern_any = false;
        let mut near_vis_lantern = false;
        let mut near_lit_gl_needs_fuel = false;
        let mut near_vis_torch = false;

        for (slot, &(h, kid, _, dist)) in haz_recs.iter().enumerate() {
            if kid == 10 {
                has_ground_lantern_any = true;
                if dist <= 3.5 {
                    near_vis_lantern = true;
                    let gl_pct = ((h.radius - 3.0) / 2.0).clamp(0.0, 1.0);
                    if h.is_active_or_landed && h.radius > 0.2 && (0.015..0.995).contains(&gl_pct) {
                        near_lit_gl_needs_fuel = true;
                    }
                }
            } else if kid == 11 && h.is_active_or_landed && dist <= 3.5 {
                near_vis_torch = true;
            }
            let b = 613 + slot * 16;
            let is_inter = dist <= 3.5 && (kid == 10 || (kid == 11 && h.is_active_or_landed));
            out_obs[b] = 1.0;
            out_obs[b + 1] = kid as f32;
            out_obs[b + 2] = (h.x - p.x) / 25.0;
            out_obs[b + 3] = (h.z - p.z) / 25.0;
            out_obs[b + 4] = dist / 25.0;
            out_obs[b + 5] = (h.vx / 30.0).clamp(-1.0, 1.0);
            out_obs[b + 6] = (h.vz / 30.0).clamp(-1.0, 1.0);
            out_obs[b + 7] = (h.radius / 10.0).clamp(0.0, 2.0);
            out_obs[b + 8] = f32::from(h.is_damaging);
            out_obs[b + 9] = f32::from(h.is_light_source);
            out_obs[b + 10] = f32::from(is_inter);
            out_obs[b + 11] = f32::from(h.is_active_or_landed);
            out_obs[b + 12] = 0.0; // age_secs (stateless)
            out_obs[b + 13] = 1.0; // can_see (pre-filtered!)
            out_obs[b + 14] = f32::from(h.is_destructible);
            out_obs[b + 15] = 0.0;
        }

        // Block 5: loot_tokens[8, 12] (805..901) — visible loot only!
        let sorted_loot = self.sorted_combat_v2_loot();
        let can_inst = !p_busy;
        let can_item = !p_busy && !p.attacking;
        let mut wanted_loot_rem = 0u32;
        for (slot, &(l, kind, dist)) in sorted_loot.iter().enumerate() {
            let is_urgent = kind == 1;
            let is_wanted = kind <= 2;
            if is_urgent || is_wanted {
                wanted_loot_rem += 1;
            }
            let can_pickup_now = dist <= 8.0 && p.inv.free_slots > 0;
            let b = 805 + slot * 12;
            out_obs[b] = 1.0;
            out_obs[b + 1] = kind as f32;
            out_obs[b + 2] = (l.x - p.x) / 25.0;
            out_obs[b + 3] = (l.z - p.z) / 25.0;
            out_obs[b + 4] = dist / 25.0;
            out_obs[b + 5] = f32::from(is_urgent);
            out_obs[b + 6] = f32::from(is_wanted);
            out_obs[b + 7] = f32::from(can_pickup_now);
            out_obs[b + 8] = 0.0;
            out_obs[b + 9] = 0.0;
            out_obs[b + 10] = 0.0;
            out_obs[b + 11] = 0.0;
            if can_item && can_pickup_now && kind == 0 {
                out_verb_mask[COMBAT_V2_LOOT_SLOT_OFFSET + slot] = 1;
            }
        }

        // Block 2: goal_cond[16] (69..85)
        out_obs[69] = 1.0; // mode_id = 0 (engage_target)
        out_obs[77] = 1.0; // allow_panflute
        out_obs[78] = 1.0; // allow_craft
        out_obs[79] = 1.0; // preserve_backpack
        out_obs[80] = 1.0; // heal_allowed
        out_obs[81] = 1.0; // time_budget_rem
        out_obs[84] = (wanted_loot_rem.min(8) as f32 / 8.0).clamp(0.0, 1.0);

        // Block 6: rays_16[16, 4] (901..965)
        for (i, &c16) in self.clr16.iter().enumerate() {
            let b = 901 + i * 4;
            out_obs[b] = (c16 / 20.0).clamp(0.0, 1.0);
            out_obs[b + 1] = if p.on_web { 0.0 } else { 1.0 };
            out_obs[b + 2] = if !needs_light || p.in_light { 1.0 } else { 0.0 };
            out_obs[b + 3] = 0.0;
        }

        // Exact canonical utility verb legality mask (`combat_lua_runtime.lua` lines 2690..2756)
        let has_better_wpn = best_inv_dmg > 0.0
            && (w_role != 1
                || best_inv_dmg > eq_dmg + 0.5
                || (best_inv_dmg >= eq_dmg - 0.5
                    && eq_hits <= 5
                    && best_inv_hits > eq_hits + 5));
        if can_inst && has_better_wpn {
            out_verb_mask[combat_verb::EQUIP_BEST_WEAPON as usize] = 1;
        }
        if can_inst && inv_best_speed_mult > w_spd + 0.01 {
            out_verb_mask[combat_verb::EQUIP_SPEED_ITEM as usize] = 1;
        }
        if can_inst
            && !slurper_on_head
            && !(head_insulated && body_dur_pct > 0.0)
            && spare_head_cnt > 0
            && (head_dur_pct <= 0.0
                || best_spare_head_abs > head_abs + 0.01
                || (best_spare_head_abs >= head_abs - 0.01
                    && head_dur_pct < 0.25
                    && best_spare_head_pct > head_dur_pct + 0.15))
        {
            out_verb_mask[combat_verb::EQUIP_BEST_HEAD_ARMOR as usize] = 1;
        }
        if can_inst
            && spare_body_cnt > 0
            && (head_dur_pct <= 0.0 || !wearing_backpack)
            && !((wearing_yellowamulet || body_insulated) && head_dur_pct > 0.0)
            && (body_dur_pct <= 0.0
                || best_spare_body_abs > body_abs + 0.01
                || (best_spare_body_abs >= body_abs - 0.01
                    && body_dur_pct < 0.25
                    && best_spare_body_pct > body_dur_pct + 0.15))
        {
            out_verb_mask[combat_verb::EQUIP_BEST_BODY_ARMOR as usize] = 1;
        }
        if can_inst && slurper_on_head {
            out_verb_mask[combat_verb::DETACH_HEAD as usize] = 1;
        }
        let has_lantern = p.inv.has_lantern_carried || hands == "lantern";
        if can_inst && has_lantern && p.inv.lantern_pct > 0.0 && hands != "lantern" {
            out_verb_mask[combat_verb::EQUIP_LANTERN as usize] = 1;
        }
        if can_inst && p.inv.torch_cnt > 0 && hands != "torch" {
            out_verb_mask[combat_verb::EQUIP_TORCH as usize] = 1;
        }
        if can_inst && has_lantern && p.inv.lantern_pct > 0.0 && !has_ground_lantern_any {
            out_verb_mask[combat_verb::DROP_LANTERN as usize] = 1;
        }
        if can_inst && near_vis_lantern && p.inv.free_slots > 0 {
            out_verb_mask[combat_verb::PICKUP_LANTERN as usize] = 1;
        }
        if can_item && p.has_torch_toss && p.inv.torch_cnt > 0 {
            out_verb_mask[combat_verb::TOSS_TORCH as usize] = 1;
        }
        if can_item && near_vis_torch {
            out_verb_mask[combat_verb::PICKUP_TORCH as usize] = 1;
        }
        let carried_needs_fuel = has_lantern && p.inv.lantern_pct < 0.995;
        if can_item && p.inv.bulb_cnt > 0 && (carried_needs_fuel || near_lit_gl_needs_fuel) {
            out_verb_mask[combat_verb::REFUEL_LANTERN as usize] = 1;
        }
        if can_item && p.inv.glow_cnt > 0 {
            out_verb_mask[combat_verb::EAT_GLOWBERRY as usize] = 1;
        }
        if can_item && p.hp < 148.0 && quick_heal_cnt > 0 {
            out_verb_mask[combat_verb::EAT_HEAL_QUICK as usize] = 1;
        }
        if can_item && p.hp < 148.0 && slow_heal_cnt > 0 {
            out_verb_mask[combat_verb::EAT_HEAL_MEAT as usize] = 1;
        }
        if can_inst && p.inv.panflute_uses > 0 && any_panflute_target {
            out_verb_mask[combat_verb::PLAY_PANFLUTE as usize] = 1;
        }
        if can_item && p.craft.torch {
            out_verb_mask[combat_verb::CRAFT_TORCH as usize] = 1;
        }
        let can_body_craft = (p.craft.armorwood || p.craft.armorgrass)
            && (head_dur_pct <= 0.0 || !wearing_backpack)
            && !((wearing_yellowamulet || body_insulated) && head_dur_pct > 0.0);
        if can_item && (p.craft.hat || can_body_craft) {
            out_verb_mask[combat_verb::CRAFT_ARMOR as usize] = 1;
        }
        if can_item && can_craft_weapon {
            out_verb_mask[combat_verb::CRAFT_WEAPON as usize] = 1;
        }
    }

    /// Canonical zero-Lua `ag_v2` (196-float + 17 move + 18 verb mask) encoder matching
    /// sibling `dst-mcp/mod/scripts/dst_mcp/ag_lua_runtime.lua` (`0x14506574103c945d`) 1:1
    /// (`F-006`, `F-012`).
    ///
    /// Exact block layout:
    /// - `0..36`: Wilson ego (`0..28`) + 8-dir clearance (`28..36`, normalized by `20.0`)
    /// - `36..59`: Ancient Guardian (`23` floats; visible only, ZERO boss HP)
    /// - `59..95`: Pillars `6 × 6` (visible non-breaking only)
    /// - `95..131`: Shadows `4 × 9` (visible within 30u only)
    /// - `131..147`: Tentacles `4 × 4` (visible active only)
    /// - `147..156`: Ground lantern (`147..150`) + nearest 2 `flower_cave*` (`150..156`)
    /// - `156..172`: Ground torches `4 × 4`
    /// - `172..190`: Spiders `3 × 6` (`spider_dropper` within 30u)
    /// - `190..196`: Arena objectives (`minotaurchest` + `1.0` + nearest `dropperweb` dist / 25.0)
    pub fn encode_ag_v2(
        &self,
        out_obs: &mut [f32; AG_V2_OBS_DIM],
        out_move_mask: &mut [u8; AG_V2_MOVE_ACTIONS],
        out_verb_mask: &mut [u8; AG_V2_VERB_ACTIONS],
    ) {
        out_obs.fill(0.0);
        out_move_mask.fill(0);
        out_verb_mask.fill(0);

        let p = &self.player;
        if !p.alive || p.is_ghost {
            return;
        }
        out_move_mask.fill(1);
        out_verb_mask[0] = 1;

        let hands = p.hands.as_deref().unwrap_or("");
        let is_holding_melee = is_ag_melee_prefab(hands);
        let has_melee = is_holding_melee
            || p.inv.hambat_cnt > 0
            || p.inv.spear_cnt > 0
            || p.inv.axe_cnt > 0;
        let melee_pct = if is_holding_melee {
            p.hands_pct
        } else if p.inv.hambat_cnt > 0 {
            p.inv.hambat_pct
        } else if has_melee {
            1.0
        } else {
            0.0
        }
        .clamp(0.0, 1.0);
        let p_crafting = p.anim == "build_pre" || p.anim == "build_loop";
        let p_busy = p.busy || p_crafting;
        let hats = p.inv.hat_cnt + u32::from(p.head.as_deref() == Some("footballhat"));
        let armor_pct = p.head_pct.max(p.body_pct).clamp(0.0, 1.0);

        // 1. Wilson ego (`0..36`)
        out_obs[0] = p.hp / 150.0;
        out_obs[1] = p.hunger / 150.0;
        out_obs[2] = p.sanity / 200.0;
        out_obs[3] = (p.vx / 6.0).clamp(-1.0, 1.0);
        out_obs[4] = (p.vz / 6.0).clamp(-1.0, 1.0);
        out_obs[5] = f32::from(p.moving);
        out_obs[6] = f32::from(p_busy);
        out_obs[7] = f32::from(p.attacking);
        out_obs[8] = f32::from(p.in_light);
        out_obs[9] = p.light_val.clamp(0.0, 1.0);
        out_obs[10] = (p.glow_rem / 60.0).clamp(0.0, 4.0);
        out_obs[11] = f32::from(is_holding_melee);
        out_obs[12] = f32::from(hands == "lantern");
        out_obs[13] = f32::from(hands == "torch");
        out_obs[14] = melee_pct;
        out_obs[15] = p.inv.lantern_pct.clamp(0.0, 1.0);
        out_obs[16] = armor_pct;
        out_obs[17] = (hats as f32) / 4.0;
        out_obs[18] = (p.inv.torch_cnt as f32) / 3.0;
        out_obs[19] = (p.inv.glow_cnt as f32) / 3.0;
        out_obs[20] = (p.inv.quick_heal_cnt as f32) / 5.0;
        out_obs[21] = (p.inv.bulb_cnt as f32) / 20.0;
        out_obs[22] = (p.inv.grass_cnt as f32) / 40.0;
        out_obs[23] = (p.inv.twigs_cnt as f32) / 40.0;
        out_obs[24] = (p.inv.skin_cnt as f32) / 10.0;
        out_obs[25] = 0.0;
        out_obs[26] = if p.anim == "hit" { 0.5 } else { 0.0 };
        out_obs[27] = if p_crafting { 0.5 } else { 0.0 };
        for i in 0..8 {
            out_obs[28 + i] = (self.clr8[i] / 20.0).clamp(0.0, 1.0);
        }

        // 2. Ancient Guardian (`36..59`, 23 floats) — STRICTLY visible only, ZERO boss HP!
        let can_attack = !p_busy;
        if let Some(ag) = self
            .mobs
            .iter()
            .find(|m| m.prefab == "minotaur" && m.can_see)
        {
            let dx = ag.x - p.x;
            let dz = ag.z - p.z;
            let gd = dx.hypot(dz);
            if gd <= 48.0 {
                let ag_rot = -ag.rot_rad;
                let is_p2 = ag.tags.iter().any(|t| t == "phase2" || t == "p2");
                let oh = if ag.is_dead {
                    10
                } else {
                    ag_anim_onehot_index(&ag.anim)
                };
                out_obs[36] = 1.0;
                out_obs[37] = dx / 25.0;
                out_obs[38] = dz / 25.0;
                out_obs[39] = gd / 25.0;
                out_obs[40] = ag_rot.cos();
                out_obs[41] = ag_rot.sin();
                out_obs[42] = (ag.vx / 18.0).clamp(-1.0, 1.0);
                out_obs[43] = (ag.vz / 18.0).clamp(-1.0, 1.0);
                out_obs[44] = f32::from(is_p2);
                out_obs[45 + oh] = 1.0;
                // 56 = ag_el / 10.0 (stateless 0.0), 57..59 = leap lock (stateless 0.0)
                if can_attack && !ag.is_dead && ag.can_attack {
                    out_verb_mask[1] = 1; // ATTACK_AG
                }
            }
        }

        // 3. Pillars K=6 × 6 (`59..95`) — visible non-breaking only, sorted (falling first, dist)
        let mut pillar_recs: Vec<(&ClientEntitySnap, bool, bool, f32)> = self
            .pillars
            .iter()
            .filter(|pl| pl.can_see && !pl.anim.starts_with("break"))
            .map(|pl| {
                let perm = pl.prefab == "pillar_ruins";
                let falling = pl.y > 0.3 || pl.anim.starts_with("fall");
                let d = (pl.x - p.x).hypot(pl.z - p.z);
                (pl, perm, falling, d)
            })
            .collect();
        pillar_recs.sort_by(|(_, _, fa, da), (_, _, fb, db)| {
            (!*fa).cmp(&!*fb).then_with(|| da.total_cmp(db))
        });
        for (slot, &(pl, perm, falling, _)) in pillar_recs.iter().take(6).enumerate() {
            let base = 59 + slot * 6;
            out_obs[base] = 1.0;
            out_obs[base + 1] = (pl.x - p.x) / 25.0;
            out_obs[base + 2] = (pl.z - p.z) / 25.0;
            out_obs[base + 3] = f32::from(perm);
            out_obs[base + 4] = f32::from(falling);
            out_obs[base + 5] = f32::from(!falling && perm);
        }

        // 4. Shadows K=4 × 9 (`95..131`) & 8. Spiders K=3 × 6 (`172..190`) — visible within 30u
        let mut sh_recs: Vec<(&ClientEntitySnap, f32)> = Vec::new();
        let mut spdr_recs: Vec<(&ClientEntitySnap, f32)> = Vec::new();
        for s in self.shadows.iter().filter(|s| s.can_see && !s.is_dead) {
            let d = (s.x - p.x).hypot(s.z - p.z);
            if d > 30.0 {
                continue;
            }
            if s.prefab == "spider_dropper" {
                spdr_recs.push((s, d));
            } else if matches!(
                s.prefab.as_str(),
                "crawlinghorror" | "terrorbeak" | "ruinsnightmare" | "crawlingnightmare" | "nightmarebeak"
            ) {
                sh_recs.push((s, d));
            }
        }
        for m in self
            .mobs
            .iter()
            .filter(|m| m.can_see && !m.is_dead && m.prefab == "spider_dropper")
        {
            if !spdr_recs.iter().any(|(s, _)| s.guid == m.guid) {
                let d = (m.x - p.x).hypot(m.z - p.z);
                if d <= 30.0 {
                    spdr_recs.push((m, d));
                }
            }
        }
        sh_recs.sort_by(|(_, da), (_, db)| da.total_cmp(db));
        spdr_recs.sort_by(|(_, da), (_, db)| da.total_cmp(db));

        let mut has_vis_beak = false;
        let mut has_vis_crawler = false;
        for &(s, _) in &sh_recs {
            if s.can_attack {
                if s.prefab == "terrorbeak"
                    || s.prefab == "ruinsnightmare"
                    || s.prefab == "nightmarebeak"
                {
                    has_vis_beak = true;
                } else if s.prefab == "crawlinghorror" || s.prefab == "crawlingnightmare" {
                    has_vis_crawler = true;
                }
            }
        }
        for (slot, &(sh, sd)) in sh_recs.iter().take(4).enumerate() {
            let base = 95 + slot * 9;
            out_obs[base] = 1.0;
            out_obs[base + 1] = (sh.x - p.x) / 25.0;
            out_obs[base + 2] = (sh.z - p.z) / 25.0;
            out_obs[base + 3] = f32::from(sh.prefab == "terrorbeak" || sh.prefab == "nightmarebeak");
            out_obs[base + 4] = f32::from(sh.prefab == "ruinsnightmare");
            out_obs[base + 5] = f32::from(sh.is_attacking);
            out_obs[base + 6] = 0.0; // atk_el / 2.0 (stateless)
            out_obs[base + 7] = f32::from(sh.can_attack);
            out_obs[base + 8] = sd / 25.0;
        }
        let has_vis_spider = spdr_recs.iter().any(|(s, _)| s.can_attack);
        for (slot, &(sp, sd)) in spdr_recs.iter().take(3).enumerate() {
            let base = 172 + slot * 6;
            let s_rot = -sp.rot_rad;
            let fdot = if sd > 1e-4 {
                (((p.x - sp.x) * s_rot.cos() + (p.z - sp.z) * s_rot.sin()) / sd).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            out_obs[base] = 1.0;
            out_obs[base + 1] = (sp.x - p.x) / 25.0;
            out_obs[base + 2] = (sp.z - p.z) / 25.0;
            out_obs[base + 3] = f32::from(sp.is_attacking);
            out_obs[base + 4] = fdot;
            out_obs[base + 5] = f32::from(sp.can_attack);
        }

        // 5. Tentacles K=4 × 4 (`131..147`) — visible active only
        let mut te_recs: Vec<(&ClientEntitySnap, f32)> = self
            .tentacles
            .iter()
            .filter(|tn| tn.can_see && tn.anim != "breach_pst" && tn.anim != "atk_pst")
            .map(|tn| (tn, (tn.x - p.x).hypot(tn.z - p.z)))
            .collect();
        te_recs.sort_by(|(_, da), (_, db)| da.total_cmp(db));
        for (slot, &(tn, _)) in te_recs.iter().take(4).enumerate() {
            let base = 131 + slot * 4;
            let t_atk = tn.is_attacking || tn.prefab == "bigshadowtentacle";
            out_obs[base] = 1.0;
            out_obs[base + 1] = (tn.x - p.x) / 25.0;
            out_obs[base + 2] = (tn.z - p.z) / 25.0;
            out_obs[base + 3] = f32::from(t_atk);
        }

        // 6. Lights (`147..156`): nearest visible ground lantern (`147..150`) + 2 flower_cave* (`150..156`)
        let mut lanterns: Vec<(&ClientHazardSnap, f32)> = self
            .hazards
            .iter()
            .filter(|h| h.can_see && h.prefab == "lantern")
            .map(|h| (h, (h.x - p.x).hypot(h.z - p.z)))
            .collect();
        lanterns.sort_by(|(a, da), (b, db)| da.total_cmp(db).then_with(|| a.guid.0.cmp(&b.guid.0)));
        if let Some(&(l, _)) = lanterns.first() {
            out_obs[147] = 1.0;
            out_obs[148] = (l.x - p.x) / 25.0;
            out_obs[149] = (l.z - p.z) / 25.0;
        }
        let mut flowers: Vec<(&ClientHazardSnap, f32, f32)> = self
            .hazards
            .iter()
            .filter(|h| h.can_see && h.prefab.starts_with("flower_cave"))
            .filter_map(|h| {
                let vis_r = (h.radius * 0.75 - 0.5).max(0.0);
                let d = (h.x - p.x).hypot(h.z - p.z);
                (vis_r > 0.5 && d <= 18.0).then_some((h, d, vis_r))
            })
            .collect();
        flowers.sort_by(|(_, da, _), (_, db, _)| da.total_cmp(db));
        for (slot, &(fl, _, vis_r)) in flowers.iter().take(2).enumerate() {
            let base = 150 + slot * 3;
            out_obs[base] = (fl.x - p.x) / 25.0;
            out_obs[base + 1] = (fl.z - p.z) / 25.0;
            out_obs[base + 2] = vis_r / 10.0;
        }

        // 7. Ground torches K=4 × 4 (`156..172`)
        let mut torches: Vec<(&ClientHazardSnap, f32)> = self
            .hazards
            .iter()
            .filter(|h| h.can_see && h.prefab == "torch")
            .map(|h| (h, (h.x - p.x).hypot(h.z - p.z)))
            .collect();
        torches.sort_by(|(_, da), (_, db)| da.total_cmp(db));
        let mut has_near_torch = false;
        for (slot, &(tc, td)) in torches.iter().take(4).enumerate() {
            if tc.is_active_or_landed && td <= 3.2 {
                has_near_torch = true;
            }
            let base = 156 + slot * 4;
            out_obs[base] = 1.0;
            out_obs[base + 1] = (tc.x - p.x) / 25.0;
            out_obs[base + 2] = (tc.z - p.z) / 25.0;
            out_obs[base + 3] = f32::from(tc.is_active_or_landed);
        }

        // 9. Arena objectives (`190..196`): visible minotaurchest + dropperweb distance
        let mut can_open_chest = false;
        if let Some(chest) = self
            .loot
            .iter()
            .find(|l| l.can_see && l.prefab == "minotaurchest")
        {
            let chest_clear = te_recs
                .iter()
                .all(|(tn, _)| (tn.x - chest.x).hypot(tn.z - chest.z) > 4.0);
            out_obs[190] = 1.0;
            out_obs[191] = (chest.x - p.x) / 25.0;
            out_obs[192] = (chest.z - p.z) / 25.0;
            out_obs[193] = f32::from(chest_clear);
            if chest_clear && (chest.x - p.x).hypot(chest.z - p.z) <= 2.8 {
                can_open_chest = true;
            }
        }
        out_obs[194] = 1.0;
        let nearest_dweb = self
            .hazards
            .iter()
            .filter(|h| h.can_see && h.prefab == "dropperweb")
            .map(|h| (h.x - p.x).hypot(h.z - p.z) / 25.0)
            .fold(2.0f32, f32::min);
        out_obs[195] = nearest_dweb;

        // Exact canonical 18-verb mask (`ag_lua_runtime.lua` lines 2150..2258)
        let can_inv = !p_busy;
        let can_item = !p_busy && !p.attacking;
        let has_carried_lantern = p.inv.has_lantern_carried || hands == "lantern";
        let near_gl = lanterns.iter().any(|(_, d)| *d <= 3.2);
        let near_lit_gl_needs_fuel = lanterns.first().is_some_and(|(l, d)| {
            let gl_pct = (l.radius - 3.0) / 2.0;
            *d <= 3.2 && l.radius > 0.5 && (0.015..0.995).contains(&gl_pct)
        });
        let carried_needs_fuel = has_carried_lantern && p.inv.lantern_pct < 0.995;

        out_verb_mask[2] = u8::from(can_attack && has_vis_beak);
        out_verb_mask[3] = u8::from(can_attack && has_vis_crawler);
        out_verb_mask[4] = u8::from(can_inv && !is_holding_melee && has_melee && melee_pct > 0.0);
        out_verb_mask[5] =
            u8::from(can_inv && has_carried_lantern && p.inv.lantern_pct > 0.0 && hands != "lantern");
        out_verb_mask[6] = u8::from(can_inv && p.inv.torch_cnt > 0 && hands != "torch");
        out_verb_mask[7] = u8::from(can_inv && has_carried_lantern);
        out_verb_mask[8] = u8::from(can_inv && near_gl);
        out_verb_mask[9] = u8::from(can_item && p.inv.glow_cnt > 0);
        out_verb_mask[10] = u8::from(can_item && p.inv.quick_heal_cnt > 0);
        out_verb_mask[11] = u8::from(can_item && (p.craft.hat || (p.inv.skin_cnt >= 1 && p.inv.grass_cnt >= 3)));
        out_verb_mask[12] = u8::from(can_item && (p.craft.torch || (p.inv.grass_cnt >= 2 && p.inv.twigs_cnt >= 2)));
        out_verb_mask[13] =
            u8::from(can_item && p.inv.bulb_cnt > 0 && (carried_needs_fuel || near_lit_gl_needs_fuel));
        out_verb_mask[14] = u8::from(can_item && p.inv.torch_cnt > 0);
        out_verb_mask[15] = u8::from(can_item && has_near_torch);
        out_verb_mask[16] = u8::from(can_attack && has_vis_spider);
        out_verb_mask[17] = u8::from(can_item && can_open_chest);
    }
}

// ---------------------------------------------------------------------------
// Canonical `combat_v2` & `ag_v2` Lookup Tables (matching sibling `dst-mcp`)
// ---------------------------------------------------------------------------

fn combat_weapon_stats(pref: &str, pct: f32) -> (f32, f32, u32, f32, bool, f32, u8, f32) {
    let u = pct.clamp(0.0, 1.0);
    let (base_dmg, max_hits, spd, ign, san_d, role, rng): (f32, u32, f32, bool, f32, u8, f32) =
        match pref {
            "pickaxe" => (27.2, 33, 1.0, false, 0.0, 1, 2.0),
            "goldenpickaxe" => (27.2, 132, 1.0, false, 0.0, 1, 2.0),
            "axe" => (27.2, 100, 1.0, false, 0.0, 1, 2.0),
            "goldenaxe" => (27.2, 400, 1.0, false, 0.0, 1, 2.0),
            "moonglassaxe" => (34.0, 100, 1.0, false, 0.0, 1, 2.0),
            "multitool_axe_pickaxe" => (42.5, 400, 1.0, false, 0.0, 1, 2.0),
            "shovel" => (17.0, 25, 1.0, false, 0.0, 1, 2.0),
            "goldenshovel" => (17.0, 100, 1.0, false, 0.0, 1, 2.0),
            "hammer" => (17.0, 75, 1.0, false, 0.0, 1, 2.0),
            "torch" => (17.0, 999, 1.0, true, 0.0, 2, 2.0),
            "lantern" => (10.0, 999, 1.0, false, 0.0, 2, 2.0),
            "cane" | "orangestaff" => (17.0, 999, 1.25, false, 0.0, 3, 2.0),
            "spear" => (34.0, 150, 1.0, false, 0.0, 1, 2.0),
            "hambat" => (59.5, 999, 1.0, false, 0.0, 1, 2.0),
            "tentaclespike" => (51.0, 100, 1.0, false, 0.0, 1, 2.0),
            "batbat" => (42.5, 75, 1.0, false, 0.0, 1, 2.0),
            "nightsword" => (68.0, 100, 1.0, false, 20.0, 1, 2.0),
            "ruins_bat" => (59.5, 200, 1.10, false, 0.0, 1, 2.0),
            "glasscutter" => (68.0, 75, 1.0, false, 0.0, 1, 2.0),
            "sword_lunarplant" => (68.0, 200, 1.0, false, 0.0, 1, 2.0),
            "spear_wathgrithr_lightning" => (51.0, 150, 1.0, false, 0.0, 1, 2.0),
            "spear_wathgrithr_lightning_charged" => (59.5, 200, 1.0, false, 0.0, 1, 2.0),
            "trident" => (51.0, 150, 1.0, false, 0.0, 1, 2.0),
            "whip" => (27.2, 175, 1.0, false, 0.0, 1, 4.0),
            "shieldofterror" => (51.0, 200, 1.0, false, 0.0, 1, 2.0),
            "pocketwatch_weapon" => (81.6, 200, 1.0, false, 0.0, 1, 4.0),
            _ => return (10.0, u, 999, 1.0, false, 0.0, 0, 2.0),
        };
    let (dmg, hits_rem) = if pref == "hambat" {
        (59.5 * (0.5 + 0.5 * u), 999)
    } else if max_hits >= 999 {
        (base_dmg, 999)
    } else if u > 0.0 {
        (base_dmg, ((max_hits as f32) * u).round_ties_even().max(1.0) as u32)
    } else {
        (base_dmg, 0)
    };
    (dmg, u, hits_rem, spd, ign, san_d, role, rng)
}

fn combat_head_armor_absorb(pref: &str) -> f32 {
    match pref {
        "footballhat" | "wathgrithrhat" | "beehat" | "voidclothhat" | "lunarplanthat"
        | "eyemaskhat" => 0.80,
        "slurtlehat" | "ruinshat" | "dreadstonehat" => 0.90,
        "wathgrithr_improvedhat" => 0.85,
        "hivehat" | "cookiecutterhat" | "skeletonhat" => 0.70,
        _ => 0.0,
    }
}

fn combat_body_armor_stats(pref: &str) -> (f32, f32) {
    match pref {
        "armorgrass" | "armorsnurtleshell" => (0.60, 1.0),
        "armorwood" | "armor_voidcloth" | "armor_lunarplant" | "armor_bramble" => (0.80, 1.0),
        "armormarble" => (0.95, 0.70),
        "armorruins" | "armordreadstone" => (0.90, 1.0),
        "armordragonfly" => (0.70, 1.0),
        "armorskeleton" => (1.00, 1.0),
        "armor_sanity" => (0.95, 1.0),
        _ => (0.0, 1.0),
    }
}

fn is_ag_melee_prefab(pref: &str) -> bool {
    matches!(
        pref,
        "hambat"
            | "ruins_bat"
            | "nightsword"
            | "glasscutter"
            | "tentaclespike"
            | "spear"
            | "spear_wathgrithr"
            | "spear_wathgrithr_lightning"
            | "spear_wathgrithr_lightning_charged"
            | "sword_lunarplant"
            | "batbat"
            | "trident"
            | "whip"
            | "shieldofterror"
            | "pocketwatch_weapon"
            | "axe"
            | "goldenaxe"
            | "moonglassaxe"
            | "pickaxe"
            | "goldenpickaxe"
            | "multitool_axe_pickaxe"
    )
}

fn combat_species_id(pref: &str, tags: &[String], player_san: f32) -> u8 {
    let has_tag = |t: &str| tags.iter().any(|x| x.eq_ignore_ascii_case(t));
    match pref {
        "spider" => 0,
        "spider_warrior" => 1,
        "spider_hider" => 2,
        "spider_spitter" => 3,
        "spider_dropper" => 4,
        "tallbird" => 5,
        "beefalo" => 6,
        "werepig" => 7,
        "frankenpig" => 8,
        "pigman" => {
            if has_tag("monster") {
                8
            } else if has_tag("werepig") {
                7
            } else {
                9
            }
        }
        "pigguard" => 9,
        "hound" => 10,
        "firehound" => 11,
        "icehound" => 12,
        "merm" | "mermguard" => 13,
        "bee" => 14,
        "killerbee" => 15,
        "frog" => 16,
        "butterfly" => 17,
        "mole" => 18,
        "bunnyman" => {
            if has_tag("beardlord") || player_san <= 80.0 {
                20
            } else {
                19
            }
        }
        "bunnyman_beardlord" => 20,
        "slurtle" => 21,
        "snurtle" => 22,
        "worm" => 23,
        "monkey" => {
            if has_tag("nightmare") {
                25
            } else {
                24
            }
        }
        "monkey_normal" => 24,
        "monkey_nightmare" => 25,
        "knight" => 26,
        "knight_nightmare" => 27,
        "bishop" => 28,
        "bishop_nightmare" => 29,
        "rook" => 30,
        "rook_nightmare" => 31,
        "crawlinghorror" => 32,
        "crawlingnightmare" => 33,
        "terrorbeak" => 34,
        "nightmarebeak" => 35,
        "ruinsnightmare" => 36,
        "bat" => 37,
        "slurper" => 38,
        "lightninggoat" => {
            if has_tag("charged") || has_tag("electricdamageimmune") {
                41
            } else {
                40
            }
        }
        "lightninggoat_charged" => 41,
        "otter" => 42,
        _ => 39,
    }
}

fn is_panflute_immune(sp_id: u8) -> bool {
    matches!(sp_id, 8 | 17 | 21..=23 | 32..=36)
}

fn combat_unified_anim(anim: &str, tags: &[String]) -> u8 {
    let has_tag = |t: &str| tags.iter().any(|x| x.eq_ignore_ascii_case(t));
    if has_tag("hiding") || has_tag("shell") || matches!(anim, "hide" | "hide_pre" | "hide_loop" | "hit_shield") {
        return 7;
    }
    if has_tag("sleeping") || anim.starts_with("sleep_") {
        return 6;
    }
    match anim {
        "" | "idle" | "idle_loop" | "idle_angry" | "were_idle_loop" => 0,
        a if a.starts_with("walk") || a.starts_with("run") || a.starts_with("jump") || a.starts_with("roll") => 1,
        "atk_pre" | "atk_walk_pre" | "were_atk_pre" | "atk2_pre" | "atk2_loop" | "paw_loop" => 2,
        "atk" | "attack" | "bite" | "were_atk" | "warrior_atk" | "spit" | "throw" | "headslurp" | "lunge" => 3,
        "atk_pst" | "taunt" | "taunt_pre" | "taunt_pst" | "eat" | "eat_pre" | "eat_pst" | "unhide" | "emerge" => 4,
        a if a == "hit" || a == "hit_out" || a.starts_with("stun") || a.starts_with("shock") => 5,
        "mound" | "mound_idle" | "idle_under" | "disappear" | "appear" => 8,
        _ => 9,
    }
}

fn classify_combat_hazard(pref: &str, is_damaging: bool, is_light: bool) -> (u8, u8) {
    let kid: u8 = match pref {
        "spider_web_spit" | "spitter_spit" => 0,
        "monkeyprojectile" => 1,
        "ruinsnightmare_horn_attack" => 2,
        "bishop_targeting_fx" => 3,
        "bishop_charge2_fx" => 4,
        "rook_charge_lane" => 5,
        "houndfire" | "fire" => 6,
        "warningshadow" | "cavein_debris" | "cavein_boulder" => 7,
        "fissure" | "fissure_lower" | "nightmarefissure" | "nightmarelight" => 8,
        "spiderden" | "spiderden_2" | "spiderden_3" | "spiderhole" | "dropperweb" | "web_zone" => 9,
        "lantern" => 10,
        "torch" => 11,
        p if matches!(p, "campfire" | "firepit" | "pigtorch" | "wormlight_plant")
            || p.starts_with("flower_cave")
            || p.starts_with("mushtree_")
            || p.starts_with("cavelight") =>
        {
            12
        }
        p if p.starts_with("pillar_") => 15,
        "lava_pond" | "pond" | "oasislake" => 16,
        _ if is_damaging => 7,
        _ if is_light => 12,
        _ => 17,
    };
    let tier: u8 = match kid {
        0..=5 | 7 => 0,
        6 | 8 => 1,
        10 | 11 | 13 => 2,
        9 | 12 => 3,
        _ => 4,
    };
    (kid, tier)
}

fn is_meat_aggro_prefab(prefab: &str) -> bool {
    matches!(
        prefab,
        "meat"
            | "cookedmeat"
            | "smallmeat"
            | "cookedsmallmeat"
            | "monstermeat"
            | "cookedmonstermeat"
            | "drumstick"
            | "drumstick_cooked"
            | "froglegs"
            | "froglegs_cooked"
            | "fish"
            | "fish_cooked"
            | "pondfish"
            | "pondeel"
            | "eel"
            | "eel_cooked"
            | "batwing"
            | "batwing_cooked"
            | "perogies"
            | "meat_dried"
            | "smallmeat_dried"
            | "meatballs"
            | "bonestew"
            | "baconeggs"
            | "honeyham"
            | "honeynuggets"
            | "kabobs"
            | "turkeydinner"
            | "surfnturf"
            | "bird_egg"
            | "bird_egg_cooked"
            | "egg"
            | "tallbirdegg"
            | "tallbirdegg_cooked"
            | "tallbirdegg_cracked"
            | "trunk_summer"
            | "trunk_winter"
            | "trunk_cooked"
    )
}

fn classify_combat_loot_kind(pref: &str) -> u8 {
    // Matches `combat_lua_runtime.lua` default `loot_mode = "none"` (`0` = dropped gear, `3` = other).
    if matches!(
        pref,
        "footballhat"
            | "slurtlehat"
            | "ruinshat"
            | "wathgrithrhat"
            | "beehat"
            | "dreadstonehat"
            | "voidclothhat"
            | "lunarplanthat"
            | "hivehat"
            | "eyemaskhat"
            | "cookiecutterhat"
            | "wathgrithr_improvedhat"
            | "skeletonhat"
            | "eyebrellahat"
            | "armorgrass"
            | "armorwood"
            | "armormarble"
            | "armorsnurtleshell"
            | "armorruins"
            | "armordreadstone"
            | "armor_voidcloth"
            | "armor_lunarplant"
            | "armordragonfly"
            | "armor_bramble"
            | "armorskeleton"
            | "armor_sanity"
            | "raincoat"
            | "yellowamulet"
            | "spear"
            | "hambat"
            | "tentaclespike"
            | "batbat"
            | "nightsword"
            | "ruins_bat"
            | "glasscutter"
            | "sword_lunarplant"
            | "axe"
            | "goldenaxe"
            | "pickaxe"
            | "goldenpickaxe"
            | "cane"
            | "orangestaff"
            | "panflute"
            | "backpack"
            | "piggyback"
            | "krampus_sack"
            | "icepack"
            | "seedpouch"
            | "spicepack"
    ) {
        0
    } else {
        3
    }
}

fn ag_anim_onehot_index(anim: &str) -> usize {
    match anim {
        "idle" | "" => 0,
        "walk_loop" | "hit" => 1,
        "paw_loop" | "atk_pre" => 2,
        "atk" => 3,
        "bite" | "gore" => 4,
        "stun_pre" | "stun_jump_pre" => 5,
        "stun_loop" | "stun_hit" => 6,
        "stun_pst" | "jump_atk_pst" | "taunt" => 7,
        "jump_atk_pre" => 8,
        "jump_atk_loop" => 9,
        "death" => 10,
        _ => 0,
    }
}
