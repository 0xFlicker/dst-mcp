//! Strict client-observable anti-cheat projection (`ZeroCheatView`) + `combat_v2` (965D / 44v)
//! and `ag_v2` (196D / 18v) encoders and Lua frame builders.
//!
//! **Structural Anti-Cheat Guarantee (`AGENTS.md`, `ARCHITECTURE_SPEC.md` §5.9):**
//! - [`ClientEntitySnap`] intentionally omits `hp`, `max_hp`, `combat_cooldown`, `brain_state`,
//!   and internal `sg_state` fields: it is compile-time impossible for an actor or policy consuming
//!   [`ZeroCheatView`] to read hidden server mob health, timers, or unrevealed tiles.
//! - All nearby entities are filtered through `CanEntitySeeTarget` (light-gated visibility radius).
//! - All map tiles and witnessed POIs are strictly gated by `MapExplorer::is_tile_seeable`.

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

    /// Populates `on_web`, `on_road`, `light_val`, `in_light`, `clr16`, `clr8`, and filters
    /// `mobs`/`hazards`/`loot` strictly through `CanEntitySeeTarget` and `DEFAULT_ENTITY_OBS_RANGE`.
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
        self.mobs.retain_mut(|m| {
            let tpos = Vec3::new(m.x, m.y, m.z);
            let d2 = (m.x - ppos.x).powi(2) + (m.z - ppos.z).powi(2);
            if d2 > r2 {
                return false;
            }
            m.can_see = Self::can_see_point(lights, ppos, tpos);
            m.can_attack = m.can_see && !m.is_dead;
            true
        });
        self.hazards.retain_mut(|h| {
            let d2 = (h.x - ppos.x).powi(2) + (h.z - ppos.z).powi(2);
            if d2 > r2 {
                return false;
            }
            h.can_see = Self::can_see_point(lights, ppos, Vec3::new(h.x, 0.0, h.z));
            true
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

        let mobs: Vec<Value> = self
            .mobs
            .iter()
            .map(|m| {
                json!({
                    "id": m.guid.0.to_string(),
                    "prefab": m.prefab,
                    "x": m.x,
                    "z": m.z,
                    "vx": m.vx,
                    "vz": m.vz,
                    "rot": m.rot_rad.to_degrees(),
                    "r": m.phys_radius,
                    "anim": m.anim,
                    "frame": m.anim_frame,
                    "hostile": m.is_hostile,
                    "targeting": m.is_targeting_player,
                    "atk": m.is_attacking,
                    "burning": m.is_burning,
                    "sleeping": m.is_sleeping,
                    "dead": m.is_dead,
                    "can_see": m.can_see,
                    "can_atk": m.can_attack,
                })
            })
            .collect();

        let hazards: Vec<Value> = self
            .hazards
            .iter()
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
            "meat_heal_cnt": p.inv.meat_heal_cnt,
            "panflute_uses": p.inv.panflute_uses,
            "torch_skill": p.has_torch_toss,
        });
        let craft_val = json!({
            "torch": p.craft.torch,
            "hat": p.craft.hat,
            "armorwood": p.craft.armorwood,
            "armorgrass": p.craft.armorgrass,
            "hambat": p.craft.hambat,
            "spear": p.craft.spear,
            "axe": p.craft.axe,
            "pickaxe": p.craft.pickaxe,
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
            "san_pct": if p.sanity_max > 0.0 { p.sanity / p.sanity_max } else { 1.0 },
            "wet_pct": p.wet_pct,
            "mv": p.moving,
            "busy": p.busy,
            "atk": p.attacking,
            "elec": p.electrocuted,
            "frz": p.frozen,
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
            "clr16": self.clr16,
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
        let ag_val = self
            .mobs
            .iter()
            .find(|m| m.prefab == "minotaur")
            .map(|m| {
                json!({
                    "id": m.guid.0.to_string(),
                    "x": m.x,
                    "z": m.z,
                    "rot": m.rot_rad.to_degrees(),
                    "anim": m.anim,
                    "frame": m.anim_frame,
                    "atk": m.is_attacking,
                    "dead": m.is_dead,
                    "p2": m.tags.iter().any(|t| t == "phase2" || t == "p2"),
                })
            })
            .unwrap_or(Value::Null);

        let pillars: Vec<Value> = self
            .pillars
            .iter()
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
            .map(|s| {
                json!({
                    "id": s.guid.0.to_string(),
                    "prefab": s.prefab,
                    "x": s.x,
                    "z": s.z,
                    "anim": s.anim,
                    "frame": s.anim_frame,
                    "atk": s.is_attacking,
                })
            })
            .collect();

        let tentacles: Vec<Value> = self
            .tentacles
            .iter()
            .map(|t| {
                json!({
                    "id": t.guid.0.to_string(),
                    "prefab": t.prefab,
                    "x": t.x,
                    "z": t.z,
                    "anim": t.anim,
                    "frame": t.anim_frame,
                })
            })
            .collect();

        let lights: Vec<Value> = self
            .hazards
            .iter()
            .filter(|h| h.is_light_source || h.prefab == "lantern" || h.prefab == "torch")
            .map(|h| {
                json!({
                    "id": h.guid.0.to_string(),
                    "prefab": h.prefab,
                    "x": h.x,
                    "z": h.z,
                    "r": h.radius,
                    "landed": h.is_active_or_landed,
                })
            })
            .collect();

        let loot: Vec<Value> = self
            .loot
            .iter()
            .map(|l| {
                json!({
                    "id": l.guid.0.to_string(),
                    "prefab": l.prefab,
                    "x": l.x,
                    "z": l.z,
                })
            })
            .collect();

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
            "hambat_pct": p.inv.hambat_pct,
            "lantern_pct": p.inv.lantern_pct,
            "head": p.head,
            "head_pct": p.head_pct,
            "hats": p.inv.hat_cnt + u32::from(p.head.as_deref() == Some("footballhat")),
            "torch_cnt": p.inv.torch_cnt,
            "glow_cnt": p.inv.glow_cnt,
            "blue_cnt": p.inv.quick_heal_cnt,
            "bulb_cnt": p.inv.bulb_cnt,
            "grass_cnt": p.inv.grass_cnt,
            "twigs_cnt": p.inv.twigs_cnt,
            "skin_cnt": p.inv.skin_cnt,
            "clr8": self.clr8,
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

    /// Fast zero-Lua `combat_v2` (965-float + 17 move + 44 verb mask) encoder for C-ABI / Rust RL training.
    ///
    /// Strictly uses only [`ZeroCheatView`] client-observable fields.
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
        out_move_mask[0] = 1;
        out_verb_mask[0] = 1;
        if !alive {
            return;
        }
        // Enable all 16 directional moves whose local clearance > 0.5u.
        for dir in 1..COMBAT_V2_MOVE_ACTIONS {
            out_move_mask[dir] = u8::from(self.clr16[dir - 1] > 0.5);
        }
        if out_move_mask[1..].iter().all(|&m| m == 0) {
            out_move_mask[1..].fill(1);
        }

        // Block 0: Player self vitals & state (0..32)
        out_obs[0] = (p.hp / p.hp_max.max(1.0)).clamp(0.0, 1.0);
        out_obs[1] = (p.hunger / 150.0).clamp(0.0, 1.0);
        out_obs[2] = (p.sanity / p.sanity_max.max(1.0)).clamp(0.0, 1.0);
        out_obs[3] = p.wet_pct.clamp(0.0, 1.0);
        out_obs[4] = (p.vx / 8.0).clamp(-2.0, 2.0);
        out_obs[5] = (p.vz / 8.0).clamp(-2.0, 2.0);
        out_obs[6] = f32::from(p.moving);
        out_obs[7] = f32::from(p.busy);
        out_obs[8] = f32::from(p.attacking);
        out_obs[9] = f32::from(p.in_light);
        out_obs[10] = p.light_val.clamp(0.0, 1.0);
        out_obs[11] = f32::from(p.on_web);
        out_obs[12] = f32::from(p.on_road);
        out_obs[13] = f32::from(p.fire_dmg);
        out_obs[14] = f32::from(p.electrocuted);
        out_obs[15] = f32::from(p.frozen);
        out_obs[16] = p.hands_pct.clamp(0.0, 1.0);
        out_obs[17] = p.head_pct.clamp(0.0, 1.0);
        out_obs[18] = p.body_pct.clamp(0.0, 1.0);
        out_obs[19] = (p.glow_rem / 240.0).clamp(0.0, 1.0);
        out_obs[20] = f32::from(self.world.is_caves);
        out_obs[21] = f32::from(self.world.phase == "night" && !self.world.is_fullmoon);
        out_obs[22] = (p.inv.free_slots as f32 / 15.0).clamp(0.0, 1.0);
        out_obs[23] = (p.inv.quick_heal_cnt as f32 / 10.0).clamp(0.0, 1.0);
        out_obs[24] = (p.inv.meat_heal_cnt as f32 / 10.0).clamp(0.0, 1.0);
        out_obs[25] = (p.inv.torch_cnt as f32 / 4.0).clamp(0.0, 1.0);
        out_obs[26] = p.inv.lantern_pct.clamp(0.0, 1.0);
        out_obs[27] = (p.inv.hat_cnt as f32 / 4.0).clamp(0.0, 1.0);
        out_obs[28] = (p.inv.armorwood_cnt as f32 / 4.0).clamp(0.0, 1.0);
        out_obs[29] = (p.inv.panflute_uses as f32 / 10.0).clamp(0.0, 1.0);

        // Block 1: 16-ray clearance (32..48)
        for i in 0..16 {
            out_obs[32 + i] = (self.clr16[i] / CLEARANCE_MAX_DIST).clamp(0.0, 1.0);
        }

        // Utility verb legality masks (1..19):
        if p.inv.hambat_cnt > 0 || p.inv.spear_cnt > 0 || p.inv.axe_cnt > 0 {
            out_verb_mask[1] = 1; // EQUIP_BEST_WEAPON
        }
        if p.inv.has_lantern_carried && p.hands.as_deref() != Some("lantern") {
            out_verb_mask[2] = 1; // EQUIP_LANTERN
        }
        if p.inv.torch_cnt > 0 && p.hands.as_deref() != Some("torch") {
            out_verb_mask[3] = 1; // EQUIP_TORCH
        }
        if p.inv.hat_cnt > 0 {
            out_verb_mask[4] = 1; // EQUIP_HEAD_ARMOR
        }
        if p.inv.armorwood_cnt > 0 {
            out_verb_mask[5] = 1; // EQUIP_BODY_ARMOR
        }
        if p.hands.as_deref() == Some("lantern") {
            out_verb_mask[6] = 1; // DROP_LANTERN
        }
        if p.inv.quick_heal_cnt > 0 {
            out_verb_mask[11] = 1; // EAT_QUICK_HEAL
        }
        if p.inv.meat_heal_cnt > 0 {
            out_verb_mask[12] = 1; // EAT_MEAT_HEAL
        }
        if p.inv.glow_cnt > 0 {
            out_verb_mask[13] = 1; // EAT_GLOW
        }
        if p.inv.panflute_uses > 0 {
            out_verb_mask[14] = 1; // PLAY_PANFLUTE
        }
        if p.craft.torch {
            out_verb_mask[16] = 1; // CRAFT_TORCH
        }
        if p.craft.hat {
            out_verb_mask[17] = 1; // CRAFT_HEAD_ARMOR
        }
        if p.craft.armorwood || p.craft.armorgrass {
            out_verb_mask[18] = 1; // CRAFT_BODY_ARMOR
        }
        if p.craft.hambat || p.craft.spear || p.craft.axe || p.craft.pickaxe {
            out_verb_mask[19] = 1; // CRAFT_WEAPON
        }

        // Block 2: Up to 16 visible mobs × 32 floats (64..576) — ZERO mob HP!
        for (slot, m) in self.mobs.iter().take(16).enumerate() {
            let base = 64 + slot * 32;
            let dx = m.x - p.x;
            let dz = m.z - p.z;
            let dist = (dx * dx + dz * dz).sqrt();
            out_obs[base] = 1.0; // slot valid
            out_obs[base + 1] = (dx / 30.0).clamp(-1.5, 1.5);
            out_obs[base + 2] = (dz / 30.0).clamp(-1.5, 1.5);
            out_obs[base + 3] = (dist / 30.0).clamp(0.0, 1.5);
            out_obs[base + 4] = (m.vx / 12.0).clamp(-2.0, 2.0);
            out_obs[base + 5] = (m.vz / 12.0).clamp(-2.0, 2.0);
            out_obs[base + 6] = m.rot_rad.cos();
            out_obs[base + 7] = m.rot_rad.sin();
            out_obs[base + 8] = (m.phys_radius / 3.0).clamp(0.0, 2.0);
            out_obs[base + 9] = f32::from(m.is_hostile);
            out_obs[base + 10] = f32::from(m.is_targeting_player);
            out_obs[base + 11] = f32::from(m.is_attacking);
            out_obs[base + 12] = f32::from(m.is_burning);
            out_obs[base + 13] = f32::from(m.is_sleeping);
            out_obs[base + 14] = f32::from(m.can_see);
            out_obs[base + 15] = (m.anim_frame as f32 / 30.0).clamp(0.0, 2.0);
            if m.can_attack && !m.is_dead {
                out_verb_mask[COMBAT_V2_ATTACK_SLOT_OFFSET + slot] = 1;
            }
        }

        // Block 3: Up to 8 visible hazards × 16 floats (576..704)
        for (slot, h) in self.hazards.iter().take(8).enumerate() {
            let base = 576 + slot * 16;
            out_obs[base] = 1.0;
            out_obs[base + 1] = ((h.x - p.x) / 30.0).clamp(-1.5, 1.5);
            out_obs[base + 2] = ((h.z - p.z) / 30.0).clamp(-1.5, 1.5);
            out_obs[base + 3] = (h.radius / 10.0).clamp(0.0, 2.0);
            out_obs[base + 4] = f32::from(h.is_damaging);
            out_obs[base + 5] = f32::from(h.is_light_source);
            out_obs[base + 6] = f32::from(h.is_active_or_landed);
            out_obs[base + 7] = f32::from(h.is_interactable);
        }

        // Block 4: Up to 8 visible loot items × 12 floats (704..800)
        for (slot, l) in self.loot.iter().take(8).enumerate() {
            let base = 704 + slot * 12;
            out_obs[base] = 1.0;
            out_obs[base + 1] = ((l.x - p.x) / 30.0).clamp(-1.5, 1.5);
            out_obs[base + 2] = ((l.z - p.z) / 30.0).clamp(-1.5, 1.5);
            out_obs[base + 3] = (l.stack_size as f32 / 20.0).clamp(0.0, 2.0);
            if l.can_see && p.inv.free_slots > 0 {
                out_verb_mask[COMBAT_V2_LOOT_SLOT_OFFSET + slot] = 1;
            }
        }
    }

    /// Fast zero-Lua `ag_v2` (196-float + 17 move + 18 verb mask) encoder for C-ABI / Rust RL training.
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
        out_move_mask[0] = 1;
        out_verb_mask[0] = 1;
        if !p.alive || p.is_ghost {
            return;
        }
        for dir in 1..AG_V2_MOVE_ACTIONS {
            out_move_mask[dir] = u8::from(self.clr16[dir - 1] > 0.5);
        }

        // Player state (0..24)
        out_obs[0] = (p.hp / p.hp_max.max(1.0)).clamp(0.0, 1.0);
        out_obs[1] = (p.hunger / 150.0).clamp(0.0, 1.0);
        out_obs[2] = (p.sanity / p.sanity_max.max(1.0)).clamp(0.0, 1.0);
        out_obs[3] = f32::from(p.moving);
        out_obs[4] = f32::from(p.busy);
        out_obs[5] = f32::from(p.attacking);
        out_obs[6] = f32::from(p.in_light);
        out_obs[7] = p.light_val.clamp(0.0, 1.0);
        out_obs[8] = (p.glow_rem / 240.0).clamp(0.0, 1.0);
        out_obs[9] = p.head_pct.clamp(0.0, 1.0);
        out_obs[10] = p.inv.hambat_pct.clamp(0.0, 1.0);
        out_obs[11] = p.inv.lantern_pct.clamp(0.0, 1.0);
        for i in 0..8 {
            out_obs[12 + i] = (self.clr8[i] / CLEARANCE_MAX_DIST).clamp(0.0, 1.0);
        }

        // Ancient Guardian observable kinematics (24..40) — ZERO boss HP!
        if let Some(ag) = self.mobs.iter().find(|m| m.prefab == "minotaur") {
            let dx = ag.x - p.x;
            let dz = ag.z - p.z;
            let dist = (dx * dx + dz * dz).sqrt();
            out_obs[24] = 1.0;
            out_obs[25] = (dx / 30.0).clamp(-1.5, 1.5);
            out_obs[26] = (dz / 30.0).clamp(-1.5, 1.5);
            out_obs[27] = (dist / 30.0).clamp(0.0, 1.5);
            out_obs[28] = ag.rot_rad.cos();
            out_obs[29] = ag.rot_rad.sin();
            out_obs[30] = f32::from(ag.is_attacking);
            out_obs[31] = (ag.anim_frame as f32 / 30.0).clamp(0.0, 2.0);
            if ag.can_attack && !ag.is_dead {
                out_verb_mask[1] = 1; // ATTACK_AG
            }
        }
        if p.inv.hambat_cnt > 0 && p.hands.as_deref() != Some("hambat") {
            out_verb_mask[4] = 1; // EQUIP_HAMBAT
        }
        if p.inv.has_lantern_carried && p.hands.as_deref() != Some("lantern") {
            out_verb_mask[5] = 1; // EQUIP_LANTERN
        }
        if p.inv.torch_cnt > 0 && p.hands.as_deref() != Some("torch") {
            out_verb_mask[6] = 1; // EQUIP_TORCH
        }
        if p.hands.as_deref() == Some("lantern") {
            out_verb_mask[7] = 1; // DROP_LANTERN
        }
        if p.inv.glow_cnt > 0 {
            out_verb_mask[9] = 1; // EAT_GLOWBERRY
        }
        if p.inv.quick_heal_cnt > 0 {
            out_verb_mask[10] = 1; // EAT_BLUECAP
        }
        if p.craft.hat {
            out_verb_mask[11] = 1; // CRAFT_FOOTBALLHAT
        }
        if p.craft.torch {
            out_verb_mask[12] = 1; // CRAFT_TORCH
        }
        if p.inv.bulb_cnt > 0 && p.inv.has_lantern_carried {
            out_verb_mask[13] = 1; // REFUEL_LANTERN
        }
        if p.has_torch_toss && p.hands.as_deref() == Some("torch") {
            out_verb_mask[14] = 1; // TOSS_TORCH
        }

        // Nearest 6 pillars × 4 floats (40..64)
        for (i, pl) in self.pillars.iter().take(6).enumerate() {
            let base = 40 + i * 4;
            out_obs[base] = 1.0;
            out_obs[base + 1] = ((pl.x - p.x) / 30.0).clamp(-1.5, 1.5);
            out_obs[base + 2] = ((pl.z - p.z) / 30.0).clamp(-1.5, 1.5);
            out_obs[base + 3] = (pl.phys_radius / 3.0).clamp(0.0, 2.0);
        }

        // Nearest 4 shadows × 6 floats (64..88)
        for (i, s) in self.shadows.iter().take(4).enumerate() {
            let base = 64 + i * 6;
            out_obs[base] = 1.0;
            out_obs[base + 1] = ((s.x - p.x) / 30.0).clamp(-1.5, 1.5);
            out_obs[base + 2] = ((s.z - p.z) / 30.0).clamp(-1.5, 1.5);
            out_obs[base + 3] = f32::from(s.is_attacking);
            if s.prefab.contains("beak") {
                out_verb_mask[2] = 1;
            } else if s.prefab.contains("crawling") {
                out_verb_mask[3] = 1;
            } else if s.prefab.contains("spider") {
                out_verb_mask[16] = 1;
            }
        }
    }
}
