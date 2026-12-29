//! Strict client-observable anti-cheat projection (`ZeroCheatView`) + `combat_v2` (965D / 44v)
//! and `ag_v2` (196D / 18v) encoders and Lua frame builders.
//!
//! **Structural Anti-Cheat Guarantee (`AGENTS.md`, `ARCHITECTURE_SPEC.md` §5.9):**
//! - [`ClientEntitySnap`] intentionally omits `hp`, `max_hp`, `combat_cooldown`, `brain_state`,
//!   and internal `sg_state` fields: it is compile-time impossible for an actor or policy consuming
//!   [`ZeroCheatView`] to read hidden server mob health, timers, or unrevealed tiles.
//! - All nearby entities are filtered through `CanEntitySeeTarget` (light-gated visibility radius).
//! - All map tiles and witnessed POIs are strictly gated by `MapExplorer::is_tile_seeable`.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::latency::combat_verb;
use dst_core::{Guid, Vec3, PLAYER_REVEAL_RADIUS};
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

pub(crate) type RankedEntityList<'a> = Vec<(&'a ClientEntitySnap, f64)>;

/// Exact IEEE-754 `f64` squared Euclidean XZ distance matching Lua `(ax - bx)^2 + (az - bz)^2`
/// (`F-100`).
#[inline]
fn dist_sq_xz_f64(ax: f32, az: f32, bx: f32, bz: f32) -> f64 {
    let dx = f64::from(ax) - f64::from(bx);
    let dz = f64::from(az) - f64::from(bz);
    dx * dx + dz * dz
}

/// Exact IEEE-754 `f64` Euclidean XZ distance matching Lua `math.sqrt((ax - bx)^2 + (az - bz)^2)`
/// (`F-013`, `F-083`, `F-087`, `F-092`).
#[inline]
fn dist_xz_f64(ax: f32, az: f32, bx: f32, bz: f32) -> f64 {
    dist_sq_xz_f64(ax, az, bx, bz).sqrt()
}

/// Nearest-target selector matching sibling `ag_host.lua:219-223,599-610` and simulator
/// `SpatialHash::find_entities` (`crates/dst-physics/src/spatial.rs:282-329`) (`F-100`):
///
/// 1. Stable-sorts eligible candidates by `f32` 3D squared distance (`Vec3::dist_sq` from
///    `(px, 0.0, pz)`), preserving the incoming spatial-bucket sequence order on `f32` ties to
///    reproduce `TheSim:FindEntities` traversal order verbatim.
/// 2. Runs `ag_host.lua`'s exact sequential `is_closer_ent` winner-update scan using `f64` XZ
///    squared distances, updating both the winning entity and `best_d2` after each replacement.
fn select_nearest_with_d2_tiebreak<'a, T>(
    candidates: &[(&'a T, f32, f64)],
    guid_of: impl Fn(&T) -> u32,
) -> Option<&'a T> {
    let mut ordered: Vec<(&'a T, f32, f64, u32)> = candidates
        .iter()
        .map(|&(ent, d2_f32, d2_f64)| (ent, d2_f32, d2_f64, guid_of(ent)))
        .collect();
    // Stable sort on `f32` 3D squared distance preserves spatial-bucket order on `f32` ties.
    ordered.sort_by(|a, b| a.1.total_cmp(&b.1));

    let mut best: Option<(&'a T, f64, u32)> = None;
    for (ent, _, d2_f64, guid) in ordered {
        let is_closer = match best {
            None => true,
            Some((_, best_d2, best_guid)) => {
                if (d2_f64 - best_d2).abs() > 1e-6_f64 {
                    d2_f64 < best_d2
                } else {
                    guid < best_guid
                }
            }
        };
        if is_closer {
            best = Some((ent, d2_f64, guid));
        }
    }
    best.map(|(ent, _, _)| ent)
}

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
    pub y: f32,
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
    pub y: f32,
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

    /// Strictly client-witnessed map state projection (`F-004`): gates tiles by
    /// `MapExplorer::is_tile_seeable` AND gates every POI by:
    /// 1. `MapExplorer::is_tile_seeable(tx, ty)` (revealed minimap tile),
    /// 2. horizontal distance `<= vision_range.min(PLAYER_REVEAL_RADIUS)` from `player_pos`, AND
    /// 3. `ZeroCheatView::can_see_point(lights, player_pos, pos)` (light-gated visibility).
    ///
    /// Guarantees that standalone callers (such as `dst-sim-cli mapunet-trial` without a full Lua
    /// host) NEVER emit distant or unlit world POIs merely because a tile is marked revealed.
    pub fn collect_witnessed_map_state(
        map: &WorldMap,
        roads: &RoadManager,
        explorer: &MapExplorer,
        lights: &LightWorld,
        player_pos: Vec3,
        vision_range: f32,
        all_world_pois: &[(Vec3, &str)],
    ) -> (Vec<ClientRevealedTile>, Vec<ClientWitnessedPoi>) {
        let (revealed, _) = Self::collect_fog_gated_map_state(map, roads, explorer, &[]);
        let max_r = vision_range.clamp(0.0, PLAYER_REVEAL_RADIUS);
        let max_r2 = max_r * max_r;
        let mut seen: BTreeSet<(u16, u16, String)> = BTreeSet::new();
        for &(pos, prefab) in all_world_pois {
            if prefab.is_empty() {
                continue;
            }
            let dx = pos.x - player_pos.x;
            let dz = pos.z - player_pos.z;
            if dx * dx + dz * dz > max_r2 {
                continue;
            }
            if !Self::can_see_point(lights, player_pos, pos) {
                continue;
            }
            let (tx, ty) = map.point_to_tile_xy(pos.x, pos.z);
            if explorer.is_tile_seeable(tx, ty) {
                seen.insert((tx as u16, ty as u16, prefab.to_string()));
            }
        }
        let witnessed = seen
            .into_iter()
            .map(|(tx, ty, prefab)| ClientWitnessedPoi { tx, ty, prefab })
            .collect();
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
            m.can_see = Self::can_see_point(lights, ppos, tpos);
            let restricted = m
                .tags
                .iter()
                .any(|t| t.eq_ignore_ascii_case("noattack") || t.eq_ignore_ascii_case("invisible"));
            m.can_attack = m.can_see && !m.is_dead && !restricted;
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
            h.can_see = Self::can_see_point(lights, ppos, Vec3::new(h.x, h.y, h.z));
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
    /// `combat_lua_runtime.lua` priority: `(targeting || attacking, hostile, dist, guid)`
    /// and excluding `"minotaur"` (which is handled exclusively by `ag_v2`).
    pub fn combat_v2_mob_slots(&self) -> Vec<Guid> {
        self.sorted_combat_v2_mobs()
            .into_iter()
            .map(|(m, _)| m.guid)
            .collect()
    }

    /// Returns canonical `combat_v2` sorted visible loot GUIDs (up to 8 slots), matching
    /// `combat_lua_runtime.lua` priority: `(kind_id, dist, guid)` (including GUID-deduplicated
    /// `kind == 13` dropped-gear hazards redirected to loot, `F-118`).
    pub fn combat_v2_loot_slots(&self) -> Vec<Guid> {
        self.sorted_combat_v2_loot()
            .into_iter()
            .map(|c| c.guid)
            .collect()
    }

    /// Canonical entity attackability check enforcing `noattack` and `invisible` tag exclusions
    /// matching sibling `combat_lua_runtime.lua:2191-2195` (`F-014`).
    pub fn is_entity_attackable(ent: &ClientEntitySnap) -> bool {
        entity_can_attack_canonical(ent)
    }

    /// Returns `true` when Wilson is alive, non-ghost, and eligible to perform item-use verbs
    /// (`!busy`, not crafting `build_pre`/`build_loop`, and `!attacking`), shared identically by
    /// `CombatV2ObsTracker`, `AgV2ObsTracker`, and `latency.rs` (`F-013`).
    #[inline]
    pub fn can_use_item(&self) -> bool {
        let p = &self.player;
        let p_crafting = p.anim == "build_pre" || p.anim == "build_loop";
        p.alive && !p.is_ghost && !p.busy && !p_crafting && !p.attacking
    }

    /// Returns canonical `(has_carried_lantern, carried_lantern_pct)` normalized consistently
    /// across `resolve_refuelable_lantern`, `CombatV2ObsTracker`, `AgV2ObsTracker`,
    /// `to_combat_frame_json`, and `to_ag_frame_json` (`F-013`).
    #[inline]
    pub fn carried_lantern_state(&self) -> (bool, f32) {
        let p = &self.player;
        let hands = p.hands.as_deref().unwrap_or("");
        let has_carried = p.inv.has_lantern_carried || hands == "lantern";
        let carried_pct = if hands == "lantern" && p.inv.lantern_pct <= 0.0 {
            p.hands_pct.clamp(0.0, 1.0)
        } else {
            p.inv.lantern_pct.clamp(0.0, 1.0)
        };
        (has_carried, carried_pct)
    }

    /// Complete shared lantern refuel eligibility helper (`F-013`), used identically by
    /// `CombatV2ObsTracker`, `AgV2ObsTracker`, `try_translate_combat_action`, and
    /// `try_translate_ag_action` so legality masks and RPC dispatch NEVER disagree.
    ///
    /// Enforces item-use eligibility (`can_use_item()`) and lightbulb availability (`bulb_cnt > 0`),
    /// then resolves:
    /// - `Some(None)` if a carried (equipped or stowed) lantern needs fuel (`< 0.995`),
    /// - `Some(Some(guid))` if an eligible landed, visible, lit ground lantern within
    ///   `max_ground_dist` needs fuel (`radius > min_ground_radius` and `0.015 <= gl_pct < 0.995`),
    ///   checking either the primary (nearest landed visible) lantern (`primary_only = true`, AG)
    ///   or any eligible landed visible lantern (`primary_only = false`, Combat),
    /// - `None` if item use is blocked, no bulbs are carried, or no eligible lantern needs fuel.
    pub fn resolve_refuelable_lantern(
        &self,
        max_ground_dist: f64,
        min_ground_radius: f64,
        primary_only: bool,
    ) -> Option<Option<Guid>> {
        let p = &self.player;
        if !self.can_use_item() || p.inv.bulb_cnt == 0 {
            return None;
        }
        let (has_carried, carried_pct) = self.carried_lantern_state();
        if has_carried && f64::from(carried_pct) < 0.995_f64 {
            return Some(None);
        }

        // F-013: Use exact `f64` coordinate widening & Euclidean distance matching Lua IEEE-754
        // doubles (`lua_policy.rs:117`, `ag_lua_runtime.lua:1870-1878,2297`) so boundary values
        // like `3.2f32` (`3.2000000476837158 > 3.2`) never disagree across Rust and Lua.
        let px = f64::from(p.x);
        let pz = f64::from(p.z);
        let mut landed_lanterns: Vec<(&ClientHazardSnap, f64)> = self
            .hazards
            .iter()
            .filter(|h| h.can_see && h.prefab == "lantern" && h.is_active_or_landed)
            .map(|h| {
                let dx = f64::from(h.x) - px;
                let dz = f64::from(h.z) - pz;
                (h, (dx * dx + dz * dz).sqrt())
            })
            .collect();
        landed_lanterns.sort_by(|(a, da), (b, db)| {
            let rda = (da * 1e6 + 0.5).floor() as i64;
            let rdb = (db * 1e6 + 0.5).floor() as i64;
            rda.cmp(&rdb).then_with(|| a.guid.0.cmp(&b.guid.0))
        });

        let p_center = Vec3::new(p.x, 0.0, p.z);
        let r35_sq = 3.5_f32 * 3.5_f32;
        let needs_fuel = |h: &ClientHazardSnap, d: f64| -> bool {
            let gl_r = f64::from(h.radius);
            let d2_f32 = Vec3::new(h.x, h.y, h.z).dist_sq(p_center);
            if d2_f32 > r35_sq || d > max_ground_dist || gl_r <= min_ground_radius {
                return false;
            }
            let gl_pct = ((gl_r - 3.0_f64) / 2.0_f64).clamp(0.0, 1.0);
            (0.015_f64..0.995_f64).contains(&gl_pct)
        };

        if primary_only {
            self.ag_primary_ground_lantern()
                .and_then(|(h, d, prim_vis)| (prim_vis && needs_fuel(h, d)).then_some(Some(h.guid)))
        } else {
            landed_lanterns
                .into_iter()
                .find(|&(h, d)| needs_fuel(h, d))
                .map(|(h, _)| Some(h.guid))
        }
    }

    /// Canonical AG primary ground lantern (`obs[147..150]` & primary refuel candidate),
    /// returning `(lantern, dist_xz, prim_is_vis)` matching `ag_lua_runtime.lua:1931-1953,2195-2222`
    /// while separating observable light emission/position from interaction eligibility (`F-107`).
    ///
    /// Visible emitting lanterns with `is_active_or_landed == false` (such as bridge-generated
    /// elevated lanterns with `y > 0.5` from `sim_bridge.rs`) or lanterns inside `<= 3.2u` XZ yet
    /// outside the `3.5u` 3D `FindEntities` sphere remain observable for lighting and fallback
    /// position while reporting `vis_inter = false` so pickup/refuel stay disabled identically.
    pub(crate) fn ag_primary_ground_lantern(&self) -> Option<(&ClientHazardSnap, f64, bool)> {
        let p = &self.player;
        let px = f64::from(p.x);
        let pz = f64::from(p.z);
        let p_center = Vec3::new(p.x, 0.0, p.z);
        let r35_sq = 3.5_f32 * 3.5_f32;
        let mut lanterns: Vec<(&ClientHazardSnap, f64, bool)> = self
            .hazards
            .iter()
            .filter(|h| {
                h.can_see
                    && h.prefab == "lantern"
                    && (h.is_active_or_landed || (h.is_light_source && h.radius > 0.0))
            })
            .map(|h| {
                let dx = f64::from(h.x) - px;
                let dz = f64::from(h.z) - pz;
                let d = (dx * dx + dz * dz).sqrt();
                let d2_3d = Vec3::new(h.x, h.y, h.z).dist_sq(p_center);
                let vis_inter = h.is_active_or_landed && !(d <= 3.2_f64 && d2_3d > r35_sq);
                (h, d, vis_inter)
            })
            .collect();
        lanterns.sort_by(|(a, da, _), (b, db, _)| {
            let rda = (da * 1e6 + 0.5).floor() as i64;
            let rdb = (db * 1e6 + 0.5).floor() as i64;
            rda.cmp(&rdb).then_with(|| a.guid.0.cmp(&b.guid.0))
        });
        lanterns
            .iter()
            .copied()
            .find(|&(_, _, vis)| vis)
            .or_else(|| lanterns.first().copied())
    }

    /// Canonical `combat_v2` attack eligibility predicate shared by the encoder verb mask and
    /// `try_translate_combat_action` (`F-011`, `F-014`).
    pub fn is_combat_v2_attack_eligible(&self, target_guid: Guid) -> bool {
        let p = &self.player;
        if !p.alive || p.is_ghost {
            return false;
        }
        let p_crafting = p.anim == "build_pre" || p.anim == "build_loop";
        if p.busy || p_crafting {
            return false;
        }
        self.sorted_combat_v2_mobs()
            .into_iter()
            .any(|(m, _)| {
                if m.guid != target_guid || !entity_can_attack_canonical(m) {
                    return false;
                }
                let sp_id = combat_species_id(&m.prefab, &m.tags, p.sanity);
                sp_id != 24
            })
    }

    /// Canonical `combat_v2` loot pickup eligibility predicate shared by the encoder verb mask and
    /// `try_translate_combat_action` (`F-011`, `F-014`, `F-118`).
    ///
    /// Requires the item to be in the canonical top-8 visible candidate set (including `kind == 13`
    /// dropped-gear hazards redirected into GUID-deduplicated loot), within `<= 8.0u`,
    /// an eligible dropped-gear kind (`kind == 0`), player not busy/attacking, and `free_slots > 0`.
    pub fn is_combat_v2_loot_pickup_eligible(&self, loot_guid: Guid) -> bool {
        let p = &self.player;
        if !p.alive || p.is_ghost {
            return false;
        }
        let p_crafting = p.anim == "build_pre" || p.anim == "build_loop";
        if p.busy || p_crafting || p.attacking || p.inv.free_slots == 0 {
            return false;
        }
        self.sorted_combat_v2_loot()
            .into_iter()
            .any(|c| c.guid == loot_guid && c.dist <= 8.0_f64 && c.kind == 0)
    }

    /// Resolves `(guid, x, z)` for a canonical `combat_v2` pickup target (covering both `view.loot`
    /// and `kind == 13` dropped-gear hazards redirected into Combat loot, `F-118`).
    pub fn resolve_combat_v2_loot_target(&self, loot_guid: Guid) -> Option<(Guid, f32, f32)> {
        self.sorted_combat_v2_loot()
            .into_iter()
            .find(|c| c.guid == loot_guid)
            .map(|c| (c.guid, c.x, c.z))
    }

    /// Canonical visible Ancient Guardian (`minotaur`) within the `48.0u` `f32` 3D
    /// `FindEntities` query sphere (`d2_f32 <= 48.0^2`) and `48.0u` `f64` XZ cutoff (`F-104`,
    /// `F-105`), shared across [`AgV2ObsTracker`], [`ZeroCheatView::to_ag_frame_json`], and
    /// [`ZeroCheatView::resolve_ag_attack_target`] (preferring attackable living Guardians first,
    /// then non-attackable living, then dead Guardians for death-state obs, all via
    /// `select_nearest_with_d2_tiebreak`).
    pub(crate) fn visible_ag_guardian(&self) -> Option<&ClientEntitySnap> {
        let p = &self.player;
        let p_center = Vec3::new(p.x, 0.0, p.z);
        let r32_sq = 48.0_f32 * 48.0_f32;
        let mut attackable_living: Vec<(&ClientEntitySnap, f32, f64)> = Vec::new();
        let mut other_living: Vec<(&ClientEntitySnap, f32, f64)> = Vec::new();
        let mut dead: Vec<(&ClientEntitySnap, f32, f64)> = Vec::new();
        for m in self
            .mobs
            .iter()
            .filter(|m| m.prefab == "minotaur" && m.can_see)
        {
            let d2_f32 = Vec3::new(m.x, m.y, m.z).dist_sq(p_center);
            let d2_f64 = dist_sq_xz_f64(m.x, m.z, p.x, p.z);
            if d2_f32 <= r32_sq && d2_f64.sqrt() <= 48.0_f64 {
                if m.is_dead {
                    dead.push((m, d2_f32, d2_f64));
                } else if entity_can_attack_canonical(m) {
                    attackable_living.push((m, d2_f32, d2_f64));
                } else {
                    other_living.push((m, d2_f32, d2_f64));
                }
            }
        }
        select_nearest_with_d2_tiebreak(&attackable_living, |m| m.guid.0)
            .or_else(|| select_nearest_with_d2_tiebreak(&other_living, |m| m.guid.0))
            .or_else(|| select_nearest_with_d2_tiebreak(&dead, |m| m.guid.0))
    }

    /// Canonical `ag_v2` visible shadows (`<= 30.0u` 3D & XZ) and `spider_dropper` mobs
    /// (`<= 30.0u` 3D & XZ, deduplicated across `shadows` and `mobs`), computed in exact `f64`
    /// and sorted stably by distance only (`F-012`, `F-098`, `F-101`, `F-105`).
    ///
    /// Preserves stable distance-only ordering matching `to_ag_frame_json` and sibling
    /// `ag_lua_runtime.lua:1717-1723,2119-2125`, while enforcing the `30.0u` 3D `FindEntities`
    /// sphere shared with [`ZeroCheatView::resolve_ag_attack_target`].
    pub(crate) fn ag_visible_shadows_and_spiders(
        &self,
    ) -> (RankedEntityList<'_>, RankedEntityList<'_>) {
        let p = &self.player;
        let p_center = Vec3::new(p.x, 0.0, p.z);
        let r32_sq = 30.0_f32 * 30.0_f32;
        let mut sh_recs: Vec<(&ClientEntitySnap, f64)> = Vec::new();
        let mut spdr_recs: Vec<(&ClientEntitySnap, f64)> = Vec::new();
        for s in self.shadows.iter().filter(|s| s.can_see && !s.is_dead) {
            let d2_f32 = Vec3::new(s.x, s.y, s.z).dist_sq(p_center);
            let d = dist_xz_f64(s.x, s.z, p.x, p.z);
            if d2_f32 > r32_sq || d > 30.0_f64 {
                continue;
            }
            if s.prefab == "spider_dropper" {
                spdr_recs.push((s, d));
            } else if matches!(
                s.prefab.as_str(),
                "crawlinghorror"
                    | "terrorbeak"
                    | "ruinsnightmare"
                    | "crawlingnightmare"
                    | "nightmarebeak"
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
                let d2_f32 = Vec3::new(m.x, m.y, m.z).dist_sq(p_center);
                let d = dist_xz_f64(m.x, m.z, p.x, p.z);
                if d2_f32 <= r32_sq && d <= 30.0_f64 {
                    spdr_recs.push((m, d));
                }
            }
        }
        // F-101: Stable distance-only sort matching `ag_lua_runtime.lua:1717-1723,2119-2125`.
        sh_recs.sort_by(|(_, da), (_, db)| da.total_cmp(db));
        spdr_recs.sort_by(|(_, da), (_, db)| da.total_cmp(db));
        (sh_recs, spdr_recs)
    }

    /// Resolves the canonical AG attack target for verbs `1` (`ATTACK_AG`), `2` (`ATTACK_BEAK`),
    /// `3` (`ATTACK_CRAWLER`), and `16` (`ATTACK_SPIDER`) enforcing BOTH the simulator
    /// `SpatialHash::find_entities` 3D `f32` query-radius check (`d2_f32 <= r_3d^2`, `48u`
    /// Guardian / `30u` shadows & spiders) and the `f64` XZ cutoff (`F-098`, `F-100`, `F-104`),
    /// then selecting the winner via `ag_host.lua:219-223,599-610`'s sequential `1e-6` rule.
    pub fn resolve_ag_attack_target(&self, verb: u8) -> Option<&ClientEntitySnap> {
        let p = &self.player;
        let p_center = Vec3::new(p.x, 0.0, p.z);
        match verb {
            1 => {
                let r32_sq = 48.0_f32 * 48.0_f32;
                let candidates: Vec<(&ClientEntitySnap, f32, f64)> = self
                    .mobs
                    .iter()
                    .filter(|m| {
                        m.can_see
                            && !m.is_dead
                            && m.prefab == "minotaur"
                            && entity_can_attack_canonical(m)
                    })
                    .filter_map(|m| {
                        let d2_f32 = Vec3::new(m.x, m.y, m.z).dist_sq(p_center);
                        let d2_f64 = dist_sq_xz_f64(m.x, m.z, p.x, p.z);
                        (d2_f32 <= r32_sq && d2_f64.sqrt() <= 48.0_f64)
                            .then_some((m, d2_f32, d2_f64))
                    })
                    .collect();
                select_nearest_with_d2_tiebreak(&candidates, |m| m.guid.0)
            }
            2 => {
                let r32_sq = 30.0_f32 * 30.0_f32;
                let candidates: Vec<(&ClientEntitySnap, f32, f64)> = self
                    .shadows
                    .iter()
                    .filter(|s| {
                        s.can_see
                            && !s.is_dead
                            && entity_can_attack_canonical(s)
                            && matches!(
                                s.prefab.as_str(),
                                "terrorbeak" | "ruinsnightmare" | "nightmarebeak"
                            )
                    })
                    .filter_map(|s| {
                        let d2_f32 = Vec3::new(s.x, s.y, s.z).dist_sq(p_center);
                        let d2_f64 = dist_sq_xz_f64(s.x, s.z, p.x, p.z);
                        (d2_f32 <= r32_sq && d2_f64.sqrt() <= 30.0_f64)
                            .then_some((s, d2_f32, d2_f64))
                    })
                    .collect();
                select_nearest_with_d2_tiebreak(&candidates, |s| s.guid.0)
            }
            3 => {
                let r32_sq = 30.0_f32 * 30.0_f32;
                let candidates: Vec<(&ClientEntitySnap, f32, f64)> = self
                    .shadows
                    .iter()
                    .filter(|s| {
                        s.can_see
                            && !s.is_dead
                            && entity_can_attack_canonical(s)
                            && matches!(s.prefab.as_str(), "crawlinghorror" | "crawlingnightmare")
                    })
                    .filter_map(|s| {
                        let d2_f32 = Vec3::new(s.x, s.y, s.z).dist_sq(p_center);
                        let d2_f64 = dist_sq_xz_f64(s.x, s.z, p.x, p.z);
                        (d2_f32 <= r32_sq && d2_f64.sqrt() <= 30.0_f64)
                            .then_some((s, d2_f32, d2_f64))
                    })
                    .collect();
                select_nearest_with_d2_tiebreak(&candidates, |s| s.guid.0)
            }
            16 => {
                let r32_sq = 30.0_f32 * 30.0_f32;
                let mut seen: HashSet<Guid> = HashSet::new();
                let candidates: Vec<(&ClientEntitySnap, f32, f64)> = self
                    .shadows
                    .iter()
                    .chain(self.mobs.iter())
                    .filter(|s| {
                        s.can_see
                            && !s.is_dead
                            && s.prefab == "spider_dropper"
                            && entity_can_attack_canonical(s)
                            && seen.insert(s.guid)
                    })
                    .filter_map(|s| {
                        let d2_f32 = Vec3::new(s.x, s.y, s.z).dist_sq(p_center);
                        let d2_f64 = dist_sq_xz_f64(s.x, s.z, p.x, p.z);
                        (d2_f32 <= r32_sq && d2_f64.sqrt() <= 30.0_f64)
                            .then_some((s, d2_f32, d2_f64))
                    })
                    .collect();
                select_nearest_with_d2_tiebreak(&candidates, |s| s.guid.0)
            }
            _ => None,
        }
    }

    /// Resolves the nearest visible pickupable ground hazard (`lantern` or `torch`) enforcing BOTH
    /// `SpatialHash::find_entities` 3D `f32` radius (`d2_f32 <= query_radius_3d^2`) and the `f64`
    /// XZ cutoff (`<= max_dist_xz`), ordered in 3D `FindEntities` sequence with `ag_host.lua`
    /// `1e-6` squared-distance sequential tie-break (`F-098`, `F-100`).
    pub fn resolve_pickup_hazard(
        &self,
        prefab: &str,
        max_dist_xz: f64,
        query_radius_3d: f32,
        require_landed: bool,
    ) -> Option<&ClientHazardSnap> {
        let p = &self.player;
        let p_center = Vec3::new(p.x, 0.0, p.z);
        let r32_sq = query_radius_3d * query_radius_3d;
        let candidates: Vec<(&ClientHazardSnap, f32, f64)> = self
            .hazards
            .iter()
            .filter(|h| {
                h.can_see
                    && h.prefab == prefab
                    && (!require_landed || h.is_active_or_landed)
            })
            .filter_map(|h| {
                let d2_f32 = Vec3::new(h.x, h.y, h.z).dist_sq(p_center);
                let d2_f64 = dist_sq_xz_f64(h.x, h.z, p.x, p.z);
                (d2_f32 <= r32_sq && d2_f64.sqrt() <= max_dist_xz)
                    .then_some((h, d2_f32, d2_f64))
            })
            .collect();
        select_nearest_with_d2_tiebreak(&candidates, |h| h.guid.0)
    }

    /// Canonical top-4 encoded AG ground torches (`obs[156..172]`), returning
    /// `(torch, dist_xz, effective_landed)` applying sibling `ag_lua_runtime.lua:1074,1913-1918`
    /// `MAX_RT = 16` record cap in projection order BEFORE stable `f64` XZ distance sorting and
    /// 4-slot truncation (`ag_lua_runtime.lua:2094-2115`, `F-107`, `F-108`).
    ///
    /// Torches inside `<= 3.2u` XZ yet outside the `3.5u` 3D `FindEntities` sphere report
    /// `effective_landed = false` so observable light & position remain while pickup eligibility
    /// matches `resolve_ag_torch_pickup` and unmodified sibling Lua 1:1.
    pub(crate) fn ag_encoded_ground_torches(&self) -> Vec<(&ClientHazardSnap, f64, bool)> {
        const AG_MAX_RECORDED_TORCHES: usize = 16;
        let p = &self.player;
        let px_f64 = f64::from(p.x);
        let pz_f64 = f64::from(p.z);
        let p_center = Vec3::new(p.x, 0.0, p.z);
        let r35_sq = 3.5_f32 * 3.5_f32;
        let mut torches: Vec<(&ClientHazardSnap, f64, bool)> = self
            .hazards
            .iter()
            .filter(|h| h.can_see && h.prefab == "torch")
            .take(AG_MAX_RECORDED_TORCHES)
            .map(|h| {
                let dx = f64::from(h.x) - px_f64;
                let dz = f64::from(h.z) - pz_f64;
                let d = (dx * dx + dz * dz).sqrt();
                let d2_3d = Vec3::new(h.x, h.y, h.z).dist_sq(p_center);
                let eff_landed = h.is_active_or_landed && !(d <= 3.2_f64 && d2_3d > r35_sq);
                (h, d, eff_landed)
            })
            .collect();
        torches.sort_by(|(_, da, _), (_, db, _)| da.total_cmp(db));
        torches.truncate(4);
        torches
    }

    /// Resolves the canonical AG ground torch pickup target (`verb 15`) restricted strictly to
    /// the 4 encoded torch slots (`ag_lua_runtime.lua:2106-2111`, `F-108`) while preserving
    /// 3D `FindEntities` traversal order + `1e-6` sequential tie-breaking (`F-100`).
    pub fn resolve_ag_torch_pickup(&self) -> Option<&ClientHazardSnap> {
        let encoded = self.ag_encoded_ground_torches();
        let slot_guids: HashSet<Guid> = encoded.iter().map(|(h, _, _)| h.guid).collect();
        if slot_guids.is_empty() {
            return None;
        }
        let p = &self.player;
        let p_center = Vec3::new(p.x, 0.0, p.z);
        let r32_sq = 3.5_f32 * 3.5_f32;
        let candidates: Vec<(&ClientHazardSnap, f32, f64)> = self
            .hazards
            .iter()
            .filter(|h| {
                h.can_see
                    && h.prefab == "torch"
                    && h.is_active_or_landed
                    && slot_guids.contains(&h.guid)
            })
            .filter_map(|h| {
                let d2_f32 = Vec3::new(h.x, h.y, h.z).dist_sq(p_center);
                let d2_f64 = dist_sq_xz_f64(h.x, h.z, p.x, p.z);
                (d2_f32 <= r32_sq && d2_f64.sqrt() <= 3.2_f64).then_some((h, d2_f32, d2_f64))
            })
            .collect();
        select_nearest_with_d2_tiebreak(&candidates, |h| h.guid.0)
    }

    /// Resolves a visible `minotaurchest` within `<= 2.8u` (`f64` XZ) and `3.5u` (`f32` 3D query
    /// radius, matching `ag_host.lua:1166`) using the shared sequential selector (`F-098`, `F-100`).
    pub fn resolve_ag_chest(&self) -> Option<&ClientLootSnap> {
        let p = &self.player;
        let p_center = Vec3::new(p.x, 0.0, p.z);
        let r32_sq = 3.5_f32 * 3.5_f32;
        let candidates: Vec<(&ClientLootSnap, f32, f64)> = self
            .loot
            .iter()
            .filter(|l| l.can_see && l.prefab == "minotaurchest")
            .filter_map(|l| {
                let d2_f32 = Vec3::new(l.x, l.y, l.z).dist_sq(p_center);
                let d2_f64 = dist_sq_xz_f64(l.x, l.z, p.x, p.z);
                (d2_f32 <= r32_sq && d2_f64.sqrt() <= 2.8_f64).then_some((l, d2_f32, d2_f64))
            })
            .collect();
        select_nearest_with_d2_tiebreak(&candidates, |l| l.guid.0)
    }

    /// Canonical AG `minotaurchest` shared identically by [`AgV2ObsTracker`],
    /// [`ZeroCheatView::to_ag_frame_json`], and RPC verb `17` (`F-109`, `F-110`).
    ///
    /// Prefers an interactable chest via [`ZeroCheatView::resolve_ag_chest`]; otherwise selects
    /// the nearest visible chest (preserving visible elevated chest presence & coordinates
    /// independently of opening eligibility, which is gated separately via `resolve_ag_chest` and
    /// `can_open` in `to_ag_frame_json` / `install_ag_3d_chest_mask_gate`).
    pub(crate) fn canonical_ag_chest(&self) -> Option<&ClientLootSnap> {
        if let Some(ch) = self.resolve_ag_chest() {
            return Some(ch);
        }
        let p = &self.player;
        let p_center = Vec3::new(p.x, 0.0, p.z);
        let candidates: Vec<(&ClientLootSnap, f32, f64)> = self
            .loot
            .iter()
            .filter(|l| l.can_see && l.prefab == "minotaurchest")
            .map(|l| {
                let d2_f32 = Vec3::new(l.x, l.y, l.z).dist_sq(p_center);
                let d2_f64 = dist_sq_xz_f64(l.x, l.z, p.x, p.z);
                (l, d2_f32, d2_f64)
            })
            .collect();
        select_nearest_with_d2_tiebreak(&candidates, |l| l.guid.0)
    }

    /// Canonical `ag_v2` melee weapon resolution matching `ag_lua_runtime.lua::H.resolve_melee`
    /// across all 21 `MELEE_WEAPONS` in hands + stowed `inv.items` + summary counters (`F-012`).
    pub fn resolve_ag_melee(&self) -> (bool, f32) {
        let p = &self.player;
        let hands = p.hands.as_deref().unwrap_or("");
        if is_ag_melee_prefab(hands) {
            return (true, p.hands_pct.clamp(0.0, 1.0));
        }
        let mut best_pct: Option<f32> = None;
        for it in &p.inv.items {
            if is_ag_melee_prefab(&it.prefab) && it.pct > 0.0 {
                best_pct = Some(best_pct.map_or(it.pct, |b| b.max(it.pct)));
            }
        }
        if let Some(pct) = best_pct {
            return (true, pct.clamp(0.0, 1.0));
        }
        if p.inv.hambat_cnt > 0 {
            return (true, p.inv.hambat_pct.clamp(0.0, 1.0));
        }
        if p.inv.spear_cnt > 0 || p.inv.axe_cnt > 0 || p.inv.pickaxe_cnt > 0 {
            return (true, 1.0);
        }
        (false, 0.0)
    }

    /// Canonical `ag_v2` head+body armor accounting matching `ag_lua_runtime.lua::H.resolve_armor`
    /// across all 12 `ARMOR_HEAD` + 12 `ARMOR_BODY` prefabs (`F-012`).
    pub fn resolve_ag_armor(&self) -> (f32, u32) {
        let p = &self.player;
        let head_pref = p.head.as_deref();
        let head_is_armor_pct =
            head_pref.is_none() || head_pref.is_some_and(is_ag_head_armor_prefab);
        let head_pct = if head_is_armor_pct {
            p.head_pct.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let body_pref = p.body.as_deref();
        let body_is_armor = body_pref.is_some_and(is_ag_body_armor_prefab);
        let body_pct = if body_is_armor {
            p.body_pct.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let armor_pct = head_pct.max(body_pct).clamp(0.0, 1.0);

        let mut stowed_armor: u32 = 0;
        for it in &p.inv.items {
            if (is_ag_head_armor_prefab(&it.prefab) || is_ag_body_armor_prefab(&it.prefab))
                && it.pct > 0.0
            {
                stowed_armor = stowed_armor.saturating_add(it.count.max(1));
            }
        }
        if stowed_armor == 0 {
            stowed_armor = p.inv.hat_cnt.saturating_add(p.inv.armorwood_cnt);
        }
        let eq_armor = u32::from(head_pref.is_some_and(is_ag_head_armor_prefab))
            + u32::from(body_is_armor);
        (armor_pct, stowed_armor.saturating_add(eq_armor))
    }

    fn sorted_combat_v2_mobs(&self) -> Vec<(&ClientEntitySnap, f64)> {
        let p = &self.player;
        // F-092: Compute source-mob distances in exact `f64` matching Lua IEEE-754 doubles
        // (`combat_lua_runtime.lua:2161-2169`) before 32.0u cutoff and sorting.
        let mut recs: Vec<(&ClientEntitySnap, f64)> = self
            .mobs
            .iter()
            .filter(|m| m.can_see && !m.is_dead && m.prefab != "minotaur")
            .filter_map(|m| {
                let d = dist_xz_f64(m.x, m.z, p.x, p.z);
                (d <= 32.0_f64).then_some((m, d))
            })
            .collect();
        recs.sort_by(|(a, da), (b, db)| {
            let at = !(a.is_targeting_player || a.is_attacking);
            let bt = !(b.is_targeting_player || b.is_attacking);
            let ah = !a.is_hostile;
            let bh = !b.is_hostile;
            let rda = (da * 1e6 + 0.5).floor() as i64;
            let rdb = (db * 1e6 + 0.5).floor() as i64;
            at.cmp(&bt)
                .then_with(|| ah.cmp(&bh))
                .then_with(|| rda.cmp(&rdb))
                .then_with(|| a.guid.0.cmp(&b.guid.0))
        });
        recs.truncate(16);
        recs
    }

    /// Collects all GUID-deduplicated visible `combat_v2` loot candidates within `<= 32.0u`,
    /// merging `self.loot` followed by `kind == 13` (`DROPPED_GEAR_PREFABS`) hazards redirected
    /// to loot exactly matching `combat_lua_runtime.lua:2341-2348,2441-2517` (`F-118`).
    fn combat_v2_loot_candidates(&self) -> Vec<CombatLootCandidate<'_>> {
        let p = &self.player;
        let mut seen: HashSet<Guid> = HashSet::new();
        let mut recs: Vec<CombatLootCandidate<'_>> = Vec::new();
        for l in self.loot.iter().filter(|l| {
            l.can_see
                && l.prefab != "lantern"
                && l.prefab != "torch"
                && !is_live_animal_exclude(&l.prefab)
        }) {
            if seen.contains(&l.guid) {
                continue;
            }
            let d = dist_xz_f64(l.x, l.z, p.x, p.z);
            if d > 32.0_f64 {
                continue;
            }
            seen.insert(l.guid);
            recs.push(CombatLootCandidate {
                guid: l.guid,
                prefab: &l.prefab,
                x: l.x,
                z: l.z,
                kind: classify_combat_loot_kind(&l.prefab),
                dist: d,
            });
        }
        for h in self.hazards.iter().filter(|h| h.can_see) {
            if classify_combat_hazard(h).0 != 13 || is_live_animal_exclude(&h.prefab) {
                continue;
            }
            if seen.contains(&h.guid) {
                continue;
            }
            let d = dist_xz_f64(h.x, h.z, p.x, p.z);
            if d > 32.0_f64 {
                continue;
            }
            seen.insert(h.guid);
            recs.push(CombatLootCandidate {
                guid: h.guid,
                prefab: &h.prefab,
                x: h.x,
                z: h.z,
                kind: 0, // `copy_l.dropped_gear = true` -> `LOOT_DROPPED_GEAR` (kind 0)
                dist: d,
            });
        }
        recs
    }

    fn sorted_combat_v2_loot(&self) -> Vec<CombatLootCandidate<'_>> {
        let mut recs = self.combat_v2_loot_candidates();
        recs.sort_by(|a, b| {
            let rda = (a.dist * 1e6 + 0.5).floor() as i64;
            let rdb = (b.dist * 1e6 + 0.5).floor() as i64;
            a.kind
                .cmp(&b.kind)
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
                    "can_attack": entity_can_attack_canonical(m),
                })
            })
            .collect();

        // F-107: Align Combat ground lantern (`can_see`) & torch (`is_active_or_landed`) pickup /
        // refuel eligibility with the `3.5u` 3D `FindEntities` sphere while preserving light
        // emission (`is_light_source` / `lights_rays`) and hazard position tokens in sibling Lua.
        let p_center = Vec3::new(p.x, 0.0, p.z);
        let r35_sq = 3.5_f32 * 3.5_f32;
        let hazards: Vec<Value> = self
            .hazards
            .iter()
            .filter(|h| h.can_see)
            .map(|h| {
                let d_xz = dist_xz_f64(h.x, h.z, p.x, p.z);
                let d2_3d = Vec3::new(h.x, h.y, h.z).dist_sq(p_center);
                let elevated_out_of_3d = d_xz <= 3.5_f64 && d2_3d > r35_sq;
                let lua_can_see = !(h.prefab == "lantern" && elevated_out_of_3d);
                let lua_active_or_landed =
                    h.is_active_or_landed && !(h.prefab == "torch" && elevated_out_of_3d);
                let lua_interactable = h.is_interactable
                    && !((h.prefab == "lantern" || h.prefab == "torch") && elevated_out_of_3d);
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
                    "is_active_or_landed": lua_active_or_landed,
                    "is_interactable": lua_interactable,
                    "is_destructible": h.is_destructible,
                    "can_see": lua_can_see,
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

        let needs_light =
            self.world.is_caves || (self.world.phase == "night" && !self.world.is_fullmoon);
        let clr16_norm: [f32; 16] = std::array::from_fn(|i| (self.clr16[i] / 20.0).clamp(0.0, 1.0));
        let web_ray = if p.on_web { 0.0f32 } else { 1.0f32 };
        let lit_ray = if !needs_light || p.in_light { 1.0f32 } else { 0.0f32 };
        let mut rays16_flat = Vec::with_capacity(64);
        for &c in &clr16_norm {
            rays16_flat.push(c);
            rays16_flat.push(web_ray);
            rays16_flat.push(lit_ray);
            rays16_flat.push(0.0f32);
        }

        let world_val = json!({
            "shard": self.world.shard,
            "is_caves": self.world.is_caves,
            "phase": self.world.phase,
            "nightmare_phase": self.world.nightmare_phase,
            "full_moon": self.world.is_fullmoon,
            "needs_light": needs_light,
        });
        let (has_carried_lantern, carried_lantern_pct) = self.carried_lantern_state();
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
            "has_lantern_carried": has_carried_lantern,
            "lantern_pct": carried_lantern_pct,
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
            "rays16": rays16_flat,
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
        // F-006 & F-105: Exclude invisible (`can_see == false`) and out-of-48u-3D-sphere Guardians
        // (`ag_host.lua:389`) before serialization so Lua, native mask, and RPC verb 1 agree 100%.
        let p_center = Vec3::new(p.x, 0.0, p.z);
        let ag_val = self
            .visible_ag_guardian()
            .map(|m| {
                // F-014: Unmodified `ag_lua_runtime.lua:2232-2238` inspects `ag.can_see` ONLY to
                // gate `ATTACK_AG` (`vm[2]`), while encoding `obs[37..59]` directly from `ag.x/z`.
                // Binding `can_see` to `entity_can_attack_canonical(m)` keeps a visible
                // `noattack`/`invisible` Guardian present in `obs[37..59]` while disabling
                // `ATTACK_AG` identically across Lua, native verb masks, and RPC translation.
                let can_attack_ag = entity_can_attack_canonical(m);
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
                    "can_see": can_attack_ag,
                    "can_hit": can_attack_ag,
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

        // F-012, F-014, F-105: Serialize visible non-dead shadows AND `spider_dropper` mobs within
        // the `30u` 3D query sphere (deduplicated by GUID) matching native encoder & RPC 1:1.
        let r30_sq = 30.0_f32 * 30.0_f32;
        let mut seen_shadow_guids: HashSet<Guid> = HashSet::new();
        let mut shadows: Vec<Value> = Vec::new();
        let shadow_iter = self
            .shadows
            .iter()
            .filter(|s| {
                s.can_see
                    && !s.is_dead
                    && Vec3::new(s.x, s.y, s.z).dist_sq(p_center) <= r30_sq
            })
            .chain(self.mobs.iter().filter(|m| {
                m.can_see
                    && !m.is_dead
                    && m.prefab == "spider_dropper"
                    && Vec3::new(m.x, m.y, m.z).dist_sq(p_center) <= r30_sq
            }));
        for s in shadow_iter {
            if !seen_shadow_guids.insert(s.guid) {
                continue;
            }
            shadows.push(json!({
                "id": s.guid.0.to_string(),
                "prefab": s.prefab,
                "x": s.x,
                "z": s.z,
                "rot": s.rot_rad.to_degrees(),
                "anim": s.anim,
                "frame": s.anim_frame,
                "atk": s.is_attacking,
                "can_see": s.can_see,
                "can_hit": entity_can_attack_canonical(s),
            }));
        }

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

        // F-013, F-107 & F-114: Preserve visible emitting elevated/unlanded lanterns (`is_light_source`
        // && `radius > 0`) alongside landed lanterns in `lights` while gating interaction via
        // `vis = is_active_or_landed && !(d_xz <= 3.2 && d2_3d > 3.5^2)` (and `landed` for torches).
        // For unlit torches (`!is_light_source || radius <= 0`), project sub-threshold sentinel
        // `r = 1e-6` (> 0.0 so `ag_lua_runtime.lua:1911` does NOT substitute the 5.0u fallback,
        // and <= 0.25 so `H.can_see_point:453` `best_amb > 0.25` NEVER triggers phantom light at
        // any point in R^2) while preserving torch obs slots (`obs[156..172]`) and verb 15 pickup.
        const AG_UNLIT_TORCH_NO_FALLBACK_RADIUS: f32 = 1e-6;
        let r35_sq = 3.5_f32 * 3.5_f32;
        let lights: Vec<Value> = self
            .hazards
            .iter()
            .filter(|h| {
                h.can_see
                    && (h.prefab != "lantern"
                        || h.is_active_or_landed
                        || (h.is_light_source && h.radius > 0.0))
                    && (h.is_light_source
                        || h.prefab == "lantern"
                        || h.prefab == "torch"
                        || h.prefab.starts_with("flower_cave"))
            })
            .map(|h| {
                let d_xz = dist_xz_f64(h.x, h.z, p.x, p.z);
                let d2_3d = Vec3::new(h.x, h.y, h.z).dist_sq(p_center);
                let elevated_out_of_3d = d_xz <= 3.2_f64 && d2_3d > r35_sq;
                let lua_vis = if h.prefab == "lantern" {
                    h.is_active_or_landed && !elevated_out_of_3d
                } else {
                    true
                };
                let lua_landed =
                    h.is_active_or_landed && !(h.prefab == "torch" && elevated_out_of_3d);
                let lua_r = if h.prefab == "torch" {
                    if h.is_light_source && h.radius > 0.0 {
                        h.radius
                    } else {
                        AG_UNLIT_TORCH_NO_FALLBACK_RADIUS
                    }
                } else {
                    h.radius
                };
                json!({
                    "id": h.guid.0.to_string(),
                    "prefab": h.prefab,
                    "x": h.x,
                    "z": h.z,
                    "r": lua_r,
                    "vis": lua_vis,
                    "landed": lua_landed,
                })
            })
            .collect();

        // F-109 & F-110: Emit the single canonical AG `minotaurchest` first before non-chest loot
        // preserving observable coordinates even when elevated (`can_open = false` gates verb 17
        // in `AgLuaPolicy` via `install_ag_3d_chest_mask_gate` without erasing `obs[190..193]`).
        let mut loot: Vec<Value> = Vec::new();
        if let Some(ch) = self.canonical_ag_chest() {
            let can_open = self.resolve_ag_chest().is_some_and(|c| c.guid == ch.guid);
            loot.push(json!({
                "id": ch.guid.0.to_string(),
                "prefab": ch.prefab,
                "x": ch.x,
                "z": ch.z,
                "can_open": can_open,
            }));
        }
        for l in self
            .loot
            .iter()
            .filter(|l| l.can_see && l.prefab != "minotaurchest")
        {
            loot.push(json!({
                "id": l.guid.0.to_string(),
                "prefab": l.prefab,
                "x": l.x,
                "z": l.z,
            }));
        }

        let dropperwebs: Vec<Value> = self
            .hazards
            .iter()
            .filter(|h| h.can_see && h.prefab == "dropperweb")
            .map(|h| {
                json!({
                    "id": h.guid.0.to_string(),
                    "x": h.x,
                    "z": h.z,
                })
            })
            .collect();

        let clr8_norm: [f32; 8] = std::array::from_fn(|i| (self.clr8[i] / 20.0).clamp(0.0, 1.0));
        let (has_melee, melee_pct) = self.resolve_ag_melee();
        let (_armor_pct, armor_cnt) = self.resolve_ag_armor();
        let (has_carried_lantern, carried_lantern_pct) = self.carried_lantern_state();
        let rope_cnt: u32 = p
            .inv
            .items
            .iter()
            .filter(|it| it.prefab == "rope")
            .map(|it| it.count.max(1))
            .sum();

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
            "has_lantern": has_carried_lantern,
            "lantern_pct": carried_lantern_pct,
            "head": p.head,
            "head_pct": p.head_pct,
            "body": p.body,
            "body_pct": p.body_pct,
            "hats": p.inv.hat_cnt + u32::from(p.head.as_deref() == Some("footballhat")),
            "armor_cnt": armor_cnt,
            "torch_cnt": p.inv.torch_cnt,
            "glow_cnt": p.inv.glow_cnt,
            "blue_cnt": p.inv.quick_heal_cnt,
            "bulb_cnt": p.inv.bulb_cnt,
            "grass_cnt": p.inv.grass_cnt,
            "twigs_cnt": p.inv.twigs_cnt,
            "skin_cnt": p.inv.skin_cnt,
            "rope_cnt": rope_cnt,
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
            "dropperwebs": dropperwebs,
            "rpcs": rpcs,
        })
    }

    /// Canonical zero-Lua `combat_v2` (965-float + 17 move + 44 verb mask) encoder matching
    /// sibling `dst-mcp/mod/scripts/dst_mcp/combat_lua_runtime.lua` (`0xa80246017155474f`) 1:1
    /// (`F-006`, `F-011`, `F-013`).
    ///
    /// Canonical zero-Lua `combat_v2` (965-float + 17 move + 44 verb mask) single-frame encoder
    /// delegating to [`CombatV2ObsTracker`] (`0xa80246017155474f`, `F-006`, `F-011`, `F-013`).
    ///
    /// For multi-frame episodes, use a persistent [`CombatV2ObsTracker`] (as [`crate::SimPool`]
    /// does) so per-episode timers (`swing_elapsed`, `dark_elapsed`, mob `state_elapsed`,
    /// `secs_since_last_attack`, hazard `age_secs`, loot `age_s`) advance canonically.
    pub fn encode_combat_v2(
        &self,
        out_obs: &mut [f32; COMBAT_V2_OBS_DIM],
        out_move_mask: &mut [u8; COMBAT_V2_MOVE_ACTIONS],
        out_verb_mask: &mut [u8; COMBAT_V2_VERB_ACTIONS],
    ) {
        CombatV2ObsTracker::default().encode_frame(self, out_obs, out_move_mask, out_verb_mask);
    }

    /// Canonical zero-Lua `ag_v2` (196-float + 17 move + 18 verb mask) single-frame encoder
    /// delegating to [`AgV2ObsTracker`] (`0x14506574103c945d`, `F-006`, `F-012`).
    ///
    /// For multi-frame episodes, use a persistent [`AgV2ObsTracker`] (as [`crate::SimPool`]
    /// does) so Guardian animation timers, Phase-2 1.00s leap-lock coordinates (`obs[56..=58]`),
    /// and shadow attack timers advance canonically.
    pub fn encode_ag_v2(
        &self,
        out_obs: &mut [f32; AG_V2_OBS_DIM],
        out_move_mask: &mut [u8; AG_V2_MOVE_ACTIONS],
        out_verb_mask: &mut [u8; AG_V2_VERB_ACTIONS],
    ) {
        AgV2ObsTracker::default().encode_frame(self, out_obs, out_move_mask, out_verb_mask);
    }
}

/// Stateful per-episode `combat_v2` (965D / 17m / 44v) observation encoder matching sibling
/// `dst-mcp/mod/scripts/dst_mcp/combat_lua_runtime.lua::create_encoder` (`0xa80246017155474f`)
/// across consecutive frames (`F-011`).
///
/// Tracks per-episode history strictly from client-observable [`ZeroCheatView`] snapshots:
/// - Wilson `swing_elapsed` (`obs[11]`), `dark_elapsed` (`obs[20]`), `glow_rem` (`obs[18]`),
///   and `icehound` death chill (`obs[25]`).
/// - Per-mob unified animation elapsed time (`obs[b + 26]`) and rising-edge
///   `secs_since_last_attack` (`obs[b + 32]`).
/// - Derived hazards (`rook_lane_*` charge corridors and burning slurtle/snurtle `burn_shell_*`)
///   plus per-hazard `age_secs` (`obs[b + 12]`).
/// - Per-loot `contested_by_mob` (`obs[b + 8]`), `edible_by_mobs` (`obs[b + 9]`),
///   `in_fire_danger` (`obs[b + 10]`), and `age_s` (`obs[b + 11]`).
#[derive(Clone, Debug)]
pub struct CombatV2ObsTracker {
    prev_t: Option<f32>,
    prev_attacking: bool,
    swing_elapsed: f32,
    dark_elapsed: f32,
    glow_rem: f32,
    cold_chill_until_t: f32,
    prev_icehounds: HashMap<Guid, (f32, f32)>,
    mob_anim_state: HashMap<Guid, (u8, f32)>,
    mob_last_attack_secs: HashMap<Guid, f32>,
    mob_prev_in_attack: HashMap<Guid, bool>,
    haz_first_seen: HashMap<String, f32>,
    loot_first_seen: HashMap<Guid, f32>,
}

impl Default for CombatV2ObsTracker {
    fn default() -> Self {
        Self {
            prev_t: None,
            prev_attacking: false,
            swing_elapsed: 0.0,
            dark_elapsed: 0.0,
            glow_rem: 0.0,
            cold_chill_until_t: -99.0,
            prev_icehounds: HashMap::new(),
            mob_anim_state: HashMap::new(),
            mob_last_attack_secs: HashMap::new(),
            mob_prev_in_attack: HashMap::new(),
            haz_first_seen: HashMap::new(),
            loot_first_seen: HashMap::new(),
        }
    }
}

impl CombatV2ObsTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Encodes one strictly client-observable frame into canonical `combat_v2` buffers and
    /// advances per-episode history (`F-006`, `F-011`, `F-013`).
    pub fn encode_frame(
        &mut self,
        view: &ZeroCheatView,
        out_obs: &mut [f32; COMBAT_V2_OBS_DIM],
        out_move_mask: &mut [u8; COMBAT_V2_MOVE_ACTIONS],
        out_verb_mask: &mut [u8; COMBAT_V2_VERB_ACTIONS],
    ) {
        out_obs.fill(0.0);
        out_move_mask.fill(0);
        out_verb_mask.fill(0);

        let p = &view.player;
        let t = view.world.sim_t;
        let dt = self.prev_t.map_or(0.10, |pt| (t - pt).max(0.0));
        let alive = p.alive && !p.is_ghost;
        if !alive {
            self.prev_t = Some(t);
            return;
        }

        if self.glow_rem > 0.0 {
            self.glow_rem = (self.glow_rem - dt).max(0.0);
        }
        self.glow_rem = self.glow_rem.max(p.glow_rem.max(0.0));

        if p.attacking {
            self.swing_elapsed = if self.prev_attacking {
                self.swing_elapsed + dt
            } else {
                0.0
            };
        } else {
            self.swing_elapsed = 0.0;
        }
        self.prev_attacking = p.attacking;

        if p.in_light {
            self.dark_elapsed = 0.0;
        } else {
            self.dark_elapsed = (self.dark_elapsed + dt).min(10.0);
        }

        out_move_mask.fill(1);
        out_verb_mask[combat_verb::NONE as usize] = 1;

        let hands = p.hands.as_deref().unwrap_or("");
        let head = p.head.as_deref().unwrap_or("");
        let body = p.body.as_deref().unwrap_or("");

        let slurper_on_head = head == "slurper" || head.starts_with("bat_boss");
        let wearing_backpack = matches!(
            body,
            "backpack" | "piggyback" | "krampus_sack" | "icepack" | "seedpouch" | "spicepack"
        );
        let head_insulated = !slurper_on_head && head == "eyebrellahat";
        let body_insulated = !wearing_backpack && body == "raincoat";
        let is_insulated = head_insulated || body_insulated;
        let wearing_yellowamulet = !wearing_backpack && !body_insulated && body == "yellowamulet";

        let raw_head_pct = if slurper_on_head || head_insulated {
            0.0
        } else {
            p.head_pct
        };
        let raw_body_pct = if wearing_backpack || wearing_yellowamulet || body_insulated {
            0.0
        } else {
            p.body_pct
        };

        let (eq_dmg, eq_upct, eq_hits, w_spd, eq_ign, eq_san_d, w_role, eq_range) =
            combat_weapon_stats(hands, p.hands_pct);
        let head_abs = if raw_head_pct > 0.0 {
            combat_head_armor_absorb(head)
        } else {
            0.0
        };
        let (body_abs_raw, body_spd) = combat_body_armor_stats(body);
        let body_abs = if raw_body_pct > 0.0 { body_abs_raw } else { 0.0 };
        let head_dur_pct = if head_abs > 0.0 {
            raw_head_pct.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let body_dur_pct = if body_abs > 0.0 {
            raw_body_pct.clamp(0.0, 1.0)
        } else {
            0.0
        };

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
            view.world.is_caves || (view.world.phase == "night" && !view.world.is_fullmoon);
        let p_crafting = p.anim == "build_pre" || p.anim == "build_loop";
        let p_busy = p.busy || p_crafting;
        let p_electrocuted = p.electrocuted
            || matches!(
                p.anim.as_str(),
                "shock" | "shock_pst" | "shock_to_stun" | "electrocute"
            );
        let p_frozen =
            p.frozen || matches!(p.anim.as_str(), "frozen" | "frozen_loop_pst");
        let p_flinching =
            p.anim == "hit" || p.anim == "hit_darkness" || p_electrocuted || p_frozen;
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

        // Track dead or vanished nearby icehounds (`sp_id == 12`) for cold chill duration (`obs[25]`).
        let mut cur_icehounds: HashMap<Guid, (f32, f32)> = HashMap::new();
        for m in view.mobs.iter().filter(|m| m.can_see && m.prefab != "minotaur") {
            let sp_id = combat_species_id(&m.prefab, &m.tags, p.sanity);
            if sp_id == 12 {
                let dist = dist_xz_f64(m.x, m.z, p.x, p.z);
                if m.is_dead {
                    if dist <= 4.0_f64 {
                        self.cold_chill_until_t = self.cold_chill_until_t.max(t + 3.0);
                    }
                } else {
                    cur_icehounds.insert(m.guid, (m.x, m.z));
                }
            }
        }
        for (old_g, &(ox, oz)) in &self.prev_icehounds {
            if !cur_icehounds.contains_key(old_g) && dist_xz_f64(ox, oz, p.x, p.z) <= 4.0_f64 {
                self.cold_chill_until_t = self.cold_chill_until_t.max(t + 3.0);
            }
        }
        self.prev_icehounds = cur_icehounds;
        let in_cold_chill = p_frozen || (t <= self.cold_chill_until_t);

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
        out_obs[11] = (self.swing_elapsed / 0.5).clamp(0.0, 1.0);
        out_obs[12] = f32::from(p_flinching);
        out_obs[13] = f32::from(p_crafting);
        out_obs[14] = f32::from(p.on_road);
        out_obs[15] = f32::from(p.on_web);
        out_obs[16] = f32::from(p.in_light);
        out_obs[17] = p.light_val.clamp(0.0, 1.0);
        out_obs[18] = (self.glow_rem / 60.0).clamp(0.0, 4.0);
        out_obs[19] = f32::from(needs_light);
        out_obs[20] = (self.dark_elapsed / 10.0).clamp(0.0, 1.0);
        out_obs[21] = f32::from(p.fire_dmg);
        out_obs[22] = p.wet_pct.clamp(0.0, 1.0);
        out_obs[23] = f32::from(p_electrocuted || p_frozen);
        out_obs[24] = f32::from(carrying_meat);
        out_obs[25] = f32::from(in_cold_chill);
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
        let (has_lantern, lantern_pct) = view.carried_lantern_state();
        out_obs[53] = f32::from(has_lantern);
        out_obs[54] = lantern_pct;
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

        // Block 3: mob_tokens[16, 33] (85..613) — visible non-dead non-minotaur mobs only, ZERO mob HP!
        // Update per-mob history for EVERY visible non-dead non-minotaur mob within 32u first
        // (matching `combat_lua_runtime.lua` lines 2158..2263).
        let mut seen_mob_guids: HashSet<Guid> = HashSet::new();
        for m in view
            .mobs
            .iter()
            .filter(|m| m.can_see && !m.is_dead && m.prefab != "minotaur")
        {
            let dist = dist_xz_f64(m.x, m.z, p.x, p.z);
            if dist > 32.0_f64 {
                continue;
            }
            seen_mob_guids.insert(m.guid);
            let sp_id = combat_species_id(&m.prefab, &m.tags, p.sanity);
            let u_anim = combat_unified_anim(&m.anim, sp_id, m.is_sleeping, &m.tags);
            match self.mob_anim_state.get(&m.guid) {
                Some(&(prev_u, _)) if prev_u == u_anim => {}
                _ => {
                    self.mob_anim_state.insert(m.guid, (u_anim, t));
                }
            }
            let in_obs_atk = m.is_attacking || u_anim == 2 || u_anim == 3;
            let secs_since_last_atk = match self.mob_last_attack_secs.get(&m.guid).copied() {
                None => {
                    if in_obs_atk {
                        0.0
                    } else {
                        12.0
                    }
                }
                Some(prev_secs) => {
                    let prev_in = self.mob_prev_in_attack.get(&m.guid).copied().unwrap_or(false);
                    if in_obs_atk && !prev_in {
                        0.0
                    } else {
                        (prev_secs + dt).min(12.0)
                    }
                }
            };
            self.mob_last_attack_secs.insert(m.guid, secs_since_last_atk);
            self.mob_prev_in_attack.insert(m.guid, in_obs_atk);
        }
        self.mob_anim_state.retain(|g, _| seen_mob_guids.contains(g));
        self.mob_last_attack_secs
            .retain(|g, _| seen_mob_guids.contains(g));
        self.mob_prev_in_attack
            .retain(|g, _| seen_mob_guids.contains(g));

        struct CombatHazardEntry {
            id: String,
            kid: u8,
            tier: u8,
            x: f64,
            z: f64,
            dist: f64,
            within_pickup_3d: bool,
            vx: f32,
            vz: f32,
            radius: f32,
            is_damaging: bool,
            is_light_source: bool,
            is_active_or_landed: bool,
            can_see: bool,
            is_destructible: bool,
        }

        let px_f64 = f64::from(p.x);
        let pz_f64 = f64::from(p.z);
        let sorted_mobs = view.sorted_combat_v2_mobs();
        let mut any_panflute_target = false;
        let mut top_mob_meta: Vec<(&ClientEntitySnap, u8)> = Vec::with_capacity(sorted_mobs.len());
        let mut derived_hazards: Vec<CombatHazardEntry> = Vec::new();

        for (slot, &(m, dist)) in sorted_mobs.iter().enumerate() {
            let b = 85 + slot * 33;
            let sp_id = combat_species_id(&m.prefab, &m.tags, p.sanity);
            top_mob_meta.push((m, sp_id));
            let u_anim = combat_unified_anim(&m.anim, sp_id, m.is_sleeping, &m.tags);
            // F-087: Compute mob heading and projected rook charge lane coordinates in exact `f64`
            // matching sibling `combat_lua_runtime.lua:2180-2181,2287-2293,2335-2358` so 32.0u
            // boundary lanes never round past 32.0 before range filtering.
            let m_rot_f64 = -f64::from(m.rot_rad.to_degrees()).to_radians();
            let (fcos_f64, fsin_f64) = (m_rot_f64.cos(), m_rot_f64.sin());
            let (fcos, fsin) = (fcos_f64 as f32, fsin_f64 as f32);
            let fdot = if dist > 1e-4_f64 {
                (((px_f64 - f64::from(m.x)) * fcos_f64 + (pz_f64 - f64::from(m.z)) * fsin_f64)
                    / dist)
                    .clamp(-1.0, 1.0) as f32
            } else {
                1.0
            };
            let in_melee = dist <= (f64::from(eq_range) + f64::from(m.phys_radius) + 0.1_f64);
            let state_elapsed = self
                .mob_anim_state
                .get(&m.guid)
                .map(|&(_, start_t)| (t - start_t).max(0.0))
                .unwrap_or(0.0);
            let secs_since_last_atk = self
                .mob_last_attack_secs
                .get(&m.guid)
                .copied()
                .unwrap_or(12.0);
            let has_tag = |tag: &str| m.tags.iter().any(|x| x.eq_ignore_ascii_case(tag));
            let is_sleeping = m.is_sleeping || has_tag("sleeping");
            let is_burning = m.is_burning || has_tag("fire");
            let can_attack_mob = entity_can_attack_canonical(m);
            let is_variant = ((sp_id == 21 || sp_id == 22) && has_tag("shell"))
                || (sp_id == 14 && has_tag("scarytoprey"))
                || (sp_id == 6 && (has_tag("scarytoprey") || m.is_hostile))
                || matches!(sp_id, 8 | 20 | 27 | 29 | 31 | 41)
                || m.prefab == "mermguard";

            if !is_sleeping && dist <= 15.0_f64 && is_panflute_susceptible(sp_id, &m.tags) {
                any_panflute_target = true;
            }

            // Synthesize canonical derived hazards (`combat_lua_runtime.lua` lines 2278..2295).
            if (sp_id == 30 || sp_id == 31) && (u_anim == 2 || u_anim == 3) {
                let hx_f64 = f64::from(m.x) + 6.0_f64 * fcos_f64;
                let hz_f64 = f64::from(m.z) + 6.0_f64 * fsin_f64;
                let hdx = hx_f64 - px_f64;
                let hdz = hz_f64 - pz_f64;
                let hdist = (hdx * hdx + hdz * hdz).sqrt();
                if hdist <= 32.0_f64 {
                    derived_hazards.push(CombatHazardEntry {
                        id: format!("rook_lane_{}", m.guid.0),
                        kid: 5,
                        tier: 0,
                        x: hx_f64,
                        z: hz_f64,
                        dist: hdist,
                        within_pickup_3d: false,
                        vx: (16.0_f64 * fcos_f64) as f32,
                        vz: (16.0_f64 * fsin_f64) as f32,
                        radius: 2.5,
                        is_damaging: true,
                        is_light_source: false,
                        is_active_or_landed: u_anim == 3,
                        can_see: true,
                        is_destructible: false,
                    });
                }
            }
            let mx_f64 = f64::from(m.x);
            let mz_f64 = f64::from(m.z);
            let mdx_f64 = mx_f64 - px_f64;
            let mdz_f64 = mz_f64 - pz_f64;
            let mdist_f64 = (mdx_f64 * mdx_f64 + mdz_f64 * mdz_f64).sqrt();
            if (sp_id == 21 || sp_id == 22) && is_burning && mdist_f64 <= 32.0_f64 {
                derived_hazards.push(CombatHazardEntry {
                    id: format!("burn_shell_{}", m.guid.0),
                    kid: 6,
                    tier: 1,
                    x: mx_f64,
                    z: mz_f64,
                    dist: mdist_f64,
                    within_pickup_3d: false,
                    vx: m.vx,
                    vz: m.vz,
                    radius: 3.0,
                    is_damaging: true,
                    is_light_source: true,
                    is_active_or_landed: true,
                    can_see: true,
                    is_destructible: false,
                });
            }

            out_obs[b] = 1.0;
            out_obs[b + 1] = sp_id as f32;
            out_obs[b + 2] = ((mx_f64 - px_f64) / 25.0_f64) as f32;
            out_obs[b + 3] = ((mz_f64 - pz_f64) / 25.0_f64) as f32;
            out_obs[b + 4] = (dist / 25.0_f64) as f32;
            out_obs[b + 5] = (m.vx / 18.0).clamp(-1.0, 1.0);
            out_obs[b + 6] = (m.vz / 18.0).clamp(-1.0, 1.0);
            out_obs[b + 7] = fcos;
            out_obs[b + 8] = fsin;
            out_obs[b + 9] = fdot;
            out_obs[b + 10] = m.phys_radius / 2.5;
            out_obs[b + 11] = 0.0; // is_goal_target
            out_obs[b + 12] = f32::from(m.is_targeting_player);
            out_obs[b + 13] = f32::from(m.is_hostile);
            out_obs[b + 14] = f32::from(can_attack_mob);
            out_obs[b + 15] = 1.0; // can_see (pre-filtered!)
            out_obs[b + 16 + (u_anim.min(9) as usize)] = 1.0;
            out_obs[b + 26] = (state_elapsed / 4.0).clamp(0.0, 2.0);
            out_obs[b + 27] = f32::from(m.is_attacking);
            out_obs[b + 28] = f32::from(is_burning);
            out_obs[b + 29] = f32::from(is_sleeping);
            out_obs[b + 30] = f32::from(is_variant);
            out_obs[b + 31] = f32::from(in_melee);
            out_obs[b + 32] = (secs_since_last_atk / 6.0).clamp(0.0, 2.0);
            if !p_busy && can_attack_mob && sp_id != 24 {
                out_verb_mask[COMBAT_V2_ATTACK_SLOT_OFFSET + slot] = 1;
            }
        }

        // Block 4: hazard_tokens[12, 16] (613..805) — visible + derived hazards with tracked age!
        // F-083: Keep `CombatHazardEntry.dist` in exact `f64` through sorting and threshold checks
        // (`<= 3.5_f64`) matching Lua IEEE-754 doubles, narrowing to `f32` only for `out_obs`.
        let p_center_3d = Vec3::new(p.x, 0.0, p.z);
        let r35_sq = 3.5_f32 * 3.5_f32;
        let mut haz_recs: Vec<CombatHazardEntry> = Vec::new();
        for h in view.hazards.iter().filter(|h| h.can_see) {
            let dx = f64::from(h.x) - px_f64;
            let dz = f64::from(h.z) - pz_f64;
            let d_f64 = (dx * dx + dz * dz).sqrt();
            let (kid, tier, eff_radius, eff_dmg, eff_light_raw, eff_dest) =
                classify_combat_hazard(h);
            // F-118: `kind == 13` (`DROPPED_GEAR_PREFABS`) redirects into GUID-deduplicated
            // Combat loot candidates without emitting a hazard token (`combat_lua_runtime.lua:2341-2348`).
            if kid == 13 {
                continue;
            }
            if kid == 12 && d_f64 > 18.0_f64 {
                continue;
            }
            if matches!(kid, 14..=16) && d_f64 > 14.0_f64 {
                continue;
            }
            if d_f64 > 32.0_f64 {
                continue;
            }
            let is_light = if kid == 10 {
                h.is_active_or_landed && f64::from(eff_radius) > 0.2_f64
            } else {
                eff_light_raw
            };
            let within_pickup_3d = Vec3::new(h.x, h.y, h.z).dist_sq(p_center_3d) <= r35_sq;
            let elevated_out_of_3d = d_f64 <= 3.5_f64 && !within_pickup_3d;
            let eff_can_see = !(kid == 10 && elevated_out_of_3d);
            let eff_active_or_landed = h.is_active_or_landed && !(kid == 11 && elevated_out_of_3d);
            haz_recs.push(CombatHazardEntry {
                id: h.guid.0.to_string(),
                kid,
                tier,
                x: f64::from(h.x),
                z: f64::from(h.z),
                dist: d_f64,
                within_pickup_3d,
                vx: h.vx,
                vz: h.vz,
                radius: eff_radius,
                is_damaging: eff_dmg,
                is_light_source: is_light,
                is_active_or_landed: eff_active_or_landed,
                can_see: eff_can_see,
                is_destructible: eff_dest,
            });
        }
        haz_recs.extend(derived_hazards);

        let mut seen_haz_ids: HashSet<String> = HashSet::with_capacity(haz_recs.len());
        let mut fire_positions: Vec<(f64, f64)> = Vec::new();
        let mut has_ground_lantern_any = false;

        for h in &haz_recs {
            seen_haz_ids.insert(h.id.clone());
            self.haz_first_seen.entry(h.id.clone()).or_insert(t);
            if h.kid == 6 {
                fire_positions.push((h.x, h.z));
            } else if h.kid == 10 {
                has_ground_lantern_any = true;
            }
        }
        // F-105: Share exact 3D + XZ pickup eligibility with `resolve_pickup_hazard`.
        let near_vis_lantern = view
            .resolve_pickup_hazard("lantern", 3.5_f64, 3.5_f32, false)
            .is_some();
        let near_vis_torch = view
            .resolve_pickup_hazard("torch", 3.5_f64, 3.5_f32, true)
            .is_some();
        self.haz_first_seen.retain(|k, _| seen_haz_ids.contains(k));

        haz_recs.sort_by(|a, b| {
            let rda = (a.dist * 1e6 + 0.5).floor() as i64;
            let rdb = (b.dist * 1e6 + 0.5).floor() as i64;
            a.tier
                .cmp(&b.tier)
                .then_with(|| rda.cmp(&rdb))
                .then_with(|| combat_guid_cmp(&a.id, &b.id))
        });
        haz_recs.truncate(12);

        for (slot, h) in haz_recs.iter().enumerate() {
            let b = 613 + slot * 16;
            let is_inter = h.within_pickup_3d
                && h.dist <= 3.5_f64
                && (h.kid == 10 || (h.kid == 11 && h.is_active_or_landed));
            let age_secs = self
                .haz_first_seen
                .get(&h.id)
                .map(|&fs| (t - fs).max(0.0))
                .unwrap_or(0.0);
            out_obs[b] = 1.0;
            out_obs[b + 1] = h.kid as f32;
            out_obs[b + 2] = ((h.x - px_f64) / 25.0_f64) as f32;
            out_obs[b + 3] = ((h.z - pz_f64) / 25.0_f64) as f32;
            out_obs[b + 4] = (h.dist / 25.0_f64) as f32;
            out_obs[b + 5] = (h.vx / 30.0).clamp(-1.0, 1.0);
            out_obs[b + 6] = (h.vz / 30.0).clamp(-1.0, 1.0);
            out_obs[b + 7] = (h.radius / 10.0).clamp(0.0, 2.0);
            out_obs[b + 8] = f32::from(h.is_damaging);
            out_obs[b + 9] = f32::from(h.is_light_source);
            out_obs[b + 10] = f32::from(is_inter);
            out_obs[b + 11] = f32::from(h.is_active_or_landed);
            out_obs[b + 12] = (age_secs / 5.0).clamp(0.0, 2.0);
            out_obs[b + 13] = f32::from(h.can_see);
            out_obs[b + 14] = f32::from(h.is_destructible);
            out_obs[b + 15] = 0.0;
        }

        // Block 5: loot_tokens[8, 12] (805..901) — visible + redirected dropped-gear loot
        // with GUID deduplication, contested/edible/fire/age (`F-118`)!
        let mut all_loot = view.combat_v2_loot_candidates();
        let mut seen_loot_guids: HashSet<Guid> = HashSet::with_capacity(all_loot.len());
        let mut wanted_loot_rem = 0u32;
        for l in &all_loot {
            seen_loot_guids.insert(l.guid);
            self.loot_first_seen.entry(l.guid).or_insert(t);
            if l.kind <= 2 {
                wanted_loot_rem += 1;
            }
        }
        self.loot_first_seen.retain(|g, _| seen_loot_guids.contains(g));

        all_loot.sort_by(|a, b| {
            let rda = (a.dist * 1e6 + 0.5).floor() as i64;
            let rdb = (b.dist * 1e6 + 0.5).floor() as i64;
            a.kind
                .cmp(&b.kind)
                .then_with(|| rda.cmp(&rdb))
                .then_with(|| a.guid.0.cmp(&b.guid.0))
        });
        all_loot.truncate(8);

        let can_inst = !p_busy;
        let can_item = !p_busy && !p.attacking;
        for (slot, l) in all_loot.iter().enumerate() {
            let is_urgent = l.kind == 1;
            let is_wanted = l.kind <= 2;
            let can_pickup_now = l.dist <= 8.0_f64 && p.inv.free_slots > 0;
            let meat_edible = is_meat_aggro_prefab(l.prefab);
            let edible = meat_edible || is_mob_edible_prefab(l.prefab);
            let mut contested = false;
            for &(m, sp) in &top_mob_meta {
                if m.is_sleeping {
                    continue;
                }
                let md = dist_xz_f64(m.x, m.z, l.x, l.z);
                if (sp == 24 && !m.is_targeting_player && md <= 10.0_f64)
                    || (sp == 7 && edible && md <= 10.0_f64)
                    || (sp == 9 && edible && !m.is_targeting_player && md <= 10.0_f64)
                    || (sp <= 4 && meat_edible && !m.is_targeting_player && md <= 10.0_f64)
                    || ((10..=12).contains(&sp)
                        && meat_edible
                        && !m.is_targeting_player
                        && md <= 30.0_f64)
                {
                    contested = true;
                    break;
                }
            }
            let lx_f64 = f64::from(l.x);
            let lz_f64 = f64::from(l.z);
            let in_fire = fire_positions.iter().any(|&(fx, fz)| {
                let dfx = fx - lx_f64;
                let dfz = fz - lz_f64;
                (dfx * dfx + dfz * dfz).sqrt() <= 3.5_f64
            });
            let age_s = self
                .loot_first_seen
                .get(&l.guid)
                .map(|&fs| (t - fs).max(0.0))
                .unwrap_or(0.0);

            let b = 805 + slot * 12;
            out_obs[b] = 1.0;
            out_obs[b + 1] = l.kind as f32;
            out_obs[b + 2] = ((lx_f64 - px_f64) / 25.0_f64) as f32;
            out_obs[b + 3] = ((lz_f64 - pz_f64) / 25.0_f64) as f32;
            out_obs[b + 4] = (l.dist / 25.0_f64) as f32;
            out_obs[b + 5] = f32::from(is_urgent);
            out_obs[b + 6] = f32::from(is_wanted);
            out_obs[b + 7] = f32::from(can_pickup_now);
            out_obs[b + 8] = f32::from(contested);
            out_obs[b + 9] = f32::from(edible);
            out_obs[b + 10] = f32::from(in_fire);
            out_obs[b + 11] = (age_s / 10.0).clamp(0.0, 2.0);
            if can_item && can_pickup_now && l.kind == 0 {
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
        for (i, &c16) in view.clr16.iter().enumerate() {
            let b = 901 + i * 4;
            out_obs[b] = (c16 / 20.0).clamp(0.0, 1.0);
            out_obs[b + 1] = if p.on_web { 0.0 } else { 1.0 };
            out_obs[b + 2] = if !needs_light || p.in_light { 1.0 } else { 0.0 };
            out_obs[b + 3] = 0.0;
        }

        // Exact canonical utility verb legality mask (`combat_lua_runtime.lua` lines 2690..2806)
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
        if can_inst && has_lantern && lantern_pct > 0.0 && hands != "lantern" {
            out_verb_mask[combat_verb::EQUIP_LANTERN as usize] = 1;
        }
        if can_inst && p.inv.torch_cnt > 0 && hands != "torch" {
            out_verb_mask[combat_verb::EQUIP_TORCH as usize] = 1;
        }
        if can_inst && has_lantern && lantern_pct > 0.0 && !has_ground_lantern_any {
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
        if view.resolve_refuelable_lantern(3.5, 0.2, false).is_some() {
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

        self.prev_t = Some(t);
    }
}

/// Stateful per-episode `ag_v2` (196D / 17m / 18v) observation encoder matching sibling
/// `dst-mcp/mod/scripts/dst_mcp/ag_lua_runtime.lua::create_encoder` (`0x14506574103c945d`)
/// across consecutive frames (`F-012`).
///
/// Tracks per-episode history strictly from client-observable [`ZeroCheatView`] snapshots:
/// - Guardian animation transitions with unified continuity for `stun_loop|stun_hit` and
///   `atk_pre|paw_loop` (`obs[56] = min(ag_el / 10.0, 2.0)`).
/// - Phase-2 leap target lock at `jump_atk_pre` elapsed `>= 1.00s` (2.0u relative overshoot held
///   across `jump_atk_loop`, `obs[57..=58]`).
/// - Per-shadow attack elapsed timers (`obs[base + 6] = min(atk_el / 2.0, 2.0)`).
/// - Full 21-weapon melee and 12-head + 12-body armor equipment accounting (`obs[14, 16, 17]`).
#[derive(Clone, Debug, Default)]
pub struct AgV2ObsTracker {
    prev_t: Option<f32>,
    prev_tick: Option<u64>,
    prev_px: Option<f32>,
    prev_pz: Option<f32>,
    prev_ag_x: Option<f32>,
    prev_ag_z: Option<f32>,
    last_pvx: f32,
    last_pvz: f32,
    last_ag_vx: f32,
    last_ag_vz: f32,
    prev_ag_anim: String,
    ag_anim_start_t: Option<f32>,
    leap_locked: bool,
    leap_tx: f32,
    leap_tz: f32,
    shadow_atk_start: HashMap<Guid, f32>,
}

impl AgV2ObsTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Encodes one strictly client-observable frame into canonical `ag_v2` buffers and advances
    /// Guardian/shadow per-episode timers and finite-difference velocities (`F-006`, `F-012`).
    ///
    /// Re-encoding the same delivered `(tick, sim_t)` frame is idempotent (`F-072`), preserving
    /// the previously derived finite-difference velocities instead of zeroing them.
    pub fn encode_frame(
        &mut self,
        view: &ZeroCheatView,
        out_obs: &mut [f32; AG_V2_OBS_DIM],
        out_move_mask: &mut [u8; AG_V2_MOVE_ACTIONS],
        out_verb_mask: &mut [u8; AG_V2_VERB_ACTIONS],
    ) {
        out_obs.fill(0.0);
        out_move_mask.fill(0);
        out_verb_mask.fill(0);

        let p = &view.player;
        let t = view.world.sim_t;
        let tick = view.world.tick;
        if self.ag_anim_start_t.is_none() {
            self.ag_anim_start_t = Some(t);
        }
        let same_delivered_frame = self.prev_t.is_some_and(|pt| (t - pt).abs() <= 1e-6)
            && self.prev_tick == Some(tick);
        let dt = self.prev_t.map_or(0.05, |pt| (t - pt).max(0.0));

        // F-012 & F-072: Compute player and Guardian velocities strictly via finite difference
        // from consecutive delivered positions (`ag_lua_runtime.lua:1350-1367`), while keeping
        // repeated encodings of the exact same delivered `(tick, sim_t)` frame idempotent.
        let (pvx, pvz) = if same_delivered_frame {
            (self.last_pvx, self.last_pvz)
        } else {
            let v = match (self.prev_px, self.prev_pz) {
                (Some(ppx), Some(ppz)) if dt > 1e-3 => (
                    ((p.x - ppx) / dt).clamp(-6.0, 6.0),
                    ((p.z - ppz) / dt).clamp(-6.0, 6.0),
                ),
                _ => (0.0, 0.0),
            };
            self.last_pvx = v.0;
            self.last_pvz = v.1;
            v
        };

        // Update Guardian animation elapsed & Phase-2 1.00s leap-lock state even if player dies.
        // F-105: Enforce the exact same `48u` 3D `FindEntities` sphere as `resolve_ag_attack_target(1)`
        // and `to_ag_frame_json` (`ag_host.lua:389`).
        let visible_ag = view.visible_ag_guardian();
        let (ag_vx, ag_vz) = if same_delivered_frame {
            if visible_ag.is_some() {
                (self.last_ag_vx, self.last_ag_vz)
            } else {
                (0.0, 0.0)
            }
        } else {
            let v = match (visible_ag, self.prev_ag_x, self.prev_ag_z) {
                (Some(ag), Some(pax), Some(paz)) if dt > 1e-3 => (
                    ((ag.x - pax) / dt).clamp(-18.0, 18.0),
                    ((ag.z - paz) / dt).clamp(-18.0, 18.0),
                ),
                _ => (0.0, 0.0),
            };
            self.last_ag_vx = v.0;
            self.last_ag_vz = v.1;
            v
        };

        let ag_anim = visible_ag.map(|m| m.anim.as_str()).unwrap_or("");
        let prev_aa = self.prev_ag_anim.as_str();
        let same_unified = ((ag_anim == "stun_loop" || ag_anim == "stun_hit")
            && (prev_aa == "stun_loop" || prev_aa == "stun_hit"))
            || ((ag_anim == "atk_pre" || ag_anim == "paw_loop")
                && (prev_aa == "atk_pre" || prev_aa == "paw_loop"));
        if ag_anim != prev_aa {
            if !same_unified {
                self.ag_anim_start_t = Some(t);
            }
            if ag_anim != "jump_atk_loop" {
                self.leap_locked = false;
            }
            self.prev_ag_anim = ag_anim.to_owned();
        }
        let ag_el = (t - self.ag_anim_start_t.unwrap_or(t)).max(0.0);
        if ag_anim == "jump_atk_pre" && ag_el >= 1.00 && !self.leap_locked {
            if let Some(ag) = visible_ag {
                self.leap_locked = true;
                let dx_l = p.x - ag.x;
                let dz_l = p.z - ag.z;
                let dl = dx_l.hypot(dz_l).max(0.1);
                self.leap_tx = p.x + (dx_l / dl) * 2.0;
                self.leap_tz = p.z + (dz_l / dl) * 2.0;
            }
        } else if ag_anim != "jump_atk_pre" && ag_anim != "jump_atk_loop" {
            self.leap_locked = false;
        }

        if !p.alive || p.is_ghost {
            if !same_delivered_frame {
                self.prev_px = Some(p.x);
                self.prev_pz = Some(p.z);
                self.prev_t = Some(t);
                self.prev_tick = Some(tick);
                if let Some(ag) = visible_ag {
                    self.prev_ag_x = Some(ag.x);
                    self.prev_ag_z = Some(ag.z);
                }
            }
            return;
        }
        out_move_mask.fill(1);
        out_verb_mask[0] = 1;

        let hands = p.hands.as_deref().unwrap_or("");
        let is_holding_melee = is_ag_melee_prefab(hands);
        let (has_melee, melee_pct) = view.resolve_ag_melee();
        let (armor_pct, armor_cnt) = view.resolve_ag_armor();
        let (has_carried_lantern, carried_lantern_pct) = view.carried_lantern_state();
        let p_crafting = p.anim == "build_pre" || p.anim == "build_loop";
        let p_busy = p.busy || p_crafting;

        // 1. Wilson ego (`0..36`)
        out_obs[0] = p.hp / 150.0;
        out_obs[1] = p.hunger / 150.0;
        out_obs[2] = p.sanity / 200.0;
        out_obs[3] = pvx / 6.0;
        out_obs[4] = pvz / 6.0;
        out_obs[5] = f32::from(p.moving);
        out_obs[6] = f32::from(p_busy);
        out_obs[7] = f32::from(p.attacking);
        out_obs[8] = f32::from(p.in_light);
        out_obs[9] = p.light_val.clamp(0.0, 1.0);
        out_obs[10] = (p.glow_rem.clamp(0.0, 240.0) / 60.0).clamp(0.0, 4.0);
        out_obs[11] = f32::from(is_holding_melee);
        out_obs[12] = f32::from(hands == "lantern");
        out_obs[13] = f32::from(hands == "torch");
        out_obs[14] = melee_pct;
        out_obs[15] = carried_lantern_pct;
        out_obs[16] = armor_pct;
        out_obs[17] = (armor_cnt as f32) / 4.0;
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
            out_obs[28 + i] = (view.clr8[i] / 20.0).clamp(0.0, 1.0);
        }

        // 2. Ancient Guardian (`36..59`, 23 floats) — STRICTLY visible within 48u 3D & XZ, ZERO HP!
        let can_attack = !p_busy;
        if let Some(ag) = visible_ag {
            let dx_f64 = f64::from(ag.x) - f64::from(p.x);
            let dz_f64 = f64::from(ag.z) - f64::from(p.z);
            let gd = (dx_f64 * dx_f64 + dz_f64 * dz_f64).sqrt();
            let ag_rot = -f64::from(ag.rot_rad.to_degrees()).to_radians();
            let is_p2 = ag.tags.iter().any(|t| t == "phase2" || t == "p2");
            let oh = if ag.is_dead {
                10
            } else {
                ag_anim_onehot_index(&ag.anim)
            };
            out_obs[36] = 1.0;
            out_obs[37] = (dx_f64 / 25.0_f64) as f32;
            out_obs[38] = (dz_f64 / 25.0_f64) as f32;
            out_obs[39] = (gd / 25.0_f64) as f32;
            out_obs[40] = ag_rot.cos() as f32;
            out_obs[41] = ag_rot.sin() as f32;
            out_obs[42] = ag_vx / 18.0;
            out_obs[43] = ag_vz / 18.0;
            out_obs[44] = f32::from(is_p2);
            out_obs[45 + oh] = 1.0;
            out_obs[56] = (ag_el / 10.0).min(2.0);
            if self.leap_locked && !ag.is_dead {
                out_obs[57] = (self.leap_tx - p.x) / 25.0;
                out_obs[58] = (self.leap_tz - p.z) / 25.0;
            }
        }
        out_verb_mask[1] = u8::from(can_attack && view.resolve_ag_attack_target(1).is_some());

        // 3. Pillars K=6 × 6 (`59..95`) — visible non-breaking only, sorted (falling first, dist)
        let mut pillar_recs: Vec<(&ClientEntitySnap, bool, bool, f64)> = view
            .pillars
            .iter()
            .filter(|pl| pl.can_see && !pl.anim.starts_with("break"))
            .map(|pl| {
                let perm = pl.prefab == "pillar_ruins";
                let falling = pl.y > 0.3 || pl.anim.starts_with("fall");
                let d = dist_xz_f64(pl.x, pl.z, p.x, p.z);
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
        // F-098: Reuse `ag_visible_shadows_and_spiders()` shared with `resolve_ag_attack_target`.
        let (sh_recs, spdr_recs) = view.ag_visible_shadows_and_spiders();
        let mut active_shadow_atks: HashSet<Guid> = HashSet::new();
        for &(s, _) in &sh_recs {
            if s.is_attacking {
                active_shadow_atks.insert(s.guid);
                self.shadow_atk_start.entry(s.guid).or_insert(t);
            }
        }
        self.shadow_atk_start
            .retain(|g, _| active_shadow_atks.contains(g));

        let mut has_vis_beak = false;
        let mut has_vis_crawler = false;
        for &(s, _) in &sh_recs {
            if entity_can_attack_canonical(s) {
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
            let atk_el = if sh.is_attacking {
                self.shadow_atk_start
                    .get(&sh.guid)
                    .map(|&st_t| (t - st_t).max(0.0))
                    .unwrap_or(0.0)
            } else {
                0.0
            };
            out_obs[base] = 1.0;
            out_obs[base + 1] = (sh.x - p.x) / 25.0;
            out_obs[base + 2] = (sh.z - p.z) / 25.0;
            out_obs[base + 3] = f32::from(sh.prefab == "terrorbeak" || sh.prefab == "nightmarebeak");
            out_obs[base + 4] = f32::from(sh.prefab == "ruinsnightmare");
            out_obs[base + 5] = f32::from(sh.is_attacking);
            out_obs[base + 6] = (atk_el / 2.0).min(2.0);
            out_obs[base + 7] = f32::from(entity_can_attack_canonical(sh));
            out_obs[base + 8] = (sd / 25.0_f64) as f32;
        }
        let has_vis_spider = spdr_recs.iter().any(|(s, _)| entity_can_attack_canonical(s));
        for (slot, &(sp, sd)) in spdr_recs.iter().take(3).enumerate() {
            let base = 172 + slot * 6;
            let s_rot = -f64::from(sp.rot_rad.to_degrees()).to_radians();
            let fdot = if sd > 1e-4_f64 {
                (((f64::from(p.x) - f64::from(sp.x)) * s_rot.cos()
                    + (f64::from(p.z) - f64::from(sp.z)) * s_rot.sin())
                    / sd)
                    .clamp(-1.0, 1.0) as f32
            } else {
                0.0
            };
            out_obs[base] = 1.0;
            out_obs[base + 1] = (sp.x - p.x) / 25.0;
            out_obs[base + 2] = (sp.z - p.z) / 25.0;
            out_obs[base + 3] = f32::from(sp.is_attacking);
            out_obs[base + 4] = fdot;
            out_obs[base + 5] = f32::from(entity_can_attack_canonical(sp));
        }

        // 5. Tentacles K=4 × 4 (`131..147`) — visible active only
        let mut te_recs: Vec<(&ClientEntitySnap, f64)> = view
            .tentacles
            .iter()
            .filter(|tn| tn.can_see && tn.anim != "breach_pst" && tn.anim != "atk_pst")
            .map(|tn| (tn, dist_xz_f64(tn.x, tn.z, p.x, p.z)))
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

        // 6. Lights (`147..156`): primary landed ground lantern (`147..150`) + 2 flower_cave* (`150..156`)
        let px_f64 = f64::from(p.x);
        let pz_f64 = f64::from(p.z);
        if let Some((l, _, _)) = view.ag_primary_ground_lantern() {
            out_obs[147] = 1.0;
            out_obs[148] = (l.x - p.x) / 25.0;
            out_obs[149] = (l.z - p.z) / 25.0;
        }
        let mut flowers: Vec<(&ClientHazardSnap, f64, f32)> = view
            .hazards
            .iter()
            .filter(|h| h.can_see && h.prefab.starts_with("flower_cave"))
            .filter_map(|h| {
                let vis_r = (h.radius * 0.75 - 0.5).max(0.0);
                let dx = f64::from(h.x) - px_f64;
                let dz = f64::from(h.z) - pz_f64;
                let d = (dx * dx + dz * dz).sqrt();
                (f64::from(vis_r) > 0.5_f64 && d <= 18.0_f64).then_some((h, d, vis_r))
            })
            .collect();
        flowers.sort_by(|(_, da, _), (_, db, _)| da.total_cmp(db));
        for (slot, &(fl, _, vis_r)) in flowers.iter().take(2).enumerate() {
            let base = 150 + slot * 3;
            out_obs[base] = (fl.x - p.x) / 25.0;
            out_obs[base + 1] = (fl.z - p.z) / 25.0;
            out_obs[base + 2] = vis_r / 10.0;
        }

        // 7. Ground torches K=4 × 4 (`156..172`) — F-107 & F-108: share top-4 encoded slots
        // with `resolve_ag_torch_pickup` and sibling `ag_lua_runtime.lua:2106-2115`.
        let encoded_torches = view.ag_encoded_ground_torches();
        for (slot, &(tc, _, eff_landed)) in encoded_torches.iter().enumerate() {
            let base = 156 + slot * 4;
            out_obs[base] = 1.0;
            out_obs[base + 1] = (tc.x - p.x) / 25.0;
            out_obs[base + 2] = (tc.z - p.z) / 25.0;
            out_obs[base + 3] = f32::from(eff_landed);
        }

        // 9. Arena objectives (`190..196`): canonical minotaurchest + dropperweb distance (`F-107`, `F-109`)
        let mut can_open_chest = false;
        if let Some(chest) = view.canonical_ag_chest() {
            let chest_clear = te_recs
                .iter()
                .all(|(tn, _)| dist_xz_f64(tn.x, tn.z, chest.x, chest.z) > 4.0_f64);
            out_obs[190] = 1.0;
            out_obs[191] = (chest.x - p.x) / 25.0;
            out_obs[192] = (chest.z - p.z) / 25.0;
            out_obs[193] = f32::from(chest_clear);
            if chest_clear && view.resolve_ag_chest().is_some_and(|c| c.guid == chest.guid) {
                can_open_chest = true;
            }
        }
        out_obs[194] = 1.0;
        let nearest_dweb = view
            .hazards
            .iter()
            .filter(|h| h.can_see && h.prefab == "dropperweb")
            .map(|h| (dist_xz_f64(h.x, h.z, p.x, p.z) / 25.0_f64) as f32)
            .fold(2.0f32, f32::min);
        out_obs[195] = nearest_dweb;

        // Exact canonical 18-verb mask (`ag_lua_runtime.lua` lines 2240..2325)
        let can_inv = !p_busy;
        let can_item = !p_busy && !p.attacking;
        // F-105 & F-108: Share exact 3D + XZ pickup gates with `resolve_pickup_hazard` and
        // 4-slot-restricted `resolve_ag_torch_pickup`.
        let near_gl = view
            .resolve_pickup_hazard("lantern", 3.2_f64, 3.5_f32, true)
            .is_some();
        let has_near_torch = view.resolve_ag_torch_pickup().is_some();
        let rope_cnt: u32 = p
            .inv
            .items
            .iter()
            .filter(|it| it.prefab == "rope")
            .map(|it| it.count.max(1))
            .sum();

        out_verb_mask[2] = u8::from(can_attack && has_vis_beak);
        out_verb_mask[3] = u8::from(can_attack && has_vis_crawler);
        out_verb_mask[4] = u8::from(can_inv && !is_holding_melee && has_melee && melee_pct > 0.0);
        out_verb_mask[5] =
            u8::from(can_inv && has_carried_lantern && carried_lantern_pct > 0.0 && hands != "lantern");
        out_verb_mask[6] = u8::from(can_inv && p.inv.torch_cnt > 0 && hands != "torch");
        out_verb_mask[7] = u8::from(can_inv && has_carried_lantern);
        out_verb_mask[8] = u8::from(can_inv && near_gl);
        out_verb_mask[9] = u8::from(can_item && p.inv.glow_cnt > 0);
        out_verb_mask[10] = u8::from(can_item && p.inv.quick_heal_cnt > 0);
        out_verb_mask[11] = u8::from(
            can_item
                && (p.craft.hat || (p.inv.skin_cnt >= 1 && (rope_cnt >= 1 || p.inv.grass_cnt >= 3))),
        );
        out_verb_mask[12] =
            u8::from(can_item && (p.craft.torch || (p.inv.grass_cnt >= 2 && p.inv.twigs_cnt >= 2)));
        // F-013: Share complete refuel eligibility (can_use_item + bulbs + carried/landed lantern)
        // with `try_translate_ag_action`.
        out_verb_mask[13] = u8::from(view.resolve_refuelable_lantern(3.2, 0.5, true).is_some());
        out_verb_mask[14] = u8::from(can_item && p.inv.torch_cnt > 0);
        out_verb_mask[15] = u8::from(can_item && has_near_torch);
        out_verb_mask[16] = u8::from(can_attack && has_vis_spider);
        out_verb_mask[17] = u8::from(can_item && can_open_chest);

        if !same_delivered_frame {
            self.prev_px = Some(p.x);
            self.prev_pz = Some(p.z);
            self.prev_t = Some(t);
            self.prev_tick = Some(tick);
            if let Some(ag) = visible_ag {
                self.prev_ag_x = Some(ag.x);
                self.prev_ag_z = Some(ag.z);
            }
        }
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

fn entity_can_attack_canonical(m: &ClientEntitySnap) -> bool {
    m.can_see
        && m.can_attack
        && !m.is_dead
        && !m
            .tags
            .iter()
            .any(|t| t.eq_ignore_ascii_case("noattack") || t.eq_ignore_ascii_case("invisible"))
}

fn is_panflute_susceptible(sp_id: u8, tags: &[String]) -> bool {
    if matches!(sp_id, 8 | 17 | 21..=23 | 32..=36) {
        return false;
    }
    let has_tag = |t: &str| tags.iter().any(|x| x.eq_ignore_ascii_case(t));
    if has_tag("invisible") || has_tag("vampire_bunny") {
        return false;
    }
    if (sp_id == 19 || sp_id == 20) && has_tag("monster") {
        return false;
    }
    true
}

/// Exact unified animation mapping matching sibling `combat_lua_runtime.lua`
/// (`T.RAW_ANIM_TO_UNIFIED` lines 1214..1246 + `H.map_unified_anim` lines 1417..1438, `F-011`).
fn combat_unified_anim(anim: &str, sp_id: u8, is_sleeping: bool, tags: &[String]) -> u8 {
    let a = anim.trim().to_ascii_lowercase();
    let a = a.as_str();
    let has_tag = |t: &str| tags.iter().any(|x| x.eq_ignore_ascii_case(t));
    let invisible = has_tag("invisible");
    let noattack = has_tag("noattack");
    let hiding = has_tag("hiding") || has_tag("shell");
    let sleeping = is_sleeping || has_tag("sleeping");
    let is_stun = matches!(
        a,
        "stun_pre" | "stun_loop" | "stun_hit" | "stun_pst" | "shock_to_stun"
    ) || a.starts_with("stun");

    if (invisible && a != "atk_pre") || (sp_id == 18 && noattack && !is_stun) {
        return 8;
    }
    if a == "unhide" || a == "emerge" {
        return 4;
    }
    if hiding || matches!(a, "hide" | "hide_pre" | "hide_loop" | "hit_shield") {
        return 7;
    }
    if sleeping || matches!(a, "sleep_pre" | "sleep_loop" | "sleep_pst") {
        return 6;
    }
    match a {
        "idle"
        | "idle_loop"
        | "idle_angry"
        | "were_idle_loop"
        | "halloween_idle_loop"
        | "idle_flight_loop"
        | "idle_blink"
        | "hungry"
        | "pollinate"
        | "land"
        | "take_off"
        | "bleet" => 0,
        "walk"
        | "walk_pre"
        | "walk_loop"
        | "walk_pst"
        | "run_pre"
        | "run_loop"
        | "run_pst"
        | "run2_pst"
        | "were_walk_pre"
        | "were_walk_loop"
        | "were_walk_pst"
        | "were_run_pre"
        | "were_run_loop"
        | "were_run_pst"
        | "halloween_walk_pre"
        | "halloween_walk_loop"
        | "halloween_walk_pst"
        | "halloween_run_pre"
        | "halloween_run_loop"
        | "halloween_run_pst"
        | "jump_pre"
        | "jump"
        | "jump_loop"
        | "jump_pst"
        | "fly_loop"
        | "flight_cycle"
        | "roll_pre"
        | "roll_loop"
        | "roll_pst" => 1,
        "atk_pre" | "atk_walk_pre" | "were_atk_pre" | "atk2_pre" | "atk2_loop" | "paw_loop" => 2,
        "atk" | "attack" | "bite" | "were_atk" | "warrior_atk" | "spit" | "throw" | "headslurp"
        | "lunge" => 3,
        "were_atk_pst"
        | "halloween_atk_pst"
        | "atk_pst"
        | "atk2_pst"
        | "atk_collide"
        | "atk_skid"
        | "headslurpmiss"
        | "taunt"
        | "taunt_pre"
        | "taunt_pst"
        | "trans"
        | "howl"
        | "bark"
        | "burp"
        | "eat"
        | "eat_pre"
        | "eat_pst"
        | "unhide"
        | "emerge"
        | "enter"
        | "transform_pig_were"
        | "transform_were_pig"
        | "mating_taunt1"
        | "mating_taunt2"
        | "bellow" => 4,
        "hit" | "hit_out" | "stun_pre" | "stun_loop" | "stun_hit" | "stun_pst"
        | "shock_to_stun" | "shock" | "shock_pst" | "stunned_pre" | "stunned_loop"
        | "stunned_pst" => 5,
        "sleep_pre" | "sleep_loop" | "sleep_pst" => 6,
        "hide" | "hide_pre" | "hide_loop" | "hit_shield" => 7,
        "mound"
        | "mound_idle"
        | "mound_out"
        | "dirt_idle"
        | "dirt_move"
        | "lure_enter"
        | "lure_loop"
        | "lure_exit"
        | "idle_under"
        | "exit"
        | "disappear"
        | "appear" => 8,
        "death" | "death_2" | "action" | "peek" | "make_molehill" | "ruinsrespawn" | "eat_none"
        | "pickup" | "drop" => 9,
        _ if a.starts_with("walk_")
            || a.starts_with("run_")
            || a.starts_with("were_walk_")
            || a.starts_with("were_run_")
            || a.starts_with("halloween_walk_")
            || a.starts_with("halloween_run_")
            || a.starts_with("roll_") =>
        {
            1
        }
        _ if a.starts_with("sleep_") => 6,
        _ if a.starts_with("stun") => 5,
        _ => 9,
    }
}

/// Exact 1:1 port of sibling `combat_lua_runtime.lua::H.classify_hazard` (`F-117`),
/// returning `(kind_id, priority_tier, eff_radius, eff_is_damaging, eff_is_light, eff_is_destructible)`.
fn classify_combat_hazard(h: &ClientHazardSnap) -> (u8, u8, f32, bool, bool, bool) {
    let pref = h.prefab.to_ascii_lowercase();
    let p = pref.as_str();
    let (kid, eff_r, eff_dmg, eff_lgt, eff_dest): (u8, f32, bool, bool, bool) = match p {
        // Explicit `T.HAZARD_PREFAB_TABLE` entries (`combat_lua_runtime.lua:1246-1305`):
        // JSON always supplies explicit `r`, `is_damaging`, `is_light_source`, `is_destructible`.
        "spider_web_spit"
        | "spider_web_spit_acidinfused"
        | "spitter_spit"
        | "spider_spitter_projectile" => (0, h.radius, h.is_damaging, h.is_light_source, h.is_destructible),
        "monkeyprojectile" => (1, h.radius, h.is_damaging, h.is_light_source, h.is_destructible),
        "ruinsnightmare_horn_attack" => (2, h.radius, h.is_damaging, h.is_light_source, h.is_destructible),
        "bishop_targeting_fx" => (3, h.radius, h.is_damaging, h.is_light_source, h.is_destructible),
        "bishop_charge2_fx" => (4, h.radius, h.is_damaging, h.is_light_source, h.is_destructible),
        "rook_charge_lane" => (5, h.radius, h.is_damaging, h.is_light_source, h.is_destructible),
        "houndfire" | "fire" => (6, h.radius, h.is_damaging, h.is_light_source, h.is_destructible),
        "warningshadow" | "cavein_debris" | "cavein_boulder" => {
            (7, h.radius, h.is_damaging, h.is_light_source, h.is_destructible)
        }
        "fissure" | "fissure_lower" | "nightmarefissure" | "nightmarelight" => {
            (8, h.radius, h.is_damaging, h.is_light_source, h.is_destructible)
        }
        "spiderden" | "spiderden_2" | "spiderden_3" | "spiderhole" | "dropperweb" | "web_zone" => {
            (9, h.radius, h.is_damaging, h.is_light_source, h.is_destructible)
        }
        "lantern" => (10, h.radius, h.is_damaging, h.is_light_source, h.is_destructible),
        "torch" => (11, h.radius, h.is_damaging, h.is_light_source, h.is_destructible),
        "flower_cave" | "flower_cave_double" | "flower_cave_triple" => (
            12,
            (h.radius * 0.75 - 0.5).max(0.0),
            h.is_damaging,
            h.is_light_source,
            h.is_destructible,
        ),
        "campfire" | "firepit" | "pigtorch" | "mushtree_tall" | "mushtree_medium"
        | "mushtree_small" | "wormlight_plant" | "cavelight" | "cavelight_small"
        | "cavelight_tiny" => (12, h.radius, h.is_damaging, h.is_light_source, h.is_destructible),
        "pillar_ruins" | "pillar_cave" | "pillar_cave_rock" | "pillar_cave_flintless"
        | "pillar_atrium" | "tentacle_pillar" | "tentacle_pillar_hole" | "pigking"
        | "ancient_altar" | "ancient_altar_broken" | "sacred_chest" => {
            (15, h.radius, h.is_damaging, h.is_light_source, h.is_destructible)
        }
        "lava_pond" | "pond" | "pond_mos" | "pond_cave" | "oasislake" => {
            (16, h.radius, h.is_damaging, h.is_light_source, h.is_destructible)
        }
        // F-118: `T.DROPPED_GEAR_PREFABS` redirect (`combat_lua_runtime.lua:1538-1540`) -> kind 13.
        _ if is_dropped_gear_prefab(p) => (13, h.radius, false, false, false),
        // Prefix & flag fallbacks matching `combat_lua_runtime.lua:1541-1572` in exact order:
        _ if p.starts_with("spiderden") || p.starts_with("dropperweb") => {
            (9, h.radius, false, false, h.is_destructible)
        }
        _ if p.starts_with("flower_cave") => {
            (12, (h.radius * 0.75 - 0.5).max(0.0), false, true, false)
        }
        _ if p.starts_with("pond") || p.starts_with("grotto_pool") => {
            (16, h.radius, false, false, false)
        }
        _ if p.starts_with("pillar_") => (15, h.radius, false, false, false),
        _ if p.starts_with("statue") || p.starts_with("ruins_statue") || p.starts_with("wall_") => {
            (14, h.radius, false, false, true)
        }
        _ if p.starts_with("evergreen")
            || p.starts_with("deciduoustree")
            || p.starts_with("twiggytree")
            || p.starts_with("marsh_tree")
            || p.starts_with("rock")
            || p.starts_with("stalagmite")
            || p.starts_with("boulder")
            || p.starts_with("gravestone")
            || p.starts_with("ruins_rubble_")
            || p.starts_with("pighouse")
            || p.starts_with("rabbithouse")
            || p.starts_with("mermhouse")
            || p.starts_with("beehive")
            || p.starts_with("wasphive") =>
        {
            (14, h.radius, false, false, true)
        }
        _ if h.is_destructible => (14, h.radius, false, false, true),
        _ => (17, h.radius, h.is_damaging, h.is_light_source, false),
    };
    let tier: u8 = match kid {
        0..=5 | 7 => 0,
        6 | 8 => 1,
        10 | 11 | 13 => 2,
        9 | 12 => 3,
        _ => 4,
    };
    (kid, tier, eff_r, eff_dmg, eff_lgt, eff_dest)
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

fn is_ag_head_armor_prefab(pref: &str) -> bool {
    matches!(
        pref,
        "footballhat"
            | "ruinshat"
            | "dreadstonehat"
            | "voidclothhat"
            | "lunarplanthat"
            | "slurtlehat"
            | "wathgrithrhat"
            | "wathgrithr_improvedhat"
            | "hivehat"
            | "eyemaskhat"
            | "cookiecutterhat"
            | "skeletonhat"
    )
}

fn is_ag_body_armor_prefab(pref: &str) -> bool {
    matches!(
        pref,
        "armorruins"
            | "armorwood"
            | "armordreadstone"
            | "armor_voidcloth"
            | "armor_lunarplant"
            | "armorgrass"
            | "armormarble"
            | "armorsnurtleshell"
            | "armordragonfly"
            | "armor_bramble"
            | "armorskeleton"
            | "armor_sanity"
    )
}

fn is_mob_edible_prefab(pref: &str) -> bool {
    matches!(
        pref,
        "carrot"
            | "cave_banana"
            | "honey"
            | "berries"
            | "berries_juicy"
            | "red_cap"
            | "green_cap"
            | "blue_cap"
            | "trailmix"
    )
}

fn is_live_animal_exclude(pref: &str) -> bool {
    matches!(
        pref,
        "robin"
            | "robin_winter"
            | "crow"
            | "canary"
            | "puffin"
            | "rabbit"
            | "mole"
            | "butterfly"
            | "fireflies"
            | "mosquito"
            | "chester"
            | "hutch"
    )
}

/// Deterministic GUID tie-break matching `combat_lua_runtime.lua::H.guid_lt`:
/// all-digit IDs sort before non-numeric IDs (`"rook_lane_..."`), numerically.
fn combat_guid_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    let na = a.parse::<u64>().ok();
    let nb = b.parse::<u64>().ok();
    match (na, nb) {
        (Some(va), Some(vb)) => va.cmp(&vb),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => a.cmp(b),
    }
}

struct CombatLootCandidate<'a> {
    guid: Guid,
    prefab: &'a str,
    x: f32,
    z: f32,
    kind: u8,
    dist: f64,
}

/// Exact 1:1 port of `combat_lua_runtime.lua::T.DROPPED_GEAR_PREFABS` (59 prefabs, `F-118`).
fn is_dropped_gear_prefab(pref: &str) -> bool {
    matches!(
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
            | "hambat"
            | "spear"
            | "axe"
            | "goldenaxe"
            | "moonglassaxe"
            | "pickaxe"
            | "goldenpickaxe"
            | "multitool_axe_pickaxe"
            | "shovel"
            | "hammer"
            | "cane"
            | "tentaclespike"
            | "batbat"
            | "nightsword"
            | "ruins_bat"
            | "glasscutter"
            | "sword_lunarplant"
            | "spear_wathgrithr_lightning"
            | "spear_wathgrithr_lightning_charged"
            | "trident"
            | "whip"
            | "shieldofterror"
            | "pocketwatch_weapon"
            | "panflute"
            | "backpack"
            | "piggyback"
            | "krampus_sack"
            | "icepack"
            | "perogies"
            | "trailmix"
            | "butterflymuffin"
            | "blue_cap"
            | "meat_dried"
            | "lightbulb"
    )
}

fn classify_combat_loot_kind(pref: &str) -> u8 {
    // Matches `combat_lua_runtime.lua::T.DROPPED_GEAR_PREFABS` (default `loot_mode = "none"`).
    if is_dropped_gear_prefab(&pref.to_ascii_lowercase()) {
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
