//! Loader for synthetic `dst_arena_v1` JSON arenas (deterministic Combat, AG & differential tests).

use std::fs;
use std::path::Path;

use dst_core::{Guid, Vec3};
use serde::{Deserialize, Serialize};

use crate::dst_save::WorldClockSnapshot;
use crate::error::WorldError;
use crate::ground_creep::{CreepCircle, GroundCreep};
use crate::light::LightEmitter;
use crate::roads::{RoadManager, RoadPolyline};
use crate::tile_groups::world_tiles;
use crate::topology::TopologyGraph;
use crate::world_map::WorldMap;
use crate::{HydratedEntity, LoadedWorld, ShardKind};

pub const ARENA_JSON_SCHEMA: &str = "dst_arena_v1";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArenaJsonSpec {
    #[serde(default = "default_schema")]
    pub schema: String,
    #[serde(default = "default_shard")]
    pub shard: String,
    #[serde(default = "default_dim")]
    pub width: u32,
    #[serde(default = "default_dim")]
    pub height: u32,
    #[serde(default = "default_tile")]
    pub default_tile: u16,
    #[serde(default)]
    pub tile_rects: Vec<TileRectSpec>,
    #[serde(default)]
    pub roads: Vec<RoadSpec>,
    #[serde(default)]
    pub webs: Vec<WebSpec>,
    #[serde(default)]
    pub lights: Vec<LightSpec>,
    #[serde(default)]
    pub clock: Option<ClockSpec>,
    #[serde(default)]
    pub nightmare_phase: Option<String>,
    #[serde(default)]
    pub player: Option<PlayerSpec>,
    #[serde(default)]
    pub entities: Vec<EntitySpec>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TileRectSpec {
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
    pub tile: u16,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RoadSpec {
    #[serde(default = "default_road_weight")]
    pub weight: u8,
    pub points: Vec<[f32; 2]>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WebSpec {
    pub x: f32,
    pub z: f32,
    pub radius: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LightSpec {
    pub x: f32,
    pub z: f32,
    pub radius: f32,
    #[serde(default = "default_intensity")]
    pub intensity: f32,
    #[serde(default = "default_falloff")]
    pub falloff: f32,
    #[serde(default = "default_colour")]
    pub colour: [f32; 3],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClockSpec {
    #[serde(default)]
    pub cycles: u32,
    #[serde(default = "default_phase")]
    pub phase: String,
    #[serde(default = "default_remaining")]
    pub remainingtimeinphase: f32,
    #[serde(default = "default_season")]
    pub season: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlayerSpec {
    #[serde(default = "default_player_prefab")]
    pub prefab: String,
    #[serde(default)]
    pub x: f32,
    #[serde(default)]
    pub z: f32,
    #[serde(default = "default_hp")]
    pub hp: f32,
    #[serde(default = "default_hp")]
    pub hunger: f32,
    #[serde(default = "default_sanity")]
    pub sanity: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EntitySpec {
    pub prefab: String,
    pub x: f32,
    #[serde(default)]
    pub y: f32,
    pub z: f32,
    #[serde(default)]
    pub radius: Option<f32>,
}

impl ArenaJsonSpec {
    pub fn load(path: &Path) -> Result<Self, WorldError> {
        let text = fs::read_to_string(path).map_err(|e| WorldError::io(path, e))?;
        Self::from_json_str(&text)
    }

    pub fn from_json_str(text: &str) -> Result<Self, WorldError> {
        let spec: Self = serde_json::from_str(text)?;
        if spec.schema != ARENA_JSON_SCHEMA {
            return Err(WorldError::SaveParse(format!(
                "unexpected arena JSON schema {:?} (expected {ARENA_JSON_SCHEMA:?})",
                spec.schema
            )));
        }
        crate::world_map::validate_map_dimensions(spec.width, spec.height)?;
        Ok(spec)
    }

    pub fn hydrate(&self) -> Result<LoadedWorld, WorldError> {
        let shard = match self.shard.as_str() {
            "caves" | "cave" => ShardKind::Caves,
            "surface" | "forest" => ShardKind::Surface,
            _ => ShardKind::Arena,
        };

        let mut map = WorldMap::try_new(self.width, self.height, self.default_tile)?;
        for rect in &self.tile_rects {
            for ty in rect.y0..=rect.y1 {
                for tx in rect.x0..=rect.x1 {
                    map.set_tile(tx, ty, rect.tile);
                }
            }
        }
        map.recompute_nav_islands();

        let mut roads = RoadManager::new();
        let polylines: Vec<RoadPolyline> = self
            .roads
            .iter()
            .map(|r| RoadPolyline {
                weight: r.weight,
                control_points: r.points.iter().map(|p| (p[0], p[1])).collect(),
            })
            .collect();
        roads.try_load_polylines(&polylines)?;

        let mut creep = GroundCreep::new(self.width, self.height);
        for (i, w) in self.webs.iter().enumerate() {
            creep.upsert_circle(CreepCircle {
                guid: Guid(950_000 + i as u32),
                x: w.x,
                z: w.z,
                radius: w.radius,
                spawner_guid: None,
            });
        }

        let spawn_pos = self
            .player
            .as_ref()
            .map(|p| Vec3::new(p.x, 0.0, p.z))
            .unwrap_or(Vec3::ZERO);

        let entities = self
            .entities
            .iter()
            .map(|e| HydratedEntity {
                prefab: e.prefab.clone(),
                pos: Vec3::new(e.x, e.y, e.z),
                save_id: None,
                radius: e.radius,
                flags: 0,
                data_lua: None,
                scenario: None,
            })
            .collect();

        let mut loaded = LoadedWorld::from_parts(
            shard,
            map,
            roads,
            TopologyGraph::new(),
            creep,
            spawn_pos,
            entities,
        );
        if shard == ShardKind::Caves {
            loaded.lights.set_ambient_colour(0.0, 0.0, 0.0);
        }
        for (i, l) in self.lights.iter().enumerate() {
            loaded.lights.upsert_emitter(LightEmitter {
                guid: Guid(960_000 + i as u32),
                enabled: true,
                pos: Vec3::new(l.x, 0.0, l.z),
                radius: l.radius,
                intensity: l.intensity,
                falloff: l.falloff,
                colour: l.colour,
                disable_on_scene_removal: true,
            });
        }
        if let Some(c) = &self.clock {
            let snap = WorldClockSnapshot {
                cycles: c.cycles,
                phase: c.phase.clone(),
                remaining_time_in_phase: c.remainingtimeinphase,
                season: c.season.clone(),
                elapsed_days_in_season: c.cycles,
                remaining_days_in_season: 20u32.saturating_sub(c.cycles),
                nightmare_phase: self.nightmare_phase.clone(),
                ..WorldClockSnapshot::default()
            };
            snap.validate()?;
            loaded.clock = Some(snap);
        }
        Ok(loaded)
    }
}

fn default_schema() -> String {
    ARENA_JSON_SCHEMA.to_string()
}
fn default_shard() -> String {
    "surface".to_string()
}
fn default_dim() -> u32 {
    32
}
fn default_tile() -> u16 {
    world_tiles::GRASS
}
fn default_road_weight() -> u8 {
    3
}
fn default_intensity() -> f32 {
    0.75
}
fn default_falloff() -> f32 {
    0.5
}
fn default_colour() -> [f32; 3] {
    [1.0, 0.9, 0.75]
}
fn default_phase() -> String {
    "day".to_string()
}
fn default_remaining() -> f32 {
    240.0
}
fn default_season() -> String {
    "autumn".to_string()
}
fn default_player_prefab() -> String {
    "wilson".to_string()
}
fn default_hp() -> f32 {
    150.0
}
fn default_sanity() -> f32 {
    200.0
}
