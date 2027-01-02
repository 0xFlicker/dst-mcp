//! Guardian rooms retain the native tile grid and exact relative entity positions.
//! Generic combat banks have neither the spawn anchor nor typed room props.
use super::*;
use std::collections::HashSet;

// The boss lies on the corner of four native tiles. In an even-width local map
// that corner is (2,2), while the centre of the corresponding tile is (4,4).
const BOSS: Vec3 = Vec3::new(2.0, 0.0, 2.0);
const HALF_WIDTH: f32 = 32.0;
pub(super) const ARCHETYPE: u8 = 15;

#[cfg_attr(test, derive(serde::Serialize))]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Bank {
    schema: String,
    split: String,
    #[serde(default)]
    sealed: bool,
    rooms: Vec<Room>,
}

#[cfg_attr(test, derive(serde::Serialize))]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Room {
    pub(super) id: String,
    tiles: [[u16; 16]; 16],
    node_ids: [[u16; 16]; 16],
    nodes: Vec<Area>,
    objects: Vec<Object>,
}

#[cfg_attr(test, derive(serde::Serialize))]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Area {
    id: String,
    tags: Vec<String>,
}

#[cfg_attr(test, derive(serde::Serialize))]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Object {
    prefab: String,
    x: f32,
    z: f32,
}

impl Bank {
    pub(super) fn open(path: &Path, allow_locked_test_eval: bool) -> Result<Self, RlError> {
        let bytes = std::fs::read(path).map_err(|e| RlError::io(path, e))?;
        let bank: Self = serde_json::from_slice(&bytes).map_err(|e| {
            RlError::Pool(format!(
                "expected a worldgen Guardian bank from map_model.guardian_arenas: {e}"
            ))
        })?;
        let is_locked = bank.split == "test"
            || bank.sealed
            || path
                .file_stem()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.eq_ignore_ascii_case("test"))
            || path.components().any(|c| {
                c.as_os_str()
                    .to_str()
                    .is_some_and(|s| s.eq_ignore_ascii_case("sealed"))
            });
        if is_locked && !allow_locked_test_eval {
            return Err(RlError::Pool(
                "locked or sealed Guardian test bank requires allow_locked_test_eval".into(),
            ));
        }
        if bank.schema != "dst_guardian_rooms_v2"
            || !matches!(bank.split.as_str(), "train" | "val" | "test")
            || bank.rooms.is_empty()
        {
            return Err(RlError::Pool(
                "expected a nonempty train, val, or test Guardian bank".into(),
            ));
        }
        let mut seen = HashSet::new();
        for room in &bank.rooms {
            if room.id.len() != 64
                || !room
                    .id
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
                || !seen.insert(&room.id)
            {
                return Err(RlError::Pool(
                    "invalid or duplicate Guardian source digest".into(),
                ));
            }
            room.validate()?;
        }
        Ok(bank)
    }

    pub(super) fn choose(&self, rng: &mut DeterministicRng) -> &Room {
        &self.rooms[pick(rng, self.rooms.len())]
    }
}

impl Room {
    fn validate(&self) -> Result<(), RlError> {
        let invalid =
            |message: &str| RlError::Pool(format!("Guardian room {}: {message}", self.id));
        if self.node_ids[8][8] == 0
            || self.nodes.len() > 256
            || self.node_ids.iter().flatten().any(|&id| usize::from(id) > self.nodes.len())
            || self.nodes.iter().any(|area| area.id.is_empty())
        {
            return Err(invalid("missing or invalid cave topology"));
        }
        let mut counts = [0; 4];
        for obj in &self.objects {
            if !(-HALF_WIDTH..HALF_WIDTH).contains(&obj.x)
                || !(-HALF_WIDTH..HALF_WIDTH).contains(&obj.z)
            {
                return Err(invalid("object outside crop"));
            }
            let inner = obj.x.abs().max(obj.z.abs()) <= 20.0;
            match obj.prefab.as_str() {
                "minotaur_spawner" if obj.x == 0.0 && obj.z == 0.0 => counts[0] += 1,
                "pillar_ruins" if inner => counts[1] += 1,
                "wall_ruins" if inner => counts[2] += 1,
                "brokenwall_ruins" if inner => counts[3] += 1,
                "lichen" | "cave_fern" | "pandoraschest" | "rocks" | "ruins_chipbowl"
                | "ruins_rubble_chair" | "ruins_rubble_vase"
                    if inner => {}
                "flower_cave" | "flower_cave_double" | "flower_cave_triple" => (),
                "dropperweb" if !inner => (),
                _ => {
                    return Err(invalid(&format!(
                        "unexpected object or location: {}",
                        obj.prefab
                    )))
                }
            }
        }
        if !matches!(counts, [1, pillars, 7, 6] if pillars >= 4) {
            return Err(invalid("incomplete spawner, pillar or wall layout"));
        }
        Ok(())
    }

    pub(super) fn world(&self, angle: f32) -> Result<LoadedWorld, RlError> {
        let mut map = WorldMap::new(SIDE, SIDE, world_tiles::IMPASSABLE);
        let mut mask = SubtileArenaMask {
            origin_x: BOSS.x - HALF_WIDTH,
            origin_z: BOSS.z - HALF_WIDTH,
            grid_res: 1.0,
            dim: 64,
            passable_grid: [0; 64],
            road_grid: [0; 64],
            web_grid: [0; 64],
        };
        let (tx, tz) = map.point_to_tile_xy(BOSS.x, BOSS.z);
        for (z, row) in self.tiles.iter().enumerate() {
            for (x, &tile) in row.iter().enumerate() {
                let (u, v) = (tx + x as i32 - 8, tz + z as i32 - 8);
                map.set_tile(u, v, tile);
                map.set_tile_node_id(u, v, self.node_ids[z][x]);
                if map.tile_groups.is_land_tile(tile) {
                    for grid_row in &mut mask.passable_grid[z * 4..z * 4 + 4] {
                        *grid_row |= 15_u64 << (x * 4);
                    }
                }
            }
        }
        // Wilson's entry angle and gear are controlled trial inputs. The boss
        // stays on its measured anchor, independent of the player's approach.
        if !mask.is_passable(BOSS.x, BOSS.z) {
            return Err(RlError::Pool("blocked Guardian spawner".into()));
        }
        // Adjacent set pieces can overlap the garden. Preserve the extra props
        // and rotate the approach if a solid would intersect the start.
        let spawn = (0..32)
            .find_map(|i| {
                let a = angle + i as f32 * std::f32::consts::TAU / 32.0;
                let (x, z) = (11.0 * a.cos(), 11.0 * a.sin());
                let clear = self.objects.iter().all(|o| {
                    let gap = match o.prefab.as_str() {
                        "pillar_ruins" => 3.0,
                        "wall_ruins" | "brokenwall_ruins" | "pandoraschest"
                        | "ruins_rubble_chair" | "ruins_rubble_vase" => 1.5,
                        _ => return true,
                    };
                    (x - o.x).hypot(z - o.z) >= gap
                });
                let pos = Vec3::new(BOSS.x + x, 0., BOSS.z + z);
                (clear && mask.is_passable(pos.x, pos.z)).then_some(pos)
            })
            .ok_or_else(|| RlError::Pool("no clear Guardian approach".into()))?;
        map.subtile_override = Some(mask);
        map.recompute_nav_islands();
        // Quaker asks the native map whether the impact area permits debris.
        let mut topology = TopologyGraph::new();
        for area in &self.nodes {
            topology.ids.push(area.id.clone());
            topology.nodes.push(dst_world::TopologyNode {
                id_name: area.id.clone(),
                tags: area.tags.clone(),
                ..Default::default()
            });
        }
        let mut world = LoadedWorld::from_parts(
            ShardKind::Caves,
            map,
            RoadManager::new(),
            topology,
            GroundCreep::new(SIDE, SIDE),
            spawn,
            Vec::new(),
        );
        world.arena_archetype = Some(ARCHETYPE.into());
        Ok(world)
    }

    pub(super) fn populate(&self, lua: &mlua::Lua, setup: &Table) -> Result<(), RlError> {
        let props: Table = setup.get("props")?;
        for obj in &self.objects {
            if obj.prefab != "minotaur_spawner" {
                let pos = Vec3::new(BOSS.x + obj.x, 0.0, BOSS.z + obj.z);
                props.raw_push(object_spec(lua, &obj.prefab, pos)?)?;
            }
        }
        let mobs: Table = setup.get("mobs")?;
        mobs.raw_push(mob_spec(lua, &MobPlan::hostile("minotaur"), BOSS)?)?;
        Ok(())
    }
}

// Intentionally irregular toy coordinates. Tests must not require a saved world.
#[cfg(test)]
pub(super) fn test_bank() -> Bank {
    let object = |name: &str, x: f32, z: f32| Object {
        prefab: name.into(),
        x,
        z,
    };
    let mut objects = vec![object("minotaur_spawner", 0., 0.)];
    for (x, z) in [(-13.25, 9.), (14., 12.), (11., -15.), (-9., -13.5)] {
        objects.push(object("pillar_ruins", x, z));
    }
    for i in 0..7 {
        objects.push(object("wall_ruins", i as f32, 18.));
    }
    for i in 0..6 {
        objects.push(object("brokenwall_ruins", -19., i as f32));
    }
    let mut tiles = [[world_tiles::MUD; 16]; 16];
    tiles[1][3] = world_tiles::IMPASSABLE;
    tiles[8][8] = world_tiles::BRICK;
    Bank {
        schema: "dst_guardian_rooms_v2".into(),
        split: "train".into(),
        sealed: false,
        rooms: vec![Room {
            id: "a".repeat(64),
            tiles,
            node_ids: [[1; 16]; 16],
            nodes: vec![Area {
                id: "test-garden".into(),
                tags: vec!["Nightmare".into()],
            }],
            objects,
        }],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guardian_room_preserves_tile_edges_and_measured_positions() {
        let bank = test_bank();
        let room = &bank.rooms[0];
        room.validate().unwrap();
        let world = room.world(0.).unwrap();
        assert_eq!(world.spawn_pos, Vec3::new(13., 0., 2.));
        let mask = world.map.subtile_override.as_ref().unwrap();
        let (left, top) = (BOSS.x - 20., BOSS.z - 28.);
        for (x, z, passable) in [
            (left, top, false),
            (left + 3.99, top + 3.99, false),
            (left + 4., top, true),
            (top, left, true),
        ] {
            assert_eq!(mask.is_passable(x, z), passable);
            assert_eq!(
                world.map.get_tile_at_point(x, z) != world_tiles::IMPASSABLE,
                passable
            );
        }
        assert_eq!(
            world.map.get_tile_at_point(BOSS.x, BOSS.z),
            world_tiles::BRICK
        );
        assert_eq!(
            world.map.get_tile_at_point(BOSS.x - 0.01, BOSS.z),
            world_tiles::MUD
        );
        let lua = mlua::Lua::new();
        let setup = lua.create_table().unwrap();
        setup.set("props", lua.create_table().unwrap()).unwrap();
        setup.set("mobs", lua.create_table().unwrap()).unwrap();
        room.populate(&lua, &setup).unwrap();
        let props: Table = setup.get("props").unwrap();
        let mobs: Table = setup.get("mobs").unwrap();
        assert_eq!((mobs.raw_len(), props.raw_len()), (1, 17));
        let boss: Table = mobs.get(1).unwrap();
        assert_eq!(boss.get::<String>(1).unwrap(), "minotaur");
        assert_eq!(
            (boss.get::<f32>(2).unwrap(), boss.get::<f32>(3).unwrap()),
            (BOSS.x, BOSS.z)
        );
        let pillar: Table = props.get(1).unwrap();
        assert_eq!(pillar.get::<String>(1).unwrap(), "pillar_ruins");
        assert_eq!(
            (pillar.get::<f32>(2).unwrap(), pillar.get::<f32>(3).unwrap()),
            (-11.25, 11.)
        );
    }

    #[test]
    fn guardian_approach_avoids_neighboring_pillars_without_moving_them() {
        let mut room = test_bank().rooms.remove(0);
        room.objects.push(Object {
            prefab: "pillar_ruins".into(),
            x: 11.,
            z: 0.,
        });
        room.validate().unwrap();
        let spawn = room.world(0.).unwrap().spawn_pos;
        assert!((spawn.x - 13.).hypot(spawn.z - 2.) >= 3.);
        assert!(((spawn.x - BOSS.x).hypot(spawn.z - BOSS.z) - 11.).abs() < 0.001);
    }

    #[test]
    fn guardian_room_rejects_missing_or_substituted_geometry() {
        let mut room = test_bank().rooms.remove(0);
        room.objects[1].prefab = "rabbithouse".into();
        assert!(room.validate().is_err());
        room.objects.remove(1);
        assert!(room.validate().is_err());
        let mut room = test_bank().rooms.remove(0);
        room.objects[0].x = 1.;
        assert!(room.validate().is_err());
        room.objects[0].x = 0.;
        room.objects[3].z = f32::NAN;
        assert!(room.validate().is_err());
        room.tiles[8][8] = world_tiles::IMPASSABLE;
        assert!(room.world(0.).is_err());
    }
}
