use crate::host::HostState;
use crate::lunar::{export_lunar_class, export_lunar_singleton, install_lua_const_stubs};
use dst_core::{Guid, Vec3, PLAYER_REVEAL_RADIUS};
use dst_world::{CreepCircle, PathCaps, STATUS_FOUNDPATH};
use mlua::{Lua, MultiValue, Table, UserData, UserDataMethods, Value};
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

fn extract_path_caps(val: Option<Value>) -> mlua::Result<PathCaps> {
    let mut caps = PathCaps::default();
    if let Some(Value::Table(tbl)) = val {
        caps.ignore_walls = tbl.raw_get::<Option<bool>>("ignorewalls")?.unwrap_or(false);
        caps.ignore_creep = tbl.raw_get::<Option<bool>>("ignorecreep")?.unwrap_or(false);
        caps.allow_ocean = tbl.raw_get::<Option<bool>>("allowocean")?.unwrap_or(false);
        caps.ignore_land = tbl.raw_get::<Option<bool>>("ignoreland")?.unwrap_or(false);
        caps.ignore_bridges = tbl
            .raw_get::<Option<bool>>("ignorebridges")?
            .unwrap_or(false);
        caps.player = tbl.raw_get::<Option<bool>>("player")?.unwrap_or(false);
        caps.allow_platform_hopping = tbl
            .raw_get::<Option<bool>>("allow_platform_hopping")?
            .unwrap_or(false);
    }
    Ok(caps)
}

fn resolve_entity_guid(val: Value) -> Option<Guid> {
    match val {
        Value::Integer(n) if n > 0 => Some(Guid(n as u32)),
        Value::Number(n) if n > 0.0 => Some(Guid(n as u32)),
        Value::Table(t) => t.raw_get::<u32>("GUID").ok().map(Guid),
        Value::UserData(ud) => ud
            .borrow::<crate::proxies::entity::EntityProxy>()
            .ok()
            .map(|p| p.guid),
        _ => None,
    }
}

/// `Map` native entity component (`TheWorld.Map`, backed by `dst_world::WorldMap`).
///
/// Exported as mutable `_G.Map` so `scripts/components/map.lua` injects its ~110 Lua helper
/// methods (`IsPassableAtPoint`, `CanDeployAtPoint`, etc.) directly on top of these primitives.
#[derive(Clone)]
pub struct MapProxy {
    pub guid: Guid,
    pub state: Rc<RefCell<HostState>>,
}

impl UserData for MapProxy {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method("SetSize", |_, this, (w, h): (u32, u32)| {
            let mut st = this.state.borrow_mut();
            st.map.try_set_size(w, h).map_err(mlua::Error::external)?;
            st.pathfinder.set_map_size(w, h);
            st.creep.resize(w, h);
            st.map_explorer.resize(w, h);
            Ok(())
        });

        methods.add_method("GetSize", |_, this, ()| {
            let (w, h) = this.state.borrow().map.get_size();
            Ok((w, h))
        });

        methods.add_method("GetWorldSize", |_, this, ()| {
            let (w, h) = this.state.borrow().map.get_world_size();
            Ok((w as f64, h as f64))
        });

        methods.add_method("GetTile", |_, this, (tx, ty): (i32, i32)| {
            Ok(this.state.borrow().map.get_tile(tx, ty))
        });

        methods.add_method("SetTile", |_, this, (tx, ty, tile): (i32, i32, u16)| {
            this.state.borrow_mut().map.set_tile(tx, ty, tile);
            Ok(())
        });

        methods.add_method("Fill", |_, this, tile: u16| {
            this.state.borrow_mut().map.fill(tile);
            Ok(())
        });

        methods.add_method("Replace", |_, this, (old_tile, new_tile): (u16, u16)| {
            this.state.borrow_mut().map.replace(old_tile, new_tile);
            Ok(())
        });

        methods.add_method("GetTileAtPoint", |_, this, (x, _y, z): (f64, f64, f64)| {
            Ok(this.state.borrow().map.get_tile_at_point(x as f32, z as f32))
        });

        methods.add_method(
            "GetTileCoordsAtPoint",
            |_, this, (x, _y, z): (f64, f64, f64)| {
                let (tx, ty) = this
                    .state
                    .borrow()
                    .map
                    .point_to_tile_xy(x as f32, z as f32);
                Ok((tx, ty))
            },
        );

        methods.add_method(
            "GetTileXYAtPoint",
            |_, this, (x, _y, z): (f64, f64, f64)| {
                let (tx, ty) = this
                    .state
                    .borrow()
                    .map
                    .point_to_tile_xy(x as f32, z as f32);
                Ok((tx, ty))
            },
        );

        // Supports BOTH DST overloads:
        //   2-arg: Map:GetTileCenterPoint(tx, ty)         (e.g. miasmamanager.lua)
        //   3-arg: Map:GetTileCenterPoint(wx, wy, wz)     (e.g. placer.lua, farm_plow.lua, seeds.lua)
        methods.add_method(
            "GetTileCenterPoint",
            |_, this, (a, b, opt_c): (f64, f64, Option<f64>)| {
                let st = this.state.borrow();
                let center = match opt_c {
                    Some(wz) => st.map.tile_center_at_point(a as f32, wz as f32),
                    None => st.map.tile_center(a as i32, b as i32),
                };
                Ok((center.x as f64, center.y as f64, center.z as f64))
            },
        );

        methods.add_method(
            "IsVisualGroundAtPoint",
            |_, this, (x, y, z): (f64, f64, f64)| {
                Ok(this
                    .state
                    .borrow()
                    .map
                    .is_visual_ground_at_point(x as f32, y as f32, z as f32))
            },
        );

        methods.add_method(
            "IsNotValidGroundAtPoint",
            |_, this, (x, y, z): (f64, f64, f64)| {
                Ok(this
                    .state
                    .borrow()
                    .map
                    .is_not_valid_ground_at_point(x as f32, y as f32, z as f32))
            },
        );

        methods.add_method("GetNodeIdAtPoint", |_, this, (x, _y, z): (f64, f64, f64)| {
            Ok(this
                .state
                .borrow()
                .map
                .get_node_id_at_point(x as f32, z as f32))
        });

        methods.add_method("GetTileNodeId", |_, this, (tx, ty): (i32, i32)| {
            Ok(this.state.borrow().map.get_tile_node_id(tx, ty))
        });

        methods.add_method("GetIslandAtPoint", |_, this, (x, _y, z): (f64, f64, f64)| {
            Ok(this
                .state
                .borrow()
                .map
                .get_island_at_point(x as f32, z as f32))
        });

        methods.add_method("CalcTotalSeeableTiles", |_, this, ()| {
            Ok(this.state.borrow().map.calc_total_seeable_tiles())
        });

        methods.add_method(
            "CalcPercentOceanTilesAtPoint",
            |_, this, (x, _y, z, r): (f64, f64, f64, f64)| {
                Ok(this
                    .state
                    .borrow()
                    .map
                    .calc_percent_ocean_tiles_at_point(x as f32, z as f32, r as f32)
                    as f64)
            },
        );

        methods.add_method(
            "CalcPercentLandTilesAtPoint",
            |_, this, (x, _y, z, r): (f64, f64, f64, f64)| {
                Ok(this
                    .state
                    .borrow()
                    .map
                    .calc_percent_land_tiles_at_point(x as f32, z as f32, r as f32)
                    as f64)
            },
        );

        // Builds merged coastline/impassable walls and registers them directly in `PhysicsBackend`
        // under `world_guid = this.guid` so collision callbacks report `other == TheWorld`.
        methods.add_method(
            "AddTileCollisionSet",
            |_,
             this,
             (collision_group, group_a, match_a, group_b, match_b, offset_tiles, height): (
                u32,
                u32,
                bool,
                u32,
                bool,
                f64,
                f64,
            )| {
                let mut st = this.state.borrow_mut();
                let segments = st.map.build_tile_collision_walls(
                    group_a,
                    match_a,
                    group_b,
                    match_b,
                    offset_tiles as f32,
                    height as f32,
                );
                st.physics
                    .set_world_tile_walls(this.guid, collision_group, &segments);
                Ok(())
            },
        );

        methods.add_method("SetFromString", |_, this, b64: String| {
            this.state
                .borrow_mut()
                .map
                .set_from_string(&b64)
                .map_err(mlua::Error::external)
        });
        methods.add_method("SetFromStringLegacy", |_, this, b64: String| {
            this.state
                .borrow_mut()
                .map
                .set_from_string_legacy(&b64)
                .map_err(mlua::Error::external)
        });
        methods.add_method("GetStringEncode", |_, this, ()| {
            Ok(this.state.borrow().map.get_string_encode())
        });

        methods.add_method("SetMapDataFromString", |_, this, b64: String| {
            this.state
                .borrow_mut()
                .map
                .set_map_data_from_string(&b64)
                .map_err(mlua::Error::external)
        });
        methods.add_method("GetDataStringEncode", |_, this, ()| {
            Ok(this.state.borrow().map.get_data_string_encode())
        });

        methods.add_method("SetNavSize", |_, this, (w, h): (u32, u32)| {
            this.state.borrow_mut().map.set_nav_size(w, h);
            Ok(())
        });
        methods.add_method("SetNavFromString", |_, this, b64: String| {
            this.state
                .borrow_mut()
                .map
                .set_nav_from_string(&b64)
                .map_err(mlua::Error::external)
        });
        methods.add_method("GetNavStringEncode", |_, this, ()| {
            Ok(this.state.borrow().map.get_nav_string_encode())
        });
        methods.add_method("RetrofitNavGrid", |_, this, ()| {
            this.state.borrow_mut().map.recompute_nav_islands();
            Ok(())
        });

        methods.add_method("SetNodeIdTileMapFromString", |_, this, b64: String| {
            this.state
                .borrow_mut()
                .map
                .set_node_id_tile_map_from_string(&b64)
                .map_err(mlua::Error::external)
        });
        methods.add_method("GetNodeIdTileMapStringEncode", |_, this, ()| {
            Ok(this.state.borrow().map.get_node_id_tile_map_string_encode())
        });
        methods.add_method(
            "RepopulateNodeIdTileMap",
            |_, this, args: (Option<u16>, Option<f64>, Option<f64>, Option<Table>)| {
                let mut st = this.state.borrow_mut();
                if let (Some(node_idx), Some(poly_tbl)) = (args.0, args.3) {
                    let mut poly = Vec::with_capacity(poly_tbl.raw_len());
                    for pt in poly_tbl.sequence_values::<Table>() {
                        let pt = pt?;
                        let px: f64 = pt.raw_get(1)?;
                        let pz: f64 = pt.raw_get(2)?;
                        poly.push((px as f32, pz as f32));
                    }
                    dst_world::TopologyGraph::rasterize_node_into_tilemap(
                        &mut st.map,
                        node_idx,
                        &poly,
                    );
                } else {
                    let HostState {
                        ref topology,
                        ref mut map,
                        ..
                    } = *st;
                    topology.repopulate_node_id_tilemap(map);
                }
                Ok(())
            },
        );

        methods.add_method("DoDynamicTileConversion", |_, this, tbl: Table| {
            let mut remap = HashMap::new();
            for (old_id, new_id) in tbl.pairs::<u16, u16>().flatten() {
                remap.insert(old_id, new_id);
            }
            this.state
                .borrow_mut()
                .map
                .do_dynamic_tile_conversion(&remap);
            Ok(())
        });

        methods.add_method("VisitTile", |_, this, (tx, ty): (i32, i32)| {
            this.state.borrow_mut().map.visit_tile(tx, ty);
            Ok(())
        });
        methods.add_method("ResetVisited", |_, this, ()| {
            this.state.borrow_mut().map.reset_visited();
            Ok(())
        });
        methods.add_method("TileVisited", |_, this, (tx, ty): (i32, i32)| {
            Ok(this.state.borrow().map.tile_visited(tx, ty))
        });

        methods.add_method("SetInstantPhysicsRebuild", |_, this, b: bool| {
            this.state.borrow_mut().map.instant_physics_rebuild = b;
            Ok(())
        });
        methods.add_method("SetPhysicsWallDistance", |_, this, d: f64| {
            this.state.borrow_mut().map.physics_wall_distance = d as f32;
            Ok(())
        });

        // Caves VirtualRoomSet API
        methods.add_method("DeclareVirtualRoomSet", |_, this, name: String| {
            Ok(this.state.borrow_mut().map.declare_virtual_room_set(name))
        });
        methods.add_method("DeleteVirtualRoomSet", |_, this, hash_id: u32| {
            this.state.borrow_mut().map.delete_virtual_room_set(hash_id);
            Ok(())
        });
        methods.add_method(
            "IsTileInVirtualRoomSet",
            |_, this, (name, tx, ty): (String, i32, i32)| {
                Ok(this
                    .state
                    .borrow()
                    .map
                    .is_tile_in_virtual_room_set(&name, tx, ty))
            },
        );
        methods.add_method(
            "IsPointInVirtualRoomSet",
            |_, this, (name, x, _y, z): (String, f64, f64, f64)| {
                Ok(this
                    .state
                    .borrow()
                    .map
                    .is_point_in_virtual_room_set(&name, x as f32, z as f32))
            },
        );
        methods.add_method(
            "GetVirtualRoomSetHashAtPoint",
            |_, this, (x, _y, z): (f64, f64, f64)| {
                Ok(this
                    .state
                    .borrow()
                    .map
                    .get_virtual_room_set_hash_at_point(x as f32, z as f32))
            },
        );
    }
}

/// `TileGroupManager` singleton (`_G.TileGroupManager`, all 17 Mach-O methods + queries).
#[derive(Clone)]
pub struct TileGroupManagerProxy {
    pub state: Rc<RefCell<HostState>>,
}

impl UserData for TileGroupManagerProxy {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method("AddTileGroup", |_, this, parent: Option<u32>| {
            Ok(this
                .state
                .borrow_mut()
                .map
                .tile_groups
                .add_tile_group(parent))
        });
        methods.add_method(
            "SetValidTileRange",
            |_, this, (gid, start, end): (u32, u16, u16)| {
                this.state
                    .borrow_mut()
                    .map
                    .tile_groups
                    .set_valid_tile_range(gid, start, end);
                Ok(())
            },
        );
        methods.add_method("AddValidTile", |_, this, (gid, tile): (u32, u16)| {
            this.state
                .borrow_mut()
                .map
                .tile_groups
                .add_valid_tile(gid, tile);
            Ok(())
        });
        methods.add_method("RemoveValidTile", |_, this, (gid, tile): (u32, u16)| {
            this.state
                .borrow_mut()
                .map
                .tile_groups
                .remove_valid_tile(gid, tile);
            Ok(())
        });
        methods.add_method("AddInvalidTile", |_, this, (gid, tile): (u32, u16)| {
            this.state
                .borrow_mut()
                .map
                .tile_groups
                .add_invalid_tile(gid, tile);
            Ok(())
        });
        methods.add_method("RemoveInvalidTile", |_, this, (gid, tile): (u32, u16)| {
            this.state
                .borrow_mut()
                .map
                .tile_groups
                .remove_invalid_tile(gid, tile);
            Ok(())
        });
        methods.add_method("SetIsLandTileGroup", |_, this, gid: u32| {
            this.state
                .borrow_mut()
                .map
                .tile_groups
                .set_is_land_tile_group(gid);
            Ok(())
        });
        methods.add_method("SetIsOceanTileGroup", |_, this, gid: u32| {
            this.state
                .borrow_mut()
                .map
                .tile_groups
                .set_is_ocean_tile_group(gid);
            Ok(())
        });
        methods.add_method("SetIsTransparentOceanTileGroup", |_, this, gid: u32| {
            this.state
                .borrow_mut()
                .map
                .tile_groups
                .set_is_transparent_ocean_tile_group(gid);
            Ok(())
        });
        methods.add_method("SetIsImpassableTileGroup", |_, this, gid: u32| {
            this.state
                .borrow_mut()
                .map
                .tile_groups
                .set_is_impassable_tile_group(gid);
            Ok(())
        });
        methods.add_method("SetIsInvalidTileGroup", |_, this, gid: u32| {
            this.state
                .borrow_mut()
                .map
                .tile_groups
                .set_is_invalid_tile_group(gid);
            Ok(())
        });
        methods.add_method("SetIsNoiseTileGroup", |_, this, gid: u32| {
            this.state
                .borrow_mut()
                .map
                .tile_groups
                .set_is_noise_tile_group(gid);
            Ok(())
        });
        methods.add_method("SetInvalidTile", |_, this, tile: u16| {
            this.state
                .borrow_mut()
                .map
                .tile_groups
                .set_invalid_tile(tile);
            Ok(())
        });
        methods.add_method("SetDefaultImpassableTile", |_, this, tile: u16| {
            this.state
                .borrow_mut()
                .map
                .tile_groups
                .set_default_impassable_tile(tile);
            Ok(())
        });
        methods.add_method("SetFakeGroundTile", |_, this, tile: u16| {
            this.state
                .borrow_mut()
                .map
                .tile_groups
                .set_fake_ground_tile(tile);
            Ok(())
        });
        methods.add_method("SetNoGroundOverlays", |_, this, tile: u16| {
            this.state
                .borrow_mut()
                .map
                .tile_groups
                .set_no_ground_overlays(tile);
            Ok(())
        });
        methods.add_method("SetInvisibleTile", |_, this, tile: u16| {
            this.state
                .borrow_mut()
                .map
                .tile_groups
                .set_invisible_tile(tile);
            Ok(())
        });

        // Native query helpers (also overridable by `scripts/tilegroups.lua` via mutable `__index`)
        methods.add_method("IsLandTile", |_, this, tile: u16| {
            Ok(this.state.borrow().map.tile_groups.is_land_tile(tile))
        });
        methods.add_method("IsOceanTile", |_, this, tile: u16| {
            Ok(this.state.borrow().map.tile_groups.is_ocean_tile(tile))
        });
        methods.add_method("IsTransparentOceanTile", |_, this, tile: u16| {
            Ok(this
                .state
                .borrow()
                .map
                .tile_groups
                .is_transparent_ocean_tile(tile))
        });
        methods.add_method("IsImpassableTile", |_, this, tile: u16| {
            Ok(this.state.borrow().map.tile_groups.is_impassable_tile(tile))
        });
        methods.add_method("IsInvalidTile", |_, this, tile: u16| {
            Ok(this.state.borrow().map.tile_groups.is_invalid_tile(tile))
        });
        methods.add_method("IsNoiseTile", |_, this, tile: u16| {
            Ok(this.state.borrow().map.tile_groups.is_noise_tile(tile))
        });
        methods.add_method("IsTemporaryTile", |_, _, tile: u16| Ok(tile == 257));
    }
}

/// `Pathfinder` native component (`TheWorld.Pathfinder`, backed by `dst_world::Pathfinder`).
#[derive(Clone)]
pub struct PathfinderProxy {
    pub state: Rc<RefCell<HostState>>,
}

impl UserData for PathfinderProxy {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method("AddWall", |_, this, (x, _y, z): (f64, f64, f64)| {
            this.state
                .borrow_mut()
                .pathfinder
                .add_wall(x as f32, z as f32);
            Ok(())
        });
        methods.add_method("RemoveWall", |_, this, (x, _y, z): (f64, f64, f64)| {
            this.state
                .borrow_mut()
                .pathfinder
                .remove_wall(x as f32, z as f32);
            Ok(())
        });
        methods.add_method("HasWall", |_, this, (x, _y, z): (f64, f64, f64)| {
            Ok(this.state.borrow().pathfinder.has_wall(x as f32, z as f32))
        });
        methods.add_method(
            "GetPathTileIndexFromPoint",
            |_, this, (x, _y, z): (f64, f64, f64)| {
                let (px, py) = this
                    .state
                    .borrow()
                    .pathfinder
                    .path_tile_index(x as f32, z as f32);
                Ok((px, py))
            },
        );
        methods.add_method(
            "IsClear",
            |_,
             this,
             (x0, y0, z0, x1, y1, z1, caps_val): (
                f64,
                f64,
                f64,
                f64,
                f64,
                f64,
                Option<Value>,
            )| {
                let caps = extract_path_caps(caps_val)?;
                let st = this.state.borrow();
                Ok(st.pathfinder.is_clear(
                    &st.map,
                    &st.creep,
                    Vec3::new(x0 as f32, y0 as f32, z0 as f32),
                    Vec3::new(x1 as f32, y1 as f32, z1 as f32),
                    caps,
                ))
            },
        );
        methods.add_method(
            "SubmitSearch",
            |_,
             this,
             (x0, y0, z0, x1, y1, z1, caps_val): (
                f64,
                f64,
                f64,
                f64,
                f64,
                f64,
                Option<Value>,
            )| {
                let caps = extract_path_caps(caps_val)?;
                let mut st = this.state.borrow_mut();
                let HostState {
                    ref mut pathfinder,
                    ref map,
                    ref creep,
                    ..
                } = *st;
                let handle = pathfinder.submit_search(
                    map,
                    creep,
                    Vec3::new(x0 as f32, y0 as f32, z0 as f32),
                    Vec3::new(x1 as f32, y1 as f32, z1 as f32),
                    caps,
                );
                Ok(handle)
            },
        );
        methods.add_method("GetSearchStatus", |_, this, handle: u32| {
            Ok(this.state.borrow().pathfinder.status(handle))
        });
        methods.add_method("GetSearchResult", |lua, this, handle: u32| {
            let st = this.state.borrow();
            if st.pathfinder.status(handle) != STATUS_FOUNDPATH {
                return Ok(Value::Nil);
            }
            let Some(steps) = st.pathfinder.result(handle) else {
                return Ok(Value::Nil);
            };
            let steps_tbl = lua.create_table_with_capacity(steps.len(), 0)?;
            for (i, pt) in steps.iter().enumerate() {
                let p = lua.create_table_with_capacity(0, 3)?;
                p.raw_set("x", pt.x as f64)?;
                p.raw_set("y", pt.y as f64)?;
                p.raw_set("z", pt.z as f64)?;
                steps_tbl.raw_set(i + 1, p)?;
            }
            let out = lua.create_table_with_capacity(0, 1)?;
            out.raw_set("steps", steps_tbl)?;
            Ok(Value::Table(out))
        });
        methods.add_method("KillSearch", |_, this, handle: u32| {
            this.state.borrow_mut().pathfinder.kill_search(handle);
            Ok(())
        });
        methods.add_method(
            "AddStaticHoppablePlatform",
            |_, this, (x, _y, z): (f64, f64, f64)| {
                this.state
                    .borrow_mut()
                    .pathfinder
                    .add_static_hoppable_platform(x as f32, z as f32);
                Ok(())
            },
        );
        methods.add_method(
            "RemoveStaticHoppablePlatform",
            |_, this, (x, _y, z): (f64, f64, f64)| {
                this.state
                    .borrow_mut()
                    .pathfinder
                    .remove_static_hoppable_platform(x as f32, z as f32);
                Ok(())
            },
        );
        methods.add_method(
            "HasStaticHoppablePlatform",
            |_, this, (x, _y, z): (f64, f64, f64)| {
                Ok(this
                    .state
                    .borrow()
                    .pathfinder
                    .has_static_hoppable_platform(x as f32, z as f32))
            },
        );
    }
}

/// `RoadManager` singleton (`_G.RoadManager`, backed by `dst_world::RoadManager`).
#[derive(Clone)]
pub struct RoadManagerProxy {
    pub state: Rc<RefCell<HostState>>,
}

impl UserData for RoadManagerProxy {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method("BeginRoad", |_, this, ()| {
            this.state.borrow_mut().roads.begin_road();
            Ok(())
        });
        methods.add_method("AddControlPoint", |_, this, (x, z): (f64, f64)| {
            this.state
                .borrow_mut()
                .roads
                .add_control_point(x as f32, z as f32);
            Ok(())
        });
        methods.add_method(
            "GenerateVB",
            |_,
             this,
             (subdivs, min_w, max_w, min_edge_w, max_edge_w, jitter, is_cobble): (
                u32,
                f64,
                f64,
                f64,
                f64,
                Option<f64>,
                Option<bool>,
            )| {
                this.state.borrow_mut().roads.generate_vb(
                    subdivs,
                    min_w as f32,
                    max_w as f32,
                    min_edge_w as f32,
                    max_edge_w as f32,
                    jitter.unwrap_or(0.0) as f32,
                    is_cobble.unwrap_or(false),
                );
                Ok(())
            },
        );
        methods.add_method("GenerateQuadTree", |_, this, ()| {
            this.state
                .borrow_mut()
                .roads
                .try_generate_quad_tree()
                .map_err(mlua::Error::external)
        });
        methods.add_method("IsOnRoad", |_, this, (x, _y, z): (f64, f64, f64)| {
            let st = this.state.borrow();
            Ok(st.roads.is_on_road(&st.map, x as f32, z as f32))
        });
    }
}

/// `GroundCreep` native component (`TheWorld.GroundCreep`, backed by `dst_world::GroundCreep`).
#[derive(Clone)]
pub struct GroundCreepProxy {
    pub state: Rc<RefCell<HostState>>,
}

impl UserData for GroundCreepProxy {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method("OnCreep", |_, this, (x, _y, z): (f64, f64, f64)| {
            let st = this.state.borrow();
            Ok(st.creep.on_creep(&st.map, x as f32, z as f32))
        });
        methods.add_method(
            "GetTriggeredCreepSpawners",
            |lua, this, (x, _y, z): (f64, f64, f64)| {
                let guids = this
                    .state
                    .borrow()
                    .creep
                    .get_triggered_creep_spawners(x as f32, z as f32);
                let out = lua.create_table_with_capacity(guids.len(), 0)?;
                let ents: Table = lua.globals().raw_get("Ents")?;
                let mut idx = 1usize;
                for g in guids {
                    let v: Value = ents.raw_get(g.0)?;
                    if !matches!(v, Value::Nil) {
                        out.raw_set(idx, v)?;
                        idx += 1;
                    }
                }
                Ok(out)
            },
        );
        methods.add_method("SetFromString", |_, this, b64: String| {
            let mut st = this.state.borrow_mut();
            let (w, h) = st.map.get_size();
            st.creep
                .set_from_string(&b64, w, h)
                .map_err(mlua::Error::external)
        });
        methods.add_method("GetAsString", |_, this, ()| {
            Ok(this.state.borrow().creep.get_as_string())
        });
        methods.add_method("SetMaxRadius", |_, this, r: f64| {
            this.state.borrow_mut().creep.set_max_radius(r as f32);
            Ok(())
        });
        methods.add_method("SetUpdateInterval", |_, this, interval: f64| {
            this.state
                .borrow_mut()
                .creep
                .set_update_interval(interval as f32);
            Ok(())
        });
    }
}

/// `GroundCreepEntity` native entity component (`inst.GroundCreepEntity`, e.g. spiderden).
#[derive(Clone)]
pub struct GroundCreepEntityProxy {
    pub guid: Guid,
    pub state: Rc<RefCell<HostState>>,
}

impl UserData for GroundCreepEntityProxy {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method("SetRadius", |_, this, radius: f64| {
            let mut st = this.state.borrow_mut();
            let pos = st.entities.world_position(this.guid);
            let exists = st.creep.circles.iter().any(|c| c.guid == this.guid);
            if exists {
                st.creep.set_circle_position(this.guid, pos.x, pos.z);
                st.creep.set_circle_radius(this.guid, radius as f32);
            } else {
                st.creep.upsert_circle(CreepCircle {
                    guid: this.guid,
                    x: pos.x,
                    z: pos.z,
                    radius: radius as f32,
                    spawner_guid: Some(this.guid),
                });
            }
            Ok(())
        });
    }
}

/// `Light` native entity component (`inst.Light`, backed by `dst_world::LightWorld`).
#[derive(Clone)]
pub struct LightProxy {
    pub guid: Guid,
    pub state: Rc<RefCell<HostState>>,
}

impl UserData for LightProxy {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method("Enable", |_, this, enabled: bool| {
            let mut st = this.state.borrow_mut();
            let pos = st.entities.world_position(this.guid);
            if let Some(e) = st.lights.emitter_mut(this.guid) {
                e.enabled = enabled;
                e.pos = pos;
            }
            Ok(())
        });
        methods.add_method("IsEnabled", |_, this, ()| {
            Ok(this
                .state
                .borrow()
                .lights
                .emitter(this.guid)
                .is_some_and(|e| e.enabled))
        });
        methods.add_method("SetRadius", |_, this, r: f64| {
            if let Some(e) = this.state.borrow_mut().lights.emitter_mut(this.guid) {
                e.radius = r as f32;
            }
            Ok(())
        });
        methods.add_method("GetRadius", |_, this, ()| {
            Ok(this
                .state
                .borrow()
                .lights
                .emitter(this.guid)
                .map(|e| e.radius as f64)
                .unwrap_or(0.0))
        });
        methods.add_method("GetCalculatedRadius", |_, this, ()| {
            Ok(this
                .state
                .borrow()
                .lights
                .emitter(this.guid)
                .map(|e| e.calculated_radius() as f64)
                .unwrap_or(0.0))
        });
        methods.add_method("SetIntensity", |_, this, v: f64| {
            if let Some(e) = this.state.borrow_mut().lights.emitter_mut(this.guid) {
                e.intensity = v as f32;
            }
            Ok(())
        });
        methods.add_method("GetIntensity", |_, this, ()| {
            Ok(this
                .state
                .borrow()
                .lights
                .emitter(this.guid)
                .map(|e| e.intensity as f64)
                .unwrap_or(0.0))
        });
        methods.add_method("SetFalloff", |_, this, v: f64| {
            if let Some(e) = this.state.borrow_mut().lights.emitter_mut(this.guid) {
                e.falloff = v as f32;
            }
            Ok(())
        });
        methods.add_method("GetFalloff", |_, this, ()| {
            Ok(this
                .state
                .borrow()
                .lights
                .emitter(this.guid)
                .map(|e| e.falloff as f64)
                .unwrap_or(0.0))
        });
        methods.add_method("SetColour", |_, this, (r, g, b): (f64, f64, f64)| {
            if let Some(e) = this.state.borrow_mut().lights.emitter_mut(this.guid) {
                e.colour = [r as f32, g as f32, b as f32];
            }
            Ok(())
        });
        methods.add_method("GetColour", |_, this, ()| {
            let c = this
                .state
                .borrow()
                .lights
                .emitter(this.guid)
                .map(|e| e.colour)
                .unwrap_or([1.0, 1.0, 1.0]);
            Ok((c[0] as f64, c[1] as f64, c[2] as f64))
        });
        methods.add_method("SetDisableOnSceneRemoval", |_, this, b: bool| {
            if let Some(e) = this.state.borrow_mut().lights.emitter_mut(this.guid) {
                e.disable_on_scene_removal = b;
            }
            Ok(())
        });
        methods.add_method("GetDisableOnSceneRemoval", |_, this, ()| {
            Ok(this
                .state
                .borrow()
                .lights
                .emitter(this.guid)
                .is_some_and(|e| e.disable_on_scene_removal))
        });
    }
}

/// `LightWatcher` native entity component (`inst.LightWatcher`, backed by `dst_world::LightWorld`).
#[derive(Clone)]
pub struct LightWatcherProxy {
    pub guid: Guid,
    pub state: Rc<RefCell<HostState>>,
}

impl UserData for LightWatcherProxy {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method("SetLightThresh", |_, this, v: f64| {
            if let Some(w) = this.state.borrow_mut().lights.watcher_mut(this.guid) {
                w.light_thresh = v as f32;
            }
            Ok(())
        });
        methods.add_method("SetDarkThresh", |_, this, v: f64| {
            if let Some(w) = this.state.borrow_mut().lights.watcher_mut(this.guid) {
                w.dark_thresh = v as f32;
            }
            Ok(())
        });
        methods.add_method("SetMinLightThresh", |_, this, v: f64| {
            if let Some(w) = this.state.borrow_mut().lights.watcher_mut(this.guid) {
                w.min_light_thresh = v as f32;
            }
            Ok(())
        });
        methods.add_method("IsInLight", |_, this, ()| {
            Ok(this
                .state
                .borrow()
                .lights
                .watcher(this.guid)
                .is_some_and(|w| w.in_light))
        });
        methods.add_method("GetLightValue", |_, this, ()| {
            let st = this.state.borrow();
            let pos = st.entities.world_position(this.guid);
            Ok(st.lights.get_light_at_point(pos) as f64)
        });
        methods.add_method("GetLightAngle", |_, this, ()| {
            let st = this.state.borrow();
            let pos = st.entities.world_position(this.guid);
            Ok(st.lights.get_light_angle(pos).map(|deg| deg as f64))
        });
        methods.add_method("GetTimeInLight", |_, this, ()| {
            Ok(this
                .state
                .borrow()
                .lights
                .watcher(this.guid)
                .map(|w| w.time_in_light as f64)
                .unwrap_or(0.0))
        });
        methods.add_method("GetTimeInDark", |_, this, ()| {
            Ok(this
                .state
                .borrow()
                .lights
                .watcher(this.guid)
                .map(|w| w.time_in_dark as f64)
                .unwrap_or(0.0))
        });
    }
}

/// `MapExplorer` native entity component (`player.player_classified.MapExplorer`).
#[derive(Clone)]
pub struct MapExplorerProxy {
    pub guid: Guid,
    pub state: Rc<RefCell<HostState>>,
}

impl UserData for MapExplorerProxy {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method("EnableUpdate", |_, this, enabled: bool| {
            this.state.borrow_mut().map_explorer.enable_update(enabled);
            Ok(())
        });
        methods.add_method(
            "RevealArea",
            |_, this, (x, y, z, radius): (f64, f64, f64, Option<f64>)| {
                let mut st = this.state.borrow_mut();
                let HostState {
                    ref mut map_explorer,
                    ref map,
                    ..
                } = *st;
                map_explorer.reveal_area(
                    map,
                    Vec3::new(x as f32, y as f32, z as f32),
                    radius.unwrap_or(PLAYER_REVEAL_RADIUS as f64) as f32,
                );
                Ok(())
            },
        );
        methods.add_method("RevealEntity", |_, this, target: Value| {
            if let Some(tg) = resolve_entity_guid(target) {
                let mut st = this.state.borrow_mut();
                let pos = st.entities.world_position(tg);
                let HostState {
                    ref mut map_explorer,
                    ref map,
                    ..
                } = *st;
                map_explorer.reveal_area(map, pos, PLAYER_REVEAL_RADIUS);
            }
            Ok(())
        });
        methods.add_method("IsTileSeeable", |_, this, (tx, ty): (i32, i32)| {
            Ok(this.state.borrow().map_explorer.is_tile_seeable(tx, ty))
        });
        methods.add_method("IsTileVisited", |_, this, (tx, ty): (i32, i32)| {
            Ok(this.state.borrow().map_explorer.is_tile_visited(tx, ty))
        });
        methods.add_method("GetSeeableTileCount", |_, this, ()| {
            Ok(this.state.borrow().map_explorer.get_seeable_tile_count())
        });
        methods.add_method("RecordMap", |lua, this, ()| {
            let bytes = this
                .state
                .borrow()
                .map_explorer
                .record_map()
                .map_err(mlua::Error::external)?;
            lua.create_string(&bytes)
        });
        methods.add_method("LearnRecordedMap", |_, this, data: mlua::String| {
            let ok = this
                .state
                .borrow_mut()
                .map_explorer
                .learn_recorded_map(&data.as_bytes())
                .map_err(mlua::Error::external)?;
            Ok(ok)
        });
        methods.add_method("RecordAllMaps", |lua, this, ()| {
            let st = this.state.borrow();
            let bytes = st
                .map_explorer
                .record_map()
                .map_err(mlua::Error::external)?;
            let out = lua.create_table_with_capacity(0, 1)?;
            out.raw_set(st.net_config.session_id.as_str(), lua.create_string(&bytes)?)?;
            Ok(out)
        });
        methods.add_method("LearnAllMaps", |_, this, tbl: Option<Table>| {
            if let Some(tbl) = tbl {
                let mut st = this.state.borrow_mut();
                for (_, blob) in tbl.pairs::<Value, mlua::String>().flatten() {
                    let _ = st.map_explorer.learn_recorded_map(&blob.as_bytes());
                }
            }
            Ok(())
        });
    }
}

/// `MiniMap` native component (`TheWorld.minimap.MiniMap`).
#[derive(Clone)]
pub struct MiniMapProxy {
    pub state: Rc<RefCell<HostState>>,
}

impl UserData for MiniMapProxy {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method(
            "ShowArea",
            |_, this, (x, y, z, r): (f64, f64, f64, Option<f64>)| {
                let mut st = this.state.borrow_mut();
                let HostState {
                    ref mut map_explorer,
                    ref map,
                    ..
                } = *st;
                map_explorer.reveal_area(
                    map,
                    Vec3::new(x as f32, y as f32, z as f32),
                    r.unwrap_or(PLAYER_REVEAL_RADIUS as f64) as f32,
                );
                Ok(())
            },
        );
        methods.add_method("ClearRevealedAreas", |_, this, ()| {
            this.state.borrow_mut().map_explorer.reset();
            Ok(())
        });
        methods.add_method("IsVisible", |_, _, ()| Ok(false));
        methods.add_method("ToggleVisibility", |_, _, _: MultiValue| Ok(()));
    }
}

/// Registers all real `dst-world` `Lunar<T>` classes and singletons (`Map`, `TileGroupManager`,
/// `Pathfinder`, `RoadManager`, `GroundCreep`, `GroundCreepEntity`, `Light`, `LightWatcher`,
/// `MapExplorer`, `MiniMap`).
pub fn register_world_proxies(lua: &Lua, state: &Rc<RefCell<HostState>>) -> mlua::Result<()> {
    export_lunar_class(
        lua,
        "Map",
        MapProxy {
            guid: Guid::INVALID,
            state: Rc::clone(state),
        },
        &[
            "AddRenderLayer",
            "AddFalloffTexture",
            "Finalize",
            "SetUndergroundFadeHeight",
            "SetClearColor",
            "SetOceanTextureBlendAmount",
            "AlwaysDrawWaves",
            "DoOceanRender",
            "SetOverlayTexture",
            "SetOverlayColor0",
            "SetOverlayColor1",
            "SetOverlayColor2",
            "SetOverlayLerp",
            "RebuildLayer",
            "ResetOffset",
            "SetImpassableType",
            "SetWaterfallFadeParameters",
            "SetOceanEnabled",
            "SetOceanNoiseOffset",
        ],
    )?;

    export_lunar_singleton(
        lua,
        "TileGroupManager",
        "TileGroupManager",
        TileGroupManagerProxy {
            state: Rc::clone(state),
        },
        &[],
    )?;

    export_lunar_class(
        lua,
        "Pathfinder",
        PathfinderProxy {
            state: Rc::clone(state),
        },
        &[],
    )?;

    export_lunar_singleton(
        lua,
        "RoadManager",
        "RoadManager",
        RoadManagerProxy {
            state: Rc::clone(state),
        },
        &["SetStripTextures", "SetStripEffect", "SetStripUVGrid"],
    )?;

    export_lunar_class(
        lua,
        "GroundCreep",
        GroundCreepProxy {
            state: Rc::clone(state),
        },
        &["FastForward", "TriggerCreepSpawners", "AddRenderLayer"],
    )?;

    export_lunar_class(
        lua,
        "GroundCreepEntity",
        GroundCreepEntityProxy {
            guid: Guid::INVALID,
            state: Rc::clone(state),
        },
        &[],
    )?;

    export_lunar_class(
        lua,
        "Light",
        LightProxy {
            guid: Guid::INVALID,
            state: Rc::clone(state),
        },
        &["EnableClientModulation"],
    )?;

    export_lunar_class(
        lua,
        "LightWatcher",
        LightWatcherProxy {
            guid: Guid::INVALID,
            state: Rc::clone(state),
        },
        &[],
    )?;

    let me_tbl = export_lunar_class(
        lua,
        "MapExplorer",
        MapExplorerProxy {
            guid: Guid::INVALID,
            state: Rc::clone(state),
        },
        &["ActivateLocalMiniMap", "DeactivateLocalMiniMap"],
    )?;
    install_lua_const_stubs(lua, &me_tbl, &["IsTileSeeableInRecordedMap"], "false")?;

    export_lunar_class(
        lua,
        "MiniMap",
        MiniMapProxy {
            state: Rc::clone(state),
        },
        &[
            "AddAtlas",
            "SetEffects",
            "EnableFogOfWar",
            "ContinuouslyClearRevealedAreas",
            "RebuildLayer",
            "ResetOffset",
            "DrawForgottenFogOfWar",
        ],
    )?;

    Ok(())
}
