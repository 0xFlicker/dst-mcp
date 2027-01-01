//! Build 768999 archive-only integration tests. No game scripts or assets are bundled.
use std::sync::{Arc, OnceLock};

use dst_anim::AnimCatalog;
use dst_core::{Guid, Vec3};
use dst_lua::ScriptsArchive;
use dst_rl::{
    encode_native_v1, extract_native_zero_cheat_view, load_rl_anim_catalog,
    resolve_explicit_scripts_zip, validate_native_masks, TaskConditioning, ZeroCheatView,
};
use dst_sim::{SimConfig, Simulation, WorldInput};
use dst_world::{
    world_tiles, CombatArenaBank, GroundCreep, HydratedEntity, LoadedWorld, RoadManager, ShardKind,
    TopologyGraph, WorldMap,
};

const SEED: u64 = 768999;

fn boot(shard: ShardKind, prefabs: &[&str]) -> Option<(Simulation, Guid)> {
    let tile = if shard == ShardKind::Caves {
        world_tiles::MUD
    } else {
        world_tiles::GRASS
    };
    // Use the actual save/arena hydration path so a missing allowlist entry fails the test.
    let entities = prefabs
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let angle = std::f32::consts::TAU * i as f32 / prefabs.len() as f32;
            HydratedEntity {
                prefab: (*name).to_owned(),
                pos: Vec3::new(18.0 * angle.cos(), 0.0, 18.0 * angle.sin()),
                save_id: None,
                radius: None,
                flags: 0,
                data_lua: None,
                scenario: None,
            }
        })
        .collect();
    let loaded = LoadedWorld::from_parts(
        shard,
        WorldMap::new(64, 64, tile),
        RoadManager::new(),
        TopologyGraph::new(),
        GroundCreep::new(64, 64),
        Vec3::ZERO,
        entities,
    );
    // Illuminate the test circle so ordinary visible prefabs reach the actor's view.
    boot_loaded(loaded, [0.6; 3])
}

fn boot_loaded(loaded: LoadedWorld, ambient: [f32; 3]) -> Option<(Simulation, Guid)> {
    let shard = loaded.shard;
    let spawn = loaded.spawn_pos;
    let count = loaded.entities.len();
    static SCRIPTS: OnceLock<Arc<ScriptsArchive>> = OnceLock::new();
    static ANIMS: OnceLock<Arc<AnimCatalog>> = OnceLock::new();
    let strict = std::env::var("DST_REQUIRE_LIVE_TESTS")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let Some(zip) = resolve_explicit_scripts_zip(
        std::env::var_os("DST_SCRIPTS_ZIP"),
        &[
            std::path::Path::new("../../.local/scripts.zip"),
            std::path::Path::new("../../../../.local/scripts.zip"),
        ],
    )
    .unwrap() else {
        assert!(!strict, "roster parity requires scripts.zip");
        eprintln!("SKIP roster parity (set DST_SCRIPTS_ZIP)");
        return None;
    };
    let scripts = SCRIPTS.get_or_init(|| Arc::new(ScriptsArchive::load_zip(&zip).unwrap()));
    let anims = ANIMS.get_or_init(|| load_rl_anim_catalog(None, strict, SEED, shard).unwrap());
    let config = SimConfig {
        seed: SEED,
        world: WorldInput::EmptyFlat {
            shard,
            width: loaded.map.width,
            height: loaded.map.height,
            default_tile: loaded.map.get_tile_at_point(spawn.x, spawn.z),
        },
        ambient_rgb: Some(ambient),
        ..SimConfig::default()
    };
    let mut sim =
        Simulation::from_loaded_world(config, loaded, scripts.clone(), anims.clone()).unwrap();
    assert_eq!(sim.world_summary().hydrated_prefab_count, count);
    assert_eq!(sim.world_summary().hydrated_record_count, 0);
    let pg = sim.spawn_prefab("wilson", spawn).unwrap();
    sim.set_player_guid(Some(pg));
    sim.host()
        .lua()
        .load(
            r#"
        ThePlayer = assert(Ents[...])
        table.insert(AllPlayers, ThePlayer)
        ThePlayer.components.inventory:Open()
        assert(TheWorld.state.precipitationrate == 0 and TheWorld.state.iswet == false)
        assert(TheWorld.state.iscave == TheWorld:HasTag("cave"))
        assert(TheWorld.state.startrain == false and TheWorld.state.stopday == false)
        assert(TheWorld.components.uniqueprefabids)
    "#,
        )
        .call::<()>(pg.0)
        .unwrap();
    for (index, guid) in sim.hydrated_guids().to_vec().into_iter().enumerate() {
        sim.wake_entity(guid).unwrap();
        let st = sim.host().state().borrow();
        let rec = st.entities.get(guid).unwrap();
        assert!(rec.valid && rec.awake, "{}", rec.prefab);
        let requested = sim.hydrated_entities()[index].prefab.as_str();
        // Factory aliases like evergreen_* and spiderden_* set the canonical prefab name
        // and select a growth stage.
        let expected_stage = match requested {
            "evergreen_short" => Some(("evergreen", 1)),
            "evergreen_normal" => Some(("evergreen", 2)),
            "evergreen_tall" => Some(("evergreen", 3)),
            "spiderden_2" => Some(("spiderden", 2)),
            "spiderden_3" => Some(("spiderden", 3)),
            _ => None,
        };
        if let Some((canonical, stage)) = expected_stage {
            assert_eq!(rec.prefab, canonical);
            let actual: u8 = sim
                .host()
                .lua()
                .load("return Ents[...].components.growable.stage")
                .call(guid.0)
                .unwrap();
            assert_eq!(actual, stage, "{requested}");
        } else {
            assert_eq!(rec.prefab, requested);
        }
    }
    Some((sim, pg))
}

fn checked_view(sim: &Simulation, pg: Guid) -> ZeroCheatView {
    let view =
        extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
    validate_native_masks(&view).unwrap();
    let encoded = encode_native_v1(&view);
    assert!(encoded.obs.iter().all(|v| v.is_finite()));
    assert!(encoded.masks.iter().all(|&v| v <= 1));
    assert!(view.player.alive && !view.player.is_ghost);
    view
}

fn step(sim: &mut Simulation, pg: Guid) -> ZeroCheatView {
    let mut view = checked_view(sim, pg);
    for _ in 0..18 {
        sim.step_ticks(2)
            .unwrap_or_else(|e| panic!("at tick {}: {e}", sim.tick()));
        view = checked_view(sim, pg);
    }
    view
}

fn exercise(shard: ShardKind, prefabs: &[&str]) {
    let Some((mut sim, pg)) = boot(shard, prefabs) else {
        return;
    };
    let view = step(&mut sim, pg);
    assert_eq!(view.tick, 36);
    assert!(!view.entities.is_empty(), "empty view for {prefabs:?}");
}

#[test]
fn surface() {
    exercise(
        ShardKind::Surface,
        &[
            "beefalo",
            "tallbird",
            "hound",
            "firehound",
            "icehound",
            "pigman",
            "killerbee",
            "lightninggoat",
            "frog",
            "bee",
            "butterfly",
            "otter",
            "catcoon",
            "merm",
        ],
    );
}

#[test]
fn shadows() {
    exercise(
        ShardKind::Caves,
        &[
            "crawlinghorror",
            "terrorbeak",
            "crawlingnightmare",
            "nightmarebeak",
            "ruinsnightmare",
        ],
    );
}

#[test]
fn clockworks() {
    exercise(
        ShardKind::Caves,
        &[
            "rook",
            "bishop",
            "knight",
            "rook_nightmare",
            "bishop_nightmare",
            "knight_nightmare",
        ],
    );
}

#[test]
fn cave_creatures() {
    exercise(
        ShardKind::Caves,
        &[
            "slurper",
            "worm",
            "monkey",
            "bunnyman",
            "tentacle",
            "bigshadowtentacle",
            "bat",
            "slurtle",
            "snurtle",
            "mushgnome",
            "molebat",
        ],
    );
}

#[test]
fn spiders() {
    exercise(
        ShardKind::Caves,
        &[
            "spider",
            "spider_warrior",
            "spider_hider",
            "spider_spitter",
            "spider_dropper",
            "dropperweb",
            "spiderhole",
            "spiderden",
            "spiderden_2",
            "spiderden_3",
            "spidereggsack",
        ],
    );
}

#[test]
fn equipment() {
    exercise(
        ShardKind::Surface,
        &[
            "molehat",
            "minerhat",
            "yellowamulet",
            "hambat",
            "ruins_bat",
            "footballhat",
            "panflute",
            "torch",
            "armormarble",
            "backpack",
            "cane",
            "spear",
            "tentaclespike",
            "slurtlehat",
            "ruinshat",
            "eyebrellahat",
            "pickaxe",
        ],
    );
}

#[test]
fn supplies() {
    exercise(
        ShardKind::Surface,
        &[
            "perogies",
            "blue_cap",
            "green_cap",
            "red_cap",
            "trailmix",
            "butterflymuffin",
            "healingsalve",
            "berries",
            "butterflywings",
            "meat",
            "smallmeat",
            "lightbulb",
            "carrot",
            "monstermeat",
            "pigskin",
        ],
    );
}

#[test]
fn landmarks() {
    exercise(
        ShardKind::Surface,
        &[
            "berrybush",
            "berrybush2",
            "berrybush_juicy",
            "rock1",
            "rock2",
            "rock_flintless",
            "campfire",
            "firepit",
            "pighouse",
            "grass",
            "sapling",
        ],
    );
}

#[test]
fn cave_landmarks() {
    exercise(
        ShardKind::Caves,
        &[
            "rabbithouse",
            "minotaurchest",
            "flower_cave",
            "flower_cave_double",
            "flower_cave_triple",
            "flower_cave_withered",
            "flower_cave_double_withered",
            "flower_cave_triple_withered",
            "fissure",
            "fissure_lower",
            "nightmarelight",
            "cave_fern",
        ],
    );
}

#[test]
fn forest_resources() {
    exercise(
        ShardKind::Surface,
        &[
            "evergreen",
            "evergreen_normal",
            "evergreen_short",
            "evergreen_sparse",
            "evergreen_tall",
            "pinecone",
            "log",
            "axe",
            "armorwood",
            "cutgrass",
            "flint",
            "goldnugget",
            "rocks",
            "twigs",
            "silk",
            "spidergland",
        ],
    );
}

#[test]
fn ruins() {
    exercise(
        ShardKind::Caves,
        &[
            "minotaur",
            "pillar_algae",
            "pillar_cave",
            "pillar_cave_rock",
            "pillar_ruins",
            "pillar_stalactite",
            "lantern",
        ],
    );
}

#[test]
fn equipped_gear_and_play() {
    let Some((mut sim, pg)) = boot(ShardKind::Caves, &[]) else {
        return;
    };
    sim.exec_lua(
        r#"
        local inv = ThePlayer.components.inventory
        local bat = assert(SpawnPrefab("hambat"))
        bat.components.perishable:SetPercent(0.5)
        assert(inv:Equip(bat))
        assert(inv:Equip(assert(SpawnPrefab("molehat"))))
        assert(inv:Equip(assert(SpawnPrefab("yellowamulet"))))
        assert(inv:GiveItem(assert(SpawnPrefab("panflute"))))
    "#,
    )
    .unwrap();
    let view = step(&mut sim, pg);
    assert!(view.player.has_nightvision);
    assert!(view.inv[1].as_ref().unwrap().has_nightvision);
    let bat = view.inv[0].as_ref().unwrap();
    assert_eq!(bat.prefab, "hambat");
    assert_eq!(bat.pct, 0.5);
    assert_eq!(bat.weapon_dmg, 59.5 * 0.75);
    let amulet = view.inv[2].as_ref().unwrap();
    assert_eq!(amulet.prefab, "yellowamulet");
    assert_eq!(amulet.speed_mult, 1.2);
    assert!(amulet.light_active && amulet.light_radius > 0.0);
    let flute = view
        .inv
        .iter()
        .position(|s| s.as_ref().is_some_and(|it| it.prefab == "panflute"))
        .unwrap();
    assert_eq!(view.masks.inv_use_mask[flute], 1);
    assert_eq!(view.masks.inv_use_actions[flute].as_deref(), Some("PLAY"));

    sim.exec_lua(
        r#"assert(ThePlayer.components.inventory:Equip(assert(SpawnPrefab("minerhat"))))"#,
    )
    .unwrap();
    let view = step(&mut sim, pg);
    let lamp = view.inv[1].as_ref().unwrap();
    assert_eq!(lamp.prefab, "minerhat");
    assert!(lamp.light_active && lamp.light_radius > 0.0);
    assert!(!view.player.has_nightvision);

    sim.exec_lua(
        r#"assert(ThePlayer.components.inventory:Equip(assert(SpawnPrefab("footballhat"))))"#,
    )
    .unwrap();
    let view = step(&mut sim, pg);
    let helm = view.inv[1].as_ref().unwrap();
    assert_eq!(helm.prefab, "footballhat");
    assert_eq!(helm.armor_absorb, 0.8);

    sim.exec_lua(
        r#"assert(ThePlayer.components.inventory:Equip(assert(SpawnPrefab("ruins_bat"))))"#,
    )
    .unwrap();
    let view = step(&mut sim, pg);
    let club = view.inv[0].as_ref().unwrap();
    assert_eq!(club.prefab, "ruins_bat");
    assert!((club.weapon_dmg - 59.5).abs() < 1e-3);
    assert!((club.speed_mult - 1.1).abs() < 1e-3);

    sim.exec_lua(
        r#"
        assert(ThePlayer.components.inventory:Equip(assert(SpawnPrefab("cane"))))
        local pig = assert(SpawnPrefab("pigman"))
        pig.Transform:SetPosition(8, 0, 0)
        pig.components.werebeast:SetWere(60)
    "#,
    )
    .unwrap();
    let view = step(&mut sim, pg);
    let cane = view.inv[0].as_ref().unwrap();
    assert_eq!(cane.prefab, "cane");
    assert!((cane.speed_mult - 1.25).abs() < 1e-3);
    assert!(view.entities.iter().any(|e| e.prefab == "pigman" && e.is_hostile));
}

/// A single marked road cell at the center of a 4u tile, with a grid-only web 3u east.
fn narrow_road_arena() -> LoadedWorld {
    let mut bytes = vec![0u8; 64 + 1600 + 4 * 16];
    bytes[..8].copy_from_slice(b"DSTCA001");
    for (offset, value) in [
        (8, 1u32),
        (16, 1),
        (32, 4),
        (36, 1600),
        (40, 16),
        (44, 16),
        (48, 16),
        (52, 16),
    ] {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    let arena = &mut bytes[64..];
    arena[7] = 5;
    for (offset, value) in [(8, 64f32), (12, 1.0), (16, -32.0), (20, -32.0)] {
        arena[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    arena[60..64].copy_from_slice(&4u32.to_le_bytes());
    arena[64..576].fill(0xff);
    for (row, cell) in [(576 + 34 * 8, 34), (1088 + 34 * 8, 37)] {
        arena[row..row + 8].copy_from_slice(&(1u64 << cell).to_le_bytes());
    }
    for (role, anchor) in arena[1600..].as_chunks_mut::<16>().0.iter_mut().enumerate() {
        anchor[..4].copy_from_slice(&(2.0 + role as f32).to_le_bytes());
        anchor[4..8].copy_from_slice(&2f32.to_le_bytes());
        anchor[8..12].copy_from_slice(&5f32.to_le_bytes());
        anchor[12] = role as u8;
        anchor[13] = 0x80 | role as u8;
    }
    let bank = CombatArenaBank::from_bytes(&bytes).unwrap();
    let world = bank.hydrate_arena(0, SEED).unwrap();
    assert_eq!(world.arena_spawns, bank.spawns);
    assert_eq!(world.arena_archetype, Some(5));
    assert_eq!(world.spawn_pos, Vec3::new(2.0, 0.0, 2.0));
    world
}

#[test]
fn arena_subtile_geometry_and_roles() {
    let world = narrow_road_arena();
    assert!(world.roads.is_on_road(&world.map, 2.0, 2.0));
    assert!(!world.roads.is_on_road(&world.map, 3.0, 2.0));
    assert_ne!(world.map.get_tile_at_point(3.0, 2.0), world_tiles::ROAD);
    assert!(world.creep.circles.is_empty());
    assert!(world.creep.on_creep(&world.map, 5.0, 2.0));
    assert!(!world.creep.on_creep(&world.map, 4.99, 2.0));
    let rays = ZeroCheatView::compute_web8(&world.map, &world.creep, 2.0, 2.0, &[]);
    assert_eq!(rays, [0.125, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
}

#[test]
fn arena_subtiles_reach_locomotor_and_native_view() {
    let Some((sim, pg)) = boot_loaded(narrow_road_arena(), [0.6; 3]) else {
        return;
    };
    let view = checked_view(&sim, pg);
    assert!(view.player.on_road && !view.player.on_web);
    assert_eq!(view.env.web8[0], 0.125);
    sim.exec_lua(
        r#"
        local loco = ThePlayer.components.locomotor
        loco:UpdateGroundSpeedMultiplier()
        assert(loco.groundspeedmultiplier == 1.3, tostring(loco.groundspeedmultiplier))
        ThePlayer.Transform:SetPosition(3,0,2)
        loco:UpdateGroundSpeedMultiplier()
        assert(loco.groundspeedmultiplier == 1)
        ThePlayer.Transform:SetPosition(5,0,2)
        loco:UpdateGroundSpeedMultiplier()
        assert(loco.wasoncreep and loco.groundspeedmultiplier == loco.slowmultiplier)
    "#,
    )
    .unwrap();
    let view = checked_view(&sim, pg);
    assert!(view.player.on_web && !view.player.on_road);
    assert_eq!(view.env.web8, [0.0; 8]);
}

#[test]
fn wilson_default_builds_survive_skin_mode_changes() {
    let Some((sim, _)) = boot(ShardKind::Surface, &[]) else {
        return;
    };
    sim.exec_lua(
        r#"
        local skinner = ThePlayer.components.skinner
        skinner:SetSkinMode("ghost_skin")
        assert(skinner.skin_data.ghost_skin == "ghost_wilson_build")
        skinner:SetSkinMode("normal_skin")
        assert(skinner.skin_data.normal_skin == "wilson")
        "#,
    )
    .unwrap();
}

#[test]
fn dark_spawn_has_no_spurious_enterdark() {
    let Some((mut sim, pg)) = boot_loaded(narrow_road_arena(), [0.0; 3]) else {
        return;
    };
    sim.exec_lua(
        r#"
        assert(not ThePlayer.LightWatcher:IsInLight())
        ThePlayer:ListenForEvent("enterdark", function() error("unexpected spawn transition") end)
    "#,
    )
    .unwrap();
    sim.step_tick().unwrap();
    assert!(!checked_view(&sim, pg).player.in_light);
}

#[test]
fn roster_child_effects() {
    let Some((mut sim, pg)) = boot(ShardKind::Caves, &[]) else {
        return;
    };
    for name in [
        "shadow_teleport_in",
        "shadow_teleport_out",
        "shadow_despawn",
        "round_puff_fx_sm",
        "mining_fx",
        "frogsplash",
        "splash_green",
        "bishop_charge_hit",
        "backpack_swap_fx",
        "minerhatlight",
        "yellowamuletlight",
        "slurperlight",
    ] {
        let guid = sim
            .spawn_prefab(name, Vec3::new(8.0, 0.0, 0.0))
            .unwrap_or_else(|e| panic!("spawn {name}: {e}"));
        let st = sim.host().state().borrow();
        let record = st.entities.get(guid).unwrap();
        assert_eq!(record.prefab, name);
    }
    step(&mut sim, pg);
}

#[test]
fn tier_clutter_foods_and_caller_staffs() {
    exercise(
        ShardKind::Surface,
        &[
            "shovel",
            "hammer",
            "razor",
            "charcoal",
            "nitre",
            "rope",
            "boards",
            "cutstone",
            "nightmarefuel",
            "thulecite",
            "thulecite_pieces",
            "gears",
            "redgem",
            "bluegem",
            "purplegem",
            "orangegem",
            "yellowgem",
            "greengem",
            "cookedmeat",
            "meat_dried",
            "smallmeat_dried",
            "monstermeat_dried",
            "honeyham",
            "bonestew",
            "meatballs",
            "cookedmonstermeat",
            "berries_cooked",
            "carrot_cooked",
            "blue_cap_cooked",
            "green_cap_cooked",
            "cave_banana",
            "cave_banana_cooked",
            "wormlight",
            "wormlight_lesser",
            "livinglog",
            "cutlichen",
            "bandage",
            "piggyback",
            "heatrock",
            "umbrella",
            "strawhat",
            "tophat",
            "winterhat",
            "sewing_kit",
            "seeds",
            "petals",
            "beefalowool",
            "stinger",
            "houndstooth",
            "ash",
            "poop",
            "guano",
            "foliage",
            "batwing",
            "slurtleslime",
            "slurper_pelt",
            "yellowstaff",
            "opalstaff",
        ],
    );
    // Verify yellowstaff / opalstaff point-cast mask & execution + glow berries.
    let Some((mut sim, pg)) = boot(ShardKind::Caves, &[]) else {
        return;
    };
    sim.exec_lua(
        r#"
        local inv = ThePlayer.components.inventory
        local ys = assert(SpawnPrefab("yellowstaff"))
        assert(inv:GiveItem(ys))
        local os = assert(SpawnPrefab("opalstaff"))
        assert(inv:GiveItem(os))
        local wb = assert(SpawnPrefab("wormlight"))
        assert(inv:GiveItem(wb))
    "#,
    )
    .unwrap();
    // Stowed point-only staffs must NOT advertise broken inventory CASTSPELL.
    let view = checked_view(&sim, pg);
    for s in 3..32 {
        if let Some(it) = &view.inv[s] {
            if matches!(it.prefab.as_str(), "yellowstaff" | "opalstaff") {
                assert_eq!(
                    view.masks.inv_use_mask[s], 0,
                    "stowed {} must not advertise inventory CASTSPELL",
                    it.prefab
                );
            }
        }
    }
    // Equip yellowstaff -> slot 0 advertises point-targeted CASTSPELL with finite target.
    sim.exec_lua(
        r#"
        local inv = ThePlayer.components.inventory
        for i = 1, inv:GetNumSlots() do
            local it = inv:GetItemInSlot(i)
            if it and it.prefab == "yellowstaff" then
                assert(inv:Equip(it))
                break
            end
        end
    "#,
    )
    .unwrap();
    let view = checked_view(&sim, pg);
    assert_eq!(view.masks.inv_use_mask[0], 1);
    assert_eq!(view.masks.inv_use_actions[0].as_deref(), Some("CASTSPELL"));
    assert!(view.inv[0].as_ref().unwrap().toss_target.is_some());
    let act = dst_rl::NativeAction {
        move_dir: 0,
        verb: dst_rl::NativeVerb::InvUse as u8,
        arg1: 0,
        arg2: 0,
    };
    let rpcs = dst_rl::translate_native_action(&act, &view).unwrap();
    for rpc in rpcs {
        dst_rl::dispatch_client_rpc(&mut sim, &rpc).unwrap();
    }
    for _ in 0..75 {
        sim.step_tick().unwrap();
    }
    let has_star: bool = sim
        .host()
        .lua()
        .load(
            r#"
            for _, e in pairs(Ents) do
                if e and e:IsValid() and e.prefab == "stafflight" then return true end
            end
            return false
        "#,
        )
        .eval()
        .unwrap();
    assert!(has_star, "yellowstaff CASTSPELL should spawn stafflight");
}
