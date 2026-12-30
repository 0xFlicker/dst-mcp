use dst_anim::AnimCatalog;
use dst_core::{collision, Guid, Vec3};
use dst_lua::{HostState, ScriptsArchive};
use dst_replay::{
    entity_flags, player_flags, EventKind, MapOverlaySnap, ReplayEvent, ReplayReader, RlStepSnap,
    REPLAY_VERSION,
};
use dst_sim::{
    replay_bridge::{build_static_world, classify_event_kind, FrameReplayExtras},
    SimConfig, SimRpc, Simulation,
};
use dst_world::{CreepCircle, LightEmitter, ShardKind, SubtileArenaMask};
use std::sync::Arc;

#[test]
fn arena_geometry_includes_mask_only_web_cells() {
    let mut st = HostState::new(1, ShardKind::Arena);
    let guid = st.entities.create();
    let body = st.physics.create_body(guid);
    st.physics.set_cylinder(body, 1.25, 2.0);
    st.physics.set_collision_group(body, collision::OBSTACLES);
    let rec = st.entities.get_mut(guid).unwrap();
    rec.physics_body = Some(body);
    rec.prefab = "rock1".into();
    let mut light = LightEmitter::new(Guid(900001));
    light.enabled = true;
    light.radius = 4.0;
    light.pos = Vec3::new(2.0, 0.0, 8.0);
    st.lights.upsert_emitter(light);
    st.creep.upsert_circle(CreepCircle {
        guid: Guid(900002),
        x: 0.0,
        z: 0.0,
        radius: 2.0,
        spawner_guid: None,
    });
    let mut web_grid = [0; 64];
    web_grid[32] = 1 << 32;
    web_grid[7] = 1 << 42;
    st.map.subtile_override = Some(SubtileArenaMask {
        origin_x: -32.0,
        origin_z: -32.0,
        grid_res: 1.0,
        dim: 64,
        passable_grid: [u64::MAX; 64],
        road_grid: [0; 64],
        web_grid,
    });
    let world = build_static_world(&st);
    assert_eq!(world.static_obstacles[0].radius, 1.25);
    assert_eq!(world.static_lights[0].z, 8.0);
    assert_eq!(world.static_webs.len(), 2);
    assert_eq!(world.static_webs[0].radius, 2.0);
    assert_eq!(
        (world.static_webs[1].x, world.static_webs[1].z),
        (10.5, -24.5)
    );
}

#[test]
fn event_categories() {
    for (name, kind) in [
        ("killed", EventKind::Kill),
        ("playerdied", EventKind::Death),
        ("builditem", EventKind::Craft),
        ("buildstructure", EventKind::Craft),
        ("itemget", EventKind::Pickup),
        ("gotnewitem", EventKind::Pickup),
    ] {
        assert_eq!(classify_event_kind(name), kind);
    }
}

#[test]
fn real_lua_visibility_and_v2_telemetry_roundtrip() {
    let Some(zip) = std::env::var_os("DST_SCRIPTS_ZIP") else {
        eprintln!("SKIP replay visibility: DST_SCRIPTS_ZIP unavailable");
        return;
    };
    let path = std::env::temp_dir().join(format!(
        "dst-replay-visibility-{}.dstreplay",
        std::process::id()
    ));
    let mut sim = Simulation::new(
        SimConfig {
            enable_activation_hysteresis: false,
            record_replay: Some(path.clone()),
            ambient_rgb: Some([1.0; 3]),
            ..Default::default()
        },
        Arc::new(ScriptsArchive::load_zip(std::path::Path::new(&zip)).unwrap()),
        Arc::new(AnimCatalog::empty()),
    )
    .unwrap();
    let (player, spider, loot): (u32, u32, u32) = sim
        .host()
        .lua()
        .load(
            r#"
        local w = SpawnPrefab("wilson")
        w.Transform:SetPosition(0,0,0)
        ThePlayer = w
        table.insert(AllPlayers,w)
        local inv = w.components.inventory
        local axe = SpawnPrefab("axe")
        inv:GiveItem(axe)
        inv:Equip(axe)
        local tree = CreateEntity("test_tree")
        tree.entity:AddTransform()
        tree:AddComponent("workable")
        tree.components.workable:SetWorkAction(ACTIONS.CHOP)
        tree.components.workable:SetWorkLeft(5)
        tree.Transform:SetPosition(1,0,0)
        local chop = BufferedAction(w,tree,ACTIONS.CHOP,axe)
        assert(chop:Do())
        local pack = SpawnPrefab("backpack")
        inv:GiveItem(pack)
        inv:Equip(pack)
        local food = SpawnPrefab("carrot")
        food.components.perishable:SetPercent(0.5)
        inv:GiveItem(food,15)
        local lamp = SpawnPrefab("lantern")
        lamp.components.fueled:SetPercent(0.4)
        inv:GetOverflowContainer():GiveItem(lamp,8)
        local spider = SpawnPrefab("spider")
        spider.Transform:SetPosition(6,0,0)
        spider.components.combat:SetTarget(w)
        local loot = SpawnPrefab("carrot")
        loot.Transform:SetPosition(2,0,0)
        w.components.temperature:SetTemperature(31)
        w.components.moisture:DoDelta(25)
        w:AddTag("busy")
        return w.GUID,spider.GUID,loot.GUID
    "#,
        )
        .eval()
        .unwrap();
    sim.set_player_guid(Some(Guid(player)));
    let frame = sim.capture_replay_frame().unwrap();
    let p = frame.player.unwrap();
    assert_eq!(p.temperature, 31.0);
    assert!((p.moisture - 0.25).abs() < 0.001);
    assert!(p.vis_radius.is_finite() && p.vis_radius > 0.0);
    assert_ne!(p.flags & player_flags::BUSY, 0);
    assert!(p.tags.iter().any(|t| t == "busy"));
    let axe = p.inventory.iter().find(|i| i.slot == 0).unwrap();
    assert_eq!(axe.prefab, "axe");
    assert!(axe.pct > 0.0 && axe.pct < 1.0);
    assert_eq!(axe.pct, p.equip[0].as_ref().unwrap().pct);
    assert_ne!(p.flags & player_flags::WEARING_BACKPACK, 0);
    for (slot, name, pct) in [
        (2, "backpack", 1.0),
        (17, "carrot", 0.5),
        (25, "lantern", 0.4),
    ] {
        let item = p.inventory.iter().find(|i| i.slot == slot).unwrap();
        assert_eq!(item.prefab, name);
        assert_eq!(item.pct, pct);
    }
    let mob = frame.entities.iter().find(|e| e.guid.0 == spider).unwrap();
    let expected = entity_flags::TARGETING | entity_flags::CAN_ATTACK | entity_flags::CAN_SEE;
    assert_eq!(mob.flags & expected, expected, "{mob:?}");
    assert_ne!(
        frame
            .entities
            .iter()
            .find(|e| e.guid.0 == loot)
            .unwrap()
            .flags
            & entity_flags::LOOT,
        0
    );
    sim.exec_lua("TheSim:SetAmbientColour(0,0,0)").unwrap();
    let dark = sim.capture_replay_frame().unwrap();
    let mob = dark.entities.iter().find(|e| e.guid.0 == spider).unwrap();
    assert_eq!(
        mob.flags & (entity_flags::CAN_SEE | entity_flags::TARGETING),
        0
    );
    sim.exec_lua("ThePlayer.components.playervision:PushForcedNightVision('test', 1)")
        .unwrap();
    let nv = sim.capture_replay_frame().unwrap();
    assert_eq!(nv.player.unwrap().vis_radius, 34.0);
    assert!(nv
        .entities
        .iter()
        .any(|e| e.guid.0 == spider && e.flags & entity_flags::CAN_SEE != 0));
    sim.exec_lua("ThePlayer:AddTag('inked')").unwrap();
    let ink = sim.capture_replay_frame().unwrap();
    assert_eq!(ink.player.unwrap().vis_radius, 0.0);
    assert!(ink
        .entities
        .iter()
        .all(|e| e.flags & entity_flags::CAN_SEE == 0));
    sim.exec_lua(
        "ThePlayer:RemoveTag('inked'); TheSim:SetAmbientColour(1,1,1); ThePlayer:RemoveTag('busy')",
    )
    .unwrap();
    let step = RlStepSnap {
        verb_name: "move".into(),
        reward: 0.5,
        ..Default::default()
    };
    let overlay = MapOverlaySnap {
        target: "rock1".into(),
        ..Default::default()
    };
    sim.set_next_frame_extras(FrameReplayExtras {
        rl_step: Some(step.clone()),
        map_overlay: Some(overlay.clone()),
        extra_events: vec![ReplayEvent {
            kind: EventKind::RpcQueued,
            detail: "external".into(),
            ..Default::default()
        }],
        ent_slots: vec![(spider, 7)],
    });
    sim.enqueue_rpc(0, SimRpc::StopWalking);
    sim.exec_lua(&format!("_DST_SIM_TRACE_EVENT({spider},'spider','death',''); _DST_SIM_TRACE_EVENT({player},'wilson','death','')")).unwrap();
    // No graphics archive is needed for replay telemetry.
    {
        let mut st = sim.host().state().borrow_mut();
        let ids: Vec<_> = st.entities.iter_valid().map(|r| r.guid).collect();
        for id in ids {
            st.entities.get_mut(id).unwrap().awake = false;
        }
    }
    sim.step_ticks(2).unwrap();
    sim.finish_replay().unwrap();
    assert_eq!(REPLAY_VERSION, 2);
    let mut reader = ReplayReader::open(&path).unwrap();
    let first = reader.frame_by_index(0).unwrap();
    assert_eq!(first.rl_step.as_ref(), Some(&step));
    assert_eq!(first.map_overlay.as_ref(), Some(&overlay));
    assert_eq!(
        first
            .entities
            .iter()
            .find(|e| e.guid.0 == spider)
            .unwrap()
            .slot,
        Some(7)
    );
    for kind in [
        EventKind::Kill,
        EventKind::Death,
        EventKind::RpcDelivered,
        EventKind::RpcQueued,
    ] {
        assert!(first.events.iter().any(|e| e.kind == kind), "{kind:?}");
    }
    assert_eq!(
        first
            .events
            .iter()
            .filter(|e| e.kind == EventKind::RpcQueued)
            .count(),
        2
    );
    let second = reader.frame_by_index(1).unwrap();
    assert!(second.rl_step.is_none() && second.map_overlay.is_none());
    assert!(second.entities.iter().all(|e| e.slot.is_none()));
    assert!(second
        .events
        .iter()
        .all(|e| !matches!(e.kind, EventKind::RpcDelivered | EventKind::RpcQueued)));
    std::fs::remove_file(path).unwrap();
}
