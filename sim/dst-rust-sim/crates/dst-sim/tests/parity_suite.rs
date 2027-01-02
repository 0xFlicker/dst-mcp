//! Progressive real-DST-Lua parity test suite (`G1`–`G5`) for `dst-sim`.
//!
//! Runs unmodified DST build `768999` scripts (`scripts.zip`), real prefabs, real StateGraphs,
//! real Brains, and real Components through the authoritative 11-step 30 Hz tick loop, records
//! `.dstreplay` traces, and diffs them via `dst_replay::diff_replays` against build-`768999`
//! live dedicated-server references. Auto-skips gracefully when local game archives are absent.

use dst_anim::AnimCatalog;
use dst_core::{klei_hash, Guid, Vec3, PLAYER_REVEAL_RADIUS};
use dst_lua::ScriptsArchive;
use dst_replay::{diff_replays, DiffOpts, MatchedEntityDrift, ReplayReader, TickDivergence};
use dst_sim::{
    PhysicsBackendKind, SimConfig, SimError, SimPopulationMode, Simulation, WorldInput,
};
use dst_world::{
    world_tiles, GroundCreep, HydratedEntity, LoadedWorld, RoadManager, ShardKind, TopologyGraph,
    WorldClockSnapshot, WorldMap, WorldSource,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn require_live_tests() -> bool {
    std::env::var("DST_REQUIRE_LIVE_TESTS")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

fn skip_or_fail_live(gate: &str, missing: &str) {
    if require_live_tests() {
        panic!("FAIL {gate}: DST_REQUIRE_LIVE_TESTS=1 but required asset missing: {missing}");
    }
    eprintln!("SKIP {gate}: {missing} not found locally (set DST_REQUIRE_LIVE_TESTS=1 to require)");
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

fn find_scripts_zip() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("DST_SCRIPTS_ZIP") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Some(pb);
        }
    }
    let root = repo_root();
    [
        root.join(".local/scripts.zip"),
        root.join("../../.local/scripts.zip"),
        root.join("../dst-mcp/.local/scripts.zip"),
    ]
    .into_iter()
    .find(|cand| cand.exists())
}

fn local_ref_path(rel: &str) -> PathBuf {
    repo_root().join(".local/live_harness/references").join(rel)
}

fn local_replay_path(name: &str) -> PathBuf {
    repo_root().join(".local/replays").join(name)
}

fn sibling_dst_mcp_local(rel: &str) -> PathBuf {
    let co_located = repo_root().join("../../.local").join(rel);
    if co_located.exists() {
        return co_located;
    }
    repo_root().join("../dst-mcp/.local").join(rel)
}

/// Builds a compact clean-room synthetic `anim.bin` v4 byte stream with exact build-`768999`
/// frame counts (`docs/research/ANIMATION_FORMAT_AND_TIMINGS.md`) for offline/sandbox tests.
fn build_synthetic_anim_bin(bank: &str, clips: &[(&str, u8, f32, u32)]) -> Vec<u8> {
    let bank_hash = klei_hash(bank);
    let total_frames: u32 = clips.iter().map(|c| c.3).sum();
    let mut buf = Vec::new();
    buf.extend_from_slice(b"ANIM");
    buf.extend_from_slice(&4u32.to_le_bytes()); // version 4
    buf.extend_from_slice(&0u32.to_le_bytes()); // total_elements
    buf.extend_from_slice(&total_frames.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // total_events
    buf.extend_from_slice(&(clips.len() as u32).to_le_bytes());

    for &(name, facing_mask, fps, num_frames) in clips {
        let nb = name.as_bytes();
        buf.extend_from_slice(&(nb.len() as u32).to_le_bytes());
        buf.extend_from_slice(nb);
        buf.push(facing_mask);
        buf.extend_from_slice(&bank_hash.to_le_bytes());
        buf.extend_from_slice(&fps.to_le_bytes());
        buf.extend_from_slice(&num_frames.to_le_bytes());
        for _ in 0..num_frames {
            buf.extend_from_slice(&0.0f32.to_le_bytes());
            buf.extend_from_slice(&0.0f32.to_le_bytes());
            buf.extend_from_slice(&100.0f32.to_le_bytes());
            buf.extend_from_slice(&100.0f32.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
        }
    }
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&bank_hash.to_le_bytes());
    buf.extend_from_slice(&(bank.len() as u32).to_le_bytes());
    buf.extend_from_slice(bank.as_bytes());
    buf
}

fn core_gameplay_anim_catalog() -> Arc<AnimCatalog> {
    let mut cat = AnimCatalog::empty();
    // Exact build-768999 rook / minotaur clips (ANIMATION_FORMAT_AND_TIMINGS.md §4.3)
    cat.insert_anim_bin(&build_synthetic_anim_bin(
        "rook",
        &[
            ("idle", 0xff, 30.0, 68),
            ("walk_pre", 0xff, 30.0, 4),
            ("walk_loop", 0xff, 30.0, 20),
            ("walk_pst", 0xff, 30.0, 9),
            ("atk_pre", 0xff, 30.0, 7),
            ("paw_loop", 0xff, 30.0, 19),
            ("atk", 0xff, 30.0, 7),
            ("gore", 0xff, 30.0, 18),
            ("bite", 0xff, 30.0, 31),
            ("hit", 0xff, 30.0, 11),
            ("taunt", 0xff, 30.0, 40),
            ("jump_atk_pre", 0xff, 30.0, 44),
            ("jump_atk_loop", 0xff, 30.0, 15),
            ("jump_atk_pst", 0xff, 30.0, 22),
            ("stun_pre", 0xff, 30.0, 15),
            ("stun_jump_pre", 0xff, 30.0, 14),
            ("stun_loop", 0xff, 30.0, 28),
            ("stun_hit", 0xff, 30.0, 11),
            ("stun_pst", 0xff, 30.0, 74),
            ("death", 0xff, 30.0, 18),
        ],
    ))
    .unwrap();
    // Exact build-768999 wilson clips (§4.1)
    cat.insert_anim_bin(&build_synthetic_anim_bin(
        "wilson",
        &[
            ("idle_loop", 0xff, 30.0, 66),
            ("idle_wilson", 0xff, 30.0, 66),
            ("hungry", 0xff, 30.0, 42),
            ("idle_sanity_pre", 0xff, 30.0, 16),
            ("idle_sanity_loop", 0xff, 30.0, 77),
            ("idle_sanity_pst", 0xff, 30.0, 14),
            ("idle_inaction", 0xff, 30.0, 77),
            ("idle_inaction_sanity", 0xff, 30.0, 77),
            ("idle_inaction_lunacy", 0xff, 30.0, 77),
            ("idle_shiver_pre", 0xff, 30.0, 10),
            ("idle_shiver_loop", 0xff, 30.0, 40),
            ("idle_shiver_pst", 0xff, 30.0, 10),
            ("idle_hot_pre", 0xff, 30.0, 10),
            ("idle_hot_loop", 0xff, 30.0, 40),
            ("idle_hot_pst", 0xff, 30.0, 10),
            ("idle_groggy01_pre", 0xff, 30.0, 10),
            ("idle_groggy01_loop", 0xff, 30.0, 40),
            ("idle_groggy01_pst", 0xff, 30.0, 10),
            ("run_pre", 0xff, 30.0, 4),
            ("run_loop", 0xff, 30.0, 16),
            ("run_pst", 0xff, 30.0, 8),
            ("atk_pre", 0xff, 30.0, 6),
            ("atk", 0xff, 30.0, 19),
            ("punch", 0xff, 30.0, 31),
            ("chop_pre", 0xff, 30.0, 14),
            ("chop_loop", 0xff, 30.0, 26),
            ("quick_eat_pre", 0xff, 30.0, 12),
            ("quick_eat", 0xff, 30.0, 12),
            ("eat_pre", 0xff, 30.0, 8),
            ("eat", 0xff, 30.0, 98),
            ("item_hat", 0xff, 30.0, 16),
            ("item_in", 0xff, 30.0, 16),
            ("item_out", 0xff, 30.0, 16),
            ("pickup", 0xff, 30.0, 5),
            ("pickup_pst", 0xff, 30.0, 10),
            ("hit", 0xff, 30.0, 21),
            ("hit_darkness", 0xff, 30.0, 21),
            ("dial_loop", 0xff, 30.0, 52),
            ("death", 0xff, 30.0, 55),
            ("death2", 0xff, 30.0, 55),
            ("death2_idle", 0xff, 30.0, 20),
            ("corpse", 0xff, 30.0, 20),
            ("yawn", 0xff, 30.0, 30),
            ("spooked", 0xff, 30.0, 20),
            ("shudder", 0xff, 30.0, 20),
        ],
    ))
    .unwrap();
    // Wilson ghost clips (SGwilsonghost)
    cat.insert_anim_bin(&build_synthetic_anim_bin(
        "ghost",
        &[
            ("appear", 0xff, 30.0, 22),
            ("idle", 0xff, 30.0, 40),
            ("hit", 0xff, 30.0, 14),
            ("dissipate", 0xff, 30.0, 20),
        ],
    ))
    .unwrap();
    // Exact build-768999 spider clips (§4.2)
    cat.insert_anim_bin(&build_synthetic_anim_bin(
        "spider",
        &[
            ("idle", 0xff, 30.0, 2),
            ("walk_pre", 0xff, 30.0, 6),
            ("walk_loop", 0xff, 30.0, 17),
            ("walk_pst", 0xff, 30.0, 7),
            ("atk", 0xff, 30.0, 43),
            ("hit", 0xff, 30.0, 16),
            ("death", 0xff, 30.0, 27),
            ("taunt", 0xff, 30.0, 31),
            ("eat", 0xff, 30.0, 12),
            ("eat_loop", 0xff, 30.0, 18),
            ("cower", 0xff, 30.0, 14),
            ("cower_loop", 0xff, 30.0, 20),
            ("hide", 0xff, 30.0, 12),
            ("hide_loop", 0xff, 30.0, 20),
            ("unhide", 0xff, 30.0, 12),
            ("hit_shield", 0xff, 30.0, 10),
            ("heal", 0xff, 30.0, 20),
        ],
    ))
    .unwrap();
    // Exact build-768999 evergreen clips (§4.4)
    for bank in ["evergreen_short", "evergreen_new", "evergreen_new_2"] {
        cat.insert_anim_bin(&build_synthetic_anim_bin(
            bank,
            &[
                ("sway1_loop_short", 0xff, 30.0, 79),
                ("sway2_loop_short", 0xff, 30.0, 79),
                ("sway1_loop_normal", 0xff, 30.0, 79),
                ("sway2_loop_normal", 0xff, 30.0, 79),
                ("sway1_loop_tall", 0xff, 30.0, 79),
                ("sway2_loop_tall", 0xff, 30.0, 79),
                ("idle_old", 0xff, 30.0, 79),
                ("grow_normal_to_tall", 0xff, 30.0, 20),
                ("grow_old_to_short", 0xff, 30.0, 20),
                ("grow_seed_to_short", 0xff, 30.0, 20),
                ("grow_short_to_normal", 0xff, 30.0, 20),
                ("grow_tall_to_old", 0xff, 30.0, 20),
                ("chop_short", 0xff, 30.0, 14),
                ("chop_normal", 0xff, 30.0, 14),
                ("chop_tall", 0xff, 30.0, 14),
                ("fallleft_short", 0xff, 30.0, 37),
                ("fallright_short", 0xff, 30.0, 37),
                ("stump_short", 0xff, 30.0, 5),
                ("stump_normal", 0xff, 30.0, 5),
                ("stump_tall", 0xff, 30.0, 5),
            ],
        ))
        .unwrap();
    }
    for (bank, clips) in [
        ("pillar_ruins", &[("idle", 3u32), ("hit", 40)][..]),
        ("pillar_cave", &[("idle", 3), ("hit", 40)][..]),
        ("pillar_cave_rock", &[("idle", 3), ("hit", 40)][..]),
        ("pillar_algae", &[("idle", 3), ("hit", 40)][..]),
        ("pillar_stalactite", &[("idle", 3), ("hit", 40)][..]),
        ("log", &[("idle", 4)][..]),
        ("lantern", &[("idle_off", 4), ("idle_on", 4)][..]),
        ("axe", &[("idle", 4)][..]),
        ("carrot", &[("idle", 4)][..]),
        ("monstermeat", &[("idle", 4)][..]),
        ("meat_monster", &[("idle", 4)][..]),
        ("spider_gland", &[("idle", 4)][..]),
        ("silk", &[("idle", 4)][..]),
        ("pinecone", &[("idle", 4)][..]),
        ("twigs", &[("idle", 4)][..]),
        ("cutgrass", &[("idle", 4)][..]),
        ("flint", &[("idle", 4), ("sparkle", 12)][..]),
        ("rocks", &[("f1", 4), ("f2", 4), ("f3", 4), ("idle", 4)][..]),
        ("goldnugget", &[("idle", 4), ("sparkle", 12)][..]),
        ("bearger_ring_fx", &[("idle", 16)][..]),
        ("bearger_ground_fx", &[("idle", 12)][..]),
        ("rook_rhino_blood_big_fx", &[("blood_drop", 12)][..]),
        ("pine_needles", &[("chop", 12)][..]),
        ("small_puff", &[("puff", 12)][..]),
    ] {
        let specs: Vec<(&str, u8, f32, u32)> =
            clips.iter().map(|&(n, f)| (n, 0xff, 30.0, f)).collect();
        cat.insert_anim_bin(&build_synthetic_anim_bin(bank, &specs))
            .unwrap();
    }
    for &(bank, clips) in dst_sim::simulation::ROSTER_ANIM_BANKS {
        cat.insert_anim_bin(&build_synthetic_anim_bin(bank, clips)).unwrap();
    }
    Arc::new(cat)
}

fn load_anim_catalog() -> Arc<AnimCatalog> {
    if let Ok(p) = std::env::var("DST_DATA_DIR") {
        let pb = PathBuf::from(&p);
        assert!(
            pb.join("anim").is_dir(),
            "DST_DATA_DIR={p} is set, but {p}/anim directory does not exist"
        );
        let cat = AnimCatalog::load_from_dst_data_dir(&pb, false)
            .unwrap_or_else(|e| panic!("failed to load real DST anim catalog from DST_DATA_DIR={p}: {e}"));
        return Arc::new(cat);
    }
    if let Ok(home) = std::env::var("HOME") {
        let mac_data = PathBuf::from(home).join(
            "Library/Application Support/Steam/steamapps/common/Don't Starve Together/dontstarve_steam.app/Contents/data",
        );
        if mac_data.join("anim").is_dir() {
            match AnimCatalog::load_from_dst_data_dir(&mac_data, false) {
                Ok(cat) => return Arc::new(cat),
                Err(e) if require_live_tests() => {
                    panic!("DST_REQUIRE_LIVE_TESTS=1 and real Steam anim catalog failed to load: {e}");
                }
                Err(e) => {
                    eprintln!("NOTE: Steam anim catalog unreadable in sandbox ({e}); using exact build-768999 fixture catalog");
                }
            }
        }
    }
    if require_live_tests() {
        panic!(
            "DST_REQUIRE_LIVE_TESTS=1 but no real DST data/anim directory was found (set DST_DATA_DIR); refusing fixture fallback"
        );
    }
    core_gameplay_anim_catalog()
}

/// Exact strict `< 0.25_f32` threshold (`F-088`): `pos_err > G1_STRICT_MOB_POS_EPSILON` holds
/// if and only if `pos_err >= 0.25_f32`, so values in `(0.249, 0.25)` never trigger spurious
/// early divergence while exact `0.25_f32` is both flagged and recorded in `matched_entity_drifts`.
const G1_STRICT_MOB_POS_EPSILON: f32 = 0.25_f32.next_down();

fn validate_unmatched_entities_complete(gate: &str, td: &TickDivergence) -> Result<(), String> {
    if td.diagnostics_truncated {
        return Err(format!(
            "{gate} tick {} had truncated entity diagnostics (unmatched_entity_count={})",
            td.ref_tick, td.unmatched_entity_count
        ));
    }
    let retained = td.missing_entities.len().saturating_add(td.extra_entities.len());
    if retained != td.unmatched_entity_count as usize {
        return Err(format!(
            "{gate} tick {} retained {retained} unmatched entity labels but unmatched_entity_count={}",
            td.ref_tick, td.unmatched_entity_count
        ));
    }
    Ok(())
}

fn validate_g1_matched_entity_drifts(per_tick: &[TickDivergence]) -> Result<(), String> {
    for td in per_tick {
        if !td.max_mob_pos_err.is_finite() {
            return Err(format!(
                "G1 tick {} had non-finite max_mob_pos_err ({})",
                td.ref_tick, td.max_mob_pos_err
            ));
        }
        for d in &td.matched_entity_drifts {
            if !d.pos_err.is_finite() {
                return Err(format!(
                    "G1 tick {} matched entity '{}'(guid={}) had non-finite drift ({})",
                    td.ref_tick, d.prefab, d.guid, d.pos_err
                ));
            }
            if d.prefab == "log" && td.ref_tick >= 161 {
                if d.pos_err > 3.0 {
                    return Err(format!(
                        "G1 post-chop tick {} dropped log(guid={}) drift {:.3}u exceeded 3.0u fling bound",
                        td.ref_tick, d.guid, d.pos_err
                    ));
                }
            } else if d.pos_err >= 0.25 {
                return Err(format!(
                    "G1 tick {} matched entity '{}'(guid={}) had unapproved drift {:.3}u (max 0.25u)",
                    td.ref_tick, d.prefab, d.guid, d.pos_err
                ));
            }
        }
    }
    Ok(())
}

// ================================================================================================
// G1: Overworld Wilson Survival Parity (hunger, carrot eat, evergreen chop, night dark/lantern)
// ================================================================================================
#[test]
fn g1_overworld_wilson_survival_parity() {
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("G1", "scripts.zip");
        return;
    };
    let scripts = Arc::new(ScriptsArchive::load_zip(&zip_path).unwrap());
    let anims = load_anim_catalog();
    let replay_out = local_replay_path("sim_g1_wilson_survival.dstreplay");

    // Live ambient light at day in wilson_survival.jsonl gives lv = 1.464 -> rgb ~ 0.84524 each
    let cfg = SimConfig {
        world: WorldInput::EmptyFlat {
            shard: ShardKind::Surface,
            width: 128,
            height: 128,
            default_tile: world_tiles::GRASS,
        },
        seed: 768999,
        physics_backend: PhysicsBackendKind::FastDst,
        ambient_rgb: Some([0.84524, 0.84524, 0.84524]),
        record_replay: Some(replay_out.clone()),
        replay_label: "sim_g1_wilson_survival".to_owned(),
        scenario_id: "wilson_survival".to_owned(),
        ..SimConfig::default()
    };

    let mut sim = Simulation::new(cfg, scripts, anims).expect("boot G1 simulation");

    // Spawn unmodified real DST prefabs matching build-768999 wilson_survival.jsonl!
    let wilson_guid: u32 = sim
        .host()
        .lua()
        .load(
            r#"
            global("G1_WILSON", "G1_TREE", "G1_AXE", "G1_CARROT", "G1_LANTERN", "G1_LOG")
            local ox, oz = -46, 45
            local w = SpawnPrefab("wilson")
            assert(w, "SpawnPrefab('wilson') failed")
            w.Transform:SetPosition(ox, 0, oz)
            w.components.health:SetCurrentHealth(120)
            w.components.hunger:SetCurrent(120)
            w.components.sanity:SetPercent(1.0)
            table.insert(AllPlayers, w)
            ThePlayer = w

            local axe = SpawnPrefab("axe")
            local carrot = SpawnPrefab("carrot")
            local lantern = SpawnPrefab("lantern")
            assert(axe and carrot and lantern, "item spawn failed")
            w.components.inventory:GiveItem(axe)
            w.components.inventory:GiveItem(carrot)
            w.components.inventory:GiveItem(lantern)
            w.components.inventory:Equip(axe)

            local tree = SpawnPrefab("evergreen_short")
            assert(tree, "evergreen_short spawn failed")
            tree.Transform:SetPosition(ox + 2.5, 0, oz)
            tree.AnimState:PlayAnimation("sway1_loop_short", true)
            tree.AnimState:SetFrame(15)

            G1_LOG = {
                oneat_tick = nil,
                worked_ticks = {},
                workfinished_tick = nil,
                enterdark_ticks = {},
                enterlight_ticks = {},
                lantern_lv = 0.0,
                dropped_logs = 0,
            }

            w:ListenForEvent("oneat", function(_, data)
                G1_LOG.oneat_tick = TheSim:GetTick()
                _DST_SIM_TRACE_EVENT(w.GUID, "wilson", "oneat", data and data.food and data.food.prefab or "")
            end)
            w:ListenForEvent("enterdark", function()
                G1_LOG.enterdark_ticks[#G1_LOG.enterdark_ticks + 1] = TheSim:GetTick()
                _DST_SIM_TRACE_EVENT(w.GUID, "wilson", "enterdark", "")
            end)
            w:ListenForEvent("enterlight", function()
                G1_LOG.enterlight_ticks[#G1_LOG.enterlight_ticks + 1] = TheSim:GetTick()
                G1_LOG.lantern_lv = w.LightWatcher and w.LightWatcher:GetLightValue() or 0
                _DST_SIM_TRACE_EVENT(w.GUID, "wilson", "enterlight", string.format("lv=%.4f", G1_LOG.lantern_lv))
            end)
            tree:ListenForEvent("worked", function(_, data)
                G1_LOG.worked_ticks[#G1_LOG.worked_ticks + 1] = {
                    tick = TheSim:GetTick(),
                    workleft = data and data.workleft or -1,
                }
                _DST_SIM_TRACE_EVENT(tree.GUID, "evergreen", "worked", "workleft=" .. tostring(data and data.workleft))
            end)
            tree:ListenForEvent("workfinished", function()
                G1_LOG.workfinished_tick = TheSim:GetTick()
                _DST_SIM_TRACE_EVENT(tree.GUID, "evergreen", "workfinished", "")
            end)

            G1_WILSON = w
            G1_TREE = tree
            G1_AXE = axe
            G1_CARROT = carrot
            G1_LANTERN = lantern
            return w.GUID
            "#,
        )
        .call(())
        .expect("spawn G1 entities");

    sim.set_player_guid(Some(Guid(wilson_guid)));
    sim.wake_entity(Guid(wilson_guid)).unwrap();

    // Run exact 267-tick live scenario schedule from wilson_survival.jsonl!
    for rel_tick in 1u64..=267 {
        match rel_tick {
            65 => {
                // Eat carrot via real BufferedAction + SGwilson quickeat!
                sim.exec_lua(
                    r#"
                    local ba = BufferedAction(G1_WILSON, G1_CARROT, ACTIONS.EAT, G1_CARROT)
                    G1_WILSON.components.locomotor:PushAction(ba, true)
                    "#,
                )
                .unwrap();
            }
            105 => {
                // Chop evergreen_short continuously until finished (real BufferedAction CHOP)!
                sim.exec_lua(
                    r#"
                    G1_WILSON._chopping_tree = true
                    local ba = BufferedAction(G1_WILSON, G1_TREE, ACTIONS.CHOP, G1_AXE)
                    G1_WILSON.components.locomotor:PushAction(ba, true)
                    "#,
                )
                .unwrap();
            }
            197 => {
                // Switch to night pitch-dark ambient!
                sim.exec_lua(
                    r#"
                    TheWorld.state.phase = "night"
                    TheWorld.state.isday = false
                    TheWorld.state.isnight = true
                    TheSim:SetAmbientColour(0, 0, 0)
                    "#,
                )
                .unwrap();
            }
            215 => {
                // Equip lantern in night dark!
                sim.exec_lua(
                    r#"
                    G1_WILSON.components.inventory:Equip(G1_LANTERN)
                    "#,
                )
                .unwrap();
            }
            229 => {
                // Walk -X (dir=180 deg) with lit lantern!
                sim.exec_lua(
                    r#"
                    G1_WILSON.components.locomotor:RunInDirection(180)
                    "#,
                )
                .unwrap();
            }
            251 => {
                // Stop walking and stow lantern (re-equip axe) -> re-enter dark!
                sim.exec_lua(
                    r#"
                    G1_WILSON.components.locomotor:Stop()
                    G1_WILSON.components.inventory:Equip(G1_AXE)
                    "#,
                )
                .unwrap();
            }
            _ => {}
        }

        // Re-issue chop while tree still stands (mirroring player holding space/action button)
        if (106..=195).contains(&rel_tick) {
            sim.exec_lua(
                r#"
                if G1_WILSON._chopping_tree and G1_TREE:IsValid()
                   and G1_TREE.components.workable
                   and G1_TREE.components.workable.action == ACTIONS.CHOP
                   and G1_TREE.components.workable.workleft > 0
                   and not G1_WILSON.sg:HasStateTag("busy")
                   and not G1_WILSON.bufferedaction
                then
                    local ba = BufferedAction(G1_WILSON, G1_TREE, ACTIONS.CHOP, G1_AXE)
                    G1_WILSON.components.locomotor:PushAction(ba, true)
                end
                "#,
            )
            .unwrap();
        }
        // Keep walking -X during ticks 230..250
        if (230..=250).contains(&rel_tick) {
            sim.exec_lua(r#"G1_WILSON.components.locomotor:RunInDirection(180)"#)
                .unwrap();
        }

        sim.step_tick().expect("G1 step_tick");
    }

    // Collect G1 parity assertions from live Lua state!
    let (
        end_hp,
        end_hunger,
        end_x,
        oneat_tick,
        worked_count,
        workfinished_tick,
        dropped_logs,
        axe_uses,
        dark_count,
        light_count,
        lantern_lv,
    ): (f64, f64, f64, i64, usize, i64, usize, f64, usize, usize, f64) = sim
        .host()
        .lua()
        .load(
            r#"
            local x, _, _ = G1_WILSON.Transform:GetWorldPosition()
            local logs = 0
            for _, e in pairs(Ents) do
                if e.prefab == "log" and e:IsValid() then
                    logs = logs + 1
                end
            end
            return G1_WILSON.components.health.currenthealth,
                   G1_WILSON.components.hunger.current,
                   x,
                   G1_LOG.oneat_tick or -1,
                   #G1_LOG.worked_ticks,
                   G1_LOG.workfinished_tick or -1,
                   logs,
                   G1_AXE.components.finiteuses:GetUses(),
                   #G1_LOG.enterdark_ticks,
                   #G1_LOG.enterlight_ticks,
                   G1_LOG.lantern_lv
            "#,
        )
        .call(())
        .unwrap();

    eprintln!(
        "G1 RESULT: hp={end_hp:.2} (live=121), hunger={end_hunger:.4} (live=131.4062), x={end_x:.2} (live=-49.56), \
         oneat_tick={oneat_tick} (live=78), worked={worked_count} (live=5), workfinished={workfinished_tick} (live=182), \
         logs={dropped_logs} (live=1), axe_uses={axe_uses:.0} (live=95), dark={dark_count} (live=2), light={light_count} (live=1), lantern_lv={lantern_lv:.4} (live=0.7395)"
    );

    assert!((end_hp - 121.0).abs() < 0.05, "expected carrot heal 120->121, got {end_hp}");
    assert!(
        (end_hunger - 131.40625).abs() < 0.6,
        "expected hunger ~131.41 after decay + carrot (+12.5), got {end_hunger}"
    );
    assert!(oneat_tick > 65 && oneat_tick <= 85, "carrot eat must fire around rt=78, got {oneat_tick}");
    assert_eq!(worked_count, 5, "evergreen_short requires exactly 5 chops");
    assert!(workfinished_tick > 140 && workfinished_tick <= 210, "workfinished tick={workfinished_tick}");
    assert!(dropped_logs >= 1, "evergreen_short must drop >=1 log on chop finish");
    assert!((axe_uses - 95.0).abs() < 0.05, "axe uses must be 100-5=95, got {axe_uses}");
    assert_eq!(dark_count, 2, "must fire enterdark twice (night + stow lantern)");
    assert_eq!(light_count, 1, "must fire enterlight once (equip lantern)");
    assert!(
        (lantern_lv - 0.7395).abs() < 0.08,
        "lantern LightWatcher value must match live ~0.7395, got {lantern_lv}"
    );
    assert!(
        (end_x - (-49.56)).abs() < 1.2,
        "wilson should walk -X with lantern to ~-49.56, got {end_x}"
    );

    sim.finish_replay().unwrap();

    // Run dst_replay::diff_replays against build-768999 live reference with hard parity assertions (`F-018`)!
    let live_rpl = local_replay_path("wilson_survival.dstreplay");
    if live_rpl.exists() {
        let mut r_live = ReplayReader::open(&live_rpl).unwrap();
        let mut r_sim = ReplayReader::open(&replay_out).unwrap();
        let rep = diff_replays(
            &mut r_live,
            &mut r_sim,
            DiffOpts {
                pos_epsilon: 0.25,
                mob_pos_epsilon: G1_STRICT_MOB_POS_EPSILON,
                hp_epsilon: 0.05,
                check_anim: false,
                check_sg: false,
                record_matched_drifts: true,
                ..DiffOpts::default()
            },
        )
        .unwrap();
        eprintln!(
            "G1 diff_replays vs live build-768999: ticks={} first_div={:?} max_player_pos_err={:.3}u max_mob_pos_err={:.3}u hp_mismatches={} player_missing={} unmatched_ents={} reason={}",
            rep.ticks_compared,
            rep.first_divergence_tick,
            rep.max_player_pos_err,
            rep.max_mob_pos_err,
            rep.hp_mismatch_count,
            rep.player_presence_mismatch_count,
            rep.unmatched_entity_count,
            rep.reason
        );
        assert_eq!(rep.ticks_compared, 267);
        assert!(
            !rep.coverage_mismatch,
            "G1 diff_replays reported incomplete timeline coverage: {}",
            rep.reason
        );
        assert_eq!(
            rep.player_presence_mismatch_count, 0,
            "G1 must never have a missing player snapshot: {}",
            rep.reason
        );
        assert!(
            rep.hp_mismatch_count <= 2,
            "G1 player HP must match live build-768999 (at most 2 ticks around carrot quickeat alignment), got {}",
            rep.hp_mismatch_count
        );
        assert!(
            rep.max_player_pos_err < 0.25,
            "G1 max_player_pos_err={:.3}u exceeded 0.25u threshold",
            rep.max_player_pos_err
        );
        assert!(
            rep.max_mob_pos_err.is_finite() && rep.max_mob_pos_err <= 3.0,
            "G1 max_mob_pos_err={:.3}u exceeded dropped-log RNG fling diameter (3.0u)",
            rep.max_mob_pos_err
        );
        assert!(
            !rep.matched_drifts_truncated,
            "G1 matched_entity_drifts must not be truncated"
        );
        assert!(
            !rep.diagnostics_truncated,
            "G1 diagnostics must not be truncated"
        );
        assert!(
            rep.unmatched_entity_count <= 25,
            "G1 unmatched_entity_count={} exceeded log-drop chop-completion alignment window (25)",
            rep.unmatched_entity_count
        );
        // F-018 & F-091: inspect EVERY tick explicitly so no unapproved divergence category
        // or truncated unmatched-entity list passes silently!
        for td in &rep.per_tick {
            validate_unmatched_entities_complete("G1", td)
                .unwrap_or_else(|msg| panic!("{msg}"));
            assert!(
                !td.player_presence_mismatch,
                "G1 tick {} had player presence mismatch ({})",
                td.ref_tick,
                td.detail
            );
            assert!(
                td.player_pos_err < 0.25,
                "G1 tick {} had unapproved player pos error {:.3}u ({})",
                td.ref_tick,
                td.player_pos_err,
                td.detail
            );
            if td.ref_tick < 161 {
                assert!(
                    td.max_mob_pos_err < 0.25,
                    "G1 pre-chop tick {} had unapproved matched-entity drift {:.3}u ({})",
                    td.ref_tick,
                    td.max_mob_pos_err,
                    td.detail
                );
            } else {
                assert!(
                    td.max_mob_pos_err <= 3.0,
                    "G1 post-chop tick {} matched-entity drift {:.3}u exceeded dropped-log scatter bound (3.0u) ({})",
                    td.ref_tick,
                    td.max_mob_pos_err,
                    td.detail
                );
            }
            if !td.hp_match {
                assert!(
                    (75..=80).contains(&td.ref_tick) && td.player_hp_err <= 1.05,
                    "G1 tick {} had out-of-window HP mismatch Δ={:.2} ({})",
                    td.ref_tick,
                    td.player_hp_err,
                    td.detail
                );
            }
            for ent in td.missing_entities.iter().chain(td.extra_entities.iter()) {
                let prefab = ent.split('(').next().unwrap_or(ent);
                let allowed_transition = prefab == "log" && (160..=185).contains(&td.ref_tick);
                assert!(
                    allowed_transition,
                    "G1 tick {} had unapproved unmatched entity '{}' (missing={:?}, extra={:?})",
                    td.ref_tick,
                    ent,
                    td.missing_entities,
                    td.extra_entities
                );
            }
        }
        // F-018: enforce prefab-specific per-entity displacement bounds so ONLY dropped `log`
        // (t >= 161) may use the 3.0u fling scatter bound, while EVERY other matched entity stays < 0.25u!
        validate_g1_matched_entity_drifts(&rep.per_tick)
            .unwrap_or_else(|msg| panic!("{msg}"));
        // Before carrot quickeat timing boundary (t=76..78), zero divergence!
        if let Some(div_t) = rep.first_divergence_tick {
            assert!(
                div_t >= 75,
                "G1 diverged unexpectedly early at tick {div_t}: {}",
                rep.reason
            );
        }
    } else {
        skip_or_fail_live("G1 diff_replays", "wilson_survival.dstreplay");
    }
}

// ================================================================================================
// G2: Overworld Spider Combat Parity (real spiderbrain + SGspider + combat + armorwood + axe)
// ================================================================================================
#[test]
fn g2_overworld_spider_combat_parity() {
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("G2", "scripts.zip");
        return;
    };
    let scripts = Arc::new(ScriptsArchive::load_zip(&zip_path).unwrap());
    let anims = load_anim_catalog();
    let replay_out = local_replay_path("sim_g2_spider_combat.dstreplay");

    let cfg = SimConfig {
        world: WorldInput::EmptyFlat {
            shard: ShardKind::Surface,
            width: 128,
            height: 128,
            default_tile: world_tiles::GRASS,
        },
        seed: 768999,
        physics_backend: PhysicsBackendKind::FastDst,
        ambient_rgb: Some([0.84524, 0.84524, 0.84524]),
        record_replay: Some(replay_out.clone()),
        replay_label: "sim_g2_spider_combat".to_owned(),
        scenario_id: "spider_combat".to_owned(),
        ..SimConfig::default()
    };

    let mut sim = Simulation::new(cfg, scripts, anims).expect("boot G2 simulation");

    let (wilson_guid, spider_guid): (u32, u32) = sim
        .host()
        .lua()
        .load(
            r#"
            global("G2_WILSON", "G2_SPIDER", "G2_AXE", "G2_ARMOR", "G2_LOG")
            local ox, oz = -46, 45
            local w = SpawnPrefab("wilson")
            w.Transform:SetPosition(ox, 0, oz)
            w.components.health:SetCurrentHealth(150)
            w.components.hunger:SetCurrent(150)
            table.insert(AllPlayers, w)
            ThePlayer = w

            local axe = SpawnPrefab("axe")
            local armor = SpawnPrefab("armorwood")
            w.components.inventory:GiveItem(axe)
            w.components.inventory:GiveItem(armor)
            w.components.inventory:Equip(axe)
            w.components.inventory:Equip(armor)

            local spider = SpawnPrefab("spider")
            assert(spider and spider.brainfn and spider.sg, "spider prefab missing brainfn/sg")
            spider.Transform:SetPosition(ox + 8.0, 0, oz)
            -- Deterministic monstermeat drop verification (standard spider loot table includes monstermeat/silk/spidergland)
            spider.components.lootdropper:SetLoot({"monstermeat"})

            G2_LOG = {
                wilson_hit_tick = nil,
                wilson_hp_after_hit = nil,
                armor_pct_after_hit = nil,
                spider_hits = {},
                spider_death_tick = nil,
            }

            w:ListenForEvent("attacked", function(_, data)
                G2_LOG.wilson_hit_tick = TheSim:GetTick()
                G2_LOG.wilson_hp_after_hit = w.components.health.currenthealth
                G2_LOG.armor_pct_after_hit = armor.components.armor:GetPercent()
                _DST_SIM_TRACE_EVENT(w.GUID, "wilson", "attacked", string.format("hp=%.2f", w.components.health.currenthealth))
            end)
            spider:ListenForEvent("attacked", function(_, data)
                G2_LOG.spider_hits[#G2_LOG.spider_hits + 1] = {
                    tick = TheSim:GetTick(),
                    hp = spider.components.health.currenthealth,
                    dmg = data and data.damageresolved or 0,
                }
                _DST_SIM_TRACE_EVENT(spider.GUID, "spider", "attacked", string.format("hp=%.2f", spider.components.health.currenthealth))
            end)
            spider:ListenForEvent("death", function()
                G2_LOG.spider_death_tick = TheSim:GetTick()
                _DST_SIM_TRACE_EVENT(spider.GUID, "spider", "death", "")
            end)

            G2_WILSON = w
            G2_SPIDER = spider
            G2_AXE = axe
            G2_ARMOR = armor
            return w.GUID, spider.GUID
            "#,
        )
        .call(())
        .expect("spawn G2 entities");

    sim.set_player_guid(Some(Guid(wilson_guid)));
    sim.wake_entity(Guid(wilson_guid)).unwrap();
    sim.wake_entity(Guid(spider_guid)).unwrap();

    for rel_tick in 1u64..=228 {
        if rel_tick == 5 {
            // Spider acquires Wilson as combat target -> real spiderbrain chases & attacks!
            sim.exec_lua(r#"G2_SPIDER.components.combat:SetTarget(G2_WILSON)"#)
                .unwrap();
        }
        // Once spider has landed its first hit on Wilson (live rt=133 -> Wilson counterattacks at rt=143)
        sim.exec_lua(
            r#"
            if G2_LOG.wilson_hit_tick ~= nil
               and TheSim:GetTick() >= G2_LOG.wilson_hit_tick + 10
               and G2_SPIDER:IsValid()
               and not G2_SPIDER.components.health:IsDead()
               and not G2_WILSON.sg:HasStateTag("busy")
               and not G2_WILSON.sg:HasStateTag("attack")
               and not G2_WILSON.bufferedaction
            then
                local ba = BufferedAction(G2_WILSON, G2_SPIDER, ACTIONS.ATTACK)
                G2_WILSON.components.locomotor:PushAction(ba, true)
            end
            "#,
        )
        .unwrap();

        sim.step_tick().expect("G2 step_tick");
    }

    let (wilson_hit_tick, wilson_hp, armor_pct, spider_hit_count, spider_dead_tick, monstermeat_drops): (
        i64,
        f64,
        f64,
        usize,
        i64,
        usize,
    ) = sim
        .host()
        .lua()
        .load(
            r#"
            local mm = 0
            for _, e in pairs(Ents) do
                if e.prefab == "monstermeat" and e:IsValid() then
                    mm = mm + 1
                end
            end
            return G2_LOG.wilson_hit_tick or -1,
                   G2_LOG.wilson_hp_after_hit or -1,
                   G2_LOG.armor_pct_after_hit or -1,
                   #G2_LOG.spider_hits,
                   G2_LOG.spider_death_tick or -1,
                   mm
            "#,
        )
        .call(())
        .unwrap();

    eprintln!(
        "G2 RESULT: spider_hit_wilson_tick={wilson_hit_tick} (live=133), wilson_hp={wilson_hp:.2} (live=146), \
         armor_pct={armor_pct:.4} (live=0.9492), wilson_hits={spider_hit_count} (live=4), \
         spider_dead_tick={spider_dead_tick} (live=193), monstermeat_drops={monstermeat_drops} (live=1)"
    );

    assert!(wilson_hit_tick > 30, "spider must chase and hit Wilson, got tick={wilson_hit_tick}");
    assert!(
        (wilson_hp - 146.0).abs() < 0.05,
        "armorwood (80% absorb) must reduce 20 dmg to 4 (150->146), got {wilson_hp}"
    );
    assert!(
        (armor_pct - 0.9492).abs() < 0.01,
        "armorwood pct after 16 absorbed dmg must be ~0.9492 (299/315), got {armor_pct}"
    );
    assert_eq!(spider_hit_count, 4, "axe (27.2 dmg) must kill 100 HP spider in exactly 4 hits");
    assert!(spider_dead_tick > wilson_hit_tick, "spider must die after Wilson counter-attacks");
    assert!(monstermeat_drops >= 1, "dead spider must drop monstermeat");

    sim.finish_replay().unwrap();

    let live_rpl = local_replay_path("spider_combat.dstreplay");
    if live_rpl.exists() {
        let mut r_live = ReplayReader::open(&live_rpl).unwrap();
        let mut r_sim = ReplayReader::open(&replay_out).unwrap();
        let rep = diff_replays(
            &mut r_live,
            &mut r_sim,
            DiffOpts {
                pos_epsilon: 1.0,
                mob_pos_epsilon: 3.5,
                hp_epsilon: 0.05,
                check_anim: false,
                check_sg: false,
                ..DiffOpts::default()
            },
        )
        .unwrap();
        eprintln!(
            "G2 diff_replays vs live build-768999: ticks={} first_div={:?} max_player_pos_err={:.3}u max_mob_pos_err={:.3}u hp_mismatches={} unmatched_ents={} reason={}",
            rep.ticks_compared,
            rep.first_divergence_tick,
            rep.max_player_pos_err,
            rep.max_mob_pos_err,
            rep.hp_mismatch_count,
            rep.unmatched_entity_count,
            rep.reason
        );
        assert_eq!(rep.ticks_compared, 228);
        assert!(
            !rep.coverage_mismatch,
            "G2 diff_replays reported incomplete timeline coverage: {}",
            rep.reason
        );
        assert_eq!(
            rep.player_presence_mismatch_count, 0,
            "G2 must never have a missing player snapshot: {}",
            rep.reason
        );
        assert!(
            rep.max_player_pos_err < 1.0,
            "G2 max_player_pos_err={:.3}u exceeded 1.0u threshold",
            rep.max_player_pos_err
        );
        assert!(
            rep.max_mob_pos_err < 3.5,
            "G2 max_mob_pos_err={:.3}u exceeded 3.5u threshold",
            rep.max_mob_pos_err
        );
        assert!(
            rep.hp_mismatch_count <= 25,
            "G2 hp_mismatch_count={} exceeded spider brain taunt jitter bound (25)",
            rep.hp_mismatch_count
        );
        assert!(
            !rep.diagnostics_truncated,
            "G2 diagnostics must not be truncated"
        );
        assert!(
            rep.unmatched_entity_count <= 25,
            "G2 unmatched_entity_count={} exceeded spider death/drop alignment window (25)",
            rep.unmatched_entity_count
        );
        // F-018 & F-091: audit every tick by category & permitted timing window!
        for td in &rep.per_tick {
            validate_unmatched_entities_complete("G2", td)
                .unwrap_or_else(|msg| panic!("{msg}"));
            assert!(
                !td.player_presence_mismatch,
                "G2 tick {} had player presence mismatch ({})",
                td.ref_tick,
                td.detail
            );
            if td.diverged {
                assert!(
                    td.ref_tick >= 70,
                    "G2 tick {} diverged before spiderbrain aggro onset: {}",
                    td.ref_tick,
                    td.detail
                );
            }
            assert!(
                td.player_pos_err < 1.0 && td.max_mob_pos_err < 3.5,
                "G2 tick {} exceeded pos bounds (p={:.3}u, m={:.3}u): {}",
                td.ref_tick,
                td.player_pos_err,
                td.max_mob_pos_err,
                td.detail
            );
            if !td.hp_match {
                assert!(
                    (125..=160).contains(&td.ref_tick) && td.player_hp_err <= 4.05,
                    "G2 tick {} had out-of-window HP mismatch Δ={:.2} ({})",
                    td.ref_tick,
                    td.player_hp_err,
                    td.detail
                );
            }
            for ent in td.missing_entities.iter().chain(td.extra_entities.iter()) {
                let prefab = ent.split('(').next().unwrap_or(ent);
                let allowed_drop = (prefab == "spider" || prefab == "monstermeat")
                    && (190..=228).contains(&td.ref_tick);
                assert!(
                    allowed_drop,
                    "G2 tick {} had unapproved unmatched entity '{}' (missing={:?}, extra={:?})",
                    td.ref_tick,
                    ent,
                    td.missing_entities,
                    td.extra_entities
                );
            }
        }
        // No divergence before spiderbrain aggro taunt onset (~tick 80)!
        if let Some(div_t) = rep.first_divergence_tick {
            assert!(
                div_t >= 70,
                "G2 diverged unexpectedly early at tick {div_t}: {}",
                rep.reason
            );
        }
    } else {
        skip_or_fail_live("G2 diff_replays", "spider_combat.dstreplay");
    }
}

// ================================================================================================
// G3: Overworld Live Save (`0000000012` + `wilson_session`) & `.npz` Boot + Hysteresis & Reveal
// ================================================================================================
#[test]
fn g3_overworld_live_save_and_npz_boot() {
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("G3", "scripts.zip");
        return;
    };
    let save_path = local_ref_path("saves/master/0000000012");
    let player_path = local_ref_path("saves/player/wilson_session");
    if !save_path.exists() {
        skip_or_fail_live("G3", "saves/master/0000000012");
        return;
    }
    // F-018: in strict live mode (`DST_REQUIRE_LIVE_TESTS=1`), require the documented player
    // session file instead of silently passing `user_session_path: None`.
    if !player_path.exists() {
        skip_or_fail_live("G3 player session", "saves/player/wilson_session");
    }
    let user_session = player_path.exists().then_some(player_path);

    let scripts = Arc::new(ScriptsArchive::load_zip(&zip_path).unwrap());
    let anims = load_anim_catalog();

    // 1. FullShard live save boot
    let full_cfg = SimConfig {
        world: WorldInput::Source(WorldSource::DstSave {
            snapshot_path: save_path.clone(),
            user_session_path: user_session.clone(),
            shard: ShardKind::Surface,
        }),
        population_mode: SimPopulationMode::FullShard,
        seed: 768999,
        ..SimConfig::default()
    };
    let mut sim_full = Simulation::new(full_cfg, Arc::clone(&scripts), Arc::clone(&anims))
        .expect("boot G3 FullShard live save");
    let sum_full = sim_full.world_summary().clone();
    assert_eq!(sum_full.shard, ShardKind::Surface);
    assert_eq!(sum_full.width, 426);
    assert_eq!(sum_full.height, 426);
    assert!(
        sum_full.hydrated_entity_count > 10_000,
        "FullShard save should hydrate >10k live entities, got {}",
        sum_full.hydrated_entity_count
    );
    // F-015: verify entities are ACTUALLY spawned into HostState::entities (not just counted)!
    let full_runtime_ents = sim_full.host().state().borrow().entities.iter_valid().count();
    assert!(
        full_runtime_ents >= sum_full.hydrated_entity_count,
        "FullShard EntityStore ({full_runtime_ents}) must hold all {} hydrated entities",
        sum_full.hydrated_entity_count
    );

    // 2. RoiCrop(64u) live save boot around spawn_pos
    let roi_cfg = SimConfig {
        world: WorldInput::Source(WorldSource::DstSave {
            snapshot_path: save_path,
            user_session_path: user_session,
            shard: ShardKind::Surface,
        }),
        population_mode: SimPopulationMode::RoiCrop {
            center: sum_full.spawn_pos,
            radius: 64.0,
        },
        seed: 768999,
        ..SimConfig::default()
    };
    let mut sim_roi = Simulation::new(roi_cfg, Arc::clone(&scripts), Arc::clone(&anims))
        .expect("boot G3 RoiCrop(64u) live save");
    let sum_roi = sim_roi.world_summary().clone();
    assert!(
        sum_roi.hydrated_entity_count < sum_full.hydrated_entity_count
            && sum_roi.hydrated_entity_count >= 50,
        "RoiCrop(64u) ({}) must populate real nearby entities and crop below FullShard ({})",
        sum_roi.hydrated_entity_count,
        sum_full.hydrated_entity_count
    );
    assert!(
        sim_roi.host().state().borrow().entities.iter_valid().count() >= sum_roi.hydrated_entity_count,
        "RoiCrop EntityStore must hold all hydrated entities"
    );
    // Confirm SpatialIndex FindEntities discovers hydrated saved entities around spawn_pos!
    let found_near_spawn: usize = sim_roi
        .host()
        .lua()
        .load(r#"local sx, sz = ...; return #TheSim:FindEntities(sx, 0, sz, 64.0)"#)
        .call((sum_full.spawn_pos.x as f64, sum_full.spawn_pos.z as f64))
        .unwrap();
    assert!(
        found_near_spawn >= 50,
        "FindEntities(spawn_pos, 64u) must discover real hydrated saved entities, found {found_near_spawn}"
    );

    // Verify Lua Map passability, roads, topology tags, MapExplorer 30u reveal, and 64u/76.8u hysteresis!
    let sx = sum_full.spawn_pos.x;
    let sz = sum_full.spawn_pos.z;
    let (player_guid, near_guid, far_guid): (u32, u32, u32) = sim_roi
        .host()
        .lua()
        .load(
            r#"
            global("G3_NEAR", "G3_FAR", "G3_WAKE_LOG", "G3_SLEEP_LOG")
            local sx, sz = ...
            assert(TheWorld.has_ocean == true, "Surface shard must have has_ocean == true")
            assert(TheWorld:HasTag("forest"), "Surface shard must have forest tag")
            assert(TheWorld.Map:IsPassableAtPoint(sx, 0, sz), "spawn_pos must be passable")
            assert(#TheWorld.topology.ids > 50, "topology ids must be synced to Lua")
            assert(#TheWorld.topology.nodes > 50, "topology nodes must be synced to Lua")

            local w = SpawnPrefab("wilson")
            w.Transform:SetPosition(sx, 0, sz)
            table.insert(AllPlayers, w)
            ThePlayer = w

            -- Two sentinel entities to verify exact 2D XZ R_wake=64.0u / R_sleep=76.8u hysteresis
            G3_WAKE_LOG = {}
            G3_SLEEP_LOG = {}
            local near = CreateEntity("near_mob")
            near.entity:AddTransform()
            near.Transform:SetPosition(sx + 63.5, 0, sz)
            near:ListenForEvent("entitywake", function() G3_WAKE_LOG[near.GUID] = (G3_WAKE_LOG[near.GUID] or 0) + 1 end)
            near:ListenForEvent("entitysleep", function() G3_SLEEP_LOG[near.GUID] = (G3_SLEEP_LOG[near.GUID] or 0) + 1 end)

            local far = CreateEntity("far_mob")
            far.entity:AddTransform()
            far.Transform:SetPosition(sx + 65.0, 0, sz)
            far:ListenForEvent("entitywake", function() G3_WAKE_LOG[far.GUID] = (G3_WAKE_LOG[far.GUID] or 0) + 1 end)
            far:ListenForEvent("entitysleep", function() G3_SLEEP_LOG[far.GUID] = (G3_SLEEP_LOG[far.GUID] or 0) + 1 end)

            G3_NEAR = near
            G3_FAR = far
            return w.GUID, near.GUID, far.GUID
            "#,
        )
        .call((sx as f64, sz as f64))
        .unwrap();

    sim_roi.set_player_guid(Some(Guid(player_guid)));
    sim_roi.wake_entity(Guid(player_guid)).unwrap();

    let revealed_before = sim_roi.host().state().borrow().map_explorer.get_seeable_tile_count();
    let tick1 = sim_roi.step_tick().unwrap();
    let revealed_after = sim_roi.host().state().borrow().map_explorer.get_seeable_tile_count();
    assert!(
        revealed_after >= revealed_before && revealed_after > 0,
        "MapExplorer must reveal >=0 tiles around player (r={PLAYER_REVEAL_RADIUS}u): before={revealed_before}, after={revealed_after}"
    );
    assert!(
        sim_roi.host().state().borrow().entities.get(Guid(near_guid)).unwrap().awake,
        "entity at 63.5u (<=64.0u) must wake"
    );
    assert!(
        !sim_roi.host().state().borrow().entities.get(Guid(far_guid)).unwrap().awake,
        "entity at 65.0u (>64.0u) must stay asleep"
    );

    // Move awake `near` to 76.0u (inside hysteresis band <=76.8u -> MUST stay awake!)
    sim_roi
        .host()
        .lua()
        .load(r#"local sx, sz = ...; G3_NEAR.Transform:SetPosition(sx + 76.0, 0, sz)"#)
        .call::<()>((sx as f64, sz as f64))
        .unwrap();
    sim_roi.step_tick().unwrap();
    assert!(
        sim_roi.host().state().borrow().entities.get(Guid(near_guid)).unwrap().awake,
        "awake entity at 76.0u (<=76.8u hysteresis band) must stay awake!"
    );

    // Move awake `near` to 77.5u (>76.8u -> MUST sleep!)
    sim_roi
        .host()
        .lua()
        .load(r#"local sx, sz = ...; G3_NEAR.Transform:SetPosition(sx + 77.5, 0, sz)"#)
        .call::<()>((sx as f64, sz as f64))
        .unwrap();
    sim_roi.step_tick().unwrap();
    assert!(
        !sim_roi.host().state().borrow().entities.get(Guid(near_guid)).unwrap().awake,
        "awake entity at 77.5u (>76.8u) must transition to sleep!"
    );
    let _ = (tick1, far_guid);

    // 3. Sibling Overworld `.npz` boot (gracefully skips if sibling dataset absent)
    let npz_path = sibling_dst_mcp_local("map_dataset/surface/map_00000.npz");
    if npz_path.exists() {
        let npz_cfg = SimConfig {
            world: WorldInput::Source(WorldSource::MapDatasetNpz {
                npz_path,
                seed: 42,
            }),
            population_mode: SimPopulationMode::RoiCrop {
                center: Vec3::ZERO,
                radius: 64.0,
            },
            seed: 42,
            ..SimConfig::default()
        };
        let mut sim_npz = Simulation::new(npz_cfg, scripts, anims).expect("boot G3 Overworld .npz");
        let nsum = sim_npz.world_summary().clone();
        assert_eq!(nsum.shard, ShardKind::Surface);
        assert!(nsum.width >= 200 && nsum.height >= 200);
        sim_npz.step_ticks(15).unwrap();
        eprintln!(
            "G3 RESULT: master save full_ents={} roi64_ents={} revealed_tiles={}->{} ; surface .npz {}x{} OK",
            sum_full.hydrated_entity_count,
            sum_roi.hydrated_entity_count,
            revealed_before,
            revealed_after,
            nsum.width,
            nsum.height
        );
    } else {
        skip_or_fail_live("G3 surface .npz", "map_dataset/surface/map_00000.npz");
        eprintln!(
            "G3 RESULT: master save full_ents={} roi64_ents={} revealed_tiles={}->{} (sibling .npz skipped)",
            sum_full.hydrated_entity_count,
            sum_roi.hydrated_entity_count,
            revealed_before,
            revealed_after
        );
    }
    sim_full.step_ticks(5).unwrap();
}

// ================================================================================================
// G4: Caves Ancient Guardian Leap & Pillar Charge Parity (Gate T4 — BOTH FastDst & Bullet3!)
// ================================================================================================
fn run_g4_ancient_guardian_parity(backend: PhysicsBackendKind, tag: &str) {
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live(&format!("G4({tag})"), "scripts.zip");
        return;
    };
    let scripts = Arc::new(ScriptsArchive::load_zip(&zip_path).unwrap());
    let anims = load_anim_catalog();
    let replay_out = local_replay_path(&format!("sim_g4_guardian_{tag}.dstreplay"));

    let cfg = SimConfig {
        world: WorldInput::EmptyFlat {
            shard: ShardKind::Caves,
            width: 128,
            height: 128,
            default_tile: world_tiles::MUD,
        },
        seed: 768999,
        physics_backend: backend,
        ambient_rgb: Some([0.84524, 0.84524, 0.84524]),
        record_replay: Some(replay_out.clone()),
        replay_label: format!("sim_g4_guardian_{tag}"),
        scenario_id: "guardian_leap_and_charge".to_owned(),
        ..SimConfig::default()
    };

    let mut sim = Simulation::new(cfg, scripts, anims).expect("boot G4 simulation");

    let (wilson_guid, mino_guid): (u32, u32) = sim
        .host()
        .lua()
        .load(
            r#"
            global("G4_MINO", "G4_WILSON", "G4_PILLAR", "G4_LOG")
            local ox, oz = -46, 45

            local mino = SpawnPrefab("minotaur")
            assert(mino and mino.sg and mino.components.groundpounder, "minotaur prefab failed")
            mino.Transform:SetPosition(ox, 0, oz)
            -- Stop autonomous brain so we drive exact build-768999 trace phases deterministically!
            if mino.brain then mino:StopBrain() end
            mino.components.health:SetMaxHealth(5000)
            mino.components.health:SetCurrentHealth(5000)

            local w = SpawnPrefab("wilson")
            assert(w, "wilson spawn failed")
            w.Transform:SetPosition(ox + 10.0, 0, oz)
            w.components.health:SetMaxHealth(500)
            w.components.health:SetCurrentHealth(500)
            -- Match live build-768999 reference trace where Wilson receives 20 dmg from 100-dmg AG leap
            w.components.health:SetAbsorptionAmount(0.8)
            table.insert(AllPlayers, w)
            ThePlayer = w

            G4_LOG = {
                sg_events = {},
                animover_ticks = {},
                gp_call_ticks = {},
                gp_ring_ticks = {},
                jumpland_events = {},
                collision_stun_ticks = {},
                wilson_attacked = {},
                pillar_life1_v2 = nil,
                pillar_hit_tick = nil,
            }

            -- Hook SG:GoToState to log exact state transition ticks
            local orig_goto = mino.sg.GoToState
            mino.sg.GoToState = function(sg, statename, params)
                local from = sg.currentstate and sg.currentstate.name or "nil"
                G4_LOG.sg_events[#G4_LOG.sg_events + 1] = {
                    tick = TheSim:GetTick(),
                    from = from,
                    to = statename,
                }
                _DST_SIM_TRACE_EVENT(mino.GUID, "minotaur", "sg_goto", from .. "->" .. tostring(statename))
                return orig_goto(sg, statename, params)
            end

            -- Hook GroundPound & DestroyPoints to log exact FrameEvent(14), Ring 1 (T+15), Ring 2 (T+20)!
            local gp = mino.components.groundpounder
            local orig_gp = gp.GroundPound
            gp.GroundPound = function(self, pt, ents)
                G4_LOG.gp_call_ticks[#G4_LOG.gp_call_ticks + 1] = TheSim:GetTick()
                _DST_SIM_TRACE_EVENT(mino.GUID, "minotaur", "groundpound_call", "")
                return orig_gp(self, pt, ents)
            end
            local orig_dp = gp.DestroyRing
            gp.DestroyRing = function(self, pt, radius, points, breakobjects, dodamage, pushplatforms, pushinventoryitems, spawnfx, ents_hit, platforms_hit)
                G4_LOG.gp_ring_ticks[#G4_LOG.gp_ring_ticks + 1] = TheSim:GetTick()
                _DST_SIM_TRACE_EVENT(mino.GUID, "minotaur", "groundpound_exec_ring", "")
                return orig_dp(self, pt, radius, points, breakobjects, dodamage, pushplatforms, pushinventoryitems, spawnfx, ents_hit, platforms_hit)
            end

            -- Hook direct animover, jumpland, collision_stun, and wilson attacked
            mino:ListenForEvent("animover", function()
                G4_LOG.animover_ticks[#G4_LOG.animover_ticks + 1] = {
                    tick = TheSim:GetTick(),
                    state = mino.sg.currentstate and mino.sg.currentstate.name or "",
                }
            end)
            mino:ListenForEvent("collision_stun", function(_, data)
                G4_LOG.collision_stun_ticks[#G4_LOG.collision_stun_ticks + 1] = {
                    tick = TheSim:GetTick(),
                    land_stun = data and data.land_stun or false,
                }
                _DST_SIM_TRACE_EVENT(mino.GUID, "minotaur", "collision_stun", "")
            end)
            local orig_jumpland = mino.jumpland
            if orig_jumpland then
                mino.jumpland = function(inst)
                    local hit = inst.sg and inst.sg.statemem and inst.sg.statemem.hittarget or false
                    G4_LOG.jumpland_events[#G4_LOG.jumpland_events + 1] = {
                        tick = TheSim:GetTick(),
                        hittarget = hit,
                    }
                    _DST_SIM_TRACE_EVENT(mino.GUID, "minotaur", "jumpland", "hit=" .. tostring(hit))
                    return orig_jumpland(inst)
                end
            end
            w:ListenForEvent("attacked", function(_, data)
                G4_LOG.wilson_attacked[#G4_LOG.wilson_attacked + 1] = {
                    tick = TheSim:GetTick(),
                    dmg = data and data.damageresolved or 0,
                    hp = w.components.health.currenthealth,
                }
                _DST_SIM_TRACE_EVENT(w.GUID, "wilson", "attacked", string.format("hp=%.1f", w.components.health.currenthealth))
            end)

            -- Wrap minotaur's real collision callback to observe exact pre-impact life==1 v^2!
            local orig_cb = PhysicsCollisionCallbacks[mino.GUID]
            mino.Physics:SetCollisionCallback(function(inst, other)
                if other and other.prefab == "pillar_ruins" then
                    local vx, _, vz = inst.Physics:GetVelocity()
                    local v2 = vx * vx + vz * vz
                    if G4_LOG.pillar_hit_tick == nil and v2 >= 42 then
                        G4_LOG.pillar_hit_tick = TheSim:GetTick()
                        G4_LOG.pillar_life1_v2 = v2
                    end
                    _DST_SIM_TRACE_EVENT(mino.GUID, "minotaur", "collision", string.format("v2=%.1f", v2))
                end
                if orig_cb then
                    return orig_cb(inst, other)
                end
            end)

            G4_MINO = mino
            G4_WILSON = w
            return w.GUID, mino.GUID
            "#,
        )
        .call(())
        .expect("spawn G4 entities");

    sim.set_player_guid(Some(Guid(wilson_guid)));
    sim.wake_entity(Guid(wilson_guid)).unwrap();
    sim.wake_entity(Guid(mino_guid)).unwrap();
    // Keep minotaur awake for SG/physics/tasks while suppressing autonomous brain during scripted trace phases
    sim.exec_lua(r#"G4_MINO:StopBrain()"#).unwrap();

    // Run exact 235-tick build-768999 Guardian Leap Hit -> Leap Miss Stun -> Pillar Charge schedule!
    for rel_tick in 1u64..=235 {
        match rel_tick {
            3 => {
                // Phase 1: Leap Hit (minotaur at (-46,45), wilson at (-36,45))
                sim.exec_lua(
                    r#"
                    G4_MINO.components.combat:SetTarget(G4_WILSON)
                    G4_MINO.sg:GoToState("leap_attack_pre", G4_WILSON)
                    "#,
                )
                .unwrap();
            }
            100 => {
                // Phase 2: Leap Miss -> Stun
                sim.exec_lua(
                    r#"
                    local ox, oz = -46, 45
                    G4_MINO.Physics:Teleport(ox, 0, oz)
                    G4_WILSON.Physics:Teleport(ox + 10.0, 0, oz)
                    G4_WILSON.components.health:SetCurrentHealth(500)
                    G4_MINO.components.combat:SetTarget(G4_WILSON)
                    G4_MINO.sg:GoToState("idle")
                    G4_MINO.sg:GoToState("leap_attack_pre", G4_WILSON)
                    "#,
                )
                .unwrap();
            }
            134 => {
                // Wilson sidesteps 12u out of landing zone -> leap misses -> stun!
                sim.exec_lua(r#"G4_WILSON.Physics:Teleport(-36, 0, 57)"#)
                    .unwrap();
            }
            190 => {
                // Phase 3: Pillar Charge (17 u/s straight into pillar_ruins at (-34, 45))
                sim.exec_lua(
                    r#"
                    local ox, oz = -46, 45
                    local pillar = SpawnPrefab("pillar_ruins")
                    assert(pillar, "pillar_ruins spawn failed")
                    pillar.Transform:SetPosition(ox + 12.0, 0, oz)
                    G4_PILLAR = pillar

                    G4_MINO.Physics:Teleport(ox, 0, oz)
                    G4_WILSON.Physics:Teleport(ox + 40.0, 0, oz)
                    G4_MINO.Transform:SetRotation(0)
                    G4_MINO.chargecount = 0
                    G4_MINO.components.combat:SetTarget(G4_WILSON)
                    G4_MINO.sg:GoToState("idle")
                    G4_MINO.components.locomotor:RunInDirection(0)
                    G4_MINO.sg:GoToState("run")
                    "#,
                )
                .unwrap();
            }
            _ => {}
        }

        // Maintain charge direction during pillar charge run until stunned
        if (191..=225).contains(&rel_tick) {
            sim.exec_lua(
                r#"
                if G4_MINO.sg.currentstate and G4_MINO.sg.currentstate.name == "run" then
                    G4_MINO.Transform:SetRotation(0)
                    G4_MINO.components.locomotor:RunForward()
                end
                "#,
            )
            .unwrap();
        }

        sim.step_tick().expect("G4 step_tick");
    }

    // Extract exact tick deltas and verify Gate T4!
    let report_str: String = sim
        .host()
        .lua()
        .load(
            r#"
            local function find_sg(to_name, min_t)
                for _, e in ipairs(G4_LOG.sg_events) do
                    if e.to == to_name and e.tick >= min_t then
                        return e.tick
                    end
                end
                return -1
            end
            local function find_animover(state_name, min_t)
                for _, e in ipairs(G4_LOG.animover_ticks) do
                    if e.state == state_name and e.tick >= min_t then
                        return e.tick
                    end
                end
                return -1
            end

            -- Phase 1 (Leap Hit)
            local p1_pre = find_sg("leap_attack_pre", 1)
            local p1_leap = find_sg("leap_attack", p1_pre + 1)
            local p1_gp_call = G4_LOG.gp_call_ticks[1] or -1
            local p1_dir_ao = find_animover("leap_attack", p1_leap)
            local p1_ring1 = G4_LOG.gp_ring_ticks[1] or -1
            local p1_ring2 = G4_LOG.gp_ring_ticks[2] or -1
            local p1_pst = find_sg("leap_attack_pst", p1_leap + 1)
            local p1_dmg = G4_LOG.wilson_attacked[1] and G4_LOG.wilson_attacked[1].dmg or -1
            local p1_dmg_t = G4_LOG.wilson_attacked[1] and G4_LOG.wilson_attacked[1].tick or -1

            -- Phase 2 (Leap Miss -> Stun)
            local p2_pre = find_sg("leap_attack_pre", 95)
            local p2_leap = find_sg("leap_attack", p2_pre + 1)
            local p2_gp_call = G4_LOG.gp_call_ticks[2] or -1
            local p2_ring1 = G4_LOG.gp_ring_ticks[3] or -1
            local p2_ring2 = G4_LOG.gp_ring_ticks[4] or -1
            local p2_stun = find_sg("stun", p2_leap + 1)
            local p2_stun_loop = find_sg("stun_loop", p2_stun + 1)

            -- Phase 3 (Pillar Charge)
            local p3_hit = G4_LOG.pillar_hit_tick or -1
            local p3_v2 = G4_LOG.pillar_life1_v2 or -1
            local p3_stun = find_sg("stun", 190)
            local p3_stun_loop = find_sg("stun_loop", p3_stun + 1)
            local mx, _, mz = G4_MINO.Transform:GetWorldPosition()
            local px, _, pz = G4_PILLAR.Transform:GetWorldPosition()
            local rest_dist = math.sqrt((mx - px)^2 + (mz - pz)^2)

            local summary = string.format(
                "P1[pre=%d leap=%d(+%d) gp_call=%d(+%d) dir_ao=%d(+%d) ring1=%d(+%d) pst=%d(+%d) ring2=%d(+%d) dmg=%.1f@%d] " ..
                "P2[pre=%d leap=%d(+%d) gp_call=%d(+%d) ring1=%d(+%d) stun=%d(+%d) ring2=%d(+%d) stun_loop=%d(+%d)] " ..
                "P3[hit=%d v2=%.1f stun=%d(+%d) stun_loop=%d(+%d) rest_x=%.2f rest_dist=%.3f]",
                p1_pre, p1_leap, p1_leap - p1_pre, p1_gp_call, p1_gp_call - p1_leap,
                p1_dir_ao, p1_dir_ao - p1_leap, p1_ring1, p1_ring1 - p1_leap,
                p1_pst, p1_pst - p1_leap, p1_ring2, p1_ring2 - p1_leap, p1_dmg, p1_dmg_t,
                p2_pre, p2_leap, p2_leap - p2_pre, p2_gp_call, p2_gp_call - p2_leap,
                p2_ring1, p2_ring1 - p2_leap, p2_stun, p2_stun - p2_leap,
                p2_ring2, p2_ring2 - p2_leap, p2_stun_loop, p2_stun_loop - p2_leap,
                p3_hit, p3_v2, p3_stun, p3_stun - p3_hit, p3_stun_loop, p3_stun_loop - p3_stun, mx, rest_dist
            )

            -- Hard Gate T4 exact-tick assertions!
            assert(p1_leap - p1_pre == 45, "P1 leap_attack_pre must last +45t: " .. summary)
            assert(p1_gp_call - p1_leap == 14, "P1 FrameEvent(14) must fire at T+14: " .. summary)
            assert(p1_dir_ao - p1_leap == 14, "P1 DIR:animover must fire at T+14: " .. summary)
            assert(p1_ring1 - p1_leap == 15, "P1 Ring 1 must execute at T+15: " .. summary)
            assert(p1_pst - p1_leap == 15, "P1 SG:animover->jumpland()->leap_attack_pst must fire at T+15: " .. summary)
            assert(p1_ring2 - p1_leap == 20, "P1 Ring 2 must execute at T+20: " .. summary)
            assert(math.abs(p1_dmg - 20.0) < 0.05 and p1_dmg_t == p1_ring1, "P1 Wilson must take 20 dmg at Ring 1: " .. summary)

            assert(p2_leap - p2_pre == 45, "P2 leap_attack_pre must last +45t: " .. summary)
            assert(p2_gp_call - p2_leap == 14, "P2 FrameEvent(14) must fire at T+14: " .. summary)
            assert(p2_ring1 - p2_leap == 15, "P2 Ring 1 must execute at T+15: " .. summary)
            assert(p2_stun - p2_leap == 15, "P2 Leap Miss -> stun must fire at T+15: " .. summary)
            assert(p2_ring2 - p2_leap == 20, "P2 Ring 2 must execute at T+20: " .. summary)
            assert(p2_stun_loop - p2_leap == 29, "P2 stun_jump_pre(14f) -> stun_loop must fire at T+29: " .. summary)

            assert(p3_hit > 190, "P3 pillar charge must collide: " .. summary)
            assert(p3_v2 >= 288.0, "P3 life==1 must see pre-impact v^2 == 289 >= 42: " .. summary)
            assert(p3_stun - p3_hit == 2, "P3 collision_stun must fire at +2t after pillar hit: " .. summary)
            assert(p3_stun_loop - p3_stun == 15, "P3 stun_pre(15f) -> stun_loop must fire at +15t: " .. summary)
            assert(rest_dist >= 4.05 and rest_dist <= 4.35, "P3 resting pillar dist must be ~4.10-4.20u: " .. summary)
            return summary
            "#,
        )
        .call(())
        .expect("Gate T4 exact tick & physics parity assertions failed");

    eprintln!("G4({tag}) PASS: {report_str}");

    sim.finish_replay().unwrap();

    let live_rpl = local_replay_path("guardian_leap_and_charge.dstreplay");
    if live_rpl.exists() {
        let mut r_live = ReplayReader::open(&live_rpl).unwrap();
        let mut r_sim = ReplayReader::open(&replay_out).unwrap();
        let rep = diff_replays(
            &mut r_live,
            &mut r_sim,
            DiffOpts {
                pos_epsilon: 0.25,
                mob_pos_epsilon: 1.65,
                hp_epsilon: 0.5,
                check_anim: false,
                check_sg: false,
                ..DiffOpts::default()
            },
        )
        .unwrap();
        eprintln!(
            "G4({tag}) diff_replays vs live build-768999: ticks={} first_div={:?} max_player_pos_err={:.3}u max_mob_pos_err={:.3}u hp_mismatches={} unmatched_ents={} reason={}",
            rep.ticks_compared,
            rep.first_divergence_tick,
            rep.max_player_pos_err,
            rep.max_mob_pos_err,
            rep.hp_mismatch_count,
            rep.unmatched_entity_count,
            rep.reason
        );
        assert_eq!(rep.ticks_compared, 235);
        assert!(
            !rep.coverage_mismatch,
            "G4({tag}) diff_replays reported incomplete timeline coverage: {}",
            rep.reason
        );
        assert_eq!(
            rep.player_presence_mismatch_count, 0,
            "G4({tag}) must never have a missing player snapshot: {}",
            rep.reason
        );
        assert!(
            rep.max_player_pos_err < 0.25,
            "G4({tag}) max_player_pos_err={:.3}u exceeded 0.25u threshold",
            rep.max_player_pos_err
        );
        assert!(
            rep.max_mob_pos_err < 1.65,
            "G4({tag}) max_mob_pos_err={:.3}u exceeded 1.65u threshold",
            rep.max_mob_pos_err
        );
        assert!(
            rep.hp_mismatch_count <= 2,
            "G4({tag}) hp_mismatch_count={} exceeded 2-tick phase alignment bound",
            rep.hp_mismatch_count
        );
        assert!(
            !rep.diagnostics_truncated,
            "G4({tag}) diagnostics must not be truncated"
        );
        assert_eq!(
            rep.unmatched_entity_count, 0,
            "G4({tag}) must have 0 unmatched entities across all 235 ticks: {}",
            rep.reason
        );
        // F-018 & F-091: inspect EVERY tick explicitly so unapproved entity/pos/HP/player mismatches fail!
        for td in &rep.per_tick {
            validate_unmatched_entities_complete(&format!("G4({tag})"), td)
                .unwrap_or_else(|msg| panic!("{msg}"));
            assert!(
                !td.player_presence_mismatch,
                "G4({tag}) tick {} had player presence mismatch ({})",
                td.ref_tick,
                td.detail
            );
            if td.diverged {
                assert!(
                    td.ref_tick >= 48,
                    "G4({tag}) tick {} diverged before leap phase: {}",
                    td.ref_tick,
                    td.detail
                );
            }
            assert!(
                td.player_pos_err < 0.25 && td.max_mob_pos_err < 1.65,
                "G4({tag}) tick {} exceeded pos bounds (p={:.3}u, m={:.3}u): {}",
                td.ref_tick,
                td.player_pos_err,
                td.max_mob_pos_err,
                td.detail
            );
            if !td.hp_match {
                assert!(
                    (60..=66).contains(&td.ref_tick) && td.player_hp_err <= 20.05,
                    "G4({tag}) tick {} had out-of-window HP mismatch Δ={:.2} ({})",
                    td.ref_tick,
                    td.player_hp_err,
                    td.detail
                );
            }
            assert!(
                td.missing_entities.is_empty() && td.extra_entities.is_empty(),
                "G4({tag}) tick {} had unexpected entity mismatch (missing={:?}, extra={:?})",
                td.ref_tick,
                td.missing_entities,
                td.extra_entities
            );
        }
        if let Some(div_t) = rep.first_divergence_tick {
            assert!(
                div_t >= 48,
                "G4({tag}) diverged unexpectedly early at tick {div_t}: {}",
                rep.reason
            );
        }
    } else {
        skip_or_fail_live(&format!("G4({tag}) diff_replays"), "guardian_leap_and_charge.dstreplay");
    }
}

#[test]
fn g4_caves_ancient_guardian_fastdst_parity() {
    run_g4_ancient_guardian_parity(PhysicsBackendKind::FastDst, "fastdst");
}

#[cfg(feature = "bullet3")]
#[test]
fn g4_caves_ancient_guardian_bullet3_parity() {
    run_g4_ancient_guardian_parity(PhysicsBackendKind::Bullet3, "bullet3");
}

// ================================================================================================
// G5: Caves Live Save (`0000000004`), Caves `.npz` & `DSTCA001` Arena Boot
// ================================================================================================
#[test]
fn g5_caves_live_save_npz_and_arena_boot() {
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("G5", "scripts.zip");
        return;
    };
    let scripts = Arc::new(ScriptsArchive::load_zip(&zip_path).unwrap());
    let anims = load_anim_catalog();

    // 1. Live Caves save `0000000004`
    let cave_save = local_ref_path("saves/caves/0000000004");
    if cave_save.exists() {
        let cfg = SimConfig {
            world: WorldInput::Source(WorldSource::DstSave {
                snapshot_path: cave_save,
                user_session_path: None,
                shard: ShardKind::Caves,
            }),
            population_mode: SimPopulationMode::FullShard,
            seed: 768999,
            ..SimConfig::default()
        };
        let mut sim = Simulation::new(cfg, Arc::clone(&scripts), Arc::clone(&anims))
            .expect("boot G5 live Caves save");
        let sum = sim.world_summary().clone();
        assert_eq!(sum.shard, ShardKind::Caves);
        assert_eq!(sum.width, 425);
        assert_eq!(sum.height, 425);
        assert!(sum.hydrated_entity_count > 5_000);

        let has_nightmare: bool = sim
            .host()
            .lua()
            .load(
                r#"
                assert(TheWorld:HasTag("cave"), "Caves shard must have 'cave' tag")
                assert(TheWorld.has_ocean == false, "Caves shard must have has_ocean == false")
                local found_nm = false
                for _, node in ipairs(TheWorld.topology.nodes) do
                    for _, tag in ipairs(node.tags or {}) do
                        if tag == "Nightmare" or tag == "Labyrinth" or tag == "Atrium" then
                            found_nm = true
                        end
                    end
                end
                return found_nm
                "#,
            )
            .call(())
            .unwrap();
        assert!(has_nightmare, "Caves live save must contain Ruins/Nightmare topology tags");
        sim.step_ticks(15).unwrap();
        eprintln!(
            "G5 Caves Save PASS: {}x{} ents={} has_nightmare={has_nightmare}",
            sum.width, sum.height, sum.hydrated_entity_count
        );
    } else {
        skip_or_fail_live("G5 Caves save", "saves/caves/0000000004");
    }

    // 2. Sibling Caves `.npz`
    let caves_npz = sibling_dst_mcp_local("map_dataset/caves/map_00000.npz");
    if caves_npz.exists() {
        let cfg = SimConfig {
            world: WorldInput::Source(WorldSource::MapDatasetNpz {
                npz_path: caves_npz,
                seed: 7,
            }),
            seed: 7,
            ..SimConfig::default()
        };
        let mut sim = Simulation::new(cfg, Arc::clone(&scripts), Arc::clone(&anims))
            .expect("boot G5 Caves .npz");
        let sum = sim.world_summary().clone();
        assert_eq!(sum.shard, ShardKind::Caves);
        sim.exec_lua(r#"assert(TheWorld:HasTag("cave") and TheWorld.has_ocean == false)"#)
            .unwrap();
        sim.step_ticks(15).unwrap();
        eprintln!("G5 Caves .npz PASS: {}x{}", sum.width, sum.height);
    } else {
        skip_or_fail_live("G5 Caves .npz", "map_dataset/caves/map_00000.npz");
    }

    // 3. Sibling `DSTCA001` Combat Arena (`val.bin`)
    let arena_bin = sibling_dst_mcp_local("combat_arenas/val.bin");
    if arena_bin.exists() {
        let cfg = SimConfig {
            world: WorldInput::Source(WorldSource::CombatArenaBin {
                bin_path: arena_bin,
                arena_index: 0,
                scenario_id: "ag_val_0".to_owned(),
                seed: 1337,
            }),
            seed: 1337,
            ..SimConfig::default()
        };
        let mut sim =
            Simulation::new(cfg, scripts, anims).expect("boot G5 DSTCA001 combat arena");
        let has_subtile = sim.host().state().borrow().map.subtile_override.is_some();
        assert!(has_subtile, "DSTCA001 arena must install SubtileArenaMask");
        let center_passable: bool = sim
            .host()
            .lua()
            .load(r#"return TheWorld.Map:IsPassableAtPoint(0, 0, 0)"#)
            .call(())
            .unwrap();
        assert!(center_passable, "DSTCA001 arena center (0,0) must be passable");
        sim.step_ticks(30).unwrap();
        eprintln!("G5 DSTCA001 val.bin PASS: subtile_override=true center_passable=true");
    } else {
        skip_or_fail_live("G5 DSTCA001 val.bin", "combat_arenas/val.bin");
    }
}

// ================================================================================================
// Regression Suite for Round 1 Review Findings (F-015, F-016, F-037, F-039)
// ================================================================================================

#[test]
fn regression_f015_and_f016_hydration_and_saved_world_clock_restoration() {
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("F-015/F-016", "scripts.zip");
        return;
    };
    let scripts = Arc::new(ScriptsArchive::load_zip(&zip_path).unwrap());
    let anims = core_gameplay_anim_catalog();

    // 1. Construct a LoadedWorld with winter/night/cycles=17/nightmare="wild" + saved entities
    let map = WorldMap::new(32, 32, world_tiles::GRASS);
    let mut loaded = LoadedWorld::from_parts(
        ShardKind::Surface,
        map,
        RoadManager::new(),
        TopologyGraph::default(),
        GroundCreep::new(32, 32),
        Vec3::ZERO,
        vec![
            HydratedEntity {
                prefab: "pillar_ruins".to_owned(),
                pos: Vec3::new(6.0, 0.0, 0.0),
                save_id: Some(1),
                radius: Some(2.35),
                flags: 0,
                data_lua: None,
                scenario: None,
            },
            HydratedEntity {
                prefab: "custom_unregistered_prop".to_owned(),
                pos: Vec3::new(-4.0, 0.0, 3.0),
                save_id: Some(2),
                radius: Some(0.8),
                flags: 0,
                data_lua: None,
                scenario: None,
            },
        ],
    );
    loaded.clock = Some(WorldClockSnapshot {
        cycles: 17,
        phase: "night".to_owned(),
        total_time_in_phase: 120.0,
        remaining_time_in_phase: 60.0,
        season: "winter".to_owned(),
        elapsed_days_in_season: 4,
        remaining_days_in_season: 16,
        nightmare_phase: Some("wild".to_owned()),
        is_fullmoon: true,
        moisture: 125.0,
        wetness: 12.5,
        precip_type: "snow".to_owned(),
        temperature: Some(-8.5),
        ..WorldClockSnapshot::default()
    });

    let cfg = SimConfig {
        seed: 99,
        ..SimConfig::default()
    };
    let sim = Simulation::from_loaded_world(cfg, loaded, Arc::clone(&scripts), Arc::clone(&anims))
        .expect("boot F-015/F-016 simulation");

    // F-015: verify BOTH entities actually exist in HostState EntityStore + SpatialIndex + Lua Ents!
    let sum = sim.world_summary();
    assert_eq!(sum.hydrated_entity_count, 2);
    assert_eq!(sum.hydrated_prefab_count, 1);
    assert_eq!(sum.hydrated_record_count, 1);
    assert_eq!(sim.hydrated_guids().len(), 2);
    assert!(sim.host().state().borrow().entities.iter_valid().count() >= 2);
    let (found_count, found_pillar, found_prop): (usize, bool, bool) = sim
        .host()
        .lua()
        .load(
            r#"
            local ents = TheSim:FindEntities(0, 0, 0, 20.0)
            local has_p, has_c = false, false
            for _, e in ipairs(ents) do
                if e.prefab == "pillar_ruins" then has_p = true end
                if e.prefab == "custom_unregistered_prop" then has_c = true end
            end
            return #ents, has_p, has_c
            "#,
        )
        .call(())
        .unwrap();
    assert!(found_count >= 2 && found_pillar && found_prop);

    // F-016: verify saved clock/season/nightmare/temperature/ambient propagated to TheWorld.state!
    assert_eq!(sum.world_cycles, 17);
    assert_eq!(sum.world_phase, "night");
    assert_eq!(sum.world_season, "winter");
    let ambient = sim.host().state().borrow().lights.get_ambient_colour();
    assert!(
        ambient[0] > 0.0 && ambient[2] > ambient[0],
        "full-moon night snapshot must propagate full-moon ambient colour, got {ambient:?}"
    );
    sim.exec_lua(
        r#"
        assert(TheWorld.state.cycles == 17, "cycles mismatch")
        assert(TheWorld.state.phase == "night" and TheWorld.state.isnight and not TheWorld.state.isday, "phase flags inconsistent")
        assert(TheWorld.state.isfullmoon == true, "fullmoon flag not restored")
        assert(TheWorld.state.season == "winter" and TheWorld.state.iswinter and not TheWorld.state.isautumn, "season flags inconsistent")
        assert(math.abs(TheWorld.state.temperature - (-8.5)) < 1e-4, "saved temperature not restored")
        assert(TheWorld.state.issnowing == true and not TheWorld.state.israining, "precip flags not restored")
        assert(math.abs(TheWorld.state.moisture - 125.0) < 1e-4 and math.abs(TheWorld.state.wetness - 12.5) < 1e-4, "weather moisture/wetness not restored")
        assert(TheWorld.state.nightmarephase == "wild" and TheWorld.state.isnightmarewild and not TheWorld.state.isnightmarecalm, "nightmare flags inconsistent")
        "#,
    )
    .expect("F-016 saved clock assertions");

    // F-016: non-full-moon dark night snapshot boots in pitch darkness [0, 0, 0]!
    let mut dark_loaded = LoadedWorld::from_parts(
        ShardKind::Surface,
        WorldMap::new(16, 16, world_tiles::GRASS),
        RoadManager::new(),
        TopologyGraph::default(),
        GroundCreep::new(16, 16),
        Vec3::ZERO,
        Vec::new(),
    );
    dark_loaded.clock = Some(WorldClockSnapshot {
        cycles: 4,
        phase: "night".to_owned(),
        is_fullmoon: false,
        ..WorldClockSnapshot::default()
    });
    let sim_dark = Simulation::from_loaded_world(
        SimConfig::default(),
        dark_loaded,
        Arc::clone(&scripts),
        Arc::clone(&anims),
    )
    .expect("boot dark night snapshot");
    assert_eq!(
        sim_dark.host().state().borrow().lights.get_ambient_colour(),
        [0.0, 0.0, 0.0],
        "dark night snapshot must boot with [0,0,0] ambient"
    );

    // F-016: unsupported phase must fail fast with SimError::InvalidConfig!
    let mut bad_loaded = LoadedWorld::from_parts(
        ShardKind::Surface,
        WorldMap::new(16, 16, world_tiles::GRASS),
        RoadManager::new(),
        TopologyGraph::default(),
        GroundCreep::new(16, 16),
        Vec3::ZERO,
        Vec::new(),
    );
    bad_loaded.clock = Some(WorldClockSnapshot {
        cycles: 1,
        phase: "eclipse_unknown".to_owned(),
        ..WorldClockSnapshot::default()
    });
    let err = Simulation::from_loaded_world(SimConfig::default(), bad_loaded, scripts, anims)
        .err()
        .expect("invalid phase must fail fast");
    assert!(matches!(err, SimError::InvalidConfig(_)));
}

#[test]
fn regression_f037_delayed_pathfinder_search_progresses_in_step_tick() {
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("F-037", "scripts.zip");
        return;
    };
    let scripts = Arc::new(ScriptsArchive::load_zip(&zip_path).unwrap());
    let anims = core_gameplay_anim_catalog();
    let cfg = SimConfig {
        world: WorldInput::EmptyFlat {
            shard: ShardKind::Surface,
            width: 32,
            height: 32,
            default_tile: world_tiles::GRASS,
        },
        seed: 7,
        ..SimConfig::default()
    };
    let mut sim = Simulation::new(cfg, scripts, anims).expect("boot F-037 simulation");
    sim.host().state().borrow_mut().pathfinder.completion_delay_ticks = 3;

    let handle: u32 = sim
        .host()
        .lua()
        .load(r#"return TheWorld.Pathfinder:SubmitSearch(0, 0, 0, 16, 0, 0, {})"#)
        .call(())
        .unwrap();

    // Ticks 0, 1, 2: still calculating (STATUS_CALCULATING = 0)
    for expected_still_calc in 0..3 {
        let st: u32 = sim
            .host()
            .lua()
            .load(r#"local h = ...; return TheWorld.Pathfinder:GetSearchStatus(h)"#)
            .call(handle)
            .unwrap();
        assert_eq!(st, 0, "expected STATUS_CALCULATING before delay tick {expected_still_calc}");
        sim.step_tick().unwrap();
    }
    // After 3rd step_tick(): remaining_delay_ticks reaches 0 -> STATUS_FOUNDPATH = 1!
    let st_done: u32 = sim
        .host()
        .lua()
        .load(r#"local h = ...; return TheWorld.Pathfinder:GetSearchStatus(h)"#)
        .call(handle)
        .unwrap();
    assert_eq!(st_done, 1, "delayed pathfinder search must resolve to STATUS_FOUNDPATH after 3 ticks");
}

#[test]
fn regression_f039_replay_captures_world_env_and_tile_deltas() {
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("F-039", "scripts.zip");
        return;
    };
    let scripts = Arc::new(ScriptsArchive::load_zip(&zip_path).unwrap());
    let anims = core_gameplay_anim_catalog();
    let replay_out = local_replay_path("sim_f039_env_tile_deltas.dstreplay");
    let cfg = SimConfig {
        world: WorldInput::EmptyFlat {
            shard: ShardKind::Surface,
            width: 32,
            height: 32,
            default_tile: world_tiles::GRASS,
        },
        seed: 123,
        record_replay: Some(replay_out.clone()),
        replay_label: "sim_f039_env_tile_deltas".to_owned(),
        ..SimConfig::default()
    };
    let mut sim = Simulation::new(cfg, scripts, anims).expect("boot F-039 simulation");

    // Mutate WorldState fields + mutate a terrain tile from Lua before ticking
    sim.exec_lua(
        r#"
        TheWorld.state.cycles = 11
        TheWorld.state.phase = "night"
        TheWorld.state.time = 0.85
        TheWorld.state.nightmarephase = "wild"
        TheWorld.state.isfullmoon = true
        TheWorld.state.moisture = 42.5
        TheWorld.Map:SetTile(10, 12, WORLD_TILES.ROCKY)
        "#,
    )
    .unwrap();
    // F-039: calling manual `capture_replay_frame()` BEFORE `step_tick()` must NOT steal the
    // tile delta from the active ReplayWriter!
    let manual_frame = sim.capture_replay_frame().unwrap();
    assert_eq!(manual_frame.tile_deltas.len(), 1);
    assert_eq!(manual_frame.tile_deltas[0].tx, 10);
    assert_eq!(manual_frame.tile_deltas[0].ty, 12);
    assert_eq!(manual_frame.tile_deltas[0].new_tile, world_tiles::ROCKY);

    sim.step_tick().unwrap();
    // Second tick without tile change must emit 0 tile deltas
    sim.step_tick().unwrap();
    sim.finish_replay().unwrap();

    let mut reader = ReplayReader::open(&replay_out).unwrap();
    assert_eq!(reader.total_ticks(), 2);
    let f1 = reader.frame_by_index(0).unwrap();
    assert_eq!(f1.world_env.cycles, 11);
    assert_eq!(f1.world_env.phase, "night");
    assert!((f1.world_env.seg_frac - 0.85).abs() < 1e-4);
    assert_eq!(f1.world_env.nightmare_phase, "wild");
    assert!(f1.world_env.is_full_moon);
    assert!((f1.world_env.weather_moisture - 42.5).abs() < 1e-3);
    assert_eq!(f1.tile_deltas.len(), 1);
    assert_eq!(f1.tile_deltas[0].tx, 10);
    assert_eq!(f1.tile_deltas[0].ty, 12);
    assert_eq!(f1.tile_deltas[0].new_tile, world_tiles::ROCKY);

    let f2 = reader.frame_by_index(1).unwrap();
    assert!(f2.tile_deltas.is_empty(), "unchanged map tick must emit 0 tile deltas");
}

#[test]
fn regression_f016_custom_segments_and_inconsistent_phase_timing() {
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("F-016 segments", "scripts.zip");
        return;
    };
    let scripts = Arc::new(ScriptsArchive::load_zip(&zip_path).unwrap());
    let anims = core_gameplay_anim_catalog();

    // Custom winter segment layout: 5 day + 2 dusk + 9 night = 16 segs.
    // Dusk starts at 5/16 = 0.3125, span 2/16 = 0.125; halfway through dusk (rem=30 of total=60) -> 0.375!
    let mut loaded = LoadedWorld::from_parts(
        ShardKind::Surface,
        WorldMap::new(16, 16, world_tiles::GRASS),
        RoadManager::new(),
        TopologyGraph::default(),
        GroundCreep::new(16, 16),
        Vec3::ZERO,
        Vec::new(),
    );
    loaded.clock = Some(WorldClockSnapshot {
        cycles: 25,
        phase: "dusk".to_owned(),
        total_time_in_phase: 60.0,
        remaining_time_in_phase: 30.0,
        segs_day: 5,
        segs_dusk: 2,
        segs_night: 9,
        season: "winter".to_owned(),
        // Valid exact freezing temperature 0.0° must NOT be overwritten by seasonal default!
        temperature: Some(0.0),
        ..WorldClockSnapshot::default()
    });
    let sim = Simulation::from_loaded_world(
        SimConfig::default(),
        loaded,
        Arc::clone(&scripts),
        Arc::clone(&anims),
    )
    .expect("boot custom segment snapshot");
    let (time_val, temp_val): (f64, f64) = sim
        .host()
        .lua()
        .load("return TheWorld.state.time, TheWorld.state.temperature")
        .call(())
        .unwrap();
    assert!(
        (time_val - 0.375).abs() < 1e-4,
        "custom segment dusk midpoint must be 5/16 + 0.5*(2/16) = 0.375, got {time_val}"
    );
    assert!(
        temp_val.abs() < 1e-5,
        "valid 0.0° freezing saved temperature must be preserved, got {temp_val}"
    );

    // Inconsistent phase timing (remaining > total) must fail fast!
    let mut bad = LoadedWorld::from_parts(
        ShardKind::Surface,
        WorldMap::new(16, 16, world_tiles::GRASS),
        RoadManager::new(),
        TopologyGraph::default(),
        GroundCreep::new(16, 16),
        Vec3::ZERO,
        Vec::new(),
    );
    bad.clock = Some(WorldClockSnapshot {
        phase: "day".to_owned(),
        total_time_in_phase: 60.0,
        remaining_time_in_phase: 90.0,
        ..WorldClockSnapshot::default()
    });
    let err = Simulation::from_loaded_world(
        SimConfig::default(),
        bad,
        Arc::clone(&scripts),
        Arc::clone(&anims),
    )
    .err()
    .expect("remaining > total phase timing must be rejected");
    assert!(matches!(err, SimError::InvalidConfig(_)));

    // F-016: segment count overflow (`[u32::MAX, 1, 0]`) must fail with InvalidConfig (no panic/wrap)!
    let mut overflow_segs = LoadedWorld::from_parts(
        ShardKind::Surface,
        WorldMap::new(16, 16, world_tiles::GRASS),
        RoadManager::new(),
        TopologyGraph::default(),
        GroundCreep::new(16, 16),
        Vec3::ZERO,
        Vec::new(),
    );
    overflow_segs.clock = Some(WorldClockSnapshot {
        phase: "day".to_owned(),
        segs_day: u32::MAX,
        segs_dusk: 1,
        segs_night: 0,
        ..WorldClockSnapshot::default()
    });
    let err = Simulation::from_loaded_world(
        SimConfig::default(),
        overflow_segs,
        Arc::clone(&scripts),
        Arc::clone(&anims),
    )
    .err()
    .expect("u32 segment overflow must be rejected");
    assert!(matches!(err, SimError::InvalidConfig(_)));

    // F-016: when saved `total_time_in_phase` is absent (0), `remaining` exceeding the inferred
    // current phase duration (`segs_dusk=2 -> 60s`, even though full day is 480s) must be rejected!
    let mut bad_inferred = LoadedWorld::from_parts(
        ShardKind::Surface,
        WorldMap::new(16, 16, world_tiles::GRASS),
        RoadManager::new(),
        TopologyGraph::default(),
        GroundCreep::new(16, 16),
        Vec3::ZERO,
        Vec::new(),
    );
    bad_inferred.clock = Some(WorldClockSnapshot {
        phase: "dusk".to_owned(),
        total_time_in_phase: 0.0,
        remaining_time_in_phase: 90.0,
        segs_day: 8,
        segs_dusk: 2,
        segs_night: 6,
        ..WorldClockSnapshot::default()
    });
    let err = Simulation::from_loaded_world(SimConfig::default(), bad_inferred, scripts, anims)
        .err()
        .expect("remaining > inferred phase duration (60s) must be rejected");
    assert!(matches!(err, SimError::InvalidConfig(_)));
}

#[test]
fn regression_79_real_wilson_charlie_and_combat_death_lifecycle() {
    let Some(zip_path) = find_scripts_zip() else {
        skip_or_fail_live("#79 player death", "scripts.zip");
        return;
    };
    let scripts = Arc::new(ScriptsArchive::load_zip(&zip_path).unwrap());
    // F-018: use `load_anim_catalog()` so strict `DST_REQUIRE_LIVE_TESTS=1` exercises real Steam anims!
    let anims = load_anim_catalog();

    // Part A: Unlit Wilson killed by Charlie (`grue`) in pitch-black Caves -> full ghost transition (`F-067`, `F-070`)!
    {
        let cfg = SimConfig {
            world: WorldInput::EmptyFlat {
                shard: ShardKind::Caves,
                width: 32,
                height: 32,
                default_tile: world_tiles::MUD,
            },
            seed: 7901,
            ambient_rgb: Some([0.0, 0.0, 0.0]),
            ..SimConfig::default()
        };
        let mut sim = Simulation::new(cfg, Arc::clone(&scripts), Arc::clone(&anims))
            .expect("boot Charlie death sim");

        // F-070: verify unsupported client/shard RPCs AND missing/unregistered session operations fail loudly!
        sim.exec_lua(
            r#"
            assert(not pcall(function() return CLIENT_RPC.UnsupportedGameplayRpc end),
                "unknown CLIENT_RPC key must error")
            assert(not pcall(function() SendRPCToClient("UnsupportedGameplayRpc") end),
                "SendRPCToClient with unallowlisted code must error")
            assert(not pcall(function() return CLIENT_RPC.TryToTeachScrapbookData end),
                "TryToTeachScrapbookData requires server acknowledgement and must remain unallowlisted")
            assert(not pcall(function() SendRPCToClient("TryToTeachScrapbookData") end),
                "SendRPCToClient(TryToTeachScrapbookData) must error until server callback is supported")
            assert(not pcall(function() return SHARD_RPC.SyncWorld end),
                "unknown SHARD_RPC key must error")
            assert(not pcall(function() SendRPCToShard("SyncWorld") end),
                "SendRPCToShard must error in single-shard sim")
            assert(not pcall(function() DeleteUserSession(nil) end),
                "DeleteUserSession(nil) must error")
            assert(not pcall(function() SerializeUserSession(nil) end),
                "SerializeUserSession(nil) must error")
            local no_uid = CreateEntity("no_uid_ent")
            assert(not pcall(function() DeleteUserSession(no_uid) end),
                "DeleteUserSession on entity without userid must error")
            assert(not pcall(function() SerializeUserSession(no_uid) end),
                "SerializeUserSession on entity without userid must error")
            no_uid.userid = "KU_UNREGISTERED_999"
            assert(not pcall(function() DeleteUserSession(no_uid) end),
                "DeleteUserSession on unregistered userid must error")
            assert(not pcall(function() SerializeUserSession(no_uid) end),
                "SerializeUserSession on unregistered userid must error")
            assert(not pcall(function() TheNet:SerializeUserSession("KU_UNREGISTERED_999", "return {}", false, nil, "") end),
                "TheNet:SerializeUserSession on unregistered userid must error")
            assert(not pcall(function() TheNet:DeleteUserSession("KU_UNREGISTERED_999") end),
                "TheNet:DeleteUserSession on unregistered userid must error")
            no_uid:Remove()
            "#,
        )
        .expect("F-070 unsupported RPC/session guards must reject unsupported calls");

        let wg: u32 = sim
            .host()
            .lua()
            .load(
                r#"
                global("D_WILSON", "D_DIED", "D_BECAME_GHOST")
                local w = SpawnPrefab("wilson")
                w.userid = TheNet:GetUserID()
                w.Transform:SetPosition(0, 0, 0)
                w.components.health:SetCurrentHealth(10)
                table.insert(AllPlayers, w)
                ThePlayer = w
                D_DIED = false
                D_BECAME_GHOST = false
                w:ListenForEvent("death", function() D_DIED = true end)
                w:ListenForEvent("ms_becameghost", function() D_BECAME_GHOST = true end)
                D_WILSON = w
                return w.GUID
                "#,
            )
            .call(())
            .unwrap();
        sim.set_player_guid(Some(Guid(wg)));
        sim.wake_entity(Guid(wg)).unwrap();
        // F-065: registered local Wilson user resolves; unknown ID returns nil!
        sim.exec_lua(
            r#"
            local known = TheNet:GetClientTableForUser(TheNet:GetUserID())
            assert(type(known) == "table" and known.prefab == "wilson" and known.admin == true,
                "registered local player client record must resolve")
            assert(TheNet:GetClientTableForUser("KU_UNKNOWN_999") == nil,
                "unknown user ID must return nil (F-065)")
            -- Verify periodic experiencecollector XP grant (`CLIENT_RPC.AddSkillXP`) runs cleanly
            -- on long-lived warm players without crashing headless dst-sim.
            assert(D_WILSON.components.experiencecollector ~= nil,
                "Wilson must have experiencecollector component")
            D_WILSON.components.experiencecollector:UpdateXp()
            local saw_skill_xp = false
            for _, ev in ipairs(_DST_SIM_EVENTS or {}) do
                if ev.event == "client_rpc" and ev.detail == "AddSkillXP" then
                    saw_skill_xp = true
                    break
                end
            end
            assert(saw_skill_xp, "experiencecollector:UpdateXp must emit allowlisted CLIENT_RPC.AddSkillXP")
            "#,
        )
        .expect("F-065 registered vs unknown user client lookup and AddSkillXP allowlist");

        let mut died_tick = None;
        for t in 1..=600 {
            sim.step_tick().expect("Charlie death tick must not crash Lua");
            let died: bool = sim
                .host()
                .lua()
                .load("return D_DIED and D_WILSON.components.health:IsDead()")
                .call(())
                .unwrap();
            if died {
                died_tick = Some(t);
                break;
            }
        }
        assert!(
            died_tick.is_some(),
            "unlit 10-HP Wilson in pitch-black Caves must receive death event from Charlie within 600 ticks"
        );

        // F-067: step until death animation completes and Wilson ACTUALLY transitions into a playerghost!
        let mut became_ghost_tick = None;
        for t in 1..=120 {
            sim.step_tick()
                .expect("Charlie post-death -> ghost transition must run with zero Lua errors");
            let is_ghost: bool = sim
                .host()
                .lua()
                .load("return D_BECAME_GHOST and D_WILSON:HasTag('playerghost')")
                .call(())
                .unwrap();
            if is_ghost {
                became_ghost_tick = Some(t);
                break;
            }
        }
        assert!(
            became_ghost_tick.is_some(),
            "F-067: Charlie-killed Wilson must complete death anim and transition to playerghost (ms_becameghost)"
        );
        // Step 30 more ticks as a live ghost and verify ghost SG + tag + recorded ShowPopup RPC
        // AND real in-memory session serialize/delete persistence (`F-070`)!
        sim.step_ticks(30)
            .expect("Charlie post-ghost lifecycle must run 30 ticks with zero Lua errors");
        let (has_ghost_tag, sg_name, saw_popup, saw_serialize, saved_bytes, deleted_ok): (
            bool,
            String,
            bool,
            bool,
            usize,
            bool,
        ) = sim
            .host()
            .lua()
            .load(
                r#"
                local sg_name = (D_WILSON.sg and D_WILSON.sg.sg and D_WILSON.sg.sg.name) or ""
                local saw_popup = false
                for _, ev in ipairs(_DST_SIM_EVENTS) do
                    if ev.event == "client_rpc" and ev.detail == "ShowPopup" then
                        saw_popup = true
                    end
                end
                local saw_ser = false
                for _, entry in ipairs(_DST_SIM_SESSION_LOG) do
                    if entry.op == "serialize" and entry.userid == D_WILSON.userid and entry.bytes > 50 then
                        saw_ser = true
                    end
                end
                local saved = _DST_SIM_USER_SESSIONS[D_WILSON.userid]
                local saved_len = (saved and type(saved.data) == "string") and #saved.data or 0
                assert(not pcall(function() TheNet:SerializeUserSession(D_WILSON.userid, "", false, nil, "") end),
                    "empty payload must be rejected by TheNet:SerializeUserSession")
                -- Also verify DeleteUserSession removes the persisted in-memory record for the registered player!
                DeleteUserSession(D_WILSON)
                local saw_del = false
                for _, entry in ipairs(_DST_SIM_SESSION_LOG) do
                    if entry.op == "delete" and entry.userid == D_WILSON.userid then
                        saw_del = true
                    end
                end
                local deleted_ok = saw_del and (_DST_SIM_USER_SESSIONS[D_WILSON.userid] == nil)
                return D_WILSON:HasTag("playerghost"), sg_name, saw_popup, saw_ser, saved_len, deleted_ok
                "#,
            )
            .call(())
            .unwrap();
        assert!(has_ghost_tag, "Wilson must remain tagged playerghost post-transition");
        assert_eq!(sg_name, "wilsonghost", "Wilson must run SGwilsonghost post-death");
        assert!(saw_popup, "F-070: real death path must emit allowlisted CLIENT_RPC.ShowPopup diagnostic");
        assert!(saw_serialize && saved_bytes > 50, "F-070: real OnMakePlayerGhost must persist non-empty serialized session payload (got {saved_bytes} bytes)");
        assert!(deleted_ok, "F-070: DeleteUserSession must remove the persisted session entry and log deletion");

        // F-065 & F-070: verify rebinding `set_player_guid` from Wilson A to Wilson B strips A's
        // admin & Lua/native userid, auto-syncs B's userid WITHOUT manual Lua assignment, allows
        // ordinary replacement-player persistence, and rejects displaced/spoofed entity A!
        let wg2: u32 = sim
            .host()
            .lua()
            .load(
                r#"
                global("D_WILSON_B")
                local w2 = SpawnPrefab("wilson")
                w2.Transform:SetPosition(4, 0, 0)
                D_WILSON_B = w2
                return w2.GUID
                "#,
            )
            .call(())
            .unwrap();
        sim.set_player_guid(Some(Guid(wg2)));
        sim.exec_lua(
            r#"
            local active_uid = TheNet:GetUserID()
            assert(D_WILSON.Network:IsServerAdmin() == false,
                "F-065: displaced player A must lose admin authority on rebind")
            assert(D_WILSON.Network:GetUserID() == "",
                "F-065: displaced player A must have native userid cleared on rebind")
            assert(D_WILSON.userid == "",
                "F-070: displaced player A must have Lua userid cleared on rebind")
            assert(D_WILSON_B.Network:IsServerAdmin() == true,
                "F-065: replacement player B must hold admin authority after rebind")
            assert(D_WILSON_B.userid == active_uid and D_WILSON_B.Network:GetUserID() == active_uid,
                "F-070: replacement player B must receive active userid without manual Lua assignment")

            -- Ordinary replacement-player persistence succeeds without manually setting B.userid:
            SerializeUserSession(D_WILSON_B)
            local saved_b = _DST_SIM_USER_SESSIONS[active_uid]
            assert(saved_b ~= nil and type(saved_b.data) == "string" and #saved_b.data > 50,
                "F-070: replacement player B session serialization must persist non-empty payload")
            local snapshot_b = saved_b.data

            -- Displaced player A cannot serialize or delete B's session (neither cleared nor spoofed):
            assert(not pcall(function() SerializeUserSession(D_WILSON) end),
                "F-070: displaced player A must not serialize session")
            assert(not pcall(function() DeleteUserSession(D_WILSON) end),
                "F-070: displaced player A must not delete session")
            D_WILSON.userid = active_uid -- attempt Lua-field spoofing of B's userid!
            assert(not pcall(function() SerializeUserSession(D_WILSON) end),
                "F-070: spoofed Lua userid on displaced player A must not overwrite B's session")
            assert(not pcall(function() DeleteUserSession(D_WILSON) end),
                "F-070: spoofed Lua userid on displaced player A must not delete B's session")
            -- Even swapping mutable Network / GUID / entity fields on displaced player A MUST fail!
            local orig_net = D_WILSON.Network
            D_WILSON.Network = D_WILSON_B.Network
            assert(not pcall(function() SerializeUserSession(D_WILSON) end),
                "F-070: displaced player A carrying B.Network proxy must not serialize B's session")
            assert(not pcall(function() DeleteUserSession(D_WILSON) end),
                "F-070: displaced player A carrying B.Network proxy must not delete B's session")
            D_WILSON.Network = orig_net
            assert(_DST_SIM_USER_SESSIONS[active_uid] ~= nil and _DST_SIM_USER_SESSIONS[active_uid].data == snapshot_b,
                "F-070: replacement player B's persisted session must remain intact after rejected stale-entity calls")
            "#,
        )
        .expect("F-065/F-070 rebind strips displaced authority and protects replacement session");
    }

    // Part B: Lethal combat hit death (`DoDelta` with afflicter) -> full ghost transition (`F-067`)!
    {
        let cfg = SimConfig {
            world: WorldInput::EmptyFlat {
                shard: ShardKind::Surface,
                width: 32,
                height: 32,
                default_tile: world_tiles::GRASS,
            },
            seed: 7902,
            ..SimConfig::default()
        };
        let mut sim = Simulation::new(cfg, scripts, anims).expect("boot combat death sim");
        let wg: u32 = sim
            .host()
            .lua()
            .load(
                r#"
                global("C_WILSON", "C_SPIDER", "C_DIED", "C_BECAME_GHOST")
                local w = SpawnPrefab("wilson")
                w.userid = TheNet:GetUserID()
                w.Transform:SetPosition(0, 0, 0)
                w.components.health:SetCurrentHealth(15)
                table.insert(AllPlayers, w)
                ThePlayer = w
                C_DIED = false
                C_BECAME_GHOST = false
                w:ListenForEvent("death", function() C_DIED = true end)
                w:ListenForEvent("ms_becameghost", function() C_BECAME_GHOST = true end)
                local s = SpawnPrefab("spider")
                s.Transform:SetPosition(2, 0, 0)
                C_WILSON, C_SPIDER = w, s
                return w.GUID
                "#,
            )
            .call(())
            .unwrap();
        sim.set_player_guid(Some(Guid(wg)));
        sim.wake_entity(Guid(wg)).unwrap();
        // F-065: registered local Wilson user resolves; unknown ID returns nil!
        sim.exec_lua(
            r#"
            local known = TheNet:GetClientTableForUser(TheNet:GetUserID())
            assert(type(known) == "table" and known.prefab == "wilson" and known.admin == true,
                "registered local player client record must resolve")
            assert(TheNet:GetClientTableForUser("KU_UNKNOWN_999") == nil,
                "unknown user ID must return nil (F-065)")
            "#,
        )
        .expect("F-065 registered vs unknown user client lookup");
        sim.step_ticks(5).unwrap();
        sim.exec_lua(r#"C_WILSON.components.combat:GetAttacked(C_SPIDER, 100)"#)
            .expect("lethal combat hit must not crash OnPlayerDeath/ShowPopUp");

        let mut became_ghost_tick = None;
        for t in 1..=120 {
            sim.step_tick()
                .expect("combat post-death -> ghost transition must run cleanly");
            let is_ghost: bool = sim
                .host()
                .lua()
                .load("return C_DIED and C_BECAME_GHOST and C_WILSON:HasTag('playerghost')")
                .call(())
                .unwrap();
            if is_ghost {
                became_ghost_tick = Some(t);
                break;
            }
        }
        assert!(
            became_ghost_tick.is_some(),
            "F-067: combat-killed Wilson must receive death + ms_becameghost and acquire playerghost tag"
        );
        sim.step_ticks(30)
            .expect("post-combat-death ghost lifecycle must run 30 ticks cleanly");
        let (has_ghost_tag, sg_name): (bool, String) = sim
            .host()
            .lua()
            .load(
                r#"
                local sg_name = (C_WILSON.sg and C_WILSON.sg.sg and C_WILSON.sg.sg.name) or ""
                return C_WILSON:HasTag("playerghost"), sg_name
                "#,
            )
            .call(())
            .unwrap();
        assert!(has_ghost_tag, "combat-killed Wilson must hold playerghost tag");
        assert_eq!(sg_name, "wilsonghost", "combat-killed Wilson must transition to SGwilsonghost");
    }
}

/// Negative fixture test (`F-018`): proves G1's prefab-specific matched-entity audit permits
/// `<= 3.0u` RNG fling scatter strictly for dropped `log` entities at `t >= 161`, while rejecting
/// post-chop drift on unrelated entities (`evergreen_short`, `lantern`, `carrot`), pre-chop `log`
/// drift, and oversized `log` drift (`> 3.0u`).
#[test]
fn regression_f018_g1_matched_entity_audit_rejects_unrelated_post_chop_drift() {
    let ok_post_chop_log = vec![TickDivergence {
        ref_tick: 182,
        matched_entity_drifts: vec![
            MatchedEntityDrift {
                prefab: "log".to_owned(),
                guid: 20,
                pos_err: 2.74,
            },
            MatchedEntityDrift {
                prefab: "lantern".to_owned(),
                guid: 11,
                pos_err: 0.05,
            },
        ],
        ..TickDivergence::default()
    }];
    assert!(
        validate_g1_matched_entity_drifts(&ok_post_chop_log).is_ok(),
        "approved post-chop dropped log scatter (2.74u <= 3.0u) with stationary lantern must pass"
    );

    let bad_unrelated_post_chop = vec![TickDivergence {
        ref_tick: 182,
        matched_entity_drifts: vec![
            MatchedEntityDrift {
                prefab: "log".to_owned(),
                guid: 20,
                pos_err: 2.74,
            },
            MatchedEntityDrift {
                prefab: "evergreen_short".to_owned(),
                guid: 9,
                pos_err: 0.80,
            },
        ],
        ..TickDivergence::default()
    }];
    let err = validate_g1_matched_entity_drifts(&bad_unrelated_post_chop)
        .expect_err("unrelated matched entity drifting 0.80u after tick 160 must be rejected");
    assert!(
        err.contains("evergreen_short"),
        "error must identify drifting unrelated prefab, got: {err}"
    );

    let bad_pre_chop_log = vec![TickDivergence {
        ref_tick: 100,
        matched_entity_drifts: vec![MatchedEntityDrift {
            prefab: "log".to_owned(),
            guid: 20,
            pos_err: 0.80,
        }],
        ..TickDivergence::default()
    }];
    assert!(
        validate_g1_matched_entity_drifts(&bad_pre_chop_log).is_err(),
        "pre-chop log drift >= 0.25u must be rejected"
    );

    let bad_oversized_log = vec![TickDivergence {
        ref_tick: 182,
        matched_entity_drifts: vec![MatchedEntityDrift {
            prefab: "log".to_owned(),
            guid: 20,
            pos_err: 3.50,
        }],
        ..TickDivergence::default()
    }];
    assert!(
        validate_g1_matched_entity_drifts(&bad_oversized_log).is_err(),
        "post-chop log drift > 3.0u must be rejected"
    );

    // F-018: non-finite displacement (`NaN` / `Inf`) MUST be rejected for BOTH ordinary entities
    // and post-chop logs!
    let bad_nan_ordinary = vec![TickDivergence {
        ref_tick: 182,
        matched_entity_drifts: vec![MatchedEntityDrift {
            prefab: "lantern".to_owned(),
            guid: 11,
            pos_err: f32::NAN,
        }],
        ..TickDivergence::default()
    }];
    assert!(
        validate_g1_matched_entity_drifts(&bad_nan_ordinary)
            .expect_err("NaN drift on ordinary entity must be rejected")
            .contains("non-finite")
    );

    let bad_nan_log = vec![TickDivergence {
        ref_tick: 182,
        matched_entity_drifts: vec![MatchedEntityDrift {
            prefab: "log".to_owned(),
            guid: 20,
            pos_err: f32::NAN,
        }],
        ..TickDivergence::default()
    }];
    assert!(
        validate_g1_matched_entity_drifts(&bad_nan_log)
            .expect_err("NaN drift on post-chop log must be rejected")
            .contains("non-finite")
    );

    let bad_inf_log = vec![TickDivergence {
        ref_tick: 182,
        matched_entity_drifts: vec![MatchedEntityDrift {
            prefab: "log".to_owned(),
            guid: 20,
            pos_err: f32::INFINITY,
        }],
        ..TickDivergence::default()
    }];
    assert!(
        validate_g1_matched_entity_drifts(&bad_inf_log)
            .expect_err("Inf drift on post-chop log must be rejected")
            .contains("non-finite")
    );

    // F-088: verify strict `< 0.25` threshold boundary (`0.25_f32.next_down()`) directly through
    // `diff_replays` for pre-tick-75 matched entity displacements (`0.2495u` & `next_down()` pass
    // with zero early divergence; exact `0.25u` diverges and is recorded in `matched_entity_drifts`).
    let make_single_frame_reader = |entity_x: f32| {
        let meta = dst_replay::ReplayMetadata::default();
        let world = dst_replay::ReplayStaticWorld {
            width: 16,
            height: 16,
            ..dst_replay::ReplayStaticWorld::default()
        };
        let frame = dst_replay::ReplayFrame {
            tick: 10,
            sim_t: 10.0 / 30.0,
            player: Some(dst_replay::PlayerSnap {
                guid: Guid(1),
                hp: 150.0,
                hp_max: 150.0,
                ..dst_replay::PlayerSnap::default()
            }),
            entities: vec![dst_replay::EntitySnap {
                guid: Guid(9),
                prefab: "evergreen_short".to_owned(),
                pos: Vec3::new(entity_x, 0.0, 0.0),
                ..dst_replay::EntitySnap::default()
            }],
            ..dst_replay::ReplayFrame::default()
        };
        ReplayReader::from_frames(meta, world, vec![frame]).unwrap()
    };
    let opts = DiffOpts {
        pos_epsilon: 0.25,
        mob_pos_epsilon: G1_STRICT_MOB_POS_EPSILON,
        hp_epsilon: 0.05,
        check_anim: false,
        check_sg: false,
        record_matched_drifts: true,
        ..DiffOpts::default()
    };
    for ok_dx in [0.2495_f32, G1_STRICT_MOB_POS_EPSILON] {
        let mut r_ref = make_single_frame_reader(0.0);
        let mut r_cand = make_single_frame_reader(ok_dx);
        let rep = diff_replays(&mut r_ref, &mut r_cand, opts.clone()).unwrap();
        assert_eq!(
            rep.first_divergence_tick, None,
            "F-088: displacement {ok_dx} (< 0.25) at tick 10 must not trigger early divergence"
        );
        assert!(validate_g1_matched_entity_drifts(&rep.per_tick).is_ok());
    }
    {
        let mut r_ref = make_single_frame_reader(0.0);
        let mut r_cand = make_single_frame_reader(0.25_f32);
        let rep = diff_replays(&mut r_ref, &mut r_cand, opts).unwrap();
        assert_eq!(
            rep.first_divergence_tick,
            Some(10),
            "F-088: displacement == 0.25 at tick 10 must trigger divergence"
        );
        assert_eq!(rep.per_tick[0].matched_entity_drifts.len(), 1);
        assert!(
            validate_g1_matched_entity_drifts(&rep.per_tick).is_err(),
            "F-088: displacement == 0.25 must be rejected by validate_g1_matched_entity_drifts"
        );
    }

    // F-091: truncated unmatched-entity diagnostics (e.g. 17 missing entities with only 16 retained
    // labels) MUST fail the gate audit instead of letting a 17th forbidden entity pass silently!
    let make_many_entities_reader = |count: u32| {
        let meta = dst_replay::ReplayMetadata::default();
        let world = dst_replay::ReplayStaticWorld {
            width: 16,
            height: 16,
            ..dst_replay::ReplayStaticWorld::default()
        };
        let entities = (1..=count)
            .map(|i| dst_replay::EntitySnap {
                guid: Guid(100 + i),
                prefab: if i <= 16 {
                    "log".to_owned()
                } else {
                    "forbidden_entity".to_owned()
                },
                pos: Vec3::new(i as f32, 0.0, 0.0),
                ..dst_replay::EntitySnap::default()
            })
            .collect();
        let frame = dst_replay::ReplayFrame {
            tick: 170,
            sim_t: 170.0 / 30.0,
            player: Some(dst_replay::PlayerSnap {
                guid: Guid(1),
                hp: 150.0,
                hp_max: 150.0,
                ..dst_replay::PlayerSnap::default()
            }),
            entities,
            ..dst_replay::ReplayFrame::default()
        };
        ReplayReader::from_frames(meta, world, vec![frame]).unwrap()
    };
    let mut r_many = make_many_entities_reader(17);
    let mut r_none = make_many_entities_reader(0);
    let rep_trunc = diff_replays(&mut r_many, &mut r_none, DiffOpts::default()).unwrap();
    assert!(
        rep_trunc.diagnostics_truncated,
        "F-091: 17 missing entities must set report.diagnostics_truncated"
    );
    assert_eq!(rep_trunc.unmatched_entity_count, 17);
    assert!(
        validate_unmatched_entities_complete("G1", &rep_trunc.per_tick[0]).is_err(),
        "F-091: truncated unmatched-entity list hiding a 17th forbidden entity must fail audit"
    );
}

#[test]
fn phase4_dynamic_overworld_clock_fullmoon_seasons_weather() {
    let Some(scripts_zip) = find_scripts_zip() else {
        skip_or_fail_live("phase4_dynamic_overworld", "scripts.zip");
        return;
    };
    let scripts = Arc::new(ScriptsArchive::load_zip(&scripts_zip).expect("open scripts.zip"));
    let anims = core_gameplay_anim_catalog();

    let cfg = SimConfig {
        world: WorldInput::EmptyFlat {
            shard: ShardKind::Surface,
            width: 32,
            height: 32,
            default_tile: world_tiles::GRASS,
        },
        enable_dynamic_world: true,
        seed: 4242,
        ..SimConfig::default()
    };
    let mut sim = Simulation::new(cfg, scripts, anims).expect("boot Phase 4 dynamic overworld");

    // 1. Verify authentic world.net components are present and day starts bright.
    let (has_all, phase0, r0, g0, b0): (bool, String, f64, f64, f64) = sim
        .host()
        .lua()
        .load(
            r#"
            local c = TheWorld.net.components
            local ok = c.clock ~= nil and c.seasons ~= nil and c.worldtemperature ~= nil and c.weather ~= nil
            local r, g, b = TheSim:GetAmbientColour()
            return ok, TheWorld.state.phase, r, g, b
            "#,
        )
        .call(())
        .unwrap();
    assert!(has_all, "dynamic overworld must attach clock, seasons, worldtemperature, weather");
    assert_eq!(phase0, "day");
    assert!(r0 > 0.9 && g0 > 0.8 && b0 > 0.5, "daytime ambient should be sunlit, got ({r0},{g0},{b0})");

    // 2. Step live 30 Hz ticks and verify world.state.time advances organically.
    let time_before: f64 = sim.host().lua().load("return TheWorld.state.time").call(()).unwrap();
    for _ in 0..30 {
        sim.step_tick().unwrap();
    }
    let time_after: f64 = sim.host().lua().load("return TheWorld.state.time").call(()).unwrap();
    assert!(
        time_after > time_before,
        "world.state.time must advance organically under step_tick(): before={time_before}, after={time_after}"
    );

    // 3. Spawn a real pigman, advance day -> dusk -> dark night, verify ambient drops to 0.
    sim.exec_lua(
        r#"
        PHASE4_PIG = SpawnPrefab("pigman")
        PHASE4_PIG.Transform:SetPosition(4, 0, 0)
        "#,
    )
    .unwrap();
    sim.step_tick().unwrap();

    // Advance past Day 1 daylight (autumn Day 1 has up to 10 day segs = 300s) into dusk, then night.
    let time_to_dusk: f64 = sim
        .host()
        .lua()
        .load("return TheWorld.net.components.clock:GetTimeUntilPhase('dusk')")
        .call(())
        .unwrap();
    sim.advance_world_clock((time_to_dusk as f32) + 5.0).unwrap();
    let (phase_dusk, rd, gd, bd): (String, f64, f64, f64) = sim
        .host()
        .lua()
        .load("local r,g,b = TheSim:GetAmbientColour(); return TheWorld.state.phase, r, g, b")
        .call(())
        .unwrap();
    assert_eq!(phase_dusk, "dusk");
    assert!(
        (rd - 150.0 / 255.0).abs() < 0.05 && (gd - 150.0 / 255.0).abs() < 0.05,
        "dusk ambient should dim to ~0.588, got ({rd},{gd},{bd})"
    );

    let time_to_night: f64 = sim
        .host()
        .lua()
        .load("return TheWorld.net.components.clock:GetTimeUntilPhase('night')")
        .call(())
        .unwrap();
    sim.advance_world_clock((time_to_night as f32) + 5.0).unwrap();
    let (phase_night, rn, gn, bn, was_were): (String, f64, f64, f64, bool) = sim
        .host()
        .lua()
        .load(
            r#"
            local r,g,b = TheSim:GetAmbientColour()
            return TheWorld.state.phase, r, g, b, PHASE4_PIG.components.werebeast:IsInWereState()
            "#,
        )
        .call(())
        .unwrap();
    assert_eq!(phase_night, "night");
    assert!(rn < 0.01 && gn < 0.01 && bn < 0.01, "non-fullmoon night must be pitch dark, got ({rn},{gn},{bn})");
    assert!(!was_were, "pigman must remain normal on a non-fullmoon night");

    // 4. Trigger full moon during night -> ambient rises to full-moon light AND pigman transforms to werepig!
    sim.exec_lua(r#"TheWorld:PushEvent("ms_setmoonphase", { moonphase = "full", iswaxing = false })"#)
        .unwrap();
    for _ in 0..90 {
        sim.step_tick().unwrap();
    }
    let (is_fm, rf, gf, bf, is_were): (bool, f64, f64, f64, bool) = sim
        .host()
        .lua()
        .load(
            r#"
            local r,g,b = TheSim:GetAmbientColour()
            return TheWorld.state.isfullmoon, r, g, b, PHASE4_PIG.components.werebeast:IsInWereState()
            "#,
        )
        .call(())
        .unwrap();
    assert!(is_fm, "full moon must be active");
    assert!(
        rf > 0.25 && gf > 0.40 && bf > 0.55,
        "full moon night ambient must brighten to lunar blue, got ({rf},{gf},{bf})"
    );
    assert!(is_were, "real Build 768999 pigman must transform into werepig on full moon!");

    // 5. Switch to winter -> advance 4 days into freezing mid-winter -> force winter snowfall!
    sim.exec_lua(r#"TheWorld:PushEvent("ms_setseason", "winter")"#)
        .unwrap();
    sim.advance_world_clock(480.0 * 4.0).unwrap();
    sim.exec_lua(r#"TheWorld:PushEvent("ms_forceprecipitation", true)"#)
        .unwrap();
    sim.advance_world_clock(2.0).unwrap();
    sim.advance_world_clock(20.0).unwrap();
    for _ in 0..10 {
        sim.step_tick().unwrap();
    }
    let (season, temp, is_snowing, is_raining): (String, f64, bool, bool) = sim
        .host()
        .lua()
        .load(
            "return TheWorld.state.season, TheWorld.state.temperature, TheWorld.state.issnowing, TheWorld.state.israining",
        )
        .call(())
        .unwrap();
    assert_eq!(season, "winter");
    assert!(
        temp < 15.0,
        "winter worldtemperature must drop well below autumn warmth, got {temp:.2}C"
    );
    assert!(
        is_snowing || is_raining,
        "ms_forceprecipitation must trigger active winter snow or rain"
    );
}

#[test]
fn phase4_dynamic_caves_nightmare_and_weather() {
    let Some(scripts_zip) = find_scripts_zip() else {
        skip_or_fail_live("phase4_dynamic_caves", "scripts.zip");
        return;
    };
    let scripts = Arc::new(ScriptsArchive::load_zip(&scripts_zip).expect("open scripts.zip"));
    let anims = core_gameplay_anim_catalog();

    let cfg = SimConfig {
        world: WorldInput::EmptyFlat {
            shard: ShardKind::Caves,
            width: 32,
            height: 32,
            default_tile: world_tiles::CAVE,
        },
        enable_dynamic_world: true,
        seed: 7331,
        ..SimConfig::default()
    };
    let mut sim = Simulation::new(cfg, scripts, anims).expect("boot Phase 4 dynamic caves");

    let (has_all, is_master_shard, rc, gc, bc): (bool, bool, f64, f64, f64) = sim
        .host()
        .lua()
        .load(
            r#"
            local c = TheWorld.net.components
            local ok = c.clock ~= nil and c.seasons ~= nil and c.worldtemperature ~= nil
                and c.caveweather ~= nil and c.nightmareclock ~= nil
            local r, g, b = TheSim:GetAmbientColour()
            return ok, TheWorld.ismastershard, r, g, b
            "#,
        )
        .call(())
        .unwrap();
    assert!(has_all, "dynamic caves must attach clock, seasons, worldtemperature, caveweather, nightmareclock");
    assert!(!is_master_shard, "caves shard must preserve TheWorld.ismastershard == false");
    assert!(rc < 0.01 && gc < 0.01 && bc < 0.01, "caves ambient must remain pitch dark");

    // Advance nightmare clock through calm -> warn -> wild -> dawn and verify every phase triggers!
    let mut seen_phases = Vec::new();
    for _ in 0..24 {
        let ph: String = sim
            .host()
            .lua()
            .load("return TheWorld.state.nightmarephase")
            .call(())
            .unwrap();
        if seen_phases.last().map(String::as_str) != Some(ph.as_str()) {
            seen_phases.push(ph);
        }
        sim.advance_world_clock(60.0).unwrap();
    }
    for required in ["calm", "warn", "wild", "dawn"] {
        assert!(
            seen_phases.iter().any(|p| p == required),
            "nightmareclock must cycle through '{required}', observed: {seen_phases:?}"
        );
    }

    // Force cave rain -> start precipitation on first update, then accumulate real wetness!
    sim.exec_lua(r#"TheWorld:PushEvent("ms_forceprecipitation", true)"#)
        .unwrap();
    sim.advance_world_clock(2.0).unwrap();
    sim.advance_world_clock(45.0).unwrap();
    let (raining, wetness): (bool, f64) = sim
        .host()
        .lua()
        .load("return TheWorld.state.israining, TheWorld.state.wetness")
        .call(())
        .unwrap();
    assert!(raining, "caveweather must support forced cave rain");
    assert!(wetness > 0.0, "cave rain must accumulate wetness, got {wetness}");
}

#[test]
fn phase4_two_pass_persist_data_and_user_session_restore() {
    let Some(scripts_zip) = find_scripts_zip() else {
        skip_or_fail_live("phase4_two_pass_persist", "scripts.zip");
        return;
    };
    let scripts = Arc::new(ScriptsArchive::load_zip(&scripts_zip).expect("open scripts.zip"));
    let anims = core_gameplay_anim_catalog();

    // Build a LoadedWorld carrying 2-pass persist data:
    // - rock1 (save_id=501) partially mined to workleft=2
    // - evergreen (save_id=504) saved as a chopped stump
    // - pighouse (save_id=502) and pigman (save_id=503) referencing each other via save_id
    let map = WorldMap::try_new(24, 24, world_tiles::GRASS).unwrap();
    let entities = vec![
        HydratedEntity {
            prefab: "rock1".to_owned(),
            pos: Vec3::new(6.0, 0.0, 0.0),
            save_id: Some(501),
            radius: None,
            flags: 0,
            data_lua: Some("{ workable = { workleft = 2 } }".to_owned()),
            scenario: None,
        },
        HydratedEntity {
            prefab: "evergreen".to_owned(),
            pos: Vec3::new(9.0, 0.0, 0.0),
            save_id: Some(504),
            radius: None,
            flags: 0,
            data_lua: Some("{ stump = true }".to_owned()),
            scenario: None,
        },
        HydratedEntity {
            prefab: "pighouse".to_owned(),
            pos: Vec3::new(-8.0, 0.0, 0.0),
            save_id: Some(502),
            radius: None,
            flags: 0,
            data_lua: Some("{ spawner = { childid = 503 } }".to_owned()),
            scenario: None,
        },
        HydratedEntity {
            prefab: "pigman".to_owned(),
            pos: Vec3::new(-6.0, 0.0, 0.0),
            save_id: Some(503),
            radius: None,
            flags: 0,
            data_lua: Some("{ health = { health = 123 } }".to_owned()),
            scenario: None,
        },
    ];
    let loaded = LoadedWorld::from_parts(
        ShardKind::Surface,
        map,
        RoadManager::new(),
        TopologyGraph::default(),
        GroundCreep::new(24, 24),
        Vec3::ZERO,
        entities,
    );
    let cfg = SimConfig {
        population_mode: SimPopulationMode::RoiCrop {
            center: Vec3::ZERO,
            radius: 32.0,
        },
        seed: 9001,
        ..SimConfig::default()
    };
    let mut sim = Simulation::from_loaded_world(cfg, loaded, Arc::clone(&scripts), anims)
        .expect("boot 2-pass persisted world");

    let (workleft, is_stump, pig_hp, home_linked): (f64, bool, f64, bool) = sim
        .host()
        .lua()
        .load(
            r#"
            local rock, tree, house, pig
            for _, e in pairs(Ents) do
                if e.prefab == "rock1" then rock = e
                elseif e.prefab == "evergreen" then tree = e
                elseif e.prefab == "pighouse" then house = e
                elseif e.prefab == "pigman" then pig = e
                end
            end
            local wl = rock and rock.components.workable and rock.components.workable.workleft or -1
            local stump = tree ~= nil and tree:HasTag("stump") or false
            local hp = pig and pig.components.health and pig.components.health.currenthealth or -1
            local linked = (house ~= nil and pig ~= nil
                and house.components.spawner ~= nil
                and house.components.spawner.child == pig)
            return wl, stump, hp, linked
            "#,
        )
        .call(())
        .unwrap();
    assert!((workleft - 2.0).abs() < 0.01, "rock1 workleft must be restored to 2, got {workleft}");
    assert!(is_stump, "evergreen stump flag must be restored by OnLoad");
    assert!((pig_hp - 123.0).abs() < 0.01, "pigman health must be restored to 123, got {pig_hp}");
    assert!(home_linked, "LoadPostPass must relink pighouse.components.spawner.child -> pigman!");

    // Restore Wilson's vitals + inventory from a UserSession record via restore_user_session_lua.
    let wilson_raw: u32 = sim
        .host()
        .lua()
        .load(
            r#"
            local p = SpawnPrefab("wilson")
            p.Transform:SetPosition(0, 0, 0)
            ThePlayer = p
            AllPlayers = { p }
            return p.GUID
            "#,
        )
        .call(())
        .unwrap();
    let wilson_guid = Guid(wilson_raw);
    sim.set_player_guid(Some(wilson_guid));
    let user_session_lua = r#"return {
        prefab = "wilson",
        data = {
            health = { health = 73 },
            hunger = { hunger = 64 },
            sanity = { current = 88 },
            inventory = {
                items = {
                    [1] = { prefab = "spear", data = { finiteuses = { uses = 42 } } },
                },
                equip = {
                    body = { prefab = "armorwood", data = { armor = { condition = 210 } } },
                },
            },
        },
    }"#;
    sim.restore_user_session_lua(wilson_guid, user_session_lua)
        .expect("restore_user_session_lua must succeed");

    let (hp, hunger, sanity, slot1_prefab, slot1_uses, body_prefab, body_cond): (
        f64,
        f64,
        f64,
        String,
        f64,
        String,
        f64,
    ) = sim
        .host()
        .lua()
        .load(
            r#"
            local p = ThePlayer
            local inv = p.components.inventory
            local s1 = inv:GetItemInSlot(1)
            local body = inv:GetEquippedItem(EQUIPSLOTS.BODY)
            return p.components.health.currenthealth,
                   p.components.hunger.current,
                   p.components.sanity.current,
                   s1 and s1.prefab or "",
                   s1 and s1.components.finiteuses and s1.components.finiteuses:GetUses() or -1,
                   body and body.prefab or "",
                   body and body.components.armor and body.components.armor.condition or -1
            "#,
        )
        .call(())
        .unwrap();
    assert!((hp - 73.0).abs() < 0.05, "restored health=73, got {hp}");
    assert!((hunger - 64.0).abs() < 0.05, "restored hunger=64, got {hunger}");
    assert!((sanity - 88.0).abs() < 0.05, "restored sanity=88, got {sanity}");
    assert_eq!(slot1_prefab, "spear");
    assert!((slot1_uses - 42.0).abs() < 0.05, "restored spear uses=42, got {slot1_uses}");
    assert_eq!(body_prefab, "armorwood");
    assert!((body_cond - 210.0).abs() < 0.05, "restored armorwood condition=210, got {body_cond}");

    // Sandbox verification: malicious global access in a user session payload must fail closed!
    let evil_payload = r#"return { data = { pwn = SpawnPrefab("spear") } }"#;
    assert!(
        sim.restore_user_session_lua(wilson_guid, evil_payload).is_err(),
        "zero-global sandbox must reject executable global calls in user session records"
    );

    // Codex R1 P1: component restoration failures during save hydration must propagate (never swallowed)!
    let bad_entities = vec![HydratedEntity {
        prefab: "pigman".to_owned(),
        pos: Vec3::new(-6.0, 0.0, 0.0),
        save_id: Some(701),
        radius: None,
        flags: 0,
        data_lua: Some("{ health = { health = {} } }".to_owned()),
        scenario: None,
    }];
    let bad_map = WorldMap::try_new(24, 24, world_tiles::GRASS).unwrap();
    let bad_loaded = LoadedWorld::from_parts(
        ShardKind::Surface,
        bad_map,
        RoadManager::new(),
        TopologyGraph::default(),
        GroundCreep::new(24, 24),
        Vec3::ZERO,
        bad_entities,
    );
    let bad_cfg = SimConfig {
        population_mode: SimPopulationMode::RoiCrop {
            center: Vec3::ZERO,
            radius: 32.0,
        },
        seed: 9002,
        ..SimConfig::default()
    };
    let err = match Simulation::from_loaded_world(bad_cfg, bad_loaded, scripts, core_gameplay_anim_catalog()) {
        Ok(_) => panic!("SetPersistData failure must propagate out of Simulation::from_loaded_world"),
        Err(e) => e,
    };
    let err_msg = format!("{err:#}");
    assert!(
        err_msg.contains("SetPersistData failed for pigman"),
        "error must name entity and restoration stage, got: {err_msg}"
    );
}
