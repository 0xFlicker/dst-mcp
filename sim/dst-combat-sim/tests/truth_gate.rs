//! Comprehensive Adversarial Truth Gate (`docs/COMBAT_ONTOLOGY.md` §6 — ALL 8 Invariants)
//! + all 15 non-negotiable DST Build `768999` mechanics + `DSTCA001` arena bank + FFI tests.

use std::path::Path;
use std::sync::Arc;

use dst_combat_sim::arena::{
    ArenaBank, ArenaRecord, ArenaState, ObstacleRec, SpawnRec, ARCH_CAVES_LABYRINTH_BRIDGE,
    OBS_FLAG_DESTRUCTIBLE,
};
use dst_combat_sim::baseline::ScriptedBaseline;
use dst_combat_sim::config::*;
use dst_combat_sim::ffi::{
    combat_abi_dims, combat_baseline_act, combat_engine_fingerprint, combat_export_replay_json,
    combat_pool_create, combat_pool_destroy, combat_pool_reset, combat_pool_step,
    combat_scenario_shard_mask, combat_schema_hash, combat_shard_scenario_count,
    combat_shard_scenario_ids, AbiDims,
};
use dst_combat_sim::hazards::{GearItem, LootItem};
use dst_combat_sim::json;
use dst_combat_sim::latency::{PolicyAction, VerbAction};
use dst_combat_sim::mobs::{apply_share_target, Mob, MobState, MobTarget};
use dst_combat_sim::player::{ArmorKind, ArmorPiece, GroundLantern, WeaponKind};
use dst_combat_sim::replay::SimReplay;
use dst_combat_sim::rng::Rng;
use dst_combat_sim::scenarios::{SCENARIOS, SCENARIO_COUNT, SHARD_CAVES, SHARD_SURFACE};
use dst_combat_sim::{melee_void_ok, CombatEnv, Outcome, StepInfo};

fn test_bank() -> Arc<ArenaBank> {
    Arc::new(ArenaBank::fallback())
}

// ===========================================================================
// Truth Gate #1a — Full-Roster Reachability (`0..=38` via legal RL ops only!)
// ===========================================================================
#[test]
fn truth_gate_1a_full_roster_reachability_all_39_species() {
    let bank = test_bank();
    let mut killed_species = Vec::new();
    for sp_id in 0..39u32 {
        let mut cfg = SimConfig::default();
        cfg.scenario_id = Some(sp_id);
        cfg.arena_index = Some(0); // Open field for deterministic single-species reachability
        cfg.latency = LatencyConfig::fixed_ms(185.0);
        cfg.heal_allowed_override = Some(true);
        cfg.max_ticks = 180 * TICK_RATE_HZ;

        let mut won = false;
        for seed in 1..=6u64 {
            let mut env = CombatEnv::new(Arc::clone(&bank), cfg.clone(), seed * 97 + sp_id as u64);
            // Give Wilson enough supplies for high-HP singles (e.g. slurtle 1200 HP / beefalo 1000 HP)
            env.player.has_hambat = true;
            env.player.hambat_freshness = 0.95;
            env.player.hands = WeaponKind::Hambat;
            env.player.head_armor = Some(ArmorPiece::full(ArmorKind::FootballHat));
            env.player.body_armor = Some(ArmorPiece::full(ArmorKind::ArmorWood));
            env.player.spare_head = vec![
                ArmorPiece::full(ArmorKind::FootballHat),
                ArmorPiece::full(ArmorKind::FootballHat),
            ];
            env.player.trailmix_cnt = 4;
            if sp_id == SpeciesId::Mole as u32 {
                // Expose mole aboveground so melee reachability finishes rapidly
                env.mobs[0].enter_state(MobState::MolePeek, 88);
            }
            let mut bot = ScriptedBaseline::new();
            let mut obs = env.observe();
            let mut mask = env.action_mask();
            for _ in 0..1800 {
                let act = bot.act(&obs, &mask.move_ok, &mask.verb_ok);
                let res = env.step(act);
                obs = res.obs;
                mask = res.mask;
                assert_eq!(env.takeovers, 0);
                if res.done {
                    if env.kills > 0 || res.outcome == Outcome::Won {
                        won = true;
                    }
                    break;
                }
            }
            if won {
                break;
            }
        }
        assert!(
            won,
            "Truth Gate #1a FAILED: Could not kill species {sp_id} ({}) via legal RL ops under 185ms RTT!",
            SpeciesId::from_u8(sp_id as u8).name()
        );
        killed_species.push(sp_id);
    }
    assert_eq!(killed_species.len(), 39);
}

// ===========================================================================
// Truth Gate #1b — All 15 Non-Negotiable Build `768999` Mechanics & Kit
// ===========================================================================
#[test]
fn truth_gate_1b_bishop_reticle_and_18f_lingering_electric_blast() {
    let bank = test_bank();
    // Dry Wilson (`wetness = 0.0`): 40 * 1.5 = 60 raw -> 12 HP through 80% armor + 24f stun!
    let mut cfg = SimConfig::default();
    cfg.scenario_id = Some(SpeciesId::Bishop as u32);
    cfg.arena_index = Some(0);
    cfg.latency = LatencyConfig::zero();
    let mut env = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 1);
    env.player.x = 0.0;
    env.player.z = 0.0;
    env.player.wetness = 0.0;
    env.player.head_armor = Some(ArmorPiece::full(ArmorKind::FootballHat));
    env.player.body_armor = None;
    env.mobs[0].x = 6.0;
    env.mobs[0].z = 0.0;
    env.mobs[0].target = MobTarget::Player;
    env.mobs[0].atk_cd = 0.0;
    env.mobs[0].battlecry_cd = 99.0; // Isolate cast/blast timing without initial taunt delay

    // Step until bishop spawns reticle at F6
    let mut saw_reticle = false;
    let mut saw_blast = false;
    for _ in 0..40 {
        env.step_single_tick();
        if !env.hazards.bishop_reticles.is_empty() {
            saw_reticle = true;
        }
        if !env.hazards.bishop_blasts.is_empty() {
            saw_blast = true;
            break;
        }
    }
    assert!(saw_reticle, "Bishop MUST spawn client-visible bishop_targeting_fx at F6!");
    assert!(saw_blast, "Bishop MUST detonate bishop_charge2_fx at F31!");
    assert!(
        (150.0 - env.player.hp - 12.0).abs() < 0.1,
        "Dry bishop blast must deal 60 raw -> 12.0 HP armored, got {}",
        150.0 - env.player.hp
    );
    assert!(env.player.electrocute_ticks > 0, "Bishop blast must apply 0.8s (24f) electrocute stun!");

    // Verify 18f lingering hitbox + soaked 100 raw (`20 HP` armored)!
    let mut env_wet = CombatEnv::new(bank, cfg, 2);
    env_wet.player.x = 0.0;
    env_wet.player.z = 0.0;
    env_wet.player.wetness = 1.0; // Soaked -> 2.5x = 100 raw -> 20 HP armored!
    env_wet.player.head_armor = Some(ArmorPiece::full(ArmorKind::FootballHat));
    env_wet.player.body_armor = None;
    env_wet.hazards.spawn_bishop_blast(999, 5.0, 0.0);
    // Advance 10 ticks while Wilson is outside blast (blast still lingers for 18f!)
    for _ in 0..10 {
        env_wet.step_single_tick();
    }
    assert_eq!(env_wet.player.hp, 150.0);
    // Walk into lingering blast at frame 11 (< 18f!)
    env_wet.player.x = 4.0; // 1.0u from blast center (<= 2.5u!)
    env_wet.step_single_tick();
    assert!(
        (150.0 - env_wet.player.hp - 20.0).abs() < 0.1,
        "Soaked Wilson stepping into lingering 18f bishop blast must take 100 raw -> 20 HP armored, got {}",
        150.0 - env_wet.player.hp
    );
}

#[test]
fn truth_gate_1b_shadows_sanity_vs_fissure_and_ruinsnightmare_pincers() {
    let bank = test_bank();
    let mut cfg = SimConfig::default();
    cfg.arena_index = Some(0);
    cfg.latency = LatencyConfig::zero();

    // 1. Sanity shadows restore +15 (crawlinghorror) / +33 (terrorbeak) sanity; fissure shadows restore 0!
    for &(sp, exp_san) in &[
        (SpeciesId::CrawlingHorror, 15.0f32),
        (SpeciesId::Terrorbeak, 33.0),
        (SpeciesId::CrawlingNightmare, 0.0),
        (SpeciesId::Nightmarebeak, 0.0),
        (SpeciesId::RuinsNightmare, 0.0),
    ] {
        cfg.scenario_id = Some(sp as u32);
        let mut env = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 5);
        env.player.sanity = 10.0;
        env.player.insane = true;
        env.arena.needs_light = false;
        env.mobs[0].x = env.player.x + 1.5;
        env.mobs[0].z = env.player.z;
        env.mobs[0].hp = 10.0; // 1 hit kill
        env.mobs[0].target = MobTarget::Player;
        let _ = env.observe();
        env.player.start_swing(env.tick, env.mobs[0].id, env.mobs[0].x, env.mobs[0].z);
        for _ in 0..10 {
            env.step_single_tick();
        }
        assert!(env.mobs[0].is_dead_tag);
        assert!(
            (env.player.sanity - (10.0 + exp_san)).abs() < 0.5,
            "Species {} must grant +{exp_san} sanity on kill (got {:.2})",
            sp.name(),
            env.player.sanity - 10.0
        );
    }

    // 2. Ruinsnightmare: NO pincers when hit mid-attack (protected!), 75% double-horn pincers when hit idle!
    cfg.scenario_id = Some(SpeciesId::RuinsNightmare as u32);
    let mut env_prot = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 1);
    env_prot.mobs[0].x = env_prot.player.x + 2.0;
    env_prot.mobs[0].z = env_prot.player.z;
    env_prot.mobs[0].atk_cd = 0.0;
    env_prot.mobs[0].battlecry_cd = 99.0; // Enter Windup directly to test mid-attack protection
    env_prot.player.start_swing(env_prot.tick, env_prot.mobs[0].id, env_prot.mobs[0].x, env_prot.mobs[0].z);
    for _ in 0..10 {
        env_prot.step_single_tick();
    }
    assert_eq!(env_prot.hazards.horn_pincers.len(), 0, "Hit during active shadow attack must NOT trigger teleport/pincers!");

    let mut pincer_triggered = false;
    for seed in 1..=20u64 {
        let mut env = CombatEnv::new(Arc::clone(&bank), cfg.clone(), seed);
        env.mobs[0].x = env.player.x + 2.0;
        env.mobs[0].z = env.player.z;
        env.mobs[0].set_atk_cd(2.0); // On cooldown -> stays Idle/Walk when F8 swing lands!
        env.mobs[0].battlecry_cd = 99.0;
        env.mobs[0].state = MobState::Idle;
        env.player.start_swing(env.tick, env.mobs[0].id, env.mobs[0].x, env.mobs[0].z);
        for _ in 0..10 {
            env.step_single_tick();
        }
        // P1-1 (`SGruinsnightmare.lua:301-325`): 14f visible `HornPincerDisappear` FIRST, then F14 spawns pincers & hides!
        if env.mobs[0].state == MobState::HornPincerDisappear {
            assert!(!env.mobs[0].is_invisible_tag, "During 14f disappear, Ruinsnightmare stays visible!");
            assert!(!env.mobs[0].is_noattack_tag && env.mobs[0].is_busy_tag, "rev5 §6: HornPincerDisappear carries {{busy,hit}}, NOT noattack!");
            assert_eq!(env.hazards.horn_pincers.len(), 0, "Pincers must NOT spawn before F14 disappear animover!");
            // Move Wilson during F0..F13 -> pincers MUST anchor at Wilson's F14 position!
            env.player.x += 2.5;
            let f14_px = env.player.x;
            for _ in 0..15 {
                env.step_single_tick();
            }
            assert_eq!(env.mobs[0].state, MobState::HornPincerHidden);
            assert!(env.mobs[0].is_invisible_tag && env.mobs[0].is_noattack_tag, "Ruinsnightmare must be invisible & noattack during horn pincers!");
            assert_eq!(env.hazards.horn_pincers.len(), 2, "2 horn pincers MUST spawn at F14!");
            let mid_x = 0.5 * (env.hazards.horn_pincers[0].x + env.hazards.horn_pincers[1].x);
            assert!(
                (mid_x - f14_px).abs() < 1.5,
                "Pincers must anchor on Wilson's F14 position ({f14_px:.2}), got midpoint {mid_x:.2}"
            );
            pincer_triggered = true;
            break;
        }
    }
    assert!(pincer_triggered, "Ruinsnightmare MUST trigger 75% double-horn pincers on idle hit!");
}

#[test]
fn truth_gate_1b_elemental_hounds_fire_and_double_ice_freeze() {
    let bank = test_bank();
    let mut cfg = SimConfig::default();
    cfg.scenario_id = Some(51); // hound_pack_elemental
    cfg.arena_index = Some(0);
    cfg.latency = LatencyConfig::zero();
    let mut env = CombatEnv::new(bank, cfg, 7);
    env.player.x = 0.0;
    env.player.z = 0.0;
    env.player.hands = WeaponKind::Hambat;
    env.player.has_hambat = true;
    env.player.hambat_freshness = 1.0;

    // Kill firehound -> spawns 3x houndfire!
    let fh_idx = env.mobs.iter().position(|m| m.species == SpeciesId::Firehound).unwrap();
    env.mobs[fh_idx].x = 1.5;
    env.mobs[fh_idx].z = 0.0;
    env.mobs[fh_idx].hp = 10.0;
    let fh_id = env.mobs[fh_idx].id;
    env.player.start_swing(env.tick, fh_id, 1.5, 0.0);
    for _ in 0..10 {
        env.step_single_tick();
    }
    assert_eq!(env.hazards.fires.len(), 3, "Firehound death MUST spawn 3x houndfire!");
    // Step clear of firehound's 3 fires (`propagator.lua:205` heat within 6u melts coldness!)
    env.player.x = 12.0;
    env.player.z = 0.0;

    // Kill 2 icehounds within 4.0u inside 3s -> Wilson MUST freeze solid!
    let ih_ids: Vec<u32> = env
        .mobs
        .iter()
        .filter(|m| m.species == SpeciesId::Icehound)
        .map(|m| m.id)
        .collect();
    assert_eq!(ih_ids.len(), 2);
    for (k, &ih_id) in ih_ids.iter().enumerate() {
        let idx = env.mobs.iter().position(|m| m.id == ih_id).unwrap();
        env.mobs[idx].x = env.player.x + 1.5;
        env.mobs[idx].z = env.player.z;
        env.mobs[idx].hp = 10.0;
        env.player.swing_cd = 0.0;
        env.player.attack_ready_tick = 0;
        env.player.flinch_ticks = 0;
        env.player.start_swing(env.tick, ih_id, env.mobs[idx].x, env.mobs[idx].z);
        for _ in 0..10 {
            env.step_single_tick();
        }
        if k == 0 {
            assert_eq!(env.player.frozen_ticks, 0, "1 icehound death adds +2 coldness (not yet frozen)");
            assert!(env.player.chill_rem > 0.0, "Client-visible chill timer must trigger!");
        }
    }
    assert!(env.player.frozen_ticks > 0, "2 icehound deaths within 4.0u inside 3s MUST freeze Wilson solid!");
}

#[test]
fn truth_gate_1b_slurtle_95_dr_burn_blast_and_panflute_immunity_matrix() {
    let bank = test_bank();
    let mut cfg = SimConfig::default();
    cfg.arena_index = Some(0);
    cfg.latency = LatencyConfig::zero();

    // 1. Both slurtle & snurtle use hardcoded 95% DR in ShellHide AND explode for 300 dmg when ignited!
    for &sp in &[SpeciesId::Slurtle, SpeciesId::Snurtle] {
        cfg.scenario_id = Some(sp as u32);
        let mut env = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 10);
        env.mobs[0].x = env.player.x + 1.5;
        env.mobs[0].z = env.player.z;
        env.mobs[0].enter_state(MobState::ShellHide, 9999);
        env.mobs[0].shell_timer = 2.0;
        let hp_before = env.mobs[0].hp;
        env.player.hands = WeaponKind::Spear; // 34.0 raw -> 5% = 1.7 dmg in shell!
        env.player.spear_uses = 100.0;
        env.player.start_swing(env.tick, env.mobs[0].id, env.mobs[0].x, env.mobs[0].z);
        for _ in 0..10 {
            env.step_single_tick();
        }
        assert!(
            ((hp_before - env.mobs[0].hp) - 34.0 * 0.05).abs() < 0.1,
            "{} must have hardcoded 95% shell DR!",
            sp.name()
        );
        // Ignite with torch -> explodes after 8.0s for 300 raw dmg (`60 HP` armored)!
        env.player.hands = WeaponKind::Torch;
        env.player.torch_fuels = vec![75.0];
        env.player.head_armor = Some(ArmorPiece::full(ArmorKind::FootballHat));
        env.player.body_armor = None;
        env.player.hp = 150.0;
        env.player.swing_cd = 0.0;
        env.player.attack_ready_tick = 0;
        env.player.start_swing(env.tick, env.mobs[0].id, env.mobs[0].x, env.mobs[0].z);
        for _ in 0..260 {
            env.step_single_tick();
        }
        assert!(env.mobs[0].is_dead_tag, "{} must explode after 8s fuse!", sp.name());
        assert!(
            env.player.hp <= 95.0,
            "300-dmg {} explosion must hit nearby Wilson (hp={:.1})",
            sp.name(),
            env.player.hp
        );
    }

    // 2. Frankenpig is Pan Flute IMMUNE -> `verb_mask[PLAY_PANFLUTE] == false`!
    cfg.scenario_id = Some(45); // s2_frankenpig_panflute_trap (carries 5 Pan Flute uses!)
    let mut env_fp = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 1);
    env_fp.mobs[0].x = env_fp.player.x + 5.0;
    env_fp.mobs[0].z = env_fp.player.z;
    let _ = env_fp.observe();
    let mask_fp = env_fp.action_mask();
    assert!(
        !mask_fp.verb_ok[VerbAction::PlayPanflute as usize],
        "PLAY_PANFLUTE MUST be masked FALSE when only Pan-Flute-immune frankenpig is in range!"
    );

    // 3. Nightmare monkeys & werepigs ARE Pan Flute susceptible -> 20s deep sleep at F30!
    cfg.scenario_id = Some(53); // monkey_pack_panflute
    let mut env_mk = CombatEnv::new(Arc::clone(&bank), cfg, 1);
    for m in &mut env_mk.mobs {
        m.x = env_mk.player.x + 8.0;
        m.z = env_mk.player.z;
    }
    let _ = env_mk.observe();
    assert!(env_mk.action_mask().verb_ok[VerbAction::PlayPanflute as usize]);
    env_mk.step(PolicyAction::new(0, VerbAction::PlayPanflute));
    for _ in 0..12 {
        env_mk.step(PolicyAction::HOLD);
    }
    assert!(
        env_mk.mobs.iter().all(|m| m.is_sleeping_tag),
        "Pan Flute MUST sleep nightmare monkeys within 15u at F30!"
    );

    // 4. Group aggro early wake-up (`SIM_SEMANTICS_REV = 4`, `sleeper.lua:7-11, 310-321`):
    //    Hitting one Pan-Fluted nightmare monkey triggers `ShareTarget(30u)` on sleeping packmates ->
    //    sets `target = Player` -> cancels 20s Pan Flute delay -> caps `sleep_rem_secs` to `3.5..4.5 s`!
    env_mk.mobs[0].x = env_mk.player.x + 1.5;
    env_mk.mobs[0].z = env_mk.player.z;
    for m in &env_mk.mobs {
        assert!(m.sleep_rem_secs > 15.0, "Freshly Pan-Fluted monkey should start with ~20s sleep");
    }
    let _ = env_mk.mobs[0].take_hit(
        50.0, true, false, false, env_mk.player.x, env_mk.player.z, 1.0,
        &env_mk.arena, &mut env_mk.hazards, &mut env_mk.rng,
    );
    apply_share_target(&mut env_mk.mobs, 0, 30.0, 16, &mut env_mk.rng);
    for m in &env_mk.mobs[1..] {
        assert!(m.is_sleeping_tag, "Packmate stays briefly asleep until next wake test tick");
        assert!(m.targeting_player(), "ShareTarget MUST set target=Player on sleeping packmate!");
        assert!(
            m.sleep_rem_secs >= 3.4 && m.sleep_rem_secs <= 4.55,
            "ShareTarget MUST cancel 20s Pan Flute delay to 3.5..4.5s wake delay, got {:.2}s",
            m.sleep_rem_secs
        );
    }
    // Step 5.5s (165 ticks): ALL sleeping packmates MUST wake up early (< 20s) and stay aggroed!
    for _ in 0..165 {
        env_mk.step_single_tick();
    }
    for m in &env_mk.mobs[1..] {
        assert!(!m.is_sleeping_tag, "Sleeping packmate MUST wake within 3.5..4.5s + SleepPst after ShareTarget!");
        assert!(m.targeting_player(), "Early-woken packmate MUST immediately chase Wilson!");
    }

    // 5. CX-04 (`hound.lua:168-172,586`): Sleeping hounds wake IMMEDIATELY (`SleepPst`, `27f`) on `ShareTarget`!
    let mut cfg_hd = SimConfig::default();
    cfg_hd.scenario_id = Some(51); // hound_pack_elemental
    cfg_hd.arena_index = Some(0);
    cfg_hd.latency = LatencyConfig::zero();
    let mut env_hd = CombatEnv::new(Arc::clone(&bank), cfg_hd, 11);
    for m in &mut env_hd.mobs {
        m.x = env_hd.player.x + 6.0;
        m.z = env_hd.player.z;
        assert!(m.apply_panflute(&mut env_hd.hazards));
    }
    apply_share_target(&mut env_hd.mobs, 0, 30.0, 5, &mut env_hd.rng);
    for m in &env_hd.mobs[1..] {
        assert!(m.targeting_player());
        assert_eq!(
            m.state,
            MobState::SleepPst,
            "CX-04: Sleeping hounds MUST wake IMMEDIATELY into SleepPst (27f) on newcombattarget!"
        );
        assert_eq!(m.state_dur_ticks, 27);
        assert_eq!(m.sleep_rem_secs, 0.0);
    }

    // 6. `PLAY_PANFLUTE` during non-busy `"attack"` (`SGwilson.lua:9288`): legal in mask, cancels swing cleanly!
    let mut cfg_pf = SimConfig::default();
    cfg_pf.scenario_id = Some(53);
    cfg_pf.arena_index = Some(0);
    cfg_pf.latency = LatencyConfig::zero();
    let mut env_pf = CombatEnv::new(Arc::clone(&bank), cfg_pf, 12);
    env_pf.mobs[0].x = env_pf.player.x + 2.0;
    env_pf.mobs[0].z = env_pf.player.z;
    let hp_before_cancel = env_pf.mobs[0].hp;
    env_pf.player.start_swing(env_pf.tick, env_pf.mobs[0].id, env_pf.mobs[0].x, env_pf.mobs[0].z);
    env_pf.step_single_tick(); // F1 of swing (pre-F8!)
    assert!(env_pf.player.swing_active && !env_pf.player.is_busy());
    let _ = env_pf.observe();
    assert!(
        env_pf.action_mask().verb_ok[VerbAction::PlayPanflute as usize],
        "PLAY_PANFLUTE MUST be legal during non-busy melee attack (`SGwilson.lua:9288`)!"
    );
    env_pf.step(PolicyAction::new(0, VerbAction::PlayPanflute));
    assert!(!env_pf.player.swing_active, "PLAY_PANFLUTE MUST cleanly cancel active melee swing!");
    assert!(env_pf.player.panflute_ticks > 0, "PLAY_PANFLUTE MUST enter 52t channel immediately!");
    assert_eq!(env_pf.mobs[0].hp, hp_before_cancel, "Pre-F8 Pan Flute cancel deals 0 melee damage!");

    // 7. Pan Flute cancels active Bishop reticle & respects `has_nosleep_tag()` (invisible mobs)!
    let mut cfg_bi = SimConfig::default();
    cfg_bi.scenario_id = Some(SpeciesId::Bishop as u32);
    cfg_bi.arena_index = Some(0);
    cfg_bi.latency = LatencyConfig::zero();
    let mut env_bi = CombatEnv::new(bank, cfg_bi, 13);
    env_bi.mobs[0].x = env_bi.player.x + 6.0;
    env_bi.mobs[0].z = env_bi.player.z;
    env_bi.mobs[0].battlecry_cd = 99.0;
    env_bi.mobs[0].atk_cd = 0.0;
    for _ in 0..10 {
        env_bi.step_single_tick();
    }
    assert!(!env_bi.hazards.bishop_reticles.is_empty(), "Bishop reticle active mid-cast");
    assert!(env_bi.mobs[0].apply_panflute(&mut env_bi.hazards));
    assert!(
        env_bi.hazards.bishop_reticles.iter().all(|r| !r.alive),
        "Sleeping a casting Bishop MUST cancel its active reticle!"
    );
    env_bi.mobs[0].is_invisible_tag = true;
    assert!(env_bi.mobs[0].has_nosleep_tag());
    assert!(!env_bi.mobs[0].apply_panflute(&mut env_bi.hazards));
}

#[test]
fn truth_gate_1b_slurper_head_attach_0t_detach_and_frog_steal() {
    let bank = test_bank();
    let mut cfg = SimConfig::default();
    cfg.scenario_id = Some(SpeciesId::Slurper as u32);
    cfg.arena_index = Some(0);
    cfg.latency = LatencyConfig::zero();
    let mut env = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 3);
    env.arena.needs_light = false; // Lit room so helmet stays visible after detaching slurper!
    env.mobs[0].x = env.player.x + 12.0; // Keep ambient slurper clear while testing detach+pickup
    env.player.head_armor = Some(ArmorPiece { kind: ArmorKind::FootballHat, durability: 250.0 });
    let sid = env.mobs[0].id;
    env.player.attach_slurper(sid, 180.0, env.tick + 45, &mut env.hazards);
    assert!(env.player.slurper_on_head);
    assert_eq!(env.player.head_durability(), 0.0, "Helmet must be knocked off!");
    assert_eq!(env.hazards.loot.len(), 1, "Helmet must appear in ground loot!");
    let _ = env.observe();
    let m = env.action_mask();
    assert!(m.verb_ok[VerbAction::DetachHead as usize]);
    assert!(m.verb_ok[VerbAction::PickupLoot0 as usize]);
    // `DETACH_HEAD` ejects slurper in `0` ticks (`instant = true`)!
    env.step(PolicyAction::new(0, VerbAction::DetachHead));
    assert!(!env.player.slurper_on_head, "DETACH_HEAD must detach slurper immediately (0t)!");
    assert!(!env.player.is_busy(), "DETACH_HEAD must NOT make Wilson busy!");
    // `PICKUP_LOOT_0` recovers helmet in `6t`!
    env.step(PolicyAction::new(0, VerbAction::PickupLoot0));
    env.step(PolicyAction::HOLD);
    env.step(PolicyAction::HOLD);
    assert!(env.player.head_durability() > 200.0, "PICKUP_LOOT_0 must restore dropped helmet!");

    // Frog steal + recovery
    cfg.scenario_id = Some(SpeciesId::Frog as u32);
    let mut env_fr = CombatEnv::new(bank, cfg, 4);
    env_fr.player.trailmix_cnt = 2;
    assert!(env_fr.player.steal_one_item(env_fr.player.x + 1.0, env_fr.player.z, &mut env_fr.hazards));
    assert_eq!(env_fr.player.trailmix_cnt, 1);
    assert_eq!(env_fr.hazards.loot.len(), 1);
}

#[test]
fn truth_gate_1b_rook_collateral_obstacle_shatter_and_runcancels() {
    let bank = test_bank();
    let mut cfg = SimConfig::default();
    cfg.scenario_id = Some(SpeciesId::Rook as u32);
    cfg.arena_index = Some(1); // Surface Road with destructible trees!
    cfg.latency = LatencyConfig::zero();
    let mut env = CombatEnv::new(bank, cfg, 9);

    // 1. Place a spider directly in front of charging rook -> takes `90 dmg` collateral!
    // Place a knight next to it -> wild chess ally immune!
    let mut sp = Mob::spawn(9001, SpeciesId::Spider, 4.0, 0.0, false, false, &mut env.rng);
    sp.hp = 100.0;
    let mut kn = Mob::spawn(9002, SpeciesId::Knight, 4.0, 0.5, false, false, &mut env.rng);
    kn.hp = 900.0;
    env.mobs.push(sp);
    env.mobs.push(kn);

    // Put rook right behind a destructible tree at (-10, -10) and charge straight through a spider & tree!
    env.player.x = 20.0;
    env.player.z = 20.0;
    env.mobs[0].x = 0.0;
    env.mobs[0].z = 0.0;
    env.mobs[0].rot_rad = 0.0;
    env.mobs[0].enter_state(MobState::RookCharge, 40);
    for _ in 0..15 {
        env.step_single_tick();
    }
    assert_eq!(env.mobs[1].hp, 10.0, "Rook charge MUST deal 90 dmg collateral to non-chess spider (100->10)!");
    assert_eq!(env.mobs[2].hp, 900.0, "Wild chess allies must be immune to Rook charge!");

    // 2. Rook shatters destructible tree at (-10, -10)
    let tree = env.arena.obstacles()[0];
    assert_ne!(tree.flags & OBS_FLAG_DESTRUCTIBLE, 0);
    env.mobs[0].x = tree.x - 2.0;
    env.mobs[0].z = tree.z;
    env.mobs[0].rot_rad = 0.0;
    env.mobs[0].enter_state(MobState::RookCharge, 20);
    for _ in 0..10 {
        env.step_single_tick();
    }
    assert!(env.arena.is_obstacle_destroyed(0), "Rook charge MUST shatter destructible obstacles!");
    assert!(env.arena.obstacles_shattered >= 1);

    // 3. Rook `MAX_RUN_CANCELS = 3` + `hit` is 11f (busy off F7)
    env.mobs[0].runcancels = 0;
    for c in 1..=3u8 {
        env.mobs[0].enter_state(MobState::RookPawLoop, 30);
        let (rx, rz) = (env.mobs[0].x, env.mobs[0].z);
        let (_, _, _) = env.mobs[0].take_hit(
            20.0, true, false, false, rx + 1.0, rz, 1.0,
            &env.arena, &mut env.hazards, &mut env.rng,
        );
        assert_eq!(env.mobs[0].state, MobState::Hit, "Rook cancel #{c} must enter Hit");
        assert_eq!(env.mobs[0].state_dur_ticks, 11, "Rook hit must be exact 11f!");
        assert_eq!(env.mobs[0].runcancels, c);
    }
    // 4th paw_loop hit is NOT cancelable (`runcancels == 3`)!
    env.mobs[0].enter_state(MobState::RookPawLoop, 30);
    let (rx, rz) = (env.mobs[0].x, env.mobs[0].z);
    let _ = env.mobs[0].take_hit(
        20.0, true, false, false, rx + 1.0, rz, 1.0,
        &env.arena, &mut env.hazards, &mut env.rng,
    );
    assert_eq!(env.mobs[0].state, MobState::RookPawLoop, "Rook MUST have super-armor once runcancels == 3!");
}

#[test]
fn truth_gate_1b_beefalo_herd_split_bunnyman_meat_worm_and_kit_rules() {
    let bank = test_bank();
    let mut cfg = SimConfig::default();
    cfg.arena_index = Some(0);
    cfg.latency = LatencyConfig::zero();

    // 1. Beefalo pair: hit triggers 30u ShareTarget; 6.0s chase timer drops pursuit without hits; missed swing resets chase timer!
    cfg.scenario_id = Some(43);
    let mut env = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 1);
    env.player.x = 0.0;
    env.player.z = 0.0;
    env.mobs[0].x = 2.0;
    env.mobs[0].z = 0.0;
    env.mobs[1].x = 6.0;
    env.mobs[1].z = 0.0;
    env.player.start_swing(env.tick, env.mobs[0].id, 2.0, 0.0);
    for _ in 0..10 {
        env.step_single_tick();
    }
    assert!(env.mobs[0].targeting_player() && env.mobs[1].targeting_player(), "Hitting 1 beefalo must ShareTarget within 30u!");
    // Move Wilson far away without hitting: both drop after 6.0s (180 ticks)
    env.player.x = -24.0;
    env.mobs[1].x = 24.0;
    for _ in 0..185 {
        env.step_single_tick();
    }
    assert!(!env.mobs[1].targeting_player(), "Pursuing beefalo must drop target after 6.0s chase timeout!");

    // 2. Multi-armor exact 50/50 wear split & max=80% HP absorption!
    env.player.hp = 150.0;
    env.player.head_armor = Some(ArmorPiece::full(ArmorKind::FootballHat));
    env.player.body_armor = Some(ArmorPiece::full(ArmorKind::ArmorWood));
    let lost = env.player.apply_damage(100.0, false, false);
    assert!((lost - 20.0).abs() < 1e-3, "Armorwood+Footballhat MUST absorb max=80% (20 HP lost, not 4 HP!)");
    assert!((ARMOR_DURABILITY - env.player.head_durability() - 40.0).abs() < 1e-3, "Head armor takes 50% of absorbed (40.0)!");
    assert!((ARMOR_DURABILITY - env.player.body_durability() - 40.0).abs() < 1e-3, "Body armor takes 50% of absorbed (40.0)!");

    // 3. `blue_cap_cooked` strictly excluded from `quick_heal_cnt` & `EAT_HEAL_QUICK`!
    env.player.hp = 80.0;
    env.player.trailmix_cnt = 0;
    env.player.muffin_cnt = 0;
    env.player.blue_cap_cnt = 0;
    env.player.wings_cnt = 0;
    env.player.blue_cap_cooked_cnt = 5;
    env.goal.heal_allowed = true;
    env.player.flinch_ticks = 0;
    let _ = env.observe();
    assert_eq!(env.player.quick_heal_cnt(), 0);
    assert!(!env.action_mask().verb_ok[VerbAction::EatHealQuick as usize]);

    // 4. Web (`0.6x = 3.6 u/s`) overrides road (`1.3x = 7.8 u/s`)!
    cfg.scenario_id = Some(0);
    cfg.arena_index = Some(2); // Surface Spider Nest (overlapping road + spiderweb!)
    let mut env_w = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 1);
    env_w.player.x = -12.0; // On road (`z=0`, `iz=32`), outside web (`x=4, r=6`)
    env_w.player.z = 0.0;
    env_w.player.on_road = env_w.arena.is_on_road(env_w.player.x, env_w.player.z);
    env_w.player.on_web = env_w.arena.is_on_web(env_w.player.x, env_w.player.z);
    assert!(env_w.player.on_road && !env_w.player.on_web);
    assert!((env_w.player.move_speed() - 7.8).abs() < 1e-3, "Road speed must be 7.8 u/s!");
    env_w.player.x = 4.0; // On BOTH road and spiderweb!
    env_w.player.on_road = env_w.arena.is_on_road(env_w.player.x, env_w.player.z);
    env_w.player.on_web = env_w.arena.is_on_web(env_w.player.x, env_w.player.z);
    assert!(env_w.player.on_road && env_w.player.on_web);
    assert!((env_w.player.move_speed() - 3.6).abs() < 1e-3, "Spiderweb 0.6x (3.6 u/s) MUST override road 1.3x!");

    // 5. Bunnyman 8u Pierogi meat aggro & non-cancellable `hit` `10f {busy}`!
    cfg.scenario_id = Some(52); // bunnyman_pack_meat (carrying Pierogi!)
    cfg.arena_index = Some(5);
    let mut env_b = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 2);
    assert!(env_b.player.carrying_meat(), "Pierogi MUST set carrying_meat = true!");
    env_b.mobs[0].x = env_b.player.x + 6.0;
    env_b.mobs[0].z = env_b.player.z;
    env_b.mobs[0].retarget_ticks = 1;
    env_b.step_single_tick();
    assert!(env_b.mobs[0].targeting_player(), "Bunnyman MUST aggro within 8u on Pierogi!");
    env_b.mobs[0].enter_state(MobState::Hit, 10);
    env_b.mobs[0].atk_cd = 0.0;
    env_b.mobs[0].x = env_b.player.x + 1.5;
    env_b.step_single_tick();
    assert_eq!(env_b.mobs[0].state, MobState::Hit, "Bunnyman `hit` `{{busy}}` must NOT be cancelled by doattack!");

    // 6. Worm underground `"invisible"` -> untargetable (`"dirt_move"` when chasing); emerged `attack` `{attack, nohit}` unflinchable!
    cfg.scenario_id = Some(SpeciesId::Worm as u32);
    cfg.arena_index = Some(0);
    let mut env_wm = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 3);
    assert!(env_wm.mobs[0].is_invisible_tag);
    assert!(!env_wm.mobs[0].can_be_targeted(&env_wm.player));
    let _ = env_wm.observe();
    assert!(!env_wm.action_mask().verb_ok[UTILITY_VERBS], "Burrowed worm must NOT be attackable!");
    env_wm.mobs[0].state = MobState::BurrowMove;
    assert_eq!(env_wm.mobs[0].raw_anim_name(), "dirt_move");
    env_wm.mobs[0].enter_state(MobState::Attack, 64);
    assert!(!env_wm.mobs[0].is_busy_tag, "Worm `attack` has NO busy tag (`{{attack, nohit}}`)!");
    assert!(env_wm.mobs[0].is_attack_tag);
    let _ = env_wm.mobs[0].take_hit(
        50.0, true, false, false, env_wm.player.x, env_wm.player.z, 1.0,
        &env_wm.arena, &mut env_wm.hazards, &mut env_wm.rng,
    );
    assert_eq!(env_wm.mobs[0].state, MobState::Attack, "Worm `attack` (`nohit`) must be unflinchable!");

    // 6b. Tallbird exact F14 drop of `attack` & `busy` tags (`10f` Windup + local `F4` Attack = total F14)!
    cfg.scenario_id = Some(SpeciesId::Tallbird as u32);
    cfg.arena_index = Some(0);
    let mut env_tb = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 4);
    env_tb.player.x = 0.0;
    env_tb.player.z = 0.0;
    env_tb.mobs[0].x = 2.0;
    env_tb.mobs[0].z = 0.0;
    env_tb.mobs[0].atk_cd = 0.0;
    env_tb.mobs[0].enter_state(MobState::Windup, 10);
    for _ in 0..10 {
        env_tb.step_single_tick();
    }
    assert_eq!(env_tb.mobs[0].state, MobState::Attack, "Tallbird enters Attack after 10f Windup");
    assert!(env_tb.mobs[0].is_attack_tag && env_tb.mobs[0].is_busy_tag, "Tallbird keeps attack/busy at total F10");
    // Advance 3 ticks (total F13): still tagged!
    for _ in 0..3 {
        env_tb.step_single_tick();
    }
    assert!(env_tb.mobs[0].is_attack_tag && env_tb.mobs[0].is_busy_tag, "Tallbird keeps attack/busy at total F13");
    // Advance 1 tick (total F14 = local F4): MUST drop BOTH attack and busy tags!
    env_tb.step_single_tick();
    assert!(
        !env_tb.mobs[0].is_attack_tag && !env_tb.mobs[0].is_busy_tag,
        "Tallbird MUST drop attack & busy tags at total F14 (local F4), got atk={} busy={}",
        env_tb.mobs[0].is_attack_tag,
        env_tb.mobs[0].is_busy_tag
    );

    // 7. Glowberry `< 1.95u` pinhole blinds `CanEntitySeeTarget` while keeping `IsInLight() == true`!
    env_wm.arena.needs_light = true;
    env_wm.arena.extra_lights.clear();
    env_wm.player.hands = WeaponKind::Hambat;
    env_wm.player.has_lantern_carried = false;
    env_wm.player.glow_rem = 30.0; // r = 1.5u < 1.95u!
    env_wm.player.update_lighting(&env_wm.arena, &env_wm.hazards, &[]);
    assert!(env_wm.player.in_light, "Glowberry must keep IsInLight() == true for full 60s!");
    assert!(
        !env_wm.player.can_see_point(&env_wm.arena, &env_wm.hazards, &[], env_wm.player.x + 2.5, env_wm.player.z),
        "Fading glowberry pinhole (<1.95u) MUST blind CanEntitySeeTarget beyond pinhole radius!"
    );

    // 8. `EVADE_AND_ESCAPE` clean disengage via baseline!
    cfg.scenario_id = Some(59);
    cfg.arena_index = Some(3);
    cfg.latency = LatencyConfig::fixed_ms(185.0);
    let mut escaped_any = false;
    for seed in 1..=5u64 {
        let mut env_esc = CombatEnv::new(Arc::clone(&bank), cfg.clone(), seed);
        let mut bot = ScriptedBaseline::new();
        let mut obs = env_esc.observe();
        let mut mask = env_esc.action_mask();
        for k in 0..16 {
            assert!(!mask.verb_ok[UTILITY_VERBS + k]);
        }
        for _ in 0..500 {
            let act = bot.act(&obs, &mask.move_ok, &mask.verb_ok);
            let res = env_esc.step(act);
            obs = res.obs;
            mask = res.mask;
            if res.done {
                if res.outcome == Outcome::Escaped {
                    escaped_any = true;
                }
                break;
            }
        }
        if escaped_any {
            break;
        }
    }
    assert!(escaped_any, "Baseline must achieve Outcome::Escaped cleanly!");
}

#[test]
fn truth_gate_1b_battlecry_taunt_worm_knight_tallbird_parity() {
    let bank = test_bank();
    let mut cfg = SimConfig::default();
    cfg.arena_index = Some(0);
    cfg.latency = LatencyConfig::zero();

    // 1. Depth Worm (`worm`):
    //    (a) Initial aggro pops out into `taunt` (`62f` = `2.07s`, visible & targetable, NOT invisible!)
    //    (b) Hitting during `F0..19` flinches into `hit` (`43f` = `1.43s`) -> submerges back to `BurrowIdle`!
    //    (c) Hitting during `F20..61` deals damage without flinching (`nohit`) -> submerges at F62!
    //    (d) Post-bite `BattleCry`: ~4t after F25 `DoAttack` (`F29`) when `battlecry_cd <= 0`, pops straight into `taunt` (`62f`)!
    cfg.scenario_id = Some(SpeciesId::Worm as u32);
    let mut ew = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 1);
    ew.arena.needs_light = false;
    ew.player.x = 0.0;
    ew.player.z = 0.0;
    ew.mobs[0].x = 8.0;
    ew.mobs[0].z = 0.0;
    ew.mobs[0].target = MobTarget::Player;
    assert!(ew.mobs[0].is_invisible_tag, "Worm starts underground invisible");
    ew.step_single_tick();
    assert_eq!(ew.mobs[0].state, MobState::Taunt, "Worm initial ChaseAndAttack MUST pop up into Taunt (62f)!");
    assert_eq!(ew.mobs[0].state_dur_ticks, 62);
    assert!(!ew.mobs[0].is_invisible_tag && ew.mobs[0].can_be_targeted(&ew.player), "Taunting worm MUST be targetable!");
    assert!(!ew.mobs[0].is_busy_tag, "Worm taunt `{{taunting}}` has NO busy tag!");
    assert!(ew.mobs[0].battlecry_cd >= BATTLECRY_MIN_SECS && ew.mobs[0].battlecry_cd <= BATTLECRY_MAX_SECS);
    // Hit during F0..19 -> MUST flinch into `Hit` (`43f`)!
    let _ = ew.mobs[0].take_hit(
        50.0, true, false, false, 0.0, 0.0, 1.0, &ew.arena, &mut ew.hazards, &mut ew.rng,
    );
    assert_eq!(ew.mobs[0].state, MobState::Hit, "Hitting worm during taunt F0..19 MUST flinch into 43f Hit!");
    assert_eq!(ew.mobs[0].state_dur_ticks, 43);
    assert!(!ew.mobs[0].is_invisible_tag, "Worm Hit (43f) stays emerged & targetable!");
    for _ in 0..43 {
        ew.step_single_tick();
    }
    assert_eq!(ew.mobs[0].state, MobState::BurrowIdle, "Worm MUST submerge back to BurrowIdle after 43f Hit!");
    assert!(ew.mobs[0].is_invisible_tag);

    // CX-07 (`combat.lua:829-843`): Verify Worm NEVER fires an automatic F29 post-bite taunt
    // (holds `"attack"` tag all 64f -> `TryAttack()` returns `true` before checking cooldown!),
    // and verify Worm initial Taunt F20..61 super-armor (`nohit`)!
    let mut ew2 = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 2);
    ew2.arena.needs_light = false;
    ew2.player.x = 0.0;
    ew2.player.z = 0.0;
    ew2.mobs[0].x = 2.0;
    ew2.mobs[0].z = 0.0;
    ew2.mobs[0].target = MobTarget::Player;
    ew2.mobs[0].chase_active = true;
    ew2.mobs[0].chase_timer_armed = true;
    ew2.mobs[0].battlecry_cd = 0.0;
    ew2.mobs[0].enter_state(MobState::Attack, 64);
    ew2.mobs[0].set_atk_cd(4.0);
    // Advance 35 ticks (past F25 bite AND past old F29!): Worm MUST remain in `Attack`, NOT Taunt!
    for _ in 0..35 {
        ew2.step_single_tick();
    }
    assert_eq!(ew2.mobs[0].state, MobState::Attack, "CX-07: Worm MUST NOT pop into F29 post-bite taunt while holding `attack` tag!");
    // Advance remaining 29 ticks -> submerges cleanly to BurrowIdle at F64!
    for _ in 0..29 {
        ew2.step_single_tick();
    }
    assert_eq!(ew2.mobs[0].state, MobState::BurrowIdle, "Worm MUST submerge back to BurrowIdle after full 64f Attack!");

    // Verify F20..61 taunt super-armor (`nohit`) on initial Taunt!
    let mut ew3 = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 22);
    ew3.arena.needs_light = false;
    ew3.player.x = 0.0;
    ew3.player.z = 0.0;
    ew3.mobs[0].x = 8.0;
    ew3.mobs[0].z = 0.0;
    ew3.mobs[0].target = MobTarget::Player;
    ew3.step_single_tick();
    assert_eq!(ew3.mobs[0].state, MobState::Taunt);
    for _ in 0..21 {
        ew3.step_single_tick();
    }
    let hp_before = ew3.mobs[0].hp;
    let _ = ew3.mobs[0].take_hit(
        50.0, true, false, false, 0.0, 0.0, 1.0, &ew3.arena, &mut ew3.hazards, &mut ew3.rng,
    );
    assert_eq!(ew3.mobs[0].state, MobState::Taunt, "Worm taunt F20..61 MUST carry `nohit` super-armor!");
    assert!(ew3.mobs[0].hp < hp_before);

    // 2. Knight / KnightNightmare: 54f Taunt is super-armor F0..29, `caninterrupt` F30 (`CX-13`), busy off F48!
    cfg.scenario_id = Some(SpeciesId::KnightNightmare as u32);
    let mut ek = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 3);
    ek.arena.needs_light = false;
    ek.player.x = 0.0;
    ek.player.z = 0.0;
    ek.mobs[0].x = 7.0;
    ek.mobs[0].z = 0.0;
    ek.mobs[0].target = MobTarget::Player;
    ek.step_single_tick();
    assert_eq!(ek.mobs[0].state, MobState::Taunt, "Knight initial ChaseAndAttack MUST enter 54f Taunt!");
    assert_eq!(ek.mobs[0].state_dur_ticks, 54);
    assert!(ek.mobs[0].is_busy_tag, "Knight taunt carries `busy` F0..47");
    let _ = ek.mobs[0].take_hit(
        50.0, true, false, false, 0.0, 0.0, 1.0, &ek.arena, &mut ek.hazards, &mut ek.rng,
    );
    assert_eq!(ek.mobs[0].state, MobState::Taunt, "Hitting taunting Knight at F0..29 must NOT cancel taunt!");
    // Advance to F30 (`caninterrupt`) -> hitting MUST flinch Knight into Hit!
    for _ in 0..30 {
        ek.step_single_tick();
    }
    let _ = ek.mobs[0].take_hit(
        50.0, true, false, false, 0.0, 0.0, 1.0, &ek.arena, &mut ek.hazards, &mut ek.rng,
    );
    assert_eq!(ek.mobs[0].state, MobState::Hit, "CX-13: Knight taunt adds `caninterrupt` at F30!");
    // Simulate post-attack cooldown dodge -> `chase_active` resets -> when `atk_cd` & `battlecry_cd` clear, re-taunts!
    ek.mobs[0].enter_state(MobState::Idle, 0);
    ek.mobs[0].set_atk_cd(1.0);
    ek.step_single_tick();
    assert!(!ek.mobs[0].chase_active, "Knight on cooldown MUST exit WhileNode(ShouldAttack)!");
    ek.mobs[0].set_atk_cd(0.0);
    ek.mobs[0].battlecry_cd = 0.0;
    ek.mobs[0].x = 7.0;
    ek.step_single_tick();
    assert_eq!(ek.mobs[0].state, MobState::Taunt, "Knight re-entering ShouldAttack with battlecry_cd==0 MUST taunt again!");

    // 3. Tallbird: post-F14 busy+attack drop allows F16 post-attack BattleCry -> 64f walk-locked Taunt!
    cfg.scenario_id = Some(SpeciesId::Tallbird as u32);
    let mut et = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 4);
    et.player.x = 0.0;
    et.player.z = 0.0;
    et.mobs[0].x = 2.0;
    et.mobs[0].z = 0.0;
    et.mobs[0].target = MobTarget::Player;
    et.mobs[0].chase_active = true;
    et.mobs[0].chase_timer_armed = true;
    et.mobs[0].battlecry_cd = 0.0;
    et.mobs[0].enter_state(MobState::Windup, 10);
    et.mobs[0].set_atk_cd(2.0);
    // 10f Windup + 2f Attack (F12 DoAttack) + 4t brain visit (F16 >= F14 attack+busy drop!)
    for _ in 0..17 {
        et.step_single_tick();
        if et.mobs[0].state == MobState::Taunt {
            break;
        }
    }
    assert_eq!(et.mobs[0].state, MobState::Taunt, "Tallbird MUST transition into 64f Taunt post-F14!");
    assert_eq!(et.mobs[0].state_dur_ticks, 64);

    // 4. Bishop: `taunt` (`42f`, `{busy, caninterrupt}`) IS flinch-cancellable on melee hit!
    cfg.scenario_id = Some(SpeciesId::Bishop as u32);
    let mut eb = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 5);
    eb.player.x = 0.0;
    eb.player.z = 0.0;
    eb.mobs[0].x = 7.0;
    eb.mobs[0].z = 0.0;
    eb.mobs[0].target = MobTarget::Player;
    eb.step_single_tick();
    assert_eq!(eb.mobs[0].state, MobState::Taunt);
    assert_eq!(eb.mobs[0].state_dur_ticks, 42);
    let _ = eb.mobs[0].take_hit(
        50.0, true, false, false, 0.0, 0.0, 1.0, &eb.arena, &mut eb.hazards, &mut eb.rng,
    );
    assert_eq!(eb.mobs[0].state, MobState::Hit, "Bishop taunt carries `caninterrupt` -> MUST flinch on hit!");

    // 4b. P1-6 (`chaseandram.lua:129`, `rook.zip`): Rook `ChaseAndRam` triggers 40f Taunt (`caninterrupt` F32)!
    cfg.scenario_id = Some(SpeciesId::Rook as u32);
    let mut er = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 55);
    er.player.x = 0.0;
    er.player.z = 0.0;
    er.mobs[0].x = 7.0;
    er.mobs[0].z = 0.0;
    er.mobs[0].target = MobTarget::Player;
    er.mobs[0].battlecry_cd = 0.0;
    er.step_single_tick();
    assert_eq!(er.mobs[0].state, MobState::Taunt, "Rook ChaseAndRam MUST enter 40f BattleCry Taunt!");
    assert_eq!(er.mobs[0].state_dur_ticks, 40);

    // 5. Talkers / no-taunt species NEVER enter Taunt via ChaseAndAttack BattleCry!
    for &sp in &[
        SpeciesId::Beefalo,
        SpeciesId::Werepig,
        SpeciesId::Frankenpig,
        SpeciesId::Bunnyman,
        SpeciesId::Frog,
    ] {
        cfg.scenario_id = Some(sp as u32);
        let mut ex = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 6);
        ex.player.x = 0.0;
        ex.player.z = 0.0;
        ex.mobs[0].x = 7.0;
        ex.mobs[0].z = 0.0;
        ex.mobs[0].target = MobTarget::Player;
        ex.mobs[0].battlecry_cd = 0.0;
        ex.step_single_tick();
        assert_ne!(
            ex.mobs[0].state,
            MobState::Taunt,
            "{} MUST NOT enter Taunt via ChaseAndAttack BattleCry!",
            sp.name()
        );
    }
}

#[test]
fn truth_gate_1b_rev4_parity_audit_fixes() {
    let bank = test_bank();
    let mut cfg = SimConfig::default();
    cfg.arena_index = Some(0);
    cfg.latency = LatencyConfig::zero();

    // P0-1: `rays_16[i][2]` (`light_cov`) == 1.0 when holding lit torch/lantern in dark cave!
    cfg.scenario_id = Some(58); // dark_lantern_fight (`needs_light = true`, holding Lantern!)
    let mut el = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 1);
    el.arena.needs_light = true;
    el.arena.extra_lights.clear();
    el.player.hands = WeaponKind::Lantern;
    el.player.lantern_fuel = 200.0;
    let obs_lit = el.observe();
    for i in 0..NUM_RAYS {
        assert_eq!(
            obs_lit[OFF_RAYS + i * RAY_FEAT_DIM + 2],
            1.0,
            "P0-1: Holding lit lantern MUST emit rays_16[{i}].light_cov == 1.0!"
        );
    }
    // Switching to Hambat (no ground light) -> light_cov drops to 0.0!
    el.player.hands = WeaponKind::Hambat;
    let obs_dark = el.observe();
    assert_eq!(obs_dark[OFF_RAYS + 2], 0.0, "Unlit player in dark cave must have light_cov == 0.0");

    // P0-3: `BishopTargetFx` emits `is_active_or_landed == 0.0` (telegraph), `BishopBlastFx` emits `1.0`!
    cfg.scenario_id = Some(SpeciesId::Bishop as u32);
    let mut ebi = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 2);
    ebi.player.x = 0.0;
    ebi.player.z = 0.0;
    ebi.mobs[0].x = 7.0;
    ebi.mobs[0].z = 0.0;
    ebi.mobs[0].target = MobTarget::Player;
    ebi.mobs[0].battlecry_cd = 99.0;
    ebi.mobs[0].atk_cd = 0.0;
    // Advance to F8 -> reticle visible (telegraph `is_active_or_landed == 0.0`)!
    for _ in 0..8 {
        ebi.step_single_tick();
    }
    let obs_ret = ebi.observe();
    let mut found_ret = false;
    for k in 0..MAX_HAZARDS {
        let b = OFF_HAZARDS + k * HAZARD_FEAT_DIM;
        if obs_ret[b] > 0.5 && (obs_ret[b + 1] as u8) == (HazardKind::BishopTargetFx as u8) {
            assert_eq!(obs_ret[b + 11], 0.0, "P0-3: BishopTargetFx telegraph MUST have haz[11] == 0.0!");
            found_ret = true;
        }
    }
    assert!(found_ret, "Bishop reticle must be present in obs at F8");

    // P1-3: Bishop locks tracking at F25 (moving player during F26..F30 does NOT move reticle)!
    for _ in 0..17 {
        ebi.step_single_tick(); // total F25
    }
    let locked_x = ebi.mobs[0].bishop_locked_x;
    let locked_z = ebi.mobs[0].bishop_locked_z;
    ebi.player.x = -5.0;
    ebi.player.z = 4.0;
    for _ in 0..4 {
        ebi.step_single_tick(); // F26..F29
    }
    assert!(
        (ebi.mobs[0].bishop_locked_x - locked_x).abs() < 1e-4
            && (ebi.mobs[0].bishop_locked_z - locked_z).abs() < 1e-4,
        "P1-3: Bishop reticle MUST lock by F25!"
    );

    // P0-4: `CRAFT_TORCH` (`dolongaction`) F0..3 is move-locked; F4..29 allows walk-cancel!
    cfg.scenario_id = Some(0);
    let mut ecr = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 3);
    ecr.player.grass_cnt = 4;
    ecr.player.twigs_cnt = 4;
    ecr.player.torch_fuels.clear();
    ecr.mobs[0].x = 20.0;
    let _ = ecr.observe();
    ecr.step(PolicyAction::new(0, VerbAction::CraftTorch)); // ticks 1..3 (F0..3!)
    assert!(ecr.player.craft_kind.is_some());
    assert!(ecr.player.is_move_locked(), "P0-4: dolongaction MUST stay move-locked during F0..3!");
    let px0 = ecr.player.x;
    // Try move-cancel on tick 3 (< F4) -> MUST NOT cancel or move!
    ecr.latency.push(ecr.tick, PolicyAction::new(1, VerbAction::None), &mut ecr.rng);
    ecr.step_single_tick(); // tick 4 (now craft_ticks == 26 -> busy clears at end of F4)
    assert!(ecr.player.craft_kind.is_some(), "P0-4: Moving on F3 MUST NOT cancel craft before F4!");
    assert!((ecr.player.x - px0).abs() < 1e-4);
    // Now at F4 (`craft_ticks <= 26`): move-cancel succeeds!
    assert!(!ecr.player.is_move_locked(), "P0-4: dolongaction clears move-lock at F4!");
    ecr.step(PolicyAction::new(1, VerbAction::None));
    assert!(ecr.player.craft_kind.is_none(), "P0-4: Moving on F4+ MUST cancel craft cleanly!");

    // P1-2: Surface Clockwork OOC regen NEVER runs mid-combat (`target == Player`), DOES run after 6s `target == None`!
    cfg.scenario_id = Some(SpeciesId::Knight as u32);
    let mut ekn = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 4);
    ekn.mobs[0].hp = 500.0;
    ekn.mobs[0].target = MobTarget::Player;
    ekn.mobs[0].x = 18.0; // Inside Knight MAX_CHASE_DIST (20u) so it stays in combat!
    ekn.mobs[0].battlecry_cd = 99.0;
    for _ in 0..240 {
        ekn.step_single_tick(); // 8s in combat (< 10s chase timeout)
    }
    assert_eq!(ekn.mobs[0].hp, 500.0, "P1-2: Surface Knight must NOT regen while target == Player!");
    ekn.mobs[0].x = 25.0; // Outside passive aggro (10u) so Knight stays OOC
    ekn.mobs[0].z = 0.0;
    ekn.mobs[0].home_x = 25.0;
    ekn.mobs[0].home_z = 0.0;
    ekn.mobs[0].target = MobTarget::None;
    for _ in 0..240 {
        ekn.step_single_tick(); // 8s OOC (6s delay + 2s regen -> +10 HP)
    }
    assert!(ekn.mobs[0].hp > 505.0, "P1-2: Surface Knight MUST regen +5 HP/s after 6s OOC!");

    // P1-7: Knight respects `0.75s` hit recovery even when ready & idle (no infinite stunlock)!
    ekn.mobs[0].atk_cd = 0.0;
    ekn.mobs[0].enter_state(MobState::Idle, 0);
    let _ = ekn.mobs[0].take_hit(
        20.0, true, false, false, 0.0, 0.0, 1.0, &ekn.arena, &mut ekn.hazards, &mut ekn.rng,
    );
    assert_eq!(ekn.mobs[0].state, MobState::Hit);
    ekn.mobs[0].enter_state(MobState::Idle, 0); // immediately idle while hit_recovery_rem > 0
    let _ = ekn.mobs[0].take_hit(
        20.0, true, false, false, 0.0, 0.0, 1.0, &ekn.arena, &mut ekn.hazards, &mut ekn.rng,
    );
    assert_eq!(ekn.mobs[0].state, MobState::Idle, "P1-7: Knight must NOT skip 0.75s hit recovery when ready & idle!");

    // P1-4: Frankenpig resets 3.0s `0.8 u/s` slow-walk after taking a hit or attacking!
    cfg.scenario_id = Some(SpeciesId::Frankenpig as u32);
    let mut efp = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 5);
    efp.mobs[0].franken_walk_secs = 4.0;
    efp.mobs[0].franken_run_speed = 9.0;
    efp.mobs[0].enter_state(MobState::Hit, 14);
    assert_eq!(efp.mobs[0].franken_walk_secs, 0.0, "P1-4: Frankenpig MUST reset 3s slow-walk on Hit!");
    assert!((efp.mobs[0].franken_run_speed - 0.8).abs() < 1e-4);

    // P1-8: Coldness decays `-1` per `3.0s` (1 icehound `+2` persists `6.0s`!) & freeze lasts `180t` (`6.0s`)!
    cfg.scenario_id = Some(0);
    let mut efr = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 6);
    efr.mobs[0].x = 25.0;
    efr.player.add_coldness(2.0);
    for _ in 0..95 {
        efr.step_single_tick(); // 3.17s -> decayed once from 2 -> 1!
    }
    assert!((efr.player.coldness - 1.0).abs() < 1e-3, "P1-8: Coldness must decay -1 at 3.0s (got {})", efr.player.coldness);
    for _ in 0..95 {
        efr.step_single_tick(); // 6.33s -> decayed second time 1 -> 0!
    }
    assert_eq!(efr.player.coldness, 0.0, "P1-8: Coldness reaches 0 after 6.0s");
    efr.player.add_coldness(4.0);
    assert_eq!(efr.player.frozen_ticks, 180, "P1-8: Unassisted freeze MUST last 180t (6.0s FROZEN+THAWING)!");

    // P1-9, P1-10, P1-11, P1-14: Lantern `13t` swing, Electrocute `20t`, Charlie `24t`, Hound `-40/min` aura!
    efr.player.frozen_ticks = 0;
    efr.player.hands = WeaponKind::Lantern;
    efr.player.start_swing(efr.tick, efr.mobs[0].id, 1.0, 0.0);
    assert_eq!(efr.player.swing_total_ticks, 13, "P1-9: Lantern swing MUST be 13t armed cadence!");
    efr.player.hands = WeaponKind::None;
    efr.player.start_swing(efr.tick, efr.mobs[0].id, 1.0, 0.0);
    assert_eq!(efr.player.swing_total_ticks, 24, "Unarmed None punch stays 24t!");

    efr.player.electrocute_ticks = 0;
    efr.player.apply_damage(40.0, true, false);
    assert_eq!(efr.player.electrocute_ticks, 20, "P1-10: Wilson electrocute MUST be 20t (0.667s)!");

    assert!(SpeciesId::Hound.spec().sanity_aura_per_sec > 0.6, "P1-14: Hound MUST have -40/min sanity aura!");
    assert!(SpeciesId::Firehound.spec().sanity_aura_per_sec > 0.6);
    assert!(SpeciesId::Icehound.spec().sanity_aura_per_sec > 0.6);

    // Charlie `hit_darkness` `24t` flinch (P1-11)!
    efr.arena.needs_light = true;
    efr.arena.extra_lights.clear();
    efr.player.hands = WeaponKind::Axe;
    efr.player.has_lantern_carried = false;
    efr.player.glow_rem = 0.0;
    efr.player.hp = 150.0;
    efr.player.body_armor = Some(ArmorPiece::full(ArmorKind::ArmorWood));
    efr.player.flinch_ticks = 0;
    efr.player.electrocute_ticks = 0;
    efr.player.dark_ticks = 1;
    efr.player.dark_timer = 9.98;
    efr.player.charlie_target = 10.0;
    let mut struck = false;
    for _ in 0..5 {
        efr.step_single_tick();
        if efr.player.charlie_hits > 0 {
            struck = true;
            assert!(
                efr.player.flinch_ticks >= 23,
                "P1-11: Charlie `hit_darkness` MUST apply 24t flinch, got {}",
                efr.player.flinch_ticks
            );
            break;
        }
    }
    assert!(struck, "Charlie must strike in darkness");
}

#[test]
fn truth_gate_1b_codex_rev4_parity_regressions() {
    let bank = test_bank();
    let mut cfg = SimConfig::default();
    cfg.arena_index = Some(0);
    cfg.latency = LatencyConfig::zero();

    // CX-01: Single attack intent is consumed on `start_swing()` (NO infinite auto-loop!)
    // AND pre-impact stationary weapon swap clears `pending_attack_guid` (NO unsolicited swing!).
    cfg.scenario_id = Some(SpeciesId::Beefalo as u32);
    let mut e1 = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 101);
    e1.player.x = 0.0;
    e1.player.z = 0.0;
    e1.player.hands = WeaponKind::Axe;
    e1.player.axe_uses = AXE_USES;
    e1.player.spear_uses = SPEAR_USES;
    e1.mobs[0].x = 1.8;
    e1.mobs[0].z = 0.0;
    e1.mobs[0].set_atk_cd(99.0);
    let _ = e1.observe();
    // Issue ONE attack action at step 0, then HOLD for 30 ticks (10 steps) -> MUST hit ONCE, not auto-loop!
    e1.step(PolicyAction::new(0, VerbAction::AttackSlot0));
    assert_eq!(e1.pending_attack_guid, 0, "CX-01: pending_attack_guid MUST be consumed on start_swing!");
    for _ in 0..10 {
        e1.step(PolicyAction::HOLD);
    }
    assert_eq!(e1.hits_landed, 1, "CX-01: Single attack RPC must NOT auto-loop multiple swings (got {})!", e1.hits_landed);
    // Pre-impact weapon swap cancels swing & clears any queued continuation -> 0 unsolicited swings!
    let _ = e1.observe();
    e1.step(PolicyAction::new(0, VerbAction::AttackSlot0)); // F1..F3
    e1.step(PolicyAction::new(0, VerbAction::EquipBestWeapon));  // stationary swap at F4 cancels swing
    for _ in 0..8 {
        e1.step(PolicyAction::HOLD);
    }
    assert_eq!(e1.hits_landed, 1, "CX-01: Stationary weapon swap must NOT fire an unsolicited swing!");
    assert!(!e1.player.swing_active);

    // CX-02: Attached slurper MUST NOT award +3.50 damage reward or trigger EngageTarget victory,
    // and DETACH_HEAD MUST preserve exact slurper HP & saved attack cooldown!
    cfg.scenario_id = Some(SpeciesId::Slurper as u32);
    cfg.goal_mode_override = Some(GoalMode::EngageTarget as u8);
    let mut e2 = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 102);
    e2.arena.needs_light = false;
    e2.player.x = 0.0;
    e2.player.z = 0.0;
    e2.mobs[0].is_goal_target = true;
    e2.mobs[0].x = 1.0;
    e2.mobs[0].z = 0.0;
    e2.mobs[0].hp = 200.0;
    e2.mobs[0].set_atk_cd(3.5);
    e2.mobs[0].enter_state(MobState::SlurperHeadslurp, 24);
    e2.mobs[0].state_ticks = 22;
    let res_attach = e2.step(PolicyAction::HOLD); // F24 headslurp attaches!
    assert!(e2.player.slurper_on_head, "Slurper must attach at F24 < 2.0u");
    assert!(!e2.done, "CX-02: Slurper attaching to head MUST NOT trigger EngageTarget victory!");
    assert!(
        res_attach.reward <= 0.0,
        "CX-02: Getting head-slurped MUST yield <= 0 reward (NOT +3.50!), got {:.3}",
        res_attach.reward
    );
    let _ = e2.observe();
    e2.step(PolicyAction::new(0, VerbAction::DetachHead));
    assert!(!e2.player.slurper_on_head);
    assert!(e2.mobs[0].alive() && (e2.mobs[0].hp - 200.0).abs() < 1e-3);
    assert!(
        e2.mobs[0].atk_cd > 2.5,
        "CX-02: Detaching slurper MUST preserve its saved cooldown (~3.5s, got {:.2}s)!",
        e2.mobs[0].atk_cd
    );
    cfg.goal_mode_override = None;

    // CX-03: `take_hit()` on Beefalo MUST NOT reset `chase_timer`!
    cfg.scenario_id = Some(SpeciesId::Beefalo as u32);
    let mut e3 = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 103);
    e3.player.x = 0.0;
    e3.player.z = 0.0;
    e3.mobs[0].x = 15.0;
    e3.mobs[0].z = 0.0;
    e3.mobs[0].target = MobTarget::Player;
    e3.mobs[0].chase_active = true;
    e3.mobs[0].chase_timer_armed = true;
    e3.mobs[0].chase_timer = 5.5;
    let _ = e3.mobs[0].take_hit_at(
        e3.tick, 20.0, true, false, false, 0.0, 0.0, 1.0,
        &e3.arena, &mut e3.hazards, &mut e3.rng,
    );
    assert!(
        (e3.mobs[0].chase_timer - 5.5).abs() < 1e-4,
        "CX-03: take_hit() MUST NOT reset beefalo chase_timer (got {:.2})!",
        e3.mobs[0].chase_timer
    );

    // CX-04b: Hound successful outgoing bite (`onattackother`) shares target to sleeping packmates & wakes them immediately!
    cfg.scenario_id = Some(51); // hound_pack_elemental
    let mut e4 = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 104);
    e4.player.x = 0.0;
    e4.player.z = 0.0;
    e4.mobs[0].x = 1.5;
    e4.mobs[0].z = 0.0;
    e4.mobs[0].target = MobTarget::Player;
    e4.mobs[0].enter_state(MobState::Attack, 9);
    e4.mobs[0].state_ticks = 1; // impact at tick 2!
    for m in &mut e4.mobs[1..] {
        m.x = 8.0;
        m.z = 0.0;
        assert!(m.apply_panflute(&mut e4.hazards));
    }
    e4.step_single_tick();
    assert_eq!(
        e4.mobs[1].state,
        MobState::SleepPst,
        "CX-04b: Hound bite `onattackother` MUST ShareTarget and wake sleeping packmates IMMEDIATELY!"
    );

    // CX-05: Charging Rook hitting Wilson sweeps simultaneous collateral Spider on the SAME tick (no early return!)
    cfg.scenario_id = Some(SpeciesId::Rook as u32);
    let mut e5 = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 105);
    e5.player.x = 3.0;
    e5.player.z = 0.0;
    e5.player.hp = 150.0;
    e5.player.body_armor = Some(ArmorPiece::full(ArmorKind::ArmorWood));
    let mut sp = Mob::spawn(9501, SpeciesId::Spider, 3.0, 0.2, false, false, &mut e5.rng);
    sp.hp = 100.0;
    e5.mobs.push(sp);
    e5.mobs[0].x = 1.0;
    e5.mobs[0].z = 0.0;
    e5.mobs[0].rot_rad = 0.0;
    e5.mobs[0].enter_state(MobState::RookCharge, 40);
    for _ in 0..8 {
        e5.step_single_tick();
    }
    assert!(e5.player.hp < 150.0, "Rook must hit Wilson");
    assert_eq!(
        e5.mobs[1].hp, 10.0,
        "CX-05: Rook hitting Wilson MUST still sweep simultaneous collateral spider (100->10)!"
    );

    // CX-06: Ordinary shadow (`Terrorbeak`) `TeleportDisappear` & `TeleportAppear` lack `"noattack"`!
    cfg.scenario_id = Some(SpeciesId::Terrorbeak as u32);
    let mut e6 = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 106);
    e6.player.sanity = 10.0;
    e6.player.insane = true;
    e6.mobs[0].target = MobTarget::Player;
    e6.mobs[0].enter_state(MobState::TeleportDisappear, 13);
    assert!(!e6.mobs[0].is_noattack_tag, "CX-06: Ordinary shadow disappear MUST NOT carry noattack!");
    assert!(e6.mobs[0].can_be_targeted(&e6.player));
    e6.mobs[0].enter_state(MobState::TeleportAppear, 15);
    assert!(!e6.mobs[0].is_noattack_tag, "CX-06: Ordinary shadow appear MUST NOT carry noattack!");
    assert!(e6.mobs[0].can_be_targeted(&e6.player));

    // CX-08: Ruinsnightmare horns collide at horn-to-fixed-center `d² < 3.0` (`1.732u`) BEFORE dealing damage!
    cfg.scenario_id = Some(SpeciesId::RuinsNightmare as u32);
    let mut e8 = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 108);
    e8.player.x = 0.0;
    e8.player.z = 0.0;
    e8.player.hp = 150.0;
    e8.mobs[0].x = 20.0;
    e8.mobs[0].z = 20.0;
    e8.hazards.spawn_ruinsnightmare_pincers(e8.mobs[0].id, 0.0, 0.0, &mut e8.rng);
    assert_eq!(e8.hazards.horn_pincers.len(), 2);
    // Move horn 0 to `1.5u` from fixed center (`d² = 2.25 < 3.0`) while Wilson stands at center `(0,0)`!
    let dx0 = -e8.hazards.horn_pincers[0].dir_x;
    let dz0 = -e8.hazards.horn_pincers[0].dir_z;
    e8.hazards.horn_pincers[0].x = dx0 * 1.5;
    e8.hazards.horn_pincers[0].z = dz0 * 1.5;
    e8.step_single_tick();
    assert_eq!(
        e8.player.hp, 150.0,
        "CX-08: Horn within d²<3 (1.732u) of fixed center MUST clash & remove partner BEFORE damage!"
    );
    assert_eq!(e8.hazards.horn_pincers.len(), 1, "CX-08: Partner horn MUST be removed on center clash!");
    assert!(e8.hazards.horn_pincers[0].clashing);

    // CX-09: Houndfire requires `> 1.0s` continuous exposure before HP dmg AND scales `0.67x` (`2.01u`) in Spring!
    cfg.scenario_id = Some(0);
    let mut e9 = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 109);
    e9.mobs[0].x = 25.0;
    e9.player.x = 0.0;
    e9.player.z = 0.0;
    e9.player.hp = 150.0;
    e9.hazards.fires.push(dst_combat_sim::hazards::HoundFire {
        id: 77777,
        x: 0.5,
        z: 0.0,
        dps: 10.0,
        rem_secs: 10.0,
        age_secs: 0.0,
        pulse_ticks: 1,
        alive: true,
    });
    // First 30 ticks (<= 1.0s exposure): `taking_fire_dmg` turns on, but HP MUST remain 150.0!
    for _ in 0..30 {
        e9.step_single_tick();
    }
    assert!(e9.player.taking_fire_dmg);
    assert_eq!(e9.player.hp, 150.0, "CX-09: Houndfire MUST deal 0 HP dmg during <= 1.0s exposure gate!");
    // Next 20 ticks (> 1.0s exposure): HP damage MUST now land!
    for _ in 0..20 {
        e9.step_single_tick();
    }
    assert!(e9.player.hp < 150.0, "CX-09: Houndfire MUST deal damage after > 1.0s continuous exposure!");
    // Spring 0.67x (`2.01u`): fire at `2.4u` does NOT damage Wilson in Spring!
    let mut cfg_sp = cfg.clone();
    cfg_sp.spring_combat_mod = 1.33;
    let mut e9s = CombatEnv::new(Arc::clone(&bank), cfg_sp, 110);
    e9s.mobs[0].x = 25.0;
    e9s.player.x = 0.0;
    e9s.player.z = 0.0;
    e9s.player.hp = 150.0;
    e9s.hazards.fires.push(dst_combat_sim::hazards::HoundFire {
        id: 77778,
        x: 2.4,
        z: 0.0,
        dps: 10.0,
        rem_secs: 10.0,
        age_secs: 0.0,
        pulse_ticks: 1,
        alive: true,
    });
    for _ in 0..75 {
        e9s.step_single_tick();
    }
    assert_eq!(e9s.player.hp, 150.0, "CX-09: Spring 0.67x fire radius (2.01u) must NOT hit Wilson at 2.4u!");

    // CX-10: Frog theft preserves Pierogi identity; armor swap preserves partial durability; backpack not destroyed!
    let mut e10 = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 111);
    e10.mobs[0].x = 25.0;
    e10.player.spare_head.clear();
    e10.player.spare_body.clear();
    e10.player.trailmix_cnt = 0;
    e10.player.perogies_cnt = 2;
    e10.player.grass_cnt = 0;
    assert!(e10.player.steal_one_item(1.0, 0.0, &mut e10.hazards));
    assert_eq!(e10.player.perogies_cnt, 1);
    let loot_item = e10.hazards.loot.pop().unwrap().item;
    assert_eq!(loot_item, LootItem::Gear(GearItem::Perogies), "CX-10a: Stolen Pierogi MUST stay Perogies!");
    e10.player.pickup_loot_item(loot_item, &mut e10.hazards);
    assert_eq!(e10.player.perogies_cnt, 2);
    assert_eq!(e10.player.grass_cnt, 0, "CX-10a: Picking up stolen Pierogi must NOT turn into cut grass!");
    // Armor durability conservation
    e10.player.head_armor = Some(ArmorPiece { kind: ArmorKind::FootballHat, durability: 50.0 });
    e10.player.push_spare_head(ArmorPiece { kind: ArmorKind::FootballHat, durability: 180.0 });
    let _ = e10.observe();
    e10.step(PolicyAction::new(0, VerbAction::EquipBestHeadArmor));
    assert!((e10.player.head_durability() - 180.0).abs() < 1e-3, "CX-10b: Helmet swap MUST equip exact 180.0 spare dur!");
    assert_eq!(e10.player.spare_head.len(), 1);
    assert!((e10.player.spare_head[0].durability - 50.0).abs() < 1e-3, "CX-10b: Old 50.0 helmet MUST be preserved in spares!");
    // Backpack preservation while wearing body armor
    e10.player.body_armor = Some(ArmorPiece { kind: ArmorKind::ArmorWood, durability: 200.0 });
    e10.player.wearing_backpack = false;
    e10.player.pickup_gear_item(GearItem::Backpack, &mut e10.hazards);
    assert!(e10.player.wearing_backpack, "CX-10c: Picking up Backpack while wearing armor MUST equip Backpack!");
    assert_eq!(e10.player.body_durability(), 0.0);
    assert!(
        e10.player.spare_body.iter().any(|p| (p.durability - 200.0).abs() < 1e-3),
        "CX-10c: Displaced body armor must be preserved in spare inventory!"
    );

    // CX-11, CX-12, CX-14, CX-15, CX-16, CX-23:
    // - Lethal hit still returns ShareTarget; Pigman shares & kites 5..8u
    // - Frog & Worm non-burnable; Spider flammability 0.33; Monkey creep-immune & 20.5u throw reach
    // - Sane Wilson cannot target idle unengaged fissure nightmare; no cross-family shadow sharing!
    assert!(!SpeciesId::Frog.spec().burnable, "CX-16: Ordinary frog must NOT be burnable!");
    assert!(!SpeciesId::Worm.spec().burnable, "CX-16: Ordinary worm must NOT be burnable!");
    assert!((SpeciesId::Spider.spec().flammability - 0.33).abs() < 1e-3);
    assert!(SpeciesId::MonkeyNormal.ignores_web_creep(), "CX-15c: Monkey must ignore spiderweb creep!");
    assert!(SpeciesId::MonkeyNightmare.ignores_web_creep());
    assert!((SpeciesId::MonkeyNormal.spec().attack_range - 20.0).abs() < 1e-3, "CX-15a: Monkey throw range 20.0 (+0.5 = 20.5u)!");

    cfg.scenario_id = Some(SpeciesId::Pigman as u32);
    let mut e11 = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 112);
    e11.mobs[0].hp = 10.0; // lethal one-shot!
    let mut ally = Mob::spawn(9601, SpeciesId::Pigman, e11.mobs[0].x + 5.0, e11.mobs[0].z, false, false, &mut e11.rng);
    ally.target = MobTarget::None;
    e11.mobs.push(ally);
    let (_, died, share) = e11.mobs[0].take_hit_at(
        e11.tick, 50.0, true, false, false, e11.player.x, e11.player.z, 1.0,
        &e11.arena, &mut e11.hazards, &mut e11.rng,
    );
    assert!(died && share.is_some(), "CX-11: Lethal hit MUST still return ShareTarget for Pigman!");
    let (sr, sm) = share.unwrap();
    apply_share_target(&mut e11.mobs, 0, sr, sm, &mut e11.rng);
    assert!(e11.mobs[1].targeting_player(), "CX-11: Pigman ally MUST aggro on lethal hit ShareTarget!");

    // CX-23a & CX-23c: Fissure nightmare untargetable when sane & idle; sanity shadow does NOT share with fissure shadow!
    cfg.scenario_id = Some(SpeciesId::CrawlingNightmare as u32);
    let mut e23 = CombatEnv::new(Arc::clone(&bank), cfg, 113);
    e23.player.sanity = 180.0;
    e23.player.insane = false;
    e23.mobs[0].target = MobTarget::None;
    assert!(
        !e23.mobs[0].can_be_targeted(&e23.player),
        "CX-23a: Sane Wilson must NOT pre-attack idle unengaged fissure nightmare!"
    );
    let mut sh_san = Mob::spawn(9701, SpeciesId::CrawlingHorror, e23.mobs[0].x + 3.0, e23.mobs[0].z, true, false, &mut e23.rng);
    sh_san.target = MobTarget::Player;
    e23.mobs.push(sh_san);
    apply_share_target(&mut e23.mobs, 1, 30.0, 1, &mut e23.rng);
    assert!(
        !e23.mobs[0].targeting_player(),
        "CX-23c: Sanity shadow MUST NOT ShareTarget across family to fissure nightmare!"
    );
}

// ===========================================================================
// Truth Gate #2 — Lag-Comp-OFF RTT Queue & Cancel Parity
// ===========================================================================
#[test]
fn truth_gate_2_lag_comp_off_rtt_cancel_and_craft_busy_parity() {
    let bank = test_bank();
    let mut cfg = SimConfig::default();
    cfg.scenario_id = Some(0);
    cfg.arena_index = Some(0);
    cfg.latency = LatencyConfig::fixed_ms(180.0); // 5-6 ticks RTT

    // 1. Pre-F8 movement aborts swing with 0 damage; F8+ movement lands damage cleanly!
    let mut env = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 42);
    env.player.x = 0.0;
    env.player.z = 0.0;
    env.mobs[0].x = 1.8;
    env.mobs[0].z = 0.0;
    let hp0 = env.mobs[0].hp;
    let _ = env.observe();
    // Issue attack at step 0 (delivered at tick 5), then move away at step 1 (delivered at tick 8 -> swing tick 3 < F8!)
    env.step(PolicyAction::new(0, VerbAction::AttackSlot0));
    env.step(PolicyAction::new(9, VerbAction::None)); // Move West -> aborts swing before F8!
    for _ in 0..4 {
        env.step(PolicyAction::HOLD);
    }
    assert_eq!(env.mobs[0].hp, hp0, "Moving during F0..7 MUST abort swing with 0 damage!");

    // 1b. Exact Build `768999` melee cooldown & animation-cancel parity (`SIM_SEMANTICS_REV = 2`):
    //     - Chained AttackButton stays 13t armed / 24t unarmed
    //     - F8 -> walk/equip cancel -> re-attack is blocked at < 12t and fires right at F12 (0.40s) for BOTH armed & unarmed
    //     - Pre-F8 cancel refunds swing_cd = 0 with 0 damage
    cfg.scenario_id = Some(SpeciesId::Beefalo as u32); // 1000 HP neutral punching bag (won't die during test)
    cfg.arena_index = Some(0);
    cfg.latency = LatencyConfig::zero();
    for &armed in &[true, false] {
        // (a) Chained AttackButton cadence: 13t armed / 24t unarmed
        let mut e_chain = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 420);
        e_chain.player.x = 0.0;
        e_chain.player.z = 0.0;
        e_chain.player.hands = if armed { WeaponKind::Axe } else { WeaponKind::None };
        e_chain.player.axe_uses = AXE_USES;
        e_chain.mobs[0].x = 1.8;
        e_chain.mobs[0].z = 0.0;
        e_chain.mobs[0].set_atk_cd(99.0);
        e_chain.player.start_swing(e_chain.tick, e_chain.mobs[0].id, 1.8, 0.0);
        e_chain.player.chain_armed = true;
        e_chain.player.next_swing_target_guid = e_chain.mobs[0].id;
        let expected_chain_t = if armed { WILSON_ARMED_SWING_TICKS } else { WILSON_UNARMED_SWING_TICKS };
        for t in 1..=expected_chain_t {
            e_chain.step_single_tick();
            if t < expected_chain_t {
                assert_eq!(e_chain.player.swing_ticks, t, "Chained swing (armed={armed}) should stay on first swing at tick {t}");
            } else {
                // At `expected_chain_t`, chain fires new swing (`swing_ticks == 0`, `swing_active == true`)!
                assert!(e_chain.player.swing_active && e_chain.player.swing_ticks == 0,
                    "Chained AttackButton (armed={armed}) MUST restart at exact tick {expected_chain_t}, got active={} ticks={}",
                    e_chain.player.swing_active, e_chain.player.swing_ticks);
            }
        }

        // (b)+(c) F8 -> walk/equip cancel -> re-attack blocked < 12t, fires right at F12 (0.40s)!
        let mut e_can = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 421);
        e_can.player.x = 0.0;
        e_can.player.z = 0.0;
        e_can.player.hands = if armed { WeaponKind::Axe } else { WeaponKind::None };
        e_can.player.axe_uses = AXE_USES;
        e_can.player.spear_uses = SPEAR_USES;
        e_can.mobs[0].x = 1.8;
        e_can.mobs[0].z = 0.0;
        e_can.mobs[0].set_atk_cd(99.0);
        let hp_start = e_can.mobs[0].hp;
        e_can.player.start_swing(e_can.tick, e_can.mobs[0].id, 1.8, 0.0);
        // Advance 8 ticks -> F8 hit lands!
        for _ in 0..8 {
            e_can.step_single_tick();
        }
        assert!(e_can.mobs[0].hp < hp_start, "F8 hit (armed={armed}) MUST land!");
        assert!(e_can.player.swing_active && e_can.player.swing_hit_done);
        // Cancel remaining swing animation (walk cancel for armed, equip cancel for unarmed)
        e_can.player.exit_swing();
        assert!(!e_can.player.swing_active);
        assert!(e_can.player.swing_cd > 0.0, "Post-F8 cancel MUST NOT refund swing_cd!");
        // Ticks 9, 10, 11: re-attack MUST stay blocked (`swing_cd > 0`)!
        for t in 9..=11 {
            assert!(e_can.player.swing_cd > 0.0, "Re-attack at tick {t} (<12t, armed={armed}) MUST be blocked!");
            e_can.step_single_tick();
        }
        // Tick 11 just finished -> 11 ticks elapsed, STILL blocked at start of tick 12 (Wait: 8+3=11 ticks elapsed)!
        assert!(e_can.player.swing_cd > 0.0, "After 11 ticks (armed={armed}), swing_cd must still be > 0!");
        // 12th tick finishes -> EXACT F12 (0.40s)!
        e_can.step_single_tick();
        assert_eq!(e_can.player.swing_cd, 0.0, "At exact F12 (0.40s, armed={armed}), swing_cd MUST reach 0.0!");
        // Re-attack immediately succeeds at F12!
        let _ = e_can.observe();
        let gid = e_can.mobs[0].id;
        e_can.latency.push(e_can.tick, PolicyAction { move_dir: 0, verb: VerbAction::AttackSlot0, target_guid: gid }, &mut e_can.rng);
        e_can.step_single_tick();
        assert!(e_can.player.swing_active && e_can.player.swing_ticks == 1,
            "Re-attack right at F12 (armed={armed}) MUST start new swing immediately!");

        // (d) Pre-F8 cancel refunds `swing_cd == 0.0` with 0 damage!
        let mut e_pre = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 422);
        e_pre.player.x = 0.0;
        e_pre.player.z = 0.0;
        e_pre.player.hands = if armed { WeaponKind::Axe } else { WeaponKind::None };
        e_pre.player.axe_uses = AXE_USES;
        e_pre.mobs[0].x = 1.8;
        e_pre.mobs[0].z = 0.0;
        e_pre.mobs[0].set_atk_cd(99.0);
        let hp_pre = e_pre.mobs[0].hp;
        e_pre.player.start_swing(e_pre.tick, e_pre.mobs[0].id, 1.8, 0.0);
        for _ in 0..4 {
            e_pre.step_single_tick();
        }
        e_pre.player.exit_swing();
        assert_eq!(e_pre.player.swing_cd, 0.0, "Pre-F8 cancel (armed={armed}) MUST refund swing_cd == 0.0!");
        assert_eq!(e_pre.mobs[0].hp, hp_pre, "Pre-F8 cancel (armed={armed}) MUST deal 0 damage!");
    }

    // 2. Crafting `30t` (`build_pre`/`build_loop`) masks verbs until done while move_mask remains open!
    cfg.scenario_id = Some(0);
    cfg.arena_index = Some(0);
    cfg.latency = LatencyConfig::zero();
    let mut env_c = CombatEnv::new(bank, cfg, 43);
    env_c.player.grass_cnt = 6;
    env_c.player.twigs_cnt = 6;
    env_c.player.torch_fuels.clear();
    let _ = env_c.observe();
    env_c.step(PolicyAction::new(0, VerbAction::CraftTorch));
    let m_mid = env_c.action_mask();
    assert!(!m_mid.verb_ok[VerbAction::CraftTorch as usize], "Mid-craft must mask verbs!");
    assert!(m_mid.move_ok[1], "Move mask must stay open during craft for emergency dodges!");
    for _ in 0..10 {
        env_c.step(PolicyAction::HOLD);
    }
    assert_eq!(env_c.player.torch_cnt(), 1, "Uninterrupted 30t craft must produce 1 torch!");
}

// ===========================================================================
// Truth Gate #3 — Zero-Takeover Invariant (`0.0%` across 100 episodes)
// ===========================================================================
#[test]
fn truth_gate_3_zero_takeover_100_episodes() {
    let bank = test_bank();
    let mut cfg = SimConfig::training(3);
    cfg.max_ticks = 30 * TICK_RATE_HZ; // 30s horizon for fast 100-ep sweep
    for ep in 0..100u64 {
        let mut env = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 5000 + ep);
        for _ in 0..310 {
            let res = env.step(PolicyAction::HOLD);
            assert_eq!(env.takeovers, 0, "Takeover count MUST remain strictly 0!");
            if res.done {
                break;
            }
        }
        // AFK HOLD must NEVER produce synthetic combat wins on hostile scenarios!
        if env.goal.mode == GoalMode::ClearHostiles {
            assert_ne!(env.outcome, Outcome::Won, "AFK HOLD must not win ClearHostiles!");
        }
    }
}

// ===========================================================================
// Truth Gate #4 — Strict Zero-Cheat & Client-Visibility Differential Test
// ===========================================================================
#[test]
fn truth_gate_4_zero_hidden_state_leak_and_proj_gt_zero_rays() {
    let bank = test_bank();
    let mut cfg = SimConfig::default();
    cfg.scenario_id = Some(48); // clockwork_trio (bishop + knight + rook)
    cfg.arena_index = Some(3);  // Ruins room with 4 pillars
    cfg.latency = LatencyConfig::fixed_ms(185.0);

    let mut env_a = CombatEnv::new(Arc::clone(&bank), cfg, 77);
    let mut bot = ScriptedBaseline::new();
    let mut obs_tmp = env_a.observe();
    let mut mask_tmp = env_a.action_mask();
    for _ in 0..25 {
        let act = bot.act(&obs_tmp, &mask_tmp.move_ok, &mask_tmp.verb_ok);
        let r = env_a.step(act);
        obs_tmp = r.obs;
        mask_tmp = r.mask;
    }

    // Clone and heavily perturb ALL hidden server-only variables!
    let mut env_b = env_a.clone();
    for m in &mut env_b.mobs {
        if m.alive() {
            m.hp = (m.hp * 0.23).max(5.0); // keep > 0
            m.atk_cd += 3.7;
            m.atk_cd_ticks = m.atk_cd_ticks.saturating_add(90);
            m.shell_dmg_taken += 111.0;
            m.runcancels = 2;
            m.chase_timer += 4.5;
            m.hit_recovery_rem += 1.2;
            m.battlecry_cd += 6.3;
            m.chase_active = !m.chase_active;
            m.need_rearm_chase_bc = !m.need_rearm_chase_bc;
            m.sleeper_testperiod = 7.77;
            m.steal_cd_secs = 4.25;
            m.stolen_item_count = 2;
            m.beefalo_idle_ticks = 25;
            m.beefalo_idle_thresh_ticks = 55;
            m.beefalo_lock_ticks = 40;
        }
    }
    env_b.player.swing_cd = 0.99;
    env_b.rng = Rng::seed(999_999_999);

    let obs_a = env_a.observe();
    let obs_b = env_b.observe();
    let mask_a = env_a.action_mask();
    let mask_b = env_b.action_mask();
    for i in 0..OBS_DIM {
        assert_eq!(
            obs_a[i].to_bits(),
            obs_b[i].to_bits(),
            "Hidden state leaked into obs[{i}]: a={} vs b={}",
            obs_a[i],
            obs_b[i]
        );
    }
    assert_eq!(mask_a.verb_ok, mask_b.verb_ok, "Hidden state leaked into verb_mask!");
    assert_eq!(mask_a.move_ok, mask_b.move_ok, "Hidden state leaked into move_mask!");

    // Verify `proj > 0` escape-hemisphere ray invariant: brushing a pillar MUST leave backward rays open!
    let arena = ArenaState::new(bank, 3, false); // Pillar at (-11, -11), r = 2.35
    let obs_p: ObstacleRec = arena.obstacles()[0];
    let px = obs_p.x + obs_p.radius + WILSON_PHYSICS_RADIUS + 0.01; // Right on East face!
    let pz = obs_p.z;
    let rays = arena.compute_rays16(px, pz, 0.0, false, &[]);
    // Ray 8 points West (into pillar -> ~0.0); Ray 0 points East (away from pillar -> MUST stay wide open > 0.5!)
    assert!(rays[8][0] < 0.05, "Ray into brushed pillar should be ~0, got {}", rays[8][0]);
    assert!(rays[0][0] > 0.50, "Escape ray away from brushed pillar MUST stay open (`proj > 0`), got {}", rays[0][0]);
}

// ===========================================================================
// Truth Gate #5 — Random-Floor Sanity Alarm (`Random < 5%`)
// ===========================================================================
#[test]
fn truth_gate_5_random_floor_below_5_percent() {
    let bank = ArenaBank::try_load_default_split("val");
    let mut cfg = SimConfig::default();
    cfg.latency = LatencyConfig::eval_default(); // 150-220 ms RTT
    cfg.max_ticks = 60 * TICK_RATE_HZ;
    let mut total = 0usize;
    let mut won_ids = Vec::new();
    let mut rng = Rng::seed(20261225);

    // 1. Evaluate uniform-random legal policy across ALL non-trivial combat scenarios (`combat_v2`):
    //    Because `combat_v2` removed `UnequipHands` and redundant weapon swaps, `legal_v` shrinks to
    //    `[NONE, ATTACK(0..k)]` (50-83% forced attack spam!), which in real DST can face-tank weak
    //    stunlock spiders/bats for 7-29 hits. Verify BOTH:
    //    (a) Clean low-damage wins (`<= 2 hits`) across ALL 62 non-trivial scenarios < 5% (0%!),
    //    (b) Any-win rate across hard tactical scenarios (clockworks, herds, shadows, worms, ruins,
    //        escapes, gear/craft/loot lifecycle) < 5%, AND
    //    (c) Mean random episode return is strictly negative (face-tanking loses heavily!).
    let trivial_single = |sid: u32| {
        matches!(sid, 0 | 10 | 11 | 12 | 14 | 15 | 16 | 17 | 18 | 22 | 24 | 37 | 59 | 67)
    };
    let hard_tactical = |sid: u32| {
        matches!(
            sid,
            5 | 6 | 7 | 8 | 23 | 26 | 27 | 29 | 30 | 31 | 33 | 34 | 35 | 36 | 43 | 44 | 45 | 46
                | 47 | 48 | 49 | 50 | 51 | 52 | 53 | 54 | 55 | 59 | 60 | 62 | 63 | 65 | 66 | 67
                | 68 | 69 | 70 | 71 | 72 | 74 | 75
        )
    };
    let mut clean_wins = 0usize;
    let mut hard_wins = 0usize;
    let mut hard_total = 0usize;
    let mut hard_won_ids = Vec::new();
    let mut ret_sum = 0.0f32;
    for sid in 0..(SCENARIO_COUNT as u32) {
        if trivial_single(sid) && !hard_tactical(sid) {
            continue;
        }
        cfg.scenario_id = Some(sid);
        let mut env = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 1_000_000 + sid as u64);
        let mut mask = env.action_mask();
        for _ in 0..600 {
            let legal_m: Vec<u8> = (0..MOVE_ACTIONS).filter(|&i| mask.move_ok[i]).map(|i| i as u8).collect();
            let legal_v: Vec<u8> = (0..VERB_ACTIONS).filter(|&i| mask.verb_ok[i]).map(|i| i as u8).collect();
            let mv = legal_m[rng.range_usize(legal_m.len())];
            let vb = legal_v[rng.range_usize(legal_v.len())];
            let r = env.step(PolicyAction::new(mv, VerbAction::from_u8(vb)));
            mask = r.mask;
            if r.done {
                if matches!(r.outcome, Outcome::Won | Outcome::Escaped) {
                    if !trivial_single(sid) {
                        won_ids.push(sid);
                        if env.player.hits_taken <= 2 {
                            clean_wins += 1;
                        }
                    }
                    if hard_tactical(sid) {
                        hard_wins += 1;
                        hard_won_ids.push(sid);
                    }
                }
                break;
            }
        }
        if !trivial_single(sid) {
            total += 1;
            ret_sum += env.cum_reward;
        }
        if hard_tactical(sid) {
            hard_total += 1;
        }
    }
    let clean_wr = (clean_wins as f32) / (total as f32);
    let hard_wr = (hard_wins as f32) / (hard_total as f32);
    let mean_ret = ret_sum / (total as f32);
    assert!(
        clean_wr < 0.05,
        "Truth Gate #5 ALARM: Random policy achieved {clean_wins}/{total} ({:.1}%) clean (<=2h) wins >= 5%! all_won={won_ids:?}",
        clean_wr * 100.0
    );
    assert!(
        hard_wr < 0.05,
        "Truth Gate #5 ALARM: Random policy won {hard_wins}/{hard_total} ({:.1}%) >= 5% on hard tactical scenarios! hard_won={hard_won_ids:?}",
        hard_wr * 100.0
    );
    assert!(
        mean_ret < -5.0,
        "Truth Gate #5 ALARM: Random policy mean return ({mean_ret:.2}) must stay deeply negative (<-5.0)!"
    );

    // 2. Also verify stratified Stage 2/3 Val tiers (`herds`, `ruins`, `escape`, `gear_loot`) < 5%
    let mut tier_wins = 0usize;
    let mut tier_total = 0usize;
    for (ti, &tier) in ["herds", "ruins", "escape", "gear_loot"].iter().enumerate() {
        let mut tcfg = SimConfig::default();
        tcfg.scenario_filter = Some(tier.to_string());
        tcfg.randomize = false;
        tcfg.heal_allowed_override = Some(false);
        tcfg.latency = LatencyConfig::eval_default();
        tcfg.max_ticks = 60 * TICK_RATE_HZ;
        for k in 0..10u64 {
            let seed = 1_100_000 + (ti as u64) * 1000 + k;
            let mut env = CombatEnv::new(Arc::clone(&bank), tcfg.clone(), seed);
            let mut mask = env.action_mask();
            for _ in 0..600 {
                let legal_m: Vec<u8> = (0..MOVE_ACTIONS).filter(|&i| mask.move_ok[i]).map(|i| i as u8).collect();
                let legal_v: Vec<u8> = (0..VERB_ACTIONS).filter(|&i| mask.verb_ok[i]).map(|i| i as u8).collect();
                let mv = legal_m[rng.range_usize(legal_m.len())];
                let vb = legal_v[rng.range_usize(legal_v.len())];
                let r = env.step(PolicyAction::new(mv, VerbAction::from_u8(vb)));
                mask = r.mask;
                if r.done {
                    if matches!(r.outcome, Outcome::Won | Outcome::Escaped) && env.player.hits_taken <= 2 {
                        tier_wins += 1;
                    }
                    break;
                }
            }
            tier_total += 1;
        }
    }
    let tier_wr = (tier_wins as f32) / (tier_total as f32);
    assert!(
        tier_wr < 0.05,
        "Truth Gate #5 ALARM: Random won {tier_wins}/{tier_total} ({:.1}%) >= 5% on Val Stage 2/3 tiers!",
        tier_wr * 100.0
    );
}

// ===========================================================================
// Truth Gate #6 — Terminal-Once, alive_mask, Determinism, Tick-Equiv & Multi-Thread Parity
// ===========================================================================
#[test]
fn truth_gate_6_terminal_once_fuzz_determinism_and_multithread_parity() {
    let bank = test_bank();

    // 1. Terminal fires strictly ONCE & post-terminal masks are all-0
    let mut cfg = SimConfig::default();
    cfg.scenario_id = Some(0);
    cfg.arena_index = Some(0);
    cfg.latency = LatencyConfig::zero();
    cfg.max_ticks = 9; // 3 steps -> timeout!
    let mut env = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 1);
    let mut done_count = 0usize;
    for _ in 0..10 {
        let r = env.step(PolicyAction::HOLD);
        if r.done {
            done_count += 1;
            assert!(r.reward < -4.0);
        } else if done_count > 0 {
            assert_eq!(r.reward, 0.0, "Post-terminal reward must be 0.0!");
            assert!(!r.mask.alive);
            assert!(r.mask.move_ok.iter().all(|&b| !b));
            assert!(r.mask.verb_ok.iter().all(|&b| !b));
        }
    }
    assert_eq!(done_count, 1, "Terminal done flag MUST fire strictly ONCE!");

    // 2. Zero NaN / Inf across 15,000 fuzzed steps across all 3 stages
    let mut fuzz_rng = Rng::seed(1337);
    let mut fuzz_cfg = SimConfig::training(3);
    fuzz_cfg.max_ticks = 90 * TICK_RATE_HZ;
    let mut fenv = CombatEnv::new(Arc::clone(&bank), fuzz_cfg, 1);
    let mut ep_seed = 2u64;
    for _ in 0..15_000 {
        let m = fenv.action_mask();
        let mv = (fuzz_rng.range_u32(MOVE_ACTIONS as u32)) as u8;
        let vb = (fuzz_rng.range_u32(VERB_ACTIONS as u32)) as u8;
        let _ = m;
        let r = fenv.step(PolicyAction::new(mv, VerbAction::from_u8(vb)));
        assert!(r.reward.is_finite(), "Non-finite reward!");
        for (i, &v) in r.obs.iter().enumerate() {
            assert!(v.is_finite(), "NaN/Inf in obs[{i}] = {v}!");
        }
        if r.done {
            fenv.reset(ep_seed);
            ep_seed += 1;
        }
    }

    // 3. `step()` vs `3 x step_single_tick()` bit-for-bit equivalence + reset determinism
    let mut eq_cfg = SimConfig::default();
    eq_cfg.scenario_id = Some(46);
    eq_cfg.latency = LatencyConfig::fixed_ms(180.0);
    let mut e1 = CombatEnv::new(Arc::clone(&bank), eq_cfg.clone(), 999);
    let mut e2 = CombatEnv::new(Arc::clone(&bank), eq_cfg, 999);
    let mut b1 = ScriptedBaseline::new();
    let mut b2 = ScriptedBaseline::new();
    for _ in 0..50 {
        let o1 = e1.observe();
        let m1 = e1.action_mask();
        let a1 = b1.act(&o1, &m1.move_ok, &m1.verb_ok);
        let o2 = e2.observe();
        let m2 = e2.action_mask();
        let a2 = b2.act(&o2, &m2.move_ok, &m2.verb_ok);
        assert_eq!(a1, a2);
        e1.step(a1);
        e2.step(a2);
        assert_eq!(e1.state_hash(), e2.state_hash());
    }

    // 4. Multi-thread `CombatPool` (`num_threads=1` vs `num_threads=4`) BIT-FOR-BIT identical!
    let n = 16usize;
    let cfg_json = br#"{"stage":3,"auto_reset":true,"randomize":true,"rtt_mean_ms":185.0}"#;
    unsafe {
        let p1 = combat_pool_create(cfg_json.as_ptr(), cfg_json.len(), std::ptr::null(), 0, n, 1);
        let p4 = combat_pool_create(cfg_json.as_ptr(), cfg_json.len(), std::ptr::null(), 0, n, 4);
        assert!(!p1.is_null() && !p4.is_null());

        let seeds: Vec<u64> = (100..100 + n as u64).collect();
        let mut obs1 = vec![0.0f32; n * OBS_DIM];
        let mut obs4 = vec![0.0f32; n * OBS_DIM];
        let mut mm1 = vec![0u8; n * MOVE_ACTIONS];
        let mut mm4 = vec![0u8; n * MOVE_ACTIONS];
        let mut vm1 = vec![0u8; n * VERB_ACTIONS];
        let mut vm4 = vec![0u8; n * VERB_ACTIONS];
        let mut rew1 = vec![0.0f32; n];
        let mut rew4 = vec![0.0f32; n];
        let mut done1 = vec![0u8; n];
        let mut done4 = vec![0u8; n];
        let mut info1 = vec![StepInfo::default(); n];
        let mut info4 = vec![StepInfo::default(); n];
        let mut mv = vec![0u8; n];
        let mut vb = vec![0u8; n];

        assert_eq!(combat_pool_reset(p1, seeds.as_ptr(), obs1.as_mut_ptr(), mm1.as_mut_ptr(), vm1.as_mut_ptr()), 0);
        assert_eq!(combat_pool_reset(p4, seeds.as_ptr(), obs4.as_mut_ptr(), mm4.as_mut_ptr(), vm4.as_mut_ptr()), 0);
        assert_eq!(obs1, obs4);
        assert_eq!(mm1, mm4);
        assert_eq!(vm1, vm4);

        for _ in 0..40 {
            assert_eq!(combat_baseline_act(p1, mv.as_mut_ptr(), vb.as_mut_ptr()), 0);
            assert_eq!(
                combat_pool_step(p1, mv.as_ptr(), vb.as_ptr(), obs1.as_mut_ptr(), mm1.as_mut_ptr(), vm1.as_mut_ptr(), rew1.as_mut_ptr(), done1.as_mut_ptr(), info1.as_mut_ptr()),
                0
            );
            assert_eq!(
                combat_pool_step(p4, mv.as_ptr(), vb.as_ptr(), obs4.as_mut_ptr(), mm4.as_mut_ptr(), vm4.as_mut_ptr(), rew4.as_mut_ptr(), done4.as_mut_ptr(), info4.as_mut_ptr()),
                0
            );
            assert_eq!(obs1, obs4, "1-thread vs 4-thread obs divergence!");
            assert_eq!(rew1, rew4, "1-thread vs 4-thread reward divergence!");
            assert_eq!(done1, done4);
            assert_eq!(vm1, vm4);
        }

        combat_pool_destroy(p1);
        combat_pool_destroy(p4);
    }
}

// ===========================================================================
// Truth Gate #7 & #8 — ABI Dims, Schema Hash, `DSTCA001` Real Bank & Replay JSON
// ===========================================================================
#[test]
fn truth_gate_7_and_8_abi_hashes_real_arena_bank_and_replay_export() {
    assert_eq!(std::mem::size_of::<StepInfo>(), 64);
    assert_eq!(SCENARIO_COUNT, 87);
    let mut dims = AbiDims {
        obs_dim: 0,
        move_actions: 0,
        verb_actions: 0,
        num_species: 0,
        num_hazard_kinds: 0,
        num_unified_anims: 0,
    };
    unsafe { combat_abi_dims(&mut dims) };
    assert_eq!(dims.obs_dim, 965);
    assert_eq!(dims.move_actions, 17);
    assert_eq!(dims.verb_actions, 44);
    assert_eq!(dims.num_species, 43);
    assert_eq!(dims.num_hazard_kinds, 18);
    assert_eq!(dims.num_unified_anims, 10);
    assert_ne!(combat_schema_hash(), 0);
    assert_ne!(combat_engine_fingerprint(), 0);
    assert_eq!(combat_schema_hash(), OBS_SCHEMA_HASH);
    assert_eq!(combat_engine_fingerprint(), ENGINE_FINGERPRINT);

    // Load real `.local/combat_arenas/{train,val,test}.bin` if present in repo!
    for &(split, exp_arenas) in &[("train", 3206usize), ("val", 673), ("test", 673)] {
        let p = Path::new("../../.local/combat_arenas").join(format!("{split}.bin"));
        if p.exists() {
            let bank = ArenaBank::from_file(&p)
                .unwrap_or_else(|e| panic!("Failed to load real DSTCA001 {split}.bin: {e}"));
            assert_eq!(bank.arenas.len(), exp_arenas, "Arena count mismatch in {split}.bin");
            // Verify zero-NaN ray sensor on first & last arena
            let arc_bank = Arc::new(bank);
            for &idx in &[0usize, exp_arenas - 1] {
                let a = ArenaState::new(Arc::clone(&arc_bank), idx, false);
                let sp = a.spawns()[0];
                let rays = a.compute_rays16(sp.x, sp.z, 0.0, false, &[]);
                for r in &rays {
                    for &v in r {
                        assert!(v.is_finite() && (0.0..=1.0).contains(&v));
                    }
                }
            }
        }
    }

    // Export replay JSON via `SimReplay` & FFI `combat_export_replay_json`, parse with `json::parse`!
    let bank = test_bank();
    let mut cfg = SimConfig::default();
    cfg.scenario_id = Some(46); // bishop + knight
    let mut env = CombatEnv::new(bank, cfg, 7);
    let mut rep = SimReplay::start("truth_gate_replay", &env);
    let mut bot = ScriptedBaseline::new();
    for _ in 0..10 {
        let o = env.observe();
        let m = env.action_mask();
        let act = bot.act(&o, &m.move_ok, &m.verb_ok);
        let res = env.step(act);
        rep.capture_frame(&env, act, res.reward);
    }
    let jtext = rep.to_json();
    let parsed = json::parse(&jtext).expect("SimReplay JSON must be valid RFC-8259 JSON!");
    assert_eq!(parsed.get_str("format"), Some("dst_combat_sim_replay"));
    assert_eq!(parsed.get_str("schema_version"), Some("combat_v2"));
    assert!(parsed.get("arena").is_some());
    assert_eq!(parsed.get("frames").and_then(|v| v.as_array()).map(|a| a.len()), Some(10));

    // Also test FFI `combat_export_replay_json` round-trip into temp path
    let tmp_path = std::env::temp_dir().join("dst_combat_sim_ffi_replay_test.json");
    let cfg_s = br#"{"stage":2,"auto_reset":false,"scenario_id":46}"#;
    unsafe {
        let pool = combat_pool_create(cfg_s.as_ptr(), cfg_s.len(), std::ptr::null(), 0, 1, 1);
        assert!(!pool.is_null());
        let seed = 42u64;
        let mut obs = [0.0f32; OBS_DIM];
        let mut mm = [0u8; MOVE_ACTIONS];
        let mut vm = [0u8; VERB_ACTIONS];
        let mut rew = 0.0f32;
        let mut done = 0u8;
        let mut info = StepInfo::default();
        assert_eq!(combat_pool_reset(pool, &seed, obs.as_mut_ptr(), mm.as_mut_ptr(), vm.as_mut_ptr()), 0);
        for _ in 0..5 {
            let mut mv = 0u8;
            let mut vb = 0u8;
            assert_eq!(combat_baseline_act(pool, &mut mv, &mut vb), 0);
            assert_eq!(combat_pool_step(pool, &mv, &vb, obs.as_mut_ptr(), mm.as_mut_ptr(), vm.as_mut_ptr(), &mut rew, &mut done, &mut info), 0);
        }
        let p_str = tmp_path.to_str().unwrap();
        assert_eq!(combat_export_replay_json(pool, 0, p_str.as_ptr(), p_str.len()), 0);
        combat_pool_destroy(pool);
    }
    let raw_ffi = std::fs::read_to_string(&tmp_path).expect("FFI exported replay must exist");
    let parsed_ffi = json::parse(&raw_ffi).expect("FFI exported replay must parse cleanly");
    assert_eq!(parsed_ffi.get_str("format"), Some("dst_combat_sim_replay"));
    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn truth_gate_1b_scenario_trial_alignment() {
    let bank = test_bank();
    assert_eq!(SCENARIO_COUNT, 87);
    assert_eq!(obs_schema_hash(), OBS_SCHEMA_HASH);
    println!(
        "REV8_HASHES: OBS_SCHEMA_HASH=0x{:016x} ENGINE_FINGERPRINT=0x{:016x}",
        obs_schema_hash(),
        engine_fingerprint()
    );

    // 1. SCEN-02: `s2_beefalo_pair_day` (43) & `s2_beefalo_pair_dusk_night` (44)
    let mut cfg = SimConfig::default();
    cfg.arena_index = Some(0);
    cfg.scenario_id = Some(43);
    let e43 = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 1);
    assert_eq!(e43.mobs.len(), 2);
    assert!(e43.mobs[0].is_goal_target && e43.mobs[1].is_goal_target, "SCEN-02: both beefalo must be goal targets (2-kill win)!");
    let sep43 = (e43.mobs[0].x - e43.mobs[1].x).hypot(e43.mobs[0].z - e43.mobs[1].z);
    assert!(sep43 >= 9.0 && sep43 <= 14.0, "SCEN-02: live beefalo_pair spacing ~12u, got {sep43}");
    assert!(e43.player.body_durability() > 0.0 && e43.player.head_durability() == 0.0);

    cfg.scenario_id = Some(44);
    let mut e44 = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 2);
    assert_eq!(e44.mobs.len(), 2);
    assert!(e44.mobs[0].is_goal_target && e44.mobs[1].is_goal_target);
    assert!(!e44.player.has_lantern_carried, "SCEN-02: live beefalo_pair_dusk has NO lantern!");
    assert_eq!(e44.player.torch_cnt(), 1);
    assert_eq!(e44.player.twigs_cnt, 2);
    assert_eq!(e44.player.grass_cnt, 2);
    assert_eq!(e44.arena.night_start_tick, Some(9 * TICK_RATE_HZ as u64));
    assert_eq!(e44.arena.extra_lights.len(), 1, "SCEN-02: lit campfire must be placed in extra_lights!");
    let (fx, fz, fr, _) = e44.arena.extra_lights[0];
    let fd = (e44.player.x - fx).hypot(e44.player.z - fz);
    assert!((fd - 4.0).abs() <= 1.0 && (fr - 5.0).abs() < 1e-3, "SCEN-02: campfire 4u away with r=5.0, got d={fd} r={fr}");
    let obs44 = e44.observe();
    let mut saw_campfire_tok = false;
    for h in 0..MAX_HAZARDS {
        let b = OFF_HAZARDS + h * HAZARD_FEAT_DIM;
        if obs44[b] > 0.5 && obs44[b + 1].round() as u8 == HazardKind::CampfireOrAmbientLight as u8 {
            saw_campfire_tok = true;
            break;
        }
    }
    assert!(saw_campfire_tok, "SCEN-02: extra_lights campfire MUST emit CampfireOrAmbientLight obs token!");

    // Randomized 44 includes occasional carried-lantern variant alongside campfire dusk
    let mut cfg_r = SimConfig::default();
    cfg_r.randomize = true;
    cfg_r.scenario_id = Some(44);
    let mut saw_campfire = false;
    let mut saw_lantern = false;
    for s in 1..=30u64 {
        let e = CombatEnv::new(Arc::clone(&bank), cfg_r.clone(), s);
        if !e.arena.extra_lights.is_empty() && !e.player.has_lantern_carried {
            saw_campfire = true;
        }
        if e.player.has_lantern_carried {
            saw_lantern = true;
        }
    }
    assert!(saw_campfire && saw_lantern, "SCEN-02: randomized 44 must mix campfire dusk and lantern variants!");

    // 2. SCEN-03: `s2_clockwork_pair_bishop_knight` (46) & `s2_clockwork_trio_2axe` (48)
    cfg.scenario_id = Some(46);
    let e46 = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 3);
    assert_eq!(e46.player.hands, WeaponKind::Axe);
    assert!(e46.player.body_durability() > 0.0 && e46.player.head_durability() == 0.0);
    assert_eq!(e46.player.panflute_uses, 0);
    assert!(!e46.goal.heal_allowed);

    cfg.scenario_id = Some(48);
    let e48 = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 4);
    assert_eq!(e48.player.hands, WeaponKind::Axe);
    assert_eq!(e48.player.spare_weapons.len(), 1);
    assert!(e48.player.body_durability() > 0.0 && e48.player.head_durability() == 0.0);
    assert_eq!(e48.player.spare_head_cnt(), 0);
    assert_eq!(e48.player.spare_body_cnt(), 0);
    assert_eq!(e48.player.panflute_uses, 0);
    assert!(!e48.goal.heal_allowed);
    let d_bishop = (e48.player.x - e48.mobs[0].x).hypot(e48.player.z - e48.mobs[0].z);
    let d_rook = (e48.player.x - e48.mobs[2].x).hypot(e48.player.z - e48.mobs[2].z);
    assert!(d_rook >= d_bishop + 2.5, "SCEN-03: Rook must spawn +6u behind Bishop/Knight (d_b={d_bishop}, d_r={d_rook})");

    // 3. SCEN-04: `s2_shadow_pair` (49) & `s2_shadow_trio` (50)
    cfg.scenario_id = Some(49);
    let e49 = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 5);
    assert_eq!(e49.player.sanity, 0.0);
    assert!(e49.player.body_durability() > 0.0 && e49.player.head_durability() == 0.0);

    cfg.scenario_id = Some(50);
    cfg.arena_index = None;
    let e50 = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 6);
    assert_eq!(e50.player.sanity, 0.0);
    assert!(!e50.arena.needs_light);
    assert_eq!(e50.mobs.iter().filter(|m| m.species == SpeciesId::CrawlingHorror).count(), 2);
    assert_eq!(e50.mobs.iter().filter(|m| m.species == SpeciesId::Terrorbeak).count(), 1);
    cfg_r.scenario_id = Some(50);
    let mut saw_surf_50 = false;
    let mut saw_ruins_50 = false;
    for s in 1..=30u64 {
        let e = CombatEnv::new(Arc::clone(&bank), cfg_r.clone(), s);
        if e.mobs.iter().any(|m| m.species == SpeciesId::RuinsNightmare) {
            saw_ruins_50 = true;
        }
        if e.mobs.iter().any(|m| m.species == SpeciesId::CrawlingHorror) && !e.arena.needs_light {
            saw_surf_50 = true;
        }
    }
    assert!(saw_surf_50 && saw_ruins_50, "SCEN-04: randomized 50 must mix surface shadow trio and caves ruins trio!");

    // 4. SCEN-05: `s3_hound_wave_4` (60) & `s3_depthworm_wave_2` (62)
    cfg.scenario_id = Some(60);
    let e60 = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 7);
    assert_eq!(e60.mobs.len(), 4, "SCEN-05: Val hound_wave must spawn 4 hounds simultaneously!");
    assert!(e60.pending_waves.is_empty());
    assert!(e60.player.body_durability() > 0.0 && e60.player.head_durability() == 0.0);
    assert!(!e60.goal.heal_allowed);

    cfg.scenario_id = Some(62);
    let e62 = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 8);
    assert_eq!(e62.mobs.len(), 3, "SCEN-05: Val worm_wave must spawn 3 worms simultaneously!");
    assert!(e62.pending_waves.is_empty());
    assert!(e62.player.body_durability() > 0.0 && e62.player.head_durability() == 0.0);
    assert!(!e62.goal.heal_allowed);

    // 5. SCEN-06: `s2_evade_and_escape_ruins` (59)
    cfg.scenario_id = Some(59);
    let e59 = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 9);
    assert!(!e59.arena.needs_light, "SCEN-06: Val evade_ruins must run in surface daylight!");
    assert_eq!(e59.player.panflute_uses, 0);
    assert!(!e59.goal.heal_allowed);
    assert!(e59.player.body_durability() > 0.0 && e59.player.head_durability() == 0.0);
    cfg_r.scenario_id = Some(59);
    let mut saw_day_59 = false;
    let mut saw_cave_59 = false;
    for s in 1..=30u64 {
        let e = CombatEnv::new(Arc::clone(&bank), cfg_r.clone(), s);
        if e.arena.needs_light {
            saw_cave_59 = true;
        } else {
            saw_day_59 = true;
        }
    }
    assert!(saw_day_59 && saw_cave_59, "SCEN-06: randomized 59 must mix surface daylight and cave dark variants!");

    // 6. SCEN-07: Randomized Stage 2/3 mixes ~60% early-game single-armor no-heal & ~40% survival kit!
    let mut single_armor_cnt = 0usize;
    let mut double_armor_cnt = 0usize;
    for s in 1..=120u64 {
        let mut cr = SimConfig::default();
        cr.randomize = true;
        cr.scenario_id = Some(46 + ((s as u32) % 20)); // Mix across Stage 2 & 3
        let e = CombatEnv::new(Arc::clone(&bank), cr, s * 17);
        let has_head = e.player.head_durability() > 0.0;
        let has_body = e.player.body_durability() > 0.0;
        if has_head ^ has_body {
            single_armor_cnt += 1;
        } else if has_head && has_body {
            double_armor_cnt += 1;
        }
    }
    assert!(
        single_armor_cnt >= 45 && double_armor_cnt >= 20,
        "SCEN-07: expected ~60/40 single vs double armor split, got single={single_armor_cnt} double={double_armor_cnt}"
    );

    // 7. SCEN-08: Randomized coverage for `bee_group`, `bunnyman_pair` (no meat), and same-species clockworks
    let mut saw_bee_group = false;
    let mut saw_bunny_no_meat = false;
    let mut saw_same_cw = false;
    for s in 1..=50u64 {
        let mut c57 = SimConfig::default();
        c57.randomize = true;
        c57.scenario_id = Some(57);
        let e57 = CombatEnv::new(Arc::clone(&bank), c57, s);
        if e57.mobs.iter().any(|m| m.species == SpeciesId::Killerbee) {
            saw_bee_group = true;
        }
        let mut c52 = SimConfig::default();
        c52.randomize = true;
        c52.scenario_id = Some(52);
        let e52 = CombatEnv::new(Arc::clone(&bank), c52, s);
        if !e52.player.carrying_meat() && e52.mobs.len() == 2 && e52.mobs[0].targeting_player() {
            saw_bunny_no_meat = true;
        }
        let mut c46 = SimConfig::default();
        c46.randomize = true;
        c46.scenario_id = Some(46);
        let e46r = CombatEnv::new(Arc::clone(&bank), c46, s);
        if e46r.mobs[0].species == e46r.mobs[1].species {
            saw_same_cw = true;
        }
    }
    assert!(saw_bee_group && saw_bunny_no_meat && saw_same_cw, "SCEN-08 randomized coverage missing: bee={saw_bee_group} bunny={saw_bunny_no_meat} cw={saw_same_cw}");

    // 8. `SIM_SEMANTICS_REV = 5` Codex §6 regressions:
    // (a) Post-move horn pincer crossing `1.91u -> 1.46u` clashes BEFORE hitting Wilson & invalidates partner
    let mut cfg_z = SimConfig::default();
    cfg_z.arena_index = Some(0);
    cfg_z.latency = LatencyConfig::zero();
    cfg_z.scenario_id = Some(SpeciesId::RuinsNightmare as u32);
    let mut eh = CombatEnv::new(Arc::clone(&bank), cfg_z.clone(), 501);
    eh.player.x = 0.0;
    eh.player.z = 0.0;
    eh.player.hp = 150.0;
    eh.mobs[0].x = 20.0;
    eh.mobs[0].z = 20.0;
    eh.hazards.spawn_ruinsnightmare_pincers(eh.mobs[0].id, 0.0, 0.0, &mut eh.rng);
    let dx0 = -eh.hazards.horn_pincers[0].dir_x;
    let dz0 = -eh.hazards.horn_pincers[0].dir_z;
    eh.hazards.horn_pincers[0].elapsed = 0.7; // full 13.5 u/s = 0.45u/tick -> crosses 1.91 -> 1.46 < 1.732!
    eh.hazards.horn_pincers[0].x = dx0 * 1.91;
    eh.hazards.horn_pincers[0].z = dz0 * 1.91;
    eh.hazards.horn_pincers[1].elapsed = 0.7;
    eh.hazards.horn_pincers[1].x = -dx0 * 1.91;
    eh.hazards.horn_pincers[1].z = -dz0 * 1.91;
    eh.step_single_tick();
    assert_eq!(eh.player.hp, 150.0, "rev5 CX-08: post-move crossing 1.91->1.46 MUST clash without hitting Wilson!");
    assert_eq!(eh.hazards.horn_pincers.len(), 1, "rev5 CX-08: partner horn MUST be removed immediately on clash!");
    assert!(eh.hazards.horn_pincers[0].clashing);

    // (b) Overkill damage clamp (`prev_hp - hp`), houndfire >0.5s pulse gap reset, frozen self[59] == 1.0
    cfg_z.scenario_id = Some(0);
    let mut eo = CombatEnv::new(Arc::clone(&bank), cfg_z.clone(), 502);
    eo.mobs[0].hp = 1.0;
    let (actual_d, died, _) = eo.mobs[0].take_hit_at(
        eo.tick, 34.0, true, false, false, eo.player.x, eo.player.z, 1.0,
        &eo.arena, &mut eo.hazards, &mut eo.rng,
    );
    assert!(died && (actual_d - 1.0).abs() < 1e-4, "rev5 §6: overkill clamp must return 1.0, got {actual_d}");
    eo.player.hp = 150.0;
    let _ = eo.player.apply_fire_pulse(10, 5.0);
    let _ = eo.player.apply_fire_pulse(25, 5.0); // 15t == 0.5s <= timeout
    let d_after_gap = eo.player.apply_fire_pulse(46, 5.0); // 21t > 0.5s timeout -> MUST reset exposure!
    assert_eq!(d_after_gap, 0.0, "rev5 §6: fire pulse after >0.5s gap MUST reset exposure gate!");
    assert!((eo.player.fire_exposure_secs).abs() < 1e-4);
    eo.player.chill_rem = 0.0;
    eo.player.frozen_ticks = 90;
    let obs_frz = eo.observe();
    assert_eq!(obs_frz[25], 1.0, "combat_v2: self[25] (chilled_or_cold) MUST be 1.0 while frozen!");

    // (c) Non-goal `MonkeyNormal` bystander masked unattackable (`#55`), while goal `MonkeyNormal` stays attackable
    cfg_z.scenario_id = Some(SpeciesId::MonkeyNormal as u32);
    let mut emk = CombatEnv::new(Arc::clone(&bank), cfg_z.clone(), 503);
    emk.arena.needs_light = false;
    emk.mobs[0].x = emk.player.x + 3.0;
    emk.mobs[0].z = emk.player.z;
    let _ = emk.observe();
    assert!(emk.action_mask().verb_ok[UTILITY_VERBS], "Goal MonkeyNormal stays attackable");
    emk.mobs[0].is_goal_target = false;
    let _ = emk.observe();
    assert!(!emk.action_mask().verb_ok[UTILITY_VERBS], "rev5 #55: non-goal MonkeyNormal must be masked out!");

    // (d) Shadow `HornPincerDisappear` lacks noattack; `TeleportAppear` hit triggers new teleport!
    cfg_z.scenario_id = Some(SpeciesId::RuinsNightmare as u32);
    let mut esh = CombatEnv::new(Arc::clone(&bank), cfg_z.clone(), 504);
    esh.mobs[0].enter_state(MobState::HornPincerDisappear, 14);
    assert!(!esh.mobs[0].is_noattack_tag, "rev5 §6: HornPincerDisappear carries {{busy,hit}}, NOT noattack!");
    esh.mobs[0].enter_state(MobState::TeleportAppear, 15);
    let _ = esh.mobs[0].take_hit_at(
        esh.tick, 20.0, true, false, false, esh.player.x, esh.player.z, 1.0,
        &esh.arena, &mut esh.hazards, &mut esh.rng,
    );
    assert!(
        matches!(esh.mobs[0].state, MobState::TeleportDisappear | MobState::HornPincerDisappear),
        "rev5 §6: hitting shadow during TeleportAppear MUST trigger teleport/pincer reaction!"
    );

    // (e) `EngageTarget` does NOT win while a non-goal bystander is actively targeting Wilson!
    cfg_z.scenario_id = Some(39); // s1_engage_target_bystanders
    let mut e39 = CombatEnv::new(Arc::clone(&bank), cfg_z, 505);
    e39.mobs[0].hp = 0.0;
    e39.mobs[0].enter_state(MobState::Dead, 30);
    e39.mobs[1].target = MobTarget::Player; // Aggroed bystander chasing Wilson!
    e39.step_single_tick();
    assert!(!e39.done, "rev5 CX-25: EngageTarget MUST NOT win while an aggroed bystander is chasing Wilson!");
    e39.mobs[1].target = MobTarget::None;
    e39.step_single_tick();
    assert!(e39.done && e39.outcome == Outcome::Won, "EngageTarget wins once goal dead and bystanders disengaged!");
}

// ===========================================================================
// `SIM_SEMANTICS_REV = 6` Truth Gate — Ruins Pan Flute Wake, Horizon Parity,
// Void-Corner Melee Slide, Codex #148 Fixes, and Baseline v5 Verification
// ===========================================================================
#[test]
fn truth_gate_rev6_parity_horizon_void_and_baseline() {
    let bank = test_bank();
    assert!(SIM_SEMANTICS_REV >= 6);
    assert_eq!(obs_schema_hash(), OBS_SCHEMA_HASH);
    println!(
        "REV6_HASHES: OBS_SCHEMA_HASH=0x{:016x} ENGINE_FINGERPRINT=0x{:016x}",
        obs_schema_hash(),
        engine_fingerprint()
    );

    // (a) Ruins Pan Flute wake (`<= 25s` for all Caves/Ruins chess, monkeys, spiders, slurper >=5u from home!)
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(3); // fallback Ruins Room (`shard == 1`, `is_cave == true`)
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(66); // Ruins room: BishopNightmare, RookNightmare, MonkeyNightmare, RuinsNightmare, Slurper
        let mut env = CombatEnv::new(Arc::clone(&bank), cfg, 601);
        assert!(env.arena.is_cave && env.arena.needs_light && !env.arena.cave_is_day);
        env.player.x = 0.0;
        env.player.z = 0.0;
        env.player.hp = 150.0;
        env.player.body_armor = Some(ArmorPiece::full(ArmorKind::ArmorWood));
        env.player.head_armor = Some(ArmorPiece::full(ArmorKind::FootballHat));
        // Add a KnightNightmare too so all 3 nightmare clockworks + nightmare monkey + slurper are verified!
        env.mobs.push(Mob::spawn(
            9801,
            SpeciesId::KnightNightmare,
            6.0,
            0.0,
            true,
            false,
            &mut env.rng,
        ));
        // Move every sleepable mob close to Wilson & displace Slurper >= 6u from home, then apply Pan Flute!
        for (i, m) in env.mobs.iter_mut().enumerate() {
            if m.species.is_panflute_immune() {
                m.hp = 0.0;
                m.enter_state(MobState::Dead, 30);
                continue;
            }
            m.home_x = -12.0;
            m.home_z = -12.0;
            m.x = 4.0 + (i as f32) * 0.5;
            m.z = 0.0;
            assert!(
                m.apply_panflute(&mut env.hazards),
                "rev6: {:?} must sleep on Pan Flute!",
                m.species
            );
        }
        // Advance 25 seconds (750 ticks): EVERY Ruins clockwork, nightmare monkey, and displaced slurper MUST wake!
        for _ in 0..(25 * TICK_RATE_HZ) {
            env.player.hp = 150.0; // keep alive while testing wake timer
            env.player.dark_timer = 0.0;
            env.step_single_tick();
        }
        for m in &env.mobs {
            if !m.alive() {
                continue;
            }
            assert!(
                !matches!(m.state, MobState::SleepPre | MobState::Sleeping),
                "rev6: Ruins {:?} stayed asleep past 25s (infinite sleep bug!), state={:?}",
                m.species,
                m.state
            );
        }
    }

    // (b) `max_steps = 0` and `max_steps = null` preserve full `240s`/`260s` scenario budgets!
    {
        let mut cfg_zero = SimConfig::default();
        cfg_zero.max_ticks = 5400; // simulate previously set 180s cap
        cfg_zero
            .apply_json(r#"{"scenario_id": 48, "max_steps": 0}"#)
            .unwrap();
        assert_eq!(cfg_zero.max_ticks, 0, "rev6: max_steps=0 must reset max_ticks to 0!");
        let e48_z = CombatEnv::new(Arc::clone(&bank), cfg_zero, 602);
        assert_eq!(e48_z.goal.max_ticks, 260 * TICK_RATE_HZ);

        let mut cfg_null = SimConfig::default();
        cfg_null.max_ticks = 5400;
        cfg_null
            .apply_json(r#"{"scenario_id": 43, "max_steps": null}"#)
            .unwrap();
        assert_eq!(cfg_null.max_ticks, 0, "rev6: max_steps=null must reset max_ticks to 0!");
        let e43_n = CombatEnv::new(Arc::clone(&bank), cfg_null, 603);
        assert_eq!(e43_n.goal.max_ticks, 240 * TICK_RATE_HZ);

        // Step a `260s` scenario past step 1800 (to step 1850) and verify it does NOT timeout at 1800!
        let mut cfg_long = SimConfig::default();
        cfg_long.scenario_id = Some(48);
        cfg_long.arena_index = Some(0);
        cfg_long.max_ticks = 0;
        let mut e_long = CombatEnv::new(Arc::clone(&bank), cfg_long, 604);
        for m in &mut e_long.mobs {
            m.x = 24.0;
            m.z = 24.0;
            m.target = MobTarget::None;
        }
        e_long.player.x = -20.0;
        e_long.player.z = -20.0;
        for _ in 0..1850 {
            let _ = e_long.step(PolicyAction::HOLD);
            assert!(!e_long.done, "rev6: 260s scenario must NOT terminate at/before step 1850!");
        }
        assert!(e_long.tick >= 1850 * TICKS_PER_ACTION as u64);
    }

    // (c) Void-corner melee (`1.0u` probe + corner slide, AND void-hovering shadow stays attackable!)
    {
        // Build custom L-corner arena: quadrant `x >= 0 && z >= 0` is void, all other cells in `[-20, 20]` passable!
        let mut grid = [0u64; 64];
        for iz in 12..52 {
            let wz = (iz as f32) - 31.5;
            for ix in 12..52 {
                let wx = (ix as f32) - 31.5;
                if !(wx >= 0.0 && wz >= 0.0) {
                    grid[iz] |= 1u64 << ix;
                }
            }
        }
        let rec = ArenaRecord {
            id: 99,
            split: 0,
            shard: 1,
            source: 2,
            archetype: ARCH_CAVES_LABYRINTH_BRIDGE,
            size_u: 64.0,
            grid_res: 1.0,
            origin_x: -32.0,
            origin_z: -32.0,
            passable_frac: 0.75,
            source_world_id: 0,
            obs_off: 0,
            obs_cnt: 0,
            light_off: 0,
            light_cnt: 0,
            web_off: 0,
            web_cnt: 0,
            spawn_off: 0,
            spawn_cnt: 0,
            passable_grid: grid,
            road_grid: [0u64; 64],
            web_grid: [0u64; 64],
        };
        let mut by_arch: [Vec<usize>; 15] = Default::default();
        by_arch[ARCH_CAVES_LABYRINTH_BRIDGE as usize].push(0);
        let corner_bank = Arc::new(ArenaBank {
            split: 0,
            arenas: vec![rec],
            obstacles: Vec::new(),
            lights: Vec::new(),
            webs: Vec::new(),
            spawns: vec![SpawnRec {
                x: -4.0,
                z: -4.0,
                clearance: 4.0,
                role: 0,
                flags: 0,
                reserved: 0,
            }],
            by_archetype: by_arch,
            surface_indices: Vec::new(),
            cave_indices: vec![0],
        });

        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(SpeciesId::Beefalo as u32);
        let mut env = CombatEnv::new(corner_bank, cfg, 605);
        env.arena.needs_light = false;
        env.player.x = 0.85;
        env.player.z = -0.35;
        env.mobs[0].x = -0.35;
        env.mobs[0].z = 0.85;
        env.mobs[0].target = MobTarget::None;
        env.mobs[0].set_atk_cd(99.0);
        let hp0 = env.mobs[0].hp;
        // Direct 1.0u probe from (0.85, -0.35) toward (-0.35, 0.85) crosses into void quadrant (0.14, 0.36)!
        assert!(
            !melee_void_ok(&env.arena, env.player.x, env.player.z, env.mobs[0].x, env.mobs[0].z),
            "rev6: 1.0u probe across L-corner void notch must be false!"
        );
        // Meanwhile a void-hovering shadow at (2.0, 2.0) MUST stay attackable (`!is_passable(mx, mz) => true`)!
        assert!(
            melee_void_ok(&env.arena, env.player.x, env.player.z, 2.0, 2.0),
            "rev6: void-hovering mob over impassable void MUST NOT be blocked by 1.0u void probe!"
        );
        // Issue AttackSlot0: Wilson must slide around the void corner instead of freezing & land damage!
        let _ = env.observe();
        env.step(PolicyAction::new(0, VerbAction::AttackSlot0));
        for _ in 0..20 {
            if env.mobs[0].hp < hp0 {
                break;
            }
            env.step(PolicyAction::HOLD);
        }
        assert!(
            env.mobs[0].hp < hp0,
            "rev6: Wilson deadlocked on L-corner void notch instead of corner-sliding to hit! pos=({:.2},{:.2})",
            env.player.x,
            env.player.z
        );
    }

    // (d) Codex `#148` fixes: EngageTarget non-goal latched slurper, DefendOnly/EvadeAndEscape hazard gate,
    //     and MonkeyNormal off-cooldown `fleeing_runaway` hysteresis!
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(39); // EngageTarget with bystanders
        let mut e_sl = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 606);
        e_sl.mobs[0].hp = 0.0;
        e_sl.mobs[0].enter_state(MobState::Dead, 30);
        e_sl.player.slurper_on_head = true; // non-goal slurper latched!
        e_sl.step_single_tick();
        assert!(
            !e_sl.done,
            "rev6 #148: EngageTarget MUST NOT win while non-goal slurper is latched on Wilson's head!"
        );

        // DefendOnly + EvadeAndEscape must wait for imminent active BishopBlastFx on Wilson
        cfg.scenario_id = Some(59); // EvadeAndEscape
        let mut e_ev = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 607);
        e_ev.tick = 15 * TICK_RATE_HZ as u64;
        // Move player +8u along flee_bearing so `rev 7` live-exact `escaped_proj >= 6.0` is met
        e_ev.player.x = e_ev.start_x + e_ev.goal.flee_dx * 8.0;
        e_ev.player.z = e_ev.start_z + e_ev.goal.flee_dz * 8.0;
        for m in &mut e_ev.mobs {
            m.x = e_ev.player.x + 25.0;
            m.z = e_ev.player.z;
            m.target = MobTarget::None;
        }
        e_ev.hazards.spawn_bishop_blast(999, e_ev.player.x + 2.5, e_ev.player.z);
        e_ev.step_single_tick();
        assert!(
            !e_ev.done,
            "rev6 #148: EvadeAndEscape MUST NOT escape while standing inside imminent BishopBlastFx hazard gate!"
        );
        e_ev.hazards.bishop_blasts.clear();
        e_ev.player.electrocute_ticks = 0;
        e_ev.step_single_tick();
        assert!(
            e_ev.done && e_ev.outcome == Outcome::Escaped,
            "rev6 #148: EvadeAndEscape escapes cleanly once hazards & threats are clear!"
        );

        // MonkeyNormal `poop_ammo == 0` off-cooldown retains `fleeing_runaway` hysteresis past 7u..15u!
        cfg.scenario_id = Some(SpeciesId::MonkeyNormal as u32);
        let mut e_mk = CombatEnv::new(Arc::clone(&bank), cfg, 608);
        e_mk.arena.needs_light = false;
        e_mk.player.x = 0.0;
        e_mk.player.z = 0.0;
        e_mk.mobs[0].x = 5.0;
        e_mk.mobs[0].z = 0.0;
        e_mk.mobs[0].target = MobTarget::Player;
        e_mk.mobs[0].poop_ammo = 0;
        e_mk.mobs[0].atk_cd = 0.0;
        e_mk.mobs[0].atk_cd_ticks = 0;
        e_mk.mobs[0].fleeing_runaway = true;
        // Move to `9.0u` (between 7u and 15u) while OFF cooldown: MUST keep fleeing away from Wilson!
        e_mk.mobs[0].x = 9.0;
        let x0 = e_mk.mobs[0].x;
        for _ in 0..10 {
            e_mk.step_single_tick();
        }
        assert!(
            e_mk.mobs[0].fleeing_runaway && e_mk.mobs[0].x > x0 + 0.5,
            "rev6 #148: MonkeyNormal off-CD at 9u MUST keep fleeing_runaway (7..15u hysteresis), x: {x0:.2}->{:.2}",
            e_mk.mobs[0].x
        );
    }

    // (e) `baseline.rs` v5 quality: clean low-damage 1v1 wins on Tallbird, Beefalo, Bishop, Knight,
    //     Rook, Werepig, Frankenpig + reliable multi-mob wins on `43`, `44`, `46` under full horizons!
    {
        for &(sid, name, max_hits) in &[
            (SpeciesId::Tallbird as u32, "tallbird", 3u16),
            (SpeciesId::Beefalo as u32, "beefalo", 1u16),
            (SpeciesId::Knight as u32, "knight", 1u16),
            (SpeciesId::Bishop as u32, "bishop", 1u16),
            (SpeciesId::Rook as u32, "rook", 4u16),
            (SpeciesId::Werepig as u32, "werepig", 3u16),
            (SpeciesId::Frankenpig as u32, "frankenpig", 9u16),
        ] {
            let mut cfg = SimConfig::default();
            cfg.arena_index = Some(0);
            cfg.scenario_id = Some(sid);
            cfg.max_ticks = 0;
            cfg.latency = LatencyConfig::eval_default();
            let mut env = CombatEnv::new(Arc::clone(&bank), cfg, 700 + sid as u64);
            let mut bot = ScriptedBaseline::new();
            while !env.done {
                let o = env.observe();
                let m = env.action_mask();
                let act = bot.act(&o, &m.move_ok, &m.verb_ok);
                env.step(act);
            }
            assert_eq!(
                env.outcome,
                Outcome::Won,
                "rev6 baseline must win 1v1 {name} (got {:?}, hits_taken={})",
                env.outcome,
                env.player.hits_taken
            );
            assert!(
                env.player.hits_taken <= max_hits,
                "rev6 baseline 1v1 {name} must take <= {max_hits} hits (took {})",
                env.player.hits_taken
            );
        }

        for &(sid, name) in &[
            (43u32, "s2_beefalo_pair_day"),
            (44u32, "s2_beefalo_pair_dusk_night"),
            (46u32, "s2_clockwork_pair"),
        ] {
            let mut wins = 0u32;
            for seed in 1..=3u64 {
                let mut cfg = SimConfig::default();
                cfg.arena_index = Some(0);
                cfg.scenario_id = Some(sid);
                cfg.max_ticks = 0;
                cfg.latency = LatencyConfig::eval_default();
                let mut env = CombatEnv::new(Arc::clone(&bank), cfg, 800 + sid as u64 * 10 + seed);
                let mut bot = ScriptedBaseline::new();
                while !env.done {
                    let o = env.observe();
                    let m = env.action_mask();
                    let act = bot.act(&o, &m.move_ok, &m.verb_ok);
                    env.step(act);
                }
                if env.outcome == Outcome::Won {
                    wins += 1;
                }
            }
            assert!(
                wins >= 2,
                "rev6 baseline must win >= 2/3 seeds on {name} (won {wins}/3)"
            );
        }
    }

    // (f) Verify `baseline.rs` fires ALL previously buried survival verbs cleanly when legal!
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(0);

        // 1. EquipBestHeadArmor + EquipBestBodyArmor when worn < 25% & spare available
        let mut e = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 901);
        e.mobs[0].x = e.player.x + 12.0;
        e.player.head_armor = Some(ArmorPiece::new(ArmorKind::FootballHat, 0.15));
        e.player.push_spare_head(ArmorPiece::full(ArmorKind::FootballHat));
        let o = e.observe();
        let m = e.action_mask();
        let mut bot = ScriptedBaseline::new();
        assert_eq!(bot.act(&o, &m.move_ok, &m.verb_ok).verb, VerbAction::EquipBestHeadArmor);

        e.player.head_armor = Some(ArmorPiece::full(ArmorKind::FootballHat));
        e.player.body_armor = Some(ArmorPiece::new(ArmorKind::ArmorWood, 0.15));
        e.player.push_spare_body(ArmorPiece::full(ArmorKind::ArmorWood));
        let o = e.observe();
        let m = e.action_mask();
        assert_eq!(bot.act(&o, &m.move_ok, &m.verb_ok).verb, VerbAction::EquipBestBodyArmor);

        // 2. EquipBestWeapon when unarmed
        e.player.body_armor = Some(ArmorPiece::full(ArmorKind::ArmorWood));
        e.player.hands = WeaponKind::None;
        e.player.has_hambat = false;
        e.player.spear_uses = 0.0;
        e.player.axe_uses = AXE_USES;
        let o = e.observe();
        let m = e.action_mask();
        assert_eq!(bot.act(&o, &m.move_ok, &m.verb_ok).verb, VerbAction::EquipBestWeapon);

        // 3. CraftArmor when head_pct == 0 && spare_head == 0 && safe
        e.player.hands = WeaponKind::Axe;
        e.player.head_armor = None;
        e.player.spare_head.clear();
        e.player.pigskin_cnt = 1;
        e.player.rope_cnt = 1;
        e.player.knows_footballhat = true;
        let o = e.observe();
        let m = e.action_mask();
        assert_eq!(bot.act(&o, &m.move_ok, &m.verb_ok).verb, VerbAction::CraftArmor);

        // 4. CraftTorch when dark, 0 torches, no lantern, safe spacing
        e.player.head_armor = Some(ArmorPiece::full(ArmorKind::FootballHat));
        e.arena.needs_light = true;
        e.player.has_lantern_carried = false;
        e.player.torch_fuels.clear();
        e.player.twigs_cnt = 4;
        e.player.grass_cnt = 4;
        e.player.in_light = true;
        let o = e.observe();
        let m = e.action_mask();
        assert_eq!(bot.act(&o, &m.move_ok, &m.verb_ok).verb, VerbAction::CraftTorch);

        // 5. PickupLantern when dark, ground lantern interactable, nearest mob >= 11u
        e.player.torch_fuels.push(TORCH_FULL_SECS);
        e.player.ground_lantern = Some(GroundLantern {
            id: 5555,
            x: e.player.x + 0.5,
            z: e.player.z,
            lit: true,
            age_secs: 2.0,
        });
        e.player.lantern_fuel = LANTERN_FULL_SECS * 0.5;
        let o = e.observe();
        let m = e.action_mask();
        assert_eq!(bot.act(&o, &m.move_ok, &m.verb_ok).verb, VerbAction::PickupLantern);

        // 6. EatHealMeat when hp < 0.65, no quick heals, heal_allowed, safe spacing
        e.arena.needs_light = false;
        e.player.ground_lantern = None;
        e.goal.heal_allowed = true;
        e.player.hp = WILSON_MAX_HP * 0.55;
        e.player.trailmix_cnt = 0;
        e.player.perogies_cnt = 2;
        let o = e.observe();
        let m = e.action_mask();
        assert_eq!(bot.act(&o, &m.move_ok, &m.verb_ok).verb, VerbAction::EatHealMeat);
    }
}

#[test]
fn truth_gate_rev7_live_parity_fixes() {
    let bank = test_bank();
    println!(
        "REV7_HASHES: OBS_SCHEMA_HASH=0x{:016x} ENGINE_FINGERPRINT=0x{:016x}",
        obs_schema_hash(),
        engine_fingerprint()
    );
    assert_eq!(obs_schema_hash(), OBS_SCHEMA_HASH);
    assert!(SIM_SEMANTICS_REV >= 7);

    // (a) Knight retroactive `2.0s` (`60t`) hit recovery during `ShouldDodge` (`in_atk_cd()`)
    //     + `walk_cycle_tick` reset on entering `Walk`/`Run` + `MobState::Walk` on `RunAway`!
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(SpeciesId::Knight as u32);
        let mut e = CombatEnv::new(Arc::clone(&bank), cfg, 701);
        e.player.x = 0.0;
        e.player.z = 0.0;
        e.mobs[0].x = 2.0;
        e.mobs[0].z = 0.0;
        e.mobs[0].target = MobTarget::Player;
        e.mobs[0].battlecry_cd = 99.0;
        e.mobs[0].set_atk_cd(0.0);
        e.mobs[0].enter_state(MobState::Idle, 0);
        // Hit #1 at tick 10 while OFF cooldown -> flinches into Hit, records `last_hit_tick = 10`
        e.tick = 10;
        let _ = e.mobs[0].take_hit_at(
            e.tick, 27.2, true, false, false, 0.0, 0.0, 1.0, &e.arena, &mut e.hazards, &mut e.rng,
        );
        assert_eq!(e.mobs[0].state, MobState::Hit);
        assert_eq!(e.mobs[0].last_hit_tick, Some(10));
        // Advance 35 ticks (`1.17s` > 0.75s normal recovery, < 2.0s dodge recovery) and enter cooldown RunAway!
        e.mobs[0].enter_state(MobState::Idle, 0);
        e.mobs[0].set_atk_cd(1.8);
        for _ in 0..35 {
            e.step_single_tick();
        }
        assert_eq!(
            e.mobs[0].state,
            MobState::Walk,
            "rev7: Knight cooldown RunAway MUST use MobState::Walk (not Run)!"
        );
        // Hit #2 at ~45 ticks (`35t` after Hit #1 < `60t` retroactive 2.0s dodge recovery!): MUST NOT flinch!
        let st_before = e.mobs[0].state;
        let _ = e.mobs[0].take_hit_at(
            e.tick, 27.2, true, false, false, 0.0, 0.0, 1.0, &e.arena, &mut e.hazards, &mut e.rng,
        );
        assert_eq!(
            e.mobs[0].state, st_before,
            "rev7: Knight in ShouldDodge MUST retroactively enforce 2.0s (60t) super-armor from prior hit!"
        );
        // Advance 30 more ticks (total `65t >= 60t` since Hit #1) -> Hit #3 MUST flinch!
        for _ in 0..30 {
            e.step_single_tick();
        }
        e.mobs[0].set_atk_cd(1.5);
        let _ = e.mobs[0].take_hit_at(
            e.tick, 27.2, true, false, false, 0.0, 0.0, 1.0, &e.arena, &mut e.hazards, &mut e.rng,
        );
        assert_eq!(
            e.mobs[0].state,
            MobState::Hit,
            "rev7: Knight MUST flinch once >= 60t (2.0s) elapsed since prior hit!"
        );
    }

    // (b) Home-leash `KeepTarget` + idle walk-back (`Tallbird = 32u`, Clockworks `= 40u`)
    //     + `MonkeyNightmare.max_chase_dist == 40.0`!
    {
        assert_eq!(SpeciesId::Tallbird.spec().home_leash_dist, 32.0);
        assert_eq!(SpeciesId::Knight.spec().home_leash_dist, 40.0);
        assert_eq!(SpeciesId::Bishop.spec().home_leash_dist, 40.0);
        assert_eq!(SpeciesId::Rook.spec().home_leash_dist, 40.0);
        assert_eq!(SpeciesId::KnightNightmare.spec().home_leash_dist, 40.0);
        assert_eq!(SpeciesId::BishopNightmare.spec().home_leash_dist, 40.0);
        assert_eq!(SpeciesId::RookNightmare.spec().home_leash_dist, 40.0);
        assert_eq!(SpeciesId::MonkeyNightmare.spec().max_chase_dist, 40.0);

        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(SpeciesId::Tallbird as u32);
        let mut et = CombatEnv::new(Arc::clone(&bank), cfg, 702);
        et.mobs[0].home_x = -20.0;
        et.mobs[0].home_z = 0.0;
        et.mobs[0].x = 13.0; // `33.0u` from home (`> 32.0u` nest leash!)
        et.mobs[0].z = 0.0;
        et.player.x = 16.0; // only 3u from tallbird (`dist(mob,player)` is tiny, only home leash triggers!)
        et.player.z = 0.0;
        et.mobs[0].target = MobTarget::Player;
        et.mobs[0].enter_state(MobState::Idle, 0);
        et.step_single_tick();
        assert_eq!(
            et.mobs[0].target,
            MobTarget::None,
            "rev7: Tallbird > 32u from home MUST drop target via KeepTarget home leash!"
        );
        let x0 = et.mobs[0].x;
        for _ in 0..10 {
            et.step_single_tick();
        }
        assert!(
            et.mobs[0].x < x0 - 1.0 && et.mobs[0].state == MobState::Walk,
            "rev7: Leashed idle Tallbird MUST walk back toward home nest (x: {x0:.2} -> {:.2})!",
            et.mobs[0].x
        );
    }

    // (c) `EvadeAndEscape` triple fix:
    //     1. Uniform compass `flee_bearing` sampling on open fields (NOT `+x`-only!)
    //     2. Projected dense escape reward along `(flee_dx, flee_dz)`
    //     3. Live-exact escape gate (NO premature escape while MonkeyNightmare pursues <= 22u!)
    {
        let mut distinct_bearings = std::collections::HashSet::new();
        for seed in 1..=30u64 {
            let mut cfg = SimConfig::default();
            cfg.arena_index = Some(0); // Open field where all 16 rays tie at 1.0!
            cfg.scenario_id = Some(59);
            let e = CombatEnv::new(Arc::clone(&bank), cfg, seed);
            let key = ((e.goal.flee_dx * 100.0).round() as i32, (e.goal.flee_dz * 100.0).round() as i32);
            distinct_bearings.insert(key);
        }
        assert!(
            distinct_bearings.len() >= 8,
            "rev7 P0-E1: open-field evade_ruins MUST sample diverse 16-compass bearings (got {} distinct)!",
            distinct_bearings.len()
        );

        // Projected escape reward: moving ALONG flee_bearing pays > moving OPPOSITE flee_bearing!
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(59);
        let mut e_fwd = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 703);
        e_fwd.goal.flee_dx = -1.0;
        e_fwd.goal.flee_dz = 0.0;
        e_fwd.player.x = 0.0;
        e_fwd.player.z = 0.0;
        e_fwd.start_x = 0.0;
        e_fwd.start_z = 0.0;
        for m in &mut e_fwd.mobs {
            m.x = 18.0;
            m.z = 0.0;
        }
        let mut e_rev = e_fwd.clone();
        // COMPASS_16[8] = (-1, 0) -> move_dir = 9 (along flee_bearing); COMPASS_16[0] = (+1, 0) -> move_dir = 1 (opposite)
        let r_fwd = e_fwd.step(PolicyAction::new(9, VerbAction::None)).reward;
        let r_rev = e_rev.step(PolicyAction::new(1, VerbAction::None)).reward;
        assert!(
            r_fwd > r_rev + 0.03,
            "rev7 P0-E2: moving along flee_bearing ({r_fwd:.4}) MUST outscore moving opposite ({r_rev:.4})!"
        );

        // No premature escape while MonkeyNightmare actively targets at 10u even if escaped_proj == 20u & t == 15s!
        let mut e_gate = CombatEnv::new(Arc::clone(&bank), cfg, 704);
        e_gate.tick = 15 * TICK_RATE_HZ as u64;
        e_gate.player.x = e_gate.start_x + e_gate.goal.flee_dx * 20.0;
        e_gate.player.z = e_gate.start_z + e_gate.goal.flee_dz * 20.0;
        for m in &mut e_gate.mobs {
            m.x = e_gate.player.x - e_gate.goal.flee_dx * 10.0;
            m.z = e_gate.player.z - e_gate.goal.flee_dz * 10.0;
            m.target = MobTarget::Player;
        }
        e_gate.step_single_tick();
        assert!(
            !e_gate.done,
            "rev7 P0-E3: EvadeAndEscape MUST NOT escape prematurely while mobs target player within 22u!"
        );
        // Once all pursuing mobs are > 22u away (and non-hostile/far > 14u), MUST escape cleanly!
        for m in &mut e_gate.mobs {
            m.x = e_gate.player.x - e_gate.goal.flee_dx * 25.0;
            m.z = e_gate.player.z - e_gate.goal.flee_dz * 25.0;
        }
        e_gate.step_single_tick();
        assert!(
            e_gate.done && e_gate.outcome == Outcome::Escaped,
            "rev7 P0-E3: EvadeAndEscape MUST escape cleanly once all pursuers are > 22u away!"
        );
    }

    // (d) Live-trial weapon & pack alignment (`sid=60` hound_wave, `sid=62` worm_wave, `sid=49` shadow_pair)!
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.randomize = false;

        cfg.scenario_id = Some(60);
        let e60 = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 705);
        assert_eq!(e60.player.hands, WeaponKind::Axe, "rev7: Val hound_wave MUST start with Axe!");
        assert!(e60.player.body_durability() > 0.0 && e60.player.head_durability() == 0.0);
        assert_eq!(e60.mobs.len(), 4);

        cfg.scenario_id = Some(62);
        let e62 = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 706);
        assert_eq!(e62.player.hands, WeaponKind::Axe, "rev7: Val worm_wave MUST start with Axe!");
        assert!(e62.player.body_durability() > 0.0 && e62.player.head_durability() == 0.0);
        assert_eq!(e62.mobs.len(), 3);

        cfg.scenario_id = Some(49);
        let e49 = CombatEnv::new(Arc::clone(&bank), cfg, 707);
        assert_eq!(e49.player.hands, WeaponKind::Axe, "rev7: Val shadow_pair MUST start with Axe!");
        assert_eq!(e49.player.sanity, 0.0);
        assert!(e49.player.body_durability() > 0.0 && e49.player.head_durability() == 0.0);
    }
}

// ===========================================================================
// `combat_v2` (`SIM_SEMANTICS_REV = 8`) Truth Gate: Abstract Gear, Field Craft
// (`builder.lua:749-768`), Ground Loot & Mob Scavenging, Convex Hit Penalty,
// `#219` Clockwork Leash Polish, and Scenarios `68..=75` Reachability!
// ===========================================================================
#[test]
fn truth_gate_v2_abstract_gear_loot_craft_and_rewards() {
    let bank = test_bank();
    println!(
        "COMBAT_V2_HASHES: OBS_SCHEMA_HASH=0x{:016x} ENGINE_FINGERPRINT=0x{:016x}",
        obs_schema_hash(),
        engine_fingerprint()
    );
    assert_eq!(OBS_SCHEMA_VERSION, "combat_v2");
    assert!(SIM_SEMANTICS_REV >= 13);
    assert_eq!(obs_schema_hash(), OBS_SCHEMA_HASH);
    assert_eq!(OBS_DIM, 965);
    assert_eq!(VERB_ACTIONS, 44);
    assert_eq!(SCENARIO_COUNT, 87);
    assert_eq!(OFF_SELF, 0);
    assert_eq!(OFF_GOAL, 69);
    assert_eq!(OFF_MOBS, 85);
    assert_eq!(OFF_HAZARDS, 613);
    assert_eq!(OFF_LOOT, 805);
    assert_eq!(OFF_RAYS, 901);

    // 1. Abstract weapons & armor stats (speed multipliers, sanity, BatBat lifesteal, multi-armor DR!)
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(SpeciesId::Beefalo as u32);
        let mut e = CombatEnv::new(Arc::clone(&bank), cfg, 801);
        e.arena.needs_light = false;
        e.player.on_road = false;
        e.player.on_web = false;
        e.player.has_cane = true;
        e.player.hands = WeaponKind::Cane;
        assert!((e.player.move_speed() - 7.5).abs() < 1e-3, "Cane speed must be 1.25x = 7.5 u/s!");
        e.player.ruins_bat_uses = RUINS_BAT_USES;
        e.player.hands = WeaponKind::RuinsBat;
        assert!((e.player.move_speed() - 6.6).abs() < 1e-3, "RuinsBat speed must be 1.10x = 6.6 u/s!");
        e.player.body_armor = Some(ArmorPiece::full(ArmorKind::ArmorMarble));
        e.player.hands = WeaponKind::Axe;
        assert!((e.player.move_speed() - 4.2).abs() < 1e-3, "ArmorMarble speed must be 0.70x = 4.2 u/s!");

        // Multi-armor `RuinsHat (90%) + ArmorWood (80%)`: max=90% HP absorption, proportional split 90/170 & 80/170!
        e.player.hp = 150.0;
        e.player.head_armor = Some(ArmorPiece::full(ArmorKind::RuinsHat));
        e.player.body_armor = Some(ArmorPiece::full(ArmorKind::ArmorWood));
        let hp_lost = e.player.apply_damage(100.0, false, false);
        assert!((hp_lost - 10.0).abs() < 1e-3, "RuinsHat(90%)+ArmorWood(80%) must lose 10.0 HP!");
        let h_wear = RUINSHAT_DURABILITY - e.player.head_durability();
        let b_wear = ARMOR_DURABILITY - e.player.body_durability();
        assert!((h_wear - 90.0 * (0.9 / 1.7)).abs() < 1e-2);
        assert!((b_wear - 90.0 * (0.8 / 1.7)).abs() < 1e-2);

        // NightSword sanity drain (-20/min) vs ArmorRuins sanity gain (+3.333/min)
        e.player.sanity = 100.0;
        e.player.nightsword_uses = NIGHTSWORD_USES;
        e.player.hands = WeaponKind::NightSword;
        e.player.body_armor = None;
        e.mobs[0].x = 24.0;
        for _ in 0..30 {
            e.step_single_tick();
        }
        assert!(e.player.sanity < 99.70 && e.player.sanity > 99.60, "NightSword drains -0.333/s sanity!");
        let san_after_ns = e.player.sanity;
        e.player.hands = WeaponKind::Axe;
        e.player.body_armor = Some(ArmorPiece::full(ArmorKind::ArmorRuins));
        for _ in 0..60 {
            e.step_single_tick();
        }
        assert!(e.player.sanity > san_after_ns + 0.08, "ArmorRuins restores +3.333/min sanity!");

        // BatBat lifesteal (`+6.8 HP / -3.4 san` on hit!)
        e.player.hp = 100.0;
        e.player.sanity = 100.0;
        e.player.batbat_uses = BATBAT_USES;
        e.player.hands = WeaponKind::BatBat;
        e.player.body_armor = None;
        e.player.flinch_ticks = 0;
        e.player.x = 0.0;
        e.player.z = 0.0;
        e.mobs[0].x = 1.8;
        e.mobs[0].z = 0.0;
        e.mobs[0].set_atk_cd(99.0);
        e.player.start_swing(e.tick, e.mobs[0].id, 1.8, 0.0);
        for _ in 0..9 {
            e.step_single_tick();
        }
        assert!((e.player.hp - 106.8).abs() < 0.1, "BatBat hit must heal +6.8 HP!");
        assert!((e.player.sanity - 96.6).abs() < 0.2, "BatBat hit must spend -3.4 sanity!");
    }

    // 2. Exact `builder.lua:749-768` auto-equip-only-if-empty vs stow rule (`CRAFT_ARMOR` & `CRAFT_WEAPON`)
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(0);
        let mut e = CombatEnv::new(Arc::clone(&bank), cfg, 802);
        e.mobs[0].x = 24.0;
        // (a) CRAFT_ARMOR with empty HEAD slot -> auto-equips FootballHat directly!
        e.player.head_armor = None;
        e.player.pigskin_cnt = 1;
        e.player.rope_cnt = 1;
        e.player.knows_footballhat = true;
        let _ = e.observe();
        e.step(PolicyAction::new(0, VerbAction::CraftArmor));
        for _ in 0..10 {
            e.step(PolicyAction::HOLD);
        }
        assert!(e.player.head_armor.is_some() && e.player.head_pct() > 0.99, "Empty HEAD slot must auto-equip crafted FootballHat!");
        // (b) CRAFT_ARMOR with occupied 12% ArmorWood -> stows new ArmorWood into spare_body (does NOT overwrite!)
        e.player.pigskin_cnt = 0;
        e.player.logs_cnt = 8;
        e.player.rope_cnt = 2;
        e.player.body_armor = Some(ArmorPiece::new(ArmorKind::ArmorWood, 0.12));
        e.player.spare_body.clear();
        let _ = e.observe();
        e.step(PolicyAction::new(0, VerbAction::CraftArmor));
        for _ in 0..10 {
            e.step(PolicyAction::HOLD);
        }
        assert!(e.player.body_pct() < 0.15, "Occupied BODY slot MUST NOT auto-equip crafted ArmorWood!");
        assert_eq!(e.player.spare_body_cnt(), 1, "Crafted ArmorWood must go to spare_body!");
        let _ = e.observe();
        assert!(e.action_mask().verb_ok[VerbAction::EquipBestBodyArmor as usize]);
        e.step(PolicyAction::new(0, VerbAction::EquipBestBodyArmor));
        assert!(e.player.body_pct() > 0.99, "EQUIP_BEST_BODY_ARMOR equips freshly crafted ArmorWood!");
        // (c) CRAFT_WEAPON while holding 3-use Pickaxe -> stows crafted Spear -> EQUIP_BEST_WEAPON equips it!
        e.player.hands = WeaponKind::Pickaxe;
        e.player.pickaxe_uses = 3.0;
        e.player.axe_uses = 0.0;
        e.player.spear_uses = 0.0;
        e.player.flint_cnt = 2;
        e.player.twigs_cnt = 4;
        e.player.rope_cnt = 1;
        e.player.knows_spear = true;
        let _ = e.observe();
        e.step(PolicyAction::new(0, VerbAction::CraftWeapon));
        for _ in 0..10 {
            e.step(PolicyAction::HOLD);
        }
        assert_eq!(e.player.hands, WeaponKind::Pickaxe, "Occupied HANDS slot MUST NOT auto-equip crafted Spear!");
        assert!(e.player.spear_uses > 140.0, "Crafted Spear must land in inventory!");
        let _ = e.observe();
        assert!(e.action_mask().verb_ok[VerbAction::EquipBestWeapon as usize]);
        e.step(PolicyAction::new(0, VerbAction::EquipBestWeapon));
        assert_eq!(e.player.hands, WeaponKind::Spear, "EQUIP_BEST_WEAPON equips crafted Spear!");
    }

    // 3. Mob death loot + Werepig 10u meat preemption + Spider/Monkey scavenge + `PICKUP_LOOT(0..7)` + win gate!
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(72); // Beefalo meat hunt (`loot_mode_urgent = true`)
        let mut eb = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 803);
        eb.player.x = 0.0;
        eb.player.z = 0.0;
        eb.mobs[0].x = 1.8;
        eb.mobs[0].z = 0.0;
        eb.mobs[0].hp = 10.0;
        eb.player.start_swing(eb.tick, eb.mobs[0].id, 1.8, 0.0);
        for _ in 0..10 {
            eb.step_single_tick();
        }
        assert!(eb.mobs[0].is_dead_tag);
        assert_eq!(eb.hazards.loot.len(), 4, "Beefalo death with loot_mode_urgent MUST spawn 4x Meat!");
        assert!(!eb.done, "loot_mode_urgent MUST NOT win until reachable urgent meat drops are collected!");
        let obs = eb.observe();
        assert_eq!(obs[OFF_LOOT], 1.0, "Beefalo meat drop MUST populate loot_tokens[0]!");
        assert_eq!(obs[OFF_LOOT + 5], 1.0, "Beefalo meat drop MUST have is_urgent == 1.0!");

        // Werepig 10u meat preemption vs pigskin immunity!
        cfg.scenario_id = Some(SpeciesId::Werepig as u32);
        let mut ew = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 804);
        ew.player.x = -8.0;
        ew.player.z = 0.0;
        ew.mobs[0].x = 0.0;
        ew.mobs[0].z = 0.0;
        ew.mobs[0].target = MobTarget::Player;
        ew.hazards.spawn_loot(2.0, 0.0, LootItem::Meat, true, true);
        ew.hazards.spawn_loot(-1.5, 0.0, LootItem::Pigskin, true, true);
        for _ in 0..45 {
            ew.step_single_tick();
        }
        assert_eq!(ew.hazards.urgent_loot_lost, 1, "Werepig MUST preempt combat & eat Meat within 10u!");
        assert_eq!(ew.hazards.loot.len(), 1, "Werepig MUST ignore Pigskin (not edible!)");
        assert_eq!(ew.hazards.loot[0].item, LootItem::Pigskin);
        assert!(
            matches!(ew.mobs[0].state, MobState::Taunt | MobState::Idle | MobState::Run | MobState::Windup),
            "Werepig transitions to Taunt (30%) or resumes combat (70%) after eating meat while aggroed!"
        );

        // MonkeyNightmare NEVER steals ground loot, while unaggroed MonkeyNormal DOES steal Pigskin!
        cfg.scenario_id = Some(SpeciesId::MonkeyNightmare as u32);
        let mut emn = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 805);
        emn.player.x = -20.0;
        emn.mobs[0].x = 0.0;
        emn.mobs[0].z = 0.0;
        emn.mobs[0].target = MobTarget::None;
        emn.hazards.spawn_loot(1.0, 0.0, LootItem::Pigskin, true, true);
        for _ in 0..40 {
            emn.step_single_tick();
        }
        assert_eq!(emn.hazards.loot.len(), 1, "MonkeyNightmare must NEVER eat or steal ground loot!");

        cfg.scenario_id = Some(SpeciesId::MonkeyNormal as u32);
        let mut emk = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 806);
        emk.player.x = -20.0;
        emk.mobs[0].x = 0.0;
        emk.mobs[0].z = 0.0;
        emk.mobs[0].target = MobTarget::None;
        emk.hazards.spawn_loot(1.0, 0.0, LootItem::Pigskin, true, true);
        for _ in 0..40 {
            emk.step_single_tick();
        }
        assert_eq!(emk.hazards.loot.len(), 0, "Unaggroed MonkeyNormal MUST steal Pigskin within 10u!");
        assert_eq!(emk.hazards.urgent_loot_lost, 1);

        // `PICKUP_LOOT_0` auto-approaches up to `8.0u` and collects in `6t` with `+3.0` reward!
        cfg.scenario_id = Some(0);
        let mut ep = CombatEnv::new(Arc::clone(&bank), cfg, 807);
        ep.goal.loot_mode_urgent = true;
        ep.player.x = 0.0;
        ep.player.z = 0.0;
        ep.mobs[0].x = 24.0;
        ep.hazards.spawn_loot(6.5, 0.0, LootItem::Meat, true, true);
        let _ = ep.observe();
        assert!(ep.action_mask().verb_ok[VerbAction::PickupLoot0 as usize], "Loot at 6.5u <= 8.0u must be legal!");
        let mut total_r = 0.0f32;
        for _ in 0..18 {
            if ep.hazards.loot.is_empty() {
                break;
            }
            let act = if ep.action_mask().verb_ok[VerbAction::PickupLoot0 as usize] {
                PolicyAction::new(0, VerbAction::PickupLoot0)
            } else {
                PolicyAction::HOLD
            };
            total_r += ep.step(act).reward;
        }
        assert!(ep.hazards.loot.is_empty(), "PICKUP_LOOT_0 must auto-approach 6.5u and collect loot!");
        assert_eq!(ep.player.raw_meat_or_egg_cnt, 1);
        assert!(total_r > 2.5, "Urgent loot pickup must pay +3.0 reward (got {total_r:.2})!");
    }

    // 4. Convex hit penalty & sharp clean-win terminal reward + `#219` Clockwork target home-leash check!
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(SpeciesId::Tallbird as u32);
        let mut e_clean = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 808);
        let mut e_tank = e_clean.clone();
        e_clean.mobs[0].hp = 10.0;
        e_clean.mobs[0].x = e_clean.player.x + 1.5;
        e_clean.mobs[0].z = e_clean.player.z;
        e_clean.mobs[0].set_atk_cd(99.0);
        let _ = e_clean.observe();
        e_clean.step(PolicyAction::new(0, VerbAction::AttackSlot0));
        let mut r_clean = 0.0;
        for _ in 0..5 {
            let res = e_clean.step(PolicyAction::HOLD);
            r_clean += res.reward;
            if res.done {
                break;
            }
        }
        assert_eq!(e_clean.outcome, Outcome::Won);

        // Tank 3 hits first before winning!
        e_tank.mobs[0].hp = 10.0;
        e_tank.mobs[0].x = e_tank.player.x + 1.5;
        e_tank.mobs[0].z = e_tank.player.z;
        e_tank.mobs[0].set_atk_cd(99.0);
        e_tank.player.hits_taken = 3;
        let _ = e_tank.observe();
        e_tank.step(PolicyAction::new(0, VerbAction::AttackSlot0));
        let mut r_tank = 0.0;
        for _ in 0..5 {
            let res = e_tank.step(PolicyAction::HOLD);
            r_tank += res.reward;
            if res.done {
                break;
            }
        }
        assert_eq!(e_tank.outcome, Outcome::Won);
        assert!(
            r_clean >= r_tank + 20.0,
            "0-hit 1v1 win ({r_clean:.2}) must beat 3-hit win ({r_tank:.2}) by >= +20.0!"
        );

        // `#219`: Clockwork drops target when PLAYER > 40u from home (even if Knight itself is <= 40u from home!)
        cfg.scenario_id = Some(SpeciesId::Knight as u32);
        let mut ek = CombatEnv::new(Arc::clone(&bank), cfg, 809);
        ek.mobs[0].home_x = -25.0;
        ek.mobs[0].home_z = 0.0;
        ek.mobs[0].x = 10.0; // 35u from home (<= 40u!)
        ek.mobs[0].z = 0.0;
        ek.player.x = 16.0;  // 41u from home (> 40u!)
        ek.player.z = 0.0;
        ek.mobs[0].target = MobTarget::Player;
        ek.mobs[0].enter_state(MobState::Idle, 0);
        ek.step_single_tick();
        assert_eq!(ek.mobs[0].target, MobTarget::None, "#219: Clockwork KeepTarget must check dist(player, home) > 40u!");
    }

    // 5. All 8 new `combat_v2` scenarios (`68..=75`) reachable by `ScriptedBaseline` under eval RTT!
    {
        for sid in 68..=75u32 {
            let mut won = false;
            for seed in 1..=3u64 {
                let mut cfg = SimConfig::default();
                cfg.arena_index = Some(0);
                cfg.scenario_id = Some(sid);
                cfg.max_ticks = 0;
                cfg.latency = LatencyConfig::eval_default();
                let mut env = CombatEnv::new(Arc::clone(&bank), cfg, 8100 + sid as u64 * 10 + seed);
                let mut bot = ScriptedBaseline::new();
                while !env.done {
                    let o = env.observe();
                    let m = env.action_mask();
                    let act = bot.act(&o, &m.move_ok, &m.verb_ok);
                    env.step(act);
                }
                if env.outcome == Outcome::Won {
                    won = true;
                    break;
                }
            }
            assert!(
                won,
                "combat_v2 scenario {sid} ({}) MUST be reachable/winnable by ScriptedBaseline!",
                dst_combat_sim::scenarios::scenario_def(sid).name
            );
        }
    }
}

// ===========================================================================
// `SIM_SEMANTICS_REV = 9` Truth Gate — Pre-Training Audit Regressions (`#263`/`#264`):
// P0-1 backpack-juggling exploit blocked, P0-3 exact 3-way verb masks, P1s
// (empty-hands craft auto-equip, BatBat full-HP 0 drain, Build 768999 drop
// tables + burn/explosion drops, Clockwork retarget/KeepTarget, Werepig 30%
// howl, DefendOnly + 6s loot grace cap, randomizer proc exclusion, FFI pre-step GUID).
// ===========================================================================
#[test]
fn truth_gate_rev9_codex_p0_p1_regressions() {
    let bank = test_bank();
    assert!(SIM_SEMANTICS_REV >= 9);
    assert_eq!(obs_schema_hash(), OBS_SCHEMA_HASH);
    println!(
        "REV9_HASHES: OBS_SCHEMA_HASH=0x{:016x} ENGINE_FINGERPRINT=0x{:016x}",
        obs_schema_hash(),
        engine_fingerprint()
    );

    // 1. P0-1: Zero reward from repeated Backpack <-> Body Armor juggling!
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(0);
        let mut e = CombatEnv::new(Arc::clone(&bank), cfg, 901);
        e.mobs[0].x = 24.0;
        e.mobs[0].target = MobTarget::None;
        e.goal.preserve_backpack = false;
        e.goal.loot_mode_urgent = true;
        e.player.wearing_backpack = true;
        e.player.body_armor = None;
        e.player.spare_body.clear();
        e.player.push_spare_body(ArmorPiece::full(ArmorKind::ArmorWood));

        let mut juggle_reward = 0.0f32;
        for _ in 0..5 {
            let _ = e.observe();
            assert!(
                e.action_mask().verb_ok[VerbAction::EquipBestBodyArmor as usize],
                "P0-1: EquipBestBodyArmor must be legal to drop backpack"
            );
            juggle_reward += e.step(PolicyAction::new(0, VerbAction::EquipBestBodyArmor)).reward;
            assert!(!e.player.wearing_backpack && e.player.body_armor.is_some());
            assert_eq!(e.hazards.loot.len(), 1);
            assert!(!e.hazards.loot[0].is_urgent, "P0-1: voluntary self-dropped backpack MUST have is_urgent=false!");
            assert!(!e.hazards.loot[0].reward_eligible, "P0-1: voluntary self-dropped backpack MUST have reward_eligible=false!");
            // Re-equip backpack via PICKUP_LOOT_0 (still legal because LootKind::DroppedGear!)
            let _ = e.observe();
            assert!(
                e.action_mask().verb_ok[VerbAction::PickupLoot0 as usize],
                "P0-1: voluntary dropped backpack stays pickable via PICKUP_LOOT"
            );
            juggle_reward += e.step(PolicyAction::new(0, VerbAction::PickupLoot0)).reward;
            for _ in 0..4 {
                if e.player.wearing_backpack {
                    break;
                }
                juggle_reward += e.step(PolicyAction::HOLD).reward;
            }
            assert!(e.player.wearing_backpack && e.player.spare_body_cnt() == 1);
        }
        assert_eq!(
            e.hazards.urgent_loot_collected, 0,
            "P0-1: backpack juggling MUST NEVER increment urgent_loot_collected!"
        );
        assert_eq!(
            e.hazards.wanted_loot_collected, 0,
            "P0-1: backpack juggling MUST NEVER increment wanted_loot_collected!"
        );
        assert!(
            juggle_reward <= 0.0,
            "P0-1: 5x backpack-juggling loop MUST pay <= 0.0 total reward (got {juggle_reward:.3})!"
        );
    }

    // 2. P0-3: Shared verb masks (`PICKUP_LOOT`, `Verb 2` cane+ruins_bat, `Verbs 3/4`, `CRAFT_ARMOR`/`CRAFT_WEAPON`)
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(0);
        let mut e = CombatEnv::new(Arc::clone(&bank), cfg, 902);
        e.mobs[0].x = 24.0;
        e.player.x = 0.0;
        e.player.z = 0.0;

        // (a) PICKUP_LOOT filter: non-gear meat masked FALSE when urgent=false & wanted=false, TRUE when urgent=true;
        // DroppedGear masked TRUE even when both modes are false!
        e.goal.loot_mode_urgent = false;
        e.goal.loot_mode_wanted = false;
        e.hazards.spawn_loot(2.0, 0.0, LootItem::Meat, true, true);
        let _ = e.observe();
        assert!(
            !e.action_mask().verb_ok[VerbAction::PickupLoot0 as usize],
            "P0-3: non-gear meat MUST be masked false when loot_mode_urgent & loot_mode_wanted are false!"
        );
        e.goal.loot_mode_urgent = true;
        let _ = e.observe();
        assert!(
            e.action_mask().verb_ok[VerbAction::PickupLoot0 as usize],
            "P0-3: urgent meat MUST be masked true when loot_mode_urgent=true!"
        );
        e.goal.loot_mode_urgent = false;
        e.hazards.loot.clear();
        e.hazards.spawn_dropped_gear(2.0, 0.0, dst_combat_sim::hazards::GearItem::Trailmix);
        let _ = e.observe();
        assert!(
            e.action_mask().verb_ok[VerbAction::PickupLoot0 as usize],
            "P0-3: DroppedGear MUST remain legal even when loot_mode_urgent & loot_mode_wanted are false!"
        );
        e.hazards.loot.clear();

        // (b) Verb 2 (`EQUIP_SPEED_ITEM`): supports BOTH `cane (1.25x)` and `ruins_bat (1.10x)`!
        e.player.has_cane = false;
        e.player.ruins_bat_uses = RUINS_BAT_USES;
        e.player.hands = WeaponKind::Axe;
        let obs_rb = e.observe();
        assert_eq!(obs_rb[40], 1.0, "P0-3: self[40] has_speed_item must be 1.0 for ruins_bat!");
        assert!(
            e.action_mask().verb_ok[VerbAction::EquipSpeedItem as usize],
            "P0-3: Verb 2 must be legal when holding Axe (1.0x) and owning RuinsBat (1.10x)!"
        );
        e.step(PolicyAction::new(0, VerbAction::EquipSpeedItem));
        assert_eq!(e.player.hands, WeaponKind::RuinsBat);
        let _ = e.observe();
        assert!(
            !e.action_mask().verb_ok[VerbAction::EquipSpeedItem as usize],
            "P0-3: Verb 2 must be false when holding RuinsBat (1.10x) with no faster item!"
        );
        e.player.has_cane = true;
        let _ = e.observe();
        assert!(
            e.action_mask().verb_ok[VerbAction::EquipSpeedItem as usize],
            "P0-3: Verb 2 must be legal when holding RuinsBat (1.10x) and owning Cane (1.25x)!"
        );
        e.step(PolicyAction::new(0, VerbAction::EquipSpeedItem));
        assert_eq!(e.player.hands, WeaponKind::Cane);

        // (c) CRAFT_ARMOR & CRAFT_WEAPON: `knows_rope`, eggs excluded from Ham Bat, Pickaxe reachable!
        e.player.knows_hambat = true;
        e.player.knows_spear = true;
        e.player.knows_footballhat = true;
        e.player.knows_rope = false;
        e.player.pigskin_cnt = 1;
        e.player.rope_cnt = 0;
        e.player.grass_cnt = 6;
        e.player.twigs_cnt = 2;
        e.player.flint_cnt = 2;
        e.player.raw_meat_or_egg_cnt = 0;
        e.player.egg_cnt = 3;
        assert!(e.player.carrying_meat(), "P0-3: eggs MUST still trigger carrying_meat() for bunnymen!");
        assert_ne!(
            e.player.select_craft_weapon(),
            Some(dst_combat_sim::player::CraftKind::Hambat),
            "P0-3: eggs MUST NEVER satisfy Ham Bat raw-meat requirement!"
        );
        assert!(
            !e.player.can_craft_head_armor(),
            "P0-3: knows_rope=false MUST block rope sub-craft for footballhat!"
        );
        // With knows_rope=false & knows_axe=false & twigs=2, flint=2 -> Pickaxe branch MUST be reachable!
        e.player.knows_axe = false;
        assert_eq!(
            e.player.select_craft_weapon(),
            Some(dst_combat_sim::player::CraftKind::Pickaxe),
            "P0-3: Pickaxe craft branch MUST be reachable when !knows_axe!"
        );
        e.player.knows_rope = true;
        assert!(e.player.can_craft_head_armor());
        assert_eq!(
            e.player.select_craft_weapon(),
            Some(dst_combat_sim::player::CraftKind::RopeForWeapon)
        );
    }

    // 3. P1: `add_weapon` auto-equips crafted duplicate into empty hands (`builder.lua:749-768`) + inv slots
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(0);
        let mut e = CombatEnv::new(Arc::clone(&bank), cfg, 903);
        e.player.hands = WeaponKind::None;
        e.player.axe_uses = 40.0; // Stowed partial axe already in inventory!
        e.player.spare_weapons.clear();
        e.player.inv_free_slots = 6;
        e.player.add_weapon(WeaponKind::Axe, AXE_USES, true);
        assert_eq!(
            e.player.hands,
            WeaponKind::Axe,
            "P1: add_weapon with empty hands MUST auto-equip newly crafted duplicate Axe!"
        );
        assert!((e.player.axe_uses - AXE_USES).abs() < 1e-3);
        assert_eq!(e.player.spare_weapons.len(), 1, "Previous stowed axe moves cleanly into spare_weapons");
        assert_eq!(e.player.inv_free_slots, 6, "Equipping new copy straight into HANDS consumes 0 extra slots!");
    }

    // 4. P1: `BatBat` drains 0 sanity at full 150 HP (`batbat.lua:47`) vs -3.4 sanity when injured!
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(SpeciesId::Beefalo as u32);
        let mut e = CombatEnv::new(Arc::clone(&bank), cfg, 904);
        e.arena.needs_light = false;
        e.player.hp = WILSON_MAX_HP;
        e.player.sanity = 100.0;
        e.player.batbat_uses = BATBAT_USES;
        e.player.hands = WeaponKind::BatBat;
        e.player.x = 0.0;
        e.player.z = 0.0;
        e.mobs[0].x = 1.8;
        e.mobs[0].z = 0.0;
        e.mobs[0].set_atk_cd(99.0);
        e.player.start_swing(e.tick, e.mobs[0].id, 1.8, 0.0);
        for _ in 0..9 {
            e.step_single_tick();
        }
        assert!(
            (e.player.sanity - 100.0).abs() < 0.05,
            "P1: BatBat at full 150 HP MUST drain 0 sanity (got {:.3})!",
            e.player.sanity
        );
    }

    // 5. P1: Exact Build `768999` drop tables + burn/explosion death drops!
    {
        let arena = ArenaState::new(Arc::clone(&bank), 0, false);
        let mut rng = Rng::seed(905);
        let mut h_teeth = 0u32;
        let mut h_meat = 0u32;
        for _ in 0..400 {
            let mut hz = dst_combat_sim::hazards::HazardWorld::new();
            dst_combat_sim::mobs::spawn_death_loot(
                SpeciesId::Hound, 0.0, 0.0, false, true, true, &arena, &mut hz, &mut rng,
            );
            for g in &hz.loot {
                match g.item {
                    LootItem::MonsterMeat => h_meat += 1,
                    LootItem::Houndstooth => h_teeth += 1,
                    _ => {}
                }
            }
        }
        assert_eq!(h_meat, 400);
        assert!(
            (25..=80).contains(&h_teeth),
            "P1: Hound houndstooth drop rate must be 12.5% (~50/400), got {h_teeth}/400!"
        );

        let mut fh_teeth = 0u32;
        let mut fh_red = 0u32;
        let mut ih_teeth = 0u32;
        let mut ih_blue = 0u32;
        let mut sl_bulbs = 0u32;
        let mut sl_pelt = 0u32;
        let mut bn_carrot = 0u32;
        let mut bn_meat = 0u32;
        let mut bn_tail = 0u32;
        for _ in 0..200 {
            let mut hz = dst_combat_sim::hazards::HazardWorld::new();
            dst_combat_sim::mobs::spawn_death_loot(
                SpeciesId::Firehound, 0.0, 0.0, false, true, true, &arena, &mut hz, &mut rng,
            );
            fh_teeth += hz.loot.iter().filter(|g| g.item == LootItem::Houndstooth).count() as u32;
            fh_red += hz.loot.iter().filter(|g| g.item == LootItem::RedGem).count() as u32;

            hz.loot.clear();
            dst_combat_sim::mobs::spawn_death_loot(
                SpeciesId::Icehound, 0.0, 0.0, false, true, true, &arena, &mut hz, &mut rng,
            );
            ih_teeth += hz.loot.iter().filter(|g| g.item == LootItem::Houndstooth).count() as u32;
            ih_blue += hz.loot.iter().filter(|g| g.item == LootItem::BlueGem).count() as u32;

            hz.loot.clear();
            dst_combat_sim::mobs::spawn_death_loot(
                SpeciesId::Slurper, 0.0, 0.0, false, true, true, &arena, &mut hz, &mut rng,
            );
            sl_bulbs += hz.loot.iter().filter(|g| g.item == LootItem::LightBulb).count() as u32;
            sl_pelt += hz.loot.iter().filter(|g| g.item == LootItem::SlurperPelt).count() as u32;

            hz.loot.clear();
            dst_combat_sim::mobs::spawn_death_loot(
                SpeciesId::Bunnyman, 0.0, 0.0, false, true, true, &arena, &mut hz, &mut rng,
            );
            assert_eq!(hz.loot.len(), 1, "Bunnyman drops exactly 1 random item (3:3:2)");
            match hz.loot[0].item {
                LootItem::Carrot => bn_carrot += 1,
                LootItem::Meat => bn_meat += 1,
                LootItem::ManrabbitTail => bn_tail += 1,
                other => panic!("Unexpected bunnyman drop {other:?}"),
            }
        }
        assert_eq!(fh_teeth, 200);
        assert!((20..=65).contains(&fh_red), "Firehound redgem 20% (~40/200), got {fh_red}");
        assert_eq!(ih_teeth, 400);
        assert!((20..=65).contains(&ih_blue), "Icehound bluegem 20% (~40/200), got {ih_blue}");
        assert_eq!(sl_bulbs, 400);
        assert!((70..=130).contains(&sl_pelt), "Slurper pelt 50% (~100/200), got {sl_pelt}");
        assert!(bn_carrot > 45 && bn_meat > 45 && bn_tail > 25);

        let mut hz_bl = dst_combat_sim::hazards::HazardWorld::new();
        dst_combat_sim::mobs::spawn_death_loot(
            SpeciesId::BunnymanBeardlord, 0.0, 0.0, false, true, true, &arena, &mut hz_bl, &mut rng,
        );
        assert_eq!(hz_bl.loot.iter().filter(|g| g.item == LootItem::BeardHair).count(), 2);
        assert_eq!(hz_bl.loot.iter().filter(|g| g.item == LootItem::MonsterMeat).count(), 1);

        // Burn-death emits converted cooked loot (`rev 10` P1-7: CookedMeat, NOT raw urgent Meat!)
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(SpeciesId::Beefalo as u32);
        let mut eb = CombatEnv::new(Arc::clone(&bank), cfg, 906);
        eb.goal.loot_mode_urgent = true;
        eb.mobs[0].hp = 0.1;
        eb.mobs[0].burn_rem_secs = 2.0;
        eb.step_single_tick();
        assert!(eb.mobs[0].is_dead_tag);
        assert_eq!(eb.hazards.loot.len(), 4, "P1-7: Burn-death Beefalo MUST emit 4x CookedMeat!");
        assert!(
            eb.hazards.loot.iter().all(|g| g.item == LootItem::CookedMeat && !g.is_urgent),
            "P1-7: Burn-death Beefalo drops CookedMeat (is_urgent=false), NOT raw Meat!"
        );
    }

    // 6. P1: Clockwork passive retarget (`10u`/`12u`) & `KeepTarget` (target-only `>= 40u`) + Werepig 30% howl!
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(SpeciesId::Knight as u32);
        let mut ek = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 907);
        // Knight 11u from home (>= 10u retarget range!) must NOT passively aggro Wilson at d=3u!
        ek.mobs[0].home_x = 0.0;
        ek.mobs[0].home_z = 0.0;
        ek.mobs[0].x = 11.0;
        ek.mobs[0].z = 0.0;
        ek.player.x = 14.0;
        ek.player.z = 0.0;
        ek.mobs[0].target = MobTarget::None;
        ek.mobs[0].retarget_ticks = 1;
        ek.step_single_tick();
        assert_eq!(
            ek.mobs[0].target,
            MobTarget::None,
            "P1: Knight >= 10u from home MUST NOT passively retarget!"
        );

        // KeepTarget is target-only `>= 40u`: Knight at 42u from home while player is at 38u KEEPS target!
        ek.mobs[0].home_x = -25.0;
        ek.mobs[0].x = 17.0;  // 42u from home!
        ek.player.x = 13.0;   // 38u from home (< 40u)!
        ek.mobs[0].target = MobTarget::Player;
        ek.mobs[0].enter_state(MobState::Idle, 0);
        ek.step_single_tick();
        assert_eq!(
            ek.mobs[0].target,
            MobTarget::Player,
            "P1: Clockwork KeepTarget is target-only >= 40u (must keep when player is 38u from home)!"
        );
        // Player at exact 40.0u from home drops target!
        ek.player.x = 15.0; // exact 40.0u from home!
        ek.step_single_tick();
        assert_eq!(
            ek.mobs[0].target,
            MobTarget::None,
            "P1: Clockwork KeepTarget MUST drop when player >= 40.0u from home!"
        );

        // Werepig post-eat howl: ~30% when aggroed (NOT 100%!)
        let mut howls = 0u32;
        let mut idles = 0u32;
        for seed in 1..=50u64 {
            cfg.scenario_id = Some(SpeciesId::Werepig as u32);
            let mut ew = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 9100 + seed);
            ew.player.x = -15.0;
            ew.mobs[0].x = 0.0;
            ew.mobs[0].z = 0.0;
            ew.mobs[0].target = MobTarget::Player;
            let lid = ew.hazards.spawn_loot(0.5, 0.0, LootItem::Meat, true, true);
            ew.mobs[0].enter_state(MobState::EatLoot, 1);
            ew.mobs[0].target_loot_id = lid;
            ew.step_single_tick();
            if ew.mobs[0].state == MobState::Taunt {
                howls += 1;
            } else {
                idles += 1;
            }
        }
        assert!(
            howls >= 5 && idles >= 20,
            "P1: Aggroed Werepig post-eat howl must be ~30% (got howls={howls}, idles={idles})!"
        );
    }

    // 7. P1: `DefendOnly` loot completion + `6.0 s` (`180t`) post-clear grace cap + randomizer proc exclusion!
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(0);
        let mut ed = CombatEnv::new(Arc::clone(&bank), cfg, 908);
        ed.goal.mode = GoalMode::DefendOnly;
        ed.goal.loot_mode_urgent = true;
        ed.mobs[0].hp = 0.0;
        ed.mobs[0].enter_state(MobState::Dead, 30);
        ed.tick = 100;
        ed.hazards.spawn_loot(12.0, 0.0, LootItem::Meat, true, true);
        ed.step_single_tick();
        assert!(!ed.done, "P1: DefendOnly MUST hold for uncollected urgent loot!");
        for _ in 0..179 {
            ed.step_single_tick();
            assert!(!ed.done, "P1: DefendOnly must hold during 6.0s grace window!");
        }
        ed.step_single_tick(); // tick 180 -> grace cap reached with uncollected urgent meat -> Timeout (NOT Won!)
        assert!(
            ed.done && ed.outcome == Outcome::Timeout && ed.hazards.urgent_loot_lost == 1,
            "P1-3: Grace expiry with uncollected mandatory urgent loot MUST resolve Timeout + urgent_loot_lost!"
        );

        // `rev 13`: Training randomizer covers full early-to-endgame DST kit (`Hambat`, `Axe`, `Spear`,
        // `RuinsBat`, `RuinsHat`, `ArmorRuins`, `Cane` ~32%, `YellowAmulet` ~25%, and full-armor negative-craft mats)!
        let mut saw_hambat = false;
        let mut saw_ruinsbat = false;
        let mut saw_ruinshat = false;
        let mut saw_armorruins = false;
        let mut saw_cane = 0u32;
        let mut saw_yellow = 0u32;
        let mut saw_neg_craft = 0u32;
        for seed in 1..=240u64 {
            let mut cr = SimConfig::default();
            cr.randomize = true;
            cr.stage = 3;
            cr.scenario_id = Some((seed % 84) as u32);
            let er = CombatEnv::new(Arc::clone(&bank), cr, 9500 + seed);
            if er.player.hands == WeaponKind::Hambat || er.player.has_hambat {
                saw_hambat = true;
            }
            if er.player.hands == WeaponKind::RuinsBat || er.player.ruins_bat_uses > 0.0 {
                saw_ruinsbat = true;
            }
            if er.player.head_armor.map_or(false, |ha| ha.kind == ArmorKind::RuinsHat) {
                saw_ruinshat = true;
            }
            if er.player.body_armor.map_or(false, |ba| ba.kind == ArmorKind::ArmorRuins) {
                saw_armorruins = true;
            }
            if er.player.has_cane {
                saw_cane += 1;
            }
            if er.player.wearing_yellowamulet {
                saw_yellow += 1;
            }
            if (er.player.head_pct() >= 0.75 || er.player.body_pct() >= 0.75)
                && (er.player.can_craft_head_armor() || er.player.can_craft_body_armor())
            {
                saw_neg_craft += 1;
            }
        }
        assert!(saw_hambat && saw_ruinsbat && saw_ruinshat && saw_armorruins, "rev13 randomizer must sample Hambat, RuinsBat, RuinsHat, and ArmorRuins!");
        assert!(saw_cane >= 45 && saw_cane <= 135, "rev13 Cane rate should be ~32% (got {saw_cane}/240)!");
        assert!(saw_yellow >= 15, "rev13 YellowAmulet must sample across mid/late & Ruins kits (got {saw_yellow}/240)!");
        assert!(saw_neg_craft >= 20, "rev13 negative-craft mats while fully armored must sample cleanly (got {saw_neg_craft}/240)!");
    }

    // 8. P2: FFI replay records exact PRE-step pointer GUID even when target dies during step!
    {
        let tmp_path = std::env::temp_dir().join("dst_combat_sim_rev9_prestep_guid.json");
        let cfg_s = br#"{"stage":1,"auto_reset":false,"record_replay":true,"scenario_id":17,"arena_index":0,"rtt_mean_ms":0,"rtt_jitter_ms":0,"rtt_min_ms":0,"rtt_max_ms":0}"#;
        unsafe {
            let pool = combat_pool_create(cfg_s.as_ptr(), cfg_s.len(), std::ptr::null(), 0, 1, 1);
            assert!(!pool.is_null());
            let seed = 909u64;
            let mut obs = [0.0f32; OBS_DIM];
            let mut mm = [0u8; MOVE_ACTIONS];
            let mut vm = [0u8; VERB_ACTIONS];
            let mut rew = 0.0f32;
            let mut done = 0u8;
            let mut info = StepInfo::default();
            assert_eq!(combat_pool_reset(pool, &seed, obs.as_mut_ptr(), mm.as_mut_ptr(), vm.as_mut_ptr()), 0);
            // Step until AttackSlot0 (verb 20) kills the 1-HP Butterfly!
            let mv = 0u8;
            let vb = VerbAction::AttackSlot0 as u8;
            for _ in 0..40 {
                assert_eq!(combat_pool_step(pool, &mv, &vb, obs.as_mut_ptr(), mm.as_mut_ptr(), vm.as_mut_ptr(), &mut rew, &mut done, &mut info), 0);
                if done != 0 {
                    break;
                }
            }
            assert_eq!(info.won, 1, "P2 test: butterfly should be killed by AttackSlot0!");
            let p_str = tmp_path.to_str().unwrap();
            assert_eq!(combat_export_replay_json(pool, 0, p_str.as_ptr(), p_str.len()), 0);
            combat_pool_destroy(pool);
        }
        let raw = std::fs::read_to_string(&tmp_path).expect("replay must exist");
        let parsed = json::parse(&raw).expect("replay JSON must parse");
        let frames = parsed.get("frames").and_then(|v| v.as_array()).unwrap();
        let last = frames.last().unwrap();
        let target_id = last
            .get("action")
            .and_then(|a| a.get_str("target_id"))
            .unwrap_or("");
        assert!(
            !target_id.is_empty(),
            "P2: Killing-blow replay frame MUST preserve non-empty PRE-step pointer target_id (got frame={last:?})!"
        );
        let _ = std::fs::remove_file(&tmp_path);
    }
}

// ===========================================================================
// `SIM_SEMANTICS_REV = 10` Truth Gate — Codex `#270`/`#271` Regressions:
// P0-1 Slurper/Frog gear-farming blocked, P1-3 mandatory urgent loot grace
// timeout + penalty, P1-9 clamped `total_armor_lost`, P1-7 burn-death cooked/ash
// conversion, P1-5 contested loot (`hound* 30u`), P1-11 unified `DefendOnly`,
// and P1-8 full-inventory craft overflow & `hambat` rot replacement!
// ===========================================================================
#[test]
fn truth_gate_rev10_codex_p0_p1_regressions() {
    let bank = test_bank();
    assert!(SIM_SEMANTICS_REV >= 10);
    assert_eq!(obs_schema_hash(), OBS_SCHEMA_HASH);
    println!(
        "REV10_HASHES: OBS_SCHEMA_HASH=0x{:016x} ENGINE_FINGERPRINT=0x{:016x}",
        obs_schema_hash(),
        engine_fingerprint()
    );

    // 1. P0-1: Repeated Slurper `headslurp -> DETACH_HEAD -> PICKUP_LOOT` AND Frog `steal -> PICKUP_LOOT`
    //    MUST pay `<= 0.0` net reward (zero gear-recovery farming loop!).
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(SpeciesId::Slurper as u32);
        let mut e = CombatEnv::new(Arc::clone(&bank), cfg, 1001);
        e.arena.needs_light = false;
        e.goal.loot_mode_urgent = true;
        e.goal.loot_mode_wanted = true;
        e.player.x = 0.0;
        e.player.z = 0.0;
        e.player.head_armor = Some(ArmorPiece::full(ArmorKind::FootballHat));
        e.mobs[0].x = 12.0;
        e.mobs[0].z = 0.0;
        e.mobs[0].target = MobTarget::None;

        let mut total_r = 0.0f32;
        for _ in 0..3 {
            // Simulate Slurper headslurp attach knocking FootballHat onto the floor (0 hits taken!)
            e.player
                .attach_slurper(e.mobs[0].id, e.mobs[0].hp, e.tick + 150, &mut e.hazards);
            e.mobs[0].absorbed_on_head = true;
            assert!(e.player.slurper_on_head && e.player.head_armor.is_none());
            assert_eq!(e.hazards.loot.len(), 1);
            assert!(e.hazards.loot[0].is_urgent && !e.hazards.loot[0].reward_eligible);
            // Instant 0t DETACH_HEAD
            let _ = e.observe();
            assert!(e.action_mask().verb_ok[VerbAction::DetachHead as usize]);
            total_r += e.step(PolicyAction::new(0, VerbAction::DetachHead)).reward;
            assert!(!e.player.slurper_on_head);
            // Keep slurper out of melee while Wilson picks up his helmet
            e.mobs[0].x = 12.0;
            e.mobs[0].target = MobTarget::None;
            // PICKUP_LOOT_0 recovers helmet directly into HEAD slot
            let _ = e.observe();
            assert!(e.action_mask().verb_ok[VerbAction::PickupLoot0 as usize]);
            total_r += e.step(PolicyAction::new(0, VerbAction::PickupLoot0)).reward;
            for _ in 0..4 {
                if e.player.head_armor.is_some() {
                    break;
                }
                total_r += e.step(PolicyAction::HOLD).reward;
            }
            assert!(e.player.head_armor.is_some(), "P0-1: Helmet must still be cleanly recoverable!");
        }
        assert_eq!(
            e.hazards.urgent_loot_collected, 0,
            "P0-1: DroppedGear recovery MUST NEVER increment urgent_loot_collected!"
        );
        assert_eq!(
            e.hazards.wanted_loot_collected, 0,
            "P0-1: DroppedGear recovery MUST NEVER increment wanted_loot_collected!"
        );
        assert!(
            total_r <= 0.0,
            "P0-1: 3x Slurper headslurp->detach->pickup loop MUST pay <= 0.0 reward (got {total_r:.3})!"
        );

        // Frog steal -> pickup also pays <= 0.0
        e.player.trailmix_cnt = 2;
        assert!(e.player.steal_one_item(e.player.x + 1.0, e.player.z, &mut e.hazards));
        let mut frog_r = 0.0f32;
        let _ = e.observe();
        frog_r += e.step(PolicyAction::new(0, VerbAction::PickupLoot0)).reward;
        for _ in 0..4 {
            if e.hazards.loot.is_empty() {
                break;
            }
            frog_r += e.step(PolicyAction::HOLD).reward;
        }
        assert!(e.hazards.loot.is_empty() && e.player.trailmix_cnt == 2);
        assert!(frog_r <= 0.0, "P0-1: Frog stolen gear recovery MUST NOT farm positive reward!");
    }

    // 2. P1-3: `sid=72` killing Beefalo & ignoring 4 mandatory meats for 6s resolves `Timeout` + `-20` urgent loss (NEVER `Won`!)
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(72); // Beefalo meat hunt (`loot_mode_urgent = true`)
        let mut e = CombatEnv::new(Arc::clone(&bank), cfg, 1002);
        e.player.x = 0.0;
        e.player.z = 0.0;
        e.mobs[0].x = 1.8;
        e.mobs[0].z = 0.0;
        e.mobs[0].hp = 10.0;
        let _ = e.observe();
        let mut r_sum = e.step(PolicyAction::new(0, VerbAction::AttackSlot0)).reward;
        for _ in 0..80 {
            if e.done {
                break;
            }
            r_sum += e.step(PolicyAction::HOLD).reward;
        }
        assert!(e.done, "P1-3: Episode must terminate after 6s grace!");
        assert_eq!(
            e.outcome,
            Outcome::Timeout,
            "P1-3: Ignoring 4/4 mandatory Beefalo meats for 6s MUST terminate Timeout (NOT Won)!"
        );
        assert_eq!(e.hazards.urgent_loot_lost, 4);
        assert!(
            r_sum < -10.0,
            "P1-3: Ignoring 4/4 mandatory meats must yield strongly negative return (got {r_sum:.2})!"
        );
    }

    // 3. P1-9: `total_armor_lost` clamps wear to remaining durability on break (no overcharging!)
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.scenario_id = Some(0);
        let mut e = CombatEnv::new(Arc::clone(&bank), cfg, 1003);
        e.player.head_armor = Some(ArmorPiece {
            kind: ArmorKind::FootballHat,
            durability: 1.0,
        });
        e.player.body_armor = None;
        e.player.total_armor_lost = 0.0;
        let hp_lost = e.player.apply_damage(40.0, false, false);
        assert!((hp_lost - 8.0).abs() < 1e-3);
        assert!(e.player.head_armor.is_none() && e.player.armor_breaks == 1);
        assert!(
            (e.player.total_armor_lost - 1.0).abs() < 1e-4,
            "P1-9: 1.0-dur helmet breaking on 32.0 allocated wear MUST record 1.0 armor lost (got {:.3})!",
            e.player.total_armor_lost
        );
    }

    // 4. P1-7: Burning melee kill on Werepig converts Meat -> CookedMeat (non-urgent, non-Ham-Bat) & Pigskin -> Ash!
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(SpeciesId::Werepig as u32);
        let mut e = CombatEnv::new(Arc::clone(&bank), cfg, 1004);
        e.goal.loot_mode_urgent = true;
        e.goal.loot_mode_wanted = true;
        e.player.x = 0.0;
        e.player.z = 0.0;
        e.mobs[0].x = 1.8;
        e.mobs[0].z = 0.0;
        e.mobs[0].hp = 10.0;
        e.mobs[0].burn_rem_secs = 4.0;
        e.mobs[0].is_burning_tag = true;
        e.player.start_swing(e.tick, e.mobs[0].id, 1.8, 0.0);
        for _ in 0..10 {
            e.step_single_tick();
        }
        assert!(e.mobs[0].is_dead_tag);
        let cooked_cnt = e.hazards.loot.iter().filter(|g| g.item == LootItem::CookedMeat).count();
        let ash_cnt = e.hazards.loot.iter().filter(|g| g.item == LootItem::Ash).count();
        let raw_cnt = e.hazards.loot.iter().filter(|g| g.item == LootItem::Meat || g.item == LootItem::Pigskin).count();
        assert_eq!(cooked_cnt, 2, "P1-7: Burning Werepig drops 2x CookedMeat!");
        assert_eq!(ash_cnt, 1, "P1-7: Burning Werepig Pigskin turns to Ash!");
        assert_eq!(raw_cnt, 0, "P1-7: Burning Werepig must drop 0 raw Meat/Pigskin!");
        assert!(e.hazards.loot.iter().all(|g| !g.is_urgent));
        // Picking up CookedMeat adds to other_meat_cnt (NOT raw_meat_or_egg_cnt -> cannot craft Ham Bat!)
        e.player.raw_meat_or_egg_cnt = 0;
        e.player.other_meat_cnt = 0;
        e.player.pickup_loot_item(LootItem::CookedMeat, &mut e.hazards);
        assert_eq!(e.player.raw_meat_or_egg_cnt, 0);
        assert_eq!(e.player.other_meat_cnt, 1);
        assert!(e.player.carrying_meat());
    }

    // 5. P1-5 Contested loot (`hound* 30u`, unaggroed `monkey_normal 10u` non-edible) & P1-11 `DefendOnly` clear!
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(SpeciesId::Hound as u32);
        let mut e = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 1005);
        e.goal.loot_mode_urgent = true;
        e.player.x = 0.0;
        e.player.z = 0.0;
        e.hazards.spawn_loot(2.0, 0.0, LootItem::Meat, true, true);
        // Unaggroed Hound at 27u from Meat (<= 30u!) -> contested = 1.0!
        e.mobs[0].x = 29.0;
        e.mobs[0].z = 0.0;
        e.mobs[0].target = MobTarget::None;
        let obs1 = e.observe();
        assert_eq!(obs1[OFF_LOOT + 8], 1.0, "P1-5: Unaggroed Hound at 27u (<=30u) MUST contest Meat!");
        // Aggroed Hound at 27u -> contested = 0.0!
        e.mobs[0].target = MobTarget::Player;
        let obs2 = e.observe();
        assert_eq!(obs2[OFF_LOOT + 8], 0.0, "P1-5: Aggroed Hound MUST NOT contest Meat!");

        // Unaggroed MonkeyNormal at 8u contests non-edible Pigskin!
        cfg.scenario_id = Some(SpeciesId::MonkeyNormal as u32);
        let mut em = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 1006);
        em.arena.needs_light = false;
        em.player.x = 0.0;
        em.player.z = 0.0;
        em.mobs[0].x = 8.0;
        em.mobs[0].z = 0.0;
        em.mobs[0].target = MobTarget::None;
        em.hazards.spawn_loot(2.0, 0.0, LootItem::Pigskin, true, true);
        let obsm = em.observe();
        assert_eq!(obsm[OFF_LOOT + 8], 1.0, "P1-5: Unaggroed MonkeyNormal at 6u MUST contest non-edible Pigskin!");

        // P1-11: Unified `DefendOnly` clear (`<= 22u` targeting / `<= 14u` hostile)
        cfg.scenario_id = Some(SpeciesId::Spider as u32);
        let mut ed = CombatEnv::new(Arc::clone(&bank), cfg, 1007);
        ed.goal.mode = GoalMode::DefendOnly;
        ed.tick = 100;
        ed.player.x = 0.0;
        ed.player.z = 0.0;
        // Targeting spider at 20u (<= 22u): MUST NOT clear!
        ed.mobs[0].x = 20.0;
        ed.mobs[0].z = 0.0;
        ed.mobs[0].target = MobTarget::Player;
        ed.step_single_tick();
        assert!(!ed.done, "P1-11: DefendOnly MUST hold while awake mob targets player within 22u!");
        // Hostile non-targeting spider at 16u (> 14u!): MUST clear Won!
        ed.mobs[0].x = 16.0;
        ed.mobs[0].target = MobTarget::None;
        ed.mobs[0].retarget_ticks = 999;
        ed.step_single_tick();
        assert!(
            ed.done && ed.outcome == Outcome::Won,
            "P1-11: DefendOnly MUST clear when no awake targeting <= 22u and no awake hostile <= 14u!"
        );
    }

    // 6. P1-8: Full-inventory craft overflow drops to ground + `hambat` rot promotes duplicate spare!
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(0);
        let mut e = CombatEnv::new(Arc::clone(&bank), cfg, 1008);
        e.mobs[0].x = 24.0;
        e.player.head_armor = Some(ArmorPiece::full(ArmorKind::FootballHat));
        e.player.spare_head.clear();
        e.player.pigskin_cnt = 2; // stays > 0 after craft -> 0 slots freed
        e.player.rope_cnt = 2;    // stays > 0 after craft -> 0 slots freed
        e.player.inv_free_slots = 0;
        e.player.craft_kind = Some(dst_combat_sim::player::CraftKind::Footballhat);
        e.player.craft_ticks = 1;
        e.step_single_tick();
        assert_eq!(
            e.player.spare_head_cnt(),
            0,
            "P1-8: Full-inventory FootballHat craft MUST NOT overflow spare_head!"
        );
        assert_eq!(
            e.hazards.loot.len(),
            1,
            "P1-8: Full-inventory FootballHat craft MUST drop crafted helmet to ground!"
        );
        assert!(!e.hazards.loot[0].reward_eligible);

        // Hambat rot promotes stowed spare Hambat cleanly!
        e.player.hands = WeaponKind::Hambat;
        e.player.has_hambat = true;
        e.player.hambat_freshness = 0.000001;
        e.player.spare_weapons.clear();
        e.player.spare_weapons.push((WeaponKind::Hambat, 0.80));
        e.step_single_tick();
        assert_eq!(e.player.hands, WeaponKind::None);
        assert!(
            e.player.has_hambat && e.player.hambat_freshness > 0.75 && e.player.spare_weapons.is_empty(),
            "P1-8: Rotting primary Hambat MUST promote stowed spare Hambat!"
        );
    }

    // 7. `rev 11` (`#276`):
    //    (a) Involuntary urgent `DroppedGear` (Slurper helmet / Frog weapon) MUST block `Won` & timeout
    //        even when `loot_mode_urgent == false`, while voluntary self-dropped Backpack stays non-blocking!
    //    (b) `DefendOnly` clear excludes non-goal `MonkeyNormal` (matching Lua & `serve.py`)!
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(SpeciesId::Slurper as u32);
        let mut eg = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 1101);
        eg.arena.needs_light = false;
        eg.goal.loot_mode_urgent = false; // Crucial: off by default on sid=38, 55, 57!
        eg.goal.loot_mode_wanted = false;
        eg.mobs[0].hp = 0.0;
        eg.mobs[0].enter_state(MobState::Dead, 30);
        eg.hazards.spawn_dropped_gear(
            eg.player.x + 2.0,
            eg.player.z,
            dst_combat_sim::hazards::GearItem::Armor {
                kind: ArmorKind::FootballHat,
                durability: ARMOR_DURABILITY,
            },
        );
        eg.step_single_tick();
        assert!(
            !eg.done,
            "rev11: Involuntary DroppedGear (is_urgent=true) MUST hold Won even when loot_mode_urgent=false!"
        );
        for _ in 0..180 {
            eg.step_single_tick();
            if eg.done {
                break;
            }
        }
        assert!(
            eg.done && eg.outcome == Outcome::Timeout && eg.hazards.urgent_loot_lost == 1,
            "rev11: Abandoning involuntary DroppedGear for 6s with loot_mode_urgent=false MUST Timeout + urgent_loot_lost=1!"
        );

        // Voluntary self-dropped Backpack (`is_urgent=false`) does NOT block Won!
        let mut eb = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 1102);
        eb.arena.needs_light = false;
        eb.goal.loot_mode_urgent = false;
        eb.mobs[0].hp = 0.0;
        eb.mobs[0].enter_state(MobState::Dead, 30);
        eb.hazards.spawn_voluntary_dropped_gear(
            eb.player.x + 2.0,
            eb.player.z,
            dst_combat_sim::hazards::GearItem::Backpack,
        );
        eb.step_single_tick();
        assert!(
            eb.done && eb.outcome == Outcome::Won,
            "rev11: Voluntary self-dropped Backpack (is_urgent=false) must NOT block Won!"
        );

        // `DefendOnly` clear excludes non-goal `MonkeyNormal` (even if targeting within 22u)!
        cfg.scenario_id = Some(SpeciesId::MonkeyNormal as u32);
        let mut em = CombatEnv::new(Arc::clone(&bank), cfg, 1103);
        em.arena.needs_light = false;
        em.goal.mode = GoalMode::DefendOnly;
        em.tick = 100;
        em.player.x = 0.0;
        em.player.z = 0.0;
        em.mobs[0].x = 8.0;
        em.mobs[0].z = 0.0;
        em.mobs[0].target = MobTarget::Player;
        em.mobs[0].is_goal_target = true;
        em.step_single_tick();
        assert!(!em.done, "rev11: DefendOnly MUST hold for goal-target MonkeyNormal within 22u!");
        em.mobs[0].is_goal_target = false;
        em.step_single_tick();
        assert!(
            em.done && em.outcome == Outcome::Won,
            "rev11: DefendOnly MUST exclude non-goal MonkeyNormal from blocking clear!"
        );
    }
}

// ===========================================================================
// Native-Lua `15 Hz` (`ticks_per_step = 2`) & Low-Latency (`50±20 ms`) Support
// ===========================================================================
#[test]
fn truth_gate_ticks_per_step_15hz() {
    let bank = test_bank();

    // 1. Schema & engine hashes match compiled rev 12 constants
    assert_eq!(obs_schema_hash(), OBS_SCHEMA_HASH);
    assert_eq!(engine_fingerprint(), ENGINE_FINGERPRINT);

    // 2. JSON config validation (`1..=6`, `null -> 3`, fail-fast invalid, key-order-independent `max_steps`)
    {
        let mut cfg = SimConfig::default();
        assert_eq!(cfg.ticks_per_step, TICKS_PER_ACTION);
        cfg.apply_json(r#"{"max_steps": 150, "ticks_per_step": 2}"#)
            .expect("valid ticks_per_step=2");
        assert_eq!(cfg.ticks_per_step, 2);
        assert_eq!(
            cfg.max_ticks, 300,
            "max_steps must multiply by parsed ticks_per_step regardless of JSON key order!"
        );
        cfg.apply_json(r#"{"ticks_per_step": null}"#)
            .expect("null ticks_per_step resets to default 3");
        assert_eq!(cfg.ticks_per_step, 3);
        for bad in [
            r#"{"ticks_per_step": 0}"#,
            r#"{"ticks_per_step": 7}"#,
            r#"{"ticks_per_step": -2}"#,
            r#"{"ticks_per_step": "2"}"#,
            r#"{"ticks_per_step": true}"#,
        ] {
            let mut c = SimConfig::default();
            assert!(
                c.apply_json(bad).is_err(),
                "invalid ticks_per_step JSON `{bad}` MUST fail fast!"
            );
        }
    }

    // 3. Wall-clock physics, dense time-cost parity, and deterministic `state_hash()` (`2` vs `3` ticks/step)
    {
        let mut cfg2 = SimConfig::default();
        cfg2.scenario_id = Some(17); // Passive Butterfly on open arena
        cfg2.arena_index = Some(0);
        cfg2.latency = LatencyConfig::zero();
        cfg2.ticks_per_step = 2;

        let mut cfg3 = cfg2.clone();
        cfg3.ticks_per_step = 3;

        let mut env2 = CombatEnv::new(Arc::clone(&bank), cfg2.clone(), 4242);
        let mut env2_dup = CombatEnv::new(Arc::clone(&bank), cfg2, 4242);
        let mut env3 = CombatEnv::new(Arc::clone(&bank), cfg3, 4242);

        let walk_n = PolicyAction::new(5, VerbAction::None);
        let mut r2 = 0.0f32;
        for _ in 0..3 {
            r2 += env2.step(walk_n).reward;
            let _ = env2_dup.step(walk_n);
        }
        let mut r3 = 0.0f32;
        for _ in 0..2 {
            r3 += env3.step(walk_n).reward;
        }
        assert_eq!(env2.tick, 6, "3 steps at ticks_per_step=2 must advance 6 ticks (0.20s)");
        assert_eq!(env3.tick, 6, "2 steps at ticks_per_step=3 must advance 6 ticks (0.20s)");
        assert_eq!(env2.step_count, 3);
        assert_eq!(env3.step_count, 2);
        assert!(
            (env2.player.x - env3.player.x).abs() < 1e-5
                && (env2.player.z - env3.player.z).abs() < 1e-5,
            "6-tick wall-clock movement must match between 15 Hz ({:.4},{:.4}) and 10 Hz ({:.4},{:.4})!",
            env2.player.x, env2.player.z, env3.player.x, env3.player.z
        );
        assert!(
            (r2 - r3).abs() < 1e-6 && (r2 + 0.002).abs() < 1e-6,
            "Per-second dense time cost must match: r2={r2:.7} vs r3={r3:.7}"
        );
        assert_eq!(
            env2.state_hash(),
            env2_dup.state_hash(),
            "ticks_per_step=2 state_hash must be strictly deterministic"
        );
        assert_ne!(
            env2.state_hash(),
            env3.state_hash(),
            "state_hash must distinguish ticks_per_step=2 from ticks_per_step=3 at identical tick"
        );
    }

    // 4. Wall-clock episode timeout (`max_ticks` = 45s = 1350 ticks, NEVER step count!)
    {
        let mut cfg2 = SimConfig::default();
        cfg2.scenario_id = Some(17); // 45s Butterfly
        cfg2.arena_index = Some(0);
        cfg2.latency = LatencyConfig::zero();
        cfg2.ticks_per_step = 2;

        let mut cfg3 = cfg2.clone();
        cfg3.ticks_per_step = 3;

        let mut e2 = CombatEnv::new(Arc::clone(&bank), cfg2, 5151);
        let mut e3 = CombatEnv::new(Arc::clone(&bank), cfg3, 5151);

        while !e2.done {
            e2.step(PolicyAction::HOLD);
        }
        while !e3.done {
            e3.step(PolicyAction::HOLD);
        }
        let expected_ticks = e2.goal.max_ticks as u64;
        assert!(expected_ticks >= 30 * TICK_RATE_HZ as u64 && expected_ticks % 6 == 0);
        assert_eq!(e2.outcome, Outcome::Timeout);
        assert_eq!(e3.outcome, Outcome::Timeout);
        assert_eq!(e2.tick, expected_ticks, "15 Hz timeout must occur at exact scenario wall-clock max_ticks!");
        assert_eq!(e3.tick, expected_ticks, "10 Hz timeout must occur at identical wall-clock max_ticks!");
        assert_eq!(e2.step_count as u64, expected_ticks / 2, "15 Hz step_count = max_ticks / 2");
        assert_eq!(e3.step_count as u64, expected_ticks / 3, "10 Hz step_count = max_ticks / 3");
    }

    // 5. Latency queue @ 15 Hz (`50±20 ms`, `[30, 70]`) delivers FIFO within `1..=2` ticks
    {
        let mut rng = Rng::seed(777);
        let lat_cfg = LatencyConfig {
            mean_ms: 50.0,
            jitter_ms: 20.0,
            min_ms: 30.0,
            max_ms: 70.0,
        };
        let mut q = dst_combat_sim::latency::LatencyQueue::new(lat_cfg, &mut rng);
        let mut delivered = Vec::new();
        for step in 0..30u64 {
            let t0 = step * 2;
            let mv = ((step % 16) + 1) as u8;
            q.push(t0, PolicyAction::new(mv, VerbAction::None), &mut rng);
            assert!(q.pending_len() <= 3, "15 Hz low-RTT queue must never back up");
            for dt in 0..2 {
                while let Some(cmd) = q.pop_ready(t0 + dt) {
                    delivered.push((t0 + dt, cmd.move_dir));
                }
            }
        }
        for t in 60..66u64 {
            while let Some(cmd) = q.pop_ready(t) {
                delivered.push((t, cmd.move_dir));
            }
        }
        assert_eq!(delivered.len(), 30, "All 30 pushed 15 Hz commands must deliver cleanly");
        for (i, &(dtick, mv)) in delivered.iter().enumerate() {
            assert_eq!(mv, ((i % 16) + 1) as u8, "FIFO ordering broken at idx {i}");
            let sent = (i as u64) * 2;
            assert!(
                dtick >= sent + 1 && dtick <= sent + 4,
                "50±20ms RTT delivery delay out of bounds: sent={sent}, delivered={dtick}"
            );
        }
    }

    // 6. `ScriptedBaseline` sanity @ `15 Hz` (`ticks_per_step = 2`, `50±20 ms` RTT) across 1v1 & Herd-Split
    {
        let rtt_15hz = LatencyConfig {
            mean_ms: 50.0,
            jitter_ms: 20.0,
            min_ms: 30.0,
            max_ms: 70.0,
        };
        let cases: &[(u32, &str, u16)] = &[
            (0, "spider", 1),
            (6, "tallbird", 2),
            (7, "beefalo", 2),
            (8, "werepig", 3),
            (9, "frankenpig", 4),
            (26, "bishop", 2),
            (28, "knight", 3),
            (30, "rook", 2),
        ];
        for &(sid, name, max_hits) in cases {
            let mut cfg = SimConfig::default();
            cfg.scenario_id = Some(sid);
            cfg.arena_index = Some(0);
            cfg.ticks_per_step = 2;
            cfg.latency = rtt_15hz;
            cfg.max_ticks = 0;

            let mut env = CombatEnv::new(Arc::clone(&bank), cfg, 8100 + sid as u64);
            let mut bot = ScriptedBaseline::with_timing(2, rtt_15hz.mean_ms);
            while !env.done {
                let obs = env.observe();
                let mask = env.action_mask();
                let act = bot.act(&obs, &mask.move_ok, &mask.verb_ok);
                env.step(act);
            }
            assert_eq!(
                env.outcome,
                Outcome::Won,
                "15 Hz baseline must win 1v1 {name} (sid={sid}, outcome={:?}, hits={})",
                env.outcome, env.player.hits_taken
            );
            assert!(
                env.player.hits_taken <= max_hits,
                "15 Hz baseline 1v1 {name} took {} hits > max {max_hits}!",
                env.player.hits_taken
            );
        }

        // Beefalo Pair Herd-Split (`sid = 43`) @ 15 Hz — validates dead-reckoning & split timers!
        let mut wins = 0u32;
        for k in 0..3u64 {
            let mut cfg = SimConfig::default();
            cfg.scenario_id = Some(43);
            cfg.arena_index = Some(0);
            cfg.ticks_per_step = 2;
            cfg.latency = rtt_15hz;
            cfg.max_ticks = 0;
            let mut env = CombatEnv::new(Arc::clone(&bank), cfg, 8200 + k);
            let mut bot = ScriptedBaseline::with_timing(2, rtt_15hz.mean_ms);
            while !env.done {
                let obs = env.observe();
                let mask = env.action_mask();
                let act = bot.act(&obs, &mask.move_ok, &mask.verb_ok);
                env.step(act);
            }
            if env.outcome == Outcome::Won {
                wins += 1;
            }
        }
        assert!(
            wins >= 2,
            "15 Hz baseline must win >= 2/3 seeds on beefalo_pair_day (won {wins}/3)!"
        );

        // Quick 15 Hz reachability sweep on `v2_new` scenarios (`68..=74`) + `beefalo_pair_dusk_night` (`44`)
        for &(sid, name) in &[
            (44u32, "beefalo_pair_dusk_night"),
            (68, "low_armor_craft_duel"),
            (69, "low_dur_wpn_craft_duel"),
            (70, "cane_kite_duel"),
            (71, "contested_loot_snatch"),
            (72, "beefalo_hunt_meat"),
            (73, "wanted_loot_cleanup"),
            (74, "involuntary_gear_recovery"),
        ] {
            let mut ok = false;
            for k in 0..3u64 {
                let mut cfg = SimConfig::default();
                cfg.scenario_id = Some(sid);
                cfg.arena_index = Some(0);
                cfg.ticks_per_step = 2;
                cfg.latency = rtt_15hz;
                cfg.max_ticks = 0;
                let mut env = CombatEnv::new(Arc::clone(&bank), cfg, 8300 + (sid as u64) * 10 + k);
                let mut bot = ScriptedBaseline::with_timing(2, rtt_15hz.mean_ms);
                while !env.done {
                    let obs = env.observe();
                    let mask = env.action_mask();
                    let act = bot.act(&obs, &mask.move_ok, &mask.verb_ok);
                    env.step(act);
                }
                if env.outcome == Outcome::Won || env.outcome == Outcome::Escaped {
                    ok = true;
                    break;
                }
            }
            assert!(ok, "15 Hz baseline must be reachable/winnable on sid={sid} ({name})!");
        }
    }

    // 7. C-ABI FFI `combat_pool_create` + `combat_baseline_act` + `combat_pool_step` + replay JSON @ `ticks_per_step = 2`
    {
        let tmp_path = std::env::temp_dir().join("dst_combat_sim_15hz_ffi_replay.json");
        let cfg_s = br#"{"stage":1,"auto_reset":false,"record_replay":true,"scenario_id":6,"arena_index":0,"ticks_per_step":2,"rtt_mean_ms":50,"rtt_jitter_ms":20,"rtt_min_ms":30,"rtt_max_ms":70}"#;
        unsafe {
            let pool = combat_pool_create(cfg_s.as_ptr(), cfg_s.len(), std::ptr::null(), 0, 1, 1);
            assert!(!pool.is_null(), "combat_pool_create with ticks_per_step=2 must succeed");
            let seed = 8808u64;
            let mut obs = [0.0f32; OBS_DIM];
            let mut mm = [0u8; MOVE_ACTIONS];
            let mut vm = [0u8; VERB_ACTIONS];
            let mut mv = 0u8;
            let mut vb = 0u8;
            let mut rew = 0.0f32;
            let mut done = 0u8;
            let mut info = StepInfo::default();
            assert_eq!(
                combat_pool_reset(pool, &seed, obs.as_mut_ptr(), mm.as_mut_ptr(), vm.as_mut_ptr()),
                0
            );
            for _ in 0..1800 {
                assert_eq!(combat_baseline_act(pool, &mut mv, &mut vb), 0);
                assert_eq!(
                    combat_pool_step(
                        pool,
                        &mv,
                        &vb,
                        obs.as_mut_ptr(),
                        mm.as_mut_ptr(),
                        vm.as_mut_ptr(),
                        &mut rew,
                        &mut done,
                        &mut info
                    ),
                    0
                );
                if done != 0 {
                    break;
                }
            }
            assert_eq!(
                info.won, 1,
                "FFI 15 Hz pool + baseline must win Tallbird (won={}, died={}, to={}, hits={})",
                info.won, info.died, info.timed_out, info.hits_taken
            );
            let p_str = tmp_path.to_str().unwrap();
            assert_eq!(combat_export_replay_json(pool, 0, p_str.as_ptr(), p_str.len()), 0);
            combat_pool_destroy(pool);
        }
        let raw = std::fs::read_to_string(&tmp_path).expect("15 Hz replay JSON must exist");
        let parsed = json::parse(&raw).expect("15 Hz replay JSON must parse");
        assert_eq!(
            parsed.get_u32("ticks_per_step"),
            Some(2),
            "15 Hz replay JSON must record ticks_per_step=2!"
        );
        let _ = std::fs::remove_file(&tmp_path);

        // Verify invalid `ticks_per_step` fails fast through FFI `combat_pool_create` (returns NULL)
        let bad_cfg = br#"{"stage":1,"ticks_per_step":0}"#;
        unsafe {
            let p_bad = combat_pool_create(bad_cfg.as_ptr(), bad_cfg.len(), std::ptr::null(), 0, 1, 1);
            assert!(p_bad.is_null(), "FFI combat_pool_create with ticks_per_step=0 must fail fast (NULL)");
        }
    }
}

// ===========================================================================
// `SIM_SEMANTICS_REV = 12` Truth Gate — Depth Worm Underground Collision,
// Volt Goats (`40` Normal / `41` Charged, `SPECIES_COUNT = 42`), Nighttime
// Tallbird (`80`), Cardinal Bishop (`81`), and `15 Hz` Baseline Tactics!
// ===========================================================================
#[test]
fn truth_gate_rev12_worm_goats_and_15hz_tactics() {
    let bank = test_bank();
    assert!(SIM_SEMANTICS_REV >= 12);
    assert_eq!(SPECIES_COUNT, 43);
    assert_eq!(OBS_DIM, 965);
    assert_eq!(SCENARIO_COUNT, 87);
    println!(
        "REV12_EXACT_HASHES: OBS_SCHEMA_HASH=0x{:016x} ENGINE_FINGERPRINT=0x{:016x}",
        obs_schema_hash(),
        engine_fingerprint()
    );

    // 1. Depth Worm underground character collision (`worm.lua:275` mass=1000, r=0.5; active in BurrowIdle/BurrowMove, OFF in Lure!)
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(23); // s1_worm
        let mut env = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 1201);
        env.mobs[0].enter_state(MobState::BurrowIdle, 999);
        env.mobs[0].target = MobTarget::None;
        env.mobs[0].x = 0.0;
        env.mobs[0].z = 0.0;
        env.player.x = 0.25; // Overlapping `0.25u < 1.0u` (`0.5 + 0.5`)
        env.player.z = 0.0;
        env.step_single_tick();
        let d_after = (env.player.x - env.mobs[0].x).hypot(env.player.z - env.mobs[0].z);
        assert!(
            d_after >= 0.95,
            "rev12: Underground BurrowIdle Worm MUST collide with Wilson (d_after={d_after:.3})!"
        );
        // Mass ratio: Worm 1000 vs Wilson 75 -> Wilson takes ~93% of separation push-out!
        assert!(
            env.player.x > 0.85 && env.mobs[0].x.abs() < 0.15,
            "rev12: Mass=1000 Worm must push Wilson (~93% of pen), got px={:.3}, mx={:.3}",
            env.player.x, env.mobs[0].x
        );

        // `Lure` (`ChangeToInventoryPhysics`): NO character collision!
        env.mobs[0].enter_state(MobState::Lure, 999);
        env.mobs[0].x = 0.0;
        env.mobs[0].z = 0.0;
        env.player.x = 0.25;
        env.player.z = 0.0;
        env.step_single_tick();
        assert!(
            (env.player.x - 0.25).abs() < 0.05,
            "rev12: Worm in Lure (ChangeToInventoryPhysics) must NOT push Wilson (px={:.3})!",
            env.player.x
        );
    }

    // 2. Normal Volt Goat (`40`): 700 HP, `"walk"` anim, 18f hop cycle (`4/8/4`), skittish flee (`<=8u -> >=12u`),
    //    `30f` attack (`F12` impact, drops `"attack"` at F15, keeps `"busy"` until F30), physical `25` dmg, NO retaliation shock!
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(76); // s1_lightninggoat
        let mut env = CombatEnv::new(Arc::clone(&bank), cfg, 1202);
        assert_eq!(env.mobs[0].species, SpeciesId::LightningGoat);
        assert_eq!(env.mobs[0].max_hp, 700.0);
        assert!(!env.mobs[0].is_variant_special);

        // Skittish flee when unaggroed within <= 8u (after 8t face pause)
        env.mobs[0].target = MobTarget::None;
        env.mobs[0].x = 5.0;
        env.mobs[0].z = 0.0;
        env.player.x = 0.0;
        env.player.z = 0.0;
        let mut saw_walk_anim = false;
        for _ in 0..35 {
            env.step_single_tick();
            if env.mobs[0].raw_anim_name() == "walk" {
                saw_walk_anim = true;
            }
        }
        assert!(saw_walk_anim, "rev12: Volt Goat walk anim MUST be literally `\"walk\"`!");
        assert!(
            env.mobs[0].x > 8.0,
            "rev12: Unaggroed Normal Volt Goat must flee past 8u (x={:.2})!",
            env.mobs[0].x
        );

        // Attack timing: F12 impact (25 physical, no electrocute!), F15 drops `"attack"`, retains `"busy"` until F30!
        env.player.hp = 150.0;
        env.player.head_armor = None;
        env.player.body_armor = None;
        env.mobs[0].x = 2.0;
        env.mobs[0].z = 0.0;
        env.mobs[0].target = MobTarget::Player;
        env.mobs[0].atk_cd_ticks = 0;
        env.mobs[0].atk_cd = 0.0;
        env.mobs[0].enter_state(MobState::Idle, 0);
        env.step_single_tick(); // starts attack
        assert_eq!(env.mobs[0].state, MobState::Attack);
        for _ in 0..11 {
            env.step_single_tick();
        }
        assert_eq!(env.player.hp, 150.0, "Normal goat must not hit before F12!");
        env.step_single_tick(); // F12 impact!
        assert!((150.0 - env.player.hp - 25.0).abs() < 0.1, "Normal goat F12 must deal 25 physical dmg!");
        assert_eq!(env.player.electrocute_ticks, 0, "Normal goat must NOT electrocute Wilson!");
        for _ in 0..3 {
            env.step_single_tick(); // F15
        }
        assert!(!env.mobs[0].is_attack_tag, "Volt Goat must drop `attack` tag at F15!");
        assert!(env.mobs[0].is_busy_tag, "Volt Goat must retain `busy` tag through F30!");

        // Wilson melee hit on Normal Volt Goat deals NO retaliation shock!
        let hp_before = env.player.hp;
        env.player.flinch_ticks = 0;
        env.player.start_swing(env.tick, env.mobs[0].id, env.mobs[0].x, env.mobs[0].z);
        for _ in 0..9 {
            env.step_single_tick();
        }
        assert_eq!(env.player.hp, hp_before, "Normal Volt Goat must NOT shock Wilson on melee hit!");
    }

    // 3. Charged Volt Goat (`41`): electric F12 (`37.5` dry + `20t` stun), melee retaliation shock (`37.5` dry + `20t` stun),
    //    `0.85u` pinhole light in night, Charged-only `ShareTarget(20u, max 3)`, night sleep Retarget wake, `2x meat + goatmilk`!
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(78); // s2_lightninggoat_charged_night
        let mut env = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 1203);
        assert_eq!(env.mobs[0].species, SpeciesId::LightningGoatCharged);
        assert!(env.mobs[0].is_variant_special);
        assert!(env.arena.needs_light);

        // Pinhole 0.85u light makes Charged Volt Goat visible from 15u in pitch dark, while Wilson stays in dark!
        env.player.has_lantern_carried = false;
        env.player.lantern_fuel = 0.0;
        env.player.torch_fuels.clear();
        env.player.hands = WeaponKind::Hambat;
        env.arena.extra_lights.clear();
        env.player.x = 0.0;
        env.player.z = 0.0;
        env.mobs[0].x = 15.0;
        env.mobs[0].z = 0.0;
        env.step_single_tick();
        let obs_dark = env.observe();
        assert_eq!(obs_dark[16], 0.0, "Wilson 15u away from Charged Goat must NOT be in light!");
        assert_eq!(
            obs_dark[OFF_MOBS + 15],
            1.0,
            "Charged Volt Goat 0.85u pinhole light MUST keep `can_see = 1.0` in pitch darkness!"
        );

        // Natural night sleep wakes via RetargetFn when Wilson enters <= 8.0u!
        env.mobs[0].target = MobTarget::None;
        env.mobs[0].natural_sleep = true;
        env.mobs[0].sleep_rem_secs = 2.5;
        env.mobs[0].retarget_ticks = 1;
        env.mobs[0].enter_state(MobState::Sleeping, 99999);
        env.mobs[0].x = 6.0;
        env.step_single_tick();
        assert!(
            env.mobs[0].targeting_player() && env.mobs[0].state == MobState::SleepPst,
            "rev12: Naturally sleeping Charged Volt Goat must wake into SleepPst via RetargetFn at <=8u!"
        );

        // Melee retaliation shock (`lightninggoat.lua:137-151`): 37.5 dry pre-armor -> 7.5 HP through 80% armor + 20t stun,
        // AND per `#403` P0 MUST NOT increment `hits_taken` (avoiding convex hit-penalty inversion on unavoidable thorns)!
        env.player.hp = 150.0;
        env.player.wetness = 0.0;
        env.player.hits_taken = 0;
        env.player.head_armor = Some(ArmorPiece::full(ArmorKind::FootballHat));
        env.player.body_armor = None;
        env.player.flinch_ticks = 0;
        env.player.electrocute_ticks = 0;
        env.player.electrocute_immune_until_tick = 0;
        env.mobs[0].x = 1.8;
        env.mobs[0].z = 0.0;
        env.mobs[0].enter_state(MobState::Idle, 0);
        env.mobs[0].atk_cd_ticks = 60;
        env.mobs[0].atk_cd = 2.0;
        env.player.start_swing(env.tick, env.mobs[0].id, 1.8, 0.0);
        for _ in 0..9 {
            env.step_single_tick();
        }
        assert!(
            (150.0 - env.player.hp - 7.5).abs() < 0.15,
            "rev12: Charged Goat melee retaliation must deal 7.5 HP (37.5 * 0.20) dry, lost={:.2}",
            150.0 - env.player.hp
        );
        assert!(
            env.player.electrocute_ticks >= 18,
            "rev12: Charged Goat melee retaliation must apply 20t electrocute stun (got {})!",
            env.player.electrocute_ticks
        );
        assert_eq!(
            env.player.hits_taken, 0,
            "rev12 P0: Unavoidable Charged Goat thorns retaliation MUST NOT increment hits_taken!"
        );

        // Post-clear loot grace refreshes per pickup up to 15.0s (`450t`) hard cap (`#403` P1)!
        {
            let mut cfg_p = SimConfig::default();
            cfg_p.arena_index = Some(0);
            cfg_p.latency = LatencyConfig::zero();
            cfg_p.scenario_id = Some(43); // s2_beefalo_pair_day (`loot_mode_urgent = true`)
            let mut ep = CombatEnv::new(Arc::clone(&bank), cfg_p, 1205);
            for m in &mut ep.mobs {
                m.hp = 0.0;
                m.enter_state(MobState::Dead, 30);
            }
            ep.player.x = 0.0;
            ep.player.z = 0.0;
            ep.hazards.spawn_loot(1.0, 0.0, LootItem::Meat, true, true);
            ep.hazards.spawn_loot(1.5, 0.0, LootItem::Meat, true, true);
            // Wait 150 ticks (5.0s < 6.0s), pick up 1st meat -> refreshes 6.0s slice!
            for _ in 0..150 {
                ep.step_single_tick();
            }
            assert!(!ep.done, "Must stay alive at 5.0s post-clear while urgent meat remains");
            let _ = ep.observe();
            ep.step(PolicyAction::new(0, VerbAction::PickupLoot0));
            for _ in 0..10 {
                ep.step_single_tick();
            }
            assert_eq!(ep.hazards.urgent_loot_collected, 1, "1st meat pickup must succeed");
            assert!(
                ep.post_clear_loot_ticks < 20 && ep.post_clear_loot_total_ticks >= 150,
                "Pickup must refresh 6.0s slice while total cap advances (slice={}, total={})!",
                ep.post_clear_loot_ticks, ep.post_clear_loot_total_ticks
            );
            // Advance another 120 ticks (total ~285t > 180t old cap, slice ~130t < 180t): must STILL be alive!
            for _ in 0..120 {
                ep.step_single_tick();
            }
            assert!(!ep.done, "Refreshed 6.0s slice must allow >6.0s total active looting!");
            // Now stop picking up -> must expire at 6.0s slice OR 15.0s hard cap with Timeout!
            for _ in 0..200 {
                ep.step_single_tick();
                if ep.done {
                    break;
                }
            }
            assert!(
                ep.done && ep.outcome == Outcome::Timeout && ep.hazards.urgent_loot_lost == 1,
                "Post-clear hard cap / slice expiry must still Timeout + urgent_loot_lost=1!"
            );
        }

        // Herd `ShareTarget(20u, IsChargedGoat, 3)`: hitting Charged Goat shares ONLY to Charged, NEVER to Normal!
        cfg.scenario_id = Some(79); // s2_lightninggoat_herd (2x Charged + 1x Normal)
        let mut eh = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 1204);
        assert_eq!(eh.mobs.len(), 3);
        eh.mobs[0].target = MobTarget::None;
        eh.mobs[1].target = MobTarget::None;
        eh.mobs[2].target = MobTarget::None;
        eh.player.x = 0.0;
        eh.player.z = 0.0;
        eh.mobs[0].x = 1.8; eh.mobs[0].z = 0.0; // Charged #0
        eh.mobs[1].x = 12.0; eh.mobs[1].z = 0.0; // Charged #1 (within 20u!)
        eh.mobs[2].x = 8.0; eh.mobs[2].z = 0.0;  // Normal #2 (within 20u, must NOT share!)
        eh.player.start_swing(eh.tick, eh.mobs[0].id, 1.8, 0.0);
        for _ in 0..9 {
            eh.step_single_tick();
        }
        assert!(eh.mobs[0].targeting_player() && eh.mobs[1].targeting_player(), "Charged herd must share aggro within 20u!");
        assert!(!eh.mobs[2].targeting_player(), "Normal Volt Goat MUST NOT assist Charged Volt Goat on ShareTarget!");

        // Death loot: Charged drops `2x meat` + `1x goatmilk`!
        eh.goal.loot_mode_urgent = true;
        eh.goal.loot_mode_wanted = true;
        eh.mobs[0].hp = 1.0;
        eh.player.flinch_ticks = 0;
        eh.player.electrocute_ticks = 0;
        eh.player.start_swing(eh.tick, eh.mobs[0].id, eh.mobs[0].x, eh.mobs[0].z);
        for _ in 0..9 {
            eh.step_single_tick();
        }
        let meat_drops = eh.hazards.loot.iter().filter(|g| g.alive && g.item == LootItem::Meat).count();
        let milk_drops = eh.hazards.loot.iter().filter(|g| g.alive && g.item == LootItem::GoatMilk).count();
        assert_eq!(meat_drops, 2, "Charged Volt Goat must drop 2x meat!");
        assert_eq!(milk_drops, 1, "Charged Volt Goat must drop 1x goatmilk!");
    }

    // 4. `15 Hz` (`ticks_per_step = 2`, `50±20 ms` RTT) `baseline.rs` tactics verification across ALL rev 12 targets!
    {
        let rtt_15hz = LatencyConfig {
            mean_ms: 50.0,
            jitter_ms: 20.0,
            min_ms: 30.0,
            max_ms: 70.0,
        };
        let run_15hz = |sid: u32, seed: u64| -> (Outcome, u16, f32, f32, u32) {
            let mut cfg = SimConfig::default();
            cfg.scenario_id = Some(sid);
            cfg.arena_index = Some(0);
            cfg.ticks_per_step = 2;
            cfg.latency = rtt_15hz;
            cfg.max_ticks = 0;
            let mut env = CombatEnv::new(Arc::clone(&bank), cfg, seed);
            let mut bot = ScriptedBaseline::with_timing(2, rtt_15hz.mean_ms);
            let mut max_drift = 0.0f32;
            while !env.done {
                let obs = env.observe();
                let mask = env.action_mask();
                let act = bot.act(&obs, &mask.move_ok, &mask.verb_ok);
                env.step(act);
                let drift = (env.player.x - env.start_x).hypot(env.player.z - env.start_z);
                if drift > max_drift {
                    max_drift = drift;
                }
            }
            (env.outcome, env.player.hits_taken, env.sim_time(), max_drift, env.hazards.urgent_loot_collected)
        };

        // (a) 15 Hz 2-hit Tallbird (`sid=5`), Werepig (`sid=7`) & Frankenpig (`sid=8`) shoulder-sidestep,
        //     Normal Volt Goat (`sid=76`), Charged Volt Goat day (`sid=77`), Night Charged Volt Goat (`sid=78`),
        //     Night Tallbird (`sid=80`), Cardinal Bishop ±z (`sid=81`), Firehound step-out (`sid=11`)!
        for &(sid, name, min_wins) in &[
            (5u32, "tallbird_2hit", 3u32),
            (7, "werepig_sidestep", 3),
            (8, "frankenpig_sidestep", 3),
            (11, "firehound_stepout", 3),
            (43, "beefalo_pair_day_synced", 2),
            (44, "beefalo_pair_night_synced", 2),
            (76, "lightninggoat_day", 3),
            (77, "lightninggoat_charged_day", 3),
            (78, "lightninggoat_charged_night", 2),
            (79, "lightninggoat_herd", 2),
            (80, "tallbird_night", 2),
            (81, "bishop_cardinal_z", 3),
        ] {
            let mut wins = 0u32;
            let mut total_hits = 0u32;
            let mut total_t = 0.0f32;
            let mut max_drift_seen = 0.0f32;
            let mut total_urg = 0u32;
            for k in 0..3u64 {
                let (out, hits, t, drift, urg) = run_15hz(sid, 12500 + (sid as u64) * 10 + k);
                if out == Outcome::Won {
                    wins += 1;
                }
                total_hits += hits as u32;
                total_t += t;
                max_drift_seen = max_drift_seen.max(drift);
                total_urg += urg;
            }
            println!(
                "REV12_15HZ_BASELINE sid={sid:2} ({name:<28}): wins={wins}/3 avg_hits={:.2} avg_t={:.1}s max_drift={:.1}u urg_loot={total_urg}",
                total_hits as f32 / 3.0,
                total_t / 3.0,
                max_drift_seen
            );
            assert!(
                wins >= min_wins,
                "rev12 15 Hz baseline must win >= {min_wins}/3 on sid={sid} ({name}), won {wins}/3!"
            );
        }
    }
}

// ===========================================================================
// `SIM_SEMANTICS_REV = 13` Truth Gate — `is_insulated` (`obs[68]`), Per-Mob
// `secs_since_last_attack` (`mob[32]`), Werepig/Frankenpig `Recovery` Parity,
// Zero-Swap `DROP_LANTERN`, Magiluminescence (`yellowamulet`), Glass-Cannon
// Duelist & Anti-Thrash Hooks, and Scenarios `82..=83`!
// ===========================================================================
#[test]
fn truth_gate_rev13_insulation_timing_amulet_and_r6() {
    let bank = test_bank();
    assert!(SIM_SEMANTICS_REV >= 13);
    assert_eq!(SELF_DIM, 69);
    assert_eq!(MOB_FEAT_DIM, 33);
    assert_eq!(OBS_DIM, 965);
    assert_eq!(SCENARIO_COUNT, 87);
    assert_eq!(obs_schema_hash(), OBS_SCHEMA_HASH);
    assert_eq!(engine_fingerprint(), ENGINE_FINGERPRINT);
    println!(
        "REV13_EXACT_HASHES: OBS_SCHEMA_HASH=0x{:016x} ENGINE_FINGERPRINT=0x{:016x}",
        obs_schema_hash(),
        engine_fingerprint()
    );

    // 1. Electric Insulation (`eyebrellahat` / `raincoat` -> `obs[68] = 1.0`, `head_absorb = 0.0`,
    //    ZERO Charged Goat thorns, plain 1.0x goat bite w/ 6t flinch, 0.5x Bishop blast w/ 6t flinch!)
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(82); // s2_lightninggoat_charged_night_insulated
        let mut env = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 1301);
        assert!(env.player.is_insulated() && env.player.head_insulated);
        assert_eq!(env.player.head_absorb(), 0.0, "eyebrellahat has 0.0 armor absorption!");
        assert!((env.player.body_absorb() - 0.80).abs() < 1e-4, "Val sid=82 wears ArmorWood!");
        let obs = env.observe();
        assert_eq!(obs[68], 1.0, "rev13: obs[68] MUST encode is_insulated = 1.0!");
        assert_eq!(obs[42], 0.0, "rev13: eyebrellahat head_absorb must remain 0.0!");

        // (a) Melee hit on Charged Volt Goat while insulated: ZERO thorns damage, ZERO armor wear, ZERO stun!
        env.player.hp = 150.0;
        env.player.wetness = 1.0; // Even soaked!
        let b_dur0 = env.player.body_durability();
        env.player.x = 0.0;
        env.player.z = 0.0;
        env.mobs[0].x = 1.8;
        env.mobs[0].z = 0.0;
        env.mobs[0].enter_state(MobState::Idle, 0);
        env.mobs[0].set_atk_cd(2.0);
        env.player.start_swing(env.tick, env.mobs[0].id, 1.8, 0.0);
        for _ in 0..9 {
            env.step_single_tick();
        }
        assert_eq!(env.player.hp, 150.0, "Insulated Wilson MUST take 0 thorns HP dmg!");
        assert_eq!(env.player.body_durability(), b_dur0, "Insulated Wilson MUST take 0 thorns armor wear!");
        assert_eq!(env.player.electrocute_ticks, 0, "Insulated Wilson MUST NOT be electrocuted by thorns!");

        // (b) Charged Volt Goat F12 outgoing melee hit while insulated: plain 25 raw -> 5.0 HP through 80% armor + 6t flinch (NO 20t electrocute!)
        env.player.hp = 150.0;
        env.player.flinch_ticks = 0;
        env.player.electrocute_ticks = 0;
        env.mobs[0].x = 1.8;
        env.mobs[0].z = 0.0;
        env.mobs[0].target = MobTarget::Player;
        env.mobs[0].atk_cd_ticks = 0;
        env.mobs[0].atk_cd = 0.0;
        env.mobs[0].enter_state(MobState::Idle, 0);
        for _ in 0..14 {
            env.step_single_tick();
        }
        assert!(
            (150.0 - env.player.hp - 5.0).abs() < 0.15,
            "Insulated Wilson hit by Charged Goat must take plain 25*0.20=5.0 HP (lost={:.2})!",
            150.0 - env.player.hp
        );
        assert_eq!(env.player.electrocute_ticks, 0, "Insulated Wilson must NOT enter 20t electrocute on Charged Goat hit!");

        // (c) Bishop electric blast while insulated (`bishop_charge.lua:186`, `BISHOP_INSULATED_DAMAGE_MULT = 0.5`):
        //     40 * 0.5 = 20.0 raw -> 4.0 HP through 80% armor, NO electrocute stun!
        env.player.hp = 150.0;
        env.player.flinch_ticks = 0;
        env.player.electrocute_ticks = 0;
        env.mobs[0].x = 20.0;
        env.hazards.spawn_bishop_blast(999, env.player.x, env.player.z);
        env.step_single_tick();
        assert!(
            (150.0 - env.player.hp - 4.0).abs() < 0.15,
            "Insulated Wilson hit by Bishop blast must take 40*0.5*0.20=4.0 HP (lost={:.2})!",
            150.0 - env.player.hp
        );
        assert_eq!(env.player.electrocute_ticks, 0, "Insulated Wilson must NOT be electrocuted by Bishop blast!");

        // (d) Raincoat (`body_insulated`) also grants `obs[68] = 1.0`, and Slurper knocks off `eyebrellahat`!
        env.player.attach_slurper(555, 200.0, 0, &mut env.hazards);
        assert!(!env.player.is_insulated(), "Slurper head attach must strip eyebrellahat insulation!");
        assert_eq!(env.observe()[68], 0.0);
        env.player.body_armor = None;
        env.player.body_insulated = true;
        assert!(env.player.is_insulated(), "Raincoat (`body_insulated`) must insulate even with slurper on head!");
        assert_eq!(env.observe()[68], 1.0);
    }

    // 2. Per-mob `secs_since_last_attack` (`obs[OFF_MOBS + 32]`) & dual-Beefalo `|dt|` sync visibility!
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(43); // s2_beefalo_pair_day
        let mut env = CombatEnv::new(Arc::clone(&bank), cfg, 1302);
        let obs0 = env.observe();
        assert!(
            (obs0[OFF_MOBS + 32] - 2.0).abs() < 1e-4,
            "Fresh mob before first attack must saturate secs_since_last_attack at 2.0 (12s)!"
        );
        // Trigger Beefalo #0 attack at t0, then Beefalo #1 attack 15 ticks (0.50s) later!
        env.player.x = 0.0;
        env.player.z = 0.0;
        env.mobs[0].x = 2.0; env.mobs[0].z = 0.0;
        env.mobs[1].x = 2.4; env.mobs[1].z = 0.0;
        env.mobs[0].target = MobTarget::Player;
        env.mobs[1].target = MobTarget::Player;
        env.mobs[0].set_atk_cd(0.0);
        env.mobs[1].set_atk_cd(0.5);
        env.step_single_tick(); // Beefalo #0 enters Windup!
        assert_eq!(env.mobs[0].state, MobState::Windup);
        assert!(env.mobs[0].obs_secs_since_last_attack < 0.05, "Rising edge of Windup must reset secs_since_last_attack to 0!");
        // Step 15 ticks -> Beefalo #1 starts Windup (`0.50s` after #0)
        for _ in 0..16 {
            env.step_single_tick();
        }
        let dt_obs = (env.mobs[0].obs_secs_since_last_attack - env.mobs[1].obs_secs_since_last_attack).abs();
        assert!(
            (dt_obs - 0.50).abs() < 0.10,
            "Dual-Beefalo observable |dt| must measure ~0.50s sync offset (got {dt_obs:.3}s)!"
        );
        // After 1.0s more, verify both monotonically count up (never stuck at 0, never leaking hidden atk_cd!)
        let prev0 = env.mobs[0].obs_secs_since_last_attack;
        for _ in 0..30 {
            env.step_single_tick();
        }
        assert!(
            (env.mobs[0].obs_secs_since_last_attack - (prev0 + 1.0)).abs() < 0.12,
            "secs_since_last_attack must advance +1.0s over 30 ticks!"
        );
    }

    // 3. Werepig & Frankenpig `were_atk (7f, AttackActive)` -> `were_atk_pst / halloween_atk_pst (10f, Recovery, atk_tag=1)`!
    for &(sid, windup_f) in &[(7u32, 15u32), (8u32, 11u32)] {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(sid);
        let mut env = CombatEnv::new(Arc::clone(&bank), cfg, 1303);
        env.player.x = 0.0; env.player.z = 0.0;
        env.mobs[0].x = 2.0; env.mobs[0].z = 0.0;
        env.mobs[0].target = MobTarget::Player;
        env.mobs[0].set_atk_cd(0.0);
        env.mobs[0].battlecry_cd = 99.0;
        env.step_single_tick(); // enters Windup
        assert_eq!(env.mobs[0].unified_anim, UnifiedAnim::Windup);
        for _ in 0..windup_f {
            env.step_single_tick();
        }
        assert_eq!(env.mobs[0].state, MobState::Attack);
        assert_eq!(env.mobs[0].unified_anim, UnifiedAnim::AttackActive);
        for _ in 0..7 {
            env.step_single_tick();
        }
        assert_eq!(env.mobs[0].state, MobState::AttackRecover, "sid={sid} must enter AttackRecover after 7f were_atk!");
        assert_eq!(env.mobs[0].unified_anim, UnifiedAnim::Recovery, "sid={sid} were_atk_pst must emit UnifiedAnim::Recovery!");
        assert!(env.mobs[0].is_attack_tag, "sid={sid} were_atk_pst must retain replicated `attack` tag!");
        let obs_rec = env.observe();
        assert_eq!(obs_rec[OFF_MOBS + 16 + UnifiedAnim::Recovery as usize], 1.0);
        // Must NOT reset `secs_since_last_attack` when transitioning Windup -> Attack -> AttackRecover!
        assert!(
            env.mobs[0].obs_secs_since_last_attack >= ((windup_f + 6) as f32) * DT,
            "secs_since_last_attack must stay monotonic across Windup->Attack->AttackRecover!"
        );
    }

    // 4. Zero-swap `DROP_LANTERN`: drops carried lantern straight from inventory WITHOUT unequipping Hambat!
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(82);
        let mut env = CombatEnv::new(Arc::clone(&bank), cfg, 1304);
        assert_eq!(env.player.hands, WeaponKind::Hambat);
        assert!(env.player.has_lantern_carried && env.player.ground_lantern.is_none());
        let _ = env.observe();
        assert!(env.action_mask().verb_ok[VerbAction::DropLantern as usize]);
        env.step(PolicyAction::new(0, VerbAction::DropLantern));
        for _ in 0..4 {
            env.step(PolicyAction::HOLD);
        }
        assert_eq!(env.player.hands, WeaponKind::Hambat, "DROP_LANTERN must keep Hambat equipped (zero hand swap!)");
        assert!(!env.player.has_lantern_carried);
        assert!(
            env.player.ground_lantern.as_ref().map_or(false, |gl| gl.lit),
            "Dropped lantern must immediately turn ON (`mininglantern.lua:121-124`)!"
        );
        assert!(env.player.in_light, "Wilson standing beside dropped lantern must be in light!");
    }

    // 5. Magiluminescence (`yellowamulet`): `1.20x` speed (stacks to `1.32x` RuinsBat & `1.50x` Cane!),
    //    `2.0u` hands-free light, `+2/min` sanity, `480s` fuel, protected from `EQUIP_BEST_BODY_ARMOR` while head armor healthy!
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(23); // cave dark
        let mut env = CombatEnv::new(Arc::clone(&bank), cfg, 1305);
        env.arena.needs_light = true;
        env.arena.extra_lights.clear();
        env.player.has_lantern_carried = false;
        env.player.lantern_fuel = 0.0;
        env.player.torch_fuels.clear();
        env.player.on_road = false;
        env.player.on_web = false;
        env.player.body_armor = None;
        env.player.wearing_backpack = false;
        env.player.wearing_yellowamulet = true;
        env.player.yellowamulet_fuel = YELLOWAMULET_FUEL_SECS;
        env.player.head_armor = Some(ArmorPiece::full(ArmorKind::RuinsHat));
        env.player.spare_body = vec![ArmorPiece::full(ArmorKind::ArmorWood)];
        env.player.has_hambat = true;
        env.player.hambat_freshness = 1.0;
        env.player.hands = WeaponKind::Hambat;
        assert!((env.player.move_speed() - 7.20).abs() < 1e-3, "Hambat + YellowAmulet must be 1.20x = 7.20 u/s!");
        env.player.ruins_bat_uses = RUINS_BAT_USES;
        env.player.hands = WeaponKind::RuinsBat;
        assert!((env.player.move_speed() - 7.92).abs() < 1e-3, "RuinsBat + YellowAmulet must be 1.32x = 7.92 u/s!");
        env.player.has_cane = true;
        env.player.hands = WeaponKind::Cane;
        assert!((env.player.move_speed() - 9.00).abs() < 1e-3, "Cane + YellowAmulet must be 1.50x = 9.00 u/s!");
        // Hands-free light + sanity gain + fuel drain + body-armor guard!
        env.mobs[0].x = 24.0;
        env.player.sanity = 100.0;
        env.arena.needs_light = false; // isolate +2/min dapperness
        let fuel0 = env.player.yellowamulet_fuel;
        for _ in 0..30 {
            env.step_single_tick();
        }
        assert!((fuel0 - env.player.yellowamulet_fuel - 1.0).abs() < 0.05, "YellowAmulet must drain 1.0s/sec!");
        assert!((env.player.sanity - (100.0 + 2.0 / 60.0)).abs() < 0.01, "YellowAmulet must grant +2.0/min sanity!");
        env.arena.needs_light = true;
        env.step_single_tick();
        assert!(env.player.in_light && env.player.personal_light_radius() >= 2.0, "YellowAmulet must provide 2.0u hands-free light!");
        let _ = env.observe();
        assert!(
            !env.action_mask().verb_ok[VerbAction::EquipBestBodyArmor as usize],
            "EQUIP_BEST_BODY_ARMOR must NOT recklessly overwrite worn YellowAmulet while head armor is intact!"
        );
        // Once head armor breaks, emergency body-armor equip becomes legal!
        env.player.head_armor = None;
        let _ = env.observe();
        assert!(
            env.action_mask().verb_ok[VerbAction::EquipBestBodyArmor as usize],
            "Once head armor breaks, EQUIP_BEST_BODY_ARMOR must allow emergency body armor equip!"
        );
    }

    // 6. Optional Glass-Cannon Duelist & Swap-Thrash / Craft-Waste hooks (strictly OFF by default!)
    {
        let def_cfg = SimConfig::default();
        assert!(!def_cfg.glass_cannon_mode);
        assert_eq!(def_cfg.glass_cannon_hit_penalty, 0.0);
        assert_eq!(def_cfg.glass_cannon_zero_hit_bonus, 0.0);
        assert_eq!(def_cfg.glass_cannon_max_hits, 0);
        assert_eq!(def_cfg.swap_thrash_penalty, 0.0);
        assert_eq!(def_cfg.craft_waste_penalty, 0.0);

        // Glass-Cannon preset via JSON: `glass_cannon_max_hits = 1` kills immediately on 1st avoidable hit!
        let mut gc_cfg = SimConfig::default();
        gc_cfg
            .apply_json(r#"{"scenario_id":5,"arena_index":0,"rtt_mean_ms":0,"rtt_jitter_ms":0,"rtt_min_ms":0,"rtt_max_ms":0,"glass_cannon_mode":true,"glass_cannon_max_hits":1,"swap_thrash_penalty":0.5,"craft_waste_penalty":1.0}"#)
            .expect("glass_cannon JSON must parse");
        assert!(gc_cfg.glass_cannon_mode && gc_cfg.glass_cannon_max_hits == 1);
        assert_eq!(gc_cfg.glass_cannon_hit_penalty, 8.0);
        assert_eq!(gc_cfg.glass_cannon_zero_hit_bonus, 24.0);
        let mut egc = CombatEnv::new(Arc::clone(&bank), gc_cfg, 1306);
        egc.player.has_cane = true;
        // Rapid pointless Cane <-> Axe swap thrash without moving or swinging incurs swap_thrash_penalty!
        let _ = egc.observe();
        let _ = egc.step(PolicyAction::new(0, VerbAction::EquipSpeedItem));
        let r_thrash = egc.step(PolicyAction::new(0, VerbAction::EquipBestWeapon)).reward;
        assert!(r_thrash < -0.45, "Rapid stationary swap thrash must incur swap_thrash_penalty (r={r_thrash:.2})!");
        // Wasteful armor craft while already wearing full head + body armor incurs craft_waste_penalty!
        egc.player.head_armor = Some(ArmorPiece::full(ArmorKind::FootballHat));
        egc.player.body_armor = Some(ArmorPiece::full(ArmorKind::ArmorWood));
        egc.player.pigskin_cnt = 1;
        egc.player.rope_cnt = 1;
        egc.player.knows_footballhat = true;
        let _ = egc.observe();
        let r_waste = egc.step(PolicyAction::new(0, VerbAction::CraftArmor)).reward;
        assert!(r_waste < -0.95, "Wasteful armor craft while fully armored must incur craft_waste_penalty (r={r_waste:.2})!");
        // 1st avoidable hit terminates as WilsonDied under glass_cannon_max_hits = 1!
        egc.player.apply_damage_ext(egc.tick, 10.0, false, false, false);
        let res_hit = egc.step(PolicyAction::HOLD);
        assert!(res_hit.done && res_hit.outcome == Outcome::WilsonDied, "glass_cannon_max_hits=1 must terminate on 1st hit!");
    }

    // 7. `15 Hz` baseline reachability on new `rev 13` scenarios `82` (insulated night goat) & `83` (uninsulated evade)!
    {
        let rtt_15hz = LatencyConfig {
            mean_ms: 50.0,
            jitter_ms: 20.0,
            min_ms: 30.0,
            max_ms: 70.0,
        };
        // `82`: s2_lightninggoat_charged_night_insulated -> 3/3 wins, low hits!
        let mut wins_82 = 0u32;
        let mut hits_82 = 0u32;
        for k in 0..3u64 {
            let mut cfg = SimConfig::default();
            cfg.scenario_id = Some(82);
            cfg.arena_index = Some(0);
            cfg.ticks_per_step = 2;
            cfg.latency = rtt_15hz;
            let mut env = CombatEnv::new(Arc::clone(&bank), cfg, 13820 + k);
            let mut bot = ScriptedBaseline::with_timing(2, rtt_15hz.mean_ms);
            while !env.done {
                let o = env.observe();
                let m = env.action_mask();
                let act = bot.act(&o, &m.move_ok, &m.verb_ok);
                env.step(act);
            }
            if env.outcome == Outcome::Won {
                wins_82 += 1;
            }
            hits_82 += env.player.hits_taken as u32;
        }
        println!(
            "REV13_15HZ_BASELINE sid=82 (lightninggoat_charged_insul ): wins={wins_82}/3 avg_hits={:.2}",
            hits_82 as f32 / 3.0
        );
        assert!(wins_82 >= 3, "rev13 sid=82 insulated Charged Goat Night must win 3/3 (got {wins_82}/3)!");

        // `83`: s2_lightninggoat_charged_uninsulated_evade -> 3/3 Escaped!
        let mut esc_83 = 0u32;
        for k in 0..3u64 {
            let mut cfg = SimConfig::default();
            cfg.scenario_id = Some(83);
            cfg.arena_index = Some(0);
            cfg.ticks_per_step = 2;
            cfg.latency = rtt_15hz;
            let mut env = CombatEnv::new(Arc::clone(&bank), cfg, 13830 + k);
            let mut bot = ScriptedBaseline::with_timing(2, rtt_15hz.mean_ms);
            while !env.done {
                let o = env.observe();
                let m = env.action_mask();
                let act = bot.act(&o, &m.move_ok, &m.verb_ok);
                env.step(act);
            }
            if env.outcome == Outcome::Escaped {
                esc_83 += 1;
            }
        }
        println!("REV13_15HZ_BASELINE sid=83 (lightninggoat_uninsul_evade ): escaped={esc_83}/3");
        assert!(esc_83 >= 3, "rev13 sid=83 uninsulated Charged Goat Evade must escape 3/3 (got {esc_83}/3)!");
    }
}

// ===========================================================================
// `SIM_SEMANTICS_REV = 14` Truth Gate — Marotter (`otter`, SpeciesId::Otter=42),
// Killer Bee Swarm (`s2_killerbee_swarm`), Scenarios `84..=86` (`SCENARIO_COUNT=87`),
// and Canonical `SHARD_SURFACE` / `SHARD_CAVES` Lists + C-ABI Exports!
// ===========================================================================
#[test]
fn truth_gate_rev14_marotter_beeswarm_and_shards() {
    let bank = test_bank();
    assert!(SIM_SEMANTICS_REV >= 14);
    assert_eq!(SPECIES_COUNT, 43);
    assert_eq!(OBS_DIM, 965);
    assert_eq!(SCENARIO_COUNT, 87);
    assert_eq!(obs_schema_hash(), 0xa802_4601_7155_474f);
    assert_eq!(engine_fingerprint(), ENGINE_FINGERPRINT);
    println!(
        "REV14_EXACT_HASHES: OBS_SCHEMA_HASH=0x{:016x} ENGINE_FINGERPRINT=0x{:016x}",
        obs_schema_hash(),
        engine_fingerprint()
    );

    // 1. Marotter (`SpeciesId::Otter = 42`) exact Build `768999` stats, mass=10, run-only 6 u/s,
    //    `"bite"` 24f (F15 impact 35 dmg, FULL 0..24f AttackActive + attack/busy tags!), `hit` 11f,
    //    `KeepTarget = 20u`, Pan Flute sleep (36f pre / 32f pst), and `1x meat + 1x smallmeat` + hoard drops!
    {
        let sp = SpeciesId::Otter.spec();
        assert_eq!(SpeciesId::Otter as u8, 42);
        assert_eq!(SpeciesId::from_u8(42), SpeciesId::Otter);
        assert_eq!(sp.prefab, "otter");
        assert_eq!(sp.max_hp, 350.0);
        assert_eq!(sp.damage, 35.0);
        assert_eq!(sp.attack_period, 4.0);
        assert_eq!(sp.attack_range, 3.0);
        assert_eq!(sp.hit_range, 3.0);
        assert_eq!(sp.hit_arc_deg, 360.0);
        assert_eq!(sp.walk_speed, 3.0);
        assert_eq!(sp.run_speed, 6.0);
        assert_eq!(sp.phys_radius, 0.4);
        assert_eq!(sp.sleep_res, 3);
        assert!(!SpeciesId::Otter.is_panflute_immune());
        assert!(sp.burnable && sp.burn_duration_secs == 8.0);

        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(84); // s1_marotter
        let mut env = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 1401);
        assert_eq!(env.mobs.len(), 1);
        assert_eq!(env.mobs[0].species, SpeciesId::Otter);

        // (a) Mass = 10.0 vs Wilson mass = 75.0 character push-out ratio (~88% pushed onto otter!)
        env.mobs[0].target = MobTarget::None;
        env.player.raw_meat_or_egg_cnt = 0;
        env.player.other_meat_cnt = 0;
        env.player.x = 0.0;
        env.player.z = 0.0;
        env.mobs[0].x = 0.20; // overlap: min_d = 0.5 + 0.4 = 0.90u, pen = 0.70u
        env.mobs[0].z = 0.0;
        env.step_single_tick();
        assert!(
            env.mobs[0].x > 0.75 && env.player.x > -0.15,
            "Marotter mass=10 vs Wilson mass=75 must push otter mostly: px={:.3}, mx={:.3}",
            env.player.x, env.mobs[0].x
        );

        // (b) Passive retarget NEVER aggros Wilson on sight when carrying NO meat!
        env.mobs[0].x = 5.0;
        env.mobs[0].z = 0.0;
        env.mobs[0].retarget_ticks = 1;
        for _ in 0..10 {
            env.step_single_tick();
        }
        assert!(
            !env.mobs[0].targeting_player() && env.mobs[0].state == MobState::Idle,
            "Marotter without meat in Wilson inv must NOT passively aggro Wilson!"
        );

        // (c) Exact `"bite"` attack (`24f`, impact `F15`, FULL `0..24f` AttackActive + attack/busy tags, 35 dmg)!
        env.player.hp = 150.0;
        env.player.head_armor = None;
        env.player.body_armor = None;
        env.player.x = 0.0;
        env.player.z = 0.0;
        env.mobs[0].x = 2.0;
        env.mobs[0].z = 0.0;
        env.mobs[0].target = MobTarget::Player;
        env.mobs[0].set_atk_cd(0.0);
        env.mobs[0].enter_state(MobState::Idle, 0);
        env.step_single_tick(); // enters Attack (`bite`, 24f)
        assert_eq!(env.mobs[0].state, MobState::Attack);
        assert_eq!(env.mobs[0].raw_anim_name(), "bite");
        assert_eq!(env.mobs[0].unified_anim, UnifiedAnim::AttackActive);
        assert!(env.mobs[0].is_attack_tag && env.mobs[0].is_busy_tag);
        for _ in 0..14 {
            env.step_single_tick();
        }
        assert_eq!(env.player.hp, 150.0, "Marotter bite must NOT hit before F15!");
        env.step_single_tick(); // F15 impact!
        assert!(
            (150.0 - env.player.hp - 35.0).abs() < 0.1,
            "Marotter F15 bite must deal 35.0 raw dmg (lost={:.2})!",
            150.0 - env.player.hp
        );
        // F16..F23 MUST stay UnifiedAnim::AttackActive with attack & busy tags (`#533`!)
        for _ in 0..7 {
            env.step_single_tick();
            assert_eq!(env.mobs[0].state, MobState::Attack);
            assert_eq!(env.mobs[0].unified_anim, UnifiedAnim::AttackActive);
            assert!(env.mobs[0].is_attack_tag && env.mobs[0].is_busy_tag);
        }
        // F24 exits to Idle with `96t` (`3.20s`) remaining cooldown!
        env.step_single_tick();
        env.step_single_tick();
        assert_eq!(env.mobs[0].state, MobState::Idle);
        assert!(
            env.mobs[0].atk_cd_ticks >= 92 && env.mobs[0].atk_cd_ticks <= 97,
            "Marotter post-bite punish CD must be ~96t (got {})!",
            env.mobs[0].atk_cd_ticks
        );

        // (d) `KeepTarget = 20.0u`: moving >20u away drops combat target!
        env.mobs[0].x = 22.0;
        env.mobs[0].z = 0.0;
        env.step_single_tick();
        assert!(!env.mobs[0].targeting_player(), "Marotter must drop target beyond KeepTarget=20.0u!");

        // (e) `StealCharacterFood` + interruptible `OtterSteal` (`17f`, `"attack"`, F10 `d < 4.0u` 0 dmg -> `taunt` `31f`)!
        env.player.hp = 150.0;
        env.player.raw_meat_or_egg_cnt = 2;
        env.mobs[0].x = 2.4;
        env.mobs[0].z = 0.0;
        env.mobs[0].steal_cd_secs = 0.0;
        env.mobs[0].enter_state(MobState::Idle, 0);
        env.step_single_tick(); // enters OtterSteal (17f, tags = {})
        assert_eq!(env.mobs[0].state, MobState::OtterSteal);
        assert_eq!(env.mobs[0].raw_anim_name(), "attack");
        assert_eq!(env.mobs[0].unified_anim, UnifiedAnim::AttackActive);
        assert!(!env.mobs[0].is_busy_tag && !env.mobs[0].is_attack_tag, "OtterSteal must be tagless/interruptible!");
        for _ in 0..9 {
            env.step_single_tick();
        }
        assert_eq!(env.player.raw_meat_or_egg_cnt, 2, "Steal must NOT fire before F10!");
        env.step_single_tick(); // F10 steal!
        assert_eq!(env.player.raw_meat_or_egg_cnt, 1, "Marotter F10 steal must drop 1 meat from Wilson!");
        assert_eq!(env.player.hp, 150.0, "Marotter steal MUST deal 0 damage!");
        assert!(
            env.hazards.loot.iter().any(|g| g.alive && g.item == LootItem::Meat && !g.reward_eligible),
            "Stolen meat must drop onto ground with reward_eligible=false!"
        );
        for _ in 0..7 {
            env.step_single_tick();
        }
        assert_eq!(env.mobs[0].state, MobState::Taunt, "OtterSteal must transition straight into 31f Taunt!");
        assert_eq!(env.mobs[0].unified_anim, UnifiedAnim::Recovery);
        assert!(env.mobs[0].is_busy_tag, "Marotter Taunt must carry busy tag!");

        // (f) Interrupting `OtterSteal` during F0..F9 cancels steal cleanly into `Hit` (`11f`)!
        env.mobs[0].target = MobTarget::None;
        env.mobs[0].steal_cd_secs = 0.0;
        env.mobs[0].hit_recovery_rem = 0.0;
        env.mobs[0].x = 1.8;
        env.mobs[0].z = 0.0;
        env.mobs[0].enter_state(MobState::OtterSteal, 17);
        let meat_before = env.player.raw_meat_or_egg_cnt;
        let _ = env.mobs[0].take_hit_at(
            env.tick, 27.2, true, false, false, 0.0, 0.0, 1.0, &env.arena, &mut env.hazards, &mut env.rng
        );
        assert_eq!(env.mobs[0].state, MobState::Hit, "Hitting Marotter during OtterSteal must interrupt into Hit!");
        assert_eq!(env.mobs[0].state_dur_ticks, 11, "Marotter Hit must be exact 11f!");
        assert_eq!(env.player.raw_meat_or_egg_cnt, meat_before, "Interrupted OtterSteal must not steal meat!");

        // (g) Pan Flute sleeps Marotter (`sleep_pre 36f`, `sleep_pst 32f`)!
        env.mobs[0].enter_state(MobState::Idle, 0);
        assert!(env.mobs[0].apply_panflute(&mut env.hazards), "Marotter MUST be sleepable by Pan Flute!");
        assert_eq!(env.mobs[0].state, MobState::SleepPre);
        assert_eq!(env.mobs[0].state_dur_ticks, 36);

        // (h) Death loot: `1x meat` + `1x smallmeat` + any hoarded item dropped on death!
        env.hazards.loot.clear();
        env.mobs[0].enter_state(MobState::Idle, 0);
        env.mobs[0].stolen_items[0] = Some((LootItem::Gear(GearItem::Perogies), false));
        env.mobs[0].stolen_item_count = 1;
        env.mobs[0].hp = 1.0;
        env.mobs[0].x = 1.8;
        env.mobs[0].z = 0.0;
        env.player.flinch_ticks = 0;
        env.player.start_swing(env.tick, env.mobs[0].id, 1.8, 0.0);
        for _ in 0..9 {
            env.step_single_tick();
        }
        assert!(!env.mobs[0].alive());
        let meats = env.hazards.loot.iter().filter(|g| g.alive && g.item == LootItem::Meat && g.is_urgent).count();
        let smalls = env.hazards.loot.iter().filter(|g| g.alive && g.item == LootItem::SmallMeat && g.is_urgent).count();
        let hoards = env.hazards.loot.iter().filter(|g| g.alive && g.item == LootItem::Gear(GearItem::Perogies)).count();
        assert_eq!(meats, 1, "Marotter must drop 1x urgent meat!");
        assert_eq!(smalls, 1, "Marotter must drop 1x urgent smallmeat!");
        assert_eq!(hoards, 1, "Marotter must drop hoarded stolen items on death!");
    }

    // 2. Marotter `ShareTarget(20.0u, max 1 ally)` on `on_attacked` AND `on_attack_other`!
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(85); // s2_marotter_coast_pair
        let mut env = CombatEnv::new(Arc::clone(&bank), cfg, 1402);
        // Add a 3rd otter within 20u to verify max_allies == 1 cap!
        let o3 = Mob::spawn(9999, SpeciesId::Otter, 6.0, 0.0, false, false, &mut env.rng);
        env.mobs.push(o3);
        for m in &mut env.mobs {
            m.target = MobTarget::None;
            m.enter_state(MobState::Idle, 0);
        }
        env.player.raw_meat_or_egg_cnt = 0;
        env.player.other_meat_cnt = 0;
        env.player.x = 0.0;
        env.player.z = 0.0;
        env.mobs[0].x = 1.8; env.mobs[0].z = 0.0;
        env.mobs[1].x = 8.0; env.mobs[1].z = 0.0;
        env.mobs[2].x = 10.0; env.mobs[2].z = 0.0;
        env.player.start_swing(env.tick, env.mobs[0].id, 1.8, 0.0);
        for _ in 0..9 {
            env.step_single_tick();
        }
        let aggroed_allies = env.mobs[1..].iter().filter(|m| m.targeting_player()).count();
        assert_eq!(
            aggroed_allies, 1,
            "Marotter ShareTarget(20u, max 1) must call AT MOST 1 ally (got {aggroed_allies})!"
        );

        // Also verify `on_attack_other` ShareTarget(20u, max 1) when otter #0 bites Wilson!
        for m in &mut env.mobs {
            m.target = MobTarget::None;
            m.enter_state(MobState::Idle, 0);
        }
        env.mobs[0].target = MobTarget::Player;
        env.mobs[0].set_atk_cd(0.0);
        env.mobs[0].x = 1.8; env.mobs[0].z = 0.0;
        env.mobs[1].x = 8.0; env.mobs[1].z = 0.0;
        env.mobs[2].x = 10.0; env.mobs[2].z = 0.0;
        for _ in 0..17 {
            env.step_single_tick();
        }
        let bite_allies = env.mobs[1..].iter().filter(|m| m.targeting_player()).count();
        assert_eq!(
            bite_allies, 1,
            "Marotter on_attack_other ShareTarget(20u, max 1) must alert AT MOST 1 ally (got {bite_allies})!"
        );

        // Verify `s2_killerbee_swarm` (`86`): 4 pre-aggroed Killer Bees on Val (`3..=4` randomized)
        let mut cfg_kb = SimConfig::default();
        cfg_kb.arena_index = Some(0);
        cfg_kb.scenario_id = Some(86);
        let e_kb = CombatEnv::new(Arc::clone(&bank), cfg_kb, 1406);
        assert_eq!(e_kb.mobs.len(), 4, "Val s2_killerbee_swarm must spawn 4 Killer Bees!");
        assert!(e_kb.mobs.iter().all(|m| m.species == SpeciesId::Killerbee && m.targeting_player()));
    }

    // 3. Canonical Shard Scenario Lists (`SHARD_SURFACE` & `SHARD_CAVES`) + C-ABI FFI Exports!
    {
        assert_eq!(SHARD_SURFACE.len(), 56);
        assert_eq!(SHARD_CAVES.len(), 43);
        for w in SHARD_SURFACE.windows(2) {
            assert!(w[0] < w[1], "SHARD_SURFACE must be strictly sorted & unique!");
        }
        for w in SHARD_CAVES.windows(2) {
            assert!(w[0] < w[1], "SHARD_CAVES must be strictly sorted & unique!");
        }
        let shared_caves: &[u32] = &[0, 1, 32, 34, 40, 41, 49, 50, 64, 68, 69, 70];
        for s in SCENARIOS {
            let in_surf = SHARD_SURFACE.binary_search(&s.id).is_ok();
            let in_cave = SHARD_CAVES.binary_search(&s.id).is_ok();
            assert_eq!(in_surf, !s.is_cave, "SHARD_SURFACE mismatch on sid={} ({})", s.id, s.name);
            let exp_cave = s.is_cave || shared_caves.contains(&s.id);
            assert_eq!(in_cave, exp_cave, "SHARD_CAVES mismatch on sid={} ({})", s.id, s.name);
            assert!(in_surf || in_cave, "Every scenario 0..87 must belong to at least one shard!");
            let mask = combat_scenario_shard_mask(s.id);
            assert_eq!(mask, (in_surf as u32) | ((in_cave as u32) << 1));
        }
        assert_eq!(combat_scenario_shard_mask(999), 0);
        assert_eq!(combat_shard_scenario_count(0), 56);
        assert_eq!(combat_shard_scenario_count(1), 43);
        assert_eq!(combat_shard_scenario_count(2), 0);
        let mut buf_s = [0u32; 64];
        let mut buf_c = [0u32; 64];
        unsafe {
            assert_eq!(combat_shard_scenario_ids(0, std::ptr::null_mut(), 0), 56);
            assert_eq!(combat_shard_scenario_ids(1, std::ptr::null_mut(), 0), 43);
            assert_eq!(combat_shard_scenario_ids(2, buf_s.as_mut_ptr(), 64), -1);
            let ns = combat_shard_scenario_ids(0, buf_s.as_mut_ptr(), buf_s.len()) as usize;
            let nc = combat_shard_scenario_ids(1, buf_c.as_mut_ptr(), buf_c.len()) as usize;
            assert_eq!(&buf_s[..ns], SHARD_SURFACE);
            assert_eq!(&buf_c[..nc], SHARD_CAVES);
        }
        // JSON `scenario_filter`: `"combat_surface"` / `"combat_caves"` / `"rev14"`
        let mut rng = Rng::seed(1403);
        let mut cfg_s = SimConfig::default();
        cfg_s.apply_json(r#"{"scenario_filter":"combat_surface"}"#).unwrap();
        for _ in 0..40 {
            let sid = dst_combat_sim::scenarios::select_scenario_id(&cfg_s, &mut rng);
            assert!(SHARD_SURFACE.binary_search(&sid).is_ok());
        }
        let mut cfg_c = SimConfig::default();
        cfg_c.apply_json(r#"{"scenario_filter":"combat_caves"}"#).unwrap();
        for _ in 0..40 {
            let sid = dst_combat_sim::scenarios::select_scenario_id(&cfg_c, &mut rng);
            assert!(SHARD_CAVES.binary_search(&sid).is_ok());
        }
    }

    // 4. `15 Hz` (`ticks_per_step = 2`, `50±20ms` RTT) baseline sweep on ALL 3 new `rev 14` scenarios (`84..=86`)!
    {
        let rtt_15hz = LatencyConfig {
            mean_ms: 50.0,
            jitter_ms: 20.0,
            min_ms: 30.0,
            max_ms: 70.0,
        };
        for &(sid, name, min_wins) in &[
            (84u32, "s1_marotter", 3u32),
            (85, "s2_marotter_coast_pair", 3),
            (86, "s2_killerbee_swarm", 3),
        ] {
            let mut wins = 0u32;
            let mut total_hits = 0u32;
            let mut total_t = 0.0f32;
            let mut total_urg = 0u32;
            for k in 0..3u64 {
                let mut cfg = SimConfig::default();
                cfg.scenario_id = Some(sid);
                cfg.arena_index = Some(0);
                cfg.ticks_per_step = 2;
                cfg.latency = rtt_15hz;
                let mut env = CombatEnv::new(Arc::clone(&bank), cfg, 14800 + (sid as u64) * 10 + k);
                let mut bot = ScriptedBaseline::with_timing(2, rtt_15hz.mean_ms);
                while !env.done {
                    let o = env.observe();
                    let m = env.action_mask();
                    let act = bot.act(&o, &m.move_ok, &m.verb_ok);
                    env.step(act);
                }
                if env.outcome == Outcome::Won {
                    wins += 1;
                }
                total_hits += env.player.hits_taken as u32;
                total_t += env.sim_time();
                total_urg += env.hazards.urgent_loot_collected;
            }
            println!(
                "REV14_15HZ_BASELINE sid={sid:2} ({name:<24}): wins={wins}/3 avg_hits={:.2} avg_t={:.1}s urg_loot={total_urg}",
                total_hits as f32 / 3.0,
                total_t / 3.0
            );
            assert!(
                wins >= min_wins,
                "rev14 15 Hz baseline must win >= {min_wins}/3 on sid={sid} ({name}), won {wins}/3!"
            );
        }
    }
}

// ===========================================================================
// `SIM_SEMANTICS_REV = 15` Truth Gate — Dropped Lantern Post-Clear Recovery,
// `SGBeefalo` `graze`/`bellow` Idle-Lock Parity, `80`/`43`/`44` Live Fidelity,
// and `baseline.rs` Teacher Upgrades (`Werepig`/`Frankenpig` + `Beefalo Pair`)!
// ===========================================================================
#[test]
fn truth_gate_rev15_lantern_recovery_beefalo_graze_and_teacher() {
    let bank = test_bank();
    assert_eq!(SIM_SEMANTICS_REV, 15);
    assert_eq!(SPECIES_COUNT, 43);
    assert_eq!(OBS_DIM, 965);
    assert_eq!(SCENARIO_COUNT, 87);
    assert_eq!(
        obs_schema_hash(),
        0xa802_4601_7155_474f,
        "rev 15 MUST keep OBS_SCHEMA_HASH 100% unchanged for direct r7 warm-start!"
    );
    assert_eq!(engine_fingerprint(), 0xefc7_d59b_dea8_4cfa);
    println!(
        "REV15_EXACT_HASHES: OBS_SCHEMA_HASH=0x{:016x} ENGINE_FINGERPRINT=0x{:016x}",
        obs_schema_hash(),
        engine_fingerprint()
    );

    // 1. Dropped Lantern Post-Clear Recovery Gate + Anti-Farming (`lib.rs`, `obs.rs`)
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(80); // s2_tallbird_night (canonical carried lantern!)
        let mut env = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 1501);
        assert!(env.player.has_lantern_carried, "Canonical sid=80 MUST start with carried lantern!");
        assert!(env.arena.extra_lights.is_empty(), "Canonical sid=80 MUST NOT spawn a campfire!");
        assert_eq!(env.player.glow_cnt, 0, "Canonical sid=80 MUST NOT spawn a glowberry!");
        assert!(env.player.torch_cnt() >= 1, "Canonical sid=80 MUST carry a torch!");

        // Drop lantern, kill Tallbird, collect meat -> episode MUST stay ongoing for dropped lantern!
        let _ = env.observe();
        env.step(PolicyAction::new(0, VerbAction::DropLantern));
        for _ in 0..8 {
            env.step_single_tick();
        }
        assert!(env.player.ground_lantern.is_some());
        env.mobs[0].hp = 0.0;
        env.mobs[0].enter_state(MobState::Dead, 30);
        env.hazards.loot.clear();
        for _ in 0..60 {
            env.step_single_tick();
        }
        assert!(
            !env.done && env.post_clear_loot_ticks >= 55,
            "Episode MUST hold post-clear grace while recoverable ground_lantern remains!"
        );

        // `verb_ok[9]` (`PickupLantern`) MUST require `inv_free_slots > 0`!
        let saved_free = env.player.inv_free_slots;
        env.player.inv_free_slots = 0;
        let _ = env.observe();
        assert!(
            !env.action_mask().verb_ok[VerbAction::PickupLantern as usize],
            "PickupLantern mask MUST be false when inv_free_slots == 0!"
        );
        env.player.inv_free_slots = saved_free;
        let _ = env.observe();
        assert!(
            env.action_mask().verb_ok[VerbAction::PickupLantern as usize],
            "PickupLantern mask MUST be true when near ground lantern with free slot!"
        );

        // Picking up lantern pays ZERO loot-collection farming reward (`urgent_loot_collected == 0`),
        // resets `post_clear_loot_ticks = 0`, and finishes as `Outcome::Won`!
        let urg_before = env.hazards.urgent_loot_collected;
        env.step(PolicyAction::new(0, VerbAction::PickupLantern));
        for _ in 0..10 {
            env.step_single_tick();
            if env.done {
                break;
            }
        }
        assert!(env.player.has_lantern_carried && env.player.ground_lantern.is_none());
        assert_eq!(env.hazards.urgent_loot_collected, urg_before, "PickupLantern MUST NOT farm urgent_loot_collected!");
        assert!(env.done && env.outcome == Outcome::Won, "Recovering dropped lantern must complete as Won!");

        // Abandoning dropped lantern past 6s grace -> Timeout + urgent_loot_lost = 1!
        let mut env_ab = CombatEnv::new(Arc::clone(&bank), cfg, 1502);
        let _ = env_ab.observe();
        env_ab.step(PolicyAction::new(0, VerbAction::DropLantern));
        for _ in 0..8 {
            env_ab.step_single_tick();
        }
        env_ab.mobs[0].hp = 0.0;
        env_ab.mobs[0].enter_state(MobState::Dead, 30);
        env_ab.hazards.loot.clear();
        for _ in 0..200 {
            env_ab.step_single_tick();
            if env_ab.done {
                break;
            }
        }
        assert!(
            env_ab.done && env_ab.outcome == Outcome::Timeout && env_ab.hazards.urgent_loot_lost == 1,
            "Abandoning dropped lantern past post-clear grace must Timeout with urgent_loot_lost=1!"
        );
    }

    // 2. `SGBeefalo` `graze`/`bellow` Idle-Lock Parity (`mobs.rs`)
    {
        let mut cfg = SimConfig::default();
        cfg.arena_index = Some(0);
        cfg.latency = LatencyConfig::zero();
        cfg.scenario_id = Some(6); // s1_beefalo
        let mut env = CombatEnv::new(Arc::clone(&bank), cfg, 1503);
        env.player.x = 0.0;
        env.player.z = 0.0;
        env.mobs[0].x = 8.0;
        env.mobs[0].z = 0.0;
        env.mobs[0].target = MobTarget::None;
        env.mobs[0].enter_state(MobState::Idle, 0);

        // Advance idle up to 10s until Beefalo rolls graze/bellow (`85%` per 1-2s roll!)
        let mut saw_lock = false;
        for _ in 0..300 {
            env.step_single_tick();
            if env.mobs[0].beefalo_lock_ticks > 0 {
                saw_lock = true;
                break;
            }
        }
        assert!(saw_lock, "Idle Beefalo MUST roll graze/bellow locomotion lock within 10s!");
        // Lock blocks `OnLocomote` (`run`) even when aggroed at `d = 8u`, emits `UnifiedAnim::Idle`,
        // keeps `is_busy_tag = false`, AND advances `chase_timer` to drop target if > 6.0s!
        env.mobs[0].beefalo_lock_ticks = 210; // 7.0s
        env.mobs[0].target = MobTarget::Player;
        env.mobs[0].chase_active = true;
        env.mobs[0].chase_timer_armed = true;
        env.mobs[0].chase_timer = 0.0;
        let x0 = env.mobs[0].x;
        for _ in 0..30 {
            env.step_single_tick();
        }
        assert_eq!(env.mobs[0].x, x0, "Locked graze/bellow Beefalo MUST NOT locomote!");
        assert_eq!(env.mobs[0].unified_anim, UnifiedAnim::Idle, "graze/bellow MUST emit UnifiedAnim::Idle!");
        assert!(!env.mobs[0].is_busy_tag, "graze/bellow carries canrotate ONLY (no busy tag)!");
        assert!(env.mobs[0].chase_timer >= 0.95, "chase_timer MUST advance during graze/bellow lock!");
        // Stepping past `6.0s` chase timeout drops target cleanly (exact real-DST herd split!)
        for _ in 0..160 {
            env.step_single_tick();
        }
        assert!(!env.mobs[0].targeting_player(), "Beefalo locked >6.0s MUST drop target on chase timeout!");

        // `doattack` breaks lock immediately when Wilson enters <= 3.5u!
        env.mobs[0].beefalo_lock_ticks = 90;
        env.mobs[0].target = MobTarget::Player;
        env.mobs[0].set_atk_cd(0.0);
        env.mobs[0].x = 2.2;
        env.mobs[0].z = 0.0;
        env.step_single_tick();
        assert_eq!(env.mobs[0].state, MobState::Windup, "doattack MUST cancel graze/bellow lock in range!");
        assert_eq!(env.mobs[0].beefalo_lock_ticks, 0);

        // `attacked -> hit` cancels lock immediately into 15f Hit!
        env.mobs[0].enter_state(MobState::Idle, 0);
        env.mobs[0].beefalo_lock_ticks = 90;
        env.mobs[0].x = 8.0;
        let _ = env.mobs[0].take_hit_at(
            env.tick, 27.2, true, false, false, 0.0, 0.0, 1.0, &env.arena, &mut env.hazards, &mut env.rng
        );
        assert_eq!(env.mobs[0].state, MobState::Hit, "attacked MUST cancel graze/bellow into Hit!");
        assert_eq!(env.mobs[0].beefalo_lock_ticks, 0);
    }

    // 3. Scenario Fidelity (`43/44` 100% base-speed `6.0 u/s`, `>=45%` Axe, `>=75%` single-armor, `>=60%` live spacing; `80` `0%` yellowamulet!)
    {
        for &sid in &[43u32, 44u32] {
            let mut axe_cnt = 0usize;
            let mut single_armor_cnt = 0usize;
            let mut wide_sep_cnt = 0usize;
            for k in 0..100u64 {
                let mut cfg = SimConfig::training(2);
                cfg.scenario_id = Some(sid);
                cfg.arena_index = Some(0);
                let e = CombatEnv::new(Arc::clone(&bank), cfg, 15100 + sid as u64 * 100 + k);
                assert!(!e.player.has_cane, "sid={sid} MUST NOT inject Walking Cane!");
                assert!(!e.player.wearing_yellowamulet, "sid={sid} MUST NOT inject YellowAmulet!");
                assert!(
                    (e.player.move_speed() - WILSON_RUN_SPEED).abs() < 0.05 || e.player.on_road || e.player.on_web,
                    "sid={sid} must stay base-speed 6.0 u/s (got {:.2})!",
                    e.player.move_speed()
                );
                if e.player.hands == WeaponKind::Axe {
                    axe_cnt += 1;
                }
                if (e.player.head_armor.is_some() as usize + e.player.body_armor.is_some() as usize) == 1 {
                    single_armor_cnt += 1;
                }
                if e.mobs.len() >= 2 {
                    let sep = (e.mobs[0].x - e.mobs[1].x).hypot(e.mobs[0].z - e.mobs[1].z);
                    if sep >= 9.5 {
                        wide_sep_cnt += 1;
                    }
                }
            }
            assert!(axe_cnt >= 45, "sid={sid} Axe share must be >=45% (got {axe_cnt}/100)!");
            assert!(single_armor_cnt >= 70, "sid={sid} single-armor share must be >=70% (got {single_armor_cnt}/100)!");
            assert!(wide_sep_cnt >= 55, "sid={sid} live wide-spacing share must be >=55% (got {wide_sep_cnt}/100)!");
        }
        let mut lan80 = 0usize;
        for k in 0..50u64 {
            let mut cfg = SimConfig::training(2);
            cfg.scenario_id = Some(80);
            cfg.arena_index = Some(0);
            let e = CombatEnv::new(Arc::clone(&bank), cfg, 15800 + k);
            assert!(!e.player.wearing_yellowamulet, "sid=80 MUST NOT inject YellowAmulet!");
            if e.player.has_lantern_carried {
                lan80 += 1;
            }
        }
        assert!(lan80 >= 30, "sid=80 train must mostly carry lantern (~75%, got {lan80}/50)!");
    }

    // 4. `baseline.rs` `15 Hz, 100±25ms` RTT Teacher Benchmarks (`Werepig`, `Frankenpig`, `Beefalo Pair`, `Tallbird Night`)!
    {
        let rtt_eval = LatencyConfig {
            mean_ms: 100.0,
            jitter_ms: 25.0,
            min_ms: 75.0,
            max_ms: 125.0,
        };
        let mut failures: Vec<String> = Vec::new();
        for &(sid, name, n_seeds, min_wins, max_avg_hits) in &[
            (7u32, "s1_werepig", 8u64, 8u32, 0.50f32),
            (8, "s1_frankenpig", 8, 8, 0.50),
            (43, "s2_beefalo_pair_day", 8, 7, 3.50),
            (44, "s2_beefalo_pair_dusk_night", 8, 7, 5.00),
            (80, "s2_tallbird_night", 6, 5, 4.00),
        ] {
            let mut wins = 0u32;
            let mut total_hits = 0u32;
            let mut total_t = 0.0f32;
            let mut lan_recovered = 0u32;
            for k in 0..n_seeds {
                let mut cfg = SimConfig::default();
                cfg.scenario_id = Some(sid);
                cfg.arena_index = Some(0);
                cfg.ticks_per_step = 2;
                cfg.latency = rtt_eval;
                let mut env = CombatEnv::new(Arc::clone(&bank), cfg, 15900 + (sid as u64) * 20 + k);
                let mut bot = ScriptedBaseline::with_timing(2, rtt_eval.mean_ms);
                while !env.done {
                    let o = env.observe();
                    let m = env.action_mask();
                    let act = bot.act(&o, &m.move_ok, &m.verb_ok);
                    env.step(act);
                }
                if env.outcome == Outcome::Won {
                    wins += 1;
                    if env.player.has_lantern_carried && env.player.ground_lantern.is_none() {
                        lan_recovered += 1;
                    }
                }
                total_hits += env.player.hits_taken as u32;
                total_t += env.sim_time();
            }
            let avg_h = total_hits as f32 / n_seeds as f32;
            println!(
                "REV15_15HZ_100MS sid={sid:2} ({name:<26}): wins={wins}/{n_seeds} avg_hits={avg_h:.2} avg_t={:.1}s lan_rec={lan_recovered}",
                total_t / n_seeds as f32
            );
            if wins < min_wins {
                failures.push(format!("sid={sid} ({name}): wins {wins}/{n_seeds} < {min_wins}"));
            }
            if avg_h > max_avg_hits {
                failures.push(format!("sid={sid} ({name}): avg_hits {avg_h:.2} > {max_avg_hits:.2}"));
            }
            if sid == 80 && lan_recovered != wins {
                failures.push(format!("sid=80: lan_rec {lan_recovered} != wins {wins}"));
            }
        }
        assert!(failures.is_empty(), "rev15 teacher benchmark failures:\n{}", failures.join("\n"));
    }
}
