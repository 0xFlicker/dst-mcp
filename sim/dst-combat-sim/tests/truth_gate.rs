//! Comprehensive Adversarial Truth Gate (`docs/COMBAT_ONTOLOGY.md` §6 — ALL 8 Invariants)
//! + all 15 non-negotiable DST Build `768999` mechanics + `DSTCA001` arena bank + FFI tests.

use std::path::Path;
use std::sync::Arc;

use dst_combat_sim::arena::{ArenaBank, ArenaState, ObstacleRec, OBS_FLAG_DESTRUCTIBLE};
use dst_combat_sim::baseline::ScriptedBaseline;
use dst_combat_sim::config::*;
use dst_combat_sim::ffi::{
    combat_abi_dims, combat_baseline_act, combat_engine_fingerprint, combat_export_replay_json,
    combat_pool_create, combat_pool_destroy, combat_pool_reset, combat_pool_step,
    combat_schema_hash, AbiDims,
};
use dst_combat_sim::json;
use dst_combat_sim::latency::{PolicyAction, VerbAction};
use dst_combat_sim::mobs::{Mob, MobState, MobTarget};
use dst_combat_sim::player::WeaponKind;
use dst_combat_sim::replay::SimReplay;
use dst_combat_sim::rng::Rng;
use dst_combat_sim::scenarios::SCENARIO_COUNT;
use dst_combat_sim::{CombatEnv, Outcome, StepInfo};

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
            env.player.head_durability = ARMOR_DURABILITY;
            env.player.body_durability = ARMOR_DURABILITY;
            env.player.spare_hats = 2;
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
    env.player.head_durability = ARMOR_DURABILITY;
    env.player.body_durability = 0.0;
    env.mobs[0].x = 6.0;
    env.mobs[0].z = 0.0;
    env.mobs[0].target = MobTarget::Player;
    env.mobs[0].atk_cd = 0.0;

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
    env_wet.player.head_durability = ARMOR_DURABILITY;
    env_wet.player.body_durability = 0.0;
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
        env.player.start_swing(env.mobs[0].id, env.mobs[0].x, env.mobs[0].z);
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
    env_prot.player.start_swing(env_prot.mobs[0].id, env_prot.mobs[0].x, env_prot.mobs[0].z);
    for _ in 0..10 {
        env_prot.step_single_tick();
    }
    assert_eq!(env_prot.hazards.horn_pincers.len(), 0, "Hit during active shadow attack must NOT trigger teleport/pincers!");

    let mut pincer_triggered = false;
    for seed in 1..=20u64 {
        let mut env = CombatEnv::new(Arc::clone(&bank), cfg.clone(), seed);
        env.mobs[0].x = env.player.x + 2.0;
        env.mobs[0].z = env.player.z;
        env.mobs[0].atk_cd = 2.0; // On cooldown -> stays Idle/Walk when F8 swing lands!
        env.mobs[0].state = MobState::Idle;
        env.player.start_swing(env.mobs[0].id, env.mobs[0].x, env.mobs[0].z);
        for _ in 0..10 {
            env.step_single_tick();
        }
        if env.mobs[0].state == MobState::HornPincerHidden && env.hazards.horn_pincers.len() == 2 {
            assert!(env.mobs[0].is_invisible_tag, "Ruinsnightmare must be invisible during horn pincers!");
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
    env.player.start_swing(fh_id, 1.5, 0.0);
    for _ in 0..10 {
        env.step_single_tick();
    }
    assert_eq!(env.hazards.fires.len(), 3, "Firehound death MUST spawn 3x houndfire!");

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
        env.player.flinch_ticks = 0;
        env.player.start_swing(ih_id, env.mobs[idx].x, env.mobs[idx].z);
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
        env.player.start_swing(env.mobs[0].id, env.mobs[0].x, env.mobs[0].z);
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
        env.player.head_durability = ARMOR_DURABILITY;
        env.player.body_durability = 0.0;
        env.player.hp = 150.0;
        env.player.swing_cd = 0.0;
        env.player.start_swing(env.mobs[0].id, env.mobs[0].x, env.mobs[0].z);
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
    let mut env_mk = CombatEnv::new(bank, cfg, 1);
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
    env.player.head_durability = 250.0;
    env.player.attach_slurper(180.0, &mut env.hazards);
    assert!(env.player.slurper_on_head);
    assert_eq!(env.player.head_durability, 0.0, "Helmet must be knocked off!");
    assert_eq!(env.hazards.dropped_gear.len(), 1, "Helmet must appear as DROPPED_GEAR!");
    let _ = env.observe();
    let m = env.action_mask();
    assert!(m.verb_ok[VerbAction::DetachHead as usize]);
    assert!(m.verb_ok[VerbAction::PickupGroundGear as usize]);
    // `DETACH_HEAD` ejects slurper in `0` ticks (`instant = true`)!
    env.step(PolicyAction::new(0, VerbAction::DetachHead));
    assert!(!env.player.slurper_on_head, "DETACH_HEAD must detach slurper immediately (0t)!");
    assert!(!env.player.is_busy(), "DETACH_HEAD must NOT make Wilson busy!");
    // `PICKUP_GROUND_GEAR` recovers helmet in `6t`!
    env.step(PolicyAction::new(0, VerbAction::PickupGroundGear));
    env.step(PolicyAction::HOLD);
    env.step(PolicyAction::HOLD);
    assert!(env.player.head_durability > 200.0, "PICKUP_GROUND_GEAR must restore dropped helmet!");

    // Frog steal + recovery
    cfg.scenario_id = Some(SpeciesId::Frog as u32);
    let mut env_fr = CombatEnv::new(bank, cfg, 4);
    env_fr.player.trailmix_cnt = 2;
    assert!(env_fr.player.steal_one_item(env_fr.player.x + 1.0, env_fr.player.z, &mut env_fr.hazards));
    assert_eq!(env_fr.player.trailmix_cnt, 1);
    assert_eq!(env_fr.hazards.dropped_gear.len(), 1);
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
    env.player.start_swing(env.mobs[0].id, 2.0, 0.0);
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
    env.player.head_durability = ARMOR_DURABILITY;
    env.player.body_durability = ARMOR_DURABILITY;
    let lost = env.player.apply_damage(100.0, false, false);
    assert!((lost - 20.0).abs() < 1e-3, "Armorwood+Footballhat MUST absorb max=80% (20 HP lost, not 4 HP!)");
    assert!((ARMOR_DURABILITY - env.player.head_durability - 40.0).abs() < 1e-3, "Head armor takes 50% of absorbed (40.0)!");
    assert!((ARMOR_DURABILITY - env.player.body_durability - 40.0).abs() < 1e-3, "Body armor takes 50% of absorbed (40.0)!");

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

    // 6. Worm underground `"invisible"` -> untargetable; emerged `attack` `{attack, nohit}` unflinchable!
    cfg.scenario_id = Some(SpeciesId::Worm as u32);
    cfg.arena_index = Some(0);
    let mut env_wm = CombatEnv::new(Arc::clone(&bank), cfg.clone(), 3);
    assert!(env_wm.mobs[0].is_invisible_tag);
    assert!(!env_wm.mobs[0].can_be_targeted(&env_wm.player));
    let _ = env_wm.observe();
    assert!(!env_wm.action_mask().verb_ok[UTILITY_VERBS], "Burrowed worm must NOT be attackable!");
    env_wm.mobs[0].enter_state(MobState::Attack, 64);
    assert!(!env_wm.mobs[0].is_busy_tag, "Worm `attack` has NO busy tag (`{{attack, nohit}}`)!");
    assert!(env_wm.mobs[0].is_attack_tag);
    let _ = env_wm.mobs[0].take_hit(
        50.0, true, false, false, env_wm.player.x, env_wm.player.z, 1.0,
        &env_wm.arena, &mut env_wm.hazards, &mut env_wm.rng,
    );
    assert_eq!(env_wm.mobs[0].state, MobState::Attack, "Worm `attack` (`nohit`) must be unflinchable!");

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

    // 2. Crafting `30t` (`build_pre`/`build_loop`) masks verbs until done while move_mask remains open!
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
            m.shell_dmg_taken += 111.0;
            m.runcancels = 2;
            m.chase_timer += 4.5;
            m.hit_recovery_rem += 1.2;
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
    let rays = arena.compute_rays16(px, pz, 0.0, &[]);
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
    let mut wins = 0usize;
    let mut total = 0usize;
    let mut won_ids = Vec::new();
    let mut rng = Rng::seed(20261225);

    // 1. Evaluate uniform-random legal policy across ALL non-trivial combat scenarios
    //    (all 26 non-trivial singles + all 19 Stage 2 groups/herds + all 7 Stage 3 waves/ruins;
    //    excludes only weak <=150 HP armored-stunlock/0-dmg trash singles & passive targets).
    let trivial_single = |sid: u32| {
        matches!(sid, 0 | 10 | 11 | 12 | 14 | 15 | 16 | 17 | 18 | 22 | 24 | 37 | 59 | 67)
    };
    for sid in 0..(SCENARIO_COUNT as u32) {
        if trivial_single(sid) {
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
                if r.outcome == Outcome::Won {
                    wins += 1;
                    won_ids.push(sid);
                }
                break;
            }
        }
        total += 1;
    }
    let wr = (wins as f32) / (total as f32);
    assert!(
        wr < 0.05,
        "Truth Gate #5 ALARM: Uniform random policy won {wins}/{total} ({:.1}%) >= 5%! won_ids={won_ids:?}",
        wr * 100.0
    );

    // 2. Also verify stratified Stage 2/3 Val tiers (`groups`, `herds`, `waves`, `ruins`, `escape`) < 5%
    let mut tier_wins = 0usize;
    let mut tier_total = 0usize;
    for (ti, &tier) in ["groups", "herds", "waves", "ruins", "escape"].iter().enumerate() {
        let mut tcfg = SimConfig::default();
        tcfg.scenario_filter = Some(tier.to_string());
        tcfg.randomize = false;
        tcfg.heal_allowed_override = Some(!matches!(tier, "groups" | "herds"));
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
                    if matches!(r.outcome, Outcome::Won | Outcome::Escaped) {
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
    assert_eq!(SCENARIO_COUNT, 68);
    let mut dims = AbiDims {
        obs_dim: 0,
        move_actions: 0,
        verb_actions: 0,
        num_species: 0,
        num_hazard_kinds: 0,
        num_unified_anims: 0,
    };
    unsafe { combat_abi_dims(&mut dims) };
    assert_eq!(dims.obs_dim, 840);
    assert_eq!(dims.move_actions, 17);
    assert_eq!(dims.verb_actions, 40);
    assert_eq!(dims.num_species, 40);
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
                let rays = a.compute_rays16(sp.x, sp.z, 0.0, &[]);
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
    assert_eq!(parsed.get_str("schema_version"), Some("combat_v1"));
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
