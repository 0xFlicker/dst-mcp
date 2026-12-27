//! All 6 mandatory $0 Adversarial Truth Gate tests + regression tests for every
//! physics/contract edge case (integer tick deadlines, state_hash completeness,
//! STOP pursuit cancel, swing item exclusivity, terminal delivery, JSON hardening).

use dst_ag_sim::arena::{Arena, FlowerLight, FlowerLightState};
use dst_ag_sim::baseline::ScriptedBaseline;
use dst_ag_sim::config::OBS_DIM as OBS_CHECK;
use dst_ag_sim::config::*;
use dst_ag_sim::guardian::{AgState, AgTarget};
use dst_ag_sim::json;
use dst_ag_sim::latency::{LatencyQueue, PolicyAction, VerbAction};
use dst_ag_sim::player::{HandItem, ShortActionKind, SwingTarget};
use dst_ag_sim::rng::Rng;
use dst_ag_sim::shadows::{Shadow, ShadowKind, Tentacle, TentacleState};
use dst_ag_sim::spiders::{Spider, SpiderTarget};
use dst_ag_sim::{ArenaEnv, Outcome};

// Reviewed immutable schema & engine locks (update intentionally when schema/tuning changes).
const PINNED_OBS_SCHEMA_HASH: u64 = 0x1450_6574_103c_945d;
const PINNED_ENGINE_FINGERPRINT: u64 = 0xc3d9_8e47_64b0_13f8;

// ---------------------------------------------------------------------------
// Truth Gate #1 — Reachability (10,000 -> 0 HP under 180 ms Lag-Comp-OFF RTT)
// ---------------------------------------------------------------------------
#[test]
fn truth_gate_1_reachability_baseline_kills_ag_under_180ms_rtt() {
    let mut cfg = SimConfig::default();
    cfg.latency = LatencyConfig::fixed_ms(180.0);
    let mut wins = 0usize;
    let mut best_dmg = 0.0f32;
    let mut details = Vec::new();

    for seed in 1..=3000u64 {
        let mut env = ArenaEnv::new(cfg.clone(), seed);
        let mut bot = ScriptedBaseline::new();
        let mut obs = env.observe();
        let mut steps = 0usize;
        while !env.done && steps < 9000 {
            let (act, _) = bot.act(&obs);
            let res = env.step(act);
            obs = res.obs;
            assert_eq!(env.takeovers, 0, "Takeovers must stay 0 during winning run!");
            steps += 1;
        }
        best_dmg = best_dmg.max(env.ag.total_damage_taken);
        if env.ag.total_damage_taken >= 5000.0 || env.outcome.is_win() {
            details.push(format!(
                "seed={seed}:{:?}(t={:.0}s,hp={:.0},ag_hp={:.0},cs={},ls={},shk={})",
                env.outcome,
                env.sim_time(),
                env.player.hp,
                env.ag.hp,
                env.ag.column_stuns,
                env.ag.leap_stuns,
                env.shadow_kills
            ));
        }
        if env.outcome == Outcome::ChestOpened {
            wins += 1;
            break;
        }
    }
    assert!(
        wins >= 1,
        "Truth Gate #1 FAILED: Scripted baseline must kill AG & open chest (Outcome::ChestOpened) under 180 ms RTT using only the {OBS_DIM}-float obs! wins={wins}/3000 best_dmg={best_dmg:.0} top=[{}]",
        details.join(", ")
    );
}

// ---------------------------------------------------------------------------
// Truth Gate #2 — Zero-Takeover & Zero Hidden-State Leakage (reset + mid-episode)
// ---------------------------------------------------------------------------
#[test]
fn truth_gate_2_zero_takeover_and_no_hidden_ag_hp_in_obs() {
    assert_eq!(OBS_CHECK, 196);
    assert_eq!(VERB_ACTIONS, 18);
    let mut cfg = SimConfig::default();
    cfg.latency = LatencyConfig::fixed_ms(180.0);

    // 1. Reset check: different seeds, hidden AG HP/target, hidden flower timer, hidden spider HP/target, hidden web count & ground torch fuel.
    let mut env_a = ArenaEnv::new(cfg.clone(), 42);
    let mut env_b = ArenaEnv::new(cfg.clone(), 9999);
    env_a.ag.hp = 9950.0;
    env_b.ag.hp = 6100.0;
    env_a.ag.total_damage_taken = 50.0;
    env_b.ag.total_damage_taken = 3900.0;
    env_a.ag.target = AgTarget::Wilson;
    env_b.ag.target = AgTarget::Spider(9001);
    env_a.arena.flowers[0].state_timer = 12.0;
    env_b.arena.flowers[0].state_timer = 88.0;
    env_a.arena.dropper_web.children_inside = 1;
    env_b.arena.dropper_web.children_inside = 3;
    let _ = env_a.arena.spawn_ground_torch(-632.0, 562.0, -632.0, 562.0, 12.0, 0.5, 5.0);
    let _ = env_b.arena.spawn_ground_torch(-632.0, 562.0, -632.0, 562.0, 72.0, 0.5, 5.0);
    env_a.arena.ground_torches[0].landed = true;
    env_b.arena.ground_torches[0].landed = true;
    let mut sp_a = Spider::spawn_with_period(9001, -630.0, 560.0, SpiderTarget::Wilson, 5.0);
    sp_a.drop_rem = 0.0;
    sp_a.hp = 390.0;
    let mut sp_b = sp_a.clone();
    sp_b.hp = 5.0;
    sp_b.target = SpiderTarget::Ag;
    env_a.spiders.push(sp_a);
    env_b.spiders.push(sp_b);
    assert_eq!(
        env_a.observe(),
        env_b.observe(),
        "Observation vector must be identical regardless of hidden AG/spider HP or target, ground torch fuel, flower timer, web count, or RNG!"
    );

    // 1b. F-001: Out-of-observation (>30u) spiders & shadows must NEVER leak into obs OR action_mask under fresh glow!
    let mut far_a = ArenaEnv::new(cfg.clone(), 43);
    far_a.arena.flowers.clear();
    far_a.player.x = -650.0;
    far_a.player.z = 544.0;
    far_a.player.glow_rem = 58.0; // fresh glow grants unrestricted combat vision
    far_a.player.update_lighting(&far_a.arena, None);
    let mut far_b = far_a.clone();
    let mut sp_far = Spider::spawn_with_period(9002, -619.0, 544.0, SpiderTarget::Wilson, 5.0); // 31.0u East
    sp_far.drop_rem = 0.0;
    far_b.spiders.push(sp_far);
    far_b.shadows.push(Shadow::spawn(9003, ShadowKind::Terrorbeak, -619.0, 544.0));
    far_b.shadows.push(Shadow::spawn(9004, ShadowKind::CrawlingHorror, -619.0, 544.0));
    assert_eq!(far_a.observe(), far_b.observe(), "Out-of-range (>30u) entities must not alter obs!");
    assert_eq!(far_a.action_mask().verb_ok, far_b.action_mask().verb_ok, "Out-of-range (>30u) entities must not leak via action_mask!");
    assert!(!far_b.action_mask().verb_ok[2] && !far_b.action_mask().verb_ok[3] && !far_b.action_mask().verb_ok[16]);

    // 1c. F-002: Attack masks (verbs 1,2,3,16) must match issue_attack_target across flinch, short action, cooldown, active chaining, and darkness!
    let mut em = ArenaEnv::new(cfg.clone(), 44);
    em.arena.flowers.clear();
    em.player.x = -634.0;
    em.player.z = 562.0;
    em.player.hands = HandItem::Lantern;
    em.player.lantern_fuel = LANTERN_FULL_SECS;
    em.player.update_lighting(&em.arena, None);
    em.ag.x = -630.0;
    em.ag.z = 562.0;
    em.shadows.push(Shadow::spawn(9010, ShadowKind::Terrorbeak, -632.0, 562.0));
    em.shadows.push(Shadow::spawn(9011, ShadowKind::CrawlingHorror, -636.0, 562.0));
    let mut sp_m = Spider::spawn_with_period(9012, -634.0, 564.0, SpiderTarget::Wilson, 5.0);
    sp_m.drop_rem = 0.0;
    em.spiders.push(sp_m);
    let m_ok = em.action_mask();
    assert!(m_ok.verb_ok[1] && m_ok.verb_ok[2] && m_ok.verb_ok[3] && m_ok.verb_ok[16]);
    // Busy via flinch -> all 4 attack verbs masked
    em.player.flinch_rem = 0.1;
    let m_fl = em.action_mask();
    assert!(!m_fl.verb_ok[1] && !m_fl.verb_ok[2] && !m_fl.verb_ok[3] && !m_fl.verb_ok[16]);
    em.player.flinch_rem = 0.0;
    // Busy via short_action -> all 4 attack verbs masked
    em.player.short_action = Some(ShortActionKind::RefuelLantern);
    em.player.short_action_ticks = 3;
    let m_sa = em.action_mask();
    assert!(!m_sa.verb_ok[1] && !m_sa.verb_ok[2] && !m_sa.verb_ok[3] && !m_sa.verb_ok[16]);
    em.player.short_action = None;
    em.player.short_action_ticks = 0;
    // Inactive swing cooldown -> all 4 attack verbs masked
    em.player.swing_cd = 0.2;
    let m_cd = em.action_mask();
    assert!(!m_cd.verb_ok[1] && !m_cd.verb_ok[2] && !m_cd.verb_ok[3] && !m_cd.verb_ok[16]);
    // Active swing chaining -> all 4 attack verbs allowed even if swing_cd > 0
    em.player.swing_active = true;
    let m_ch = em.action_mask();
    assert!(m_ch.verb_ok[1] && m_ch.verb_ok[2] && m_ch.verb_ok[3] && m_ch.verb_ok[16]);
    em.player.swing_active = false;
    em.player.swing_cd = 0.0;
    // Darkness -> all 4 attack verbs masked (including AttackAg!)
    em.player.hands = HandItem::Hambat;
    em.player.lantern_fuel = 0.0;
    em.player.glow_rem = 0.0;
    em.player.update_lighting(&em.arena, None);
    let m_dk = em.action_mask();
    assert!(!m_dk.verb_ok[1] && !m_dk.verb_ok[2] && !m_dk.verb_ok[3] && !m_dk.verb_ok[16]);

    // 2. Mid-episode check: run ScriptedBaseline for 120 steps (active encounter), clone, perturb
    //    hidden AG HP / total_damage_taken / RNG words, and assert obs remains bit-identical
    //    and takeovers stay 0 throughout!
    let mut env = ArenaEnv::new(cfg.clone(), 428);
    let mut bot = ScriptedBaseline::new();
    let mut obs = env.observe();
    for _ in 0..120 {
        let (act, _) = bot.act(&obs);
        obs = env.step(act).obs;
        assert_eq!(env.takeovers, 0);
    }
    let mut perturbed = env.clone();
    perturbed.ag.hp = if env.ag.phase2 { 150.0 } else { 6050.0 };
    perturbed.ag.total_damage_taken += 1234.0;
    perturbed.rng = Rng::seed(777_777);
    assert_eq!(
        env.observe(),
        perturbed.observe(),
        "Mid-episode obs must never leak hidden AG HP, damage dealt, or RNG state!"
    );

    // 3. HOLD episode still stays 0 takeovers.
    let mut hold_env = ArenaEnv::new(cfg, 123);
    for _ in 0..9000 {
        let r = hold_env.step(PolicyAction::HOLD);
        assert_eq!(hold_env.takeovers, 0);
        if r.done {
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// Truth Gate #3 — Opponent Fairness (Exact Tick Deadlines, Charge, Chain Targeting)
// ---------------------------------------------------------------------------
#[test]
fn truth_gate_3_opponent_fairness_and_mechanics_parity() {
    assert_eq!(AG_MAX_HP, 10_000.0);
    assert_eq!(AG_PHASE2_HP, 6_000.0);
    assert_eq!(AG_WALK_SPEED, 5.0);
    assert_eq!(AG_CHARGE_SPEED, 17.0);
    assert_eq!(AG_CHARGE_HIT_RADIUS, 4.10);
    assert_eq!(AG_PAW_LOOP_TICKS, 45);
    assert_eq!(AG_MELEE_HIT_TICKS, 16);
    assert_eq!(AG_MELEE_DUR_TICKS, 32);
    assert_eq!(AG_MELEE_TRIGGER_DIST, 4.10);
    assert_eq!(AG_HASRAMMED_MELEE_DIST, 5.80);
    assert_eq!(AG_RAMMED_COOLDOWN_SECS, 3.00);
    assert_eq!(AG_CLOSE_TO_PILLAR_RADIUS, 4.00);
    assert_eq!(AG_CHARGE_MAX_DIST, 25.0);
    assert_eq!(AG_CHARGE_MAX_TICKS, 105);
    assert_eq!(AG_CHARGE_GIVEUP_DIST, 10.0);
    assert_eq!(AG_GORE_DUR_TICKS, 18);
    assert_eq!(AG_LEAP_MAX_RANGE, 15.0);
    assert_eq!(AG_STUN_PRE_TICKS, 16);
    assert_eq!(AG_STUN_JUMP_PRE_TICKS, 14);
    assert_eq!(AG_STUN_PST_TICKS, 74);
    assert_eq!(AG_LEAP_LOCK_TICKS, 30);
    assert_eq!(AG_LEAP_LAUNCH_TICKS, 45);
    assert_eq!(AG_LEAP_AIR_TICKS, 16);
    assert_eq!(AG_JUMP_ATK_PST_TICKS, 22);
    assert_eq!(AG_TAUNT_TICKS, 40);
    assert_eq!(AG_LEAP_RING2_START_TICK, 8);
    assert_eq!(AG_LEAP_RING2_END_TICK, 12);
    assert_eq!(AG_LEAP_OVERSHOOT, 2.00);
    assert_eq!(AG_LEAP_RING1_RADIUS, 4.00);
    assert_eq!(AG_LEAP_RING2_RADIUS, 5.35);
    assert_eq!(PILLAR_PERM_AG_COLLIDE, 4.15);
    assert_eq!(PILLAR_FALLEN_AG_COLLIDE, 2.80);
    assert_eq!(PILLAR_FALLING_SECS, 1.40);
    assert_eq!(PILLAR_FALLING_RAW_DAMAGE, 40.0);
    assert_eq!(CAVEIN_MIN_PER_SLAM, 3);
    assert_eq!(CAVEIN_MAX_PER_SLAM, 4);
    assert_eq!(TENTACLE_RAW_DAMAGE, 60.0);
    assert_eq!(TENTACLE_BLOOD_DELAY_SECS, 21.0 / 30.0);
    assert_eq!(TENTACLE_BREACH_PRE_SECS, 0.67);
    assert_eq!(TENTACLE_LIFETIME_SECS, 30.0);
    assert_eq!(TENTACLE_HIT1_TICK, 7);
    assert_eq!(TENTACLE_HIT2_TICK, 17);
    assert_eq!(TENTACLE_ATK_WINDUP_SECS, 0.95);
    assert_eq!(TENTACLE_ATK_LOOP_TICKS, 120);
    assert_eq!(TENTACLE_ATK_PST_SECS, 2.10);
    assert_eq!(TENTACLE_STOPATTACK_RANGE, 6.0);
    assert_eq!(TENTACLE_CHECK_TICKS, 6);
    assert_eq!(CRAWLER_ATK_DUR_SECS, 26.0 / 30.0);
    assert_eq!(BEAK_ATK_DUR_SECS, 22.0 / 30.0);
    assert_eq!(SHADOW_ANIMQUEUEOVER_SECS, 1.10);
    assert_eq!(WILSON_MOVE_SPEED, 6.0);
    assert_eq!(WILSON_CHAIN_FRAME_SECS, 14.0 / 30.0);
    assert_eq!(LANTERN_MIN_RADIUS, 3.0);
    assert_eq!(LANTERN_MAX_RADIUS, 5.0);
    assert_eq!(TORCH_LIGHT_RADIUS, 2.0);
    assert_eq!(AG_BURN_SECS, 10.0);
    assert_eq!(CHARLIE_RAW_DAMAGE, 100.05);

    // 1. Exact leap target lock at tick 30 (NOT tick 29) + exact signed +2.0u South overshoot + launch at tick 45.
    let mut cfg = SimConfig::default();
    cfg.latency = LatencyConfig::zero();
    let mut env = ArenaEnv::new(cfg.clone(), 7);
    env.ag.take_damage(4500.0); // -> 5500 HP, Phase 2!
    assert!(env.ag.phase2);
    env.ag.x = -634.0;
    env.ag.z = 562.0;
    env.ag.state = AgState::JumpAtkPre;
    env.ag.state_ticks = 0;
    env.ag.state_timer = 0.0;
    env.player.x = -634.0;
    env.player.z = 552.0; // 10u South of AG
    env.player.moving = false;
    for _ in 0..29 {
        env.step_single_tick();
    }
    assert!(!env.ag.leap_locked, "Leap must remain unlocked at tick 29!");
    env.player.x = -631.0; // Shift East right before tick 30 lock
    env.step_single_tick(); // tick 30
    assert!(env.ag.leap_locked, "Leap MUST lock at exact tick 30 (1.00 s)!");
    let dx: f32 = -631.0 - (-634.0);
    let dz: f32 = 552.0 - 562.0;
    let len = (dx * dx + dz * dz).sqrt();
    let exp_tx = -631.0 + (dx / len) * AG_LEAP_OVERSHOOT;
    let exp_tz = 552.0 + (dz / len) * AG_LEAP_OVERSHOOT;
    assert!((env.ag.leap_tx - exp_tx).abs() < 0.02, "Signed overshoot X mismatch: {} vs {}", env.ag.leap_tx, exp_tx);
    assert!((env.ag.leap_tz - exp_tz).abs() < 0.02, "Signed overshoot Z mismatch: {} vs {}", env.ag.leap_tz, exp_tz);
    for _ in 0..14 {
        env.step_single_tick(); // tick 44
    }
    assert_eq!(env.ag.state, AgState::JumpAtkPre, "Must NOT launch before tick 45!");
    env.step_single_tick(); // tick 45
    assert_eq!(env.ag.state, AgState::JumpAtkLoop, "MUST launch on exact tick 45 (1.50 s)!");

    // 2. GroundPound Ring 2 exact inclusive window: ticks 8..=12 after landing (NOT tick 7, NOT tick 13).
    let mut env2 = ArenaEnv::new(cfg.clone(), 8);
    env2.ag.phase2 = true;
    env2.ag.state = AgState::JumpAtkLoop;
    env2.ag.state_ticks = AG_LEAP_AIR_TICKS - 1;
    env2.ag.state_timer = (AG_LEAP_AIR_TICKS - 1) as f32 * DT;
    env2.ag.leap_tx = -634.0;
    env2.ag.leap_tz = 562.0;
    env2.player.x = -634.0;
    env2.player.z = 557.1; // 4.9u away: clears Ring 1 (4.0u), inside Ring 2 (5.35u).
    env2.step_single_tick(); // tick 16 -> lands (misses Ring 1, enters StunJumpPre)
    assert_eq!(env2.ag.state, AgState::StunJumpPre);
    let hp_at_land = env2.player.hp;
    for _ in 0..7 {
        env2.step_single_tick(); // ring2 ticks 1..=7
    }
    assert_eq!(env2.player.hp, hp_at_land, "Ring 2 must NOT hit before tick 8 after landing!");
    env2.step_single_tick(); // ring2 tick 8
    assert!((hp_at_land - env2.player.hp - 20.0).abs() < 0.1, "Ring 2 MUST hit at tick 8!");

    // Verify tick 12 last eligible tick and tick 13 expired.
    let mut env2b = ArenaEnv::new(cfg.clone(), 8);
    env2b.ag.phase2 = true;
    env2b.ag.state = AgState::JumpAtkLoop;
    env2b.ag.state_ticks = AG_LEAP_AIR_TICKS - 1;
    env2b.ag.leap_tx = -634.0;
    env2b.ag.leap_tz = 562.0;
    env2b.player.x = -634.0;
    env2b.player.z = 556.0; // 6.0u -> outside Ring 2 initially
    env2b.step_single_tick(); // land
    for _ in 0..11 {
        env2b.step_single_tick(); // ring2 ticks 1..=11
    }
    env2b.player.z = 557.1; // step into Ring 2 on exact tick 12
    env2b.step_single_tick(); // ring2 tick 12
    assert!((150.0 - env2b.player.hp - 20.0).abs() < 0.1, "Ring 2 MUST still hit on inclusive tick 12!");
    assert!(!env2b.ag.ring2_active, "Ring 2 MUST deactivate after tick 12!");

    // 2b. Ring 1 hit enters JumpAtkPst (22t) -> Taunt (40t) -> Walk; leap miss total stun is exact 108t (3.60s).
    let mut env_lp = ArenaEnv::new(cfg.clone(), 8);
    env_lp.ag.phase2 = true;
    env_lp.ag.state = AgState::JumpAtkLoop;
    env_lp.ag.state_ticks = AG_LEAP_AIR_TICKS - 1;
    env_lp.ag.leap_tx = -634.0;
    env_lp.ag.leap_tz = 562.0;
    env_lp.player.x = -634.0;
    env_lp.player.z = 560.0; // 2.0u -> inside Ring 1
    env_lp.step_single_tick();
    assert_eq!(env_lp.ag.state, AgState::JumpAtkPst);
    for _ in 0..(AG_JUMP_ATK_PST_TICKS - 1) {
        env_lp.step_single_tick();
    }
    assert_eq!(env_lp.ag.state, AgState::JumpAtkPst);
    env_lp.step_single_tick();
    assert_eq!(env_lp.ag.state, AgState::Taunt);
    for _ in 0..(AG_TAUNT_TICKS - 1) {
        env_lp.step_single_tick();
    }
    assert_eq!(env_lp.ag.state, AgState::Taunt);
    env_lp.step_single_tick();
    assert_eq!(env_lp.ag.state, AgState::Walk);

    let mut env_ls = ArenaEnv::new(cfg.clone(), 8);
    env_ls.ag.phase2 = true;
    env_ls.ag.state = AgState::JumpAtkLoop;
    env_ls.ag.state_ticks = AG_LEAP_AIR_TICKS - 1;
    env_ls.ag.leap_tx = -634.0;
    env_ls.ag.leap_tz = 562.0;
    env_ls.player.x = -645.0;
    env_ls.player.z = 562.0; // far away -> miss
    env_ls.step_single_tick();
    assert_eq!(env_ls.ag.state, AgState::StunJumpPre);
    for _ in 0..(AG_LEAP_LAND_STUN_TICKS - 1) {
        env_ls.step_single_tick();
        assert_ne!(env_ls.ag.state, AgState::StunPst, "Leap stun must NOT end before tick 108!");
    }
    env_ls.step_single_tick();
    assert_eq!(env_ls.ag.state, AgState::StunPst, "Leap stun MUST enter StunPst on exact tick 108 (3.60s)!");

    // 3. Charge pillar collision -> permanent pillar cooldown + scaled stun + 3..4 staggered cave-ins actually realized (F-040).
    let mut env_c = ArenaEnv::new(cfg.clone(), 12);
    let sw = env_c.arena.pillars[0].clone(); // (-646.07, 550.06)
    env_c.ag.x = sw.x + 12.0;
    env_c.ag.z = sw.z;
    env_c.ag.state = AgState::Charge;
    env_c.ag.charge_dx = -1.0;
    env_c.ag.charge_dz = 0.0;
    env_c.ag.charge_ticks = 0;
    env_c.player.x = sw.x - 4.0;
    env_c.player.z = sw.z;
    let pillars_before = env_c.arena.pillars.len();
    for _ in 0..30 {
        env_c.step_single_tick();
    }
    assert_eq!(env_c.ag.column_stuns, 1, "Charge into permanent pillar must stun AG!");
    assert!(env_c.arena.pillars[0].cooldown > 0.0, "Slammed pillar must enter recentlycharged cooldown!");
    let total_queued_or_spawned = (env_c.arena.pillars.len() - pillars_before) + env_c.arena.pending_caveins.len();
    assert!((3..=4).contains(&total_queued_or_spawned), "Expected 3..4 staggered cave-ins, got {total_queued_or_spawned}");
    if env_c.arena.pending_caveins.len() >= 2 {
        let first_delay = env_c.arena.pending_caveins[0].0;
        assert!(env_c.arena.pending_caveins.iter().any(|p| (p.0 - first_delay).abs() > 1e-4) || env_c.arena.pillars.len() > pillars_before, "Cave-ins should be independently delayed!");
    }
    // Advance past max 2.3s delay: ZERO scheduled rocks may be silently dropped by spawn_cavein!
    for _ in 0..90 {
        env_c.step_single_tick();
    }
    assert!(env_c.arena.pending_caveins.is_empty());
    let realized_rocks = env_c.arena.pillars.len() - pillars_before;
    assert_eq!(realized_rocks, total_queued_or_spawned, "Scheduled cave-ins must never be silently dropped!");

    // 3b. Near-capacity cave-in scheduling enforces MAX_FALLEN_PILLARS upfront (F-040).
    let mut env_cap = ArenaEnv::new(cfg.clone(), 14);
    for i in 0..7u32 {
        let mut fp = dst_ag_sim::arena::Pillar::falling_cavein(800 + i, -640.0 + (i as f32) * 2.0, 560.0);
        fp.falling = false;
        fp.y = 0.0;
        fp.barrier = true;
        env_cap.arena.pillars.push(fp);
    }
    assert!(env_cap.arena.schedule_cavein(0.4, -634.0, 562.0), "8th rock must be accepted!");
    assert!(!env_cap.arena.schedule_cavein(0.4, -630.0, 562.0), "9th rock must be rejected at capacity!");
    assert!(!env_cap.arena.schedule_cavein(0.4, -626.0, 562.0), "10th rock must be rejected at capacity!");
    assert!(env_cap.arena.spawn_cavein(-628.0, 562.0).is_none(), "Immediate spawn must NOT steal reserved pending capacity!");
    let pending_n = env_cap.arena.pending_caveins.len();
    assert_eq!(pending_n, 1);
    for _ in 0..30 {
        env_cap.step_single_tick();
    }
    assert!(env_cap.arena.pending_caveins.is_empty());
    let fallen_after = env_cap.arena.pillars.iter().filter(|p| !p.permanent && !p.breaking).count();
    assert_eq!(fallen_after, MAX_FALLEN_PILLARS, "All accepted rocks must realize with zero silent drops!");

    // Mixed simultaneous ready + still-pending reservations (5 fallen + 2 due + 1 pending = 8).
    let mut env_mix = ArenaEnv::new(cfg.clone(), 15);
    for i in 0..5u32 {
        let mut fp = dst_ag_sim::arena::Pillar::falling_cavein(900 + i, -640.0 + (i as f32) * 2.0, 560.0);
        fp.falling = false;
        fp.y = 0.0;
        fp.barrier = true;
        env_mix.arena.pillars.push(fp);
    }
    assert!(env_mix.arena.schedule_cavein(DT * 0.5, -634.0, 562.0));
    assert!(env_mix.arena.schedule_cavein(DT * 0.5, -630.0, 562.0));
    assert!(env_mix.arena.schedule_cavein(0.5, -626.0, 562.0));
    assert!(env_mix.arena.spawn_cavein(-624.0, 562.0).is_none(), "Immediate spawn rejected while 5 + 3 == MAX!");
    env_mix.arena.tick(DT);
    assert_eq!(env_mix.arena.pending_caveins.len(), 1);
    assert_eq!(env_mix.arena.pillars.iter().filter(|p| !p.permanent && !p.breaking).count(), 7);
    for _ in 0..30 {
        env_mix.arena.tick(DT);
    }
    assert!(env_mix.arena.pending_caveins.is_empty());
    assert_eq!(env_mix.arena.pillars.iter().filter(|p| !p.permanent && !p.breaking).count(), MAX_FALLEN_PILLARS);

    // 3c. Unobstructed charge hit radius boundary: immediately inside (4.05u) vs outside (4.15u)
    //     of 4.10u (`minotaur.lua SetRange(3.6, 4.6)`), gated by `atk_cd <= 0.0` (`chaseandram.lua TryAttack`).
    let mut env_hit = ArenaEnv::new(cfg.clone(), 12);
    env_hit.arena.pillars.clear();
    env_hit.ag.x = -640.0;
    env_hit.ag.z = 562.0;
    env_hit.ag.state = AgState::Charge;
    env_hit.ag.atk_cd = 0.0;
    env_hit.ag.charge_dx = 1.0;
    env_hit.ag.charge_dz = 0.0;
    env_hit.ag.charge_ticks = 6;
    env_hit.player.x = -640.0 + AG_CHARGE_SPEED * DT + 4.05; // exact post-tick dist 4.05 <= 4.10
    env_hit.player.z = 562.0;
    env_hit.player.glow_rem = 55.0;
    env_hit.player.update_lighting(&env_hit.arena, env_hit.ag.fire_pos());
    env_hit.step_single_tick();
    assert_eq!(env_hit.ag.state, AgState::Gore, "Charge inside 4.10u with atk_cd == 0 must hit and enter Gore!");
    assert_eq!(env_hit.player.hp, 150.0, "Running Gore damage must wait for AG_GORE_RUN_HIT_TICK (Frame 1)!");
    env_hit.step_single_tick();
    assert!((150.0 - env_hit.player.hp - 20.0).abs() < 0.1, "Running Gore Frame-1 strike must deal 20 HP armored!");

    let mut env_miss = ArenaEnv::new(cfg.clone(), 12);
    env_miss.arena.pillars.clear();
    env_miss.ag.x = -640.0;
    env_miss.ag.z = 562.0;
    env_miss.ag.state = AgState::Charge;
    env_miss.ag.atk_cd = 0.0;
    env_miss.ag.charge_dx = 1.0;
    env_miss.ag.charge_dz = 0.0;
    env_miss.ag.charge_ticks = 6;
    env_miss.player.x = -640.0 + AG_CHARGE_SPEED * DT + 4.15; // exact post-tick dist 4.15 > 4.10
    env_miss.player.z = 562.0;
    env_miss.player.glow_rem = 55.0;
    env_miss.player.update_lighting(&env_miss.arena, env_miss.ag.fire_pos());
    env_miss.step_single_tick();
    assert_eq!(env_miss.ag.state, AgState::Charge, "Charge outside 4.10u must NOT hit Wilson!");
    assert_eq!(env_miss.player.hp, 150.0);

    // Attack cooldown gate: while `atk_cd > 0.0`, Charge does NOT trigger running Gore even inside 4.10u.
    let mut env_cd_blk = ArenaEnv::new(cfg.clone(), 12);
    env_cd_blk.arena.pillars.clear();
    env_cd_blk.ag.x = -640.0;
    env_cd_blk.ag.z = 562.0;
    env_cd_blk.ag.state = AgState::Charge;
    env_cd_blk.ag.atk_cd = 0.5;
    env_cd_blk.ag.charge_dx = 1.0;
    env_cd_blk.ag.charge_dz = 0.0;
    env_cd_blk.ag.charge_ticks = 6;
    env_cd_blk.player.x = -640.0 + AG_CHARGE_SPEED * DT + 2.50;
    env_cd_blk.player.z = 562.0;
    env_cd_blk.step_single_tick();
    assert_eq!(env_cd_blk.ag.state, AgState::Charge, "Running Gore must be gated by atk_cd <= 0.0!");
    assert_eq!(env_cd_blk.player.hp, 150.0);

    // 3c. Long charge stun uses exact integer ticks and is uncapped (39t charge -> 234t = 7.80s, NO 6.0s cap!).
    let mut env_st = ArenaEnv::new(cfg.clone(), 12);
    let p0 = env_st.arena.pillars[0].clone();
    env_st.ag.x = p0.x + PILLAR_PERM_AG_COLLIDE + 0.1;
    env_st.ag.z = p0.z;
    env_st.ag.state = AgState::Charge;
    env_st.ag.charge_dx = -1.0;
    env_st.ag.charge_dz = 0.0;
    env_st.ag.charge_ticks = 38; // increments to 39 on collision tick
    env_st.player.x = -620.0;
    env_st.player.z = 578.0;
    env_st.step_single_tick();
    assert_eq!(env_st.ag.state, AgState::StunPre);
    assert_eq!(env_st.ag.stun_target_ticks, 234, "Expected uncapped 39*6=234 stun ticks!");
    for _ in 0..233 {
        env_st.step_single_tick();
        assert_ne!(env_st.ag.state, AgState::StunPst, "39-tick charge stun must NOT end before tick 234!");
    }
    env_st.step_single_tick();
    assert_eq!(env_st.ag.state, AgState::StunPst, "39-tick charge stun MUST enter StunPst on exact tick 234!");

    // 4. Wilson Frame-8 hit & Frame-14 `chainattack_cb` `next_swing_target` (does NOT clobber current target!).
    let mut env_w = ArenaEnv::new(cfg.clone(), 13);
    env_w.player.hands = HandItem::Hambat;
    env_w.player.glow_rem = 55.0;
    env_w.player.x = -634.0;
    env_w.player.z = 559.0;
    env_w.player.update_lighting(&env_w.arena, env_w.ag.fire_pos());
    env_w.ag.x = -634.0;
    env_w.ag.z = 562.0;
    env_w.ag.state = AgState::StunLoop;
    env_w.ag.stun_target_ticks = 300;
    let sid = env_w.arena.alloc_id();
    let mut sh_t = Shadow::spawn(sid, ShadowKind::CrawlingHorror, -634.0, 557.0);
    sh_t.cooldown = 99.0;
    env_w.shadow_target_pop = 1;
    env_w.shadows.push(sh_t);
    let ag_hp0 = env_w.ag.hp;
    env_w.step(PolicyAction::new(0, VerbAction::AttackAg)); // ticks 1..=3: starts swing targeting AG
    env_w.step(PolicyAction::new(0, VerbAction::AttackNearestCrawler)); // ticks 4..=6: queues next_swing_target=Shadow
    assert_eq!(env_w.player.swing_target, Some(SwingTarget::Ag));
    assert_eq!(env_w.player.next_swing_target, Some(SwingTarget::Shadow(sid)));
    // Advance ticks 7..=13: AG is hit at tick 8, original swing stays active targeting AG through tick 13.
    for tk in 7..=13 {
        env_w.step_single_tick();
        if tk == 8 {
            assert!(env_w.ag.hp < ag_hp0, "In-flight swing must hit AG on exact tick 8!");
        }
        assert_eq!(env_w.player.swing_target, Some(SwingTarget::Ag), "Must NOT chain before tick 14 (tick={tk})!");
    }
    env_w.step_single_tick(); // tick 14: chains to Shadow
    assert_eq!(env_w.player.swing_target, Some(SwingTarget::Shadow(sid)), "MUST chain to Shadow on exact tick 14!");
    for _ in 15..=21 {
        env_w.step_single_tick();
        assert!(env_w.shadows[0].hp == CRAWLER_MAX_HP, "Chained swing must NOT hit before tick 22!");
    }
    env_w.step_single_tick(); // tick 22: Frame 8 of chained swing hits Shadow
    assert!(env_w.shadows.is_empty() || env_w.shadows[0].hp < CRAWLER_MAX_HP, "Chained Frame-14 swing MUST hit Crawler on tick 22!");

    // 5. `SGshadowcreature` animqueueover hit-teleport timing (Terrorbeak 22t=0.73s, Crawler 26t=0.87s).
    let mut sh = Shadow::spawn(900, ShadowKind::Terrorbeak, -634.0, 555.0);
    let mut rng = Rng::seed(11);
    sh.attacking = true;
    sh.atk_elapsed = 0.50;
    let (killed, tele, _) = sh.take_hit(41.0, -634.0, 552.0, &env2.arena, &mut rng);
    assert!(!killed && !tele, "Terrorbeak hit inside StateTag('attack') (<0.73s) must NOT teleport!");
    sh.atk_elapsed = 0.74;
    let (killed2, tele2, _) = sh.take_hit(41.0, -634.0, 552.0, &env2.arena, &mut rng);
    assert!(!killed2 && tele2, "Terrorbeak hit post-animqueueover (>=0.73s) MUST teleport shadow away!");
    let mut ch = Shadow::spawn(901, ShadowKind::CrawlingHorror, -634.0, 555.0);
    ch.attacking = true;
    ch.atk_elapsed = 0.80;
    let (_, tele_c1, _) = ch.take_hit(41.0, -634.0, 552.0, &env2.arena, &mut rng);
    assert!(!tele_c1, "Crawler hit inside 0.87s attack tag must NOT teleport!");
    ch.atk_elapsed = 0.88;
    let (_, tele_c2, _) = ch.take_hit(41.0, -634.0, 552.0, &env2.arena, &mut rng);
    assert!(tele_c2, "Crawler hit post-0.87s MUST teleport!");

    // 6. Glowberry pinhole blindness (isolated without ambient flower_cave lights).
    let mut dark_arena = env2.arena.clone();
    dark_arena.flowers.clear();
    let mut p = env2.player.clone();
    p.hands = HandItem::Hambat;
    p.ground_lantern = None;
    p.x = -634.0;
    p.z = 562.0;
    p.glow_rem = 55.0;
    p.update_lighting(&dark_arena, None);
    assert!(p.in_light);
    assert!(p.can_see_point(&dark_arena, None, -634.0, 558.5));
    p.glow_rem = 25.0;
    p.update_lighting(&dark_arena, None);
    assert!(p.in_light);
    assert!(!p.can_see_point(&dark_arena, None, -634.0, 558.5));
}

// ---------------------------------------------------------------------------
// Truth Gate #4 — Random Floor (0% kills across 200 seeds, median death < 60s)
// ---------------------------------------------------------------------------
#[test]
fn truth_gate_4_random_floor_200_seeds() {
    let cfg = SimConfig::default();
    let mut ag_kills = 0usize;
    let mut wins = 0usize;
    let mut death_times = Vec::with_capacity(200);

    for seed in 0..200u64 {
        let mut env = ArenaEnv::new(cfg.clone(), 50_000 + seed);
        let mut rng = Rng::seed(90_000 + seed);
        while !env.done {
            let mv = rng.range_u32(MOVE_ACTIONS as u32) as u8;
            let v = VerbAction::from_u8(rng.range_u32(VERB_ACTIONS as u32) as u8);
            env.step(PolicyAction::new(mv, v));
        }
        if env.ag.state == AgState::Dead {
            ag_kills += 1;
        }
        if env.outcome.is_win() {
            wins += 1;
        }
        death_times.push(env.sim_time());
    }
    death_times.sort_by(|a, b| a.total_cmp(b));
    let median = death_times[death_times.len() / 2];
    assert_eq!(ag_kills, 0, "Truth Gate #4 FAILED: Random policy killed AG {ag_kills}/200 times!");
    assert_eq!(wins, 0, "Truth Gate #4 FAILED: Random policy won {wins}/200 times!");
    assert!(
        median < 60.0,
        "Truth Gate #4 FAILED: Random policy survived too long! median={median:.1}s (expected < 60s)"
    );
}

// ---------------------------------------------------------------------------
// Truth Gate #5 — Terminal-Once (all 3 outcomes + mixed step/tick), Alive Mask, Full state_hash
// ---------------------------------------------------------------------------
#[test]
fn truth_gate_5_terminal_once_alive_mask_and_determinism() {
    let mut cfg = SimConfig::default();
    cfg.latency = LatencyConfig::fixed_ms(180.0);

    // 1. WilsonDied via random play.
    let mut env = ArenaEnv::new(cfg.clone(), 77);
    let mut done_count = 0usize;
    let mut rng = Rng::seed(77);
    while !env.done {
        let act = PolicyAction::new(rng.range_u32(17) as u8, VerbAction::from_u8(rng.range_u32(14) as u8));
        let r = env.step(act);
        assert!(r.reward.is_finite());
        assert!(r.obs.iter().all(|x| x.is_finite()));
        if r.done {
            done_count += 1;
            assert_eq!(r.outcome, Outcome::WilsonDied);
            assert!(!r.mask.alive);
            assert!(r.mask.move_ok.iter().all(|&b| !b));
            assert!(r.mask.verb_ok.iter().all(|&b| !b));
        }
    }
    assert_eq!(done_count, 1);
    for _ in 0..5 {
        let post = env.step(PolicyAction::new(1, VerbAction::AttackAg));
        assert!(!post.done);
        assert_eq!(post.reward, 0.0);
        assert!(!post.mask.alive);
    }

    // 2. AgKilled reached through `step_single_tick()` -> next `step()` MUST still emit done=true ONCE!
    let mut zcfg = SimConfig::default();
    zcfg.latency = LatencyConfig::zero();
    zcfg.require_chest_open = false;
    let mut ev = ArenaEnv::new(zcfg.clone(), 1);
    ev.ag.hp = 10.0;
    ev.ag.state = AgState::StunLoop;
    ev.ag.stun_target_ticks = 300;
    ev.player.hands = HandItem::Hambat;
    ev.player.glow_rem = 55.0;
    ev.player.x = ev.ag.x;
    ev.player.z = ev.ag.z - 2.8;
    ev.player.update_lighting(&ev.arena, ev.ag.fire_pos());
    ev.latency.push(ev.tick, PolicyAction::new(0, VerbAction::AttackAg), &mut ev.rng);
    while !ev.done {
        ev.step_single_tick();
    }
    assert_eq!(ev.outcome, Outcome::AgKilled);
    let term_res = ev.step(PolicyAction::HOLD);
    assert!(term_res.done, "Unpaid terminal from step_single_tick() must fire once on step()!");
    assert_eq!(term_res.outcome, Outcome::AgKilled);
    assert!(term_res.reward >= 10.0);
    assert!(!term_res.mask.alive);
    let after = ev.step(PolicyAction::HOLD);
    assert!(!after.done && after.reward == 0.0);

    // 3. Timeout terminal outcome.
    let mut tcfg = zcfg;
    tcfg.max_ticks = 3;
    let mut et = ArenaEnv::new(tcfg, 2);
    let tr = et.step(PolicyAction::HOLD);
    assert!(tr.done && tr.outcome == Outcome::Timeout && tr.reward <= -10.0 && !tr.mask.alive);
    let tr2 = et.step(PolicyAction::HOLD);
    assert!(!tr2.done && tr2.reward == 0.0);

    // 4. Determinism: step() == 3 * step_single_tick() with same latency queue.
    let mut e1 = ArenaEnv::new(cfg.clone(), 31415);
    let mut e2 = ArenaEnv::new(cfg.clone(), 31415);
    for i in 0..30u32 {
        let a = PolicyAction::new(((i % 16) + 1) as u8, VerbAction::None);
        e1.step(a);
        e2.latency.push(e2.tick, a, &mut e2.rng);
        for _ in 0..3 {
            e2.step_single_tick();
        }
        assert_eq!(e1.state_hash(), e2.state_hash(), "Tick-step mismatch at step {i}");
    }

    // 5. `state_hash` sensitivity across RNG, queued commands, pending shadow target, swing target, timers.
    let base = ArenaEnv::new(cfg, 99);
    let h0 = base.state_hash();
    let mut p_rng = base.clone();
    p_rng.rng.next_u64();
    assert_ne!(h0, p_rng.state_hash(), "state_hash must cover RNG state");
    let mut p_q = base.clone();
    p_q.latency.push(p_q.tick, PolicyAction::new(3, VerbAction::EquipHambat), &mut p_q.rng);
    assert_ne!(h0, p_q.state_hash(), "state_hash must cover latency queue");
    let mut p_t = base.clone();
    p_t.pending_shadow_target = Some(555);
    assert_ne!(h0, p_t.state_hash(), "state_hash must cover pending_shadow_target");
    let mut p_s = base.clone();
    p_s.player.swing_active = true;
    p_s.player.swing_target = Some(SwingTarget::Ag);
    assert_ne!(h0, p_s.state_hash(), "state_hash must cover player swing target");
    let mut p_ag = base.clone();
    p_ag.ag.atk_cd = 9.0;
    assert_ne!(h0, p_ag.state_hash(), "state_hash must cover AG timers");
    let mut p_st_el = base.clone();
    p_st_el.ag.stun_total_ticks = 37;
    assert_ne!(h0, p_st_el.state_hash(), "state_hash must cover AG stun_total_ticks");
    let mut p_tt = base.clone();
    let tid_t = p_tt.arena.alloc_id();
    p_tt.tentacles.push(dst_ag_sim::shadows::Tentacle::spawn_blood_puddle(tid_t, -634.0, 562.0));
    let h_tt0 = p_tt.state_hash();
    p_tt.tentacles[0].state_ticks = 3;
    assert_ne!(h_tt0, p_tt.state_hash(), "state_hash must cover tentacle state_ticks");
    let mut p_burn = base.clone();
    p_burn.ag.burn_rem = 5.0;
    assert_ne!(h0, p_burn.state_hash(), "state_hash must cover AG burn_rem");
    let mut p_bd = base.clone();
    p_bd.ag.burn_delay = 0.5;
    assert_ne!(h0, p_bd.state_hash(), "state_hash must cover AG burn_delay");
    let mut p_ct = base.clone();
    p_ct.player.charlie_target = 7.5;
    assert_ne!(h0, p_ct.state_hash(), "state_hash must cover player charlie_target");
    let mut p_dt = base.clone();
    p_dt.player.dark_ticks = 9;
    assert_ne!(h0, p_dt.state_hash(), "state_hash must cover player dark_ticks");
    let mut p_tc = base.clone();
    p_tc.tentacle_check_ticks = 3;
    assert_ne!(h0, p_tc.state_hash(), "state_hash must cover tentacle_check_ticks");
    let mut p_sp = base.clone();
    p_sp.shadow_target_pop = 1;
    assert_ne!(h0, p_sp.state_hash(), "state_hash must cover shadow_target_pop");
    let mut p_spc = base.clone();
    p_spc.shadow_pop_cd += 1.0;
    assert_ne!(h0, p_spc.state_hash(), "state_hash must cover shadow_pop_cd");
    let mut p_ins = base.clone();
    p_ins.player.insane = true;
    assert_ne!(h0, p_ins.state_hash(), "state_hash must cover player.insane");
    let mut p_pc = base.clone();
    p_pc.arena.schedule_cavein(1.0, -634.0, 562.0);
    assert_ne!(h0, p_pc.state_hash(), "state_hash must cover arena.pending_caveins");
    let mut p_pr = base.clone();
    let sid_pr = p_pr.arena.alloc_id();
    p_pr.shadows.push(Shadow::spawn(sid_pr, ShadowKind::CrawlingHorror, -630.0, 562.0));
    let h_pr0 = p_pr.state_hash();
    p_pr.shadows[0].provoked_rem = 3.0;
    assert_ne!(h_pr0, p_pr.state_hash(), "state_hash must cover shadow.provoked_rem");
    let mut p_dg = p_pr.clone();
    p_dg.shadows[0].deaggro_rem = 1.5;
    assert_ne!(p_pr.state_hash(), p_dg.state_hash(), "state_hash must cover shadow.deaggro_rem");
    let mut p_ae = p_pr.clone();
    p_ae.shadows[0].aggro_engaged = true;
    assert_ne!(p_pr.state_hash(), p_ae.state_hash(), "state_hash must cover shadow.aggro_engaged");
    let mut p_ds = p_pr.clone();
    p_ds.shadows[0].deaggro_started = true;
    assert_ne!(p_pr.state_hash(), p_ds.state_hash(), "state_hash must cover shadow.deaggro_started");
    let mut p_ct = base.clone();
    p_ct.player.combat_target = Some(dst_ag_sim::player::SwingTarget::Shadow(9));
    assert_ne!(h0, p_ct.state_hash(), "state_hash must cover player.combat_target");
    let mut p_lct = base.clone();
    p_lct.player.last_combat_target = Some(dst_ag_sim::player::SwingTarget::Shadow(9));
    assert_ne!(h0, p_lct.state_hash(), "state_hash must cover player.last_combat_target");
    let mut p_lsa = base.clone();
    p_lsa.player.last_start_attack_rem = 2.0;
    assert_ne!(h0, p_lsa.state_hash(), "state_hash must cover player.last_start_attack_rem");
    let mut p_scd = base.clone();
    p_scd.shadow_spawn_cd = Some(7.5);
    assert_ne!(h0, p_scd.state_hash(), "state_hash must cover shadow_spawn_cd");
    let mut p_dmg = base.clone();
    p_dmg.ag.total_damage_taken = 42.0;
    assert_ne!(h0, p_dmg.state_hash(), "state_hash must cover AG total_damage_taken");
    let mut p_dash = base.clone();
    let mut ds = Shadow::spawn(77, ShadowKind::RuinsNightmare, -634.0, 562.0);
    ds.dash_rem = 0.2;
    ds.dash_dx = 1.0;
    ds.dash_dz = 0.0;
    p_dash.shadows.push(ds);
    let h_dash_pos = p_dash.state_hash();
    p_dash.shadows[0].dash_dx = -1.0;
    assert_ne!(h_dash_pos, p_dash.state_hash(), "state_hash must cover shadow dash_dx/dash_dz");
    let mut p_cfg = base.clone();
    p_cfg.config.max_ticks += 30;
    assert_ne!(h0, p_cfg.state_hash(), "state_hash must cover SimConfig.max_ticks");
    let mut p_lat = base.clone();
    p_lat.latency = LatencyQueue::new(LatencyConfig::fixed_ms(220.0), &mut p_lat.rng.clone());
    assert_ne!(h0, p_lat.state_hash(), "state_hash must cover latency config / episode mean");
    let mut p_hb = base.clone();
    p_hb.player.has_hambat = false;
    assert_ne!(h0, p_hb.state_hash(), "state_hash must cover player.has_hambat");
    let mut p_inv1 = base.clone();
    p_inv1.player.bulb_cnt = 1;
    p_inv1.player.skin_cnt = 0;
    let mut p_inv2 = base.clone();
    p_inv2.player.bulb_cnt = 0;
    p_inv2.player.skin_cnt = 256;
    assert_ne!(p_inv1.state_hash(), p_inv2.state_hash(), "inventory counts must NOT collide when packed!");
    let mut p_bounds = base.clone();
    p_bounds.arena.half_x += 1.0;
    assert_ne!(h0, p_bounds.state_hash(), "state_hash must cover arena bounds");
    let mut p_fl = base.clone();
    p_fl.arena.flowers[0].radius += 0.5;
    assert_ne!(h0, p_fl.state_hash(), "state_hash must cover flower light radii");
    let mut p_perm = base.clone();
    p_perm.arena.pillars[0].permanent = false;
    assert_ne!(h0, p_perm.state_hash(), "state_hash must cover pillar.permanent");
    let mut p_fls = base.clone();
    p_fls.arena.flowers[0].state = FlowerLightState::Charged;
    assert_ne!(h0, p_fls.state_hash(), "state_hash must cover flower state");
    let mut p_flt = base.clone();
    p_flt.arena.flowers[0].state_timer += 1.0;
    assert_ne!(h0, p_flt.state_hash(), "state_hash must cover flower state_timer");
    let mut p_gt = base.clone();
    p_gt.arena.spawn_ground_torch(-634.0, 562.0, -630.0, 562.0, 60.0, 0.5, 5.0);
    assert_ne!(h0, p_gt.state_hash(), "state_hash must cover ground_torches");
    let mut p_dw = base.clone();
    p_dw.arena.dropper_web.children_inside = p_dw.arena.dropper_web.children_inside.wrapping_add(1);
    assert_ne!(h0, p_dw.state_hash(), "state_hash must cover dropper_web");
    let mut p_sp = base.clone();
    p_sp.spiders.push(Spider::spawn_with_period(911, -630.0, 560.0, SpiderTarget::Wilson, 5.0));
    let h_sp = p_sp.state_hash();
    assert_ne!(h0, h_sp, "state_hash must cover spiders");
    p_sp.spiders[0].is_leap = true;
    let h_sp2 = p_sp.state_hash();
    assert_ne!(h_sp, h_sp2, "state_hash must cover spider.is_leap");
    p_sp.spiders[0].atk_target = SpiderTarget::Ag;
    let h_sp3 = p_sp.state_hash();
    assert_ne!(h_sp2, h_sp3, "state_hash must cover spider.atk_target");
    p_sp.spiders[0].atk_period = 4.25;
    assert_ne!(h_sp3, p_sp.state_hash(), "state_hash must cover spider.atk_period");
    let mut p_agt = base.clone();
    p_agt.ag.target = AgTarget::Spider(911);
    assert_ne!(h0, p_agt.state_hash(), "state_hash must cover ag.target");
    let mut p_agr = base.clone();
    p_agr.ag.retarget_ticks = 45;
    assert_ne!(h0, p_agr.state_hash(), "state_hash must cover ag.retarget_ticks");
    let mut p_ch = base.clone();
    p_ch.chest_spawn_tick = Some(123);
    assert_ne!(h0, p_ch.state_hash(), "state_hash must cover chest_spawn_tick");
    let mut p_tf = base.clone();
    p_tf.player.torch_fuels.push(12.5);
    assert_ne!(h0, p_tf.state_hash(), "state_hash must cover player.torch_fuels");
    let mut p_cp = base.clone();
    p_cp.chest_pos = Some((-634.0, 562.0));
    assert_ne!(h0, p_cp.state_hash(), "state_hash must cover chest_pos");
    let mut p_sa = base.clone();
    p_sa.player.short_action = Some(ShortActionKind::RefuelLantern);
    p_sa.player.short_action_ticks = 3;
    assert_ne!(h0, p_sa.state_hash(), "state_hash must cover player.short_action");
    let mut p_ts = base.clone();
    p_ts.player.torch_skill = !p_ts.player.torch_skill;
    assert_ne!(h0, p_ts.state_hash(), "state_hash must cover player.torch_skill");
    let mut p_fe = base.clone();
    p_fe.player.fire_exposure_secs = 0.5;
    assert_ne!(h0, p_fe.state_hash(), "state_hash must cover player.fire_exposure_secs");
    let mut p_fc = base.clone();
    p_fc.player.fire_cooldown_secs = 0.5;
    assert_ne!(h0, p_fc.state_hash(), "state_hash must cover player.fire_cooldown_secs");
}

// ---------------------------------------------------------------------------
// Truth Gate #6 — Pinned Schema/Engine Fingerprint & FIFO RTT Queue Delivery
// ---------------------------------------------------------------------------
#[test]
fn truth_gate_6_schema_hash_and_latency_queue_lock() {
    assert_eq!(
        obs_schema_hash(),
        PINNED_OBS_SCHEMA_HASH,
        "obs_schema_hash changed! Update PINNED_OBS_SCHEMA_HASH only alongside a deliberate schema bump."
    );
    assert_eq!(
        engine_fingerprint(),
        PINNED_ENGINE_FINGERPRINT,
        "engine_fingerprint changed! Update PINNED_ENGINE_FINGERPRINT only alongside a deliberate tuning bump."
    );

    // Complete 196-slot deterministic observation fixture with distinguishable values across ALL 9 groups (F-009).
    let mut env = ArenaEnv::new(SimConfig::default(), 1);
    env.player.x = -634.0;
    env.player.z = 562.0;
    env.player.vx = 3.0;
    env.player.vz = -1.5;
    env.player.hp = 120.0;
    env.player.hunger = 105.0;
    env.player.sanity = 64.0;
    env.player.moving = true;
    env.player.swing_active = true;
    env.player.hands = HandItem::Hambat;
    env.player.hambat_freshness = 0.72;
    env.player.lantern_fuel = 234.0; // 0.50
    env.player.head_durability = 189.0; // 0.60
    env.player.spare_hats = 2; // total_hats = 3
    env.player.set_torches(2, TORCH_FULL_SECS);
    env.player.glow_cnt = 1;
    env.player.blue_cnt = 4;
    env.player.bulb_cnt = 11;
    env.player.grass_cnt = 17;
    env.player.twigs_cnt = 9;
    env.player.skin_cnt = 3;
    env.player.swing_cd = 0.10;
    env.player.flinch_rem = 0.15;
    env.player.craft_rem = 1.05;
    env.player.glow_rem = 45.0;
    env.player.ground_lantern = Some(dst_ag_sim::arena::GroundLantern { x: -632.0, z: 562.0, lit: true });
    env.player.update_lighting(&env.arena, env.ag.fire_pos());
    env.ag.x = -624.0;
    env.ag.z = 562.0;
    env.ag.rot_rad = 0.5;
    env.ag.vx = -4.5;
    env.ag.vz = 9.0;
    env.ag.phase2 = true;
    env.ag.state = AgState::JumpAtkPre;
    env.ag.state_timer = 1.25;
    env.ag.leap_locked = true;
    env.ag.leap_tx = -630.0;
    env.ag.leap_tz = 564.0;
    env.arena.pillars.clear();
    env.arena.pillars.push(dst_ag_sim::arena::Pillar::permanent_pillar(1, -630.0, 560.0));
    env.arena.flowers.clear();
    env.arena.flowers.push(FlowerLight::new_lit(10, -638.0, 562.0, 4.0, 90.0));
    env.arena.flowers.push(FlowerLight::new_lit(11, -634.0, 567.0, 6.0, 90.0));
    env.arena.ground_torches.clear();
    let tid_gt = env.arena.spawn_ground_torch(-631.0, 562.0, -631.0, 562.0, 37.5, 0.5, 5.0);
    let _ = tid_gt;
    env.arena.ground_torches[0].landed = true;
    env.arena.ground_torches[0].x = -631.0;
    env.arena.ground_torches[0].z = 562.0;
    let sp1_id = env.arena.alloc_id();
    let mut sp1 = Spider::spawn_with_period(sp1_id, -630.0, 565.0, SpiderTarget::Ag, 5.0);
    sp1.drop_rem = 0.0;
    sp1.attacking = true;
    env.spiders.push(sp1);
    env.chest_pos = Some((-632.0, 566.0));
    let s1 = env.arena.alloc_id();
    let mut sh1 = Shadow::spawn(s1, ShadowKind::Terrorbeak, -631.0, 562.0);
    sh1.attacking = true;
    sh1.atk_elapsed = 0.6;
    env.shadows.push(sh1);
    let s2 = env.arena.alloc_id();
    let sh2 = Shadow::spawn(s2, ShadowKind::RuinsNightmare, -634.0, 556.0);
    env.shadows.push(sh2);
    let t1 = env.arena.alloc_id();
    env.tentacles.push(Tentacle::spawn_blood_puddle(t1, -634.0, 565.0));

    let obs = env.observe();
    let mut expected = [0.0f32; 196];
    expected[0] = 120.0 / 150.0;
    expected[1] = 105.0 / 150.0;
    expected[2] = 64.0 / 200.0;
    expected[3] = 3.0 / 6.0;
    expected[4] = -1.5 / 6.0;
    expected[5] = 1.0; // moving
    expected[6] = 1.0; // is_busy (flinch_rem > 0)
    expected[7] = 1.0; // swing_active
    expected[8] = 1.0; // in_light
    expected[9] = env.player.light_val;
    expected[10] = 45.0 / 60.0;
    expected[11] = 1.0; // Hambat
    expected[14] = 0.72;
    expected[15] = 234.0 / LANTERN_FULL_SECS;
    expected[16] = 189.0 / FOOTBALLHAT_DURABILITY;
    expected[17] = 3.0 / 4.0;
    expected[18] = 2.0 / 3.0;
    expected[19] = 1.0 / 3.0;
    expected[20] = 4.0 / 5.0;
    expected[21] = 11.0 / 20.0;
    expected[22] = 17.0 / 40.0;
    expected[23] = 9.0 / 40.0;
    expected[24] = 3.0 / 10.0;
    expected[25] = 0.10 / 0.5;
    expected[26] = 0.15 / 0.3;
    expected[27] = 1.05 / 1.5;
    expected[28..36].copy_from_slice(&env.arena.clearance_8dir(-634.0, 562.0));
    // Group 2: AG [36..59]
    expected[36] = 1.0;
    expected[37] = 10.0 / 25.0;
    expected[39] = 10.0 / 25.0;
    expected[40] = 0.5f32.cos();
    expected[41] = 0.5f32.sin();
    expected[42] = -4.5 / 18.0;
    expected[43] = 9.0 / 18.0;
    expected[44] = 1.0;
    expected[45 + 8] = 1.0;
    expected[56] = 1.25 / 10.0;
    expected[57] = 4.0 / 25.0;
    expected[58] = 2.0 / 25.0;
    // Group 3: Pillars [59..95] (1 permanent pillar at (+4, -2))
    expected[59] = 1.0;
    expected[60] = 4.0 / 25.0;
    expected[61] = -2.0 / 25.0;
    expected[62] = 1.0;
    expected[64] = 1.0;
    // Group 4: Shadows [95..131] (Terrorbeak at (+3, 0), RuinsNightmare at (0, -6))
    expected[95] = 1.0;
    expected[96] = 3.0 / 25.0;
    expected[98] = 1.0;
    expected[100] = 1.0;
    expected[101] = 0.6 / 2.0;
    expected[102] = 1.0;
    expected[103] = 3.0 / 25.0;
    expected[104] = 1.0;
    expected[106] = -6.0 / 25.0;
    expected[108] = 1.0; // RuinsNightmare flag
    expected[111] = 1.0; // visible
    expected[112] = 6.0 / 25.0;
    // Group 5: Tentacles [131..147] (blood puddle at (0, +3))
    expected[131] = 1.0;
    expected[133] = 3.0 / 25.0;
    // Group 6: Lights [147..156]
    expected[147] = 1.0;
    expected[148] = 2.0 / 25.0;
    expected[150] = -4.0 / 25.0;
    expected[152] = 4.0 / 10.0;
    expected[154] = 5.0 / 25.0;
    expected[155] = 6.0 / 10.0;
    // Group 7: Ground torches [156..172] (torch at (+3, 0), landed = 1.0)
    expected[156] = 1.0;
    expected[157] = 3.0 / 25.0;
    expected[159] = 1.0;
    // Group 8: Spiders [172..190] (spider at (+4, +3), rot=0 -> fdot to Wilson=(-4,-3)/5=-0.8, attacking=1, visible=1)
    expected[172] = 1.0;
    expected[173] = 4.0 / 25.0;
    expected[174] = 3.0 / 25.0;
    expected[175] = 1.0;
    expected[176] = -0.8;
    expected[177] = 1.0;
    // Group 9: Chest + DropperWeb [190..196]
    // Chest at (+2, +4), tentacle blood puddle at (0, +3) -> dist sqrt(4+1)=2.24 <= 4.0 -> chest_clear=0.0
    expected[190] = 1.0;
    expected[191] = 2.0 / 25.0;
    expected[192] = 4.0 / 25.0;
    expected[193] = 0.0;
    expected[194] = 1.0;
    expected[195] = (dst_ag_sim::arena::dist(-634.0, 562.0, DROPPERWEB_X, DROPPERWEB_Z) / 25.0).clamp(0.0, 2.0);
    for i in 0..196 {
        assert!(
            (obs[i] - expected[i]).abs() < 1e-5,
            "obs[{i}] mismatch: got {}, expected {}",
            obs[i],
            expected[i]
        );
    }
    // Check mutually exclusive equipment flags (Lantern = 12, Torch = 13).
    env.player.hands = HandItem::Lantern;
    let obs_lan = env.observe();
    assert_eq!((obs_lan[11], obs_lan[12], obs_lan[13]), (0.0, 1.0, 0.0));
    env.player.hands = HandItem::Torch;
    let obs_tor = env.observe();
    assert_eq!((obs_tor[11], obs_tor[12], obs_tor[13]), (0.0, 0.0, 1.0));

    // Verify Lag-Comp-OFF RTT queue delivery tick (fixed 180 ms -> tick 15) & jitter inversion FIFO clamping.
    let mut rng = Rng::seed(2026);
    let mut lq_fixed = LatencyQueue::new(LatencyConfig::fixed_ms(180.0), &mut rng);
    lq_fixed.push(10, PolicyAction::new(1, VerbAction::AttackAg), &mut rng);
    lq_fixed.push(10, PolicyAction::new(2, VerbAction::EquipHambat), &mut rng);
    assert!(lq_fixed.drain_ready(14).is_empty(), "Must NOT deliver before scheduled tick 15!");
    let got_fixed = lq_fixed.drain_ready(15);
    assert_eq!(got_fixed.len(), 2);
    assert_eq!(got_fixed[0].verb, VerbAction::AttackAg);
    assert_eq!(got_fixed[1].verb, VerbAction::EquipHambat);

    let mut lq_jit = LatencyQueue::new(LatencyConfig::default(), &mut rng);
    for _ in 0..100 {
        let d = lq_jit.sample_delay_ticks(&mut rng);
        assert!((4..=8).contains(&d), "Expected 150-250ms RTT delay in [4, 8] ticks, got {d}");
    }
    // Find an RNG seed where delay(1st) > delay(2nd) so last_deliver_tick clamping is actually exercised.
    let mut found_inversion = false;
    for s in 1..200u64 {
        let mut r_probe = Rng::seed(s);
        let q_probe = LatencyQueue::new(LatencyConfig::default(), &mut r_probe);
        let d1 = q_probe.sample_delay_ticks(&mut r_probe);
        let d2 = q_probe.sample_delay_ticks(&mut r_probe);
        if d1 > d2 {
            let mut r_run = Rng::seed(s);
            lq_jit = LatencyQueue::new(LatencyConfig::default(), &mut r_run);
            lq_jit.push(10, PolicyAction::new(1, VerbAction::AttackAg), &mut r_run);
            lq_jit.push(10, PolicyAction::new(2, VerbAction::EquipHambat), &mut r_run);
            let pending: Vec<_> = lq_jit.iter_pending().collect();
            assert_eq!(pending.len(), 2);
            assert_eq!(pending[0].0, 10 + d1);
            assert_eq!(pending[1].0, 10 + d1, "Jitter inversion must clamp 2nd deadline to 1st!");
            assert!(lq_jit.drain_ready(10 + d1 - 1).is_empty());
            let got = lq_jit.drain_ready(10 + d1);
            assert_eq!(got.len(), 2);
            assert_eq!(got[0].verb, VerbAction::AttackAg);
            assert_eq!(got[1].verb, VerbAction::EquipHambat);
            found_inversion = true;
            break;
        }
    }
    assert!(found_inversion, "Expected to exercise jitter inversion FIFO clamping!");
}

// ---------------------------------------------------------------------------
// Regression checks for combat edges, Charlie/glowberry race, clearance & JSON hardening
// ---------------------------------------------------------------------------
#[test]
fn mechanics_and_safety_regressions() {
    let mut cfg = SimConfig::default();
    cfg.latency = LatencyConfig::zero();

    // 1. Charlie strike bounds (first 5..10s, repeat 5..11s, stable deadline, reset on light, -20.01 HP each) (F-047)
    //    plus falling cave-in (-8 HP armored, 1.40s fall).
    let mut env = ArenaEnv::new(cfg.clone(), 5);
    env.arena.flowers.clear();
    env.shadow_spawn_cd = Some(999.0);
    env.shadow_pop_cd = 999.0;
    env.player.x = -634.0;
    env.player.z = 562.0;
    env.player.hands = HandItem::None;
    env.player.lantern_fuel = 0.0;
    env.ag.x = -620.0;
    env.ag.z = 577.0;
    env.ag.atk_cd = 99.0;
    env.ag.state = AgState::StunLoop;
    env.ag.stun_target_ticks = 3000;
    let mut c_strikes = Vec::new();
    let mut prev_c_hp = env.player.hp;
    let mut prev_c_tgt = 0.0f32;
    for tk in 1..=660u32 {
        env.step_single_tick();
        if tk == 2 {
            prev_c_tgt = env.player.charlie_target;
            assert!((5.0..=10.0).contains(&prev_c_tgt), "First Charlie target {prev_c_tgt} outside 5..10s");
        }
        if env.player.charlie_hits > c_strikes.len() as u32 {
            let dh = prev_c_hp - env.player.hp;
            c_strikes.push((tk, dh));
            prev_c_hp = env.player.hp;
            prev_c_tgt = env.player.charlie_target;
            assert!((5.0..=11.0).contains(&prev_c_tgt), "Repeat Charlie target {prev_c_tgt} outside 5..11s");
        } else if tk > 2 {
            assert!((env.player.charlie_target - prev_c_tgt).abs() < 1e-6, "Charlie deadline drifted mid-dark!");
        }
        if c_strikes.len() == 2 {
            break;
        }
    }
    assert_eq!(c_strikes.len(), 2, "Expected 2 Charlie strikes within 22s, got {c_strikes:?}");
    let t1 = c_strikes[0].0 as f32 * DT;
    let dt2 = (c_strikes[1].0 - c_strikes[0].0) as f32 * DT;
    assert!((4.95..=10.10).contains(&t1), "First strike {t1}s outside 5..10s");
    assert!((4.95..=11.10).contains(&dt2), "Repeat strike {dt2}s outside 5..11s");
    assert!((c_strikes[0].1 - 20.01).abs() < 0.2 && (c_strikes[1].1 - 20.01).abs() < 0.2);

    // Returning to light resets Charlie timer/counters cleanly.
    env.player.hands = HandItem::Torch;
    env.player.set_torches(1, 30.0);
    env.step_single_tick();
    assert_eq!(env.player.dark_ticks, 0);
    assert_eq!(env.player.dark_timer, 0.0);
    assert!(!env.player.charlie_has_struck);
    env.player.hands = HandItem::None;

    env.player.hp = 150.0;
    env.arena.spawn_cavein(env.player.x, env.player.z);
    for _ in 0..45 {
        env.step_single_tick();
    }
    assert_eq!(env.cavein_hits_taken, 1);
    assert!((150.0 - env.player.hp - 8.0).abs() < 0.2);

    // 1b. Tentacle double-strike cadence (21t blood, 0.67s breach, 0.95s windup -> AtkLoop hits Frame 7 & Frame 17 = 10t apart).
    let mut et = ArenaEnv::new(cfg.clone(), 5);
    et.player.x = -634.0;
    et.player.z = 562.0;
    et.ag.x = -618.0;
    et.ag.z = 580.0;
    et.ag.state = AgState::StunLoop;
    et.ag.stun_target_ticks = 3000;
    let tid = et.arena.alloc_id();
    et.tentacles.push(dst_ag_sim::shadows::Tentacle::spawn_blood_puddle(tid, -634.0, 564.0));
    let mut hits = Vec::new();
    let mut last_hp = et.player.hp;
    for tk in 1..=105u32 {
        et.step_single_tick();
        if et.player.hp < last_hp - 0.1 {
            hits.push((tk, last_hp - et.player.hp));
            last_hp = et.player.hp;
        }
    }
    assert_eq!(hits.len(), 2, "Tentacle must double-strike in atk_loop! got {hits:?}");
    assert_eq!(hits[1].0 - hits[0].0, 10, "SGbigshadowtentacle Frame 7->17 gap must be 10 ticks, got {hits:?}");
    assert!((hits[0].1 - 12.0).abs() < 0.2 && (hits[1].1 - 12.0).abs() < 0.2);

    // 1c. Tentacle edge cases: leave range between strikes, re-enter after first miss, loop inside 6.0u, expire mid-burst.
    let mut t_leave = dst_ag_sim::shadows::Tentacle::spawn_blood_puddle(1, 0.0, 0.0);
    t_leave.state = dst_ag_sim::shadows::TentacleState::AtkLoop;
    t_leave.state_ticks = TENTACLE_HIT1_TICK - 1;
    assert_eq!(t_leave.tick(DT, 2.0, 0.0), Some(TENTACLE_RAW_DAMAGE));
    for _ in 0..9 {
        assert_eq!(t_leave.tick(DT, 5.0, 0.0), None);
    }
    assert_eq!(t_leave.tick(DT, 5.0, 0.0), None, "Leaving range before Frame 17 must avoid hit 2!");

    let mut t_reenter = dst_ag_sim::shadows::Tentacle::spawn_blood_puddle(2, 0.0, 0.0);
    t_reenter.state = dst_ag_sim::shadows::TentacleState::AtkLoop;
    t_reenter.state_ticks = TENTACLE_HIT1_TICK - 1;
    assert_eq!(t_reenter.tick(DT, 5.0, 0.0), None, "Out of range on Frame 7 must miss!");
    for _ in 0..9 {
        assert_eq!(t_reenter.tick(DT, 2.0, 0.0), None);
    }
    assert_eq!(t_reenter.tick(DT, 2.0, 0.0), Some(TENTACLE_RAW_DAMAGE), "Re-entering range must still land Frame 17!");

    let mut t_loop = dst_ag_sim::shadows::Tentacle::spawn_blood_puddle(4, 0.0, 0.0);
    t_loop.state = dst_ag_sim::shadows::TentacleState::AtkLoop;
    t_loop.state_ticks = TENTACLE_ATK_LOOP_TICKS - 1;
    t_loop.tick(DT, 5.5, 0.0); // inside 6.0u STOPATTACK_DIST -> loops AtkLoop
    assert_eq!(t_loop.state, dst_ag_sim::shadows::TentacleState::AtkLoop);
    assert_eq!(t_loop.state_ticks, 0);

    let mut t_exp = dst_ag_sim::shadows::Tentacle::spawn_blood_puddle(3, 0.0, 0.0);
    t_exp.state = dst_ag_sim::shadows::TentacleState::AtkLoop;
    t_exp.state_ticks = TENTACLE_HIT2_TICK - 1;
    t_exp.lifetime = DT * 0.5;
    // F-039: busy tentacle defers removal by 30s and still delivers Frame 17!
    assert_eq!(t_exp.tick(DT, 2.0, 0.0), Some(TENTACLE_RAW_DAMAGE), "Busy tentacle must defer removal and still land Frame 17!");
    assert_eq!(t_exp.state, dst_ag_sim::shadows::TentacleState::AtkLoop);
    assert!((t_exp.lifetime - TENTACLE_LIFETIME_SECS).abs() < 1e-3);

    // Idle tentacle removes cleanly once 30s timer expires; BloodPuddle does NOT tick lifetime, BreachPre DOES (F-052).
    let mut t_bp = dst_ag_sim::shadows::Tentacle::spawn_blood_puddle(5, 0.0, 0.0);
    t_bp.tick(DT, 9.0, 9.0);
    assert_eq!(t_bp.lifetime, TENTACLE_LIFETIME_SECS, "BloodPuddle must NOT tick 30s lifetime!");
    let mut t_br = dst_ag_sim::shadows::Tentacle::spawn_blood_puddle(7, 0.0, 0.0);
    t_br.state = dst_ag_sim::shadows::TentacleState::BreachPre;
    t_br.tick(DT, 9.0, 9.0);
    assert!(t_br.lifetime < TENTACLE_LIFETIME_SECS, "BreachPre (arrival) MUST start ticking 30s lifetime!");
    let mut t_idle_exp = dst_ag_sim::shadows::Tentacle::spawn_blood_puddle(6, 0.0, 0.0);
    t_idle_exp.state = dst_ag_sim::shadows::TentacleState::Active;
    t_idle_exp.lifetime = DT * 0.5;
    t_idle_exp.tick(DT, 9.0, 9.0);
    assert_eq!(t_idle_exp.state, dst_ag_sim::shadows::TentacleState::Despawn);

    // 1d. Phase 2 `checkfortentacledrop`: 2 consecutive 6-tick periods, bounded HP rates, local <5 cap, 5 distant allows 6th (F-046).
    let probe_spawn_rate = |ag_hp: f32, existing_near: usize, existing_far: usize, seeds: u64, periods: u32| -> usize {
        let mut spawns = 0usize;
        for seed in 1..=seeds {
            let mut e = ArenaEnv::new(cfg.clone(), seed);
            e.ag.phase2 = true;
            e.ag.hp = ag_hp;
            e.ag.state = AgState::StunLoop;
            e.ag.stun_target_ticks = 600;
            e.player.x = -650.0;
            e.player.z = 544.0;
            for i in 0..existing_near {
                let mut t = dst_ag_sim::shadows::Tentacle::spawn_blood_puddle(500 + i as u32, e.ag.x + 2.0, e.ag.z);
                t.state = dst_ag_sim::shadows::TentacleState::Active;
                e.tentacles.push(t);
            }
            for i in 0..existing_far {
                let mut t = dst_ag_sim::shadows::Tentacle::spawn_blood_puddle(600 + i as u32, e.ag.x + 10.0, e.ag.z);
                t.state = dst_ag_sim::shadows::TentacleState::Active;
                e.tentacles.push(t);
            }
            for _ in 0..periods {
                let n0 = e.tentacles.len();
                for _ in 0..5 {
                    e.step_single_tick();
                    assert_eq!(e.tentacles.len(), n0, "Must NOT roll checkfortentacledrop before tick 6!");
                }
                e.step_single_tick(); // tick 6
                if e.tentacles.len() > n0 {
                    spawns += 1;
                    let nt = e.tentacles.last().unwrap();
                    let sd = dst_ag_sim::arena::dist(nt.x, nt.z, e.ag.x, e.ag.z);
                    assert!((sd - TENTACLE_SPAWN_R).abs() < 0.05, "Expected spawn dist 4.0u, got {sd}");
                    break;
                }
            }
        }
        spawns
    };
    let s_low = probe_spawn_rate(6000.0, 0, 0, 400, 1); // p=0.01 -> expect ~4/400
    let s_hi = probe_spawn_rate(100.0, 0, 0, 400, 1);   // p~0.049 -> expect ~20/400
    assert!((1..=14).contains(&s_low), "Expected 1% spawn count in [1..=14]/400, got {s_low}");
    assert!((8..=36).contains(&s_hi), "Expected ~5% spawn count in [8..=36]/400, got {s_hi}");
    assert!(s_hi > s_low);
    // Confirm recurring 6-tick cadence produces strictly more spawns in 2 periods than 1.
    let s_hi_2p = probe_spawn_rate(100.0, 0, 0, 400, 2);
    assert!(s_hi_2p > s_hi, "Second 6-tick roll must fire ({s_hi_2p} vs {s_hi})!");
    assert!(probe_spawn_rate(100.0, 4, 0, 200, 1) > 0, "4 local tentacles (<5 cap) must allow spawn!");
    assert_eq!(probe_spawn_rate(100.0, 5, 0, 200, 1), 0, "5 local tentacles within 5u must block spawn!");
    assert!(probe_spawn_rate(100.0, 0, 5, 200, 1) > 0, "5 distant tentacles (>5u) must allow 6th global spawn!");
    assert_eq!(probe_spawn_rate(100.0, 0, 6, 200, 1), 0, "Global cap 6 must block spawn!");

    let mut es_leap = ArenaEnv::new(cfg.clone(), 16);
    es_leap.ag.phase2 = true;
    es_leap.ag.state = AgState::JumpAtkLoop;
    es_leap.ag.state_ticks = AG_LEAP_AIR_TICKS - 1;
    es_leap.ag.leap_tx = -634.0;
    es_leap.ag.leap_tz = 562.0;
    es_leap.tentacle_check_ticks = 0;
    es_leap.player.x = -650.0;
    es_leap.player.z = 544.0;
    es_leap.step_single_tick();
    assert!(es_leap.tentacles.is_empty(), "Leap landing without periodic roll must NOT force-spawn a tentacle!");

    // 1e. Torch ignition: 1.0s delay, ~7.75 DPS, no refresh while active (F-041), expiry drops light, re-ignite after expiry,
    //     plus combined-light visibility with Torch equipped (F-044), post-tick refresh (F-045), and lethal burn ordering (F-042/F-048).
    let mut eto = ArenaEnv::new(cfg.clone(), 17);
    eto.arena.flowers.clear();
    eto.shadow_spawn_cd = Some(999.0);
    eto.shadow_pop_cd = 999.0;
    eto.player.x = -634.0;
    eto.player.z = 559.0;
    eto.player.hands = HandItem::Torch;
    eto.player.set_torches(1, 30.0);
    eto.ag.x = -634.0;
    eto.ag.z = 562.0;
    eto.ag.state = AgState::StunLoop;
    eto.ag.stun_target_ticks = 1000;
    eto.latency.push(eto.tick, PolicyAction::new(0, VerbAction::AttackAg), &mut eto.rng);
    for _ in 0..8 {
        eto.step_single_tick(); // lands torch hit on tick 8
    }
    assert!((eto.ag.burn_rem - AG_BURN_SECS).abs() < 0.05, "Torch hit must ignite AG for 10s!");
    let hp_after_hit = eto.ag.hp;
    eto.player.hands = HandItem::Hambat;
    for _ in 0..29 {
        eto.step_single_tick();
    }
    assert_eq!(eto.ag.hp, hp_after_hit, "AG must NOT take burn damage during 1.0s fire_timestart delay!");
    // Refresh attempt while burning must NOT extend burn_rem.
    let rem_before = eto.ag.burn_rem;
    eto.ag.ignite();
    assert_eq!(eto.ag.burn_rem, rem_before, "Already-burning AG must NOT restart burn timer!");
    // 60 ticks of active burn = 2.0s * 7.75 DPS = 15.5 dmg.
    for _ in 0..61 {
        eto.step_single_tick();
    }
    let burn_loss = hp_after_hit - eto.ag.hp;
    assert!((burn_loss - AG_BURN_DPS * 2.0).abs() < 0.8, "Expected ~15.5 burn dmg over 2s, got {burn_loss}");
    assert!(eto.player.in_light, "Burning AG (3u away <= 4u) must keep Wilson lit!");
    // Combined light check (F-044): target 11u away is outside Torch (2+8=10u) but lit by burning AG at (x, z+11)!
    let mut ecomb = ArenaEnv::new(cfg.clone(), 18);
    ecomb.arena.flowers.clear();
    ecomb.player.x = -634.0;
    ecomb.player.z = 550.0;
    ecomb.player.hands = HandItem::Torch;
    ecomb.player.set_torches(1, 30.0);
    ecomb.ag.x = -634.0;
    ecomb.ag.z = 561.0; // 11.0u away
    ecomb.ag.ignite();
    assert!(ecomb.player.can_see_point(&ecomb.arena, ecomb.ag.fire_pos(), -634.0, 561.0), "Held torch must NOT hide burning-AG-lit distant target!");
    // Burn expires at exact 10s (300 ticks) -> lit right before expiry, dark on extinction tick, no dmg after (F-048).
    // Tick 8 ran step 5 (`ag.tick`) after step 2 ignited, so 1 + 29 + 61 = 91 burn ticks have elapsed.
    let mut t_burn_ticks = 91u32;
    while t_burn_ticks < 299 {
        eto.step_single_tick();
        t_burn_ticks += 1;
    }
    assert!(eto.ag.burn_rem > 0.0 && eto.player.in_light, "AG must still be burning and lighting Wilson right before tick 300!");
    eto.step_single_tick(); // tick 300 (or 301 under f32)
    if eto.ag.burn_rem > 0.0 {
        eto.step_single_tick();
    }
    assert_eq!(eto.ag.burn_rem, 0.0, "Burn must expire at ~300 ticks (10s)!");
    assert!(!eto.player.in_light, "Derived player lighting must turn dark on the exact extinction tick!");
    let hp_ext = eto.ag.hp;
    for _ in 0..30 {
        eto.step_single_tick();
    }
    assert_eq!(eto.ag.hp, hp_ext, "Extinguished AG must take zero further burn damage!");
    eto.ag.ignite();
    assert_eq!(eto.ag.burn_rem, AG_BURN_SECS, "AG must re-ignite cleanly after extinction!");

    // Lethal burn vs same-tick lethal cave-in ordering (F-042).
    let mut eb_death = ArenaEnv::new(cfg.clone(), 19);
    eb_death.arena.flowers.clear();
    eb_death.ag.hp = 0.1;
    eb_death.ag.burn_rem = 5.0;
    eb_death.ag.burn_delay = 0.0;
    eb_death.ag.state = AgState::StunLoop;
    eb_death.ag.stun_target_ticks = 999;
    eb_death.player.hp = 5.0;
    eb_death.player.head_durability = 0.0;
    eb_death.player.spare_hats = 0;
    eb_death.arena.spawn_cavein(eb_death.player.x, eb_death.player.z);
    if let Some(rk) = eb_death.arena.pillars.last_mut() {
        rk.falling_timer = DT * 0.5;
    }
    let res_death = eb_death.step(PolicyAction::HOLD);
    assert!(res_death.done && res_death.outcome == Outcome::WilsonDied, "Same-tick earlier cave-in death MUST take priority over later lethal burn!");
    assert!(res_death.reward <= -10.0);

    let mut win_cfg = cfg.clone();
    win_cfg.require_chest_open = false;
    let mut eb_win = ArenaEnv::new(win_cfg, 20);
    eb_win.ag.hp = 0.1;
    eb_win.ag.burn_rem = 5.0;
    eb_win.ag.burn_delay = 0.0;
    eb_win.ag.state = AgState::StunLoop;
    eb_win.ag.stun_target_ticks = 999;
    let res_win = eb_win.step(PolicyAction::HOLD);
    assert!(res_win.done && res_win.outcome == Outcome::AgKilled && res_win.reward >= 9.99, "Lethal burn must award AgKilled once! got {:?}", res_win.reward);
    let res_win2 = eb_win.step(PolicyAction::HOLD);
    assert!(!res_win2.done && res_win2.reward == 0.0);

    // 1f. Shadow insanity hysteresis (30/35), population thresholds, neutral-vs-provoked targeting, and sanity drain rates (F-037/F-038/F-043/F-050).
    let mut e_san = ArenaEnv::new(cfg.clone(), 21);
    e_san.arena.flowers.clear();
    e_san.shadow_pop_cd = 999.0;
    e_san.ag.state = AgState::StunLoop;
    e_san.ag.stun_target_ticks = 3000;
    e_san.ag.x = -620.0;
    e_san.ag.z = 578.0;
    // Lit drain: 5.0 / min
    e_san.player.sanity = 100.0;
    e_san.player.sync_insanity();
    assert!(!e_san.player.insane);
    e_san.player.hands = HandItem::Lantern;
    for _ in 0..180 { e_san.step_single_tick(); } // 6.0s -> 0.50 sanity drained
    assert!((100.0 - e_san.player.sanity - 0.50).abs() < 0.05, "Lit cave drain must be 5.0/min, got {}", (100.0 - e_san.player.sanity) * 10.0);
    // Dark drain: 50.0 / min (NOT 55.0/min!)
    e_san.player.sanity = 100.0;
    e_san.player.hands = HandItem::None;
    e_san.player.dark_timer = 0.0;
    e_san.player.dark_ticks = 1;
    e_san.player.charlie_target = 99.0;
    for _ in 0..90 { e_san.step_single_tick(); } // 3.0s -> 2.50 sanity drained
    assert!((100.0 - e_san.player.sanity - 2.50).abs() < 0.05, "Dark drain must be 50.0/min, got {}", (100.0 - e_san.player.sanity) * 20.0);
    // Hysteresis: 36 sane -> 30 insane -> 32 stays insane -> 35 clears
    e_san.player.sanity = 36.0; e_san.player.insane = false; e_san.player.sync_insanity();
    assert!(!e_san.player.insane);
    e_san.player.sanity = 30.0; e_san.player.sync_insanity();
    assert!(e_san.player.insane);
    e_san.player.sanity = 32.0; e_san.player.sync_insanity();
    assert!(e_san.player.insane, "32 sanity must stay insane until >= 35!");
    e_san.player.sanity = 35.0; e_san.player.sync_insanity();
    assert!(!e_san.player.insane, "35 sanity must clear insanity!");
    // Neutral shadow at default 36 sanity does NOT chase Wilson or apply crazy aura.
    let mut e_sh = ArenaEnv::new(cfg.clone(), 22);
    e_sh.shadow_pop_cd = 999.0;
    e_sh.shadow_target_pop = 1;
    e_sh.player.sanity = 36.0;
    e_sh.player.insane = false;
    e_sh.ag.state = AgState::StunLoop;
    e_sh.ag.stun_target_ticks = 3000;
    let sid_n = e_sh.arena.alloc_id();
    e_sh.shadows.push(Shadow::spawn(sid_n, ShadowKind::CrawlingHorror, e_sh.player.x + 1.5, e_sh.player.z));
    let sx0 = e_sh.shadows[0].x;
    for _ in 0..30 { e_sh.step_single_tick(); }
    assert_eq!(e_sh.shadows[0].x, sx0, "Unprovoked shadow must NOT chase sane Wilson (36 sanity)!");
    assert!((36.0 - e_sh.player.sanity - 5.0 / 60.0).abs() < 0.03, "Sane Wilson must NOT take shadowcreature sanity aura!");
    // Scheduled recovery above 50% (100) steps shadow_target_pop down by 1 per scheduled update and reconciles immediately (F-038).
    e_sh.shadow_target_pop = 2;
    e_sh.shadow_pop_cd = DT * 0.5;
    e_sh.player.sanity = 120.0;
    e_sh.step_single_tick();
    assert_eq!(e_sh.shadow_target_pop, 1, "Over-cap target_pop must step down by 1 per scheduled update!");
    assert_eq!(e_sh.shadows.len(), 1, "1 shadow matches target_pop=1 after first step down!");
    e_sh.shadow_pop_cd = DT * 0.5;
    e_sh.step_single_tick();
    assert_eq!(e_sh.shadow_target_pop, 0);
    assert!(e_sh.shadows.is_empty(), "Immediate reconciliation at target_pop=0 must clean up idle unprovoked shadow!");

    // Ceiling guard (F-038): at target_pop == maxpop (1) and 80 sanity, native spawner must NOT decrease.
    for s in 1..=50u64 {
        let mut ec = ArenaEnv::new(cfg.clone(), s);
        ec.player.sanity = 80.0;
        ec.shadow_target_pop = 1;
        ec.shadow_pop_cd = DT * 0.5;
        ec.step_single_tick();
        assert_eq!(ec.shadow_target_pop, 1, "target_pop at maxpop ceiling (1) must NOT drop on dec roll!");
    }

    // Bounded retaliation & sane disengagement (F-051): provoked shadow fights while active, then disengages after 6s+2.5s.
    let mut sp_ret = Shadow::spawn(777, ShadowKind::CrawlingHorror, -630.0, 562.0);
    let mut r_ret = Rng::seed(3);
    let ar_ret = Arena::world7(&mut r_ret, 0.0);
    sp_ret.take_hit(10.0, -634.0, 562.0, &ar_ret, &mut r_ret);
    assert!(sp_ret.is_engaged() && sp_ret.provoked_rem == SHADOW_PROVOKED_SECS);
    sp_ret.attacking = false;
    for _ in 0..200 {
        let _ = sp_ret.tick(DT, -634.0, 562.0, &ar_ret, false, false);
    }
    assert!(!sp_ret.is_engaged() && sp_ret.provoked_rem == 0.0 && sp_ret.deaggro_rem == 0.0, "Provoked shadow must disengage after 6.0s recovery while sane!");

    // Recent-attack grace period & native attack-exit target drop (F-053):
    // Engaged shadow A at provoked_rem=0.05s is retained after A's executed swing exits naturally
    // (combat_target=None, last_combat_target=A), stays retained during B's swing, and is evicted
    // when B's swing exits naturally (both unchained and chained) even without a third target C.
    let mut e_ra = ArenaEnv::new(cfg.clone(), 23);
    e_ra.shadow_pop_cd = 999.0;
    e_ra.shadow_target_pop = 2; // hold A and B while verifying target drop
    e_ra.shadow_spawn_cd = None;
    e_ra.player.sanity = 60.0;
    e_ra.player.insane = false;
    e_ra.player.hands = HandItem::Hambat;
    e_ra.player.glow_rem = 55.0;
    e_ra.player.update_lighting(&e_ra.arena, None);
    let sid_a = e_ra.arena.alloc_id();
    let mut s_a = Shadow::spawn(sid_a, ShadowKind::CrawlingHorror, e_ra.player.x + 2.0, e_ra.player.z);
    s_a.aggro_engaged = true;
    s_a.deaggro_started = true;
    s_a.deaggro_rem = 0.0;
    s_a.provoked_rem = 0.05;
    s_a.cooldown = 99.0;
    let sid_b = e_ra.arena.alloc_id();
    let mut s_b = Shadow::spawn(sid_b, ShadowKind::CrawlingHorror, e_ra.player.x + 5.0, e_ra.player.z);
    s_b.cooldown = 99.0;
    e_ra.shadows.push(s_a);
    e_ra.shadows.push(s_b);
    // Start swing at A, move A past reach before Frame 8 so the swing executes & misses naturally
    // (preserving last_start_attack_rem without refreshing provoked_rem).
    e_ra.step(PolicyAction::new(0, VerbAction::AttackNearestCrawler));
    assert_eq!(e_ra.player.combat_target, Some(dst_ag_sim::player::SwingTarget::Shadow(sid_a)));
    e_ra.shadows[0].x = e_ra.player.x + 6.0;
    e_ra.shadows[1].x = e_ra.player.x + 9.0;
    for _ in 0..12 {
        e_ra.step_single_tick();
    }
    assert!(!e_ra.player.swing_active, "Swing at A must exit naturally!");
    assert_eq!(e_ra.player.combat_target, None);
    assert_eq!(e_ra.player.last_combat_target, Some(dst_ag_sim::player::SwingTarget::Shadow(sid_a)));
    assert!(e_ra.player.last_start_attack_rem > 4.0);
    let a_after = e_ra.shadows.iter().find(|s| s.id == sid_a).unwrap();
    assert!(a_after.provoked_rem == 0.0 && a_after.is_engaged(), "A stays retained after executed swing exit!");
    // Attack B (combat_target starts empty -> preserves last_combat_target=A during B's swing).
    e_ra.shadows[1].x = e_ra.player.x + 1.5;
    e_ra.shadows[0].x = e_ra.player.x + 6.0;
    e_ra.step(PolicyAction::new(0, VerbAction::AttackNearestCrawler));
    assert_eq!(e_ra.player.combat_target, Some(dst_ag_sim::player::SwingTarget::Shadow(sid_b)));
    assert_eq!(e_ra.player.last_combat_target, Some(dst_ag_sim::player::SwingTarget::Shadow(sid_a)));
    assert!(e_ra.shadows.iter().find(|s| s.id == sid_a).unwrap().is_engaged(), "A remains last_combat_target during B's swing!");
    // Complete B's swing naturally (no third target C): B drops into last_combat_target, evicting A!
    e_ra.shadows[1].x = e_ra.player.x + 6.0;
    for _ in 0..12 {
        e_ra.step_single_tick();
    }
    assert!(!e_ra.player.swing_active);
    assert_eq!(e_ra.player.combat_target, None);
    assert_eq!(e_ra.player.last_combat_target, Some(dst_ag_sim::player::SwingTarget::Shadow(sid_b)));
    assert!(!e_ra.shadows.iter().find(|s| s.id == sid_a).unwrap().is_engaged(), "A must disengage when B's swing exits!");
    // Chained attack path: re-engage A with expired provoked_rem, start B, queue chained B swing -> exit_swing drops A!
    let a_idx = e_ra.shadows.iter().position(|s| s.id == sid_a).unwrap();
    let b_idx = e_ra.shadows.iter().position(|s| s.id == sid_b).unwrap();
    e_ra.shadows[a_idx].aggro_engaged = true;
    e_ra.shadows[a_idx].deaggro_started = true;
    e_ra.shadows[a_idx].deaggro_rem = 0.0;
    e_ra.shadows[a_idx].provoked_rem = 0.05;
    e_ra.player.combat_target = None;
    e_ra.player.last_combat_target = Some(dst_ag_sim::player::SwingTarget::Shadow(sid_a));
    e_ra.shadows[b_idx].x = e_ra.player.x + 1.5;
    e_ra.shadows[a_idx].x = e_ra.player.x + 6.0;
    e_ra.step(PolicyAction::new(0, VerbAction::AttackNearestCrawler)); // starts B
    e_ra.shadows[b_idx].x = e_ra.player.x + 2.0;
    e_ra.step(PolicyAction::new(0, VerbAction::AttackNearestCrawler)); // queues chain_armed on B
    e_ra.shadows[b_idx].x = e_ra.player.x + 6.0;
    for _ in 0..4 {
        e_ra.step_single_tick(); // passes Frame 8 as executed miss
    }
    e_ra.shadows[b_idx].x = e_ra.player.x + 1.8;
    for _ in 0..6 {
        e_ra.step_single_tick(); // Frame 13/14 chains cleanly into 2nd swing on B
    }
    assert_eq!(e_ra.player.combat_target, Some(dst_ag_sim::player::SwingTarget::Shadow(sid_b)));
    assert_eq!(e_ra.player.last_combat_target, Some(dst_ag_sim::player::SwingTarget::Shadow(sid_b)));
    assert!(!e_ra.shadows.iter().find(|s| s.id == sid_a).unwrap().is_engaged(), "Chained B attack must NOT keep A retained!");
    // Cleanup removes disengaged A once B is engaged and population target drops below len.
    e_ra.shadows[b_idx].aggro_engaged = true;
    e_ra.shadow_target_pop = 1;
    e_ra.shadow_spawn_cd = Some(DT * 0.5);
    e_ra.step_single_tick();
    assert!(e_ra.shadows.iter().all(|s| s.id != sid_a), "Disengaged A must be removed by cleanup!");

    // Pre-impact cancellation (F-056):
    // 1) Movement cancel before Frame 8 clears last_start_attack_rem so engaged A disengages when provoked_rem expires.
    let mut e_mc = ArenaEnv::new(cfg.clone(), 27);
    e_mc.shadow_pop_cd = 999.0;
    e_mc.shadow_target_pop = 1;
    e_mc.player.sanity = 60.0;
    e_mc.player.insane = false;
    e_mc.player.hands = HandItem::Hambat;
    e_mc.player.glow_rem = 55.0;
    e_mc.player.update_lighting(&e_mc.arena, None);
    let sid_mc = e_mc.arena.alloc_id();
    let mut s_mc = Shadow::spawn(sid_mc, ShadowKind::CrawlingHorror, e_mc.player.x + 2.0, e_mc.player.z);
    s_mc.aggro_engaged = true;
    s_mc.deaggro_started = true;
    s_mc.deaggro_rem = 0.0;
    s_mc.provoked_rem = 0.05;
    s_mc.cooldown = 99.0;
    e_mc.shadows.push(s_mc);
    e_mc.step(PolicyAction::new(0, VerbAction::AttackNearestCrawler)); // 3 ticks (< Frame 8)
    assert!(e_mc.player.swing_active && !e_mc.player.swing_hit_done);
    e_mc.step(PolicyAction::new(1, VerbAction::None)); // move cancels before impact
    assert!(!e_mc.player.swing_active && e_mc.player.last_start_attack_rem == 0.0, "Pre-impact move cancel must clear last_start_attack_rem!");
    assert!(!e_mc.shadows[0].is_engaged(), "Engaged shadow must disengage after aborted swing!");

    // 2) Damage interruption before Frame 8 clears last_start_attack_rem identically.
    let mut e_dc = ArenaEnv::new(cfg.clone(), 28);
    e_dc.shadow_pop_cd = 999.0;
    e_dc.shadow_target_pop = 1;
    e_dc.player.sanity = 60.0;
    e_dc.player.insane = false;
    e_dc.player.hands = HandItem::Hambat;
    e_dc.player.glow_rem = 55.0;
    e_dc.player.update_lighting(&e_dc.arena, None);
    let sid_dc = e_dc.arena.alloc_id();
    let mut s_dc = Shadow::spawn(sid_dc, ShadowKind::CrawlingHorror, e_dc.player.x + 2.0, e_dc.player.z);
    s_dc.aggro_engaged = true;
    s_dc.deaggro_started = true;
    s_dc.deaggro_rem = 0.0;
    s_dc.provoked_rem = 0.05;
    s_dc.cooldown = 99.0;
    e_dc.shadows.push(s_dc);
    e_dc.step(PolicyAction::new(0, VerbAction::AttackNearestCrawler));
    assert!(e_dc.player.swing_active && !e_dc.player.swing_hit_done);
    e_dc.player.apply_damage(10.0);
    assert!(!e_dc.player.swing_active && e_dc.player.last_start_attack_rem == 0.0, "Pre-impact damage flinch must clear last_start_attack_rem!");
    e_dc.step_single_tick();
    assert!(!e_dc.shadows[0].is_engaged(), "Engaged shadow must disengage after damage-interrupted swing!");

    // 3) Executed miss canceled AFTER Frame 8 preserves last_start_attack_rem and retains engaged A.
    let mut e_pm = ArenaEnv::new(cfg.clone(), 29);
    e_pm.shadow_pop_cd = 999.0;
    e_pm.shadow_target_pop = 1;
    e_pm.player.sanity = 60.0;
    e_pm.player.insane = false;
    e_pm.player.hands = HandItem::Hambat;
    e_pm.player.glow_rem = 55.0;
    e_pm.player.update_lighting(&e_pm.arena, None);
    let sid_pm = e_pm.arena.alloc_id();
    let mut s_pm = Shadow::spawn(sid_pm, ShadowKind::CrawlingHorror, e_pm.player.x + 2.0, e_pm.player.z);
    s_pm.aggro_engaged = true;
    s_pm.deaggro_started = true;
    s_pm.deaggro_rem = 0.0;
    s_pm.provoked_rem = 0.05;
    s_pm.cooldown = 99.0;
    e_pm.shadows.push(s_pm);
    e_pm.step(PolicyAction::new(0, VerbAction::AttackNearestCrawler)); // 3 ticks
    e_pm.shadows[0].x = e_pm.player.x + 6.0; // out of reach so Frame 8 executes and misses
    for _ in 0..6 {
        e_pm.step_single_tick(); // total 9 ticks -> past Frame 8
    }
    assert!(e_pm.player.swing_active && e_pm.player.swing_hit_done);
    e_pm.step(PolicyAction::new(1, VerbAction::None)); // cancel recovery after executed miss
    assert!(!e_pm.player.swing_active && e_pm.player.last_start_attack_rem > 4.0, "Post-impact cancel must preserve last_start_attack_rem!");
    assert!(e_pm.shadows[0].provoked_rem == 0.0 && e_pm.shadows[0].is_engaged(), "Engaged shadow stays retained after executed miss!");

    // Neutral shadow with ready attack (F-054):
    // 1) Starting and canceling/missing a swing while sane must NOT provoke the neutral shadow.
    let mut e_n1 = ArenaEnv::new(cfg.clone(), 25);
    e_n1.shadow_pop_cd = 999.0;
    e_n1.player.sanity = 60.0;
    e_n1.player.insane = false;
    e_n1.player.hands = HandItem::Hambat;
    e_n1.player.glow_rem = 55.0;
    e_n1.player.update_lighting(&e_n1.arena, None);
    let sid_n1 = e_n1.arena.alloc_id();
    let mut s_n1 = Shadow::spawn(sid_n1, ShadowKind::CrawlingHorror, e_n1.player.x + 2.0, e_n1.player.z);
    s_n1.cooldown = 0.0; // ready to attack immediately if provoked!
    e_n1.shadows.push(s_n1);
    e_n1.step(PolicyAction::new(0, VerbAction::AttackNearestCrawler));
    // Move shadow out of range before Frame 8 so the swing misses.
    e_n1.shadows[0].x = e_n1.player.x + 8.0;
    for _ in 0..10 {
        e_n1.step_single_tick();
    }
    assert!(!e_n1.shadows[0].is_engaged() && !e_n1.shadows[0].attacking, "Missed swing at neutral shadow must NOT provoke it!");
    assert_eq!(e_n1.shadow_hits_taken, 0);

    // 2) Landed first hit on a neutral shadow with ready attack MUST teleport it (no premature windup).
    let mut e_n2 = ArenaEnv::new(cfg.clone(), 26);
    e_n2.shadow_pop_cd = 999.0;
    e_n2.player.sanity = 60.0;
    e_n2.player.insane = false;
    e_n2.player.hands = HandItem::Hambat;
    e_n2.player.glow_rem = 55.0;
    e_n2.player.update_lighting(&e_n2.arena, None);
    let sid_n2 = e_n2.arena.alloc_id();
    let mut s_n2 = Shadow::spawn(sid_n2, ShadowKind::CrawlingHorror, e_n2.player.x + 2.0, e_n2.player.z);
    s_n2.cooldown = 0.0; // ready attack would suppress teleport if prematurely provoked!
    e_n2.shadows.push(s_n2);
    e_n2.step(PolicyAction::new(0, VerbAction::AttackNearestCrawler));
    for _ in 0..6 {
        e_n2.step_single_tick();
    }
    assert_eq!(e_n2.shadows[0].teleports, 1, "First landed hit on neutral shadow with ready attack must teleport!");
    assert!(e_n2.shadows[0].is_engaged(), "Landed hit must engage retaliation!");

    // Kill-and-replacement scheduling (F-038): killing a shadow at target_pop=1 schedules 5..15s replacement, NOT instant respawn.
    let mut e_rep = ArenaEnv::new(cfg.clone(), 24);
    e_rep.shadow_pop_cd = 999.0;
    e_rep.shadow_target_pop = 1;
    e_rep.shadow_spawn_cd = None;
    e_rep.player.sanity = 10.0;
    e_rep.player.insane = true;
    e_rep.player.hands = HandItem::Hambat;
    e_rep.player.glow_rem = 55.0;
    e_rep.player.update_lighting(&e_rep.arena, None);
    let sid_rep = e_rep.arena.alloc_id();
    let mut s_rep = Shadow::spawn(sid_rep, ShadowKind::CrawlingHorror, e_rep.player.x + 2.0, e_rep.player.z);
    s_rep.hp = 1.0;
    s_rep.cooldown = 99.0;
    e_rep.shadows.push(s_rep);
    e_rep.step(PolicyAction::new(0, VerbAction::AttackNearestCrawler));
    for _ in 0..8 {
        e_rep.step_single_tick();
    }
    assert!(e_rep.shadows.is_empty(), "Killed shadow must NOT respawn immediately!");
    let delay = e_rep.shadow_spawn_cd.expect("Replacement spawn task must be scheduled!");
    assert!((SHADOW_SPAWN_INTERVAL_MIN - 0.5..=SHADOW_SPAWN_INTERVAL_MAX).contains(&delay), "Replacement delay {delay} outside 5..15s!");
    // Changing target_pop (1 -> 2) while replacement is already pending must preserve existing delay (F-055).
    let mut saw_preserved = false;
    for s in 1..=50u64 {
        let mut ep = ArenaEnv::new(cfg.clone(), s);
        ep.shadow_target_pop = 1;
        ep.player.sanity = 10.0;
        ep.shadow_spawn_cd = Some(9.0);
        ep.shadow_pop_cd = DT * 0.5;
        ep.step_single_tick();
        if ep.shadow_target_pop == 2 {
            let rem = ep.shadow_spawn_cd.expect("Existing spawn task must remain scheduled");
            assert!(
                (rem - (9.0 - DT)).abs() < 1e-4,
                "StartSpawn must preserve existing 9.0s delay on 1->2 transition, got {rem}"
            );
            saw_preserved = true;
            break;
        }
    }
    assert!(saw_preserved, "Expected a deterministic seed triggering shadow_target_pop 1 -> 2!");

    // Population target grows probabilistically (not instantly) at <=100 and <=20 sanity.
    let mut saw_pop_zero = false;
    let mut saw_pop_one = false;
    for s in 1..=50u64 {
        let mut ep = ArenaEnv::new(cfg.clone(), s);
        ep.player.sanity = 80.0;
        ep.shadow_pop_cd = DT * 0.5;
        ep.step_single_tick();
        if ep.shadow_target_pop == 0 { saw_pop_zero = true; }
        if ep.shadow_target_pop == 1 { saw_pop_one = true; }
    }
    assert!(saw_pop_zero && saw_pop_one, "Shadow target_pop adjustment must be probabilistic (0 and 1 seen)!");

    // 2. Glowberry finishing on exact Charlie threshold tick MUST protect Wilson (F-014).
    let mut eg = ArenaEnv::new(cfg.clone(), 6);
    eg.arena.flowers.clear();
    eg.player.x = -634.0;
    eg.player.z = 562.0;
    eg.player.hands = HandItem::None;
    eg.player.lantern_fuel = 0.0;
    eg.player.dark_timer = 4.99;
    eg.player.dark_ticks = 150;
    eg.player.charlie_target = 5.0;
    eg.player.eat_kind = Some(dst_ag_sim::player::EatKind::Glowberry);
    eg.player.eat_rem = 0.01;
    eg.player.glow_cnt = 1;
    eg.ag.state = AgState::StunLoop;
    eg.ag.stun_target_ticks = 3000;
    eg.step_single_tick();
    assert_eq!(eg.player.charlie_hits, 0, "Glowberry completing on Charlie tick must block strike!");
    assert!(eg.player.in_light && eg.player.glow_rem > 59.0);

    // 3. STOP cancels outstanding out-of-range shadow pursuit (F-005).
    let mut es = ArenaEnv::new(cfg.clone(), 9);
    let sid = es.arena.alloc_id();
    let mut s = Shadow::spawn(sid, ShadowKind::CrawlingHorror, es.player.x + 8.0, es.player.z);
    s.cooldown = 99.0;
    es.shadow_target_pop = 1;
    es.shadows.push(s);
    es.step(PolicyAction::new(0, VerbAction::AttackNearestCrawler));
    assert_eq!(es.pending_shadow_target, Some(sid));
    let px0 = es.player.x;
    es.step(PolicyAction::HOLD);
    assert_eq!(es.pending_shadow_target, None, "STOP must cancel shadow pursuit!");
    assert!((es.player.x - px0).abs() < 1e-4, "Wilson must not keep chasing after STOP!");

    // 4. Eat / craft rejected & masked during active melee swing (F-006).
    let mut ei = ArenaEnv::new(cfg.clone(), 10);
    ei.player.swing_active = true;
    ei.player.swing_target = Some(SwingTarget::Ag);
    let m = ei.action_mask();
    assert!(!m.verb_ok[9] && !m.verb_ok[10] && !m.verb_ok[11] && !m.verb_ok[12]);
    let ok_before = ei.total_verbs_ok;
    ei.step(PolicyAction::new(0, VerbAction::EatBluecap));
    ei.step(PolicyAction::new(0, VerbAction::CraftFootballhat));
    assert_eq!(ei.total_verbs_ok, ok_before);
    assert!(ei.player.eat_kind.is_none() && ei.player.craft_kind.is_none());

    // 5. RuinsNightmare final-tick dash impact clears attacking state and sets cooldown (F-013).
    let mut rn = Shadow::spawn(999, ShadowKind::RuinsNightmare, -634.0, 562.0);
    rn.attacking = true;
    rn.dash_rem = DT * 0.5;
    rn.dash_dx = 1.0;
    rn.dash_dz = 0.0;
    let ar = Arena::world7(&mut Rng::seed(1), 0.0);
    let hit = rn.tick(DT, -633.0, 562.0, &ar, true, false);
    assert!(hit.is_some());
    assert!(!rn.attacking && rn.dash_rem == 0.0 && rn.cooldown >= BEAK_ATK_COOLDOWN - 1e-4);

    // 6. Clearance ray detects forward pillar centered beyond max_dist (F-015) and ignores rearward off-axis pillar (F-026).
    let mut ac = Arena::world7(&mut Rng::seed(1), 0.0);
    ac.pillars.clear();
    ac.pillars.push(dst_ag_sim::arena::Pillar::permanent_pillar(1, -624.0, 562.1)); // 21u East of -645.0
    let c = ac.clearance_along(-645.0, 562.1, 1.0, 0.0, 20.0);
    assert!((c - (21.0 - PILLAR_PERM_PLAYER_CLEAR)).abs() < 0.05, "Expected near-surface clip ~18.15u, got {c}");
    ac.pillars.clear();
    ac.pillars.push(dst_ag_sim::arena::Pillar::permanent_pillar(2, -636.0, 564.1)); // offset (-2.0, +2.1) behind (-634.0, 562.0)
    let c_rear = ac.clearance_along(-634.0, 562.0, 1.0, 0.0, 15.0);
    assert!(c_rear > 14.0, "Rearward off-axis pillar must NOT block forward clearance (got {c_rear})");

    // 7. JSON parser rejects deep nesting, leading zeros, overflowing exponents & f32 narrowing overflow (F-002, F-017).
    let deep_arr = format!("{}{}", "[".repeat(128), "]".repeat(128));
    assert!(json::parse(&deep_arr).is_err());
    let deep_obj = format!("{}{}", "{\"a\":".repeat(128), "0".to_string() + &"}".repeat(128));
    assert!(json::parse(&deep_obj).is_err());
    assert!(json::parse("01").is_err());
    assert!(json::parse("-01").is_err());
    assert!(json::parse("1e309").is_err());
    let huge = json::parse("1e40").expect("valid finite f64");
    assert!(huge.as_f32().is_none(), "f64 overflowing f32 must return None!");

    // 8. Baseline out-of-range shadow punish (5.0u) pursues and hits instead of cancelling with HOLD (F-027).
    let mut bcfg = SimConfig::default();
    bcfg.latency = LatencyConfig::fixed_ms(180.0);
    let mut eb = ArenaEnv::new(bcfg, 33);
    eb.arena.pillars.clear();
    eb.player.x = -634.0;
    eb.player.z = 562.0;
    eb.player.hands = HandItem::Hambat;
    eb.player.glow_rem = 55.0;
    eb.player.update_lighting(&eb.arena, eb.ag.fire_pos());
    eb.ag.x = -648.0;
    eb.ag.z = 576.0;
    eb.ag.state = AgState::Walk;
    eb.ag.atk_cd = 99.0;
    eb.ag.rammed_cd = 99.0;
    let bsid = eb.arena.alloc_id();
    let mut bs = Shadow::spawn(bsid, ShadowKind::CrawlingHorror, -629.0, 562.0); // 5.0u East
    bs.attacking = true;
    bs.atk_elapsed = 0.55;
    bs.atk_impact_done = true;
    eb.shadow_target_pop = 1;
    eb.shadows.push(bs);
    let mut bbot = ScriptedBaseline::new();
    let mut hit_shadow = false;
    let mut bobs = eb.observe();
    for _ in 0..18 {
        let (act, _why) = bbot.act(&bobs);
        // Freeze shadow at 5.0u so test exercises pursuit-to-hit cleanly.
        if !eb.shadows.is_empty() {
            eb.shadows[0].x = -629.0;
            eb.shadows[0].z = 562.0;
            eb.shadows[0].attacking = true;
            eb.shadows[0].atk_elapsed = 0.55;
            eb.shadows[0].atk_impact_done = true;
        }
        bobs = eb.step(act).obs;
        if eb.shadows.is_empty() || eb.shadows[0].hp < CRAWLER_MAX_HP {
            hit_shadow = true;
            break;
        }
    }
    assert!(hit_shadow, "Baseline must pursue and hit a 5.0u shadow instead of cancelling with HOLD!");

    // 8b. Entering lantern pickup range (3.3u toward 5.5u recovering shadow) must NOT interrupt pursuit at 180 ms RTT (F-027).
    let mut bcfg2 = SimConfig::default();
    bcfg2.latency = LatencyConfig::fixed_ms(180.0);
    let mut eb2 = ArenaEnv::new(bcfg2, 34);
    eb2.arena.pillars.clear();
    eb2.arena.flowers.clear();
    eb2.player.x = -634.0;
    eb2.player.z = 562.0;
    eb2.player.hands = HandItem::Hambat;
    eb2.player.has_lantern_carried = false;
    eb2.player.ground_lantern = Some(dst_ag_sim::arena::GroundLantern { x: -630.7, z: 562.0, lit: true }); // 3.3u East
    eb2.player.update_lighting(&eb2.arena, eb2.ag.fire_pos());
    eb2.ag.x = -648.0;
    eb2.ag.z = 576.0;
    eb2.ag.state = AgState::Walk;
    eb2.ag.atk_cd = 99.0;
    eb2.ag.rammed_cd = 99.0;
    let bsid2 = eb2.arena.alloc_id();
    let mut bs2 = Shadow::spawn(bsid2, ShadowKind::CrawlingHorror, -628.5, 562.0); // 5.5u East
    bs2.attacking = true;
    bs2.atk_elapsed = 0.55;
    bs2.atk_impact_done = true;
    eb2.shadow_target_pop = 1;
    eb2.shadows.push(bs2);
    let mut bbot2 = ScriptedBaseline::new();
    let mut hit_shadow2 = false;
    let mut bobs2 = eb2.observe();
    for _ in 0..18 {
        let (act, why) = bbot2.act(&bobs2);
        assert_ne!(why, "pickup_lantern_free", "Opportunistic pickup must NOT interrupt active shadow pursuit!");
        if !eb2.shadows.is_empty() {
            eb2.shadows[0].x = -628.5;
            eb2.shadows[0].z = 562.0;
            eb2.shadows[0].attacking = true;
            eb2.shadows[0].atk_elapsed = 0.55;
            eb2.shadows[0].atk_impact_done = true;
        }
        bobs2 = eb2.step(act).obs;
        if eb2.shadows.is_empty() || eb2.shadows[0].hp < CRAWLER_MAX_HP {
            hit_shadow2 = true;
            break;
        }
    }
    assert!(hit_shadow2, "Baseline must complete 5.5u shadow pursuit across a dropped lantern at 180 ms RTT!");

    // 9. Heuristic trace loader rejects fractional/invalid counters and non-bool mino_dead (F-018).
    let tmp_dir = std::env::temp_dir();
    let write_tmp = |name: &str, body: &str| {
        let p = tmp_dir.join(format!("dst_ag_sim_test_{name}_{}.json", std::process::id()));
        std::fs::write(&p, body).unwrap();
        p
    };
    let p_frac = write_tmp("hats_frac", r#"{"samples":[{"t":0,"hp":100,"hunger":100,"sanity":50,"px":0,"pz":0,"in_light":true,"hats":1.9}]}"#);
    assert!(dst_ag_sim::replay::load_heuristic_trace_json(&p_frac).is_err());
    let _ = std::fs::remove_file(&p_frac);
    let p_att = write_tmp("att_bad", r#"{"samples":[{"t":0,"hp":100,"hunger":100,"sanity":50,"px":0,"pz":0,"in_light":true,"attempts":"bad"}]}"#);
    assert!(dst_ag_sim::replay::load_heuristic_trace_json(&p_att).is_err());
    let _ = std::fs::remove_file(&p_att);
    let p_md = write_tmp("md_bad", r#"{"samples":[{"t":0,"hp":100,"hunger":100,"sanity":50,"px":0,"pz":0,"in_light":true,"mino_dead":"no"}]}"#);
    assert!(dst_ag_sim::replay::load_heuristic_trace_json(&p_md).is_err());
    let _ = std::fs::remove_file(&p_md);
    let p_ok = write_tmp("opt_ok", r#"{"samples":[{"t":0,"hp":100,"hunger":100,"sanity":50,"px":0,"pz":0,"in_light":true}]}"#);
    assert!(dst_ag_sim::replay::load_heuristic_trace_json(&p_ok).is_ok());
    let _ = std::fs::remove_file(&p_ok);

    // 10. Randomized training spawns (incl. seed 63 & exact-center seeds) never overlap arena walls or permanent pillars (F-033).
    let rcfg = SimConfig::randomized_training();
    for seed in 0..200u64 {
        let renv = ArenaEnv::new(rcfg.clone(), seed);
        assert!(renv.arena.is_passable(renv.player.x, renv.player.z), "seed {seed} spawned out of bounds!");
        for pl in &renv.arena.pillars {
            if pl.permanent {
                let d = dst_ag_sim::arena::dist(renv.player.x, renv.player.z, pl.x, pl.z);
                assert!(d >= PILLAR_PERM_PLAYER_CLEAR, "seed {seed} spawned inside pillar clearance ({d:.3} < {PILLAR_PERM_PLAYER_CLEAR})!");
            }
        }
    }
    // Exact pillar-center resolution must push outward to >= PILLAR_PERM_PLAYER_CLEAR.
    let exact_ar = Arena::world7(&mut Rng::seed(1), 0.0);
    for pl in exact_ar.pillars.iter().filter(|p| p.permanent) {
        let (rx, rz) = exact_ar.resolve_player_pos(pl.x, pl.z);
        let d = dst_ag_sim::arena::dist(rx, rz, pl.x, pl.z);
        assert!(d >= PILLAR_PERM_PLAYER_CLEAR, "exact-center resolution failed on pillar {}: {d:.4}", pl.id);
    }
    for (jitter, seed) in [(1.2852416_f32, 9_993_074u64), (2.1934052_f32, 1_607_730u64)] {
        let mut ecfg = SimConfig::randomized_training();
        ecfg.pillar_jitter = jitter;
        let renv = ArenaEnv::new(ecfg, seed);
        assert!(renv.arena.is_passable(renv.player.x, renv.player.z), "seed {seed} out of bounds!");
        for pl in renv.arena.pillars.iter().filter(|p| p.permanent) {
            let d = dst_ag_sim::arena::dist(renv.player.x, renv.player.z, pl.x, pl.z);
            assert!(d >= PILLAR_PERM_PLAYER_CLEAR, "seed {seed} (jitter={jitter}) overlapped pillar ({d:.4})!");
        }
    }
}


// ---------------------------------------------------------------------------
// Phase 2 Mechanics — flower_cave* cycling, Wilson TOSS torch + skills,
// doshortaction ADDFUEL, optional spider_dropper distraction, and minotaurchest
// ---------------------------------------------------------------------------
#[test]
fn phase2_mechanics_flowers_torch_toss_spiders_refuel_chest() {
    let mut cfg = SimConfig::default();
    cfg.latency = LatencyConfig::zero();
    cfg.spawn_spiders = false;

    // 1. flower_cave* cycling: ON -> Recharging (110s dark) -> Charged (stays dark) -> woken by light!
    let mut ef = ArenaEnv::new(cfg.clone(), 101);
    ef.shadow_pop_cd = 999.0;
    ef.ag.state = AgState::StunLoop;
    ef.ag.stun_target_ticks = 999_999;
    ef.ag.x = -650.0;
    ef.ag.z = 580.0;
    ef.arena.flowers.clear();
    ef.arena.flowers.push(FlowerLight::new_lit(201, -634.0, 562.0, 8.19, 1.0));
    // Place Wilson far from the flower so it stays dark after recharging.
    ef.player.x = -612.0;
    ef.player.z = 582.0;
    ef.player.hands = HandItem::Hambat;
    ef.player.lantern_fuel = 0.0;
    ef.player.glow_rem = 60.0;
    for _ in 0..330 {
        ef.player.glow_rem = 60.0;
        ef.step_single_tick();
    }
    assert_eq!(ef.arena.flowers[0].state, FlowerLightState::Recharging);
    assert_eq!(ef.arena.flowers[0].radius, 0.0, "Recharging flower must go completely dark after tween!");
    for _ in 0..3600 {
        ef.player.glow_rem = 60.0;
        ef.player.hunger = 140.0;
        ef.step_single_tick();
    }
    assert_eq!(ef.arena.flowers[0].state, FlowerLightState::Charged, "Flower must finish 110s recharge into Charged!");
    assert_eq!(ef.arena.flowers[0].radius, 0.0, "Charged flower must stay dark until illuminated!");
    // F-020: Clear glow_rem and all other lights before moving Wilson onto the Charged flower!
    // Must stay dark without torch, then wake strictly when torch is equipped.
    ef.player.glow_rem = 0.0;
    ef.player.lantern_fuel = 0.0;
    ef.player.hands = HandItem::Hambat;
    ef.player.x = -634.0;
    ef.player.z = 562.0;
    ef.player.update_lighting(&ef.arena, None);
    for _ in 0..5 {
        ef.step_single_tick();
    }
    assert_eq!(ef.arena.flowers[0].state, FlowerLightState::Charged, "Unlit Wilson must NOT wake Charged flower!");
    assert_eq!(ef.arena.flowers[0].radius, 0.0);
    // Equip a lit torch -> wakes immediately to On and ramps up along 0.33/0.67 flare curve (F-013)!
    ef.player.hands = HandItem::Torch;
    ef.player.set_torches(1, TORCH_FULL_SECS);
    ef.step_single_tick();
    assert_eq!(ef.arena.flowers[0].state, FlowerLightState::On, "Illuminating Charged flower with torch must wake it to On!");
    // Pin tween_dur = 6.0s (180 ticks) to assert exact 0.33 peak (tick 60 = 1/3 -> ~1.33*base), midpoint (tick 90), and end (tick 180 = base).
    ef.arena.flowers[0].tween_dur = 6.0;
    ef.arena.flowers[0].tween_elapsed = 0.0;
    ef.arena.flowers[0].radius = 0.0;
    let base_r = ef.arena.flowers[0].base_radius;
    for _ in 0..60 {
        ef.step_single_tick(); // k = 60/180 = 0.3333 -> right at peak
    }
    let r_third = ef.arena.flowers[0].radius;
    assert!(
        (r_third - base_r * FLOWER_CAVE_FLARE_MULT).abs() < 0.15,
        "Flower flare must peak at 1/3 tween (~{:.2}), got {r_third:.2}",
        base_r * FLOWER_CAVE_FLARE_MULT
    );
    for _ in 0..30 {
        ef.step_single_tick(); // k = 90/180 = 0.50 -> decaying from 1.33*base toward base
    }
    let r_mid = ef.arena.flowers[0].radius;
    assert!(
        r_mid < r_third && r_mid > base_r * 1.15,
        "Flower at midpoint must be decaying between peak and base: peak={r_third:.2}, mid={r_mid:.2}, base={base_r:.2}"
    );
    for _ in 0..90 {
        ef.step_single_tick(); // k = 1.0 -> settles to base_r
    }
    assert!((ef.arena.flowers[0].radius - base_r).abs() < 1e-3);

    // 2. Wilson Torch Skill (0.5x fuel, radius 5.0) + TOSS throw_keep_equip (Frame 7 release, Frame 14 idle, ballistic arc) + Frame-6 PickupTorch.
    let mut et_skill = ArenaEnv::new(cfg.clone(), 102);
    let mut no_skill_cfg = cfg.clone();
    no_skill_cfg.torch_skill = false;
    let mut et_base = ArenaEnv::new(no_skill_cfg, 102);
    for e in [&mut et_skill, &mut et_base] {
        e.shadow_pop_cd = 999.0;
        e.arena.flowers.clear();
        e.ag.state = AgState::StunLoop;
        e.ag.stun_target_ticks = 99_999;
        e.player.hands = HandItem::Torch;
        e.player.set_torches(1, TORCH_FULL_SECS);
        e.player.update_lighting(&e.arena, None);
    }
    assert_eq!(et_skill.player.torch_light_radius(), TORCH_SKILL_LIGHT_RADIUS);
    assert_eq!(et_base.player.torch_light_radius(), TORCH_LIGHT_RADIUS);
    for _ in 0..300 {
        et_skill.step_single_tick();
        et_base.step_single_tick();
    }
    let spent_skill = TORCH_FULL_SECS - et_skill.player.active_torch_fuel();
    let spent_base = TORCH_FULL_SECS - et_base.player.active_torch_fuel();
    assert!(
        (spent_skill - 5.0).abs() < 0.15 && (spent_base - 10.0).abs() < 0.15,
        "Torch skill 0.5x fuel rate mismatch: skill={spent_skill}, base={spent_base}"
    );
    assert!(!et_base.action_mask().verb_ok[14], "Un-skilled Wilson must NOT have TossTorch!");

    // F-009 & F-011: TossTorch while holding Hambat temporarily equips torch during Frames 1..6 (lights + burns),
    // releases at exact Frame 7 restoring Hambat, stays busy through Frame 13, unlocks at Frame 14,
    // flies high-arc ballistic trajectory (~27-28 ticks), and PickupTorch runs a Frame-6 doshortaction (F-012).
    let mut et = ArenaEnv::new(cfg.clone(), 103);
    et.shadow_pop_cd = 999.0;
    et.arena.flowers.clear();
    et.ag.state = AgState::StunLoop;
    et.ag.stun_target_ticks = 99_999;
    et.player.x = -634.0;
    et.player.z = 562.0;
    et.player.hands = HandItem::Hambat;
    et.player.lantern_fuel = 0.0;
    et.player.set_torches(2, 60.0);
    et.player.update_lighting(&et.arena, None);
    assert!(!et.player.in_light);
    assert!(et.action_mask().verb_ok[14]);
    et.step(PolicyAction::new(1, VerbAction::TossTorch)); // East 4.0u, 3 ticks (< 7t cast)
    assert!(et.player.is_busy(), "TossTorch must be busy during windup!");
    assert_eq!(et.player.hands, HandItem::Torch, "throw_keep_equip must temporarily equip Torch during Frames 1..6!");
    assert!(et.player.in_light, "Temporarily equipped Torch must light Wilson during windup!");
    assert!(et.player.active_torch_fuel() < 60.0, "Temporarily equipped Torch must burn fuel during windup!");
    assert!(et.arena.ground_torches.is_empty(), "Torch must not spawn before Frame 7 release!");
    for _ in 0..3 {
        et.step_single_tick(); // tick 6: still not released
    }
    assert!(et.arena.ground_torches.is_empty(), "Torch must NOT release at tick 6!");
    assert_eq!(et.player.hands, HandItem::Torch);
    et.step_single_tick(); // exact tick 7: releases & restores Hambat, enters 7-frame recovery!
    assert_eq!(et.player.hands, HandItem::Hambat, "Frame 7 release must restore Hambat!");
    assert_eq!(et.player.torch_cnt(), 1);
    assert_eq!(et.arena.ground_torches.len(), 1);
    assert!(et.player.is_busy(), "Must stay busy during Frames 8..14 recovery!");
    assert!(!et.action_mask().verb_ok[14], "Cannot start another action during throw recovery!");
    assert!(!et.arena.ground_torches[0].is_landed(), "Just-tossed torch must follow ballistic high arc!");
    assert!(!et.action_mask().verb_ok[15], "In-flight torch cannot be picked up yet!");
    assert!(et.player.in_light, "Lit tossed torch must illuminate Wilson!");
    // Attempt move during recovery -> throw_keep_equip is busy, Wilson stays put through tick 13!
    let x_pre_rec = et.player.x;
    et.latency.push(et.tick, PolicyAction::new(1, VerbAction::None), &mut et.rng);
    for _ in 0..6 {
        et.step_single_tick(); // ticks 8..13
    }
    assert!(et.player.is_busy(), "Must STILL be busy at Frame 13!");
    assert_eq!(et.player.x, x_pre_rec, "Must NOT move during throw recovery!");
    et.step_single_tick(); // exact tick 14: recovery finishes!
    assert!(!et.player.is_busy(), "Throw recovery must complete on exact Frame 14!");
    // Track ballistic landing tick (started ticking on tick 7, so 8 ticks have elapsed by tick 14).
    let mut air_ticks = 8u32;
    while !et.arena.ground_torches[0].is_landed() {
        assert!(air_ticks < 40, "Ballistic torch took too long to land!");
        et.step_single_tick();
        air_ticks += 1;
    }
    assert!((25..=30).contains(&air_ticks), "High-arc 4.0u toss must land around ~26-28 ticks, got {air_ticks}!");
    assert!((et.arena.ground_torches[0].x - (-630.0)).abs() < 0.35, "Landed x={}", et.arena.ground_torches[0].x);
    // F-012: PickupTorch is a Frame-6 doshortaction cancelable by movement!
    et.player.x = et.arena.ground_torches[0].x - 1.5;
    et.player.z = et.arena.ground_torches[0].z;
    assert!(et.action_mask().verb_ok[15]);
    et.step(PolicyAction::new(0, VerbAction::PickupTorch)); // 3 ticks (< 6t)
    assert!(et.player.is_busy() && et.arena.ground_torches.len() == 1, "PickupTorch must wait 6 frames!");
    et.step(PolicyAction::new(1, VerbAction::None)); // move cancels PickupTorch
    assert!(!et.player.is_busy() && et.arena.ground_torches.len() == 1 && et.player.torch_cnt() == 1);
    et.player.x = et.arena.ground_torches[0].x - 1.5;
    et.step(PolicyAction::new(0, VerbAction::PickupTorch)); // 3 ticks
    for _ in 0..2 {
        et.step_single_tick(); // tick 5: still busy
    }
    assert!(et.player.is_busy() && et.arena.ground_torches.len() == 1);
    et.step_single_tick(); // exact tick 6: picks up!
    assert!(et.arena.ground_torches.is_empty());
    assert_eq!(et.player.torch_cnt(), 2);

    // 3. ADDFUEL (RefuelLantern) doshortaction: 6 frames busy, +90s fuel, cancelable by move.
    let mut er = ArenaEnv::new(cfg.clone(), 104);
    er.shadow_pop_cd = 999.0;
    er.ag.state = AgState::StunLoop;
    er.ag.stun_target_ticks = 99_999;
    er.player.lantern_fuel = 200.0;
    er.player.bulb_cnt = 5;
    er.step(PolicyAction::new(0, VerbAction::RefuelLantern)); // 3 ticks (< 6t)
    assert!(er.player.is_busy() && er.player.bulb_cnt == 5, "RefuelLantern must wait 6 frames before consuming bulb!");
    er.step(PolicyAction::new(1, VerbAction::None)); // move cancels before Frame 6
    assert!(!er.player.is_busy() && er.player.bulb_cnt == 5, "Move cancel must abort RefuelLantern without consuming bulb!");
    er.step(PolicyAction::new(0, VerbAction::RefuelLantern)); // 3 ticks
    for _ in 0..2 {
        er.step_single_tick(); // tick 5: still busy
    }
    assert!(er.player.is_busy() && er.player.bulb_cnt == 5, "RefuelLantern must NOT finish at tick 5!");
    er.step_single_tick(); // exact tick 6: completes!
    assert_eq!(er.player.bulb_cnt, 4);
    assert!(er.player.lantern_fuel >= 289.0 && er.player.lantern_fuel <= 290.1, "Expected ~290s lantern fuel, got {}", er.player.lantern_fuel);

    // 4. Optional spider_dropper + dropperweb + AG cross-aggro distraction + exact frame/range gates (F-004, F-015, F-016, F-021).
    let mut saw_web_on = false;
    let mut saw_web_off = false;
    for s in 1..=40u64 {
        let e = ArenaEnv::new(SimConfig::randomized_training(), s);
        if e.arena.dropper_web.active { saw_web_on = true; } else { saw_web_off = true; }
    }
    assert!(saw_web_on && saw_web_off, "Randomized training must train both with and without spiders!");

    // F-015: Guardian alone stepping on dropperweb releases 2 spiders targeting AG, triggering mutual combat!
    let mut sp_cfg = cfg.clone();
    sp_cfg.spawn_spiders = true;
    let mut esp = ArenaEnv::new(sp_cfg, 105);
    esp.shadow_pop_cd = 999.0;
    esp.player.x = -645.0;
    esp.player.z = 575.0; // Far outside dropperweb & spider passive range
    esp.ag.x = DROPPERWEB_X;
    esp.ag.z = DROPPERWEB_Z;
    esp.ag.state = AgState::Walk;
    esp.ag.target = AgTarget::None; // SuggestTarget acquires closer spider on Retarget too
    esp.ag.retarget_ticks = AG_RETARGET_TICKS - 1;
    esp.ag.atk_cd = 0.0;
    esp.step_single_tick();
    assert_eq!(esp.spiders.len(), 2, "AG stepping on dropperweb creep must release 2 spider_droppers!");
    assert!(esp.spiders.iter().all(|s| s.target == SpiderTarget::Ag), "AG-triggered dropperweb must assign SpiderTarget::Ag!");
    let ag_hp_before = esp.ag.hp;
    for _ in 0..90 {
        esp.step_single_tick();
    }
    assert!(esp.ag.hp < ag_hp_before, "AG-triggered spiders must attack and damage AG!");
    assert!(matches!(esp.ag.target, AgTarget::Spider(_)), "AG must retaliate against attacking spider!");

    // F-021: Exact-frame spider melee (d = 2.99 < 3.0 -> Frame 25 hit) and exact 3.0u leap boundary (d = 3.00 -> leap Frame 19 hit)!
    let mut esp_melee = ArenaEnv::new(cfg.clone(), 108);
    esp_melee.shadow_pop_cd = 999.0;
    esp_melee.ag.state = AgState::StunLoop;
    esp_melee.ag.stun_target_ticks = 99_999;
    esp_melee.ag.x = -634.0;
    esp_melee.ag.z = 562.0;
    esp_melee.player.x = -650.0;
    esp_melee.player.z = 580.0;
    let mut msp = Spider::spawn_with_period(921, -634.0 + 2.99, 562.0, SpiderTarget::Ag, 5.0);
    msp.drop_rem = 0.0;
    msp.cooldown = 0.0;
    esp_melee.spiders.push(msp);
    let ag_hp_m0 = esp_melee.ag.hp;
    esp_melee.step_single_tick(); // attack entry tick
    assert!(esp_melee.spiders[0].attacking && !esp_melee.spiders[0].is_leap, "d=2.99 < 3.0 must use stationary melee!");
    for _ in 0..24 {
        esp_melee.step_single_tick(); // atk_ticks 1..=24
        assert_eq!(esp_melee.ag.hp, ag_hp_m0, "Stationary melee must NOT hit before Frame 25!");
    }
    esp_melee.step_single_tick(); // exact atk_ticks = 25!
    assert!((ag_hp_m0 - esp_melee.ag.hp - SPIDER_DROPPER_DAMAGE).abs() < 0.01, "Stationary melee MUST deal 20 dmg on exact Frame 25!");
    for _ in 0..10 {
        esp_melee.step_single_tick(); // finish melee animation (ticks 26..35)
    }
    assert!(!esp_melee.spiders[0].attacking);
    assert!((ag_hp_m0 - esp_melee.ag.hp - SPIDER_DROPPER_DAMAGE).abs() < 0.01, "Melee must hit strictly ONCE!");

    // Exact 3.00u boundary -> warrior_attack leap, NO hit through tick 18, EXACT hit on tick 19, NO 2nd hit through tick 40!
    let mut esp_leap = ArenaEnv::new(cfg.clone(), 107);
    esp_leap.shadow_pop_cd = 999.0;
    esp_leap.ag.state = AgState::StunLoop;
    esp_leap.ag.stun_target_ticks = 99_999;
    esp_leap.ag.x = -634.0;
    esp_leap.ag.z = 562.0;
    esp_leap.player.x = -650.0;
    esp_leap.player.z = 580.0;
    let mut lsp = Spider::spawn_with_period(920, -634.0 + 3.00, 562.0, SpiderTarget::Ag, 5.0);
    lsp.drop_rem = 0.0;
    lsp.cooldown = 0.0;
    esp_leap.spiders.push(lsp);
    let ag_hp_leap0 = esp_leap.ag.hp;
    esp_leap.step_single_tick(); // entry
    assert!(esp_leap.spiders[0].attacking && esp_leap.spiders[0].is_leap, "d=3.00 >= 3.0 must use warrior_attack leap!");
    for _ in 0..18 {
        esp_leap.step_single_tick(); // atk_ticks 1..=18
        assert_eq!(esp_leap.ag.hp, ag_hp_leap0, "Spider leap must NOT hit before Frame 19!");
    }
    esp_leap.step_single_tick(); // exact atk_ticks = 19!
    assert!(
        (ag_hp_leap0 - esp_leap.ag.hp - SPIDER_DROPPER_DAMAGE).abs() < 0.01,
        "Leaping spider must collide with AG solid capsule and deal exact 20 dmg on Frame 19!"
    );
    assert!(
        dst_ag_sim::arena::dist(esp_leap.spiders[0].x, esp_leap.spiders[0].z, esp_leap.ag.x, esp_leap.ag.z)
            >= AG_PHYSICS_RADIUS + SPIDER_DROPPER_PHYSICS_RADIUS - 0.05,
        "Leaping spider must not ghost through AG solid capsule!"
    );
    for _ in 0..21 {
        esp_leap.step_single_tick(); // finish leap + taunt (ticks 20..40)
    }
    assert!(!esp_leap.spiders[0].attacking);
    assert!((ag_hp_leap0 - esp_leap.ag.hp - SPIDER_DROPPER_DAMAGE).abs() < 0.01, "Leap must hit strictly ONCE!");

    // Verify Wilson AttackNearestSpider kills a low-HP spider and increments spider_kills.
    esp_leap.player.x = esp_leap.spiders[0].x - 1.5;
    esp_leap.player.z = esp_leap.spiders[0].z;
    esp_leap.player.hands = HandItem::Hambat;
    esp_leap.player.glow_rem = 55.0;
    esp_leap.player.update_lighting(&esp_leap.arena, None);
    esp_leap.spiders[0].hp = 20.0;
    assert!(esp_leap.action_mask().verb_ok[16]);
    esp_leap.step(PolicyAction::new(0, VerbAction::AttackNearestSpider));
    for _ in 0..8 {
        esp_leap.step_single_tick();
    }
    assert_eq!(esp_leap.spider_kills, 1);
    assert!(esp_leap.spiders.is_empty());

    // 5. Post-AG-kill minotaurchest objective (exact death_tick + 90 spawn, blocked by nearby tentacle, opens when clear!).
    let mut ech_cfg = cfg.clone();
    ech_cfg.require_chest_open = true;
    let mut ech = ArenaEnv::new(ech_cfg, 106);
    ech.shadow_pop_cd = 999.0;
    ech.ag.hp = 10.0;
    ech.ag.state = AgState::StunLoop;
    ech.ag.stun_target_ticks = 999;
    ech.player.hands = HandItem::Hambat;
    ech.player.glow_rem = 55.0;
    ech.player.x = ech.ag.x;
    ech.player.z = ech.ag.z - 2.2;
    ech.player.update_lighting(&ech.arena, None);
    ech.latency.push(ech.tick, PolicyAction::new(0, VerbAction::AttackAg), &mut ech.rng);
    let mut death_tick = None;
    for _ in 0..12 {
        ech.step_single_tick();
        if ech.ag.state == AgState::Dead {
            death_tick = Some(ech.tick);
            break;
        }
    }
    let dtick = death_tick.expect("AG must die on Frame-8 melee hit");
    assert!(!ech.done, "With require_chest_open=true, episode must continue after AG dies!");
    assert_eq!(ech.chest_spawn_tick, Some(dtick + CHEST_SPAWN_DELAY_TICKS as u64));
    assert!(ech.chest_pos.is_none());
    let tid_ch = ech.arena.alloc_id();
    let mut tn_ch = Tentacle::spawn_blood_puddle(tid_ch, ech.ag.x + 1.5, ech.ag.z);
    tn_ch.state = TentacleState::Active;
    tn_ch.lifetime = 30.0;
    ech.tentacles.push(tn_ch);
    ech.player.x = ech.ag.x - 8.0;
    for _ in 0..89 {
        ech.step_single_tick();
        assert!(ech.chest_pos.is_none(), "Chest must NOT spawn before death_tick + 90 (at tick {})!", ech.tick);
    }
    ech.step_single_tick(); // exact death_tick + 90!
    assert_eq!(ech.tick, dtick + 90);
    assert_eq!(ech.chest_pos, Some((ech.ag.x, ech.ag.z)), "Chest MUST spawn on exact death_tick + 90!");
    assert!(!ech.chest_clear_of_tentacles(), "Tentacle within 4.0u of chest must block OpenChest!");
    ech.player.x = ech.ag.x - 1.5;
    ech.player.z = ech.ag.z;
    assert_eq!(ech.observe()[193], 0.0, "obs[193] must report chest NOT clear!");
    assert!(!ech.action_mask().verb_ok[17], "OpenChest must be masked while tentacle is within 4.0u!");
    ech.tentacles[0].lifetime = DT * 0.5;
    ech.player.x = ech.ag.x - 8.0;
    for _ in 0..25 {
        ech.step_single_tick();
    }
    assert!(ech.tentacles.is_empty() && ech.chest_clear_of_tentacles());
    ech.player.x = ech.ag.x - 1.5;
    ech.player.z = ech.ag.z;
    assert_eq!(ech.observe()[193], 1.0);
    assert!(ech.action_mask().verb_ok[17], "OpenChest must unlock once chest tentacles clear!");
    let r1 = ech.step(PolicyAction::new(0, VerbAction::OpenChest));
    assert!(!r1.done, "OpenChest takes 6 frames (2 policy steps)!");
    let r2 = ech.step(PolicyAction::HOLD);
    assert!(r2.done && r2.outcome == Outcome::ChestOpened && r2.reward >= 9.99, "Expected ChestOpened win bonus, got {:?}", r2);
    let r3 = ech.step(PolicyAction::HOLD);
    assert!(!r3.done && r3.reward == 0.0, "Terminal ChestOpened must fire strictly ONCE!");
}

// ---------------------------------------------------------------------------
// Codex Round 1 Fidelity, Privacy & Edge-Case Regressions (F-003..F-019)
// ---------------------------------------------------------------------------
#[test]
fn codex_round1_fidelity_and_privacy_regressions() {
    let mut cfg = SimConfig::default();
    cfg.latency = LatencyConfig::zero();
    cfg.spawn_spiders = false;

    // F-003: Simultaneous lethal spider hits against Wilson & AG -> WilsonDied wins (NOT AgKilled)!
    let mut e_sim = ArenaEnv::new(cfg.clone(), 201);
    e_sim.config.require_chest_open = false;
    e_sim.shadow_pop_cd = 999.0;
    e_sim.player.hp = 1.0;
    e_sim.player.head_durability = 0.0;
    e_sim.player.spare_hats = 0;
    e_sim.player.x = -645.0;
    e_sim.player.z = 562.0;
    e_sim.ag.hp = 10.0;
    e_sim.ag.x = -625.0;
    e_sim.ag.z = 562.0;
    e_sim.ag.state = AgState::StunLoop;
    e_sim.ag.stun_target_ticks = 999;
    let mut sp_w = Spider::spawn_with_period(801, -643.5, 562.0, SpiderTarget::Wilson, 5.0);
    sp_w.drop_rem = 0.0;
    sp_w.attacking = true;
    sp_w.is_leap = false;
    sp_w.atk_target = SpiderTarget::Wilson;
    sp_w.atk_ticks = SPIDER_DROPPER_MELEE_IMPACT_TICK - 1;
    let mut sp_a = Spider::spawn_with_period(802, -622.5, 562.0, SpiderTarget::Ag, 5.0);
    sp_a.drop_rem = 0.0;
    sp_a.attacking = true;
    sp_a.is_leap = false;
    sp_a.atk_target = SpiderTarget::Ag;
    sp_a.atk_ticks = SPIDER_DROPPER_MELEE_IMPACT_TICK - 1;
    e_sim.spiders.push(sp_w);
    e_sim.spiders.push(sp_a);
    let r_sim = e_sim.step(PolicyAction::HOLD);
    assert!(r_sim.done && r_sim.outcome == Outcome::WilsonDied, "Simultaneous lethal must produce WilsonDied, got {:?}", r_sim.outcome);
    assert!(r_sim.reward < 0.0, "WilsonDied must not award positive AgKilled bonus: {}", r_sim.reward);
    let r_sim2 = e_sim.step(PolicyAction::HOLD);
    assert!(!r_sim2.done && r_sim2.reward == 0.0);

    // F-004: Periodic AG Retarget preserves valid engaged target (SuggestTarget), acquires only when None within 25u,
    // stays None when all candidates >25u!
    let mut e_rt = ArenaEnv::new(cfg.clone(), 202);
    e_rt.shadow_pop_cd = 999.0;
    e_rt.player.x = -648.0;
    e_rt.player.z = 562.0; // 14u West of AG
    e_rt.ag.x = -634.0;
    e_rt.ag.z = 562.0;
    e_rt.ag.target = AgTarget::Wilson;
    e_rt.ag.retarget_ticks = AG_RETARGET_TICKS - 1;
    let mut sp_close = Spider::spawn_with_period(803, -630.0, 562.0, SpiderTarget::None, 5.0); // 4u East of AG
    sp_close.drop_rem = 0.0;
    e_rt.spiders.push(sp_close);
    e_rt.step_single_tick();
    assert_eq!(e_rt.ag.target, AgTarget::Wilson, "Periodic Retarget must NOT forcibly drop valid Wilson target!");
    // When target == None, Retarget acquires the closer spider (4u < 14u <= 25u).
    e_rt.ag.target = AgTarget::None;
    e_rt.ag.retarget_ticks = AG_RETARGET_TICKS - 1;
    e_rt.step_single_tick();
    assert_eq!(e_rt.ag.target, AgTarget::Spider(803), "Retarget must acquire closer candidate when target is None!");
    // When target == None and all candidates > 25u, target must stay None (never default to Wilson).
    e_rt.spiders.clear();
    e_rt.ag.x = -618.0;
    e_rt.ag.z = 545.0;
    e_rt.player.x = -648.0;
    e_rt.player.z = 578.0; // >44u away
    e_rt.ag.target = AgTarget::None;
    e_rt.ag.retarget_ticks = AG_RETARGET_TICKS - 1;
    e_rt.step_single_tick();
    assert_eq!(e_rt.ag.target, AgTarget::None, "Retarget must keep AgTarget::None when no candidate within 25u!");

    // F-005: ShareTarget updates idle neighbor within 30u, skips engaged neighbor & neighbor >30u.
    let mut sps = vec![
        Spider::spawn_with_period(1, -634.0, 562.0, SpiderTarget::None, 5.0),
        Spider::spawn_with_period(2, -624.0, 562.0, SpiderTarget::None, 5.0),     // idle, 10u away
        Spider::spawn_with_period(3, -624.0, 564.0, SpiderTarget::Wilson, 5.0),   // already engaged, 10.2u away
        Spider::spawn_with_period(4, -590.0, 562.0, SpiderTarget::None, 5.0),     // 44u away (>30u)
    ];
    sps[0].take_damage(50.0, SpiderTarget::Ag);
    dst_ag_sim::spiders::share_target(&mut sps, 1, -634.0, 562.0, SpiderTarget::Ag);
    assert_eq!(sps[0].target, SpiderTarget::Ag);
    assert_eq!(sps[1].target, SpiderTarget::Ag, "Idle neighbor within 30u must acquire shared target!");
    assert_eq!(sps[2].target, SpiderTarget::Wilson, "Engaged neighbor must NOT be overridden by ShareTarget!");
    assert_eq!(sps[3].target, SpiderTarget::None, "Spider >30u away must NOT receive ShareTarget!");

    // F-006: In-flight spider attack snapshots victim on entry; mid-swing target switch cannot redirect damage!
    for &(start_dist, is_leap, impact_tick) in &[(2.0f32, false, SPIDER_DROPPER_MELEE_IMPACT_TICK), (4.5f32, true, SPIDER_DROPPER_IMPACT_TICK)] {
        let mut e_snap = ArenaEnv::new(cfg.clone(), 203);
        e_snap.shadow_pop_cd = 999.0;
        e_snap.ag.state = AgState::StunLoop;
        e_snap.ag.stun_target_ticks = 999;
        e_snap.ag.x = -634.0;
        e_snap.ag.z = 562.0;
        e_snap.player.x = -634.0 + start_dist;
        e_snap.player.z = 562.0;
        let mut sp = Spider::spawn_with_period(810, -634.0 + start_dist, 562.0, SpiderTarget::Ag, 5.0);
        sp.drop_rem = 0.0;
        sp.cooldown = 0.0;
        e_snap.spiders.push(sp);
        e_snap.step_single_tick(); // enters attack targeting AG
        assert_eq!(e_snap.spiders[0].is_leap, is_leap);
        assert_eq!(e_snap.spiders[0].atk_target, SpiderTarget::Ag);
        // Move Wilson right onto the spider and flip spider.target to Wilson right before impact!
        for _ in 0..(impact_tick - 1) {
            e_snap.step_single_tick();
        }
        e_snap.player.x = e_snap.spiders[0].x;
        e_snap.player.z = e_snap.spiders[0].z;
        e_snap.spiders[0].target = SpiderTarget::Wilson;
        let hp_w = e_snap.player.hp;
        e_snap.step_single_tick(); // impact tick!
        assert_eq!(e_snap.player.hp, hp_w, "Mid-swing target switch must NEVER redirect damage to Wilson!");
    }

    // F-007: Wilson-targeted AG charge crossing bystander spider deals 0 dmg to bystander; spider-targeted charge hits spider ONCE and stops!
    let mut e_chg = ArenaEnv::new(cfg.clone(), 204);
    e_chg.shadow_pop_cd = 999.0;
    e_chg.arena.pillars.clear();
    e_chg.ag.x = -640.0;
    e_chg.ag.z = 562.0;
    e_chg.ag.state = AgState::Charge;
    e_chg.ag.target = AgTarget::Wilson;
    e_chg.ag.charge_dx = 1.0;
    e_chg.ag.charge_dz = 0.0;
    e_chg.player.x = -620.0;
    e_chg.player.z = 575.0; // off charge lane
    let mut sp_byst = Spider::spawn_with_period(820, -636.0, 562.0, SpiderTarget::None, 5.0);
    sp_byst.drop_rem = 0.0;
    e_chg.spiders.push(sp_byst);
    for _ in 0..15 {
        e_chg.step_single_tick();
    }
    assert_eq!(e_chg.spiders[0].hp, SPIDER_DROPPER_MAX_HP, "Wilson-targeted charge must NOT deal collateral damage to bystander spider!");
    assert_eq!(e_chg.spiders[0].target, SpiderTarget::None);
    // Spider-targeted charge hits target spider ONCE for 100 dmg and stops charge.
    e_chg.ag.x = -640.0;
    e_chg.ag.z = 562.0;
    e_chg.ag.state = AgState::Charge;
    e_chg.ag.atk_cd = 0.0;
    e_chg.ag.target = AgTarget::Spider(820);
    e_chg.ag.charge_dx = 1.0;
    e_chg.ag.charge_dz = 0.0;
    e_chg.spiders[0].x = -636.0;
    e_chg.spiders[0].z = 562.0;
    for _ in 0..10 {
        e_chg.step_single_tick();
    }
    assert_eq!(e_chg.spiders[0].hp, SPIDER_DROPPER_MAX_HP - AG_CHARGE_RAW_DAMAGE);
    assert_eq!(e_chg.ag.state, AgState::Gore, "Charge contact must enter SGminotaur runningattack (Gore)!");
    for _ in 0..AG_GORE_DUR_TICKS {
        e_chg.step_single_tick();
    }
    assert_eq!(e_chg.ag.state, AgState::Walk);

    // F-008 & F-010: Fuel conservation across toss partial -> craft spare -> recover partial -> toss both, PLUS 5 simultaneous active ground torches!
    let mut e_fc = ArenaEnv::new(cfg.clone(), 205);
    e_fc.shadow_pop_cd = 999.0;
    e_fc.arena.flowers.clear();
    e_fc.ag.state = AgState::StunLoop;
    e_fc.ag.stun_target_ticks = 99_999;
    e_fc.player.hands = HandItem::Hambat;
    e_fc.player.set_torches(1, 30.0);
    e_fc.player.grass_cnt = 20;
    e_fc.player.twigs_cnt = 20;
    e_fc.step(PolicyAction::new(1, VerbAction::TossTorch));
    for _ in 0..35 {
        e_fc.step_single_tick(); // finishes Frame 14 & lands ballistic arc
    }
    assert_eq!(e_fc.player.torch_cnt(), 0);
    assert_eq!(e_fc.arena.ground_torches.len(), 1);
    let partial_fuel_landed = e_fc.arena.ground_torches[0].fuel;
    assert!(partial_fuel_landed < 30.0 && partial_fuel_landed > 28.0);
    // Craft a full spare torch (75s), then pick up the partial torch!
    e_fc.step(PolicyAction::new(0, VerbAction::CraftTorch));
    for _ in 0..45 {
        e_fc.step_single_tick();
    }
    assert_eq!(e_fc.player.torch_cnt(), 1);
    assert!((e_fc.player.active_torch_fuel() - TORCH_FULL_SECS).abs() < 1e-3);
    e_fc.player.x = e_fc.arena.ground_torches[0].x - 1.0;
    e_fc.player.z = e_fc.arena.ground_torches[0].z;
    let fuel_before_pu = e_fc.arena.ground_torches[0].fuel;
    e_fc.step(PolicyAction::new(0, VerbAction::PickupTorch));
    for _ in 0..3 {
        e_fc.step_single_tick();
    }
    assert_eq!(e_fc.player.torch_cnt(), 2);
    let total_inv_fuel: f32 = e_fc.player.torch_fuels.iter().sum();
    let expected_total = TORCH_FULL_SECS + (fuel_before_pu - 6.0 * DT * WILSON_TORCH_FUEL_MULT);
    assert!(
        (total_inv_fuel - expected_total).abs() < 0.15,
        "Recovering partial torch with spare present must strictly conserve fuel: got {total_inv_fuel:.2}, expected {expected_total:.2}"
    );
    // F-010: Toss 5 torches before any expires -> all 5 stay active!
    e_fc.player.set_torches(5, TORCH_FULL_SECS);
    for _ in 0..5 {
        e_fc.step(PolicyAction::new(1, VerbAction::TossTorch));
        for _ in 0..12 {
            e_fc.step_single_tick(); // completes 14-frame throw (3 + 12 = 15t)
        }
    }
    assert_eq!(e_fc.arena.ground_torches.len(), 5, "5th tossed torch must NOT delete the 1st burning torch!");

    // F-011 hit-flinch interruption before Frame 7 restores prev_hands with no ground torch spawned!
    let mut e_fl = ArenaEnv::new(cfg.clone(), 206);
    e_fl.shadow_pop_cd = 999.0;
    e_fl.ag.state = AgState::StunLoop;
    e_fl.ag.stun_target_ticks = 99_999;
    e_fl.player.hands = HandItem::Hambat;
    e_fl.player.set_torches(1, 50.0);
    e_fl.step(PolicyAction::new(1, VerbAction::TossTorch)); // 3 ticks into windup
    assert_eq!(e_fl.player.hands, HandItem::Torch);
    e_fl.player.apply_damage(10.0);
    assert_eq!(e_fl.player.hands, HandItem::Hambat, "Interrupting TossTorch before Frame 7 must restore Hambat!");
    assert!(e_fl.arena.ground_torches.is_empty());
    assert_eq!(e_fl.player.torch_cnt(), 1);

    // F-014 & F-016: Per-spider attack period sampled once at spawn + starts on attack entry; hit reach = hitrange + victim radius only!
    let mut e_sp_cd = ArenaEnv::new(cfg.clone(), 207);
    e_sp_cd.shadow_pop_cd = 999.0;
    e_sp_cd.ag.state = AgState::StunLoop;
    e_sp_cd.ag.stun_target_ticks = 99_999;
    e_sp_cd.ag.x = -634.0;
    e_sp_cd.ag.z = 562.0;
    e_sp_cd.player.x = -650.0;
    e_sp_cd.player.z = 580.0;
    let mut sp_p = Spider::spawn_with_period(830, -634.0 + 2.5, 562.0, SpiderTarget::Ag, 4.0); // 120 ticks exact
    sp_p.drop_rem = 0.0;
    sp_p.cooldown = 0.0;
    e_sp_cd.spiders.push(sp_p);
    let mut entries = Vec::new();
    let mut was_atk = false;
    for tk in 1..=260u32 {
        e_sp_cd.step_single_tick();
        let now_atk = e_sp_cd.spiders[0].attacking;
        if now_atk && !was_atk {
            entries.push(tk);
        }
        was_atk = now_atk;
    }
    assert!(entries.len() >= 2, "Expected >=2 spider attacks in 260t, got {entries:?}");
    let gap = entries[1] - entries[0];
    assert!((120..=122).contains(&gap), "Spider attack period must start on entry (~120t for 4.0s, NOT 155t), got {gap}t");
    // F-016: Wilson hit boundary = 3.0 + 0.5 = 3.5u (must MISS at 3.55u, HIT at 3.45u!).
    for &(wd, expect_hit) in &[(3.55f32, false), (3.45f32, true)] {
        let mut e_r = ArenaEnv::new(cfg.clone(), 208);
        e_r.shadow_pop_cd = 999.0;
        e_r.ag.state = AgState::StunLoop;
        e_r.ag.stun_target_ticks = 999;
        e_r.ag.x = -650.0;
        e_r.ag.z = 580.0;
        e_r.player.x = -634.0;
        e_r.player.z = 562.0;
        let mut sp_r = Spider::spawn_with_period(831, -634.0 + wd, 562.0, SpiderTarget::Wilson, 5.0);
        sp_r.drop_rem = 0.0;
        sp_r.attacking = true;
        sp_r.is_leap = false;
        sp_r.atk_target = SpiderTarget::Wilson;
        sp_r.atk_ticks = SPIDER_DROPPER_MELEE_IMPACT_TICK - 1;
        e_r.spiders.push(sp_r);
        let hp0 = e_r.player.hp;
        e_r.step_single_tick();
        assert_eq!(e_r.player.hp < hp0, expect_hit, "Wilson spider hit boundary failed at d={wd}");
    }

    // F-017: Exact death_tick + 90 chest spawn for BOTH burn kill AND spider kill!
    for &kill_by_spider in &[false, true] {
        let mut e_ch = ArenaEnv::new(cfg.clone(), 209);
        e_ch.config.require_chest_open = true;
        e_ch.shadow_pop_cd = 999.0;
        e_ch.player.x = -650.0;
        e_ch.player.z = 580.0;
        e_ch.player.glow_rem = 55.0;
        e_ch.ag.x = -634.0;
        e_ch.ag.z = 562.0;
        e_ch.ag.state = AgState::StunLoop;
        e_ch.ag.stun_target_ticks = 999;
        if kill_by_spider {
            e_ch.ag.hp = 10.0;
            let mut sp_k = Spider::spawn_with_period(840, -634.0 + 2.5, 562.0, SpiderTarget::Ag, 5.0);
            sp_k.drop_rem = 0.0;
            sp_k.attacking = true;
            sp_k.is_leap = false;
            sp_k.atk_target = SpiderTarget::Ag;
            sp_k.atk_ticks = SPIDER_DROPPER_MELEE_IMPACT_TICK - 1;
            e_ch.spiders.push(sp_k);
        } else {
            e_ch.ag.hp = 0.1;
            e_ch.ag.burn_rem = 5.0;
            e_ch.ag.burn_delay = 0.0;
        }
        e_ch.step_single_tick();
        assert_eq!(e_ch.ag.state, AgState::Dead);
        let dtick = e_ch.tick;
        for _ in 0..89 {
            e_ch.step_single_tick();
            assert!(e_ch.chest_pos.is_none(), "Chest spawned early for spider={kill_by_spider}");
        }
        e_ch.step_single_tick();
        assert_eq!(e_ch.tick, dtick + 90);
        assert!(e_ch.chest_pos.is_some(), "Chest did not spawn at exact death_tick+90 for spider={kill_by_spider}");
    }

    // F-018: Baseline standing on edge of a flower light with a dark nearby chest equips lantern and opens chest!
    let mut e_bl = ArenaEnv::new(cfg.clone(), 210);
    e_bl.config.require_chest_open = true;
    e_bl.shadow_pop_cd = 999.0;
    e_bl.arena.flowers.clear();
    e_bl.arena.flowers.push(FlowerLight::new_lit(501, -640.0, 562.0, 6.2, 90.0)); // lights Wilson at -634.0 (d=6.0), NOT chest at -632.0 (d=8.0)!
    e_bl.ag.state = AgState::Dead;
    e_bl.ag.hp = 0.0;
    e_bl.ag.x = -632.0;
    e_bl.ag.z = 562.0;
    e_bl.chest_pos = Some((-632.0, 562.0));
    e_bl.player.x = -634.0;
    e_bl.player.z = 562.0;
    e_bl.player.hands = HandItem::Hambat;
    e_bl.player.lantern_fuel = 300.0;
    e_bl.player.glow_rem = 0.0;
    e_bl.player.update_lighting(&e_bl.arena, None);
    assert!(e_bl.player.in_light, "Wilson must be lit by flower edge");
    assert!(!e_bl.player.can_see_point(&e_bl.arena, None, -632.0, 562.0), "Chest must start dark!");
    let mut bot = ScriptedBaseline::new();
    let mut obs = e_bl.observe();
    for _ in 0..40 {
        let (act, _) = bot.act(&obs);
        obs = e_bl.step(act).obs;
        if e_bl.done {
            break;
        }
    }
    assert_eq!(e_bl.outcome, Outcome::ChestOpened, "Baseline must light dark chest with carried lantern and open it!");

    // F-019: AG dead + Wilson dies before chest -> ag.state == Dead (1 kill) and outcome == WilsonDied (0 wins)!
    let mut e_kw = ArenaEnv::new(cfg.clone(), 211);
    e_kw.config.require_chest_open = true;
    e_kw.ag.state = AgState::Dead;
    e_kw.ag.hp = 0.0;
    e_kw.chest_spawn_tick = Some(e_kw.tick + 90);
    e_kw.player.apply_damage(999.0);
    let r_kw = e_kw.step(PolicyAction::HOLD);
    assert!(r_kw.done && r_kw.outcome == Outcome::WilsonDied && !r_kw.outcome.is_win());
    assert_eq!(e_kw.ag.state, AgState::Dead);
}

// ---------------------------------------------------------------------------
// Codex Round 2 Regressions (F-008, F-011, F-018, F-023, F-024, F-025, F-026)
// ---------------------------------------------------------------------------
#[test]
fn codex_round2_edge_case_regressions() {
    let mut cfg = SimConfig::default();
    cfg.latency = LatencyConfig::zero();
    cfg.spawn_spiders = false;

    // F-008 (reopened): Near-empty tossed torch (0.11s @ 0.5x rate -> ~0.01s left at Frame 7) must NOT gain fuel to DT;
    // it must extinguish on its Frame-7 release tick!
    let mut e_ne = ArenaEnv::new(cfg.clone(), 301);
    e_ne.shadow_pop_cd = 999.0;
    e_ne.arena.flowers.clear();
    e_ne.ag.state = AgState::StunLoop;
    e_ne.ag.stun_target_ticks = 99_999;
    e_ne.player.hands = HandItem::Hambat;
    e_ne.player.set_torches(1, 0.11);
    e_ne.step(PolicyAction::new(1, VerbAction::TossTorch)); // 3 ticks (0.05s burned -> 0.06s left)
    for _ in 0..3 {
        e_ne.step_single_tick(); // ticks 4..6 (0.05s more burned -> ~0.01s left)
    }
    assert!(e_ne.arena.ground_torches.is_empty());
    assert!(e_ne.player.active_torch_fuel() > 0.0 && e_ne.player.active_torch_fuel() < 0.015);
    e_ne.step_single_tick(); // tick 7: releases ~0.01s torch, tick_ground_torches burns 0.01667s -> extinguishes immediately!
    assert!(
        e_ne.arena.ground_torches.is_empty(),
        "Near-empty ~0.01s torch must extinguish on release tick instead of being bumped to DT!"
    );
    assert_eq!(e_ne.player.torch_cnt(), 0);
    assert_eq!(e_ne.player.hands, HandItem::Hambat);

    // F-025: Torch expiring during TossTorch windup cancels throw, restores prior equipment, and leaves spare untouched!
    for &(start_hands, expect_hands) in &[(HandItem::Hambat, HandItem::Hambat), (HandItem::Torch, HandItem::None)] {
        let mut e_exp = ArenaEnv::new(cfg.clone(), 302);
        e_exp.shadow_pop_cd = 999.0;
        e_exp.arena.flowers.clear();
        e_exp.ag.state = AgState::StunLoop;
        e_exp.ag.stun_target_ticks = 99_999;
        e_exp.player.hands = start_hands;
        e_exp.player.torch_fuels = vec![0.05, TORCH_FULL_SECS];
        e_exp.step(PolicyAction::new(1, VerbAction::TossTorch)); // 3 ticks -> 0.05s active torch burns out on tick 3!
        for _ in 0..10 {
            e_exp.step_single_tick();
        }
        assert!(e_exp.arena.ground_torches.is_empty(), "Expiring windup torch must NOT throw spare!");
        assert!(!e_exp.player.is_busy(), "Throw must cancel cleanly when active torch expires!");
        assert_eq!(e_exp.player.hands, expect_hands);
        assert_eq!(e_exp.player.torch_fuels.len(), 1);
        assert!(
            (e_exp.player.torch_fuels[0] - TORCH_FULL_SECS).abs() < 1e-4,
            "Spare full torch must remain completely untouched: got {}",
            e_exp.player.torch_fuels[0]
        );
    }

    // F-011 (reopened): Equipment commands (EquipLantern/Hambat/Torch/DropLantern/PickupLantern) + movement
    // during Frames 8..13 recovery are rejected by both mask and apply_action and cannot unlock movement early!
    let mut e_rec = ArenaEnv::new(cfg.clone(), 303);
    e_rec.shadow_pop_cd = 999.0;
    e_rec.arena.flowers.clear();
    e_rec.ag.state = AgState::StunLoop;
    e_rec.ag.stun_target_ticks = 99_999;
    e_rec.player.hands = HandItem::Hambat;
    e_rec.player.lantern_fuel = 300.0;
    e_rec.player.set_torches(2, TORCH_FULL_SECS);
    e_rec.step(PolicyAction::new(1, VerbAction::TossTorch)); // ticks 1..3
    let m_windup = e_rec.action_mask();
    assert!(!m_windup.verb_ok[4] && !m_windup.verb_ok[5] && !m_windup.verb_ok[6] && !m_windup.verb_ok[7] && !m_windup.verb_ok[8]);
    for _ in 0..4 {
        e_rec.step_single_tick(); // ticks 4..7 -> Frame 7 releases & restores Hambat, enters recovery!
    }
    assert_eq!(e_rec.player.hands, HandItem::Hambat);
    assert!(e_rec.player.is_busy());
    let x_f7 = e_rec.player.x;
    for tk in 8..=13u32 {
        let m_rec = e_rec.action_mask();
        assert!(!m_rec.verb_ok[4] && !m_rec.verb_ok[5] && !m_rec.verb_ok[6] && !m_rec.verb_ok[7] && !m_rec.verb_ok[8], "Mask must reject equipment verbs at recovery frame {tk}!");
        let v_before = e_rec.total_verbs_ok;
        e_rec.latency.push(e_rec.tick, PolicyAction::new(1, VerbAction::EquipLantern), &mut e_rec.rng);
        e_rec.step_single_tick();
        assert_eq!(e_rec.total_verbs_ok, v_before, "EquipLantern must be rejected at recovery frame {tk}!");
        assert_eq!(e_rec.player.hands, HandItem::Hambat, "Hands must not change during recovery frame {tk}!");
        assert_eq!(e_rec.player.x, x_f7, "Movement must remain blocked during recovery frame {tk}!");
        assert!(e_rec.player.is_busy());
    }
    e_rec.step_single_tick(); // Frame 14 completes recovery
    assert!(!e_rec.player.is_busy());
    assert!(e_rec.action_mask().verb_ok[5], "EquipLantern must unlock after Frame 14!");

    // F-018 (reopened): Distant ground lantern (12u behind Wilson) + carried torch -> baseline equips torch and opens dark chest!
    let mut e_bl = ArenaEnv::new(cfg.clone(), 304);
    e_bl.config.require_chest_open = true;
    e_bl.shadow_pop_cd = 999.0;
    e_bl.arena.flowers.clear();
    e_bl.arena.flowers.push(FlowerLight::new_lit(502, -640.0, 562.0, 6.2, 90.0)); // lights Wilson at -634.0, NOT chest at -632.0!
    e_bl.ag.state = AgState::Dead;
    e_bl.ag.hp = 0.0;
    e_bl.ag.x = -632.0;
    e_bl.ag.z = 562.0;
    e_bl.chest_pos = Some((-632.0, 562.0));
    e_bl.player.x = -634.0;
    e_bl.player.z = 562.0;
    e_bl.player.hands = HandItem::Hambat;
    e_bl.player.has_lantern_carried = false;
    e_bl.player.ground_lantern = Some(dst_ag_sim::arena::GroundLantern { x: -646.0, z: 562.0, lit: true }); // 12u West
    e_bl.player.lantern_fuel = 300.0;
    e_bl.player.set_torches(1, 60.0);
    e_bl.player.glow_rem = 0.0;
    e_bl.player.update_lighting(&e_bl.arena, None);
    assert!(e_bl.player.in_light);
    assert!(!e_bl.player.can_see_point(&e_bl.arena, None, -632.0, 562.0));
    let mut bot = ScriptedBaseline::new();
    let mut obs = e_bl.observe();
    for _ in 0..40 {
        let (act, _) = bot.act(&obs);
        obs = e_bl.step(act).obs;
        if e_bl.done {
            break;
        }
    }
    assert_eq!(e_bl.outcome, Outcome::ChestOpened, "Baseline must equip carried torch when lantern is 12u away on ground!");

    // F-027: Equipped empty (0-fuel) carried lantern + usable torch at dark chest -> baseline switches to torch and opens chest!
    let mut e_bl_empty = ArenaEnv::new(cfg.clone(), 309);
    e_bl_empty.config.require_chest_open = true;
    e_bl_empty.shadow_pop_cd = 999.0;
    e_bl_empty.arena.flowers.clear();
    e_bl_empty.arena.flowers.push(FlowerLight::new_lit(503, -640.0, 562.0, 6.2, 90.0));
    e_bl_empty.ag.state = AgState::Dead;
    e_bl_empty.ag.hp = 0.0;
    e_bl_empty.ag.x = -632.0;
    e_bl_empty.ag.z = 562.0;
    e_bl_empty.chest_pos = Some((-632.0, 562.0));
    e_bl_empty.player.x = -634.0;
    e_bl_empty.player.z = 562.0;
    e_bl_empty.player.hands = HandItem::Lantern;
    e_bl_empty.player.has_lantern_carried = true;
    e_bl_empty.player.ground_lantern = None;
    e_bl_empty.player.lantern_fuel = 0.0;
    e_bl_empty.player.bulb_cnt = 0;
    e_bl_empty.player.set_torches(1, 60.0);
    e_bl_empty.player.glow_rem = 0.0;
    e_bl_empty.player.update_lighting(&e_bl_empty.arena, None);
    assert!(e_bl_empty.player.in_light);
    assert!(!e_bl_empty.player.can_see_point(&e_bl_empty.arena, None, -632.0, 562.0));
    let mut bot_empty = ScriptedBaseline::new();
    let mut obs_empty = e_bl_empty.observe();
    for _ in 0..40 {
        let (act, _) = bot_empty.act(&obs_empty);
        obs_empty = e_bl_empty.step(act).obs;
        if e_bl_empty.done {
            break;
        }
    }
    assert_eq!(e_bl_empty.outcome, Outcome::ChestOpened, "Baseline must switch from empty lantern to carried torch at dark chest!");

    // F-023: Guardian beyond 48u must produce identical obs & action_mask regardless of lighting (fresh glow OR stationary flower),
    // and AttackAg must be rejected by both mask and execution!
    for &use_glow in &[true, false] {
        let mut ag_dark = ArenaEnv::new(cfg.clone(), 305);
        ag_dark.arena.flowers.clear();
        ag_dark.player.x = -650.0;
        ag_dark.player.z = 562.0;
        ag_dark.player.hands = HandItem::Hambat;
        ag_dark.player.lantern_fuel = 0.0;
        ag_dark.player.glow_rem = if use_glow { 58.0 } else { 0.0 };
        ag_dark.ag.x = -601.0; // 49.0u East (> AG_OBS_RANGE = 48.0)
        ag_dark.ag.z = 562.0;
        ag_dark.player.update_lighting(&ag_dark.arena, None);

        let mut ag_lit = ag_dark.clone();
        ag_lit.arena.flowers.push(FlowerLight::new_lit(505, -601.0, 562.0, 8.0, 90.0)); // lights distant AG
        ag_lit.player.update_lighting(&ag_lit.arena, None);

        assert_eq!(ag_dark.observe()[36], 0.0, "AG at 49u must not appear in obs!");
        assert_eq!(ag_lit.observe()[36], 0.0);
        assert!(!ag_dark.action_mask().verb_ok[1], "AttackAg must be masked at 49u (glow={use_glow})!");
        assert!(!ag_lit.action_mask().verb_ok[1], "Lit AG at 49u must not leak via AttackAg mask (glow={use_glow})!");
        let ok_before = ag_lit.total_verbs_ok;
        ag_lit.step(PolicyAction::new(0, VerbAction::AttackAg));
        assert_eq!(ag_lit.total_verbs_ok, ok_before, "Out-of-range AttackAg at 49u must be rejected by execution!");
    }

    // F-024: Pending shadow/spider pursuits AND chained attacks revalidate 30u radius and illumination!
    // (a) Pending pursuit cancels when target exits 30u radius OR goes dark.
    for &exit_by_range in &[true, false] {
        let mut e_p = ArenaEnv::new(cfg.clone(), 306);
        e_p.shadow_pop_cd = 999.0;
        e_p.arena.flowers.clear();
        e_p.ag.state = AgState::StunLoop;
        e_p.ag.stun_target_ticks = 99_999;
        e_p.ag.x = -650.0;
        e_p.ag.z = 580.0;
        e_p.player.x = -645.0;
        e_p.player.z = 562.0;
        e_p.player.hands = HandItem::Lantern;
        e_p.player.lantern_fuel = LANTERN_FULL_SECS;
        e_p.player.update_lighting(&e_p.arena, None);
        let mut sp = Spider::spawn_with_period(850, -635.0, 562.0, SpiderTarget::None, 5.0); // 10u away, visible
        sp.drop_rem = 0.0;
        e_p.spiders.push(sp);
        e_p.step(PolicyAction::new(0, VerbAction::AttackNearestSpider));
        assert_eq!(e_p.pending_spider_target, Some(850), "Should begin pending pursuit on visible spider");
        if exit_by_range {
            e_p.spiders[0].x = e_p.player.x + 31.0;
            e_p.player.glow_rem = 58.0; // even with fresh glow, >30u must cancel!
        } else {
            e_p.player.hands = HandItem::Hambat;
            e_p.player.lantern_fuel = 0.0;
            e_p.player.glow_rem = 0.0;
        }
        e_p.player.update_lighting(&e_p.arena, None);
        let x0 = e_p.player.x;
        e_p.step_single_tick();
        assert_eq!(e_p.pending_spider_target, None, "Pending spider pursuit must clear on visibility/range loss (range={exit_by_range})!");
        assert_eq!(e_p.player.x, x0, "Wilson must NOT move toward hidden/out-of-range spider!");
    }
    // (b) Chained attack (Frame 14 callback) does NOT re-start swing or pursuit if stored target left 30u or went dark!
    let mut e_ch = ArenaEnv::new(cfg.clone(), 307);
    e_ch.shadow_pop_cd = 999.0;
    e_ch.arena.flowers.clear();
    e_ch.ag.state = AgState::StunLoop;
    e_ch.ag.stun_target_ticks = 99_999;
    e_ch.ag.x = -650.0;
    e_ch.ag.z = 580.0;
    e_ch.player.x = -645.0;
    e_ch.player.z = 562.0;
    e_ch.player.glow_rem = 58.0;
    e_ch.player.update_lighting(&e_ch.arena, None);
    let mut sh = Shadow::spawn(851, ShadowKind::CrawlingHorror, -643.5, 562.0);
    sh.hp = 300.0;
    e_ch.shadows.push(sh);
    e_ch.player.swing_active = true;
    e_ch.player.swing_hit_done = true;
    e_ch.player.swing_timer = WILSON_CHAIN_FRAME_SECS - DT * 0.5;
    e_ch.player.swing_target = Some(SwingTarget::Shadow(851));
    e_ch.player.chain_armed = true;
    e_ch.player.next_swing_target = Some(SwingTarget::Shadow(851));
    // Teleport shadow outside 30u before Frame 14 fires!
    e_ch.shadows[0].x = e_ch.player.x + 31.0;
    e_ch.step_single_tick();
    assert!(!e_ch.player.swing_active, "Chained attack must NOT start swing on >30u shadow!");
    assert_eq!(e_ch.pending_shadow_target, None, "Chained attack must NOT initiate pursuit on >30u shadow!");

    // F-026: Deferred kill-only victory — burn kill (step 5) + same-tick lethal spider impact (step 7.5) -> WilsonDied!
    // Also verify melee kill (step 2) + same-tick lethal spider impact (step 7.5) -> WilsonDied!
    for &melee_kill in &[false, true] {
        let mut e_ord = ArenaEnv::new(cfg.clone(), 308);
        e_ord.config.require_chest_open = false;
        e_ord.shadow_pop_cd = 999.0;
        e_ord.player.hp = 1.0;
        e_ord.player.head_durability = 0.0;
        e_ord.player.spare_hats = 0;
        e_ord.player.x = -634.0;
        e_ord.player.z = 559.5;
        e_ord.player.hands = HandItem::Hambat;
        e_ord.player.glow_rem = 55.0;
        e_ord.player.update_lighting(&e_ord.arena, None);
        e_ord.ag.x = -634.0;
        e_ord.ag.z = 562.0;
        e_ord.ag.state = AgState::StunLoop;
        e_ord.ag.stun_target_ticks = 999;
        if melee_kill {
            e_ord.ag.hp = 10.0;
            e_ord.player.swing_active = true;
            e_ord.player.swing_hit_done = false;
            e_ord.player.swing_target = Some(SwingTarget::Ag);
            e_ord.player.swing_timer = WILSON_HIT_FRAME_SECS - DT * 0.5;
        } else {
            e_ord.ag.hp = 0.1;
            e_ord.ag.burn_rem = 5.0;
            e_ord.ag.burn_delay = 0.0;
        }
        let mut sp_kill = Spider::spawn_with_period(860, -634.0, 558.0, SpiderTarget::Wilson, 5.0);
        sp_kill.drop_rem = 0.0;
        sp_kill.attacking = true;
        sp_kill.is_leap = false;
        sp_kill.atk_target = SpiderTarget::Wilson;
        sp_kill.atk_ticks = SPIDER_DROPPER_MELEE_IMPACT_TICK - 1;
        e_ord.spiders.push(sp_kill);
        let r_ord = e_ord.step(PolicyAction::HOLD);
        assert_eq!(e_ord.ag.state, AgState::Dead, "AG must die on this tick (melee={melee_kill})");
        assert!(
            r_ord.done && r_ord.outcome == Outcome::WilsonDied && r_ord.reward < 0.0,
            "Same-tick later spider death MUST beat earlier AG kill (melee={melee_kill}), got {:?}",
            r_ord
        );
    }
}

#[test]
fn ffi_vec_env_determinism_safety_and_schema_lock() {
    use dst_ag_sim::ffi::*;

    assert_eq!(dst_sim_abi_version(), FFI_ABI_VERSION);
    assert_eq!(dst_sim_obs_dim(), OBS_DIM as u32);
    assert_eq!(dst_sim_critic_extra_dim(), CRITIC_EXTRA_DIM as u32);
    assert_eq!(dst_sim_move_actions(), MOVE_ACTIONS as u32);
    assert_eq!(dst_sim_verb_actions(), VERB_ACTIONS as u32);
    assert_eq!(dst_sim_obs_schema_hash(), PINNED_OBS_SCHEMA_HASH);
    assert_eq!(dst_sim_engine_fingerprint(), PINNED_ENGINE_FINGERPRINT);

    // Invalid create / null safety checks.
    unsafe {
        assert!(dst_vec_env_create(0, 1, std::ptr::null()).is_null());
        let mut bad_cfg = CSimConfig::default();
        bad_cfg.dense_reward_scale = -0.5;
        assert!(dst_vec_env_create(4, 1, &bad_cfg).is_null());
        assert_eq!(
            dst_vec_env_reset(
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut()
            ),
            -1
        );
        dst_vec_env_destroy(std::ptr::null_mut());
        dst_baseline_destroy(std::ptr::null_mut());
        dst_replay_destroy(std::ptr::null_mut());
    }

    // Parallel (4 threads) vs sequential (1 thread) bit-identical determinism across 150 steps + auto-resets!
    let n = 16usize;
    let mut cfg = CSimConfig::default();
    cfg.randomize = 1;
    cfg.auto_reset = 1;
    cfg.max_ticks = 90; // Force multiple deterministic auto-resets inside 150 steps
    cfg.dense_reward_scale = 0.5;

    let seeds: Vec<u64> = (0..n).map(|i| 10_000 + i as u64).collect();
    let mut obs1 = vec![0.0f32; n * OBS_DIM];
    let mut obs4 = vec![0.0f32; n * OBS_DIM];
    let mut c1 = vec![0.0f32; n * CRITIC_EXTRA_DIM];
    let mut c4 = vec![0.0f32; n * CRITIC_EXTRA_DIM];
    let mut mm1 = vec![0u8; n * MOVE_ACTIONS];
    let mut mm4 = vec![0u8; n * MOVE_ACTIONS];
    let mut vm1 = vec![0u8; n * VERB_ACTIONS];
    let mut vm4 = vec![0u8; n * VERB_ACTIONS];
    let mut r1 = vec![0.0f32; n];
    let mut r4 = vec![0.0f32; n];
    let mut d1 = vec![0u8; n];
    let mut d4 = vec![0u8; n];
    let mut o1 = vec![0u8; n];
    let mut o4 = vec![0u8; n];
    let mut st1 = vec![CEpisodeStats::default(); n];
    let mut st4 = vec![CEpisodeStats::default(); n];

    unsafe {
        let ve1 = dst_vec_env_create(n as u32, 1, &cfg);
        let ve4 = dst_vec_env_create(n as u32, 4, &cfg);
        assert!(!ve1.is_null() && !ve4.is_null());

        assert_eq!(
            dst_vec_env_reset(
                ve1,
                seeds.as_ptr(),
                obs1.as_mut_ptr(),
                c1.as_mut_ptr(),
                mm1.as_mut_ptr(),
                vm1.as_mut_ptr()
            ),
            0
        );
        assert_eq!(
            dst_vec_env_reset(
                ve4,
                seeds.as_ptr(),
                obs4.as_mut_ptr(),
                c4.as_mut_ptr(),
                mm4.as_mut_ptr(),
                vm4.as_mut_ptr()
            ),
            0
        );
        assert_eq!(obs1, obs4);
        assert_eq!(c1, c4);
        assert_eq!(mm1, mm4);
        assert_eq!(vm1, vm4);

        let mut rng = Rng::seed(2026);
        let mut finished_total = 0usize;
        for _ in 0..150 {
            let moves: Vec<u8> = (0..n).map(|_| rng.range_u32(MOVE_ACTIONS as u32) as u8).collect();
            let verbs: Vec<u8> = (0..n).map(|_| rng.range_u32(VERB_ACTIONS as u32) as u8).collect();
            assert_eq!(
                dst_vec_env_step(
                    ve1,
                    moves.as_ptr(),
                    verbs.as_ptr(),
                    obs1.as_mut_ptr(),
                    c1.as_mut_ptr(),
                    r1.as_mut_ptr(),
                    d1.as_mut_ptr(),
                    o1.as_mut_ptr(),
                    mm1.as_mut_ptr(),
                    vm1.as_mut_ptr(),
                    st1.as_mut_ptr()
                ),
                0
            );
            assert_eq!(
                dst_vec_env_step(
                    ve4,
                    moves.as_ptr(),
                    verbs.as_ptr(),
                    obs4.as_mut_ptr(),
                    c4.as_mut_ptr(),
                    r4.as_mut_ptr(),
                    d4.as_mut_ptr(),
                    o4.as_mut_ptr(),
                    mm4.as_mut_ptr(),
                    vm4.as_mut_ptr(),
                    st4.as_mut_ptr()
                ),
                0
            );
            assert_eq!(obs1, obs4, "1-thread vs 4-thread obs diverged!");
            assert_eq!(c1, c4, "1-thread vs 4-thread critic_extra diverged!");
            assert_eq!(r1, r4, "1-thread vs 4-thread reward diverged!");
            assert_eq!(d1, d4, "1-thread vs 4-thread done diverged!");
            assert_eq!(o1, o4, "1-thread vs 4-thread outcome diverged!");
            assert_eq!(mm1, mm4);
            assert_eq!(vm1, vm4);
            for i in 0..n {
                assert_eq!(st1[i].finished, st4[i].finished);
                if st1[i].finished != 0 {
                    finished_total += 1;
                    assert_eq!(st1[i].outcome, st4[i].outcome);
                    assert_eq!(st1[i].seed, st4[i].seed);
                    assert_eq!(st1[i].takeovers, 0);
                    assert_eq!(st1[i].episode_return.to_bits(), st4[i].episode_return.to_bits());
                }
            }
        }
        assert!(finished_total >= n * 3, "Expected multiple auto-resets, got {finished_total}");

        // Baseline FFI handle smoke test.
        let bot = dst_baseline_create();
        assert!(!bot.is_null());
        let mut mv = 0u8;
        let mut vb = 0u8;
        assert_eq!(dst_baseline_act(bot, obs1.as_ptr(), &mut mv, &mut vb), 0);
        assert!((mv as usize) < MOVE_ACTIONS && (vb as usize) < VERB_ACTIONS);
        assert_eq!(dst_baseline_reset(bot), 0);
        dst_baseline_destroy(bot);

        // Replay FFI handle smoke test.
        let lbl = b"ffi_smoke";
        let rep = dst_replay_create(ve1, 0, lbl.as_ptr(), lbl.len());
        assert!(!rep.is_null());
        assert_eq!(dst_replay_capture(rep, ve1, 0, mv, vb, std::ptr::null(), 0), 0);
        dst_replay_destroy(rep);

        dst_vec_env_destroy(ve1);
        dst_vec_env_destroy(ve4);
    }
}

#[test]
fn pending_ag_pursuit_and_build768736_attack_range() {
    let mut cfg = SimConfig::default();
    cfg.latency = LatencyConfig::zero();
    cfg.spawn_spiders = false;
    let mut env = ArenaEnv::new(cfg, 42);
    env.arena.pillars.clear();
    env.player.hands = HandItem::Hambat;
    env.player.glow_rem = 55.0;
    env.player.x = -634.0;
    env.player.z = 554.0; // 8.0u South of AG (-634, 562)
    env.player.update_lighting(&env.arena, None);
    env.ag.x = -634.0;
    env.ag.z = 562.0;
    env.ag.state = AgState::StunLoop;
    env.ag.stun_target_ticks = 600;

    // 1. Out-of-range AttackAg begins pending pursuit & state_hash reflects it.
    let h0 = env.state_hash();
    let mut h_probe = env.clone();
    h_probe.pending_ag_target = true;
    assert_ne!(h0, h_probe.state_hash(), "state_hash must cover pending_ag_target");

    env.latency.push(env.tick, PolicyAction::new(0, VerbAction::AttackAg), &mut env.rng);
    env.step_single_tick();
    assert!(env.pending_ag_target, "AttackAg at 8.0u must initiate pending AG pursuit!");
    assert!(env.player.z > 554.0, "Wilson must walk toward AG while pending_ag_target is active!");

    // 2. STOP cancels pending AG pursuit cleanly.
    env.latency.push(env.tick, PolicyAction::HOLD, &mut env.rng);
    env.step_single_tick();
    assert!(!env.pending_ag_target, "STOP must cancel pending_ag_target!");

    // 3. Re-issue AttackAg -> approaches to exact 4.20u (2.0 + 2.2) and lands a Ham Bat hit!
    let ag_hp0 = env.ag.hp;
    env.latency.push(env.tick, PolicyAction::new(0, VerbAction::AttackAg), &mut env.rng);
    for _ in 0..45 {
        env.step_single_tick();
    }
    assert!(env.ag.hp < ag_hp0, "Pending AG pursuit must auto-walk into 4.20u range and hit AG!");
    assert!(!env.pending_ag_target);

    // 4. Darkness cancels pending AG pursuit without walking blind.
    env.arena.flowers.clear();
    env.player.x = -634.0;
    env.player.z = 552.0;
    env.player.glow_rem = 55.0;
    env.player.update_lighting(&env.arena, None);
    env.latency.push(env.tick, PolicyAction::new(0, VerbAction::AttackAg), &mut env.rng);
    env.step_single_tick();
    assert!(env.pending_ag_target);
    env.player.glow_rem = 0.0;
    env.player.update_lighting(&env.arena, None);
    env.step_single_tick();
    assert!(!env.pending_ag_target, "Loss of visibility must cancel pending_ag_target!");
}

#[test]
fn stationary_reach_boundaries_and_pursuit_cancellation_regressions() {
    let make_clean_env = || {
        let mut cfg = SimConfig::default();
        cfg.latency = LatencyConfig::zero();
        cfg.spawn_spiders = false;
        let mut env = ArenaEnv::new(cfg, 77);
        env.arena.pillars.clear();
        env.player.hands = HandItem::Hambat;
        env.player.glow_rem = 55.0;
        env.ag.x = -634.0;
        env.ag.z = 562.0;
        env.ag.state = AgState::StunLoop;
        env.ag.stun_target_ticks = 600;
        env
    };

    // F-009a: Stationary AG boundary at 4.20u (distinguishes 4.20u from old 3.85u!).
    {
        // Inside 4.20u (4.15u > old 3.85u): MUST start swing immediately on tick 1 without walking.
        let mut env = make_clean_env();
        env.player.x = -634.0;
        env.player.z = 562.0 - 4.15;
        env.player.update_lighting(&env.arena, None);
        let hp0 = env.ag.hp;
        env.latency.push(env.tick, PolicyAction::new(0, VerbAction::AttackAg), &mut env.rng);
        env.step_single_tick();
        assert!(env.player.swing_active, "At d=4.15u (<=4.20u), AttackAg must start swing immediately");
        assert!(!env.pending_ag_target, "At d=4.15u, must not enter pending pursuit");
        assert!((env.player.z - (562.0 - 4.15)).abs() < 1e-4, "Must stay stationary during immediate swing");
        for _ in 0..8 {
            env.step_single_tick();
        }
        assert!(env.ag.hp < hp0, "Stationary swing at d=4.15u must land impact at Frame 8");
    }
    {
        // Outside 4.20u (4.25u): MUST enter pending pursuit rather than swinging on tick 1.
        let mut env = make_clean_env();
        env.player.x = -634.0;
        env.player.z = 562.0 - 4.25;
        env.player.update_lighting(&env.arena, None);
        env.latency.push(env.tick, PolicyAction::new(0, VerbAction::AttackAg), &mut env.rng);
        env.step_single_tick();
        assert!(!env.player.swing_active, "At d=4.25u (>4.20u), AttackAg must not start swing immediately");
        assert!(env.pending_ag_target, "At d=4.25u, AttackAg must activate pending pursuit");
    }
    {
        // Impact reach boundary at Frame 8: moving AG out to 4.25u misses; 4.18u hits.
        for (impact_d, expect_hit) in [(4.25f32, false), (4.18f32, true)] {
            let mut env = make_clean_env();
            env.player.x = -634.0;
            env.player.z = 562.0 - 4.10;
            env.player.update_lighting(&env.arena, None);
            let hp0 = env.ag.hp;
            env.latency.push(env.tick, PolicyAction::new(0, VerbAction::AttackAg), &mut env.rng);
            env.step_single_tick();
            assert!(env.player.swing_active);
            env.ag.z = env.player.z + impact_d;
            for _ in 0..9 {
                env.step_single_tick();
            }
            assert_eq!(
                env.ag.hp < hp0,
                expect_hit,
                "AG impact at d={impact_d}u expected hit={expect_hit}"
            );
        }
    }

    // F-009b: Stationary Spider boundary at 3.50u (2.0 + 1.5).
    {
        let mut env = make_clean_env();
        env.ag.state = AgState::Dead;
        env.player.x = -634.0;
        env.player.z = 550.0;
        env.player.update_lighting(&env.arena, None);
        let sid = env.arena.alloc_id();
        let mut sp = Spider::spawn(sid, -634.0, 550.0 + 3.45, SpiderTarget::None, &mut env.rng);
        sp.drop_rem = 0.0;
        env.spiders.push(sp);
        env.latency.push(env.tick, PolicyAction::new(0, VerbAction::AttackNearestSpider), &mut env.rng);
        env.step_single_tick();
        assert!(env.player.swing_active, "Spider at d=3.45u (<=3.50u) must swing immediately");
        assert!(env.pending_spider_target.is_none());

        let mut env2 = make_clean_env();
        env2.ag.state = AgState::Dead;
        env2.player.x = -634.0;
        env2.player.z = 550.0;
        env2.player.update_lighting(&env2.arena, None);
        let sid2 = env2.arena.alloc_id();
        let mut sp2 = Spider::spawn(sid2, -634.0, 550.0 + 3.55, SpiderTarget::None, &mut env2.rng);
        sp2.drop_rem = 0.0;
        env2.spiders.push(sp2);
        env2.latency.push(env2.tick, PolicyAction::new(0, VerbAction::AttackNearestSpider), &mut env2.rng);
        env2.step_single_tick();
        assert!(!env2.player.swing_active, "Spider at d=3.55u (>3.50u) must pursue instead of swinging");
        assert_eq!(env2.pending_spider_target, Some(sid2));
    }

    // F-003: Retreat command during flinch MUST cancel pending AG pursuit and walk away on recovery.
    {
        let mut env = make_clean_env();
        env.player.x = -634.0;
        env.player.z = 554.0; // 8.0u South of AG (-634, 562)
        env.player.update_lighting(&env.arena, None);
        env.latency.push(env.tick, PolicyAction::new(0, VerbAction::AttackAg), &mut env.rng);
        env.step_single_tick();
        assert!(env.pending_ag_target);

        // Hit Wilson -> flinch!
        env.player.apply_damage(10.0);
        assert!(env.player.flinch_rem > 0.0);

        // Issue South retreat (dir 13 => (0, -1)) while still flinching.
        let z_at_hit = env.player.z;
        env.latency.push(env.tick, PolicyAction::new(13, VerbAction::None), &mut env.rng);
        env.step_single_tick();
        assert!(!env.pending_ag_target, "Retreat during flinch must clear pending_ag_target immediately");

        // Advance until flinch ends + 2 recovery ticks (no further commands).
        for _ in 0..10 {
            env.step_single_tick();
        }
        assert!(!env.pending_ag_target, "Pending pursuit must stay cleared after flinch");
        assert!(
            env.player.z < z_at_hit - 0.1,
            "Wilson must retreat South on recovery (z={} vs hit z={})",
            env.player.z,
            z_at_hit
        );
    }

    // F-004: STOP before Frame 14 cancels queued AttackAg chain without aborting the committed Frame-8 hit.
    {
        let mut env = make_clean_env();
        env.player.x = -634.0;
        env.player.z = 562.0 - 4.0; // In melee range of AG
        env.player.update_lighting(&env.arena, None);
        let hp0 = env.ag.hp;

        // Tick 1: begin swing on AG.
        env.latency.push(env.tick, PolicyAction::new(0, VerbAction::AttackAg), &mut env.rng);
        env.step_single_tick();
        assert!(env.player.swing_active);

        // Tick 2: AG jumps out of range (to +10u), policy queues follow-up AttackAg (`chain_armed=true`).
        env.ag.z = env.player.z + 10.0;
        env.latency.push(env.tick, PolicyAction::new(0, VerbAction::AttackAg), &mut env.rng);
        env.step_single_tick();
        assert!(env.player.chain_armed);

        // Tick 3: STOP arrives before Frame 14 -> must clear queued chain!
        // Also move AG back within 4.0u just for Frame-8 committed swing check, then back to 10u before Frame 14.
        env.ag.z = env.player.z + 4.0;
        env.latency.push(env.tick, PolicyAction::HOLD, &mut env.rng);
        env.step_single_tick();
        assert!(!env.player.chain_armed, "STOP must cancel queued follow-up chain");
        assert!(env.player.swing_active, "STOP must not cancel the already-committed swing");

        // Advance to Frame 9 (committed swing lands), then move AG far away and advance past Frame 14.
        for _ in 0..7 {
            env.step_single_tick();
        }
        assert!(env.ag.hp < hp0, "Committed Frame-8 swing must still land after STOP");
        env.ag.z = env.player.z + 10.0;
        for _ in 0..10 {
            env.step_single_tick();
        }
        assert!(!env.player.swing_active);
        assert!(!env.pending_ag_target, "Frame-14 callback must not restart pursuit after STOP");
    }

    // F-019: Zero-direction verb `(0, EquipHambat)` after moving East `(1, None)` must STOP movement.
    {
        let mut env = make_clean_env();
        env.player.hands = HandItem::Lantern;
        env.player.x = -634.0;
        env.player.z = 546.0;
        env.player.update_lighting(&env.arena, None);

        env.latency.push(env.tick, PolicyAction::new(1, VerbAction::None), &mut env.rng);
        env.step_single_tick();
        assert!(env.player.x > -634.0, "Wilson should move East on (1, None)");
        let x_after_move = env.player.x;

        env.latency.push(env.tick, PolicyAction::new(0, VerbAction::EquipHambat), &mut env.rng);
        for _ in 0..5 {
            env.step_single_tick();
        }
        assert_eq!(env.player.hands, HandItem::Hambat);
        assert!(!env.player.moving, "Zero-direction verb must clear moving state");
        assert!(
            (env.player.x - x_after_move).abs() < 1e-4,
            "Wilson must not continue moving East after (0, EquipHambat) (x={} vs {})",
            env.player.x,
            x_after_move
        );
    }
}

#[test]
fn ag_build768736_brain_gore_leap_and_cavein_passthrough_regressions() {
    let mut cfg = SimConfig::default();
    cfg.latency = LatencyConfig::zero();
    cfg.spawn_spiders = true;

    // 1. `shouldramattack`: no 6.8u minimum distance; charges immediately at 5.0u when rammed_cd == 0,
    //    and obeys 3.0s `rammed` cooldown by falling through to stutter-step walk after a charge.
    {
        let mut env = ArenaEnv::new(cfg.clone(), 501);
        env.shadow_pop_cd = 999.0;
        env.arena.pillars.clear();
        env.ag.x = -634.0;
        env.ag.z = 562.0;
        env.ag.state = AgState::Walk;
        env.ag.rammed_cd = 0.0;
        env.ag.has_rammed = false;
        env.player.x = -634.0;
        env.player.z = 557.0; // 5.0u South (< old fake 6.8u threshold)
        env.step_single_tick();
        assert_eq!(env.ag.state, AgState::PawLoop, "AG must start PawLoop at 5.0u when rammed_cd == 0");

        // With rammed_cd > 0, AG stays in stutter-step Walk (frames 0..6 stopped, frames 7..19 moving).
        let mut env_w = ArenaEnv::new(cfg.clone(), 502);
        env_w.shadow_pop_cd = 999.0;
        env_w.arena.pillars.clear();
        env_w.ag.x = -634.0;
        env_w.ag.z = 562.0;
        env_w.ag.state = AgState::Walk;
        env_w.ag.rammed_cd = 3.0;
        env_w.ag.walk_cycle_ticks = 0;
        env_w.player.x = -634.0;
        env_w.player.z = 552.0; // 10u South
        let z0 = env_w.ag.z;
        for _ in 0..7 {
            env_w.step_single_tick();
        }
        assert_eq!(env_w.ag.state, AgState::Walk);
        assert!((env_w.ag.z - z0).abs() < 1e-4, "Stutter-step walk must pause on frames 0..7");
        for _ in 0..13 {
            env_w.step_single_tick();
        }
        assert!(env_w.ag.z < z0 - 1.5, "Stutter-step walk must advance during frames 7..20");
    }

    // 2. `closetopillar` (<= 4.0u to permanent pillar) blocks PawLoop, and `hasrammed` <= 5.8u forces Bite.
    {
        let mut env = ArenaEnv::new(cfg.clone(), 503);
        env.shadow_pop_cd = 999.0;
        let sw = env.arena.pillars[0].clone();
        env.ag.x = sw.x + 3.8; // <= 4.0u from permanent pillar
        env.ag.z = sw.z;
        env.ag.state = AgState::Walk;
        env.ag.rammed_cd = 0.0;
        env.player.x = sw.x + 14.0;
        env.player.z = sw.z;
        env.step_single_tick();
        assert_eq!(env.ag.state, AgState::Walk, "closetopillar (<= 4.0u) must prevent starting PawLoop");

        let mut env_hr = ArenaEnv::new(cfg.clone(), 504);
        env_hr.shadow_pop_cd = 999.0;
        env_hr.arena.pillars.clear();
        env_hr.ag.x = -634.0;
        env_hr.ag.z = 562.0;
        env_hr.ag.state = AgState::Walk;
        env_hr.ag.rammed_cd = 0.0;
        env_hr.ag.has_rammed = true;
        env_hr.ag.atk_cd = 0.0;
        env_hr.player.x = -634.0;
        env_hr.player.z = 558.2; // 3.8u <= 4.1u melee and <= 5.8u hasrammed
        env_hr.step_single_tick();
        assert_eq!(env_hr.ag.state, AgState::Bite, "hasrammed near target must trigger Bite instead of PawLoop");
        assert!(!env_hr.ag.has_rammed, "hasrammed flag must be cleared after close-bite override");
    }

    // 3. `ChaseAndRam` overshoot (> 60 deg past target at >= 10u) and 25u max charge dist both enter Gore (18t).
    {
        let mut env = ArenaEnv::new(cfg.clone(), 505);
        env.shadow_pop_cd = 999.0;
        env.arena.pillars.clear();
        env.ag.x = -634.0;
        env.ag.z = 562.0;
        env.ag.state = AgState::Charge;
        env.ag.charge_dx = 1.0;
        env.ag.charge_dz = 0.0;
        env.ag.charge_ticks = 0;
        env.player.x = -645.0; // 11u behind AG (> 60 deg, >= 10u)
        env.player.z = 562.0;
        env.step_single_tick();
        assert_eq!(env.ag.state, AgState::Gore, "Overshooting >60 deg at >=10u must stop charge into Gore");
        assert!(env.ag.rammed_cd > 2.5, "Entering Charge must start 3.0s rammed cooldown");
        for _ in 0..(AG_GORE_DUR_TICKS - 1) {
            env.step_single_tick();
            assert_eq!(env.ag.state, AgState::Gore);
        }
        env.step_single_tick();
        assert_eq!(env.ag.state, AgState::Walk);
    }

    // 4. Phase 2 `shouldjumpattack`: 0..15u, blocked by permanent pillar within 90 deg, cooldown only blocks < 4.1u,
    //    and mid-air JumpAtkLoop smoothly interpolates position toward leap_tx/leap_tz.
    {
        let mut env = ArenaEnv::new(cfg.clone(), 506);
        env.shadow_pop_cd = 999.0;
        env.ag.take_damage(4500.0);
        assert!(env.ag.phase2);
        let sw = env.arena.pillars[0].clone(); // (-646.07, 550.06)
        env.ag.x = sw.x + 6.0;
        env.ag.z = sw.z;
        env.ag.state = AgState::Walk;
        env.ag.rammed_cd = 0.0;
        env.ag.leap_cd = 0.0;
        env.player.x = sw.x - 4.0; // 10u West, permanent pillar directly between AG & Wilson!
        env.player.z = sw.z;
        env.step_single_tick();
        assert_eq!(
            env.ag.state,
            AgState::PawLoop,
            "Permanent pillar between AG and Wilson must block JumpAttack and fall through to PawLoop!"
        );

        // Cooldown rule: with leap_cd > 0 and no pillar between, <4.1u blocks leap while 8.0u allows leap.
        let mut env_cd = ArenaEnv::new(cfg.clone(), 507);
        env_cd.shadow_pop_cd = 999.0;
        env_cd.arena.pillars.clear();
        env_cd.ag.take_damage(4500.0);
        env_cd.ag.x = -634.0;
        env_cd.ag.z = 562.0;
        env_cd.ag.state = AgState::Walk;
        env_cd.ag.leap_cd = 5.0;
        env_cd.ag.rammed_cd = 5.0;
        env_cd.ag.atk_cd = 5.0;
        env_cd.player.x = -634.0;
        env_cd.player.z = 558.5; // 3.5u < 4.1u -> blocked while leap_cd > 0
        env_cd.step_single_tick();
        assert_eq!(env_cd.ag.state, AgState::Walk, "leap_cd > 0 must block leap inside 4.1u melee range");
        env_cd.player.z = 554.0; // 8.0u >= 4.1u and < 15.0u -> allowed even while leap_cd > 0!
        env_cd.step_single_tick();
        assert_eq!(env_cd.ag.state, AgState::JumpAtkPre, "Phase 2 must allow leap at >= 4.1u even during leap_cd");
        assert!(env_cd.ag.has_rammed, "JumpAtkPre must set has_rammed = true");

        // Mid-air interpolation during JumpAtkLoop + F-003 airborne passthrough + F-006 leap_cd preserved on landing
        for _ in 0..AG_LEAP_LAUNCH_TICKS {
            env_cd.step_single_tick();
        }
        assert_eq!(env_cd.ag.state, AgState::JumpAtkLoop);
        let z_launch = env_cd.ag.z;
        // F-003: Place Wilson along the flight path and walk across it while AG is airborne -> must NOT block!
        env_cd.player.x = -634.0;
        env_cd.player.z = z_launch - 4.0;
        for _ in 0..8 {
            env_cd.latency.push(env_cd.tick, PolicyAction::new(1, VerbAction::None), &mut env_cd.rng); // move East
            env_cd.step_single_tick();
        }
        assert!(
            env_cd.ag.z < z_launch - 2.0 && env_cd.ag.z > env_cd.ag.leap_tz + 1.0,
            "JumpAtkLoop must interpolate smoothly mid-air (z={} between {} and {})",
            env_cd.ag.z,
            z_launch,
            env_cd.ag.leap_tz
        );
        let expected_east_x = -634.0 + 8.0 * WILSON_MOVE_SPEED * DT;
        assert!(
            (env_cd.player.x - expected_east_x).abs() < 0.05,
            "Airborne JumpAtkLoop must not block Wilson movement (x={} vs expected {})",
            env_cd.player.x,
            expected_east_x
        );
        // Complete flight (remaining 8 ticks -> lands on tick 16); F-006: leap_cd must NOT reset to full 10s!
        for _ in 0..8 {
            env_cd.step_single_tick();
        }
        let exp_leap_cd = AG_LEAP_COOLDOWN_SECS - (AG_LEAP_AIR_TICKS as f32) * DT;
        assert!(
            (env_cd.ag.leap_cd - exp_leap_cd).abs() < 0.05,
            "Leap landing must not restart leap_cd (got {}, expected ~{})",
            env_cd.ag.leap_cd,
            exp_leap_cd
        );
    }

    // 4b. F-001 & F-005: Running Gore schedules damage on Frame 1, respects invalidated/escaped target,
    //     starts atk_cd ONCE on entry (NOT reset on Gore exit), and stopped Gore does not reset atk_cd.
    {
        // Escape before Frame-1 strike -> 0 damage
        let mut e_esc = ArenaEnv::new(cfg.clone(), 510);
        e_esc.shadow_pop_cd = 999.0;
        e_esc.arena.pillars.clear();
        e_esc.ag.x = -640.0;
        e_esc.ag.z = 562.0;
        e_esc.ag.state = AgState::Charge;
        e_esc.ag.atk_cd = 0.0;
        e_esc.ag.charge_dx = 1.0;
        e_esc.ag.charge_dz = 0.0;
        e_esc.ag.charge_ticks = 6;
        e_esc.player.x = -640.0 + AG_CHARGE_SPEED * DT + 3.5;
        e_esc.player.z = 562.0;
        e_esc.step_single_tick();
        assert_eq!(e_esc.ag.state, AgState::Gore);
        assert_eq!(e_esc.player.hp, 150.0, "Running Gore must be pending on transition tick");
        e_esc.player.x = -625.0; // move outside AG_MELEE_HIT_RADIUS (5.1u) before Frame-1 strike
        e_esc.step_single_tick();
        assert_eq!(e_esc.player.hp, 150.0, "Escaped target must take 0 dmg on Gore Frame 1");
        assert_eq!(e_esc.ag.hits_dealt, 0);

        // Stationary target takes hit on Frame 1; after 18t Gore, atk_cd has ~1.40s left (NOT 2.0s!).
        let mut e_cd = ArenaEnv::new(cfg.clone(), 511);
        e_cd.shadow_pop_cd = 999.0;
        e_cd.arena.pillars.clear();
        e_cd.ag.x = -640.0;
        e_cd.ag.z = 562.0;
        e_cd.ag.state = AgState::Charge;
        e_cd.ag.atk_cd = 0.0;
        e_cd.ag.charge_dx = 1.0;
        e_cd.ag.charge_dz = 0.0;
        e_cd.ag.charge_ticks = 6;
        e_cd.ag.rammed_cd = 5.0;
        e_cd.player.x = -640.0 + AG_CHARGE_SPEED * DT + 3.0;
        e_cd.player.z = 562.0;
        e_cd.step_single_tick(); // enters Gore, sets atk_cd = 2.0
        assert_eq!(e_cd.ag.state, AgState::Gore);
        assert_eq!(e_cd.player.hp, 150.0);
        e_cd.step_single_tick(); // Gore tick 1 -> hits + knocks back!
        assert!((150.0 - e_cd.player.hp - 20.0).abs() < 0.1);
        assert_eq!(e_cd.ag.hits_dealt, 1);
        // Finish remaining 17 ticks of Gore
        for _ in 0..(AG_GORE_DUR_TICKS - 1) {
            e_cd.step_single_tick();
        }
        assert_eq!(e_cd.ag.state, AgState::Walk);
        let exp_atk_cd = AG_MELEE_COOLDOWN_SECS - (AG_GORE_DUR_TICKS as f32) * DT;
        assert!(
            (e_cd.ag.atk_cd - exp_atk_cd).abs() < 0.05,
            "Gore exit must not reset atk_cd (got {}, expected ~{})",
            e_cd.ag.atk_cd,
            exp_atk_cd
        );
        // Reposition Wilson in melee range and verify F-010 exact 42nd tick Bite (60 ticks after Gore entry)!
        e_cd.player.x = e_cd.ag.x + 3.5;
        e_cd.player.z = e_cd.ag.z;
        for _ in 0..41 {
            e_cd.step_single_tick();
            assert_eq!(e_cd.ag.state, AgState::Walk, "Bite must not fire before exact 60th tick of atk_cd");
        }
        assert!(e_cd.ag.atk_cd > 0.0, "atk_cd must still be positive on tick 59");
        e_cd.step_single_tick(); // Exact 42nd tick after Gore exit (= 60th tick since Gore entry)
        assert_eq!(e_cd.ag.atk_cd, 0.0, "atk_cd must expire cleanly on exact tick 60");
        assert_eq!(e_cd.ag.state, AgState::Bite, "Follow-up Bite must fire on exact 42nd tick after Gore exit");

        // F-010: Exact 90th-tick expiration of 3.0s rammed_cd
        let mut e_ram = ArenaEnv::new(cfg.clone(), 513);
        e_ram.shadow_pop_cd = 999.0;
        e_ram.arena.pillars.clear();
        e_ram.ag.x = -634.0;
        e_ram.ag.z = 562.0;
        e_ram.ag.state = AgState::Walk;
        e_ram.ag.rammed_cd = AG_RAMMED_COOLDOWN_SECS;
        e_ram.ag.atk_cd = 99.0;
        e_ram.ag.has_rammed = false;
        for _ in 0..89 {
            e_ram.player.x = e_ram.ag.x + 6.0;
            e_ram.player.z = e_ram.ag.z;
            e_ram.step_single_tick();
            assert_eq!(e_ram.ag.state, AgState::Walk, "PawLoop must not start before exact 90th tick of rammed_cd");
        }
        assert!(e_ram.ag.rammed_cd > 0.0, "rammed_cd must still be positive on tick 89");
        e_ram.player.x = e_ram.ag.x + 6.0;
        e_ram.player.z = e_ram.ag.z;
        e_ram.step_single_tick(); // Exact 90th tick
        assert_eq!(e_ram.ag.rammed_cd, 0.0, "rammed_cd must expire cleanly on exact tick 90");
        assert_eq!(e_ram.ag.state, AgState::PawLoop, "PawLoop must start on exact 90th tick of rammed_cd");

        // Stopped Gore (overshoot) must not restart atk_cd (stays 0.0 if already ready)
        let mut e_stop = ArenaEnv::new(cfg.clone(), 512);
        e_stop.shadow_pop_cd = 999.0;
        e_stop.arena.pillars.clear();
        e_stop.ag.x = -634.0;
        e_stop.ag.z = 562.0;
        e_stop.ag.state = AgState::Charge;
        e_stop.ag.charge_dx = 1.0;
        e_stop.ag.charge_dz = 0.0;
        e_stop.ag.charge_ticks = 0;
        e_stop.ag.atk_cd = 0.0;
        e_stop.player.x = -646.0;
        e_stop.player.z = 562.0;
        e_stop.step_single_tick();
        assert_eq!(e_stop.ag.state, AgState::Gore);
        assert_eq!(e_stop.ag.atk_cd, 0.0, "Stopped Gore (run_stop) must not restart atk_cd");
    }

    // 5. F-002, F-009 & F-012: `ruins_cavein_obstacle` exact 15-tick settle + progressive capsule sizing
    //    (`OnUpdateObstacleSize`) and replay zero/partial/full state fidelity:
    //    - During exact 15-tick (0.5s) settle: passthrough (0 radius), no shove.
    //    - At settle completion (t0) with Wilson at 1.0u: establishes partial radius=0.5u (clear=1.0u),
    //      blocking inward reversal while replay emits `pt:false, r:0.5`.
    //    - Resizes on EXACT ticks t0+15 and t0+30 (not +14, not +29, not +17!).
    //    - Zero-radius settled cave-in (Wilson centered on rock) emits `barrier:true, pt:true, r:0`.
    {
        let mut env = ArenaEnv::new(cfg.clone(), 508);
        env.shadow_pop_cd = 999.0;
        env.ag.state = AgState::StunLoop;
        env.ag.stun_target_ticks = 99_999;
        let pid = env.arena.spawn_cavein(-634.0, 555.0).expect("spawn cavein");
        env.player.x = -634.0;
        env.player.z = 556.0; // 1.0u North of falling rock
        // Advance tick-by-tick until the rock impacts ground (falling -> false).
        for _ in 0..60 {
            env.step_single_tick();
            if !env.arena.pillars.iter().find(|p| p.id == pid).expect("rock present").falling {
                break;
            }
        }
        {
            let pl = env.arena.pillars.iter().find(|p| p.id == pid).expect("rock present");
            assert!(!pl.falling && !pl.barrier);
            assert!(pl.player_passthrough && pl.player_radius == 0.0);
            assert_eq!(pl.settle_ticks, PILLAR_SETTLE_TICKS);
            assert!((env.player.z - 556.0).abs() < 0.05, "Impacted cave-in must not shove occupied Wilson!");
        }
        // Advance 14 ticks of settle -> still settling (barrier=false, passthrough=true, r=0.0).
        for _ in 0..(PILLAR_SETTLE_TICKS - 1) {
            env.step_single_tick();
        }
        {
            let pl = env.arena.pillars.iter().find(|p| p.id == pid).expect("rock present");
            assert!(!pl.barrier && pl.player_passthrough && pl.player_radius == 0.0 && pl.settle_ticks == 1);
            assert!((env.player.z - 556.0).abs() < 0.05, "Settling cave-in must not shove occupied Wilson!");
        }

        // Exact 15th tick of settle (t0): barrier=true AND immediate OnUpdateObstacleSize at d=1.0u -> radius=0.5u!
        env.step_single_tick();
        {
            let pl2 = env.arena.pillars.iter().find(|p| p.id == pid).expect("rock present");
            assert!(pl2.barrier);
            assert!(!pl2.player_passthrough, "Partial clearance (d=1.0u) must enable partial character collision immediately!");
            assert!((pl2.player_radius - 0.5).abs() < 1e-4, "Expected partial player_radius 0.5u, got {}", pl2.player_radius);
            assert_eq!(pl2.obstacle_update_ticks, PILLAR_OBSTACLE_UPDATE_TICKS);
            // Attempting to walk inward (< 1.0u) must be blocked by the partial capsule!
            let (rx_in, rz_in) = env.arena.resolve_player_pos(-634.0, 555.4);
            assert!(
                ((rx_in + 634.0).hypot(rz_in - 555.0)) >= 1.0,
                "Partial capsule must block inward movement below 1.0u!"
            );
            // F-012: Replay partial state emits pt:false and r:0.5!
            let mut rep_part = dst_ag_sim::replay::SimReplay::start("partial_rock", &env);
            rep_part.capture_frame(&env, 0, VerbAction::None, "");
            let jp = rep_part.to_json();
            assert!(
                jp.contains("\"prefab\":\"ruins_cavein_obstacle\"")
                    && jp.contains("\"barrier\":true,\"pt\":false,\"r\":0.50,"),
                "Partial cave-in replay must emit barrier:true, pt:false, r:0.50 (got {jp})"
            );
        }

        // Move Wilson outward to 1.3u -> stays at 0.5u at t0+14, then expands to 0.8u on EXACT tick t0+15!
        env.player.z = 556.3;
        for _ in 0..14 {
            env.step_single_tick();
        }
        {
            let pl_t14 = env.arena.pillars.iter().find(|p| p.id == pid).expect("rock present");
            assert!((pl_t14.player_radius - 0.5).abs() < 1e-4, "Must NOT resize at tick +14 (got {})", pl_t14.player_radius);
            assert_eq!(pl_t14.obstacle_update_ticks, 1);
        }
        env.step_single_tick(); // Exact tick t0+15
        {
            let pl_t15 = env.arena.pillars.iter().find(|p| p.id == pid).expect("rock present");
            assert!((pl_t15.player_radius - 0.8).abs() < 1e-4, "Must resize to 0.8u on exact tick +15 (got {})", pl_t15.player_radius);
            assert_eq!(pl_t15.obstacle_update_ticks, PILLAR_OBSTACLE_UPDATE_TICKS);
        }

        // Move Wilson fully clear (2.0u) -> stays at 0.8u at t0+29, then locks full 1.0u on EXACT tick t0+30!
        env.player.z = 557.0;
        for _ in 0..14 {
            env.step_single_tick();
        }
        {
            let pl_t29 = env.arena.pillars.iter().find(|p| p.id == pid).expect("rock present");
            assert!((pl_t29.player_radius - 0.8).abs() < 1e-4, "Must NOT resize at tick +29 (got {})", pl_t29.player_radius);
            assert_eq!(pl_t29.obstacle_update_ticks, 1);
        }
        env.step_single_tick(); // Exact tick t0+30
        {
            let pl_t30 = env.arena.pillars.iter().find(|p| p.id == pid).expect("rock present");
            assert!((pl_t30.player_radius - PILLAR_FALLEN_PHYS_RADIUS).abs() < 1e-4);
            assert_eq!(pl_t30.obstacle_update_ticks, 0);
            let (rx, rz) = env.arena.resolve_player_pos(-634.0, 555.6);
            assert!(
                ((rx + 634.0).hypot(rz - 555.0)) >= PILLAR_FALLEN_PLAYER_CLEAR,
                "Locked cave-in must block Wilson at >= 1.50u!"
            );
            // F-012: Replay full state emits barrier:true, pt:false, r:1
            let mut rep_full = dst_ag_sim::replay::SimReplay::start("full_rock", &env);
            rep_full.capture_frame(&env, 0, VerbAction::None, "");
            let jf = rep_full.to_json();
            assert!(
                jf.contains("\"barrier\":true,\"pt\":false,\"r\":1.00,"),
                "Full cave-in replay must emit barrier:true, pt:false, r:1.00 (got {jf})"
            );
        }

        // F-012: Zero-radius settled cave-in (Wilson centered on rock -> avail=0) emits barrier:true, pt:true, r:0!
        let mut env_zero = ArenaEnv::new(cfg.clone(), 514);
        env_zero.shadow_pop_cd = 999.0;
        env_zero.ag.state = AgState::StunLoop;
        env_zero.ag.stun_target_ticks = 99_999;
        let pid0 = env_zero.arena.spawn_cavein(-634.0, 555.0).expect("spawn centered cavein");
        env_zero.player.x = -634.0;
        env_zero.player.z = 555.0; // d = 0.0u -> avail = 0.0
        for _ in 0..70 {
            env_zero.step_single_tick();
            if env_zero.arena.pillars.iter().find(|p| p.id == pid0).expect("rock present").barrier {
                break;
            }
        }
        let pl0 = env_zero.arena.pillars.iter().find(|p| p.id == pid0).expect("rock present");
        assert!(pl0.barrier && pl0.player_passthrough && pl0.player_radius == 0.0);
        let mut rep_zero = dst_ag_sim::replay::SimReplay::start("zero_rock", &env_zero);
        rep_zero.capture_frame(&env_zero, 0, VerbAction::None, "");
        let jz = rep_zero.to_json();
        assert!(
            jz.contains("\"barrier\":true,\"pt\":true,\"r\":0.00,"),
            "Zero-radius passthrough cave-in replay must emit barrier:true, pt:true, r:0.00 (got {jz})"
        );
    }

    // 6. Replay JSON includes dropper_web metadata when spiders active + pillar `pt` & `r` fields;
    //    state_hash detects rammed_cd / has_rammed / gore_knockback / player_radius / settle_ticks / obstacle_update_ticks.
    {
        let mut env = ArenaEnv::new(cfg.clone(), 509);
        let mut rep = dst_ag_sim::replay::SimReplay::start("web_check", &env);
        rep.capture_frame(&env, 0, VerbAction::None, "");
        let j = rep.to_json();
        assert!(j.contains("\"dropper_web\":{\"x\":"), "Spiders=ON replay must include dropper_web arena metadata");
        assert!(j.contains("\"pt\":false,\"r\":2.35,"), "Replay permanent pillar JSON must include pt:false and r:2.35");

        let h0 = env.state_hash();
        env.ag.rammed_cd = 1.5;
        assert_ne!(env.state_hash(), h0, "state_hash must cover ag.rammed_cd");
        env.ag.rammed_cd = 0.0;
        env.ag.has_rammed = true;
        assert_ne!(env.state_hash(), h0, "state_hash must cover ag.has_rammed");
        env.ag.has_rammed = false;
        env.ag.gore_knockback = true;
        assert_ne!(env.state_hash(), h0, "state_hash must cover ag.gore_knockback");
        env.ag.gore_knockback = false;
        env.arena.pillars[0].player_radius = 0.5;
        assert_ne!(env.state_hash(), h0, "state_hash must cover pillar.player_radius");
        env.arena.pillars[0].player_radius = PILLAR_PERM_PHYS_RADIUS;
        env.arena.pillars[0].settle_ticks = 7;
        assert_ne!(env.state_hash(), h0, "state_hash must cover pillar.settle_ticks");
        env.arena.pillars[0].settle_ticks = 0;
        env.arena.pillars[0].obstacle_update_ticks = 7;
        assert_ne!(env.state_hash(), h0, "state_hash must cover pillar.obstacle_update_ticks");
    }
}

#[test]
fn ag_charge_cooldown_pillar_sliding_and_run_cap_regressions() {
    let mut cfg = SimConfig::default();
    cfg.latency = LatencyConfig::zero();
    cfg.spawn_spiders = false;

    // 1. Off-center charge against a cooldown permanent pillar slides tangentially around
    //    `PILLAR_PERM_AG_COLLIDE` without passing through or triggering a stun, preserves
    //    charge heading, and continues straight East past the pillar.
    {
        let mut env = ArenaEnv::new(cfg.clone(), 601);
        env.shadow_pop_cd = 999.0;
        env.arena.pillars.truncate(1); // Keep SW permanent pillar at (-646.07, 550.06)
        env.arena.pillars[0].cooldown = 15.0;
        let sw = env.arena.pillars[0].clone();
        env.ag.x = sw.x - 6.0;
        env.ag.z = sw.z + 1.0;
        env.ag.state = AgState::Charge;
        env.ag.atk_cd = 0.0;
        env.ag.charge_dx = 1.0;
        env.ag.charge_dz = 0.0;
        env.ag.rot_rad = 0.0;
        env.ag.charge_ticks = 0;
        env.player.x = sw.x + 18.0; // Far East so charge does not overshoot or early-gore
        env.player.z = sw.z + 1.0;

        let mut max_z = env.ag.z;
        let mut cleared_east = false;
        let mut touched_slide = false;
        for _ in 0..35 {
            env.step_single_tick();
            assert_eq!(
                env.ag.state,
                AgState::Charge,
                "Sliding around a cooldown pillar must stay in Charge without stunning"
            );
            assert_eq!(env.ag.column_stuns, 0);
            assert!((env.ag.charge_dx - 1.0).abs() < 1e-6 && env.ag.charge_dz.abs() < 1e-6);
            assert!(env.ag.rot_rad.abs() < 1e-6, "Charge heading must remain constant while sliding");
            let d = dst_ag_sim::arena::dist(env.ag.x, env.ag.z, sw.x, sw.z);
            assert!(
                d >= PILLAR_PERM_AG_COLLIDE - 1e-4,
                "AG must never pass inside cooldown pillar capsule (d={d} < {PILLAR_PERM_AG_COLLIDE})"
            );
            if d <= PILLAR_PERM_AG_COLLIDE + 0.15 {
                touched_slide = true;
            }
            max_z = max_z.max(env.ag.z);
            if env.ag.x > sw.x + PILLAR_PERM_AG_COLLIDE {
                cleared_east = true;
                break;
            }
        }
        assert!(touched_slide, "Expected AG to contact the cooldown pillar capsule");
        assert!(max_z > sw.z + 2.5, "Expected tangential northward deflection around pillar (max_z={max_z})");
        assert!(cleared_east, "Expected AG to slide past the east side of the cooldown pillar");
    }

    // 2. Dead-center head-on stall against a cooldown pillar stays pinned outside the capsule on
    //    the approach side and exits cleanly into stopped Gore on exact tick `AG_CHARGE_MAX_TICKS` (105).
    {
        let mut env = ArenaEnv::new(cfg.clone(), 602);
        env.shadow_pop_cd = 999.0;
        env.arena.pillars.truncate(1);
        env.arena.pillars[0].cooldown = 20.0;
        let sw = env.arena.pillars[0].clone();
        env.ag.x = sw.x - PILLAR_PERM_AG_COLLIDE - 0.10;
        env.ag.z = sw.z;
        env.ag.state = AgState::Charge;
        env.ag.atk_cd = 0.0;
        env.ag.charge_dx = 1.0;
        env.ag.charge_dz = 0.0;
        env.ag.rot_rad = 0.0;
        env.ag.charge_ticks = 0;
        env.player.x = sw.x + 15.0;
        env.player.z = sw.z;

        for tk in 1..AG_CHARGE_MAX_TICKS {
            env.step_single_tick();
            assert_eq!(
                env.ag.state,
                AgState::Charge,
                "Head-on cooldown stall must stay in Charge before tick {AG_CHARGE_MAX_TICKS} (stopped at {tk})"
            );
            let d = dst_ag_sim::arena::dist(env.ag.x, env.ag.z, sw.x, sw.z);
            assert!(
                d >= PILLAR_PERM_AG_COLLIDE - 1e-4 && env.ag.x < sw.x,
                "Head-on cooldown stall must stay pinned outside approach face (x={}, sw.x={}, d={d})",
                env.ag.x,
                sw.x
            );
        }
        env.step_single_tick(); // Exact tick 105
        assert_eq!(env.ag.state, AgState::Gore, "Head-on stall must exit into stopped Gore on exact tick 105");
        assert_eq!(env.ag.atk_cd, 0.0, "Timeout run_stop Gore must not restart atk_cd");
        assert_eq!(env.ag.column_stuns, 0);
    }

    // 3. F-008: Sliding around a cooldown permanent pillar into an adjacent ready cave-in pillar
    //    must trigger the ready collision on exact tick 7 (where the unslid raw candidate is still
    //    outside 2.80u while the cooldown-slid position enters <= 2.80u), preserving solid clearance.
    {
        let mut env = ArenaEnv::new(cfg.clone(), 603);
        env.shadow_pop_cd = 999.0;
        env.arena.pillars.truncate(1);
        env.arena.pillars[0].cooldown = 20.0;
        let sw = env.arena.pillars[0].clone();
        let rock_x = sw.x - 1.5;
        let rock_z = sw.z + 5.4;
        let mut rock = dst_ag_sim::arena::Pillar::falling_cavein(777, rock_x, rock_z);
        rock.falling = false;
        rock.falling_timer = 0.0;
        rock.y = 0.0;
        rock.barrier = true;
        rock.player_passthrough = false;
        rock.player_radius = PILLAR_FALLEN_PHYS_RADIUS;
        env.arena.pillars.push(rock);

        env.ag.x = sw.x - 5.2;
        env.ag.z = sw.z + 1.8;
        env.ag.state = AgState::Charge;
        env.ag.atk_cd = 0.0;
        env.ag.charge_dx = 1.0;
        env.ag.charge_dz = 0.0;
        env.ag.charge_ticks = 12;
        env.player.x = sw.x + 18.0;
        env.player.z = sw.z + 1.8;

        for tk in 1..=6 {
            env.step_single_tick();
            assert_eq!(
                env.ag.state,
                AgState::Charge,
                "Expected no premature rock hit before exact tick 7 (hit at tick {tk})"
            );
            assert!(
                dst_ag_sim::arena::dist(env.ag.x, env.ag.z, sw.x, sw.z) >= PILLAR_PERM_AG_COLLIDE - 1e-4,
                "AG must stay outside cooldown pillar during slide (tick {tk})"
            );
        }
        let raw_t7_x = env.ag.x + AG_CHARGE_SPEED * DT;
        let raw_t7_z = env.ag.z;
        let raw_rock_d = dst_ag_sim::arena::dist(raw_t7_x, raw_t7_z, rock_x, rock_z);
        assert!(
            raw_rock_d > PILLAR_FALLEN_AG_COLLIDE,
            "Tick-7 raw candidate must be outside rock radius so slide causes collision (raw_d={raw_rock_d})"
        );
        env.step_single_tick(); // Exact tick 7: slide pushes AG into rock!
        assert_eq!(env.ag.state, AgState::StunPre, "Post-slide rock contact must stun AG on exact tick 7");
        assert_eq!(env.ag.column_stuns, 1);
        assert!(
            dst_ag_sim::arena::dist(env.ag.x, env.ag.z, sw.x, sw.z) >= PILLAR_PERM_AG_COLLIDE - 1e-4,
            "Final stun position must stay outside solid cooldown pillar!"
        );
        assert!(
            env.arena.pillars.iter().find(|p| p.id == 777).map_or(true, |p| p.breaking),
            "Collided ready cave-in rock must shatter"
        );
    }

    // 4. Ready permanent pillar slam projects AG onto the solid capsule surface instead of sinking inside.
    {
        let mut env = ArenaEnv::new(cfg.clone(), 604);
        env.shadow_pop_cd = 999.0;
        let sw = env.arena.pillars[0].clone();
        env.ag.x = sw.x + PILLAR_PERM_AG_COLLIDE + 0.15;
        env.ag.z = sw.z;
        env.ag.state = AgState::Charge;
        env.ag.atk_cd = 0.0;
        env.ag.charge_dx = -1.0;
        env.ag.charge_dz = 0.0;
        env.ag.charge_ticks = 15;
        env.player.x = sw.x - 10.0;
        env.player.z = sw.z;
        env.step_single_tick();
        assert_eq!(env.ag.state, AgState::StunPre);
        let d = dst_ag_sim::arena::dist(env.ag.x, env.ag.z, sw.x, sw.z);
        assert!(
            d >= PILLAR_PERM_AG_COLLIDE - 1e-3,
            "Ready permanent pillar slam must stop on the solid surface (d={d} < {PILLAR_PERM_AG_COLLIDE})"
        );
    }

    // 5. Degenerate center-overlap fallback on a cooldown pillar pushes deterministically to the approach side.
    {
        let mut env = ArenaEnv::new(cfg.clone(), 605);
        env.arena.pillars.truncate(1);
        env.arena.pillars[0].cooldown = 15.0;
        let sw = env.arena.pillars[0].clone();
        let (rx, rz) = env.arena.resolve_ag_cooldown_pillars(sw.x, sw.z, 1.0, 0.0);
        assert!(rx.is_finite() && rz.is_finite());
        assert!(
            dst_ag_sim::arena::dist(rx, rz, sw.x, sw.z) >= PILLAR_PERM_AG_COLLIDE,
            "Center overlap fallback must push outside cooldown pillar capsule"
        );
        assert!(rx < sw.x, "Center overlap fallback with +X charge must push back to approach side (-X)");
    }

    // 6. Spider-targeted charge is also gated by `atk_cd <= 0.0` (matches `chaseandram.lua TryAttack`).
    {
        let mut sp_cfg = cfg.clone();
        sp_cfg.spawn_spiders = true;
        let mut env = ArenaEnv::new(sp_cfg, 606);
        env.shadow_pop_cd = 999.0;
        env.arena.pillars.clear();
        let mut sp = Spider::spawn_with_period(888, -636.5, 562.0, SpiderTarget::None, 5.0);
        sp.drop_rem = 0.0;
        env.spiders.push(sp);
        env.ag.x = -640.0;
        env.ag.z = 562.0;
        env.ag.state = AgState::Charge;
        env.ag.target = AgTarget::Spider(888);
        env.ag.atk_cd = 0.5;
        env.ag.charge_dx = 1.0;
        env.ag.charge_dz = 0.0;
        env.ag.charge_ticks = 6;
        env.player.x = -620.0;
        env.player.z = 578.0;
        env.step_single_tick();
        assert_eq!(env.ag.state, AgState::Charge, "Spider-targeted running Gore must be gated by atk_cd <= 0.0");
        assert_eq!(env.spiders[0].hp, SPIDER_DROPPER_MAX_HP);
    }

    // 7. F-007: Simultaneous raw contact with a solid cooldown permanent pillar and a legal ready
    //    cave-in rock resolves solid cooldown contact first, never leaving AG embedded in the pillar.
    {
        let mut env = ArenaEnv::new(cfg.clone(), 607);
        env.shadow_pop_cd = 999.0;
        env.arena.pillars.truncate(1);
        env.arena.pillars[0].cooldown = 20.0;
        let sw = env.arena.pillars[0].clone();
        let rock_x = sw.x + 2.5;
        let rock_z = sw.z + 3.2; // 4.06u >= 4.0u legal cave-in clearance
        assert!(dst_ag_sim::arena::dist(rock_x, rock_z, sw.x, sw.z) >= CAVEIN_PILLAR_CLEARANCE);
        let mut rock = dst_ag_sim::arena::Pillar::falling_cavein(778, rock_x, rock_z);
        rock.falling = false;
        rock.falling_timer = 0.0;
        rock.y = 0.0;
        rock.barrier = true;
        rock.player_passthrough = false;
        rock.player_radius = PILLAR_FALLEN_PHYS_RADIUS;
        env.arena.pillars.push(rock);

        let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
        env.ag.x = sw.x + 4.2;
        env.ag.z = sw.z + 0.35;
        env.ag.state = AgState::Charge;
        env.ag.atk_cd = 0.0;
        env.ag.charge_dx = -inv_sqrt2;
        env.ag.charge_dz = inv_sqrt2;
        env.ag.charge_ticks = 12;
        env.player.x = sw.x - 10.0;
        env.player.z = sw.z + 15.0;

        // Confirm raw endpoint would penetrate BOTH cooldown pillar (< 4.15u) and ready rock (<= 2.80u).
        let raw_x = env.ag.x + env.ag.charge_dx * AG_CHARGE_SPEED * DT;
        let raw_z = env.ag.z + env.ag.charge_dz * AG_CHARGE_SPEED * DT;
        assert!(dst_ag_sim::arena::dist(raw_x, raw_z, sw.x, sw.z) < PILLAR_PERM_AG_COLLIDE);
        assert!(dst_ag_sim::arena::dist(raw_x, raw_z, rock_x, rock_z) <= PILLAR_FALLEN_AG_COLLIDE);

        // Tick 1: resolving the solid cooldown pillar surface pushes AG outside the rock's radius ->
        // AG slides cleanly without phantom-shattering the rock or embedding inside the pillar!
        env.step_single_tick();
        assert_eq!(env.ag.state, AgState::Charge, "Cooldown surface resolution must prevent phantom rock clip");
        assert!(
            dst_ag_sim::arena::dist(env.ag.x, env.ag.z, sw.x, sw.z) >= PILLAR_PERM_AG_COLLIDE - 1e-4,
            "AG must remain strictly outside the solid cooldown pillar on tick 1!"
        );
        assert!(!env.arena.pillars.iter().find(|p| p.id == 778).unwrap().breaking);

        // Continuing along the slide reaches genuine solid contact with the rock while staying
        // outside the cooldown pillar on every tick and in the final stunned position.
        let mut stunned = false;
        for _ in 0..10 {
            env.step_single_tick();
            assert!(
                dst_ag_sim::arena::dist(env.ag.x, env.ag.z, sw.x, sw.z) >= PILLAR_PERM_AG_COLLIDE - 1e-4,
                "AG must never penetrate the solid cooldown pillar!"
            );
            if env.ag.state == AgState::StunPre {
                stunned = true;
                break;
            }
        }
        assert!(stunned, "AG should eventually collide with the adjacent ready rock along the solid surface");
    }
}

// ---------------------------------------------------------------------------
// Truth Gate #21 — Burning-AG Fire Proximity Damage (rev 7, Live Trial #4)
// ---------------------------------------------------------------------------
#[test]
fn truth_gate_21_burning_ag_fire_proximity_damage() {
    let mut cfg = SimConfig::default();
    cfg.latency = LatencyConfig::zero();
    cfg.spawn_spiders = false;
    let mut env = ArenaEnv::new(cfg, 701);
    env.shadow_pop_cd = 999.0;
    env.ag.state = AgState::StunLoop;
    env.ag.stun_target_ticks = 600;
    env.ag.x = -634.0;
    env.ag.z = 562.0;
    env.ag.ignite();
    env.player.x = -634.0;
    env.player.z = 562.0 - 2.5; // 2.5u < AG_FIRE_DAMAGE_RANGE (3.0u)
    env.player.hp = 150.0;
    let helm0 = env.player.head_durability;

    // 0. Moving-player pulse check (`propagator.lua:StartUpdating`: initial delay `0.5 + U(0, 0.67)` = 15..=35 ticks,
    //    subsequent period `0.5s` = 15 ticks): step 1 tick to observe rolled initial delay, stay inside <3.0u
    //    until 1 tick before that first pulse, then retreat to 3.5u -> 0 exposure and 0 damage!
    env.step_single_tick();
    let rem_before_first = env.ag.fire_pulse_ticks;
    assert!(
        (PROPAGATOR_PULSE_TICKS - 1..=PROPAGATOR_PULSE_TICKS + 20).contains(&rem_before_first),
        "Initial propagator delay must be 0.5..1.17s (remaining after 1 tick={rem_before_first})"
    );
    for _ in 0..rem_before_first.saturating_sub(1) {
        env.step_single_tick();
    }
    env.player.z = 562.0 - 3.5; // retreat right before first pulse fires
    env.step_single_tick();
    assert!(!env.player.fire_taking_damage && env.player.fire_exposure_secs == 0.0);
    assert!((env.player.hp - 150.0).abs() < 1e-4, "Passing through fire before first pulse must deal 0 dmg");

    // 1. Stationary inside 2.5u across next 3 pulses (45 ticks = 3 * 15t -> 0s, 0.5s, 1.0s elapsed <= 1.0s warmup):
    //    first pulse starts warmup, zero fire damage through elapsed == 1.0s!
    env.player.z = 562.0 - 2.5;
    for _ in 0..45 {
        env.step_single_tick();
    }
    assert!(env.player.fire_taking_damage, "First pulse inside 3.0u must start fire warmup");
    assert!((env.player.hp - 150.0).abs() < 1e-3, "Must respect 1.0s fire_timestart warmup");

    // 2. Next 3.0s (90 ticks = 6 pulses @ 1.9375 HP each): ~11.625 HP unarmored fire damage!
    for _ in 0..90 {
        env.step_single_tick();
    }
    let dmg = 150.0 - env.player.hp;
    assert!(
        dmg > 10.5 && dmg < 12.5,
        "Expected ~11.625 unarmored fire dmg over 6 pulses (3s) inside 3.0u, got {dmg:.2}"
    );
    assert!(
        (env.player.head_durability - helm0).abs() < 1e-4,
        "Fire proximity damage must bypass football helmet armor!"
    );

    // 3. Step back to 3.5u (>= 3.0u) for 0.6s (18 ticks > 0.5s FIRE_TIMEOUT): zero damage and exposure resets.
    let hp_before_safe = env.player.hp;
    env.player.z = 562.0 - 3.5;
    for _ in 0..18 {
        env.step_single_tick();
    }
    assert!(
        (env.player.hp - hp_before_safe).abs() < 1e-4,
        "Must take zero fire damage at >= 3.0u"
    );
    assert!(!env.player.fire_taking_damage && env.player.fire_exposure_secs == 0.0, "fire exposure must clear after 0.5s FIRE_TIMEOUT");

    // 4. Re-enter and catch 2 pulses (exposure=0s then 0.5s), duck out for 10 ticks (0.33s < 0.5s)
    //    between pulses and return BEFORE the next pulse (exposure=1.0s), then 1 more pulse (1.5s > 1.0s) deals dmg!
    //    Align right after a pulse so timing is independent of initial jitter.
    while env.ag.fire_pulse_ticks != PROPAGATOR_PULSE_TICKS {
        env.step_single_tick();
    }
    env.player.z = 562.0 - 2.5;
    for _ in 0..30 {
        env.step_single_tick(); // catches pulse 1 (exposure=0) & pulse 2 (exposure=0.5)
    }
    assert!((env.player.hp - hp_before_safe).abs() < 1e-4, "0.5s exposure must still be inside 1.0s warmup");
    env.player.z = 562.0 - 3.5;
    for _ in 0..10 {
        env.step_single_tick(); // 0.33s duck-out between pulse 2 and pulse 3
    }
    assert!((env.player.hp - hp_before_safe).abs() < 1e-4, "Must take zero fire damage during 0.33s retreat");
    env.player.z = 562.0 - 2.5;
    for _ in 0..20 {
        env.step_single_tick(); // catches pulse 3 (exposure=1.0) and pulse 4 (exposure=1.5 > 1.0 -> dmg!)
    }
    assert!(
        env.player.hp < hp_before_safe - 1.5,
        "Ducking out <0.5s between pulses must preserve warmup across pulses 3 & 4 (hp {} -> {})",
        hp_before_safe,
        env.player.hp
    );
}

// ---------------------------------------------------------------------------
// Truth Gate #22 — Klei SGwilson Swing Cancel & Drop/Pickup doshortaction (rev 8, Live Trial #7)
// ---------------------------------------------------------------------------
#[test]
fn truth_gate_22_rev8_swing_cancel_and_doshortaction() {
    let mut cfg = SimConfig::default();
    cfg.latency = LatencyConfig::zero();
    cfg.spawn_spiders = false;

    // 1. Mid-swing EquipHambat (with move==0 OR move>0) cancels active Torch swing before Frame 8 -> 0 AG dmg!
    for mv in [0u8, 1u8] {
        let mut env = ArenaEnv::new(cfg.clone(), 801 + mv as u64);
        env.shadow_pop_cd = 999.0;
        env.ag.state = AgState::StunLoop;
        env.ag.stun_target_ticks = 600;
        env.ag.x = -634.0;
        env.ag.z = 562.0;
        env.player.x = -634.0;
        env.player.z = 562.0 - 3.8; // inside 4.20u AG melee range
        env.player.hands = HandItem::Torch;
        let ag_hp0 = env.ag.hp;
        env.step(PolicyAction::new(0, VerbAction::AttackAg)); // ticks 1..3 (before Frame 8 hit)
        assert!(env.player.swing_active && !env.player.swing_hit_done);
        assert!(env.player.last_start_attack_rem > 4.0);
        // Mid-swing swap to Hambat (exploit caught in Live Trial #7): must cancel swing cleanly!
        env.step(PolicyAction::new(mv, VerbAction::EquipHambat));
        assert!(!env.player.swing_active, "EquipHambat (mv={mv}) must cancel active swing (SGwilson equip event)!");
        assert_eq!(env.player.hands, HandItem::Hambat);
        assert_eq!(env.player.last_start_attack_rem, 0.0, "Pre-impact equip cancel must clear last_start_attack_rem");
        for _ in 0..10 {
            env.step_single_tick();
        }
        assert!(
            (env.ag.hp - ag_hp0).abs() < 1e-4,
            "Mid-swing EquipHambat (mv={mv}) must deal ZERO phantom damage to AG (lost {:.1})",
            ag_hp0 - env.ag.hp
        );
    }

    // 2. Mid-swing DropLantern & PickupLantern cancel active swing and run 6-tick doshortaction!
    let mut ed = ArenaEnv::new(cfg.clone(), 805);
    ed.shadow_pop_cd = 999.0;
    ed.ag.state = AgState::StunLoop;
    ed.ag.stun_target_ticks = 600;
    ed.ag.x = -634.0;
    ed.ag.z = 562.0;
    ed.player.x = -634.0;
    ed.player.z = 562.0 - 3.8;
    ed.player.hands = HandItem::Torch;
    let ag_hp0 = ed.ag.hp;
    let h_idle = ed.state_hash();
    ed.step(PolicyAction::new(0, VerbAction::AttackAg)); // 3 ticks into windup
    assert!(ed.player.swing_active && !ed.player.swing_hit_done);

    // Issue DropLantern mid-swing -> immediately cancels swing, stops movement, waits 6 ticks!
    ed.latency.push(ed.tick, PolicyAction::new(1, VerbAction::DropLantern), &mut ed.rng);
    ed.step_single_tick(); // tick 1 of 6
    assert!(!ed.player.swing_active, "DropLantern must cancel active swing!");
    assert!(ed.player.is_busy(), "DropLantern must enter 6-tick doshortaction!");
    assert!(ed.player.ground_lantern.is_none(), "Lantern must not drop before Frame 6!");
    assert_eq!(ed.player.anim_name(), "doshortaction");
    let h_drop = ed.state_hash();
    assert_ne!(h_drop, h_idle, "state_hash must cover ShortActionKind::DropLantern");
    // While busy in DropLantern, EquipHambat/DropLantern/PickupLantern are masked & rejected!
    let m_busy = ed.action_mask();
    assert!(!m_busy.verb_ok[4] && !m_busy.verb_ok[5] && !m_busy.verb_ok[6] && !m_busy.verb_ok[7] && !m_busy.verb_ok[8]);
    let v_ok_before = ed.total_verbs_ok;
    let px_drop = ed.player.x;
    ed.latency.push(ed.tick, PolicyAction::new(0, VerbAction::EquipHambat), &mut ed.rng);
    ed.step_single_tick(); // tick 2 of 6
    assert_eq!(ed.total_verbs_ok, v_ok_before, "EquipHambat must be rejected while busy in DropLantern!");
    assert_eq!(ed.player.hands, HandItem::Torch);
    // A targeted AttackAg paired with move>0 arriving while busy in DropLantern must NOT queue
    // directional walking after Frame 6 (live modmain.lua sends StopWalking + LeftClick, never DirectWalking).
    ed.latency.push(ed.tick, PolicyAction::new(1, VerbAction::AttackAg), &mut ed.rng);
    ed.step_single_tick(); // tick 3 of 6
    assert_eq!(ed.total_verbs_ok, v_ok_before, "AttackAg must be rejected while busy in DropLantern!");
    for _ in 0..4 {
        ed.step_single_tick(); // ticks 4..6 complete drop + tick 7 verifies Wilson stayed stationary!
    }
    assert!(!ed.player.is_busy());
    assert!(ed.player.ground_lantern.is_some() && !ed.player.has_lantern_carried);
    assert_eq!(ed.player.x, px_drop, "Rejected (move>0, AttackAg) during DropLantern must not start walking after Frame 6");
    assert!((ed.ag.hp - ag_hp0).abs() < 1e-4, "Cancelled swing must deal zero AG damage");

    // PickupLantern at >1.2u clears stale move_dir and walks into native interact reach first
    // (cancellable by explicit move/flinch), then enters 6-tick doshortaction once <=1.2u!
    let gl0 = ed.player.ground_lantern.clone().unwrap();
    ed.player.x = gl0.x + 2.4; // 2.4u away (> 1.2u interact reach, <= 3.2u selection radius)
    ed.player.move_dir = 1;
    ed.player.moving = true;
    let h_pre_approach = ed.state_hash();
    ed.latency.push(ed.tick, PolicyAction::new(0, VerbAction::PickupLantern), &mut ed.rng);
    ed.step_single_tick();
    assert!(
        ed.pending_ground_action == Some(dst_ag_sim::PendingGroundAction::PickupLantern) && !ed.player.is_busy(),
        "Distant PickupLantern (2.4u) must walk into reach before doshortaction"
    );
    assert_eq!(ed.player.move_dir, 0, "Starting distant PickupLantern must clear stale directional walk");
    assert_ne!(ed.state_hash(), h_pre_approach, "state_hash must cover pending_ground_action");
    assert!(ed.player.x < gl0.x + 2.4, "Wilson must approach the ground lantern during pending_ground_action");
    // Cancel mid-approach with explicit movement!
    ed.latency.push(ed.tick, PolicyAction::new(1, VerbAction::None), &mut ed.rng);
    ed.step_single_tick();
    assert!(ed.pending_ground_action.is_none() && ed.player.ground_lantern.is_some(), "Explicit move must cancel distant PickupLantern approach");

    // Ground RefuelLantern at 2.4u walks into native 1.15u reach and survives (0, None) HOLD (matching modmain.lua)!
    ed.player.x = gl0.x + 2.4;
    ed.player.z = gl0.z;
    ed.player.lantern_fuel = 100.0;
    ed.player.bulb_cnt = 2;
    ed.latency.push(ed.tick, PolicyAction::new(0, VerbAction::RefuelLantern), &mut ed.rng);
    ed.step_single_tick();
    assert_eq!(ed.pending_ground_action, Some(dst_ag_sim::PendingGroundAction::RefuelLantern));
    ed.latency.push(ed.tick, PolicyAction::new(0, VerbAction::None), &mut ed.rng);
    for _ in 0..16 {
        ed.step_single_tick();
    }
    assert!(
        ed.player.lantern_fuel > 150.0 && ed.player.bulb_cnt == 1,
        "Ground RefuelLantern approach must survive HOLD and add fuel once within 1.15u (fuel={}, bulbs={})",
        ed.player.lantern_fuel,
        ed.player.bulb_cnt
    );

    // Blocked PickupLantern behind an obstacle detects zero progress and clears pending_ground_action!
    let perm = ed.arena.pillars.iter().find(|p| p.permanent && p.barrier).unwrap().clone();
    ed.player.ground_lantern = Some(dst_ag_sim::arena::GroundLantern { x: perm.x - 1.35, z: perm.z, lit: true });
    ed.player.x = perm.x + 1.35;
    ed.player.z = perm.z;
    ed.latency.push(ed.tick, PolicyAction::new(0, VerbAction::PickupLantern), &mut ed.rng);
    for _ in 0..8 {
        ed.step_single_tick();
    }
    assert!(ed.pending_ground_action.is_none(), "Obstacle-blocked PickupLantern must detect stall and clear pending_ground_action");
    ed.player.ground_lantern = Some(gl0.clone());

    // Now trigger PickupLantern within native 1.2u reach -> enters 6-tick doshortaction!
    ed.player.x = gl0.x;
    ed.player.z = gl0.z;
    ed.latency.push(ed.tick, PolicyAction::new(0, VerbAction::PickupLantern), &mut ed.rng);
    ed.step_single_tick(); // tick 1 of 6
    assert!(ed.player.is_busy() && ed.player.ground_lantern.is_some());
    let h_pick = ed.state_hash();
    assert_ne!(h_pick, h_drop, "state_hash must distinguish PickupLantern from DropLantern");
    // DirectWalking (move > 0) before Frame 6 clears the buffered pickup (matching Klei server DoDirectWalking)
    // while keeping Wilson busy in doshortaction until Frame 6 and rejecting EquipHambat!
    let px_pre_cancel = ed.player.x;
    ed.latency.push(ed.tick, PolicyAction::new(1, VerbAction::EquipHambat), &mut ed.rng);
    ed.step_single_tick(); // tick 2 of 6
    assert!(ed.player.is_busy(), "Wilson must remain busy through Frame 6 after DirectWalking clears buffered pickup");
    assert_eq!(ed.player.x, px_pre_cancel, "Wilson must not move early before Frame 6 after cancelling pickup");
    assert_eq!(ed.player.hands, HandItem::Torch, "EquipHambat must still be rejected when busy at arrival");
    assert_ne!(ed.state_hash(), h_pick, "state_hash must distinguish Cancelled from PickupLantern");
    for _ in 0..4 {
        ed.step_single_tick(); // ticks 3..6 finish busy without picking up lantern!
    }
    assert!(!ed.player.is_busy() && ed.player.ground_lantern.is_some() && !ed.player.has_lantern_carried, "Cancelled PickupLantern must NOT award lantern at Frame 6");
    // Re-trigger PickupLantern with move==0: busy rejects (0, EquipHambat) and completes pickup at Frame 6!
    ed.player.x = gl0.x;
    ed.player.z = gl0.z;
    ed.latency.push(ed.tick, PolicyAction::new(0, VerbAction::PickupLantern), &mut ed.rng);
    ed.step_single_tick(); // tick 1 of 6
    assert!(ed.player.is_busy() && ed.player.ground_lantern.is_some());
    ed.latency.push(ed.tick, PolicyAction::new(0, VerbAction::EquipHambat), &mut ed.rng);
    ed.step_single_tick(); // tick 2 of 6
    assert!(ed.player.is_busy() && ed.player.ground_lantern.is_some(), "Zero-move EquipHambat must not cancel PickupLantern");
    assert_eq!(ed.player.hands, HandItem::Torch, "EquipHambat must be rejected while busy in PickupLantern");
    for _ in 0..4 {
        ed.step_single_tick(); // ticks 3..6 -> Frame 6 picks up lantern!
    }
    assert!(!ed.player.is_busy());
    assert!(ed.player.ground_lantern.is_none() && ed.player.has_lantern_carried);

    // 3. Stale delayed (move>0, DropLantern/PickupLantern) arriving during crafting or eating must NOT
    //    cancel the active craft/eat before checking `is_busy()`; delayed (move>0, EquipHambat) cancels
    //    craft via movement but MUST still reject the equip against busy_at_arrival (matching modmain.lua).
    let mut ec = ArenaEnv::new(cfg, 806);
    ec.shadow_pop_cd = 999.0;
    ec.ag.state = AgState::StunLoop;
    ec.ag.stun_target_ticks = 600;
    ec.player.hands = HandItem::Torch;
    ec.step(PolicyAction::new(0, VerbAction::CraftFootballhat));
    assert!(ec.player.craft_kind.is_some() && ec.player.is_busy());
    let ok_before = ec.total_verbs_ok;
    ec.latency.push(ec.tick, PolicyAction::new(1, VerbAction::DropLantern), &mut ec.rng);
    ec.step_single_tick();
    assert_eq!(ec.total_verbs_ok, ok_before, "DropLantern must be rejected while crafting");
    assert!(ec.player.craft_kind.is_some(), "Delayed (move>0, DropLantern) must not cancel active craft!");
    assert!(ec.player.has_lantern_carried && ec.player.ground_lantern.is_none());

    ec.latency.push(ec.tick, PolicyAction::new(1, VerbAction::EquipHambat), &mut ec.rng);
    ec.step_single_tick();
    assert_eq!(ec.total_verbs_ok, ok_before, "EquipHambat arriving while busy crafting must be rejected");
    assert_eq!(ec.player.hands, HandItem::Torch, "Delayed (move>0, EquipHambat) must not swap hands when busy at arrival");

    // 4. Rejected non-locomoting item verb (e.g. EatBluecap with 0 caps) must NOT cancel an active swing,
    //    and rejected out-of-range PickupLantern must NOT stop active movement!
    let mut er = ArenaEnv::new(SimConfig { latency: LatencyConfig::zero(), spawn_spiders: false, ..SimConfig::default() }, 807);
    er.shadow_pop_cd = 999.0;
    er.ag.state = AgState::StunLoop;
    er.ag.stun_target_ticks = 600;
    er.ag.x = -634.0;
    er.ag.z = 562.0;
    er.player.x = -634.0;
    er.player.z = 562.0 - 3.8;
    er.player.hands = HandItem::Hambat;
    er.player.blue_cnt = 0;
    er.step(PolicyAction::new(0, VerbAction::AttackAg));
    assert!(er.player.swing_active && !er.player.swing_hit_done);
    er.latency.push(er.tick, PolicyAction::new(1, VerbAction::EatBluecap), &mut er.rng);
    er.step_single_tick();
    assert!(er.player.swing_active, "Rejected (move>0, EatBluecap) must not cancel an active swing");

    er.player.exit_swing();
    er.player.ground_lantern = Some(dst_ag_sim::arena::GroundLantern { x: -650.0, z: 562.0, lit: true }); // out of 3.2u range
    er.player.has_lantern_carried = false;
    er.step(PolicyAction::new(1, VerbAction::None));
    assert!(er.player.moving && er.player.move_dir == 1);
    er.latency.push(er.tick, PolicyAction::new(0, VerbAction::PickupLantern), &mut er.rng);
    er.step_single_tick();
    assert!(er.player.moving && er.player.move_dir == 1, "Rejected out-of-range PickupLantern must preserve active movement");
    er.latency.push(er.tick, PolicyAction::new(0, VerbAction::EatBluecap), &mut er.rng);
    er.step_single_tick();
    assert!(er.player.moving && er.player.move_dir == 1, "Rejected (0, EatBluecap) with 0 caps must preserve active movement");

    // 5. A delayed AttackAg arriving while Wilson is flinching must NOT erase a queued dodge direction!
    er.player.apply_damage(10.0);
    assert!(er.player.flinch_rem > 0.0 && er.player.is_busy());
    er.latency.push(er.tick, PolicyAction::new(1, VerbAction::None), &mut er.rng);
    er.step_single_tick();
    assert_eq!(er.player.move_dir, 1, "Dodge queued during flinch must be stored in move_dir");
    er.latency.push(er.tick, PolicyAction::new(0, VerbAction::AttackAg), &mut er.rng);
    er.step_single_tick();
    assert_eq!(er.player.move_dir, 1, "Rejected AttackAg while flinching must preserve queued dodge move_dir");
    let px_flinch = er.player.x;
    for _ in 0..10 {
        er.step_single_tick();
    }
    assert!(er.player.x > px_flinch + 0.1, "Wilson must resume queued dodge after flinch ends (x {} -> {})", px_flinch, er.player.x);

    // 6. Extinguished ground lantern parity (matching live modmain.lua + dataset.py):
    //    cannot be refueled blindly on the ground (`verb_ok[13] == false`, action rejected without
    //    spending a bulb) even while visible under another light; must be picked up first (`verb_ok[8]`),
    //    after which carried refuel succeeds cleanly. Meanwhile an unlit ground lantern with residual
    //    fuel emits NO light once other lights fade, and ScriptedBaseline must never mistake a
    //    non-burning AG for a light source!
    let mut eu = ArenaEnv::new(SimConfig { latency: LatencyConfig::zero(), spawn_spiders: false, ..SimConfig::default() }, 808);
    eu.shadow_pop_cd = 999.0;
    eu.arena.flowers.clear();
    eu.ag.state = AgState::StunLoop;
    eu.ag.stun_target_ticks = 600;
    eu.ag.x = -650.0;
    eu.ag.z = 562.0;
    eu.player.x = -634.0;
    eu.player.z = 562.0;
    eu.player.has_lantern_carried = false;
    eu.player.hands = HandItem::Hambat;
    eu.player.lantern_fuel = 0.0;
    eu.player.bulb_cnt = 2;
    eu.player.glow_rem = 55.0; // provides temporary vision of the extinguished ground lantern
    eu.player.ground_lantern = Some(dst_ag_sim::arena::GroundLantern { x: -634.0, z: 562.0, lit: false });
    eu.player.update_lighting(&eu.arena, None);
    let m_unlit_vis = eu.action_mask();
    assert!(m_unlit_vis.verb_ok[8], "Visible extinguished ground lantern must allow PickupLantern");
    assert!(!m_unlit_vis.verb_ok[13], "Extinguished ground lantern must mask RefuelLantern (pick up first to verify fuel)");
    eu.latency.push(eu.tick, PolicyAction::new(0, VerbAction::RefuelLantern), &mut eu.rng);
    for _ in 0..7 {
        eu.step_single_tick();
    }
    assert_eq!(eu.player.bulb_cnt, 2, "RefuelLantern on an unlit ground lantern must be rejected without spending a bulb");
    assert_eq!(eu.player.lantern_fuel, 0.0);

    // Verify carried refuel succeeds once picked up (even from 0 fuel), while dropping a lit lantern
    // that runs dry keeps `gl.lit == false`.
    let mut eu_pick = eu.clone();
    eu_pick.latency.push(eu_pick.tick, PolicyAction::new(0, VerbAction::PickupLantern), &mut eu_pick.rng);
    for _ in 0..7 {
        eu_pick.step_single_tick();
    }
    assert!(eu_pick.player.has_lantern_carried && eu_pick.player.ground_lantern.is_none());
    assert!(eu_pick.action_mask().verb_ok[13], "Carried empty lantern must allow RefuelLantern");
    eu_pick.latency.push(eu_pick.tick, PolicyAction::new(0, VerbAction::RefuelLantern), &mut eu_pick.rng);
    for _ in 0..7 {
        eu_pick.step_single_tick();
    }
    assert!(eu_pick.player.lantern_fuel >= 89.0 && eu_pick.player.bulb_cnt == 1, "Carried refuel must add fuel cleanly");

    // Once other lights fade, an unlit ground lantern (even if `lantern_fuel > 0` from a prior state)
    // emits NO light and masks PICKUP/REFUEL!
    eu.player.lantern_fuel = 90.0;
    eu.player.glow_rem = 0.0;
    eu.player.update_lighting(&eu.arena, None);
    assert!(!eu.player.in_light, "Unlit ground lantern must NOT illuminate Wilson");
    let m_dark = eu.action_mask();
    assert!(!m_dark.verb_ok[8] && !m_dark.verb_ok[13], "Unlit ground lantern in darkness must mask PICKUP and REFUEL");
    // ScriptedBaseline must equip its backup torch rather than stalling on illegal PickupLantern!
    let mut bl_unlit = dst_ag_sim::baseline::ScriptedBaseline::new();
    let (bl_act, bl_tag) = bl_unlit.act(&eu.observe());
    assert_eq!(bl_act.verb, VerbAction::EquipTorch, "Baseline must fall back to torch for fueled-but-unlit ground lantern in darkness (tag={})", bl_tag);

    // Even when Wilson stands inside flower light (`in_light == true`) with a non-burning AG beside an
    // extinguished ground lantern outside the flower's radius (invisible), ScriptedBaseline must NEVER
    // treat the non-burning AG as a light source or detour/attempt pickup on the dark lantern!
    eu.arena.flowers.push(dst_ag_sim::arena::FlowerLight::new_lit(901, -638.0, 562.0, 4.5, 90.0));
    eu.player.x = -634.2; // 3.8u from flower (<4.5u -> in_light=true)
    eu.player.ground_lantern = Some(dst_ag_sim::arena::GroundLantern { x: -632.0, z: 562.0, lit: false }); // 6.0u from flower (dark!)
    eu.ag.x = -632.5;
    eu.ag.z = 562.0;
    eu.ag.burn_rem = 0.0;
    eu.player.update_lighting(&eu.arena, None);
    assert!(eu.player.in_light && !eu.player.can_see_point(&eu.arena, None, -632.0, 562.0));
    let mut bl_fl = dst_ag_sim::baseline::ScriptedBaseline::new();
    let (a0, tag0) = bl_fl.act(&eu.observe());
    assert!(
        a0.verb != VerbAction::PickupLantern && tag0 != "detour_lantern",
        "Baseline must NOT treat a non-burning AG as lighting an extinguished lantern (verb={:?}, tag={})",
        a0.verb,
        tag0
    );
    let mut late_pickups = 0usize;
    for step_i in 0..16 {
        let (a, tag) = bl_fl.act(&eu.observe());
        if step_i >= 7 && (a.verb == VerbAction::PickupLantern || tag == "detour_lantern") {
            late_pickups += 1;
        }
        eu.step(a);
    }
    assert_eq!(late_pickups, 0, "Baseline must back off retrying/detouring on an invisible fueled ground lantern outside flower light");

    // Conversely, once Wilson ignites AG with a torch and retreats into flower light 6u from the
    // burning AG while an extinguished lantern lies 2u toward AG (inside AG firelight, outside the
    // flower's radius), ScriptedBaseline MUST still recognize AG firelight and recover the lantern!
    let mut e_fire = ArenaEnv::new(SimConfig { latency: LatencyConfig::zero(), spawn_spiders: false, ..SimConfig::default() }, 809);
    e_fire.shadow_pop_cd = 999.0;
    e_fire.arena.flowers.clear();
    e_fire.arena.flowers.push(dst_ag_sim::arena::FlowerLight::new_lit(902, -641.0, 562.0, 4.5, 90.0));
    e_fire.ag.state = AgState::StunLoop;
    e_fire.ag.stun_target_ticks = 600;
    e_fire.ag.x = -632.0;
    e_fire.ag.z = 562.0;
    e_fire.player.x = -635.5;
    e_fire.player.z = 562.0;
    e_fire.player.hands = HandItem::Torch;
    e_fire.player.has_lantern_carried = false;
    e_fire.player.lantern_fuel = 90.0;
    e_fire.player.ground_lantern = Some(dst_ag_sim::arena::GroundLantern { x: -636.0, z: 562.0, lit: false });
    e_fire.player.update_lighting(&e_fire.arena, None);
    let mut bl_fire = dst_ag_sim::baseline::ScriptedBaseline::new();
    // Land a torch swing on AG to ignite it (`ag.burn_rem = 10s`), letting baseline observe the torch swing.
    e_fire.step(PolicyAction::new(0, VerbAction::AttackAg));
    let _ = bl_fire.act(&e_fire.observe());
    for _ in 0..4 {
        e_fire.step(PolicyAction::new(0, VerbAction::None));
        let _ = bl_fire.act(&e_fire.observe());
    }
    assert!(e_fire.ag.burn_rem > 5.0, "Torch swing must ignite AG");
    // Now move Wilson into flower light 7u west of burning AG, holding hambat, with extinguished lantern 3u toward AG (4u from AG).
    e_fire.ag.state = AgState::Idle;
    e_fire.ag.x = -631.0;
    e_fire.player.x = -638.0; // 3.0u from flower (-641, r=4.5) -> Wilson lit by flower; 7.0u from AG (-631)
    e_fire.player.hands = HandItem::Hambat;
    e_fire.player.ground_lantern = Some(dst_ag_sim::arena::GroundLantern { x: -635.0, z: 562.0, lit: false }); // 6.0u from flower (outside!), 4.0u from burning AG (visible!), 3.0u from Wilson
    e_fire.player.update_lighting(&e_fire.arena, e_fire.ag.fire_pos());
    assert!(e_fire.player.in_light && e_fire.player.can_see_point(&e_fire.arena, e_fire.ag.fire_pos(), -635.0, 562.0));
    let (a_fire, tag_fire) = bl_fire.act(&e_fire.observe());
    assert_eq!(
        a_fire.verb,
        VerbAction::PickupLantern,
        "Baseline must recover an extinguished lantern lit by a burning AG even when Wilson stands in flower light (tag={})",
        tag_fire
    );

    // 7. Nearly-empty ground lantern (<1.5% / 7.02s) masks RefuelLantern (pick up first!), and if a
    //    lantern's fuel still runs out mid-approach it aborts without spending a bulb!
    let mut e_mid = ArenaEnv::new(SimConfig { latency: LatencyConfig::zero(), spawn_spiders: false, ..SimConfig::default() }, 810);
    e_mid.shadow_pop_cd = 999.0;
    e_mid.ag.state = AgState::StunLoop;
    e_mid.ag.stun_target_ticks = 600;
    e_mid.ag.x = -650.0;
    e_mid.ag.z = 562.0;
    e_mid.player.x = -636.5;
    e_mid.player.z = 562.0;
    e_mid.player.has_lantern_carried = false;
    e_mid.player.hands = HandItem::Hambat;
    e_mid.player.bulb_cnt = 2;
    e_mid.player.lantern_fuel = 4.0; // < LANTERN_GROUND_REFUEL_MIN_SECS (7.02s)
    e_mid.player.ground_lantern = Some(dst_ag_sim::arena::GroundLantern { x: -634.0, z: 562.0, lit: true });
    e_mid.player.update_lighting(&e_mid.arena, None);
    assert!(e_mid.action_mask().verb_ok[8], "Nearly-empty lit ground lantern must allow PickupLantern");
    assert!(!e_mid.action_mask().verb_ok[13], "Nearly-empty ground lantern (<7.02s) must mask RefuelLantern");
    e_mid.latency.push(e_mid.tick, PolicyAction::new(0, VerbAction::RefuelLantern), &mut e_mid.rng);
    e_mid.step_single_tick();
    assert_eq!(e_mid.player.bulb_cnt, 2, "RefuelLantern must be rejected below 1.5% burn margin");
    // Now start from above 1.5%, then drop remaining fuel mid-approach -> cancels without spending a bulb.
    e_mid.player.lantern_fuel = 10.0;
    e_mid.latency.push(e_mid.tick, PolicyAction::new(0, VerbAction::RefuelLantern), &mut e_mid.rng);
    e_mid.step_single_tick();
    e_mid.player.lantern_fuel = 0.05;
    for _ in 0..20 {
        e_mid.step_single_tick();
    }
    assert_eq!(e_mid.player.bulb_cnt, 2, "Refuel approach must cancel without spending a bulb if the ground lantern burns out mid-walk");
    assert!(!e_mid.player.ground_lantern.as_ref().unwrap().lit);

    // 8. Darkness emergency pickup must NOT preempt an imminent AG charge dodge!
    let mut e_dark_dodge = ArenaEnv::new(SimConfig { latency: LatencyConfig::zero(), spawn_spiders: false, ..SimConfig::default() }, 811);
    e_dark_dodge.shadow_pop_cd = 999.0;
    e_dark_dodge.arena.flowers.clear();
    e_dark_dodge.arena.flowers.push(dst_ag_sim::arena::FlowerLight::new_lit(903, -631.5, 562.0, 3.0, 90.0));
    e_dark_dodge.player.x = -636.0; // 4.5u from flower -> !in_light
    e_dark_dodge.player.z = 562.0;
    e_dark_dodge.player.has_lantern_carried = false;
    e_dark_dodge.player.hands = HandItem::Hambat;
    e_dark_dodge.player.set_torches(0, 0.0);
    e_dark_dodge.player.ground_lantern = Some(dst_ag_sim::arena::GroundLantern { x: -633.5, z: 562.0, lit: false }); // 2.0u from flower (visible!), 2.5u from Wilson
    e_dark_dodge.ag.x = -636.0;
    e_dark_dodge.ag.z = 570.0;
    e_dark_dodge.ag.state = AgState::Charge; // imminent charge!
    e_dark_dodge.ag.rot_rad = -std::f32::consts::FRAC_PI_2; // facing directly toward Wilson (-z)
    e_dark_dodge.player.update_lighting(&e_dark_dodge.arena, None);
    assert!(!e_dark_dodge.player.in_light && e_dark_dodge.player.can_see_point(&e_dark_dodge.arena, None, -633.5, 562.0));
    let mut bl_dd = dst_ag_sim::baseline::ScriptedBaseline::new();
    let (a_dd, tag_dd) = bl_dd.act(&e_dark_dodge.observe());
    assert_ne!(a_dd.verb, VerbAction::PickupLantern, "Darkness pickup must not preempt imminent charge dodge (tag={})", tag_dd);
    assert_ne!(a_dd.move_dir, 0, "Wilson must actively dodge imminent charge even in darkness (tag={})", tag_dd);

    // 9. In darkness with no torch/glowberry and no flower, an extinguished lantern lit by a ground
    //    torch just outside 3.2u pickup range must be approached (`run_to_lantern`) rather than
    //    walking toward a nonexistent flower!
    let mut e_dark_lan = ArenaEnv::new(SimConfig { latency: LatencyConfig::zero(), spawn_spiders: false, ..SimConfig::default() }, 812);
    e_dark_lan.shadow_pop_cd = 999.0;
    e_dark_lan.arena.flowers.clear();
    e_dark_lan.ag.x = -655.0;
    e_dark_lan.ag.z = 562.0;
    e_dark_lan.ag.state = AgState::Idle;
    e_dark_lan.player.x = -636.0;
    e_dark_lan.player.z = 562.0;
    e_dark_lan.player.has_lantern_carried = false;
    e_dark_lan.player.hands = HandItem::Hambat;
    e_dark_lan.player.set_torches(0, 0.0);
    e_dark_lan.player.glow_cnt = 0;
    e_dark_lan.player.bulb_cnt = 2;
    e_dark_lan.player.lantern_fuel = 0.0;
    e_dark_lan.player.ground_lantern = Some(dst_ag_sim::arena::GroundLantern { x: -632.0, z: 562.0, lit: false }); // 4.0u east
    e_dark_lan.arena.spawn_ground_torch(-630.5, 562.0, -630.5, 562.0, 50.0, 1.0, TORCH_SKILL_LIGHT_RADIUS);
    if let Some(gt) = e_dark_lan.arena.ground_torches.last_mut() {
        gt.x = -630.5;
        gt.z = 562.0;
        gt.y = 0.0;
    }
    e_dark_lan.player.update_lighting(&e_dark_lan.arena, None);
    assert!(!e_dark_lan.player.in_light && e_dark_lan.player.can_see_point(&e_dark_lan.arena, None, -632.0, 562.0));
    let mut bl_dl = dst_ag_sim::baseline::ScriptedBaseline::new();
    let (a_dl, tag_dl) = bl_dl.act(&e_dark_lan.observe());
    assert_eq!(tag_dl, "run_to_lantern", "Baseline must approach visible recoverable lantern in darkness");
    let (dx_dl, _) = PolicyAction::move_vec(a_dl.move_dir).expect("must move toward lantern");
    assert!(dx_dl > 0.5, "Baseline must move east toward the lit lantern (dx={})", dx_dl);
}

#[test]
fn truth_gate_23_flower_cave_fire_burnout_and_empty_hand_craft() {
    // 1. Burning AG (`MakeLargePropagator`, range 7u, heat 7.75/s) heats Flower A (capped at
    //    `FLOWER_CAVE_MAX_HEAT_PER_SEC` = 3.75/s, decay 0.5/s) past `FLOWER_CAVE_FLASHPOINT` (7.5)
    //    into a 7.5s smolder (`StartWildfire`) before igniting (`FLOWER_CAVE_BURN_SECS` = 20s).
    //    Flower B sits 8.0u from AG (strictly outside AG's 7.0u propagation range!) and 2.5u
    //    from Flower A (inside Flower A's 4.0u `MakeSmallPropagator` range), strictly isolating
    //    flower-to-flower spread. Standing <2.0u from a burning flower also deals unarmored fire DPS!
    let mut env = ArenaEnv::new(
        SimConfig {
            latency: LatencyConfig::zero(),
            spawn_spiders: false,
            ..SimConfig::default()
        },
        901,
    );
    env.shadow_pop_cd = 999.0;
    env.arena.flowers.clear();
    // AG at (-634, 557): Flower A at (-634, 562) (5.0u from AG), Flower B at (-634, 564.5)
    // (7.5u from AG > 7.0u, 2.5u from Flower A < 4.0u), Flower C far away at (-650, 562).
    env.arena.flowers.push(dst_ag_sim::arena::FlowerLight::new_lit(1, -634.0, 562.0, 8.19, 90.0));
    env.arena.flowers.push(dst_ag_sim::arena::FlowerLight::new_lit(2, -634.0, 564.5, 8.19, 90.0));
    env.arena.flowers.push(dst_ag_sim::arena::FlowerLight::new_lit(3, -650.0, 562.0, 8.19, 90.0));
    env.ag.x = -634.0;
    env.ag.z = 557.0;
    env.ag.state = AgState::StunLoop;
    env.ag.stun_target_ticks = 1800;
    env.ag.ignite();
    env.player.x = -650.0;
    env.player.z = 562.0;
    env.player.hands = HandItem::Hambat;

    // Step until Flower A starts smoldering: cold flower absorbs its full first pulse (native default
    // flashpoint=100 cap), then subsequent 0.5s updates reroll via outCubic (~2.58/s avg) -> 2..8s.
    let mut first_heat_seen = 0.0f32;
    let mut smolder_tick = None;
    for tk in 1..=240 {
        env.step_single_tick();
        if first_heat_seen == 0.0 && env.arena.flowers[0].heat > 0.0 {
            first_heat_seen = env.arena.flowers[0].heat;
        }
        if env.arena.flowers[0].smolder_rem > 0.0 {
            smolder_tick = Some(tk);
            break;
        }
    }
    assert!(
        first_heat_seen > 1.6,
        "Cold flower must absorb full initial AG pulse (~1.9u heat at 5u) before first Update rerolls cap (got {first_heat_seen:.2})"
    );
    let st = smolder_tick.expect("Burning AG must push Flower A into smolder within 8s");
    assert!(st >= 60, "Subsequent cubic heat cap must prevent <2s instant flashpoint (smoldered at tick {st})");
    assert_eq!(
        env.arena.flowers[0].state,
        dst_ag_sim::arena::FlowerLightState::On,
        "Smoldering flower must retain normal light and NOT burn/spread immediately"
    );
    assert_eq!(env.arena.flowers[1].heat, 0.0, "Flower B (>7u from AG) must receive zero heat from AG");
    // Extinguish AG immediately so Flower B can ONLY be heated by Flower A once Flower A finishes smoldering!
    env.ag.burn_rem = 0.0;

    // After 3s of smolder (90 ticks < 6s minimum on 2s SmolderUpdate ticks), Flower A is still smoldering.
    for _ in 0..90 {
        env.step_single_tick();
    }
    assert!(env.arena.flowers[0].smolder_rem > 0.0);
    assert_eq!(env.arena.flowers[0].state, dst_ag_sim::arena::FlowerLightState::On);
    assert_eq!(env.arena.flowers[1].heat, 0.0, "Smoldering Flower A must not spread heat before Ignite()");

    // Advance past remaining ~5.5s of smolder (180 ticks = 6.0s) -> Flower A ignites with ~20s burn timer
    // while PRESERVING its own 8.19u flower light until burnout (Klei MakeMediumBurnable separate fire FX)!
    for _ in 0..180 {
        env.step_single_tick();
    }
    assert!(env.arena.flowers[0].is_burning(), "Flower A must ignite after 2s-ticked smolder");
    assert_eq!(
        env.arena.flowers[0].state,
        dst_ag_sim::arena::FlowerLightState::On,
        "Igniting a lit flower must preserve its own On light cycle until burnout"
    );
    assert!(
        (env.arena.flowers[0].radius - 8.19).abs() < 0.05,
        "Burning lit flower must keep full 8.19u light radius until burnout (got {})",
        env.arena.flowers[0].radius
    );
    assert!(
        env.arena.flowers[0].burn_rem > 16.5,
        "Native MakeMediumBurnable burn time must be 20s (remaining={})",
        env.arena.flowers[0].burn_rem
    );

    // Moving-player pulse check on burning Flower A: step inside <2.0u right after a pulse and
    // leave before the next 0.5s pulse -> 0 exposure and 0 damage!
    while env.arena.flowers[0].prop_pulse_ticks != PROPAGATOR_PULSE_TICKS {
        env.step_single_tick();
    }
    let hp_move0 = env.player.hp;
    env.player.x = -634.0;
    env.player.z = 560.5;
    for _ in 0..12 {
        env.step_single_tick(); // 0.40s inside <2.0u between pulses
    }
    env.player.z = 559.0; // leave before the 15-tick pulse fires!
    for _ in 0..5 {
        env.step_single_tick();
    }
    assert!(!env.player.fire_taking_damage && (env.player.hp - hp_move0).abs() < 1e-4, "Moving through burning flower between 0.5s pulses must register 0 exposure/dmg");

    // Stationary within 1.5u (<2.0u MakeSmallPropagator damagerange) of burning Flower A (AG extinguished):
    // 3 warmup pulses (1.5s) + 4 damage pulses (2.0s @ 2.0 HP/pulse = 8.0 HP unarmored)!
    env.player.x = -634.0;
    env.player.z = 560.5;
    let hp_before = env.player.hp;
    let head_before = env.player.head_durability;
    for _ in 0..105 {
        env.step_single_tick(); // 3.5s: 3 warmup pulses + 4 damage pulses (~8 HP)
    }
    assert!(
        env.player.hp < hp_before - 5.5 && env.player.hp > hp_before - 10.5,
        "Burning flower within 2u must deal ~4 HP/s unarmored on 0.5s pulses after 1s warmup (hp {} -> {})",
        hp_before,
        env.player.hp
    );
    assert!(
        (env.player.head_durability - head_before).abs() < 1e-4,
        "Burning flower fire damage must bypass helmet armor"
    );
    // Step away 3.0u (>2.0u) for 1.0s (>0.5s FIRE_TIMEOUT) -> fire warmup resets; re-entering for 1.0s deals 0 dmg!
    let hp_after_retreat = env.player.hp;
    env.player.z = 559.0;
    for _ in 0..30 {
        env.step_single_tick();
    }
    assert!(!env.player.fire_taking_damage && env.player.fire_exposure_secs == 0.0, "1.0s break from burning flower must reset fire warmup");
    env.player.z = 560.5;
    for _ in 0..30 {
        env.step_single_tick();
    }
    assert!(
        (env.player.hp - hp_after_retreat).abs() < 1e-4,
        "Re-entering burning flower after 1.0s break must restart 1.0s warmup with 0 immediate dmg"
    );
    // Move Wilson back to safety and let 45s pass so Flower A ignites Flower B and both burn out to Burnt ashes.
    env.player.x = -650.0;
    env.player.z = 562.0;
    for _ in 0..1350 {
        env.step_single_tick();
    }
    assert_eq!(
        env.arena.flowers[0].state,
        dst_ag_sim::arena::FlowerLightState::Burnt,
        "Ignited Flower A must burn permanently to Burnt ashes"
    );
    assert_eq!(env.arena.flowers[0].radius, 0.0);
    assert_eq!(
        env.arena.flowers[1].state,
        dst_ag_sim::arena::FlowerLightState::Burnt,
        "Flower B (2.5u from Flower A, 7.5u from AG) must chain-ignite strictly from Flower A and burn to ashes"
    );
    assert_eq!(env.arena.flowers[1].radius, 0.0);
    assert_eq!(
        env.arena.flowers[2].state,
        dst_ag_sim::arena::FlowerLightState::On,
        "Distant Flower C outside fire propagation range must remain lit"
    );

    // Standing right on top of Burnt flowers with a lit lantern must NEVER recharge/relight them!
    env.player.x = -634.0;
    env.player.z = 562.0;
    env.player.hands = HandItem::Lantern;
    for _ in 0..90 {
        env.step_single_tick();
    }
    assert_eq!(env.arena.flowers[0].state, dst_ag_sim::arena::FlowerLightState::Burnt);
    assert_eq!(env.arena.flowers[0].radius, 0.0);

    // 1b. FXLevel 3 flame radius (`4.0u`, fire.lua:22) when the burning flower's own light is OFF:
    //     a Recharging burning flower still provides 4.0u ambient flame light (covers 3.5u, not 4.5u)
    //     and wakes a neighboring Charged flower 3.5u away!
    let mut e_dark_burn = ArenaEnv::new(
        SimConfig {
            latency: LatencyConfig::zero(),
            spawn_spiders: false,
            ..SimConfig::default()
        },
        904,
    );
    e_dark_burn.shadow_pop_cd = 999.0;
    e_dark_burn.ag.x = -655.0;
    e_dark_burn.ag.state = AgState::StunLoop;
    e_dark_burn.ag.stun_target_ticks = 900;
    e_dark_burn.player.x = -650.0;
    e_dark_burn.player.z = 562.0;
    e_dark_burn.player.hands = HandItem::Hambat;
    e_dark_burn.arena.flowers.clear();
    let mut f_burn = dst_ag_sim::arena::FlowerLight::new_lit(30, -634.0, 562.0, 8.19, 90.0);
    f_burn.state = dst_ag_sim::arena::FlowerLightState::Recharging;
    f_burn.state_timer = 100.0;
    f_burn.radius = 0.0;
    f_burn.burn_rem = 15.0;
    e_dark_burn.arena.flowers.push(f_burn);
    let mut f_charged = dst_ag_sim::arena::FlowerLight::new_lit(31, -630.5, 562.0, 8.19, 90.0); // 3.5u away (< 4.0u!)
    f_charged.state = dst_ag_sim::arena::FlowerLightState::Charged;
    f_charged.radius = 0.0;
    e_dark_burn.arena.flowers.push(f_charged);
    assert!(
        e_dark_burn.arena.max_ambient_light_at(-630.5, 562.0) > 0.4,
        "FXLevel 3 flame (r=4.0u) on dark burning flower must illuminate 3.5u away"
    );
    assert_eq!(
        e_dark_burn.arena.max_ambient_light_at(-629.5, 562.0),
        0.0,
        "FXLevel 3 flame (r=4.0u) must not illuminate 4.5u away"
    );
    e_dark_burn.step_single_tick();
    assert_eq!(
        e_dark_burn.arena.flowers[1].state,
        dst_ag_sim::arena::FlowerLightState::On,
        "Dark burning flower's 4.0u FXLevel 3 flame must wake a Charged flower 3.5u away"
    );

    // 1c. Burning-flower fire pulses also damage an extinguished AG within 2.0u (`propagator.lua:219-233`),
    //     and simultaneous heat sources stop adding heat immediately upon crossing flashpoint (`pauseheating`).
    let mut e_ag_fire = ArenaEnv::new(
        SimConfig {
            latency: LatencyConfig::zero(),
            spawn_spiders: false,
            ..SimConfig::default()
        },
        905,
    );
    e_ag_fire.shadow_pop_cd = 999.0;
    e_ag_fire.arena.flowers.clear();
    let mut fb1 = dst_ag_sim::arena::FlowerLight::new_lit(40, -634.0, 562.0, 8.19, 90.0);
    fb1.burn_rem = 15.0;
    fb1.prop_pulse_ticks = 1; // pulses on next tick!
    let mut fb2 = dst_ag_sim::arena::FlowerLight::new_lit(41, -634.0, 563.0, 8.19, 90.0);
    fb2.burn_rem = 15.0;
    fb2.prop_pulse_ticks = 1; // also pulses on next tick!
    let mut f_tgt = dst_ag_sim::arena::FlowerLight::new_lit(42, -634.0, 562.5, 8.19, 90.0);
    f_tgt.heat = FLOWER_CAVE_FLASHPOINT - 0.1; // 1st pulse pushes past 7.5; 2nd same-tick pulse MUST be rejected!
    f_tgt.prop_pulse_ticks = 15;
    e_ag_fire.arena.flowers.push(fb1);
    e_ag_fire.arena.flowers.push(fb2);
    e_ag_fire.arena.flowers.push(f_tgt);
    e_ag_fire.ag.x = -634.0;
    e_ag_fire.ag.z = 561.0; // 1.0u from fb1 (<2.0u), 2.0u from fb2 (not <2.0u)
    e_ag_fire.ag.state = AgState::StunLoop;
    e_ag_fire.ag.stun_target_ticks = 900;
    e_ag_fire.ag.burn_rem = 0.0;
    let mut sp_fire = Spider::spawn_with_period(43, -633.0, 561.0, SpiderTarget::None, 5.0); // 1.41u from fb1 (<2.0u), 2.24u from fb2 (>=2.0u)
    sp_fire.drop_rem = 0.0;
    let sp_hp0 = sp_fire.hp;
    e_ag_fire.spiders.push(sp_fire);
    let ag_hp0 = e_ag_fire.ag.hp;
    e_ag_fire.step_single_tick();
    assert!(e_ag_fire.arena.flowers[2].smolder_rem > 0.0, "Target flower must enter smolder on crossing flashpoint");
    assert!(
        e_ag_fire.arena.flowers[2].heat < FLOWER_CAVE_FLASHPOINT + 2.1,
        "pauseheating must reject the 2nd same-tick heat pulse after crossing flashpoint (heat={:.2})",
        e_ag_fire.arena.flowers[2].heat
    );
    // Step 3.5s (105 ticks) -> both AG and landed cave spider within 2.0u of fb1 take fire pulse dmg!
    for _ in 0..105 {
        e_ag_fire.step_single_tick();
    }
    assert!(
        e_ag_fire.ag.hp < ag_hp0 - 5.5 && e_ag_fire.ag.hp > ag_hp0 - 12.5,
        "Extinguished AG within 2.0u of a burning flower must take fire pulse damage (hp {} -> {})",
        ag_hp0,
        e_ag_fire.ag.hp
    );
    assert!(
        e_ag_fire.spiders[0].hp < sp_hp0 - 5.5 && e_ag_fire.spiders[0].hp > sp_hp0 - 12.5,
        "Landed cave spider within 2.0u of a burning flower must take fire pulse damage (hp {} -> {})",
        sp_hp0,
        e_ag_fire.spiders[0].hp
    );

    // 2. Clustered heat accelerates `Burnable:SmolderUpdate` (nearbyheat within 12u > 20 -> up to 2.2x).
    let mut e_cluster = ArenaEnv::new(
        SimConfig {
            latency: LatencyConfig::zero(),
            spawn_spiders: false,
            ..SimConfig::default()
        },
        903,
    );
    e_cluster.shadow_pop_cd = 999.0;
    e_cluster.ag.x = -655.0;
    e_cluster.ag.state = AgState::StunLoop;
    e_cluster.ag.stun_target_ticks = 900;
    e_cluster.arena.flowers.clear();
    // Isolated smoldering flower at (-620, 562) vs 6-flower hot cluster at (-634, 562) (nearby_heat ~ 48 > 20).
    // Give both the same initial 2.0s SmolderUpdate phase so we strictly isolate nearby-heat acceleration.
    let mut iso = dst_ag_sim::arena::FlowerLight::new_lit(10, -620.0, 562.0, 8.19, 90.0);
    iso.heat = 8.0;
    iso.smolder_rem = FLOWER_CAVE_SMOLDER_SECS;
    iso.smolder_tick_rem = FLOWER_CAVE_SMOLDER_TICK_SECS;
    e_cluster.arena.flowers.push(iso);
    for idx in 0..6u32 {
        let mut cf = dst_ag_sim::arena::FlowerLight::new_lit(20 + idx, -634.0 + (idx as f32) * 0.5, 562.0, 8.19, 90.0);
        cf.heat = 8.0;
        cf.smolder_rem = FLOWER_CAVE_SMOLDER_SECS;
        cf.smolder_tick_rem = FLOWER_CAVE_SMOLDER_TICK_SECS;
        e_cluster.arena.flowers.push(cf);
    }
    let mut iso_ign_tick = None;
    let mut clus_ign_tick = None;
    for tk in 1..=260 {
        e_cluster.step_single_tick();
        if iso_ign_tick.is_none() && e_cluster.arena.flowers[0].is_burning() {
            iso_ign_tick = Some(tk);
        }
        if clus_ign_tick.is_none() && e_cluster.arena.flowers[1].is_burning() {
            clus_ign_tick = Some(tk);
        }
    }
    let it = iso_ign_tick.expect("Isolated smoldering flower must ignite");
    let ct = clus_ign_tick.expect("Clustered smoldering flower must ignite");
    assert!(
        ct + 20 < it,
        "Hot flower cluster must ignite significantly faster than isolated flower (cluster={ct}, isolated={it})"
    );

    // 3. Empty HANDS: vanilla DST auto-equips a newly crafted torch directly into HANDS.
    let mut e_craft = ArenaEnv::new(
        SimConfig {
            latency: LatencyConfig::zero(),
            spawn_spiders: false,
            ..SimConfig::default()
        },
        902,
    );
    e_craft.shadow_pop_cd = 999.0;
    e_craft.ag.x = -655.0;
    e_craft.ag.state = AgState::StunLoop;
    e_craft.ag.stun_target_ticks = 900;
    e_craft.player.hands = HandItem::None;
    let tc0 = e_craft.player.torch_cnt();
    e_craft.step(PolicyAction::new(0, VerbAction::CraftTorch));
    for _ in 0..15 {
        e_craft.step(PolicyAction::new(0, VerbAction::None));
    }
    assert_eq!(e_craft.player.hands, HandItem::Torch, "CraftTorch into empty HANDS must auto-equip");
    assert_eq!(e_craft.player.torch_cnt(), tc0 + 1);
}

#[test]
fn truth_gate_24_rev10_stun_pst_ram_and_miniquake_debris() {
    // 1. Phase 2 StunPst exit: when ram-eligible (not close to pillar, rammed_cd <= 0, not
    //    blocked by has_rammed melee range), Klei's ChaseAndRam preempts shouldjumpattack ->
    //    transitions directly into PawLoop rather than JumpAtkPre (0/204 in run-01..10.jsonl).
    let mut e = ArenaEnv::new(
        SimConfig {
            latency: LatencyConfig::zero(),
            spawn_spiders: false,
            ..SimConfig::default()
        },
        1001,
    );
    e.shadow_pop_cd = 999.0;
    e.ag.phase2 = true;
    e.ag.hp = 5000.0;
    e.ag.x = -634.0;
    e.ag.z = 562.0;
    e.ag.state = AgState::StunPst;
    e.ag.state_ticks = AG_STUN_PST_TICKS - 1;
    e.ag.rammed_cd = 0.0;
    e.ag.leap_cd = 0.0;
    e.ag.has_rammed = false;
    e.player.x = -634.0;
    e.player.z = 552.0; // 10u away, clear line of sight (would leap if Walk ran first!)
    e.step_single_tick();
    assert_eq!(
        e.ag.state,
        AgState::PawLoop,
        "Phase 2 StunPst exit with ram available must preempt directly into PawLoop, not JumpAtkPre"
    );

    // 2. When AG IS close to a pillar or rammed_cd > 0, StunPst exits to Walk so JumpAtkPre still fires!
    let mut e_leap = ArenaEnv::new(
        SimConfig {
            latency: LatencyConfig::zero(),
            spawn_spiders: false,
            ..SimConfig::default()
        },
        1002,
    );
    e_leap.shadow_pop_cd = 999.0;
    e_leap.ag.phase2 = true;
    e_leap.ag.hp = 5000.0;
    e_leap.ag.x = -634.0;
    e_leap.ag.z = 562.0;
    e_leap.ag.state = AgState::StunPst;
    e_leap.ag.state_ticks = AG_STUN_PST_TICKS - 1;
    e_leap.ag.rammed_cd = 2.0;
    e_leap.ag.leap_cd = 0.0;
    e_leap.ag.has_rammed = false;
    e_leap.player.x = -634.0;
    e_leap.player.z = 552.0;
    e_leap.step_single_tick();
    assert_eq!(e_leap.ag.state, AgState::Walk);
    e_leap.step_single_tick();
    assert_eq!(
        e_leap.ag.state,
        AgState::JumpAtkPre,
        "Phase 2 leap must still trigger normally from Walk when ram is unavailable"
    );

    // 3. Permanent pillar slam schedules 20 ms_miniquake falling debris (quaker.lua: 20 raw = 4 HP armored within 2.0u).
    let mut e_mq = ArenaEnv::new(
        SimConfig {
            latency: LatencyConfig::zero(),
            spawn_spiders: false,
            ..SimConfig::default()
        },
        1003,
    );
    e_mq.shadow_pop_cd = 999.0;
    // Place Wilson right at (-634, 562) and manually trigger a deterministic miniquake impact at his feet.
    e_mq.player.x = -634.0;
    e_mq.player.z = 562.0;
    e_mq.ag.x = -655.0;
    e_mq.ag.state = AgState::StunLoop;
    e_mq.ag.stun_target_ticks = 900;
    e_mq.arena.pending_miniquake.push((0.02, -633.0, 562.0)); // 1.0u <= 2.0u -> hits Wilson!
    e_mq.arena.pending_miniquake.push((0.02, -631.5, 562.0)); // 2.5u > 2.0u -> misses Wilson!
    let hp0 = e_mq.player.hp;
    let hits0 = e_mq.cavein_hits_taken;
    e_mq.step_single_tick();
    assert!(
        (hp0 - e_mq.player.hp - 4.0).abs() < 0.05,
        "ms_miniquake debris within 2.0u must deal 20 raw (4.0 HP armored), got hp {} -> {}",
        hp0,
        e_mq.player.hp
    );
    assert_eq!(e_mq.cavein_hits_taken, hits0 + 1);

    // Verify permanent pillar slam itself schedules ~20 miniquake debris items.
    let mut rng = Rng::seed(1004);
    e_mq.arena.pending_miniquake.clear();
    e_mq.arena.schedule_miniquake_debris(-634.0, 562.0, &mut rng);
    assert_eq!(
        e_mq.arena.pending_miniquake.len(),
        MINIQUAKE_DEBRIS_COUNT as usize,
        "ms_miniquake must schedule 20 falling debris items"
    );
}

#[test]
fn truth_gate_25_rev11_tapered_world7_and_procedural_arenas() {
    // 1. Deterministic Day 9.74 World 7 tapered footprint reproduces Trial #15's south-notch cliff
    //    at (-638.5, 539.2): West ray (idx 4) is blocked (~0.0), East ray (idx 0) is open (>0.75),
    //    and walking West stops cleanly at x >= -638.5 instead of sliding through fake rectangle floor.
    let mut e = ArenaEnv::new(
        SimConfig {
            latency: LatencyConfig::zero(),
            spawn_spiders: false,
            randomize: false,
            ..SimConfig::default()
        },
        1101,
    );
    assert!(e.arena.is_passable(-638.5, 539.2));
    assert!(!e.arena.is_passable(-639.0, 539.2));
    let clr = e.arena.clearance_8dir(-638.5, 539.2);
    assert!(
        clr[4] <= 0.02,
        "West clearance at World 7 south-notch (-638.5, 539.2) must be ~0, got {}",
        clr[4]
    );
    assert!(
        clr[0] > 0.75,
        "East clearance at (-638.5, 539.2) must remain open, got {}",
        clr[0]
    );
    e.shadow_pop_cd = 999.0;
    e.player.x = -638.5;
    e.player.z = 539.2;
    e.ag.x = -620.0;
    e.ag.z = 574.0;
    e.ag.state = AgState::StunLoop;
    e.ag.stun_target_ticks = 900;
    e.step(PolicyAction::new(9, VerbAction::None)); // move=9 = pure West (-X)
    assert!(
        e.player.x >= -638.51,
        "Wilson must stop at World 7 south-notch cliff, got x={}",
        e.player.x
    );
    assert!(
        e.player.vx.hypot(e.player.vz) < 0.2,
        "Pushing straight into West cliff must yield ~0 velocity"
    );

    // 2. Procedural randomized arenas vary island geometry, flower counts (3..=10), entry sides,
    //    tight cliffs behind pillars, and solid perimeter blockers reflected in clearance_8dir!
    let mut saw_sparse_flowers = false;
    let mut saw_blockers = false;
    let mut saw_tight_pillar_cliff = false;
    let mut entry_quadrants = [false; 4];
    for s in 2000u64..2060 {
        let env = ArenaEnv::new(
            SimConfig {
                latency: LatencyConfig::zero(),
                randomize: true,
                ..SimConfig::default()
            },
            s,
        );
        assert!(env.arena.is_passable(env.player.x, env.player.z));
        assert!(
            (3..=10).contains(&env.arena.flowers.len()),
            "Procedural flower count must be in 3..=10, got {}",
            env.arena.flowers.len()
        );
        if env.arena.flowers.len() <= 5 {
            saw_sparse_flowers = true;
        }
        if !env.arena.blockers.is_empty() {
            saw_blockers = true;
            // Verify blocker clips clearance_8dir ray aimed straight at it!
            let (bx, bz, br) = env.arena.blockers[0];
            let test_x = bx - (br + WILSON_PHYSICS_RADIUS + 3.0);
            if env.arena.is_passable(test_x, bz) {
                let d_east = env.arena.clearance_along(test_x, bz, 1.0, 0.0, 20.0);
                assert!(
                    d_east <= 3.15,
                    "East ray must clip perimeter blocker at <=3.15u, got {}",
                    d_east
                );
            }
        }
        for p in env.arena.pillars.iter().filter(|p| p.permanent) {
            let odx = p.x - env.arena.center_x;
            let odz = p.z - env.arena.center_z;
            let olen = odx.hypot(odz).max(1.0);
            let behind_x = p.x + (odx / olen) * 3.5;
            let behind_z = p.z + (odz / olen) * 3.5;
            if !env.arena.is_passable(behind_x, behind_z) {
                saw_tight_pillar_cliff = true;
            }
        }
        let dx = env.player.x - env.arena.center_x;
        let dz = env.player.z - env.arena.center_z;
        if dz < -8.0 {
            entry_quadrants[0] = true;
        } else if dz > 8.0 {
            entry_quadrants[1] = true;
        } else if dx < -8.0 {
            entry_quadrants[2] = true;
        } else if dx > 8.0 {
            entry_quadrants[3] = true;
        }
    }
    assert!(saw_sparse_flowers, "Procedural generator must produce sparse/dark flower arenas");
    assert!(saw_blockers, "Procedural generator must produce solid perimeter blockers");
    assert!(saw_tight_pillar_cliff, "Procedural generator must produce tight cliffs behind pillars");
    assert!(
        entry_quadrants.iter().all(|&q| q),
        "Procedural generator must randomize connector entry across all 4 cardinal sides: {:?}",
        entry_quadrants
    );
}

#[test]
fn truth_gate_26_rev12_tentacle_bait_despawn() {
    // Verify exact Klei SGbigshadowtentacle.lua bait-despawn timing:
    // 1. Unbaited Active tentacle stays alive for ~30s (still Active after 25s).
    let mut t_idle = dst_ag_sim::shadows::Tentacle::spawn_blood_puddle(1, 0.0, 0.0);
    t_idle.state = dst_ag_sim::shadows::TentacleState::Active;
    for _ in 0..(25 * 30) {
        assert_eq!(t_idle.tick(DT, 10.0, 0.0), None);
    }
    assert_eq!(
        t_idle.state,
        dst_ag_sim::shadows::TentacleState::Active,
        "Unbaited tentacle must remain Active at 25s"
    );

    // 2. Baiting Active tentacle at 3.8u triggers AtkPre (0.95s), then stepping out to 7.0u
    // takes 0 damage and despawns via attack_post (atk_pst 2.10s) in ~7.1s total!
    let mut t_bait = dst_ag_sim::shadows::Tentacle::spawn_blood_puddle(2, 0.0, 0.0);
    t_bait.state = dst_ag_sim::shadows::TentacleState::Active;
    assert_eq!(t_bait.tick(DT, 3.8, 0.0), None);
    assert_eq!(
        t_bait.state,
        dst_ag_sim::shadows::TentacleState::AtkPre,
        "Dipping inside 4.0u must trigger AtkPre"
    );
    let mut despawn_tick = None;
    let mut expired_tick = None;
    for tk in 1..=250u32 {
        // Wilson immediately steps out past 6.0u after baiting -> 0 damage taken!
        assert_eq!(t_bait.tick(DT, 7.0, 0.0), None, "Stepping past 6.0u after bait must take 0 damage!");
        if despawn_tick.is_none() && t_bait.state == dst_ag_sim::shadows::TentacleState::Despawn {
            despawn_tick = Some(tk);
        }
        if expired_tick.is_none() && t_bait.expired() {
            expired_tick = Some(tk);
            break;
        }
    }
    let dt_enter = despawn_tick.expect("Baited tentacle must enter Despawn (atk_pst) after atk_loop+atk_idle!");
    let dt_exp = expired_tick.expect("Baited tentacle must expire cleanly within ~7.1s!");
    assert!(
        (140..=160).contains(&dt_enter),
        "atk_pre (0.95s) + atk_loop/idle (4.00s) -> Despawn must occur near tick 149 (~4.95s), got {dt_enter}"
    );
    assert!(
        (205..=225).contains(&dt_exp),
        "Full baited despawn (incl. 2.10s atk_pst) must finish near tick 212 (~7.05s), got {dt_exp}"
    );
}

#[test]
fn truth_gate_27_rev13_proper_kit_15hz_and_spawn_wakeup() {
    use dst_ag_sim::ffi::*;

    // 1. Legacy Day 9.74 defaults remain 100% backward-compatible (OBS_SCHEMA_HASH unchanged!).
    assert_eq!(obs_schema_hash(), PINNED_OBS_SCHEMA_HASH);
    assert_eq!(engine_fingerprint(), PINNED_ENGINE_FINGERPRINT);
    let legacy = ArenaEnv::new(SimConfig::default(), 1301);
    assert!((legacy.player.hambat_freshness - 0.387).abs() < 1e-4);
    assert_eq!(legacy.player.blue_cnt, 3);
    assert_eq!(legacy.config.effective_ticks_per_step(), 3);
    assert_eq!(legacy.ag.state, AgState::Walk);
    assert_eq!(legacy.ag.target, AgTarget::Wilson);

    // 2. Proper Kit deterministic (fresh Ham Bat 1.0 -> 59.5 dmg, 10 blue caps) & randomized (0.85..1.0, 6..14).
    let pk_det_cfg = SimConfig::proper_kit_15hz(false);
    let mut pk_det = ArenaEnv::new(pk_det_cfg.clone(), 1302);
    pk_det.player.hands = HandItem::Hambat;
    assert!((pk_det.player.hambat_freshness - 1.0).abs() < 1e-6);
    assert!((pk_det.player.weapon_damage() - HAMBAT_BASE_DAMAGE).abs() < 1e-4);
    assert_eq!(pk_det.player.blue_cnt, 10);
    assert_eq!(pk_det.config.effective_ticks_per_step(), 2);
    assert_eq!(pk_det.ag.state, AgState::Idle);
    assert_eq!(pk_det.ag.target, AgTarget::None);
    assert!(pk_det.ag.wake_taunt_pending);

    let pk_rand_cfg = SimConfig::proper_kit_15hz(true);
    let mut min_fresh = 1.0f32;
    let mut max_fresh = 0.0f32;
    let mut min_blues = u32::MAX;
    let mut max_blues = 0u32;
    let mut min_wake = u32::MAX;
    let mut max_wake = 0u32;
    for s in 1310..1410u64 {
        let e = ArenaEnv::new(pk_rand_cfg.clone(), s);
        assert!(
            (0.85..=1.0).contains(&e.player.hambat_freshness),
            "Proper-kit randomized freshness out of [0.85, 1.0]: {}",
            e.player.hambat_freshness
        );
        assert!(
            (6..=14).contains(&e.player.blue_cnt),
            "Proper-kit randomized blue_cnt out of 6..=14: {}",
            e.player.blue_cnt
        );
        assert!(
            (AG_WAKE_IDLE_MIN_TICKS..=AG_WAKE_IDLE_MAX_TICKS).contains(&e.ag.wake_idle_rem_ticks),
            "Randomized wake_idle_rem_ticks out of bounds: {}",
            e.ag.wake_idle_rem_ticks
        );
        min_fresh = min_fresh.min(e.player.hambat_freshness);
        max_fresh = max_fresh.max(e.player.hambat_freshness);
        min_blues = min_blues.min(e.player.blue_cnt);
        max_blues = max_blues.max(e.player.blue_cnt);
        min_wake = min_wake.min(e.ag.wake_idle_rem_ticks);
        max_wake = max_wake.max(e.ag.wake_idle_rem_ticks);
    }
    assert!(min_fresh < 0.89 && max_fresh > 0.96, "Expected freshness spread across [0.85, 1.0], got [{min_fresh}, {max_fresh}]");
    assert!(min_blues <= 7 && max_blues >= 13, "Expected blue_cnt spread across 6..=14, got [{min_blues}, {max_blues}]");
    assert!(min_wake <= 35 && max_wake >= 75, "Expected wake delay spread across 24..=90, got [{min_wake}, {max_wake}]");

    // 3. Native-Lua 15 Hz (ticks_per_step = 2): step() == 2 * step_single_tick(), wall-clock timeouts & step penalty scale.
    let mut cfg15 = SimConfig::proper_kit_15hz(false);
    cfg15.latency = LatencyConfig::fixed_ms(100.0);
    let mut e15_a = ArenaEnv::new(cfg15.clone(), 1320);
    let mut e15_b = ArenaEnv::new(cfg15.clone(), 1320);
    for i in 0..45u32 {
        let act = PolicyAction::new(((i % 16) + 1) as u8, VerbAction::None);
        let r = e15_a.step(act);
        assert_eq!(e15_a.tick, ((i + 1) * 2) as u64);
        if i == 0 {
            assert!((r.reward - (-0.0005 * (2.0 / 3.0))).abs() < 1e-6);
        }
        e15_b.latency.push(e15_b.tick, act, &mut e15_b.rng);
        for _ in 0..2 {
            e15_b.step_single_tick();
        }
        assert_eq!(e15_a.state_hash(), e15_b.state_hash(), "15 Hz tick/step mismatch at step {i}");
    }
    let mut to15_cfg = cfg15.clone();
    to15_cfg.max_ticks = 6;
    let mut to15 = ArenaEnv::new(to15_cfg, 1321);
    assert!(!to15.step(PolicyAction::HOLD).done);
    assert!(!to15.step(PolicyAction::HOLD).done);
    let r3 = to15.step(PolicyAction::HOLD);
    assert!(r3.done && r3.outcome == Outcome::Timeout && to15.tick == 6);

    // 4. rev 13 AG opening `Idle -> Taunt` (~3.0s patient hold vs immediate <= 14.0u approach).
    // 4a. Patient HOLD at World 7 start (dist = 18.16u > 14.0u):
    //     Idle for 50 ticks (1.67s), Taunt for 40 ticks (1.33s), Walk/PawLoop only after ~3.0s!
    let mut hold_cfg = SimConfig::proper_kit_15hz(false);
    hold_cfg.latency = LatencyConfig::zero();
    hold_cfg.spawn_spiders = false;
    let mut e_hold = ArenaEnv::new(hold_cfg.clone(), 1330);
    e_hold.shadow_pop_cd = 999.0;
    assert_eq!(e_hold.ag.state, AgState::Idle);
    for tk in 1..=AG_WAKE_IDLE_DEFAULT_TICKS {
        e_hold.step_single_tick();
        assert_eq!(e_hold.ag.state, AgState::Idle, "AG must stay Idle during hold tick {tk}");
    }
    e_hold.step_single_tick(); // tick 51 -> enters Taunt!
    assert_eq!(e_hold.ag.state, AgState::Taunt, "AG must enter Taunt on wake-up");
    assert!(!e_hold.ag.wake_taunt_pending);
    assert_eq!(e_hold.ag.target, AgTarget::Wilson);
    for tk in 1..AG_TAUNT_TICKS {
        e_hold.step_single_tick();
        assert_eq!(e_hold.ag.state, AgState::Taunt, "AG must stay in Taunt for full 40t (tick {tk})");
    }
    e_hold.step_single_tick(); // finishes Taunt -> Walk
    assert_eq!(e_hold.ag.state, AgState::Walk);
    e_hold.step_single_tick(); // Walk -> PawLoop
    assert_eq!(e_hold.ag.state, AgState::PawLoop, "AG must begin PawLoop cleanly after Idle->Taunt wake-up");

    // 4b. Walking straight North toward AG from 18.16u wakes AG into Taunt right at <= 14.0u (< tick 50)!
    let mut e_walk = ArenaEnv::new(hold_cfg.clone(), 1331);
    e_walk.shadow_pop_cd = 999.0;
    let mut wake_tick = None;
    let mut wake_dist = 0.0f32;
    for step_i in 0..30u32 {
        // move_dir = 5 is pure North (+Z)
        e_walk.step(PolicyAction::new(5, VerbAction::None));
        if wake_tick.is_none() && e_walk.ag.state == AgState::Taunt {
            wake_tick = Some(e_walk.tick);
            wake_dist = ((e_walk.ag.x - e_walk.player.x).powi(2) + (e_walk.ag.z - e_walk.player.z).powi(2)).sqrt();
            break;
        }
        assert_eq!(e_walk.ag.state, AgState::Idle, "AG must remain Idle until Wilson reaches <= 14.0u (step {step_i})");
    }
    let wt = wake_tick.expect("Walking North toward AG must trigger Idle->Taunt wake-up");
    assert!(wt < AG_WAKE_IDLE_DEFAULT_TICKS as u64, "Approaching <= 14.0u must wake AG before 50-tick hold timer (wt={wt})");
    assert!(wake_dist <= AG_WAKE_AGGRO_DIST + 0.05 && wake_dist >= AG_WAKE_AGGRO_DIST - 0.6, "Expected wake near 14.0u, got {wake_dist:.2}u");

    // 5. state_hash sensitivity + FFI CSimConfig validation & 15 Hz multithread determinism.
    let h_leg = legacy.state_hash();
    let mut c_tps2 = SimConfig::default();
    c_tps2.ticks_per_step = 2;
    assert_ne!(h_leg, ArenaEnv::new(c_tps2, 1301).state_hash(), "state_hash must cover ticks_per_step");
    let mut c_wk = SimConfig::default();
    c_wk.spawn_idle_wakeup = true;
    assert_ne!(h_leg, ArenaEnv::new(c_wk, 1301).state_hash(), "state_hash must cover spawn_idle_wakeup");

    assert_eq!(std::mem::size_of::<CSimConfig>(), 48);
    let mut bad_tps = CSimConfig::default();
    bad_tps.ticks_per_step = 7;
    assert!(bad_tps.to_sim_config().is_err());
    let mut bad_hb = CSimConfig::default();
    bad_hb.start_hambat_freshness = 1.5;
    assert!(bad_hb.to_sim_config().is_err());
    let mut bad_bc = CSimConfig::default();
    bad_bc.start_bluecaps = 65;
    assert!(bad_bc.to_sim_config().is_err());

    let c_pk = CSimConfig {
        randomize: 1,
        ticks_per_step: 2,
        spawn_idle_wakeup: 1,
        rtt_mean_ms: 105.0,
        rtt_jitter_ms: 35.0,
        rtt_min_ms: 50.0,
        rtt_max_ms: 165.0,
        start_hambat_freshness: 1.0,
        start_bluecaps: 10,
        ..CSimConfig::default()
    };
    let mut v1 = VecEnv::new(8, 1, c_pk).expect("1t proper-kit 15 Hz VecEnv");
    let mut v4 = VecEnv::new(8, 4, c_pk).expect("4t proper-kit 15 Hz VecEnv");
    let seeds: Vec<u64> = (1400..1408).collect();
    let mut o1 = vec![0.0f32; 8 * OBS_DIM];
    let mut o4 = vec![0.0f32; 8 * OBS_DIM];
    let mut mm1 = vec![0u8; 8 * MOVE_ACTIONS];
    let mut mm4 = vec![0u8; 8 * MOVE_ACTIONS];
    let mut vm1 = vec![0u8; 8 * VERB_ACTIONS];
    let mut vm4 = vec![0u8; 8 * VERB_ACTIONS];
    unsafe {
        v1.reset_raw(seeds.as_ptr(), o1.as_mut_ptr(), std::ptr::null_mut(), mm1.as_mut_ptr(), vm1.as_mut_ptr()).unwrap();
        v4.reset_raw(seeds.as_ptr(), o4.as_mut_ptr(), std::ptr::null_mut(), mm4.as_mut_ptr(), vm4.as_mut_ptr()).unwrap();
    }
    assert_eq!(o1, o4, "1t vs 4t proper-kit 15 Hz reset obs must be bit-identical");
    for i in 0..8 {
        let fresh = o1[i * OBS_DIM + 14];
        let blues = (o1[i * OBS_DIM + 20] * 5.0).round() as u32;
        assert!((0.85..=1.0).contains(&fresh), "env {i} freshness={fresh}");
        assert!((6..=14).contains(&blues), "env {i} blues={blues}");
        assert!(o1[i * OBS_DIM + 45] > 0.5, "env {i} AG must spawn Idle");
    }
}

#[test]
fn truth_gate_28_rev14_wormlight_diverse_loadouts_and_walledgarden() {
    use dst_ag_sim::ffi::*;

    assert_eq!(obs_schema_hash(), PINNED_OBS_SCHEMA_HASH);
    assert_eq!(engine_fingerprint(), PINNED_ENGINE_FINGERPRINT);
    assert_eq!(std::mem::size_of::<CSimConfig>(), 48);
    assert_eq!(std::mem::size_of::<CEpisodeStats>(), 136);
    assert_eq!(FFI_ABI_VERSION, 3);

    // 1. Greater Glowberry (`wormlight`): 240s duration, +11 HP, +25 hun, -10 san,
    //    linear radius 3.0 * (rem / 240) -> >= 1.95u clear vision for 84s (vs 21s lesser).
    let mut cfg_g = SimConfig::default();
    cfg_g.latency = LatencyConfig::zero();
    cfg_g.spawn_spiders = false;
    cfg_g.kit.glow_kind = GlowKind::Greater;
    cfg_g.kit.glow_cnt = 2;
    cfg_g.kit.hp = 100.0;
    cfg_g.kit.hunger = 100.0;
    cfg_g.kit.sanity = 100.0;
    let mut eg = ArenaEnv::new(cfg_g, 1401);
    eg.arena.flowers.clear();
    eg.shadow_pop_cd = 999.0;
    eg.player.hands = HandItem::Hambat;
    eg.ag.state = AgState::StunLoop;
    eg.ag.stun_target_ticks = 9000;
    eg.step(PolicyAction::new(0, VerbAction::EatGlowberry));
    for _ in 0..30 {
        eg.step_single_tick();
        if eg.player.glow_rem > 0.0 {
            break;
        }
    }
    assert!(
        (eg.player.glow_rem - WORMLIGHT_GREATER_DURATION_SECS).abs() < 0.2,
        "Greater glowberry must grant 240s light, got {}",
        eg.player.glow_rem
    );
    assert!((eg.player.hp - 111.0).abs() < 0.2, "Greater glowberry must heal +11 HP, got {}", eg.player.hp);
    assert!(eg.player.hunger > 124.0, "Greater glowberry must restore +25 hunger, got {}", eg.player.hunger);
    assert!(eg.player.sanity < 91.0, "Greater glowberry must cost -10 sanity, got {}", eg.player.sanity);
    let obs_g = eg.observe();
    assert!((obs_g[10] - 4.0).abs() < 0.02, "obs[10] must encode 240s/60s = 4.0, got {}", obs_g[10]);
    // At t=80s elapsed (rem=160s): radius = 3.0 * 160/240 = 2.0u >= 1.95u -> clear vision!
    eg.player.glow_rem = 160.0;
    assert!(
        eg.player.can_see_point(&eg.arena, None, eg.player.x + 15.0, eg.player.z),
        "Greater glowberry must retain clear combat vision at 80s elapsed (rem=160s)"
    );
    // At t=90s elapsed (rem=150s): radius = 3.0 * 150/240 = 1.875u < 1.95u -> pinhole-blinded!
    eg.player.glow_rem = 150.0;
    assert!(
        !eg.player.can_see_point(&eg.arena, None, eg.player.x + 15.0, eg.player.z),
        "Greater glowberry must pinhole-blind at 90s elapsed (rem=150s)"
    );

    // 2. Lesser Glowberry (`wormlight_lesser`): 60s duration, +3 HP, 21s clear vision.
    let mut cfg_l = SimConfig::default();
    cfg_l.latency = LatencyConfig::zero();
    cfg_l.spawn_spiders = false;
    cfg_l.kit.hp = 100.0;
    let mut el = ArenaEnv::new(cfg_l, 1402);
    el.arena.flowers.clear();
    el.shadow_pop_cd = 999.0;
    el.player.hands = HandItem::Hambat;
    el.ag.state = AgState::StunLoop;
    el.ag.stun_target_ticks = 9000;
    el.step(PolicyAction::new(0, VerbAction::EatGlowberry));
    for _ in 0..30 {
        el.step_single_tick();
        if el.player.glow_rem > 0.0 {
            break;
        }
    }
    assert!((el.player.glow_rem - GLOWBERRY_DURATION_SECS).abs() < 0.2);
    assert!((el.player.hp - 103.0).abs() < 0.2, "Lesser glowberry must heal +3 HP, got {}", el.player.hp);

    // 3. RuinsBat (59.5 dmg, 200 uses, 1.10x speed = 6.6 u/s) + ThuleciteFull (90% abs, 2100 dur, +3.33/min san) + Pierogi (+40 HP, +5 san).
    let mut cfg_r3 = SimConfig::default();
    cfg_r3.latency = LatencyConfig::zero();
    cfg_r3.spawn_spiders = false;
    cfg_r3.loadout_preset = 3;
    let mut er3 = ArenaEnv::new(cfg_r3, 1403);
    er3.shadow_pop_cd = 999.0;
    er3.ag.state = AgState::StunLoop;
    er3.ag.stun_target_ticks = 9000;
    er3.player.hands = HandItem::Hambat;
    assert_eq!(er3.player.melee_kind, MeleeKind::RuinsBat);
    assert!((er3.player.weapon_damage() - RUINS_BAT_DAMAGE).abs() < 1e-4);
    assert!((er3.player.move_speed() - WILSON_MOVE_SPEED * RUINS_BAT_SPEED_MULT).abs() < 1e-4);
    assert_eq!(er3.player.armor_tier, ArmorTier::ThuleciteFull);
    assert!((er3.player.head_durability - THULECITE_FULL_DURABILITY).abs() < 1e-3);
    // Walk North for 10 ticks with RuinsBat -> 6.6 u/s * (10/30) = 2.20u!
    let z0 = er3.player.z;
    er3.player.move_dir = 5;
    er3.player.moving = true;
    for _ in 0..10 {
        er3.step_single_tick();
    }
    assert!(
        ((er3.player.z - z0) - 2.20).abs() < 0.05,
        "RuinsBat 1.10x speed must move ~2.20u in 10 ticks, moved {:.3}u",
        er3.player.z - z0
    );
    // 100 raw dmg through 90% ThuleciteFull deals 10 HP and wears 90 durability.
    let hp_pre = er3.player.hp;
    let dur_pre = er3.player.head_durability;
    let dmg_taken = er3.player.apply_damage(100.0);
    assert!((dmg_taken - 10.0).abs() < 1e-4);
    assert!((hp_pre - er3.player.hp - 10.0).abs() < 1e-4);
    assert!((dur_pre - er3.player.head_durability - 90.0).abs() < 1e-4);
    // Pierogi heals +40 HP and +5 sanity.
    er3.player.flinch_rem = 0.0;
    er3.player.hp = 80.0;
    er3.player.sanity = 60.0;
    er3.player.eat_kind = Some(dst_ag_sim::player::EatKind::Bluecap);
    er3.player.eat_rem = DT * 0.5;
    er3.step_single_tick();
    assert!((er3.player.hp - 120.0).abs() < 0.2, "Pierogi must heal +40 HP, got {}", er3.player.hp);
    assert!(er3.player.sanity > 64.5, "Pierogi must restore +5 sanity, got {}", er3.player.sanity);
    // Breaking ThuleciteFull with 1 spare footballhat downgrades cleanly to 80%/315 Footballhat.
    er3.player.head_durability = 50.0;
    er3.player.spare_hats = 1;
    er3.player.apply_damage(100.0);
    assert_eq!(er3.player.armor_tier, ArmorTier::Footballhat);
    assert!((er3.player.head_durability - FOOTBALLHAT_DURABILITY).abs() < 1e-3);

    // 4. Nightsword (68 dmg, -20/min san drain) + Armorruins (+3.33/min san regen).
    let mut cfg_r4 = SimConfig::default();
    cfg_r4.latency = LatencyConfig::zero();
    cfg_r4.spawn_spiders = false;
    cfg_r4.loadout_preset = 4;
    let mut er4 = ArenaEnv::new(cfg_r4, 1404);
    er4.shadow_pop_cd = 999.0;
    er4.ag.state = AgState::StunLoop;
    er4.ag.stun_target_ticks = 9000;
    er4.player.sanity = 150.0;
    er4.player.hands = HandItem::Hambat;
    assert_eq!(er4.player.melee_kind, MeleeKind::Nightsword);
    assert!((er4.player.weapon_damage() - NIGHTSWORD_DAMAGE).abs() < 1e-4);
    for _ in 0..300 {
        er4.step_single_tick(); // 10s lit cave + nightsword (-20/min) + armorruins (+3.33/min)
    }
    let expected_drain_10s = 10.0 * (WILSON_CAVE_SANITY_DRAIN_PER_SEC + NIGHTSWORD_SANITY_DRAIN_PER_SEC - ARMORRUINS_SANITY_REGEN_PER_SEC);
    assert!(
        ((150.0 - er4.player.sanity) - expected_drain_10s).abs() < 0.15,
        "Nightsword+Armorruins 10s sanity drain mismatch: got {:.3}, expected {:.3}",
        150.0 - er4.player.sanity,
        expected_drain_10s
    );

    // 5. Glasscutter (68 dmg, 75 uses, 0.5 wear vs shadows vs 1.0 wear vs AG).
    let mut cfg_r5 = SimConfig::default();
    cfg_r5.latency = LatencyConfig::zero();
    cfg_r5.spawn_spiders = false;
    cfg_r5.loadout_preset = 5;
    let mut er5 = ArenaEnv::new(cfg_r5, 1405);
    er5.player.hands = HandItem::Hambat;
    assert_eq!(er5.player.melee_kind, MeleeKind::Glasscutter);
    assert!((er5.player.weapon_damage() - GLASSCUTTER_DAMAGE).abs() < 1e-4);
    let u0 = er5.player.melee_uses;
    er5.player.consume_melee_use(true); // shadow -> -0.5
    assert!((u0 - er5.player.melee_uses - 0.5).abs() < 1e-4);
    er5.player.consume_melee_use(false); // AG -> -1.0
    assert!((u0 - er5.player.melee_uses - 1.5).abs() < 1e-4);

    // 6. Diverse Ruins-rush randomization covers all 4 weapon classes, 5 armor tiers, 2 heals, 2 glows,
    //    WalledGarden perimeter wall clusters, and <= 25% tight-cliff rate (~10% target).
    let rr_cfg = SimConfig::ruins_rush_15hz(true);
    let mut seen_melee = [false; 4];
    let mut seen_armor = [false; 5];
    let mut seen_heal = [false; 2];
    let mut seen_glow = [false; 2];
    let mut tight_cliff_eps = 0usize;
    let mut walled_eps = 0usize;
    for s in 1410..1530u64 {
        let e = ArenaEnv::new(rr_cfg.clone(), s);
        seen_melee[e.player.melee_kind as usize] = true;
        seen_armor[e.player.armor_tier as usize] = true;
        seen_heal[e.player.heal_kind as usize] = true;
        seen_glow[e.player.glow_kind as usize] = true;
        if e.arena.blockers.len() >= 10 {
            walled_eps += 1;
        }
        let has_tight = e.arena.pillars.iter().filter(|p| p.permanent).any(|p| {
            let odx = p.x - e.arena.center_x;
            let odz = p.z - e.arena.center_z;
            let olen = odx.hypot(odz).max(1.0);
            !e.arena.is_passable(p.x + (odx / olen) * 3.5, p.z + (odz / olen) * 3.5)
        });
        if has_tight {
            tight_cliff_eps += 1;
        }
    }
    assert!(seen_melee.iter().all(|&x| x), "Must sample all 4 melee kinds: {seen_melee:?}");
    assert!(seen_armor.iter().all(|&x| x), "Must sample all 5 armor tiers: {seen_armor:?}");
    assert!(seen_heal.iter().all(|&x| x), "Must sample both heal kinds: {seen_heal:?}");
    assert!(seen_glow.iter().all(|&x| x), "Must sample both glow kinds: {seen_glow:?}");
    assert!(walled_eps >= 50, "Expected WalledGarden wall clusters in ~70% of 120 eps, got {walled_eps}");
    assert!(
        tight_cliff_eps <= 30,
        "Expected ~10% tight cliff rate across 120 eps (<=30), got {tight_cliff_eps}"
    );

    // 7. `charges_started` tracking + FFI invalid preset rejection + 1t == 4t diverse Ruins-rush determinism.
    let mut e_ch = ArenaEnv::new(SimConfig::default(), 1450);
    assert_eq!(e_ch.ag.charges_started, 0);
    for _ in 0..90 {
        e_ch.step_single_tick();
        if e_ch.ag.charges_started > 0 {
            break;
        }
    }
    assert!(e_ch.ag.charges_started >= 1, "charges_started must increment on PawLoop -> Charge!");

    let mut bad_p = CSimConfig::default();
    bad_p.loadout_preset = 6;
    assert!(bad_p.to_sim_config().is_err());

    let c_rr = CSimConfig {
        randomize: 1,
        ticks_per_step: 2,
        spawn_idle_wakeup: 1,
        diverse_loadouts: 1,
        rtt_mean_ms: 85.0,
        rtt_jitter_ms: 35.0,
        rtt_min_ms: 35.0,
        rtt_max_ms: 135.0,
        ..CSimConfig::default()
    };
    let mut v1 = VecEnv::new(8, 1, c_rr).expect("1t ruins-rush VecEnv");
    let mut v4 = VecEnv::new(8, 4, c_rr).expect("4t ruins-rush VecEnv");
    let seeds: Vec<u64> = (1600..1608).collect();
    let mut o1 = vec![0.0f32; 8 * OBS_DIM];
    let mut o4 = vec![0.0f32; 8 * OBS_DIM];
    let mut mm1 = vec![0u8; 8 * MOVE_ACTIONS];
    let mut mm4 = vec![0u8; 8 * MOVE_ACTIONS];
    let mut vm1 = vec![0u8; 8 * VERB_ACTIONS];
    let mut vm4 = vec![0u8; 8 * VERB_ACTIONS];
    unsafe {
        v1.reset_raw(seeds.as_ptr(), o1.as_mut_ptr(), std::ptr::null_mut(), mm1.as_mut_ptr(), vm1.as_mut_ptr()).unwrap();
        v4.reset_raw(seeds.as_ptr(), o4.as_mut_ptr(), std::ptr::null_mut(), mm4.as_mut_ptr(), vm4.as_mut_ptr()).unwrap();
    }
    assert_eq!(o1, o4, "1t vs 4t rev 14 ruins-rush obs must be bit-identical");
}
