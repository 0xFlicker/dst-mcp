//! All 6 mandatory $0 Adversarial Truth Gate tests + deterministic mechanics parity checks.
//! Must ALL pass (`cargo test`) before any training begins.

use dst_ag_sim::arena::dist;
use dst_ag_sim::baseline::ScriptedBaseline;
use dst_ag_sim::config::*;
use dst_ag_sim::guardian::AgState;
use dst_ag_sim::latency::{PolicyAction, VerbAction};
use dst_ag_sim::config::OBS_DIM as OBS_CHECK;
use dst_ag_sim::player::HandItem;
use dst_ag_sim::rng::Rng;
use dst_ag_sim::shadows::{Shadow, ShadowKind};
use dst_ag_sim::{ArenaEnv, Outcome};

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

    for seed in 1..=500u64 {
        let mut env = ArenaEnv::new(cfg.clone(), seed);
        let mut bot = ScriptedBaseline::new();
        let mut obs = env.observe();
        let mut steps = 0usize;
        while !env.done && steps < 9000 {
            let (act, _) = bot.act(&obs);
            let res = env.step(act);
            obs = res.obs;
            steps += 1;
        }
        best_dmg = best_dmg.max(env.ag.total_damage_taken);
        if env.ag.total_damage_taken >= 5000.0 || env.outcome == Outcome::AgKilled {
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
        if env.outcome == Outcome::AgKilled {
            wins += 1;
            break; // Reachability proven cleanly with 10,000 -> 0 HP kill under 180 ms RTT.
        }
    }
    assert!(
        wins >= 1,
        "Truth Gate #1 FAILED: Scripted baseline must kill AG (10,000 -> 0 HP) under 180 ms RTT using only the 156-float obs! wins={wins}/500 best_dmg={best_dmg:.0} top=[{}]",
        details.join(", ")
    );
}

// ---------------------------------------------------------------------------
// Truth Gate #2 — Zero-Takeover & Zero Hidden-State Leakage
// ---------------------------------------------------------------------------
#[test]
fn truth_gate_2_zero_takeover_and_no_hidden_ag_hp_in_obs() {
    assert_eq!(OBS_CHECK, 156);
    let cfg = SimConfig::default();
    let mut env_a = ArenaEnv::new(cfg.clone(), 42);
    let mut env_b = ArenaEnv::new(cfg.clone(), 9999);
    // Different RNG seeds & completely different hidden AG HP (above P2 threshold so shadow_aligned unchanged).
    env_a.ag.hp = 9950.0;
    env_b.ag.hp = 6100.0;
    env_a.ag.total_damage_taken = 50.0;
    env_b.ag.total_damage_taken = 3900.0;
    let oa = env_a.observe();
    let ob = env_b.observe();
    assert_eq!(
        oa, ob,
        "Observation vector must be identical regardless of hidden AG HP or RNG seed!"
    );

    // Run a full horizon episode with HOLD actions and verify 0 takeovers.
    let mut env = ArenaEnv::new(cfg, 123);
    for _ in 0..9000 {
        let r = env.step(PolicyAction::HOLD);
        assert_eq!(env.takeovers, 0, "Takeover count must strictly remain 0!");
        if r.done {
            break;
        }
    }
    assert_eq!(env.takeovers, 0);
}

// ---------------------------------------------------------------------------
// Truth Gate #3 — Opponent Fairness (Verified Build 768736 Constants & Mechanics)
// ---------------------------------------------------------------------------
#[test]
fn truth_gate_3_opponent_fairness_and_mechanics_parity() {
    assert_eq!(AG_MAX_HP, 10_000.0);
    assert_eq!(AG_PHASE2_HP, 6_000.0);
    assert_eq!(AG_WALK_SPEED, 5.0);
    assert_eq!(AG_CHARGE_SPEED, 17.0);
    assert_eq!(AG_LEAP_LOCK_SECS, 1.00);
    assert_eq!(AG_LEAP_OVERSHOOT, 2.00);
    assert_eq!(AG_LEAP_RING1_RADIUS, 4.00);
    assert_eq!(AG_LEAP_RING2_RADIUS, 5.35);
    assert_eq!(SHADOW_ANIMQUEUEOVER_SECS, 1.10);
    assert_eq!(WILSON_MOVE_SPEED, 6.0);
    assert!((WILSON_HIT_FRAME_SECS - 8.0 / 30.0).abs() < 1e-6);
    assert!((WILSON_CHAIN_FRAME_SECS - 13.0 / 30.0).abs() < 1e-6);
    assert_eq!(PILLAR_FALLING_RAW_DAMAGE, 200.0);
    assert_eq!(CHARLIE_RAW_DAMAGE, 100.0);

    // Verify Phase 2 leap target locks at exact t=1.00s and overshoots +2.0u.
    let mut cfg = SimConfig::default();
    cfg.latency = LatencyConfig::zero();
    let mut env = ArenaEnv::new(cfg.clone(), 7);
    env.ag.take_damage(4500.0); // -> 5500 HP, Phase 2!
    assert!(env.ag.phase2);
    env.ag.x = -634.0;
    env.ag.z = 562.0;
    env.ag.state = AgState::JumpAtkPre;
    env.ag.state_timer = 0.0;
    env.player.x = -634.0;
    env.player.z = 552.0; // 10u South of AG

    // Step to t = 0.90s -> must NOT be locked yet.
    for _ in 0..27 {
        env.step_single_tick();
    }
    assert!(!env.ag.leap_locked, "Leap must NOT lock before 1.00s!");
    // Move Wilson slightly East before lock -> AG must track new position at 1.00s.
    env.player.x = -631.0;
    for _ in 0..4 {
        env.step_single_tick();
    }
    assert!(env.ag.leap_locked, "Leap MUST lock at exact 1.00s!");
    let expected_d = dist(env.ag.leap_tx, env.ag.leap_tz, -631.0, 552.0);
    assert!(
        (expected_d - AG_LEAP_OVERSHOOT).abs() < 0.15,
        "Expected +2.0u overshoot past locked pos, got {expected_d:.2}u"
    );

    // Verify GroundPound Ring 2 persists across stun_jump_pre -> stun_loop and hits at 5.0u.
    let mut env2 = ArenaEnv::new(cfg.clone(), 8);
    env2.ag.phase2 = true;
    env2.ag.state = AgState::JumpAtkLoop;
    env2.ag.state_timer = 0.45;
    env2.ag.leap_tx = -634.0;
    env2.ag.leap_tz = 562.0;
    env2.player.x = -634.0;
    env2.player.z = 557.1; // 4.9u away: clears Ring 1 (4.0u), INSIDE Ring 2 (5.35u)!
    let hp_before = env2.player.hp;
    for _ in 0..14 {
        env2.step_single_tick();
    }
    assert!(
        (hp_before - env2.player.hp - 20.0).abs() < 0.1,
        "GroundPound Ring 2 (5.35u) must hit Wilson at 4.9u during stun_jump_pre -> stun_loop! hp {hp_before} -> {}",
        env2.player.hp
    );

    // Verify `SGshadowcreature` animqueueover hit-teleport timing:
    // Hit during attack tag (t=0.50s < 1.10s) must NOT teleport;
    // Hit outside attack tag (t=0.0s idle OR t>=1.10s) MUST teleport!
    let mut sh = Shadow::spawn(900, ShadowKind::Terrorbeak, -634.0, 555.0);
    let mut rng = Rng::seed(11);
    sh.attacking = true;
    sh.atk_elapsed = 0.50;
    let (killed, tele, _) = sh.take_hit(41.0, -634.0, 552.0, &env2.arena, &mut rng);
    assert!(!killed && !tele, "Hit inside SGshadowcreature StateTag('attack') (<1.10s) must NOT teleport!");
    sh.atk_elapsed = 1.11;
    let (killed2, tele2, _) = sh.take_hit(41.0, -634.0, 552.0, &env2.arena, &mut rng);
    assert!(!killed2 && tele2, "Hit post-animqueueover (>=1.10s) MUST teleport shadow away!");

    // Verify glowberry pinhole blindness (t >= 21s keeps IsInLight=true while CanEntitySeeTarget blinds at 3.5u!)
    let mut p = env2.player.clone();
    p.hands = HandItem::Hambat;
    p.ground_lantern = None;
    p.x = -634.0;
    p.z = 562.0; // dark arena center (away from flowers)
    p.glow_rem = 55.0; // fresh glowberry: r = 2.75u >= 1.95u
    p.update_lighting(&env2.arena);
    assert!(p.in_light);
    assert!(p.can_see_point(&env2.arena, -634.0, 558.5), "Fresh glowberry must see target at 3.5u");
    p.glow_rem = 25.0; // fading glowberry: r = 1.25u < 1.95u
    p.update_lighting(&env2.arena);
    assert!(p.in_light, "IsInLight() stays true for full 60s wormlight_lesser duration!");
    assert!(!p.can_see_point(&env2.arena, -634.0, 558.5), "Fading glowberry pinhole must blind target at 3.5u!");
}

// ---------------------------------------------------------------------------
// Truth Gate #4 — Random Floor (0% kills across 200 seeds, median death < 60s)
// ---------------------------------------------------------------------------
#[test]
fn truth_gate_4_random_floor_200_seeds() {
    let cfg = SimConfig::default();
    let mut kills = 0usize;
    let mut death_times = Vec::with_capacity(200);

    for seed in 0..200u64 {
        let mut env = ArenaEnv::new(cfg.clone(), 50_000 + seed);
        let mut rng = Rng::seed(90_000 + seed);
        while !env.done {
            let mv = rng.range_u32(MOVE_ACTIONS as u32) as u8;
            let v = VerbAction::from_u8(rng.range_u32(VERB_ACTIONS as u32) as u8);
            env.step(PolicyAction::new(mv, v));
        }
        if env.outcome == Outcome::AgKilled {
            kills += 1;
        }
        death_times.push(env.sim_time());
    }
    death_times.sort_by(|a, b| a.total_cmp(b));
    let median = death_times[death_times.len() / 2];
    assert_eq!(kills, 0, "Truth Gate #4 FAILED: Random policy killed AG {kills}/200 times!");
    assert!(
        median < 60.0,
        "Truth Gate #4 FAILED: Random policy survived too long! median={median:.1}s (expected < 60s)"
    );
}

// ---------------------------------------------------------------------------
// Truth Gate #5 — Terminal-Once, Alive Mask, Step Determinism, No NaN/Inf
// ---------------------------------------------------------------------------
#[test]
fn truth_gate_5_terminal_once_alive_mask_and_determinism() {
    let mut cfg = SimConfig::default();
    cfg.latency = LatencyConfig::fixed_ms(180.0);
    let mut env = ArenaEnv::new(cfg.clone(), 77);
    let mut done_count = 0usize;
    let mut terminal_reward_after = 0.0f32;
    let mut rng = Rng::seed(77);

    while !env.done {
        let act = PolicyAction::new(rng.range_u32(17) as u8, VerbAction::from_u8(rng.range_u32(14) as u8));
        let r = env.step(act);
        assert!(r.reward.is_finite(), "Non-finite reward!");
        for &x in &r.obs {
            assert!(x.is_finite(), "Non-finite obs value!");
        }
        if r.done {
            done_count += 1;
            assert!(!r.mask.alive, "Alive mask must be false on terminal step!");
            assert!(r.mask.move_ok.iter().all(|&b| !b));
            assert!(r.mask.verb_ok.iter().all(|&b| !b));
        }
    }
    assert_eq!(done_count, 1, "Terminal done flag must fire strictly ONCE!");

    // Calling step() 10 more times after termination must emit done=false, reward=0.0, alive=false.
    for _ in 0..10 {
        let post = env.step(PolicyAction::new(1, VerbAction::AttackAg));
        assert!(!post.done, "done must NOT fire twice!");
        assert_eq!(post.reward, 0.0, "No phantom post-death rewards allowed!");
        terminal_reward_after += post.reward.abs();
        assert!(!post.mask.alive, "Post-terminal alive_mask must be false!");
    }
    assert_eq!(terminal_reward_after, 0.0);

    // Determinism: step_ticks(3) via step() == 3 * step_single_tick() with same latency queue.
    let mut e1 = ArenaEnv::new(cfg.clone(), 31415);
    let mut e2 = ArenaEnv::new(cfg, 31415);
    for i in 0..30u32 {
        let a = PolicyAction::new(((i % 16) + 1) as u8, VerbAction::None);
        e1.step(a);
        e2.latency.push(e2.tick, a, &mut e2.rng);
        for _ in 0..3 {
            e2.step_single_tick();
        }
        assert_eq!(e1.state_hash(), e2.state_hash(), "Tick-step mismatch at step {i}");
    }
}

// ---------------------------------------------------------------------------
// Truth Gate #6 — Engine Fingerprint & Obs-Schema SHA Lock
// ---------------------------------------------------------------------------
#[test]
fn truth_gate_6_schema_hash_and_latency_queue_lock() {
    let h1 = obs_schema_hash();
    let h2 = obs_schema_hash();
    assert_eq!(h1, h2);
    assert_ne!(h1, 0);
    assert_ne!(engine_fingerprint(), 0);
    assert_ne!(engine_fingerprint(), h1);

    // Verify Lag-Comp-OFF RTT queue strictly delays commands inside [150, 250] ms (4..8 ticks @ 30 Hz).
    let mut rng = Rng::seed(2026);
    let lq = dst_ag_sim::latency::LatencyQueue::new(LatencyConfig::default(), &mut rng);
    for _ in 0..100 {
        let d = lq.sample_delay_ticks(&mut rng);
        assert!(
            (4..=8).contains(&d),
            "Expected 150-250ms RTT delay in [4, 8] ticks @ 30 Hz, got {d}"
        );
    }

    // Verify exact 156-float obs contract on reset.
    let env = ArenaEnv::new(SimConfig::default(), 1);
    let obs = env.observe();
    assert_eq!(obs.len(), 156);
    assert!(obs[0] > 0.99 && obs[0] <= 1.0); // 150/150 HP
    assert!(obs[36] == 1.0); // AG visible
}

// ---------------------------------------------------------------------------
// Additional physics check: Charlie strike timing & falling cave-in -40 HP
// ---------------------------------------------------------------------------
#[test]
fn mechanics_charlie_and_falling_cavein_and_lantern_refuel() {
    let mut cfg = SimConfig::default();
    cfg.latency = LatencyConfig::zero();
    let mut env = ArenaEnv::new(cfg, 5);
    env.player.x = -634.0;
    env.player.z = 562.0; // outside all 4 flower_cave radii
    env.player.hands = HandItem::None;
    env.player.lantern_fuel = 0.0;
    env.ag.x = -620.0;
    env.ag.z = 577.0;
    env.ag.atk_cd = 99.0; // keep AG from interfering
    env.ag.state = AgState::StunLoop;
    env.ag.stun_target = 99.0;

    // 5.5 s in complete darkness -> Charlie hits for 100 raw -> 20 HP armored, -20 sanity.
    let hp0 = env.player.hp;
    for _ in 0..170 {
        env.step_single_tick();
    }
    assert_eq!(env.player.charlie_hits, 1, "Expected 1 Charlie strike after 5.5s darkness");
    assert!((hp0 - env.player.hp - 20.0).abs() < 0.2, "Charlie must deal 20 HP armored");

    // Falling ceiling rock hits Wilson for 200 raw -> 40 HP armored!
    env.player.hp = 150.0;
    env.arena.spawn_cavein(env.player.x, env.player.z);
    for _ in 0..55 {
        env.step_single_tick();
    }
    assert_eq!(env.cavein_hits_taken, 1, "Falling cave-in must strike Wilson inside 3.0u");
    assert!((150.0 - env.player.hp - 40.0).abs() < 0.2, "Cave-in must deal 40 HP armored");
}
