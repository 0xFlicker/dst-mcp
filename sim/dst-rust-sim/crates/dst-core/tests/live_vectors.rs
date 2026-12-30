//! Unit tests verifying `dst-core` primitives against live macOS DST build `768999`
//! ground-truth vectors (`docs/research/LIVE_DST_MEASUREMENTS.md`).
#![allow(clippy::excessive_precision, clippy::assertions_on_constants)]

use dst_core::{
    anglediff_f32, collision, klei_hash, klei_perlin, smallhash, DeterministicRng, Guid,
    GuidGenerator, SimClock, TagId, TagInterner, TagSet, Vec3, HOT_TAG_LIMIT, LUA_FRAMES_F64,
    TICK_DT_F64,
};

#[test]
fn clock_precision_preserves_exact_sg_sleep_ticks() {
    assert!(
        TICK_DT_F64 > LUA_FRAMES_F64,
        "GetTickTime() ({TICK_DT_F64}) MUST be strictly > Lua FRAMES ({LUA_FRAMES_F64})"
    );
    assert!((TICK_DT_F64 - 0.033333335071802139).abs() < 1e-17);
    assert!((LUA_FRAMES_F64 - 0.033333333333333333).abs() < 1e-17);

    // Verify SGManager:Sleep `floor(tick + k * FRAMES / GetTickTime()) + 1 == tick + k`
    // for k = 1..=120 (including FrameEvent(14) -> +14 and SetTimeout(1.5 = 45*FRAMES) -> +45).
    for base_tick in [0u64, 17, 1000, 144_000] {
        for k in 1u64..=120 {
            let sleep_ticks = (k as f64 * LUA_FRAMES_F64) / TICK_DT_F64;
            let wake_tick = ((base_tick as f64) + sleep_ticks).floor() as u64 + 1;
            assert_eq!(
                wake_tick,
                base_tick + k,
                "SGManager:Sleep shifted at base={base_tick} k={k}"
            );
        }
    }

    let mut clk = SimClock::new();
    for _ in 0..14 {
        clk.advance_tick();
    }
    assert_eq!(clk.tick, 14);
    assert!((clk.time() - 0.46666669100522995).abs() < 1e-15);
}

#[test]
fn klei_hash_and_smallhash_match_live_build_768999_vectors() {
    let cases = [
        ("", 0u32),
        ("a", 97),
        ("axe", 809_237_966),
        ("abc", 807_794_786),
        ("ABC", 807_794_786),
        ("wilson", 75_779_832),
        ("WILSON", 75_779_832),
        ("Wilson", 75_779_832),
        ("minotaur", 2_248_347_495),
        ("MINOTAUR", 2_248_347_495),
        ("rook", 4_011_903_417),
        ("attack", 1_932_096_648),
        ("jump_atk_loop", 1_877_756_252),
    ];
    for (input, expected) in cases {
        assert_eq!(klei_hash(input), expected, "hash({input:?}) mismatch");
        assert_eq!(smallhash(input), expected, "smallhash({input:?}) mismatch");
    }
}

#[test]
fn anglediff_matches_live_build_768999_vectors() {
    let cases = [
        (0.0f32, 90.0f32, -90.000007629395f32),
        (90.0, 0.0, 90.0),
        (350.0, 10.0, -20.000022888184),
        (10.0, 350.0, 20.000022888184),
        (0.0, 180.0, 180.0),
    ];
    for (a, b, live) in cases {
        let got = anglediff_f32(a, b);
        assert!(
            (got - live).abs() < 1e-4,
            "anglediff({a}, {b}) = {got}, expected live {live}"
        );
    }
    // Exact wrap check on (350, 10) and (10, 350)
    assert!((anglediff_f32(350.0, 10.0) - (-20.000022888184)).abs() < 1e-6);
    assert!((anglediff_f32(10.0, 350.0) - 20.000022888184).abs() < 1e-6);
    // Large angle wrap stability (must not hang or return out of range)
    let big = anglediff_f32(360_000.0 + 30.0, 10.0);
    assert!(big > -180.0 && big <= 180.0);
    assert!((big - 20.0).abs() < 0.05);
}

#[test]
fn perlin_matches_live_build_768999_vectors() {
    let cases = [
        ((0.0, 0.0, 0.0), 0.5000000000),
        ((0.1, 0.2, 0.3), 0.6756146244),
        ((1.5, 2.5, 3.5), 0.5625000000),
    ];
    for ((x, y, z), expected) in cases {
        let got = klei_perlin(x, y, z);
        assert!(
            (got - expected).abs() < 1e-9,
            "perlin({x}, {y}, {z}) = {got:.12}, expected {expected:.12}"
        );
    }
}

#[test]
fn velocity_local_world_transforms_match_live_convention() {
    let fwd = Vec3::new(6.0, 0.0, 0.0);
    // rot = 0 deg -> (+6, 0, 0)
    let v0 = fwd.local_to_world_vel(0.0);
    assert!((v0.x - 6.0).abs() < 1e-5 && v0.z.abs() < 1e-5);

    // rot = 90 deg -> (0, 0, -6)
    let v90 = fwd.local_to_world_vel(90.0f32.to_radians());
    assert!(v90.x.abs() < 1e-5 && (v90.z + 6.0).abs() < 1e-5);

    // rot = 45 deg -> (+4.24264, 0, -4.24264)
    let v45 = fwd.local_to_world_vel(45.0f32.to_radians());
    let exp = 6.0 * std::f32::consts::FRAC_1_SQRT_2;
    assert!((v45.x - exp).abs() < 1e-5 && (v45.z + exp).abs() < 1e-5);

    // Round-trip inverse
    let back = v45.world_to_local_vel(45.0f32.to_radians());
    assert!((back.x - 6.0).abs() < 1e-5 && back.z.abs() < 1e-5);
}

#[test]
fn tag_interner_case_insensitive_and_overflow_filter() {
    let mut interner = TagInterner::new();
    let t_low = interner.intern("probe_tag_m");
    let t_up = interner.intern("PROBE_TAG_M");
    let t_mix = interner.intern("Probe_Tag_M");
    assert_eq!(t_low, t_up);
    assert_eq!(t_low, t_mix);
    assert_eq!(interner.lookup("PrObE_tAg_M"), Some(t_low));

    // Populate >128 tags to exercise both u128 hot bits and sorted overflow storage.
    let mut all_ids = Vec::new();
    for i in 0..(HOT_TAG_LIMIT + 16) {
        all_ids.push(interner.intern(&format!("tag_{i}")));
    }
    let hot_a = all_ids[1];
    let hot_b = all_ids[2];
    let ov_a = all_ids[HOT_TAG_LIMIT as usize + 3];
    let ov_b = all_ids[HOT_TAG_LIMIT as usize + 5];

    let mut set = TagSet::new();
    assert!(set.insert(hot_a));
    assert!(!set.insert(hot_a));
    assert!(set.insert(ov_a));
    assert!(set.contains(hot_a));
    assert!(set.contains(ov_a));
    assert!(!set.contains(ov_b));

    // must={hot_a, ov_a}, cant={}, oneof={} (has_oneof=false -> matches ALL)
    assert!(set.matches_filter(
        hot_a.hot_mask().unwrap(),
        0,
        0,
        &[ov_a],
        &[],
        &[],
        false
    ));
    // Exclusion wins even when must matches
    assert!(!set.matches_filter(
        hot_a.hot_mask().unwrap(),
        hot_a.hot_mask().unwrap(),
        0,
        &[],
        &[],
        &[],
        false
    ));
    // oneof={hot_b, ov_a} with has_oneof=true -> matches via ov_a
    assert!(set.matches_filter(
        0,
        0,
        hot_b.hot_mask().unwrap(),
        &[],
        &[],
        &[ov_a],
        true
    ));
    // oneof={hot_b, ov_b} -> misses
    assert!(!set.matches_filter(
        0,
        0,
        hot_b.hot_mask().unwrap(),
        &[],
        &[],
        &[ov_b],
        true
    ));

    assert!(set.remove(ov_a));
    assert!(!set.contains(ov_a));
    assert_eq!(TagId(0).hot_mask(), Some(1u128));
}

#[test]
fn collision_masks_and_rng_and_guids() {
    // Giant vs SmallObstacle must NOT collide; Character vs SmallObstacle MUST collide.
    let char_mask = collision::WORLD
        | collision::OBSTACLES
        | collision::SMALLOBSTACLES
        | collision::CHARACTERS
        | collision::GIANTS;
    let giant_mask = collision::WORLD | collision::OBSTACLES | collision::CHARACTERS | collision::GIANTS;
    let small_obs_mask = collision::ITEMS | collision::CHARACTERS;

    assert!(!collision::should_collide(
        collision::GIANTS,
        giant_mask,
        collision::SMALLOBSTACLES,
        small_obs_mask
    ));
    assert!(collision::should_collide(
        collision::CHARACTERS,
        char_mask,
        collision::SMALLOBSTACLES,
        small_obs_mask
    ));

    // Deterministic RNG repeatability
    let mut r1 = DeterministicRng::seed_from_u64(42);
    let mut r2 = DeterministicRng::seed_from_u64(42);
    for _ in 0..100 {
        assert_eq!(r1.next_u64(), r2.next_u64());
        let f = r1.next_f64();
        let f2 = r2.next_f64();
        assert_eq!(f, f2);
        assert!((0.0..1.0).contains(&f));
        let i = r1.range_i64(-3, 7);
        assert_eq!(i, r2.range_i64(-3, 7));
        assert!((-3..=7).contains(&i));
    }

    // GUID monotonic allocator
    let mut gen = GuidGenerator::new();
    assert_eq!(gen.alloc(), Guid(1));
    assert_eq!(gen.alloc(), Guid(2));
    gen.advance_past(Guid(100));
    assert_eq!(gen.alloc(), Guid(101));
}

#[test]
#[should_panic(expected = "dynamic GUID range exhausted")]
fn entity_guids_stop_before_static_arena_range() {
    let mut ids = GuidGenerator::new();
    ids.advance_past(Guid(Guid::STATIC_BASE - 2));
    assert_eq!(ids.alloc(), Guid(Guid::STATIC_BASE - 1));
    ids.alloc();
}
