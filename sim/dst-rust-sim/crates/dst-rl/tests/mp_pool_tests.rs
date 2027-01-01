//! Additional ABI, real-Lua episode and process integration checks.
use dst_rl::*;
use std::ffi::CString;
use std::mem::{align_of, size_of, MaybeUninit};
use std::ptr;

fn create(json: &str) -> *mut DstPoolHandle {
    let cfg = CString::new(json).unwrap();
    unsafe { dst_pool_create_with_config(cfg.as_ptr()) }
}

#[test]
fn additive_privileged_abi_and_borrow_safety() {
    assert_eq!(
        (size_of::<DstPoolObsSpec>(), align_of::<DstPoolObsSpec>()),
        (52, 4)
    );
    assert_eq!(
        (size_of::<DstPoolPrivSpec>(), align_of::<DstPoolPrivSpec>()),
        (20, 4)
    );
    unsafe {
        let mut spec = MaybeUninit::uninit();
        assert_eq!(dst_pool_priv_spec(spec.as_mut_ptr()), 0);
        assert_eq!(
            spec.assume_init(),
            DstPoolPrivSpec {
                schema_version: 1,
                global_dim: 16,
                max_ent_slots: 32,
                ent_feat_dim: 16,
                flat_priv_dim: 528,
            }
        );
        assert_eq!(dst_pool_priv_spec(ptr::null_mut()), -1);
        assert!(dst_pool_priv_ptr(ptr::null()).is_null());
        assert!(dst_pool_outcomes_ptr(ptr::null()).is_null());
        let disabled = dst_pool_create(2, 1, 64);
        assert!(!disabled.is_null());
        assert!(dst_pool_priv_ptr(disabled).is_null());
        assert!(dst_pool_outcomes_ptr(disabled).is_null());
        let h = create(
            r#"{"num_envs":2,"scenario":1,"seed":64,"enable_priv_obs":true,
            "rtt_mean_ms":150,"rtt_jitter_ms":0,"max_episode_steps":2}"#,
        );
        assert!(!h.is_null());
        let p = dst_pool_priv_ptr(h);
        assert!(!p.is_null());
        let snapshot = || std::slice::from_raw_parts(p, 2 * 528).to_vec();
        let initial = snapshot();
        assert!(initial.iter().all(|x| x.is_finite()));
        assert_eq!(initial[5], 0.5);
        assert_eq!(initial[7], 1.0);
        assert_eq!(initial[11], 1.0);
        assert_eq!(initial[16], 1.0);
        assert!((initial[17] - 100.0f32.ln_1p() / 10.0).abs() < 1e-6);
        assert_eq!(initial[31], 1.0);
        let actions = [NativeAction::move_only(1); 2];
        let mut rewards = [-10.0; 2];
        let mut dones = [9; 2];
        assert_eq!(
            dst_pool_step(h, actions.as_ptr(), p.cast_mut(), dones.as_mut_ptr()),
            -1
        );
        assert_eq!(dst_pool_reset(h, p.cast(), ptr::null()), -1);
        assert_eq!(dst_pool_reset(h, ptr::null(), p.cast()), -1);
        assert_eq!(snapshot(), initial);
        assert_eq!(
            dst_pool_step(
                h,
                actions.as_ptr(),
                rewards.as_mut_ptr(),
                dones.as_mut_ptr()
            ),
            0
        );
        assert_eq!(dones, [0, 0]);
        assert_eq!(snapshot()[7], 0.5);
        assert!(snapshot()[6] > 0.0);
        assert_eq!(
            dst_pool_step(
                h,
                actions.as_ptr(),
                rewards.as_mut_ptr(),
                dones.as_mut_ptr()
            ),
            0
        );
        assert_eq!(dones, [1, 1]);
        assert_eq!(dst_pool_priv_ptr(h), p);
        assert_eq!(snapshot()[7], 1.0);
        dst_pool_destroy(h);
        dst_pool_destroy(disabled);
    }
}

#[test]
fn invalid_configuration_is_never_a_synthetic_fallback() {
    unsafe {
        assert!(dst_pool_create_with_config(ptr::null()).is_null());
        assert!(dst_pool_create_with_config(c"\xFF".as_ptr()).is_null());
    }
    for config in [
        "",
        "null",
        "{}",
        "[]",
        r#"{"num_envs":1,"scenario":1}"#,
        "[1,1,0,false,null,null,null,null,null,null,null,null,null,null,null,null]",
    ] {
        assert!(create(config).is_null());
    }
    for bad in [
        r#""rtt_mean_ms":-1"#,
        r#""rtt_jitter_ms":1e50"#,
        r#""rtt_mean_ms":NaN"#,
        r#""ticks_per_step":0"#,
        r#""obs_delay_ticks":4294967295"#,
        r#""max_episode_steps":0"#,
        r#""enable_priv_obs":1"#,
        r#""num_workers":0"#,
        r#""realLua":true"#,
        r#""real_lua":true,"scripts_zip":"no-such-file.zip""#,
        r#""real_lua":true,"shard":"bogus""#,
        r#""real_lua":true,"scenario_mix":[]"#,
        r#""real_lua":true,"scenario_mix":["unknown"]"#,
        r#""real_lua":true,"num_workers":2"#,
    ] {
        assert!(
            create(&format!(r#"{{"num_envs":1,"scenario":0,"seed":0,{bad}}}"#)).is_null(),
            "{bad}"
        );
    }
}

#[cfg(unix)]
fn local_scripts() -> bool {
    if std::env::var_os("DST_SCRIPTS_ZIP").is_some() {
        return true;
    }
    assert!(
        !std::env::var("DST_REQUIRE_LIVE_TESTS")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true")),
        "missing DST_SCRIPTS_ZIP"
    );
    eprintln!("skipping real-Lua worker smoke without DST_SCRIPTS_ZIP");
    false
}

#[cfg(unix)]
fn options(workers: usize) -> PoolOptions {
    PoolOptions {
        num_envs: 2,
        scenario: 1,
        seed: u64::MAX,
        real_lua: true,
        num_workers: Some(workers),
        max_episode_steps: Some(64),
        enable_priv_obs: Some(true),
        obs_delay_ticks: Some(2),
        rtt_mean_ms: Some(80.0),
        rtt_jitter_ms: Some(30.0),
        ..PoolOptions::default()
    }
}

#[cfg(unix)]
fn same_state(a: &MpSimPool, b: &MpSimPool) {
    assert_eq!(a.obs_flat().len(), 2 * NATIVE_V1_FLAT_OBS_DIM);
    assert_eq!(a.priv_flat().unwrap().len(), 2 * 528);
    for (name, x, y) in [
        ("obs", a.obs_flat(), b.obs_flat()),
        ("priv", a.priv_flat().unwrap(), b.priv_flat().unwrap()),
    ] {
        assert_eq!(x.len(), y.len());
        if let Some(i) = x.iter().zip(y).position(|(a, b)| a != b || !a.is_finite()) {
            panic!("{name}[{i}] differs or is not finite: {} vs {}", x[i], y[i]);
        }
    }
    assert!(a.mask_flat() == b.mask_flat() && a.id_flat() == b.id_flat());
}

#[cfg(unix)]
#[test]
fn worker_count_invariance_and_atomic_batch() {
    if !local_scripts() {
        return;
    }
    let mut single = MpSimPool::new(options(1)).unwrap();
    let mut multi = MpSimPool::new(options(2)).unwrap();
    assert_eq!(single.num_workers(), 1);
    assert_eq!(multi.num_workers(), 2);
    same_state(&single, &multi);
    let addresses = |p: &MpSimPool| {
        [
            p.obs_flat().as_ptr() as usize,
            p.id_flat().as_ptr() as usize,
            p.mask_flat().as_ptr() as usize,
            p.priv_flat().unwrap().as_ptr() as usize,
        ]
    };
    let start = addresses(&multi);
    assert!(start.iter().all(|p| p.is_multiple_of(64)));
    let mut rewards = [-123.0; 2];
    let mut dones = [255; 2];
    for [move_dir, verb, arg1, arg2] in [
        [9, 0, 0, 0],
        [0, 9, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, 1, 0, 1],
        [0, 3, 32, 0],
        [0, 6, 0, 32],
        [0, 7, 32, 0],
        [0, 8, 24, 0],
        [0, 6, 0, 0],
    ] {
        let actions = [
            NativeAction::move_only(1),
            NativeAction {
                move_dir,
                verb,
                arg1,
                arg2,
            },
        ];
        assert!(multi.step(&actions, &mut rewards, &mut dones).is_err());
        assert_eq!(rewards, [-123.0; 2]);
        assert_eq!(dones, [255; 2]);
        same_state(&single, &multi);
    }
    assert!(multi.reset(Some(&[1, 2]), None).is_err());
    assert!(multi.reset(None, Some(&[9])).is_err());
    let mut done_count = [0; 2];
    for t in 0..192 {
        if t == 3 {
            let prior = multi.priv_flat().unwrap()[528..].to_vec();
            for p in [&mut single, &mut multi] {
                p.reset(Some(&[1, 0]), Some(&[1234, 99])).unwrap();
            }
            assert_eq!(&multi.priv_flat().unwrap()[528..], &prior);
            assert_eq!(multi.priv_flat().unwrap()[7], 1.0);
        }
        let actions = [
            NativeAction::move_only(t % 9),
            NativeAction::move_only((t + 2) % 9),
        ];
        let mut rewards1 = [0.0; 2];
        let mut dones1 = [0; 2];
        single.step(&actions, &mut rewards1, &mut dones1).unwrap();
        multi.step(&actions, &mut rewards, &mut dones).unwrap();
        assert_eq!((rewards, dones), (rewards1, dones1));
        assert!(rewards.iter().all(|r| r.is_finite()));
        for (i, done) in dones.into_iter().enumerate() {
            done_count[i] += done;
        }
        same_state(&single, &multi);
        assert_eq!(addresses(&multi), start);
    }
    assert_eq!(done_count, [2, 3]);
    single.reset(None, None).unwrap();
    multi.reset(None, None).unwrap();
    same_state(&single, &multi);
}

#[cfg(unix)]
#[test]
fn real_lua_pool_survives_creator_thread_exit() {
    if !local_scripts() {
        return;
    }
    let addr =
        std::thread::spawn(|| unsafe { dst_pool_create_real_lua(1, 2, 678).expose_provenance() })
            .join()
            .unwrap();
    let handle: *mut DstPoolHandle = ptr::with_exposed_provenance_mut(addr);
    assert!(!handle.is_null());
    unsafe {
        let mut reward = 0.0;
        let mut done = 0;
        assert_eq!(
            dst_pool_step(handle, &NativeAction::default(), &mut reward, &mut done),
            0
        );
        dst_pool_destroy(handle);
    }
}

#[test]
fn real_lua_abi_disabled_critic_and_overlap() {
    if !local_scripts() {
        return;
    }
    unsafe {
        let plain = dst_pool_create_real_lua(1, 2, 678);
        assert!(!plain.is_null());
        assert!(dst_pool_priv_ptr(plain).is_null());
        let h = create(
            r#"{"num_envs":1,"scenario":2,"seed":678,"real_lua":true,"enable_priv_obs":true}"#,
        );
        assert!(!h.is_null());
        let p = dst_pool_priv_ptr(h);
        assert!(!p.is_null());
        let mut reward = -1.0;
        let mut done = 255;
        let a = NativeAction::default();
        assert_eq!(dst_pool_step(h, &a, p.cast_mut(), &mut done), -1);
        assert_eq!(dst_pool_step(h, p.cast(), &mut reward, &mut done), -1);
        assert_eq!(dst_pool_reset(h, p.cast(), ptr::null()), -1);
        assert_eq!((reward, done), (-1.0, 255));
        for _ in 0..4 {
            assert!(
                std::slice::from_raw_parts(dst_pool_obs_ptr(plain), dst_rl::NATIVE_V1_FLAT_OBS_DIM)
                    == std::slice::from_raw_parts(
                        dst_pool_obs_ptr(h),
                        dst_rl::NATIVE_V1_FLAT_OBS_DIM,
                    )
            );
            assert!(
                std::slice::from_raw_parts(dst_pool_mask_ptr(plain), 2250)
                    == std::slice::from_raw_parts(dst_pool_mask_ptr(h), 2250)
            );
            for handle in [plain, h] {
                assert_eq!(dst_pool_step(handle, &a, &mut reward, &mut done), 0);
            }
        }
        dst_pool_destroy(h);
        dst_pool_destroy(plain);
    }
}

#[cfg(unix)]
#[test]
fn worker_crash_reaps_peers_and_unlinks_backings() {
    if !local_scripts() {
        return;
    }
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
    use std::{env, fs, process};
    // Isolate TMPDIR and the worker selector from this test binary's other threads.
    if env::var_os("DST_RL_TEST_EXEC").is_none() {
        let dir = env::temp_dir().join(format!("dst-rl-test-{}", process::id()));
        fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
        let launcher = dir.join("launch");
        fs::write(
            &launcher,
            r#"#!/bin/sh
printf '%s' "$$" > "$TMPDIR/worker-$2"
exec "$DST_RL_TEST_EXEC" "$@"
"#,
        )
        .unwrap();
        fs::set_permissions(&launcher, fs::Permissions::from_mode(0o700)).unwrap();
        let status = process::Command::new(env::current_exe().unwrap())
            .args([
                "--exact",
                "worker_crash_reaps_peers_and_unlinks_backings",
                "--nocapture",
            ])
            .env("TMPDIR", &dir)
            .env("DST_RL_WORKER_BIN", &launcher)
            .env("DST_RL_TEST_EXEC", env!("CARGO_BIN_EXE_dst-rl-worker"))
            .output()
            .unwrap();
        fs::remove_dir_all(&dir).unwrap();
        assert!(
            status.status.success(),
            "{}",
            String::from_utf8_lossy(&status.stderr)
        );
        return;
    }
    // The host C application need not ignore SIGPIPE. Test the default
    // disposition only inside this isolated process.
    assert_ne!(
        unsafe { libc::signal(libc::SIGPIPE, libc::SIG_DFL) },
        libc::SIG_ERR
    );
    let dir = env::temp_dir();
    let broken = PoolOptions {
        data_dir: Some(dir.join("no-such-data").to_string_lossy().into_owned()),
        ..options(2)
    };
    assert!(MpSimPool::new(broken).is_err());
    assert!(!fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .any(|entry| { entry.file_name().to_string_lossy().starts_with("dst-rl-") }));
    let mut p = MpSimPool::new(options(2)).unwrap();
    let pids = [0, 1].map(|i| {
        fs::read_to_string(dir.join(format!("worker-{i}")))
            .unwrap()
            .parse::<libc::pid_t>()
            .unwrap()
    });
    assert!(!fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .any(|entry| { entry.file_name().to_string_lossy().starts_with("dst-rl-") }));
    // Only signal a live child of this isolated process.
    let mut status = 0;
    let pid = pids[1];
    assert!(pid > 1);
    assert_eq!(unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) }, 0);
    assert_eq!(unsafe { libc::kill(pid, libc::SIGKILL) }, 0);
    // Wait for the closed pipe without reaping the child. This forces the
    // EPIPE path even when the parent runs immediately after sending SIGKILL.
    let mut info = MaybeUninit::<libc::siginfo_t>::uninit();
    assert_eq!(
        unsafe {
            libc::waitid(
                libc::P_PID,
                pid as libc::id_t,
                info.as_mut_ptr(),
                libc::WEXITED | libc::WNOWAIT,
            )
        },
        0
    );
    let mut r = [18.0; 2];
    let mut d = [19; 2];
    assert!(p
        .step(&[NativeAction::default(); 2], &mut r, &mut d)
        .is_err());
    assert_eq!((r, d), ([18.0; 2], [19; 2]));
    assert!(p.reset(None, None).is_err());
    for pid in pids {
        let rc = unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) };
        assert_eq!(rc, -1);
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::ECHILD)
        );
    }
}

#[cfg(unix)]
#[test]
fn native_trial_records_complete_ordered_sidecar_without_clobbering() {
    use std::{env, fs, process};
    if !local_scripts() {
        return;
    }
    let dir = env::temp_dir().join(format!("dst-telemetry-{}", process::id()));
    fs::create_dir(&dir).unwrap();
    let cli = env!("CARGO_BIN_EXE_dst-sim-cli");
    let trial = |path: &std::path::Path| {
        process::Command::new(cli)
            .args(["native-trial", "--scripts-zip"])
            .arg(env::var_os("DST_SCRIPTS_ZIP").unwrap())
            .args([
                "--scenario",
                "spider-combat",
                "--latency-ms",
                "180",
                "--steps",
                "8",
                "--telemetry",
                "--replay",
            ])
            .arg(path)
            .output()
            .unwrap()
    };
    let replay = dir.join("run.dstreplay");
    let result = trial(&replay);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(fs::metadata(&replay).unwrap().len() > 0);
    let file = fs::read_to_string(replay.with_extension("rl.jsonl")).unwrap();
    let rows: Vec<serde_json::Value> = file
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    assert_eq!(rows.len(), 9);
    assert_eq!(rows[0]["schema"], "dst_native_v1_telemetry");
    let reader = dst_replay::ReplayReader::open(&replay).unwrap();
    let id = rows[0]["recording_id"].as_str().unwrap();
    assert!(!id.is_empty());
    assert_eq!(reader.meta().recording_id.as_deref(), Some(id));
    assert!(!rows[1]["entities_obs"].as_array().unwrap().is_empty());
    assert_eq!(rows[0]["ticks_per_step"], 2);
    assert_eq!(rows[0]["scenario"], "spider_combat");
    assert!(rows[2]["pending_rpcs"]
        .as_array()
        .is_some_and(|r| !r.is_empty()));
    assert_eq!(reader.tick_range(), Some((1, 16)));
    let mut cumulative = 0.0;
    for (i, row) in rows[1..].iter().enumerate() {
        assert_eq!(row["tick"], 2 * i + 1);
        assert_eq!(row["step"], i);
        assert_eq!(row["action"]["verb"], row["verb"]);
        assert_eq!(row["masks"]["verb_mask"], row["verb_mask"]);
        assert_eq!(row["legal_counts"].as_array().unwrap().len(), 9);
        assert_eq!(row["rays"]["light8"], row["light8"]);
        assert_eq!(row["masks"]["arg_slots"].as_object().unwrap().len(), 8);
        assert_eq!(row["verb_mask"][row["verb"].as_u64().unwrap() as usize], 1);
        assert_eq!(row["reward"], row["policy"]["reward"]);
        cumulative += row["reward"].as_f64().unwrap();
        assert!((row["cum_reward"].as_f64().unwrap() - cumulative).abs() < 1e-6);
        assert!(row.get("priv_obs").is_none());
        assert!(row["entities_obs"]
            .as_array()
            .unwrap()
            .iter()
            .all(|e| e["guid"].is_u64()));
    }
    let taken = dir.join("taken.dstreplay");
    fs::write(&taken, b"original").unwrap();
    assert!(!trial(&taken).status.success());
    assert!(!taken.with_extension("rl.jsonl").exists());
    assert_eq!(fs::read(&taken).unwrap(), b"original");
    fs::remove_file(taken).unwrap();
    let other = dir.join("other.dstreplay");
    let existing = other.with_extension("rl.jsonl");
    fs::write(&existing, b"existing").unwrap();
    assert!(!trial(&other).status.success());
    assert!(!other.exists());
    assert_eq!(fs::read(existing).unwrap(), b"existing");
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 3);
    fs::remove_dir_all(dir).unwrap();
}

// A self-contained DSTCA001 fixture. Surface arenas alternate between a
// one-unit road and a web at Wilson's origin. Only the cave has both.
#[cfg(unix)]
#[test]
fn arena_swap_filters_shard_and_replaces_road_and_creep_masks() {
    use std::{env, fs, process};
    if !local_scripts() {
        return;
    }
    let file = env::temp_dir().join(format!("dst-rl-arenas-{}.bin", process::id()));
    let mut b = vec![0u8; 64 + 3 * 1600 + 4 * 16];
    b[..8].copy_from_slice(b"DSTCA001");
    for (i, v) in [1u32, 0, 3, 1, 0, 0, 3, 1600, 16, 16, 16, 16]
        .into_iter()
        .enumerate()
    {
        b[8 + i * 4..12 + i * 4].copy_from_slice(&v.to_le_bytes());
    }
    for i in 0..3usize {
        let offset = 64 + i * 1600;
        let rec = &mut b[offset..offset + 1600];
        rec[0..4].copy_from_slice(&(i as u32).to_le_bytes());
        rec[5] = u8::from(i == 2);
        rec[7] = [1, 2, 9][i];
        for (k, f) in [64.0f32, 1.0, -32.0, -32.0, 1.0].into_iter().enumerate() {
            rec[8 + k * 4..12 + k * 4].copy_from_slice(&f.to_le_bytes());
        }
        rec[36..40].copy_from_slice(&u32::from(i == 0).to_le_bytes());
        rec[56..60].copy_from_slice(&(i as u32).to_le_bytes());
        rec[60..64].copy_from_slice(&1u32.to_le_bytes());
        rec[64..576].fill(255);
        rec[576 + 32 * 8 + 4] = u8::from(i != 1);
        rec[1088 + 32 * 8 + 4] = u8::from(i != 0);
        let spawn = 64 + 3 * 1600 + (i + 1) * 16;
        b[spawn + 8..spawn + 12].copy_from_slice(&4.0f32.to_le_bytes());
        b[spawn + 12] = 2;
    }
    // Only the first surface arena has a one-unit rock, three units east.
    let obstacle = 64 + 3 * 1600;
    b[obstacle..obstacle + 4].copy_from_slice(&3.0f32.to_le_bytes());
    b[obstacle + 8..obstacle + 12].copy_from_slice(&1.0f32.to_le_bytes());
    b[obstacle + 12] = 1;
    let mut f = fs::File::create_new(&file).unwrap();
    std::io::Write::write_all(&mut f, &b).unwrap();
    drop(f);
    for scenario in [1, 2] {
        let mut p = MpSimPool::new(PoolOptions {
            num_envs: 1,
            scenario,
            arena_bank_path: Some(file.to_str().unwrap().into()),
            ..options(1)
        })
        .unwrap();
        let mut seen = std::collections::BTreeSet::new();
        for seed in 0..12 {
            p.reset(None, Some(&[seed])).unwrap();
            let archetype = (p.priv_flat().unwrap()[15] * 15.0).round() as u8;
            seen.insert(archetype);
            let expected = match archetype {
                1 => [0.0, 1.0],
                2 => [1.0, 0.0],
                9 => [1.0, 1.0],
                _ => panic!("unknown arena"),
            };
            assert_eq!(&p.obs_flat()[18..20], &expected);
            let rocks = p.obs_flat()[NATIVE_V1_OBS_ENT_OFFSET..NATIVE_V1_OBS_REC_OFFSET]
                .as_chunks::<NATIVE_V1_ENT_FEAT_DIM>()
                .0
                .iter()
                .filter(|row| row[28] == 1.0 && row[1] == 3.0 / 32.0 && row[8] == 1.0 / 4.0)
                .count();
            assert_eq!(rocks, usize::from(archetype == 1));
        }
        assert_eq!(
            seen,
            if scenario == 1 {
                [1, 2].into()
            } else {
                [9].into()
            }
        );
    }
    fs::remove_file(file).unwrap();
}

#[cfg(unix)]
#[test]
fn real_outcomes_are_stable_and_lane_local() {
    if !local_scripts() {
        return;
    }
    for workers in [1, 2] {
        let h = create(&serde_json::json!({"real_lua":true,"num_workers":workers,"num_envs":2,"scenario":1,"seed":64,"max_episode_steps":2}).to_string());
        unsafe {
            assert!(!h.is_null());
            let p = dst_pool_outcomes_ptr(h);
            assert!(!p.is_null());
            let outcomes = || [*p, *p.add(1)];
            assert_eq!(outcomes(), [0, 0]);
            let a = [NativeAction::default(); 2];
            let mut r = [0.; 2];
            let mut d = [0; 2];
            assert_eq!(dst_pool_reset(h, p, ptr::null()), -1);
            assert_eq!(
                dst_pool_step(h, a.as_ptr(), r.as_mut_ptr(), p.cast_mut()),
                -1
            );
            for expected in [[0, 0], [4, 4]] {
                assert_eq!(
                    dst_pool_step(h, a.as_ptr(), r.as_mut_ptr(), d.as_mut_ptr()),
                    0
                );
                assert_eq!(outcomes(), expected);
            }
            assert_eq!(dst_pool_reset(h, [1, 0].as_ptr(), ptr::null()), 0);
            assert_eq!(outcomes(), [0, 4]);
            assert_eq!(
                dst_pool_step(h, a.as_ptr(), r.as_mut_ptr(), d.as_mut_ptr()),
                0
            );
            assert_eq!(outcomes(), [0, 0]);
            assert_eq!(dst_pool_outcomes_ptr(h), p);
            dst_pool_destroy(h);
        }
    }
}

#[cfg(unix)]
#[test]
fn lane_scenarios_masked_step_and_next_seeds_parity() {
    if !local_scripts() {
        return;
    }
    let lanes = [
        "ow_s1_spider_zero_hit",
        "ow_s1_tentacle_solo",
        "ow_s1_tallbird",
        "ow_s1_beefalo",
    ];
    let seeds = [101u64, 202, 303, 404];
    let packed = create(
        &serde_json::json!({
            "real_lua": true,
            "num_workers": 2,
            "num_envs": 4,
            "scenario": 0,
            "seed": 42,
            "max_episode_steps": 2,
            "rtt_mean_ms": 0.0,
            "obs_delay_ticks": 0,
            "lane_scenarios": lanes,
        })
        .to_string(),
    );
    assert!(!packed.is_null());

    // 1. Verify lane_scenarios obs matches isolated single-scenario pools bit-for-bit on same seeds.
    unsafe {
        assert_eq!(dst_pool_reset(packed, ptr::null(), seeds.as_ptr()), 0);
        let packed_obs =
            std::slice::from_raw_parts(dst_pool_obs_ptr(packed), 4 * dst_rl::NATIVE_V1_FLAT_OBS_DIM);
        for (i, &name) in lanes.iter().enumerate() {
            let solo = create(
                &serde_json::json!({
                    "real_lua": true,
                    "num_workers": 1,
                    "num_envs": 1,
                    "scenario": 0,
                    "seed": 42,
                    "max_episode_steps": 2,
                    "rtt_mean_ms": 0.0,
                    "obs_delay_ticks": 0,
                    "scenario_mix": [name],
                })
                .to_string(),
            );
            assert!(!solo.is_null());
            assert_eq!(dst_pool_reset(solo, ptr::null(), &seeds[i]), 0);
            let solo_obs =
                std::slice::from_raw_parts(dst_pool_obs_ptr(solo), dst_rl::NATIVE_V1_FLAT_OBS_DIM);
            let lane_obs = &packed_obs
                [i * dst_rl::NATIVE_V1_FLAT_OBS_DIM..(i + 1) * dst_rl::NATIVE_V1_FLAT_OBS_DIM];
            assert_eq!(
                lane_obs, solo_obs,
                "lane_scenarios lane {i} ({name}) must match single-scenario pool bit-for-bit"
            );
            dst_pool_destroy(solo);
        }

        // 2. Masked step: deactivate lanes 0 & 2 -> their obs stay unchanged and outputs zeroed.
        let before_l0 = packed_obs[..dst_rl::NATIVE_V1_FLAT_OBS_DIM].to_vec();
        let before_l1 = packed_obs
            [dst_rl::NATIVE_V1_FLAT_OBS_DIM..2 * dst_rl::NATIVE_V1_FLAT_OBS_DIM]
            .to_vec();
        let actions = [NativeAction::default(); 4];
        let active_mask = [0u8, 1, 0, 1];
        let mut rewards = [99.0f32; 4];
        let mut dones = [9u8; 4];
        assert_eq!(
            dst_pool_step_masked(
                packed,
                actions.as_ptr(),
                active_mask.as_ptr(),
                rewards.as_mut_ptr(),
                dones.as_mut_ptr(),
            ),
            0
        );
        assert_eq!((rewards[0], dones[0]), (0.0, 0));
        assert_eq!((rewards[2], dones[2]), (0.0, 0));
        let after_obs =
            std::slice::from_raw_parts(dst_pool_obs_ptr(packed), 4 * dst_rl::NATIVE_V1_FLAT_OBS_DIM);
        assert_eq!(&after_obs[..dst_rl::NATIVE_V1_FLAT_OBS_DIM], before_l0.as_slice());
        assert_ne!(
            &after_obs[dst_rl::NATIVE_V1_FLAT_OBS_DIM..2 * dst_rl::NATIVE_V1_FLAT_OBS_DIM],
            before_l1.as_slice()
        );

        // 3. Single-reset step_with_next_seeds: step until done (step 2 on lane 1 & 3) and confirm
        //    the auto-reset state matches an explicit reset(next_seeds) bit-for-bit.
        let next_seeds = [5001u64, 5002, 5003, 5004];
        assert_eq!(
            dst_pool_step_with_next_seeds(
                packed,
                actions.as_ptr(),
                next_seeds.as_ptr(),
                rewards.as_mut_ptr(),
                dones.as_mut_ptr(),
            ),
            0
        );
        assert_eq!((dones[1], dones[3]), (1, 1));
        let post_auto =
            std::slice::from_raw_parts(dst_pool_obs_ptr(packed), 4 * dst_rl::NATIVE_V1_FLAT_OBS_DIM)
                .to_vec();
        assert_eq!(
            dst_pool_reset(packed, [0u8, 1, 0, 1].as_ptr(), next_seeds.as_ptr()),
            0
        );
        let post_explicit =
            std::slice::from_raw_parts(dst_pool_obs_ptr(packed), 4 * dst_rl::NATIVE_V1_FLAT_OBS_DIM);
        for lane in [1usize, 3] {
            let s = lane * dst_rl::NATIVE_V1_FLAT_OBS_DIM;
            let e = s + dst_rl::NATIVE_V1_FLAT_OBS_DIM;
            assert_eq!(
                &post_auto[s..e],
                &post_explicit[s..e],
                "step_with_next_seeds lane {lane} must match explicit reset(next_seeds) bit-for-bit"
            );
        }

        // Reject invalid binary mask.
        assert_eq!(
            dst_pool_step_masked(
                packed,
                actions.as_ptr(),
                [2u8, 1, 0, 1].as_ptr(),
                rewards.as_mut_ptr(),
                dones.as_mut_ptr(),
            ),
            -1
        );
        dst_pool_destroy(packed);
    }
}

/// Direct synthetic C-ABI boundary tests for `dst_pool_step_masked` and
/// `dst_pool_step_with_next_seeds` (runs without local Steam scripts, F-008).
#[test]
fn synthetic_step_masked_and_next_seeds_c_abi_safety() {
    unsafe {
        let h = dst_pool_create(2, 1, 42);
        assert!(!h.is_null());
        let obs_len = 2 * dst_rl::NATIVE_V1_FLAT_OBS_DIM;
        let obs_ptr = dst_pool_obs_ptr(h);
        let mask_ptr = dst_pool_mask_ptr(h);
        let dmg_ptr = dst_pool_step_damage_ptr(h);
        let charlie_ptr = dst_pool_step_charlie_hits_ptr(h);
        assert!(
            !obs_ptr.is_null() && !mask_ptr.is_null() && !dmg_ptr.is_null() && !charlie_ptr.is_null()
        );
        assert!(dst_pool_step_charlie_hits_ptr(ptr::null()).is_null());
        assert_eq!(std::slice::from_raw_parts(charlie_ptr, 2), &[0u32, 0u32]);

        let snapshot_obs = || std::slice::from_raw_parts(obs_ptr, obs_len).to_vec();
        let before = snapshot_obs();
        let actions = [NativeAction::default(); 2];
        let mut rewards = [-7.5f32; 2];
        let mut dones = [222u8; 2];
        let active = [1u8, 0];
        let seeds = [9001u64, 9002];

        // 1. Overlapping outputs, input/output overlaps, misaligned pointers, internal aliases,
        //    non-binary mask, and illegal active action must all return -1 without mutating state
        //    or caller output sentinels.
        // rewards == dones overlap
        assert_eq!(
            dst_pool_step_masked(
                h,
                actions.as_ptr(),
                active.as_ptr(),
                rewards.as_mut_ptr(),
                rewards.as_mut_ptr().cast::<u8>(),
            ),
            -1
        );
        assert_eq!(
            dst_pool_step_with_next_seeds(
                h,
                actions.as_ptr(),
                seeds.as_ptr(),
                rewards.as_mut_ptr(),
                rewards.as_mut_ptr().cast::<u8>(),
            ),
            -1
        );
        // active_mask / next_seeds overlaps dones_out
        let mut shared_mask = [1u8, 0];
        assert_eq!(
            dst_pool_step_masked(
                h,
                actions.as_ptr(),
                shared_mask.as_ptr(),
                rewards.as_mut_ptr(),
                shared_mask.as_mut_ptr(),
            ),
            -1
        );
        let mut shared_seeds = [10u64, 20];
        assert_eq!(
            dst_pool_step_with_next_seeds(
                h,
                actions.as_ptr(),
                shared_seeds.as_ptr(),
                shared_seeds.as_mut_ptr().cast::<f32>(),
                dones.as_mut_ptr(),
            ),
            -1
        );
        // Misaligned next_seeds_ptr (offset by 1 byte)
        let misaligned_seeds = (seeds.as_ptr() as *const u8).add(1).cast::<u64>();
        assert_eq!(
            dst_pool_step_with_next_seeds(
                h,
                actions.as_ptr(),
                misaligned_seeds,
                rewards.as_mut_ptr(),
                dones.as_mut_ptr(),
            ),
            -1
        );
        // Internal pool buffer alias (dones_out -> mask_ptr, rewards_out -> step_damage_ptr)
        assert_eq!(
            dst_pool_step_masked(
                h,
                actions.as_ptr(),
                active.as_ptr(),
                rewards.as_mut_ptr(),
                mask_ptr.cast_mut(),
            ),
            -1
        );
        assert_eq!(
            dst_pool_step_with_next_seeds(
                h,
                actions.as_ptr(),
                seeds.as_ptr(),
                dmg_ptr.cast_mut(),
                dones.as_mut_ptr(),
            ),
            -1
        );
        assert_eq!(
            dst_pool_step(
                h,
                actions.as_ptr(),
                charlie_ptr.cast_mut().cast::<f32>(),
                dones.as_mut_ptr(),
            ),
            -1
        );
        assert_eq!(
            dst_pool_step_masked(
                h,
                actions.as_ptr(),
                active.as_ptr(),
                charlie_ptr.cast_mut().cast::<f32>(),
                dones.as_mut_ptr(),
            ),
            -1
        );
        // Non-binary active_mask
        assert_eq!(
            dst_pool_step_masked(
                h,
                actions.as_ptr(),
                [2u8, 0].as_ptr(),
                rewards.as_mut_ptr(),
                dones.as_mut_ptr(),
            ),
            -1
        );
        // Illegal action on active lane 0
        let bad_actions = [
            NativeAction {
                move_dir: 0,
                verb: 0,
                arg1: 1,
                arg2: 0,
            },
            NativeAction::default(),
        ];
        assert_eq!(
            dst_pool_step_masked(
                h,
                bad_actions.as_ptr(),
                [1u8, 1].as_ptr(),
                rewards.as_mut_ptr(),
                dones.as_mut_ptr(),
            ),
            -1
        );
        assert_eq!(
            dst_pool_step_with_next_seeds(
                h,
                bad_actions.as_ptr(),
                seeds.as_ptr(),
                rewards.as_mut_ptr(),
                dones.as_mut_ptr(),
            ),
            -1
        );
        assert_eq!(snapshot_obs(), before, "rejected calls must not mutate pool obs");
        assert_eq!(rewards, [-7.5f32; 2], "rejected calls must not clobber rewards");
        assert_eq!(dones, [222u8; 2], "rejected calls must not clobber dones");

        // 2. Null optional inputs fall back identically to dst_pool_step.
        let h_ref = dst_pool_create(2, 1, 42);
        assert!(!h_ref.is_null());
        let mut r_ref = [0.0f32; 2];
        let mut d_ref = [0u8; 2];
        assert_eq!(
            dst_pool_step_masked(h, actions.as_ptr(), ptr::null(), rewards.as_mut_ptr(), dones.as_mut_ptr()),
            0
        );
        assert_eq!(
            dst_pool_step(h_ref, actions.as_ptr(), r_ref.as_mut_ptr(), d_ref.as_mut_ptr()),
            0
        );
        assert_eq!(rewards, r_ref);
        assert_eq!(dones, d_ref);
        assert_eq!(
            dst_pool_step_with_next_seeds(h, actions.as_ptr(), ptr::null(), rewards.as_mut_ptr(), dones.as_mut_ptr()),
            0
        );
        assert_eq!(
            dst_pool_step(h_ref, actions.as_ptr(), r_ref.as_mut_ptr(), d_ref.as_mut_ptr()),
            0
        );
        assert_eq!(rewards, r_ref);
        assert_eq!(dones, d_ref);

        dst_pool_destroy(h);
        dst_pool_destroy(h_ref);
    }
}
